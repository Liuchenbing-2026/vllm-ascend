# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from vllm.lora.layers import ColumnParallelLinearWithShardedLoRA
from vllm.lora.layers.base import BaseLayerWithLoRA

from tests.ut.base import TestBase
from vllm_ascend.attention.dsa_v1 import AscendDSAImpl
from vllm_ascend.lora.dsa import (
    apply_dsa_wo_a_lora_delta,
    dsa_prolog_uses_lora,
    is_lora_wrapped,
    rebind_dsa_projection_layers,
    sync_dsa_projection_layers,
    tag_dsa_lora_constraints,
)

DSA_MOD = "vllm_ascend.attention.dsa_v1"
LORA_DSA_MOD = "vllm_ascend.lora.dsa"


class _StubLoRA(BaseLayerWithLoRA):
    pass


class _StubShardedLoRA(ColumnParallelLinearWithShardedLoRA):
    pass


def _lora_wrapper(delta_fn=None, *, sharded: bool = False, **attrs) -> BaseLayerWithLoRA:
    wrapper = object.__new__(_StubShardedLoRA if sharded else _StubLoRA)
    torch.nn.Module.__init__(wrapper)
    for k, v in dict(
        quant_method=None, gather_output=False, _apply_lora_to_output=delta_fn or (lambda _x, out: out), **attrs
    ).items():
        object.__setattr__(wrapper, k, v)
    return wrapper


def _plain_layer() -> MagicMock:
    layer = MagicMock(quant_method=None, gather_output=False)
    layer.__class__ = MagicMock
    return layer


class TestDsaLoRAProjectionRebind(TestBase):
    PROJECTIONS = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")

    def setUp(self):
        super().setUp()
        for target in (f"{DSA_MOD}.oproj_tp_enable", f"{LORA_DSA_MOD}.oproj_tp_enable"):
            p = patch(target, return_value=False)
            p.start()
            self.addCleanup(p.stop)

    def _impl(self, n_local_groups=1):
        impl = object.__new__(AscendDSAImpl)
        for name in self.PROJECTIONS:
            setattr(impl, name, _plain_layer())
        impl.cv_wq_a, impl.cv_wkv, impl.cv_wq_b = MagicMock(), MagicMock(), MagicMock()
        impl.n_local_groups, impl.multistream_dsv4_dsa_overlap = n_local_groups, True
        return impl

    def test_rebind_idempotency_and_pcp_overlap_disable(self):
        self.assertFalse(is_lora_wrapped(_plain_layer()))
        self.assertTrue(is_lora_wrapped(_lora_wrapper()))
        impl = self._impl()
        impl.pcp_q_projection_overlap = True
        patched = SimpleNamespace(**{n: _lora_wrapper() for n in self.PROJECTIONS})
        sync_dsa_projection_layers(impl, patched)
        for n in self.PROJECTIONS:
            self.assertIs(getattr(impl, n), getattr(patched, n))
        for n in ("cv_wq_a", "cv_wkv", "cv_wq_b"):
            self.assertIs(getattr(impl, n).linear, getattr(impl, n.removeprefix("cv_")))
        self.assertFalse(impl.pcp_q_projection_overlap)
        cv_refs = [getattr(impl, n) for n in ("cv_wq_a", "cv_wkv", "cv_wq_b")]
        sync_dsa_projection_layers(impl, patched)
        self.assertEqual([getattr(impl, n) for n in ("cv_wq_a", "cv_wkv", "cv_wq_b")], cv_refs)

        # Load-time constraint tagging and model-tree rebinding cover AscendDeepseekSparseAttention.
        from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention

        dsa_mod = object.__new__(AscendDeepseekSparseAttention)
        torch.nn.Module.__init__(dsa_mod)
        base_projs = {n: torch.nn.Linear(4, 4, bias=False) for n in self.PROJECTIONS}
        for n, layer in base_projs.items():
            setattr(dsa_mod, n, layer)
            layer.quant_method = None
            layer.gather_output = False
        dsa_mod.n_local_groups = 4
        load_impl = self._impl(n_local_groups=4)
        for n, layer in base_projs.items():
            setattr(load_impl, n, layer)
        dsa_mod.dsa_attn = SimpleNamespace(impl=load_impl)
        model = SimpleNamespace(modules=lambda: [dsa_mod])

        tag_dsa_lora_constraints(model)
        self.assertEqual(base_projs["wo_a"]._ascend_dsa_n_local_groups, 4)
        self.assertTrue(base_projs["wo_b"]._ascend_dsa_wo_b)

        wrapped_projs = {n: _lora_wrapper(base_layer=layer) for n, layer in base_projs.items()}
        rebind_dsa_projection_layers(SimpleNamespace(model=model, modules=wrapped_projs))
        for n in self.PROJECTIONS:
            self.assertIs(getattr(dsa_mod, n), wrapped_projs[n])
            self.assertIs(getattr(load_impl, n), wrapped_projs[n])

    def test_wo_a_delta_skip_small_m_and_runtime_guards(self):
        x, out = torch.zeros(4, 2, 8), torch.zeros(4, 2, 8)
        self.assertIs(apply_dsa_wo_a_lora_delta(self._impl().wo_a, x, out, n_local_groups=1), out)
        impl_idle = self._impl(n_local_groups=2)
        impl_idle.wo_a = _lora_wrapper(punica_wrapper=SimpleNamespace(no_lora=True))
        with patch(f"{LORA_DSA_MOD}.oproj_tp_enable", return_value=True):
            self.assertIs(apply_dsa_wo_a_lora_delta(impl_idle.wo_a, x, out, n_local_groups=2), out)

        # A wq_a-only adapter activates the batch (no_lora=False) while wo_a has no loaded slot.
        impl_wq_only = self._impl(n_local_groups=2)
        impl_wq_only.wo_a = _lora_wrapper(
            punica_wrapper=SimpleNamespace(no_lora=False, active_lora_slots={0}),
            _lora_slots=set(),
        )
        self.assertIs(apply_dsa_wo_a_lora_delta(impl_wq_only.wo_a, x, out, n_local_groups=2), out)
        impl_wq_only.wo_a._lora_slots = {1}
        self.assertIs(apply_dsa_wo_a_lora_delta(impl_wq_only.wo_a, x, out, n_local_groups=2), out)

        small_impl = self._impl(n_local_groups=1)
        small_impl.support_fp8_attention = False
        small_impl.wo_a = _lora_wrapper(
            lambda _xi, oi: oi + 2.0,
            punica_wrapper=SimpleNamespace(no_lora=False),
            weight=torch.ones(1, 8, 6),
            weight_scale=None,
        )
        torch.testing.assert_close(small_impl._wo_a_bmm(torch.ones(4, 1, 8)), torch.full((4, 1, 6), 10.0))

        for n_g, otp, sharded, msg in (
            (2, False, False, "n_local_groups"),
            (1, True, False, "o_proj TP"),
            (1, False, True, "fully-sharded-loras"),
        ):
            bad = self._impl(n_local_groups=n_g)
            bad.wo_a = _lora_wrapper(sharded=sharded, punica_wrapper=SimpleNamespace(no_lora=False))
            with (
                patch(f"{LORA_DSA_MOD}.oproj_tp_enable", return_value=otp),
                self.assertRaisesRegex(NotImplementedError, msg),
            ):
                apply_dsa_wo_a_lora_delta(bad.wo_a, x, out, n_local_groups=n_g)

    def test_prolog_lora_disables_overlap_w8a8_prequant_and_wo_b_bypass(self):
        from vllm_ascend.quantization.methods.w8a8 import AscendW8A8DynamicLinearMethod

        impl = self._impl()
        self.assertTrue(not dsa_prolog_uses_lora(impl) and impl._dsv4_overlap_enabled())
        impl.indexer = SimpleNamespace(wq_b=_lora_wrapper())
        self.assertTrue(dsa_prolog_uses_lora(impl) and not impl._dsv4_overlap_enabled())

        impl.wq_a = MagicMock(return_value=torch.ones(2, 8, dtype=torch.bfloat16), quant_method=None)
        impl.wkv = MagicMock(quant_method=None)
        impl.wq_b = MagicMock(
            return_value=torch.ones(2, 16, dtype=torch.bfloat16),
            quant_method=SimpleNamespace(quant_method=object.__new__(AscendW8A8DynamicLinearMethod)),
        )
        impl.q_norm = MagicMock(side_effect=lambda t: t + 1.0)
        impl.__dict__.update(
            eps=1e-6, n_local_heads=2, head_dim=8, nope_head_dim=4, q_norm_without_weight=False, rope_head_dim=4
        )
        fake_c = SimpleNamespace(
            npu_rms_norm_dynamic_quant=MagicMock(side_effect=AssertionError("must not pre-quantize qr")),
            inplace_partial_rotary_mul=MagicMock(),
        )
        with (
            patch(f"{DSA_MOD}.DeviceOperator.apply_dsa_q_rms", side_effect=lambda q, *_: q),
            patch.object(torch.ops, "_C_ascend", fake_c, create=True),
        ):
            q, qr, qr_scale = impl._mla_prolog_single_stream(
                torch.ones(2, 8, dtype=torch.bfloat16),
                torch.ones(2, 4, dtype=torch.bfloat16),
                torch.zeros(2, 4, dtype=torch.bfloat16),
                swa_kv_cache=None,
                slot_mapping=None,
                write_swa_cache=False,
            )
        fake_c.npu_rms_norm_dynamic_quant.assert_not_called()
        self.assertEqual((qr_scale, qr.dtype, tuple(q.shape)), (None, torch.bfloat16, (2, 2, 8)))

        wo_b = _lora_wrapper(
            custom_op=SimpleNamespace(apply_into=MagicMock(side_effect=AssertionError("must not bypass"))),
            forward=MagicMock(side_effect=lambda t: t + 3.0),
        )
        impl_b = self._impl(n_local_groups=1)
        impl_b.wo_b, impl_b._wo_a_bmm = wo_b, MagicMock(side_effect=lambda t: t)
        self.assertFalse(impl_b._can_bypass_module_call(wo_b))
        torch.testing.assert_close(
            impl_b._forward_o_proj(torch.ones(2, 1, 4), torch.zeros(2, 4)), torch.full((2, 4), 4.0)
        )
        wo_b.custom_op.apply_into.assert_not_called()

    def test_finegrained_oproj_tp_rejects_wrapped_wo_b_and_flashmla_disables_prepacked_qkv_for_lora(self):
        # 1. Runtime guard in _forward_o_proj rejects wrapped wo_b under fine-grained o_proj TP.
        impl_otp = self._impl(n_local_groups=2)
        impl_otp.wo_b = _lora_wrapper()
        impl_otp._wo_a_bmm = MagicMock(side_effect=lambda t: t)
        impl_otp._oproj_send_buf = torch.zeros(2, 2, 1, 2)
        impl_otp._oproj_recv_buf = torch.zeros(2, 2, 1, 2)
        with (
            patch(f"{DSA_MOD}.oproj_tp_enable", return_value=True),
            patch(f"{DSA_MOD}.get_otp_group", return_value=SimpleNamespace(world_size=2, device_group=None)),
            patch(f"{DSA_MOD}.get_potential_max_tokens", return_value=2),
            patch(f"{DSA_MOD}.dist.all_to_all_single"),
            self.assertRaisesRegex(NotImplementedError, "wo_b"),
        ):
            impl_otp._forward_o_proj(torch.ones(2, 2, 2), torch.zeros(2, 4))

        # 2. FlashMLA prepacked decode/prefill QKV and overlap/fused-QW paths stand down when prolog uses LoRA.
        from vllm_ascend.attention.dsa_v41_flashmla import AscendDSAV41FlashMLAImpl

        flash_impl = object.__new__(AscendDSAV41FlashMLAImpl)
        flash_impl.multistream_dsv4_dsa_overlap = True
        flash_impl.role = SimpleNamespace(is_index_source=True)
        attn_lora = SimpleNamespace(
            wq_a=_lora_wrapper(),
            wq_b=_plain_layer(),
            wkv=_plain_layer(),
            packed_qkv_weight=torch.ones(2, 2),
            flashmla_prefill_qkv=True,
            indexer=SimpleNamespace(wq_b=_plain_layer(), weights_proj=_plain_layer(), fused_prologue_qw=object()),
        )
        swa_decode = SimpleNamespace(num_prefills=0, num_decodes=2, num_actual_reqs=2, num_reqs=2)
        swa_prefill = SimpleNamespace(num_prefills=1, num_decodes=0, num_actual_reqs=1, num_reqs=1)
        meta_dec = SimpleNamespace(swa=swa_decode, positions=torch.zeros(2, dtype=torch.long))
        meta_pre = SimpleNamespace(swa=swa_prefill, positions=torch.zeros(2, dtype=torch.long))
        x_bf16 = torch.ones(2, 4, dtype=torch.bfloat16)
        self.assertIsNone(flash_impl._fused_qkv(attn_lora, x_bf16, None, None, meta_dec))
        self.assertIsNone(flash_impl._project_prefill_qkv(attn_lora, x_bf16, meta_pre))
        self.assertFalse(flash_impl._overlap_enabled(attn_lora))
        self.assertFalse(flash_impl._use_fused_prologue_qw(attn_lora))

        # 3. FlashMLA fused Wo tags wo_a/wo_b as unsupported and fails fast at runtime if wrapped.
        from vllm_ascend.attention.dsa_v41_flashmla import project_wo
        from vllm_ascend.lora.utils import _get_unsupported_lora_module_reason
        from vllm_ascend.quantization.method_adapters import AscendLinearMethod
        from vllm_ascend.quantization.methods.w8a8.w8a8_mxfp8 import AscendW8A8MXFP8DSDynamicLinearMethod

        def _mxfp_layer():
            qm = object.__new__(AscendLinearMethod)
            scheme = object.__new__(AscendW8A8MXFP8DSDynamicLinearMethod)
            scheme.quant_method = "ascend"
            scheme.group_size = 32
            qm.quant_method = scheme
            return SimpleNamespace(quant_method=qm, weight_scale=torch.ones(1))

        proj = SimpleNamespace(support_fp8_attention=True, n_local_groups=8, wo_a=_mxfp_layer(), wo_b=_mxfp_layer())
        with patch(
            "vllm_ascend.attention.dsa_v41_flashmla.is_pd_decode_recompute_scheduler_enabled",
            return_value=True,
        ):
            AscendDSAV41FlashMLAImpl.configure_output_projection(proj, SimpleNamespace())
        assert "FlashMLA fused Wo" in (_get_unsupported_lora_module_reason(proj.wo_b, None) or "")
        bad_proj = SimpleNamespace(wo_a=_plain_layer(), wo_b=_lora_wrapper())
        with self.assertRaisesRegex(NotImplementedError, "FlashMLA fused Wo"):
            project_wo(bad_proj, torch.zeros(1), torch.zeros(1), torch.zeros(1))

        # 4. FlashMLA grouped prefill with tail-group-first reuse defers wrapped wo_b to one full-batch call.
        from vllm_ascend.ops.triton.dsv41_flashmla_prefill import PrefillRequestRange

        wo_b_calls: list[torch.Tensor] = []
        lora_mask = torch.cat([torch.ones(18, 1), torch.zeros(6, 1)], dim=0)

        def _wo_b_forward(x_full: torch.Tensor) -> torch.Tensor:
            wo_b_calls.append(x_full.clone())
            assert x_full.shape[0] == 24, "wo_b must see full 24-row batch, not per-group slice"
            return x_full + 2.0 * lora_mask

        wo_b_lora = _lora_wrapper(forward=_wo_b_forward)
        prefill_impl = object.__new__(AscendDSAV41FlashMLAImpl)
        prefill_impl.role = SimpleNamespace(is_kv_source=False)
        prefill_impl.kv_ops = SimpleNamespace(gather=MagicMock())
        prefill_impl.flashmla = SimpleNamespace(prefill=MagicMock())
        prefill_impl._call_fused = lambda _fn, _a, q_slice, *_args, **_kw: (q_slice, torch.ones(q_slice.shape[0]))
        q = torch.arange(24 * 4, dtype=torch.float32).reshape(24, 4)
        fake_mgr = SimpleNamespace(
            get_simultaneous=lambda spec, *rest: (
                (torch.zeros(spec[0], dtype=spec[1]),)
                if not rest
                else (torch.zeros(spec[0], dtype=spec[1]), torch.zeros(rest[0][0], dtype=rest[0][1]))
            ),
            get_retained=lambda _k, shape, dtype: (torch.zeros(shape, dtype=dtype), True),
        )
        long_table = torch.zeros(2, 2, dtype=torch.int32)
        long_cache = torch.zeros(4, 2, 4, dtype=torch.float32)
        source_key = (
            1,
            "s0",
            q.dtype,
            q.shape[-1],
            tuple((t.data_ptr(), t.shape, t.stride()) for t in (long_cache, long_table)),
        )
        tail_geom = (PrefillRequestRange(1, 18, 24, 0, 6, 3),)
        shared = SimpleNamespace(
            flashmla_prefill_epoch=1,
            flashmla_prefill_last_group=(source_key, 1, tail_geom),
            flashmla_prefill_plans={},
            flashmla_prefill_positions={},
        )
        attn_prefill = SimpleNamespace(
            window_size=64,
            shared_state=shared,
            flashmla_prefill_workspace=SimpleNamespace(kv_rows=28, query_rows=64, index_width=128),
        )
        swa = SimpleNamespace(
            num_actual_reqs=2,
            num_reqs=2,
            query_start_loc=torch.tensor([0, 18, 24], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 18, 24], dtype=torch.int32),
            seq_lens=torch.tensor([18, 6], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([18, 6], dtype=torch.int32),
            block_table=torch.zeros(2, 2, dtype=torch.int32),
        )
        meta = SimpleNamespace(swa=swa, attention=SimpleNamespace(block_table=long_table, compress_ratio=2))
        out_buf = torch.zeros(24, 4, dtype=torch.float32)
        projector = SimpleNamespace(wo_a=_plain_layer(), wo_b=wo_b_lora)
        exec_order: list[int] = []

        def _fake_wo_a(_p, values, _scale):
            exec_order.append(values.shape[0])
            return values

        stub_calls: list[int] = []
        out_stub = torch.zeros_like(q)

        def _fake_wo(_p, values, _scale):
            stub_calls.append(values.shape[0])
            return values

        with (
            patch(
                "vllm_ascend.attention.dsa_v41_flashmla.torch.npu.current_stream",
                return_value=SimpleNamespace(npu_stream="s0"),
            ),
            patch("vllm_ascend.attention.dsa_v41_flashmla.current_workspace_manager", return_value=fake_mgr),
            patch(
                "vllm_ascend.attention.dsa_v41_flashmla._resolve_window_indices",
                return_value=(torch.zeros(24, 4, dtype=torch.int32), torch.ones(24, dtype=torch.int32)),
            ),
            patch(
                "vllm_ascend.attention.dsa_v41_flashmla.build_prefill_plan",
                return_value=SimpleNamespace(swa_segments=None, long_segments=None),
            ),
            patch("vllm_ascend.attention.dsa_v41_flashmla.combine_prefill_indices"),
            patch("vllm_ascend.attention.dsa_v41_flashmla.project_wo_a_from_fp8", side_effect=_fake_wo_a),
            patch("vllm_ascend.attention.dsa_v41_flashmla.project_wo_from_fp8", side_effect=_fake_wo),
        ):
            prefill_args = (
                attn_prefill,
                q,
                torch.arange(24, dtype=torch.int32),
                meta,
                torch.zeros(4, 2, 4),
                long_cache,
                torch.zeros(24, 4, dtype=torch.int32),
                torch.ones(24, dtype=torch.int32),
            )
            prefill_impl._prefill(*prefill_args, projector, out_buf)
            # Stub projectors without `wo_b` must fall back to per-group projection without AttributeError.
            prefill_impl._prefill(*prefill_args, SimpleNamespace(), out_stub)
        # Tail group (6 rows) ran first, head group (18 rows) ran second, and wo_b ran once on full [0..24).
        self.assertEqual(exec_order, [6, 18])
        self.assertEqual(len(wo_b_calls), 1)
        torch.testing.assert_close(wo_b_calls[0], q)
        torch.testing.assert_close(out_buf, q + 2.0 * lora_mask)
        self.assertEqual(sorted(stub_calls), [6, 18])
        torch.testing.assert_close(out_stub, q)
