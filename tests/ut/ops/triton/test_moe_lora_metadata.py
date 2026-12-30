# SPDX-License-Identifier: Apache-2.0
import inspect
from contextlib import ExitStack
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch

import vllm_ascend.ops.triton.moe_lora_metadata as mlm
from vllm_ascend.ascend_forward_context import MoECommType
from vllm_ascend.lora import fused_moe, quant_moe, triton_ops
from vllm_ascend.lora.custom_layer import AscendDeepseekV4GroupedWoAWithLoRA
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.quantization.quant_type import QuantType
from vllm_ascend.utils import AscendDeviceType

M_OPS = ("scatter_permute_lora_indices", "build_allgather_moe_lora_indices", "build_moe_lora_indices_inplace")
C_OPS_A = ("moe_lora_active_dynamic_quant", "moe_lora_active_swiglu_dynamic_quant")
C_OPS_B = ("moe_lora_w13_shrink_expand_swiglu_dynamic_quant", "moe_lora_w13_expand_swiglu_dynamic_quant")
C_OPS = (*C_OPS_A, *C_OPS_B, "moe_lora_w2_expand_add", "moe_lora_w2_shrink_expand_add")


def _z(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.zeros(shape, dtype=dtype)


def _punica() -> PunicaWrapperNPU:
    w = PunicaWrapperNPU.__new__(PunicaWrapperNPU)
    w._use_torch_ops, w._use_triton_lora, w._single_lora_slot = False, True, True
    w._max_num_batched_tokens, w.no_lora = 16, False
    w.bgmv_shrink = w._default_bgmv_shrink = triton_ops.bgmv_shrink
    w.bgmv_expand_slice = w._default_bgmv_expand_slice = triton_ops.bgmv_expand_slice
    w._token_lora_indices, w._single_lora_mask = torch.zeros(16, dtype=torch.long), torch.ones((16, 1))
    return w


def test_triton_ops_layout_grid_cap_and_guards() -> None:
    assert all(hasattr(torch.ops.vllm, name) for name in (*M_OPS, *C_OPS))
    assert "all_slot0_active" not in inspect.signature(mlm.build_allgather_moe_lora_indices).parameters
    bf16, i64, f32 = torch.bfloat16, torch.int64, torch.float32
    x, gu, gl, idx = _z(4, 16), _z(4, 32), torch.tensor([2, 2], dtype=i64), _z(4, dtype=i64)
    a, b, bp = _z(2, 4, 16), _z(2, 16, 4), _z(2, 2, 16, 4)
    q, s = mlm._moe_lora_active_dynamic_quant_fake(x, gl, 1)
    act, q2, s2 = mlm._moe_lora_active_swiglu_dynamic_quant_fake(gu, gl, 1, 7.0)
    f1 = mlm._moe_lora_w13_shrink_expand_swiglu_dynamic_quant_fake(x, gu, a, a, b, b, idx, idx, gl, 1, 7.0)
    f2 = mlm._moe_lora_w13_expand_swiglu_dynamic_quant_fake(gu, _z(4, 8, dtype=f32), b, b, idx, gl, 1, 7.0)
    assert (q.shape, q.dtype, s.dtype, f1[0].shape, f2[1].shape) == ((4, 16), torch.int8, f32, (4, 16), (4, 16))
    assert (act.shape, act.dtype, q2.dtype, s2.shape) == ((4, 16), bf16, torch.int8, (4,))
    assert mlm.moe_lora_active_dynamic_quant(_z(0, 16), gl, 1)[0].shape == (0, 16)
    assert torch.equal(mlm.scatter_permute_lora_indices(_z(0, dtype=i64), idx[:2]), torch.tensor([-1, -1]))
    tr = SimpleNamespace(cdiv=lambda n, d: (n + d - 1) // d, next_power_of_2=lambda n: 1 << max(n - 1, 0).bit_length())
    fk = MagicMock()
    with ExitStack() as st:
        st.enter_context(patch.object(mlm, "HAS_TRITON", False))
        pytest.raises(RuntimeError, mlm.moe_lora_active_dynamic_quant, x, gl, 1)
        st.enter_context(patch.object(mlm, "HAS_TRITON", True))
        st.enter_context(patch.object(mlm, "triton", tr, create=True))
        st.enter_context(patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A2))
        pytest.raises(NotImplementedError, mlm.moe_lora_active_dynamic_quant, x, gl, 1)
        st.enter_context(patch.object(mlm, "get_ascend_device_type", return_value=AscendDeviceType.A3))
        b0, b1 = bp[:, 0], bp[:, 1].contiguous()
        for fn, args, msg in (
            (mlm.moe_lora_w13_expand_swiglu_dynamic_quant, (gu, _z(4, 8, dtype=f32), b0, b1, idx, gl, 1, 0.0), "str"),
            (mlm.moe_lora_w2_expand_add, (x, _z(4, 4), b, idx, gl, 1), "float32"),
            (mlm.moe_lora_w2_expand_add, (x.t(), _z(16, 4, dtype=f32), _z(2, 4, 4), _z(16, dtype=i64), gl, 1), "cont"),
            (mlm.moe_lora_w2_expand_add, (x, _z(4, 4, dtype=f32), b, idx[:2], gl, 1), "length"),
            (mlm.moe_lora_w2_shrink_expand_add, (x.t(), x, a, b, idx, idx, gl, 1), "cont"),
            (mlm.moe_lora_w2_shrink_expand_add, (x, _z(2, 16), a, b, idx, idx, gl, 1), "rows"),
        ):
            with pytest.raises(ValueError, match=msg):
                fn(*args)
        st.enter_context(patch.object(mlm, "_scatter_permute_lora_indices_kernel", fk, create=True))
        mlm.scatter_permute_lora_indices(_z(4, dtype=i64), _z(4_200_000, dtype=i64), 1)
        assert fk.__getitem__.call_args.args == ((65535,),)


def test_p1_alltoall_padding_a3_boundary_and_packed_parity() -> None:
    torch.manual_seed(0)
    w = _punica()
    w._token_lora_indices, w.indices_len = torch.tensor([0, 0, -1, 1, -1], dtype=torch.long), [5, 0, 0, 0]
    npu_t = MagicMock(spec=torch.Tensor, device=SimpleNamespace(type="npu"), shape=(5,), ndim=1, dtype=torch.long)
    npu_t.numel.return_value, npu_t.is_contiguous.return_value = 5, True
    a3, a2, a5, fm = AscendDeviceType.A3, AscendDeviceType.A2, AscendDeviceType.A5, "vllm_ascend.lora.fused_moe"
    cases = ((a3, True, [0, 0, -1, 1], [-1] * 4), (a2, False, [0, 0, -1], [1, -1]), (a5, False, [0, 0, -1], [1, -1]))
    e0, tk, rp, neg4 = _z(0, dtype=torch.long), _z(2, 2), torch.arange(4), torch.full((4,), -1)
    pre, post = fused_moe.preprocess_lora_indices, fused_moe.postprocess_lora_indices
    with patch(f"{fm}.HAS_TRITON", True):
        for dev, exp_ok, r0, r1 in cases:
            with patch(f"{fm}.get_ascend_device_type", return_value=dev):
                assert fused_moe._is_a3_triton_moe_lora_ready(npu_t) is exp_ok
                for rank, exp_slots in ((0, r0), (1, r1)):
                    c = SimpleNamespace(punica_wrapper=w)
                    fused_moe.prepare_lora_indices(c, num_tokens=8, pad_size=0, tp_size=2, tp_rank=rank)
                    assert torch.equal(c.split_lora_indices, torch.tensor(exp_slots))
                ec = SimpleNamespace(split_lora_indices=e0, exchanged_lora_indices=e0)
                pre(ec, topk_ids=tk, reversed_permutation_mapping=rp)
                post(ec, reversed_permutation_mapping=rp)
                exp_e = neg4 if dev == a3 else e0
                assert torch.equal(ec.permuted_lora_indices, exp_e) and torch.equal(ec.exchanged_lora_indices, exp_e)
    bf16 = torch.bfloat16
    a_p, b_p = torch.randn(1, 2, 2, 4, 16, dtype=bf16), torch.randn(1, 2, 2, 6, 4, dtype=bf16)
    x, y_p = torch.randn(3, 16, dtype=bf16), torch.randn(3, 12, dtype=bf16)
    y_ref, y_a2, en = y_p.clone(), y_p.clone(), torch.tensor([1])
    kw = {"expert_ids": torch.tensor([0, 1, 0]), "adapter_enabled": en, "token_lora_mapping": torch.tensor([0, -1, 0])}
    a_s, b_s = (a_p[:, :, 0], a_p[:, :, 1]), (b_p[:, :, 0], b_p[:, :, 1])
    a_c, b_c = (a_s[0].contiguous(), a_s[1].contiguous()), (b_s[0].contiguous(), b_s[1].contiguous())
    with patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=a2):
        assert w.add_lora_fused_moe(y_a2, x, a_c, b_c, **kw) is not None
    with ExitStack() as st:
        st.enter_context(patch("vllm_ascend.lora.punica_npu.get_ascend_device_type", return_value=a3))
        st.enter_context(patch(f"{fm}.get_ascend_device_type", return_value=a3))
        built = w.add_lora_fused_moe(y_p, x, a_s, b_s, lora_a_packed=a_p, lora_b_packed=b_p, **kw)
        w.add_lora_fused_moe(y_ref, x, a_s, b_s, **kw)
        torch.testing.assert_close(y_p, y_ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(y_p, y_a2, atol=2e-2, rtol=2e-2)
        assert built is not None and built[3] == 2 and built[2] is not None and built[2].numel() == 6
        a2a = SimpleNamespace(punica_wrapper=w, local_num_experts=2, adapter_enabled=en, w13_lora_a_stacked=a_c)
        a2a.w13_lora_b_stacked, a2a.precomputed_moe_lora_indices, gl2 = b_c, None, torch.tensor([2, 1])
        for ex, exp_nz in ((torch.zeros(3, dtype=torch.long), True), (torch.full((3,), -1, dtype=torch.long), False)):
            a2a.exchanged_lora_indices, yf = ex, torch.zeros(3, 12, dtype=bf16)
            rf = fused_moe._recover_moe_lora_routing_all2all(a2a, gl2)
            assert a2a.precomputed_moe_lora_indices is None and torch.equal(a2a.exchanged_lora_indices, ex)
            fused_moe.moe_lora_apply_w13(a2a, gate_up_out=yf, hidden_states=x, lora_routing=rf)
            assert bool(torch.count_nonzero(yf) > 0) is exp_nz and a2a.precomputed_moe_lora_indices is not None
        a64, b64 = _z(1, 2, 2, 64, 160, dtype=bf16), _z(1, 2, 2, 6, 64, dtype=bf16)
        s64 = ((a64[:, :, 0], a64[:, :, 1]), (b64[:, :, 0], b64[:, :, 1]))
        y64, x64 = _z(3, 12, dtype=bf16), _z(3, 160, dtype=bf16)
        r64 = w.add_lora_fused_moe(y64, x64, *s64, lora_a_packed=a64, lora_b_packed=b64, **kw)
        assert r64 is not None and r64[2] is None
        m = fused_moe.AscendFusedMoEWithLoRA.__new__(fused_moe.AscendFusedMoEWithLoRA)
        m._w13_slices, m.moe_config = 2, SimpleNamespace(in_dtype=bf16)
        m.w13_lora_a_stacked, m.w13_lora_b_stacked = s64[0], s64[1]
        st.enter_context(patch.object(fused_moe.FusedMoEWithLoRA, "_create_lora_b_weights"))
        m._create_lora_b_weights(1, MagicMock(max_lora_rank=64))
        assert m._w13_lora_a_packed is None and m._w13_lora_b_packed is None
        ly = AscendDeepseekV4GroupedWoAWithLoRA.__new__(AscendDeepseekV4GroupedWoAWithLoRA)
        la, lb = (torch.randn(1, 1, 4, 8),), (torch.randn(1, 1, 6, 4),)
        ly.lora_a_stacked, ly.lora_b_stacked, ly.lora_b_packed = la, lb, lb[0].transpose(-1, -2).contiguous()
        yp, yu, xl = torch.zeros(2, 6), torch.zeros(2, 6), torch.randn(2, 8)
        w._lora_linear_matmul(yp, xl, la, lb, 1.0, (6,), None, ly.lora_b_packed, True)
        w._lora_linear_matmul(yu, xl, la, lb, 1.0, (6,), None, None, True)
        torch.testing.assert_close(yp, yu)
        ly.reset_lora(0)
        assert torch.count_nonzero(ly.lora_b_packed) == 0


@pytest.mark.parametrize("mode", ["tok127", "tok128_w2", "tok161_both", "cube_fb", "r32_sw", "non_a3"])
def test_quant_moe_stage_e2_e3_thresholds_and_fp32_cube(mode: str) -> None:
    is_a3, r32 = mode != "non_a3", mode == "r32_sw"
    est_tok = {"tok127": 127, "tok128_w2": 128, "tok161_both": 161, "cube_fb": 161}.get(mode, 4)
    rows, h, inter, n_exp, rank = est_tok * 2, 16, 16, 2, (32 if r32 else 8)
    hs, gu, gl = _z(rows, h), _z(rows, 2 * inter), torch.tensor([est_tok, est_tok], dtype=torch.int64)
    w13_a, w13_b = _z(1, n_exp, 2, rank, h), _z(1, n_exp, 2, inter, rank)
    w2_a, w2_b = _z(1, n_exp, rank, inter), _z(1, n_exp, h, rank)
    ctx = SimpleNamespace(punica_wrapper=_punica(), ep_size=2, top_k=2, w13_lora_a_packed=w13_a)
    ctx.w13_lora_b_packed, ctx.w13_lora_a_gmm = w13_b, w13_a.view(n_exp, 2 * rank, h).transpose(1, 2)
    ctx.w2_lora_a_gmm, ctx.w2_lora_b_flat = w2_a.view(n_exp, rank, inter).transpose(1, 2), (w2_b.view(n_exp, h, rank),)
    ctx.w2_lora_a_flat = (w2_a.view(n_exp, rank, inter),)
    ctx.precomputed_moe_lora_indices = None
    qm = MagicMock(use_expert_weight_list=False, act_quant_type=torch.int8)
    qm.apply_gmm1.return_value, qm.apply_gmm2.return_value = gu, _z(rows, h)
    qm.apply_act_quant.return_value = (_z(rows, inter, dtype=torch.int8), torch.ones(rows))
    inp: Any = SimpleNamespace(hidden_states=hs, dynamic_scale=None, group_list=gl, group_list_type=1, layer=object())
    inp.quant = SimpleNamespace(quant_type=QuantType.W4A8, is_per_channel_weight=True)
    inp.lora_context, inp.expanded_row_idx, inp.topk_scales = ctx, torch.arange(rows), None
    inp.topk_ids, inp.activation, inp.weights = _z(est_tok, 2, dtype=torch.int64), "silu", None
    inp.swiglu_limit = None if mode == "tok127" else 7.0
    act = (_z(rows, inter), _z(rows, inter, dtype=torch.int8), torch.ones(rows))
    q_rv = (_z(rows, h, dtype=torch.int8), torch.ones(rows))
    op_rv = dict(zip(C_OPS, (q_rv, act, act, act, None, None), strict=True))
    qm_m, mlp_m = "vllm_ascend.lora.quant_moe", "vllm_ascend.ops.fused_moe.moe_mlp"

    def _rec(*_, **__):
        ctx.precomputed_moe_lora_indices = (_z(rows, dtype=torch.int64), None, None, n_exp)
        return (_z(rows), _z(rows))

    def _gmm(x, weight, output_dtype=None, **_):
        assert output_dtype == torch.float32
        return [_z(x[0].shape[0], weight[0].shape[2], dtype=torch.bfloat16 if mode == "cube_fb" else torch.float32)]

    with ExitStack() as st:
        st.enter_context(patch(f"{qm_m}._EXTRA_CTX", SimpleNamespace(moe_comm_type=MoECommType.ALLGATHER)))
        st.enter_context(patch(f"{qm_m}.get_current_vllm_config_or_none", return_value=None))
        st.enter_context(patch(f"{qm_m}._is_a3_triton_moe_lora_ready", return_value=is_a3))
        st.enter_context(patch(f"{mlp_m}._unified_apply_activation", return_value=act[0]))
        st.enter_context(patch(f"{mlp_m}.maybe_record_event", return_value=None))
        st.enter_context(patch(f"{qm_m}._recover_moe_lora_routing_allgather", side_effect=_rec))
        st.enter_context(patch(f"{qm_m}.torch_npu.npu_grouped_matmul", side_effect=_gmm))
        hk = ("moe_lora_apply_w13", "moe_lora_apply_w2", "reset_lora_indices")
        hooks = {k: st.enter_context(patch(f"{qm_m}.{k}")) for k in hk}
        ops = {k: st.enter_context(patch.object(torch.ops.vllm, k, return_value=v)) for k, v in op_rv.items()}
        quant_moe.quant_apply_mlp_with_moe_lora(mlp_compute_input=inp, quant_method=qm)
        w2_c, w2_1l = mode in ("tok128_w2", "tok161_both"), mode in ("tok127", "cube_fb", "r32_sw")
        w2_f, f13 = w2_c or w2_1l, mode in ("tok127", "tok128_w2", "cube_fb")
        assert [ops[k].called for k in C_OPS] == [is_a3, r32, f13, mode == "tok161_both", w2_c, w2_1l]
        assert (hooks["moe_lora_apply_w2"].called, hooks["reset_lora_indices"].called) == (not w2_f, w2_f)
        if mode == "tok127":
            hooks["reset_lora_indices"].reset_mock()
            qm.apply_gmm2.side_effect = RuntimeError("boom")
            pytest.raises(RuntimeError, quant_moe.quant_apply_mlp_with_moe_lora, mlp_compute_input=inp, quant_method=qm)
            hooks["reset_lora_indices"].assert_called_once()


def test_p2_validation_and_jit_warmup_registration(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify odd width on zero-row inputs, adapter_enabled dtype guard, and JitWarmupRegistry hook."""
    gl = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError, match="even width"):
        mlm.moe_lora_active_swiglu_dynamic_quant(torch.empty(0, 5, dtype=torch.bfloat16), gl)
    with pytest.raises(ValueError, match="Incompatible gate_up shape"):
        mlm.moe_lora_w13_shrink_expand_swiglu_dynamic_quant(
            torch.empty(0, 8, dtype=torch.bfloat16),
            torch.empty(0, 5, dtype=torch.bfloat16),
            torch.empty(1, 2, 8, dtype=torch.bfloat16),
            torch.empty(1, 2, 8, dtype=torch.bfloat16),
            torch.empty(1, 2, 2, dtype=torch.bfloat16),
            torch.empty(1, 2, 2, dtype=torch.bfloat16),
            torch.empty(0, dtype=torch.int64),
            torch.empty(0, dtype=torch.int64),
            gl,
        )
    with pytest.raises(ValueError, match="adapter_enabled must have"):
        mlm.build_moe_lora_indices_inplace(
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.ones(1, dtype=torch.float32),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(1, dtype=torch.int64),
            torch.zeros(2, dtype=torch.int64),
            1,
            False,
            False,
            False,
        )
    if mlm.HAS_TRITON:
        layer = SimpleNamespace(
            local_num_experts=4,
            w13_lora_a_stacked=(torch.empty(1, 4, 8, 512, dtype=torch.bfloat16),),
            w13_lora_b_stacked=(torch.empty(1, 4, 256, 8, dtype=torch.bfloat16),),
        )
        runner = SimpleNamespace(
            vllm_config=SimpleNamespace(
                lora_config=SimpleNamespace(max_lora_rank=8),
                model_config=SimpleNamespace(dtype=torch.bfloat16),
            ),
            model=SimpleNamespace(modules=lambda: [layer]),
        )
        monkeypatch.setattr(mlm, "get_ascend_device_type", lambda: AscendDeviceType.A3)
        calls: list[str] = []
        for name in (
            "_ACTIVE_DYNAMIC_QUANT_1PASS_KERNEL",
            "_ACTIVE_SWIGLU_QUANT_1PASS_KERNEL",
            "_W13_SHRINK_EXPAND_SWIGLU_KERNEL",
            "_W2_SHRINK_EXPAND_ADD_KERNEL",
        ):
            monkeypatch.setattr(getattr(mlm, name), "register_warmup", lambda *_a, _n=name, **_k: calls.append(_n))
        assert mlm.register_moe_lora_triton_warmup(runner) == 4 and len(calls) == 4
        k32 = mlm._W2_SHRINK_EXPAND_ADD_KERNEL.dispatch(
            dtype=torch.bfloat16, rank=32, num_local_experts=4, group_list_is_cumsum=False
        )
        k16 = mlm._W2_SHRINK_EXPAND_ADD_KERNEL.dispatch(
            dtype=torch.bfloat16, rank=16, num_local_experts=4, group_list_is_cumsum=False
        )
        assert (k32.block_h, k32.block_n) == (128, 128) and (k16.block_h, k16.block_n) == (256, 256)
