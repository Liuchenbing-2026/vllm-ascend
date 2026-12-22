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
# This file is a part of the vllm-ascend project.

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.lora.utils as lora_utils
import vllm.model_executor.layers.linear as lin
from vllm.config import LoRAConfig
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.model_manager import LRUCacheLoRAModelManager
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.models import SupportsLoRA

import vllm_ascend.lora.utils as au
from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU


def _base_replicated(prefix: str, in_dim: int = 8, out_dim: int = 8) -> torch.nn.Module:
    layer = object.__new__(maybe_get_oot_by_class(lin.ReplicatedLinear))
    torch.nn.Module.__init__(layer)
    layer.__dict__.update(
        input_size=in_dim,
        output_size=out_dim,
        input_size_per_partition=in_dim,
        output_partition_sizes=[out_dim],
        tp_size=1,
        tp_rank=0,
        skip_bias_add=False,
        return_bias=False,
        bias=None,
        prefix=prefix,
        quant_method=None,
    )
    layer.weight = torch.nn.Parameter(torch.zeros(out_dim, in_dim, dtype=torch.bfloat16))
    return layer


def _fake_moe_model(*, dp_size: int = 1, multimodal: bool = False) -> torch.nn.Module:
    class _FakeModel(torch.nn.Module, SupportsLoRA):
        config = None
        is_3d_moe_weight = is_non_gated_moe = False
        embedding_modules: dict[str, str] = {}
        packed_modules_mapping: dict[str, list[str]] = {}
        lora_skip_prefixes: list[str] = []

        def get_mm_mapping(self):
            return SimpleNamespace(language_model=("language_model.",), tower_model=(), connector=())

        def get_expert_mapping(self):
            return [("experts.0.w1", "experts.0.gate_proj.", 0, "w1")]

    model, pfx = _FakeModel(), "language_model.model.layers.0" if multimodal else "model.layers.0"
    l0, l0.self_attn, l0.mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    l0.self_attn.wq_a = _base_replicated(f"{pfx}.self_attn.wq_a")
    l0.mlp.shared_experts = sh = torch.nn.Module()
    sh.down_proj = _base_replicated(f"{pfx}.mlp.shared_experts.down_proj", 4, 6)
    moe = object.__new__(maybe_get_oot_by_class(MoERunner))
    torch.nn.Module.__init__(moe)
    moe.moe_config = SimpleNamespace(
        dp_size=dp_size,
        hidden_dim=4,
        num_local_experts=2,
        num_experts=2,
        intermediate_size_per_partition=4,
        experts_per_token=1,
        is_act_and_mul=True,
        is_lora_enabled=True,
        moe_parallel_config=SimpleNamespace(tp_size=1, tp_rank=0, ep_rank=0, ep_size=1, use_ep=False),
    )
    moe.routed_experts = SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=False))
    moe._shared_experts, moe.set_lora_context, l0.mlp.experts = sh, MagicMock(), moe
    inner = torch.nn.Module()
    inner.layers = torch.nn.ModuleList([l0])
    if multimodal:
        model.language_model = torch.nn.Module()
        model.language_model.model = inner
    else:
        model.model = inner
    return model


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel, original = object(), lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (FusedMoEWithLoRA, sentinel, FusedMoE3DWithLoRA)
        au.refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected = [
            au.AscendReplicatedLinearWithLoRA,
            au.AscendGateLinearWithLoRA,
            au.AscendRowParallelLinearWithLoRA,
            au.AscendColumnParallelLinearWithLoRA,
            au.AscendMergedColumnParallelLinearWithLoRA,
            au.AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes == [*expected, sentinel]
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


def _cpu_punica():
    punica = object.__new__(PunicaWrapperNPU)
    PunicaWrapperBase.__init__(punica, 16, 2, "cpu")
    punica._single_lora_mask = None
    return punica


def _mgr(model, cfg, punica):
    vcfg = SimpleNamespace(
        lora_config=cfg,
        is_lora_enabled=True,
        parallel_config=SimpleNamespace(enable_expert_parallel=False),
        model_config=None,
    )
    with patch("vllm.lora.model_manager.get_punica_wrapper", return_value=punica):
        return LRUCacheLoRAModelManager(model, 2, 16, 32, cfg, torch.device("cpu"), vllm_config=vcfg)


def _req(aid: int, *keys: str):
    return SimpleNamespace(loaded_model=SimpleNamespace(id=aid, loras=dict.fromkeys(keys, object())))


def _guarded_worker(manager):
    worker = SimpleNamespace(_adapter_manager=manager, _load_adapter=lambda req: req.loaded_model)
    au.install_dp_moe_lora_load_guard(worker)
    return worker


def test_dp_gt1_skips_moe_wrapping_and_rejects_expert_adapters() -> None:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    from vllm_ascend.worker.v2.model_runner import NPUModelRunner

    punica = _cpu_punica()
    cfg = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2)
    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        model = _fake_moe_model(dp_size=2)
        mgr = _mgr(model, cfg, punica)
        expected_mods = {"model.layers.0.self_attn.wq_a", "model.layers.0.mlp.shared_experts.down_proj"}
        assert set(mgr.modules) == expected_mods
        assert all(isinstance(mgr.modules[k], au.AscendReplicatedLinearWithLoRA) for k in expected_mods)
        model.model.layers[0].mlp.experts.set_lora_context.assert_not_called()

        dummy = mgr.create_dummy_lora(1, 4, model.embedding_modules)
        assert set(dummy.loras) == expected_mods and mgr.add_adapter(dummy) and mgr.activate_adapter(1)

        wm = _guarded_worker(mgr)
        assert wm._load_adapter(_req(1, *expected_mods)).id == 1
        for bad in (
            "model.layers.0.mlp.experts.0.gate_proj",
            "model.layers.0.mlp.experts",
            "model.layers.0.mlp.experts.base_layer",
        ):
            with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
                wm._load_adapter(_req(2, "model.layers.0.self_attn.wq_a", bad))

        mm_wm = _guarded_worker(
            SimpleNamespace(
                model=_fake_moe_model(dp_size=2, multimodal=True),
                modules={"language_model.model.layers.0.self_attn.wq_a": object()},
                _get_text_lora_names=lambda n: ["model.layers.0.mlp.experts"] if n.endswith("experts") else [],
            )
        )
        with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
            mm_wm._load_adapter(_req(5, "model.layers.0.mlp.experts.0.gate_proj"))

        def _dp1_load(req):
            return req.loaded_model

        dp1_wm = SimpleNamespace(
            _adapter_manager=SimpleNamespace(model=_fake_moe_model(dp_size=1), modules={}), _load_adapter=_dp1_load
        )
        au.install_dp_moe_lora_load_guard(dp1_wm)
        assert dp1_wm._load_adapter is _dp1_load

        with pytest.raises(ValueError, match="experts"):
            _mgr(
                _fake_moe_model(dp_size=2),
                LoRAConfig(
                    max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2, target_modules=["experts"]
                ),
                punica,
            )

        runner = object.__new__(NPUModelRunner)
        runner.lora_manager = SimpleNamespace(marker="wm")
        with (
            patch.object(GPUModelRunner, "load_lora_model", return_value="m") as sup,
            patch("vllm_ascend.lora.utils.install_dp_moe_lora_load_guard") as guard,
        ):
            assert runner.load_lora_model("m", SimpleNamespace(), torch.device("cpu")) == "m"
        sup.assert_called_once()
        guard.assert_called_once_with(runner.lora_manager)
    finally:
        lora_utils._all_lora_classes = original


def test_unsupported_wo_a_skips_wrapping_allows_wq_a_and_rejects_wo_a_adapter() -> None:
    punica = _cpu_punica()

    def _col_wo_a(prefix: str, n_local_groups: int) -> torch.nn.Module:
        layer = object.__new__(maybe_get_oot_by_class(lin.ColumnParallelLinear))
        torch.nn.Module.__init__(layer)
        layer.__dict__.update(
            input_size=8,
            output_size=8,
            output_size_per_partition=8,
            output_partition_sizes=[8],
            tp_size=1,
            tp_rank=0,
            skip_bias_add=False,
            return_bias=False,
            gather_output=False,
            bias=None,
            prefix=prefix,
            quant_method=None,
            _ascend_dsa_n_local_groups=n_local_groups,
        )
        layer.weight = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.bfloat16))
        return layer

    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        for max_loras, fully_sharded in ((1, False), (2, False), (1, True)):
            model = _fake_moe_model(dp_size=1)
            model.model.layers[0].self_attn.wo_a = _col_wo_a("model.layers.0.self_attn.wo_a", n_local_groups=2)
            cfg = LoRAConfig(
                max_loras=max_loras,
                max_lora_rank=8,
                lora_dtype=torch.bfloat16,
                max_cpu_loras=2,
                fully_sharded_loras=fully_sharded,
            )
            with (
                patch("vllm_ascend.lora.utils.oproj_tp_enable", return_value=False),
                patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
                patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
            ):
                mgr = _mgr(model, cfg, punica)
                assert "model.layers.0.self_attn.wq_a" in mgr.modules
                assert "model.layers.0.self_attn.wo_a" not in mgr.modules

                wm = _guarded_worker(mgr)
                assert wm._load_adapter(_req(1, "model.layers.0.self_attn.wq_a")).id == 1
                with pytest.raises(NotImplementedError, match="wo_a"):
                    wm._load_adapter(_req(2, "model.layers.0.self_attn.wq_a", "model.layers.0.self_attn.wo_a"))
    finally:
        lora_utils._all_lora_classes = original


def test_finegrained_oproj_tp_guards_wo_b_and_fully_sharded_tp_moe() -> None:
    punica = _cpu_punica()

    def _row_wo_b(prefix: str) -> torch.nn.Module:
        layer = object.__new__(maybe_get_oot_by_class(lin.RowParallelLinear))
        torch.nn.Module.__init__(layer)
        layer.__dict__.update(
            input_size=8,
            input_size_per_partition=8,
            output_size=8,
            tp_size=1,
            tp_rank=0,
            skip_bias_add=False,
            return_bias=False,
            reduce_results=True,
            bias=None,
            prefix=prefix,
            quant_method=None,
            _ascend_dsa_wo_b=True,
        )
        layer.weight = torch.nn.Parameter(torch.zeros(8, 8, dtype=torch.bfloat16))
        return layer

    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        # 1. Fine-grained o_proj TP skips wrapping wo_b and rejects wo_b adapters on load.
        model_otp = _fake_moe_model(dp_size=1)
        model_otp.model.layers[0].self_attn.wo_b = _row_wo_b("model.layers.0.self_attn.wo_b")
        cfg_otp = LoRAConfig(max_loras=1, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2)
        with (
            patch("vllm_ascend.lora.utils.oproj_tp_enable", return_value=True),
            patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
            patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
        ):
            mgr_otp = _mgr(model_otp, cfg_otp, punica)
            assert "model.layers.0.self_attn.wq_a" in mgr_otp.modules
            assert "model.layers.0.self_attn.wo_b" not in mgr_otp.modules
            wm_otp = _guarded_worker(mgr_otp)
            assert wm_otp._load_adapter(_req(1, "model.layers.0.self_attn.wq_a")).id == 1
            with pytest.raises(NotImplementedError, match="wo_b"):
                wm_otp._load_adapter(_req(2, "model.layers.0.self_attn.wo_b"))

        # 2. TP > 1 + --fully-sharded-loras skips routed MoE wrapping, keeps attention, rejects routed adapters.
        model_fs = _fake_moe_model(dp_size=1)
        model_fs.model.layers[0].mlp.experts.moe_config.tp_size = 2
        model_fs.model.layers[0].mlp.experts.moe_config.moe_parallel_config.tp_size = 2
        cfg_fs = LoRAConfig(
            max_loras=1,
            max_lora_rank=16,
            lora_dtype=torch.bfloat16,
            max_cpu_loras=2,
            fully_sharded_loras=True,
        )
        with patch("vllm_ascend.lora.utils.oproj_tp_enable", return_value=False):
            mgr_fs = _mgr(model_fs, cfg_fs, punica)
            assert "model.layers.0.self_attn.wq_a" in mgr_fs.modules
            assert "model.layers.0.mlp.experts" not in mgr_fs.modules
            wm_fs = _guarded_worker(mgr_fs)
            assert wm_fs._load_adapter(_req(3, "model.layers.0.self_attn.wq_a")).id == 3
            with pytest.raises(NotImplementedError, match="fully-sharded-loras"):
                wm_fs._load_adapter(_req(4, "model.layers.0.mlp.experts.0.gate_proj"))
    finally:
        lora_utils._all_lora_classes = original


def test_ascend_gate_linear_wraps_rebinds_moe_runner_and_applies_fp32_lora() -> None:
    from vllm.lora.layers.base import BaseLayerWithLoRA
    from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase

    from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
    from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
    from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear

    def _make_gate_model():
        model = _fake_moe_model(dp_size=1)
        gate = object.__new__(AscendGateLinear)
        torch.nn.Module.__init__(gate)
        gate.input_size = 8
        gate.output_size = 8
        gate.tp_size = 1
        gate.tp_rank = 0
        gate.bias = None
        gate.skip_bias_add = False
        gate.return_bias = False
        gate.is_unquantized = True
        gate.out_dtype = torch.float32
        gate.prefix = "model.layers.0.mlp.gate"
        gate.quant_method = SimpleNamespace(
            apply=lambda layer, x, bias=None: torch.nn.functional.linear(x, layer.weight, bias)
        )
        gate.weight = torch.nn.Parameter(torch.eye(8, dtype=torch.float32))
        gate.weight_fp32 = torch.eye(8, dtype=torch.float32)
        model.model.layers[0].mlp.gate = gate
        # Alias gate on MoERunner just like DeepseekV41MoE -> FusedMoEFactory(gate=self.gate).
        model.model.layers[0].mlp.experts.gate = gate
        model.model.layers[0].mlp.experts._gate = gate
        return model

    original = lora_utils._all_lora_classes
    try:
        au.refresh_all_lora_classes()
        for max_loras, expected_cls in (
            (1, au.AscendReplicatedLinearWithLoRA),
            (2, au.AscendGateLinearWithLoRA),
        ):
            model = _make_gate_model()
            punica = object.__new__(PunicaWrapperNPU)
            PunicaWrapperBase.__init__(punica, 8, 4, torch.device("cpu"))
            punica._single_lora_slot = False
            punica._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=torch.bfloat16) if max_loras == 1 else None
            punica._token_lora_indices = torch.tensor([0, -1], dtype=torch.long)
            punica.no_lora = False
            punica.is_prefill = False
            punica._use_torch_ops = True
            from vllm.lora.ops.torch_ops import bgmv_expand, bgmv_expand_slice, bgmv_shrink

            from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS

            punica._max_num_batched_tokens = 8
            punica._lora_shrink_buffers = {}
            punica._wrapper_id = next(_LORA_WRAPPER_IDS)
            _LORA_WRAPPERS[punica._wrapper_id] = punica
            punica.bgmv_shrink = bgmv_shrink
            punica.bgmv_expand = bgmv_expand
            punica.bgmv_expand_slice = bgmv_expand_slice

            cfg = LoRAConfig(max_loras=max_loras, max_lora_rank=8, lora_dtype=torch.bfloat16, max_cpu_loras=2)
            with (
                patch("vllm_ascend.lora.utils.oproj_tp_enable", return_value=False),
                patch("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported"),
                patch("vllm_ascend.lora.fused_moe._get_lora_device", return_value=torch.device("cpu")),
                patch(
                    "vllm_ascend.lora.utils.maybe_get_oot_by_class",
                    side_effect=lambda c: AscendGateLinear if c is au.GateLinear else maybe_get_oot_by_class(c),
                ),
            ):
                mgr = _mgr(model, cfg, punica)
                assert "model.layers.0.mlp.gate" in mgr.modules
                wrapped_gate = mgr.modules["model.layers.0.mlp.gate"]
                assert isinstance(wrapped_gate, expected_cls) and isinstance(wrapped_gate, BaseLayerWithLoRA)

                # Rebind aliased MoERunner.gate when load guard installs.
                from vllm_ascend.lora.fused_moe import uses_precast_router_weight

                _guarded_worker(mgr)
                runner = model.model.layers[0].mlp.experts.base_layer
                assert runner.gate is wrapped_gate and runner._gate is wrapped_gate
                assert not uses_precast_router_weight(wrapped_gate)

                # Set LoRA weights and verify FP32 router logits include LoRA delta for active row only.
                lora_a = torch.ones(8, 8, dtype=torch.bfloat16)
                lora_b = torch.ones(8, 8, dtype=torch.bfloat16) * 0.25
                wrapped_gate.set_lora(0, lora_a, lora_b)
                x = torch.zeros(2, 8, dtype=torch.bfloat16)
                x[0, 0] = 1.0
                x[1, 1] = 1.0
                out = AscendMoERunner._compute_router_logits(runner, x, x)
                assert out.dtype == torch.float32
                expected_row0 = torch.full((8,), 2.0, dtype=torch.float32)
                expected_row0[0] = 3.0
                expected_row1 = torch.zeros(8, dtype=torch.float32)
                expected_row1[1] = 1.0
                torch.testing.assert_close(out[0], expected_row0)
                torch.testing.assert_close(out[1], expected_row1)

                # SP=True with TP=2 and odd token count (3 active tokens padded to 4):
                # rank 0 sees tokens [0 (LoRA), 1 (Base)], rank 1 sees [2 (Base), pad].
                if max_loras == 1:
                    punica._single_lora_mask = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.bfloat16)
                    punica._token_lora_indices = torch.tensor([0, -1, -1], dtype=torch.long)
                    full_x = torch.zeros(4, 8, dtype=torch.bfloat16)
                    full_x[0, 0] = 1.0
                    full_x[1, 1] = 1.0
                    full_x[2, 2] = 1.0
                    runner.moe_config.is_sequence_parallel = True
                    with (
                        patch(
                            "vllm_ascend.lora.fused_moe.tensor_model_parallel_all_gather",
                            return_value=full_x,
                        ) as mock_ag,
                        patch(
                            "vllm_ascend.lora.fused_moe._EXTRA_CTX",
                            SimpleNamespace(num_tokens=3),
                        ),
                    ):
                        for tp_rank, shard in ((0, full_x[:2]), (1, full_x[2:])):
                            runner.moe_config.tp_group = SimpleNamespace(world_size=2, rank_in_group=tp_rank)
                            sp_out = AscendMoERunner._compute_router_logits(runner, shard, shard)
                            assert sp_out.dtype == torch.float32 and sp_out.shape == (2, 8)
                            if tp_rank == 0:
                                torch.testing.assert_close(sp_out[0], expected_row0)
                                torch.testing.assert_close(sp_out[1], expected_row1)
                            else:
                                expected_row2 = torch.zeros(8, dtype=torch.float32)
                                expected_row2[2] = 1.0
                                torch.testing.assert_close(sp_out[0], expected_row2)
                                torch.testing.assert_close(sp_out[1], torch.zeros(8, dtype=torch.float32))
                        assert mock_ag.call_count == 2
                        # Reusing already-gathered shared input skips redundant all_gather.
                        reused = AscendMoERunner._apply_router_linear(runner, full_x[2:], gathered_input=full_x)
                        assert mock_ag.call_count == 2 and reused.shape == (2, 8)
    finally:
        lora_utils._all_lora_classes = original
