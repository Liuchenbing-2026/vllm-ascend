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
from typing import Any
from unittest.mock import MagicMock, patch

import pytest
import torch
import vllm.lora.utils as lora_utils
import vllm.model_executor.layers.linear as lin
from vllm.config import LoRAConfig
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.model_manager import LRUCacheLoRAModelManager
from vllm.lora.ops.torch_ops import bgmv_expand, bgmv_expand_slice, bgmv_shrink
from vllm.lora.punica_wrapper.punica_base import PunicaWrapperBase
from vllm.model_executor.custom_op import maybe_get_oot_by_class
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.models import SupportsLoRA

from vllm_ascend.lora.fused_moe import AscendFusedMoE3DWithLoRA, AscendFusedMoEWithLoRA, uses_precast_router_weight
from vllm_ascend.lora.lora_ops import _LORA_WRAPPER_IDS, _LORA_WRAPPERS
from vllm_ascend.lora.punica_npu import PunicaWrapperNPU
from vllm_ascend.lora.utils import (
    AscendColumnParallelLinearWithLoRA,
    AscendGateLinearWithLoRA,
    AscendMergedColumnParallelLinearWithLoRA,
    AscendMergedQKVParallelLinearWithLoRA,
    AscendReplicatedLinearWithLoRA,
    AscendRowParallelLinearWithLoRA,
    GateLinear,
    install_dp_moe_lora_load_guard,
    refresh_all_lora_classes,
)
from vllm_ascend.ops.fused_moe.fused_moe import AscendMoERunner
from vllm_ascend.ops.fused_moe.gate_linear import AscendGateLinear


def test_refresh_all_lora_classes_prepends_ascend_wrappers() -> None:
    sentinel = object()
    original = lora_utils._all_lora_classes
    try:
        lora_utils._all_lora_classes = (FusedMoEWithLoRA, sentinel, FusedMoE3DWithLoRA)
        refresh_all_lora_classes()
        classes = list(lora_utils._all_lora_classes)
        expected_prefix = [
            AscendReplicatedLinearWithLoRA,
            AscendGateLinearWithLoRA,
            AscendRowParallelLinearWithLoRA,
            AscendColumnParallelLinearWithLoRA,
            AscendMergedColumnParallelLinearWithLoRA,
            AscendMergedQKVParallelLinearWithLoRA,
            AscendFusedMoEWithLoRA,
            AscendFusedMoE3DWithLoRA,
        ]
        assert classes[: len(expected_prefix)] == expected_prefix
        assert classes[-1] is sentinel
        # Upstream model_manager still matches the GPU class names.
        assert AscendFusedMoEWithLoRA.__name__ == "FusedMoEWithLoRA"
        assert AscendFusedMoE3DWithLoRA.__name__ == "FusedMoE3DWithLoRA"
    finally:
        lora_utils._all_lora_classes = original


def _lin(base_cls, prefix: str, i: int = 8, o: int = 8, **kw) -> torch.nn.Module:
    lyr = object.__new__(maybe_get_oot_by_class(base_cls))
    torch.nn.Module.__init__(lyr)
    d: dict[str, Any] = dict(input_size=i, output_size=o, input_size_per_partition=i, output_size_per_partition=o)
    d |= {"tp_size": 1, "tp_rank": 0, "output_partition_sizes": [o], "skip_bias_add": False, "return_bias": False}
    d |= {"gather_output": False, "reduce_results": True, "bias": None, "prefix": prefix, "quant_method": None}
    lyr.__dict__.update(d, **kw)
    lyr.weight = torch.nn.Parameter(torch.zeros(o, i, dtype=torch.bfloat16))
    return lyr


def _model(*, dp: int = 1, tp: int = 1, with_gate: bool = False) -> torch.nn.Module:
    class _M(torch.nn.Module, SupportsLoRA):
        config, is_3d_moe_weight, is_non_gated_moe = None, False, False
        embedding_modules: dict[str, str] = {}
        packed_modules_mapping: dict[str, list[str]] = {}
        lora_skip_prefixes: list[str] = []
        get_expert_mapping = lambda s: [("experts.0.w1", "experts.0.gate_proj.", 0, "w1")]

    m, pfx = _M(), "model.layers.0"
    l0, l0.self_attn, l0.mlp = torch.nn.Module(), torch.nn.Module(), torch.nn.Module()
    l0.self_attn.wq_a = _lin(lin.ReplicatedLinear, f"{pfx}.self_attn.wq_a")
    l0.mlp.shared_experts = sh = torch.nn.Module()
    sh.down_proj = _lin(lin.ReplicatedLinear, f"{pfx}.mlp.shared_experts.down_proj", 4, 6)
    moe = object.__new__(maybe_get_oot_by_class(MoERunner))
    torch.nn.Module.__init__(moe)
    par = SimpleNamespace(tp_size=tp, tp_rank=0, ep_rank=0, ep_size=1, use_ep=False)
    mc: dict[str, Any] = dict(dp_size=dp, tp_size=tp, hidden_dim=4, num_local_experts=2, num_experts=2)
    mc |= dict(experts_per_token=1, intermediate_size_per_partition=4, is_act_and_mul=True, is_lora_enabled=True)
    moe.moe_config = SimpleNamespace(**mc, moe_parallel_config=par)
    moe.routed_experts = SimpleNamespace(quant_method=SimpleNamespace(is_monolithic=False))
    moe._shared_experts, moe.set_lora_context, l0.mlp.experts = sh, MagicMock(), moe
    if with_gate:
        qm = SimpleNamespace(apply=lambda lyr, x, bias=None: torch.nn.functional.linear(x, lyr.weight, bias))
        g = _lin(AscendGateLinear, f"{pfx}.mlp.gate", is_unquantized=True, out_dtype=torch.float32, quant_method=qm)
        g.weight, g.weight_fp32 = torch.nn.Parameter(torch.eye(8)), torch.eye(8)
        l0.mlp.gate = moe.gate = moe._gate = g
    m.model = torch.nn.Module()
    m.model.layers = torch.nn.ModuleList([l0])
    return m


def _mgr(m, p, ml=1, r=8, **kw):
    cfg = LoRAConfig(max_loras=ml, max_lora_rank=r, lora_dtype=torch.bfloat16, max_cpu_loras=2, **kw)
    par = SimpleNamespace(enable_expert_parallel=False)
    vcfg = SimpleNamespace(lora_config=cfg, is_lora_enabled=True, parallel_config=par, model_config=None)
    with patch("vllm.lora.model_manager.get_punica_wrapper", return_value=p):
        return LRUCacheLoRAModelManager(m, 2, 16, 32, cfg, torch.device("cpu"), vllm_config=vcfg)


def test_dp_unsupported_filtering_and_gate_fp32_sp_lora(monkeypatch) -> None:
    p = object.__new__(PunicaWrapperNPU)
    PunicaWrapperBase.__init__(p, 16, 2, "cpu")
    pd = {"_single_lora_slot": False, "_single_lora_mask": None, "_token_lora_indices": torch.tensor([0, -1])}
    pd |= {"no_lora": False, "is_prefill": False, "_use_torch_ops": True, "_max_num_batched_tokens": 8}
    pd |= {"_lora_shrink_buffers": {}, "_wrapper_id": next(_LORA_WRAPPER_IDS), "bgmv_shrink": bgmv_shrink}
    p.__dict__.update(pd, bgmv_expand=bgmv_expand, bgmv_expand_slice=bgmv_expand_slice)
    _LORA_WRAPPERS[p._wrapper_id] = p
    req = lambda i, *ks: SimpleNamespace(loaded_model=SimpleNamespace(id=i, loras=dict.fromkeys(ks, object())))

    def guard(mgr):
        w = SimpleNamespace(_adapter_manager=mgr, _load_adapter=lambda r: r.loaded_model)
        install_dp_moe_lora_load_guard(w)
        return w

    orig, pfx = lora_utils._all_lora_classes, "model.layers.0"
    monkeypatch.setattr("vllm_ascend.lora.fused_moe._assert_ascend_moe_lora_supported", lambda *a, **k: None)
    monkeypatch.setattr("vllm_ascend.lora.fused_moe._get_lora_device", lambda *a, **k: torch.device("cpu"))
    try:
        refresh_all_lora_classes()
        g_col = next(
            c for c in lora_utils._all_lora_classes if c.__name__.endswith("GuardedColumnParallelLinearWithLoRA")
        )
        c_ok = _lin(lin.ColumnParallelLinear, f"{pfx}.self_attn.wq_a")
        c_bad = _lin(lin.ColumnParallelLinear, f"{pfx}.self_attn.wo_a", _ascend_dsa_n_local_groups=2)
        c2 = LoRAConfig(max_loras=2, max_lora_rank=8, lora_dtype=torch.bfloat16)
        assert g_col.can_replace_layer(c_ok, c2, [], None) and not g_col.can_replace_layer(c_bad, c2, [], None)
        assert g_col.can_replace_layer(source_layer=c_ok, lora_config=c2, packed_modules_list=[], model_config=None)
        m, exp = _model(dp=2), {f"{pfx}.self_attn.wq_a", f"{pfx}.mlp.shared_experts.down_proj"}
        mgr = _mgr(m, p)
        assert set(mgr.modules) == exp and all(isinstance(mgr.modules[k], AscendReplicatedLinearWithLoRA) for k in exp)
        m.model.layers[0].mlp.experts.set_lora_context.assert_not_called()
        wm = guard(mgr)
        assert wm._load_adapter(req(1, *exp)).id == 1
        for bad in (f"{pfx}.mlp.experts.0.gate_proj", f"{pfx}.mlp.experts", f"{pfx}.mlp.experts.base_layer"):
            with pytest.raises(NotImplementedError, match="data_parallel_size > 1"):
                wm._load_adapter(req(2, f"{pfx}.self_attn.wq_a", bad))
        cases: tuple[tuple[str | None, Any, dict[str, Any], bool, int, bool, str], ...] = (
            ("wo_a", lin.ColumnParallelLinear, {"_ascend_dsa_n_local_groups": 2}, False, 1, False, "wo_a"),
            ("wo_b", lin.RowParallelLinear, {"_ascend_dsa_wo_b": True}, True, 1, False, "wo_b"),
            (None, None, {}, False, 2, True, "fully-sharded-loras"),
        )
        for attr, cls, extra, otp, tp, fs, match in cases:
            mc_m = _model(dp=1, tp=tp)
            bad = f"{pfx}.self_attn.{attr}" if attr else f"{pfx}.mlp.experts.0.gate_proj"
            if attr:
                setattr(mc_m.model.layers[0].self_attn, attr, _lin(cls, bad, **extra))
            monkeypatch.setattr("vllm_ascend.lora.utils.oproj_tp_enable", lambda v=otp: v)
            mc = _mgr(mc_m, p, ml=1, r=16, fully_sharded_loras=fs)
            assert f"{pfx}.self_attn.wq_a" in mc.modules and (bad if attr else f"{pfx}.mlp.experts") not in mc.modules
            with pytest.raises(NotImplementedError, match=match):
                guard(mc)._load_adapter(req(2, f"{pfx}.self_attn.wq_a", bad))

        monkeypatch.setattr("vllm_ascend.lora.utils.oproj_tp_enable", lambda: False)
        _oot = lambda c: AscendGateLinear if c is GateLinear else maybe_get_oot_by_class(c)
        monkeypatch.setattr("vllm_ascend.lora.utils.maybe_get_oot_by_class", _oot)
        mg, x = _model(with_gate=True), torch.zeros(2, 8, dtype=torch.bfloat16)
        x[0, 0] = x[1, 1] = 1.0
        p._single_lora_mask = torch.tensor([[1.0], [0.0]], dtype=torch.bfloat16)
        mgr_g = _mgr(mg, p, ml=1)
        guard(mgr_g)
        w, runner = mgr_g.modules[f"{pfx}.mlp.gate"], mg.model.layers[0].mlp.experts.base_layer
        assert AscendGateLinearWithLoRA.can_replace_layer(w.base_layer, LoRAConfig(max_loras=2, max_lora_rank=8), [])
        assert isinstance(w, AscendReplicatedLinearWithLoRA) and runner.gate is w and runner._gate is w
        assert not uses_precast_router_weight(w)
        w.set_lora(0, torch.ones(8, 8, dtype=torch.bfloat16), torch.full((8, 8), 0.25, dtype=torch.bfloat16))
        e0, e1, e2 = torch.full((8,), 2.0), torch.zeros(8), torch.zeros(8)
        e0[0], e1[1], e2[2] = 3.0, 1.0, 1.0
        out = AscendMoERunner._compute_router_logits(runner, x, x)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, torch.stack((e0, e1)))
        p._single_lora_mask = torch.tensor([[1.0], [0.0], [0.0]], dtype=torch.bfloat16)
        p._token_lora_indices, fx = torch.tensor([0, -1, -1]), torch.zeros(4, 8, dtype=torch.bfloat16)
        fx[0, 0] = fx[1, 1] = fx[2, 2] = 1.0
        runner.moe_config.is_sequence_parallel = True
        with (
            patch("vllm_ascend.lora.fused_moe.tensor_model_parallel_all_gather", return_value=fx) as m_ag,
            patch("vllm_ascend.lora.fused_moe._EXTRA_CTX", SimpleNamespace(num_tokens=3)),
        ):
            for r, sh, er in ((0, fx[:2], (e0, e1)), (1, fx[2:], (e2, torch.zeros(8)))):
                runner.moe_config.tp_group = SimpleNamespace(world_size=2, rank_in_group=r)
                torch.testing.assert_close(AscendMoERunner._compute_router_logits(runner, sh, sh), torch.stack(er))
            assert AscendMoERunner._apply_router_linear(runner, fx[2:], gathered_input=fx).shape == (2, 8)
            assert m_ag.call_count == 2
    finally:
        lora_utils._all_lora_classes = orig
