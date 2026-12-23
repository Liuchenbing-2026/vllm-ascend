# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter keys must resolve to the modules DeepSeek-V4.1 actually builds."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.lora.lora_model import LoRAModel
from vllm.lora.utils import parse_fine_tuned_lora_name, process_packed_modules_mapping
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import supports_lora

import vllm_ascend.lora.deepseek_v41 as d41
import vllm_ascend.lora.utils as au
from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


def test_deepseek_v41_lora_mapping_and_engram_guard() -> None:
    assert supports_lora(AscendDeepseekV41ForCausalLM)
    assert getattr(AscendDeepseekV41ForCausalLM, "hf_to_vllm_mapper", None) is None
    m = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    m.language_model = SimpleNamespace(lora_skip_prefixes=["mtp."])
    d41.configure_deepseek_v41_lora_model(m)
    m2 = d41.build_deepseek_v41_lora_weights_mapper()
    assert m.hf_to_vllm_mapper.orig_to_new_substr is not m2.orig_to_new_substr
    assert m.lora_skip_prefixes == ["mtp.", "vision.", "aligner."]
    mapper = m.hf_to_vllm_mapper.get_rename_mapper()
    pfx, out = "base_model.model.model.layers", "language_model.model.layers"
    cases = [
        (f"{pfx}.3.attn.{p}.lora_{s}.weight", f"{out}.3.self_attn.{p}", s == "A")
        for p, s in (("wq_a", "A"), ("wkv", "B"), ("wo_a", "B"), ("indexer.wq_b", "A"), ("indexer.weights_proj", "B"))
    ] + [
        ("base_model.model.lm_head.lora_A.weight", "language_model.lm_head", True),
        (f"{pfx}.5.ffn.gate.lora_A.weight", f"{out}.5.mlp.gate", True),
    ]
    for w, d, s in (("w1", "gate_proj", "A"), ("w2", "down_proj", "B"), ("w3", "up_proj", "A")):
        cases += [
            (f"{pfx}.0.ffn.{w}.lora_{s}.weight", f"{out}.0.mlp.{d}", s == "A"),
            (f"{pfx}.5.ffn.experts.{w}.lora_{s}.weight", f"{out}.5.mlp.experts.{w}", s == "A"),
            (f"{pfx}.5.ffn.experts.12.{w}.lora_{s}.weight", f"{out}.5.mlp.experts.12.{d}", s == "A"),
            (f"{pfx}.5.ffn.shared_experts.{w}.lora_{s}.weight", f"{out}.5.mlp.shared_experts.{d}", s == "A"),
        ]
    for raw_key, exp_mod, exp_a in cases:
        assert parse_fine_tuned_lora_name(raw_key, mapper) == (exp_mod, exp_a)

    engram, self_attn, layer, backbone, lang = (AscendEngram.__new__(AscendEngram), *(nn.Module() for _ in range(4)))
    nn.Module.__init__(engram)
    for owner in (engram, self_attn):
        owner.wkv = ReplicatedLinear.__new__(ReplicatedLinear)
        nn.Module.__init__(owner.wkv)
    layer.engram, layer.self_attn, backbone.layers, lang.model = engram, self_attn, nn.ModuleList([layer]), backbone
    vl = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(vl)
    vl.language_model = lang
    au.prepare_model_for_lora(vl)
    assert au._get_unsupported_lora_module_reason(engram.wkv, None) == d41.ENGRAM_WKV_LORA_UNSUPPORTED_REASON
    assert au._get_unsupported_lora_module_reason(self_attn.wkv, None) is None
    cfg = SimpleNamespace(max_loras=1, fully_sharded_loras=False)
    rep = lambda lyr: au.AscendReplicatedLinearWithLoRA.can_replace_layer(
        source_layer=lyr, lora_config=cfg, packed_modules_list=[], model_config=None
    )
    assert not rep(engram.wkv) and rep(self_attn.wkv)
    attn_key = "language_model.model.layers.0.self_attn.wkv"
    am = SimpleNamespace(model=vl, modules={attn_key: nn.Module()}, lora_config=cfg)
    wm = SimpleNamespace(_adapter_manager=am, _load_adapter=lambda req: SimpleNamespace(loras=req))
    au.install_dp_moe_lora_load_guard(wm)
    attn_req = {attn_key: torch.zeros(1)}
    assert wm._load_adapter(attn_req).loras is attn_req
    with pytest.raises(NotImplementedError, match="Engram wkv"):
        wm._load_adapter({"language_model.model.layers.0.engram.wkv": torch.zeros(1)})


@pytest.mark.parametrize("shared_moe", [True, False])
def test_deepseek_v41_lora_loader_validation_shared_and_per_expert_moe(shared_moe: bool) -> None:
    class _Stub(nn.Module):
        is_3d_moe_weight = False
        packed_modules_mapping = AscendDeepseekV41ForCausalLM.packed_modules_mapping

        def __init__(self) -> None:
            super().__init__()
            self.experts = MoERunner.__new__(MoERunner)
            nn.Module.__init__(self.experts)

        get_expert_mapping = lambda s: [
            (f"experts.w{k}_weight", f"experts.0.{p}.", 0, f"w{i}")
            for k, p, i in (("13", "gate_proj", "1"), ("2", "down_proj", "2"), ("13", "up_proj", "3"))
        ]

    packed = process_packed_modules_mapping(_Stub(), enable_moe_shared_loras=shared_moe)
    base = {"wq_a", "wq_b", "wkv", "wo_a", "wo_b", "weights_proj", "gate", "down_proj", "lm_head"}
    expected = base | {s for subs in packed.values() for s in subs}
    mapper = d41.build_deepseek_v41_lora_weights_mapper().get_rename_mapper()
    peft, p = SimpleNamespace(modules_to_save=None), "base_model.model.model.layers.1"
    ks = ("attn.wq_a.lora_A", "attn.wkv.lora_B", "ffn.gate.lora_A", "ffn.shared_experts.w1.lora_A")
    common = [f"{p}.{k}.weight" for k in (*ks, "ffn.shared_experts.w2.lora_B", "ffn.shared_experts.w3.lora_A")]
    shared = [f"{p}.ffn.experts.{w}.lora_{s}.weight" for w, s in (("w1", "A"), ("w2", "B"), ("w3", "A"))]
    per_exp = [f"{p}.ffn.experts.0.{w}.lora_{s}.weight" for w, s in (("w1", "A"), ("w2", "B"), ("w3", "A"))]
    valid, invalid = (common + shared, per_exp) if shared_moe else (common + per_exp, shared)
    kw = {"skip_prefixes": ["vision.", "aligner."], "unsupported_lora_modules": None}
    LoRAModel._validate_lora_modules(valid, expected, peft, mapper, **kw)
    with pytest.raises(ValueError, match="expected target modules"):
        LoRAModel._validate_lora_modules(invalid, expected, peft, mapper, **kw)
