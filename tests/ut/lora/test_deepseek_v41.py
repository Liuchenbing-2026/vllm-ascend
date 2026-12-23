# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter keys must resolve to the modules the model actually builds."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from vllm.lora.lora_model import LoRAModel
from vllm.lora.utils import parse_fine_tuned_lora_name, process_packed_modules_mapping
from vllm.model_executor.layers.fused_moe import MoERunner
from vllm.model_executor.layers.linear import ReplicatedLinear
from vllm.model_executor.models import supports_lora

from vllm_ascend.lora.deepseek_v41 import (
    ENGRAM_WKV_LORA_UNSUPPORTED_REASON,
    build_deepseek_v41_lora_weights_mapper,
    configure_deepseek_v41_lora_model,
)
from vllm_ascend.lora.utils import (
    AscendReplicatedLinearWithLoRA,
    _get_unsupported_lora_module_reason,
    install_dp_moe_lora_load_guard,
    prepare_model_for_lora,
)
from vllm_ascend.models.deepseek_v41.engram.layer import AscendEngram
from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM


@pytest.mark.parametrize(
    ("raw_key", "expected_module", "expected_is_a"),
    [
        *(
            (
                f"base_model.model.model.layers.3.attn.{p}.lora_{s}.weight",
                f"language_model.model.layers.3.self_attn.{p}",
                s == "A",
            )
            for p, s in (
                ("wq_a", "A"),
                ("wq_b", "B"),
                ("wkv", "B"),
                ("wo_a", "B"),
                ("wo_b", "B"),
                ("indexer.wq_b", "A"),
                ("indexer.weights_proj", "B"),
            )
        ),
        (
            "language_model.model.layers.1.self_attn.wkv.lora_A.weight",
            "language_model.model.layers.1.self_attn.wkv",
            True,
        ),
        ("base_model.model.lm_head.lora_A.weight", "language_model.lm_head", True),
        ("base_model.model.model.layers.5.ffn.gate.lora_A.weight", "language_model.model.layers.5.mlp.gate", True),
        *(
            (
                f"base_model.model.model.layers.5.ffn.{sub}.{w}.lora_{s}.weight",
                f"language_model.model.layers.5.mlp.{sub}.{dst}",
                s == "A",
            )
            for sub, w, dst, s in (
                ("experts.12", "w1", "gate_proj", "A"),
                ("experts.12", "w2", "down_proj", "B"),
                ("experts.12", "w3", "up_proj", "A"),
                ("shared_experts", "w1", "gate_proj", "A"),
                ("shared_experts", "w2", "down_proj", "B"),
                ("shared_experts", "w3", "up_proj", "A"),
            )
        ),
        *(
            (
                f"base_model.model.model.layers.0.ffn.{w}.lora_{s}.weight",
                f"language_model.model.layers.0.mlp.{dst}",
                s == "A",
            )
            for w, dst, s in (("w1", "gate_proj", "A"), ("w2", "down_proj", "B"), ("w3", "up_proj", "A"))
        ),
        *(
            (
                f"base_model.model.model.layers.5.ffn.experts.{w}.lora_{s}.weight",
                f"language_model.model.layers.5.mlp.experts.{w}",
                s == "A",
            )
            for w, s in (("w1", "A"), ("w2", "B"), ("w3", "A"))
        ),
        (
            "base_model.model.layers.5.ffn.experts.w1.lora_A.weight",
            "language_model.model.layers.5.mlp.experts.w1",
            True,
        ),
        (
            "language_model.model.layers.5.mlp.experts.w2.lora_B.weight",
            "language_model.model.layers.5.mlp.experts.w2",
            False,
        ),
    ],
)
def test_deepseek_v41_lora_name_mapping(raw_key: str, expected_module: str, expected_is_a: bool) -> None:
    mapper = build_deepseek_v41_lora_weights_mapper().get_rename_mapper()
    module_name, is_lora_a = parse_fine_tuned_lora_name(raw_key, mapper)
    assert module_name == expected_module
    assert is_lora_a is expected_is_a


def test_configure_deepseek_v41_lora_model_attaches_mapper_and_skip_prefixes() -> None:
    assert supports_lora(AscendDeepseekV41ForCausalLM)
    assert getattr(AscendDeepseekV41ForCausalLM, "hf_to_vllm_mapper", None) is None

    model = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    model.language_model = SimpleNamespace(lora_skip_prefixes=["mtp."])

    configure_deepseek_v41_lora_model(model)
    assert model.hf_to_vllm_mapper is not None
    assert model.lora_skip_prefixes == ["mtp.", "vision.", "aligner."]
    module_name, is_lora_a = parse_fine_tuned_lora_name(
        "base_model.model.model.layers.0.attn.wq_a.lora_A.weight",
        model.hf_to_vllm_mapper.get_rename_mapper(),
    )
    assert (module_name, is_lora_a) == ("language_model.model.layers.0.self_attn.wq_a", True)


@pytest.mark.parametrize("enable_moe_shared_loras", [True, False])
def test_deepseek_v41_lora_loader_validation_shared_and_per_expert_moe(enable_moe_shared_loras: bool) -> None:
    class _StubDeepseekV41MoEModel(nn.Module):
        is_3d_moe_weight = False
        packed_modules_mapping = AscendDeepseekV41ForCausalLM.packed_modules_mapping

        def __init__(self) -> None:
            super().__init__()
            runner = MoERunner.__new__(MoERunner)
            nn.Module.__init__(runner)
            self.experts = runner

        def get_expert_mapping(self) -> list[tuple[str, str, int, str]]:
            return [
                ("experts.w13_weight", "experts.0.gate_proj.", 0, "w1"),
                ("experts.w2_weight", "experts.0.down_proj.", 0, "w2"),
                ("experts.w13_weight", "experts.0.up_proj.", 0, "w3"),
            ]

    model = _StubDeepseekV41MoEModel()
    packed_mapping = process_packed_modules_mapping(
        model,
        enable_moe_shared_loras=enable_moe_shared_loras,
    )
    expected_modules = {
        "wq_a",
        "wq_b",
        "wkv",
        "wo_a",
        "wo_b",
        "weights_proj",
        "gate",
        "down_proj",
        "lm_head",
        *(sub for subs in packed_mapping.values() for sub in subs),
    }
    mapper = build_deepseek_v41_lora_weights_mapper().get_rename_mapper()
    peft_helper = SimpleNamespace(modules_to_save=None)
    common_keys = [
        "base_model.model.model.layers.1.attn.wq_a.lora_A.weight",
        "base_model.model.model.layers.1.attn.wkv.lora_B.weight",
        "base_model.model.model.layers.1.ffn.gate.lora_A.weight",
        "base_model.model.model.layers.1.ffn.shared_experts.w1.lora_A.weight",
        "base_model.model.model.layers.1.ffn.shared_experts.w2.lora_B.weight",
        "base_model.model.model.layers.1.ffn.shared_experts.w3.lora_A.weight",
    ]
    shared_keys = [
        "base_model.model.model.layers.1.ffn.experts.w1.lora_A.weight",
        "base_model.model.model.layers.1.ffn.experts.w2.lora_B.weight",
        "base_model.model.model.layers.1.ffn.experts.w3.lora_A.weight",
    ]
    per_expert_keys = [
        "base_model.model.model.layers.1.ffn.experts.0.w1.lora_A.weight",
        "base_model.model.model.layers.1.ffn.experts.0.w2.lora_B.weight",
        "base_model.model.model.layers.1.ffn.experts.0.w3.lora_A.weight",
    ]

    valid_keys = common_keys + (shared_keys if enable_moe_shared_loras else per_expert_keys)
    invalid_keys = per_expert_keys if enable_moe_shared_loras else shared_keys

    LoRAModel._validate_lora_modules(
        valid_keys,
        expected_modules,
        peft_helper,
        mapper,
        skip_prefixes=["vision.", "aligner."],
        unsupported_lora_modules=None,
    )
    with pytest.raises(ValueError, match="expected target modules"):
        LoRAModel._validate_lora_modules(
            invalid_keys,
            expected_modules,
            peft_helper,
            mapper,
            skip_prefixes=["vision.", "aligner."],
            unsupported_lora_modules=None,
        )


def test_engram_wkv_tagged_unsupported_without_affecting_attention_wkv() -> None:
    engram = AscendEngram.__new__(AscendEngram)
    nn.Module.__init__(engram)
    engram.wkv = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(engram.wkv)

    self_attn = nn.Module()
    self_attn.wkv = ReplicatedLinear.__new__(ReplicatedLinear)
    nn.Module.__init__(self_attn.wkv)

    layer = nn.Module()
    layer.engram = engram
    layer.self_attn = self_attn

    backbone = nn.Module()
    backbone.layers = nn.ModuleList([layer])

    language_model = nn.Module()
    language_model.model = backbone

    vl_model = AscendDeepseekV41ForCausalLM.__new__(AscendDeepseekV41ForCausalLM)
    nn.Module.__init__(vl_model)
    vl_model.language_model = language_model

    prepare_model_for_lora(vl_model)

    assert _get_unsupported_lora_module_reason(engram.wkv, None) == ENGRAM_WKV_LORA_UNSUPPORTED_REASON
    assert _get_unsupported_lora_module_reason(self_attn.wkv, None) is None

    lora_config = SimpleNamespace(max_loras=1, fully_sharded_loras=False)
    assert not AscendReplicatedLinearWithLoRA.can_replace_layer(
        source_layer=engram.wkv,
        lora_config=lora_config,
        packed_modules_list=[],
        model_config=None,
    )
    assert AscendReplicatedLinearWithLoRA.can_replace_layer(
        source_layer=self_attn.wkv,
        lora_config=lora_config,
        packed_modules_list=[],
        model_config=None,
    )

    wrapped_attn_wkv = nn.Module()
    adapter_manager = SimpleNamespace(
        model=vl_model,
        modules={"language_model.model.layers.0.self_attn.wkv": wrapped_attn_wkv},
        lora_config=lora_config,
    )
    lora_manager = SimpleNamespace(
        _adapter_manager=adapter_manager,
        _load_adapter=lambda req: SimpleNamespace(loras=req),
    )
    install_dp_moe_lora_load_guard(lora_manager)

    # Attention wkv adapter loads cleanly.
    attn_req = {"language_model.model.layers.0.self_attn.wkv": torch.zeros(1)}
    assert lora_manager._load_adapter(attn_req).loras is attn_req

    # Engram wkv adapter is explicitly rejected by the load guard.
    engram_req = {"language_model.model.layers.0.engram.wkv": torch.zeros(1)}
    with pytest.raises(NotImplementedError, match="Engram wkv"):
        lora_manager._load_adapter(engram_req)
