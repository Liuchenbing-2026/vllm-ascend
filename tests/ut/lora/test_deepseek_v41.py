# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapter keys must resolve to the modules the model actually builds."""

from types import SimpleNamespace

import pytest
from vllm.lora.utils import parse_fine_tuned_lora_name
from vllm.model_executor.models import supports_lora

from vllm_ascend.lora.deepseek_v41 import (
    build_deepseek_v41_lora_weights_mapper,
    configure_deepseek_v41_lora_model,
)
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
            for p, s in (("wq_a", "A"), ("wq_b", "B"), ("wkv", "B"), ("wo_a", "B"), ("wo_b", "B"))
        ),
        (
            "language_model.model.layers.1.self_attn.wkv.lora_A.weight",
            "language_model.model.layers.1.self_attn.wkv",
            True,
        ),
        ("base_model.model.lm_head.lora_A.weight", "language_model.lm_head", True),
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
            )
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
