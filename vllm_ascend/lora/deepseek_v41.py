# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek-V4.1 LoRA adapter key mapping and startup configuration."""

from __future__ import annotations

from torch import nn
from vllm.model_executor.models.utils import WeightsMapper

DEEPSEEK_V41_LORA_SKIP_PREFIXES: tuple[str, ...] = ("vision.", "aligner.")

# HF text-backbone adapter spellings mapped onto Ascend's module tree (aligned
# with AscendDeepseekV41LLMForCausalLM.hf_to_vllm_mapper).
_HF_TO_ASCEND_SUBSTR: dict[str, str] = {
    ".attn.": ".self_attn.",
    ".ffn.": ".mlp.",
    ".w1.": ".gate_proj.",
    ".w2.": ".down_proj.",
    ".w3.": ".up_proj.",
}

_HF_TO_ASCEND_SUFFIX: dict[str, str] = {
    ".w1": ".gate_proj",
    ".w2": ".down_proj",
    ".w3": ".up_proj",
}

_HF_TO_VL_PREFIX: dict[str, str] = {
    "model.layers.": "language_model.model.layers.",
    "layers.": "language_model.model.layers.",
    "model.hc_head": "language_model.model.hc_head",
    "hc_head": "language_model.model.hc_head",
    "lm_head.": "language_model.lm_head.",
}


def build_deepseek_v41_lora_weights_mapper() -> WeightsMapper:
    """Map HF DeepSeek-V4.1 adapter keys onto the VL wrapper's language model."""
    return WeightsMapper(
        orig_to_new_substr=dict(_HF_TO_ASCEND_SUBSTR),
        orig_to_new_suffix=dict(_HF_TO_ASCEND_SUFFIX),
        orig_to_new_prefix=dict(_HF_TO_VL_PREFIX),
    )


def configure_deepseek_v41_lora_model(model: nn.Module) -> None:
    """Attach DeepSeek-V4.1 VL LoRA mapper and frozen-tower skip prefixes.

    Kept out of ``AscendDeepseekV41ForCausalLM.__init__`` so non-LoRA startup
    (including quantization config resolution and encoder-only loading) never
    observes a LoRA-only ``hf_to_vllm_mapper`` on the wrapper.
    """
    language_model = getattr(model, "language_model", None)
    if language_model is None:
        return
    from vllm_ascend.models.deepseek_v41.vl_model import AscendDeepseekV41ForCausalLM

    if not isinstance(model, AscendDeepseekV41ForCausalLM):
        return
    if getattr(model, "hf_to_vllm_mapper", None) is None:
        model.hf_to_vllm_mapper = build_deepseek_v41_lora_weights_mapper()
    base_skip = list(getattr(language_model, "lora_skip_prefixes", ()))
    current_skip = list(getattr(model, "lora_skip_prefixes", ()))
    model.lora_skip_prefixes = list(dict.fromkeys([*current_skip, *base_skip, *DEEPSEEK_V41_LORA_SKIP_PREFIXES]))
