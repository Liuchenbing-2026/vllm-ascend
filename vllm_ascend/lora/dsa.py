# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""DeepSeek Sparse Attention (DSA / V4.1 / FlashMLA) LoRA runtime and load-time helpers."""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from vllm.lora.layers.base import BaseLayerWithLoRA

from vllm_ascend.utils import oproj_tp_enable

_DSA_PROJECTION_NAMES: tuple[str, ...] = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
_DSA_QKV_CV_ATTRS: tuple[tuple[str, str], ...] = (
    ("wq_a", "cv_wq_a"),
    ("wkv", "cv_wkv"),
    ("wq_b", "cv_wq_b"),
)

FLASHMLA_FUSED_WO_LORA_UNSUPPORTED_REASON = (
    "LoRA on FlashMLA fused Wo (wo_a/wo_b) is not supported. "
    "Disable PD decode recompute fused Wo or drop wo_a/wo_b from the adapter."
)


def is_lora_wrapped(linear: Any) -> bool:
    """Return whether ``linear`` is wrapped by LoRA and must not bypass ``forward``."""
    return isinstance(linear, BaseLayerWithLoRA)


def wo_a_needs_lora_delta(wo_a: Any) -> bool:
    """Return whether ``wo_a`` owes a LoRA delta for the current batch."""
    if not is_lora_wrapped(wo_a):
        return False
    punica_wrapper = getattr(wo_a, "punica_wrapper", None)
    if punica_wrapper is None or getattr(punica_wrapper, "no_lora", False):
        return False
    layer_slots = getattr(wo_a, "_lora_slots", None)
    if layer_slots is not None:
        if not layer_slots:
            return False
        active_slots = getattr(punica_wrapper, "active_lora_slots", None)
        if active_slots is not None and not layer_slots.intersection(active_slots):
            return False
    return True


def apply_dsa_wo_a_lora_delta(
    wo_a: Any,
    o_proj_input: torch.Tensor,
    output: torch.Tensor,
    *,
    n_local_groups: int,
) -> torch.Tensor:
    """Apply the LoRA delta bypassed by the grouped ``wo_a`` matmul."""
    if not wo_a_needs_lora_delta(wo_a):
        return output
    from vllm.lora.layers import ColumnParallelLinearWithShardedLoRA

    if isinstance(wo_a, ColumnParallelLinearWithShardedLoRA):
        raise NotImplementedError(
            "LoRA on wo_a does not support --fully-sharded-loras. "
            "Disable --fully-sharded-loras or drop wo_a from the adapter."
        )
    if oproj_tp_enable() or n_local_groups != 1:
        raise NotImplementedError(
            "LoRA on wo_a requires a single local o_proj group per rank "
            f"(got n_local_groups={n_local_groups}, "
            f"fine-grained o_proj TP={oproj_tp_enable()}). Use TP equal to "
            "o_groups, or drop wo_a from the adapter."
        )

    num_tokens = output.shape[0]
    flat_output = wo_a._apply_lora_to_output(
        o_proj_input.reshape(num_tokens, -1),
        output.reshape(num_tokens, -1),
    )
    return flat_output.view_as(output)


def assert_dsa_wo_b_oproj_tp_supported(wo_b: Any) -> None:
    """Reject LoRA-wrapped ``wo_b`` on the fine-grained o_proj TP path."""
    if is_lora_wrapped(wo_b):
        raise NotImplementedError(
            "LoRA on wo_b does not support fine-grained o_proj TP. "
            "Disable fine-grained o_proj TP or drop wo_b from the adapter."
        )


def assert_flashmla_wo_a_lora_supported(wo_a: Any) -> None:
    """Reject LoRA-wrapped ``wo_a`` on the 8-group FlashMLA projection path."""
    if is_lora_wrapped(wo_a):
        raise NotImplementedError(
            "LoRA on FlashMLA wo_a is not supported (8 local groups). Drop wo_a from the adapter."
        )


def assert_flashmla_fused_wo_lora_supported(wo_a: Any, wo_b: Any) -> None:
    """Reject LoRA-wrapped ``wo_a``/``wo_b`` on the FlashMLA fused Wo kernel."""
    if is_lora_wrapped(wo_a) or is_lora_wrapped(wo_b):
        raise NotImplementedError(FLASHMLA_FUSED_WO_LORA_UNSUPPORTED_REASON)


def dsa_prolog_uses_lora(attn_or_impl: Any) -> bool:
    """True when Q/KV or indexer prolog projections owe an adapter delta."""
    indexer = getattr(attn_or_impl, "indexer", None)
    return any(
        is_lora_wrapped(layer)
        for layer in (
            getattr(attn_or_impl, "wq_a", None),
            getattr(attn_or_impl, "wq_b", None),
            getattr(attn_or_impl, "wkv", None),
            getattr(indexer, "wq_b", None),
            getattr(indexer, "weights_proj", None),
        )
    )


def sync_dsa_projection_layers(
    impl: Any,
    attn_module: Any,
    *,
    base_to_wrapped: dict[int, BaseLayerWithLoRA] | None = None,
) -> None:
    """Re-bind cached DSA impl projection references after LoRA wraps the attention tree."""
    rebound_qkv = False
    for name in _DSA_PROJECTION_NAMES:
        current = getattr(impl, name, None)
        live = getattr(attn_module, name, None)
        if base_to_wrapped is not None:
            if not is_lora_wrapped(live):
                live = base_to_wrapped.get(id(live), live)
            if not is_lora_wrapped(live):
                live = base_to_wrapped.get(id(current), live)
        if live is not None and live is not current:
            setattr(impl, name, live)
            if name in ("wq_a", "wq_b", "wkv"):
                rebound_qkv = True
    if getattr(impl, "pcp_q_projection_overlap", False) and dsa_prolog_uses_lora(impl):
        impl.pcp_q_projection_overlap = False
    if not rebound_qkv:
        return
    from vllm_ascend.ops.cv_linear import CVLinearWrapper

    for name, cv_attr in _DSA_QKV_CV_ATTRS:
        layer = getattr(impl, name, None)
        if hasattr(layer, "quant_method"):
            setattr(impl, cv_attr, CVLinearWrapper(layer))


def tag_dsa_lora_constraints(model: nn.Module) -> None:
    """Tag DSA ``wo_a``/``wo_b`` layers with topology metadata before LoRA wrapping."""
    if not callable(getattr(model, "modules", None)):
        return
    grouped_wo_a_cls = None
    dsa_attn_cls = None
    for module in model.modules():
        if not (hasattr(module, "dsa_attn") and hasattr(module, "n_local_groups")):
            continue
        if dsa_attn_cls is None:
            from vllm_ascend.models.deepseek_v4.grouped_wo_a import AscendDeepseekV4GroupedWoA
            from vllm_ascend.ops.dsa import AscendDeepseekSparseAttention

            dsa_attn_cls = AscendDeepseekSparseAttention
            grouped_wo_a_cls = AscendDeepseekV4GroupedWoA
        if not isinstance(module, dsa_attn_cls):
            continue
        wo_a = getattr(module, "wo_a", None)
        if wo_a is not None and grouped_wo_a_cls is not None and not isinstance(wo_a, grouped_wo_a_cls):
            wo_a._ascend_dsa_n_local_groups = module.n_local_groups
        wo_b = getattr(module, "wo_b", None)
        if wo_b is not None:
            wo_b._ascend_dsa_wo_b = True


def rebind_dsa_projection_layers(adapter_manager: Any) -> None:
    """Re-bind DSA attention wrappers and impl projection caches once after LoRA wrapping."""
    model = getattr(adapter_manager, "model", None)
    wrapped_modules = getattr(adapter_manager, "modules", None) or {}
    if model is None or not wrapped_modules or not callable(getattr(model, "modules", None)):
        return
    base_to_wrapped = {
        id(wrapper.base_layer): wrapper
        for wrapper in wrapped_modules.values()
        if isinstance(wrapper, BaseLayerWithLoRA) and hasattr(wrapper, "base_layer")
    }
    if not base_to_wrapped:
        return
    for module in model.modules():
        inner = getattr(module, "dsa_attn", None)
        impl = getattr(inner, "impl", None)
        if impl is None:
            continue
        owner_ref = getattr(module, "_output_projection_owner_ref", None)
        owner = owner_ref() if callable(owner_ref) else None
        for name in _DSA_PROJECTION_NAMES:
            local = getattr(module, name, None)
            canonical = getattr(owner, name, None) if owner is not None else None
            resolved = canonical if is_lora_wrapped(canonical) else base_to_wrapped.get(id(local), local)
            if resolved is not None and resolved is not local:
                setattr(module, name, resolved)
        sync_dsa_projection_layers(impl, module, base_to_wrapped=base_to_wrapped)
