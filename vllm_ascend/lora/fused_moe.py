#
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
#
"""Ascend MoE LoRA wrapper and routed-token mapping helpers.

The wrapper reuses upstream weight allocation, loading, and TP/EP slicing but
publishes the resulting LoRA context through Ascend's MoERunner pipeline rather
than the GPU modular kernel. Unquantized LoRA keeps the existing AllGather and
AlltoAll implementations. Quantized backends inject deltas at their floating
point GMM boundaries; the first implementation supports W8A8_DYNAMIC with
AllGather TP and AlltoAll EP execution.

Shared experts remain ordinary dense LoRA layers. This module preserves their
module hierarchy and selects a compatible NPU dense expand implementation when
the MoE wrapper is mapped.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm import envs
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import get_ep_group
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX
from vllm_ascend.lora.lora_ops import (
    _BGMV_FUSED_SUPPORTED_RANKS,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig
    from vllm.config import LoRAConfig

_MOE_LORA_INDEX_FIELDS = (
    "split_lora_indices",
    "permuted_lora_indices",
    "exchanged_lora_indices",
    "gathered_lora_indices",
    "precomputed_moe_lora_indices",
)


def has_lora(lora_context) -> bool:
    """Return whether the current batch contains at least one LoRA token."""
    return lora_context is not None and not lora_context.punica_wrapper.no_lora


def assert_moe_lora_dp1_supported(
    dp_size: int,
    *,
    matched_keys: list[str] | None = None,
) -> None:
    if dp_size > 1:
        matched_hint = f" Matched expert adapter key(s): {matched_keys[:3]}." if matched_keys else ""
        raise NotImplementedError(
            "Ascend MoE LoRA does not support data_parallel_size > 1. "
            "Set data_parallel_size=1 (TP and EP remain supported)."
            f"{matched_hint}"
        )


def _assert_replicated_moe_lora_batch(lora_context) -> None:
    if getattr(lora_context, "replicated_batch", True) is False:
        assert_moe_lora_dp1_supported(2)


def _collective_lora_slots(lora_context):
    """Return EP-uniform loaded slot IDs when available, else layer-local slots."""
    ep_slots = getattr(lora_context, "ep_lora_slots", None)
    return ep_slots if ep_slots is not None else getattr(lora_context, "layer_lora_slots", None)


def _is_lora_graph_capturing() -> bool:
    if not is_forward_context_available():
        return False
    return bool(getattr(get_forward_context(), "capturing", False) or getattr(_EXTRA_CTX, "capturing", False))


def has_moe_lora(lora_context, *, collective: bool = False) -> bool:
    """Return whether this rank (or any EP rank when ``collective=True``) has an active expert adapter."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    slots = _collective_lora_slots(lora_context) if collective else getattr(lora_context, "layer_lora_slots", None)
    if (slots is not None and not slots) or not has_lora(lora_context):
        return False
    punica_wrapper = getattr(lora_context, "punica_wrapper", None)
    active = getattr(punica_wrapper, "active_lora_slots", None)
    return slots is None or active is None or bool(slots.intersection(active))


def has_collective_moe_lora(lora_context) -> bool:
    """Return whether any EP rank holds an active expert adapter for this batch."""
    return has_moe_lora(lora_context, collective=True)


def should_exchange_all2all_lora_indices(lora_context, quant_type=None) -> bool:
    """Return whether AlltoAll dispatch must exchange per-token adapter slots."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    if quant_type is not None:
        from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl
        from vllm_ascend.quantization.quant_type import QuantType

        if quant_type != QuantType.NONE and not has_quant_moe_lora_impl(quant_type):
            return False
    return has_collective_moe_lora(lora_context)


def should_gather_allgather_lora_indices(lora_context) -> bool:
    """Return whether AllGather prepare must gather per-token adapter slots."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    if _is_lora_graph_capturing():
        return True
    slots = _collective_lora_slots(lora_context)
    return slots is None or bool(slots)


def should_use_unfused_quant_moe_for_lora(lora_context, quant_type) -> bool:
    """Keep quantized MoE on its unfused BF16 boundary for zero-delta parity."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl

    if not has_quant_moe_lora_impl(quant_type):
        return False
    slots = _collective_lora_slots(lora_context)
    has_loaded_slots = isinstance(slots, (set, frozenset, list, tuple)) and bool(slots)
    return has_collective_moe_lora(lora_context) or has_loaded_slots or _is_lora_graph_capturing()


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)


def slice_local_lora_indices(
    lora_context,
    *,
    num_tokens: int,
    pad_size: int = 0,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Slice and right-pad local per-token adapter slots with ``-1`` sentinels."""
    _assert_replicated_moe_lora_batch(lora_context)
    punica_wrapper = getattr(lora_context, "punica_wrapper", None)
    token_indices = getattr(punica_wrapper, "token_lora_indices", None)
    slots = _collective_lora_slots(lora_context)
    total_tokens = max(num_tokens, 0) + max(pad_size, 0)
    target_device = device or (token_indices.device if isinstance(token_indices, torch.Tensor) else torch.device("cpu"))
    if not _is_lora_graph_capturing() and (
        token_indices is None or getattr(punica_wrapper, "no_lora", False) or (slots is not None and not slots)
    ):
        return torch.full((total_tokens,), -1, dtype=torch.long, device=target_device)

    assert token_indices is not None
    sliced = token_indices[:num_tokens]
    missing = total_tokens - sliced.numel()
    if missing > 0:
        sliced = torch.nn.functional.pad(sliced, (0, missing), value=-1)
    if sliced.dtype == torch.long and sliced.device == target_device:
        return sliced
    return sliced.to(dtype=torch.long, device=target_device)


def prepare_lora_indices(
    lora_context,
    *,
    num_tokens: int,
    pad_size: int,
    tp_size: int,
    tp_rank: int,
) -> None:
    """Truncate, pad, and TP-split the per-token LoRA index tensor,
    storing the result in ``lora_context.split_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None``.
    """
    token_indices = slice_local_lora_indices(
        lora_context,
        num_tokens=num_tokens,
        pad_size=pad_size,
    )
    if tp_size > 1:
        lora_context.split_lora_indices = torch.tensor_split(token_indices, tp_size, dim=0)[tp_rank]
    else:
        # use ep for dp without tp.
        lora_context.split_lora_indices = token_indices


def _scatter_permute_torch(
    src_indices: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
    *,
    top_k: int = 1,
) -> torch.Tensor:
    """Collision-free O(N) scatter replacing argsort for permutation recovery."""
    rev_perm = reversed_permutation_mapping.reshape(-1).to(torch.long)
    num_rows = rev_perm.numel()
    src = src_indices.reshape(-1)
    if num_rows == 0:
        return src.new_empty((0,))
    if src.numel() == 0:
        return torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
    expanded = src.repeat_interleave(top_k) if top_k > 1 else src
    # Append one trash slot at index ``num_rows`` so out-of-range / negative
    # destinations cannot clobber valid row 0 while keeping static graph shape.
    out = torch.full((num_rows + 1,), -1, dtype=src.dtype, device=src.device)
    valid = (rev_perm >= 0) & (rev_perm < num_rows)
    safe_dst = torch.where(valid, rev_perm, num_rows)
    out.scatter_(0, safe_dst, expanded)
    return out[:num_rows]


def preprocess_lora_indices(
    lora_context,
    *,
    topk_ids: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Expand and permute LoRA token indices for the AlltoAll dispatch path.

    Reads ``lora_context.split_lora_indices``, repeats each entry by
    ``topk``, applies the token permutation to align with the dispatched
    hidden states, and stores the result in
    ``lora_context.permuted_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``split_lora_indices`` has been populated.
    """
    split_indices = getattr(lora_context, "split_lora_indices", None)
    if split_indices is None:
        return
    if split_indices.numel() == 0 or reversed_permutation_mapping.numel() == 0:
        lora_context.permuted_lora_indices = split_indices.new_empty((0,))
        return
    top_k = int(topk_ids.shape[1])
    if HAS_TRITON and split_indices.device.type == "npu":
        import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

        lora_context.permuted_lora_indices = torch.ops.vllm.scatter_permute_lora_indices(
            split_indices,
            reversed_permutation_mapping,
            top_k,
        )
        return
    lora_context.permuted_lora_indices = _scatter_permute_torch(
        split_indices,
        reversed_permutation_mapping,
        top_k=top_k,
    )


def postprocess_lora_indices(
    lora_context,
    *,
    reversed_permutation_mapping: torch.Tensor,
) -> None:
    """Re-permute exchanged LoRA indices to align with the global token
    ordering after ``npu_moe_token_permute`` in the AlltoAll dispatch
    postprocess.

    Reads ``lora_context.exchanged_lora_indices``, applies the
    global permutation, and writes the result back.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``exchanged_lora_indices`` has been populated.
    """
    exchanged = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged is None:
        return
    if exchanged.numel() == 0 or reversed_permutation_mapping.numel() == 0:
        lora_context.exchanged_lora_indices = exchanged.reshape(-1)
        return
    if HAS_TRITON and exchanged.device.type == "npu":
        import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

        lora_context.exchanged_lora_indices = torch.ops.vllm.scatter_permute_lora_indices(
            exchanged,
            reversed_permutation_mapping,
            1,
        )
        return
    lora_context.exchanged_lora_indices = _scatter_permute_torch(
        exchanged,
        reversed_permutation_mapping,
        top_k=1,
    )


def all2all_lora_indices(
    lora_context,
    *,
    output_splits,
    input_splits,
    ep_group,
) -> None:
    """Exchange permuted LoRA indices across EP ranks via all_to_all.

    Reads ``lora_context.permuted_lora_indices``, performs the all_to_all
    exchange with the given splits and group, and stores the result in
    ``lora_context.exchanged_lora_indices``.

    Caller must ensure ``lora_context`` is not ``None`` and
    ``permuted_lora_indices`` has been populated.
    """
    permuted = getattr(lora_context, "permuted_lora_indices", None)
    if permuted is None:
        return
    from vllm_ascend.ops.fused_moe.moe_utils import async_all_to_all

    lora_dtype = permuted.dtype
    _, exchanged, handle = async_all_to_all(permuted, output_splits, input_splits, ep_group)
    handle.wait()
    lora_context.exchanged_lora_indices = exchanged.to(lora_dtype)


def sync_lora_context(quant_method, lora_context):
    """Push ``lora_context`` onto MoE communication singletons, or clear
    them when ``lora_context`` is ``None``.

    Encapsulates the ``hasattr``/``set_lora_context`` pattern shared by
    setup and teardown so callers just pass the target value.
    """
    if hasattr(_EXTRA_CTX.moe_comm_method, "set_lora_context"):
        _EXTRA_CTX.moe_comm_method.set_lora_context(lora_context)
    if hasattr(quant_method, "set_lora_context"):
        quant_method.set_lora_context(lora_context)


def _assert_ascend_moe_lora_supported(base_layer: nn.Module) -> None:
    moe_config = getattr(base_layer, "moe_config", None)
    if moe_config is not None:
        assert_moe_lora_dp1_supported(getattr(moe_config, "dp_size", 1))
    vllm_config = get_current_vllm_config_or_none()
    enable_eplb = bool(
        (vllm_config is not None and vllm_config.parallel_config.enable_eplb)
        or getattr(moe_config, "enable_eplb", False)
    )
    if enable_eplb:
        raise AssertionError(
            "Ascend MoE LoRA is incompatible with EPLB "
            "(expert placement and migration do not rearrange per-expert LoRA weights). "
            "Disable --enable-eplb when using MoE LoRA."
        )
    if get_ascend_config().enable_fused_mc2 != 0:
        raise AssertionError(
            "Ascend MoE LoRA cannot patch FusedMC2 path "
            "(dispatch_ffn_combine/mega_moe is a single fused C++ op). "
            "Set additional_config.enable_fused_mc2 to 0."
        )
    if getattr(base_layer, "_shared_experts", None) is not None:
        logger.warning_once(
            "Ascend MoE LoRA: shared_experts detected. Routed-expert LoRA "
            "uses the MoE path; shared-expert LoRA uses dense wrappers with "
            "the compatible NPU expand-slice implementation."
        )


def _try_fused_allgather_moe_lora_indices(
    lora_context,
    flat_expanded: torch.Tensor,
    topk_flat: torch.Tensor,
    token_lora_indices: torch.Tensor,
    ep_offset: int,
    *,
    need_raw_routing: bool = False,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fuse AllGather scatter + MoE combined/shared/2x-expand indices into 1 Triton launch on NPU."""
    if not (HAS_TRITON and flat_expanded.device.type == "npu"):
        return None
    punica_wrapper = getattr(lora_context, "punica_wrapper", None)
    adapter_enabled = getattr(lora_context, "adapter_enabled", None)
    w13_a = getattr(lora_context, "w13_lora_a_stacked", None)
    w13_b = getattr(lora_context, "w13_lora_b_stacked", None)
    if (
        punica_wrapper is None
        or not hasattr(punica_wrapper, "_get_moe_lora_meta_buffer")
        or not isinstance(adapter_enabled, torch.Tensor)
        or not isinstance(w13_a, tuple)
        or not isinstance(w13_b, tuple)
        or not w13_a
        or not w13_b
    ):
        return None

    if not hasattr(torch.ops.vllm, "build_allgather_moe_lora_indices"):
        import vllm_ascend.ops.triton.moe_lora_metadata  # noqa: F401

    num_rows = flat_expanded.numel()
    w2_a = getattr(lora_context, "w2_lora_a_stacked", ()) or ()
    w2_b = getattr(lora_context, "w2_lora_b_stacked", ()) or ()
    w13_weights = (*w13_a, *w13_b)
    w2_weights = (*w2_a, *w2_b)
    all_weights = (*w13_weights, *w2_weights)
    num_experts = max(w.shape[1] for w in all_weights)
    w13_experts = max(w.shape[1] for w in w13_weights)
    w2_experts = max(w.shape[1] for w in w2_weights) if w2_weights else num_experts
    # When w13 and w2 share num_experts, both consume precomputed_moe_lora_indices
    # directly and never read raw expert_out/lora_out, saving 2xN fill+scatter GM traffic.
    write_expert_lora = need_raw_routing or w13_experts != num_experts or w2_experts != num_experts
    write_shared = num_experts > 1 and any(w.shape[1] == 1 for w in all_weights)
    has_w13_packed = (
        len(w13_a) == 2
        and getattr(lora_context, "w13_lora_a_packed", None) is not None
        and getattr(lora_context, "w13_lora_b_packed", None) is not None
    )
    # Single-launch 2-slice fused BGMV consumes per_expert_out directly without 2x interleaved indices.
    w13_uses_fused_2slice = (
        has_w13_packed
        and hasattr(punica_wrapper, "_fused_bgmv_2slice_enabled")
        and punica_wrapper._fused_bgmv_2slice_enabled(w13_b[0].dtype)
        and w13_a[0].shape[-2] in _BGMV_FUSED_SUPPORTED_RANKS
        and (w13_a[0].shape[-1] & 15) == 0
        and (w13_b[0].shape[-2] & 15) == 0
        and w13_b[0].dtype in (torch.bfloat16, torch.float16)
    )
    write_expand_2x = has_w13_packed and not w13_uses_fused_2slice
    expand_2x_shared = write_expand_2x and w13_b[0].shape[1] == 1

    slots_needed = (2 if write_expert_lora else 0) + 1 + int(write_shared) + (2 if write_expand_2x else 0)
    meta_buf = punica_wrapper._get_moe_lora_meta_buffer(num_rows * slots_needed, flat_expanded.device)
    can_tail_clear = (
        isinstance(group_list, torch.Tensor)
        and group_list.ndim == 1
        and group_list.device == flat_expanded.device
        and group_list.dtype in (torch.int32, torch.int64)
        and group_list_type in (0, 1)
        and 0 < group_list.numel() == num_experts <= 512
    )
    if not can_tail_clear:
        meta_buf.fill_(-1)
    cursor = 0
    if write_expert_lora:
        expert_out = meta_buf[cursor : cursor + num_rows]
        cursor += num_rows
        lora_out = meta_buf[cursor : cursor + num_rows]
        cursor += num_rows
    per_expert_out = meta_buf[cursor : cursor + num_rows]
    cursor += num_rows
    if not write_expert_lora:
        expert_out = per_expert_out
        lora_out = per_expert_out
    if write_shared:
        shared_out: torch.Tensor | None = meta_buf[cursor : cursor + num_rows]
        shared_arg = shared_out
        cursor += num_rows
    else:
        shared_out = None
        shared_arg = per_expert_out
    if write_expand_2x:
        expand_2x_out: torch.Tensor | None = meta_buf[cursor : cursor + 2 * num_rows]
        expand_2x_arg = expand_2x_out
    else:
        expand_2x_out = None
        expand_2x_arg = per_expert_out

    top_k = int(lora_context.top_k)
    num_tokens = (num_rows + top_k - 1) // top_k
    is_capturing = punica_wrapper._is_capturing() if hasattr(punica_wrapper, "_is_capturing") else False
    all_slot0_active = (
        not is_capturing
        and not getattr(punica_wrapper, "no_lora", False)
        and getattr(lora_context, "replicated_batch", True)
        and adapter_enabled.numel() == 1
        and getattr(punica_wrapper, "_single_lora_all_active_tokens", 0) >= num_tokens
        and token_lora_indices.numel() >= num_tokens
    )

    torch.ops.vllm.build_allgather_moe_lora_indices(
        flat_expanded,
        topk_flat,
        token_lora_indices,
        adapter_enabled,
        expert_out,
        lora_out,
        per_expert_out,
        shared_arg,
        expand_2x_arg,
        top_k,
        ep_offset,
        num_experts,
        write_shared,
        write_expand_2x,
        expand_2x_shared,
        write_expert_lora,
        all_slot0_active,
        group_list if can_tail_clear else None,
        group_list_type,
    )
    lora_context.precomputed_moe_lora_indices = (per_expert_out, shared_out, expand_2x_out, num_experts)
    return expert_out, lora_out


def _recover_moe_lora_routing_allgather(
    lora_context,
    expanded_row_idx,
    topk_ids,
    *,
    need_raw_routing: bool = False,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
):
    """Recover per-permuted-row (expert_id, lora_slot) for AllGather dispatched rows.

    Uses a single-launch fused Triton scatter+index kernel on NPU when full LoRA
    metadata is present, and a collision-free O(N) scatter (no ``argsort``) on
    CPU/fallback paths. Active rows match the exact sorted order while inactive
    off-rank tail rows are uniformly ``(-1, -1)``.
    """
    _assert_replicated_moe_lora_batch(lora_context)
    flat_expanded = expanded_row_idx.reshape(-1)
    num_rows = flat_expanded.numel()
    if num_rows == 0:
        empty = flat_expanded.new_empty((0,), dtype=torch.long)
        return empty, empty.clone()

    ep_offset = (
        getattr(lora_context, "ep_rank", 0) * getattr(lora_context, "local_num_experts", 0)
        if getattr(lora_context, "use_ep", False)
        else 0
    )
    gathered = getattr(lora_context, "gathered_lora_indices", None)
    if gathered is not None:
        flat_gathered = gathered.reshape(-1)
        token_lora_indices = flat_gathered if flat_gathered.dtype == torch.long else flat_gathered.to(torch.long)
    else:
        token_lora_indices = lora_context.punica_wrapper.token_lora_indices
    topk_flat = topk_ids.reshape(-1)

    fused = _try_fused_allgather_moe_lora_indices(
        lora_context,
        flat_expanded,
        topk_flat,
        token_lora_indices,
        ep_offset,
        need_raw_routing=need_raw_routing,
        group_list=group_list,
        group_list_type=group_list_type,
    )
    if fused is not None:
        return fused

    dst = flat_expanded.to(torch.long)
    valid = (dst >= 0) & (dst < num_rows)
    safe_dst = torch.where(valid, dst, num_rows)

    expert_src = topk_flat.to(torch.long)
    if ep_offset:
        expert_src = expert_src - ep_offset
    expert_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=flat_expanded.device)
    expert_buf.scatter_(0, safe_dst, expert_src)

    lora_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=flat_expanded.device)
    if token_lora_indices.numel() > 0:
        orig_tok = torch.arange(num_rows, dtype=torch.long, device=flat_expanded.device) // int(lora_context.top_k)
        lora_src = token_lora_indices[orig_tok.clamp(max=token_lora_indices.numel() - 1)]
        lora_buf.scatter_(0, safe_dst, lora_src)

    return expert_buf[:num_rows], lora_buf[:num_rows]


def _recover_moe_lora_routing_all2all(
    lora_context,
    group_list: torch.Tensor,
):
    """Recover per-row (expert_id, lora_id) for the AlltoAll dispatched tokens.

    In the AlltoAll + EP path, tokens have already been exchanged via
    all_to_all and sorted by local expert.  ``group_list`` tells us how
    many tokens belong to each local expert. The LoRA indices for those
    dispatched rows are stored on ``lora_context.exchanged_lora_indices``.

    Returns:
        expert_per_row: [num_dispatched_tokens] local expert id (0..E-1)
        lora_per_row:   [num_dispatched_tokens] lora adapter id (-1 = none)
    """
    _assert_replicated_moe_lora_batch(lora_context)
    num_local_experts = lora_context.local_num_experts
    exchanged_lora_indices = getattr(lora_context, "exchanged_lora_indices", None)
    if exchanged_lora_indices is None:
        raise AssertionError("AlltoAll MoE LoRA requires exchanged_lora_indices in lora_context.")

    # Build per-token expert IDs
    expert_per_row = torch.repeat_interleave(
        torch.arange(num_local_experts, device=group_list.device),
        group_list,
    )

    lora_per_row = exchanged_lora_indices.reshape(-1).to(torch.long)
    if expert_per_row.numel() != lora_per_row.numel():
        raise AssertionError(
            "AlltoAll MoE LoRA routing metadata is misaligned: "
            f"group_list describes {expert_per_row.numel()} rows, but "
            f"received {lora_per_row.numel()} LoRA indices."
        )

    return expert_per_row, lora_per_row


def moe_lora_apply_w13(lora_context, *, gate_up_out, hidden_states, lora_routing):
    """Add the w13 LoRA delta into ``gate_up_out`` (in place), before activation.

    Called from ``unquant_apply_mlp`` right after the base gate_up GMM.

    Args:
        lora_routing: (expert_per_row, lora_per_row) pre-computed by the
            caller via _recover_moe_lora_routing (AllGather) or
            _recover_moe_lora_routing_all2all (AlltoAll).
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens when all tokens route to
    # experts on other ranks. Skip LoRA to avoid passing empty tensors
    # to add_lora_fused_moe (which can trigger NPU kernel crashes).
    if expert_per_row.numel() == 0:
        return
    extra_kwargs: dict[str, object] = {}
    w13_a_packed = getattr(lora_context, "w13_lora_a_packed", None)
    w13_b_packed = getattr(lora_context, "w13_lora_b_packed", None)
    if isinstance(w13_a_packed, torch.Tensor) and isinstance(w13_b_packed, torch.Tensor):
        extra_kwargs["lora_a_packed"] = w13_a_packed
        extra_kwargs["lora_b_packed"] = w13_b_packed
    w13_a_flat = getattr(lora_context, "w13_lora_a_flat", None)
    w13_b_flat = getattr(lora_context, "w13_lora_b_flat", None)
    if isinstance(w13_a_flat, tuple) and isinstance(w13_b_flat, tuple):
        extra_kwargs["lora_a_flat"] = w13_a_flat
        extra_kwargs["lora_b_flat"] = w13_b_flat
    precomputed = getattr(lora_context, "precomputed_moe_lora_indices", None)
    if precomputed is not None:
        extra_kwargs["precomputed_indices"] = precomputed
    built = lora_context.punica_wrapper.add_lora_fused_moe(
        y=gate_up_out,
        x=hidden_states,
        lora_a_stacked=lora_context.w13_lora_a_stacked,
        lora_b_stacked=lora_context.w13_lora_b_stacked,
        expert_ids=expert_per_row,
        adapter_enabled=lora_context.adapter_enabled,
        token_lora_mapping=lora_per_row,
        **extra_kwargs,
    )
    if precomputed is None and isinstance(built, tuple):
        lora_context.precomputed_moe_lora_indices = built


def moe_lora_apply_w2(lora_context, *, down_out, silu_out, lora_routing):
    """Add the w2 LoRA delta into ``down_out`` (in place), after the down GMM.

    Reuses the per-row routing and precomputed combined indices from
    ``moe_lora_apply_w13``; ``silu_out`` is the activation output that fed the
    base down GMM.
    """
    expert_per_row, lora_per_row = lora_routing
    # EP rank may receive 0 dispatched tokens; skip LoRA to avoid NPU
    # kernel crashes with empty tensors, but still clear per-forward indices.
    try:
        if expert_per_row.numel() == 0:
            return
        precomputed = getattr(lora_context, "precomputed_moe_lora_indices", None)
        extra_kwargs: dict[str, object] = {"precomputed_indices": precomputed} if precomputed is not None else {}
        w2_a_flat = getattr(lora_context, "w2_lora_a_flat", None)
        w2_b_flat = getattr(lora_context, "w2_lora_b_flat", None)
        if isinstance(w2_a_flat, tuple) and isinstance(w2_b_flat, tuple):
            extra_kwargs["lora_a_flat"] = w2_a_flat
            extra_kwargs["lora_b_flat"] = w2_b_flat
        lora_context.punica_wrapper.add_lora_fused_moe(
            y=down_out,
            x=silu_out,
            lora_a_stacked=lora_context.w2_lora_a_stacked,
            lora_b_stacked=lora_context.w2_lora_b_stacked,
            expert_ids=expert_per_row,
            adapter_enabled=lora_context.adapter_enabled,
            token_lora_mapping=lora_per_row,
            **extra_kwargs,
        )
    finally:
        # Clear per-forward intermediate indices now that the LoRA delta
        # for this layer has been fully applied — they are not needed for
        # the remaining combine/finalize stages.
        reset_lora_indices(lora_context)


@dataclass(slots=True)
class AscendMoELoRAContext(MoELoRAContext):
    use_ep: bool = False
    ep_rank: int = 0
    layer_lora_slots: set[int] | None = None
    ep_lora_slots: set[int] | None = None
    replicated_batch: bool = True
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    gathered_lora_indices: torch.Tensor | None = None
    w13_lora_a_packed: torch.Tensor | None = None
    w13_lora_b_packed: torch.Tensor | None = None
    w13_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w13_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    precomputed_moe_lora_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None = None


class AscendFusedMoEWithLoRA(FusedMoEWithLoRA):
    """Ascend-native MoE-LoRA wrapper.

    Reuses upstream weight allocation, set_lora, reset_lora, and slicing.
    Instead of the GPU modular-kernel injection, it publishes a per-layer
    ``MoELoRAContext`` onto the base layer (``_ascend_moe_lora_context``).
    The Ascend unquant MoE path threads that context through
    ``MoEFusedExpertsInput`` -> ``MoEMlpComputeInput`` and applies the LoRA
    delta natively inside ``unquant_apply_mlp`` (see
    ``moe_lora_apply_w13`` / ``moe_lora_apply_w2`` below) -- no runtime
    monkey-patch of ``comm._apply_mlp``.
    """

    w13_lora_a_stacked: tuple[torch.Tensor, ...]
    w13_lora_b_stacked: tuple[torch.Tensor, ...]

    def __init__(self, base_layer: nn.Module) -> None:
        # Skip FusedMoEWithLoRA.__init__: it immediately asserts Triton
        # internals and calls _inject_lora_into_fused_moe which is GPU-only.
        BaseLayerWithLoRA.__init__(self)
        self.base_layer = base_layer
        _assert_ascend_moe_lora_supported(base_layer)
        self.moe_config = base_layer.moe_config
        # Match upstream FusedMoEWithLoRA: EP collapses the MoE TP dimension
        # to one and shards experts across the original TP group.  Using the
        # global TP rank/size here would incorrectly TP-slice every local
        # expert's LoRA weights a second time.
        moe_parallel_config = self.moe_config.moe_parallel_config
        self.tp_size = moe_parallel_config.tp_size
        self.tp_rank = moe_parallel_config.tp_rank
        self.device = _get_lora_device(base_layer)
        self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
        # _build_lora_context is inherited from vLLM, whose GPU constructor
        # normally initializes these fields. Ascend deliberately skips it.
        self._lora_stream = None
        self._events = None
        self.enable_moe_shared_loras = False
        self._w13_slices = 2 if base_layer.moe_config.is_act_and_mul else 1
        # Mirrors per-(lora_id) layout of `self.lora_a_stacked` (built in
        # `create_lora_weights`) so `create_dummy_lora`'s n_slices fallback
        # matches `lora_a_stacked` length under EP.
        self.n_slices = self.local_num_experts * (self._w13_slices + 1)
        self._lora_slots: set[int] = set()
        self._ep_lora_slots: set[int] = set()
        self._in_set_lora: bool = False
        self._w13_lora_a_packed: torch.Tensor | None = None
        self._w13_lora_b_packed: torch.Tensor | None = None
        # Preserve the model-manager-visible module path used to discover and
        # wrap shared_experts.{gate_up,down}_proj as ordinary dense LoRA.
        shared_experts = getattr(base_layer, "_shared_experts", None)
        if shared_experts is not None:
            self._shared_experts = shared_experts

    def _create_lora_a_weights(self, max_loras: int, lora_config: LoRAConfig) -> None:
        super()._create_lora_a_weights(max_loras, lora_config)
        self._w13_lora_a_packed = None
        w13_a: tuple[torch.Tensor, ...] = self.w13_lora_a_stacked
        if self._w13_slices == 2 and len(w13_a) == 2:
            a0, a1 = w13_a
            if a0.shape == a1.shape:
                # Zero-duplication interleaved backing [L, E, 2, rank, hidden_in]
                # so w13_lora_a_stacked[0/1] stay direct views for set_lora/reset_lora
                # while bgmv_shrink consumes the contiguous [L*E, 2*rank, hidden_in] view.
                shape = (a0.shape[0], a0.shape[1], 2, a0.shape[2], a0.shape[3])
                dtype = a0.dtype
                device = a0.device
                del a0, a1, w13_a
                self.w13_lora_a_stacked = ()
                packed = torch.zeros(shape, dtype=dtype, device=device)
                self._w13_lora_a_packed = packed
                self.w13_lora_a_stacked = (packed[:, :, 0], packed[:, :, 1])

    def _create_lora_b_weights(self, max_loras: int, lora_config: LoRAConfig) -> None:
        super()._create_lora_b_weights(max_loras, lora_config)
        self._w13_lora_b_packed = None
        w13_b: tuple[torch.Tensor, ...] = self.w13_lora_b_stacked
        if self._w13_slices == 2 and len(w13_b) == 2:
            b0, b1 = w13_b
            if b0.shape == b1.shape:
                # Zero-duplication interleaved backing [L, E, 2, out_size, rank]
                # so a single bgmv_expand over [2*M, rank] updates both gate and up
                # slices via zero-copy y.view(2*M, out_size).
                shape = (b0.shape[0], b0.shape[1], 2, b0.shape[2], b0.shape[3])
                dtype = b0.dtype
                device = b0.device
                del b0, b1, w13_b
                self.w13_lora_b_stacked = ()
                packed = torch.zeros(shape, dtype=dtype, device=device)
                self._w13_lora_b_packed = packed
                self.w13_lora_b_stacked = (packed[:, :, 0], packed[:, :, 1])

    def _sync_ep_lora_slot(
        self,
        index: int,
        local_has_slot: bool,
        *,
        local_failed: bool = False,
    ) -> tuple[bool, bool]:
        """Align EP-wide loaded slot presence and failure status across ranks."""
        any_has_slot = local_has_slot
        any_failed = local_failed
        if self.use_ep and torch.distributed.is_initialized():
            try:
                ep_group = get_ep_group()
            except (AssertionError, RuntimeError):
                ep_group = None
            if ep_group is not None and ep_group.world_size > 1:
                cpu_group = getattr(ep_group, "cpu_group", None)
                group = cpu_group or getattr(ep_group, "device_group", None)
                if group is not None:
                    flags = torch.tensor(
                        [int(local_has_slot), int(local_failed)],
                        dtype=torch.int32,
                        device="cpu" if cpu_group is not None else self.device,
                    )
                    torch.distributed.all_reduce(flags, op=torch.distributed.ReduceOp.MAX, group=group)
                    any_has_slot = bool(flags[0].item())
                    any_failed = bool(flags[1].item())
        if any_failed:
            self._ep_lora_slots.discard(index)
        else:
            (self._ep_lora_slots.add if any_has_slot else self._ep_lora_slots.discard)(index)
        return any_has_slot, any_failed

    def _rollback_local_lora_slot(self, index: int) -> None:
        """Reset slot state locally without issuing a nested EP collective."""
        prev = self._in_set_lora
        self._in_set_lora = True
        try:
            super().reset_lora(index)
        finally:
            self._in_set_lora = prev
            self._lora_slots.discard(index)
            self._ep_lora_slots.discard(index)

    def reset_lora(self, index: int) -> None:
        # Upstream FusedMoEWithLoRA.set_lora internally invokes reset_lora(index);
        # suppress the inner sync so set_lora and reset_lora each enter once.
        if self._in_set_lora:
            super().reset_lora(index)
            self._lora_slots.discard(index)
            return
        local_err: Exception | None = None
        try:
            super().reset_lora(index)
        except Exception as err:
            local_err = err
        finally:
            self._lora_slots.discard(index)
        _, any_failed = self._sync_ep_lora_slot(index, False, local_failed=local_err is not None)
        if any_failed:
            if local_err is not None:
                raise local_err
            self._rollback_local_lora_slot(index)
            raise RuntimeError(f"Peer EP rank failed while updating MoE LoRA slot {index}; rolled back slot {index}.")

    def set_lora(self, index: int, lora_a, lora_b) -> None:
        prev = self._in_set_lora
        self._in_set_lora = True
        local_err: Exception | None = None
        try:
            super().set_lora(index, lora_a, lora_b)
            self._lora_slots.add(index)
        except Exception as err:
            local_err = err
            self._lora_slots.discard(index)
        finally:
            self._in_set_lora = prev
        if prev:
            if local_err is not None:
                raise local_err
            return
        _, any_failed = self._sync_ep_lora_slot(
            index,
            local_err is None,
            local_failed=local_err is not None,
        )
        if any_failed:
            try:
                self._rollback_local_lora_slot(index)
            except Exception:
                if local_err is None:
                    raise
            if local_err is not None:
                raise local_err
            raise RuntimeError(f"Peer EP rank failed while loading MoE LoRA slot {index}; rolled back slot {index}.")

    def _build_lora_context(self):
        lora_context = super()._build_lora_context()

        def _flat_contiguous(tensors: object, *, single_only: bool = False) -> tuple[torch.Tensor, ...] | None:
            if not isinstance(tensors, tuple) or not tensors:
                return None
            if single_only and len(tensors) != 1:
                return None
            if not all(isinstance(t, torch.Tensor) and t.ndim >= 3 and t.is_contiguous() for t in tensors):
                return None
            return tuple(t.view(-1, t.shape[-2], t.shape[-1]) for t in tensors)

        extra = {
            "use_ep": self.use_ep,
            "ep_rank": self.moe_config.moe_parallel_config.ep_rank,
            "layer_lora_slots": self._lora_slots,
            "ep_lora_slots": self._ep_lora_slots,
            "replicated_batch": self.moe_config.dp_size == 1,
            "w13_lora_a_packed": getattr(self, "_w13_lora_a_packed", None),
            "w13_lora_b_packed": getattr(self, "_w13_lora_b_packed", None),
            "w13_lora_a_flat": _flat_contiguous(lora_context.w13_lora_a_stacked, single_only=True),
            "w13_lora_b_flat": _flat_contiguous(lora_context.w13_lora_b_stacked, single_only=True),
            "w2_lora_a_flat": _flat_contiguous(lora_context.w2_lora_a_stacked),
            "w2_lora_b_flat": _flat_contiguous(lora_context.w2_lora_b_stacked),
        }
        # Keep the LoRA weight tensors and Punica wrapper shared with the upstream
        # context. dataclasses.asdict() would deep-copy them.
        upstream_fields = {field.name: getattr(lora_context, field.name) for field in fields(MoELoRAContext)}
        return AscendMoELoRAContext(**upstream_fields, **extra)

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    def set_mapping(self, punica_wrapper):
        # Upstream FusedMoEWithLoRA.set_mapping (vllm v0.22.0+) chains into
        # ``self._moe_kernel.fused_experts.set_lora_context(...)``, but
        # ``_moe_kernel`` is only set by the GPU modular-kernel path that we
        # deliberately skip in __init__. We instead build the per-layer
        # MoELoRAContext (now that punica_wrapper is available) and publish it
        # on the module that ``AscendUnquantizedFusedMoEMethod.apply`` reads via
        # ``getattr(layer, "_ascend_moe_lora_context", None)``
        # Build the per-layer MoELoRAContext once punica_wrapper is available and
        # publish it through the Ascend MoE runner. The runner stores it on
        # routed_experts; batch-local LoRA indices are refreshed before each forward.
        BaseLayerWithLoRA.set_mapping(self, punica_wrapper)
        self.base_layer.set_lora_context(self._build_lora_context())
        preallocate = getattr(punica_wrapper, "preallocate_moe_lora_workspace", None)
        w13_a = getattr(self, "w13_lora_a_stacked", None)
        if callable(preallocate) and isinstance(w13_a, tuple) and w13_a:
            rank = int(w13_a[0].shape[-2])
            moe_parallel = getattr(self.moe_config, "moe_parallel_config", None)
            max_rows = compute_moe_lora_workspace_rows(
                getattr(punica_wrapper, "_max_num_batched_tokens", 1),
                getattr(self.moe_config, "experts_per_token", getattr(self.base_layer, "top_k", 1)),
                getattr(self, "local_num_experts", getattr(self.base_layer, "local_num_experts", 1)),
                tp_size=getattr(moe_parallel, "tp_size", getattr(self, "tp_size", 1)),
                ep_size=getattr(moe_parallel, "ep_size", 1),
                pcp_size=getattr(self.moe_config, "pcp_size", 1),
                rank=rank,
                num_slices=self._w13_slices,
            )
            shrink_bytes, meta_bytes = preallocate(
                max_rows=max_rows,
                rank=rank,
                num_slices=self._w13_slices,
                device=self.device,
            )
            if shrink_bytes or meta_bytes:
                est_shrink, est_meta = estimate_moe_lora_workspace_bytes(max_rows, rank, self._w13_slices)
                logger.info_once(
                    "Ascend MoE LoRA fixed-address workspace preallocated: max_rows=%d, rank=%d, "
                    "slices=%d, shrink=%.2f MiB (bound %.2f MiB), meta=%.2f MiB (bound %.2f MiB).",
                    max_rows,
                    rank,
                    self._w13_slices,
                    shrink_bytes / (1024 * 1024),
                    est_shrink / (1024 * 1024),
                    meta_bytes / (1024 * 1024),
                    est_meta / (1024 * 1024),
                )

    @classmethod
    def can_replace_layer(
        cls,
        source_layer: nn.Module,
        lora_config: LoRAConfig,
        packed_modules_list: list,
        model_config: PretrainedConfig | None = None,
    ) -> bool:
        if not super().can_replace_layer(source_layer, lora_config, packed_modules_list, model_config):
            return False
        dp_size = getattr(getattr(source_layer, "moe_config", None), "dp_size", 1)
        if dp_size > 1:
            logger.warning_once(
                "Ascend MoE LoRA does not support data_parallel_size > 1 (dp_size=%d); "
                "skipping routed-expert LoRA wrapping; routed-expert adapters will be rejected.",
                dp_size,
            )
            return False
        return True


class AscendFusedMoE3DWithLoRA(AscendFusedMoEWithLoRA, FusedMoE3DWithLoRA):
    """For checkpoints that already fuse w1+w3 into a 3D weight (single slice)."""

    def __init__(self, base_layer: nn.Module) -> None:
        AscendFusedMoEWithLoRA.__init__(self, base_layer)
        # Override: 3D MoE LoRA uses a single w13 slice.
        self._w13_slices = 1


# ----------------------------------------------------------------------
# Upstream compatibility shim: vllm/lora/model_manager.py:create_dummy_lora
# branches on `module.__class__.__name__ == "FusedMoEWithLoRA"` (and the
# 3D variant). Without this override, our subclasses would skip the
# pack_moe path and hit the generic pack() fallback, which produces a
# flat list of N_experts * 3 sub-LoRAs -- `set_lora` then fails with
# "too many values to unpack (expected 3)".
#
# Overriding only __name__ keeps the actual class object distinct (so
# isinstance / type identity / debugging are unaffected) but lets the
# upstream string compare hit our objects.
# ----------------------------------------------------------------------
AscendFusedMoEWithLoRA.__name__ = "FusedMoEWithLoRA"
AscendFusedMoE3DWithLoRA.__name__ = "FusedMoE3DWithLoRA"
