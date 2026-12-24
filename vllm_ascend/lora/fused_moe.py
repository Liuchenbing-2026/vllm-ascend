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

from contextlib import contextmanager, suppress
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Any

import torch
from torch import nn
from vllm import envs
from vllm.config import CUDAGraphMode, get_current_vllm_config_or_none
from vllm.distributed import get_ep_group, tensor_model_parallel_all_gather
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import logger
from vllm.lora.layers.base import BaseLayerWithLoRA
from vllm.lora.layers.fused_moe import FusedMoE3DWithLoRA, FusedMoEWithLoRA
from vllm.lora.layers.utils import _get_lora_device
from vllm.model_executor.layers.fused_moe.experts.lora_context import MoELoRAContext
from vllm.triton_utils import HAS_TRITON

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.ascend_forward_context import _EXTRA_CTX, MoECommType
from vllm_ascend.lora.lora_ops import (
    _BGMV_FUSED_SUPPORTED_RANKS,
    _lora_is_capturing,
    compute_moe_lora_workspace_rows,
    estimate_moe_lora_workspace_bytes,
)
from vllm_ascend.utils import vllm_version_is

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


def assert_moe_lora_dp1_supported(dp_size: int, *, matched_keys: list[str] | None = None) -> None:
    if dp_size > 1:
        hint = f" Matched expert adapter key(s): {matched_keys[:3]}." if matched_keys else ""
        raise NotImplementedError(
            "Ascend MoE LoRA does not support data_parallel_size > 1. "
            f"Set data_parallel_size=1 (TP and EP remain supported).{hint}"
        )


def _assert_replicated_moe_lora_batch(lora_context) -> None:
    if getattr(lora_context, "replicated_batch", True) is False:
        assert_moe_lora_dp1_supported(2)


def _collective_lora_slots(lora_context):
    ep_slots = getattr(lora_context, "ep_lora_slots", None)
    return ep_slots if ep_slots is not None else getattr(lora_context, "layer_lora_slots", None)


def _is_lora_graph_capturing() -> bool:
    if not is_forward_context_available():
        return False
    ctx = get_forward_context()
    extra = getattr(ctx, "additional_kwargs", None)
    return bool(getattr(ctx, "capturing", False) or (isinstance(extra, dict) and extra.get("capturing", False)))


def has_moe_lora(lora_context, *, collective: bool = False) -> bool:
    """Return whether this rank (or any EP rank when ``collective=True``) has an active expert adapter."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    slots = _collective_lora_slots(lora_context) if collective else getattr(lora_context, "layer_lora_slots", None)
    if (slots is not None and not slots) or not has_lora(lora_context):
        return False
    active = getattr(getattr(lora_context, "punica_wrapper", None), "active_lora_slots", None)
    return slots is None or active is None or bool(slots.intersection(active))


def has_collective_moe_lora(lora_context) -> bool:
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
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    slots = _collective_lora_slots(lora_context)
    return _is_lora_graph_capturing() or slots is None or bool(slots)


def should_use_unfused_quant_moe_for_lora(lora_context, quant_type) -> bool:
    """Keep quantized MoE on its unfused BF16 boundary for zero-delta parity."""
    if lora_context is None:
        return False
    _assert_replicated_moe_lora_batch(lora_context)
    from vllm_ascend.lora.quant_moe import has_quant_moe_lora_impl

    if not has_quant_moe_lora_impl(quant_type):
        return False
    slots = _collective_lora_slots(lora_context)
    has_loaded = isinstance(slots, (set, frozenset, list, tuple)) and bool(slots)
    return has_collective_moe_lora(lora_context) or has_loaded or _is_lora_graph_capturing()


def reset_lora_indices(lora_context) -> None:
    for field in _MOE_LORA_INDEX_FIELDS:
        if hasattr(lora_context, field):
            delattr(lora_context, field)


def slice_local_lora_indices(
    lora_context, *, num_tokens: int, pad_size: int = 0, device: torch.device | None = None
) -> torch.Tensor:
    """Slice and right-pad local per-token adapter slots with ``-1`` sentinels."""
    _assert_replicated_moe_lora_batch(lora_context)
    pw = getattr(lora_context, "punica_wrapper", None)
    token_indices, slots = getattr(pw, "token_lora_indices", None), _collective_lora_slots(lora_context)
    total_tokens = max(num_tokens, 0) + max(pad_size, 0)
    target_device = device or (token_indices.device if isinstance(token_indices, torch.Tensor) else torch.device("cpu"))
    if not _is_lora_graph_capturing() and (
        token_indices is None or getattr(pw, "no_lora", False) or (slots is not None and not slots)
    ):
        return torch.full((total_tokens,), -1, dtype=torch.long, device=target_device)
    assert token_indices is not None
    sliced = token_indices[:num_tokens]
    if (missing := total_tokens - sliced.numel()) > 0:
        sliced = torch.nn.functional.pad(sliced, (0, missing), value=-1)
    if sliced.dtype == torch.long and sliced.device == target_device:
        return sliced
    return sliced.to(dtype=torch.long, device=target_device)


def slice_ep_sp_lora_indices(
    lora_context, local_sp_tokens: int, tp_size: int, tp_rank: int, device: torch.device
) -> torch.Tensor:
    """Slice local SP-shard per-token LoRA indices respecting uneven EP SP layouts."""
    total_sp_tokens, sp_offset = local_sp_tokens * tp_size, tp_rank * local_sp_tokens
    dp_metadata = get_forward_context().dp_metadata if tp_size > 1 and is_forward_context_available() else None
    if dp_metadata is not None:
        from vllm_ascend.ops.register_custom_ops import _get_ep_local_sizes

        ep_group = get_ep_group()
        local_sizes = _get_ep_local_sizes(dp_metadata, ep_group)
        if local_sizes is not None:
            start = (ep_group.rank_in_group // tp_size) * tp_size
            sp_sizes = local_sizes[start : start + tp_size]
            if len(sp_sizes) == tp_size and 0 <= tp_rank < tp_size and sp_sizes[tp_rank] == local_sp_tokens:
                total_sp_tokens, sp_offset = sum(sp_sizes), sum(sp_sizes[:tp_rank])
    lora_indices = slice_local_lora_indices(lora_context, num_tokens=total_sp_tokens, device=device)
    return (lora_indices[sp_offset : sp_offset + local_sp_tokens] if tp_size > 1 else lora_indices).contiguous()


def is_uneven_ep_experts(vllm_config, ep_size: int, is_draft_model: bool = False) -> bool:
    draft_cfg = getattr(getattr(vllm_config, "speculative_config", None), "draft_model_config", None)
    model_config = (
        draft_cfg if (is_draft_model and draft_cfg is not None) else getattr(vllm_config, "model_config", None)
    )
    get_num = getattr(model_config, "get_num_experts", None)
    num_experts = get_num() if callable(get_num) else 0
    return isinstance(ep_size, int) and isinstance(num_experts, int) and ep_size > 1 and num_experts % ep_size != 0


_LORA_ALLGATHER_EAGER_MAX_TOKENS = 4096


def select_lora_moe_comm_method(
    vllm_config,
    ep_size: int,
    *,
    cudagraph_runtime_mode: CUDAGraphMode | None,
    is_draft_model: bool = False,
    num_tokens: int | None = None,
) -> MoECommType | None:
    """Select the LoRA-compatible EP MoE communication method, or None to defer to hardware policy."""
    if is_uneven_ep_experts(vllm_config, ep_size, is_draft_model):
        return MoECommType.ALLGATHER
    if getattr(vllm_config.parallel_config, "data_parallel_size", 1) != 1:
        return None
    full_graph = cudagraph_runtime_mode == CUDAGraphMode.FULL or (
        cudagraph_runtime_mode == CUDAGraphMode.NONE and torch.npu.is_current_stream_capturing()
    )
    if full_graph:
        return MoECommType.ALLGATHER
    # For DP=1 eager batches within the activation HBM budget, AllGather avoids
    # AlltoAllV's per-layer splits_copy_done stream sync and 5 extra HCCL collectives.
    if (
        cudagraph_runtime_mode in (None, CUDAGraphMode.NONE)
        and num_tokens is not None
        and num_tokens <= _LORA_ALLGATHER_EAGER_MAX_TOKENS
    ):
        return MoECommType.ALLGATHER
    return MoECommType.ALLTOALL


def should_dispatch_with_quant_for_lora(lora_context, inputs, with_quant: bool) -> bool:
    """Keep EP ranks aligned: quantized LoRA/unfused batches stay floating-point across dispatch."""
    quant_type = inputs.quant.quant_type
    if inputs.quant.is_quant and (
        has_collective_moe_lora(lora_context) or should_use_unfused_quant_moe_for_lora(lora_context, quant_type)
    ):
        from vllm_ascend.lora.quant_moe import validate_quant_moe_lora_activation_input

        validate_quant_moe_lora_activation_input(
            quant_type=quant_type, hidden_states=inputs.hidden_states, dynamic_scale=inputs.routing.pertoken_scale
        )
        return False
    return with_quant


def uses_precast_router_weight(gate: nn.Module) -> bool:
    return hasattr(gate, "weight_fp32") and not isinstance(gate, BaseLayerWithLoRA)


def forward_router_gate_with_lora(
    gate: nn.Module, router_input: torch.Tensor, *, moe_config=None, gathered_input: torch.Tensor | None = None
) -> torch.Tensor:
    """Run router gate, gathering SP shards when a LoRA wrapper needs full-batch Punica rows."""
    if (
        isinstance(gate, BaseLayerWithLoRA)
        and getattr(moe_config, "is_sequence_parallel", False)
        and moe_config.tp_group.world_size > 1
    ):
        tp_group = moe_config.tp_group
        full_in = (
            gathered_input if gathered_input is not None else tensor_model_parallel_all_gather(router_input, dim=0)
        )
        total = full_in.shape[0]
        ntok = getattr(_EXTRA_CTX, "num_tokens", None)
        active = ntok if isinstance(ntok, int) and 0 < ntok <= total else total
        out = gate(full_in[:active])
        logits = out[0] if isinstance(out, tuple) else out
        if active < total:
            logits = torch.cat((logits, logits.new_zeros((total - active, logits.shape[-1]))), dim=0)
        return torch.tensor_split(logits, tp_group.world_size, dim=0)[tp_group.rank_in_group][: router_input.shape[0]]
    out = gate(router_input)
    return out[0] if isinstance(out, tuple) else out


def has_wrapped_shared_expert_lora(layer: Any) -> bool:
    return layer is not None and any(
        isinstance(getattr(layer, attr, None), BaseLayerWithLoRA)
        for attr in ("gate_up_proj", "down_proj", "expert_gate")
    )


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
    token_indices = slice_local_lora_indices(lora_context, num_tokens=num_tokens, pad_size=pad_size)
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


def sync_ep_flags(flags: list[int], device: torch.device | str | None = None) -> list[int]:
    """Element-wise MAX reduce int flags across the EP group when distributed EP > 1."""
    if not flags or not torch.distributed.is_initialized():
        return list(flags)
    try:
        ep_group = get_ep_group()
    except (AssertionError, RuntimeError):
        return list(flags)
    if ep_group is None or ep_group.world_size <= 1:
        return list(flags)
    cpu_group = getattr(ep_group, "cpu_group", None)
    group = cpu_group or getattr(ep_group, "device_group", None)
    if group is None:
        return list(flags)
    tensor = torch.tensor(flags, dtype=torch.int32, device="cpu" if cpu_group is not None else (device or "cpu"))
    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.MAX, group=group)
    return [int(v) for v in tensor.tolist()]


def get_moe_lora_unsupported_reason(moe_config, lora_config=None) -> str | None:
    """Return an error reason when a MoE topology cannot wrap routed experts for LoRA."""
    if moe_config is None:
        return None
    moe_parallel = getattr(moe_config, "moe_parallel_config", None)
    if bool(getattr(moe_config, "use_ep", getattr(moe_parallel, "use_ep", False))):
        ep_size, num_experts = getattr(moe_parallel, "ep_size", 1), getattr(moe_config, "num_experts", 0)
        if isinstance(ep_size, int) and isinstance(num_experts, int) and ep_size > 1 and num_experts % ep_size != 0:
            return (
                "Ascend routed-expert MoE LoRA requires global_num_experts to be evenly "
                f"divisible by ep_size (got num_experts={num_experts}, ep_size={ep_size}). "
                "Adjust --tensor-parallel-size / --enable-expert-parallel or drop routed-expert weights."
            )
    elif lora_config is not None and getattr(lora_config, "fully_sharded_loras", False):
        moe_tp_size = getattr(moe_parallel, "tp_size", getattr(moe_config, "tp_size", 1))
        if moe_tp_size > 1:
            return (
                "Ascend routed-expert MoE LoRA does not support --fully-sharded-loras "
                f"with MoE tensor parallelism (tp_size={moe_tp_size}). "
                "Disable --fully-sharded-loras or drop routed-expert weights from the adapter."
            )
    return None


def _assert_ascend_moe_lora_supported(base_layer: nn.Module) -> None:
    moe_config = getattr(base_layer, "moe_config", None)
    if moe_config is not None:
        assert_moe_lora_dp1_supported(getattr(moe_config, "dp_size", 1))
        reason = get_moe_lora_unsupported_reason(moe_config)
        if reason is not None:
            raise NotImplementedError(reason)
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


def _detect_linear_expert_map_offset(expert_map: torch.Tensor, local_num_experts: int) -> int | None:
    """Return contiguous EP offset when ``expert_map`` maps ``[offset, offset + count) -> 0..count-1``."""
    if (
        not isinstance(expert_map, torch.Tensor)
        or expert_map.ndim != 1
        or expert_map.is_meta
        or local_num_experts <= 0
        or expert_map.numel() < local_num_experts
    ):
        return None
    vals = expert_map.detach().cpu().tolist()
    first_zero = -1
    for idx, mapped in enumerate(vals):
        if mapped == 0:
            if first_zero != -1:
                return None
            first_zero = idx
    if first_zero < 0 or first_zero + local_num_experts > len(vals):
        return None
    for idx, mapped in enumerate(vals):
        expected = idx - first_zero if first_zero <= idx < first_zero + local_num_experts else -1
        if mapped != expected:
            return None
    return first_zero


def _get_linear_expert_map_offset(lora_context, expert_map: torch.Tensor, local_num_experts: int) -> int | None:
    """Return cached linear EP offset for ``expert_map`` with zero host sync during graph capture."""
    version = None if expert_map.is_inference() else int(expert_map._version)
    cache = getattr(lora_context, "_linear_expert_map_cache", None)
    if (
        isinstance(cache, tuple)
        and len(cache) == 4
        and cache[0] is expert_map
        and cache[1] == version
        and cache[2] == local_num_experts
    ):
        return cache[3]
    pw = getattr(lora_context, "punica_wrapper", None)
    is_capturing = (
        _is_lora_graph_capturing()
        or _lora_is_capturing()
        or (pw is not None and hasattr(pw, "_is_capturing") and pw._is_capturing())
    )
    if is_capturing:
        return None
    offset = _detect_linear_expert_map_offset(expert_map, local_num_experts)
    with suppress(AttributeError):
        lora_context._linear_expert_map_cache = (expert_map, version, local_num_experts, offset)
    return offset


def _recover_ep_allgather_rows(
    lora_context,
    expanded_row_idx,
    topk_ids,
    *,
    need_raw_routing: bool = False,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
):
    """Align rank-local expert IDs and adapter slots with the fixed-size dispatch buffer."""
    num_tokens = topk_ids.shape[0]
    slots = getattr(lora_context, "gathered_lora_indices", None)
    dp_size = getattr(lora_context, "dp_size", 1 if getattr(lora_context, "replicated_batch", True) else 2)
    if dp_size > 1 and (slots is None or getattr(lora_context.punica_wrapper, "moe_lora_slot_ids", None) is None):
        raise ValueError("AllGather EP LoRA with DP > 1 requires cross-DP adapter coordination and gathered slots.")
    if slots is None:
        slots = lora_context.punica_wrapper.token_lora_indices[:num_tokens]
        if slots.numel() < num_tokens:
            slots = torch.nn.functional.pad(slots, (0, num_tokens - slots.numel()), value=-1)
    elif slots.numel() != num_tokens:
        raise ValueError("AllGather EP LoRA requires one adapter slot per gathered token.")

    # A shorter replay only overwrites the live prefix of the captured slot
    # buffer. The runner's mask is local; cross-DP slots are padded before gather.
    has_padding_mask = False
    if dp_size == 1 and is_forward_context_available():
        padding = get_forward_context().is_padding
        if padding is not None and padding.shape == slots.shape:
            slots = slots.masked_fill(padding, -1)
            has_padding_mask = True

    # Match the contiguous active_expert_range used by AllGather dispatch.
    count = lora_context.local_num_experts
    flat_topk = topk_ids.reshape(-1)
    expanded = expanded_row_idx.reshape(-1)
    expert_map = getattr(lora_context, "expert_map", None)
    linear_ep_offset: int | None
    if expert_map is not None:
        linear_ep_offset = _get_linear_expert_map_offset(lora_context, expert_map, count)
    else:
        ep_rank, ep_size = getattr(lora_context, "ep_rank", 0), getattr(lora_context, "ep_size", 1)
        global_n = getattr(lora_context, "global_num_experts", 0)
        if ep_size > 1 and global_n > 0:
            base_e, rem = divmod(global_n, ep_size)
            linear_ep_offset = ep_rank * base_e + min(ep_rank, rem)
        else:
            linear_ep_offset = ep_rank * count

    if linear_ep_offset is not None:
        if expanded.numel() > 0:
            fused = _try_fused_allgather_moe_lora_indices(
                lora_context,
                expanded,
                flat_topk,
                slots.reshape(-1).to(torch.long),
                linear_ep_offset,
                need_raw_routing=need_raw_routing,
                group_list=group_list,
                group_list_type=group_list_type,
                allow_all_slot0_active=not has_padding_mask,
            )
            if fused is not None:
                return fused
        experts = flat_topk.to(torch.long) - linear_ep_offset
    else:
        assert expert_map is not None
        expert_map = expert_map.to(flat_topk.device) if expert_map.device != flat_topk.device else expert_map
        valid = (flat_topk >= 0) & (flat_topk < expert_map.numel())
        mapped = expert_map[flat_topk.clamp(0, expert_map.numel() - 1)].to(torch.long)
        experts = torch.where(valid, mapped, torch.full_like(mapped, -1))
    # Scatter active local routes into their dense destination rows without argsort.
    num_rows = expanded.numel()
    if num_rows == 0:
        empty = expanded.new_empty((0,), dtype=torch.long)
        return empty, empty.clone()
    dst = expanded.to(torch.long)
    local = (dst >= 0) & (dst < num_rows) & (experts >= 0) & (experts < count)
    safe_dst = torch.where(local, dst, num_rows)
    expert_buf = torch.zeros((num_rows + 1,), dtype=torch.long, device=expanded.device)
    expert_buf.scatter_(0, safe_dst, experts.to(torch.long))
    lora_buf = torch.full((num_rows + 1,), -1, dtype=torch.long, device=expanded.device)
    if slots.numel() > 0:
        orig_tok = torch.arange(num_rows, dtype=torch.long, device=expanded.device) // int(lora_context.top_k)
        lora_src = slots.reshape(-1).to(torch.long)[orig_tok.clamp(max=slots.numel() - 1)]
        lora_buf.scatter_(0, safe_dst, lora_src)
    return expert_buf[:num_rows], lora_buf[:num_rows]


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
    allow_all_slot0_active: bool = True,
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
        allow_all_slot0_active
        and not is_capturing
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
    if getattr(lora_context, "use_ep", False):
        return _recover_ep_allgather_rows(
            lora_context,
            expanded_row_idx,
            topk_ids,
            need_raw_routing=need_raw_routing,
            group_list=group_list,
            group_list_type=group_list_type,
        )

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

    lora_per_row = exchanged_lora_indices.reshape(-1).to(torch.long)
    # Supply explicit host-known output_size to avoid a device->host stream sync inside repeat_interleave.
    try:
        expert_per_row = torch.repeat_interleave(
            torch.arange(num_local_experts, device=group_list.device),
            group_list,
            output_size=lora_per_row.numel(),
        )
    except RuntimeError as exc:
        raise AssertionError(
            "AlltoAll MoE LoRA routing metadata is misaligned: "
            f"group_list does not match {lora_per_row.numel()} LoRA indices."
        ) from exc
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
        fully_sharded=bool(getattr(lora_context, "fully_sharded", False) and getattr(lora_context, "tp_size", 1) > 1),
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
            fully_sharded=bool(
                getattr(lora_context, "fully_sharded", False) and getattr(lora_context, "tp_size", 1) > 1
            ),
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
    ep_size: int = 1
    global_num_experts: int = 0
    expert_map: torch.Tensor | None = None
    layer_lora_slots: set[int] | None = None
    ep_lora_slots: set[int] | None = None
    replicated_batch: bool = True
    split_lora_indices: torch.Tensor | None = None
    permuted_lora_indices: torch.Tensor | None = None
    exchanged_lora_indices: torch.Tensor | None = None
    dp_size: int = 1
    gathered_lora_indices: torch.Tensor | None = None
    w13_lora_a_packed: torch.Tensor | None = None
    w13_lora_b_packed: torch.Tensor | None = None
    w13_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w13_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_a_flat: tuple[torch.Tensor, ...] | None = None
    w2_lora_b_flat: tuple[torch.Tensor, ...] | None = None
    precomputed_moe_lora_indices: tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, int] | None = None
    _linear_expert_map_cache: tuple[torch.Tensor, int | None, int, int | None] | None = None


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
        self._validate_expert_placement()
        # Match upstream FusedMoEWithLoRA: EP collapses the MoE TP dimension
        # to one and shards experts across the original TP group.  Using the
        # global TP rank/size here would incorrectly TP-slice every local
        # expert's LoRA weights a second time.
        moe_parallel_config = self.moe_config.moe_parallel_config
        self.tp_size = moe_parallel_config.tp_size
        self.tp_rank = moe_parallel_config.tp_rank
        self.device = _get_lora_device(base_layer)
        if vllm_version_is("0.35.0"):
            self._enable_aux_cuda_stream = envs.VLLM_LORA_ENABLE_DUAL_STREAM
        else:
            self._enable_aux_cuda_stream = False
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

    def _verify_lora_config(self, lora_config: LoRAConfig) -> None:
        super()._verify_lora_config(lora_config)
        if self.fully_sharded and self.tp_size > 1:
            reason = get_moe_lora_unsupported_reason(self.moe_config, lora_config)
            raise NotImplementedError(
                reason or f"Ascend MoE LoRA does not support --fully-sharded-loras (tp={self.tp_size})."
            )

    def _validate_expert_placement(self) -> None:
        # Match upstream FusedMoEWithLoRA._ep_check for expert placement while
        # skipping its GPU-only all2all_backend assertion: Ascend uses its own
        # MoECommType.ALLTOALL path and defaults all2all_backend to
        # "flashinfer_all2allv" when FlashComm1 is disabled.
        if self.use_ep:
            placement = self.base_layer.expert_placement_strategy
            # Current MoE LoRA weight loading assumes each EP rank owns a
            # contiguous range of global experts, which only holds under linear
            # placement.
            if placement != "linear":
                raise ValueError(
                    "Fused MoE LoRA with EP requires linear expert placement: "
                    "adapter loading assumes a contiguous range of experts "
                    f"on each rank, got '{placement}'. "
                    "Set expert_placement_strategy='linear' "
                    "(--expert-placement-strategy linear) to use MoE LoRA "
                    "with expert parallelism."
                )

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

    def _sync_ep_lora_slot(self, index: int, local_has_slot: bool, *, local_failed: bool = False) -> tuple[bool, bool]:
        """Align EP-wide loaded slot presence and failure status across ranks."""
        flags = [int(local_has_slot), int(local_failed)]
        reduced = sync_ep_flags(flags, device=self.device) if self.use_ep else flags
        any_has_slot, any_failed = bool(reduced[0]), bool(reduced[1])
        (self._ep_lora_slots.add if (any_has_slot and not any_failed) else self._ep_lora_slots.discard)(index)
        return any_has_slot, any_failed

    @contextmanager
    def _suppress_ep_sync(self):
        prev, self._in_set_lora = self._in_set_lora, True
        try:
            yield prev
        finally:
            self._in_set_lora = prev

    def _apply_local_lora_slot(self, index: int, module_lora=None, *, clear_ep: bool = False) -> bool:
        """Apply or reset local slot weights without issuing a nested EP collective."""
        with self._suppress_ep_sync():
            try:
                if not module_lora:
                    super().reset_lora(index)
                    self._lora_slots.discard(index)
                    return False
                super().set_lora(index, module_lora.lora_a, module_lora.lora_b)
                self._lora_slots.add(index)
                return True
            except Exception:
                self._lora_slots.discard(index)
                raise
            finally:
                if clear_ep:
                    self._ep_lora_slots.discard(index)

    def _run_ep_slot_update(self, index: int, lora_a=None, lora_b=None, *, is_set: bool) -> None:
        local_err: Exception | None = None
        with self._suppress_ep_sync() as prev:
            try:
                super().set_lora(index, lora_a, lora_b) if is_set else super().reset_lora(index)
                (self._lora_slots.add if is_set else self._lora_slots.discard)(index)
            except Exception as err:
                local_err = err
                self._lora_slots.discard(index)
        if prev:
            if local_err is not None:
                raise local_err
            return
        if self._sync_ep_lora_slot(index, is_set and local_err is None, local_failed=local_err is not None)[1]:
            if is_set or local_err is None:
                try:
                    self._apply_local_lora_slot(index, clear_ep=True)
                except Exception:
                    if local_err is None:
                        raise
            if local_err is not None:
                raise local_err
            action = "loading" if is_set else "updating"
            raise RuntimeError(f"Peer EP rank failed while {action} MoE LoRA slot {index}; rolled back slot {index}.")

    def reset_lora(self, index: int) -> None:
        self._run_ep_slot_update(index, is_set=False)

    def set_lora(self, index: int, lora_a, lora_b) -> None:
        self._run_ep_slot_update(index, lora_a, lora_b, is_set=True)

    def _build_lora_context(self):
        ctx = super()._build_lora_context()

        def _flat_contiguous(tensors: object, *, single_only: bool = False) -> tuple[torch.Tensor, ...] | None:
            if not isinstance(tensors, tuple) or not tensors:
                return None
            if single_only and len(tensors) != 1:
                return None
            if not all(isinstance(t, torch.Tensor) and t.ndim >= 3 and t.is_contiguous() for t in tensors):
                return None
            return tuple(t.view(-1, t.shape[-2], t.shape[-1]) for t in tensors)

        re_mod = getattr(self.base_layer, "routed_experts", None)
        expert_map = getattr(re_mod, "ascend_expert_map", None)
        if expert_map is None:
            expert_map = getattr(self.base_layer, "expert_map", None)
        ep_cfg = getattr(self.moe_config, "moe_parallel_config", None)
        dp_size = int(getattr(ep_cfg, "dp_size", getattr(self.moe_config, "dp_size", 1)))
        linear_expert_map_cache: tuple[torch.Tensor, int | None, int, int | None] | None = None
        local_n = getattr(ctx, "local_num_experts", None)
        if (
            isinstance(expert_map, torch.Tensor)
            and isinstance(local_n, int)
            and local_n > 0
            and not expert_map.is_meta
            and not _is_lora_graph_capturing()
            and not _lora_is_capturing()
        ):
            linear_expert_map_cache = (
                expert_map,
                None if expert_map.is_inference() else int(expert_map._version),
                local_n,
                _detect_linear_expert_map_offset(expert_map, local_n),
            )
        return AscendMoELoRAContext(
            **{f.name: getattr(ctx, f.name) for f in fields(MoELoRAContext)},
            use_ep=bool(getattr(ep_cfg, "use_ep", self.use_ep)),
            ep_rank=int(getattr(ep_cfg, "ep_rank", 0)),
            ep_size=int(getattr(ep_cfg, "ep_size", 1)),
            dp_size=dp_size,
            global_num_experts=int(getattr(self.moe_config, "num_experts", 0)),
            expert_map=expert_map,
            layer_lora_slots=self._lora_slots,
            ep_lora_slots=self._ep_lora_slots,
            replicated_batch=dp_size == 1,
            w13_lora_a_packed=getattr(self, "_w13_lora_a_packed", None),
            w13_lora_b_packed=getattr(self, "_w13_lora_b_packed", None),
            w13_lora_a_flat=_flat_contiguous(ctx.w13_lora_a_stacked, single_only=True),
            w13_lora_b_flat=_flat_contiguous(ctx.w13_lora_b_stacked, single_only=True),
            w2_lora_a_flat=_flat_contiguous(ctx.w2_lora_a_stacked),
            w2_lora_b_flat=_flat_contiguous(ctx.w2_lora_b_stacked),
            _linear_expert_map_cache=linear_expert_map_cache,
        )

    # ------------------------------------------------------------------
    # Mapping
    # ------------------------------------------------------------------
    def set_mapping(self, punica_wrapper):
        # Publish per-layer MoELoRAContext through the Ascend MoE runner once punica_wrapper is bound.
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
        moe_config = getattr(source_layer, "moe_config", None)
        dp_size = getattr(moe_config, "dp_size", 1)
        if dp_size > 1:
            logger.warning_once(
                "Ascend MoE LoRA does not support data_parallel_size > 1 (dp_size=%d); "
                "skipping routed-expert LoRA wrapping; routed-expert adapters will be rejected.",
                dp_size,
            )
            return False
        reason = get_moe_lora_unsupported_reason(moe_config, lora_config)
        if reason is not None:
            logger.warning_once("%s", reason)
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
