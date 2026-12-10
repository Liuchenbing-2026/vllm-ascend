# SPDX-License-Identifier: Apache-2.0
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
"""Small-M UB-resident Triton kernels for AllGather MoE token routing and unpermute.

For small decode batches (M <= 32, M * top_k <= 256, E <= 512, EP == 1, BF16/FP16),
``torch_npu.npu_moe_init_routing_v2`` launches a full-chip multi-core sort with
cross-core synchronization barriers, and ``torch_npu.npu_moe_token_unpermute`` runs
with low parallelism on single-token batches. These kernels eliminate global sort
barriers and parallelize unpermute across hidden-dimension tiles with zero atomics
and zero serving-phase recompilations across dynamic batch sizes.
"""

from __future__ import annotations

import torch
from vllm import envs
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_ascend.ascend_config import get_ascend_config
from vllm_ascend.device.hardware_profile import HardwareCapability, get_current_hardware_profile

# Eligibility bounds for the small-M UB-resident routing fast path.
# Hardware-profile-specific caps match real NPUGraph crossover measurements:
# - Atlas A5: init_routing M <= 16 (3.81x at M=1, 1.46x at M=16), unpermute M <= 8 (1.46x at M=4).
# - Atlas A2: init_routing M <= 8 (3.01x BF16 / 2.51x quant_mode=1 at M=1, 1.89x at M=8),
#   unpermute disabled (0) because aclnnMoeTokenUnpermute is faster at M >= 2 on A2.
SMALL_M_MAX_TOKENS = 32
SMALL_M_MAX_TOPK = 16
SMALL_M_MAX_EXPANDED_ROWS = 256
SMALL_M_MAX_EXPERTS = 512
_SUPPORTED_QUANT_MODES = (-1, 1)

# Kernel tiling constants:
# - _INIT_ROUTING_BLOCK_N = 64: matches one 256-byte Ascend AIV vector register (64 x int32),
#   running in a single pass for M * top_k <= 64 and at most 4 passes up to 256.
# - _INIT_ROUTING_BLOCK_E = 32: keeps the [BLOCK_E, BLOCK_N] = [32, 64] match tile at 8 KiB
#   in Unified Buffer while exposing 8 parallel histogram programs for E = 256.
# - _INIT_ROUTING_BLOCK_H = 2048: copies one full 4 KiB BF16/FP16 Qwen4 hidden row in a single
#   contiguous 1D DMA transfer.
# - _UNPERMUTE_BLOCK_H = 512: splits H = 2048 into 4 parallel AIV programs at M = 1 (vs blk=1
#   in aclnnMoeTokenUnpermute) while staying well under the 192 KiB UB budget.
_INIT_ROUTING_BLOCK_N = 64
_INIT_ROUTING_BLOCK_E = 32
_INIT_ROUTING_BLOCK_H = 2048
_UNPERMUTE_BLOCK_H = 512

_SUPPORTED_ACTIVATION_DTYPES = (torch.bfloat16, torch.float16)
_SUPPORTED_INDEX_DTYPES = (torch.int32, torch.int64)
_SUPPORTED_PROBS_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _is_super_kernel_enabled() -> bool:
    try:
        return bool(get_ascend_config().ascend_compilation_config.enable_super_kernel)
    except RuntimeError:
        # Unit tests or standalone operator callers may run without init_ascend_config.
        return False


def _is_valid_positive_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _is_valid_non_negative_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


if HAS_TRITON:

    @triton.jit(
        do_not_specialize=[
            "num_pairs",
            "num_experts",
            "hidden_size",
            "stride_x_m",
            "stride_out_n",
        ],
    )
    def _small_m_moe_init_routing_kernel(
        hidden_states_ptr,
        topk_ids_ptr,
        expanded_x_ptr,
        expanded_row_idx_ptr,
        expert_tokens_ptr,
        dynamic_scale_ptr,
        stride_x_m,
        stride_out_n,
        num_pairs,
        num_experts,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_E: tl.constexpr,
        BLOCK_H: tl.constexpr,
        KEY_STRIDE: tl.constexpr,
        QUANT_INT8: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        if pid < num_pairs:
            # Each program pid in [0, num_pairs) owns one original flat (token, k) pair.
            # Packing (expert_id, flat_index) into key = expert_id * KEY_STRIDE + flat_index
            # induces a strict total order matching stable ascending sort by expert_id.
            my_expert = tl.load(topk_ids_ptr + pid).to(tl.int32)
            my_key = my_expert * KEY_STRIDE + pid

            # Accumulate rank in int32; each chunk sum is in [0, BLOCK_N] <= 64 << 2^24,
            # so fp32 vcadd reduction followed by cast to int32 is bit-exact.
            rank = pid - pid
            for j_base in range(0, num_pairs, BLOCK_N):
                j_offs = j_base + tl.arange(0, BLOCK_N)
                j_mask = j_offs < num_pairs
                e_j = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=0).to(tl.int32)
                key_j = e_j * KEY_STRIDE + j_offs
                is_before = j_mask & (key_j < my_key)
                rank += tl.sum(is_before.to(tl.float32), axis=0).to(tl.int32)

            tl.store(expanded_row_idx_ptr + pid, rank)

            src_row = (pid // TOP_K).to(tl.int64)
            dst_row = rank.to(tl.int64)
            src_base = hidden_states_ptr + src_row * stride_x_m
            dst_base = expanded_x_ptr + dst_row * stride_out_n
            if QUANT_INT8:
                # Single-pass per-token symmetric INT8 quantization (hidden_size <= BLOCK_H).
                # Pure-vector round-to-nearest-even avoids scalarized libdevice.rint (~12x faster on AIV).
                h_offs = tl.arange(0, BLOCK_H)
                h_mask = h_offs < hidden_size
                vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                amax = tl.max(tl.abs(vals), axis=0)
                scale = amax / 127.0
                inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
                scaled = vals * inv_scale
                scaled_half = scaled + 0.5
                floored = tl.floor(scaled_half)
                floored_i32 = floored.to(tl.int32)
                is_odd_tie = (scaled_half == floored) & ((floored_i32 & 1) == 1)
                quant = tl.where(is_odd_tie, floored_i32 - 1, floored_i32)
                quant = tl.minimum(tl.maximum(quant, -128), 127).to(tl.int8)
                tl.store(dst_base + h_offs, quant, mask=h_mask)
                tl.store(dynamic_scale_ptr + dst_row, scale)
            else:
                for h_base in range(0, hidden_size, BLOCK_H):
                    h_offs = h_base + tl.arange(0, BLOCK_H)
                    h_mask = h_offs < hidden_size
                    vals = tl.load(src_base + h_offs, mask=h_mask, other=0.0)
                    tl.store(dst_base + h_offs, vals, mask=h_mask)
        else:
            # Tail programs compute exact per-expert token counts without atomics.
            hist_pid = pid - num_pairs
            e_offs = hist_pid * BLOCK_E + tl.arange(0, BLOCK_E)
            e_mask = e_offs < num_experts
            counts_f32 = tl.zeros([BLOCK_E], dtype=tl.float32)

            for j_base in range(0, num_pairs, BLOCK_N):
                j_offs = j_base + tl.arange(0, BLOCK_N)
                j_mask = j_offs < num_pairs
                e_j = tl.load(topk_ids_ptr + j_offs, mask=j_mask, other=-1).to(tl.int32)
                matches = (e_offs[:, None] == e_j[None, :]) & j_mask[None, :]
                counts_f32 += tl.sum(matches.to(tl.float32), axis=1)

            tl.store(
                expert_tokens_ptr + e_offs,
                counts_f32.to(tl.int32).to(tl.int64),
                mask=e_mask,
            )

    @triton.jit(
        do_not_specialize=[
            "num_permuted_rows",
            "hidden_size",
            "stride_perm_n",
            "stride_probs_m",
            "stride_out_m",
        ],
    )
    def _small_m_moe_token_unpermute_kernel(
        permuted_tokens_ptr,
        sorted_indices_ptr,
        probs_ptr,
        output_ptr,
        stride_perm_n,
        stride_probs_m,
        stride_out_m,
        num_permuted_rows,
        hidden_size,
        TOP_K: tl.constexpr,
        BLOCK_H: tl.constexpr,
    ) -> None:
        pid = tl.program_id(0)
        num_h_tiles = tl.cdiv(hidden_size, BLOCK_H)
        token_idx = pid // num_h_tiles
        h_tile = pid % num_h_tiles

        h_offs = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        h_mask = h_offs < hidden_size

        acc = tl.zeros([BLOCK_H], dtype=tl.float32)
        idx_base = token_idx * TOP_K
        probs_row_ptr = probs_ptr + token_idx.to(tl.int64) * stride_probs_m

        for k in tl.static_range(TOP_K):
            row_idx = tl.load(sorted_indices_ptr + idx_base + k).to(tl.int32)
            row_valid = (row_idx >= 0) & (row_idx < num_permuted_rows)
            safe_row = tl.where(row_valid, row_idx, 0).to(tl.int64)
            elem_mask = h_mask & row_valid
            prob = tl.load(probs_row_ptr + k).to(tl.float32)
            vals = tl.load(
                permuted_tokens_ptr + safe_row * stride_perm_n + h_offs,
                mask=elem_mask,
                other=0.0,
            ).to(tl.float32)
            # Mask the entire product term to prevent NaN/Inf * 0 on invalid rows.
            acc += tl.where(elem_mask, vals * prob, 0.0)

        tl.store(
            output_ptr + token_idx.to(tl.int64) * stride_out_m + h_offs,
            acc.to(output_ptr.dtype.element_ty),
            mask=h_mask,
        )


def can_use_small_m_moe_init_routing(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_map: torch.Tensor | None,
    global_redundant_expert_num: int,
    num_experts: int,
    num_local_experts: int,
    expected_top_k: int,
    quant_mode: int,
    dynamic_scale: torch.Tensor | None,
    has_lora_active: bool,
) -> bool:
    """Return True when TokenDispatcherWithAllGather.token_dispatch may use the small-M Triton kernel."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or _is_super_kernel_enabled():
        return False
    profile = get_current_hardware_profile()
    max_tokens = profile.small_m_moe_init_routing_max_tokens
    if max_tokens <= 0 or not profile.supports(HardwareCapability.TRITON_SMALL_M_MOE_ROUTING):
        return False
    if has_lora_active or expert_map is not None or dynamic_scale is not None:
        return False
    if not _is_valid_non_negative_int(global_redundant_expert_num) or global_redundant_expert_num != 0:
        return False
    if not _is_valid_positive_int(num_experts) or not _is_valid_positive_int(num_local_experts):
        return False
    if num_local_experts != num_experts or num_local_experts > SMALL_M_MAX_EXPERTS:
        return False
    if not _is_valid_positive_int(expected_top_k) or expected_top_k > SMALL_M_MAX_TOPK:
        return False
    if isinstance(quant_mode, bool) or quant_mode not in _SUPPORTED_QUANT_MODES:
        return False
    if hidden_states.device.type != "npu" or topk_ids.device != hidden_states.device:
        return False
    if hidden_states.ndim != 2 or topk_ids.ndim != 2:
        return False
    if hidden_states.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        return False
    if topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES:
        return False
    if hidden_states.stride(-1) != 1 or not topk_ids.is_contiguous():
        return False

    num_tokens, hidden_size = hidden_states.shape
    if hidden_size <= 0 or num_tokens <= 0 or num_tokens > max_tokens:
        return False
    if quant_mode == 1 and hidden_size > _INIT_ROUTING_BLOCK_H:
        return False
    if topk_ids.shape != (num_tokens, expected_top_k):
        return False
    return num_tokens * expected_top_k <= SMALL_M_MAX_EXPANDED_ROWS


def can_use_small_m_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
    *,
    num_experts: int,
    num_local_experts: int,
    restore_shape: torch.Size,
    has_lora_active: bool,
    bias: torch.Tensor | None = None,
) -> bool:
    """Return True when TokenDispatcherWithAllGather.token_combine may use the small-M Triton kernel."""
    if not HAS_TRITON or envs.VLLM_BATCH_INVARIANT or _is_super_kernel_enabled():
        return False
    profile = get_current_hardware_profile()
    max_tokens = profile.small_m_moe_unpermute_max_tokens
    if max_tokens <= 0 or not profile.supports(HardwareCapability.TRITON_SMALL_M_MOE_ROUTING):
        return False
    if has_lora_active or bias is not None or len(restore_shape) != 2:
        return False
    if not _is_valid_positive_int(num_experts) or not _is_valid_positive_int(num_local_experts):
        return False
    if num_local_experts != num_experts or num_experts > SMALL_M_MAX_EXPERTS:
        return False
    if permuted_tokens.device.type != "npu":
        return False
    if sorted_indices.device != permuted_tokens.device or probs.device != permuted_tokens.device:
        return False
    if permuted_tokens.ndim != 2 or sorted_indices.ndim != 1 or probs.ndim != 2:
        return False
    if permuted_tokens.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        return False
    if sorted_indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        return False
    if probs.dtype not in _SUPPORTED_PROBS_DTYPES:
        return False
    if permuted_tokens.stride(-1) != 1 or probs.stride(-1) != 1 or not sorted_indices.is_contiguous():
        return False

    num_tokens, top_k = probs.shape
    num_permuted_rows, hidden_size = permuted_tokens.shape
    if hidden_size <= 0 or num_tokens <= 0 or num_tokens > max_tokens:
        return False
    if top_k <= 0 or top_k > SMALL_M_MAX_TOPK:
        return False
    num_pairs = num_tokens * top_k
    if num_pairs > SMALL_M_MAX_EXPANDED_ROWS:
        return False
    if sorted_indices.shape[0] != num_pairs or num_permuted_rows != num_pairs:
        return False
    return restore_shape == (num_tokens, hidden_size)


def _validate_init_routing_inputs(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
) -> tuple[int, int, int]:
    if not _is_valid_positive_int(num_experts):
        raise ValueError(f"num_experts must be a positive int, got {num_experts!r}")
    if num_experts > SMALL_M_MAX_EXPERTS:
        raise ValueError(f"num_experts ({num_experts}) exceeds SMALL_M_MAX_EXPERTS ({SMALL_M_MAX_EXPERTS})")
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D [M, H], got shape {tuple(hidden_states.shape)}")
    if topk_ids.ndim != 2:
        raise ValueError(f"topk_ids must be 2D [M, K], got shape {tuple(topk_ids.shape)}")
    if hidden_states.device != topk_ids.device:
        raise ValueError(
            f"hidden_states ({hidden_states.device}) and topk_ids ({topk_ids.device}) must be on the same device"
        )
    if hidden_states.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"hidden_states dtype must be BF16 or FP16, got {hidden_states.dtype}")
    if topk_ids.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise ValueError(f"topk_ids dtype must be int32 or int64, got {topk_ids.dtype}")
    if hidden_states.stride(-1) != 1:
        raise ValueError(f"hidden_states must have unit inner stride, got stride {hidden_states.stride()}")
    if not topk_ids.is_contiguous():
        raise ValueError("topk_ids must be contiguous")

    num_tokens, hidden_size = hidden_states.shape
    ids_tokens, top_k = topk_ids.shape
    if ids_tokens != num_tokens:
        raise ValueError(f"topk_ids rows ({ids_tokens}) must match hidden_states rows ({num_tokens})")
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    if top_k <= 0 or top_k > SMALL_M_MAX_TOPK:
        raise ValueError(f"top_k must be in [1, {SMALL_M_MAX_TOPK}], got {top_k}")
    if num_tokens > SMALL_M_MAX_TOKENS:
        raise ValueError(f"num_tokens ({num_tokens}) exceeds SMALL_M_MAX_TOKENS ({SMALL_M_MAX_TOKENS})")
    num_pairs = num_tokens * top_k
    if num_pairs > SMALL_M_MAX_EXPANDED_ROWS:
        raise ValueError(
            f"num_tokens * top_k ({num_pairs}) exceeds SMALL_M_MAX_EXPANDED_ROWS ({SMALL_M_MAX_EXPANDED_ROWS})"
        )
    return num_tokens, hidden_size, top_k


def _validate_unpermute_inputs(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> tuple[int, int, int, int]:
    if permuted_tokens.ndim != 2:
        raise ValueError(f"permuted_tokens must be 2D [N, H], got shape {tuple(permuted_tokens.shape)}")
    if sorted_indices.ndim != 1:
        raise ValueError(f"sorted_indices must be 1D [N], got shape {tuple(sorted_indices.shape)}")
    if probs.ndim != 2:
        raise ValueError(f"probs must be 2D [M, K], got shape {tuple(probs.shape)}")
    if sorted_indices.device != permuted_tokens.device or probs.device != permuted_tokens.device:
        raise ValueError("permuted_tokens, sorted_indices, and probs must be on the same device")
    if permuted_tokens.dtype not in _SUPPORTED_ACTIVATION_DTYPES:
        raise ValueError(f"permuted_tokens dtype must be BF16 or FP16, got {permuted_tokens.dtype}")
    if sorted_indices.dtype not in _SUPPORTED_INDEX_DTYPES:
        raise ValueError(f"sorted_indices dtype must be int32 or int64, got {sorted_indices.dtype}")
    if probs.dtype not in _SUPPORTED_PROBS_DTYPES:
        raise ValueError(f"probs dtype must be BF16, FP16, or FP32, got {probs.dtype}")
    if permuted_tokens.stride(-1) != 1:
        raise ValueError(f"permuted_tokens must have unit inner stride, got stride {permuted_tokens.stride()}")
    if probs.stride(-1) != 1:
        raise ValueError(f"probs must have unit inner stride, got stride {probs.stride()}")
    if not sorted_indices.is_contiguous():
        raise ValueError("sorted_indices must be contiguous")

    num_permuted_rows, hidden_size = permuted_tokens.shape
    num_tokens, top_k = probs.shape
    if hidden_size <= 0:
        raise ValueError(f"hidden_size must be positive, got {hidden_size}")
    if top_k <= 0 or top_k > SMALL_M_MAX_TOPK:
        raise ValueError(f"top_k must be in [1, {SMALL_M_MAX_TOPK}], got {top_k}")
    if num_tokens > SMALL_M_MAX_TOKENS:
        raise ValueError(f"num_tokens ({num_tokens}) exceeds SMALL_M_MAX_TOKENS ({SMALL_M_MAX_TOKENS})")
    num_pairs = num_tokens * top_k
    if num_pairs > SMALL_M_MAX_EXPANDED_ROWS:
        raise ValueError(
            f"num_tokens * top_k ({num_pairs}) exceeds SMALL_M_MAX_EXPANDED_ROWS ({SMALL_M_MAX_EXPANDED_ROWS})"
        )
    if sorted_indices.shape[0] != num_pairs:
        raise ValueError(f"sorted_indices length ({sorted_indices.shape[0]}) must equal M * top_k ({num_pairs})")
    if num_tokens > 0 and num_permuted_rows <= 0:
        raise ValueError("permuted_tokens must have at least one row when num_tokens > 0")
    return num_tokens, num_permuted_rows, hidden_size, top_k


def small_m_moe_init_routing(
    hidden_states: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    num_experts: int,
    quant_mode: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Permute small-M tokens by expert ID and compute per-expert token counts.

    Matches ``torch_npu.npu_moe_init_routing_v2`` for ``EP == 1`` dispatch
    (``quant_mode in (-1, 1)``, ``expert_tokens_num_type=1``, ``active_expert_range=[0, num_experts]``):
      - ``expanded_x``: ``[M * K, H]``, ``int8`` when ``quant_mode == 1`` else ``hidden_states.dtype``.
      - ``expanded_row_idx``: ``[M * K]``, ``int32``, mapping each original flat
        ``(m * K + k)`` pair to its sorted row position in ``expanded_x``.
      - ``expert_tokens``: ``[num_experts]``, ``int64``, per-expert token counts.
      - ``dynamic_scale``: ``[M * K]``, ``float32`` when ``quant_mode == 1``, else ``None``.
    """
    if isinstance(quant_mode, bool) or quant_mode not in _SUPPORTED_QUANT_MODES:
        raise ValueError(f"quant_mode must be in {_SUPPORTED_QUANT_MODES}, got {quant_mode!r}")
    num_tokens, hidden_size, top_k = _validate_init_routing_inputs(hidden_states, topk_ids, num_experts)
    quant_int8 = quant_mode == 1
    if quant_int8 and hidden_size > _INIT_ROUTING_BLOCK_H:
        raise ValueError(f"quant_mode=1 requires hidden_size <= {_INIT_ROUTING_BLOCK_H}, got {hidden_size}")
    num_pairs = num_tokens * top_k
    out_dtype = torch.int8 if quant_int8 else hidden_states.dtype
    expanded_x = torch.empty((num_pairs, hidden_size), dtype=out_dtype, device=hidden_states.device)
    expanded_row_idx = torch.empty((num_pairs,), dtype=torch.int32, device=hidden_states.device)
    dynamic_scale = torch.empty((num_pairs,), dtype=torch.float32, device=hidden_states.device) if quant_int8 else None
    if num_pairs == 0:
        expert_tokens = torch.zeros((num_experts,), dtype=torch.int64, device=hidden_states.device)
        return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale

    if not HAS_TRITON:
        raise RuntimeError("small_m_moe_init_routing requires Triton.")
    if hidden_states.device.type != "npu":
        raise ValueError(f"small_m_moe_init_routing requires an NPU tensor, got {hidden_states.device}")

    expert_tokens = torch.empty((num_experts,), dtype=torch.int64, device=hidden_states.device)
    scale_ptr = dynamic_scale if dynamic_scale is not None else expanded_row_idx
    num_hist_progs = triton.cdiv(num_experts, _INIT_ROUTING_BLOCK_E)
    grid = (num_pairs + num_hist_progs,)
    _small_m_moe_init_routing_kernel[grid](
        hidden_states,
        topk_ids,
        expanded_x,
        expanded_row_idx,
        expert_tokens,
        scale_ptr,
        hidden_states.stride(0),
        expanded_x.stride(0),
        num_pairs,
        num_experts,
        hidden_size,
        TOP_K=top_k,
        BLOCK_N=_INIT_ROUTING_BLOCK_N,
        BLOCK_E=_INIT_ROUTING_BLOCK_E,
        BLOCK_H=_INIT_ROUTING_BLOCK_H,
        KEY_STRIDE=SMALL_M_MAX_EXPANDED_ROWS,
        QUANT_INT8=quant_int8,
    )
    return expanded_x, expanded_row_idx, expert_tokens, dynamic_scale


def small_m_moe_token_unpermute(
    permuted_tokens: torch.Tensor,
    sorted_indices: torch.Tensor,
    probs: torch.Tensor,
) -> torch.Tensor:
    """Gather and weight-sum small-M expert outputs back to original token order.

    Matches ``torch_npu.npu_moe_token_unpermute(permuted_tokens, sorted_indices, probs)``
    with FP32 accumulation and parallel hidden-dimension tiling across AIV cores.
    """
    num_tokens, num_permuted_rows, hidden_size, top_k = _validate_unpermute_inputs(
        permuted_tokens, sorted_indices, probs
    )
    output = torch.empty((num_tokens, hidden_size), dtype=permuted_tokens.dtype, device=permuted_tokens.device)
    if num_tokens == 0:
        return output

    if not HAS_TRITON:
        raise RuntimeError("small_m_moe_token_unpermute requires Triton.")
    if permuted_tokens.device.type != "npu":
        raise ValueError(f"small_m_moe_token_unpermute requires an NPU tensor, got {permuted_tokens.device}")

    num_h_tiles = triton.cdiv(hidden_size, _UNPERMUTE_BLOCK_H)
    grid = (num_tokens * num_h_tiles,)
    _small_m_moe_token_unpermute_kernel[grid](
        permuted_tokens,
        sorted_indices,
        probs,
        output,
        permuted_tokens.stride(0),
        probs.stride(0),
        output.stride(0),
        num_permuted_rows,
        hidden_size,
        TOP_K=top_k,
        BLOCK_H=_UNPERMUTE_BLOCK_H,
    )
    return output
