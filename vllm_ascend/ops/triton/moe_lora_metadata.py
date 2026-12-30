# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused Triton metadata and active-row MoE LoRA compute kernels for Ascend."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# 64 int64 elements = 512 B per vector; smaller tiles spread latency-bound
# decode metadata work across more AI Vector cores while keeping UB usage tiny.
MOE_LORA_META_BLOCK_SIZE = 64
_MAX_GRID = 65535
_VALID_INT_INDEX_DTYPES = (torch.int32, torch.int64)
_VALID_ADAPTER_ENABLED_DTYPES = (torch.int32, torch.int64, torch.bool)
_VALID_FLOAT_DTYPES = (torch.bfloat16, torch.float16)
_PERSISTENT_AIV_CORES = 48
_ACTIVE_QUANT_1PASS_MAX_D = 8192
_ACTIVE_SWIGLU_QUANT_1PASS_MAX_D = 4096
_FUSED_W13_MAX_INTER_SIZE = 2048
_FUSED_W13_MAX_INTER_RANK_ELEMS = 16384
_FUSED_W13_SHRINK_BLOCK_H = 256
_FUSED_W13_SUPPORTED_RANKS = (1, 2, 4, 8, 16)
_FUSED_W2_BLOCK_N = 512
_FUSED_W2_SUPPORTED_RANKS = (1, 2, 4, 8, 16, 32)


def _check_int_index_tensor(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in _VALID_INT_INDEX_DTYPES:
        raise ValueError(f"{name} must have int32 or int64 dtype, got {tensor.dtype}.")


def _check_adapter_enabled(tensor: torch.Tensor) -> None:
    if tensor.dtype not in _VALID_ADAPTER_ENABLED_DTYPES:
        raise ValueError(f"adapter_enabled must have int32, int64, or bool dtype, got {tensor.dtype}.")


def _check_a3_triton(op_name: str) -> None:
    if not HAS_TRITON:
        raise RuntimeError(f"{op_name} custom op requires Triton.")
    if get_ascend_device_type() != AscendDeviceType.A3:
        raise NotImplementedError(f"{op_name} custom op is supported only on Atlas A3.")


def _check_group_list(gl: torch.Tensor, device: torch.device, group_list_type: int) -> None:
    _check_int_index_tensor(gl, "group_list")
    if gl.device != device:
        raise ValueError(f"group_list device ({gl.device}) must match input device ({device}).")
    if group_list_type not in (0, 1):
        raise ValueError(f"group_list_type must be 0 or 1, got {group_list_type}.")
    if not (0 < gl.numel() <= 512):
        raise ValueError(f"group_list length must be in [1, 512], got {gl.numel()}.")


def _check_int64_out(tensor: torch.Tensor, min_len: int, device: torch.device, name: str) -> None:
    if tensor.dtype != torch.int64 or not tensor.is_contiguous() or tensor.device != device or tensor.numel() < min_len:
        raise ValueError(f"{name} must be contiguous int64 on {device} with len >= {min_len}.")


def _check_index_vec(tensor: torch.Tensor, min_len: int, device: torch.device, name: str) -> None:
    _check_int_index_tensor(tensor, name)
    if tensor.device != device:
        raise ValueError(f"{name} device ({tensor.device}) must match {device}.")
    if tensor.numel() < min_len:
        raise ValueError(f"{name} length ({tensor.numel()}) must be >= {min_len}.")


def _validate_lora_weight_2d(
    weight: torch.Tensor,
    expected_rows: int,
    expected_cols: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> tuple[int, int]:
    """Validate 3D/4D LoRA weight shape, device, dtype, and strides; return ``(num_slots, slot_stride)``."""
    if weight.dim() not in (3, 4):
        raise ValueError(f"{name} must be 3D or 4D, got {weight.dim()}D.")
    if weight.device != device:
        raise ValueError(f"{name} device ({weight.device}) must match {device}.")
    if weight.dtype != dtype:
        raise ValueError(f"{name} dtype ({weight.dtype}) must match {dtype}.")
    if weight.size(-2) != expected_rows or weight.size(-1) != expected_cols:
        raise ValueError(
            f"{name} last two dims {tuple(weight.shape[-2:])} must match ({expected_rows}, {expected_cols})."
        )
    if weight.stride(-1) != 1 or (expected_rows > 1 and weight.stride(-2) != expected_cols):
        raise ValueError(f"{name} innermost 2D slice must be contiguous, got strides {weight.stride()}.")
    min_stride = expected_rows * expected_cols
    if weight.dim() == 3:
        num_slots = weight.size(0)
        slot_stride = min_stride if num_slots <= 1 else weight.stride(0)
    else:
        num_slots = weight.size(0) * weight.size(1)
        if weight.size(1) == 1:
            slot_stride = min_stride if weight.size(0) <= 1 else weight.stride(0)
        else:
            slot_stride = weight.stride(1)
            if weight.size(0) > 1 and weight.stride(0) != weight.size(1) * slot_stride:
                raise ValueError(f"{name} 4D leading strides {weight.stride()} are not slot-uniform.")
    if num_slots <= 0 or slot_stride < min_stride:
        raise ValueError(f"{name} has invalid slot layout: num_slots={num_slots}, stride={slot_stride}.")
    return num_slots, slot_stride


def _validate_paired_lora_weights(
    w0: torch.Tensor,
    w1: torch.Tensor,
    expected_rows: int,
    expected_cols: int,
    device: torch.device,
    dtype: torch.dtype,
    name: str,
) -> tuple[int, int]:
    """Validate paired slice weights share identical shape and slot stride."""
    slots0, stride0 = _validate_lora_weight_2d(w0, expected_rows, expected_cols, device, dtype, f"{name}0")
    slots1, stride1 = _validate_lora_weight_2d(w1, expected_rows, expected_cols, device, dtype, f"{name}1")
    if w0.shape != w1.shape or (slots0, stride0) != (slots1, stride1):
        raise ValueError(
            f"{name}0 and {name}1 must share shape and slot stride: "
            f"({tuple(w0.shape)}, {stride0}) vs ({tuple(w1.shape)}, {stride1})."
        )
    return slots0, stride0


if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_rows", "num_token_lora", "ep_offset"])
    def _build_allgather_moe_lora_indices_kernel(
        expanded_row_idx_ptr,
        topk_ids_ptr,
        token_lora_ptr,
        adapter_enabled_ptr,
        group_list_ptr,
        expert_out_ptr,
        lora_out_ptr,
        per_expert_out_ptr,
        shared_out_ptr,
        expand_2x_out_ptr,
        num_rows,
        num_token_lora,
        ep_offset,
        TOP_K: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
        WRITE_SHARED: tl.constexpr,
        WRITE_EXPAND_2X: tl.constexpr,
        EXPAND_2X_SHARED: tl.constexpr,
        WRITE_EXPERT_LORA: tl.constexpr,
        USE_TAIL_CLEAR: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Scatter AllGather routing and build combined/shared/2x-expand indices in one launch."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        num_token_lora_i64 = tl.cast(num_token_lora, tl.int64)
        ep_offset_i64 = tl.cast(ep_offset, tl.int64)
        active_rows = num_rows_i64
        if USE_TAIL_CLEAR:
            if GROUP_LIST_IS_CUMSUM:
                active_rows = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
            else:
                e_offs = tl.arange(0, GROUP_LIST_PAD)
                e_mask = e_offs < NUM_LOCAL_EXPERTS
                counts = tl.load(group_list_ptr + e_offs, mask=e_mask, other=0).to(tl.int64)
                active_rows = tl.sum(counts, axis=0)
            active_rows = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows, num_rows_i64))

        num_tiles = (num_rows_i64 + (BLOCK_SIZE - 1)) // BLOCK_SIZE
        lane_i64 = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        tile = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while tile < num_tiles:
            flat_i64 = tile * BLOCK_SIZE + lane_i64
            mask = flat_i64 < num_rows_i64

            dst = tl.load(expanded_row_idx_ptr + flat_i64, mask=mask, other=-1).to(tl.int64)
            row_bound = active_rows if USE_TAIL_CLEAR else num_rows_i64
            valid_dst = mask & (dst >= 0) & (dst < row_bound)

            expert_id = tl.load(topk_ids_ptr + flat_i64, mask=valid_dst, other=-1).to(tl.int64) - ep_offset_i64
            orig_tok = flat_i64 // TOP_K
            in_lora_table = (orig_tok >= 0) & (orig_tok < num_token_lora_i64)
            safe_tok = tl.where(in_lora_table, orig_tok, 0)
            lora_id = tl.load(token_lora_ptr + safe_tok, mask=valid_dst & in_lora_table, other=-1).to(tl.int64)

            if WRITE_EXPERT_LORA:
                tl.store(expert_out_ptr + dst, expert_id.to(expert_out_ptr.dtype.element_ty), mask=valid_dst)
                tl.store(lora_out_ptr + dst, lora_id.to(lora_out_ptr.dtype.element_ty), mask=valid_dst)

            valid_expert = (expert_id >= 0) & (expert_id < NUM_EXPERTS)
            if NUM_SLOTS == 1:
                enabled = tl.load(adapter_enabled_ptr) != 0
                active = (lora_id == 0) & valid_expert & enabled
                combined = tl.where(active, expert_id, -1)
            else:
                valid_slot = (lora_id >= 0) & (lora_id < NUM_SLOTS)
                safe_slot = tl.where(valid_slot, lora_id, 0)
                enabled = tl.load(adapter_enabled_ptr + safe_slot, mask=valid_dst & valid_slot, other=0) != 0
                active = valid_slot & valid_expert & enabled
                combined = tl.where(active, lora_id * NUM_EXPERTS + expert_id, -1)
            tl.store(per_expert_out_ptr + dst, combined.to(per_expert_out_ptr.dtype.element_ty), mask=valid_dst)

            if WRITE_SHARED:
                shared = tl.where(active, lora_id, -1)
                tl.store(shared_out_ptr + dst, shared.to(shared_out_ptr.dtype.element_ty), mask=valid_dst)

            if WRITE_EXPAND_2X:
                base_idx = lora_id if EXPAND_2X_SHARED else combined
                even_idx = tl.where(active, base_idx * 2, -1)
                odd_idx = tl.where(active, base_idx * 2 + 1, -1)
                tl.store(expand_2x_out_ptr + dst * 2, even_idx.to(expand_2x_out_ptr.dtype.element_ty), mask=valid_dst)
                tl.store(
                    expand_2x_out_ptr + dst * 2 + 1,
                    odd_idx.to(expand_2x_out_ptr.dtype.element_ty),
                    mask=valid_dst,
                )

            if USE_TAIL_CLEAR:
                # Disjoint tail [active_rows, num_rows) receives no scatter writes,
                # eliminating a separate per-layer meta_buf.fill_(-1) kernel launch.
                tail_mask = mask & (flat_i64 >= active_rows)
                neg_one = tl.full((BLOCK_SIZE,), -1, dtype=tl.int64)
                if WRITE_EXPERT_LORA:
                    tl.store(expert_out_ptr + flat_i64, neg_one.to(expert_out_ptr.dtype.element_ty), mask=tail_mask)
                    tl.store(lora_out_ptr + flat_i64, neg_one.to(lora_out_ptr.dtype.element_ty), mask=tail_mask)
                tl.store(per_expert_out_ptr + flat_i64, neg_one.to(per_expert_out_ptr.dtype.element_ty), mask=tail_mask)
                if WRITE_SHARED:
                    tl.store(shared_out_ptr + flat_i64, neg_one.to(shared_out_ptr.dtype.element_ty), mask=tail_mask)
                if WRITE_EXPAND_2X:
                    tl.store(
                        expand_2x_out_ptr + flat_i64 * 2,
                        neg_one.to(expand_2x_out_ptr.dtype.element_ty),
                        mask=tail_mask,
                    )
                    tl.store(
                        expand_2x_out_ptr + flat_i64 * 2 + 1,
                        neg_one.to(expand_2x_out_ptr.dtype.element_ty),
                        mask=tail_mask,
                    )
            tile += step

    @triton.jit(do_not_specialize=["num_rows"])
    def _build_moe_lora_indices_inplace_kernel(
        token_lora_ptr,
        expert_ids_ptr,
        adapter_enabled_ptr,
        per_expert_out_ptr,
        shared_out_ptr,
        expand_2x_out_ptr,
        num_rows,
        NUM_EXPERTS: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
        WRITE_SHARED: tl.constexpr,
        WRITE_EXPAND_2X: tl.constexpr,
        EXPAND_2X_SHARED: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Build per-row combined, shared, and 2x interleaved expand indices in one launch."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        num_tiles = (num_rows_i64 + (BLOCK_SIZE - 1)) // BLOCK_SIZE
        lane_i64 = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        tile = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while tile < num_tiles:
            offsets = tile * BLOCK_SIZE + lane_i64
            mask = offsets < num_rows_i64

            lora_id = tl.load(token_lora_ptr + offsets, mask=mask, other=-1).to(tl.int64)
            expert_id = tl.load(expert_ids_ptr + offsets, mask=mask, other=-1).to(tl.int64)

            valid_expert = (expert_id >= 0) & (expert_id < NUM_EXPERTS)
            if NUM_SLOTS == 1:
                enabled = tl.load(adapter_enabled_ptr) != 0
                active = (lora_id == 0) & valid_expert & enabled
                combined = tl.where(active, expert_id, -1)
            else:
                valid_slot = (lora_id >= 0) & (lora_id < NUM_SLOTS)
                safe_slot = tl.where(valid_slot, lora_id, 0)
                enabled = tl.load(adapter_enabled_ptr + safe_slot, mask=mask & valid_slot, other=0) != 0
                active = valid_slot & valid_expert & enabled
                combined = tl.where(active, lora_id * NUM_EXPERTS + expert_id, -1)
            tl.store(per_expert_out_ptr + offsets, combined.to(per_expert_out_ptr.dtype.element_ty), mask=mask)

            if WRITE_SHARED:
                shared = tl.where(active, lora_id, -1)
                tl.store(shared_out_ptr + offsets, shared.to(shared_out_ptr.dtype.element_ty), mask=mask)

            if WRITE_EXPAND_2X:
                base_idx = lora_id if EXPAND_2X_SHARED else combined
                even_idx = tl.where(active, base_idx * 2, -1)
                odd_idx = tl.where(active, base_idx * 2 + 1, -1)
                tl.store(expand_2x_out_ptr + offsets * 2, even_idx.to(expand_2x_out_ptr.dtype.element_ty), mask=mask)
                tl.store(
                    expand_2x_out_ptr + offsets * 2 + 1,
                    odd_idx.to(expand_2x_out_ptr.dtype.element_ty),
                    mask=mask,
                )
            tile += step

    @triton.jit(do_not_specialize=["num_rows", "num_src"])
    def _scatter_permute_lora_indices_kernel(
        src_ptr,
        rev_perm_ptr,
        out_ptr,
        num_rows,
        num_src,
        TOP_K: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        num_src_i64 = tl.cast(num_src, tl.int64)
        num_tiles = (num_rows_i64 + (BLOCK_SIZE - 1)) // BLOCK_SIZE
        lane_i64 = tl.arange(0, BLOCK_SIZE).to(tl.int64)
        tile = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while tile < num_tiles:
            flat_i64 = tile * BLOCK_SIZE + lane_i64
            mask = flat_i64 < num_rows_i64

            dst = tl.load(rev_perm_ptr + flat_i64, mask=mask, other=-1).to(tl.int64)
            valid = mask & (dst >= 0) & (dst < num_rows_i64)
            src_idx = flat_i64 // TOP_K
            in_src = (src_idx >= 0) & (src_idx < num_src_i64)
            safe_src = tl.where(in_src, src_idx, 0)
            val = tl.load(src_ptr + safe_src, mask=valid & in_src, other=-1)
            tl.store(out_ptr + dst, val.to(out_ptr.dtype.element_ty), mask=valid)
            tile += step

    @triton.jit(do_not_specialize=["num_rows", "hidden_size"])
    def _moe_lora_active_dynamic_quant_1pass_kernel(
        x_ptr,
        group_list_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        hidden_size,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Persistent 48-AIV-core 1-pass UB per-row dynamic INT8 quant (zero dead blocks & zero reload)."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        hidden_i64 = tl.cast(hidden_size, tl.int64)
        col_i64 = tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = col_i64 < hidden_i64
        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            vals = tl.load(x_ptr + row_i64 * hidden_i64 + col_i64, mask=col_mask, other=0.0).to(tl.float32)
            row_max = tl.max(tl.abs(vals), axis=0)
            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_i64, scale)

            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(vals, divisor))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_i64 * hidden_i64 + col_i64, q, mask=col_mask)
            row_i64 += step

    @triton.jit(do_not_specialize=["num_rows", "hidden_size"])
    def _moe_lora_active_dynamic_quant_kernel(
        x_ptr,
        group_list_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        hidden_size,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-tile fallback per-row dynamic INT8 quant for hidden_size > 8192."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))
        num_tiles = (active_rows_i64 + (BLOCK_ROWS - 1)) // BLOCK_ROWS
        hidden_i64 = tl.cast(hidden_size, tl.int64)
        row_lane_i64 = tl.arange(0, BLOCK_ROWS).to(tl.int64)
        col_lane_i64 = tl.arange(0, BLOCK_D).to(tl.int64)

        tile = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while tile < num_tiles:
            row_offs = tile * BLOCK_ROWS + row_lane_i64
            row_mask = row_offs < active_rows_i64
            scale_mask = row_offs < num_rows_i64
            row_base = row_offs[:, None] * hidden_i64
            row_max = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)

            col_start = tl.cast(0, tl.int64)
            while col_start < hidden_i64:
                col_offs = col_start + col_lane_i64
                elem_mask = row_mask[:, None] & (col_offs[None, :] < hidden_i64)
                vals = tl.load(x_ptr + row_base + col_offs[None, :], mask=elem_mask, other=0.0).to(tl.float32)
                row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=1))
                col_start += BLOCK_D

            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_offs, tl.where(row_mask, scale, 0.0), mask=scale_mask)

            col_start = tl.cast(0, tl.int64)
            while col_start < hidden_i64:
                col_offs = col_start + col_lane_i64
                elem_mask = row_mask[:, None] & (col_offs[None, :] < hidden_i64)
                vals = tl.load(x_ptr + row_base + col_offs[None, :], mask=elem_mask, other=0.0).to(tl.float32)
                q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(vals, divisor[:, None]))
                q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
                tl.store(q_out_ptr + row_base + col_offs[None, :], q, mask=elem_mask)
                col_start += BLOCK_D
            tile += step

    @triton.jit(do_not_specialize=["num_rows", "inter_size", "swiglu_limit"])
    def _moe_lora_active_swiglu_dynamic_quant_1pass_kernel(
        gate_up_ptr,
        group_list_ptr,
        act_out_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        inter_size,
        swiglu_limit,
        HAS_LIMIT: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Persistent 48-AIV-core 1-pass UB SwiGLU + dynamic INT8 quant (zero act_out HBM reload)."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        inter_i64 = tl.cast(inter_size, tl.int64)
        full_width = inter_i64 * 2
        col_i64 = tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = col_i64 < inter_i64
        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            gate = tl.load(gate_up_ptr + row_i64 * full_width + col_i64, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_i64 * full_width + inter_i64 + col_i64, mask=col_mask, other=0.0).to(
                tl.float32
            )
            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
            act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
            tl.store(act_out_ptr + row_i64 * inter_i64 + col_i64, act_cast, mask=col_mask)

            act_vals = tl.where(col_mask, act_cast.to(tl.float32), 0.0)
            row_max = tl.max(tl.abs(act_vals), axis=0)
            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_i64, scale)

            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_i64 * inter_i64 + col_i64, q, mask=col_mask)
            row_i64 += step

    @triton.jit(do_not_specialize=["num_rows", "inter_size", "swiglu_limit"])
    def _moe_lora_active_swiglu_dynamic_quant_kernel(
        gate_up_ptr,
        group_list_ptr,
        act_out_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        inter_size,
        swiglu_limit,
        HAS_LIMIT: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_ROWS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Multi-tile fallback SwiGLU + dynamic INT8 quant for inter_size > 4096."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))
        num_tiles = (active_rows_i64 + (BLOCK_ROWS - 1)) // BLOCK_ROWS
        inter_i64 = tl.cast(inter_size, tl.int64)
        full_width = inter_i64 * 2
        row_lane_i64 = tl.arange(0, BLOCK_ROWS).to(tl.int64)
        col_lane_i64 = tl.arange(0, BLOCK_D).to(tl.int64)

        tile = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while tile < num_tiles:
            row_offs = tile * BLOCK_ROWS + row_lane_i64
            row_mask = row_offs < active_rows_i64
            scale_mask = row_offs < num_rows_i64
            gu_row_base = row_offs[:, None] * full_width
            act_row_base = row_offs[:, None] * inter_i64
            row_max = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)

            col_start = tl.cast(0, tl.int64)
            while col_start < inter_i64:
                col_offs = col_start + col_lane_i64
                elem_mask = row_mask[:, None] & (col_offs[None, :] < inter_i64)
                gate = tl.load(gate_up_ptr + gu_row_base + col_offs[None, :], mask=elem_mask, other=0.0).to(tl.float32)
                up = tl.load(gate_up_ptr + gu_row_base + inter_i64 + col_offs[None, :], mask=elem_mask, other=0.0).to(
                    tl.float32
                )
                if HAS_LIMIT:
                    gate = tl.minimum(gate, swiglu_limit)
                    up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
                act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
                tl.store(act_out_ptr + act_row_base + col_offs[None, :], act_cast, mask=elem_mask)
                row_max = tl.maximum(row_max, tl.max(tl.abs(act_cast.to(tl.float32)), axis=1))
                col_start += BLOCK_D

            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_offs, tl.where(row_mask, scale, 0.0), mask=scale_mask)

            col_start = tl.cast(0, tl.int64)
            while col_start < inter_i64:
                col_offs = col_start + col_lane_i64
                elem_mask = row_mask[:, None] & (col_offs[None, :] < inter_i64)
                act_vals = tl.load(act_out_ptr + act_row_base + col_offs[None, :], mask=elem_mask, other=0.0).to(
                    tl.float32
                )
                q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor[:, None]))
                q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
                tl.store(q_out_ptr + act_row_base + col_offs[None, :], q, mask=elem_mask)
                col_start += BLOCK_D
            tile += step

    @triton.jit(
        do_not_specialize=[
            "num_rows",
            "hidden_size",
            "inter_size",
            "num_a_slots",
            "num_b_slots",
            "a_slot_stride",
            "b_slot_stride",
            "swiglu_limit",
        ]
    )
    def _moe_lora_w13_shrink_expand_swiglu_dynamic_quant_kernel(
        x_ptr,
        gate_up_ptr,
        a0_ptr,
        a1_ptr,
        b0_ptr,
        b1_ptr,
        shrink_idx_ptr,
        expand_idx_ptr,
        group_list_ptr,
        act_out_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        hidden_size,
        inter_size,
        num_a_slots,
        num_b_slots,
        a_slot_stride,
        b_slot_stride,
        swiglu_limit,
        RANK: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """1-launch persistent 48-AIV-core w13 Shrink + Expand + SwiGLU + Dynamic Quant (0 gate_up writeback)."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        hidden_i64 = tl.cast(hidden_size, tl.int64)
        inter_i64 = tl.cast(inter_size, tl.int64)
        full_width = inter_i64 * 2
        num_a_slots_i64 = tl.cast(num_a_slots, tl.int64)
        num_b_slots_i64 = tl.cast(num_b_slots, tl.int64)
        a_stride_i64 = tl.cast(a_slot_stride, tl.int64)
        b_stride_i64 = tl.cast(b_slot_stride, tl.int64)
        col_i64 = tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = col_i64 < inter_i64
        r_offs = tl.arange(0, RANK).to(tl.int64)
        h_lane_i64 = tl.arange(0, BLOCK_H).to(tl.int64)

        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            slot_a = tl.load(shrink_idx_ptr + row_i64).to(tl.int64)
            slot_b = tl.load(expand_idx_ptr + row_i64).to(tl.int64)
            has_lora = (slot_a >= 0) & (slot_a < num_a_slots_i64) & (slot_b >= 0) & (slot_b < num_b_slots_i64)
            s0 = tl.zeros((RANK,), dtype=tl.float32)
            s1 = tl.zeros((RANK,), dtype=tl.float32)
            if has_lora:
                acc0 = tl.zeros((RANK, BLOCK_H), dtype=tl.float32)
                acc1 = tl.zeros((RANK, BLOCK_H), dtype=tl.float32)
                a_base = slot_a * a_stride_i64
                h_start = tl.cast(0, tl.int64)
                while h_start < hidden_i64:
                    h_offs = h_start + h_lane_i64
                    h_mask = h_offs < hidden_i64
                    xv = tl.load(x_ptr + row_i64 * hidden_i64 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    wa0 = tl.load(
                        a0_ptr + a_base + r_offs[:, None] * hidden_i64 + h_offs[None, :],
                        mask=h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    wa1 = tl.load(
                        a1_ptr + a_base + r_offs[:, None] * hidden_i64 + h_offs[None, :],
                        mask=h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc0 += wa0 * xv[None, :]
                    acc1 += wa1 * xv[None, :]
                    h_start += BLOCK_H
                s0 = tl.sum(acc0, axis=1)
                s1 = tl.sum(acc1, axis=1)

            # Load gate & up after shrink finishes so peak live UB stays well within 192 KiB.
            gate = tl.load(gate_up_ptr + row_i64 * full_width + col_i64, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_i64 * full_width + inter_i64 + col_i64, mask=col_mask, other=0.0).to(
                tl.float32
            )
            if has_lora:
                b_base = slot_b * b_stride_i64 + col_i64[:, None] * RANK + r_offs[None, :]
                wb0 = tl.load(b0_ptr + b_base, mask=col_mask[:, None], other=0.0).to(tl.float32)
                gate = (gate + tl.sum(wb0 * s0[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
                wb1 = tl.load(b1_ptr + b_base, mask=col_mask[:, None], other=0.0).to(tl.float32)
                up = (up + tl.sum(wb1 * s1[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)

            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
            act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
            tl.store(act_out_ptr + row_i64 * inter_i64 + col_i64, act_cast, mask=col_mask)

            act_vals = tl.where(col_mask, act_cast.to(tl.float32), 0.0)
            row_max = tl.max(tl.abs(act_vals), axis=0)
            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_i64, scale)

            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_i64 * inter_i64 + col_i64, q, mask=col_mask)
            row_i64 += step

    @triton.jit(
        do_not_specialize=["num_rows", "shrink_rows", "inter_size", "num_b_slots", "b_slot_stride", "swiglu_limit"]
    )
    def _moe_lora_w13_expand_swiglu_dynamic_quant_kernel(
        gate_up_ptr,
        shrink_ptr,
        b0_ptr,
        b1_ptr,
        expand_idx_ptr,
        group_list_ptr,
        act_out_ptr,
        q_out_ptr,
        scale_out_ptr,
        num_rows,
        shrink_rows,
        inter_size,
        num_b_slots,
        b_slot_stride,
        swiglu_limit,
        RANK: tl.constexpr,
        HAS_LIMIT: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """Fuse Cube-GMM w13 LoRA Expand + SwiGLU + Dynamic INT8 Quant in 1 UB pass without gate_up writeback."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        shrink_rows_i64 = tl.cast(shrink_rows, tl.int64)
        num_b_slots_i64 = tl.cast(num_b_slots, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        inter_i64 = tl.cast(inter_size, tl.int64)
        full_width = inter_i64 * 2
        b_stride_i64 = tl.cast(b_slot_stride, tl.int64)
        col_i64 = tl.arange(0, BLOCK_D).to(tl.int64)
        col_mask = col_i64 < inter_i64
        r_offs = tl.arange(0, RANK).to(tl.int64)

        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            gate = tl.load(gate_up_ptr + row_i64 * full_width + col_i64, mask=col_mask, other=0.0).to(tl.float32)
            up = tl.load(gate_up_ptr + row_i64 * full_width + inter_i64 + col_i64, mask=col_mask, other=0.0).to(
                tl.float32
            )
            slot = tl.load(expand_idx_ptr + row_i64).to(tl.int64)
            if (slot >= 0) & (slot < num_b_slots_i64) & (row_i64 < shrink_rows_i64):
                s0 = tl.load(shrink_ptr + row_i64 * (2 * RANK) + r_offs).to(tl.float32)
                s1 = tl.load(shrink_ptr + row_i64 * (2 * RANK) + RANK + r_offs).to(tl.float32)
                b_base = slot * b_stride_i64 + col_i64[:, None] * RANK + r_offs[None, :]
                wb0 = tl.load(b0_ptr + b_base, mask=col_mask[:, None], other=0.0).to(tl.float32)
                gate = (gate + tl.sum(wb0 * s0[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)
                wb1 = tl.load(b1_ptr + b_base, mask=col_mask[:, None], other=0.0).to(tl.float32)
                up = (up + tl.sum(wb1 * s1[None, :], axis=1)).to(gate_up_ptr.dtype.element_ty).to(tl.float32)

            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
            act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
            tl.store(act_out_ptr + row_i64 * inter_i64 + col_i64, act_cast, mask=col_mask)

            act_vals = tl.where(col_mask, act_cast.to(tl.float32), 0.0)
            row_max = tl.max(tl.abs(act_vals), axis=0)
            scale = tl.div_rn(row_max, 127.0)
            divisor = tl.where(scale > 0.0, scale, 1.0)
            tl.store(scale_out_ptr + row_i64, scale)

            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_i64 * inter_i64 + col_i64, q, mask=col_mask)
            row_i64 += step

    @triton.jit(do_not_specialize=["num_rows", "shrink_rows", "out_dim", "num_b_slots", "b_slot_stride"])
    def _moe_lora_w2_expand_add_kernel(
        shrink_ptr,
        b_ptr,
        expand_idx_ptr,
        group_list_ptr,
        y_ptr,
        num_rows,
        shrink_rows,
        out_dim,
        num_b_slots,
        b_slot_stride,
        RANK: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """2D-parallel persistent 48-AIV-core active-row w2 LoRA expand+add."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        shrink_rows_i64 = tl.cast(shrink_rows, tl.int64)
        num_b_slots_i64 = tl.cast(num_b_slots, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(
            tl.cast(0, tl.int64), tl.minimum(tl.minimum(active_rows_i64, shrink_rows_i64), num_rows_i64)
        )

        out_dim_i64 = tl.cast(out_dim, tl.int64)
        n_tiles_i64 = (out_dim_i64 + (BLOCK_N - 1)) // BLOCK_N
        total_jobs = active_rows_i64 * n_tiles_i64
        b_stride_i64 = tl.cast(b_slot_stride, tl.int64)
        r_offs = tl.arange(0, RANK).to(tl.int64)
        col_lane_i64 = tl.arange(0, BLOCK_N).to(tl.int64)
        job = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)

        while job < total_jobs:
            row_i64 = job // n_tiles_i64
            tile_n = job % n_tiles_i64
            slot = tl.load(expand_idx_ptr + row_i64).to(tl.int64)
            if (slot >= 0) & (slot < num_b_slots_i64):
                col_i64 = tile_n * BLOCK_N + col_lane_i64
                col_mask = col_i64 < out_dim_i64
                s = tl.load(shrink_ptr + row_i64 * RANK + r_offs).to(tl.float32)
                b_base = slot * b_stride_i64 + col_i64[:, None] * RANK + r_offs[None, :]
                wb = tl.load(b_ptr + b_base, mask=col_mask[:, None], other=0.0).to(tl.float32)
                delta = tl.sum(wb * s[None, :], axis=1)
                y_ptrs = y_ptr + row_i64 * out_dim_i64 + col_i64
                prev = tl.load(y_ptrs, mask=col_mask, other=0.0).to(tl.float32)
                tl.store(y_ptrs, (prev + delta).to(y_ptr.dtype.element_ty), mask=col_mask)
            job += step

    @triton.jit(
        do_not_specialize=[
            "num_rows",
            "in_dim",
            "out_dim",
            "num_a_slots",
            "num_b_slots",
            "a_slot_stride",
            "b_slot_stride",
        ]
    )
    def _moe_lora_w2_shrink_expand_add_kernel(
        x_ptr,
        a_ptr,
        b_ptr,
        shrink_idx_ptr,
        expand_idx_ptr,
        group_list_ptr,
        y_ptr,
        num_rows,
        in_dim,
        out_dim,
        num_a_slots,
        num_b_slots,
        a_slot_stride,
        b_slot_stride,
        RANK: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """1-launch persistent 48-AIV-core active-row w2 LoRA shrink + expand + add (0 FP32 GM round-trip)."""
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_rows_i64 = tl.cast(num_rows, tl.int64)
        if GROUP_LIST_IS_CUMSUM:
            active_rows_i64 = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int64)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int64)
            active_rows_i64 = tl.sum(counts, axis=0)
        active_rows_i64 = tl.maximum(tl.cast(0, tl.int64), tl.minimum(active_rows_i64, num_rows_i64))

        in_dim_i64 = tl.cast(in_dim, tl.int64)
        out_dim_i64 = tl.cast(out_dim, tl.int64)
        num_a_slots_i64 = tl.cast(num_a_slots, tl.int64)
        num_b_slots_i64 = tl.cast(num_b_slots, tl.int64)
        a_stride_i64 = tl.cast(a_slot_stride, tl.int64)
        b_stride_i64 = tl.cast(b_slot_stride, tl.int64)
        r_offs = tl.arange(0, RANK).to(tl.int64)
        h_lane_i64 = tl.arange(0, BLOCK_H).to(tl.int64)
        n_lane_i64 = tl.arange(0, BLOCK_N).to(tl.int64)

        row_i64 = tl.cast(pid, tl.int64)
        step = tl.cast(num_progs, tl.int64)
        while row_i64 < active_rows_i64:
            slot_a = tl.load(shrink_idx_ptr + row_i64).to(tl.int64)
            slot_b = tl.load(expand_idx_ptr + row_i64).to(tl.int64)
            if (slot_a >= 0) & (slot_a < num_a_slots_i64) & (slot_b >= 0) & (slot_b < num_b_slots_i64):
                acc = tl.zeros((RANK, BLOCK_H), dtype=tl.float32)
                a_base = slot_a * a_stride_i64
                h_start = tl.cast(0, tl.int64)
                while h_start < in_dim_i64:
                    h_offs = h_start + h_lane_i64
                    h_mask = h_offs < in_dim_i64
                    xv = tl.load(x_ptr + row_i64 * in_dim_i64 + h_offs, mask=h_mask, other=0.0).to(tl.float32)
                    wa = tl.load(
                        a_ptr + a_base + r_offs[:, None] * in_dim_i64 + h_offs[None, :],
                        mask=h_mask[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    acc += wa * xv[None, :]
                    h_start += BLOCK_H
                s = tl.sum(acc, axis=1)

                b_base = slot_b * b_stride_i64
                n_start = tl.cast(0, tl.int64)
                while n_start < out_dim_i64:
                    col_i64 = n_start + n_lane_i64
                    col_mask = col_i64 < out_dim_i64
                    wb = tl.load(
                        b_ptr + b_base + col_i64[:, None] * RANK + r_offs[None, :],
                        mask=col_mask[:, None],
                        other=0.0,
                    ).to(tl.float32)
                    delta = tl.sum(wb * s[None, :], axis=1)
                    y_ptrs = y_ptr + row_i64 * out_dim_i64 + col_i64
                    prev = tl.load(y_ptrs, mask=col_mask, other=0.0).to(tl.float32)
                    tl.store(y_ptrs, (prev + delta).to(y_ptr.dtype.element_ty), mask=col_mask)
                    n_start += BLOCK_N
            row_i64 += step


def build_allgather_moe_lora_indices(
    expanded_row_idx: torch.Tensor,
    topk_ids: torch.Tensor,
    token_lora_indices: torch.Tensor,
    adapter_enabled: torch.Tensor,
    expert_out: torch.Tensor,
    lora_out: torch.Tensor,
    per_expert_out: torch.Tensor,
    shared_out: torch.Tensor,
    expand_2x_out: torch.Tensor,
    top_k: int,
    ep_offset: int,
    num_experts: int,
    write_shared: bool,
    write_expand_2x: bool,
    expand_2x_shared: bool,
    write_expert_lora: bool = True,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
) -> None:
    """Fuse AllGather routing scatter and MoE LoRA index construction into preallocated buffers."""
    expanded = expanded_row_idx.reshape(-1)
    if not expanded.is_contiguous():
        expanded = expanded.contiguous()
    topk_flat = topk_ids.reshape(-1)
    if not topk_flat.is_contiguous():
        topk_flat = topk_flat.contiguous()
    token_lora = token_lora_indices.reshape(-1)
    if not token_lora.is_contiguous():
        token_lora = token_lora.contiguous()
    enabled_flat = adapter_enabled.reshape(-1)
    if not enabled_flat.is_contiguous():
        enabled_flat = enabled_flat.contiguous()
    _check_int_index_tensor(expanded, "expanded_row_idx")
    _check_int_index_tensor(topk_flat, "topk_ids")
    _check_int_index_tensor(token_lora, "token_lora_indices")
    _check_adapter_enabled(enabled_flat)
    if not (expanded.device == topk_flat.device == token_lora.device == enabled_flat.device):
        raise ValueError("build_allgather_moe_lora_indices inputs must reside on the same device.")
    num_rows = expanded.numel()
    if topk_flat.numel() != num_rows:
        raise ValueError(
            f"expanded_row_idx ({num_rows}) and topk_ids ({topk_flat.numel()}) must have identical lengths."
        )
    if top_k <= 0 or num_experts <= 0 or enabled_flat.numel() <= 0:
        raise ValueError(
            f"Expected positive top_k/num_experts/adapter_enabled, got {top_k}/{num_experts}/{enabled_flat.numel()}."
        )
    if num_rows == 0:
        return
    _check_a3_triton("build_allgather_moe_lora_indices")
    _check_int64_out(per_expert_out, num_rows, expanded.device, "per_expert_out")
    if write_expert_lora:
        _check_int64_out(expert_out, num_rows, expanded.device, "expert_out")
        _check_int64_out(lora_out, num_rows, expanded.device, "lora_out")
    if write_shared:
        _check_int64_out(shared_out, num_rows, expanded.device, "shared_out")
    if write_expand_2x:
        _check_int64_out(expand_2x_out, 2 * num_rows, expanded.device, "expand_2x_out")
    use_tail_clear = group_list is not None
    if use_tail_clear:
        assert group_list is not None
        gl_flat = group_list.reshape(-1)
        if not gl_flat.is_contiguous():
            gl_flat = gl_flat.contiguous()
        _check_group_list(gl_flat, expanded.device, group_list_type)
        num_local_experts = gl_flat.numel()
        gl_pad = max(1, triton.next_power_of_2(num_local_experts))
        gl_is_cumsum = group_list_type == 0
    else:
        gl_flat = enabled_flat
        num_local_experts = 1
        gl_pad = 1
        gl_is_cumsum = False
    grid = (min(triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE), _MAX_GRID),)
    _build_allgather_moe_lora_indices_kernel[grid](
        expanded,
        topk_flat,
        token_lora,
        enabled_flat,
        gl_flat,
        expert_out,
        lora_out,
        per_expert_out,
        shared_out,
        expand_2x_out,
        num_rows,
        token_lora.numel(),
        ep_offset,
        TOP_K=top_k,
        NUM_EXPERTS=num_experts,
        NUM_SLOTS=enabled_flat.numel(),
        WRITE_SHARED=write_shared,
        WRITE_EXPAND_2X=write_expand_2x,
        EXPAND_2X_SHARED=expand_2x_shared,
        WRITE_EXPERT_LORA=write_expert_lora,
        USE_TAIL_CLEAR=use_tail_clear,
        NUM_LOCAL_EXPERTS=num_local_experts,
        GROUP_LIST_PAD=gl_pad,
        GROUP_LIST_IS_CUMSUM=gl_is_cumsum,
        BLOCK_SIZE=MOE_LORA_META_BLOCK_SIZE,
    )


def _build_allgather_moe_lora_indices_fake(
    expanded_row_idx: torch.Tensor,
    topk_ids: torch.Tensor,
    token_lora_indices: torch.Tensor,
    adapter_enabled: torch.Tensor,
    expert_out: torch.Tensor,
    lora_out: torch.Tensor,
    per_expert_out: torch.Tensor,
    shared_out: torch.Tensor,
    expand_2x_out: torch.Tensor,
    top_k: int,
    ep_offset: int,
    num_experts: int,
    write_shared: bool,
    write_expand_2x: bool,
    expand_2x_shared: bool,
    write_expert_lora: bool = True,
    group_list: torch.Tensor | None = None,
    group_list_type: int = 1,
) -> None:
    return None


def build_moe_lora_indices_inplace(
    token_lora_mapping: torch.Tensor,
    expert_ids: torch.Tensor,
    adapter_enabled: torch.Tensor,
    per_expert_out: torch.Tensor,
    shared_out: torch.Tensor,
    expand_2x_out: torch.Tensor,
    num_experts: int,
    write_shared: bool,
    write_expand_2x: bool,
    expand_2x_shared: bool,
) -> None:
    """Compute per-row combined, shared, and 2x interleaved expand indices in one launch."""
    token_lora = token_lora_mapping.reshape(-1).contiguous()
    expert_flat = expert_ids.reshape(-1).contiguous()
    enabled_flat = adapter_enabled.reshape(-1).contiguous()
    _check_int_index_tensor(token_lora, "token_lora_mapping")
    _check_int_index_tensor(expert_flat, "expert_ids")
    _check_adapter_enabled(enabled_flat)
    if not (token_lora.device == expert_flat.device == enabled_flat.device):
        raise ValueError("build_moe_lora_indices_inplace inputs must reside on the same device.")
    num_rows = token_lora.numel()
    if expert_flat.numel() != num_rows:
        raise ValueError(
            f"token_lora_mapping ({num_rows}) and expert_ids ({expert_flat.numel()}) must have identical lengths."
        )
    if num_experts <= 0 or enabled_flat.numel() <= 0:
        raise ValueError(f"Expected positive num_experts/adapter_enabled, got {num_experts}/{enabled_flat.numel()}.")
    if num_rows == 0:
        return
    _check_a3_triton("build_moe_lora_indices_inplace")
    _check_int64_out(per_expert_out, num_rows, token_lora.device, "per_expert_out")
    if write_shared:
        _check_int64_out(shared_out, num_rows, token_lora.device, "shared_out")
    if write_expand_2x:
        _check_int64_out(expand_2x_out, 2 * num_rows, token_lora.device, "expand_2x_out")
    grid = (min(triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE), _MAX_GRID),)
    _build_moe_lora_indices_inplace_kernel[grid](
        token_lora,
        expert_flat,
        enabled_flat,
        per_expert_out,
        shared_out,
        expand_2x_out,
        num_rows,
        NUM_EXPERTS=num_experts,
        NUM_SLOTS=enabled_flat.numel(),
        WRITE_SHARED=write_shared,
        WRITE_EXPAND_2X=write_expand_2x,
        EXPAND_2X_SHARED=expand_2x_shared,
        BLOCK_SIZE=MOE_LORA_META_BLOCK_SIZE,
    )


def _build_moe_lora_indices_inplace_fake(
    token_lora_mapping: torch.Tensor,
    expert_ids: torch.Tensor,
    adapter_enabled: torch.Tensor,
    per_expert_out: torch.Tensor,
    shared_out: torch.Tensor,
    expand_2x_out: torch.Tensor,
    num_experts: int,
    write_shared: bool,
    write_expand_2x: bool,
    expand_2x_shared: bool,
) -> None:
    return None


def scatter_permute_lora_indices(
    src_indices: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
    top_k: int = 1,
) -> torch.Tensor:
    """Permute (and optionally repeat by ``top_k``) LoRA indices in one O(N) scatter launch."""
    src = src_indices.reshape(-1).contiguous()
    rev_perm = reversed_permutation_mapping.reshape(-1).contiguous()
    _check_int_index_tensor(src, "src_indices")
    _check_int_index_tensor(rev_perm, "reversed_permutation_mapping")
    if rev_perm.device != src.device:
        raise ValueError(f"reversed_permutation_mapping device ({rev_perm.device}) must match {src.device}.")
    num_rows = rev_perm.numel()
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    if num_rows == 0:
        return torch.empty((0,), dtype=src.dtype, device=src.device)
    if src.numel() == 0:
        return torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
    _check_a3_triton("scatter_permute_lora_indices")
    out = torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
    grid = (min(triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE), _MAX_GRID),)
    _scatter_permute_lora_indices_kernel[grid](
        src,
        rev_perm,
        out,
        num_rows,
        src.numel(),
        TOP_K=top_k,
        BLOCK_SIZE=MOE_LORA_META_BLOCK_SIZE,
    )
    return out


def _scatter_permute_lora_indices_fake(
    src_indices: torch.Tensor,
    reversed_permutation_mapping: torch.Tensor,
    top_k: int = 1,
) -> torch.Tensor:
    return torch.empty((reversed_permutation_mapping.numel(),), dtype=src_indices.dtype, device=src_indices.device)


_ACTIVE_QUANT_BLOCK_ROWS = 8
_ACTIVE_QUANT_BLOCK_D = 512


def moe_lora_active_dynamic_quant(
    hidden_states: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize only active AllGather EP rows (< sum(group_list)) to INT8 + FP32 scale."""
    if hidden_states.ndim != 2:
        raise ValueError(f"hidden_states must be 2D, got {hidden_states.ndim}D.")
    if hidden_states.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"hidden_states must be bf16/fp16, got {hidden_states.dtype}.")
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, hidden_size = x.shape
    q_out = torch.empty((num_rows, hidden_size), dtype=torch.int8, device=x.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
    if num_rows == 0 or hidden_size == 0:
        return q_out, scale_out
    _check_a3_triton("moe_lora_active_dynamic_quant")
    _check_group_list(gl, x.device, group_list_type)
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    if hidden_size <= _ACTIVE_QUANT_1PASS_MAX_D:
        key = _ACTIVE_DYNAMIC_QUANT_1PASS_KERNEL.dispatch(
            dtype=x.dtype,
            num_local_experts=num_local_experts,
            group_list_is_cumsum=group_list_type == 0,
            hidden_size=hidden_size,
        )
        _ACTIVE_DYNAMIC_QUANT_1PASS_KERNEL(
            key=key,
            x=x,
            gl=gl,
            q_out=q_out,
            scale_out=scale_out,
            num_rows=num_rows,
            hidden_size=hidden_size,
        )
        return q_out, scale_out
    grid = (min(triton.cdiv(num_rows, _ACTIVE_QUANT_BLOCK_ROWS), _MAX_GRID),)
    _moe_lora_active_dynamic_quant_kernel[grid](
        x,
        gl,
        q_out,
        scale_out,
        num_rows,
        hidden_size,
        NUM_LOCAL_EXPERTS=num_local_experts,
        GROUP_LIST_PAD=gl_pad,
        GROUP_LIST_IS_CUMSUM=group_list_type == 0,
        BLOCK_ROWS=_ACTIVE_QUANT_BLOCK_ROWS,
        BLOCK_D=_ACTIVE_QUANT_BLOCK_D,
    )
    return q_out, scale_out


def _moe_lora_active_dynamic_quant_fake(
    hidden_states: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.empty(hidden_states.shape, dtype=torch.int8, device=hidden_states.device),
        torch.empty((hidden_states.shape[0],), dtype=torch.float32, device=hidden_states.device),
    )


def moe_lora_active_swiglu_dynamic_quant(
    gate_up: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse active-row SwiGLU and dynamic INT8 quant, returning (activated, quantized, scale)."""
    if gate_up.ndim != 2:
        raise ValueError(f"gate_up must be 2D, got {gate_up.ndim}D.")
    if gate_up.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"gate_up must be bf16/fp16, got {gate_up.dtype}.")
    x = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, full_width = x.shape
    if (full_width & 1) != 0:
        raise ValueError(f"gate_up must have even width, got {full_width}.")
    inter_size = full_width // 2
    act_out = torch.empty((num_rows, inter_size), dtype=x.dtype, device=x.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=x.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
    if num_rows == 0 or inter_size == 0:
        return act_out, q_out, scale_out
    _check_a3_triton("moe_lora_active_swiglu_dynamic_quant")
    _check_group_list(gl, x.device, group_list_type)
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    if inter_size <= _ACTIVE_SWIGLU_QUANT_1PASS_MAX_D:
        key = _ACTIVE_SWIGLU_QUANT_1PASS_KERNEL.dispatch(
            dtype=x.dtype,
            has_limit=swiglu_limit > 0.0,
            num_local_experts=num_local_experts,
            group_list_is_cumsum=group_list_type == 0,
            inter_size=inter_size,
        )
        _ACTIVE_SWIGLU_QUANT_1PASS_KERNEL(
            key=key,
            x=x,
            gl=gl,
            act_out=act_out,
            q_out=q_out,
            scale_out=scale_out,
            num_rows=num_rows,
            inter_size=inter_size,
            swiglu_limit=float(swiglu_limit),
        )
        return act_out, q_out, scale_out
    grid = (min(triton.cdiv(num_rows, _ACTIVE_QUANT_BLOCK_ROWS), _MAX_GRID),)
    _moe_lora_active_swiglu_dynamic_quant_kernel[grid](
        x,
        gl,
        act_out,
        q_out,
        scale_out,
        num_rows,
        inter_size,
        float(swiglu_limit),
        HAS_LIMIT=swiglu_limit > 0.0,
        NUM_LOCAL_EXPERTS=num_local_experts,
        GROUP_LIST_PAD=gl_pad,
        GROUP_LIST_IS_CUMSUM=group_list_type == 0,
        BLOCK_ROWS=_ACTIVE_QUANT_BLOCK_ROWS,
        BLOCK_D=_ACTIVE_QUANT_BLOCK_D,
    )
    return act_out, q_out, scale_out


def _moe_lora_active_swiglu_dynamic_quant_fake(
    gate_up: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inter_size = gate_up.shape[-1] // 2
    return (
        torch.empty((gate_up.shape[0], inter_size), dtype=gate_up.dtype, device=gate_up.device),
        torch.empty((gate_up.shape[0], inter_size), dtype=torch.int8, device=gate_up.device),
        torch.empty((gate_up.shape[0],), dtype=torch.float32, device=gate_up.device),
    )


def moe_lora_w13_shrink_expand_swiglu_dynamic_quant(
    hidden_states: torch.Tensor,
    gate_up: torch.Tensor,
    lora_a0: torch.Tensor,
    lora_a1: torch.Tensor,
    lora_b0: torch.Tensor,
    lora_b1: torch.Tensor,
    shrink_indices: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse active-row w13 2-slice LoRA Shrink + Expand + SwiGLU + Dynamic INT8 Quant in 1 launch."""
    if hidden_states.ndim != 2 or gate_up.ndim != 2:
        raise ValueError(f"hidden_states and gate_up must be 2D, got {hidden_states.ndim}D and {gate_up.ndim}D.")
    if hidden_states.dtype not in _VALID_FLOAT_DTYPES or gate_up.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"hidden_states/gate_up must be bf16/fp16, got {hidden_states.dtype}/{gate_up.dtype}.")
    if hidden_states.device != gate_up.device:
        raise ValueError(f"hidden_states ({hidden_states.device}) and gate_up ({gate_up.device}) device mismatch.")
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gu = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    s_idx = shrink_indices.reshape(-1)
    if not s_idx.is_contiguous():
        s_idx = s_idx.contiguous()
    e_idx = expand_indices.reshape(-1)
    if not e_idx.is_contiguous():
        e_idx = e_idx.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, hidden_size = x.shape
    if gu.shape[0] != num_rows or (gu.shape[1] & 1) != 0:
        raise ValueError(f"Incompatible gate_up shape {tuple(gu.shape)} for {num_rows} rows.")
    inter_size = gu.shape[1] // 2
    act_out = torch.empty((num_rows, inter_size), dtype=gu.dtype, device=gu.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=gu.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=gu.device)
    if num_rows == 0 or inter_size == 0:
        return act_out, q_out, scale_out
    _check_a3_triton("moe_lora_w13_shrink_expand_swiglu_dynamic_quant")
    _check_index_vec(s_idx, num_rows, x.device, "shrink_indices")
    _check_index_vec(e_idx, num_rows, x.device, "expand_indices")
    _check_group_list(gl, x.device, group_list_type)
    if lora_a0.dim() not in (3, 4):
        raise ValueError(f"lora_a0 must be 3D or 4D, got {lora_a0.dim()}D.")
    rank = int(lora_a0.size(-2))
    block_d = max(64, triton.next_power_of_2(inter_size))
    if (
        rank not in _FUSED_W13_SUPPORTED_RANKS
        or inter_size > _FUSED_W13_MAX_INTER_SIZE
        or block_d * rank > _FUSED_W13_MAX_INTER_RANK_ELEMS
    ):
        raise ValueError(f"Unsupported fused w13 shape: inter_size={inter_size}, rank={rank}.")
    num_a_slots, a_slot_stride = _validate_paired_lora_weights(
        lora_a0, lora_a1, rank, hidden_size, x.device, x.dtype, "lora_a"
    )
    num_b_slots, b_slot_stride = _validate_paired_lora_weights(
        lora_b0, lora_b1, inter_size, rank, gu.device, gu.dtype, "lora_b"
    )
    num_local_experts = gl.numel()
    key = _W13_SHRINK_EXPAND_SWIGLU_KERNEL.dispatch(
        dtype=gu.dtype,
        rank=rank,
        has_limit=swiglu_limit > 0.0,
        num_local_experts=num_local_experts,
        group_list_is_cumsum=group_list_type == 0,
        inter_size=inter_size,
    )
    _W13_SHRINK_EXPAND_SWIGLU_KERNEL(
        key=key,
        x=x,
        gu=gu,
        lora_a0=lora_a0,
        lora_a1=lora_a1,
        lora_b0=lora_b0,
        lora_b1=lora_b1,
        s_idx=s_idx,
        e_idx=e_idx,
        gl=gl,
        act_out=act_out,
        q_out=q_out,
        scale_out=scale_out,
        num_rows=num_rows,
        hidden_size=hidden_size,
        inter_size=inter_size,
        num_a_slots=num_a_slots,
        num_b_slots=num_b_slots,
        a_slot_stride=a_slot_stride,
        b_slot_stride=b_slot_stride,
        swiglu_limit=float(swiglu_limit),
    )
    return act_out, q_out, scale_out


def _moe_lora_w13_shrink_expand_swiglu_dynamic_quant_fake(
    hidden_states: torch.Tensor,
    gate_up: torch.Tensor,
    lora_a0: torch.Tensor,
    lora_a1: torch.Tensor,
    lora_b0: torch.Tensor,
    lora_b1: torch.Tensor,
    shrink_indices: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inter_size = gate_up.shape[-1] // 2
    return (
        torch.empty((gate_up.shape[0], inter_size), dtype=gate_up.dtype, device=gate_up.device),
        torch.empty((gate_up.shape[0], inter_size), dtype=torch.int8, device=gate_up.device),
        torch.empty((gate_up.shape[0],), dtype=torch.float32, device=gate_up.device),
    )


def moe_lora_w13_expand_swiglu_dynamic_quant(
    gate_up: torch.Tensor,
    shrink_out: torch.Tensor,
    lora_b0: torch.Tensor,
    lora_b1: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse Cube-GMM w13 2-slice LoRA Expand + SwiGLU + Dynamic INT8 Quant in 1 UB pass."""
    if gate_up.ndim != 2 or shrink_out.ndim != 2:
        raise ValueError(f"gate_up and shrink_out must be 2D, got {gate_up.ndim}D and {shrink_out.ndim}D.")
    if gate_up.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"gate_up must be bf16/fp16, got {gate_up.dtype}.")
    if shrink_out.dtype != torch.float32:
        raise ValueError(f"shrink_out must be float32 to preserve shrink precision, got {shrink_out.dtype}.")
    if shrink_out.device != gate_up.device:
        raise ValueError(f"shrink_out ({shrink_out.device}) and gate_up ({gate_up.device}) device mismatch.")
    gu = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    sh = shrink_out if shrink_out.is_contiguous() else shrink_out.contiguous()
    e_idx = expand_indices.reshape(-1)
    if not e_idx.is_contiguous():
        e_idx = e_idx.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, full_width = gu.shape
    if (full_width & 1) != 0:
        raise ValueError(f"gate_up must have even width, got {full_width}.")
    inter_size = full_width // 2
    act_out = torch.empty((num_rows, inter_size), dtype=gu.dtype, device=gu.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=gu.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=gu.device)
    if num_rows == 0 or inter_size == 0:
        return act_out, q_out, scale_out
    _check_a3_triton("moe_lora_w13_expand_swiglu_dynamic_quant")
    _check_index_vec(e_idx, num_rows, gu.device, "expand_indices")
    _check_group_list(gl, gu.device, group_list_type)
    if lora_b0.dim() not in (3, 4):
        raise ValueError(f"lora_b0 must be 3D or 4D, got {lora_b0.dim()}D.")
    rank = int(lora_b0.size(-1))
    if sh.shape[1] != 2 * rank:
        raise ValueError(f"shrink_out width ({sh.shape[1]}) must equal 2 * rank ({2 * rank}).")
    block_d = max(64, triton.next_power_of_2(inter_size))
    if (
        rank not in _FUSED_W13_SUPPORTED_RANKS
        or inter_size > _FUSED_W13_MAX_INTER_SIZE
        or block_d * rank > _FUSED_W13_MAX_INTER_RANK_ELEMS
    ):
        raise ValueError(f"Unsupported fused w13 expand shape: inter_size={inter_size}, rank={rank}.")
    num_b_slots, b_slot_stride = _validate_paired_lora_weights(
        lora_b0, lora_b1, inter_size, rank, gu.device, gu.dtype, "lora_b"
    )
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    grid = (min(num_rows, _PERSISTENT_AIV_CORES),)
    _moe_lora_w13_expand_swiglu_dynamic_quant_kernel[grid](
        gu,
        sh,
        lora_b0,
        lora_b1,
        e_idx,
        gl,
        act_out,
        q_out,
        scale_out,
        num_rows,
        sh.shape[0],
        inter_size,
        num_b_slots,
        b_slot_stride,
        float(swiglu_limit),
        RANK=rank,
        HAS_LIMIT=swiglu_limit > 0.0,
        NUM_LOCAL_EXPERTS=num_local_experts,
        GROUP_LIST_PAD=gl_pad,
        GROUP_LIST_IS_CUMSUM=group_list_type == 0,
        BLOCK_D=block_d,
    )
    return act_out, q_out, scale_out


def _moe_lora_w13_expand_swiglu_dynamic_quant_fake(
    gate_up: torch.Tensor,
    shrink_out: torch.Tensor,
    lora_b0: torch.Tensor,
    lora_b1: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
    swiglu_limit: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    inter_size = gate_up.shape[-1] // 2
    return (
        torch.empty((gate_up.shape[0], inter_size), dtype=gate_up.dtype, device=gate_up.device),
        torch.empty((gate_up.shape[0], inter_size), dtype=torch.int8, device=gate_up.device),
        torch.empty((gate_up.shape[0],), dtype=torch.float32, device=gate_up.device),
    )


def moe_lora_w2_expand_add(
    down_out: torch.Tensor,
    shrink_out: torch.Tensor,
    lora_b: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> None:
    """Apply active-row 2D-parallel w2 LoRA expand+add in-place onto ``down_out``."""
    if down_out.ndim != 2 or shrink_out.ndim != 2:
        raise ValueError(f"down_out and shrink_out must be 2D, got {down_out.ndim}D and {shrink_out.ndim}D.")
    if not down_out.is_contiguous():
        raise ValueError("down_out must be contiguous for in-place moe_lora_w2_expand_add.")
    if down_out.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"down_out must be bf16/fp16, got {down_out.dtype}.")
    if shrink_out.dtype != torch.float32:
        raise ValueError(f"shrink_out must be float32 to preserve shrink precision, got {shrink_out.dtype}.")
    if shrink_out.device != down_out.device:
        raise ValueError(f"shrink_out ({shrink_out.device}) and down_out ({down_out.device}) device mismatch.")
    sh = shrink_out if shrink_out.is_contiguous() else shrink_out.contiguous()
    e_idx = expand_indices.reshape(-1)
    if not e_idx.is_contiguous():
        e_idx = e_idx.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, out_dim = down_out.shape
    if num_rows == 0 or out_dim == 0 or sh.shape[0] == 0:
        return
    _check_a3_triton("moe_lora_w2_expand_add")
    _check_index_vec(e_idx, num_rows, down_out.device, "expand_indices")
    _check_group_list(gl, down_out.device, group_list_type)
    if lora_b.dim() not in (3, 4):
        raise ValueError(f"lora_b must be 3D or 4D, got {lora_b.dim()}D.")
    rank = int(lora_b.size(-1))
    if rank not in _FUSED_W2_SUPPORTED_RANKS:
        raise ValueError(f"Unsupported fused w2 expand rank: {rank}.")
    if sh.shape[1] != rank:
        raise ValueError(f"shrink_out width ({sh.shape[1]}) must equal rank ({rank}).")
    num_b_slots, b_slot_stride = _validate_lora_weight_2d(
        lora_b, out_dim, rank, down_out.device, down_out.dtype, "lora_b"
    )
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    _moe_lora_w2_expand_add_kernel[(_PERSISTENT_AIV_CORES,)](
        sh,
        lora_b,
        e_idx,
        gl,
        down_out,
        num_rows,
        sh.shape[0],
        out_dim,
        num_b_slots,
        b_slot_stride,
        RANK=rank,
        NUM_LOCAL_EXPERTS=num_local_experts,
        GROUP_LIST_PAD=gl_pad,
        GROUP_LIST_IS_CUMSUM=group_list_type == 0,
        BLOCK_N=_FUSED_W2_BLOCK_N,
    )


def _moe_lora_w2_expand_add_fake(
    down_out: torch.Tensor,
    shrink_out: torch.Tensor,
    lora_b: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> None:
    return None


def moe_lora_w2_shrink_expand_add(
    down_out: torch.Tensor,
    activated: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    shrink_indices: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> None:
    """Apply 1-launch active-row w2 LoRA shrink + expand + add in-place onto ``down_out``."""
    if down_out.ndim != 2 or activated.ndim != 2:
        raise ValueError(f"down_out and activated must be 2D, got {down_out.ndim}D and {activated.ndim}D.")
    if not down_out.is_contiguous():
        raise ValueError("down_out must be contiguous for in-place moe_lora_w2_shrink_expand_add.")
    if down_out.dtype not in _VALID_FLOAT_DTYPES or activated.dtype not in _VALID_FLOAT_DTYPES:
        raise ValueError(f"down_out ({down_out.dtype}) and activated ({activated.dtype}) must be bf16/fp16.")
    if activated.device != down_out.device:
        raise ValueError(f"activated ({activated.device}) and down_out ({down_out.device}) device mismatch.")
    if activated.shape[0] != down_out.shape[0]:
        raise ValueError(f"activated rows ({activated.shape[0]}) must match down_out rows ({down_out.shape[0]}).")
    act_in = activated if activated.is_contiguous() else activated.contiguous()
    s_idx = shrink_indices.reshape(-1)
    if not s_idx.is_contiguous():
        s_idx = s_idx.contiguous()
    e_idx = expand_indices.reshape(-1)
    if not e_idx.is_contiguous():
        e_idx = e_idx.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, out_dim = down_out.shape
    in_dim = act_in.shape[1]
    if num_rows == 0 or in_dim == 0 or out_dim == 0:
        return
    _check_a3_triton("moe_lora_w2_shrink_expand_add")
    _check_index_vec(s_idx, num_rows, down_out.device, "shrink_indices")
    _check_index_vec(e_idx, num_rows, down_out.device, "expand_indices")
    _check_group_list(gl, down_out.device, group_list_type)
    if lora_a.dim() not in (3, 4) or lora_b.dim() not in (3, 4):
        raise ValueError(f"lora_a and lora_b must be 3D or 4D, got {lora_a.dim()}D and {lora_b.dim()}D.")
    rank = int(lora_b.size(-1))
    if rank not in _FUSED_W2_SUPPORTED_RANKS:
        raise ValueError(f"Unsupported fused w2 shrink+expand rank: {rank}.")
    num_a_slots, a_slot_stride = _validate_lora_weight_2d(lora_a, rank, in_dim, down_out.device, act_in.dtype, "lora_a")
    num_b_slots, b_slot_stride = _validate_lora_weight_2d(
        lora_b, out_dim, rank, down_out.device, down_out.dtype, "lora_b"
    )
    num_local_experts = gl.numel()
    key = _W2_SHRINK_EXPAND_ADD_KERNEL.dispatch(
        dtype=down_out.dtype,
        rank=rank,
        num_local_experts=num_local_experts,
        group_list_is_cumsum=group_list_type == 0,
    )
    _W2_SHRINK_EXPAND_ADD_KERNEL(
        key=key,
        act=act_in,
        lora_a=lora_a,
        lora_b=lora_b,
        s_idx=s_idx,
        e_idx=e_idx,
        gl=gl,
        down_out=down_out,
        num_rows=num_rows,
        in_dim=in_dim,
        out_dim=out_dim,
        num_a_slots=num_a_slots,
        num_b_slots=num_b_slots,
        a_slot_stride=a_slot_stride,
        b_slot_stride=b_slot_stride,
    )


def _moe_lora_w2_shrink_expand_add_fake(
    down_out: torch.Tensor,
    activated: torch.Tensor,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    shrink_indices: torch.Tensor,
    expand_indices: torch.Tensor,
    group_list: torch.Tensor,
    group_list_type: int = 1,
) -> None:
    return None


direct_register_custom_op(
    op_name="build_allgather_moe_lora_indices",
    op_func=build_allgather_moe_lora_indices,
    mutates_args=["expert_out", "lora_out", "per_expert_out", "shared_out", "expand_2x_out"],
    fake_impl=_build_allgather_moe_lora_indices_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="build_moe_lora_indices_inplace",
    op_func=build_moe_lora_indices_inplace,
    mutates_args=["per_expert_out", "shared_out", "expand_2x_out"],
    fake_impl=_build_moe_lora_indices_inplace_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="scatter_permute_lora_indices",
    op_func=scatter_permute_lora_indices,
    mutates_args=[],
    fake_impl=_scatter_permute_lora_indices_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_active_dynamic_quant",
    op_func=moe_lora_active_dynamic_quant,
    mutates_args=[],
    fake_impl=_moe_lora_active_dynamic_quant_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_active_swiglu_dynamic_quant",
    op_func=moe_lora_active_swiglu_dynamic_quant,
    mutates_args=[],
    fake_impl=_moe_lora_active_swiglu_dynamic_quant_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_w13_shrink_expand_swiglu_dynamic_quant",
    op_func=moe_lora_w13_shrink_expand_swiglu_dynamic_quant,
    mutates_args=[],
    fake_impl=_moe_lora_w13_shrink_expand_swiglu_dynamic_quant_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_w13_expand_swiglu_dynamic_quant",
    op_func=moe_lora_w13_expand_swiglu_dynamic_quant,
    mutates_args=[],
    fake_impl=_moe_lora_w13_expand_swiglu_dynamic_quant_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_w2_expand_add",
    op_func=moe_lora_w2_expand_add,
    mutates_args=["down_out"],
    fake_impl=_moe_lora_w2_expand_add_fake,
    dispatch_key="PrivateUse1",
)

direct_register_custom_op(
    op_name="moe_lora_w2_shrink_expand_add",
    op_func=moe_lora_w2_shrink_expand_add,
    mutates_args=["down_out"],
    fake_impl=_moe_lora_w2_shrink_expand_add_fake,
    dispatch_key="PrivateUse1",
)


@dataclass(frozen=True)
class _MoeLoraActiveQuantKey:
    dtype: torch.dtype
    num_local_experts: int
    group_list_pad: int
    group_list_is_cumsum: bool
    block_d: int


@dataclass(frozen=True)
class _MoeLoraActiveSwigluKey:
    dtype: torch.dtype
    has_limit: bool
    num_local_experts: int
    group_list_pad: int
    group_list_is_cumsum: bool
    block_d: int


@dataclass(frozen=True)
class _MoeLoraW13Key:
    dtype: torch.dtype
    rank: int
    has_limit: bool
    num_local_experts: int
    group_list_pad: int
    group_list_is_cumsum: bool
    block_d: int


@dataclass(frozen=True)
class _MoeLoraW2Key:
    dtype: torch.dtype
    rank: int
    num_local_experts: int
    group_list_pad: int
    group_list_is_cumsum: bool
    block_h: int
    block_n: int


if HAS_TRITON:
    from vllm.model_executor.warmup.jit_warmup import kernel_launcher
    from vllm.model_executor.warmup.jit_warmup_triton_helper import TritonWarmupTensor

    from vllm_ascend.ops.triton.ascend_jit_warmup import AscendTritonJitKernel

    class _ActiveDynamicQuant1PassJitKernel(AscendTritonJitKernel[_MoeLoraActiveQuantKey]):
        kernel = _moe_lora_active_dynamic_quant_1pass_kernel
        CompileKey = _MoeLoraActiveQuantKey
        bind_launch_inputs = False

        def dispatch(
            self,
            *,
            dtype: torch.dtype,
            num_local_experts: int,
            group_list_is_cumsum: bool,
            hidden_size: int,
        ) -> _MoeLoraActiveQuantKey:
            return self.CompileKey(
                dtype=dtype,
                num_local_experts=num_local_experts,
                group_list_pad=max(1, triton.next_power_of_2(num_local_experts)),
                group_list_is_cumsum=group_list_is_cumsum,
                block_d=max(64, triton.next_power_of_2(hidden_size)),
            )

        def get_warmup_keys(self, *, dtype: torch.dtype, num_local_experts: int, hidden_size: int):
            if hidden_size <= 0 or hidden_size > _ACTIVE_QUANT_1PASS_MAX_D or num_local_experts <= 0:
                return []
            return [
                self.dispatch(
                    dtype=dtype,
                    num_local_experts=num_local_experts,
                    group_list_is_cumsum=is_cs,
                    hidden_size=hidden_size,
                )
                for is_cs in (False, True)
            ]

        def warmup_inputs(self, compile_key: _MoeLoraActiveQuantKey) -> dict[str, Any]:
            return dict(
                key=compile_key,
                x=TritonWarmupTensor(compile_key.dtype),
                gl=TritonWarmupTensor(torch.int64),
                q_out=TritonWarmupTensor(torch.int8),
                scale_out=TritonWarmupTensor(torch.float32),
                num_rows=1,
                hidden_size=compile_key.block_d,
            )

        @kernel_launcher
        def __call__(self, *, key: _MoeLoraActiveQuantKey, x, gl, q_out, scale_out, num_rows: int, hidden_size: int):
            return (min(max(num_rows, 1), _PERSISTENT_AIV_CORES),), {
                "x_ptr": x,
                "group_list_ptr": gl,
                "q_out_ptr": q_out,
                "scale_out_ptr": scale_out,
                "num_rows": num_rows,
                "hidden_size": hidden_size,
                "NUM_LOCAL_EXPERTS": key.num_local_experts,
                "GROUP_LIST_PAD": key.group_list_pad,
                "GROUP_LIST_IS_CUMSUM": key.group_list_is_cumsum,
                "BLOCK_D": key.block_d,
            }

    class _ActiveSwigluQuant1PassJitKernel(AscendTritonJitKernel[_MoeLoraActiveSwigluKey]):
        kernel = _moe_lora_active_swiglu_dynamic_quant_1pass_kernel
        CompileKey = _MoeLoraActiveSwigluKey
        bind_launch_inputs = False

        def dispatch(
            self,
            *,
            dtype: torch.dtype,
            has_limit: bool,
            num_local_experts: int,
            group_list_is_cumsum: bool,
            inter_size: int,
        ) -> _MoeLoraActiveSwigluKey:
            return self.CompileKey(
                dtype=dtype,
                has_limit=has_limit,
                num_local_experts=num_local_experts,
                group_list_pad=max(1, triton.next_power_of_2(num_local_experts)),
                group_list_is_cumsum=group_list_is_cumsum,
                block_d=max(64, triton.next_power_of_2(inter_size)),
            )

        def get_warmup_keys(self, *, dtype: torch.dtype, num_local_experts: int, inter_size: int):
            if inter_size <= 0 or inter_size > _ACTIVE_SWIGLU_QUANT_1PASS_MAX_D or num_local_experts <= 0:
                return []
            return [
                self.dispatch(
                    dtype=dtype,
                    has_limit=has_limit,
                    num_local_experts=num_local_experts,
                    group_list_is_cumsum=is_cs,
                    inter_size=inter_size,
                )
                for has_limit in (False, True)
                for is_cs in (False, True)
            ]

        def warmup_inputs(self, compile_key: _MoeLoraActiveSwigluKey) -> dict[str, Any]:
            return dict(
                key=compile_key,
                x=TritonWarmupTensor(compile_key.dtype),
                gl=TritonWarmupTensor(torch.int64),
                act_out=TritonWarmupTensor(compile_key.dtype),
                q_out=TritonWarmupTensor(torch.int8),
                scale_out=TritonWarmupTensor(torch.float32),
                num_rows=1,
                inter_size=compile_key.block_d,
                swiglu_limit=7.0 if compile_key.has_limit else 0.0,
            )

        @kernel_launcher
        def __call__(
            self,
            *,
            key: _MoeLoraActiveSwigluKey,
            x,
            gl,
            act_out,
            q_out,
            scale_out,
            num_rows: int,
            inter_size: int,
            swiglu_limit: float,
        ):
            return (min(max(num_rows, 1), _PERSISTENT_AIV_CORES),), {
                "gate_up_ptr": x,
                "group_list_ptr": gl,
                "act_out_ptr": act_out,
                "q_out_ptr": q_out,
                "scale_out_ptr": scale_out,
                "num_rows": num_rows,
                "inter_size": inter_size,
                "swiglu_limit": swiglu_limit,
                "HAS_LIMIT": key.has_limit,
                "NUM_LOCAL_EXPERTS": key.num_local_experts,
                "GROUP_LIST_PAD": key.group_list_pad,
                "GROUP_LIST_IS_CUMSUM": key.group_list_is_cumsum,
                "BLOCK_D": key.block_d,
            }

    class _W13ShrinkExpandSwigluJitKernel(AscendTritonJitKernel[_MoeLoraW13Key]):
        kernel = _moe_lora_w13_shrink_expand_swiglu_dynamic_quant_kernel
        CompileKey = _MoeLoraW13Key
        bind_launch_inputs = False

        def dispatch(
            self,
            *,
            dtype: torch.dtype,
            rank: int,
            has_limit: bool,
            num_local_experts: int,
            group_list_is_cumsum: bool,
            inter_size: int,
        ) -> _MoeLoraW13Key:
            return self.CompileKey(
                dtype=dtype,
                rank=rank,
                has_limit=has_limit,
                num_local_experts=num_local_experts,
                group_list_pad=max(1, triton.next_power_of_2(num_local_experts)),
                group_list_is_cumsum=group_list_is_cumsum,
                block_d=max(64, triton.next_power_of_2(inter_size)),
            )

        def get_warmup_keys(self, *, dtype: torch.dtype, rank: int, num_local_experts: int, inter_size: int):
            block_d = max(64, triton.next_power_of_2(max(inter_size, 1)))
            if (
                rank not in _FUSED_W13_SUPPORTED_RANKS
                or inter_size <= 0
                or inter_size > _FUSED_W13_MAX_INTER_SIZE
                or block_d * rank > _FUSED_W13_MAX_INTER_RANK_ELEMS
                or num_local_experts <= 0
            ):
                return []
            return [
                self.dispatch(
                    dtype=dtype,
                    rank=rank,
                    has_limit=has_limit,
                    num_local_experts=num_local_experts,
                    group_list_is_cumsum=is_cs,
                    inter_size=inter_size,
                )
                for has_limit in (False, True)
                for is_cs in (False, True)
            ]

        def warmup_inputs(self, compile_key: _MoeLoraW13Key) -> dict[str, Any]:
            t_f = TritonWarmupTensor(compile_key.dtype)
            t_i64 = TritonWarmupTensor(torch.int64)
            return dict(
                key=compile_key,
                x=t_f,
                gu=t_f,
                lora_a0=t_f,
                lora_a1=t_f,
                lora_b0=t_f,
                lora_b1=t_f,
                s_idx=t_i64,
                e_idx=t_i64,
                gl=t_i64,
                act_out=t_f,
                q_out=TritonWarmupTensor(torch.int8),
                scale_out=TritonWarmupTensor(torch.float32),
                num_rows=1,
                hidden_size=_FUSED_W13_SHRINK_BLOCK_H,
                inter_size=compile_key.block_d,
                num_a_slots=1,
                num_b_slots=1,
                a_slot_stride=compile_key.rank * _FUSED_W13_SHRINK_BLOCK_H,
                b_slot_stride=compile_key.block_d * compile_key.rank,
                swiglu_limit=7.0 if compile_key.has_limit else 0.0,
            )

        @kernel_launcher
        def __call__(
            self,
            *,
            key: _MoeLoraW13Key,
            x,
            gu,
            lora_a0,
            lora_a1,
            lora_b0,
            lora_b1,
            s_idx,
            e_idx,
            gl,
            act_out,
            q_out,
            scale_out,
            num_rows: int,
            hidden_size: int,
            inter_size: int,
            num_a_slots: int,
            num_b_slots: int,
            a_slot_stride: int,
            b_slot_stride: int,
            swiglu_limit: float,
        ):
            return (min(max(num_rows, 1), _PERSISTENT_AIV_CORES),), {
                "x_ptr": x,
                "gate_up_ptr": gu,
                "a0_ptr": lora_a0,
                "a1_ptr": lora_a1,
                "b0_ptr": lora_b0,
                "b1_ptr": lora_b1,
                "shrink_idx_ptr": s_idx,
                "expand_idx_ptr": e_idx,
                "group_list_ptr": gl,
                "act_out_ptr": act_out,
                "q_out_ptr": q_out,
                "scale_out_ptr": scale_out,
                "num_rows": num_rows,
                "hidden_size": hidden_size,
                "inter_size": inter_size,
                "num_a_slots": num_a_slots,
                "num_b_slots": num_b_slots,
                "a_slot_stride": a_slot_stride,
                "b_slot_stride": b_slot_stride,
                "swiglu_limit": swiglu_limit,
                "RANK": key.rank,
                "HAS_LIMIT": key.has_limit,
                "NUM_LOCAL_EXPERTS": key.num_local_experts,
                "GROUP_LIST_PAD": key.group_list_pad,
                "GROUP_LIST_IS_CUMSUM": key.group_list_is_cumsum,
                "BLOCK_H": _FUSED_W13_SHRINK_BLOCK_H,
                "BLOCK_D": key.block_d,
            }

    class _W2ShrinkExpandAddJitKernel(AscendTritonJitKernel[_MoeLoraW2Key]):
        kernel = _moe_lora_w2_shrink_expand_add_kernel
        CompileKey = _MoeLoraW2Key
        bind_launch_inputs = False

        def dispatch(
            self,
            *,
            dtype: torch.dtype,
            rank: int,
            num_local_experts: int,
            group_list_is_cumsum: bool,
        ) -> _MoeLoraW2Key:
            tile = 128 if rank == 32 else 256
            return self.CompileKey(
                dtype=dtype,
                rank=rank,
                num_local_experts=num_local_experts,
                group_list_pad=max(1, triton.next_power_of_2(num_local_experts)),
                group_list_is_cumsum=group_list_is_cumsum,
                block_h=tile,
                block_n=tile,
            )

        def get_warmup_keys(self, *, dtype: torch.dtype, rank: int, num_local_experts: int, inter_size: int = 1):
            if rank not in _FUSED_W2_SUPPORTED_RANKS or inter_size <= 0 or num_local_experts <= 0:
                return []
            return [
                self.dispatch(
                    dtype=dtype,
                    rank=rank,
                    num_local_experts=num_local_experts,
                    group_list_is_cumsum=is_cs,
                )
                for is_cs in (False, True)
            ]

        def warmup_inputs(self, compile_key: _MoeLoraW2Key) -> dict[str, Any]:
            t_f = TritonWarmupTensor(compile_key.dtype)
            t_i64 = TritonWarmupTensor(torch.int64)
            return dict(
                key=compile_key,
                act=t_f,
                lora_a=t_f,
                lora_b=t_f,
                s_idx=t_i64,
                e_idx=t_i64,
                gl=t_i64,
                down_out=t_f,
                num_rows=1,
                in_dim=compile_key.block_h,
                out_dim=compile_key.block_n,
                num_a_slots=1,
                num_b_slots=1,
                a_slot_stride=compile_key.rank * compile_key.block_h,
                b_slot_stride=compile_key.block_n * compile_key.rank,
            )

        @kernel_launcher
        def __call__(
            self,
            *,
            key: _MoeLoraW2Key,
            act,
            lora_a,
            lora_b,
            s_idx,
            e_idx,
            gl,
            down_out,
            num_rows: int,
            in_dim: int,
            out_dim: int,
            num_a_slots: int,
            num_b_slots: int,
            a_slot_stride: int,
            b_slot_stride: int,
        ):
            return (_PERSISTENT_AIV_CORES,), {
                "x_ptr": act,
                "a_ptr": lora_a,
                "b_ptr": lora_b,
                "shrink_idx_ptr": s_idx,
                "expand_idx_ptr": e_idx,
                "group_list_ptr": gl,
                "y_ptr": down_out,
                "num_rows": num_rows,
                "in_dim": in_dim,
                "out_dim": out_dim,
                "num_a_slots": num_a_slots,
                "num_b_slots": num_b_slots,
                "a_slot_stride": a_slot_stride,
                "b_slot_stride": b_slot_stride,
                "RANK": key.rank,
                "NUM_LOCAL_EXPERTS": key.num_local_experts,
                "GROUP_LIST_PAD": key.group_list_pad,
                "GROUP_LIST_IS_CUMSUM": key.group_list_is_cumsum,
                "BLOCK_H": key.block_h,
                "BLOCK_N": key.block_n,
            }

    _ACTIVE_DYNAMIC_QUANT_1PASS_KERNEL = _ActiveDynamicQuant1PassJitKernel()
    _ACTIVE_SWIGLU_QUANT_1PASS_KERNEL = _ActiveSwigluQuant1PassJitKernel()
    _W13_SHRINK_EXPAND_SWIGLU_KERNEL = _W13ShrinkExpandSwigluJitKernel()
    _W2_SHRINK_EXPAND_ADD_KERNEL = _W2ShrinkExpandAddJitKernel()


def register_moe_lora_triton_warmup(model_runner: Any) -> int:
    """Register Atlas A3 MoE LoRA Triton compile keys into the active ``JitWarmupRegistry``."""
    if not HAS_TRITON or get_ascend_device_type() != AscendDeviceType.A3:
        return 0
    vllm_config = getattr(model_runner, "vllm_config", None)
    lora_config = getattr(vllm_config, "lora_config", None)
    if lora_config is None:
        return 0
    model = getattr(model_runner, "model", None)
    if model is None or not hasattr(model, "modules"):
        return 0

    dtype = getattr(getattr(vllm_config, "model_config", None), "dtype", torch.bfloat16)
    if dtype not in _VALID_FLOAT_DTYPES:
        return 0
    rank = int(getattr(lora_config, "max_lora_rank", 0) or 0)
    seen: set[tuple[int, int, int]] = set()
    registered = 0
    for module in model.modules():
        if not hasattr(module, "w13_lora_a_stacked") or not hasattr(module, "local_num_experts"):
            continue
        local_experts = int(getattr(module, "local_num_experts", 0) or 0)
        w13_a = getattr(module, "w13_lora_a_stacked", None)
        w13_b = getattr(module, "w13_lora_b_stacked", None)
        if not (isinstance(w13_a, tuple) and w13_a and isinstance(w13_b, tuple) and w13_b):
            continue
        hidden_size = int(w13_a[0].shape[-1])
        inter_size = int(w13_b[0].shape[-2])
        shape_key = (local_experts, hidden_size, inter_size)
        if shape_key in seen or local_experts <= 0:
            continue
        seen.add(shape_key)
        _ACTIVE_DYNAMIC_QUANT_1PASS_KERNEL.register_warmup(
            dtype=dtype, num_local_experts=local_experts, hidden_size=hidden_size
        )
        _ACTIVE_SWIGLU_QUANT_1PASS_KERNEL.register_warmup(
            dtype=dtype, num_local_experts=local_experts, inter_size=inter_size
        )
        _W13_SHRINK_EXPAND_SWIGLU_KERNEL.register_warmup(
            dtype=dtype, rank=rank, num_local_experts=local_experts, inter_size=inter_size
        )
        _W2_SHRINK_EXPAND_ADD_KERNEL.register_warmup(
            dtype=dtype, rank=rank, num_local_experts=local_experts, inter_size=inter_size
        )
        registered += 4
    return registered
