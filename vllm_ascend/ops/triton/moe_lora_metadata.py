# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused Triton zero-sync MoE LoRA routing metadata kernels for Atlas A3."""

from __future__ import annotations

import torch
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_ascend.utils import AscendDeviceType, get_ascend_device_type

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

MOE_LORA_META_BLOCK_SIZE = 64
_MAX_GRID = 65535
_VALID_INT_INDEX_DTYPES = (torch.int32, torch.int64)
_VALID_ADAPTER_ENABLED_DTYPES = (torch.int32, torch.int64, torch.bool)
_VALID_FLOAT_DTYPES = (torch.bfloat16, torch.float16)
_PERSISTENT_AIV_CORES = 48
_ACTIVE_QUANT_1PASS_MAX_D = 8192
_ACTIVE_SWIGLU_QUANT_1PASS_MAX_D = 4096
_ACTIVE_QUANT_BLOCK_ROWS = 8
_ACTIVE_QUANT_BLOCK_D = 512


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


if HAS_TRITON:

    @triton.jit(do_not_specialize=["num_rows", "num_token_lora", "num_padding", "ep_offset"])
    def _build_allgather_moe_lora_indices_kernel(
        expanded_row_idx_ptr,
        topk_ids_ptr,
        token_lora_ptr,
        adapter_enabled_ptr,
        group_list_ptr,
        padding_mask_ptr,
        expert_out_ptr,
        lora_out_ptr,
        per_expert_out_ptr,
        shared_out_ptr,
        expand_2x_out_ptr,
        num_rows,
        num_token_lora,
        num_padding,
        ep_offset,
        TOP_K: tl.constexpr,
        NUM_EXPERTS: tl.constexpr,
        NUM_SLOTS: tl.constexpr,
        WRITE_SHARED: tl.constexpr,
        WRITE_EXPAND_2X: tl.constexpr,
        EXPAND_2X_SHARED: tl.constexpr,
        WRITE_EXPERT_LORA: tl.constexpr,
        USE_TAIL_CLEAR: tl.constexpr,
        USE_PADDING_MASK: tl.constexpr,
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
        num_padding_i64 = tl.cast(num_padding, tl.int64)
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
            if USE_PADDING_MASK:
                in_pad = (orig_tok >= 0) & (orig_tok < num_padding_i64)
                safe_pad = tl.where(in_pad, orig_tok, 0)
                is_pad = tl.load(padding_mask_ptr + safe_pad, mask=valid_dst & in_pad, other=0) != 0
                lora_id = tl.where(is_pad, -1, lora_id)

            if WRITE_EXPERT_LORA:
                tl.store(expert_out_ptr + dst, expert_id.to(expert_out_ptr.dtype.element_ty), mask=valid_dst)
                tl.store(lora_out_ptr + dst, lora_id.to(lora_out_ptr.dtype.element_ty), mask=valid_dst)

            valid_expert = (expert_id >= 0) if NUM_EXPERTS == 1 else ((expert_id >= 0) & (expert_id < NUM_EXPERTS))
            if NUM_SLOTS == 1:
                enabled = tl.load(adapter_enabled_ptr) != 0
                active = (lora_id == 0) & valid_expert & enabled
                combined = tl.where(active, lora_id if NUM_EXPERTS == 1 else expert_id, -1)
            else:
                valid_slot = (lora_id >= 0) & (lora_id < NUM_SLOTS)
                safe_slot = tl.where(valid_slot, lora_id, 0)
                enabled = tl.load(adapter_enabled_ptr + safe_slot, mask=valid_dst & valid_slot, other=0) != 0
                active = valid_slot & valid_expert & enabled
                combined = tl.where(active, lora_id if NUM_EXPERTS == 1 else lora_id * NUM_EXPERTS + expert_id, -1)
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

            valid_expert = (expert_id >= 0) if NUM_EXPERTS == 1 else ((expert_id >= 0) & (expert_id < NUM_EXPERTS))
            if NUM_SLOTS == 1:
                enabled = tl.load(adapter_enabled_ptr) != 0
                active = (lora_id == 0) & valid_expert & enabled
                combined = tl.where(active, lora_id if NUM_EXPERTS == 1 else expert_id, -1)
            else:
                valid_slot = (lora_id >= 0) & (lora_id < NUM_SLOTS)
                safe_slot = tl.where(valid_slot, lora_id, 0)
                enabled = tl.load(adapter_enabled_ptr + safe_slot, mask=mask & valid_slot, other=0) != 0
                active = valid_slot & valid_expert & enabled
                combined = tl.where(active, lora_id if NUM_EXPERTS == 1 else lora_id * NUM_EXPERTS + expert_id, -1)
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
    padding_mask: torch.Tensor | None = None,
) -> None:
    """Fuse AllGather routing scatter and MoE LoRA index construction into preallocated buffers."""
    expanded = expanded_row_idx.reshape(-1).contiguous()
    topk_flat = topk_ids.reshape(-1).contiguous()
    token_lora = token_lora_indices.reshape(-1).contiguous()
    enabled_flat = adapter_enabled.reshape(-1).contiguous()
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
        gl_flat = group_list.reshape(-1).contiguous()
        _check_group_list(gl_flat, expanded.device, group_list_type)
        num_local_experts = gl_flat.numel()
        gl_pad = max(1, triton.next_power_of_2(num_local_experts))
        gl_is_cumsum = group_list_type == 0
    else:
        gl_flat, num_local_experts, gl_pad, gl_is_cumsum = enabled_flat, 1, 1, False
    use_padding_mask = padding_mask is not None
    if use_padding_mask:
        assert padding_mask is not None
        pad_flat = padding_mask.reshape(-1).contiguous()
        if pad_flat.dtype not in _VALID_ADAPTER_ENABLED_DTYPES:
            raise ValueError(f"padding_mask must have bool, int32, or int64 dtype, got {pad_flat.dtype}.")
        if pad_flat.device != expanded.device:
            raise ValueError(f"padding_mask device ({pad_flat.device}) must match {expanded.device}.")
        num_padding = pad_flat.numel()
    else:
        pad_flat, num_padding = enabled_flat, 0
    grid = (min(triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE), _MAX_GRID),)
    _build_allgather_moe_lora_indices_kernel[grid](
        expanded,
        topk_flat,
        token_lora,
        enabled_flat,
        gl_flat,
        pad_flat,
        expert_out,
        lora_out,
        per_expert_out,
        shared_out,
        expand_2x_out,
        num_rows,
        token_lora.numel(),
        num_padding,
        ep_offset,
        TOP_K=top_k,
        NUM_EXPERTS=num_experts,
        NUM_SLOTS=enabled_flat.numel(),
        WRITE_SHARED=write_shared,
        WRITE_EXPAND_2X=write_expand_2x,
        EXPAND_2X_SHARED=expand_2x_shared,
        WRITE_EXPERT_LORA=write_expert_lora,
        USE_TAIL_CLEAR=use_tail_clear,
        USE_PADDING_MASK=use_padding_mask,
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
    padding_mask: torch.Tensor | None = None,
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
        block_d = max(64, triton.next_power_of_2(hidden_size))
        grid = (min(num_rows, _PERSISTENT_AIV_CORES),)
        _moe_lora_active_dynamic_quant_1pass_kernel[grid](
            x,
            gl,
            q_out,
            scale_out,
            num_rows,
            hidden_size,
            NUM_LOCAL_EXPERTS=num_local_experts,
            GROUP_LIST_PAD=gl_pad,
            GROUP_LIST_IS_CUMSUM=group_list_type == 0,
            BLOCK_D=block_d,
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
        block_d = max(64, triton.next_power_of_2(inter_size))
        grid = (min(num_rows, _PERSISTENT_AIV_CORES),)
        _moe_lora_active_swiglu_dynamic_quant_1pass_kernel[grid](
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
            BLOCK_D=block_d,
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
