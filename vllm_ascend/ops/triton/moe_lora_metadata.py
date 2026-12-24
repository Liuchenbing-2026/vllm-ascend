# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Fused 1D-DMA Triton metadata kernels for Ascend MoE LoRA routing."""

from __future__ import annotations

import torch
from vllm.utils.torch_utils import direct_register_custom_op

try:
    import triton  # type: ignore[import-untyped]
    import triton.language as tl  # type: ignore[import-untyped]

    HAS_TRITON = True
except ImportError:
    HAS_TRITON = False

# 64 int64 elements = 512 B per vector; smaller tiles spread latency-bound
# decode metadata work across more AI Vector cores while keeping UB usage tiny.
MOE_LORA_META_BLOCK_SIZE = 64
_VALID_INT_INDEX_DTYPES = (torch.int32, torch.int64)


def _check_int_index_tensor(tensor: torch.Tensor, name: str) -> None:
    if tensor.dtype not in _VALID_INT_INDEX_DTYPES:
        raise ValueError(f"{name} must have int32 or int64 dtype, got {tensor.dtype}.")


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
        ALL_SLOT0_ACTIVE: tl.constexpr,
        USE_TAIL_CLEAR: tl.constexpr,
        NUM_LOCAL_EXPERTS: tl.constexpr,
        GROUP_LIST_PAD: tl.constexpr,
        GROUP_LIST_IS_CUMSUM: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        """Scatter AllGather routing and build combined/shared/2x-expand indices in one launch."""
        pid = tl.program_id(0)
        flat_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = flat_idx < num_rows

        dst = tl.load(expanded_row_idx_ptr + flat_idx, mask=mask, other=-1).to(tl.int32)
        if USE_TAIL_CLEAR:
            if GROUP_LIST_IS_CUMSUM:
                active_rows = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int32)
            else:
                e_offs = tl.arange(0, GROUP_LIST_PAD)
                e_mask = e_offs < NUM_LOCAL_EXPERTS
                counts = tl.load(group_list_ptr + e_offs, mask=e_mask, other=0).to(tl.int32)
                active_rows = tl.sum(counts, axis=0)
            active_rows = tl.maximum(0, tl.minimum(active_rows, num_rows))
            valid_dst = mask & (dst >= 0) & (dst < active_rows)
        else:
            valid_dst = mask & (dst >= 0) & (dst < num_rows)

        expert_id = tl.load(topk_ids_ptr + flat_idx, mask=valid_dst, other=-1).to(tl.int32) - ep_offset
        if ALL_SLOT0_ACTIVE:
            lora_id = tl.zeros((BLOCK_SIZE,), dtype=tl.int32)
        else:
            orig_tok = flat_idx // TOP_K
            has_lora_table = num_token_lora > 0
            safe_tok = tl.minimum(orig_tok, tl.maximum(num_token_lora - 1, 0))
            lora_id = tl.load(token_lora_ptr + safe_tok, mask=valid_dst & has_lora_table, other=-1).to(tl.int32)
            lora_id = tl.where(has_lora_table, lora_id, -1)

        if WRITE_EXPERT_LORA:
            tl.store(expert_out_ptr + dst, expert_id.to(expert_out_ptr.dtype.element_ty), mask=valid_dst)
            tl.store(lora_out_ptr + dst, lora_id.to(lora_out_ptr.dtype.element_ty), mask=valid_dst)

        valid_expert = (expert_id >= 0) & (expert_id < NUM_EXPERTS)
        if NUM_SLOTS == 1:
            enabled = tl.load(adapter_enabled_ptr) != 0
            active = valid_expert & enabled if ALL_SLOT0_ACTIVE else (lora_id == 0) & valid_expert & enabled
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
            tail_mask = mask & (flat_idx >= active_rows)
            neg_one = tl.full((BLOCK_SIZE,), -1, dtype=tl.int32)
            if WRITE_EXPERT_LORA:
                tl.store(expert_out_ptr + flat_idx, neg_one.to(expert_out_ptr.dtype.element_ty), mask=tail_mask)
                tl.store(lora_out_ptr + flat_idx, neg_one.to(lora_out_ptr.dtype.element_ty), mask=tail_mask)
            tl.store(per_expert_out_ptr + flat_idx, neg_one.to(per_expert_out_ptr.dtype.element_ty), mask=tail_mask)
            if WRITE_SHARED:
                tl.store(shared_out_ptr + flat_idx, neg_one.to(shared_out_ptr.dtype.element_ty), mask=tail_mask)
            if WRITE_EXPAND_2X:
                tl.store(
                    expand_2x_out_ptr + flat_idx * 2,
                    neg_one.to(expand_2x_out_ptr.dtype.element_ty),
                    mask=tail_mask,
                )
                tl.store(
                    expand_2x_out_ptr + flat_idx * 2 + 1,
                    neg_one.to(expand_2x_out_ptr.dtype.element_ty),
                    mask=tail_mask,
                )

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
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < num_rows

        lora_id = tl.load(token_lora_ptr + offsets, mask=mask, other=-1).to(tl.int32)
        expert_id = tl.load(expert_ids_ptr + offsets, mask=mask, other=-1).to(tl.int32)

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
        flat_idx = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = flat_idx < num_rows

        dst = tl.load(rev_perm_ptr + flat_idx, mask=mask, other=-1).to(tl.int32)
        valid = mask & (dst >= 0) & (dst < num_rows)
        src_idx = flat_idx // TOP_K
        has_src = num_src > 0
        safe_src = tl.minimum(src_idx, tl.maximum(num_src - 1, 0))
        val = tl.load(src_ptr + safe_src, mask=valid & has_src, other=-1)
        tl.store(out_ptr + dst, val.to(out_ptr.dtype.element_ty), mask=valid)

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
        """Per-row dynamic INT8 quant skipping inactive off-rank tail rows in AllGather EP."""
        pid = tl.program_id(0)
        row_start = pid * BLOCK_ROWS
        if GROUP_LIST_IS_CUMSUM:
            active_rows = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int32)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int32)
            active_rows = tl.sum(counts, axis=0)
        active_rows = tl.maximum(0, tl.minimum(active_rows, num_rows))
        if row_start >= active_rows:
            return

        row_offs = row_start + tl.arange(0, BLOCK_ROWS)
        row_mask = row_offs < active_rows
        scale_mask = row_offs < num_rows
        row_max = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)

        for col_start in range(0, hidden_size, BLOCK_D):
            col_offs = col_start + tl.arange(0, BLOCK_D)
            elem_mask = row_mask[:, None] & (col_offs[None, :] < hidden_size)
            vals = tl.load(x_ptr + row_offs[:, None] * hidden_size + col_offs[None, :], mask=elem_mask, other=0.0).to(
                tl.float32
            )
            row_max = tl.maximum(row_max, tl.max(tl.abs(vals), axis=1))

        scale = tl.div_rn(row_max, 127.0)
        divisor = tl.where(scale > 0.0, scale, 1.0)
        tl.store(scale_out_ptr + row_offs, tl.where(row_mask, scale, 0.0), mask=scale_mask)

        for col_start in range(0, hidden_size, BLOCK_D):
            col_offs = col_start + tl.arange(0, BLOCK_D)
            elem_mask = row_mask[:, None] & (col_offs[None, :] < hidden_size)
            vals = tl.load(x_ptr + row_offs[:, None] * hidden_size + col_offs[None, :], mask=elem_mask, other=0.0).to(
                tl.float32
            )
            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(vals, divisor[:, None]))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_offs[:, None] * hidden_size + col_offs[None, :], q, mask=elem_mask)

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
        """Fused active-row SwiGLU + dynamic INT8 quant outputting BF16/FP16 act and INT8+scale."""
        pid = tl.program_id(0)
        row_start = pid * BLOCK_ROWS
        if GROUP_LIST_IS_CUMSUM:
            active_rows = tl.load(group_list_ptr + (NUM_LOCAL_EXPERTS - 1)).to(tl.int32)
        else:
            e_offs = tl.arange(0, GROUP_LIST_PAD)
            counts = tl.load(group_list_ptr + e_offs, mask=e_offs < NUM_LOCAL_EXPERTS, other=0).to(tl.int32)
            active_rows = tl.sum(counts, axis=0)
        active_rows = tl.maximum(0, tl.minimum(active_rows, num_rows))
        if row_start >= active_rows:
            return

        row_offs = row_start + tl.arange(0, BLOCK_ROWS)
        row_mask = row_offs < active_rows
        scale_mask = row_offs < num_rows
        full_width = inter_size * 2
        row_max = tl.zeros((BLOCK_ROWS,), dtype=tl.float32)

        for col_start in range(0, inter_size, BLOCK_D):
            col_offs = col_start + tl.arange(0, BLOCK_D)
            elem_mask = row_mask[:, None] & (col_offs[None, :] < inter_size)
            gate = tl.load(
                gate_up_ptr + row_offs[:, None] * full_width + col_offs[None, :], mask=elem_mask, other=0.0
            ).to(tl.float32)
            up = tl.load(
                gate_up_ptr + row_offs[:, None] * full_width + inter_size + col_offs[None, :],
                mask=elem_mask,
                other=0.0,
            ).to(tl.float32)
            if HAS_LIMIT:
                gate = tl.minimum(gate, swiglu_limit)
                up = tl.maximum(tl.minimum(up, swiglu_limit), -swiglu_limit)
            act_cast = (gate * tl.sigmoid(gate) * up).to(act_out_ptr.dtype.element_ty)
            tl.store(act_out_ptr + row_offs[:, None] * inter_size + col_offs[None, :], act_cast, mask=elem_mask)
            row_max = tl.maximum(row_max, tl.max(tl.abs(act_cast.to(tl.float32)), axis=1))

        scale = tl.div_rn(row_max, 127.0)
        divisor = tl.where(scale > 0.0, scale, 1.0)
        tl.store(scale_out_ptr + row_offs, tl.where(row_mask, scale, 0.0), mask=scale_mask)

        for col_start in range(0, inter_size, BLOCK_D):
            col_offs = col_start + tl.arange(0, BLOCK_D)
            elem_mask = row_mask[:, None] & (col_offs[None, :] < inter_size)
            act_vals = tl.load(
                act_out_ptr + row_offs[:, None] * inter_size + col_offs[None, :], mask=elem_mask, other=0.0
            ).to(tl.float32)
            q = tl.extra.cann.libdevice.nearbyint(tl.div_rn(act_vals, divisor[:, None]))
            q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
            tl.store(q_out_ptr + row_offs[:, None] * inter_size + col_offs[None, :], q, mask=elem_mask)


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
    all_slot0_active: bool = False,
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
    num_rows = expanded.numel()
    if topk_flat.numel() != num_rows:
        raise ValueError(
            f"expanded_row_idx ({num_rows}) and topk_ids ({topk_flat.numel()}) must have identical lengths."
        )
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    if num_rows == 0:
        return
    if not HAS_TRITON:
        raise RuntimeError("build_allgather_moe_lora_indices custom op requires Triton.")
    use_tail_clear = (
        group_list is not None
        and group_list.device == expanded.device
        and group_list.dtype in _VALID_INT_INDEX_DTYPES
        and group_list_type in (0, 1)
        and 0 < group_list.numel() <= 512
    )
    if use_tail_clear:
        assert group_list is not None
        gl_flat = group_list.reshape(-1)
        if not gl_flat.is_contiguous():
            gl_flat = gl_flat.contiguous()
        num_local_experts = gl_flat.numel()
        gl_pad = max(1, triton.next_power_of_2(num_local_experts))
        gl_is_cumsum = group_list_type == 0
    else:
        gl_flat = enabled_flat
        num_local_experts = 1
        gl_pad = 1
        gl_is_cumsum = False
    use_all_slot0 = bool(all_slot0_active and enabled_flat.numel() == 1 and token_lora.numel() > 0)
    grid = (triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE),)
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
        ALL_SLOT0_ACTIVE=use_all_slot0,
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
    all_slot0_active: bool = False,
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
    num_rows = token_lora.numel()
    if expert_flat.numel() != num_rows:
        raise ValueError(
            f"token_lora_mapping ({num_rows}) and expert_ids ({expert_flat.numel()}) must have identical lengths."
        )
    if num_rows == 0:
        return
    if not HAS_TRITON:
        raise RuntimeError("build_moe_lora_indices_inplace custom op requires Triton.")
    grid = (triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE),)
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
    num_rows = rev_perm.numel()
    if top_k <= 0:
        raise ValueError(f"top_k must be positive, got {top_k}.")
    if num_rows == 0:
        return torch.empty((0,), dtype=src.dtype, device=src.device)
    if not HAS_TRITON:
        raise RuntimeError("scatter_permute_lora_indices custom op requires Triton.")
    out = torch.full((num_rows,), -1, dtype=src.dtype, device=src.device)
    grid = (triton.cdiv(num_rows, MOE_LORA_META_BLOCK_SIZE),)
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
    x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, hidden_size = x.shape
    q_out = torch.empty((num_rows, hidden_size), dtype=torch.int8, device=x.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
    if num_rows == 0 or hidden_size == 0:
        return q_out, scale_out
    if not HAS_TRITON:
        raise RuntimeError("moe_lora_active_dynamic_quant custom op requires Triton.")
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    grid = (triton.cdiv(num_rows, _ACTIVE_QUANT_BLOCK_ROWS),)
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
    x = gate_up if gate_up.is_contiguous() else gate_up.contiguous()
    gl = group_list.reshape(-1)
    if not gl.is_contiguous():
        gl = gl.contiguous()
    num_rows, full_width = x.shape
    inter_size = full_width // 2
    act_out = torch.empty((num_rows, inter_size), dtype=x.dtype, device=x.device)
    q_out = torch.empty((num_rows, inter_size), dtype=torch.int8, device=x.device)
    scale_out = torch.empty((num_rows,), dtype=torch.float32, device=x.device)
    if num_rows == 0 or inter_size == 0:
        return act_out, q_out, scale_out
    if not HAS_TRITON:
        raise RuntimeError("moe_lora_active_swiglu_dynamic_quant custom op requires Triton.")
    num_local_experts = gl.numel()
    gl_pad = max(1, triton.next_power_of_2(num_local_experts))
    grid = (triton.cdiv(num_rows, _ACTIVE_QUANT_BLOCK_ROWS),)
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
