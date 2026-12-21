# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused Triton kernel: optional RMSNorm + interleaved partial RoPE + paged KV scatter."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_MAX_GRID_PROGS = 40


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "kv_stride0",
        "cos_stride0",
        "sin_stride0",
        "cache_stride0",
        "cache_stride1",
        "idx_stride0",
        "eps",
    ]
)
def _fused_kv_norm_rope_scatter_kernel(
    kv_ptr,
    weight_ptr,
    cos_ptr,
    sin_ptr,
    cache_ptr,
    indices_ptr,
    num_rows,
    kv_stride0,
    cos_stride0,
    sin_stride0,
    cache_stride0,
    cache_stride1,
    idx_stride0,
    eps,
    D: tl.constexpr,
    ROPE_START: tl.constexpr,
    HALF_ROPE: tl.constexpr,
    BLOCK_D: tl.constexpr,
    APPLY_NORM: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_D)
    d_mask = offs < D
    if APPLY_NORM:
        gamma = tl.load(weight_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)

    r_idx = tl.arange(0, HALF_ROPE)
    r_even = ROPE_START + r_idx * 2
    r_odd = r_even + 1
    c_even_off = r_idx * 2
    c_odd_off = c_even_off + 1

    # Also compute non-RoPE mask for the fast tail update
    nope_mask = d_mask & (offs < ROPE_START)

    row = pid
    while row < num_rows:
        page = tl.load(indices_ptr + row * idx_stride0).to(tl.int64)
        slot = tl.load(indices_ptr + row * idx_stride0 + 1).to(tl.int64)
        if (page >= 0) & (slot >= 0):
            row_in_ptr = kv_ptr + row * kv_stride0
            row_out_ptr = cache_ptr + page * cache_stride0 + slot * cache_stride1
            x = tl.load(row_in_ptr + offs, mask=d_mask, other=0.0).to(tl.float32)
            if APPLY_NORM:
                mean_sq = tl.sum(x * x, axis=0) / D
                rstd = tl.rsqrt(mean_sq + eps)
                y = x * rstd * gamma
            else:
                y = x
            # Store nope part directly (and full row first if ROPE_START == 0)
            tl.store(row_out_ptr + offs, y.to(cache_ptr.dtype.element_ty), mask=nope_mask)

            # Compute exact interleaved partial RoPE (matches inplace_partial_rotary_mul interleave):
            #   y[2i]   = x[2i]   * cos[2i]   - x[2i+1] * sin[2i]
            #   y[2i+1] = x[2i+1] * cos[2i+1] + x[2i]   * sin[2i+1]
            # Note: since we need even/odd slices, apply rstd/gamma directly to tail elements.
            xe = tl.load(row_in_ptr + r_even).to(tl.float32)
            xo = tl.load(row_in_ptr + r_odd).to(tl.float32)
            if APPLY_NORM:
                ge = tl.load(weight_ptr + r_even).to(tl.float32)
                go = tl.load(weight_ptr + r_odd).to(tl.float32)
                xe = xe * rstd * ge
                xo = xo * rstd * go
            ce = tl.load(cos_ptr + row * cos_stride0 + c_even_off).to(tl.float32)
            co = tl.load(cos_ptr + row * cos_stride0 + c_odd_off).to(tl.float32)
            se = tl.load(sin_ptr + row * sin_stride0 + c_even_off).to(tl.float32)
            so = tl.load(sin_ptr + row * sin_stride0 + c_odd_off).to(tl.float32)
            ye = xe * ce - xo * se
            yo = xo * co + xe * so
            tl.store(row_out_ptr + r_even, ye.to(cache_ptr.dtype.element_ty))
            tl.store(row_out_ptr + r_odd, yo.to(cache_ptr.dtype.element_ty))
        row += num_progs


def fused_kv_norm_rope_scatter(
    kv: torch.Tensor,
    norm_weight: torch.Tensor | None,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    rope_start: int,
    rope_dim: int,
    eps: float = 1e-20,
) -> None:
    """Fuse optional RMSNorm + interleaved partial RoPE + strided 3D KV scatter."""
    cache_3d = cache.squeeze(-2) if cache.ndim == 4 else cache
    num_rows = kv.shape[0]
    if num_rows == 0:
        return
    dim = kv.shape[1]
    assert rope_dim % 2 == 0 and (rope_dim // 2) & ((rope_dim // 2) - 1) == 0
    indices = slot_mapping[:num_rows]
    # Flatten cos/sin leading singleton dims to [T, rope_dim] views without copying.
    cos_2d = cos[:num_rows].reshape(num_rows, rope_dim)
    sin_2d = sin[:num_rows].reshape(num_rows, rope_dim)
    apply_norm = norm_weight is not None
    w_ptr = norm_weight if apply_norm else kv
    block_d = max(16, triton.next_power_of_2(dim))
    grid = (min(num_rows, _MAX_GRID_PROGS),)
    _fused_kv_norm_rope_scatter_kernel[grid](
        kv,
        w_ptr,
        cos_2d,
        sin_2d,
        cache_3d,
        indices,
        num_rows,
        kv.stride(0),
        cos_2d.stride(0),
        sin_2d.stride(0),
        cache_3d.stride(0),
        cache_3d.stride(1),
        indices.stride(0),
        float(eps),
        D=dim,
        ROPE_START=rope_start,
        HALF_ROPE=rope_dim // 2,
        BLOCK_D=block_d,
        APPLY_NORM=apply_norm,
    )
