# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Triton kernel to scatter KV/indexer rows into strided 3D paged caches."""

from __future__ import annotations

import torch
from vllm.triton_utils import tl, triton

_MAX_GRID_PROGS = 40


@triton.jit(
    do_not_specialize=[
        "num_rows",
        "cache_stride0",
        "cache_stride1",
        "idx_stride0",
        "upd_stride0",
    ]
)
def _scatter_kv_rows_kernel(
    cache_ptr,
    indices_ptr,
    updates_ptr,
    num_rows,
    cache_stride0,
    cache_stride1,
    idx_stride0,
    upd_stride0,
    D: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    offs = tl.arange(0, BLOCK_D)
    d_mask = offs < D
    row = pid
    while row < num_rows:
        page = tl.load(indices_ptr + row * idx_stride0).to(tl.int64)
        slot = tl.load(indices_ptr + row * idx_stride0 + 1).to(tl.int64)
        if (page >= 0) & (slot >= 0):
            vals = tl.load(updates_ptr + row * upd_stride0 + offs, mask=d_mask)
            dst = page * cache_stride0 + slot * cache_stride1 + offs
            tl.store(cache_ptr + dst, vals, mask=d_mask)
        row += num_progs


def scatter_kv_rows(
    cache: torch.Tensor,
    indices: torch.Tensor,
    updates: torch.Tensor,
) -> None:
    """Scatter 2D ``updates`` into strided 3D ``cache`` using ``[page, slot]`` coords."""
    num_rows = updates.shape[0]
    if num_rows == 0:
        return
    dim = updates.shape[1]
    block_d = max(16, triton.next_power_of_2(dim))
    grid = (min(num_rows, _MAX_GRID_PROGS),)
    _scatter_kv_rows_kernel[grid](
        cache,
        indices,
        updates,
        num_rows,
        cache.stride(0),
        cache.stride(1),
        indices.stride(0),
        updates.stride(0),
        D=dim,
        BLOCK_D=block_d,
    )
