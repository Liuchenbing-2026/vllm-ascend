#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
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
"""StateTier fused Ascend NPU kernels for value-axis INT8 checkpointing & restore.

Implements StateTier ("Run Exact, Rest Compressed", arXiv:2612.07603, Sec. 3.2):
- Value-axis symmetric INT8 quantization of GDN FP32 recurrent state S[H_v, D_v, D_k]:
    s_v = max_k |S[h, v, k]| / 127.0
    q[h, v, k] = clamp(round(S[h, v, k] / s_v), -127, 127)  (int8)
  Because Qwen4's GDN state layout is [num_blocks, H_v, D_v=128, D_k=128],
  the key axis D_k is innermost (stride 1), making value-axis reduction
  contiguous and ideal for Ascend AI Vector Core SIMD.

- Byte-exact 4:1 slab packing inside Qwen4's shared slab (``r0`` + ``r5``):
  - TP=2 (910B4-1, H_v=16): 4 * 294,912 B == 1,179,648 B (``r0``), PLE 144 KiB in 2 * 72 KiB ``r5`` slots.
  - TP=1 (A5 950PR, H_v=32): 4 * 589,824 B == 2,359,296 B (``r0``), PLE 144 KiB in ``r5`` slots.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from vllm.logger import logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import round_up
from vllm.utils.torch_utils import get_dtype_size
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.models.qwen4_exp.cache_config import (
    GDN,
    PLE,
    build_qwen4_kv_cache_layout,
)


@triton.jit
def statetier_quantize_snapshot_kernel(
    ops_ptr,  # int32 [num_ops, OP_STRIDE]
    layer_group_idx_ptr,  # int32 [num_gdn_layers]
    layer_slot_idx_ptr,  # int32 [num_gdn_layers]
    backing_ptr: tl.int64,
    slot_backing_size: tl.int64,
    state_stride: tl.int64,
    r0_offset: tl.int64,
    r1_offset: tl.int64,
    r2_offset: tl.int64,
    r5_offset: tl.int64,
    r5_stride: tl.int64,
    r5_page_bytes: tl.int64,
    packed_slot_bytes: tl.int64,
    ssm_int8_bytes: tl.int64,
    scale_fp32_bytes: tl.int64,
    conv_bytes: tl.int64,
    ple_base_ptr: tl.int64,
    ple_stride: tl.int64,
    ple_bytes: tl.int64,
    NUM_GDN_GROUPS: tl.constexpr,
    OP_STRIDE: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COPY_I32_BLOCK: tl.constexpr,
    HAS_PLE: tl.constexpr,
    PLE_R5_SLOTS: tl.constexpr,
):
    """Fused snapshot: FP32 GDN SSM -> value-axis INT8 + FP32 scale, BF16 conv, BF16 PLE."""
    op_idx = tl.program_id(0).to(tl.int64)
    layer_idx = tl.program_id(1).to(tl.int64)
    head_idx = tl.program_id(2).to(tl.int64)

    g = tl.load(layer_group_idx_ptr + layer_idx).to(tl.int64)
    s = tl.load(layer_slot_idx_ptr + layer_idx).to(tl.int64)

    op_base = op_idx * OP_STRIDE
    run_blk = tl.load(ops_ptr + op_base + g).to(tl.int64)
    ckpt_blk = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS + g).to(tl.int64)
    sub_slot = tl.load(ops_ptr + op_base + 2 * NUM_GDN_GROUPS).to(tl.int64)

    # All base pointers computed and cast ONCE outside loops (triton-ascend AxisInfo rule).
    slot_base = backing_ptr + s * slot_backing_size
    run_slot_base = slot_base + run_blk * state_stride
    run_ssm_head_addr = run_slot_base + r2_offset + head_idx * (D_V * D_K * 4)

    ckpt_base = slot_base + ckpt_blk * state_stride + r0_offset + sub_slot * packed_slot_bytes
    ckpt_q_head_addr = ckpt_base + head_idx * (D_V * D_K)
    ckpt_s_head_addr = ckpt_base + ssm_int8_bytes + head_idx * (D_V * 4)

    run_ssm_ptr = run_ssm_head_addr.to(tl.pointer_type(tl.float32))
    ckpt_q_ptr = ckpt_q_head_addr.to(tl.pointer_type(tl.int8))
    ckpt_s_ptr = ckpt_s_head_addr.to(tl.pointer_type(tl.float32))

    col_offs = tl.arange(0, D_K)
    row_tile_offs = tl.arange(0, ROW_TILE)
    for r in range(0, D_V, ROW_TILE):
        rows = r + row_tile_offs
        offs_2d = rows[:, None] * D_K + col_offs[None, :]
        x = tl.load(run_ssm_ptr + offs_2d)
        max_abs = tl.max(tl.abs(x), axis=1)
        scale = max_abs * (1.0 / 127.0)
        inv_scale = tl.where(scale > 0.0, 1.0 / scale, 0.0)
        q_f = x * inv_scale[:, None]
        q_f = tl.where(q_f >= 0.0, q_f + 0.5, q_f - 0.5)
        q_i32 = q_f.to(tl.int32)
        q_i32 = tl.maximum(tl.minimum(q_i32, 127), -127)
        tl.store(ckpt_q_ptr + offs_2d, q_i32.to(tl.int8))
        tl.store(ckpt_s_ptr + rows, scale)

    if head_idx == 0:
        run_conv_addr = run_slot_base + r1_offset
        ckpt_conv_addr = ckpt_base + ssm_int8_bytes + scale_fp32_bytes
        conv_src_ptr = run_conv_addr.to(tl.pointer_type(tl.int32))
        conv_dst_ptr = ckpt_conv_addr.to(tl.pointer_type(tl.int32))
        conv_i32 = conv_bytes // 4
        i32_offs = tl.arange(0, COPY_I32_BLOCK)
        for i in range(0, conv_i32, COPY_I32_BLOCK):
            mask = (i + i32_offs) < conv_i32
            data = tl.load(conv_src_ptr + i + i32_offs, mask=mask)
            tl.store(conv_dst_ptr + i + i32_offs, data, mask=mask)

        if HAS_PLE:
            if layer_idx == 0:
                run_b0 = tl.load(ops_ptr + op_base).to(tl.int64)
                ckpt_b0 = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS).to(tl.int64)
                ple_run_base = ple_base_ptr + run_b0 * ple_stride
                for k in tl.static_range(PLE_R5_SLOTS):
                    chunk_off = k * r5_page_bytes
                    chunk_bytes = tl.minimum(r5_page_bytes, ple_bytes - chunk_off)
                    if chunk_bytes > 0:
                        ple_src_ptr = (ple_run_base + chunk_off).to(tl.pointer_type(tl.int32))
                        ple_ckpt_addr = (
                            backing_ptr
                            + (sub_slot * PLE_R5_SLOTS + k) * slot_backing_size
                            + r5_offset
                            + ckpt_b0 * r5_stride
                        )
                        ple_dst_ptr = ple_ckpt_addr.to(tl.pointer_type(tl.int32))
                        chunk_i32 = chunk_bytes // 4
                        for i in range(0, chunk_i32, COPY_I32_BLOCK):
                            mask = (i + i32_offs) < chunk_i32
                            data = tl.load(ple_src_ptr + i + i32_offs, mask=mask)
                            tl.store(ple_dst_ptr + i + i32_offs, data, mask=mask)


@triton.jit
def statetier_dequantize_restore_kernel(
    ops_ptr,  # int32 [num_ops, OP_STRIDE]
    layer_group_idx_ptr,  # int32 [num_gdn_layers]
    layer_slot_idx_ptr,  # int32 [num_gdn_layers]
    backing_ptr: tl.int64,
    slot_backing_size: tl.int64,
    state_stride: tl.int64,
    r0_offset: tl.int64,
    r1_offset: tl.int64,
    r2_offset: tl.int64,
    r5_offset: tl.int64,
    r5_stride: tl.int64,
    r5_page_bytes: tl.int64,
    packed_slot_bytes: tl.int64,
    ssm_int8_bytes: tl.int64,
    scale_fp32_bytes: tl.int64,
    conv_bytes: tl.int64,
    ple_base_ptr: tl.int64,
    ple_stride: tl.int64,
    ple_bytes: tl.int64,
    NUM_GDN_GROUPS: tl.constexpr,
    OP_STRIDE: tl.constexpr,
    D_V: tl.constexpr,
    D_K: tl.constexpr,
    ROW_TILE: tl.constexpr,
    COPY_I32_BLOCK: tl.constexpr,
    HAS_PLE: tl.constexpr,
    PLE_R5_SLOTS: tl.constexpr,
):
    """Fused restore: value-axis INT8 + FP32 scale -> exact FP32 GDN SSM, BF16 conv, BF16 PLE."""
    op_idx = tl.program_id(0).to(tl.int64)
    layer_idx = tl.program_id(1).to(tl.int64)
    head_idx = tl.program_id(2).to(tl.int64)

    g = tl.load(layer_group_idx_ptr + layer_idx).to(tl.int64)
    s = tl.load(layer_slot_idx_ptr + layer_idx).to(tl.int64)

    op_base = op_idx * OP_STRIDE
    run_blk = tl.load(ops_ptr + op_base + g).to(tl.int64)
    ckpt_blk = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS + g).to(tl.int64)
    sub_slot = tl.load(ops_ptr + op_base + 2 * NUM_GDN_GROUPS).to(tl.int64)

    slot_base = backing_ptr + s * slot_backing_size
    run_slot_base = slot_base + run_blk * state_stride
    run_ssm_head_addr = run_slot_base + r2_offset + head_idx * (D_V * D_K * 4)

    ckpt_base = slot_base + ckpt_blk * state_stride + r0_offset + sub_slot * packed_slot_bytes
    ckpt_q_head_addr = ckpt_base + head_idx * (D_V * D_K)
    ckpt_s_head_addr = ckpt_base + ssm_int8_bytes + head_idx * (D_V * 4)

    run_ssm_ptr = run_ssm_head_addr.to(tl.pointer_type(tl.float32))
    ckpt_q_ptr = ckpt_q_head_addr.to(tl.pointer_type(tl.int8))
    ckpt_s_ptr = ckpt_s_head_addr.to(tl.pointer_type(tl.float32))

    col_offs = tl.arange(0, D_K)
    row_tile_offs = tl.arange(0, ROW_TILE)
    for r in range(0, D_V, ROW_TILE):
        rows = r + row_tile_offs
        offs_2d = rows[:, None] * D_K + col_offs[None, :]
        q = tl.load(ckpt_q_ptr + offs_2d).to(tl.float32)
        scale = tl.load(ckpt_s_ptr + rows)
        x = q * scale[:, None]
        tl.store(run_ssm_ptr + offs_2d, x)

    if head_idx == 0:
        run_conv_addr = run_slot_base + r1_offset
        ckpt_conv_addr = ckpt_base + ssm_int8_bytes + scale_fp32_bytes
        conv_src_ptr = ckpt_conv_addr.to(tl.pointer_type(tl.int32))
        conv_dst_ptr = run_conv_addr.to(tl.pointer_type(tl.int32))
        conv_i32 = conv_bytes // 4
        i32_offs = tl.arange(0, COPY_I32_BLOCK)
        for i in range(0, conv_i32, COPY_I32_BLOCK):
            mask = (i + i32_offs) < conv_i32
            data = tl.load(conv_src_ptr + i + i32_offs, mask=mask)
            tl.store(conv_dst_ptr + i + i32_offs, data, mask=mask)

        if HAS_PLE:
            if layer_idx == 0:
                run_b0 = tl.load(ops_ptr + op_base).to(tl.int64)
                ckpt_b0 = tl.load(ops_ptr + op_base + NUM_GDN_GROUPS).to(tl.int64)
                ple_run_base = ple_base_ptr + run_b0 * ple_stride
                for k in tl.static_range(PLE_R5_SLOTS):
                    chunk_off = k * r5_page_bytes
                    chunk_bytes = tl.minimum(r5_page_bytes, ple_bytes - chunk_off)
                    if chunk_bytes > 0:
                        ple_ckpt_addr = (
                            backing_ptr
                            + (sub_slot * PLE_R5_SLOTS + k) * slot_backing_size
                            + r5_offset
                            + ckpt_b0 * r5_stride
                        )
                        ple_src_ptr = ple_ckpt_addr.to(tl.pointer_type(tl.int32))
                        ple_dst_ptr = (ple_run_base + chunk_off).to(tl.pointer_type(tl.int32))
                        chunk_i32 = chunk_bytes // 4
                        for i in range(0, chunk_i32, COPY_I32_BLOCK):
                            mask = (i + i32_offs) < chunk_i32
                            data = tl.load(ple_src_ptr + i + i32_offs, mask=mask)
                            tl.store(ple_dst_ptr + i + i32_offs, data, mask=mask)


def compute_statetier_slab_capacity(kv_cache_config: KVCacheConfig) -> int | None:
    """Compute exact INT8 checkpoint packing factor per slab for a Qwen4 config.

    Supports both vLLM ``v0.34.0`` (``group.kv_cache_spec``) and vLLM ``main``
    (``group.kv_cache_specs``) via ``get_group_layer_layouts``.
    """
    gdn_spec: MambaSpec | None = None
    ple_spec: MambaSpec | None = None
    for group in kv_cache_config.kv_cache_groups:
        for spec in get_group_layer_layouts(group).values():
            if isinstance(spec, MambaSpec):
                if len(spec.shapes) == 2 and gdn_spec is None:
                    gdn_spec = spec
                elif len(spec.shapes) == 1 and ple_spec is None:
                    ple_spec = spec

    if gdn_spec is None:
        return None
    conv_shape, ssm_shape = gdn_spec.shapes
    conv_dtype, ssm_dtype = gdn_spec.dtypes
    if len(ssm_shape) != 3 or ssm_dtype != torch.float32:
        return None

    h_v, d_v, d_k = ssm_shape
    ssm_int8_bytes = h_v * d_v * d_k
    scale_fp32_bytes = h_v * d_v * 4
    conv_bytes = math.prod(conv_shape) * get_dtype_size(conv_dtype)
    packed_slot_bytes = round_up(ssm_int8_bytes + scale_fp32_bytes + conv_bytes, 64)

    # Derive shared r0 page size and r5 (compressed_key_cache) slot count/page size
    # directly from KVCacheTensors (present on both planner & scheduler configs).
    r0_bytes = gdn_spec.page_size_bytes
    r5_bytes = 0
    r5_slot_count = 0
    for tensor in kv_cache_config.kv_cache_tensors:
        if tensor.layers and tensor.layers[0].endswith(".attn") and tensor.block_stride:
            r0_bytes = max(r0_bytes, int(tensor.block_stride))
        if tensor.layers and tensor.layers[0].endswith(".compressed_key_cache") and tensor.block_stride:
            r5_bytes = int(tensor.block_stride)
            r5_slot_count = len(tensor.layers)

    cap = r0_bytes // packed_slot_bytes
    if cap < 1:
        return None

    if ple_spec is not None and r5_bytes > 0 and r5_slot_count > 0:
        ple_bytes = math.prod(ple_spec.shapes[0]) * get_dtype_size(ple_spec.dtypes[0])
        ple_r5_slots = (ple_bytes + r5_bytes - 1) // r5_bytes
        if cap * ple_r5_slots > r5_slot_count:
            return None
    return cap


class StateTierWorkerContext:
    """Worker-side NPU context for executing StateTier snapshot & restore ops."""

    def __init__(
        self,
        kv_cache_config: KVCacheConfig,
        static_forward_context: dict[str, Any],
        device: torch.device,
    ) -> None:
        """Bind physical backing pointers and preallocate pinned op staging rings."""
        self.device = device
        self.enabled = False

        layout = build_qwen4_kv_cache_layout(
            kv_cache_config.kv_cache_groups,
            kv_cache_config.num_blocks,
        )
        if layout is None:
            return

        gdn_owners = [o for o in layout.owners if o.role == GDN]
        if not gdn_owners:
            return

        gdn_group_ids = sorted({o.group_id for o in gdn_owners})
        gid_to_idx = {gid: i for i, gid in enumerate(gdn_group_ids)}
        self.num_gdn_groups = len(gdn_group_ids)
        self.op_stride = 2 * self.num_gdn_groups + 1

        # Extract exact backing pointer and verify every GDN owner matches layout.
        first_owner = gdn_owners[0]
        first_layer = static_forward_context[first_owner.layer_name]
        first_conv, first_ssm = first_layer.kv_cache[0], first_layer.kv_cache[1]
        assert first_ssm.dtype == torch.float32 and first_ssm.ndim == 4, (
            f"Unexpected GDN SSM tensor: shape={first_ssm.shape}, dtype={first_ssm.dtype}"
        )
        _, self.num_v_heads, self.d_v, self.d_k = first_ssm.shape
        assert self.d_v % 16 == 0 and self.d_k in (64, 128, 256), f"Unsupported GDN dims D_v={self.d_v}, D_k={self.d_k}"

        r0 = layout.region("r0")
        r1 = layout.region("r1")
        r2 = layout.region("r2")
        r5 = layout.region("r5")

        self.slot_backing_size = int(layout.slot_backing_size)
        self.state_stride = int(r0.block_stride)
        self.r0_offset = int(r0.offset)
        self.r1_offset = int(r1.offset)
        self.r2_offset = int(r2.offset)
        self.r5_offset = int(r5.offset)
        self.r5_stride = int(r5.block_stride)
        self.r5_page_bytes = int(r5.page_size_bytes)

        # Recover base address of shared slab backing from first GDN layer's r1 view.
        self.backing_ptr = int(first_conv.data_ptr()) - first_owner.slot * self.slot_backing_size - self.r1_offset

        layer_group_idx: list[int] = []
        layer_slot_idx: list[int] = []
        for owner in gdn_owners:
            layer = static_forward_context[owner.layer_name]
            conv_t, ssm_t = layer.kv_cache[0], layer.kv_cache[1]
            expected_conv = self.backing_ptr + owner.slot * self.slot_backing_size + self.r1_offset
            expected_ssm = self.backing_ptr + owner.slot * self.slot_backing_size + self.r2_offset
            assert int(conv_t.data_ptr()) == expected_conv, (
                f"GDN conv ptr mismatch for {owner.layer_name}: {int(conv_t.data_ptr())} != {expected_conv}"
            )
            assert int(ssm_t.data_ptr()) == expected_ssm, (
                f"GDN ssm ptr mismatch for {owner.layer_name}: {int(ssm_t.data_ptr())} != {expected_ssm}"
            )
            assert conv_t.stride(0) * conv_t.element_size() == self.state_stride
            assert ssm_t.stride(0) * ssm_t.element_size() == self.state_stride
            layer_group_idx.append(gid_to_idx[owner.group_id])
            layer_slot_idx.append(owner.slot)

        self.num_gdn_layers = len(gdn_owners)
        self.layer_group_idx = torch.tensor(layer_group_idx, dtype=torch.int32, device=device)
        self.layer_slot_idx = torch.tensor(layer_slot_idx, dtype=torch.int32, device=device)

        self.ssm_int8_bytes = self.num_v_heads * self.d_v * self.d_k
        self.scale_fp32_bytes = self.num_v_heads * self.d_v * 4
        self.conv_bytes = int(first_conv[0].numel() * first_conv.element_size())
        assert self.conv_bytes % 4 == 0
        self.packed_slot_bytes = round_up(self.ssm_int8_bytes + self.scale_fp32_bytes + self.conv_bytes, 64)
        self.slab_capacity = int(r0.page_size_bytes) // self.packed_slot_bytes
        assert self.slab_capacity >= 1

        # Optional PLE private bank (packed across ple_r5_slots of r5 on ckpt_b0)
        ple_owners = [o for o in layout.owners if o.role == PLE]
        if ple_owners:
            assert len(ple_owners) == 1, f"Expected <=1 PLE layer, got {len(ple_owners)}"
            ple_layer = static_forward_context[ple_owners[0].layer_name]
            ple_t = ple_layer.kv_cache[0]
            self.has_ple = True
            self.ple_base_ptr = int(ple_t.data_ptr())
            self.ple_stride = int(ple_t.stride(0) * ple_t.element_size())
            self.ple_bytes = int(ple_t[0].numel() * ple_t.element_size())
            self.ple_r5_slots = (self.ple_bytes + self.r5_page_bytes - 1) // self.r5_page_bytes
            assert self.ple_bytes % 4 == 0 and self.r5_page_bytes % 4 == 0
            assert self.slab_capacity * self.ple_r5_slots <= layout.slot_count, (
                f"PLE needs {self.slab_capacity}*{self.ple_r5_slots} r5 slots > {layout.slot_count}"
            )
        else:
            self.has_ple = False
            self.ple_base_ptr = 0
            self.ple_stride = 0
            self.ple_bytes = 0
            self.ple_r5_slots = 1

        # Reusable 8-slot ring of pinned host/device op buffers so async DMA
        # between restore/snapshot and pipelined steps can never alias/overwrite.
        self._ring_size = 8
        self._ring_idx = 0
        self._buf_cap = 128
        self._ops_cpu_ring = [
            torch.empty((self._buf_cap, self.op_stride), dtype=torch.int32, pin_memory=True)
            for _ in range(self._ring_size)
        ]
        self._ops_npu_ring = [
            torch.empty((self._buf_cap, self.op_stride), dtype=torch.int32, device=device)
            for _ in range(self._ring_size)
        ]

        self.enabled = True
        logger.info(
            "StateTierWorkerContext ready: %d GDN layers (%d groups x %d slots), "
            "SSM=(%d,%d,%d), conv=%dB, packed=%dB (%d:1 in %dB r0), PLE=%s (%dB in r5)",
            self.num_gdn_layers,
            self.num_gdn_groups,
            layout.slot_count,
            self.num_v_heads,
            self.d_v,
            self.d_k,
            self.conv_bytes,
            self.packed_slot_bytes,
            self.slab_capacity,
            r0.page_size_bytes,
            self.has_ple,
            self.ple_bytes,
        )

    def _stage_ops(self, ops: list[tuple[int, ...]]) -> torch.Tensor:
        n = len(ops)
        slot = self._ring_idx
        self._ring_idx = (slot + 1) % self._ring_size
        if n > self._buf_cap:
            self._buf_cap = max(n, self._buf_cap * 2)
            self._ops_cpu_ring = [
                torch.empty((self._buf_cap, self.op_stride), dtype=torch.int32, pin_memory=True)
                for _ in range(self._ring_size)
            ]
            self._ops_npu_ring = [
                torch.empty((self._buf_cap, self.op_stride), dtype=torch.int32, device=self.device)
                for _ in range(self._ring_size)
            ]
        cpu_view = self._ops_cpu_ring[slot][:n]
        cpu_view.copy_(torch.tensor(ops, dtype=torch.int32))
        npu_view = self._ops_npu_ring[slot][:n]
        npu_view.copy_(cpu_view, non_blocking=True)
        return npu_view

    def run_snapshots(self, ops: list[tuple[int, ...]]) -> None:
        """Quantize running FP32 states into 4:1 packed INT8 resting checkpoints."""
        if not self.enabled or not ops:
            return
        ops_npu = self._stage_ops(ops)
        grid = (len(ops), self.num_gdn_layers, self.num_v_heads)
        statetier_quantize_snapshot_kernel[grid](
            ops_npu,
            self.layer_group_idx,
            self.layer_slot_idx,
            self.backing_ptr,
            self.slot_backing_size,
            self.state_stride,
            self.r0_offset,
            self.r1_offset,
            self.r2_offset,
            self.r5_offset,
            self.r5_stride,
            self.r5_page_bytes,
            self.packed_slot_bytes,
            self.ssm_int8_bytes,
            self.scale_fp32_bytes,
            self.conv_bytes,
            self.ple_base_ptr,
            self.ple_stride,
            self.ple_bytes,
            NUM_GDN_GROUPS=self.num_gdn_groups,
            OP_STRIDE=self.op_stride,
            D_V=self.d_v,
            D_K=self.d_k,
            ROW_TILE=16,
            COPY_I32_BLOCK=512,
            HAS_PLE=self.has_ple,
            PLE_R5_SLOTS=self.ple_r5_slots,
        )

    def run_restores(self, ops: list[tuple[int, ...]]) -> None:
        """Dequantize 4:1 packed INT8 resting checkpoints into exact FP32 running slots."""
        if not self.enabled or not ops:
            return
        ops_npu = self._stage_ops(ops)
        grid = (len(ops), self.num_gdn_layers, self.num_v_heads)
        statetier_dequantize_restore_kernel[grid](
            ops_npu,
            self.layer_group_idx,
            self.layer_slot_idx,
            self.backing_ptr,
            self.slot_backing_size,
            self.state_stride,
            self.r0_offset,
            self.r1_offset,
            self.r2_offset,
            self.r5_offset,
            self.r5_stride,
            self.r5_page_bytes,
            self.packed_slot_bytes,
            self.ssm_int8_bytes,
            self.scale_fp32_bytes,
            self.conv_bytes,
            self.ple_base_ptr,
            self.ple_stride,
            self.ple_bytes,
            NUM_GDN_GROUPS=self.num_gdn_groups,
            OP_STRIDE=self.op_stride,
            D_V=self.d_v,
            D_K=self.d_k,
            ROW_TILE=16,
            COPY_I32_BLOCK=512,
            HAS_PLE=self.has_ple,
            PLE_R5_SLOTS=self.ple_r5_slots,
        )
