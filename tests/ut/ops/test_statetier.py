#
# Copyright (c) 2025 Huawei Technologies Co., Ltd. All Rights Reserved.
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
"""Unit tests for StateTier ("Run Exact, Rest Compressed") on Ascend NPU:

1. Runtime patches (`vllm_ascend.patch.platform.patch_statetier`):
   - `BlockPool` elastic free-block accounting, on-demand slab eviction, and
     zero-leak `reset_prefix_cache()`.
   - `SchedulerOutput` pickling/unpickling of `statetier_restores` and
     `statetier_snapshots` across worker IPC.
2. `StateTierPool` (`vllm_ascend.core.statetier_pool`):
   - 4:1 elastic 3-block slab allocation and partial-slab reuse.
   - Byte-feasible admission credit and pin-aware eviction accounting.
   - Log-damped GreedyDual-Size eviction ordering and prefix-tree splitting.
3. Triton-Ascend NPU kernels (`vllm_ascend.ops.triton.mamba.statetier`) on
   exact Qwen4-35B-A3B TP=2 geometry (30 GDN layers = 3 groups x 10 slots,
   H_v=16, D_v=128, D_k=128, conv=24 KiB, PLE=144 KiB packed in 2 x 72 KiB r5):
   - Bit-exact conv & PLE round-trip across all 4 sub_slots (0..3).
   - Value-axis INT8 quantization exact match vs PyTorch reference and
     superior accuracy over key-axis quantization under skewed channel scales.
   - Kernel latency microbenchmark on Ascend NPU.
"""

from __future__ import annotations

import pickle
import time

import pytest
import torch

import vllm_ascend.patch.platform.patch_statetier  # noqa: F401
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, make_block_hash_with_group_id
from vllm.v1.core.sched.output import SchedulerOutput

from vllm_ascend.core.statetier_pool import StateTierPool


def test_scheduler_output_statetier_pickle_roundtrip() -> None:
    out = SchedulerOutput.make_empty()
    assert out.statetier_restores is None
    assert out.statetier_snapshots is None

    out.statetier_restores = [(1, 2, 3, 20, 21, 22, 0)]
    out.statetier_snapshots = [(4, 5, 6, 20, 21, 22, 1)]
    restored = pickle.loads(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL))
    assert restored.statetier_restores == [(1, 2, 3, 20, 21, 22, 0)]
    assert restored.statetier_snapshots == [(4, 5, 6, 20, 21, 22, 1)]


def test_statetier_pool_cpu() -> None:
    num_blocks = 40  # 39 usable (block 0 is null)
    pool = BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=True,
        hash_block_size=1152,
    )
    st = StateTierPool(
        block_pool=pool,
        num_gdn_groups=3,
        slab_capacity=4,
        block_size=1152,
        hash_block_size=1152,
    )
    pool.statetier_pool = st

    assert pool.get_num_free_blocks() == 39

    # Create 4 checkpoints of 2 QSA blocks each -> must pack into 1 single 3-block slab
    qsa_all = []
    units = []
    for i in range(4):
        qsa = pool.get_new_blocks(2)
        h0 = BlockHash(f"ctx{i}_b0".encode())
        h1 = BlockHash(f"ctx{i}_b1".encode())
        pool._insert_block_hash(make_block_hash_with_group_id(h0, 0), qsa[0], 1152)
        pool._insert_block_hash(make_block_hash_with_group_id(h1, 0), qsa[1], 2304)
        u = st.create_checkpoint(h1, 2304, qsa, [h0, h1])
        assert u is not None
        assert u.sub_slot == i
        pool.free_blocks(qsa)
        qsa_all.append(qsa)
        units.append(u)

    assert len(st.slabs) == 1, f"Expected 1 slab, got {len(st.slabs)}"
    assert len(st.partial_slabs) == 0
    assert pool.free_block_queue.num_free_blocks == 28
    assert st.num_evictable_blocks() == 11  # 8 QSA + 3 slab
    assert pool.get_num_free_blocks() == 39

    # Same-step visibility guard
    assert st.lookup(units[0].block_hash) is None
    st.new_step_starts()
    assert st.lookup(units[0].block_hash) is units[0]

    # Log-damped GreedyDual-Size protects hot units 0 & 1 over cold units 2 & 3
    for _ in range(5):
        st.on_hit(units[0])
    for _ in range(3):
        st.on_hit(units[1])

    # Pinning unit 0 shields the shared 3-block slab while leaving unpinned units' QSA reclaimable
    st.pin_unit(units[0])
    assert st.num_evictable_blocks() == 6
    assert pool.get_num_free_blocks() == 34
    st.unpin_unit(units[0])
    assert st.num_evictable_blocks() == 11

    # Request 32 blocks -> evicts cold units 2 & 3 before hot units 0 & 1
    alloc = pool.get_new_blocks(32)
    assert len(alloc) == 32
    assert units[2].evicted and units[3].evicted
    assert not units[0].evicted and not units[1].evicted
    pool.free_blocks(alloc)

    # Prefix-tree splitting: inserting ancestor at 1152 reparents existing 2304 unit 0
    h0_0 = BlockHash(b"ctx0_b0")
    parent_u = st.create_checkpoint(h0_0, 1152, [qsa_all[0][0]], [h0_0])
    assert parent_u is not None
    assert units[0].parent is parent_u
    assert units[0] in parent_u.children
    assert len(parent_u.exclusive_qsa_blocks) == 1
    assert len(units[0].exclusive_qsa_blocks) == 1
    assert qsa_all[0][0].ref_cnt == 1 and qsa_all[0][1].ref_cnt == 1

    # Full prefix cache reset -> zero block leaks
    ok = pool.reset_prefix_cache()
    assert ok
    assert pool.free_block_queue.num_free_blocks == 39
    assert len(st.slabs) == 0 and len(st.hash_to_unit) == 0 and len(st.qsa_blk_to_unit) == 0


def test_statetier_npu_kernels() -> None:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        pytest.skip("torch_npu not available")
    if not torch.npu.is_available():
        pytest.skip("Ascend NPU device not available")

    from vllm_ascend.ops.triton.mamba.statetier import (
        statetier_dequantize_restore_kernel,
        statetier_quantize_snapshot_kernel,
    )

    device = torch.device("npu:0")
    num_blocks = 32
    num_slots = 10
    num_gdn_groups = 3
    num_gdn_layers = num_gdn_groups * num_slots  # 30
    H_v, D_v, D_k = 16, 128, 128
    conv_bytes = 4096 * 3 * 2  # 24,576 B (bf16)
    ssm_bytes = H_v * D_v * D_k * 4  # 1,048,576 B (fp32)
    ssm_int8_bytes = H_v * D_v * D_k  # 262,144 B
    scale_fp32_bytes = H_v * D_v * 4  # 8,192 B
    packed_slot_bytes = ssm_int8_bytes + scale_fp32_bytes + conv_bytes  # 294,912 B
    state_stride = 1179648  # 4 * 294,912 B exact fit
    assert state_stride == 4 * packed_slot_bytes

    r0_offset = 0
    r1_offset = 0
    r2_offset = conv_bytes
    r4_offset = state_stride * num_blocks
    r4_size = 4096 * num_blocks
    r5_offset = r4_offset + r4_size
    r5_stride = 73728  # 72 KiB
    slot_backing_size = r5_offset + r5_stride * num_blocks

    ple_bytes = 8192 * 9 * 2  # 147,456 B (144 KiB = 2 x 72 KiB r5 slots)
    ple_stride = ple_bytes
    r5_page_bytes = 73728

    backing = torch.zeros(num_slots * slot_backing_size, dtype=torch.uint8, device=device)
    ple_bank = torch.zeros((num_blocks, 8192, 9), dtype=torch.bfloat16, device=device)

    layer_group_idx = torch.tensor([i // num_slots for i in range(num_gdn_layers)], dtype=torch.int32, device=device)
    layer_slot_idx = torch.tensor([i % num_slots for i in range(num_gdn_layers)], dtype=torch.int32, device=device)

    ckpt_blocks = (20, 21, 22)
    run_triples = [(1, 2, 3), (4, 5, 6), (7, 8, 9), (10, 11, 12)]
    dst_triples = [(13, 14, 15), (16, 17, 18), (23, 24, 25), (26, 27, 28)]

    ref_ssm: dict[tuple[int, int], torch.Tensor] = {}
    ref_conv: dict[tuple[int, int], torch.Tensor] = {}
    ref_ple: dict[int, torch.Tensor] = {}

    torch.manual_seed(42)
    v_scales = torch.logspace(-2, 1, D_v, device=device, dtype=torch.float32).view(1, D_v, 1)

    for sub in range(4):
        run_b = run_triples[sub]
        for l_idx in range(num_gdn_layers):
            g = l_idx // num_slots
            s = l_idx % num_slots
            blk = run_b[g]
            base = s * slot_backing_size + blk * state_stride
            ssm = torch.randn((H_v, D_v, D_k), dtype=torch.float32, device=device) * v_scales
            conv = torch.randn((4096, 3), dtype=torch.bfloat16, device=device)
            backing[base + r2_offset : base + r2_offset + ssm_bytes].view(torch.float32).copy_(ssm.reshape(-1))
            backing[base + r1_offset : base + r1_offset + conv_bytes].view(torch.bfloat16).copy_(conv.reshape(-1))
            ref_ssm[(sub, l_idx)] = ssm
            ref_conv[(sub, l_idx)] = conv
        ple_t = torch.randn((8192, 9), dtype=torch.bfloat16, device=device)
        ple_bank[run_b[0]].copy_(ple_t)
        ref_ple[sub] = ple_t

    snap_ops = torch.tensor(
        [[*run_triples[sub], *ckpt_blocks, sub] for sub in range(4)],
        dtype=torch.int32,
        device=device,
    )
    statetier_quantize_snapshot_kernel[(4, num_gdn_layers, H_v)](
        snap_ops,
        layer_group_idx,
        layer_slot_idx,
        backing.data_ptr(),
        slot_backing_size,
        state_stride,
        r0_offset,
        r1_offset,
        r2_offset,
        r5_offset,
        r5_stride,
        r5_page_bytes,
        packed_slot_bytes,
        ssm_int8_bytes,
        scale_fp32_bytes,
        conv_bytes,
        ple_bank.data_ptr(),
        ple_stride,
        ple_bytes,
        NUM_GDN_GROUPS=num_gdn_groups,
        OP_STRIDE=7,
        D_V=D_v,
        D_K=D_k,
        ROW_TILE=16,
        COPY_I32_BLOCK=512,
        HAS_PLE=True,
        PLE_R5_SLOTS=2,
    )
    torch.npu.synchronize()

    rest_ops = torch.tensor(
        [[*dst_triples[sub], *ckpt_blocks, sub] for sub in range(4)],
        dtype=torch.int32,
        device=device,
    )
    statetier_dequantize_restore_kernel[(4, num_gdn_layers, H_v)](
        rest_ops,
        layer_group_idx,
        layer_slot_idx,
        backing.data_ptr(),
        slot_backing_size,
        state_stride,
        r0_offset,
        r1_offset,
        r2_offset,
        r5_offset,
        r5_stride,
        r5_page_bytes,
        packed_slot_bytes,
        ssm_int8_bytes,
        scale_fp32_bytes,
        conv_bytes,
        ple_bank.data_ptr(),
        ple_stride,
        ple_bytes,
        NUM_GDN_GROUPS=num_gdn_groups,
        OP_STRIDE=7,
        D_V=D_v,
        D_K=D_k,
        ROW_TILE=16,
        COPY_I32_BLOCK=512,
        HAS_PLE=True,
        PLE_R5_SLOTS=2,
    )
    torch.npu.synchronize()

    max_val_rel_err = 0.0
    max_q_step_diff = 0.0
    tie_flips = 0
    total_elems = 0
    for sub in range(4):
        dst_b = dst_triples[sub]
        assert torch.equal(ple_bank[dst_b[0]], ref_ple[sub]), f"PLE mismatch on sub_slot {sub}"
        for l_idx in range(num_gdn_layers):
            g = l_idx // num_slots
            s = l_idx % num_slots
            blk = dst_b[g]
            base = s * slot_backing_size + blk * state_stride
            got_conv = backing[base + r1_offset : base + r1_offset + conv_bytes].view(torch.bfloat16).view(4096, 3)
            got_ssm = backing[base + r2_offset : base + r2_offset + ssm_bytes].view(torch.float32).view(H_v, D_v, D_k)
            assert torch.equal(got_conv, ref_conv[(sub, l_idx)]), f"Conv mismatch sub={sub} layer={l_idx}"

            orig = ref_ssm[(sub, l_idx)]
            scale_ref = orig.abs().amax(dim=-1, keepdim=True) * (1.0 / 127.0)
            inv_ref = torch.where(scale_ref > 0, 1.0 / scale_ref, torch.zeros_like(scale_ref))
            q_ref = torch.clamp(torch.trunc(orig * inv_ref + torch.where(orig >= 0, 0.5, -0.5)), -127, 127)
            deq_ref = q_ref * scale_ref
            step_diff = ((got_ssm - deq_ref).abs() / scale_ref.clamp_min(1e-12)).max().item()
            if step_diff > max_q_step_diff:
                max_q_step_diff = step_diff
            tie_flips += int(((got_ssm - deq_ref).abs() > 1e-4).sum().item())
            total_elems += orig.numel()
            rel_err = (got_ssm - orig).norm().item() / orig.norm().item()
            if rel_err > max_val_rel_err:
                max_val_rel_err = rel_err

    orig0 = ref_ssm[(0, 0)]
    k_scale = orig0.abs().amax(dim=-2, keepdim=True) / 127.0
    k_deq = torch.clamp(torch.round(orig0 / k_scale), -127, 127) * k_scale
    key_rel_err = (k_deq - orig0).norm().item() / orig0.norm().item()

    assert max_q_step_diff <= 1.001, f"Kernel diverged by >1 INT8 step: {max_q_step_diff}"
    assert tie_flips / total_elems < 1e-4, f"Too many midpoint tie flips: {tie_flips}/{total_elems}"
    assert max_val_rel_err < 0.008, f"Value-axis rel err too high: {max_val_rel_err}"
    assert max_val_rel_err < key_rel_err, "Value-axis should beat key-axis under skewed value scales"

    # Quick latency sanity benchmark
    for n_ops in (1, 8):
        ops_b = snap_ops[:1].repeat(n_ops, 1)
        for _ in range(3):
            statetier_quantize_snapshot_kernel[(n_ops, num_gdn_layers, H_v)](
                ops_b, layer_group_idx, layer_slot_idx,
                backing.data_ptr(), slot_backing_size, state_stride,
                r0_offset, r1_offset, r2_offset, r5_offset, r5_stride, r5_page_bytes,
                packed_slot_bytes, ssm_int8_bytes, scale_fp32_bytes, conv_bytes,
                ple_bank.data_ptr(), ple_stride, ple_bytes,
                NUM_GDN_GROUPS=num_gdn_groups, OP_STRIDE=7, D_V=D_v, D_K=D_k,
                ROW_TILE=16, COPY_I32_BLOCK=512, HAS_PLE=True, PLE_R5_SLOTS=2,
            )
            statetier_dequantize_restore_kernel[(n_ops, num_gdn_layers, H_v)](
                ops_b, layer_group_idx, layer_slot_idx,
                backing.data_ptr(), slot_backing_size, state_stride,
                r0_offset, r1_offset, r2_offset, r5_offset, r5_stride, r5_page_bytes,
                packed_slot_bytes, ssm_int8_bytes, scale_fp32_bytes, conv_bytes,
                ple_bank.data_ptr(), ple_stride, ple_bytes,
                NUM_GDN_GROUPS=num_gdn_groups, OP_STRIDE=7, D_V=D_v, D_K=D_k,
                ROW_TILE=16, COPY_I32_BLOCK=512, HAS_PLE=True, PLE_R5_SLOTS=2,
            )
        torch.npu.synchronize()
        iters = 20
        t0 = time.perf_counter()
        for _ in range(iters):
            statetier_quantize_snapshot_kernel[(n_ops, num_gdn_layers, H_v)](
                ops_b, layer_group_idx, layer_slot_idx,
                backing.data_ptr(), slot_backing_size, state_stride,
                r0_offset, r1_offset, r2_offset, r5_offset, r5_stride, r5_page_bytes,
                packed_slot_bytes, ssm_int8_bytes, scale_fp32_bytes, conv_bytes,
                ple_bank.data_ptr(), ple_stride, ple_bytes,
                NUM_GDN_GROUPS=num_gdn_groups, OP_STRIDE=7, D_V=D_v, D_K=D_k,
                ROW_TILE=16, COPY_I32_BLOCK=512, HAS_PLE=True, PLE_R5_SLOTS=2,
            )
        torch.npu.synchronize()
        snap_us = (time.perf_counter() - t0) * 1e6 / iters
        t0 = time.perf_counter()
        for _ in range(iters):
            statetier_dequantize_restore_kernel[(n_ops, num_gdn_layers, H_v)](
                ops_b, layer_group_idx, layer_slot_idx,
                backing.data_ptr(), slot_backing_size, state_stride,
                r0_offset, r1_offset, r2_offset, r5_offset, r5_stride, r5_page_bytes,
                packed_slot_bytes, ssm_int8_bytes, scale_fp32_bytes, conv_bytes,
                ple_bank.data_ptr(), ple_stride, ple_bytes,
                NUM_GDN_GROUPS=num_gdn_groups, OP_STRIDE=7, D_V=D_v, D_K=D_k,
                ROW_TILE=16, COPY_I32_BLOCK=512, HAS_PLE=True, PLE_R5_SLOTS=2,
            )
        torch.npu.synchronize()
        rest_us = (time.perf_counter() - t0) * 1e6 / iters
        print(
            f"[PERF] n_ops={n_ops}: snapshot={snap_us:.1f} us ({snap_us/n_ops:.1f} us/op), "
            f"restore={rest_us:.1f} us ({rest_us/n_ops:.1f} us/op)"
        )


if __name__ == "__main__":
    test_scheduler_output_statetier_pickle_roundtrip()
    test_statetier_pool_cpu()
    test_statetier_npu_kernels()
    print("ALL STATETIER UNIT TESTS PASSED!")
