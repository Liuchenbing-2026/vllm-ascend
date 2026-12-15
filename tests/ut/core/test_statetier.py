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
"""Unit tests for StateTier ("Run Exact, Rest Compressed") configuration & kernels."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import torch
from pydantic import ValidationError
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.kv_cache_interface import MambaSpec

import vllm_ascend.ascend_config as ascend_config_mod
import vllm_ascend.patch.platform.patch_statetier  # noqa: F401
from vllm_ascend.ascend_config import StateTierConfig, is_statetier_enabled
from vllm_ascend.core.statetier_pool import (
    StateTierGDNManager,
    StateTierPLEManager,
    StateTierPool,
)
from vllm_ascend.ops.triton.mamba.statetier import (
    _INITIAL_OP_CAP,
    StateTierBackingLayout,
    StateTierWorkerContext,
    compute_statetier_slab_capacity,
)
from vllm_ascend.patch.platform.patch_statetier import _StateTierCoordinatorMixin
from vllm_ascend.utils import get_mamba_cache_mode


def _make_hash(tag: str) -> BlockHash:
    return BlockHash(tag.encode("utf-8").ljust(32, b"\x00")[:32])


def _make_block_pool(num_blocks: int = 40, block_size: int = 128) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=False,
    )


def _alloc_qsa_blocks(bp: BlockPool, count: int) -> list[KVCacheBlock]:
    return bp.get_new_blocks(count)


def test_statetier_config_validation_and_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """StateTierConfig validates typed fields and rejects unknown keys."""
    assert StateTierConfig().enabled is False
    assert StateTierConfig(enabled=True).enabled is True

    with pytest.raises(ValidationError):
        StateTierConfig(unknown_key=1)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        StateTierConfig(enabled="not-a-bool")  # type: ignore[arg-type]

    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    assert is_statetier_enabled(None) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config=None)) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": False}})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": True}})) is True

    fake_global = SimpleNamespace(statetier_config=StateTierConfig(enabled=True))
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", fake_global)
    monkeypatch.setattr(ascend_config_mod, "_is_ascend_config_initialized", lambda cfg: cfg is fake_global)
    assert is_statetier_enabled(None) is True


@pytest.mark.parametrize(
    ("num_v_heads", "conv_dim", "r0_stride"),
    [
        (16, 4096, 1_179_648),  # TP=2 (Atlas A2): 4 * 294,912 B == 1,179,648 B
        (32, 8192, 2_359_296),  # TP=1 (Ascend A5): 4 * 589,824 B == 2,359,296 B
    ],
)
def test_compute_statetier_slab_capacity_exact_4to1(num_v_heads: int, conv_dim: int, r0_stride: int) -> None:
    """compute_statetier_slab_capacity returns 4:1 packing via adapter backing and rejects planar FP8 r5."""

    class _SizedMambaSpec(MambaSpec):
        @property
        def page_size_bytes(self) -> int:
            return r0_stride

    gdn_spec = _SizedMambaSpec(
        block_size=1152,
        shapes=((3, conv_dim), (num_v_heads, 128, 128)),
        dtypes=(torch.bfloat16, torch.float32),
    )
    ple_spec = _SizedMambaSpec(
        block_size=1152,
        shapes=((9, 8192),),
        dtypes=(torch.bfloat16,),
    )
    group_gdn = SimpleNamespace(layer_names=["model.layers.0.linear_attn"], kv_cache_spec=gdn_spec)
    group_ple = SimpleNamespace(layer_names=["model.layers.0.ple"], kv_cache_spec=ple_spec)
    kv_cfg = SimpleNamespace(kv_cache_groups=[group_gdn, group_ple], kv_cache_tensors=[], num_blocks=16)
    backing = StateTierBackingLayout(
        slot_backing_size=r0_stride * 16 + 73_728 * 16,
        slot_count=10,
        state_stride=r0_stride,
        r0_offset=0,
        r0_page_bytes=r0_stride,
        r1_offset=0,
        r2_offset=0,
        r5_offset=r0_stride * 16,
        r5_stride=73_728,
        r5_page_bytes=73_728,
        gdn_owners=(("model.layers.0.linear_attn", 0, 0),),
        ple_layer_name="model.layers.0.ple",
        supports_r5_ple_checkpoint=True,
    )
    assert compute_statetier_slab_capacity(kv_cfg, backing_layout=backing) == 4  # type: ignore[arg-type]

    # Planar FP8 r5 with PLE must be rejected by the adapter eligibility flag.
    ineligible = StateTierBackingLayout(**{**backing.__dict__, "supports_r5_ple_checkpoint": False})
    assert compute_statetier_slab_capacity(kv_cfg, backing_layout=ineligible) is None  # type: ignore[arg-type]

    # Non-Qwen4 hybrid layout (adapter returns None) is cleanly excluded.
    with patch("vllm_ascend.models.qwen4_exp.cache_config.resolve_qwen4_statetier_backing", return_value=None):
        assert compute_statetier_slab_capacity(kv_cfg) is None  # type: ignore[arg-type]


def test_qwen4_adapter_declares_r5_ple_compatibility() -> None:
    """Qwen4KVCacheLayout exposes per-block r5 / PLE compatibility without leaking into core pool."""
    from vllm_ascend.models.qwen4_exp.cache_config import (
        PLE,
        QSA_COMPRESSED,
        Qwen4KVCacheLayout,
        resolve_qwen4_statetier_backing,
    )

    per_block_owners: Any = (
        SimpleNamespace(
            layer_name="l0.compressed_key_cache", role=QSA_COMPRESSED, spec=SimpleNamespace(dtype=torch.bfloat16)
        ),
        SimpleNamespace(layer_name="l0.ple", role=PLE, spec=SimpleNamespace(dtype=torch.bfloat16)),
    )
    per_block_layout = Qwen4KVCacheLayout(
        regions=(),
        owners=per_block_owners,
        slot_count=2,
        slot_backing_size=1024,
        alignment=64,
        num_blocks=4,
        private_qsa_regions={},
        backing_size=2048,
    )
    assert per_block_layout.supports_per_block_r5 is True
    assert per_block_layout.supports_r5_ple_checkpoint is True

    planar_fp8_owners: Any = (
        SimpleNamespace(
            layer_name="l0.compressed_key_cache", role=QSA_COMPRESSED, spec=SimpleNamespace(dtype=torch.uint8)
        ),
        SimpleNamespace(layer_name="l0.ple", role=PLE, spec=SimpleNamespace(dtype=torch.bfloat16)),
    )
    planar_fp8_layout = Qwen4KVCacheLayout(
        regions=(),
        owners=planar_fp8_owners,
        slot_count=2,
        slot_backing_size=1024,
        alignment=64,
        num_blocks=4,
        private_qsa_regions={},
        backing_size=2048,
    )
    assert planar_fp8_layout.supports_per_block_r5 is False
    assert planar_fp8_layout.supports_r5_ple_checkpoint is False
    dummy_cfg = SimpleNamespace(kv_cache_groups=[], num_blocks=4)
    with patch("vllm_ascend.models.qwen4_exp.cache_config.build_qwen4_kv_cache_layout", return_value=planar_fp8_layout):
        assert resolve_qwen4_statetier_backing(dummy_cfg) is None  # type: ignore[arg-type]


def test_statetier_pool_packing_accounting_and_eviction() -> None:
    """Verify 4:1 slab packing, reclaimable accounting, pinning, and GDS eviction."""
    bp = _make_block_pool(num_blocks=40, block_size=128)
    pool = StateTierPool(block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=128, hash_block_size=128)
    initial_free = bp.free_block_queue.num_free_blocks
    assert initial_free == 39

    units = []
    qsa_sets = []
    for i in range(4):
        qsa = _alloc_qsa_blocks(bp, 2)
        hashes = [_make_hash(f"u{i}_b0"), _make_hash(f"u{i}_b1")]
        unit = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
        assert unit is not None
        units.append(unit)
        qsa_sets.append(qsa)

    assert len(pool.slabs) == 1
    assert len(pool.partial_slabs) == 0
    assert bp.free_block_queue.num_free_blocks == initial_free - 4 * 2 - 3

    for qsa in qsa_sets:
        bp.free_blocks(reversed(qsa))
    assert bp.free_block_queue.num_free_blocks + pool.num_evictable_blocks() == initial_free

    assert pool.lookup(_make_hash("u0_b1")) is None
    pool.new_step_starts()
    assert pool.lookup(_make_hash("u0_b1")) is units[0]

    pool.pin_unit(units[0])
    assert bp.free_block_queue.num_free_blocks + pool.num_evictable_blocks() == initial_free - 2 - 3
    pool.unpin_unit(units[0])
    assert bp.free_block_queue.num_free_blocks + pool.num_evictable_blocks() == initial_free

    for u in units[:3]:
        pool.on_hit(u)
        pool.on_hit(u)

    freed = pool.evict_until_free(bp.free_block_queue.num_free_blocks + 2)
    assert freed >= 2
    assert units[3].evicted is True
    assert units[0].evicted is False

    pool.clear_all()
    assert len(pool.hash_to_unit) == 0
    assert len(pool.slabs) == 0
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_pool_prefix_tree_split_and_reparent() -> None:
    """Inserting an intermediate ancestor splits exclusive QSA blocks cleanly."""
    bp = _make_block_pool(num_blocks=32, block_size=128)
    pool = StateTierPool(block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=128, hash_block_size=128)
    initial_free = bp.free_block_queue.num_free_blocks

    qsa = _alloc_qsa_blocks(bp, 4)
    hashes = [_make_hash(f"tree_b{i}") for i in range(4)]

    deep = pool.create_checkpoint(hashes[3], 512, qsa, hashes)
    assert deep is not None and len(deep.exclusive_qsa_blocks) == 4
    mid = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
    assert mid is not None and deep.parent is mid and deep in mid.children
    assert len(mid.exclusive_qsa_blocks) == 2 and len(deep.exclusive_qsa_blocks) == 2
    assert deep.delta_tokens == 256

    bp.free_blocks(reversed(qsa))
    pool.pin_unit(deep)
    assert pool.num_evictable_blocks() == 0
    pool.unpin_unit(deep)
    assert bp.free_block_queue.num_free_blocks + pool.num_evictable_blocks() == initial_free

    pool.clear_all()
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_managers_zero_block_ple_and_signatures() -> None:
    """StateTierGDNManager uses 1 block/req; StateTierPLEManager mirrors GDN0 at 0 blocks."""
    bp = _make_block_pool(num_blocks=16, block_size=128)
    initial_free = bp.free_block_queue.num_free_blocks

    spec_or_group = SimpleNamespace(block_size=128, dcp_sharded=False, manager_config=SimpleNamespace(params=None))
    gdn0 = StateTierGDNManager(
        spec_or_group, block_pool=bp, enable_caching=True, kv_cache_group_id=1, scheduler_block_size=128
    )
    ple = StateTierPLEManager(
        spec_or_group,
        block_pool=bp,
        gdn0_manager=gdn0,
        enable_caching=True,
        kv_cache_group_id=4,
        scheduler_block_size=128,
    )
    blocks, hit_len = StateTierGDNManager.find_longest_cache_hit([], 256, [1], bp)
    assert blocks == ([],) and hit_len == 0

    assert gdn0.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 1
    assert ple.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 0

    gdn_blks = gdn0.allocate_new_blocks("r1", 128, 128)
    ple_blks = ple.allocate_new_blocks("r1", 128, 128)
    assert len(gdn_blks) == 1 and len(ple_blks) == 1 and ple_blks[0].block_id == gdn_blks[0].block_id
    assert bp.free_block_queue.num_free_blocks == initial_free - 1

    assert gdn0.get_num_blocks_to_allocate("r1", 256, [], 128, 128, 256) == 0
    assert ple.get_num_blocks_to_allocate("r1", 256, [], 128, 128, 256) == 0
    assert ple.pop_blocks_for_free("r1") == []
    assert bp.free_block_queue.num_free_blocks == initial_free - 1
    gdn0.free("r1")
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_get_mamba_cache_mode_with_statetier() -> None:
    """get_mamba_cache_mode respects StateTier config and enable_prefix_caching."""
    cfg_on = SimpleNamespace(enable_prefix_caching=True)
    cfg_off = SimpleNamespace(enable_prefix_caching=False)
    with patch("vllm_ascend.ascend_config.is_statetier_enabled", return_value=False):
        assert get_mamba_cache_mode(cfg_on) == "align"
        assert get_mamba_cache_mode(cfg_off) == "none"
    with patch("vllm_ascend.ascend_config.is_statetier_enabled", return_value=True):
        assert get_mamba_cache_mode(cfg_on) == "none"


def test_block_pool_transparent_eviction_and_reset() -> None:
    """Patched BlockPool reports reclaimable blocks and evicts transparently on demand."""
    bp = _make_block_pool(num_blocks=24, block_size=128)
    pool = StateTierPool(block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=128, hash_block_size=128)
    bp.statetier_pool = pool
    initial_free = bp.get_num_free_blocks()

    qsa = _alloc_qsa_blocks(bp, 2)
    hashes = [_make_hash("bp_0"), _make_hash("bp_1")]
    unit = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
    assert unit is not None
    bp.free_blocks(reversed(qsa))
    assert bp.get_num_free_blocks() == initial_free

    # Demand more than physically idle queue -> triggers StateTierPool.evict_until_free().
    demand = bp.free_block_queue.num_free_blocks + 3
    alloc = bp.get_new_blocks(demand)
    assert len(alloc) == demand and unit.evicted is True
    bp.free_blocks(reversed(alloc))
    assert bp.reset_prefix_cache() is True
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_coordinator_mixin_lifecycle() -> None:
    """Exercise snapshot -> lookup -> pin/abort -> restore op emission on _StateTierCoordinatorMixin."""

    class _DummyCoord(_StateTierCoordinatorMixin):
        def __init__(self, bp: BlockPool, pool: StateTierPool, gdn_mgrs: list, qsa_mgr: SimpleNamespace) -> None:
            self._init_statetier_defaults()
            self.block_pool = bp
            self.statetier_pool = pool
            self.block_pool.statetier_pool = pool
            self.single_type_managers = tuple([qsa_mgr, *gdn_mgrs])
            self._statetier_qsa_gid = 0
            self._statetier_gdn_gids = [1 + i for i in range(len(gdn_mgrs))]

        def new_step_starts(self) -> None:
            if self.statetier_pool is not None:
                self.statetier_pool.new_step_starts()

    bp = _make_block_pool(num_blocks=32, block_size=128)
    pool = StateTierPool(block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=128, hash_block_size=128)
    qsa_mgr = SimpleNamespace(req_to_blocks={})
    gdn_mgrs = [SimpleNamespace(req_to_blocks={}) for _ in range(3)]
    coord = _DummyCoord(bp, pool, gdn_mgrs, qsa_mgr)

    hashes = [_make_hash("c_b0"), _make_hash("c_b1")]
    req1 = SimpleNamespace(request_id="req1", block_hashes=hashes)
    qsa_mgr.req_to_blocks["req1"] = _alloc_qsa_blocks(bp, 2)
    for g in gdn_mgrs:
        g.req_to_blocks["req1"] = bp.get_new_blocks(1)

    coord.statetier_maybe_snapshot(req1, step_end_tokens=256, num_tokens_to_cache=256)
    restores, snapshots, pinned = coord.take_statetier_ops()
    assert len(restores) == 0 and len(snapshots) == 1 and len(pinned) == 1 and len(snapshots[0]) == 7
    for u in pinned:
        pool.unpin_unit(u)

    assert coord._lookup_statetier_hit_length(hashes, 256) == 0
    coord.new_step_starts()
    assert coord._lookup_statetier_hit_length(hashes, 256) == 256

    req2 = SimpleNamespace(request_id="req2", block_hashes=hashes)
    u = coord.statetier_try_pin_hit(req2, 256)
    assert u is not None and u.pin_count == 1
    coord.statetier_abort_hit(u)
    assert u.pin_count == 0

    for g in gdn_mgrs:
        g.req_to_blocks["req2"] = bp.get_new_blocks(1)
    u = coord.statetier_try_pin_hit(req2, 256)
    assert u is not None
    coord.statetier_emit_restore("req2", u)
    restores, snapshots, pinned = coord.take_statetier_ops()
    assert len(restores) == 1 and len(snapshots) == 0 and restores[0][-1] == u.sub_slot
    for unit in pinned:
        pool.unpin_unit(unit)


def test_statetier_runtime_patches() -> None:
    """Verify SchedulerOutput fields and unified MambaManager sizing/init patches."""
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    assert hasattr(SchedulerOutput, "statetier_restores")
    assert hasattr(SchedulerOutput, "statetier_snapshots")

    bp = _make_block_pool(num_blocks=8, block_size=128)
    mamba_group = SimpleNamespace(
        block_size=128,
        dcp_sharded=False,
        manager_config=SimpleNamespace(
            params=MambaManager.Params(enable_prefix_caching=False, num_speculative_blocks=0)
        ),
    )
    with patch("vllm_ascend.patch.platform.patch_statetier.is_statetier_enabled", return_value=True):
        mgr = MambaManager(
            mamba_group, block_pool=bp, enable_caching=True, kv_cache_group_id=1, scheduler_block_size=128
        )
        assert mgr.enable_caching is False

    cfg = SimpleNamespace(params=SimpleNamespace(num_speculative_blocks=2))
    vllm_cfg_on = SimpleNamespace(
        additional_config={"statetier_config": {"enabled": True}},
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )
    assert MambaManager.max_allocated_blocks_per_request(cfg, 128, False, vllm_cfg_on) == 3
    assert MambaManager.max_num_blocks_per_req(cfg, 128, False, vllm_cfg_on, 32768) == 3


def test_statetier_pool_heap_compaction_and_incremental_evictable_oracle() -> None:
    """Verify bounded _evict_heap compaction and O(1)/O(|pinned|) num_evictable_blocks parity."""
    bp = _make_block_pool(num_blocks=64, block_size=128)
    pool = StateTierPool(block_pool=bp, num_gdn_groups=3, slab_capacity=4, block_size=128, hash_block_size=128)
    bp.statetier_pool = pool

    def _oracle_evictable() -> int:
        if not pool.hash_to_unit:
            return 0
        protected = pool._collect_protected_units()
        total = 0
        for u in pool.hash_to_unit.values():
            if u not in protected and not u.evicted:
                total += sum(1 for blk in u.exclusive_qsa_blocks if blk.ref_cnt == 1)
        for slab in pool.slabs.values():
            if slab.used_count > 0 and all(u is None or (u not in protected and not u.evicted) for u in slab.slots):
                total += len(slab.blocks)
        return total

    # 1. Repeated hits/unpins on a single unit must compact _evict_heap instead of growing unboundedly.
    qsa0 = _alloc_qsa_blocks(bp, 2)
    h0 = [_make_hash("hot_0"), _make_hash("hot_1")]
    u0 = pool.create_checkpoint(h0[1], 256, qsa0, h0)
    assert u0 is not None
    assert pool.num_evictable_blocks() == _oracle_evictable()
    bp.free_blocks(reversed(qsa0))
    assert pool.num_evictable_blocks() == _oracle_evictable()

    for _ in range(2000):
        pool.on_hit(u0)
        pool.pin_unit(u0)
        pool.unpin_unit(u0)
    assert len(pool._evict_heap) <= 64

    # 2. Exercise touch / unpin_blocks / prefix-tree split / pin / unpin / eviction vs brute-force oracle.
    qsa1 = _alloc_qsa_blocks(bp, 4)
    h1 = [_make_hash(f"mix_{i}") for i in range(4)]
    deep = pool.create_checkpoint(h1[3], 512, qsa1, h1)
    assert deep is not None and pool.num_evictable_blocks() == _oracle_evictable()
    mid = pool.create_checkpoint(h1[1], 256, qsa1, h1)
    assert mid is not None and pool.num_evictable_blocks() == _oracle_evictable()

    bp.touch(qsa1[:2])
    assert pool.num_evictable_blocks() == _oracle_evictable()
    bp.unpin_blocks(qsa1[:2], lambda _b: None)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    bp.free_blocks(reversed(qsa1))
    assert pool.num_evictable_blocks() == _oracle_evictable()

    pool.pin_unit(deep)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    pool.unpin_unit(deep)
    assert pool.num_evictable_blocks() == _oracle_evictable()

    pool.evict_until_free(bp.free_block_queue.num_free_blocks + 3)
    assert pool.num_evictable_blocks() == _oracle_evictable()
    pool.clear_all()
    assert pool.num_evictable_blocks() == _oracle_evictable() == 0


def test_statetier_stage_ops_resize_on_cpu_and_npu_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    """Growing op staging ring preserves entries and synchronizes active NPU stream when on NPU."""
    ctx = StateTierWorkerContext.__new__(StateTierWorkerContext)
    ctx.device = torch.device("cpu")
    ctx.op_stride = 7
    ctx._init_op_buffers()
    ops: list[tuple[int, ...]] = [(i, i + 1, i + 2, 10, 11, 12, i % 4) for i in range(_INITIAL_OP_CAP + 8)]
    staged = ctx._stage_ops(ops)
    assert staged.shape == (_INITIAL_OP_CAP + 8, 7)
    assert staged.tolist() == [list(row) for row in ops]

    sync_calls: list[object] = []

    class _FakeStream:
        def synchronize(self) -> None:
            sync_calls.append(True)

    monkeypatch.setattr(torch, "npu", SimpleNamespace(current_stream=lambda _dev: _FakeStream()), raising=False)
    ctx.device = SimpleNamespace(type="npu")  # type: ignore[assignment]

    def _fake_alloc_ring(cap: int) -> None:
        ctx._ops_cpu_ring = [torch.empty((cap, 7), dtype=torch.int32) for _ in range(ctx._ring_size)]
        ctx._ops_npu_ring = [torch.empty((cap, 7), dtype=torch.int32) for _ in range(ctx._ring_size)]

    ctx._alloc_ring = _fake_alloc_ring  # type: ignore[method-assign]
    big_ops: list[tuple[int, ...]] = [(i, i + 1, i + 2, 10, 11, 12, i % 4) for i in range(ctx._buf_cap + 4)]
    ctx._stage_ops(big_ops)
    assert len(sync_calls) == 1


def test_statetier_mamba_hybrid_disables_align_copy() -> None:
    """AscendMambaHybridModelState disables align-mode copy only when StateTier activates."""
    from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

    state = AscendMambaHybridModelState.__new__(AscendMambaHybridModelState)
    state.vllm_config = SimpleNamespace(additional_config={"statetier_config": {"enabled": True}})  # type: ignore[assignment]
    state.cache_config = SimpleNamespace(enable_prefix_caching=True)  # type: ignore[assignment]
    state.prefix_caching = True
    state._mamba_ctx = object()  # type: ignore[assignment]
    state._mamba_state_copy_funcs = object()  # type: ignore[assignment]
    state._mamba_num_accepted_tokens_batch = object()  # type: ignore[assignment]
    dummy_kv = SimpleNamespace(hisparse_host_num_blocks=None)

    with (
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=4),
        patch("vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState.initialize_kv_cache"),
    ):
        state.initialize_kv_cache(dummy_kv, None)  # type: ignore[arg-type]
    assert state.prefix_caching is False
    assert state._mamba_ctx is None

    # Ineligible layout leaves prefix_caching untouched.
    state.prefix_caching = True
    state._mamba_ctx = sentinel = object()  # type: ignore[assignment]
    with (
        patch("vllm_ascend.ops.triton.mamba.statetier.compute_statetier_slab_capacity", return_value=None),
        patch("vllm.v1.worker.gpu.model_states.mamba_hybrid.MambaHybridModelState.initialize_kv_cache"),
    ):
        state.initialize_kv_cache(dummy_kv, None)  # type: ignore[arg-type]
    assert state.prefix_caching is True
    assert state._mamba_ctx is sentinel
