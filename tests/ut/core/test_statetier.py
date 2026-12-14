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
"""Unit tests for StateTier ("Run Exact, Rest Compressed") dual-version integration."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from pydantic import ValidationError
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import BlockHash, KVCacheBlock
from vllm.v1.core.sched.output import SchedulerOutput

import vllm_ascend.ascend_config as ascend_config_mod
import vllm_ascend.patch.platform.patch_statetier  # noqa: F401
from vllm_ascend.ascend_config import (
    StateTierConfig,
    is_statetier_enabled,
)
from vllm_ascend.core.statetier_pool import (
    StateTierGDNManager,
    StateTierPLEManager,
    StateTierPool,
)
from vllm_ascend.patch.platform.patch_kv_cache_coordinator import (
    _StateTierCoordinatorMixin,
)
from vllm_ascend.utils import get_mamba_cache_mode, vllm_version_is


def _make_hash(tag: str) -> BlockHash:
    return BlockHash(tag.encode("utf-8").ljust(32, b"\x00")[:32])


def _make_block_pool(num_blocks: int = 32, block_size: int = 128) -> BlockPool:
    return BlockPool(
        num_gpu_blocks=num_blocks,
        enable_caching=True,
        hash_block_size=block_size,
        enable_kv_cache_events=False,
    )


def _alloc_qsa_blocks(bp: BlockPool, count: int) -> list[KVCacheBlock]:
    return bp.get_new_blocks(count)


class _DummyCoordinator(_StateTierCoordinatorMixin):
    """Minimal coordinator host for exercising _StateTierCoordinatorMixin."""

    def __init__(self, bp: BlockPool, pool: StateTierPool, gdn_mgrs: list, qsa_mgr: SimpleNamespace) -> None:
        self._init_statetier_defaults()
        self.block_pool = bp
        self.statetier_pool = pool
        self.block_pool.statetier_pool = pool
        self.single_type_managers = tuple([qsa_mgr, *gdn_mgrs])
        self._statetier_qsa_gid = 0
        self._statetier_gdn_gids = [1 + i for i in range(len(gdn_mgrs))]
        self._statetier_ple_gids = []

    def new_step_starts(self) -> None:
        if self.statetier_pool is not None:
            self.statetier_pool.new_step_starts()


def test_statetier_config_validation_and_helper(monkeypatch: pytest.MonkeyPatch) -> None:
    """StateTierConfig validates typed fields and rejects unknown keys."""
    cfg_default = StateTierConfig()
    assert cfg_default.enabled is False

    cfg_on = StateTierConfig(enabled=True)
    assert cfg_on.enabled is True

    with pytest.raises(ValidationError):
        StateTierConfig(unknown_key=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        StateTierConfig(enabled="not-a-bool")  # type: ignore[arg-type]

    # Pre-init path: _ASCEND_CONFIG is None, reads vllm_config.additional_config.
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", None)
    assert is_statetier_enabled(None) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config=None)) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": False}})) is False
    assert is_statetier_enabled(SimpleNamespace(additional_config={"statetier_config": {"enabled": True}})) is True

    # Post-init path: reads initialized global AscendConfig when vllm_config is None.
    fake_global = SimpleNamespace(statetier_config=StateTierConfig(enabled=True))
    monkeypatch.setattr(ascend_config_mod, "_ASCEND_CONFIG", fake_global)
    monkeypatch.setattr(ascend_config_mod, "_is_ascend_config_initialized", lambda cfg: cfg is fake_global)
    assert is_statetier_enabled(None) is True


def test_get_mamba_cache_mode_dual_version(monkeypatch: pytest.MonkeyPatch) -> None:
    """get_mamba_cache_mode respects vllm_version_is('0.34.0') and StateTier config."""
    cache_cfg_v034 = SimpleNamespace(mamba_cache_mode="align", enable_prefix_caching=True)
    with patch("vllm_ascend.utils.vllm_version_is", return_value=True):
        assert get_mamba_cache_mode(cache_cfg_v034) == "align"

    cache_cfg_main = SimpleNamespace(enable_prefix_caching=True)
    with (
        patch("vllm_ascend.utils.vllm_version_is", return_value=False),
        patch("vllm_ascend.ascend_config.is_statetier_enabled", return_value=False),
    ):
        assert get_mamba_cache_mode(cache_cfg_main) == "align"

    with (
        patch("vllm_ascend.utils.vllm_version_is", return_value=False),
        patch("vllm_ascend.ascend_config.is_statetier_enabled", return_value=True),
    ):
        assert get_mamba_cache_mode(cache_cfg_main) == "none"


def test_statetier_pool_packing_accounting_and_eviction() -> None:
    """Verify 4:1 slab packing, byte-feasible free count, pinning, and GDS eviction."""
    bp = _make_block_pool(num_blocks=40, block_size=128)
    pool = StateTierPool(
        block_pool=bp,
        num_gdn_groups=3,
        slab_capacity=4,
        block_size=128,
        hash_block_size=128,
    )
    bp.statetier_pool = pool
    initial_free = bp.get_num_free_blocks()
    assert initial_free == 39  # block 0 is null_block

    # Create 4 independent checkpoints -> must pack into exactly 1 slab (3 blocks).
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

    # Free request refs on QSA blocks so ONLY StateTierPool holds ref_cnt == 1.
    for qsa in qsa_sets:
        bp.free_blocks(reversed(qsa))

    # All 4 units are unpinned -> full byte-feasible capacity must be reclaimable!
    assert bp.get_num_free_blocks() == initial_free

    # Same-step suppression: newly created checkpoints are invisible until new_step_starts().
    assert pool.lookup(_make_hash("u0_b1")) is None
    pool.new_step_starts()
    assert pool.lookup(_make_hash("u0_b1")) is units[0]

    # Pinning unit[0] protects its 2 QSA blocks AND its shared 3-block slab!
    pool.pin_unit(units[0])
    assert bp.get_num_free_blocks() == initial_free - 2 - 3
    pool.unpin_unit(units[0])
    assert bp.get_num_free_blocks() == initial_free

    # Boost restore count on units[0..2] so units[3] has lowest GDS priority.
    for u in units[:3]:
        pool.on_hit(u)
        pool.on_hit(u)

    # Demand more blocks than physically idle in free_block_queue -> triggers eviction.
    target = bp.free_block_queue.num_free_blocks + 2
    newly_alloc = bp.get_new_blocks(target)
    assert len(newly_alloc) == target
    assert units[3].evicted is True
    assert units[0].evicted is False

    # Return newly allocated blocks and reset prefix cache -> zero leaked blocks.
    bp.free_blocks(reversed(newly_alloc))
    assert bp.reset_prefix_cache() is True
    assert len(pool.hash_to_unit) == 0
    assert len(pool.slabs) == 0
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_pool_prefix_tree_split_and_reparent() -> None:
    """Inserting an intermediate ancestor checkpoint splits exclusive QSA blocks cleanly."""
    bp = _make_block_pool(num_blocks=32, block_size=128)
    pool = StateTierPool(
        block_pool=bp,
        num_gdn_groups=3,
        slab_capacity=4,
        block_size=128,
        hash_block_size=128,
    )
    bp.statetier_pool = pool
    initial_free = bp.get_num_free_blocks()

    qsa = _alloc_qsa_blocks(bp, 4)
    hashes = [_make_hash(f"tree_b{i}") for i in range(4)]

    # Insert deep checkpoint at 512 tokens first, then intermediate at 256 tokens.
    deep = pool.create_checkpoint(hashes[3], 512, qsa, hashes)
    assert deep is not None
    assert len(deep.exclusive_qsa_blocks) == 4

    mid = pool.create_checkpoint(hashes[1], 256, qsa, hashes)
    assert mid is not None
    assert deep.parent is mid
    assert deep in mid.children
    assert len(mid.exclusive_qsa_blocks) == 2
    assert len(deep.exclusive_qsa_blocks) == 2
    assert deep.delta_tokens == 256

    bp.free_blocks(reversed(qsa))
    assert bp.get_num_free_blocks() == initial_free

    # Pinning deep child must protect its parent too (cannot evict interior node).
    pool.pin_unit(deep)
    assert pool.num_evictable_blocks() == 0
    pool.unpin_unit(deep)
    assert bp.get_num_free_blocks() == initial_free

    pool.clear_all()
    assert bp.free_block_queue.num_free_blocks == initial_free


def test_statetier_managers_zero_block_ple_and_signatures() -> None:
    """StateTierGDNManager uses 1 block/req; StateTierPLEManager mirrors GDN0 at 0 blocks."""
    bp = _make_block_pool(num_blocks=16, block_size=128)
    initial_free = bp.get_num_free_blocks()

    if vllm_version_is("0.34.0"):
        fake_spec = SimpleNamespace(block_size=128, dcp_sharded=False)
        gdn0 = StateTierGDNManager(
            fake_spec,
            block_pool=bp,
            enable_caching=True,
            kv_cache_group_id=1,
            scheduler_block_size=128,
        )
        ple = StateTierPLEManager(
            fake_spec,
            block_pool=bp,
            gdn0_manager=gdn0,
            enable_caching=True,
            kv_cache_group_id=4,
            scheduler_block_size=128,
        )
        blocks, hit_len = StateTierGDNManager.find_longest_cache_hit([], 256, [1], bp, fake_spec, False, 128)
        assert blocks == ([],) and hit_len == 0
    else:
        fake_group = SimpleNamespace(block_size=128, dcp_sharded=False, manager_config=SimpleNamespace(params=None))
        gdn0 = StateTierGDNManager(
            fake_group,
            block_pool=bp,
            enable_caching=True,
            kv_cache_group_id=1,
            scheduler_block_size=128,
        )
        ple = StateTierPLEManager(
            fake_group,
            block_pool=bp,
            gdn0_manager=gdn0,
            enable_caching=True,
            kv_cache_group_id=4,
            scheduler_block_size=128,
        )
        blocks, hit_len = StateTierGDNManager.find_longest_cache_hit([], 256, [1], bp, 128, None, 128)
        assert blocks == ([],) and hit_len == 0

    assert gdn0.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 1
    assert ple.get_num_blocks_to_allocate("r1", 128, [], 0, 0, 128) == 0

    gdn_blks = gdn0.allocate_new_blocks("r1", 128, 128)
    ple_blks = ple.allocate_new_blocks("r1", 128, 128)
    assert len(gdn_blks) == 1 and len(ple_blks) == 1
    assert ple_blks[0].block_id == gdn_blks[0].block_id
    assert bp.get_num_free_blocks() == initial_free - 1

    # Subsequent step needs 0 additional GDN or PLE blocks.
    assert gdn0.get_num_blocks_to_allocate("r1", 256, [], 128, 128, 256) == 0
    assert ple.get_num_blocks_to_allocate("r1", 256, [], 128, 128, 256) == 0

    # Freeing PLE must NOT decrement GDN0's ref_cnt; freeing GDN0 returns the 1 block.
    assert ple.pop_blocks_for_free("r1") == []
    assert bp.get_num_free_blocks() == initial_free - 1
    gdn0.free("r1")
    assert bp.get_num_free_blocks() == initial_free


def test_statetier_coordinator_mixin_lifecycle() -> None:
    """Exercise snapshot -> lookup -> pin/abort -> restore op emission on _StateTierCoordinatorMixin."""
    bp = _make_block_pool(num_blocks=32, block_size=128)
    pool = StateTierPool(
        block_pool=bp,
        num_gdn_groups=3,
        slab_capacity=4,
        block_size=128,
        hash_block_size=128,
    )
    qsa_mgr = SimpleNamespace(req_to_blocks={})
    gdn_mgrs = [SimpleNamespace(req_to_blocks={}) for _ in range(3)]
    coord = _DummyCoordinator(bp, pool, gdn_mgrs, qsa_mgr)

    hashes = [_make_hash("c_b0"), _make_hash("c_b1")]
    req1 = SimpleNamespace(request_id="req1", block_hashes=hashes)
    qsa_mgr.req_to_blocks["req1"] = _alloc_qsa_blocks(bp, 2)
    for g in gdn_mgrs:
        g.req_to_blocks["req1"] = bp.get_new_blocks(1)

    coord.statetier_maybe_snapshot(req1, step_end_tokens=256, num_tokens_to_cache=256)
    restores, snapshots, pinned = coord.take_statetier_ops()
    assert len(restores) == 0
    assert len(snapshots) == 1
    assert len(pinned) == 1
    assert len(snapshots[0]) == 2 * 3 + 1  # (*run_gdn_blks, *ckpt_gdn_blks, sub_slot)
    for u in pinned:
        pool.unpin_unit(u)

    # Not visible in same step; visible after new_step_starts().
    assert coord._lookup_statetier_hit_length(hashes, 256) == 0
    coord.new_step_starts()
    assert coord._lookup_statetier_hit_length(hashes, 256) == 256

    # Pin then abort -> pin_count returns to 0.
    req2 = SimpleNamespace(request_id="req2", block_hashes=hashes)
    u = coord.statetier_try_pin_hit(req2, 256)
    assert u is not None and u.pin_count == 1
    coord.statetier_abort_hit(u)
    assert u.pin_count == 0

    # Pin then emit restore -> restore op emitted with req2's running blocks.
    for g in gdn_mgrs:
        g.req_to_blocks["req2"] = bp.get_new_blocks(1)
    u = coord.statetier_try_pin_hit(req2, 256)
    assert u is not None
    coord.statetier_emit_restore("req2", u)
    restores, snapshots, pinned = coord.take_statetier_ops()
    assert len(restores) == 1
    assert len(snapshots) == 0
    assert len(pinned) == 1
    assert restores[0][-1] == u.sub_slot
    for unit in pinned:
        pool.unpin_unit(unit)


def test_statetier_version_specific_patches() -> None:
    """Verify SchedulerOutput fields and version-gated hooks on both v0.34.0 and vLLM main."""
    assert hasattr(SchedulerOutput, "statetier_restores")
    assert hasattr(SchedulerOutput, "statetier_snapshots")

    if vllm_version_is("0.34.0"):
        from vllm_ascend.patch.platform.patch_mamba_block_aligned_split import (
            _apply_statetier_junction_split,
        )

        sched = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={"statetier_config": {"enabled": True}}))
        req = SimpleNamespace(shared_prefix_boundary=256)
        assert _apply_statetier_junction_split(sched, req, 128, 384, 128) == 128
        assert _apply_statetier_junction_split(sched, req, 256, 384, 128) == 384
    else:
        from vllm.v1.core.single_type_kv_cache_manager import MambaManager

        cfg = SimpleNamespace(params=SimpleNamespace(num_speculative_blocks=2))
        vllm_cfg_on = SimpleNamespace(
            additional_config={"statetier_config": {"enabled": True}},
            cache_config=SimpleNamespace(enable_prefix_caching=True),
        )
        assert MambaManager.max_allocated_blocks_per_request(cfg, 128, False, vllm_cfg_on) == 3
        assert MambaManager.max_num_blocks_per_req(cfg, 128, False, vllm_cfg_on, 32768) == 3
