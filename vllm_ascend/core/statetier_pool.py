# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""StateTier elastic recurrent-state pool and value-aware coupled eviction.

Implements StateTier ("Run Exact, Rest Compressed: Slot-Efficient Recurrent
State Caching for Hybrid LLM Serving", arXiv:2612.07603) for hybrid
Attention + Recurrent (GDN + PLE) models such as Qwen4-35B-A3B:

1. Run Exact:
   Each active request owns a single exact FP32 running block per GDN group
   (with PLE mirroring GDN group 0's block_id on its private dense bank for
   zero extra pool blocks).

2. Rest Compressed (4:1 slab packing):
   Resting checkpoints are stored as value-axis INT8 SSM + FP32 per-row scales
   + BF16 conv + BF16 PLE conv inside dynamically borrowed 3-block slabs
   (`StateTierSlab`), packing `slab_capacity` (4 on Qwen4-35B-A3B TP=2) full
   checkpoints per slab (0.75 pool blocks per full 30-GDN + 1-PLE checkpoint).

3. Elastic Unified Pool & Byte-Feasible Admission:
   Slabs are borrowed from and returned to the shared `BlockPool` on demand
   with zero static partitioning. `BlockPool.get_num_free_blocks()` accounts
   for all reclaimable checkpoint units (both exclusive QSA KV blocks and
   reclaimable slab blocks).

4. Value-Aware Coupled Eviction (GreedyDual-Size, Eq. 2):
   Each resting checkpoint is coupled with its exclusive QSA KV blocks in a
   prefix tree (`StateTierCheckpointUnit`). Eviction selects the unpinned leaf
   minimizing H(u) = L_acc(u) + n(u) * Delta(u) / b(u) and atomically frees
   its exclusive QSA KV blocks and slab slot (returning the slab's 3 blocks
   to `BlockPool` when the slab empties).
"""

from __future__ import annotations

import heapq
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import init_logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec
from vllm.v1.request import Request

logger = init_logger(__name__)


def is_statetier_enabled() -> bool:
    """Return True when StateTier is opted in via STATETIER_ENABLED=1."""
    val = os.environ.get("STATETIER_ENABLED", "0").strip().lower()
    return val in ("1", "true", "yes", "on")


@dataclass
class StateTierSlab:
    """A dynamically borrowed group of `num_gdn_groups` pool blocks packing
    `capacity` resting INT8 checkpoints (sub_slots 0..capacity-1)."""

    slab_id: int
    blocks: list[KVCacheBlock]
    capacity: int
    slots: list[StateTierCheckpointUnit | None] = field(default_factory=list)
    used_count: int = 0

    def __post_init__(self) -> None:
        if not self.slots:
            self.slots = [None] * self.capacity

    def alloc_sub_slot(self) -> int:
        for i in range(self.capacity):
            if self.slots[i] is None:
                return i
        raise RuntimeError(f"StateTierSlab {self.slab_id} is full")

    def bind_slot(self, sub_slot: int, unit: StateTierCheckpointUnit) -> None:
        assert self.slots[sub_slot] is None
        self.slots[sub_slot] = unit
        self.used_count += 1

    def release_slot(self, sub_slot: int) -> None:
        assert self.slots[sub_slot] is not None
        self.slots[sub_slot] = None
        self.used_count -= 1


class StateTierCheckpointUnit:
    """Coupled resting checkpoint + exclusive QSA KV blocks in the prefix tree."""

    __slots__ = (
        "unit_id",
        "block_hash",
        "num_tokens",
        "slab",
        "sub_slot",
        "parent",
        "children",
        "exclusive_qsa_blocks",
        "delta_tokens",
        "restore_count",
        "l_acc",
        "pin_count",
        "evicted",
        "heap_version",
    )

    def __init__(
        self,
        unit_id: int,
        block_hash: BlockHash,
        num_tokens: int,
        slab: StateTierSlab,
        sub_slot: int,
        parent: StateTierCheckpointUnit | None,
        exclusive_qsa_blocks: list[KVCacheBlock],
        l_acc: float,
    ) -> None:
        self.unit_id = unit_id
        self.block_hash = block_hash
        self.num_tokens = num_tokens
        self.slab = slab
        self.sub_slot = sub_slot
        self.parent = parent
        self.children: set[StateTierCheckpointUnit] = set()
        self.exclusive_qsa_blocks = exclusive_qsa_blocks
        parent_tokens = parent.num_tokens if parent is not None else 0
        self.delta_tokens = max(1, num_tokens - parent_tokens)
        self.restore_count = 1
        self.l_acc = l_acc
        self.pin_count = 0
        self.evicted = False
        self.heap_version = 0

    def footprint_blocks(self, state_block_cost: float) -> float:
        return float(len(self.exclusive_qsa_blocks)) + state_block_cost

    def priority(self, state_block_cost: float) -> float:
        # StateTier Eq. (2) with log-damped frequency n_eff = 1 + log2(n(u)):
        # preserves exact GreedyDual-Size hot-vs-cold ranking while ensuring
        # idle checkpoints from prior workload phases age out smoothly.
        b = max(self.footprint_blocks(state_block_cost), 0.25)
        n_eff = 1.0 + math.log2(max(self.restore_count, 1))
        return self.l_acc + (n_eff * self.delta_tokens) / b


class StateTierPool:
    """Elastic pool managing 4:1 packed INT8 resting checkpoints and coupled
    GreedyDual-Size eviction over the shared `BlockPool`."""

    def __init__(
        self,
        block_pool: BlockPool,
        num_gdn_groups: int,
        slab_capacity: int,
        block_size: int,
        hash_block_size: int,
    ) -> None:
        self.block_pool = block_pool
        self.num_gdn_groups = num_gdn_groups
        self.slab_capacity = slab_capacity
        self.block_size = block_size
        self.hash_block_size = hash_block_size
        self.state_block_cost = float(num_gdn_groups) / float(slab_capacity)

        self._next_slab_id = 1
        self._next_unit_id = 1

        # Active slabs
        self.slabs: dict[int, StateTierSlab] = {}
        self.partial_slabs: dict[int, StateTierSlab] = {}

        # Active checkpoint units keyed by prefix BlockHash
        self.hash_to_unit: dict[BlockHash, StateTierCheckpointUnit] = {}
        # Physical QSA block_id -> single owning StateTierCheckpointUnit
        self.qsa_blk_to_unit: dict[int, StateTierCheckpointUnit] = {}
        # Units currently pinned (pin_count > 0) by an in-flight restore/snapshot
        self.pinned_units: set[StateTierCheckpointUnit] = set()
        # Hashes registered in the current scheduler step (cannot be hit same-step)
        self.cached_this_step: set[BlockHash] = set()

        # GreedyDual-Size clock L and lazy min-heap of candidate evictable leaves:
        # entries are (priority, unit_id, heap_version, unit)
        self.clock_L: float = 0.0
        self._evict_heap: list[tuple[float, int, int, StateTierCheckpointUnit]] = []

        # Guard against re-entrant eviction during slab allocation
        self._in_eviction = False

        # Diagnostic stats
        self.num_snapshots = 0
        self.num_restores = 0
        self.num_evictions = 0
        self.num_skipped_snapshots = 0

        logger.info(
            "StateTierPool initialized: num_gdn_groups=%d, slab_capacity=%d "
            "(%.2f pool blocks/ckpt), block_size=%d, hash_block_size=%d",
            num_gdn_groups,
            slab_capacity,
            self.state_block_cost,
            block_size,
            hash_block_size,
        )

    def new_step_starts(self) -> None:
        self.cached_this_step.clear()

    def has_hash(self, block_hash: BlockHash) -> bool:
        return block_hash in self.hash_to_unit

    def lookup(self, block_hash: BlockHash) -> StateTierCheckpointUnit | None:
        if block_hash in self.cached_this_step:
            return None
        return self.hash_to_unit.get(block_hash)

    def pin_unit(self, unit: StateTierCheckpointUnit) -> None:
        unit.pin_count += 1
        if unit.pin_count == 1:
            self.pinned_units.add(unit)

    def unpin_unit(self, unit: StateTierCheckpointUnit) -> None:
        if unit.pin_count <= 0:
            return
        unit.pin_count -= 1
        if unit.pin_count == 0:
            self.pinned_units.discard(unit)
            if not unit.evicted and not unit.children:
                self._push_leaf(unit)

    def on_hit(self, unit: StateTierCheckpointUnit) -> None:
        if unit.evicted:
            return
        unit.restore_count += 1
        unit.l_acc = self.clock_L
        self.num_restores += 1
        if unit.pin_count == 0 and not unit.children:
            self._push_leaf(unit)

    def _push_leaf(self, unit: StateTierCheckpointUnit) -> None:
        unit.heap_version += 1
        prio = unit.priority(self.state_block_cost)
        heapq.heappush(self._evict_heap, (prio, unit.unit_id, unit.heap_version, unit))

    def _non_reclaimable_units(self) -> set[StateTierCheckpointUnit]:
        """All units that cannot be evicted because they or a descendant are pinned."""
        if not self.pinned_units:
            return set()
        blocked: set[StateTierCheckpointUnit] = set()
        for u in self.pinned_units:
            cur: StateTierCheckpointUnit | None = u
            while cur is not None and cur not in blocked:
                blocked.add(cur)
                cur = cur.parent
        return blocked

    def num_evictable_blocks(self) -> int:
        """Exact number of physical pool blocks guaranteed reclaimable if all
        unpinned checkpoint subtrees are evicted."""
        if not self.hash_to_unit:
            return 0
        blocked = self._non_reclaimable_units()
        reclaimable_qsa = 0
        if not blocked:
            for u in self.hash_to_unit.values():
                for b in u.exclusive_qsa_blocks:
                    if b.ref_cnt == 1:
                        reclaimable_qsa += 1
            reclaimable_slab_blocks = len(self.slabs) * self.num_gdn_groups
            return reclaimable_qsa + reclaimable_slab_blocks

        for u in self.hash_to_unit.values():
            if u in blocked:
                continue
            for b in u.exclusive_qsa_blocks:
                if b.ref_cnt == 1:
                    reclaimable_qsa += 1
        reclaimable_slabs = 0
        for slab in self.slabs.values():
            if all(slot is None or slot not in blocked for slot in slab.slots):
                reclaimable_slabs += 1
        return reclaimable_qsa + reclaimable_slabs * self.num_gdn_groups

    def _evict_unit(self, unit: StateTierCheckpointUnit) -> int:
        """Atomically evict an unpinned leaf unit, returning the number of
        physical blocks released directly back to `free_block_queue`."""
        assert not unit.evicted
        assert unit.pin_count == 0
        assert not unit.children

        unit.evicted = True
        self.num_evictions += 1

        # Advance GreedyDual-Size clock L monotonically
        prio = unit.priority(self.state_block_cost)
        if prio > self.clock_L:
            self.clock_L = prio

        # Detach from hash map & parent
        self.hash_to_unit.pop(unit.block_hash, None)
        self.cached_this_step.discard(unit.block_hash)
        parent = unit.parent
        if parent is not None:
            parent.children.discard(unit)
            unit.parent = None
            if not parent.evicted and parent.pin_count == 0 and not parent.children:
                self._push_leaf(parent)

        freed_count = 0

        # 1. Release slab sub-slot; return all 3 blocks immediately if slab empties
        slab = unit.slab
        slab.release_slot(unit.sub_slot)
        if slab.used_count == 0:
            self.slabs.pop(slab.slab_id, None)
            self.partial_slabs.pop(slab.slab_id, None)
            self.block_pool.free_blocks(slab.blocks, evict_first=True)
            freed_count += len(slab.blocks)
        else:
            self.partial_slabs[slab.slab_id] = slab

        # 2. Atomically release exclusive QSA KV blocks owned by this unit
        qsa_to_free: list[KVCacheBlock] = []
        for blk in unit.exclusive_qsa_blocks:
            if self.qsa_blk_to_unit.get(blk.block_id) is unit:
                del self.qsa_blk_to_unit[blk.block_id]
            qsa_to_free.append(blk)
        unit.exclusive_qsa_blocks.clear()

        if qsa_to_free:
            # Decrement ref_cnt; for any block reaching 0, evict its QSA hash
            # so it is immediately reclaimable at the front of free_block_queue.
            ready_to_prepend: list[KVCacheBlock] = []
            for blk in qsa_to_free:
                if blk.is_null:
                    continue
                blk.ref_cnt -= 1
                if blk.ref_cnt == 0:
                    if blk.block_hash is not None:
                        self.block_pool._maybe_evict_cached_block(blk)
                    ready_to_prepend.append(blk)
            if ready_to_prepend:
                self.block_pool.free_block_queue.prepend_n(ready_to_prepend)
                freed_count += len(ready_to_prepend)

        return freed_count

    def _pop_next_evictable_leaf(self) -> StateTierCheckpointUnit | None:
        while self._evict_heap:
            _prio, _uid, ver, unit = heapq.heappop(self._evict_heap)
            if unit.evicted or unit.heap_version != ver:
                continue
            if unit.pin_count > 0 or unit.children:
                continue
            return unit
        return None

    def evict_until_free(self, target_free_blocks: int) -> None:
        """Evict lowest-H(u) unpinned leaves until `free_block_queue` holds at
        least `target_free_blocks` physical blocks (or no evictable leaves remain)."""
        if self._in_eviction:
            return
        self._in_eviction = True
        try:
            while self.block_pool.free_block_queue.num_free_blocks < target_free_blocks:
                victim = self._pop_next_evictable_leaf()
                if victim is None:
                    # Fallback scan in case a leaf was unpinned/emptied out-of-band
                    candidates = [
                        u
                        for u in self.hash_to_unit.values()
                        if not u.evicted and u.pin_count == 0 and not u.children
                    ]
                    if not candidates:
                        break
                    victim = min(
                        candidates,
                        key=lambda u: (u.priority(self.state_block_cost), u.unit_id),
                    )
                self._evict_unit(victim)
        finally:
            self._in_eviction = False

    def _alloc_slab_slot(self) -> tuple[StateTierSlab, int] | None:
        """Allocate a (slab, sub_slot), preferring partially-filled slabs first."""
        if self.partial_slabs:
            slab = next(iter(self.partial_slabs.values()))
            sub_slot = slab.alloc_sub_slot()
            return slab, sub_slot

        need = self.num_gdn_groups
        # Ensure we have enough free/evictable blocks before borrowing a new slab.
        if self.block_pool.get_num_free_blocks() < need:
            self.num_skipped_snapshots += 1
            return None

        blocks = self.block_pool.get_new_blocks(need)
        slab = StateTierSlab(
            slab_id=self._next_slab_id,
            blocks=blocks,
            capacity=self.slab_capacity,
        )
        self._next_slab_id += 1
        self.slabs[slab.slab_id] = slab
        self.partial_slabs[slab.slab_id] = slab
        return slab, 0

    def create_checkpoint(
        self,
        block_hash: BlockHash,
        num_tokens: int,
        qsa_blocks: Sequence[KVCacheBlock],
        req_block_hashes: Sequence[BlockHash],
    ) -> StateTierCheckpointUnit | None:
        """Allocate a 4:1 INT8 resting slot and register a coupled checkpoint unit."""
        if block_hash in self.hash_to_unit:
            return None

        alloc = self._alloc_slab_slot()
        if alloc is None:
            return None
        slab, sub_slot = alloc

        # Compute parent AFTER slab allocation so eviction cannot invalidate it.
        resolved_hashes = resolve_block_hashes(
            req_block_hashes, self.hash_block_size, self.block_size
        )
        num_qsa_blocks = len(qsa_blocks)
        parent: StateTierCheckpointUnit | None = None
        for k in range(num_qsa_blocks - 1, 0, -1):
            if k - 1 < len(resolved_hashes):
                cand = self.hash_to_unit.get(resolved_hashes[k - 1])
                if cand is not None and not cand.evicted:
                    parent = cand
                    break

        parent_qsa_count = parent.num_tokens // self.block_size if parent is not None else 0
        candidate_qsa = list(qsa_blocks[parent_qsa_count:num_qsa_blocks])

        # Determine exclusive QSA ownership (handling prefix-tree splitting cleanly
        # if a deeper checkpoint was created earlier without this intermediate junction).
        exclusive_qsa: list[KVCacheBlock] = []
        blocks_to_touch: list[KVCacheBlock] = []
        reparented_children: set[StateTierCheckpointUnit] = set()
        candidate_ids = {b.block_id for b in candidate_qsa if not b.is_null}

        for blk in candidate_qsa:
            if blk.is_null:
                continue
            existing_owner = self.qsa_blk_to_unit.get(blk.block_id)
            if existing_owner is None:
                exclusive_qsa.append(blk)
                blocks_to_touch.append(blk)
            elif existing_owner.num_tokens > num_tokens:
                # Splitting an existing deeper unit: inherit ownership (no net ref change)
                exclusive_qsa.append(blk)
                reparented_children.add(existing_owner)
            # If existing_owner.num_tokens <= num_tokens, an ancestor already owns it.

        if blocks_to_touch:
            self.block_pool.touch(blocks_to_touch)

        unit = StateTierCheckpointUnit(
            unit_id=self._next_unit_id,
            block_hash=block_hash,
            num_tokens=num_tokens,
            slab=slab,
            sub_slot=sub_slot,
            parent=parent,
            exclusive_qsa_blocks=exclusive_qsa,
            l_acc=self.clock_L,
        )
        self._next_unit_id += 1

        slab.bind_slot(sub_slot, unit)
        if slab.used_count >= slab.capacity:
            self.partial_slabs.pop(slab.slab_id, None)

        for blk in exclusive_qsa:
            self.qsa_blk_to_unit[blk.block_id] = unit

        if parent is not None:
            parent.children.add(unit)

        for child in reparented_children:
            child.exclusive_qsa_blocks = [
                b for b in child.exclusive_qsa_blocks if b.block_id not in candidate_ids
            ]
            old_parent = child.parent
            if old_parent is not None and old_parent is not unit:
                old_parent.children.discard(child)
            child.parent = unit
            unit.children.add(child)
            child.delta_tokens = max(1, child.num_tokens - unit.num_tokens)
            if child.pin_count == 0 and not child.children and not child.evicted:
                self._push_leaf(child)

        self.hash_to_unit[block_hash] = unit
        self.cached_this_step.add(block_hash)
        self.num_snapshots += 1

        if not unit.children and unit.pin_count == 0:
            self._push_leaf(unit)

        return unit

    def clear_all(self) -> None:
        """Evict all unpinned units (used by BlockPool.reset_prefix_cache)."""
        while True:
            leaves = [
                u
                for u in self.hash_to_unit.values()
                if not u.evicted and u.pin_count == 0 and not u.children
            ]
            if not leaves:
                break
            for leaf in leaves:
                if not leaf.evicted and leaf.pin_count == 0 and not leaf.children:
                    self._evict_unit(leaf)
        self.cached_this_step.clear()
        self._evict_heap.clear()
        self.clock_L = 0.0


class StateTierGDNManager(SingleTypeKVCacheManager):
    """Manages 1 exact FP32 running block per active request for one GDN group.

    Prefix caching is handled externally by `StateTierPool` via 4:1 INT8 resting
    checkpoints; active requests never retain historical Mamba blocks.
    """

    supports_fine_grained_hash_lookup = False

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        block_pool: BlockPool,
        **kwargs: Any,
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self.mamba_cache_mode = "none"

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        return tuple([] for _ in kv_cache_group_ids), 0

    def _claim_running_block(
        self, request_id: str, record_for_zeroing: bool = True
    ) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        if req_blocks:
            return []
        new_blocks = self.block_pool.get_new_blocks(1)
        req_blocks.extend(new_blocks)
        if self._record_new_block_ids and record_for_zeroing:
            self.new_block_ids.extend(b.block_id for b in new_blocks)
        return new_blocks

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        return 0 if self.req_to_blocks.get(request_id) else 1

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        return

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
    ) -> None:
        self._claim_running_block(request_id, record_for_zeroing)

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        return self._claim_running_block(request_id)

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int] = (),
    ) -> None:
        return

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0


class StateTierPLEManager(SingleTypeKVCacheManager):
    """Zero-block PLE manager that aliases GDN group 0's running block_id.

    PLE stores its 36 KiB conv state in a private dense bank indexed by
    `block_id` completely disjoint from GDN's shared slab. Mirroring GDN
    group 0's exclusive `run_b0` eliminates 1 full 12.1 MiB pool block per
    active request with zero aliasing conflicts.
    """

    supports_fine_grained_hash_lookup = False

    def __init__(
        self,
        kv_cache_spec: MambaSpec,
        block_pool: BlockPool,
        gdn0_manager: StateTierGDNManager,
        **kwargs: Any,
    ) -> None:
        super().__init__(kv_cache_spec, block_pool, **kwargs)
        self.mamba_cache_mode = "none"
        self.gdn0_manager = gdn0_manager

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        kv_cache_spec: KVCacheSpec,
        drop_eagle_block: bool,
        alignment_tokens: int,
        dcp_world_size: int = 1,
        pcp_world_size: int = 1,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        return tuple([] for _ in kv_cache_group_ids), 0

    def get_num_blocks_to_allocate(
        self,
        request_id: str,
        num_tokens: int,
        new_computed_blocks: Sequence[KVCacheBlock],
        total_computed_tokens: int,
        num_local_computed_tokens: int,
        num_tokens_main_model: int,
        apply_admission_cap: bool = False,
        prefill_end: int = 0,
    ) -> int:
        return 0

    def add_local_computed_blocks(
        self,
        request_id: str,
        new_computed_blocks: Sequence[KVCacheBlock],
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
    ) -> None:
        return

    def allocate_external_computed_blocks(
        self,
        request_id: str,
        num_local_computed_tokens: int,
        num_external_computed_tokens: int,
        record_for_zeroing: bool = True,
    ) -> None:
        self._mirror_gdn0_block(request_id)

    def _mirror_gdn0_block(self, request_id: str) -> list[KVCacheBlock]:
        req_blocks = self.req_to_blocks[request_id]
        if req_blocks:
            return []
        gdn0_blocks = self.gdn0_manager.req_to_blocks[request_id]
        assert len(gdn0_blocks) == 1, f"Expected 1 GDN0 running block, got {len(gdn0_blocks)}"
        mirrored = [gdn0_blocks[0]]
        req_blocks.extend(mirrored)
        return mirrored

    def allocate_new_blocks(
        self,
        request_id: str,
        num_tokens: int,
        num_tokens_main_model: int,
    ) -> list[KVCacheBlock]:
        return self._mirror_gdn0_block(request_id)

    def free(self, request_id: str) -> None:
        # Do NOT free to block_pool: GDN group 0 owns run_b0's ref_cnt!
        self.req_to_blocks.pop(request_id, None)
        self.num_cached_block.pop(request_id, None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        # Do NOT return run_b0 for deferred_frees: GDN group 0 already returns it!
        self.req_to_blocks.pop(request_id, None)
        self.num_cached_block.pop(request_id, None)
        return []

    def cache_blocks(
        self,
        request: Request,
        num_tokens: int,
        retention_interval: int | None = None,
        *,
        replay_boundaries: Sequence[int] = (),
    ) -> None:
        return

    def remove_skipped_blocks(
        self,
        request_id: str,
        processed_computed_tokens: int,
        num_prompt_tokens: int | None = None,
    ) -> None:
        return

    def get_num_skipped_tokens(self, num_computed_tokens: int) -> int:
        return 0
