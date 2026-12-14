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
   + BF16 conv + BF16 PLE conv inside dynamically borrowed multi-block slabs
   (``StateTierSlab``), packing ``slab_capacity`` (4 on Qwen4-35B-A3B TP=1/TP=2)
   full checkpoints per slab (0.75 pool blocks per full 30-GDN + 1-PLE
   checkpoint).

3. Elastic Unified Pool & Byte-Feasible Admission:
   Slabs are borrowed from and returned to the shared ``BlockPool`` on demand
   with zero static partitioning. ``BlockPool.get_num_free_blocks()`` accounts
   for all reclaimable checkpoint units (both exclusive QSA KV blocks and
   reclaimable slab blocks).

4. Value-Aware Coupled Eviction (Log-Damped GreedyDual-Size):
   Each resting checkpoint is coupled with its exclusive QSA KV blocks in a
   prefix tree (``StateTierCheckpointUnit``). Eviction selects the unpinned leaf
   minimizing ``H(u) = L_acc(u) + (1 + log2(n(u))) * Delta(u) / b(u)`` and
   atomically frees its exclusive QSA KV blocks and slab slot (returning the
   slab's blocks to ``BlockPool`` when the slab empties).
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from vllm.logger import logger
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.core.single_type_kv_cache_manager import SingleTypeKVCacheManager
from vllm.v1.request import Request

from vllm_ascend.ascend_config import is_statetier_enabled

__all__ = [
    "StateTierCheckpointUnit",
    "StateTierGDNManager",
    "StateTierPLEManager",
    "StateTierPool",
    "StateTierSlab",
    "is_statetier_enabled",
]


@dataclass
class StateTierSlab:
    """Dynamically borrowed group of ``num_gdn_groups`` pool blocks packing
    ``capacity`` resting INT8 checkpoints (sub_slots ``0..capacity-1``)."""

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
        delta_tokens: int,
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
        self.delta_tokens = max(1, delta_tokens)
        self.restore_count = 1
        self.l_acc = l_acc
        self.pin_count = 0
        self.evicted = False
        self.heap_version = 0

    def footprint_blocks(self, state_block_cost: float) -> float:
        return float(len(self.exclusive_qsa_blocks)) + state_block_cost

    def priority(self, state_block_cost: float) -> float:
        # StateTier Eq. (2) with log-damped frequency n_eff = 1 + log2(n(u)):
        # preserves GreedyDual-Size hot-vs-cold ranking while ensuring idle
        # checkpoints from prior workload phases age out smoothly.
        b = max(self.footprint_blocks(state_block_cost), 0.25)
        n_eff = 1.0 + math.log2(max(self.restore_count, 1))
        return self.l_acc + (n_eff * self.delta_tokens) / b


class StateTierPool:
    """Elastic pool managing 4:1 packed INT8 resting checkpoints and coupled
    GreedyDual-Size eviction over the shared ``BlockPool``."""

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
        """Record a successful restore hit, refreshing GreedyDual-Size priority."""
        unit.restore_count += 1
        unit.l_acc = self.clock_L
        self.num_restores += 1
        if not unit.evicted and not unit.children and unit.pin_count == 0:
            self._push_leaf(unit)

    def _push_leaf(self, unit: StateTierCheckpointUnit) -> None:
        unit.heap_version += 1
        prio = unit.priority(self.state_block_cost)
        heapq.heappush(self._evict_heap, (prio, unit.unit_id, unit.heap_version, unit))

    def _collect_protected_units(self) -> set[StateTierCheckpointUnit]:
        """All units that cannot be evicted: pinned units and their ancestors."""
        protected: set[StateTierCheckpointUnit] = set()
        for u in self.pinned_units:
            cur: StateTierCheckpointUnit | None = u
            while cur is not None and cur not in protected:
                protected.add(cur)
                cur = cur.parent
        return protected

    def num_evictable_blocks(self) -> int:
        """Exact number of physical pool blocks reclaimable from unpinned units.

        Included in ``BlockPool.get_num_free_blocks()`` so the admission gate
        and scheduler see full elastic capacity without false preemptions.
        """
        if not self.hash_to_unit:
            return 0
        protected = self._collect_protected_units()
        reclaimable = 0
        # 1. Exclusive QSA KV blocks owned by evictable units that are not held
        #    by any active request (ref_cnt == 1, meaning ONLY our unit holds them).
        for unit in self.hash_to_unit.values():
            if unit in protected or unit.evicted:
                continue
            for blk in unit.exclusive_qsa_blocks:
                if blk.ref_cnt == 1:
                    reclaimable += 1
        # 2. Slabs where EVERY occupied slot belongs to an evictable unit will
        #    return all `num_gdn_groups` slab blocks to BlockPool when emptied.
        for slab in self.slabs.values():
            if slab.used_count == 0:
                continue
            if all(u is None or (u not in protected and not u.evicted) for u in slab.slots):
                reclaimable += len(slab.blocks)
        return reclaimable

    def _pop_evictable_leaf(self) -> StateTierCheckpointUnit | None:
        while self._evict_heap:
            prio, _, ver, unit = heapq.heappop(self._evict_heap)
            if unit.evicted or unit.heap_version != ver:
                continue
            if unit.pin_count > 0 or unit.children:
                continue
            self.clock_L = max(self.clock_L, prio)
            return unit
        return None

    def _evict_unit(self, unit: StateTierCheckpointUnit) -> int:
        """Atomically evict a leaf checkpoint unit and return blocks freed to queue."""
        assert not unit.evicted and not unit.children and unit.pin_count == 0
        unit.evicted = True
        self.num_evictions += 1

        self.hash_to_unit.pop(unit.block_hash, None)
        self.cached_this_step.discard(unit.block_hash)

        # Detach from parent; if parent becomes an unpinned leaf, push to heap.
        parent = unit.parent
        if parent is not None:
            parent.children.discard(unit)
            unit.parent = None
            if not parent.evicted and not parent.children and parent.pin_count == 0:
                self._push_leaf(parent)

        before = self.block_pool.free_block_queue.num_free_blocks

        # Release StateTierPool's ref_cnt on exclusive QSA KV blocks.
        if unit.exclusive_qsa_blocks:
            for blk in unit.exclusive_qsa_blocks:
                if self.qsa_blk_to_unit.get(blk.block_id) is unit:
                    del self.qsa_blk_to_unit[blk.block_id]
            self.block_pool.free_blocks(reversed(unit.exclusive_qsa_blocks))
            unit.exclusive_qsa_blocks.clear()

        # Release sub-slot in slab; if slab is now empty, return its blocks.
        slab = unit.slab
        slab.release_slot(unit.sub_slot)
        if slab.used_count == 0:
            self.partial_slabs.pop(slab.slab_id, None)
            self.slabs.pop(slab.slab_id, None)
            self.block_pool.free_blocks(reversed(slab.blocks))
        else:
            self.partial_slabs[slab.slab_id] = slab

        after = self.block_pool.free_block_queue.num_free_blocks
        return max(0, after - before)

    def evict_until_free(self, target_free_blocks: int) -> int:
        """Evict lowest-priority unpinned leaves until free_block_queue >= target."""
        if self._in_eviction:
            return 0
        self._in_eviction = True
        freed_total = 0
        try:
            while self.block_pool.free_block_queue.num_free_blocks < target_free_blocks:
                victim = self._pop_evictable_leaf()
                if victim is None:
                    break
                freed_total += self._evict_unit(victim)
        finally:
            self._in_eviction = False
        return freed_total

    def _acquire_slab_slot(self) -> tuple[StateTierSlab, int] | None:
        """Find a partial slab slot or dynamically borrow a new slab from BlockPool."""
        if self.partial_slabs:
            best_slab = max(self.partial_slabs.values(), key=lambda s: s.used_count)
            sub_slot = best_slab.alloc_sub_slot()
            return best_slab, sub_slot

        needed = self.num_gdn_groups
        # Only borrow from physically idle free_block_queue (never evict existing
        # resting units just to allocate a new slab if free_block_queue is short,
        # unless we can cleanly allocate without self-thrashing).
        if self.block_pool.free_block_queue.num_free_blocks < needed:
            if self.block_pool.get_num_free_blocks() < needed:
                return None
            self.evict_until_free(needed)
            if self.block_pool.free_block_queue.num_free_blocks < needed:
                return None

        blocks = self.block_pool.free_block_queue.popleft_n(needed)
        for blk in blocks:
            self.block_pool._maybe_evict_cached_block(blk)
            blk.incr_ref()
            blk.reset_hash()

        slab_id = self._next_slab_id
        self._next_slab_id += 1
        slab = StateTierSlab(slab_id=slab_id, blocks=blocks, capacity=self.slab_capacity)
        self.slabs[slab_id] = slab
        self.partial_slabs[slab_id] = slab
        return slab, 0

    def _find_parent_and_split_candidates(
        self,
        num_tokens: int,
        qsa_blocks: Sequence[KVCacheBlock],
        req_block_hashes: BlockHashList,
    ) -> tuple[StateTierCheckpointUnit | None, list[KVCacheBlock], list[StateTierCheckpointUnit]]:
        """Locate the deepest cached ancestor and any deeper descendants to reparent."""
        resolved = resolve_block_hashes(req_block_hashes, self.hash_block_size, self.block_size)
        num_full = num_tokens // self.block_size
        parent: StateTierCheckpointUnit | None = None
        for idx in range(num_full - 2, -1, -1):
            if idx < len(resolved):
                cand = self.hash_to_unit.get(resolved[idx])
                if cand is not None and not cand.evicted:
                    parent = cand
                    break

        parent_blocks = (parent.num_tokens // self.block_size) if parent is not None else 0
        own_qsa: list[KVCacheBlock] = []
        split_children: set[StateTierCheckpointUnit] = set()
        for blk in qsa_blocks[parent_blocks:num_full]:
            if blk.is_null:
                continue
            owner = self.qsa_blk_to_unit.get(blk.block_id)
            if owner is None:
                own_qsa.append(blk)
            elif owner.num_tokens > num_tokens:
                # A deeper checkpoint already owns this prefix block: split it
                # cleanly by moving `blk` up into our new intermediate unit.
                split_children.add(owner)
                own_qsa.append(blk)
        return parent, own_qsa, list(split_children)

    def create_checkpoint(
        self,
        block_hash: BlockHash,
        num_tokens: int,
        qsa_blocks: Sequence[KVCacheBlock],
        req_block_hashes: BlockHashList,
    ) -> StateTierCheckpointUnit | None:
        """Allocate a slab sub-slot and register a new resting checkpoint unit."""
        if block_hash in self.hash_to_unit:
            return None

        acquired = self._acquire_slab_slot()
        if acquired is None:
            self.num_skipped_snapshots += 1
            return None
        slab, sub_slot = acquired

        parent, own_qsa, split_children = self._find_parent_and_split_candidates(
            num_tokens, qsa_blocks, req_block_hashes
        )
        parent_tokens = parent.num_tokens if parent is not None else 0
        delta_tokens = max(1, num_tokens - parent_tokens)

        unit_id = self._next_unit_id
        self._next_unit_id += 1
        unit = StateTierCheckpointUnit(
            unit_id=unit_id,
            block_hash=block_hash,
            num_tokens=num_tokens,
            slab=slab,
            sub_slot=sub_slot,
            parent=parent,
            exclusive_qsa_blocks=own_qsa,
            delta_tokens=delta_tokens,
            l_acc=self.clock_L,
        )

        # Bind slab slot
        slab.bind_slot(sub_slot, unit)
        if slab.used_count >= slab.capacity:
            self.partial_slabs.pop(slab.slab_id, None)

        # Transfer ownership of split blocks (ref_cnt stays 1) and touch brand-new
        # exclusive QSA blocks so BlockPool LRU cannot evict them behind our back.
        own_ids = {b.block_id for b in own_qsa}
        newly_touched: list[KVCacheBlock] = []
        for blk in own_qsa:
            prev_owner = self.qsa_blk_to_unit.get(blk.block_id)
            if prev_owner is None:
                newly_touched.append(blk)
            self.qsa_blk_to_unit[blk.block_id] = unit
        if newly_touched:
            self.block_pool.touch((newly_touched,))

        # Update prefix tree edges
        if parent is not None:
            parent.children.add(unit)
        for child in split_children:
            child.exclusive_qsa_blocks = [b for b in child.exclusive_qsa_blocks if b.block_id not in own_ids]
            if child.parent is not None:
                child.parent.children.discard(child)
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
        """Evict all unpinned units (used by ``BlockPool.reset_prefix_cache``)."""
        while True:
            leaves = [u for u in self.hash_to_unit.values() if not u.evicted and u.pin_count == 0 and not u.children]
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

    Prefix caching is handled externally by ``StateTierPool`` via 4:1 INT8
    resting checkpoints; active requests never retain historical Mamba blocks.
    Supports both vLLM ``v0.34.0`` and vLLM ``main`` coordinator/manager APIs.
    """

    def __init__(
        self,
        kv_cache_spec_or_group: Any,
        block_pool: BlockPool,
        **kwargs: Any,
    ) -> None:
        super().__init__(kv_cache_spec_or_group, block_pool, **kwargs)
        self.mamba_cache_mode = "none"

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        return tuple([] for _ in kv_cache_group_ids), 0

    def _claim_running_block(self, request_id: str, record_for_zeroing: bool = True) -> list[KVCacheBlock]:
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
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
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
        num_tokens_main_model: int = 0,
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
    """Zero-block PLE manager that aliases GDN group 0's running ``block_id``.

    PLE stores its conv state in a private dense bank indexed by ``block_id``
    completely disjoint from GDN's shared slab. Mirroring GDN group 0's
    exclusive ``run_b0`` eliminates 1 full pool block per active request with
    zero aliasing conflicts.
    """

    def __init__(
        self,
        kv_cache_spec_or_group: Any,
        block_pool: BlockPool,
        gdn0_manager: StateTierGDNManager,
        **kwargs: Any,
    ) -> None:
        super().__init__(kv_cache_spec_or_group, block_pool, **kwargs)
        self.mamba_cache_mode = "none"
        self.gdn0_manager = gdn0_manager

    @classmethod
    def find_longest_cache_hit(
        cls,
        block_hashes: BlockHashList,
        max_length: int,
        kv_cache_group_ids: list[int],
        block_pool: BlockPool,
        *args: Any,
        **kwargs: Any,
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
        num_prompt_tokens: int | None = None,
        retention_interval: int | None = None,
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
        num_tokens_main_model: int = 0,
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
        # Do NOT free to block_pool: GDN group 0 owns run_b0's ref_cnt.
        self.req_to_blocks.pop(request_id, None)
        self.num_cached_block.pop(request_id, None)

    def pop_blocks_for_free(self, request_id: str) -> list[KVCacheBlock]:
        # Do NOT return run_b0 for deferred_frees: GDN group 0 already returns it.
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
