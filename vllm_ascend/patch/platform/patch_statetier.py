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
"""Runtime patches and coordinator mixin integrating StateTier with upstream vLLM.

Supports both upstream vLLM pins tracked by vLLM Ascend ``main`` via
``vllm_version_is("0.34.0")``:
- ``vllm-release-tag.commit`` (``v0.34.0``): wraps ``Platform._align_hybrid_block_size``
  and enables block-aligned splitting under ``mamba_cache_mode="none"``.
- ``vllm-main-verified.commit`` (post-``v0.34.0``): wraps ``MambaManager`` sizing
  for 1 exact FP32 slot/req and swaps managers inside ``_NativeHybridKVCacheCoordinator``.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from vllm.logger import logger
from vllm.platforms.interface import Platform
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    BlockHashList,
    KVCacheBlock,
    resolve_block_hashes,
)
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.kv_cache_interface import KVCacheConfig, MambaSpec

from vllm_ascend.ascend_config import is_statetier_enabled
from vllm_ascend.core.kv_cache_compat import get_group_layer_layouts
from vllm_ascend.utils import vllm_version_is

if vllm_version_is("0.34.0"):
    from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs


def _unwrap_spec_v034(spec: Any) -> Any:
    if vllm_version_is("0.34.0") and isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec


def _identify_statetier_groups(
    kv_cache_config: KVCacheConfig,
) -> tuple[list[int], list[int], int | None]:
    """Identify GDN (2-tensor Mamba), PLE (1-tensor Mamba), and full-attention group IDs."""
    gdn_gids: list[int] = []
    ple_gids: list[int] = []
    qsa_gid: int | None = None
    for i, group in enumerate(kv_cache_config.kv_cache_groups):
        first_spec = next(iter(get_group_layer_layouts(group).values()), None)
        if isinstance(first_spec, MambaSpec):
            if len(first_spec.shapes) == 2:
                gdn_gids.append(i)
            elif len(first_spec.shapes) == 1:
                ple_gids.append(i)
        elif qsa_gid is None:
            if vllm_version_is("0.34.0"):
                if isinstance(first_spec, FullAttentionSpec):
                    qsa_gid = i
            elif issubclass(group.manager_cls, FullAttentionManager):
                qsa_gid = i
    return gdn_gids, ple_gids, qsa_gid


class _StateTierCoordinatorMixin:
    """Shared StateTier lifecycle mixin for both v0.34.0 and vLLM main coordinators."""

    block_pool: Any
    kv_cache_config: Any
    single_type_managers: tuple[Any, ...]
    group_block_sizes: tuple[int, ...]
    attention_groups: list[Any]
    scheduler_block_size: Any
    retention_interval: Any
    enable_partial_hash_hits: bool
    statetier_pool: Any
    _statetier_gdn_gids: list[int]
    _statetier_ple_gids: list[int]
    _statetier_qsa_gid: int | None
    _pending_st_restores: list[tuple[int, ...]]
    _pending_st_snapshots: list[tuple[int, ...]]
    _pending_st_pinned_units: list[Any]

    def _init_statetier_defaults(self) -> None:
        self.statetier_pool = None
        self._statetier_gdn_gids = []
        self._statetier_ple_gids = []
        self._statetier_qsa_gid = None
        self._pending_st_restores = []
        self._pending_st_snapshots = []
        self._pending_st_pinned_units = []

    def _try_init_statetier_pool(
        self,
        kv_cache_config: KVCacheConfig,
        hash_block_size: int,
    ) -> tuple[list[int], list[int], int | None]:
        if not is_statetier_enabled():
            return [], [], None
        gdn_gids, ple_gids, qsa_gid = _identify_statetier_groups(kv_cache_config)
        if not gdn_gids or qsa_gid is None:
            return [], [], None

        from vllm_ascend.core.statetier_pool import StateTierPool
        from vllm_ascend.ops.triton.mamba.statetier import compute_statetier_slab_capacity

        slab_capacity = compute_statetier_slab_capacity(kv_cache_config)
        if slab_capacity is None or slab_capacity < 1:
            return [], [], None

        gdn0_group = kv_cache_config.kv_cache_groups[gdn_gids[0]]
        gdn0_bs = (
            _unwrap_spec_v034(gdn0_group.kv_cache_spec).block_size
            if vllm_version_is("0.34.0")
            else gdn0_group.block_size
        )
        self.statetier_pool = StateTierPool(
            block_pool=self.block_pool,
            num_gdn_groups=len(gdn_gids),
            slab_capacity=slab_capacity,
            block_size=gdn0_bs,
            hash_block_size=hash_block_size,
        )
        self.block_pool.statetier_pool = self.statetier_pool
        self._statetier_gdn_gids = gdn_gids
        self._statetier_ple_gids = ple_gids
        self._statetier_qsa_gid = qsa_gid
        logger.info(
            "StateTier active: gdn_gids=%s, ple_gids=%s, qsa_gid=%d, slab_capacity=%d",
            gdn_gids,
            ple_gids,
            qsa_gid,
            slab_capacity,
        )
        return gdn_gids, ple_gids, qsa_gid

    def _init_statetier_v034(
        self,
        kv_cache_config: KVCacheConfig,
        enable_caching: bool,
        hash_block_size: int,
        extra_mgr_kwargs: dict[str, Any],
    ) -> None:
        self._init_statetier_defaults()
        if not enable_caching:
            return
        gdn_gids, ple_gids, _ = self._try_init_statetier_pool(kv_cache_config, hash_block_size)
        if self.statetier_pool is None:
            return
        from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager

        managers = list(self.single_type_managers)
        for gid in gdn_gids:
            spec = _unwrap_spec_v034(kv_cache_config.kv_cache_groups[gid].kv_cache_spec)
            managers[gid] = StateTierGDNManager(
                spec,
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=gid,
                dcp_world_size=1,
                pcp_world_size=1,
                **extra_mgr_kwargs,
            )
        if ple_gids:
            gdn0_mgr = managers[gdn_gids[0]]
            ple_kwargs = {**extra_mgr_kwargs, "needs_kv_cache_zeroing": False}
            for gid in ple_gids:
                spec = _unwrap_spec_v034(kv_cache_config.kv_cache_groups[gid].kv_cache_spec)
                managers[gid] = StateTierPLEManager(
                    spec,
                    block_pool=self.block_pool,
                    gdn0_manager=gdn0_mgr,
                    enable_caching=enable_caching,
                    kv_cache_group_id=gid,
                    dcp_world_size=1,
                    pcp_world_size=1,
                    **ple_kwargs,
                )
        self.single_type_managers = tuple(managers)
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)

    def _init_statetier_native(
        self,
        kv_cache_config: KVCacheConfig,
        enable_caching: bool,
        hash_block_size: int,
    ) -> None:
        self._init_statetier_defaults()
        if not enable_caching:
            return
        gdn_gids, ple_gids, _ = self._try_init_statetier_pool(kv_cache_config, hash_block_size)
        if self.statetier_pool is None:
            return
        from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager

        managers = list(self.single_type_managers)
        for gid in gdn_gids:
            managers[gid] = StateTierGDNManager(
                kv_cache_config.kv_cache_groups[gid],
                block_pool=self.block_pool,
                enable_caching=enable_caching,
                kv_cache_group_id=gid,
                scheduler_block_size=self.scheduler_block_size,
                dcp_world_size=1,
                needs_kv_cache_zeroing=kv_cache_config.needs_kv_cache_zeroing,
                retention_interval=self.retention_interval,
            )
        if ple_gids:
            gdn0_mgr = managers[gdn_gids[0]]
            for gid in ple_gids:
                managers[gid] = StateTierPLEManager(
                    kv_cache_config.kv_cache_groups[gid],
                    block_pool=self.block_pool,
                    gdn0_manager=gdn0_mgr,
                    enable_caching=enable_caching,
                    kv_cache_group_id=gid,
                    scheduler_block_size=self.scheduler_block_size,
                    dcp_world_size=1,
                    needs_kv_cache_zeroing=False,
                    retention_interval=self.retention_interval,
                )
        self.single_type_managers = tuple(managers)
        self.group_block_sizes = tuple(m.block_size for m in self.single_type_managers)
        self.enable_partial_hash_hits = False
        alignment = self._cache_hit_alignment_tokens  # type: ignore[attr-defined]
        for manager in self.single_type_managers:
            manager.cache_hit_alignment_tokens = alignment

    def new_step_starts(self) -> None:
        super().new_step_starts()  # type: ignore[misc]
        if self.statetier_pool is not None:
            self.statetier_pool.new_step_starts()

    def _lookup_statetier_hit_length(self, block_hashes: BlockHashList, max_length: int) -> int:
        pool = self.statetier_pool
        if pool is None or max_length <= 0:
            return 0
        st_bs = pool.block_size
        max_blocks = max_length // st_bs
        if max_blocks <= 0:
            return 0
        resolved = resolve_block_hashes(block_hashes, pool.hash_block_size, st_bs)
        for idx in range(min(max_blocks, len(resolved)) - 1, -1, -1):
            if pool.lookup(resolved[idx]) is not None:
                return (idx + 1) * st_bs
        return 0

    def _statetier_find_longest_cache_hit_native(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int, int]:
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        hit_length = max_cache_hit_length
        longest_hit_length = 0
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups
        gdn_set, ple_set = set(self._statetier_gdn_gids), set(self._statetier_ple_gids)

        while True:
            curr_hit_length = hit_length
            for manager_config, block_size, group_ids in self.attention_groups:
                if all(gid in ple_set for gid in group_ids):
                    for gid in group_ids:
                        hit_blocks_by_group[gid] = []
                    continue
                if any(gid in gdn_set for gid in group_ids):
                    _new_hit_length = self._lookup_statetier_hit_length(block_hashes, curr_hit_length)
                    hit_blocks: tuple[list[KVCacheBlock], ...] = tuple([] for _ in group_ids)
                else:
                    manager_cls = manager_config.manager_cls
                    first_gid = group_ids[0]
                    if issubclass(manager_cls, FullAttentionManager) and hit_blocks_by_group[first_gid] is not None:
                        continue
                    hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                        block_hashes=block_hashes,
                        max_length=curr_hit_length,
                        kv_cache_group_ids=group_ids,
                        block_pool=self.single_type_managers[first_gid].block_pool,
                        block_size=block_size,
                        manager_config=manager_config,
                        alignment_tokens=self._cache_hit_alignment_tokens,  # type: ignore[attr-defined]
                        dcp_world_size=self.single_type_managers[first_gid].dcp_world_size,
                        num_request_tokens=num_request_tokens,
                    )
                curr_hit_length = _new_hit_length
                for gid, blks in zip(group_ids, hit_blocks):
                    hit_blocks_by_group[gid] = blks
                longest_hit_length = max(longest_hit_length, curr_hit_length)
            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length

        for group in self.attention_groups:
            if not issubclass(group.manager_cls, FullAttentionManager):
                continue
            manager = self.single_type_managers[group.group_ids[0]]
            if manager.retains_longer_hit:
                continue
            num_blocks = cdiv(hit_length, manager.block_size)
            for gid in group.group_ids:
                if (blks := hit_blocks_by_group[gid]) is not None:
                    del blks[num_blocks:]

        cache_hit_blocks = tuple(blks if blks is not None else [] for blks in hit_blocks_by_group)
        return cache_hit_blocks, hit_length, longest_hit_length - hit_length

    def _statetier_find_longest_cache_hit_per_group_native(
        self,
        block_hashes: list[BlockHash],
        max_cache_hit_length: int,
        num_request_tokens: int | None = None,
    ) -> tuple[tuple[list[KVCacheBlock], ...], tuple[int, ...]]:
        if num_request_tokens is None:
            num_request_tokens = max_cache_hit_length + 1
        num_groups = len(self.kv_cache_config.kv_cache_groups)
        hit_blocks: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
        hit_lengths: list[int] = [0] * num_groups
        st_gids = set(self._statetier_gdn_gids) | set(self._statetier_ple_gids)
        st_hit: int | None = None

        for manager_config, block_size, group_ids in self.attention_groups:
            if any(gid in st_gids for gid in group_ids):
                if st_hit is None:
                    st_hit = self._lookup_statetier_hit_length(block_hashes, max_cache_hit_length)
                for gid in group_ids:
                    hit_lengths[gid] = st_hit
                continue
            manager = self.single_type_managers[group_ids[0]]
            blocks, group_hit = manager_config.manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,
                max_length=max_cache_hit_length,
                kv_cache_group_ids=group_ids,
                block_pool=manager.block_pool,
                block_size=block_size,
                manager_config=manager_config,
                alignment_tokens=self._cache_hit_alignment_tokens,  # type: ignore[attr-defined]
                dcp_world_size=manager.dcp_world_size,
                num_request_tokens=num_request_tokens,
            )
            for gid, blks in zip(group_ids, blocks):
                hit_blocks[gid] = blks
                hit_lengths[gid] = group_hit
        return tuple(hit_blocks), tuple(hit_lengths)

    def statetier_try_pin_hit(self, request: Any, num_new_computed_tokens: int) -> Any:
        pool = self.statetier_pool
        if pool is None or num_new_computed_tokens <= 0 or num_new_computed_tokens % pool.block_size != 0:
            return None
        resolved = resolve_block_hashes(request.block_hashes, pool.hash_block_size, pool.block_size)
        blk_idx = num_new_computed_tokens // pool.block_size - 1
        if blk_idx < 0 or blk_idx >= len(resolved):
            return None
        unit = pool.lookup(resolved[blk_idx])
        if unit is None:
            return None
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        return unit

    def statetier_abort_hit(self, unit: Any) -> None:
        pool = self.statetier_pool
        if pool is None or unit is None:
            return
        pool.unpin_unit(unit)
        for idx in range(len(self._pending_st_pinned_units) - 1, -1, -1):
            if self._pending_st_pinned_units[idx] is unit:
                self._pending_st_pinned_units.pop(idx)
                break

    def statetier_emit_restore(self, request_id: str, unit: Any) -> None:
        pool = self.statetier_pool
        if pool is None or unit is None:
            return
        pool.on_hit(unit)
        run_blks = [
            self.single_type_managers[g].req_to_blocks[request_id][0].block_id for g in self._statetier_gdn_gids
        ]
        ckpt_blks = [b.block_id for b in unit.slab.blocks]
        self._pending_st_restores.append((*run_blks, *ckpt_blks, unit.sub_slot))

    def statetier_maybe_snapshot(self, request: Any, step_end_tokens: int, num_tokens_to_cache: int) -> None:
        pool = self.statetier_pool
        if pool is None or self._statetier_qsa_gid is None:
            return
        st_bs = pool.block_size
        if step_end_tokens <= 0 or step_end_tokens % st_bs != 0 or step_end_tokens > num_tokens_to_cache:
            return
        resolved = resolve_block_hashes(request.block_hashes, pool.hash_block_size, st_bs)
        blk_idx = step_end_tokens // st_bs - 1
        if blk_idx < 0 or blk_idx >= len(resolved) or pool.has_hash(resolved[blk_idx]):
            return
        qsa_blocks = self.single_type_managers[self._statetier_qsa_gid].req_to_blocks.get(request.request_id)
        if not qsa_blocks or len(qsa_blocks) < blk_idx + 1:
            return
        run_blks: list[int] = []
        for g in self._statetier_gdn_gids:
            g_blks = self.single_type_managers[g].req_to_blocks.get(request.request_id)
            if not g_blks:
                return
            run_blks.append(g_blks[0].block_id)

        unit = pool.create_checkpoint(resolved[blk_idx], step_end_tokens, qsa_blocks, request.block_hashes)
        if unit is None:
            return
        pool.pin_unit(unit)
        self._pending_st_pinned_units.append(unit)
        self._pending_st_snapshots.append((*run_blks, *(b.block_id for b in unit.slab.blocks), unit.sub_slot))

    def take_statetier_ops(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
        res = (self._pending_st_restores, self._pending_st_snapshots, self._pending_st_pinned_units)
        self._pending_st_restores = []
        self._pending_st_snapshots = []
        self._pending_st_pinned_units = []
        return res


def _patch_platform_align_v034() -> None:
    _orig = Platform._align_hybrid_block_size.__func__  # type: ignore[attr-defined]

    @classmethod  # type: ignore[misc]
    def _st_align(cls, vllm_config, *args, **kwargs) -> None:
        _orig(cls, vllm_config, *args, **kwargs)
        if is_statetier_enabled(vllm_config) and vllm_config.cache_config.enable_prefix_caching:
            vllm_config.cache_config.mamba_block_size = vllm_config.cache_config.block_size

    Platform._align_hybrid_block_size = _st_align  # type: ignore[assignment]


def _patch_mamba_sizing_main() -> None:
    _orig_alloc = MambaManager.max_allocated_blocks_per_request.__func__  # type: ignore[attr-defined]
    _orig_num = MambaManager.max_num_blocks_per_req.__func__  # type: ignore[attr-defined]

    @classmethod  # type: ignore[misc]
    def _st_max_alloc(cls, config, block_size, dcp_sharded, vllm_config) -> int:
        if is_statetier_enabled(vllm_config) and vllm_config.cache_config.enable_prefix_caching:
            return 1 + int(getattr(config.params, "num_speculative_blocks", 0))
        return _orig_alloc(cls, config, block_size, dcp_sharded, vllm_config)

    @classmethod  # type: ignore[misc]
    def _st_max_num(cls, config, block_size, dcp_sharded, vllm_config, max_len) -> int:
        if is_statetier_enabled(vllm_config) and vllm_config.cache_config.enable_prefix_caching:
            return 1 + int(getattr(config.params, "num_speculative_blocks", 0))
        return _orig_num(cls, config, block_size, dcp_sharded, vllm_config, max_len)

    MambaManager.max_allocated_blocks_per_request = _st_max_alloc  # type: ignore[assignment]
    MambaManager.max_num_blocks_per_req = _st_max_num  # type: ignore[assignment]


def _patch_mamba_manager_init() -> None:
    _orig_init = MambaManager.__init__

    def _st_mamba_init(self, *args, **kwargs) -> None:
        if kwargs.get("enable_caching") and is_statetier_enabled():
            kwargs = {**kwargs, "enable_caching": False}
        _orig_init(self, *args, **kwargs)

    MambaManager.__init__ = _st_mamba_init  # type: ignore[method-assign]


def _patch_block_pool() -> None:
    _orig_init = BlockPool.__init__
    _orig_free = BlockPool.get_num_free_blocks
    _orig_new = BlockPool.get_new_blocks
    _orig_reset = BlockPool.reset_prefix_cache

    def _bp_init(self, *args, **kwargs) -> None:
        _orig_init(self, *args, **kwargs)
        self.statetier_pool = None

    def _bp_free(self) -> int:
        pool = getattr(self, "statetier_pool", None)
        return _orig_free(self) + (pool.num_evictable_blocks() if pool is not None else 0)

    def _bp_new(self, num_blocks: int):
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            if num_blocks > self.get_num_free_blocks():
                raise ValueError(f"Cannot get {num_blocks} free blocks from the pool")
            if self.free_block_queue.num_free_blocks < num_blocks:
                pool.evict_until_free(num_blocks)
        return _orig_new(self, num_blocks)

    def _bp_reset(self) -> bool:
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            pool.clear_all()
        return _orig_reset(self)

    BlockPool.__init__ = _bp_init  # type: ignore[method-assign]
    BlockPool.get_num_free_blocks = _bp_free  # type: ignore[method-assign]
    BlockPool.get_new_blocks = _bp_new  # type: ignore[method-assign]
    BlockPool.reset_prefix_cache = _bp_reset  # type: ignore[method-assign]


def _patch_kv_cache_manager() -> None:
    _orig_alloc = KVCacheManager.allocate_slots

    def _kv_alloc(self, request, num_new_tokens: int, num_new_computed_tokens: int = 0, *args, **kwargs):
        st_pin = getattr(self.coordinator, "statetier_try_pin_hit", None)
        st_unit = st_pin(request, num_new_computed_tokens) if st_pin and num_new_computed_tokens > 0 else None
        num_ext = kwargs.get("num_external_computed_tokens", 0)
        delay_cache = kwargs.get("delay_cache_blocks", False)
        total_comp = min(request.num_computed_tokens + num_new_computed_tokens + num_ext, self.max_model_len)
        try:
            res = _orig_alloc(self, request, num_new_tokens, num_new_computed_tokens, *args, **kwargs)
        except Exception:
            if st_unit is not None:
                self.coordinator.statetier_abort_hit(st_unit)
            raise
        if res is None:
            if st_unit is not None:
                self.coordinator.statetier_abort_hit(st_unit)
            return None
        if st_unit is not None:
            self.coordinator.statetier_emit_restore(request.request_id, st_unit)
        if not delay_cache and num_new_tokens > 0:
            st_snap = getattr(self.coordinator, "statetier_maybe_snapshot", None)
            if st_snap is not None:
                step_end = total_comp + num_new_tokens
                st_snap(request, step_end_tokens=step_end, num_tokens_to_cache=min(step_end, request.num_tokens))
        return res

    def _kv_take(self) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list[Any]]:
        take_fn = getattr(self.coordinator, "take_statetier_ops", None)
        return take_fn() if take_fn is not None else ([], [], [])

    def _kv_unpin(self, units: list[Any]) -> None:
        pool = getattr(self.block_pool, "statetier_pool", None)
        if pool is not None:
            for unit in units:
                pool.unpin_unit(unit)

    KVCacheManager.allocate_slots = _kv_alloc  # type: ignore[method-assign]
    KVCacheManager.take_statetier_ops = _kv_take  # type: ignore[attr-defined]
    KVCacheManager.unpin_statetier_units = _kv_unpin  # type: ignore[attr-defined]


def _patch_scheduler() -> None:
    _orig_init = Scheduler.__init__
    _orig_sched = Scheduler.schedule
    _orig_update = Scheduler.update_from_output

    def _sched_init(self, *args, **kwargs) -> None:
        _orig_init(self, *args, **kwargs)
        self.deferred_statetier_unpins = deque()
        if self.has_mamba_layers and is_statetier_enabled(self.vllm_config) and self.cache_config.enable_prefix_caching:
            self.need_mamba_block_aligned_split = True
            if vllm_version_is("0.34.0"):
                self.mamba_partial_cache_hit = (
                    self.hash_block_size < self.block_size
                    and self.kv_cache_manager.coordinator.enable_partial_hash_hits
                )
                self.mamba_shared_prefix_checkpoint = (
                    self.mamba_partial_cache_hit and self.kv_cache_manager.mamba_shared_prefix_checkpoint
                )
            else:
                from vllm_ascend.core.statetier_pool import StateTierGDNManager, StateTierPLEManager

                self.mamba_has_prefill_checkpoint_blocks = False
                self.mamba_prefill_checkpoint_alignment = None
                num_spec_toks = 1 + self.num_spec_tokens + self.num_lookahead_tokens if self.num_spec_tokens else 0
                self._spec_decode_step_blocks = sum(
                    cdiv(num_spec_toks, m.block_size)
                    for m in self.kv_cache_manager.coordinator.single_type_managers
                    if not isinstance(m, (MambaManager, StateTierGDNManager, StateTierPLEManager))
                )

    def _sched_schedule(self, *args, **kwargs):
        out = _orig_sched(self, *args, **kwargs)
        take_fn = getattr(self.kv_cache_manager, "take_statetier_ops", None)
        if take_fn is not None:
            restores, snapshots, pinned = take_fn()
            if pinned:
                fence = self.sched_step_seq if (self.defer_block_free and out.total_num_scheduled_tokens > 0) else 0
                self.deferred_statetier_unpins.append((fence, pinned))
            if restores:
                out.statetier_restores = restores
            if snapshots:
                out.statetier_snapshots = snapshots
        return out

    def _sched_update(self, *args, **kwargs):
        res = _orig_update(self, *args, **kwargs)
        while getattr(self, "deferred_statetier_unpins", None):
            fence, _ = self.deferred_statetier_unpins[0]
            if self.defer_block_free and fence > self.processed_step_seq:
                break
            _, units = self.deferred_statetier_unpins.popleft()
            self.kv_cache_manager.unpin_statetier_units(units)
        return res

    Scheduler.__init__ = _sched_init  # type: ignore[method-assign]
    Scheduler.schedule = _sched_schedule  # type: ignore[method-assign]
    Scheduler.update_from_output = _sched_update  # type: ignore[method-assign]


def _install_statetier_patches() -> None:
    if getattr(BlockPool, "_statetier_patched", False):
        return
    if vllm_version_is("0.34.0"):
        _patch_platform_align_v034()
    else:
        _patch_mamba_sizing_main()
    _patch_mamba_manager_init()
    _patch_block_pool()
    if not hasattr(SchedulerOutput, "statetier_restores"):
        SchedulerOutput.statetier_restores = None  # type: ignore[attr-defined]
    if not hasattr(SchedulerOutput, "statetier_snapshots"):
        SchedulerOutput.statetier_snapshots = None  # type: ignore[attr-defined]
    _patch_kv_cache_manager()
    _patch_scheduler()
    BlockPool._statetier_patched = True  # type: ignore[attr-defined]


_install_statetier_patches()
