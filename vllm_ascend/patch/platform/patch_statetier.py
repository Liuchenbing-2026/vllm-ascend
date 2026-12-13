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
"""Runtime patches integrating StateTier ("Run Exact, Rest Compressed") with
upstream vLLM core scheduler, block pool, and KV cache manager without
modifying the upstream ``vllm`` repository.

When ``STATETIER_ENABLED`` is disabled (default), all patched hooks have
negligible overhead and preserve upstream vLLM behavior identically.
"""

from collections import deque
from typing import Any

from vllm.platforms.interface import Platform
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.sched.output import SchedulerOutput
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_ascend.core.statetier_pool import is_statetier_enabled


def _install_statetier_patches() -> None:
    if getattr(BlockPool, "_statetier_patched", False):
        return

    # ------------------------------------------------------------------
    # 1. Platform._align_hybrid_block_size: keep mamba_block_size aligned
    #    to cache_config.block_size when StateTier is active.
    # ------------------------------------------------------------------
    _orig_align_hybrid = Platform._align_hybrid_block_size.__func__

    @classmethod  # type: ignore[misc]
    def _statetier_align_hybrid_block_size(cls, vllm_config, *args, **kwargs) -> None:
        _orig_align_hybrid(cls, vllm_config, *args, **kwargs)
        cache_config = vllm_config.cache_config
        if is_statetier_enabled() and cache_config.enable_prefix_caching:
            cache_config.mamba_block_size = cache_config.block_size

    Platform._align_hybrid_block_size = _statetier_align_hybrid_block_size  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # 2. BlockPool: elastic eviction & byte-feasible free-block accounting.
    # ------------------------------------------------------------------
    _orig_bp_init = BlockPool.__init__
    _orig_bp_get_num_free_blocks = BlockPool.get_num_free_blocks
    _orig_bp_get_new_blocks = BlockPool.get_new_blocks
    _orig_bp_reset_prefix_cache = BlockPool.reset_prefix_cache

    def _bp_init(self, *args, **kwargs) -> None:
        _orig_bp_init(self, *args, **kwargs)
        self.statetier_pool: Any = None

    def _bp_get_num_free_blocks(self) -> int:
        free = _orig_bp_get_num_free_blocks(self)
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            free += pool.num_evictable_blocks()
        return free

    def _bp_get_new_blocks(self, num_blocks: int):
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            if num_blocks > self.get_num_free_blocks():
                raise ValueError(
                    f"Cannot get {num_blocks} free blocks from the pool"
                )
            if self.free_block_queue.num_free_blocks < num_blocks:
                pool.evict_until_free(num_blocks)
        return _orig_bp_get_new_blocks(self, num_blocks)

    def _bp_reset_prefix_cache(self) -> bool:
        pool = getattr(self, "statetier_pool", None)
        if pool is not None:
            pool.clear_all()
        return _orig_bp_reset_prefix_cache(self)

    BlockPool.__init__ = _bp_init  # type: ignore[method-assign]
    BlockPool.get_num_free_blocks = _bp_get_num_free_blocks  # type: ignore[method-assign]
    BlockPool.get_new_blocks = _bp_get_new_blocks  # type: ignore[method-assign]
    BlockPool.reset_prefix_cache = _bp_reset_prefix_cache  # type: ignore[method-assign]
    BlockPool._statetier_patched = True  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 3. SchedulerOutput: default attributes for restore/snapshot ops.
    #    SchedulerOutput is a standard @dataclass pickled via __dict__.
    # ------------------------------------------------------------------
    if not hasattr(SchedulerOutput, "statetier_restores"):
        SchedulerOutput.statetier_restores = None  # type: ignore[attr-defined]
    if not hasattr(SchedulerOutput, "statetier_snapshots"):
        SchedulerOutput.statetier_snapshots = None  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 4. KVCacheManager: pin matched resting checkpoint before allocation,
    #    emit restore op on success, abort on failure, and emit snapshot op
    #    when crossing a committable block boundary.
    # ------------------------------------------------------------------
    _orig_allocate_slots = KVCacheManager.allocate_slots

    def _kv_allocate_slots(
        self,
        request,
        num_new_tokens: int,
        num_new_computed_tokens: int = 0,
        new_computed_blocks=None,
        num_lookahead_tokens: int = 0,
        num_external_computed_tokens: int = 0,
        delay_cache_blocks: bool = False,
        num_encoder_tokens: int = 0,
        full_sequence_must_fit: bool = False,
        reserved_blocks: int = 0,
        has_scheduled_reqs: bool = True,
        skip_zeroing_group_ids: tuple[int, ...] = (),
    ):
        st_pin_fn = getattr(self.coordinator, "statetier_try_pin_hit", None)
        st_hit_unit = (
            st_pin_fn(request, num_new_computed_tokens)
            if st_pin_fn is not None and num_new_computed_tokens > 0
            else None
        )
        num_local_computed_tokens = (
            request.num_computed_tokens + num_new_computed_tokens
        )
        total_computed_tokens = min(
            num_local_computed_tokens + num_external_computed_tokens,
            self.max_model_len,
        )
        try:
            res = _orig_allocate_slots(
                self,
                request,
                num_new_tokens,
                num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=num_lookahead_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                delay_cache_blocks=delay_cache_blocks,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )
        except Exception:
            if st_hit_unit is not None:
                self.coordinator.statetier_abort_hit(st_hit_unit)
            raise

        if res is None:
            if st_hit_unit is not None:
                self.coordinator.statetier_abort_hit(st_hit_unit)
            return None

        if st_hit_unit is not None:
            self.coordinator.statetier_emit_restore(request.request_id, st_hit_unit)

        if not delay_cache_blocks and num_new_tokens > 0:
            st_snap_fn = getattr(self.coordinator, "statetier_maybe_snapshot", None)
            if st_snap_fn is not None:
                num_tokens_to_cache = min(
                    total_computed_tokens + num_new_tokens,
                    request.num_tokens,
                )
                st_snap_fn(
                    request,
                    step_end_tokens=total_computed_tokens + num_new_tokens,
                    num_tokens_to_cache=num_tokens_to_cache,
                )
        return res

    def _kv_take_statetier_ops(
        self,
    ) -> tuple[list[tuple[int, ...]], list[tuple[int, ...]], list]:
        take_fn = getattr(self.coordinator, "take_statetier_ops", None)
        if take_fn is None:
            return [], [], []
        return take_fn()

    def _kv_unpin_statetier_units(self, units: list) -> None:
        pool = getattr(self.block_pool, "statetier_pool", None)
        if pool is not None:
            for unit in units:
                pool.unpin_unit(unit)

    KVCacheManager.allocate_slots = _kv_allocate_slots  # type: ignore[method-assign]
    KVCacheManager.take_statetier_ops = _kv_take_statetier_ops  # type: ignore[attr-defined]
    KVCacheManager.unpin_statetier_units = _kv_unpin_statetier_units  # type: ignore[attr-defined]

    # ------------------------------------------------------------------
    # 5. Scheduler: enable block-aligned prefill splits, attach per-step
    #    restore/snapshot ops to SchedulerOutput, and fence unpins on
    #    processed_step_seq for async scheduling safety.
    # ------------------------------------------------------------------
    _orig_sched_init = Scheduler.__init__
    _orig_sched_schedule = Scheduler.schedule
    _orig_sched_update_from_output = Scheduler.update_from_output

    def _sched_init(self, *args, **kwargs) -> None:
        _orig_sched_init(self, *args, **kwargs)
        self.deferred_statetier_unpins: deque[tuple[int, list]] = deque()
        if (
            self.has_mamba_layers
            and is_statetier_enabled()
            and self.cache_config.enable_prefix_caching
        ):
            self.need_mamba_block_aligned_split = True
            self.mamba_partial_cache_hit = (
                self.need_mamba_block_aligned_split
                and self.hash_block_size < self.block_size
                and self.kv_cache_manager.coordinator.enable_partial_hash_hits
            )
            self.mamba_shared_prefix_checkpoint = (
                self.mamba_partial_cache_hit
                and self.kv_cache_manager.mamba_shared_prefix_checkpoint
            )

    def _sched_schedule(self, *args, **kwargs):
        scheduler_output = _orig_sched_schedule(self, *args, **kwargs)
        take_fn = getattr(self.kv_cache_manager, "take_statetier_ops", None)
        if take_fn is not None:
            st_restores, st_snapshots, st_pinned_units = take_fn()
            if st_pinned_units:
                # _orig_sched_schedule already incremented sched_step_seq for
                # non-empty steps when defer_block_free is True.
                fence_seq = (
                    self.sched_step_seq
                    if (
                        self.defer_block_free
                        and scheduler_output.total_num_scheduled_tokens > 0
                    )
                    else 0
                )
                self.deferred_statetier_unpins.append((fence_seq, st_pinned_units))
            if st_restores:
                scheduler_output.statetier_restores = st_restores
            if st_snapshots:
                scheduler_output.statetier_snapshots = st_snapshots
        return scheduler_output

    def _sched_drain_deferred_statetier_unpins(self) -> None:
        while self.deferred_statetier_unpins:
            fence, _ = self.deferred_statetier_unpins[0]
            if self.defer_block_free and fence > self.processed_step_seq:
                break
            _, units = self.deferred_statetier_unpins.popleft()
            self.kv_cache_manager.unpin_statetier_units(units)

    def _sched_update_from_output(self, *args, **kwargs):
        res = _orig_sched_update_from_output(self, *args, **kwargs)
        if getattr(self, "deferred_statetier_unpins", None):
            self._drain_deferred_statetier_unpins()
        return res

    Scheduler.__init__ = _sched_init  # type: ignore[method-assign]
    Scheduler.schedule = _sched_schedule  # type: ignore[method-assign]
    Scheduler.update_from_output = _sched_update_from_output  # type: ignore[method-assign]
    Scheduler._drain_deferred_statetier_unpins = _sched_drain_deferred_statetier_unpins  # type: ignore[attr-defined]


_install_statetier_patches()
