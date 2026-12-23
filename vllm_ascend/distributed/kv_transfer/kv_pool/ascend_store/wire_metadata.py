# SPDX-License-Identifier: Apache-2.0
"""Incremental scheduler-to-worker encoding of AscendStore connector metadata.

Every save step used to serialize a request's complete block-hash history and
every cache group's full block table into ``SchedulerOutput``, which Core then
broadcasts to all workers. The payload therefore grew with the sequence length
on each step and quadratically over a request's lifetime.

The scheduler now remembers the last payload it serialized for each request and
writes only what changed: the new block-hash suffix plus a per-group block-table
diff. Workers rebuild the full ``ReqMeta`` from their own copy of the previous
payload as soon as they deserialize the metadata, so every consumer keeps
reading plain lists.

Only the serialized form is compacted. The scheduler-side object keeps its full
payloads, and the record of what workers hold advances only when a step is
actually serialized.

The encoding follows the upstream Mooncake Store connector (vllm-project/vllm
#73055).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from copy import copy
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

if TYPE_CHECKING:
    from vllm.v1.core.kv_cache_utils import BlockHash

    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import AscendConnectorMetadata


@dataclass(slots=True)
class BlockIdsDelta:
    """Incremental wire diff for one cache group's block table.

    Rebuilds the current table from the previously sent one: indices below
    ``null_prefix`` are ``NULL_BLOCK_ID``, entries up to ``prefix_len`` are kept
    from the previous table, and ``tail`` follows.
    """

    null_prefix: int
    prefix_len: int
    tail: list[int]

    def apply(self, prev: Sequence[int]) -> list[int]:
        kept = prev[self.null_prefix : self.prefix_len]
        if not self.null_prefix:
            return [*kept, *self.tail]
        return [NULL_BLOCK_ID] * self.null_prefix + [*kept, *self.tail]


@dataclass(slots=True)
class _RequestWireState:
    """Last payload exchanged for one request."""

    num_hashes: int
    last_hash: BlockHash | None
    block_ids: list[list[int]]


class SchedulerWireTracker:
    """Scheduler-side record of the payload every worker already holds."""

    def __init__(self) -> None:
        self.requests: dict[str, _RequestWireState] = {}
        self.retired: set[str] = set()

    def retire(self, req_ids: Iterable[str]) -> None:
        """Forget finished requests with the next serialized step."""
        self.retired.update(req_ids)

    def clear(self) -> None:
        self.requests.clear()
        self.retired.clear()


@dataclass(slots=True)
class WorkerWireState:
    """Last payload this worker rebuilt for one request."""

    num_hashes: int
    block_hashes: list[BlockHash]
    block_ids: list[list[int]]


# Per-connector wire state of this worker process. The scheduler picks the key,
# so a worker that serves several AscendStore connectors never mixes them.
_WORKER_WIRE_STATES: dict[str, dict[str, WorkerWireState]] = {}


def worker_wire_states() -> dict[str, dict[str, WorkerWireState]]:
    return _WORKER_WIRE_STATES


def count_leading_nulls(block_ids: Sequence[int]) -> int:
    if not block_ids or block_ids[0] != NULL_BLOCK_ID:
        return 0
    total_nulls = block_ids.count(NULL_BLOCK_ID)
    # Retired sliding-window pages fill the head. When every NULL lies in the
    # first ``total_nulls`` slots the list scan is unnecessary.
    if total_nulls == len(block_ids) or NULL_BLOCK_ID not in block_ids[total_nulls:]:
        return total_nulls
    num_nulls = 0
    while num_nulls < len(block_ids) and block_ids[num_nulls] == NULL_BLOCK_ID:
        num_nulls += 1
    return num_nulls


def diff_block_ids(prev: list[int], curr: list[int]) -> BlockIdsDelta:
    """Return the delta turning ``prev`` into ``curr`` and update ``prev``."""
    null_prefix = count_leading_nulls(curr)
    common_end = min(len(prev), len(curr))
    if common_end <= null_prefix:
        prefix_len = null_prefix
    elif prev[null_prefix:common_end] == curr[null_prefix:common_end]:
        prefix_len = common_end
    else:
        prefix_len = null_prefix
        while prefix_len < common_end and prev[prefix_len] == curr[prefix_len]:
            prefix_len += 1
    tail = curr[prefix_len:]
    if len(prev) < null_prefix:
        prev.extend([NULL_BLOCK_ID] * (null_prefix - len(prev)))
    prev[:null_prefix] = [NULL_BLOCK_ID] * null_prefix
    del prev[null_prefix:]
    prev.extend(curr[null_prefix:prefix_len])
    prev.extend(tail)
    return BlockIdsDelta(null_prefix, prefix_len, tail)


def compact_metadata(
    meta: AscendConnectorMetadata,
    tracker: SchedulerWireTracker,
    wire_state_id: str,
) -> dict[str, Any]:
    """Return the serialized state of ``meta`` with incremental updates.

    ``meta`` itself is left untouched. Each request travels as a copy that
    carries only its new block hashes and the diff of its block tables.
    """
    for req_id in meta.preempted_req_ids:
        # A readmitted request starts with new block allocations.
        tracker.requests.pop(req_id, None)

    requests = []
    for req_meta in meta.requests:
        req_id = req_meta.req_id
        sent = tracker.requests.get(req_id)
        hashes = req_meta.block_hashes
        # Block hashes are chained, so an unchanged hash at the last sent
        # index proves the whole prefix is unchanged.
        start = 0
        if sent is not None and len(hashes) >= sent.num_hashes:
            if sent.num_hashes == 0 or hashes[sent.num_hashes - 1] == sent.last_hash:
                start = sent.num_hashes

        wire = copy(req_meta)
        wire.block_hashes_start = start
        wire.block_hashes = hashes[start:]
        block_ids = req_meta.block_ids_by_group
        if sent is not None and len(sent.block_ids) == len(block_ids):
            wire.block_ids_deltas = tuple(
                diff_block_ids(sent_group, group) for sent_group, group in zip(sent.block_ids, block_ids, strict=True)
            )
            wire.block_ids_by_group = []
            # The tracker lists this state aliases would resend the full tables.
            wire.transfer.ids_source = None
            sent.num_hashes = len(hashes)
            sent.last_hash = hashes[-1] if hashes else None
        else:
            wire.block_ids_deltas = None
            tracker.requests[req_id] = _RequestWireState(
                num_hashes=len(hashes),
                last_hash=hashes[-1] if hashes else None,
                block_ids=[list(group) for group in block_ids],
            )
        requests.append(wire)

    state = meta.__dict__.copy()
    state.update(
        requests=requests,
        wire_state_id=wire_state_id,
        evicted_req_ids=tuple(req_id for req_id in tracker.retired if tracker.requests.pop(req_id, None) is not None),
        _scheduler_wire=None,
        _wire_decoded=False,
    )
    tracker.retired.clear()
    return state


def hydrate_metadata(meta: AscendConnectorMetadata) -> None:
    """Expand incremental wire updates into self-contained ``ReqMeta`` views."""
    states = _WORKER_WIRE_STATES.setdefault(meta.wire_state_id, {})
    for req_id in meta.preempted_req_ids:
        states.pop(req_id, None)

    for req_meta in meta.requests:
        state = states.get(req_meta.req_id)
        start = req_meta.block_hashes_start
        if start:
            if state is None or state.num_hashes != start:
                cached = "none" if state is None else str(state.num_hashes)
                raise RuntimeError(
                    f"AscendStore block hash wire offset mismatch for request {req_meta.req_id}: "
                    f"cached {cached} hashes, received an update starting at {start}"
                )
            block_hashes = [*state.block_hashes, *req_meta.block_hashes]
        else:
            block_hashes = req_meta.block_hashes

        deltas = req_meta.block_ids_deltas
        if deltas is not None:
            if state is None:
                raise RuntimeError(f"Missing cached AscendStore block table for request {req_meta.req_id}")
            block_ids = [delta.apply(sent) for delta, sent in zip(deltas, state.block_ids, strict=True)]
            req_meta.block_ids_by_group = block_ids
            req_meta.block_ids_deltas = None
            req_meta.transfer.ids_source = block_ids
        else:
            block_ids = req_meta.block_ids_by_group

        req_meta.block_hashes = block_hashes
        req_meta.block_hashes_start = 0
        states[req_meta.req_id] = WorkerWireState(
            num_hashes=len(block_hashes),
            block_hashes=block_hashes,
            block_ids=block_ids,
        )

    for req_id in meta.evicted_req_ids:
        states.pop(req_id, None)
