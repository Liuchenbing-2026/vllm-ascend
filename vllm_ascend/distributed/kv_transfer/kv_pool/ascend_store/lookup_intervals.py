# SPDX-License-Identifier: Apache-2.0
"""Interval-chunked existence lookups.

A lookup needs presence answers only up to the block that ends the
recoverable prefix. One full query pays for every hash block of the prompt,
in every cache group and rank replica, before the caller learns that the
pool holds none of them. The helpers here query the key grid one token
interval at a time and stop once the unqueried remainder cannot change the
answer.

The stop test does not restate the hit rule. The caller evaluates its own
coordinator over the answered blocks, then again over a pool that also
counts every unqueried block as present. The two agree only when no later
block can extend the hit, so the answer equals the one a full query gives
for any hit rule that never shrinks when more blocks are present.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, TypeVar

from vllm.v1.core.kv_cache_utils import BlockHash

if TYPE_CHECKING:
    from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
        ExternalCachedBlockPool,
        UnqueriedPresentPool,
    )

T = TypeVar("T")


def interval_bounds(num_items: int, interval: int) -> list[tuple[int, int]]:
    """Half-open ``[start, end)`` ranges that double in width after the first.

    The first range holds ``interval`` items and each following one twice as
    many. A lookup that keeps hitting then needs about ``log2`` queries for
    the rest of the prompt, while a lookup that misses early still stops
    after one short range.
    """
    bounds: list[tuple[int, int]] = []
    start, width = 0, interval
    while start < num_items:
        end = min(start + width, num_items)
        bounds.append((start, end))
        start, width = end, width * 2
    return bounds


def interval_hash_blocks(interval_tokens: int, hash_block_size: int) -> int:
    """Hash blocks per lookup interval; ``0`` turns interval lookups off."""
    if interval_tokens <= 0 or hash_block_size <= 0:
        return 0
    return interval_tokens // hash_block_size


def find_hit_by_intervals(
    hashes: Sequence[BlockHash],
    interval: int,
    pool: ExternalCachedBlockPool,
    optimistic: UnqueriedPresentPool,
    query: Callable[[int, int], None],
    evaluate: Callable[[ExternalCachedBlockPool], T],
) -> T:
    """Evaluate a lookup hit while answering the hashes one interval at a time.

    ``query(start, end)`` adds the presence of ``hashes[start:end]`` to
    ``pool`` and ``evaluate`` returns the hit a pool currently supports.
    ``optimistic`` shares the answered blocks with ``pool`` and reports every
    hash from ``answered_upto`` on as present. A lookup that fits in one
    interval, or any lookup with ``interval <= 0``, makes exactly one query
    for all hashes.
    """
    intervals = interval_bounds(len(hashes), interval) if interval > 0 else [(0, len(hashes))]
    if len(intervals) <= 1:
        query(0, len(hashes))
        return evaluate(pool)

    for start, end in intervals[:-1]:
        query(start, end)
        hit = evaluate(pool)
        optimistic.answered_upto = end
        if hit == evaluate(optimistic):
            return hit
    start, end = intervals[-1]
    query(start, end)
    return evaluate(pool)


def exists_prefix_until_missing(
    key_rows: Sequence[Sequence[str]],
    starts: Sequence[int],
    interval_tokens: int,
    exists: Callable[[list[str]], Sequence[int]],
    keys_per_block: int = 1,
) -> list[list[int]]:
    """Answer rows of keys in token order up to the first missing key.

    ``starts`` holds one token position per block and each block owns
    ``keys_per_block`` consecutive keys of a row, as in layerwise lookups.
    The continuous hit rules end at the first key that any row reports
    missing, so keys after it are not queried and report ``0``. With
    ``interval_tokens <= 0`` every row is answered by one query.
    """
    num_blocks = len(starts)
    num_keys = num_blocks * keys_per_block
    rows = [[0] * num_keys for _ in key_rows]
    if interval_tokens <= 0:
        return [list(exists(list(keys))) for keys in key_rows]
    position = 0
    width = interval_tokens
    while position < num_blocks:
        boundary = starts[position] + width
        end = position
        while end < num_blocks and starts[end] < boundary:
            end += 1
        first_key, last_key = position * keys_per_block, end * keys_per_block
        missing = False
        for row_index, keys in enumerate(key_rows):
            values = exists(list(keys[first_key:last_key]))
            if len(values) != last_key - first_key:
                raise ValueError("Incomplete Store existence response")
            rows[row_index][first_key:last_key] = values
            missing = missing or any(value != 1 for value in values)
        if missing:
            break
        position = end
        # Like interval_bounds, a fully answered interval doubles the next one.
        width *= 2
    return rows
