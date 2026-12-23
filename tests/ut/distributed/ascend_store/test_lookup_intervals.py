# SPDX-License-Identifier: Apache-2.0
"""Interval lookups answer exactly what one full existence query answers."""

import random
import unittest
from types import SimpleNamespace

import pytest
from vllm.v1.core.kv_cache_utils import BlockHash
from vllm.v1.kv_cache_interface import KVCacheGroup

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401
from tests.ut.distributed.ascend_store.test_hash_recovery import groups
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store import metadata
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.cache_config import (
    DEFAULT_LOOKUP_INTERVAL_TOKENS,
    PoolCachePolicy,
    _lookup_interval_tokens,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.coordinator import (
    AscendStoreCoordinator,
    ExternalCachedBlockPool,
    unqueried_present_pool,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.lookup_intervals import (
    exists_prefix_until_missing,
    find_hit_by_intervals,
    interval_bounds,
    interval_hash_blocks,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import StoreLookupResult
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_keys import block_hash_to_bytes
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.pool_worker import KVPoolWorker


def _hashes(count: int) -> list[BlockHash]:
    return [BlockHash(index.to_bytes(8, "big")) for index in range(count)]


class KeyStore:
    """Answers existence from a key set and records every query."""

    def __init__(self, present=()) -> None:
        self.present = set(present)
        self.queries: list[list[str]] = []

    def exists(self, keys):
        self.queries.append(list(keys))
        return [int(key in self.present) for key in keys]


def _prefix_rule(pool: ExternalCachedBlockPool, hashes: list[BlockHash]) -> int:
    length = 0
    for value in hashes:
        if not pool.contains(0, value):
            break
        length += 1
    return length


def _last_present_rule(pool: ExternalCachedBlockPool, hashes: list[BlockHash]) -> int:
    return max((index for index, value in enumerate(hashes) if pool.contains(0, value)), default=-1)


@pytest.mark.parametrize("rule", [_prefix_rule, _last_present_rule], ids=["prefix", "last-position"])
@pytest.mark.parametrize("density", [0.2, 0.5, 0.9])
def test_interval_search_equals_full_query(rule, density):
    hashes = _hashes(97)
    interval = 8
    bounds = interval_bounds(len(hashes), interval)
    for seed in range(25):
        rng = random.Random(seed)
        present = {block_hash_to_bytes(value) for value in hashes if rng.random() < density}

        answered: set = set()
        chunked_pool = ExternalCachedBlockPool(4, answered)
        queries = []

        def query(start, end, answered=answered, present=present, queries=queries):
            queries.append((start, end))
            for value in hashes[start:end]:
                key = block_hash_to_bytes(value)
                if key in present:
                    answered.add((0, key))

        expected = rule(ExternalCachedBlockPool(4, {(0, value) for value in present}), hashes)
        hit = find_hit_by_intervals(
            hashes,
            interval,
            chunked_pool,
            unqueried_present_pool(hashes, answered, 4),
            query,
            lambda pool: rule(pool, hashes),
        )
        assert hit == expected, (seed, hit, expected)
        assert len(queries) <= len(bounds)
        if rule is _prefix_rule:
            # A prefix hit cannot pass the interval that holds a missing block.
            first_missing = next(
                (index for index, value in enumerate(hashes) if block_hash_to_bytes(value) not in present), 97
            )
            needed = sum(1 for start, end in bounds if start <= first_missing)
            assert len(queries) == needed, seed
        elif len(present) < 97:
            # A later block can still move the last position.
            assert len(queries) == len(bounds), seed


def test_interval_search_with_one_interval_queries_every_hash_once():
    hashes = _hashes(12)
    pool = ExternalCachedBlockPool(4, set())
    queries, evaluations = [], []

    hit = find_hit_by_intervals(
        hashes,
        0,
        pool,
        unqueried_present_pool(hashes, pool._exists, 4),
        lambda start, end: queries.append((start, end)),
        lambda pool: evaluations.append(pool) or _prefix_rule(pool, hashes),
    )
    assert hit == 0
    assert queries == [(0, 12)]
    assert len(evaluations) == 1


def test_interval_bounds_and_hash_blocks():
    assert interval_bounds(20, 2) == [(0, 2), (2, 6), (6, 14), (14, 20)]
    assert interval_bounds(3, 2) == [(0, 2), (2, 3)]
    assert interval_bounds(0, 4) == []
    assert interval_hash_blocks(4096, 16) == 256
    assert interval_hash_blocks(100, 16) == 6
    assert interval_hash_blocks(0, 16) == 0
    assert interval_hash_blocks(4096, 0) == 0


@pytest.mark.parametrize("keys_per_block", [1, 2])
def test_exists_prefix_stops_at_first_missing_key(keys_per_block):
    starts = [16 * index for index in range(10)]
    keys = [f"k{block}_{layer}" for block in range(10) for layer in range(keys_per_block)]
    rows = [keys, [f"r1_{key}" for key in keys]]
    store = KeyStore({key for key in keys[: 7 * keys_per_block]} | {key for key in rows[1][: 6 * keys_per_block]})
    # Interval of 4 blocks: rows agree on the first interval, row 1 misses a key of block 6.
    values = exists_prefix_until_missing(rows, starts, 64, store.exists, keys_per_block)
    assert values[0] == [1] * 7 * keys_per_block + [0] * 3 * keys_per_block
    assert values[1] == [1] * 6 * keys_per_block + [0] * 4 * keys_per_block
    # Each row is asked for one interval at a time. The fully answered
    # first interval doubles the second one, which holds blocks 4 to 9.
    assert [len(query) for query in store.queries] == [4 * keys_per_block] * 2 + [6 * keys_per_block] * 2


def test_exists_prefix_disabled_answers_each_row_once():
    keys = [f"k{index}" for index in range(10)]
    store = KeyStore(keys[:3])
    values = exists_prefix_until_missing([keys], [16 * index for index in range(10)], 0, store.exists)
    assert values == [[1, 1, 1, 0, 0, 0, 0, 0, 0, 0]]
    assert store.queries == [keys]


class _RecordingCase(unittest.TestCase):
    pass


@pytest.fixture
def case(request):
    test = _RecordingCase()
    request.addfinalizer(test.doCleanups)
    return test


def _legacy_expand(worker, keys, group_id):
    """The per-key rank rewrite that the vectorized expansion replaced."""
    pp_ranks, rank_pairs = worker._lookup_rank_coordinates(group_id)
    expanded = []
    for pp_rank in pp_ranks:
        for head_or_tp_rank, dcp_rank in rank_pairs:
            for key in keys:
                rank_key = worker._replace_key_field(key, "dcp", dcp_rank)
                rank_key = worker._replace_key_field(rank_key, "head_or_tp_rank", head_or_tp_rank)
                expanded.append(worker._replace_key_field(rank_key, "pp_rank", pp_rank))
    return expanded


def test_rank_expansion_matches_per_key_rewrite(case):
    worker = make_worker(case, tp_size=2, tp_rank=0, num_kv_heads=2)
    keys, _, _ = worker._build_lookup_keys(64, _hashes(4), 0)
    assert worker._expand_lookup_keys_by_rank(keys, 0) == _legacy_expand(worker, keys, 0)
    # Keys built outside the group's key prefix, and keys without any field
    # marker, keep the per-key rewrite.
    synthetic = ["model@pp_rank:0@group:0@hash-a", "model@pp_rank:0@group:0@" + "b" * 64]
    assert worker._expand_lookup_keys_by_rank(synthetic, 0) == _legacy_expand(worker, synthetic, 0)
    assert worker._expand_lookup_keys_by_rank(["plain"], 0) == _legacy_expand(worker, ["plain"], 0)
    assert worker._expand_lookup_keys_by_rank([], 0) == []


def test_fallback_lookups_match_full_query(case):
    worker = make_worker(case, tp_size=2, tp_rank=0, num_kv_heads=2)
    worker.cache_coordinator = None
    hashes = _hashes(40)
    token_len = 40 * 16
    keys, starts, _ = worker._build_lookup_keys(token_len, hashes, 0)
    expanded = worker._expand_lookup_keys_by_rank(keys, 0)
    num_ranks = len(expanded) // len(keys)
    first_interval = 4  # 64-token interval of 16-token blocks
    for seed in range(12):
        rng = random.Random(seed)
        store = KeyStore({key for key in expanded if rng.random() < 0.6})
        worker.m_store.exists.side_effect = store.exists
        worker.lookup_interval_tokens = 0
        expected = (worker.lookup_scheduler(token_len, hashes), worker.lookup(token_len, hashes))
        store.queries.clear()
        worker.lookup_interval_tokens = 64
        assert (worker.lookup_scheduler(token_len, hashes), worker.lookup(token_len, hashes)) == expected
        queried = sum(len(query) for query in store.queries)
        assert queried <= 2 * len(expanded), seed
        shards = [expanded[rank * len(keys) : (rank + 1) * len(keys)] for rank in range(num_ranks)]
        first_missing = next(
            (index for index in range(len(keys)) if any(shard[index] not in store.present for shard in shards)),
            len(keys),
        )
        if first_missing < first_interval:
            # Both lookups end inside the first interval of every rank shard.
            assert queried == (num_ranks + 1) * first_interval, seed


def _cache_groups():
    return [KVCacheGroup(group.kv_cache_specs, group.manager_config, group.block_size) for group in groups()]


def _coordinator_worker(partial: bool, store: KeyStore, interval_tokens: int) -> KVPoolWorker:
    worker = object.__new__(KVPoolWorker)
    worker.cache_coordinator = AscendStoreCoordinator(
        _cache_groups(),
        16,
        4,
        group_block_sizes=[16, 16],
        group_cache_families=["default", "default"],
        enable_partial_hash_hits=partial,
    )
    worker.token_database = metadata.ChunkedTokenDatabase(
        [metadata.KeyMetadata("model", 0, 0, 0, group) for group in range(2)], [16, 16], None, hash_block_size=4
    )
    worker.m_store = store
    worker.num_kv_cache_groups, worker.hash_block_size = 2, 4
    worker.lookup_interval_tokens = interval_tokens
    worker.kv_role = "kv_both"
    worker._expand_lookup_key_variants = lambda key, group, all_ranks: [key]
    return worker


@pytest.mark.parametrize("partial", [False, True], ids=["reachable", "partial-hash"])
@pytest.mark.parametrize("include_all_ranks", [False, True], ids=["worker", "scheduler"])
def test_coordinator_lookups_match_full_query(partial, include_all_ranks):
    hashes = _hashes(60)
    token_len = 240
    probe = KeyStore()
    worker = _coordinator_worker(partial, probe, 0)
    worker._lookup_with_coordinator(token_len, hashes, [0, 1], include_all_ranks)
    # Sorted keys give every run the same presence pattern for a seed.
    universe = sorted({key for query in probe.queries for key in query})
    assert universe
    for seed in range(12):
        rng = random.Random(seed)
        store = KeyStore({key for key in universe if rng.random() < 0.5})
        worker = _coordinator_worker(partial, store, 0)
        expected = worker._lookup_with_coordinator(token_len, hashes, [0, 1], include_all_ranks)
        store.queries.clear()
        worker.lookup_interval_tokens = 64
        assert worker._lookup_with_coordinator(token_len, hashes, [0, 1], include_all_ranks) == expected
        assert sum(len(query) for query in store.queries) <= len(universe), seed

    # An empty pool is settled by its first interval and a full hit needs
    # every key: 16 hash keys per group, or the four group blocks over them.
    empty = KeyStore()
    assert _coordinator_worker(partial, empty, 64)._lookup_with_coordinator(
        token_len, hashes, [0, 1], include_all_ranks
    ) == StoreLookupResult(0)
    assert sum(len(query) for query in empty.queries) == (32 if partial else 8)
    full = KeyStore(universe)
    _coordinator_worker(partial, full, 64)._lookup_with_coordinator(token_len, hashes, [0, 1], include_all_ranks)
    assert sum(len(query) for query in full.queries) == len(universe)


def test_reachable_lookup_queries_one_interval_mask_at_a_time():
    hashes = _hashes(48)
    seen = []

    def query(group_id, group_block_hashes, mask):
        seen.append((group_id, list(mask)))
        return [value for value, reachable in zip(group_block_hashes, mask, strict=True) if reachable]

    coordinator = AscendStoreCoordinator(
        _cache_groups(), 16, 4, group_block_sizes=[16, 16], group_cache_families=["default", "default"]
    )
    assert coordinator.find_reachable_hit_tokens(hashes, 192, query, interval_tokens=64) == 192
    assert len(seen) == 4
    for group_id in (0, 1):
        masks = [mask for group, mask in seen if group == group_id]
        # The first interval holds four 16-token group blocks and the
        # doubled second one the remaining eight. No group block is queried
        # twice.
        assert [sum(mask) for mask in masks] == [4, 8]
        assert [sum(column) for column in zip(*masks)] == [1] * 12


def test_lookup_interval_tokens_setting():
    assert _lookup_interval_tokens({}) == DEFAULT_LOOKUP_INTERVAL_TOKENS
    assert _lookup_interval_tokens({"lookup_interval_tokens": 0}) == 0
    assert _lookup_interval_tokens({"lookup_interval_tokens": "1024"}) == 1024
    assert _lookup_interval_tokens({"lookup_interval_tokens": -1}) == DEFAULT_LOOKUP_INTERVAL_TOKENS
    assert _lookup_interval_tokens({"lookup_interval_tokens": None}) == DEFAULT_LOOKUP_INTERVAL_TOKENS
    policy = PoolCachePolicy()
    vllm_config = SimpleNamespace(
        kv_transfer_config=SimpleNamespace(
            kv_role="kv_both",
            kv_connector="AscendStoreConnector",
            kv_connector_extra_config={"lookup_interval_tokens": 0},
        ),
        num_hash_lookahead_tokens=0,
        cache_config=SimpleNamespace(enable_prefix_caching=True),
    )
    policy._init_transfer_policy(vllm_config, False)
    assert policy.lookup_interval_tokens == 0
    # Workers that were never configured keep one query per lookup.
    assert KVPoolWorker.lookup_interval_tokens == 0
