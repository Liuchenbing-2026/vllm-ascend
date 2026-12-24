"""Measure AscendStore scheduler lookups over a 150K-token prompt.

Compares one full existence query with the interval lookup. The store is
replaced by an in-memory key set with an artificial latency, so the numbers
show how many keys and calls each lookup makes; the wall time only ranks
the two paths for that latency model.

It needs the CPU test mocks, so run it from inside the AscendStore test
directory of a checkout that has the interval lookup:

    cp perf_reports/ascend_store_interval_lookup/bench_interval_lookup.py tests/ut/distributed/ascend_store/
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest bench_interval_lookup.py -q -s
"""


import time
import unittest

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402
from tests.ut.distributed.ascend_store.test_lookup_intervals import (  # noqa: E402
    KeyStore,
    _hashes,
)
from tests.ut.distributed.ascend_store.test_pool_worker import make_worker  # noqa: E402

PROMPT_TOKENS = 150_000
HASH_BLOCK = 16


class LatencyStore(KeyStore):
    """An in-memory store that charges a fixed cost per call and per key."""

    def __init__(self, present=(), per_call=0.001, per_key=1.2e-6):
        super().__init__(present)
        self.per_call, self.per_key = per_call, per_key

    def exists(self, keys):
        time.sleep(self.per_call + self.per_key * len(keys))
        return super().exists(keys)


def _lookup_times(hit_fraction):
    case = unittest.TestCase()
    try:
        worker = make_worker(case, tp_size=2, tp_rank=0, num_kv_heads=2)
        worker.cache_coordinator = None
        num_blocks = PROMPT_TOKENS // HASH_BLOCK
        hashes = _hashes(num_blocks)
        keys, _, _ = worker._build_lookup_keys(num_blocks * HASH_BLOCK, hashes, 0)
        expanded = worker._expand_lookup_keys_by_rank(keys, 0)
        num_ranks = len(expanded) // len(keys)
        hit_blocks = int(num_blocks * hit_fraction)
        present = {expanded[rank * len(keys) + i] for rank in range(num_ranks) for i in range(hit_blocks)}
        store = LatencyStore(present)
        worker.m_store.exists.side_effect = store.exists
        result = {}
        for label, interval in (("full", 0), ("interval", 4096)):
            worker.lookup_interval_tokens = interval
            store.queries.clear()
            start = time.perf_counter()
            worker.lookup_scheduler(num_blocks * HASH_BLOCK, hashes)
            elapsed = time.perf_counter() - start
            result[label] = (sum(len(query) for query in store.queries), len(store.queries), round(elapsed * 1000, 1))
        return result
    finally:
        case.doCleanups()


def test_interval_lookup_benchmark():
    print(f"prompt {PROMPT_TOKENS} tokens, TP=2, store latency 1 ms per call + 1.2 us per key")
    for hit_fraction in (0.0, 0.2, 1.0):
        result = _lookup_times(hit_fraction)
        full, interval = result["full"], result["interval"]
        print(
            f"remote hit {hit_fraction:>3.0%}: full {full[0]:>6} keys / {full[1]:>2} calls / {full[2]:>6.1f} ms; "
            f"interval {interval[0]:>6} keys / {interval[1]:>2} calls / {interval[2]:>6.1f} ms"
        )
