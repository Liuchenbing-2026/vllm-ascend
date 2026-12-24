"""Measure AscendStore connector metadata per decode save step, before/after compaction.

It needs the CPU test mocks, so run it from inside the AscendStore test directory
of a checkout that has the incremental wire metadata:

    cp perf_reports/ascend_store_wire_metadata/bench_wire_metadata.py tests/ut/distributed/ascend_store/
    TORCH_DEVICE_BACKEND_AUTOLOAD=0 python -m pytest bench_wire_metadata.py -q -s
"""


import hashlib
import pickle
import time

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (  # noqa: E402
    AscendConnectorMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import (  # noqa: E402
    RequestTransferState,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.wire_metadata import (  # noqa: E402
    SchedulerWireTracker,
    worker_wire_states,
)

BLOCK = 16


def history(num_hashes: int, seed: bytes) -> list[bytes]:
    hashes, digest = [], hashlib.sha256(seed).digest()
    for _ in range(num_hashes):
        digest = hashlib.sha256(digest).digest()
        hashes.append(digest)
    return hashes


def make_histories(num_reqs, num_blocks, num_groups, hash_block, null_head):
    histories, tables = [], []
    for req in range(num_reqs):
        histories.append(history(num_blocks * BLOCK // hash_block, f"request-{req}".encode()))
        groups = []
        for group in range(num_groups):
            ids = list(range(req * 100000 + group * 20000, req * 100000 + group * 20000 + num_blocks))
            groups.append([0] * min(null_head, num_blocks) + ids[min(null_head, num_blocks) :])
        tables.append(groups)
    return histories, tables


def make_meta(num_reqs, num_groups):
    meta = AscendConnectorMetadata(preempted_req_ids=set())
    for req in range(num_reqs):
        meta.add_request(
            ReqMeta(
                req_id=f"req-{req}",
                can_save=True,
                kv_cache_group_ids=list(range(num_groups)),
                token_ids=list(range(BLOCK)),
                transfer=RequestTransferState(),
            )
        )
    return meta


def apply_step(meta, histories, tables, num_blocks, hash_block):
    """Fill in this step's payload the way the scheduler does."""
    for req_meta, hashes, groups in zip(meta.requests, histories, tables, strict=True):
        assert len(hashes) == num_blocks * BLOCK // hash_block
        req_meta.block_hashes = hashes
        req_meta.block_ids_by_group = groups
        # The scheduler shares the tracker's tables with the transfer state and
        # leaves the GVA arrays empty; workers fill those in.
        req_meta.transfer.ids_source = groups
        req_meta.token_len_chunk = num_blocks * BLOCK
        req_meta.save_end_token = num_blocks * BLOCK
        req_meta.target_token_len = num_blocks * BLOCK
        req_meta.save_start_token = num_blocks * BLOCK - BLOCK


def grow(histories, tables, hash_block):
    """One more saved block for every request, like a decode save boundary."""
    for hashes in histories:
        for _ in range(BLOCK // hash_block):
            hashes.append(hashlib.sha256(hashes[-1]).digest())
    for groups in tables:
        for group in groups:
            group.append(group[-1] + 1)


def run(name, num_reqs, num_blocks, num_groups, workers, steps, hash_block=BLOCK, null_head=0):
    histories, tables = make_histories(num_reqs, num_blocks, num_groups, hash_block, null_head)
    tracker = SchedulerWireTracker()
    worker_wire_states().clear()
    before_bytes = after_bytes = before_ns = encode_ns = decode_ns = 0
    first = {}
    for step in range(steps):
        # A fresh metadata object per step, as the scheduler builds them.
        reference = make_meta(num_reqs, num_groups)
        compacted = make_meta(num_reqs, num_groups)
        apply_step(reference, histories, tables, num_blocks + step, hash_block)
        apply_step(compacted, histories, tables, num_blocks + step, hash_block)
        compacted.use_wire_state(tracker, "bench")

        t0 = time.perf_counter_ns()
        before = pickle.dumps(reference, protocol=5)
        step_before_ns = time.perf_counter_ns() - t0

        t0 = time.perf_counter_ns()
        payload = pickle.dumps(compacted, protocol=5)
        step_encode_ns = time.perf_counter_ns() - t0
        t0 = time.perf_counter_ns()
        decoded = pickle.loads(payload)
        step_decode_ns = time.perf_counter_ns() - t0

        totals = (len(before), len(payload), step_before_ns, step_encode_ns, step_decode_ns)
        if step == 0:
            first = dict(zip(("bytes", "compact_bytes", "ns", "compact_ns", "decode_ns"), totals))
        before_bytes += totals[0]
        after_bytes += totals[1]
        before_ns += totals[2]
        encode_ns += totals[3]
        decode_ns += totals[4]
        grow(histories, tables, hash_block)

    expected = pickle.loads(before)
    for got, want in zip(decoded.requests, expected.requests, strict=True):
        assert got.block_hashes == want.block_hashes
        assert got.block_ids_by_group == want.block_ids_by_group
        assert got.transfer.get_block_ids_array(0).tolist() == want.block_ids_by_group[0]
    later = steps - 1
    print(
        f"\n{name}: requests={num_reqs}, context={num_blocks * BLOCK} tokens, groups={num_groups}, "
        f"hash_block_size={hash_block}, {later} decode save steps after the first\n"
        f"  first step:   {first['bytes'] / 1e3:9.1f} KB -> {first['compact_bytes'] / 1e3:7.1f} KB\n"
        f"  later steps:  {(before_bytes - first['bytes']) / later / 1e3:9.1f} KB -> "
        f"{(after_bytes - first['compact_bytes']) / later / 1e3:7.2f} KB "
        f"({(before_bytes - first['bytes']) / (after_bytes - first['compact_bytes']):.0f}x smaller)\n"
        f"  scheduler encode (later steps): {(before_ns - first['ns']) / later / 1e6:6.2f} ms -> "
        f"{(encode_ns - first['compact_ns']) / later / 1e6:6.2f} ms\n"
        f"  one worker decode (later steps): {(decode_ns - first['decode_ns']) / later / 1e6:6.2f} ms "
        f"(unpickle + rebuild; x{workers} workers)"
    )


def test_wire_bench():
    run("standard attention", num_reqs=16, num_blocks=8192, num_groups=1, workers=8, steps=21)
    run("standard attention", num_reqs=8, num_blocks=8192, num_groups=1, workers=8, steps=21)
    run(
        "hybrid 5 groups",
        num_reqs=8,
        num_blocks=8750,
        num_groups=5,
        workers=8,
        steps=21,
        hash_block=4,
    )
    run(
        "hybrid 5 groups, retired SWA pages",
        num_reqs=8,
        num_blocks=8750,
        num_groups=5,
        workers=8,
        steps=21,
        hash_block=4,
        null_head=4096,
    )
