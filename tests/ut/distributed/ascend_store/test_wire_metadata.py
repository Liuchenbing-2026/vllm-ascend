#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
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
# This file is a part of the vllm-ascend project.
#

import hashlib
import pickle

import tests.ut.distributed.ascend_store._mock_deps  # noqa: F401, E402

# isort: split
import pytest
from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.metadata import (
    AscendConnectorMetadata,
    ReqMeta,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.transfer_metadata import (
    RequestTransferState,
)
from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.wire_metadata import (
    BlockIdsDelta,
    SchedulerWireTracker,
    diff_block_ids,
    worker_wire_states,
)

TOKENS_PER_BLOCK = 16


def history(num_blocks: int, seed: bytes = b"conversation") -> list[bytes]:
    """Chained block hashes: an earlier block change alters every later hash."""
    hashes, digest = [], hashlib.sha256(seed).digest()
    for _ in range(num_blocks):
        digest = hashlib.sha256(digest).digest()
        hashes.append(digest)
    return hashes


def build_step(hashes: list[bytes], groups: list[list[int]], req_id: str = "req-0") -> AscendConnectorMetadata:
    meta = AscendConnectorMetadata(preempted_req_ids=set())
    meta.add_request(
        ReqMeta(
            req_id=req_id,
            token_len_chunk=len(hashes) * TOKENS_PER_BLOCK,
            block_hashes=hashes,
            block_ids_by_group=groups,
            can_save=True,
            kv_cache_group_ids=list(range(len(groups))),
            # The tracker path shares its block tables with the transfer state.
            transfer=RequestTransferState(ids_source=groups),
        )
    )
    return meta


class Scheduler:
    """A scheduler emitting successive steps to the same workers."""

    def __init__(self, wire_state_id: str = "connector-0") -> None:
        self.wire_state_id = wire_state_id
        self.tracker = SchedulerWireTracker()
        self.finished: set[str] = set()

    def emit(self, meta: AscendConnectorMetadata, serialize: bool = True) -> bytes:
        self.tracker.retire(self.finished)
        self.finished.clear()
        meta.use_wire_state(self.tracker, self.wire_state_id)
        return pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL) if serialize else b""


class Worker:
    """A worker process rebuilding what the scheduler sent."""

    def __init__(self) -> None:
        worker_wire_states().clear()

    def receive(self, payload: bytes) -> AscendConnectorMetadata:
        meta = pickle.loads(payload)
        assert isinstance(meta, AscendConnectorMetadata)
        return meta


def assert_matches_reference(meta: AscendConnectorMetadata, hashes: list[bytes], groups: list[list[int]]) -> None:
    (req_meta,) = meta.requests
    assert req_meta.block_hashes == hashes
    assert req_meta.block_hashes_start == 0
    assert req_meta.block_ids_by_group == groups
    assert req_meta.block_ids_deltas is None
    for group_id, group in enumerate(groups):
        assert req_meta.transfer.get_block_ids_array(group_id).tolist() == group


@pytest.mark.parametrize(
    ("prev", "curr"),
    [
        ([1, 2, 3], [1, 2, 3]),
        ([1, 2, 3], [1, 2, 3, 4, 5]),
        ([NULL_BLOCK_ID, 2, 3], [NULL_BLOCK_ID, NULL_BLOCK_ID, 3]),
        ([2, 3], [NULL_BLOCK_ID, NULL_BLOCK_ID, 3]),
        ([1, 2, 3], [1, 7, 8]),
        ([1, 2, 3], [1]),
        ([NULL_BLOCK_ID] * 3, [NULL_BLOCK_ID] * 3),
    ],
)
def test_block_ids_delta_rebuilds_the_current_table(prev, curr):
    sent = list(prev)
    delta = diff_block_ids(sent, curr)
    assert sent == curr
    assert delta.apply(prev) == curr


def test_block_ids_delta_keeps_only_the_common_prefix():
    delta = diff_block_ids([1, 2, 3, 4], [1, 2, 9, 4])
    assert (delta.prefix_len, delta.tail) == (2, [9, 4])
    assert delta.apply([1, 2, 3, 4]) == [1, 2, 9, 4]


def test_running_request_sends_only_new_hashes_and_blocks():
    scheduler, worker = Scheduler(), Worker()
    num_blocks = 4096
    hashes = history(num_blocks)
    groups = [list(range(num_blocks)), list(range(num_blocks, 2 * num_blocks))]
    meta = build_step(hashes, groups)
    full_size = len(scheduler.emit(meta))
    assert_matches_reference(worker.receive(pickle.dumps(meta)), hashes, groups)

    for _ in range(10):
        num_blocks += 1
        hashes = history(num_blocks)
        groups = [group + [group[-1] + 1] for group in groups]
        meta = build_step(hashes, groups)
        payload = scheduler.emit(meta)
        # The scheduler keeps reading complete payloads.
        assert_matches_reference(meta, hashes, groups)
        assert len(payload) < full_size / 50
        assert_matches_reference(worker.receive(payload), hashes, groups)


def test_wire_form_carries_the_suffix_and_the_diff():
    scheduler = Scheduler()
    scheduler.emit(build_step(history(100), [[i + 1 for i in range(100)]]))

    hashes = history(104)
    groups = [[NULL_BLOCK_ID] * 96 + list(range(97, 105))]
    meta = build_step(hashes, groups)
    scheduler.emit(meta)
    (wire,) = meta._wire_state["requests"]
    assert wire.block_hashes_start == 100
    assert wire.block_hashes == hashes[100:]
    assert wire.block_ids_by_group == []
    assert wire.block_ids_deltas == (BlockIdsDelta(96, 100, [101, 102, 103, 104]),)
    assert wire.transfer.ids_source is None
    assert meta.requests[0].block_ids_by_group == groups


def test_prefix_change_resends_the_whole_history():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(64)
    groups = [[i + 1 for i in range(64)]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)

    # An earlier block that changed leaves nothing in common with the sent prefix.
    hashes = history(65, seed=b"another conversation")
    groups = [[i + 1 for i in range(65)]]
    meta = build_step(hashes, groups)
    scheduler.emit(meta)
    assert meta._wire_state["requests"][0].block_hashes_start == 0
    assert_matches_reference(worker.receive(pickle.dumps(meta)), hashes, groups)


def test_shorter_history_is_resent_in_full():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(64)
    groups = [[i + 1 for i in range(64)]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)

    hashes = history(8)
    groups = [[i + 1 for i in range(8)]]
    meta = build_step(hashes, groups)
    scheduler.emit(meta)
    assert meta._wire_state["requests"][0].block_hashes_start == 0
    assert_matches_reference(worker.receive(pickle.dumps(meta)), hashes, groups)


def test_preemption_restarts_the_history_and_finish_evicts_it():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(32)
    groups = [[i + 1 for i in range(32)]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)
    assert list(scheduler.tracker.requests) == ["req-0"]

    # Another request is scheduled in the step that reports the preemption.
    meta = build_step(history(4), [[1, 2, 3, 4]], req_id="req-1")
    meta.preempted_req_ids = {"req-0"}
    received = worker.receive(scheduler.emit(meta))
    assert received.evicted_req_ids == ()
    assert "req-0" not in scheduler.tracker.requests
    assert "req-0" not in worker_wire_states()["connector-0"]

    # The readmitted request starts over with a full payload.
    hashes = history(40)
    groups = [[41 + i for i in range(40)]]
    meta = build_step(hashes, groups)
    scheduler.emit(meta)
    assert meta._wire_state["requests"][0].block_hashes_start == 0
    assert_matches_reference(worker.receive(pickle.dumps(meta)), hashes, groups)

    meta = build_step(history(5), [[1, 2, 3, 4, 5]], req_id="req-1")
    scheduler.finished = {"req-0"}
    assert worker.receive(scheduler.emit(meta)).evicted_req_ids == ("req-0",)
    assert list(scheduler.tracker.requests) == ["req-1"]
    assert list(worker_wire_states()["connector-0"]) == ["req-1"]


def test_unserialized_step_leaves_the_exchange_untouched():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(16)
    groups = [[i + 1 for i in range(16)]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)

    # A step Core does not hand to the workers advances nothing.
    scheduler.emit(build_step(history(20), [[i + 1 for i in range(20)]]), serialize=False)

    hashes = history(24)
    groups = [[i + 1 for i in range(24)]]
    meta = build_step(hashes, groups)
    scheduler.emit(meta)
    assert meta._wire_state["requests"][0].block_hashes_start == 16
    assert_matches_reference(worker.receive(pickle.dumps(meta)), hashes, groups)


def test_a_step_is_encoded_once():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(4)
    groups = [[i + 1 for i in range(4)]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)

    hashes = history(5)
    groups = [groups[0] + [5]]
    meta = build_step(hashes, groups)
    first = scheduler.emit(meta)
    assert pickle.dumps(meta, protocol=pickle.HIGHEST_PROTOCOL) == first
    assert_matches_reference(worker.receive(first), hashes, groups)


def test_deserialized_metadata_is_a_complete_payload():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(48)
    groups = [[i + 1 for i in range(48)]]
    meta = worker.receive(scheduler.emit(build_step(hashes, groups)))
    meta.decode_wire_state()

    # A worker and a consumer sharing one process hand the object over directly.
    assert_matches_reference(pickle.loads(pickle.dumps(meta)), hashes, groups)

    hashes = history(49)
    groups = [groups[0] + [49]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)


def test_missing_worker_history_is_reported():
    scheduler, worker = Scheduler(), Worker()
    hashes = history(2)
    groups = [[1, 2]]
    assert_matches_reference(worker.receive(scheduler.emit(build_step(hashes, groups))), hashes, groups)

    # Block tables are diffed independently of the block hashes.
    meta = build_step(history(2, seed=b"another conversation"), groups)
    payload = scheduler.emit(meta)
    assert meta._wire_state["requests"][0].block_hashes_start == 0
    worker = Worker()
    with pytest.raises(RuntimeError, match="Missing cached AscendStore block table"):
        pickle.loads(payload)

    payload = scheduler.emit(build_step(history(3, seed=b"another conversation"), [[1, 2, 3]]))
    with pytest.raises(RuntimeError, match="wire offset mismatch"):
        pickle.loads(payload)


def test_each_connector_keeps_its_own_history():
    worker_wire_states().clear()
    for wire_state_id, num_blocks in (("connector-0", 1), ("connector-1", 2)):
        hashes = history(num_blocks)
        groups = [[i + 1 for i in range(num_blocks)]]
        meta = build_step(hashes, groups)
        Scheduler(wire_state_id).emit(meta)
        assert_matches_reference(pickle.loads(pickle.dumps(meta)), hashes, groups)
    assert [states["req-0"].num_hashes for states in worker_wire_states().values()] == [1, 2]
