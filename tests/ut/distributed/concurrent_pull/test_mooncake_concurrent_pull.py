# SPDX-License-Identifier: Apache-2.0
"""Unit tests for pulling a request before the prefiller has finished it.

They cover how MooncakeConnectorV1 uses ``concurrent_pull``: what its
scheduler registers, what its threads answer, and how a waiting pull starts.
vLLM and Mooncake are mocked, see ``_env.py``.
"""

# Standard
import threading
import time
import unittest
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import MagicMock

# Third Party
import msgspec

# First Party
import tests.ut.distributed.concurrent_pull._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_p2p import mooncake_connector as mc
from vllm_ascend.distributed.kv_transfer.kv_p2p.concurrent_pull import (
    QUERY_READY_MSG,
    PendingPull,
    ReadyPoller,
    make_query,
    make_ready_notify,
    make_ready_reply,
    parse_ready_reply,
)

INFO = {
    "remote_engine_id": "engine-p",
    "remote_host": "10.0.0.1",
    "remote_port": 20001,
}
BLOCKS = ([100, 101],), 51
NOTIFY_ADDR = "tcp://10.0.0.2:20011"


class _Blocks:
    """A decoder request's blocks: 51 in all, of which some are free."""

    def __init__(self, free: range) -> None:
        self.free = list(free)

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        return [list(self.free)]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return (list(range(51)),)


def _scheduler() -> mc.MooncakeConnectorScheduler:
    scheduler = mc.MooncakeConnectorScheduler.__new__(mc.MooncakeConnectorScheduler)
    scheduler._reqs_need_recv = {}
    scheduler._reqs_in_batch = set()
    return scheduler


def _request(params: dict) -> SimpleNamespace:
    return SimpleNamespace(request_id="d-1", kv_transfer_params=params)


def _pull(meta: object, deadline: float) -> PendingPull:
    return PendingPull(
        request_id="d-1",
        remote_request_id="req-1",
        remote_host="10.0.0.1",
        handshake_port=20003,
        local_block_ids=([23, 24],),
        started_at=time.monotonic(),
        deadline=deadline,
        meta=meta,
    )


class TestSchedulerRegistersThePull(unittest.TestCase):
    def test_the_pull_is_registered_while_the_prefiller_is_still_running(self):
        scheduler = _scheduler()
        params = {"do_remote_prefill": True, **INFO}

        scheduler.update_state_after_alloc(_request(params), _Blocks(range(23, 51)), 3556)

        request, free_blocks, all_blocks, num_external_tokens = scheduler._reqs_need_recv["d-1"]
        self.assertEqual(request.request_id, "d-1")
        self.assertEqual(free_blocks, [list(range(23, 51))])
        self.assertEqual(all_blocks, (list(range(51)),))
        self.assertEqual(num_external_tokens, 3556)
        # Only one pull per request.
        self.assertFalse(params["do_remote_prefill"])

    def test_the_pull_asks_for_the_prefillers_request_by_the_decoders_own_request_id(self):
        # vLLM derives a request's id on each engine from the X-Request-Id the
        # proxy sends on both legs, so the prefiller knows the request under
        # the decoder's request id. The proxy cannot name that request.
        scheduler = _scheduler()
        params = {"do_remote_prefill": True, **INFO}

        scheduler.update_state_after_alloc(_request(params), _Blocks(range(23, 51)), 3556)

        self.assertEqual(params["remote_request_id"], "d-1")

    def test_a_request_id_from_the_proxy_is_replaced_with_a_warning(self):
        scheduler = _scheduler()
        params = {"do_remote_prefill": True, **INFO, "remote_request_id": "proxy-1"}

        with self.assertLogs("vllm", level="WARNING") as logs:
            scheduler.update_state_after_alloc(_request(params), _Blocks(range(23, 51)), 3556)

        self.assertEqual(params["remote_request_id"], "d-1")
        self.assertTrue(any("proxy-1" in line for line in logs.output))

    def test_a_finished_prefillers_request_keeps_the_id_it_reported(self):
        scheduler = _scheduler()
        params = {"do_remote_prefill": True, **INFO, "remote_request_id": "p-1", "remote_block_ids": BLOCKS[0]}

        scheduler.update_state_after_alloc(_request(params), _Blocks(range(23, 51)), 3556)

        self.assertIn("d-1", scheduler._reqs_need_recv)
        self.assertEqual(params["remote_request_id"], "p-1")

    def test_block_ids_without_the_prefiller_identity_are_refused(self):
        scheduler = _scheduler()
        params = {"do_remote_prefill": True, "remote_block_ids": BLOCKS[0]}

        with self.assertLogs("vllm", level="WARNING"):
            scheduler.update_state_after_alloc(_request(params), _Blocks(range(23, 51)), 3556)

        self.assertEqual(scheduler._reqs_need_recv, {})

    def test_without_a_prefiller_there_is_nothing_to_load(self):
        scheduler = _scheduler()

        scheduler.update_state_after_alloc(_request({"do_remote_prefill": True}), _Blocks(range(0)), 0)

        self.assertEqual(scheduler._reqs_need_recv, {})
        with self.assertRaises(AssertionError):
            scheduler.update_state_after_alloc(_request({"do_remote_prefill": True}), _Blocks(range(23)), 3556)


class TestMetadataCarriesTheBlocksLater(unittest.TestCase):
    def test_a_request_whose_blocks_are_unknown_gets_none(self):
        meta = mc.MooncakeConnectorMetadata()

        meta.add_new_req(
            request_id="d-1",
            local_block_ids=(([23, 24],),),
            num_external_tokens=256,
            # The scheduler names the prefiller's request before the metadata is built.
            kv_transfer_params={"do_remote_prefill": True, **INFO, "remote_request_id": "d-1"},
        )

        self.assertIsNone(meta.requests["d-1"].remote_block_ids)
        self.assertEqual(meta.requests["d-1"].remote_request_id, "d-1")

    def test_known_blocks_are_passed_on(self):
        meta = mc.MooncakeConnectorMetadata()

        # A prefiller that has finished the request names it itself.
        meta.add_new_req(
            request_id="d-1",
            local_block_ids=(([23, 24],),),
            num_external_tokens=256,
            kv_transfer_params={
                "do_remote_prefill": True,
                **INFO,
                "remote_request_id": "p-1",
                "remote_block_ids": BLOCKS[0],
            },
        )

        self.assertEqual(meta.requests["d-1"].remote_block_ids, BLOCKS[0])
        self.assertEqual(meta.requests["d-1"].remote_request_id, "p-1")

    def test_finished_blocks_travel_with_the_requests_to_send(self):
        scheduler = _scheduler()
        scheduler._reqs_need_send = {"p-1": 1.0}
        scheduler._reqs_finished = {"p-1": BLOCKS}

        meta = scheduler.build_connector_meta(MagicMock())

        self.assertEqual(meta.requests_finished, {"p-1": BLOCKS})
        self.assertEqual(scheduler._reqs_finished, {})


class TestTaskTrackerKeepsFinishedPulls(unittest.TestCase):
    def test_blocks_are_kept_while_the_request_waits_for_the_done_signal(self):
        tracker = mc.KVCacheTaskTracker()

        # Not waiting yet: nothing to keep.
        tracker.add_finished_pull("p-1", BLOCKS)
        self.assertIsNone(tracker.get_finished_pull("p-1"))

        tracker.add_req_to_process("p-1")
        tracker.add_finished_pull("p-1", BLOCKS)
        self.assertEqual(tracker.get_finished_pull("p-1"), BLOCKS)

        tracker.update_done_task_count("p-1")
        self.assertIsNone(tracker.get_finished_pull("p-1"))

    def test_nothing_is_kept_for_a_request_without_blocks(self):
        tracker = mc.KVCacheTaskTracker()
        tracker.add_req_to_process("p-1")

        tracker.add_finished_pull("p-1", None)

        self.assertIsNone(tracker.get_finished_pull("p-1"))


class _Stop(BaseException):
    """Ends the sending thread's loop after the messages of a test."""


class _FakeRouter:
    """Stands in for the prefiller's socket: hands out questions, records answers."""

    def __init__(self, frames: list) -> None:
        self._frames = list(frames)
        self.sent: list[tuple] = []

    def recv_multipart(self) -> list:
        if not self._frames:
            raise _Stop
        return self._frames.pop(0)

    def send_multipart(self, frames: tuple) -> None:
        self.sent.append(frames)


def _sending_thread(finished) -> mc.KVCacheSendingThread:
    thread = mc.KVCacheSendingThread.__new__(mc.KVCacheSendingThread)
    thread.task_tracker = mc.KVCacheTaskTracker()
    thread.metadata = mc.MooncakeAgentMetadata(
        engine_id="engine-p",
        te_rpc_port=1,
        kv_group2layeridx={},
        block_size=128,
        kv_caches_base_addr=[[0]],
        block_size_scale=[[1]],
        num_blocks=10,
        block_lens=[[128]],
        block_strides=[[128]],
    )
    thread._notify_sockets = {}
    thread._notify_sockets_lock = threading.Lock()
    thread._notify_waiter = MagicMock()
    if finished is not None:
        thread.task_tracker.add_req_to_process("p-1")
        thread.task_tracker.add_finished_pull("p-1", finished)
    return thread


def _question(request_id: str, notify_addr: str | None = None) -> list:
    question = (QUERY_READY_MSG, request_id) if notify_addr is None else (QUERY_READY_MSG, request_id, notify_addr)
    return [b"decoder", b"", msgspec.msgpack.Encoder().encode(question)]


class TestSendingThreadAnswersQueries(unittest.TestCase):
    def test_a_running_request_is_answered_not_ready(self):
        thread = _sending_thread(None)
        sock = _FakeRouter([_question("p-1")])

        with self.assertRaises(_Stop):
            thread.run_busy_loop(sock)

        self.assertEqual(len(sock.sent), 1)
        self.assertEqual(sock.sent[0][:2], (b"decoder", b""))
        self.assertEqual(parse_ready_reply(sock.sent[0][2]), (False, "p-1", None, 0))
        # Nothing to tell: the decoder left no address.
        self.assertEqual(thread.task_tracker.waiters, {})

    def test_a_decoder_that_left_an_address_is_told_when_the_request_finishes(self):
        thread = _sending_thread(None)
        sock = _FakeRouter([_question("p-1", NOTIFY_ADDR)])

        with self.assertRaises(_Stop):
            thread.run_busy_loop(sock)

        self.assertEqual(parse_ready_reply(sock.sent[0][2]), (False, "p-1", None, 0))
        self.assertEqual(thread.task_tracker.waiters, {"p-1": NOTIFY_ADDR})
        # Nothing has finished, so nothing is told yet.
        thread._notify_waiter.assert_not_called()

    def test_a_finished_request_is_answered_with_its_blocks(self):
        thread = _sending_thread(BLOCKS)
        sock = _FakeRouter([_question("p-1", NOTIFY_ADDR)])

        with self.assertRaises(_Stop):
            thread.run_busy_loop(sock)

        self.assertEqual(parse_ready_reply(sock.sent[0][2]), (True, "p-1", BLOCKS[0], 51))
        # The answer has the blocks, so there is no address to keep.
        self.assertEqual(thread.task_tracker.waiters, {})


class TestSendingThreadTellsTheWaiter(unittest.TestCase):
    def test_the_decoder_that_asked_is_told_once_the_request_has_finished(self):
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")
        with self.assertRaises(_Stop):
            thread.run_busy_loop(_FakeRouter([_question("p-1", NOTIFY_ADDR)]))

        thread.add_finished_pull("p-1", BLOCKS)

        thread._notify_waiter.assert_called_once_with(NOTIFY_ADDR, "p-1", BLOCKS)
        # Told once: the address is not kept for a second word.
        self.assertEqual(thread.task_tracker.waiters, {})
        self.assertEqual(thread.task_tracker.get_finished_pull("p-1"), BLOCKS)

    def test_a_request_nobody_asked_about_is_not_told(self):
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")

        thread.add_finished_pull("p-1", BLOCKS)

        thread._notify_waiter.assert_not_called()

    def test_a_decoder_that_asked_is_told_after_the_request_finishes(self):
        # The word may come after the finish, when the question was the slower one.
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")
        thread.add_finished_pull("p-1", BLOCKS)

        with self.assertRaises(_Stop):
            thread.run_busy_loop(_FakeRouter([_question("p-1", NOTIFY_ADDR)]))

        # The answer had the blocks, so there is nobody left to tell.
        self.assertEqual(thread.task_tracker.waiters, {})
        thread._notify_waiter.assert_not_called()

    def test_an_address_is_dropped_when_the_request_has_nothing_to_pull(self):
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")
        with self.assertRaises(_Stop):
            thread.run_busy_loop(_FakeRouter([_question("p-1", NOTIFY_ADDR)]))

        thread.add_finished_pull("p-1", None)

        thread._notify_waiter.assert_not_called()
        self.assertEqual(thread.task_tracker.waiters, {})

    def test_an_address_is_dropped_with_the_request(self):
        # Once the decoder has confirmed its pull, a word would find no pull to start.
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")
        with self.assertRaises(_Stop):
            thread.run_busy_loop(_FakeRouter([_question("p-1", NOTIFY_ADDR)]))

        thread.task_tracker.update_done_task_count("p-1")

        self.assertEqual(thread.task_tracker.waiters, {})

    def test_a_word_that_cannot_be_sent_is_logged_and_the_socket_is_dropped(self):
        thread = _sending_thread(None)
        thread.task_tracker.add_req_to_process("p-1")
        with self.assertRaises(_Stop):
            thread.run_busy_loop(_FakeRouter([_question("p-1", NOTIFY_ADDR)]))
        # This test is about sending the word, so the real sender runs.
        thread._notify_waiter = mc.KVCacheSendingThread._notify_waiter.__get__(thread)
        broken = MagicMock()
        broken.send.side_effect = RuntimeError("no route")
        thread._notify_sockets[NOTIFY_ADDR] = broken

        with self.assertLogs("vllm", level="WARNING") as logs:
            thread.add_finished_pull("p-1", BLOCKS)

        # The blocks are kept for the decoder's next question, and the
        # broken socket is not used again.
        self.assertEqual(thread.task_tracker.get_finished_pull("p-1"), BLOCKS)
        self.assertEqual(thread._notify_sockets, {})
        broken.close.assert_called_once()
        self.assertTrue(any("p-1" in line and NOTIFY_ADDR in line for line in logs.output))


def _recv_thread(answer) -> mc.KVCacheRecvingThread:
    thread = mc.KVCacheRecvingThread.__new__(mc.KVCacheRecvingThread)
    thread.ready_poller = ReadyPoller(0.001)
    thread.pending_lock = threading.Lock()
    thread.pending_wakeup = threading.Event()
    thread.poll_thread = None
    thread._on_ready = {}
    thread._notified = deque()
    thread.task_tracker = MagicMock()
    thread._mark_failed_recv_request = MagicMock()
    thread._query_ready = answer
    return thread


class TestReceivingThreadWaitsForThePrefiller(unittest.TestCase):
    def test_the_pull_starts_once_the_prefiller_has_finished(self):
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        started = threading.Event()
        started_pull: dict = {}

        def on_ready(pull: PendingPull) -> None:
            started_pull["pull"] = pull
            started.set()

        thread = _recv_thread(lambda pull: BLOCKS)

        thread.add_pending_request(_pull(meta, deadline=time.monotonic() + 5), on_ready)

        self.assertTrue(started.wait(5))
        self.assertEqual((meta.remote_block_ids, meta.num_prompt_blocks), BLOCKS)
        self.assertIs(started_pull["pull"].meta, meta)
        self.assertEqual(len(thread.ready_poller), 0)
        thread.task_tracker.update_done_task_count.assert_not_called()

    def test_the_prefillers_word_starts_the_pull_with_no_further_question(self):
        # The first question is answered "not ready"; the prefiller then
        # sends the blocks to the address the decoder named.
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        asked = threading.Event()
        questions: list = []
        started = threading.Event()

        def not_yet(pull: PendingPull) -> None:
            questions.append(pull)
            asked.set()
            return None

        thread = _recv_thread(not_yet)
        thread.add_pending_request(_pull(meta, deadline=time.monotonic() + 5), lambda pull: started.set())
        self.assertTrue(asked.wait(5))

        # The prefiller names the request by its own id, which is not the decoder's.
        thread._note_notified("req-1", BLOCKS)

        self.assertTrue(started.wait(5))
        self.assertEqual((meta.remote_block_ids, meta.num_prompt_blocks), BLOCKS)
        # The word came in place of every question after the first. The
        # poller would ask again every millisecond without it.
        time.sleep(0.02)
        self.assertEqual(len(questions), 1)
        self.assertEqual(len(thread.ready_poller), 0)
        self.assertEqual(len(thread._notified), 0)

    def test_a_word_about_a_pull_that_is_not_pending_starts_nothing(self):
        started = threading.Event()
        thread = _recv_thread(lambda pull: BLOCKS)

        thread._note_notified("req-1", BLOCKS)

        self.assertEqual(len(thread._notified), 0)
        self.assertFalse(started.is_set())

    def test_a_word_naming_the_decoders_own_id_finds_no_pull(self):
        # Only the prefiller's id names the pull: the decoder's id may be
        # another request's id on the prefiller.
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        asked = threading.Event()
        started = threading.Event()
        thread = _recv_thread(lambda pull: asked.set() or None)
        thread.add_pending_request(_pull(meta, deadline=time.monotonic() + 5), lambda pull: started.set())
        self.assertTrue(asked.wait(5))

        thread._note_notified("d-1", BLOCKS)

        self.assertFalse(started.is_set())
        self.assertEqual(len(thread.ready_poller), 1)

    def test_a_pull_that_starts_from_a_word_and_cannot_begin_is_reported_as_failed(self):
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        asked = threading.Event()
        thread = _recv_thread(lambda pull: asked.set() or None)
        thread.add_pending_request(
            _pull(meta, deadline=time.monotonic() + 5), MagicMock(side_effect=RuntimeError("no port"))
        )
        self.assertTrue(asked.wait(5))

        with self.assertLogs("vllm", level="ERROR"):
            thread._note_notified("req-1", BLOCKS)
            failed = threading.Event()
            thread._mark_failed_recv_request.side_effect = lambda *args: failed.set()
            self.assertTrue(failed.wait(5))

        thread._mark_failed_recv_request.assert_called_once_with("d-1", ([23, 24],))
        self.assertEqual(len(thread.ready_poller), 0)

    def test_a_pull_is_asked_about_until_the_prefiller_answers(self):
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        answers = [None, None]
        started = threading.Event()
        thread = _recv_thread(lambda pull: answers.pop(0) if answers else BLOCKS)

        thread.add_pending_request(_pull(meta, deadline=time.monotonic() + 5), lambda pull: started.set())

        self.assertTrue(started.wait(5))
        self.assertEqual(answers, [])

    def test_a_pull_that_waited_too_long_is_reported_as_failed(self):
        failed = threading.Event()
        thread = _recv_thread(lambda pull: None)
        thread._mark_failed_recv_request.side_effect = lambda *args: failed.set()

        thread.add_pending_request(_pull(SimpleNamespace(), deadline=time.monotonic() - 1), MagicMock())

        self.assertTrue(failed.wait(5))
        thread._mark_failed_recv_request.assert_called_once_with("d-1", ([23, 24],))
        thread.task_tracker.update_done_task_count.assert_called_once_with("d-1")
        self.assertEqual(len(thread.ready_poller), 0)

    def test_a_pull_that_cannot_start_is_reported_as_failed_and_the_thread_goes_on(self):
        meta = SimpleNamespace(remote_block_ids=None, num_prompt_blocks=0)
        second_started = threading.Event()
        broken = _pull(meta, deadline=time.monotonic() + 5)
        broken.request_id = "d-broken"
        later = _pull(meta, deadline=time.monotonic() + 5)
        later.request_id = "d-later"
        thread = _recv_thread(lambda pull: BLOCKS)

        def cannot_start(pull: PendingPull) -> None:
            raise RuntimeError("no handshake port")

        with self.assertLogs("vllm", level="ERROR"):
            thread.add_pending_request(broken, cannot_start)
            thread.add_pending_request(later, lambda pull: second_started.set())
            self.assertTrue(second_started.wait(5))

        # The broken pull is reported as failed to load, and does not stop the thread.
        thread._mark_failed_recv_request.assert_called_once_with("d-broken", ([23, 24],))
        self.assertTrue(second_started.is_set())


class _FakeReq:
    """Stands in for a socket to the prefiller."""

    def __init__(self, reply: bytes | None) -> None:
        # No reply: the prefiller cannot be reached and sending fails.
        self._reply = reply
        self.sent: list[bytes] = []
        self.closed = False

    def send(self, data: bytes) -> None:
        if self._reply is None:
            raise RuntimeError("prefiller unreachable")
        self.sent.append(data)

    def recv(self) -> bytes:
        assert self._reply is not None
        return self._reply

    def close(self) -> None:
        self.closed = True


class TestQueryingThePrefiller(unittest.TestCase):
    def _thread_with_socket(self, sock: _FakeReq) -> mc.KVCacheRecvingThread:
        thread = mc.KVCacheRecvingThread.__new__(mc.KVCacheRecvingThread)
        thread._get_remote_socket = MagicMock(return_value=sock)
        thread._return_remote_socket = MagicMock()
        return thread

    def test_the_prefiller_answer_is_returned(self):
        pull = _pull(None, deadline=0.0)
        sock = _FakeReq(make_ready_reply("req-1", BLOCKS[0], BLOCKS[1]))
        thread = self._thread_with_socket(sock)

        self.assertEqual(thread._query_ready(pull), BLOCKS)
        # A decoder with no address of its own asks to be answered only.
        self.assertEqual(sock.sent, [make_query("req-1", None)])
        thread._return_remote_socket.assert_called_once_with(sock, "10.0.0.1", 20003)
        self.assertFalse(sock.closed)

    def test_the_question_names_the_decoders_address(self):
        pull = _pull(None, deadline=0.0)
        pull.notify_addr = NOTIFY_ADDR
        sock = _FakeReq(make_ready_reply("req-1", BLOCKS[0], BLOCKS[1]))
        thread = self._thread_with_socket(sock)

        self.assertEqual(thread._query_ready(pull), BLOCKS)

        self.assertEqual(sock.sent, [make_query("req-1", NOTIFY_ADDR)])

    def test_a_notification_is_read_like_an_answer(self):
        # The prefiller may finish between the question and its answer.
        pull = _pull(None, deadline=0.0)
        sock = _FakeReq(make_ready_notify("req-1", BLOCKS[0], BLOCKS[1]))
        thread = self._thread_with_socket(sock)

        self.assertEqual(thread._query_ready(pull), BLOCKS)

    def test_an_unreachable_prefiller_counts_as_not_ready(self):
        pull = _pull(None, deadline=0.0)
        sock = _FakeReq(None)
        thread = self._thread_with_socket(sock)

        self.assertIsNone(thread._query_ready(pull))

        # A request socket cannot be used again after a failed exchange.
        self.assertTrue(sock.closed)
        thread._return_remote_socket.assert_not_called()


def _worker() -> mc.MooncakeConnectorWorker:
    worker = mc.MooncakeConnectorWorker.__new__(mc.MooncakeConnectorWorker)
    worker.pcp_size = 1
    worker.dcp_size = 1
    worker._is_hma_required = False
    worker._prefill_tp_size = 4
    worker._get_remote_rank = MagicMock(return_value=[2])
    worker.kv_recv_thread = MagicMock()
    worker.kv_recv_thread.wait_prefill_timeout = 50.0
    return worker


def _pending_meta() -> SimpleNamespace:
    return SimpleNamespace(
        remote_block_ids=None,
        remote_request_id="req-1",
        remote_host="10.0.0.1",
        remote_port=20001,
        remote_ptp_size=4,
        remote_pcp_size=1,
        remote_dcp_size=1,
        local_block_ids=(([23],),),
        num_external_tokens=128,
    )


class TestWorkerWaitsForThePrefiller(unittest.TestCase):
    def test_the_pull_is_registered_and_starts_the_normal_way_later(self):
        worker = _worker()
        meta = _pending_meta()

        worker._wait_for_prefill("d-1", meta)

        worker.kv_recv_thread.add_pending_request.assert_called_once()
        pull, on_ready = worker.kv_recv_thread.add_pending_request.call_args.args
        # The worker asks the prefiller rank that serves this request, and
        # names where the prefiller can send that it has finished.
        self.assertEqual(pull.handshake_port, 20003)
        self.assertIs(pull.notify_addr, worker.kv_recv_thread.notify_addr)
        self.assertEqual(pull.local_block_ids, (([23],),))
        self.assertAlmostEqual(pull.deadline - pull.started_at, 50.0, places=2)
        self.assertIs(pull.meta, meta)
        # Once the prefiller's blocks arrive, the pull starts the usual way.
        worker._start_pull = MagicMock()

        on_ready(pull)

        worker._start_pull.assert_called_once_with("d-1", meta)

    def test_the_wait_is_logged_when_the_pull_starts(self):
        worker = _worker()
        meta = _pending_meta()

        worker._wait_for_prefill("d-1", meta)
        _, on_ready = worker.kv_recv_thread.add_pending_request.call_args.args
        worker._start_pull = MagicMock()

        with self.assertLogs("vllm", level="INFO") as logs:
            on_ready(SimpleNamespace(request_id="d-1", meta=meta, started_at=time.monotonic() - 0.25))

        lines = [line for line in logs.output if "request d-1 waited" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"request d-1 waited 2\d\d ms for the prefiller to finish, pulling 128 tokens")

    def test_context_parallel_is_refused(self):
        worker = _worker()
        meta = _pending_meta()
        meta.remote_pcp_size = 2

        with self.assertRaises(NotImplementedError):
            worker._wait_for_prefill("d-1", meta)

        worker.kv_recv_thread.add_pending_request.assert_not_called()


if __name__ == "__main__":
    unittest.main()


class TestReceivingThreadTimesThePull(unittest.TestCase):
    @staticmethod
    def _transfer_thread() -> mc.KVCacheRecvingThread:
        thread = mc.KVCacheRecvingThread.__new__(mc.KVCacheRecvingThread)
        thread._is_failed_recv_request = MagicMock(return_value=False)
        thread._mark_failed_recv_request = MagicMock()
        thread._transfer_kv_cache_all_groups = MagicMock()
        thread._mark_request_task_done = MagicMock(return_value=True)
        thread.pending_reformat = {}
        thread.pending_reformat_lock = threading.Lock()
        thread.task_tracker = mc.KVCacheTaskTracker()
        thread.proc_not_transfer_request = {}
        thread.proc_not_transfer_request_lock = threading.Lock()
        thread.request_queue = MagicMock()
        thread._send_done_signal_to_free_remote_port = MagicMock()
        thread._send_done_recv_signal = MagicMock()
        thread.pull_started = {}
        thread.pull_blocks = defaultdict(int)
        thread.pull_timing_lock = threading.Lock()
        return thread

    @staticmethod
    def _request(request_id: str, all_task_done: bool) -> dict:
        return {
            "request_id": request_id,
            "remote_request_id": "req-1",
            "local_block_ids": ((1,),),
            "remote_block_ids": ((2,), (3,)),
            "all_task_done": all_task_done,
            "awaiting_kvs": True,
            "remote_port_send_num": {},
            "remote_host": "10.0.0.1",
            "remote_handshake_port": 20001,
        }

    def test_the_pull_of_a_request_is_timed_from_the_first_transfer_to_the_last(self):
        thread = self._transfer_thread()
        thread.task_tracker.reqs_to_process.add("d-1")
        # 第一笔是这条请求的分片之一，最后一笔才结束整条请求。
        thread._mark_request_task_done = MagicMock(side_effect=[False, True])

        with self.assertNoLogs("vllm", level="INFO"):
            thread._handle_request(self._request("d-1", all_task_done=False))
        with self.assertLogs("vllm", level="INFO") as logs:
            thread._handle_request(self._request("d-1", all_task_done=True))

        lines = [line for line in logs.output if "pull of request d-1" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"pull of request d-1 moved 4 blocks in \d+ ms$")
        self.assertNotIn("d-1", thread.pull_started)
        self.assertNotIn("d-1", thread.pull_blocks)

    def test_a_failed_pull_is_said_so(self):
        thread = self._transfer_thread()
        thread._is_failed_recv_request = MagicMock(return_value=True)
        thread.task_tracker.reqs_to_process.add("d-1")

        with self.assertLogs("vllm", level="INFO") as logs:
            thread._handle_request(self._request("d-1", all_task_done=True))

        lines = [line for line in logs.output if "pull of request d-1" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"pull of request d-1 moved 2 blocks in \d+ ms \(failed\)$")
