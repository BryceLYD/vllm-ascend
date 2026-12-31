# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendTimedMultiConnector, which logs the points of each request's path."""

# Standard
import itertools
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

# First Party
import tests.ut.distributed.timed_multi_connector._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.ascend_timed_multi_connector import (
    STORE_REPORT_WAIT,
    AscendTimedMultiConnector,
)

# The class this connector inherits from, which provides the MultiConnector
# behavior it passes everything on to.
_PARENT = AscendTimedMultiConnector.__mro__[1]
# vLLM's wrapper of the children's worker reports, as the mocked core has it.
_WRAPPER = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.multi_connector"].MultiKVConnectorWorkerMetadata
_METASERVER = "http://10.0.0.1:9000/v1/metaserver"


def _clock(step_seconds: float):
    """A clock for the worker's timing: it moves forward by ``step_seconds`` each time it is read.

    Tests patch ``time.perf_counter`` with it, so that a child looks slow or
    fast by construction and the result does not depend on the machine.
    """
    ticks = itertools.count(0, step_seconds)
    return lambda: next(ticks)


class _Pool:
    """A child that stands in for the KV pool connector."""

    def __init__(self) -> None:
        self.start_load_kv = MagicMock()
        self.update_connector_output = MagicMock()


class _Push:
    """A child that stands in for the push connector."""

    def __init__(self) -> None:
        self.start_load_kv = MagicMock()
        self.update_connector_output = MagicMock()


def _decoder_request() -> MagicMock:
    """A request as the layerwise proxy sends it to the decoder."""
    request = MagicMock()
    request.request_id = "req-1"
    request.kv_transfer_params = {"do_remote_prefill": True, "metaserver": _METASERVER}
    return request


def _prefiller_request() -> MagicMock:
    """A request as the layerwise proxy sends it to the prefiller."""
    request = _decoder_request()
    request.kv_transfer_params = {"do_remote_decode": True}
    return request


def _output(recving: frozenset[str] = frozenset(), sending: frozenset[str] = frozenset()) -> MagicMock:
    """What the workers report to the scheduler about finished transfers."""
    output = MagicMock()
    output.finished_recving = set(recving)
    output.finished_sending = set(sending)
    return output


class _Harness:
    """A connector with a push child and a KV pool child."""

    def __init__(self) -> None:
        self.connector = AscendTimedMultiConnector.__new__(AscendTimedMultiConnector)
        self.pool = _Pool()
        self.push = _Push()
        self.connector._connectors = [self.push, self.pool]
        self.connector._timelines = {}

    def lookup(self, request: MagicMock, num_computed_tokens: int = 0) -> tuple[int, bool]:
        return self.connector.get_num_new_matched_tokens(request, num_computed_tokens)

    def allocate(self, request: MagicMock, num_external_tokens: int) -> None:
        self.connector.update_state_after_alloc(request, "blocks", num_external_tokens)


class TestStepLines(unittest.TestCase):
    """The worker's line for each request in a step: what the step did for it."""

    @staticmethod
    def _pool_reading(harness: _Harness, tokens: int) -> None:
        harness.connector._side = "prefiller"
        harness.connector._step = None
        pool = MagicMock()
        pool.__class__ = type("AscendStoreConnector", (), {})
        request = SimpleNamespace(
            req_id="req-1",
            load_spec=SimpleNamespace(can_load=True, token_len=0, kvpool_cached_tokens=tokens),
        )
        pool.has_connector_metadata.return_value = True
        pool._get_connector_metadata.return_value = SimpleNamespace(requests=[request])
        harness.pool = pool
        harness.connector._connectors = [harness.push, pool]

    @staticmethod
    def _pushing(harness: _Harness, start: int, count: int, computed: int, before: int) -> None:
        state = SimpleNamespace(
            destinations={
                0: SimpleNamespace(transfer_params={"num_computed_tokens": start, "num_external_tokens": count})
            },
            available_layers={"k": (computed, None), "v": (computed, None)},
            metadata=SimpleNamespace(num_computed_tokens=before),
        )
        harness.push.connector_worker = SimpleNamespace(
            _reqs_send_state={"req-1": state}, _prefilling_request_ids=("req-1",)
        )

    def _step(self, harness: _Harness) -> list[str]:
        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)
            harness.connector.wait_for_save()
        return [line for line in logs.output if "work of request" in line]

    def test_a_prefiller_step_names_the_pool_read_the_forward_and_the_push(self):
        harness = _Harness()
        self._pool_reading(harness, 256)
        self._pushing(harness, start=0, count=8512, computed=8512, before=7936)

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"AscendTimedMultiConnector: work of request req-1 in one step on the prefiller: "
            r"the KV pool read 256 tokens in 10 ms; "
            r"the forward took 10 ms, computing tokens 7936 to 8512; "
            r"waiting for the push of 8512 tokens from token 0 took 10 ms$",
        )

    def test_a_decoder_step_names_the_pool_read_and_the_forward(self):
        harness = _Harness()
        self._pool_reading(harness, 7936)
        harness.connector._side = "decoder"

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"work of request req-1 in one step on the decoder: the KV pool read 7936 tokens in 10 ms; "
            r"the forward took 10 ms$",
        )

    def test_a_step_without_a_pool_read_names_the_push_only(self):
        harness = _Harness()
        harness.connector._side = "prefiller"
        harness.connector._step = None
        self._pushing(harness, start=0, count=615, computed=615, before=0)

        lines = self._step(harness)

        self.assertRegex(
            lines[0], r"the KV pool read 0 tokens in 0 ms; the forward took 10 ms, computing tokens 0 to 615;"
        )

    def test_a_decoder_step_with_nothing_to_read_writes_no_line(self):
        harness = _Harness()
        harness.connector._side = "decoder"
        harness.connector._step = None

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)
            harness.connector.wait_for_save()

        self.assertEqual([line for line in logs.output if "work of request" in line], [])


class TestTimelines(unittest.TestCase):
    """Each request leaves one line with the time it reached each point of its path."""

    def _decoder_request(self, harness: _Harness) -> MagicMock:
        request = _decoder_request()
        with (
            patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(615, True)),
            patch.object(_PARENT, "update_state_after_alloc"),
        ):
            harness.lookup(request)
            harness.allocate(request, 615)
        return request

    def test_decoder_line_is_logged_once_at_the_first_step(self):
        harness = _Harness()
        self._decoder_request(harness)
        step = MagicMock()
        step.num_scheduled_tokens = {"req-1": 615}

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch.object(_PARENT, "build_connector_meta", return_value="metadata", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(_output(recving={"req-1"}))
            self.assertEqual(harness.connector.build_connector_meta(step), "metadata")
            harness.connector.build_connector_meta(step)

        lines = [line for line in logs.output if "timings of request req-1 on the decoder" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"lookup \d+ ms; allocated \d+ ms after the lookup")
        self.assertRegex(lines[0], r"kv ready \d+ ms after the allocation")
        self.assertRegex(lines[0], r"first step \d+ ms after that; in all \d+ ms")

    def test_decoder_line_waits_for_the_kv(self):
        harness = _Harness()
        self._decoder_request(harness)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.update_connector_output(_output())

    def _end_on_prefiller(self, harness: _Harness) -> MagicMock:
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so a request that ends was pushed as well.
        request = _prefiller_request()
        with (
            patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)),
            patch.object(_PARENT, "update_state_after_alloc"),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.lookup(request)
            harness.allocate(request, 0)
        with (
            patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.request_finished_all_groups(request, ([0, 1],))
        return request

    @staticmethod
    def _store_report(queued_at: float, started_at: float, done_at: float, succeeded: bool = True) -> MagicMock:
        output = _output()
        output.kv_connector_worker_meta.store_timings = {"req-1": (queued_at, started_at, done_at, succeeded)}
        return output

    def test_prefiller_line_waits_for_the_pool_to_report_the_store(self):
        # The pool stores a request after it has finished, in the worker. The
        # line is written once the worker has reported when that happened.
        harness = _Harness()
        self._end_on_prefiller(harness)
        self.assertEqual(list(harness.connector._timelines), ["req-1"])

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(
                self._store_report(queued_at=100.0, started_at=100.5, done_at=103.25)
            )

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"compute and push finished \d+ ms after the allocation; in all \d+ ms")
        self.assertNotIn("sending finished", lines[0])
        self.assertRegex(
            lines[0],
            r"stored into the pool 3250 ms after the store was queued "
            r"\(the store itself took 2750 ms, 500 ms of it waiting behind other stores\)$",
        )
        self.assertEqual(harness.connector._timelines, {})

    def test_a_failed_store_is_said_so(self):
        harness = _Harness()
        self._end_on_prefiller(harness)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(
                self._store_report(queued_at=100.0, started_at=100.0, done_at=160.0, succeeded=False)
            )

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertRegex(lines[0], r"the store itself took 60000 ms, 0 ms of it waiting behind other stores, failed\)$")

    def test_prefiller_line_without_a_store_report_is_written_after_the_wait(self):
        # Nothing to store, or a stuck store thread: the line is still
        # written, and says that the pool did not report the store.
        harness = _Harness()
        self._end_on_prefiller(harness)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.update_connector_output(_output())
        self.assertEqual(list(harness.connector._timelines), ["req-1"])

        later = time.time() + STORE_REPORT_WAIT + 1
        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch("vllm_ascend.distributed.kv_transfer.ascend_timed_multi_connector.time.time", return_value=later),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(_output())

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].endswith("stored into the pool not reported"))
        self.assertEqual(harness.connector._timelines, {})

    def test_a_decoder_line_says_nothing_about_a_store(self):
        harness = _Harness()
        self._decoder_request(harness)
        step = MagicMock()
        step.num_scheduled_tokens = {"req-1": 615}

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch.object(_PARENT, "build_connector_meta", return_value="metadata", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(_output(recving={"req-1"}))
            harness.connector.build_connector_meta(step)

        self.assertNotIn("stored into the pool", logs.output[0])

    def test_the_workers_reports_are_passed_on_the_way_vllm_expects(self):
        # vLLM's core takes the children's reports only wrapped in its own
        # MultiKVConnectorWorkerMetadata, in the children's order, and None
        # while every child reports nothing. It stopped the prefiller's
        # engine on the single merged report this used to return.
        harness = _Harness()
        push_report, pool_report = MagicMock(name="push report"), MagicMock(name="pool report")
        harness.push.build_connector_worker_meta = MagicMock(return_value=push_report)
        harness.pool.build_connector_worker_meta = MagicMock(return_value=pool_report)

        wrapped = harness.connector.build_connector_worker_meta()
        self.assertIsInstance(wrapped, _WRAPPER)
        self.assertEqual(tuple(wrapped.metadata), (push_report, pool_report))

        harness.pool.build_connector_worker_meta = MagicMock(return_value=None)
        self.assertEqual(tuple(harness.connector.build_connector_worker_meta().metadata), (push_report, None))

        harness.push.build_connector_worker_meta = MagicMock(return_value=None)
        self.assertIsNone(harness.connector.build_connector_worker_meta())

    def test_the_store_times_are_read_from_inside_vllms_wrapper(self):
        # On the worker's side the pool's report travels inside the wrapper,
        # and the scheduler reads it there once the core has handed each
        # child its own report; the wrapper is left on the output.
        harness = _Harness()
        self._end_on_prefiller(harness)
        output = _output()
        pool_report = MagicMock(name="pool report")
        pool_report.store_timings = {"req-1": (100.0, 100.5, 103.25, True)}
        wrapper = _WRAPPER(metadata=(MagicMock(name="push report"), pool_report))
        output.kv_connector_worker_meta = wrapper

        with self.assertLogs("vllm", level="INFO") as logs:
            harness.connector.update_connector_output(output)

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"stored into the pool 3250 ms after the store was queued")
        self.assertIs(output.kv_connector_worker_meta, wrapper)
        harness.pool.update_connector_output.assert_called_once_with(output)
        self.assertEqual(harness.connector._timelines, {})

    def test_decoder_timeline_is_dropped_when_the_request_ends(self):
        harness = _Harness()
        request = self._decoder_request(harness)
        self.assertEqual(list(harness.connector._timelines), ["req-1"])

        with patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)):
            harness.connector.request_finished_all_groups(request, ([0, 1],))

        self.assertEqual(harness.connector._timelines, {})


class TestStartLoad(unittest.TestCase):
    def test_a_child_that_takes_time_is_logged(self):
        # A child that loads synchronously keeps the worker until its read
        # is over, so the worker says how long each child took.
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)

        lines = [line for line in logs.output if "start_load_kv kept the worker for" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("_Pool 10 ms", lines[0])

    def test_children_that_return_at_once_are_not_logged(self):
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.0005)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.start_load_kv(None)

    def test_the_children_are_called_in_the_configured_order(self):
        harness = _Harness()
        order: list[Any] = []
        for child in (harness.push, harness.pool):
            child.start_load_kv.side_effect = lambda *args, _child=child, **kwargs: order.append(_child)

        harness.connector.start_load_kv(None)

        self.assertEqual(order, [harness.push, harness.pool])


class TestWaitForSave(unittest.TestCase):
    def test_a_slow_wait_for_save_is_logged(self):
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this wait is the time the push took.
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.04)),
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.wait_for_save()

        lines = [line for line in logs.output if "wait_for_save kept the worker for" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"wait_for_save kept the worker for 40 ms")

    def test_a_wait_for_save_that_returns_at_once_is_not_logged(self):
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.0005)),
            patch.object(_PARENT, "wait_for_save"),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.wait_for_save()


class TestHandlePreemptions(unittest.TestCase):
    def test_a_slow_handle_preemptions_is_logged(self):
        # Every step begins with this call, and the KV pool child waits in it
        # for its previous save, so a slow call is a step that waited for a save.
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.04)),
            patch.object(_PARENT, "handle_preemptions", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.handle_preemptions("metadata")

        lines = [line for line in logs.output if "handle_preemptions kept the worker for" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"handle_preemptions kept the worker for 40 ms")

    def test_a_handle_preemptions_that_returns_at_once_is_not_logged(self):
        harness = _Harness()

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.0005)),
            patch.object(_PARENT, "handle_preemptions", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.handle_preemptions("metadata")


class TestPushProgress(unittest.TestCase):
    def test_push_progress_at_the_end_of_the_forward_is_logged(self):
        # The push child's worker keeps, for each request, the layers computed
        # and the layers sent. The line says whether the push overlapped the forward.
        harness = _Harness()
        state = SimpleNamespace(
            available_layers={f"layer.{index}": (615, None) for index in range(4)},
            destinations={
                (0, 0, 0): SimpleNamespace(
                    sent_tokens={"layer.0": 615},
                    pending_layers=set(),
                    metadata_future=None,
                    required_layers={f"layer.{index}" for index in range(4)},
                )
            },
        )
        harness.push.connector_worker = SimpleNamespace(
            _reqs_send_state={"req-1": state}, _prefilling_request_ids=("req-1",)
        )

        with (
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.wait_for_save()

        lines = [line for line in logs.output if "push progress" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"request req-1 has 4 layers computed, 1 sent, up to 0 being sent, at least 3 not sent yet; "
            r"the decoder's block addresses are known \(1 of 1 decoder workers take this request's KV\)",
        )

    def test_push_progress_counts_only_the_workers_that_take_the_kv(self):
        # With TP 8 each of a request's destinations is one decoder worker, and
        # only the one of the same rank takes its KV. The others never send a
        # layer back; counting them read every layer as not sent.
        harness = _Harness()
        layers = {f"layer.{index}" for index in range(4)}
        taking = SimpleNamespace(
            sent_tokens={layer: 615 for layer in layers},
            pending_layers=set(),
            metadata_future=None,
            required_layers=set(layers),
        )
        passing = SimpleNamespace(sent_tokens={}, pending_layers=set(), metadata_future=None, required_layers=set())
        state = SimpleNamespace(
            available_layers={layer: (615, None) for layer in layers},
            destinations={(0, 0, 0): taking, **{(0, 0, rank): passing for rank in range(1, 8)}},
        )
        harness.push.connector_worker = SimpleNamespace(
            _reqs_send_state={"req-1": state}, _prefilling_request_ids=("req-1",)
        )

        with (
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.wait_for_save()

        lines = [line for line in logs.output if "push progress" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"request req-1 has 4 layers computed, 4 sent, up to 0 being sent, at least 0 not sent yet; "
            r"the decoder's block addresses are known \(1 of 8 decoder workers take this request's KV\)",
        )


if __name__ == "__main__":
    unittest.main()
