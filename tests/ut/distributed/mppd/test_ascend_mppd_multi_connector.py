# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendMPPDMultiConnector, which combines the KV pool and the layerwise push."""

# Standard
import itertools
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E502
from tests.ut.distributed.mppd._env import mock_deps
from vllm_ascend.distributed.kv_transfer.ascend_mppd_multi_connector import (
    POOL_CONNECTOR_NAMES,
    STORE_REPORT_WAIT,
    AscendMPPDMultiConnector,
    _children_by_name,
    _first_child,
    _push_child,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import KVSourcePlan, RequestTimeline

BLOCK_SIZE = 128
# The class this connector inherits from, which provides the MultiConnector
# behavior it falls back to.
_PARENT = AscendMPPDMultiConnector.__mro__[1]
# vLLM's wrapper of the children's worker reports, as the mocked core has it.
_WRAPPER = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.multi_connector"].MultiKVConnectorWorkerMetadata
_EMPTY = "empty"
_METASERVER = "http://10.0.0.1:9000/v1/metaserver"


def _clock(step_seconds: float):
    """A clock for the worker's timing: it moves forward by ``step_seconds`` each time it is read.

    Tests patch ``time.perf_counter`` with it, so that a child looks slow or
    fast by construction and the result does not depend on the machine.
    """
    ticks = itertools.count(0, step_seconds)
    return lambda: next(ticks)


class _Blocks:
    """A request's blocks: one block per BLOCK_SIZE tokens."""

    def __init__(self, prompt_tokens: int, prefix_cached_tokens: int) -> None:
        num_blocks = -(-prompt_tokens // BLOCK_SIZE)
        self.all_block_ids = tuple(range(num_blocks))
        num_cached = prefix_cached_tokens // BLOCK_SIZE
        self.free_block_ids = list(range(num_cached, num_blocks))

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        return [list(self.free_block_ids)]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return (list(self.all_block_ids),)

    def new_empty(self) -> str:
        return _EMPTY


def _request(prompt_tokens: int, **transfer_params: Any) -> MagicMock:
    request = MagicMock()
    request.request_id = "req-1"
    request.prompt_token_ids = [0] * prompt_tokens
    request.kv_transfer_params = {
        "do_remote_prefill": True,
        "metaserver": _METASERVER,
        **transfer_params,
    }
    return request


class _Harness:
    """A connector with a KV pool child, a push child and one unrelated child."""

    def __init__(self, pool_tokens: int, *, pool_loads_async: bool = False) -> None:
        self.connector = AscendMPPDMultiConnector.__new__(AscendMPPDMultiConnector)
        self.pool = MagicMock()
        self.pool.get_num_new_matched_tokens.return_value = (pool_tokens, pool_loads_async)
        self.transfer = MagicMock()
        self.other = MagicMock()
        # The unrelated child sits between the two, as a config may list them.
        self.connector._connectors = [self.pool, self.other, self.transfer]
        self.connector._pool = self.pool
        self.connector._transfer = self.transfer
        self.connector._plans = {}
        self.connector._timelines = {}
        self.connector._block_size = BLOCK_SIZE
        self.connector._transfer_group_ids = (0,)
        self.connector._merges = True

    def lookup(self, request: MagicMock, num_computed_tokens: int = 0) -> tuple[int, bool]:
        return self.connector.get_num_new_matched_tokens(request, num_computed_tokens)

    def allocate(self, request: MagicMock, blocks: _Blocks, num_external_tokens: int) -> None:
        self.connector.update_state_after_alloc(request, blocks, num_external_tokens)

    def child_blocks(self, child: MagicMock) -> Any:
        """The blocks a child was last given."""
        return child.update_state_after_alloc.call_args.args[1]


class TestLookup(unittest.TestCase):
    def test_pool_prefix_is_taken_and_the_rest_is_pushed(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)

        self.assertEqual(harness.lookup(request), (615, True))

        harness.pool.get_num_new_matched_tokens.assert_called_once_with(request, 0)
        # The push child is told that the decoder already holds the pool part.
        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 256)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(0, 256, 359, 615)},
        )

    def test_the_split_is_logged_once(self):
        # The push path logs nothing unless it fails, so this line is how a
        # run shows that a request took the pool and the push.
        harness = _Harness(pool_tokens=256)

        with self.assertLogs("vllm", level="INFO") as logs:
            harness.lookup(_request(615))

        lines = [line for line in logs.output if "AscendMPPDMultiConnector: request" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("req-1", lines[0])
        self.assertIn("256 tokens from the KV pool and 359 from the push", lines[0])
        self.assertIn("starts at token 256", lines[0])

    def test_a_request_that_is_not_merged_logs_no_split(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        del request.kv_transfer_params["metaserver"]

        with (
            patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.lookup(request)

    def test_prefix_cache_hit_counts_as_held(self):
        harness = _Harness(pool_tokens=256)

        self.assertEqual(harness.lookup(_request(615), num_computed_tokens=128), (487, True))

        harness.pool.get_num_new_matched_tokens.assert_called_once()
        self.assertEqual(
            harness.pool.get_num_new_matched_tokens.call_args.args[1],
            128,
        )
        harness.transfer.get_num_new_matched_tokens.assert_called_once()
        self.assertEqual(
            harness.transfer.get_num_new_matched_tokens.call_args.args[1],
            384,
        )

    def test_whole_prompt_in_pool_pushes_the_block_of_the_last_token(self):
        harness = _Harness(pool_tokens=511)
        request = _request(512)

        self.assertEqual(harness.lookup(request), (512, True))

        # The pool never reports the last prompt token, so a prompt that is
        # fully in the pool yields one token less than its length. The push
        # then takes the whole block that holds that token. The push child is
        # told that the decoder holds the tokens before that block, 384 of
        # them: with the 128 tokens the push is asked for, they add up to the
        # prompt's length, which is what tells the prefiller it is done.
        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 384)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(0, 511, 128, 512)},
        )

    def test_whole_prompt_in_pool_with_a_prefix_cache_hit_reports_each_token_once(self):
        # The prefix cache holds 128 tokens, so vLLM can be told at most
        # 512 - 128 = 384 external tokens. The pool part and the pushed
        # block overlap in 127 tokens, but each token is reported once.
        harness = _Harness(pool_tokens=383)
        request = _request(512)

        self.assertEqual(harness.lookup(request, num_computed_tokens=128), (384, True))

        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 384)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(128, 383, 128, 512)},
        )

    def test_what_the_push_child_is_told_adds_up_to_the_prompt(self):
        # The prefiller announces that it is done once it has written, for
        # every layer, the tokens the decoder is said to hold plus the tokens
        # the push is asked for. It never writes more tokens than the prompt
        # has, so the two numbers have to add up to the prompt's length,
        # also when the pool part ends inside the last block.
        for pool_tokens in (0, 128, 256, 384, 511):
            with self.subTest(pool_tokens=pool_tokens):
                harness = _Harness(pool_tokens=pool_tokens)
                request = _request(512)

                harness.lookup(request)

                held = harness.transfer.get_num_new_matched_tokens.call_args.args[1]
                plan = harness.connector._plans["req-1"]
                self.assertEqual(held, plan.transfer_start)
                self.assertEqual(held % BLOCK_SIZE, 0)
                self.assertEqual(held + plan.transfer_tokens, 512)

    def test_no_pool_hit_pushes_the_whole_prompt(self):
        harness = _Harness(pool_tokens=0)

        self.assertEqual(harness.lookup(_request(615)), (615, True))

        harness.transfer.get_num_new_matched_tokens.assert_called_once()
        self.assertEqual(
            harness.transfer.get_num_new_matched_tokens.call_args.args[1],
            0,
        )

    def test_repeated_lookup_keeps_one_plan(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)

        harness.lookup(request)
        harness.lookup(request)

        self.assertEqual(list(harness.connector._plans), ["req-1"])

    def test_pool_hit_off_the_block_boundary_falls_back(self):
        harness = _Harness(pool_tokens=200)
        request = _request(615)

        with patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(7, False)) as fallback:
            self.assertEqual(harness.lookup(request, 128), (7, False))

        fallback.assert_called_once_with(request, 128)
        harness.transfer.get_num_new_matched_tokens.assert_not_called()
        self.assertEqual(harness.connector._plans, {})

    def test_request_without_metaserver_is_not_merged(self):
        # Requests of the sequential pull path carry no metaserver endpoint;
        # only the layerwise proxy's decode legs do.
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        del request.kv_transfer_params["metaserver"]

        with patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)) as fallback:
            self.assertEqual(harness.lookup(request), (0, False))

        fallback.assert_called_once_with(request, 0)
        harness.pool.get_num_new_matched_tokens.assert_not_called()

    def test_request_without_remote_prefill_is_not_merged(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        request.kv_transfer_params = {}

        with patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)) as fallback:
            self.assertEqual(harness.lookup(request), (0, False))

        fallback.assert_called_once_with(request, 0)
        harness.pool.get_num_new_matched_tokens.assert_not_called()

    def test_disabled_connector_is_not_merged(self):
        harness = _Harness(pool_tokens=256)
        harness.connector._merges = False

        with patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)):
            self.assertEqual(harness.lookup(_request(615)), (0, False))

        harness.pool.get_num_new_matched_tokens.assert_not_called()


class TestAllocate(unittest.TestCase):
    def test_pool_reads_its_part_and_the_push_takes_the_same_blocks(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=0)
        harness.lookup(request)

        harness.allocate(request, blocks, 615)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 256)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 359)
        # The push child indexes the request's whole block list by token
        # position, so it gets the very same blocks, unfiltered.
        self.assertIs(harness.child_blocks(harness.transfer), blocks)
        self.assertEqual(harness.connector._plans, {})

    def test_prefix_cached_blocks_are_not_filtered_either(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=128)
        harness.lookup(request, num_computed_tokens=128)

        harness.allocate(request, blocks, 487)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 256)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 231)
        self.assertIs(harness.child_blocks(harness.transfer), blocks)

    def test_whole_prompt_in_pool_pushes_the_block_of_the_last_token(self):
        harness = _Harness(pool_tokens=511)
        request = _request(512)
        blocks = _Blocks(512, prefix_cached_tokens=0)
        harness.lookup(request)

        harness.allocate(request, blocks, 512)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 511)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 128)
        self.assertIs(harness.child_blocks(harness.transfer), blocks)

    def test_whole_prompt_in_pool_with_a_prefix_cache_hit_allocates_each_token_once(self):
        harness = _Harness(pool_tokens=383)
        request = _request(512)
        blocks = _Blocks(512, prefix_cached_tokens=128)
        harness.lookup(request, num_computed_tokens=128)

        # vLLM allocated 384 external tokens: the 512-token prompt minus the
        # 128 prefix-cached tokens, although pool and push together cover 511.
        harness.allocate(request, blocks, 384)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 383)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 128)
        self.assertIs(harness.child_blocks(harness.transfer), blocks)

    def test_no_pool_hit_gives_the_pool_nothing_to_load(self):
        harness = _Harness(pool_tokens=0)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=0)
        harness.lookup(request)

        harness.allocate(request, blocks, 615)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, _EMPTY, 0)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 615)
        self.assertIs(harness.child_blocks(harness.transfer), blocks)

    def test_other_requests_keep_the_multi_connector_behavior(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=0)

        with patch.object(_PARENT, "update_state_after_alloc") as fallback:
            harness.allocate(request, blocks, 10)

        fallback.assert_called_once_with(request, blocks, 10)
        harness.pool.update_state_after_alloc.assert_not_called()
        harness.transfer.update_state_after_alloc.assert_not_called()

    def test_allocation_that_disagrees_with_the_plan_is_an_error(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        harness.lookup(request)

        with self.assertRaisesRegex(RuntimeError, "10 external tokens"):
            harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 10)

        harness.pool.update_state_after_alloc.assert_not_called()


class TestLoadedGroups(unittest.TestCase):
    """vLLM asks which KV cache groups a request's blocks are filled in from outside."""

    def test_a_merged_request_loads_every_transfer_group(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        harness.connector._transfer_group_ids = (0, 1)

        harness.lookup(request)

        # vLLM asks between the lookup and the allocation, while the plan exists.
        self.assertEqual(harness.connector.get_loaded_kv_cache_group_ids(request), (0, 1))

    def test_without_a_plan_the_parent_answers(self):
        # The parent looks up the child that claimed the request. It only
        # knows requests that went through its own lookup.
        harness = _Harness(pool_tokens=256)

        with patch.object(_PARENT, "get_loaded_kv_cache_group_ids", return_value=(7,), create=True) as fallback:
            self.assertEqual(harness.connector.get_loaded_kv_cache_group_ids(_request(615)), (7,))

        fallback.assert_called_once()

    def test_the_plan_is_dropped_at_the_allocation(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        harness.connector._transfer_group_ids = (0,)
        harness.lookup(request)
        harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 615)

        with patch.object(_PARENT, "get_loaded_kv_cache_group_ids", return_value=(7,), create=True):
            self.assertEqual(harness.connector.get_loaded_kv_cache_group_ids(request), (7,))


class TestRequestFinished(unittest.TestCase):
    def test_plan_is_dropped_when_the_request_ends(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        harness.lookup(request)

        with patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)) as fallback:
            self.assertEqual(
                harness.connector.request_finished_all_groups(request, ([0, 1],)),
                (False, None),
            )

        fallback.assert_called_once_with(request, ([0, 1],))
        self.assertEqual(harness.connector._plans, {})


class TestStartLoad(unittest.TestCase):
    def _record_order(self, harness: _Harness) -> list[str]:
        """Make every child append its name when its start_load_kv is called."""
        order: list[str] = []
        names = {id(harness.pool): "pool", id(harness.other): "other", id(harness.transfer): "transfer"}
        for child in (harness.pool, harness.other, harness.transfer):
            child.start_load_kv.side_effect = lambda *args, _child=child, **kwargs: order.append(names[id(_child)])
        return order

    def test_the_push_starts_before_the_pool_loads(self):
        harness = _Harness(pool_tokens=256)
        order = self._record_order(harness)
        forward_context = MagicMock()

        harness.connector.start_load_kv(forward_context)

        self.assertEqual(order, ["transfer", "pool", "other"])
        for child in (harness.pool, harness.other, harness.transfer):
            child.start_load_kv.assert_called_once_with(forward_context)

    def test_without_a_push_child_the_configured_order_is_kept(self):
        harness = _Harness(pool_tokens=256)
        harness.connector._transfer = None
        order = self._record_order(harness)

        harness.connector.start_load_kv(None)

        self.assertEqual(order, ["pool", "other", "transfer"])

    def test_a_child_that_takes_time_is_logged(self):
        # A pool child that loads synchronously keeps the worker until its
        # read is over, so the worker says how long each child took.
        harness = _Harness(pool_tokens=256)

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)

        lines = [line for line in logs.output if "start_load_kv kept the worker for" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("the KV pool child 10 ms", lines[0])

    def test_children_that_return_at_once_are_not_logged(self):
        harness = _Harness(pool_tokens=256)

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.0005)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.start_load_kv(None)

    def test_a_slow_wait_for_save_is_logged(self):
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this wait is the time the push took.
        harness = _Harness(pool_tokens=256)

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
        harness = _Harness(pool_tokens=256)

        with (
            patch.object(_PARENT, "wait_for_save"),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.wait_for_save()

    def test_a_slow_handle_preemptions_is_logged(self):
        # Every step begins with this call, and the KV pool child waits in it
        # for its previous save, so a slow call is a step that waited for a save.
        harness = _Harness(pool_tokens=256)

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
        harness = _Harness(pool_tokens=256)

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.0005)),
            patch.object(_PARENT, "handle_preemptions", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.handle_preemptions("metadata")

    def test_push_progress_at_the_end_of_the_forward_is_logged(self):
        # The push child's worker keeps, for each request, the layers computed
        # and the layers sent. The line says whether the push overlapped the forward.
        harness = _Harness(pool_tokens=256)
        state = SimpleNamespace(
            available_layers={f"layer.{index}": (615, None) for index in range(4)},
            destinations={
                (0, 0, 0): SimpleNamespace(
                    sent_tokens={"layer.0": 615, "layer.1": 615},
                    pending_layers={"layer.2"},
                    metadata_future=None,
                    required_layers={f"layer.{index}" for index in range(4)},
                )
            },
        )
        harness.transfer.connector_worker = SimpleNamespace(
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
            r"request req-1 has 4 layers computed, 2 sent, up to 1 being sent, at least 1 not sent yet; "
            r"the decoder's block addresses are known \(1 of 1 decoder workers take this request's KV\)",
        )

    def test_push_progress_counts_only_the_workers_that_take_the_kv(self):
        # With TP 8 each of a request's destinations is one decoder worker, and
        # only the one of the same rank takes its KV. The others never send a
        # layer back; counting them read every layer as not sent.
        harness = _Harness(pool_tokens=256)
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
        harness.transfer.connector_worker = SimpleNamespace(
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


class TestStepLines(unittest.TestCase):
    """The worker's line for each request in a step: what the step did for it."""

    @staticmethod
    def _pool_reading(harness: _Harness, tokens: int) -> None:
        harness.connector._side = RequestTimeline.PREFILLER
        harness.connector._step = None
        request = SimpleNamespace(
            req_id="req-1",
            load_spec=SimpleNamespace(can_load=True, token_len=0, kvpool_cached_tokens=tokens),
        )
        harness.pool.has_connector_metadata.return_value = True
        harness.pool._get_connector_metadata.return_value = SimpleNamespace(requests=[request])

    @staticmethod
    def _pushing(harness: _Harness, start: int, count: int, computed: int, before: int) -> None:
        worker = harness.transfer.connector_worker
        state = SimpleNamespace(
            destinations={
                0: SimpleNamespace(transfer_params={"num_computed_tokens": start, "num_external_tokens": count})
            },
            available_layers={"k": (computed, None), "v": (computed, None)},
            metadata=SimpleNamespace(num_computed_tokens=before),
        )
        worker._reqs_send_state = {"req-1": state}
        worker._prefilling_request_ids = ("req-1",)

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
        harness = _Harness(pool_tokens=256)
        self._pool_reading(harness, 256)
        self._pushing(harness, start=256, count=359, computed=615, before=256)

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"work of request req-1 in one step on the prefiller: the KV pool read 256 tokens in 10 ms; "
            r"the forward took 10 ms, computing tokens 256 to 615; "
            r"waiting for the push of 359 tokens from token 256 took 10 ms$",
        )

    def test_a_step_without_a_pool_read_says_so(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._side = RequestTimeline.PREFILLER
        harness.connector._step = None
        self._pushing(harness, start=0, count=615, computed=615, before=0)

        lines = self._step(harness)

        self.assertRegex(lines[0], r"the KV pool read 0 tokens in 0 ms; the forward took")

    def test_a_decoder_step_names_the_pool_read_and_the_forward(self):
        harness = _Harness(pool_tokens=256)
        self._pool_reading(harness, 7936)
        harness.connector._side = RequestTimeline.DECODER

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"work of request req-1 in one step on the decoder: the KV pool read 7936 tokens in 10 ms; "
            r"the forward took 10 ms$",
        )

    def test_a_step_that_does_nothing_for_a_request_writes_no_line(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._side = RequestTimeline.DECODER
        harness.connector._step = None

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)
            harness.connector.wait_for_save()

        self.assertEqual([line for line in logs.output if "work of request" in line], [])

    def test_a_step_whose_wait_is_deferred_still_gets_its_line(self):
        harness = _Harness(pool_tokens=256)
        self._pool_reading(harness, 256)
        harness.connector._side = RequestTimeline.DECODER

        with (
            patch.object(time, "perf_counter", side_effect=_clock(0.01)),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)
            harness.connector.build_connector_worker_meta()

        self.assertEqual(len([line for line in logs.output if "work of request" in line]), 1)


class TestTimelines(unittest.TestCase):
    """Each request leaves one line with the time it reached each point of its path."""

    @staticmethod
    def _output(recving: set[str] = frozenset(), sending: set[str] = frozenset()) -> MagicMock:
        output = MagicMock()
        output.finished_recving = set(recving)
        output.finished_sending = set(sending)
        return output

    @staticmethod
    def _decoder_request(harness: _Harness) -> MagicMock:
        request = _request(615)
        harness.lookup(request)
        harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 615)
        return request

    def test_decoder_line_is_logged_once_at_the_first_step(self):
        harness = _Harness(pool_tokens=256)
        self._decoder_request(harness)
        step = MagicMock()
        step.num_scheduled_tokens = {"req-1": 615}

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch.object(_PARENT, "build_connector_meta", return_value="metadata", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(self._output(recving={"req-1"}))
            self.assertEqual(harness.connector.build_connector_meta(step), "metadata")
            harness.connector.build_connector_meta(step)

        lines = [line for line in logs.output if "timings of request req-1 on the decoder" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"lookup \d+ ms; allocated \d+ ms after the lookup")
        self.assertRegex(lines[0], r"kv ready \d+ ms after the allocation")
        self.assertRegex(lines[0], r"first step \d+ ms after that; in all \d+ ms")

    def test_decoder_line_waits_for_the_kv(self):
        harness = _Harness(pool_tokens=256)
        self._decoder_request(harness)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.update_connector_output(self._output())

    def _prefiller_request(self, harness: _Harness) -> MagicMock:
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so a request that ends was pushed as well.
        request = _request(615)
        request.kv_transfer_params = {"do_remote_decode": True}
        with (
            patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)),
            patch.object(_PARENT, "update_state_after_alloc"),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.lookup(request)
            harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 0)
        return request

    def _end_on_prefiller(self, harness: _Harness, request: MagicMock) -> None:
        with (
            patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.request_finished_all_groups(request, ([0, 1],))

    @staticmethod
    def _store_report(queued_at: float, started_at: float, done_at: float, succeeded: bool = True) -> MagicMock:
        output = MagicMock()
        output.finished_recving = None
        output.finished_sending = None
        output.kv_connector_worker_meta.store_timings = {"req-1": (queued_at, started_at, done_at, succeeded)}
        return output

    def test_prefiller_line_waits_for_the_pool_to_report_the_store(self):
        # The pool stores a request after it has finished, in the worker. The
        # line is written once the worker has reported when that happened.
        harness = _Harness(pool_tokens=0)
        request = self._prefiller_request(harness)

        self._end_on_prefiller(harness, request)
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
        harness = _Harness(pool_tokens=0)
        request = self._prefiller_request(harness)
        self._end_on_prefiller(harness, request)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(
                self._store_report(queued_at=100.0, started_at=100.0, done_at=160.0, succeeded=False)
            )

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertRegex(lines[0], r"the store itself took 60000 ms, 0 ms of it waiting behind other stores, failed\)$")

    def test_the_workers_reports_are_passed_on_the_way_vllm_expects(self):
        # vLLM's core takes the children's reports only wrapped in its own
        # MultiKVConnectorWorkerMetadata, in the children's order, and None
        # while every child reports nothing. It stopped the prefiller's
        # engine on the single merged report this used to return.
        harness = _Harness(pool_tokens=0)
        pool_report, transfer_report = MagicMock(name="pool report"), MagicMock(name="transfer report")
        harness.pool.build_connector_worker_meta = MagicMock(return_value=pool_report)
        harness.transfer.build_connector_worker_meta = MagicMock(return_value=transfer_report)
        harness.other.build_connector_worker_meta = MagicMock(return_value=None)

        wrapped = harness.connector.build_connector_worker_meta()
        self.assertIsInstance(wrapped, _WRAPPER)
        self.assertEqual(tuple(wrapped.metadata), (pool_report, None, transfer_report))

        harness.pool.build_connector_worker_meta = MagicMock(return_value=None)
        harness.transfer.build_connector_worker_meta = MagicMock(return_value=None)
        self.assertIsNone(harness.connector.build_connector_worker_meta())

    def test_the_store_times_are_read_from_inside_vllms_wrapper(self):
        # On the worker's side the pool's report travels inside the wrapper,
        # and the scheduler reads it there once the core has handed each
        # child its own report; the wrapper is left on the output.
        harness = _Harness(pool_tokens=0)
        request = self._prefiller_request(harness)
        self._end_on_prefiller(harness, request)

        output = MagicMock()
        output.finished_recving = None
        output.finished_sending = None
        pool_report = MagicMock(name="pool report")
        pool_report.store_timings = {"req-1": (100.0, 100.5, 103.25, True)}
        wrapper = _WRAPPER(metadata=(pool_report, None, MagicMock(name="transfer report")))
        output.kv_connector_worker_meta = wrapper

        with self.assertLogs("vllm", level="INFO") as logs:
            harness.connector.update_connector_output(output)

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(lines[0], r"stored into the pool 3250 ms after the store was queued")
        self.assertIs(output.kv_connector_worker_meta, wrapper)
        self.assertEqual(harness.connector._timelines, {})

    def test_prefiller_line_without_a_store_report_is_written_after_the_wait(self):
        # Nothing to store, or a stuck store thread: the line is still
        # written, and says that the pool did not report the store.
        harness = _Harness(pool_tokens=0)
        request = self._prefiller_request(harness)
        self._end_on_prefiller(harness, request)

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.update_connector_output(self._output())
        self.assertEqual(list(harness.connector._timelines), ["req-1"])

        later = time.time() + STORE_REPORT_WAIT + 1
        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch("vllm_ascend.distributed.kv_transfer.ascend_mppd_multi_connector.time.time", return_value=later),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(self._output())

        lines = [line for line in logs.output if "timings of request req-1 on the prefiller" in line]
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].endswith("stored into the pool not reported"))
        self.assertEqual(harness.connector._timelines, {})

    def test_a_decoder_line_says_nothing_about_a_store(self):
        harness = _Harness(pool_tokens=256)
        self._decoder_request(harness)
        step = MagicMock()
        step.num_scheduled_tokens = {"req-1": 615}

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch.object(_PARENT, "build_connector_meta", return_value="metadata", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(self._output(recving={"req-1"}))
            harness.connector.build_connector_meta(step)

        self.assertNotIn("stored into the pool", logs.output[0])

    def test_decoder_timeline_is_dropped_when_the_request_ends(self):
        harness = _Harness(pool_tokens=256)
        request = self._decoder_request(harness)
        self.assertEqual(list(harness.connector._timelines), ["req-1"])

        with patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)):
            harness.connector.request_finished_all_groups(request, ([0, 1],))

        self.assertEqual(harness.connector._timelines, {})


class TestClassFlags(unittest.TestCase):
    def test_the_engine_hands_it_the_full_block_set(self):
        # The push child records the request's whole block list, so the
        # engine must not hand update_state_after_alloc a partial set.
        self.assertTrue(AscendMPPDMultiConnector.requires_full_blocks_on_update_after_alloc)


class TestCanMerge(unittest.TestCase):
    def _config(
        self,
        *,
        kv_role: str = "kv_consumer",
        pool_extra_config: dict | None = None,
        num_groups: int = 1,
        transfer_name: str = "MooncakePushConnector",
        transfer_use_layerwise: bool = True,
        with_pool: bool = True,
    ):
        vllm_config = MagicMock()
        vllm_config.kv_transfer_config.kv_role = kv_role
        connectors: list[dict] = []
        if with_pool:
            connectors.append(
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_connector_extra_config": {"enable_lookup": True, **(pool_extra_config or {})},
                }
            )
        connectors.append(
            {
                "kv_connector": transfer_name,
                "kv_connector_extra_config": {"use_layerwise": transfer_use_layerwise},
            }
        )
        vllm_config.kv_transfer_config.kv_connector_extra_config = {"connectors": connectors}
        kv_cache_config = mock_deps._FakeKVCacheConfig(
            kv_cache_groups=[mock_deps._FakeKVCacheGroupSpec() for _ in range(num_groups)]
        )
        return vllm_config, kv_cache_config

    def _assemble(self, vllm_config: MagicMock) -> AscendMPPDMultiConnector:
        connector = AscendMPPDMultiConnector.__new__(AscendMPPDMultiConnector)
        connector._connectors = [MagicMock(), MagicMock()]
        children = _children_by_name(vllm_config, connector._connectors)
        connector._pool = _first_child(children, POOL_CONNECTOR_NAMES)
        connector._transfer = _push_child(children, vllm_config)
        return connector

    def test_pool_and_push_children_can_merge(self):
        vllm_config, kv_cache_config = self._config()
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))

    def test_v2_with_layerwise_selects_the_push(self):
        vllm_config, kv_cache_config = self._config(transfer_name="MooncakeConnectorV2")
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))

    def test_v2_without_layerwise_cannot_merge(self):
        # V2 keeps the pull-based behavior without use_layerwise, and the
        # parent's first-hit-wins rule would recompute the pool part.
        vllm_config, kv_cache_config = self._config(transfer_name="MooncakeConnectorV2", transfer_use_layerwise=False)
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_an_explicit_pull_child_cannot_merge(self):
        vllm_config, kv_cache_config = self._config(transfer_name="MooncakePullConnector")
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_missing_pool_cannot_merge(self):
        vllm_config, kv_cache_config = self._config(with_pool=False)
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_more_than_one_kv_cache_group_cannot_merge(self):
        vllm_config, kv_cache_config = self._config(num_groups=2)
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_compressed_attention_cannot_merge(self):
        vllm_config, kv_cache_config = self._config()
        spec = mock_deps._FakeFullAttentionSpec()
        spec.compress_ratio = 4
        kv_cache_config.kv_cache_groups[0].kv_cache_spec = spec
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_pool_child_that_loads_async_or_layerwise_cannot_merge(self):
        for extra in ({"load_async": True}, {"use_layerwise": True}):
            with self.subTest(extra=extra):
                vllm_config, kv_cache_config = self._config(pool_extra_config=extra)
                connector = self._assemble(vllm_config)

                self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_prefiller_can_merge_without_the_pool_lookup(self):
        vllm_config, kv_cache_config = self._config(kv_role="kv_producer", pool_extra_config={"enable_lookup": False})
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_decoder_without_the_pool_lookup_is_told_so(self):
        # Lookup is off by default for a consumer, so the pool would never hit.
        vllm_config, kv_cache_config = self._config(pool_extra_config={"enable_lookup": False})
        connector = self._assemble(vllm_config)

        with self.assertLogs("vllm", level="WARNING") as logs:
            can_merge = connector._can_merge(vllm_config, kv_cache_config)

        self.assertTrue(can_merge)
        self.assertTrue(any("enable_lookup" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
