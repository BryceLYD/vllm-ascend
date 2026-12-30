# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendMPPDMultiConnector, which combines the KV pool and the PD transfer."""

# Standard
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E402
from tests.ut.distributed.mppd._env import mock_deps
from vllm_ascend.distributed.kv_transfer.ascend_mppd_multi_connector import (
    STORE_REPORT_WAIT,
    AscendMPPDMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import KVSourcePlan, RequestTimeline

BLOCK_SIZE = 128
# The class this connector inherits from, which provides the MultiConnector
# behavior it falls back to.
_PARENT = AscendMPPDMultiConnector.__mro__[1]
# vLLM's wrapper of the children's worker reports, as the mocked core has it.
_WRAPPER = sys.modules["vllm.distributed.kv_transfer.kv_connector.v1.multi_connector"].MultiKVConnectorWorkerMetadata
_EMPTY = "empty"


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
    request.kv_transfer_params = {"do_remote_prefill": True, **transfer_params}
    return request


class _Harness:
    """A connector with a KV pool child, a transfer child and one unrelated child."""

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
        self.connector._merges = True
        self.connector._side = RequestTimeline.DECODER
        self.connector._step = None

    def lookup(self, request: MagicMock, num_computed_tokens: int = 0) -> tuple[int, bool]:
        return self.connector.get_num_new_matched_tokens(request, num_computed_tokens)

    def allocate(self, request: MagicMock, blocks: _Blocks, num_external_tokens: int) -> None:
        self.connector.update_state_after_alloc(request, blocks, num_external_tokens)

    def child_blocks(self, child: MagicMock) -> Any:
        """The blocks a child was last given."""
        return child.update_state_after_alloc.call_args.args[1]


class TestLookup(unittest.TestCase):
    def test_pool_prefix_is_taken_and_the_rest_is_pulled(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)

        self.assertEqual(harness.lookup(request), (615, True))

        harness.pool.get_num_new_matched_tokens.assert_called_once_with(request, 0)
        # The transfer child is told that the decoder already holds the pool part.
        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 256)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(0, 256, 359, 615)},
        )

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

    def test_whole_prompt_in_pool_pulls_the_block_of_the_last_token(self):
        harness = _Harness(pool_tokens=511)
        request = _request(512)

        self.assertEqual(harness.lookup(request), (512, True))

        # The transfer child is told that the decoder holds all but the last
        # token, so its pull starts at the block that holds that token.
        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 511)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(0, 511, 128, 512)},
        )

    def test_whole_prompt_in_pool_with_a_prefix_cache_hit_reports_each_token_once(self):
        harness = _Harness(pool_tokens=383)
        request = _request(512)

        # The prefix cache holds 128 tokens, so vLLM can be told at most
        # 512 - 128 = 384 external tokens. The pool part and the pulled
        # block overlap in 127 tokens, but each token is reported once.
        self.assertEqual(harness.lookup(request, num_computed_tokens=128), (384, True))

        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 511)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(128, 383, 128, 512)},
        )

    def test_no_pool_hit_pulls_the_whole_prompt(self):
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
    def test_pool_reads_its_part_and_transfer_gets_the_blocks_behind_it(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=0)
        harness.lookup(request)

        harness.allocate(request, blocks, 615)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 256)
        harness.transfer.update_state_after_alloc.assert_called_once()
        assert harness.transfer.update_state_after_alloc.call_args.args[0] is request
        self.assertEqual(
            harness.transfer.update_state_after_alloc.call_args.args[2],
            359,
        )
        # Blocks 0 and 1 hold the pool part, so the pull starts at block 2.
        transfer_blocks = harness.child_blocks(harness.transfer)
        self.assertEqual(transfer_blocks.get_unhashed_block_ids_all_groups(), [[2, 3, 4]])
        self.assertEqual(transfer_blocks.get_block_ids(), blocks.get_block_ids())
        self.assertEqual(harness.connector._plans, {})

    def test_prefix_cached_blocks_are_not_handed_to_either_child(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)
        blocks = _Blocks(615, prefix_cached_tokens=128)
        harness.lookup(request, num_computed_tokens=128)

        harness.allocate(request, blocks, 487)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 256)
        transfer_blocks = harness.child_blocks(harness.transfer)
        # Block 0 is in the prefix cache, blocks 1 and 2 hold the pool part.
        self.assertEqual(transfer_blocks.get_unhashed_block_ids_all_groups(), [[3, 4]])

    def test_whole_prompt_in_pool_gives_the_transfer_the_block_of_the_last_token(self):
        harness = _Harness(pool_tokens=511)
        request = _request(512)
        blocks = _Blocks(512, prefix_cached_tokens=0)
        harness.lookup(request)

        harness.allocate(request, blocks, 512)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 511)
        harness.transfer.update_state_after_alloc.assert_called_once()
        assert harness.transfer.update_state_after_alloc.call_args.args[0] is request
        self.assertEqual(harness.transfer.update_state_after_alloc.call_args.args[2], 128)
        # Blocks 0 to 2 hold the pool part. Block 3 is written by the pool and
        # by the pull, and is where the pull starts.
        transfer_blocks = harness.child_blocks(harness.transfer)
        self.assertEqual(transfer_blocks.get_unhashed_block_ids_all_groups(), [[3]])
        self.assertEqual(transfer_blocks.get_block_ids(), blocks.get_block_ids())

    def test_whole_prompt_in_pool_with_a_prefix_cache_hit_allocates_each_token_once(self):
        harness = _Harness(pool_tokens=383)
        request = _request(512)
        blocks = _Blocks(512, prefix_cached_tokens=128)
        harness.lookup(request, num_computed_tokens=128)

        # vLLM allocated 384 external tokens: the 512-token prompt minus the
        # 128 prefix-cached tokens, although pool and pull together move 511.
        harness.allocate(request, blocks, 384)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, blocks, 383)
        harness.transfer.update_state_after_alloc.assert_called_once()
        self.assertEqual(harness.transfer.update_state_after_alloc.call_args.args[2], 128)
        # Block 0 is in the prefix cache, blocks 1 and 2 hold the pool part.
        # Block 3 holds the last token: the pull takes the whole block.
        transfer_blocks = harness.child_blocks(harness.transfer)
        self.assertEqual(transfer_blocks.get_unhashed_block_ids_all_groups(), [[3]])

    def test_no_pool_hit_gives_the_pool_nothing_to_load(self):
        harness = _Harness(pool_tokens=0)
        request = _request(615)
        harness.lookup(request)

        harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 615)

        harness.pool.update_state_after_alloc.assert_called_once_with(request, _EMPTY, 0)
        transfer_blocks = harness.child_blocks(harness.transfer)
        self.assertEqual(transfer_blocks.get_unhashed_block_ids_all_groups(), [[0, 1, 2, 3, 4]])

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

    def test_the_pull_starts_before_the_pool_loads(self):
        harness = _Harness(pool_tokens=256)
        order = self._record_order(harness)
        forward_context = MagicMock()

        harness.connector.start_load_kv(forward_context)

        self.assertEqual(order, ["transfer", "pool", "other"])
        for child in (harness.pool, harness.other, harness.transfer):
            child.start_load_kv.assert_called_once_with(forward_context)

    def test_without_a_transfer_child_the_configured_order_is_kept(self):
        harness = _Harness(pool_tokens=256)
        harness.connector._transfer = None
        order = self._record_order(harness)

        harness.connector.start_load_kv(None)

        self.assertEqual(order, ["pool", "other", "transfer"])


class TestCanMerge(unittest.TestCase):
    def _config(self, *, kv_role: str = "kv_consumer", pool_extra_config: dict | None = None, num_groups: int = 1):
        vllm_config = MagicMock()
        vllm_config.kv_transfer_config.kv_role = kv_role
        vllm_config.kv_transfer_config.kv_connector_extra_config = {
            "connectors": [
                {
                    "kv_connector": "AscendStoreConnector",
                    "kv_connector_extra_config": {"enable_lookup": True, **(pool_extra_config or {})},
                },
                {"kv_connector": "MooncakeConnectorV1"},
            ]
        }
        kv_cache_config = mock_deps._FakeKVCacheConfig(
            kv_cache_groups=[mock_deps._FakeKVCacheGroupSpec() for _ in range(num_groups)]
        )
        return vllm_config, kv_cache_config

    def test_pool_and_transfer_children_can_merge(self):
        harness = _Harness(pool_tokens=0)
        vllm_config, kv_cache_config = self._config()

        self.assertTrue(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_a_missing_child_cannot_merge(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._transfer = None
        vllm_config, kv_cache_config = self._config()

        self.assertFalse(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_more_than_one_kv_cache_group_cannot_merge(self):
        harness = _Harness(pool_tokens=0)
        vllm_config, kv_cache_config = self._config(num_groups=2)

        self.assertFalse(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_compressed_attention_cannot_merge(self):
        harness = _Harness(pool_tokens=0)
        vllm_config, kv_cache_config = self._config()
        kv_cache_config.kv_cache_groups[0].kv_cache_spec = mock_deps._FakeFullAttentionSpec(compress_ratio=4)

        self.assertFalse(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_a_pool_child_that_loads_async_or_layerwise_cannot_merge(self):
        for extra in ({"load_async": True}, {"use_layerwise": True}):
            with self.subTest(extra=extra):
                harness = _Harness(pool_tokens=0)
                vllm_config, kv_cache_config = self._config(pool_extra_config=extra)

                self.assertFalse(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_a_prefiller_can_merge_without_the_pool_lookup(self):
        harness = _Harness(pool_tokens=0)
        vllm_config, kv_cache_config = self._config(kv_role="kv_producer")
        vllm_config.kv_transfer_config.kv_connector_extra_config["connectors"][0]["kv_connector_extra_config"] = {}

        self.assertTrue(harness.connector._can_merge(vllm_config, kv_cache_config))

    def test_a_decoder_without_the_pool_lookup_is_told_so(self):
        harness = _Harness(pool_tokens=0)
        vllm_config, kv_cache_config = self._config(pool_extra_config={"enable_lookup": False})

        with self.assertLogs("vllm", level="WARNING") as logs:
            can_merge = harness.connector._can_merge(vllm_config, kv_cache_config)

        self.assertTrue(can_merge)
        self.assertTrue(any("enable_lookup" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()


class TestSplitLog(unittest.TestCase):
    def test_the_split_is_logged_once(self):
        harness = _Harness(pool_tokens=256)
        request = _request(615)

        with self.assertLogs("vllm", level="INFO") as logs:
            harness.lookup(request)

        lines = [line for line in logs.output if "takes 256 tokens from the KV pool and 359 from the pull" in line]
        self.assertEqual(len(lines), 1)
        self.assertIn("which starts at token 256", lines[0])

    def test_a_request_that_is_not_merged_logs_no_split(self):
        # 整条 prompt 都在池里时没有可拆的分段，请求落到父类。
        harness = _Harness(pool_tokens=615)
        request = _request(615)

        with (
            patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(615, True)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.lookup(request)


class TestTimelines(unittest.TestCase):
    """Each request leaves one line with the time it reached each point of its path."""

    @staticmethod
    def _output(recving: frozenset[str] = frozenset()) -> MagicMock:
        output = MagicMock()
        output.finished_recving = recving or None
        output.finished_sending = None
        output.kv_connector_worker_meta = None
        return output

    def _decoder_request(self, harness: _Harness) -> MagicMock:
        request = _request(
            615, remote_block_ids=((0, 1, 2, 3),), remote_engine_id="pe", remote_host="10.0.0.2", remote_port=20001
        )
        with patch.object(_PARENT, "update_state_after_alloc"):
            harness.lookup(request)
            harness.allocate(request, _Blocks(615, prefix_cached_tokens=0), 615)
        return request

    def test_the_decoder_line_is_logged_at_the_first_step(self):
        harness = _Harness(pool_tokens=256)
        request = self._decoder_request(harness)
        step = MagicMock()
        step.num_scheduled_tokens = {"req-1": 615}

        with (
            patch.object(_PARENT, "update_connector_output", create=True),
            patch.object(_PARENT, "build_connector_meta", return_value="metadata", create=True),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.update_connector_output(self._output(recving=frozenset({"req-1"})))
            harness.connector.build_connector_meta(step)

        lines = [line for line in logs.output if "timings of request req-1 on the decoder" in line]
        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"seen at [\d.]+; lookup \d+ ms; allocated \d+ ms after the lookup; "
            r"kv ready \d+ ms after the allocation; "
            r"first step \d+ ms after that; in all \d+ ms",
        )
        # The line is the decoder's last word; the record goes when the request ends.
        with patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)):
            harness.connector.request_finished_all_groups(request, ([0, 1],))
        self.assertEqual(harness.connector._timelines, {})

    def _prefiller_request(self, harness: _Harness) -> MagicMock:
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

    @staticmethod
    def _store_report(queued_at: float, started_at: float, done_at: float, succeeded: bool = True) -> MagicMock:
        output = MagicMock()
        output.finished_recving = None
        output.finished_sending = None
        output.kv_connector_worker_meta.store_timings = {"req-1": (queued_at, started_at, done_at, succeeded)}
        return output

    def test_the_prefiller_line_waits_for_the_pool_to_report_the_store(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._timelines = {}
        request = self._prefiller_request(harness)

        with (
            patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.request_finished_all_groups(request, ([0, 1],))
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
        self.assertRegex(
            lines[0],
            r"prefill finished \d+ ms after the allocation; in all \d+ ms; "
            r"stored into the pool 3250 ms after the store was queued "
            r"\(the store itself took 2750 ms, 500 ms of it waiting behind other stores\)$",
        )
        self.assertEqual(harness.connector._timelines, {})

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
        harness.connector._timelines = {}
        request = self._prefiller_request(harness)
        with (
            patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)),
            self.assertNoLogs("vllm", level="INFO"),
        ):
            harness.connector.request_finished_all_groups(request, ([0, 1],))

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

    def test_the_prefiller_line_without_a_store_report_is_written_after_the_wait(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._timelines = {}
        request = self._prefiller_request(harness)
        with patch.object(_PARENT, "request_finished_all_groups", return_value=(False, None)):
            harness.connector.request_finished_all_groups(request, ([0, 1],))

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


class TestStepLines(unittest.TestCase):
    """The worker's line for each request in a step: what the step did for it."""

    @staticmethod
    def _pool_reading(
        harness: _Harness, tokens: int, computed_from: int, computed_to: int, can_load: bool = True
    ) -> None:
        harness.connector._side = RequestTimeline.PREFILLER
        harness.connector._step = None
        request = SimpleNamespace(
            req_id="req-1",
            load_spec=SimpleNamespace(can_load=can_load, token_len=0, kvpool_cached_tokens=tokens),
            computed_prefix_tokens=computed_from,
            target_token_len=computed_to,
        )
        harness.pool.has_connector_metadata.return_value = True
        harness.pool._get_connector_metadata.return_value = SimpleNamespace(requests=[request])

    def _step(self, harness: _Harness) -> list[str]:
        with (
            patch.object(time, "perf_counter", side_effect=lambda: 1.0),
            patch.object(_PARENT, "wait_for_save"),
            self.assertLogs("vllm", level="INFO") as logs,
        ):
            harness.connector.start_load_kv(None)
            harness.connector.wait_for_save()
        return [line for line in logs.output if "work of request" in line]

    def test_a_prefiller_step_names_the_pool_read_the_forward_and_the_tokens_computed(self):
        harness = _Harness(pool_tokens=256)
        self._pool_reading(harness, 256, computed_from=256, computed_to=615)

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"work of request req-1 in one step on the prefiller: the KV pool read 256 tokens in 0 ms; "
            r"the forward took 0 ms, computing tokens 256 to 615$",
        )

    def test_a_decoder_step_names_the_pool_read_and_the_forward_only(self):
        harness = _Harness(pool_tokens=256)
        self._pool_reading(harness, 7936, computed_from=8511, computed_to=8512)
        harness.connector._side = RequestTimeline.DECODER

        lines = self._step(harness)

        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            r"work of request req-1 in one step on the decoder: the KV pool read 7936 tokens in 0 ms; "
            r"the forward took 0 ms$",
        )

    def test_a_step_without_a_pool_read_says_so(self):
        harness = _Harness(pool_tokens=0)
        self._pool_reading(harness, 0, computed_from=0, computed_to=615, can_load=False)

        lines = self._step(harness)

        self.assertRegex(lines[0], r"the KV pool read 0 tokens in 0 ms; the forward took 0 ms")
