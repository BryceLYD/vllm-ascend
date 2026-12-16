# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendMPPDMultiConnector, which combines the KV pool and the PD transfer."""

# Standard
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E402
from tests.ut.distributed.mppd._env import mock_deps
from vllm_ascend.distributed.kv_transfer.ascend_mppd_multi_connector import (
    AscendMPPDMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import KVSourcePlan

BLOCK_SIZE = 128
# The class this connector inherits from, which provides the MultiConnector
# behavior it falls back to.
_PARENT = AscendMPPDMultiConnector.__mro__[1]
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
        self.connector._block_size = BLOCK_SIZE
        self.connector._merges = True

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
                    "kv_connector_extra_config": {"consumer_is_to_load": True, **(pool_extra_config or {})},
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
        vllm_config, kv_cache_config = self._config(pool_extra_config={"consumer_is_to_load": False})

        with self.assertLogs("vllm", level="WARNING") as logs:
            can_merge = harness.connector._can_merge(vllm_config, kv_cache_config)

        self.assertTrue(can_merge)
        self.assertTrue(any("consumer_is_to_load" in line for line in logs.output))


if __name__ == "__main__":
    unittest.main()
