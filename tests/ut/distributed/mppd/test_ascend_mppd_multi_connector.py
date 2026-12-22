# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AscendMPPDMultiConnector, which combines the KV pool and the layerwise push."""

# Standard
import unittest
from typing import Any
from unittest.mock import MagicMock, patch

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E502
from tests.ut.distributed.mppd._env import mock_deps
from vllm_ascend.distributed.kv_transfer.ascend_mppd_multi_connector import (
    AscendMPPDMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import KVSourcePlan, TailBlocksView

BLOCK_SIZE = 128
# The class this connector inherits from, which provides the MultiConnector
# behavior it falls back to.
_PARENT = AscendMPPDMultiConnector.__mro__[1]
_EMPTY = "empty"
_METASERVER = "http://10.0.0.1:9000/v1/metaserver"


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


def _pull_request(prompt_tokens: int) -> MagicMock:
    """A request as the sequential proxy sends it: no metaserver, but the prefiller's blocks."""
    request = _request(prompt_tokens)
    del request.kv_transfer_params["metaserver"]
    request.kv_transfer_params["remote_block_ids"] = [[100, 101, 102, 103, 104]]
    return request


class _TwoGroupBlocks(_Blocks):
    """A request's blocks in a hybrid model: a full-attention group and a group that keeps a state."""

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        return super().get_unhashed_block_ids_all_groups() + [[500]]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return super().get_block_ids() + ([500],)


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
        self.connector._transfer_pulls = False
        self.connector._plans = {}
        self.connector._block_size = BLOCK_SIZE
        self.connector._transfer_group_ids = (0,)
        self.connector._attention_group_ids = (0,)
        self.connector._stateful = False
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

    def test_a_pool_hit_off_the_block_boundary_is_merged_too(self):
        # The push starts at the block boundary inside the pool part: with
        # 128 prefix-cached tokens and 200 from the pool, the pool part ends
        # at token 328 and the push starts at 256, covering that block again.
        harness = _Harness(pool_tokens=200)
        request = _request(615)

        self.assertEqual(harness.lookup(request, 128), (487, True))

        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 256)
        self.assertEqual(
            harness.connector._plans,
            {"req-1": KVSourcePlan(128, 200, 359, 615)},
        )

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


class TestPullTransfer(unittest.TestCase):
    """The transfer child is MooncakeConnectorV1, with which the decoder reads the prefiller's blocks."""

    def setUp(self):
        self.harness = _Harness(pool_tokens=256)
        self.harness.connector._transfer_pulls = True

    def test_a_request_with_the_prefillers_blocks_is_merged(self):
        self.assertEqual(self.harness.lookup(_pull_request(615)), (615, True))

    def test_a_request_without_the_prefillers_blocks_is_not_merged(self):
        # Without the prefiller's blocks there is nothing to pull. A request
        # of the layerwise proxy carries none either, so it is not merged
        # when the transfer child pulls.
        request = _request(615)
        del request.kv_transfer_params["metaserver"]

        with patch.object(_PARENT, "get_num_new_matched_tokens", return_value=(0, False)) as fallback:
            self.assertEqual(self.harness.lookup(request), (0, False))

        fallback.assert_called_once()
        self.harness.pool.get_num_new_matched_tokens.assert_not_called()

    def test_the_pull_child_is_told_where_the_pool_part_ends(self):
        # The pull connector pairs the decoder's free blocks with the
        # prefiller's blocks that follow the tokens it is told the decoder
        # already holds.
        request = _pull_request(615)

        self.harness.lookup(request)

        self.harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 256)

    def test_the_pull_child_is_given_the_blocks_behind_the_pool_part(self):
        request = _pull_request(615)
        blocks = _Blocks(615, prefix_cached_tokens=0)
        self.harness.lookup(request)

        self.harness.allocate(request, blocks, 615)

        view = self.harness.child_blocks(self.harness.transfer)
        self.assertIsInstance(view, TailBlocksView)
        # The pool fills the first two blocks, the pull the other three.
        self.assertEqual(view.get_unhashed_block_ids_all_groups(), [[2, 3, 4]])
        self.assertEqual(view.get_block_ids(), blocks.get_block_ids())
        self.harness.transfer.update_state_after_alloc.assert_called_once_with(request, view, 359)

    def test_the_blocks_of_a_group_that_keeps_a_state_stay_in_the_view(self):
        request = _pull_request(615)
        blocks = _TwoGroupBlocks(615, prefix_cached_tokens=0)

        self.harness.lookup(request)
        self.harness.allocate(request, blocks, 615)

        # The state group's one block is where the pulled state lands.
        view = self.harness.child_blocks(self.harness.transfer)
        self.assertEqual(view.get_unhashed_block_ids_all_groups(), [[2, 3, 4], [500]])

    def test_the_pool_loads_before_the_pull_is_registered(self):
        order: list[str] = []
        names = {id(self.harness.pool): "pool", id(self.harness.other): "other", id(self.harness.transfer): "transfer"}
        for child in (self.harness.pool, self.harness.other, self.harness.transfer):
            child.start_load_kv.side_effect = lambda *args, _child=child, **kwargs: order.append(names[id(_child)])

        self.harness.connector.start_load_kv(None)

        self.assertEqual(order, ["pool", "other", "transfer"])

    def test_the_log_line_names_the_pull(self):
        with self.assertLogs("vllm", level="INFO") as logs:
            self.harness.lookup(_pull_request(615))

        self.assertTrue(any("359 from the pull, which starts at token 256" in line for line in logs.output))


class TestModelsWithState(unittest.TestCase):
    """Layers that keep a state: the decoder computes the last prompt token, so the transfer ends one token earlier."""

    def test_the_push_is_asked_for_the_tokens_before_the_last_one(self):
        harness = _Harness(pool_tokens=1279)
        harness.connector._stateful = True
        request = _request(1280)
        blocks = _Blocks(1280, prefix_cached_tokens=0)

        with self.assertLogs("vllm", level="INFO") as logs:
            self.assertEqual(harness.lookup(request), (1279, True))
        harness.allocate(request, blocks, 1279)

        # The push child is told where the pushed part starts, on a block
        # boundary, and is asked for the tokens up to one before the last.
        # They add up to what the prefiller computes.
        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 1152)
        harness.transfer.update_state_after_alloc.assert_called_once_with(request, blocks, 127)
        self.assertTrue(any("computes the last prompt token itself" in line for line in logs.output))

    def test_the_pull_is_asked_for_the_tokens_before_the_last_one(self):
        harness = _Harness(pool_tokens=1279)
        harness.connector._transfer_pulls = True
        harness.connector._stateful = True
        request = _pull_request(1280)
        blocks = _Blocks(1280, prefix_cached_tokens=0)

        self.assertEqual(harness.lookup(request), (1279, True))
        harness.allocate(request, blocks, 1279)

        harness.transfer.get_num_new_matched_tokens.assert_called_once_with(request, 1279)
        view = harness.child_blocks(harness.transfer)
        self.assertEqual(view.get_unhashed_block_ids_all_groups(), [[9]])
        self.assertEqual(harness.transfer.update_state_after_alloc.call_args.args[2], 127)

    def test_without_a_pool_hit_the_whole_prompt_but_its_last_token_is_pushed(self):
        harness = _Harness(pool_tokens=0)
        harness.connector._stateful = True

        self.assertEqual(harness.lookup(_request(129)), (128, True))

        harness.transfer.get_num_new_matched_tokens.assert_called_once()
        self.assertEqual(harness.transfer.get_num_new_matched_tokens.call_args.args[1], 0)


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
        group_specs: list | None = None,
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
        group_specs = (
            group_specs if group_specs is not None else [mock_deps._FakeFullAttentionSpec() for _ in range(num_groups)]
        )
        kv_cache_config = mock_deps._FakeKVCacheConfig(
            kv_cache_groups=[mock_deps._FakeKVCacheGroupSpec(kv_cache_spec=spec) for spec in group_specs]
        )
        return vllm_config, kv_cache_config

    def _assemble(self, vllm_config: MagicMock) -> AscendMPPDMultiConnector:
        connector = AscendMPPDMultiConnector.__new__(AscendMPPDMultiConnector)
        connector._connectors = [MagicMock() for _ in range(2)]
        connector._find_children(vllm_config)
        connector._attention_group_ids = ()
        connector._stateful = False
        return connector

    def test_mooncake_connector_v1_is_the_transfer_child(self):
        vllm_config, kv_cache_config = self._config(transfer_name="MooncakeConnectorV1")
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._transfer_pulls)
        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_hybrid_model_with_one_full_attention_group_can_merge(self):
        # A linear-attention group comes first, as in a model whose first
        # layers are linear attention.
        group_specs = [mock_deps._FakeMambaSpec(), mock_deps._FakeFullAttentionSpec()]
        vllm_config, kv_cache_config = self._config(group_specs=group_specs)
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))
        self.assertEqual(connector._attention_group_ids, (1,))
        self.assertTrue(connector._stateful)

    def test_a_state_group_covering_several_layers_of_one_kind(self):
        layers = {f"layer{i}": mock_deps._FakeMambaSpec() for i in range(3)}
        group_specs = [
            mock_deps._FakeUniformTypeKVCacheSpecs(kv_cache_specs=layers),
            mock_deps._FakeFullAttentionSpec(),
        ]
        vllm_config, kv_cache_config = self._config(group_specs=group_specs)
        connector = self._assemble(vllm_config)

        self.assertTrue(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_hybrid_model_with_two_full_attention_groups_cannot_merge(self):
        group_specs = [
            mock_deps._FakeMambaSpec(),
            mock_deps._FakeFullAttentionSpec(),
            mock_deps._FakeFullAttentionSpec(),
        ]
        vllm_config, kv_cache_config = self._config(group_specs=group_specs)
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

    def test_a_hybrid_model_with_a_sliding_window_group_cannot_merge(self):
        group_specs = [
            mock_deps._FakeMambaSpec(),
            mock_deps._FakeFullAttentionSpec(),
            mock_deps._FakeSlidingWindowSpec(),
        ]
        vllm_config, kv_cache_config = self._config(group_specs=group_specs)
        connector = self._assemble(vllm_config)

        self.assertFalse(connector._can_merge(vllm_config, kv_cache_config))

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
