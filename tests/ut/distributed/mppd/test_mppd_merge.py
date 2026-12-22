# SPDX-License-Identifier: Apache-2.0
"""Unit tests for splitting a decode request between the KV pool and the PD transfer."""

# Standard
import unittest
from types import SimpleNamespace

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.mppd_merge import (
    TailBlocksView,
    plan_kv_sources,
)

BLOCK_SIZE = 128


class _Blocks:
    """A request's blocks, as the transfer connector and the pool connector see them."""

    def __init__(self, prefix_cached: int, free: int) -> None:
        self._all = list(range(prefix_cached + free))
        self._free = list(range(prefix_cached, prefix_cached + free))

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        return [list(self._free)]

    def get_block_ids(self) -> tuple[list[int], ...]:
        return (list(self._all),)


class TestPlanKVSources(unittest.TestCase):
    def test_pool_prefix_and_rest_from_prefiller(self):
        plan = plan_kv_sources(0, 256, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_end, 256)
        self.assertEqual(plan.transfer_start, 256)
        self.assertEqual(plan.transfer_tokens, 359)
        self.assertEqual(plan.external_tokens, 615)
        self.assertTrue(plan.loads_async)

    def test_prefix_cache_counts_as_held(self):
        plan = plan_kv_sources(128, 256, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_end, 384)
        self.assertEqual(plan.transfer_tokens, 231)
        self.assertEqual(plan.external_tokens, 487)

    def test_all_full_blocks_in_pool_leave_the_partial_block_to_pull(self):
        plan = plan_kv_sources(0, 512, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_tokens, 103)
        self.assertTrue(plan.loads_async)

    def test_whole_prompt_in_pool_pulls_the_block_of_the_last_token(self):
        # The pool never reports the last prompt token, so a prompt that is
        # fully in the pool yields one token less than its length. The pull
        # takes the whole block that holds that token.
        plan = plan_kv_sources(0, 511, 512, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_start, 384)
        self.assertEqual(plan.transfer_tokens, 128)
        # vLLM is told the length of the prompt, not the sum of the two parts.
        self.assertEqual(plan.external_tokens, 512)
        self.assertTrue(plan.loads_async)

    def test_pool_covering_all_but_the_last_token_pulls_that_token(self):
        plan = plan_kv_sources(0, 384, 385, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_start, 384)
        self.assertEqual(plan.transfer_tokens, 1)
        self.assertEqual(plan.external_tokens, 385)
        self.assertTrue(plan.loads_async)

    def test_whole_prompt_in_pool_with_a_prefix_cache_hit(self):
        # The prefix cache already covers 128 tokens, so vLLM can be told at
        # most 512 - 128 = 384 external tokens. The pool part and the pulled
        # block overlap in 127 tokens, but each token is reported once.
        plan = plan_kv_sources(128, 383, 512, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_end, 511)
        self.assertEqual(plan.transfer_start, 384)
        self.assertEqual(plan.transfer_tokens, 128)
        self.assertEqual(plan.external_tokens, 384)
        self.assertLessEqual(plan.prefix_cache_tokens + plan.external_tokens, plan.prompt_tokens)

    def test_a_plan_always_pulls_at_least_one_token(self):
        for pool_tokens in range(0, 512, 128):
            plan = plan_kv_sources(0, pool_tokens, 513, BLOCK_SIZE)

            assert plan is not None, pool_tokens
            self.assertGreaterEqual(plan.transfer_tokens, 1)
            self.assertEqual(plan.transfer_start % BLOCK_SIZE, 0)
            self.assertLessEqual(plan.transfer_start, plan.pool_end)

    def test_rest_of_the_prompt_includes_the_last_prompt_token(self):
        plan = plan_kv_sources(0, 384, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_tokens, 231)

    def test_pool_hit_claiming_the_last_prompt_token_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 512, 512, BLOCK_SIZE))

    def test_no_pool_hit_pulls_the_whole_prompt(self):
        plan = plan_kv_sources(128, 0, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_tokens, 0)
        self.assertEqual(plan.transfer_tokens, 487)

    def test_pool_hit_off_the_block_boundary_is_merged_too(self):
        # The transfer starts at the block boundary inside the pool part and
        # covers the rest of that block again.
        plan = plan_kv_sources(0, 200, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_end, 200)
        self.assertEqual(plan.transfer_start, 128)
        self.assertEqual(plan.transfer_tokens, 487)
        self.assertEqual(plan.external_tokens, 615)

    def test_pool_hit_past_the_prompt_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 640, 615, BLOCK_SIZE))

    def test_empty_prompt_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 0, 0, BLOCK_SIZE))

    def test_negative_counts_are_rejected(self):
        self.assertIsNone(plan_kv_sources(-1, 0, 615, BLOCK_SIZE))
        self.assertIsNone(plan_kv_sources(0, -128, 615, BLOCK_SIZE))

    def test_prefix_cache_covering_the_prompt_is_rejected(self):
        self.assertIsNone(plan_kv_sources(615, 0, 615, BLOCK_SIZE))

    def test_invalid_block_size_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 256, 615, 0))


class TestPlansForModelsWithState(unittest.TestCase):
    """Models whose layers keep a state, such as linear attention: the decoder computes the last prompt token."""

    def test_the_part_from_outside_ends_one_token_before_the_prompt(self):
        plan = plan_kv_sources(0, 256, 615, BLOCK_SIZE, leave_last_token=True)

        assert plan is not None
        self.assertTrue(plan.leave_last_token)
        self.assertEqual(plan.transfer_end, 614)
        self.assertEqual(plan.transfer_start, 256)
        self.assertEqual(plan.transfer_tokens, 358)
        self.assertEqual(plan.external_tokens, 614)

    def test_pool_holding_all_but_the_last_token(self):
        # The pool reports at most one token less than the prompt, and here
        # that count ends inside a block. The transfer starts at the block
        # boundary and ends one token before the prompt does.
        plan = plan_kv_sources(0, 1279, 1280, BLOCK_SIZE, leave_last_token=True)

        assert plan is not None
        self.assertEqual(plan.pool_end, 1279)
        self.assertEqual(plan.transfer_start, 1152)
        self.assertEqual(plan.transfer_tokens, 127)
        self.assertEqual(plan.external_tokens, 1279)

    def test_pool_hit_ending_on_the_last_block_boundary_still_transfers_a_block(self):
        # Nothing is left for the transfer to carry, but the prefiller's
        # state comes only with it, so the transfer takes the block before.
        plan = plan_kv_sources(0, 128, 129, BLOCK_SIZE, leave_last_token=True)

        assert plan is not None
        self.assertEqual(plan.transfer_start, 0)
        self.assertEqual(plan.transfer_tokens, 128)
        self.assertEqual(plan.external_tokens, 128)

    def test_prefix_cache_counts_as_held(self):
        plan = plan_kv_sources(128, 256, 615, BLOCK_SIZE, leave_last_token=True)

        assert plan is not None
        self.assertEqual(plan.pool_end, 384)
        self.assertEqual(plan.transfer_tokens, 230)
        self.assertEqual(plan.external_tokens, 486)

    def test_no_pool_hit_transfers_up_to_the_last_token(self):
        plan = plan_kv_sources(0, 0, 129, BLOCK_SIZE, leave_last_token=True)

        assert plan is not None
        self.assertEqual(plan.transfer_start, 0)
        self.assertEqual(plan.transfer_tokens, 128)
        self.assertEqual(plan.external_tokens, 128)

    def test_pool_hit_past_the_last_transferred_token_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 1280, 1280, BLOCK_SIZE, leave_last_token=True))

    def test_a_one_token_prompt_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 0, 1, BLOCK_SIZE, leave_last_token=True))


class TestTailBlocksView(unittest.TestCase):
    def test_pool_backed_blocks_are_left_out(self):
        view = TailBlocksView(_Blocks(prefix_cached=1, free=4), skip_blocks=2)

        self.assertEqual(view.get_unhashed_block_ids_all_groups(), [[3, 4]])

    def test_all_block_ids_are_unchanged(self):
        blocks = _Blocks(prefix_cached=1, free=4)

        view = TailBlocksView(blocks, skip_blocks=2)

        self.assertEqual(view.get_block_ids(), blocks.get_block_ids())

    def test_no_skipped_blocks_shows_every_free_block(self):
        blocks = _Blocks(prefix_cached=2, free=3)

        view = TailBlocksView(blocks, skip_blocks=0)

        self.assertEqual(
            view.get_unhashed_block_ids_all_groups(),
            blocks.get_unhashed_block_ids_all_groups(),
        )

    def test_blocks_are_left_out_in_the_given_groups_only(self):
        # A hybrid model has a full-attention group and a group that keeps a
        # state. The state group has one block, and the pulled state goes
        # into it, so no block is left out there.
        blocks = SimpleNamespace(
            get_unhashed_block_ids_all_groups=lambda: [[2, 3, 4], [9]],
            get_block_ids=lambda: ([0, 1, 2, 3, 4], [9]),
        )

        view = TailBlocksView(blocks, skip_blocks=2, skip_in=(0,))

        self.assertEqual(view.get_unhashed_block_ids_all_groups(), [[4], [9]])
        self.assertEqual(view.get_block_ids(), ([0, 1, 2, 3, 4], [9]))


if __name__ == "__main__":
    unittest.main()
