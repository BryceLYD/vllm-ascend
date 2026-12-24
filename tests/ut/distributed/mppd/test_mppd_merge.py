# SPDX-License-Identifier: Apache-2.0
"""Unit tests for splitting a decode request between the KV pool and the PD transfer."""

# Standard
import unittest

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.mppd_merge import (
    RequestTimeline,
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

    def test_pool_hit_off_the_block_boundary_is_rejected(self):
        self.assertIsNone(plan_kv_sources(0, 200, 615, BLOCK_SIZE))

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


class TestRequestTimeline(unittest.TestCase):
    def test_a_point_keeps_the_first_time_it_is_reached(self):
        timeline = RequestTimeline(RequestTimeline.DECODER, 100.0)
        timeline.mark("lookup", 100.012)
        timeline.mark("lookup", 100.03)

        self.assertEqual(timeline.milliseconds("seen", "lookup"), 12)

    def test_a_time_needs_both_points(self):
        timeline = RequestTimeline(RequestTimeline.DECODER, 100.0)

        self.assertIsNone(timeline.milliseconds("seen", "lookup"))

    def test_decoder_line_counts_each_step_from_the_point_before(self):
        timeline = RequestTimeline(RequestTimeline.DECODER, 100.0)
        for point, at in (("lookup", 100.01), ("allocated", 100.013), ("kv ready", 100.223), ("first step", 100.268)):
            timeline.mark(point, at)

        self.assertEqual(
            timeline.describe(),
            "seen at 100.000; lookup 10 ms; allocated 3 ms after the lookup; "
            "kv ready 210 ms after the allocation; first step 45 ms after that; in all 268 ms",
        )

    def test_prefiller_line_names_the_points_not_reached(self):
        timeline = RequestTimeline(RequestTimeline.PREFILLER, 100.0)
        timeline.mark("lookup", 100.01)

        self.assertEqual(
            timeline.describe(),
            "seen at 100.000; lookup 10 ms; allocated not reached; prefill finished not reached; "
            "sending finished not reached",
        )


if __name__ == "__main__":
    unittest.main()
