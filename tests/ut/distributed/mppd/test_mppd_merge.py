# SPDX-License-Identifier: Apache-2.0
"""Unit tests for splitting a decode request between the KV pool and the PD transfer."""

# Standard
import unittest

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
        self.assertEqual(plan.transfer_tokens, 359)
        self.assertEqual(plan.external_tokens, 615)
        self.assertTrue(plan.loads_async)

    def test_prefix_cache_counts_as_held(self):
        plan = plan_kv_sources(128, 256, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_end, 384)
        self.assertEqual(plan.transfer_tokens, 231)
        self.assertEqual(plan.external_tokens, 487)

    def test_whole_prompt_in_pool_pulls_nothing(self):
        plan = plan_kv_sources(0, 512, 512, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_tokens, 0)
        self.assertFalse(plan.loads_async)

    def test_no_pool_hit_pulls_the_whole_prompt(self):
        plan = plan_kv_sources(128, 0, 615, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.pool_tokens, 0)
        self.assertEqual(plan.transfer_tokens, 487)

    def test_last_prompt_token_is_not_reserved(self):
        # The decoder starts from the token the prefiller sampled, so it needs
        # the KV of every prompt token.
        plan = plan_kv_sources(0, 384, 385, BLOCK_SIZE)

        assert plan is not None
        self.assertEqual(plan.transfer_tokens, 1)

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


if __name__ == "__main__":
    unittest.main()
