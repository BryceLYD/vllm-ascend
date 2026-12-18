# SPDX-License-Identifier: Apache-2.0
"""Unit tests for leaving out already registered ranges when memory is registered a second time."""

# Standard
import unittest

# First Party
import tests.ut.distributed.mppd._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.mppd_register import uncovered_parts

BASE = 0x200000


class TestUncoveredParts(unittest.TestCase):
    def test_nothing_registered_leaves_the_whole_range(self):
        self.assertEqual(uncovered_parts(BASE, 0x10000, []), [(BASE, BASE + 0x10000)])

    def test_a_fully_covered_range_leaves_nothing(self):
        registered = [(BASE, 0x10000)]
        self.assertEqual(uncovered_parts(BASE, 0x10000, registered), [])
        self.assertEqual(uncovered_parts(BASE + 0x1000, 0x2000, registered), [])

    def test_registered_ranges_on_both_sides_leave_the_middle(self):
        registered = [(BASE, 0x1000), (BASE + 0x4000, 0x1000)]
        self.assertEqual(uncovered_parts(BASE, 0x5000, registered), [(BASE + 0x1000, BASE + 0x4000)])

    def test_a_range_past_the_registered_end_leaves_the_tail(self):
        registered = [(BASE, 0x8000)]
        self.assertEqual(uncovered_parts(BASE, 0x10000, registered), [(BASE + 0x8000, BASE + 0x10000)])

    def test_a_range_before_the_registered_start_leaves_the_head(self):
        registered = [(BASE + 0x8000, 0x8000)]
        self.assertEqual(uncovered_parts(BASE, 0x10000, registered), [(BASE, BASE + 0x8000)])

    def test_registered_ranges_may_overlap_each_other_and_come_unsorted(self):
        # Together the two ranges cover [BASE, BASE + 0xA000).
        registered = [(BASE + 0x6000, 0x4000), (BASE, 0x8000)]
        self.assertEqual(uncovered_parts(BASE, 0x10000, registered), [(BASE + 0xA000, BASE + 0x10000)])
        self.assertEqual(uncovered_parts(BASE, 0x10000, list(reversed(registered))), [(BASE + 0xA000, BASE + 0x10000)])

    def test_registered_ranges_outside_do_not_count(self):
        registered = [(BASE - 0x1000, 0x1000), (BASE + 0x10000, 0x1000)]
        self.assertEqual(uncovered_parts(BASE, 0x10000, registered), [(BASE, BASE + 0x10000)])

    def test_an_empty_range_leaves_nothing(self):
        self.assertEqual(uncovered_parts(BASE, 0, [(BASE, 0x1000)]), [])
        self.assertEqual(uncovered_parts(BASE, 0, []), [])


if __name__ == "__main__":
    unittest.main()
