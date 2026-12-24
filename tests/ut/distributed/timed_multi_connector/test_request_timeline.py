# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the timeline each request leaves in the log."""

# Standard
import unittest

# First Party
from vllm_ascend.distributed.kv_transfer.request_timeline import RequestTimeline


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
