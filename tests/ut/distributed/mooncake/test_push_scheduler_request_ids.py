# SPDX-License-Identifier: Apache-2.0
"""The id the push scheduler hands the proxy for a request."""

import unittest

from vllm_ascend.distributed.kv_transfer.kv_p2p.mooncake.push_scheduler import proxy_request_id


class TestProxyRequestId(unittest.TestCase):
    def test_an_engine_suffix_of_nine_characters_is_stripped(self):
        # vLLM PR #27987 appended `-` + 8 hex to the id the proxy sent.
        self.assertEqual(proxy_request_id("cmpl-1b2f6a3c-0-ba9efac2"), "cmpl-1b2f6a3c-0")

    def test_an_id_without_a_suffix_is_kept(self):
        # Current vLLM leaves the id the proxy sent alone (randomization
        # disabled), so it already is the proxy's id.
        self.assertEqual(proxy_request_id("cmpl-1b2f6a3c-0"), "cmpl-1b2f6a3c-0")
        # A uuid's trailing segment is twelve hex characters, not eight.
        self.assertEqual(
            proxy_request_id("chatcmpl-1b2f6a3c-9d4e-4f5a-8b7c-123456789abc"),
            "chatcmpl-1b2f6a3c-9d4e-4f5a-8b7c-123456789abc",
        )

    def test_short_ids_are_kept(self):
        self.assertEqual(proxy_request_id("req-1"), "req-1")
        self.assertEqual(proxy_request_id("cmpl-abc"), "cmpl-abc")


if __name__ == "__main__":
    unittest.main()
