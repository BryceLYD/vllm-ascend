# SPDX-License-Identifier: Apache-2.0
"""Unit tests for registering a pull before the prefiller has finished the request."""

# Standard
import unittest

# Third Party
import msgspec

# First Party
import tests.ut.distributed.concurrent_pull._env  # noqa: F401, E402
from vllm_ascend.distributed.kv_transfer.kv_p2p.concurrent_pull import (
    QUERY_READY_MSG,
    FinishedPull,
    PendingPull,
    ReadyPoller,
    make_not_ready_reply,
    make_query,
    make_ready_reply,
    parse_ready_reply,
    poll_once,
    pull_is_identified,
)

INFO = {
    "remote_engine_id": "engine-p",
    "remote_host": "10.0.0.1",
    "remote_port": 20001,
}
BLOCKS: FinishedPull = ([100, 101], [7, 8, 9]), 51


def _pull(deadline: float, started_at: float = 0.0) -> PendingPull:
    return PendingPull(
        request_id="d-1",
        remote_request_id="d-1",
        remote_host="10.0.0.1",
        handshake_port=20003,
        local_block_ids=([23, 24],),
        started_at=started_at,
        deadline=deadline,
    )


class TestPullIsIdentified(unittest.TestCase):
    def test_the_prefiller_and_its_handshake_port_are_enough(self):
        self.assertTrue(pull_is_identified(dict(INFO)))

    def test_the_request_id_may_come_along(self):
        # A proxy that waits for the prefiller also names its request.
        self.assertTrue(pull_is_identified({**INFO, "remote_request_id": "req-1"}))

    def test_block_ids_may_come_along(self):
        self.assertTrue(pull_is_identified({**INFO, "remote_block_ids": BLOCKS[0]}))

    def test_a_missing_field_leaves_the_pull_unidentified(self):
        for field in INFO:
            params = dict(INFO)
            del params[field]
            self.assertFalse(pull_is_identified(params), field)

    def test_no_params(self):
        self.assertFalse(pull_is_identified(None))
        self.assertFalse(pull_is_identified({}))


class TestReplies(unittest.TestCase):
    def test_the_question_names_the_prefiller_request(self):
        # The prefiller's sending thread reads questions with a tuple decoder,
        # as it does for its other messages.
        question = msgspec.msgpack.Decoder(type=tuple).decode(make_query("req-1"))

        self.assertEqual(question, (QUERY_READY_MSG, "req-1"))

    def test_a_ready_reply_carries_the_blocks(self):
        finished, request_id, block_ids, num_prompt_blocks = parse_ready_reply(
            make_ready_reply("req-1", BLOCKS[0], BLOCKS[1])
        )

        self.assertTrue(finished)
        self.assertEqual((request_id, block_ids, num_prompt_blocks), ("req-1", BLOCKS[0], BLOCKS[1]))

    def test_a_not_ready_reply_carries_no_blocks(self):
        finished, request_id, block_ids, num_prompt_blocks = parse_ready_reply(make_not_ready_reply("req-1"))

        self.assertEqual((finished, request_id, block_ids, num_prompt_blocks), (False, "req-1", None, 0))


class TestReadyPoller(unittest.TestCase):
    def test_a_new_pull_is_due_at_once(self):
        poller = ReadyPoller(poll_interval=0.5)
        poller.add(_pull(deadline=10.0))

        self.assertEqual(len(poller.due(now=0.0)), 1)

    def test_a_running_prefill_is_asked_again_after_the_interval(self):
        poller = ReadyPoller(poll_interval=0.5)
        pull = _pull(deadline=10.0)
        poller.add(pull)

        result = poller.record(pull, None, now=1.0)

        self.assertIsNone(result)
        self.assertEqual(len(poller), 1)
        self.assertEqual(poller.due(now=1.4), [])
        self.assertEqual(poller.due(now=1.5), [pull])

    def test_a_finished_prefill_leaves_the_table(self):
        poller = ReadyPoller(poll_interval=0.5)
        pull = _pull(deadline=10.0)
        poller.add(pull)

        result = poller.record(pull, BLOCKS, now=1.0)

        self.assertEqual((result.pull, result.finished), (pull, BLOCKS))
        self.assertEqual(len(poller), 0)

    def test_a_pull_that_waited_long_enough_is_given_up(self):
        poller = ReadyPoller(poll_interval=0.5)
        pull = _pull(deadline=10.0)
        poller.add(pull)

        result = poller.record(pull, None, now=10.0)

        self.assertIsNotNone(result)
        self.assertIsNone(result.finished)
        self.assertEqual(len(poller), 0)

    def test_the_answer_that_arrives_at_the_deadline_still_counts(self):
        poller = ReadyPoller(poll_interval=0.5)
        pull = _pull(deadline=10.0)
        poller.add(pull)

        result = poller.record(pull, BLOCKS, now=11.0)

        self.assertEqual(result.finished, BLOCKS)

    def test_a_popped_pull_is_not_asked_about(self):
        poller = ReadyPoller(poll_interval=0.5)
        poller.add(_pull(deadline=10.0))

        poller.pop("d-1")

        self.assertEqual(poller.due(now=0.0), [])


class TestPollOnce(unittest.TestCase):
    def test_only_due_pulls_are_asked_about(self):
        poller = ReadyPoller(poll_interval=0.5)
        later = _pull(deadline=10.0)
        later.request_id = "later"
        later.next_poll_at = 3.0
        poller.add(_pull(deadline=10.0))
        poller.add(later)
        asked = []

        results = poll_once(poller, now=1.0, query=lambda pull: asked.append(pull.request_id) or BLOCKS)

        self.assertEqual(asked, ["d-1"])
        self.assertEqual([result.pull.request_id for result in results], ["d-1"])

    def test_running_pulls_produce_no_result_and_are_asked_later(self):
        poller = ReadyPoller(poll_interval=0.5)
        poller.add(_pull(deadline=10.0))

        self.assertEqual(poll_once(poller, now=1.0, query=lambda pull: None), [])
        self.assertEqual(len(poller.due(now=1.5)), 1)

    def test_timed_out_pulls_are_returned_without_blocks(self):
        poller = ReadyPoller(poll_interval=0.5)
        poller.add(_pull(deadline=10.0))

        results = poll_once(poller, now=12.0, query=lambda pull: None)

        self.assertEqual([(result.pull.request_id, result.finished) for result in results], [("d-1", None)])


if __name__ == "__main__":
    unittest.main()
