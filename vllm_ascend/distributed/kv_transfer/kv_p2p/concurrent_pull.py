# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Register a pull before the prefiller has finished the request.

A proxy that sends the prefill and the decode legs at the same time gets the
decode request to the decoder while the prefiller is still computing. The
decoder can look up the KV pool and load the pool part right away, but it
cannot pull the rest yet: it does not know which blocks the prefiller uses,
and their content is not written. So it registers a *pending pull* and asks
the prefiller, every few milliseconds, whether the request has finished there.
The prefiller answers with its block ids once it has.

This module holds the decision logic and the reply format. It does not import
vLLM or ZeroMQ, so it can be unit-tested on CPU. The threads that send the
queries are in ``mooncake_connector.py``.
"""

# Standard
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

# Third Party
import msgspec

QUERY_READY_MSG = b"query_ready_msg"
REQUEST_READY_MSG = b"request_ready_msg"
REQUEST_NOT_READY_MSG = b"request_not_ready_msg"

# The fields of ``kv_transfer_params`` that say which prefiller the KV comes
# from. A proxy can fill them in when it sends the decode request, long before
# the prefiller has finished the request.
REMOTE_INFO_FIELDS = ("remote_engine_id", "remote_host", "remote_port")

# The prefiller's block ids for a finished request, and the number of blocks
# its prompt takes.
FinishedPull = tuple[tuple[list[int], ...], int]

# How long a pull waits for the prefiller to finish the request, in seconds.
# It has to exceed the longest prefill the decoder is willing to serve, and
# stay below the prefiller's own limit for keeping the blocks of a finished
# request (VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT).
DEFAULT_WAIT_PREFILL_TIMEOUT = 120.0

# How often a pull asks the prefiller, in seconds.
WAIT_PREFILL_POLL_INTERVAL = 0.005

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder()


def pull_is_identified(params: dict[str, Any] | None) -> bool:
    """Whether ``params`` says which prefiller the KV comes from.

    It does when the prefiller has already finished the request, in which case
    the params also carry its block ids and the id of its request, and when it
    is still running, in which case only the prefiller's address is there.
    """
    return params is not None and all(field in params for field in REMOTE_INFO_FIELDS)


def make_query(request_id: str) -> bytes:
    """The decoder's question: has this request finished on the prefiller?"""
    return _encoder.encode((QUERY_READY_MSG, request_id))


def make_ready_reply(request_id: str, block_ids: tuple[list[int], ...], num_prompt_blocks: int) -> bytes:
    """The prefiller's answer once the request has finished."""
    return _encoder.encode((REQUEST_READY_MSG, request_id, [list(group) for group in block_ids], num_prompt_blocks))


def make_not_ready_reply(request_id: str) -> bytes:
    """The prefiller's answer while the request is still running."""
    return _encoder.encode((REQUEST_NOT_READY_MSG, request_id))


def parse_ready_reply(data: bytes) -> tuple[bool, str, tuple[list[int], ...] | None, int]:
    """Read the prefiller's answer: (finished, request id, block ids, number of prompt blocks).

    The last two are None and 0 while the request is still running.
    """
    reply = _decoder.decode(data)
    if reply[0] == REQUEST_READY_MSG:
        return True, reply[1], tuple(list(group) for group in reply[2]), reply[3]
    return False, reply[1], None, 0


@dataclass
class PendingPull:
    """A pull that waits for the prefiller to finish the request."""

    request_id: str
    """The request id on the decoder."""

    remote_request_id: str
    """The request id on the prefiller. A pull that waits for the prefiller uses
    the decoder's own request id: both engines derive their request id from the
    same X-Request-Id."""

    remote_host: str
    handshake_port: int
    local_block_ids: tuple[list[int], ...]
    """The decoder's blocks that will receive the KV. Reported when the pull fails."""

    started_at: float
    """When the pull was registered, in seconds."""

    deadline: float
    """When to give up waiting, in seconds."""

    next_poll_at: float = 0.0
    """When to ask the prefiller next, in seconds."""

    meta: Any = None
    """The decoder's record of the pull. It receives the block ids once the prefiller answers."""


@dataclass(frozen=True)
class PollResult:
    """A pending pull that left the table."""

    pull: PendingPull
    finished: FinishedPull | None
    """The prefiller's answer, or None when the pull timed out."""


class ReadyPoller:
    """Decides when to ask the prefiller about each pending pull, and when to give up.

    The caller provides the clock and sends the query, so the rules can be
    tested without threads.
    """

    def __init__(self, poll_interval: float) -> None:
        self._poll_interval = poll_interval
        self._pending: dict[str, PendingPull] = {}

    def __len__(self) -> int:
        return len(self._pending)

    def add(self, pull: PendingPull) -> None:
        self._pending[pull.request_id] = pull

    def pop(self, request_id: str) -> PendingPull | None:
        return self._pending.pop(request_id, None)

    def due(self, now: float) -> list[PendingPull]:
        """The pending pulls to ask about now, in the order they were registered."""
        return [pull for pull in self._pending.values() if pull.next_poll_at <= now]

    def record(self, pull: PendingPull, finished: FinishedPull | None, now: float) -> PollResult | None:
        """Note the prefiller's answer for one pending pull.

        A finished request leaves the table. A running one is asked again
        after the poll interval, unless its deadline has passed, in which case
        it leaves the table as timed out.
        """
        if finished is not None or now >= pull.deadline:
            self._pending.pop(pull.request_id, None)
            return PollResult(pull, finished)
        pull.next_poll_at = now + self._poll_interval
        return None


def poll_once(
    poller: ReadyPoller,
    now: float,
    query: Callable[[PendingPull], FinishedPull | None],
) -> list[PollResult]:
    """Ask the prefiller about every due pull and return the ones that left the table.

    ``query`` returns the prefiller's answer, or None while the request is
    still running there or the prefiller cannot be reached.
    """
    results = []
    for pull in poller.due(now):
        result = poller.record(pull, query(pull), now)
        if result is not None:
            results.append(result)
    return results
