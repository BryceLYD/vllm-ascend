# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Ascend project
"""Register a pull before the prefiller has finished the request.

A proxy that sends the prefill and the decode legs at the same time gets the
decode request to the decoder while the prefiller is still computing. The
decoder can look up the KV pool and load the pool part right away, but it
cannot pull the rest yet: it does not know which blocks the prefiller uses,
and their content is not written. So it registers a *pending pull*.

The decoder asks the prefiller once whether the request has finished there,
and names in its question the address at which the prefiller can reach it.
While the request is still running, the prefiller remembers that address and
sends its block ids to it the moment the request has finished. The decoder
then pulls. Should that message not arrive, the decoder asks again every
``FALLBACK_POLL_INTERVAL`` seconds, so a lost message costs a delay and not
the request.

This module holds the decision logic and the message formats. It does not
import vLLM or ZeroMQ, so it can be unit-tested on CPU. The threads that send
the questions and the notifications are in ``mooncake_connector.py``.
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
# What the prefiller sends to the decoder's own address once a request it
# was asked about has finished. It carries what a ready reply carries.
REQUEST_READY_NOTIFY_MSG = b"request_ready_notify_msg"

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

# How often a pull asks the prefiller again once its notification has not
# come, in seconds. The prefiller sends that notification when the request
# has finished, so a pull normally asks once and is then told.
FALLBACK_POLL_INTERVAL = 0.1

_encoder = msgspec.msgpack.Encoder()
_decoder = msgspec.msgpack.Decoder()


def pull_is_identified(params: dict[str, Any] | None) -> bool:
    """Whether ``params`` says which prefiller the KV comes from.

    It does when the prefiller has already finished the request, in which case
    the params also carry its block ids and the id of its request, and when it
    is still running, in which case only the prefiller's address is there.
    """
    return params is not None and all(field in params for field in REMOTE_INFO_FIELDS)


def make_query(request_id: str, notify_addr: str | None = None) -> bytes:
    """The decoder's question: has this request finished on the prefiller?

    ``notify_addr`` is where the decoder takes the prefiller's notification
    that the request has finished, or None when the decoder has none, in
    which case it has to ask again.
    """
    return _encoder.encode((QUERY_READY_MSG, request_id, notify_addr))


def parse_question(data: bytes) -> tuple[str, str | None]:
    """Read the decoder's question: its request id on the prefiller, and the address
    to notify, or None.

    A decoder of an earlier version asks without an address.
    """
    question = _decoder.decode(data)
    return question[1], question[2] if len(question) > 2 else None


def make_ready_reply(request_id: str, block_ids: tuple[list[int], ...], num_prompt_blocks: int) -> bytes:
    """The prefiller's answer once the request has finished."""
    return _encoder.encode((REQUEST_READY_MSG, request_id, [list(group) for group in block_ids], num_prompt_blocks))


def make_ready_notify(request_id: str, block_ids: tuple[list[int], ...], num_prompt_blocks: int) -> bytes:
    """The prefiller's notification, sent to the decoder once the request has finished."""
    return _encoder.encode(
        (REQUEST_READY_NOTIFY_MSG, request_id, [list(group) for group in block_ids], num_prompt_blocks)
    )


def make_not_ready_reply(request_id: str) -> bytes:
    """The prefiller's answer while the request is still running."""
    return _encoder.encode((REQUEST_NOT_READY_MSG, request_id))


def parse_ready_reply(data: bytes) -> tuple[bool, str, tuple[list[int], ...] | None, int]:
    """Read the prefiller's answer or notification: (finished, request id, block ids, number of prompt blocks).

    The last two are None and 0 while the request is still running.
    """
    reply = _decoder.decode(data)
    if reply[0] in (REQUEST_READY_MSG, REQUEST_READY_NOTIFY_MSG):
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

    notify_addr: str | None = None
    """Where the prefiller sends that the request has finished, as a ZeroMQ path.

    None when the decoder takes no notifications, in which case the pull
    asks until the request has finished.
    """

    next_poll_at: float = 0.0
    """When to ask the prefiller next, in seconds. The first question is
    asked at once; the ones after it stand in for a notification not come."""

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
        # The prefiller's id of each pending pull, for the notifications it
        # sends: it names a request by its own id, which need not be the
        # decoder's.
        self._by_remote: dict[str, str] = {}

    def __len__(self) -> int:
        return len(self._pending)

    def add(self, pull: PendingPull) -> None:
        self._pending[pull.request_id] = pull
        self._by_remote[pull.remote_request_id] = pull.request_id

    def _drop(self, request_id: str) -> PendingPull | None:
        pull = self._pending.pop(request_id, None)
        if pull is not None:
            self._by_remote.pop(pull.remote_request_id, None)
        return pull

    def pop(self, request_id: str) -> PendingPull | None:
        return self._drop(request_id)

    def pop_by_remote(self, remote_request_id: str) -> PendingPull | None:
        """Take the pending pull of the prefiller's request ``remote_request_id``, or None."""
        request_id = self._by_remote.get(remote_request_id)
        return self._drop(request_id) if request_id is not None else None

    def due(self, now: float) -> list[PendingPull]:
        """The pending pulls to ask about now, in the order they were registered.

        A pull is due when it is time to ask again about it, and also when
        it has waited its fill: it is asked one last time then, and its
        answer counts if there is one.
        """
        return [pull for pull in self._pending.values() if pull.next_poll_at <= now or pull.deadline <= now]

    def next_wakeup(self, now: float) -> float | None:
        """How long the caller may sleep before a pull is due, in seconds; None when
        no pull is pending.

        A notification wakes the caller earlier than this.
        """
        if not self._pending:
            return None
        return max(min(min(pull.next_poll_at, pull.deadline) for pull in self._pending.values()) - now, 0.0)

    def record(self, pull: PendingPull, finished: FinishedPull | None, now: float) -> PollResult | None:
        """Note the prefiller's answer for one pending pull.

        A finished request leaves the table. A running one is asked again
        after the poll interval, unless its deadline has passed, in which case
        it leaves the table as timed out.
        """
        if finished is not None or now >= pull.deadline:
            self._drop(pull.request_id)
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
