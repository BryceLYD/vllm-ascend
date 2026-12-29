# SPDX-License-Identifier: Apache-2.0
"""``MultiConnector`` that logs when each request reached each point of its path.

The connector is configured like ``MultiConnector`` and behaves the same: a
request's KV comes from the first child that reports a hit, and that child
handles the whole prompt. It only adds ``INFO`` lines. Each request leaves
one line on the prefiller and one on the decoder: on the decoder it is
written when the request takes its first step, on the prefiller once the
KV pool has stored the request. A prefiller's worker hands a step's output
back only once the push of that step is over, so on the prefiller the
request finishing means its KV was pushed, and the last point of its line
before the total is the end of the computing and of the pushing together.
After the total, a prefiller's line says when the KV pool had stored the
request: the pool stores it in a thread of the worker after it has
finished, and the line gives the time from the store being queued to its
end, the store's own time, and the part spent waiting behind the stores of
other requests. A worker adds a line whenever a step's ``start_load_kv`` or
``wait_for_save`` kept it for at least a millisecond, naming the child and
the time it took.

The lines are the same as those of ``AscendMPPDMultiConnector``, so runs of
the two connectors can be compared point by point.
"""

from __future__ import annotations

# Standard
import time
from typing import TYPE_CHECKING, Any

from vllm.logger import logger

# First Party
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import AscendMultiConnector
from vllm_ascend.distributed.kv_transfer.request_timeline import RequestTimeline

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

# How long a prefiller's line waits for the pool to report the store of its
# request, in seconds. A store waits at most 60 seconds in Mooncake; one
# that is not reported by then had nothing to store or is stuck.
STORE_REPORT_WAIT = 90.0


class AscendTimedMultiConnector(AscendMultiConnector):
    """A ``MultiConnector`` that writes down when each request reached each point of its path."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        # request id -> when this engine reached each point of its path.
        self._timelines: dict[str, RequestTimeline] = {}

    ############################################################
    # Scheduler side methods
    ############################################################

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        timeline = self._timeline(request)
        try:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        finally:
            timeline.mark("lookup", time.time())

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
        timeline = self._timelines.get(request.request_id)
        if timeline is not None:
            timeline.mark("allocated", time.time())
        super().update_state_after_alloc(request, blocks, num_external_tokens)

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        result = super().request_finished_all_groups(request, block_ids)
        # The decoder's line was logged at its first step. A prefiller's
        # worker hands a step's output back only once the push of that step
        # is over, so a request that finishes here was pushed as well. Its
        # line waits for the pool to say when it stored the request; that
        # comes with a later step's output (see _note_stores).
        timeline = self._timelines.get(request.request_id)
        if timeline is not None:
            timeline.mark("finished", time.time())
            if timeline.side == RequestTimeline.DECODER:
                self._timelines.pop(request.request_id, None)
        return result

    def build_connector_meta(self, scheduler_output: SchedulerOutput) -> MultiKVConnectorMetadata:
        metadata = super().build_connector_meta(scheduler_output)
        # A request's first step is the last point of a decoder's timeline.
        scheduled = getattr(scheduler_output, "num_scheduled_tokens", None)
        if isinstance(scheduled, dict):
            now = time.time()
            for req_id in scheduled:
                timeline = self._timelines.get(req_id)
                if timeline is not None and "first step" not in timeline.points:
                    timeline.mark("first step", now)
                    if timeline.side == RequestTimeline.DECODER:
                        self._log_timeline(req_id, timeline)
        return metadata

    def update_connector_output(self, connector_output: Any) -> None:
        super().update_connector_output(connector_output)
        now = time.time()
        for req_id in connector_output.finished_recving or ():
            timeline = self._timelines.get(req_id)
            if timeline is not None:
                timeline.mark("kv ready", now)
        self._note_stores(getattr(connector_output, "kv_connector_worker_meta", None))

    def _note_stores(self, worker_meta: Any) -> None:
        """Put the pool's store times into their requests' lines, and write a prefiller's line once its store is over.

        The pool stores a request after it has finished, in a thread of the
        worker, and the worker reports when that happened in the metadata of
        a later step. A prefiller's line therefore waits for that report. A
        report that does not come (the pool had nothing to store, or its
        store thread is stuck) is waited for ``STORE_REPORT_WAIT`` seconds,
        then the line is written and says so.
        """
        timings = getattr(worker_meta, "store_timings", None)
        for req_id, timing in timings.items() if isinstance(timings, dict) else ():
            timeline = self._timelines.get(req_id)
            if timeline is not None and timeline.side == RequestTimeline.PREFILLER:
                timeline.mark_stored(*timing)
        now = time.time()
        for req_id, timeline in list(self._timelines.items()):
            if timeline.side != RequestTimeline.PREFILLER or "finished" not in timeline.points:
                continue
            if timeline.stored is None and now - timeline.points["finished"] < STORE_REPORT_WAIT:
                continue
            self._log_timeline(req_id, timeline)
            self._timelines.pop(req_id, None)

    def _timeline(self, request: Request) -> RequestTimeline:
        """The request's timeline, started when the scheduler first sees the request here.

        A request the layerwise proxy sends to the decoder carries
        ``do_remote_prefill``; every other request is a prefiller's.
        """
        timeline = self._timelines.get(request.request_id)
        if timeline is None:
            params = request.kv_transfer_params
            side = RequestTimeline.DECODER if params and params.get("do_remote_prefill") else RequestTimeline.PREFILLER
            timeline = RequestTimeline(side, time.time())
            self._timelines[request.request_id] = timeline
        return timeline

    def _log_timeline(self, request_id: str, timeline: RequestTimeline) -> None:
        logger.info(
            "AscendTimedMultiConnector: timings of request %s on the %s: %s",
            request_id,
            timeline.side,
            timeline.describe(),
        )

    ############################################################
    # Worker side methods
    ############################################################

    def build_connector_worker_meta(self) -> Any:
        """Pass on to the scheduler what the children's workers report.

        The pool child reports when it stored each request, which the
        scheduler adds to the request's line.
        """
        merged = None
        for connector in self._connectors:
            meta = connector.build_connector_worker_meta()
            if meta is None:
                continue
            merged = meta if merged is None else merged.aggregate(meta)
        return merged

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        # A child that loads synchronously returns only once its read is
        # over, so the time each child takes says how long the worker was
        # kept.
        started = time.perf_counter()
        kept: list[str] = []
        for connector in self._connectors:
            connector.start_load_kv(forward_context, **kwargs)
            ended = time.perf_counter()
            if ended - started >= 0.001:
                kept.append(f"{connector.__class__.__name__} {round((ended - started) * 1000)} ms")
            started = ended
        if kept:
            logger.info("AscendTimedMultiConnector: start_load_kv kept the worker for %s", ", ".join(kept))

    def wait_for_save(self) -> None:
        self._log_push_progress()
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this is how long the push kept the worker
        # after the forward.
        started = time.perf_counter()
        super().wait_for_save()
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendTimedMultiConnector: wait_for_save kept the worker for %d ms", round(kept * 1000))

    def _log_push_progress(self) -> None:
        """Say how far the push of each prefilling request has got when a forward ends.

        The push child sends a layer once it is computed, but it sends nothing
        before it has the decoder's block addresses, and it holds the layers
        computed afterwards until the sends in flight are over. A push that is
        still long for a small prompt is therefore one that did not overlap
        the forward, and these counts show whether that happened.
        """
        try:
            for child in self._connectors:
                worker = getattr(child, "connector_worker", None)
                states = getattr(worker, "_reqs_send_state", None)
                prefilling = getattr(worker, "_prefilling_request_ids", None)
                if not isinstance(states, dict) or not prefilling:
                    continue
                for request_id in prefilling:
                    state = states[request_id]
                    destinations = list(state.destinations.values())
                    if not destinations:
                        continue
                    computed = len(state.available_layers)
                    sent = min(len(destination.sent_tokens) for destination in destinations)
                    flying = max(len(destination.pending_layers) for destination in destinations)
                    known = all(
                        destination.metadata_future is None or destination.metadata_future.done()
                        for destination in destinations
                    )
                    logger.info(
                        "AscendTimedMultiConnector: push progress at the end of the forward: request %s has %d layers "
                        "computed, %d sent, up to %d being sent, at least %d not sent yet; "
                        "the decoder's block addresses %s",
                        request_id,
                        computed,
                        sent,
                        flying,
                        max(computed - sent - flying, 0),
                        "are known" if known else "are not known yet",
                    )
        except Exception:  # noqa: BLE001
            # The counts are a courtesy of the push child's worker; never let them stop a step.
            return

    def handle_preemptions(self, kv_connector_metadata: Any) -> None:
        # Every step starts here, and the KV pool child waits in it until its
        # previous save batch is over. This is therefore how long the step
        # waited for the KV pool.
        started = time.perf_counter()
        super().handle_preemptions(kv_connector_metadata)
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendTimedMultiConnector: handle_preemptions kept the worker for %d ms", round(kept * 1000))
