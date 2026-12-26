# SPDX-License-Identifier: Apache-2.0
"""``MultiConnector`` that logs when each request reached each point of its path.

The connector is configured like ``MultiConnector`` and behaves the same: a
request's KV comes from the first child that reports a hit, and that child
handles the whole prompt. It only adds ``INFO`` lines. Each request leaves
one line on the prefiller and one on the decoder: on the decoder it is
written when the request takes its first step, on the prefiller when the
request finishes. A prefiller's worker hands a step's output back only once
the push of that step is over, so on the prefiller the request finishing
means its KV was pushed, and the last point of its line is the end of the
computing and of the pushing together. A worker adds a line whenever a
step's ``start_load_kv`` or ``wait_for_save`` kept it for at least a
millisecond, naming the child and the time it took.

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
        # is over, so a request that finishes here was pushed as well.
        timeline = self._timelines.pop(request.request_id, None)
        if timeline is not None:
            timeline.mark("finished", time.time())
            if timeline.side == RequestTimeline.PREFILLER:
                self._log_timeline(request.request_id, timeline)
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
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this is how long the push kept the worker
        # after the forward.
        started = time.perf_counter()
        super().wait_for_save()
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendTimedMultiConnector: wait_for_save kept the worker for %d ms", round(kept * 1000))

    def handle_preemptions(self, kv_connector_metadata: Any) -> None:
        # Every step starts here, and the KV pool child waits in it until its
        # previous save batch is over. This is therefore how long the step
        # waited for the KV pool.
        started = time.perf_counter()
        super().handle_preemptions(kv_connector_metadata)
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendTimedMultiConnector: handle_preemptions kept the worker for %d ms", round(kept * 1000))
