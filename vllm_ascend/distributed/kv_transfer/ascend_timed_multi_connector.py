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
the time it took. It also writes one line for each request in each of its
steps with what the step did for it: how many tokens the KV pool child
read and how long that took, how long the forward took and which tokens
of the request it computed, and on the prefiller how many tokens the push
carries and how long the worker waited for it after the forward.

The lines are the same as those of ``AscendMPPDMultiConnector``, so runs of
the two connectors can be compared point by point.
"""

from __future__ import annotations

# Standard
import time
from dataclasses import dataclass, field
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


@dataclass
class _WorkerStep:
    """What the worker did in one step, until its line is written. Only for the log."""

    loads: dict[str, int] = field(default_factory=dict)
    pool_read_ms: float = 0.0
    loaded_at: float | None = None
    forward_ms: float = 0.0
    push_wait_ms: float = 0.0


def _log_bytes_per_token(kv_cache_config: Any, tp_size: int) -> None:
    """Say once how large the KV of one token is here, so tokens can be turned into bytes."""
    try:
        spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        per_block, block_size = int(spec.page_size_bytes), int(spec.block_size)
        if per_block > 0 and block_size > 0 and tp_size > 0:
            logger.info(
                "AscendTimedMultiConnector: one block of %d tokens of KV is %d bytes on each of the %d TP ranks here, "
                "%d bytes per token on all ranks together",
                block_size,
                per_block,
                tp_size,
                per_block // block_size * tp_size,
            )
    except Exception:  # noqa: BLE001
        return


class AscendTimedMultiConnector(AscendMultiConnector):
    """A ``MultiConnector`` that writes down when each request reached each point of its path."""

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        # Which side this engine is on, and the step the worker is in now.
        self._side = "prefiller" if vllm_config.kv_transfer_config.is_kv_producer else "decoder"
        self._step: _WorkerStep | None = None
        _log_bytes_per_token(kv_cache_config, vllm_config.parallel_config.tensor_parallel_size)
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
        # vLLM's core wraps the children's reports before it hands them
        # around, so the pool's report arrives inside that wrapper; on a
        # core that passes a child's report alone it arrives as it is.
        wrapped = getattr(worker_meta, "metadata", None)
        for child in wrapped if isinstance(wrapped, tuple) else (worker_meta,):
            timings = getattr(child, "store_timings", None)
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
        scheduler adds to the request's line. vLLM's core hands the reports
        to the children one by one and insists on them wrapped in its
        MultiKVConnectorWorkerMetadata (it stops the engine on anything
        else), so the base class builds the wrapper and nothing is merged
        here.
        """
        merged = super().build_connector_worker_meta()
        # A step whose wait_for_save was deferred still gets its line.
        self._flush_step()
        return merged

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        # A child that loads synchronously returns only once its read is
        # over, so the time each child takes says how long the worker was
        # kept.
        step = _WorkerStep(loads=self._pool_loads())
        pool = self._pool_child()
        started = time.perf_counter()
        kept: list[str] = []
        for connector in self._connectors:
            connector.start_load_kv(forward_context, **kwargs)
            ended = time.perf_counter()
            if ended - started >= 0.001:
                kept.append(f"{connector.__class__.__name__} {round((ended - started) * 1000)} ms")
            if step.loads and connector is pool:
                step.pool_read_ms = (ended - started) * 1000
            started = ended
        step.loaded_at = started
        self._step = step
        if kept:
            logger.info("AscendTimedMultiConnector: start_load_kv kept the worker for %s", ", ".join(kept))

    def wait_for_save(self) -> None:
        self._log_push_progress()
        step = getattr(self, "_step", None)
        if step is not None and step.loaded_at is not None:
            step.forward_ms = (time.perf_counter() - step.loaded_at) * 1000
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this is how long the push kept the worker
        # after the forward.
        started = time.perf_counter()
        super().wait_for_save()
        ended = time.perf_counter()
        if step is not None:
            step.push_wait_ms = (ended - started) * 1000
            self._flush_step()
        if ended - started >= 0.001:
            logger.info(
                "AscendTimedMultiConnector: wait_for_save kept the worker for %d ms", round((ended - started) * 1000)
            )

    def _flush_step(self) -> None:
        """Write the line of the step that is over, if there is one."""
        step, self._step = getattr(self, "_step", None), None
        if step is not None:
            self._log_step(step)

    def _log_step(self, step: _WorkerStep) -> None:
        """Say what the step did for each request in it.

        The pool child's metadata names the requests it reads for and how
        many tokens each gets. The push child's worker knows, for each
        request computed in the step, where the push starts, how many tokens
        it carries and which tokens of the request the step computed.
        """
        try:
            reads = self._pool_reads(step)
            pushes = self._push_state() if getattr(self, "_side", None) == "prefiller" else {}
            side = self._side
            for request_id, (start, count, before, computed) in pushes.items():
                read = reads.get(request_id, 0)
                logger.info(
                    "AscendTimedMultiConnector: work of request %s in one step on the %s: "
                    "the KV pool read %d tokens in %d ms; the forward took %d ms, "
                    "computing tokens %d to %d; "
                    "waiting for the push of %d tokens from token %d took %d ms",
                    request_id,
                    side,
                    read,
                    round(step.pool_read_ms) if read else 0,
                    round(step.forward_ms),
                    before,
                    computed,
                    count,
                    start,
                    round(step.push_wait_ms),
                )
            for request_id, tokens in reads.items():
                if request_id not in pushes:
                    logger.info(
                        "AscendTimedMultiConnector: work of request %s in one step on the %s: "
                        "the KV pool read %d tokens in %d ms; the forward took %d ms",
                        request_id,
                        side,
                        tokens,
                        round(step.pool_read_ms),
                        round(step.forward_ms),
                    )
        except Exception:  # noqa: BLE001
            # The counts are a courtesy of the children's workers; never let them stop a step.
            return

    def _pool_child(self):
        """The child that reads the KV pool, or None."""
        for connector in self._connectors:
            if connector.__class__.__name__ in ("AscendStoreConnector", "MooncakeConnectorStoreV1"):
                return connector
        return None

    def _pool_loads(self) -> dict[str, int]:
        """The requests the KV pool child reads for in this step, with no token count yet."""
        pool = self._pool_child()
        if pool is None or not pool.has_connector_metadata():
            return {}
        try:
            return {
                request.req_id: 0
                for request in pool._get_connector_metadata().requests
                if request.load_spec is not None and request.load_spec.can_load
            }
        except Exception:  # noqa: BLE001
            return {}

    def _pool_reads(self, step: _WorkerStep) -> dict[str, int]:
        """How many tokens the KV pool child read in this step, by request; the pool child notes it in its metadata."""
        pool = self._pool_child()
        if not step.loads or pool is None or not pool.has_connector_metadata():
            return {}
        try:
            reads = {}
            for request in pool._get_connector_metadata().requests:
                spec = request.load_spec
                if request.req_id in step.loads and spec is not None:
                    reads[request.req_id] = spec.token_len or spec.kvpool_cached_tokens
            return reads
        except Exception:  # noqa: BLE001
            return {}

    def _push_state(self) -> dict[str, tuple[int, int, int, int]]:
        """By request id: where the push starts and how many tokens it carries; which tokens of the request
        the step computed."""
        states, prefilling = None, None
        for connector in self._connectors:
            worker = getattr(connector, "connector_worker", None)
            candidate = getattr(worker, "_reqs_send_state", None)
            if isinstance(candidate, dict):
                states = candidate
                prefilling = getattr(worker, "_prefilling_request_ids", None) or ()
        if states is None:
            return {}
        result: dict[str, tuple[int, int, int, int]] = {}
        for request_id in prefilling:
            state = states.get(request_id)
            destinations = list(state.destinations.values()) if state is not None else []
            if not destinations:
                continue
            params = destinations[0].transfer_params
            computed = max((end for end, _ in state.available_layers.values()), default=0)
            before = getattr(state.metadata, "num_computed_tokens", 0)
            result[request_id] = (params["num_computed_tokens"], params["num_external_tokens"], before, computed)
        return result

    def _log_push_progress(self) -> None:
        """Say how far the push of each prefilling request has got when a forward ends.

        The push child sends a layer once it is computed, but it sends nothing
        before it has the decoder's block addresses, and while the forward
        runs it keeps a limited number of a request's WRITEs in flight. These
        counts show how much of the push overlapped the forward.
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
                    # Only the decoder workers that take this request's KV send
                    # layers back; with TP the others never do, and counting them
                    # would read every layer as unsent.
                    receiving = [destination for destination in destinations if destination.required_layers]
                    computed = len(state.available_layers)
                    sent = min((len(destination.sent_tokens) for destination in receiving), default=0)
                    flying = max((len(destination.pending_layers) for destination in receiving), default=0)
                    known = all(
                        destination.metadata_future is None or destination.metadata_future.done()
                        for destination in destinations
                    )
                    logger.info(
                        "AscendTimedMultiConnector: push progress at the end of the forward: request %s has %d layers "
                        "computed, %d sent, up to %d being sent, at least %d not sent yet; "
                        "the decoder's block addresses %s (%d of %d decoder workers take this request's KV)",
                        request_id,
                        computed,
                        sent,
                        flying,
                        max(computed - sent - flying, 0),
                        "are known" if known else "are not known yet",
                        len(receiving),
                        len(destinations),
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
