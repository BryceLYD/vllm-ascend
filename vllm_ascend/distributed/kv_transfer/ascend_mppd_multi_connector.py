# SPDX-License-Identifier: Apache-2.0
"""Use the KV pool and the PD transfer together for one decode request.

Configure this connector like ``MultiConnector``, with an
``AscendStoreConnector`` child and a ``MooncakeConnectorV1`` child. On the
prefiller it behaves exactly like ``MultiConnector``. On the decoder, a
request takes from the KV pool the prefix it finds there and pulls only the
rest of the prompt from the prefiller.

A proxy that sends both legs at the same time (``--concurrent``) gets the
decode request to the decoder while the prefiller is still computing: the
pool part is loaded right away, and the pull waits for the prefiller to
finish the request and starts the moment it has.

Each request leaves one line with the time it reached each point of its
path, on the prefiller and on the decoder: the lookup, the allocation, and
on the decoder the arrival of the KV and the first step. A prefiller's line
ends with the store of the request into the KV pool, which the pool does in
a thread of the worker after the request has finished: how long after the
store was queued the request was in the pool, how long the store itself
took, and how much of that was spent waiting behind the stores of other
requests.

The worker also writes one line for each request in each of its steps with
what the step did for it: how many tokens the KV pool child read and how
long that took, and how long the forward took and which tokens of the
request it computed. The decoder's pull child says how long a request
waited for the prefiller and how long its pull took.
"""

from __future__ import annotations

# Standard
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

# First Party
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import (
    AscendMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import (
    KVSourcePlan,
    RequestTimeline,
    TailBlocksView,
    plan_kv_sources,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

POOL_CONNECTOR_NAMES = ("AscendStoreConnector", "MooncakeConnectorStoreV1")
TRANSFER_CONNECTOR_NAMES = ("MooncakeConnectorV1",)
# How long a prefiller's line waits for the pool to report the store of its
# request, in seconds. A store waits at most 60 seconds in Mooncake; one
# that is not reported by then had nothing to store or is stuck.
STORE_REPORT_WAIT = 90.0


@dataclass
class _WorkerStep:
    """What the worker did in one step, until its line is written. Only for the log.

    ``loads`` holds the ids of the requests the KV pool child reads for in
    this step, with the number of tokens filled in once the read is over.
    """

    loads: dict[str, int] = field(default_factory=dict)
    pool_read_ms: float = 0.0
    loaded_at: float | None = None
    forward_ms: float = 0.0


class AscendMPPDMultiConnector(AscendMultiConnector):
    """A MultiConnector whose decode requests use both the KV pool and the PD transfer.

    vLLM's MultiConnector gives a request to the first child that reports a
    hit. With the KV pool first, a request whose prefix is in the pool never
    asks the prefiller for the rest and recomputes it. With the transfer
    first, the pool is ignored and the prefiller sends the whole prompt.

    This connector asks the KV pool first. It then reports the pool part and
    the rest of the prompt as provided from outside, so vLLM allocates blocks
    for the whole prompt and keeps the request waiting. The pool child loads
    its part right away. The transfer child pulls the remaining blocks into
    the rest, and the request runs once the transfer reports that it is done.
    """

    # The pool part and the pulled part together cover the whole prompt, so
    # the blocks a merged request is allocated have to be whole blocks.
    requires_full_blocks_on_update_after_alloc = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        children = _children_by_name(vllm_config, self._connectors)
        self._pool = _first_child(children, POOL_CONNECTOR_NAMES)
        self._transfer = _first_child(children, TRANSFER_CONNECTOR_NAMES)
        # request id -> how its prompt is split, from the lookup to the allocation.
        self._plans: dict[str, KVSourcePlan] = {}
        # request id -> when this engine reached each point of its path.
        self._timelines: dict[str, RequestTimeline] = {}
        self._block_size = vllm_config.cache_config.block_size
        # The KV cache groups whose blocks the pool and the transfer fill.
        self._transfer_group_ids: tuple[int, ...] = tuple(kv_cache_config.transfer_group_ids)
        self._merges = self._can_merge(vllm_config, kv_cache_config)
        # Which side this engine is on, and the step the worker is in now.
        self._side = (
            RequestTimeline.PREFILLER if vllm_config.kv_transfer_config.is_kv_producer else RequestTimeline.DECODER
        )
        self._step: _WorkerStep | None = None
        _log_bytes_per_token(kv_cache_config, vllm_config.parallel_config.tensor_parallel_size)

    def _can_merge(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> bool:
        """Whether both children can serve one request at the same time."""
        if self._pool is None or self._transfer is None:
            logger.info(
                "AscendMPPDMultiConnector needs an AscendStoreConnector child and a "
                "MooncakeConnectorV1 child. It behaves as MultiConnector."
            )
            return False

        groups = kv_cache_config.kv_cache_groups
        if len(groups) != 1 or not _is_full_attention(groups[0].kv_cache_spec):
            logger.info(
                "AscendMPPDMultiConnector supports models with one full-attention KV "
                "cache group. It behaves as MultiConnector."
            )
            return False

        extra_config = _pool_extra_config(vllm_config)
        if extra_config.get("use_layerwise", False) or extra_config.get("load_async", False):
            logger.info(
                "AscendMPPDMultiConnector needs the KV pool child to load synchronously "
                "and as whole blocks. It behaves as MultiConnector."
            )
            return False

        if vllm_config.kv_transfer_config.kv_role == "kv_consumer" and not extra_config.get("enable_lookup", False):
            logger.warning(
                "The decoder does not look up the KV pool. Set enable_lookup to true "
                "on the AscendStoreConnector child, or every request pulls its whole "
                "prompt from the prefiller."
            )
        return True

    def _merges_request(self, request: Request) -> bool:
        """Whether the request's prompt is split between both children."""
        params = request.kv_transfer_params
        return (
            self._merges and bool(params) and bool(params.get("do_remote_prefill")) and bool(request.prompt_token_ids)
        )

    ############################################################
    # Scheduler side methods
    ############################################################

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        timeline = self._timeline(request)
        if not self._merges_request(request):
            try:
                return super().get_num_new_matched_tokens(request, num_computed_tokens)
            finally:
                timeline.mark("lookup", time.time())

        assert self._pool is not None
        pool_tokens, _ = self._pool.get_num_new_matched_tokens(request, num_computed_tokens)
        timeline.mark("lookup", time.time())
        plan = plan_kv_sources(num_computed_tokens, pool_tokens, len(request.prompt_token_ids), self._block_size)
        if plan is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._plans[request.request_id] = plan

        assert self._transfer is not None
        # The transfer connector pairs the decoder's free blocks with the
        # prefiller's blocks that follow the tokens it is told the decoder
        # already holds. Counting the pool part as held makes the pull
        # start at the block the pool part ends in.
        self._transfer.get_num_new_matched_tokens(request, plan.pool_end)
        # The pull itself logs nothing unless it fails, so say here how the
        # prompt was split.
        logger.info(
            "AscendMPPDMultiConnector: request %s takes %d tokens from the KV pool and %d from the pull, "
            "which starts at token %d",
            request.request_id,
            plan.pool_tokens,
            plan.transfer_tokens,
            plan.transfer_start,
        )
        return plan.external_tokens, plan.loads_async

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int):
        timeline = self._timelines.get(request.request_id)
        if timeline is not None:
            timeline.mark("allocated", time.time())
        plan = self._plans.pop(request.request_id, None)
        if plan is None:
            super().update_state_after_alloc(request, blocks, num_external_tokens)
            return

        if num_external_tokens != plan.external_tokens:
            raise RuntimeError(
                f"Request {request.request_id} was allocated {num_external_tokens} external "
                f"tokens, but its plan needs {plan.external_tokens}."
            )

        assert self._pool is not None and self._transfer is not None
        # The pool reads its part into the request's blocks right away.
        self._pool.update_state_after_alloc(
            request,
            blocks if plan.pool_tokens > 0 else blocks.new_empty(),
            plan.pool_tokens,
        )

        # Leave the pool-backed blocks out, so the pulled KV lands in the
        # blocks behind them. When the pool part ends inside a block, the
        # pull takes that whole block, so it is left in the view.
        self._transfer.update_state_after_alloc(
            request,
            TailBlocksView(blocks, plan.pool_tokens // self._block_size),
            plan.transfer_tokens,
        )

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        """The KV cache groups whose blocks come from outside for a request.

        vLLM asks this while it allocates the blocks of a request that waits
        for KV, and leaves the blocks of these groups unzeroed. The parent
        asks the child that claimed the request in its
        get_num_new_matched_tokens, which a merged request bypasses. The
        pool and the transfer fill every group of a merged request, as a
        plain transfer does, so every group that takes part in transfers is
        returned.
        """
        if request.request_id not in self._plans:
            return super().get_loaded_kv_cache_group_ids(request)
        return self._transfer_group_ids

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._plans.pop(request.request_id, None)
        result = super().request_finished_all_groups(request, block_ids)
        # The decoder's line was logged at its first step. A prefiller's
        # line waits for the pool to say when it stored the request; that
        # comes with a later step's output (see _note_stores).
        timeline = self._timelines.get(request.request_id)
        if timeline is not None:
            timeline.mark("finished", time.time())
            if timeline.side == RequestTimeline.DECODER:
                self._timelines.pop(request.request_id, None)
        return result

    def build_connector_meta(self, scheduler_output) -> Any:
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

        A request the proxy sends to the decoder carries ``do_remote_prefill``;
        every other request is a prefiller's.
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
            "AscendMPPDMultiConnector: timings of request %s on the %s: %s",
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
        # The pull child hands its work to threads of its own, so starting it
        # first lets the pool load move data at the same time. A pool child
        # that loads synchronously returns once its read is over, so the time
        # each child takes says how long the worker was kept.
        step = _WorkerStep(loads=self._pool_loads())
        started = time.perf_counter()
        kept: list[str] = []
        for index, connector in enumerate(self._connectors_in_load_order()):
            connector.start_load_kv(forward_context, **kwargs)
            ended = time.perf_counter()
            if ended - started >= 0.001:
                kept.append(f"{self._child_name(connector, index)} {round((ended - started) * 1000)} ms")
            if step.loads and connector is self._pool:
                step.pool_read_ms = (ended - started) * 1000
            started = ended
        step.loaded_at = started
        self._step = step
        if kept:
            logger.info("AscendMPPDMultiConnector: start_load_kv kept the worker for %s", ", ".join(kept))

    def wait_for_save(self) -> None:
        # In the pull mode nothing waits here for a transfer; the pool child
        # only hands its save batch to its store thread. The time is logged
        # all the same, so that runs of the two connectors can be compared.
        step = getattr(self, "_step", None)
        if step is not None and step.loaded_at is not None:
            step.forward_ms = (time.perf_counter() - step.loaded_at) * 1000
        started = time.perf_counter()
        super().wait_for_save()
        ended = time.perf_counter()
        if step is not None:
            self._flush_step()
        if ended - started >= 0.001:
            logger.info(
                "AscendMPPDMultiConnector: wait_for_save kept the worker for %d ms", round((ended - started) * 1000)
            )

    def handle_preemptions(self, kv_connector_metadata: Any) -> None:
        # Every step starts here, and the KV pool child waits in it until its
        # previous save batch is over. This is therefore how long the step
        # waited for the KV pool.
        started = time.perf_counter()
        super().handle_preemptions(kv_connector_metadata)
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendMPPDMultiConnector: handle_preemptions kept the worker for %d ms", round(kept * 1000))

    def _flush_step(self) -> None:
        """Write the line of the step that is over, if there is one."""
        step, self._step = getattr(self, "_step", None), None
        if step is not None:
            self._log_step(step)

    def _log_step(self, step: _WorkerStep) -> None:
        """Say what the step did for each request in it.

        The pool child's metadata names the requests it reads for, how many
        tokens each gets, and which tokens of each request this step computes.
        """
        try:
            reads, computes = self._pool_reads(step)
            side = self._side
            if side != RequestTimeline.PREFILLER:
                # On the decoder the step's forward is a decode step; which
                # tokens a request computes is only said on the prefiller.
                computes = {}
            for req_id in dict.fromkeys(list(computes) + list(reads)):
                read = reads.get(req_id, 0)
                computed = computes.get(req_id)
                if computed is None:
                    logger.info(
                        "AscendMPPDMultiConnector: work of request %s in one step on the %s: "
                        "the KV pool read %d tokens in %d ms; the forward took %d ms",
                        req_id,
                        side,
                        read,
                        round(step.pool_read_ms) if read else 0,
                        round(step.forward_ms),
                    )
                else:
                    logger.info(
                        "AscendMPPDMultiConnector: work of request %s in one step on the %s: "
                        "the KV pool read %d tokens in %d ms; the forward took %d ms, computing tokens %d to %d",
                        req_id,
                        side,
                        read,
                        round(step.pool_read_ms) if read else 0,
                        round(step.forward_ms),
                        computed[0],
                        computed[1],
                    )
        except Exception:  # noqa: BLE001
            # The counts are a courtesy of the children's workers; never let them stop a step.
            return

    def _pool_requests(self) -> list:
        """The requests in the KV pool child's metadata for this step; empty when there is none."""
        pool = self._pool
        if pool is None or not pool.has_connector_metadata():
            return []
        try:
            return list(pool._get_connector_metadata().requests)
        except Exception:  # noqa: BLE001
            return []

    def _pool_loads(self) -> dict[str, int]:
        """The requests the KV pool child reads for in this step, with no token count yet."""
        return {
            request.req_id: 0
            for request in self._pool_requests()
            if request.load_spec is not None and request.load_spec.can_load
        }

    def _pool_reads(self, step: _WorkerStep) -> tuple[dict[str, int], dict[str, tuple[int, int]]]:
        """From the pool child's metadata: how many tokens it read in this step, by request,
        and which tokens of each request this step computes."""
        reads, computes = {}, {}
        for request in self._pool_requests():
            spec = request.load_spec
            if request.req_id in step.loads and spec is not None:
                reads[request.req_id] = spec.token_len or spec.kvpool_cached_tokens
            start = int(getattr(request, "computed_prefix_tokens", 0) or 0)
            end = int(getattr(request, "target_token_len", 0) or 0)
            if end > start:
                computes[request.req_id] = (start, end)
        return reads, computes

    def _child_name(self, connector: Any, index: int) -> str:
        if connector is getattr(self, "_transfer", None):
            return "the pull child"
        if connector is getattr(self, "_pool", None):
            return "the KV pool child"
        return f"child {index}"

    def _connectors_in_load_order(self) -> list:
        """The children in the order this connector calls their start_load_kv."""
        if self._transfer is None:
            return list(self._connectors)
        return [self._transfer] + [c for c in self._connectors if c is not self._transfer]


def _log_bytes_per_token(kv_cache_config: Any, tp_size: int) -> None:
    """Say once how large the KV of one token is here, so tokens can be turned into bytes."""
    try:
        spec = kv_cache_config.kv_cache_groups[0].kv_cache_spec
        per_block, block_size = int(spec.page_size_bytes), int(spec.block_size)
        if per_block > 0 and block_size > 0 and tp_size > 0:
            logger.info(
                "AscendMPPDMultiConnector: one block of %d tokens of KV is %d bytes on each of the %d TP ranks here, "
                "%d bytes per token on all ranks together",
                block_size,
                per_block,
                tp_size,
                per_block // block_size * tp_size,
            )
    except Exception:  # noqa: BLE001
        return


def _children_by_name(vllm_config: VllmConfig, connectors: list) -> dict[str, Any]:
    """The child connectors, keyed by the connector name they were configured with."""
    configured = vllm_config.kv_transfer_config.kv_connector_extra_config.get("connectors", [])
    # Child i is built from entry i of the "connectors" list.
    return {
        entry.get("kv_connector"): connectors[index]
        for index, entry in enumerate(configured)
        if index < len(connectors)
    }


def _first_child(children: dict[str, Any], names: tuple[str, ...]) -> Any:
    """The first child configured under one of the names, or None."""
    for name in names:
        if name in children:
            return children[name]
    return None


def _is_full_attention(kv_cache_spec: Any) -> bool:
    """Whether a KV cache group's spec is plain full attention for every layer.

    Compressed attention is left out: the KV pool counts its hits in units
    that differ from the block size the transfer connector works with.
    """
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = list(kv_cache_spec.kv_cache_specs.values())
    else:
        specs = [kv_cache_spec]
    return all(isinstance(spec, FullAttentionSpec) and getattr(spec, "compress_ratio", 1) == 1 for spec in specs)


def _pool_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    """The extra config of the KV pool child, or an empty dict when there is none."""
    configured = vllm_config.kv_transfer_config.kv_connector_extra_config.get("connectors", [])
    for entry in configured:
        if entry.get("kv_connector") in POOL_CONNECTOR_NAMES:
            return entry.get("kv_connector_extra_config", {})
    return {}
