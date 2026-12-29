# SPDX-License-Identifier: Apache-2.0
"""Combine the KV pool and the layerwise push for one decode request.

Configure this connector like ``MultiConnector``, with an
``AscendStoreConnector`` child and a push child: ``MooncakePushConnector``,
or ``MooncakeConnectorV2`` with ``use_layerwise``. On the prefiller it
behaves exactly like ``MultiConnector``. On the decoder, a request takes
from the KV pool the prefix it finds there, and the prefiller pushes only
the rest of the prompt, layer by layer, into the remaining blocks.

The layerwise proxy sends the request to the decoder first, so the pool
part is loaded while the prefiller is still computing. The decoder then
reports the pool part and the rest of the prompt as provided from outside,
and publishes its blocks for the rest through the proxy's metaserver; the
prefiller writes those tokens into the published blocks once it computes
them. The push starts at the token the pool part ends at: the decoder
tells the prefiller how many tokens it already holds, and both sides index
their blocks by the token's position in the prompt.

Each request leaves one line with the time it reached each point of its
path, on the prefiller and on the decoder: the lookup, the allocation,
and on the decoder the arrival of the KV and the first step. A prefiller's
worker hands a step's output back only once the push of that step is over,
so the last point of a prefiller's line is the end of the computing and of
the pushing together. A worker also says how long a step's
``start_load_kv`` and ``wait_for_save`` kept it: the first is how long the
KV pool child read synchronously, the second how long the push waited.
A prefiller's line ends with the store of the request into the KV pool,
which the pool does in a thread of the worker after the request has
finished: how long after the store was queued the request was in the
pool, how long the store itself took, and how much of that was spent
waiting behind the stores of other requests.
"""

from __future__ import annotations

# Standard
import time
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
    plan_kv_sources,
)

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorRole,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiKVConnectorMetadata,
    )
    from vllm.v1.core.kv_cache_manager import KVCacheBlocks
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.kv_cache_interface import KVCacheConfig
    from vllm.v1.request import Request

POOL_CONNECTOR_NAMES = ("AscendStoreConnector", "MooncakeConnectorStoreV1")
# How long a prefiller's line waits for the pool to report the store of its
# request, in seconds. A store waits at most 60 seconds in Mooncake; one
# that is not reported by then had nothing to store or is stuck.
STORE_REPORT_WAIT = 90.0
PUSH_CONNECTOR_NAME = "MooncakePushConnector"
# MooncakeConnectorV2 selects pull or push from its extra config; only the
# push selection fits here. The pull selection leaves the request to the
# parent, whose first-hit-wins rule would recompute the pool part.
PUSH_SELECTOR_NAME = "MooncakeConnectorV2"


class AscendMPPDMultiConnector(AscendMultiConnector):
    """A MultiConnector whose decode requests use both the KV pool and the layerwise push.

    vLLM's MultiConnector gives a request to the first child that reports a
    hit, and that child handles the whole prompt. With the KV pool first, a
    request whose prefix is in the pool never asks the prefiller for the
    rest and recomputes it. With the push child first, the pool is ignored
    and the prefiller sends the whole prompt.

    This connector asks the KV pool first. It then reports the pool part
    and the rest of the prompt as provided from outside, so vLLM allocates
    blocks for the whole prompt and keeps the request waiting. The pool
    child loads its part right away, while the prefiller is still
    computing. The push child is told that the decoder already holds the
    pool part, and publishes the decoder's blocks for the rest; the
    prefiller writes into them layer by layer, and the request runs once
    the push reports that it is done.
    """

    # The push child records the request's whole block list, and the pool
    # part is read into the first blocks of that list, so the engine has to
    # hand update_state_after_alloc the full set.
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
        self._transfer = _push_child(children, vllm_config)
        # request id -> how its prompt is split, from the lookup to the allocation.
        self._plans: dict[str, KVSourcePlan] = {}
        # request id -> when this engine reached each point of its path.
        self._timelines: dict[str, RequestTimeline] = {}
        self._block_size = vllm_config.cache_config.block_size
        # The KV cache groups whose blocks the pool and the push fill.
        self._transfer_group_ids: tuple[int, ...] = tuple(kv_cache_config.transfer_group_ids)
        self._merges = self._can_merge(vllm_config, kv_cache_config)

    def _can_merge(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> bool:
        """Whether both children can serve one request at the same time."""
        if self._pool is None or self._transfer is None:
            logger.info(
                "AscendMPPDMultiConnector needs an AscendStoreConnector child and a push child "
                "(MooncakePushConnector, or MooncakeConnectorV2 with use_layerwise). "
                "It behaves as MultiConnector."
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

        kv_role = vllm_config.kv_transfer_config.kv_role
        if kv_role == "kv_consumer" and not extra_config.get("enable_lookup", False):
            logger.warning(
                "The decoder does not look up the KV pool. Set enable_lookup to true "
                "on the AscendStoreConnector child, or every request pushes its whole "
                "prompt from the prefiller."
            )
        return True

    def _merges_request(self, request: Request) -> bool:
        """Whether the request's prompt is split between both children.

        Only requests of the layerwise push path qualify: the proxy sends
        them to the decoder first, so their ``kv_transfer_params`` carry a
        metaserver endpoint besides ``do_remote_prefill``. The prefiller's
        requests carry ``do_remote_decode`` and take the parent's path.
        """
        params = request.kv_transfer_params
        return (
            self._merges
            and bool(params)
            and bool(params.get("do_remote_prefill"))
            and bool(params.get("metaserver"))
            and bool(request.prompt_token_ids)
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
        # The push path itself logs nothing unless it fails, so say here how
        # the prompt was split.
        logger.info(
            "AscendMPPDMultiConnector: request %s takes %d tokens from the KV pool and %d from the push, "
            "which starts at token %d",
            request.request_id,
            plan.pool_tokens,
            plan.transfer_tokens,
            plan.transfer_start,
        )

        assert self._transfer is not None
        # The push child notes how many tokens the decoder already holds, and
        # the prefiller writes from that token on, in whole blocks. It is told
        # where the pushed part starts, not where the pool part ends: the
        # pushed part starts on a block boundary, so this number and the
        # tokens the push is asked for add up to the length of the prompt.
        # The prefiller announces that it is done once it has written that
        # many tokens, which it can only do when the two add up to the
        # prompt's length: a pool part that ends inside a block would ask for
        # more tokens than the prefiller computes. The tokens of that block
        # are then written by the pool and by the push alike.
        self._transfer.get_num_new_matched_tokens(request, plan.transfer_start)
        return plan.external_tokens, plan.loads_async

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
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
        # The pool reads its part into the request's first blocks right away.
        self._pool.update_state_after_alloc(
            request,
            blocks if plan.pool_tokens > 0 else blocks.new_empty(),
            plan.pool_tokens,
        )

        # The push child takes the same blocks, unfiltered: it records the
        # request's whole block list and indexes it by token position, so
        # the blocks behind the pool part are the ones the prefiller writes.
        self._transfer.update_state_after_alloc(
            request,
            blocks,
            plan.transfer_tokens,
        )

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        """The KV cache groups whose blocks come from outside for a request.

        vLLM asks this while it allocates the blocks of a request that waits
        for KV, and leaves the blocks of these groups unzeroed. The parent
        asks the child that claimed the request in its
        get_num_new_matched_tokens, which a merged request bypasses. The pool
        and the push fill every group of a merged request, as a plain transfer
        does, so every group that takes part in transfers is returned.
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

        A request the layerwise proxy sends carries ``do_remote_prefill`` and
        is a decoder's; every other request is a prefiller's.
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
        # The push child hands its work to threads of its own, so starting
        # it first lets the pool load move data at the same time. A pool
        # child that loads synchronously returns once its read is over, so
        # the time each child takes says how long the worker was kept.
        started = time.perf_counter()
        kept: list[str] = []
        for index, connector in enumerate(self._connectors_in_load_order()):
            connector.start_load_kv(forward_context, **kwargs)
            ended = time.perf_counter()
            if ended - started >= 0.001:
                kept.append(f"{self._child_name(connector, index)} {round((ended - started) * 1000)} ms")
            started = ended
        if kept:
            logger.info("AscendMPPDMultiConnector: start_load_kv kept the worker for %s", ", ".join(kept))

    def wait_for_save(self) -> None:
        self._log_push_progress()
        # A prefiller's worker hands a step's output back only once the push
        # of that step is over, so this is how long the push kept the worker
        # after the forward.
        started = time.perf_counter()
        super().wait_for_save()
        kept = time.perf_counter() - started
        if kept >= 0.001:
            logger.info("AscendMPPDMultiConnector: wait_for_save kept the worker for %d ms", round(kept * 1000))

    def _log_push_progress(self) -> None:
        """Say how far the push of each prefilling request has got when a forward ends.

        The push child sends a layer once it is computed, but it sends nothing
        before it has the decoder's block addresses, and it holds the layers
        computed afterwards until the sends in flight are over. A push that is
        still long for a small prompt is therefore one that did not overlap
        the forward, and these counts show whether that happened.
        """
        try:
            worker = self._transfer.connector_worker
            states, prefilling = worker._reqs_send_state, worker._prefilling_request_ids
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
                    "AscendMPPDMultiConnector: push progress at the end of the forward: "
                    "request %s has %d layers computed, "
                    "%d sent, up to %d being sent, at least %d not sent yet; the decoder's block addresses %s",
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
            logger.info("AscendMPPDMultiConnector: handle_preemptions kept the worker for %d ms", round(kept * 1000))

    def _child_name(self, connector: Any, index: int) -> str:
        if connector is getattr(self, "_transfer", None):
            return "the push child"
        if connector is getattr(self, "_pool", None):
            return "the KV pool child"
        return f"child {index}"

    def _connectors_in_load_order(self) -> list:
        """The children in the order this connector calls their start_load_kv."""
        if self._transfer is None:
            return list(self._connectors)
        return [self._transfer] + [c for c in self._connectors if c is not self._transfer]


def _children_by_name(vllm_config: VllmConfig, connectors: list) -> dict[str, Any]:
    """The child connectors, keyed by the connector name they were configured with."""
    configured = _configured_connectors(vllm_config)
    # Child i is built from entry i of the "connectors" list.
    return {
        entry.get("kv_connector"): connectors[index]
        for index, entry in enumerate(configured)
        if index < len(connectors)
    }


def _configured_connectors(vllm_config: VllmConfig) -> list[dict[str, Any]]:
    """The entries of the "connectors" list in the connector's extra config."""
    return vllm_config.kv_transfer_config.kv_connector_extra_config.get("connectors", [])


def _first_child(children: dict[str, Any], names: tuple[str, ...]) -> Any:
    """The first child configured under one of the names, or None."""
    for name in names:
        if name in children:
            return children[name]
    return None


def _push_child(children: dict[str, Any], vllm_config: VllmConfig) -> Any:
    """The child that pushes the prompt's missing part, or None.

    ``MooncakeConnectorV2`` selects its mode from ``use_layerwise`` in its
    extra config, and the parent resolves the entry to the matching class
    before creating the child, so the configured name alone is not enough.
    """
    if PUSH_CONNECTOR_NAME in children:
        return children[PUSH_CONNECTOR_NAME]
    for entry in _configured_connectors(vllm_config):
        if entry.get("kv_connector") == PUSH_SELECTOR_NAME and entry.get("kv_connector_extra_config", {}).get(
            "use_layerwise", False
        ):
            return children[PUSH_SELECTOR_NAME]
    return None


def _is_full_attention(kv_cache_spec: Any) -> bool:
    """Whether a KV cache group's spec is plain full attention for every layer.

    Compressed attention is left out: the KV pool counts its hits in units
    that differ from the block size the push child works with.
    """
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        specs = list(kv_cache_spec.kv_cache_specs.values())
    else:
        specs = [kv_cache_spec]
    return all(isinstance(spec, FullAttentionSpec) and getattr(spec, "compress_ratio", 1) == 1 for spec in specs)


def _pool_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    """The extra config of the KV pool child, or an empty dict when there is none."""
    for entry in _configured_connectors(vllm_config):
        if entry.get("kv_connector") in POOL_CONNECTOR_NAMES:
            return entry.get("kv_connector_extra_config", {})
    return {}
