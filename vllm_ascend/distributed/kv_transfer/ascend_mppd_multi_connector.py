# SPDX-License-Identifier: Apache-2.0
"""Combine the KV pool and the PD transfer for one decode request.

Configure this connector like ``MultiConnector``, with an
``AscendStoreConnector`` child and a transfer child: a push child
(``MooncakePushConnector``, or ``MooncakeConnectorV2`` with ``use_layerwise``)
or a pull child (``MooncakeConnectorV1``, or ``MooncakeConnectorV2`` without
``use_layerwise``). On the prefiller it behaves exactly like
``MultiConnector``. On the decoder, a request takes from the KV pool the
prefix it finds there and moves only the rest of the prompt from the
prefiller.

The layerwise proxy sends the request to the decoder first, so the pool
part is looked up while the prefiller is still computing. The decoder then
reports the pool part and the rest of the prompt as provided from outside,
and publishes its blocks for the rest through the proxy's metaserver; the
prefiller writes those tokens into the published blocks once it computes
them, layer by layer. With a pull child the prefiller instead finishes the
request and the decoder pulls the rest from the prefiller's published
blocks; the pull still only carries the tokens the pool does not cover.
The transfer starts at the token the pool part ends at: the decoder tells
the prefiller how many tokens it already holds, and both sides index their
blocks by the token's position in the prompt.

Each request leaves one line with the time it reached each point of its
path, on the prefiller and on the decoder: the lookup, the allocation,
and on the decoder the arrival of the KV and the first step. A prefiller's
worker hands a step's output back only once the push of that step is over,
so the last point of a prefiller's line is the end of the computing and of
the pushing together. A worker also says how long a step's
``start_load_kv`` and ``wait_for_save`` kept it: the first is how long the
KV pool child read synchronously, the second how long the transfer waited.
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
    TailBlocksView,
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
PUSH_CONNECTOR_NAME = "MooncakePushConnector"
PULL_CONNECTOR_NAME = "MooncakeConnectorV1"
# MooncakeConnectorV2 selects pull or push from its extra config. The push
# selection is the layerwise push; the pull selection pulls the blocks the
# KV pool does not cover.
PUSH_SELECTOR_NAME = "MooncakeConnectorV2"
PULL_SELECTOR_NAME = "MooncakeConnectorV2"


class AscendMPPDMultiConnector(AscendMultiConnector):
    """A MultiConnector whose decode requests use both the KV pool and the PD transfer.

    vLLM's MultiConnector gives a request to the first child that reports a
    hit. With the KV pool first, a request whose prefix is in the pool never
    asks the prefiller for the rest and recomputes it. With the transfer
    child first, the pool is ignored and the prefiller moves the whole
    prompt.

    This connector asks the KV pool first. It then reports the pool part and
    the rest of the prompt as provided from outside, so vLLM allocates
    blocks for the whole prompt and keeps the request waiting. The pool
    child loads its part right away. The transfer child is told that the
    decoder already holds the pool part, so it moves only the rest: the
    push child publishes the decoder's blocks for the rest and the
    prefiller writes into them layer by layer; the pull child pulls the
    rest from the prefiller's published blocks. The request runs once the
    transfer reports that it is done.
    """

    # The transfer child records the request's whole block list (the pull
    # child's worker pairs the blocks by position), and the pool part is
    # read into the first blocks of that list, so the engine has to hand
    # update_state_after_alloc the full set.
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
        self._transfer, self._transfer_is_pull = _transfer_child(children, vllm_config)
        # request id -> how its prompt is split, from the lookup to the allocation.
        self._plans: dict[str, KVSourcePlan] = {}
        # request id -> when this engine reached each point of its path.
        self._timelines: dict[str, RequestTimeline] = {}
        self._block_size = vllm_config.cache_config.block_size
        # The KV cache groups whose blocks the pool and the transfer fill.
        self._transfer_group_ids: tuple[int, ...] = tuple(kv_cache_config.transfer_group_ids)
        self._merges = self._can_merge(vllm_config, kv_cache_config)

    def _can_merge(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> bool:
        """Whether both children can serve one request at the same time."""
        if self._pool is None or self._transfer is None:
            logger.info(
                "AscendMPPDMultiConnector needs an AscendStoreConnector child and a transfer child "
                "(a push child: MooncakePushConnector or MooncakeConnectorV2 with use_layerwise; a pull "
                "child: MooncakeConnectorV1 or MooncakeConnectorV2 without use_layerwise). "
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
                "on the AscendStoreConnector child, or every request moves its whole "
                "prompt from the prefiller."
            )
        return True

    def _merges_request(self, request: Request) -> bool:
        """Whether the request's prompt is split between both children.

        Only requests of the transfer path qualify. A request of the
        layerwise push path carries ``kv_transfer_params`` with a metaserver
        endpoint besides ``do_remote_prefill``; a request of the pull path
        carries the prefiller's block parameters instead. The prefiller's
        own requests carry ``do_remote_decode`` and take the parent's path.
        """
        params = request.kv_transfer_params
        if not (self._merges and params and bool(request.prompt_token_ids)):
            return False
        if not params.get("do_remote_prefill"):
            return False
        if self._transfer_is_pull:
            return bool(params.get("remote_block_ids"))
        return bool(params.get("metaserver"))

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
        # The transfer path itself logs nothing unless it fails, so say here
        # how the prompt was split.
        logger.info(
            "AscendMPPDMultiConnector: request %s takes %d tokens from the KV pool and %d from the %s, "
            "which starts at token %d",
            request.request_id,
            plan.pool_tokens,
            plan.transfer_tokens,
            "pull" if self._transfer_is_pull else "push",
            plan.transfer_start,
        )

        assert self._transfer is not None
        # The transfer child notes how many tokens the decoder already holds,
        # and the prefiller moves the tokens from that position on, in whole
        # blocks. It is told where the moved part starts, not where the pool
        # part ends: the moved part starts on a block boundary, so this
        # number and the tokens the transfer moves add up to the length of
        # the prompt. The prefiller announces that it is done once it has
        # moved that many tokens, which it can only do when the two add up
        # to the prompt's length: a pool part that ends inside a block would
        # ask for more tokens than the prefiller computes. The tokens of
        # that block are then covered by the pool and by the transfer alike.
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
        # The pull child is given the blocks behind the pool part only: its
        # scheduler takes the unhashed blocks of what it is given, and its
        # worker pairs them with the prefiller's blocks from the token the
        # pool part ends at. When the pool part ends inside a block, the
        # pull takes that whole block, which the view leaves in.
        if self._transfer_is_pull:
            transfer_blocks = TailBlocksView(blocks, plan.transfer_start // self._block_size)
        else:
            transfer_blocks = blocks
        self._transfer.update_state_after_alloc(
            request,
            transfer_blocks,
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

        A request the proxy sends to the decoder first carries
        ``do_remote_prefill`` and is a decoder's; every other request is a
        prefiller's.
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

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        # The transfer child hands its work to threads of its own, so
        # starting it first lets the pool load move data at the same time. A
        # pool child that loads synchronously returns once its read is over,
        # so the time each child takes says how long the worker was kept.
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

        The push child sends a layer once it is computed, but it sends
        nothing before it has the decoder's block addresses, and it holds
        the layers computed afterwards until the sends in flight are over. A
        push that is still long for a small prompt is therefore one that did
        not overlap the forward, and these counts show whether that
        happened. The pull child has no such state; nothing is logged.
        """
        try:
            worker = self._transfer.connector_worker
            states = getattr(worker, "_reqs_send_state", None)
            prefilling = getattr(worker, "_prefilling_request_ids", None)
            if not states or not prefilling:
                return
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
            return "the transfer child" if self._transfer_is_pull else "the push child"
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


def _transfer_child(children: dict[str, Any], vllm_config: VllmConfig) -> tuple[Any, bool]:
    """The child that moves the decoder's missing KV, and whether it pulls.

    A push child takes priority: ``MooncakePushConnector``, or
    ``MooncakeConnectorV2`` with ``use_layerwise``. Otherwise a pull child:
    ``MooncakeConnectorV1``, or ``MooncakeConnectorV2`` without
    ``use_layerwise``. ``MooncakeConnectorV2`` resolves its entry to the
    matching class from the extra config, so the configured name alone is
    not enough.
    """
    if PUSH_CONNECTOR_NAME in children:
        return children[PUSH_CONNECTOR_NAME], False
    for entry in _configured_connectors(vllm_config):
        name = entry.get("kv_connector")
        if name not in children:
            continue
        extra = entry.get("kv_connector_extra_config", {})
        if name == PUSH_SELECTOR_NAME and extra.get("use_layerwise", False):
            return children[name], False
        if name == PULL_CONNECTOR_NAME:
            return children[name], True
        if name == PULL_SELECTOR_NAME and not extra.get("use_layerwise", False):
            return children[name], True
    return None, False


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
    for entry in _configured_connectors(vllm_config):
        if entry.get("kv_connector") in POOL_CONNECTOR_NAMES:
            return entry.get("kv_connector_extra_config", {})
    return {}
