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
"""

from __future__ import annotations

# Third Party
from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

# First Party
from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import (
    AscendMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import (
    KVSourcePlan,
    plan_kv_sources,
)
from vllm_ascend.distributed.kv_transfer.mppd_register import (
    uncovered_parts,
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
        self._block_size = vllm_config.cache_config.block_size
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
        if not self._merges_request(request):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        assert self._pool is not None
        pool_tokens, _ = self._pool.get_num_new_matched_tokens(request, num_computed_tokens)
        plan = plan_kv_sources(num_computed_tokens, pool_tokens, len(request.prompt_token_ids), self._block_size)
        if plan is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._plans[request.request_id] = plan

        assert self._transfer is not None
        # The push child notes how many tokens the decoder already holds:
        # the pool part, and the prefix cache before it. The prefiller
        # starts writing at that token, and pairs its blocks with the
        # decoder's by the token's position in the prompt.
        self._transfer.get_num_new_matched_tokens(request, plan.pool_end)
        return plan.external_tokens, plan.loads_async

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int) -> None:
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

    def request_finished_all_groups(
        self,
        request: Request,
        block_ids: tuple[list[int], ...],
    ) -> tuple[bool, dict[str, Any] | None]:
        self._plans.pop(request.request_id, None)
        return super().request_finished_all_groups(request, block_ids)

    ############################################################
    # Worker side methods
    ############################################################

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        # The push child hands its work to threads of its own, so starting
        # it first lets the pool load move data at the same time.
        for connector in self._connectors_in_load_order():
            connector.start_load_kv(forward_context, **kwargs)

    def _connectors_in_load_order(self) -> list:
        """The children in the order this connector calls their start_load_kv."""
        if self._transfer is None:
            return list(self._connectors)
        return [self._transfer] + [c for c in self._connectors if c is not self._transfer]

    def register_kv_caches(self, kv_caches: dict[str, Any]) -> None:
        # Both children register the KV cache memory with the same transfer
        # engine. The push child goes first; see _register_pool_caches for
        # what happens to the pool's registration.
        if self._pool is None or self._transfer is None:
            super().register_kv_caches(kv_caches)
            return
        for connector in self._connectors_in_load_order():
            if connector is self._pool:
                _register_pool_caches(connector, kv_caches)
            else:
                connector.register_kv_caches(kv_caches)


def _register_pool_caches(pool: Any, kv_caches: dict[str, Any]) -> None:
    """Let the KV pool register the KV caches, minus what is registered already.

    The push child has registered the KV cache memory by the time this runs,
    with the ranges it computed from the configured tensors. The pool computes
    its own ranges from the tensors' addresses, and they need not be the same.
    The transfer engine rejects a range that overlaps a registered one without
    being identical. While the pool registers, the engine's register call is
    therefore replaced by one that registers only the parts that no registered
    range covers: a part inside a registered range needs no registration of
    its own.
    """
    from vllm_ascend.distributed.kv_transfer.utils.mooncake_transfer_engine import global_te

    register_buffer = global_te.register_buffer

    def register_uncovered(ptrs, sizes):
        new_ptrs: list[int] = []
        new_sizes: list[int] = []
        for ptr, size in zip(ptrs, sizes):
            for start, end in uncovered_parts(int(ptr), int(size), global_te.registered_buffers):
                new_ptrs.append(start)
                new_sizes.append(end - start)
        if new_ptrs:
            register_buffer(new_ptrs, new_sizes)

    global_te.register_buffer = register_uncovered
    try:
        pool.register_kv_caches(kv_caches)
    finally:
        global_te.register_buffer = register_buffer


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
