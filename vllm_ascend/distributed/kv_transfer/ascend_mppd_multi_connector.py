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
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, UniformTypeKVCacheSpecs

from vllm_ascend.distributed.kv_transfer.ascend_multi_connector import (
    AscendMultiConnector,
)
from vllm_ascend.distributed.kv_transfer.mppd_merge import (
    KVSourcePlan,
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
        self._block_size = vllm_config.cache_config.block_size
        # The KV cache groups whose blocks the pool and the transfer fill.
        self._transfer_group_ids: tuple[int, ...] = tuple(kv_cache_config.transfer_group_ids)
        self._merges = self._can_merge(vllm_config, kv_cache_config)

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
        if not self._merges_request(request):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        assert self._pool is not None
        pool_tokens, _ = self._pool.get_num_new_matched_tokens(request, num_computed_tokens)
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
        return plan.external_tokens, plan.loads_async

    def update_state_after_alloc(self, request: Request, blocks: KVCacheBlocks, num_external_tokens: int):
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
        return super().request_finished_all_groups(request, block_ids)

    ############################################################
    # Worker side methods
    ############################################################

    def start_load_kv(self, forward_context, **kwargs: Any) -> None:
        # The pull runs in a thread of its own. Starting it before the pool
        # load lets both move data at the same time.
        for connector in self._connectors_in_load_order():
            connector.start_load_kv(forward_context, **kwargs)

    def _connectors_in_load_order(self) -> list:
        """The children in the order this connector calls their start_load_kv."""
        if self._transfer is None:
            return list(self._connectors)
        return [self._transfer] + [c for c in self._connectors if c is not self._transfer]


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
