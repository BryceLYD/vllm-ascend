# SPDX-License-Identifier: Apache-2.0
"""Combine the KV pool and the transfer from the prefiller for one decode request.

Configure this connector like ``MultiConnector``, with an
``AscendStoreConnector`` child and a transfer child. The transfer child is
``MooncakePushConnector``, or ``MooncakeConnectorV2`` with ``use_layerwise``,
with which the prefiller writes into the decoder's blocks; or
``MooncakeConnectorV1``, with which the decoder reads the prefiller's blocks.
On the prefiller this connector behaves exactly like ``MultiConnector``. On
the decoder, a request takes from the KV pool the prefix it finds there, and
gets only the rest of the prompt from the prefiller.

With the push child, the layerwise proxy sends the request to the decoder
first, so the pool part is loaded while the prefiller is still computing. The
decoder reports the pool part and the rest of the prompt as provided from
outside, and publishes its blocks for the rest through the proxy's
metaserver. The push starts at the block boundary where the pool part ends.

With the pull child, the sequential proxy sends the request to the decoder
once the prefiller has finished it, together with the prefiller's blocks. The
pool-backed blocks are left out of the blocks the pull child is given, so the
pulled KV lands in the blocks behind them.

Models with layers that keep a state instead of a KV per token, such as the
linear-attention layers of a hybrid model, are supported when the model has
one full-attention KV cache group. The decoder then computes the last prompt
token itself, on top of the state the prefiller transfers, and the KV that
comes from outside ends one token before the end of the prompt.
"""

from __future__ import annotations

# Third Party
from typing import TYPE_CHECKING, Any

from vllm.logger import logger
from vllm.v1.kv_cache_interface import FullAttentionSpec, MambaSpec, UniformTypeKVCacheSpecs

# First Party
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
PUSH_CONNECTOR_NAME = "MooncakePushConnector"
# MooncakeConnectorV2 selects pull or push from its extra config; only the
# push selection fits here. Its pull selection leaves the request to the
# parent, whose first-hit-wins rule would recompute the pool part.
PUSH_SELECTOR_NAME = "MooncakeConnectorV2"
# The connector the decoder pulls with.
PULL_CONNECTOR_NAME = "MooncakeConnectorV1"


class AscendMPPDMultiConnector(AscendMultiConnector):
    """A MultiConnector whose decode requests use both the KV pool and the transfer.

    vLLM's MultiConnector gives a request to the first child that reports a
    hit, and that child handles the whole prompt. With the KV pool first, a
    request whose prefix is in the pool never asks the prefiller for the
    rest and recomputes it. With the transfer child first, the pool is
    ignored and the prefiller sends the whole prompt.

    This connector asks the KV pool first. It then reports the pool part
    and the rest of the prompt as provided from outside, so vLLM allocates
    blocks for the whole prompt and keeps the request waiting. The pool
    child loads its part, and the transfer child gets the rest from the
    prefiller; the request runs once the transfer reports that it is done.
    """

    # The pool reads its part into the first blocks of the request's block
    # list, and the push child records the whole list, so the engine has to
    # hand update_state_after_alloc the full set.
    requires_full_blocks_on_update_after_alloc = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        role: KVConnectorRole,
        kv_cache_config: KVCacheConfig,
    ) -> None:
        super().__init__(vllm_config, role, kv_cache_config)
        self._find_children(vllm_config)
        # request id -> how its prompt is split, from the lookup to the allocation.
        self._plans: dict[str, KVSourcePlan] = {}
        self._block_size = vllm_config.cache_config.block_size
        # The KV cache groups whose blocks the pool and the transfer fill.
        self._transfer_group_ids: tuple[int, ...] = tuple(kv_cache_config.transfer_group_ids)
        # The one KV cache group that holds a KV per token. The other groups,
        # if there are any, keep a state.
        self._attention_group_ids: tuple[int, ...] = ()
        # Whether the model has groups that keep a state instead of a KV per
        # token, as the linear-attention layers of a hybrid model do.
        self._stateful = False
        self._merges = self._can_merge(vllm_config, kv_cache_config)

    def _find_children(self, vllm_config: VllmConfig) -> None:
        """Find the KV pool child and the transfer child among the children."""
        children = _children_by_name(vllm_config, self._connectors)
        self._pool = _first_child(children, POOL_CONNECTOR_NAMES)
        self._transfer = _push_child(children, vllm_config)
        # Whether the decoder reads the prefiller's blocks itself, instead of
        # the prefiller writing into the decoder's.
        self._transfer_pulls = False
        if self._transfer is None and PULL_CONNECTOR_NAME in children:
            self._transfer = children[PULL_CONNECTOR_NAME]
            self._transfer_pulls = True

    def _can_merge(self, vllm_config: VllmConfig, kv_cache_config: KVCacheConfig) -> bool:
        """Whether both children can serve one request at the same time."""
        if self._pool is None or self._transfer is None:
            logger.info(
                "AscendMPPDMultiConnector needs an AscendStoreConnector child and a transfer child "
                "(MooncakePushConnector, MooncakeConnectorV2 with use_layerwise, or MooncakeConnectorV1). "
                "It behaves as MultiConnector."
            )
            return False

        attention_groups, state_groups, other_groups = _split_kv_cache_groups(kv_cache_config.kv_cache_groups)
        if len(attention_groups) != 1 or other_groups:
            logger.info(
                "AscendMPPDMultiConnector supports models with one full-attention KV cache group, "
                "besides groups that keep a state. It behaves as MultiConnector."
            )
            return False
        self._attention_group_ids = (attention_groups[0],)
        self._stateful = bool(state_groups)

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
                "on the AscendStoreConnector child, or every request gets its whole "
                "prompt from the prefiller."
            )
        return True

    def _merges_request(self, request: Request) -> bool:
        """Whether the request's prompt is split between both children.

        Only the decoder's requests qualify. They carry ``do_remote_prefill``,
        and what tells the transfer child where the prefiller's blocks are.
        With the push child that is a metaserver endpoint: the layerwise
        proxy sends the request to the decoder first. With the pull child
        that is the prefiller's block ids: the sequential proxy sends the
        request to the decoder once the prefiller has finished it. The
        prefiller's own requests carry ``do_remote_decode`` and take the
        parent's path.
        """
        params = request.kv_transfer_params
        if not self._merges or not params or not request.prompt_token_ids:
            return False
        if not params.get("do_remote_prefill"):
            return False
        if self._transfer_pulls:
            return bool(params.get("remote_block_ids"))
        return bool(params.get("metaserver"))

    ############################################################
    # Scheduler side methods
    ############################################################

    def get_num_new_matched_tokens(self, request: Request, num_computed_tokens: int) -> tuple[int | None, bool]:
        if not self._merges_request(request):
            return super().get_num_new_matched_tokens(request, num_computed_tokens)

        assert self._pool is not None
        pool_tokens, _ = self._pool.get_num_new_matched_tokens(request, num_computed_tokens)
        plan = plan_kv_sources(
            num_computed_tokens,
            pool_tokens,
            len(request.prompt_token_ids),
            self._block_size,
            leave_last_token=self._stateful,
        )
        if plan is None:
            return super().get_num_new_matched_tokens(request, num_computed_tokens)
        self._plans[request.request_id] = plan
        # The transfer path itself logs nothing unless it fails, so say here
        # how the prompt was split.
        logger.info(
            "AscendMPPDMultiConnector: request %s takes %d tokens from the KV pool and %d from the %s, "
            "which starts at token %d%s",
            request.request_id,
            plan.pool_tokens,
            plan.transfer_tokens,
            "pull" if self._transfer_pulls else "push",
            plan.transfer_start,
            ", and computes the last prompt token itself" if plan.leave_last_token else "",
        )

        assert self._transfer is not None
        if self._transfer_pulls:
            # The pull connector pairs the decoder's free blocks with the
            # prefiller's blocks that follow the tokens it is told the
            # decoder already holds. Telling it where the pool part ends
            # makes the pull start in the block the pool part ends in.
            self._transfer.get_num_new_matched_tokens(request, plan.pool_end)
            return plan.external_tokens, plan.loads_async

        # The push child notes how many tokens the decoder already holds, and
        # the prefiller writes from that token on, in whole blocks. It is told
        # where the pushed part starts, not where the pool part ends: the
        # pushed part starts on a block boundary, so this number and the
        # tokens the push is asked for add up to the part provided from
        # outside. The prefiller announces that it is done once it has
        # written that many tokens, which it can only do when the two add up:
        # a pool part that ends inside a block would ask for more tokens than
        # the prefiller computes. The tokens of that block are then written
        # by the pool and by the push alike.
        self._transfer.get_num_new_matched_tokens(request, plan.transfer_start)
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

        if self._transfer_pulls:
            # Leave the pool-backed blocks out, so the pulled KV lands in the
            # blocks behind them. When the pool part ends inside a block, the
            # pull takes that whole block, so it is left in the view. The
            # blocks of the groups that keep a state stay in the view too:
            # the prefiller's state is pulled into the request's one block of
            # such a group.
            blocks_for_transfer = TailBlocksView(
                blocks,
                plan.pool_tokens // self._block_size,
                skip_in=self._attention_group_ids,
            )
        else:
            # The push child takes the same blocks, unfiltered: it records the
            # request's whole block list and indexes it by token position, so
            # the blocks behind the pool part are the ones the prefiller
            # writes.
            blocks_for_transfer = blocks
        self._transfer.update_state_after_alloc(
            request,
            blocks_for_transfer,
            plan.transfer_tokens,
        )

    def get_loaded_kv_cache_group_ids(self, request: Request) -> tuple[int, ...]:
        """The KV cache groups whose blocks come from outside for a request.

        vLLM asks this while it allocates the blocks of a request that waits
        for KV, and leaves the blocks of these groups unzeroed. The parent
        asks the child that claimed the request in its
        get_num_new_matched_tokens, which a merged request bypasses. The pool
        and the transfer fill every group of a merged request, as a plain
        transfer does, so every group that takes part in transfers is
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
        for connector in self._connectors_in_load_order():
            connector.start_load_kv(forward_context, **kwargs)

    def _connectors_in_load_order(self) -> list:
        """The children in the order this connector calls their start_load_kv."""
        if self._transfer is None:
            return list(self._connectors)
        others = [c for c in self._connectors if c is not self._transfer]
        if self._transfer_pulls:
            # The pool loads first. Its load is synchronous, so a state it
            # writes into the request's block of a group that keeps a state
            # is in place before the pull reads the prefiller's state into
            # the same block.
            return others + [self._transfer]
        # The push child hands its work to threads of its own, so starting
        # it first lets the pool load move data at the same time.
        return [self._transfer] + others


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


def _split_kv_cache_groups(groups: list[Any]) -> tuple[list[int], list[int], list[int]]:
    """Sort the KV cache groups into full-attention, state-keeping and other groups.

    Returns their indices. A model fits this connector when it has exactly
    one full-attention group and no other group that is not a state group.
    """
    attention: list[int] = []
    state: list[int] = []
    other: list[int] = []
    for index, group in enumerate(groups):
        spec = group.kv_cache_spec
        if _is_state(spec):
            state.append(index)
        elif _is_full_attention(spec):
            attention.append(index)
        else:
            other.append(index)
    return attention, state, other


def _specs_of(kv_cache_spec: Any) -> list[Any]:
    """The specs of a KV cache group's layers."""
    if isinstance(kv_cache_spec, UniformTypeKVCacheSpecs):
        return list(kv_cache_spec.kv_cache_specs.values())
    return [kv_cache_spec]


def _is_full_attention(kv_cache_spec: Any) -> bool:
    """Whether a KV cache group's spec is plain full attention for every layer.

    Compressed attention is left out: the KV pool counts its hits in units
    that differ from the block size the transfer child works with.
    """
    return all(
        isinstance(spec, FullAttentionSpec) and getattr(spec, "compress_ratio", 1) == 1
        for spec in _specs_of(kv_cache_spec)
    )


def _is_state(kv_cache_spec: Any) -> bool:
    """Whether a KV cache group's layers keep a state instead of a KV per token."""
    return all(isinstance(spec, MambaSpec) for spec in _specs_of(kv_cache_spec))


def _pool_extra_config(vllm_config: VllmConfig) -> dict[str, Any]:
    """The extra config of the KV pool child, or an empty dict when there is none."""
    for entry in _configured_connectors(vllm_config):
        if entry.get("kv_connector") in POOL_CONNECTOR_NAMES:
            return entry.get("kv_connector_extra_config", {})
    return {}
