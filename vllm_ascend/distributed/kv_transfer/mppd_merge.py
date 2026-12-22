# SPDX-License-Identifier: Apache-2.0
"""Split the prompt of one decode request between the KV pool and the PD transfer.

A decode request can use two KV sources at once: the prefix that is already in
the KV pool, and the rest, which the prefiller transfers. vLLM's MultiConnector
gives a request to the first child that reports a hit, so by itself it cannot
express that split. :func:`plan_kv_sources` computes the split.

The transfer child moves whole blocks and pairs the two sides' blocks by the
tokens' positions. :class:`TailBlocksView` hides the pool-backed blocks from
the pull connector (``MooncakeConnectorV1``), which pairs blocks by their place
in the lists it is given. The push connector needs no such view.

This module does not import vLLM, so its arithmetic is unit-testable on CPU.
"""

# Standard
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class KVSourcePlan:
    """Where the prompt KV of one decode request comes from.

    Token positions are counted from the start of the prompt::

        [0, pool_end)                    loaded from the KV pool
        [transfer_start, transfer_end)   transferred by the prefiller

    The KV of the tokens before ``prefix_cache_tokens`` is already in the
    decoder's prefix cache. ``transfer_start`` is ``pool_end`` rounded down
    to a block boundary: the transfer moves whole blocks, and the number the
    push connector is told the decoder already holds has to add up, with the
    tokens it is asked for, to a count the prefiller can reach. When the pool
    part ends inside a block, the pool and the transfer write that block with
    the same KV. vLLM is told each token once: it counts the prefix cache and
    the external tokens together, so it is told the part of the prompt up to
    ``transfer_end`` that the prefix cache does not cover, not the sum of the
    two ranges.
    """

    prefix_cache_tokens: int
    """Tokens whose KV is already in the decoder's prefix cache."""

    pool_tokens: int
    """Tokens whose KV is loaded from the KV pool."""

    transfer_tokens: int
    """Tokens whose KV the prefiller transfers."""

    prompt_tokens: int
    """Length of the prompt."""

    leave_last_token: bool = False
    """Whether the decoder computes the last prompt token itself.

    Set for models with layers that keep a state instead of a KV per token,
    such as linear attention. The prefiller then leaves the last prompt token
    to the decoder, which computes it on top of the state the prefiller
    hands over. The KV that comes from outside therefore ends one token
    before the end of the prompt.
    """

    @property
    def pool_end(self) -> int:
        """First token position past the part loaded from the KV pool."""
        return self.prefix_cache_tokens + self.pool_tokens

    @property
    def transfer_end(self) -> int:
        """First token position past the part provided from outside."""
        return self.prompt_tokens - 1 if self.leave_last_token else self.prompt_tokens

    @property
    def transfer_start(self) -> int:
        """First token position whose KV the prefiller transfers."""
        return self.transfer_end - self.transfer_tokens

    @property
    def external_tokens(self) -> int:
        """Tokens reported to vLLM as provided from outside the engine.

        vLLM counts the prefix cache and the external tokens together and
        cannot be told more tokens than the prompt has. This is therefore
        the part of the prompt up to ``transfer_end`` that the prefix cache
        does not cover. It is the union of the pool part and the transferred
        part: without an overlap the two parts add up to it, with one the
        smaller bound applies.
        """
        return min(
            self.pool_tokens + self.transfer_tokens,
            self.transfer_end - self.prefix_cache_tokens,
        )

    @property
    def loads_async(self) -> bool:
        """Whether vLLM has to wait for the transfer before scheduling."""
        return self.transfer_tokens > 0


def plan_kv_sources(
    prefix_cache_tokens: int,
    pool_tokens: int,
    prompt_tokens: int,
    block_size: int,
    *,
    leave_last_token: bool = False,
) -> KVSourcePlan | None:
    """Split a prompt between the KV pool and the transfer from the prefiller.

    The pool is used first. What it does not cover, up to ``transfer_end``, is
    transferred by the prefiller. ``transfer_end`` is the length of the
    prompt, or one token less with ``leave_last_token``; see
    :class:`KVSourcePlan`.

    The pool reports at most ``transfer_end`` tokens: the decoder has to
    compute at least the last prompt token it is responsible for. When the
    pool covers that much, the transfer still takes the whole block that
    holds the last token.

    The transfer always covers at least one block. The pull connector cannot
    register a request that has no block to pull. And a prefiller of a model
    with a state hands that state over only with a transfer, so a decoder
    that needs no KV from the prefiller still needs the transfer.

    Returns:
        The plan, or None when the numbers do not describe such a split: a
        pool hit that reaches past ``transfer_end``, or a prompt of which
        nothing can come from outside.
    """
    if block_size <= 0 or prompt_tokens <= 0:
        return None
    if prefix_cache_tokens < 0 or pool_tokens < 0:
        return None

    transfer_end = prompt_tokens - 1 if leave_last_token else prompt_tokens
    if prefix_cache_tokens >= transfer_end:
        return None

    pool_end = prefix_cache_tokens + pool_tokens
    if pool_end > transfer_end or (pool_end == transfer_end and not leave_last_token):
        # A pool hit that reaches the end of what comes from outside would
        # leave the decoder no token to compute. A model with a state is the
        # exception: its pool holds the whole prompt but the last token, and
        # the decoder computes that token.
        return None

    # The transfer starts at the block boundary at or before the end of the
    # pool part. It moves whole blocks, and its start is the number of tokens
    # the decoder is told to have when the prefiller pushes.
    transfer_start = pool_end - pool_end % block_size
    if transfer_start == transfer_end:
        # The pool part ends on a block boundary exactly where the part from
        # outside ends. Take the block before it, so that the transfer is
        # never empty.
        transfer_start -= block_size
    return KVSourcePlan(
        prefix_cache_tokens=prefix_cache_tokens,
        pool_tokens=pool_tokens,
        transfer_tokens=transfer_end - transfer_start,
        prompt_tokens=prompt_tokens,
        leave_last_token=leave_last_token,
    )


class TailBlocksView:
    """A request's blocks, leaving out the first ``skip_blocks`` free blocks.

    The pull connector asks a request's blocks for the ones that are not in
    the prefix cache, and writes the KV it pulls into them. It pairs them
    with the prefiller's blocks that follow the tokens it is told the decoder
    already holds.

    The pool-backed blocks are not in the prefix cache either. This view
    leaves them out, so the pulled KV starts at the first token the pool does
    not cover. The pool connector gets the original blocks instead.

    Blocks are left out in the groups in ``skip_in`` only. A group that keeps
    a state, such as the linear-attention layers of a hybrid model, has one
    block per request, and the prefiller's state is pulled into it: that
    block stays in the view. Without ``skip_in``, every group is treated
    alike.
    """

    def __init__(self, blocks: Any, skip_blocks: int, skip_in: tuple[int, ...] | None = None) -> None:
        self._blocks = blocks
        self._skip_blocks = skip_blocks
        self._skip_in = skip_in

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Block ids that will hold the pulled KV, one list per KV cache group."""
        block_ids = self._blocks.get_unhashed_block_ids_all_groups()
        if self._skip_in is None:
            return [group[self._skip_blocks :] for group in block_ids]
        return [
            group[self._skip_blocks :] if index in self._skip_in else list(group)
            for index, group in enumerate(block_ids)
        ]

    def get_block_ids(self) -> Any:
        """Every block id of the request, unchanged."""
        return self._blocks.get_block_ids()
