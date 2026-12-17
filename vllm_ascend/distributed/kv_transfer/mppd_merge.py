# SPDX-License-Identifier: Apache-2.0
"""Split the prompt of one decode request between the KV pool and the PD transfer.

A decode request can use two KV sources at once: the prefix that is already in
the KV pool, and the rest, pulled from the prefiller. vLLM's MultiConnector
gives a request to the first child that reports a hit, so by itself it cannot
express that split. :func:`plan_kv_sources` computes the split and
:class:`TailBlocksView` hides the pool-backed blocks from the transfer
connector, which then treats them as a prefix the decoder already holds.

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
        [transfer_start, prompt_tokens)  pulled from the prefiller

    The KV of the tokens before ``prefix_cache_tokens`` is already in the
    decoder's prefix cache. ``transfer_start`` is ``pool_end`` rounded down
    to a block boundary, so the transfer connector can pair the prefiller's
    blocks with the decoder's.

    The two ranges overlap when the pool holds the whole prompt but its last
    token. The pull then takes the whole block that holds that token. The
    pool and the pull write that block with the same KV. vLLM is told each
    token once: it counts the prefix cache and the external tokens together,
    so it is told the part of the prompt the prefix cache does not cover,
    not the sum of the two ranges.
    """

    prefix_cache_tokens: int
    """Tokens whose KV is already in the decoder's prefix cache."""

    pool_tokens: int
    """Tokens whose KV is loaded from the KV pool."""

    transfer_tokens: int
    """Tokens whose KV is pulled from the prefiller."""

    prompt_tokens: int
    """Length of the prompt."""

    @property
    def pool_end(self) -> int:
        """First token position past the part loaded from the KV pool."""
        return self.prefix_cache_tokens + self.pool_tokens

    @property
    def transfer_start(self) -> int:
        """First token position whose KV is pulled from the prefiller."""
        return self.prompt_tokens - self.transfer_tokens

    @property
    def external_tokens(self) -> int:
        """Tokens reported to vLLM as provided from outside the engine.

        vLLM counts the prefix cache and the external tokens together and
        cannot be told more tokens than the prompt has. This is therefore
        the part of the prompt the prefix cache does not cover. It is the
        union of the pool part and the pulled part: without an overlap the
        two parts add up to it, with one the smaller bound applies.
        """
        return min(
            self.pool_tokens + self.transfer_tokens,
            self.prompt_tokens - self.prefix_cache_tokens,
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
) -> KVSourcePlan | None:
    """Split a prompt between the KV pool and the PD transfer.

    The pool is used first: its part is read while the prefiller is still
    computing. What it does not cover, up to the end of the prompt, is pulled
    from the prefiller.

    The decoder samples its first token from the last prompt token. vLLM
    therefore makes the decoder compute that token itself once everything
    else is loaded, and the pool reports at most ``prompt_tokens - 1`` tokens.
    When the pool covers that much, the pull takes the block that holds the
    last token.

    The pull always has at least one block, also when the decoder needs no KV
    from the prefiller. The prefiller keeps the blocks of a request until the
    decoder's transfer connector confirms the pull, so a request without a
    pull would hold them until the prefiller's timeout. And the transfer
    connector cannot register a request that has no block to pull: its
    workers fail on the empty block list.

    Returns:
        The plan, or None when the numbers do not describe a split that the
        transfer connector can express: a pool hit that claims the last
        prompt token, or one that ends neither on a block boundary nor one
        token before the end of the prompt.
    """
    if block_size <= 0 or prompt_tokens <= 0:
        return None
    if prefix_cache_tokens < 0 or pool_tokens < 0:
        return None
    if prefix_cache_tokens >= prompt_tokens:
        return None

    pool_end = prefix_cache_tokens + pool_tokens
    if pool_end >= prompt_tokens:
        return None

    # The pull starts at the block boundary at or before the end of the pool
    # part. The transfer connector can only skip whole blocks.
    transfer_start = pool_end - pool_end % block_size
    if pool_end != transfer_start and pool_end != prompt_tokens - 1:
        return None

    return KVSourcePlan(
        prefix_cache_tokens=prefix_cache_tokens,
        pool_tokens=pool_tokens,
        transfer_tokens=prompt_tokens - transfer_start,
        prompt_tokens=prompt_tokens,
    )


class TailBlocksView:
    """A request's blocks, leaving out the first ``skip_blocks`` free blocks.

    The transfer connector asks a request's blocks for the ones that are not
    in the prefix cache, and writes the pulled KV into them. It pairs them
    with the prefiller's blocks that follow the tokens it is told the decoder
    already holds.

    The pool-backed blocks are not in the prefix cache either. This view
    leaves them out, so the pulled KV starts at the first token the pool does
    not cover. The pool connector gets the original blocks instead.
    """

    def __init__(self, blocks: Any, skip_blocks: int) -> None:
        self._blocks = blocks
        self._skip_blocks = skip_blocks

    def get_unhashed_block_ids_all_groups(self) -> list[list[int]]:
        """Block ids that will hold the pulled KV, one list per KV cache group."""
        block_ids = self._blocks.get_unhashed_block_ids_all_groups()
        return [group[self._skip_blocks :] for group in block_ids]

    def get_block_ids(self) -> Any:
        """Every block id of the request, unchanged."""
        return self._blocks.get_block_ids()
