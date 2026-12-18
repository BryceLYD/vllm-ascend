# SPDX-License-Identifier: Apache-2.0
"""Register the KV cache memory with the transfer engine once for two connectors.

The push child and the KV pool of ``ascend_mppd_multi_connector`` both
register the engine's KV cache memory with the same transfer engine, by
ranges computed differently: the push child from the configured tensors,
the pool from the tensors' addresses. The engine rejects a range that
overlaps a registered one without being identical, so the registration
that comes second has to leave out what the first one already covers.

This module holds that arithmetic. It does not import vLLM, so it can be
unit-tested on CPU.
"""

# Standard
from collections.abc import Iterable


def uncovered_parts(start: int, size: int, registered: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """The parts of ``[start, start + size)`` that no registered range covers.

    ``registered`` holds ``(address, length)`` pairs. The parts are returned
    in order of address and do not overlap each other or any registered
    range, so each can be registered on its own.
    """
    end = start + size
    parts: list[tuple[int, int]] = []
    cursor = start
    for address, length in sorted(registered):
        registered_end = address + length
        if registered_end <= cursor or address >= end:
            continue
        if address > cursor:
            parts.append((cursor, min(address, end)))
        cursor = max(cursor, registered_end)
        if cursor >= end:
            break
    if cursor < end:
        parts.append((cursor, end))
    return parts
