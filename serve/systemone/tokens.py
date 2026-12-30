"""Shared token-count helpers (one implementation used by API, adapter, tests)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


def common_prefix_len(sequences: Sequence[Sequence[int]]) -> int:
    """Length of the longest common prefix of ``sequences``."""
    if not sequences:
        return 0
    lcp = 0
    short = min(len(x) for x in sequences)
    while lcp < short and all(x[lcp] == sequences[0][lcp] for x in sequences):
        lcp += 1
    return lcp


def unique_tokens(sequences: Sequence[Sequence[int]]) -> int:
    """decider.systemone.unique_tokens: a shared prefix counts once."""
    if len(sequences) < 2:
        return sum(len(x) for x in sequences)
    lcp = common_prefix_len(sequences)
    return lcp + sum(len(x) - lcp for x in sequences)


def unique_tokens_for_rows(prefix_ids: Sequence[int], rows: Sequence[Any]) -> int:
    """unique_tokens over full rows without materializing prefix+suffix copies."""
    if not rows:
        return 0
    prefix_len = len(prefix_ids)
    if len(rows) == 1:
        return prefix_len + len(rows[0].suffix_ids)
    lcp = prefix_len + common_prefix_len([r.suffix_ids for r in rows])
    return lcp + sum(prefix_len + len(r.suffix_ids) - lcp for r in rows)


def row_sequence(prefix_ids: Sequence[int], row: Any) -> list[int]:
    """Full row ids (used by tests/oracles; hot paths avoid this copy)."""
    if prefix_ids:
        return list(prefix_ids) + list(row.suffix_ids)
    return list(row.suffix_ids)
