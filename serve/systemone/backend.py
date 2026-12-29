"""Backend interface: raw candidate logits for a planned scoring request."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import ScoreRequest


class DecisionBackend(ABC):
    """Scores :class:`ScoreRequest` rows and returns raw candidate logits.

    ``score`` returns ``logits[row][slot][candidate]``: FP32-like Python
    floats, BEFORE any temperature, one value per candidate id in
    ``ScoreRow.candidate_ids[slot]`` order.  Slots are absolute positions in
    the full row ``ScoreRequest.prefix_ids + ScoreRow.suffix_ids``.  The
    backend knows nothing about Decider, prompts, labels, temperatures or
    answer formatting.

    ``describe`` returns at least ``{"name": str, "simulated": bool,
    "max_context": int}``.  ``max_context`` is the backend's hard token limit
    for a full row (prefix + suffix); the API rejects longer rows with
    ``state_too_long`` (413).
    """

    @abstractmethod
    def score(self, request: ScoreRequest) -> list[list[list[float]]]:
        """Return ``rows -> slots -> raw candidate logits``."""

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return metadata, at least ``name``, ``simulated`` and ``max_context``."""
