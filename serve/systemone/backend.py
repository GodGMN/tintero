"""Backend interface: raw candidate logits for a planned scoring request."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import Any

from .errors import ModelNotLoaded
from .types import ScoreRequest, SetScoreRequest


def decision_protocol_supported(info: Mapping[str, Any]) -> bool:
    """Whether an engine INFO map advertises SCORE v2 or SETSCORE v1."""
    return info.get("score_v") == "2" or info.get("setscore_v") == "1"


class DecisionBackend(ABC):
    """Scores :class:`ScoreRequest` rows and returns raw candidate logits.

    ``score`` returns ``logits[row][slot][candidate]``: FP32-like Python
    floats, BEFORE any temperature, one value per candidate id in
    ``ScoreRow.candidate_ids[slot]`` order.  Slots are absolute positions in
    the full row ``ScoreRequest.prefix_ids + ScoreRow.suffix_ids``.  The
    backend knows nothing about Decider, prompts, labels, temperatures or
    answer formatting.

    ``score_set`` is the additive SETSCORE v1 entry point used when an adapter
    declares capability ``readout: "set"``.  It takes a :class:`SetScoreRequest`
    and returns ``logits[set][slot][candidate]`` in candidate order.  Backends
    without SETSCORE support inherit the default that answers
    ``ModelNotLoaded`` (HTTP 503), never a silent fallback to ``score``.

    ``describe`` returns at least ``{"name": str, "simulated": bool,
    "max_context": int}``.  ``max_context`` is the backend's hard token limit
    for a full row (prefix + suffix) or set; the API rejects longer rows/sets
    with ``state_too_long`` (413).  A SETSCORE backend may also return
    ``set_limits`` as :func:`serve.systemone.limits.set_limits_to_dict`.
    """

    @abstractmethod
    def score(self, request: ScoreRequest) -> list[list[list[float]]]:
        """Return ``rows -> slots -> raw candidate logits``."""

    def score_set(self, request: SetScoreRequest) -> list[list[list[float]]]:
        """Return ``sets -> slots -> raw candidate logits`` (SETSCORE v1)."""
        raise ModelNotLoaded("backend does not support SETSCORE (readout: set)")

    @abstractmethod
    def describe(self) -> dict[str, Any]:
        """Return metadata, at least ``name``, ``simulated`` and ``max_context``."""
