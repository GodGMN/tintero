"""Adapter interface: request semantics + prompt planning + readout.

Capabilities contract (all vocabulary checks in the core API are driven from
the mapping returned by :meth:`DecisionAdapter.capabilities`):

``question_types``
    Canonical question type names supported by the adapter.
``question_type_aliases``
    Optional ``{wire type: canonical type}`` aliases (e.g. ``bool -> noul``).
``default_question_type``
    Type used when a question omits ``"type"`` (default ``"choice"``).
``question_keys``
    ``{canonical type: [allowed field keys]}``.  Fields outside the core
    standard names (``type``, ``instructions``, ``criteria``, ``isolated``)
    are carried to the adapter in ``Question.params``.
``question_field_aliases``
    Optional ``{wire field: canonical field}`` aliases (e.g. ``question ->
    instructions``, ``options -> criteria``).
``option_keys``
    Allowed keys in the request's top-level ``options`` object.
``layouts`` / ``layout_aliases`` / ``default_layout``
    Accepted layout strings, optional alias map to canonical layout names,
    and the default canonical layout.
``joint``
    Whether ``independent=false`` (several questions packed in one row) is
    supported.
``images`` / ``state_formats``
    Media support (``False`` here) and accepted state encodings.
``null_state``
    Optional bool, default ``True``.  The generic core still rejects an explicit
    ``state: null`` as ``invalid_request`` (state must be string/object/array)
    when this is ``True``.  When ``False``, an explicit ``state: null`` is
    rejected earlier with ``unsupported_capability`` (media-only requests in
    some references are not served).
``require_question_type``
    Optional bool, default ``False``.  When ``True`` a question that omits
    ``"type"`` is rejected with ``400 invalid_request`` instead of using
    ``default_question_type`` (the reference d1 checker requires ``type``).
``readout``
    Optional ``"rows"`` (default) or ``"set"``.  ``"rows"`` plans a
    ``ScoreRequest`` dispatched to ``backend.score`` (SCORE v2); ``"set"``
    plans a ``SetScoreRequest`` dispatched to ``backend.score_set`` (SETSCORE
    v1).
``max_options`` / ``max_levels`` / ``limits`` / ``model_version_label`` /
``config_sha256`` / ``tokenizer_sha256``
    Optional capability metadata; ``limits`` is a dict with
    ``max_request_bytes``, ``max_state_bytes``, ``max_questions`` and
    ``max_rows``.  Identity fields are surfaced in capabilities(), describe()
    and ``x_tintero``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from .types import Answers, ParsedRequest, ScoreRequest, SetScoreRequest


class DecisionAdapter(ABC):
    """Model-family adapter over the model-agnostic scoring backend contract.

    ``plan`` validates the parsed request, rejects unsupported features with
    :class:`~serve.systemone.errors.UnsupportedCapability`, and builds the
    token/id rows plus opaque per-request state for ``read``.
    """

    @abstractmethod
    def capabilities(self) -> dict[str, Any]:
        """Return the capability description documented in this module."""

    @abstractmethod
    def plan(self, request: ParsedRequest) -> tuple[ScoreRequest | SetScoreRequest, Any]:
        """Return ``(ScoreRequest | SetScoreRequest, plan_state)``."""

    @abstractmethod
    def read(self, plan_state: Any, logits: list[list[list[float]]]) -> Answers:
        """Turn raw candidate logits into decider-format answers."""

    def describe(self) -> dict[str, Any]:
        """Optional adapter metadata (e.g. identity hashes and version label)."""
        return {}
