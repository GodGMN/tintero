"""Shared request-work limit checks (bytes, questions, scoring rows).

``max_state_bytes`` measures the raw request state JSON **before** decider's
``annotate_indices`` runs during planning: a string state is measured as its
UTF-8 byte length, an object/array state as its ``json.dumps(..., ensure_ascii=False)``
UTF-8 byte length.  Index annotation later expands long arrays (>= 8 elements)
with ``{"_index": ...}`` wrappers, so the rendered prompt state can be larger
than the measured request state.

Error mapping: state bytes over limit and backend context overflow are
``state_too_long`` (413); request body bytes, question count and scoring row
count over limit are ``request_too_large`` (413, matching decider-ai
``serve.py`` ``check_size``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from .errors import InvalidRequest, RequestTooLarge, StateTooLong
from .types import Limits

_LIMIT_KEYS = ("max_request_bytes", "max_state_bytes", "max_questions", "max_rows")


def normalize_limits(value: Limits | Mapping[str, Any] | None) -> Limits:
    if value is None:
        return Limits()
    if isinstance(value, Limits):
        return value
    if not isinstance(value, Mapping):
        raise ValueError("limits must be a Limits instance or a mapping")
    unknown = sorted(set(value) - set(_LIMIT_KEYS))
    if unknown:
        raise ValueError(f"limits has unknown key(s): {', '.join(map(str, unknown))}")
    kwargs: dict[str, int] = {}
    for key in _LIMIT_KEYS:
        if key in value:
            v = value[key]
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"limits.{key} must be a positive integer, got {v!r}")
            kwargs[key] = v
    return Limits(**kwargs)


def limits_to_dict(limits: Limits) -> dict[str, int]:
    return {key: getattr(limits, key) for key in _LIMIT_KEYS}


def state_bytes(state: Any) -> int:
    """Raw request state bytes before ``annotate_indices``."""
    if isinstance(state, str):
        return len(state.encode("utf-8"))
    return len(json.dumps(state, ensure_ascii=False).encode("utf-8"))


def json_bytes_len(value: Any) -> int:
    try:
        return len(json.dumps(value, ensure_ascii=False).encode("utf-8"))
    except (TypeError, ValueError):
        # Callers validate JSON-shaped input before reaching the limit; fail
        # closed instead of silently allowing an unserializable payload.
        raise InvalidRequest("request contains a non-JSON-serialisable value") from None


def check_state_bytes(state: Any, limits: Limits) -> None:
    size = state_bytes(state)
    if size > limits.max_state_bytes:
        raise StateTooLong(
            f"state is {size} bytes, exceeding max_state_bytes {limits.max_state_bytes}"
        )


def check_request_bytes(body: Any, limits: Limits) -> None:
    size = json_bytes_len(body)
    if size > limits.max_request_bytes:
        raise RequestTooLarge(
            f"request body is {size} bytes, exceeding max_request_bytes {limits.max_request_bytes}"
        )


def check_question_count(count: int, limits: Limits) -> None:
    if count > limits.max_questions:
        raise RequestTooLarge(
            f"too many questions: {count}, max_questions is {limits.max_questions}"
        )


def check_row_count(count: int, limits: Limits) -> None:
    if count > limits.max_rows:
        raise RequestTooLarge(
            f"too many scoring rows: {count}, max_rows is {limits.max_rows}"
        )
