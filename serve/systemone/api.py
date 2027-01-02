"""Framework-free ``/v1/systemone`` request handler (validation -> plan -> score -> read).

Validation is capability-driven: question types/aliases, per-type allowed
question fields, request option keys, layouts, supported state formats,
media rejection and limits all come from ``adapter.capabilities()``; the core
only performs generic structure checks.  Unknown fields/keys/features are
rejected explicitly (never silently ignored).

Every response's ``x_tintero`` reports state truncation metadata
(``state_tokens`` before truncation, ``state_tokens_used``, ``state_truncated``)
plus identity metadata (``model_version_label``, ``config_sha256``,
``tokenizer_sha256``), backend metadata, latency breakdown (``latency_ms``
covers the whole request from parse through read; ``plan_ms`` and
``score_ms`` are the planning and backend-scoring slices) and row count.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from . import limits as limit_utils
from .adapter import DecisionAdapter
from .backend import DecisionBackend
from .errors import (
    EngineError,
    InvalidRequest,
    ModelConfigError,
    ModelNotLoaded,
    RequestTooLarge,
    StateTooLong,
    SystemOneError,
    UnsupportedCapability,
)
from .registry import ModelRegistry
from .tokens import unique_tokens_for_rows
from .types import Answers, Limits, ParsedRequest, Question, ScoreRequest, SetLimits, SetScoreRequest

# Test-only diagnostics: when set (not "" / "0") include the raw row logits under
# ``x_tintero.logits``.  Off by default so normal responses are unchanged.
INCLUDE_LOGITS_ENV = "TINTERO_SYSTEMONE_INCLUDE_LOGITS"


def include_logits_enabled() -> bool:
    value = os.environ.get(INCLUDE_LOGITS_ENV)
    return value is not None and value not in ("", "0")

_DEFAULT_REQUEST_FIELDS = ("model", "state", "questions", "options", "independent", "layout")
_DEFAULT_MEDIA_FIELDS = ("assets", "files", "images", "audio", "videos")
_DEFAULT_OPTION_KEYS = ("independent", "abstain_below", "max_state_tokens", "isolated", "layout")
# Fail closed: a question type declared without an explicit question_keys entry
# may only use the generic core fields (no isolated/type-specific params).
_CORE_QUESTION_KEYS = ("type", "instructions", "criteria")
_CORE_OPTION_KEYS = {"independent", "abstain_below", "max_state_tokens", "isolated", "layout"}


@dataclass(frozen=True)
class _Capabilities:
    question_types: tuple[str, ...]
    question_type_aliases: dict[str, str]
    default_question_type: str
    question_keys: dict[str, tuple[str, ...]]
    question_field_aliases: dict[str, str]
    option_keys: tuple[str, ...]
    layouts: tuple[str, ...]
    layout_aliases: dict[str, str]
    default_layout: str
    request_fields: tuple[str, ...]
    media_fields: tuple[str, ...]
    joint: bool
    images: bool
    state_formats: tuple[str, ...]
    limits: Limits
    model_version_label: Any
    config_sha256: Any
    tokenizer_sha256: Any
    readout: str
    null_state: bool
    require_question_type: bool


def _error_response(exc: SystemOneError) -> tuple[int, dict[str, Any]]:
    return exc.status, exc.to_json()


def _str_list(caps: Mapping[str, Any], key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    value = caps.get(key)
    if value is None:
        return default
    if not isinstance(value, (list, tuple)):
        raise ModelConfigError(f"adapter capability {key!r} must be a list of strings")
    if not all(isinstance(v, str) for v in value):
        raise ModelConfigError(f"adapter capability {key!r} must be a list of strings")
    return tuple(value)


def _str_map(caps: Mapping[str, Any], key: str) -> dict[str, str]:
    value = caps.get(key)
    if value is None:
        return {}
    if not isinstance(value, Mapping) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ModelConfigError(f"adapter capability {key!r} must be a mapping of strings")
    return dict(value)


def _parse_capabilities(caps: Mapping[str, Any], model_id: str) -> _Capabilities:
    question_types = _str_list(caps, "question_types", ())
    if not question_types:
        raise ModelConfigError(f"model {model_id!r} capabilities() must declare question_types")
    aliases = _str_map(caps, "question_type_aliases")
    default_type = caps.get("default_question_type")
    if default_type is None:
        default_type = question_types[0]
    if not isinstance(default_type, str):
        raise ModelConfigError("adapter capability 'default_question_type' must be a string")
    raw_qkeys = caps.get("question_keys")
    if raw_qkeys is None:
        question_keys = {t: _CORE_QUESTION_KEYS for t in question_types}
    elif isinstance(raw_qkeys, Mapping):
        question_keys = {}
        for t in question_types:
            keys = raw_qkeys.get(t, _CORE_QUESTION_KEYS)
            if not isinstance(keys, (list, tuple)) or not all(isinstance(k, str) for k in keys):
                raise ModelConfigError(
                    f"adapter capability 'question_keys'[{t!r}] must be a list of strings"
                )
            question_keys[t] = tuple(keys)
    else:
        raise ModelConfigError("adapter capability 'question_keys' must be a mapping")
    field_aliases = _str_map(caps, "question_field_aliases")
    option_keys = _str_list(caps, "option_keys", _DEFAULT_OPTION_KEYS)

    raw_layouts = caps.get("layouts")
    layout_aliases = _str_map(caps, "layout_aliases")
    if raw_layouts is None:
        layouts = ("state_first",)
    elif isinstance(raw_layouts, Mapping):
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in raw_layouts.items()):
            raise ModelConfigError("adapter capability 'layouts' mapping must map strings to strings")
        layouts = tuple(raw_layouts.keys())
        for k, v in raw_layouts.items():
            layout_aliases.setdefault(k, v)
    else:
        layouts = _str_list(caps, "layouts", ("state_first",))
    if not layouts:
        raise ModelConfigError("adapter capability 'layouts' must not be empty")
    default_layout = caps.get("default_layout")
    if default_layout is None:
        default_layout = layout_aliases.get(layouts[0], layouts[0])
    if not isinstance(default_layout, str) or default_layout not in layouts:
        raise ModelConfigError("adapter capability 'default_layout' must name a supported layout")

    request_fields = _str_list(caps, "request_fields", _DEFAULT_REQUEST_FIELDS)
    media_fields = _str_list(caps, "media_fields", _DEFAULT_MEDIA_FIELDS)
    joint = caps.get("joint", False)
    images = caps.get("images", False)
    if not isinstance(joint, bool) or not isinstance(images, bool):
        raise ModelConfigError("adapter capabilities 'joint' and 'images' must be booleans")
    state_formats = _str_list(caps, "state_formats", ("text", "json"))
    readout = caps.get("readout", "rows")
    if not isinstance(readout, str) or readout not in ("rows", "set"):
        raise ModelConfigError(
            "adapter capability 'readout' must be 'rows' or 'set'"
        )
    null_state = caps.get("null_state", True)
    if not isinstance(null_state, bool):
        raise ModelConfigError("adapter capability 'null_state' must be a boolean")
    require_question_type = caps.get("require_question_type", False)
    if not isinstance(require_question_type, bool):
        raise ModelConfigError(
            "adapter capability 'require_question_type' must be a boolean"
        )
    try:
        limits = limit_utils.normalize_limits(caps.get("limits"))
    except ValueError as exc:
        raise ModelConfigError(f"adapter capability 'limits' is invalid: {exc}") from None
    return _Capabilities(
        question_types=question_types,
        question_type_aliases=aliases,
        default_question_type=default_type,
        question_keys=question_keys,
        question_field_aliases=field_aliases,
        option_keys=option_keys,
        layouts=layouts,
        layout_aliases=layout_aliases,
        default_layout=default_layout,
        request_fields=request_fields,
        media_fields=media_fields,
        joint=joint,
        images=images,
        state_formats=state_formats,
        limits=limits,
        model_version_label=caps.get("model_version_label"),
        config_sha256=caps.get("config_sha256"),
        tokenizer_sha256=caps.get("tokenizer_sha256"),
        readout=readout,
        null_state=null_state,
        require_question_type=require_question_type,
    )


def _registry_ids(registry: Any) -> list[str]:
    if isinstance(registry, ModelRegistry):
        return registry.model_ids()
    if isinstance(registry, Mapping):
        return list(registry.keys())
    model_ids = getattr(registry, "model_ids", None)
    if callable(model_ids):
        return list(model_ids())
    return []


def _construct_adapter(entry: Any, model_id: str) -> DecisionAdapter:
    try:
        adapter = entry() if callable(entry) else entry
    except SystemOneError:
        raise
    except Exception as exc:
        raise ModelConfigError(
            f"model {model_id!r} configuration error: {type(exc).__name__}: {exc}"
        ) from exc
    if not isinstance(adapter, DecisionAdapter) and not (
        hasattr(adapter, "plan") and hasattr(adapter, "read") and hasattr(adapter, "capabilities")
    ):
        raise ModelConfigError(f"registry entry for {model_id!r} is not a DecisionAdapter")
    return adapter


def _get_adapter(registry: Any, model_id: str) -> DecisionAdapter:
    if isinstance(registry, ModelRegistry):
        if model_id not in registry:
            raise ModelNotLoaded(f"model {model_id!r} is not loaded")
        try:
            return registry.get(model_id)
        except SystemOneError:
            raise
        except Exception as exc:
            raise ModelConfigError(
                f"model {model_id!r} configuration error: {type(exc).__name__}: {exc}"
            ) from exc
    if isinstance(registry, Mapping):
        try:
            entry = registry[model_id]
        except KeyError:
            raise ModelNotLoaded(f"model {model_id!r} is not loaded") from None
        return _construct_adapter(entry, model_id)
    getter = getattr(registry, "get", None)
    if not callable(getter):
        raise ModelNotLoaded(f"model {model_id!r} is not loaded")
    try:
        return getter(model_id)
    except SystemOneError:
        raise
    except KeyError:
        raise ModelNotLoaded(f"model {model_id!r} is not loaded") from None
    except Exception as exc:
        raise ModelConfigError(
            f"model {model_id!r} configuration error: {type(exc).__name__}: {exc}"
        ) from exc


def _get_backend(backends: Any, model_id: str, *, readout: str = "rows") -> Any:
    if isinstance(backends, Mapping):
        try:
            backend = backends[model_id]
        except KeyError:
            raise ModelNotLoaded(f"no backend configured for model {model_id!r}") from None
    else:
        backend = backends
    if backend is None:
        raise ModelNotLoaded(f"no backend configured for model {model_id!r}")
    if readout == "set":
        if not callable(getattr(backend, "score_set", None)) or not hasattr(backend, "describe"):
            raise EngineError("backend does not implement score_set() and describe()")
    elif not hasattr(backend, "score") or not hasattr(backend, "describe"):
        raise EngineError("backend does not implement score() and describe()")
    return backend


def select_model_id(body: Any, registry: Any) -> str | None:
    """The model id a parsed body selects, or None when it cannot be resolved.

    Shared by API validation and HTTP admission so both resolve ``model`` and the
    single-model default identically (None for non-dict bodies, an explicit empty or
    non-string model, or a missing model when the registry does not expose one model).
    """
    if not isinstance(body, Mapping):
        return None
    model = body.get("model")
    if model is None:
        ids = _registry_ids(registry)
        if len(ids) == 1:
            return ids[0]
        return None
    if not isinstance(model, str) or not model:
        return None
    return model


def _resolve_model_id(body: dict[str, Any], registry: Any) -> str:
    selected = select_model_id(body, registry)
    if selected is not None:
        return selected
    model = body.get("model")
    if model is None:
        raise InvalidRequest(
            "model is required when the registry does not expose exactly one model"
        )
    raise InvalidRequest("model must be a non-empty string")


def _canonical_layout(value: Any, caps: _Capabilities) -> str:
    if value is None:
        return caps.default_layout
    if not isinstance(value, str):
        raise InvalidRequest("layout must be a string or null")
    if value not in caps.layouts:
        raise UnsupportedCapability(
            f"layout {value!r} is not supported; supported layouts: {', '.join(caps.layouts)}"
        )
    return caps.layout_aliases.get(value, value)


def _check_top_level(body: dict[str, Any], caps: _Capabilities, model_id: str) -> None:
    for key in body:
        if key in caps.media_fields:
            if body[key] is not None:
                raise UnsupportedCapability(
                    f"{key!r} (images/files) is not supported by model {model_id!r}"
                )
            continue
        if key not in caps.request_fields:
            raise InvalidRequest(f"unknown request field {key!r}")


def _resolve_bool(name: str, top: Any, has_top: bool, opt: Any, has_opt: bool, default: bool) -> bool:
    if has_top and not isinstance(top, bool):
        raise InvalidRequest(f"{name} must be a boolean")
    if has_opt and not isinstance(opt, bool):
        raise InvalidRequest(f"options.{name} must be a boolean")
    if has_top and has_opt and top != opt:
        raise InvalidRequest(f"conflicting {name} values in body and options")
    if has_top:
        return top
    if has_opt:
        return opt
    return default


def _resolve_layout(body: dict[str, Any], options: dict[str, Any], caps: _Capabilities) -> str:
    top = None
    opt = None
    if "layout" in body and body["layout"] is not None:
        top = _canonical_layout(body["layout"], caps)
    if "layout" in options and options["layout"] is not None:
        opt = _canonical_layout(options["layout"], caps)
    if top is not None and opt is not None and top != opt:
        raise InvalidRequest("conflicting layout values in body and options")
    return top or opt or caps.default_layout


def _parse_request(body: dict[str, Any], model_id: str, caps: _Capabilities) -> ParsedRequest:
    if "state" not in body:
        raise InvalidRequest("state is required")
    state = body["state"]
    if state is None and not caps.null_state:
        raise UnsupportedCapability(
            f"model {model_id!r} does not support state=null (media-only requests)"
        )
    if not isinstance(state, (str, dict, list)):
        raise InvalidRequest("state must be a string, object or array")
    state_format = "text" if isinstance(state, str) else "json"
    if state_format not in caps.state_formats:
        raise UnsupportedCapability(
            f"model {model_id!r} does not support {state_format!r} state"
        )

    if "options" not in body or body["options"] is None:
        options: dict[str, Any] = {}
    elif isinstance(body["options"], dict):
        options = body["options"]
    else:
        raise InvalidRequest("options must be an object")
    for key in options:
        if key not in caps.option_keys:
            raise UnsupportedCapability(
                f"unsupported request option {key!r} for model {model_id!r}"
            )

    extra_options: dict[str, Any] = {
        key: value for key, value in options.items() if key not in _CORE_OPTION_KEYS
    }

    independent = _resolve_bool(
        "independent",
        body.get("independent"),
        "independent" in body,
        options.get("independent"),
        "independent" in options,
        True,
    )
    if not independent and not caps.joint:
        raise UnsupportedCapability(
            f"model {model_id!r} does not support independent=false (joint rows)"
        )

    layout = _resolve_layout(body, options, caps)

    abstain_below = options.get("abstain_below", 0.0)
    if abstain_below is None:
        abstain_below = 0.0
    if isinstance(abstain_below, bool) or not isinstance(abstain_below, (int, float)):
        raise InvalidRequest("abstain_below must be a number in [0, 1]")
    if not math.isfinite(abstain_below) or abstain_below < 0 or abstain_below > 1:
        raise InvalidRequest("abstain_below must be a finite number in [0, 1]")
    abstain_below = float(abstain_below)

    max_state_tokens = options.get("max_state_tokens")
    if max_state_tokens is not None:
        if isinstance(max_state_tokens, bool) or not isinstance(max_state_tokens, int) or max_state_tokens < 1:
            raise InvalidRequest("max_state_tokens must be a positive integer")

    isolated = options.get("isolated")
    if isolated is not None and not isinstance(isolated, bool):
        raise InvalidRequest("options.isolated must be a boolean")

    if "questions" not in body:
        raise InvalidRequest("questions is required")
    raw_questions = body["questions"]
    if not isinstance(raw_questions, dict) or not raw_questions:
        raise InvalidRequest("questions must be a non-empty object")
    limit_utils.check_question_count(len(raw_questions), caps.limits)

    parsed_questions: list[Question] = []
    for qid, spec in raw_questions.items():
        if not isinstance(qid, str) or not qid:
            raise InvalidRequest("question ids must be non-empty strings")
        if not isinstance(spec, dict):
            raise InvalidRequest(f"question {qid!r} must be an object")
        if "type" not in spec and caps.require_question_type:
            raise InvalidRequest(f"question {qid!r}: type is required")
        raw_type = spec.get("type", caps.default_question_type)
        if not isinstance(raw_type, str):
            raise InvalidRequest(f"question {qid!r}: type must be a string")
        qtype = caps.question_type_aliases.get(raw_type, raw_type)
        if qtype not in caps.question_types:
            raise UnsupportedCapability(
                f"question {qid!r}: question type {raw_type!r} is not supported by model {model_id!r}"
            )
        allowed_keys = caps.question_keys.get(qtype, _CORE_QUESTION_KEYS)
        standard: dict[str, Any] = {}
        params: dict[str, Any] = {}
        for field, value in spec.items():
            canonical = caps.question_field_aliases.get(field, field)
            if canonical not in allowed_keys:
                raise UnsupportedCapability(
                    f"question {qid!r}: field {field!r} is not supported for question type "
                    f"{qtype!r} by model {model_id!r}"
                )
            if canonical == "type":
                continue
            if canonical in ("instructions", "criteria", "isolated"):
                if canonical not in standard or field == canonical:
                    standard[canonical] = value
            else:
                params[canonical] = value
        instructions = standard.get("instructions", "")
        criteria = standard.get("criteria", None)
        q_isolated = standard.get("isolated", True)
        if not isinstance(q_isolated, bool):
            raise InvalidRequest(f"question {qid!r}: isolated must be a boolean")
        parsed_questions.append(
            Question(
                id=qid,
                type=qtype,
                instructions=instructions,
                criteria=criteria,
                isolated=q_isolated,
                params=params,
            )
        )

    return ParsedRequest(
        model=model_id,
        state=state,
        questions=tuple(parsed_questions),
        independent=independent,
        abstain_below=abstain_below,
        max_state_tokens=max_state_tokens,
        layout=layout,
        isolated=isolated,
        extra_options=extra_options,
    )


def _validate_logits(score_request: ScoreRequest, logits: Any) -> None:
    if not isinstance(logits, (list, tuple)) or len(logits) != len(score_request.rows):
        got = len(logits) if isinstance(logits, (list, tuple)) else type(logits).__name__
        raise EngineError(
            f"backend returned {got} rows for {len(score_request.rows)} planned rows"
        )
    for row_i, (row, row_logits) in enumerate(zip(score_request.rows, logits)):
        if not isinstance(row_logits, (list, tuple)) or len(row_logits) != len(row.slots):
            got = len(row_logits) if isinstance(row_logits, (list, tuple)) else type(row_logits).__name__
            raise EngineError(
                f"backend returned {got} slots for row {row_i} with {len(row.slots)} slots"
            )
        for slot_i, (candidates, slot_logits) in enumerate(zip(row.candidate_ids, row_logits)):
            if not isinstance(slot_logits, (list, tuple)) or len(slot_logits) != len(candidates):
                got = len(slot_logits) if isinstance(slot_logits, (list, tuple)) else type(slot_logits).__name__
                raise EngineError(
                    f"backend returned {got} logits for row {row_i} slot {slot_i} "
                    f"with {len(candidates)} candidates"
                )
            for value in slot_logits:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EngineError(
                        f"backend returned a non-numeric logit at row {row_i} slot {slot_i}"
                    )
                if not math.isfinite(float(value)):
                    raise EngineError(
                        f"backend returned a non-finite logit at row {row_i} slot {slot_i}"
                    )


def _validate_set_logits(score_request: SetScoreRequest, logits: Any) -> None:
    if not isinstance(logits, (list, tuple)) or len(logits) != len(score_request.sets):
        got = len(logits) if isinstance(logits, (list, tuple)) else type(logits).__name__
        raise EngineError(
            f"backend returned {got} sets for {len(score_request.sets)} planned sets"
        )
    for set_i, (row, set_logits) in enumerate(zip(score_request.sets, logits)):
        if not isinstance(set_logits, (list, tuple)) or len(set_logits) != len(row.slots):
            got = len(set_logits) if isinstance(set_logits, (list, tuple)) else type(set_logits).__name__
            raise EngineError(
                f"backend returned {got} slots for set {set_i} with {len(row.slots)} slots"
            )
        for slot_i, (candidates, slot_logits) in enumerate(zip(row.candidate_ids, set_logits)):
            if not isinstance(slot_logits, (list, tuple)) or len(slot_logits) != len(candidates):
                got = len(slot_logits) if isinstance(slot_logits, (list, tuple)) else type(slot_logits).__name__
                raise EngineError(
                    f"backend returned {got} logits for set {set_i} slot {slot_i} "
                    f"with {len(candidates)} candidates"
                )
            for value in slot_logits:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise EngineError(
                        f"backend returned a non-numeric logit at set {set_i} slot {slot_i}"
                    )
                if not math.isfinite(float(value)):
                    raise EngineError(
                        f"backend returned a non-finite logit at set {set_i} slot {slot_i}"
                    )


def _set_limits(backend_desc: Mapping[str, Any]) -> SetLimits:
    try:
        return limit_utils.normalize_set_limits(backend_desc.get("set_limits"))
    except ValueError as exc:
        raise EngineError(f"backend describe() set_limits is invalid: {exc}") from exc


def _adapter_describe(adapter: Any, model_id: str) -> dict[str, Any]:
    fn = getattr(adapter, "describe", None)
    if not callable(fn):
        return {}
    try:
        desc = fn()
    except SystemOneError:
        raise
    except Exception as exc:
        raise ModelConfigError(
            f"model {model_id!r} describe() failed: {type(exc).__name__}: {exc}"
        ) from exc
    if desc is None:
        return {}
    if not isinstance(desc, Mapping):
        raise ModelConfigError(f"model {model_id!r} describe() must return a mapping")
    return dict(desc)


def handle_systemone(
    body: dict[str, Any],
    registry: Any,
    backends: Any,
) -> tuple[int, dict[str, Any]]:
    """Handle one ``/v1/systemone`` request without any web framework.

    Returns ``(status, json_body)``.  Errors are always
    ``{"error": {"code", "message"}}``.
    """
    started = time.perf_counter()
    try:
        if not isinstance(body, dict):
            raise InvalidRequest("request body must be a JSON object")
        model_id = _resolve_model_id(body, registry)
        adapter = _get_adapter(registry, model_id)
        try:
            raw_caps = adapter.capabilities()
        except SystemOneError:
            raise
        except Exception as exc:
            raise ModelConfigError(
                f"model {model_id!r} capabilities() failed: {type(exc).__name__}: {exc}"
            ) from exc
        if not isinstance(raw_caps, Mapping):
            raise ModelConfigError(f"model {model_id!r} capabilities() must return a mapping")
        caps = _parse_capabilities(raw_caps, model_id)

        if "state" not in body:
            raise InvalidRequest("state is required")
        state = body["state"]
        if state is None and not caps.null_state:
            raise UnsupportedCapability(
                f"model {model_id!r} does not support state=null (media-only requests)"
            )
        if not isinstance(state, (str, dict, list)):
            raise InvalidRequest("state must be a string, object or array")
        # Request-work limits are enforced before any heavy planning/tokenizing.
        limit_utils.check_state_bytes(state, caps.limits)
        limit_utils.check_request_bytes(body, caps.limits)
        _check_top_level(body, caps, model_id)
        request = _parse_request(body, model_id, caps)

        t_plan = time.perf_counter()
        score_request, plan_state = adapter.plan(request)
        plan_ms = (time.perf_counter() - t_plan) * 1000.0

        is_set_readout = caps.readout == "set"
        if is_set_readout:
            if not isinstance(score_request, SetScoreRequest):
                raise EngineError(
                    f"model {model_id!r} declares readout 'set' but adapter.plan() did not return a SetScoreRequest"
                )
            limit_utils.check_row_count(len(score_request.sets), caps.limits)
        else:
            if not isinstance(score_request, ScoreRequest):
                raise EngineError(
                    f"model {model_id!r} declares readout 'rows' but adapter.plan() did not return a ScoreRequest"
                )
            # max_rows bounds rows; slots per row are bounded by the engine's
            # score_max_slots (SERR too_long -> 413).
            limit_utils.check_row_count(len(score_request.rows), caps.limits)

        backend = _get_backend(backends, model_id, readout=caps.readout)
        try:
            backend_desc = backend.describe()
        except SystemOneError:
            raise
        except Exception as exc:
            raise EngineError(f"backend describe failed: {type(exc).__name__}: {exc}") from exc
        if not isinstance(backend_desc, Mapping):
            raise EngineError("backend describe() must return a mapping")
        max_context = backend_desc.get("max_context")
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
            raise EngineError("backend describe() must provide a positive integer max_context")

        prefix_len = len(score_request.prefix_ids)
        if is_set_readout:
            set_limits = _set_limits(backend_desc)
            if len(score_request.sets) > set_limits.max_sets_per_request:
                raise RequestTooLarge(
                    f"too many sets: {len(score_request.sets)}, setscore_max_sets is "
                    f"{set_limits.max_sets_per_request}"
                )
            for set_i, row in enumerate(score_request.sets):
                if len(row.q_lens) > set_limits.max_questions_per_set:
                    raise RequestTooLarge(
                        f"set {set_i} has {len(row.q_lens)} questions, exceeding setscore_max_questions "
                        f"{set_limits.max_questions_per_set}"
                    )
                if len(row.slots) > set_limits.max_slots_per_set:
                    raise RequestTooLarge(
                        f"set {set_i} has {len(row.slots)} slots, exceeding setscore_max_slots "
                        f"{set_limits.max_slots_per_set}"
                    )
                for slot_i, candidates in enumerate(row.candidate_ids):
                    if len(candidates) > set_limits.max_candidates_per_slot:
                        raise RequestTooLarge(
                            f"set {set_i} slot {slot_i} has {len(candidates)} candidates, exceeding "
                            f"setscore_max_candidates {set_limits.max_candidates_per_slot}"
                        )
                set_len = prefix_len + len(row.suffix_ids)
                if set_len > set_limits.max_tokens_per_set:
                    raise StateTooLong(
                        f"set {set_i} has {set_len} tokens, exceeding setscore_max_tokens "
                        f"{set_limits.max_tokens_per_set}"
                    )
                if set_len > max_context:
                    raise StateTooLong(
                        f"set {set_i} has {set_len} tokens, exceeding backend max_context {max_context}"
                    )
            if not callable(getattr(backend, "score_set", None)):
                raise ModelNotLoaded(
                    f"backend for model {model_id!r} does not support SETSCORE"
                )
            t_score = time.perf_counter()
            try:
                logits = backend.score_set(score_request)
            except SystemOneError:
                raise
            except Exception as exc:
                raise EngineError(f"backend score failed: {type(exc).__name__}: {exc}") from exc
            score_ms = (time.perf_counter() - t_score) * 1000.0
            _validate_set_logits(score_request, logits)
        else:
            for row_i, row in enumerate(score_request.rows):
                row_len = prefix_len + len(row.suffix_ids)
                if row_len > max_context:
                    raise StateTooLong(
                        f"row {row_i} has {row_len} tokens, exceeding backend max_context {max_context}"
                    )

            t_score = time.perf_counter()
            try:
                logits = backend.score(score_request)
            except SystemOneError:
                raise
            except Exception as exc:
                raise EngineError(f"backend score failed: {type(exc).__name__}: {exc}") from exc
            score_ms = (time.perf_counter() - t_score) * 1000.0
            _validate_logits(score_request, logits)
        try:
            answers = adapter.read(plan_state, logits)
        except SystemOneError:
            raise
        except Exception as exc:
            raise EngineError(f"adapter read failed: {type(exc).__name__}: {exc}") from exc

        latency_ms = (time.perf_counter() - started) * 1000.0
        answers_map = answers.as_dict() if isinstance(answers, Answers) else dict(answers)
        adapter_desc = _adapter_describe(adapter, model_id)

        def _identity(key: str, fallback: Any) -> Any:
            value = adapter_desc.get(key)
            return fallback if value is None else value

        model_version_label = _identity("model_version_label", caps.model_version_label)
        config_sha256 = _identity("config_sha256", caps.config_sha256)
        tokenizer_sha256 = _identity("tokenizer_sha256", caps.tokenizer_sha256)
        state_tokens_used = score_request.state_tokens_used
        if state_tokens_used is None:
            state_tokens_used = prefix_len
        state_tokens = score_request.state_tokens
        if state_tokens is None:
            state_tokens = state_tokens_used
        if is_set_readout:
            input_tokens = sum(
                len(score_request.prefix_ids) + len(row.suffix_ids) for row in score_request.sets
            )
            row_count = len(score_request.sets)
        else:
            input_tokens = unique_tokens_for_rows(score_request.prefix_ids, score_request.rows)
            row_count = len(score_request.rows)
        payload = {
            "model": model_id,
            "answers": answers_map,
            "usage": {
                "input_tokens": input_tokens,
                "output_tokens": 0,
            },
            "x_tintero": {
                "backend": backend_desc.get("name", type(backend).__name__),
                "simulated": bool(backend_desc.get("simulated", False)),
                "model_version_label": model_version_label,
                "config_sha256": config_sha256,
                "tokenizer_sha256": tokenizer_sha256,
                "state_tokens": int(state_tokens),
                "state_tokens_used": int(state_tokens_used),
                "state_truncated": bool(score_request.state_truncated),
                "latency_ms": round(latency_ms, 3),
                "plan_ms": round(plan_ms, 3),
                "score_ms": round(score_ms, 3),
                "rows": row_count,
            },
        }
        engine_timings = getattr(backend, "last_timings", None)
        if isinstance(engine_timings, Mapping):
            prefill_ms = engine_timings.get("prefill_ms")
            timing_key = "rows_ms"
            rows_ms = engine_timings.get("rows_ms")
            if rows_ms is None and is_set_readout:
                timing_key = "sets_ms"
                rows_ms = engine_timings.get("sets_ms")
            if (isinstance(prefill_ms, (int, float)) and not isinstance(prefill_ms, bool)
                    and isinstance(rows_ms, (int, float)) and not isinstance(rows_ms, bool)
                    and math.isfinite(prefill_ms) and math.isfinite(rows_ms)):
                payload["x_tintero"]["engine_timings"] = {
                    "prefill_ms": float(prefill_ms),
                    timing_key: float(rows_ms),
                }
        if include_logits_enabled():
            payload["x_tintero"]["logits"] = logits
        return 200, payload
    except SystemOneError as exc:
        return _error_response(exc)
    except Exception as exc:  # never leak a traceback through the request boundary
        return _error_response(EngineError(f"{type(exc).__name__}: {exc}"))
