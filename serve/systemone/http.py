"""HTTP glue for Tintero's ``POST /v1/systemone`` and decision-model discovery.

Keeps the standard-library HTTP handler in ``serve/server.py`` thin:

* the request body limit is enforced while reading, **before** JSON parsing
  (413 ``request_too_large``);
* malformed JSON is a 400 ``invalid_request``;
* every response uses the exact ``{"error": {"code", "message"}}`` shape produced
  by :func:`serve.systemone.api.handle_systemone`;
* JSON response headers match the other ``/v1/*`` routes, and CORS headers are
  added by the server handler's ``end_headers`` override (so ``/v1/systemone``
  behaves exactly like the rest of ``/v1/``);
* ``/v1/models`` decision entries expose the adapter's ``capabilities()`` and
  ``describe()`` plus the backend's ``describe()`` (including ``simulated``).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping

from .api import handle_systemone, select_model_id
from .errors import EngineError, InvalidRequest, ModelNotLoaded, RequestTooLarge, SystemOneError
from .types import Limits

DEFAULT_MAX_REQUEST_BYTES = Limits().max_request_bytes
DEFAULT_MAX_REQUESTS = 16
DEFAULT_BODY_READ_TIMEOUT_S = 5.0
GENERIC_ENGINE_ERROR_MESSAGE = "internal engine error"


def _log_internal_error(where: str, exc: BaseException) -> None:
    print(f"[tintero] System One {where}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)


def _public_response(status: int, payload: Mapping) -> tuple[int, dict]:
    """Return a client-safe response; detailed engine errors stay in the server log."""
    err = payload.get("error") if isinstance(payload, Mapping) else None
    if status == 500 and isinstance(err, dict) and err.get("code") == "engine_error":
        detail = err.get("message", "")
        if detail and detail != GENERIC_ENGINE_ERROR_MESSAGE:
            _log_internal_error("engine_error", RuntimeError(str(detail)))
        return status, {"error": {"code": "engine_error", "message": GENERIC_ENGINE_ERROR_MESSAGE}}
    return status, dict(payload) if isinstance(payload, Mapping) else payload


def read_limited_body(handler, limit: int) -> bytes:
    """Read the HTTP request body, rejecting anything over ``limit`` before parsing.

    Mirrors the server's own ``_body`` framing (Content-Length or chunked), but
    raises System One errors so the endpoint answers with the systemone error JSON.
    """
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise RequestTooLarge("the System One request body limit is invalid")
    te = handler.headers.get("Transfer-Encoding", "") or ""
    if te.split(",")[-1].strip().lower() == "chunked":
        parts: list[bytes] = []
        total = 0
        while True:
            line = handler.rfile.readline(1025)
            try:
                size = int(line.split(b";", 1)[0].strip(), 16)
            except ValueError:
                raise InvalidRequest("malformed chunked request body") from None
            if size < 0 or not line.endswith(b"\n"):
                raise InvalidRequest("malformed chunked request body")
            if size == 0:
                for _ in range(64):
                    if handler.rfile.readline(8193).strip() == b"":
                        break
                return b"".join(parts)
            total += size
            if total > limit:
                handler.close_connection = True
                raise RequestTooLarge(
                    f"the request body is larger than {limit} bytes (max_request_bytes)"
                )
            piece = handler.rfile.read(size)
            if len(piece) != size or handler.rfile.read(2) != b"\r\n":
                raise InvalidRequest("malformed chunked request body")
            parts.append(piece)
    try:
        length = int(handler.headers.get("Content-Length", 0))
    except (TypeError, ValueError):
        raise InvalidRequest("invalid Content-Length") from None
    if length < 0:
        raise InvalidRequest("invalid Content-Length")
    if length > limit:
        handler.close_connection = True
        raise RequestTooLarge(
            f"the request body is larger than {limit} bytes (max_request_bytes)"
        )
    return handler.rfile.read(length)


def parse_json_body(raw: bytes):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise InvalidRequest(f"request body is not valid UTF-8: {exc}") from None
    try:
        return json.loads(text)
    except (TypeError, ValueError) as exc:
        raise InvalidRequest(f"malformed JSON: {exc}") from None


def _handle_payload_object(body, registry, backends):
    try:
        if not backends:
            raise ModelNotLoaded("no System One decision model is loaded")
        status, payload = handle_systemone(body, registry, backends)
        return _public_response(status, payload)
    except SystemOneError as exc:
        return _public_response(exc.status, exc.to_json())
    except Exception as exc:
        _log_internal_error("unexpected error", exc)
        err = EngineError(GENERIC_ENGINE_ERROR_MESSAGE)
        return err.status, err.to_json()


def handle_systemone_payload(raw: bytes, registry, backends):
    """Body bytes -> ``(status, json_body)``, with all errors in systemone shape."""
    try:
        body = parse_json_body(raw)
    except SystemOneError as exc:
        return exc.status, exc.to_json()
    except Exception as exc:
        _log_internal_error("body parse failed", exc)
        err = EngineError(GENERIC_ENGINE_ERROR_MESSAGE)
        return err.status, err.to_json()
    return _handle_payload_object(body, registry, backends)


def _read_body_with_timeout(handler, limit: int) -> bytes:
    conn = getattr(handler, "connection", None)
    previous = None
    if conn is not None and hasattr(conn, "gettimeout"):
        try:
            previous = conn.gettimeout()
            conn.settimeout(DEFAULT_BODY_READ_TIMEOUT_S)
        except OSError:
            conn = None
    try:
        return read_limited_body(handler, limit)
    except TimeoutError:
        handler.close_connection = True
        raise InvalidRequest("timed out reading request body") from None
    finally:
        if conn is not None and previous is not None:
            try:
                conn.settimeout(previous)
            except OSError:
                pass


def write_json(handler, status: int, payload: dict) -> None:
    """Write a JSON response with the same headers as the server's ``_json``."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json")
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _http_model_id(body, registry):
    """The model id a parsed body selects, for per-model limits/admission (None if unresolved)."""
    return select_model_id(body, registry)


def handle_systemone_http(handler, registry, backends, *, limit: int,
                          admission=None, max_requests: int = DEFAULT_MAX_REQUESTS,
                          model_limits: Mapping[str, int] | None = None,
                          model_admissions: Mapping[str, object] | None = None,
                          model_max_requests: Mapping[str, int] | None = None,
                          model_labels: Mapping[str, str] | None = None) -> None:
    """Serve one ``POST /v1/systemone`` request on a BaseHTTPRequestHandler.

    Reading/validating the request body happens before taking an admission slot,
    with a short body-read timeout, so a slow-body client cannot occupy every
    slot or hold it while trickling bytes.

    With several decision models configured, ``model_limits`` maps each model id
    to its raw body byte limit (the read limit is the largest of them) and
    ``model_admissions`` / ``model_max_requests`` hold that model's admission
    semaphore and limit.  The single-model ``limit``/``admission``/``max_requests``
    path is unchanged.
    """
    try:
        raw = _read_body_with_timeout(handler, limit)
        body = parse_json_body(raw)
        if not isinstance(body, dict):
            raise InvalidRequest("request body must be a JSON object")
    except SystemOneError as exc:
        write_json(handler, exc.status, exc.to_json())
        return
    except Exception as exc:  # never leak a traceback through the request boundary
        _log_internal_error("request body failed", exc)
        err = EngineError(GENERIC_ENGINE_ERROR_MESSAGE)
        write_json(handler, err.status, err.to_json())
        return

    chosen_admission = admission
    chosen_max_requests = max_requests
    if model_limits or model_admissions is not None:
        model_id = _http_model_id(body, registry)
        if model_limits and model_id in model_limits:
            model_limit = model_limits[model_id]
            if len(raw) > model_limit:
                handler.close_connection = True
                err = RequestTooLarge(
                    f"the request body is larger than {model_limit} bytes (max_request_bytes)"
                )
                write_json(handler, err.status, err.to_json())
                return
        if model_admissions is not None:
            if model_id is not None and model_id in model_admissions:
                chosen_admission = model_admissions[model_id]
                chosen_max_requests = (model_max_requests or {}).get(model_id, max_requests)
            else:
                # Unknown or missing model: let handle_systemone produce its existing error.
                chosen_admission = None

    admitted = False
    if chosen_admission is not None:
        if not chosen_admission.acquire(blocking=False):
            # No overloaded code exists in errors.py yet; ModelNotLoaded is the closest
            # stable 503 shape and the message names the future code.
            model_id = _http_model_id(body, registry)
            label = (model_labels or {}).get(model_id) if model_id is not None else None
            ref = (f"{label}.max_requests, model {model_id!r}" if label else "decision.max_requests")
            err = ModelNotLoaded(
                f"System One is busy: {chosen_max_requests} request(s) already in flight or queued "
                f"({ref}); retry shortly "
                "(candidate for a future overloaded error code)"
            )
            handler.close_connection = True
            write_json(handler, err.status, err.to_json())
            return
        admitted = True
    try:
        status, payload = _handle_payload_object(body, registry, backends)
        write_json(handler, status, payload)
    finally:
        if admitted:
            chosen_admission.release()


def systemone_model_entries(registry, backends) -> list[dict]:
    """Additive ``/v1/models`` entries for configured decision models."""
    if not backends:
        return []
    if registry is not None:
        lister = getattr(registry, "model_ids", None)
        ids = list(lister()) if callable(lister) else []
    else:
        ids = []
    if not ids and isinstance(backends, Mapping):
        ids = list(backends.keys())
    entries: list[dict] = []
    for model_id in ids:
        if isinstance(backends, Mapping):
            backend = backends.get(model_id)
        else:
            backend = backends
        if backend is None:
            continue
        try:
            caps: dict = {}
            adapter_desc: dict = {}
            if registry is not None:
                adapter = registry.get(model_id)
                capabilities = getattr(adapter, "capabilities", None)
                if callable(capabilities):
                    raw_caps = capabilities()
                    caps = dict(raw_caps) if isinstance(raw_caps, Mapping) else {}
                describe = getattr(adapter, "describe", None)
                if callable(describe):
                    raw_desc = describe()
                    adapter_desc = dict(raw_desc) if isinstance(raw_desc, Mapping) else {}
            describe_status = getattr(backend, "describe_status", None)
            if callable(describe_status):
                backend_desc = dict(describe_status())
            else:
                backend_desc = dict(backend.describe())
        except Exception as exc:
            entries.append({
                "id": model_id,
                "object": "model",
                "status": {"value": "error"},
                "error": {"code": getattr(exc, "code", "model_config_error"), "message": str(exc)},
            })
            continue
        max_context = backend_desc.get("max_context")
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
            max_context = 0
        entries.append({
            "id": model_id,
            "object": "model",
            "status": {"value": "loaded"},
            "meta": {"n_ctx": max_context},
            "context_length": max_context,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
            "capabilities": caps,
            "adapter": adapter_desc,
            "backend": backend_desc,
            "simulated": bool(backend_desc.get("simulated", False)),
        })
    return entries
