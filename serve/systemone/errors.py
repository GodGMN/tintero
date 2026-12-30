"""Stable error vocabulary for the System One API layer.

Each exception carries a stable machine-readable ``code`` and an HTTP-like
``status``.  The framework-free ``handle_systemone`` turns them into
``{"error": {"code", "message"}}`` responses.
"""

from __future__ import annotations


class SystemOneError(Exception):
    """Base class for errors that map to an API response."""

    code: str = "engine_error"
    status: int = 500

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message

    def to_json(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


class InvalidRequest(SystemOneError):
    """Malformed or semantically invalid request body (HTTP 400)."""

    code = "invalid_request"
    status = 400


class UnsupportedCapability(SystemOneError):
    """A feature/key/type the selected model or adapter does not support (HTTP 400)."""

    code = "unsupported_capability"
    status = 400


class StateTooLong(SystemOneError):
    """The state itself or a planned row exceeds the model context (HTTP 413)."""

    code = "state_too_long"
    status = 413


class RequestTooLarge(SystemOneError):
    """Request/question/row limits exceeded (HTTP 413, matches decider-ai check_size)."""

    code = "request_too_large"
    status = 413


class ModelNotLoaded(SystemOneError):
    """The requested model has no registered adapter/backend loaded (HTTP 503)."""

    code = "model_not_loaded"
    status = 503


class ModelConfigError(SystemOneError):
    """Adapter construction/configuration failed for the selected model (HTTP 503)."""

    code = "model_config_error"
    status = 503


class EngineError(SystemOneError):
    """Unexpected backend/engine failure (HTTP 500)."""

    code = "engine_error"
    status = 500
