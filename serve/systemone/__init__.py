"""Tintero System One: isolated, pure-Python planning/readout core.

No HTTP endpoint and no native code lives here (SO-M02a).  The package turns a
TypeSafe/decider-ai style ``/v1/systemone`` request into scoring rows of token
ids/slots/candidate ids, and turns raw FP32 logits from a
:class:`~serve.systemone.backend.DecisionBackend` back into decider-format
answers.
"""

from .adapter import DecisionAdapter
from .api import handle_systemone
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
from .fake_backend import FakeBackend
from .registry import ModelRegistry, default_registry
from .types import (
    Answers,
    Limits,
    ParsedRequest,
    Question,
    ScoreRequest,
    ScoreRow,
    SetLimits,
    SetRow,
    SetScoreRequest,
    SystemOneRequest,
)

__all__ = [
    "Answers",
    "DecisionAdapter",
    "DecisionBackend",
    "EngineError",
    "FakeBackend",
    "InvalidRequest",
    "Limits",
    "ModelConfigError",
    "ModelNotLoaded",
    "ModelRegistry",
    "ParsedRequest",
    "Question",
    "RequestTooLarge",
    "ScoreRequest",
    "ScoreRow",
    "SetLimits",
    "SetRow",
    "SetScoreRequest",
    "StateTooLong",
    "SystemOneError",
    "SystemOneRequest",
    "UnsupportedCapability",
    "default_registry",
    "handle_systemone",
]
