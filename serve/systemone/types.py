"""Core data types shared by the System One adapters, API and backends."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Limits:
    """Per-request work limits, enforced before heavy planning/tokenization."""

    max_request_bytes: int = 4 * 1024 * 1024
    max_state_bytes: int = 4 * 1024 * 1024
    max_questions: int = 64
    max_rows: int = 512


@dataclass(frozen=True)
class SetLimits:
    """SETSCORE v1 per-request work limits (advertised by an engine as ``setscore_max_*``).

    ``max_questions_per_set`` and ``max_slots_per_set`` bound one packed set;
    ``max_candidates_per_slot`` bounds one candidate list; ``max_sets_per_request``
    bounds the number of ``set=`` entries; ``max_tokens_per_set`` bounds
    ``len(prefix) + len(suffix)`` for any one set.
    """

    max_questions_per_set: int = 16
    max_slots_per_set: int = 256
    max_candidates_per_slot: int = 1024
    max_sets_per_request: int = 512
    # 128000 is a provisional engine limit, not a model property.
    max_tokens_per_set: int = 128000


@dataclass(frozen=True)
class Question:
    """One parsed System One question.

    ``type`` is the adapter-canonical question type (core normalizes aliases
    declared in ``capabilities()``).  ``instructions`` and ``criteria`` keep
    the raw request values; ``params`` carries extensible type-specific fields
    declared by the adapter's per-type allowed keys (for example ``range``,
    ``step`` or ``unit`` on an adapter that supports them).
    ``isolated`` mirrors decider-ai's per-question ``isolated`` flag.
    """

    id: str
    type: str
    instructions: Any = ""
    criteria: Any = None
    isolated: bool = True
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ParsedRequest:
    """A validated System One request, before adapter-specific planning."""

    model: str | None
    state: Any
    questions: tuple[Question, ...]
    independent: bool = True
    abstain_below: float = 0.0
    max_state_tokens: int | None = None
    layout: str = "state_first"
    isolated: bool | None = None
    extra_options: dict[str, Any] = field(default_factory=dict)

    @property
    def question_map(self) -> dict[str, Question]:
        return {q.id: q for q in self.questions}


# Convenience alias; the task vocabulary calls this the parsed request too.
SystemOneRequest = ParsedRequest


@dataclass(init=False)
class ScoreRow:
    """One scoring row: suffix ids after the shared prefix, slots and candidates.

    ``suffix_ids`` holds only the tokens after ``ScoreRequest.prefix_ids``
    (the state prefix is tokenized once and shared by every row).  ``slots``
    are absolute positions in the full row (``prefix_ids + suffix_ids``).
    ``candidate_ids[j]`` is the ordered list of candidate token ids for slot
    ``j``.  ``ids`` derives the raw full row ids for tests; backend code should
    use the shared prefix plus ``suffix_ids`` without materializing copies.
    """

    suffix_ids: list[int]
    slots: list[int]
    candidate_ids: list[list[int]]
    prefix_ids: list[int] = field(default_factory=list, repr=False, compare=False)

    def __init__(
        self,
        suffix_ids: list[int] | None = None,
        slots: list[int] | None = None,
        candidate_ids: list[list[int]] | None = None,
        prefix_ids: list[int] | None = None,
        *,
        ids: list[int] | None = None,
    ):
        if ids is not None:
            if suffix_ids is not None:
                raise TypeError("pass either ids or suffix_ids, not both")
            suffix_ids = ids
        self.suffix_ids = list(suffix_ids) if suffix_ids is not None else []
        self.slots = list(slots) if slots is not None else []
        self.candidate_ids = list(candidate_ids) if candidate_ids is not None else []
        self.prefix_ids = prefix_ids if prefix_ids is not None else []

    @property
    def ids(self) -> list[int]:
        """Raw full row ids (prefix + suffix), derived on demand for tests."""
        if self.prefix_ids:
            return list(self.prefix_ids) + self.suffix_ids
        return list(self.suffix_ids)


@dataclass(init=False)
class ScoreRequest:
    """The backend contract: shared prefix ids, per-row suffixes and metadata.

    ``prefix_ids`` is the state prefix tokenized once and shared by all rows.
    Each row carries only its suffix, so a backend can prefill ``prefix_ids``
    once and fork the state for every row.  ``prefix_len`` is a read-only
    convenience property derived from ``prefix_ids`` (passing a legacy
    ``prefix_len`` argument raises ``TypeError``).
    """

    prefix_ids: list[int]
    rows: list[ScoreRow]
    state_tokens: int | None
    state_tokens_used: int | None
    state_truncated: bool

    def __init__(
        self,
        rows: list[ScoreRow] | None = None,
        prefix_ids: list[int] | None = None,
        *,
        state_tokens: int | None = None,
        state_tokens_used: int | None = None,
        state_truncated: bool = False,
    ):
        self.prefix_ids = prefix_ids if prefix_ids is not None else []
        self.rows = list(rows) if rows is not None else []
        self.state_tokens = state_tokens
        self.state_tokens_used = state_tokens_used
        self.state_truncated = bool(state_truncated)

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_ids)

    def full_ids(self, row_or_index: ScoreRow | int) -> list[int]:
        row = self.rows[row_or_index] if isinstance(row_or_index, int) else row_or_index
        if self.prefix_ids:
            return list(self.prefix_ids) + row.suffix_ids
        return list(row.suffix_ids)


@dataclass(init=False)
class SetRow:
    """One packed question set of a SETSCORE request.

    ``suffix_ids`` holds the tokens after the shared ``SetScoreRequest.prefix_ids``.
    ``q_lens`` partitions the suffix into consecutive question scopes in request
    order (all positive, summing to ``len(suffix_ids)``). ``slots`` are absolute
    positions in ``prefix_ids + suffix_ids``, strictly increasing.
    ``candidate_ids[j]`` is the ordered candidate token-id list for slot ``j``.
    """

    suffix_ids: list[int]
    q_lens: list[int]
    slots: list[int]
    candidate_ids: list[list[int]]
    prefix_ids: list[int] = field(default_factory=list, repr=False, compare=False)

    def __init__(
        self,
        suffix_ids: list[int] | None = None,
        q_lens: list[int] | None = None,
        slots: list[int] | None = None,
        candidate_ids: list[list[int]] | None = None,
        prefix_ids: list[int] | None = None,
        *,
        ids: list[int] | None = None,
    ):
        if ids is not None:
            if suffix_ids is not None:
                raise TypeError("pass either ids or suffix_ids, not both")
            suffix_ids = ids
        self.suffix_ids = list(suffix_ids) if suffix_ids is not None else []
        self.q_lens = list(q_lens) if q_lens is not None else []
        self.slots = list(slots) if slots is not None else []
        self.candidate_ids = list(candidate_ids) if candidate_ids is not None else []
        self.prefix_ids = prefix_ids if prefix_ids is not None else []

    @property
    def ids(self) -> list[int]:
        """Raw full set ids (prefix + suffix), derived on demand for tests."""
        if self.prefix_ids:
            return list(self.prefix_ids) + self.suffix_ids
        return list(self.suffix_ids)


@dataclass(init=False)
class SetScoreRequest:
    """The SETSCORE v1 backend contract: shared prefix, packed sets and metadata.

    Each set is a list of ``SetRow``s; every set is one independent forward pass
    over ``prefix_ids + set.suffix_ids`` and the shared prefix is not snapshotted.
    """

    prefix_ids: list[int]
    sets: list[SetRow]
    state_tokens: int | None
    state_tokens_used: int | None
    state_truncated: bool

    def __init__(
        self,
        sets: list[SetRow] | None = None,
        prefix_ids: list[int] | None = None,
        *,
        state_tokens: int | None = None,
        state_tokens_used: int | None = None,
        state_truncated: bool = False,
    ):
        self.prefix_ids = prefix_ids if prefix_ids is not None else []
        self.sets = list(sets) if sets is not None else []
        self.state_tokens = state_tokens
        self.state_tokens_used = state_tokens_used
        self.state_truncated = bool(state_truncated)

    @property
    def prefix_len(self) -> int:
        return len(self.prefix_ids)

    def full_ids(self, set_row_or_index: SetRow | int) -> list[int]:
        row = self.sets[set_row_or_index] if isinstance(set_row_or_index, int) else set_row_or_index
        if self.prefix_ids:
            return list(self.prefix_ids) + row.suffix_ids
        return list(row.suffix_ids)


@dataclass(eq=False)
class Answers(Mapping[str, dict[str, Any]]):
    """Decider-format answers keyed by question id.

    Behaves like a read-only mapping (``answers[id]``, ``.items()``, equality
    with a plain dict) and also exposes the wrapped mapping as ``.answers``.
    """

    answers: dict[str, dict[str, Any]] = field(default_factory=dict)

    def __getitem__(self, key: str) -> dict[str, Any]:
        return self.answers[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self.answers)

    def __len__(self) -> int:
        return len(self.answers)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, Answers):
            return self.answers == other.answers
        return self.answers == other

    def __repr__(self) -> str:
        return f"Answers({self.answers!r})"

    def as_dict(self) -> dict[str, dict[str, Any]]:
        return dict(self.answers)
