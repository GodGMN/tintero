"""Wire format of the native ``SETSCORE`` command (contract v1, additive).

This module is the executable spec for ``SETSCORE`` (documented in the
SETSCORE section of ``docs/systemone/CONTRACT.md``).  It is independent of the frozen v2 ``SCORE`` codec in
``serve/systemone/wire.py``; v2 behaviour is untouched.

Request, one line::

    SETSCORE rid=<rid> v=1 prefix=<ids> set=<q_lens>/<slots>/<candidates>/<suffix> [set=...]

* ``rid``: decimal digits (``[0-9]{1,18}``), unique per engine process.
* ``ids`` and ``suffix``: non-empty lists of comma-separated token ids.
* ``q_lens``: comma-separated positive question token counts; their sum equals
  the suffix length and their count is the number of questions in the set.
* ``slots``: comma-separated ABSOLUTE positions in ``prefix + suffix``, strictly
  increasing.
* ``candidates``: one comma-separated id list per slot, lists joined by ``;``.

Responses, in order::

    SL <rid> <set> <k> <logit>,<logit>,...        one per (set, slot); <k> is the slot's
                                                  INDEX in the set (0-based), sets ascending, then k ascending
    SDONE <rid> sets=<n> prefix_tokens=<n> set_tokens=<n> prefill_ms=<f> sets_ms=<f>
    SERR <rid> <code> <message>                   instead of SDONE, possibly after some SL lines
                                                  (the client discards them); nothing follows it

``prefix_tokens`` is ``len(prefix)``; ``set_tokens`` is the sum of the sets'
suffix lengths.  The decoder checks ``sets`` only.

Logits are IEEE float32 values written as C99 hex floats (``%a`` of the value
promoted to double), so they round-trip bit-exactly through ``float.fromhex``.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Iterable

from .types import SetScoreRequest
from .wire import ERROR_CODES, WireError, format_logit

VERSION = 1
_RID = re.compile(r"^[0-9]{1,18}$")


def _csv(ids: Iterable[int]) -> str:
    try:
        values = list(ids)
    except TypeError:
        raise WireError("invalid_request", f"token id list {ids!r} is not iterable") from None
    out = []
    for i in values:
        if isinstance(i, bool) or not isinstance(i, int) or i < 0:
            raise WireError("invalid_request", f"token id {i!r} is not a non-negative integer")
        out.append(str(i))
    return ",".join(out) if out else "-"


def _valid_int(value: object) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def _validate_request(request: SetScoreRequest) -> int:
    """Validate SETSCORE structural rules shared by encode/decode.

    Every slot must be at or after ``len(prefix)``.  ``q_lens`` partitions the
    suffix into question spans; every question must have at least one slot inside
    its span and its last slot must be its last token (reference ``pack_set``'s
    ``offsets[-1] == 0`` rule).  Returns ``len(prefix)``.
    """
    if not request.sets:
        raise WireError("invalid_request", "a SETSCORE request needs at least one set")
    prefix_len = len(request.prefix_ids)
    if not prefix_len:
        raise WireError("invalid_request", "prefix must not be empty")
    for index, row in enumerate(request.sets):
        if not row.q_lens:
            raise WireError("invalid_request", f"set {index}: q_lens must not be empty")
        q_lens_total = 0
        for q in row.q_lens:
            if not _valid_int(q) or q < 1:
                raise WireError("invalid_request", f"set {index}: q_lens entries must be positive integers")
            q_lens_total += q
        if q_lens_total != len(row.suffix_ids):
            raise WireError(
                "invalid_request",
                f"set {index}: q_lens sum {q_lens_total} does not match suffix length {len(row.suffix_ids)}",
            )
        if not row.slots or len(row.slots) != len(row.candidate_ids):
            raise WireError(
                "invalid_request", f"set {index}: needs one candidate list per slot and at least one slot"
            )
        total = prefix_len + len(row.suffix_ids)
        for slot in row.slots:
            if not _valid_int(slot) or not prefix_len <= slot < total:
                raise WireError(
                    "invalid_request",
                    f"set {index}: slot {slot!r} outside {prefix_len}..{total - 1} "
                    f"(slots must be >= len(prefix) and < len(prefix)+len(suffix))",
                )
        if any(a >= b for a, b in zip(row.slots, row.slots[1:])):
            raise WireError("invalid_request", f"set {index}: slots must be strictly increasing")
        if any(not candidates for candidates in row.candidate_ids):
            raise WireError("invalid_request", f"set {index}: empty candidate list")

        cursor = prefix_len
        slot_index = 0
        for q_index, q_len in enumerate(row.q_lens):
            end = cursor + q_len - 1
            if slot_index >= len(row.slots) or row.slots[slot_index] > end:
                raise WireError(
                    "invalid_request", f"set {index}: question {q_index} has no answer slot in its span"
                )
            last_span_slot = None
            while slot_index < len(row.slots) and row.slots[slot_index] <= end:
                if row.slots[slot_index] < cursor:
                    raise WireError(
                        "invalid_request",
                        f"set {index}: slot {row.slots[slot_index]} outside question {q_index} span",
                    )
                last_span_slot = row.slots[slot_index]
                slot_index += 1
            if last_span_slot != end:
                raise WireError(
                    "invalid_request",
                    f"set {index}: question {q_index} last slot {last_span_slot} must end at "
                    f"its last token {end}",
                )
            cursor = end + 1
        if slot_index != len(row.slots):
            raise WireError("invalid_request", f"set {index}: slot outside question spans")
    return prefix_len


def encode_set_score(rid: str, request: SetScoreRequest) -> str:
    """The ``SETSCORE`` line for ``request`` (no trailing newline)."""
    if not isinstance(rid, str) or not _RID.match(rid):
        raise WireError("invalid_request", f"rid {rid!r} must match {_RID.pattern}")
    _validate_request(request)
    parts = [f"SETSCORE rid={rid} v={VERSION} prefix={_csv(request.prefix_ids)}"]
    for row in request.sets:
        q_lens = ",".join(str(q) for q in row.q_lens)
        cands = ";".join(_csv(c) for c in row.candidate_ids)
        parts.append(f"set={q_lens}/{_csv(row.slots)}/{cands}/{_csv(row.suffix_ids)}")
    return " ".join(parts)


@dataclass
class SetScoreTimings:
    sets: int
    prefix_tokens: int
    set_tokens: int
    prefill_ms: float
    sets_ms: float


def decode_set_score(
    rid: str, request: SetScoreRequest, lines: Iterable[str]
) -> tuple[list[list[list[float]]], SetScoreTimings]:
    """Read response lines for ``rid`` into ``logits[set][slot][candidate]``.

    Lines of other request ids must already be filtered out by the transport.
    Raises :class:`WireError` (never another exception) on ``SERR``, a malformed,
    missing, duplicated or misordered ``SL`` line, a wrong candidate count, a
    non-finite logit or a missing or malformed ``SDONE``.
    """
    _validate_request(request)
    expected = [(s, k) for s, row in enumerate(request.sets) for k in range(len(row.slots))]
    logits: list[list[list[float]]] = [[[] for _ in row.slots] for row in request.sets]
    seen = 0
    for raw in lines:
        if not isinstance(raw, str):
            raise WireError("engine_error", f"non-string response line: {raw!r}")
        line = raw.rstrip("\r\n")
        kind, _, rest = line.partition(" ")
        if kind == "SERR":
            got_rid, _, tail = rest.partition(" ")
            code, _, message = tail.partition(" ")
            if got_rid != rid:
                raise WireError("engine_error", f"SERR for rid {got_rid!r}, expected {rid!r}")
            raise WireError(code if code in ERROR_CODES else "engine_error", message or code or "SERR without code")
        if kind == "SL":
            fields = rest.split(" ")
            if len(fields) != 4 or fields[0] != rid:
                raise WireError("engine_error", f"malformed SL line: {line[:200]!r}")
            try:
                set_index, slot_index = int(fields[1]), int(fields[2])
            except (ValueError, OverflowError) as e:
                raise WireError("engine_error", f"malformed SL line: {line[:200]!r}") from e
            if seen >= len(expected) or (set_index, slot_index) != expected[seen]:
                raise WireError(
                    "engine_error",
                    f"unexpected SL set={set_index} slot={slot_index} at position {seen}",
                )
            try:
                values = [float.fromhex(v) for v in fields[3].split(",")]
            except (ValueError, OverflowError) as e:
                raise WireError("engine_error", f"malformed SL line: {line[:200]!r}") from e
            want = len(request.sets[set_index].candidate_ids[slot_index])
            if len(values) != want:
                raise WireError(
                    "engine_error",
                    f"set {set_index} slot {slot_index}: {len(values)} logits for {want} candidates",
                )
            if not all(math.isfinite(v) for v in values):
                raise WireError("engine_error", f"set {set_index} slot {slot_index}: non-finite logit")
            logits[set_index][slot_index] = values
            seen += 1
            continue
        if kind == "SDONE":
            fields = rest.split(" ")
            if not fields or fields[0] != rid:
                raise WireError("engine_error", f"SDONE for another rid: {line[:200]!r}")
            if seen != len(expected):
                raise WireError("engine_error", f"SDONE after {seen} of {len(expected)} SL lines")
            kv = dict(f.split("=", 1) for f in fields[1:] if "=" in f)
            try:
                timings = SetScoreTimings(
                    int(kv["sets"]),
                    int(kv["prefix_tokens"]),
                    int(kv["set_tokens"]),
                    float(kv["prefill_ms"]),
                    float(kv["sets_ms"]),
                )
            except (KeyError, ValueError, OverflowError) as e:
                raise WireError("engine_error", f"malformed SDONE: {line[:200]!r}") from e
            if timings.sets != len(request.sets):
                raise WireError(
                    "engine_error", f"SDONE sets={timings.sets}, expected {len(request.sets)}"
                )
            if not math.isfinite(timings.prefill_ms) or not math.isfinite(timings.sets_ms):
                raise WireError("engine_error", f"SDONE has non-finite timing: {line[:200]!r}")
            return logits, timings
        raise WireError("engine_error", f"unexpected line in SETSCORE response: {line[:200]!r}")
    raise WireError("engine_error", "response ended without SDONE")
