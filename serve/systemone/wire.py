"""Wire format of the native ``SCORE`` command (contract v2, frozen).

This module is the single source of truth for the text protocol between
``serve/systemone`` and a native engine started with ``--decision``.  The C++
side (``src/systemone``) must produce and accept exactly what is described
here and in ``docs/systemone/CONTRACT.md``.  Changing this module is a
contract change: it needs the architect's approval and a new ``VERSION``.

Request, one line::

    SCORE rid=<rid> v=2 prefix=<ids|-> row=<slots>/<candidates>/<suffix|-> [row=...]

* ``rid``: decimal digits (``[0-9]{1,18}``), unique per engine process.
* ``ids`` and ``suffix``: comma-separated token ids; ``-`` for an empty list.
* ``slots``: comma-separated ABSOLUTE positions in ``prefix + suffix``, strictly increasing.
* ``candidates``: one comma-separated id list per slot, lists joined by ``;``.

Responses, in order::

    SL <rid> <row> <k> <logit>,<logit>,...        one per (row, slot); <k> is the slot's INDEX in the row
                                                  (0-based), rows ascending, then k ascending
    SDONE <rid> rows=<n> prefix_tokens=<n> row_tokens=<n> prefill_ms=<f> rows_ms=<f>
    SERR <rid> <code> <message>                   instead of SDONE, possibly after some SL lines
                                                  (the client discards them); nothing follows it

``prefix_tokens`` is ``len(prefix)``; ``row_tokens`` is the sum of the rows'
suffix lengths.  The decoder checks ``rows`` only.

Logits are IEEE float32 values written as C99 hex floats (``%a`` of the value
promoted to double), so they round-trip bit-exactly through ``float.fromhex``.
"""

from __future__ import annotations

import math
import re
import struct
from dataclasses import dataclass
from typing import Iterable

from .types import ScoreRequest

VERSION = 2
_RID = re.compile(r"^[0-9]{1,18}$")
ERROR_CODES = ("invalid_request", "too_long", "engine_error", "decision_disabled")


class WireError(Exception):
    """A malformed request or response, or an ``SERR`` from the engine."""

    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _csv(ids: Iterable[int]) -> str:
    out = []
    for i in ids:
        if isinstance(i, bool) or not isinstance(i, int) or i < 0:
            raise WireError("invalid_request", f"token id {i!r} is not a non-negative integer")
        out.append(str(i))
    return ",".join(out) if out else "-"


def encode_score(rid: str, request: ScoreRequest) -> str:
    """The ``SCORE`` line for ``request`` (no trailing newline)."""
    if not _RID.match(rid):
        raise WireError("invalid_request", f"rid {rid!r} must match {_RID.pattern}")
    if not request.rows:
        raise WireError("invalid_request", "a SCORE request needs at least one row")
    prefix_len = len(request.prefix_ids)
    parts = [f"SCORE rid={rid} v={VERSION} prefix={_csv(request.prefix_ids)}"]
    for r, row in enumerate(request.rows):
        if not row.slots or len(row.slots) != len(row.candidate_ids):
            raise WireError("invalid_request", f"row {r}: needs one candidate list per slot and at least one slot")
        total = prefix_len + len(row.suffix_ids)
        for s in row.slots:
            if isinstance(s, bool) or not isinstance(s, int) or not 0 <= s < total:
                raise WireError("invalid_request", f"row {r}: slot {s!r} outside 0..{total - 1}")
        if any(a >= b for a, b in zip(row.slots, row.slots[1:])):
            raise WireError("invalid_request", f"row {r}: slots must be strictly increasing")
        if any(not c for c in row.candidate_ids):
            raise WireError("invalid_request", f"row {r}: empty candidate list")
        cands = ";".join(_csv(c) for c in row.candidate_ids)
        parts.append(f"row={_csv(row.slots)}/{cands}/{_csv(row.suffix_ids)}")
    return " ".join(parts)


def format_logit(x: float) -> str:
    """How the engine writes one float32 logit (reference for tests and fakes)."""
    f32 = struct.unpack("<f", struct.pack("<f", x))[0]
    return f32.hex()


@dataclass
class ScoreTimings:
    rows: int
    prefix_tokens: int
    row_tokens: int
    prefill_ms: float
    rows_ms: float


def decode_score(rid: str, request: ScoreRequest, lines: Iterable[str]) -> tuple[list[list[list[float]]], ScoreTimings]:
    """Read the response lines for ``rid`` into ``logits[row][slot][candidate]``.

    Lines of other request ids must already be filtered out by the transport.
    Raises :class:`WireError` (never another exception) on ``SERR``, a malformed,
    missing, duplicated or misordered ``SL`` line, a wrong candidate count, a
    non-finite logit or a missing or malformed ``SDONE``.
    """
    expected = [(r, s) for r, row in enumerate(request.rows) for s in range(len(row.slots))]
    logits: list[list[list[float]]] = [[[] for _ in row.slots] for row in request.rows]
    seen = 0
    for raw in lines:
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
                r, s = int(fields[1]), int(fields[2])
            except ValueError as e:
                raise WireError("engine_error", f"malformed SL line: {line[:200]!r}") from e
            if seen >= len(expected) or (r, s) != expected[seen]:
                raise WireError("engine_error", f"unexpected SL row={r} slot={s} at position {seen}")
            try:
                values = [float.fromhex(v) for v in fields[3].split(",")]
            except (ValueError, OverflowError) as e:
                raise WireError("engine_error", f"malformed SL line: {line[:200]!r}") from e
            want = len(request.rows[r].candidate_ids[s])
            if len(values) != want:
                raise WireError("engine_error", f"row {r} slot {s}: {len(values)} logits for {want} candidates")
            if not all(math.isfinite(v) for v in values):
                raise WireError("engine_error", f"row {r} slot {s}: non-finite logit")
            logits[r][s] = values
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
                timings = ScoreTimings(int(kv["rows"]), int(kv["prefix_tokens"]), int(kv["row_tokens"]),
                                       float(kv["prefill_ms"]), float(kv["rows_ms"]))
            except (KeyError, ValueError) as e:
                raise WireError("engine_error", f"malformed SDONE: {line[:200]!r}") from e
            if timings.rows != len(request.rows):
                raise WireError("engine_error", f"SDONE rows={timings.rows}, expected {len(request.rows)}")
            return logits, timings
        raise WireError("engine_error", f"unexpected line in SCORE response: {line[:200]!r}")
    raise WireError("engine_error", "response ended without SDONE")
