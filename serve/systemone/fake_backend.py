"""Deterministic fake backend — TEST ONLY, never use in production.

``FakeBackend`` derives each raw logit from a stable hash of the full row token
ids (shared prefix + row suffix), the slot position and the candidate token
id.  It is deterministic across processes (SHA-256, not Python's salted
``hash``), fast, and clearly marked ``simulated=True`` so callers can never
mistake its output for a model.

This class exists only so the planning/readout/API layers and later HTTP
integration tests (SO-M03) can run without a native model.  Do not register it
in a production registry.
"""

from __future__ import annotations

import hashlib
import struct
from typing import Any

from .backend import DecisionBackend
from .types import ScoreRequest

_LO, _HI = -4.0, 4.0


class FakeBackend(DecisionBackend):
    """Seeded hash(ids) -> logits; deterministic, ``simulated=True`` (tests only)."""

    def __init__(self, seed: str = "tintero-systemone-fake-v1", max_context: int = 262144):
        self.seed = str(seed)
        if isinstance(max_context, bool) or not isinstance(max_context, int) or max_context < 1:
            raise ValueError("max_context must be a positive integer")
        self.max_context = max_context

    def describe(self) -> dict[str, Any]:
        return {"name": "fake", "simulated": True, "max_context": self.max_context}

    def score(self, request: ScoreRequest) -> list[list[list[float]]]:
        out: list[list[list[float]]] = []
        prefix = request.prefix_ids
        prefix_key = ",".join(str(int(i)) for i in prefix)
        for row in request.rows:
            if len(row.slots) != len(row.candidate_ids):
                raise ValueError(
                    f"invalid ScoreRow: {len(row.slots)} slots but {len(row.candidate_ids)} candidate lists"
                )
            row_key = prefix_key + "," + ",".join(str(int(i)) for i in row.suffix_ids)
            row_digest = hashlib.sha256((self.seed + "\x00" + row_key).encode("utf-8")).digest()
            row_logits: list[list[float]] = []
            for slot_index, (slot_pos, candidates) in enumerate(zip(row.slots, row.candidate_ids)):
                slot_logits: list[float] = []
                for candidate in candidates:
                    h = hashlib.sha256(
                        row_digest
                        + struct.pack("<Qq", slot_index, int(slot_pos))
                        + struct.pack("<q", int(candidate))
                    ).digest()
                    u = int.from_bytes(h[:8], "big") / float(1 << 64)
                    slot_logits.append(_LO + (_HI - _LO) * u)
                row_logits.append(slot_logits)
            out.append(row_logits)
        return out
