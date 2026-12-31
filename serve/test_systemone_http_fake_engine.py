"""Test-only fake ``--decision`` engine speaking the v2 INFO/READY/SCORE protocol.

Spawned by the System One HTTP/transport tests in place of the real native engine.
It imports :func:`serve.systemone.wire.format_logit` (the executable wire spec) and
validates the v2 request grammar: decimal rids, ``v=2``, known keys only (``row``
repeats, other keys do not), strictly increasing absolute slots, and row_tokens =
the sum of suffix lengths.  It emits deterministic logits derived from the candidate
ids, row/slot and token lengths.

Started WITHOUT ``--decision`` it prints INFO/READY without the decision fields and
answers every SCORE with exactly ``SERR <rid> decision_disabled ...`` (contract §3).

Control characters in the request state select error paths so one engine can exercise
SERR mapping and transport draining:

* ``\\x01`` -> ``SERR <rid> too_long ...``
* ``\\x02`` -> ``SERR <rid> invalid_request ...``
* ``\\x03`` -> ``SERR <rid> engine_error ...``
* ``\\x04`` -> the process exits before responding (engine death)
* ``\\x05`` -> one valid SL line then ``SERR <rid> engine_error ...``
* ``\\x06`` -> one valid SL line then ``SERR <rid> too_long ...``
* ``\\x07`` -> one valid SL line then the process exits (engine death mid-response)

Options: ``--fake-ctx N``, ``--fake-delay SECONDS`` (before the response),
``--fake-delay-file PATH`` (per-SCORE delay override), ``--fake-line-delay SECONDS``
(after each SL line), ``--fake-stdin-stall`` (after READY, never read stdin so
writes to a full pipe block), ``--fake-decoy`` (emit decoy SL lines for another rid
before each real response), ``--fake-spawn-file PATH``, ``--fake-fail-start-file
PATH``, ``--fake-bad-info-file PATH``, ``--fake-start-delay-file PATH`` and
``--fake-noisy`` (test lifecycle controls).
"""

from __future__ import annotations

import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.systemone.wire import format_logit  # noqa: E402

CTX = 4096
_RID = re.compile(r"^[0-9]{1,18}$")


def _ids(token: str) -> list[int]:
    if token == "-":
        return []
    if not token:
        raise ValueError("empty token id list")
    out = []
    for part in token.split(","):
        try:
            value = int(part)
        except ValueError:
            raise ValueError(f"bad token id {part!r}") from None
        if value < 0:
            raise ValueError(f"negative token id {part!r}")
        out.append(value)
    return out


def _rid_hint(line: str) -> str:
    for field in line.split()[1:]:
        if field.startswith("rid="):
            value = field[4:]
            return value if _RID.match(value) else "0"
    return "0"


def _parse_score(line: str):
    fields = line.split(" ")
    if fields[0] != "SCORE" or any(field == "" for field in fields):
        raise ValueError("malformed SCORE line")
    kv: dict[str, str] = {}
    rows_raw: list[str] = []
    for token in fields[1:]:
        if "=" not in token:
            raise ValueError(f"field without '=': {token!r}")
        key, _, value = token.partition("=")
        if key == "row":
            rows_raw.append(value)
        elif key in ("rid", "v", "prefix"):
            if key in kv:
                raise ValueError(f"repeated key {key!r}")
            kv[key] = value
        else:
            raise ValueError(f"unknown key {key!r}")
    for required in ("rid", "v", "prefix"):
        if required not in kv:
            raise ValueError(f"missing key {required!r}")
    rid = kv["rid"]
    if not _RID.match(rid):
        raise ValueError(f"bad rid {rid!r}")
    if kv["v"] != "2":
        raise ValueError(f"unsupported version v={kv['v']!r}")
    if not rows_raw:
        raise ValueError("missing row")
    prefix = _ids(kv["prefix"])
    rows = []
    for raw_row in rows_raw:
        parts = raw_row.split("/")
        if len(parts) != 3:
            raise ValueError("malformed row")
        slots = _ids(parts[0])
        candidates = [_ids(part) for part in parts[1].split(";")]
        suffix = _ids(parts[2])
        if not slots:
            raise ValueError("row needs at least one slot")
        if len(slots) != len(candidates):
            raise ValueError("slots/candidates length mismatch")
        if any(not cands for cands in candidates):
            raise ValueError("empty candidate list")
        total = len(prefix) + len(suffix)
        if any(not 0 <= slot < total for slot in slots):
            raise ValueError("slot outside row")
        if any(a >= b for a, b in zip(slots, slots[1:])):
            raise ValueError("slots must be strictly increasing")
        rows.append((slots, candidates, suffix))
    return rid, prefix, rows


def _parse_setscore(line: str):
    fields = line.split(" ")
    if fields[0] != "SETSCORE" or any(field == "" for field in fields):
        raise ValueError("malformed SETSCORE line")
    kv: dict[str, str] = {}
    sets_raw: list[str] = []
    for token in fields[1:]:
        if "=" not in token:
            raise ValueError(f"field without '=': {token!r}")
        key, _, value = token.partition("=")
        if key == "set":
            sets_raw.append(value)
        elif key in ("rid", "v", "prefix"):
            if key in kv:
                raise ValueError(f"repeated key {key!r}")
            kv[key] = value
        else:
            raise ValueError(f"unknown key {key!r}")
    for required in ("rid", "v", "prefix"):
        if required not in kv:
            raise ValueError(f"missing key {required!r}")
    rid = kv["rid"]
    if not _RID.match(rid):
        raise ValueError(f"bad rid {rid!r}")
    if kv["v"] != "1":
        raise ValueError(f"unsupported version v={kv['v']!r}")
    if not sets_raw:
        raise ValueError("missing set")
    prefix = _ids(kv["prefix"])
    sets = []
    for raw_set in sets_raw:
        parts = raw_set.split("/")
        if len(parts) != 4:
            raise ValueError("malformed set")
        q_lens_raw, slots_raw, cands_raw, suffix_raw = parts
        q_lens = []
        for part in q_lens_raw.split(","):
            try:
                value = int(part)
            except ValueError:
                raise ValueError(f"bad q_lens entry {part!r}") from None
            if value < 1:
                raise ValueError("q_lens entries must be positive")
            q_lens.append(value)
        slots = _ids(slots_raw)
        candidates = [_ids(part) for part in cands_raw.split(";")]
        suffix = _ids(suffix_raw)
        if sum(q_lens) != len(suffix):
            raise ValueError("q_lens sum does not match suffix length")
        if not slots or len(slots) != len(candidates):
            raise ValueError("slots/candidates length mismatch")
        if any(not cands for cands in candidates):
            raise ValueError("empty candidate list")
        total = len(prefix) + len(suffix)
        if any(not len(prefix) <= slot < total for slot in slots):
            raise ValueError("slot outside set")
        if any(a >= b for a, b in zip(slots, slots[1:])):
            raise ValueError("slots must be strictly increasing")
        sets.append((q_lens, slots, candidates, suffix))
    return rid, prefix, sets


def _logit(candidate: int, row: int, slot_index: int, slot_pos: int, prefix_len: int, suffix_len: int) -> float:
    value = ((candidate * 131 + row * 17 + slot_index * 7 + prefix_len * 3 + suffix_len * 5 + slot_pos) % 401 - 200) / 50.0
    return float(value)


def _sl_line(rid: str, row: int, slot_index: int, cands: list[int], slot_pos: int,
             prefix_len: int, suffix_len: int) -> str:
    values = [
        format_logit(_logit(c, row, slot_index, slot_pos, prefix_len, suffix_len))
        for c in cands
    ]
    return f"SL {rid} {row} {slot_index} " + ",".join(values)


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ctx = CTX
    decoy = "--fake-decoy" in argv
    noisy = "--fake-noisy" in argv
    setscore = "--fake-setscore" in argv
    decision_mode = "--decision" in argv
    stdin_stall = "--fake-stdin-stall" in argv
    delay = 0.0
    line_delay = 0.0
    fail_start_file = None
    bad_info_file = None
    spawn_file = None
    start_delay_file = None
    delay_file = None
    for index, arg in enumerate(argv):
        value = argv[index + 1] if index + 1 < len(argv) else None
        if arg == "--fake-ctx" and value is not None and value.lstrip("-").isdigit():
            ctx = max(1, int(value))
        elif arg == "--fake-delay" and value is not None:
            try:
                delay = max(0.0, float(value))
            except ValueError:
                pass
        elif arg == "--fake-line-delay" and value is not None:
            try:
                line_delay = max(0.0, float(value))
            except ValueError:
                pass
        elif arg == "--fake-fail-start-file" and value is not None:
            fail_start_file = value
        elif arg == "--fake-bad-info-file" and value is not None:
            bad_info_file = value
        elif arg == "--fake-spawn-file" and value is not None:
            spawn_file = value
        elif arg == "--fake-start-delay-file" and value is not None:
            start_delay_file = value
        elif arg == "--fake-delay-file" and value is not None:
            delay_file = value
    if spawn_file:
        with open(spawn_file, "a", encoding="utf-8") as fh:
            fh.write(f"{os.getpid()}\n")
    if fail_start_file and os.path.exists(fail_start_file):
        sys.exit(1)
    if start_delay_file and os.path.exists(start_delay_file):
        try:
            start_delay = float(open(start_delay_file, encoding="utf-8").read().strip() or "0")
        except (OSError, ValueError):
            start_delay = 0.0
        if start_delay > 0:
            time.sleep(start_delay)
    bad_info = bool(bad_info_file and os.path.exists(bad_info_file))
    if setscore:
        info = (
            "INFO engine=fake-lfm3 backend=hip device=fake-device model=decoy-test "
            f"ctx={ctx}"
        )
    else:
        info = (
            "INFO engine=fake backend=hip device=fake-device model=decoy-test "
            f"ctx={ctx}"
        )
    if decision_mode and not bad_info:
        if setscore:
            info += (
                " decision=1 setscore_v=1 attention=set setscore_max_questions=16 "
                "setscore_max_slots=256 setscore_max_candidates=1024 setscore_max_sets=512 "
                f"setscore_max_tokens={min(ctx, 128000)}"
            )
        else:
            info += " decision=1 score_v=2 score_max_rows=512 score_max_slots=512 score_max_candidates=256"
    print(info, flush=True)
    print(f"READY {ctx}", flush=True)
    if stdin_stall:
        while True:
            time.sleep(1.0)
    for raw in sys.stdin:
        line = raw.rstrip("\r\n")
        if not line:
            continue
        if line.startswith("QUIT"):
            break
        if line.startswith("SETSCORE"):
            rid_hint = _rid_hint(line)
            if not decision_mode:
                print(f"SERR {rid_hint} decision_disabled SETSCORE requires --decision", flush=True)
                continue
            if not setscore:
                print(f"SERR {rid_hint} invalid_request SETSCORE is not supported by this fake engine", flush=True)
                continue
            try:
                rid, prefix, sets = _parse_setscore(line)
            except ValueError as exc:
                print(f"SERR {rid_hint} invalid_request {exc}", flush=True)
                continue
            if noisy:
                print("NOTE fake noise line", flush=True)
                print("JUNK unhandled engine line that must not accumulate", flush=True)
            seen = list(prefix)
            for _q_lens, _slots, _candidates, suffix in sets:
                seen.extend(suffix)
            if 1001 in seen:
                print(f"SERR {rid} too_long synthetic row is too long", flush=True)
                continue
            if 1002 in seen:
                print(f"SERR {rid} invalid_request synthetic invalid token", flush=True)
                continue
            if 1003 in seen:
                print(f"SERR {rid} engine_error synthetic engine failure", flush=True)
                continue
            if 1004 in seen:
                sys.stdout.flush()
                os._exit(1)
            current_delay = delay
            if delay_file:
                try:
                    current_delay = max(0.0, float(open(delay_file, encoding="utf-8").read().strip() or "0"))
                except (OSError, ValueError):
                    current_delay = delay
            if current_delay:
                time.sleep(current_delay)
            if decoy:
                print("SL 999999999 0 0 0x0p+0", flush=True)
                print("SDONE 999999999 sets=1 prefix_tokens=0 set_tokens=0 prefill_ms=0.0 sets_ms=0.0",
                      flush=True)
            first_sl = None
            if sets:
                _q_lens, slots, candidates, suffix = sets[0]
                first_sl = _sl_line(rid, 0, 0, candidates[0], slots[0], len(prefix), len(suffix))
            if 1005 in seen:
                if first_sl:
                    print(first_sl, flush=True)
                print(f"SERR {rid} engine_error synthetic partial failure", flush=True)
                continue
            if 1006 in seen:
                if first_sl:
                    print(first_sl, flush=True)
                print(f"SERR {rid} too_long synthetic partial too long", flush=True)
                continue
            if 1007 in seen:
                if first_sl:
                    print(first_sl, flush=True)
                sys.stdout.flush()
                os._exit(1)
            set_tokens = sum(len(suffix) for _q_lens, _slots, _candidates, suffix in sets)
            for set_index, (_q_lens, slots, candidates, suffix) in enumerate(sets):
                for slot_index, (slot_pos, cands) in enumerate(zip(slots, candidates)):
                    print(_sl_line(rid, set_index, slot_index, cands, slot_pos,
                                   len(prefix), len(suffix)), flush=True)
                    if line_delay:
                        time.sleep(line_delay)
            print(
                f"SDONE {rid} sets={len(sets)} prefix_tokens={len(prefix)} "
                f"set_tokens={set_tokens} prefill_ms=0.125 sets_ms=0.25",
                flush=True,
            )
            continue
        if not line.startswith("SCORE"):
            continue
        if not decision_mode:
            print(f"SERR {_rid_hint(line)} decision_disabled SCORE requires --decision", flush=True)
            continue
        if setscore:
            print(f"SERR {_rid_hint(line)} invalid_request SCORE is not supported by this fake engine", flush=True)
            continue
        try:
            rid, prefix, rows = _parse_score(line)
        except ValueError as exc:
            print(f"SERR {_rid_hint(line)} invalid_request {exc}", flush=True)
            continue
        if noisy:
            print("NOTE fake noise line", flush=True)
            print("JUNK unhandled engine line that must not accumulate", flush=True)
        seen = list(prefix)
        for _slots, _candidates, suffix in rows:
            seen.extend(suffix)
        if 1001 in seen:
            print(f"SERR {rid} too_long synthetic row is too long", flush=True)
            continue
        if 1002 in seen:
            print(f"SERR {rid} invalid_request synthetic invalid token", flush=True)
            continue
        if 1003 in seen:
            print(f"SERR {rid} engine_error synthetic engine failure", flush=True)
            continue
        if 1004 in seen:
            sys.stdout.flush()
            os._exit(1)
        current_delay = delay
        if delay_file:
            try:
                current_delay = max(0.0, float(open(delay_file, encoding="utf-8").read().strip() or "0"))
            except (OSError, ValueError):
                current_delay = delay
        if current_delay:
            time.sleep(current_delay)
        if decoy:
            print("SL 999999999 0 0 0x0p+0", flush=True)
            print("SDONE 999999999 rows=1 prefix_tokens=0 row_tokens=0 prefill_ms=0.0 rows_ms=0.0",
                  flush=True)
        first_sl = None
        if rows:
            slots, candidates, suffix = rows[0]
            first_sl = _sl_line(rid, 0, 0, candidates[0], slots[0], len(prefix), len(suffix))
        if 1005 in seen:
            if first_sl:
                print(first_sl, flush=True)
            print(f"SERR {rid} engine_error synthetic partial failure", flush=True)
            continue
        if 1006 in seen:
            if first_sl:
                print(first_sl, flush=True)
            print(f"SERR {rid} too_long synthetic partial too long", flush=True)
            continue
        if 1007 in seen:
            if first_sl:
                print(first_sl, flush=True)
            sys.stdout.flush()
            os._exit(1)
        row_tokens = sum(len(suffix) for _slots, _candidates, suffix in rows)
        for row_index, (slots, candidates, suffix) in enumerate(rows):
            for slot_index, (slot_pos, cands) in enumerate(zip(slots, candidates)):
                print(_sl_line(rid, row_index, slot_index, cands, slot_pos,
                               len(prefix), len(suffix)), flush=True)
                if line_delay:
                    time.sleep(line_delay)
        print(
            f"SDONE {rid} rows={len(rows)} prefix_tokens={len(prefix)} "
            f"row_tokens={row_tokens} prefill_ms=0.125 rows_ms=0.25",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
