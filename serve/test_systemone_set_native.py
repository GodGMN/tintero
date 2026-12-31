"""NativeBackend SETSCORE v1 support (no native engine needed)."""

from __future__ import annotations

import sys
import threading
import unittest

from serve.systemone.errors import EngineError, InvalidRequest, ModelNotLoaded, StateTooLong
from serve.systemone.native_backend import NativeBackend, StdioTransport
from serve.systemone.server_transport import DecisionEngineManager
from serve.systemone.types import ScoreRequest, ScoreRow, SetRow, SetScoreRequest
from serve.systemone.wire import format_logit
from serve.systemone.wire_set import encode_set_score


def _set_request():
    return SetScoreRequest(
        prefix_ids=[10, 11, 12],
        sets=[
            SetRow(suffix_ids=[20, 21], q_lens=[2], slots=[4], candidate_ids=[[1, 2, 3]]),
            SetRow(suffix_ids=[30, 31, 32, 33], q_lens=[2, 2], slots=[4, 6], candidate_ids=[[1, 2], [3]]),
        ],
    )


def _score_request():
    return ScoreRequest(
        prefix_ids=[1, 2],
        rows=[ScoreRow(suffix_ids=[3], slots=[2], candidate_ids=[[4, 5]])],
    )


class FakeSetTransport:
    def __init__(self, info=None, response=None):
        self.info = {
            "engine": "lfm3-set",
            "ctx": "8192",
            "decision": "1",
            "setscore_v": "1",
            "attention": "set",
            "setscore_max_questions": "16",
            "setscore_max_slots": "256",
            "setscore_max_candidates": "1024",
            "setscore_max_sets": "512",
            "setscore_max_tokens": "128000",
        } if info is None else info
        self.response = response
        self.calls = []
        self.fail = None
        self._rid = 0

    def engine_info(self):
        return self.info

    def next_rid(self):
        self._rid += 1
        return str(self._rid)

    def score_lines(self, rid, line):
        self.calls.append((rid, line))
        if self.fail is not None:
            raise self.fail
        if self.response is not None:
            yield from self.response(rid, line)
            return
        if line.startswith("SETSCORE "):
            tokens = line.split()
            set_parts = [t[4:] for t in tokens if t.startswith("set=")]
            lines = []
            for s, part in enumerate(set_parts):
                q_lens, slots, cands, _suffix = part.split("/")
                n_slots = len(slots.split(","))
                cand_lists = cands.split(";")
                for k, cand_list in enumerate(cand_lists):
                    n = len(cand_list.split(","))
                    vals = [float(s * 100 + k * 10 + j) + 0.25 for j in range(n)]
                    lines.append(f"SL {rid} {s} {k} " + ",".join(format_logit(v) for v in vals))
            lines.append(
                f"SDONE {rid} sets={len(set_parts)} prefix_tokens=3 set_tokens=6 "
                "prefill_ms=1.5 sets_ms=2.5"
            )
            yield from lines
            return
        # v2 SCORE response for dual engines.
        tokens = line.split()
        rows = [t[4:] for t in tokens if t.startswith("row=")]
        lines = []
        for r, row in enumerate(rows):
            _slots, cands, _suffix = row.split("/")
            for k, cand_list in enumerate(cands.split(";")):
                n = len(cand_list.split(","))
                vals = [float(r * 100 + k * 10 + j) + 0.125 for j in range(n)]
                lines.append(f"SL {rid} {r} {k} " + ",".join(format_logit(v) for v in vals))
        lines.append(f"SDONE {rid} rows={len(rows)} prefix_tokens=3 row_tokens=1 prefill_ms=1 rows_ms=1")
        yield from lines


class NativeSetBackendTest(unittest.TestCase):
    def test_setscore_only_info_accepted_and_score_v2_rejected_with_503(self):
        t = FakeSetTransport()
        backend = NativeBackend(t)
        self.assertTrue(backend.supports_setscore)
        self.assertFalse(backend.supports_score_v2)
        desc = backend.describe()
        self.assertEqual(desc["name"], "native")
        self.assertEqual(desc["readout"], "set")
        self.assertEqual(desc["set_limits"]["max_slots_per_set"], 256)
        self.assertEqual(desc["set_limits"]["max_tokens_per_set"], 128000)
        with self.assertRaises(ModelNotLoaded) as cm:
            backend.score(_score_request())
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(cm.exception.code, "model_not_loaded")
        self.assertIn("SCORE v2", cm.exception.message)
        self.assertEqual(t.calls, [])

    def test_v2_only_engine_rejects_score_set_with_503(self):
        info = {
            "engine": "qwen4-native",
            "ctx": "8192",
            "decision": "1",
            "score_v": "2",
            "score_max_rows": "512",
        }
        backend = NativeBackend(FakeSetTransport(info=info))
        self.assertTrue(backend.supports_score_v2)
        self.assertFalse(backend.supports_setscore)
        self.assertNotIn("readout", backend.describe())
        self.assertEqual(backend.score(_score_request()), [[[0.125, 1.125]]])
        with self.assertRaises(ModelNotLoaded) as cm:
            backend.score_set(_set_request())
        self.assertEqual(cm.exception.status, 503)
        self.assertEqual(cm.exception.code, "model_not_loaded")
        self.assertIn("setscore_v=1", cm.exception.message)
        self.assertEqual(len(backend.transport.calls), 1)

    def test_dual_engine_supports_both_protocols(self):
        info = {
            "engine": "lfm3-dual",
            "ctx": "8192",
            "decision": "1",
            "score_v": "2",
            "setscore_v": "1",
        }
        backend = NativeBackend(FakeSetTransport(info=info))
        self.assertTrue(backend.supports_setscore)
        self.assertTrue(backend.supports_score_v2)
        # Missing setscore_max_* uses contract defaults.
        self.assertEqual(backend.describe()["set_limits"]["max_questions_per_set"], 16)
        self.assertEqual(backend.score(_score_request()), [[[0.125, 1.125]]])
        logits = backend.score_set(_set_request())
        self.assertEqual([len(s) for s in logits], [1, 2])
        self.assertEqual(logits[0][0], [0.25, 1.25, 2.25])
        self.assertEqual(logits[1][0], [100.25, 101.25])
        self.assertEqual(logits[1][1], [110.25])
        self.assertEqual([c[0] for c in backend.transport.calls], ["1", "2"])
        self.assertTrue(backend.transport.calls[1][1].startswith("SETSCORE rid=2 v=1 "))

    def test_info_version_and_limit_validation(self):
        base = {"ctx": "8192", "decision": "1"}
        for info in (
            {**base, "score_v": "1"},
            {**base, "setscore_v": "2"},
            {**base},
            {"ctx": "8192", "decision": "0", "setscore_v": "1"},
        ):
            with self.subTest(info=info), self.assertRaises(EngineError):
                NativeBackend(FakeSetTransport(info=info))
        for bad in ("0", "abc", "-1", 16):
            with self.subTest(bad=bad), self.assertRaises(EngineError):
                NativeBackend(
                    FakeSetTransport(info={**base, "setscore_v": "1", "setscore_max_slots": bad})
                )

    def test_score_set_roundtrip_timings_and_invalid_request(self):
        t = FakeSetTransport()
        backend = NativeBackend(t)
        req = _set_request()
        logits = backend.score_set(req)
        self.assertEqual([len(s) for s in logits], [1, 2])
        self.assertEqual(logits[0][0], [0.25, 1.25, 2.25])
        self.assertEqual(logits[1][0], [100.25, 101.25])
        self.assertEqual(logits[1][1], [110.25])
        self.assertEqual(t.calls[0][1], encode_set_score("1", req))
        self.assertEqual(backend.last_timings, {
            "prefill_ms": 1.5,
            "sets_ms": 2.5,
            "prefix_tokens": 3,
            "set_tokens": 6,
            "sets": 2,
        })
        backend.score_set(req)
        self.assertEqual([c[0] for c in t.calls], ["1", "2"])

        bad = SetScoreRequest(
            prefix_ids=[1, 2],
            sets=[SetRow(suffix_ids=[3], q_lens=[2], slots=[2], candidate_ids=[[1]])],
        )
        with self.assertRaises(InvalidRequest):
            backend.score_set(bad)
        self.assertEqual(len(t.calls), 2)

    def test_score_set_last_timings_is_a_per_thread_snapshot(self):
        request = SetScoreRequest(
            prefix_ids=[10, 11, 12],
            sets=[SetRow(suffix_ids=[20], q_lens=[1], slots=[3], candidate_ids=[[1, 2]])],
        )

        def response(rid, line):
            yield f"SL {rid} 0 0 {format_logit(0.25)},{format_logit(1.25)}"
            yield (f"SDONE {rid} sets=1 prefix_tokens=3 set_tokens=1 "
                   f"prefill_ms={float(rid)} sets_ms={2.0 * float(rid)}")

        backend = NativeBackend(FakeSetTransport(response=response))
        first_scored = threading.Event()
        second_scored = threading.Event()
        seen = {}
        errors = []

        def first():
            try:
                backend.score_set(request)
                first_scored.set()
                second_scored.wait(timeout=5.0)
                seen["first"] = backend.last_timings
            except BaseException as exc:  # noqa: BLE001 - forwarded to the assertion
                errors.append(exc)

        def second():
            try:
                first_scored.wait(timeout=5.0)
                backend.score_set(request)
                second_scored.set()
            except BaseException as exc:  # noqa: BLE001 - forwarded to the assertion
                errors.append(exc)

        threads = [
            threading.Thread(target=first, name="score-set-first"),
            threading.Thread(target=second, name="score-set-second"),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
        self.assertFalse(any(thread.is_alive() for thread in threads),
                         "watchdog: overlapping score_set calls did not finish")
        self.assertEqual(errors, [])
        self.assertEqual(seen["first"], {
            "prefill_ms": 1.0,
            "sets_ms": 2.0,
            "prefix_tokens": 3,
            "set_tokens": 1,
            "sets": 1,
        })

    def test_serr_mapping_and_transport_failures(self):
        req = _set_request()
        cases = {
            "too_long": (StateTooLong, "state_too_long", 413),
            "invalid_request": (InvalidRequest, "invalid_request", 400),
            "engine_error": (EngineError, "engine_error", 500),
            "decision_disabled": (ModelNotLoaded, "model_not_loaded", 503),
        }
        for code, (exc_type, api_code, status) in cases.items():
            def response(rid, line, code=code):
                yield f"SERR {rid} {code} something bad"

            backend = NativeBackend(FakeSetTransport(response=response))
            with self.subTest(code=code), self.assertRaises(exc_type) as cm:
                backend.score_set(req)
            self.assertEqual(cm.exception.code, api_code)
            self.assertEqual(cm.exception.status, status)
        for failure in (OSError("dead pipe"), RuntimeError("engine died"), TimeoutError("slow")):
            t = FakeSetTransport()
            t.fail = failure
            backend = NativeBackend(t)
            with self.subTest(failure=type(failure).__name__), self.assertRaises(EngineError):
                backend.score_set(req)

    def test_manager_restart_accepts_setscore_only_info(self):
        class Engine:
            def __init__(self):
                self.ended = True
                self.info = {}

            def alive(self):
                return not self.ended

            def restart(self):
                self.ended = False

            def close(self):
                pass

        transport = FakeSetTransport()
        engine = Engine()
        manager = DecisionEngineManager(
            engine, transport, lambda t: NativeBackend(t), start_timeout_s=1.0
        )
        desc = manager.describe()
        self.assertEqual(desc["readout"], "set")
        self.assertEqual(manager.score_set(_set_request())[0][0], [0.25, 1.25, 2.25])
        self.assertFalse(engine.ended)

    def test_overflow_or_malformed_set_response_is_engine_error(self):
        def responses(rid, line):
            yield f"SL {rid} 0 0 0x1p999999999,0x0p+0,0x0p+0"
            yield f"SL {rid} 1 0 0x0p+0,0x0p+0"
            yield f"SL {rid} 1 1 0x0p+0"
            yield f"SDONE {rid} sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=1 sets_ms=1"

        for response in (
            responses,
            lambda rid, line: iter([f"SL {rid} 0 0 0x0p+0"]),
            lambda rid, line: iter(["T 7 5"]),
        ):
            backend = NativeBackend(FakeSetTransport(response=response))
            with self.assertRaises(EngineError):
                backend.score_set(_set_request())


_FAKE_SET_ENGINE = r"""
import sys

def emit(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

emit("INFO engine=fake-set ctx=64 decision=1 setscore_v=1 attention=set "
     "setscore_max_questions=16 setscore_max_slots=256 setscore_max_candidates=1024 "
     "setscore_max_sets=512 setscore_max_tokens=128000")
emit("READY 64 stop")
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line.startswith("SETSCORE "):
        continue
    parts = line.split()
    rid = parts[1].split("=", 1)[1]
    sets = [p[4:].split("/") for p in parts if p.startswith("set=")]
    for s, (_q_lens, slots, cands, _suffix) in enumerate(sets):
        for k, cand_list in enumerate(cands.split(";")):
            n = len(cand_list.split(","))
            emit(f"SL {rid} {s} {k} " + ",".join(["0x1.8p+0"] * n))
    emit(f"SDONE {rid} sets={len(sets)} prefix_tokens=0 set_tokens=1 prefill_ms=0 sets_ms=0")
"""


class StdioSetTransportTest(unittest.TestCase):
    def test_stdio_transport_routes_setscore(self):
        with StdioTransport([sys.executable, "-u", "-c", _FAKE_SET_ENGINE]) as transport:
            backend = NativeBackend(transport)
            self.assertTrue(backend.supports_setscore)
            req = SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[1], candidate_ids=[[3, 4]])],
            )
            self.assertEqual(backend.score_set(req), [[[1.5, 1.5]]])
            self.assertEqual(backend.score_set(req), [[[1.5, 1.5]]])


if __name__ == "__main__":
    unittest.main()
