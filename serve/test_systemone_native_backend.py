"""NativeBackend v2 over the frozen ScoreTransport (no engine binary needed)."""

from __future__ import annotations

import sys
import threading
import unittest
from collections.abc import Mapping

from serve.systemone.errors import EngineError, InvalidRequest, ModelNotLoaded, StateTooLong
from serve.systemone.native_backend import NativeBackend, StdioTransport
from serve.systemone.types import ScoreRequest, ScoreRow
from serve.systemone.wire import encode_score, format_logit


def _request():
    return ScoreRequest(
        prefix_ids=[10, 11, 12],
        rows=[
            ScoreRow(suffix_ids=[20, 21], slots=[4], candidate_ids=[[1, 2, 3]]),
            ScoreRow(suffix_ids=[30, 31, 32], slots=[3, 5], candidate_ids=[[1, 2], [1, 2, 3, 4]]),
        ],
    )


class FakeTransport:
    def __init__(self, info=None, response=None):
        self.info = {
            "engine": "qwen4-native",
            "engine_kind": "qwen4",
            "ctx": "8192",
            "decision": "1",
            "score_v": "2",
            "backend": "hip",
            "device": "gfx1201",
        } if info is None else info
        self.response = response
        self.calls = []
        self.fail = None
        self._rid = 0

    def engine_info(self):
        if not isinstance(self.info, Mapping):
            return self.info
        return self.info

    def next_rid(self):
        if isinstance(self.info, Mapping) and self.fail is not None and isinstance(self.fail, str):
            pass
        self._rid += 1
        return str(self._rid)

    def score_lines(self, rid, line):
        self.calls.append((rid, line))
        if self.fail is not None:
            raise self.fail
        if self.response is not None:
            yield from self.response(rid, line)
            return
        tokens = line.split()
        fields = dict(t.split("=", 1) for t in tokens[1:] if "=" in t)
        rid = fields["rid"]
        row_parts = [t[4:] for t in tokens if t.startswith("row=")]
        lines = []
        total_slots = 0
        for r, row in enumerate(row_parts):
            slots_s, cands_s, _ = row.split("/")
            lists = cands_s.split(";")
            for s, cand_list in enumerate(lists):
                n = len(cand_list.split(","))
                vals = [float(r * 100 + total_slots * 10 + k) + 0.25 for k in range(n)]
                lines.append(f"SL {rid} {r} {s} " + ",".join(format_logit(v) for v in vals))
                total_slots += 1
        lines.append(
            f"SDONE {rid} rows={len(row_parts)} prefix_tokens=3 row_tokens=5 prefill_ms=1.0 rows_ms=2.0"
        )
        yield from lines


class NativeBackendUnitTest(unittest.TestCase):
    def test_refuses_without_decision_and_wrong_version_or_types(self):
        base = {"engine": "qwen4-native", "ctx": "8192", "decision": "1", "score_v": "2"}
        cases = [
            {**base, "decision": "0"},
            {**base, "score_v": "1"},
            {**base, "score_v": "3"},
            {**base, "ctx": "0"},
            {**base, "ctx": "abc"},
            {**base, "ctx": 8192},
            {**base, "decision": 1},
            {**base, "engine": 123},
            {**base, "backend": 7},
            {k: v for k, v in base.items() if k != "decision"},
            {k: v for k, v in base.items() if k != "score_v"},
            {k: v for k, v in base.items() if k != "ctx"},
        ]
        for info in cases:
            with self.subTest(info=info), self.assertRaises(EngineError):
                NativeBackend(FakeTransport(info=info))

    def test_describe_fields(self):
        t = FakeTransport()
        backend = NativeBackend(t, model_sha256="abc123")
        desc = backend.describe()
        self.assertEqual(desc["name"], "native")
        self.assertIs(desc["simulated"], False)
        self.assertEqual(desc["max_context"], 8192)
        self.assertEqual(desc["backend"], "hip")
        self.assertEqual(desc["device"], "gfx1201")
        self.assertEqual(desc["engine"], "qwen4-native")
        self.assertEqual(desc["model_sha256"], "abc123")
        self.assertNotIn("model_sha256", NativeBackend(t).describe())
        info = {"engine": "qwen4-sycl", "ctx": "4096", "decision": "1", "score_v": "2"}
        self.assertEqual(NativeBackend(FakeTransport(info=info)).describe()["backend"], "sycl")
        info = {"engine": "qwen4-metal", "ctx": "4096", "decision": "1", "score_v": "2"}
        self.assertEqual(NativeBackend(FakeTransport(info=info)).describe()["backend"], "metal")

    def test_score_roundtrip_uses_transport_next_rid(self):
        t = FakeTransport()
        backend = NativeBackend(t)
        req = _request()
        logits = backend.score(req)
        self.assertEqual([len(r) for r in logits], [1, 2])
        self.assertEqual(len(logits[0][0]), 3)
        self.assertEqual([len(s) for s in logits[1]], [2, 4])
        for r in range(2):
            for s in range(len(logits[r])):
                for k, v in enumerate(logits[r][s]):
                    self.assertEqual(v, float(r * 100 + (0 if r == 0 else 1 + s) * 10 + k) + 0.25)
        self.assertEqual([c[0] for c in t.calls], ["1"])
        self.assertEqual(t.calls[0][1], encode_score("1", req))
        self.assertTrue(t.calls[0][1].startswith("SCORE rid=1 v=2 "))
        self.assertEqual(backend.last_timings, {
            "prefill_ms": 1.0, "rows_ms": 2.0, "prefix_tokens": 3, "row_tokens": 5,
        })
        backend.score(req)
        self.assertEqual([c[0] for c in t.calls], ["1", "2"])
        self.assertEqual(backend.last_timings["prefill_ms"], 1.0)

    def test_transport_next_rid_failure_and_invalid_rid(self):
        class BadRid(FakeTransport):
            def next_rid(self):
                return "r1"
        with self.assertRaises(EngineError):
            NativeBackend(BadRid()).score(_request())
        class BoomRid(FakeTransport):
            def next_rid(self):
                raise RuntimeError("no rid")
        with self.assertRaises(EngineError):
            NativeBackend(BoomRid()).score(_request())

    def test_invalid_request_rejected_before_transport(self):
        t = FakeTransport()
        backend = NativeBackend(t)
        bad = ScoreRequest(prefix_ids=[1, 2], rows=[])
        with self.assertRaises(InvalidRequest):
            backend.score(bad)
        bad2 = ScoreRequest(
            prefix_ids=[1, 2],
            rows=[ScoreRow(suffix_ids=[3], slots=[5], candidate_ids=[[1]])],
        )
        with self.assertRaises(InvalidRequest):
            backend.score(bad2)
        bad3 = ScoreRequest(
            prefix_ids=[1, 2],
            rows=[ScoreRow(suffix_ids=[3, 4], slots=[4, 3], candidate_ids=[[1], [1]])],
        )
        with self.assertRaises(InvalidRequest):
            backend.score(bad3)
        self.assertEqual(t.calls, [])

    def test_serr_mapping(self):
        req = _request()
        cases = {
            "too_long": (StateTooLong, "state_too_long", 413),
            "invalid_request": (InvalidRequest, "invalid_request", 400),
            "engine_error": (EngineError, "engine_error", 500),
            "decision_disabled": (ModelNotLoaded, "model_not_loaded", 503),
        }
        for code, (exc_type, api_code, status) in cases.items():
            def response(rid, line, code=code):
                yield f"SERR {rid} {code} something bad"
            t = FakeTransport(response=response)
            backend = NativeBackend(t)
            with self.subTest(code=code), self.assertRaises(exc_type) as cm:
                backend.score(req)
            self.assertEqual(cm.exception.code, api_code)
            self.assertEqual(cm.exception.status, status)

    def test_transport_failure_mapped(self):
        for failure in (OSError("dead pipe"), RuntimeError("engine died"), TimeoutError("slow")):
            t = FakeTransport()
            t.fail = failure
            backend = NativeBackend(t)
            with self.subTest(failure=type(failure).__name__), self.assertRaises(EngineError) as cm:
                backend.score(_request())
            self.assertEqual(cm.exception.code, "engine_error")

    def test_last_timings_is_a_per_thread_snapshot(self):
        class TimedTransport(FakeTransport):
            def __init__(self):
                super().__init__()
                self._lock = threading.Lock()

            def next_rid(self):
                with self._lock:
                    return super().next_rid()

            def score_lines(self, rid, line):
                lines = list(super().score_lines(rid, line))
                lines[-1] = (
                    f"SDONE {rid} rows=2 prefix_tokens=3 row_tokens=5 "
                    f"prefill_ms={float(rid)} rows_ms={2.0 * float(rid)}"
                )
                yield from lines

        backend = NativeBackend(TimedTransport())
        first_scored = threading.Event()
        second_scored = threading.Event()
        seen = {}
        errors = []

        def first():
            try:
                backend.score(_request())
                first_scored.set()
                second_scored.wait(timeout=5.0)
                seen["first"] = backend.last_timings
            except BaseException as exc:  # noqa: BLE001 - forwarded to the assertion
                errors.append(exc)

        def second():
            try:
                first_scored.wait(timeout=5.0)
                backend.score(_request())
                second_scored.set()
            except BaseException as exc:  # noqa: BLE001 - forwarded to the assertion
                errors.append(exc)

        threads = [
            threading.Thread(target=first, name="score-first"),
            threading.Thread(target=second, name="score-second"),
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=5.0)
        self.assertFalse(any(thread.is_alive() for thread in threads),
                         "watchdog: overlapping scores did not finish")
        self.assertEqual(errors, [])
        # The first request must keep its own timings even after the second scored.
        self.assertEqual(seen["first"]["prefill_ms"], 1.0)
        self.assertEqual(seen["first"]["rows_ms"], 2.0)
        self.assertEqual(seen["first"]["prefix_tokens"], 3)
        self.assertEqual(seen["first"]["row_tokens"], 5)

    def test_backend_does_not_serialize_calls(self):
        # The transport owns serialization; both concurrent calls must reach it.
        barrier = threading.Barrier(2, timeout=3.0)
        class ParallelTransport(FakeTransport):
            def __init__(self):
                super().__init__()
                self._rid_lock = threading.Lock()
            def next_rid(self):
                with self._rid_lock:
                    return super().next_rid()
            def score_lines(self, rid, line):
                barrier.wait()
                yield from super().score_lines(rid, line)
        backend = NativeBackend(ParallelTransport())
        results, errors = [], []
        def worker():
            try:
                results.append(backend.score(ScoreRequest(
                    prefix_ids=[], rows=[ScoreRow(suffix_ids=[1], slots=[0], candidate_ids=[[2]])])))
            except Exception as exc:  # pragma: no cover
                errors.append(exc)
        threads = [threading.Thread(target=worker) for _ in range(2)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5)
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 2)
        for result in results:
            self.assertEqual(result, [[[0.25]]])

    def test_malformed_response_mapped(self):
        def response(rid, line):
            yield f"SL {rid} 0 0 0x0p+0"
            yield f"SDONE {rid} rows=2 prefix_tokens=3 row_tokens=5 prefill_ms=1 rows_ms=1"
        backend = NativeBackend(FakeTransport(response=response))
        with self.assertRaises(EngineError):
            backend.score(_request())


_FAKE_ENGINE = r"""
import sys

def emit(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

emit("INFO engine=fake-native engine_kind=qwen4 ctx=64 decision=1 score_v=2")
emit("READY 64 stop")
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line.startswith("SCORE "):
        continue
    parts = line.split()
    rid = parts[1].split("=", 1)[1]
    rows = [p[4:].split("/") for p in parts if p.startswith("row=")]
    for r, (slots, cands, _suffix) in enumerate(rows):
        for s, cl in enumerate(cands.split(";")):
            n = len(cl.split(","))
            emit(f"SL {rid} {r} {s} " + ",".join(["0x1.8p+0"] * n))
    emit(f"SDONE {rid} rows={len(rows)} prefix_tokens=0 row_tokens=1 prefill_ms=0 rows_ms=0")
"""

_SLOW_ENGINE = r"""
import sys, time

def emit(s):
    sys.stdout.write(s + "\n")
    sys.stdout.flush()

emit("INFO engine=fake-native ctx=64 decision=1 score_v=2")
emit("READY 64 stop")
n = 0
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if not line.startswith("SCORE "):
        continue
    n += 1
    rid = line.split()[1].split("=", 1)[1]
    if n == 1:
        time.sleep(0.8)
    emit(f"SL {rid} 0 0 0x1.8p+0")
    emit(f"SDONE {rid} rows=1 prefix_tokens=0 row_tokens=1 prefill_ms=0 rows_ms=0")
    if n == 1:
        sys.stderr.write("SENT1\n")
        sys.stderr.flush()
"""

_CLOSED_STDOUT_ENGINE = r"""
import os, sys
sys.stdout.write("INFO engine=fake-native ctx=64 decision=1 score_v=2\nREADY 64 stop\n")
sys.stdout.flush()
os.close(1)
while sys.stdin.read(1):
    pass
"""

_STALLED_STDIN_ENGINE = r"""
import sys, time
sys.stdout.write("INFO engine=fake-native ctx=64 decision=1 score_v=2\nREADY 64 stop\n")
sys.stdout.flush()
time.sleep(1.0)
"""


class StdioTransportTest(unittest.TestCase):
    def test_spawns_serve_decision_next_rid_and_scores(self):
        transport = StdioTransport(
            [sys.executable, "-u", "-c", _FAKE_ENGINE],
            backend="hip",
            device="gfx1201",
        )
        try:
            info = transport.engine_info()
            self.assertTrue(all(isinstance(v, str) for v in info.values()))
            self.assertEqual(info["decision"], "1")
            self.assertEqual(info["score_v"], "2")
            self.assertEqual(info["backend"], "hip")
            self.assertEqual(info["device"], "gfx1201")
            self.assertIn("--serve", transport.argv)
            self.assertIn("--decision", transport.argv)
            self.assertEqual(transport.next_rid(), "1")
            self.assertEqual(transport.next_rid(), "2")
            backend = NativeBackend(transport)
            req = ScoreRequest(
                prefix_ids=[],
                rows=[ScoreRow(suffix_ids=[1], slots=[0], candidate_ids=[[2, 3]])],
            )
            logits = backend.score(req)
            self.assertEqual(logits, [[[1.5, 1.5]]])
            self.assertEqual(backend.score(req), logits)
        finally:
            transport.close()

    def test_concurrent_scores_are_serialized(self):
        with StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE]) as transport:
            backend = NativeBackend(transport)
            req = ScoreRequest(prefix_ids=[], rows=[ScoreRow(suffix_ids=[1], slots=[0], candidate_ids=[[2]])])
            results = []
            errors = []
            def worker():
                try:
                    results.append(backend.score(req))
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)
            threads = [threading.Thread(target=worker) for _ in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10)
            self.assertEqual(errors, [])
            self.assertEqual(results, [[[[1.5]]]] * 4)

    def test_timeout_raises_and_drains_abandoned_rid(self):
        with StdioTransport([sys.executable, "-u", "-c", _SLOW_ENGINE], timeout=0.5) as transport:
            rid1 = transport.next_rid()
            gen = transport.score_lines(rid1, f"SCORE rid={rid1} v=2 prefix=- row=0/1/1")
            with self.assertRaises(TimeoutError):
                next(gen)
            gen.close()
            rid2 = transport.next_rid()
            lines = list(transport.score_lines(rid2, f"SCORE rid={rid2} v=2 prefix=- row=0/1/1"))
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith(f"SL {rid2} "))
            self.assertTrue(lines[1].startswith(f"SDONE {rid2} "))

    def test_context_manager_and_dead_engine(self):
        with StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE]) as transport:
            info = transport.engine_info()
            self.assertEqual(info["ctx"], "64")
        dead = StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE])
        dead._proc.kill()
        dead._proc.wait(timeout=5)
        try:
            with self.assertRaises((RuntimeError, TimeoutError)):
                list(dead.score_lines("99", "SCORE rid=99 v=2 prefix=- row=0/1/1"))
        finally:
            dead.close()

    def test_abandon_drains_and_discards_lines(self):
        import time

        with StdioTransport([sys.executable, "-u", "-c", _SLOW_ENGINE], timeout=0.2) as transport:
            rid = transport.next_rid()
            gen = transport.score_lines(rid, f"SCORE rid={rid} v=2 prefix=- row=0/1/1")
            with self.assertRaises(TimeoutError):
                next(gen)
            gen.close()
            deadline = time.monotonic() + 3.0
            while "SENT1" not in transport.stderr_tail() and time.monotonic() < deadline:
                time.sleep(0.02)
            self.assertIn("SENT1", transport.stderr_tail())
            deadline = time.monotonic() + 1.0
            while transport._discarded_lines < 2 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(transport._discarded_lines, 2)
            self.assertEqual(transport._lines.qsize(), 0)
            self.assertNotIn(rid, transport._abandoned)

    def test_expired_deadline_after_lock_acquire_does_not_write(self):
        import time

        class SlowLock:
            def __init__(self):
                self.released = False
            def acquire(self, timeout=None):
                time.sleep(0.1)
                return True
            def release(self):
                self.released = True

        class RecordingStdin:
            def __init__(self, inner):
                self.inner = inner
                self.written = []
            def write(self, text):
                self.written.append(text)
                return self.inner.write(text)
            def flush(self):
                return self.inner.flush()
            def close(self):
                return self.inner.close()

        with StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE], timeout=0.05) as transport:
            original_lock = transport._lock
            original_in = transport._proc.stdin
            slow = SlowLock()
            recording = RecordingStdin(original_in)
            transport._lock = slow
            transport._proc.stdin = recording
            try:
                with self.assertRaises(TimeoutError):
                    list(transport.score_lines("5", "SCORE rid=5 v=2 prefix=- row=0/1/1"))
                self.assertTrue(slow.released)
                self.assertEqual(recording.written, [])
                self.assertEqual(transport._abandoned, set())
            finally:
                transport._lock = original_lock
                transport._proc.stdin = original_in

    def test_stdout_closed_without_exit_fails_immediately_on_later_calls(self):
        import time

        with StdioTransport(
            [sys.executable, "-u", "-c", _CLOSED_STDOUT_ENGINE],
            timeout=5.0,
            startup_timeout=5.0,
        ) as transport:
            for _ in range(2):
                start = time.monotonic()
                with self.assertRaises(RuntimeError):
                    list(transport.score_lines("5", "SCORE rid=5 v=2 prefix=- row=0/1/1"))
                self.assertLess(time.monotonic() - start, 0.5)

    def test_partial_request_write_timeout_breaks_transport(self):
        import time

        # Larger than the pipe capacity, so the first os.write succeeds with
        # part of the line and the remaining select() waits for the deadline.
        line = "SCORE rid=5 v=2 prefix=" + ",".join(["1"] * 150000) + " row=0/1/1"
        self.assertGreater(len(line), 1 << 17)
        with StdioTransport(
            [sys.executable, "-u", "-c", _STALLED_STDIN_ENGINE],
            timeout=0.05,
            startup_timeout=5.0,
        ) as transport:
            start = time.monotonic()
            with self.assertRaises(TimeoutError):
                list(transport.score_lines("5", line))
            elapsed = time.monotonic() - start
            self.assertLess(elapsed, 0.5)
            with self.assertRaises(RuntimeError) as ctx:
                list(transport.score_lines("6", "SCORE rid=6 v=2 prefix=- row=0/1/1"))
            self.assertIn("broken", str(ctx.exception))
            transport._proc.wait(timeout=2)
            self.assertIsNotNone(transport._proc.poll())

    def test_write_timeout_before_any_byte_keeps_transport_usable(self):
        from unittest import mock

        line = "SCORE rid=7 v=2 prefix=- row=0/1/1"
        with StdioTransport(
            [sys.executable, "-u", "-c", _FAKE_ENGINE],
            timeout=0.05,
            startup_timeout=5.0,
        ) as transport:
            with mock.patch("serve.systemone.native_backend.select.select",
                            return_value=([], [], [])):
                with self.assertRaises(TimeoutError):
                    list(transport.score_lines("7", line))
            self.assertNotIn("7", transport._abandoned)
            lines = list(transport.score_lines("8", "SCORE rid=8 v=2 prefix=- row=0/1/1"))
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("SL 8 "))

    def test_close_never_writes_through_stdin_wrapper(self):
        class NoWriteStdin:
            def __init__(self, inner):
                self.inner = inner
                self.close_calls = 0

            def write(self, text):
                raise AssertionError("close() must not write through the text wrapper")

            def flush(self):
                raise AssertionError("close() must not flush the text wrapper")

            def close(self):
                self.close_calls += 1
                try:
                    return self.inner.close()
                except Exception:
                    return None

        transport = StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE])
        original = transport._proc.stdin
        wrapper = NoWriteStdin(original)
        transport._proc.stdin = wrapper
        try:
            transport.close()
        finally:
            transport._proc.stdin = original
            transport.close()
        self.assertGreaterEqual(wrapper.close_calls, 1)
        self.assertIsNotNone(transport._proc.poll())

    def test_large_request_is_written_in_partial_chunks(self):
        line = "SCORE rid=5 v=2 prefix=" + ",".join(["1"] * 150000) + " row=0/1/1"
        with StdioTransport([sys.executable, "-u", "-c", _FAKE_ENGINE]) as transport:
            lines = list(transport.score_lines("5", line))
            self.assertEqual(len(lines), 2)
            self.assertTrue(lines[0].startswith("SL 5 "))
            self.assertTrue(lines[1].startswith("SDONE 5 "))


if __name__ == "__main__":
    unittest.main()
