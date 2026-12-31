"""Unit tests for tools/systemone/m04_run.py: determinism comparison and GEN session timeout (no GPU)."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tools" / "systemone"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import m04_run  # noqa: E402


def _record(ci: int, rows: list[list[list[float]]], answers=None) -> dict:
    return {"case_index": ci, "answers": answers if answers is not None else {"q0": {"p": [0.5, 0.5]}},
            "rows": [{"logits": slots} for slots in rows]}


ROWS = [[[0.25, -1.5], [2.0, 0.5, -0.75]], [[1.0, 3.0]]]


class CompareRecordLogitsTest(unittest.TestCase):
    def _cmp(self, recs_a, recs_b):
        with tempfile.TemporaryDirectory() as td:
            pa, pb = Path(td) / "a.jsonl", Path(td) / "b.jsonl"
            pa.write_text("".join(json.dumps(r) + "\n" for r in recs_a), encoding="utf-8")
            pb.write_text("".join(json.dumps(r) + "\n" for r in recs_b), encoding="utf-8")
            return m04_run.compare_record_logits(pa, pb)

    def test_identical_records_are_bitwise_identical(self):
        recs = [_record(0, ROWS), _record(1, ROWS)]
        self.assertTrue(self._cmp(recs, recs)["bitwise_identical"])

    def test_different_case_sets_are_not_identical(self):
        res = self._cmp([_record(0, ROWS), _record(1, ROWS)], [_record(0, ROWS), _record(2, ROWS)])
        self.assertFalse(res["bitwise_identical"])
        self.assertEqual(res["only_a"], [1])
        self.assertEqual(res["only_b"], [2])

    def test_missing_row_is_not_identical(self):
        res = self._cmp([_record(0, ROWS)], [_record(0, ROWS[:1])])
        self.assertFalse(res["bitwise_identical"])
        self.assertTrue(res["structure_mismatches"])

    def test_missing_slot_is_not_identical(self):
        res = self._cmp([_record(0, ROWS)], [_record(0, [ROWS[0][:1], ROWS[1]])])
        self.assertFalse(res["bitwise_identical"])
        self.assertTrue(res["structure_mismatches"])

    def test_shorter_logit_vector_is_not_identical(self):
        res = self._cmp([_record(0, ROWS)], [_record(0, [[ROWS[0][0], ROWS[0][1][:2]], ROWS[1]])])
        self.assertFalse(res["bitwise_identical"])
        self.assertTrue(res["structure_mismatches"])

    def test_duplicate_case_index_is_rejected(self):
        with self.assertRaises(ValueError):
            self._cmp([_record(0, ROWS), _record(1, ROWS), _record(1, ROWS)],
                      [_record(0, ROWS), _record(1, ROWS)])

    def test_one_bit_difference_is_not_identical(self):
        other = [[[0.25, -1.5], [2.0, 0.5, -0.7500001]], [[1.0, 3.0]]]
        self.assertFalse(self._cmp([_record(0, ROWS)], [_record(0, other)])["bitwise_identical"])


FAKE_ENGINE = textwrap.dedent("""\
    #!{python}
    import os, sys, time
    from pathlib import Path
    mode = sys.argv[sys.argv.index("--fake-mode") + 1]
    sys.stderr.write("x" * 200000)          # more than a pipe buffer: must be drained
    sys.stderr.flush()
    if mode == "silent":
        time.sleep(30)
        sys.exit(0)
    if mode == "serve-silent":
        time.sleep(30)
        sys.exit(0)
    print("READY 256 stop", flush=True)
    if mode == "serve-quit":
        for raw in sys.stdin:
            if raw.strip() == "QUIT":
                break
        sys.exit(0)
    if mode.startswith("dump-"):
        dump = Path(os.environ["TINTERO_QWEN4_DUMP_LOGITS"])
        sys.stdin.readline()
        dump.write_bytes(b"abcd")
        print("T 7")
        print("T 8")
        print("DONE 2", flush=True)
        sys.stdin.readline()
        if mode == "dump-slow":
            time.sleep(0.7)
        if mode != "dump-missing":
            dump.write_bytes(b"" if mode == "dump-empty" else b"efgh")
        if mode != "dump-no-token":
            print("T 8")
        print("DONE 1", flush=True)
        sys.stdin.readline()
        sys.exit(0)
    line = sys.stdin.readline()
    if mode == "slow":
        time.sleep(0.5)
    print("T 7", flush=True)
    print("DONE", flush=True)
    sys.stdin.readline()
""")


class ServeGenTokensTimeoutTest(unittest.TestCase):
    def _engine(self, tmp: Path) -> Path:
        exe = tmp / "fake-engine"
        exe.write_text(FAKE_ENGINE.replace("{python}", sys.executable), encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def _run(self, mode: str, timeout: float):
        with tempfile.TemporaryDirectory() as td:
            exe = self._engine(Path(td))
            return m04_run.Runner._serve_gen_tokens(
                None, exe, Path(td) / "model.gguf", [[1, 2, 3]], 1, 256, dict(os.environ),
                ["--fake-mode", mode], None, timeout=timeout)

    def _parity(self, mode, timeout=5.0):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            return m04_run.Runner._serve_gen_prompts(
                None, self._engine(root), root / "model.gguf", [[1, 2]], 2, 256,
                dict(os.environ), ["--fake-mode", mode], None, root / "logits", timeout)

    def test_parity_checks_both_dumps(self):
        row, = self._parity("dump-ok")
        self.assertEqual(row["tokens"], [7, 8])
        self.assertNotEqual(row["step1_logits_sha256"], row["step2_logits_sha256"])

    def test_parity_rejects_incomplete_second_step(self):
        for mode in ("dump-missing", "dump-empty", "dump-no-token"):
            with self.subTest(mode=mode), self.assertRaises(RuntimeError):
                self._parity(mode)

    def test_parity_timeout_during_second_step(self):
        with self.assertRaises(TimeoutError):
            self._parity("dump-slow", 0.3)

    def test_fast_engine_returns_tokens(self):
        self.assertEqual(self._run("fast", 10.0), [[7]])

    def test_slow_gen_output_times_out(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self._run("slow", 0.15)
        self.assertLess(time.monotonic() - started, 3.0)

    def test_silent_engine_times_out_waiting_for_ready(self):
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self._run("silent", 0.3)
        self.assertLess(time.monotonic() - started, 3.0)


class HipServeSessionTest(unittest.TestCase):
    """The HIP baseline session drains stderr and bounds READY/reads (no GPU)."""

    def _engine(self, tmp: Path) -> Path:
        exe = tmp / "fake-engine"
        exe.write_text(FAKE_ENGINE.replace("{python}", sys.executable), encoding="utf-8")
        exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
        return exe

    def test_hip_session_drains_200kb_stderr_before_ready_without_hanging(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = self._engine(root)
            script = (
                "import os, sys\n"
                f"sys.path.insert(0, {str(ROOT)!r})\n"
                f"sys.path.insert(0, {str(ROOT / 'tools' / 'systemone')!r})\n"
                "import m04_run\n"
                f"s = m04_run.Runner._serve_session(None, {str(exe)!r}, {str(root / 'model.gguf')!r}, "
                f"decision=False, ctx=128, dump={str(root / 'dump')!r}, env=dict(os.environ), "
                "extra_args=['--fake-mode', 'serve-quit'], eos_sentinel=1)\n"
                "try:\n"
                "    assert s.ready.startswith('READY'), s.ready\n"
                "    print('READY_OK', flush=True)\n"
                "finally:\n"
                "    s.close()\n"
            )
            res = subprocess.run([sys.executable, "-c", script], cwd=str(ROOT),
                                 capture_output=True, text=True, timeout=5)
            self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
            self.assertIn("READY_OK", res.stdout)

    def test_hip_session_bounds_ready_wait(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exe = self._engine(root)
            started = time.monotonic()
            with self.assertRaises(TimeoutError):
                m04_run.Runner._serve_session(
                    None, exe, root / "model.gguf", decision=False, ctx=128,
                    dump=root / "dump", env=dict(os.environ),
                    extra_args=["--fake-mode", "serve-silent"], eos_sentinel=1, timeout=0.3)
            self.assertLess(time.monotonic() - started, 3.0)


if __name__ == "__main__":
    unittest.main()
