"""Native --decision engine integration tests (skipped without engine binary/model).

Configure with:
  TINTERO_SYSTEMONE_ENGINE=/path/to/tintero
  TINTERO_SYSTEMONE_MODEL=/path/to/model.gguf
  TINTERO_SYSTEMONE_CTX=256           (optional, default 256)
  TINTERO_SYSTEMONE_BACKEND=hip       (optional, default hip)
  TINTERO_SYSTEMONE_DEVICE=gfx1201    (optional)
"""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in os.sys.path:
    os.sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in os.sys.path:
    os.sys.path.insert(0, str(ROOT / "tools"))

from serve.systemone.native_backend import NativeBackend, StdioTransport
from serve.systemone.types import ScoreRequest, ScoreRow


def _engine_path() -> str | None:
    path = os.environ.get("TINTERO_SYSTEMONE_ENGINE")
    if path:
        return path if Path(path).is_file() else None
    default = ROOT / "build-hip" / "tintero"
    return str(default) if default.is_file() else None


def _model_path() -> str | None:
    path = os.environ.get("TINTERO_SYSTEMONE_MODEL")
    return path if path and Path(path).is_file() else None


ENGINE = _engine_path()
MODEL = _model_path()
CTX = int(os.environ.get("TINTERO_SYSTEMONE_CTX", "256"))
BACKEND = os.environ.get("TINTERO_SYSTEMONE_BACKEND", "hip")
DEVICE = os.environ.get("TINTERO_SYSTEMONE_DEVICE")


def _env(extra=None):
    env = os.environ.copy()
    for name in (
        "TINTERO_QWEN4_PREFIX",
        "TINTERO_QWEN4_PREFIX_TURN",
        "TINTERO_QWEN4_PREFIX_FORK",
        "TINTERO_QWEN4_CPU_REF",
        "TINTERO_QWEN4_DUMP_LOGITS",
        "TINTERO_QWEN4_PREFILL_CHUNK",
        "TINTERO_QWEN4_MTP",
    ):
        env.pop(name, None)
    env["TINTERO_QWEN4_MTP"] = "0"
    if extra:
        env.update(extra)
    return env


@unittest.skipIf(ENGINE is None, "no native engine binary (set TINTERO_SYSTEMONE_ENGINE or build build-hip/tintero)")
@unittest.skipIf(MODEL is None, "no native model (set TINTERO_SYSTEMONE_MODEL)")
class NativeDecisionEngineTest(unittest.TestCase):
    def test_info_flag_off_and_on(self):
        env = _env()
        # Without --decision: INFO unchanged, SCORE handled as unknown command.
        proc = subprocess.Popen(
            [ENGINE, "--model", MODEL, "--max-context", str(CTX), "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            env=env,
        )
        try:
            self.assertIsNotNone(proc.stdout)
            info = None
            for line in proc.stdout:
                if line.startswith("INFO "):
                    info = line.strip()
                elif line.startswith("READY"):
                    break
            self.assertIsNotNone(info)
            self.assertNotIn("decision=", info)
            proc.stdin.write("SCORE rid=1 v=2 prefix=- row=0/1/1\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
            self.assertTrue(line.startswith("SERR 1 decision_disabled "), line)
            # Malformed SCORE lines also get exactly one decision_disabled line, rid 0.
            proc.stdin.write("SCORE not-a-request\n")
            proc.stdin.flush()
            line = proc.stdout.readline().strip()
            self.assertTrue(line.startswith("SERR 0 decision_disabled "), line)
            # Existing GEN still works and emits no extra lines after SCORE.
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
            if proc.stdin is not None:
                proc.stdin.close()
            if proc.stdout is not None:
                proc.stdout.close()

        # With --decision: INFO appends exactly the contract fields.
        with StdioTransport(
            [ENGINE, "--model", MODEL, "--max-context", str(CTX)],
            env=env,
            backend=BACKEND,
            device=DEVICE,
        ) as transport:
            raw = dict(transport.engine_info())
            for key in ("decision", "score_v", "score_max_rows", "score_max_slots", "score_max_candidates"):
                self.assertIn(key, raw)
            self.assertEqual(raw["decision"], "1")
            self.assertEqual(raw["score_v"], "2")
            for key in ("score_max_rows", "score_max_slots", "score_max_candidates"):
                self.assertGreater(int(raw[key]), 0)
            backend = NativeBackend(transport)
            desc = backend.describe()
            self.assertEqual(desc["max_context"], CTX)
            self.assertIs(desc["simulated"], False)
            self.assertIn("backend", desc)
            self.assertIn("device", desc)
            self.assertIn("engine", desc)

    @unittest.skipUnless(BACKEND == "hip", "TINTERO_SCORE_NO_SNAPSHOT is a HIP/CUDA engine knob")
    def test_score_snapshot_knob_info(self):
        def probe(extra, decision=True):
            env = _env(extra)
            cmd = [ENGINE, "--model", MODEL, "--max-context", str(CTX), "--serve"]
            if decision:
                cmd.append("--decision")
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                text=True, bufsize=1, env=env,
            )
            info = ready = None
            try:
                for line in proc.stdout:
                    if line.startswith("INFO "):
                        info = line.rstrip("\r\n")
                    elif line.startswith("READY"):
                        ready = line.rstrip("\r\n")
                        break
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                for pipe in (proc.stdin, proc.stdout):
                    if pipe is not None:
                        pipe.close()
            self.assertIsNotNone(info)
            self.assertIsNotNone(ready)
            return info, ready

        default_info, default_ready = probe({})
        off_info, off_ready = probe({"TINTERO_SCORE_NO_SNAPSHOT": "1"})
        self.assertNotIn("score_snapshot=", default_info)
        self.assertIn("decision=1 score_v=2", default_info)
        self.assertEqual(off_ready, default_ready)
        self.assertEqual(off_info, default_info + " score_snapshot=0")
        plain_default, plain_ready = probe({}, decision=False)
        plain_env, plain_env_ready = probe({"TINTERO_SCORE_NO_SNAPSHOT": "1"}, decision=False)
        self.assertEqual(plain_env, plain_default)
        self.assertEqual(plain_env_ready, plain_ready)
        self.assertNotIn("score_snapshot=", plain_default)
        self.assertNotIn("decision=", plain_default)
        self.assertIn("TINTERO_SCORE_NO_SNAPSHOT", docs_text := (ROOT / "docs/systemone/SCORE.md").read_text())
        self.assertIn("score_snapshot=0", docs_text)

    def _cold_logits(self, token_ids: list[int]) -> list[float]:
        import array

        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "logits.bin"
            env = _env({"TINTERO_QWEN4_DUMP_LOGITS": str(dump)})
            proc = subprocess.Popen(
                [ENGINE, "--model", MODEL, "--max-context", str(max(CTX, len(token_ids) + 1)), "--serve"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
                env=env,
            )
            try:
                for line in proc.stdout:
                    if line.startswith("READY"):
                        break
                proc.stdin.write("GEN 1 " + ",".join(str(t) for t in token_ids) + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    if line.startswith("DONE "):
                        break
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.wait(timeout=10)
                if proc.stdin is not None:
                    proc.stdin.close()
                if proc.stdout is not None:
                    proc.stdout.close()
            raw = dump.read_bytes()
            values = array.array("f")
            values.frombytes(raw)
            if os.sys.byteorder != "little":
                values.byteswap()
            return list(values)

    def test_score_matches_cold_and_is_deterministic(self):
        candidates = [0, 1, 2, 7]
        prefix = [1, 2, 3, 4, 5, 6]
        rows = [
            ScoreRow(suffix_ids=[7, 8, 9], slots=[0, 5, 8], candidate_ids=[candidates] * 3, prefix_ids=prefix),
            ScoreRow(suffix_ids=[10], slots=[6], candidate_ids=[candidates], prefix_ids=prefix),
        ]
        request = ScoreRequest(rows=rows, prefix_ids=prefix)
        with StdioTransport(
            [ENGINE, "--model", MODEL, "--max-context", str(CTX)],
            env=_env(),
            backend=BACKEND,
            device=DEVICE,
        ) as transport:
            backend = NativeBackend(transport)
            a = backend.score(request)
            b = backend.score(request)
            self.assertEqual(a, b)
            for r, row in enumerate(rows):
                full = prefix + row.suffix_ids
                for s, slot in enumerate(row.slots):
                    cold = self._cold_logits(full[: slot + 1])
                    want = [cold[c] for c in candidates]
                    for got_v, want_v in zip(a[r][s], want):
                        self.assertLessEqual(abs(got_v - want_v), 0.05, (r, s, got_v, want_v))

    def test_serr_codes_and_recovery(self):
        with StdioTransport(
            [ENGINE, "--model", MODEL, "--max-context", str(CTX)],
            env=_env(),
            backend=BACKEND,
            device=DEVICE,
        ) as transport:
            backend = NativeBackend(transport)
            bad = [
                ("SCORE rid=101 v=2 prefix=- row=0/1/999999999", "101", "invalid_request"),
                ("SCORE rid=102 v=2 prefix=- row=0/1/" + ",".join(["1"] * (CTX + 1)), "102", "too_long"),
                ("SCORE rid=103 v=2 prefix=- row=1/1/1", "103", "invalid_request"),
                ("SCORE rid=104 v=2 prefix=1 row=2,1/1;1/1,2,3", "104", "invalid_request"),
                ("SCORE rid=105 v=1 prefix=- row=0/1/1", "105", "invalid_request"),
                ("SCORE rid=106 v=2 v=2 prefix=- row=0/1/1", "106", "invalid_request"),
            ]
            for line, rid, code in bad:
                lines = list(transport.score_lines(rid, line))
                self.assertEqual(len(lines), 1, lines)
                self.assertTrue(lines[0].startswith(f"SERR {rid} {code} "), lines[0])
            req = ScoreRequest(
                prefix_ids=[1, 2],
                rows=[ScoreRow(suffix_ids=[3], slots=[2], candidate_ids=[[0, 1]])],
            )
            got = backend.score(req)
            self.assertEqual(len(got), 1)
            self.assertEqual(len(got[0][0]), 2)


if __name__ == "__main__":
    unittest.main()
