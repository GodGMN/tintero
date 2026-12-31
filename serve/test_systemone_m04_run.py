"""Unit tests for tools/systemone/m04_run.py: determinism comparison and GEN session timeout (no GPU)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from pathlib import Path
from unittest import mock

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


class StaleRenameTest(unittest.TestCase):
    def _runner(self, out: Path):
        runner = m04_run.Runner.__new__(m04_run.Runner)
        runner.args = types.SimpleNamespace(resume=True)
        runner.out = out
        runner.steps = out / "steps"
        runner.logs = out / "logs"
        runner.steps.mkdir(parents=True, exist_ok=True)
        runner.logs.mkdir(parents=True, exist_ok=True)
        return runner

    def test_invalidated_checkpoint_renames_existing_records_and_runs_fresh(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            runner = self._runner(out)
            rec = out / "http" / "hip-q8_0-cases-v1.jsonl"
            rec.parent.mkdir(parents=True)
            rec.write_text("old-record\n", encoding="utf-8")
            marker = runner.steps / "a_http_records_q8_0.json"
            marker.write_text(json.dumps({
                "name": "a_http_records_q8_0",
                "config_hash": "oldhash",
                "files": [str(rec.resolve())],
                "result": {"old": True},
            }), encoding="utf-8")

            def fn():
                stale = list(rec.parent.glob("hip-q8_0-cases-v1.jsonl.stale-*"))
                self.assertEqual(len(stale), 1)
                self.assertEqual(stale[0].read_text(encoding="utf-8"), "old-record\n")
                self.assertFalse(rec.exists())
                rec.write_text("fresh-record\n", encoding="utf-8")
                return {"fresh": True}, [rec]

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                result = runner.run_step("a_http_records_q8_0", {"commit": "new"}, fn)
            self.assertEqual(result, {"fresh": True})
            self.assertEqual(rec.read_text(encoding="utf-8"), "fresh-record\n")
            stale = list(rec.parent.glob("hip-q8_0-cases-v1.jsonl.stale-*"))
            self.assertEqual(len(stale), 1)
            self.assertEqual(stale[0].read_text(encoding="utf-8"), "old-record\n")
            self.assertIn("[stale]", buf.getvalue())
            self.assertIn(stale[0].name, buf.getvalue())
            self.assertEqual(json.loads(marker.read_text())["result"], {"fresh": True})

    def test_matching_checkpoint_still_resumes_without_rename(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            runner = self._runner(out)
            rec = out / "http" / "rec.jsonl"
            rec.parent.mkdir(parents=True)
            rec.write_text("keep\n", encoding="utf-8")
            cfg = {"commit": "same"}
            import hashlib
            cfg_hash = hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:16]
            marker = runner.steps / "a.json"
            marker.write_text(json.dumps({
                "name": "a", "config_hash": cfg_hash,
                "files": [str(rec.resolve())], "result": {"old": True},
            }), encoding="utf-8")

            def fn():
                raise AssertionError("checkpoint should have resumed")

            self.assertEqual(runner.run_step("a", cfg, fn), {"old": True})
            self.assertEqual(rec.read_text(encoding="utf-8"), "keep\n")
            self.assertFalse(list(rec.parent.glob("rec.jsonl.stale-*")))


class MeasureWiringTest(unittest.TestCase):
    def _runner(self, tmp: Path, *, hip_device="GPU-abcdef0123456789",
                hip_pci="0000:03:00.0") -> m04_run.Runner:
        ref = tmp / "ref"
        decider = tmp / "decider"
        command = tmp / "engine"
        for path in (ref, decider):
            path.mkdir(parents=True, exist_ok=True)
        command.write_bytes(b"")
        args = types.SimpleNamespace(
            out=tmp / "out", device="hip", dry_run=False, bench_only=False, dry_run_limit=0,
            hip_engine=str(command), sycl_engine=str(tmp / "sycl"), main_binary=str(tmp / "main"),
            ref_dir=str(ref), decider_dir=str(decider), prod_config=str(tmp / "prod.json"),
            hip_baseline=None, python=str(sys.executable), hip_device=hip_device)
        with mock.patch.object(m04_run, "detect_hip_device", return_value="AMD Radeon AI PRO R9700"), \
                mock.patch.object(m04_run, "detect_hip_pci", return_value=hip_pci):
            return m04_run.Runner(args)

    def test_measure_cmd_passes_compute_pci_and_keeps_env_selection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = self._runner(tmp)
            seen = {}

            def fake_run_py(script, cmd_args, log_path, **kwargs):
                seen["cmd"] = list(cmd_args)
                seen["env"] = dict(kwargs.get("env") or {})
                return 0

            with mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "GPU-abcdef0123456789"}), \
                    mock.patch.object(m04_run, "run_py", side_effect=fake_run_py):
                runner.measure_cmd("q8_0", "snapshot-on", tmp / "out.json", tmp / "log")
            cmd = seen["cmd"]
            self.assertIn("--compute-pci", cmd)
            self.assertEqual(cmd[cmd.index("--compute-pci") + 1], "0000:03:00.0")
            self.assertEqual(seen["env"].get("ROCR_VISIBLE_DEVICES"), "GPU-abcdef0123456789")

    def test_concurrency_cmd_passes_compute_pci(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = self._runner(tmp)
            seen = {}

            class FakeServer:
                url = "http://127.0.0.1:1234"
                proc = types.SimpleNamespace(pid=999)

                def __init__(self, *a, **k):
                    pass

                def __enter__(self):
                    return self

                def __exit__(self, *exc):
                    return False

            def fake_run_py(script, cmd_args, log_path, **kwargs):
                seen["cmd"] = list(cmd_args)
                seen["env"] = dict(kwargs.get("env") or {})
                out_idx = cmd_args.index("--out")
                out_path = Path(cmd_args[out_idx + 1])
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(json.dumps({
                    "state_mode": "teacher", "state_mode_label": "teacher",
                    "state_meta": {}, "energy_label": "label", "power_cap_w": 250.0,
                    "levels": {}, "idle_before": {}, "idle_power_w": None,
                }), encoding="utf-8")
                return 0

            with mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "GPU-abcdef0123456789"}), \
                    mock.patch.object(m04_run, "ServerHandle", FakeServer), \
                    mock.patch.object(m04_run, "run_py", side_effect=fake_run_py):
                runner.step_bench_concurrency("q8_0")
            cmd = seen["cmd"]
            self.assertIn("--compute-pci", cmd)
            self.assertEqual(cmd[cmd.index("--compute-pci") + 1], "0000:03:00.0")
            self.assertEqual(seen["env"].get("ROCR_VISIBLE_DEVICES"), "GPU-abcdef0123456789")

    def test_numeric_hip_device_omits_compute_pci_but_keeps_selection(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            runner = self._runner(tmp, hip_device="1", hip_pci=None)
            self.assertEqual(runner._compute_pci_args(), [])
            seen = {}

            def fake_run_py(script, cmd_args, log_path, **kwargs):
                seen["cmd"] = list(cmd_args)
                seen["env"] = dict(kwargs.get("env") or {})
                return 0

            with mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "1"}), \
                    mock.patch.object(m04_run, "run_py", side_effect=fake_run_py):
                runner.measure_cmd("q8_0", "snapshot-on", tmp / "out.json", tmp / "log")
            self.assertNotIn("--compute-pci", seen["cmd"])
            self.assertEqual(seen["env"].get("ROCR_VISIBLE_DEVICES"), "1")


class HipPciDetectionTest(unittest.TestCase):
    def _fake_card(self, root: Path, card: str, pci: str, unique_id: str) -> None:
        dev = root / "devices" / "pci0000:00" / pci
        dev.mkdir(parents=True, exist_ok=True)
        (dev / "unique_id").write_text(unique_id + "\n", encoding="utf-8")
        card_dir = root / "class" / "drm" / card
        card_dir.mkdir(parents=True, exist_ok=True)
        (card_dir / "device").symlink_to(dev, target_is_directory=True)

    def test_gpu_uuid_resolves_case_insensitively_to_the_right_pci(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._fake_card(root, "card0", "0000:03:00.0", "aaaaaaaaaaaaaaaa")
            self._fake_card(root, "card1", "0000:7f:00.0", "bbbbbbbbbbbbbbbb")
            self.assertEqual(
                m04_run.detect_hip_pci("GPU-BBBBBBBBBBBBBBBB", sysfs=root),
                "0000:7f:00.0")
            self.assertEqual(
                m04_run.detect_hip_pci("gpu-AaAaAaAaAaAaAaAa", sysfs=root),
                "0000:03:00.0")

    def test_numeric_index_list_or_unknown_uuid_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._fake_card(root, "card0", "0000:03:00.0", "aaaaaaaaaaaaaaaa")
            for selection in ("0", "1", "0,1", "GPU-deadbeefdeadbeef", None, ""):
                with self.subTest(selection=selection):
                    self.assertIsNone(m04_run.detect_hip_pci(selection, sysfs=root))

    def test_ambiguous_uuid_match_returns_none(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._fake_card(root, "card0", "0000:03:00.0", "aaaaaaaaaaaaaaaa")
            self._fake_card(root, "card1", "0000:7f:00.0", "aaaaaaaaaaaaaaaa")
            self.assertIsNone(m04_run.detect_hip_pci("GPU-aaaaaaaaaaaaaaaa", sysfs=root))


class CleanEngineEnvTest(unittest.TestCase):
    def test_no_implicit_hip_uuid_when_nothing_is_selected(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ROCR_VISIBLE_DEVICES", None)
            os.environ.pop("TINTERO_HIP_DEVICE", None)
            env = m04_run.clean_engine_env(None, keep_hip=True)
        self.assertNotIn("ROCR_VISIBLE_DEVICES", env)
        self.assertEqual(env.get("TINTERO_QWEN4_MTP"), "0")

    def test_hip_device_selection_is_explicit_or_inherited(self):
        with mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "GPU-old"}, clear=False):
            os.environ.pop("TINTERO_HIP_DEVICE", None)
            self.assertEqual(m04_run.clean_engine_env(None, keep_hip=True)["ROCR_VISIBLE_DEVICES"],
                             "GPU-old")
        with mock.patch.dict(os.environ, {"TINTERO_HIP_DEVICE": "GPU-new",
                                          "ROCR_VISIBLE_DEVICES": "GPU-old"}, clear=False):
            self.assertEqual(m04_run.clean_engine_env(None, keep_hip=True)["ROCR_VISIBLE_DEVICES"],
                             "GPU-new")


class CliRequirementsTest(unittest.TestCase):
    def _run(self, argv):
        err = io.StringIO()
        with mock.patch.object(sys, "argv", ["m04_run.py", *argv]), \
                contextlib.redirect_stderr(err):
            with self.assertRaises(SystemExit) as caught:
                m04_run.main()
        self.assertEqual(caught.exception.code, 2)
        return err.getvalue()

    def test_required_path_options_fail_with_clear_errors(self):
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "out")
            msg = self._run(["--out", out, "--device", "sycl", "--dry-run"])
            self.assertIn("--ref-dir", msg)
            self.assertIn("TINTERO_SYSTEMONE_REF_DIR", msg)
            msg = self._run(["--out", out, "--device", "sycl", "--dry-run", "--ref-dir", td])
            self.assertIn("--decider-dir", msg)
            self.assertIn("TINTERO_DECIDER_DIR", msg)
            msg = self._run(["--out", out, "--device", "hip", "--ref-dir", td,
                             "--decider-dir", td])
            self.assertIn("--prod-config", msg)
            self.assertIn("TINTERO_PROD_CONFIG", msg)

    def test_real_hip_run_requires_explicit_hip_device(self):
        with tempfile.TemporaryDirectory() as td:
            out = str(Path(td) / "out")
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("ROCR_VISIBLE_DEVICES", None)
                os.environ.pop("TINTERO_HIP_DEVICE", None)
                msg = self._run([
                    "--out", out, "--device", "hip", "--ref-dir", td, "--decider-dir", td,
                    "--prod-config", str(Path(td) / "prod.json"),
                ])
            self.assertIn("--hip-device", msg)
            self.assertIn("TINTERO_HIP_DEVICE", msg)



class HipDevicePinTest(unittest.TestCase):
    def test_pin_overrides_foreign_rocr_selection(self):
        with mock.patch.dict(os.environ, {"TINTERO_HIP_DEVICE": "GPU-aa", "ROCR_VISIBLE_DEVICES": "GPU-aa"}):
            env = {"ROCR_VISIBLE_DEVICES": "1"}
            self.assertEqual(m04_run.pin_hip_device(env)["ROCR_VISIBLE_DEVICES"], "GPU-aa")
            self.assertEqual(m04_run.clean_engine_env(None, keep_hip=True)["ROCR_VISIBLE_DEVICES"], "GPU-aa")

if __name__ == "__main__":
    unittest.main()
