#!/usr/bin/env python3
"""Unit tests for bench_matrix.py helpers, comparison labels, and rebaseline."""
from __future__ import annotations

import contextlib
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "systemone"
for p in (ROOT, TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import bench_matrix as B  # noqa: E402
import bench_matrix_compare as C  # noqa: E402
import bench_matrix_rebaseline as R  # noqa: E402
import bench_matrix_rederive_shared_device as RD  # noqa: E402


class FakeMeter:
    method = "fake-meter"
    hwmon_dir = None
    power_cap_w = None

    def __init__(self, values):
        self.values = list(values)
        self.i = 0

    def measure_idle(self, seconds):
        time.sleep(seconds)
        value = self.values[min(self.i, len(self.values) - 1)]
        self.i += 1
        return {"power_w": {"card": value}}


class FakePowerMeter:
    method = "fake-power"
    hwmon_dir = None
    power_cap_w = None
    power1_average = None
    power_sensors = {}
    energy_sources = {}
    hz = 20.0

    def has_counter(self):
        return False

    def has_power(self):
        return True

    def measure_idle(self, seconds):
        return {"power_w": {"card": 0.0}}


class FakeCtx:
    profile = "hip"
    backend = "hip"
    label = "fake-device"
    card_name = "card0"
    pci_dir = "/sys/devices/fake"
    pci_address = "0000:03:00.0"
    vendor = "0x1002"
    device_id = "0x1111"
    hwmon = None

    def read_clocks(self):
        return {}

    def read_sysfs_mem(self):
        return {}

    def sysfs_path(self, name):
        return None


class FakeStdioDriver:
    def __init__(self, profile, model, engine, model_path, max_context, engine_args,
                 env_extra, timeout, device_label=None):
        self.profile = profile
        self.model = model
        self.env = B.build_engine_env(profile, model, env_extra)
        self.max_context = max_context
        self.info = {"decision": "1", "ctx": str(max_context)}
        self.pid = 999999
        self.closed = False

    def close(self):
        self.closed = True

    def stderr_tail(self, limit=4000):
        return ""


class FakeHttpDriver:
    def __init__(self, url, model, timeout):
        self.url = url if url.rstrip("/").endswith("/v1/systemone") else (
            url.rstrip("/") + "/v1/systemone")
        self.models_probe = {"data": []}
        self.max_context = 128
        self.closed = False

    def close(self):
        self.closed = True


def _invoke_bench_matrix_main(base: Path, extra_args: list[str], *,
                              existing_doc: dict | None = None,
                              find_engine_pid: int = 999999):
    """Run bench_matrix.main() with synthetic assets and mocked hardware/engine."""
    base = Path(base)
    model_dir = base / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "tokenizer.json").write_text("{}")
    model_path = base / "model.gguf"
    if not model_path.exists():
        model_path.write_bytes(b"synthetic-gguf")
    engine_path = base / "engine.bin"
    if not engine_path.exists():
        engine_path.write_bytes(b"synthetic-engine")
        engine_path.chmod(0o755)
    out_path = base / "out.json"
    if existing_doc is not None:
        out_path.write_text(json.dumps(existing_doc))
    check_calls: list[list[int]] = []

    def check_exclusive(allowed):
        allowed = sorted(int(x) for x in allowed)
        check_calls.append(allowed)
        return {
            "checked_at": "fake",
            "rocm_smi_pids": allowed,
            "kfd_pids": allowed,
            "allowed_pids": allowed,
            "foreign_pids": [],
            "rocm_smi_definitive": True,
            "kfd_definitive": True,
            "notes": [],
        }

    baseline = {
        "method": "fake",
        "hwmon": None,
        "power_cap_w": None,
        "seconds": 0.01,
        "chunks": 1,
        "chunk_seconds": 0.01,
        "min_seconds": 0.01,
        "max_seconds": 0.01,
        "tolerance_w": 0.5,
        "relative_tolerance": 0.1,
        "stable": True,
        "power_w": {"card": 0.0},
        "stable_power_w": {"card": 0.0},
        "low_mode_median_w": {"card": 0.0},
        "min_w": {"card": 0.0},
        "max_w": {"card": 0.0},
        "sample_power_w": {"card": [0.0]},
    }
    argv = [
        "bench_matrix.py", "--profile", "hip", "--device", "card0",
        "--model", "decider-2b", "--model-dir", str(model_dir),
        "--model-path", str(model_path), "--engine", str(engine_path),
        "--out", str(out_path), "--contexts", "64", "--questions", "1",
        "--repeats", "1", "--warmup", "0", "--idle-min-seconds", "0.01",
        "--idle-max-seconds", "0.01", "--idle-chunk-seconds", "0.01",
        *extra_args,
    ]
    with contextlib.ExitStack() as stack:
        stack.enter_context(mock.patch.object(sys, "argv", argv))
        stack.enter_context(mock.patch.object(B, "enforce_profile_safety", lambda *a, **k: None))
        stack.enter_context(mock.patch.object(B, "enforce_engine_device_visibility",
                                              lambda *a, **k: None))
        stack.enter_context(mock.patch.object(
            B, "git_info", lambda: {"commit": "synthetic", "branch": "test", "dirty": False}))
        stack.enter_context(mock.patch.object(B.DeviceContext, "detect",
                                              return_value=FakeCtx()))
        stack.enter_context(mock.patch.object(B, "resolve_compute_pci",
                                              lambda ctx, req: "0000:03:00.0"))
        meter = FakePowerMeter()
        stack.enter_context(mock.patch.object(B, "make_energy_meter", lambda *a, **k: meter))
        stack.enter_context(mock.patch.object(B, "measure_stable_idle_baseline",
                                              lambda *a, **k: dict(baseline)))
        stack.enter_context(mock.patch.object(B, "DeciderAdapter", lambda model_dir: object()))
        stack.enter_context(mock.patch.object(B, "D1Adapter", lambda model_dir: object()))
        stack.enter_context(mock.patch.object(B, "build_cells", lambda *a, **k: []))
        stack.enter_context(mock.patch.object(B, "StdioDriver", FakeStdioDriver))
        stack.enter_context(mock.patch.object(B, "HttpDriver", FakeHttpDriver))
        stack.enter_context(mock.patch.object(B, "_find_engine_pid",
                                              lambda *a, **k: find_engine_pid))
        stack.enter_context(mock.patch.object(B, "check_exclusive_device", check_exclusive))
        stack.enter_context(mock.patch.object(B, "_rocm_smi_selected", lambda ctx: None))
        stack.enter_context(mock.patch.object(B, "sample_intel_gpu_top", lambda: None))
        stack.enter_context(mock.patch.object(
            B, "_memory_snapshot",
            lambda *a, **k: {"sysfs": {}, "fdinfo": {}, "process": {}}))
        rc = B.main()
    return rc, out_path, check_calls


class HarnessHelpersTest(unittest.TestCase):
    def test_public_engine_env_whitelist(self):
        env = {
            "PATH": "/usr/bin",
            "HF_TOKEN": "secret",
            "TINTERO_RANDOM_UNKNOWN": "x",
            "TINTERO_SCORE_NO_SNAPSHOT": "0",
            "TINTERO_QWEN4_MTP": "0",
            "TINTERO_LFM3_MEMORY_REPORT": "1",
            "ROCR_VISIBLE_DEVICES": "1",
            "ONEAPI_DEVICE_SELECTOR": "level_zero:gpu",
        }
        out = B.public_engine_env(env)
        self.assertNotIn("HF_TOKEN", out)
        self.assertNotIn("PATH", out)
        self.assertNotIn("TINTERO_RANDOM_UNKNOWN", out)
        self.assertEqual(out["TINTERO_SCORE_NO_SNAPSHOT"], "0")
        self.assertEqual(out["TINTERO_QWEN4_MTP"], "0")
        self.assertEqual(out["TINTERO_LFM3_MEMORY_REPORT"], "1")
        self.assertEqual(out["ROCR_VISIBLE_DEVICES"], "1")
        self.assertEqual(out["ONEAPI_DEVICE_SELECTOR"], "level_zero:gpu")

    def test_fdinfo_and_memory_roles(self):
        self.assertEqual(B._fdinfo_device_total({"drm-total-vram0": 100, "drm-total-gtt": 20}), 120)
        self.assertEqual(B._fdinfo_device_total({"drm-total-vram": 90, "drm-total-gtt": 30}), 120)
        self.assertIsNone(B._fdinfo_device_total({"drm-total-cpu": 10}))
        self.assertEqual(B._card_wide_sysfs_bytes(
            {"mem_info_vram_used": 30, "mem_info_gtt_used": 50}), 80)
        snap = {"fdinfo": {"1": {"drm-total-vram": 10, "drm-total-gtt": 20},
                           "2": {"drm-total-vram": 5, "drm-total-gtt": 5}}}
        self.assertEqual(B._snapshot_process_device_bytes(snap), 40)

    def test_primary_engine_memory_uses_fdinfo_or_lfm3_only(self):
        val, src = B._primary_engine_memory(1000, None)
        self.assertEqual(val, 1000)
        self.assertIn("fdinfo", src)
        val, src = B._primary_engine_memory(1000, 1500)
        self.assertEqual(val, 1500)
        self.assertIn("LFM3", src)
        self.assertIn("fdinfo", src)
        self.assertEqual(B._primary_engine_memory(None, None), (None, "unavailable"))

    def test_stable_idle_baseline(self):
        meter = FakeMeter([10.0])
        baseline = B.measure_stable_idle_baseline(
            meter, min_seconds=0.03, max_seconds=0.10, chunk_seconds=0.01,
            tolerance_w=0.5, rel_tolerance=0.10)
        self.assertTrue(baseline["stable"])
        self.assertEqual(baseline["power_w"]["card"], 10.0)
        self.assertGreaterEqual(baseline["chunks"], 3)

    def test_stable_idle_baseline_low_mode_fallback(self):
        meter = FakeMeter([5.0, 20.0, 5.0, 20.0, 5.0, 20.0, 5.0, 20.0])
        baseline = B.measure_stable_idle_baseline(
            meter, min_seconds=0.03, max_seconds=0.045, chunk_seconds=0.01,
            tolerance_w=0.5, rel_tolerance=0.10)
        self.assertFalse(baseline["stable"])
        self.assertEqual(baseline["power_w"]["card"], 5.0)
        self.assertEqual(baseline["low_mode_median_w"]["card"], 5.0)

    def test_flock_ancestor_check(self):
        with tempfile.TemporaryDirectory(prefix="lock-test-") as td:
            lock = Path(td) / "test.lock"
            lock.touch()
            code = (
                "import sys; sys.path.insert(0, r'%s'); import bench_matrix as B; "
                "from pathlib import Path; print(B._flock_held(Path(r'%s')))"
            ) % (TOOLS, lock)
            cmd = ["flock", str(lock), sys.executable, "-c", code]
            out = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
            self.assertEqual(out.returncode, 0, out.stderr)
            self.assertIn("True", out.stdout)
            self.assertFalse(B._flock_held(lock))

    def test_flock_fails_when_same_inode_held_by_unrelated_process(self):
        with tempfile.TemporaryDirectory(prefix="lock-unrelated-") as td:
            lock = Path(td) / "test.lock"
            lock.touch()
            code = (
                "import fcntl, time\n"
                "f = open(r'%s', 'a+')\n"
                "fcntl.flock(f, fcntl.LOCK_EX)\n"
                "print('LOCKED', flush=True)\n"
                "time.sleep(30)\n"
            ) % lock
            proc = subprocess.Popen([sys.executable, "-c", code],
                                    stdout=subprocess.PIPE, text=True)
            try:
                line = proc.stdout.readline().strip()
                self.assertEqual(line, "LOCKED")
                self.assertFalse(B._flock_held(lock))
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
                if proc.stdout is not None:
                    proc.stdout.close()

    def test_shared_device_flag_ignores_fixed_overhead(self):
        # Synthetic fixed overheads: zero change vs baseline does not flag.
        threshold = 64 * 1024 * 1024
        for delta in (100_000_000, 200_000_000):
            flag = B.compute_shared_device_flag(2_000_000_000 + delta, 2_000_000_000,
                                                delta, threshold)
            self.assertEqual(flag["card_wide_minus_process_bytes"], delta)
            self.assertEqual(flag["delta_change_bytes"], 0)
            self.assertFalse(flag["suspected"])
            self.assertFalse(flag["baseline_suspect"])
            self.assertTrue(flag["suspected_absolute_delta"])
        # Synthetic baseline above the sanity ceiling flags baseline_suspect
        # even when the delta change itself is below the threshold.
        baseline = 600 * 1024 * 1024
        proc = 2_000_000_000
        peak = proc + baseline + 10_000_000
        flag = B.compute_shared_device_flag(peak, proc, baseline, threshold)
        self.assertTrue(flag["suspected"])
        self.assertTrue(flag["baseline_suspect"])
        self.assertEqual(flag["delta_change_bytes"], 10_000_000)
        self.assertFalse(flag["suspected_delta_rule"])

    def test_rederive_shared_device_fix(self):
        base_mem = {
            "card_wide_sysfs_max_sampled_bytes": 2_000_000_000 + 100_000_000,
            "max_sampled_between_requests_fdinfo_bytes": 2_000_000_000,
            "shared_device_suspected": True,
            "shared_device_threshold_bytes": 64 * 1024 * 1024,
            "card_wide_sysfs_raw_start": {"mem_info_vram_used": 1_000_000_000,
                                          "mem_info_gtt_used": 100_000_000},
            "fdinfo_start": {"1": {"drm-total-vram": 1_000_000_000, "drm-total-gtt": 0}},
        }
        doc = {
            "cells": {
                "cell-fixed": {"cell_id": "cell-fixed", "memory": dict(base_mem)},
                "cell-contended": {
                    "cell_id": "cell-contended",
                    "memory": {
                        **base_mem,
                        "card_wide_sysfs_max_sampled_bytes": 2_000_000_000 + 100_000_000 + 3_000_000_000,
                    },
                },
            }
        }
        out = RD.rederive_result(doc, Path("/tmp/x.json"), "sha", None, None)
        self.assertFalse(out["cells"]["cell-fixed"]["memory"]["shared_device_suspected"])
        self.assertTrue(out["cells"]["cell-fixed"]["memory"]["shared_device_suspected_absolute_delta"])
        self.assertTrue(out["cells"]["cell-contended"]["memory"]["shared_device_suspected"])
        self.assertEqual(out["postprocessing"][0]["cells_flagged_before"], 2)
        self.assertEqual(out["postprocessing"][0]["cells_flagged_after"], 1)
        self.assertFalse(out["postprocessing"][0]["baseline_suspect"])
        with self.assertRaises(SystemExit):
            RD.rederive_result(out, Path("/tmp/x.json"), "sha", None, None)

    @staticmethod
    def _contended_cells():
        # Synthetic contended-device cells without any baseline supplied.
        mib = 1024 * 1024
        baseline_gtt = 600 * mib  # above the 512 MiB baseline sanity ceiling
        start_vram = 8_000_000
        proc_peak = 500_000_000
        cells = {}
        for name, delta in (
            ("cell-a", 10_000_000),
            ("cell-b", 300_000_000),
            ("cell-c", 50_000_000),
        ):
            cells[name] = {
                "cell_id": name,
                "memory": {
                    "card_wide_sysfs_max_sampled_bytes": proc_peak + baseline_gtt + delta,
                    "max_sampled_between_requests_fdinfo_bytes": proc_peak,
                    "card_wide_sysfs_raw_start": {
                        "mem_info_vram_used": start_vram,
                        "mem_info_gtt_used": baseline_gtt,
                    },
                    "fdinfo_start": {
                        "1": {"drm-total-vram": start_vram, "drm-total-gtt": 0},
                    },
                    "shared_device_suspected": True,
                    "shared_device_threshold_bytes": 64 * mib,
                },
            }
        return cells

    def test_rederive_contended_derives_baseline_and_flags_baseline_suspect(self):
        doc = {"cells": self._contended_cells()}
        out = RD.rederive_result(doc, Path("/tmp/contended.json"), "sha", None, None)
        rec = out["postprocessing"][0]
        self.assertEqual(rec["baseline_fixed_overhead_bytes"], 600 * 1024 * 1024)
        self.assertTrue(rec["baseline_suspect"])
        self.assertEqual(rec["cells_flagged_before"], 3)
        self.assertEqual(rec["cells_flagged_after"], 3)
        self.assertEqual(rec["cells_unknown"], 0)
        self.assertEqual(rec["delta_change_bytes_min"], 10_000_000)
        self.assertEqual(rec["delta_change_bytes_max"], 300_000_000)
        for cell in out["cells"].values():
            mem = cell["memory"]
            self.assertTrue(mem["shared_device_baseline_suspect"])
            self.assertTrue(mem["shared_device_suspected"])
            self.assertIn("baseline_overhead_ceiling", mem["shared_device_suspect_reason"])

    def test_rederive_static_contender_flags_via_baseline_suspect_only(self):
        cells = self._contended_cells()
        # Static contender: card-wide-minus-process stays at the derived
        # baseline delta in every cell, so delta_change is 0 and only
        # baseline_suspect can flag it.
        baseline = 600 * 1024 * 1024
        for cell in cells.values():
            mem = cell["memory"]
            mem["card_wide_sysfs_max_sampled_bytes"] = (
                mem["max_sampled_between_requests_fdinfo_bytes"] + baseline)
        doc = {"cells": cells}
        out = RD.rederive_result(doc, Path("/tmp/static.json"), "sha", None, None)
        rec = out["postprocessing"][0]
        self.assertEqual(rec["baseline_fixed_overhead_bytes"], baseline)
        self.assertTrue(rec["baseline_suspect"])
        self.assertEqual(rec["delta_change_bytes_min"], 0)
        self.assertEqual(rec["delta_change_bytes_max"], 0)
        self.assertEqual(rec["cells_flagged_after"], 3)
        for cell in out["cells"].values():
            mem = cell["memory"]
            self.assertFalse(mem["shared_device_suspected_delta_rule"])
            self.assertTrue(mem["shared_device_suspected"])

    def test_rederive_peak_fallback_sums_vram_and_gtt_and_marks_unknown(self):
        base_start = {
            "card_wide_sysfs_raw_start": {
                "mem_info_vram_used": 100,
                "mem_info_gtt_used": 10,
            },
            "fdinfo_start": {"1": {"drm-total-vram": 100, "drm-total-gtt": 0}},
            "shared_device_threshold_bytes": 64 * 1024 * 1024,
        }
        doc = {
            "cells": {
                "sum-fallback": {
                    "cell_id": "sum-fallback",
                    "memory": {
                        **base_start,
                        # No explicit card_wide_sysfs_max_sampled_bytes: fall back
                        # to raw max sampled, summing VRAM + GTT (3 GB, not 2 GB).
                        "card_wide_sysfs_raw_max_sampled": {
                            "mem_info_vram_used": 1_000_000_000,
                            "mem_info_gtt_used": 2_000_000_000,
                        },
                        "max_sampled_between_requests_fdinfo_bytes": 2_000_000_000,
                        "shared_device_suspected": False,
                    },
                },
                "old-schema": {
                    "cell_id": "old-schema",
                    "memory": {
                        **base_start,
                        "sysfs_peak": 9_000_000_000,
                        "fdinfo_peak": {
                            "1": {"drm-total-vram": 2_000_000_000, "drm-total-gtt": 0},
                        },
                        "shared_device_suspected": False,
                    },
                },
            }
        }
        out = RD.rederive_result(doc, Path("/tmp/old.json"), "sha", None, None)
        sum_mem = out["cells"]["sum-fallback"]["memory"]
        self.assertTrue(sum_mem["shared_device_suspected"])
        self.assertEqual(sum_mem["shared_device_delta_change_bytes"], 999_999_990)
        old_mem = out["cells"]["old-schema"]["memory"]
        self.assertIsNone(old_mem["shared_device_suspected"])
        self.assertIn("card_wide_peak", old_mem["shared_device_suspect_reason"])
        self.assertEqual(out["postprocessing"][0]["cells_unknown"], 1)

    def test_rederive_unknown_peak_with_suspect_baseline_still_flags(self):
        # Baseline (card-wide minus process at start) is 1 GiB > 512 MiB ceiling;
        # the peak cannot be derived, so the delta rule is unknown, but the
        # baseline guard alone must flag the cell.
        doc = {
            "cells": {
                "old-schema": {
                    "cell_id": "old-schema",
                    "memory": {
                        "card_wide_sysfs_raw_start": {
                            "mem_info_vram_used": 100 + (1 << 30),
                            "mem_info_gtt_used": 0,
                        },
                        "fdinfo_start": {"1": {"drm-total-vram": 100, "drm-total-gtt": 0}},
                        "shared_device_threshold_bytes": 64 * 1024 * 1024,
                        "sysfs_peak": 9_000_000_000,
                        "shared_device_suspected": False,
                    },
                },
            }
        }
        out = RD.rederive_result(doc, Path("/tmp/old.json"), "sha", None, None)
        mem = out["cells"]["old-schema"]["memory"]
        self.assertTrue(mem["shared_device_baseline_suspect"])
        self.assertIs(mem["shared_device_suspected"], True)
        self.assertIsNone(mem["shared_device_suspected_delta_rule"])
        self.assertIn("baseline_suspect", mem["shared_device_suspect_reason"])
        rec = out["postprocessing"][0]
        self.assertEqual(rec["cells_unknown"], 1)
        self.assertEqual(rec["cells_flagged_after"], 1)

    def test_check_exclusive_device_aborts_on_foreign_pid(self):
        with mock.patch.object(B, "_rocm_smi_pids",
                               return_value=({100, 200}, True, [])), \
             mock.patch.object(B, "_kfd_pids", return_value=({100, 200}, True)):
            with self.assertRaises(RuntimeError):
                B.check_exclusive_device([100])
        with mock.patch.object(B, "_rocm_smi_pids",
                               return_value=({100}, True, [])), \
             mock.patch.object(B, "_kfd_pids", return_value=({100}, True)):
            rec = B.check_exclusive_device([100])
            self.assertEqual(rec["foreign_pids"], [])

    def test_check_exclusive_device_requires_definitive_source(self):
        with mock.patch.object(B, "_rocm_smi_pids",
                               return_value=(set(), False, ["no-system"])), \
             mock.patch.object(B, "_kfd_pids", return_value=(set(), False)):
            with self.assertRaises(RuntimeError):
                B.check_exclusive_device([])

    def test_exclusive_profile_requires_opt_in_env(self):
        with mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit):
                B.enforce_profile_safety("hip-exclusive")
        with mock.patch.dict(os.environ, {B.EXCLUSIVE_DEVICE_AUTH_ENV: "1"}, clear=True):
            B.enforce_profile_safety("hip-exclusive")

    def test_hip_visibility_refuses_multiple_cards_without_rocr(self):
        cards = [
            {"name": "card0", "dev_real": "/sys/devices/pci0000:00/0000:03:00.0",
             "hwmons": [("hwmon0", "amdgpu", Path("/sys/class/hwmon/hwmon0"))]},
            {"name": "card1", "dev_real": "/sys/devices/pci0000:00/0000:04:00.0",
             "hwmons": [("hwmon1", "amdgpu", Path("/sys/class/hwmon/hwmon1"))]},
        ]
        with mock.patch.object(B, "_drm_cards", return_value=cards), \
             mock.patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as cm:
                B.enforce_engine_device_visibility("hip", {})
            self.assertIn("ROCR_VISIBLE_DEVICES", str(cm.exception))
            B.enforce_engine_device_visibility("hip", {"ROCR_VISIBLE_DEVICES": "0"})
        with mock.patch.object(B, "_drm_cards", return_value=cards), \
             mock.patch.dict(os.environ, {"ROCR_VISIBLE_DEVICES": "1"}, clear=True):
            B.enforce_engine_device_visibility("hip", {})
        with mock.patch.object(B, "_drm_cards", return_value=cards[:1]), \
             mock.patch.dict(os.environ, {}, clear=True):
            B.enforce_engine_device_visibility("hip", {})

    def test_post_launch_meter_failure_closes_driver(self):
        class FakeDriver:
            def __init__(self):
                self.closed = False

            def close(self):
                self.closed = True

        class DeadMeter:
            def has_counter(self):
                return False

            def has_power(self):
                return False

        driver = FakeDriver()
        with self.assertRaises(RuntimeError):
            B.build_live_meter_or_close(driver, lambda: DeadMeter())
        self.assertTrue(driver.closed)

        driver = FakeDriver()
        def failing_builder():
            raise RuntimeError("sensor selection failed")
        with self.assertRaises(RuntimeError):
            B.build_live_meter_or_close(driver, failing_builder)
        self.assertTrue(driver.closed)

    def test_compute_pci_must_match_device(self):
        ctx = B.DeviceContext(profile="hip", backend="hip", label="device",
                              pci_address="0000:03:00.0")
        self.assertEqual(B.resolve_compute_pci(ctx, None), "0000:03:00.0")
        self.assertEqual(B.resolve_compute_pci(ctx, "0000:03:00.0"), "0000:03:00.0")
        with self.assertRaises(SystemExit) as cm:
            B.resolve_compute_pci(ctx, "0000:04:00.0")
        self.assertIn("--compute-pci", str(cm.exception))

    def test_energy_hwmon_must_match_device(self):
        with mock.patch.object(B, "_hwmon_pci", return_value="0000:04:00.0"):
            with self.assertRaises(SystemExit) as cm:
                B.enforce_energy_hwmon_device("/sys/class/hwmon/hwmon0", "0000:03:00.0")
            self.assertIn("--energy-hwmon", str(cm.exception))
        with mock.patch.object(B, "_hwmon_pci", return_value="0000:03:00.0"):
            B.enforce_energy_hwmon_device("/sys/class/hwmon/hwmon0", "0000:03:00.0")
        with mock.patch.object(B, "_hwmon_pci", return_value=None):
            with self.assertRaises(SystemExit):
                B.enforce_energy_hwmon_device("/sys/class/hwmon/hwmon0", "0000:03:00.0")
        B.enforce_energy_hwmon_device(None, "0000:03:00.0")

    def test_sycl_decider_default_engine_args(self):
        self.assertEqual(B.default_engine_args("sycl", "decider-2b", []),
                         ["--cache-mib", "4096", "--preload-projections"])
        self.assertEqual(B.default_engine_args("sycl", "decider-2b", ["--custom"]),
                         ["--custom"])
        self.assertEqual(B.default_engine_args("hip", "decider-2b", []), [])
        self.assertEqual(B.default_engine_args("sycl", "d1-2b", []), [])

    def test_state_prefix_tokens_uses_public_plan(self):
        class FakeAdapter:
            def __init__(self):
                self.requests = []

            def plan(self, request):
                self.requests.append(request)
                planned = type("Planned", (), {"prefix_ids": list(range(len(request.state) + 1))})
                return planned(), None

        adapter = FakeAdapter()
        self.assertEqual(B.state_prefix_tokens(adapter, "d1-2b", "abc"), 4)
        self.assertEqual(adapter.requests[0].model, "d1-2b")
        self.assertEqual(adapter.requests[0].questions[0].id, "state-probe")

    def test_stdio_driver_passes_only_sanitized_complete_env(self):
        with tempfile.TemporaryDirectory(prefix="bench-env-") as td:
            base = Path(td)
            env_out = base / "child-env.json"
            engine = base / "fake_engine.py"
            engine.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "from pathlib import Path\n"
                f"Path({str(env_out)!r}).write_text(json.dumps(dict(os.environ)))\n"
                "print('INFO decision=1 ctx=128', flush=True)\n"
                "print('READY', flush=True)\n"
                "for _ in sys.stdin:\n"
                "    pass\n"
            )
            engine.chmod(0o755)
            model = base / "model.gguf"
            model.write_bytes(b"synthetic")
            inherited = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "TINTERO_QWEN4_FP32": "1",
                "TINTERO_RANDOM_UNKNOWN": "x",
                "TINTERO_SCORE_NO_SNAPSHOT": "0",
                "HIP_VISIBLE_DEVICES": "99",
            }
            with mock.patch.dict(os.environ, inherited, clear=True):
                driver = B.StdioDriver("hip", "d1-2b", engine, model, 128, [],
                                       {}, 10.0, device_label="fake")
                try:
                    child = json.loads(env_out.read_text())
                finally:
                    driver.close()
            self.assertNotIn("TINTERO_QWEN4_FP32", child)
            self.assertNotIn("TINTERO_RANDOM_UNKNOWN", child)
            self.assertNotIn("TINTERO_SCORE_NO_SNAPSHOT", child)
            self.assertNotIn("HIP_VISIBLE_DEVICES", child)
            self.assertEqual(child.get("TINTERO_LFM3_MEMORY_REPORT"), "1")
            self.assertEqual(B.public_engine_env(driver.env)["TINTERO_LFM3_MEMORY_REPORT"], "1")
            self.assertNotIn("HIP_VISIBLE_DEVICES", B.public_engine_env(driver.env))

            with mock.patch.dict(os.environ, inherited, clear=True):
                driver2 = B.StdioDriver(
                    "hip", "d1-2b", engine, model, 128, [],
                    {"TINTERO_QWEN4_FP32": "0", "HIP_VISIBLE_DEVICES": "3"},
                    10.0, device_label="fake")
                try:
                    child2 = json.loads(env_out.read_text())
                finally:
                    driver2.close()
            self.assertEqual(child2.get("TINTERO_QWEN4_FP32"), "0")
            self.assertEqual(child2.get("HIP_VISIBLE_DEVICES"), "3")

    def _first_run_doc(self, base: Path, extra_args: list[str] | None = None) -> Path:
        rc, out_path, _ = _invoke_bench_matrix_main(base, list(extra_args or []))
        self.assertEqual(rc, 0)
        doc = json.loads(out_path.read_text())
        doc["cells"]["cell-a"] = {"cell_id": "cell-a", "synthetic": True}
        out_path.write_text(json.dumps(doc))
        return out_path

    def test_resume_rejects_engine_env_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="bench-resume-env-") as td:
            base = Path(td)
            out_path = self._first_run_doc(base)
            old_doc = json.loads(out_path.read_text())
            self.assertEqual(old_doc["engine_env"].get("TINTERO_SCORE_NO_SNAPSHOT"), "1")
            with self.assertRaises(SystemExit) as cm:
                _invoke_bench_matrix_main(
                    base, ["--resume", "--env", "TINTERO_SCORE_NO_SNAPSHOT=0"])
            self.assertIn("engine_env", str(cm.exception))
            self.assertEqual(json.loads(out_path.read_text()), old_doc)

    def test_resume_rejects_engine_args_mismatch(self):
        with tempfile.TemporaryDirectory(prefix="bench-resume-args-") as td:
            base = Path(td)
            out_path = self._first_run_doc(base)
            old_doc = json.loads(out_path.read_text())
            with self.assertRaises(SystemExit) as cm:
                _invoke_bench_matrix_main(
                    base, ["--resume", "--engine-arg=--synthetic-flag"])
            self.assertIn("engine_args", str(cm.exception))
            self.assertEqual(json.loads(out_path.read_text()), old_doc)

    def test_wall_and_energy_start_at_same_boundary(self):
        class ConstantPowerCounterMeter:
            method = "fake-counter"
            hwmon_dir = None
            power_cap_w = None
            energy_sources = {}
            power_sensors = {}

            def __init__(self, watts):
                self.watts = watts
                self.t0 = time.perf_counter()

            def has_counter(self):
                return True

            def has_power(self):
                return False

            def counter_snapshot(self):
                return {"card": int((time.perf_counter() - self.t0) * self.watts * 1e6)}

        class SlowSnapCtx:
            card_name = "card0"
            profile = "hip"
            backend = "hip"
            label = "fake"

            def read_clocks(self):
                return {}

            def read_sysfs_mem(self):
                time.sleep(0.1)
                return {}

        class FastDriver:
            def run(self, cell):
                time.sleep(0.05)
                return 0.05, {}, None

            def stderr_tail(self, limit=4000):
                return ""

        cell = type("Cell", (), {"cell_id": "cell-a", "nq": 1, "meta": {}, "request": None})()
        args = type("Args", (), {"warmup": 0, "repeats": 1,
                                 "shared_device_threshold_bytes": 64 * 1024 * 1024})()
        meter = ConstantPowerCounterMeter(100.0)
        entry = B.run_cell(cell, FastDriver(), meter, SlowSnapCtx(), [], "hip", args,
                           "fake", {"power_w": {"card": 100.0}}, 0)
        net = entry["energy"]["net_joules"]["card"]
        self.assertAlmostEqual(net, 0.0, delta=0.5)

    def test_exclusive_http_allows_server_engine_pid_before_occupancy_check(self):
        with tempfile.TemporaryDirectory(prefix="bench-http-excl-") as td:
            rc, _out, calls = _invoke_bench_matrix_main(
                Path(td),
                ["--profile", "hip-exclusive", "--http", "http://127.0.0.1:1",
                 "--server-pid", "1234"],
                find_engine_pid=4321,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(calls)
            self.assertIn(4321, calls[0])
            self.assertNotIn([], calls)


def _cell(energy_label="card", gross=1.0, net=0.5, idle=0.01):
    return {
        "question_count": 1,
        "question_mix": "choice",
        "state_tokens_used": 10,
        "latency_ms": {"median": 1.0, "p95": 1.0, "mean": 1.0, "stdev": 0.0},
        "requests_per_s": 1.0,
        "decisions_per_s": 1.0,
        "engine_timings_ms": {
            "prefill_ms": {"median": 0.0},
            "set_or_rows_ms": {"median": 1.0},
        },
        "memory": {
            "engine_attributable_memory_bytes": 1024 ** 3,
            "process_lifetime_hwm_bytes": 1024 ** 2,
            "shared_device_suspected": False,
        },
        "energy": {
            "primary_gross_joules_per_decision": gross,
            "primary_net_joules_per_decision": net,
            "primary_gross_joules_per_request": gross,
            "primary_net_joules_per_request": net,
            "primary_idle_power_w": idle,
            "primary_power_cap_fraction": 0.5,
            "primary_label": energy_label,
        },
    }


def _result(model, backend, profile, snapshot=None, energy_label="card", device=None):
    env = {}
    if snapshot is not None:
        env["TINTERO_SCORE_NO_SNAPSHOT"] = snapshot
    result = {
        "model": model,
        "backend": backend,
        "profile": profile,
        "device_label": f"device-{profile}",
        "engine_env": env,
        "cells": {"cell-a": _cell(energy_label)},
    }
    if device is not None:
        result["device"] = device
    return result


class ComparisonToolTest(unittest.TestCase):
    def test_decider_vs_d1_heading_has_both_models(self):
        lines = C.pair_tables(_result("decider-2b", "hip", "sycl"),
                              _result("d1-2b", "hip", "sycl"), "Decider", "d1")
        heading = lines[0]
        self.assertIn("Decider 2B vs d1-2B", heading)
        self.assertNotIn("decider-2b — Decider vs d1", heading)

    def test_different_hardware_warning(self):
        lines = C.pair_tables(_result("decider-2b", "hip", "hip"),
                              _result("decider-2b", "sycl", "sycl"), "HIP", "SYCL")
        text = "\n".join(lines)
        self.assertIn("DIFFERENT HARDWARE — NOT A BACKEND COMPARISON", text)
        self.assertIn("NOT a backend comparison", text)
        self.assertIn("`hip` vs `sycl`", text)

    def test_snapshot_labels(self):
        self.assertEqual(C.side_label(_result("decider-2b", "hip", "hip-exclusive", "0"), "HIP"),
                         "HIP snapshot-on (production)")
        self.assertEqual(C.side_label(_result("decider-2b", "hip", "hip-exclusive", "1"), "HIP"),
                         "HIP snapshot-off/recompute")

    def test_cross_profile_pair_warns_different_hardware(self):
        lines = C.pair_tables(_result("decider-2b", "hip", "hip-exclusive", "1"),
                              _result("decider-2b", "sycl", "sycl"), "HIP", "SYCL")
        text = "\n".join(lines)
        self.assertIn("DIFFERENT HARDWARE — NOT A BACKEND COMPARISON", text)
        self.assertNotIn("target-hardware", text)

    def test_same_profile_different_pci_is_flagged_different_hardware(self):
        left = _result("decider-2b", "hip", "hip",
                       device={"pci_address": "0000:03:00.0", "device_id": "0x1111"})
        right = _result("decider-2b", "hip", "hip",
                        device={"pci_address": "0000:04:00.0", "device_id": "0x1111"})
        text = "\n".join(C.pair_tables(left, right, "A", "B"))
        self.assertIn("DIFFERENT HARDWARE — NOT A BACKEND COMPARISON", text)
        self.assertIn("0000:03:00.0", text)
        self.assertIn("0000:04:00.0", text)

    def test_different_profiles_same_card_are_not_flagged_different_hardware(self):
        left = _result("decider-2b", "hip", "hip",
                       device={"pci_address": "0000:03:00.0"})
        right = _result("decider-2b", "hip", "hip-exclusive",
                        device={"pci_address": "0000:03:00.0"})
        text = "\n".join(C.pair_tables(left, right, "HIP", "HIP-exclusive"))
        self.assertNotIn("DIFFERENT HARDWARE", text)
        self.assertNotIn("NOT A BACKEND COMPARISON", text)

    def test_device_id_fallback_and_profile_fallback(self):
        a = _result("decider-2b", "hip", "hip",
                    device={"vendor": "0x1002", "device_id": "0x1111"})
        b = _result("decider-2b", "hip", "hip",
                    device={"vendor": "0x1002", "device_id": "0x2222"})
        self.assertTrue(C.different_hardware(a, b))
        self.assertFalse(C.different_hardware(a, a))
        c = _result("decider-2b", "hip", "hip")
        d = _result("decider-2b", "hip", "hip-exclusive")
        self.assertTrue(C.different_hardware(c, d))
        self.assertFalse(C.different_hardware(c, _result("decider-2b", "hip", "hip")))

    def test_pci_identity_includes_host_and_vendor_device(self):
        left = _result(
            "decider-2b", "hip", "hip",
            device={"pci_address": "0000:03:00.0", "vendor": "0x1002",
                    "device_id": "0x1111"})
        right = _result(
            "decider-2b", "hip", "hip",
            device={"pci_address": "0000:03:00.0", "vendor": "0x1002",
                    "device_id": "0x1111"})
        left["host"] = "host-a"
        right["host"] = "host-b"
        self.assertTrue(C.different_hardware(left, right))
        right["host"] = "host-a"
        self.assertFalse(C.different_hardware(left, right))
        right["profile"] = "hip-exclusive"
        self.assertFalse(C.different_hardware(left, right))
        right["device"] = {"pci_address": "0000:03:00.0", "vendor": "0x8086",
                           "device_id": "0x1111"}
        self.assertTrue(C.different_hardware(left, right))
        right["device"] = {"pci_address": "0000:03:00.0", "vendor": "0x1002",
                           "device_id": "0x2222"}
        self.assertTrue(C.different_hardware(left, right))

    def test_decider_snapshot_mode_in_headings(self):
        hip_off = _result("decider-2b", "hip", "hip-exclusive", "1")
        hip_on = _result("decider-2b", "hip", "hip-exclusive", "0")
        d1 = _result("d1-2b", "hip", "hip-exclusive")
        self.assertEqual(C.side_label(hip_on, "Decider"), "Decider snapshot-on (production)")
        self.assertEqual(C.side_label(hip_off, "Decider"),
                         "Decider snapshot-off/recompute")
        out = C.compare_decider_vs_d1([hip_off, hip_on, d1])
        headings = [l for l in out if l.startswith("## Decider 2B vs d1-2B")
                    and ("snapshot-on" in l or "snapshot-off" in l)]
        self.assertEqual(len([h for h in headings if "snapshot-on" in h]), 1)
        self.assertEqual(len([h for h in headings if "snapshot-off" in h]), 1)
        self.assertEqual(len(set(headings)), 2)

    def test_old_cell_memory_falls_back_to_fdinfo_peak(self):
        cell = {
            "memory": {
                "peak_device_memory_bytes": 5 * 1024 ** 3,
                "fdinfo_peak": {
                    "123": {"drm-total-vram": 1000, "drm-total-gtt": 2000},
                },
            }
        }
        self.assertEqual(C.memory_engine_bytes(cell), 3000)
        explicit = {
            "memory": {
                "engine_attributable_memory_bytes": 5000,
                "peak_device_memory_bytes": 5 * 1024 ** 3,
                "fdinfo_peak": {
                    "123": {"drm-total-vram": 1000, "drm-total-gtt": 2000},
                },
            }
        }
        self.assertEqual(C.memory_engine_bytes(explicit), 5000)
        peak_only = {"memory": {"peak_device_memory_bytes": 5 * 1024 ** 3}}
        self.assertEqual(C.memory_engine_bytes(peak_only), 5 * 1024 ** 3)

    def test_mask_energy(self):
        lines = C.pair_tables(_result("decider-2b", "hip", "hip"),
                              _result("decider-2b", "sycl", "sycl"), "HIP", "SYCL",
                              {"hip"})
        text = "\n".join(lines)
        self.assertIn("n/a (sensor invalid)", text)


class RebaselineTest(unittest.TestCase):
    def test_recompute_net_energy(self):
        doc = {
            "energy": {"power_cap_w": 70.0},
            "cells": {
                "cell-a": {
                    "repeats": 2,
                    "decisions": 4,
                    "energy": {
                        "primary_label": "card",
                        "gross_joules": {"card": 100.0, "pkg": 50.0},
                        "timed_wall_s": 10.0,
                    },
                }
            },
        }
        out = R.recompute_result(doc, {"card": 5.0, "pkg": 1.0},
                                 {"method": "fake", "stable": True, "seconds": 120.0},
                                 Path("/tmp/baseline.json"), "abc", "test")
        e = out["cells"]["cell-a"]["energy"]
        self.assertEqual(e["gross_joules"]["card"], 100.0)
        self.assertEqual(e["net_joules"]["card"], 50.0)
        self.assertEqual(e["net_joules"]["pkg"], 40.0)
        self.assertEqual(e["net_joules_per_decision"]["card"], 12.5)
        self.assertEqual(e["net_joules_per_request"]["card"], 25.0)
        self.assertAlmostEqual(e["power_cap_fraction"], (100.0 / 10.0) / 70.0)
        self.assertEqual(out["postprocessing"][0]["cells_recomputed"], 1)

    def test_rebaseline_errors_on_missing_baseline_label(self):
        doc = {
            "energy": {"power_cap_w": 70.0},
            "cells": {
                "cell-a": {
                    "repeats": 1,
                    "decisions": 1,
                    "energy": {
                        "primary_label": "card",
                        "gross_joules": {"card": 100.0, "pkg": 50.0},
                        "timed_wall_s": 10.0,
                    },
                }
            },
        }
        with self.assertRaises(SystemExit):
            R.recompute_result(doc, {"card": 5.0},
                               {"method": "fake", "stable": True, "seconds": 120.0},
                               Path("/tmp/baseline.json"), "abc", "test")

    def test_rebaseline_refuses_second_run(self):
        doc = {
            "energy": {"power_cap_w": 70.0},
            "cells": {
                "cell-a": {
                    "repeats": 1,
                    "decisions": 1,
                    "energy": {
                        "primary_label": "card",
                        "gross_joules": {"card": 100.0},
                        "timed_wall_s": 10.0,
                    },
                }
            },
        }
        once = R.recompute_result(doc, {"card": 5.0},
                                  {"method": "fake", "stable": True, "seconds": 120.0},
                                  Path("/tmp/baseline.json"), "abc", "test")
        with self.assertRaises(SystemExit):
            R.recompute_result(once, {"card": 5.0},
                               {"method": "fake", "stable": True, "seconds": 120.0},
                               Path("/tmp/baseline.json"), "abc", "test")


if __name__ == "__main__":
    unittest.main()
