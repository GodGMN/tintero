"""Unit and simulated-engine integration tests for `serve/tune.py` (`tintero tune` / `tintero doctor --tune`)."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve import doctor as D  # noqa: E402
from serve import server as S  # noqa: E402
from serve import tune as TU  # noqa: E402
from serve.test_doctor import _AbsentNvmlReader, write_synthetic_qwen4_gguf  # noqa: E402


def _script_exe(script: Path, tmp_dir: Path) -> str:
    """Return a launcher path for a Python fake-engine script on POSIX and Windows."""
    if os.name != "nt":
        script.chmod(0o755)
        return str(script)
    bat = tmp_dir / (script.stem + ".bat")
    bat.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
    return str(bat)


def _fake_hardware(
    *,
    vendor: str = "nvidia",
    gpu_name: str = "NVIDIA GeForce RTX 4070",
    arch: str = "8.9",
    vram_total_mib: float = 12282.0,
    nvidia_driver: str | None = "576.28",
    cuda_driver: str | None = "12.8",
    amd_driver: str | None = None,
    cpu_name: str = "AMD Ryzen 9 5900X",
) -> dict:
    return {
        "cpu": {"name": cpu_name, "physical_cores": 12, "logical_threads": 24},
        "memory": {
            "ram_total_gib": 64.0,
            "ram_used_gib": 16.0,
            "ram_available_gib": 48.0,
            "pagefile_or_swap_total_gib": 16.0,
            "pagefile_or_swap_used_gib": 0.0,
            "psutil_available": True,
        },
        "drivers": {
            "nvidia_driver_version": nvidia_driver,
            "cuda_driver_version": cuda_driver,
            "amdgpu_driver_version": amd_driver,
            "probe_source": "nvml" if vendor == "nvidia" else "amd_sysfs",
            "nvml_skipped_calls": [],
        },
        "gpus": [
            {
                "index": 0,
                "name": gpu_name,
                "vendor": vendor,
                "arch": arch,
                "vram_total_mib": vram_total_mib,
                "vram_used_mib": 800.0,
                "vram_free_mib": vram_total_mib - 800.0,
                "util_pct": 1.0,
                "temp_c": 38.0,
                "power_w": 15.0,
                "power_limit_w": 200.0,
                "pcie_gen_current": 4,
                "pcie_gen_max": 4,
                "pcie_own_gen": None,
                "pcie_width_current": 16,
                "pcie_width_max": 16,
                "pcie_path": None,
                "pcie_rx_mb_s": 0.0,
                "pcie_tx_mb_s": 0.0,
            }
        ],
        "gpu_count": 1,
        "pcie_warnings": [],
    }


def _make_trial(
    trial_id: str,
    overrides: dict[str, str],
    *,
    decode_tok_s: float = 100.0,
    prefill_tok_s: float = 1000.0,
    peak_vram_used_mib: float = 10200.0,
    tokens: dict[str, list[int] | None] | None = None,
    math_mode: dict | None = None,
    shared_base: float | None = 120.0,
    shared_peak: float | None = 140.0,
    diagnostics: dict | None = None,
    raw_log_lines: list[str] | None = None,
    explicit_wddm_spill: bool = False,
    status: str = "ok",
    error: str | None = None,
) -> dict:
    default_tokens = {
        "cold:d1024:r1": [101, 102, 103, 104, 105, 106, 107, 108],
        "reuse:d1024:r1": [201, 202, 203, 204, 205, 206, 207, 208],
    }
    return {
        "id": trial_id,
        "status": status,
        "error": error,
        "overrides": dict(overrides),
        "wall_s": 1.25,
        "speeds": {
            "decode_tok_s": decode_tok_s,
            "prefill_tok_s": prefill_tok_s,
            "peak_vram_used_mib": peak_vram_used_mib,
        },
        "runs": [],
        "token_sequences": default_tokens if tokens is None else tokens,
        "math_mode": math_mode
        if math_mode is not None
        else TU.extract_math_mode({"TINTERO_QWEN4_KV_Q8": "1"}, kv_cache_mode="q8_0"),
        "effective_env_knobs": {"TINTERO_QWEN4_KV_Q8": "1", **overrides},
        "engine_diagnostics": diagnostics or {"source": "managed_engine_log", "available": True},
        "raw_log_lines": raw_log_lines or [],
        "shared_gpu_mib_baseline": shared_base,
        "shared_gpu_mib_peak": shared_peak,
        "explicit_wddm_spill": explicit_wddm_spill,
        "ram_wait": {"enabled": False, "waited_s": 0.0, "recovered": True},
    }


def _write_preset_and_files(root: Path, *, backend: str = "cuda", env: dict | None = None) -> tuple[Path, Path, Path]:
    model = root / "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf"
    write_synthetic_qwen4_gguf(model, ctx=4096)
    # Append deterministic payload so head and tail slices are distinct.
    with model.open("ab") as fh:
        fh.write(b"A" * 70000 + b"Z" * 70000)
    exe = root / "tintero-fake-bin"
    exe.write_bytes(b"FAKE_TINTERO_BINARY_V1" * 100)
    exe.chmod(0o755)
    cfg = root / "preset.json"
    cfg.write_text(
        json.dumps(
            {
                "backend": backend,
                "exe": str(exe),
                "args": ["--model", str(model), "--max-context", "4096"],
                "tokenizer_from_model": True,
                "model_name": "qwen4",
                "env": env
                if env is not None
                else {
                    "TINTERO_QWEN4_KV_Q8": "1",
                    "TINTERO_QWEN4_PREFIX": "1",
                    "TINTERO_QWEN4_MTP_MIN_P": "0.75",
                    "TINTERO_QWEN4_PREFILL_CHUNK": "1024",
                },
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return cfg, model, exe


class TuneAllowlistAndMathModeTests(unittest.TestCase):
    def test_allowlists_are_strictly_disjoint_from_math_mode_knobs(self):
        self.assertEqual(TU.ALL_ALLOWLISTED_KNOBS & TU.MATH_MODE_ENV_KEYS, frozenset())

    def test_profile_resolution_for_cuda_12gb_and_hip(self):
        prof_12, specs_12 = TU.resolve_allowlist_profile("qwen4", "cuda", 12282.0)
        self.assertEqual(prof_12, "qwen4:cuda_12gb")
        names_12 = [s.name for s in specs_12]
        self.assertEqual(
            names_12,
            ["TINTERO_QWEN4_VRAM_RESERVE_MIB", "TINTERO_QWEN4_MTP_MIN_P", "TINTERO_QWEN4_ZERO_COPY"],
        )

        prof_hip, specs_hip = TU.resolve_allowlist_profile("qwen4", "hip", 32768.0)
        self.assertEqual(prof_hip, "qwen4:hip")
        names_hip = [s.name for s in specs_hip]
        self.assertIn("TINTERO_QWEN4_PREFILL_CHUNK", names_hip)
        self.assertIn("TINTERO_QWEN4_PLE_VRAM_CACHE_MIB", names_hip)

    def test_candidate_plan_deduplicates_baseline_and_rejects_unallowlisted_knobs(self):
        _, specs = TU.resolve_allowlist_profile("qwen4", "cuda", 12282.0)
        plan = TU.build_candidate_plan(
            specs,
            {"TINTERO_QWEN4_MTP_MIN_P": "0.75", "TINTERO_QWEN4_ZERO_COPY": "0"},
            has_mtp=True,
            max_candidates=20,
        )
        ids = [c["id"] for c in plan]
        self.assertNotIn("TINTERO_QWEN4_MTP_MIN_P=0.75", ids)
        self.assertNotIn("TINTERO_QWEN4_ZERO_COPY=0", ids)
        self.assertIn("TINTERO_QWEN4_ZERO_COPY=1", ids)

        plan_no_mtp = TU.build_candidate_plan(specs, {}, has_mtp=False, max_candidates=20)
        self.assertFalse(any("MTP_MIN_P" in c["id"] for c in plan_no_mtp))

        with self.assertRaises(ValueError):
            TU.build_candidate_plan(specs, {}, requested_knobs=["TINTERO_QWEN4_KV_Q4"])

        with self.assertRaises(ValueError):
            TU.build_candidate_plan(specs, {}, requested_knobs=["ARBITRARY_SECRET_KNOB"])


class TuneParityTests(unittest.TestCase):
    def test_exact_token_parity_pass_mismatch_length_and_unavailable(self):
        base = {"p1": [10, 20, 30, 40], "p2": [50, 60]}
        ok = TU.compare_token_parity(base, {"p1": [10, 20, 30, 40], "p2": [50, 60]})
        self.assertEqual(ok["status"], "pass")
        self.assertEqual(ok["tokens_compared"], 6)
        self.assertEqual(ok["baseline_tokens_sha256"], ok["candidate_tokens_sha256"])

        diff = TU.compare_token_parity(base, {"p1": [10, 20, 99, 40], "p2": [50, 60]})
        self.assertEqual(diff["status"], "fail")
        self.assertEqual(diff["reason"], "token_id_mismatch")
        self.assertEqual(diff["mismatch"]["prompt_key"], "p1")
        self.assertEqual(diff["mismatch"]["first_mismatch_index"], 3)
        self.assertEqual(diff["mismatch"]["baseline_token_id"], 30)
        self.assertEqual(diff["mismatch"]["candidate_token_id"], 99)

        short = TU.compare_token_parity(base, {"p1": [10, 20, 30], "p2": [50, 60]})
        self.assertEqual(short["status"], "fail")
        self.assertEqual(short["reason"], "token_length_mismatch")
        self.assertEqual(short["mismatch"]["first_mismatch_index"], 4)

        missing = TU.compare_token_parity(base, {"p1": None, "p2": [50, 60]})
        self.assertEqual(missing["status"], "unavailable")


class TuneWddmAndRamReleaseTests(unittest.TestCase):
    def test_wddm_spill_detection_covers_shared_growth_vram_cap_and_logs(self):
        clean = TU.assess_wddm_spill(
            vram_total_mib=12282.0,
            peak_vram_used_mib=10200.0,
            shared_gpu_mib_baseline=100.0,
            shared_gpu_mib_peak=140.0,
            engine_diagnostics={},
        )
        self.assertFalse(clean["spill"])

        growth = TU.assess_wddm_spill(
            vram_total_mib=12282.0,
            peak_vram_used_mib=11800.0,
            shared_gpu_mib_baseline=100.0,
            shared_gpu_mib_peak=520.0,
            engine_diagnostics={},
        )
        self.assertTrue(growth["spill"])
        self.assertIn("shared_gpu_memory_growth", growth["signals"])
        self.assertIn("high_shared_gpu_memory_near_vram_cap", growth["signals"])

        bad_alloc = TU.assess_wddm_spill(
            vram_total_mib=12282.0,
            peak_vram_used_mib=11000.0,
            shared_gpu_mib_baseline=None,
            shared_gpu_mib_peak=None,
            engine_diagnostics={"host_pool_fallback_reason": "bad_alloc"},
        )
        self.assertTrue(bad_alloc["spill"])
        self.assertIn("host_pool_bad_alloc_fallback", bad_alloc["signals"])

        log_spill = TU.assess_wddm_spill(
            vram_total_mib=12282.0,
            peak_vram_used_mib=11000.0,
            shared_gpu_mib_baseline=None,
            shared_gpu_mib_peak=None,
            engine_diagnostics={},
            raw_log_lines=["tintero: warning: WDDM shared system memory spill detected"],
        )
        self.assertTrue(log_spill["spill"])
        self.assertIn("engine_log_wddm_spill", log_spill["signals"])

    def test_windows_ram_release_wait_polls_until_recovered_and_times_out_cleanly(self):
        # Non-Windows skips wait by default.
        no_wait = TU.wait_for_ram_release(48.0, platform_name="linux", timeout_s=10.0)
        self.assertFalse(no_wait["enabled"])
        self.assertTrue(no_wait["recovered"])

        # Windows polls until RAM recovers within margin.
        samples = iter([{"ram_available_gib": 30.0}, {"ram_available_gib": 42.0}, {"ram_available_gib": 47.6}])
        clock_val = [0.0]

        def fake_sleep(dt: float):
            clock_val[0] += dt

        res = TU.wait_for_ram_release(
            48.0,
            platform_name="win32",
            memory_probe=lambda: next(samples),
            timeout_s=10.0,
            poll_interval_s=0.5,
            margin_gib=0.5,
            sleep_fn=fake_sleep,
            clock_fn=lambda: clock_val[0],
        )
        self.assertTrue(res["enabled"])
        self.assertTrue(res["recovered"])
        self.assertAlmostEqual(res["waited_s"], 1.0, places=2)
        self.assertEqual(res["post_exit_available_gib"], 47.6)

        # Timeout when RAM never recovers.
        clock_val[0] = 0.0
        stuck = TU.wait_for_ram_release(
            48.0,
            platform_name="win32",
            memory_probe=lambda: {"ram_available_gib": 25.0},
            timeout_s=2.0,
            poll_interval_s=0.5,
            margin_gib=0.5,
            sleep_fn=fake_sleep,
            clock_fn=lambda: clock_val[0],
        )
        self.assertTrue(stuck["enabled"])
        self.assertFalse(stuck["recovered"])
        self.assertGreaterEqual(stuck["waited_s"], 2.0)


class TuneFingerprintAndStalenessTests(unittest.TestCase):
    def test_fingerprint_invalidates_on_driver_binary_model_and_knob_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, model, exe = _write_preset_and_files(root)
            cache_file = root / "tune-cache.json"
            hw = _fake_hardware()

            def runner(trial_id: str, overrides: dict[str, str]):
                if overrides.get("TINTERO_QWEN4_ZERO_COPY") == "1":
                    return _make_trial(trial_id, overrides, decode_tok_s=112.0, prefill_tok_s=1080.0)
                return _make_trial(trial_id, overrides, decode_tok_s=100.0, prefill_tok_s=1000.0)

            rep = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw,
                trial_runner=runner,
                requested_knobs=["TINTERO_QWEN4_ZERO_COPY"],
            )
            self.assertEqual(rep["recommendation"]["action"], "recommend_overrides")
            self.assertEqual(rep["recommendation"]["env_overrides"], {"TINTERO_QWEN4_ZERO_COPY": "1"})
            self.assertTrue(cache_file.is_file())

            # Unchanged environment -> cache is fresh.
            fresh = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertEqual(fresh["cache"]["status"], "fresh")
            self.assertTrue(fresh["cache"]["fresh"])
            self.assertEqual(fresh["cache"]["stale_reasons"], [])
            self.assertEqual(fresh["recommendation"]["env_overrides"], {"TINTERO_QWEN4_ZERO_COPY": "1"})

            # 1. Driver update invalidates fingerprint.
            hw_new_drv = _fake_hardware(nvidia_driver="580.10")
            stale_drv = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw_new_drv,
                check_cache_only=True,
            )
            self.assertEqual(stale_drv["cache"]["status"], "stale")
            self.assertEqual(stale_drv["cache"]["stale_reasons"], ["driver_changed"])

            # 2. Binary rebuild invalidates fingerprint.
            orig_exe_bytes = exe.read_bytes()
            exe.write_bytes(b"FAKE_TINTERO_BINARY_V2" * 100)
            stale_bin = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertEqual(stale_bin["cache"]["status"], "stale")
            self.assertEqual(stale_bin["cache"]["stale_reasons"], ["binary_changed"])
            exe.write_bytes(orig_exe_bytes)

            # 3. GGUF tail byte change invalidates fingerprint without hashing full file.
            data = bytearray(model.read_bytes())
            orig_last = data[-1]
            data[-1] = orig_last ^ 0xFF
            model.write_bytes(bytes(data))
            stale_tail = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertEqual(stale_tail["cache"]["status"], "stale")
            self.assertEqual(stale_tail["cache"]["stale_reasons"], ["model_changed"])
            data[-1] = orig_last
            model.write_bytes(bytes(data))

            # 4. Active baseline knob change invalidates fingerprint.
            cfg_obj = json.loads(cfg.read_text(encoding="utf-8"))
            cfg_obj["env"]["TINTERO_QWEN4_MTP_MIN_P"] = "0.55"
            cfg.write_text(json.dumps(cfg_obj, indent=2) + "\n", encoding="utf-8")
            stale_knobs = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertEqual(stale_knobs["cache"]["status"], "stale")
            self.assertEqual(stale_knobs["cache"]["stale_reasons"], ["knobs_changed"])

    def test_sharded_gguf_fingerprint_and_hip_driver_invalidation_and_use_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = root / "Qwen4-35B-A3B-IQ3_XXS-00001-of-00002.gguf"
            shard2 = root / "Qwen4-35B-A3B-IQ3_XXS-00002-of-00002.gguf"
            write_synthetic_qwen4_gguf(shard1, ctx=4096)
            shard2.write_bytes(b"SHARD2_HEAD" * 7000 + b"SHARD2_TAIL" * 7000)

            exe = root / "tintero-hip-bin"
            exe.write_bytes(b"FAKE_HIP_BIN" * 50)
            cfg = root / "hip-preset.json"
            cfg.write_text(
                json.dumps(
                    {
                        "backend": "hip",
                        "exe": str(exe),
                        "args": ["--model", str(shard1), "--max-context", "4096"],
                        "model_name": "qwen4",
                        "env": {"TINTERO_QWEN4_PREFILL_CHUNK": "1024"},
                    }
                ),
                encoding="utf-8",
            )
            cache_file = root / "hip-cache.json"
            hw_hip = _fake_hardware(
                vendor="amd",
                gpu_name="AMD Radeon AI PRO R9700",
                arch="gfx1201",
                vram_total_mib=32768.0,
                nvidia_driver=None,
                cuda_driver=None,
                amd_driver="6.4.0",
            )
            calls = []

            def runner(trial_id: str, overrides: dict[str, str]):
                calls.append(trial_id)
                if overrides.get("TINTERO_QWEN4_PLE_VRAM_CACHE_MIB") == "512":
                    return _make_trial(trial_id, overrides, decode_tok_s=112.0, prefill_tok_s=1050.0)
                return _make_trial(trial_id, overrides, decode_tok_s=100.0, prefill_tok_s=1000.0)

            rep = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw_hip,
                trial_runner=runner,
                requested_knobs=["TINTERO_QWEN4_PREFILL_CHUNK", "TINTERO_QWEN4_PLE_VRAM_CACHE_MIB"],
            )
            self.assertEqual(rep["profile"], "qwen4:hip")
            self.assertEqual(rep["recommendation"]["env_overrides"], {"TINTERO_QWEN4_PLE_VRAM_CACHE_MIB": "512"})
            self.assertEqual(rep["fingerprint"]["model"]["shards_found"], 2)

            # --use-cache hits cache without running trials when unchanged (even with offline KV=None).
            calls.clear()
            hit = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw_hip,
                use_cache=True,
                trial_runner=runner,
            )
            self.assertEqual(hit["mode"], "cache_hit")
            self.assertEqual(calls, [])
            self.assertEqual(hit["recommendation"]["env_overrides"], {"TINTERO_QWEN4_PLE_VRAM_CACHE_MIB": "512"})

            # Mutating shard 2 tail invalidates model fingerprint.
            s2_data = bytearray(shard2.read_bytes())
            s2_data[-1] ^= 0x55
            shard2.write_bytes(bytes(s2_data))
            stale_shard = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw_hip,
                check_cache_only=True,
            )
            self.assertEqual(stale_shard["cache"]["stale_reasons"], ["model_changed"])

            # Restoring shard 2 and changing AMDGPU driver version invalidates driver fingerprint.
            s2_data[-1] ^= 0x55
            shard2.write_bytes(bytes(s2_data))
            hw_hip_new = _fake_hardware(
                vendor="amd",
                gpu_name="AMD Radeon AI PRO R9700",
                arch="gfx1201",
                vram_total_mib=32768.0,
                nvidia_driver=None,
                cuda_driver=None,
                amd_driver="6.4.1",
            )
            stale_amd = TU.run_tune(
                config_path=cfg,
                root=root,
                cache_path=cache_file,
                hardware_override=hw_hip_new,
                check_cache_only=True,
            )
            self.assertEqual(stale_amd["cache"]["stale_reasons"], ["driver_changed"])


class TuneSelectionOrchestratorTests(unittest.TestCase):
    def test_selection_filters_noise_parity_failures_wddm_spill_and_math_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _write_preset_and_files(root)
            orig_cfg_text = cfg.read_text(encoding="utf-8")
            hw = _fake_hardware()

            def runner(trial_id: str, overrides: dict[str, str]):
                if not overrides:
                    return _make_trial("baseline", {}, decode_tok_s=100.0, prefill_tok_s=1000.0)
                if overrides == {"TINTERO_QWEN4_VRAM_RESERVE_MIB": "512"}:
                    # Fastest (+25%), but triggers WDDM shared-memory spill -> must reject!
                    return _make_trial(
                        trial_id,
                        overrides,
                        decode_tok_s=125.0,
                        prefill_tok_s=1200.0,
                        shared_base=120.0,
                        shared_peak=680.0,
                    )
                if overrides == {"TINTERO_QWEN4_VRAM_RESERVE_MIB": "640"}:
                    # Fast (+20%), but flips a single token ID -> must reject!
                    return _make_trial(
                        trial_id,
                        overrides,
                        decode_tok_s=120.0,
                        prefill_tok_s=1150.0,
                        tokens={
                            "cold:d1024:r1": [101, 102, 103, 999, 105, 106, 107, 108],
                            "reuse:d1024:r1": [201, 202, 203, 204, 205, 206, 207, 208],
                        },
                    )
                if overrides == {"TINTERO_QWEN4_VRAM_RESERVE_MIB": "768"}:
                    # Noise-level gain (+2.5% < 4.0% threshold) -> must reject!
                    return _make_trial(trial_id, overrides, decode_tok_s=102.5, prefill_tok_s=1025.0)
                if overrides == {"TINTERO_QWEN4_VRAM_RESERVE_MIB": "1024"}:
                    # Silently altered math mode (KV changed q8_0 -> q4_0) -> must reject!
                    return _make_trial(
                        trial_id,
                        overrides,
                        decode_tok_s=118.0,
                        prefill_tok_s=1100.0,
                        math_mode=TU.extract_math_mode({"TINTERO_QWEN4_KV_Q4": "1"}, kv_cache_mode="q4_0"),
                    )
                if overrides == {"TINTERO_QWEN4_MTP_MIN_P": "0.55"}:
                    # Real verified win (+7.5% decode, +4% prefill) with exact parity & no spill!
                    return _make_trial(trial_id, overrides, decode_tok_s=107.5, prefill_tok_s=1040.0)
                if overrides == {"TINTERO_QWEN4_ZERO_COPY": "1"}:
                    # Real verified win (+6.0% decode, +6.0% prefill) with exact parity & no spill!
                    return _make_trial(trial_id, overrides, decode_tok_s=106.0, prefill_tok_s=1060.0)
                if overrides == {"TINTERO_QWEN4_MTP_MIN_P": "0.55", "TINTERO_QWEN4_ZERO_COPY": "1"}:
                    # Combined candidate wins best (+11.0%) with exact parity!
                    return _make_trial(trial_id, overrides, decode_tok_s=111.0, prefill_tok_s=1110.0)
                return _make_trial(trial_id, overrides, decode_tok_s=100.5, prefill_tok_s=1000.0)

            rep = TU.run_tune(
                config_path=cfg,
                root=root,
                save_cache=False,
                hardware_override=hw,
                trial_runner=runner,
                min_gain_pct=4.0,
                max_candidates=10,
            )

            by_id = {c["id"]: c for c in rep["candidates"]}
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=512"]["verdict"], "rejected_wddm_spill")
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["verdict"], "rejected_parity")
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["parity"]["mismatch"]["first_mismatch_index"], 4)
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=768"]["verdict"], "rejected_noise")
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=1024"]["verdict"], "rejected_math_mode")
            self.assertEqual(by_id["TINTERO_QWEN4_MTP_MIN_P=0.55"]["verdict"], "accepted")
            self.assertEqual(by_id["TINTERO_QWEN4_ZERO_COPY=1"]["verdict"], "accepted")

            # Combined winner was tested and recommended.
            self.assertEqual(rep["recommendation"]["action"], "recommend_overrides")
            self.assertEqual(
                rep["recommendation"]["env_overrides"],
                {"TINTERO_QWEN4_MTP_MIN_P": "0.55", "TINTERO_QWEN4_ZERO_COPY": "1"},
            )
            self.assertGreaterEqual(rep["recommendation"]["gain_pct"], 10.5)
            # Preset was never mutated automatically.
            self.assertFalse(rep["preset_modified"])
            self.assertEqual(cfg.read_text(encoding="utf-8"), orig_cfg_text)

    def test_keep_baseline_when_all_gains_are_within_noise_and_respect_time_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _write_preset_and_files(root)
            hw = _fake_hardware()
            now = [0.0]

            def runner(trial_id: str, overrides: dict[str, str]):
                now[0] += 40.0
                return _make_trial(trial_id, overrides, decode_tok_s=102.0, prefill_tok_s=1010.0)

            rep = TU.run_tune(
                config_path=cfg,
                root=root,
                save_cache=False,
                hardware_override=hw,
                trial_runner=runner,
                min_gain_pct=4.0,
                max_seconds=90.0,
                clock_fn=lambda: now[0],
            )
            self.assertEqual(rep["recommendation"]["action"], "keep_baseline")
            self.assertEqual(rep["recommendation"]["env_overrides"], {})
            verdicts = [c["verdict"] for c in rep["candidates"]]
            self.assertIn("rejected_noise", verdicts)
            self.assertIn("skipped_time_budget", verdicts)

    def test_balanced_mode_rejects_secondary_metric_regression_and_preserves_privacy(self):
        with tempfile.TemporaryDirectory() as tmp:
            priv = Path(tmp) / "Users" / "SecretAlice" / "PrivateModelDir"
            priv.mkdir(parents=True)
            cfg, _, _ = _write_preset_and_files(priv)
            cache_file = priv / "tune-cache.json"
            hw = _fake_hardware()

            def runner(trial_id: str, overrides: dict[str, str]):
                if not overrides:
                    return _make_trial("baseline", {}, decode_tok_s=100.0, prefill_tok_s=1000.0)
                # Boosts decode +20%, but tanks prefill -12% (> 5% regression guard).
                return _make_trial(trial_id, overrides, decode_tok_s=120.0, prefill_tok_s=880.0)

            rep = TU.run_tune(
                config_path=cfg,
                api_key="sk-secret-tune-token-123456",
                root=priv,
                cache_path=cache_file,
                hardware_override=hw,
                trial_runner=runner,
                requested_knobs=["TINTERO_QWEN4_ZERO_COPY"],
                metric="balanced",
                max_regression_pct=5.0,
            )
            self.assertEqual(rep["candidates"][0]["verdict"], "rejected_regression")
            self.assertEqual(rep["recommendation"]["action"], "keep_baseline")

            dumped_rep = json.dumps(rep)
            dumped_cache = cache_file.read_text(encoding="utf-8")
            for blob in (dumped_rep, dumped_cache, TU.render_tune_markdown(rep)):
                self.assertNotIn("SecretAlice", blob)
                self.assertNotIn("PrivateModelDir", blob)
                self.assertNotIn("sk-secret-tune-token-123456", blob)

    def test_trailing_baseline_control_rejects_cold_page_cache_false_positive(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _write_preset_and_files(root)
            hw = _fake_hardware()

            def runner(trial_id: str, overrides: dict[str, str]):
                # Reproduces the real RTX 4070 Ti cold-baseline observation:
                # first launch runs cold (182.65 tok/s), later runs execute warm (~230 tok/s).
                if trial_id == "baseline":
                    return _make_trial(trial_id, overrides, decode_tok_s=182.65, prefill_tok_s=1930.22)
                if trial_id == "baseline_after":
                    return _make_trial(trial_id, overrides, decode_tok_s=230.00, prefill_tok_s=2420.00)
                return _make_trial(trial_id, overrides, decode_tok_s=230.29, prefill_tok_s=2427.48)

            rep = TU.run_tune(
                config_path=cfg,
                root=root,
                save_cache=False,
                hardware_override=hw,
                trial_runner=runner,
                requested_knobs=["TINTERO_QWEN4_MTP_MIN_P"],
                min_gain_pct=4.0,
            )
            self.assertEqual(rep["recommendation"]["action"], "keep_baseline")
            self.assertEqual(rep["recommendation"]["reason"], "gains_eliminated_by_trailing_baseline_control")
            self.assertIsNotNone(rep["baseline"]["after"])
            self.assertGreater(rep["baseline"]["after"]["control_drift"]["gain_pct"], 20.0)
            for c in rep["candidates"]:
                self.assertEqual(c["verdict"], "rejected_control_drift")
                self.assertLess(c["gain"]["gain_pct"], 1.0)
            md = TU.render_tune_markdown(rep)
            self.assertIn("baseline_after", md)


class TunePresetSafetyTests(unittest.TestCase):
    def test_apply_requires_explicit_confirmation_and_write_preset_keeps_original_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg, _, _ = _write_preset_and_files(root)
            orig = cfg.read_text(encoding="utf-8")

            # No confirm_fn -> refuses in-place write.
            ok, dst = TU.apply_overrides_to_preset(cfg, {"TINTERO_QWEN4_ZERO_COPY": "1"})
            self.assertFalse(ok)
            self.assertIsNone(dst)
            self.assertEqual(cfg.read_text(encoding="utf-8"), orig)

            # User declines -> refuses in-place write.
            prompts: list[str] = []
            ok, dst = TU.apply_overrides_to_preset(
                cfg,
                {"TINTERO_QWEN4_ZERO_COPY": "1"},
                confirm_fn=lambda p: (prompts.append(p), False)[1],
            )
            self.assertFalse(ok)
            self.assertEqual(len(prompts), 1)
            self.assertIn("TINTERO_QWEN4_ZERO_COPY", prompts[0])
            self.assertEqual(cfg.read_text(encoding="utf-8"), orig)

            # Writing to a separate output path succeeds without modifying original.
            copy_path = root / "tuned-preset.json"
            ok, dst = TU.apply_overrides_to_preset(
                cfg, {"TINTERO_QWEN4_ZERO_COPY": "1"}, output_path=copy_path
            )
            self.assertTrue(ok)
            self.assertEqual(dst, copy_path)
            self.assertEqual(cfg.read_text(encoding="utf-8"), orig)
            self.assertEqual(json.loads(copy_path.read_text(encoding="utf-8"))["env"]["TINTERO_QWEN4_ZERO_COPY"], "1")

            # Explicit user confirmation applies in place.
            ok, dst = TU.apply_overrides_to_preset(
                cfg, {"TINTERO_QWEN4_ZERO_COPY": "1"}, confirm_fn=lambda _p: True
            )
            self.assertTrue(ok)
            self.assertEqual(json.loads(cfg.read_text(encoding="utf-8"))["env"]["TINTERO_QWEN4_ZERO_COPY"], "1")


class TuneSimulatedEngineEndToEndTests(unittest.TestCase):
    def test_managed_simulated_engine_sweep_verifies_parity_wddm_noise_and_cache(self):
        """Real managed serve/server.py + fake native engine protocol speaking T <id> / DONE."""
        fake_engine_code = """#!/usr/bin/env python3
import os, sys

vram_res = os.environ.get("TINTERO_QWEN4_VRAM_RESERVE_MIB", "")
zero_copy = os.environ.get("TINTERO_QWEN4_ZERO_COPY", "0")

print("tintero: Qwen4 KV cache: q8_0 (0.12 GiB mapped for 512/1024 ctx, elastic=vmm)", file=sys.stderr, flush=True)
print("tintero: Qwen4 expert cache: 100 of 200 experts, 1.50 GiB (2 size buckets, overlap=copy_stream)", file=sys.stderr, flush=True)
if vram_res == "512":
    print("tintero: host pinned expert store unavailable (bad allocation), falling back to mmap staging", file=sys.stderr, flush=True)

print("INFO engine=qwen4-native engine_kind=qwen4 model=Qwen4 gpus=1 cache_slots=1 active_slots=1 slot_park_mib=0 image_input=off dflash=0 mtp=1 ablate=0 ablate_per_request=0 live_lora=0 ctx=1024 system_prefix=0 suffix_limit=7", flush=True)
print("READY 1024 stop", flush=True)

# Speed profiles (ms for 8 generated tokens -> decode_tok_s = 8 / (decode_ms/1000))
# baseline: 80ms decode (100 tok/s), 40ms prefill
# vram_res=512: 60ms decode (133 tok/s, +33%) -> WDDM bad_alloc spill!
# vram_res=640: 62ms decode (129 tok/s, +29%) -> parity mismatch (token 3 differs)!
# vram_res=768: 78.5ms decode (101.9 tok/s, +1.9%) -> noise!
# zero_copy=1: 68ms decode (117.6 tok/s, +17.6%), 35ms prefill -> exact parity winner!
decode_ms = 80.0
prompt_ms = 40.0
flip_token = False
if vram_res == "512":
    decode_ms, prompt_ms = 60.0, 32.0
elif vram_res == "640":
    decode_ms, prompt_ms = 62.0, 34.0
    flip_token = True
elif vram_res == "768":
    decode_ms, prompt_ms = 78.5, 39.5
elif zero_copy == "1":
    decode_ms, prompt_ms = 68.0, 35.0

last_ids = []
for line in sys.stdin:
    line = line.strip()
    if line == "QUIT":
        break
    if line.startswith("GEN "):
        parts = line.split()
        limit = int(parts[1])
        ids = [int(x) for x in parts[-1].split(",")]
        reused = 0
        for a, b in zip(last_ids, ids):
            if a == b:
                reused += 1
            else:
                break
        last_ids = ids
        n = min(limit, 8)
        for i in range(n):
            tok = 65 + (i % 26)
            if flip_token and i == 2:
                tok = 90
            print(f"T {tok}", flush=True)
        print(f"DONE {n} {len(ids)} {prompt_ms:.3f} {decode_ms:.3f} length 4 6 {reused}", flush=True)
"""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            model = root / "qwen4-sim.gguf"
            write_synthetic_qwen4_gguf(model, ctx=1024)
            exe = root / "fake-tintero.py"
            exe.write_text(fake_engine_code, encoding="utf-8")
            exe_cmd = _script_exe(exe, root)
            cfg = root / "preset.json"
            cfg.write_text(
                json.dumps(
                    {
                        "backend": "cuda",
                        "exe": exe_cmd,
                        "args": ["--model", str(model), "--max-context", "1024"],
                        "tokenizer_from_model": True,
                        "model_name": "qwen4",
                        "env": {
                            "TINTERO_QWEN4_KV_Q8": "1",
                            "TINTERO_QWEN4_PREFIX": "1",
                            "TINTERO_QWEN4_VRAM_RESERVE_MIB": "1024",
                            "TINTERO_QWEN4_ZERO_COPY": "0",
                        },
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            orig_cfg = cfg.read_text(encoding="utf-8")
            cache_file = root / "tune-cache.json"
            hw = _fake_hardware(vram_total_mib=12282.0)

            rep = TU.run_tune(
                config_path=cfg,
                depths=[256],
                gen_tokens=8,
                repeats=1,
                warmup_runs=1,
                run_prefix_reuse=True,
                min_gain_pct=4.0,
                requested_knobs=["TINTERO_QWEN4_VRAM_RESERVE_MIB", "TINTERO_QWEN4_ZERO_COPY"],
                max_candidates=6,
                sample_interval_s=0.05,
                startup_timeout=30.0,
                cache_path=cache_file,
                root=ROOT,
                nvml_reader=_AbsentNvmlReader(),
                allow_nvidia_smi=False,
                hardware_override=hw,
            )

            by_id = {c["id"]: c for c in rep["candidates"]}
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=512"]["verdict"], "rejected_wddm_spill")
            self.assertIn("host_pool_bad_alloc_fallback", by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=512"]["wddm"]["signals"])

            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["verdict"], "rejected_parity")
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["parity"]["mismatch"]["first_mismatch_index"], 3)
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["parity"]["mismatch"]["baseline_token_id"], 67)
            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=640"]["parity"]["mismatch"]["candidate_token_id"], 90)

            self.assertEqual(by_id["TINTERO_QWEN4_VRAM_RESERVE_MIB=768"]["verdict"], "rejected_noise")
            self.assertEqual(by_id["TINTERO_QWEN4_ZERO_COPY=1"]["verdict"], "accepted")
            self.assertEqual(by_id["TINTERO_QWEN4_ZERO_COPY=1"]["parity"]["status"], "pass")

            self.assertEqual(rep["recommendation"]["action"], "recommend_overrides")
            self.assertEqual(rep["recommendation"]["env_overrides"], {"TINTERO_QWEN4_ZERO_COPY": "1"})
            self.assertGreater(rep["recommendation"]["gain_pct"], 10.0)
            self.assertEqual(cfg.read_text(encoding="utf-8"), orig_cfg)

            md = TU.render_tune_markdown(rep)
            self.assertIn("# Tintero Tune Report", md)
            self.assertIn("TINTERO_QWEN4_ZERO_COPY", md)
            self.assertIn("rejected_parity", md)
            self.assertIn("rejected_wddm_spill", md)

            # Cache is fresh immediately after sweep, then invalidated when exe changes.
            check_ok = TU.run_tune(
                config_path=cfg,
                cache_path=cache_file,
                root=ROOT,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertTrue(check_ok["cache"]["fresh"])

            exe.write_text(fake_engine_code + "\n# rebuilt\n", encoding="utf-8")
            if os.name == "nt":
                Path(exe_cmd).write_text(f'@"{sys.executable}" "{exe}" %*\r\nREM rebuilt\r\n', encoding="utf-8")
            check_stale = TU.run_tune(
                config_path=cfg,
                cache_path=cache_file,
                root=ROOT,
                hardware_override=hw,
                check_cache_only=True,
            )
            self.assertFalse(check_stale["cache"]["fresh"])
            self.assertEqual(check_stale["cache"]["stale_reasons"], ["binary_changed"])

    def test_server_return_token_ids_is_opt_in_for_stream_and_collect(self):
        class FakeTok:
            special_ids = {"eos": 99}

            def encode(self, text, parse_special=True):
                return [ord(c) for c in text]

            def decode(self, ids):
                return "".join(chr(i) for i in ids if 32 <= i < 127)

        tok = FakeTok()
        eng = S.MockEngine(tok, "hi", max_context=256)
        from serve.frontend import ChatTemplate
        svc = S.Service(eng, tok, ChatTemplate(source="{{ messages[0].content }}"), model_name="mock")

        req_no = {"model": "mock", "messages": [{"role": "user", "content": "a"}], "max_tokens": 8}
        chunks_no = list(S.openai_chunks(svc, req_no, [97], False, None, 8, mock.MagicMock(is_set=lambda: False)))
        res_no = S.openai_collect(chunks_no)
        self.assertNotIn("token_ids", res_no["choices"][0])

        req_yes = {**req_no, "return_token_ids": True}
        chunks_yes = list(S.openai_chunks(svc, req_yes, [97], False, None, 8, mock.MagicMock(is_set=lambda: False)))
        final_chunk = [c for c in chunks_yes if c and c["choices"][0].get("finish_reason")][0]
        self.assertIn("token_ids", final_chunk["choices"][0])
        res_yes = S.openai_collect(chunks_yes)
        self.assertEqual(res_yes["choices"][0]["token_ids"], final_chunk["choices"][0]["token_ids"])
        self.assertEqual(res_yes["choices"][0]["token_ids"][:2], [ord("h"), ord("i")])


class TuneCliDispatchTests(unittest.TestCase):
    def test_cli_entrypoints_dispatch_tune_and_doctor_tune(self):
        t_help = subprocess.run(
            [sys.executable, str(ROOT / "tintero.py"), "tune", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(t_help.returncode, 0, t_help.stderr)
        self.assertRegex(t_help.stdout, r"(?m)^usage: tintero\.py tune")

        dt_help = subprocess.run(
            [sys.executable, str(ROOT / "tintero.py"), "doctor", "--tune", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(dt_help.returncode, 0, dt_help.stderr)
        self.assertRegex(dt_help.stdout, r"(?m)^usage: tintero\.py doctor --tune")

        d_help = subprocess.run(
            [sys.executable, str(ROOT / "tintero.py"), "doctor", "--help"],
            capture_output=True,
            text=True,
            timeout=15,
        )
        self.assertEqual(d_help.returncode, 0, d_help.stderr)
        self.assertIn("--tune", d_help.stdout)

        env = {**os.environ, "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")}
        for script in (ROOT / "tintero.sh", ROOT / "docker/entrypoint.sh"):
            res = subprocess.run(
                [str(script), "tune", "--help"],
                cwd=str(ROOT),
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertRegex(res.stdout, r"(?m)^usage: tintero\.py tune")

        # Subprocess --check-cache works cleanly without starting any engine.
        with tempfile.TemporaryDirectory() as tmp:
            cache_file = Path(tmp) / "cache.json"
            out_stem = Path(tmp) / "tune-check"
            run = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "tintero.py"),
                    "doctor",
                    "--tune",
                    "--config",
                    str(ROOT / "docs/qwen4/native-iq3-xxs.json"),
                    "--cache",
                    str(cache_file),
                    "--check-cache",
                    "--out",
                    str(out_stem),
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(run.returncode, 0, run.stderr)
            data = json.loads(out_stem.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(data["mode"], "cache_check")
            self.assertEqual(data["cache"]["status"], "missing")
            self.assertFalse(data["preset_modified"])


if __name__ == "__main__":
    unittest.main()
