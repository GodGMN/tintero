"""Unit tests for tools/systemone/measure_score.py energy sensor selection (fake sysfs, no GPU)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tools" / "systemone"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import measure_score  # noqa: E402


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _fake_hwmon(root: Path, name: str, driver: str, pci: str, *, cap_uw: int) -> Path:
    dev = root / "devices" / "pci0000:00" / pci
    dev.mkdir(parents=True, exist_ok=True)
    hw = root / "class" / "hwmon" / name
    _write(hw / "name", driver + "\n")
    (hw / "device").symlink_to(dev, target_is_directory=True)
    _write(hw / "power1_average", "120000000\n")
    _write(hw / "power1_label", "PPT\n")
    _write(hw / "power1_cap", f"{cap_uw}\n")
    return hw


def _write_fdinfo(proc: Path, pid: int, fd: str, pci: str, *,
                  vram_kib: int = 0, gtt_kib: int = 0, total_kib: int = 0,
                  engine_ns: int | None = None) -> None:
    lines = ["drm-driver:\tamdgpu", f"drm-pdev:\t{pci}",
             f"drm-memory-vram:\t{vram_kib} KiB"]
    if gtt_kib:
        lines.append(f"drm-memory-gtt:\t{gtt_kib} KiB")
    if total_kib:
        lines.append(f"drm-total-vram0:\t{total_kib} KiB")
    if engine_ns is not None:
        lines.append(f"drm-engine-gfx:\t{engine_ns} ns")
    _write(proc / str(pid) / "fdinfo" / fd, "\n".join(lines) + "\n")


class EnergySensorSelectionTest(unittest.TestCase):
    def _two_amdgpu(self, root: Path):
        hw0 = _fake_hwmon(root, "hwmon0", "amdgpu", "0000:03:00.0", cap_uw=250_000_000)
        hw1 = _fake_hwmon(root, "hwmon1", "amdgpu", "0000:04:00.0", cap_uw=300_000_000)
        return hw0, hw1

    def test_compute_pci_binds_to_the_matching_sensor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=root / "proc", compute_pci="0000:04:00.0")
            self.assertEqual(meter.hwmon_dir, hw1)
            self.assertEqual(meter.power_cap_w, 300.0)
            self.assertTrue(meter.has_power())

    def test_ambiguous_amdgpu_sensors_without_identity_fail_loudly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._two_amdgpu(root)
            with self.assertRaisesRegex(RuntimeError, "--energy-hwmon"):
                measure_score.EnergyMeter("hip", sysfs=root, proc=root / "proc")

    def test_explicit_override_still_wins_when_multiple_sensors_exist(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            meter = measure_score.EnergyMeter(
                "hip", hwmon_override=str(hw1), sysfs=root, proc=root / "proc")
            self.assertEqual(meter.hwmon_dir, hw1)
            self.assertEqual(meter.power_cap_w, 300.0)

    def test_compute_process_fdinfo_pdev_binds_sensor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hw0, _hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write(proc / "4242" / "fdinfo" / "7",
                   "drm-driver: amdgpu\ndrm-pdev: 0000:03:00.0\n")
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw0)
            self.assertEqual(meter.power_cap_w, 250.0)

    def test_known_compute_pci_with_no_matching_sensor_fails_loudly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._two_amdgpu(root)
            with self.assertRaisesRegex(RuntimeError, "0000:05:00.0"):
                measure_score.EnergyMeter(
                    "hip", sysfs=root, proc=root / "proc", compute_pci="0000:05:00.0")

    def test_single_sensor_is_unambiguous_without_identity(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hw0 = _fake_hwmon(root, "hwmon0", "amdgpu", "0000:03:00.0", cap_uw=250_000_000)
            meter = measure_score.EnergyMeter("hip", sysfs=root, proc=root / "proc")
            self.assertEqual(meter.hwmon_dir, hw0)
            self.assertEqual(meter.power_cap_w, 250.0)

    def test_two_hwmon_dirs_without_override_or_identity_raise(self):
        """Behavioural fail-before: old code silently returned the first hwmon dir."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hw0 = _fake_hwmon(root, "hwmon0", "amdgpu", "0000:03:00.0", cap_uw=250_000_000)
            hw1 = _fake_hwmon(root, "hwmon1", "amdgpu", "0000:04:00.0", cap_uw=300_000_000)
            with mock.patch.object(measure_score, "_hwmon_dirs", return_value=[hw0, hw1]):
                with self.assertRaises(RuntimeError) as caught:
                    measure_score.EnergyMeter("hip")
            message = str(caught.exception)
            self.assertIn("--energy-hwmon", message)
            self.assertIn("--compute-pci", message)

    def test_activity_tiebreak_prefers_nonzero_vram_over_zero(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=0)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=1024)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw1)

    def test_activity_tiebreak_both_nonzero_prefers_larger_vram(self):
        # Mirrors the real host: ROCR_VISIBLE_DEVICES=1 still leaves a tiny stub fd on the R9700.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=36)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=3656)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw1)

    def test_activity_tiebreak_prefers_nonzero_engine_time(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=0, engine_ns=0)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=0, engine_ns=1234)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw1)

    def test_activity_all_zero_is_still_ambiguous_and_names_both_options(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=0, engine_ns=0)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=0, engine_ns=0)
            with self.assertRaises(RuntimeError) as caught:
                measure_score.EnergyMeter("hip", sysfs=root, proc=proc, compute_pids=[4242])
            message = str(caught.exception)
            self.assertIn("--energy-hwmon", message)
            self.assertIn("--compute-pci", message)

    def test_compute_pci_disagrees_with_fdinfo_winner_raises(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=36)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=3656)
            with self.assertRaises(RuntimeError) as caught:
                measure_score.EnergyMeter(
                    "hip", sysfs=root, proc=proc,
                    compute_pci="0000:03:00.0", compute_pids=[4242])
            message = str(caught.exception)
            self.assertIn("0000:03:00.0", message)
            self.assertIn("0000:04:00.0", message)
            self.assertIn("--energy-hwmon", message)

    def test_compute_pci_agreeing_with_fdinfo_winner_selects_sensor(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=36)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=3656)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc,
                compute_pci="0000:04:00.0", compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw1)

    def test_dry_run_without_uuid_uses_fdinfo_and_picks_igpu_sensor(self):
        # Dry run: no --compute-pci (UUID unset/numeric), engine holds VRAM on the iGPU 7f:00.0.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _r9700 = _fake_hwmon(root, "hwmon0", "amdgpu", "0000:03:00.0", cap_uw=250_000_000)
            igpu = _fake_hwmon(root, "hwmon1", "amdgpu", "0000:7f:00.0", cap_uw=30_000_000)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=36)
            _write_fdinfo(proc, 4242, "8", "0000:7f:00.0", vram_kib=3656)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, igpu)
            self.assertEqual(meter.power_cap_w, 30.0)

    def test_activity_score_includes_gtt_and_total_memory(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            _hw0, hw1 = self._two_amdgpu(root)
            proc = root / "proc"
            _write_fdinfo(proc, 4242, "7", "0000:03:00.0", vram_kib=1000,
                          gtt_kib=0, total_kib=0, engine_ns=0)
            _write_fdinfo(proc, 4242, "8", "0000:04:00.0", vram_kib=1000,
                          gtt_kib=5000, total_kib=2000, engine_ns=0)
            meter = measure_score.EnergyMeter(
                "hip", sysfs=root, proc=proc, compute_pids=[4242])
            self.assertEqual(meter.hwmon_dir, hw1)

    def test_meter_from_args_passes_compute_pci(self):
        from types import SimpleNamespace
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            hw0, _hw1 = self._two_amdgpu(root)
            args = SimpleNamespace(backend="hip", energy_hwmon=None, energy_hz=20.0,
                                   compute_pci="0000:03:00.0")
            with mock.patch.object(measure_score, "EnergyMeter",
                                   return_value="meter") as ctor:
                self.assertEqual(measure_score._meter_from_args(args), "meter")
            self.assertEqual(ctor.call_args.kwargs["compute_pci"], "0000:03:00.0")


if __name__ == "__main__":
    unittest.main()
