"""Unit tests for tools/systemone/measure_score.py energy sensor selection (fake sysfs, no GPU)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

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


if __name__ == "__main__":
    unittest.main()
