"""Exercise the diagnostic archive without a Mac, a download or privileged writes."""
from argparse import Namespace
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qwen4_metal_testkit as kit


class MetalKitTest(unittest.TestCase):
    def test_memory_samples(self):
        samples = """Mach Virtual Memory Statistics: (page size of 16384 bytes)
Pages wired down:   810645.
vm.swapusage: total = 1024,00M  used = 3,50M  free = 1020,50M
System-wide memory free percentage: 69%
Pages wired down:   804297.
vm.swapusage: total = 3072,00M  used = 2709,69M  free = 362,31M
System-wide memory free percentage: 8%
vm.swapusage: total = 3072.00M  used = 2669.69M  free = 402.31M
System-wide memory free percentage: 9%"""
        self.assertEqual(kit.memory_summary(samples), dict(
            swap_start_mib=3.5, swap_peak_mib=2709.69, swap_last_mib=2669.69, min_free_percent=8,
            peak_wired_mib=12666.33))
        self.assertEqual(kit.memory_summary("sysctl failed"), {})

    def test_diagnostic_runs(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        os.chdir(tmp.name)
        for quant, cpu_moe, quick, mode in (
                ("iq2", False, False, "iq2"), ("iq2", True, True, "iq2-mmap"),
                ("iq3-mmap", False, True, "iq3-mmap"), ("iq3-mmap", True, True, "iq3-mmap")):
            with self.subTest(mode=mode, cpu_moe=cpu_moe), patch.object(kit, "subprocess") as process, \
                    patch.object(kit, "download") as download, patch.object(kit, "benchmark") as benchmark:
                kit.run(Namespace(quant=quant, quick=quick, cpu_moe=cpu_moe, wired_13=False))
                self.assertFalse(any(c.args[0][0] == "sudo" for c in process.run.call_args_list))
                cmd, cases, out = benchmark.call_args.args
                self.assertTrue(out.name.startswith(f"metal-{mode}-"))
                self.assertEqual(cmd.count("--cpu-moe"), int(cpu_moe or quant == "iq3-mmap"))
                self.assertEqual(benchmark.call_args.kwargs["reference"],
                                 kit.IQ2_REFERENCE if quant == "iq2" else None)
                expected = [(5, 8), (512, 64), (512, 64)]
                if not quick:
                    expected.extend([(2048, 64), (2048, 64), (8192, 0), (8192, 0)])
                self.assertEqual([(len(ids), n) for _, ids, n in cases], expected)
                download.assert_called_once_with(quant, Path(cmd[cmd.index("--model") + 1]))
                with tarfile.open(out.with_suffix(".tar.gz")) as archive:
                    log = archive.extractfile(f"{out.name}/system.log").read().decode()
                    self.assertIn(json.dumps(cmd[2:]), log)
                    self.assertIn(f"{out.name}/memory.json", archive.getnames())

    def test_restore_after_failure(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kit, "subprocess") as process:
            process.check_output.side_effect = [b"0", b"0"]
            with self.assertRaisesRegex(RuntimeError, "engine failed"), kit.wired_limit(Path(tmp), True):
                raise RuntimeError("engine failed")
            writes = [c.args[0][-1] for c in process.run.call_args_list if c.args[0][0] == "sudo"]
            self.assertEqual(writes, ["iogpu.wired_limit_mb=13312", "iogpu.wired_limit_mb=0"])
            self.assertIn("after restore: 0", (Path(tmp) / "system.log").read_text())

    def test_restore_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(kit, "subprocess") as process:
            process.check_output.side_effect = [b"0", b"13312"]
            with self.assertRaisesRegex(RuntimeError, "after restore, got 13312"):
                with kit.wired_limit(Path(tmp), True):
                    pass


if __name__ == "__main__":
    unittest.main()
