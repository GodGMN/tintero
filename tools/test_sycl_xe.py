import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.sycl_xe import clients, describe, XeMonitor


class XeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.fds = self.root / "42/fdinfo"
        self.fds.mkdir(parents=True)
        self.pci = "0000:07:00.0"
        self.card = self.root / self.pci
        self.descriptor(3, 5)

    def descriptor(self, fd, client, pci=None, driver="xe"):
        (self.fds / str(fd)).write_text(
            f"drm-driver:\t{driver}\ndrm-client-id:\t{client}\ndrm-pdev:\t{pci or self.pci}\n"
            "drm-total-vram0:\t1 GiB\ndrm-resident-vram0:\t1000 MiB\n")

    def monitor(self):
        return XeMonitor(42, proc=self.root, devices=self.root)

    def test_clients(self):
        self.descriptor(4, 5)
        self.descriptor(5, 6)
        self.descriptor(6, 9, "0000:08:00.0", "other")
        self.descriptor(7, 7, "../other")
        (self.fds / "8").write_text("pos:\t0\n")
        self.assertEqual(set(clients(self.fds)), {(self.pci, 5), (self.pci, 6)})

    def test_multiple_cards(self):
        self.descriptor(4, 6, "0000:08:00.0")
        with self.monitor() as monitor:
            pass
        self.assertIn("found 2", json.loads(monitor.report([0, 1]))["unavailable"])

    def test_card_sample(self):
        self.descriptor(4, 5)
        hwmon = self.card / "hwmon/hwmon8"
        hwmon.mkdir(parents=True)
        for key, value in {"name": "xe", "energy2_label": "card", "energy2_input": "123",
                           "temp4_label": "pkg", "temp4_input": "62000", "temp6_label": "vram",
                           "temp6_input": "65500"}.items():
            (hwmon / key).write_text(value)
        freq = self.card / "tile0/gt0/freq0"
        (freq / "throttle").mkdir(parents=True)
        (freq / "act_freq").write_text("2010")
        (freq / "throttle/reasons").write_text("pl2\n")
        monitor = self.monitor()
        with patch.object(monitor.stop, "wait", side_effect=lambda delay: monitor.stop.set()):
            monitor._run()
        self.assertIsNone(monitor.error)
        self.assertEqual(monitor.samples[0][2:], (123, 2010, "pl2", 62, 65.5, 1024000, 24576))
        self.assertIn("unavailable", json.loads(monitor.report([0, 10**18])))

    def test_decode_interval_and_counter_reset(self):
        def sample(t, energy, freq=900):
            return (t, t + 10, energy, freq, "pl2", 64, 65, 123, 0)
        data = [sample(0, 1), sample(10**9, 2, 2000), sample(2 * 10**9, 70000002, 2100),
                sample(3 * 10**9, 0)]
        result = describe(data, [50, 3 * 10**9 + 1])
        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["card_w"], 70)
        self.assertEqual(result["sampled_tokens"], 0)
        self.assertNotIn("card_mj_per_token", result)
        self.assertEqual(result["median_mhz"], 2050)
        self.assertEqual(result["throttle"], {"pl2": 2})
        reset = describe(data, [50, 2 * 10**9, 4 * 10**9])
        self.assertNotIn("card_w", reset)
        self.assertNotIn("card_mj_per_token", reset)
        self.assertEqual(reset["sampled_tokens"], 1)

    def test_energy_counts_only_deliveries_inside_the_counter_interval(self):
        samples = [(t, t + 10, energy, 2000, "pl2", 64, 65, 123, 0)
                   for t, energy in ((100, 1000), (500000100, 35001000))]
        arrivals = [50, 100, 100, 101, 250000100, 500000100, 500000100, 500000200]
        result = describe(samples, arrivals)
        self.assertEqual(result["card_w"], 70)
        self.assertEqual(result["sampled_tokens"], 4)
        self.assertEqual(result["sampled_tok_s"], 8)
        self.assertEqual(result["card_mj_per_token"], 8750)


if __name__ == "__main__":
    unittest.main()
