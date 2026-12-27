from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from serve import doctor
from serve.memory.replay import doctor_pools, from_doctor, main

MIB = 1 << 20


def report(status="limited", hard=8, host=12, available=8):
    def size(n):
        return None if n is None else n * MIB
    limits = dict(status=status, host_available_bytes=size(host), max_headroom_bytes=size(hard),
                  high_headroom_bytes=0, available_bytes=size(available))
    return dict(tool="tintero-doctor", mode="probe_only", schema_version=doctor.SCHEMA_VERSION,
                hardware={"memory": {"ram_available_gib": 1.0, "cgroup_v2": limits},
                          "gpus": [{"index": 0, "vram_free_mib": 9999}]},
                environment={}, build={}, gguf={}, engine_config={}, benchmark={},
                engine_diagnostics={}, availability={})


def offers():
    return dict(profile="fixture", age_ns=0, quality="evaluated", offers=[
        dict(name="original", steady={"ram": 4 * MIB}, staging={}, expected_us=200, error_us=5),
        dict(name="example", steady={"ram": 6 * MIB}, staging={"ram": 2 * MIB},
             expected_us=150, error_us=5),
    ])


class DoctorReplayTest(unittest.TestCase):
    def test_exact_complete_ram_only(self):
        with mock.patch.object(doctor, "probe_hardware", side_effect=AssertionError):
            self.assertEqual(doctor_pools(report()), {"ram": 8 * MIB})
            self.assertEqual(doctor_pools(report(hard=20, available=12)), {"ram": 12 * MIB})
            self.assertEqual(doctor_pools(report("no_visible_limit", None, 2, 2)), {"ram": 2 * MIB})
        # An integrated GPU's free bytes may already be included in RAM.
        spec = offers()
        spec["offers"][1]["steady"]["gpu/0"] = 1
        d = from_doctor(report(), spec)["decision"]
        self.assertIn("unknown:gpu/0", d["rejected"]["example"])

    def test_no_admission_from_partial_unknown_or_exhausted(self):
        plain = report()
        del plain["hardware"]["memory"]["cgroup_v2"]
        for data in (plain, report("partial"), report("unavailable", None, 8, None),
                     report("unsupported", None, 8, None), report(host=None, available=None)):
            d = from_doctor(data, offers())["decision"]
            self.assertFalse(d["admitted"])
            self.assertIn("unknown:ram", d["rejected"]["original"])
        d = from_doctor(report(hard=0, available=0), offers())["decision"]
        self.assertIn("short:ram", d["rejected"]["original"])

    def test_invalid_facts_or_offers(self):
        for data in (report(available=9), report(hard=None), report("no_visible_limit"),
                     dict(report(), mode="attach"), dict(report(), schema_version=True),
                     dict(report(), tool="other")):
            with self.assertRaises(ValueError):
                doctor_pools(data)
        data = report()
        data["hardware"]["memory"]["cgroup_v2"]["max_headroom_bytes"] = False
        with self.assertRaises(ValueError):
            doctor_pools(data)
        override = dict(offers(), available={"ram": 100 * MIB})
        no_ram = offers()
        no_ram["offers"][0]["steady"] = {"gpu/0": 1}
        for bad in (override, no_ram, dict(offers(), command="unused")):
            with self.assertRaises(ValueError):
                from_doctor(report(), bad)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def file(self, name, data):
        path = self.root / name
        path.write_text(data if isinstance(data, str) else json.dumps(data), encoding="utf-8")
        return str(path)

    def run_cli(self, *args, error=False):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            if error:
                with self.assertRaises(SystemExit) as exc:
                    main(args)
                self.assertEqual(exc.exception.code, 2)
                self.assertEqual(out.getvalue(), "")
                self.assertNotIn("private-fixture", err.getvalue())
                return
            main(args)
        self.assertEqual(err.getvalue(), "")
        return out.getvalue()

    def test_cli_round_trip_and_tighter_budget(self):
        result = self.run_cli("from-doctor", self.file("report", report()), self.file("offers", offers()))
        path = self.file("trace", result)
        self.assertEqual(result, self.run_cli("check", path))
        self.assertEqual(result, self.run_cli("check", path, "--limit-mib", "ram", "99"))
        self.assertNotIn("vram_free_mib", result)
        self.assertEqual(json.loads(result)["decision"]["selected"], "example")
        for cap, admitted in (("4", True), ("0", False)):
            d = json.loads(self.run_cli("check", path, "--limit-mib", "ram", cap))["decision"]
            self.assertEqual(d["selected"], "original")
            self.assertIs(d["admitted"], admitted)
        self.assertEqual(Path(path).read_text(encoding="utf-8"), result)

    def test_refuse_mismatches_before_simulating(self):
        data = from_doctor(report(), offers())
        data["decision"]["selected"] = "original"
        self.run_cli("check", self.file("bad", data), "--limit-mib", "ram", "4", error=True)
        data = from_doctor(report(), offers())
        data["decision"]["admitted"] = 1
        self.run_cli("check", self.file("bad", data), error=True)
        path = self.file("valid", from_doctor(report(), offers()))
        for args in (("ram", "-1"), ("gpu/0", "1"), ("ram", "4", "--limit-mib", "ram", "3")):
            self.run_cli("check", path, "--limit-mib", *args, error=True)

    def test_reject_ambiguous_json_and_unknown_commands(self):
        data = json.dumps(from_doctor(report(), offers()))
        for bad in (data.replace('"ram":', '"ram": 1, "ram":', 1),
                    data.replace('"age_ns": 0', '"age_ns": NaN'),
                    data.replace('"profile":', '"command": "private-fixture", "profile":'),
                    "private-fixture", " " * ((4 << 20) + 1)):
            self.run_cli("check", self.file("invalid", bad), error=True)
