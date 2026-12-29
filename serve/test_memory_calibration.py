from __future__ import annotations

import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from serve.memory import calibration as c, hip_facts
from serve.memory.hip_facts import Card, Port, Snapshot
from serve.memory.mini import Bandwidth, Workload, editing
from serve.memory.policy import Admission, replay, trace
from serve.test_memory_cli import report

PCI = "0000:03:00.0"
CARD = Card(PCI, "1002:7551", "amdgpu", "gfx1201", 32 << 30, 30 << 30,
            250000000, (Port(PCI, 32000, 16, 32000, 16),), True)
HOST = Snapshot(1, "Linux test x86_64", "cpu", 24, 30 << 30, 21 << 30, (CARD,))

DEVICE = {"ROCR_VISIBLE_DEVICES": "GPU-1234567890abcdef"}
LINK = {"version": 2, "pci": PCI, "arch": "gfx1201", "runtime": 715,
        "active": [[PCI, 32000, 16]],
        "bytes": 64 << 20, "h2d_ns": [3000000]*12, "d2h_ns": [2700000]*12}


class LinkTest(unittest.TestCase):
    def test_idle_only_before_ready(self):
        idle = [[PCI, 2500, 16]]
        slow = replace(CARD, path=(replace(CARD.path[0], mt_s=2500),))
        c.route(slow, LINK, idle, ready=False)
        c.route(CARD, LINK, idle, ready=True)
        with self.assertRaisesRegex(c.Unavailable, "link_changed"):
            c.route(slow, LINK, idle, ready=True)
        with self.assertRaisesRegex(c.Unavailable, "route_changed"):
            c.route(slow, {**LINK, "active": idle}, idle, ready=True)
        for update in ({"mt_s": 16000}, {"pci": "0000:01:00.0"}, {"width": 8}, {"max_mt_s": 16000}):
            unknown = replace(CARD, path=(replace(CARD.path[0], **update),))
            with self.assertRaises(c.Unavailable):
                c.route(unknown, LINK, idle, ready=False)

    def test_impossible_port_readings(self):
        idle = [[PCI, 2500, 16]]
        for update in ({"max_width": 8}, {"width": -1}, {"max_mt_s": 16000}, {"mt_s": None}):
            card = replace(CARD, path=(replace(CARD.path[0], **update),))
            with self.subTest(update=update), patch.object(Path, "read_text", return_value="1234567890abcdef\n"):
                with self.assertRaisesRegex(c.Unavailable, "incomplete_pcie"):
                    c.visible_card(replace(HOST, cards=(card,)), DEVICE)
                with self.assertRaisesRegex(c.Unavailable, "route_changed"):
                    c.route(card, LINK, idle, ready=False)

    def test_bad_link_records_are_rejected(self):
        for port in ([], [PCI, 32000], [PCI, 32000.0, 16], [PCI, 24000, 16], [PCI, 32000, True]):
            with self.subTest(port=port), self.assertRaises(c.Unavailable):
                c.route(CARD, {**LINK, "active": [port]}, LINK["active"], ready=False)
        for bad in (None, {}, {**LINK, "pci": 0}, {**LINK, "arch": []}, {**LINK, "extra": 1}):
            with self.assertRaises(c.Unavailable):
                c.bandwidth(bad, CARD)

    def test_single_delayed_transfer(self):
        slow = {**LINK, "h2d_ns": [3000000]*11 + [20000000]}
        self.assertEqual(c.bandwidth(slow, CARD), c.bandwidth(LINK, CARD))
        slow["h2d_ns"][0] = 4500001
        with self.assertRaisesRegex(c.Unavailable, "unstable_link"):
            c.bandwidth(slow, CARD)

    def test_bandwidth(self):
        self.assertEqual(c.bandwidth(LINK, CARD), Bandwidth(22369, 24855))
        for key, value in (("version", 1), ("runtime", 0), ("pci", "0000:02:00.0"), ("arch", "gfx1151"),
                           ("bytes", 64), ("h2d_ns", [1]), ("d2h_ns", [1]*10+[1000]*2),
                           ("h2d_ns", [0]*12), ("d2h_ns", [-1]*12)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                c.bandwidth({**LINK, key: value}, CARD)

    def test_visible_by_identity(self):
        with patch.object(Path, "read_text", return_value="1234567890abcdef\n"):
            self.assertEqual(c.visible_card(HOST, DEVICE), CARD)
            for extra in ({"HIP_VISIBLE_DEVICES": "0"}, {"HSA_OVERRIDE_GFX_VERSION": "12.0.1"},
                          {"LD_AUDIT": "audit.so"}, {"LD_LIBRARY_PATH": "/some/runtime"},
                          {"ROCR_VISIBLE_DEVICES": "GPU-0123456789abcdef"}, {"ROCR_VISIBLE_DEVICES": "0,1"}):
                with self.assertRaises(c.Unavailable):
                    c.visible_card(HOST, {**DEVICE, **extra})
            for cards in ((CARD, CARD), (), (replace(CARD, available=None),),
                          (replace(CARD, path=()),), (replace(CARD, arch="gfx1100"),)):
                with self.assertRaises(c.Unavailable):
                    c.visible_card(replace(HOST, cards=cards), DEVICE)

    @unittest.skipUnless(os.name == "posix", "private files require POSIX")
    def test_private_artifact_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "record"
            file.write_bytes(b"012345")
            file.chmod(0o600)
            self.assertEqual(c.private_file(file, 6), b"012345")
            with self.assertRaises(ValueError):
                c.private_file(file, 5)
            alias = file.with_name("alias")
            alias.symlink_to(file)
            with self.assertRaises(OSError):
                c.private_file(alias, 6)
            alias.unlink()
            os.link(file, alias)
            with self.assertRaises(c.Unavailable):
                c.load_record(alias)
            alias.unlink()
            file.chmod(0o644)
            with self.assertRaises(c.Unavailable):
                c.private_file(file, 6)
            before = c._artifact(file)
            file.write_bytes(b"replacement")
            self.assertNotEqual(before["stamp"], c._artifact(file)["stamp"])

    @unittest.skipUnless(os.name == "posix", "private files require POSIX")
    def test_reject_ambiguous_or_unreadable_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "record"
            for data in (b'{"v":1,"v":2}', b'{"a":NaN}', b'{}'*8200, b'[', b'[]', b'\xff', b'['*2000):
                path.write_bytes(data)
                path.chmod(0o600)
                with self.assertRaises(c.Unavailable):
                    c.load_record(path)
            path.unlink()
            os.mkfifo(path, 0o600)
            with self.assertRaises(c.Unavailable):
                c.load_record(path)

    def test_bound_and_expiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            model = Path(tmp) / "model"
            model.write_bytes(b"123")
            binary = model.with_name("engine")
            binary.write_bytes(b"456")
            grant = {"version": 1, "platform": "abc", "measured_ns": 1, "link": LINK, "idle": LINK["active"],
                     "runtime": c._stat(binary.stat()), "probe": c._artifact(binary),
                     "model": c._artifact(model), "engine": c._artifact(binary)}
            with patch.object(c, "RUNTIME", binary), patch.object(c, "MODEL_BYTES", 3), \
                 patch.object(c, "MODEL_SHA", grant["model"]["sha256"]), \
                 patch.object(c, "visible_card", return_value=CARD), patch.object(c, "_platform", return_value="abc"):
                self.assertEqual(c.validate(grant, HOST, DEVICE, binary, model).card, CARD)
                for bad in ({"platform": "abc2"}, {"version": True}, {"measured_ns": 2},
                            {"probe": {}}, {"idle": [[]]}, {"engine": 0}, {"link": None},
                            {"extra": 3}, {"link": {**LINK, "runtime": False}}):
                    with self.assertRaises(c.Unavailable):
                        c.validate({**grant, **bad}, HOST, DEVICE, binary, model)
                with self.assertRaisesRegex(c.Unavailable, "expired"):
                    c.validate(grant, replace(HOST, sampled_ns=1+c.VALID_NS), DEVICE, binary, model)
                with self.assertRaisesRegex(c.Unavailable, "engine_changed"):
                    c.validate(grant, HOST, DEVICE, model, model)
                with self.assertRaisesRegex(c.Unavailable, "model_changed"):
                    c.validate(grant, HOST, DEVICE, binary, binary)
                binary.write_bytes(b"replacement")
                with self.assertRaisesRegex(c.Unavailable, "runtime_changed"):
                    c.validate(grant, HOST, DEVICE, binary, model)

    def test_platform_binds_visible_identity_and_all_bridges(self):
        with patch.object(Path, "read_text", return_value="same-boot"), \
             patch.object(Path, "stat", return_value=Path(__file__).stat()):
            a = c._platform(HOST, CARD, DEVICE)
            self.assertNotEqual(a, c._platform(HOST, CARD, {"ROCR_VISIBLE_DEVICES": "GPU-0000000000000000"}))
            root = Port("0000:01:00.0", 32000, 8, 32000, 16)
            two = replace(CARD, path=(*CARD.path, root))
            self.assertNotEqual(a, c._platform(HOST, two, DEVICE))
            active = [*LINK["active"], [root.pci, 32000, 8]]
            idle = [*LINK["active"], [root.pci, 2500, 8]]
            c.route(two, {**LINK, "active": active}, idle, ready=True)
            with self.assertRaises(c.Unavailable):
                c.route(replace(two, path=(*CARD.path, replace(root, width=4))),
                        {**LINK, "active": active}, idle, ready=True)

    @unittest.skipUnless(os.name == "posix", "POSIX mappings")
    def test_process_has_exactly_the_expected_hip_mapping(self):
        st = Path(__file__).stat()
        grant = {"engine": {"stamp": c._stat(st)}, "runtime": c._stat(st)}
        line = f"1-2 r-xp 0 {os.major(st.st_dev):x}:{os.minor(st.st_dev):x} {st.st_ino} /libamdhip64.so.7\n"
        with patch.object(Path, "stat", side_effect=FileNotFoundError), \
             self.assertRaisesRegex(c.Unavailable, "process_unavailable"):
            c.verify_process(1, grant)
        with patch.object(Path, "stat", return_value=st):
            with patch.object(Path, "open", return_value=io.StringIO(line * 3)):
                c.verify_process(1, grant)
                with self.assertRaisesRegex(c.Unavailable, "runtime_changed"):
                    c.verify_process(1, {**grant, "runtime": [0]*5})
                with self.assertRaisesRegex(c.Unavailable, "executable_changed"):
                    c.verify_process(1, {**grant, "engine": {"stamp": [0]*5}})
            for maps in ("", line + line.replace(f" {st.st_ino} ", " 0 ")):
                with patch.object(Path, "open", return_value=io.StringIO(maps)), \
                     self.assertRaisesRegex(c.Unavailable, "runtime_changed"):
                    c.verify_process(1, grant)


@unittest.skipUnless(sys.platform.startswith("linux"), "Linux calibration")
class LiveFactsTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.device = self.root / "sys/devices/pci0000:00/0000:00:01.0" / PCI
        self.node = self.root / "sys/class/kfd/kfd/topology/nodes/1/properties"
        for path, data in (
            (self.root / "proc/cpuinfo", "model name : AMD test\n"),
            (self.node, "drm_render_minor 129\nvendor_id 4098\ngfx_target_version 120001\nsimd_count 32\n"),
            (self.device / "vendor", "0x1002"), (self.device / "device", "0x7551"),
            (self.device / "mem_info_vram_total", str(32 << 30)),
            (self.device / "mem_info_vram_used", str(2 << 30)),
            (self.device / "hwmon/hwmon0/power1_cap", "250000000"),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(data)
        for hop in (self.device, self.device.parent):
            for mode in ("max", "current"):
                (hop / (mode + "_link_speed")).write_text("32.0 GT/s PCIe")
                (hop / (mode + "_link_width")).write_text("16")
        render = self.root / "sys/class/drm/renderD129"
        render.mkdir(parents=True)
        (render / "device").symlink_to(self.device)
        (self.root / "amdgpu").mkdir()
        (self.device / "driver").symlink_to(self.root / "amdgpu")

    def snapshot(self, status="limited", hard=8, available=8):
        memory = report(status=status, hard=hard, available=available)["hardware"]["memory"]
        with patch.object(hip_facts, "probe_memory", return_value=memory) as probe:
            value = hip_facts.inventory(root=self.root)
            probe.assert_called_once_with(memory_limits=True)
            return value

    def test_exact_pools_and_bridge_order(self):
        sample = self.snapshot()
        self.assertEqual(len(sample.cards), 1)
        self.assertEqual(sample.available(), {"ram": 8 << 20, CARD.resource: 30 << 30})
        self.assertEqual(sample.cards[0].path, CARD.path + (Port("0000:00:01.0", 32000, 16, 32000, 16),))
        self.assertEqual(sample.cards[0].power_limit_uw, 250000000)
        self.assertEqual(self.snapshot(hard=0, available=0).available()["ram"], 0)
        self.assertNotIn("ram", self.snapshot(status="partial", hard=None, available=None).available())

    def test_missing_vram_and_unknown_arch(self):
        (self.device / "mem_info_vram_used").unlink()
        self.assertEqual(self.snapshot().available(), {"ram": 8 << 20})
        self.node.write_text(self.node.read_text().replace("120001", "110000"))
        self.assertFalse(self.snapshot().cards)

    def test_missing_bridge_field_disables_calibration(self):
        (self.device.parent / "max_link_speed").unlink()
        sample = self.snapshot()
        with patch.object(Path, "read_text", return_value=DEVICE["ROCR_VISIBLE_DEVICES"][4:]), \
                self.assertRaisesRegex(c.Unavailable, "incomplete_pcie"):
            c.visible_card(replace(sample, system=HOST.system), DEVICE)

    def test_explicit_calibration_command(self):
        path = self.root / "grant"
        args = ["--model", "file", "--engine", "bin", "--probe", "tool", "--output", str(path)]
        with patch.object(c, "calibrate", return_value={"example": 1}) as run:
            c.main(args)
            self.assertEqual(json.loads(path.read_bytes()), {"example": 1})
            self.assertFalse(path.stat().st_mode & 0o077)
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                c.main(args)
            run.assert_called_once_with(Path("bin"), Path("file"), Path("tool"))

    def test_private_round_trip_to_mini_replay(self):
        model, engine, probe, runtime, output = (self.root / name for name in
                                                ("model", "engine", "probe", "hip", "record"))
        for f in (model, engine, probe, runtime):
            f.write_bytes(f.name.encode())
            f.chmod(0o700)
        args = ["--model", model, "--engine", engine, "--probe", probe, "--output", output]
        with patch.object(c, "RUNTIME", runtime), patch.object(c, "MODEL_BYTES", 5), \
                patch.object(c, "MODEL_SHA", c._artifact(model)["sha256"]), \
                patch.dict(os.environ, {**DEVICE, "PRIVATE_SETTING": "hidden"}, clear=True), \
                patch.object(c, "inventory", return_value=HOST), \
                patch.object(c, "visible_card", return_value=CARD), \
                patch.object(subprocess, "run") as run:
            run.return_value.stdout = json.dumps(LINK).encode()
            c.main(list(map(str, args)))
            self.assertEqual(run.call_args.kwargs["env"], DEVICE)
            self.assertNotIn(str(self.root), output.read_text())
            verified = c.validate(c.load_record(output), HOST, DEVICE, engine, model)
            work = Workload(1, 15360, 32, 12288, 100, 1024)
            offers = editing(work, verified.card.resource, verified.link)
            request = Admission("mini", HOST.available(), offers, 0, "evaluated")
            decision = trace(request)
            self.assertEqual(decision["decision"]["selected"], "points")
            self.assertEqual(replay(json.loads(json.dumps(decision))), decision)
            run.return_value.stdout = b'{"version":2,"version":2}'
            output.unlink()
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                c.main(list(map(str, args)))
            self.assertFalse(output.exists())
            for failure in (subprocess.TimeoutExpired("probe", 60), subprocess.CalledProcessError(1, "probe")):
                run.side_effect = failure
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    c.main(list(map(str, args)))
                self.assertFalse(output.exists())

            def replacement(*args, **kwargs):
                probe.write_bytes(b"replacement")
                return subprocess.CompletedProcess(args, 0, stdout=json.dumps(LINK).encode())

            run.side_effect = replacement
            with self.assertRaisesRegex(c.Unavailable, "file_changed"):
                c.calibrate(engine, model, probe)
