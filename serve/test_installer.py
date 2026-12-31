"""Offline installer tests. Run with python -m unittest serve.test_installer."""

import hashlib
import io
import json
import os
import socket
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from installer import artifacts, planner, setup
from installer.__main__ import arguments, main


def machine(arch="89", vram=24, ram=32, system="Linux"):
    gpu = {
        "index": 0,
        "name": "fixture",
        "vendor": "amd" if arch.startswith("gfx") else "nvidia",
        "arch": arch,
        "vram_total_mib": vram * 1024,
        "vram_free_mib": max(0, vram * 1024 - 512),
    }
    return {
        "system": system,
        "machine": "x86_64",
        "cpu": "test",
        "driver": "580.90",
        "gpus": [gpu],
        "ram": ram,
        "available": ram - 6,
        "disk": 100 * planner.GIB,
    }


class InstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.addCleanup(os.chdir, Path.cwd())
        self.root = Path(tmp.name)
        os.chdir(tmp.name)
        disk = patch.object(planner.shutil, "disk_usage")
        disk.start().return_value.free = 100 * planner.GIB
        self.addCleanup(disk.stop)
        verified = patch.object(artifacts, "VERIFIED", self.root / "verified.json")
        verified.start()
        self.addCleanup(verified.stop)
        quiet = patch("sys.stdout", new_callable=io.StringIO)
        quiet.start()
        self.addCleanup(quiet.stop)
        for obj, attr, value in [(planner, "runtime_present", True), (planner, "build_errors", [])]:
            mock = patch.object(obj, attr, return_value=value)
            mock.start()
            self.addCleanup(mock.stop)

    def test_profiles(self):
        for arch, vram, ram, model, expected in [
            ("89", 12, 32, "inkling", "cuda-12gb-tiered"),
            ("86", 24, 32, "inkling", "cuda-24gb-fp4"),
            ("90", 80, 128, "inkling", "cuda-80gb"),
            ("121", 0, 120, "inkling", "dgx-spark-quality"),
            ("gfx1100", 24, 32, "inkling", "ik2-mini-gfx1100"),
            ("gfx1201", 32, 64, "inkling", "ik2-mini-gfx1201"),
            ("89", 12, 32, "qwen4", "native-iq3-xxs"),
            ("120", 32, 64, "qwen4", "native-q4-k-s"),
        ]:
            with self.subTest(expected):
                p = planner.plan(machine(arch, vram, ram), arguments(["--model", model]))
                self.assertEqual(p["errors"], [])
                self.assertEqual(p["profile"], expected)
                self.assertGreater(p["download_bytes"], 16 * planner.GIB)
                self.assertEqual(planner.preset(expected)["backend"], p["backend"])

    def test_blockers(self):
        unknown = machine()
        unknown["gpus"][0]["arch"] = None
        for hw in [
            unknown,
            machine("gfx90c", 4),
            machine("61"),
            machine("89", 12, 16),
            dict(machine(), disk=100),
            dict(machine(), gpus=[]),
            dict(machine(), driver=None),
        ]:
            self.assertTrue(planner.plan(hw, arguments([]))["errors"])
        self.assertTrue(planner.plan(machine("gfx1100"), arguments(["--model", "qwen4"]))["errors"])

    def test_cuda_architectures_and_driver_fallback(self):
        with patch.object(planner, "output", return_value="0, 8.9\n1, 12.0\n"):
            self.assertEqual(planner.architectures("nvidia"), {0: "89", 1: "120"})
        old = dict(machine(system="Windows"), driver="560.40")
        result = planner.plan(old, arguments([]))
        self.assertIsNone(result["asset"])
        self.assertTrue(result["warnings"])

    def test_dry_run_does_not_create_environment(self):
        with (
            patch("installer.__main__.inventory", return_value=machine()),
            patch("installer.__main__.install") as install,
            patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            self.assertEqual(main(["--dry-run", "--build"]), 0)
            self.assertIn("-DCMAKE_CUDA_ARCHITECTURES=89-real", out.getvalue())
            install.assert_not_called()

    def test_low_ram_r9700_and_busy_gpu(self):
        hw = dict(machine("gfx1201", 32), ram=5.69, available=3.6)
        opts = arguments(["--models-dir", str(self.root)])
        self.assertFalse(planner.plan(hw, opts)["errors"])
        hw["gpus"][0]["vram_free_mib"] = 11000
        p = planner.plan(hw, opts)
        self.assertEqual(p["profile"], "ik2-mini-gfx1201")
        self.assertEqual(p["models_dir"], str(self.root))
        self.assertIn("free VRAM", p["errors"][0])

    def test_device_and_memory_pressure(self):
        hw = machine()
        hw["gpus"][0]["vram_free_mib"] = 1024
        hw["gpus"].append(dict(machine("86")["gpus"][0], index=1))
        self.assertEqual(planner.plan(hw, arguments([]))["gpu"], 1)
        self.assertTrue(planner.plan(hw, arguments(["--gpu", "0"]))["errors"])

    def test_unpublished_version_requires_source_build(self):
        with patch.object(planner, "RELEASE", "unmatched-test-release"):
            for hw in [machine(), machine(system="Windows"), machine("gfx1100")]:
                self.assertIsNone(planner.plan(hw, arguments([]))["asset"])

    @patch.object(planner, "RELEASE", (planner.ROOT / "VERSION").read_text().strip())
    def test_release_or_build(self):
        for hw, asset in [
            (machine(system="Windows"), "windows-x86_64-cuda.zip"),
            (machine(), "linux-x86_64-cuda.tar.gz"),
            (machine("gfx1100"), "linux-x86_64-hip-gfx1100.tar.gz"),
            (machine("75"), None),
            (machine("gfx1201", 32), None),
        ]:
            self.assertEqual(planner.plan(hw, arguments([]))["asset"], asset)
        for hw, flag in [
            (machine(), "-DCMAKE_CUDA_ARCHITECTURES=89-real"),
            (machine("gfx1201", 32), "-DCMAKE_HIP_ARCHITECTURES=gfx1201"),
        ]:
            p = planner.plan(hw, arguments(["--build", "--no-model"]))
            self.assertIsNone(p["asset"])
            self.assertEqual(p["download_bytes"], 0)
            self.assertIn(flag, setup.cmake_commands(p)[0])

    def test_check_and_incompatible_auto_do_not_install(self):
        with (
            patch("installer.__main__.inventory", return_value=machine("gfx90c", 4)),
            patch("installer.__main__.install") as install,
            patch("sys.stdout", new_callable=io.StringIO) as out,
        ):
            self.assertEqual(main(["--json"]), 2)
            self.assertTrue(json.loads(out.getvalue())["errors"])
            self.assertEqual(main(["--auto"]), 2)
            install.assert_not_called()

    def test_shards(self):
        for key in ("iq3", "q4"):
            shards = list(artifacts.files(key))
            self.assertEqual(len(shards), 2)
            self.assertIn("00002-of-00002", shards[1][0].name)
            self.assertIn("/ngram/", shards[1][1])
        self.assertEqual(len(list(artifacts.files("inkling", "dgx-spark-quality"))), 2)

    def test_download_resume_and_integrity(self):
        path = self.root / "example.gguf"
        part = path.with_suffix(".gguf.part")
        part.write_bytes(b"abc")
        data = io.BytesIO(b"def")
        data.status = 206
        data.headers = {"Content-Range": "bytes 3-5/6"}
        digest = hashlib.sha256(b"abcdef").hexdigest()
        with patch("urllib.request.urlopen", return_value=data) as get:
            events = []
            artifacts.fetch(path, "https://example.org", 6, digest, lambda *args: events.append(args))
            progress = events[1][1]
            self.assertEqual((progress["done"], progress["total"]), (6, 6))
            self.assertGreater(progress["speed"], 0)
            self.assertEqual(events[-1], ("Verifying example.gguf",))
            self.assertEqual(get.call_args.args[0].get_header("Range"), "bytes=3-")
            with patch.object(artifacts, "sha256", side_effect=AssertionError("rehashed")):
                artifacts.fetch(path, "https://example.org", 6, digest)
            self.assertEqual(get.call_count, 1)
            path.write_bytes(b"abcxyz")
            os.utime(path, ns=(1, 1))
            with self.assertRaises(RuntimeError):
                artifacts.fetch(path, "https://example.org", 6, digest)
            path.write_bytes(b"abcdef")
            with self.assertRaises(RuntimeError):
                artifacts.fetch(path, "https://example.org", 6, "bad")
            self.assertEqual(path.read_bytes(), b"abcdef")

    def test_corrupt_download_is_never_installed(self):
        data = io.BytesIO(b"bad")
        data.status = 200
        path = self.root / "example.gguf"
        with patch("urllib.request.urlopen", return_value=data), self.assertRaises(RuntimeError):
            artifacts.fetch(path, "https://example.org", 3, "unexpected")
        self.assertFalse(path.exists())
        self.assertFalse(path.with_suffix(".gguf.part").exists())

    def test_zip_only_installs_engine_and_dll(self):
        archive = self.root / "windows.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            bundle.writestr("release/build/tintero.exe", b"exe")
            bundle.writestr("release/build/cudart.dll", b"dll")
            bundle.writestr("../outside", b"bad")
        exe = artifacts.unpack(archive, self.root / "bin")
        self.assertEqual(exe.read_bytes(), b"exe")
        self.assertTrue(exe.with_name("cudart.dll").is_file())
        self.assertFalse((self.root / "outside").exists())

    @unittest.skipIf(os.name == "nt", "Windows does not use SO_REUSEADDR for the server")
    def test_restart_port_after_server_closes_connection(self):
        with socket.socket() as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            addr = listener.getsockname()
            with self.assertRaises(OSError):
                setup.check_port(addr[1])
            with socket.create_connection(addr, timeout=3) as client:
                connection, _ = listener.accept()
                connection.close()
                self.assertEqual(client.recv(1), b"")
        setup.check_port(addr[1])

    def test_install_validate_and_preserve_profile_on_failure(self):
        opts = arguments(["--no-start", "--model", "qwen4"])
        opts.port = setup.doctor._free_loopback_port()
        plan = planner.plan(machine(), opts)
        config = self.root / "config.json"
        with (
            patch.multiple(setup, ROOT=self.root, HOME=self.root, CONFIG=config),
            patch.object(setup, "run"),
            patch.object(setup, "engine", return_value=self.root / "engine"),
            patch.object(setup, "fetch") as fetch,
            patch.object(setup, "server") as server,
            patch.object(setup.doctor, "_wait_server_ready"),
            patch.object(setup.doctor, "TinteroClient") as client,
        ):
            response = {"stream_error": False, "delta_chunks": 1}
            client.return_value.stream_chat.return_value = response
            self.assertEqual(setup.install(plan, opts), 0)
            self.assertEqual(fetch.call_count, 2)
            saved = config.read_text()
            self.assertIn("Qwen4-35B-A3B-GSQ-RCO-Q4_K_S-00001-of-00002.gguf", saved)
            response["stream_error"] = True
            plan["gpu"] = 1
            with self.assertRaises(RuntimeError):
                setup.install(plan, opts)
            self.assertEqual(config.read_text(), saved)
            self.assertEqual(server.call_count, 2)
