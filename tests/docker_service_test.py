"""GPU-free tests for the multi-container service settings of the Docker image: prepare-config.py and healthcheck.py."""
import http.server
import importlib.util
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import maya_names  # noqa: E402


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, ROOT / "docker" / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


prepare_config = load("prepare_config", "prepare-config.py")
healthcheck = load("healthcheck", "healthcheck.py")

PRESET = {
    "backend": "hip",
    "exe": "build-ik2/tintero",
    "args": ["--model", "models/Inkling-2-Mini-IQ4_NL.gguf", "--max-context", "393216", "--chunk", "1024"],
    "env": {"IK2_KV": "fp8"},
    "tokenizer": "ik2/tokenizer",
}


class ServiceConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.state = Path(tmp.name)

    def apply(self, environ, preset=PRESET):
        cfg = json.loads(json.dumps(preset))
        return prepare_config.apply_service(cfg, environ), cfg

    def test_unset_environment_leaves_the_preset_alone(self):
        changed, cfg = self.apply({})
        self.assertFalse(changed)
        self.assertEqual(cfg, PRESET)

    def test_backend_override_turns_a_cuda_preset_into_a_hip_one(self):
        changed, cfg = self.apply({"TINTERO_BACKEND": "hip"}, {**PRESET, "backend": "cuda"})
        self.assertTrue(changed)
        self.assertEqual(cfg["backend"], "hip")
        self.assertFalse(self.apply({"TINTERO_BACKEND": "hip"})[0])
        _, cfg = self.apply({"TINTERO_BACKEND": "hip"}, {"args": PRESET["args"]})
        self.assertEqual(cfg["backend"], "hip")
        with self.assertRaises(ValueError):
            self.apply({"TINTERO_BACKEND": "opencl"})

    def test_warm_lifecycle_flags_reach_the_config(self):
        changed, cfg = self.apply({"TINTERO_START_UNLOADED": "true", "TINTERO_IDLE_UNLOAD_S": "300"})
        self.assertTrue(changed)
        self.assertIs(cfg["start_unloaded"], True)
        self.assertEqual(cfg["idle_unload_s"], 300.0)

    def test_environment_can_turn_a_preset_start_unloaded_off(self):
        _, cfg = self.apply({"TINTERO_START_UNLOADED": "0"}, {**PRESET, "start_unloaded": True})
        self.assertIs(cfg["start_unloaded"], False)

    def test_bad_lifecycle_values_are_rejected(self):
        for environ in ({"TINTERO_START_UNLOADED": "maybe"}, {"TINTERO_IDLE_UNLOAD_S": "-1"},
                        {"TINTERO_IDLE_UNLOAD_S": "soon"}, {"TINTERO_IDLE_UNLOAD_S": "nan"}):
            with self.subTest(environ=environ), self.assertRaises(ValueError):
                self.apply(environ)

    def test_instances_get_separate_private_directories_on_one_volume(self):
        shared = {"TINTERO_PREFIX_PERSIST_DIR": str(self.state / "prefix"), "TINTERO_PREFIX_PERSIST_MIB": "2048",
                  "TINTERO_SLOT_DISK_DIR": str(self.state / "slots")}
        seen = []
        for instance in ("qwen4", "inkling"):
            _, cfg = self.apply({**shared, "TINTERO_INSTANCE": instance})
            self.assertEqual(cfg["env"]["TINTERO_PREFIX_PERSIST_DIR"], str(self.state / "prefix" / instance))
            self.assertEqual(cfg["env"]["TINTERO_SLOT_DISK_DIR"], str(self.state / "slots" / instance))
            self.assertEqual(cfg["env"]["TINTERO_PREFIX_PERSIST_MIB"], "2048")
            self.assertEqual(cfg["env"]["IK2_KV"], "fp8")
            seen += [cfg["env"]["TINTERO_PREFIX_PERSIST_DIR"], cfg["env"]["TINTERO_SLOT_DISK_DIR"]]
            for directory in seen[-2:]:
                self.assertEqual(stat.S_IMODE(Path(directory).stat().st_mode), 0o700)
        self.assertEqual(len(set(seen)), 4)

    def test_engine_sees_the_directories_under_their_public_names(self):
        _, cfg = self.apply({"TINTERO_PREFIX_PERSIST_DIR": str(self.state / "p"), "TINTERO_PREFIX_PERSIST_MIB": "64",
                             "TINTERO_SLOT_DISK_DIR": str(self.state / "s")})
        engine_env = {}
        maya_names.export_env(engine_env, maya_names.env_in(cfg)["env"])
        self.assertEqual(engine_env["TINTERO_PREFIX_PERSIST_DIR"], str(self.state / "p"))
        self.assertEqual(engine_env["TINTERO_PREFIX_PERSIST_MIB"], "64")
        self.assertEqual(engine_env["TINTERO_SLOT_DISK_DIR"], str(self.state / "s"))

    def test_directory_settings_are_validated(self):
        cases = {
            "relative": {"TINTERO_SLOT_DISK_DIR": "slots"},
            "no budget": {"TINTERO_PREFIX_PERSIST_DIR": str(self.state / "p")},
            "bad budget": {"TINTERO_PREFIX_PERSIST_DIR": str(self.state / "p"), "TINTERO_PREFIX_PERSIST_MIB": "0"},
            "same directory": {"TINTERO_SLOT_DISK_DIR": str(self.state / "x"),
                               "TINTERO_PREFIX_PERSIST_DIR": str(self.state / "x"), "TINTERO_PREFIX_PERSIST_MIB": "1"},
            "nested": {"TINTERO_SLOT_DISK_DIR": str(self.state / "x" / "slots"),
                       "TINTERO_PREFIX_PERSIST_DIR": str(self.state / "x"), "TINTERO_PREFIX_PERSIST_MIB": "1"},
            "instance escape": {"TINTERO_SLOT_DISK_DIR": str(self.state / "s"), "TINTERO_INSTANCE": "../other"},
            "empty-looking instance": {"TINTERO_SLOT_DISK_DIR": str(self.state / "s"), "TINTERO_INSTANCE": ".."},
        }
        for name, environ in cases.items():
            with self.subTest(name), self.assertRaises(ValueError):
                self.apply(environ)

    def test_hip_vision_with_a_cache_per_instance(self):
        environ = {"TINTERO_VISION": "hip", "TINTERO_VISION_CACHE_DIR": str(self.state / "vision"),
                   "TINTERO_VISION_CACHE_MIB": "256", "TINTERO_INSTANCE": "inkling"}
        _, cfg = self.apply(environ)
        self.assertEqual(cfg["vision"], {
            "exe": "vision/tintero-vision-hip", "model": "models/Inkling-2-Mini-IQ4_NL.gguf",
            "mmproj": "models/mmproj-F16.gguf", "threads": 4, "max_tokens": 1024, "gpu": True, "resident": True,
            "cache": {"directory": str(self.state / "vision" / "inkling"), "max_bytes": 256 << 20}})
        self.assertEqual(stat.S_IMODE((self.state / "vision" / "inkling").stat().st_mode), 0o700)

    def test_cpu_vision_keeps_the_presets_own_vision_settings(self):
        preset = {**PRESET, "vision": {"exe": "build-vision/bin/tintero-vision", "model": "models/other.gguf",
                                       "mmproj": "models/qwen4/mmproj-F16.gguf", "threads": 2, "gpu": True}}
        _, cfg = self.apply({"TINTERO_VISION": "cpu"}, preset)
        self.assertEqual(cfg["vision"]["exe"], "vision/tintero-vision-cpu")
        self.assertIs(cfg["vision"]["gpu"], False)
        self.assertEqual((cfg["vision"]["model"], cfg["vision"]["mmproj"], cfg["vision"]["threads"]),
                         ("models/other.gguf", "models/qwen4/mmproj-F16.gguf", 2))

    def test_vision_can_be_switched_off_and_overridden(self):
        _, cfg = self.apply({"TINTERO_VISION": "off"}, {**PRESET, "vision": {"exe": "x"}})
        self.assertNotIn("vision", cfg)
        _, cfg = self.apply({"TINTERO_VISION": "hip", "TINTERO_MMPROJ": "models/mm.gguf",
                             "TINTERO_VISION_EXE": "/usr/local/bin/enc"})
        self.assertEqual((cfg["vision"]["mmproj"], cfg["vision"]["exe"]), ("models/mm.gguf", "/usr/local/bin/enc"))

    def test_vision_settings_are_validated(self):
        for name, environ, preset in (
            ("unknown mode", {"TINTERO_VISION": "cuda"}, PRESET),
            ("no model argument", {"TINTERO_VISION": "cpu"}, {"exe": "x", "args": []}),
            ("cache without encoder", {"TINTERO_VISION_CACHE_DIR": str(self.state / "v")}, PRESET),
        ):
            with self.subTest(name), self.assertRaises(ValueError):
                self.apply(environ, preset)

    def test_prepare_writes_an_effective_config_and_leaves_the_original(self):
        original = self.state / "preset.json"
        original.write_text(json.dumps({**PRESET, "tokenizer": str(self.state / "tok")}), encoding="utf-8")
        before = original.read_bytes()
        environ = {"TINTERO_START_UNLOADED": "1", "TINTERO_IDLE_UNLOAD_S": "600"}
        effective = prepare_config.prepare(original, export=False, environ=environ)
        self.assertNotEqual(effective, original)
        self.assertEqual(original.read_bytes(), before)
        cfg = json.loads(effective.read_text())
        self.assertEqual((cfg["start_unloaded"], cfg["idle_unload_s"]), (True, 600.0))
        self.assertEqual(prepare_config.prepare(original, export=False, environ={}), original)

    def test_script_reports_a_bad_setting_without_a_traceback(self):
        preset = self.state / "preset.json"
        preset.write_text(json.dumps(PRESET), encoding="utf-8")
        run = subprocess.run([sys.executable, ROOT / "docker/prepare-config.py", preset, "--engine", "mock"],
                             env={**os.environ, "TINTERO_START_UNLOADED": "perhaps"}, capture_output=True, text=True)
        self.assertEqual(run.returncode, 1)
        self.assertIn("could not prepare startup: TINTERO_START_UNLOADED", run.stderr)
        self.assertNotIn("Traceback", run.stderr)

    def test_dockerfile_hip_vision_ref_matches_windows_package(self):
        dockerfile = (ROOT / "docker/Dockerfile.hip").read_text(encoding="utf-8")
        workflow = (ROOT / ".github/workflows/windows-package.yml").read_text(encoding="utf-8")
        self.assertIn("ARG LLAMA_CPP_REF=2d4f84836c8c1d1722496b9eb3d5d99dd1ed1ba5", dockerfile)
        self.assertIn("ref: 2d4f84836c8c1d1722496b9eb3d5d99dd1ed1ba5", workflow)
        self.assertNotIn("git clone --depth 1 -b \"$LLAMA_CPP_REF\"", dockerfile)
        self.assertIn("fetch --depth 1 https://github.com/ggml-org/llama.cpp \"$LLAMA_CPP_REF\"", dockerfile)
        self.assertIn("FROM rocm/dev-ubuntu-24.04:7.2.1-complete AS vision-build", dockerfile)


class HealthPayloadTests(unittest.TestCase):
    READY = {"status": "ok", "ready": True, "unloaded": False, "start_unloaded": False, "load_error": None}
    STANDBY = {"status": "ok", "ready": False, "unloaded": True, "start_unloaded": True, "load_error": None}

    def test_ready_is_healthy(self):
        self.assertTrue(healthcheck.healthy(self.READY))

    def test_warm_standby_is_healthy(self):
        self.assertTrue(healthcheck.healthy(self.STANDBY))

    def test_unloaded_without_start_unloaded_is_not_ready(self):
        self.assertFalse(healthcheck.healthy({**self.STANDBY, "start_unloaded": False}))

    def test_a_failed_load_is_unhealthy_even_while_unloaded(self):
        self.assertFalse(healthcheck.healthy({**self.STANDBY, "load_error": "out of memory"}))
        self.assertFalse(healthcheck.healthy({**self.READY, "load_error": "out of memory"}))

    def test_loading_reloading_and_garbage_are_unhealthy(self):
        loading = {**self.STANDBY, "unloaded": False}
        self.assertFalse(healthcheck.healthy(loading))
        self.assertFalse(healthcheck.healthy({**self.STANDBY, "status": "reloading"}))
        for payload in (None, [], "ok", {}, {"ready": "yes"}):
            self.assertFalse(healthcheck.healthy(payload))

    def test_url_follows_host_and_port(self):
        self.assertEqual(healthcheck.health_url({}), "http://127.0.0.1:8080/health")
        self.assertEqual(healthcheck.health_url({"TINTERO_HOST": "::", "TINTERO_PORT": "8091"}), "http://[::1]:8091/health")
        self.assertEqual(healthcheck.health_url({"TINTERO_HOST": "10.0.0.2"}), "http://10.0.0.2:8080/health")


class HealthProbeTests(unittest.TestCase):
    """The probe against a real HTTP server, as Docker runs it."""

    def serve(self, status, body):
        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                data = body if isinstance(body, bytes) else json.dumps(body).encode()
                self.send_response(status)
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return {"TINTERO_HOST": "127.0.0.1", "TINTERO_PORT": str(server.server_port)}

    def test_standby_container_passes_and_a_load_failure_does_not(self):
        standby = {"status": "ok", "ready": False, "unloaded": True, "start_unloaded": True, "load_error": None}
        self.assertTrue(healthcheck.probe(self.serve(200, standby)))
        self.assertFalse(healthcheck.probe(self.serve(200, {**standby, "load_error": "no GPU memory"})))

    def test_error_statuses_and_bad_bodies_fail(self):
        ready = {"status": "ok", "ready": True, "load_error": None}
        self.assertFalse(healthcheck.probe(self.serve(503, ready)))
        self.assertFalse(healthcheck.probe(self.serve(200, b"not json")))

    def test_unreachable_server_fails(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.assertFalse(healthcheck.probe({"TINTERO_HOST": "127.0.0.1", "TINTERO_PORT": str(port)}))

    def test_script_exit_code(self):
        env = {**os.environ, **self.serve(200, {"status": "ok", "ready": False, "unloaded": True, "start_unloaded": True,
                                                   "load_error": None})}
        self.assertEqual(subprocess.run([sys.executable, ROOT / "docker/healthcheck.py"], env=env, timeout=10).returncode, 0)
        env = {**os.environ, **self.serve(200, {"status": "ok", "ready": False, "unloaded": True, "start_unloaded": True,
                                                   "load_error": "x"})}
        self.assertEqual(subprocess.run([sys.executable, ROOT / "docker/healthcheck.py"], env=env, timeout=10).returncode, 1)


if __name__ == "__main__":
    unittest.main()
