"""Exercise the launcher with a stand-in executable that records its argv and exits."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "docs/qwen4/q4-k-m.json"


@unittest.skipIf(os.name == "nt", "the fixture executable uses a POSIX shebang")
class LlamaCppLauncher(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)
        self.config = self.directory / "preset.json"
        self.model = self.directory / "weights with spaces.gguf"
        self.model.touch()
        self.fixture = self.directory / "llama-server"
        self.fixture.write_text(
            f"#!{sys.executable}\n"
            "import json, os, sys\n"
            "print(json.dumps([sys.argv[1:], os.getenv('LLAMA_API_KEY'), os.getenv('CUDA_VISIBLE_DEVICES')]))\n"
            "sys.exit(37)\n"
        )
        self.fixture.chmod(0o755)
        self.env = {k: v for k, v in os.environ.items() if not k.endswith('API_KEY')}
        self.env["PATH"] = str(self.directory) + os.pathsep + self.env["PATH"]

    def invoke(self, *args, **config):
        self.config.write_text(json.dumps({**json.loads(PRESET.read_text()), **config}))
        return subprocess.run([sys.executable, str(ROOT / "tintero.py"), "--config", str(self.config), *args],
                              env=self.env, cwd=self.directory, text=True, capture_output=True, timeout=15)

    def invocation(self, *args, **config):
        result = self.invoke(*args, **config)
        self.assertEqual(result.returncode, 37, result.stderr)
        return json.loads(result.stdout.splitlines()[-1])

    def test_preset_executes_server(self):
        argv, key, _ = self.invocation("--model", str(self.model))
        self.assertEqual(argv, ["-m", str(self.model), "-c", "2048", "-np", "1", "--alias", "qwen4",
                                "--jinja", "--reasoning", "off", "--host", "127.0.0.1", "--port", "8080"])
        self.assertIsNone(key)

    def test_l4_presets_reserve_context_per_slot(self):
        for name, context, slots in [("l4-throughput.json", 8192, 4), ("l4-context.json", 65536, 1)]:
            with self.subTest(preset=name):
                preset = json.loads(PRESET.with_name(name).read_text())
                argv, _, _ = self.invocation("--model", str(self.model), **preset)
                self.assertEqual(argv[argv.index("-c") + 1], str(context))
                self.assertEqual(argv[argv.index("-np") + 1], str(slots))

    def test_llama_app_and_cli_overrides(self):
        app = self.directory / "llama"
        self.fixture.rename(app)
        self.env["TINTERO_API_KEY"] = "env-secret"
        argv, key, gpu = self.invocation("--llama-bin", str(app), "--host", "localhost", "--port", "9001",
                                         "--api-key", "one, two", "--gpu", "1", model=str(self.model),
                                         api_key="preset-secret", gpu=0)
        self.assertEqual(argv[0], "serve")
        self.assertEqual(argv[-4:], ["--host", "localhost", "--port", "9001"])
        self.assertEqual(next(csv.reader([key])), ["one", "two"])
        self.assertFalse(any("secret" in arg or "one" in arg for arg in argv))
        self.assertEqual(gpu, "1")

    def test_config_and_environment_keys(self):
        keys = ['with,comma', 'with"quote']
        _, key, _ = self.invocation(model=str(self.model), api_key=keys)
        self.assertEqual(next(csv.reader([key])), keys)
        self.env["TINTERO_API_KEY"] = "env-secret"
        _, key, _ = self.invocation(model=str(self.model), api_key=keys)
        self.assertEqual(next(csv.reader([key])), ["env-secret"])

    def test_refuses_unsupported_settings_before_exec(self):
        for args, config, error in [
            (["--model", str(self.model)], {"parallel": 0}, "parallel must be a positive integer"),
            (["--model", str(self.model)], {"parallel": True}, "parallel must be a positive integer"),
            (["--model", str(self.model)], {"context": 2**30, "parallel": 2}, "context times parallel"),
            ([], {"cors_origins": ["http://localhost"]}, "cors_origins"),
            (["--parent-pipe"], {}, "--parent-pipe"),
            ([], {}, "GGUF file missing"),
        ]:
            with self.subTest(error=error):
                result = self.invoke(*args, **config)
                self.assertEqual(result.returncode, 2)
                self.assertIn(error, result.stderr)

    def test_native_preset_still_requires_its_tokenizer(self):
        self.config.write_text(json.dumps({"exe": "build/tintero"}))
        result = subprocess.run([sys.executable, str(ROOT / "tintero.py"), "--config", str(self.config),
                                 "--port", "0"], env=self.env, text=True, capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 2)
        self.assertIn("tokenizer is missing", result.stderr)
