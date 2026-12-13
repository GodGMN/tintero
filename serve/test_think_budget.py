"""Live and persisted thinking budget settings."""
import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "serve"), str(ROOT / "tools"), str(ROOT)]
import server

from installer import setup

CONFIG = {"exe": "build/tintero", "args": ["--model", "model.gguf"]}


class Field(unittest.TestCase):
    def test_validation(self):
        for ok in (0, 256, 8192, 262144, 8192.0):
            self.assertEqual(self.svc(None).set_think_budget(ok)["budget"], int(ok))
        for bad in (1, 255, 262145, -5, 1.5, "8192", True, None):
            with self.assertRaises(ValueError, msg=repr(bad)):
                self.svc(None).set_think_budget(bad)

    def svc(self, cfg_path, end=5):
        s = object.__new__(server.Service)
        s._config_lock = threading.Lock()
        s.think_budget, s.think_end_id, s.config_path = 8192, end, cfg_path
        return s

    def test_apply_live_and_save(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "maya-x.json"
            p.write_text(json.dumps(CONFIG))
            s = self.svc(str(p))
            self.assertEqual(s.think_budget_info(), {"budget": 8192, "supported": True, "saved": True})
            self.assertEqual(s.set_think_budget(2048)["budget"], 2048)
            self.assertEqual(s.think_budget, 2048)                               # live: read per request
            cfg = json.loads(p.read_text())
            self.assertEqual(cfg["thinking_budget"], 2048)
            self.assertEqual(cfg["args"], CONFIG["args"])
            with self.assertRaises(ValueError):
                s.set_think_budget(100)
            self.assertEqual(s.think_budget, 2048)                               # a bad value changes nothing

    def test_installer_live_settings_survive_restart(self):
        with tempfile.TemporaryDirectory() as d:
            candidate = Path(d) / "candidate.json"
            saved = Path(d) / "config.json"
            candidate.write_text(json.dumps({**CONFIG, "model_name": "qwen4"}))
            with (
                patch.object(setup, "CONFIG", saved),
                patch.object(setup, "server") as start,
                patch.object(setup.doctor, "_wait_server_ready"),
                patch.object(setup.doctor, "_stop_managed_server"),
                patch.object(setup.doctor, "TinteroClient") as client,
            ):
                client.return_value.stream_chat.return_value = {"stream_error": False, "delta_chunks": 1}

                def change_settings():
                    # Each process keeps the path it received at startup.
                    svc = self.svc(start.call_args.args[0])
                    svc.set_think_budget(2048)
                    svc._save_context(16384)
                    return 0

                start.return_value.wait.side_effect = change_settings
                self.assertEqual(setup.launch(candidate, 8085, True), 0)
                self.assertFalse(candidate.exists())
                self.assertEqual(start.call_args.args, (saved, 8085))
                start.return_value.wait.side_effect = None
                start.return_value.wait.return_value = 0
                self.assertEqual(setup.launch(saved, 8085, True), 0)
                cfg = json.loads(start.call_args.args[0].read_text())
                self.assertEqual(cfg["thinking_budget"], 2048)
                self.assertEqual(cfg["args"], [*CONFIG["args"], "--max-context", "16384"])
                client.return_value.stream_chat.assert_called_once()

    def test_unsupported_model(self):
        s = self.svc(None, end=None)
        self.assertFalse(s.think_budget_info()["supported"])
        with self.assertRaises(ValueError):
            s.set_think_budget(1024)


if __name__ == "__main__":
    unittest.main()
