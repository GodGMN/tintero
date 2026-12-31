#!/usr/bin/env python3
"""Unit tests for score_profile_driver.py process cleanup."""
from __future__ import annotations

import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent))
import score_profile_driver as D  # noqa: E402


class ReadyTimeoutCleanupTest(unittest.TestCase):
    def test_ready_timeout_kills_and_reaps_child(self):
        with tempfile.TemporaryDirectory(prefix="profile-driver-") as td:
            root = Path(td)
            pidfile = root / "engine.pid"
            engine = root / "fake_engine.py"
            engine.write_text(
                "#!/usr/bin/env python3\n"
                "import os, time\n"
                f"with open({str(pidfile)!r}, 'w') as fh:\n"
                "    fh.write(str(os.getpid()))\n"
                "    fh.flush()\n"
                "while True:\n"
                "    time.sleep(0.5)\n",
                encoding="utf-8",
            )
            engine.chmod(0o755)
            model = root / "model.gguf"
            model.write_bytes(b"")
            argv = [
                "score_profile_driver.py", "--mode", "run",
                "--model-dir", str(root),
                "--engine", str(engine), "--model", str(model),
                "--manifest", str(root / "manifest.json"),
                "--out-log", str(root / "engine.log"),
                "--request-timeout", "0.2", "--timeout", "1",
            ]
            pid = None
            try:
                with mock.patch.object(D, "build_requests", return_value=[]), \
                        mock.patch.object(sys, "argv", argv):
                    with self.assertRaises(RuntimeError) as cm:
                        D.main()
                self.assertIn("READY", str(cm.exception))
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline and not pidfile.exists():
                    time.sleep(0.01)
                self.assertTrue(pidfile.exists(), "fake engine did not start")
                pid = int(pidfile.read_text(encoding="utf-8").splitlines()[0])
                deadline = time.monotonic() + 2.0
                alive = True
                while time.monotonic() < deadline:
                    try:
                        os.kill(pid, 0)
                    except ProcessLookupError:
                        alive = False
                        break
                    time.sleep(0.05)
                self.assertFalse(alive, f"engine child {pid} still alive after READY timeout")
            finally:
                if pid is not None:
                    try:
                        os.kill(pid, 9)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    unittest.main()
