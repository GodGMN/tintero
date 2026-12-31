"""Offline exercises of the temporary HTTP listener and installation lifecycle."""

import http.client
import json
import queue
import socket
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

from installer import planner, setup, web
from installer.__main__ import arguments
from serve.test_installer import machine


class WebInstallerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for obj, key, value in [(planner, "HOME", self.root), (setup, "HOME", self.root)]:
            p = patch.object(obj, key, value)
            p.start()
            self.addCleanup(p.stop)

    def test_windows_validation_stops_by_eof_before_saving_profile(self):
        candidate = self.root / "candidate.json"
        saved = self.root / "config.json"
        candidate.write_text(json.dumps({"model_name": "test"}))
        with (
            patch.object(setup, "CONFIG", saved),
            patch.object(setup.sys, "platform", "win32"),
            patch.object(setup.subprocess, "CREATE_NEW_PROCESS_GROUP", 512, create=True),
            patch.object(setup.subprocess, "Popen") as start,
            patch.object(setup.doctor, "_wait_server_ready"),
            patch.object(setup.doctor, "TinteroClient") as client,
        ):
            proc = start.return_value
            proc.poll.return_value = None
            client.return_value.stream_chat.return_value = {"stream_error": False, "delta_chunks": 1}
            self.assertEqual(setup.launch(candidate, 8085, False), 0)
            self.assertIn("--parent-pipe", start.call_args.args[0])
            self.assertEqual(start.call_args.kwargs["stdin"], setup.subprocess.PIPE)
            self.assertEqual(start.call_args.kwargs["creationflags"], setup.subprocess.CREATE_NEW_PROCESS_GROUP)
            proc.stdin.close.assert_called_once()
            proc.send_signal.assert_not_called()
            self.assertTrue(saved.exists())

    def test_checkout_lock_released_after_exception(self):
        with (
            self.assertRaisesRegex(RuntimeError, "another installation"),
            setup.installation_lock(),
            setup.installation_lock(),
        ):
            self.fail("Concurrent install allowed")
        with setup.installation_lock():
            pass

    def test_idle_timeout(self):
        session = web.Session(arguments(["--web"]))
        session.deadline = 0
        self.assertEqual(session.run(), 0)
        self.assertTrue(session.close.is_set())

    def start(self):
        browser = queue.Queue()
        self.result = []
        with patch.object(web.webbrowser, "open", browser.put):
            self.worker = threading.Thread(
                target=lambda: self.result.append(web.serve(arguments(["--web"]))), daemon=True
            )
            self.worker.start()
            self.url = urlsplit(browser.get(timeout=5))
        self.assertEqual(self.url.hostname, "127.0.0.1")
        self.headers = {
            "Content-Type": "application/json",
            "X-Installer-Token": self.url.fragment,
            "Origin": "http://" + self.url.netloc,
        }

    def request(self, action, data=None, code=200, **headers):
        conn = http.client.HTTPConnection(self.url.netloc, timeout=3)
        try:
            if action.startswith("/"):
                conn.request("GET", action)
            else:
                conn.request("POST", "/api/" + action, json.dumps(data or {}), self.headers | headers)
            response = conn.getresponse()
            body = response.read()
            self.assertEqual(response.status, code, body[:200])
            return body if action.startswith("/") else json.loads(body)
        finally:
            conn.close()

    def closed(self, code):
        self.worker.join(3)
        self.assertEqual(self.result, [code])
        with self.assertRaises(OSError):
            socket.create_connection((self.url.hostname, self.url.port), timeout=1).close()

    def test_assets_and_session_boundary(self):
        self.start()
        for asset in web.ASSETS:
            body = self.request(asset)
            self.assertTrue(body)
            self.assertNotIn(self.url.fragment.encode(), body)
        self.request("/../installer/setup.py", code=404)
        self.request("status", code=403, Origin="https://example.org")
        self.request("status", code=403, Host="example.org")
        self.request("status", code=403, **{"X-Installer-Token": ""})
        self.request("ack", code=400)
        self.request("cancel")
        self.closed(0)

    def begin(self):
        self.start()
        opts = self.request("status")["options"]
        opts["models_dir"] = str(self.root)
        self.request("plan", opts | {"port": True}, 400)
        self.request("plan", opts | {"build": "false"}, 400)
        with (
            patch.object(planner, "inventory", return_value=machine()),
            patch.object(planner.shutil, "disk_usage") as disk,
            patch.object(planner, "runtime_present", return_value=True),
            patch.object(planner, "RELEASE", (planner.ROOT / "VERSION").read_text().strip()),
        ):
            disk.return_value.free = 100 * planner.GIB
            blocked = self.request("plan", opts | {"gpu": 42})
            self.assertTrue(blocked["errors"])
            self.request("install", {"plan_id": blocked["plan_id"]}, 400)
            first = self.request("plan", opts)
            current = self.request("plan", opts | {"port": 8181})
        self.assertFalse(current["errors"])
        self.request("install", {"plan_id": first["plan_id"]}, 400)
        confirmation = {"plan_id": current["plan_id"]}
        self.assertEqual(self.request("install", confirmation)["state"], "running")
        self.request("install", confirmation, 400)
        for _ in range(100):
            status = self.request("status")
            if status["state"] != "running":
                return status
            time.sleep(0.01)
        self.fail("Installation did not finish")

    def test_live_server_survives_wizard(self):
        stop = threading.Event()
        self.addCleanup(stop.set)
        with patch.object(setup, "prepare") as install, patch.object(setup, "ready_server") as ready:
            proc, client = ready.return_value.__enter__.return_value = (unittest.mock.Mock(), unittest.mock.Mock())
            client.base_url = "http://127.0.0.1:8181"
            proc.wait.side_effect = lambda: int(not stop.wait(5))
            status = self.begin()
            self.assertEqual(status["state"], "success")
            self.assertEqual(status["url"], client.base_url)
            self.assertEqual(install.call_args.args[1].port, 8181)
            ready.assert_called_once_with(setup.CONFIG, 8181)
            self.request("ack")
            for _ in range(100):
                with socket.socket() as sock:
                    sock.settimeout(0.2)
                    if sock.connect_ex((self.url.hostname, self.url.port)):
                        break
                time.sleep(0.01)
            else:
                self.fail("Wizard still listening")
            ready.return_value.__exit__.assert_not_called()
            stop.set()
            self.closed(0)

    def test_failure_closes_without_ack(self):
        with (
            patch.object(setup, "prepare", side_effect=RuntimeError("test failure")),
            patch.object(web, "RESULT_SECONDS", 1),
        ):
            status = self.begin()
            self.assertEqual(status["state"], "error")
            self.assertEqual(status["error"], "test failure")
            self.assertIn("test failure", (self.root / "install.log").read_text())
            self.closed(1)
