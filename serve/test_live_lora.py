"""HTTP and engine pipe tests with a synthetic protocol peer. No CUDA runtime required."""
import http.client
import json
import os
import shlex
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import mock

from serve.live_lora import LiveLora
from serve.test_multi import script_exe
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parents[1]
LOAD = "/v1/load_lora_adapter"
UNLOAD = "/v1/unload_lora_adapter"


def protocol_peer(engine_kind="qwen4"):
    print(f"INFO engine_kind={engine_kind} live_lora=1", flush=True)
    print("READY 4096 stop", flush=True)
    weights = {}
    for line in sys.stdin:
        op, *args = line.split()
        if op == "LORA_LOAD":
            path, scale = bytes.fromhex(args[1]).decode().rsplit(":", 1)
            token = Path(path).read_bytes()
            if token not in (b"A", b"B"):
                print("LORA_ERR invalid fixture", flush=True)
                continue
            weights[args[0]] = ord(token) if float(scale) else ord("X")
            print("LORA_OK 0", flush=True)
        elif op == "LORA_UNLOAD":
            del weights[args[0]]
            print("LORA_OK 0", flush=True)
        elif op == "GEN":
            generation = next((arg.split("=")[1] for arg in args if arg.startswith("lora_generation=")), None)
            token = weights[generation] if generation is not None else ord("X")
            gate = Path(os.environ["LORA_TEST_DIR"]) / "hold"
            count = min(int(args[0]), 3)
            for i in range(count):
                print(f"T {token}", flush=True)
                if i == 0:
                    deadline = time.monotonic() + 8
                    while gate.exists() and time.monotonic() < deadline:
                        time.sleep(.01)
            print(f"DONE {count} {len(args[-1].split(','))} 1 1 length 0 0 0", flush=True)
        elif op == "QUIT":
            break


class LiveLoraHTTP(unittest.TestCase):
    engine_kind = "qwen4"

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root / "adapter space"
        self.dir.mkdir()
        (self.dir / "A.gguf").write_bytes(b"A")
        (self.dir / "B.gguf").write_bytes(b"B")
        (self.dir / "bad.gguf").write_bytes(b"invalid")
        (self.root / "outside.gguf").write_bytes(b"A")
        peer = self.root / "peer.py"
        peer.write_text(
            f"#!/usr/bin/env python3\nfrom serve.test_live_lora import protocol_peer\n"
            f"protocol_peer({self.engine_kind!r})\n"
        )
        launcher = script_exe(peer)
        if os.name != "nt":
            shell = self.root / "peer.sh"
            shell.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(peer))} \"$@\"\n")
            shell.chmod(0o700)
            launcher = str(shell)
        self.engine = StrataEngine(launcher, [], cwd=str(ROOT),
                                   env={**os.environ, "LORA_TEST_DIR": str(self.root), "PYTHONPATH": str(ROOT)})
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(source="{{ messages[0].content }}"),
                      model_name="base")
        svc.api_key = "fixture"
        svc.model_management = True
        svc.live_lora = LiveLora(svc, self.dir)
        self.svc = svc
        self.httpd = serve(svc, port=0)
        self.addCleanup(self.close)

    def close(self):
        (self.root / "hold").unlink(missing_ok=True)
        self.httpd.shutdown()
        self.httpd.server_close()
        if self.engine.proc.poll() is None:
            self.engine.proc.stdin.write("QUIT\n")
            self.engine.proc.stdin.flush()
        self.engine.proc.wait(timeout=10)
        self.engine.proc.stdin.close()
        self.engine.proc.stdout.close()
        self.svc.live_lora.close()

    def request(self, route, body=None, headers=None, raw=False):
        conn = http.client.HTTPConnection("127.0.0.1", self.httpd.server_port, timeout=12)
        conn.request("GET" if body is None else "POST", route, None if body is None else json.dumps(body),
                     {"Authorization": "Bearer fixture", "Content-Type": "application/json", **(headers or {})})
        response = conn.getresponse()
        if raw:
            return conn, response
        with response:
            result = response.status, json.loads(response.read())
        conn.close()
        return result

    def load(self, alias, filename, status=200, **extra):
        reply, _ = self.request(LOAD, {"lora_name": alias, "lora_path": filename, **extra})
        self.assertEqual(reply, status)

    def chat(self, model, text=None, raw=False):
        status, out = self.request("/v1/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": "Synthetic prompt"}],
            "max_tokens": 3, "temperature": 0, "stream": raw,
            "chat_template_kwargs": {"enable_thinking": False},
        }, raw=raw)
        if raw or text is None:
            return status, out
        self.assertEqual(status, 200, out)
        self.assertEqual(out["model"], model)
        self.assertEqual(out["choices"][0]["message"]["content"], text)

    def test_select_replace_and_preserve_alias_after_error(self):
        pid = self.engine.proc.pid
        self.chat("base", "XXX")
        self.load("a", "A.gguf")
        self.load("b", str(self.dir / "B.gguf"))
        _, out = self.request("/v1/models")
        self.assertEqual([model["id"] for model in out["data"]], ["base", "a", "b"])
        for model, result in (("a", "AAA"), ("b", "BBB"), ("a", "AAA"), ("base", "XXX")):
            self.chat(model, result)
        self.load("a", "bad.gguf", status=400)
        self.load("a", "../outside.gguf", status=400)
        try:
            (self.dir / "escape.gguf").symlink_to(self.root / "outside.gguf")
        except OSError:
            pass
        else:
            self.load("a", "escape.gguf", status=400)
        self.load("a", "https://example.test/adapter.gguf", status=400)
        self.chat("a", "AAA")
        (self.dir / "new.gguf").write_bytes(b"B")
        (self.dir / "new.gguf").replace(self.dir / "A.gguf")
        self.chat("a", "AAA")
        self.load("a", "A.gguf")
        self.chat("a", "BBB")
        self.load("a", "A.gguf", scale=0)
        self.chat("a", "XXX")
        self.assertEqual(self.engine.proc.pid, pid)
        self.assertIsNone(self.engine.proc.poll())

    def test_unload_preserves_stream_and_queued_request(self):
        self.load("a", "A.gguf")
        gate = self.root / "hold"
        gate.touch()
        slots = max(1, self.engine.multi)
        streams = []
        for _ in range(slots):
            conn, resp = self.chat("a", raw=True)
            self.addCleanup(conn.close)
            while b'"content": "A"' not in resp.readline():
                self.assertFalse(resp.isclosed(), "stream closed before its first token")
            streams.append(resp)
        errors = []

        def queued_chat():
            try:
                self.chat("a", "AAA")
            except Exception as error:
                errors.append(error)

        pending = Thread(target=queued_chat)
        pending.start()
        self.addCleanup(pending.join, 12)
        deadline = time.monotonic() + 5
        while not self.svc.fifo.waiting() and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertTrue(self.svc.fifo.waiting())
        try:
            self.assertEqual(self.request(UNLOAD, {"lora_name": "a"})[0], 200)
            self.assertEqual(self.chat("a")[0], 404)
            self.assertTrue(self.engine._loaded_loras)
        finally:
            gate.unlink(missing_ok=True)
        for resp in streams:
            self.assertEqual(resp.read().count(b'"content": "A"'), 2)
        pending.join(timeout=10)
        self.assertFalse(pending.is_alive())
        self.assertEqual(errors, [])
        deadline = time.monotonic() + 5
        while self.engine._loaded_loras and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(self.engine._loaded_loras)

    def test_unload_preserves_background_response(self):
        self.load("a", "A.gguf")
        gate = self.root / "hold"
        gate.touch()
        try:
            code, out = self.request("/v1/responses", {"model": "a", "input": "Synthetic prompt",
                                                      "background": True, "store": True, "enable_thinking": False,
                                                      "max_output_tokens": 16})
            self.assertEqual(code, 200, out)
            resource = "/v1/responses/" + out["id"]
            self.assertEqual(self.request(UNLOAD, {"lora_name": "a"})[0], 200)
            self.assertEqual(self.chat("a")[0], 404)
        finally:
            gate.unlink(missing_ok=True)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            code, out = self.request(resource)
            self.assertEqual(code, 200, out)
            if out["status"] not in ("queued", "in_progress"):
                break
            time.sleep(.01)
        self.assertIn(out["status"], ("completed", "incomplete"), out)
        self.assertEqual(out["model"], "a")
        self.assertEqual(out["output"][0]["content"][0]["text"], "AAA")
        while self.engine._loaded_loras and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertFalse(self.engine._loaded_loras)

    def test_authorization_and_other_apis(self):
        bad_request = {"lora_name": "a", "lora_path": "A.gguf"}
        for headers, status in (
            ({"Authorization": "Bearer wrong"}, 401),
            ({"X-Forwarded-For": "192.0.2.1"}, 403),
            ({"Host": "example.test"}, 403),
            ({"Content-Type": "text/plain"}, 415),
            ({"Origin": "https://example.test"}, 403),
        ):
            self.assertEqual(self.request(LOAD, bad_request, headers)[0], status)
        self.svc.model_management = False
        self.assertEqual(self.request(LOAD, bad_request)[0], 404)
        self.svc.model_management = True
        self.load("a", "A.gguf")
        messages = [{"role": "user", "content": "Synthetic prompt"}]
        status, out = self.request("/v1/messages", {"model": "a", "messages": messages, "max_tokens": 3,
                                                     "thinking": {"type": "disabled"}})
        self.assertEqual(status, 200, out)
        self.assertEqual(out["model"], "a")
        self.assertEqual(out["content"][0]["text"], "AAA")
        status, out = self.request("/v1/responses", {"model": "a", "input": messages, "store": False,
                                                        "max_output_tokens": 16, "enable_thinking": False})
        self.assertEqual(status, 200, out)
        self.assertEqual(out["model"], "a")
        self.assertEqual(out["output"][0]["content"][0]["text"], "AAA")

    def test_disabled_keeps_model_selection_behavior(self):
        with mock.patch.object(self.svc, "live_lora", None):
            self.assertEqual(self.request(LOAD, {"lora_name": "a", "lora_path": "A.gguf"})[0], 404)
            status, out = self.chat("compatibility-name")
            self.assertEqual(status, 200, out)
            self.assertEqual(out["model"], "base")


class LiveLoraInklingHTTP(LiveLoraHTTP):
    engine_kind = "ik2"


def protocol_peer_multi():
    import threading

    print("INFO engine_kind=qwen4 live_lora=1 active_slots=3", flush=True)
    print("READY 4096 stop multi=3", flush=True)
    lock = threading.Lock()
    out_lock = threading.Lock()
    weights = {}
    stops = {}

    def emit(text):
        with out_lock:
            print(text, flush=True)

    def run_gen(rid, count, prompt_len, generation, stop_ev):
        with lock:
            token = weights[generation] if generation is not None else ord("X")
        gate = Path(os.environ["LORA_TEST_DIR"]) / f"hold_{generation or 'base'}"
        global_gate = Path(os.environ["LORA_TEST_DIR"]) / "hold"
        emitted = 0
        for i in range(count):
            if stop_ev.is_set():
                break
            emit(f"T {rid} {token}")
            emitted += 1
            if i == 0:
                deadline = time.monotonic() + 8
                while (gate.exists() or global_gate.exists()) and not stop_ev.is_set() and time.monotonic() < deadline:
                    time.sleep(.01)
        reason = "cancel" if stop_ev.is_set() else "length"
        emit(f"DONE {rid} {emitted} {prompt_len} 1 1 {reason} 0 0 0")
        with lock:
            stops.pop(rid, None)

    workers = []
    for line in sys.stdin:
        op, *args = line.split()
        if op == "LORA_LOAD":
            path, scale = bytes.fromhex(args[1]).decode().rsplit(":", 1)
            token = Path(path).read_bytes()
            if token not in (b"A", b"B"):
                emit("LORA_ERR invalid fixture")
                continue
            with lock:
                weights[args[0]] = ord(token) if float(scale) else ord("X")
            emit("LORA_OK 0")
        elif op == "LORA_UNLOAD":
            with lock:
                weights.pop(args[0], None)
            emit("LORA_OK 0")
        elif op == "STOP":
            with lock:
                if args:
                    ev = stops.get(args[0])
                    if ev:
                        ev.set()
                else:
                    for ev in stops.values():
                        ev.set()
        elif op == "GEN":
            rid = next(arg.split("=")[1] for arg in args if arg.startswith("rid="))
            generation = next((arg.split("=")[1] for arg in args if arg.startswith("lora_generation=")), None)
            count = min(int(args[0]), 3)
            prompt_len = len(args[-1].split(","))
            stop_ev = threading.Event()
            with lock:
                stops[rid] = stop_ev
            t = threading.Thread(target=run_gen, args=(rid, count, prompt_len, generation, stop_ev), daemon=True)
            t.start()
            workers.append(t)
        elif op == "QUIT":
            break
    for t in workers:
        t.join(timeout=5)


class LiveLoraMultiHTTP(LiveLoraHTTP):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dir = self.root / "adapter space"
        self.dir.mkdir()
        (self.dir / "A.gguf").write_bytes(b"A")
        (self.dir / "B.gguf").write_bytes(b"B")
        (self.dir / "bad.gguf").write_bytes(b"invalid")
        (self.root / "outside.gguf").write_bytes(b"A")
        peer = self.root / "peer_multi.py"
        peer.write_text("#!/usr/bin/env python3\nfrom serve.test_live_lora import protocol_peer_multi\nprotocol_peer_multi()\n")
        launcher = script_exe(peer)
        if os.name != "nt":
            shell = self.root / "peer_multi.sh"
            shell.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} {shlex.quote(str(peer))} \"$@\"\n")
            shell.chmod(0o700)
            launcher = str(shell)
        self.engine = StrataEngine(launcher, [], cwd=str(ROOT),
                                   env={**os.environ, "LORA_TEST_DIR": str(self.root), "PYTHONPATH": str(ROOT)})
        self.assertEqual(self.engine.multi, 3)
        svc = Service(self.engine, ByteTokenizer(), ChatTemplate(source="{{ messages[0].content }}"),
                      model_name="base")
        svc.fifo.set_capacity(self.engine.multi)
        svc.api_key = "fixture"
        svc.model_management = True
        svc.live_lora = LiveLora(svc, self.dir)
        self.svc = svc
        self.httpd = serve(svc, port=0)
        self.addCleanup(self.close)

    def close(self):
        for name in ("hold", "hold_base", "hold_1", "hold_2", "hold_3", "hold_4"):
            (self.root / name).unlink(missing_ok=True)
        super().close()

    def test_concurrent_base_and_adapters_plus_live_load_unload_while_streaming(self):
        self.load("a", "A.gguf")
        # Hold adapter A (generation 1) mid-stream while loading B and serving base + B concurrently.
        gate_a = self.root / "hold_1"
        gate_base = self.root / "hold_base"
        gate_a.touch()
        gate_base.touch()
        try:
            conn_a, resp_a = self.chat("a", raw=True)
            self.addCleanup(conn_a.close)
            while b'"content": "A"' not in resp_a.readline():
                self.assertFalse(resp_a.isclosed(), "stream A closed before first token")

            conn_base, resp_base = self.chat("base", raw=True)
            self.addCleanup(conn_base.close)
            while b'"content": "X"' not in resp_base.readline():
                self.assertFalse(resp_base.isclosed(), "stream base closed before first token")

            # Live LORA_LOAD must complete immediately even while A and base are streaming.
            self.load("b", "B.gguf")
            self.chat("b", "BBB")

            # Live LORA_UNLOAD of A while A and base are still streaming.
            self.assertEqual(self.request(UNLOAD, {"lora_name": "a"})[0], 200)
            self.assertEqual(self.chat("a")[0], 404)
            self.assertIn(1, self.engine._loaded_loras)
        finally:
            gate_a.unlink(missing_ok=True)

        # Finish A while base is STILL streaming: A's generation must retire promptly without waiting for base.
        self.assertEqual(resp_a.read().count(b'"content": "A"'), 2)
        deadline = time.monotonic() + 5
        while 1 in self.engine._loaded_loras and time.monotonic() < deadline:
            time.sleep(.01)
        self.assertNotIn(1, self.engine._loaded_loras)
        self.assertIn(2, self.engine._loaded_loras)

        gate_base.unlink(missing_ok=True)
        self.assertEqual(resp_base.read().count(b'"content": "X"'), 2)
        self.chat("b", "BBB")


if __name__ == "__main__":
    unittest.main()
