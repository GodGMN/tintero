"""serve/test_start_unloaded.py - "start_unloaded" / --start-unloaded: the server listens with the model not loaded, and
only a request that needs the engine loads it (no GPU: the mock engine, and a fake engine process for StrataEngine).

    python -m unittest serve.test_start_unloaded -v
"""
from __future__ import annotations

import http.client
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, EngineDied, LoadableMockEngine, Service, StrataEngine, Vision,  # noqa: E402
                          engine_info_key, read_engine_info, serve, unloaded_engine_facts, write_engine_info)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096
CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8}


class Tok(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<think>", "</think>"]


class CountingEngine(LoadableMockEngine):
    """The mock engine, not started; each load takes `load_s` and can be told to fail."""

    def __init__(self, tok, load_s=0.0):
        super().__init__(tok, "</think>\n\nok", max_context=CTX, start=False)
        self.load_s_wait, self.fail, self.closes = load_s, None, 0

    def restart(self):
        time.sleep(self.load_s_wait)
        if self.fail:
            raise RuntimeError(self.fail)
        self.loads += 1
        self.running, self.ended = True, False

    def close(self):
        self.closes += 1
        self.running = False


class FakeVision(Vision):
    """A Vision whose encoder is a flag: started and stopped, counted."""

    def __init__(self):
        super().__init__({"exe": "maya-vision", "mmproj": "m.gguf", "model": "g.gguf"}, start=False)
        self.starts = self.stops = 0

    def _start(self, cancel=None):
        self.starts += 1
        self.proc, self.ready_line = "running", "READY 2048"

    def _stop(self, graceful=False):
        if self.proc is not None:
            self.stops += 1
        self.proc = None


class Base(unittest.TestCase):
    def setUp(self):
        self.tok = Tok()
        self.engine = CountingEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.start_unloaded = self.svc.unloaded = True
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def call(self, method, path, body=None, headers=None, timeout=30):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}", data,
                                     {"Content-Type": "application/json", **(headers or {})}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw and raw[:1] in (b"{", b"[") else raw)
        except urllib.error.HTTPError as e:
            raw = e.read()
            return e.code, (json.loads(raw) if raw[:1] in (b"{", b"[") else raw)


class StartsUnloaded(Base):
    def test_health_metrics_and_models_before_the_first_load(self):
        code, h = self.call("GET", "/health")
        self.assertEqual(code, 200)
        self.assertEqual((h["status"], h["ready"], h["unloaded"], h["start_unloaded"], h["load_error"]),
                         ("ok", False, True, True, None))
        self.assertEqual(h["max_context"], CTX)                    # never 0: requests' size checks use it
        self.assertEqual(self.call("GET", "/metrics")[1]["live"]["state"], "unloaded")
        self.assertEqual([m["status"]["value"] for m in self.call("GET", "/v1/models")[1]["data"]], ["unloaded"])
        self.assertEqual(self.engine.loads, 0)

    def test_status_routes_never_load_the_model(self):
        """R4: every route a web app, a monitor or a panel polls, with the model not loaded and then loaded."""
        self.svc.model_management = True
        self.svc.cors_origins = ["http://elsewhere.example"]
        self.svc.think_budget = 0

        def sweep():
            for path in ("/", "/web/app.js", "/health", "/metrics", "/metrics?requests=all", "/metrics/prometheus",
                         "/status", "/v1/status", "/v1/models", "/models", "/props", "/slots", "/api/context",
                         "/api/thinking-budget", "/mcp"):
                code, _ = self.call("GET", path)
                self.assertLess(code, 500, path)
            for path in ("/tokenize", "/detokenize"):
                code, _ = self.call("POST", path, {"content": "hi"} if path == "/tokenize" else {"tokens": [104, 105]})
                self.assertEqual(code, 200, path)
            for path in ("/v1/chat/completions", "/health", "/api/context"):
                code, _ = self.call("OPTIONS", path, headers={"Origin": "http://elsewhere.example"})
                self.assertIn(code, (204, 403), path)
            conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
            try:                                                   # /models/sse: its first snapshot
                conn.request("GET", "/models/sse")
                r = conn.getresponse()
                self.assertEqual(r.status, 200)
                while not r.fp.readline().startswith(b"data:"):
                    pass
            finally:
                conn.close()

        sweep()
        self.assertEqual((self.engine.loads, self.engine.running, self.svc.unloaded), (0, False, True))
        self.assertIsNone(self.svc.last_request_at)
        self.assertEqual(self.call("POST", "/v1/chat/completions", CHAT)[0], 200)   # loaded now
        self.assertEqual(self.engine.loads, 1)
        at = self.svc.last_request_at
        time.sleep(0.05)
        sweep()                                                    # loaded: the idle clock is not reset either
        self.assertEqual((self.engine.loads, self.svc.last_request_at), (1, at))

    def test_settings_saved_while_unloaded_apply_at_the_next_load(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = Path(d) / "run.json"
            cfg.write_text(json.dumps({"args": ["--max-context", str(CTX)]}))
            self.svc.config_path = str(cfg)
            self.svc.trained_context = 65536
            code, out = self.call("POST", "/api/context", {"max_context": 8192})
            self.assertEqual(code, 202, out)
            for _ in range(100):
                if self.svc.reload.get("state") == "done":
                    break
                time.sleep(0.02)
            self.assertEqual(self.svc.reload["state"], "done")
            self.assertEqual(json.loads(cfg.read_text())["args"], ["--max-context", "8192"])
            self.assertEqual(self.engine.max_context, 8192)
            code, out = self.call("POST", "/api/thinking-budget", {"budget": 1024})
            self.assertEqual((code, out["budget"]), (200, 1024))
            self.assertEqual(json.loads(cfg.read_text())["thinking_budget"], 1024)
        self.assertEqual((self.engine.loads, self.svc.unloaded), (0, True))

    def test_the_first_request_loads_it_streamed_or_not(self):
        code, out = self.call("POST", "/v1/chat/completions", CHAT)
        self.assertEqual(code, 200)
        self.assertEqual(out["choices"][0]["message"]["content"], "ok")
        h = self.call("GET", "/health")[1]
        self.assertEqual((h["ready"], h["unloaded"], h["load_error"]), (True, False, None))
        self.assertEqual([m["status"]["value"] for m in self.call("GET", "/v1/models")[1]["data"]], ["loaded"])
        self.assertEqual(self.svc.unload(), "unloaded")
        code, raw = self.call("POST", "/v1/chat/completions", {**CHAT, "stream": True})
        self.assertEqual(code, 200)
        self.assertIn(b"[DONE]", raw)
        self.assertEqual(self.engine.loads, 2)

    def test_idle_unload_after_the_load_while_status_is_polled(self):
        self.svc.idle_unload_s = 0.4
        self.svc.start_idle_unload()
        self.assertEqual(self.call("POST", "/v1/chat/completions", CHAT)[0], 200)
        t0 = time.time()
        while time.time() - t0 < 5 and not self.svc.unloaded:
            self.call("GET", "/health")                              # a web app polling all along
            self.call("GET", "/metrics")
            time.sleep(0.05)
        self.assertTrue(self.svc.unloaded)
        self.assertEqual((self.engine.loads, self.engine.running), (1, False))

    def test_requests_during_the_load_wait_for_that_load_and_show_as_queued(self):
        self.engine.load_s_wait = 0.6
        self.engine.multi = 3                                      # --parallel 3 (from the saved READY)
        self.svc.fifo.set_capacity(3)
        out = []
        ts = [threading.Thread(target=lambda: out.append(self.call("POST", "/v1/chat/completions", CHAT)[0]))
              for _ in range(3)]
        for t in ts:
            t.start()
        time.sleep(0.3)
        h = self.call("GET", "/health")[1]
        self.assertEqual((h["ready"], h["unloaded"]), (False, False))  # loading: the web app says so
        self.assertEqual(self.call("GET", "/metrics")[1]["live"]["state"], "loading")
        self.assertEqual([m["status"]["value"] for m in self.call("GET", "/v1/models")[1]["data"]], ["loading"])
        self.assertEqual(self.call("GET", "/v1/status")[1]["activity"]["queue"]["waiting"], 3)
        for t in ts:
            t.join()
        self.assertEqual((out, self.engine.loads), ([200, 200, 200], 1))
        self.assertEqual(self.call("GET", "/v1/status")[1]["activity"]["queue"]["waiting"], 0)

    def test_a_client_that_leaves_during_the_load_does_not_stop_it(self):
        self.engine.load_s_wait = 0.5
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        conn.request("POST", "/v1/chat/completions", json.dumps({**CHAT, "stream": True}),
                     {"Content-Type": "application/json"})
        time.sleep(0.15)
        conn.close()                                               # gone while the model loads
        for _ in range(100):
            if self.engine.loads:
                break
            time.sleep(0.02)
        self.assertEqual((self.engine.loads, self.engine.running), (1, True))
        self.assertEqual(self.call("POST", "/v1/chat/completions", CHAT)[0], 200)
        self.assertEqual(self.engine.loads, 1)                     # the next request used that load

    def test_a_failed_load_is_a_503_with_its_reason_and_the_next_request_tries_again(self):
        self.engine.fail = "no GPU found"
        code, out = self.call("POST", "/v1/chat/completions", CHAT)
        self.assertEqual(code, 503)
        self.assertIn("no GPU found", out["error"]["message"])
        h = self.call("GET", "/health")[1]
        self.assertEqual((h["status"], h["ready"], h["unloaded"]), ("ok", False, True))
        self.assertIn("no GPU found", h["load_error"])
        self.engine.fail = None
        self.assertEqual(self.call("POST", "/v1/chat/completions", CHAT)[0], 200)
        self.assertIsNone(self.call("GET", "/health")[1]["load_error"])

    def test_a_failed_check_after_the_load_ends_the_engine(self):
        self.svc.load_checks = [lambda engine: "lora_directory requires a native engine with live LoRA support"]
        code, out = self.call("POST", "/v1/chat/completions", CHAT)
        self.assertEqual(code, 503)
        self.assertIn("live LoRA", out["error"]["message"])
        self.assertEqual((self.engine.loads, self.engine.running, self.engine.closes), (1, False, 1))
        self.assertIn("live LoRA", self.call("GET", "/health")[1]["load_error"])

    def test_models_load_and_unload(self):
        self.svc.model_management = True
        code, out = self.call("POST", "/models/load", {})
        self.assertEqual((code, out["status"]["value"], self.engine.loads), (200, "loaded", 1))
        code, out = self.call("POST", "/models/unload", {})
        self.assertEqual((code, out["status"]["value"], self.svc.unloaded), (200, "unloaded", True))


class ChecksThatNeedTheEngine(Base):
    """What a request asks of the engine (INFO ablate, logit_bias, logprobs) is judged by the loaded engine's INFO, not
    by the empty one before the first load."""
    HAS = {"ablate": 1, "ablate_per_request": 1, "logit_bias": 1, "logprobs": 20}
    ASKS = ({"ablate": True}, {"ablate": False}, {"logit_bias": {"65": 1}}, {"ignore_eos": True},
            {"logprobs": True, "top_logprobs": 2})
    ROUTES = {"/v1/chat/completions": CHAT, "/v1/messages": CHAT,
              "/v1/responses": {"model": "m", "input": "hi", "max_output_tokens": 8}}

    def fresh(self, info, saved=None):
        """A server start: the model not loaded, `saved` the INFO kept from an earlier run, `info` what a load reads."""
        engine = CountingEngine(self.tok)
        engine.info = dict(saved or {})
        load = engine.restart

        def restart():
            load()
            engine.info = dict(info)
        engine.restart = restart
        self.engine = self.svc.engine = engine
        self.svc._loaded_once, self.svc.unloaded = False, True

    def test_the_first_request_loads_the_model_and_is_honoured(self):
        for ask in self.ASKS:
            for stream in (False, True):
                for saved in ({}, {"ablate": 0, "logprobs": 0}):   # (a rebuilt engine: the saved INFO is out of date)
                    with self.subTest(ask=ask, stream=stream, saved=saved):
                        self.fresh(self.HAS, saved)
                        code, out = self.call("POST", "/v1/chat/completions", {**CHAT, **ask, "stream": stream})
                        self.assertEqual((code, self.engine.loads), (200, 1), out)
                        self.assertIn(b"[DONE]" if stream else "choices", out)
                        self.assertEqual(self.svc.status["queued"], 0)
                        sent = self.engine.last_sampling
                        if "ablate" in ask:
                            self.assertIs(sent["ablate"], ask["ablate"])
                        if "logit_bias" in ask:
                            self.assertEqual(sent["logit_bias"], {65: 1.0})
                        if "ignore_eos" in ask:
                            self.assertEqual(set(sent["logit_bias"]), self.svc.stop_ids | self.svc.eos_ids)

    def test_an_engine_without_it_is_the_same_400_as_when_loaded(self):
        for info in ({}, {"engine_kind": "ik2"}, {"ablate": 1}):
            for ask in self.ASKS:
                for stream in (False, True):
                    with self.subTest(info=info, ask=ask, stream=stream):
                        self.fresh(info, self.HAS)
                        body = {**CHAT, **ask, "stream": stream}
                        first = self.call("POST", "/v1/chat/completions", body)
                        self.assertEqual((self.engine.loads, self.engine.running), (1, True))
                        again = self.call("POST", "/v1/chat/completions", body)
                        self.assertEqual(first[0], again[0])
                        if first[0] != 200:
                            self.assertEqual(first, again)
                        # (ablate needs a direction to turn on, and a per-request one to turn off)
                        fine = "ablate" in ask and ask["ablate"] is ("ablate" in info)
                        self.assertEqual((first[0], self.engine.loads), (200 if fine else 400, 1))

    def test_every_generation_route(self):
        for path, body in self.ROUTES.items():
            for extra in ({}, {"stream": True}) + (({"background": True, "store": True},) if "input" in body else ()):
                with self.subTest(path=path, extra=extra):
                    self.fresh(self.HAS)
                    code, out = self.call("POST", path, {**body, **extra, "ablate": True})
                    self.assertEqual((code, self.engine.loads), (200, 1), out)
                    self.fresh({"ablate": 0})
                    code, out = self.call("POST", path, {**body, **extra, "ablate": True})
                    self.assertEqual((code, self.engine.loads), (400, 1), out)
                    self.assertIn("ablate: no refusal direction loaded", json.dumps(out))

    def test_a_request_no_engine_takes_does_not_load_it(self):
        for bad in ({"ablate": "yes"}, {"logit_bias": {"65": 500}}, {"logit_bias": [65]}, {"top_logprobs": 2},
                    {"ignore_eos": 1, "max_tokens": 8}, {"ignore_eos": True, "max_tokens": 0},
                    {"ablate": True, "temperature": "warm"}, {"ablate": True, "messages": "hi"}):
            with self.subTest(bad=bad):
                self.fresh(self.HAS)
                self.assertEqual(self.call("POST", "/v1/chat/completions", {**CHAT, **bad})[0], 400)
                self.assertEqual(self.engine.loads, 0)

    def test_requests_during_the_load_wait_for_it(self):
        """The first load, and one after an idle unload: its INFO is not read yet."""
        self.fresh(self.HAS)
        for loads in (1, 2):
            self.engine.info, self.engine.load_s_wait = {}, 0.4
            out = []
            ts = [threading.Thread(target=lambda b=b: out.append(self.call("POST", "/v1/chat/completions", b)[0]))
                  for b in (CHAT, {**CHAT, "ablate": True})]
            ts[0].start()
            time.sleep(0.15)
            ts[1].start()
            for t in ts:
                t.join()
            self.assertEqual((out, self.engine.loads), ([200, 200], loads))
            self.assertEqual(self.svc.unload(), "unloaded")

    def test_a_failed_load_is_a_503_and_the_next_request_tries_again(self):
        self.fresh(self.HAS)
        self.engine.fail = "no GPU found"
        for stream in (False, True):
            code, out = self.call("POST", "/v1/chat/completions", {**CHAT, "ablate": True, "stream": stream})
            self.assertEqual(code, 503)
            self.assertIn("no GPU found", out["error"]["message"])
        self.assertEqual((self.svc.status["queued"], self.svc.unloaded), (0, True))
        self.engine.fail = None
        self.assertEqual(self.call("POST", "/v1/chat/completions", {**CHAT, "ablate": True})[0], 200)

    def test_health_and_props_say_it_is_not_known_yet(self):
        self.fresh({"ablate": 0})
        for path in ("/health", "/props"):
            self.assertEqual(self.call("GET", path)[1]["ablate"],
                             {"available": False, "default": False, "why": "the model is not loaded yet"})
        self.assertEqual(self.engine.loads, 0)
        self.assertEqual(self.call("POST", "/v1/chat/completions", CHAT)[0], 200)
        for path in ("/health", "/props"):
            self.assertIn("no refusal direction", self.call("GET", path)[1]["ablate"]["why"])


class VisionGoesWithTheModel(unittest.TestCase):
    def test_the_encoder_starts_with_the_load_and_ends_with_the_unload(self):
        tok = Tok()
        engine = CountingEngine(tok)
        vision = FakeVision()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), vision=vision)
        svc.start_unloaded = svc.unloaded = True
        self.assertFalse(vision.loaded)
        svc.ensure_engine()
        self.assertEqual((vision.loaded, vision.starts, engine.loads), (True, 1, 1))
        self.assertEqual(svc.unload(), "unloaded")
        self.assertEqual((vision.loaded, vision.stops), (False, 1))
        engine.fail = "out of memory"
        with self.assertRaises(EngineDied):
            svc.ensure_engine()
        self.assertFalse(vision.loaded)                            # a failed load leaves no encoder behind
        self.assertEqual(svc.load_error, "out of memory")


FAKE_ENGINE = textwrap.dedent("""\
    import sys, time
    if "--hang" in sys.argv:
        time.sleep(600)
    print("INFO engine_kind=qwen4 image_input=sve1 cache_slots=2", flush=True)
    print("READY 16384 stop multi=2", flush=True)
    for line in sys.stdin:
        if line.startswith("QUIT"):
            break
    """)


@unittest.skipIf(os.name == "nt", "the fake engine is a script with a #! line")
class DeferredStrataEngine(unittest.TestCase):
    """StrataEngine(start=False): no process until restart(); its READY / INFO is saved for the next start."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.exe = d / "fake-engine"
        self.exe.write_text(f"#!{sys.executable}\n" + FAKE_ENGINE)
        self.exe.chmod(0o755)
        self.model = d / "model.gguf"
        self.model.write_bytes(b"GGUF")
        self.info_path = d / "state" / "engine-info.json"
        os.environ["MAYA_ENGINE_QUIT_S"] = "5"

    def tearDown(self):
        os.environ.pop("MAYA_ENGINE_QUIT_S", None)
        self.dir.cleanup()

    def engine(self, *extra):
        return StrataEngine(str(self.exe), ["--model", str(self.model), *extra], start=False)

    def test_not_started_until_restart_and_the_info_cache(self):
        engine = self.engine()
        self.assertFalse(engine.alive())
        self.assertIsNone(engine.proc.pid)
        engine.close()                                             # nothing to end: no error
        # no saved INFO and no --max-context: the GGUF's (unreadable here), then the fallback - never 0
        unloaded_engine_facts(engine, self.info_path, {"args": ["--model", str(self.model)]})
        self.assertGreater(engine.max_context, 0)
        unloaded_engine_facts(engine, self.info_path, {"args": ["--model", str(self.model), "--max-context", "8192"]})
        self.assertEqual(engine.max_context, 262144)               # (already known: kept)
        fresh = self.engine()
        unloaded_engine_facts(fresh, self.info_path, {"args": ["--model", str(self.model), "--max-context", "8192"]})
        self.assertEqual((fresh.max_context, fresh.info.get("image_input")), (8192, None))   # nothing invented

        tok = Tok()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.start_unloaded = svc.unloaded = True
        svc.engine_info_path = self.info_path
        svc.ensure_engine()
        try:
            self.assertTrue(engine.alive())
            self.assertEqual((engine.max_context, engine.multi, svc.fifo.capacity), (16384, 2, 2))
            saved = read_engine_info(self.info_path, engine_info_key(engine))
            self.assertEqual((saved["max_context"], saved["multi"], saved["info"]["image_input"]), (16384, 2, "sve1"))
        finally:
            engine.close()

        again = self.engine()                                      # the next start: the saved facts
        unloaded_engine_facts(again, self.info_path, {})
        self.assertEqual((again.max_context, again.multi, again.info["cache_slots"]), (16384, 2, 2))
        self.model.write_bytes(b"GGUF2")                           # another model file: stale
        self.assertIsNone(read_engine_info(self.info_path, engine_info_key(self.engine())))
        self.assertIsNone(read_engine_info(self.info_path, engine_info_key(self.engine("--parallel", "4"))))

    def test_an_unwritable_cache_is_skipped(self):
        blocker = Path(self.dir.name) / "file"
        blocker.write_text("")
        engine = self.engine()
        write_engine_info(blocker / "engine-info.json", engine_info_key(engine), engine)   # (a file as its dir)
        self.assertIsNone(read_engine_info(blocker / "engine-info.json", engine_info_key(engine)))

    def test_stopping_during_the_load_ends_the_half_started_engine(self):
        engine = self.engine("--hang")
        engine.max_context = CTX
        tok = Tok()
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.start_unloaded = svc.unloaded = True
        errors = []

        def load():
            try:
                svc.ensure_engine()
            except EngineDied as e:
                errors.append(str(e))
        t = threading.Thread(target=load)
        t.start()
        for _ in range(100):
            if svc.loading and engine.proc.pid:
                break
            time.sleep(0.02)
        pid = engine.proc.pid
        svc.stop_loading()
        t.join(timeout=20)
        self.assertFalse(t.is_alive())
        self.assertEqual(len(errors), 1)
        self.assertIsNotNone(engine.proc.poll())                   # the process is gone, not left on the GPU
        with self.assertRaises(ProcessLookupError):
            os.kill(pid, 0)
        self.assertEqual((svc.loading, svc.unloaded), (False, True))


class MainWithTheMockEngine(unittest.TestCase):
    """`--engine mock --start-unloaded`: the whole server, started and stopped as a service manager does."""

    def test_start_load_and_sigterm(self):
        env = {**os.environ, "TINTERO_SERVER_LOG": "0", "TINTERO_MOCK_LOAD_S": "0.3"}
        proc = subprocess.Popen([sys.executable, "-m", "serve.server", "--engine", "mock", "--start-unloaded",
                                 "--port", "0", "--script", "ok"], cwd=ROOT, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        lines = []
        try:
            t0 = time.time()
            for line in proc.stdout:
                lines.append(line)
                if line.startswith("ready:"):
                    break
            self.assertLess(time.time() - t0, 30)
            ready = lines[-1]
            self.assertIn("model loads on first request", ready)
            self.assertTrue(any("model not loaded at start (start_unloaded)" in x for x in lines), lines)
            self.assertTrue(any("start_unloaded without idle_unload_s" in x for x in lines), lines)
            port = int(ready.split("http://127.0.0.1:")[1].split("/")[0])
            base = f"http://127.0.0.1:{port}"
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                h = json.loads(r.read())
            self.assertEqual((h["ready"], h["unloaded"], h["start_unloaded"]), (False, True, True))
            with urllib.request.urlopen(base + "/metrics", timeout=5) as r:
                self.assertTrue(json.loads(r.read())["runtime_config"]["start_unloaded"])
            req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(CHAT).encode(),
                                         {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=30) as r:
                self.assertIn("ok", json.dumps(json.loads(r.read())["choices"][0]["message"]))
            with urllib.request.urlopen(base + "/health", timeout=5) as r:
                self.assertEqual(json.loads(r.read())["unloaded"], False)
        finally:
            proc.send_signal(signal.SIGTERM if os.name != "nt" else signal.CTRL_BREAK_EVENT)
            out, _ = proc.communicate(timeout=30)
        self.assertEqual(proc.returncode, 0, "".join(lines) + out)
        self.assertIn("loading the model for the first request", "".join(lines) + out)


if __name__ == "__main__":
    unittest.main()
