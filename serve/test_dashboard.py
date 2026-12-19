"""HTTP tests for context changes and metrics with a scripted engine."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import CONTEXT_MIN, MAYA_VERSION, ByteTokenizer, MockEngine, Service, StrataEngine, serve

ROOT = Path(__file__).resolve().parents[1]


class Dashboard(unittest.TestCase):
    def setUp(self):
        os.environ["MAYA_MOCK_RELOAD_S"] = "0.3"
        tok = ByteTokenizer()
        self.engine = MockEngine(tok, "</think>\n\nhello", max_context=32768)
        self.svc = Service(self.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.tmp = tempfile.TemporaryDirectory()
        self.cfg = Path(self.tmp.name) / "maya-test.json"
        self.cfg.write_text(json.dumps({"exe": "strata", "args": ["--glm-pack", "/x/pack", "--max-context", "32768"],
                                        "env": {"MAYA_GLM_RAM_GB": "20", "MY_API_KEY": "secret"}}, indent=1))
        self.svc.config_path = str(self.cfg)
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def req(self, method, path, body=None, headers=None):
        h = {"Content-Type": "application/json"} if body is not None else {}
        h.update(headers or {})
        r = urllib.request.Request(self.base + path, method=method, headers=h,
                                   data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(r, timeout=30) as resp:
                raw = resp.read()
                return resp.status, resp.headers, raw
        except urllib.error.HTTPError as e:
            with e:
                return e.code, e.headers, e.read()

    def wait_reload(self):
        for _ in range(100):
            s, _, b = self.req("GET", "/api/context")
            rl = json.loads(b)["reload"]
            if rl and rl["state"] in ("done", "failed"):
                return json.loads(b)
            time.sleep(0.05)
        self.fail("the reload did not end")

    def test_health_has_the_version(self):
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["version"], MAYA_VERSION)

    def test_health_history_thinking(self):
        """A Qwen3.x template keeps past thinking: the web chat is told to send it back (the GLM-5 one: not)."""
        s, _, b = self.req("GET", "/health")
        self.assertIs(json.loads(b)["history_thinking"], True)

    def test_context_range(self):
        s, _, b = self.req("GET", "/api/context")
        j = json.loads(b)
        self.assertEqual((s, j["context"], j["min"]), (200, 32768, CONTEXT_MIN))
        self.assertGreaterEqual(j["max"], 32768)
        self.assertEqual(j["tested"], 262144)                   # (the GLM engine's: the dashboard warns past it)

    def test_reload_changes_the_context_and_saves_it(self):
        s, _, b = self.req("POST", "/api/context", {"max_context": 65536})
        self.assertEqual(s, 202)
        j = self.wait_reload()
        self.assertEqual((j["reload"]["state"], j["context"]), ("done", 65536))
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args[args.index("--max-context") + 1], "65536")
        self.assertEqual(json.loads(self.cfg.read_text())["env"]["MAYA_GLM_RAM_GB"], "20")   # the rest kept
        self.assertGreaterEqual(j["load_s"], 0.3)       # (how long that load took: the page's estimate of the next)
        self.req("POST", "/api/context", {"max_context": 16384})
        self.wait_reload()
        self.assertEqual(json.loads(self.cfg.read_text())["args"][-1], "16384")

    def test_inkling_context_reload_and_rollback_with_two_caches(self):
        slots = 2
        self.cfg.write_text(json.dumps({"exe": "tintero", "args": ["--max-context", "65536", "--cache-slots", "2"]}))
        self.engine.info.update(engine_kind="ik2", cache_slots=slots)
        self.engine.shutdown = lambda: None
        self.engine.restart = lambda: None

        def apply_total(total):
            if total > 131072:
                raise RuntimeError("context exceeds device memory")
            self.engine.max_context = total // slots

        self.engine.set_context = apply_total
        status, _, _ = self.req("POST", "/api/context", {"max_context": 49152})
        self.assertEqual(status, 202)
        self.assertEqual(self.wait_reload()["context"], 49152)
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args, ["--max-context", "98304", "--cache-slots", "2"])
        self.req("POST", "/api/context", {"max_context": 131072})
        result = self.wait_reload()
        self.assertEqual((result["reload"]["state"], result["context"]), ("failed", 49152))
        self.assertEqual(json.loads(self.cfg.read_text())["args"], args)

    def test_inkling_context_reload_with_host_slot_park(self):
        self.check_parked_context(slot_park_mib=8192)

    def test_inkling_context_reload_with_disk_slot_park(self):
        self.check_parked_context(slot_park_mib=0, slot_disk_mib=4096)
        self.assertEqual(json.loads(self.req("GET", "/health")[2])["slot_disk_mib"], 4096)

    def check_parked_context(self, **budgets):
        self.cfg.write_text(json.dumps({"exe": "tintero", "args": ["--max-context", "65536", "--cache-slots", "4"]}))
        self.engine.info.update(engine_kind="ik2", cache_slots=4, **budgets)
        self.engine.shutdown = lambda: None
        self.engine.restart = lambda: None
        seen = []

        def apply_per_slot(total):
            seen.append(total)
            self.engine.max_context = total

        self.engine.set_context = apply_per_slot
        status, _, _ = self.req("POST", "/api/context", {"max_context": 49152})
        self.assertEqual(status, 202)
        self.assertEqual(self.wait_reload()["context"], 49152)
        self.assertEqual(seen, [49152])
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args, ["--max-context", "49152", "--cache-slots", "4"])

    def test_inkling_context_reload_with_batch_prefix_park(self):
        self.cfg.write_text(json.dumps({"exe": "tintero", "args": ["--max-context", "65536", "--cache-slots", "4"]}))
        self.engine.multi = 4
        self.engine.info.update(engine_kind="ik2", cache_slots=4, slot_park_mib=512)
        self.engine.shutdown = lambda: None
        self.engine.restart = lambda: None
        seen = []

        def apply_per_slot(total):
            seen.append(total)
            self.engine.max_context = total // 4

        self.engine.set_context = apply_per_slot
        status, _, _ = self.req("POST", "/api/context", {"max_context": 16384})
        self.assertEqual(status, 202)
        self.assertEqual(self.wait_reload()["context"], 16384)
        self.assertEqual(seen, [65536])
        args = json.loads(self.cfg.read_text())["args"]
        self.assertEqual(args, ["--max-context", "65536", "--cache-slots", "4"])

    def test_metrics_list_the_drafters_that_run(self):
        # the Monitor's Speculation: the drafters this engine runs with, per model engine; empty = drafting is off
        from serve.server import speculation_modes
        cases = [
            ({"engine_kind": "glm-fast", "mtp": 1, "dflash": 0}, {}, ["MTP"]),
            ({"engine_kind": "glm-fast", "mtp": 1, "dflash": 1}, {}, ["DFlash2"]),      # (DFlash decode takes the request first)
            ({"engine_kind": "glm-fast", "mtp": 0, "dflash": 1}, {}, ["DFlash2"]),
            ({"engine_kind": "glm-fast", "mtp": 0, "dflash": 0}, {}, []),
            ({"engine_kind": "qwen", "mtp": 1, "lookup": 3}, {}, ["MTP", "Lookup"]),
            ({"engine_kind": "qwen", "mtp": 0, "lookup": 0}, {}, []),
            ({"engine_kind": "mm3", "dspark": 1}, {}, ["DSpark"]),
            ({"engine_kind": "mm3", "dspark": 0}, {}, []),
            ({"engine_kind": "hy4", "dspark": 0, "mtp": 0}, {}, []),                   # (maya-hy4: drafting off)
            ({"engine_kind": "hy4", "dspark": 0, "mtp": 0, "dfly2": 0}, {}, []),
            ({"engine_kind": "ds4"}, {"dspark": True, "lookup": True}, ["DSpark", "Lookup"]),
            ({"engine_kind": "ds4"}, {"dspark": False, "lookup": True}, ["Lookup"]),
            ({"engine_kind": "ds4"}, {"dspark": False, "lookup": False}, []),
        ]
        for info, kw, want in cases:
            with self.subTest(info=info, kw=kw):
                self.assertEqual(speculation_modes(info, **kw), want)
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["engine"]["speculation"], [])               # (the mock engine drafts nothing)
        self.engine.info.update(mtp=1)
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["engine"]["speculation"], ["MTP"])

    def test_metrics_name_the_model_file(self):
        # the Monitor's Model card: the GGUF's name without its shard number, its quantization and every shard's size
        from serve.server import model_weights
        d = Path(self.tmp.name)
        for i, size in ((1, 300), (2, 200)):
            (d / f"Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-0000{i}-of-00002.gguf").write_bytes(b"x" * size)
        self.assertEqual(model_weights(d / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"),
                         {"name": "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS", "quant": "IQ3_XXS", "bytes": 500})
        cases = [("Inkling-2-Mini-IQ4_NL.gguf", "IQ4_NL"), ("Qwen4-35B-A3B-Q4_K_M.gguf", "Q4_K_M"),
                 ("model-bf16.gguf", "BF16"), ("m-Q8_0.gguf", "Q8_0"), ("pack.gguf", None)]
        for name, quant in cases:
            with self.subTest(name=name):
                w = model_weights(d / "missing" / name)
                self.assertEqual((w["quant"], w["bytes"]), (quant, None))
        self.assertNotIn("weights", json.loads(self.req("GET", "/metrics")[2])["engine"])   # (no model file: no key)
        self.svc.weights = model_weights(d / "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["engine"]["weights"]["quant"], "IQ3_XXS")

    def test_requests_carry_the_drafts_offered_and_kept(self):
        # the page's last-answer acceptance: the engine's DONE counts reach the request row, None when it reported none
        self.engine.last = None
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        row = json.loads(self.req("GET", "/metrics")[2])["requests"][0]
        self.assertIn("drafts_offered", row)

    def test_chat_gets_503_while_reloading(self):
        os.environ["MAYA_MOCK_RELOAD_S"] = "1.5"
        self.req("POST", "/api/context", {"max_context": 16384})
        s, h, b = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 503)
        self.assertEqual(h.get("Retry-After"), "30")
        self.assertIn("reloading", json.loads(b)["error"]["message"])
        s, _, b = self.req("GET", "/health")
        self.assertEqual(json.loads(b)["status"], "reloading")
        self.wait_reload()
        s, _, _ = self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(s, 200)

    def test_out_of_range_and_foreign_pages_are_refused(self):
        s, _, _ = self.req("POST", "/api/context", {"max_context": 100})
        self.assertEqual(s, 400)
        s, _, _ = self.req("POST", "/api/context", {"max_context": 65536}, {"Origin": "http://evil.example"})
        self.assertEqual(s, 403)
        r = urllib.request.Request(self.base + "/api/context", method="POST", data=b"max_context=65536",
                                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        with self.assertRaises(urllib.error.HTTPError) as cm:
            urllib.request.urlopen(r, timeout=10)
        self.assertEqual(cm.exception.code, 415)
        cm.exception.close()

    def test_token_count_matches_the_prompt(self):
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hello there"},
                {"role": "assistant", "content": "Hi! How can I help?"}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/tokenize", {"messages": msgs, "reasoning_effort": "high"})
        j = json.loads(b)
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, j["tokens"]), (200, ids))

    def test_tokenize_and_detokenize(self):
        """POST /tokenize and /detokenize in llama.cpp's and vLLM's forms: a text's ids (its special tokens' text as
        those tokens unless parse_special is false), a chat request's prompt as prepare() makes it, and the text back."""
        tok = ByteTokenizer()
        s, _, b = self.req("POST", "/tokenize", {"content": "hi<|im_end|>"})
        self.assertEqual((s, json.loads(b)["tokens"]), (200, tok.encode("hi<|im_end|>", parse_special=True)))
        s, _, b = self.req("POST", "/tokenize", {"model": "m", "prompt": "hi<|im_end|>", "parse_special": False})
        j = json.loads(b)
        self.assertEqual((j["tokens"], j["count"]), (tok.encode("hi<|im_end|>"), len("hi<|im_end|>")))
        self.assertEqual(j["max_model_len"], self.svc.engine.max_context)
        msgs = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "count me"}]
        s, _, b = self.req("POST", "/tokenize", {"messages": msgs, "reasoning_effort": "high"})
        from serve.frontend import openai_to_messages
        m, tools, kw = openai_to_messages({"messages": msgs, "reasoning_effort": "high"})
        ids, _, _ = self.svc.prepare(m, tools, kw)
        self.assertEqual((s, json.loads(b)["tokens"]), (200, ids))
        s, _, b = self.req("POST", "/detokenize", {"tokens": ids})
        j = json.loads(b)
        self.assertEqual((s, j["content"]), (200, tok.decode(ids)))
        self.assertEqual(j["prompt"], j["content"])
        for path, body in (("/tokenize", {"content": 3}), ("/tokenize", {}), ("/detokenize", {"tokens": [1, -1]}),
                           ("/detokenize", {"tokens": "1,2"})):
            s, _, _ = self.req("POST", path, body)
            self.assertEqual(s, 400, (path, body))

    def test_peak_decode_speed(self):
        # the Monitor's peak decode: the fastest answer since the server started, of PEAK_MIN_TOKENS tokens or more
        from serve.server import PEAK_MIN_TOKENS
        s, _, b = self.req("GET", "/metrics")
        self.assertIsNone(json.loads(b)["totals"]["peak_decode"])
        end = self.engine.script[-1:]                                  # (its end-of-turn token)
        self.engine.script = self.engine.scripts[0] = ByteTokenizer().encode("</think>\n\n" + "a long enough answer " * 3) + end
        self.engine.tok_s = 4000
        rows = []
        for _ in range(3):
            self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
            rows.append(json.loads(self.req("GET", "/metrics")[2])["requests"][0])
        peak = json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"]
        top = max(rows, key=lambda r: r["decode_tok_s"])
        self.assertEqual((peak["tok_s"], peak["tokens"], peak["time"]), (top["decode_tok_s"], top["output_tokens"], top["time"]))
        self.assertGreaterEqual(peak["tokens"], PEAK_MIN_TOKENS)
        _, _, b = self.req("GET", "/metrics/prometheus")
        self.assertIn(f"maya:decode_peak_tokens_seconds {peak['tok_s']}", b.decode())
        # a short answer, however fast, is not the peak
        self.engine.tok_s = 400000
        self.req("POST", "/v1/chat/completions", {"model": "m", "max_tokens": 5,
                                                  "messages": [{"role": "user", "content": "hi"}]})
        self.assertEqual(json.loads(self.req("GET", "/metrics")[2])["totals"]["peak_decode"], peak)

    def test_peak_decode_follows_the_live_figure(self):
        # a live Decode reading above the peak is the peak in the same /metrics answer (the owner's screenshot: 30.0
        # live, peak 27.8), rounded as shown; a reading before PEAK_MIN_TOKENS tokens is not
        from serve.server import PEAK_MIN_TOKENS, RequestStat
        svc, now = self.svc, time.time()
        svc.totals["peak_decode"] = {"tok_s": 27.8, "tokens": 400, "time": now - 60}
        r = RequestStat()
        r.first_token = now - 10
        with svc.status_lock:
            svc.status.update(busy=True, generated=PEAK_MIN_TOKENS - 1)
            svc.current_requests.add(r)
            svc.latest_request = r
        try:
            r.base = (now - 1, 0); r.samples.append((now, PEAK_MIN_TOKENS - 1))   # 31 tok/s, but only 31 tokens
            m = json.loads(self.req("GET", "/metrics")[2])
            self.assertEqual(m["totals"]["peak_decode"]["tok_s"], 27.8)
            for k, n in enumerate((300, 330, 310)):                   # 300, 330, 310 tok/s live, one a reading
                r.samples.clear(); r.base = (time.time() - 1, 1000 * k); r.samples.append((time.time(), 1000 * k + n))
                m = json.loads(self.req("GET", "/metrics")[2])
                self.assertGreaterEqual(m["totals"]["peak_decode"]["tok_s"], m["live"]["tok_s"])
            self.assertAlmostEqual(m["totals"]["peak_decode"]["tok_s"], 330, delta=2)
            self.assertEqual(m["totals"]["peak_decode"]["tokens"], 1330)
            self.assertEqual(round(m["totals"]["peak_decode"]["tok_s"], 1), m["totals"]["peak_decode"]["tok_s"])
        finally:
            with svc.status_lock:
                svc.status.update(busy=False)
                svc.current_requests.discard(r)

    def test_requests_record_their_api(self):
        self.req("POST", "/v1/chat/completions", {"model": "m", "messages": [{"role": "user", "content": "hi"}]})
        s, _, b = self.req("GET", "/metrics")
        self.assertEqual(json.loads(b)["requests"][0]["api"], "openai")


class ContextCost(unittest.TestCase):

    def test_context_reload_quits_the_engine_and_waits(self):
        # A reload ends the engine with QUIT and waits for it to exit before restarting it with the new context:
        # no STOP (that only cuts a request), no kill of an engine still running.
        from types import SimpleNamespace
        from unittest import mock
        written, waits, calls = [], [], []
        eng = StrataEngine.__new__(StrataEngine)
        eng.can_stop, eng.multi = True, False
        eng.spawn = ("strata", ["--max-context", "32768"], None, None, None)
        eng.proc = SimpleNamespace(pid=4242, stdin=SimpleNamespace(write=written.append, flush=lambda: None),
                                   wait=lambda timeout=None: waits.append(timeout) or 0,
                                   kill=lambda: calls.append("kill"))
        eng.restart = lambda: calls.append(("restart", list(written), list(waits)))
        with mock.patch("serve.server.wait_gpu_release", lambda pid: calls.append(("gpu", pid))):
            Service._restart_with(SimpleNamespace(engine=eng), 65536, 2)
        self.assertEqual(written, ["QUIT\n"])
        self.assertEqual(calls, [("gpu", 4242), ("restart", ["QUIT\n"], [60.0])])
        self.assertEqual(eng.spawn[1], ["--max-context", "131072"])
        self.assertTrue(eng.ended)

    def test_set_context_rewrites_the_command(self):
        eng = StrataEngine.__new__(StrataEngine)
        eng.spawn = ("strata", ["--glm-pack", "p", "--max-context", "32768"], None, None, None)
        eng.set_context(131072)
        self.assertEqual(eng.spawn[1], ["--glm-pack", "p", "--max-context", "131072"])


class GpuRelease(unittest.TestCase):
    """A reload starts the new engine only once the GPUs have dropped the old one (its memory is freed after it ends)."""

    def test_waits_until_no_gpu_lists_the_engine(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        seen = [{4242, 7}, {4242, 7}, {7}]
        with mock.patch.object(T, "gpu_pids", side_effect=lambda: seen.pop(0) if len(seen) > 1 else seen[0]), \
                mock.patch.object(SV.time, "sleep") as sleep, \
                mock.patch.object(SV.sys, "platform", "linux"):
            SV.wait_gpu_release(4242, timeout=30)
        self.assertEqual(seen, [{7}])
        self.assertEqual(sleep.call_count, 2)

    def test_without_nvml_a_short_wait(self):
        from unittest import mock
        from serve import server as SV, telemetry as T
        with mock.patch.object(T, "gpu_pids", return_value=None), mock.patch.object(SV.time, "sleep") as sleep, \
             mock.patch.object(SV.sys, "platform", "linux"):
            SV.wait_gpu_release(4242)
        sleep.assert_called_once()

    def test_mac_waits_until_free_memory_stops_rising(self):
        from unittest import mock
        from serve import server as SV
        gb = 1 << 30
        free = [4 * gb, 20 * gb, 40 * gb, 40 * gb, 90 * gb]
        with mock.patch.object(SV, "mac_free_bytes", side_effect=lambda: free.pop(0)), \
                mock.patch.object(SV.time, "sleep") as sleep, mock.patch.object(SV.sys, "platform", "darwin"):
            SV.wait_gpu_release(4242)
        self.assertEqual(sleep.call_count, 3)                   # rising, rising, settled: started
        self.assertEqual(free, [90 * gb])

    def test_mac_free_bytes_reads_vm_stat(self):
        from unittest import mock
        from serve import server as SV
        out = ("Mach Virtual Memory Statistics: (page size of 16384 bytes)\nPages free:      10.\n"
               "Pages active:   99.\nPages inactive:  20.\nPages speculative:  3.\nPages purgeable:  2.\n")
        with mock.patch.object(SV.subprocess, "run", return_value=mock.Mock(stdout=out)):
            self.assertEqual(SV.mac_free_bytes(), 35 * 16384)
        with mock.patch.object(SV.subprocess, "run", return_value=mock.Mock(stdout="")):
            self.assertIsNone(SV.mac_free_bytes())


if __name__ == "__main__":
    unittest.main()
