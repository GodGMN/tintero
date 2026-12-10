#!/usr/bin/env python3
"""Check the real Qwen4 HTTP live adapter path with generated weights on a CUDA device."""
import argparse
import http.client
import json
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from qwen4_lora_parity import make_models

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.live_lora import LiveLora
from serve.server import ByteTokenizer, ChatTemplate, Service, StrataEngine, serve

PROMPT = "The art club mixed red and blue paint."
EXTENSION = " Draw it."
LOAD = "/v1/load_lora_adapter"
UNLOAD = "/v1/unload_lora_adapter"


class RecordingEngine(StrataEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        tokens = []
        self.tokens = tokens
        adapter = (sampling or {}).get("_live_lora")
        alias = adapter.name if adapter is not None else "base"
        gate_alias = getattr(self, "stream_gate_alias", None)
        for token in super().generate(ids, max_new, sampling, cancel, embeddings):
            if token is not None:
                tokens.append(int(token))
                if len(tokens) == 1 and self.stream_gate is not None and (gate_alias is None or gate_alias == alias):
                    self.first_token.set()
                    if not self.stream_gate.wait(15):
                        raise RuntimeError("test did not release its stream")
            yield token


@contextmanager
def server(exe, base, root, settings, adapter=None, cache=None, draft=None, batch=1):
    dump = root / "prompt-logits.bin"
    log = root / "engine.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, **settings, "TINTERO_QWEN4_DUMP_LOGITS": str(dump),
           "TINTERO_QWEN4_LIVE_LORA": str(int(cache is not None)),
           "TINTERO_QWEN4_LORA_CACHE_MIB": str(cache or 0),
           "TINTERO_QWEN4_BATCH": str(batch),
           "TINTERO_QWEN4_BATCH_TRACE": "1" if batch > 1 else "0"}
    args = ["--model", str(base), "--max-context", "320"]
    if adapter:
        path, scale = adapter
        args += ["--lora", f"{path}:{scale}"]
    if draft:
        args += ["--draft", str(draft)]
    engine = RecordingEngine(str(exe), args, env=env, log=str(log))
    engine.stream_gate = None
    engine.first_token = threading.Event()
    svc = Service(engine, ByteTokenizer(), ChatTemplate(source="{{ messages[0].content }}"), model_name="base")
    if getattr(engine, "multi", 0) > 1:
        svc.fifo.set_capacity(engine.multi)
    svc.loop_guard = False
    svc.api_key = "synthetic-fixture"
    svc.model_management = True
    if cache is not None:
        svc.live_lora = LiveLora(svc, root)
    httpd = serve(svc, port=0)

    def request(path, data=None, stream=False):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=60)
        conn.request("GET" if data is None else "POST", path, None if data is None else json.dumps(data),
                     {"Content-Type": "application/json", "Authorization": "Bearer synthetic-fixture"})
        resp = conn.getresponse()
        if stream and resp.status == 200:
            return conn, resp
        with resp:
            status, body = resp.status, json.loads(resp.read())
        conn.close()
        return status, body

    try:
        yield engine, request, dump, log
    finally:
        if engine.stream_gate is not None:
            engine.stream_gate.set()
        httpd.shutdown()
        httpd.server_close()
        engine.close()
        if svc.live_lora:
            svc.live_lora.close()


def payload(alias, prompt=PROMPT, **extra):
    return {"model": alias, "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 8, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}, **extra}


def chat(active, alias, prompt=PROMPT, **extra):
    engine, request, dump, _ = active
    dump.unlink(missing_ok=True)
    status, body = request("/v1/chat/completions", payload(alias, prompt, **extra))
    assert status == 200 and body["model"] == alias, body
    scores = np.fromfile(dump, dtype=np.float32)
    assert scores.shape == (128,) and np.isfinite(scores).all()
    return engine.tokens[:], scores, engine.last["reused"]


def load(active, alias, adapter, status=200):
    _, request, _, _ = active
    path, scale = adapter
    code, body = request(LOAD, {"lora_name": alias, "lora_path": path.name, "scale": scale})
    assert code == status, (code, body)


def equal(row, cold, reuse):
    assert row[0] == cold[0], (row[0], cold[0])
    np.testing.assert_allclose(row[1], cold[1], rtol=2e-3, atol=4e-3)
    assert row[2] == reuse, (row[2], reuse)


def retired(log, generation):
    deadline = time.monotonic() + 10
    pattern = rf"qwen4 LoRA {generation} unloaded: (\d+) allocation bytes released, (\d+) -> (\d+) device bytes free"
    while time.monotonic() < deadline:
        if match := re.search(pattern, log.read_text(encoding="utf-8")):
            released, before, after = map(int, match.groups())
            assert released > 0 and before > 0 and after > 0, (released, before, after)
            print(f"PASS generation {generation} unload, {released} allocation bytes released, "
                  f"CUDA free bytes {before} -> {after}")
            return
        time.sleep(.025)
    raise AssertionError(f"generation {generation} did not release its GPU memory")


SETTINGS = {"TINTERO_QWEN4_PREFILL_CHUNK": "16", "TINTERO_QWEN4_FP32": "1",
            "TINTERO_QWEN4_CPU_REF": "0", "TINTERO_QWEN4_TOP20": "0",
            "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_ELASTIC": "0"}


def check(exe, root, with_draft):
    from qwen4_gpu_parity import build_mini_dflash2

    base, _, _, (a, b) = make_models(root)
    draft = build_mini_dflash2(root) if with_draft else None
    settings = dict(SETTINGS, TINTERO_QWEN4_FP32=str(int(not with_draft)))
    expected = {}
    for alias, adapter in (("base", None), ("a", a), ("b", b)):
        with server(exe, base, root, settings, adapter=adapter, draft=draft) as isolated:
            expected[alias] = chat(isolated, "base")
            if alias == "a":
                extended = chat(isolated, "base", PROMPT + EXTENSION)
    assert np.max(np.abs(expected["base"][1] - expected["a"][1])) > 1e-3
    assert np.max(np.abs(expected["a"][1] - expected["b"][1])) > 1e-3

    with server(exe, base, root, settings, cache=8, draft=draft) as active:
        engine, request, _, log = active
        pid = engine.proc.pid
        equal(chat(active, "base"), expected["base"], 0)
        load(active, "a", a)
        load(active, "b", b)
        status, models = request("/v1/models")
        assert status == 200 and [model["id"] for model in models["data"]] == ["base", "a", "b"]
        for alias, reused in (("a", 0), ("b", 0), ("a", len(PROMPT)), ("base", len(PROMPT))):
            equal(chat(active, alias), expected[alias], reused)
            print(f"PASS {alias} parity, {reused} cached tokens")
        boundary = (len(PROMPT) - 1) // 16 * 16
        equal(chat(active, "a", PROMPT + EXTENSION), extended, boundary)
        print(f"PASS extension reuses {boundary} tokens and processes its suffix")
        invalid = root / "invalid.gguf"
        invalid.write_bytes(a[0].read_bytes()[:64])
        load(active, "a", (invalid, 1), status=400)
        equal(chat(active, "a", PROMPT + EXTENSION), extended, len(PROMPT + EXTENSION))
        stock_a = a[0].read_bytes()
        replacement = root / "replacement.gguf"
        replacement.write_bytes(b[0].read_bytes())
        replacement.replace(a[0])
        equal(chat(active, "a", PROMPT + EXTENSION), extended, len(PROMPT + EXTENSION))
        load(active, "a", (a[0], b[1]))
        equal(chat(active, "a"), expected["b"], 0)
        retired(log, 1)

        engine.stream_gate = threading.Event()
        conn, resp = request("/v1/chat/completions", payload("a", stream=True), stream=True)
        try:
            assert engine.first_token.wait(10)
            code, _ = request(UNLOAD, {"lora_name": "a"})
            assert code == 200
            assert request("/v1/chat/completions", payload("a"))[0] == 404
        finally:
            engine.stream_gate.set()
        with resp:
            raw = resp.read()
        conn.close()
        assert b"[DONE]" in raw and engine.tokens == expected["b"][0]
        retired(log, 4)
        load(active, "b", (b[0], 0))
        equal(chat(active, "b"), expected["base"], 0)
        assert engine.proc.pid == pid and engine.proc.poll() is None
        print(f"PASS replacement, invalid load, and unload during streaming on engine PID {pid}")
        used = [int(n) for n in re.findall(r"qwen4 live prefix: \d+ reused, (\d+)/", log.read_text())]
        assert used and 0 < max(used) <= 8 << 20
        print(f"PASS archived prefix bytes, peak {max(used)} / {8 << 20}")

    a[0].write_bytes(stock_a)
    with server(exe, base, root, settings, cache=2, draft=draft) as active:
        load(active, "a", a)
        load(active, "b", b)
        for alias, reused in (("a", 0), ("a", len(PROMPT)), ("b", 0), ("a", 0)):
            equal(chat(active, alias), expected[alias], reused)
        print("PASS one-cache budget evicts A when B prefills")


def check_projection(exe, root, with_draft):
    from qwen4_gpu_parity import build_mini_dflash2

    width = 2048
    base, _, _, (a, b) = make_models(root, width=width, with_ple=False)
    draft = build_mini_dflash2(root, width=width) if with_draft else None
    directions = root / "synthetic directions.f32"
    np.random.default_rng(42).standard_normal((4, 2, width)).astype("<f4").tofile(directions)
    settings = dict(SETTINGS, TINTERO_QWEN4_FP32=str(int(not with_draft)),
                    QWEN4_ABLATE_VEC=str(directions), QWEN4_ABLATE_SITE="block",
                    QWEN4_ABLATE_RANK="2", QWEN4_ABLATE_LAYERS="1:4", QWEN4_ABLATE_SCALE="1.55")
    expected = {}
    for alias, adapter in (("a", a), ("b", b)):
        with server(exe, base, root, settings, adapter=adapter, draft=draft) as isolated:
            for mode in (False, True):
                expected[alias, mode] = chat(isolated, "base", ablate=mode)
        assert np.max(np.abs(expected[alias, False][1] - expected[alias, True][1])) > 1e-3
    with server(exe, base, root, settings, cache=24, draft=draft) as active:
        load(active, "a", a)
        load(active, "b", b)
        steps = [("a", False), ("a", True), ("b", True), ("b", False),
                 ("a", False), ("b", True), ("a", True)]
        for idx, (alias, mode) in enumerate(steps):
            equal(chat(active, alias, ablate=mode), expected[alias, mode], 0 if idx < 4 else len(PROMPT))
        print("PASS LoRA generations and projection modes keep independent prefixes and graphs")


def check_batch(exe, root, with_draft):
    from concurrent.futures import ThreadPoolExecutor
    from qwen4_gpu_parity import build_mini_dflash2

    base, _, _, (a, b) = make_models(root)
    draft = build_mini_dflash2(root) if with_draft else None
    settings = dict(SETTINGS, TINTERO_QWEN4_FP32=str(int(not with_draft)))
    prompts = {
        "base": PROMPT,
        "a": PROMPT,
        "b": PROMPT,
        "alt": PROMPT + EXTENSION,
    }
    expected = {}
    for alias, adapter in (("base", None), ("a", a), ("b", b)):
        with server(exe, base, root, settings, adapter=adapter, draft=draft) as isolated:
            expected[alias] = chat(isolated, "base", prompts[alias])[0]
            if alias == "a":
                expected["a_ext"] = chat(isolated, "base", prompts["alt"])[0]
    assert expected["base"] != expected["a"] or expected["a"] != expected["b"], expected

    with server(exe, base, root, settings, cache=16, draft=draft, batch=3) as active:
        engine, request, _, log = active
        assert engine.multi == 3 and engine.info.get("active_slots") == 3 and engine.info.get("live_lora") == 1, engine.info
        if with_draft:
            assert engine.info.get("dflash") == 1, engine.info
        load(active, "a", a)

        def call_chat(alias, prompt=PROMPT):
            status, body = request("/v1/chat/completions", payload(alias, prompt))
            assert status == 200 and body["model"] == alias, (alias, status, body)
            return list(body["choices"][0]["message"]["content"].encode("latin1"))

        # Concurrent base + adapter A while live-loading adapter B mid-stream, then running all 3 concurrently.
        engine.stream_gate_alias = "a"
        engine.stream_gate = threading.Event()
        conn_a, resp_a = request("/v1/chat/completions", payload("a", stream=True), stream=True)
        try:
            assert engine.first_token.wait(10)
            load(active, "b", b)
            with ThreadPoolExecutor(max_workers=2) as pool:
                fb = pool.submit(call_chat, "b")
                fx = pool.submit(call_chat, "base")
                got_b = fb.result(timeout=30)
                got_base = fx.result(timeout=30)
            assert got_b == expected["b"], (got_b, expected["b"])
            assert got_base == expected["base"], (got_base, expected["base"])
            code, _ = request(UNLOAD, {"lora_name": "a"})
            assert code == 200
            assert request("/v1/chat/completions", payload("a"))[0] == 404
        finally:
            engine.stream_gate.set()
            engine.stream_gate = None
            engine.stream_gate_alias = None
        with resp_a:
            raw_a = resp_a.read()
        conn_a.close()
        assert b"[DONE]" in raw_a
        retired(log, 1)

        # Reload A and run all 3 variants concurrently with identical prompts (verifies strict prefix isolation).
        load(active, "a", a)
        with ThreadPoolExecutor(max_workers=3) as pool:
            futs = [(alias, pool.submit(call_chat, alias)) for alias in ("base", "a", "b")]
            for alias, fut in futs:
                got = fut.result(timeout=30)
                assert got == expected[alias], (alias, got, expected[alias])
        widths = [int(x) for x in re.findall(r"gpu_batch_width=(\d+)", log.read_text(encoding="utf-8"))]
        assert max(widths, default=0) >= 2, f"batched live LoRA never reached gpu_batch_width>=2: {widths}"
        print(f"PASS batched live LoRA (B=3, dflash={int(with_draft)}, peak_width={max(widths)})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--dflash", action="store_true", help="repeat checks with a synthetic DFlash2 drafter")
    parser.add_argument("--projection", action="store_true", help="check request projection with generated directions")
    parser.add_argument("--batch", action="store_true", help="check concurrent batched live LoRA (with live load/unload)")
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="qwen4-live-lora-check-") as directory:
        run = check_projection if opts.projection else (check_batch if opts.batch else check)
        run(opts.engine.resolve(), Path(directory), opts.dflash)


if __name__ == "__main__":
    main()
