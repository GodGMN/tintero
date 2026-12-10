#!/usr/bin/env python3
"""Check the real Inkling HTTP live adapter path (attention + routed experts) on a CUDA device."""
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from gguf_reader import GGUFFile
from gguf_writer import GGUFWriter
from strata_tokenizer import Tokenizer
from serve.live_lora import LiveLora
from serve.server import ChatTemplate, Service, StrataEngine, serve

PROMPT = "The art club mixed red and blue paint."
EXTENSION = " Draw it."
LOAD = "/v1/load_lora_adapter"
UNLOAD = "/v1/unload_lora_adapter"


class RecordingEngine(StrataEngine):
    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.tokens = []
        for token in super().generate(ids, max_new, sampling, cancel, embeddings):
            if token is not None:
                self.tokens.append(int(token))
                if len(self.tokens) == 1 and self.stream_gate is not None:
                    self.first_token.set()
                    if not self.stream_gate.wait(15):
                        raise RuntimeError("test did not release its stream")
            yield token


def build_adapters(base_path: Path, root: Path):
    """Create two synthetic F16 LoRA GGUF adapters targeting the final physical layer's attention
    output projection and routed-expert groups so switching between base, A, and B clearly changes
    the logits while staying lightweight in VRAM."""
    model = GGUFFile(base_path)
    meta = model.metadata
    arch = meta["general.architecture"]
    prefix = "inkling2_loop." if arch == "inkling2_loop" else "inkling2."
    def meta_int(name: str) -> int:
        val = meta[prefix + name]
        return int(val[0] if isinstance(val, (list, tuple)) else val)

    last = meta_int("block_count") - 1
    C = meta_int("embedding_length")
    H = meta_int("attention.head_count")
    D = meta_int("attention.key_length")
    HD = H * D
    F = meta_int("expert_feed_forward_length")
    E = meta_int("expert_count")

    adapters = []
    for idx, (seed, scale, alpha) in enumerate([(101, 0.75, 4.0), (202, -0.5, 4.0)]):
        rng = np.random.default_rng(seed)
        rank = 2
        path = root / f"ik2-adapter-{idx}.gguf"
        w = GGUFWriter()
        w.add("general.type", "adapter")
        w.add("adapter.type", "lora")
        w.add("general.architecture", arch)
        w.add("adapter.lora.alpha", alpha, "f32")

        # Attention output projection on last layer: A [HD, r], B [r, C] in GGUF order
        oa = (rng.standard_normal((rank, HD)) * 0.08).astype("f4")
        ob = (rng.standard_normal((C, rank)) * 0.08).astype("f4")
        w.add_f16(f"blk.{last}.attn_output.weight.lora_a", oa, gguf_shape=[HD, rank])
        w.add_f16(f"blk.{last}.attn_output.weight.lora_b", ob, gguf_shape=[rank, C])

        # Routed experts on last layer: gate_up [C, r, E] / [r, 2F, E], down [F, r, E] / [r, C, E]
        gua = (rng.standard_normal((E, rank, C)) * 0.05).astype("f4")
        gub = (rng.standard_normal((E, 2 * F, rank)) * 0.05).astype("f4")
        w.add_f16(f"blk.{last}.ffn_gate_up_exps.weight.lora_a", gua, gguf_shape=[C, rank, E])
        w.add_f16(f"blk.{last}.ffn_gate_up_exps.weight.lora_b", gub, gguf_shape=[rank, 2 * F, E])

        da = (rng.standard_normal((E, rank, F)) * 0.05).astype("f4")
        db = (rng.standard_normal((E, C, rank)) * 0.05).astype("f4")
        w.add_f16(f"blk.{last}.ffn_down_exps.weight.lora_a", da, gguf_shape=[F, rank, E])
        w.add_f16(f"blk.{last}.ffn_down_exps.weight.lora_b", db, gguf_shape=[rank, C, E])

        w.write(path)
        adapters.append((path, scale))
    return adapters


@contextmanager
def server(exe: Path, base: Path, root: Path, tok, adapter=None, cache_mib=None, ctx=512):
    dump = root / "prompt-logits.bin"
    log = root / "engine.log"
    log.unlink(missing_ok=True)
    env = {
        **os.environ,
        "IK2_SERVE_DUMP_LOGITS": str(dump),
        "IK2_KV": "f16",
    }
    if cache_mib is not None:
        env["IK2_LIVE_LORA"] = "1"
        env["IK2_LORA_CACHE_MIB"] = str(cache_mib)
    else:
        env["IK2_LIVE_LORA"] = "0"
    args = ["--model", str(base), "--max-context", str(ctx), "--chunk", "64"]
    if adapter:
        path, scale = adapter
        args += ["--lora", f"{path}:{scale}"]
    engine = RecordingEngine(str(exe), args, env=env, log=str(log))
    engine.stream_gate = None
    engine.first_token = threading.Event()
    svc = Service(engine, tok, ChatTemplate(source="{{ messages[0].content }}"), model_name="base")
    svc.loop_guard = False
    svc.api_key = "ik2-live-fixture"
    svc.model_management = True
    if cache_mib is not None:
        svc.live_lora = LiveLora(svc, root)
    httpd = serve(svc, port=0)

    def request(path, data=None, stream=False):
        conn = http.client.HTTPConnection("127.0.0.1", httpd.server_port, timeout=180)
        conn.request(
            "GET" if data is None else "POST",
            path,
            None if data is None else json.dumps(data),
            {"Content-Type": "application/json", "Authorization": "Bearer ik2-live-fixture"},
        )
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


def payload(alias, prompt=PROMPT, max_tokens=8, **extra):
    return {
        "model": alias,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
        **extra,
    }


def chat(active, alias, prompt=PROMPT, max_tokens=8, **extra):
    engine, request, dump, _ = active
    dump.unlink(missing_ok=True)
    status, body = request("/v1/chat/completions", payload(alias, prompt, max_tokens=max_tokens, **extra))
    assert status == 200 and body["model"] == alias, (status, body)
    scores = np.fromfile(dump, dtype=np.float32)
    assert scores.size > 0 and np.isfinite(scores).all()
    return engine.tokens[:], scores, engine.last["reused"], engine.last["decode_ms"], engine.last["generated"]


def load(active, alias, adapter, status=200):
    _, request, _, _ = active
    path, scale = adapter
    code, body = request(LOAD, {"lora_name": alias, "lora_path": path.name, "scale": scale})
    assert code == status, (code, body)


def equal(row, cold, reuse):
    assert row[0] == cold[0], (row[0], cold[0])
    np.testing.assert_allclose(row[1], cold[1], rtol=2e-3, atol=4e-3)
    assert row[2] == reuse, f"expected reused={reuse}, got {row[2]}"


def wait_retired(log: Path, generation: int):
    deadline = time.monotonic() + 15
    pattern = rf"ik2 LoRA {generation} unloaded: (\d+) allocation bytes released, (\d+) -> (\d+) device bytes free"
    while time.monotonic() < deadline:
        if match := re.search(pattern, log.read_text(encoding="utf-8", errors="replace")):
            released, before, after = map(int, match.groups())
            assert released > 0 and before > 0 and after > 0, (released, before, after)
            print(f"PASS generation {generation} unload: {released} bytes released, VRAM free {before} -> {after}",
                  flush=True)
            return
        time.sleep(0.05)
    raise AssertionError(f"generation {generation} did not release its GPU memory")


def run_check(base: Path, exe: Path, root: Path, bench_tokens: int):
    tok = Tokenizer.from_metadata(GGUFFile(base).metadata)
    prompt_ids = tok.encode(PROMPT)
    ext_ids = tok.encode(PROMPT + EXTENSION)
    assert ext_ids[:len(prompt_ids)] == prompt_ids, (prompt_ids, ext_ids)
    prompt_len = len(prompt_ids)
    ext_len = len(ext_ids)
    a, b = build_adapters(base, root)
    expected = {}
    for alias, adapter in (("base", None), ("a", a), ("b", b)):
        with server(exe, base, root, tok, adapter=adapter) as isolated:
            expected[alias] = chat(isolated, "base")
            if alias == "a":
                extended = chat(isolated, "base", PROMPT + EXTENSION)
    diff_ba = float(np.max(np.abs(expected["base"][1] - expected["a"][1])))
    diff_ab = float(np.max(np.abs(expected["a"][1] - expected["b"][1])))
    print(f"cold logit diffs: max|base-A|={diff_ba:.4f}, max|A-B|={diff_ab:.4f} (prompt_len={prompt_len})", flush=True)
    assert diff_ba > 1e-2 and diff_ab > 1e-2

    with server(exe, base, root, tok, cache_mib=128) as active:
        engine, request, _, log = active
        assert engine.info.get("live_lora") == 1, engine.info
        pid = engine.proc.pid

        equal(chat(active, "base"), expected["base"], 0)
        load(active, "a", a)
        load(active, "b", b)
        status, models = request("/v1/models")
        assert status == 200 and [m["id"] for m in models["data"]] == ["base", "a", "b"], models

        # Alternate across generations: cold first time per generation, then cached on return!
        for alias, reused in (("a", 0), ("b", 0), ("a", prompt_len), ("base", prompt_len)):
            equal(chat(active, alias), expected[alias], reused)
            print(f"PASS {alias} parity, {reused} cached tokens", flush=True)

        # Prompt extension on A reuses exact prompt_len checkpoint and prefills only EXTENSION
        equal(chat(active, "a", PROMPT + EXTENSION), extended, prompt_len)
        print(f"PASS extension on A reused {prompt_len} tokens", flush=True)

        # Invalid GGUF load must fail with 400 and leave alias A intact
        invalid = root / "invalid.gguf"
        invalid.write_bytes(a[0].read_bytes()[:64])
        load(active, "a", (invalid, 1.0), status=400)
        equal(chat(active, "a", PROMPT + EXTENSION), extended, ext_len)

        # Replacing alias A atomically with B's weights creates a new generation & retires gen 1
        stock_a = a[0].read_bytes()
        replacement = root / "replacement.gguf"
        replacement.write_bytes(b[0].read_bytes())
        replacement.replace(a[0])
        # Old staged copy still serves before reload
        equal(chat(active, "a", PROMPT + EXTENSION), extended, ext_len)
        load(active, "a", (a[0], b[1]))
        equal(chat(active, "a"), expected["b"], 0)
        wait_retired(log, 1)

        # Unload during active streaming request preserves in-flight stream and frees VRAM afterwards
        engine.stream_gate = threading.Event()
        conn, resp = request("/v1/chat/completions", payload("a", stream=True), stream=True)
        try:
            assert engine.first_token.wait(30)
            code, _ = request(UNLOAD, {"lora_name": "a"})
            assert code == 200
            assert request("/v1/chat/completions", payload("a"))[0] == 404
        finally:
            engine.stream_gate.set()
        with resp:
            raw = resp.read()
        conn.close()
        assert b"[DONE]" in raw and engine.tokens == expected["b"][0]
        wait_retired(log, 4)

        # Scale 0 validates file and matches base model exactly
        load(active, "b", (b[0], 0.0))
        equal(chat(active, "b"), expected["base"], 0)
        assert engine.proc.pid == pid and engine.proc.poll() is None
        print(f"PASS replacement, invalid load, scale=0, and unload during streaming on PID {pid}", flush=True)

        # Measure decode tok/s overhead: base vs live adapter A (restored)
        a[0].write_bytes(stock_a)
        load(active, "a", a)
        # Warm up graphs for base and A
        chat(active, "base", max_tokens=4)
        _, _, _, base_ms, base_n = chat(active, "base", max_tokens=bench_tokens)
        chat(active, "a", max_tokens=4)
        _, _, _, lora_ms, lora_n = chat(active, "a", max_tokens=bench_tokens)
        base_tps = max(base_n - 1, 1) / max(base_ms / 1e3, 1e-6)
        lora_tps = max(lora_n - 1, 1) / max(lora_ms / 1e3, 1e-6)
        print(f"BENCH decode tok/s (base={base_n} tok, lora={lora_n} tok): base={base_tps:.1f} tok/s ({base_ms:.1f} ms), "
              f"live-lora={lora_tps:.1f} tok/s ({lora_ms:.1f} ms), ratio={lora_tps / base_tps:.3f}x", flush=True)
        used = [int(n) for n in re.findall(r"ik2 live prefix: \d+ reused, (\d+)/", log.read_text(encoding="utf-8", errors="replace"))]
        assert used and 0 < max(used) <= (128 << 20), used
        print(f"PASS archived prefix bytes: peak {max(used)} / {128 << 20}", flush=True)

    # Tight budget LRU eviction check: one archived prefix fits, two do not.
    with server(exe, base, root, tok, cache_mib=16) as tight:
        load(tight, "a", a)
        load(tight, "b", b)
        for alias, reused in (("a", 0), ("b", 0), ("base", 0), ("a", 0)):
            equal(chat(tight, alias), expected[alias], reused)
        print("PASS tight 16 MiB budget evicts LRU prefix", flush=True)

    # Budget eviction check: cache_mib=0 disables prefix reuse completely
    with server(exe, base, root, tok, cache_mib=0) as nocache:
        load(nocache, "a", a)
        equal(chat(nocache, "a"), expected["a"], 0)
        equal(chat(nocache, "a"), expected["a"], 0)
        print("PASS cache_mib=0 disables live prefix reuse", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("exe", type=Path)
    p.add_argument("--bench-tokens", type=int, default=64)
    opts = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="ik2-live-lora-check-") as d:
        run_check(opts.base.resolve(), opts.exe.resolve(), Path(d), opts.bench_tokens)


if __name__ == "__main__":
    main()
