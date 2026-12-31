"""SYCL tiny-LFM3 SETSCORE smoke test against the committed numpy reference.

Generates a random synthetic lfm3 GGUF (Q8_0 matrices + F32 norms/conv; no d1
data) with conv, full-attention, and sliding-window layers, starts the native
engine in serve --decision mode, sends SETSCORE v1 requests with multi-question
and lone-question sets, and compares every slot's full-vocab FP32 logits with
tools/lfm3_reference.py. Also checks INFO fields, decision_disabled without
--decision, determinism on repeat, and one invalid_request reply.
"""
from __future__ import annotations

import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from lfm3_reference import lfm3_forward  # noqa: E402
from qwen4_gpu_parity import (  # noqa: E402
    GGML_F32,
    GGML_Q8_0,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_BOOL,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    write_gguf,
)

ENGINE = Path(sys.argv[1]).resolve()
FLAGS = sys.argv[2:]


def quantize_q8_0(arr: np.ndarray) -> tuple[bytes, np.ndarray]:
    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[1] % 32:
        raise ValueError("Q8_0 needs [rows, width] with width % 32 == 0")
    rows, width = arr.shape
    blocks = arr.reshape(rows, width // 32, 32)
    out = bytearray()
    deq = np.empty_like(arr)
    for r in range(rows):
        for b in range(width // 32):
            blk = blocks[r, b]
            amax = float(np.max(np.abs(blk)))
            d = np.float16(amax / 127.0 if amax > 0 else 0.0)
            df = np.float32(d)
            scale = df if df != 0 else np.float32(1.0)
            q = np.rint(blk / scale).clip(-127, 127).astype(np.int8)
            out += d.tobytes() + q.tobytes()
            deq[r, b * 32:(b + 1) * 32] = df * q.astype(np.float32)
    return bytes(out), deq


def f32_bytes(arr: np.ndarray) -> bytes:
    return np.asarray(arr, dtype=np.float32).tobytes()


def build_model(tmp: Path, *, filename: str = "mini_lfm3.gguf",
                add_output_weight: bool = False, add_conv_bias: bool = False,
                sliding_window_override: int | None = None):
    rng = np.random.default_rng(20261230)
    vocab, dim, ff = 64, 256, 256
    heads, kv_heads, head_dim = 2, 1, 128
    n_layers = 4
    kinds = ["conv", "full", "conv", "swa"]
    layer_types = ["conv", "full_attention", "conv", "sliding_attention"]
    window, conv_k, eps = 8, 4, 1e-5
    if sliding_window_override is not None:
        window = sliding_window_override
    rope_full, rope_swa = 1_000_000.0, 10_000.0
    rope_freqs = [1.0] * 32 + [1e30] * 32

    weights = {}
    tensors = []

    def add_f32(name: str, arr: np.ndarray, shape_ne: tuple[int, ...]):
        arr = np.asarray(arr, dtype=np.float32)
        weights[name] = arr
        tensors.append((name, shape_ne, GGML_F32, f32_bytes(arr)))

    def add_q8(name: str, arr: np.ndarray):
        arr = np.asarray(arr, dtype=np.float32)
        raw, deq = quantize_q8_0(arr)
        weights[name] = deq
        tensors.append((name, (arr.shape[1], arr.shape[0]), GGML_Q8_0, raw))

    def mat(rows, width, scale=0.08):
        return (rng.standard_normal((rows, width)) * scale).astype(np.float32)

    def norm(n):
        return (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)

    add_q8("token_embd.weight", mat(vocab, dim, 0.15))
    if add_output_weight:
        add_q8("output.weight", mat(vocab, dim, 0.15))
    add_f32("output_norm.weight", norm(dim), (dim,))
    add_f32("rope_freqs.weight", np.asarray(rope_freqs, dtype=np.float32), (head_dim // 2,))

    for i, kind in enumerate(kinds):
        p = f"blk.{i}."
        add_f32(p + "attn_norm.weight", norm(dim), (dim,))
        add_f32(p + "post_attention_norm.weight", norm(dim), (dim,))
        add_f32(p + "ffn_norm.weight", norm(dim), (dim,))
        add_f32(p + "post_ffw_norm.weight", norm(dim), (dim,))
        add_q8(p + "ffn_gate.weight", mat(ff, dim))
        add_q8(p + "ffn_up.weight", mat(ff, dim))
        add_q8(p + "ffn_down.weight", mat(dim, ff))
        if kind == "conv":
            add_f32(p + "shortconv.conv.weight",
                    (rng.standard_normal((dim, conv_k)) * 0.3).astype(np.float32), (conv_k, dim))
            if add_conv_bias and i == 0:
                add_f32(p + "shortconv.conv.bias", np.zeros((dim,), dtype=np.float32), (dim,))
            add_q8(p + "shortconv.in_proj.weight", mat(3 * dim, dim))
            add_q8(p + "shortconv.out_proj.weight", mat(dim, dim))
        else:
            add_q8(p + "attn_q.weight", mat(heads * head_dim, dim))
            add_q8(p + "attn_k.weight", mat(kv_heads * head_dim, dim))
            add_q8(p + "attn_v.weight", mat(kv_heads * head_dim, dim))
            add_q8(p + "attn_output.weight", mat(dim, heads * head_dim))
            add_q8(p + "attn_gate.weight", mat(heads, dim))
            add_f32(p + "attn_q_norm.weight", norm(head_dim), (head_dim,))
            add_f32(p + "attn_k_norm.weight", norm(head_dim), (head_dim,))

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "lfm3"),
        ("lfm3.block_count", GGUF_TYPE_UINT32, n_layers),
        ("lfm3.context_length", GGUF_TYPE_UINT32, 256),
        ("lfm3.embedding_length", GGUF_TYPE_UINT32, dim),
        ("lfm3.feed_forward_length", GGUF_TYPE_UINT32, ff),
        ("lfm3.attention.head_count", GGUF_TYPE_UINT32, heads),
        ("lfm3.attention.head_count_kv", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [0, 1, 0, 1])),
        ("lfm3.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("lfm3.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("lfm3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, eps),
        ("lfm3.attention.sliding_window", GGUF_TYPE_UINT32, window),
        ("lfm3.attention.sliding_window_pattern", GGUF_TYPE_ARRAY,
         (GGUF_TYPE_BOOL, [False, False, False, True])),
        ("lfm3.shortconv.l_cache", GGUF_TYPE_UINT32, conv_k),
        ("lfm3.rope.freq_base", GGUF_TYPE_FLOAT32, rope_full),
        ("lfm3.rope.freq_base_swa", GGUF_TYPE_FLOAT32, rope_swa),
        ("lfm3.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 0),
    ]
    path = tmp / filename
    write_gguf(path, kvs, tensors)
    cfg = {
        "dim": dim, "ff": ff, "heads": heads, "kv_heads": kv_heads,
        "head_dim": head_dim, "norm_eps": eps, "window": window,
        "conv_kernel": conv_k, "layer_kinds": kinds,
        "rope_full": rope_full, "rope_swa": rope_swa, "rope_freqs": rope_freqs,
    }
    return path, weights, cfg, vocab


def set_line(rid: str, prefix: list[int], sets: list[dict]) -> str:
    def ids(xs):
        return ",".join(map(str, xs)) if xs else "-"
    parts = [f"SETSCORE rid={rid} v=1 prefix={ids(prefix)}"]
    for s in sets:
        cands = ";".join(ids(c) for c in s["candidates"])
        parts.append(
            f"set={ids(s['q_lens'])}/{ids(s['slots'])}/{cands}/{ids(s['suffix'])}"
        )
    return " ".join(parts)


def engine_env():
    env = dict(os.environ)
    if path := os.environ.get("ONEAPI_DEVICE_SELECTOR"):
        env["ONEAPI_DEVICE_SELECTOR"] = path
    else:
        env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"
    return env


def start(model: Path, decision: bool):
    args = [str(ENGINE), "--model", str(model), "--max-context", "256", "--serve", *FLAGS]
    if decision:
        args.append("--decision")
    return subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True, bufsize=1, env=engine_env())


def expect_refusal(model: Path, needle: str):
    proc = subprocess.run(
        [str(ENGINE), "--model", str(model), "--max-context", "256", "--serve"],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, timeout=60, env=engine_env())
    if proc.returncode == 0 or "READY" in proc.stdout or "INFO " in proc.stdout:
        raise AssertionError(f"engine did not refuse {model}: rc={proc.returncode} "
                             f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
    if needle not in proc.stderr:
        raise AssertionError(f"refusal of {model} missing {needle!r}: {proc.stderr!r}")
    return proc.stderr.strip()


def read_ready(proc):
    info = None
    for line in proc.stdout:
        text = line.rstrip("\r\n")
        if text.startswith("INFO "):
            info = dict(f.split("=", 1) for f in text.split()[1:] if "=" in f)
        elif text.startswith("READY"):
            return info
    raise RuntimeError("engine exited before READY: " + (proc.stderr.read() if proc.stderr else ""))


def request(proc, line: str):
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    lines = []
    for raw in proc.stdout:
        text = raw.strip()
        lines.append(text)
        if text.startswith("SDONE") or text.startswith("SERR"):
            return lines
    raise RuntimeError("engine exited during SETSCORE")


def parse_sl(lines, sets_spec):
    out = []
    for s_idx, s in enumerate(sets_spec):
        slots = []
        for k, cands in enumerate(s["candidates"]):
            tag = f"SL "
            found = [l for l in lines if l.startswith(tag) and l.split()[2] == str(s_idx)
                     and l.split()[3] == str(k)]
            if len(found) != 1:
                raise AssertionError(f"missing/duplicate SL for set {s_idx} slot {k}")
            vals = [float.fromhex(x) for x in found[0].split()[4].split(",")]
            if len(vals) != len(cands):
                raise AssertionError("candidate count mismatch")
            slots.append(vals)
        out.append(slots)
    return out


def main(name: str = "sycl_lfm3") -> int:
    with tempfile.TemporaryDirectory(prefix="sycl-lfm3-smoke-") as td:
        tmp = Path(td)
        model, weights, cfg, vocab = build_model(tmp)

        # Strict GGUF checks: untied output.weight, shortconv conv bias, and a
        # sliding_window outside 0 < window <= context_length must all be refused.
        for label, kwargs, needle in (
            ("output.weight", {"add_output_weight": True}, "output.weight"),
            ("conv bias", {"add_conv_bias": True}, "shortconv"),
            ("bad window", {"sliding_window_override": 257}, "sliding_window"),
        ):
            filename = "negative_" + label.replace(" ", "_").replace(".", "_") + ".gguf"
            neg, _, _, _ = build_model(tmp, filename=filename, **kwargs)
            err = expect_refusal(neg, needle)
            print(f"[PASS] refuses {label}: {err}")
        all_ids = list(range(vocab))
        prefix = [1, 5, 9, 2, 7, 3]
        set_a = {
            "suffix": [4, 8, 1, 6, 9, 2, 5],
            "q_lens": [4, 3],
            "slots": [8, 9, 12],
            "candidates": [all_ids, all_ids, all_ids],
        }
        set_b = {
            "suffix": [11, 3, 4, 8, 2],
            "q_lens": [5],
            "slots": [10],
            "candidates": [all_ids],
        }
        sets_spec = [set_a, set_b]

        # Flag-off behaviour: INFO has no setscore fields, SETSCORE gets decision_disabled.
        proc = start(model, decision=False)
        try:
            info = read_ready(proc)
            if "setscore_v" in info or info.get("decision") == "1":
                raise AssertionError(f"flag-off INFO advertises decision: {info}")
            reply = request(proc, set_line("1", prefix, [set_b]))
            if len(reply) != 1 or not reply[0].startswith("SERR 1 decision_disabled "):
                raise AssertionError(f"flag-off SETSCORE reply: {reply}")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        print("[PASS] flag off rejects SETSCORE with decision_disabled")

        proc = start(model, decision=True)
        try:
            info = read_ready(proc)
            for key in ("decision", "setscore_v", "attention", "setscore_max_questions",
                        "setscore_max_slots", "setscore_max_candidates", "setscore_max_sets",
                        "setscore_max_tokens", "ctx"):
                if key not in info:
                    raise AssertionError(f"decision INFO missing {key}: {info}")
            if info["setscore_v"] != "1" or info["attention"] != "set" or info["ctx"] != "256":
                raise AssertionError(f"unexpected INFO: {info}")

            rid = "7"
            lines = request(proc, set_line(rid, prefix, sets_spec))
            if not lines[-1].startswith(f"SDONE {rid} sets=2 prefix_tokens={len(prefix)} set_tokens=12 "):
                raise AssertionError(f"SDONE mismatch: {lines[-1]}")
            actual = parse_sl(lines, sets_spec)
            for s_idx, s in enumerate(sets_spec):
                tokens = prefix + s["suffix"]
                expected = lfm3_forward(weights, cfg, tokens, len(prefix), s["q_lens"], s["slots"])
                got = np.asarray(actual[s_idx], dtype=np.float32)
                err = float(np.max(np.abs(got - expected)))
                print(f"set {s_idx} max_abs_error={err:.3e}")
                if not np.isfinite(got).all() or err > 2e-3:
                    raise AssertionError(f"set {s_idx} logits differ: max error {err}")
            print("[PASS] SETSCORE logits match numpy reference")

            # Repeat in the same process must be bit-identical (no state leakage).
            lines2 = request(proc, set_line("8", prefix, sets_spec))
            actual2 = parse_sl(lines2, sets_spec)
            if [[float(x) for x in slot] for st in actual for slot in st] != \
               [[float(x) for x in slot] for st in actual2 for slot in st]:
                raise AssertionError("repeat SETSCORE logits changed")
            print("[PASS] repeat SETSCORE bit-identical")

            bad = [{"suffix": [4, 8], "q_lens": [2], "slots": [6],
                    "candidates": [[0, 1]]}]
            reply = request(proc, set_line("9", prefix, bad))
            if len(reply) != 1 or not reply[0].startswith("SERR 9 invalid_request "):
                raise AssertionError(f"slot-at-last-token rejection failed: {reply}")
            # Engine still answers a valid request after an error.
            lines3 = request(proc, set_line("10", prefix, [set_b]))
            parse_sl(lines3, [set_b])
            print("[PASS] invalid_request and recovery")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            proc.wait(timeout=10)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
    print(f"{name} smoke passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
