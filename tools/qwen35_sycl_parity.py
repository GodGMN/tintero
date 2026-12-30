#!/usr/bin/env python3
"""Compare the SYCL qwen35 engine with the FP32 host reference on a dense qwen35 model.

Builds synthetic dense qwen35 GGUFs (no hyper-connections, experts, PLE or sparse attention;
one full-attention layer every four blocks and a GatedDeltaNet layer with SiLU output gate
elsewhere; block_count counts an absent MTP block) with the requested matrix formats, then
compares prompt logits and greedy tokens of the SYCL engine on the Intel GPU against the
engine's explicit scalar reference (``--scalar-reference``). The GPU line must report the
Intel GPU and no host layer fallbacks.

With ``--model`` it runs the same comparison on an external qwen35 GGUF (for example the
Decider Q8_0 or Q4_K_M file) for explicit token-ID prompts, and decodes the greedy tokens
with the model's own tokenizer.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from qwen4_gpu_parity import (  # noqa: E402
    GGML_BF16, GGML_F32, GGML_Q4_K, GGML_Q6_K, GGML_Q8_0,
    GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32,
    make_quant_bytes, write_gguf,
)

TYPES = {
    "F32": GGML_F32,
    "BF16": GGML_BF16,
    "Q8_0": GGML_Q8_0,
    "Q4_K": GGML_Q4_K,
    "Q6_K": GGML_Q6_K,
}


def build_qwen35(tmpdir: Path, qtype: int, filename: str, *, ctx_len: int = 1024,
                 attn_head_dim: int = 256, attn_heads: int = 6) -> Path:
    """Four dense qwen35 blocks (three GDN, one full attention), block_count=5 with one absent MTP block."""
    rng = np.random.default_rng(35)
    width, ff_dim, vocab = 256, 512, 128
    attn_kv_heads = 2
    ssm_key_heads, ssm_val_heads, ssm_dim, ssm_taps = 2, 6, 128, 4
    ssm_kw, ssm_vw = ssm_key_heads * ssm_dim, ssm_val_heads * ssm_dim
    ssm_ch = 2 * ssm_kw + ssm_vw
    rope_dim = 64
    n_layers = 4

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen35"),
        ("qwen35.block_count", GGUF_TYPE_UINT32, n_layers + 1),
        ("qwen35.nextn_predict_layers", GGUF_TYPE_UINT32, 1),
        ("qwen35.context_length", GGUF_TYPE_UINT32, ctx_len),
        ("qwen35.embedding_length", GGUF_TYPE_UINT32, width),
        ("qwen35.feed_forward_length", GGUF_TYPE_UINT32, ff_dim),
        ("qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen35.attention.head_count", GGUF_TYPE_UINT32, attn_heads),
        ("qwen35.attention.head_count_kv", GGUF_TYPE_UINT32, attn_kv_heads),
        ("qwen35.attention.key_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen35.attention.value_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen35.full_attention_interval", GGUF_TYPE_UINT32, 4),
        ("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        ("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen35.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [11, 11, 10, 0])),
        ("qwen35.ssm.state_size", GGUF_TYPE_UINT32, ssm_dim),
        ("qwen35.ssm.group_count", GGUF_TYPE_UINT32, ssm_key_heads),
        ("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_val_heads),
        ("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, ssm_vw),
        ("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_taps),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 127),
    ]
    tensors = []

    def add(name, shape_ne, kind, scale=0.04):
        tensors.append((name, shape_ne, kind, make_quant_bytes(rng, shape_ne, kind, scale)))

    def add_f32(name, shape_ne, scale=0.1):
        tensors.append((name, shape_ne, GGML_F32, make_quant_bytes(rng, shape_ne, GGML_F32, scale)))

    def add_norm(name, n):
        arr = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)
        tensors.append((name, (n,), GGML_F32, arr.tobytes()))

    add("token_embd.weight", (width, vocab), qtype, 0.1)
    add("output.weight", (width, vocab), qtype, 0.08)
    add_norm("output_norm.weight", width)
    for i in range(n_layers):
        p = f"blk.{i}."
        add_norm(p + "attn_norm.weight", width)
        add_norm(p + "post_attention_norm.weight", width)
        if (i + 1) % 4 != 0:
            add(p + "attn_qkv.weight", (width, ssm_ch), qtype)
            add(p + "attn_gate.weight", (width, ssm_vw), qtype)
            add(p + "ssm_beta.weight", (width, ssm_val_heads), qtype)
            add(p + "ssm_alpha.weight", (width, ssm_val_heads), qtype)
            add(p + "ssm_out.weight", (ssm_vw, width), qtype)
            add_f32(p + "ssm_dt.bias", (ssm_val_heads,), 0.1)
            a_arr = (-rng.uniform(0.1, 0.8, size=ssm_val_heads)).astype(np.float32)
            tensors.append((p + "ssm_a", (ssm_val_heads,), GGML_F32, a_arr.tobytes()))
            add_norm(p + "ssm_norm.weight", ssm_dim)
            add_f32(p + "ssm_conv1d.weight", (ssm_taps, ssm_ch), 0.1)
        else:
            add(p + "attn_q.weight", (width, 2 * attn_heads * attn_head_dim), qtype)
            add(p + "attn_k.weight", (width, attn_kv_heads * attn_head_dim), qtype)
            add(p + "attn_v.weight", (width, attn_kv_heads * attn_head_dim), qtype)
            add(p + "attn_output.weight", (attn_heads * attn_head_dim, width), qtype)
            add_norm(p + "attn_q_norm.weight", attn_head_dim)
            add_norm(p + "attn_k_norm.weight", attn_head_dim)
        add(p + "ffn_gate.weight", (width, ff_dim), qtype)
        add(p + "ffn_up.weight", (width, ff_dim), qtype)
        add(p + "ffn_down.weight", (ff_dim, width), qtype)

    path = tmpdir / filename
    write_gguf(path, kvs, tensors)
    return path


def run_engine(engine: Path, model: Path, prompt: list[int], gen: int, *, reference: bool,
               cache_mib: int, preload: bool, max_context: int | None, timeout: int):
    with tempfile.TemporaryDirectory(prefix="qwen35-sycl-") as td:
        dump = Path(td) / "logits.f32"
        env = dict(os.environ, TINTERO_QWEN4_DUMP_LOGITS=str(dump))
        if not reference and not env.get("ONEAPI_DEVICE_SELECTOR"):
            env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"
        cmd = [str(engine), "--model", str(model), "--tokens", ",".join(map(str, prompt)),
               "--gen", str(gen)]
        if max_context:
            cmd += ["--max-context", str(max_context)]
        if reference:
            cmd += ["--scalar-reference"]
        else:
            cmd += ["--cache-mib", str(cache_mib)]
            if preload:
                cmd += ["--preload-projections"]
        result = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=timeout)
        if result.returncode:
            raise RuntimeError(f"engine failed rc={result.returncode} ({' '.join(cmd)}):\n{result.stderr.strip()}")
        line = next(l for l in result.stdout.splitlines() if l.startswith("generated:"))
        ids = [int(x) for x in line.split(":")[1].split()]
        logits = np.fromfile(dump, dtype=np.float32).reshape(gen, -1)
        return ids, logits, result.stdout, result.stderr


def check_gpu_line(stderr: str):
    if not re.search(r"SYCL Intel GPU Intel\(R\)", stderr):
        raise AssertionError(f"Engine did not report the Intel GPU device:\n{stderr}")
    if "backend=level_zero" not in stderr:
        raise AssertionError(f"Engine did not select the Level Zero backend:\n{stderr}")
    if re.search(r"SYCL qwen35 (host layer fallback|host call:|runtime host call)", stderr):
        raise AssertionError(f"Engine used a host layer at runtime:\n{stderr}")
    if not re.search(r"arch=qwen35 host_layers=0 host_layer_list=none host_calls=0 allow_host_layers=0",
                     stderr):
        raise AssertionError(f"Missing qwen35 capability line:\n{stderr}")
    match = re.search(r"SYCL qwen35 host_layers=(\d+) host_calls=(\d+)", stderr)
    if not match or int(match.group(1)) != 0 or int(match.group(2)) != 0:
        raise AssertionError(f"Missing or nonzero static host_layers/host_calls:\n{stderr}")


def compare_row(label: str, model_name: str, prompt_len: int, gen: int, ref_ids, ref_logits,
                gpu_ids, gpu_logits, stdout: str, stderr: str, tolerance: float, decode=None):
    check_gpu_line(stderr)
    diff = np.abs(ref_logits.astype(np.float64) - gpu_logits.astype(np.float64))
    prompt_diff = diff[0]
    argmax_ref = ref_logits.argmax(axis=1)
    argmax_gpu = gpu_logits.argmax(axis=1)
    argmax_rows = int(np.sum(argmax_ref == argmax_gpu))
    greedy = int(sum(a == b for a, b in zip(ref_ids, gpu_ids)))
    ok = (float(diff.max()) < tolerance and greedy == gen and argmax_rows == gen)
    text = ""
    if decode is not None:
        text = decode(gpu_ids)
    print(f"{'PASS' if ok else 'FAIL'} {label} {model_name} prompt={prompt_len} gen={gen}: "
          f"prompt_max={prompt_diff.max():.3e} prompt_mean={prompt_diff.mean():.3e} "
          f"prompt_argmax={int(argmax_ref[0] == argmax_gpu[0])} "
          f"all_max={diff.max():.3e} all_mean={diff.mean():.3e} "
          f"argmax_rows={argmax_rows}/{gen} greedy_tokens={greedy}/{gen}"
          + (f" text={text!r}" if decode is not None else ""))
    if not ok:
        print("  ref ids:", ref_ids)
        print("  gpu ids:", gpu_ids)
        print("  stderr:", stderr.strip())
    return ok, {
        "label": label, "model": model_name, "prompt_len": prompt_len, "gen": gen,
        "prompt_max": float(prompt_diff.max()), "prompt_mean": float(prompt_diff.mean()),
        "prompt_argmax": int(argmax_ref[0] == argmax_gpu[0]),
        "all_max": float(diff.max()), "all_mean": float(diff.mean()),
        "argmax_rows": argmax_rows, "greedy_tokens": greedy, "ok": ok,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("engine", type=Path)
    parser.add_argument("--weight-types", default="F32,BF16,Q8_0,Q4_K,Q6_K",
                        help="comma-separated synthetic matrix formats")
    parser.add_argument("--prompt-lengths", default="6,40,260",
                        help="comma-separated synthetic prompt lengths (260 crosses a 256-token chunk)")
    parser.add_argument("--gen", type=int, default=6)
    parser.add_argument("--cache-mib", type=int, default=512)
    parser.add_argument("--max-context", type=int, default=None)
    parser.add_argument("--timeout", type=int, default=1200)
    parser.add_argument("--no-preload", action="store_true")
    parser.add_argument("--max-diff", type=float, default=0.01)
    parser.add_argument("--narrow-refusal-check", action="store_true",
                        help="check the static load-time refusal and --allow-host-layers path with 64-channel attention heads")
    parser.add_argument("--model", type=Path, help="external qwen35 GGUF instead of synthetic models")
    parser.add_argument("--prompts", default="", help="semicolon-separated explicit token-ID prompts")
    args = parser.parse_args()
    engine = args.engine.resolve()
    tolerance = args.max_diff
    preload = not args.no_preload
    ok = True
    rows = []

    if args.narrow_refusal_check:
        with tempfile.TemporaryDirectory(prefix="qwen35-sycl-narrow-") as td:
            tmp = Path(td)
            model = build_qwen35(tmp, TYPES["Q8_0"], "mini_qwen35_narrow.gguf",
                                 attn_head_dim=64, attn_heads=4)
            prompt = [(i * 7 + 3) % 120 for i in range(6)]
            base = [str(engine), "--model", str(model), "--tokens", ",".join(map(str, prompt)),
                    "--gen", "6", "--cache-mib", str(args.cache_mib)]
            if preload:
                base.append("--preload-projections")
            env = dict(os.environ)
            if not env.get("ONEAPI_DEVICE_SELECTOR"):
                env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"
            result = subprocess.run(base, capture_output=True, text=True, timeout=args.timeout, env=env)
            refused_ok = (result.returncode != 0 and "refusing to start" in result.stderr and
                          "blk.3.attention" in result.stderr and
                          not re.search(r"host_calls=[1-9]", result.stderr) and
                          "READY" not in result.stdout and "INFO" not in result.stdout)
            print(f"[{'PASS' if refused_ok else 'FAIL'}] narrow refusal rc={result.returncode}: {result.stderr.strip()!r}")
            allowed = subprocess.run([*base, "--allow-host-layers"], capture_output=True, text=True,
                                     timeout=args.timeout, env=env)
            static = re.search(r"arch=qwen35 host_layers=(\d+) host_layer_list=(\w[\w.,]*)", allowed.stderr)
            calls = re.search(r"SYCL qwen35 host_layers=(\d+) host_calls=(\d+)", allowed.stderr)
            allowed_ok = (allowed.returncode == 0 and bool(static) and static.group(1) == "1" and
                          static.group(2) == "blk.3.attention" and
                          "backend=level_zero" in allowed.stderr and bool(calls) and
                          calls.group(1) == "1" and int(calls.group(2)) > 0 and
                          "SYCL qwen35 host call: blk.3.attention" in allowed.stderr)
            print(f"[{'PASS' if allowed_ok else 'FAIL'}] narrow allow rc={allowed.returncode}: "
                  f"static={static.groups() if static else None} calls={calls.groups() if calls else None}")
            if not allowed_ok:
                print("  stderr:", allowed.stderr.strip())
            print("ALL PASS" if refused_ok and allowed_ok else "SOME FAILED")
            sys.exit(0 if refused_ok and allowed_ok else 1)

    if args.model:
        model = args.model.resolve()
        prompts = [[int(x) for x in p.split(",") if x.strip()] for p in args.prompts.split(";") if p.strip()]
        if not prompts:
            raise SystemExit("--model requires --prompts as semicolon-separated token-ID lists")
        decode = None
        try:
            from strata_tokenizer import Tokenizer
            tokenizer = Tokenizer.from_gguf(model)
            decode = tokenizer.decode
        except Exception as exc:
            print(f"note: no tokenizer decoded: {exc}")
        for prompt in prompts:
            ref_ids, ref_logits, _, ref_err = run_engine(
                engine, model, prompt, args.gen, reference=True, cache_mib=args.cache_mib,
                preload=preload, max_context=args.max_context, timeout=args.timeout)
            gpu_ids, gpu_logits, _, gpu_err = run_engine(
                engine, model, prompt, args.gen, reference=False, cache_mib=args.cache_mib,
                preload=preload, max_context=args.max_context, timeout=args.timeout)
            passed, row = compare_row("external", model.name, len(prompt), args.gen, ref_ids, ref_logits,
                                      gpu_ids, gpu_logits, "", gpu_err, tolerance, decode)
            rows.append(row)
            ok &= passed
        print("ALL PASS" if ok else "SOME FAILED")
        sys.exit(0 if ok else 1)

    prompt_lengths = [int(x) for x in args.prompt_lengths.split(",") if x.strip()]
    weight_types = [x.strip() for x in args.weight_types.split(",") if x.strip()]
    with tempfile.TemporaryDirectory(prefix="qwen35-sycl-synthetic-") as td:
        tmp = Path(td)
        for label in weight_types:
            if label not in TYPES:
                raise SystemExit(f"unknown weight type {label}; choose from {','.join(TYPES)}")
            model = build_qwen35(tmp, TYPES[label], f"mini_qwen35_{label}.gguf")
            for length in prompt_lengths:
                prompt = [(i * 7 + 3) % 120 for i in range(length)]
                ref_ids, ref_logits, _, _ = run_engine(
                    engine, model, prompt, args.gen, reference=True, cache_mib=args.cache_mib,
                    preload=False, max_context=args.max_context, timeout=args.timeout)
                gpu_ids, gpu_logits, _, gpu_err = run_engine(
                    engine, model, prompt, args.gen, reference=False, cache_mib=args.cache_mib,
                    preload=preload, max_context=args.max_context, timeout=args.timeout)
                passed, row = compare_row(label, model.name, length, args.gen, ref_ids, ref_logits,
                                          gpu_ids, gpu_logits, "", gpu_err, tolerance)
                rows.append(row)
                ok &= passed
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
