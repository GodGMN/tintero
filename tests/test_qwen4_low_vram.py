#!/usr/bin/env python3
"""Regression tests for Qwen4 low-VRAM budget enforcement and OOM recovery.

Verifies that:
1. A MoE + DFlash2 model whose dense weights exceed the remaining VRAM budget
   after reserve is rejected at startup with an explicit insufficient-memory
   error rather than partially uploading weights and faulting on host pointers.
2. A dense Qwen3.5 model whose dense weights exceed the remaining VRAM budget
   is rejected with an explicit insufficient-memory error instead of loading
   0.00 GiB on GPU.
3. Right above the VRAM budget threshold, the engine starts with PLE on host
   and completes generation cleanly without illegal memory accesses.

Exit code 77 means NumPy or a usable engine binary is not available.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_interactive_serve(cmd: list[str], env: dict[str, str], lines: list[str], timeout: float = 60.0):
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        env=env,
        cwd=str(ROOT),
    )
    out_lines: list[str] = []
    try:
        for line in proc.stdout:
            out_lines.append(line.rstrip("\n"))
            if line.startswith("READY "):
                break
        else:
            stderr = proc.stderr.read()
            proc.wait(timeout=15)
            return proc.returncode, out_lines, stderr

        for req in lines:
            proc.stdin.write(req + "\n")
            proc.stdin.flush()
            for line in proc.stdout:
                out_lines.append(line.rstrip("\n"))
                if line.startswith("DONE "):
                    break
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.stdin.close()
        for line in proc.stdout:
            out_lines.append(line.rstrip("\n"))
        stderr = proc.stderr.read()
        proc.wait(timeout=timeout)
        return proc.returncode, out_lines, stderr
    except Exception:
        proc.kill()
        raise


def build_large_selector_dflash2(tmpdir: Path, *, width: int = 256, vocab: int = 32768, sel_rank: int = 128) -> Path:
    import numpy as np

    sys.path.insert(0, str(ROOT / "tools"))
    from qwen4_gpu_parity import (
        GGML_F32,
        GGML_Q8_0,
        GGUF_TYPE_ARRAY,
        GGUF_TYPE_BOOL,
        GGUF_TYPE_FLOAT32,
        GGUF_TYPE_INT32,
        GGUF_TYPE_STRING,
        GGUF_TYPE_UINT32,
        make_quant_bytes,
        write_gguf,
    )

    rng = np.random.default_rng(1337)
    conv_k = 2
    conv_g = 16
    dyn_dim = 2 * conv_k * (width // conv_g)
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("dflash.block_count", GGUF_TYPE_UINT32, 2),
        ("dflash.block_size", GGUF_TYPE_UINT32, 8),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, width),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, 512),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, 4),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, 2),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, 64),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, 64),
        ("dflash.attention.causal", GGUF_TYPE_BOOL, True),
        ("dflash.attention.sliding_window", GGUF_TYPE_UINT32, 32),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, 64),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, 1e7),
        ("dflash.conv_kernel_size", GGUF_TYPE_UINT32, conv_k),
        ("dflash.conv_group_size", GGUF_TYPE_UINT32, conv_g),
        ("dflash.selector_rank", GGUF_TYPE_UINT32, sel_rank),
        ("dflash.selector_top_k", GGUF_TYPE_UINT32, 16),
        ("dflash.logit_scale", GGUF_TYPE_FLOAT32, 1.0),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [1, 3])),
        ("tokenizer.ggml.mask_token_id", GGUF_TYPE_UINT32, 126),
    ]
    tensors = []

    def add(name: str, shape_ne: tuple[int, ...], qtype: int, scale: float = 0.05) -> None:
        tensors.append((name, shape_ne, qtype, make_quant_bytes(rng, shape_ne, qtype, scale)))

    add("fc.weight", (2 * width, width), GGML_Q8_0, 0.05)
    add("enc.output_norm.weight", (width,), GGML_F32, 0.5)
    add("output_norm.weight", (width,), GGML_F32, 0.5)
    add("selector_hidden.weight", (width, sel_rank), GGML_Q8_0, 0.05)
    add("selector_predecessor.weight", (sel_rank, vocab), GGML_Q8_0, 0.05)
    add("selector_successor.weight", (sel_rank, vocab), GGML_Q8_0, 0.05)
    for il in range(2):
        dp = f"blk.{il}."
        add(dp + "attn_norm.weight", (width,), GGML_F32, 0.5)
        add(dp + "attn_conv_base", (width, conv_k, 2), GGML_F32, 0.2)
        add(dp + "attn_conv_proj.weight", (width, dyn_dim), GGML_Q8_0, 0.05)
        add(dp + "attn_q.weight", (width, 256), GGML_Q8_0, 0.05)
        add(dp + "attn_k.weight", (width, 128), GGML_Q8_0, 0.05)
        add(dp + "attn_v.weight", (width, 128), GGML_Q8_0, 0.05)
        add(dp + "attn_output.weight", (256, width), GGML_Q8_0, 0.05)
        add(dp + "attn_q_norm.weight", (64,), GGML_F32, 0.5)
        add(dp + "attn_k_norm.weight", (64,), GGML_F32, 0.5)
        add(dp + "ffn_norm.weight", (width,), GGML_F32, 0.5)
        add(dp + "ffn_conv_base", (width, conv_k, 2), GGML_F32, 0.2)
        add(dp + "ffn_conv_proj.weight", (width, dyn_dim), GGML_Q8_0, 0.05)
        add(dp + "ffn_gate.weight", (width, 512), GGML_Q8_0, 0.05)
        add(dp + "ffn_up.weight", (width, 512), GGML_Q8_0, 0.05)
        add(dp + "ffn_down.weight", (512, width), GGML_Q8_0, 0.05)

    out_path = tmpdir / "large_selector_dflash2.gguf"
    write_gguf(out_path, kvs, tensors)
    return out_path


def build_mini_dense_qwen35(tmpdir: Path) -> Path:
    import numpy as np

    sys.path.insert(0, str(ROOT / "tools"))
    from qwen4_gpu_parity import (
        GGML_F32,
        GGML_Q8_0,
        GGUF_TYPE_FLOAT32,
        GGUF_TYPE_STRING,
        GGUF_TYPE_UINT32,
        make_quant_bytes,
        write_gguf,
    )

    rng = np.random.default_rng(7)
    width = 256
    vocab = 128
    n_layers = 4
    ssm_dim = 128
    ssm_key_heads = 2
    ssm_val_heads = 4
    ssm_vw = ssm_val_heads * ssm_dim
    ssm_ch = 2 * ssm_key_heads * ssm_dim + ssm_vw
    ssm_taps = 4
    attn_heads = 4
    attn_kv_heads = 2
    attn_head_dim = 256
    rope_dim = 64
    ff_dim = 512

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen35"),
        ("qwen35.block_count", GGUF_TYPE_UINT32, n_layers),
        ("qwen35.context_length", GGUF_TYPE_UINT32, 512),
        ("qwen35.embedding_length", GGUF_TYPE_UINT32, width),
        ("qwen35.feed_forward_length", GGUF_TYPE_UINT32, ff_dim),
        ("qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen35.attention.head_count", GGUF_TYPE_UINT32, attn_heads),
        ("qwen35.attention.head_count_kv", GGUF_TYPE_UINT32, attn_kv_heads),
        ("qwen35.attention.key_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen35.attention.value_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        ("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen35.full_attention_interval", GGUF_TYPE_UINT32, 4),
        ("qwen35.ssm.state_size", GGUF_TYPE_UINT32, ssm_dim),
        ("qwen35.ssm.group_count", GGUF_TYPE_UINT32, ssm_key_heads),
        ("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_val_heads),
        ("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, ssm_vw),
        ("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_taps),
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "no_vocab"),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 127),
        ("qwen35.vocab_size", GGUF_TYPE_UINT32, vocab),
    ]
    tensors = []

    def add(name: str, shape_ne: tuple[int, ...], qtype: int, scale: float = 0.05) -> None:
        tensors.append((name, shape_ne, qtype, make_quant_bytes(rng, shape_ne, qtype, scale)))

    def add_norm(name: str, n: int) -> None:
        arr = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)
        tensors.append((name, (n,), GGML_F32, arr.tobytes()))

    add("token_embd.weight", (width, vocab), GGML_Q8_0, 0.1)
    add("output.weight", (width, vocab), GGML_Q8_0, 0.08)
    add_norm("output_norm.weight", width)
    for i in range(n_layers):
        p = f"blk.{i}."
        add_norm(p + "attn_norm.weight", width)
        add_norm(p + "post_attention_norm.weight", width)
        if (i + 1) % 4 != 0:
            add(p + "attn_qkv_gate.weight", (width, ssm_ch + ssm_vw), GGML_Q8_0, 0.04)
            add(p + "ssm_beta_alpha.weight", (width, 2 * ssm_val_heads), GGML_F32, 0.04)
            add(p + "ssm_out.weight", (ssm_vw, width), GGML_Q8_0, 0.04)
            add(p + "ssm_dt.bias", (ssm_val_heads,), GGML_F32, 0.1)
            a_arr = (-rng.uniform(0.1, 0.8, size=ssm_val_heads)).astype(np.float32)
            tensors.append((p + "ssm_a", (ssm_val_heads,), GGML_F32, a_arr.tobytes()))
            add_norm(p + "ssm_norm.weight", ssm_dim)
            add(p + "ssm_conv1d.weight", (ssm_taps, ssm_ch), GGML_F32, 0.1)
        else:
            add(p + "attn_q.weight", (width, 2 * attn_heads * attn_head_dim), GGML_Q8_0, 0.04)
            add(p + "attn_k.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q8_0, 0.04)
            add(p + "attn_v.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q8_0, 0.04)
            add(p + "attn_output.weight", (attn_heads * attn_head_dim, width), GGML_Q8_0, 0.04)
            add_norm(p + "attn_q_norm.weight", attn_head_dim)
            add_norm(p + "attn_k_norm.weight", attn_head_dim)
        add(p + "ffn_gate.weight", (width, ff_dim), GGML_Q8_0, 0.04)
        add(p + "ffn_up.weight", (width, ff_dim), GGML_Q8_0, 0.04)
        add(p + "ffn_down.weight", (ff_dim, width), GGML_Q8_0, 0.04)

    path = tmpdir / "mini-qwen35-dense.gguf"
    write_gguf(path, kvs, tensors)
    return path


def check(engine: Path) -> bool:
    sys.path.insert(0, str(ROOT / "tools"))
    from qwen4_gpu_parity import build_mini_qwen4, request_line

    with tempfile.TemporaryDirectory(prefix="qwen4-low-vram-") as td:
        tmp = Path(td)
        v_model, _, _ = build_mini_qwen4(tmp, vocab=32768, n_experts=8, k_used=2)
        v_dflash = build_large_selector_dflash2(tmp, vocab=32768, sel_rank=128)
        dense_model = build_mini_dense_qwen35(tmp)

        prompt = [(i * 7 + 3) % 120 for i in range(40)]
        lines = [request_line(prompt)]
        base_env = dict(
            os.environ,
            TINTERO_QWEN4_PREFILL_CHUNK="16",
            TINTERO_QWEN4_FP32="0",
            TINTERO_QWEN4_ELASTIC="0",
            TINTERO_QWEN4_PREFIX="0",
            TINTERO_QWEN4_LIVE_LORA="1",
            TINTERO_QWEN4_LORA_CACHE_MIB="8",
        )
        cmd_df = [str(engine), "--model", str(v_model), "--draft", str(v_dflash), "--max-context", "320", "--serve"]

        # 1. Partial dense budget (cap=965 MiB previously skipped df_sel_pred/succ and hit illegal memory access)
        rc, out, err = run_interactive_serve(cmd_df, dict(base_env, TINTERO_QWEN4_VRAM_CAP_MIB="965"), lines)
        combined = "\n".join(out) + "\n" + err
        if rc == 0 or "not enough GPU memory" not in err or "illegal" in combined.lower():
            print(f"FAIL partial dense budget (cap=965): rc={rc}\nout={out}\nerr={err}", file=sys.stderr)
            return False
        print("PASS partial dense weights rejected cleanly with insufficient GPU memory error (cap=965)")

        # 2. Sufficient budget runs cleanly with PLE on host
        rc, out, err = run_interactive_serve(cmd_df, dict(base_env, TINTERO_QWEN4_VRAM_CAP_MIB="1000"), lines)
        dones = [l for l in out if l.startswith("DONE ")]
        errs = [l for l in out if l.startswith("ERR ")]
        if rc != 0 or len(dones) != 1 or errs or "illegal" in (err + "\n".join(out)).lower():
            print(f"FAIL sufficient budget (cap=1000): rc={rc}\nout={out}\nerr={err}", file=sys.stderr)
            return False
        print("PASS sufficient budget completes cleanly with host PLE (cap=1000)")

        # 3. Dense qwen35 model under low VRAM must reject cleanly instead of loading 0.00 GiB
        cmd_dense = [str(engine), "--model", str(dense_model), "--max-context", "320", "--serve"]
        env_dense = dict(os.environ, TINTERO_QWEN4_VRAM_CAP_MIB="200", TINTERO_QWEN4_ELASTIC="0")
        rc, out, err = run_interactive_serve(cmd_dense, env_dense, lines)
        if rc == 0 or "not enough GPU memory" not in err or "0 MiB for one layer of experts" in err:
            print(f"FAIL dense model low-VRAM rejection (cap=200): rc={rc}\nout={out}\nerr={err}", file=sys.stderr)
            return False
        print("PASS dense model low-VRAM rejected cleanly with insufficient GPU memory error (cap=200)")

    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        type=Path,
        default=Path(os.environ.get("TINTERO_ENGINE", ROOT / "build/tintero")),
    )
    args = parser.parse_args()
    if not args.engine.is_file():
        print(f"engine not found: {args.engine}", file=sys.stderr)
        return 77
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("NumPy is not installed", file=sys.stderr)
        return 77
    return 0 if check(args.engine.resolve()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
