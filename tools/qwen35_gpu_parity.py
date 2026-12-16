#!/usr/bin/env python3
"""Compare the native engine with the FP32 host reference on a small synthetic qwen35 model.

qwen35 is the dense relative of qwen4exp: one residual stream read through a weighted RMSNorm,
one SwiGLU per block, attention over every position, no PLE and no draft head. The GGUF built
here has the metadata and tensor names of a real qwen35 file (block_count counts one
prediction block whose tensors are absent, as in files converted without the MTP head) in
weight formats the engine supports. Runs the engine given as the only argument with FP32
kernels, tensor cores and a Q8_0 KV cache, each with and without the decode graph, and checks
the greedy tokens and the prompt logits against TINTERO_QWEN4_CPU_REF=1. Then checks that
TINTERO_QWEN4_PREFIX=1 gives the logits and tokens of a cold prefill.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qwen4_gpu_parity import (  # noqa: E402
    GGML_BF16, GGML_F16, GGML_F32, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32,
    make_quant_bytes, run_engine, test_prefix, write_gguf,
)

NO_DENSE_Q8 = {"TINTERO_QWEN4_DENSE_Q8": "0"}


def build_mini_qwen35(tmpdir: Path, *, width: int = 256, ff_dim: int = 512, attn_heads: int = 6, attn_kv_heads: int = 2,
                      attn_head_dim: int = 256, ssm_key_heads: int = 2, ssm_val_heads: int = 6, vocab: int = 128,
                      ctx_len: int = 512, filename: str = "mini_qwen35.gguf"):
    """Four blocks, the fourth with attention. Value heads repeat the key heads three times, six
    query heads share two KV heads and the query projection carries the output gate, as in Qwen3.5."""
    rng = np.random.default_rng(35)
    n_layers = 4
    ssm_dim = 128
    ssm_kw = ssm_key_heads * ssm_dim
    ssm_vw = ssm_val_heads * ssm_dim
    ssm_ch = 2 * ssm_kw + ssm_vw
    ssm_taps = 4
    rope_dim = 64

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

    def add(name, shape_ne, qtype, scale=0.05):
        tensors.append((name, shape_ne, qtype, make_quant_bytes(rng, shape_ne, qtype, scale)))

    def add_norm(name, n):
        arr = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)
        tensors.append((name, (n,), GGML_F32, arr.tobytes()))

    add("token_embd.weight", (width, vocab), GGML_Q2_K, 0.1)
    add("output.weight", (width, vocab), GGML_Q3_K, 0.08)
    add_norm("output_norm.weight", width)

    for i in range(n_layers):
        p = f"blk.{i}."
        add_norm(p + "attn_norm.weight", width)
        add_norm(p + "post_attention_norm.weight", width)
        if (i + 1) % 4 != 0:
            add(p + "attn_qkv.weight", (width, ssm_ch), (GGML_Q4_K, GGML_Q8_0, GGML_Q5_K)[i], 0.04)
            add(p + "attn_gate.weight", (width, ssm_vw), (GGML_Q5_K, GGML_Q8_0, GGML_Q4_K)[i], 0.04)
            add(p + "ssm_beta.weight", (width, ssm_val_heads), GGML_F16, 0.04)
            add(p + "ssm_alpha.weight", (width, ssm_val_heads), GGML_F16, 0.04)
            add(p + "ssm_out.weight", (ssm_vw, width), (GGML_Q6_K, GGML_Q8_0, GGML_Q4_K)[i], 0.04)
            add(p + "ssm_dt.bias", (ssm_val_heads,), GGML_F32, 0.1)
            # Negative, so that the decay exp(a * softplus(...)) stays in (0, 1).
            a_arr = (-rng.uniform(0.1, 0.8, size=ssm_val_heads)).astype(np.float32)
            tensors.append((p + "ssm_a", (ssm_val_heads,), GGML_F32, a_arr.tobytes()))
            add_norm(p + "ssm_norm.weight", ssm_dim)
            add(p + "ssm_conv1d.weight", (ssm_taps, ssm_ch), GGML_F32, 0.1)
        else:
            add(p + "attn_q.weight", (width, 2 * attn_heads * attn_head_dim), GGML_Q4_K, 0.04)
            add(p + "attn_k.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q5_K, 0.04)
            add(p + "attn_v.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q6_K, 0.04)
            add(p + "attn_output.weight", (attn_heads * attn_head_dim, width), GGML_Q4_K, 0.04)
            add_norm(p + "attn_q_norm.weight", attn_head_dim)
            add_norm(p + "attn_k_norm.weight", attn_head_dim)
        gate_up = (GGML_Q4_K, GGML_Q8_0, GGML_Q6_K, GGML_BF16)[i]
        add(p + "ffn_gate.weight", (width, ff_dim), gate_up, 0.04)
        # Block 2 stores gate and up in different formats, which the fused gate/up kernel cannot take.
        add(p + "ffn_up.weight", (width, ff_dim), GGML_Q5_K if i == 2 else gate_up, 0.04)
        add(p + "ffn_down.weight", (ff_dim, width), (GGML_Q5_K, GGML_Q8_0, GGML_Q4_K, GGML_F16)[i], 0.04)

    path = tmpdir / filename
    write_gguf(path, kvs, tensors)
    return path


CASES = [
    # name, prompt, generated tokens
    ("short prompt", [1, 5, 17, 42, 99, 3], 12),
    ("single token", [7], 8),
    ("prompt of 12 tokens", [(i * 5 + 1) % 120 for i in range(12)], 20),
    ("prompt of 40 tokens", [(i * 7 + 3) % 120 for i in range(40)], 16),
    ("prompt of 160 tokens", [(i * 11 + 5) % 120 for i in range(160)], 16),
]

CONFIGS = [
    # label, environment, largest prompt logit difference from the reference (None: tokens only)
    ("FP32 kernels", {"TINTERO_QWEN4_FP32": "1"}, 2e-3),
    ("tensor cores", {**NO_DENSE_Q8}, None),
    ("Q8 activations", {}, None),
    ("Q8_0 KV cache", {"TINTERO_QWEN4_KV_Q8": "1", **NO_DENSE_Q8}, None),
    ("chunks of 16", {"TINTERO_QWEN4_PREFILL_CHUNK": "16", **NO_DENSE_Q8}, None),
    ("chunks of 5", {"TINTERO_QWEN4_PREFILL_CHUNK": "5", **NO_DENSE_Q8}, None),
    ("elastic KV", {"TINTERO_QWEN4_ELASTIC": "1", **NO_DENSE_Q8}, None),
]


def compare(engine: Path, model: Path, tmp: Path, label: str):
    ok = True
    for name, prompt, gen in CASES:
        cpu_ids, cpu_logits, _, _ = run_engine(engine, model, prompt, gen, "cpu", tmp / "cpu.bin")
        for config, settings, tolerance in CONFIGS:
            for mode in ("gpu", "gpu_nograph"):
                ids, logits, _, err = run_engine(engine, model, prompt, gen, mode, tmp / "gpu.bin", settings)
                worst = float(np.abs(cpu_logits - logits).max())
                passed = ids == cpu_ids and (tolerance is None or worst < tolerance)
                graph = "" if mode == "gpu" else ", no graph"
                print(f"[{'PASS' if passed else 'FAIL'}] {label}, {name} ({config}{graph}): "
                      f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{gen} tokens, max logit difference {worst:.2e}")
                if not passed:
                    print("  reference:", cpu_ids)
                    print("  engine:   ", ids)
                    print("  stderr:", err.strip())
                    ok = False
    return ok


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("engine", type=Path, help="path/to/tintero")
    args = parser.parse_args()
    engine = args.engine.resolve()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        model = build_mini_qwen35(tmp)
        ok = compare(engine, model, tmp, "qwen35")
        # A head of 64 channels takes the attention kernels that do not assume the Qwen layout.
        narrow = build_mini_qwen35(tmp, attn_head_dim=64, attn_heads=4, filename="mini_qwen35_narrow.gguf")
        ok &= compare(engine, narrow, tmp, "qwen35, narrow heads")
        for chunk in (8, 32):
            ok &= test_prefix(engine, model, tmp, chunk, "qwen35")
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
