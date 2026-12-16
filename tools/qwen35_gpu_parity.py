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

prism.hadamard: a second model in FP32 is written twice from the same weights, as trained and
with its matmul weights folded (W·H·D, and the value heads of ssm_out regrouped) by the NumPy
reference in tests/qwen4_hadamard_reference.py. Both must give the same logits.
"""
import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from tq1_0_ref import TQ1_0_TYPE_ID, quantize_tq1_0  # noqa: E402
from qwen4_hadamard_reference import BLOCK, hadamard, tiled_to_grouped  # noqa: E402
from qwen4_gpu_parity import (  # noqa: E402
    GGML_BF16, GGML_F16, GGML_F32, GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0,
    GGUF_TYPE_ARRAY, GGUF_TYPE_BOOL, GGUF_TYPE_FLOAT32, GGUF_TYPE_INT32, GGUF_TYPE_STRING, GGUF_TYPE_UINT32,
    make_quant_bytes, run_engine, test_prefix, write_gguf,
)

NO_DENSE_Q8 = {"TINTERO_QWEN4_DENSE_Q8": "0"}


def build_mini_qwen35(tmpdir: Path, *, width: int = 256, ff_dim: int = 512, attn_heads: int = 6, attn_kv_heads: int = 2,
                      attn_head_dim: int = 256, ssm_key_heads: int = 2, ssm_val_heads: int = 6, vocab: int = 128,
                      ctx_len: int = 512, filename: str = "mini_qwen35.gguf", ternary: bool = False):
    """Four blocks, the fourth with attention. Value heads repeat the key heads three times, six
    query heads share two KV heads and the query projection carries the output gate, as in Qwen3.5.
    ternary: the matmul weights of the blocks in TQ1_0, as in a file quantized to 1.6875 bits."""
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
        if ternary and name.startswith("blk.") and qtype not in (GGML_F32, GGML_F16):
            data = quantize_tq1_0((rng.standard_normal((shape_ne[1], shape_ne[0])) * scale).astype(np.float32))
            tensors.append((name, shape_ne, TQ1_0_TYPE_ID, data))
            return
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
        gate_up = (GGML_Q4_K, GGML_Q8_0, GGML_Q6_K, GGML_Q4_K if ternary else GGML_BF16)[i]
        add(p + "ffn_gate.weight", (width, ff_dim), gate_up, 0.04)
        # Block 2 stores gate and up in different formats, which the fused gate/up kernel cannot take.
        add(p + "ffn_up.weight", (width, ff_dim), GGML_Q5_K if i == 2 else gate_up, 0.04)
        add(p + "ffn_down.weight", (ff_dim, width), (GGML_Q5_K, GGML_Q8_0, GGML_Q4_K, GGML_Q4_K if ternary else GGML_F16)[i], 0.04)

    path = tmpdir / filename
    write_gguf(path, kvs, tensors)
    return path


def fold(w, sign_mode, signs, gdn_heads, h=hadamard()):
    """qwen4_hadamard_reference.fold as one matrix product, which the larger weights here need."""
    if gdn_heads:
        w = tiled_to_grouped(w, *gdn_heads)
    if sign_mode == "explicit":
        w = w * signs
    w = (w.reshape(-1, BLOCK) @ h).reshape(w.shape)
    if sign_mode == "explicit-post":
        w = w * signs
    return w


def build_folded_pair(tmpdir: Path, sign_mode: str):
    """Two FP32 models of the same weights: as trained, and folded with `sign_mode`.

    The hidden width, the GDN value width, the attention width and the feed-forward width
    differ where the real model's do, so each has its own sign vector. Block 0 is recurrent,
    block 1 has attention."""
    rng = np.random.default_rng(1024)
    width, ff_dim, vocab, n_layers = 1024, 3072, 128, 2
    attn_heads, attn_kv_heads, attn_head_dim = 8, 2, 256
    ssm_dim, ssm_key_heads, ssm_val_heads, ssm_taps = 128, 4, 16, 4
    ssm_kw, ssm_vw = ssm_key_heads * ssm_dim, ssm_val_heads * ssm_dim
    ssm_ch = 2 * ssm_kw + ssm_vw
    attn_w = attn_heads * attn_head_dim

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
        ("qwen35.full_attention_interval", GGUF_TYPE_UINT32, 2),
        ("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, 64),
        ("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen35.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [11, 11, 10, 0])),
        ("qwen35.ssm.state_size", GGUF_TYPE_UINT32, ssm_dim),
        ("qwen35.ssm.group_count", GGUF_TYPE_UINT32, ssm_key_heads),
        ("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_val_heads),
        ("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, ssm_vw),
        ("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_taps),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 127),
    ]

    plain, matrices = [], []   # (name, shape, array [rows, width])

    def vector(name, values):
        plain.append((name, (len(values),), GGML_F32, np.asarray(values, dtype=np.float32).tobytes()))

    def norm(name, n):
        vector(name, 1.0 + rng.standard_normal(n) * 0.1)

    def matrix(name, in_width, rows, scale, foldable=True):
        w = rng.standard_normal((rows, in_width)) * scale
        if foldable:
            matrices.append((name, in_width, rows, w))
        else:
            plain.append((name, (in_width, rows), GGML_F32, w.astype(np.float32).tobytes()))

    matrix("token_embd.weight", width, vocab, 0.1, False)
    matrix("output.weight", width, vocab, 0.08, False)
    norm("output_norm.weight", width)
    for i in range(n_layers):
        p = f"blk.{i}."
        norm(p + "attn_norm.weight", width)
        norm(p + "post_attention_norm.weight", width)
        if i == 0:
            matrix(p + "attn_qkv.weight", width, ssm_ch, 0.03)
            matrix(p + "attn_gate.weight", width, ssm_vw, 0.03)
            matrix(p + "ssm_beta.weight", width, ssm_val_heads, 0.03, False)
            matrix(p + "ssm_alpha.weight", width, ssm_val_heads, 0.03, False)
            matrix(p + "ssm_out.weight", ssm_vw, width, 0.03)
            vector(p + "ssm_dt.bias", rng.standard_normal(ssm_val_heads) * 0.1)
            vector(p + "ssm_a", -rng.uniform(0.1, 0.8, size=ssm_val_heads))
            norm(p + "ssm_norm.weight", ssm_dim)
            plain.append((p + "ssm_conv1d.weight", (ssm_taps, ssm_ch), GGML_F32,
                          (rng.standard_normal((ssm_ch, ssm_taps)) * 0.1).astype(np.float32).tobytes()))
        else:
            matrix(p + "attn_q.weight", width, 2 * attn_w, 0.03)
            matrix(p + "attn_k.weight", width, attn_kv_heads * attn_head_dim, 0.03)
            matrix(p + "attn_v.weight", width, attn_kv_heads * attn_head_dim, 0.03)
            matrix(p + "attn_output.weight", attn_w, width, 0.03)
            norm(p + "attn_q_norm.weight", attn_head_dim)
            norm(p + "attn_k_norm.weight", attn_head_dim)
        matrix(p + "ffn_gate.weight", width, ff_dim, 0.03)
        matrix(p + "ffn_up.weight", width, ff_dim, 0.03)
        matrix(p + "ffn_down.weight", ff_dim, width, 0.03)

    def f32(w):
        return w.astype(np.float32).tobytes()

    trained = tmpdir / "mini_qwen35_trained.gguf"
    write_gguf(trained, kvs, plain + [(name, (k, n), GGML_F32, f32(w)) for name, k, n, w in matrices])

    widths = sorted({k for _, k, _, _ in matrices})
    signs = {k: rng.choice(np.array([-1, 1]), size=k) for k in widths} if sign_mode != "identity" else {}
    meta = [
        ("prism.hadamard.version", GGUF_TYPE_UINT32, 1),
        ("prism.hadamard.block_size", GGUF_TYPE_UINT32, 1024),
        ("prism.hadamard.transform", GGUF_TYPE_STRING, "normalized-sylvester-walsh-hadamard"),
        ("prism.hadamard.axis", GGUF_TYPE_STRING, "input-last-dimension"),
        ("prism.hadamard.sign_mode", GGUF_TYPE_STRING, sign_mode),
        ("prism.hadamard.weight_names", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [name for name, _, _, _ in matrices])),
        ("prism.hadamard.gdn_v_grouped", GGUF_TYPE_BOOL, True),
    ]
    if signs:
        meta += [
            ("prism.hadamard.sign_widths", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, widths)),
            ("prism.hadamard.sign_values", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [int(v) for k in widths for v in signs[k]])),
        ]
    folded = tmpdir / f"mini_qwen35_{sign_mode}.gguf"
    write_gguf(folded, kvs + meta, plain + [
        (name, (k, n), GGML_F32,
         f32(fold(w, sign_mode, signs.get(k), (ssm_val_heads, ssm_key_heads) if ".ssm_out." in name else None)))
        for name, k, n, w in matrices])
    return trained, folded


def test_folded(engine: Path, tmp: Path, sign_mode: str):
    """The folded model against the model as trained, on the host reference and on the GPU."""
    trained, folded = build_folded_pair(tmp, sign_mode)
    ok = True
    for name, prompt, gen in (("short prompt", [1, 5, 17, 42, 99, 3], 8),
                              ("prompt of 40 tokens", [(i * 7 + 3) % 120 for i in range(40)], 8)):
        ref_ids, ref_logits, _, _ = run_engine(engine, trained, prompt, gen, "cpu", tmp / "cpu.bin")
        runs = [("host reference", "cpu", {}), ("FP32 kernels", "gpu", {"TINTERO_QWEN4_FP32": "1"}),
                ("FP32 kernels, no graph", "gpu_nograph", {"TINTERO_QWEN4_FP32": "1"}),
                ("FP32 kernels, chunks of 5", "gpu", {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_PREFILL_CHUNK": "5"}),
                ("tensor cores", "gpu", {**NO_DENSE_Q8})]
        for label, mode, settings in runs:
            ids, logits, _, err = run_engine(engine, folded, prompt, gen, mode, tmp / "folded.bin", settings)
            worst = float(np.abs(ref_logits - logits).max())
            # Tensor cores round the activations to FP16: compare the tokens and a loose logit bound.
            passed = worst < (5e-2 if label == "tensor cores" else 2e-3) and ids == ref_ids
            print(f"[{'PASS' if passed else 'FAIL'}] prism.hadamard {sign_mode}, {name} ({label}): "
                  f"{sum(a == b for a, b in zip(ref_ids, ids))}/{gen} tokens, max logit difference {worst:.2e}")
            if not passed:
                print("  as trained:", ref_ids)
                print("  folded:    ", ids)
                print("  stderr:", err.strip())
                ok = False
    for path in (trained, folded):
        path.unlink()
    return ok


CASES = [
    # name, prompt, generated tokens
    ("short prompt", [1, 5, 17, 42, 99, 3], 12),
    ("single token", [7], 8),
    ("prompt of 12 tokens", [(i * 5 + 1) % 120 for i in range(12)], 20),
    ("prompt of 40 tokens", [(i * 7 + 3) % 120 for i in range(40)], 16),
    ("prompt of 160 tokens", [(i * 11 + 5) % 120 for i in range(160)], 16),
]

CONFIGS = [
    # label, environment, largest prompt logit difference from the reference (None: TIE)
    ("FP32 kernels", {"TINTERO_QWEN4_FP32": "1"}, 2e-3),
    ("tensor cores", {**NO_DENSE_Q8}, None),
    ("Q8 activations", {}, None),
    ("Q8_0 KV cache", {"TINTERO_QWEN4_KV_Q8": "1", **NO_DENSE_Q8}, None),
    ("chunks of 16", {"TINTERO_QWEN4_PREFILL_CHUNK": "16", **NO_DENSE_Q8}, None),
    ("chunks of 5", {"TINTERO_QWEN4_PREFILL_CHUNK": "5", **NO_DENSE_Q8}, None),
    ("elastic KV", {"TINTERO_QWEN4_ELASTIC": "1", **NO_DENSE_Q8}, None),
]


# Greedy decoding picks between two tokens whose reference logits are this close on rounding alone.
TIE = 2e-2


def same_tokens(engine: Path, model: Path, tmp: Path, prompt: list, cpu_ids: list, ids: list):
    """True when the engine generated the reference tokens, following it through the ties: where the
    two differ, the reference must hold both tokens within TIE and agree again after the engine's."""
    ties = 0
    while ids != cpu_ids:
        if len(ids) != len(cpu_ids):
            return False, ties
        at = next(i for i, (a, b) in enumerate(zip(cpu_ids, ids)) if a != b)
        _, logits, _, _ = run_engine(engine, model, prompt + ids[:at], 1, "cpu", tmp / "tie.bin")
        logits = np.asarray(logits).reshape(-1)
        if logits[cpu_ids[at]] - logits[ids[at]] >= TIE:
            return False, ties
        ties += 1
        if at + 1 == len(ids):
            break
        rest, _, _, _ = run_engine(engine, model, prompt + ids[:at + 1], len(ids) - at - 1, "cpu", tmp / "tie.bin")
        cpu_ids = ids[:at + 1] + rest
    return True, ties


def compare(engine: Path, model: Path, tmp: Path, label: str, noisy=()):
    """noisy: the configurations whose rounding a random model amplifies past any token match;
    they only have to keep the direction of the prompt logits. tools/loyal_parity.py measures
    them on a trained model."""
    ok = True
    for name, prompt, gen in CASES:
        cpu_ids, cpu_logits, _, _ = run_engine(engine, model, prompt, gen, "cpu", tmp / "cpu.bin")
        for config, settings, tolerance in CONFIGS:
            for mode in ("gpu", "gpu_nograph"):
                ids, logits, _, err = run_engine(engine, model, prompt, gen, mode, tmp / "gpu.bin", settings)
                worst = float(np.abs(cpu_logits - logits).max())
                if config in noisy:
                    ref, got = np.asarray(cpu_logits, np.float64).ravel(), np.asarray(logits, np.float64).ravel()
                    cosine = float(ref @ got / (np.linalg.norm(ref) * np.linalg.norm(got)))
                    print(f"[{'PASS' if cosine > 0.99 else 'FAIL'}] {label}, {name} ({config}"
                          f"{'' if mode == 'gpu' else ', no graph'}): prompt logits cosine {cosine:.5f}")
                    ok &= cosine > 0.99
                    continue
                same, ties = same_tokens(engine, model, tmp, prompt, cpu_ids, ids)
                passed = same and worst < (TIE if tolerance is None else tolerance)
                graph = "" if mode == "gpu" else ", no graph"
                tied = f", {ties} tie{'s' if ties > 1 else ''} followed" if same and ties else ""
                print(f"[{'PASS' if passed else 'FAIL'}] {label}, {name} ({config}{graph}): "
                      f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{gen} tokens{tied}, "
                      f"max logit difference {worst:.2e}")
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
        tq1 = build_mini_qwen35(tmp, filename="mini_qwen35_tq1_0.gguf", ternary=True)
        # Decoding rounds the activations of a ternary matrix to eight bits.
        ok &= compare(engine, tq1, tmp, "qwen35, TQ1_0", noisy=("Q8 activations",))
        for chunk in (10, 40):
            ok &= test_prefix(engine, model, tmp, chunk, "qwen35")
        for sign_mode in ("explicit-post", "explicit", "identity"):
            ok &= test_folded(engine, tmp, sign_mode)
    print("ALL PASS" if ok else "SOME FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
