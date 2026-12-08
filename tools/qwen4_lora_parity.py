#!/usr/bin/env python3
"""Exercise native Qwen4 LoRA with generated GGUFs and a NumPy weight-space reference."""
import argparse
import os
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from qwen4_gpu_parity import (
    GGML_BF16,
    GGML_F16,
    GGML_F32,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    build_mini_dflash2,
    build_mini_qwen4,
    run_engine,
    write_gguf,
)

METADATA = [
    ("general.type", GGUF_TYPE_STRING, "adapter"),
    ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
    ("adapter.type", GGUF_TYPE_STRING, "lora"),
]


def check_startup(engine: Path, root: Path):
    # A model header and a single tensor are enough to exercise startup validation.
    base = root / "startup-model.gguf"
    adapter = root / "startup-adapter.gguf"
    truncated = root / "truncated.gguf"
    base_name = "blk.0.attn_output.weight"
    write_gguf(base, [METADATA[1], ("qwen4exp.block_count", GGUF_TYPE_UINT32, 1)],
               [(base_name, (3, 2), GGML_F32, bytes(24))])
    factors = [
        (base_name + ".lora_a", (3, 2), GGML_F32, bytes(24)),
        (base_name + ".lora_b", (2, 2), GGML_F32, bytes(16)),
    ]
    write_gguf(adapter, METADATA, factors)
    truncated.write_bytes(adapter.read_bytes()[:-1])
    for arg, expected in [(f"{adapter}:NaN", "finite LoRA scale"),
                          (f"{truncated}:0", "truncated tensor"),
                          (str(root / "absent.gguf"), "cannot open")]:
        result = subprocess.run(
            [str(engine), "--model", str(base), "--serve", "--lora", str(adapter), "--lora", arg],
            capture_output=True, text=True, timeout=30,
        )
        if result.returncode != 1 or expected not in result.stderr or "load native CUDA kernel" in result.stderr:
            raise AssertionError((expected, result.returncode, result.stdout, result.stderr))
    print("PASS invalid adapter stack rejected by the native CLI before CUDA")


def make_models(root: Path, *, width: int = 256, with_ple=True):
    rng = np.random.default_rng(202606)
    targets = {
        "blk.0.ssm_out.weight",
        "blk.0.ffn_gate_up_exps.weight",
        "blk.0.ffn_down_exps.weight",
        "blk.1.ffn_gate_exps.weight",
        "blk.1.ffn_up_exps.weight",
        "blk.1.ffn_down_exps.weight",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
        "blk.3.attn_q.weight",
        "blk.3.attn_k.weight",
        "blk.3.attn_v.weight",
        "blk.3.attn_output.weight",
    }
    # The second stack entry touches the same dense and expert projections at a different rank.
    stacks = [(2, 6.0, 0.5, GGML_F16, []), (3, 2.0, -0.75, GGML_BF16, [])]
    merged = {}

    def add_factors(tensors):
        out = []
        for name, dims, quant, raw in tensors:
            if name in targets:
                weights = rng.normal(0.0, 0.035, dims[::-1]).astype("<f4")
                quant, raw = GGML_F32, weights.tobytes()
                width, rows = dims[:2]
                prefix = dims[2:]
                reference = weights.astype(np.float64)
                for rank, alpha, scale, atype, pairs in stacks:
                    a = rng.normal(0.0, 0.08, (*prefix, rank, width)).astype("<f4")
                    b = rng.normal(0.0, 0.05, (*prefix, rows, rank)).astype("<f4")
                    if atype == GGML_F16:
                        a_bytes = a.astype("<f2")
                        a = a_bytes.astype(np.float64)
                    else:
                        a_bytes = (a.view("<u4") >> 16).astype("<u2")
                        a = (a_bytes.astype("<u4") << 16).view("<f4").astype(np.float64)
                    pairs.extend([
                        (name + ".lora_a", (width, rank, *prefix), atype, a_bytes.tobytes()),
                        (name + ".lora_b", (rank, rows, *prefix), GGML_F32, b.tobytes()),
                    ])
                    reference += (scale * alpha / rank) * (b.astype(np.float64) @ a)
                merged[name] = reference.astype("<f4").tobytes()
            out.append((name, dims, quant, raw))
        return out

    def fold(tensors):
        return [(name, dims, GGML_F32, merged[name]) if name in merged else (name, dims, quant, raw)
                for name, dims, quant, raw in tensors]

    base_dir, ref_dir = root / "base", root / "reference"
    base_dir.mkdir()
    ref_dir.mkdir()
    base, split, _ = build_mini_qwen4(base_dir, width=width, with_ple=with_ple, transform_tensors=add_factors)
    reference, _, _ = build_mini_qwen4(ref_dir, width=width, with_ple=with_ple, transform_tensors=fold)
    files = []
    for i, (_, alpha, scale, _, factors) in enumerate(stacks):
        path = root / f"synthetic adapter {i}.gguf"
        write_gguf(path, METADATA + [("adapter.lora.alpha", GGUF_TYPE_FLOAT32, alpha)], factors)
        files.append((path, scale))
    return base, split, reference, files


def check_fast_dflash(engine, base, reference, adapters, prompt, dump, draft):
    env = {"TINTERO_QWEN4_ELASTIC": "0"}
    for tokens in (prompt[:1], prompt):
        gold_ids, gold, _, _ = run_engine(engine, reference, tokens, 16, "cpu", dump, env)
        _, folded, _, _ = run_engine(engine, reference, tokens, 16, "gpu", dump, env)
        plain_ids, plain, _, _ = run_engine(engine, base, tokens, 16, "gpu", dump, env, lora=adapters)
        draft_ids, scores, stdout, _ = run_engine(engine, base, tokens, 16, "gpu", dump, env,
                                                 draft=draft, lora=adapters)
        if len(gold_ids) != 16 or plain_ids != gold_ids or draft_ids != gold_ids:
            raise AssertionError(("default precision greedy IDs", gold_ids, plain_ids, draft_ids))
        if not re.search(r"draft: \d+ of [1-9]\d* accepted", stdout):
            raise AssertionError("DFlash2 did not verify proposals")
        for row in (gold, folded, plain, scores):
            if row.shape != (128,) or not np.isfinite(row).all():
                raise AssertionError("invalid prefill logits")
        np.testing.assert_allclose(scores, plain, atol=4e-3, rtol=2e-3)
        if len(tokens) == 1:
            np.testing.assert_allclose(scores, gold, atol=4e-3, rtol=2e-3)
            np.testing.assert_allclose(scores, folded, atol=4e-3, rtol=2e-3)
        else:
            # Tiled prefill rounds folded weights to FP16. Runtime LoRA adds its delta
            # after that rounding. Measure both against the same full-precision oracle.
            folded_error = np.max(np.abs(folded - gold))
            runtime_error = np.max(np.abs(scores - gold))
            if runtime_error > folded_error + 4e-3:
                raise AssertionError(("default precision max logit error", runtime_error, folded_error))
        print(f"PASS default precision DFlash2, {len(tokens)} prompt tokens")


def check_parity(engine: Path, root: Path):
    base, split, reference, adapters = make_models(root)
    dflash = build_mini_dflash2(root)
    args = [f"{path}:{scale}" for path, scale in adapters]
    zero_args = [f"{path}:0" for path, _ in adapters]
    prompt = [(i * 7 + 3) % 120 for i in range(40)]
    dump = root / "logits.bin"
    fp32 = {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_ELASTIC": "0"}
    configs = [
        ("reference matvec", base, "cpu", fp32, None),
        ("resident eager", base, "gpu_nograph", fp32, None),
        ("resident decode graph", split, "gpu", fp32, None),
        ("offloaded", base, "gpu", dict(fp32, TINTERO_QWEN4_EXPERT_CACHE_MIB="16"), None),
        ("DFlash2 verification graph (FP32)", base, "gpu", fp32, dflash),
        ("DFlash2 offloaded", base, "gpu", dict(fp32, TINTERO_QWEN4_EXPERT_CACHE_MIB="16"), dflash),
    ]
    for label, model, mode, env, draft in configs:
        expected = run_engine(engine, reference, prompt, 16, mode, dump, env, draft=draft)
        actual = run_engine(engine, model, prompt, 16, mode, dump, env, draft=draft, lora=args)
        if expected[0] != actual[0] or actual[1].size != 128:
            raise AssertionError((label, expected[0], actual[0], actual[1].size))
        np.testing.assert_allclose(actual[1], expected[1], atol=4e-3, rtol=2e-3, err_msg=label)
        if "offloaded" in label and "Qwen4 expert cache:" not in actual[3]:
            raise AssertionError(f"{label} did not use an expert cache")
        if draft and not re.search(r"draft: \d+ of [1-9]\d* accepted", actual[2]):
            raise AssertionError(f"{label} did not verify proposals")
        print(f"PASS {label}")

    check_fast_dflash(engine, base, reference, args, prompt, dump, dflash)

    quantized_dir = root / "quantized"
    quantized_dir.mkdir()
    quantized, _, _ = build_mini_qwen4(quantized_dir)
    expected = run_engine(engine, quantized, prompt, 16, "cpu", dump, fp32, lora=args)
    actual = run_engine(engine, quantized, prompt, 16, "gpu", dump,
                        dict(fp32, TINTERO_QWEN4_EXPERT_CACHE_MIB="3"), lora=args)
    if expected[0] != actual[0] or actual[1].size != 128 or "Qwen4 expert cache:" not in actual[3]:
        raise AssertionError("offloaded quantized projections diverged from the reference")
    np.testing.assert_allclose(actual[1], expected[1], atol=4e-3, rtol=2e-3)
    print("PASS offloaded quantized projections against reference matvec")

    stock = run_engine(engine, base, prompt, 16, "gpu", dump, fp32)
    disabled = run_engine(engine, base, prompt, 16, "gpu", dump, fp32, lora=zero_args)
    enabled = run_engine(engine, base, prompt, 16, "gpu", dump, fp32, lora=args)
    if stock[0] != disabled[0]:
        raise AssertionError("zero-scale stack changed generated tokens")
    np.testing.assert_array_equal(stock[1], disabled[1])
    if np.max(np.abs(stock[1] - enabled[1])) < 1e-3:
        raise AssertionError("active factors did not affect logits")
    print("PASS zero-scale stack is a no-op and active factors change logits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--validate-only", action="store_true", help="run startup error checks without a CUDA device")
    opts = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="qwen4-lora-") as tmp:
        check_startup(opts.engine.resolve(), Path(tmp))
        if not opts.validate_only:
            check_parity(opts.engine.resolve(), Path(tmp))


if __name__ == "__main__":
    main()
