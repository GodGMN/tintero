#!/usr/bin/env python3
"""Record the HIP greedy GEN baseline using the m04 replay method.

The m04 replay method is: CLI without --decision, ``--max-context 128``,
``TINTERO_QWEN4_MTP=0``, prompt -> ``--gen 64``, hash the prompt logits dump
as step 1, then prompt + first token -> ``--gen 1`` and hash its dump as step 2.
Each prompt is repeated ``--repeats`` times (default 3), one JSON object per
prompt/repeat.

The accepted SO-M04 baseline is
``<ref-dir>/baseline/hip-gen-main-a7cc972d-m04.jsonl``,
recorded from main ``a7cc972d`` in an exclusive window.

Usage::

    python tools/systemone/hip_gen_baseline.py \\
        --engine build-hip-main-a7cc972d/tintero \\
        --model <model-dir>/decider-2b-v12-Q8_0.gguf \\
        --out <ref-dir>/baseline/hip-gen-main-a7cc972d-m04.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_ENGINE = ROOT / "build-hip-main-a7cc972d" / "tintero"

PROMPTS = [
    ("hello", [9419]),
    ("capital_fr", [760, 6511, 314, 9338, 369]),
    ("arith", [17, 478, 220, 17, 283]),
    ("sentence", [7734, 264, 2716, 11316, 883, 279, 9117, 13]),
    ("capital_es", [8482, 6511, 401, 54614, 1477]),
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def replay_env(dump: Path) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    selected = os.environ.get("TINTERO_HIP_DEVICE") or os.environ.get("ROCR_VISIBLE_DEVICES")
    if selected:
        env["ROCR_VISIBLE_DEVICES"] = selected
    env["TINTERO_QWEN4_MTP"] = "0"
    env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump)
    return env


def run_once(engine: Path, model: Path, prompt: list[int], gen: int, ctx: int,
             dump: Path, timeout: float) -> tuple[list[int], str]:
    dump.unlink(missing_ok=True)
    cmd = [str(engine), "--model", str(model), "--tokens", ",".join(map(str, prompt)),
           "--gen", str(gen), "--max-context", str(ctx)]
    result = subprocess.run(cmd, env=replay_env(dump), capture_output=True, text=True,
                            timeout=timeout)
    if result.returncode != 0:
        raise RuntimeError(f"CLI failed rc={result.returncode}: {result.stderr[-1500:]}")
    line = next((l for l in result.stdout.splitlines() if l.startswith("generated:")), None)
    if line is None:
        raise RuntimeError(f"no generated line in stdout: {result.stdout[-1000:]}")
    tokens = [int(x) for x in line.split(":", 1)[1].split()]
    if len(tokens) != gen:
        raise RuntimeError(f"expected {gen} tokens, got {len(tokens)}")
    if not dump.exists():
        raise RuntimeError(f"missing logits dump {dump}")
    return tokens, sha256_file(dump)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--engine", type=Path, default=DEFAULT_ENGINE)
    ap.add_argument("--model", type=Path, required=True, help="decider model GGUF path")
    ap.add_argument("--out", type=Path, required=True, help="baseline output JSONL path")
    ap.add_argument("--base-commit", default="a7cc972d")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--context", type=int, default=128)
    ap.add_argument("--timeout", type=float, default=600.0)
    args = ap.parse_args()
    if not (os.environ.get("TINTERO_HIP_DEVICE") or os.environ.get("ROCR_VISIBLE_DEVICES")):
        ap.error("set TINTERO_HIP_DEVICE or ROCR_VISIBLE_DEVICES to select the HIP device")
    engine = args.engine.resolve()
    model = args.model.resolve()
    if not engine.is_file():
        ap.error(f"engine not found: {engine}")
    if not model.is_file():
        ap.error(f"model not found: {model}")
    binary_sha = sha256_file(engine)
    model_sha = sha256_file(model)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    records = []
    with tempfile.TemporaryDirectory(prefix="hip-gen-baseline-") as td:
        dump = Path(td) / "logits.f32"
        for prompt_id, prompt_ids in PROMPTS:
            for repeat in range(1, args.repeats + 1):
                tokens, step1 = run_once(engine, model, prompt_ids, args.gen, args.context,
                                         dump, args.timeout)
                tokens2, step2 = run_once(engine, model, prompt_ids + [tokens[0]], 1,
                                          args.context, dump, args.timeout)
                if tokens2 and tokens2[0] != tokens[1]:
                    raise RuntimeError(f"{prompt_id} repeat {repeat}: step 2 token mismatch")
                rec = {
                    "engine": "build-hip-main-a7cc972d/tintero"
                              if engine == DEFAULT_ENGINE.resolve() else str(engine),
                    "base_commit": args.base_commit,
                    "binary_sha256": binary_sha,
                    "model": str(model),
                    "model_sha256": model_sha,
                    "prompt_id": prompt_id,
                    "prompt_ids": prompt_ids,
                    "gen": args.gen,
                    "temperature": 0.0,
                    "repeat": repeat,
                    "tokens": tokens,
                    "first_steps": [
                        {"step": 1, "logits_sha256": step1},
                        {"step": 2, "logits_sha256": step2},
                    ],
                    "note": (f"recorded with the m04_run replay method (CLI --max-context "
                             f"{args.context}, MTP=0) from main {args.base_commit}"),
                }
                records.append(rec)
                print(f"{prompt_id} r{repeat}: step1={step1[:12]} step2={step2[:12]} "
                      f"tokens={tokens[:4]}...", flush=True)
                with open(args.out, "w", encoding="utf-8") as fh:
                    for row in records:
                        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {len(records)} records to {args.out} sha256={sha256_file(args.out)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
