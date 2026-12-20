"""Collect uninstrumented controls and a rocprofv3 trace for the resident engine."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from bench import Tokenizer, cases, chat, native, read_line
from bench_context import prompt
from summarize_hip import requests as validated_requests


def prompts(model):
    tok = Tokenizer.from_gguf(model)
    for name, text, limit in cases():
        if name in ("warm", "code", "long"):
            yield name, tok.encode(chat(text), parse_special=True), min(limit, 33)
    yield sparse_prompt(tok)


def sparse_prompt(tok):
    # Same retrieval task, with enough records to trigger index_keys.
    records = [f"El registro {i:03d} contiene el número {i*11+23}." for i in range(252)]
    text = "\n".join(records) + "\n¿Qué número contiene el registro 052? Responde solo con el número."
    return "sparse", tok.encode(chat(text), parse_special=True), 33


def run(args, inputs, trace):
    cmd = [str(args.exe.resolve()), "--model", str(args.model), "--serve", "--max-context", str(args.context),
           "--chunk", "512"]
    if trace:
        cmd = ["rocprofv3", "--kernel-trace", "--memory-copy-trace", "--hip-runtime-trace",
               "-d", str(args.out), "-o", "nemo", "-f", "csv", "--", *cmd]
    label = "trace" if trace else "control"
    start = time.monotonic()
    with (args.out / (label + ".jsonl")).open("x") as log, subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            while True:
                fields = read_line(proc)
                if fields[0] == "READY":
                    break
            load = time.monotonic() - start
            for iteration in range(1 if trace or args.prompt_size else 3):
                for name, ids, limit in inputs:
                    if iteration and name == "warm":
                        continue
                    progress = []
                    tokens, pp, tg, extra = native(proc, ids, limit, progress=progress)
                    if not tokens or extra["done"][5] == "cancel":
                        raise ValueError(f"Incomplete generation for {name}")
                    if args.prompt_size and (not trace or args.decode_runs > 1):
                        # The default control has one unmeasured parity check.
                        # For repeated decode, log each timed replay on both sides.
                        for _ in range(max(1, args.decode_runs-1)):
                            replay, _, _, info = native(proc, ids, limit, expected_reuse=len(ids))
                            if replay != tokens or info["done"][5] != extra["done"][5]:
                                raise ValueError("Prefix replay changed output IDs or stop reason")
                            if args.decode_runs > 1:
                                extra.setdefault("decode_replays", []).append(dict(output=replay, **info))
                        extra["replay"] = True
                    digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
                    row = dict(case=name, iteration=iteration, ready_s=load, prompt=len(ids),
                               context=args.context, prompt_sha256=digest, progress=progress,
                               output=tokens, pp_ms=pp, tg_ms=tg, **extra)
                    print(json.dumps(row), file=log, flush=True)
                    print(label, iteration, name, len(ids), len(tokens), pp, tg, flush=True)
        finally:
            # Let rocprofv3 flush every dispatch after a normal engine exit.
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    print(line.rstrip())
        if proc.wait():
            raise RuntimeError(f"{label} exited with status {proc.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=4096)
    parser.add_argument("--prompt-size", type=int, help="profile one exact-length retrieval prompt and check replay")
    parser.add_argument("--decode-runs", type=int, default=1,
                        help="decode passes per process including the first, reusing the full --prompt-size prefix")
    args = parser.parse_args()
    if os.getenv("NEMO_MTP_B50"):
        parser.error("unset NEMO_MTP_B50 for the single-GPU profile")
    if args.prompt_size is not None and not 1 <= args.prompt_size <= args.context - 128:
        parser.error("leave 128 positions for generation")
    if args.decode_runs < 1 or (args.decode_runs > 1 and not args.prompt_size):
        parser.error("--decode-runs must be positive and repeats require --prompt-size")
    args.out.mkdir(parents=True, exist_ok=True)
    if args.prompt_size:
        ids = prompt(Tokenizer.from_gguf(args.model), args.prompt_size)
        inputs = [("context", ids, 128)]
    else:
        inputs = list(prompts(args.model))
    for trace in (False, True):
        run(args, inputs, trace)
    for case, phase, sizes, _, _ in validated_requests(args.out):
        if phase == "decode":
            repeats = f"{args.decode_runs} x " if args.decode_runs > 1 else ""
            print(f"{case}: matched {repeats}{len(sizes)//args.decode_runs+1} output IDs and stop reason")
