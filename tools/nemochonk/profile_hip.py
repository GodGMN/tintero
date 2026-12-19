"""Collect uninstrumented controls and a rocprofv3 trace for the resident engine."""
import argparse
import json
from pathlib import Path
import subprocess
import time

from bench import Tokenizer, cases, chat, native, read_line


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
    cmd = [str(args.exe.resolve()), "--model", str(args.model), "--serve", "--max-context", "4096", "--chunk", "512"]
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
            for iteration in range(1 if trace else 3):
                for name, ids, limit in inputs:
                    if iteration and name == "warm":
                        continue
                    tokens, pp, tg, extra = native(proc, ids, limit)
                    row = dict(case=name, iteration=iteration, ready_s=load, prompt=len(ids),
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
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    inputs = list(prompts(args.model))
    for trace in (False, True):
        run(args, inputs, trace)
