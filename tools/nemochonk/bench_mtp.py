"""Compare the B50 draft path with a plain HIP target under identical sampling."""
import argparse
import os
from pathlib import Path
import subprocess

from bench import Tokenizer, chat, read_line
from bench_context import prompt


def requests(model):
    tok = Tokenizer.from_gguf(model)
    ids = tok.encode(chat("Escribe un relato breve sobre un faro."), parse_special=True)
    yield "one", ids, 1, "temperature=0", 0
    yield "two", ids, 2, "temperature=0", len(ids)
    yield "seed", ids, 96, "temperature=0.7 seed=130 top_k=40 top_p=0.9 penalty_repeat=1.1 penalty_freq=0.2", len(ids)
    yield "budget", ids, 64, "temperature=0 think_budget=4 logit_bias=34:10", len(ids)
    yield "stop", ids, 32, "temperature=0 think_budget=2 stop_token=35", len(ids)
    more = ids + tok.encode("El faro", parse_special=False)
    yield "extend", more, 48, "temperature=0", len(ids)
    long_ids = prompt(tok, 8160)
    yield "long", long_ids, 32, "temperature=0", 0
    yield "replay", long_ids, 32, "temperature=0", len(long_ids)


def run(exe, model, cases, head=None):
    env = os.environ.copy()
    env.pop("NEMO_MTP_B50", None)
    if head:
        env["NEMO_MTP_B50"] = str(head.resolve())
    cmd = [exe.resolve(), "--model", model, "--serve", "--max-context", "8192", "--chunk", "512"]
    results = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            while read_line(proc)[0] != "READY":
                pass
            for name, ids, cap, options, reuse in cases:
                proc.stdin.write(f"GEN {cap} {options} " + ",".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                tokens = []
                while True:
                    row = read_line(proc)
                    if row[0] == "T":
                        tokens.append(int(row[1]))
                    elif row[0] == "DONE":
                        break
                accepted, offered = map(int, row[6:8])
                if (not tokens or len(tokens) != int(row[1]) or int(row[2]) != len(ids)
                        or row[5] == "cancel" or int(row[8]) != reuse or float(row[11])
                        or not 0 <= accepted <= offered or bool(offered) != bool(head and cap > 2)):
                    raise ValueError(f"{name} invalid result {row}")
                results[name] = (tokens, row[5])
                print(name, len(tokens), row[5], accepted, offered, row[3], row[4], flush=True)
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        if proc.wait():
            raise RuntimeError(f"Engine exited with status {proc.returncode}")
    if results["long"] != results["replay"] or results["stop"][1] != "stop":
        raise ValueError("Unexpected prefix replay or stop behavior")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--head", type=Path, required=True)
    args = parser.parse_args()
    cases = list(requests(args.model))
    ref = run(args.baseline or args.exe, args.model, cases)
    draft = run(args.exe, args.model, cases, args.head)
    for name in ref:
        if ref[name] != draft[name]:
            raise ValueError(f"Parity failure for {name}")
    print("Matching output tokens", sum(len(ids) for ids, _ in ref.values()))
