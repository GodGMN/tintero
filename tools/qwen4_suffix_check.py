"""Measure standalone suffix verification against plain greedy decoding on the same GGUF."""
import argparse
import os
import statistics
import subprocess
from pathlib import Path

from strata_tokenizer import Tokenizer


def run(engine, model, cases, enabled, repeats):
    env = dict(os.environ, TINTERO_QWEN4_MTP="0", TINTERO_QWEN4_SUFFIX_ONLY=str(int(enabled)),
               TINTERO_QWEN4_PREFIX="0", TINTERO_QWEN4_BATCH="1", TINTERO_QWEN4_SPEC_STATS="1")
    args = [str(engine), "--model", str(model), "--serve", "--ctx", "4096"]
    results = {}
    with subprocess.Popen(args, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        def read():
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine stopped with status {proc.wait()}")
            if line.startswith("ERR"):
                raise RuntimeError(line)
            return line.split()

        try:
            while True:
                row = read()
                if row[0] == "INFO":
                    assert "mtp=0" in row and "dflash=0" in row, row
                if row[0] == "READY":
                    break
            for name, ids in cases.items():
                rates = []
                for i in range(repeats + 1):
                    print("GEN 96 temperature=0 seed=17 " + ",".join(map(str, ids)), file=proc.stdin, flush=True)
                    tokens = []
                    while True:
                        row = read()
                        if row[0] == "T":
                            tokens.append(int(row[1]))
                        if row[0] == "DONE":
                            break
                    assert len(tokens) > 1 and row[5] in ("length", "stop"), row
                    assert results.setdefault(name, tokens) == tokens
                    if i:
                        rates.append(1000 * (len(tokens) - 1) / float(row[4]))
                print(f"{name} suffix={enabled} tokens={len(tokens)} accepted={row[6]}/{row[7]} "
                      f"median={statistics.median(rates):.2f} tok/s", flush=True)
                if enabled and name == "repeat":
                    assert int(row[7]) > 0, "test never exercised verification"
        finally:
            if proc.poll() is None:
                print("QUIT", file=proc.stdin, flush=True)
                proc.wait(timeout=30)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    tokenizer = Tokenizer.from_gguf(args.model)
    prompt = "def clamp(x, low, high):\n    return max(low, min(x, high))\n\n"
    cases = {"repeat": tokenizer.encode(prompt * 20 + "def clamp(x, low,"),
             "code": tokenizer.encode(Path(__file__).read_text()[:1800] + "\n\ndef check_result(")}
    baseline = run(args.engine, args.model, cases, False, args.repeats)
    candidate = run(args.engine, args.model, cases, True, args.repeats)
    for name in cases:
        assert baseline[name] == candidate[name], f"greedy mismatch in {name}"
    print("PASS exact token parity")
