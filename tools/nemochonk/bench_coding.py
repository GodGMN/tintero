"""Single-sequence code generation in native serve mode, timed at the client.

Run once per binary. Keep raw tokens for parity checks and external tests.
Generated code is never executed by this script.
"""
import argparse
import json
from pathlib import Path
import subprocess
import time

from bench import Tokenizer, cases, chat, read_line


def problems():
    yield "intervals", (
        "Write Python 3 code for merge_intervals(xs). Sort a sequence of closed integer interval pairs, "
        "merge overlapping or touching intervals (including [1,2] and [2,3], but not [1,2] and [3,4]), "
        "and return a list of tuples. Do not mutate the input. Reject reversed intervals with ValueError. "
        "Return just a Python code block, no examples."
    )
    yield "groups", (
        "Implement group_anagrams(words) in Python. Use casefold for comparison, preserve original "
        "spellings and duplicates, preserve order of first appearance for each group. Return list of "
        "lists. Output one Python code block only."
    )
    yield "diff", (
        "Write a Python function first_mismatch(a, b) comparing two possibly infinite iterators. Return "
        "the first 0-based index where the sequences differ or only one sequence ends, or None for equal "
        "finite inputs. None is a valid element. Return just the implementation in one Python code block."
    )
    yield "indent", (
        "Implement a Python function indent_nonempty(text, prefix) which prepends prefix to non-blank "
        "lines and preserves all whitespace and original line endings, including CRLF and lack of "
        "trailing newline. Answer in one Python code block with no extra text."
    )
    yield "lru", (
        "Implement class LRUCache with constructor LRUCache(capacity), get(key, default=None), "
        "put(key,value) and __len__, supporting None values. Capacity is a nonnegative integer. A get hit "
        "and an update both mark a key as most recent. All operations must be amortized O(1). Return one "
        "Python code block with imports."
    )
    yield "deltas", (
        "Implement a Python generator runs(xs) yielding (value,count) for each consecutive run of equal "
        "items in any iterable, including generators and unhashable elements. Empty input yields nothing. "
        "Constant additional memory. Output one Python code block, no tests."
    )


def prompts(limit, files):
    for name, text, n in cases():
        if name in ("warm", "arith", "code"):
            yield name, text, limit if name == "code" else n
    if files:
        for path in files:
            yield path.stem, path.read_text(encoding="utf-8"), limit
    else:
        for name, text in problems():
            yield name, text, limit


def measure(proc, tok, name, text, limit):
    ids = tok.encode(chat(text), parse_special=True)
    command = f"GEN {limit} temperature=0 " + ",".join(map(str, ids)) + "\n"
    tokens = []
    start = time.monotonic()
    proc.stdin.write(command)
    proc.stdin.flush()
    while True:
        row = read_line(proc)
        if row[0] == "T":
            last = time.monotonic()
            if not tokens:
                first = last
            tokens.append(int(row[1]))
        elif row[0] == "DONE":
            break
    if len(tokens) < 2 or len(tokens) != int(row[1]) or len(ids) != int(row[2]) or row[5] == "cancel":
        raise RuntimeError(f"{name} returned {row}")
    return dict(case=name, ids=ids, tokens=tokens, text=tok.decode(tokens), done=row,
                ttft=first-start, decode=last-first, speed=(len(tokens)-1)/(last-first))


def run(args):
    tok = Tokenizer.from_gguf(args.model)
    cmd = [str(args.exe.resolve()), "--model", str(args.model), "--serve"]
    if args.strata:
        cmd.extend(["--ctx", str(args.context), "--tmax", str(args.chunk)])
        if args.dmtp5:
            cmd.extend(["--dmtp5", str(args.dmtp5)])
    else:
        cmd.extend(["--max-context", str(args.context), "--chunk", str(args.chunk)])
    ref = []
    if args.reference:
        ref = list(map(json.loads, args.reference.read_text().splitlines()))
    tests = list(prompts(args.limit, args.files))
    if args.reference and len(ref) != len(tests):
        raise ValueError("Reference case count differs")
    steps, elapsed = 0, 0.0
    prompt_tokens, prefill_ms, first_tokens = 0, 0.0, 0.0
    with args.out.open("x") as out, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                     text=True) as proc:
        try:
            while read_line(proc)[0] != "READY":
                pass
            for i, test in enumerate(tests):
                result = measure(proc, tok, *test)
                name, tokens = result["case"], result["tokens"]
                print(json.dumps(dict(cmd=cmd, **result)), file=out, flush=True)
                print(name, len(tokens), result["done"][5], round(result["speed"], 2), flush=True)
                if ref and (any(result[k] != ref[i][k] for k in ("case", "ids", "tokens"))
                            or result["done"][5] != ref[i]["done"][5]):
                    raise ValueError(f"Parity failure for {name}")
                if name not in ("warm", "arith"):
                    prompt_tokens += len(result["ids"])
                    prefill_ms += float(result["done"][3])
                    first_tokens += result["ttft"]
                    steps += len(tokens) - 1
                    elapsed += result["decode"]
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
    if proc.returncode:
        raise RuntimeError(f"Engine exited with {proc.returncode}")
    if prefill_ms > 0:
        print(f"{prompt_tokens} prompt tokens, engine prefill {1000*prompt_tokens/prefill_ms:.2f} tokens/s")
    print(f"Client totals: {first_tokens:.3f} s to first tokens, {first_tokens + elapsed:.3f} s to last tokens")
    print(f"{steps} decode steps in {elapsed:.3f} s, {steps/elapsed:.2f} tokens/s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--context", type=int, default=1048576)
    parser.add_argument("--chunk", type=int, default=512, help="Prompt chunk size (--tmax for Strata)")
    parser.add_argument("--limit", type=int, default=2048)
    parser.add_argument("--strata", action="store_true")
    parser.add_argument("--dmtp5", type=Path)
    parser.add_argument("--reference", type=Path, help="Require identical prompts, outputs and stop reasons")
    parser.add_argument("--files", type=Path, nargs="+", help="Replace the six extra problems with UTF-8 prompt files")
    args = parser.parse_args()
    if args.chunk < 1:
        parser.error("--chunk must be positive")
    if args.dmtp5 and not args.strata:
        parser.error("--dmtp5 needs --strata")
    run(args)
