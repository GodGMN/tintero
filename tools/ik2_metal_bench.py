"""Measure greedy Metal decode and verify token parity across drafting modes."""
import argparse
import json
from pathlib import Path
import subprocess

from strata_tokenizer import Tokenizer


PROMPTS = {
    "warm": "The capital of France is",
    "python": ("Implement a Python function that returns all prime numbers up to n using the sieve "
               "of Eratosthenes. Include type hints and a docstring.\n\n```python\n"),
    "story": "Write a story about a violinist who hears tomorrow’s weather through her instrument.\n\nThe first time",
    "sql": ("Write a PostgreSQL query showing the three most active customers in each city by number "
            "of purchases. Include ties.\n\n```sql\nWITH"),
    "prose": "Explain why the sky appears red at sunset, in one paragraph for a science student.\n\nAt sunset",
}
HOLDOUT = {
    "warm": PROMPTS["warm"],
    "python": "Write a Python function to compute the moving average of a sequence with a sliding window using a deque. Include type hints.\n\n```python\n",
    "story": "Tell a story about a tailor who mends shadows at midnight.\n\nOn the last evening of July,",
    "sql": "Write a PostgreSQL query that finds gaps between consecutive train arrivals for each station using a window function.\n\n```sql\nWITH",
    "prose": "Explain how a compass works on a ship at sea. Use everyday language.\n\nA compass"
}

MODES = ["base", "fixed", "adaptive"]


def generate(engine, ids, count):
    print("GEN", count, ",".join(map(str, ids)), file=engine.stdin, flush=True)
    tokens = []
    for line in engine.stdout:
        if line.startswith("T "):
            tokens.append(int(line.split()[1]))
        elif line.startswith("ERR "):
            raise RuntimeError(line)
        elif line.startswith("DONE "):
            _, n, _, pp, dec, finish, accepted, offered, reuse = line.split()
            if int(n) != len(tokens) or len(tokens) < 2 or int(reuse) or finish == "cancel":
                raise RuntimeError(line)
            return dict(tokens=tokens, generated=len(tokens), prefill_ms=float(pp), decode_ms=float(dec),
                        tg=round((len(tokens) - 1) * 1000 / float(dec), 2),
                        accepted=int(accepted), offered=int(offered))
    raise RuntimeError("engine exited during generation")


def run(args, mode, reference, output):
    suffix = "" if mode == "base" else "-dspark"
    cfg = json.loads(Path(f"docs/inkling2-mini/metal-apple-silicon{suffix}.json").read_text())
    tok = Tokenizer.from_dir(cfg["tokenizer"])
    cmd = [args.exe or cfg["exe"], "--serve", *cfg["args"]]
    if mode == "adaptive":
        cmd.append("--adaptive")
    log = args.out / (mode + ".log")
    with log.open("w") as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                               stderr=err, text=True) as engine:
        try:
            for line in engine.stdout:
                if line.startswith("READY "):
                    break
            else:
                raise RuntimeError(f"load failed, see {log}")
            prompts = HOLDOUT if args.holdout else PROMPTS
            for name, prompt in prompts.items():
                ids = tok.encode(prompt)
                result = generate(engine, ids, 2 if name == "warm" else args.tokens)
                same = result["tokens"] == reference.setdefault(name, result["tokens"])
                print(json.dumps(dict(mode=mode, case=name, prompt_tokens=len(ids), match=same, **result)), file=output, flush=True)
                print(mode, name, result["tg"], "tok/s", flush=True)
                if not same:
                    print(f"token mismatch in {mode} on {name}", flush=True)
        finally:
            if engine.poll() is None:
                print("QUIT", file=engine.stdin, flush=True)
                engine.wait(timeout=45)


def summarize(rows):
    print("Pooled tokens/s excluding warmup")
    for mode in dict.fromkeys(row["mode"] for row in rows):
        cases = [row for row in rows if row["mode"] == mode and row["case"] != "warm"]
        pp = 1000 * sum(r["prompt_tokens"] for r in cases) / sum(r["prefill_ms"] for r in cases)
        tg = 1000 * sum(r["generated"] - 1 for r in cases) / sum(r["decode_ms"] for r in cases)
        same = sum(r["match"] for r in cases)
        print(f"{mode:10} prefill {pp:.2f}  decode {tg:.2f}  matched {same}/{len(cases)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="new directory for token IDs and engine logs")
    parser.add_argument("--holdout", action="store_true", help="use a second set of four fresh prompts")
    parser.add_argument("--exe", help="override the preset engine path")
    parser.add_argument("--tokens", type=int, default=81)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if args.tokens < 2 or args.modes[0] != "base":
        parser.error("start with base and request at least two tokens")
    args.out.mkdir(parents=True, exist_ok=False)
    reference = {}
    with (args.out / "results.jsonl").open("w") as output:
        for mode in args.modes:
            run(args, mode, reference, output)
    rows = [json.loads(line) for line in (args.out / "results.jsonl").read_text().splitlines()]
    summarize(rows)
    if any(not row["match"] for row in rows):
        raise SystemExit("token mismatch, see results.jsonl")
