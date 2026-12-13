"""Run or rescore the R9700 quality, decode and long-context checks from the repository root."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from ik2_retrieval import ROOT, Tokenizer, responses


def cases(tokenizer, folder, extended):
    text = (ROOT / "data/bench-corpus/prompt_8k.txt").read_text()
    background = folder / "background.jsonl"
    background.write_text(json.dumps({"question": text}) + "\n")
    questions = ROOT / "tests/fixtures/ik2-quality.jsonl"
    mc = [sys.executable, ROOT / "tests/ik2_multiple_choice.py", "--tokenizer", tokenizer, "--data", questions]
    if extended:
        ids = Tokenizer.from_dir(tokenizer).encode(text)
        slices = [(128, 8, 17)] + [(n, offset, 129) for n in (512, 2048, 4096) for offset in range(3)]
        yield "speed", None, [f"GEN {limit} 0 1 1 - " + ",".join(map(str, ids[i:i+n])) for n, i, limit in slices]
    suites = [
        ("short", mc),
        ("prefix", mc + ["--prefix-tokens", "2048", "--background", background, "--min-cached", "2048"]),
    ]
    if extended:
        suites.append(("long", [sys.executable, ROOT / "tests/ik2_retrieval.py", "--tokenizer", tokenizer,
                                "--data", background, "--depths", "32704,65472,131008", "--max-tokens", "64",
                                "--direct-answer", "--decode-steps", "32"]))
    for name, command in suites:
        lines = subprocess.check_output(command, text=True).splitlines()
        if not lines or lines.pop() != "QUIT":
            raise ValueError(f"{name}: incomplete request stream")
        yield name, command, lines


def score_speed(runs):
    for (ids, seen, cached, finish, pp, tg), n in zip(runs, [128] + [512] * 3 + [2048] * 3 + [4096] * 3, strict=True):
        if seen != n or cached or finish != "length" or len(ids) != (17 if n == 128 else 129) or min(pp, tg) <= 0:
            raise ValueError(f"invalid speed sample for {n} tokens")
    for n in (512, 2048, 4096):
        group = [r for r in runs if r[1] == n]
        print(json.dumps(dict(prompt=n, prefill_tok_s=median(n / r[4] for r in group),
                              decode_tok_s=median(128 / r[5] for r in group))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("preset", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--engine", help="override the binary in the preset")
    parser.add_argument("--extended", action="store_true", help="include speed and 128K retrieval checks")
    parser.add_argument("--compare", type=Path, help="require identical token IDs and cache use in a matching log")
    parser.add_argument("--score", type=Path, help="reuse a raw log from the same requests")
    args = parser.parse_args()
    cfg = json.loads(args.preset.read_text())
    folder = args.output
    raw = args.score or folder / "engine.log"
    names = ("short", "prefix", "long") if args.extended else ("short", "prefix")
    outputs = [folder / "background.jsonl"]
    outputs.extend(folder / f"{name}.{ext}" for name in names for ext in ("log", "jsonl"))
    for option, source, targets in (("--compare", args.compare, [raw, *outputs]), ("--score", args.score, outputs)):
        if source is None:
            continue
        if not source.is_file():
            parser.error(f"{option} needs an existing log file: {source}")
        for path in targets:
            if path.exists() and source.samefile(path):
                parser.error(f"{option} and {path} refer to the same file")
    folder.mkdir(parents=True, exist_ok=True)
    suites = list(cases(cfg["tokenizer"], folder, args.extended))
    if not args.score:
        options = cfg["args"]
        options[options.index("--max-context") + 1] = "131072" if args.extended else "32768"
        env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_")}
        commands = [line for _, _, lines in suites for line in lines]
        with raw.open("w") as log:
            subprocess.run([args.engine or cfg["exe"], *options, "--serve-ik2"], env=env | cfg["env"],
                           input="\n".join(commands + ["QUIT", ""]), text=True, stdout=log, check=True)
    lines = raw.read_text().splitlines(keepends=True)
    ends = [i + 1 for i, line in enumerate(lines) if line.startswith("@END ")]
    runs = list(responses(lines))
    if len(runs) != sum(len(batch) for _, _, batch in suites):
        raise ValueError("unexpected number of engine responses")
    if args.compare:
        reference = list(responses(args.compare.read_text().splitlines()))
        if len(reference) != len(runs):
            raise ValueError(f"expected {len(runs)} reference responses, got {len(reference)}")
        for index, (old, new) in enumerate(zip(reference, runs), 1):
            if old[:4] != new[:4]:
                raise ValueError(f"request {index} differs in tokens, prompt length, prefix reuse or finish reason")
        print(f"Matched {len(runs)} responses")
    start = count = 0
    for name, command, batch in suites:
        count += len(batch)
        stop = ends[count - 1]
        chunk = lines[start:stop]
        start = stop
        if not command:
            score_speed(list(responses(chunk)))
            continue
        log = folder / f"{name}.log"
        log.write_text("".join(chunk))
        result = subprocess.check_output(command + ["--score", log], text=True)
        if name == "long":
            for line in result.splitlines():
                row = json.loads(line)
                if row["cached"] or row["replay_cached"] != row["prompt"]:
                    raise ValueError(f"unexpected prefix reuse at {row['prompt']} tokens")
        (folder / f"{name}.jsonl").write_text(result)
        print(name, result.strip() if name == "long" else result.splitlines()[-1])


if __name__ == "__main__":
    main()
