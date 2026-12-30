"""Audit the recorded GPU runs. No network, tokenizer, weights or GPU needed."""
import argparse
import ast
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from analyze_gpu import compare_q6, positive, require, table

BATCH = {"A": 512, "B": 1024, "C": 2048, "D": 4096, "E": 512, "F": 4096, "K": 512, "M": 2048, "L": 4096}
SCENARIOS = ["edge-1", "edge", "edge+1", "code", "records", "long"]


def ids(row):
    return [int(i) for i in row["output"].split()]


def check_case(index, rows, spec, cap, measured, *, batch=BATCH, strict="ABCDEF"):
    task, size, order, digest = spec.split()
    require(len(digest) == 64 and int(digest, 16) > 0 and task in ("prompt", "code"), "Bad fixture")
    require("".join(r["arm"] for r in rows) == order and order.startswith("A"), "Wrong order")
    require(len(rows) == len(order), "Bad row count")
    if measured and task == "prompt":
        # DMix tokenizer, [/THINK] 595 EOS. Check the user-visible answer
        # independently of the complete sequence, which can differ for K16.
        print("Correct record 52", size, sum(ids(r)[-3:] == [35, 32171, 2] for r in rows), "/", len(rows))
    ref = ids(rows[0])
    for step, row in enumerate(rows):
        arm = row["arm"]
        require(row["tokens"] == size and int(row["pass"]) == step and int(row["case"]) == index,
                "Unexpected input or sequence")
        require(int(row["batch"]) == batch[arm], "Batch mismatch")
        positive(row["pp_s"])
        positive(row["tg_s"])
        out = ids(row)
        require(0 < len(out) == int(row["n_out"]) <= cap and all(0 <= i < 262144 for i in out),
                "Invalid output IDs")
        require(2 not in out[:-1] and (row["stop"] == "eos" if out[-1] == 2 else
                (row["stop"] == "limit" and len(out) == cap)), "Bad stop reason")
        prefix = next((i for i, (a, b) in enumerate(zip(ref, out)) if a != b), min(len(ref), len(out)))
        require(int(row["common"]) == prefix and int(row["ids"]) == int(out == ref), "Bad ID comparison")
        flags = [int(row[k]) for k in ("logits", "state", "kv", "ids")]
        require(set(flags) <= {0, 1}, "Bad parity flags")
        for k in ("rel_l2", "max_abs"):
            e = float(row[k])
            require(math.isfinite(e) and e >= 0 and (not flags[0] or e == 0), "Invalid error")
        if arm in strict:
            require(all(flags), f"Parity failure at case {index}, arm {arm}, pass {step}")
    if measured:
        require(order == order[::-1] and set(Counter(order).values()) == {2}, "Not a mirrored trial")


def time_sum(rows, arm, field="pp_s"):
    return sum(positive(r[field]) for r in rows if r["arm"] == arm)


def report(folder, second=False):
    labels = ["edge+1", "code", "long"] if second else SCENARIOS
    caps = [8, 256, 48] if second else [8, 8, 8, 48, 48, 48]
    warm = 1 if second else 3
    specs = (folder/"prompts.txt").read_text().splitlines()
    cases = defaultdict(list)
    for row in table(folder/"prefill.csv"):
        cases[int(row["case"])].append(row)
    require(list(cases) == list(range(1, len(labels)+1)) and len(specs) == len(labels), "Missing input")
    if second:
        primary = (folder.parent/"prompts.txt").read_text().splitlines()
        for row, i in zip(specs, (2, 3, 5)):
            require(row.split()[-1] == primary[i].split()[-1], "Different input on follow-up")
    print("Reservation", "2048" if second else "4096")
    for idx, rows in cases.items():
        check_case(idx, rows, specs[idx-1], caps[idx-1], idx > warm)
    print("case arm pp1_s pp2_s pp_tok_s delta% pair_1% pair_2% tg_tok_s same_IDs common rel_L2 max_abs")
    for idx, rows in cases.items():
        if idx <= warm:
            continue
        a = [positive(r["pp_s"]) for r in rows if r["arm"] == "A"]
        for arm in BATCH:
            pair = [r for r in rows if r["arm"] == arm]
            if not pair:
                continue
            b = [positive(r["pp_s"]) for r in pair]
            pp = 2*int(rows[0]["tokens"])/sum(b)
            tg = sum(int(r["n_out"])-1 for r in pair)/time_sum(rows, arm, "tg_s")
            agree = sum(int(r["ids"]) for r in pair)
            intervals = [100*(t/u-1) for t, u in zip(a, b)]
            worst = max(float(r["max_abs"]) for r in pair)
            rel = max(float(r["rel_l2"]) for r in pair)
            print(labels[idx-1], arm, f"{b[0]:.4f} {b[1]:.4f} {pp:.2f} {100*(sum(a)/sum(b)-1):+.2f}",
                  *(f"{v:+.2f}" for v in intervals), f"{tg:.2f} {agree}/2",
                  min(int(r["common"]) for r in pair), f"{rel:.6g} {worst:.6g}")
        for baseline, candidate in [("A", "E"), ("D", "F"), ("D", "L"), ("K", "L"), ("C", "M")]:
            if time_sum(rows, candidate):
                delta = time_sum(rows, baseline)/time_sum(rows, candidate)-1
                print(f"{candidate} vs {baseline}: {delta:+.2%}")
    for arms in ["ABCDEF", "KML"]:
        group = [r for rows in cases.values() for r in rows if r["arm"] in arms]
        print(arms, len(group), "matches vs A", {k: sum(int(r[k]) for r in group)
                                               for k in ("logits", "state", "kv", "ids")})
    print("K16 errors (min, median, max)")
    errors = [float(r["rel_l2"]) for rows in cases.values() for r in rows if r["arm"] in "KML"]
    print(min(errors), median(errors), max(errors))


def answers(folder, gguf, *, first_case=2):
    """Check only the visible answers using the GGUF. Never run generated code."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/nemochonk"))
    from bench import Tokenizer
    tok = Tokenizer.from_gguf(gguf)
    loop = "def apply_steps(x):\n    for step in (step_1, step_2, step_3, step_4, step_5):\n        x=step(x)\n    return x"
    straight = "def apply_steps(x):\n" + "".join(f"    x=step_{i}(x)\n" for i in range(1, 6)) + "    return x"
    expected = {ast.dump(ast.parse(code)): name for code, name in [(loop, "loop"), (straight, "explicit")]}
    counts = Counter()
    for r in table(folder/"prefill.csv"):
        if int(r["case"]) < first_case:
            continue
        tokens = ids(r)
        require(35 in tokens and tokens[-1] == 2, "Unfinished follow-up")
        text = tok.decode(tokens[tokens.index(35)+1:-1]).strip()
        if int(r["case"]) == first_case:
            result = expected.get(ast.dump(ast.parse(text)), "other")
        else:
            result = "595" if text == "595" else "other"
        counts[r["arm"], result] += 1
    print("Follow-up answers", counts)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).parent/"gpu/radiance")
    parser.add_argument("--gguf", type=Path, help="optionally check final text with the DMix tokenizer")
    args = parser.parse_args()
    compare_q6(args.root/"k16.csv")
    report(args.root)
    if (args.root/"followup").is_dir():
        report(args.root/"followup", second=True)
    if args.gguf:
        answers(args.root/"followup", args.gguf)
