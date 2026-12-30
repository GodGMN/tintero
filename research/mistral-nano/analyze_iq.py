"""Audit live IQ projection timings and the separate held-out prefill trials."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

from analyze_gpu import positive, require, table
from analyze_rad import answers, check_case, ids, time_sum

BATCH = {arm: 512 if arm in "AE" else 2048 for arm in "ACEFIMJ"}
TYPES = {("up", 16): 9, ("up", 17): 19, ("down", 16): 18, ("down", 18): 10}


def projections(folder):
    data = table(folder/"projections.csv" if (folder/"projections.csv").is_file() else folder/"iq.csv")
    formats = {}
    for n in (512, 2048):
        costs = defaultdict(lambda: [0.0]*10)
        schedule = {}
        seen = set()
        work = slots = tails = changed = values = 0
        largest = 0
        for r in data:
            if int(r["batch"]) != n:
                continue
            layer, v = int(r["layer"]), int(r["variant"])
            name, ty = r["dir"], int(r["type"])
            key = layer, name, v
            require(key not in seen and (name, ty) in TYPES, "Duplicate or unexpected IQ entry")
            require(formats.setdefault((layer, name), ty) == ty, "Type changed during calibration")
            seen.add(key)
            groups, short, used = (int(r[k]) for k in ("groups", "short", "work"))
            require(0 <= short <= groups and n*10 <= used <= groups*16 <= n*10+512*15,
                    "Invalid tile counts")
            info = groups, short, used
            require(schedule.setdefault(layer, info) == info, "Different schedule across projections")
            errors = int(r["changed"])
            rel = float(r["rel_l2"])
            num = n*10*(4096 if name == "up" else 768)
            require(0 <= errors <= num and 0 <= rel < 1e-5, "Projection error out of bounds")
            if v < 6:
                require(errors == rel == 0, "Inexact partial reduction")
            if v == 0 and name == "up":
                work += used
                slots += groups*16
                tails += short
            if v == 7:
                values += num
                changed += errors
                largest = max(largest, rel)
            costs[name, ty][v] += median(positive(r[f"t{i}"]) for i in range(4))
        require(seen == {(l, d, v) for l in range(28) for d in ("up", "down") for v in range(10)},
                "Missing projection")
        require(Counter((r["dir"], int(r["type"])) for r in data
                        if int(r["batch"]) == n and r["variant"] == "0") == TYPES, "DMix type counts")
        useful = n*10*28
        print(f"Batch {n}, groups {slots//16}, short {tails}, slots {slots}, adaptive {work}, live {useful}")
        print(f"Method 7: {changed}/{values} changed, max relative L2 {largest:.4g}")
        print("direction type 0 1 2 3 4 5 6 7 8 9 strict fast")
        exact = relaxed = 0
        for key, times in sorted(costs.items()):
            def choose(limit):
                i = min(range(limit), key=times.__getitem__)
                return i if times[i] < .98*times[0] else 0
            strict, fast = choose(6), choose(10)
            exact += times[strict]
            relaxed += times[fast]
            print(*key, *(f"{t:.3f}" for t in times), strict, fast)
        sums = list(map(sum, zip(*costs.values())))
        print("total ms", *(f"{t:.3f}" for t in sums))
        for mode, ms in [("strict", exact), ("fast", relaxed)]:
            print(f"{mode} {ms:.3f} ms, reduction {1-ms/sums[0]:.2%}, speedup {sums[0]/ms:.3f}x")
    require(len(data) == 1120, "Unexpected batch")


def trials(folder):
    specs = (folder/"prompts.txt").read_text().splitlines()
    historical = (Path(__file__).parent/"gpu/radiance/prompts.txt").read_text().splitlines()
    require(len(specs) == 6 and [s.split()[-1] for s in specs[2:]] ==
            [s.split()[-1] for s in historical[2:]], "Prompt mismatch with Radiance controls")
    cases = defaultdict(list)
    for r in table(folder/"prefill.csv"):
        cases[int(r["case"])].append(r)
    require(list(cases) == list(range(1, 7)), "Missing case")
    for index, n, arm in [(1, "512", "T"), (2, "2048", "U")]:
        r, = cases[index]
        require(r["tokens"] == r["batch"] == n and r["arm"] == arm, "Calibration missing")
    for index, cap in [(3, 8), (4, 256), (5, 48), (6, 48)]:
        rows = cases[index]
        require(set(r["arm"] for r in rows) == set(BATCH), "Missing arm")
        check_case(index, rows, specs[index-1], cap, index > 3, batch=BATCH, strict="ACEF")
        if index == 3:
            continue
        print("case arm pp1_s pp2_s pp_tok/s delta_A paired_baseline delta_1 delta_2 delta_mean "
              "tg_tok/s common max_rel_l2 max_abs stop n_out")
        for arm, base in zip("ACEFIMJ", "AAACCCM"):
            pair = [r for r in rows if r["arm"] == arm]
            ctrl = [r for r in rows if r["arm"] == base]
            elapsed = time_sum(rows, arm)
            pp = 2*int(rows[0]["tokens"])/elapsed
            tg = sum(len(ids(r))-1 for r in pair)/time_sum(rows, arm, "tg_s")
            gains = [positive(a["pp_s"])/positive(b["pp_s"])-1 for a, b in zip(ctrl, pair)]
            require(ids(pair[0]) == ids(pair[1]), "Unstable greedy generation between repeats")
            print(index, arm, *(f"{float(r['pp_s']):.4f}" for r in pair), f"{pp:.2f}",
                  f"{time_sum(rows, 'A')/elapsed-1:+.2%}", base, *(f"{g:+.2%}" for g in gains),
                  f"{time_sum(rows, base)/elapsed-1:+.2%}", f"{tg:.2f}", pair[0]["common"],
                  *(max(float(r[k]) for r in pair) for k in ("rel_l2", "max_abs")),
                  pair[0]["stop"], pair[0]["n_out"])
    for arms in ["ACEF", "I", "M", "J"]:
        selected = [r for i in (4, 5, 6) for r in cases[i] if r["arm"] in arms]
        print(arms, len(selected), "matches", {k: sum(int(r[k]) for r in selected)
                                              for k in ("logits", "state", "kv", "ids")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", nargs="?", type=Path, default=Path(__file__).parent/"gpu/iq")
    parser.add_argument("--gguf", type=Path, help="decode final answers with the local DMix tokenizer")
    parser.add_argument("--projections-only", action="store_true")
    args = parser.parse_args()
    projections(args.folder)
    if not args.projections_only:
        trials(args.folder)
        if args.gguf:
            answers(args.folder, args.gguf, first_case=4)
