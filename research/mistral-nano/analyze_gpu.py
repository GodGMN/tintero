"""Verify the paired design and summarize the three archived CSV files."""
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median


def require(ok, message):
    if not ok:
        raise ValueError(message)


def table(file):
    with file.open() as f:
        return list(csv.DictReader(f))


def positive(s):
    v = float(s)
    require(math.isfinite(v) and v > 0, "Invalid timing")
    return v


def compare_q6(file):
    groups = defaultdict(list)
    for r in table(file):
        key = tuple(int(r[k]) for k in ("cols", "rows", "tokens"))
        groups[key].append(r)
    shapes = [(3072, 9216), (3072, 4608), (3072, 4096), (4096, 3072)]
    require(set(groups) == {(*s, n) for s in shapes for n in (384, 385, 511, 512)}, "Missing Q6 shape")
    print("Q6 | cols rows n | median pack A B (ms) | median paired time delta % [min,max] | rounds faster")
    for key, group in groups.items():
        require([(int(r["pass"]), int(r["order"]), r["kernel"]) for r in group] ==
                [(p, i, k) for p in range(5) for i, k in enumerate("PABBA")], "Bad Q6 order")
        values = [positive(r["mean_ms"]) for r in group]
        a = [(x+y)/2 for x, y in zip(values[1::5], values[4::5])]
        b = [(x+y)/2 for x, y in zip(values[2::5], values[3::5])]
        d = [(y/x-1)*100 for x, y in zip(a, b)]
        print(*key, f"{median(values[::5]):.5f} {median(a):.5f} {median(b):.5f}",
              f"{median(d):+.2f} [{min(d):+.2f},{max(d):+.2f}] {sum(i<0 for i in d)}/5")


def compare_pp(file):
    groups = defaultdict(list)
    for r in table(file):
        groups[int(r["n"])].append(r)
    require(set(groups) == {2047, 4032}, "Missing prefill size")
    print("\nFull prefill | n | ms ABBA | tok/s A B | rate delta % | paired rate deltas %")
    for n, rows in groups.items():
        require([(int(r["pass"]), int(r["paired"])) for r in rows] ==
                list(enumerate((1, 0, 1, 1, 0), -1)), "Bad prefill order")
        a, b, c, d = [positive(r["ms"]) for r in rows[1:]]
        print(n, a, b, c, d, f"{2000*n/(a+d):.2f} {2000*n/(b+c):.2f} {100*((a+d)/(b+c)-1):+.2f}",
              f"{100*(a/b-1):+.2f} {100*(d/c-1):+.2f}")


def compare_tg(file):
    groups = defaultdict(list)
    for r in table(file):
        groups[int(r["case"])].append(r)
    require(set(groups) == set(range(22)), "Missing case")
    for i, rows in groups.items():
        require([(int(r["pass"]), int(r["minimum"])) for r in rows] ==
                list(enumerate((0, 4, 0, 4, 4, 0), -2)), "Bad decode order")
        for field in ("steps", "n", "stop", "pp_ms"):
            require(len({r[field] for r in rows}) == 1, f"Case {i}: inconsistent {field}")
        for field in ("matched", "saved", "proposed"):
            require(len({r[field] for r in rows[1:5] if r["minimum"] == "4"}) == 1, "Unstable drafting")
        for r in rows:
            require(r["stop"] in ("stop", "length"), "Unexpected stop")
            require(int(r["saved"]) <= int(r["matched"]) <= int(r["proposed"]), "Invalid acceptance")
            require(int(r["proposed"]) + int(r["saved"]) <= int(r["steps"]), "Invalid steps")
            require(r["minimum"] == "4" or not int(r["proposed"]), "Greedy draft")
            positive(r["ms"])
        for r in rows:
            costs = [float(r[f]) for f in ("single_ms", "hit_ms", "miss_ms", "rollback_ms")]
            require(all(math.isfinite(v) and v >= 0 for v in costs) and
                    sum(costs) <= float(r["ms"])+0.01, "Invalid decode timing breakdown")
    sets = {"original": range(16), "code": [3, 13], "json": [2, 12], "boundary": range(6, 11),
            "other": [0, 1, 4, 5, 11, 14, 15], "extra": range(16, 22), "new_code": [16, 17],
            "new_chat": [18, 19], "new_lookup": [20, 21]}
    print("\nDecode | group input steps stop_eos proposed saved | avg ms A B | tok/s A B | delta % paired % % | PP once ms")
    for name, ids in sets.items():
        def total(field, j, ids=ids):
            return sum(float(groups[i][j][field]) for i in ids)
        steps = int(total("steps", 0))
        offered, saved = int(total("proposed", 3)), int(total("saved", 3))
        stops = sum(groups[i][0]["stop"] == "stop" for i in ids)
        pp = total("pp_ms", 0)
        a, b, c, d = [total("ms", j) for j in range(2, 6)]
        x, y = (a+d)/2, (b+c)/2
        print(name, int(total("n", 0)), steps, stops, offered, saved, f"{x:.3f} {y:.3f}",
              f"{1000*steps/x:.2f} {1000*steps/y:.2f} {100*(x/y-1):+.2f}",
              f"{100*(a/b-1):+.2f} {100*(d/c-1):+.2f} {pp:.3f}")
        if name not in ("original", "extra"):
            continue
        if name == "original":
            require((steps, offered, saved, int(total("n", 0))) == (1062, 134, 121, 19646), "Historical drift")
        budget = 0.0
        for i in ids:
            _, _, first, trial, _, last = groups[i]
            replaced = int(trial["proposed"]) + int(trial["saved"])
            if replaced:
                budget += replaced * (float(first["ms"]) + float(last["ms"])) / (2 * int(first["steps"]))
        if offered:
            print(f"  implied break-even / effective cost (ms per proposal) {budget/offered:.3f} "
                  f"{(budget-x+y)/offered:.3f}")

        def avg(field):
            return (total(field, 3) + total(field, 4))/2
        single = steps - offered - saved
        print("  single / accepted / rejected / pair overall (ms), warm rollback (ms), total savings %")
        def ratio(value, n):
            return f"{value/n:.4f}" if n else "-"
        print(" ", ratio(avg("single_ms"), single), ratio(avg("hit_ms"), saved),
              ratio(avg("miss_ms"), offered-saved), ratio(avg("hit_ms")+avg("miss_ms"), offered),
              ratio(total("rollback_ms", 1), offered-saved), f"{100*(x-y)/(pp+x):.3f}")
        print("  avg unassigned wall time (ms) incl. index, rollback and sync",
              f"{y-avg('hit_ms')-avg('miss_ms')-avg('single_ms'):.3f}")
    print("\nBy case | case n proposals saved mean verification ms | delta %")
    for i, rows in groups.items():
        _, _, a, b, c, d = rows
        offered = int(b["proposed"])
        cost = sum(float(r["hit_ms"]) + float(r["miss_ms"]) for r in (b, c))
        delta = (float(a["ms"])+float(d["ms"]))/(float(b["ms"])+float(c["ms"]))-1
        print(i, a["n"], offered, b["saved"], f"{cost/(2*offered):.3f}" if offered else "-", f"{100*delta:+.2f}")


if __name__ == "__main__":
    folder = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).with_name("gpu")
    compare_q6(folder / "q6.csv")
    compare_pp(folder / "prefill.csv")
    compare_tg(folder / "decode.csv")
