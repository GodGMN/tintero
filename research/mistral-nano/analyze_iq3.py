"""Audit the host oracle, IQ3 schedules, calibration and paired traces."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from analyze_gpu import positive, require, table
from analyze_profile import ROOT, SIZES, LIMITS, profile, family
from analyze_reuse import TYPES
from iq3_inputs import OLD, ORDERS

BASE = "iq_trial::full_dot<18,4096,true>"
MASKS = dict(J=8693, B=25077)
IQ3_LAYERS = {i for (i, d), t in TYPES.items() if d == "down" and t == 18}


def verify_inputs(folder):
    for name in ("reuse.txt", "plan.txt"):
        require((folder/name).read_bytes() == (OLD/name).read_bytes(), "IQ2, K16 or index plan changed")
    old = (OLD/"prompts.txt").read_text().splitlines()
    new = (folder/"prompts.txt").read_text().splitlines()
    for before, after, (case, order) in zip(old, new, ORDERS.items(), strict=True):
        task, n, _, digest = before.split()
        require(case == task and after.split() == [case, n, order, digest], "Input changed")
    samples = table(folder/"host.csv")
    require([int(r["layer"]) for r in samples] == [14,15,17,18,19,20,22,23,24,25] and
            all(int(r["routes"]) == 481 and int(r["compared"]) == 481*16*6 for r in samples),
            "Missing host results")
    resources = table(folder/"resources.csv")
    expected = {(1, 4)} | {(w, u) for w in (2, 4) for u in (1, 2, 4)}
    for r in resources:
        key = int(r["width"]), int(r["unroll"])
        require(key in expected and r["type"] == "18" and r["cols"] == "4096" and
                all(int(r[k]) == 0 for k in ("private", "vgpr_spill", "sgpr_spill")), "Kernel metadata")
        expected.remove(key)
    require(not expected, "Missing kernels")
    print("Scalar host comparisons", sum(int(r["compared"]) for r in samples))


def historical():
    observed = {}
    for name in ("coverage_control.csv", "coverage.csv"):
        for r in table(OLD/name):
            case = r.pop("case").split("_")[0]
            key = case, int(r["chunk"]), int(r["layer"])
            require(observed.setdefault(key, r) == r, "Historical schedule changed")
    for case in SIZES:
        group = [r for (task, i, l), r in observed.items() if task == case and l in IQ3_LAYERS]
        counters = Counter()
        for r in group:
            counters.update({k: int(v) for k, v in r.items()})
        n = 10*counters["batch"]
        t, p, q = (counters[k] for k in ("tiles", "pairs", "quads"))
        print(case, "IQ3", t, "tiles", p, "pairs", q, "quads",
              f"paired blocks {2*p/t:.2%} quad blocks {4*q/t:.2%}",
              f"paired routes {counters['paired_routes']/n:.2%} quad routes {counters['quad_routes']/n:.2%}",
              f"logical savings max2 {p/t:.2%} max4 {(p+q)/t:.2%}")
    return observed


def calibration(folder):
    require(len(IQ3_LAYERS) == 10, "Wrong model layout")
    expected = {(n, l, j) for n in (512, 2048) for l in IQ3_LAYERS for j in range(7)}
    costs, shapes, tested = defaultdict(Counter), {}, 0
    for r in table(folder/"iq3.csv"):
        n, l, j = key = tuple(int(r[k]) for k in ("batch", "layer", "id"))
        require(key in expected and r["type"] == "18" and r["cols"] == "4096",
                "Duplicate or unexpected IQ3 candidate")
        expected.remove(key)
        require(int(r["items"]) == n*10*768 and int(r["mismatch"]) == 0, "IQ3 output changed")
        if j:
            tested += int(r["items"])
        t, p, q = shape = tuple(int(r[k]) for k in ("tiles", "pairs", "quads"))
        require(n*10 <= 16*t <= n*10+512*15 and 0 <= 4*q <= 2*p <= t and
                shapes.setdefault((n, l), shape) == shape, "IQ3 group counts")
        costs[n][j] += median(positive(r[f"t{i}"]) for i in range(6))
    require(not expected, "Missing calibration")
    print("GPU FP32 comparisons", tested)
    plan = {}
    for row in (folder/"iq3.txt").read_text().splitlines():
        n, cols, t, p, q, b = map(int, row.split())
        require((cols, t) == (4096, 18) and n in costs and n not in plan, "Invalid IQ3 key")
        ms = costs[n]
        winner = min(range(7), key=ms.get)
        if ms[winner] >= .98*ms[0]:
            winner = 0
        require((p, q, b) == (min(range(1,4), key=ms.get), min(range(4,7), key=ms.get), winner),
                "Incorrect variant selection")
        plan[n] = b
        print(n, "pair, quad, chosen", p, q, b, "ms", *(f"{ms[i]:.5f}" for i in range(7)),
              "saved", *(f"{1-ms[i]/ms[0]:+.2%}" for i in (p, q, b)))
    require(plan.keys() == costs.keys(), "Incomplete plan")
    return plan


def validate_trials(folder, observed):
    ref = {r["case"]: r for file in ("control.csv", "trace.csv")
           for r in table(OLD/file) if r["arm"] == "B"}
    runs = table(folder/"trace.csv")
    order = [(case, i, arm) for case, seq in ORDERS.items() if case != "cal" for i, arm in enumerate(seq)]
    pace = iter(table(folder/"pace.csv"))
    for pos, n in [(0, 2048), (2048, 512)]:
        row = next(pace)
        require((row["tag"], int(row["pos"]), int(row["n"])) == ("cal_0_C", pos, n),
                "Missing calibration blocks")
    counts = iter(table(folder/"coverage.csv"))
    gaps = iter(table(folder/"gaps.csv"))
    elapsed = defaultdict(list)
    for (case, i, arm), r in zip(order, runs, strict=True):
        tag = f"{case}_{i}_{arm}"
        require((r["case"], int(r["pass"]), r["arm"]) == (case, i, arm) and
                int(r["mask"]) == MASKS[arm] and int(r["tokens"]) == SIZES[case] and
                r["match"] == "1", "Unexpected pass")
        require(all(r[k] == ref[case][k] for k in ("logits", "state", "kv", "output", "stop")),
                f"Different result from IQ2 reference in {tag}")
        ids = list(map(int, r["output"].split()))
        require(0 < len(ids) <= LIMITS[case] and 2 not in ids[:-1] and
                (r["stop"] == "eos" if ids[-1] == 2 else
                 r["stop"] == "limit" and len(ids) == LIMITS[case]), "Bad stop")
        wall = positive(r["pp_s"])
        positive(r["tg_s"])
        active = rest = between = 0.0
        for pos in range(0, SIZES[case], 2048):
            row = next(pace)
            n = min(2048, SIZES[case]-pos)
            require(row["tag"] == tag and int(row["pos"]) == pos and int(row["n"]) == n,
                    "Unexpected chunk")
            delay, inner, span = (float(row[k]) for k in ("rest_s", "cooling_s", "forward_s"))
            require(1000 <= int(row["start_mc"]) <= 56000 and
                    (delay >= .6 if pos else 0 <= delay < .01) and 0 <= inner < span and
                    (inner >= 1.6 if n >= 512 else inner == 0), "Invalid pacing")
            active += span-inner
            rest += delay+inner
            if pos:
                gap = next(gaps)
                require(gap["tag"] == tag and int(gap["pos"]) == pos, "Unexpected transition")
                between += positive(gap["gap_ns"])*1e-9-delay
            if n >= 512:
                for layer in range(28):
                    schedule = next(counts)
                    require(schedule.pop("case") == tag and
                            schedule == observed[case, pos//2048, layer], f"Different routes {tag}")
        require(0 <= wall-active-rest < .05, "Time accounting")
        print(tag, f"between blocks excluding rest {between*1000:.3f} ms")
        elapsed[case, arm].append((active, wall))
    require(all(next(rows, None) is None for rows in (pace, counts, gaps)), "Trailing data")
    for case in ("code", "records", "long"):
        times = []
        for arm in "JB":
            active, wall = zip(*elapsed[case, arm])
            times.append(sum(active)/len(active))
            print(case, arm, f"forward w/o waits {times[-1]:.5f} s",
                  f"wall {sum(wall)/len(wall):.5f} s")
        pairs = list(zip(elapsed[case, "J"], elapsed[case, "B"], strict=True))
        print(case, f"active time saved {1-times[1]/times[0]:+.2%}",
              f"rate change {times[0]/times[1]-1:+.2%}",
              *(f"{j[0]/b[0]-1:+.2%}" for j,b in pairs))
    return runs


def dispatch(folder, runs, plan):
    # Compare IQ2, K16, aggregation and sparse kernels per block, even if
    # their times move with clocks or thermal pauses. Only IQ3 may change.
    def invariant(name):
        return family(name) in ("K16", "IQ_dot", "IQ_gather", "index", "quant") or name == "reuse::group_shared"

    previous = Counter()
    for r in table(OLD/"kernels.csv"):
        key, name = r["range"], r["kernel"]
        if key == "pp_long_1_B" and invariant(name) and name != BASE:
            previous[int(r["chunk"]), name, r["shape"]] += int(r["calls"])
    full = {tuple(r["range"].split("_")): int(r["kernel_ns"])*1e-9
            for r in table(folder/"ranges.csv")}
    chunks = defaultdict(Counter)
    iq3 = defaultdict(Counter)
    fixed = defaultdict(Counter)
    for r in table(folder/"kernels.csv"):
        phase, case, i, arm = tag = tuple(r["range"].split("_"))
        name = r["kernel"]
        if phase != "pp":
            require("reuse::" not in name, "Changed decode")
            continue
        chunk = int(r["chunk"])
        n = min(2048, SIZES[case]-chunk*2048)
        if name == BASE or name.startswith("reuse::shared_dot<18,"):
            v = plan[n] if arm == "B" else 0
            expected = BASE if not v else f"reuse::shared_dot<18,4096,{2 if v<=3 else 4},{1<<((v-1)%3)}>"
            require(name == expected and int(r["scratch"]) == 0, "Incorrect IQ3 launch")
            chunks[tag][chunk] += int(r["calls"])
            iq3[tag][chunk] += int(r["ns"])*1e-9
        elif invariant(name):
            fixed[tag][chunk, name, r["shape"]] += int(r["calls"])
    totals, all_kernels = defaultdict(list), defaultdict(list)
    for r in runs:
        case, i, arm = r["case"], r["pass"], r["arm"]
        tag = ("pp", case, i, arm)
        require(chunks[tag] == Counter({j:10 for j in range((SIZES[case]+1536)//2048)}),
                f"Missing IQ3 projections {case} {arm}")
        if case == "long":
            require(fixed[tag] == previous, "Changed non-IQ3 kernels vs previous build")
        else:
            require(fixed[tag] == fixed["pp",case,"0",ORDERS[case][0]], "Different non-IQ3 kernels")
        totals[case, arm].append(sum(iq3[tag].values()))
        all_kernels[case, arm].append(full[tag])
    for case in ("code", "records", "long"):
        j, b = totals[case, "J"], totals[case, "B"]
        before, after = (mean(all_kernels[case, arm]) for arm in "JB")
        print(case, f"IQ3 {mean(j):.6f} -> {mean(b):.6f} s",
              f"saved {1-mean(b)/mean(j):.2%}", *(f"{1-y/x:.2%}" for x,y in zip(j,b,strict=True)))
        print(case, f"all kernels {before:.6f} -> {after:.6f} s, saved {1-after/before:+.2%}",
              f"IQ3 share {mean(j)/before:.2%} -> {mean(b)/after:.2%}",
              f"other kernels saved {before-after-mean(j)+mean(b):+.6f} s")
    base, new = (iq3["pp","long",str(ORDERS["long"].index(a)),a] for a in "JB")
    gains = [1-new[i]/base[i] for i in range(32)]
    print("Long, full blocks", f"{sum(x>0 for x in gains[:-1])}/31 faster",
          f"median {median(gains[:-1]):.2%}, min {min(gains[:-1]):.2%}, max {max(gains[:-1]):.2%}",
          f"tail {gains[-1]:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"iq3")
    parser.add_argument("--host-only", action="store_true")
    args = parser.parse_args()
    verify_inputs(args.folder)
    observed = historical()
    if not args.host_only:
        plan = calibration(args.folder)
        trials = validate_trials(args.folder, observed)
        profile(args.folder, trials)
        dispatch(args.folder, trials, plan)
