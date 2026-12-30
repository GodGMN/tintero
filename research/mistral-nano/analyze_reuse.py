"""Audit live IQ2 calibration, plan, route coverage and paired engine runs."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from analyze_gpu import positive, require, table
from analyze_profile import ROOT, SIZES, LIMITS, profile, family
from reuse_inputs import TILES, ORDERS

MASKS = dict(C=1141, J=501, P=2549, Q=4597, B=8693)
TIMED = ("warm", "code", "records")
PROFILED = ("warm", "long")
TYPES = {(int(r["layer"]), r["dir"]): int(r["type"])
         for r in table(ROOT/"iq/projections.csv")}


def calibration(folder):
    expected = {(n, i, 768 if d == "up" else 4096, t, j)
                for n in (512, 2048) for (i, d), t in TYPES.items() if t != 18 for j in range(7)}
    require(len(expected) == 644, "Wrong archived model layout")
    costs = defaultdict(Counter)
    shapes = {}
    tested = 0
    for r in table(folder/"reuse.csv"):
        key = tuple(int(r[k]) for k in ("batch", "layer", "cols", "type", "id"))
        require(key in expected, f"Unexpected or repeated projection {key}")
        expected.remove(key)
        n, layer, cols, t, j = key
        items = int(r["items"])
        require(items == n*10*(4096 if cols == 768 else 768) and int(r["mismatch"]) == 0,
                "Invalid IQ2 output")
        if j:
            tested += items
        tiles, pairs, quads = layout = tuple(int(r[k]) for k in ("tiles", "pairs", "quads"))
        require(shapes.setdefault((n, layer), layout) == layout and
                n*10 <= tiles*16 <= n*10+512*15 and 0 <= 4*quads <= 2*pairs <= tiles,
                "Invalid calibration schedule")
        costs[n, cols, t][j] += median(positive(r[f"t{i}"]) for i in range(6))
    require(not expected, "Missing projection")
    print("Non-control FP32 comparisons", tested)
    plan = {}
    for line in (folder/"reuse.txt").read_text().splitlines():
        n, cols, t, p, q, b = map(int, line.split())
        key = n, cols, t
        require(key in costs and key not in plan, "Plan coverage")
        ms = costs[key]
        winner = min(range(7), key=ms.get)
        if ms[winner] >= .98*ms[0]:
            winner = 0
        require((p, q, b) == (min(range(1, 4), key=ms.get), min(range(4, 7), key=ms.get), winner),
                "Incorrect variant selection")
        plan[key] = (p, q, b)
        print(key, "P Q B", p, q, b, "ms", *(f"{ms[i]:.4f}" for i in range(7)),
              "saved", *(f"{1-ms[i]/ms[0]:+.2%}" for i in (p, q, b)))
    require(costs.keys() == plan.keys(), "Incomplete plan")
    return plan


def intervals(rows, folder, replay):
    """Keep the gaps in wall time. Compare only complete, synchronized chunks."""
    data = table(folder/("pace.csv" if replay else "pace_control.csv"))
    pending = iter(data)
    elapsed = {}
    for r in rows:
        tag = f"{r['case']}_{r['pass']}_{r['arm']}"
        tokens = int(r["tokens"])
        active = rest = 0.0
        for pos in range(0, tokens, 2048):
            part = next(pending)
            require(part["tag"] == tag and int(part["pos"]) == pos and
                    int(part["n"]) == min(2048, tokens-pos), "Incomplete chunk")
            delay = float(part["rest_s"])
            require(1000 <= int(part["start_mc"]) <= 56000 and
                    (delay >= .6 if pos else 0 <= delay < .01), "Wrong pacing")
            # In trace64 the interior of forward also includes cooling
            # barriers. Only rocprofv3 kernel times are reported there.
            span = positive(part["active_s"])
            if replay and int(part["n"]) >= 512:
                require(span >= 1.6, "Missing layer pauses")
            active += span
            rest += delay
        wall = positive(r["pp_s"])
        require(0 <= wall-active-rest < .05, "Timing mismatch")
        elapsed[tag] = active
    require(next(pending, None) is None, "Trailing chunk")
    return elapsed


def runs(folder):
    expected = (TILES/"prompts.txt").read_text().splitlines()
    current = (folder/"prompts.txt").read_text().splitlines()
    for case, before, now in zip(ORDERS, expected, current, strict=True):
        if case == "cal":
            require(now.split() == ["cal", "2560", "C",
                    "629259f2bcd0a981a9bf4872ba305f622050e0c7d69df3e1704d34a60ce54eef"], "Calibration")
        else:
            require(now.split() == [case, str(SIZES[case]), ORDERS[case], before.split()[-1]], "Input")
    require((folder/"plan.txt").read_bytes() == (TILES/"plan.txt").read_bytes(), "K16 plan differs")
    controls = {r["case"]: r for r in table(TILES/"control.csv") if r["arm"] == "B"}
    trial, trace = table(folder/"control.csv"), table(folder/"trace.csv")
    times, wall = (defaultdict(lambda: defaultdict(list)) for _ in range(2))
    for rows, replay in [(trial, False), (trace, True)]:
        active = intervals(rows, folder, replay)
        order = [(case, i, arm) for case in (PROFILED if replay else TIMED)
                 for i, arm in enumerate("JB" if replay else ORDERS[case])]
        for (case, i, arm), r in zip(order, rows, strict=True):
            require((case, i, arm) == (r["case"], int(r["pass"]), r["arm"]) and
                    int(r["mask"]) == MASKS[arm] and int(r["tokens"]) == SIZES.get(case, 2560) and
                    r["match"] == "1", "Unexpected pass or inputs")
            positive(r["tg_s"])
            elapsed = positive(r["pp_s"])
            require(all(r[k] == controls[case][k] for k in ("logits", "state", "kv", "output", "stop")),
                    f"Mismatch with archived mask 501 for {case} {arm}")
            ids = list(map(int, r["output"].split()))
            require(0 < len(ids) <= LIMITS[case] and 2 not in ids[:-1] and
                    (r["stop"] == "eos" if ids[-1] == 2 else
                     r["stop"] == "limit" and len(ids) == LIMITS[case]), "Bad stop")
            if not replay:
                times[case][arm].append(active[f"{case}_{i}_{arm}"])
                wall[case][arm].append(elapsed)
    for case in ("code", "records"):
        for arm in "JPB":
            values = times[case][arm]
            ref = times[case]["J"]
            tt = mean(values)
            tw = mean(wall[case][arm])
            print(case, arm, f"wall {tw:.5f} s {SIZES[case]/tw:.2f} tok/s",
                  f"active {tt:.6f} s {SIZES[case]/tt:.2f} tok/s {mean(ref)/tt-1:+.2%}",
                  *(f"{a/b-1:+.2%}" for a, b in zip(ref, values)))
    return trace


def coverage(folder, plan):
    observed = {}
    for trace, cases, name in [(True, PROFILED, "coverage.csv"), (False, TIMED, "coverage_control.csv")]:
        expected = [(case, idx, pos//2048, layer) for case in cases
                    for idx, arm in enumerate("JB" if trace else ORDERS[case]) if arm == "B"
                    for pos in range(0, SIZES[case], 2048) if SIZES[case]-pos >= 512 for layer in range(28)]
        for r, (case, idx, chunk, layer) in zip(table(folder/name), expected, strict=True):
            require(r.pop("case") == f"{case}_{idx}_B", "Coverage order changed")
            require(observed.setdefault((case, chunk, layer), r) == r, "Coverage differs across runs")
    work = defaultdict(Counter)
    for (case, chunk, layer), r in observed.items():
        n = min(2048, SIZES[case]-chunk*2048)
        require((int(r["chunk"]), int(r["layer"]), int(r["batch"])) == (chunk, layer, n) and
                int(r["up"]) == TYPES[layer, "up"] and int(r["down"]) == TYPES[layer, "down"],
                "Unexpected coverage row")
        a, t, p, q, d, s, pr, qr = (int(r[k]) for k in
            "active tiles pairs quads left2 left1 paired_routes quad_routes".split())
        require(0 < a <= 512 and n*10 <= 16*t <= n*10+15*a and
                0 <= s <= a and 0 <= d <= a and p == 2*q+d and t == 2*p+s and
                0 <= qr <= pr <= n*10 and pr <= 32*p and qr <= 64*q and
                s <= n*10-pr <= 16*s and 0 <= pr-qr <= 32*d, "Inconsistent coverage")
        v = work[case, n]
        v.update(tiles=t, pairs=p, quads=q, left2=d, left1=s, routes=10*n, paired=pr, quad=qr)
        for cols, kind in [(768, int(r["up"])), (4096, int(r["down"]))]:
            if kind == 18:
                continue
            j = plan[n, cols, kind][2]
            # One equal-size 768x4096 matrix per IQ2 tile before reuse.
            v["before"] += t
            v["after"] += t if j == 0 else p+s if j <= 3 else q+d+s
    for (case, n), v in work.items():
        print(case, n, dict(v), f"paired blocks {2*v['pairs']/v['tiles']:.2%}",
              f"paired routes {v['paired']/v['routes']:.2%} quad routes {v['quad']/v['routes']:.2%}",
              f"IQ2 weight decodes saved {1-v['after']/v['before']:.2%}")
    full = work["long", 2048] + work["long", 512]
    print("Combined long", dict(full), f"blocks in pairs {2*full['pairs']/full['tiles']:.2%}",
          f"blocks in fours {4*full['quads']/full['tiles']:.2%}",
          f"paired routes {full['paired']/full['routes']:.2%}",
          f"quad routes {full['quad']/full['routes']:.2%}",
          f"IQ2 weight decodes saved {1-full['after']/full['before']:.2%}")


def dispatch(folder, plan):
    layouts = Counter((t, 768 if d == "up" else 4096) for (i, d), t in TYPES.items())
    old = Counter()
    for r in table(TILES/"kernels.csv"):
        key, name = r["range"], r["kernel"]
        if (key.startswith("pp_") and key.endswith("_B") and key.split("_")[1] in PROFILED
                and family(name) in ("K16", "index")):
            old[key.split("_")[1], r["chunk"], name, r["shape"]] += int(r["calls"])
    calls = defaultdict(Counter)
    fixed, times = defaultdict(Counter), defaultdict(Counter)
    per_chunk = defaultdict(Counter)
    for r in table(folder/"kernels.csv"):
        name = r["kernel"]
        phase, case, i, arm = r["range"].split("_")
        if phase != "pp":
            require("reuse::" not in name, "Changed decode")
            continue
        chunk, count = int(r["chunk"]), int(r["calls"])
        if family(name) in ("K16", "index"):
            fixed[arm][case, r["chunk"], name, r["shape"]] += count
        if family(name) == "IQ_dot":
            params = name.split("<")[1].rstrip(">").split(",")
            label = (int(params[0]), int(params[1]))
            if label[0] != 18 and case == "long":
                per_chunk[arm][chunk] += int(r["ns"])
        elif name in ("group_routes<16>", "reuse::group_shared"):
            label = "schedule"
        else:
            continue
        calls[case, arm, chunk][name] += count
        times[case, arm][label] += int(r["ns"])*1e-9
    require(fixed["J"] == fixed["B"] == old, "Different K16 or index launches")
    for case in PROFILED:
        n = SIZES[case]
        for chunk, pos in enumerate(range(0, n, 2048)):
            batch = min(n-pos, 2048)
            if batch < 512:
                continue
            for arm in "JB":
                expected = Counter({"group_routes<16>" if arm == "J" else "reuse::group_shared": 28})
                for (t, cols), count in layouts.items():
                    variant = 0 if arm == "J" or t == 18 else plan[batch, cols, t][2]
                    name = f"iq_trial::full_dot<{t},{cols},true>"
                    if variant:
                        width, u = (2 if variant <= 3 else 4), 1 << ((variant-1)%3)
                        name = f"reuse::shared_dot<{t},{cols},{width},{u}>"
                    expected[name] = count
                require(calls[case, arm, chunk] == expected, f"Dispatch mismatch {case} {arm} {chunk}")
        base, new = times[case, "J"], times[case, "B"]
        for label in ["schedule", *layouts]:
            print(case, label, f"{base[label]:.5f} -> {new[label]:.5f} s",
                  f"{1-new[label]/base[label]:+.2%} saved")
        iq2 = [label for label in layouts if label[0] != 18]
        a, b = [sum(t[k] for k in iq2) for t in (base, new)]
        print(case, "IQ2", f"{a:.5f} -> {b:.5f} s {1-b/a:+.2%} saved")
    gains = [1-per_chunk["B"][i]/per_chunk["J"][i] for i in range(32)]
    print("Paired IQ2 kernel time saved in long, full chunks",
          f"{sum(g>0 for g in gains[:-1])}/31 median {median(gains[:-1]):.2%}",
          f"range {min(gains[:-1]):.2%} to {max(gains[:-1]):.2%}, tail {gains[-1]:.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"reuse")
    folder = parser.parse_args().folder
    plan = calibration(folder)
    coverage(folder, plan)
    profile(folder, runs(folder))
    dispatch(folder, plan)
