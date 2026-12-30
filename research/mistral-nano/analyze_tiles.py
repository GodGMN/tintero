"""Audit calibration, blind trials and replay of K16 and sparse indexing."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from analyze_gpu import positive, require, table
from analyze_profile import ROOT, SIZES, LIMITS, profile

ORDERS = dict(warm="JKIB", code="JKIBBIKJ", records="JBIKKIBJ", long="JKIBBIKJ")
MASKS = dict(P=565, J=53, K=117, I=437, B=501)
OLD = ROOT/"profile/follow"


def samples():
    shapes = {tuple(map(int, r["shape"].split("x"))) for r in table(OLD/"kernels.csv")
              if r["range"] == "pp_long_1_B" and r["shape"]}
    require(len(shapes) == 12, "Missing archived shapes")
    for n in (512, 2048):
        for k, rows in shapes:
            yield (0, n, k, rows, 0, 0, n, n*rows), 16 if k == 3072 else 14
    for visible in (8192, 16384, 24576, 38912, 49152, 61440, 61952):
        batch = 512 if visible == 61952 else 2048
        bucket = 1 if visible <= 16384 else 2 if visible <= 40960 else 3
        queries = (2048*4096*10)//visible
        for offset in range(0, batch, queries):
            pos, n = visible-batch+offset, min(batch-offset, queries)
            yield (1, batch, bucket, 0, pos, visible, n, n*visible), 12
            yield (2, batch, bucket, 0, pos, visible, n, n*2048), 4


def calibration(folder):
    columns = "kind batch k rows pos stride n items".split()
    expected = {(*spec, i) for spec, count in samples() for i in range(count)}
    costs, mismatch, tested = defaultdict(Counter), Counter(), Counter()
    for r in table(folder/"probe.csv"):
        key = tuple(int(r[c]) for c in columns)
        kind, i = key[0], int(r["id"])
        require((*key, i) in expected, f"Unexpected or duplicate probe {key} {i}")
        expected.remove((*key, i))
        elapsed = median(positive(r[f"t{j}"]) for j in range(6))
        diff = int(r["mismatch"])
        require(0 <= diff <= key[-1] and (i != 0 or diff == 0), "Invalid mismatch")
        if i:
            tested[kind] += key[-1]
            mismatch[kind] += diff
        costs[key[:4]][i] += float("inf") if diff else elapsed
    require(not expected, "Missing probes")
    print("Non-control items (includes padding)", dict(tested), "mismatches", dict(mismatch))
    plan = {}
    for line in (folder/"plan.txt").read_text().splitlines():
        *key, choice = map(int, line.split())
        require(tuple(key) not in plan, "Duplicate entry")
        plan[tuple(key)] = choice
    require(plan.keys() == costs.keys(), "Plan coverage")
    for key, times in sorted(costs.items()):
        best = min(times, key=times.get)
        if times[best] >= .98*times[0]:
            best = 0
        require(plan[key] == best, f"Unexpected choice {key}")
        print(key, f"id {best:2}  {times[0]:.4f} -> {times[best]:.4f} ms  "
                   f"{1-times[best]/times[0]:+.2%} saved")
    return plan


def read_runs(folder):
    inputs = (folder/"prompts.txt").read_text().splitlines()
    historical = (ROOT/"iq/prompts.txt").read_text().splitlines()[2:]
    require(len(inputs) == 5 and inputs[0].split()[:3] == ["cal", "61952", "P"], "Calibration")
    for case, new, old in zip(ORDERS, inputs[1:], historical, strict=True):
        require(new.split() == [case, str(SIZES[case]), ORDERS[case], old.split()[-1]], "Input changed")
    old = table(OLD/"control.csv")
    control, trace = table(folder/"control.csv"), table(folder/"trace.csv")
    require(control[0]["case"] == "cal" and control[0]["arm"] == "P" and
            int(control[0]["tokens"]) == 61952 and int(control[0]["mask"]) == MASKS["P"], "Warmup")
    for rows, replay in [(control[1:], False), (trace, True)]:
        expected = [(case, i, arm) for case, order in ORDERS.items()
                    for i, arm in enumerate("JB" if replay else order)]
        for r, (case, i, arm) in zip(rows, expected, strict=True):
            require((r["case"], int(r["pass"]), r["arm"]) == (case, i, arm) and
                    int(r["mask"]) == MASKS[arm] and int(r["tokens"]) == SIZES[case], "Wrong run")
            positive(r["pp_s"])
            positive(r["tg_s"])
            ref = next(x for x in old if x["case"] == case and
                       int(x["mask"]) == (53 if case == "long" else 20))
            require(r["match"] == "1" and all(r[k] == ref[k] for k in
                    ("logits", "state", "kv", "output", "stop")), f"Reference changed {case} {arm}")
            ids = list(map(int, r["output"].split()))
            require(0 < len(ids) <= LIMITS[case] and 2 not in ids[:-1] and
                    all(0 <= x < 262144 for x in ids) and
                    (r["stop"] == "eos" if ids[-1] == 2 else
                     r["stop"] == "limit" and len(ids) == LIMITS[case]), "Bad stop")
    for case in ("code", "records", "long"):
        times = defaultdict(list)
        for r in control:
            if r["case"] == case:
                times[r["arm"]].append(float(r["pp_s"]))
        for arm in "JKIB":
            t = mean(times[arm])
            gains = [a/b-1 for a, b in zip(times["J"], times[arm])]
            print(case, arm, f"{t:.5f} s {SIZES[case]/t:.2f} tok/s {mean(times['J'])/t-1:+.2%}",
                  *(f"{g:+.2%}" for g in gains))
    return trace


def dispatch(folder, plan):
    # Check the locked plan was actually executed in both reported stages.
    shapes = [(2, 2, 4), (2, 2, 4), (2, 2, 8), (1, 2, 4), (2, 1, 4), (1, 4, 4),
              (4, 1, 4), (2, 4, 2), (4, 2, 2), (2, 4, 4), (4, 2, 4), (2, 2, 4),
              (2, 4, 4), (2, 2, 4), (2, 2, 4)]
    names = ["q6_unroll<4>"]
    for i, (x, y, u) in enumerate(shapes, 1):
        fixed, step = 3072 if i >= 14 else 0, 128 if i in (12, 13, 15) else 256
        names.append(f"tiles::k16_shape<{x},{y},{u},{str(i == 2).lower()},{fixed},{step}>")
    scores = ["index_scores_tile<6>"] + [f"tiles::index_tile<{tile},{layout}>"
              for tile, layout in [(4, 0), (6, 0), (8, 0), (12, 0), (6, 1), (4, 2),
                                   (6, 2), (8, 2), (12, 2), (8, 2), (8, 0)]]
    totals, counts = defaultdict(Counter), defaultdict(Counter)
    old = Counter()
    for r in table(OLD/"kernels.csv"):
        if r["range"] == "pp_long_1_B" and r["shape"]:
            old[int(r["chunk"]), r["shape"]] += int(r["calls"])
    for r in table(folder/"kernels.csv"):
        tag = r["range"]
        name = r["kernel"]
        if not tag.startswith("pp_long_"):
            if tag.startswith("tg_"):
                require(not name.startswith("tiles::"), "Decode dispatch changed")
            continue
        arm, chunk = tag[-1], int(r["chunk"])
        batch = 2048 if chunk < 31 else 512
        visible = 2048*chunk+batch
        bucket = 1 if visible <= 16384 else 2 if visible <= 40960 else 3
        scoring = plan[1, batch, bucket, 0] if arm == "B" and chunk else 0
        picking = plan[2, batch, bucket, 0] if arm == "B" and chunk else 0
        if r["shape"]:
            group = r["shape"]
            k, rows = map(int, group.split("x"))
            variant = plan[0, batch, k, rows] if arm == "B" else 0
            require(name == names[variant], f"Wrong K16 dispatch {name}")
        elif name.startswith("tiles::keys_view"):
            group = "view"
            require(name == f"tiles::keys_view<{str(scoring != 5).lower()}>", "Wrong keys view")
        elif name.startswith(("index_scores", "tiles::index_tile")):
            group = "score"
            require(name == scores[scoring], "Wrong scorer")
        elif name.startswith(("index_keys", "tiles::index_radix")):
            group = "pick"
            if picking:
                copies = 1 << (picking-1)
                require(name == f"tiles::index_radix<{copies}>", "Radix replication")
            else:
                require(name == ("index_keys_cached<16>" if bucket == 1 else "index_keys_long"),
                        "Baseline selector")
        else:
            continue
        counts[arm][chunk, group] += int(r["calls"])
        totals[arm][group] += int(r["ns"])*1e-9
        if group == "pick":
            totals[arm][f"pick/bucket{bucket}"] += int(r["ns"])*1e-9
    for i in range(1, 32):
        batch = 2048 if i < 31 else 512
        queries = (2048*4096*10)//(2048*i+batch)
        for group in ("pick", "score"):
            old[i, group] = 8*((batch+queries-1)//queries)
    require(counts["J"] == old, "Missing calls vs previous profile")
    for i in range(1, 32):
        batch = 2048 if i < 31 else 512
        bucket = 1 if i < 8 else 2 if i < 20 else 3
        if 5 <= plan[1, batch, bucket, 0] <= 10:
            old[i, "view"] = old[i, "score"]
    require(counts["B"] == old, "Missing calls in optimized arm")
    totals["B"]["score"] += totals["B"]["view"]
    for group, base in totals["J"].most_common():
        new = totals["B"][group]
        print(group, f"{base:.5f} -> {new:.5f} s  {1-new/base:+.2%} saved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"tiles")
    path = parser.parse_args().folder
    plan = calibration(path)
    profile(path, read_runs(path))
    dispatch(path, plan)
