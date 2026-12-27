"""Check controls and archived aggregates without a GPU or a tokenizer."""
import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from analyze_gpu import positive, require, table

ROOT = Path(__file__).parent/"gpu"
SIZES = dict(warm=2049, code=8192, records=8192, long=64000)
LIMITS = dict(warm=8, code=256, records=48, long=48)


def read_runs(folder, follow=False):
    old = {name: next(r for r in table(ROOT/"iq/prefill.csv")
                      if int(r["case"]) == i and r["arm"] == "J")
           for i, name in enumerate(SIZES, 3)}
    controls, traces = table(folder/"control.csv"), table(folder/"trace.csv")
    orders = [("JCTRUW", "JCTRUWWURTCJ", "JWURTCCTRUWJ", "JBBJ"),
              ("J", "J", "JCTRUW", "JB")]
    masks = dict(J=0, C=1, T=2, R=4, U=8, W=16)
    if follow:
        orders = [("JCF", "JCFFCJ", "JFCCFJ", "JBBJ"), ("J", "J", "JCF", "JB")]
        masks = dict(J=20, C=21, F=52)
    refs, verified, costs, reject = {}, {}, Counter(), set()
    for run, plan in zip((controls, traces), orders):
        require(len(run) == sum(map(len, plan)), "Trial count")
        for task, order in zip(SIZES, plan):
            rows = [r for r in run if r["case"] == task]
            require("".join(r["arm"] for r in rows) == order, "Wrong order")
            if task == "long" and run is controls:
                chosen = masks["J"]
                for group in (("C", "F") if follow else ("C", "TR", "UW")):
                    best = min((a for a in "J"+group if a not in reject), key=costs.__getitem__)
                    if costs[best] < .995*costs["J"]:
                        chosen |= masks[best]
                masks["B"] = chosen
            for i, r in enumerate(rows):
                arm = r["arm"]
                require(int(r["pass"]) == i and int(r["tokens"]) == SIZES[task] and
                        int(r["mask"]) == masks[arm], "Wrong pass, size or selection")
                positive(r["tg_s"])
                t = positive(r["pp_s"])
                sig = tuple(r[k] for k in ("logits", "state", "kv"))
                require(all(len(s)==64 and int(s,16)>0 for s in sig), "Missing digest")
                ids = tuple(map(int, r["output"].split()))
                require(0 < len(ids) <= LIMITS[task] and 2 not in ids[:-1] and
                        all(0 <= j < 262144 for j in ids) and
                        (r["stop"] == "eos" if ids[-1]==2 else
                         r["stop"] == "limit" and len(ids)==LIMITS[task]), "Bad stop")
                value = sig, ids
                same = refs.setdefault(task, value) == value
                require(same == (int(r["match"]) == 1), "Incorrect match flag")
                require(verified.setdefault((task, arm), value) == value, "Unstable repeat or trace")
                if arm in "JB":
                    require(same and ids == tuple(map(int, old[task]["output"].split())) and
                            r["stop"] == old[task]["stop"], "Mismatch with archived J")
                if run is controls:
                    if not same:
                        reject.add(arm)
                    if task in ("code", "records"):
                        costs[arm] += t
    if follow:
        first = table(folder.parent/"control.csv")
        for task in SIZES:
            previous = next(r for r in first if r["case"]==task and int(r["mask"])==(20 if task=="long" else 0))
            require(refs[task][0] == tuple(previous[k] for k in ("logits", "state", "kv")),
                    "Follow-up reference changed across builds")
    print("Selected mask", masks["B"], "excluded", sorted(reject))
    print("8k pooled vs reference", *(f"{a} {costs['J']/t-1:+.2%}" for a, t in costs.items()))
    for task in list(SIZES)[1:]:
        for arm in masks:
            pair = [r for r in controls if r["case"]==task and r["arm"]==arm]
            if not pair:
                continue
            times = [float(r["pp_s"]) for r in pair]
            tt = mean(times)
            trace = [float(r["pp_s"]) for r in traces if r["case"]==task and r["arm"]==arm]
            if arm == "J":
                base = times
            gains = [a/b-1 for a, b in zip(base, times)]
            print(task, arm, f"{tt:.5f} s {SIZES[task]/tt:.2f} tok/s {mean(base)/tt-1:+.2%}",
                  *(f"{g:+.2%}" for g in gains), f"trace {trace[0]/tt-1:+.2%}" if trace else "")
    return traces


def family(k):
    if k.startswith(("q6_k16", "q6_unroll", "tiles::k16_shape")):
        return "K16"
    if k.startswith("pack_q6_"):
        return "pack_Q6"
    if "full_dot" in k or k.startswith("reuse::shared_dot"):
        return "IQ_dot"
    if "gather" in k:
        return "IQ_gather"
    if k.startswith(("recurrent", "gates_once")):
        return "GDP"
    if k.startswith(("convolution", "conv_parallel", "l2_queries_keys")):
        return "conv_L2"
    if k.startswith(("index_", "tiles::index_", "tiles::keys_view")):
        return "index"
    if k.startswith(("attention", "store_kv", "layer_norm")):
        return "attention"
    if k.startswith(("quantize", "relu_quantize", "relu_pack")):
        return "quant"
    return "other"


def profile(folder, runs):
    ranges = {r["range"]: r for r in table(folder/"ranges.csv")}
    kernels, chunks = defaultdict(list), defaultdict(list)
    for r in table(folder/"kernels.csv"):
        kernels[r["range"]].append(r)
    for r in table(folder/"chunks.csv"):
        chunks[r["range"]].append((int(r["position"]), int(r["tokens"])))
    require(set(kernels)==set(ranges) and len(ranges)==2*len(runs), "Missing measured phases")
    long = {}
    for run in runs:
        for phase in ["pp", "tg"]:
            key = f"{phase}_{run['case']}_{run['pass']}_{run['arm']}"
            span = ranges[key]
            rows = kernels[key]
            require(sum(int(r["calls"]) for r in rows)==int(span["calls"]) and
                    sum(int(r["ns"]) for r in rows)==int(span["kernel_ns"]), "Incomplete kernel totals")
            elapsed, busy, copy = (int(span[f+"_ns"])*1e-9 for f in ["elapsed","busy","copy_only"])
            require(abs(elapsed-float(run[phase+"_s"])) < .005 and 0 < busy <= elapsed-copy, "Invalid range")
            if phase == "tg" or run["case"] == "warm":
                continue
            n = int(run["tokens"])
            require(chunks[key]==[(i, min(2048,n-i)) for i in range(0,n,2048)], "Missing chunks")
            by_group, by_name, shape, by_chunk, calls = Counter(), Counter(), Counter(), defaultdict(Counter), Counter()
            for r in rows:
                t = int(r["ns"])*1e-9
                k = r["kernel"]
                g = family(k)
                calls[g] += int(r["calls"])
                by_group[g] += t
                by_name[k] += t
                by_chunk[int(r["chunk"])][g] += t
                if g=="K16":
                    require(r["shape"], "Unclassified K16")
                    shape[r["shape"]] += t
            require(calls["IQ_dot"] == len(chunks[key])*56 and calls["K16"]>0, "Missing J paths")
            print(key, f"wall {elapsed:.4f} s kernels {sum(by_group.values()):.4f} "
                       f"busy {busy:.4f} copies only {copy:.4f} gaps {elapsed-busy-copy:.4f}")
            if run["case"] != "long":
                continue
            long[run["arm"]] = by_group
            print("  top", *(f"{k} {t:.4f}" for k,t in by_name.most_common(16)))
            print("  K16", *(f"{k} {t:.4f}" for k,t in shape.most_common()))
            for i in (0, 7, 15, 23, 30, 31):
                part = by_chunk[i]
                print("  chunk", i, f"{sum(part.values())*1e3:.2f} ms",
                      *(f"{k} {part[k]*1e3:.2f}" for k in ["index","attention","K16","IQ_dot","GDP"]))
    base, new = long["J"], long["B"]
    for k,t in base.most_common():
        print(f"{k:12} {t:.5f} {t/sum(base.values()):.2%} {new[k]:.5f} saved {t-new[k]:+.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?", default=ROOT/"profile")
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    profile(args.folder, read_runs(args.folder, args.follow))
