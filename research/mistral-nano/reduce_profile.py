"""Reduce rocprofv3 CSV within the PP/TG ranges of bench_profile."""
import argparse
import bisect
import csv
import re
from collections import Counter, defaultdict
from pathlib import Path

from analyze_gpu import require, table


def one(folder, pattern):
    path, = folder.rglob(pattern)
    return path


def timestamps(r):
    a, b = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
    require(a <= b, "Reversed interval")
    return a, b


def spans(trace, runs):
    expected = {f"{phase}_{r['case']}_{r['pass']}_{r['arm']}": r
                for r in runs for phase in ("pp", "tg")}
    found = {}
    for r in table(one(trace, "*marker*trace.csv")):
        for tag in r.values():
            if tag in expected:
                require(tag not in found, "Repeated marker")
                found[tag] = timestamps(r)
    require(expected.keys() == found.keys(), f"Missing ranges {expected.keys()-found.keys()}")
    items = sorted((a, b, tag) for tag, (a, b) in found.items())
    for i, (a, b, tag) in enumerate(items):
        require((not i or items[i-1][1] <= a) and a < b, "Overlapping ranges")
        host = float(expected[tag][tag[:2]+"_s"])
        require(abs((b-a)*1e-9-host) < .005, "Marker and host clock disagree")
    return items, expected


def split(path, intervals):
    starts = [a for a, b, tag in intervals]
    with path.open() as f:
        for r in csv.DictReader(f):
            a, b = timestamps(r)
            i = bisect.bisect_right(starts, a)-1
            if i < 0 or a >= intervals[i][1]:
                continue
            _, end, tag = intervals[i]
            require(b <= end, "Dispatch crosses synchronization boundary")
            yield tag, a, b, r


def union(events):
    busy = end = 0
    for a, b in sorted(events):
        busy += max(0, b-max(a, end))
        end = max(b, end)
    return busy


def kernel_name(raw):
    m = re.search(r"nemo::([^()]+)", raw)
    return m[1].replace(", ", ",") if m else raw


def grid(r, axis):
    return int(r["Grid_Size_"+axis]) // int(r["Workgroup_Size_"+axis])


def reduce_trace(trace, out):
    runs = table(out/"trace.csv")
    intervals, expected = spans(trace, runs)
    per_tag = defaultdict(list)
    for tag, a, b, r in split(one(trace, "*kernel_trace.csv"), intervals):
        per_tag[tag].append((a, b, kernel_name(r["Kernel_Name"]), grid(r, "X"), grid(r, "Y"),
                             int(r["VGPR_Count"]), int(r["Scratch_Size"])))
    totals, counts = Counter(), Counter()
    copies = defaultdict(list)
    for kind, field in [("memory_copy", "Direction"), ("hip_api", "Function")]:
        for tag, a, b, r in split(one(trace, f"*{kind}_trace.csv"), intervals):
            if kind == "memory_copy":
                copies[tag].append((a, b))
            key = tag, kind, r[field]
            totals[key] += b-a
            counts[key] += 1

    def write(name, columns, rows):
        with (out/name).open("w") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(columns.split())
            writer.writerows(rows)

    write("runtime.csv", "range domain api calls ns",
          ((*k, counts[k], totals[k]) for k in sorted(totals)))
    timings, chunks, summary = [], [], []
    for start, end, tag in intervals:
        run = expected[tag]
        pp = tag.startswith("pp_")
        tokens = int(run["tokens"]) if pp else len(run["output"].split())-1
        sizes = [min(2048, tokens-i) for i in range(0, tokens, 2048)] if pp else [1]*tokens
        events = sorted(per_tag[tag])
        windows = [(a, b) for a, b, *_ in events]
        busy = union(windows)
        summary.append((tag, end-start, len(events), sum(b-a for a, b in windows), busy,
                        union(copies[tag]), union(windows+copies[tag])-busy))
        # A forward call begins with embed. Ignore no dispatch in the marked
        # interval, including runtime copy kernels preceding the first embed.
        chunk = -1
        bucket = defaultdict(lambda: [0, 0])
        packed = ""
        for a, b, name, x, y, vgpr, scratch in events:
            if name == "embed":
                chunk += 1
                require(chunk < len(sizes) and sizes[chunk] == x, "Unexpected embed grid")
            if name == "pack_q6_weights":
                packed = f"{x*256}x{y*16}"
            shape = ""
            if name.startswith(("q6_k16", "q6_unroll", "tiles::k16_shape")):
                require(packed, "Missing Q6 pack")
                rows = int(packed.split("x")[1])
                extent, axis = 64, y
                if name.startswith("tiles::"):
                    args = name.split("<")[1].rstrip(">").split(",")
                    extent = 32*int(args[1])
                    if args[3] == "true":
                        axis = x
                require((rows+extent-1)//extent == axis, "Q6 projection shape")
                shape, packed = packed, ""
            key = (max(chunk, 0) if pp else 0, name, shape, vgpr, scratch)
            bucket[key][0] += 1
            bucket[key][1] += b-a
        require(chunk+1 == len(sizes), f"Missing forward calls in {tag}")
        for (i, name, shape, vgpr, scratch), (calls, ns) in sorted(bucket.items()):
            timings.append((tag, i, name, shape, vgpr, scratch, calls, ns))
        if pp:
            for i, n in enumerate(sizes):
                chunks.append((tag, i, sum(sizes[:i]), n))
    write("ranges.csv", "range elapsed_ns calls kernel_ns busy_ns copy_ns copy_only_ns", summary)
    write("kernels.csv", "range chunk kernel shape vgpr scratch calls ns", timings)
    write("chunks.csv", "range chunk position tokens", chunks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("output", type=Path, help="directory already containing trace.csv")
    a = p.parse_args()
    reduce_trace(a.trace, a.output)
