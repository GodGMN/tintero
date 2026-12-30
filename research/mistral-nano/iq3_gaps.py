"""Identify time between one chunk's host sync and the next input upload."""
from collections import defaultdict
from pathlib import Path
import sys

from reduce_profile import one, spans, split, table, require


def transitions(folder):
    trace = folder/"trace"
    ranges, _ = spans(trace, table(folder/"trace.csv"))
    events = defaultdict(list)
    for tag, a, b, row in split(one(trace, "*hip_api_trace.csv"), ranges):
        if tag.startswith("pp_"):
            events[tag].append((a, b, row["Function"]))
    print("tag,pos,gap_ns")
    pace = table(folder/"pace.csv")
    for _, _, tag in ranges:
        if not tag.startswith("pp_"):
            continue
        api = sorted(events[tag])
        gaps = [y[0]-x[1] for x, y in zip(api, api[1:])
                if x[2] == "hipDeviceSynchronize" and y[2] == "hipMemcpyAsync"]
        blocks = [r for r in pace if "pp_"+r["tag"] == tag]
        require(len(blocks) == len(gaps)+1, "Missing HIP transitions")
        for r, gap in zip(blocks[1:], gaps, strict=True):
            print(r["tag"], r["pos"], gap, sep=",")


if __name__ == "__main__":
    transitions(Path(sys.argv[1]))
