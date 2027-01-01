"""Estimate sequential MTP policies from an ungated, multi-depth --trace log."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median


def load_trace(lines):
    buckets = defaultdict(lambda: defaultdict(list))
    for line in lines:
        if not line.startswith("MTP_TRACE "):
            continue
        _, pos, acc, draft, verify, keep, *confidence = line.split()
        pos, acc = int(pos), int(acc)
        probs = list(map(float, confidence))
        times = tuple(map(float, (draft, verify, keep)))
        if (pos < 0 or not 0 <= acc <= len(probs) or not 1 <= len(probs) <= 7
                or not all(0 <= p <= 1 for p in probs)
                or not all(math.isfinite(x) and x >= 0 for x in times) or sum(times) <= 0):
            raise ValueError("invalid MTP_TRACE row")
        buckets[pos // 4096][len(probs)].append((acc, probs, times))
    if not buckets:
        raise ValueError("no MTP_TRACE rows")
    return buckets


def truncate(probs, depth, threshold):
    # The first pick always stands. A low-confidence later pick still costs one step.
    if probs[0] < threshold:
        return 1, 1
    for i in range(1, depth):
        if probs[i] < threshold:
            return i, i + 1
    return depth, depth


def simulate(buckets):
    maximum = max(max(group) for group in buckets.values())
    for bucket, group in sorted(buckets.items()):
        if not all(group[d] for d in range(1, maximum + 1)):
            continue
        costs = {d: (median(t[0] for _, _, t in rows), median(t[1] + t[2] for _, _, t in rows))
                 for d, rows in group.items()}
        for depth in range(1, maximum + 1):
            for pct in range(101):
                elapsed = tokens = 0
                for accepted, probs, _ in group[maximum]:
                    offered, paid = truncate(probs, depth, pct / 100)
                    elapsed += costs[paid][0] + costs[offered][1]
                    tokens += 1 + min(accepted, offered)
                if elapsed > 0:
                    yield dict(context_start=bucket * 4096, depth=depth, min_p=pct / 100,
                               rounds=len(group[maximum]), estimated_tok_s=1000 * tokens / elapsed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    args = parser.parse_args()
    with args.log.open() as stream:
        results = list(simulate(load_trace(stream)))
    if not results:
        parser.error("no context bucket with all depths measured")
    for row in sorted(results, key=lambda x: (x["context_start"], -x["estimated_tok_s"])):
        print(json.dumps(row))
