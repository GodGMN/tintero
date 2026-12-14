"""Compare greedy ik2_spec_sweep JSONL runs and optional Inkling-2-Mini prefill captures."""
import argparse
from collections import Counter
import json
from pathlib import Path
import struct


def load(path):
    runs = {}
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            key = row["concurrency"], row["pass_number"]
            ids = row["ids"]
            if key in runs or not ids or len(ids) != row["requests"] or any(len(x) != row["tokens"] for x in ids):
                raise ValueError(f"incomplete or duplicate sweep row {key}")
            runs[key] = row
    if not runs:
        raise ValueError("empty sweep")
    return runs


def compare(left, right, reference_load=None, *, compare_slots=False):
    if left.keys() != right.keys():
        raise ValueError("different concurrency or pass numbers")
    if compare_slots:
        if reference_load is not None or any(n != 1 for n, _ in left):
            raise ValueError("slot comparisons require one active request throughout both runs")
        for runs in (left, right):
            widths = {r["width"] for r in runs.values()}
            if len(widths) != 1 or not widths <= {1, 2, 4, 8}:
                raise ValueError("expected one valid server width per run")
    result = {}
    for key in sorted(left):
        reference = key if reference_load is None else (reference_load, key[1])
        if reference not in left:
            raise ValueError(f"missing reference load for pass {key[1]}")
        a, b = left[reference], right[key]
        if not compare_slots and a["width"] != b["width"]:
            raise ValueError(f"different width at {key}")
        for field in ("requests", "tokens", "prompt_offset"):
            if a[field] != b[field]:
                raise ValueError(f"different {field} at {key}")
        group = result.setdefault(key[0], dict(exact=0, total=0, differences=[]))
        for i, (x, y) in enumerate(zip(a["ids"], b["ids"], strict=True)):
            group["total"] += 1
            if x == y:
                group["exact"] += 1
                continue
            j = next(j for j in range(len(x)) if x[j] != y[j])
            group["differences"].append(dict(pass_number=key[1], prompt=a["prompt_offset"] + i,
                                             token=j + 1, left=x[j], right=y[j]))
    return result


def compare_capture(left, right, requests, visits=48, width=2304):
    """Match the native int32 headers and FP32 last-token vectors in execution order."""
    header = struct.Struct("=iii")
    first = Counter()
    earliest = None
    with left.open("rb") as a, right.open("rb") as b:
        for request in range(requests):
            changed = False
            for visit in range(visits):
                h = a.read(header.size)
                if len(h) != header.size or h != b.read(header.size):
                    raise ValueError(f"missing or incompatible capture header at request {request}, visit {visit}")
                v, pos, size = header.unpack(h)
                if v != visit or size != width:
                    raise ValueError("unexpected visit or hidden width")
                x, y = a.read(width * 4), b.read(width * 4)
                if len(x) != width * 4 or len(y) != width * 4:
                    raise ValueError("truncated capture")
                if not changed and x != y:
                    changed = True
                    first[visit] += 1
                    if earliest is None or visit < earliest["visit"]:
                        delta = max(abs(u - w) for u, w in zip(memoryview(x).cast("f"), memoryview(y).cast("f")))
                        earliest = dict(request=request, visit=visit, position=pos, max_abs=delta)
        if a.read(1) or b.read(1):
            raise ValueError("extra capture records, use fresh files for each run")
    return dict(total=requests, exact=requests - sum(first.values()), first_changed_visits=first, earliest=earliest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-slots", action="store_true",
                      help="allow different server widths for two single-active sweeps")
    mode.add_argument("--reference-load", type=int, choices=(1, 2, 4, 8),
                      help="compare every right-hand load against this left-hand load at the same pass")
    parser.add_argument("--captures", action="store_true", help="compare sibling .attn and .layer files")
    args = parser.parse_args()
    left, right = load(args.left), load(args.right)
    if args.captures and args.reference_load is not None:
        parser.error("capture order includes load-specific warmups, compare those at matched loads")
    report = dict(decode=compare(left, right, args.reference_load, compare_slots=args.compare_slots))
    if args.compare_slots:
        report["server_widths"] = [next(iter(runs.values()))["width"] for runs in (left, right)]
    if args.captures:
        if list(left) != list(right):
            parser.error("capture order differs")
        # Each timed pass starts with one warmup wave and an uncached prefill per prompt.
        count = sum(row["requests"] + row["concurrency"] for row in left.values())
        for stage in ("attn", "layer"):
            report[stage] = compare_capture(args.left.with_suffix("." + stage), args.right.with_suffix("." + stage), count)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
