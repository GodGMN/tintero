#!/usr/bin/env python3
"""Summarize SPEC_METRICS records from stderr logs of one run."""

import argparse
import json
import math
from itertools import chain, zip_longest


PREFIX = "SPEC_METRICS "
HISTOGRAMS = ("proposed", "accepted", "first_reject")
COUNTERS = ("rounds", "zero_proposal_rounds", "full_accept_rounds", "censored_rounds",
            "emitted_accepted", "emitted_target")
TIMES = ("draft_ms", "verify_ms")


def rate(numerator, denominator):
    return numerator / denominator if denominator else None


def is_count(value):
    return type(value) is int and value >= 0


def merge_mode(total, record):
    for key in COUNTERS:
        if not is_count(record[key]):
            raise ValueError("invalid round or emission count")
    for key in TIMES:
        if type(record[key]) not in (int, float) or not math.isfinite(record[key]) or record[key] < 0:
            raise ValueError("invalid timing sum")
    proposed, accepted, rejected = (record[key] for key in HISTOGRAMS)
    if any(not isinstance(bins, list) or not all(map(is_count, bins))
           for bins in (proposed, accepted, rejected)):
        raise ValueError("invalid histogram")
    if len(proposed) != len(accepted) or len(proposed) != len(rejected):
        raise ValueError("histogram widths differ")
    if (proposed[0] if proposed else 0) != record["rounds"] - record["zero_proposal_rounds"]:
        raise ValueError("first position does not match the nonempty round count")
    if any(a + r > p for p, a, r in zip(proposed, accepted, rejected)):
        raise ValueError("decisions exceed proposals")
    for i in range(1, len(proposed)):
        if proposed[i] > proposed[i - 1] or accepted[i] + rejected[i] > accepted[i - 1]:
            raise ValueError("positions do not form prefixes")
    if (record["zero_proposal_rounds"] + record["full_accept_rounds"]
            + record["censored_rounds"] + sum(rejected) != record["rounds"]):
        raise ValueError("rounds do not reconcile")
    if record["emitted_accepted"] > sum(accepted) or record["emitted_target"] > record["rounds"]:
        raise ValueError("emissions exceed selected tokens")
    for key in COUNTERS + TIMES:
        total[key] = total.get(key, 0) + record[key]
    for key in HISTOGRAMS:
        total[key] = [a + b for a, b in zip_longest(total.get(key, []), record[key], fillvalue=0)]


def summarize(lines):
    groups = {}
    for number, line in enumerate(lines, start=1):
        if not line.startswith(PREFIX):
            continue
        try:
            record = json.loads(line[len(PREFIX):])
            if record["version"] != 1:
                raise ValueError("unsupported schema version")
            engine, path = record["engine"], record["path"]
            if engine not in ("ik2", "qwen4", "nemochonk") or path not in ("batch", "serve", "cli"):
                raise ValueError("unknown engine or path")
            emitted = record["emitted"]
            if not is_count(emitted):
                raise ValueError("invalid request emission count")
            group = groups.setdefault(f"{engine}/{path}", {
                "requests": 0, "emitted": 0, "emitted_outside_windows": 0, "modes": {},
            })
            group["requests"] += 1
            group["emitted"] += emitted
            spec_emitted = 0
            for name, mode in record["modes"].items():
                merge_mode(group["modes"].setdefault(name, {}), mode)
                spec_emitted += mode["emitted_accepted"] + mode["emitted_target"]
            if spec_emitted > emitted:
                raise ValueError("window emissions exceed request emissions")
            group["emitted_outside_windows"] += emitted - spec_emitted
        except (ValueError, KeyError, TypeError, AttributeError, OverflowError) as exc:
            raise ValueError(f"invalid SPEC_METRICS record on line {number}") from exc

    for group in groups.values():
        modes = group["modes"]
        for mode in modes.values():
            proposed, accepted, rejected = (mode[key] for key in HISTOGRAMS)
            mode["emitted"] = mode["emitted_accepted"] + mode["emitted_target"]
            mode["acceptance_per_proposal"] = rate(sum(accepted), sum(proposed))
            mode["acceptance_per_decision"] = rate(sum(accepted), sum(accepted) + sum(rejected))
            mode["first_reject_per_decision_by_position"] = [
                rate(r, a + r) for a, r in zip(accepted, rejected)
            ]
            for key in TIMES:
                mode[f"{key}_per_window_token"] = rate(mode[key], mode["emitted"])
        for key in TIMES:
            group[f"{key}_per_request_token"] = rate(sum(mode[key] for mode in modes.values()), group["emitted"])
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=argparse.FileType("r", encoding="utf-8", errors="replace"),
                        help="stderr logs from a single configuration, or - for stdin")
    args = parser.parse_args()
    try:
        result = summarize(chain.from_iterable(args.logs))
        if not result:
            raise ValueError("no SPEC_METRICS records found")
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
