"""Compare paired short-format draws from two ik2_adaptive_validation.py runs."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, stdev


def draws(path):
    rows = {}
    with (path / "results.jsonl").open() as source:
        for line in source:
            row = json.loads(line)
            if row["kind"] != "draw":
                continue
            if row["seed"] in rows:
                raise ValueError(f"duplicate seed in {path}")
            rows[row["seed"]] = row
    return rows


def compare(adaptive, plain):
    if len(adaptive) < 2 or adaptive.keys() != plain.keys():
        raise ValueError("need matching sets of at least two seeds")
    if any(not row["rounds"] for row in adaptive.values()) or any(row["rounds"] for row in plain.values()):
        raise ValueError("expected draft rounds only in the first run")

    def hit(row):
        return row["finish"] == "stop" and row["answer"] in ("Pick red", "Pick blue")

    def summarize(rows):
        result = {"exact": sum(map(hit, rows.values()))}
        for color in ("red", "blue"):
            # Token IDs refer to the Inkling-2-Mini tokenizer used by this fixture.
            prefix = [33836, 150682 if color == "red" else 152778]
            next_ids = Counter(row["ids"][2] if len(row["ids"]) > 2 else None
                               for row in rows.values() if row["ids"][:2] == prefix)
            result[color] = dict(count=sum(next_ids.values()), end_message=next_ids[200010],
                                 newline=next_ids[198])
        return result

    delta = [hit(adaptive[k]) - hit(plain[k]) for k in adaptive]
    radius = 1.96 * stdev(delta) / len(delta)**0.5
    return dict(pairs=len(delta), adaptive=summarize(adaptive), plain=summarize(plain),
                adaptive_only=delta.count(1), plain_only=delta.count(-1), difference=mean(delta),
                approximate_ci95=[mean(delta) - radius, mean(delta) + radius])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("adaptive", type=Path)
    parser.add_argument("plain", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(draws(args.adaptive), draws(args.plain)), indent=2))
