"""Aggregate complete rounds from bench.py, excluding warm-up and the first token of each answer."""
import argparse
import json
from pathlib import Path


def summarize(path):
    rounds = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["case"] != "warm":
            group = rounds.setdefault(row["iteration"], {})
            if row["case"] in group:
                raise ValueError(f"{path} contains duplicate cases")
            group[row["case"]] = row
    if not rounds:
        raise ValueError(f"{path} contains no measured rounds")
    for iteration, cases in rounds.items():
        if set(cases) != {"arith", "json", "code", "long"}:
            raise ValueError(f"{path} has an incomplete round")
        pp = sum(len(r["ids"]) for r in cases.values())
        tg = sum(len(r["output"])-1 for r in cases.values())
        pp_ms = sum(r["pp_ms"] for r in cases.values())
        tg_ms = sum(r["tg_ms"] for r in cases.values())
        yield dict(round=iteration+1, prompt_tokens=pp, decoded_tokens=tg,
                   prompt_tps=round(1000*pp/pp_ms, 2), decode_tps=round(1000*tg/tg_ms, 2),
                   wall_s=round(sum(r["wall_s"] for r in cases.values()), 2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="+", type=Path)
    for path in parser.parse_args().files:
        print(json.dumps({path.name: list(summarize(path))}))
