"""Join the IQ2 study's calibration, short cases and long input by digest."""
import sys
from pathlib import Path

from reuse_inputs import digest

ORDERS = dict(cal="C", warm="JB", code="BJJB", records="JBBJ", long="BJ")
OLD = Path(__file__).parent/"gpu/reuse"


def prepare(source, dest):
    known = {r.split()[0]: r.split() for r in (OLD/"prompts.txt").read_text().splitlines()}
    cases = {}
    for file in ("cal.in", "control.in", "trace.in"):
        for line in (source/file).read_text().splitlines():
            name, n, limit, order, *ids = line.split()
            if name not in ORDERS or str(len(ids)) != n or known[name][-1] != digest(ids):
                raise ValueError(f"{name} input changed")
            if cases.setdefault(name, (limit, ids)) != (limit, ids):
                raise ValueError(f"{name} differs across runs")
    with (dest/"trace.in").open("x") as out:
        for name, order in ORDERS.items():
            limit, ids = cases[name]
            print(name, len(ids), limit, order, *ids, file=out)
            print(name, len(ids), order, digest(ids))


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
