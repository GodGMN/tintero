"""Reuse the frozen K16 and sparse plans, plus identical tokenized prompts."""
import hashlib
import sys
from pathlib import Path

TILES = Path(__file__).parent/"gpu/tiles"
ORDERS = dict(cal="C", warm="JPB", code="JPBBPJ", records="JBPPBJ", long="JB")


def digest(ids):
    return hashlib.sha256(",".join(ids).encode()).hexdigest()


def prepare(source, dest):
    expected = (TILES/"prompts.txt").read_text().splitlines()
    with (dest/"control.in").open("x") as control, (dest/"trace.in").open("x") as trace, \
            (dest/"cal.in").open("x") as cal:
        for line, signature, name in zip(source.read_text().splitlines(), expected, ORDERS, strict=True):
            task, n, limit, order, *ids = line.split()
            if task != name or len(ids) != int(n) or signature.split() != [task, n, order, digest(ids)]:
                raise ValueError(f"{name} input changed")
            if name == "cal":
                ids = ids[:2560]  # 2048 followed by 512, independent of all reported prompts
            if name in ("warm", "long"):
                print(name, len(ids), limit, "JB", *ids, file=trace)
            print(name, len(ids), ORDERS[name], digest(ids))
            if name != "long":
                print(name, len(ids), limit, ORDERS[name], *ids, file=cal if name == "cal" else control)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
