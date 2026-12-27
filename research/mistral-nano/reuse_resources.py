"""Read IQ kernel metadata from llvm-readobj --notes on stdin."""
import argparse
import re
import sys


def rows(text):
    for entry in text.split("  - .args:")[1:]:
        data = dict(re.findall(r"^    \.(\w+): +(\S+)", entry, re.M))
        m = re.search(r"(full_dot|shared_dot)I((?:L[ib]\d+E)+)E", data.get("name", ""))
        if not m:
            continue
        kind, cols, *args = map(int, re.findall(r"\d+", m[2]))
        if m[1] == "full_dot":
            if args != [1]:
                continue
            args = [1, 4]
        yield kind, cols, *args, *(int(data[k]) for k in (
            "vgpr_count", "sgpr_count", "private_segment_fixed_size", "vgpr_spill_count", "sgpr_spill_count"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iq3", action="store_true", help="Extract the seven IQ3_XXS variants")
    args = parser.parse_args()
    entries = list(rows(sys.stdin.read()))
    if args.iq3:
        entries = sorted(r for r in entries if r[:2] == (18, 4096))
    expected = 7 if args.iq3 else 24
    if len(entries) != expected or len({r[:4] for r in entries}) != expected:
        raise ValueError("Check code object and kernel signatures")
    print("type,cols,width,unroll,vgpr,sgpr,private,vgpr_spill,sgpr_spill")
    for row in entries:
        print(*row, sep=",")
