"""Read the actual IQ2 kernel metadata from llvm-readobj --notes on stdin."""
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
    entries = list(rows(sys.stdin.read()))
    if len(entries) != 24 or len({r[:4] for r in entries}) != 24:
        raise ValueError("Check code object and kernel signatures")
    print("type,cols,width,unroll,vgpr,sgpr,private,vgpr_spill,sgpr_spill")
    for row in entries:
        print(*row, sep=",")
