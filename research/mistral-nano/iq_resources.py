"""Read register and LDS metadata from the actual gfx1201 code object (stdin)."""
import re
import sys

# Templates of the baseline and the nine methods in iq_probe.cuh.
variants = {("project_iq_wmma",): 0, ("full_dot", 0): 6, ("full_dot", 1): 7,
            ("partials", 4, 0, 0, 0): 1, ("partials", 4, 0, 1, 0): 2,
            ("partials", 4, 1, 0, 0): 3, ("partials", 8, 0, 0, 0): 4,
            ("partials", 8, 1, 0, 0): 5, ("partials", 4, 0, 0, 1): 8,
            ("partials", 4, 1, 0, 1): 9}


def rows(text):
    for entry in text.split("  - .args:")[1:]:
        data = dict(re.findall(r"^    \.(\w+): +(\S+)", entry, re.M))
        m = re.search(r"(project_iq_wmma|partials|full_dot)I((?:L[ib]\d+E)+)E", data.get("name", ""))
        if not m:
            continue
        ty, cols, *args = map(int, re.findall(r"\d+", m[2]))
        if (ty, cols) not in [(16, 768), (17, 768), (16, 4096), (18, 4096)]:
            continue
        yield ty, cols, variants[m[1], *args], *(int(data[f]) for f in (
            "vgpr_count", "sgpr_count", "group_segment_fixed_size", "private_segment_fixed_size",
            "vgpr_spill_count", "sgpr_spill_count", "wavefront_size"))


if __name__ == "__main__":
    entries = sorted(rows(sys.stdin.read()))
    if len({row[:3] for row in entries}) != 40 or len(entries) != 40:
        raise ValueError("Check code object and template signatures")
    print("type,cols,variant,vgpr,sgpr,lds,private,vgpr_spills,sgpr_spills,wave")
    for row in entries:
        print(*row, sep=",")
