# /// script
# requires-python = ">=3.10"
# dependencies = ["pillow>=10"]
# ///
"""Render the tables in docs/RESULTS.md as a standalone Tintero print."""

import math
import subprocess
from collections import defaultdict
from functools import cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[2]
PAPER, INK, COBALT = "#f4f1e8", "#041927", "#0614e4"
SOFT, RULE = "#314554", "#c5c6c1"
SERIF, SANS, MONO = "P052:style=Bold", "Lato:style=Bold", "Noto Sans Mono:style=Bold"


def read_tables():
    groups = defaultdict(list)
    for line in (ROOT / "docs/RESULTS.md").read_text(encoding="utf-8").splitlines():
        if line == "---":
            break
        if line.startswith("## "):
            model = line[3:]
        if not line.startswith("| ") or line.startswith(("| GPU |", "| ---")):
            continue
        gpu, test, rate, source = (cell.strip() for cell in line.strip("|").split("|"))
        if not source.startswith("[") or not math.isfinite(float(rate)) or float(rate) <= 0:
            raise ValueError(f"Expected a positive speed and a source link in {line}")
        groups[model].append((gpu, test, float(rate)))
    return groups


@cache
def font(family, size):
    path = subprocess.check_output(["fc-match", "-f", "%{file}", family], text=True)
    return ImageFont.truetype(path, size)


def render(groups):
    row = 75
    height = 265 + sum(95 + row * len(rows) for rows in groups.values())
    sheet = Image.new("RGB", (1600, height), PAPER)
    draw = ImageDraw.Draw(sheet)

    def label(x, y, value, family, size, color=INK, anchor="lm", limit=None):
        face = font(family, size)
        if limit and draw.textlength(value, font=face) > limit:
            raise ValueError(f"Shorten this label to fit the chart: {value}")
        draw.text((x, y), value, color, font=face, anchor=anchor)

    def rule(y, color=RULE, width=1):
        draw.line((64, y, 1536, y), color, width)

    def logo(name, x, y, width):
        mark = Image.open(ROOT / f"assets/{name}.png").convert("RGBA")
        mark = mark.resize((width, round(width * mark.height / mark.width)), Image.Resampling.LANCZOS)
        sheet.paste(mark, (x, y), mark)

    draw.rectangle((16, 16, 1583, height - 17), outline=INK, width=2)
    draw.rectangle((23, 23, 1576, height - 24), outline=RULE)
    logo("tintero", 59, 44, 99)
    logo("tintero-wordmark", 168, 43, 286)
    label(1536, 105, "Generation speed", SERIF, 78, anchor="rm")
    rule(163, INK, 3)

    max_rate = max(rate for rows in groups.values() for _, _, rate in rows)
    step = 10 ** math.floor(math.log10(max_rate / 4))
    ceiling = math.ceil(max_rate / (4 * step)) * 4 * step
    left, span = 713, 660
    y = 168
    for i, (model, rows) in enumerate(groups.items()):
        color = COBALT if i == 0 else INK
        label(64, y + 49, model, SERIF, 51, color, limit=630)
        for tick in range(5):
            x = left + tick * span // 4
            label(x, y + 49, f"{ceiling * tick / 4:g}", MONO, 24, SOFT, "mm")
            draw.line((x, y + 80, x, y + 80 + row * len(rows)), RULE)
        label(1536, y + 49, "TOK/S", MONO, 24, SOFT, "rm")
        y += 80
        rule(y)
        for gpu, test, rate in sorted(rows, key=lambda r: -r[2]):
            mid = y + row // 2
            label(64, mid, gpu, SANS, 32, limit=328)
            label(403, mid, test, "Lato", 28, SOFT, limit=298)
            end = left + round(span * rate / ceiling)
            draw.rectangle((left, mid - 15, end - 1, mid + 15), color)
            label(1536, mid, f"{rate:.1f}", MONO, 36, color, "rm")
            y += row
            rule(y)
        rule(y, INK, 2)
        y += 15
    label(64, y + 24, "Single requests  ·  Prompts and settings vary by system.", "Lato", 28, SOFT)
    label(1536, y + 24, "github.com/GodGMN/tintero", MONO, 25, COBALT, "rm")
    sheet.save(ROOT / "assets/performance.png", optimize=True)


if __name__ == "__main__":
    render(read_tables())
