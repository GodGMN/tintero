"""Score three color swaps and a generated progress screenshot against a live image-capable server."""
import argparse
import base64
import json
import struct
import time
import zlib
from pathlib import Path
from urllib.request import Request, urlopen


GLYPHS = {
    "0": "01110 10001 10011 10101 11001 10001 01110", "1": "00100 01100 00100 00100 00100 00100 01110",
    "2": "01110 10001 00001 00010 00100 01000 11111", "3": "11110 00001 00001 01110 00001 00001 11110",
    "4": "00010 00110 01010 10010 11111 00010 00010", "5": "11111 10000 11110 00001 00001 10001 01110",
    "6": "00110 01000 10000 11110 10001 10001 01110", "7": "11111 00001 00010 00100 01000 01000 01000",
    "8": "01110 10001 10001 01110 10001 10001 01110", "9": "01110 10001 10001 01111 00001 00010 01100",
    "%": "11000 11001 00010 00100 01000 10011 00011",
}


def encode_png(width, height, pixels):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data))
    stride = width * 3
    rows = b"".join(b"\x00" + bytes(pixels[y * stride:(y + 1) * stride]) for y in range(height))
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def png(left, right):
    width, height = 256, 192
    return encode_png(width, height, (bytes(left) * (width // 2) + bytes(right) * (width // 2)) * height)


def progress_screenshot(percent, large):
    """A 1480×900 terminal-style frame: a progress bar with its percentage beside it or, if large, under it."""
    width, height = 1480, 900
    pixels = bytearray(bytes((22, 24, 30)) * width * height)

    def fill(x0, y0, x1, y1, color):
        for y in range(y0, y1):
            pixels[(y * width + x0) * 3:(y * width + x1) * 3] = bytes(color) * (x1 - x0)

    def text(x, y, string, scale):
        for char in string:
            for row, bits in enumerate(GLYPHS[char].split()):
                for col, bit in enumerate(bits):
                    if bit == "1":
                        fill(x + col * scale, y + row * scale, x + (col + 1) * scale, y + (row + 1) * scale, (235, 235, 235))
            x += 6 * scale

    fill(0, 0, width, 48, (48, 52, 64))
    left, right, top = 160, 1120 if not large else 1320, 400
    fill(left - 4, top - 4, right + 4, top + 44, (120, 124, 136))
    fill(left, top, right, top + 40, (40, 42, 50))
    fill(left, top, left + (right - left) * percent // 100, top + 40, (40, 180, 90))
    label = f"{percent}%"
    if large:
        scale = 16
        text((width - len(label) * 6 * scale) // 2, top + 120, label, scale)
    else:
        text(right + 40, top - 4, label, 7)
    return encode_png(width, height, pixels)


def progress_screenshots():
    question = "What percentage is printed beside the progress bar? Reply with the number and percent sign only."
    return [("progress-39", progress_screenshot(39, False), question, "39%"),
            ("progress-43", progress_screenshot(43, False), question, "43%"),
            ("progress-55", progress_screenshot(55, True),
             "What is the large percentage shown under the progress bar? Reply with the percentage only.", "55%")]


def run(url, directory, screenshots=False):
    colors = {"red": (236, 24, 24), "blue": (16, 40, 236), "green": (16, 165, 46)}
    question = "What color is the left half of this image? Answer with just the color name."
    images = [(f"{left}-{right}", png(colors[left], colors[right]), question, left)
              for left, right in (("red", "blue"), ("blue", "red"), ("green", "blue"))]
    setup = progress_screenshots()
    images = setup if screenshots else images + [setup[0]]
    if url:
        with urlopen(url + "/v1/models", timeout=15) as response:
            model = json.load(response)["data"][0]["id"]
    failed = []
    for name, data, question, expected in images:
        if directory:
            (directory / f"{name}.png").write_bytes(data)
        if not url:
            continue
        parts = [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(data).decode()}},
                 {"type": "text", "text": question}]
        body = dict(model=model, messages=[{"role": "user", "content": parts}], temperature=0,
                    reasoning_effort="none", max_tokens=128)
        req = Request(url + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        start = time.monotonic()
        with urlopen(req, timeout=240) as response:
            result = json.load(response)
        choice, = result["choices"]
        answer = choice["message"]["content"]
        print(json.dumps(dict(image=name, expected=expected, answer=answer, usage=result["usage"],
                              finish=choice["finish_reason"], seconds=round(time.monotonic() - start, 3))), flush=True)
        if (answer or "").lower().strip().rstrip(".").replace(" %", "%") != expected or choice["finish_reason"] != "stop":
            failed.append(name)
    if failed:
        raise ValueError(f"incorrect image answers: {failed}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("url", nargs="?")
    p.add_argument("--write-images", type=Path)
    p.add_argument("--screenshots", action="store_true", help="test three generated 1480×900 progress screenshots")
    args = p.parse_args()
    if not args.url and not args.write_images:
        p.error("provide a server URL or --write-images")
    if args.write_images:
        args.write_images.mkdir(parents=True, exist_ok=True)
    run(args.url, args.write_images, args.screenshots)
