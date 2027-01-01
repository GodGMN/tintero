"""Compare HIP draft IDs, early exits and lookahead after KV rewrites."""
import argparse
from array import array
import os
from pathlib import Path
import random
import struct
import subprocess


def requests():
    rng = random.Random(8265)
    sizes = (1, 2, 3, 4, 8, 7, 5, 16, 24, 32, 104, 129, 256, 512)
    depths = (0, 1, 7, 2, 6, 3, -1, 4, -2, 5, -3)
    pos = 0
    for i in range(137):
        n = sizes[i % len(sizes)] if i < 32 else 1 + i % 8
        depth = depths[i % len(depths)]
        if i % 7 == 6:
            pos -= 1
        ids = array("i", (rng.randrange(262144) for _ in range(n)))
        states = array("f", (rng.uniform(-1, 1) for _ in range(n * 3072)))
        yield pos, n, depth, ids.tobytes() + states.tobytes()
        pos += n


def predict(exe, head, inputs, screen, fused):
    env = dict(os.environ, NEMO_MTP_SHORTLIST=str(screen), NEMO_MTP_HIP_ROWS="32768",
               NEMO_MTP_RECENT="2048", NEMO_MTP_MIN_GAP="3.5" if screen else "0",
               NEMO_MTP_FUSED=str(fused))
    replies = []
    with subprocess.Popen([exe.resolve(), head, "8192"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          env=env) as worker:
        if worker.stdout.read(4) != struct.pack("i", -5):
            raise RuntimeError("Expected the HIP MTP worker with seven-step support")
        for pos, n, depth, buf in inputs:
            worker.stdin.write(struct.pack("iii", pos, n, depth) + buf)
            worker.stdin.flush()
            # Negative depth returns the draft and a second reply with its anchor.
            count = 1 - 2*depth if depth < 0 else max(1, depth)
            ids = struct.unpack(f"{count}i", worker.stdout.read(4*count))
            if depth == 0:
                if ids != (-1,):
                    raise ValueError(f"Missing update acknowledgement at {pos}")
            else:
                end = ids.index(-1) if -1 in ids else count
                if end == 0 or any(not 0 <= t < 262144 for t in ids[:end]) or any(t != -1 for t in ids[end:]):
                    raise ValueError(f"Invalid HIP draft at {pos}")
                if end < count and (not screen or depth < 0):
                    raise ValueError(f"Unexpected early exit at {pos}")
            replies.append(ids)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError("HIP worker failed")
    return replies


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    inputs = list(requests())
    for screen in (0, 1):
        ref = predict(args.exe, args.head, inputs, screen, 0)
        got = predict(args.exe, args.head, inputs, screen, 1)
        for (pos, n, depth, _), a, b in zip(inputs, ref, got, strict=True):
            if a != b:
                raise ValueError(f"Draft mismatch at {pos=} {n=} {depth=} {screen=}: {a} vs {b}")
        print(f"Matched {len(inputs)} HIP draft replies with shortlist={screen}")
