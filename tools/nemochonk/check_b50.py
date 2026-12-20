"""Check the B50 worker's split replies and KV rewrites without a HIP target."""
import argparse
import os
from pathlib import Path
import random
import struct
import subprocess
import time


def measure(exe, head, inputs, mode, overlap):
    env = dict(os.environ, NEMO_MTP_VOCAB=mode)
    cmd = [exe.resolve(), head, str(len(inputs) + 7)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env) as proc:
        def read(n):
            return struct.unpack(f"{n}i", proc.stdout.read(4*n))

        if read(1) != (-4,):
            raise ValueError("Rebuild the worker with lookahead support")
        predictions = []
        steps = 0
        for pos, buf in enumerate(inputs):
            # Overwrite all speculative entries, including the predicted anchor.
            depth = 1 + pos % 3
            if pos == 10:
                start = time.perf_counter()
            proc.stdin.write(struct.pack("iii", pos, 1, -depth if overlap else depth) + buf)
            proc.stdin.flush()
            ids = read(depth)
            extra = read(depth+1) if overlap else ()
            if any(not 0 <= t < 262144 for t in ids + extra):
                raise ValueError("Invalid prediction")
            predictions.extend(ids)
            if pos >= 10:
                steps += len(ids) + len(extra)
        elapsed = time.perf_counter() - start
        proc.stdin.close()
        if proc.wait():
            raise RuntimeError("Worker failed")
    print(f"{mode} overlap={int(overlap)} {steps} steps {1000*elapsed/steps:.3f} ms/step")
    return predictions


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("head", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    args = parser.parse_args()
    rng = random.Random(44)
    inputs = [struct.pack("i3072f", rng.randrange(262144), *(rng.uniform(-1, 1) for _ in range(3072)))
              for _ in range(100)]
    full = measure(args.exe, args.head, inputs, "q8", False)
    fast = measure(args.exe, args.head, inputs, "shortlist", False)
    ahead = measure(args.exe, args.head, inputs, "shortlist", True)
    if fast != ahead:
        raise ValueError("Lookahead changed a first reply after KV repair")
    print(f"Draft agreement with full Q8 {sum(a == b for a, b in zip(full, fast))}/{len(full)}")
