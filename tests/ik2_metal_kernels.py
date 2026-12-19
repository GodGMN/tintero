"""Check that the optional Metal kernels ran and matched stock Metal output."""

import os
from pathlib import Path
import subprocess
import sys


def run(exe, **flags):
    return subprocess.run([exe], env={**os.environ, **flags}, capture_output=True, check=True)


def require(log, name):
    if f"loaded kernel_{name}".encode() not in log:
        raise SystemExit(f"missing {name} pipeline, check the llama.cpp patches and rebuild")


def check(build):
    fusion = build / "ik2-metal-fusion-test"
    stock = run(fusion, TINTERO_METAL_FUSE="0")
    fused = run(fusion, TINTERO_METAL_FUSE="1")
    for op in ("add_scale", "sigmoid_mul"):
        require(fused.stderr, "inkling_" + op)
    if not stock.stdout or stock.stdout != fused.stdout:
        raise SystemExit("fusion output differs from stock Metal")
    print(f"Fusion matched {len(stock.stdout) // 4} FP32 values")
    quant = run(build / "ik2-metal-quant-test", TINTERO_METAL_FUSE="0")
    for rows in (4, 6):
        require(quant.stderr, f"mul_mv_id_nvfp4_f32_r{rows}_")
    print(quant.stdout.decode(), end="")


if __name__ == "__main__":
    check(Path(sys.argv[1] if len(sys.argv) > 1 else "build-metal"))
