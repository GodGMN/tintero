#!/usr/bin/env python3
"""Exact dequantization comparison of Tintero vs gguf-py for every tensor.

Runs the ad-hoc test helper ``dequant_check.cpp`` (compiled separately with
icpx -fsycl) which streams, for every F32/Q4_K/Q6_K tensor in a GGUF, the
scalar reference decode and the SYCL device decode paths as float32 arrays.
This driver compares every element bit-for-bit against
``gguf.quants.dequantize`` and reports max |Δ| and bit-mismatch counts per
tensor type and decode path.

Usage:
  python tools/systemone/q4km_dequant_check.py \
      --helper /tmp/dequant-check --model decider-2b-v12-Q4_K_M.gguf
"""
from __future__ import annotations

import argparse
import struct
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from gguf import GGUFReader
from gguf.constants import GGMLQuantizationType
from gguf.quants import dequantize

CHUNK_FLOATS = 4 << 20


def read_exact(stream, nbytes: int) -> bytes:
    parts = []
    remaining = nbytes
    while remaining:
        data = stream.read(remaining)
        if not data:
            raise RuntimeError("helper stdout ended early")
        parts.append(data)
        remaining -= len(data)
    return b"".join(parts)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--helper", type=Path, required=True)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--helper-log", type=Path, default=None)
    ap.add_argument("--type", default=None, help="only check this GGML type name (e.g. F32)")
    args = ap.parse_args()

    reader = GGUFReader(str(args.model))
    tensors = {t.name: t for t in reader.tensors}
    log_path = args.helper_log
    log_fh = open(log_path, "w", encoding="utf-8") if log_path else None
    cmd = [str(args.helper), str(args.model)]
    if args.type:
        cmd.append(args.type)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE, bufsize=0,
        stderr=(log_fh if log_fh is not None else None),
    )
    assert proc.stdout is not None
    stats = defaultdict(lambda: {"elements": 0, "max_abs": 0.0, "bit_mismatches": 0,
                                 "sign_zero_diffs": 0, "nonzero_diff": 0, "tensors": set()})
    total_tensors = 0
    try:
        while True:
            head = proc.stdout.read(4)
            if head == b"":
                break
            if len(head) != 4:
                head += read_exact(proc.stdout, 4 - len(head))
            name_len = struct.unpack("<I", head)[0]
            name = read_exact(proc.stdout, name_len).decode("utf-8")
            meta = struct.unpack("<IIII", read_exact(proc.stdout, 16))
            qtype_id, rows, width, nm = meta
            modes = {
                GGMLQuantizationType.F32: ["scalar"],
                GGMLQuantizationType.Q4_K: ["scalar", "sycl_unpacked", "sycl_packed"],
                GGMLQuantizationType.Q6_K: ["scalar", "sycl_kvalues", "sycl_q6block"],
            }[GGMLQuantizationType(qtype_id)][:nm]
            t = tensors.get(name)
            if t is None:
                raise RuntimeError(f"helper tensor {name!r} not in GGUFReader")
            if int(t.tensor_type) != qtype_id:
                raise RuntimeError(f"type mismatch for {name}")
            qtype = GGMLQuantizationType(qtype_id)
            raw = np.asarray(t.data)
            if qtype != GGMLQuantizationType.F32 and raw.shape[0] != rows:
                raise RuntimeError(f"{name}: raw shape {raw.shape} rows {rows}")
            if qtype == GGMLQuantizationType.F32:
                raw = np.frombuffer(raw.tobytes(), dtype=np.uint8).reshape(1, -1)
            chunk_rows = min(rows, max(1, CHUNK_FLOATS // width))
            total_tensors += 1
            for start in range(0, rows, chunk_rows):
                n = min(chunk_rows, rows - start)
                elems = n * width
                raw_chunk = np.ascontiguousarray(raw[start:start + n])
                ref = np.asarray(dequantize(raw_chunk, qtype), dtype=np.float32).reshape(n, width)
                for mode in modes:
                    data = read_exact(proc.stdout, elems * 4)
                    got = np.frombuffer(data, dtype="<f4").reshape(n, width)
                    key = (qtype.name, mode)
                    st = stats[key]
                    st["elements"] += elems
                    st["tensors"].add(name)
                    diff = np.abs(got.astype(np.float64) - ref.astype(np.float64))
                    max_abs = float(diff.max()) if elems else 0.0
                    if max_abs > st["max_abs"]:
                        st["max_abs"] = max_abs
                    nonzero = int(np.count_nonzero(got != ref))
                    st["nonzero_diff"] += nonzero
                    bits_got = got.view(np.uint32)
                    bits_ref = ref.astype(np.float32, copy=False).view(np.uint32)
                    bit_diff = bits_got != bits_ref
                    zero_diff = (got == 0) & (ref == 0) & bit_diff
                    st["bit_mismatches"] += int(np.count_nonzero(bit_diff))
                    st["sign_zero_diffs"] += int(np.count_nonzero(zero_diff))
            print(f"checked {name}: {qtype.name} rows={rows} width={width} modes={modes}", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"helper exited with code {rc}")
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        if log_fh is not None:
            log_fh.close()

    print(f"\nchecked tensors: {total_tensors}")
    if not stats:
        print("No tensor data compared. Check the helper output and --type filter.", file=sys.stderr)
        return 2
    print(f"{'type':<8} {'mode':<16} {'tensors':>7} {'elements':>12} {'max|d|':>12} "
          f"{'nonzero':>10} {'bits_diff':>10} {'sign_zero':>10}")
    for (typ, mode), st in sorted(stats.items()):
        print(f"{typ:<8} {mode:<16} {len(st['tensors']):>7} {st['elements']:>12} "
              f"{st['max_abs']:>12.6e} {st['nonzero_diff']:>10} {st['bit_mismatches']:>10} "
              f"{st['sign_zero_diffs']:>10}")
    bad = any(st["max_abs"] != 0.0 or (st["bit_mismatches"] - st["sign_zero_diffs"]) > 0
              for st in stats.values())
    print("ALL EXACT" if not bad else "DIFFERENCES FOUND")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
