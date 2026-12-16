"""Reference ggml TQ1_0 packer, dequantizer, and parity fixture generator.

TQ1_0 block layout (ggml type 34, QK_K = 256 elements, 54 bytes per block):
  - qs[48] : 48 bytes, each packing 5 base-3 trits in {-1, 0, +1}
  - qh[4]  :  4 bytes, each packing 4 base-3 trits in {-1, 0, +1}
  - d      :  2 bytes IEEE-754 float16 block scale (offset 52)

Element mapping for r in 0..255:
  - r < 160 : qs[r % 32],             trit n = r // 32        (0..4)
  - r < 240 : qs[32 + (r - 160) % 16], trit n = (r - 160) // 16 (0..4)
  - r < 256 : qh[(r - 240) % 4],      trit n = (r - 240) // 4 (0..3)

Decoding trit n of byte b:
  q    = (b * 3**n) & 0xFF
  trit = ((q * 3) >> 8) - 1   in {-1, 0, +1}
  val  = float32(d) * trit
"""
from __future__ import annotations

import argparse
import pathlib
import struct
import subprocess
import sys
import tempfile

import numpy as np

TQ1_0_TYPE_ID = 34
TQ1_0_BLOCK_ELEMS = 256
TQ1_0_BLOCK_BYTES = 54
_POW3 = (1, 3, 9, 27, 81)


def pack_tq1_0_trits(trits: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack int8 trits in {-1, 0, +1} of shape (..., 256) and fp16/f32 scales of shape (...) into TQ1_0 bytes."""
    t = np.asarray(trits, dtype=np.int32).reshape(-1, TQ1_0_BLOCK_ELEMS)
    if np.any((t < -1) | (t > 1)):
        raise ValueError("trits must be in {-1, 0, +1}")
    s = np.asarray(scales, dtype=np.float16).reshape(-1)
    nblocks = t.shape[0]
    if s.size != nblocks:
        raise ValueError(f"expected {nblocks} scales, got {s.size}")

    u = (t + 1).astype(np.uint32)  # {0, 1, 2}
    out = np.empty((nblocks, TQ1_0_BLOCK_BYTES), dtype=np.uint8)

    # First 160 elements -> qs[0..31]: 5 trits per byte, m in 0..31, n in 0..4
    u_lo = u[:, :160].reshape(nblocks, 5, 32)
    val_lo = (
        u_lo[:, 0, :] * 81
        + u_lo[:, 1, :] * 27
        + u_lo[:, 2, :] * 9
        + u_lo[:, 3, :] * 3
        + u_lo[:, 4, :]
    )
    out[:, :32] = ((val_lo * 256 + 242) // 243).astype(np.uint8)

    # Next 80 elements -> qs[32..47]: 5 trits per byte, m in 0..15, n in 0..4
    u_mid = u[:, 160:240].reshape(nblocks, 5, 16)
    val_mid = (
        u_mid[:, 0, :] * 81
        + u_mid[:, 1, :] * 27
        + u_mid[:, 2, :] * 9
        + u_mid[:, 3, :] * 3
        + u_mid[:, 4, :]
    )
    out[:, 32:48] = ((val_mid * 256 + 242) // 243).astype(np.uint8)

    # Final 16 elements -> qh[0..3]: 4 trits per byte, m in 0..3, n in 0..3
    u_hi = u[:, 240:256].reshape(nblocks, 4, 4)
    val_hi = (
        u_hi[:, 0, :] * 27
        + u_hi[:, 1, :] * 9
        + u_hi[:, 2, :] * 3
        + u_hi[:, 3, :]
    )
    out[:, 48:52] = ((val_hi * 256 + 80) // 81).astype(np.uint8)

    # FP16 scale at bytes 52..53
    out[:, 52:54] = np.ascontiguousarray(s, dtype="<f2").view(np.uint8).reshape(nblocks, 2)
    return out.tobytes()


def quantize_tq1_0(w: np.ndarray) -> bytes:
    """Quantize float32 array (size multiple of 256) to ggml TQ1_0 bytes."""
    arr = np.asarray(w, dtype=np.float32).reshape(-1)
    if arr.size % TQ1_0_BLOCK_ELEMS != 0:
        raise ValueError(f"TQ1_0 needs a multiple of 256 elements, got {arr.size}")
    blocks = arr.reshape(-1, TQ1_0_BLOCK_ELEMS)
    amax = np.max(np.abs(blocks), axis=1)
    scales = amax.astype(np.float16)
    scales_f32 = scales.astype(np.float32)[:, None]
    safe = np.where(scales_f32 != 0.0, scales_f32, 1.0)
    trits = np.where(scales_f32 != 0.0, np.clip(np.rint(blocks / safe), -1.0, 1.0), 0.0).astype(np.int8)
    return pack_tq1_0_trits(trits, scales)


def dequantize_tq1_0_scalar(raw: bytes) -> np.ndarray:
    """Exact scalar reference matching ggml dequantize_row_tq1_0 element by element."""
    if len(raw) % TQ1_0_BLOCK_BYTES != 0:
        raise ValueError(f"TQ1_0 byte length {len(raw)} is not a multiple of {TQ1_0_BLOCK_BYTES}")
    nblocks = len(raw) // TQ1_0_BLOCK_BYTES
    out = np.empty(nblocks * TQ1_0_BLOCK_ELEMS, dtype=np.float32)
    for b in range(nblocks):
        off = b * TQ1_0_BLOCK_BYTES
        d = np.float32(struct.unpack_from("<e", raw, off + 52)[0])
        base = b * TQ1_0_BLOCK_ELEMS
        for r in range(TQ1_0_BLOCK_ELEMS):
            if r < 160:
                byte = raw[off + (r % 32)]
                n = r // 32
            elif r < 240:
                rr = r - 160
                byte = raw[off + 32 + (rr % 16)]
                n = rr // 16
            else:
                rr = r - 240
                byte = raw[off + 48 + (rr % 4)]
                n = rr // 4
            q = (byte * _POW3[n]) & 0xFF
            trit = ((q * 3) >> 8) - 1
            out[base + r] = np.float32(trit) * d
    return out


def dequantize_tq1_0(raw: bytes) -> np.ndarray:
    """Vectorized ggml TQ1_0 dequantizer (bit-identical to dequantize_tq1_0_scalar)."""
    if len(raw) % TQ1_0_BLOCK_BYTES != 0:
        raise ValueError(f"TQ1_0 byte length {len(raw)} is not a multiple of {TQ1_0_BLOCK_BYTES}")
    nblocks = len(raw) // TQ1_0_BLOCK_BYTES
    if nblocks == 0:
        return np.empty(0, dtype=np.float32)
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(nblocks, TQ1_0_BLOCK_BYTES)
    d = buf[:, 52:54].copy().view("<f2").reshape(nblocks, 1).astype(np.float32)

    pow3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint16).reshape(1, 5, 1)
    pow3_4 = np.array([1, 3, 9, 27], dtype=np.uint16).reshape(1, 4, 1)

    qs_lo = buf[:, :32].astype(np.uint16)[:, None, :]
    q_lo = (qs_lo * pow3_5) & 0xFF
    t_lo = (((q_lo * 3) >> 8).astype(np.int32) - 1).reshape(nblocks, 160)

    qs_mid = buf[:, 32:48].astype(np.uint16)[:, None, :]
    q_mid = (qs_mid * pow3_5) & 0xFF
    t_mid = (((q_mid * 3) >> 8).astype(np.int32) - 1).reshape(nblocks, 80)

    qh = buf[:, 48:52].astype(np.uint16)[:, None, :]
    q_hi = (qh * pow3_4) & 0xFF
    t_hi = (((q_hi * 3) >> 8).astype(np.int32) - 1).reshape(nblocks, 16)

    trits = np.concatenate([t_lo, t_mid, t_hi], axis=1).astype(np.float32)
    return (trits * d).reshape(-1)


def write_parity_fixture(path: pathlib.Path, rows: int, cols: int, batch: int, seed: int = 2026) -> dict:
    """Generate a binary fixture (weights in TQ1_0, dequantized f32/f16, activations x, reference y = x @ W^T).

    Binary layout (little-endian):
      header: magic "TQ1F" (4B), rows (i32), cols (i32), batch (i32)
      raw_w : rows * (cols // 256) * 54 bytes (TQ1_0 weights, including arbitrary/edge bytes)
      ref_f32: rows * cols float32 (exact dequantized weights)
      ref_f16: rows * cols float16 (bit-exact FP16 dequantized weights)
      x_f32 : batch * cols float32 (activations)
      y_f32 : batch * rows float32 (float64-accumulated x @ W^T cast to float32)
    """
    if cols % TQ1_0_BLOCK_ELEMS != 0:
        raise ValueError(f"cols ({cols}) must be a multiple of 256")
    rng = np.random.default_rng(seed)
    nblocks = rows * (cols // TQ1_0_BLOCK_ELEMS)

    # Mix realistic packed trits (first half) with arbitrary 0..255 bytes (second half) so both valid codes
    # and full byte-space edge cases are covered.
    half_blocks = nblocks // 2
    trits = rng.integers(-1, 2, size=(half_blocks, TQ1_0_BLOCK_ELEMS), dtype=np.int8)
    scales_a = (rng.uniform(-2.0, 2.0, size=half_blocks)).astype(np.float16)
    part_a = pack_tq1_0_trits(trits, scales_a)

    rem_blocks = nblocks - half_blocks
    raw_b = rng.integers(0, 256, size=(rem_blocks, TQ1_0_BLOCK_BYTES), dtype=np.uint8)
    # Keep scales finite (include negative, subnormal, zero, and normal fp16 values).
    scales_b = rng.uniform(-1.5, 1.5, size=rem_blocks).astype(np.float16)
    if rem_blocks >= 4:
        scales_b[0] = np.float16(0.0)
        scales_b[1] = np.float16(-0.0)
        scales_b[2] = np.frombuffer(struct.pack("<H", 0x0001), dtype="<f2")[0]  # smallest positive subnormal
        scales_b[3] = np.frombuffer(struct.pack("<H", 0x8001), dtype="<f2")[0]  # smallest negative subnormal
    raw_b[:, 52:54] = np.ascontiguousarray(scales_b, dtype="<f2").view(np.uint8).reshape(rem_blocks, 2)
    raw_w = part_a + raw_b.tobytes()

    ref_f32 = dequantize_tq1_0(raw_w).reshape(rows, cols)
    ref_f16 = ref_f32.astype("<f2")
    x_f32 = rng.standard_normal((batch, cols)).astype("<f4")
    y_f32 = (x_f32.astype(np.float64) @ ref_f32.astype(np.float64).T).astype("<f4")

    with path.open("wb") as fh:
        fh.write(b"TQ1F")
        fh.write(struct.pack("<iii", rows, cols, batch))
        fh.write(raw_w)
        fh.write(np.ascontiguousarray(ref_f32, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(ref_f16, dtype="<f2").tobytes())
        fh.write(np.ascontiguousarray(x_f32, dtype="<f4").tobytes())
        fh.write(np.ascontiguousarray(y_f32, dtype="<f4").tobytes())

    return {
        "path": str(path),
        "rows": rows,
        "cols": cols,
        "batch": batch,
        "raw_bytes": len(raw_w),
    }


def _selfcheck() -> int:
    # 1. Exhaustive round-trip of all 243 5-trit codes and 81 4-trit codes.
    for val in range(243):
        t = []
        v = val
        for _ in range(5):
            t.append((v % 3) - 1)
            v //= 3
        t.reverse()
        b = (val * 256 + 242) // 243
        dec = [(((b * _POW3[n]) & 0xFF) * 3) >> 8 for n in range(5)]
        assert dec == [x + 1 for x in t], f"5-trit round-trip failed for {val}"

    for val in range(81):
        t = []
        v = val
        for _ in range(4):
            t.append((v % 3) - 1)
            v //= 3
        t.reverse()
        b = (val * 256 + 80) // 81
        dec = [(((b * _POW3[n]) & 0xFF) * 3) >> 8 for n in range(4)]
        assert dec == [x + 1 for x in t], f"4-trit round-trip failed for {val}"

    # 2. Vectorized vs scalar bit-exact parity across random bytes (including all 256 byte values).
    rng = np.random.default_rng(42)
    raw = rng.integers(0, 256, size=(32, TQ1_0_BLOCK_BYTES), dtype=np.uint8)
    raw[0, :48] = np.arange(48, dtype=np.uint8)
    raw[1, :48] = np.arange(208, 256, dtype=np.uint8)
    scales = rng.uniform(-3.0, 3.0, size=32).astype("<f2")
    raw[:, 52:54] = scales.view(np.uint8).reshape(32, 2)
    raw_bytes = raw.tobytes()
    v_out = dequantize_tq1_0(raw_bytes)
    s_out = dequantize_tq1_0_scalar(raw_bytes)
    assert np.array_equal(v_out.view(np.uint32), s_out.view(np.uint32)), "vectorized != scalar"

    # 3. Quantize -> dequantize -> requantize fixed point.
    w = rng.standard_normal((8, 512)).astype(np.float32)
    q1 = quantize_tq1_0(w)
    dq1 = dequantize_tq1_0(q1)
    q2 = quantize_tq1_0(dq1)
    dq2 = dequantize_tq1_0(q2)
    assert np.array_equal(dq1, dq2), "TQ1_0 is not a fixed point under requantization"

    # 4. GGUF block geometry check.
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from gguf_reader import BLOCK_GEOMETRY, GGML_TYPES, TensorInfo  # noqa: E402
    assert GGML_TYPES[TQ1_0_TYPE_ID] == "TQ1_0"
    assert BLOCK_GEOMETRY["TQ1_0"] == (256, 54)
    ti = TensorInfo("blk.0.ffn_gate.weight", [5120, 17408], TQ1_0_TYPE_ID, "TQ1_0", 0)
    assert ti.expected_bytes() == (5120 // 256) * 54 * 17408

    print("tq1_0_ref self-check: PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Reference TQ1_0 packer/dequantizer and parity tool")
    parser.add_argument("--fixture", type=pathlib.Path, help="Write a binary parity fixture to this path")
    parser.add_argument("--rows", type=int, default=256)
    parser.add_argument("--cols", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--verify-binary", type=pathlib.Path,
                        help="Generate a temp fixture and run qwen4_tq1_0_test --fixture <path>")
    args = parser.parse_args()

    if args.fixture:
        info = write_parity_fixture(args.fixture, args.rows, args.cols, args.batch, args.seed)
        print(f"wrote TQ1_0 fixture: {info}")
        return 0

    if args.verify_binary:
        with tempfile.TemporaryDirectory() as tmp:
            fp = pathlib.Path(tmp) / "tq1_0_parity.bin"
            write_parity_fixture(fp, args.rows, args.cols, args.batch, args.seed)
            res = subprocess.run([str(args.verify_binary), "--fixture", str(fp)], check=False)
            return res.returncode

    return _selfcheck()


if __name__ == "__main__":
    raise SystemExit(main())
