"""Unit tests for tools/loyal_reference.py and tools/loyal_parity.py."""
from __future__ import annotations

import json
import math
import pathlib
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from tools import loyal_parity as LP  # noqa: E402
from tools import loyal_reference as LR  # noqa: E402


def _pack_tq1_0_block(trits: np.ndarray, scale: float) -> bytes:
    """Pack 256 ternary values in {-1, 0, +1} and a float16 scale into a 54-byte GGML TQ1_0 block."""
    assert trits.shape == (256,)
    vals = (trits.astype(np.int64) + 1)  # 0, 1, 2
    assert np.all((vals >= 0) & (vals <= 2))
    # Inverse of ((uint8(b * 3^n) * 3) >> 8) for 5 trits (base 3^5 = 243 -> ceil(v * 256 / 243)?)
    # Precompute exact inverse lookup from 5-trit tuple -> valid uint8 byte.
    pow3 = (1, 3, 9, 27, 81)
    lut5: dict[tuple[int, ...], int] = {}
    for b in range(256):
        key = tuple(((b * pow3[n]) & 0xFF) * 3 >> 8 for n in range(5))
        lut5.setdefault(key, b)
    lut4: dict[tuple[int, ...], int] = {}
    for b in range(256):
        key = tuple(((b * pow3[n]) & 0xFF) * 3 >> 8 for n in range(4))
        lut4.setdefault(key, b)

    qs = bytearray(48)
    for m in range(32):
        key = tuple(int(vals[n * 32 + m]) for n in range(5))
        qs[m] = lut5[key]
    for m in range(16):
        key = tuple(int(vals[160 + n * 16 + m]) for n in range(5))
        qs[32 + m] = lut5[key]
    qh = bytearray(4)
    for m in range(4):
        key = tuple(int(vals[240 + n * 4 + m]) for n in range(4))
        qh[m] = lut4[key]
    d_bytes = np.array([scale], dtype=np.float16).tobytes()
    return bytes(qs) + bytes(qh) + d_bytes


def _pack_tq1_0_matrix(mat_trits: np.ndarray, scales: np.ndarray) -> bytes:
    """Pack (out, in) ternary matrix (in % 256 == 0) into TQ1_0 bytes."""
    flat = mat_trits.reshape(-1, 256)
    sc = scales.reshape(-1)
    return b"".join(_pack_tq1_0_block(flat[i], float(sc[i])) for i in range(flat.shape[0]))


def _scalar_dequant_tq1_0(raw: bytes) -> np.ndarray:
    pow3 = (1, 3, 9, 27, 81)
    out = []
    for off in range(0, len(raw), 54):
        blk = raw[off:off + 54]
        qs = blk[:48]
        qh = blk[48:52]
        d = float(np.frombuffer(blk[52:54], dtype=np.float16)[0])
        for n in range(5):
            for m in range(32):
                q = (qs[m] * pow3[n]) & 0xFF
                out.append((((q * 3) >> 8) - 1) * d)
        for n in range(5):
            for m in range(16):
                q = (qs[32 + m] * pow3[n]) & 0xFF
                out.append((((q * 3) >> 8) - 1) * d)
        for n in range(4):
            for m in range(4):
                q = (qh[m] * pow3[n]) & 0xFF
                out.append((((q * 3) >> 8) - 1) * d)
    return np.array(out, dtype=np.float32)


def _scalar_dequant_q2_k(raw: bytes) -> np.ndarray:
    out = []
    for off in range(0, len(raw), 84):
        blk = raw[off:off + 84]
        scales = blk[:16]
        qs = blk[16:80]
        d = float(np.frombuffer(blk[80:82], dtype=np.float16)[0])
        dmin = float(np.frombuffer(blk[82:84], dtype=np.float16)[0])
        is_idx = 0
        q_off = 0
        for _ in range(2):
            shift = 0
            for _ in range(4):
                sc = scales[is_idx]
                is_idx += 1
                dl, ml = d * (sc & 0xF), dmin * (sc >> 4)
                for l in range(16):
                    out.append(dl * ((qs[q_off + l] >> shift) & 3) - ml)
                sc = scales[is_idx]
                is_idx += 1
                dl, ml = d * (sc & 0xF), dmin * (sc >> 4)
                for l in range(16):
                    out.append(dl * ((qs[q_off + l + 16] >> shift) & 3) - ml)
                shift += 2
            q_off += 32
    return np.array(out, dtype=np.float32)


def _scalar_dequant_q3_k(raw: bytes) -> np.ndarray:
    out = []
    kmask1, kmask2 = 0x03030303, 0x0F0F0F0F
    for off in range(0, len(raw), 110):
        blk = raw[off:off + 110]
        hm = blk[:32]
        qs = blk[32:96]
        a0, a1, tmp = struct.unpack("<III", blk[96:108])
        aux = [
            (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4),
            (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4),
            ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4),
            ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4),
        ]
        scales = struct.unpack("<16b", struct.pack("<4I", *aux))
        d_all = float(np.frombuffer(blk[108:110], dtype=np.float16)[0])
        is_idx = 0
        q_off = 0
        m_bit = 1
        for _ in range(2):
            shift = 0
            for _ in range(4):
                dl = d_all * (scales[is_idx] - 32)
                is_idx += 1
                for l in range(16):
                    q = ((qs[q_off + l] >> shift) & 3) - (0 if (hm[l] & m_bit) else 4)
                    out.append(dl * q)
                dl = d_all * (scales[is_idx] - 32)
                is_idx += 1
                for l in range(16):
                    q = ((qs[q_off + l + 16] >> shift) & 3) - (0 if (hm[l + 16] & m_bit) else 4)
                    out.append(dl * q)
                shift += 2
                m_bit <<= 1
            q_off += 32
    return np.array(out, dtype=np.float32)


def _write_minimal_gguf(path: pathlib.Path, meta: list[tuple[str, int, bytes]],
                        tensors: list[tuple[str, list[int], int, bytes]]) -> None:
    def gstr(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    alignment = 32
    parts = [struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(meta))]
    for k, ty, val in meta:
        parts.append(gstr(k) + struct.pack("<I", ty) + val)

    offsets = []
    cur = 0
    for _, _, _, data in tensors:
        offsets.append(cur)
        cur += len(data)
        rem = cur % alignment
        if rem:
            cur += alignment - rem

    for (name, shape, type_id, _), off in zip(tensors, offsets):
        parts.append(gstr(name) + struct.pack("<I", len(shape)))
        parts.append(struct.pack(f"<{len(shape)}Q", *shape))
        parts.append(struct.pack("<IQ", type_id, off))

    header = b"".join(parts)
    pad = (-len(header)) % alignment
    body = bytearray()
    for _, _, _, data in tensors:
        body.extend(data)
        rem = len(data) % alignment
        if rem:
            body.extend(b"\x00" * (alignment - rem))
    path.write_bytes(header + b"\x00" * pad + bytes(body))


def _meta_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _meta_arr(elem_ty: int, fmt: str, values: list) -> bytes:
    if elem_ty == 8:
        return struct.pack("<IQ", 8, len(values)) + b"".join(_meta_str(v) for v in values)
    return struct.pack("<IQ", elem_ty, len(values)) + struct.pack(f"<{len(values)}{fmt}", *values)


def _build_tiny_qwen35_gguf(path: pathlib.Path) -> None:
    """Build a valid 2-layer dense qwen35 GGUF (layer 0 GDN, layer 1 full attn) with TQ1_0 + Hadamard."""
    rng = np.random.default_rng(7)
    n_embd = 256
    n_ff = 256
    n_vocab = 64
    head_dim = 64
    n_head = 4
    n_head_kv = 2
    ssm_d_state = 64
    ssm_n_group = 2
    ssm_dt_rank = 4
    ssm_d_inner = ssm_d_state * ssm_dt_rank  # 256
    conv_k = 4
    conv_dim = 2 * ssm_d_state * ssm_n_group + ssm_d_inner  # 512
    block_size = 64

    signs_256 = rng.choice([-1, 1], size=256).astype(np.int32).tolist()
    hadamard_weights = [
        "blk.0.attn_qkv.weight", "blk.0.attn_gate.weight", "blk.0.ssm_out.weight",
        "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
        "blk.1.attn_q.weight", "blk.1.attn_k.weight", "blk.1.attn_v.weight", "blk.1.attn_output.weight",
        "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight", "blk.1.ffn_down.weight",
    ]

    meta = [
        ("general.architecture", 8, _meta_str("qwen35")),
        ("qwen35.block_count", 4, struct.pack("<I", 3)),
        ("qwen35.nextn_predict_layers", 4, struct.pack("<I", 1)),
        ("qwen35.context_length", 4, struct.pack("<I", 512)),
        ("qwen35.embedding_length", 4, struct.pack("<I", n_embd)),
        ("qwen35.feed_forward_length", 4, struct.pack("<I", n_ff)),
        ("qwen35.attention.head_count", 4, struct.pack("<I", n_head)),
        ("qwen35.attention.head_count_kv", 4, struct.pack("<I", n_head_kv)),
        ("qwen35.attention.key_length", 4, struct.pack("<I", head_dim)),
        ("qwen35.attention.value_length", 4, struct.pack("<I", head_dim)),
        ("qwen35.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-6)),
        ("qwen35.attention.recurrent_layers", 9, _meta_arr(7, "?", [True, False, False])),
        ("qwen35.full_attention_interval", 4, struct.pack("<I", 2)),
        ("qwen35.rope.dimension_count", 4, struct.pack("<I", 32)),
        ("qwen35.rope.freq_base", 6, struct.pack("<f", 10000000.0)),
        ("qwen35.rope.dimension_sections", 9, _meta_arr(5, "i", [6, 5, 5, 0])),
        ("qwen35.ssm.conv_kernel", 4, struct.pack("<I", conv_k)),
        ("qwen35.ssm.group_count", 4, struct.pack("<I", ssm_n_group)),
        ("qwen35.ssm.inner_size", 4, struct.pack("<I", ssm_d_inner)),
        ("qwen35.ssm.state_size", 4, struct.pack("<I", ssm_d_state)),
        ("qwen35.ssm.time_step_rank", 4, struct.pack("<I", ssm_dt_rank)),
        ("prism.hadamard.version", 4, struct.pack("<I", 1)),
        ("prism.hadamard.block_size", 4, struct.pack("<I", block_size)),
        ("prism.hadamard.transform", 8, _meta_str("normalized-sylvester-walsh-hadamard")),
        ("prism.hadamard.axis", 8, _meta_str("input-last-dimension")),
        ("prism.hadamard.sign_mode", 8, _meta_str("explicit-post")),
        ("prism.hadamard.weight_names", 9, _meta_arr(8, "", hadamard_weights)),
        ("prism.hadamard.sign_widths", 9, _meta_arr(5, "i", [256])),
        ("prism.hadamard.sign_values", 9, _meta_arr(5, "i", signs_256)),
        ("prism.hadamard.gdn_v_grouped", 7, struct.pack("<?", True)),
    ]

    def tq1(out_f: int, in_f: int) -> bytes:
        trits = rng.choice([-1, 0, 1], size=(out_f, in_f)).astype(np.int8)
        scales = rng.uniform(0.02, 0.08, size=(out_f, in_f // 256)).astype(np.float16)
        return _pack_tq1_0_matrix(trits, scales)

    def f32(shape: tuple[int, ...], lo=-0.2, hi=0.2) -> bytes:
        return rng.uniform(lo, hi, size=shape).astype(np.float32).tobytes()

    def f16(shape: tuple[int, ...], lo=-0.2, hi=0.2) -> bytes:
        return rng.uniform(lo, hi, size=shape).astype(np.float16).tobytes()

    # Raw valid Q2_K / Q3_K blocks (1 block per 256 elements)
    q2_embd = bytearray()
    for _ in range(n_vocab):
        scales = rng.integers(1, 5, size=16, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        dm = np.array([0.05, 0.01], dtype=np.float16).tobytes()
        q2_embd.extend(scales + qs + dm)

    q3_out = bytearray()
    for _ in range(n_vocab):
        hm = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
        qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
        sc = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
        d = np.array([0.02], dtype=np.float16).tobytes()
        q3_out.extend(hm + qs + sc + d)

    tensors = [
        ("token_embd.weight", [n_embd, n_vocab], 10, bytes(q2_embd)),  # Q2_K
        ("output_norm.weight", [n_embd], 0, np.ones(n_embd, dtype=np.float32).tobytes()),
        ("output.weight", [n_embd, n_vocab], 11, bytes(q3_out)),       # Q3_K
        # Layer 0: GDN
        ("blk.0.attn_norm.weight", [n_embd], 0, np.ones(n_embd, dtype=np.float32).tobytes()),
        ("blk.0.attn_qkv.weight", [n_embd, conv_dim], 34, tq1(conv_dim, n_embd)),
        ("blk.0.attn_gate.weight", [n_embd, ssm_d_inner], 34, tq1(ssm_d_inner, n_embd)),
        ("blk.0.ssm_beta.weight", [n_embd, ssm_dt_rank], 1, f16((ssm_dt_rank, n_embd))),
        ("blk.0.ssm_alpha.weight", [n_embd, ssm_dt_rank], 1, f16((ssm_dt_rank, n_embd))),
        ("blk.0.ssm_conv1d.weight", [conv_k, conv_dim], 0, f32((conv_dim, conv_k))),
        ("blk.0.ssm_dt.bias", [ssm_dt_rank], 0, f32((ssm_dt_rank,))),
        ("blk.0.ssm_a", [ssm_dt_rank], 0, f32((ssm_dt_rank,), lo=-1.0, hi=-0.1)),
        ("blk.0.ssm_norm.weight", [ssm_d_state], 0, np.ones(ssm_d_state, dtype=np.float32).tobytes()),
        ("blk.0.ssm_out.weight", [ssm_d_inner, n_embd], 34, tq1(n_embd, ssm_d_inner)),
        ("blk.0.post_attention_norm.weight", [n_embd], 0, np.ones(n_embd, dtype=np.float32).tobytes()),
        ("blk.0.ffn_gate.weight", [n_embd, n_ff], 34, tq1(n_ff, n_embd)),
        ("blk.0.ffn_up.weight", [n_embd, n_ff], 34, tq1(n_ff, n_embd)),
        ("blk.0.ffn_down.weight", [n_ff, n_embd], 34, tq1(n_embd, n_ff)),
        # Layer 1: full attention
        ("blk.1.attn_norm.weight", [n_embd], 0, np.ones(n_embd, dtype=np.float32).tobytes()),
        ("blk.1.attn_q.weight", [n_embd, n_head * head_dim * 2], 34, tq1(n_head * head_dim * 2, n_embd)),
        ("blk.1.attn_k.weight", [n_embd, n_head_kv * head_dim], 34, tq1(n_head_kv * head_dim, n_embd)),
        ("blk.1.attn_v.weight", [n_embd, n_head_kv * head_dim], 34, tq1(n_head_kv * head_dim, n_embd)),
        ("blk.1.attn_q_norm.weight", [head_dim], 0, np.ones(head_dim, dtype=np.float32).tobytes()),
        ("blk.1.attn_k_norm.weight", [head_dim], 0, np.ones(head_dim, dtype=np.float32).tobytes()),
        ("blk.1.attn_output.weight", [n_head * head_dim, n_embd], 34, tq1(n_embd, n_head * head_dim)),
        ("blk.1.post_attention_norm.weight", [n_embd], 0, np.ones(n_embd, dtype=np.float32).tobytes()),
        ("blk.1.ffn_gate.weight", [n_embd, n_ff], 34, tq1(n_ff, n_embd)),
        ("blk.1.ffn_up.weight", [n_embd, n_ff], 34, tq1(n_ff, n_embd)),
        ("blk.1.ffn_down.weight", [n_ff, n_embd], 34, tq1(n_embd, n_ff)),
    ]
    _write_minimal_gguf(path, meta, tensors)


class DequantizersTest(unittest.TestCase):
    def test_tq1_0_matches_scalar_reference(self):
        rng = np.random.default_rng(1)
        trits = rng.choice([-1, 0, 1], size=(5, 256)).astype(np.int8)
        scales = np.array([0.25, -0.5, 0.0, 1.125, 0.0625], dtype=np.float16)
        raw = _pack_tq1_0_matrix(trits, scales)
        got = LR.dequantize_tq1_0(np.frombuffer(raw, dtype=np.uint8))
        want = _scalar_dequant_tq1_0(raw)
        np.testing.assert_array_equal(got, want)
        expected = (trits.astype(np.float32) * scales.astype(np.float32)[:, None]).reshape(-1)
        np.testing.assert_array_equal(got, expected)

    def test_q2_k_matches_scalar_reference(self):
        rng = np.random.default_rng(2)
        blocks = bytearray()
        for _ in range(4):
            scales = rng.integers(0, 256, size=16, dtype=np.uint8).tobytes()
            qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
            dm = rng.uniform(-1.0, 1.0, size=2).astype(np.float16).tobytes()
            blocks.extend(scales + qs + dm)
        raw = bytes(blocks)
        got = LR.dequantize_q2_k(np.frombuffer(raw, dtype=np.uint8))
        want = _scalar_dequant_q2_k(raw)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)

    def test_q3_k_matches_scalar_reference(self):
        rng = np.random.default_rng(3)
        blocks = bytearray()
        for _ in range(4):
            hm = rng.integers(0, 256, size=32, dtype=np.uint8).tobytes()
            qs = rng.integers(0, 256, size=64, dtype=np.uint8).tobytes()
            sc = rng.integers(0, 256, size=12, dtype=np.uint8).tobytes()
            d = rng.uniform(-0.5, 0.5, size=1).astype(np.float16).tobytes()
            blocks.extend(hm + qs + sc + d)
        raw = bytes(blocks)
        got = LR.dequantize_q3_k(np.frombuffer(raw, dtype=np.uint8))
        want = _scalar_dequant_q3_k(raw)
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-6)


class HadamardTest(unittest.TestCase):
    def test_fwht_matches_sylvester_matrix_and_is_involutory(self):
        rng = np.random.default_rng(4)
        h = LR.sylvester_hadamard_matrix(64)
        np.testing.assert_allclose(h @ h, np.eye(64, dtype=np.float32), atol=1e-5)
        np.testing.assert_array_equal(h, h.T)
        x = rng.standard_normal((3, 128)).astype(np.float32)
        y_fwht = LR.fwht_normalized(x, 64)
        y_mat = (x.reshape(6, 64) @ h).reshape(3, 128)
        np.testing.assert_allclose(y_fwht, y_mat, atol=1e-5)

    def test_explicit_post_and_gdn_v_grouped_identity(self):
        """Verify W @ P(x) == (W @ H @ D) @ (D @ (H @ P(x)))."""
        rng = np.random.default_rng(5)
        width = 192  # hd=16, nk=4, rep=3 -> 12 heads * 16 = 192
        block_size = 64
        signs = rng.choice([-1, 1], size=width).astype(np.int32)
        plan = LR.HadamardPlan.from_metadata({
            "prism.hadamard.version": 1,
            "prism.hadamard.block_size": block_size,
            "prism.hadamard.transform": "normalized-sylvester-walsh-hadamard",
            "prism.hadamard.axis": "input-last-dimension",
            "prism.hadamard.sign_mode": "explicit-post",
            "prism.hadamard.weight_names": ["blk.0.ssm_out.weight"],
            "prism.hadamard.sign_widths": [width],
            "prism.hadamard.sign_values": signs.tolist(),
            "prism.hadamard.gdn_v_grouped": True,
        })
        x = rng.standard_normal((4, width)).astype(np.float32)
        w = rng.standard_normal((32, width)).astype(np.float32)

        # Grouped input P(x): tiled (T, rep=3, nk=4, hd=16) -> grouped (T, nk=4, rep=3, hd=16)
        x_grouped = x.reshape(4, 3, 4, 16).transpose(0, 2, 1, 3).reshape(4, width)
        expected = x_grouped @ w.T

        # Folded weight W_f = W @ H @ D (row-wise blockwise H then post-signs)
        h = LR.sylvester_hadamard_matrix(block_size)
        w_f = (w.reshape(32 * (width // block_size), block_size) @ h).reshape(32, width) * signs.astype(np.float32)

        x_rot = plan.transform_input(x, "blk.0.ssm_out.weight", ssm_n_v_heads=12, ssm_n_k_heads=4)
        actual = x_rot @ w_f.T
        np.testing.assert_allclose(actual, expected, atol=1e-4)


class EndToEndReferenceAndParityTest(unittest.TestCase):
    def test_tiny_qwen35_forward_dump_and_parity_harness(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = pathlib.Path(tmp)
            model = tdir / "tiny-qwen35.gguf"
            _build_tiny_qwen35_gguf(model)

            dump_dir = tdir / "ref_dump"
            rc = LR.main([
                "--model", str(model),
                "--out-dir", str(dump_dir),
                "--tokens", "1,5,12,7",
                "--quiet",
            ])
            self.assertEqual(rc, 0)
            manifest = json.loads((dump_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], LR.DUMP_FORMAT)
            self.assertEqual(manifest["architecture"], "qwen35")
            self.assertEqual(manifest["n_layers"], 2)
            self.assertEqual(manifest["n_vocab"], 64)
            p = manifest["prompts"][0]
            self.assertEqual(p["token_ids"], [1, 5, 12, 7])
            logits = np.load(dump_dir / p["logits_file"])
            self.assertEqual(logits.shape, (64,))
            self.assertTrue(np.all(np.isfinite(logits)))
            with np.load(dump_dir / p["hidden_states_file"]) as hidden:
                self.assertEqual(set(hidden.files), {"embd", "blk.0.out", "blk.1.out", "final_norm"})
                for k in hidden.files:
                    self.assertEqual(hidden[k].shape, (256,))
                    self.assertTrue(np.all(np.isfinite(hidden[k])))

            # Identical dump passes parity with zero KL and zero hidden diff
            report_path = tdir / "report.json"
            rc_ok = LP.main([
                "--reference", str(dump_dir),
                "--candidate", str(dump_dir),
                "--max-kl", "1e-6",
                "--hidden-rel-l2-tol", "1e-6",
                "--json-out", str(report_path),
            ])
            self.assertEqual(rc_ok, 0)
            rep = json.loads(report_path.read_text(encoding="utf-8"))
            self.assertTrue(rep["passed"])
            self.assertAlmostEqual(rep["prompts"][0]["kl_ref_cand"], 0.0, places=7)
            self.assertEqual(rep["prompts"][0]["hidden"]["n_compared"], 4)

            # Perturbed logits fail KL threshold
            bad_dir = tdir / "bad_dump" / "custom"
            bad_dir.mkdir(parents=True)
            (-logits).astype(np.float32).tofile(bad_dir / "last_logits.f32")
            rc_bad = LP.main([
                "--reference", str(dump_dir),
                "--candidate", str(tdir / "bad_dump"),
                "--max-kl", "1e-4",
            ])
            self.assertEqual(rc_bad, 1)

            # Fake native engine exercising TINTERO_QWEN4_DUMP_LOGITS + generated: output
            fake_engine = tdir / "fake_tintero.py"
            fake_engine.write_text(
                f"#!{sys.executable}\n"
                "import os, pathlib, numpy as np\n"
                f"logits = np.load({str(dump_dir / p['logits_file'])!r})\n"
                "out = os.environ.get('TINTERO_QWEN4_DUMP_LOGITS')\n"
                "if out:\n"
                "    logits.astype(np.float32).tofile(out)\n"
                "print(f'generated: {int(np.argmax(logits))}')\n",
                encoding="utf-8",
            )
            fake_engine.chmod(0o755)
            rc_eng = LP.main([
                "--reference", str(dump_dir),
                "--engine", str(fake_engine),
                "--model", str(model),
                "--max-kl", "1e-6",
            ])
            self.assertEqual(rc_eng, 0)

    def test_committed_loyal_fixture_schema_and_parity_cli(self):
        fixture_path = ROOT / "tests" / "loyal_reference_fixture.json"
        data = json.loads(fixture_path.read_text(encoding="utf-8"))
        self.assertEqual(data["format"], LR.DUMP_FORMAT)
        self.assertEqual(data["architecture"], "qwen35")
        self.assertEqual(data["model_bytes"], 6163839520)
        self.assertEqual(
            data["model_sha256"],
            "fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079",
        )
        prompts = data["prompts"]
        self.assertGreaterEqual(len(prompts), 5)
        names = {p["name"] for p in prompts}
        self.assertIn("tool_call", names)
        for p in prompts:
            c = p["llama_cpp_contrast"]
            self.assertTrue(c["top1_match"], p["name"])
            self.assertEqual(c["top5_overlap"], 5, p["name"])
            self.assertLess(c["kl_oracle_to_llama"], 1e-3, p["name"])

        with tempfile.TemporaryDirectory() as tmp:
            fake_engine = pathlib.Path(tmp) / "fake_loyal.py"
            by_tokens = {",".join(map(str, p["token_ids"])): p["top1_id"] for p in prompts}
            fake_engine.write_text(
                f"#!{sys.executable}\n"
                "import sys\n"
                f"TABLE = {by_tokens!r}\n"
                "toks = sys.argv[sys.argv.index('--tokens') + 1]\n"
                "print(f'generated: {TABLE[toks]}')\n",
                encoding="utf-8",
            )
            fake_engine.chmod(0o755)
            rc = LP.main([
                "--fixture", str(fixture_path),
                "--engine", str(fake_engine),
                "--model", str(fixture_path),
            ])
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
