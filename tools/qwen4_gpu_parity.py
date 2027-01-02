#!/usr/bin/env python3
"""Compare the GPU-resident Qwen4 engine with the FP32 host reference on a small synthetic model.

Builds a qwen4exp GGUF of a few megabytes that covers every supported weight format, merged
and separate projections, PLE, recurrent and attention layers with sparse selection, fused
and separate experts, and a three-shard copy. Runs the engine given as the only argument with
FP32 kernels, tensor cores and a small expert cache, each with and without the decode
graph, and checks the greedy tokens against TINTERO_QWEN4_CPU_REF=1. Then checks that
TINTERO_QWEN4_PREFIX=1 gives the logits and tokens of a cold prefill.

The synthetic model cannot read images. --vision-model runs only the image check of the
prefix checkpoints, on the real 35B-A3B GGUF with random image embeddings.
--projection checks request toggling with synthetic directions. It uses a synthetic
model and DFlash2 head, or GENI with fixture embeddings if --vision-model is set.
"""
import argparse
import math
import os
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

# GGUF metadata value types
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_INT64 = 10
GGUF_TYPE_UINT64 = 11

# GGML tensor types
GGML_F32 = 0
GGML_F16 = 1
GGML_Q5_0 = 6
GGML_Q8_0 = 8
GGML_Q2_K = 10
GGML_Q3_K = 11
GGML_Q4_K = 12
GGML_Q5_K = 13
GGML_Q6_K = 14
GGML_IQ2_XXS = 16
GGML_IQ2_XS = 17
GGML_IQ3_XXS = 18
GGML_IQ4_NL = 20
GGML_IQ3_S = 21
GGML_IQ2_S = 22
GGML_IQ4_XS = 23
GGML_IQ1_M = 29
GGML_BF16 = 30

# Low-bit IQ formats that GSQ-RCO GGUFs mix into the experts: block bytes and the FP16 d range that gives weights
# of the size of the other formats here (their grids and scales differ).
LOWBIT_IQ = {GGML_IQ2_XXS: (66, 0.0004, 0.0015), GGML_IQ2_XS: (74, 0.0004, 0.0015),
             GGML_IQ2_S: (82, 0.0004, 0.0015), GGML_IQ3_S: (110, 0.00005, 0.0002)}

ALIGN = 32


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        out += struct.pack("<I", val)
    elif vtype == GGUF_TYPE_INT32:
        out += struct.pack("<i", val)
    elif vtype == GGUF_TYPE_FLOAT32:
        out += struct.pack("<f", val)
    elif vtype == GGUF_TYPE_BOOL:
        out += struct.pack("<?", bool(val))
    elif vtype == GGUF_TYPE_STRING:
        out += pack_str(val)
    elif vtype == GGUF_TYPE_INT64:
        out += struct.pack("<q", val)
    elif vtype == GGUF_TYPE_UINT64:
        out += struct.pack("<Q", val)
    elif vtype == GGUF_TYPE_ARRAY:
        elem_type, items = val
        out += struct.pack("<IQ", elem_type, len(items))
        for item in items:
            if elem_type == GGUF_TYPE_BOOL:
                out += struct.pack("<?", item)
            elif elem_type == GGUF_TYPE_INT64:
                out += struct.pack("<q", item)
            elif elem_type == GGUF_TYPE_INT32:
                out += struct.pack("<i", item)
            elif elem_type == GGUF_TYPE_UINT64:
                out += struct.pack("<Q", item)
            elif elem_type == GGUF_TYPE_STRING:
                out += pack_str(item)
            else:
                raise ValueError(elem_type)
    else:
        raise ValueError(vtype)
    return out


def make_quant_bytes(rng: np.random.Generator, shape_ne: tuple, qtype: int, scale: float = 0.05) -> bytes:
    """Create valid deterministic quantized bytes with realistic small weights."""
    width = shape_ne[0]
    rows = 1
    for d in shape_ne[1:]:
        rows *= d

    if qtype == GGML_F32:
        arr = (rng.standard_normal((rows, width)) * scale).astype(np.float32)
        return arr.tobytes()
    if qtype == GGML_F16:
        arr = (rng.standard_normal((rows, width)) * scale).astype(np.float16)
        return arr.tobytes()
    if qtype == GGML_BF16:
        arr = (rng.standard_normal((rows, width)) * scale).astype(np.float32)
        u32 = arr.view(np.uint32)
        u16 = (u32 >> 16).astype(np.uint16)
        return u16.tobytes()
    if qtype == GGML_Q8_0:
        assert width % 32 == 0
        nb = rows * (width // 32)
        d = (rng.uniform(0.001, 0.004, size=nb) * (scale / 0.05)).astype(np.float16)
        qs = rng.integers(-60, 61, size=(nb, 32), dtype=np.int8)
        buf = bytearray(nb * 34)
        for i in range(nb):
            off = i * 34
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 34] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q5_0:
        assert width % 32 == 0
        nb = rows * (width // 32)
        d = (rng.uniform(0.002, 0.006, size=nb) * (scale / 0.05)).astype(np.float16)
        qh = rng.integers(0, 256, size=(nb, 4), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        buf = bytearray(nb * 22)
        for i in range(nb):
            off = i * 22
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 6] = qh[i].tobytes()
            buf[off + 6:off + 22] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_IQ4_NL:
        assert width % 32 == 0
        nb = rows * (width // 32)
        d = (rng.uniform(0.0004, 0.0012, size=nb) * (scale / 0.05)).astype(np.float16)
        qs = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        buf = bytearray(nb * 18)
        for i in range(nb):
            off = i * 18
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 18] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q4_K:
        assert width % 256 == 0
        nb = rows * (width // 256)
        d = (rng.uniform(0.0005, 0.002, size=nb) * (scale / 0.05)).astype(np.float16)
        dmin = (rng.uniform(0.0005, 0.002, size=nb) * (scale / 0.05)).astype(np.float16)
        sc = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        buf = bytearray(nb * 144)
        for i in range(nb):
            off = i * 144
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 4] = dmin[i].tobytes()
            buf[off + 4:off + 16] = sc[i].tobytes()
            buf[off + 16:off + 144] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q5_K:
        assert width % 256 == 0
        nb = rows * (width // 256)
        d = (rng.uniform(0.0003, 0.001, size=nb) * (scale / 0.05)).astype(np.float16)
        dmin = (rng.uniform(0.0003, 0.001, size=nb) * (scale / 0.05)).astype(np.float16)
        sc = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
        qh = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        buf = bytearray(nb * 176)
        for i in range(nb):
            off = i * 176
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 4] = dmin[i].tobytes()
            buf[off + 4:off + 16] = sc[i].tobytes()
            buf[off + 16:off + 48] = qh[i].tobytes()
            buf[off + 48:off + 176] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q2_K:
        assert width % 256 == 0
        nb = rows * (width // 256)
        sc = rng.integers(0, 256, size=(nb, 16), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
        d = (rng.uniform(0.0005, 0.002, size=nb) * (scale / 0.05)).astype(np.float16)
        dmin = (rng.uniform(0.0005, 0.002, size=nb) * (scale / 0.05)).astype(np.float16)
        buf = bytearray(nb * 84)
        for i in range(nb):
            off = i * 84
            buf[off:off + 16] = sc[i].tobytes()
            buf[off + 16:off + 80] = qs[i].tobytes()
            buf[off + 80:off + 82] = d[i].tobytes()
            buf[off + 82:off + 84] = dmin[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q3_K:
        assert width % 256 == 0
        nb = rows * (width // 256)
        hm = rng.integers(0, 256, size=(nb, 32), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
        sc = rng.integers(0, 256, size=(nb, 12), dtype=np.uint8)
        d = (rng.uniform(0.0004, 0.0015, size=nb) * (scale / 0.05)).astype(np.float16)
        buf = bytearray(nb * 110)
        for i in range(nb):
            off = i * 110
            buf[off:off + 32] = hm[i].tobytes()
            buf[off + 32:off + 96] = qs[i].tobytes()
            buf[off + 96:off + 108] = sc[i].tobytes()
            buf[off + 108:off + 110] = d[i].tobytes()
        return bytes(buf)
    if qtype in LOWBIT_IQ:
        assert width % 256 == 0
        nb = rows * (width // 256)
        bb, lo, hi = LOWBIT_IQ[qtype]
        blocks = rng.integers(0, 256, size=(nb, bb), dtype=np.uint8)
        d = (rng.uniform(lo, hi, size=nb) * (scale / 0.05)).astype(np.float16)
        blocks[:, 0:2] = d.view(np.uint8).reshape(nb, 2)
        return blocks.tobytes()
    if qtype == GGML_IQ1_M:
        # No d field: its FP16 bits are the top nibbles of the four u16 scale words at bytes 48..55.
        assert width % 256 == 0
        nb = rows * (width // 256)
        blocks = rng.integers(0, 256, size=(nb, 56), dtype=np.uint8)
        d = (rng.uniform(0.002, 0.006, size=nb) * (scale / 0.05)).astype(np.float16).view(np.uint16)
        sc = blocks[:, 48:56].copy().view(np.uint16) & np.uint16(0x0FFF)
        for k in range(4):
            sc[:, k] |= ((d >> np.uint16(4 * k)) & np.uint16(15)) << np.uint16(12)
        blocks[:, 48:56] = sc.view(np.uint8)
        return blocks.tobytes()
    if qtype == GGML_IQ3_XXS:
        assert width % 256 == 0
        nb = rows * (width // 256)
        d = (rng.uniform(0.0004, 0.0015, size=nb) * (scale / 0.05)).astype(np.float16)
        qs = rng.integers(0, 256, size=(nb, 96), dtype=np.uint8)
        buf = bytearray(nb * 98)
        for i in range(nb):
            off = i * 98
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 98] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_IQ4_XS:
        assert width % 256 == 0
        nb = rows * (width // 256)
        d = (rng.uniform(0.0002, 0.0008, size=nb) * (scale / 0.05)).astype(np.float16)
        sh = rng.integers(0, 65536, size=nb, dtype=np.uint16)
        sl = rng.integers(0, 256, size=(nb, 4), dtype=np.uint8)
        qs = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        buf = bytearray(nb * 136)
        for i in range(nb):
            off = i * 136
            buf[off:off + 2] = d[i].tobytes()
            buf[off + 2:off + 4] = sh[i].tobytes()
            buf[off + 4:off + 8] = sl[i].tobytes()
            buf[off + 8:off + 136] = qs[i].tobytes()
        return bytes(buf)
    if qtype == GGML_Q6_K:
        assert width % 256 == 0
        nb = rows * (width // 256)
        ql = rng.integers(0, 256, size=(nb, 128), dtype=np.uint8)
        qh = rng.integers(0, 256, size=(nb, 64), dtype=np.uint8)
        sc = rng.integers(-16, 17, size=(nb, 16), dtype=np.int8)
        d = (rng.uniform(0.0005, 0.002, size=nb) * (scale / 0.05)).astype(np.float16)
        buf = bytearray(nb * 210)
        for i in range(nb):
            off = i * 210
            buf[off:off + 128] = ql[i].tobytes()
            buf[off + 128:off + 192] = qh[i].tobytes()
            buf[off + 192:off + 208] = sc[i].tobytes()
            buf[off + 208:off + 210] = d[i].tobytes()
        return bytes(buf)
    raise ValueError(f"unsupported qtype {qtype}")


def write_gguf(path: Path, kvs: list, tensors: list):
    """tensors: list of (name, shape_ne, qtype, data_bytes)."""
    header = struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    kv_blob = b"".join(pack_kv(k, t, v) for k, t, v in kvs)
    t_infos = bytearray()
    offsets = []
    cur = 0
    for name, shape_ne, qtype, data in tensors:
        rem = cur % ALIGN
        if rem:
            cur += ALIGN - rem
        offsets.append(cur)
        t_infos += pack_str(name)
        t_infos += struct.pack("<I", len(shape_ne))
        for d in shape_ne:
            t_infos += struct.pack("<Q", d)
        t_infos += struct.pack("<IQ", qtype, cur)
        cur += len(data)
    prefix = header + kv_blob + bytes(t_infos)
    pad = (ALIGN - (len(prefix) % ALIGN)) % ALIGN
    with path.open("wb") as f:
        f.write(prefix)
        f.write(b"\x00" * pad)
        pos = 0
        for (_, _, _, data), off in zip(tensors, offsets):
            if off > pos:
                f.write(b"\x00" * (off - pos))
                pos = off
            f.write(data)
            pos += len(data)


def build_mini_qwen4(tmpdir: Path, extra_quants: bool = False, *, width: int = 256, transform_tensors=None, with_ple=True,
                     low_bit: bool = False, attn_heads: int = 4, idx_top_k: int = 16, vocab: int = 128,
                     n_experts: int = 16, attn_head_dim: int = 256, ff_dim: int = 256, k_used: int = 4,
                     ssm_val_heads: int = 4, rank: int = 64, ctx_len: int = 512, sh_ff_dim: int = 256,
                     merged_recurrent: bool = False):
    rng = np.random.default_rng(42)

    streams = 4
    ch = width * streams
    n_layers = 4

    # Recurrent (GatedDeltaNet) - dim=128 to exercise the float4 fast path!
    ssm_dim = 128
    ssm_key_heads = 2
    ssm_kw = ssm_key_heads * ssm_dim   # 256
    ssm_vw = ssm_val_heads * ssm_dim
    ssm_ch = 2 * ssm_kw + ssm_vw
    ssm_taps = 4

    # Attention + QSA (layer 3). The default 256 matches the Qwen4 GQA layout.
    attn_kv_heads = 2
    rope_dim = 64
    pool_size = 4
    idx_heads = 4
    idx_dim = 128

    # PLE (layer 1)
    ple_kernel = 4
    ple_ngram = 3
    ple_heads_per_ngram = 4
    ple_n_heads = (ple_ngram - 1) * ple_heads_per_ngram  # 8
    ple_head_dim = width // ple_n_heads
    ple_vocab_per_head = 64
    ple_total_rows = ple_n_heads * ple_vocab_per_head    # 512
    ple_multipliers = [1000003, 2000003, 3000017]
    ple_offsets = [h * ple_vocab_per_head for h in range(ple_n_heads)]
    ple_vocab_sizes = [ple_vocab_per_head] * ple_n_heads

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
        ("qwen4exp.block_count", GGUF_TYPE_UINT32, n_layers),
        ("qwen4exp.context_length", GGUF_TYPE_UINT32, ctx_len),
        ("qwen4exp.embedding_length", GGUF_TYPE_UINT32, width),
        ("qwen4exp.hyper_connection.count", GGUF_TYPE_UINT32, streams),
        ("qwen4exp.hyper_connection.low_rank", GGUF_TYPE_UINT32, rank),
        ("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen4exp.attention.head_count", GGUF_TYPE_UINT32, attn_heads),
        ("qwen4exp.attention.head_count_kv", GGUF_TYPE_UINT32, attn_kv_heads),
        ("qwen4exp.attention.key_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen4exp.attention.value_length", GGUF_TYPE_UINT32, attn_head_dim),
        ("qwen4exp.rope.dimension_count", GGUF_TYPE_UINT32, rope_dim),
        ("qwen4exp.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen4exp.rope.dimension_sections", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [11, 11, 10, 0])),
        ("qwen4exp.attention.compress_ratios", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [0, 0, 0, pool_size])),
        ("qwen4exp.attention.indexer.top_k", GGUF_TYPE_UINT32, idx_top_k),
        ("qwen4exp.attention.indexer.key_length", GGUF_TYPE_UINT32, idx_dim),
        ("qwen4exp.attention.indexer.head_count", GGUF_TYPE_UINT32, idx_heads),
        ("qwen4exp.ssm.state_size", GGUF_TYPE_UINT32, ssm_dim),
        ("qwen4exp.ssm.group_count", GGUF_TYPE_UINT32, ssm_key_heads),
        ("qwen4exp.ssm.time_step_rank", GGUF_TYPE_UINT32, ssm_val_heads),
        ("qwen4exp.ssm.inner_size", GGUF_TYPE_UINT32, ssm_vw),
        ("qwen4exp.ssm.conv_kernel", GGUF_TYPE_UINT32, ssm_taps),
        ("qwen4exp.expert_count", GGUF_TYPE_UINT32, n_experts),
        ("qwen4exp.expert_used_count", GGUF_TYPE_UINT32, k_used),
        ("qwen4exp.expert_feed_forward_length", GGUF_TYPE_UINT32, ff_dim),
        ("qwen4exp.expert_shared_feed_forward_length", GGUF_TYPE_UINT32, sh_ff_dim),
        ("qwen4exp.embedding_length_per_layer_input", GGUF_TYPE_UINT32, ple_head_dim),
        ("qwen4exp.ple.layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [1])),
        ("qwen4exp.ple.conv_kernel", GGUF_TYPE_UINT32, ple_kernel),
        ("qwen4exp.ple.ngram_size", GGUF_TYPE_UINT32, ple_ngram),
        ("qwen4exp.ple.heads_per_ngram", GGUF_TYPE_UINT32, ple_heads_per_ngram),
        ("qwen4exp.ple.layer_multipliers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT64, ple_multipliers)),
        ("qwen4exp.ple.head_offsets", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT64, ple_offsets)),
        ("qwen4exp.ple.head_vocab_sizes", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT64, ple_vocab_sizes)),
        ("qwen4exp.ple.eos_token_id", GGUF_TYPE_UINT32, 127),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 127),
    ]

    tensors = []

    def add(name, shape_ne, qtype, scale=0.05):
        tensors.append((name, shape_ne, qtype, make_quant_bytes(rng, shape_ne, qtype, scale)))

    def add_norm(name, n):
        arr = (1.0 + rng.standard_normal(n) * 0.1).astype(np.float32)
        tensors.append((name, (n,), GGML_F32, arr.tobytes()))

    add("token_embd.weight", (width, vocab), GGML_Q5_0, 0.1)
    add("output.weight", (width, vocab), GGML_Q6_K, 0.08)
    add_norm("output_hc_norm.weight", ch)
    add("output_hc_down.weight", (ch, rank), GGML_F16, 0.04)
    add("output_hc_up.weight", (rank, ch), GGML_BF16, 0.04)

    # PLE table (IQ4_NL, matching official ggml-org/Qwen4-35B-A3B-GGUF Q4_K_M!) + scale
    add("per_layer_token_embd.weight", (ple_head_dim, ple_total_rows), GGML_IQ4_NL, 0.08)
    tensors.append(("per_layer_token_embd.scale", (1,), GGML_F32, struct.pack("<f", 0.73)))

    for i in range(n_layers):
        p = f"blk.{i}."
        # Mixers: layer 1 uses separate down+inject, others use merged down_inject
        for sub, qt_d, qt_u in [("hc_attn", GGML_Q8_0, GGML_F16), ("hc_ffn", GGML_BF16, GGML_F32)]:
            add_norm(p + sub + "_norm.weight", ch)
            if i == 1:
                add(p + sub + "_down.weight", (ch, rank), qt_d, 0.04)
                add(p + sub + "_inject.weight", (ch, streams), GGML_F32, 0.04)
            else:
                add(p + sub + "_down_inject.weight", (ch, rank + streams), qt_d, 0.04)
            add(p + sub + "_up.weight", (rank, ch), qt_u, 0.04)

        if i == 1:
            add(p + "ple_key.weight", (width, ch), GGML_Q4_K, 0.04)
            add(p + "ple_value.weight", (width, width), GGML_Q5_K, 0.04)
            add_norm(p + "ple_norm_key.weight", ch)
            add_norm(p + "ple_norm_query.weight", ch)
            add_norm(p + "ple_norm_conv.weight", ch)
            add(p + "ple_conv1d.weight", (ple_kernel, ch), GGML_F32, 0.05)

        if (i + 1) % 4 != 0:
            # Recurrent layer
            if i == 1 and not merged_recurrent:
                add(p + "attn_qkv.weight", (width, ssm_ch), GGML_Q4_K, 0.04)
                add(p + "attn_gate.weight", (width, ssm_vw), GGML_Q5_K, 0.04)
                add(p + "ssm_beta.weight", (width, ssm_val_heads), GGML_F16, 0.04)
                add(p + "ssm_alpha.weight", (width, ssm_val_heads), GGML_BF16, 0.04)
            else:
                add(p + "attn_qkv_gate.weight", (width, ssm_ch + ssm_vw), GGML_Q4_K, 0.04)
                add(p + "ssm_beta_alpha.weight", (width, 2 * ssm_val_heads), GGML_F32, 0.04)
            add(p + "ssm_out.weight", (ssm_vw, width), GGML_Q6_K, 0.04)
            add(p + "ssm_dt.bias", (ssm_val_heads,), GGML_F32, 0.1)
            # ssm_a must be negative for decay exp(a * softplus(...)) in (0, 1)
            a_arr = (-rng.uniform(0.1, 0.8, size=ssm_val_heads)).astype(np.float32)
            tensors.append((p + "ssm_a", (ssm_val_heads,), GGML_F32, a_arr.tobytes()))
            add_norm(p + "ssm_norm.weight", ssm_dim)
            add(p + "ssm_conv1d.weight", (ssm_taps, ssm_ch), GGML_F32, 0.1)
        else:
            # Attention + QSA layer
            add(p + "attn_q.weight", (width, 2 * attn_heads * attn_head_dim), GGML_Q4_K, 0.04)
            add(p + "attn_k.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q5_K, 0.04)
            add(p + "attn_v.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q6_K, 0.04)
            add(p + "attn_output.weight", (attn_heads * attn_head_dim, width), GGML_Q4_K, 0.04)
            add_norm(p + "attn_q_norm.weight", attn_head_dim)
            add_norm(p + "attn_k_norm.weight", attn_head_dim)
            add(p + "indexer.k_proj.weight", (width, idx_dim), GGML_Q8_0, 0.05)
            add(p + "indexer.q_proj.weight", (width, idx_heads * idx_dim), GGML_Q8_0, 0.05)
            add_norm(p + "indexer.q_norm.weight", idx_dim)
            add_norm(p + "indexer.k_norm.weight", idx_dim)

        # MoE: layer 1 uses separate gate_exps + up_exps, others use fused gate_up_exps.
        # When extra_quants=True, mix Q2_K, Q3_K, IQ3_XXS and IQ4_XS across shared/routed experts.
        # When low_bit=True, the IQ2_XXS / IQ2_XS / IQ2_S / IQ3_S / IQ1_M formats of GSQ-RCO files, IQ1_M on layer 1's
        # separate gate and up experts as in ISTA's Qwen4 IQ3_XXS.
        add(p + "ffn_gate_inp.weight", (width, n_experts), GGML_F32, 0.2)
        if low_bit and i == 1:
            add(p + "ffn_gate_exps.weight", (width, ff_dim, n_experts), GGML_IQ1_M, 0.04)
            add(p + "ffn_up_exps.weight", (width, ff_dim, n_experts), GGML_IQ1_M, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_IQ3_S, 0.04)
        elif low_bit and i == 0:
            add(p + "ffn_gate_up_exps.weight", (width, 2 * ff_dim, n_experts), GGML_IQ2_S, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_IQ2_XXS, 0.04)
        elif low_bit and i == 2:
            add(p + "ffn_gate_up_exps.weight", (width, 2 * ff_dim, n_experts), GGML_IQ2_XS, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_IQ3_S, 0.04)
        elif i == 1:
            add(p + "ffn_gate_exps.weight", (width, ff_dim, n_experts), GGML_Q5_K, 0.04)
            add(p + "ffn_up_exps.weight", (width, ff_dim, n_experts), GGML_Q5_K, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_Q6_K, 0.04)
        elif extra_quants and i == 0:
            add(p + "ffn_gate_up_exps.weight", (width, 2 * ff_dim, n_experts), GGML_Q4_K, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_IQ3_XXS, 0.04)
        elif extra_quants and i == 2:
            add(p + "ffn_gate_up_exps.weight", (width, 2 * ff_dim, n_experts), GGML_IQ4_XS, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_Q3_K, 0.04)
        else:
            add(p + "ffn_gate_up_exps.weight", (width, 2 * ff_dim, n_experts), GGML_Q4_K, 0.04)
            add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_Q6_K, 0.04)
        add(p + "ffn_gate_shexp.weight", (width, sh_ff_dim),
            GGML_IQ1_M if (low_bit and i == 0) else GGML_Q2_K if (extra_quants and i == 0) else GGML_Q4_K, 0.04)
        add(p + "ffn_up_shexp.weight", (width, sh_ff_dim),
            GGML_IQ2_XS if (low_bit and i == 0) else GGML_Q3_K if (extra_quants and i == 0) else GGML_Q5_K, 0.04)
        add(p + "ffn_gate_inp_shexp.weight", (width, 1), GGML_F32, 0.1)
        add(p + "ffn_down_shexp.weight", (sh_ff_dim, width),
            GGML_IQ2_S if (low_bit and i == 2) else GGML_IQ4_XS if (extra_quants and i == 2) else GGML_Q6_K, 0.04)

    if not with_ple:
        kvs = [entry for entry in kvs if not entry[0].startswith("qwen4exp.ple.")]
        tensors = [entry for entry in tensors if not entry[0].startswith(("per_layer_token_embd.", "blk.1.ple_"))]
    if transform_tensors is not None:
        tensors = transform_tensors(tensors)
    kvs.extend([("tokenizer.ggml.model", GGUF_TYPE_STRING, "no_vocab"),
                ("qwen4exp.vocab_size", GGUF_TYPE_UINT32, vocab)])
    single_path = tmpdir / "mini-qwen4.gguf"
    # The single-file Q4_K_M records a boolean for each layer. Split weights can omit the array.
    flags = [(i + 1) % 4 != 0 for i in range(n_layers)]
    write_gguf(single_path, kvs + [("qwen4exp.attention.recurrent_layers", GGUF_TYPE_ARRAY,
                                    (GGUF_TYPE_BOOL, flags))], tensors)

    # Also write a 3-shard split GGUF mimicking ggml-org/Qwen4-35B-A3B-GGUF
    # Shard 1: metadata only (0 tensors) + split.count=3
    # Shard 2 & 3: split tensors
    mid = len(tensors) // 2
    s1 = tmpdir / "mini-qwen4-split-00001-of-00003.gguf"
    s2 = tmpdir / "mini-qwen4-split-00002-of-00003.gguf"
    s3 = tmpdir / "mini-qwen4-split-00003-of-00003.gguf"
    write_gguf(s1, kvs + [("split.count", GGUF_TYPE_UINT32, 3), ("split.no", GGUF_TYPE_UINT32, 0)], [])
    write_gguf(s2, [("split.count", GGUF_TYPE_UINT32, 3), ("split.no", GGUF_TYPE_UINT32, 1)], tensors[:mid])
    write_gguf(s3, [("split.count", GGUF_TYPE_UINT32, 3), ("split.no", GGUF_TYPE_UINT32, 2)], tensors[mid:])
    base_tensors = list(tensors)

    # An MTP head for the same model: one more sparse attention block and its own embedding,
    # projection and output matrices.
    tensors = []
    p = f"blk.{n_layers}."
    for sub in ("hc_attn", "hc_ffn"):
        add_norm(p + sub + "_norm.weight", ch)
        add(p + sub + "_down_inject.weight", (ch, rank + streams), GGML_Q8_0, 0.04)
        add(p + sub + "_up.weight", (rank, ch), GGML_Q8_0, 0.04)
    add(p + "attn_q.weight", (width, 2 * attn_heads * attn_head_dim), GGML_Q8_0, 0.04)
    add(p + "attn_k.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q8_0, 0.04)
    add(p + "attn_v.weight", (width, attn_kv_heads * attn_head_dim), GGML_Q8_0, 0.04)
    add(p + "attn_output.weight", (attn_heads * attn_head_dim, width), GGML_Q8_0, 0.04)
    add_norm(p + "attn_q_norm.weight", attn_head_dim)
    add_norm(p + "attn_k_norm.weight", attn_head_dim)
    add(p + "indexer.k_proj.weight", (width, idx_dim), GGML_BF16, 0.05)
    add(p + "indexer.q_proj.weight", (width, idx_heads * idx_dim), GGML_BF16, 0.05)
    add_norm(p + "indexer.q_norm.weight", idx_dim)
    add_norm(p + "indexer.k_norm.weight", idx_dim)
    add(p + "ffn_gate_inp.weight", (width, n_experts), GGML_F32, 0.2)
    add(p + "ffn_gate_exps.weight", (width, ff_dim, n_experts), GGML_Q8_0, 0.04)
    add(p + "ffn_up_exps.weight", (width, ff_dim, n_experts), GGML_Q8_0, 0.04)
    add(p + "ffn_down_exps.weight", (ff_dim, width, n_experts), GGML_Q8_0, 0.04)
    add(p + "ffn_gate_shexp.weight", (width, sh_ff_dim), GGML_Q8_0, 0.04)
    add(p + "ffn_up_shexp.weight", (width, sh_ff_dim), GGML_Q8_0, 0.04)
    add(p + "ffn_gate_inp_shexp.weight", (width, 1), GGML_F32, 0.1)
    add(p + "ffn_down_shexp.weight", (sh_ff_dim, width), GGML_Q8_0, 0.04)
    add(p + "nextn.eh_proj.weight", (2 * width, width), GGML_Q8_0, 0.04)
    add_norm(p + "nextn.enorm.weight", width)
    add_norm(p + "nextn.hnorm.weight", ch)
    add_norm(p + "nextn.hc_head_norm.weight", ch)
    add(p + "nextn.hc_head_down.weight", (ch, rank), GGML_Q8_0, 0.04)
    add(p + "nextn.hc_head_up.weight", (rank, ch), GGML_Q8_0, 0.04)
    add("token_embd.weight", (width, vocab), GGML_Q8_0, 0.1)
    add("output.weight", (width, vocab), GGML_Q8_0, 0.08)
    draft_path = tmpdir / "mini-qwen4-mtp.gguf"
    write_gguf(draft_path, kvs, tensors)

    emb_kvs = []
    for k, vt, v in kvs:
        if k == "qwen4exp.block_count":
            v = n_layers + 1
        elif k == "qwen4exp.attention.compress_ratios":
            v = (v[0], [*v[1], pool_size])
        emb_kvs.append((k, vt, v))
    emb_kvs.extend([
        ("qwen4exp.nextn_predict_layers", GGUF_TYPE_UINT32, 1),
        ("qwen4exp.attention.recurrent_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_BOOL, [*flags, False])),
    ])
    write_gguf(tmpdir / "mini-qwen4-emb-mtp.gguf", emb_kvs,
               base_tensors + [t for t in tensors if t[0].startswith("blk.")])

    return single_path, s1, draft_path


def build_mini_dflash2(tmpdir: Path, *, width: int = 256, block_size: int = 8,
                       filename: str = "mini_qwen4_dflash2.gguf"):
    """Build a synthetic DFlash2 GGUF matching build_mini_qwen4."""
    rng = np.random.default_rng(1337)
    vocab = 128
    n_layers = 2
    heads = 4
    kv_heads = 2
    head_dim = 64
    qdim = heads * head_dim
    kvdim = kv_heads * head_dim
    ff = 512
    conv_k = 2
    conv_g = 16
    dyn_dim = 2 * conv_k * (width // conv_g)
    sel_rank = 64
    sel_topk = 16
    target_layers = [1, 3]
    window = 32
    mask_id = 126

    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "dflash"),
        ("dflash.block_count", GGUF_TYPE_UINT32, n_layers),
        ("dflash.block_size", GGUF_TYPE_UINT32, block_size),
        ("dflash.embedding_length", GGUF_TYPE_UINT32, width),
        ("dflash.feed_forward_length", GGUF_TYPE_UINT32, ff),
        ("dflash.attention.head_count", GGUF_TYPE_UINT32, heads),
        ("dflash.attention.head_count_kv", GGUF_TYPE_UINT32, kv_heads),
        ("dflash.attention.key_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.value_length", GGUF_TYPE_UINT32, head_dim),
        ("dflash.attention.causal", GGUF_TYPE_BOOL, True),
        ("dflash.attention.sliding_window", GGUF_TYPE_UINT32, window),
        ("dflash.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("dflash.rope.dimension_count", GGUF_TYPE_UINT32, head_dim),
        ("dflash.rope.freq_base", GGUF_TYPE_FLOAT32, 1e7),
        ("dflash.conv_kernel_size", GGUF_TYPE_UINT32, conv_k),
        ("dflash.conv_group_size", GGUF_TYPE_UINT32, conv_g),
        ("dflash.selector_rank", GGUF_TYPE_UINT32, sel_rank),
        ("dflash.selector_top_k", GGUF_TYPE_UINT32, sel_topk),
        ("dflash.logit_scale", GGUF_TYPE_FLOAT32, 1.0),
        ("dflash.target_layers", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, target_layers)),
        ("tokenizer.ggml.mask_token_id", GGUF_TYPE_UINT32, mask_id),
    ]

    tensors = []
    def add(name, shape_ne, qtype, scale=0.05):
        tensors.append((name, shape_ne, qtype, make_quant_bytes(rng, shape_ne, qtype, scale)))

    add("fc.weight", (len(target_layers) * width, width), GGML_Q8_0, 0.05)
    add("enc.output_norm.weight", (width,), GGML_F32, 0.5)
    add("output_norm.weight", (width,), GGML_F32, 0.5)
    add("selector_hidden.weight", (width, sel_rank), GGML_Q8_0, 0.05)
    add("selector_predecessor.weight", (sel_rank, vocab), GGML_Q8_0, 0.05)
    add("selector_successor.weight", (sel_rank, vocab), GGML_Q8_0, 0.05)

    for il in range(n_layers):
        p = f"blk.{il}."
        add(p + "attn_norm.weight", (width,), GGML_F32, 0.5)
        add(p + "attn_conv_base", (width, conv_k, 2), GGML_F32, 0.2)
        add(p + "attn_conv_proj.weight", (width, dyn_dim), GGML_Q8_0, 0.05)
        add(p + "attn_q.weight", (width, qdim), GGML_Q8_0, 0.05)
        add(p + "attn_k.weight", (width, kvdim), GGML_Q8_0, 0.05)
        add(p + "attn_v.weight", (width, kvdim), GGML_Q8_0, 0.05)
        add(p + "attn_q_norm.weight", (head_dim,), GGML_F32, 0.5)
        add(p + "attn_k_norm.weight", (head_dim,), GGML_F32, 0.5)
        add(p + "attn_output.weight", (qdim, width), GGML_Q8_0, 0.05)
        add(p + "ffn_norm.weight", (width,), GGML_F32, 0.5)
        add(p + "ffn_conv_base", (width, conv_k, 2), GGML_F32, 0.2)
        add(p + "ffn_conv_proj.weight", (width, dyn_dim), GGML_Q8_0, 0.05)
        add(p + "ffn_gate.weight", (width, ff), GGML_Q8_0, 0.05)
        add(p + "ffn_up.weight", (width, ff), GGML_Q8_0, 0.05)
        add(p + "ffn_down.weight", (ff, width), GGML_Q8_0, 0.05)

    out_path = tmpdir / filename
    write_gguf(out_path, kvs, tensors)
    return out_path


def test_dflash2_block16_and_skip_mtp(engine: Path, single: Path, dflash16: Path, tmp: Path):
    """Verify DFlash2 block_size=16 (max_draft=15, M=16 verify) and embedded blk.N MTP VRAM skip."""
    ok = True
    for p_label, prompt, gen in (
        ("dense->sparse", [(i * 5 + 1) % 120 for i in range(12)], 24),
        ("sparse", [(i * 7 + 3) % 120 for i in range(36)], 20),
    ):
        cpu_ids, _, _, _ = run_engine(engine, single, prompt, gen, "cpu", tmp / f"df16_{p_label}_cpu.bin")
        for label, mode, env_extra in (
            ("resident", "gpu", {**NO_DENSE_Q8}),
            ("resident, no graph", "gpu_nograph", {**NO_DENSE_Q8}),
            ("Q8_0 KV", "gpu", {"TINTERO_QWEN4_KV_Q8": "1", **NO_DENSE_Q8}),
            ("expert cache", "gpu", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **NO_DENSE_Q8}),
            ("expert cache, eager graph", "gpu", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **EAGER_GRAPH, **NO_DENSE_Q8}),
        ):
            ids, _, _, err = run_engine(engine, single, prompt, gen, mode, tmp / "df16_gpu.bin", env_extra, dflash16)
            has_max15 = "block=16, max_draft=15" in err
            case_ok = (ids == cpu_ids) and has_max15
            print(f"[{'PASS' if case_ok else 'FAIL'}] DFlash2@16 {p_label} ({label}, gen={gen}): "
                  f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{gen} tokens, max_draft15={has_max15}")
            if not case_ok:
                print("  reference:", cpu_ids)
                print("  engine:   ", ids)
                print("  stderr:", err.strip())
                ok = False

    prompt = [(i * 5 + 1) % 120 for i in range(12)]
    gen = 24
    cpu_ids, _, _, _ = run_engine(engine, single, prompt, gen, "cpu", tmp / "df16_emb_cpu.bin")

    # Verify probabilistic sampling at full block 16 (n_draft=15) completes cleanly with valid tokens.
    csv = ",".join(map(str, prompt))
    _, rows = serve_requests(
        engine, single,
        [f"GEN 24 temperature=0.8 top_k=20 top_p=0.95 seed={42 + i} {csv}" for i in range(4)],
        tmp, {"TINTERO_QWEN4_DRAFT_N": "15"}, dflash16,
    )
    samp_ok = len(rows) == 4 and all(
        not r["error"]
        and 1 <= len(r["ids"]) <= 24
        and (len(r["ids"]) == 24 or r["ids"][-1] == 127)
        and all(0 <= t < 128 for t in r["ids"])
        for r in rows
    )
    print(f"[{'PASS' if samp_ok else 'FAIL'}] DFlash2@16 sampling (TINTERO_QWEN4_DRAFT_N=15, 4 runs, lens={[len(r['ids']) for r in rows]})")
    if not samp_ok:
        ok = False

    # Verify embedded MTP block (blk.4) is skipped from GPU upload when DFlash2 replaces it.
    emb_mtp = single.parent / "mini-qwen4-emb-mtp.gguf"
    ids_emb, _, _, err_emb = run_engine(engine, emb_mtp, prompt, gen, "gpu", tmp / "df16_emb.bin", {**NO_DENSE_Q8}, dflash16)
    skipped = ("embedded MTP skipped" in err_emb) and ("4/4 MoE expert layers GPU-resident" in err_emb)
    emb_ok = (ids_emb == cpu_ids) and skipped
    print(f"[{'PASS' if emb_ok else 'FAIL'}] DFlash2@16 skips embedded MTP block upload: "
          f"{sum(a == b for a, b in zip(cpu_ids, ids_emb))}/{gen} tokens, skipped={skipped}")
    if not emb_ok:
        print("  stderr:", err_emb.strip())
        ok = False
    return ok


def test_dflash2_sampling_distribution(engine: Path, model: Path, dflash_path: Path, tmp: Path):
    """Verify exact lossless speculative sampling vs target distribution after temp/top_k/top_p."""
    prompt = [1, 5, 17, 42, 99, 3, 11, 23]
    dump = tmp / "samp_logits.bin"
    _, logits0, _, _ = run_engine(engine, model, prompt, 1, "gpu", dump,
                                  {"TINTERO_QWEN4_TOP20": "0", "TINTERO_QWEN4_DENSE_Q8": "0"})

    temp, top_k, top_p = 1.0, 20, 0.95
    order0 = np.argsort(-logits0, kind="stable")[:top_k]
    w0 = np.exp((logits0[order0].astype(np.float64) - float(logits0[order0[0]])) / temp)
    w0 /= w0.sum()
    k0, m0 = 0, 0.0
    for wi in w0:
        k0 += 1
        m0 += wi
        if m0 >= top_p:
            break
    supp0 = set(int(order0[i]) for i in range(k0))

    n_trials = 600
    csv = ",".join(map(str, prompt))
    lines = [f"GEN 3 temperature={temp} top_p={top_p} top_k={top_k} seed={1000 + i} {csv}" for i in range(n_trials)]
    _, base_rows = serve_requests(engine, model, lines, tmp,
                                  {"TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_DENSE_Q8": "0"}, None)
    _, df_rows = serve_requests(engine, model, lines, tmp,
                                {"TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_DENSE_Q8": "0"}, dflash_path)

    counts_base, counts_df = {}, {}
    n_base, n_df = 0, 0
    for r in base_rows:
        if len(r["ids"]) >= 2:
            t1 = r["ids"][1]
            counts_base[t1] = counts_base.get(t1, 0) + 1
            n_base += 1
    for r in df_rows:
        if len(r["ids"]) >= 2:
            t1 = r["ids"][1]
            counts_df[t1] = counts_df.get(t1, 0) + 1
            n_df += 1
    keys = sorted(set(counts_base) | set(counts_df))
    tv = 0.5 * sum(abs(counts_base.get(k, 0) / max(1, n_base) - counts_df.get(k, 0) / max(1, n_df)) for k in keys)
    oob0 = sum(1 for r in df_rows if r["ids"][0] not in supp0)
    chi2, dof = 0.0, 0
    for k in keys:
        c1, c2 = counts_base.get(k, 0), counts_df.get(k, 0)
        if c1 + c2 >= 10:
            e1 = (c1 + c2) * n_base / (n_base + n_df)
            e2 = (c1 + c2) * n_df / (n_base + n_df)
            chi2 += ((c1 - e1) ** 2) / e1 + ((c2 - e2) ** 2) / e2
            dof += 1
    dof = max(1, dof - 1)
    z = (chi2 - dof) / math.sqrt(2.0 * dof)
    ok = (oob0 == 0) and (n_df > 0) and (tv < 0.14) and (z < 4.5)
    print(f"[{'PASS' if ok else 'FAIL'}] DFlash2 sampling distribution (n={n_trials}, n1={n_base}/{n_df}): TV={tv:.4f}, chi2={chi2:.1f}/dof={dof} (z={z:.2f}), oob0={oob0}")
    return ok


def run_engine(engine: Path, model: Path, prompt: list, gen: int, mode: str, dump_path: Path, settings=None, draft=None,
               *, lora=()):
    env = os.environ.copy()
    for name in ("TINTERO_QWEN4_FP32", "TINTERO_QWEN4_DENSE_Q8", "TINTERO_QWEN4_EXPERT_CACHE_MIB",
                 "TINTERO_QWEN4_PREFILL_CHUNK", "TINTERO_QWEN4_KV", "TINTERO_QWEN4_KV_Q8", "TINTERO_QWEN4_KV_Q4",
                 "TINTERO_QWEN4_ELASTIC", "TINTERO_QWEN4_HIT_OVERLAP", "TINTERO_QWEN4_MTP_STEPS",
                 "TINTERO_QWEN4_MTP_MIN_P", "TINTERO_QWEN4_SUFFIX_DRAFT", "TINTERO_QWEN4_SUFFIX_SNAPS",
                 "TINTERO_QWEN4_SUFFIX_MAX_EXTRA", "TINTERO_QWEN4_SUFFIX_MIN_PROMPT", "TINTERO_QWEN4_SUFFIX_FIRST",
                 "TINTERO_QWEN4_SUFFIX_STATE_ONLY", "TINTERO_QWEN4_HEAD_PROXY",
                 "TINTERO_QWEN4_HEAD_PROXY_BITS", "TINTERO_QWEN4_HEAD_PROXY_K", "TINTERO_QWEN4_DRAFT_PROXY",
                 "TINTERO_QWEN4_CACHE_GRAPH", "TINTERO_QWEN4_CACHE_GRAPH_AFTER", "TINTERO_QWEN4_NO_BYPASS",
                 "TINTERO_QWEN4_DRAFT_N", "TINTERO_QWEN4_VERIFY_DECODE_MATH"):
        env.pop(name, None)
    env.update({k: v for k, v in (settings or {}).items() if k not in (DRAFT, DFLASH, DFLASH16)})
    env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump_path)
    env.pop("TINTERO_QWEN4_CPU_REF", None)
    env.pop("TINTERO_QWEN4_NO_GRAPH", None)
    if mode == "cpu":
        env["TINTERO_QWEN4_CPU_REF"] = "1"
    elif mode == "gpu_nograph":
        env["TINTERO_QWEN4_NO_GRAPH"] = "1"
    cmd = [
        str(engine),
        "--model", str(model),
        "--tokens", ",".join(map(str, prompt)),
        "--gen", str(gen),
        "--max-context", "320",
    ]
    if draft and mode != "cpu":
        cmd += ["--draft", str(draft)]
    for arg in lora:
        cmd += ["--lora", str(arg)]
    res = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
    gen_line = [l for l in res.stdout.splitlines() if l.startswith("generated:")][0]
    ids = [int(x) for x in gen_line.split(":")[1].split()]
    logits = np.fromfile(dump_path, dtype=np.float32)
    return ids, logits, res.stdout, res.stderr


def test_two_gpu(engine: Path, tmp: Path):
    """The four layers include fused gate/up and separate projections. Cross pipelined tile and MMA boundaries."""
    model, _, _ = build_mini_qwen4(tmp)
    lines = ["GEN 12 temperature=0 " + ",".join(str((i * 7 + 3) % 120) for i in range(n))
             for n in (6, 137, 6)]
    base_settings = dict(TINTERO_QWEN4_NO_GRAPH="1", TINTERO_QWEN4_MTP="0",
                         TINTERO_QWEN4_EXPERT_PROFILE="0", TINTERO_QWEN4_PREFIX="0",
                         TINTERO_QWEN4_PREFILL_CHUNK="256", TINTERO_QWEN4_PREFILL_WINDOW="0",
                         TINTERO_QWEN4_ELASTIC="0", TINTERO_QWEN4_DOORBELL="0",
                         TINTERO_QWEN4_KEEP_BF16_KV_PROJ="1", TINTERO_QWEN4_KV="f16")
    # 3 MiB holds the one Q5_K gate/up layer. 4 MiB on the primary forces cache misses.
    # Tile 64 forces the 137-token prompt across three pipelined double-buffered tiles.
    # Use TINTERO_QWEN4_GPU1_COST=0 on the fixed-layer kernel parity cases so they always exercise
    # the remote path regardless of card speed or P2P, then check default cost-based no-regression.
    cases = (
        ("partial", 3, 0, 1, "1", "64", "0", "4"),
        ("all", 16, 0, 4, "1", "64", "0", "4"),
        ("host", 16, 1, 4, "1", "64", "0", "4"),
        ("mma-host", 16, 1, 4, "0", "64", "0", "4"),
        ("cost-resident", 16, 0, 0, "1", "64", "1", None),
    )
    references = {}
    for fp32 in ("1", "0"):
        ref_settings = dict(base_settings, TINTERO_QWEN4_FP32=fp32)
        control, ref_rows = serve_requests(engine, model, lines, tmp, ref_settings)
        if " gpus=1 " not in control:
            raise RuntimeError(f"expected a one-GPU control (FP32={fp32}), got {control}")
        references[fp32] = ref_rows
    for label, budget, host, layers, fp32, tile, cost_mode, cache_mib in cases:
        reference = references[fp32]
        profile = label in ("all", "mma-host")
        env = dict(base_settings, TINTERO_QWEN4_FP32=fp32, TINTERO_QWEN4_GPU1_MIB=str(budget),
                   TINTERO_QWEN4_GPU1_HOST=str(host), TINTERO_QWEN4_GPU1_TILE=tile,
                   TINTERO_QWEN4_GPU1_PROFILE=str(int(profile)),
                   TINTERO_QWEN4_GPU1_COST=cost_mode)
        if cache_mib is not None:
            env["TINTERO_QWEN4_EXPERT_CACHE_MIB"] = cache_mib
        info, rows = serve_requests(engine, model, lines, tmp, env, gpus=2)
        log = (tmp / "serve.err").read_text()
        ok = " gpus=2 " in info and log.count("Qwen4 GPU 1: layer ") == layers
        if layers > 0:
            ok &= bool(re.search(r"GPU 1: [1-9]\d* prompt and [1-9]\d* decode expert-layer rows", log))
            ok &= not host or "pinned host copies" in log
            for phase in ("prefill", "decode"):
                counts = re.search(rf"GPU 1: {phase} rows=(\d+) tiles=(\d+) bytes=(\d+)", log)
                # Each row transfers the hidden state twice plus four route IDs and weights.
                ok &= bool(counts and int(counts[2]) > 0 and int(counts[3]) == int(counts[1]) * 2 * (256 + 4) * 4)
                timing = re.search(rf"GPU 1: {phase} input_ms=([\d.]+) output_ms=([\d.]+) "
                                   r"compute_ms=([\d.]+) wait_ms=([\d.]+)", log)
                ok &= bool(timing) == profile
                if timing:
                    ok &= float(timing[3]) > 0 and all(np.isfinite(float(x)) for x in timing.groups())
        else:
            ok &= "keeping all routed expert layers on GPU 0" in log
        for i, (expected, actual) in enumerate(zip(reference, rows, strict=True), 1):
            a, b = (np.frombuffer(row["logits"], dtype=np.float32) for row in (expected, actual))
            valid = (a.size == b.size == 128 and np.isfinite(a).all() and np.isfinite(b).all())
            norm = np.linalg.norm(a) * np.linalg.norm(b) if valid else 0
            cos = float(np.dot(a, b) / norm) if norm > 0 else float("nan")
            same = (not actual["error"] and not expected["error"] and bool(actual["ids"]) and
                    actual["ids"] == expected["ids"])
            if not (same and cos > 0.999):
                ok = False
                print(f"  request {i}, cosine={cos:.7f}, logits={a.size}/{b.size}, "
                      f"errors={expected['error']!r}/{actual['error']!r}")
                print(f"  one GPU {expected['ids']}, two GPUs {actual['ids']}")
        print(f"[{'PASS' if ok else 'FAIL'}] two GPUs, {label}, {layers} remote expert layers")
        if not ok:
            print(info, log)
            return False
    return True


def test_cpu_miss(engine: Path, tmp: Path):
    # 128 experts allow both full and partial host pools above the 64-slot minimum.
    model, _, draft = build_mini_qwen4(tmp, n_experts=32)
    prompt = [1, 5, 17, 42, 99, 3]
    settings = {
        "TINTERO_QWEN4_EXPERT_CACHE_MIB": "6", "TINTERO_QWEN4_ELASTIC": "0",
        "TINTERO_QWEN4_CPU_MISS_CHECK": "1", "TINTERO_QWEN4_CPU_MISS_THREADS": "4",
        "TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_PROFILE": "1",
        "TINTERO_QWEN4_MTP_MIN_P": "0", "TINTERO_QWEN4_EXPERT_PROFILE": "0",
    }
    reference = None
    for name, enabled, preload, mib, head in (
        ("off", 0, 1, 32, draft), ("cold", 1, 0, 32, draft),
        ("full", 1, 1, 32, draft), ("partial", 1, 1, 10, draft),
        ("single-token with promotion", 1, 1, 10, None),
    ):
        settings.update(TINTERO_QWEN4_CPU_MISS=str(enabled), TINTERO_QWEN4_HOST_PRELOAD=str(preload),
                        TINTERO_QWEN4_HOST_CACHE_MIB=str(mib), TINTERO_QWEN4_CPU_MISS_PROMOTE="24" if head else "1")
        ids, _, _, log = run_engine(engine, model, prompt, 16, "gpu", tmp / "logits.bin", settings, head)
        if reference is None:
            reference = ids
        rows = re.search(r"host rows read back from the device: ([1-9]\d*) rows, .*max (\S+)", log)
        pool = re.search(r"pinned host expert pool: (\d+) of (\d+) experts", log)
        ok = ids == reference and len(ids) == 16 and bool(rows) == bool(enabled and preload)
        ok &= pool is not None and (pool[1] == pool[2]) == (mib == 32)
        if not head:
            ok &= bool(re.search(r", [1-9]\d* uploaded instead", log))
        ok &= f"qwen4 profile, prefill: {len(prompt)} tokens," in log and "qwen4 profile, decode:" in log
        if rows:
            ok &= float(rows[2]) == 0.0
        print(f"[{'PASS' if ok else 'FAIL'}] CPU miss {name}, {len(ids)} tokens, {rows[1] if rows else 0} host rows")
        if not ok:
            print(log)
            return False
    return True


def test_invalid_cache_limit(engine, model):
    key = "TINTERO_QWEN4_EXPERT_CACHE_MIB"
    env = dict(os.environ, TINTERO_QWEN4_CPU_REF="0")
    for value in ("0", "-1", "nan", "4invalid", "1e99"):
        env[key] = value
        result = subprocess.run([str(engine), "--model", str(model), "--max-context", "320", "--serve"],
                                input="", capture_output=True, text=True, env=env, timeout=30)
        if result.returncode <= 0 or key not in result.stderr or "READY" in result.stdout:
            print(f"[FAIL] invalid expert cache limit {value!r}", result.stderr)
            return False
    print("[PASS] invalid expert cache limits rejected before READY")
    return True


def test_ple_vram_cache_fallback(engine, model, tmp):
    """An explicit row-cache policy disables automatic PLE reads on every GPU."""
    key = "TINTERO_QWEN4_PLE_VRAM_CACHE_MIB"
    reference = None
    for budget, notices in (("0", 0), ("512", 1)):
        settings = {"TINTERO_QWEN4_PLE_ROW_CACHE": "0", key: budget}
        ids, logits, _, log = run_engine(engine, model, [1, 5, 17], 4, "gpu", tmp / "ple.bin", settings)
        result = ids, logits.tobytes()
        if len(ids) != 4 or not logits.size or log.count(f"{key} ignored") != notices:
            print("[FAIL] PLE VRAM cache fallback", log)
            return False
        if reference is not None and result != reference:
            print("[FAIL] ignored PLE VRAM cache request changed logits or tokens")
            return False
        reference = result
    print("[PASS] ignored PLE VRAM cache request preserves logits and tokens")
    return True


def test_serve_reset(engine: Path, model: Path, prompt1: list, prompt2: list, expected1: list, expected2: list):
    """Test two consecutive GEN calls over --serve (verifies reset() + CUDA Graph reuse!)."""
    env = os.environ.copy()
    env["TINTERO_QWEN4_DENSE_Q8"] = "0"
    proc = subprocess.Popen(
        [str(engine), "--model", str(model), "--max-context", "320", "--serve"],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env,
    )
    try:
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("engine exited before READY")
            if line.startswith("READY "):
                break

        def send_and_read(prompt, limit):
            csv = ",".join(map(str, prompt))
            proc.stdin.write(f"GEN {limit} temp=0 {csv}\n")
            proc.stdin.flush()
            toks = []
            while True:
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError("engine exited mid-GEN")
                if line.startswith("T "):
                    toks.append(int(line.split()[1]))
                elif line.startswith("DONE "):
                    return toks

        r1 = send_and_read(prompt1, len(expected1))
        r2 = send_and_read(prompt2, len(expected2))
        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
        proc.wait(timeout=10)
    finally:
        if proc.poll() is None:
            proc.kill()

    # In --serve mode eos=127 stops generation inclusively
    def trim_eos(seq):
        return seq[:seq.index(127) + 1] if 127 in seq else seq

    w1, w2 = trim_eos(expected1), trim_eos(expected2)
    ok = (r1 == w1 and r2 == w2)
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] serve_reset_graph_reuse: run1 {sum(a==b for a,b in zip(r1, w1))}/{len(w1)}, "
          f"run2 {sum(a==b for a,b in zip(r2, w2))}/{len(w2)}")
    if not ok:
        print("  got:", [r1, r2])
        print("  want:", [w1, w2])
    return ok


def serve_requests(engine, model, lines, tmp, settings=None, draft=None, *, gpus=1):
    """Send request lines to one --serve process. Returns its INFO line and, for each request,
    the generated tokens, the dumped prompt logits, the reused prompt tokens and any error."""
    dump, log = tmp / "serve.bin", tmp / "serve.err"
    env = os.environ.copy()
    for name in ("TINTERO_QWEN4_FP32", "TINTERO_QWEN4_DENSE_Q8", "TINTERO_QWEN4_EXPERT_CACHE_MIB",
                 "TINTERO_QWEN4_CPU_REF", "TINTERO_QWEN4_NO_GRAPH", "QWEN4_ABLATE_VEC"):
        env.pop(name, None)
    # A turn resumed from live state reuses more tokens than the saved checkpoints and rounds
    # differently from a cold prefill. The callers count reused tokens and compare logits
    # exactly, so they check the checkpoints alone unless they ask for live turns.
    env.setdefault("TINTERO_QWEN4_PREFIX_TURN", "0")
    env.update(settings or {})
    env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump)
    cmd = [str(engine), "--model", str(model), "--max-context", "512", "--serve"]
    if gpus != 1:
        cmd += ["--gpus", str(gpus)]
    if draft:
        cmd += ["--draft", str(draft)]
    rows = []
    with open(log, "w") as err, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 stderr=err, text=True, env=env) as proc:
        def stopped(when):
            return RuntimeError(f"engine exited {when}: {log.read_text()[-2000:]}")
        try:
            info = ""
            for line in proc.stdout:
                if line.startswith("INFO "):
                    info = line.strip()
                elif line.startswith("READY "):
                    break
            else:
                raise stopped("before READY")
            seen = 0
            for request in lines:
                dump.unlink(missing_ok=True)
                proc.stdin.write(request + "\n")
                proc.stdin.flush()
                ids, error = [], None
                for line in proc.stdout:
                    if line.startswith("T "):
                        ids.append(int(line.split()[1]))
                    elif line.startswith("ERR "):
                        error = line[4:].strip()
                    elif line.startswith("DONE "):
                        logits = dump.read_bytes() if dump.exists() else b""
                        done = line.split()
                        err.flush()
                        text = log.read_text()
                        rows.append({"ids": ids, "logits": logits, "reused": int(done[8]), "error": error,
                                     "drafted": int(done[7]),
                                     "drafts": [l for l in text[seen:].splitlines() if l.startswith("qwen4 draft:")]})
                        seen = len(text)
                        break
                else:
                    raise stopped("during a request")
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
    return info, rows


def request_line(prompt, image=None, ablate=None):
    """A seeded sampling request for eight tokens, with the image embeddings of a GENI request."""
    command = "GENI" if image else "GEN"
    projection = "" if ablate is None else f" ablate={int(ablate)}"
    path = f" {image}" if image else ""
    return f"{command} 8 temperature=1 top_k=20 top_p=.95 seed=1729 penalty_freq=.1{projection}{path} " + \
        ",".join(map(str, prompt))


def compare_prefix(label, steps, cold, warm):
    """steps: (name, tokens the checkpoint should reuse, whether the engine should refuse)."""
    ok = True
    for (name, reuse, refused), c, w in zip(steps, cold, warm):
        problems = []
        if bool(c["error"]) != refused or bool(w["error"]) != refused:
            problems.append(f"errors {c['error']!r} and {w['error']!r}")
        if c["ids"] != w["ids"]:
            problems.append(f"tokens {w['ids']}, cold {c['ids']}")
        if c["logits"] != w["logits"] or (not refused and not w["logits"]):
            problems.append("prompt logits differ from the cold prefill")
        if c["reused"] != 0 or w["reused"] != reuse:
            problems.append(f"reused {w['reused']} tokens, expected {reuse} (without checkpoints {c['reused']})")
        if problems:
            ok = False
            print(f"  {name}: " + "; ".join(problems))
    print(f"[{'PASS' if ok else 'FAIL'}] prefix checkpoints, {label}")
    return ok


def test_prefix(engine, model, tmp, chunk, label, settings=None, draft=None):
    """Compare TINTERO_QWEN4_PREFIX=1 with cold prefills over one conversation: logits after the
    prompt, seeded tokens and the number of prompt tokens reused."""
    c = chunk
    t = [(i * 7 + 3) % 120 for i in range(3 * c + 8)]

    def other(ids):
        return [(x + 1) % 120 for x in ids]

    edited = other(t[:1]) + t[1:2 * c + 8]
    steps = [
        # name, prompt, tokens reused, image file
        ("cold", t[:c + 3], 0, None),
        ("repeat", t[:c + 3], c + 3, None),
        ("extension of a partial chunk", t[:c + 6], c, None),
        ("extension up to a chunk boundary", t[:2 * c], c, None),
        ("extension from a chunk boundary", t[:2 * c + 8], 2 * c, None),
        ("new ending after the saved boundary", t[:2 * c + 6] + other(t[2 * c + 6:2 * c + 9]), 2 * c, None),
        ("whole chunks", t[:3 * c], 2 * c, None),
        # As when a client drops the trailing <think> of the last turn and appends the reply.
        ("new ending four tokens before the end of whole chunks", t[:3 * c - 4] + other(t[3 * c - 4:3 * c + 2]), 2 * c, None),
        ("edited first token", edited, 0, None),
        ("cut at the saved boundary", edited[:2 * c], 0, None),
        ("cut after the saved boundary", edited[:c + 4], c, None),
        # This model has no image layout, so the engine refuses. The checkpoint must go anyway.
        ("refused image request", edited[:c + 4], 0, tmp / "picture.sve"),
        ("repeat after an image request", edited[:c + 4], 0, None),
        ("repeat", edited[:c + 4], c + 4, None),
    ]
    lines = [request_line(prompt, image) for _, prompt, _, image in steps]
    env = dict(settings or {}, TINTERO_QWEN4_PREFILL_CHUNK=str(c))
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"), draft)
    return compare_prefix(f"{label}, chunks of {c}", [(name, reuse, image is not None) for name, _, reuse, image in steps],
                          cold, warm)


def test_prefix_fork(engine, model, tmp, draft):
    """Repeatedly edit a suffix spanning multiple chunks, then resume appending."""
    c = 40
    original = [(7 * i + 3) % 120 for i in range(7 * c + 3)]

    def edit(at, delta):
        return original[:at] + [(x + delta) % 120 for x in original[at:]]

    branch = edit(4 * c + 5, 2)
    steps = [
        ("cold", original, 0),
        ("first edit at boundary", edit(4 * c, 1), 0),
        ("second edit", branch, 4 * c),
        ("repeat", branch, len(branch)),
        ("edit inside chunk", original, 4 * c),
        ("append", original + [3, 5], 4 * c),
        ("append again", original + [3, 5, 7], 7 * c),
        ("earlier edit", edit(2 * c + 1, 3), 0),
        ("back to original", original, 2 * c),
        ("truncate at checkpoint", original[:2 * c], 0),
        ("extend aligned prompt", original, 2 * c),
        ("change first token", edit(0, 4), 0),
    ]
    lines = [request_line(prompt) for _, prompt, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK=str(c), TINTERO_QWEN4_PREFILL_WINDOW=str(4 * c),
               TINTERO_QWEN4_EXPERT_CACHE_MIB="4", TINTERO_QWEN4_MTP_STEPS="2",
               TINTERO_QWEN4_PREFIX_FORK="1")
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"), draft)
    return compare_prefix("repeated suffix edits", [(name, reuse, False) for name, _, reuse in steps],
                          cold, warm)


def test_prefix_branch(engine, model, tmp, draft):
    """Retain an edit point without replacing the append checkpoint."""
    c = 32
    original = [(i * 7 + 3) % 120 for i in range(7 * c + 3)]
    edited = original.copy()
    edited[3 * c + 1] ^= 1
    early = edited.copy()
    early[2 * c] ^= 2
    steps = [
        ("cold", original, 0),
        ("learn edit", edited, 0),
        ("repeat", edited, len(edited)),
        ("revert", original, 3 * c),
        ("append", original + [7, 9], 7 * c),
        ("edit after append", edited, 3 * c),
        ("invalidate", early, 0),
        ("revert earlier edit", edited, 2 * c),
        ("truncate", edited[:2 * c], 0),
        ("extend", original, 2 * c),
    ]
    lines = [request_line(prompt) for _, prompt, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK=str(c), TINTERO_QWEN4_PREFILL_WINDOW=str(8 * c),
               TINTERO_QWEN4_PREFIX_FORK="0", TINTERO_QWEN4_PREFIX_WINDOWS="3",
               TINTERO_QWEN4_EXPERT_CACHE_MIB="4",
               TINTERO_QWEN4_PREFIX_BRANCH="1", TINTERO_QWEN4_PREFIX_TRIM="1")
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"), draft)
    return compare_prefix("edit and append", [(name, reuse, False) for name, _, reuse in steps], cold, warm)


def test_prefix_tail_edit(engine, model, tmp, draft):
    """Move the last checkpoint into a temporary suffix, then replace that suffix."""
    tokens = [(7 * i + 3) % 120 for i in range(228)]
    edited = tokens.copy()
    edited[197] ^= 1
    earlier = edited.copy()
    earlier[159] ^= 1
    steps = [
        ("cold", tokens[:190], 0, 0),
        ("cross into suffix", tokens[:203], 160, 160),
        ("replace suffix", edited, 160, 0),
        ("repeat", edited, len(edited), len(edited)),
        ("edit before backup", earlier, 0, 0),
    ]
    lines = [request_line(prompt) for _, prompt, _, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK="40", TINTERO_QWEN4_PREFILL_WINDOW="160",
               TINTERO_QWEN4_PREFIX_FORK="0", TINTERO_QWEN4_PREFIX_TURN="0",
               TINTERO_QWEN4_PREFIX_TRIM="1", TINTERO_QWEN4_ELASTIC="1")
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    ok = True
    for windows in ("", "0"):
        settings = dict(env, TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_PREFIX_WINDOWS=windows)
        _, warm = serve_requests(engine, model, lines, tmp, settings, draft)
        expected = [(name, disabled if windows == "0" else auto, False)
                    for name, _, auto, disabled in steps]
        ok &= compare_prefix(f"tail edit, windows={windows or 'auto'}", expected, cold, warm)
    return ok


def test_prefix_windows(engine, model, tmp, draft):
    """Reuse the latest surviving whole window without replaying a stale edited suffix."""
    c = 40
    original = [(7 * i + 3) % 120 for i in range(7 * c + 3)]

    def edit(prompt, at):
        result = prompt.copy()
        result[at] = (result[at] + 1) % 120
        return result

    first = edit(original, 5 * c + 1)
    second = edit(first, 4 * c)
    steps = [
        ("cold", original, 0),
        ("edit in window", first, 5 * c),
        ("edit at boundary", second, 4 * c),
        ("repeat", second, len(second)),
        ("reuse rebuilt state", edit(second, 6 * c + 2), 6 * c),
        ("revert middle edit", original, 4 * c),
        ("older than retained windows", edit(original, 3 * c + 1), 0),
        ("truncate at window", original[:5 * c], 0),
        ("extend from prompt end", original, 5 * c),
        ("truncate without logits at cut", original[:6 * c], 5 * c),
        ("new prompt", edit(original, 0), 0),
    ]
    lines = [request_line(prompt) for _, prompt, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK=str(c), TINTERO_QWEN4_PREFILL_WINDOW="0",
               TINTERO_QWEN4_PREFIX_FORK="0", TINTERO_QWEN4_PREFIX_WINDOWS="4", TINTERO_QWEN4_PREFIX_SPREAD="0")
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"), draft)
    return compare_prefix("host windows", [(name, reuse, False) for name, _, reuse in steps], cold, warm)


def test_append_end(engine, model, tmp, max_kl=None, *, miniature=True):
    """Check strict extensions, aligned edits and drift from cold prefill."""
    prompt = [(7 * i + 3) % 120 for i in range(405)]
    steps = []
    previous = 0
    # Exercise kernel transitions inside a 64-token chunk, then land exactly
    # on a boundary and cross it. Only complete tiles survive a short append.
    for length, reuse in ((65, 0), (66, 64), (74, 64), (90, 64), (121, 80), (128, 64), (129, 128), (161, 128)):
        steps.append((f"M={length - previous}", prompt[:length], reuse))
        previous = length
    prompt[144] ^= 1
    steps.append(("edit within chunk", prompt[:161], 128))
    steps.append(("short after edit", prompt[:162], 160))
    steps.append(("long append", prompt.copy(), 128))
    steps.append(("repeat", prompt.copy(), 405))
    prompt[135] ^= 1
    steps.append(("edit at retained window", prompt, 128))
    # Grow across successive windows without a long append, then edit behind the GPU point.
    other = [t ^ 1 for t in prompt]
    previous = 0
    for length in (49, 103, 155, 210, 267, 324, 385):
        steps.append((f"grow to {length}", other[:length], previous // 64 * 64))
        previous = length
    other[260] ^= 1
    steps.append(("edit after short turns", other, 256))
    lines = [request_line(ids) for _, ids, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK="64", TINTERO_QWEN4_PREFILL_WINDOW="128",
               TINTERO_QWEN4_PREFIX_FORK="0",
               TINTERO_QWEN4_PREFIX_SPREAD="1", TINTERO_QWEN4_PREFIX_TRIM="1",
               TINTERO_QWEN4_ELASTIC="1", TINTERO_QWEN4_APPEND_END="1",
               TINTERO_QWEN4_SYSTEM_PREFIX_MIB="0")
    if miniature:
        # Force layer-major windows even when all fixture experts would fit on the GPU.
        env["TINTERO_QWEN4_EXPERT_CACHE_MIB"] = "3"
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"))
    ok = True
    for slots in (0, 4):
        settings = dict(env, TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_PREFIX_WINDOWS=str(slots),
                        TINTERO_QWEN4_PREFIX_BRANCH="1" if slots else "0")
        _, warm = serve_requests(engine, model, lines, tmp, settings)
        for i, (name, _, expected) in enumerate(steps):
            if not slots and name in ("edit at retained window", "edit after short turns"):
                expected = 0
            a, b = cold[i], warm[i]
            if (a["error"] or b["error"] or not a["logits"] or not b["logits"] or
                    a["reused"] or b["reused"] != expected or not a["ids"] or not b["ids"]):
                print(f"[FAIL] {name} windows={slots} reused={b['reused']} expected={expected} "
                      f"errors={a['error']},{b['error']}")
                ok = False
                continue
            x, y = (np.frombuffer(row["logits"], dtype=np.float32).astype(np.float64) for row in (a, b))
            log_p, log_q = (v - np.logaddexp.reduce(v) for v in (x, y))
            kl = np.exp(log_p) @ (log_p - log_q)
            print(f"append windows={slots} {name} reused={expected} KL(cold||warm)={kl:.6g} "
                  f"max_abs={np.max(np.abs(x - y)):.6g} same_top1={x.argmax() == y.argmax()}")
            # Tiling is identical on cold and resumed requests. KL is diagnostic,
            # byte equality and sampled token equality are mandatory.
            if not np.isfinite(kl) or (max_kl is not None and kl > max_kl):
                print(f"[FAIL] {name} KL={kl} limit={max_kl}")
                ok = False
            if a["logits"] != b["logits"] or a["ids"] != b["ids"] or (
                    name == "repeat" and b["logits"] != warm[i - 1]["logits"]):
                print(f"[FAIL] {name} cold and resumed logits or generated IDs differ")
                ok = False
    print(f"[{'PASS' if ok else 'FAIL'}] append from prompt end")
    if miniature:
        # Exercise PromptEnd on a tile edge, restore the same host state twice,
        # move it forward, then cross a full chunk and truncate the prompt.
        cases = [(64, 0), (65, 64), (88, 64), (127, 64), (128, 64),
                 (129, 128), (201, 128), (255, 192), (256, 0), (321, 256),
                 (322, 320), (322, 322), (310, 256), (401, 256)]
        lines = [request_line(prompt[:n]) for n, _ in cases]
        env.update(TINTERO_QWEN4_PREFILL_CHUNK="256", TINTERO_QWEN4_PREFILL_WINDOW="512",
                   TINTERO_QWEN4_PREFIX_WINDOWS="0", TINTERO_QWEN4_PREFIX_BRANCH="0")
        _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"))
        _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"))
        steps = [(f"length {n}", reused, False) for n, reused in cases]
        ok &= compare_prefix("partial tiles", steps, cold, warm)
    return ok


def test_spread_windows(engine, model, tmp, draft):
    """Edit a prompt at multiple depths, including a change before all retained states."""
    c = 32
    prompt = [(7 * i + 3) % 120 for i in range(15 * c + 3)]
    steps = [("cold", prompt.copy(), 0)]
    for window, expected in [(15, 15), (14, 14), (7, 7), (12, 11), (5, 0), (14, 14)]:
        prompt[window * c + 1] ^= 1
        steps.append((f"change after window {window}", prompt.copy(), expected * c))
    steps.append(("repeat", prompt.copy(), len(prompt)))
    steps.append(("truncate at checkpoint", prompt[:14 * c], 11 * c))
    steps.append(("extend", prompt, 14 * c))
    steps.append(("shorten from window", prompt[:8 * c], 7 * c))
    steps.append(("unrelated short", [1, 5, 17], 0))
    steps.append(("repeat short", [1, 5, 17], 3))
    steps.append(("regrow", prompt, 0))
    lines = [request_line(ids) for _, ids, _ in steps]
    env = dict(TINTERO_QWEN4_PREFILL_CHUNK=str(c), TINTERO_QWEN4_PREFILL_WINDOW="0",
               TINTERO_QWEN4_PREFIX_FORK="0", TINTERO_QWEN4_PREFIX_WINDOWS="3",
               TINTERO_QWEN4_PREFIX_SPREAD="1", TINTERO_QWEN4_ELASTIC="1",
               TINTERO_QWEN4_PREFIX_TRIM="1")
    _, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"), draft)
    _, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"), draft)
    return compare_prefix("spread windows", [(name, reuse, False) for name, _, reuse in steps], cold, warm)


def test_trim_open_budget(engine, model, tmp, draft):
    """The server leaves eight positions free when the caller omits max_tokens."""
    long_prompt = [(7 * i + 3) % 120 for i in range(384)]
    lines = [request_line(long_prompt)]
    short = [(11 * i + 1) % 120 for i in range(61)]
    ids = ",".join(map(str, short))
    for seed in range(3):
        lines.append(f"GEN {512 - 8 - len(short)} temperature=1 top_k=20 top_p=.95 seed={seed} {ids}")
    lines.append(request_line(long_prompt))
    env = dict(TINTERO_QWEN4_ELASTIC="1", TINTERO_QWEN4_PREFILL_CHUNK="32",
               TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_CACHE_TRACE="1000000")
    _, control = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0", TINTERO_QWEN4_PREFIX_TRIM="0"), draft)
    _, trimmed = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX_TRIM="1"), draft)
    log = (tmp / "serve.err").read_text()
    if "elastic=vmm" in log and "qwen4 kv shrink: 384 -> 64 tokens" not in log:
        print("[FAIL] KV stayed mapped after replacing a long prompt")
        return False
    if not any(len(short) + len(row["ids"]) - 1 > 64 for row in trimmed[1:-1]):
        print("[FAIL] no completion grew past the initial KV capacity")
        return False
    steps = [(f"turn {i}", reuse, False) for i, reuse in enumerate([0, 0, len(short), len(short), 0])]
    return compare_prefix("open completion budget", steps, control, trimmed)


def test_verify_decode_math(engine, model, tmp, draft, label):
    """Compare cached greedy verification directly with GPU single-token decoding."""
    prompts = [[1, 5, 17, 42, 99, 3], [(i * 7 + 3) % 120 for i in range(40)]]
    lines = ["GEN 32 temperature=0 " + ",".join(map(str, prompt)) for prompt in prompts]
    env = {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_PREFIX": "0",
           "TINTERO_QWEN4_SUFFIX_DRAFT": "0", "TINTERO_QWEN4_MTP": "0"}
    _, reference = serve_requests(engine, model, lines, tmp, env)
    env.update(TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_VERIFY_DECODE_MATH="1",
               TINTERO_QWEN4_MTP_STEPS="5", TINTERO_QWEN4_MTP_MIN_P="0")
    _, verified = serve_requests(engine, model, lines, tmp, env, draft)
    eos = 127
    ok = len(reference) == len(verified) == len(lines) and all(
        not a["error"] and not b["error"] and a["ids"] == b["ids"]
        and (len(a["ids"]) == 32 or a["ids"][-1:] == [eos])
        and not a["drafted"] and b["drafted"] > 0
        for a, b in zip(reference, verified)
    )
    print(f"[{'PASS' if ok else 'FAIL'}] low-bit {label} with single-token arithmetic")
    return ok


def test_suffix_first(engine, tmp, *, halo=False):
    """Force an incorrect direct draft, then resume MTP with the verified prefix."""
    def low_target(tensors):
        for i, (name, shape, kind, data) in enumerate(tensors):
            if name == "output.weight":
                keep = len(data) * 32 // shape[1]
                tensors[i] = (name, shape, kind, data[:keep] + bytes(len(data) - keep))
        return tensors

    model, _, draft = build_mini_qwen4(tmp, transform_tensors=low_target)
    # Every possible first output completes a four-token match with a wrong continuation.
    tail = [61, 62, 63, 64, 65, 66, 67]
    prompt = [tok for i in range(32) for tok in [41, 42, 43, i, *tail]] + [41, 42, 43]
    lengths = [2, 3, 4, 9, 32]
    lines = [f"GEN {n} temperature=0 " + ",".join(map(str, prompt)) for n in lengths]
    env = {"TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_PREFIX": "0",
           "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}
    if not halo:
        _, reference = serve_requests(engine, model, lines, tmp, env)
    env.update(TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_VERIFY_DECODE_MATH="1",
               TINTERO_QWEN4_MTP_STEPS="5", TINTERO_QWEN4_MTP_MIN_P="0",
               TINTERO_QWEN4_DRAFT_TRACE="1", TINTERO_QWEN4_SUFFIX_DRAFT="1",
               TINTERO_QWEN4_SUFFIX_FIRST="1", TINTERO_QWEN4_SUFFIX_MIN_DIRECT="4",
               TINTERO_QWEN4_SUFFIX_MAX_EXTRA="6", TINTERO_QWEN4_SUFFIX_MIN_PROMPT="256")
    if halo:
        env.pop("TINTERO_QWEN4_EXPERT_CACHE_MIB")
        env.update(TINTERO_QWEN4_VERIFY_DECODE_MATH="0", TINTERO_QWEN4_SUFFIX_STATE_ONLY="1",
                   TINTERO_QWEN4_SPEC_STATS="1", TINTERO_QWEN4_MTP_SUFFIX="0")
        _, reference = serve_requests(engine, model, lines, tmp, env, draft)
        env["TINTERO_QWEN4_MTP_SUFFIX"] = "1"
    _, verified = serve_requests(engine, model, lines, tmp, env, draft)
    ok = len(reference) == len(verified) == len(lines)
    if halo:
        ok &= reference == verified and bool(re.search(r"suffix_skips=[1-9]", (tmp / "serve.err").read_text()))
    for n, ref, got in zip(lengths, reference, verified):
        ok &= not (ref["error"] or got["error"])
        ok &= len(ref["ids"]) == n and ref["ids"] == got["ids"] and max(ref["ids"]) < 32
        if n >= 4:
            expected = ",".join(map(str, tail[:n - 2]))
            ok &= bool(got["drafts"] and got["drafts"][0].endswith(f"proposed={expected} accepted=0"))
    print(f"[{'PASS' if ok else 'FAIL'}] direct suffix rollback and generation limits")
    return ok


def test_draft_vocab(engine, tmp):
    """Alternate full and limited draft graphs while keeping the same target decoder."""
    # Keep target tokens below 512 so the prompt controls which draft graph is used.
    # The independent draft head still has nonzero weights for the full vocabulary.
    def low_target(tensors):
        for i, (name, shape, kind, data) in enumerate(tensors):
            if name == "output.weight":
                keep = len(data) * 512 // shape[1]
                tensors[i] = (name, shape, kind, data[:keep] + bytes(len(data) - keep))
        return tensors

    model, _, draft = build_mini_qwen4(tmp, vocab=4096, transform_tensors=low_target)
    low = [3, 5, 7, 9] * 8
    high = low[:-1] + [3000]
    prompts = [low, high, low, high, [3000] + low, low]
    lines = ["GEN 16 temperature=0 " + ",".join(map(str, prompt)) for prompt in prompts]
    env = {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_PREFIX": "0",
           "TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_SUFFIX_DRAFT": "0"}
    _, reference = serve_requests(engine, model, lines, tmp, env)
    env.update(TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_VERIFY_DECODE_MATH="1",
               TINTERO_QWEN4_DRAFT_TRACE="1", TINTERO_QWEN4_DRAFT_PROXY="1",
               TINTERO_QWEN4_DRAFT_PROXY_K="128", TINTERO_QWEN4_MTP_MIN_P="0")
    _, full = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_DRAFT_VOCAB="0"), draft)
    _, limited = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_DRAFT_VOCAB="512"), draft)
    ok = len(reference) == len(full) == len(limited) == len(lines)
    changed = False
    for prompt, ref, a, b in zip(prompts, reference, full, limited):
        ok &= not (ref["error"] or a["error"] or b["error"])
        ok &= ref["ids"] == a["ids"] == b["ids"] and len(ref["ids"]) == 16
        ok &= all(token < 512 for token in ref["ids"])
        ok &= bool(a["drafts"] and b["drafts"])
        if prompt == high:
            ok &= a["drafts"] == b["drafts"]
        else:
            changed |= a["drafts"] != b["drafts"]
    ok &= changed
    print(f"[{'PASS' if ok else 'FAIL'}] MTP draft vocabulary fallback and single-token parity")
    return test_fast_verify_tail(engine, tmp, model, draft, env, [low, high, [3000] + low]) and ok


def test_fast_verify_tail(engine, tmp, model, draft, env, prompts):
    """Shortening a request must preserve the corresponding serial Q8 prefix."""
    settings = dict(env, TINTERO_QWEN4_VERIFY_DECODE_MATH="0", TINTERO_QWEN4_MTP_STEPS="5",
                    TINTERO_QWEN4_DRAFT_VOCAB="0", TINTERO_QWEN4_SERIAL_VERIFY="0")
    cases = [(sample, ",".join(map(str, prompt)))
             for sample in ("temperature=0", "temperature=1 top_k=20 top_p=0.95 seed=42")
             for prompt in prompts]
    lengths = (2, 3, 7, 16, 17)
    lines = [f"GEN 17 {sample} {prompt}" for sample, prompt in cases]
    _, refs = serve_requests(engine, model, lines, tmp, dict(settings, TINTERO_QWEN4_SERIAL_VERIFY="1"), draft)
    requests = [f"GEN {n} {sample} {prompt}" for n in lengths for sample, prompt in cases]
    ok = len(refs) == len(lines)
    runs = []
    for limit in ("0", "512"):
        config = dict(settings, TINTERO_QWEN4_DRAFT_VOCAB=limit)
        _, results = serve_requests(engine, model, requests, tmp, config, draft)
        if len(results) != len(requests) or not ok:
            return False
        for i, row in enumerate(results):
            batch, case = divmod(i, len(cases))
            ref, n = refs[case], lengths[batch]
            ok &= not (ref["error"] or row["error"])
            ok &= len(ref["ids"]) == 17 and row["ids"] == ref["ids"][:n]
        runs.append(results)
    ok &= any(a["drafts"] != b["drafts"] for a, b in zip(*runs))
    print(f"[{'PASS' if ok else 'FAIL'}] Q8 MTP output limits preserve serial prefixes")
    return ok


def test_mtp_window(engine, model, tmp, chunk, draft, settings=None, check_lazy=False):
    """With the experts in the cache, the prompt is read a layer at a time over a window of
    chunks and the MTP block reads the window last. Logits, tokens and every MTP proposal must
    match a prompt read chunk by chunk, cold and from both checkpoints."""
    c = chunk
    t = [(i * 7 + 3) % 120 for i in range(3 * c + 8)]
    prompts = [t[:c + 3], t[:2 * c + 5], t[:3 * c], t[:3 * c + 8], [(x + 1) % 120 for x in t[:1]] + t[1:2 * c + 2]]
    lines = [request_line(p) for p in prompts]
    env = {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", "TINTERO_QWEN4_PREFILL_CHUNK": str(c),
           "TINTERO_QWEN4_DRAFT_TRACE": "1", "TINTERO_QWEN4_MTP_STEPS": "2"}
    env.update(settings or {})
    cases = [(2 * c, "0", "0"), (8 * c, "0", "0")]
    if check_lazy:
        # Multiple MTP chunks share one pinned host buffer when embeddings are offloaded.
        cases.extend([(8 * c, "1", "0"), (8 * c, "1", "1")])
    ok = True
    for prefix in ("0", "1"):
        _, chunked = serve_requests(engine, model, lines, tmp,
                                    dict(env, TINTERO_QWEN4_PREFIX=prefix, TINTERO_QWEN4_PREFILL_WINDOW="0",
                                         TINTERO_QWEN4_LAZY_AFTER_PREFILL="0"), draft)
        for window, lazy, host_embd in cases:
            _, rows = serve_requests(engine, model, lines, tmp,
                                     dict(env, TINTERO_QWEN4_PREFIX=prefix, TINTERO_QWEN4_PREFILL_WINDOW=str(window),
                                          TINTERO_QWEN4_LAZY_AFTER_PREFILL=lazy, TINTERO_QWEN4_HOST_EMBD=host_embd), draft)
            problems = []
            for i, (a, b) in enumerate(zip(chunked, rows)):
                for key in ("ids", "logits", "reused", "error", "drafts"):
                    if a[key] != b[key]:
                        problems.append(f"request {i}: {key} differ")
                if not b["drafts"] or not b["logits"]:
                    problems.append(f"request {i}: nothing to compare")
            good = not problems
            ok &= good
            print(f"[{'PASS' if good else 'FAIL'}] MTP prefill window of {window}, chunks of {c}, lazy={lazy}, host_embd={host_embd}, "
                  f"checkpoints {'on' if prefix == '1' else 'off'}" + "".join(f"\n  {p}" for p in problems))
    return ok


def test_vision_prefix(engine, model, tmp, drafts=()):
    """On the real model: a request with images continues from a checkpoint while its token IDs,
    rotary coordinates and image rows agree with the saved prompt, and reads on from a cold
    model where they stop agreeing. A turn that adds or drops the only picture keeps the text
    before it, with or without an embedded MTP head."""
    start, end, pad, width = 248053, 248054, 248056, 2048
    rng = np.random.default_rng(7)

    def picture(name, columns, rows, values=None):
        if values is None:
            values = (rng.standard_normal((columns * rows, width)) * 0.05).astype(np.float32)
        path = tmp / name
        path.write_bytes(struct.pack("<5i", 0x31455653, columns * rows, columns, rows, width) + values.tobytes())
        return path, values

    first, values = picture("first.sve", 4, 3)
    second, _ = picture("second.sve", 4, 3)
    # The first picture's rows as a 6x2 grid: the coordinates differ from the fifth row on.
    wide, _ = picture("wide.sve", 6, 2, values)
    text = [1000 + i * 37 % 5000 for i in range(48)]
    framed = text[:20] + [start] + [pad] * 12 + [end] + text[20:30]
    # 32 tokens, so the saved chunk boundary (16) falls inside the picture (15..26).
    short = text[:14] + [start] + [pad] * 12 + [end] + text[14:18]
    steps = [
        # name, prompt, tokens reused, image file
        ("text", text[:40], 0, None),
        ("text again", text[:40], 40, None),
        ("first picture", framed, 0, first),
        ("first picture again", framed, 44, first),
        ("first picture, longer text", framed + text[30:40], 32, first),
        ("second picture, same tokens", framed + text[30:40], 0, second),
        ("the image tokens as text", framed + text[30:40], 0, None),
        ("first picture after the same tokens as text", framed + text[30:40], 0, first),
        ("text after a picture", text[:40], 0, None),
        ("longer text", text[:45], 32, None),
        ("picture across a chunk boundary", short, 0, first),
        ("new ending after the picture", short[:28] + text[30:34], 16, first),
        ("same rows as a 6x2 grid", short, 16, wide),
        ("another picture in the same place", short, 0, second),
        # A turn may add the first picture or drop the last one. With an MTP head too, the text
        # before the picture continues from the end of the prompt or from its saved chunk.
        ("text before a picture", text[:32], 0, None),
        ("a picture after the text", text[:32] + [start] + [pad] * 12 + [end], 32, first),
        ("text after the picture", text[:40], 32, None),
    ]
    lines = [request_line(prompt, image) for _, prompt, _, image in steps]
    env = {"TINTERO_QWEN4_PREFILL_CHUNK": "16"}
    cold_info, cold = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="0"))
    warm_info, warm = serve_requests(engine, model, lines, tmp, dict(env, TINTERO_QWEN4_PREFIX="1"))
    ok = compare_prefix("images on the real model", [(name, reuse, False) for name, _, reuse, _ in steps], cold, warm)
    for info in (cold_info, warm_info):
        if "image_input=sve1" not in info.split():
            ok = False
            print("  the engine does not announce image input:", info)
    # The checks above compare the two runs. These show that the rows and the grid reach the model.
    if not (cold[4]["logits"] != cold[5]["logits"] != cold[6]["logits"]
            and cold[10]["logits"] != cold[12]["logits"] and cold[10]["logits"] != cold[13]["logits"]):
        ok = False
        print("  the prompt logits do not follow the picture")
    print(f"[{'PASS' if ok else 'FAIL'}] image requests and the prefix checkpoints")
    for draft in drafts:
        info, rows = serve_requests(engine, model, [lines[0], lines[2]], tmp,
                                    dict(env, TINTERO_QWEN4_PREFIX="0"), draft=draft)
        mtp = "mtp=1" in info.split()
        dflash = "dflash=1" in info.split()
        text_row, image_row = rows
        passed = (mtp != dflash and all(not row["error"] and row["ids"] for row in rows)
                  and text_row["drafted"] > 0 and (image_row["drafted"] > 0) == mtp)
        if dflash:
            passed = passed and image_row["ids"] == cold[2]["ids"]
        print(f"[{'PASS' if passed else 'FAIL'}] {draft.name} proposals on text and image: "
              f"{text_row['drafted']}, {image_row['drafted']}")
        ok = ok and passed
    return ok


def test_projection(engine, tmp, vision_model):
    width = 2048
    rng = np.random.default_rng(42)
    if vision_model:
        from gguf_reader import GGUFFile
        from strata_tokenizer import Tokenizer

        model = vision_model
        metadata = GGUFFile(model).metadata
        layers = metadata["qwen4exp.block_count"] - metadata.get("qwen4exp.nextn_predict_layers", 0)
        first_layer, end_layer = 8, 36
        draft = None
        image = tmp / "fixture image.sve"
        image.write_bytes(struct.pack("<5i", 0x31455653, 12, 4, 3, width) +
                          (rng.standard_normal((12, width)) * .05).astype("<f4").tobytes())
        text = Tokenizer.from_metadata(metadata).encode(
            "I am making a table for a school art project. Please name the colors red and blue "
            "and write one sentence about each color.")
        prompt = [248053] + [248056] * 12 + [248054] + text
    else:
        model, _, _ = build_mini_qwen4(tmp, width=width, with_ple=False)
        draft = build_mini_dflash2(tmp, width=width)
        layers, first_layer, end_layer = 4, 1, 4
        image = None
        prompt = list(b"The art club mixed red and blue paint.")

    direction = tmp / "fixture directions.f32"
    rng.standard_normal((layers, 2, width)).astype("<f4").tofile(direction)
    common = {"TINTERO_QWEN4_PREFILL_CHUNK": "16", "TINTERO_QWEN4_PREFIX": "1"}
    configured = dict(common, QWEN4_ABLATE_VEC=str(direction), QWEN4_ABLATE_SITE="block", QWEN4_ABLATE_RANK="2",
                      QWEN4_ABLATE_LAYERS=f"{first_layer}:{end_layer}", QWEN4_ABLATE_SCALE="1.55")
    short, long = prompt[:19], prompt[:23]
    steps = [
        ("initial stock", short, False, 0),
        ("projection on", short, True, 0),
        ("projected extension", long, True, 16),
        ("repeat projected prompt", long, True, 23),
        ("projection off", long, False, 0),
        ("stock default", long, None, 23),
        ("projection on again", long, True, 0),
    ]
    lines = [request_line(tokens, image, mode) for _, tokens, mode, _ in steps]
    info, warm = serve_requests(engine, model, lines, tmp, configured, draft)
    _, cold = serve_requests(engine, model, lines, tmp, dict(configured, TINTERO_QWEN4_PREFIX="0"), draft)
    stock_info, stock = serve_requests(engine, model, [request_line(short, image), request_line(long, image),
                                                       request_line(short, image, True)], tmp, common, draft)
    ok = compare_prefix("block projection toggle", [(name, reused, False) for name, _, _, reused in steps], cold, warm)
    checks = {
        "configured capabilities": {"ablate=1", "ablate_per_request=1",
                                    "image_input=sve1" if image else "dflash=1"} <= set(info.split()),
        "stock capabilities": {"ablate=0", "ablate_per_request=0"} <= set(stock_info.split()),
        "reject missing direction": bool(stock[2]["error"]) and not stock[2]["ids"],
    }
    for idx, baseline in ((1, 0), (6, 1)):
        projected = np.frombuffer(warm[idx]["logits"], dtype=np.float32)
        reference = np.frombuffer(stock[baseline]["logits"], dtype=np.float32)
        checks[f"{steps[idx][0]} changes finite logits"] = (
            projected.size > 0 and np.isfinite(projected).all() and np.isfinite(reference).all()
            and not np.array_equal(projected, reference)
        )
    for idx, baseline in ((0, 0), (4, 1), (5, 1)):
        for key in ("logits", "ids", "drafted"):
            checks[f"{steps[idx][0]} stock {key}"] = warm[idx][key] == stock[baseline][key]
    if draft:
        checks[f"DFlash2 drafted {[row['drafted'] for row in warm]}"] = all(row["drafted"] > 0 for row in warm)
    for check, passed in checks.items():
        if not passed:
            print(f"  failed: {check}")
    ok &= all(checks.values())
    print(f"[{'PASS' if ok else 'FAIL'}] projection capability, active logits and stock parity after switching off")
    return ok


# Engine settings to compare with the FP32 host reference. Every setting must reproduce the
# reference tokens. Strict token parity disables Q8_1 activation quantization (NO_DENSE_Q8);
# test_dense_q8 separately covers the default Q8_1 paths with bounded logit error and cosine
# similarity against the FP32 reference. Only the FP32 kernels have a tight logit bound: the
# tensor-core kernels round activations to FP16, which can flip a near-tie in expert routing.
FAST_VERIFY = {"TINTERO_QWEN4_VERIFY_DECODE_MATH": "0"}
DRAFT = "--draft"       # as a setting: pass the MTP GGUF built for the test
DFLASH = "--dflash"     # as a setting: pass the DFlash2 (block_size=8) GGUF built for the test
DFLASH16 = "--dflash16" # as a setting: pass the DFlash2 (block_size=16) GGUF built for the test
NO_DENSE_Q8 = {"TINTERO_QWEN4_DENSE_Q8": "0"}
EAGER_GRAPH = {"TINTERO_QWEN4_CACHE_GRAPH": "1", "TINTERO_QWEN4_CACHE_GRAPH_AFTER": "0"}

CONFIGS = [
    ("FP32 kernels", {"TINTERO_QWEN4_FP32": "1"}, 2e-3),
    ("tensor cores", {**NO_DENSE_Q8}, None),
    ("Q8_0 KV cache", {"TINTERO_QWEN4_KV_Q8": "1", **NO_DENSE_Q8}, None),
    ("expert cache", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **NO_DENSE_Q8}, None),
    ("expert cache, no overlap", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_HIT_OVERLAP": "0", **NO_DENSE_Q8}, None),
    ("elastic VMM + expert cache", {"TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **NO_DENSE_Q8}, None),
    # Decode graphs over the cache from the first step: most steps miss, so this exercises
    # discarding a graph step and repeating it on the host-driven path.
    ("expert cache, eager graph", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    ("expert cache, no overlap, eager graph",
     {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_HIT_OVERLAP": "0", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    ("elastic VMM + expert cache, eager graph",
     {"TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    # Without the bypass rows every missed expert stays in VRAM, so later graph steps are kept.
    ("elastic VMM + expert cache, no bypass, eager graph",
     {"TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_NO_BYPASS": "1",
      **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    ("head proxy (2-bit)", {"TINTERO_QWEN4_HEAD_PROXY": "1", "TINTERO_QWEN4_HEAD_PROXY_K": "128", **NO_DENSE_Q8}, None),
    # The random MTP head is nearly always wrong, so this exercises undoing rejected drafts (1..7 steps).
    ("MTP drafts", {DRAFT: "1", **NO_DENSE_Q8}, None),
    ("MTP drafts x2", {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "2", **NO_DENSE_Q8}, None),
    ("MTP drafts x3, expert cache",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts x4", {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts x5, expert cache",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "5", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts x6, expert cache, eager graph",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "6", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    ("MTP drafts x7, suffix extra x6",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "7", "TINTERO_QWEN4_SUFFIX_MAX_EXTRA": "6",
      "TINTERO_QWEN4_SUFFIX_MIN_PROMPT": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts x1, suffix extra x6",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "1", "TINTERO_QWEN4_SUFFIX_MAX_EXTRA": "6",
      "TINTERO_QWEN4_SUFFIX_MIN_PROMPT": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts, FP32 kernels", {DRAFT: "1", "TINTERO_QWEN4_FP32": "1"}, None),
    ("MTP drafts, expert cache", {DRAFT: "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **NO_DENSE_Q8}, None),
    ("MTP drafts x3, expert cache, eager graph",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    ("MTP drafts x3, elastic VMM + expert cache, no bypass, eager graph",
     {DRAFT: "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4",
      "TINTERO_QWEN4_NO_BYPASS": "1", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    # Random DFlash2 drafter (block_size=8, max_draft=7) exercises multi-token O(1) rollback across all states.
    ("DFlash2 drafts", {DFLASH: "1", **NO_DENSE_Q8}, None),
    ("DFlash2 drafts, FP32 kernels", {DFLASH: "1", "TINTERO_QWEN4_FP32": "1"}, None),
    ("DFlash2 drafts, Q8_0 KV cache", {DFLASH: "1", "TINTERO_QWEN4_KV_Q8": "1", **NO_DENSE_Q8}, None),
    ("DFlash2 drafts, expert cache", {DFLASH: "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **NO_DENSE_Q8}, None),
    ("DFlash2 drafts, expert cache, eager graph",
     {DFLASH: "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4", **EAGER_GRAPH, **NO_DENSE_Q8}, None),
    # Random DFlash2 drafter (block_size=16, max_draft=15) exercises M=9..16 verify, graphs, and rollback.
    # Tensor-core/Q8KV/cache/eager-graph M=16 checks run in test_dflash2_block16_and_skip_mtp so FP16
    # routing near-ties on the 8-token synthetic prompt do not mask real regressions.
    ("DFlash2@16 drafts, FP32 kernels", {DFLASH16: "1", "TINTERO_QWEN4_FP32": "1"}, None),
]
# MTP verifies with exact arithmetic by default. Cover the fast opt-in with the same drafts.
CONFIGS += [(f"{label}, fast verify", {**settings, **FAST_VERIFY}, tolerance)
            for label, settings, tolerance in CONFIGS if DRAFT in settings]


def test_shared_expert_input(engine, model, tmp):
    """Compare seeded sampling and greedy decode with separate or shared expert input loads."""
    prompt = "1,5,17,42,99,3,11,23"
    lines = [f"GEN 24 temperature={t} top_k=20 top_p=0.95 seed=42 {prompt}" for t in (0, 1)]
    reference = None
    for shared in (0, 1):
        _, rows = serve_requests(engine, model, lines, tmp, {
            "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4096",
            "TINTERO_QWEN4_HIT_OVERLAP": "1",
            "TINTERO_QWEN4_DUAL_GATE": str(shared),
        })
        if "overlap=on" not in (tmp / "serve.err").read_text():
            raise RuntimeError("The stock model did not use the routed expert-cache overlap path")
        if len(rows) != len(lines) or any(row["error"] or len(row["ids"]) != 24 or not row["logits"] for row in rows):
            raise RuntimeError(f"Incomplete expert-cache parity run with shared inputs set to {shared}")
        outputs = [(r["ids"], r["logits"]) for r in rows]
        if reference is not None and outputs != reference:
            raise RuntimeError("Shared gate/up inputs changed the stock-model output")
        reference = outputs
    print("[PASS] separate and shared routed gate/up inputs")
    return True


def test_ple_host(engine, model, tmp):
    """Check both PLE admission paths with the stock GGUF on a CUDA host that can map the table."""
    prompt = "1,5,17,42,99,3,11,23"
    lines = [f"GEN 24 temperature={t} top_k=20 top_p=0.95 seed=42 {prompt}" for t in (0, 1)]
    reference = None
    for budget in (0, 1, 12288):
        # A partial expert cache also keeps PLE off the card when testing on a larger GPU.
        _, rows = serve_requests(engine, model, lines, tmp, {
            "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4096",
            "TINTERO_QWEN4_PLE_HOST_MIB": str(budget),
        })
        log = (tmp / "serve.err").read_text()
        if budget == 1 and "Qwen4 PLE using " not in log:
            raise RuntimeError("The small PLE budget did not exercise the host reader")
        if budget == 12288 and "Qwen4 PLE gathered from " not in log:
            raise RuntimeError(f"The PLE mapping was unavailable on this host:\n{log}")
        if len(rows) != len(lines) or any(row["error"] or not row["ids"] or not row["logits"] for row in rows):
            raise RuntimeError(f"Incomplete PLE parity run with a {budget} MiB budget")
        outputs = [(r["ids"], r["logits"]) for r in rows]
        if reference is None:
            reference = outputs
        elif outputs != reference:
            raise RuntimeError(f"PLE prompt logits or generated tokens differ with a {budget} MiB budget")
    print("PLE host reader, memory-budget fallback and mapped table produce identical logits and tokens")
    return True


def test_sparse_q8_tiles(engine: Path, tmp: Path):
    # Eight queries per KV head. With 64 selected keys and three new tokens
    # in the last pool, attention has two full tiles and a masked tail.
    folder = tmp / "sparse_q8"
    folder.mkdir()
    model, _, _ = build_mini_qwen4(folder, attn_heads=16, idx_top_k=64)
    prompt = [(i * 7 + 3) % 120 for i in range(131)]
    cpu_ids, cpu_logits, _, _ = run_engine(engine, model, prompt, 1, "cpu", folder / "cpu.bin")
    # Keep the chunk boundaries fixed and compare both Q8 attention paths.
    # The unquantized CPU cache can change later near-ties.
    env = {"TINTERO_QWEN4_KV_Q8": "1", "TINTERO_QWEN4_PREFILL_CHUNK": "160"}
    ref_ids, _, _, _ = run_engine(engine, model, prompt, 16, "gpu", folder / "reference.bin",
                                  dict(env, TINTERO_QWEN4_NO_FLASH_ATTN="1"))
    ids, logits, _, _ = run_engine(engine, model, prompt, 16, "gpu", folder / "flash.bin",
                                   dict(env, TINTERO_QWEN4_NO_FLASH_ATTN="0"))
    denom = float(np.linalg.norm(cpu_logits) * np.linalg.norm(logits))
    cos = float(np.dot(cpu_logits, logits) / denom) if denom > 0 else 0.0
    ok = len(ids) == 16 and ids == ref_ids and ids[:1] == cpu_ids and cos > 0.999
    print(f"[{'PASS' if ok else 'FAIL'}] sparse Q8 KV across tiles, cosine={cos:.6f}, "
          f"{sum(a == b for a, b in zip(ids, ref_ids))}/16 tokens vs non-flash")
    return ok


def test_kv_q4(engine: Path, model: Path, tmp: Path, ref_map: dict):
    """Verify Q4_0 KV cache produces finite logits with high cosine similarity vs FP32 reference."""
    ok = True
    for name in ("short dense", "sparse attention in the prompt", "prompt of 160 tokens"):
        prompt, cpu_ids, cpu_logits = ref_map[name]
        ids, logits, _, err = run_engine(engine, model, prompt, len(cpu_ids), "gpu", tmp / "q4.bin",
                                         {"TINTERO_QWEN4_KV_Q4": "1", **NO_DENSE_Q8})
        finite = bool(np.all(np.isfinite(logits)))
        denom = float(np.linalg.norm(cpu_logits) * np.linalg.norm(logits))
        cos = float(np.dot(cpu_logits, logits) / denom) if denom > 0 else 0.0
        case_ok = finite and cos > 0.99 and len(ids) == len(cpu_ids)
        print(f"[{'PASS' if case_ok else 'FAIL'}] {name} (Q4_0 KV cache): "
              f"cosine={cos:.5f}, {sum(a == b for a, b in zip(cpu_ids, ids))}/{len(cpu_ids)} tokens")
        if not case_ok:
            print("  stderr:", err.strip())
            ok = False
    return ok


def detect_gpu_cc_major() -> int:
    """Return the first GPU's major compute capability, or 0 if unavailable."""
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=compute_cap", "--format=csv,noheader"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return int(out.splitlines()[0].split(".")[0]) if out else 0
    except Exception:
        return 0


def test_dense_q8(engine: Path, tmp: Path, single: Path, draft: Path, dflash: Path,
                  extra_model: Path, lowbit_model: Path, lowbit_draft: Path,
                  ref_map: dict, extra_refs: dict):
    """Verify default and explicit Q8_1 dense/MoE/MMA paths stay close to the FP32 reference."""
    ok = True
    require_active = detect_gpu_cc_major() >= 8
    dump_q8 = tmp / "dense_q8.bin"
    dump_cmp = tmp / "dense_q8_cmp.bin"

    # (case_name, model, ref_entry, label, settings, mode, head, check_active_vs_off, check_default_eq_on)
    cases = [
        ("short dense", single, ref_map["short dense"], "Q8_1 default", {}, "gpu", None, True, True),
        ("short dense", single, ref_map["short dense"], "Q8_1 default, no graph", {}, "gpu_nograph", None, False, False),
        ("short dense", single, ref_map["short dense"], "Q8_1 expert cache",
         {"TINTERO_QWEN4_DENSE_Q8": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, "gpu", None, False, False),
        ("short dense", single, ref_map["short dense"], "Q8_1 MTP drafts, fast verify",
         {"TINTERO_QWEN4_DENSE_Q8": "1", **FAST_VERIFY}, "gpu", draft, False, False),
        ("short dense", single, ref_map["short dense"], "Q8_1 MTP drafts x3, expert cache, fast verify",
         {"TINTERO_QWEN4_DENSE_Q8": "1", **FAST_VERIFY, "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "4"},
         "gpu", draft, False, False),
        ("short dense", single, ref_map["short dense"], "Q8_1 DFlash2 drafts",
         {"TINTERO_QWEN4_DENSE_Q8": "1"}, "gpu", dflash, False, False),
        ("sparse attention in the prompt", single, ref_map["sparse attention in the prompt"],
         "Q8_1 MoE MMA default", {}, "gpu", None, True, True),
        ("sparse attention in the prompt", single, ref_map["sparse attention in the prompt"],
         "Q8_1 MoE MMA expert cache",
         {"TINTERO_QWEN4_DENSE_Q8": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, "gpu", None, False, False),
        ("prompt of 160 tokens", single, ref_map["prompt of 160 tokens"],
         "Q8_1 MoE MMA 160", {"TINTERO_QWEN4_DENSE_Q8": "1"}, "gpu", None, False, False),
        ("extra quants dense", extra_model, extra_refs["extra quants dense"],
         "Q8_1 IQ4_XS/Q4_K default", {}, "gpu", None, True, True),
        ("extra quants dense", extra_model, extra_refs["extra quants dense"],
         "Q8_1 IQ4_XS/Q4_K expert cache",
         {"TINTERO_QWEN4_DENSE_Q8": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, "gpu", None, False, False),
        ("extra quants sparse", extra_model, extra_refs["extra quants sparse"],
         "Q8_1 IQ4_XS/IQ3_XXS MMA default", {}, "gpu", None, True, True),
        ("extra quants sparse", extra_model, extra_refs["extra quants sparse"],
         "Q8_1 IQ4_XS/IQ3_XXS MMA expert cache",
         {"TINTERO_QWEN4_DENSE_Q8": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, "gpu", None, False, False),
        ("low-bit IQ dense", lowbit_model, extra_refs["low-bit IQ dense"],
         "Q8_1 low-bit dense", {"TINTERO_QWEN4_DENSE_Q8": "1"}, "gpu", None, False, False),
        ("low-bit IQ dense", lowbit_model, extra_refs["low-bit IQ dense"],
         "Q8_1 low-bit MTP expert cache, fast verify",
         {"TINTERO_QWEN4_DENSE_Q8": "1", **FAST_VERIFY, "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, "gpu", lowbit_draft, False, False),
        ("low-bit IQ sparse", lowbit_model, extra_refs["low-bit IQ sparse"],
         "Q8_1 low-bit MMA default", {}, "gpu", None, True, True),
        ("low-bit IQ long prompt", lowbit_model, extra_refs["low-bit IQ long prompt"],
         "Q8_1 low-bit MMA 132", {"TINTERO_QWEN4_DENSE_Q8": "1"}, "gpu", None, False, False),
    ]

    for name, model, (prompt, cpu_ids, cpu_logits), label, settings, mode, head, check_active, check_default in cases:
        ids, logits, _, err = run_engine(engine, model, prompt, len(cpu_ids), mode, dump_q8, settings, head)
        finite = bool(np.all(np.isfinite(logits)))
        cpu_norm = float(np.linalg.norm(cpu_logits))
        denom = float(cpu_norm * np.linalg.norm(logits))
        cos = float(np.dot(cpu_logits, logits) / denom) if denom > 0 else 0.0
        rel_l2 = float(np.linalg.norm(cpu_logits - logits) / cpu_norm) if cpu_norm > 0 else float("inf")
        worst = float(np.abs(cpu_logits - logits).max())
        problems = []
        if not finite or len(ids) != len(cpu_ids):
            problems.append("non-finite logits or short generation")
        if cos <= 0.99:
            problems.append(f"cosine {cos:.5f} <= 0.99")
        if rel_l2 >= 0.15:
            problems.append(f"rel L2 {rel_l2:.4f} >= 0.15")
        if worst >= 1.6:
            problems.append(f"max logit diff {worst:.2e} >= 1.6")
        if check_default:
            on_ids, on_logits, _, _ = run_engine(engine, model, prompt, len(cpu_ids), mode, dump_cmp,
                                                 {**settings, "TINTERO_QWEN4_DENSE_Q8": "1"}, head)
            if ids != on_ids or not np.array_equal(logits, on_logits):
                problems.append("default unset did not match TINTERO_QWEN4_DENSE_Q8=1")
        if check_active and require_active:
            _, off_logits, _, _ = run_engine(engine, model, prompt, len(cpu_ids), mode, dump_cmp,
                                             {**settings, "TINTERO_QWEN4_DENSE_Q8": "0"}, head)
            if np.array_equal(logits, off_logits):
                problems.append("Q8_1 path did not change logits vs TINTERO_QWEN4_DENSE_Q8=0")
        case_ok = not problems
        print(f"[{'PASS' if case_ok else 'FAIL'}] {name} ({label}): "
              f"cosine={cos:.5f}, rel_l2={rel_l2:.4f}, max logit difference {worst:.2e}, "
              f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{len(cpu_ids)} tokens")
        if not case_ok:
            for p in problems:
                print(f"  {p}")
            if err.strip():
                print("  stderr:", err.strip())
            ok = False
    return ok

def concurrent_width(log: str, info: dict, settings: dict):
    """Check the verification mode the engine reports and return the widest round that mode traced.

    Exact MTP verifies each slot separately, so it reports how many it scheduled together.
    """
    if not info.get("mtp"):
        return max(map(int, re.findall(r"gpu_batch_width=(\d+)", log)), default=0)
    fast = settings.get("TINTERO_QWEN4_VERIFY_DECODE_MATH") == "0" and info["active_slots"] <= 2
    mode = "fast" if fast else "exact"
    if info.get("mtp_verify") != mode:
        print(f"  expected {mode} MTP verification, got {info.get('mtp_verify')}")
        return 0
    pattern = r"qwen4 verify: gpu_batch_width=(\d+)" if fast else \
        r"qwen4 verify: scheduled_width=(\d+) mode=exact-per-slot"
    return max(map(int, re.findall(pattern, log)), default=0)


def test_batch_spec(engine: Path, model: Path, draft: Path, tmp: Path, label: str, settings: dict,
                    prompts: list[list[int]], gen: int = 20):
    """Concurrent batched speculative decoding (MTP or DFlash2) matches serial token-for-token."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.server import StrataEngine

    def run_set(batch_width: int, sampling: dict):
        log = tmp / f"batch-spec-{label.replace(' ', '_')}-b{batch_width}.log"
        log.unlink(missing_ok=True)
        env = {**os.environ, "TINTERO_QWEN4_BATCH": str(batch_width), "TINTERO_QWEN4_BATCH_TRACE": "1",
               "TINTERO_QWEN4_PREFIX": "1", **settings}
        args = ["--model", str(model), "--max-context", "320", "--draft", str(draft)]
        eng = StrataEngine(str(engine), args, log=str(log), env=env)
        try:
            info = dict(eng.info)
            if batch_width > 1:
                if eng.multi < batch_width or info.get("active_slots", 1) < batch_width:
                    raise RuntimeError(f"expected active_slots>={batch_width}, got multi={eng.multi} info={info}")
                if not (info.get("mtp") or info.get("dflash")):
                    raise RuntimeError(f"expected mtp or dflash enabled in batch mode, got {info}")

            def one(ids, gate=None):
                toks = []
                for tok in eng.generate(ids, gen, sampling, threading.Event()):
                    if tok is not None:
                        toks.append(int(tok))
                        if gate is not None:
                            gate.set()
                return toks, dict(eng.last)

            if batch_width == 1:
                res = [one(p) for p in prompts]
            else:
                first_tok = threading.Event()
                with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
                    f0 = pool.submit(one, prompts[0], first_tok)
                    first_tok.wait(timeout=30)
                    rest = [pool.submit(one, p) for p in prompts[1:]]
                    res = [f0.result(), *(f.result() for f in rest)]
            return res, info, log.read_text(encoding="utf-8", errors="replace")
        finally:
            eng.close()

    greedy = {"temperature": 0, "seed": 7}
    serial, _, _ = run_set(1, greedy)
    batched, info, log_text = run_set(len(prompts), greedy)
    peak = concurrent_width(log_text, info, settings)
    ok = True
    for i, ((s_toks, _), (b_toks, b_last)) in enumerate(zip(serial, batched)):
        if s_toks != b_toks:
            print(f"[FAIL] batched {label} slot {i}: serial={s_toks} batched={b_toks}")
            ok = False
        if b_last.get("drafts_offered", 0) <= 0:
            print(f"[FAIL] batched {label} slot {i}: no drafts offered ({b_last})")
            ok = False
    if peak < 2:
        print(f"[FAIL] batched {label}: never verified two slots in one round (peak_width={peak})")
        ok = False
    if ok:
        print(f"[PASS] batched {label} (B={len(prompts)}, peak_width={peak}, "
              f"mtp={info.get('mtp')}, dflash={info.get('dflash')})")
    return ok


def test_batch_wide(engine: Path, model: Path, draft: Path, dflash: Path, tmp: Path):
    """Validate >8 active sequences (10-16): parity with/without drafter, cancel, parking, VRAM admission."""
    from concurrent.futures import ThreadPoolExecutor
    import shutil
    import threading
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.server import StrataEngine

    prompts = [[((i * 7 + j * 13 + 3) % 118) + 1 for j in range(12 + (i % 5) * 6)] for i in range(16)]
    greedy = {"temperature": 0, "seed": 7}
    gen = 28

    def run_engine_batch(batch_width: int, req_prompts: list[list[int]], settings: dict,
                         drafter: Path | None = None, ctx: int = 320,
                         cancel_map: dict[int, int] | None = None, stagger: bool = True,
                         tag: str = "wide"):
        log = tmp / f"batch-{tag}-b{batch_width}.log"
        log.unlink(missing_ok=True)
        env = {**os.environ, "TINTERO_QWEN4_BATCH": str(batch_width), "TINTERO_QWEN4_BATCH_TRACE": "1",
               "TINTERO_QWEN4_PREFIX": "1", **settings}
        args = ["--model", str(model), "--max-context", str(ctx), "--eos", "999999"]
        if drafter is not None:
            args += ["--draft", str(drafter)]
        eng = StrataEngine(str(engine), args, log=str(log), env=env)
        try:
            info = dict(eng.info)

            def one(idx: int, ids: list[int], gate: threading.Event | None = None):
                cancel = threading.Event()
                cancel_at = (cancel_map or {}).get(idx)
                toks = []
                for tok in eng.generate(ids, gen, greedy, cancel):
                    if tok is not None:
                        toks.append(int(tok))
                        if gate is not None:
                            gate.set()
                        if cancel_at is not None and len(toks) == cancel_at:
                            cancel.set()
                return toks, dict(eng.last)

            if batch_width == 1 or not stagger:
                if batch_width == 1:
                    res = [one(i, p) for i, p in enumerate(req_prompts)]
                else:
                    with ThreadPoolExecutor(max_workers=len(req_prompts)) as pool:
                        futs = [pool.submit(one, i, p) for i, p in enumerate(req_prompts)]
                        res = [f.result() for f in futs]
            else:
                first_tok = threading.Event()
                with ThreadPoolExecutor(max_workers=len(req_prompts)) as pool:
                    f0 = pool.submit(one, 0, req_prompts[0], first_tok)
                    first_tok.wait(timeout=30)
                    rest = [pool.submit(one, i, p) for i, p in enumerate(req_prompts[1:], 1)]
                    res = [f0.result(), *(f.result() for f in rest)]
            return res, info, log.read_text(encoding="utf-8", errors="replace"), eng.multi
        finally:
            eng.close()

    ok = True
    serial_nodraft, _, _, _ = run_engine_batch(1, prompts, {"TINTERO_QWEN4_MTP": "0"}, tag="serial-nodraft")
    serial_mtp, _, _, _ = run_engine_batch(1, prompts[:12], {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_MTP_STEPS": "3"},
                                           drafter=draft, tag="serial-mtp")
    serial_dflash, _, _, _ = run_engine_batch(1, prompts[:12], {"TINTERO_QWEN4_FP32": "0"},
                                              drafter=dflash, tag="serial-dflash")

    fast_mtp = {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_MTP_STEPS": "3", **FAST_VERIFY}
    serial_fast, _, _, _ = run_engine_batch(1, prompts[:12], fast_mtp, drafter=draft, tag="serial-mtp-fast")

    for label, width, ref, settings, drafter, need_draft in (
        ("no-drafter rows_path B12", 12, serial_nodraft[:12], {"TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_BATCH_ROWS": "1"}, None, False),
        ("no-drafter fallback B12", 12, serial_nodraft[:12], {"TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_BATCH_ROWS": "0"}, None, False),
        ("no-drafter rows_path B16", 16, serial_nodraft, {"TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_BATCH_ROWS": "1"}, None, False),
        ("MTP B12", 12, serial_mtp, {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_MTP_STEPS": "3"}, draft, True),
        # The engine keeps exact verification above two slots, even when asked for fast.
        ("MTP B12, fast requested", 12, serial_mtp, fast_mtp, draft, True),
        # Twelve requests take turns on the two slots that fast verification allows.
        ("MTP B2, fast verify", 2, serial_fast, fast_mtp, draft, True),
        ("DFlash2 B12", 12, serial_dflash, {"TINTERO_QWEN4_FP32": "0"}, dflash, True),
    ):
        res, info, log_text, multi = run_engine_batch(width, prompts[:len(ref)], settings, drafter=drafter,
                                                      stagger=False, tag=label.replace(" ", "_"))
        peak = concurrent_width(log_text, info, settings)
        case_ok = (multi == width and info.get("active_slots") == width and peak >= min(width, 9))
        if not case_ok:
            print(f"[FAIL] wide {label}: multi={multi} active_slots={info.get('active_slots')} peak_width={peak}")
        for i, ((s_toks, _), (b_toks, b_last)) in enumerate(zip(ref, res)):
            if s_toks != b_toks:
                print(f"[FAIL] wide {label} slot {i}: serial={s_toks} batched={b_toks}")
                case_ok = False
                break
            if need_draft and b_last.get("drafts_offered", 0) <= 0:
                print(f"[FAIL] wide {label} slot {i}: no drafts offered ({b_last})")
                case_ok = False
                break
        if case_ok:
            print(f"[PASS] wide {label} (active={info.get('active_slots')}, peak_width={peak})")
        ok &= case_ok

    # Directed cancellation under B=12 followed by slot reuse.
    cancel_map = {1: 3, 4: 4, 8: 2, 11: 5}
    log_c = tmp / "batch-wide-cancel-b12.log"
    log_c.unlink(missing_ok=True)
    eng = StrataEngine(str(engine), ["--model", str(model), "--max-context", "320", "--eos", "999999"], log=str(log_c),
                       env={**os.environ, "TINTERO_QWEN4_BATCH": "12", "TINTERO_QWEN4_MTP": "0",
                            "TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_BATCH_TRACE": "1"})
    try:
        def one_c(idx: int, ids: list[int], cancel_at: int | None):
            cancel = threading.Event()
            toks = []
            for tok in eng.generate(ids, gen, greedy, cancel):
                if tok is not None:
                    toks.append(int(tok))
                    if cancel_at is not None and len(toks) == cancel_at:
                        cancel.set()
            return toks, dict(eng.last)

        with ThreadPoolExecutor(max_workers=12) as pool:
            futs = [pool.submit(one_c, i, prompts[i], cancel_map.get(i)) for i in range(12)]
            c_res = [f.result() for f in futs]
        cancel_ok = True
        for i, (toks, last) in enumerate(c_res):
            if i in cancel_map:
                if len(toks) != cancel_map[i] or last.get("finish") != "cancel":
                    print(f"[FAIL] wide cancel slot {i}: len={len(toks)} finish={last.get('finish')}")
                    cancel_ok = False
            elif toks != serial_nodraft[i][0]:
                print(f"[FAIL] wide cancel survivor {i}: got {toks} expected {serial_nodraft[i][0]}")
                cancel_ok = False
        # Reuse slots with fresh prompts 12..15 after cancellation.
        with ThreadPoolExecutor(max_workers=4) as pool:
            reuse_res = [f.result() for f in [pool.submit(one_c, i, prompts[i], None) for i in range(12, 16)]]
        for idx, (toks, _) in enumerate(reuse_res, 12):
            if toks != serial_nodraft[idx][0]:
                print(f"[FAIL] wide cancel reuse prompt {idx}: got {toks} expected {serial_nodraft[idx][0]}")
                cancel_ok = False
        print(f"[{'PASS' if cancel_ok else 'FAIL'}] wide B=12 directed cancellation and slot reuse")
        ok &= cancel_ok
    finally:
        eng.close()

    # Prefix parking and restoration with >8 active slots (10 active, 16 cached, 14 distinct prompts).
    log_p = tmp / "batch-wide-park-b10.log"
    log_p.unlink(missing_ok=True)
    eng = StrataEngine(str(engine), ["--model", str(model), "--max-context", "320", "--eos", "999999"], log=str(log_p),
                       env={**os.environ, "TINTERO_QWEN4_BATCH": "10", "TINTERO_QWEN4_CACHE_SLOTS": "16",
                            "TINTERO_QWEN4_SLOT_PARK_MIB": "128", "TINTERO_QWEN4_MTP": "0",
                            "TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_BATCH_TRACE": "1"})
    try:
        park_ok = (eng.info.get("active_slots") == 10 and eng.info.get("cache_slots") == 16)
        def gen_one(ids):
            toks = [int(t) for t in eng.generate(ids, gen, greedy, threading.Event()) if t is not None]
            return toks, dict(eng.last)

        # Fill all 10 resident slots, then run 4 more prompts to force 4 parks, then replay the first 4 to force restores.
        for i in range(14):
            toks, _ = gen_one(prompts[i])
            if toks != serial_nodraft[i][0]:
                print(f"[FAIL] wide park prime {i}: mismatch")
                park_ok = False
                break
        restored_hits = 0
        for i in range(4):
            toks, last = gen_one(prompts[i])
            if toks != serial_nodraft[i][0]:
                print(f"[FAIL] wide park replay {i}: mismatch")
                park_ok = False
                break
            if last.get("reused", 0) > 0:
                restored_hits += 1
        p_log = log_p.read_text(encoding="utf-8", errors="replace")
        parked_events = re.findall(r"parked_bytes=(\d+)", p_log)
        restored_events = re.findall(r"restored_bytes=(\d+)", p_log)
        if not parked_events or not restored_events or restored_hits < 4:
            print(f"[FAIL] wide park/restore: parked={len(parked_events)} restored={len(restored_events)} reused={restored_hits}")
            park_ok = False
        print(f"[{'PASS' if park_ok else 'FAIL'}] wide B=10 prefix parking & restore "
              f"(parked={len(parked_events)}, restored={len(restored_events)})")
        ok &= park_ok
    finally:
        eng.close()

    # Automatic VRAM-pressure slot reduction when requesting 16 active slots.
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            free_mib = int(subprocess.check_output(
                [smi, "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                text=True, timeout=5, stderr=subprocess.DEVNULL,
            ).strip().splitlines()[0])
            # Build a ctx_len=131072 mini model (~268 MiB KV per additional slot) so VRAM headroom
            # cleanly reduces admission from 16 to an intermediate count (and down to 1 under tighter reserve).
            vram_dir = tmp / "wide_vram_ctx"
            vram_dir.mkdir(exist_ok=True)
            long_model, _, _ = build_mini_qwen4(vram_dir, ctx_len=131072)

            def run_vram_case(reserve_mib: int, tag: str):
                log_vp = tmp / f"batch-{tag}.log"
                log_vp.unlink(missing_ok=True)
                try:
                    eng_vp = StrataEngine(
                        str(engine), ["--model", str(long_model), "--max-context", "131072", "--eos", "999999"],
                        log=str(log_vp),
                        env={**os.environ, "TINTERO_QWEN4_BATCH": "16", "TINTERO_QWEN4_MTP": "0",
                             "TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_PREFILL_CHUNK": "64",
                             "TINTERO_QWEN4_VRAM_RESERVE_MIB": str(reserve_mib)},
                    )
                except Exception as e:
                    tail = log_vp.read_text(encoding="utf-8", errors="replace") if log_vp.exists() else ""
                    raise RuntimeError(f"{tag} startup failed ({e}): {tail.strip()}") from e
                try:
                    admitted = eng_vp.info.get("active_slots", 1)
                    with ThreadPoolExecutor(max_workers=4) as pool:
                        vp_res = [f.result() for f in [
                            pool.submit(lambda ids=p: [int(t) for t in eng_vp.generate(ids, gen, greedy, threading.Event()) if t is not None])
                            for p in prompts[:4]
                        ]]
                finally:
                    eng_vp.close()
                return admitted, vp_res, log_vp.read_text(encoding="utf-8", errors="replace")

            # 1) Partial pressure: leave ~2000 MiB below free_mib so ~5-7 of 16 slots are admitted.
            reserve_mid = max(256, free_mib - 2000)
            admitted_mid, vp_mid, log_mid = run_vram_case(reserve_mid, "vram-pressure-mid")
            # 2) Tight pressure: leave ~650 MiB below free_mib so configure_slots scales down to 1 of 16.
            reserve_min = max(256, free_mib - 650)
            admitted_1, vp_1, log_1 = run_vram_case(reserve_min, "vram-pressure-min")

            vram_ok = (1 < admitted_mid < 16 and "VRAM admits" in log_mid and
                       admitted_1 == 1 and "VRAM admits 1 of 16" in log_1)
            for i in range(4):
                if vp_mid[i] != serial_nodraft[i][0] or vp_1[i] != serial_nodraft[i][0]:
                    print(f"[FAIL] wide VRAM pressure slot {i}: parity mismatch")
                    vram_ok = False
                    break
            print(f"[{'PASS' if vram_ok else 'FAIL'}] wide VRAM pressure slot reduction "
                  f"(partial={admitted_mid}/16, tight={admitted_1}/16)")
            if not vram_ok:
                print("  mid log tail:", "\n".join(log_mid.splitlines()[-5:]))
                print("  min log tail:", "\n".join(log_1.splitlines()[-5:]))
            ok &= vram_ok
        except Exception as e:
            print(f"[FAIL] wide VRAM pressure test raised: {e}")
            ok = False
    return ok


CASES = [
    # name, split GGUF, prompt, generated tokens
    ("short dense", False, [1, 5, 17, 42, 99, 3], 12),
    ("single token", False, [7], 8),
    ("dense to sparse attention while decoding", False, [(i * 5 + 1) % 120 for i in range(12)], 20),
    ("sparse attention in the prompt", False, [(i * 7 + 3) % 120 for i in range(40)], 16),
    ("prompt of 160 tokens", False, [(i * 11 + 5) % 120 for i in range(160)], 16),
    ("split GGUF", True, [(i * 7 + 3) % 120 for i in range(40)], 16),
]


def iq_experts(tensors, shift=0, q4_down=False):
    formats = (GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_S, GGML_IQ3_XXS, GGML_IQ4_XS)
    rng = np.random.default_rng(763)
    result = []
    for name, shape, typ, data in tensors:
        if name.endswith("_exps.weight"):
            layer = int(name.split(".")[1])
            typ = formats[(layer + shift + (2 if "down_exps" in name else 0)) % len(formats)]
            if q4_down and "down_exps" in name:
                typ = GGML_Q4_K
            data = make_quant_bytes(rng, shape, typ, 0.04)
        result.append((name, shape, typ, data))
    return result


def test_grouped_verify(engine: Path, tmp: Path):
    """Compare grouped IQ verification with and without the gfx1201 specialization."""
    model, _, draft = build_mini_qwen4(tmp, width=2048, ff_dim=512, n_experts=12, k_used=8,
                                       transform_tensors=iq_experts)
    return compare_verify_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_GROUPED_MOE", "grouped IQ")


def q5_attention(tensors):
    rng = np.random.default_rng(763)
    return [(name, shape, GGML_Q5_K, make_quant_bytes(rng, shape, GGML_Q5_K, 0.04))
            if name.endswith((".attn_q.weight", ".attn_output.weight")) else (name, shape, typ, data)
            for name, shape, typ, data in tensors]


def test_k_gemv_verify(engine: Path, tmp: Path):
    """Cover both K widths in Q5_K attention and Q6_K output and recurrent projections."""
    model, _, draft = build_mini_qwen4(tmp, width=2048, attn_heads=16, ssm_val_heads=32,
                                      n_experts=8, transform_tensors=q5_attention)
    return compare_verify_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_K_GEMV", "Q5_K/Q6_K")


def test_splitkv_decode(engine: Path, tmp: Path):
    """Cover empty splits, tile tails and indexed attention with more than 8 keys per split."""
    model, _, draft = build_mini_qwen4(tmp, attn_heads=16, idx_top_k=400)
    switch = "TINTERO_QWEN4_RDNA4_SPLITKV_DECODE"
    env = {"TINTERO_QWEN4_KV": "f16", "TINTERO_QWEN4_PREFIX": "0",
           "TINTERO_QWEN4_MTP_MIN_P": "0", "TINTERO_QWEN4_MTP_STEPS": "3",
           "TINTERO_QWEN4_SUFFIX_DRAFT": "0", "TINTERO_QWEN4_DRAFT_TRACE": "1"}
    lengths = (6, 193, 453)
    lines = ["GEN 12 temperature=0 " + ",".join(str((i * 7 + 3) % 120) for i in range(n))
             for n in lengths]
    ok = True
    # Four-token chunks exercise Split-KV in the prompt itself. For longer chunks
    # keep the fixture's FP32 projections on rocBLAS to avoid process-dependent
    # hipBLASLt tile choices. Never change the backend of the real model.
    for chunk in ("4", "512"):
        settings = {**env, "TINTERO_QWEN4_PREFILL_CHUNK": chunk}
        if chunk == "512":
            settings["ROCBLAS_USE_HIPBLASLT"] = "0"
        for mtp, exact in (("0", "0"), ("1", "0"), ("1", "1")):
            settings.update(TINTERO_QWEN4_MTP=mtp, TINTERO_QWEN4_VERIFY_DECODE_MATH=exact)
            head = draft if mtp == "1" else None
            _, ref = serve_requests(engine, model, lines, tmp, {**settings, switch: "0"}, head)
            _, got = serve_requests(engine, model, lines, tmp, {**settings, switch: "1"}, head)
            for n, a, b in zip(lengths, ref, got):
                if a != b:
                    print(f"  prompt={n}, differing fields: {[k for k in a if a[k] != b[k]]}")
            passed = ref == got and len(got) == len(lines) and all(
                not r["error"] and len(r["logits"]) == 128 * 4 and
                (len(r["ids"]) == 12 or r["ids"][-1:] == [127]) and
                (mtp == "0" or r["drafts"]) for r in got)
            print(f"[{'PASS' if passed else 'FAIL'}] Split-KV decode, chunk={chunk}, MTP={mtp}, decode math={exact}")
            ok &= passed
    return ok


def test_decode_projections(engine: Path, tmp: Path):
    """Exercise Q5_K/Q6_K and separate IQ3_S gate/up with and without MTP."""
    def projections(tensors):
        return iq_experts(q5_attention(tensors), shift=2)

    model, _, draft = build_mini_qwen4(tmp, width=2048, attn_heads=16, ssm_val_heads=32,
                                      ff_dim=512, n_experts=12, k_used=8, transform_tensors=projections)
    return compare_decode_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_DECODE_PROJECTIONS",
                                      "decode projections")


def test_swiglu_q8(engine: Path, tmp: Path):
    """Exercise the shared expert's 512-column Q8_0 down projection and exact fallback."""
    def shared_projections(tensors):
        rng = np.random.default_rng(413)
        result = []
        for name, shape, typ, data in tensors:
            # Keep mixed gate/up types in odd layers to exercise the two-GEMV fallback.
            if name.endswith("ffn_down_shexp.weight") or (
                    name.startswith(("blk.0.", "blk.2.")) and
                    name.endswith(("ffn_gate_shexp.weight", "ffn_up_shexp.weight"))):
                typ = GGML_Q8_0
                data = make_quant_bytes(rng, shape, typ, 0.04)
            result.append((name, shape, typ, data))
        return result

    model, _, draft = build_mini_qwen4(tmp, width=2048, sh_ff_dim=512, n_experts=8,
                                       transform_tensors=shared_projections)
    ok = compare_verify_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_SWIGLU_Q8",
                                    "shared SwiGLU Q8")
    return compare_verify_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_SHARED_GATE_UP",
                                      "shared gate/up") and ok


def test_router_aux(engine: Path, tmp: Path):
    """Exercise the padded 256-row FP32 router and the shared expert's scalar gate."""
    model, _, draft = build_mini_qwen4(tmp, width=2048, n_experts=256, k_used=8)
    return compare_decode_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_ROUTER_AUX",
                                      "router and shared gate")


def test_decode_reductions(engine: Path, tmp: Path):
    """Include separate and merged HC injections, Q8_0 verification and low-bit down projections."""
    def reductions(tensors):
        rng = np.random.default_rng(625)
        result = []
        for name, shape, typ, data in iq_experts(tensors):
            if ".hc_" in name and name.endswith(("_down.weight", "_down_inject.weight", "_up.weight")):
                typ = GGML_Q8_0
                data = make_quant_bytes(rng, shape, typ, 0.04)
            result.append((name, shape, typ, data))
        return result

    model, _, draft = build_mini_qwen4(tmp, width=2048, rank=256, ff_dim=512, n_experts=12, k_used=8,
                                      transform_tensors=reductions)
    ok = compare_decode_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_DECODE_REDUCTIONS",
                                    "decode reductions")
    # The four layers exercise both a PLE boundary and direct mixer reads.
    return compare_verify_projections(engine, tmp, model, draft, "TINTERO_QWEN4_RDNA4_HC_SUM",
                                      "HC expert sum") and ok


def compare_decode_projections(engine, tmp, model, draft, switch, label):
    lines = ["GEN 12 temperature=0 16", "GEN 24 temperature=0 1,5,17,42,99,3"]
    env = {"TINTERO_QWEN4_RDNA4_DECODE": "1", "TINTERO_QWEN4_RDNA4_K_GEMV": "1",
           "TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_PREFIX": "0"}
    _, ref = serve_requests(engine, model, lines, tmp, {**env, switch: "0"})
    _, got = serve_requests(engine, model, lines, tmp, {**env, switch: "1"})
    ok = ref == got and len(got) == len(lines) and all(
        not r["error"] and len(r["logits"]) == 128 * 4 and
        (len(r["ids"]) == n or (len(r["ids"]) >= 5 and r["ids"][-1] == 127))
        for r, n in zip(got, (12, 24)))
    print(f"[{'PASS' if ok else 'FAIL'}] {label} without MTP")
    return compare_verify_projections(engine, tmp, model, draft, switch, label) and ok


def test_recurrent_decode(engine: Path, tmp: Path):
    """Compare single-token convolution and short DeltaNet verification and rollback on gfx1201."""
    env = {"TINTERO_QWEN4_RDNA4_RECURRENT": "1", "TINTERO_QWEN4_RDNA4_DECODE": "1",
           "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_MTP_MIN_P": "0", "TINTERO_QWEN4_MTP_STEPS": "7",
           "TINTERO_QWEN4_SUFFIX_DRAFT": "0", "TINTERO_QWEN4_DRAFT_TRACE": "1"}
    lines = ["GEN 12 temperature=0 16", "GEN 24 temperature=0 1,5,17,42,99,16"]
    ok = True
    for heads in (16, 32, 48):
        model, _, draft = build_mini_qwen4(tmp, ssm_val_heads=heads)
        for mtp, exact in (("0", "0"), ("1", "0"), ("1", "1")):
            env.update(TINTERO_QWEN4_MTP=mtp, TINTERO_QWEN4_VERIFY_DECODE_MATH=exact)
            head = draft if mtp == "1" else None
            env["TINTERO_QWEN4_RDNA4_RECURRENT_DECODE"] = "0"
            _, ref = serve_requests(engine, model, lines, tmp, env, head)
            env["TINTERO_QWEN4_RDNA4_RECURRENT_DECODE"] = "1"
            _, got = serve_requests(engine, model, lines, tmp, env, head)
            passed = ref == got and len(got) == len(lines) and all(
                not r["error"] and len(r["logits"]) == 128 * 4 and
                (len(r["ids"]) == n or r["ids"][-1:] == [127])
                for r, n in zip(got, (12, 24)))
            passed &= any(len(r["ids"]) >= 4 for r in got)
            if head:
                # Require a rejection followed by another round that reads the restored state.
                passed &= any(len(ids.split(",")) > int(accepted) for r in got for line in r["drafts"][:-1]
                              for ids, accepted in re.findall(r"proposed=([0-9,]+) accepted=(\d+)", line))
            print(f"[{'PASS' if passed else 'FAIL'}] recurrent decode, heads={heads}, MTP={mtp}, decode math={exact}")
            ok &= passed
    return ok


def test_resident_top20(engine: Path, tmp: Path):
    """Alternate compact and full results on one resident gfx1201 engine per setting."""
    model, _, draft = build_mini_qwen4(tmp)
    prompt = "1,5,17,42,99,3"
    lines = [f"GEN {n} temperature=0 {prompt}" for n in (3, 4, 5)]
    lines += [f"GEN 12 temperature=0 penalty_freq=.1 {prompt}",
              f"GEN 12 temperature=.8 top_k=20 seed=42 {prompt}",
              f"GEN 24 temperature=0 {prompt}"]
    env = {"TINTERO_QWEN4_RDNA4_DECODE": "1", "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_TOP20": "1",
           "TINTERO_QWEN4_MTP_MIN_P": "0", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_SUFFIX_DRAFT": "0",
           "TINTERO_QWEN4_DRAFT_TRACE": "1"}
    ok = True
    for mtp, exact in (("0", "0"), ("1", "0"), ("1", "1")):
        env.update(TINTERO_QWEN4_MTP=mtp, TINTERO_QWEN4_VERIFY_DECODE_MATH=exact)
        head = draft if mtp == "1" else None
        env.update(TINTERO_QWEN4_RDNA4_PINNED_TOP20="0", TINTERO_QWEN4_VERIFY_LATENCY_MS="0",
                   TINTERO_QWEN4_RDNA4_TOP20="0")
        _, ref = serve_requests(engine, model, lines, tmp, env, head)
        env["TINTERO_QWEN4_RDNA4_TOP20"] = "1"
        _, wave = serve_requests(engine, model, lines, tmp, env, head)
        quiet = "Qwen4 verify pos=" not in (tmp / "serve.err").read_text()
        env.update(TINTERO_QWEN4_RDNA4_PINNED_TOP20="1", TINTERO_QWEN4_VERIFY_LATENCY_MS="0.001")
        _, got = serve_requests(engine, model, lines, tmp, env, head)
        log = (tmp / "serve.err").read_text()
        traces = re.findall(r"Qwen4 verify pos=\d+ rows=(\d+) compact=(\d) .*?gpu_ms=([\d.]+)", log)
        passed = quiet and ref == wave == got and len(got) == len(lines) and all(
            not r["error"] and len(r["logits"]) == 128 * 4 and
            (len(r["ids"]) == int(line.split()[1]) or r["ids"][-1:] == [127])
            for line, r in zip(lines, got))
        if head:
            passed &= {int(n) for n, compact, ms in traces if compact == "1" and float(ms) > 0} >= {2, 3, 4}
            passed &= any(compact == "0" for _, compact, _ in traces)
        else:
            passed &= not traces
        print(f"[{'PASS' if passed else 'FAIL'}] resident top-20, MTP={mtp}, decode math={exact}, timed graphs={len(traces)}")
        ok &= passed
    return ok


def test_halo_verify(engine: Path, tmp: Path):
    """Match strict MTP outputs and proposals through short and repeated verification rounds."""
    def projections(tensors):
        rng = np.random.default_rng(413)
        result = []
        for name, shape, typ, data in iq_experts(q5_attention(tensors), shift=1):
            if name.endswith(("_shexp.weight", "_down_inject.weight", "hc_attn_up.weight", "hc_ffn_up.weight")):
                if not name.endswith("gate_inp_shexp.weight"):
                    typ = GGML_Q8_0
                    data = make_quant_bytes(rng, shape, typ, 0.04)
            result.append((name, shape, typ, data))
        return result

    model, _, draft = build_mini_qwen4(tmp, width=2048, rank=256, ff_dim=512, sh_ff_dim=512,
                                       n_experts=12, k_used=8, attn_heads=16, ssm_val_heads=32,
                                       merged_recurrent=True, transform_tensors=projections)
    env = dict(TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_VERIFY_DECODE_MATH="1", TINTERO_QWEN4_BATCH="1",
               TINTERO_QWEN4_MTP_STEPS="7", TINTERO_QWEN4_MTP_MIN_P="0", TINTERO_QWEN4_PREFIX="0",
               TINTERO_QWEN4_SUFFIX_DRAFT="0", TINTERO_QWEN4_DRAFT_TRACE="1", TINTERO_QWEN4_SPEC_STATS="1")
    lengths = (3, 4, 5, 6, 7, 8, 9, 24)
    lines = [f"GEN {n} temperature=0 1,5,17,42,99,3" for n in lengths]
    env["TINTERO_QWEN4_HALO_VERIFY"] = "0"
    _, ref = serve_requests(engine, model, lines, tmp, env, draft)
    env["TINTERO_QWEN4_HALO_VERIFY"] = "1"
    _, got = serve_requests(engine, model, lines, tmp, env, draft)
    ok = "gfx1151 fused verification" in (tmp / "serve.err").read_text()
    for n, a, b in zip(lengths, ref, got, strict=True):
        first = re.search(r"proposed=([0-9,]+)", b["drafts"][0]) if b["drafts"] else None
        passed = (a == b and not b["error"] and len(b["ids"]) == n and len(b["logits"]) == 128 * 4
                  and first is not None and len(first.group(1).split(",")) == min(7, n - 2))
        print(f"[{'PASS' if passed else 'FAIL'}] gfx1151 strict MTP, length={n}")
        ok &= passed
    return ok


def test_halo_iq3(engine, tmp):
    """Report greedy drift against the ordinary grouped projection, never silently accept it."""
    model, _, draft = build_mini_qwen4(tmp, width=2048, ff_dim=512, n_experts=12, k_used=8,
                                       transform_tensors=iq_experts)
    lines = ["GEN 32 temperature=0 " + ",".join(str((j * 7 + 3) % 120) for j in range(n))
             for n in (13, 64, 259)]
    env = dict(TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_VERIFY_DECODE_MATH="0",
               TINTERO_QWEN4_MTP_STEPS="5", TINTERO_QWEN4_MTP_MIN_P="0",
               TINTERO_QWEN4_SUFFIX_DRAFT="0", TINTERO_QWEN4_PREFIX="0",
               TINTERO_QWEN4_SPEC_STATS="1", TINTERO_QWEN4_MTP_IQ3_DOWN="0")
    _, control = serve_requests(engine, model, lines, tmp, env, draft)
    env["TINTERO_QWEN4_MTP_IQ3_DOWN"] = "1"
    _, candidate = serve_requests(engine, model, lines, tmp, env, draft)
    log = (tmp / "serve.err").read_text()
    ok = bool(re.search(r"iq3_dispatches=[1-9]", log)) and len(control) == len(candidate) == len(lines)
    for i, (a, b) in enumerate(zip(control, candidate)):
        ok &= not a["error"] and not b["error"] and bool(a["drafted"]) and bool(b["drafted"])
        ok &= a["logits"] == b["logits"] and bool(a["logits"]) and a["ids"] == b["ids"]
        if a["ids"] != b["ids"]:
            first = next((j for j, pair in enumerate(zip(a["ids"], b["ids"])) if pair[0] != pair[1]),
                         min(len(a["ids"]), len(b["ids"])))
            print(f"IQ3 prompt {i} diverged at token {first + 1}")
    print(f"[{'PASS' if ok else 'FAIL'}] gfx1151 IQ3_XXS grouped down")
    return ok


def test_resident_mtp_graph(engine: Path, tmp: Path):
    """Compare every draft and committed token across resident gfx1151 graph replays."""
    # Zeroing most rows creates thousands of ties at the proxy cutoff.
    # Atomic collection then changes the draft even across two eager runs.
    build_mini_qwen4(tmp, vocab=4096)
    model = tmp / "mini-qwen4-emb-mtp.gguf"
    lines = ["GEN 32 temperature=0 " + ",".join(str((i * 13 + n) % 4096) for i in range(n))
             for n in (13, 128, 259, 13)]
    env = {"TINTERO_QWEN4_MTP": "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_MTP_MIN_P": "0",
           "TINTERO_QWEN4_DRAFT_PROXY": "1", "TINTERO_QWEN4_DRAFT_PROXY_K": "128",
           "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_SUFFIX_DRAFT": "0",
           "TINTERO_QWEN4_DRAFT_TRACE": "1", "TINTERO_QWEN4_SPEC_STATS": "1"}
    env.update(TINTERO_QWEN4_MTP_HYBRID="0", TINTERO_QWEN4_MTP_ADAPTIVE="0", TINTERO_QWEN4_MTP_DIRECT="0",
               TINTERO_QWEN4_MTP_FIXED_CHAIN="0", TINTERO_QWEN4_MTP_GRAPH="0",
               TINTERO_QWEN4_PLE_MTP_HINTS="0", TINTERO_QWEN4_HOST_EMBD="0")
    ok = True
    for threshold in ("0", "0.75"):
        env["TINTERO_QWEN4_MTP_MIN_P"] = threshold
        _, eager = serve_requests(engine, model, lines, tmp, env)
        for capture, fixed, direct, hybrid in ((0, 0, 0, 0), (1, 0, 0, 0), (0, 0, 1, 0), (1, 1, 0, 0),
                                                (1, 1, 1, 0), (1, 0, 0, 1), (1, 0, 1, 1)):
            settings = dict(env, TINTERO_QWEN4_MTP_GRAPH=str(capture), TINTERO_QWEN4_MTP_FIXED_CHAIN=str(fixed),
                            TINTERO_QWEN4_MTP_DIRECT=str(direct), TINTERO_QWEN4_MTP_HYBRID=str(hybrid))
            _, graph = serve_requests(engine, model, lines, tmp, settings)
            log = (tmp / "serve.err").read_text()
            stats = re.search(r"resident MTP graph: (\d+) launches, (\d+) first launches, (\d+) replays", log)
            launches, first, replays = map(int, stats.groups()) if stats else (0, 0, 0)
            work = re.search(r"MTP work: fixed_chains=(\d+) fixed_steps=(\d+) direct_picks=(\d+)", log)
            chains, steps, picks = map(int, work.groups()) if work else (0, 0, 0)
            passed = (not capture or (first > 0 and replays > 0 and launches == first + replays))
            passed &= (not fixed or steps > chains > 0) and (not direct or picks > 0)
            if hybrid:
                key = "hybrid_tails" if threshold == "0" else "hybrid_stops"
                passed &= bool(re.search(key + r"=[1-9]", log))
            passed &= eager == graph and len(graph) == len(lines) and all(
                not r["error"] and not r["reused"] and len(r["ids"]) == 32 and len(r["logits"]) == 4096 * 4
                and r["drafts"] for r in graph)
            print(f"[{'PASS' if passed else 'FAIL'}] MTP min_p={threshold} graph={capture} direct={direct} "
                  f"fixed={fixed} hybrid={hybrid} chains={chains} replays={replays}")
            ok &= passed
    return ok


def test_resident_graph_reuse(engine: Path, tmp: Path):
    """Grow sparse attention scratch across requests without replacing verification graphs."""
    model, _, draft = build_mini_qwen4(tmp)
    # One full chunk already uses sparse attention. Cross two more chunk
    # boundaries, exercise a partial tail and return to the original length.
    lengths = (128, 256, 384, 451, 128)
    lines = ["GEN 12 temperature=0 " + ",".join(str((i * 7 + 3) % 120) for i in range(n)) for n in lengths]
    env = {"TINTERO_QWEN4_RDNA4_DECODE": "1", "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_PREFILL_CHUNK": "128",
           "TINTERO_QWEN4_MTP": "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_MTP_MIN_P": "0",
           "TINTERO_QWEN4_SUFFIX_DRAFT": "0", "TINTERO_QWEN4_DRAFT_TRACE": "1",
           "TINTERO_QWEN4_VERIFY_LATENCY_MS": "0.001"}

    def run(reuse):
        env["TINTERO_QWEN4_RDNA4_REUSE_ATTN"] = reuse
        _, rows = serve_requests(engine, model, lines, tmp, env, draft)
        log = (tmp / "serve.err").read_text()
        events = re.findall(r"Qwen4 verify pos=(\d+) rows=(\d+) compact=\d captures=(\d+)", log)
        return rows, [(int(p), int(m), int(c)) for p, m, c in events]

    ok = True
    for exact in ("0", "1"):
        env["TINTERO_QWEN4_VERIFY_DECODE_MATH"] = exact
        ref, before = run("0")
        got, after = run("1")
        old = sum(c for p, _, c in before if p >= 256)
        new = sum(c for p, _, c in after if p >= 256)
        passed = ref == got and len(got) == len(lines) and all(
            not r["error"] and len(r["logits"]) == 128 * 4 and len(r["ids"]) == 12 and not r["reused"]
            for r in got)
        passed &= [(p, m) for p, m, _ in before] == [(p, m) for p, m, _ in after]
        passed &= {p for p, _, _ in after} >= set(lengths) and old > 0 and new == 0
        print(f"[{'PASS' if passed else 'FAIL'}] resident attention, decode math={exact}, "
              f"captures at longer prompts {old} -> {new}")
        ok &= passed
    return ok


def compare_verify_projections(engine, tmp, model, draft, switch, label):
    # After sampling the first token, leave room for one, two or three
    # proposals and a bonus token. Also check repeated verification rounds.
    lengths = (3, 4, 5, 24)
    lines = [f"GEN {n} temperature=0 1,5,17,42,99,3" for n in lengths]
    env = {"TINTERO_QWEN4_MTP": "1", "TINTERO_QWEN4_MTP_STEPS": "3", "TINTERO_QWEN4_MTP_MIN_P": "0",
           "TINTERO_QWEN4_PREFIX": "0", "TINTERO_QWEN4_SUFFIX_DRAFT": "0", "TINTERO_QWEN4_DRAFT_TRACE": "1",
           "TINTERO_QWEN4_RDNA4_DECODE": "1"}
    ok = True
    for exact in ("0", "1"):
        env["TINTERO_QWEN4_VERIFY_DECODE_MATH"] = exact
        env[switch] = "0"
        _, ref = serve_requests(engine, model, lines, tmp, env, draft)
        env[switch] = "1"
        _, got = serve_requests(engine, model, lines, tmp, env, draft)
        if len(ref) != len(lengths) or len(got) != len(lengths):
            return False
        for n, a, b in zip(lengths, ref, got):
            first = re.search(r"proposed=([0-9,]+)", b["drafts"][0]) if b["drafts"] else None
            complete = len(b["ids"]) == n or (len(b["ids"]) >= 5 and b["ids"][-1] == 127)
            passed = (a == b and not b["error"] and complete and len(b["logits"]) == 128 * 4
                      and first is not None and len(first.group(1).split(",")) == min(3, n - 2))
            print(f"[{'PASS' if passed else 'FAIL'}] {label} verification, decode math={exact}, length={n}")
            ok &= passed
    return ok


def iq_tile_models(tmp: Path):
    for offset in (0, 3):
        def routed(tensors, shift=offset, q4_down=False):
            return iq_experts(tensors, shift, q4_down)

        model, split, _ = build_mini_qwen4(tmp, transform_tensors=routed)
        # Cross the gfx1201 fused SwiGLU/Q8 threshold in both directions.
        yield f"iq-{offset}", model, split, (13, 31, 32, 63, 129, 159, 160, 161, 301), 3
        if offset == 0:
            # Top-4 routing with four experts makes each count equal to the
            # prompt length. Cover exact and partial 64-token IQ tiles.
            model, split, _ = build_mini_qwen4(tmp, transform_tensors=routed, n_experts=4)
            yield "iq-all", model, split, (64, 65, 127, 128, 129, 257), 1
            # Accumulate across two 256-column weight blocks with both
            # scale layouts. Exercise a partial, full and extra token tile.
            model, split, _ = build_mini_qwen4(tmp, transform_tensors=routed, n_experts=4, width=512)
            yield "iq-wide", model, split, (191, 192, 193), 2
            # Down reads two 256-column weight blocks on the 35B model.
            # Cross the 32-token wave boundary in the second expert tile.
            model, split, _ = build_mini_qwen4(tmp, transform_tensors=routed, n_experts=4, ff_dim=512)
            yield "iq-down", model, split, (95, 96, 97), 2
            # Q4_K down requires the Q8 sum in addition to the scale.
            model, split, _ = build_mini_qwen4(tmp, transform_tensors=lambda ts: routed(ts, q4_down=True))
            yield "iq-q4-down", model, split, (161,), 3

    # The gfx1201 tile plan requires eight routes across 256 experts.
    # Check its lower bound and tails with both resident and remapped slots.
    model, split, _ = build_mini_qwen4(tmp, transform_tensors=iq_experts, n_experts=256, k_used=8)
    yield "iq-planned", model, split, (160, 161, 257), 24

    # Top-4 routing with four experts sends every token to the IQ1_M gate/up
    # tiles. Cross both the 16-token fast path and the 64-token tile boundary.
    # A 1 MiB cache holds only 12 of the 16 experts in this smaller fixture.
    model, split, _ = build_mini_qwen4(tmp, low_bit=True, n_experts=4)
    yield "iq1_m", model, split, (15, 16, 17, 63, 64, 65, 81), 1


def compare_gpu_prompt(engine, reference, tmp, model, prompt, settings, case):
    ref, expected, _, _ = run_engine(reference, model, prompt, 8, "gpu", tmp / f"{case}-ref.bin", settings)
    ids, logits, _, _ = run_engine(engine, model, prompt, 8, "gpu", tmp / f"{case}.bin", settings)
    ok = (len(ids) == 8 and ids == ref and logits.size == 128 and np.isfinite(logits).all()
          and logits.tobytes() == expected.tobytes())
    print(f"[{'PASS' if ok else 'FAIL'}] {case} greedy IDs and bitwise prompt logits", flush=True)
    return ok


def test_flash_attention(engine: Path, reference: Path, tmp: Path):
    """Compare dense and selected attention across two builds with identical weights."""
    if engine.samefile(reference):
        raise ValueError("the flash reference must be a separate executable")
    passed = True
    for heads, dim in ((4, 256), (16, 256), (4, 128), (2, 256), (14, 256),
                       (6, 256), (8, 256), (10, 256), (12, 256)):
        top_k = 256 if heads in (6, 8, 10, 12) else 64
        model, _, _ = build_mini_qwen4(tmp, attn_heads=heads, attn_head_dim=dim, idx_top_k=top_k)
        if top_k == 256:
            # Cover three to six heads per KV head. The last selected row
            # combines eight full softmax steps and a three-token tail.
            lengths = (255, 291)
        elif dim == 128:
            lengths = (33, 131)
        elif heads in (2, 14):
            # One or seven query heads per KV head leaves a half-filled
            # pair. Exercise both scans and a selected tile with a tail.
            lengths = (33, 67, 68, 131)
        else:
            # With four tokens per pool, 67 is the last dense length.
            # At 68 the selected path handles contiguous and indexed rows.
            lengths = (17, 31, 32, 33, 63, 64, 67, 68, 129, 130, 131, 257)
        for kv in (("f16", "q8", "q4") if heads == 16 else ("f16",)):
            cases = [(n, 64 if n == 257 else 320) for n in (lengths if kv == "f16" else (33, 131))]
            if heads == 16 and kv == "f16":
                # Split four-token QSA pools after one, two or three keys.
                # Three chunks leave a carry for decode, four clear it.
                cases.extend((chunks * size, size) for size in (33, 34, 35) for chunks in (3, 4))
            for n, chunk in cases:
                prompt = [(i * 7 + 3) % 120 for i in range(n)]
                settings = {"TINTERO_QWEN4_KV": kv, "TINTERO_QWEN4_NO_FLASH_ATTN": "0",
                            "TINTERO_QWEN4_PREFILL_WINDOW": "0",
                            "TINTERO_QWEN4_PREFILL_CHUNK": str(chunk)}
                case = f"flash-{heads}-{dim}-{kv}-{n}"
                passed &= compare_gpu_prompt(engine, reference, tmp, model, prompt, settings, case)
    return passed


def test_iq_tiles(engine: Path, reference: Path, tmp: Path):
    """Compare IQ expert tiles against an earlier GPU build with identical quantization."""
    if engine.samefile(reference):
        raise ValueError("the IQ reference must be a separate executable")
    passed = True
    for label, model, split, lengths, cache_mib in iq_tile_models(tmp):
        for n in lengths:
            prompt = [(i * 11 + 5) % 120 for i in range(n)]
            for cached in (False, True):
                # Force tiled gate/up below the usual 160-token threshold.
                settings = {"TINTERO_QWEN4_DENSE_Q8": "1", "TINTERO_QWEN4_MOE_MMA_GATE_MIN_M": "2",
                            "TINTERO_QWEN4_MOE_MMA_MIN_M": "12", "TINTERO_QWEN4_MOE_FP16": "0",
                            "TINTERO_QWEN4_PREFILL_WINDOW": "256" if n == 301 else "0",
                            "TINTERO_QWEN4_PREFILL_CHUNK": "64" if n == 301 else "320"}
                if cached:
                    settings["TINTERO_QWEN4_EXPERT_CACHE_MIB"] = str(cache_mib)
                case = f"{label}-{n}-{int(cached)}"
                gguf = split if cached else model
                passed &= compare_gpu_prompt(engine, reference, tmp, gguf, prompt, settings, case)
    return passed


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("engine", type=Path, help="path/to/tintero")
    references = parser.add_mutually_exclusive_group()
    references.add_argument("--two-gpu", action="store_true",
                            help="compare two CUDA GPUs with one on a generated four-layer MoE")
    references.add_argument("--iq-reference", type=Path,
                            help="run only the IQ tile comparisons against this reference GPU executable")
    references.add_argument("--grouped-verify", action="store_true",
                            help="compare grouped IQ projections at two to four verification tokens on gfx1201")
    references.add_argument("--k-gemv-verify", action="store_true",
                            help="compare Q5_K and Q6_K projections at two to four verification tokens on gfx1201")
    references.add_argument("--splitkv-decode", action="store_true",
                            help="compare FP16 Split-KV attention with and without MTP on gfx1201")
    references.add_argument("--resident-top20", action="store_true",
                            help="compare pinned and pageable results and check verify timing on gfx1201")
    references.add_argument("--recurrent-decode", action="store_true",
                            help="compare single-token and speculative recurrent decode on gfx1201")
    references.add_argument("--decode-projections", action="store_true",
                            help="compare Q5_K, Q6_K and IQ expert projections with and without MTP on gfx1201")
    references.add_argument("--decode-reductions", action="store_true",
                            help="compare HC mixing and IQ expert reduction with and without MTP on gfx1201")
    references.add_argument("--router-aux", action="store_true",
                            help="compare FP32 router and shared gate with and without MTP on gfx1201")
    references.add_argument("--swiglu-q8", action="store_true",
                            help="compare shared-expert gate/up fusion and SwiGLU Q8 packing on gfx1201")
    references.add_argument("--halo-suffix", action="store_true", help="check gfx1151 suffix rollback")
    references.add_argument("--halo-verify", action="store_true", help="compare gfx1151 fused MTP verification")
    references.add_argument("--halo-iq3", action="store_true", help="check gfx1151 IQ3_XXS down projection")
    references.add_argument("--resident-mtp-graph", action="store_true",
                            help="compare resident MTP graph replays with eager drafts on gfx1151")
    references.add_argument("--resident-graph-reuse", action="store_true",
                            help="check graph reuse across increasing QSA prompt lengths on gfx1201")
    references.add_argument("--flash-reference", type=Path,
                            help="run only the FlashAttention comparisons against this reference GPU executable")
    parser.add_argument("--append-model", type=Path, help="run prompt-end checks with this Qwen4 GGUF")
    parser.add_argument("--append-max-kl", type=float, help="optional cold KL limit for --append-end")
    parser.add_argument("--append-end", action="store_true",
                        help="run only prompt-end reuse and cold prefill KL checks on the miniature model")
    parser.add_argument("--vision-model", type=Path,
                        help="Qwen4-35B-A3B GGUF: run only the image check of the prefix checkpoints")
    parser.add_argument("--vision-draft", type=Path, action="append", default=[],
                        help="also check a real MTP or DFlash2 head with --vision-model (repeatable)")
    parser.add_argument("--cpu-miss", action="store_true", help="check full, partial and cold CPU expert pools on x86-64 CUDA")
    parser.add_argument("--draft-vocab", action="store_true", help="check the MTP draft vocabulary limit")
    parser.add_argument("--window-residual", action="store_true",
                        help="check 2048-wide elastic prefill windows against chunked prefill")
    parser.add_argument("--projection", action="store_true", help="check request projection with fixture directions")
    parser.add_argument("--ple-model", type=Path,
                        help="stock Qwen4 UD-Q4_K_XL GGUF for the host PLE mapping and fallback check")
    parser.add_argument("--expert-gate-model", type=Path,
                        help="stock Qwen4 UD-Q4_K_XL GGUF for the routed gate/up input-sharing check")
    args = parser.parse_args()
    if args.vision_draft and (
        not args.vision_model or args.flash_reference or args.iq_reference or args.append_model or
        args.cpu_miss or args.draft_vocab or args.window_residual or args.projection or
        args.ple_model or args.expert_gate_model
    ):
        parser.error("--vision-draft requires the --vision-model prefix check")
    engine = args.engine.resolve()
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        if args.two_gpu:
            sys.exit(0 if test_two_gpu(engine, tmp) else 1)
        if args.grouped_verify:
            sys.exit(0 if test_grouped_verify(engine, tmp) else 1)
        if args.k_gemv_verify:
            sys.exit(0 if test_k_gemv_verify(engine, tmp) else 1)
        if args.splitkv_decode:
            sys.exit(0 if test_splitkv_decode(engine, tmp) else 1)
        if args.resident_top20:
            sys.exit(0 if test_resident_top20(engine, tmp) else 1)
        if args.recurrent_decode:
            sys.exit(0 if test_recurrent_decode(engine, tmp) else 1)
        if args.decode_projections:
            sys.exit(0 if test_decode_projections(engine, tmp) else 1)
        if args.decode_reductions:
            sys.exit(0 if test_decode_reductions(engine, tmp) else 1)
        if args.router_aux:
            sys.exit(0 if test_router_aux(engine, tmp) else 1)
        if args.swiglu_q8:
            sys.exit(0 if test_swiglu_q8(engine, tmp) else 1)
        if args.halo_suffix:
            sys.exit(0 if test_suffix_first(engine, tmp, halo=True) else 1)
        if args.halo_verify:
            sys.exit(0 if test_halo_verify(engine, tmp) else 1)
        if args.halo_iq3:
            sys.exit(0 if test_halo_iq3(engine, tmp) else 1)
        if args.resident_mtp_graph:
            sys.exit(0 if test_resident_mtp_graph(engine, tmp) else 1)
        if args.resident_graph_reuse:
            sys.exit(0 if test_resident_graph_reuse(engine, tmp) else 1)
        if args.flash_reference:
            sys.exit(0 if test_flash_attention(engine, args.flash_reference.resolve(), tmp) else 1)
        if args.iq_reference:
            sys.exit(0 if test_iq_tiles(engine, args.iq_reference.resolve(), tmp) else 1)
        if args.append_model:
            sys.exit(0 if test_append_end(engine, args.append_model, tmp, args.append_max_kl, miniature=False) else 1)
        if args.cpu_miss:
            sys.exit(0 if test_cpu_miss(engine, tmp) else 1)
        if args.draft_vocab:
            sys.exit(0 if test_draft_vocab(engine, tmp) else 1)
        if args.window_residual:
            model, _, draft = build_mini_qwen4(tmp, width=2048)
            settings = {"TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "32"}
            sys.exit(0 if test_mtp_window(engine, model, tmp, 40, draft, settings, check_lazy=True) else 1)
        if args.projection:
            sys.exit(0 if test_projection(engine, tmp, args.vision_model) else 1)
        if args.expert_gate_model:
            sys.exit(0 if test_shared_expert_input(engine, args.expert_gate_model, tmp) else 1)
        if args.ple_model:
            sys.exit(0 if test_ple_host(engine, args.ple_model, tmp) else 1)
        if args.vision_model:
            sys.exit(0 if test_vision_prefix(engine, args.vision_model, tmp, args.vision_draft) else 1)
        single, split1, draft = build_mini_qwen4(tmp)
        if args.append_end:
            sys.exit(0 if test_append_end(engine, split1, tmp, args.append_max_kl) else 1)
        dflash = build_mini_dflash2(tmp)
        dflash16 = build_mini_dflash2(tmp, block_size=16, filename="mini_qwen4_dflash2_16.gguf")
        all_ok = test_invalid_cache_limit(engine, single)
        all_ok &= test_ple_vram_cache_fallback(engine, single, tmp)
        with tempfile.TemporaryDirectory() as vd:
            all_ok &= test_draft_vocab(engine, Path(vd))
        with tempfile.TemporaryDirectory() as vd:
            all_ok &= test_suffix_first(engine, Path(vd))
        expected = {}
        for name, split, prompt, gen in CASES:
            model = split1 if split else single
            cpu_ids, cpu_logits, _, _ = run_engine(engine, model, prompt, gen, "cpu", tmp / "cpu.bin")
            expected[name] = (prompt, cpu_ids, cpu_logits)
            for label, settings, tolerance in CONFIGS:
                for mode in ("gpu", "gpu_nograph"):
                    head = (dflash16 if DFLASH16 in settings else
                            (dflash if DFLASH in settings else (draft if DRAFT in settings else None)))
                    ids, logits, _, err = run_engine(engine, model, prompt, gen, mode, tmp / "gpu.bin", settings, head)
                    worst = float(np.abs(cpu_logits - logits).max())
                    ok = ids == cpu_ids and (tolerance is None or worst < tolerance)
                    graph = "" if mode == "gpu" else ", no graph"
                    print(f"[{'PASS' if ok else 'FAIL'}] {name} ({label}{graph}): "
                          f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{gen} tokens, max logit difference {worst:.2e}")
                    if not ok:
                        print("  reference:", cpu_ids)
                        print("  engine:   ", ids)
                        print("  stderr:", err.strip())
                        all_ok = False

        if not test_sparse_q8_tiles(engine, tmp):
            all_ok = False
        if not test_kv_q4(engine, single, tmp, expected):
            all_ok = False

        # Dedicated checks for Q2_K, Q3_K, IQ3_XXS and IQ4_XS, then the low-bit IQ formats of GSQ-RCO files, dense + MoE
        # kernels against the CPU reference.
        extra_dir = tmp / "extra_quants"
        extra_dir.mkdir()
        extra_model, _, _ = build_mini_qwen4(extra_dir, extra_quants=True)
        lowbit_dir = tmp / "lowbit_quants"
        lowbit_dir.mkdir()
        lowbit_model, _, lowbit_draft = build_mini_qwen4(lowbit_dir, low_bit=True)
        for label, head in (("MTP", lowbit_draft), ("DFlash2", dflash)):
            if not test_verify_decode_math(engine, lowbit_model, tmp, head, label):
                all_ok = False
        extra_refs = {}
        for qname, qmodel, qprompt, qgen, qdraft in (
                ("extra quants dense", extra_model, [1, 5, 17, 42, 99, 3], 12, None),
                ("extra quants sparse", extra_model, [(i * 7 + 3) % 120 for i in range(40)], 16, None),
                ("low-bit IQ dense", lowbit_model, [1, 5, 17, 42, 99, 3], 12, lowbit_draft),
                ("low-bit IQ sparse", lowbit_model, [(i * 7 + 3) % 120 for i in range(40)], 16, lowbit_draft),
                ("low-bit IQ long prompt", lowbit_model, [(i * 11 + 5) % 120 for i in range(132)], 8, None)):
            cpu_ids, cpu_logits, _, _ = run_engine(engine, qmodel, qprompt, qgen, "cpu", extra_dir / "cpu.bin")
            extra_refs[qname] = (qprompt, cpu_ids, cpu_logits)
            qconfigs = [
                ("FP32 kernels", {"TINTERO_QWEN4_FP32": "1"}, 2e-3, None),
                ("tensor cores", {**NO_DENSE_Q8}, None, None),
                ("expert cache", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **NO_DENSE_Q8}, None, None),
            ]
            if qdraft is not None:
                qconfigs.extend([
                    ("MTP FP32", {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_MTP_STEPS": "3"}, 2e-3, qdraft),
                    ("MTP expert cache", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", **NO_DENSE_Q8}, None, qdraft),
                    ("MTP3 expert cache",
                     {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_MTP_STEPS": "3", **NO_DENSE_Q8}, None, qdraft),
                ])
                qconfigs.extend([(f"{label}, fast verify", {**settings, **FAST_VERIFY}, tolerance, head)
                                 for label, settings, tolerance, head in qconfigs if head])
            for qlabel, qset, qtol, qhead in qconfigs:
                ids, logits, _, err = run_engine(engine, qmodel, qprompt, qgen, "gpu", extra_dir / "gpu.bin", qset, qhead)
                worst = float(np.abs(cpu_logits - logits).max())
                ok = ids == cpu_ids and (qtol is None or worst < qtol)
                print(f"[{'PASS' if ok else 'FAIL'}] {qname} ({qlabel}): "
                      f"{sum(a == b for a, b in zip(cpu_ids, ids))}/{qgen} tokens, max logit difference {worst:.2e}")
                if not ok:
                    print("  reference:", cpu_ids)
                    print("  engine:   ", ids)
                    print("  stderr:", err.strip())
                    all_ok = False

        if not test_dense_q8(engine, tmp, single, draft, dflash, extra_model, lowbit_model, lowbit_draft,
                             expected, extra_refs):
            all_ok = False

        p1, e1, _ = expected["dense to sparse attention while decoding"]
        p2, e2, _ = expected["sparse attention in the prompt"]
        if not test_serve_reset(engine, split1, p1, p2, e1, e2):
            all_ok = False
        if not test_dflash2_sampling_distribution(engine, split1, dflash, tmp):
            all_ok = False
        if not test_dflash2_block16_and_skip_mtp(engine, single, dflash16, tmp):
            all_ok = False
        batch_prompts = [
            [(i * 5 + 1) % 120 for i in range(12)],
            [(i * 7 + 3) % 120 for i in range(40)],
            [(i * 11 + 5) % 120 for i in range(24)],
        ]
        # Isolate graph arithmetic from batch scheduling on a sparse prompt.
        # The first logits precede verification, so compare the entire continuation.
        for label, drafter, settings in (
                ("DFlash2", dflash, {}),
                ("MTP expert cache", draft, {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_MTP_STEPS": "3"}),
                ("MTP expert cache, fast verify", draft,
                 {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_MTP_STEPS": "3", **FAST_VERIFY})):
            ids, _, _, _ = run_engine(engine, single, batch_prompts[1], 20, "gpu",
                                      tmp / "verify_graph.bin", settings, drafter)
            eager, _, _, _ = run_engine(engine, single, batch_prompts[1], 20, "gpu_nograph",
                                        tmp / "verify_eager.bin", settings, drafter)
            ok = len(ids) == 20 and ids == eager
            print(f"[{'PASS' if ok else 'FAIL'}] {label} sparse verification, graph vs eager")
            if not ok:
                print("  graph:", ids, "eager:", eager)
                all_ok = False

        if not test_batch_spec(engine, single, draft, tmp, "MTP FP32",
                               {"TINTERO_QWEN4_FP32": "1", "TINTERO_QWEN4_MTP_STEPS": "3"}, batch_prompts):
            all_ok = False
        # Two slots are the limit for fast verification.
        for label, settings in (("MTP FP32, fast verify", {"TINTERO_QWEN4_FP32": "1"}),
                                ("MTP expert cache, fast verify", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"})):
            if not test_batch_spec(engine, single, draft, tmp, label,
                                   {**settings, "TINTERO_QWEN4_MTP_STEPS": "3", **FAST_VERIFY}, batch_prompts[:2]):
                all_ok = False
        if not test_batch_spec(engine, single, dflash, tmp, "DFlash2",
                               {"TINTERO_QWEN4_FP32": "0"}, batch_prompts):
            all_ok = False
        if not test_batch_spec(engine, single, draft, tmp, "MTP expert cache",
                               {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3", "TINTERO_QWEN4_MTP_STEPS": "3"}, batch_prompts):
            all_ok = False
        if not test_batch_wide(engine, single, draft, dflash, tmp):
            all_ok = False
        # Intermediate chunk sizes M = 10, 12, 16, 20, 24, 31 exercise run_moe_mma (including non-multiple-of-16
        # padding/masks, Q4_K, IQ3_XXS/IQ4_XS/IQ3_S/IQ2_*/IQ1_M, both resident and expert-cache slots_of).
        q4k_dir = tmp / "pure_q4k"
        q4k_dir.mkdir()
        def _to_pure_q4k(tensors):
            rng_q4 = np.random.default_rng(99)
            return [
                (name, shape_ne, GGML_Q4_K, make_quant_bytes(rng_q4, shape_ne, GGML_Q4_K, 0.04))
                if any(k in name for k in ("ffn_down_exps.weight", "ffn_gate_up_exps.weight",
                                           "ffn_gate_exps.weight", "ffn_up_exps.weight"))
                else (name, shape_ne, qtype, data)
                for name, shape_ne, qtype, data in tensors
            ]
        q4k_model, _, _ = build_mini_qwen4(q4k_dir, transform_tensors=_to_pure_q4k)
        for m_chunk in (10, 12, 16, 20, 24, 31):
            m_prompt = [(i * 5 + 1) % 120 for i in range(m_chunk)]
            for qname, qmodel in (("Q4_K", q4k_model), ("Q4_K/Q5_K/Q6_K", single),
                                  ("IQ3_XXS/IQ4_XS/Q2_K/Q3_K", extra_model), ("IQ2_*/IQ3_S/IQ1_M", lowbit_model)):
                base_env = {"TINTERO_QWEN4_PREFILL_CHUNK": str(m_chunk), "TINTERO_QWEN4_PREFILL_WINDOW": "0"}
                ref_ids, ref_logits, _, _ = run_engine(
                    engine, qmodel, m_prompt, 8, "gpu", tmp / "ref_small_m.bin",
                    dict(base_env, TINTERO_QWEN4_MOE_MMA_MIN_M="64"))
                res_ids, res_logits, _, res_err = run_engine(
                    engine, qmodel, m_prompt, 8, "gpu", tmp / "res_small_m.bin", base_env)
                cache_ids, cache_logits, _, cache_err = run_engine(
                    engine, qmodel, m_prompt, 8, "gpu", tmp / "cache_small_m.bin",
                    dict(base_env, TINTERO_QWEN4_EXPERT_CACHE_MIB="3"))
                worst = float(np.abs(ref_logits - res_logits).max())
                denom = float(np.linalg.norm(ref_logits) * np.linalg.norm(res_logits))
                cos = float(np.dot(ref_logits, res_logits) / denom) if denom > 0 else 0.0
                cache_diff = float(np.abs(res_logits - cache_logits).max())
                ok = (bool(np.all(np.isfinite(res_logits))) and cos > 0.999 and
                      res_ids == cache_ids and cache_diff == 0.0)
                print(f"[{'PASS' if ok else 'FAIL'}] small-M={m_chunk} {qname} (mma vs gemv & cache): "
                      f"cos={cos:.6f}, max_diff={worst:.2e}, res_vs_cache={cache_diff:.2e}")
                if not ok:
                    print("  gemv:", ref_ids, "mma:", res_ids, "cache:", cache_ids)
                    print("  stderr:", (res_err + cache_err).strip())
                    all_ok = False

        # Exercise the routed gate/up and down projections with both 16- and 32-weight scales.
        # The existing low-bit fixture only uses IQ3_S on down projections.
        routed_dir = tmp / "routed_iq"
        routed_dir.mkdir()

        def routed_iq(tensors):
            rng = np.random.default_rng(42)
            formats = [(GGML_IQ3_S, GGML_IQ2_XS), (GGML_IQ3_XXS, GGML_IQ2_S),
                       (GGML_IQ2_XXS, GGML_IQ4_XS)]
            result = []
            for name, shape, typ, data in tensors:
                if name.endswith("_exps.weight"):
                    gate, down = formats[int(name.split(".")[1]) % len(formats)]
                    typ = down if "ffn_down_exps" in name else gate
                    data = make_quant_bytes(rng, shape, typ, 0.04)
                result.append((name, shape, typ, data))
            return result

        routed_model, _, _ = build_mini_qwen4(routed_dir, transform_tensors=routed_iq)

        # Exercise multiple token tiles of the same expert and a non-windowed tail.
        # The window changes scheduling only, so require exact logits as well as IDs.
        for label, model in (("IQ3_XXS/IQ4_XS", extra_model), ("IQ2/3", lowbit_model),
                             ("routed IQ", routed_model)):
            prompt = [(i * 11 + 5) % 120 for i in range(301)]
            env = {"TINTERO_QWEN4_PREFILL_CHUNK": "64", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3",
                   "TINTERO_QWEN4_DENSE_Q8": "1"}
            ref_ids, ref_logits, _, _ = run_engine(
                engine, model, prompt, 8, "gpu", tmp / "chunked.bin",
                dict(env, TINTERO_QWEN4_PREFILL_WINDOW="0"))
            ids, logits, _, _ = run_engine(
                engine, model, prompt, 8, "gpu", tmp / "window.bin",
                dict(env, TINTERO_QWEN4_PREFILL_WINDOW="256"))
            ok = ref_ids == ids and logits.size > 0 and np.array_equal(ref_logits, logits)
            print(f"[{'PASS' if ok else 'FAIL'}] {label} window vs chunked prefill")
            all_ok &= ok

        if not test_trim_open_budget(engine, split1, tmp, draft):
            all_ok = False
        if not test_spread_windows(engine, split1, tmp, draft):
            all_ok = False
        if not test_append_end(engine, split1, tmp):
            all_ok = False
        if not test_prefix_tail_edit(engine, split1, tmp, draft):
            all_ok = False
        if not test_prefix_windows(engine, split1, tmp, draft):
            all_ok = False
        if not test_prefix_branch(engine, split1, tmp, draft):
            all_ok = False
        if not test_prefix_fork(engine, split1, tmp, draft):
            all_ok = False

        # Chunks of 10 and 130 end inside an index pool of four tokens. 130 tokens take the
        # tensor-core path of a real prompt chunk.
        for chunk in (10, 40, 130):
            for label, settings, head in (("tensor cores", {}, None), ("MTP drafts", {}, draft),
                                          ("DFlash2 drafts", {}, dflash),
                                          ("expert cache", {"TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, None),
                                          ("elastic VMM", {"TINTERO_QWEN4_ELASTIC": "1", "TINTERO_QWEN4_EXPERT_CACHE_MIB": "3"}, None)):
                if not test_prefix(engine, split1, tmp, chunk, label, settings, head):
                    all_ok = False
            if not test_mtp_window(engine, split1, tmp, chunk, draft):
                all_ok = False
        sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
