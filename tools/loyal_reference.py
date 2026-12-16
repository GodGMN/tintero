#!/usr/bin/env python3
"""Independent pure-NumPy reference forward pass for dense qwen35 GGUF models (Loyal 6GB).

Reads a GGUF directly via ``tools/gguf_reader.py``, dequantizes TQ1_0, Q2_K, Q3_K, F16,
BF16, and F32 in NumPy, applies Prism Hadamard rotations (normalized Sylvester Walsh-Hadamard
with identity / explicit / explicit-post signs and optional ``gdn_v_grouped`` head permutation),
and runs the full 64-layer hybrid GatedDeltaNet + gated full-attention + dense SwiGLU forward
pass layer-by-layer in bounded memory (~1 GB RAM).

Usage:
    python tools/loyal_reference.py --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf \\
        --out-dir ~/.local/share/maya-ik2/loyal/dumps
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from gguf_reader import BLOCK_GEOMETRY, GGUFFile, TensorInfo  # noqa: E402
from serve.frontend import ChatTemplate, openai_to_messages  # noqa: E402
from strata_tokenizer import Tokenizer  # noqa: E402

DUMP_FORMAT = "loyal-reference-v1"

# Block geometry fallback if a caller imports before TQ1_0 is registered globally.
_GEOMETRY: dict[str, tuple[int, int]] = {
    **BLOCK_GEOMETRY,
    "TQ1_0": (256, 54),
}

# ------------------------------------------------------------------ default prompt suite
WEATHER_TOOL = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current temperature in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}

DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "short_raw",
        "kind": "raw",
        "text": "The capital of France is",
    },
    {
        "name": "arithmetic",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "What is 17 * 23? Reply with just the number."},
        ],
        "chat_template_kwargs": {"enable_thinking": True},
    },
    {
        "name": "coding_low",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "Write a Python one-liner to reverse a list."},
        ],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"},
    },
    {
        "name": "tool_call",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "What is the weather in Lisbon right now?"},
        ],
        "tools": [WEATHER_TOOL],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
    {
        "name": "no_think_spanish",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "¿Cuál es la capital de España? Responde en una palabra."},
        ],
        "chat_template_kwargs": {"enable_thinking": False},
    },
    {
        "name": "multiturn_tool_result",
        "kind": "chat",
        "messages": [
            {"role": "user", "content": "Check the temperature in Madrid."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "I should call get_weather for Madrid.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {
                            "name": "get_weather",
                            "arguments": '{"city": "Madrid"}',
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": "call_1",
                "content": '{"city": "Madrid", "temp_c": 21, "condition": "sunny"}',
            },
        ],
        "tools": [WEATHER_TOOL],
        "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
    },
]


# ------------------------------------------------------------------ dequantizers (pure NumPy)
def dequantize_tq1_0(raw: np.ndarray) -> np.ndarray:
    """Dequantize GGML TQ1_0 blocks (256 elements, 54 bytes: qs[48], qh[4], d fp16)."""
    if raw.size % 54 != 0:
        raise ValueError(f"TQ1_0 byte length {raw.size} is not a multiple of 54")
    blocks = raw.reshape(-1, 54)
    nb = blocks.shape[0]
    qs = blocks[:, :48]
    qh = blocks[:, 48:52]
    d = np.ascontiguousarray(blocks[:, 52:54]).view(np.float16).astype(np.float32)  # (nb, 1)

    pow3_5 = np.array([1, 3, 9, 27, 81], dtype=np.uint8)
    pow3_4 = pow3_5[:4]

    # First 160 elements: qs[:, 0:32], 5 trits per byte
    q0 = (qs[:, :32][:, None, :] * pow3_5[None, :, None]).astype(np.uint8)
    t0 = (((q0.astype(np.uint16) * 3) >> 8).astype(np.int8) - 1).reshape(nb, 160)

    # Next 80 elements: qs[:, 32:48], 5 trits per byte
    q1 = (qs[:, 32:48][:, None, :] * pow3_5[None, :, None]).astype(np.uint8)
    t1 = (((q1.astype(np.uint16) * 3) >> 8).astype(np.int8) - 1).reshape(nb, 80)

    # Last 16 elements: qh[:, 0:4], 4 trits per byte
    q2 = (qh[:, None, :] * pow3_4[None, :, None]).astype(np.uint8)
    t2 = (((q2.astype(np.uint16) * 3) >> 8).astype(np.int8) - 1).reshape(nb, 16)

    out = np.empty((nb, 256), dtype=np.float32)
    out[:, :160] = t0
    out[:, 160:240] = t1
    out[:, 240:256] = t2
    out *= d
    return out.reshape(-1)


def dequantize_q2_k(raw: np.ndarray) -> np.ndarray:
    """Dequantize GGML Q2_K blocks (256 elements, 84 bytes: scales[16], qs[64], d fp16, dmin fp16)."""
    if raw.size % 84 != 0:
        raise ValueError(f"Q2_K byte length {raw.size} is not a multiple of 84")
    blocks = raw.reshape(-1, 84)
    nb = blocks.shape[0]
    scales = blocks[:, :16]
    qs = blocks[:, 16:80]
    d = np.ascontiguousarray(blocks[:, 80:82]).view(np.float16).astype(np.float32)     # (nb, 1)
    dmin = np.ascontiguousarray(blocks[:, 82:84]).view(np.float16).astype(np.float32)  # (nb, 1)

    dl = d * (scales & 0x0F).astype(np.float32)    # (nb, 16)
    ml = dmin * (scales >> 4).astype(np.float32)   # (nb, 16)

    # qs reshaped as (nb, 2 halves of 128, 32 bytes); each 32-byte half unpacks 4 shifts x 32 elements
    qs_h = qs.reshape(nb, 2, 32)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    q = ((qs_h[:, :, None, :] >> shifts[None, None, :, None]) & 3).astype(np.float32)  # (nb, 2, 4, 32)
    q = q.reshape(nb, 16, 16)
    out = dl[:, :, None] * q - ml[:, :, None]
    return out.reshape(-1)


def dequantize_q3_k(raw: np.ndarray) -> np.ndarray:
    """Dequantize GGML Q3_K blocks (256 elements, 110 bytes: hmask[32], qs[64], scales[12], d fp16)."""
    if raw.size % 110 != 0:
        raise ValueError(f"Q3_K byte length {raw.size} is not a multiple of 110")
    blocks = raw.reshape(-1, 110)
    nb = blocks.shape[0]
    hmask = blocks[:, :32]
    qs = blocks[:, 32:96]
    sc_raw = np.ascontiguousarray(blocks[:, 96:108]).view(np.uint32)  # (nb, 3)
    d_all = np.ascontiguousarray(blocks[:, 108:110]).view(np.float16).astype(np.float32)  # (nb, 1)

    kmask1 = np.uint32(0x03030303)
    kmask2 = np.uint32(0x0F0F0F0F)
    a0 = sc_raw[:, 0]
    a1 = sc_raw[:, 1]
    tmp = sc_raw[:, 2]
    aux = np.empty((nb, 4), dtype=np.uint32)
    aux[:, 0] = (a0 & kmask2) | (((tmp >> np.uint32(0)) & kmask1) << np.uint32(4))
    aux[:, 1] = (a1 & kmask2) | (((tmp >> np.uint32(2)) & kmask1) << np.uint32(4))
    aux[:, 2] = ((a0 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(4)) & kmask1) << np.uint32(4))
    aux[:, 3] = ((a1 >> np.uint32(4)) & kmask2) | (((tmp >> np.uint32(6)) & kmask1) << np.uint32(4))
    scales = (aux.view(np.int8).astype(np.float32) - 32.0)  # (nb, 16)
    dl = d_all * scales  # (nb, 16)

    # Low 2 bits: qs (nb, 2, 32) shifted by [0, 2, 4, 6] -> (nb, 8, 32)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8)
    low = ((qs.reshape(nb, 2, 32)[:, :, None, :] >> shifts[None, None, :, None]) & 3).reshape(nb, 8, 32)
    # High bit: hmask (nb, 32) tested against bit 0..7 -> (nb, 8, 32), subtract 4 if bit == 0
    bit_masks = (np.uint8(1) << np.arange(8, dtype=np.uint8))[None, :, None]
    sub4 = np.where((hmask[:, None, :] & bit_masks) != 0, np.int8(0), np.int8(4))
    q = (low.astype(np.int8) - sub4).astype(np.float32).reshape(nb, 16, 16)

    out = dl[:, :, None] * q
    return out.reshape(-1)


def dequantize_raw(type_name: str, raw: np.ndarray) -> np.ndarray:
    if type_name == "F32":
        return np.ascontiguousarray(raw).view(np.float32).copy()
    if type_name == "F16":
        return np.ascontiguousarray(raw).view(np.float16).astype(np.float32)
    if type_name == "BF16":
        u16 = np.ascontiguousarray(raw).view(np.uint16).astype(np.uint32)
        return (u16 << np.uint32(16)).view(np.float32)
    if type_name == "TQ1_0":
        return dequantize_tq1_0(raw)
    if type_name == "Q2_K":
        return dequantize_q2_k(raw)
    if type_name == "Q3_K":
        return dequantize_q3_k(raw)
    raise ValueError(f"unsupported tensor quantization type: {type_name}")


# ------------------------------------------------------------------ Prism Hadamard
def sylvester_hadamard_matrix(block_size: int) -> np.ndarray:
    """Normalized Sylvester Walsh-Hadamard matrix H[r, c] = (-1)^popcount(r & c) / sqrt(B)."""
    if block_size <= 0 or (block_size & (block_size - 1)) != 0:
        raise ValueError(f"block_size must be a positive power of 2, got {block_size}")
    idx = np.arange(block_size, dtype=np.uint32)
    and_mat = idx[:, None] & idx[None, :]
    parity = np.zeros_like(and_mat)
    shift = 1
    while shift < block_size:
        parity ^= (and_mat >> np.uint32(shift))
        shift <<= 1
    # Faster exact popcount parity via bit folding
    p = and_mat.copy()
    p ^= p >> np.uint32(16)
    p ^= p >> np.uint32(8)
    p ^= p >> np.uint32(4)
    p ^= p >> np.uint32(2)
    p ^= p >> np.uint32(1)
    scale = np.float32(1.0 / math.sqrt(block_size))
    return np.where((p & np.uint32(1)) != 0, -scale, scale).astype(np.float32)


def fwht_normalized(x: np.ndarray, block_size: int) -> np.ndarray:
    """Normalized Sylvester FWHT over the last dimension in blocks of ``block_size``."""
    orig_shape = x.shape
    width = orig_shape[-1]
    if width % block_size != 0:
        raise ValueError(f"width {width} is not divisible by block_size {block_size}")
    y = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, block_size).copy()
    step = 1
    while step < block_size:
        y = y.reshape(-1, block_size // (2 * step), 2, step)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        step <<= 1
    y = y.reshape(-1, block_size)
    y *= np.float32(1.0 / math.sqrt(block_size))
    return y.reshape(orig_shape)


@dataclass
class HadamardPlan:
    enabled: bool
    block_size: int
    sign_mode: str
    weight_names: frozenset[str]
    signs: dict[int, np.ndarray]
    gdn_v_grouped: bool
    matrix: np.ndarray | None

    @classmethod
    def from_metadata(cls, md: dict[str, Any]) -> "HadamardPlan":
        version = md.get("prism.hadamard.version")
        if version is None:
            return cls(False, 0, "identity", frozenset(), {}, False, None)
        if version not in (1, 2):
            raise ValueError(f"unsupported prism.hadamard.version: {version}")
        block_size = int(md["prism.hadamard.block_size"])
        if block_size <= 0 or (block_size & (block_size - 1)) != 0:
            raise ValueError(f"invalid prism.hadamard.block_size: {block_size}")
        transform = md["prism.hadamard.transform"]
        if transform != "normalized-sylvester-walsh-hadamard":
            raise ValueError(f"unsupported prism.hadamard.transform: {transform!r}")
        axis = md["prism.hadamard.axis"]
        if axis != "input-last-dimension":
            raise ValueError(f"unsupported prism.hadamard.axis: {axis!r}")
        sign_mode = md["prism.hadamard.sign_mode"]
        if sign_mode not in ("identity", "explicit", "explicit-post"):
            raise ValueError(f"unsupported prism.hadamard.sign_mode: {sign_mode!r}")
        weight_names = frozenset(md["prism.hadamard.weight_names"])
        if not weight_names:
            raise ValueError("prism.hadamard.weight_names is empty")
        signs: dict[int, np.ndarray] = {}
        if sign_mode in ("explicit", "explicit-post"):
            widths = list(md["prism.hadamard.sign_widths"])
            values = list(md["prism.hadamard.sign_values"])
            off = 0
            for w in widths:
                w = int(w)
                if w <= 0 or w % block_size != 0 or off + w > len(values):
                    raise ValueError(f"invalid prism.hadamard sign width: {w}")
                vec = np.asarray(values[off:off + w], dtype=np.float32)
                if not np.all((vec == 1.0) | (vec == -1.0)):
                    raise ValueError("prism.hadamard sign values must be +/-1")
                signs[w] = vec
                off += w
            if off != len(values):
                raise ValueError("prism.hadamard.sign_values length mismatch")
        gdn_v_grouped = bool(md.get("prism.hadamard.gdn_v_grouped", False))
        matrix = sylvester_hadamard_matrix(block_size)
        return cls(True, block_size, sign_mode, weight_names, signs, gdn_v_grouped, matrix)

    def transform_input(
        self,
        x: np.ndarray,
        weight_name: str,
        *,
        ssm_n_v_heads: int = 0,
        ssm_n_k_heads: int = 0,
    ) -> np.ndarray:
        """Transform activation ``x`` (T, C) before matmul with folded weight ``weight_name``.

        For ``explicit-post``, weights are folded as ``W_f = W @ H @ D`` (with ``H = H^T`` and
        ``D = diag(s)``), so ``W @ x = W_f @ (D @ (H @ x))``: normalized Sylvester Hadamard first,
        then elementwise sign multiplication.

        When ``gdn_v_grouped`` is set and ``weight_name`` is an ``.ssm_out.`` weight, the input is
        permuted from GDN tiled head order ``(T, rep, nk, hd)`` to grouped order ``(T, nk, rep, hd)``
        before the Hadamard and sign steps (matching llama.cpp's ``build_hadamard_input``).
        """
        if not self.enabled or weight_name not in self.weight_names:
            return x
        t_len, width = x.shape
        out = x
        if self.gdn_v_grouped and ".ssm_out." in weight_name:
            if ssm_n_k_heads <= 0 or ssm_n_v_heads <= 0 or ssm_n_v_heads % ssm_n_k_heads != 0:
                raise ValueError(f"invalid GDN head geometry for {weight_name}")
            rep = ssm_n_v_heads // ssm_n_k_heads
            hd = width // ssm_n_v_heads
            if rep > 1:
                out = out.reshape(t_len, rep, ssm_n_k_heads, hd).transpose(0, 2, 1, 3).reshape(t_len, width)
        if self.sign_mode == "explicit":
            out = out * self.signs[width]
        # Blockwise normalized Sylvester Walsh-Hadamard (H is symmetric)
        n_blocks = width // self.block_size
        out = (out.reshape(t_len * n_blocks, self.block_size) @ self.matrix).reshape(t_len, width)
        if self.sign_mode == "explicit-post":
            out = out * self.signs[width]
        return out


# ------------------------------------------------------------------ GGUF streaming reader
class StreamingGGUF:
    """Demand-paged reader for a single GGUF file that decodes one tensor or row slice at a time."""

    def __init__(self, path: pathlib.Path):
        self.path = pathlib.Path(path)
        self.gguf = GGUFFile(self.path)
        self.fh = self.path.open("rb")
        self._by_name: dict[str, TensorInfo] = {t.name: t for t in self.gguf.tensors}

    def close(self) -> None:
        self.fh.close()

    def __enter__(self) -> "StreamingGGUF":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def has(self, name: str) -> bool:
        return name in self._by_name

    def info(self, name: str) -> TensorInfo:
        return self._by_name[name]

    def _read_bytes(self, name: str, nbytes: int, byte_offset: int = 0) -> np.ndarray:
        t = self._by_name[name]
        self.fh.seek(self.gguf.data_start + t.offset + byte_offset)
        buf = self.fh.read(nbytes)
        if len(buf) != nbytes:
            raise EOFError(f"{name}: expected {nbytes} bytes, got {len(buf)}")
        return np.frombuffer(buf, dtype=np.uint8)

    def tensor(self, name: str) -> np.ndarray:
        t = self._by_name[name]
        el, by = _GEOMETRY[t.type_name]
        if t.elements % el != 0:
            raise ValueError(f"{name}: {t.elements} elements not divisible by block size {el}")
        raw = self._read_bytes(name, (t.elements // el) * by)
        flat = dequantize_raw(t.type_name, raw)
        # GGUF shape is [ne0, ne1, ...]; numpy C-order reverses axes to (out, in).
        return flat.reshape(tuple(reversed(t.shape)))

    def rows(self, name: str, indices: list[int] | np.ndarray) -> np.ndarray:
        t = self._by_name[name]
        if len(t.shape) != 2:
            raise ValueError(f"{name}: expected 2-D tensor, got {t.shape}")
        width, n_rows = t.shape
        el, by = _GEOMETRY[t.type_name]
        if width % el != 0:
            raise ValueError(f"{name}: row width {width} not divisible by {el}")
        row_bytes = (width // el) * by
        idx = np.asarray(indices, dtype=np.int64).ravel()
        out = np.empty((idx.size, width), dtype=np.float32)
        for i, r in enumerate(idx):
            if r < 0 or r >= n_rows:
                raise IndexError(f"{name}: row {r} out of range 0..{n_rows - 1}")
            raw = self._read_bytes(name, row_bytes, int(r) * row_bytes)
            out[i] = dequantize_raw(t.type_name, raw)
        return out

    def row_slice(self, name: str, start: int, count: int) -> np.ndarray:
        t = self._by_name[name]
        width, n_rows = t.shape
        if start < 0 or start + count > n_rows:
            raise IndexError(f"{name}: slice [{start}:{start + count}] out of 0..{n_rows}")
        el, by = _GEOMETRY[t.type_name]
        row_bytes = (width // el) * by
        raw = self._read_bytes(name, count * row_bytes, start * row_bytes)
        return dequantize_raw(t.type_name, raw).reshape(count, width)


# ------------------------------------------------------------------ Qwen35 config & math
@dataclass
class Qwen35Config:
    architecture: str
    n_layers: int
    n_embd: int
    n_ff: int
    n_vocab: int
    n_head: int
    n_head_kv: int
    head_dim: int
    eps: float
    rope_dim: int
    rope_base: float
    rope_sections: list[int]
    ssm_conv_kernel: int
    ssm_d_inner: int
    ssm_d_state: int
    ssm_dt_rank: int
    ssm_n_group: int
    is_recurrent: list[bool]

    @classmethod
    def from_gguf(cls, reader: StreamingGGUF) -> "Qwen35Config":
        md = reader.gguf.metadata
        arch = md.get("general.architecture")
        if arch != "qwen35":
            raise ValueError(f"expected general.architecture='qwen35', got {arch!r}")
        p = "qwen35."
        block_count = int(md[p + "block_count"])
        nextn = int(md.get(p + "nextn_predict_layers", 0))
        # Count physical trunk blocks present in the file (Loyal 6GB sets block_count=65, nextn=1,
        # but omits blk.64.* MTP tensors).
        trunk_layers = block_count - nextn
        if trunk_layers <= 0:
            raise ValueError(f"invalid trunk layer count: block_count={block_count}, nextn={nextn}")
        if not reader.has(f"blk.{trunk_layers - 1}.attn_norm.weight"):
            raise ValueError(f"missing expected final trunk block blk.{trunk_layers - 1}")

        recr_meta = md.get(p + "attention.recurrent_layers")
        if isinstance(recr_meta, list) and len(recr_meta) >= trunk_layers:
            is_recurrent = [bool(recr_meta[i]) for i in range(trunk_layers)]
        else:
            interval = int(md.get(p + "full_attention_interval", 4))
            is_recurrent = [((i + 1) % interval != 0) for i in range(trunk_layers)]

        embd_shape = reader.info("token_embd.weight").shape
        n_vocab = int(embd_shape[1])
        return cls(
            architecture=arch,
            n_layers=trunk_layers,
            n_embd=int(md[p + "embedding_length"]),
            n_ff=int(md[p + "feed_forward_length"]),
            n_vocab=n_vocab,
            n_head=int(md[p + "attention.head_count"]),
            n_head_kv=int(md[p + "attention.head_count_kv"]),
            head_dim=int(md[p + "attention.key_length"]),
            eps=float(md[p + "attention.layer_norm_rms_epsilon"]),
            rope_dim=int(md[p + "rope.dimension_count"]),
            rope_base=float(md[p + "rope.freq_base"]),
            rope_sections=[int(x) for x in md.get(p + "rope.dimension_sections", [11, 11, 10, 0])],
            ssm_conv_kernel=int(md[p + "ssm.conv_kernel"]),
            ssm_d_inner=int(md[p + "ssm.inner_size"]),
            ssm_d_state=int(md[p + "ssm.state_size"]),
            ssm_dt_rank=int(md[p + "ssm.time_step_rank"]),
            ssm_n_group=int(md[p + "ssm.group_count"]),
            is_recurrent=is_recurrent,
        )


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    mean_sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv_rms = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps))
    return (x * inv_rms) * weight


def l2_norm(x: np.ndarray, eps: float) -> np.ndarray:
    # Matches llama.cpp build_gdn_l2_norm: rms_norm(x, eps / n) / sqrt(n) == x / sqrt(sum(x^2) + eps)
    n = np.float32(x.shape[-1])
    mean_sq = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    inv = np.float32(1.0) / np.sqrt(mean_sq + np.float32(eps) / n)
    return x * (inv * np.float32(1.0 / math.sqrt(float(n))))


def silu(x: np.ndarray) -> np.ndarray:
    return x / (np.float32(1.0) + np.exp(-x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return np.float32(1.0) / (np.float32(1.0) + np.exp(-x))


def softplus(x: np.ndarray) -> np.ndarray:
    # Numerically stable softplus matching ggml_softplus_f32 (log(1 + exp(x)), x when x > 20)
    return np.where(x > np.float32(20.0), x, np.log1p(np.exp(np.minimum(x, np.float32(20.0))))).astype(np.float32)


def apply_rope_neox_partial(x: np.ndarray, rope_dim: int, freq_base: float) -> np.ndarray:
    """Apply partial NEOX-style RoPE (equivalent to 1-D text IMROPE) to ``x`` of shape (T, H, D)."""
    t_len = x.shape[0]
    half = rope_dim // 2
    pos = np.arange(t_len, dtype=np.float64)[:, None]  # (T, 1)
    # Match ggml theta_scale = powf(freq_base, -2.0f / n_dims)
    inv_freq = np.float64(freq_base) ** (-2.0 * np.arange(half, dtype=np.float64) / float(rope_dim))
    angles = pos * inv_freq[None, :]  # (T, half)
    cos = np.cos(angles).astype(np.float32)[:, None, :]  # (T, 1, half)
    sin = np.sin(angles).astype(np.float32)[:, None, :]  # (T, 1, half)

    out = x.copy()
    x0 = x[:, :, :half]
    x1 = x[:, :, half:rope_dim]
    out[:, :, :half] = x0 * cos - x1 * sin
    out[:, :, half:rope_dim] = x0 * sin + x1 * cos
    return out


# ------------------------------------------------------------------ Qwen35 reference engine
class Qwen35Reference:
    """Layer-streaming pure-NumPy Qwen35 forward pass supporting batched independent prompts."""

    def __init__(self, model_path: pathlib.Path):
        self.reader = StreamingGGUF(model_path)
        self.cfg = Qwen35Config.from_gguf(self.reader)
        self.hadamard = HadamardPlan.from_metadata(self.reader.gguf.metadata)

    def close(self) -> None:
        self.reader.close()

    def __enter__(self) -> "Qwen35Reference":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _linear_batch(self, xs: list[np.ndarray], weight_name: str) -> list[np.ndarray]:
        """Dequantize ``weight_name`` once and apply (Hadamard + matmul) to every prompt activation."""
        c = self.cfg
        w = self.reader.tensor(weight_name)  # (out, in) fp32
        outs: list[np.ndarray] = []
        for x in xs:
            xm = self.hadamard.transform_input(
                x,
                weight_name,
                ssm_n_v_heads=c.ssm_dt_rank,
                ssm_n_k_heads=c.ssm_n_group,
            )
            outs.append((xm @ w.T).astype(np.float32, copy=False))
        del w
        return outs

    def _run_gdn_layer(
        self,
        layer: int,
        hs: list[np.ndarray],
        seams: list[dict[str, np.ndarray]] | None,
        full_seq: bool,
    ) -> list[np.ndarray]:
        c = self.cfg
        b = f"blk.{layer}."
        attn_norm_w = self.reader.tensor(b + "attn_norm.weight")
        h_norms = [rms_norm(h, attn_norm_w, c.eps) for h in hs]
        if seams is not None:
            for s, hn in zip(seams, h_norms):
                s[b + "attn_norm"] = hn.copy() if full_seq else hn[-1].copy()

        # Projections (each weight loaded once for all prompts in the batch)
        qkvs = self._linear_batch(h_norms, b + "attn_qkv.weight")
        zs = self._linear_batch(h_norms, b + "attn_gate.weight")
        betas_raw = self._linear_batch(h_norms, b + "ssm_beta.weight")
        alphas_raw = self._linear_batch(h_norms, b + "ssm_alpha.weight")

        conv_w = self.reader.tensor(b + "ssm_conv1d.weight")  # (conv_channels, conv_kernel)
        ssm_dt = self.reader.tensor(b + "ssm_dt.bias")        # (n_v_heads,)
        ssm_a = self.reader.tensor(b + "ssm_a")               # (n_v_heads,)
        ssm_norm_w = self.reader.tensor(b + "ssm_norm.weight")  # (head_v_dim,)

        head_k_dim = c.ssm_d_state
        head_v_dim = c.ssm_d_inner // c.ssm_dt_rank
        n_k_heads = c.ssm_n_group
        n_v_heads = c.ssm_dt_rank
        key_dim = head_k_dim * n_k_heads
        conv_k = c.ssm_conv_kernel
        scale = np.float32(1.0 / math.sqrt(float(head_v_dim)))
        k_idx = np.arange(n_v_heads) % n_k_heads  # tiled order matching ggml_compute_forward_gated_delta_net

        gdn_pre_outs: list[np.ndarray] = []
        for qkv, z, beta_r, alpha_r in zip(qkvs, zs, betas_raw, alphas_raw):
            t_len = qkv.shape[0]
            beta = sigmoid(beta_r)  # (T, H_v)
            gate = softplus(alpha_r + ssm_dt[None, :]) * ssm_a[None, :]  # (T, H_v)

            # Causal depthwise 1D convolution with left zero-padding of (conv_k - 1)
            qkv_pad = np.zeros((t_len + conv_k - 1, qkv.shape[1]), dtype=np.float32)
            qkv_pad[conv_k - 1:] = qkv
            conv_out = np.zeros_like(qkv)
            for tap in range(conv_k):
                conv_out += qkv_pad[tap:tap + t_len] * conv_w[:, tap][None, :]
            conv_out = silu(conv_out)

            q = l2_norm(conv_out[:, :key_dim].reshape(t_len, n_k_heads, head_k_dim), c.eps)
            k = l2_norm(conv_out[:, key_dim:2 * key_dim].reshape(t_len, n_k_heads, head_k_dim), c.eps)
            v = conv_out[:, 2 * key_dim:].reshape(t_len, n_v_heads, head_v_dim)

            # Recurrence: state M[h, j, i] = S[i, j] (matches ggml transposed state layout)
            state = np.zeros((n_v_heads, head_v_dim, head_k_dim), dtype=np.float32)
            out = np.empty((t_len, n_v_heads, head_v_dim), dtype=np.float32)
            decay_all = np.exp(gate)  # (T, H_v)
            for t in range(t_len):
                kt = k[t, k_idx]  # (H_v, S_k)
                qt = q[t, k_idx]  # (H_v, S_k)
                vt = v[t]         # (H_v, S_v)
                state *= decay_all[t, :, None, None]
                kv_mem = np.einsum("hji,hi->hj", state, kt)
                delta = (vt - kv_mem) * beta[t, :, None]
                state += delta[:, :, None] * kt[:, None, :]
                out[t] = np.einsum("hji,hi->hj", state, qt) * scale

            # Gated RMSNorm: rms_norm(out, ssm_norm_w) * silu(z)
            z_3d = z.reshape(t_len, n_v_heads, head_v_dim)
            normed = rms_norm(out, ssm_norm_w, c.eps) * silu(z_3d)
            gdn_pre_outs.append(normed.reshape(t_len, n_v_heads * head_v_dim))

        attn_outs = self._linear_batch(gdn_pre_outs, b + "ssm_out.weight")
        if seams is not None:
            for s, ao in zip(seams, attn_outs):
                s[b + "attn_out"] = ao.copy() if full_seq else ao[-1].copy()
        return attn_outs

    def _run_full_attn_layer(
        self,
        layer: int,
        hs: list[np.ndarray],
        seams: list[dict[str, np.ndarray]] | None,
        full_seq: bool,
    ) -> list[np.ndarray]:
        c = self.cfg
        b = f"blk.{layer}."
        attn_norm_w = self.reader.tensor(b + "attn_norm.weight")
        h_norms = [rms_norm(h, attn_norm_w, c.eps) for h in hs]
        if seams is not None:
            for s, hn in zip(seams, h_norms):
                s[b + "attn_norm"] = hn.copy() if full_seq else hn[-1].copy()

        q_fulls = self._linear_batch(h_norms, b + "attn_q.weight")
        ks = self._linear_batch(h_norms, b + "attn_k.weight")
        vs = self._linear_batch(h_norms, b + "attn_v.weight")

        q_norm_w = self.reader.tensor(b + "attn_q_norm.weight")  # (head_dim,)
        k_norm_w = self.reader.tensor(b + "attn_k_norm.weight")  # (head_dim,)
        scale = np.float32(1.0 / math.sqrt(float(c.head_dim)))
        n_rep = c.n_head // c.n_head_kv

        gated_outs: list[np.ndarray] = []
        for q_full, k_raw, v_raw in zip(q_fulls, ks, vs):
            t_len = q_full.shape[0]
            # Interleaved per-head [Q(256), gate(256)]
            qg = q_full.reshape(t_len, c.n_head, 2, c.head_dim)
            q = rms_norm(qg[:, :, 0, :], q_norm_w, c.eps)
            gate = qg[:, :, 1, :].reshape(t_len, c.n_head * c.head_dim)

            k = rms_norm(k_raw.reshape(t_len, c.n_head_kv, c.head_dim), k_norm_w, c.eps)
            v = v_raw.reshape(t_len, c.n_head_kv, c.head_dim)

            q = apply_rope_neox_partial(q, c.rope_dim, c.rope_base)
            k = apply_rope_neox_partial(k, c.rope_dim, c.rope_base)

            k_rep = np.repeat(k, n_rep, axis=1)  # (T, n_head, head_dim)
            v_rep = np.repeat(v, n_rep, axis=1)  # (T, n_head, head_dim)

            # Causal attention scores: (n_head, T, T)
            scores = np.einsum("thd,shd->hts", q, k_rep) * scale
            mask = np.triu(np.ones((t_len, t_len), dtype=bool), k=1)
            scores = np.where(mask[None, :, :], np.float32(-np.inf), scores)
            scores = scores - np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs = probs / np.sum(probs, axis=-1, keepdims=True)

            ctx = np.einsum("hts,shd->thd", probs, v_rep).reshape(t_len, c.n_head * c.head_dim)
            gated_outs.append((ctx * sigmoid(gate)).astype(np.float32, copy=False))

        attn_outs = self._linear_batch(gated_outs, b + "attn_output.weight")
        if seams is not None:
            for s, ao in zip(seams, attn_outs):
                s[b + "attn_out"] = ao.copy() if full_seq else ao[-1].copy()
        return attn_outs

    def _run_ffn_layer(
        self,
        layer: int,
        hs: list[np.ndarray],
        seams: list[dict[str, np.ndarray]] | None,
        full_seq: bool,
    ) -> list[np.ndarray]:
        c = self.cfg
        b = f"blk.{layer}."
        post_norm_w = self.reader.tensor(b + "post_attention_norm.weight")
        ffn_ins = [rms_norm(h, post_norm_w, c.eps) for h in hs]
        if seams is not None:
            for s, fi in zip(seams, ffn_ins):
                s[b + "post_attention_norm"] = fi.copy() if full_seq else fi[-1].copy()

        gates = self._linear_batch(ffn_ins, b + "ffn_gate.weight")
        ups = self._linear_batch(ffn_ins, b + "ffn_up.weight")
        mids = [(silu(g) * u).astype(np.float32, copy=False) for g, u in zip(gates, ups)]
        del gates, ups
        ffn_outs = self._linear_batch(mids, b + "ffn_down.weight")
        if seams is not None:
            for s, fo in zip(seams, ffn_outs):
                s[b + "ffn_out"] = fo.copy() if full_seq else fo[-1].copy()
        return ffn_outs

    def _lm_head_last_token(self, final_last: list[np.ndarray], chunk_rows: int = 16384) -> list[np.ndarray]:
        """Compute last-token logits in vocab row chunks to keep peak memory under ~500 MB."""
        n_vocab = self.cfg.n_vocab
        # Stack all prompts' last-token hidden states: (P, n_embd)
        h_mat = np.stack(final_last, axis=0).astype(np.float32, copy=False)
        logits_all = np.empty((len(final_last), n_vocab), dtype=np.float32)
        for start in range(0, n_vocab, chunk_rows):
            count = min(chunk_rows, n_vocab - start)
            w_chunk = self.reader.row_slice("output.weight", start, count)  # (count, n_embd)
            logits_all[:, start:start + count] = h_mat @ w_chunk.T
            del w_chunk
        return [logits_all[i].copy() for i in range(len(final_last))]

    def forward_batch(
        self,
        token_batches: list[list[int]],
        *,
        record_hidden: bool = True,
        record_seams: bool = False,
        full_seq: bool = False,
        progress: bool = False,
    ) -> list[dict[str, Any]]:
        """Run the full qwen35 forward pass on one or more prompts in a single weight sweep."""
        c = self.cfg
        n_prompts = len(token_batches)
        hs = [self.reader.rows("token_embd.weight", ids) for ids in token_batches]

        hidden_maps: list[dict[str, np.ndarray]] = [{} for _ in range(n_prompts)]
        seams: list[dict[str, np.ndarray]] | None = hidden_maps if record_seams else None

        if record_hidden:
            for hm, h in zip(hidden_maps, hs):
                hm["embd"] = h.copy() if full_seq else h[-1].copy()

        t_start = time.monotonic()
        for layer in range(c.n_layers):
            if c.is_recurrent[layer]:
                attn_outs = self._run_gdn_layer(layer, hs, seams, full_seq)
            else:
                attn_outs = self._run_full_attn_layer(layer, hs, seams, full_seq)

            hs = [h + ao for h, ao in zip(hs, attn_outs)]
            if seams is not None:
                for s, h in zip(seams, hs):
                    s[f"blk.{layer}.attn_residual"] = h.copy() if full_seq else h[-1].copy()

            ffn_outs = self._run_ffn_layer(layer, hs, seams, full_seq)
            hs = [h + fo for h, fo in zip(hs, ffn_outs)]
            if record_hidden:
                for hm, h in zip(hidden_maps, hs):
                    hm[f"blk.{layer}.out"] = h.copy() if full_seq else h[-1].copy()

            if progress and ((layer + 1) % 8 == 0 or layer == c.n_layers - 1):
                elapsed = time.monotonic() - t_start
                print(
                    f"[loyal_reference] layer {layer + 1}/{c.n_layers} "
                    f"({'GDN' if c.is_recurrent[layer] else 'ATTN'}) elapsed={elapsed:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

        out_norm_w = self.reader.tensor("output_norm.weight")
        final_last = [rms_norm(h[-1:], out_norm_w, c.eps)[0] for h in hs]
        if record_hidden:
            for hm, fl, h in zip(hidden_maps, final_last, hs):
                if full_seq:
                    hm["final_norm"] = rms_norm(h, out_norm_w, c.eps)
                else:
                    hm["final_norm"] = fl.copy()

        logits_list = self._lm_head_last_token(final_last)
        if progress:
            print(
                f"[loyal_reference] lm_head done, total elapsed={time.monotonic() - t_start:.1f}s",
                file=sys.stderr,
                flush=True,
            )

        return [
            {"last_logits": logits, "hidden_states": hm}
            for logits, hm in zip(logits_list, hidden_maps)
        ]


# ------------------------------------------------------------------ prompt rendering & metrics
def render_prompt_spec(
    spec: dict[str, Any],
    tok: Tokenizer,
    template: ChatTemplate | None,
) -> tuple[str, list[int]]:
    kind = spec.get("kind", "raw")
    if kind == "tokens":
        ids = [int(x) for x in spec["token_ids"]]
        return tok.decode(ids), ids
    if kind == "raw":
        text = spec["text"]
        return text, tok.encode(text, parse_special=bool(spec.get("parse_special", False)))
    if kind == "chat":
        if template is None:
            raise ValueError("chat prompt requires a chat template")
        req: dict[str, Any] = {"messages": spec["messages"]}
        if spec.get("tools"):
            req["tools"] = spec["tools"]
        if spec.get("chat_template_kwargs"):
            req["chat_template_kwargs"] = dict(spec["chat_template_kwargs"])
        messages, tools, kwargs = openai_to_messages(req)
        rendered = template.render(
            messages,
            tools=tools,
            add_generation_prompt=spec.get("add_generation_prompt", True),
            **kwargs,
        )
        return rendered, tok.encode(rendered, parse_special=True)
    raise ValueError(f"unsupported prompt kind: {kind!r}")


def log_softmax_f64(logits: np.ndarray) -> np.ndarray:
    x = np.asarray(logits, dtype=np.float64)
    m = np.max(x)
    shifted = x - m
    lse = math.log(float(np.sum(np.exp(shifted))))
    return shifted - lse


def kl_divergence(logits_p: np.ndarray, logits_q: np.ndarray) -> float:
    """KL(P || Q) in nats computed in float64 from raw logits."""
    log_p = log_softmax_f64(logits_p)
    log_q = log_softmax_f64(logits_q)
    p = np.exp(log_p)
    kl = float(np.sum(p * (log_p - log_q)))
    return max(0.0, kl)


def summarize_logits(logits: np.ndarray, tok: Tokenizer | None = None, k: int = 10) -> dict[str, Any]:
    top_idx = np.argsort(logits)[-k:][::-1]
    top_vals = logits[top_idx]
    lp = log_softmax_f64(logits)
    gap = float(lp[top_idx[0]] - lp[top_idx[1]])
    top1_id = int(top_idx[0])
    out: dict[str, Any] = {
        "top1_id": top1_id,
        "top10_ids": [int(i) for i in top_idx],
        "top10_logits": [round(float(v), 6) for v in top_vals],
        "top_two_logprob_gap": round(gap, 6),
    }
    if tok is not None:
        out["top1_token"] = tok.decode([top1_id])
    return out


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True, type=pathlib.Path, help="Path to qwen35 GGUF model")
    ap.add_argument("--out-dir", type=pathlib.Path, help="Directory to write manifest.json and per-prompt dumps")
    ap.add_argument("--prompts-file", type=pathlib.Path, help="Optional JSON list of prompt specs")
    ap.add_argument("--prompt", action="append", help="Filter default/loaded prompts by name (repeatable)")
    ap.add_argument("--tokens", help="Single comma-separated token ID list instead of the prompt suite")
    ap.add_argument("--seams", action="store_true", help="Also record per-layer intermediate seam tensors")
    ap.add_argument("--full-seq", action="store_true", help="Store (T, n_embd) hidden states instead of last token only")
    ap.add_argument("--check-hash", action="store_true", help="Compute and record SHA-256 of the model GGUF")
    ap.add_argument("--quiet", action="store_true", help="Suppress progress logs")
    args = ap.parse_args(argv)

    model_path = args.model.expanduser().resolve()
    with Qwen35Reference(model_path) as ref:
        md = ref.reader.gguf.metadata
        tok = Tokenizer.from_metadata(md) if "tokenizer.ggml.tokens" in md else None
        tpl_src = md.get("tokenizer.chat_template")
        template = ChatTemplate(source=tpl_src, tokenizer_pre=tok.pre) if (tok and isinstance(tpl_src, str)) else None

        if args.tokens:
            specs = [{"name": "custom", "kind": "tokens", "token_ids": [int(x) for x in args.tokens.split(",")]}]
        elif args.prompts_file:
            specs = json.loads(args.prompts_file.read_text(encoding="utf-8"))
        else:
            specs = list(DEFAULT_PROMPTS)

        if args.prompt:
            wanted = set(args.prompt)
            specs = [s for s in specs if s["name"] in wanted]
            if not specs:
                ap.error(f"no prompts matched {sorted(wanted)}")

        rendered_list: list[str] = []
        token_batches: list[list[int]] = []
        for spec in specs:
            if tok is None:
                if spec.get("kind") != "tokens":
                    raise ValueError("model has no embedded tokenizer; pass --tokens or kind='tokens'")
                ids = [int(x) for x in spec["token_ids"]]
                rendered = ""
            else:
                rendered, ids = render_prompt_spec(spec, tok, template)
            rendered_list.append(rendered)
            token_batches.append(ids)

        results = ref.forward_batch(
            token_batches,
            record_hidden=True,
            record_seams=args.seams,
            full_seq=args.full_seq,
            progress=not args.quiet,
        )

        manifest_prompts: list[dict[str, Any]] = []
        out_dir = args.out_dir.expanduser().resolve() if args.out_dir else None
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)

        for spec, rendered, ids, res in zip(specs, rendered_list, token_batches, results):
            logits = res["last_logits"]
            hidden = res["hidden_states"]
            summary = summarize_logits(logits, tok)
            entry: dict[str, Any] = {
                "name": spec["name"],
                "kind": spec.get("kind", "raw"),
                "token_ids": ids,
                "n_tokens": len(ids),
                **summary,
            }
            if "messages" in spec:
                entry["messages"] = spec["messages"]
            if "tools" in spec:
                entry["tools"] = spec["tools"]
            if "chat_template_kwargs" in spec:
                entry["chat_template_kwargs"] = spec["chat_template_kwargs"]
            if rendered:
                entry["rendered_prompt"] = rendered

            layer_norms = {
                k: round(float(np.linalg.norm(v[-1] if v.ndim == 2 else v)), 6)
                for k, v in hidden.items()
                if k == "embd" or k == "final_norm" or k.endswith(".out")
            }
            entry["hidden_l2_norms"] = layer_norms

            if out_dir is not None:
                pdir = out_dir / spec["name"]
                pdir.mkdir(parents=True, exist_ok=True)
                logits_path = pdir / "last_logits.npy"
                hidden_path = pdir / "hidden_states.npz"
                np.save(logits_path, logits.astype(np.float32, copy=False))
                np.savez(hidden_path, **{k: v.astype(np.float32, copy=False) for k, v in hidden.items()})
                entry["logits_file"] = f"{spec['name']}/last_logits.npy"
                entry["hidden_states_file"] = f"{spec['name']}/hidden_states.npz"

            manifest_prompts.append(entry)
            tok_repr = repr(summary.get("top1_token", ""))
            print(
                f"{spec['name']:22s} tokens={len(ids):3d} top1={summary['top1_id']:6d} ({tok_repr}) "
                f"gap={summary['top_two_logprob_gap']:.4f}",
                flush=True,
            )

        if out_dir is not None:
            manifest = {
                "format": DUMP_FORMAT,
                "model_file": model_path.name,
                "model_bytes": model_path.stat().st_size,
                "model_sha256": sha256_file(model_path) if args.check_hash else None,
                "architecture": ref.cfg.architecture,
                "n_layers": ref.cfg.n_layers,
                "n_embd": ref.cfg.n_embd,
                "n_vocab": ref.cfg.n_vocab,
                "dtype": "float32",
                "hidden_layout": "full_seq" if args.full_seq else "last_token",
                "prompts": manifest_prompts,
            }
            (out_dir / "manifest.json").write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"wrote dump manifest -> {out_dir / 'manifest.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
