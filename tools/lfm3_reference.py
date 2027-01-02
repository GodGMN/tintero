"""NumPy reference forward pass for the Tintero native LFM3 engine tests.

This is a small, self-contained FP32 reference for the LFM3 text backbone with
sandwich RMSNorm, gated short convolution, GQA attention with QK RMSNorm,
partial/full NeoX RoPE, per-head sigmoid output gate, SwiGLU, and set attention
(state sees all; a question sees the state and its own scope; SWA and conv are
causal over the packed sequence). It is used only by synthetic tests; it reads
no model data from disk and embeds no model-specific constants.
"""
from __future__ import annotations

import numpy as np


def rms_norm(x: np.ndarray, gamma: np.ndarray, eps: float) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    var = np.mean(x * x, axis=-1, keepdims=True, dtype=np.float32)
    return (x * (1.0 / np.sqrt(var + np.float32(eps)))) * gamma


def silu(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32, copy=False)
    return (x / (1.0 + np.exp(-x))).astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return (1.0 / (1.0 + np.exp(-x))).astype(np.float32)


def rope_inv_freq(head_dim: int, theta: float, active_pairs: int) -> np.ndarray:
    half = head_dim // 2
    freq = np.zeros(half, dtype=np.float32)
    for p in range(active_pairs):
        freq[p] = np.float32(np.power(theta, -float(p) / float(half)))
    return freq


def apply_rope(x: np.ndarray, positions: np.ndarray, inv_freq: np.ndarray) -> np.ndarray:
    # x: [T, heads, head_dim]; NeoX half split.
    half = x.shape[-1] // 2
    out = x.astype(np.float32, copy=True)
    for p in range(half):
        f = float(inv_freq[p])
        if f == 0.0:
            continue
        angle = positions.astype(np.float32) * np.float32(f)
        c = np.cos(angle).astype(np.float32)
        s = np.sin(angle).astype(np.float32)
        a = x[:, :, p]
        b = x[:, :, p + half]
        out[:, :, p] = a * c[:, None] - b * s[:, None]
        out[:, :, p + half] = b * c[:, None] + a * s[:, None]
    return out.astype(np.float32)


def _scope_spans(state_len: int, q_lens: list[int]):
    spans = []
    cursor = state_len
    for ln in q_lens:
        spans.append((cursor, cursor + ln))
        cursor += ln
    return spans


def _full_mask(T: int, state_len: int, q_lens: list[int]) -> np.ndarray:
    mask = np.zeros((T, T), dtype=bool)
    spans = _scope_spans(state_len, q_lens)
    for q in range(T):
        if q < state_len:
            mask[q, :] = True
        else:
            mask[q, :state_len] = True
            for start, end in spans:
                if start <= q < end:
                    mask[q, start:end] = True
                    break
    return mask


def _swa_mask(T: int, window: int) -> np.ndarray:
    mask = np.zeros((T, T), dtype=bool)
    for q in range(T):
        start = max(0, q + 1 - window)
        mask[q, start:q + 1] = True
    return mask


def lfm3_forward(weights: dict, cfg: dict, tokens: list[int], state_len: int,
                 q_lens: list[int], slots: list[int]) -> np.ndarray:
    """Return FP32 logits [len(slots), vocab] for the packed set."""
    tokens = np.asarray(tokens, dtype=np.int64)
    T = int(tokens.shape[0])
    dim = int(cfg["dim"])
    ff = int(cfg["ff"])
    heads = int(cfg["heads"])
    kv_heads = int(cfg["kv_heads"])
    head_dim = int(cfg["head_dim"])
    eps = float(cfg["norm_eps"])
    window = int(cfg["window"])
    conv_k = int(cfg["conv_kernel"])
    kinds = list(cfg["layer_kinds"])
    rope_freqs = cfg.get("rope_freqs")
    if rope_freqs is None:
        active_full = head_dim // 2
    else:
        active_full = 0
        for v in rope_freqs:
            if np.isfinite(v) and 0.0 < v < 1e10:
                active_full += 1
            else:
                break
    inv_full = rope_inv_freq(head_dim, float(cfg["rope_full"]), active_full)
    inv_swa = rope_inv_freq(head_dim, float(cfg["rope_swa"]), head_dim // 2)
    positions = np.arange(T, dtype=np.float32)

    def W(name):
        return np.asarray(weights[name], dtype=np.float32)

    hidden = W("token_embd.weight")[tokens].astype(np.float32)
    full_mask = None
    swa_mask = _swa_mask(T, window)

    for li, kind in enumerate(kinds):
        p = f"blk.{li}."
        z = rms_norm(hidden, W(p + "attn_norm.weight"), eps)
        if kind == "conv":
            bcx = z @ W(p + "shortconv.in_proj.weight").T
            b = bcx[:, :dim]
            c = bcx[:, dim:2 * dim]
            x = bcx[:, 2 * dim:]
            g = (b * x).astype(np.float32)
            cw = W(p + "shortconv.conv.weight")  # [dim, k]
            conv_out = np.zeros_like(g)
            for tap in range(conv_k):
                shift = tap - (conv_k - 1)
                if shift >= 0:
                    conv_out[shift:, :] += cw[:, tap] * g[:T - shift, :]
                else:
                    conv_out[-shift:, :] += cw[:, tap] * g[:T + shift, :]
            y = (c * conv_out).astype(np.float32)
            op = y @ W(p + "shortconv.out_proj.weight").T
        else:
            q = (z @ W(p + "attn_q.weight").T).reshape(T, heads, head_dim)
            k = (z @ W(p + "attn_k.weight").T).reshape(T, kv_heads, head_dim)
            v = (z @ W(p + "attn_v.weight").T).reshape(T, kv_heads, head_dim)
            gate = sigmoid(z @ W(p + "attn_gate.weight").T)  # [T, heads]
            q_norm_w = W(p + "attn_q_norm.weight")
            k_norm_w = W(p + "attn_k_norm.weight")
            q = rms_norm(q, q_norm_w[None, None, :], eps).reshape(T, heads, head_dim)
            k = rms_norm(k, k_norm_w[None, None, :], eps).reshape(T, kv_heads, head_dim)
            if kind == "full":
                q = apply_rope(q, positions, inv_full)
                k = apply_rope(k, positions, inv_full)
                if full_mask is None:
                    full_mask = _full_mask(T, state_len, q_lens)
                mask = full_mask
            else:
                q = apply_rope(q, positions, inv_swa)
                k = apply_rope(k, positions, inv_swa)
                mask = swa_mask
            repeat = heads // kv_heads
            attn = np.zeros((T, heads, head_dim), dtype=np.float32)
            scale = np.float32(1.0 / np.sqrt(float(head_dim)))
            for h in range(heads):
                kh = h // repeat
                scores = (q[:, h, :] @ k[:, kh, :].T) * scale
                scores = np.where(mask, scores, np.float32(-np.inf))
                scores = scores - np.max(scores, axis=-1, keepdims=True)
                exps = np.exp(scores, dtype=np.float32)
                probs = exps / np.sum(exps, axis=-1, keepdims=True, dtype=np.float32)
                attn[:, h, :] = probs @ v[:, kh, :]
            attn = (attn * gate[:, :, None]).reshape(T, heads * head_dim)
            op = attn @ W(p + "attn_output.weight").T
        hidden = (hidden + rms_norm(op, W(p + "post_attention_norm.weight"), eps)).astype(np.float32)
        u_norm = rms_norm(hidden, W(p + "ffn_norm.weight"), eps)
        gate_ff = silu(u_norm @ W(p + "ffn_gate.weight").T)
        up = u_norm @ W(p + "ffn_up.weight").T
        ffn = (gate_ff * up) @ W(p + "ffn_down.weight").T
        hidden = (hidden + rms_norm(ffn, W(p + "post_ffw_norm.weight"), eps)).astype(np.float32)

    final = rms_norm(hidden, W("output_norm.weight"), eps)
    out = final[np.asarray(slots, dtype=np.int64)] @ W("token_embd.weight").T
    return out.astype(np.float32)
