"""NumPy reference of the prism.hadamard input transform, and the fixtures of its tests.

`python tests/qwen4_hadamard_reference.py <dir>` writes one small GGUF per sign mode. Each holds
the prism.hadamard metadata, folded weights W_f under real tensor names and, per weight,

    test.<weight>.x          inputs, [width, rows]
    test.<weight>.rotated    T(x), [width, rows]
    test.<weight>.product    W·x with the weight W before folding, [out, rows]

so a reader can check both T and W·x = W_f·T(x). Everything here uses dense float64 matrices and
shares no code with the engine.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "tools"))
from gguf_writer import GGUFWriter  # noqa: E402

BLOCK = 1024


def hadamard(n: int = BLOCK) -> np.ndarray:
    """H[r][c] = (-1)^popcount(r & c) / sqrt(n): symmetric, H @ H = I."""
    r = np.arange(n)
    parity = np.zeros((n, n), dtype=np.int64)
    both = r[:, None] & r[None, :]
    while both.any():
        parity ^= both & 1
        both >>= 1
    return (1.0 - 2.0 * parity) / np.sqrt(n)


def tiled_to_grouped(x: np.ndarray, value_heads: int, key_heads: int) -> np.ndarray:
    """Reorder the value heads of the last axis: tiled head k + nk*r becomes grouped head r + rep*k."""
    width = x.shape[-1]
    hd, nk, rep = width // value_heads, key_heads, value_heads // key_heads
    tiled = x.reshape(*x.shape[:-1], rep, nk, hd)          # feature = d + hd*(k + nk*r)
    return np.swapaxes(tiled, -3, -2).reshape(x.shape)     # feature = d + hd*(r + rep*k)


def transform(x: np.ndarray, sign_mode: str, signs: np.ndarray | None = None,
              gdn_heads: tuple[int, int] | None = None) -> np.ndarray:
    """T(x) over the last axis. gdn_heads = (value_heads, key_heads) only for ssm_out inputs."""
    x = np.asarray(x, dtype=np.float64)
    if gdn_heads:
        x = tiled_to_grouped(x, *gdn_heads)
    if sign_mode == "explicit":
        x = x * signs
    blocks = x.reshape(*x.shape[:-1], -1, BLOCK)
    x = (blocks @ hadamard()).reshape(x.shape)             # H is symmetric: row vectors times H
    if sign_mode == "explicit-post":
        x = x * signs
    return x


def fold(w: np.ndarray, sign_mode: str, signs: np.ndarray | None = None,
         gdn_heads: tuple[int, int] | None = None) -> np.ndarray:
    """W_f for a weight W of shape [out, width]: W·P^T·D·H (explicit) or W·P^T·H·D (explicit-post).

    P is the permutation of tiled_to_grouped, so W·P^T has its columns in grouped order.
    """
    if gdn_heads:
        w = tiled_to_grouped(w, *gdn_heads)
    if sign_mode == "explicit":
        w = w * signs                                      # W·D scales the columns
    w = (w.reshape(w.shape[0], -1, BLOCK) @ hadamard()).reshape(w.shape)
    if sign_mode == "explicit-post":
        w = w * signs
    return w


# (weight, width): the three input widths of the dense qwen35 layers.
WEIGHTS = [
    ("blk.0.attn_qkv.weight", 5120),
    ("blk.0.ssm_out.weight", 6144),
    ("blk.3.attn_output.weight", 6144),
    ("blk.0.ffn_down.weight", 17408),
]
VALUE_HEADS, KEY_HEADS = 48, 16
ROWS, OUT = 3, 4


def write_case(path: pathlib.Path, sign_mode: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    writer = GGUFWriter()
    writer.add("general.architecture", "qwen35")
    writer.add("qwen35.ssm.time_step_rank", VALUE_HEADS, "u32")
    writer.add("qwen35.ssm.group_count", KEY_HEADS, "u32")
    writer.add("prism.hadamard.version", 1, "u32")
    writer.add("prism.hadamard.block_size", BLOCK, "u32")
    writer.add("prism.hadamard.transform", "normalized-sylvester-walsh-hadamard")
    writer.add("prism.hadamard.axis", "input-last-dimension")
    writer.add("prism.hadamard.sign_mode", sign_mode)
    writer.add("prism.hadamard.weight_names", [name for name, _ in WEIGHTS])
    writer.add("prism.hadamard.gdn_v_grouped", True)
    signs: dict[int, np.ndarray] = {}
    if sign_mode != "identity":
        widths = sorted({width for _, width in WEIGHTS})
        signs = {width: rng.choice(np.array([-1, 1]), size=width) for width in widths}
        writer.add("prism.hadamard.sign_widths", widths)
        writer.add("prism.hadamard.sign_values", [int(v) for width in widths for v in signs[width]])
    for name, width in WEIGHTS:
        heads = (VALUE_HEADS, KEY_HEADS) if ".ssm_out." in name else None
        w = rng.standard_normal((OUT, width))
        x = rng.standard_normal((ROWS, width)).astype(np.float32)
        rotated = transform(x, sign_mode, signs.get(width), heads)
        folded = fold(w, sign_mode, signs.get(width), heads)
        product = x.astype(np.float64) @ w.T
        if not np.allclose(rotated @ folded.T, product, rtol=0, atol=1e-9):
            raise AssertionError(f"{sign_mode} {name}: W·x != W_f·T(x)")
        writer.add_f32(name, folded, gguf_shape=[width, OUT])
        writer.add_f32(f"test.{name}.x", x, gguf_shape=[width, ROWS])
        writer.add_f32(f"test.{name}.rotated", rotated, gguf_shape=[width, ROWS])
        writer.add_f32(f"test.{name}.product", product, gguf_shape=[OUT, ROWS])
    writer.write(path)


def main() -> int:
    out = pathlib.Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    h = hadamard()
    assert np.array_equal(h, h.T) and np.allclose(h @ h, np.eye(BLOCK), atol=1e-12)
    for seed, sign_mode in enumerate(("identity", "explicit", "explicit-post")):
        write_case(out / f"hadamard-{sign_mode}.gguf", sign_mode, seed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
