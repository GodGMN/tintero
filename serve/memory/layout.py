"""Logical KV/index and one restore payload for the reference shapes (HIP gfx1201, no draft).

These are independent conversations. They deliberately exclude weights, other
graph/work buffers, allocator granularity, saved copies and filesystem overhead.
"""
from __future__ import annotations

from dataclasses import dataclass

from .mini import GLOBAL, LOCAL, STATE, WINDOW
from .policy import count

FORMATS = {
    "inkling-2-mini": ("f16", "fp8-global", "fp8", "fp4-global", "fp4"),
    "qwen4-35b": ("f16", "q8", "k8v4", "q4", "q8-recent"),
    "muse-glimmer-1.5": ("f16", "q8"),
}


@dataclass(frozen=True)
class Layout:
    """Bytes for one logical conversation at an aligned position."""

    global_bytes: int
    index_bytes: int = 0
    local_bytes: int = 0
    recent_bytes: int = 0
    restore_rings: int = 0
    restore_state: int = 0

    @property
    def kv_bytes(self) -> int:
        return self.global_bytes + self.index_bytes + self.local_bytes + self.recent_bytes

    @property
    def restore_bytes(self) -> int:
        return self.global_bytes + self.index_bytes + self.restore_rings + self.restore_state


def layout(model: str, kv: str, tokens: int, chunk: int | None = None, *, context: int | None = None) -> Layout:
    """Size the full context or a chunk-aligned point strictly inside it.

    Full-context figures are sizing references. The worker decides whether
    a particular boundary can actually be saved or restored.
    """
    count(tokens, 4096, 1 << 20)
    if context is None:
        context = tokens
    count(context, tokens, 1 << 20)
    if tokens % 128 or context % 128 or kv not in FORMATS.get(model, ()):
        raise ValueError("use a supported model, format and a multiple of 128 positions")

    if model == "inkling-2-mini":
        if chunk not in (1024, 4096) or type(chunk) is not int:
            raise ValueError("Mini requires its prompt chunk (1024 or 4096)")
        if tokens < context and tokens % chunk:
            raise ValueError("Mini interior checkpoints must align to the prompt chunk")
        # Bytes per 32 values, including the scale of a packed FP4 block.
        global_block, local_block = {
            "f16": (64, 64), "fp8-global": (32, 64), "fp8": (32, 32),
            "fp4-global": (18, 32), "fp4": (18, 18),
        }[kv]
        local = LOCAL * local_block // 32
        # PrefixRows::add_visit stores all local rows when the per-visit
        # allocation covers the context, even for an earlier checkpoint.
        ring = min(context, 1024 + chunk)
        restore_local = tokens if ring == context else 1024
        return Layout(tokens * GLOBAL * global_block // 32,
                      local_bytes=local * ring,
                      restore_rings=local * restore_local, restore_state=STATE - WINDOW)

    if chunk is not None:
        raise ValueError("the chunk parameter is specific to Mini")
    if model == "qwen4-35b":
        if tokens < context and tokens % 1024:
            raise ValueError("Qwen4 interior checkpoints assume the default 1024-token chunk")
        # Qwen4 35B A3B: ten attention layers, two KV heads of width 256.
        # The QSA keys are half precision, one 128-vector per four rows.
        key, value = {"f16": (64, 64), "q8": (34, 34), "q8-recent": (34, 34),
                      "k8v4": (34, 20), "q4": (20, 20)}[kv]
        blocks = 10 * 2 * 256 // 32
        recent = 6144 * blocks * (64 + 64) if kv == "q8-recent" else 0
        # The restore state includes recurrent SSM and convolutions, PLE
        # histories and two IDs, and the partial pool sums, each only once.
        state = (30 * 32 * 128**2 * 4 + 30 * 4 * (2*16 + 32) * 128 * 4
                 + ((4 - 1)*3 + 1) * 4 * 2048 * 4 + 2 * 8 + 10 * 128 * 4)
        return Layout(tokens * blocks * (key+value), index_bytes=tokens//4 * 10 * 128 * 2,
                      recent_bytes=recent, restore_rings=recent, restore_state=state)

    # Glimmer gfx1201. The hot ring includes two 128-row chunks of slack.
    # Only complete discarded chunks enter the Q8 plane. Aligned positions
    # make a full 4096-row hot tail and have no partial tile on restore.
    hot = 13 * 1024
    local = 39 * 1024
    packed = kv == "q8"
    if packed and context < 16384:
        raise ValueError("Glimmer Q8 needs at least 16384 tokens of capacity per session")
    cold = 13 * 2 * (256 + 256//16 * 2)
    return Layout((tokens-4096)*cold if packed else tokens*hot,
                  local_bytes=local * (2048+128), recent_bytes=hot * 4352 if packed else 0,
                  restore_rings=local * 2048 + (hot*4096 if packed else 0))


def inspect_payload(*, ram_bytes: int | None, model: str, kv: str, context: int, sessions: int = 1,
                    chunk: int | None = None, restore: int | None = None) -> dict:
    """Show necessary space, never a sufficient test, device assignment or permission."""
    count(sessions, 1, 32)
    live = layout(model, kv, context, chunk)
    if restore is not None:
        count(restore, 4096, context)
    saved = layout(model, kv, restore or context, chunk, context=context)
    if ram_bytes is not None:
        count(ram_bytes)
    kv_total, restore_total = live.kv_bytes * sessions, saved.restore_bytes * sessions
    return {
        "version": 1, "model": model, "kv": kv, "context_each": context, "sessions": sessions,
        "chunk": chunk, "restore_tokens_each": restore or context,
        "scope": "reference_payload_only", "reference_backend": "hip_gfx1201", "policy": "original",
        "kv_and_index_bytes": kv_total, "one_restore_per_session_bytes": restore_total,
        "restore_payload_shortfall_in_ram": None if ram_bytes is None else max(0, restore_total - ram_bytes),
        "limitations": ["excludes_weights_and_workspace", "independent_sessions",
                        "excludes_archive_overhead", "no_fit_or_restore_guarantee"],
    }
