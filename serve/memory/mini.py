"""Mini FP8 adapter. Forecast one worker operation, with private fallback capacity.

Offline projections for two measured workload shapes. A projected saving
does not authorize a cache grant or predict serving latency for another shape.
"""

from __future__ import annotations

from dataclasses import dataclass

from .policy import ORIGINAL, Offer, count

MIB = 1 << 20

# Per token across visits, not per transformer layer.
GLOBAL = 8 * 2 * 8 * 128
LOCAL = 40 * 2 * 8 * 128
WINDOW = LOCAL * 1024
STATE = WINDOW + 48 * 3 * 2 * (1024 + 2304) * 4
PAGE = 2048
STEP = 4096


def ceil_div(n: int, d: int) -> int:
    return (n + d - 1) // d


@dataclass(frozen=True)
class Workload:
    """Operator forecast, never inferred from an untrusted request."""

    sessions: int
    prompt_tokens: int
    output_tokens: int
    shared_tokens: int
    reuse_percent: int
    cache_mib: int
    share_pages: bool = False

    def __post_init__(self):
        count(self.sessions, 1, 32)
        count(self.prompt_tokens, 1, 1 << 20)
        count(self.output_tokens, 1, 1 << 20)
        count(self.shared_tokens, 0, self.prompt_tokens - 1)
        count(self.reuse_percent, 0, 100)
        count(self.cache_mib, 0, 1 << 20)
        if type(self.share_pages) is not bool:
            raise TypeError("invalid page permission")


@dataclass(frozen=True)
class Bandwidth:
    """Measured host link. Bytes per microsecond, one direction at a time."""

    h2d: int
    d2h: int

    def __post_init__(self):
        count(self.h2d, 1, 1_000_000)
        count(self.d2h, 1, 1_000_000)

    def transfer_us(self, up: int, down: int) -> int:
        return ceil_div(up, self.h2d) + ceil_div(down, self.d2h)


def _cost(name, gpu, steady, duration, percent, counters, blocked=()):
    if not isinstance(gpu, str) or not (gpu == "gpu" or (gpu.startswith("gpu/") and gpu[4:])):
        raise ValueError("use a dedicated GPU pool distinct from RAM")
    # These are estimates. Native preflight remains authoritative.
    # This allowance covers runtime overhead, sampling error and transitions.
    return Offer(name, {"ram": steady[0], gpu: steady[1]}, {"ram": 2048*MIB, gpu: 2048*MIB},
                 duration, ceil_div(percent * duration, 100), counters, blocked)


def editing(work: Workload, gpu: str, link: Bandwidth) -> tuple[Offer, ...]:
    """One history plus at most one edit. The same eight snaps exist on both paths."""
    if (work.sessions != 1 or not 15360 <= work.prompt_tokens <= 16384
            or not 8 <= work.output_tokens <= 64 or work.share_pages):
        raise ValueError("outside single-client calibration")
    kv = 32768 * GLOBAL + (1024 + STEP) * LOCAL
    # Convolution snapshots stay on device. Every host snap can ultimately
    # hold a full window and saved FP32 logits from a prompt boundary.
    cache = 8 * (WINDOW + 200058 * 4)
    memory = (1280 * MIB + cache, 19600 * MIB + kv)
    p = work.reuse_percent
    fill = 283 * work.prompt_tokens + 4500 * work.output_tokens
    original = ceil_div(fill * (100+p), 100)
    info = {"kv_bytes": kv, "cache_bytes": cache}
    base = _cost(ORIGINAL, gpu, memory, original, 3, info)

    points = (work.prompt_tokens - 1) // STEP
    restored = min(points, work.shared_tokens // STEP)
    saved = restored * STEP * 283
    # One cold capture per interior boundary, then only those beyond the
    # restored point. The final prompt snapshot is already in the baseline.
    captures_x100 = points * 100 + (points - restored) * p
    upload = ceil_div(WINDOW * p, 100) if restored else 0
    download = ceil_div(WINDOW * captures_x100, 100)
    transfer = link.transfer_us(upload, download)
    capture_us = 52_000 * captures_x100 // 100
    duration = original + capture_us + transfer - p * saved // 100
    blocked = []
    if not restored or not p:
        blocked.append("no_reusable_point")
    if cache > work.cache_mib * MIB:
        blocked.append("cache_budget")
    extra = {**info, "cut": restored * STEP, "transfer_bytes": upload + download,
             "transfer_us": transfer, "avoided_us": p * saved // 100}
    return base, _cost("points", gpu, memory, duration, 6, extra, blocked)


def readers(work: Workload, gpu: str, link: Bandwidth, cuts: tuple[int, ...]) -> tuple[Offer, ...]:
    """One cold wave of four readers. The share offer assumes live pages.

    Set share_pages=False if loans are unavailable or the producer may
    have left. The copy offer prices a full restore from host memory.
    """
    if (work.sessions != 4 or not 8192 <= work.prompt_tokens <= 9216
            or not 32 <= work.output_tokens <= 128):
        raise ValueError("outside four-reader calibration")
    if len(cuts) > 128 or any(count(n, 1024, 9216) % 1024 for n in cuts):
        raise ValueError("invalid catalog cuts")
    # Assume no overlap between entries when budgeting their host segments.
    cache = ceil_div(sum(STATE + n * GLOBAL for n in cuts), MIB) * MIB
    kv = 4 * (10240 * GLOBAL + 2048 * LOCAL)
    memory = (1024 * MIB, 18336 * MIB + kv)
    duration = 4 * work.prompt_tokens * 340 + work.output_tokens * 26000
    offers = [_cost(ORIGINAL, gpu, memory, duration, 5, {"kv_bytes": kv})]
    p = work.reuse_percent
    cut = work.shared_tokens
    blocked = []
    if cut not in cuts or not p:
        blocked.append("no_approved_hit")
    if cache > work.cache_mib * MIB:
        blocked.append("cache_budget")
    # One producer, three followers. A partial page is private. Account
    # against four fully private contexts even with 100% predicted reuse.
    avoided = 3 * cut * 340 * p // 100
    for name in ("copy", "share"):
        reasons = list(blocked)
        common = 0
        if name == "share":
            common = cut // PAGE * PAGE
            if not work.share_pages:
                reasons.append("page_permission")
            if not common:
                reasons.append("no_complete_page")
        # A live half-page uses device copy-on-write. Missing full or
        # partial pages fall under the separate host-copy forecast.
        cow = 3 * (cut - common) * GLOBAL if name == "share" else 0
        upload = 3 * (STATE + (cut - common) * GLOBAL) - cow
        # Any approved point reached during prefill can publish a state.
        # Budget every reachable grant once, with no credit for common
        # ancestors. This is conservative for nested and unrelated grants.
        download = sum(STATE + n * GLOBAL for n in cuts if n <= work.prompt_tokens)
        # Price the private half at the host rate, separately from H2D bytes.
        transfer = link.transfer_us(upload + cow, download)
        # Charge for the cold publication and lookup work, including the
        # branch where the common document fails to materialize.
        predicted = duration + 350000 + transfer - avoided
        counters = {"kv_bytes": kv, "cache_bytes": cache, "cut": cut, "avoided_us": avoided,
                    "transfer_bytes": upload + download, "transfer_us": transfer,
                    "upload_if_hit": upload, "publication_budget": download, "cow_if_hit": cow,
                    "lent_bytes_if_hit": common * GLOBAL * 3}
        peak = (memory[0] + cache, memory[1])
        offers.append(_cost(name, gpu, peak, predicted, 10, counters, reasons))
    return tuple(offers)
