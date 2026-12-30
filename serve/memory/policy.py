"""Offline cost comparisons over typed offers, with a sequential rollback budget."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field, replace

MAX_AGE_NS = 1_000_000_000
ORIGINAL = "original"


def count(n, low: int = 0, high: int = (1 << 63) - 1) -> int:
    if type(n) is not int or not low <= n <= high:
        raise ValueError("invalid count")
    return n


def _label(name):
    if not isinstance(name, str) or not re.fullmatch(r"[a-z0-9][a-z0-9_/:.-]{0,62}", name):
        raise ValueError("invalid identifier")
    return name


def _amounts(values):
    if not isinstance(values, dict) or len(values) > 64:
        raise ValueError("invalid counters")
    return {_label(k): count(v) for k, v in values.items()}


@dataclass(frozen=True)
class Offer:
    """One indivisible strategy. Times cover the same operation across offers.

    steady includes the entire worker, staging is the additional peak during
    startup/transition. Resources are physical pools. The diagnostic counters
    are never added to either memory figure.
    """

    name: str
    steady: dict[str, int]
    staging: dict[str, int]
    expected_us: int
    error_us: int
    counters: dict[str, int] = field(default_factory=dict)
    blocked: tuple[str, ...] = ()

    def __post_init__(self):
        _label(self.name)
        for key in ("steady", "staging", "counters"):
            object.__setattr__(self, key, _amounts(getattr(self, key)))
        if not self.steady or not all(self.steady.values()) or self.staging.keys() - self.steady.keys():
            raise ValueError("invalid memory requirements")
        count(self.expected_us, 1)
        count(self.error_us)
        count(self.expected_us + self.error_us)
        for key, staging in self.staging.items():
            count(self.steady[key] + staging)
        if not isinstance(self.blocked, (tuple, list)) or len(self.blocked) > 64:
            raise ValueError("invalid objections")
        object.__setattr__(self, "blocked", tuple(_label(reason) for reason in self.blocked))

    @property
    def peak(self) -> dict[str, int]:
        return {key: count(n + self.staging.get(key, 0)) for key, n in self.steady.items()}

    @property
    def upper_us(self) -> int:
        return self.expected_us + self.error_us


@dataclass(frozen=True)
class Admission:
    """All inputs to the common decision, including reasons supplied by each adapter."""

    profile: str
    available: dict[str, int]
    offers: tuple[Offer, ...]
    age_ns: int
    quality: str = "original"
    latency_us: int = 0

    def __post_init__(self):
        _label(self.profile)
        object.__setattr__(self, "available", _amounts(self.available))
        count(self.age_ns)
        count(self.latency_us)
        if self.quality not in ("original", "evaluated"):
            raise ValueError("unknown quality policy")
        if (not isinstance(self.offers, (tuple, list)) or not 1 <= len(self.offers) <= 64
                or not all(isinstance(o, Offer) for o in self.offers)):
            raise ValueError("invalid offers")
        object.__setattr__(self, "offers", tuple(self.offers))
        if self.offers[0].name != ORIGINAL:
            raise ValueError("missing fallback")
        if len({o.name for o in self.offers}) != len(self.offers):
            raise ValueError("duplicate offer")


@dataclass(frozen=True)
class Decision:
    selected: str
    reservation: dict[str, int]
    rejected: dict[str, tuple[str, ...]]
    # True only for a managed admission. Otherwise delegate to native checks.
    admitted: bool


def decide(request: Admission) -> Decision:
    """Compare complete offers assuming the original and alternative run sequentially."""
    original = request.offers[0]
    rejected = {}
    options = []
    for offer in request.offers:
        reasons = list(offer.blocked)
        if request.age_ns >= MAX_AGE_NS:
            reasons.append("stale")
        # A candidate and its rollback are sequential, not co-resident.
        # An alternative using a different pool must still leave a route back.
        reserve = original.peak
        for pool, peak in offer.peak.items():
            reserve[pool] = max(reserve.get(pool, 0), peak)
        # Preserve the order of reasons through JSON serializers that sort keys.
        for pool in sorted(reserve):
            if pool not in request.available:
                reasons.append("unknown:" + pool)
            elif request.available[pool] < reserve[pool]:
                reasons.append("short:" + pool)
        if request.latency_us and offer.upper_us > request.latency_us:
            reasons.append("latency")
        if offer is not original:
            if original.blocked:
                reasons.append("fallback_blocked")
            if request.quality != "evaluated":
                reasons.append("quality")
            # Require >1.05x even at opposite ends of the cost envelopes.
            if (original.expected_us - original.error_us) * 100 <= offer.upper_us * 105:
                reasons.append("margin")
        if reasons:
            rejected[offer.name] = tuple(dict.fromkeys(reasons))
        else:
            options.append((offer, reserve))
    if not options:
        return Decision(ORIGINAL, {}, rejected, False)

    winner, reservation = min(options, key=lambda pair: (
        pair[0].upper_us, pair[0].counters.get("transfer_bytes", 0), pair[0].name))
    return Decision(winner.name, reservation, rejected, True)


def trace(request: Admission) -> dict:
    """Portable evidence, deliberately excluding the backend's commands and credentials."""
    return {"version": 1, "request": asdict(request), "decision": asdict(decide(request))}


def admission(raw: dict) -> Admission:
    """Only accept the declared fields. A strategy has no executable configuration."""
    if not isinstance(raw, dict) or not isinstance(raw.get("offers"), (tuple, list)) or len(raw["offers"]) > 64:
        raise ValueError("invalid admission")
    try:
        offers = tuple(Offer(**row) for row in raw["offers"])
        return Admission(**{**raw, "offers": offers})
    except TypeError as exc:
        raise ValueError("invalid offer") from exc


def replay(record: dict, *, limits: dict[str, int] | None = None) -> dict:
    """Recompute a trace without acting on it or trusting a saved decision."""
    if not isinstance(record, dict) or set(record) != {"version", "request", "decision"}:
        raise ValueError("invalid trace")
    count(record["version"], 1, 1)
    request = admission(record["request"])
    if limits is not None:
        pools = request.available.copy()
        for pool, cap in _amounts(limits).items():
            if pool not in pools:
                raise ValueError("unobserved resource")
            pools[pool] = min(pools[pool], cap)
        request = replace(request, available=pools)
    return trace(request)
