#!/usr/bin/env python3
"""Equal-conditions System One benchmark matrix: HIP vs SYCL, Decider 2B and d1-2B.

Measures one model on one engine per invocation over synthetic deterministic
states and fixed per-cell question mixes.  Drives the engine directly over the
SCORE/SETSCORE stdio wire protocol by default, or over an existing HTTP
``POST /v1/systemone`` endpoint with ``--http URL``.

Profiles and safety:
  --profile sycl           SYCL engine.
  --profile hip            HIP engine.
  --profile hip-exclusive  HIP engine on an exclusive device; REFUSES unless
                           TINTERO_BENCH_EXCLUSIVE_AUTHORIZED=1 is set.

The compute device is explicit: ``--device`` names a DRM card (e.g. ``card0``)
or a PCI address (e.g. ``0000:03:00.0``).  Passing ``--lock-file PATH`` also
requires this process or an ancestor to hold a FLOCK write lock on PATH
before any device use.  For the SYCL profile the child env defaults
ONEAPI_DEVICE_SELECTOR=level_zero:gpu; any other device visibility must be
passed explicitly with ``--env``.  The caller's environment is otherwise
inherited, apart from TINTERO_* keys and the HIP_VISIBLE_DEVICES,
HIP_DEVICE_ORDINAL, GPU_DEVICE_ORDINAL and CUDA_VISIBLE_DEVICES keys.

No model paths or model values are embedded.  Tokenizers/configs/GGUFs and d1
calibration are read at runtime from the paths given on the command line;
synthetic states and questions are generated deterministically by this tool.

Usage:
  python bench_matrix.py --profile sycl --device 0000:03:00.0 \
      --model decider-2b --engine /path/to/engine \
      --model-dir /path/to/model-dir --model-path /path/to/model.gguf \
      --contexts 64,256,1024 --questions 1,16,17 --repeats 5 \
      --out results/sycl-decider-hip.json
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import math
import os
import platform
import random
import re
import shutil
import statistics
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools" / "systemone", ROOT / "tools" / "systemone" / "d1"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve.systemone.adapters.decider import DeciderAdapter  # noqa: E402
from serve.systemone.adapters.d1 import D1Adapter  # noqa: E402
from serve.systemone.native_backend import StdioTransport  # noqa: E402
from serve.systemone.types import ParsedRequest, Question  # noqa: E402
from serve.systemone.wire import decode_score, encode_score  # noqa: E402
from serve.systemone.wire_set import decode_set_score, encode_set_score  # noqa: E402
from measure_score import (  # noqa: E402
    EnergyMeter,
    _hwmon_pci,
    fdinfo_memory,
    proc_status,
    sample_intel_gpu_top,
)

SCHEMA = "tintero.systemone.bench-matrix.v1"
EXCLUSIVE_DEVICE_AUTH_ENV = "TINTERO_BENCH_EXCLUSIVE_AUTHORIZED"

MODEL_DEFAULTS = {
    "decider-2b": {
        "max_context": 16384,
        "adapter": "decider",
    },
    "d1-2b": {
        "max_context": 8192,
        "adapter": "d1",
    },
}

PROFILE_DEFAULTS = {
    "sycl": {
        "backend": "sycl",
        "device_label": "SYCL device",
        "exclusive": False,
    },
    "hip": {
        "backend": "hip",
        "device_label": "HIP device",
        "exclusive": False,
    },
    "hip-exclusive": {
        "backend": "hip",
        "device_label": "HIP device (exclusive)",
        "exclusive": True,
    },
}

# Baseline sanity guard for shared-device contention.  The baseline fixed
# overhead is sampled after engine load (or, in rederive, from the first cell
# start), so a foreign process already resident on the device is absorbed into
# it and the delta-change rule alone scores a static contender as 0.  A
# baseline above this ceiling is flagged `shared_device_baseline_suspect`.
SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES = 512 * 1024 * 1024

VOCAB = [
    "alder", "amber", "anchor", "arbor", "atlas", "bail", "baker", "beacon", "berth",
    "birch", "bishop", "blade", "bloom", "board", "braid", "brass", "brick", "bridge",
    "brook", "brush", "cabin", "cable", "cairn", "camera", "canal", "candle", "canvas",
    "carbon", "cargo", "cart", "castle", "cedar", "cellar", "cement", "chain", "chair",
    "chalk", "chart", "cherry", "chisel", "cinder", "circle", "clay", "cleft", "cliff",
    "clock", "cloth", "cloud", "clover", "coast", "coffer", "column", "comb", "compass",
    "copper", "coral", "cord", "cork", "corner", "cotton", "cove", "crate", "crest",
    "crown", "crystal", "cup", "current", "curtain", "cycle", "daisy", "dam", "delta",
    "denim", "depot", "desert", "dial", "ditch", "dock", "dome", "door", "draft", "drain",
    "drawer", "drift", "drum", "dune", "eagle", "earth", "edge", "elder", "ember", "engine",
    "fabric", "falcon", "fence", "fern", "ferry", "fiber", "field", "figure", "file",
    "filter", "fir", "flint", "floor", "flower", "flute", "foam", "forest", "forge",
    "fork", "fort", "fossil", "frame", "frost", "funnel", "furrow", "gable", "garden",
    "gate", "gauge", "geese", "girder", "glade", "glass", "globe", "goose", "grain",
    "granite", "grape", "grass", "gravel", "green", "grove", "hammer", "harbor", "harvest",
    "hazel", "hearth", "hedge", "helm", "heron", "hinge", "hollow", "honey", "horn",
    "house", "ice", "inlet", "iron", "island", "ivory", "ivy", "jade", "jasper", "jewel",
    "joint", "journal", "keel", "kettle", "kiln", "kite", "knot", "label", "ladder",
    "lake", "lane", "lantern", "larch", "latch", "leaf", "ledge", "lemon", "lever",
    "light", "lilac", "lily", "linen", "linseed", "lizard", "loam", "lock", "lodge",
    "loom", "lumber", "lupine", "maple", "marble", "margin", "marsh", "mast", "meadow",
    "medal", "messenger", "metal", "mill", "mint", "mirror", "mist", "mortar", "moss",
    "mound", "mug", "nail", "nettle", "nib", "nozzle", "oak", "oar", "ocean", "olive",
    "onyx", "opal", "orchard", "ore", "otter", "oval", "owl", "oxide", "oyster", "paddle",
    "page", "pallet", "panel", "paper", "pebble", "pencil", "peony", "pepper", "perch",
    "petal", "pier", "pigeon", "pillar", "pine", "pipe", "pitch", "plain", "plane",
    "plank", "plant", "plate", "plaza", "plinth", "plow", "plum", "pocket", "polar",
    "pond", "poppy", "porch", "portal", "pot", "prairie", "prism", "pulley", "pump",
    "quarry", "quartz", "quill", "quince", "raft", "rail", "rain", "ramp", "raven",
    "reed", "reef", "ribbon", "ridge", "rivet", "river", "robin", "rock", "rod", "roof",
    "rope", "rose", "rowan", "rudder", "rue", "rug", "sail", "salmon", "salt", "sandal",
    "sap", "satin", "scale", "scarf", "screw", "scythe", "sea", "seal", "seed", "shale",
    "shawl", "shed", "shell", "shore", "sickle", "sieve", "sign", "silk", "sill", "sinew",
    "skiff", "slate", "sled", "sledge", "slip", "slope", "socket", "soil", "solder",
    "spade", "spar", "spark", "spindle", "spire", "spoke", "spool", "spruce", "spur",
    "stair", "stalk", "stall", "stamp", "stand", "stave", "steam", "steel", "stem",
    "stile", "stitch", "stone", "stool", "storm", "stove", "straw", "stream", "string",
    "stripe", "stud", "stump", "suede", "sumac", "sunset", "swift", "sycamore", "table",
    "tack", "tallow", "tank", "tannin", "tarp", "tassel", "thatch", "thistle", "thorn",
    "thread", "tide", "tile", "timber", "tin", "tinder", "tine", "tray", "tread", "tree",
    "trill", "trough", "trout", "trunk", "tufa", "tulip", "tundra", "turret", "twig",
    "twine", "udder", "umber", "valley", "vane", "vault", "velvet", "verbena", "vessel",
    "vine", "violet", "wagon", "wafer", "wall", "walnut", "walrus", "warp", "wattle",
    "wave", "wax", "weave", "wedge", "well", "wheel", "whet", "wick", "wicker", "willow",
    "wind", "window", "wing", "wire", "wisps", "wood", "wool", "wren", "yarn", "yarrow",
    "yew", "yolk", "zenith", "zinc",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_sha(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def git_info() -> dict:
    try:
        commit = os.popen(f"git -C {ROOT} rev-parse HEAD").read().strip()
        branch = os.popen(f"git -C {ROOT} rev-parse --abbrev-ref HEAD").read().strip()
        dirty = bool(os.popen(f"git -C {ROOT} status --porcelain --untracked-files=no").read().strip())
        return {"commit": commit, "branch": branch, "dirty": dirty}
    except Exception:
        return {"commit": "unknown", "branch": "unknown", "dirty": None}


# --------------------------------------------------------------------------- safety


def _ancestor_pids() -> set[int]:
    """This process and all of its current ancestors (from /proc/<pid>/stat)."""
    out: set[int] = set()
    pid = os.getpid()
    while pid > 0 and pid not in out:
        out.add(pid)
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            pid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            break
    return out


def _flock_held(path: Path) -> bool:
    """True iff path has a FLOCK write lock held by this process or an ancestor."""
    try:
        st = path.stat()
    except OSError:
        return False
    want = f"{os.major(st.st_dev):02x}:{os.minor(st.st_dev):02x}:{st.st_ino}"
    ancestors = _ancestor_pids()
    try:
        lines = Path("/proc/locks").read_text().splitlines()
    except OSError:
        return False
    for line in lines:
        parts = line.split()
        # e.g. "12: FLOCK  ADVISORY  WRITE 1915814 00:32:228758 0 EOF"
        if len(parts) >= 6 and parts[1] == "FLOCK" and parts[3] == "WRITE" and parts[5] == want:
            try:
                holder = int(parts[4])
            except ValueError:
                continue
            if holder in ancestors:
                return True
    return False


def enforce_profile_safety(profile: str, lock_file: Path | None = None) -> None:
    info = PROFILE_DEFAULTS.get(profile)
    if info is None:
        raise SystemExit(f"unknown profile {profile!r}")
    if info.get("exclusive"):
        if os.environ.get(EXCLUSIVE_DEVICE_AUTH_ENV) != "1":
            print(f"Refusing {profile} profile: set {EXCLUSIVE_DEVICE_AUTH_ENV}=1 to confirm "
                  "the device is available for an exclusive benchmark.", file=sys.stderr)
            raise SystemExit(2)
    if lock_file is not None and not _flock_held(lock_file):
        print(f"Refusing {profile} profile: FLOCK {lock_file} is not held by this process or "
              f"an ancestor; wrap the command in 'flock {lock_file} ...'.", file=sys.stderr)
        raise SystemExit(2)


def public_engine_env(env: dict[str, str]) -> dict[str, str]:
    """Whitelist of known device/engine tuning keys (no secrets or unrelated env)."""
    wanted = {
        "ONEAPI_DEVICE_SELECTOR", "ROCR_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES", "HIP_DEVICE_ORDINAL",
        "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
        "TINTERO_QWEN4_MTP", "TINTERO_SCORE_NO_SNAPSHOT",
        "TINTERO_LFM3_MEMORY_REPORT",
    }
    return {k: v for k, v in sorted(env.items()) if k in wanted}


def build_engine_env(profile: str, model: str, extra: dict[str, str] | None = None) -> dict[str, str]:
    # Never inherit TINTERO_* tuning from the caller; explicit flags/env only.
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    for key in ("HIP_VISIBLE_DEVICES", "HIP_DEVICE_ORDINAL", "GPU_DEVICE_ORDINAL",
                "CUDA_VISIBLE_DEVICES"):
        env.pop(key, None)
    backend = PROFILE_DEFAULTS[profile]["backend"]
    if backend == "sycl":
        env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    if model == "decider-2b" and backend == "hip":
        env.setdefault("TINTERO_QWEN4_MTP", "0")
        # Like-for-like recompute: the SYCL SCORE engine has no snapshot path.
        env.setdefault("TINTERO_SCORE_NO_SNAPSHOT", "1")
    if model == "d1-2b":
        env.setdefault("TINTERO_LFM3_MEMORY_REPORT", "1")
    if extra:
        env.update(extra)
    return env


def default_engine_args(profile: str, model: str, engine_args: list[str]) -> list[str]:
    """Return explicit engine args, or the SYCL/Decider comparison defaults."""
    if engine_args:
        return list(engine_args)
    if model == "decider-2b" and PROFILE_DEFAULTS[profile]["backend"] == "sycl":
        return ["--cache-mib", "4096", "--preload-projections"]
    return []


def _amdgpu_cards(cards: list[dict] | None = None) -> list[dict]:
    cards = _drm_cards() if cards is None else cards
    return [c for c in cards if any(kind == "amdgpu" for _n, kind, _p in c.get("hwmons", []))]


def enforce_engine_device_visibility(profile: str, env_extra: dict[str, str]) -> None:
    """Refuse ambiguous HIP device visibility before launching an engine."""
    if PROFILE_DEFAULTS[profile]["backend"] != "hip":
        return
    visible = env_extra.get("ROCR_VISIBLE_DEVICES")
    if visible is None:
        visible = os.environ.get("ROCR_VISIBLE_DEVICES")
    if visible:
        return
    cards = _amdgpu_cards()
    if len(cards) > 1:
        names = ", ".join(f"{c['name']} ({Path(c['dev_real']).name})" for c in cards)
        raise SystemExit(
            f"refusing {profile} profile: {len(cards)} amdgpu cards are present ({names}) and "
            "ROCR_VISIBLE_DEVICES is not set; pass --env ROCR_VISIBLE_DEVICES=<device> or set "
            "ROCR_VISIBLE_DEVICES in the environment")


def resolve_compute_pci(ctx: "DeviceContext", requested: str | None) -> str:
    expected = (ctx.pci_address or "").strip().lower()
    if not expected:
        raise SystemExit(f"could not resolve a PCI address for device {ctx.card_name!r}")
    if requested is not None:
        norm = requested.strip().lower()
        if not norm or norm != expected:
            raise SystemExit(
                f"--compute-pci {requested!r} does not match the --device PCI address "
                f"{expected!r}; --device selects the compute GPU")
    return expected


def enforce_energy_hwmon_device(hwmon: str | Path | None, pci_address: str | None) -> None:
    if hwmon is None:
        return
    expected = (pci_address or "").strip().lower()
    actual = _hwmon_pci(Path(hwmon))
    if actual is None or not expected or actual != expected:
        raise SystemExit(
            f"--energy-hwmon {str(hwmon)!r} maps to PCI {actual!r}, which does not match "
            f"the device PCI address {expected or 'unknown'!r}")


def require_energy_sensor(meter: EnergyMeter, context: str) -> None:
    if not (meter.has_counter() or meter.has_power()):
        raise RuntimeError(f"no energy sensor found for {context}")


# --------------------------------------------------------------------------- device


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except OSError:
        return None


def _read_int(path: Path) -> int | None:
    text = _read_text(path)
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _drm_cards() -> list[dict]:
    cards = []
    root = Path("/sys/class/drm")
    if not root.is_dir():
        return cards
    for card in sorted(root.iterdir(), key=lambda p: p.name):
        if not re.match(r"^card\d+$", card.name):
            continue
        dev = card / "device"
        vendor = _read_text(dev / "vendor")
        device_id = _read_text(dev / "device")
        hwmons = []
        hd = dev / "hwmon"
        if hd.is_dir():
            for hw in sorted(hd.iterdir(), key=lambda p: p.name):
                if hw.name.startswith("hwmon"):
                    hwmons.append((hw.name, _read_text(hw / "name"), hw))
        cards.append({
            "card": card,
            "name": card.name,
            "vendor": vendor,
            "device_id": device_id,
            "dev_real": str(dev.resolve()) if dev.exists() else str(dev),
            "hwmons": hwmons,
        })
    return cards


@dataclass
class DeviceContext:
    profile: str
    backend: str
    label: str
    card: Path | None = None
    card_name: str | None = None
    pci_dir: str | None = None
    pci_address: str | None = None
    hwmon: Path | None = None
    vendor: str | None = None
    device_id: str | None = None

    @classmethod
    def detect(cls, profile: str, device: str) -> "DeviceContext":
        backend = PROFILE_DEFAULTS[profile]["backend"]
        ctx = cls(profile=profile, backend=backend, label=PROFILE_DEFAULTS[profile]["device_label"])
        wanted_hw = "xe" if backend == "sycl" else "amdgpu"
        selector = (device or "").strip().lower()
        if not selector:
            raise RuntimeError("an explicit device selector is required (DRM card name or PCI address)")
        cards = _drm_cards()
        candidates = [
            c for c in cards if any(hw_kind == wanted_hw for _n, hw_kind, _p in c["hwmons"])
        ]
        matches = []
        for c in candidates:
            card_name = c["name"].lower()
            bdf = Path(c["dev_real"]).name.lower()
            if selector == card_name or selector == bdf or bdf.endswith(":" + selector):
                matches.append(c)
        if not matches:
            available = ", ".join(
                f"{c['name']} ({Path(c['dev_real']).name})" for c in candidates
            ) or "none"
            raise RuntimeError(f"no {backend} device matches {device!r}; available: {available}")
        if len(matches) > 1:
            raise RuntimeError(f"device selector {device!r} matches multiple cards for {profile}")
        selected = matches[0]
        ctx.card = selected["card"]
        ctx.card_name = selected["name"]
        ctx.pci_dir = selected["dev_real"]
        ctx.pci_address = Path(selected["dev_real"]).name.lower()
        ctx.vendor = selected["vendor"]
        ctx.device_id = selected["device_id"]
        for hw_name, hw_kind, hw_path in selected["hwmons"]:
            if hw_kind == wanted_hw:
                # Resolve to /sys/class/hwmon/hwmonN when available (stable path).
                resolved = Path("/sys/class/hwmon") / hw_name
                ctx.hwmon = resolved if resolved.exists() else hw_path
                break
        if ctx.hwmon is None:
            raise RuntimeError(f"could not map {wanted_hw} hwmon to {selected['name']} "
                               f"({selected['dev_real']})")
        return ctx

    def sysfs_path(self, name: str) -> Path | None:
        if self.card is None:
            return None
        p = self.card / "device" / name
        return p if p.exists() else None

    def read_sysfs_mem(self) -> dict[str, int]:
        out = {}
        for key in ("mem_info_vram_used", "mem_info_vram_total", "mem_info_gtt_used",
                    "mem_info_gtt_total", "mem_info_vis_vram_used", "mem_info_vis_vram_total"):
            p = self.sysfs_path(key)
            val = _read_int(p) if p is not None else None
            if val is not None:
                out[key] = val
        return out

    def read_clocks(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.card is not None:
            for fname in ("power_state", "gpu_busy_percent"):
                p = self.sysfs_path(fname)
                val = _read_text(p) if p is not None else None
                if val is not None:
                    out[fname] = val
        if self.hwmon is not None:
            for fname in ("power1_label", "power1_cap", "power1_cap_interval",
                          "freq1_input", "freq1_label", "freq2_input", "freq2_label"):
                p = self.hwmon / fname
                val = _read_text(p)
                if val is not None:
                    out[f"hwmon_{fname}"] = val
        if self.backend == "sycl" and self.card is not None:
            for gt in ("gt0", "gt1"):
                base = self.card / "device" / "tile0" / gt / "freq0"
                if not base.is_dir():
                    continue
                for fname in ("act_freq", "cur_freq", "rp0_freq", "max_freq", "min_freq",
                              "power_profile", "throttle"):
                    val = _read_text(base / fname)
                    if val is not None:
                        out[f"tile0_{gt}_{fname}"] = val
                thr = base / "throttle" / "throttle_reason"
                if thr.exists():
                    val = _read_text(thr)
                    if val is not None:
                        out[f"tile0_{gt}_throttle_reason"] = val
        return out


# --------------------------------------------------------------------------- synthetic inputs


def _seed(*parts: Any) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


def state_prefix_tokens(adapter: Any, model: str, state: str) -> int:
    """Count the planned state prefix tokens through the adapter's public plan()."""
    probe = Question(
        id="state-probe",
        type="choice",
        instructions="Select the first option.",
        criteria={"a": "First candidate.", "b": "Second candidate."},
        isolated=True,
    )
    if model == "decider-2b":
        request = ParsedRequest(
            model="decider-2b",
            state=state,
            questions=(probe,),
            independent=True,
            abstain_below=0.0,
            max_state_tokens=32768,
            layout="state_first",
            isolated=False,
        )
    else:
        request = ParsedRequest(
            model="d1-2b",
            state=state,
            questions=(probe,),
            independent=True,
            abstain_below=0.0,
            layout="state_first",
        )
    planned, _plan_state = adapter.plan(request)
    return len(planned.prefix_ids)


def build_synthetic_state(adapter: Any, model: str, target_tokens: int, seed_key: int) -> tuple[str, int]:
    """Deterministic synthetic word-stream state whose model prefix is ~target_tokens."""
    rng = random.Random(seed_key)
    max_words = max(16, int(target_tokens * 2.5) + 64)
    words = [VOCAB[rng.randrange(len(VOCAB))] for _ in range(max_words)]

    def text_for(n: int) -> str:
        return " ".join(words[:n])

    def prefix_len(n: int) -> int:
        return state_prefix_tokens(adapter, model, text_for(n))

    lo, hi = 1, max_words
    while lo < hi:
        mid = (lo + hi) // 2
        if prefix_len(mid) >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    best_n = lo
    best_delta = abs(prefix_len(best_n) - target_tokens)
    for n in (max(1, lo - 1), min(max_words, lo + 1)):
        d = abs(prefix_len(n) - target_tokens)
        if d < best_delta:
            best_n, best_delta = n, d
    text = text_for(best_n)
    return text, prefix_len(best_n)


def parse_question_mix(mix: str) -> list[str]:
    pattern = [x.strip() for x in mix.split(",") if x.strip()]
    if not pattern:
        raise ValueError("question mix must not be empty")
    for t in pattern:
        if t not in ("noul", "choice", "score"):
            raise ValueError(f"unknown question type in mix: {t!r}")
    return pattern


def build_questions(nq: int, mix: str) -> tuple[list[Question], dict[str, int]]:
    pattern = parse_question_mix(mix)
    questions: list[Question] = []
    counts = {"noul": 0, "choice": 0, "score": 0}
    for i in range(nq):
        qtype = pattern[i % len(pattern)]
        counts[qtype] += 1
        if qtype == "choice":
            q = Question(
                id=f"q{i}",
                type="choice",
                instructions=f"Select the option that best matches item {i} of the synthetic record.",
                criteria={
                    "alpha": "The first candidate descriptor for the synthetic record.",
                    "beta": "The second candidate descriptor for the synthetic record.",
                    "gamma": "The third candidate descriptor for the synthetic record.",
                    "delta": "The fourth candidate descriptor for the synthetic record.",
                },
                isolated=True,
            )
        elif qtype == "noul":
            q = Question(
                id=f"q{i}",
                type="noul",
                instructions=f"Decide whether claim {i} holds for the synthetic record.",
                criteria={
                    "true": "The synthetic record supports the claim.",
                    "false": "The synthetic record does not support the claim.",
                },
                isolated=True,
            )
        else:
            q = Question(
                id=f"q{i}",
                type="score",
                instructions=f"Rate item {i} of the synthetic record on the five-level scale.",
                criteria=[
                    "Very low",
                    "Low",
                    "Moderate",
                    "High",
                    "Very high",
                ],
                isolated=True,
            )
        questions.append(q)
    return questions, counts


def plan_request(adapter: Any, model: str, state: str, questions: list[Question]):
    if model == "decider-2b":
        request = ParsedRequest(
            model="decider-2b",
            state=state,
            questions=tuple(questions),
            independent=True,
            abstain_below=0.0,
            max_state_tokens=32768,
            layout="state_first",
            isolated=False,
        )
        return adapter.plan(request)[0]
    request = ParsedRequest(
        model="d1-2b",
        state=state,
        questions=tuple(questions),
        independent=True,
        abstain_below=0.0,
        layout="state_first",
    )
    return adapter.plan(request)[0]


def request_structure(request: Any, model: str) -> dict:
    if model == "decider-2b":
        rows = request.rows
        totals = [len(request.prefix_ids) + len(r.suffix_ids) for r in rows]
        return {
            "rows": len(rows),
            "sets": None,
            "slots": sum(len(r.slots) for r in rows),
            "max_request_tokens": max(totals) if totals else 0,
            "sum_request_tokens": sum(totals),
            "suffix_tokens_total": sum(len(r.suffix_ids) for r in rows),
            "suffix_tokens_max": max((len(r.suffix_ids) for r in rows), default=0),
        }
    sets = request.sets
    totals = [len(request.prefix_ids) + len(s.suffix_ids) for s in sets]
    return {
        "rows": None,
        "sets": len(sets),
        "set_question_counts": [len(s.q_lens) for s in sets],
        "slots": sum(len(s.slots) for s in sets),
        "max_request_tokens": max(totals) if totals else 0,
        "sum_request_tokens": sum(totals),
        "suffix_tokens_total": sum(len(s.suffix_ids) for s in sets),
        "suffix_tokens_max": max((len(s.suffix_ids) for s in sets), default=0),
    }


def http_body(model: str, state: str, questions: list[Question]) -> dict:
    qmap = {
        q.id: {
            "type": q.type,
            "instructions": q.instructions,
            "criteria": q.criteria,
        }
        for q in questions
    }
    options: dict[str, Any] = {"independent": True, "layout": "state_first"}
    if model == "decider-2b":
        options.update({"abstain_below": 0.0, "max_state_tokens": 32768, "isolated": False})
    return {"model": model, "state": state, "questions": qmap, "options": options}


@dataclass
class Cell:
    target_context: int
    nq: int
    mix: str
    cell_id: str
    state_text: str
    state_sha256: str
    questions: list[Question]
    questions_sha256: str
    question_type_counts: dict[str, int]
    state_tokens: int
    capped: bool
    desired_state_tokens: int
    request: Any = None
    body_bytes: bytes | None = None
    structure: dict = field(default_factory=dict)
    meta: dict = field(default_factory=dict)


def build_cells(model: str, adapter: Any, contexts: list[int], questions: list[int],
                mix: str, max_context: int) -> list[Cell]:
    cells: list[Cell] = []
    state_cache: dict[int, tuple[str, int]] = {}
    seed_base = 0x51A7E
    for target in contexts:
        desired = min(target, max_context)
        capped_by_limit = target > max_context
        for nq in questions:
            cell_id = f"ctx{target}_q{nq}_{re.sub(r'[^a-z0-9]+', '-', mix.lower())}"
            questions_obj, counts = build_questions(nq, mix)
            state_target = desired
            state_text = ""
            state_tokens = 0
            req = None
            structure = {}
            for attempt in range(8):
                if state_target not in state_cache:
                    state_cache[state_target] = build_synthetic_state(
                        adapter, model, state_target, _seed("synthetic-state", state_target, seed_base))
                state_text, state_tokens = state_cache[state_target]
                req = plan_request(adapter, model, state_text, questions_obj)
                structure = request_structure(req, model)
                if structure["max_request_tokens"] <= max_context:
                    break
                over = structure["max_request_tokens"] - max_context
                new_target = max(2, state_target - over - 2)
                if new_target == state_target:
                    new_target -= 2
                state_target = new_target
                capped_by_limit = True
            else:
                raise RuntimeError(f"could not fit {cell_id} under max_context {max_context}")
            q_canon = [
                {"id": q.id, "type": q.type, "instructions": q.instructions,
                 "criteria": q.criteria}
                for q in questions_obj
            ]
            body_bytes = json.dumps(http_body(model, state_text, questions_obj),
                                    ensure_ascii=False).encode("utf-8")
            cell = Cell(
                target_context=target,
                nq=nq,
                mix=mix,
                cell_id=cell_id,
                state_text=state_text,
                state_sha256=sha256_text(state_text),
                questions=questions_obj,
                questions_sha256=canonical_sha(q_canon),
                question_type_counts=counts,
                state_tokens=state_tokens,
                capped=capped_by_limit,
                desired_state_tokens=desired,
                request=req,
                body_bytes=body_bytes,
                structure=structure,
            )
            cell.meta = {
                "cell_id": cell_id,
                "requested_state_tokens": target,
                "desired_state_tokens": desired,
                "state_tokens_used": state_tokens,
                "state_capped_by_engine_context_limit": bool(capped_by_limit),
                "state_sha256": cell.state_sha256,
                "question_count": nq,
                "question_mix": mix,
                "question_type_counts": counts,
                "questions_sha256": cell.questions_sha256,
                **structure,
            }
            cells.append(cell)
    return cells


# --------------------------------------------------------------------------- stats/energy


def _stats(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "median": None, "p50": None, "p95": None, "p99": None,
                "mean": None, "stdev": None, "min": None, "max": None}
    a = np.asarray(values, dtype=np.float64)
    return {
        "n": int(a.size),
        "median": float(np.percentile(a, 50)),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "mean": float(a.mean()),
        "stdev": float(a.std(ddof=1)) if a.size > 1 else 0.0,
        "min": float(a.min()),
        "max": float(a.max()),
    }


def _primary_energy_label(meter: EnergyMeter, power: dict[str, float]) -> str | None:
    labels = list(power)
    if not labels:
        return None
    for label in labels:
        low = label.lower()
        if low in ("card", "ppt") or "ppt" in low or "card" in low:
            return label
    return labels[0]


def _energy_label(meter: EnergyMeter) -> str:
    if meter.has_counter():
        descriptions = []
        for label, path in sorted(meter.energy_sources.items()):
            descriptions.append(f"{label}={path} (µJ)")
        return "Intel xe hwmon energy counter (" + ", ".join(descriptions) + "), gross integrated"
    if meter.has_power():
        sensors = []
        for label, (path, _scale) in sorted(meter.power_sensors.items()):
            sensors.append(f"{label}={path} (µW)")
        return ("amdgpu hwmon power sampling (" + ", ".join(sensors) +
                f"; trapezoid integration at {meter.hz:g} Hz)")
    return "no energy sensor"


def _chunks_stable(series: dict[str, list[float]], tolerance_w: float,
                   rel_tolerance: float) -> bool:
    for values in series.values():
        if len(values) < 3:
            return False
        window = values[-3:]
        med = statistics.median(window)
        spread = max(window) - min(window)
        if spread > max(tolerance_w, rel_tolerance * abs(med)):
            return False
    return True


def _low_mode_median(values: list[float]) -> float:
    ordered = sorted(values)
    k = max(1, int(math.ceil(len(ordered) * 0.4)))
    return float(statistics.median(ordered[:k]))


def measure_stable_idle_baseline(meter: EnergyMeter, *, min_seconds: float = 30.0,
                                 max_seconds: float = 120.0, chunk_seconds: float = 2.0,
                                 tolerance_w: float = 0.5, rel_tolerance: float = 0.10
                                 ) -> dict[str, Any]:
    """Measure a stable idle power baseline (settle >= min_seconds, bounded).

    Samples power in ``chunk_seconds`` windows.  Waits until at least
    ``min_seconds`` have elapsed and the last three chunks are stable within
    max(tolerance_w, rel_tolerance*median), bounded by ``max_seconds``.  If
    stability is not reached by the bound, falls back to the median of the
    low-mode chunks (lowest 40%).
    """
    if chunk_seconds <= 0:
        raise ValueError("chunk_seconds must be > 0")
    started = time.monotonic()
    chunks: list[dict[str, Any]] = []
    series: dict[str, list[float]] = {}
    stable = False
    while True:
        chunk = meter.measure_idle(chunk_seconds)
        elapsed = time.monotonic() - started
        chunks.append({"t_s": round(elapsed, 3), "power_w": dict(chunk.get("power_w") or {})})
        for label, val in (chunk.get("power_w") or {}).items():
            if isinstance(val, (int, float)):
                series.setdefault(label, []).append(float(val))
        if elapsed >= min_seconds:
            stable = _chunks_stable(series, tolerance_w, rel_tolerance)
            if stable:
                break
        if elapsed >= max_seconds:
            break
    labels = sorted(series)
    stable_power = {}
    low_mode = {}
    for label in labels:
        vals = series[label]
        stable_power[label] = float(statistics.median(vals[-5:])) if stable else None
        low_mode[label] = _low_mode_median(vals)
    power_w = {label: (stable_power[label] if stable else low_mode[label])
               for label in labels}
    return {
        "method": meter.method,
        "hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
        "power_cap_w": meter.power_cap_w,
        "seconds": round(time.monotonic() - started, 3),
        "chunks": len(chunks),
        "chunk_seconds": chunk_seconds,
        "min_seconds": min_seconds,
        "max_seconds": max_seconds,
        "tolerance_w": tolerance_w,
        "relative_tolerance": rel_tolerance,
        "stable": bool(stable),
        "power_w": power_w,
        "stable_power_w": stable_power,
        "low_mode_median_w": low_mode,
        "min_w": {label: float(min(series[label])) for label in labels},
        "max_w": {label: float(max(series[label])) for label in labels},
        "sample_power_w": {label: series[label] for label in labels},
    }


def parse_lfm3_memory_lines(lines: list[str]) -> list[dict]:
    rows = []
    for line in lines:
        if not line.startswith("LFM3 SET "):
            continue
        row: dict[str, Any] = {}
        for token in line.split()[2:]:
            if "=" not in token:
                continue
            k, v = token.split("=", 1)
            if k in ("rid", "set"):
                row[k] = v
            else:
                try:
                    row[k] = int(v)
                except ValueError:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
        rows.append(row)
    return rows


# --------------------------------------------------------------------------- engine drivers


class StdioDriver:
    def __init__(self, profile: str, model: str, engine: Path, model_path: Path,
                 max_context: int, engine_args: list[str], env_extra: dict[str, str],
                 timeout: float, device_label: str | None = None):
        self.profile = profile
        self.model = model
        self.backend = PROFILE_DEFAULTS[profile]["backend"]
        self.env = build_engine_env(profile, model, env_extra)
        argv = [str(engine), "--model", str(model_path), "--max-context", str(max_context),
                *engine_args]
        label = device_label or PROFILE_DEFAULTS[profile]["device_label"]
        # StdioTransport merges its ``env`` over os.environ.copy().  Pass the
        # sanitized mapping as the complete environment by temporarily making
        # it this process's environment while the transport spawns the engine,
        # then restore immediately afterwards.
        saved_env = os.environ.copy()
        try:
            os.environ.clear()
            os.environ.update(self.env)
            self.transport = StdioTransport(argv, env=self.env, backend=self.backend,
                                            device=label,
                                            timeout=timeout)
        finally:
            os.environ.clear()
            os.environ.update(saved_env)
        self.info = dict(self.transport.engine_info())
        self.pid = self.transport._proc.pid
        info_ctx = self.info.get("ctx")
        if isinstance(info_ctx, str) and info_ctx.isdigit():
            self.max_context = int(info_ctx)
        else:
            self.max_context = max_context

    def close(self) -> None:
        self.transport.close()

    def stderr_tail(self, limit: int = 100000) -> str:
        return self.transport.stderr_tail(limit)

    def run(self, cell: Cell) -> tuple[float, dict[str, Any], str]:
        req = cell.request
        if self.model == "decider-2b":
            rid = self.transport.next_rid()
            line = encode_score(rid, req)
            t0 = time.perf_counter()
            lines = list(self.transport.score_lines(rid, line))
            dt = time.perf_counter() - t0
            _logits, timings = decode_score(rid, req, lines)
            timings_dict = {
                "prefill_ms": float(timings.prefill_ms),
                "rows_ms": float(timings.rows_ms),
                "prefix_tokens": int(timings.prefix_tokens),
                "row_tokens": int(timings.row_tokens),
                "rows": int(timings.rows),
            }
            field_name = "rows_ms"
        else:
            rid = self.transport.next_rid()
            line = encode_set_score(rid, req)
            t0 = time.perf_counter()
            lines = list(self.transport.score_lines(rid, line))
            dt = time.perf_counter() - t0
            _logits, timings = decode_set_score(rid, req, lines)
            timings_dict = {
                "prefill_ms": float(timings.prefill_ms),
                "sets_ms": float(timings.sets_ms),
                "prefix_tokens": int(timings.prefix_tokens),
                "set_tokens": int(timings.set_tokens),
                "sets": int(timings.sets),
            }
            field_name = "sets_ms"
        return dt, timings_dict, rid


class HttpDriver:
    def __init__(self, url: str, model: str, timeout: float):
        self.url = url.rstrip("/")
        if not self.url.endswith("/v1/systemone"):
            self.url += "/v1/systemone"
        self.model = model
        self.timeout = timeout
        base = self.url[:-len("/v1/systemone")]
        self.base_url = base
        self.models_probe = None
        self.max_context = None
        try:
            parts = urlsplit(base + "/v1/models")
            conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(parts.hostname or "127.0.0.1",
                            parts.port or (443 if parts.scheme == "https" else 80), timeout=5)
            try:
                conn.request("GET", parts.path or "/v1/models")
                resp = conn.getresponse()
                raw = resp.read()
                if resp.status == 200:
                    self.models_probe = json.loads(raw.decode("utf-8"))
                    entries = self.models_probe.get("data", []) if isinstance(self.models_probe, dict) else []
                    for entry in entries:
                        if isinstance(entry, dict) and entry.get("id") == model:
                            backend = entry.get("backend")
                            if isinstance(backend, dict):
                                mc = backend.get("max_context")
                                if isinstance(mc, int) and not isinstance(mc, bool):
                                    self.max_context = mc
            finally:
                conn.close()
        except Exception as exc:  # noqa: BLE001
            self.models_probe = {"error": f"{type(exc).__name__}: {exc}"}

    def close(self) -> None:
        return None

    def run(self, cell: Cell) -> tuple[float, dict[str, Any], None]:
        parts = urlsplit(self.url)
        endpoint = parts.path or "/v1/systemone"
        conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(parts.hostname or "127.0.0.1",
                        parts.port or (443 if parts.scheme == "https" else 80), timeout=self.timeout)
        try:
            t0 = time.perf_counter()
            conn.request("POST", endpoint, body=cell.body_bytes,
                         headers={"Content-Type": "application/json"})
            resp = conn.getresponse()
            raw = resp.read()
            dt = time.perf_counter() - t0
            status = resp.status
        finally:
            conn.close()
        if status != 200:
            detail = raw[:500].decode("utf-8", "replace")
            raise RuntimeError(f"HTTP {status} from {self.url}: {detail}")
        payload = json.loads(raw.decode("utf-8"))
        xt = payload.get("x_tintero") if isinstance(payload, dict) else None
        et = xt.get("engine_timings") if isinstance(xt, dict) else None
        timings: dict[str, Any] = {}
        if isinstance(et, dict):
            pre = et.get("prefill_ms")
            if isinstance(pre, (int, float)) and not isinstance(pre, bool):
                timings["prefill_ms"] = float(pre)
            if "rows_ms" in et and isinstance(et["rows_ms"], (int, float)) and not isinstance(et["rows_ms"], bool):
                timings["rows_ms"] = float(et["rows_ms"])
            if "sets_ms" in et and isinstance(et["sets_ms"], (int, float)) and not isinstance(et["sets_ms"], bool):
                timings["sets_ms"] = float(et["sets_ms"])
        return dt, timings, None


def _pid_descendants(pid: int) -> list[int]:
    out = [pid]
    children: dict[int, list[int]] = {}
    try:
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
    except OSError:
        return out
    stack = [pid]
    while stack:
        cur = stack.pop()
        for child in children.get(cur, []):
            if child not in out:
                out.append(child)
                stack.append(child)
    return out


def _find_engine_pid(server_pid: int, model_path: Path, engine_path: Path | None) -> int | None:
    candidates = []
    for pid in _pid_descendants(server_pid):
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if "--decision" not in cmdline:
            continue
        if str(model_path) in cmdline or (engine_path is not None and str(engine_path) in cmdline):
            candidates.append((pid, cmdline))
    if candidates:
        return max(candidates, key=lambda x: x[0])[0]
    return None


# --------------------------------------------------------------------------- sampling helpers


def _fdinfo_device_total(finfo: dict[str, Any]) -> int | None:
    """Per-process device memory (GTT + VRAM) from DRM fdinfo, in bytes."""
    vram_candidates = [finfo[k] for k in ("drm-total-vram0", "drm-total-vram")
                       if isinstance(finfo.get(k), int)]
    vram = max(vram_candidates) if vram_candidates else 0
    gtt = finfo.get("drm-total-gtt")
    gtt = gtt if isinstance(gtt, int) else 0
    if not vram_candidates and "drm-total-gtt" not in finfo:
        return None
    return int(vram + gtt)


def _snapshot_process_device_bytes(snap: dict[str, Any]) -> int | None:
    total = 0
    found = False
    for finfo in (snap.get("fdinfo") or {}).values():
        val = _fdinfo_device_total(finfo)
        if val is not None:
            total += val
            found = True
    return total if found else None


def _card_wide_sysfs_bytes(sysfs: dict[str, Any]) -> int | None:
    vals = [sysfs[k] for k in ("mem_info_vram_used", "mem_info_gtt_used")
            if isinstance(sysfs.get(k), int)]
    return sum(vals) if vals else None


def _memory_snapshot(ctx: DeviceContext, pids: list[int], backend: str) -> dict[str, Any]:
    out: dict[str, Any] = {
        "sysfs": ctx.read_sysfs_mem(),
        "fdinfo": {},
        "process": {},
    }
    for pid in pids:
        finfo = fdinfo_memory(pid, backend)
        if finfo:
            out["fdinfo"][str(pid)] = finfo
        st = proc_status(pid)
        if st:
            out["process"][str(pid)] = st
    return out


def _merge_max_sampled(peaks: dict[str, Any], snap: dict[str, Any]) -> None:
    for key, val in snap.get("sysfs", {}).items():
        if isinstance(val, int):
            peaks.setdefault("sysfs", {})[key] = max(peaks.setdefault("sysfs", {}).get(key, 0), val)
    for pid, finfo in snap.get("fdinfo", {}).items():
        pd = peaks.setdefault("fdinfo", {}).setdefault(pid, {})
        for key, val in finfo.items():
            if isinstance(val, int):
                pd[key] = max(pd.get(key, 0), val)
    for pid, st in snap.get("process", {}).items():
        pd = peaks.setdefault("process", {}).setdefault(pid, {})
        for key, val in st.items():
            if isinstance(val, int):
                pd[key] = max(pd.get(key, 0), val)


def compute_shared_device_flag(
        card_wide_peak: int | None,
        process_fdinfo_peak: int | None,
        baseline_fixed_overhead: int | None,
        threshold: int,
        baseline_overhead_ceiling: int = SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES
) -> dict[str, Any]:
    """Flag shared-device contention relative to the pre-request fixed overhead.

    The raw card-wide-minus-process delta includes a fixed driver/runtime
    overhead (driver memory not attributed to the client fdinfo).  Subtract the
    baseline fixed overhead measured after engine load before any requests and
    compare the *change* in delta against the threshold.  Separately, a sanity
    guard flags a baseline fixed overhead above the ceiling: the baseline is
    sampled after engine load (or from the first cell start in rederive), so a
    foreign process already resident on the device would be absorbed into it.
    """
    baseline_suspect = bool(
        baseline_fixed_overhead is not None
        and baseline_overhead_ceiling is not None
        and baseline_fixed_overhead > baseline_overhead_ceiling)
    if card_wide_peak is None or process_fdinfo_peak is None:
        return {
            "card_wide_minus_process_bytes": None,
            "baseline_fixed_overhead_bytes": baseline_fixed_overhead,
            "baseline_fixed_overhead_ceiling_bytes": baseline_overhead_ceiling,
            "baseline_suspect": baseline_suspect,
            "delta_change_bytes": None,
            "suspected_delta_rule": False,
            "suspected": baseline_suspect,
            "suspected_absolute_delta": False,
        }
    delta = card_wide_peak - process_fdinfo_peak
    delta_change = None
    if baseline_fixed_overhead is not None:
        delta_change = delta - baseline_fixed_overhead
    suspected_delta = bool(delta_change is not None and delta_change > threshold)
    return {
        "card_wide_minus_process_bytes": delta,
        "baseline_fixed_overhead_bytes": baseline_fixed_overhead,
        "baseline_fixed_overhead_ceiling_bytes": baseline_overhead_ceiling,
        "baseline_suspect": baseline_suspect,
        "delta_change_bytes": delta_change,
        "suspected_delta_rule": suspected_delta,
        "suspected": bool(suspected_delta or baseline_suspect),
        "suspected_absolute_delta": bool(delta > threshold),
    }


def _primary_engine_memory(process_fdinfo_peak: int | None, engine_report_peak: int | None
                           ) -> tuple[int | None, str]:
    """Primary engine-attributable device memory (per-process fdinfo or LFM3 report)."""
    candidates: list[tuple[int, str]] = []
    if process_fdinfo_peak is not None:
        candidates.append((process_fdinfo_peak,
                           "per-process DRM fdinfo GTT+VRAM max sampled between requests"))
    if engine_report_peak is not None:
        candidates.append((engine_report_peak,
                           "TINTERO_LFM3_MEMORY_REPORT=1 total_device_bytes in-request peak"))
    if not candidates:
        return None, "unavailable"
    if len(candidates) == 1:
        return candidates[0]
    value, _ = max(candidates, key=lambda x: x[0])
    source = "; ".join(f"{desc}={val}" for val, desc in candidates)
    return value, f"max({source})"


def _rocm_smi_selected(ctx: DeviceContext) -> dict[str, Any] | None:
    if ctx.backend != "hip":
        return None
    try:
        import subprocess
        env = os.environ.copy()
        proc = subprocess.run(["rocm-smi", "--showmeminfo", "vram", "--json"],
                              capture_output=True, text=True, timeout=30, env=env)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"returncode": proc.returncode, "stderr": proc.stderr[-500:]}
        data = json.loads(proc.stdout)
        key = ctx.card_name or "card0"
        return {"card": key, "data": data.get(key), "all_cards": data}
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


# --------------------------------------------------------------------------- main cell loop


def _kfd_pids() -> tuple[set[int], bool]:
    kfd = Path("/sys/class/kfd/kfd/proc")
    if not kfd.is_dir():
        return set(), False
    pids: set[int] = set()
    try:
        for entry in kfd.iterdir():
            if entry.name.isdigit():
                pids.add(int(entry.name))
    except OSError:
        return set(), False
    return pids, True


def _rocm_smi_pids() -> tuple[set[int], bool, list[str]]:
    import subprocess
    env = os.environ.copy()
    notes: list[str] = []
    pids: set[int] = set()
    definitive = False
    try:
        proc = subprocess.run(["rocm-smi", "--showpids", "--json"], capture_output=True,
                              text=True, timeout=30, env=env)
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            system = data.get("system") if isinstance(data, dict) else None
            if isinstance(system, dict):
                definitive = True
                for key in system:
                    text = str(key)
                    if text.startswith("PID"):
                        text = text[3:]
                    if text.isdigit():
                        pids.add(int(text))
            else:
                notes.append("rocm-smi --showpids JSON has no 'system' object")
        else:
            notes.append(f"rocm-smi rc={proc.returncode}")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"rocm-smi --showpids failed: {type(exc).__name__}: {exc}")
    return pids, definitive, notes


def check_exclusive_device(allowed_pids: list[int] | set[int]) -> dict[str, Any]:
    """Refuse unless the device (rocm-smi and KFD) has no process other than allowed_pids."""
    allowed = {int(p) for p in allowed_pids}
    smi_pids, smi_def, smi_notes = _rocm_smi_pids()
    kfd_pids, kfd_def = _kfd_pids()
    all_pids = smi_pids | kfd_pids
    foreign = sorted(all_pids - allowed)
    record = {
        "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "rocm_smi_pids": sorted(smi_pids),
        "kfd_pids": sorted(kfd_pids),
        "allowed_pids": sorted(allowed),
        "foreign_pids": foreign,
        "rocm_smi_definitive": smi_def,
        "kfd_definitive": kfd_def,
        "notes": smi_notes,
    }
    if foreign:
        raise RuntimeError(f"exclusive-device occupancy check failed: foreign process(es) "
                           f"{foreign} (allowed engine pids {sorted(allowed)}); aborting step")
    if not (smi_def or kfd_def):
        raise RuntimeError("exclusive-device occupancy check was not definitive: neither "
                           f"rocm-smi nor KFD answered ({'; '.join(smi_notes)})")
    return record


def run_cell(cell: Cell, driver: Any, meter: EnergyMeter, ctx: DeviceContext,
             pids: list[int], backend: str, args: argparse.Namespace,
             energy_label: str, idle_baseline: dict[str, Any], idle_baseline_index: int,
             shared_device_baseline: dict[str, Any] | None = None,
             warmup_request: bool = True) -> dict:
    # Per-run stable idle baseline (measured at run start and re-checked
    # periodically; not re-measured per cell).
    clocks_before = ctx.read_clocks()
    idle = idle_baseline

    # Warm-up requests (engine warm; excluded from timed metrics and energy).
    for _ in range(args.warmup):
        driver.run(cell)

    t_wall0 = time.perf_counter()
    if meter.has_counter():
        e_before = meter.counter_snapshot()
        sampler = None
    else:
        e_before = {}
        sampler = meter.start_power()

    snap_before = _memory_snapshot(ctx, pids, backend)
    max_sampled: dict[str, Any] = {}
    snapshots = [snap_before]
    _merge_max_sampled(max_sampled, snap_before)

    latencies: list[float] = []
    prefill_ms_values: list[float] = []
    row_set_ms_values: list[float] = []
    rows_ms_values: list[float] = []
    sets_ms_values: list[float] = []
    cell_rids: list[str] = []
    errors: list[str] = []
    try:
        for _ in range(args.repeats):
            dt, timings, rid = driver.run(cell)
            latencies.append(dt)
            if rid is not None:
                cell_rids.append(rid)
            if isinstance(timings.get("prefill_ms"), (int, float)):
                prefill_ms_values.append(float(timings["prefill_ms"]))
            if isinstance(timings.get("rows_ms"), (int, float)):
                rows_ms_values.append(float(timings["rows_ms"]))
                row_set_ms_values.append(float(timings["rows_ms"]))
            if isinstance(timings.get("sets_ms"), (int, float)):
                sets_ms_values.append(float(timings["sets_ms"]))
                row_set_ms_values.append(float(timings["sets_ms"]))
            snap_req = _memory_snapshot(ctx, pids, backend)
            snapshots.append(snap_req)
            _merge_max_sampled(max_sampled, snap_req)
    except Exception as exc:  # noqa: BLE001
        errors.append(f"{type(exc).__name__}: {exc}")
        raise
    finally:
        t_wall1 = time.perf_counter()
        power_stats = sampler.stop() if sampler is not None else None
        e_after = meter.counter_snapshot() if meter.has_counter() else {}
    wall_s = t_wall1 - t_wall0
    snap_after = _memory_snapshot(ctx, pids, backend)
    snapshots.append(snap_after)
    _merge_max_sampled(max_sampled, snap_after)
    clocks_after = ctx.read_clocks()

    # LFM3 memory report (d1): lines emitted for this cell's rid set.
    engine_mem_report = None
    if not isinstance(driver, HttpDriver):
        time.sleep(0.05)
        lines = driver.stderr_tail(200000).splitlines()
        mem_rows = parse_lfm3_memory_lines(lines)
        wanted = set(cell_rids)
        if wanted:
            mem_rows = [r for r in mem_rows if str(r.get("rid")) in wanted]
        if mem_rows:
            engine_mem_report = {
                "sets": len(mem_rows),
                "in_request_peak_total_device_bytes": max(int(r.get("total_device_bytes", 0)) for r in mem_rows),
                "in_request_peak_scratch_bytes": max(int(r.get("scratch_bytes", 0)) for r in mem_rows),
                "weights_bytes": max(int(r.get("weights_bytes", 0)) for r in mem_rows),
                "max_in_request_set_ms": max(float(r.get("set_ms", 0.0)) for r in mem_rows),
            }
    engine_report_peak = (engine_mem_report or {}).get("in_request_peak_total_device_bytes")

    # Per-process fdinfo (GTT+VRAM) is the engine-attributable figure; card-wide
    # sysfs mem_info_* is raw context only.
    process_samples = [x for x in (_snapshot_process_device_bytes(s) for s in snapshots)
                       if x is not None]
    process_fdinfo_peak = max(process_samples) if process_samples else None
    card_wide_samples = [x for x in (_card_wide_sysfs_bytes(s.get("sysfs") or {})
                                     for s in snapshots) if x is not None]
    card_wide_peak = max(card_wide_samples) if card_wide_samples else None
    primary_memory_bytes, primary_memory_source = _primary_engine_memory(
        process_fdinfo_peak, engine_report_peak)
    shared_threshold = int(args.shared_device_threshold_bytes)
    baseline_overhead = (shared_device_baseline or {}).get("fixed_overhead_bytes")
    shared = compute_shared_device_flag(card_wide_peak, process_fdinfo_peak,
                                        baseline_overhead, shared_threshold)
    shared_delta = shared["card_wide_minus_process_bytes"]
    shared_delta_change = shared["delta_change_bytes"]
    shared_suspected = shared["suspected"]
    shared_suspected_absolute = shared["suspected_absolute_delta"]
    shared_baseline_suspect = shared["baseline_suspect"]
    shared_suspected_delta_rule = shared["suspected_delta_rule"]

    lat_ms = [x * 1000.0 for x in latencies]
    latency_sum_s = sum(latencies)
    repeats = len(latencies)
    decisions = repeats * cell.nq
    requests_per_s = repeats / latency_sum_s if latency_sum_s > 0 else None
    decisions_per_s = decisions / latency_sum_s if latency_sum_s > 0 else None

    energy: dict[str, Any] = {
        "method": meter.method,
        "label": energy_label,
        "hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
        "idle_baseline_index": idle_baseline_index,
        "idle_baseline": {
            "index": idle_baseline_index,
            "method": idle.get("method"),
            "power_w": idle.get("power_w"),
            "stable": idle.get("stable"),
            "seconds": idle.get("seconds"),
            "chunks": idle.get("chunks"),
        },
    }
    gross_j: dict[str, float] = {}
    if meter.has_counter() and e_before and e_after:
        gross_j = {label: (e_after[label] - e_before[label]) / 1e6
                   for label in e_before if label in e_after}
        idle_w = {label: float((idle.get("power_w") or {}).get(label, 0.0))
                  for label in gross_j}
        mean_w = {label: (gross_j[label] / wall_s if wall_s > 0 else None)
                  for label in gross_j}
    elif power_stats:
        gross_j = {label: float(stats["joules"]) for label, stats in power_stats.items()}
        idle_w = {label: float((idle.get("power_w") or {}).get(label, 0.0))
                  for label in gross_j}
        mean_w = {label: float(stats["mean_w"]) for label, stats in power_stats.items()}
        energy["power_w_min"] = {label: float(stats["min_w"]) for label, stats in power_stats.items()}
        energy["power_w_max"] = {label: float(stats["max_w"]) for label, stats in power_stats.items()}
        energy["power_samples"] = next(iter(power_stats.values()), {}).get("samples", 0)
    else:
        idle_w = {}
        mean_w = {}
    net_j = {label: gross_j[label] - idle_w.get(label, 0.0) * wall_s for label in gross_j}
    primary_label = _primary_energy_label(meter, gross_j) if gross_j else None
    power_cap_w = meter.power_cap_w
    power_cap_fraction = None
    if power_cap_w and primary_label is not None and mean_w.get(primary_label) is not None:
        power_cap_fraction = float(mean_w[primary_label]) / float(power_cap_w)
    energy.update({
        "primary_label": primary_label,
        "timed_wall_s": wall_s,
        "gross_joules": gross_j,
        "gross_joules_per_decision": {k: (v / decisions if decisions else None) for k, v in gross_j.items()},
        "gross_joules_per_request": {k: (v / repeats if repeats else None) for k, v in gross_j.items()},
        "net_joules": net_j,
        "net_joules_per_decision": {k: (v / decisions if decisions else None) for k, v in net_j.items()},
        "net_joules_per_request": {k: (v / repeats if repeats else None) for k, v in net_j.items()},
        "idle_power_w": idle_w,
        "mean_power_w": mean_w,
        "power_cap_w": power_cap_w,
        "power_cap_fraction": power_cap_fraction,
        "power_cap_fraction_method": "mean gross power over timed_wall_s / power1_cap",
        "mean_power_ge_95pct_cap": (bool(power_cap_fraction is not None and power_cap_fraction >= 0.95)),
    })
    if primary_label is not None:
        energy.update({
            "primary_gross_joules": gross_j.get(primary_label),
            "primary_net_joules": net_j.get(primary_label),
            "primary_gross_joules_per_decision": gross_j[primary_label] / decisions if decisions else None,
            "primary_net_joules_per_decision": net_j[primary_label] / decisions if decisions else None,
            "primary_gross_joules_per_request": gross_j[primary_label] / repeats if repeats else None,
            "primary_net_joules_per_request": net_j[primary_label] / repeats if repeats else None,
            "primary_idle_power_w": idle_w.get(primary_label),
            "primary_mean_power_w": mean_w.get(primary_label),
            "primary_power_cap_fraction": power_cap_fraction,
        })

    # Host RSS: VmHWM is the process lifetime high-water mark; VmRSS is sampled.
    hwm_start = None
    for pid in pids:
        st0 = (snap_before.get("process") or {}).get(str(pid), {})
        if st0.get("VmHWM") is not None:
            hwm_start = max(hwm_start or 0, st0["VmHWM"])
    hwm_after = None
    for pid in pids:
        st = proc_status(pid)
        if st.get("VmHWM") is not None:
            hwm_after = max(hwm_after or 0, st["VmHWM"])
    process_lifetime_hwm = max([x for x in (hwm_start, hwm_after) if x is not None], default=None)
    vmrss_max_sampled = None
    for pd in (max_sampled.get("process") or {}).values():
        if isinstance(pd.get("VmRSS"), int):
            vmrss_max_sampled = max(vmrss_max_sampled or 0, pd["VmRSS"])
    vmrss_start = None
    for pid in pids:
        st0 = (snap_before.get("process") or {}).get(str(pid), {})
        if st0.get("VmRSS") is not None:
            vmrss_start = max(vmrss_start or 0, st0["VmRSS"])
    vmrss_after = None
    for pid in pids:
        st = proc_status(pid)
        if st.get("VmRSS") is not None:
            vmrss_after = max(vmrss_after or 0, st["VmRSS"])

    timing_field = "sets_ms" if sets_ms_values else "rows_ms"
    row_set_summary = _stats(row_set_ms_values)
    entry = {
        "cell_id": cell.cell_id,
        **{k: v for k, v in cell.meta.items() if k != "cell_id"},
        "warmup_requests": args.warmup,
        "repeats": repeats,
        "decisions": decisions,
        "latency_ms": _stats(lat_ms),
        "latency_ms_values": lat_ms,
        "timed_wall_s": wall_s,
        "request_latency_sum_s": latency_sum_s,
        "requests_per_s": requests_per_s,
        "questions_per_s": decisions_per_s,
        "decisions_per_s": decisions_per_s,
        "engine_timings_ms": {
            "prefill_ms": _stats(prefill_ms_values),
            "set_or_rows_ms": row_set_summary,
            "timing_field": timing_field,
            "rows_ms": _stats(rows_ms_values) if rows_ms_values else None,
            "sets_ms": _stats(sets_ms_values) if sets_ms_values else None,
            "values": {
                "prefill_ms": prefill_ms_values,
                "set_or_rows_ms": row_set_ms_values,
                "rows_ms": rows_ms_values,
                "sets_ms": sets_ms_values,
            },
        },
        "energy": energy,
        "memory": {
            "measurement_note": ("engine-attributable device memory is per-process DRM fdinfo "
                                 "(GTT+VRAM) max sampled between requests or the LFM3 memory "
                                 "report in-request peak; card-wide sysfs mem_info_* is raw "
                                 "context only; RSS VmHWM is the process lifetime HWM"),
            "engine_attributable_memory_bytes": primary_memory_bytes,
            "engine_attributable_memory_source": primary_memory_source,
            "max_sampled_between_requests_fdinfo_bytes": process_fdinfo_peak,
            "in_request_peak_lfm3_report_bytes": engine_report_peak,
            "card_wide_sysfs_raw_start": snap_before.get("sysfs"),
            "card_wide_sysfs_raw_max_sampled": max_sampled.get("sysfs"),
            "card_wide_sysfs_raw_after": snap_after.get("sysfs"),
            "card_wide_sysfs_max_sampled_bytes": card_wide_peak,
            "card_wide_sysfs_source": (f"/sys/class/drm/{ctx.card_name}/device/"
                                       "mem_info_vram_used + mem_info_gtt_used (raw context)"),
            "card_wide_minus_process_bytes": shared_delta,
            "shared_device_baseline_fixed_overhead_bytes": baseline_overhead,
            "shared_device_baseline_fixed_overhead_ceiling_bytes":
                shared["baseline_fixed_overhead_ceiling_bytes"],
            "shared_device_baseline_source": (shared_device_baseline or {}).get("source"),
            "shared_device_baseline_suspect": shared_baseline_suspect,
            "shared_device_delta_change_bytes": shared_delta_change,
            "shared_device_threshold_bytes": shared_threshold,
            "shared_device_suspected": shared_suspected,
            "shared_device_suspected_delta_rule": shared_suspected_delta_rule,
            "shared_device_suspected_absolute_delta": shared_suspected_absolute,
            "shared_device_flag_rule": ("(card_wide_peak - process_fdinfo_peak) - "
                                        "baseline_fixed_overhead > threshold OR "
                                        "baseline_fixed_overhead > baseline_overhead_ceiling"),
            "fdinfo_start": snap_before.get("fdinfo"),
            "fdinfo_max_sampled_between_requests": max_sampled.get("fdinfo"),
            "fdinfo_after": snap_after.get("fdinfo"),
            "engine_memory_report": engine_mem_report,
            "process_lifetime_hwm_start_bytes": hwm_start,
            "process_lifetime_hwm_bytes": process_lifetime_hwm,
            "process_lifetime_hwm_after_bytes": hwm_after,
            "vmrss_start_bytes": vmrss_start,
            "vmrss_max_sampled_bytes": vmrss_max_sampled,
            "vmrss_after_bytes": vmrss_after,
        },
        "clocks_before_cell": clocks_before,
        "clocks_after_cell": clocks_after,
        "errors": errors,
    }
    return entry


# --------------------------------------------------------------------------- CLI


def make_energy_meter(backend: str, *, energy_hz: float,
                      energy_hwmon: str | None = None,
                      compute_pci: str | None = None,
                      compute_pids: list[int] | None = None) -> EnergyMeter:
    return EnergyMeter(backend, hwmon_override=energy_hwmon, hz=energy_hz,
                       compute_pci=compute_pci, compute_pids=compute_pids)


def build_live_meter_or_close(driver: Any, builder: Any) -> EnergyMeter:
    """Build the post-launch meter; close the driver if sensor selection fails."""
    try:
        meter = builder()
        if not (meter.has_counter() or meter.has_power()):
            raise RuntimeError("no energy sensor found after engine launch")
    except BaseException:
        driver.close()
        raise
    return meter


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", choices=list(PROFILE_DEFAULTS), required=True)
    ap.add_argument("--device", required=True,
                    help="explicit compute device: DRM card name (cardN) or PCI address")
    ap.add_argument("--device-label", default=None,
                    help="optional human-readable device label for result metadata")
    ap.add_argument("--lock-file", type=Path, default=None,
                    help="require this process or an ancestor to hold a FLOCK write lock on PATH")
    ap.add_argument("--model", choices=["decider-2b", "d1-2b"], required=True)
    ap.add_argument("--engine", type=Path, default=None)
    ap.add_argument("--model-path", type=Path, default=None,
                    help="path to the model GGUF (required unless --idle-only)")
    ap.add_argument("--model-dir", type=Path, default=None,
                    help="path to the model directory with tokenizer/config (required unless --idle-only)")
    ap.add_argument("--max-context", type=int, default=None)
    ap.add_argument("--engine-arg", action="append", default=[])
    ap.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--contexts", default="64,256,1024,4096,8192")
    ap.add_argument("--questions", default="1,4,16,17,32,64")
    ap.add_argument("--question-mix", default="noul,choice,score")
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--idle-min-seconds", type=float, default=30.0,
                    help="minimum settle/sampling time for the stable per-run idle baseline")
    ap.add_argument("--idle-max-seconds", type=float, default=120.0,
                    help="upper bound for stable idle-baseline sampling")
    ap.add_argument("--idle-chunk-seconds", type=float, default=2.0)
    ap.add_argument("--idle-recheck-every", type=int, default=10,
                    help="re-check the idle baseline after this many cells (0 disables)")
    ap.add_argument("--idle-tolerance-w", type=float, default=0.5)
    ap.add_argument("--idle-rel-tolerance", type=float, default=0.10)
    ap.add_argument("--idle-only", action="store_true",
                    help="measure and write the stable idle baseline only (no engine/model load)")
    ap.add_argument("--shared-device-threshold-bytes", type=int, default=64 * 1024 * 1024,
                    help="flag a cell when card-wide sysfs minus per-process fdinfo exceeds this")
    ap.add_argument("--occupancy-check-every", type=int, default=0,
                    help="exclusive profile: re-check occupancy every N cells (default 1)")
    ap.add_argument("--energy-hz", type=float, default=20.0)
    ap.add_argument("--energy-hwmon", default=None,
                    help="explicit hwmon directory override for energy sampling")
    ap.add_argument("--compute-pci", default=None,
                    help="PCI address of the benchmarked GPU for hwmon sensor selection")
    ap.add_argument("--timeout", type=float, default=3600.0)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--http", default=None, help="existing base URL or .../v1/systemone endpoint")
    ap.add_argument("--server-pid", type=int, default=None)
    ap.add_argument("--resume", action="store_true",
                    help="reuse completed cells from an existing --out JSON if metadata "
                         "matches (including engine_args and effective engine_env)")
    ap.add_argument("--quantization", default="Q8_0")
    ap.add_argument("--engine-label", default=None)
    args = ap.parse_args()

    enforce_profile_safety(args.profile, args.lock_file)
    if args.quantization != "Q8_0":
        raise SystemExit("this benchmark supports Q8_0 only (equal-conditions quantization)")
    if args.repeats < 1:
        raise SystemExit("--repeats must be >= 1")
    if args.warmup < 0:
        raise SystemExit("--warmup must be >= 0")
    contexts = [int(x) for x in args.contexts.split(",") if x.strip()]
    questions = [int(x) for x in args.questions.split(",") if x.strip()]
    parse_question_mix(args.question_mix)
    if args.idle_min_seconds <= 0 or args.idle_max_seconds < args.idle_min_seconds:
        raise SystemExit("--idle-min-seconds must be > 0 and <= --idle-max-seconds")
    if args.occupancy_check_every < 0:
        raise SystemExit("--occupancy-check-every must be >= 0")

    ctx = DeviceContext.detect(args.profile, args.device)
    if args.device_label:
        ctx.label = args.device_label
    compute_pci = resolve_compute_pci(ctx, args.compute_pci)
    enforce_energy_hwmon_device(args.energy_hwmon, compute_pci)
    backend = PROFILE_DEFAULTS[args.profile]["backend"]

    if args.idle_only:
        meter = make_energy_meter(
            backend, energy_hz=args.energy_hz,
            energy_hwmon=args.energy_hwmon, compute_pci=compute_pci)
        require_energy_sensor(meter, f"{args.profile} device {args.device}")
        baseline = measure_stable_idle_baseline(
            meter, min_seconds=args.idle_min_seconds, max_seconds=args.idle_max_seconds,
            chunk_seconds=args.idle_chunk_seconds, tolerance_w=args.idle_tolerance_w,
            rel_tolerance=args.idle_rel_tolerance)
        out_path = args.out.resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "tintero.systemone.bench-matrix.idle-baseline.v1",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "host": platform.node(),
            "repo": git_info(),
            "profile": args.profile,
            "backend": PROFILE_DEFAULTS[args.profile]["backend"],
            "device_label": ctx.label,
            "device": {
                "selector": args.device,
                "card": ctx.card_name, "pci_dir": ctx.pci_dir,
                "pci_address": ctx.pci_address,
                "vendor": ctx.vendor, "device_id": ctx.device_id,
                "hwmon": str(ctx.hwmon),
                "compute_pci": compute_pci,
            },
            "energy": {
                "method": meter.method,
                "hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
                "energy_sources": {k: str(v) for k, v in meter.energy_sources.items()},
                "power_sensors": {k: str(v[0]) for k, v in meter.power_sensors.items()},
                "power1_average": meter.power1_average,
                "power_cap_w": meter.power_cap_w,
                "label": _energy_label(meter),
            },
            "idle_baseline": baseline,
            "clocks_power_state": ctx.read_clocks(),
        }
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n")
        tmp.replace(out_path)
        print(f"[bench] idle-only profile={args.profile} out={out_path} stable={baseline['stable']} "
              f"seconds={baseline['seconds']} power_w={baseline['power_w']}", flush=True)
        return 0

    env_extra = dict(pair.split("=", 1) for pair in args.env)
    enforce_engine_device_visibility(args.profile, env_extra)
    preflight_meter = make_energy_meter(
        backend, energy_hz=args.energy_hz, energy_hwmon=args.energy_hwmon,
        compute_pci=compute_pci)
    require_energy_sensor(preflight_meter, f"{args.profile} device {args.device}")

    mdef = MODEL_DEFAULTS[args.model]
    if args.model_dir is None or args.model_path is None:
        raise SystemExit("--model-dir and --model-path are required unless --idle-only")
    model_dir = args.model_dir.resolve()
    model_path = args.model_path.resolve()
    if not model_path.is_file():
        raise SystemExit(f"missing model GGUF: {model_path}")
    if args.max_context is None:
        args.max_context = int(mdef["max_context"])

    engine = args.engine
    if args.http is None and engine is None:
        raise SystemExit("--engine is required for stdio mode")
    if engine is not None:
        engine = engine.resolve()
        if not engine.is_file():
            raise SystemExit(f"missing engine binary: {engine}")
    engine_args = default_engine_args(args.profile, args.model, list(args.engine_arg))

    adapter = DeciderAdapter(model_dir=str(model_dir)) if args.model == "decider-2b" else D1Adapter(model_dir=str(model_dir))
    tokenizer_path = model_dir / "tokenizer.json"
    if not tokenizer_path.is_file():
        raise SystemExit(f"missing tokenizer.json in {model_dir}")
    model_sha = sha256_file(model_path)
    tokenizer_sha = sha256_file(tokenizer_path)

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    existing = None
    if args.resume and out_path.is_file():
        existing = json.loads(out_path.read_text())

    exclusive = bool(PROFILE_DEFAULTS[args.profile].get("exclusive"))
    occupancy_checks: list[dict[str, Any]] = []
    if exclusive and args.http is not None and not args.server_pid:
        raise SystemExit("--server-pid is required with --http and an exclusive profile so the "
                         "HTTP engine PID can be allowed in the occupancy check")

    driver: Any
    pids: list[int] = []
    if args.http is not None and args.server_pid:
        eng_pid = _find_engine_pid(args.server_pid, model_path, engine)
        if eng_pid is not None:
            pids = [eng_pid]
        else:
            pids = [args.server_pid]
    if exclusive:
        # Empty allow-list is only for a new stdio launch (engine not started yet);
        # an existing HTTP engine's PID is resolved above and allowed here.
        occupancy_checks.append(check_exclusive_device([] if args.http is None else pids))

    if args.http is None:
        driver = StdioDriver(args.profile, args.model, engine, model_path,
                             args.max_context, engine_args, env_extra, args.timeout,
                             device_label=ctx.label)
        engine_max_context = driver.max_context
        pids = [driver.pid]
    else:
        driver = HttpDriver(args.http, args.model, args.timeout)
        engine_max_context = driver.max_context or args.max_context

    meter = build_live_meter_or_close(
        driver,
        lambda: make_energy_meter(
            backend, energy_hz=args.energy_hz,
            energy_hwmon=args.energy_hwmon, compute_pci=compute_pci,
            compute_pids=pids or None))
    energy_label = _energy_label(meter)

    started = time.time()
    initial_clocks = ctx.read_clocks()
    preflight = {
        "rocm_smi_vram": _rocm_smi_selected(ctx) if ctx.backend == "hip" else None,
        "intel_gpu_top": sample_intel_gpu_top() if ctx.backend == "sycl" else None,
    }
    if exclusive:
        occupancy_checks.append(check_exclusive_device(pids))

    shared_snap = _memory_snapshot(ctx, pids, PROFILE_DEFAULTS[args.profile]["backend"])
    shared_card_bytes = _card_wide_sysfs_bytes(shared_snap.get("sysfs") or {})
    shared_proc_bytes = _snapshot_process_device_bytes(shared_snap)
    shared_overhead = None
    if shared_card_bytes is not None and shared_proc_bytes is not None:
        shared_overhead = shared_card_bytes - shared_proc_bytes
    shared_baseline_suspect = bool(
        shared_overhead is not None
        and shared_overhead > SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES)
    shared_device_baseline = {
        "source": "pre-request snapshot after engine load and before cells",
        "card_wide_sysfs_raw": shared_snap.get("sysfs"),
        "fdinfo_raw": shared_snap.get("fdinfo"),
        "card_wide_sysfs_bytes": shared_card_bytes,
        "process_fdinfo_bytes": shared_proc_bytes,
        "fixed_overhead_bytes": shared_overhead,
        "overhead_ceiling_bytes": SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES,
        "baseline_suspect": shared_baseline_suspect,
        "threshold_bytes": args.shared_device_threshold_bytes,
    }
    print(f"[bench] shared-device baseline fixed_overhead_bytes={shared_overhead} "
          f"baseline_suspect={shared_baseline_suspect}", flush=True)

    cells = build_cells(args.model, adapter, contexts, questions, args.question_mix,
                        engine_max_context)
    print(f"[bench] profile={args.profile} model={args.model} backend={PROFILE_DEFAULTS[args.profile]['backend']} "
          f"mode={'http' if args.http else 'stdio'} engine_ctx={engine_max_context} "
          f"cells={len(cells)} repeats={args.repeats} warmup={args.warmup} out={out_path} "
          f"measuring stable idle baseline (>={args.idle_min_seconds:g}s, bound {args.idle_max_seconds:g}s)",
          flush=True)
    idle_baselines = [measure_stable_idle_baseline(
        meter, min_seconds=args.idle_min_seconds, max_seconds=args.idle_max_seconds,
        chunk_seconds=args.idle_chunk_seconds, tolerance_w=args.idle_tolerance_w,
        rel_tolerance=args.idle_rel_tolerance)]
    current_baseline_index = 0
    print(f"[bench] idle baseline index=0 stable={idle_baselines[0]['stable']} "
          f"seconds={idle_baselines[0]['seconds']} power_w={idle_baselines[0]['power_w']}",
          flush=True)

    metadata = {
        "schema": SCHEMA,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "host": platform.node(),
        "repo": git_info(),
        "profile": args.profile,
        "backend": PROFILE_DEFAULTS[args.profile]["backend"],
        "device_label": ctx.label,
        "device": {
            "selector": args.device,
            "card": ctx.card_name,
            "pci_dir": ctx.pci_dir,
            "pci_address": ctx.pci_address,
            "vendor": ctx.vendor,
            "device_id": ctx.device_id,
            "hwmon": str(ctx.hwmon),
            "compute_pci": compute_pci,
            "backend": ctx.backend,
        },
        "model": args.model,
        "quantization": args.quantization,
        "model_path": str(model_path),
        "model_sha256": model_sha,
        "model_dir": str(model_dir),
        "tokenizer_path": str(tokenizer_path),
        "tokenizer_sha256": tokenizer_sha,
        "engine": str(engine) if engine is not None else None,
        "engine_label": args.engine_label or (engine.name if engine is not None else args.model),
        "engine_sha256": sha256_file(engine) if engine is not None else None,
        "engine_args": engine_args,
        "engine_env": public_engine_env(driver.env)
        if isinstance(driver, StdioDriver) else {"http_server_managed": True},
        "mode": "http" if args.http else "stdio",
        "http_url": driver.url if args.http else None,
        "engine_info": driver.info if not isinstance(driver, HttpDriver) else driver.models_probe,
        "max_context": engine_max_context,
        "parameters": {
            "contexts_requested": contexts,
            "questions": questions,
            "question_mix": args.question_mix,
            "repeats": args.repeats,
            "warmup": args.warmup,
            "idle_min_seconds": args.idle_min_seconds,
            "idle_max_seconds": args.idle_max_seconds,
            "idle_chunk_seconds": args.idle_chunk_seconds,
            "idle_recheck_every_cells": args.idle_recheck_every,
            "idle_tolerance_w": args.idle_tolerance_w,
            "idle_rel_tolerance": args.idle_rel_tolerance,
            "shared_device_threshold_bytes": args.shared_device_threshold_bytes,
            "occupancy_check_every_cells": args.occupancy_check_every,
            "energy_hz": args.energy_hz,
            "energy_hwmon": args.energy_hwmon,
            "compute_pci": compute_pci,
            "state_generation": "deterministic synthetic vocabulary word stream; token length "
                                "matched with the model tokenizer from local model_dir",
            "d1_score_semantics": "Decider score questions planned with isolated=false (single row) "
                                  "to match d1 single-digit score slots",
            "idle_baseline": "stable per-run idle baseline (>=min settle, bounded; low-mode median fallback), re-checked periodically",
            "memory_labels": "engine-attributable device memory is per-process fdinfo max sampled between requests or LFM3 report in-request peak; card-wide sysfs is raw context",
        },
        "energy": {
            "method": meter.method,
            "hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
            "energy_sources": {k: str(v) for k, v in meter.energy_sources.items()},
            "power_sensors": {k: str(v[0]) for k, v in meter.power_sensors.items()},
            "power1_average": meter.power1_average,
            "power_cap_w": meter.power_cap_w,
            "label": energy_label,
        },
        "clocks_power_state_initial": initial_clocks,
        "preflight": preflight,
        "shared_device_baseline": shared_device_baseline,
        "idle_baselines": idle_baselines,
        "occupancy_checks": occupancy_checks,
        "cells": {},
        "engine_stderr_tail": None,
        "final_process": None,
        "elapsed_s": None,
    }
    if existing is not None:
        old = existing
        for key in ("profile", "model", "backend", "engine_sha256", "model_sha256",
                    "tokenizer_sha256", "max_context", "engine_args", "engine_env",
                    "parameters"):
            if old.get(key) != metadata.get(key):
                raise SystemExit(f"--resume metadata mismatch for {key}; use a fresh --out")
        metadata["cells"] = dict(old.get("cells", {}))
        print(f"[bench] resume: {len(metadata['cells'])} existing cells", flush=True)

    def save_partial() -> None:
        metadata["elapsed_s"] = round(time.time() - started, 3)
        tmp = out_path.with_suffix(out_path.suffix + ".tmp")
        if not isinstance(driver, HttpDriver):
            metadata["engine_stderr_tail"] = driver.stderr_tail(4000)
        final_proc = {}
        for pid in pids:
            final_proc[str(pid)] = {
                "status": proc_status(pid),
                "fdinfo": fdinfo_memory(pid, metadata["backend"]),
            }
        metadata["final_process"] = final_proc
        tmp.write_text(json.dumps(metadata, ensure_ascii=False, indent=1) + "\n")
        tmp.replace(out_path)

    try:
        check_every = args.occupancy_check_every or (1 if exclusive else 0)
        for idx, cell in enumerate(cells, 1):
            if cell.cell_id in metadata["cells"]:
                print(f"[bench] {idx}/{len(cells)} {cell.cell_id}: resumed (skipped)", flush=True)
                continue
            if exclusive and check_every > 0 and (idx - 1) % check_every == 0:
                occupancy_checks.append(check_exclusive_device(pids))
            t0 = time.time()
            entry = run_cell(cell, driver, meter, ctx, pids, metadata["backend"], args,
                             energy_label, idle_baselines[current_baseline_index],
                             current_baseline_index, shared_device_baseline)
            metadata["cells"][cell.cell_id] = entry
            save_partial()
            if exclusive and check_every > 0 and idx % check_every == 0:
                occupancy_checks.append(check_exclusive_device(pids))
                save_partial()
            if (args.idle_recheck_every > 0 and idx % args.idle_recheck_every == 0
                    and idx < len(cells)):
                recheck = measure_stable_idle_baseline(
                    meter, min_seconds=args.idle_min_seconds,
                    max_seconds=args.idle_max_seconds,
                    chunk_seconds=args.idle_chunk_seconds,
                    tolerance_w=args.idle_tolerance_w,
                    rel_tolerance=args.idle_rel_tolerance)
                idle_baselines.append(recheck)
                current_baseline_index = len(idle_baselines) - 1
                print(f"[bench] idle baseline recheck index={current_baseline_index} "
                      f"stable={recheck['stable']} seconds={recheck['seconds']} "
                      f"power_w={recheck['power_w']}", flush=True)
                save_partial()
            lat = entry["latency_ms"]
            eng = entry["engine_timings_ms"]
            energy = entry["energy"]
            mem = entry["memory"]
            print(
                f"[bench] {idx}/{len(cells)} {cell.cell_id}: state={entry['state_tokens_used']} "
                f"rows={entry['rows']} sets={entry['sets']} slots={entry['slots']} "
                f"median={lat['median']:.2f}ms p95={lat['p95']:.2f}ms "
                f"mean={lat['mean']:.2f}+-{lat['stdev']:.2f}ms "
                f"dec/s={entry['decisions_per_s']:.3f} req/s={entry['requests_per_s']:.3f} "
                f"prefill_med={eng['prefill_ms']['median']} "
                f"{eng['timing_field']}_med={eng['set_or_rows_ms']['median']} "
                f"engine_mem={mem['engine_attributable_memory_bytes']} "
                f"shared_suspected={mem['shared_device_suspected']} "
                f"hwm={mem['process_lifetime_hwm_bytes']} "
                f"grossJ/dec={energy.get('primary_gross_joules_per_decision')} "
                f"netJ/dec={energy.get('primary_net_joules_per_decision')} "
                f"idleW={energy.get('primary_idle_power_w')} "
                f"cap_frac={energy.get('power_cap_fraction')} "
                f"cell_s={time.time() - t0:.2f}",
                flush=True,
            )
        save_partial()
    finally:
        driver.close()
    print(f"[bench] wrote {out_path} ({len(metadata['cells'])} cells, "
          f"{time.time() - started:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
