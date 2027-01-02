"""serve/tune.py - bounded local performance-knob autotuner with exact token parity.

Reuses the managed server launcher and hardware/build/GGUF/telemetry probes from
`serve/doctor.py` to sweep a short per-architecture/per-backend allowlist of
parity-preserving performance knobs, enforce token-identical parity in the same
math mode, reject WDDM spill and noise-level gains (<3-5%), and store a
lightweight local hardware/driver/binary/GGUF fingerprint to detect staleness.

Never modifies preset files automatically without explicit user confirmation.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

import maya_names  # noqa: E402
from serve import doctor as D  # noqa: E402
from serve import telemetry as T  # noqa: E402

TUNE_SCHEMA_VERSION = 1
DEFAULT_TUNE_DEPTHS = (1024, 8192)
DEFAULT_TUNE_GEN_TOKENS = 64
DEFAULT_TUNE_REPEATS = 1
DEFAULT_TUNE_WARMUP = 1
DEFAULT_MIN_GAIN_PCT = 4.0
DEFAULT_MAX_REGRESSION_PCT = 5.0
DEFAULT_MAX_CANDIDATES = 8
DEFAULT_MAX_SECONDS = 900.0
DEFAULT_WDDM_SPILL_DELTA_MIB = 256.0
DEFAULT_WDDM_SPILL_ABS_MIB = 512.0
DEFAULT_WDDM_VRAM_RATIO_HIGH = 0.90
DEFAULT_RAM_SETTLE_TIMEOUT_S = 30.0
DEFAULT_RAM_POLL_INTERVAL_S = 0.5
DEFAULT_RAM_RELEASE_MARGIN_GIB = 0.5
GGUF_ENDS_CHUNK_BYTES = 65536
VRAM_CONSTRAINED_MIB = 14336.0  # <= 14 GiB captures 8-12 GiB cards (e.g. RTX 4070 12 GB)

# Knobs that change numerical or quantization math mode. Never tuned by autotuner;
# baseline and every candidate must match on all of these.
MATH_MODE_ENV_KEYS = frozenset({
    "TINTERO_QWEN4_KV",
    "TINTERO_QWEN4_KV_Q8",
    "TINTERO_QWEN4_KV_Q4",
    "TINTERO_QWEN4_KV_K8V4",
    "TINTERO_QWEN4_VERIFY_DECODE_MATH",
    "TINTERO_QWEN4_SERIAL_VERIFY",
    "TINTERO_QWEN4_RDNA4_BATCH_VERIFY",
    "TINTERO_QWEN4_CPU_REF",
    "TINTERO_QWEN4_DFLASH_COUPLED",
    "IK2_KV",
    "IK2_BLACKWELL_NVFP4",
    "IK2_DFLASH2_QUANT",
    "IK2_DFLASH2_SAMPLE",
    "IK2_TRANSCODE_CODA",
})

_RE_WDDM_LOG_SPILL = re.compile(
    r"(?:wddm.{0,40}(?:spill|oversubscrib|shared)|"
    r"shared\s+system\s+memory.{0,40}(?:spill|fallback|used)|"
    r"vram\s+oversubscrib|"
    r"exceeds\s+dedicated\s+vram)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class KnobSpec:
    name: str
    values: tuple[str, ...]
    requires_mtp: bool = False
    requires_ple: bool = False


# Bounded allowlists by (architecture_family, backend_profile).
# Every knob here is strictly a parity-preserving performance/placement knob.
KNOB_ALLOWLISTS: dict[tuple[str, str], tuple[KnobSpec, ...]] = {
    ("qwen4", "cuda_12gb"): (
        KnobSpec("TINTERO_QWEN4_VRAM_RESERVE_MIB", ("512", "640", "768", "1024")),
        KnobSpec("TINTERO_QWEN4_MTP_MIN_P", ("0.55", "0.65", "0.75"), requires_mtp=True),
        KnobSpec("TINTERO_QWEN4_ZERO_COPY", ("0", "1")),
    ),
    ("qwen4", "cuda"): (
        KnobSpec("TINTERO_QWEN4_VRAM_RESERVE_MIB", ("512", "768")),
        KnobSpec("TINTERO_QWEN4_MTP_MIN_P", ("0.55", "0.65", "0.75"), requires_mtp=True),
        KnobSpec("TINTERO_QWEN4_PREFILL_CHUNK", ("1024", "2048")),
        KnobSpec("TINTERO_QWEN4_ZERO_COPY", ("0", "1")),
    ),
    ("qwen4", "hip"): (
        KnobSpec("TINTERO_QWEN4_PREFILL_CHUNK", ("1024", "2048", "4096")),
        KnobSpec("TINTERO_QWEN4_PLE_VRAM_CACHE_MIB", ("0", "512", "1024"), requires_ple=True),
        KnobSpec("TINTERO_QWEN4_MTP_MIN_P", ("0.55", "0.65", "0.75"), requires_mtp=True),
    ),
    ("qwen4", "sycl"): (
        KnobSpec("TINTERO_QWEN4_PREFILL_CHUNK", ("512", "1024", "2048")),
        KnobSpec("TINTERO_QWEN4_MTP_MIN_P", ("0.55", "0.65", "0.75"), requires_mtp=True),
    ),
    ("qwen4", "metal"): (
        KnobSpec("TINTERO_QWEN4_PREFILL_CHUNK", ("512", "1024", "2048")),
        KnobSpec("TINTERO_QWEN4_MTP_MIN_P", ("0.55", "0.65", "0.75"), requires_mtp=True),
    ),
    ("inkling2_mini", "cuda"): (
        KnobSpec("IK2_GATE_TILE", ("32", "64")),
        KnobSpec("IK2_DRAFT_WIDTH", ("4", "6", "8"), requires_mtp=True),
    ),
    ("inkling2_mini", "hip"): (
        KnobSpec("IK2_GATE_TILE", ("32", "64")),
        KnobSpec("IK2_DRAFT_WIDTH", ("4", "6", "8"), requires_mtp=True),
    ),
    ("nemochonk", "hip"): (
        KnobSpec("NEMO_MTP_STEPS", ("3", "4", "5"), requires_mtp=True),
        KnobSpec("NEMO_MTP_SHORTLIST", ("64", "128", "256"), requires_mtp=True),
    ),
    ("nemochonk", "cuda"): (
        KnobSpec("NEMO_MTP_STEPS", ("3", "4", "5"), requires_mtp=True),
        KnobSpec("NEMO_MTP_SHORTLIST", ("64", "128", "256"), requires_mtp=True),
    ),
}

ALL_ALLOWLISTED_KNOBS = frozenset(
    spec.name for specs in KNOB_ALLOWLISTS.values() for spec in specs
)
assert not (ALL_ALLOWLISTED_KNOBS & MATH_MODE_ENV_KEYS), "allowlisted tuning knobs must never alter math mode"


# ------------------------------------------------------------------------------------------------ architecture & allowlist
def detect_arch_family(
    *,
    gguf: dict[str, Any] | None = None,
    config_data: dict[str, Any] | None = None,
    engine_config: dict[str, Any] | None = None,
) -> str:
    """Identify the model architecture family for selecting a bounded knob allowlist."""
    gguf_arch = str((gguf or {}).get("architecture") or "").lower()
    model_name = str(
        (engine_config or {}).get("model_id")
        or (config_data or {}).get("model_name")
        or ""
    ).lower()
    engine_kind = str(
        (engine_config or {}).get("engine_kind")
        or (engine_config or {}).get("engine")
        or ""
    ).lower()
    env_keys = set(((config_data or {}).get("env") or {}).keys()) | set(
        ((engine_config or {}).get("effective_env_knobs") or {}).keys()
    )

    if any(k.startswith("TINTERO_QWEN4_") for k in env_keys) or "qwen4" in gguf_arch or "qwen35" in gguf_arch or "qwen4" in model_name or "qwen4" in engine_kind:
        return "qwen4"
    if any(k.startswith("IK2_") for k in env_keys) or "inkling" in model_name or "ik2" in engine_kind:
        return "inkling2_mini"
    if any(k.startswith("NEMO_MTP_") for k in env_keys) or "nemochonk" in model_name or "nemochonk" in engine_kind:
        return "nemochonk"
    return "qwen4"


def detect_backend(
    *,
    config_data: dict[str, Any] | None = None,
    engine_config: dict[str, Any] | None = None,
    hardware: dict[str, Any] | None = None,
) -> str:
    """Identify backend ('cuda', 'hip', 'metal', 'sycl') from config, server, or GPU vendor."""
    for src in (
        (engine_config or {}).get("backend"),
        (config_data or {}).get("backend"),
    ):
        val = str(src or "").strip().lower()
        if val in ("cuda", "hip", "metal", "sycl"):
            return val
    gpus = (hardware or {}).get("gpus") or []
    for g in gpus:
        vendor = str(g.get("vendor") or "").lower()
        if vendor == "nvidia":
            return "cuda"
        if vendor == "amd":
            return "hip"
        if vendor == "intel":
            return "sycl"
    if sys.platform == "darwin":
        return "metal"
    return "cuda"


def primary_vram_total_mib(hardware: dict[str, Any] | None, gpu_index: int = 0) -> float | None:
    gpus = (hardware or {}).get("gpus") or []
    for g in gpus:
        if g.get("index") == gpu_index and isinstance(g.get("vram_total_mib"), (int, float)):
            return float(g["vram_total_mib"])
    for g in gpus:
        if isinstance(g.get("vram_total_mib"), (int, float)):
            return float(g["vram_total_mib"])
    return None


def resolve_allowlist_profile(arch_family: str, backend: str, vram_total_mib: float | None) -> tuple[str, tuple[KnobSpec, ...]]:
    """Select the allowlist profile key and bounded KnobSpec list."""
    if arch_family == "qwen4" and backend == "cuda" and vram_total_mib is not None and vram_total_mib <= VRAM_CONSTRAINED_MIB:
        key = ("qwen4", "cuda_12gb")
        return "qwen4:cuda_12gb", KNOB_ALLOWLISTS[key]
    key = (arch_family, backend)
    if key in KNOB_ALLOWLISTS:
        return f"{arch_family}:{backend}", KNOB_ALLOWLISTS[key]
    fallback = (arch_family, "cuda")
    if fallback in KNOB_ALLOWLISTS:
        return f"{arch_family}:cuda", KNOB_ALLOWLISTS[fallback]
    return "qwen4:cuda", KNOB_ALLOWLISTS[("qwen4", "cuda")]


def build_candidate_plan(
    specs: tuple[KnobSpec, ...],
    baseline_env: dict[str, str],
    *,
    has_mtp: bool | None = None,
    has_ple: bool | None = None,
    requested_knobs: list[str] | None = None,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """Build a bounded, deduplicated single-knob candidate sweep from the allowlist."""
    allowed_by_name = {s.name: s for s in specs}
    if requested_knobs:
        unknown = [k for k in requested_knobs if k not in allowed_by_name]
        if unknown:
            raise ValueError(
                f"knobs not in allowlist for this architecture/backend: {', '.join(unknown)} "
                f"(allowed: {', '.join(sorted(allowed_by_name))})"
            )
        selected_specs = [allowed_by_name[k] for k in requested_knobs]
    else:
        selected_specs = list(specs)

    candidates: list[dict[str, Any]] = []
    for spec in selected_specs:
        if spec.requires_mtp and has_mtp is False:
            continue
        if spec.requires_ple and has_ple is False:
            continue
        cur = baseline_env.get(spec.name)
        for val in spec.values:
            if cur is not None and str(cur) == str(val):
                continue
            cid = f"{spec.name}={val}"
            candidates.append({
                "id": cid,
                "kind": "single",
                "overrides": {spec.name: str(val)},
            })
            if len(candidates) >= max_candidates:
                return candidates
    return candidates


def extract_math_mode(
    env_knobs: dict[str, str],
    *,
    kv_cache_mode: str | None = None,
    temperature: float = 0.0,
    reasoning_effort: str = "server-default",
) -> dict[str, Any]:
    """Capture the exact math-mode tuple that must remain identical across baseline and candidates."""
    mm_env = {k: str(env_knobs[k]) for k in sorted(MATH_MODE_ENV_KEYS) if k in env_knobs and str(env_knobs[k]) != ""}
    return {
        "kv_cache_mode": kv_cache_mode,
        "temperature": round(float(temperature), 6),
        "reasoning_effort": str(reasoning_effort or "server-default"),
        "env": mm_env,
    }


# ------------------------------------------------------------------------------------------------ local fingerprint & cache
def _sha256_bytes(data: bytes, length: int = 32) -> str:
    return hashlib.sha256(data).hexdigest()[:length]


def _sha256_file(path: Path, length: int = 32) -> str | None:
    try:
        h = hashlib.sha256()
        with path.open("rb") as fh:
            while True:
                chunk = fh.read(1 << 20)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()[:length]
    except OSError:
        return None


def compute_gguf_ends_fingerprint(
    model_path: str | Path | None,
    *,
    chunk_bytes: int = GGUF_ENDS_CHUNK_BYTES,
) -> dict[str, Any]:
    """Hash only GGUF file size and head/tail slices for fast (<1 ms) model identity checks."""
    if not model_path:
        return {
            "available": False,
            "file_name": None,
            "file_size_bytes": None,
            "shards_found": None,
            "total_shards_size_bytes": None,
            "head_sha256": None,
            "tail_sha256": None,
            "last_shard_tail_sha256": None,
        }
    path = Path(model_path)
    if not path.is_file():
        return {
            "available": False,
            "file_name": D.safe_basename(path),
            "file_size_bytes": None,
            "shards_found": None,
            "total_shards_size_bytes": None,
            "head_sha256": None,
            "tail_sha256": None,
            "last_shard_tail_sha256": None,
        }

    size = path.stat().st_size
    read_len = min(size, max(1, chunk_bytes))
    with path.open("rb") as fh:
        head = fh.read(read_len) if size > 0 else b""
        if size > read_len:
            fh.seek(size - read_len)
            tail = fh.read(read_len)
        else:
            tail = head

    shards_found = 1
    total_size = size
    last_shard_tail_sha: str | None = None
    m = re.match(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", path.name, re.IGNORECASE)
    if m:
        stem, _, total_str = m.groups()
        n_total = int(total_str)
        shard_paths: list[Path] = []
        for idx in range(1, n_total + 1):
            sp = path.with_name(f"{stem}-{idx:05d}-of-{n_total:05d}.gguf")
            if sp.is_file():
                shard_paths.append(sp)
        if shard_paths:
            shards_found = len(shard_paths)
            total_size = sum(sp.stat().st_size for sp in shard_paths)
            last_sp = shard_paths[-1]
            if last_sp != path:
                lsize = last_sp.stat().st_size
                lread = min(lsize, max(1, chunk_bytes))
                with last_sp.open("rb") as lfh:
                    if lsize > lread:
                        lfh.seek(lsize - lread)
                    last_shard_tail_sha = _sha256_bytes(lfh.read(lread) if lsize > 0 else b"")

    return {
        "available": True,
        "file_name": D.safe_basename(path),
        "file_size_bytes": size,
        "shards_found": shards_found,
        "total_shards_size_bytes": total_size,
        "head_sha256": _sha256_bytes(head),
        "tail_sha256": _sha256_bytes(tail),
        "last_shard_tail_sha256": last_shard_tail_sha,
    }


def resolve_engine_binary(root: Path, config_data: dict[str, Any] | None) -> Path | None:
    """Locate the engine binary referenced by config or standard build output paths."""
    candidates: list[Path] = []
    if isinstance(config_data, dict) and config_data.get("exe"):
        base = Path(config_data.get("cwd") or root)
        exe_p = Path(str(config_data["exe"]))
        if not exe_p.is_absolute():
            exe_p = base / exe_p
        candidates.append(exe_p)
        if not exe_p.suffix:
            candidates.append(exe_p.with_suffix(".exe"))
    candidates.extend([
        root / "build" / "tintero.exe",
        root / "build" / "tintero",
        root / "build-ik2" / "tintero",
        root / "build-metal" / "tintero",
    ])
    return next((p for p in candidates if p.is_file()), None)


def compute_binary_fingerprint(root: Path, config_data: dict[str, Any] | None) -> dict[str, Any]:
    """Compute lightweight identity (basename, byte size, SHA-256) of the engine executable."""
    exe = resolve_engine_binary(root, config_data)
    if exe is None:
        return {
            "present": False,
            "name": None,
            "size_bytes": None,
            "sha256": None,
        }
    return {
        "present": True,
        "name": D.safe_basename(exe),
        "size_bytes": exe.stat().st_size,
        "sha256": _sha256_file(exe, length=32),
    }


def build_local_fingerprint(
    *,
    hardware: dict[str, Any],
    binary_fp: dict[str, Any],
    gguf_ends: dict[str, Any],
    preset_name: str | None,
    backend: str,
    arch_family: str,
    max_context: int | None,
    active_knobs: dict[str, str],
    math_mode: dict[str, Any],
) -> dict[str, Any]:
    """Assemble the canonical local fingerprint used to detect stale tuning results."""
    cpu = hardware.get("cpu") or {}
    drv = hardware.get("drivers") or {}
    gpus = [
        {
            "index": g.get("index"),
            "name": g.get("name"),
            "vendor": g.get("vendor"),
            "arch": g.get("arch"),
            "vram_total_mib": g.get("vram_total_mib"),
        }
        for g in (hardware.get("gpus") or [])
    ]
    body = {
        "cpu": {
            "name": cpu.get("name"),
            "physical_cores": cpu.get("physical_cores"),
            "logical_threads": cpu.get("logical_threads"),
            "architecture": platform.machine() or None,
        },
        "gpus": gpus,
        "drivers": {
            "nvidia_driver_version": drv.get("nvidia_driver_version"),
            "cuda_driver_version": drv.get("cuda_driver_version"),
            "amdgpu_driver_version": drv.get("amdgpu_driver_version"),
        },
        "binary": {
            "present": bool(binary_fp.get("present")),
            "name": binary_fp.get("name"),
            "size_bytes": binary_fp.get("size_bytes"),
            "sha256": binary_fp.get("sha256"),
        },
        "model": {
            "available": bool(gguf_ends.get("available")),
            "file_name": gguf_ends.get("file_name"),
            "file_size_bytes": gguf_ends.get("file_size_bytes"),
            "shards_found": gguf_ends.get("shards_found"),
            "total_shards_size_bytes": gguf_ends.get("total_shards_size_bytes"),
            "head_sha256": gguf_ends.get("head_sha256"),
            "tail_sha256": gguf_ends.get("tail_sha256"),
            "last_shard_tail_sha256": gguf_ends.get("last_shard_tail_sha256"),
        },
        "runtime": {
            "preset_name": preset_name,
            "backend": backend,
            "arch_family": arch_family,
            "max_context": max_context,
            "math_mode": math_mode,
            "active_knobs": dict(sorted(active_knobs.items())),
        },
    }
    digest = hashlib.sha256(
        json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "schema_version": TUNE_SCHEMA_VERSION,
        "sha256": digest,
        **body,
    }


def compare_fingerprints(saved: dict[str, Any] | None, current: dict[str, Any]) -> dict[str, Any]:
    """Compare a saved fingerprint against the current machine/binary/model/knob state."""
    if not isinstance(saved, dict):
        return {
            "status": "missing",
            "fresh": False,
            "stale_reasons": ["no_cached_fingerprint"],
            "changed_sections": {},
        }
    checks = (
        ("cpu", "cpu_changed"),
        ("gpus", "gpu_changed"),
        ("drivers", "driver_changed"),
        ("binary", "binary_changed"),
        ("model", "model_changed"),
        ("runtime", "knobs_changed"),
    )
    reasons: list[str] = []
    changed: dict[str, dict[str, Any]] = {}
    for section, reason in checks:
        prev_val = saved.get(section)
        cur_val = current.get(section)
        if prev_val != cur_val:
            reasons.append(reason)
            changed[section] = {"previous": prev_val, "current": cur_val}
    if not reasons and saved.get("sha256") != current.get("sha256"):
        reasons.append("fingerprint_digest_changed")
    return {
        "status": "fresh" if not reasons else "stale",
        "fresh": not reasons,
        "stale_reasons": reasons,
        "changed_sections": changed,
    }


def default_cache_path() -> Path:
    if sys.platform == "win32":
        base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA")
        if base:
            return Path(base) / "tintero" / "tune-cache.json"
    xdg = os.environ.get("XDG_CACHE_HOME")
    if xdg:
        return Path(xdg) / "tintero" / "tune-cache.json"
    return Path.home() / ".cache" / "tintero" / "tune-cache.json"


def cache_entry_key(preset_name: str | None, model_name: str | None, backend: str) -> str:
    return f"{preset_name or 'custom'}::{model_name or 'unknown'}::{backend or 'unknown'}"


def load_tune_cache(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"schema_version": TUNE_SCHEMA_VERSION, "entries": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("entries"), dict):
            return data
    except (OSError, ValueError):
        pass
    return {"schema_version": TUNE_SCHEMA_VERSION, "entries": {}}


def save_tune_cache(path: Path, cache: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    payload = json.dumps(cache, indent=2, sort_keys=False) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    if os.name != "nt":
        try:
            os.chmod(tmp_path, 0o600)
        except OSError:
            pass
    os.replace(tmp_path, path)


# ------------------------------------------------------------------------------------------------ Windows RAM & WDDM helpers
def wait_for_ram_release(
    pre_launch_available_gib: float | None,
    *,
    platform_name: str | None = None,
    force: bool = False,
    memory_probe: Callable[[], dict[str, Any]] = D.probe_memory,
    timeout_s: float = DEFAULT_RAM_SETTLE_TIMEOUT_S,
    poll_interval_s: float = DEFAULT_RAM_POLL_INTERVAL_S,
    margin_gib: float = DEFAULT_RAM_RELEASE_MARGIN_GIB,
    sleep_fn: Callable[[float], None] = time.sleep,
    clock_fn: Callable[[], float] = time.monotonic,
) -> dict[str, Any]:
    """Wait after a managed server exits on Windows until host RAM is released."""
    plat = sys.platform if platform_name is None else platform_name
    if (plat != "win32" and not force) or pre_launch_available_gib is None or timeout_s <= 0:
        return {
            "enabled": False,
            "waited_s": 0.0,
            "recovered": True,
            "pre_launch_available_gib": D.clean_float(pre_launch_available_gib, 2),
            "post_exit_available_gib": None,
        }

    target = float(pre_launch_available_gib) - max(0.0, float(margin_gib))
    start = clock_fn()
    deadline = start + float(timeout_s)
    latest_avail: float | None = None
    recovered = False
    while True:
        mem = memory_probe() or {}
        avail = mem.get("ram_available_gib")
        if isinstance(avail, (int, float)) and not isinstance(avail, bool):
            latest_avail = float(avail)
            if latest_avail >= target:
                recovered = True
                break
        if clock_fn() >= deadline:
            break
        remaining = deadline - clock_fn()
        if remaining <= 0:
            break
        sleep_fn(min(max(0.01, float(poll_interval_s)), remaining))

    return {
        "enabled": True,
        "waited_s": round(max(0.0, clock_fn() - start), 3),
        "recovered": recovered,
        "pre_launch_available_gib": D.clean_float(pre_launch_available_gib, 2),
        "post_exit_available_gib": D.clean_float(latest_avail, 2),
    }


class WindowsSharedMemoryProbe:
    """Reads WDDM shared GPU memory (MiB) via DXGI + PDH on Windows (no-op elsewhere)."""

    def __init__(self, gpu_index: int = 0, *, platform_name: str | None = None):
        self.gpu_index = gpu_index
        self.platform_name = sys.platform if platform_name is None else platform_name
        self._luid: str | None = None
        self._pdh: Any = None
        if self.platform_name == "win32":
            try:
                adapters = T._dxgi_adapters()
                if 0 <= gpu_index < len(adapters):
                    _, _, _, hi, lo = adapters[gpu_index]
                    self._luid = f"luid_0x{hi:08x}_0x{lo:08x}"
                    pdh = T._Pdh()
                    if pdh.ok():
                        self._pdh = pdh
            except Exception:  # noqa: BLE001
                self._pdh = None

    def read_shared_mib(self) -> float | None:
        if self._pdh is None or self._luid is None:
            return None
        try:
            reading = T.win_gpu_reading(self._pdh.values(), self._luid)
            shared_b = reading.get("mem_shared")
            if isinstance(shared_b, (int, float)) and not isinstance(shared_b, bool):
                return round(float(shared_b) / float(1 << 20), 1)
        except Exception:  # noqa: BLE001
            return None
        return None


def assess_wddm_spill(
    *,
    vram_total_mib: float | None,
    peak_vram_used_mib: float | None,
    shared_gpu_mib_baseline: float | None,
    shared_gpu_mib_peak: float | None,
    engine_diagnostics: dict[str, Any] | None,
    raw_log_lines: list[str] | None = None,
    baseline_wddm: dict[str, Any] | None = None,
    explicit_spill: bool = False,
    delta_threshold_mib: float = DEFAULT_WDDM_SPILL_DELTA_MIB,
    abs_threshold_mib: float = DEFAULT_WDDM_SPILL_ABS_MIB,
) -> dict[str, Any]:
    """Detect WDDM shared-memory spill or VRAM/pinned-host oversubscription."""
    signals: list[str] = []
    if explicit_spill:
        signals.append("telemetry_wddm_spill")

    delta_mib: float | None = None
    if shared_gpu_mib_peak is not None and shared_gpu_mib_baseline is not None:
        delta_mib = round(float(shared_gpu_mib_peak) - float(shared_gpu_mib_baseline), 1)
        if delta_mib >= delta_threshold_mib:
            signals.append("shared_gpu_memory_growth")

    if (
        shared_gpu_mib_peak is not None
        and baseline_wddm is not None
        and isinstance(baseline_wddm.get("shared_gpu_mib_peak"), (int, float))
    ):
        cand_vs_base_delta = float(shared_gpu_mib_peak) - float(baseline_wddm["shared_gpu_mib_peak"])
        if cand_vs_base_delta >= delta_threshold_mib and "shared_gpu_memory_growth" not in signals:
            signals.append("shared_gpu_memory_growth_vs_baseline")

    if (
        shared_gpu_mib_peak is not None
        and float(shared_gpu_mib_peak) >= abs_threshold_mib
        and vram_total_mib is not None
        and peak_vram_used_mib is not None
        and vram_total_mib > 0
        and (float(peak_vram_used_mib) / float(vram_total_mib)) >= DEFAULT_WDDM_VRAM_RATIO_HIGH
    ):
        signals.append("high_shared_gpu_memory_near_vram_cap")

    if (
        vram_total_mib is not None
        and peak_vram_used_mib is not None
        and float(peak_vram_used_mib) > float(vram_total_mib) * 1.005
    ):
        signals.append("vram_exceeds_physical_total")

    diag = engine_diagnostics or {}
    if diag.get("host_pool_fallback_reason") == "bad_alloc":
        signals.append("host_pool_bad_alloc_fallback")

    backoff_gib = diag.get("host_pool_backed_off_gib")
    if isinstance(backoff_gib, (int, float)):
        base_backoff = (baseline_wddm or {}).get("host_pool_backed_off_gib")
        if base_backoff is None or float(backoff_gib) < float(base_backoff) - 0.1:
            signals.append("host_pool_pinned_backoff")

    if raw_log_lines:
        for line in raw_log_lines:
            if _RE_WDDM_LOG_SPILL.search(line):
                signals.append("engine_log_wddm_spill")
                break

    return {
        "spill": bool(signals),
        "signals": signals,
        "shared_gpu_mib_baseline": D.clean_float(shared_gpu_mib_baseline, 1),
        "shared_gpu_mib_peak": D.clean_float(shared_gpu_mib_peak, 1),
        "shared_gpu_mib_delta": D.clean_float(delta_mib, 1),
        "peak_vram_used_mib": D.clean_float(peak_vram_used_mib, 1),
        "vram_total_mib": D.clean_float(vram_total_mib, 1),
        "host_pool_backed_off_gib": D.clean_float(backoff_gib, 3),
    }


# ------------------------------------------------------------------------------------------------ exact token parity
def _hash_token_map(token_map: dict[str, list[int]]) -> str:
    h = hashlib.sha256()
    for key in sorted(token_map):
        h.update(key.encode("utf-8"))
        h.update(b":")
        h.update(",".join(str(t) for t in token_map[key]).encode("ascii"))
        h.update(b"\n")
    return h.hexdigest()[:32]


def compare_token_parity(
    baseline_tokens: dict[str, list[int] | None],
    candidate_tokens: dict[str, list[int] | None],
) -> dict[str, Any]:
    """Enforce exact token-ID parity across every prompt. Never uses approximate text heuristics."""
    if not baseline_tokens:
        return {
            "status": "unavailable",
            "reason": "no_baseline_token_sequences",
            "prompts_compared": 0,
            "tokens_compared": 0,
            "baseline_tokens_sha256": None,
            "candidate_tokens_sha256": None,
            "mismatch": None,
        }

    base_clean: dict[str, list[int]] = {}
    cand_clean: dict[str, list[int]] = {}

    for key in sorted(baseline_tokens):
        b_seq = baseline_tokens.get(key)
        if not isinstance(b_seq, list) or not b_seq or not all(isinstance(x, int) and not isinstance(x, bool) for x in b_seq):
            return {
                "status": "unavailable",
                "reason": f"baseline_token_ids_missing:{key}",
                "prompts_compared": 0,
                "tokens_compared": 0,
                "baseline_tokens_sha256": None,
                "candidate_tokens_sha256": None,
                "mismatch": None,
            }
        base_clean[key] = b_seq

        c_seq = candidate_tokens.get(key)
        if not isinstance(c_seq, list) or not c_seq or not all(isinstance(x, int) and not isinstance(x, bool) for x in c_seq):
            return {
                "status": "unavailable",
                "reason": f"candidate_token_ids_missing:{key}",
                "prompts_compared": 0,
                "tokens_compared": 0,
                "baseline_tokens_sha256": _hash_token_map(base_clean),
                "candidate_tokens_sha256": None,
                "mismatch": None,
            }
        cand_clean[key] = c_seq

    if set(candidate_tokens.keys()) != set(baseline_tokens.keys()):
        return {
            "status": "fail",
            "reason": "prompt_set_mismatch",
            "prompts_compared": len(base_clean),
            "tokens_compared": 0,
            "baseline_tokens_sha256": _hash_token_map(base_clean),
            "candidate_tokens_sha256": _hash_token_map(cand_clean),
            "mismatch": None,
        }

    total_tokens = 0
    for key in sorted(base_clean):
        b_seq = base_clean[key]
        c_seq = cand_clean[key]
        for idx, (bt, ct) in enumerate(zip(b_seq, c_seq), start=1):
            if bt != ct:
                return {
                    "status": "fail",
                    "reason": "token_id_mismatch",
                    "prompts_compared": len(base_clean),
                    "tokens_compared": total_tokens + idx,
                    "baseline_tokens_sha256": _hash_token_map(base_clean),
                    "candidate_tokens_sha256": _hash_token_map(cand_clean),
                    "mismatch": {
                        "prompt_key": key,
                        "first_mismatch_index": idx,
                        "baseline_token_id": bt,
                        "candidate_token_id": ct,
                        "baseline_length": len(b_seq),
                        "candidate_length": len(c_seq),
                    },
                }
        if len(b_seq) != len(c_seq):
            idx = min(len(b_seq), len(c_seq)) + 1
            return {
                "status": "fail",
                "reason": "token_length_mismatch",
                "prompts_compared": len(base_clean),
                "tokens_compared": total_tokens + min(len(b_seq), len(c_seq)),
                "baseline_tokens_sha256": _hash_token_map(base_clean),
                "candidate_tokens_sha256": _hash_token_map(cand_clean),
                "mismatch": {
                    "prompt_key": key,
                    "first_mismatch_index": idx,
                    "baseline_token_id": b_seq[idx - 1] if idx <= len(b_seq) else None,
                    "candidate_token_id": c_seq[idx - 1] if idx <= len(c_seq) else None,
                    "baseline_length": len(b_seq),
                    "candidate_length": len(c_seq),
                },
            }
        total_tokens += len(b_seq)

    base_sha = _hash_token_map(base_clean)
    return {
        "status": "pass",
        "reason": None,
        "prompts_compared": len(base_clean),
        "tokens_compared": total_tokens,
        "baseline_tokens_sha256": base_sha,
        "candidate_tokens_sha256": base_sha,
        "mismatch": None,
    }


# ------------------------------------------------------------------------------------------------ scoring & selection
def _geomean(values: list[float]) -> float | None:
    pos = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0]
    if not pos:
        return None
    return math.exp(sum(math.log(v) for v in pos) / len(pos))


def summarize_trial_speeds(runs: list[dict[str, Any]]) -> dict[str, float | None]:
    """Summarize decode and prefill throughput across measured runs using depth medians + geometric mean."""
    by_depth_decode: dict[int, list[float]] = {}
    by_depth_prefill: dict[int, list[float]] = {}
    vram_peaks: list[float] = []

    for r in runs:
        if r.get("status") != "ok":
            continue
        depth = int(r.get("nominal_depth") or r.get("target_prompt_tokens") or 0)
        tg = r.get("decode_tok_s")
        pp = r.get("prefill_tok_s")
        if isinstance(tg, (int, float)) and tg > 0:
            by_depth_decode.setdefault(depth, []).append(float(tg))
        if r.get("phase") == "prefill_cold" and isinstance(pp, (int, float)) and pp > 0:
            by_depth_prefill.setdefault(depth, []).append(float(pp))
        tel = r.get("telemetry_overall") or {}
        vp = tel.get("vram_used_mib_max")
        if isinstance(vp, (int, float)) and vp > 0:
            vram_peaks.append(float(vp))

    decode_meds = [statistics.median(vs) for _, vs in sorted(by_depth_decode.items())]
    prefill_meds = [statistics.median(vs) for _, vs in sorted(by_depth_prefill.items())]
    return {
        "decode_tok_s": D.clean_float(_geomean(decode_meds), 2),
        "prefill_tok_s": D.clean_float(_geomean(prefill_meds), 2),
        "peak_vram_used_mib": D.clean_float(max(vram_peaks), 1) if vram_peaks else None,
    }


def compute_gain(
    baseline_speeds: dict[str, float | None],
    candidate_speeds: dict[str, float | None],
    *,
    metric: str = "balanced",
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
) -> dict[str, Any]:
    """Compute candidate throughput gain percentage relative to baseline."""
    b_tg = baseline_speeds.get("decode_tok_s")
    c_tg = candidate_speeds.get("decode_tok_s")
    b_pp = baseline_speeds.get("prefill_tok_s")
    c_pp = candidate_speeds.get("prefill_tok_s")

    tg_gain = ((c_tg / b_tg) - 1.0) * 100.0 if (b_tg and c_tg and b_tg > 0 and c_tg > 0) else None
    pp_gain = ((c_pp / b_pp) - 1.0) * 100.0 if (b_pp and c_pp and b_pp > 0 and c_pp > 0) else None

    regressed = False
    gain_pct: float | None = None
    if metric == "decode":
        gain_pct = tg_gain
    elif metric == "prefill":
        gain_pct = pp_gain
    else:
        if b_tg and c_tg and b_pp and c_pp and b_tg > 0 and c_tg > 0 and b_pp > 0 and c_pp > 0:
            ratio = ((c_tg / b_tg) ** 0.65) * ((c_pp / b_pp) ** 0.35)
            gain_pct = (ratio - 1.0) * 100.0
            if (tg_gain is not None and tg_gain < -max_regression_pct) or (
                pp_gain is not None and pp_gain < -max_regression_pct
            ):
                regressed = True
        elif tg_gain is not None:
            gain_pct = tg_gain
        elif pp_gain is not None:
            gain_pct = pp_gain

    return {
        "metric": metric,
        "gain_pct": D.clean_float(gain_pct, 2),
        "decode_gain_pct": D.clean_float(tg_gain, 2),
        "prefill_gain_pct": D.clean_float(pp_gain, 2),
        "secondary_regression": regressed,
    }


# ------------------------------------------------------------------------------------------------ HTTP client with token IDs
class TuneClient(D.TinteroClient):
    """TinteroClient subclass that requests raw generated token IDs for exact parity checks."""

    def stream_chat_with_tokens(
        self,
        model: str,
        prompt: str,
        max_tokens: int,
        *,
        temperature: float = 0.0,
        reasoning_effort: str | None = None,
        seed: int = 42,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
            "return_token_ids": True,
        }
        if reasoning_effort in ("none", "off"):
            body["reasoning_effort"] = "none"
            body["chat_template_kwargs"] = {"enable_thinking": False}
        elif reasoning_effort and reasoning_effort != "server-default":
            body["reasoning_effort"] = reasoning_effort

        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=self._headers(json_body=True),
        )
        t_start = time.perf_counter()
        t_first: float | None = None
        usage: dict[str, Any] | None = None
        timings: dict[str, Any] | None = None
        finish: str | None = None
        token_ids: list[int] | None = None
        stream_error = False
        delta_chunks = 0

        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                for raw_line in resp:
                    if not raw_line.startswith(b"data:"):
                        continue
                    event = raw_line[5:].strip()
                    if not event:
                        continue
                    if event == b"[DONE]":
                        break
                    try:
                        chunk = json.loads(event)
                    except ValueError:
                        continue
                    if isinstance(chunk.get("error"), dict):
                        stream_error = True
                    if isinstance(chunk.get("usage"), dict):
                        usage = chunk["usage"]
                    if isinstance(chunk.get("timings"), dict):
                        timings = chunk["timings"]
                    for choice in chunk.get("choices") or ():
                        if not isinstance(choice, dict):
                            continue
                        delta = choice.get("delta") or {}
                        if isinstance(delta, dict) and (delta.get("content") or delta.get("reasoning_content")):
                            delta_chunks += 1
                            if t_first is None:
                                t_first = time.perf_counter()
                        if choice.get("finish_reason"):
                            finish = str(choice["finish_reason"])
                        if isinstance(choice.get("token_ids"), list):
                            if all(isinstance(x, int) and not isinstance(x, bool) for x in choice["token_ids"]):
                                token_ids = list(choice["token_ids"])
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read(512).decode("utf-8", "replace")
            except OSError:
                pass
            raise D.DoctorHttpError(exc.code, err_body) from exc
        except (OSError, ValueError) as exc:
            raise D.DoctorHttpError(None, type(exc).__name__) from exc

        t_end = time.perf_counter()
        return {
            "t_start": t_start,
            "t_first": t_first,
            "t_end": t_end,
            "wall_s": t_end - t_start,
            "ttft_ms": (t_first - t_start) * 1000.0 if t_first is not None else None,
            "usage": usage or {},
            "timings": timings or {},
            "finish_reason": finish,
            "stream_error": stream_error,
            "delta_chunks": delta_chunks,
            "token_ids": token_ids,
        }


# ------------------------------------------------------------------------------------------------ managed trial execution
def _execute_tune_request(
    client: TuneClient,
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    *,
    phase: str,
    nominal_depth: int,
    repeat: int,
    target_prompt_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    seed: int,
    nvml_reader: T._Reader | None,
    gpu_index: int,
    sample_interval_s: float,
    shared_mem_reader: Callable[[], float | None] | None = None,
) -> tuple[dict[str, Any], list[int] | None, float | None]:
    """Run one deterministic request with telemetry + optional shared GPU memory polling."""
    before = client.get_json("/metrics?requests=all", timeout=10.0)
    before_total = D.clean_int(((before or {}).get("totals") or {}).get("requests"))

    sampler = D.PhaseTelemetrySampler(
        client=client, nvml_reader=nvml_reader, gpu_index=gpu_index, interval_s=sample_interval_s
    )
    shared_peaks: list[float] = []
    shared_stop = threading.Event()
    shared_thread: threading.Thread | None = None

    def _poll_shared() -> None:
        while not shared_stop.is_set():
            if shared_mem_reader is not None:
                val = shared_mem_reader()
                if isinstance(val, (int, float)) and not isinstance(val, bool):
                    shared_peaks.append(float(val))
            shared_stop.wait(sample_interval_s)

    sampler.start()
    if shared_mem_reader is not None:
        shared_thread = threading.Thread(target=_poll_shared, name="tune-shared-mem", daemon=True)
        shared_thread.start()
    try:
        stream_res = client.stream_chat_with_tokens(
            model_id,
            prompt_text,
            max_tokens,
            temperature=temperature,
            reasoning_effort=reasoning_effort,
            seed=seed,
        )
    except D.DoctorHttpError as exc:
        code = f"http_{exc.status}" if exc.status is not None else "connection_error"
        res = D._error_request_result(phase, repeat, target_prompt_tokens, code)
        res["nominal_depth"] = nominal_depth
        return res, None, (max(shared_peaks) if shared_peaks else None)
    finally:
        shared_stop.set()
        if shared_thread is not None:
            shared_thread.join(timeout=2.0)
        if shared_mem_reader is not None:
            val = shared_mem_reader()
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                shared_peaks.append(float(val))
        sampler.stop()

    after = client.get_json("/metrics?requests=all", timeout=10.0)
    metrics_row = None
    if isinstance(after, dict):
        after_total = D.clean_int((after.get("totals") or {}).get("requests"))
        reqs = after.get("requests") or []
        if reqs and isinstance(reqs[0], dict):
            if before_total is None or after_total is None or after_total > before_total:
                metrics_row = reqs[0]

    tel_pp, tel_tg, tel_all = sampler.split_summary(
        stream_res["t_start"], stream_res["t_first"], stream_res["t_end"]
    )
    res = D._extract_request_result(
        phase, repeat, target_prompt_tokens, stream_res, metrics_row, tel_pp, tel_tg, tel_all
    )
    res["nominal_depth"] = nominal_depth
    return res, stream_res.get("token_ids"), (max(shared_peaks) if shared_peaks else None)


def evaluate_managed_trial(
    *,
    trial_id: str,
    config_data: dict[str, Any],
    env_overrides: dict[str, str],
    model_path: str | Path | None,
    tokenizer_dir: str | Path | None,
    api_key: str,
    depths: list[int],
    gen_tokens: int,
    repeats: int,
    warmup_runs: int,
    run_prefix_reuse: bool,
    temperature: float,
    reasoning_effort: str,
    gpu_index: int,
    max_context_override: int | None,
    request_timeout: float,
    startup_timeout: float,
    sample_interval_s: float,
    root: Path,
    nvml_reader: T._Reader | None,
    hardware: dict[str, Any],
    shared_mem_reader: Callable[[], float | None] | None,
    memory_probe: Callable[[], dict[str, Any]],
    ram_settle_timeout_s: float,
    ram_release_margin_gib: float,
    platform_name: str | None = None,
    log: Callable[[str], None] = lambda _s: None,
) -> dict[str, Any]:
    """Launch a temporary managed Tintero server with `env_overrides`, benchmark, and collect token IDs."""
    pre_mem = memory_probe() or {}
    pre_avail_gib = pre_mem.get("ram_available_gib")
    shared_baseline = shared_mem_reader() if shared_mem_reader is not None else None

    temp_dir = tempfile.TemporaryDirectory(prefix="tintero-tune-")
    managed_proc: subprocess.Popen | None = None
    t_trial_start = time.monotonic()
    raw_log_lines: list[str] = []
    try:
        managed_log_path = Path(temp_dir.name) / "engine.log"
        managed_cfg_path = Path(temp_dir.name) / "tune-config.json"
        port = D._free_loopback_port()

        managed_cfg = dict(config_data)
        managed_cfg["log"] = str(managed_log_path)
        if not managed_cfg.get("cwd"):
            managed_cfg["cwd"] = str(root)
        if max_context_override is not None:
            m_args = list(managed_cfg.get("args") or [])
            if "--max-context" in m_args[:-1]:
                m_args[m_args.index("--max-context") + 1] = str(max_context_override)
            elif "--ctx" in m_args[:-1]:
                m_args[m_args.index("--ctx") + 1] = str(max_context_override)
            else:
                m_args.extend(["--max-context", str(max_context_override)])
            managed_cfg["args"] = m_args

        managed_env = dict(managed_cfg.get("env") or {})
        managed_env.setdefault("TINTERO_SPEC_METRICS", "1")
        for k, v in env_overrides.items():
            managed_env[k] = str(v)
        managed_cfg["env"] = managed_env
        managed_cfg_path.write_text(json.dumps(managed_cfg), encoding="utf-8")

        engine_flag = "mock" if str(managed_cfg.get("backend") or "").lower() == "mock" else "tintero"
        cmd = [
            sys.executable,
            str(root / "serve" / "server.py"),
            "--engine",
            engine_flag,
            "--config",
            str(managed_cfg_path),
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--parent-pipe",
        ]
        if model_path:
            cmd.extend(["--model", str(model_path)])
        if api_key:
            cmd.extend(["--api-key", api_key])

        proc_env = {**os.environ, "MAYA_SERVER_LOG": "0"}
        popen_kwargs: dict[str, Any] = {
            "cwd": str(root),
            "env": proc_env,
            "stdin": subprocess.PIPE,
            "stdout": subprocess.DEVNULL,
            "stderr": subprocess.DEVNULL,
        }
        if sys.platform == "win32" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
            popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

        log(f"[tune] launching {trial_id} on 127.0.0.1:{port} ...")
        managed_proc = subprocess.Popen(cmd, **popen_kwargs)
        base_url = f"http://127.0.0.1:{port}"
        client = TuneClient(base_url, api_key=api_key, timeout=request_timeout)
        D._wait_server_ready(client, managed_proc, timeout_s=startup_timeout)

        server_health = client.get_json("/health")
        server_models = client.get_json("/v1/models")
        server_status = client.get_json("/v1/status")
        server_props = client.get_json("/props")
        server_metrics = client.get_json("/metrics?requests=all")

        engine_config = D.collect_engine_config(
            url=base_url,
            api_key_configured=bool(api_key),
            config_path=None,
            config_data=managed_cfg,
            server_health=server_health,
            server_models=server_models,
            server_status=server_status,
            server_props=server_props,
            server_metrics=server_metrics,
            diagnostics=None,
        )
        max_ctx = engine_config.get("max_context")
        model_id = engine_config.get("model_id") or "qwen4"

        tok = None
        tmpl = None
        if tokenizer_dir and (Path(tokenizer_dir) / "vocab.json").is_file():
            try:
                import strata_tokenizer as ST
                tok = ST.Tokenizer.from_dir(Path(tokenizer_dir))
            except Exception:  # noqa: BLE001
                tok = None
        elif model_path and Path(model_path).is_file():
            try:
                from serve.server import gguf_frontend
                tok, tmpl = gguf_frontend(Path(model_path))
            except Exception:  # noqa: BLE001
                tok = tmpl = None

        prompt_gen = D.DoctorPromptGenerator(seed=D.CORPUS_SEED, tokenizer=tok, template=tmpl)
        exact_tok = tok is not None
        active_nvml = nvml_reader if (hardware.get("drivers") or {}).get("probe_source") == "nvml" else None

        if max_ctx is None or max_ctx <= 0:
            raise RuntimeError("server did not report a valid max_context")

        # Separate warmup
        warmup_gen = min(D.DEFAULT_WARMUP_GEN, max(1, max_ctx - D.MIN_PROMPT_TOKENS - 16))
        warmup_target = min(D.DEFAULT_WARMUP_TOKENS, max(D.MIN_PROMPT_TOKENS, max_ctx - warmup_gen - 32))
        for w_idx in range(max(0, warmup_runs)):
            w_prompt = prompt_gen.build_prompt(
                warmup_target,
                tag=f"tune-warmup-{w_idx + 1}",
                block_offset=w_idx * 17,
                reasoning_effort=reasoning_effort,
                max_tokens_cap=max_ctx - warmup_gen - 16,
            )
            w_res, _, _ = _execute_tune_request(
                client,
                model_id,
                w_prompt,
                warmup_gen,
                phase="warmup",
                nominal_depth=warmup_target,
                repeat=w_idx + 1,
                target_prompt_tokens=warmup_target,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                seed=100 + w_idx,
                nvml_reader=active_nvml,
                gpu_index=gpu_index,
                sample_interval_s=sample_interval_s,
                shared_mem_reader=None,
            )
            if w_res["status"] == "ok" and not exact_tok and w_res.get("prompt_tokens"):
                prompt_gen.update_calibration(w_prompt, w_res["prompt_tokens"])

        plans = D.plan_depths(
            depths,
            max_ctx,
            gen_tokens,
            run_prefix_reuse=run_prefix_reuse,
            exact_tokenizer=exact_tok,
        )

        measured_runs: list[dict[str, Any]] = []
        token_sequences: dict[str, list[int] | None] = {}
        shared_peaks: list[float] = []

        for d_idx, plan in enumerate(plans):
            if plan["status"] != "planned":
                continue
            nominal = plan["nominal_depth"]
            cold_target = plan["target_cold_prompt_tokens"]
            for rep in range(1, repeats + 1):
                offset = (d_idx + 1) * 1000 + rep * 137
                cold_prompt = prompt_gen.build_prompt(
                    cold_target,
                    tag=f"tune-cold-d{nominal}-r{rep}",
                    block_offset=offset,
                    reasoning_effort=reasoning_effort,
                    max_tokens_cap=cold_target,
                )
                cold_res, cold_ids, cold_shared = _execute_tune_request(
                    client,
                    model_id,
                    cold_prompt,
                    gen_tokens,
                    phase="prefill_cold",
                    nominal_depth=nominal,
                    repeat=rep,
                    target_prompt_tokens=cold_target,
                    temperature=temperature,
                    reasoning_effort=reasoning_effort,
                    seed=42 + rep,
                    nvml_reader=active_nvml,
                    gpu_index=gpu_index,
                    sample_interval_s=sample_interval_s,
                    shared_mem_reader=shared_mem_reader,
                )
                measured_runs.append(cold_res)
                token_sequences[f"cold:d{nominal}:r{rep}"] = cold_ids
                if cold_shared is not None:
                    shared_peaks.append(cold_shared)

                if run_prefix_reuse and cold_res["status"] == "ok":
                    actual_cold = cold_res.get("prompt_tokens") or cold_target
                    remaining = max_ctx - gen_tokens - actual_cold - 16
                    if remaining >= 16:
                        suffix_budget = min(D.DEFAULT_PREFIX_SUFFIX_TOKENS, remaining)
                        reuse_prompt = prompt_gen.build_prefix_followup(
                            cold_prompt, suffix_tokens=suffix_budget, tag=f"tune-reuse-d{nominal}-r{rep}"
                        )
                        reuse_res, reuse_ids, reuse_shared = _execute_tune_request(
                            client,
                            model_id,
                            reuse_prompt,
                            gen_tokens,
                            phase="prefix_reuse",
                            nominal_depth=nominal,
                            repeat=rep,
                            target_prompt_tokens=actual_cold + suffix_budget,
                            temperature=temperature,
                            reasoning_effort=reasoning_effort,
                            seed=142 + rep,
                            nvml_reader=active_nvml,
                            gpu_index=gpu_index,
                            sample_interval_s=sample_interval_s,
                            shared_mem_reader=shared_mem_reader,
                        )
                        measured_runs.append(reuse_res)
                        token_sequences[f"reuse:d{nominal}:r{rep}"] = reuse_ids
                        if reuse_shared is not None:
                            shared_peaks.append(reuse_shared)

        D._stop_managed_server(managed_proc)
        managed_proc = None

        if managed_log_path.is_file():
            raw_log_lines = managed_log_path.read_text(encoding="utf-8", errors="replace").splitlines()
        diagnostics = (
            D.parse_engine_log(raw_log_lines, source="managed_engine_log")
            if raw_log_lines
            else {"source": "none", "available": False, "unavailable_reason": "no_engine_log_written"}
        )
        engine_config = D.collect_engine_config(
            url=base_url,
            api_key_configured=bool(api_key),
            config_path=None,
            config_data=managed_cfg,
            server_health=server_health,
            server_models=server_models,
            server_status=server_status,
            server_props=server_props,
            server_metrics=server_metrics,
            diagnostics=diagnostics,
        )

        ram_wait = wait_for_ram_release(
            pre_avail_gib,
            platform_name=platform_name,
            memory_probe=memory_probe,
            timeout_s=ram_settle_timeout_s,
            margin_gib=ram_release_margin_gib,
        )
        speeds = summarize_trial_speeds(measured_runs)
        ok_count = sum(1 for r in measured_runs if r.get("status") == "ok")
        status = "ok" if measured_runs and ok_count == len(measured_runs) else "error"

        return {
            "id": trial_id,
            "status": status,
            "error": None if status == "ok" else "one_or_more_requests_failed",
            "overrides": dict(env_overrides),
            "wall_s": round(time.monotonic() - t_trial_start, 3),
            "speeds": speeds,
            "runs": measured_runs,
            "token_sequences": token_sequences,
            "math_mode": extract_math_mode(
                engine_config.get("effective_env_knobs") or {},
                kv_cache_mode=engine_config.get("kv_cache_mode"),
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            ),
            "effective_env_knobs": engine_config.get("effective_env_knobs") or {},
            "engine_diagnostics": diagnostics,
            "raw_log_lines": raw_log_lines,
            "shared_gpu_mib_baseline": shared_baseline,
            "shared_gpu_mib_peak": max(shared_peaks) if shared_peaks else shared_baseline,
            "explicit_wddm_spill": False,
            "ram_wait": ram_wait,
        }
    except Exception as exc:  # noqa: BLE001
        if managed_proc is not None:
            D._stop_managed_server(managed_proc)
            managed_proc = None
        ram_wait = wait_for_ram_release(
            pre_avail_gib,
            platform_name=platform_name,
            memory_probe=memory_probe,
            timeout_s=ram_settle_timeout_s,
            margin_gib=ram_release_margin_gib,
        )
        return {
            "id": trial_id,
            "status": "error",
            "error": D.sanitize_text(f"{type(exc).__name__}: {exc}", 160),
            "overrides": dict(env_overrides),
            "wall_s": round(time.monotonic() - t_trial_start, 3),
            "speeds": {"decode_tok_s": None, "prefill_tok_s": None, "peak_vram_used_mib": None},
            "runs": [],
            "token_sequences": {},
            "math_mode": None,
            "effective_env_knobs": {},
            "engine_diagnostics": {"source": "none", "available": False},
            "raw_log_lines": raw_log_lines,
            "shared_gpu_mib_baseline": shared_baseline,
            "shared_gpu_mib_peak": shared_baseline,
            "explicit_wddm_spill": False,
            "ram_wait": ram_wait,
        }
    finally:
        if managed_proc is not None:
            D._stop_managed_server(managed_proc)
        D._cleanup_temp_dir(temp_dir, log=log)


# ------------------------------------------------------------------------------------------------ orchestrator
def _evaluate_candidate_verdict(
    trial: dict[str, Any],
    *,
    baseline_trial: dict[str, Any],
    baseline_wddm: dict[str, Any],
    vram_total_mib: float | None,
    metric: str,
    min_gain_pct: float,
    max_regression_pct: float,
    wddm_delta_mib: float,
    wddm_abs_mib: float,
) -> dict[str, Any]:
    """Evaluate one candidate trial against baseline for math mode, exact parity, WDDM spill, and gain."""
    speeds = trial.get("speeds") or {}
    wddm = assess_wddm_spill(
        vram_total_mib=vram_total_mib,
        peak_vram_used_mib=speeds.get("peak_vram_used_mib"),
        shared_gpu_mib_baseline=trial.get("shared_gpu_mib_baseline"),
        shared_gpu_mib_peak=trial.get("shared_gpu_mib_peak"),
        engine_diagnostics=trial.get("engine_diagnostics"),
        raw_log_lines=trial.get("raw_log_lines"),
        baseline_wddm=baseline_wddm,
        explicit_spill=bool(trial.get("explicit_wddm_spill")),
        delta_threshold_mib=wddm_delta_mib,
        abs_threshold_mib=wddm_abs_mib,
    )

    if trial.get("status") != "ok":
        return {
            "id": trial["id"],
            "overrides": dict(trial.get("overrides") or {}),
            "verdict": "rejected_error",
            "reason": trial.get("error") or "trial_failed",
            "wall_s": trial.get("wall_s"),
            "speeds": speeds,
            "gain": {"metric": metric, "gain_pct": None, "decode_gain_pct": None, "prefill_gain_pct": None, "secondary_regression": False},
            "math_mode_match": False,
            "parity": {"status": "unavailable", "reason": "trial_failed", "prompts_compared": 0, "tokens_compared": 0, "baseline_tokens_sha256": None, "candidate_tokens_sha256": None, "mismatch": None},
            "wddm": wddm,
            "ram_wait": trial.get("ram_wait"),
        }

    math_match = trial.get("math_mode") == baseline_trial.get("math_mode")
    parity = compare_token_parity(
        baseline_trial.get("token_sequences") or {},
        trial.get("token_sequences") or {},
    )
    gain = compute_gain(
        baseline_trial.get("speeds") or {},
        speeds,
        metric=metric,
        max_regression_pct=max_regression_pct,
    )

    if not math_match:
        verdict, reason = "rejected_math_mode", "math_mode_mismatch"
    elif parity["status"] == "unavailable":
        verdict, reason = "rejected_parity_unavailable", parity.get("reason") or "token_ids_unavailable"
    elif parity["status"] != "pass":
        verdict, reason = "rejected_parity", parity.get("reason") or "token_id_mismatch"
    elif wddm["spill"]:
        verdict, reason = "rejected_wddm_spill", ",".join(wddm["signals"])
    elif gain["gain_pct"] is None:
        verdict, reason = "rejected_no_metric", "throughput_unavailable"
    elif gain["secondary_regression"]:
        verdict, reason = "rejected_regression", f"secondary_metric_regressed_beyond_{max_regression_pct:g}pct"
    elif gain["gain_pct"] < min_gain_pct:
        verdict, reason = "rejected_noise", f"gain_below_threshold_{min_gain_pct:g}pct"
    else:
        verdict, reason = "accepted", None

    return {
        "id": trial["id"],
        "overrides": dict(trial.get("overrides") or {}),
        "verdict": verdict,
        "reason": reason,
        "wall_s": trial.get("wall_s"),
        "speeds": speeds,
        "gain": gain,
        "math_mode_match": math_match,
        "parity": parity,
        "wddm": wddm,
        "ram_wait": trial.get("ram_wait"),
    }


def run_tune(
    *,
    config_path: str | Path,
    model_path: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    api_key: str = "",
    depths: list[int] | None = None,
    gen_tokens: int = DEFAULT_TUNE_GEN_TOKENS,
    repeats: int = DEFAULT_TUNE_REPEATS,
    warmup_runs: int = DEFAULT_TUNE_WARMUP,
    run_prefix_reuse: bool = True,
    reasoning_effort: str = "server-default",
    gpu_index: int = 0,
    max_context_override: int | None = None,
    metric: str = "balanced",
    min_gain_pct: float = DEFAULT_MIN_GAIN_PCT,
    max_regression_pct: float = DEFAULT_MAX_REGRESSION_PCT,
    max_candidates: int = DEFAULT_MAX_CANDIDATES,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    requested_knobs: list[str] | None = None,
    wddm_delta_mib: float = DEFAULT_WDDM_SPILL_DELTA_MIB,
    wddm_abs_mib: float = DEFAULT_WDDM_SPILL_ABS_MIB,
    ram_settle_timeout_s: float = DEFAULT_RAM_SETTLE_TIMEOUT_S,
    ram_release_margin_gib: float = DEFAULT_RAM_RELEASE_MARGIN_GIB,
    request_timeout: float = 1800.0,
    startup_timeout: float = 600.0,
    sample_interval_s: float = 0.5,
    cache_path: str | Path | None = None,
    use_cache: bool = False,
    check_cache_only: bool = False,
    save_cache: bool = True,
    root: Path = ROOT,
    nvml_reader: T._Reader | None = None,
    allow_nvidia_smi: bool = True,
    hardware_override: dict[str, Any] | None = None,
    shared_mem_reader: Callable[[], float | None] | None = None,
    memory_probe: Callable[[], dict[str, Any]] = D.probe_memory,
    trial_runner: Callable[[str, dict[str, str]], dict[str, Any]] | None = None,
    clock_fn: Callable[[], float] = time.monotonic,
    platform_name: str | None = None,
    log: Callable[[str], None] = lambda _s: None,
) -> dict[str, Any]:
    """Run bounded knob autotuning with exact parity, WDDM spill rejection, and local fingerprinting."""
    if min_gain_pct <= 0:
        raise ValueError("min_gain_pct must be positive")
    if max_candidates < 1:
        raise ValueError("max_candidates must be at least 1")
    if max_seconds <= 0:
        raise ValueError("max_seconds must be positive")
    if metric not in ("balanced", "decode", "prefill"):
        raise ValueError("metric must be one of: balanced, decode, prefill")

    cfg_p = Path(config_path)
    raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
    if not isinstance(raw_cfg, dict):
        raise ValueError("config file must contain a JSON object")
    config_data = maya_names.env_in(raw_cfg)

    resolved_model: Path | None = Path(model_path) if model_path else None
    if resolved_model is None:
        args_list = config_data.get("args") or []
        if "--model" in args_list[:-1]:
            m_arg = args_list[args_list.index("--model") + 1]
            cand = Path(m_arg)
            if not cand.is_absolute():
                cand = Path(config_data.get("cwd") or root) / cand
            resolved_model = cand

    own_nvml = nvml_reader is None and hardware_override is None
    reader = nvml_reader or (None if hardware_override is not None else T._Reader(quiet=True))
    if reader is not None:
        reader.quiet = True

    try:
        hardware = (
            hardware_override
            if hardware_override is not None
            else D.probe_hardware(nvml_reader=reader, allow_nvidia_smi=allow_nvidia_smi)
        )
        gguf = D.probe_gguf(resolved_model)
        gguf_ends = compute_gguf_ends_fingerprint(resolved_model)
        binary_fp = compute_binary_fingerprint(root, config_data)

        pre_engine_cfg = D.collect_engine_config(
            url=None,
            api_key_configured=bool(api_key),
            config_path=cfg_p,
            config_data=config_data,
            server_health=None,
            server_models=None,
            server_status=None,
            server_props=None,
            server_metrics=None,
            diagnostics=None,
        )
        arch_family = detect_arch_family(gguf=gguf, config_data=config_data, engine_config=pre_engine_cfg)
        backend = detect_backend(config_data=config_data, engine_config=pre_engine_cfg, hardware=hardware)
        vram_mib = primary_vram_total_mib(hardware, gpu_index=gpu_index)
        profile_name, allowlist_specs = resolve_allowlist_profile(arch_family, backend, vram_mib)

        baseline_env = D.safe_runtime_env(config_data.get("env") or {})
        effective_max_ctx = max_context_override or pre_engine_cfg.get("max_context")
        baseline_math_mode = extract_math_mode(
            baseline_env,
            kv_cache_mode=pre_engine_cfg.get("kv_cache_mode"),
            temperature=0.0,
            reasoning_effort=reasoning_effort,
        )
        preset_name = D.safe_basename(cfg_p)
        local_fp = build_local_fingerprint(
            hardware=hardware,
            binary_fp=binary_fp,
            gguf_ends=gguf_ends,
            preset_name=preset_name,
            backend=backend,
            arch_family=arch_family,
            max_context=effective_max_ctx,
            active_knobs=baseline_env,
            math_mode=baseline_math_mode,
        )

        cpath = Path(cache_path) if cache_path is not None else default_cache_path()
        cache_data = load_tune_cache(cpath)
        ckey = cache_entry_key(preset_name, gguf_ends.get("file_name") or pre_engine_cfg.get("model_id"), backend)
        prev_entry = (cache_data.get("entries") or {}).get(ckey)
        prev_fp = prev_entry.get("fingerprint") if isinstance(prev_entry, dict) else None
        cache_check = compare_fingerprints(prev_fp, local_fp)

        if check_cache_only or (use_cache and cache_check["fresh"] and isinstance(prev_entry, dict)):
            cached_rec = prev_entry.get("recommendation") if (cache_check["fresh"] and isinstance(prev_entry, dict)) else None
            return {
                "schema_version": TUNE_SCHEMA_VERSION,
                "tool": "tintero-tune",
                "mode": "cache_check" if check_cache_only else "cache_hit",
                "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "profile": profile_name,
                "arch_family": arch_family,
                "backend": backend,
                "preset_name": preset_name,
                "preset_modified": False,
                "allowlist": [{"name": s.name, "values": list(s.values)} for s in allowlist_specs],
                "policy": {
                    "metric": metric,
                    "min_gain_pct": min_gain_pct,
                    "max_regression_pct": max_regression_pct,
                    "max_candidates": max_candidates,
                    "max_seconds": max_seconds,
                    "wddm_delta_mib": wddm_delta_mib,
                    "wddm_abs_mib": wddm_abs_mib,
                },
                "fingerprint": local_fp,
                "cache": {
                    "key": ckey,
                    **cache_check,
                    "cached_at_utc": prev_entry.get("updated_at_utc") if isinstance(prev_entry, dict) else None,
                },
                "baseline": prev_entry.get("baseline") if (cache_check["fresh"] and isinstance(prev_entry, dict)) else None,
                "candidates": [],
                "recommendation": cached_rec
                or {
                    "action": "rerun_required" if not cache_check["fresh"] else "keep_baseline",
                    "candidate_id": None,
                    "env_overrides": {},
                    "gain_pct": None,
                    "reason": ",".join(cache_check["stale_reasons"]) if not cache_check["fresh"] else "baseline_best",
                },
            }

        has_mtp: bool | None = gguf.get("has_mtp_tensors") if gguf.get("available") else pre_engine_cfg.get("mtp_enabled")
        has_ple: bool | None = gguf.get("has_ple_tensors") if gguf.get("available") else None
        plan = build_candidate_plan(
            allowlist_specs,
            baseline_env,
            has_mtp=has_mtp,
            has_ple=has_ple,
            requested_knobs=requested_knobs,
            max_candidates=max_candidates,
        )

        depth_list = list(depths) if depths is not None else list(DEFAULT_TUNE_DEPTHS)
        active_shared_reader = shared_mem_reader
        if active_shared_reader is None and trial_runner is None:
            probe = WindowsSharedMemoryProbe(gpu_index=gpu_index, platform_name=platform_name)
            if probe._pdh is not None:
                active_shared_reader = probe.read_shared_mib

        def _run_one(trial_id: str, overrides: dict[str, str]) -> dict[str, Any]:
            if trial_runner is not None:
                return trial_runner(trial_id, dict(overrides))
            return evaluate_managed_trial(
                trial_id=trial_id,
                config_data=config_data,
                env_overrides=overrides,
                model_path=resolved_model,
                tokenizer_dir=tokenizer_dir,
                api_key=api_key,
                depths=depth_list,
                gen_tokens=gen_tokens,
                repeats=repeats,
                warmup_runs=warmup_runs,
                run_prefix_reuse=run_prefix_reuse,
                temperature=0.0,
                reasoning_effort=reasoning_effort,
                gpu_index=gpu_index,
                max_context_override=max_context_override,
                request_timeout=request_timeout,
                startup_timeout=startup_timeout,
                sample_interval_s=sample_interval_s,
                root=root,
                nvml_reader=reader,
                hardware=hardware,
                shared_mem_reader=active_shared_reader,
                memory_probe=memory_probe,
                ram_settle_timeout_s=ram_settle_timeout_s,
                ram_release_margin_gib=ram_release_margin_gib,
                platform_name=platform_name,
                log=log,
            )

        sweep_start = clock_fn()
        log("[tune] running baseline ...")
        baseline_trial = _run_one("baseline", {})
        if baseline_trial.get("status") != "ok":
            raise RuntimeError(f"baseline run failed: {baseline_trial.get('error') or 'unknown error'}")

        base_parity_self = compare_token_parity(
            baseline_trial.get("token_sequences") or {},
            baseline_trial.get("token_sequences") or {},
        )
        if base_parity_self["status"] != "pass":
            raise RuntimeError(
                f"baseline did not produce verifiable token IDs ({base_parity_self.get('reason')}); "
                "cannot verify exact token-identical parity"
            )

        baseline_wddm = assess_wddm_spill(
            vram_total_mib=vram_mib,
            peak_vram_used_mib=(baseline_trial.get("speeds") or {}).get("peak_vram_used_mib"),
            shared_gpu_mib_baseline=baseline_trial.get("shared_gpu_mib_baseline"),
            shared_gpu_mib_peak=baseline_trial.get("shared_gpu_mib_peak"),
            engine_diagnostics=baseline_trial.get("engine_diagnostics"),
            raw_log_lines=baseline_trial.get("raw_log_lines"),
            explicit_spill=bool(baseline_trial.get("explicit_wddm_spill")),
            delta_threshold_mib=wddm_delta_mib,
            abs_threshold_mib=wddm_abs_mib,
        )

        # Keep local_fp based on offline-observable facts so --check-cache and --use-cache
        # match reliably without launching a server; baseline_trial["math_mode"] is still
        # enforced verbatim against every candidate during the sweep.

        candidate_results: list[dict[str, Any]] = []
        best_by_knob: dict[str, dict[str, Any]] = {}
        budget_exhausted = False

        for cand in plan:
            elapsed = clock_fn() - sweep_start
            if elapsed >= max_seconds:
                budget_exhausted = True
                candidate_results.append({
                    "id": cand["id"],
                    "overrides": dict(cand["overrides"]),
                    "verdict": "skipped_time_budget",
                    "reason": f"max_seconds_reached_{max_seconds:g}s",
                    "wall_s": 0.0,
                    "speeds": {"decode_tok_s": None, "prefill_tok_s": None, "peak_vram_used_mib": None},
                    "gain": {"metric": metric, "gain_pct": None, "decode_gain_pct": None, "prefill_gain_pct": None, "secondary_regression": False},
                    "math_mode_match": None,
                    "parity": None,
                    "wddm": None,
                    "ram_wait": None,
                })
                continue

            log(f"[tune] testing candidate {cand['id']} ...")
            trial = _run_one(cand["id"], cand["overrides"])
            evaluated = _evaluate_candidate_verdict(
                trial,
                baseline_trial=baseline_trial,
                baseline_wddm=baseline_wddm,
                vram_total_mib=vram_mib,
                metric=metric,
                min_gain_pct=min_gain_pct,
                max_regression_pct=max_regression_pct,
                wddm_delta_mib=wddm_delta_mib,
                wddm_abs_mib=wddm_abs_mib,
            )
            candidate_results.append(evaluated)

            if evaluated["verdict"] == "accepted" and len(cand["overrides"]) == 1:
                knob_name = next(iter(cand["overrides"]))
                prev_best = best_by_knob.get(knob_name)
                if prev_best is None or (evaluated["gain"]["gain_pct"] or 0.0) > (prev_best["gain"]["gain_pct"] or 0.0):
                    best_by_knob[knob_name] = evaluated

        # Optional single combined verification when 2+ distinct knobs each independently won.
        if (
            len(best_by_knob) >= 2
            and not budget_exhausted
            and len(candidate_results) < max_candidates
            and (clock_fn() - sweep_start) < max_seconds
        ):
            combined_overrides: dict[str, str] = {}
            for k in sorted(best_by_knob):
                combined_overrides.update(best_by_knob[k]["overrides"])
            comb_id = "+".join(f"{k}={v}" for k, v in sorted(combined_overrides.items()))
            log(f"[tune] testing combined candidate {comb_id} ...")
            comb_trial = _run_one(comb_id, combined_overrides)
            comb_eval = _evaluate_candidate_verdict(
                comb_trial,
                baseline_trial=baseline_trial,
                baseline_wddm=baseline_wddm,
                vram_total_mib=vram_mib,
                metric=metric,
                min_gain_pct=min_gain_pct,
                max_regression_pct=max_regression_pct,
                wddm_delta_mib=wddm_delta_mib,
                wddm_abs_mib=wddm_abs_mib,
            )
            candidate_results.append(comb_eval)

        # Trailing control re-check (`baseline_after`): catches cold-page-cache / cold-clock
        # baseline bias (where the first launch runs cold and later launches run warm).
        # Every initially accepted candidate must beat max(baseline_before, baseline_after)
        # by at least min_gain_pct.
        baseline_after_summary: dict[str, Any] | None = None
        control_drift: dict[str, Any] | None = None
        effective_control_speeds = dict(baseline_trial.get("speeds") or {})
        initially_accepted = [c for c in candidate_results if c["verdict"] == "accepted"]
        if initially_accepted:
            log("[tune] running trailing baseline control (baseline_after) ...")
            after_trial = _run_one("baseline_after", {})
            if after_trial.get("status") == "ok":
                after_parity = compare_token_parity(
                    baseline_trial.get("token_sequences") or {},
                    after_trial.get("token_sequences") or {},
                )
                after_speeds = after_trial.get("speeds") or {}
                control_drift = compute_gain(
                    baseline_trial.get("speeds") or {},
                    after_speeds,
                    metric=metric,
                    max_regression_pct=max_regression_pct,
                )
                for key in ("decode_tok_s", "prefill_tok_s"):
                    v_before = effective_control_speeds.get(key)
                    v_after = after_speeds.get(key)
                    if isinstance(v_before, (int, float)) and isinstance(v_after, (int, float)):
                        effective_control_speeds[key] = max(v_before, v_after)
                    elif isinstance(v_after, (int, float)):
                        effective_control_speeds[key] = v_after
                baseline_after_summary = {
                    "wall_s": after_trial.get("wall_s"),
                    "speeds": after_speeds,
                    "parity": after_parity,
                    "control_drift": control_drift,
                    "effective_control_speeds": effective_control_speeds,
                }
                for cand_res in initially_accepted:
                    bracketed_gain = compute_gain(
                        effective_control_speeds,
                        cand_res.get("speeds") or {},
                        metric=metric,
                        max_regression_pct=max_regression_pct,
                    )
                    cand_res["gain_vs_initial_baseline"] = cand_res["gain"]
                    cand_res["gain"] = bracketed_gain
                    if after_parity["status"] != "pass":
                        cand_res["verdict"] = "rejected_control_drift"
                        cand_res["reason"] = f"baseline_after_parity_{after_parity['status']}"
                    elif bracketed_gain["gain_pct"] is None:
                        cand_res["verdict"] = "rejected_no_metric"
                        cand_res["reason"] = "throughput_unavailable"
                    elif bracketed_gain["secondary_regression"]:
                        cand_res["verdict"] = "rejected_regression"
                        cand_res["reason"] = f"secondary_metric_regressed_beyond_{max_regression_pct:g}pct"
                    elif bracketed_gain["gain_pct"] < min_gain_pct:
                        cand_res["verdict"] = "rejected_control_drift"
                        cand_res["reason"] = f"gain_below_threshold_vs_warm_control_{min_gain_pct:g}pct"

        accepted = [c for c in candidate_results if c["verdict"] == "accepted"]
        if accepted:
            winner = min(
                accepted,
                key=lambda c: (
                    -(c["gain"]["gain_pct"] or 0.0),
                    len(c["overrides"]),
                    tuple(sorted(c["overrides"].items())),
                ),
            )
            recommendation = {
                "action": "recommend_overrides",
                "candidate_id": winner["id"],
                "env_overrides": dict(sorted(winner["overrides"].items())),
                "gain_pct": winner["gain"]["gain_pct"],
                "decode_gain_pct": winner["gain"]["decode_gain_pct"],
                "prefill_gain_pct": winner["gain"]["prefill_gain_pct"],
                "reason": "verified_gain_above_threshold",
            }
        else:
            recommendation = {
                "action": "keep_baseline",
                "candidate_id": None,
                "env_overrides": {},
                "gain_pct": 0.0,
                "decode_gain_pct": 0.0,
                "prefill_gain_pct": 0.0,
                "reason": (
                    "gains_eliminated_by_trailing_baseline_control"
                    if initially_accepted
                    else "no_candidate_exceeded_min_gain_with_parity_and_no_wddm_spill"
                ),
            }

        baseline_summary = {
            "wall_s": baseline_trial.get("wall_s"),
            "speeds": baseline_trial.get("speeds"),
            "after": baseline_after_summary,
            "effective_control_speeds": effective_control_speeds,
            "math_mode": baseline_trial.get("math_mode"),
            "tokens_sha256": base_parity_self["baseline_tokens_sha256"],
            "tokens_compared": base_parity_self["tokens_compared"],
            "prompts_compared": base_parity_self["prompts_compared"],
            "wddm": baseline_wddm,
            "ram_wait": baseline_trial.get("ram_wait"),
        }

        now_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        if save_cache:
            cache_data.setdefault("entries", {})[ckey] = {
                "updated_at_utc": now_utc,
                "profile": profile_name,
                "fingerprint": local_fp,
                "baseline": baseline_summary,
                "recommendation": recommendation,
            }
            save_tune_cache(cpath, cache_data)

        return {
            "schema_version": TUNE_SCHEMA_VERSION,
            "tool": "tintero-tune",
            "mode": "sweep",
            "generated_at_utc": now_utc,
            "elapsed_s": round(clock_fn() - sweep_start, 3),
            "profile": profile_name,
            "arch_family": arch_family,
            "backend": backend,
            "preset_name": preset_name,
            "preset_modified": False,
            "allowlist": [{"name": s.name, "values": list(s.values)} for s in allowlist_specs],
            "policy": {
                "metric": metric,
                "min_gain_pct": min_gain_pct,
                "max_regression_pct": max_regression_pct,
                "max_candidates": max_candidates,
                "max_seconds": max_seconds,
                "wddm_delta_mib": wddm_delta_mib,
                "wddm_abs_mib": wddm_abs_mib,
                "depths": depth_list,
                "gen_tokens": gen_tokens,
                "repeats": repeats,
                "warmup_runs": warmup_runs,
                "prefix_reuse": run_prefix_reuse,
                "temperature": 0.0,
                "reasoning_effort": reasoning_effort,
            },
            "fingerprint": local_fp,
            "cache": {
                "key": ckey,
                "previous_status": cache_check["status"],
                "previous_stale_reasons": cache_check["stale_reasons"],
                "saved": bool(save_cache),
            },
            "baseline": baseline_summary,
            "candidates": candidate_results,
            "recommendation": recommendation,
        }
    finally:
        if own_nvml and reader is not None:
            reader._stop()


# ------------------------------------------------------------------------------------------------ preset safety helpers
def format_preset_env_diff(config_data: dict[str, Any], overrides: dict[str, str]) -> str:
    """Format a human-readable before/after diff of preset env keys."""
    cur_env = config_data.get("env") if isinstance(config_data.get("env"), dict) else {}
    lines = []
    for k, new_val in sorted(overrides.items()):
        old_val = cur_env.get(k)
        if old_val is None:
            lines.append(f"  + {k} = {new_val!r}")
        else:
            lines.append(f"  ~ {k}: {old_val!r} -> {new_val!r}")
    return "\n".join(lines)


def apply_overrides_to_preset(
    config_path: str | Path,
    overrides: dict[str, str],
    *,
    output_path: str | Path | None = None,
    confirm_fn: Callable[[str], bool] | None = None,
) -> tuple[bool, Path | None]:
    """Apply recommended env overrides ONLY after explicit user confirmation.

    When `output_path` points to a different file than `config_path`, writes a new copy
    without mutating the original preset. Mutating `config_path` in place always requires
    `confirm_fn(prompt)` to return True.
    """
    if not overrides:
        return False, None

    src = Path(config_path)
    dst = Path(output_path) if output_path is not None else src
    raw = json.loads(src.read_text(encoding="utf-8-sig"))
    if not isinstance(raw, dict):
        raise ValueError("preset file must contain a JSON object")

    same_file = dst.resolve() == src.resolve()
    if same_file:
        if confirm_fn is None:
            return False, None
        diff_text = format_preset_env_diff(raw, overrides)
        prompt = f"Apply these env knob changes to {src.name}?\n{diff_text}\nConfirm [y/N]: "
        if not confirm_fn(prompt):
            return False, None

    updated = dict(raw)
    env = dict(updated.get("env") or {})
    for k, v in sorted(overrides.items()):
        env[k] = str(v)
    updated["env"] = env
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")
    return True, dst


def _interactive_confirm(prompt: str) -> bool:
    if not sys.stdin.isatty():
        print("tintero tune: refusing to modify preset in non-interactive mode.", file=sys.stderr)
        return False
    try:
        answer = input(prompt).strip().lower()
    except EOFError:
        return False
    return answer in ("y", "yes")


# ------------------------------------------------------------------------------------------------ markdown renderer
def _fmt_num(val: Any, suffix: str = "", digits: int = 2) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, float):
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def render_tune_markdown(report: dict[str, Any]) -> str:
    """Render a compact Markdown summary of a `tintero tune` run."""
    rec = report.get("recommendation") or {}
    fp = report.get("fingerprint") or {}
    pol = report.get("policy") or {}
    base = report.get("baseline") or {}
    lines = [
        "# Tintero Tune Report",
        "",
        f"- Generated (UTC): `{report.get('generated_at_utc')}` | Mode: `{report.get('mode')}` | Profile: `{report.get('profile')}`",
        f"- Preset: `{report.get('preset_name') or 'N/A'}` (modified: `{'yes' if report.get('preset_modified') else 'no'}`)",
        f"- Fingerprint: `{str(fp.get('sha256') or '')[:16]}` | Binary: `{(fp.get('binary') or {}).get('name') or 'N/A'}` (`{str((fp.get('binary') or {}).get('sha256') or '')[:12]}`)",
        f"- Model GGUF: `{(fp.get('model') or {}).get('file_name') or 'N/A'}` (`{(fp.get('model') or {}).get('file_size_bytes') or 'N/A'}` bytes, head `{str((fp.get('model') or {}).get('head_sha256') or '')[:12]}`, tail `{str((fp.get('model') or {}).get('tail_sha256') or '')[:12]}`)",
        f"- Policy: metric=`{pol.get('metric')}`, min_gain=`{pol.get('min_gain_pct')}%`, max_candidates=`{pol.get('max_candidates')}`, max_seconds=`{pol.get('max_seconds')}s`",
        "",
        "## Recommendation",
        "",
        f"- Action: `{rec.get('action')}` (`{rec.get('reason') or 'ok'}`)",
    ]
    if rec.get("env_overrides"):
        lines.append(f"- Candidate: `{rec.get('candidate_id')}` (gain `{_fmt_num(rec.get('gain_pct'), '%', 2)}`, decode `{_fmt_num(rec.get('decode_gain_pct'), '%', 2)}`, prefill `{_fmt_num(rec.get('prefill_gain_pct'), '%', 2)}`)")
        lines.append("- Recommended `env` overrides:")
        lines.append("```json")
        lines.append(json.dumps({"env": rec["env_overrides"]}, indent=2))
        lines.append("```")
    else:
        lines.append("- Keep the current preset settings unchanged.")

    if base:
        bsp = base.get("speeds") or {}
        lines += [
            "",
            "## Baseline",
            "",
            f"- Decode: `{_fmt_num(bsp.get('decode_tok_s'), ' tok/s', 2)}` | Prefill: `{_fmt_num(bsp.get('prefill_tok_s'), ' tok/s', 2)}` | Peak VRAM: `{_fmt_num(bsp.get('peak_vram_used_mib'), ' MiB', 1)}`",
            *(
                [
                    f"- Trailing control (`baseline_after`): decode `{_fmt_num((base['after'].get('speeds') or {}).get('decode_tok_s'), ' tok/s', 2)}`, "
                    f"prefill `{_fmt_num((base['after'].get('speeds') or {}).get('prefill_tok_s'), ' tok/s', 2)}`, "
                    f"drift `{_fmt_num((base['after'].get('control_drift') or {}).get('gain_pct'), '%', 2)}` "
                    f"(candidates evaluated against faster control)"
                ]
                if isinstance(base.get("after"), dict)
                else []
            ),
            f"- Exact token digest: `{base.get('tokens_sha256') or 'N/A'}` ({base.get('prompts_compared', 0)} prompts, {base.get('tokens_compared', 0)} tokens)",
        ]

    cands = report.get("candidates") or []
    if cands:
        lines += [
            "",
            "## Candidates",
            "",
            "| Candidate | Verdict | Decode (tok/s) | Prefill (tok/s) | Gain | Parity | WDDM spill | Reason |",
            "|---|---|---:|---:|---:|---|---|---|",
        ]
        for c in cands:
            sp = c.get("speeds") or {}
            g = c.get("gain") or {}
            p = c.get("parity") or {}
            w = c.get("wddm") or {}
            w_str = "yes" if w.get("spill") else ("no" if w else "N/A")
            lines.append(
                f"| `{c.get('id')}` | `{c.get('verdict')}` | {_fmt_num(sp.get('decode_tok_s'), '', 2)} | "
                f"{_fmt_num(sp.get('prefill_tok_s'), '', 2)} | {_fmt_num(g.get('gain_pct'), '%', 2)} | "
                f"`{p.get('status') or 'N/A'}` | `{w_str}` | `{c.get('reason') or '-'}` |"
            )

    cache = report.get("cache") or {}
    if cache:
        lines += ["", "## Local Fingerprint Cache", ""]
        if "status" in cache:
            lines.append(f"- Cache status: `{cache['status']}` (stale reasons: `{', '.join(cache.get('stale_reasons') or []) or 'none'}`)")
        else:
            lines.append(
                f"- Previous cache state: `{cache.get('previous_status')}` "
                f"(stale reasons: `{', '.join(cache.get('previous_stale_reasons') or []) or 'none'}`), saved: `{'yes' if cache.get('saved') else 'no'}`"
            )

    lines += [
        "",
        "## Safety Notes",
        "",
        "- Exact token-ID parity is verified in the same math mode against baseline; approximate text heuristics are never used.",
        "- Preset files are never modified automatically without explicit `--apply` and user confirmation.",
        "- Confirm any local recommendation with an independent ABBA A/B run (`tools/qwen4_mtp_bench.py --code-suite --serial-verify`).",
    ]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ CLI
def build_parser(prog: str = "tintero.py tune") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Bounded local performance-knob autotuner with exact token-ID parity, "
            "WDDM spill rejection, minimum-gain filtering, and local fingerprint staleness tracking."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Run bounded autotuning on a Qwen4 preset (never modifies the preset automatically):\n"
            "    python3 tintero.py tune --config docs/qwen4/native-iq3-xxs.json --model /path/to/model.gguf\n"
            "  Check whether a cached local recommendation is still valid for the current driver/binary/model:\n"
            "    python3 tintero.py tune --config docs/qwen4/native-iq3-xxs.json --model /path/to/model.gguf --check-cache\n"
            "  Same via doctor:\n"
            "    python3 tintero.py doctor --tune --config docs/qwen4/native-iq3-xxs.json --model /path/to/model.gguf\n"
        ),
    )
    ap.add_argument("--config", required=True, help="base preset/config JSON to evaluate (never modified without explicit confirmation)")
    ap.add_argument("--model", help="local GGUF model path (used for GGUF fingerprint, metadata, and managed launch)")
    ap.add_argument("--tokenizer", help="optional exported tokenizer directory for exact prompt sizing")
    ap.add_argument("--api-key", default=os.environ.get("TINTERO_API_KEY") or os.environ.get("MAYA_API_KEY") or "",
                    help="API key for protected local server endpoints (never written to reports)")
    ap.add_argument("--depths", default=None, help="comma-separated tune context depths (default: 1k,8k)")
    ap.add_argument("--gen", type=int, default=DEFAULT_TUNE_GEN_TOKENS,
                    help=f"output tokens generated per prompt (default: {DEFAULT_TUNE_GEN_TOKENS})")
    ap.add_argument("--repeats", type=int, default=DEFAULT_TUNE_REPEATS,
                    help=f"measured repeats per depth (default: {DEFAULT_TUNE_REPEATS})")
    ap.add_argument("--warmup", type=int, default=DEFAULT_TUNE_WARMUP,
                    help=f"separate warmup runs per trial (default: {DEFAULT_TUNE_WARMUP})")
    ap.add_argument("--no-prefix-reuse", action="store_true", help="skip prefix-reuse follow-up prompt")
    ap.add_argument("--reasoning-effort", default="server-default",
                    help="reasoning effort sent in requests: server-default, off/none, low, medium, high, max")
    ap.add_argument("--gpu", type=int, default=0, help="GPU index for telemetry and WDDM probes (default: 0)")
    ap.add_argument("--max-context", type=int, default=None, help="override --max-context for managed trials")
    ap.add_argument("--metric", choices=("balanced", "decode", "prefill"), default="balanced",
                    help="optimization metric (default: balanced)")
    ap.add_argument("--min-gain-pct", type=float, default=DEFAULT_MIN_GAIN_PCT,
                    help=f"minimum percentage gain to accept over baseline (default: {DEFAULT_MIN_GAIN_PCT})")
    ap.add_argument("--max-regression-pct", type=float, default=DEFAULT_MAX_REGRESSION_PCT,
                    help=f"maximum allowed regression on secondary metric in balanced mode (default: {DEFAULT_MAX_REGRESSION_PCT})")
    ap.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES,
                    help=f"maximum candidate trials to evaluate (default: {DEFAULT_MAX_CANDIDATES})")
    ap.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS,
                    help=f"wall-clock budget in seconds for the sweep (default: {DEFAULT_MAX_SECONDS:.0f})")
    ap.add_argument("--knobs", default=None,
                    help="optional comma-separated subset of allowlisted knob names to sweep")
    ap.add_argument("--wddm-delta-mib", type=float, default=DEFAULT_WDDM_SPILL_DELTA_MIB,
                    help=f"shared GPU memory growth threshold in MiB for WDDM spill rejection (default: {DEFAULT_WDDM_SPILL_DELTA_MIB:.0f})")
    ap.add_argument("--ram-settle-timeout", type=float, default=DEFAULT_RAM_SETTLE_TIMEOUT_S,
                    help=f"Windows inter-restart RAM release wait timeout in seconds (default: {DEFAULT_RAM_SETTLE_TIMEOUT_S:.0f})")
    ap.add_argument("--timeout", type=float, default=1800.0, help="per-request HTTP timeout in seconds")
    ap.add_argument("--startup-timeout", type=float, default=600.0, help="managed server startup timeout in seconds")
    ap.add_argument("--cache", default=None, help="path to local tune fingerprint cache JSON")
    ap.add_argument("--use-cache", action="store_true", help="reuse cached recommendation if the local fingerprint is fresh")
    ap.add_argument("--check-cache", action="store_true", help="only check whether the local fingerprint cache is fresh or stale")
    ap.add_argument("--no-cache", action="store_true", help="do not save the local fingerprint cache after tuning")
    ap.add_argument("--apply", action="store_true",
                    help="prompt for explicit interactive confirmation to apply recommended env overrides to --config")
    ap.add_argument("--write-preset", default=None,
                    help="write a new preset copy with recommended env overrides to this path (never mutates --config)")
    ap.add_argument("--out", help="output path prefix without extension (writes <out>.json and <out>.md)")
    ap.add_argument("--out-json", help="explicit output path for JSON report")
    ap.add_argument("--out-md", help="explicit output path for Markdown summary")
    ap.add_argument("--out-dir", default=".", help="directory for default timestamped report files (default: .)")
    ap.add_argument("--stdout", action="store_true", help="also print the Markdown summary to stdout")
    ap.add_argument("--quiet", action="store_true", help="suppress progress messages on stderr")
    return ap


def main(
    argv: list[str] | None = None,
    *,
    prog: str = "tintero.py tune",
    confirm_fn: Callable[[str], bool] | None = None,
) -> int:
    ap = build_parser(prog=prog)
    args = ap.parse_args(argv)

    if args.gen < 1:
        ap.error("--gen must be at least 1")
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")
    if args.warmup < 0:
        ap.error("--warmup must be non-negative")
    if args.min_gain_pct <= 0:
        ap.error("--min-gain-pct must be positive")
    if args.max_candidates < 1:
        ap.error("--max-candidates must be at least 1")
    if args.max_seconds <= 0:
        ap.error("--max-seconds must be positive")

    try:
        depth_list = D.parse_depths(args.depths) if args.depths is not None else list(DEFAULT_TUNE_DEPTHS)
    except ValueError as exc:
        ap.error(str(exc))

    req_knobs = [k.strip() for k in args.knobs.split(",") if k.strip()] if args.knobs else None
    log = (lambda _s: None) if args.quiet else (lambda s: print(s, file=sys.stderr, flush=True))

    try:
        report = run_tune(
            config_path=args.config,
            model_path=args.model,
            tokenizer_dir=args.tokenizer,
            api_key=args.api_key,
            depths=depth_list,
            gen_tokens=args.gen,
            repeats=args.repeats,
            warmup_runs=args.warmup,
            run_prefix_reuse=not args.no_prefix_reuse,
            reasoning_effort=args.reasoning_effort,
            gpu_index=args.gpu,
            max_context_override=args.max_context,
            metric=args.metric,
            min_gain_pct=args.min_gain_pct,
            max_regression_pct=args.max_regression_pct,
            max_candidates=args.max_candidates,
            max_seconds=args.max_seconds,
            requested_knobs=req_knobs,
            wddm_delta_mib=args.wddm_delta_mib,
            ram_settle_timeout_s=args.ram_settle_timeout,
            request_timeout=args.timeout,
            startup_timeout=args.startup_timeout,
            cache_path=args.cache,
            use_cache=args.use_cache,
            check_cache_only=args.check_cache,
            save_cache=not args.no_cache,
            log=log,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"tintero tune: {exc}", file=sys.stderr)
        return 2

    rec_overrides = (report.get("recommendation") or {}).get("env_overrides") or {}
    if rec_overrides:
        if args.write_preset:
            if Path(args.write_preset).resolve() == Path(args.config).resolve():
                print("tintero tune: --write-preset must point to a new file; use --apply to confirm modifying --config.", file=sys.stderr)
                return 2
            wrote, dst = apply_overrides_to_preset(args.config, rec_overrides, output_path=args.write_preset)
            if wrote and dst is not None:
                log(f"[tune] wrote recommended preset copy to {dst}")
        if args.apply:
            applied, dst = apply_overrides_to_preset(
                args.config,
                rec_overrides,
                confirm_fn=confirm_fn or _interactive_confirm,
            )
            report["preset_modified"] = bool(applied)
            if applied and dst is not None:
                log(f"[tune] applied confirmed overrides to {dst}")
            else:
                log("[tune] preset left unchanged.")

    md_text = render_tune_markdown(report)
    if args.out or args.out_json or args.out_md or not args.check_cache:
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
        if args.out:
            base = Path(args.out)
            json_path = Path(args.out_json) if args.out_json else base.with_suffix(".json")
            md_path = Path(args.out_md) if args.out_md else base.with_suffix(".md")
        else:
            out_dir = Path(args.out_dir)
            json_path = Path(args.out_json) if args.out_json else out_dir / f"tintero-tune-{stamp}.json"
            md_path = Path(args.out_md) if args.out_md else out_dir / f"tintero-tune-{stamp}.md"
        json_path.parent.mkdir(parents=True, exist_ok=True)
        md_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
        md_path.write_text(md_text, encoding="utf-8")
        if args.stdout:
            sys.stdout.write(md_text)
        else:
            print(f"Tintero Tune report written locally:\n  JSON: {json_path}\n  Markdown: {md_path}")
    else:
        sys.stdout.write(md_text)

    return 0


if __name__ == "__main__":
    sys.exit(main())
