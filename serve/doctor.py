"""serve/doctor.py - reproducible, privacy-safe performance diagnostics for Tintero.

Collects hardware, driver, PCIe, RAM/VRAM, build, GGUF, and effective engine settings,
runs a deterministic multi-depth benchmark (1K..256K) separating warmup, cold prefill,
prefix reuse, and decode, and writes an anonymized allowlisted JSON report plus a
human-readable Markdown summary locally (never uploading anything).
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import os
import platform
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path, PurePosixPath
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve import telemetry as T  # noqa: E402
import maya_names  # noqa: E402

DEFAULT_PORT = 8085
try:
    MAYA_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MAYA_VERSION = None

RUNTIME_ENV_PATH_KEYS = ("TINTERO_QWEN4_DRAFT_VOCAB_FILE", "NEMO_MTP_HIP")

SAFE_RUNTIME_ENV_KEYS = frozenset({
    "GPU_MAX_HW_QUEUES",
    "NEMO_MTP_STEPS", "NEMO_MTP_HIP_ROWS", "NEMO_MTP_MIN_GAP", "NEMO_MTP_RECENT",
    "NEMO_MTP_SHORTLIST", "NEMO_MTP_FUSED",
    "TINTERO_QWEN4_HALO_VERIFY", "TINTERO_QWEN4_HALO_PREFILL",
    "TINTERO_QWEN4_VRAM_CAP_MIB", "TINTERO_QWEN4_PLE_HOST_MIB", "TINTERO_QWEN4_PLE_VRAM_CACHE_MIB",
    "TINTERO_QWEN4_KV", "TINTERO_QWEN4_KV_Q8", "TINTERO_QWEN4_KV_Q4", "TINTERO_QWEN4_KV_K8V4",
    "TINTERO_QWEN4_ELASTIC", "TINTERO_QWEN4_ELASTIC_KV",
    "TINTERO_QWEN4_VRAM_RESERVE_MIB",
    "TINTERO_QWEN4_BUFFERED_EXPERTS",
    "TINTERO_QWEN4_PREFIX", "TINTERO_QWEN4_PREFIX_TRIM", "TINTERO_QWEN4_PREFIX_FORK",
    "TINTERO_QWEN4_PREFIX_TURN",
    "TINTERO_QWEN4_APPEND_END",
    "TINTERO_QWEN4_PREFIX_WINDOWS", "TINTERO_QWEN4_PREFIX_SPREAD", "TINTERO_QWEN4_PREFIX_BRANCH",
    "TINTERO_QWEN4_SYSTEM_PREFIX_MIB",
    "TINTERO_QWEN4_GPU1_TILE", "TINTERO_QWEN4_GPU1_HOST", "TINTERO_QWEN4_GPU1_MIB", "TINTERO_QWEN4_GPU1_PROFILE",
    "TINTERO_QWEN4_GPU1_COST",
    "TINTERO_QWEN4_PREFILL_CHUNK", "TINTERO_QWEN4_PREFILL_WINDOW",
    "TINTERO_QWEN4_WIN_MOE_BM", "TINTERO_QWEN4_WIN_MOE_SLICE",
    "TINTERO_QWEN4_LAZY_AFTER_PREFILL", "TINTERO_QWEN4_PLE_READ_AHEAD", "TINTERO_QWEN4_PLE_NEXT_WINDOW",
    "TINTERO_QWEN4_MTP", "TINTERO_QWEN4_MTP_STEPS", "TINTERO_QWEN4_MTP_MIN_P", "TINTERO_QWEN4_MTP_HYBRID",
    "TINTERO_QWEN4_SUFFIX_DRAFT", "TINTERO_QWEN4_SUFFIX_FIRST", "TINTERO_QWEN4_SUFFIX_STATE_ONLY",
    "TINTERO_QWEN4_SUFFIX_MAX_EXTRA", "TINTERO_QWEN4_SUFFIX_EDIT",
    "TINTERO_QWEN4_SAMPLE_VICTIMS", "TINTERO_QWEN4_RECENT_VICTIMS", "TINTERO_QWEN4_COMPACT_MTP",
    "TINTERO_QWEN4_NO_GRAPH", "TINTERO_QWEN4_CACHE_GRAPH", "TINTERO_QWEN4_CACHE_GRAPH_AFTER",
    "TINTERO_QWEN4_MTP_GRAPH", "TINTERO_QWEN4_VERIFY_GRAPH", "TINTERO_QWEN4_MTP_COND_GRAPH",
    "TINTERO_QWEN4_DOORBELL", "TINTERO_QWEN4_ZERO_COPY",
    "TINTERO_QWEN4_DRAFT_PROXY", "TINTERO_QWEN4_DRAFT_PROXY_K",
    "TINTERO_QWEN4_HEAD_PROXY", "TINTERO_QWEN4_HEAD_PROXY_BITS", "TINTERO_QWEN4_HEAD_PROXY_K",
    "TINTERO_QWEN4_EXPERT_CACHE_MIB", "TINTERO_QWEN4_HOST_CACHE_MIB",
    "TINTERO_QWEN4_DOORBELL_SPIN", "TINTERO_QWEN4_DOORBELL_DOWN_Q8",
    "TINTERO_QWEN4_DOORBELL_CPU", "TINTERO_QWEN4_DOORBELL_PCIE_FRAC", "TINTERO_QWEN4_DOORBELL_CPU_ADMIT",
    "TINTERO_QWEN4_RETAIN_SHORT", "TINTERO_QWEN4_REQUEST_VICTIMS", "TINTERO_QWEN4_FAST_CACHE_DECAY",
    "TINTERO_QWEN4_CACHE_DECAY_INTERVAL",
    "TINTERO_QWEN4_DRAFT_VOCAB", "TINTERO_QWEN4_DRAFT_FIFO", "TINTERO_QWEN4_DRAFT_N",
    "TINTERO_QWEN4_DRAFT_N_SAMPLED",
    "TINTERO_QWEN4_DFLASH_COUPLED", "TINTERO_QWEN4_DFLASH_MIN_P", "TINTERO_QWEN4_DFLASH_PREFILL_WINDOW",
    "TINTERO_QWEN4_BATCH", "TINTERO_QWEN4_CACHE_SLOTS", "TINTERO_QWEN4_SLOT_PARK_MIB",
    "TINTERO_QWEN4_VERIFY_DECODE_MATH", "TINTERO_QWEN4_AMPERE_PREFILL", "TINTERO_QWEN4_SERIAL_VERIFY",
    "TINTERO_QWEN4_EXPERT_PROFILE",
    "TINTERO_QWEN4_CPU_REF", "TINTERO_QWEN4_LIVE_LORA", "TINTERO_QWEN4_LORA_CACHE_MIB",
    "TINTERO_SPEC_METRICS", "TINTERO_SPEC_PAUSE_TOKENS", "TINTERO_SPEC_PAUSE_MARGIN",
    "TINTERO_SPEC_PROBE_PASSES", "TINTERO_SPEC_EWMA_ALPHA", "TINTERO_SPEC_TRUST_MIN_PROB",
    "TINTERO_NEMOCHONK_SPEC", "TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH",
    "TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT", "TINTERO_NEMOCHONK_SUFFIX_EDIT",
    "IK2_KV", "IK2_GPU_SERVED", "IK2_BATCH", "IK2_SPARSE_DECODE", "IK2_ABLATE_MODE",
    "IK2_LIVE_LORA", "IK2_LORA_CACHE_MIB",
    "IK2_BLACKWELL_NVFP4", "IK2_GROUP_MMA", "IK2_ATTN_MMA", "IK2_BATCH_GROUP_MOE",
    "IK2_DRAFT_WIDTH", "IK2_DRAFT_ADAPT", "IK2_BLOCK",
    "IK2_DFLASH2_QUANT", "IK2_DFLASH2_SAMPLE", "IK2_FAST_LOAD",
    # Every other scalar knob a shipped preset sets (guard test pins this).
    "IK2_ATTN_STAGED", "IK2_BATCH_PREFILL", "IK2_DECODE_PROJ", "IK2_DECODE_SUBWAVE",
    "IK2_DENSE_WMMA", "IK2_DRAFT_CTX", "IK2_DRAFT_DETERMINISTIC", "IK2_DRAFT_PROBE",
    "IK2_EXPERT_LIMB", "IK2_EXPERT_TILE_LDS", "IK2_F16_MV", "IK2_FLASH",
    "IK2_FLASH_WAVES", "IK2_GATE_BF16", "IK2_GATE_TILE", "IK2_GRAPH_PAIR",
    "IK2_HOST", "IK2_IQ4_MV", "IK2_PAGED_KV", "IK2_PREFILL_DENSE",
    "IK2_PREFILL_SWIGLU", "IK2_PREFILL_TILE", "IK2_PREFILL_WMMA", "IK2_Q8_MV",
    "IK2_Q8_TILE", "IK2_Q8_UNROLL", "IK2_RESIDENT_ONLY", "IK2_SHARED_COMBINE",
    "IK2_TRANSCODE_CODA", "ROCBLAS_USE_HIPBLASLT",
})


def safe_runtime_env(env: dict[str, Any] | None) -> dict[str, str]:
    """Return only allowlisted scalar engine performance settings (never secrets or full paths)."""
    out: dict[str, str] = {}
    if not isinstance(env, dict):
        return out
    for k in sorted(SAFE_RUNTIME_ENV_KEYS):
        v = env.get(k)
        if k.startswith("TINTERO_QWEN4_GPU1_") and not re.fullmatch(r"[0-9]+", str(v)):
            continue
        if v is not None and str(v) != "":
            out[k] = str(v)
    for key in RUNTIME_ENV_PATH_KEYS:
        if env.get(key):
            out[key + "_NAME"] = safe_basename(env[key]) or ""
    return out

SCHEMA_VERSION = 1
CORPUS_ID = "tintero-doctor-synthetic-v1"
CORPUS_SEED = 20261213
CODING_CORPUS_ID = "tintero-doctor-coding-v1"
CODING_CORPUS_SEED = 20261214
CODING_EDIT_TURNS = 2
DRIFT_WARN_THRESHOLD_PCT = 10.0
DISPERSION_MIN_MAX_RATIO_THRESHOLD = 0.60
DEFAULT_DEPTHS = (1024, 8192, 32768, 65536, 131072, 262144)
QUICK_DEPTHS = (1024, 8192, 32768)
DEFAULT_GEN_TOKENS = 128
DEFAULT_WARMUP_TOKENS = 512
DEFAULT_WARMUP_GEN = 32
DEFAULT_PREFIX_SUFFIX_TOKENS = 64
MIN_PROMPT_TOKENS = 64

# Windows WDDM silent shared-memory spill thresholds.
WDDM_SPILL_FREE_VRAM_MIB = 1024.0
WDDM_SPILL_GROWTH_MIB = 256.0
WDDM_SPILL_DECODE_DROP_GROWTH_MIB = 128.0
WDDM_SPILL_DECODE_DROP_RATIO = 0.40

# ------------------------------------------------------------------------------------------------ allowlist schema
ALLOWED_TOP_LEVEL_KEYS = frozenset({
    "schema_version",
    "tool",
    "generated_at_utc",
    "mode",
    "environment",
    "hardware",
    "build",
    "gguf",
    "engine_config",
    "benchmark",
    "engine_diagnostics",
    "availability",
    "comparability_notes",
})

ALLOWED_ENV_KEYS = frozenset({
    "os_system", "os_release", "os_version", "architecture", "python_version",
})

ALLOWED_CPU_KEYS = frozenset({
    "name", "physical_cores", "logical_threads",
})

ALLOWED_MEMORY_KEYS = frozenset({
    "ram_total_gib", "ram_used_gib", "ram_available_gib",
    "pagefile_or_swap_total_gib", "pagefile_or_swap_used_gib",
    "psutil_available", "cgroup_v2",
})

CGROUP_BYTE_KEYS = frozenset({
    "host_available_bytes", "max_headroom_bytes", "high_headroom_bytes", "available_bytes",
})
CGROUP_STATUSES = ("limited", "no_visible_limit", "partial", "unavailable", "unsupported")

ALLOWED_DRIVER_KEYS = frozenset({
    "nvidia_driver_version", "cuda_driver_version", "amdgpu_driver_version",
    "probe_source", "nvml_skipped_calls",
})

ALLOWED_GPU_KEYS = frozenset({
    "index", "name", "vendor", "arch",
    "vram_total_mib", "vram_used_mib", "vram_free_mib", "shared_used_mib",
    "util_pct", "temp_c", "power_w", "power_limit_w",
    "pcie_gen_current", "pcie_gen_max", "pcie_own_gen",
    "pcie_width_current", "pcie_width_max", "pcie_path",
    "pcie_rx_mb_s", "pcie_tx_mb_s",
})

ALLOWED_HARDWARE_KEYS = frozenset({
    "cpu", "memory", "drivers", "gpus", "gpu_count", "pcie_warnings",
})

ALLOWED_BUILD_KEYS = frozenset({
    "tintero_version", "package_type", "git_commit", "git_dirty",
    "engine_binary_present", "engine_binary_name", "engine_binary_size_bytes",
    "engine_binary_sha256_prefix", "build_json_version", "bundled_cuda_dlls",
    "server_engine_version", "server_build_info", "wmma_probe",
})

ALLOWED_WMMA_PROBE_KEYS = frozenset({
    "status", "backend", "arch", "reason",
    "f16_passed", "f16_total", "iu8_passed", "iu8_total",
    "elapsed_ms", "source",
})

ALLOWED_GGUF_KEYS = frozenset({
    "available", "unavailable_reason", "file_name", "header_sha256_prefix",
    "gguf_version", "architecture", "general_name", "file_type",
    "quantization_version", "split_no", "split_count",
    "file_size_gib", "shards_found", "total_shards_size_gib",
    "block_count", "context_length", "embedding_length",
    "expert_count", "expert_used_count", "vocab_size",
    "tensor_count", "tensor_types", "routed_expert_tensor_types",
    "has_mtp_tensors", "has_ple_tensors",
})

ALLOWED_ENGINE_CONFIG_KEYS = frozenset({
    "server_target", "api_key_configured", "sources",
    "backend", "engine", "engine_kind", "model_id",
    "preset_name", "max_context", "trained_context",
    "active_slots", "cache_slots", "slot_park_mib",
    "kv_cache_mode", "kv_elastic_vmm", "prefix_cache_enabled",
    "reasoning_effort_default", "thinking_budget", "fit_max_tokens", "loop_guard",
    "sampling_defaults", "speculation_modes", "mtp_enabled", "dflash_enabled",
    "suffix_limit", "system_prefix_chunk", "images_enabled", "live_lora_enabled",
    "prior_server_requests", "effective_env_knobs",
})

ALLOWED_PER_GPU_TELEMETRY_WINDOW_KEYS = frozenset({
    "index",
    "gpu_util_pct_mean", "gpu_util_pct_max",
    "vram_used_mib_max", "vram_free_mib_min",
    "shared_used_mib_mean", "shared_used_mib_max", "shared_used_mib_delta",
    "pcie_rx_mb_s_mean", "pcie_rx_mb_s_max",
    "pcie_tx_mb_s_mean", "pcie_tx_mb_s_max",
    "pcie_gen_max_observed", "pcie_width_max_observed",
    "power_w_max", "temp_c_max",
})

ALLOWED_TELEMETRY_WINDOW_KEYS = frozenset({
    "sample_count", "gpu_util_pct_mean", "gpu_util_pct_max",
    "vram_used_mib_max", "vram_free_mib_min",
    "shared_used_mib_mean", "shared_used_mib_max", "shared_used_mib_delta",
    "pcie_rx_mb_s_mean", "pcie_rx_mb_s_max",
    "pcie_tx_mb_s_mean", "pcie_tx_mb_s_max",
    "pcie_gen_max_observed", "pcie_width_max_observed",
    "power_w_max", "temp_c_max", "ram_used_gib_max",
    "per_gpu",
})

ALLOWED_REQUEST_RESULT_KEYS = frozenset({
    "phase", "repeat", "status", "error_code",
    "target_prompt_tokens", "prompt_tokens", "reused_tokens", "new_prompt_tokens", "reuse_ratio",
    "output_tokens", "engine_generated", "finish_reason",
    "prompt_ms", "decode_ms", "ttft_ms", "wall_s",
    "prefill_tok_s", "effective_prompt_tok_s", "decode_tok_s",
    "drafts_offered", "drafts_accepted", "draft_acceptance_rate", "draft_acceptance_status",
    "expert_cache_hit_rate",
    "telemetry_prefill", "telemetry_decode", "telemetry_overall",
})

ALLOWED_DEPTH_SUMMARY_KEYS = frozenset({
    "nominal_depth", "status", "skip_reason",
    "target_cold_prompt_tokens", "target_reuse_prompt_tokens",
    "output_reserve_tokens", "clamped_for_output_reserve",
    "cold_runs", "reuse_runs",
    "summary",
})

ALLOWED_PER_GPU_DEPTH_AGG_KEYS = frozenset({
    "index",
    "prefill_gpu_util_pct_mean", "decode_gpu_util_pct_mean",
    "prefill_pcie_rx_mb_s_mean", "decode_pcie_rx_mb_s_mean",
    "prefill_pcie_tx_mb_s_mean", "decode_pcie_tx_mb_s_mean",
    "peak_vram_used_mib", "min_vram_free_mib", "peak_shared_used_mib",
    "pcie_gen_under_load", "pcie_width_under_load",
})

ALLOWED_DEPTH_AGG_KEYS = frozenset({
    "cold_prompt_tokens_median", "cold_reused_tokens_median",
    "cold_prompt_ms_median", "cold_prefill_tok_s_median", "cold_prefill_spread_pct",
    "cold_decode_tok_s_median", "cold_decode_spread_pct", "cold_ttft_ms_median",
    "reuse_prompt_tokens_median", "reuse_reused_tokens_median", "reuse_ratio_median",
    "reuse_prompt_ms_median", "reuse_effective_prompt_tok_s_median",
    "reuse_decode_tok_s_median", "reuse_decode_spread_pct", "reuse_ttft_ms_median",
    "drafts_offered_total", "drafts_accepted_total", "draft_acceptance_rate",
    "expert_cache_hit_rate_median",
    "prefill_gpu_util_pct_mean", "decode_gpu_util_pct_mean",
    "prefill_pcie_rx_mb_s_mean", "decode_pcie_rx_mb_s_mean",
    "prefill_pcie_tx_mb_s_mean", "decode_pcie_tx_mb_s_mean",
    "peak_vram_used_mib", "min_vram_free_mib", "peak_shared_used_mib", "wddm_spill",
    "peak_ram_used_gib",
    "pcie_gen_under_load", "pcie_width_under_load",
    "per_gpu",
})

ALLOWED_DRIFT_CHECK_KEYS = frozenset({
    "nominal_depth", "status", "skip_reason",
    "baseline_prefill_tok_s", "recheck_prefill_tok_s", "prefill_drift_pct",
    "baseline_decode_tok_s", "recheck_decode_tok_s", "decode_drift_pct",
    "drift_pct", "threshold_pct", "warning", "warning_message",
    "run",
})

ALLOWED_DISPERSION_ALERT_KEYS = frozenset({
    "nominal_depth", "phase", "metric",
    "sample_count", "min_value", "max_value",
    "min_to_max_ratio", "threshold_ratio", "message",
})

ALLOWED_WDDM_SPILL_KEYS = frozenset({
    "available",
    "detected",
    "reason",
    "vram_free_threshold_mib",
    "shared_growth_threshold_mib",
    "baseline_shared_used_mib",
    "peak_shared_used_mib",
    "max_shared_growth_mib",
    "min_vram_free_mib",
    "affected_depths",
    "warnings",
})

ALLOWED_BENCHMARK_KEYS = frozenset({
    "enabled", "skipped_reason", "simulated_engine",
    "workload_profile", "corpus_id", "corpus_seed", "sizing_method",
    "calibrated_chars_per_token", "calibrated_template_overhead",
    "requested_depths", "gen_tokens", "repeats", "warmup_runs_requested",
    "prefix_reuse_enabled", "temperature", "reasoning_effort_sent",
    "max_context", "warmup", "depths", "decode_summary",
    "drift_check", "dispersion_alerts", "wddm_spill",
})

ALLOWED_DIAGNOSTICS_KEYS = frozenset({
    "source", "available", "unavailable_reason",
    "gpu_weights_gib", "gpu_resident_moe_layers", "total_moe_layers",
    "embd_device", "ple_device",
    "kv_cache_mode", "kv_mapped_gib", "kv_mapped_ctx", "kv_max_ctx", "kv_elastic_mode", "kv_estimated_ctx",
    "expert_cache_gpu_experts", "expert_cache_total_experts", "expert_cache_gib", "expert_cache_overlap",
    "host_pool_experts", "host_pool_total_experts", "host_pool_gib", "host_pool_tier",
    "host_pool_fallback_reason", "host_pool_requested_gib", "host_pool_backed_off_gib",
    "mtp_confidence", "mtp_chains", "mtp_shortened",
    "mtp_draft_vocab_fixed", "mtp_draft_vocab_fifo", "mtp_draft_vocab_total",
    "expert_cache_summary", "expert_traffic", "host_store_summary", "ple_stats",
    "cache_trace_summary", "spec_metrics", "wmma_probe", "gpu1",
})

GPU1_FIELDS = frozenset({"tile", "copy_path", "layers", "prompt_rows", "decode_rows", "bytes", "prefill", "decode"})
GPU1_LAYER_FIELDS = frozenset({"index", "experts", "bytes"})
GPU1_PHASE_FIELDS = frozenset({"rows", "tiles", "bytes", "input_ms", "output_ms", "compute_ms", "wait_ms"})

ALLOWED_AVAILABILITY_KEYS = frozenset({
    "gpu_telemetry", "pcie_link", "pcie_transfers", "driver_info",
    "gguf_metadata", "expert_cache_per_request", "expert_cache_aggregate",
    "speculative_decoding", "prefix_reuse", "wddm_shared_memory",
})


# ------------------------------------------------------------------------------------------------ sanitization helpers
def safe_basename(value: str | Path | None) -> str | None:
    """Return strictly the final filename component, stripping Unix and Windows directory paths."""
    if value is None:
        return None
    raw = str(value).strip()
    if not raw:
        return None
    # Split on both / and \ so Windows paths on Linux and vice versa never leak directories.
    parts = [p for p in re.split(r"[\\/]+", raw) if p]
    if not parts:
        return None
    name = parts[-1]
    # Strip any Windows drive prefix like "C:" if malformed.
    if re.fullmatch(r"[A-Za-z]:", name):
        return None
    return name[:160]


def clean_float(value: Any, digits: int = 3) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if not math.isfinite(f):
        return None
    return round(f, digits)


def clean_int(value: Any) -> int | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    return None


_RE_WIN_PATH = re.compile(r"[A-Za-z]:\\[^\s\"'`]+")
_RE_UNIX_HOME = re.compile(r"/(?:home|Users|root)/[^\s\"'`]+")
_RE_SECRET_TOKEN = re.compile(r"(?:Bearer\s+\S+|sk-[A-Za-z0-9_-]{8,}|gh[pousr]_[A-Za-z0-9_]{8,})", re.IGNORECASE)


def sanitize_text(value: Any, max_len: int = 160) -> str | None:
    """Scrub accidental filesystem paths or bearer/API tokens from metadata strings."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    text = _RE_SECRET_TOKEN.sub("<redacted>", text)
    text = _RE_WIN_PATH.sub(lambda m: safe_basename(m.group(0)) or "<path>", text)
    text = _RE_UNIX_HOME.sub(lambda m: safe_basename(m.group(0)) or "<path>", text)
    return text[:max_len]


def _allow_dict(src: dict[str, Any] | None, allowed: frozenset[str]) -> dict[str, Any]:
    if not isinstance(src, dict):
        return {}
    return {k: src[k] for k in src if k in allowed}


def classify_target_url(url: str | None) -> str | None:
    """Classify URL without recording hostnames, LAN IPs, ports, credentials, or query strings."""
    if not url:
        return None
    parsed = urllib.parse.urlsplit(url)
    host = (parsed.hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return "loopback_http" if parsed.scheme == "http" else f"loopback_{parsed.scheme or 'unknown'}"
    return "remote_http" if parsed.scheme == "http" else f"remote_{parsed.scheme or 'unknown'}"


def parse_depths(text: str | None) -> list[int]:
    """Parse depth list such as '1k,8k,32k,64k,128k,256k' or '1024,8192' into positive ints."""
    if text is None or not text.strip():
        return list(DEFAULT_DEPTHS)
    out: list[int] = []
    for raw in text.split(","):
        item = raw.strip().lower()
        if not item:
            continue
        if item.endswith("k") and item[:-1].isdigit():
            val = int(item[:-1]) * 1024
        elif item.isdigit():
            val = int(item)
        else:
            raise ValueError(f"invalid depth {raw!r}: use positive integers or values like 1k,8k,32k,64k,128k,256k")
        if val < MIN_PROMPT_TOKENS:
            raise ValueError(f"depth {raw!r} must be at least {MIN_PROMPT_TOKENS} tokens")
        if val not in out:
            out.append(val)
    if not out:
        raise ValueError("at least one depth is required")
    return out


def format_depth_label(depth: int) -> str:
    if depth % 1024 == 0:
        return f"{depth // 1024}K"
    return str(depth)


# ------------------------------------------------------------------------------------------------ deterministic prompts
_SUBSYSTEMS = (
    "scheduler", "allocator", "router", "dispatcher", "indexer", "prefetcher",
    "serializer", "compactor", "validator", "balancer", "checkpoint", "collector",
    "tokenizer", "quantizer", "aggregator", "controller", "pipeline", "transport",
    "registry", "monitor", "journal", "planner", "verifier", "archive",
)
_METRICS = (
    "latency_ms", "queue_depth", "hit_ratio", "batch_width", "slot_count",
    "page_faults", "transfer_mib", "window_size", "stride_bytes", "active_lanes",
    "cache_epochs", "flush_cycles", "retry_budget", "ring_offset", "block_index",
    "shard_weight", "sync_barrier", "stream_index", "tile_height", "warp_groups",
)
_ACTIONS = (
    "rebalances", "evicts", "pins", "prefetches", "verifies", "compacts",
    "partitions", "streams", "commits", "restores", "schedules", "measures",
    "aligns", "merges", "trims", "batches", "indexes", "stages",
)
_MODES = (
    "elastic", "staged", "pinned", "chunked", "windowed", "compact",
    "tiered", "sparse", "fused", "strict", "adaptive", "buffered",
)
_UNITS = ("KiB", "MiB", "GiB", "us", "ms", "slots", "pages", "tiles", "blocks", "lanes")

_CODE_DOMAINS = (
    "cache", "router", "queue", "pager", "codec", "index",
    "batch", "token", "frame", "lease", "ring", "table",
)
_CODE_VERBS = (
    "resolve", "compact", "evict", "schedule", "verify", "encode",
    "decode", "merge", "partition", "rebalance", "acquire", "flush",
)
_CODE_ERRORS = (
    "invalid_bounds", "capacity_exhausted", "stale_epoch", "checksum_mismatch",
    "slot_locked", "overflow_guard", "empty_window", "alignment_error",
)


class DoctorPromptGenerator:
    """Deterministic, public-vocabulary technical prompt builder up to 256K+ tokens.

    Supports both the default technical prose corpus (`profile="standard"`) and a
    synthetic coding + repeated-edit workload (`profile="coding"`). Each numbered
    block is generated from a fixed seed so consecutive segments stay distinct
    (avoiding trivial single-token repetition that skews suffix drafters and
    MoE routers) while remaining 100% reproducible without bundled multi-MB files.
    """

    def __init__(self, seed: int = CORPUS_SEED, tokenizer: Any = None, template: Any = None,
                 *, profile: str = "standard"):
        if profile not in ("standard", "coding"):
            raise ValueError(f"unsupported prompt profile {profile!r}")
        self.profile = profile
        self.corpus_id = CODING_CORPUS_ID if profile == "coding" else CORPUS_ID
        self.seed = seed
        self.tokenizer = tokenizer
        self.template = template
        self.chars_per_token = 3.5 if profile == "coding" else 3.8
        self.template_overhead = 24
        self._blocks: list[str] = []

    def _standard_block(self, i: int) -> str:
        rng = random.Random(self.seed ^ ((i + 1) * 0x9E3779B1))
        sub_a = _SUBSYSTEMS[rng.randrange(len(_SUBSYSTEMS))]
        sub_b = _SUBSYSTEMS[rng.randrange(len(_SUBSYSTEMS))]
        act_a = _ACTIONS[rng.randrange(len(_ACTIONS))]
        act_b = _ACTIONS[rng.randrange(len(_ACTIONS))]
        mode = _MODES[rng.randrange(len(_MODES))]
        m1 = _METRICS[rng.randrange(len(_METRICS))]
        m2 = _METRICS[rng.randrange(len(_METRICS))]
        u1 = _UNITS[rng.randrange(len(_UNITS))]
        u2 = _UNITS[rng.randrange(len(_UNITS))]
        v1 = rng.randint(12, 9980)
        v2 = rng.randint(100, 65500)
        v3 = rng.randint(1, 512)
        code_id = f"sec_{i:05d}_{rng.randint(100, 999)}"
        return (
            f"Section {i:05d} ({code_id}): The {mode} {sub_a} {act_a} entries from {sub_b} "
            f"when {m1}={v1} {u1} and {m2}={v2} {u2} across {v3} active segments. "
            f"During steady execution, worker {sub_b} {act_b} pending descriptors, updates "
            f"checkpoint {i % 97:02d}, and records delta={rng.randint(10, 999)} before advancing.\n"
        )

    def _coding_block(self, i: int) -> str:
        rng = random.Random(self.seed ^ ((i + 1) * 0x9E3779B1))
        dom = _CODE_DOMAINS[rng.randrange(len(_CODE_DOMAINS))]
        verb = _CODE_VERBS[rng.randrange(len(_CODE_VERBS))]
        err = _CODE_ERRORS[rng.randrange(len(_CODE_ERRORS))]
        limit = rng.randint(64, 4096)
        stride = rng.choice((8, 16, 32, 64, 128))
        weight = rng.randint(1, 19)
        cls_name = f"{dom.capitalize()}Stage{i:04d}"
        fn_name = f"{verb}_{dom}_{i:04d}"
        return (
            f"# File: src/{dom}/mod_{i:05d}.py\n"
            f"class {cls_name}:\n"
            f"    LIMIT = {limit}\n"
            f"    STRIDE = {stride}\n"
            f"    def __init__(self, cap: int = {limit}) -> None:\n"
            f"        self.cap = cap\n"
            f"        self.items: list[int] = []\n"
            f"    def {fn_name}(self, values: list[int], epoch: int) -> dict[str, int]:\n"
            f"        if epoch < 0 or len(values) > self.cap:\n"
            f"            return {{\"ok\": 0, \"code\": {weight}, \"err\": \"{err}\"}}\n"
            f"        total = sum((v * {weight} + epoch) % self.STRIDE for v in values)\n"
            f"        self.items.append(total)\n"
            f"        return {{\"ok\": 1, \"total\": total, \"count\": len(self.items)}}\n\n"
        )

    def _block(self, idx: int) -> str:
        while len(self._blocks) <= idx:
            i = len(self._blocks)
            text = self._coding_block(i) if self.profile == "coding" else self._standard_block(i)
            self._blocks.append(text)
        return self._blocks[idx]

    def _render_token_count(self, content: str, reasoning_effort: str | None = None) -> int | None:
        if self.tokenizer is None:
            return None
        messages = [{"role": "user", "content": content}]
        if self.template is not None:
            kwargs: dict[str, Any] = {}
            if reasoning_effort in ("none", "off"):
                kwargs["enable_thinking"] = False
            elif reasoning_effort and reasoning_effort != "server-default":
                kwargs["reasoning_effort"] = reasoning_effort
            rendered = self.template.render(messages, **kwargs)
            return len(self.tokenizer.encode(rendered, parse_special=True))
        return len(self.tokenizer.encode(content))

    def _assemble(self, header: str, n_blocks: int, footer: str, block_offset: int = 0) -> str:
        if n_blocks <= 0:
            return header + footer
        body = "".join(self._block(block_offset + i) for i in range(n_blocks))
        return header + body + footer

    def build_prompt(self, target_tokens: int, *, tag: str, block_offset: int = 0,
                     reasoning_effort: str | None = None, max_tokens_cap: int | None = None) -> str:
        if self.profile == "coding":
            header = (
                f"[Tintero Doctor Benchmark | {self.corpus_id} | tag={tag}]\n"
                "Synthetic repository snapshot follows.\n\n"
            )
            footer = (
                "\nEnd of repository snapshot. Produce a unified diff refactoring the final module above "
                "to validate negative inputs, preserve deterministic checksums, and add a focused unit test.\n"
            )
        else:
            header = (
                f"[Tintero Doctor Benchmark | {self.corpus_id} | tag={tag}]\n"
                "Technical system trace follows.\n"
            )
            footer = (
                "\nEnd of trace. Continue with a numbered technical checklist of 250 concise items "
                "starting at Item 1, covering scheduling, memory pools, cache eviction, and verification.\n"
            )
        cap = max_tokens_cap if max_tokens_cap is not None else target_tokens

        if self.tokenizer is not None:
            base_tokens = self._render_token_count(header + footer, reasoning_effort) or 0
            if base_tokens >= cap:
                return header + footer
            # Estimate block token size from block 0 and binary-search exact block count.
            sample_tokens = (self._render_token_count(header + self._block(block_offset) + footer,
                                                      reasoning_effort) or (base_tokens + 60)) - base_tokens
            per_block = max(1, sample_tokens)
            est = max(1, int((target_tokens - base_tokens) / per_block))
            lo, hi = 0, max(2, int(est * 1.4) + 4)
            # Ensure upper bound reaches at least target_tokens.
            while (self._render_token_count(self._assemble(header, hi, footer, block_offset),
                                            reasoning_effort) or 0) < target_tokens:
                lo = hi
                hi *= 2
                if hi > 100000:
                    break
            best_n = lo
            while lo <= hi:
                mid = (lo + hi) // 2
                toks = self._render_token_count(self._assemble(header, mid, footer, block_offset),
                                                reasoning_effort) or 0
                if toks <= cap and toks <= target_tokens:
                    best_n = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            base_body = "".join(self._block(block_offset + i) for i in range(best_n))
            # Refine with a word-level prefix of the next block so small targets or byte tokenizers stay tight.
            next_words = self._block(block_offset + best_n).split(" ")
            w_lo, w_hi, best_w = 0, len(next_words) - 1, 0
            while w_lo <= w_hi:
                w_mid = (w_lo + w_hi) // 2
                cand = header + base_body + (" ".join(next_words[:w_mid]) + "\n" if w_mid else "") + footer
                toks = self._render_token_count(cand, reasoning_effort) or 0
                if toks <= cap and toks <= target_tokens:
                    best_w = w_mid
                    w_lo = w_mid + 1
                else:
                    w_hi = w_mid - 1
            tail = (" ".join(next_words[:best_w]) + "\n") if best_w else ""
            return header + base_body + tail + footer

        # Character-calibrated mode (no local tokenizer).
        avail_tokens = max(16, target_tokens - self.template_overhead)
        target_chars = int(avail_tokens * self.chars_per_token)
        fixed_chars = len(header) + len(footer)
        if target_chars <= fixed_chars:
            return header + footer
        body_chars_needed = target_chars - fixed_chars
        chunks: list[str] = []
        total = 0
        idx = block_offset
        while total < body_chars_needed:
            blk = self._block(idx)
            if total + len(blk) > body_chars_needed and chunks:
                break
            chunks.append(blk)
            total += len(blk)
            idx += 1
        return header + "".join(chunks) + footer

    def build_prefix_followup(self, cold_prompt: str, suffix_tokens: int = DEFAULT_PREFIX_SUFFIX_TOKENS,
                              tag: str = "reuse", edit_turn: int = 1) -> str:
        """Append a deterministic short suffix to cold_prompt so the entire cold_prompt is a prefix."""
        if self.profile == "coding":
            edit_focus = (
                "tighten capacity guard checks and emit a minimal unified diff without rewriting unchanged methods",
                "add an idempotent reset helper, preserve existing return keys, and extend the unit test assertions",
                "extract the stride accumulation loop into a helper method and update the diff and regression checks",
            )[(max(1, edit_turn) - 1) % 3]
            extra_lines = [
                f"\n[Edit Pass {edit_turn} | {tag}] Apply the next incremental edit against the preceding code snapshot:",
                f"Task: {edit_focus}.",
                "Return only the updated unified diff and test snippet with exact symbol names from the snapshot.",
            ]
            suffix = "\n".join(extra_lines) + "\n"
            want_chars = max(len(suffix), int(suffix_tokens * self.chars_per_token))
            i = 0
            while len(suffix) < want_chars:
                suffix += f"# Edit constraint {edit_turn}.{i + 1}: keep diff hunks minimal and deterministic (rule E{edit_turn}{i + 10}).\n"
                i += 1
            return cold_prompt + suffix

        extra_lines = [
            f"\n[Follow-up | {tag}] Now continue from the preceding trace without repeating it.",
            "List 250 distinct numbered engineering checks starting at Check 1 covering PCIe bandwidth,",
            "KV cache paging, expert tier residency, speculative acceptance, and warmup stability.",
        ]
        suffix = "\n".join(extra_lines) + "\n"
        # Pad lightly if a larger suffix delta was requested.
        want_chars = max(len(suffix), int(suffix_tokens * self.chars_per_token))
        i = 0
        while len(suffix) < want_chars:
            suffix += f"Constraint {i + 1}: keep each line concise and deterministic (code C{i + 101}).\n"
            i += 1
        return cold_prompt + suffix

    def update_calibration(self, prompt_text: str, actual_prompt_tokens: int) -> None:
        """Calibrate chars_per_token from observed server prompt_tokens."""
        if actual_prompt_tokens <= self.template_overhead + 16:
            return
        body_tokens = actual_prompt_tokens - self.template_overhead
        ratio = len(prompt_text) / float(body_tokens)
        if 1.0 <= ratio <= 12.0:
            self.chars_per_token = round(ratio, 4)


# ------------------------------------------------------------------------------------------------ context planning
def plan_depths(requested_depths: list[int], max_context: int | None, gen_tokens: int,
                *, run_prefix_reuse: bool = True, exact_tokenizer: bool = False,
                prefix_suffix_tokens: int = DEFAULT_PREFIX_SUFFIX_TOKENS,
                reuse_turns: int = 1) -> list[dict[str, Any]]:
    """Plan benchmark depths strictly respecting max_context and reserving room for output tokens."""
    plans: list[dict[str, Any]] = []
    for depth in requested_depths:
        if max_context is None or max_context <= 0:
            plans.append({
                "nominal_depth": depth,
                "status": "skipped",
                "skip_reason": "unknown_max_context",
                "target_cold_prompt_tokens": None,
                "target_reuse_prompt_tokens": None,
                "output_reserve_tokens": gen_tokens,
                "clamped_for_output_reserve": False,
            })
            continue
        if depth > max_context:
            plans.append({
                "nominal_depth": depth,
                "status": "skipped",
                "skip_reason": "depth_exceeds_max_context",
                "target_cold_prompt_tokens": None,
                "target_reuse_prompt_tokens": None,
                "output_reserve_tokens": gen_tokens,
                "clamped_for_output_reserve": False,
            })
            continue

        margin = 32 if exact_tokenizer else min(2048, max(64, int(0.02 * depth)))
        max_total_prompt = max_context - gen_tokens - margin
        suffix_reserve = prefix_suffix_tokens * max(1, reuse_turns) if run_prefix_reuse else 0
        max_cold_prompt = max_total_prompt - suffix_reserve

        if max_cold_prompt < MIN_PROMPT_TOKENS:
            plans.append({
                "nominal_depth": depth,
                "status": "skipped",
                "skip_reason": "insufficient_context_for_output_reserve",
                "target_cold_prompt_tokens": None,
                "target_reuse_prompt_tokens": None,
                "output_reserve_tokens": gen_tokens,
                "clamped_for_output_reserve": False,
            })
            continue

        cold_target = min(depth, max_cold_prompt)
        clamped = cold_target < depth
        reuse_target = min(cold_target + suffix_reserve, max_total_prompt) if run_prefix_reuse else None
        plans.append({
            "nominal_depth": depth,
            "status": "planned",
            "skip_reason": None,
            "target_cold_prompt_tokens": cold_target,
            "target_reuse_prompt_tokens": reuse_target,
            "output_reserve_tokens": gen_tokens,
            "clamped_for_output_reserve": clamped,
        })
    return plans


# ------------------------------------------------------------------------------------------------ hardware & build probes
def _windows_memory_fallback() -> tuple[float | None, float | None, float | None, float | None, float | None]:
    """(ram_total, ram_used, ram_avail, commit_total, commit_used) in GiB via GlobalMemoryStatusEx."""
    if os.name != "nt":
        return None, None, None, None, None
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
            ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
        ]

    m = MS()
    m.dwLength = ctypes.sizeof(MS)
    try:
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            gib = float(1 << 30)
            return (
                round(m.ullTotalPhys / gib, 2),
                round((m.ullTotalPhys - m.ullAvailPhys) / gib, 2),
                round(m.ullAvailPhys / gib, 2),
                round(m.ullTotalPageFile / gib, 2),
                round((m.ullTotalPageFile - m.ullAvailPageFile) / gib, 2),
            )
    except (OSError, AttributeError):
        pass
    return None, None, None, None, None


def _cgroup_mount(membership: str, mounts: str) -> tuple[PurePosixPath, PurePosixPath, bool]:
    """Map the v2 membership to the mount exposing the most ancestors."""
    def absolute(name: str) -> PurePosixPath:
        path = PurePosixPath(name)
        if path.anchor != "/" or ".." in path.parts or str(path) != name:
            raise ValueError("unresolved cgroup path")
        return path

    def unescape(name: str) -> str:
        return re.sub(r"\\(040|011|012|134)", lambda m: chr(int(m[1], 8)), name)

    (name,) = [line[3:] for line in membership.split("\n") if line.startswith("0::")]
    group = absolute(name)
    candidates = []
    for line in mounts.split("\n"):
        before, _, after = line.partition(" - ")
        if not after.startswith("cgroup2 "):
            continue
        _, _, _, root, target, *_ = before.split()
        root = absolute(unescape(root))
        if group.is_relative_to(root):
            candidates.append((len(root.parts), root, absolute(unescape(target))))
    _, root, mount = min(candidates)
    return mount / group.relative_to(root), mount, root != PurePosixPath("/")


def _read_cgroup_file(name: str) -> str:
    return Path(name).read_text(encoding="utf-8")


def _cgroup_limits(host: int | None, *, read=_read_cgroup_file) -> dict[str, Any]:
    """Read only visible v2 limits for this process. Never report names or error strings."""
    result = dict(status="unsupported", host_available_bytes=host, max_headroom_bytes=None,
                  high_headroom_bytes=None, available_bytes=None)
    if sys.platform != "linux":
        return result
    result["status"] = "unavailable"
    try:
        group, mount, partial = _cgroup_mount(read("/proc/self/cgroup"), read("/proc/self/mountinfo"))
    except (OSError, ValueError):
        return result

    def counter(path, *, limit=False):
        value = read(str(path)).strip()
        if limit and value == "max":
            return None
        if not re.fullmatch(r"[0-9]{1,20}", value) or int(value) >= (1 << 64):
            raise ValueError("invalid memory counter")
        return int(value)

    hard, high = [], []
    seen = False
    while True:
        try:
            # A subtree or namespace mount can expose a non-root cgroup at its top.
            try:
                maximum = counter(group / "memory.max", limit=True)
            except FileNotFoundError:
                # The hierarchy root has no memory.max file.
                if group == mount and not partial:
                    if "memory" in read(str(group / "cgroup.controllers")).split():
                        seen = True
                        break
                raise
            if group == mount:
                partial = True
            # A parent's current includes siblings. Never subtract the leaf's
            # usage from a parent's limit, or treat memory.high as a hard cap.
            current = counter(group / "memory.current")
            if maximum is not None:
                hard.append(max(0, maximum - current))
            seen = True
            threshold = counter(group / "memory.high", limit=True)
            if threshold is not None:
                high.append(max(0, threshold - current))
        except (OSError, ValueError):
            partial = True
        if group == mount:
            break
        group = group.parent

    if seen:
        result["status"] = "partial" if partial else ("limited" if hard else "no_visible_limit")
        result["max_headroom_bytes"] = min(hard, default=None)
        result["high_headroom_bytes"] = min(high, default=None)
        if host is not None and (hard or not partial):
            result["available_bytes"] = min([host, *hard])
    return result


def probe_memory(*, memory_limits: bool = False) -> dict[str, Any]:
    def report(values, available):
        if memory_limits:
            values["cgroup_v2"] = _cgroup_limits(available)
        return _allow_dict(values, ALLOWED_MEMORY_KEYS)

    gib = float(1 << 30)
    try:
        import psutil
        vm = psutil.virtual_memory()
        try:
            sm = psutil.swap_memory()
            swap_total = round(sm.total / gib, 2)
            swap_used = round(sm.used / gib, 2)
        except (OSError, RuntimeError):
            swap_total = swap_used = None
        return report({
            "ram_total_gib": round(vm.total / gib, 2),
            "ram_used_gib": round((vm.total - vm.available) / gib, 2),
            "ram_available_gib": round(vm.available / gib, 2),
            "pagefile_or_swap_total_gib": swap_total,
            "pagefile_or_swap_used_gib": swap_used,
            "psutil_available": True,
        }, vm.available)
    except ImportError:
        pass

    if os.name == "nt":
        rt, ru, ra, pt, pu = _windows_memory_fallback()
        return report({
            "ram_total_gib": rt, "ram_used_gib": ru, "ram_available_gib": ra,
            "pagefile_or_swap_total_gib": pt, "pagefile_or_swap_used_gib": pu,
            "psutil_available": False,
        }, None)

    used, total = T._CpuRamFallback.ram()
    swap_total = swap_used = None
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            info = dict(line.split(":", 1) for line in fh if ":" in line)
        if "SwapTotal" in info and "SwapFree" in info:
            st = int(info["SwapTotal"].split()[0]) * 1024
            sf = int(info["SwapFree"].split()[0]) * 1024
            swap_total = round(st / gib, 2)
            swap_used = round((st - sf) / gib, 2)
    except (OSError, ValueError, KeyError):
        pass
    available = total - used if total is not None and used is not None else None
    return report({
        "ram_total_gib": round(total / gib, 2) if total is not None else None,
        "ram_used_gib": round(used / gib, 2) if used is not None else None,
        "ram_available_gib": round(available / gib, 2) if available is not None else None,
        "pagefile_or_swap_total_gib": swap_total,
        "pagefile_or_swap_used_gib": swap_used,
        "psutil_available": False,
    }, available)


def _clean_arch(val: Any) -> str | None:
    if not isinstance(val, str):
        return None
    s = val.strip()
    return s if re.fullmatch(r"\d+\.\d+", s) else None


def _nvidia_smi_probe() -> tuple[str | None, list[dict[str, Any]]]:
    """Probe NVIDIA GPU, driver and optional compute capability using nvidia-smi."""
    fields = (
        "index,name,driver_version,memory.total,memory.used,memory.free,"
        "utilization.gpu,temperature.gpu,power.draw,power.limit,"
        "pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
    )
    kw = {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)} if os.name == "nt" else {}

    def query(columns: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["nvidia-smi", f"--query-gpu={columns}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=6, **kw,
        )

    try:
        res = query(f"{fields},compute_cap")
        if res.returncode != 0:
            # Older nvidia-smi versions can reject the entire query for an
            # unknown field. Preserve the previously available GPU fields.
            res = query(fields)
    except (OSError, subprocess.SubprocessError):
        return None, []
    if res.returncode != 0 or not res.stdout.strip():
        return None, []

    def num(s: str) -> float | None:
        s = s.strip()
        if not s or s.lower() in ("n/a", "[n/a]", "[not supported]", "not supported"):
            return None
        try:
            return float(s)
        except ValueError:
            return None

    driver = None
    gpus: list[dict[str, Any]] = []
    for row in csv.reader(res.stdout.splitlines(), skipinitialspace=True):
        cols = [c.strip() for c in row]
        if len(cols) < 14:
            continue
        if driver is None and cols[2] and cols[2].lower() not in ("n/a", "[n/a]"):
            driver = cols[2]
        idx = clean_int(num(cols[0]))
        cap = cols[14] if len(cols) > 14 else ""
        gpus.append(_allow_dict({
            "index": idx if idx is not None else len(gpus),
            "name": cols[1] or None,
            "vendor": "nvidia",
            "arch": _clean_arch(cap),
            "vram_total_mib": clean_float(num(cols[3]), 1),
            "vram_used_mib": clean_float(num(cols[4]), 1),
            "vram_free_mib": clean_float(num(cols[5]), 1),
            "shared_used_mib": None,
            "util_pct": clean_float(num(cols[6]), 1),
            "temp_c": clean_float(num(cols[7]), 1),
            "power_w": clean_float(num(cols[8]), 1),
            "power_limit_w": clean_float(num(cols[9]), 1),
            "pcie_gen_current": clean_int(num(cols[10])),
            "pcie_gen_max": clean_int(num(cols[11])),
            "pcie_own_gen": None,
            "pcie_width_current": clean_int(num(cols[12])),
            "pcie_width_max": clean_int(num(cols[13])),
            "pcie_path": None,
            "pcie_rx_mb_s": None,
            "pcie_tx_mb_s": None,
        }, ALLOWED_GPU_KEYS))
    return driver, gpus


def _amdgpu_driver_version() -> str | None:
    if sys.platform != "linux":
        return None
    for path in ("/sys/module/amdgpu/version", "/opt/rocm/.info/version"):
        try:
            text = Path(path).read_text(encoding="utf-8", errors="replace").strip()
            if text:
                return text.splitlines()[0][:64]
        except OSError:
            continue
    return None


def _pcie_warnings(gpus: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    for g in gpus:
        idx = g.get("index", 0)
        gmax = g.get("pcie_gen_max")
        gcur = g.get("pcie_gen_current")
        wmax = g.get("pcie_width_max")
        wcur = g.get("pcie_width_current")
        own = g.get("pcie_own_gen")
        if wmax is not None and wcur is not None and wcur < wmax:
            notes.append(f"GPU {idx}: PCIe link width is x{wcur} (card max x{wmax}).")
        if own is not None and gmax is not None and gmax < own:
            notes.append(f"GPU {idx}: upstream PCIe path caps link at Gen{gmax} (card hop Gen{own}).")
        elif gmax is not None and gcur is not None and gcur < gmax:
            notes.append(
                f"GPU {idx}: idle PCIe link reported Gen{gcur} (max Gen{gmax}); verify under-load PCIe readings."
            )
    return notes


def _read_win_shared_once(
    cards: list[dict[str, Any]],
    win_shared_reader: T.WinSharedMemory | None = None,
) -> dict[int, int | None]:
    """Read one snapshot of Windows WDDM shared GPU memory bytes per GPU index (empty on Linux/macOS)."""
    if win_shared_reader is not None:
        return win_shared_reader.read_all() if win_shared_reader.ok() else {}
    if not T.WINDOWS or not cards:
        return {}
    reader = T.WinSharedMemory(cards)
    try:
        return reader.read_all() if reader.ok() else {}
    finally:
        reader.close()


def probe_hardware(nvml_reader: T._Reader | None = None,
                   server_metrics: dict[str, Any] | None = None,
                   allow_nvidia_smi: bool = True, *, memory_limits: bool = False,
                   win_shared_reader: T.WinSharedMemory | None = None) -> dict[str, Any]:
    """Probe CPU, RAM/swap, drivers, and GPUs safely via serve/telemetry.py."""
    try:
        import psutil
        phys_cores = psutil.cpu_count(logical=False)
    except ImportError:
        phys_cores = None

    cpu = _allow_dict({
        "name": T._cpu_name(),
        "physical_cores": phys_cores,
        "logical_threads": os.cpu_count(),
    }, ALLOWED_CPU_KEYS)
    memory = probe_memory(memory_limits=memory_limits)

    gpus: list[dict[str, Any]] = []
    nvidia_driver = None
    cuda_driver = None
    amd_driver = None
    probe_source = "none"
    nvml_skipped: list[str] = []

    own_reader = nvml_reader is None
    reader = nvml_reader or T._Reader(quiet=True)
    reader.quiet = True
    try:
        rep = reader.call({"op": "probe"})
        nvml_skipped = sorted(reader.skip)
    finally:
        if own_reader:
            reader._stop()

    mib = float(1 << 20)
    if rep and rep.get("ok") and rep.get("gpus"):
        probe_source = "nvml"
        nvidia_driver = rep.get("driver_version")
        cuda_driver = rep.get("cuda_driver_version")
        ok_gpus = [g for g in (rep.get("gpus") or []) if isinstance(g, dict) and g.get("ok")]
        shared_map = _read_win_shared_once(
            [{"index": clean_int(g.get("index")), "vendor": "nvidia", "pci": g.get("pci"), "name": g.get("name")}
             for g in ok_gpus],
            win_shared_reader=win_shared_reader,
        )
        for g in ok_gpus:
            v = g.get("values") or {}
            idx = clean_int(g.get("index"))
            total_b = v.get("mem_total")
            used_b = v.get("mem_used")
            free_b = (total_b - used_b) if (total_b is not None and used_b is not None) else None
            shared_b = shared_map.get(idx) if idx is not None else None
            gpus.append(_allow_dict({
                "index": idx,
                "name": g.get("name"),
                "vendor": "nvidia",
                "arch": _clean_arch(g.get("arch")),
                "vram_total_mib": clean_float(total_b / mib, 1) if total_b is not None else None,
                "vram_used_mib": clean_float(used_b / mib, 1) if used_b is not None else None,
                "vram_free_mib": clean_float(free_b / mib, 1) if free_b is not None else None,
                "shared_used_mib": clean_float(shared_b / mib, 1) if shared_b is not None else None,
                "util_pct": clean_float(v.get("util"), 1),
                "temp_c": clean_float(v.get("temp"), 1),
                "power_w": clean_float(v.get("power"), 1),
                "power_limit_w": clean_float(v.get("power_limit"), 1),
                "pcie_gen_current": clean_int(v.get("pcie_gen")),
                "pcie_gen_max": clean_int(v.get("pcie_gen_max")),
                "pcie_own_gen": None,
                "pcie_width_current": clean_int(v.get("pcie_width")),
                "pcie_width_max": clean_int(v.get("pcie_width_max")),
                "pcie_path": None,
                "pcie_rx_mb_s": clean_float(v.get("pcie_rx_mb"), 2),
                "pcie_tx_mb_s": clean_float(v.get("pcie_tx_mb"), 2),
            }, ALLOWED_GPU_KEYS))
        if allow_nvidia_smi and (nvidia_driver is None or any(g.get("arch") is None for g in gpus)):
            # Fall back to nvidia-smi if driver version or compute capability was
            # unavailable via NVML (e.g. older driver/NVML call skipped).
            smi_drv, smi_gpus = _nvidia_smi_probe()
            if nvidia_driver is None and smi_drv:
                nvidia_driver = smi_drv
            arch_by_index = {g.get("index"): g.get("arch") for g in smi_gpus}
            for g in gpus:
                if g.get("arch") is None:
                    g["arch"] = arch_by_index.get(g.get("index"))
    else:
        smi_drv, smi_gpus = _nvidia_smi_probe() if allow_nvidia_smi else (None, [])
        if smi_gpus:
            probe_source = "nvidia_smi"
            nvidia_driver = smi_drv
            shared_map = _read_win_shared_once(
                [{"index": g.get("index"), "vendor": "nvidia", "name": g.get("name")} for g in smi_gpus],
                win_shared_reader=win_shared_reader,
            )
            for g in smi_gpus:
                shared_b = shared_map.get(g.get("index"))
                if shared_b is not None:
                    g["shared_used_mib"] = clean_float(shared_b / mib, 1)
            gpus = smi_gpus
        else:
            # Try AMD cards (Linux amdgpu sysfs or Windows DXGI + PDH)
            for idx in range(8):
                card = T.amd_card(idx)
                if not card.ok():
                    break
                probe_source = "amd_sysfs" if sys.platform == "linux" else "windows_dxgi_pdh"
                v = card.read() or {}
                total_b = v.get("mem_total")
                used_b = v.get("mem_used")
                free_b = (total_b - used_b) if (total_b is not None and used_b is not None) else None
                shared_b = v.get("mem_shared")
                gpus.append(_allow_dict({
                    "index": idx,
                    "name": card.name(),
                    "vendor": "amd",
                    "arch": None,
                    "vram_total_mib": clean_float(total_b / mib, 1) if total_b is not None else None,
                    "vram_used_mib": clean_float(used_b / mib, 1) if used_b is not None else None,
                    "vram_free_mib": clean_float(free_b / mib, 1) if free_b is not None else None,
                    "shared_used_mib": clean_float(shared_b / mib, 1) if shared_b is not None else None,
                    "util_pct": clean_float(v.get("util"), 1),
                    "temp_c": clean_float(v.get("temp"), 1),
                    "power_w": clean_float(v.get("power"), 1),
                    "power_limit_w": clean_float(v.get("power_limit"), 1),
                    "pcie_gen_current": clean_int(v.get("pcie_gen")),
                    "pcie_gen_max": clean_int(v.get("pcie_gen_max")),
                    "pcie_own_gen": clean_int(v.get("pcie_own_gen")),
                    "pcie_width_current": clean_int(v.get("pcie_width")),
                    "pcie_width_max": None,
                    "pcie_path": v.get("pcie_path"),
                    "pcie_rx_mb_s": None,
                    "pcie_tx_mb_s": None,
                }, ALLOWED_GPU_KEYS))
                if hasattr(card, "close"):
                    card.close()
            if gpus:
                amd_driver = _amdgpu_driver_version()

    # Fallback to server /metrics hardware snapshot if local GPU probe found none.
    if not gpus and isinstance(server_metrics, dict):
        hw = server_metrics.get("hardware") or {}
        st = server_metrics.get("hardware_static") or {}
        if st.get("gpu_name") or hw.get("gpu_mem_total") is not None:
            probe_source = "server_metrics"
            total_b = hw.get("gpu_mem_total")
            used_b = hw.get("gpu_mem_used")
            free_b = (total_b - used_b) if (total_b is not None and used_b is not None) else None
            shared_b = hw.get("gpu_mem_shared")
            if shared_b is None and win_shared_reader is not None and win_shared_reader.ok():
                shared_b = win_shared_reader.read_all().get(0)
            name = st.get("gpu_name")
            vendor = "nvidia" if (name and "nvidia" in name.lower() or "rtx" in (name or "").lower()) else (
                "amd" if (name and ("amd" in name.lower() or "radeon" in name.lower())) else "unknown"
            )
            gpus.append(_allow_dict({
                "index": 0,
                "name": name,
                "vendor": vendor,
                "arch": None,
                "vram_total_mib": clean_float(total_b / mib, 1) if total_b is not None else None,
                "vram_used_mib": clean_float(used_b / mib, 1) if used_b is not None else None,
                "vram_free_mib": clean_float(free_b / mib, 1) if free_b is not None else None,
                "shared_used_mib": clean_float(shared_b / mib, 1) if shared_b is not None else None,
                "util_pct": clean_float(hw.get("gpu_util"), 1),
                "temp_c": clean_float(hw.get("gpu_temp"), 1),
                "power_w": clean_float(hw.get("gpu_power"), 1),
                "power_limit_w": clean_float(hw.get("gpu_power_limit"), 1),
                "pcie_gen_current": clean_int(hw.get("gpu_pcie_gen")),
                "pcie_gen_max": clean_int(hw.get("gpu_pcie_gen_max")),
                "pcie_own_gen": clean_int(hw.get("gpu_pcie_own_gen")),
                "pcie_width_current": clean_int(hw.get("gpu_pcie_width")),
                "pcie_width_max": clean_int(hw.get("gpu_pcie_width_max")),
                "pcie_path": hw.get("gpu_pcie_path"),
                "pcie_rx_mb_s": clean_float(hw.get("gpu_pcie_rx_mb"), 2),
                "pcie_tx_mb_s": clean_float(hw.get("gpu_pcie_tx_mb"), 2),
            }, ALLOWED_GPU_KEYS))

    drivers = _allow_dict({
        "nvidia_driver_version": nvidia_driver,
        "cuda_driver_version": cuda_driver,
        "amdgpu_driver_version": amd_driver,
        "probe_source": probe_source,
        "nvml_skipped_calls": nvml_skipped,
    }, ALLOWED_DRIVER_KEYS)

    return _allow_dict({
        "cpu": cpu,
        "memory": memory,
        "drivers": drivers,
        "gpus": gpus,
        "gpu_count": len(gpus),
        "pcie_warnings": _pcie_warnings(gpus),
    }, ALLOWED_HARDWARE_KEYS)


def _sha256_prefix(path: Path, max_bytes: int | None = None) -> str | None:
    try:
        h = hashlib.sha256()
        remaining = max_bytes
        with path.open("rb") as fh:
            while True:
                chunk_size = 1 << 20 if remaining is None else min(1 << 20, remaining)
                if chunk_size <= 0:
                    break
                data = fh.read(chunk_size)
                if not data:
                    break
                h.update(data)
                if remaining is not None:
                    remaining -= len(data)
        return h.hexdigest()[:16]
    except OSError:
        return None


_RE_SAFE_TOKEN = re.compile(r"^[A-Za-z0-9_.-]{1,48}$")


def _clean_token(value: str | None) -> str | None:
    if not value:
        return None
    val = str(value).strip()
    if _RE_SAFE_TOKEN.fullmatch(val):
        return val
    return None


def parse_wmma_probe_line(line: str, source: str = "binary_probe") -> dict[str, Any] | None:
    """Parse a structured `WMMA_PROBE key=value ...` line into strictly allowlisted fields."""
    text = line.strip()
    if not text.startswith("WMMA_PROBE "):
        return None
    kv: dict[str, str] = {}
    for part in text.split()[1:]:
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        kv[k] = v
    status = kv.get("status")
    if status not in ("pass", "fail", "skip"):
        return None
    out: dict[str, Any] = {
        "status": status,
        "backend": _clean_token(kv.get("backend")),
        "arch": _clean_token(kv.get("arch")),
        "reason": _clean_token(kv.get("reason")),
        "source": source,
    }
    for op in ("f16", "iu8"):
        frac = kv.get(op, "")
        if "/" in frac:
            p_str, t_str = frac.split("/", 1)
            if p_str.isdigit() and t_str.isdigit():
                out[f"{op}_passed"] = int(p_str)
                out[f"{op}_total"] = int(t_str)
    if "elapsed_ms" in kv:
        try:
            out["elapsed_ms"] = clean_float(float(kv["elapsed_ms"]), 3)
        except ValueError:
            pass
    return _allow_dict(out, ALLOWED_WMMA_PROBE_KEYS)


def probe_wmma(exe_path: Path | None, timeout: float = 5.0) -> dict[str, Any]:
    """Invoke `tintero --wmma-probe` (no model weights loaded) and return allowlisted fields."""
    if exe_path is None or not exe_path.is_file():
        return _allow_dict({
            "status": "unavailable",
            "reason": "engine_binary_not_found",
            "source": "binary_probe",
        }, ALLOWED_WMMA_PROBE_KEYS)
    try:
        res = subprocess.run(
            [str(exe_path), "--wmma-probe"],
            capture_output=True, text=True, timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return _allow_dict({
            "status": "unavailable",
            "reason": "probe_timeout",
            "source": "binary_probe",
        }, ALLOWED_WMMA_PROBE_KEYS)
    except OSError:
        return _allow_dict({
            "status": "unavailable",
            "reason": "probe_exec_failed",
            "source": "binary_probe",
        }, ALLOWED_WMMA_PROBE_KEYS)
    for line in (res.stdout or "").splitlines():
        parsed = parse_wmma_probe_line(line, source="binary_probe")
        if parsed is not None:
            return parsed
    return _allow_dict({
        "status": "unavailable",
        "reason": "unsupported_by_binary",
        "source": "binary_probe",
    }, ALLOWED_WMMA_PROBE_KEYS)


def probe_build(root: Path = ROOT, config: dict[str, Any] | None = None,
                server_metrics: dict[str, Any] | None = None,
                server_health: dict[str, Any] | None = None,
                server_props: dict[str, Any] | None = None,
                run_wmma_probe: bool = True) -> dict[str, Any]:
    """Identify Tintero version, git revision (if checkout), engine binary hash, and bundled CUDA DLLs."""
    version = None
    try:
        version = (root / "VERSION").read_text(encoding="utf-8").strip() or None
    except OSError:
        version = MAYA_VERSION
    if not version and isinstance(server_health, dict):
        version = server_health.get("version")
    if not version and isinstance(server_metrics, dict):
        engine = server_metrics.get("engine") or {}
        version = engine.get("tintero_version") or engine.get("maya_version")   # (maya_version: older servers)

    git_commit = None
    git_dirty = None
    package_type = "release_archive"
    if (root / ".git").exists():
        package_type = "git_checkout"
        try:
            rev = subprocess.run(["git", "-C", str(root), "rev-parse", "--short=12", "HEAD"],
                                 capture_output=True, text=True, timeout=3)
            if rev.returncode == 0 and rev.stdout.strip():
                git_commit = rev.stdout.strip()
            st = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=3)
            if st.returncode == 0:
                git_dirty = bool(st.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass

    candidates: list[Path] = []
    if isinstance(config, dict) and config.get("exe"):
        base = Path(config.get("cwd") or root)
        exe_p = base / str(config["exe"])
        candidates.append(exe_p)
        if not exe_p.suffix:
            candidates.append(exe_p.with_suffix(".exe"))
    candidates.extend([
        root / "build" / "tintero.exe",
        root / "build" / "tintero",
        root / "build-ik2" / "tintero",
        root / "build-metal" / "tintero",
    ])
    exe_path = next((p for p in candidates if p.is_file()), None)

    build_json_version = None
    cuda_dlls: list[str] = []
    if exe_path is not None:
        try:
            bj = json.loads((exe_path.parent / "BUILD.json").read_text(encoding="utf-8"))
            if isinstance(bj, dict) and bj.get("version"):
                build_json_version = str(bj["version"])
        except (OSError, ValueError):
            pass
        for pat in ("cudart64_*.dll", "cublas64_*.dll", "cublasLt64_*.dll"):
            for dll in sorted(exe_path.parent.glob(pat)):
                cuda_dlls.append(dll.name)

    eng = (server_metrics or {}).get("engine") or {}
    wmma = probe_wmma(exe_path) if run_wmma_probe else None
    return _allow_dict({
        "tintero_version": str(version) if version else None,
        "package_type": package_type,
        "git_commit": git_commit,
        "git_dirty": git_dirty,
        "engine_binary_present": exe_path is not None,
        "engine_binary_name": safe_basename(exe_path) if exe_path is not None else None,
        "engine_binary_size_bytes": exe_path.stat().st_size if exe_path is not None else None,
        "engine_binary_sha256_prefix": _sha256_prefix(exe_path) if exe_path is not None else None,
        "build_json_version": build_json_version,
        "bundled_cuda_dlls": sorted(set(cuda_dlls)),
        "server_engine_version": sanitize_text(eng.get("version"), 80),
        "server_build_info": sanitize_text((server_props or {}).get("build_info"), 120),
        "wmma_probe": wmma,
    }, ALLOWED_BUILD_KEYS)


# ------------------------------------------------------------------------------------------------ GGUF probe
def probe_gguf(model_path: str | Path | None) -> dict[str, Any]:
    """Read GGUF header metadata via tools/gguf_reader.py and return allowlisted fields only."""
    if not model_path:
        return _allow_dict({
            "available": False,
            "unavailable_reason": "no_local_model_path_provided",
        }, ALLOWED_GGUF_KEYS)
    path = Path(model_path)
    if not path.is_file():
        return _allow_dict({
            "available": False,
            "unavailable_reason": "model_file_not_found_locally",
            "file_name": safe_basename(path),
        }, ALLOWED_GGUF_KEYS)
    try:
        from gguf_reader import GGUFFile
        gf = GGUFFile(path)
    except Exception:  # noqa: BLE001 - corrupt/unsupported GGUF must not abort doctor
        return _allow_dict({
            "available": False,
            "unavailable_reason": "gguf_header_parse_error",
            "file_name": safe_basename(path),
        }, ALLOWED_GGUF_KEYS)

    md = gf.metadata
    arch = md.get("general.architecture")
    arch_str = str(arch) if isinstance(arch, str) and arch else None
    prefix = f"{arch_str}." if arch_str else ""

    def first_int(*keys: str) -> int | None:
        for k in keys:
            v = md.get(k)
            c = clean_int(v)
            if c is not None:
                return c
        return None

    vocab = md.get("tokenizer.ggml.tokens")
    vocab_size = len(vocab) if isinstance(vocab, list) else first_int(f"{prefix}vocab_size")

    routed_counts: dict[str, int] = {}
    has_mtp = (first_int(f"{prefix}nextn_predict_layers") or 0) > 0
    has_ple = False
    for t in gf.tensors:
        name = t.name
        if name.endswith("_exps.weight") or name.endswith("_exps"):
            routed_counts[t.type_name] = routed_counts.get(t.type_name, 0) + 1
        if name.startswith("mtp.") or ".mtp." in name or "nextn" in name:
            has_mtp = True
        if "per_layer" in name or ".ple" in name or name.startswith("ple"):
            has_ple = True
    routed_sorted = dict(sorted(routed_counts.items(), key=lambda kv: (-kv[1], kv[0])))

    gib = float(1 << 30)
    file_size = path.stat().st_size
    split_count = first_int("split.count")
    split_no = first_int("split.no")
    shards_found = 1
    total_size = file_size
    m = re.match(r"^(.+)-(\d{5})-of-(\d{5})\.gguf$", path.name, re.IGNORECASE)
    if m:
        stem, _, total_str = m.groups()
        n_total = int(total_str)
        if split_count is None:
            split_count = n_total
        found_sizes: list[int] = []
        for idx in range(1, n_total + 1):
            shard = path.with_name(f"{stem}-{idx:05d}-of-{n_total:05d}.gguf")
            if shard.is_file():
                found_sizes.append(shard.stat().st_size)
        if found_sizes:
            shards_found = len(found_sizes)
            total_size = sum(found_sizes)

    header_hash = _sha256_prefix(path, max_bytes=min(getattr(gf, "header_end", 1 << 20), 1 << 20))
    return _allow_dict({
        "available": True,
        "unavailable_reason": None,
        "file_name": safe_basename(path),
        "header_sha256_prefix": header_hash,
        "gguf_version": clean_int(gf.version),
        "architecture": arch_str,
        "general_name": sanitize_text(md.get("general.name"), 120) if isinstance(md.get("general.name"), str) else None,
        "file_type": first_int("general.file_type"),
        "quantization_version": first_int("general.quantization_version"),
        "split_no": split_no,
        "split_count": split_count,
        "file_size_gib": round(file_size / gib, 3),
        "shards_found": shards_found,
        "total_shards_size_gib": round(total_size / gib, 3),
        "block_count": first_int(f"{prefix}block_count"),
        "context_length": first_int(f"{prefix}context_length"),
        "embedding_length": first_int(f"{prefix}embedding_length"),
        "expert_count": first_int(f"{prefix}expert_count"),
        "expert_used_count": first_int(f"{prefix}expert_used_count"),
        "vocab_size": vocab_size,
        "tensor_count": len(gf.tensors),
        "tensor_types": gf.by_type(),
        "routed_expert_tensor_types": routed_sorted,
        "has_mtp_tensors": has_mtp,
        "has_ple_tensors": has_ple,
    }, ALLOWED_GGUF_KEYS)


# ------------------------------------------------------------------------------------------------ engine log parser
_RE_GPU1_START = re.compile(
    r"\d+ MiB free after scratch(?: \(tile (\d+), cc \d+\.x\))?, \d+ MiB reserved, (pinned host|cudaMemcpyPeerAsync) copies"
)
_RE_GPU1_LAYER = re.compile(r"layer (\d+), (\d+) resident experts \((\d+) bytes\)")
_RE_GPU1_TOTAL = re.compile(r"(\d+) prompt and (\d+) decode expert-layer rows, (\d+) bytes transferred")
_RE_GPU1_PHASE = re.compile(r"(prefill|decode) rows=(\d+) tiles=(\d+) bytes=(\d+)")
_RE_GPU1_TIMING = re.compile(
    r"(prefill|decode) input_ms=(\d+\.\d+) output_ms=(\d+\.\d+) compute_ms=(\d+\.\d+) wait_ms=(\d+\.\d+)"
)


def _parse_gpu1_line(gpu: dict[str, Any], line: str) -> None:
    if m := _RE_GPU1_START.fullmatch(line):
        # Logs can span multiple engine lifetimes. Counters belong to the latest startup.
        gpu.clear()
        gpu["copy_path"] = m[2]
        if m[1]:
            gpu["tile"] = int(m[1])
    elif m := _RE_GPU1_LAYER.fullmatch(line):
        gpu.setdefault("layers", []).append({"index": int(m[1]), "experts": int(m[2]), "bytes": int(m[3])})
    elif m := _RE_GPU1_TOTAL.fullmatch(line):
        gpu.update(prompt_rows=int(m[1]), decode_rows=int(m[2]), bytes=int(m[3]))
    elif m := _RE_GPU1_PHASE.fullmatch(line):
        gpu.setdefault(m[1], {}).update(rows=int(m[2]), tiles=int(m[3]), bytes=int(m[4]))
    elif m := _RE_GPU1_TIMING.fullmatch(line):
        gpu.setdefault(m[1], {}).update(
            input_ms=clean_float(float(m[2]), 6), output_ms=clean_float(float(m[3]), 6),
            compute_ms=clean_float(float(m[4]), 6), wait_ms=clean_float(float(m[5]), 6),
        )


_RE_WEIGHTS = re.compile(
    r"tintero:\s+Qwen4 GPU weights loaded:\s+([0-9.]+)\s+GiB on GPU\s+\((\d+)/(\d+)\s+MoE expert layers GPU-resident,"
    r"\s+embd on\s+([^,]+),\s+PLE on\s+([^),]+)"
)
_RE_KV = re.compile(
    r"tintero:\s+Qwen4 KV cache:\s+([^\s(]+)\s+\(([0-9.]+)\s+GiB mapped for\s+(\d+)/(\d+)\s+ctx,\s+elastic=([^\s),]+)(?:,\s+~(\d+)\s+est\.\s+populated ctx)?\)"
)
_RE_ECACHE = re.compile(
    r"tintero:\s+Qwen4 expert cache:\s+(\d+)\s+of\s+(\d+)\s+experts,\s+([0-9.]+)\s+GiB\s+\([^)]*overlap=([^\s)]+)\)"
)
_RE_HOST_POOL = re.compile(
    r"tintero:\s+Qwen4 pinned host expert pool:\s+(\d+)\s+of\s+(\d+)\s+experts,\s+([0-9.]+)\s+GiB\s+\([^)]*tier=([^\s)]+)\)"
)
_RE_HOST_POOL_UNAVAIL = re.compile(
    r"tintero:\s+host pinned expert store unavailable\s+\(([^)]+)\),\s+falling back to mmap staging"
)
_RE_HOST_POOL_BACKOFF = re.compile(
    r"tintero:\s+Qwen4 pinned host store backed off from\s+([0-9.]+)\s+GiB to\s+([0-9.]+)\s+GiB"
)


def _classify_host_store_error(raw_reason: str) -> str:
    """Map host pinned store exception text to a privacy-safe category (never echo paths)."""
    low = raw_reason.strip().lower()
    if "bad alloc" in low or "bad_alloc" in low or "out of memory" in low:
        return "bad_alloc"
    if "cannot open" in low or "directfile" in low:
        return "direct_file_open_failed"
    if "eof" in low or "read" in low:
        return "direct_file_read_failed"
    return "unavailable"
_RE_MTP_VOCAB = re.compile(
    r"tintero:\s+Qwen4 MTP draft vocabulary:\s+(\d+)\s+fixed,\s+(\d+)\s+FIFO,\s+(\d+)\s+total rows"
)
_RE_ECACHE_SUM = re.compile(
    r"qwen4 expert cache:\s+(\d+)\s+hits,\s+(\d+)\s+misses\s+\(([0-9.]+)%\s+hit\),\s+"
    r"(\d+)\s+decode hits,\s+(\d+)\s+decode misses\s+\(([0-9.]+)%\s+decode hit,\s+(\d+)\s+bypass\)"
)
_RE_TRAFFIC = re.compile(
    r"qwen4 expert traffic,\s+([^:]+):\s+(\d+)\s+tokens,\s+([0-9.]+)\s+misses/token,\s+([0-9.]+)\s+MiB/token uploaded"
)
_RE_HOST_STORE = re.compile(
    r"qwen4 host store:\s+(\d+)\s+ram hits,\s+(\d+)\s+disk reads\s+\(([0-9.]+)\s+GiB from disk,\s+([0-9.]+)%\s+ram hit,\s+(\d+)\s+demotes\)"
)
_RE_PLE = re.compile(
    r"qwen4 PLE\s+([^:]+):\s+(\d+)\s+rows,\s+(\d+)\s+cache hits,\s+(\d+)\s+grouped file reads"
)
_RE_MTP_CONFIDENCE = re.compile(
    r"Qwen4 MTP confidence: source=(proxy|full) steps=(\d+) min_p=(\d+(?:\.\d+)?(?:e-?\d+)?) gate=(on|off)"
)
_RE_MTP_CHAINS = re.compile(r"qwen4 MTP chains: requested=(\d+) shortened=(\d+)")
_RE_CACHE_TRACE = re.compile(
    r"qwen4 cache trace:\s+tokens=(\d+)\s+misses=(\d+)\s+uploaded_mib=([0-9.]+)\s+disk_mib=([0-9.]+)\s+rows=(\d+)"
)
_RE_WMMA_PASS = re.compile(
    r"tintero:\s+RDNA 4 WMMA probe PASS\s+\(([A-Za-z0-9_-]+),\s+f16=(\d+)/(\d+),\s+iu8=(\d+)/(\d+),\s+([0-9.]+)\s+ms\)"
)
_RE_WMMA_FAIL = re.compile(
    r"tintero:\s+RDNA 4 WMMA probe FAIL\s+\(([A-Za-z0-9_-]+)(?:,\s+reason=([A-Za-z0-9_-]+))?\)"
)
_RE_WMMA_SKIP = re.compile(
    r"tintero:\s+RDNA 4 WMMA probe skipped by TINTERO_SKIP_WMMA_PROBE=1\s+\(([A-Za-z0-9_-]+)\)"
)


def parse_engine_log(lines: list[str], source: str = "engine_log") -> dict[str, Any]:
    """Extract strictly allowlisted numeric/config counters from engine stderr lines (never raw dumps)."""
    out: dict[str, Any] = {
        "source": source,
        "available": False,
        "unavailable_reason": None,
    }
    traffic: list[dict[str, Any]] = []
    ple_stats: dict[str, dict[str, int]] = {}
    trace_uploaded: list[float] = []
    trace_disk: list[float] = []
    trace_rows: list[int] = []
    spec_lines: list[str] = []
    gpu1: dict[str, Any] = {}

    for line in lines:
        if line.startswith("Qwen4 GPU 1: "):
            _parse_gpu1_line(gpu1, line.removeprefix("Qwen4 GPU 1: ").strip())
            continue
        if line.startswith("SPEC_METRICS "):
            spec_lines.append(line)
            continue
        m = _RE_WEIGHTS.search(line)
        if m:
            out["gpu_weights_gib"] = clean_float(float(m.group(1)), 3)
            out["gpu_resident_moe_layers"] = int(m.group(2))
            out["total_moe_layers"] = int(m.group(3))
            out["embd_device"] = m.group(4).strip()[:32]
            out["ple_device"] = m.group(5).strip()[:32]
            out["available"] = True
            continue
        m = _RE_KV.search(line)
        if m:
            out["kv_cache_mode"] = m.group(1).strip()[:32]
            out["kv_mapped_gib"] = clean_float(float(m.group(2)), 3)
            out["kv_mapped_ctx"] = int(m.group(3))
            out["kv_max_ctx"] = int(m.group(4))
            out["kv_elastic_mode"] = m.group(5).strip()[:32]
            if m.group(6) is not None:
                out["kv_estimated_ctx"] = int(m.group(6))
            out["available"] = True
            continue
        m = _RE_ECACHE.search(line)
        if m:
            out["expert_cache_gpu_experts"] = int(m.group(1))
            out["expert_cache_total_experts"] = int(m.group(2))
            out["expert_cache_gib"] = clean_float(float(m.group(3)), 3)
            out["expert_cache_overlap"] = m.group(4).strip()[:32]
            out["available"] = True
            continue
        m = _RE_HOST_POOL.search(line)
        if m:
            out["host_pool_experts"] = int(m.group(1))
            out["host_pool_total_experts"] = int(m.group(2))
            out["host_pool_gib"] = clean_float(float(m.group(3)), 3)
            out["host_pool_tier"] = m.group(4).strip()[:32]
            out["available"] = True
            continue
        m = _RE_HOST_POOL_UNAVAIL.search(line)
        if m:
            out["host_pool_fallback_reason"] = _classify_host_store_error(m.group(1))
            if out.get("host_pool_tier") is None:
                out["host_pool_tier"] = "mmap-staging"
            out["available"] = True
            continue
        m = _RE_HOST_POOL_BACKOFF.search(line)
        if m:
            out["host_pool_requested_gib"] = clean_float(float(m.group(1)), 3)
            out["host_pool_backed_off_gib"] = clean_float(float(m.group(2)), 3)
            out["available"] = True
            continue
        m = _RE_MTP_VOCAB.search(line)
        if m:
            out["mtp_draft_vocab_fixed"] = int(m.group(1))
            out["mtp_draft_vocab_fifo"] = int(m.group(2))
            out["mtp_draft_vocab_total"] = int(m.group(3))
            out["available"] = True
            continue
        m = _RE_ECACHE_SUM.search(line)
        if m:
            hits, misses = int(m.group(1)), int(m.group(2))
            dh, dm, bypass = int(m.group(4)), int(m.group(5)), int(m.group(7))
            out["expert_cache_summary"] = {
                "hits": hits,
                "misses": misses,
                "hit_rate": round(hits / (hits + misses), 4) if (hits + misses) > 0 else None,
                "decode_hits": dh,
                "decode_misses": dm,
                "decode_hit_rate": round(dh / (dh + dm), 4) if (dh + dm) > 0 else None,
                "decode_bypasses": bypass,
            }
            out["available"] = True
            continue
        m = _RE_TRAFFIC.search(line)
        if m:
            traffic.append({
                "phase": m.group(1).strip()[:24],
                "tokens": int(m.group(2)),
                "misses_per_token": clean_float(float(m.group(3)), 3),
                "uploaded_mib_per_token": clean_float(float(m.group(4)), 3),
            })
            out["available"] = True
            continue
        m = _RE_HOST_STORE.search(line)
        if m:
            rh, dr = int(m.group(1)), int(m.group(2))
            out["host_store_summary"] = {
                "ram_hits": rh,
                "disk_reads": dr,
                "disk_gib": clean_float(float(m.group(3)), 3),
                "ram_hit_rate": round(rh / (rh + dr), 4) if (rh + dr) > 0 else None,
                "demotes": int(m.group(5)),
            }
            out["available"] = True
            continue
        m = _RE_PLE.search(line)
        if m:
            phase = m.group(1).strip()[:24]
            ple_stats[phase] = {
                "rows": int(m.group(2)),
                "cache_hits": int(m.group(3)),
                "grouped_file_reads": int(m.group(4)),
            }
            out["available"] = True
            continue
        m = _RE_MTP_CONFIDENCE.search(line)
        if m:
            out["mtp_confidence"] = {"source": m[1], "steps": int(m[2]), "min_p": float(m[3]), "enabled": m[4] == "on"}
            out["available"] = True
            continue
        m = _RE_MTP_CHAINS.search(line)
        if m:
            out["mtp_chains"] = out.get("mtp_chains", 0) + int(m[1])
            out["mtp_shortened"] = out.get("mtp_shortened", 0) + int(m[2])
            out["available"] = True
            continue
        m = _RE_CACHE_TRACE.search(line)
        if m:
            trace_uploaded.append(float(m.group(3)))
            trace_disk.append(float(m.group(4)))
            trace_rows.append(int(m.group(5)))
            out["available"] = True
            continue
        m = _RE_WMMA_PASS.search(line)
        if m:
            out["wmma_probe"] = _allow_dict({
                "status": "pass",
                "backend": "hip",
                "arch": _clean_token(m.group(1)),
                "f16_passed": int(m.group(2)),
                "f16_total": int(m.group(3)),
                "iu8_passed": int(m.group(4)),
                "iu8_total": int(m.group(5)),
                "elapsed_ms": clean_float(float(m.group(6)), 3),
                "source": "engine_log",
            }, ALLOWED_WMMA_PROBE_KEYS)
            out["available"] = True
            continue
        m = _RE_WMMA_FAIL.search(line)
        if m:
            out["wmma_probe"] = _allow_dict({
                "status": "fail",
                "backend": "hip",
                "arch": _clean_token(m.group(1)),
                "reason": _clean_token(m.group(2)) or "layout_mismatch",
                "source": "engine_log",
            }, ALLOWED_WMMA_PROBE_KEYS)
            out["available"] = True
            continue
        m = _RE_WMMA_SKIP.search(line)
        if m:
            out["wmma_probe"] = _allow_dict({
                "status": "skip",
                "backend": "hip",
                "arch": _clean_token(m.group(1)),
                "reason": "skipped_by_env",
                "source": "engine_log",
            }, ALLOWED_WMMA_PROBE_KEYS)
            out["available"] = True
            continue

    if gpu1:
        out["gpu1"] = gpu1
        out["available"] = True
    if traffic:
        out["expert_traffic"] = traffic
    if ple_stats:
        out["ple_stats"] = ple_stats
    if trace_uploaded:
        out["cache_trace_summary"] = {
            "samples": len(trace_uploaded),
            "uploaded_mib_total": round(sum(trace_uploaded), 2),
            "disk_mib_total": round(sum(trace_disk), 2),
            "rows_min": min(trace_rows),
            "rows_max": max(trace_rows),
        }
    if spec_lines:
        try:
            import spec_metrics as SM
            out["spec_metrics"] = SM.summarize(spec_lines)
            out["available"] = True
        except Exception:  # noqa: BLE001
            pass

    if not out["available"]:
        out["unavailable_reason"] = "no_recognized_engine_diagnostic_lines"
    return _allow_dict(out, ALLOWED_DIAGNOSTICS_KEYS)


# ------------------------------------------------------------------------------------------------ HTTP client
class DoctorHttpError(RuntimeError):
    def __init__(self, status: int | None, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class TinteroClient:
    """Minimal HTTP client for Tintero's REST & streaming endpoints."""

    def __init__(self, base_url: str, api_key: str = "", timeout: float = 1800.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.timeout = timeout

    def _headers(self, json_body: bool = False) -> dict[str, str]:
        h: dict[str, str] = {}
        if json_body:
            h["Content-Type"] = "application/json"
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def get_json(self, path: str, timeout: float = 15.0) -> dict[str, Any] | None:
        req = urllib.request.Request(self.base_url + path, headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8", "replace"))
                return data if isinstance(data, dict) else None
        except (urllib.error.HTTPError, OSError, ValueError):
            return None

    def stream_chat(self, model: str, prompt: str, max_tokens: int, *,
                    temperature: float = 0.0, reasoning_effort: str | None = None,
                    seed: int = 42) -> dict[str, Any]:
        """Run one streaming chat completion and discard all generated text after timing/counting."""
        body: dict[str, Any] = {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "seed": seed,
            "stream": True,
            "stream_options": {"include_usage": True},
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
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read(512).decode("utf-8", "replace")
            except OSError:
                pass
            raise DoctorHttpError(exc.code, err_body) from exc
        except (OSError, ValueError) as exc:
            raise DoctorHttpError(None, type(exc).__name__) from exc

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
        }


# ------------------------------------------------------------------------------------------------ live phase telemetry
class PhaseTelemetrySampler:
    """Samples GPU/PCIe/VRAM/RAM during a single request and splits into prefill vs decode windows."""

    def __init__(self, *, client: TinteroClient | None = None,
                 nvml_reader: T._Reader | None = None, gpu_index: int = 0,
                 gpu_indices: list[int] | None = None,
                 win_shared_reader: T.WinSharedMemory | None = None,
                 interval_s: float = 0.5):
        self.client = client
        self.nvml_reader = nvml_reader
        self.win_shared_reader = win_shared_reader
        self.gpu_index = gpu_index
        seen: list[int] = []
        for idx in (gpu_indices if gpu_indices is not None else [gpu_index]):
            if isinstance(idx, int) and not isinstance(idx, bool) and idx not in seen:
                seen.append(idx)
        if gpu_index not in seen:
            seen.insert(0, gpu_index)
        self.gpu_indices = seen
        self.interval_s = interval_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples: list[dict[str, Any]] = []
        self._amd = None
        self._amd_cards: dict[int, Any] = {}
        if self.nvml_reader is None:
            for idx in self.gpu_indices:
                card = T.amd_card(idx)
                if card.ok():
                    self._amd_cards[idx] = card
            self._amd = self._amd_cards.get(gpu_index)

    @staticmethod
    def _extract_gpu_sample(g: dict[str, Any], mib: float, *, include_pcie_xfer: bool = True,
                            shared_bytes: int | float | None = None) -> dict[str, Any]:
        used_b = g.get("mem_used")
        total_b = g.get("mem_total")
        free_b = (total_b - used_b) if (total_b is not None and used_b is not None) else None
        raw_shared = shared_bytes if shared_bytes is not None else g.get("mem_shared")
        out: dict[str, Any] = {
            "gpu_util": clean_float(g.get("util"), 1),
            "vram_used_mib": clean_float(used_b / mib, 1) if used_b is not None else None,
            "vram_free_mib": clean_float(max(0.0, free_b / mib), 1) if free_b is not None else None,
            "shared_used_mib": clean_float(raw_shared / mib, 1) if raw_shared is not None else None,
            "pcie_gen": clean_int(g.get("pcie_gen")),
            "pcie_width": clean_int(g.get("pcie_width")),
            "power_w": clean_float(g.get("power"), 1),
            "temp_c": clean_float(g.get("temp"), 1),
        }
        if include_pcie_xfer:
            out["pcie_rx_mb_s"] = clean_float(g.get("pcie_rx_mb"), 2)
            out["pcie_tx_mb_s"] = clean_float(g.get("pcie_tx_mb"), 2)
        return out

    def _read_once(self) -> dict[str, Any]:
        sample: dict[str, Any] = {"t": time.perf_counter()}
        mib = float(1 << 20)
        gib = float(1 << 30)

        got_gpu = False
        if self.nvml_reader is not None and not self.nvml_reader.off:
            rep = self.nvml_reader.call({"op": "read", "idx": list(self.gpu_indices)})
            raw_gpus = (rep or {}).get("gpus") or []
            shared_map = (
                self.win_shared_reader.read_all()
                if self.win_shared_reader is not None and self.win_shared_reader.ok()
                else {}
            )
            per_gpu: dict[int, dict[str, Any]] = {}
            for idx, g in zip(self.gpu_indices, raw_gpus):
                if isinstance(g, dict):
                    per_gpu[idx] = self._extract_gpu_sample(
                        g, mib, include_pcie_xfer=True, shared_bytes=shared_map.get(idx),
                    )
            primary = per_gpu.get(self.gpu_index)
            if primary is None and per_gpu:
                primary = next(iter(per_gpu.values()))
            if primary is not None:
                got_gpu = True
                sample.update(primary)
            if len(self.gpu_indices) > 1 and per_gpu:
                sample["gpus"] = per_gpu
        elif self._amd_cards:
            per_gpu = {}
            for idx, card in self._amd_cards.items():
                g = card.read() or {}
                if g:
                    per_gpu[idx] = self._extract_gpu_sample(g, mib, include_pcie_xfer=False)
            primary = per_gpu.get(self.gpu_index)
            if primary is None and per_gpu:
                primary = next(iter(per_gpu.values()))
            if primary is not None:
                got_gpu = True
                sample.update(primary)
            if len(self.gpu_indices) > 1 and per_gpu:
                sample["gpus"] = per_gpu

        if not got_gpu and self.client is not None:
            m = self.client.get_json("/metrics", timeout=3.0)
            hw = (m or {}).get("hardware") if isinstance(m, dict) else None
            if isinstance(hw, dict):
                used_b = hw.get("gpu_mem_used")
                total_b = hw.get("gpu_mem_total")
                free_b = (total_b - used_b) if (total_b is not None and used_b is not None) else None
                shared_b = hw.get("gpu_mem_shared")
                if shared_b is None and self.win_shared_reader is not None and self.win_shared_reader.ok():
                    shared_b = self.win_shared_reader.read_all().get(self.gpu_index)
                sample["gpu_util"] = clean_float(hw.get("gpu_util"), 1)
                sample["vram_used_mib"] = clean_float(used_b / mib, 1) if used_b is not None else None
                sample["vram_free_mib"] = clean_float(max(0.0, free_b / mib), 1) if free_b is not None else None
                sample["shared_used_mib"] = clean_float(shared_b / mib, 1) if shared_b is not None else None
                sample["pcie_rx_mb_s"] = clean_float(hw.get("gpu_pcie_rx_mb"), 2)
                sample["pcie_tx_mb_s"] = clean_float(hw.get("gpu_pcie_tx_mb"), 2)
                sample["pcie_gen"] = clean_int(hw.get("gpu_pcie_gen"))
                sample["pcie_width"] = clean_int(hw.get("gpu_pcie_width"))
                sample["power_w"] = clean_float(hw.get("gpu_power"), 1)
                sample["temp_c"] = clean_float(hw.get("gpu_temp"), 1)
                if hw.get("ram_used") is not None:
                    sample["ram_used_gib"] = clean_float(hw["ram_used"] / gib, 2)

        if "ram_used_gib" not in sample:
            mem = probe_memory()
            sample["ram_used_gib"] = mem.get("ram_used_gib")
        return sample

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.samples.append(self._read_once())
            except Exception:  # noqa: BLE001 - sampling must never fail a benchmark
                pass
            self._stop.wait(self.interval_s)

    def start(self) -> None:
        self._stop.clear()
        self.samples = []
        self._thread = threading.Thread(target=self._run, name="doctor-telemetry", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        try:
            self.samples.append(self._read_once())
        except Exception:  # noqa: BLE001
            pass
        for card in self._amd_cards.values():
            if hasattr(card, "close"):
                card.close()

    @staticmethod
    def _summarize_gpu_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
        def vals(key: str) -> list[float]:
            return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]

        def ivals(key: str) -> list[int]:
            return [int(r[key]) for r in rows if isinstance(r.get(key), int) and not isinstance(r.get(key), bool)]

        u = vals("gpu_util")
        vram = vals("vram_used_mib")
        vfree = vals("vram_free_mib")
        shared = vals("shared_used_mib")
        rx = vals("pcie_rx_mb_s")
        tx = vals("pcie_tx_mb_s")
        pg = ivals("pcie_gen")
        pw = ivals("pcie_width")
        pwr = vals("power_w")
        tmp = vals("temp_c")
        return {
            "gpu_util_pct_mean": round(sum(u) / len(u), 1) if u else None,
            "gpu_util_pct_max": round(max(u), 1) if u else None,
            "vram_used_mib_max": round(max(vram), 1) if vram else None,
            "vram_free_mib_min": round(min(vfree), 1) if vfree else None,
            "shared_used_mib_mean": round(sum(shared) / len(shared), 1) if shared else None,
            "shared_used_mib_max": round(max(shared), 1) if shared else None,
            "shared_used_mib_delta": round(shared[-1] - shared[0], 1) if len(shared) >= 2 else None,
            "pcie_rx_mb_s_mean": round(sum(rx) / len(rx), 2) if rx else None,
            "pcie_rx_mb_s_max": round(max(rx), 2) if rx else None,
            "pcie_tx_mb_s_mean": round(sum(tx) / len(tx), 2) if tx else None,
            "pcie_tx_mb_s_max": round(max(tx), 2) if tx else None,
            "pcie_gen_max_observed": max(pg) if pg else None,
            "pcie_width_max_observed": max(pw) if pw else None,
            "power_w_max": round(max(pwr), 1) if pwr else None,
            "temp_c_max": round(max(tmp), 1) if tmp else None,
        }

    @staticmethod
    def summarize_window(rows: list[dict[str, Any]]) -> dict[str, Any]:
        ram = [
            float(r["ram_used_gib"]) for r in rows
            if isinstance(r.get("ram_used_gib"), (int, float)) and not isinstance(r.get("ram_used_gib"), bool)
        ]
        summary: dict[str, Any] = {
            "sample_count": len(rows),
            **PhaseTelemetrySampler._summarize_gpu_rows(rows),
            "ram_used_gib_max": round(max(ram), 2) if ram else None,
        }
        gpu_ids = sorted({
            idx
            for r in rows
            if isinstance(r.get("gpus"), dict)
            for idx in r["gpus"].keys()
            if isinstance(idx, int) and not isinstance(idx, bool)
        })
        if len(gpu_ids) > 1:
            per_gpu: list[dict[str, Any]] = []
            for idx in gpu_ids:
                gpu_rows = [r["gpus"][idx] for r in rows if isinstance(r.get("gpus"), dict) and isinstance(r["gpus"].get(idx), dict)]
                per_gpu.append(_allow_dict({
                    "index": idx,
                    **PhaseTelemetrySampler._summarize_gpu_rows(gpu_rows),
                }, ALLOWED_PER_GPU_TELEMETRY_WINDOW_KEYS))
            summary["per_gpu"] = per_gpu
        return _allow_dict(summary, ALLOWED_TELEMETRY_WINDOW_KEYS)

    def split_summary(self, t_start: float, t_first: float | None, t_end: float) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
        overall = [s for s in self.samples if t_start - 0.1 <= s["t"] <= t_end + 0.1]
        if not overall and self.samples:
            overall = list(self.samples)
        if t_first is None:
            return self.summarize_window(overall), self.summarize_window([]), self.summarize_window(overall)
        prefill = [s for s in overall if s["t"] <= t_first]
        decode = [s for s in overall if s["t"] > t_first]
        return self.summarize_window(prefill), self.summarize_window(decode), self.summarize_window(overall)


# ------------------------------------------------------------------------------------------------ config collector
def _flag_bool(val: Any) -> bool | None:
    if val is None:
        return None
    s = str(val).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    return None


def collect_engine_config(
    *,
    url: str | None,
    api_key_configured: bool,
    config_path: Path | None,
    config_data: dict[str, Any] | None,
    server_health: dict[str, Any] | None,
    server_models: dict[str, Any] | None,
    server_status: dict[str, Any] | None,
    server_props: dict[str, Any] | None,
    server_metrics: dict[str, Any] | None,
    diagnostics: dict[str, Any] | None,
) -> dict[str, Any]:
    """Assemble effective engine configuration from allowlisted sources without leaking paths or secrets."""
    sources: list[str] = []
    if server_metrics:
        sources.append("server_metrics")
    if server_health:
        sources.append("server_health")
    if server_props:
        sources.append("server_props")
    if server_status:
        sources.append("server_status")
    if config_data:
        sources.append("config_file")
    if diagnostics and diagnostics.get("available"):
        sources.append("engine_log")

    eng = (server_metrics or {}).get("engine") or {}
    srv_rc = (server_metrics or {}).get("runtime_config") or {}
    health_defaults = (server_health or {}).get("defaults") or {}
    props_gen = (server_props or {}).get("default_generation_settings") or {}
    models_data = (server_models or {}).get("data") or []
    first_model = models_data[0] if models_data and isinstance(models_data[0], dict) else {}

    # Combine allowlisted env knobs (config file + server runtime_config).
    env_knobs: dict[str, str] = {}
    if isinstance(config_data, dict) and isinstance(config_data.get("env"), dict):
        env_knobs.update(safe_runtime_env(config_data["env"]))
    if isinstance(srv_rc, dict) and isinstance(srv_rc.get("env"), dict):
        env_knobs.update(safe_runtime_env(srv_rc["env"]))
        for key in RUNTIME_ENV_PATH_KEYS:
            name = key + "_NAME"
            if srv_rc["env"].get(name):
                env_knobs[name] = safe_basename(srv_rc["env"][name]) or ""

    max_context = (
        clean_int(eng.get("max_context"))
        or clean_int((server_health or {}).get("max_context"))
        or clean_int(first_model.get("context_length"))
        or clean_int((first_model.get("meta") or {}).get("n_ctx"))
        or clean_int(props_gen.get("n_ctx"))
    )
    if max_context is None and isinstance(config_data, dict):
        args = config_data.get("args") or []
        for flag in ("--max-context", "--ctx"):
            if flag in args[:-1]:
                try:
                    max_context = int(args[args.index(flag) + 1])
                    break
                except (ValueError, IndexError):
                    pass

    kv_mode = (
        (diagnostics or {}).get("kv_cache_mode")
        or (str(eng["kv"]) if eng.get("kv") else None)
        or (str(env_knobs["TINTERO_QWEN4_KV"]) if env_knobs.get("TINTERO_QWEN4_KV") else None)
        or ("k8v4" if _flag_bool(env_knobs.get("TINTERO_QWEN4_KV_K8V4")) is True else None)
        or ("q4_0" if _flag_bool(env_knobs.get("TINTERO_QWEN4_KV_Q4")) is True else None)
        or ("q8_0" if _flag_bool(env_knobs.get("TINTERO_QWEN4_KV_Q8")) is True else None)
        or (env_knobs.get("IK2_KV") if env_knobs.get("IK2_KV") else None)
    )
    kv_elastic: bool | None = None
    if (diagnostics or {}).get("kv_elastic_mode") is not None:
        kv_elastic = (diagnostics or {}).get("kv_elastic_mode") != "off"
    elif "TINTERO_QWEN4_ELASTIC_KV" in env_knobs:
        kv_elastic = _flag_bool(env_knobs.get("TINTERO_QWEN4_ELASTIC_KV"))

    prefix_enabled: bool | None = None
    if "TINTERO_QWEN4_PREFIX" in env_knobs:
        prefix_enabled = _flag_bool(env_knobs.get("TINTERO_QWEN4_PREFIX"))

    spec_modes = eng.get("speculation")
    if not isinstance(spec_modes, list):
        spec_modes = []
    mtp_enabled = _flag_bool(eng.get("mtp"))
    if mtp_enabled is None and "TINTERO_QWEN4_MTP" in env_knobs:
        mtp_enabled = _flag_bool(env_knobs.get("TINTERO_QWEN4_MTP"))
    dflash_enabled = _flag_bool(eng.get("dflash"))

    sampling_defaults: dict[str, Any] = {}
    for src in (
        (config_data or {}).get("sampling") if isinstance(config_data, dict) else None,
        props_gen.get("params") if isinstance(props_gen, dict) else None,
        health_defaults if isinstance(health_defaults, dict) else None,
    ):
        if isinstance(src, dict):
            for k in ("temperature", "top_p", "top_k", "min_p", "presence_penalty", "repetition_penalty"):
                if k in src and src[k] is not None:
                    sampling_defaults[k] = src[k]

    reasoning_default = (
        health_defaults.get("reasoning_effort")
        or srv_rc.get("reasoning_effort")
        or ((config_data or {}).get("reasoning_effort") if isinstance(config_data, dict) else None)
    )
    prior_requests = clean_int(((server_metrics or {}).get("totals") or {}).get("requests"))

    return _allow_dict({
        "server_target": classify_target_url(url),
        "api_key_configured": bool(api_key_configured),
        "sources": sources,
        "backend": srv_rc.get("backend") or ((config_data or {}).get("backend") if isinstance(config_data, dict) else None),
        "engine": str(eng["engine"]) if eng.get("engine") else None,
        "engine_kind": str(eng["engine_kind"]) if eng.get("engine_kind") else None,
        "model_id": (
            str(eng["model"]) if eng.get("model")
            else str((server_health or {}).get("model")) if (server_health or {}).get("model")
            else str(first_model["id"]) if first_model.get("id")
            else str((config_data or {}).get("model_name")) if isinstance(config_data, dict) and (config_data or {}).get("model_name")
            else None
        ),
        "preset_name": safe_basename(config_path) or safe_basename(srv_rc.get("preset_name")),
        "max_context": max_context,
        "trained_context": clean_int(eng.get("trained_context")),
        "active_slots": clean_int(eng.get("active_slots")) or clean_int((server_health or {}).get("active_slots")) or clean_int((server_props or {}).get("total_slots")),
        "cache_slots": clean_int(eng.get("cache_slots")) or clean_int((server_health or {}).get("cache_slots")),
        "slot_park_mib": clean_int(eng.get("slot_park_mib")) if eng.get("slot_park_mib") is not None else clean_int((server_health or {}).get("slot_park_mib")),
        "kv_cache_mode": kv_mode,
        "kv_elastic_vmm": kv_elastic,
        "prefix_cache_enabled": prefix_enabled,
        "reasoning_effort_default": str(reasoning_default) if reasoning_default is not None else None,
        "thinking_budget": clean_int(srv_rc.get("thinking_budget")) if srv_rc.get("thinking_budget") is not None else clean_int((config_data or {}).get("thinking_budget") if isinstance(config_data, dict) else None),
        "fit_max_tokens": srv_rc.get("fit_max_tokens") if isinstance(srv_rc.get("fit_max_tokens"), bool) else (
            (config_data or {}).get("fit_max_tokens") if isinstance(config_data, dict) and isinstance((config_data or {}).get("fit_max_tokens"), bool) else None
        ),
        "loop_guard": srv_rc.get("loop_guard") if isinstance(srv_rc.get("loop_guard"), bool) else None,
        "sampling_defaults": sampling_defaults,
        "speculation_modes": [str(x) for x in spec_modes],
        "mtp_enabled": mtp_enabled,
        "dflash_enabled": dflash_enabled,
        "suffix_limit": clean_int(eng.get("suffix_limit")),
        "system_prefix_chunk": clean_int(eng.get("system_prefix")),
        "images_enabled": bool(eng["images"]) if isinstance(eng.get("images"), bool) else (
            bool((server_health or {}).get("images")) if isinstance((server_health or {}).get("images"), bool) else None
        ),
        "live_lora_enabled": _flag_bool(eng.get("live_lora")),
        "prior_server_requests": prior_requests,
        "effective_env_knobs": env_knobs,
    }, ALLOWED_ENGINE_CONFIG_KEYS)


# ------------------------------------------------------------------------------------------------ benchmark runner
def _extract_request_result(
    phase: str,
    repeat: int,
    target_prompt_tokens: int,
    stream_res: dict[str, Any],
    metrics_row: dict[str, Any] | None,
    tel_prefill: dict[str, Any],
    tel_decode: dict[str, Any],
    tel_overall: dict[str, Any],
) -> dict[str, Any]:
    usage = stream_res.get("usage") or {}
    timings = stream_res.get("timings") or {}
    mrow = metrics_row or {}

    prompt_tokens = clean_int(mrow.get("prompt_tokens"))
    if prompt_tokens is None:
        prompt_tokens = clean_int(usage.get("prompt_tokens"))
    if prompt_tokens is None and timings.get("prompt_n") is not None:
        prompt_tokens = clean_int(timings.get("prompt_n")) + (clean_int(timings.get("cache_n")) or 0)

    reused_tokens = clean_int(mrow.get("reused"))
    if reused_tokens is None:
        reused_tokens = clean_int(timings.get("cache_n"))
    if reused_tokens is None:
        ptd = usage.get("prompt_tokens_details") or {}
        if isinstance(ptd, dict):
            reused_tokens = clean_int(ptd.get("cached_tokens"))

    new_prompt_tokens = (
        max(0, prompt_tokens - reused_tokens)
        if prompt_tokens is not None and reused_tokens is not None
        else (prompt_tokens if prompt_tokens is not None and reused_tokens is None else None)
    )
    reuse_ratio = (
        round(reused_tokens / float(prompt_tokens), 4)
        if prompt_tokens and reused_tokens is not None
        else None
    )

    output_tokens = clean_int(mrow.get("output_tokens"))
    if output_tokens is None:
        output_tokens = clean_int(usage.get("completion_tokens"))
    if output_tokens is None:
        output_tokens = clean_int(timings.get("predicted_n"))
    engine_generated = clean_int(mrow.get("engine_generated"))

    prompt_ms = clean_float(mrow.get("prompt_ms"), 2)
    if prompt_ms is None:
        prompt_ms = clean_float(timings.get("prompt_ms"), 2)

    decode_ms = clean_float(mrow.get("decode_ms"), 2)
    if decode_ms is None:
        decode_ms = clean_float(timings.get("predicted_ms"), 2)

    prefill_tok_s = clean_float(mrow.get("prefill_tok_s"), 2)
    if prefill_tok_s is None:
        prefill_tok_s = clean_float(timings.get("prompt_per_second"), 2)
    if prefill_tok_s is None and new_prompt_tokens and prompt_ms and prompt_ms > 0:
        prefill_tok_s = round(new_prompt_tokens / (prompt_ms / 1000.0), 2)

    effective_prompt_tok_s = (
        round(prompt_tokens / (prompt_ms / 1000.0), 2)
        if prompt_tokens and prompt_ms and prompt_ms > 0
        else None
    )

    decode_tok_s = clean_float(mrow.get("decode_tok_s"), 2)
    if decode_tok_s is None:
        decode_tok_s = clean_float(timings.get("predicted_per_second"), 2)
    if decode_tok_s is None and output_tokens and decode_ms and decode_ms > 0:
        decode_tok_s = round((engine_generated or output_tokens) / (decode_ms / 1000.0), 2)

    drafts_offered = clean_int(mrow.get("drafts_offered"))
    if drafts_offered is None:
        drafts_offered = clean_int(timings.get("draft_n"))
    drafts_accepted = clean_int(mrow.get("drafts_accepted"))
    if drafts_accepted is None:
        drafts_accepted = clean_int(timings.get("draft_n_accepted"))

    if drafts_offered is None or drafts_accepted is None:
        draft_rate = None
        draft_status = "unavailable"
    elif drafts_offered == 0:
        draft_rate = None
        draft_status = "zero_offered"
    else:
        draft_rate = round(drafts_accepted / float(drafts_offered), 4)
        draft_status = "measured"

    hit_rate = clean_float(mrow.get("hit_rate"), 4)
    finish_reason = mrow.get("finish") or stream_res.get("finish_reason")
    error_code = None
    if stream_res.get("stream_error") or finish_reason == "error" or stream_res.get("finish_reason") == "error":
        error_code = "engine_error"
    elif output_tokens == 0 or (output_tokens is None and not stream_res.get("delta_chunks")):
        error_code = "empty_output"
    status = "error" if error_code else "ok"

    return _allow_dict({
        "phase": phase,
        "repeat": repeat,
        "status": status,
        "error_code": error_code,
        "target_prompt_tokens": target_prompt_tokens,
        "prompt_tokens": prompt_tokens,
        "reused_tokens": reused_tokens,
        "new_prompt_tokens": new_prompt_tokens,
        "reuse_ratio": reuse_ratio,
        "output_tokens": output_tokens,
        "engine_generated": engine_generated,
        "finish_reason": finish_reason,
        "prompt_ms": prompt_ms,
        "decode_ms": decode_ms,
        "ttft_ms": clean_float(stream_res.get("ttft_ms"), 2),
        "wall_s": clean_float(stream_res.get("wall_s"), 3),
        "prefill_tok_s": prefill_tok_s,
        "effective_prompt_tok_s": effective_prompt_tok_s,
        "decode_tok_s": decode_tok_s,
        "drafts_offered": drafts_offered,
        "drafts_accepted": drafts_accepted,
        "draft_acceptance_rate": draft_rate,
        "draft_acceptance_status": draft_status,
        "expert_cache_hit_rate": hit_rate,
        "telemetry_prefill": tel_prefill,
        "telemetry_decode": tel_decode,
        "telemetry_overall": tel_overall,
    }, ALLOWED_REQUEST_RESULT_KEYS)


def _error_request_result(phase: str, repeat: int, target_prompt_tokens: int, error_code: str) -> dict[str, Any]:
    empty_tel = PhaseTelemetrySampler.summarize_window([])
    return _allow_dict({
        "phase": phase,
        "repeat": repeat,
        "status": "error",
        "error_code": error_code,
        "target_prompt_tokens": target_prompt_tokens,
        "prompt_tokens": None,
        "reused_tokens": None,
        "new_prompt_tokens": None,
        "reuse_ratio": None,
        "output_tokens": None,
        "engine_generated": None,
        "finish_reason": None,
        "prompt_ms": None,
        "decode_ms": None,
        "ttft_ms": None,
        "wall_s": None,
        "prefill_tok_s": None,
        "effective_prompt_tok_s": None,
        "decode_tok_s": None,
        "drafts_offered": None,
        "drafts_accepted": None,
        "draft_acceptance_rate": None,
        "draft_acceptance_status": "unavailable",
        "expert_cache_hit_rate": None,
        "telemetry_prefill": empty_tel,
        "telemetry_decode": empty_tel,
        "telemetry_overall": empty_tel,
    }, ALLOWED_REQUEST_RESULT_KEYS)


def _med(values: list[float]) -> float | None:
    return round(statistics.median(values), 2) if values else None


def _spread_pct(values: list[float]) -> float | None:
    if len(values) < 2:
        return None
    med = statistics.median(values)
    if not med:
        return None
    return round((max(values) - min(values)) / med * 100.0, 2)


def _aggregate_depth(cold_runs: list[dict[str, Any]], reuse_runs: list[dict[str, Any]]) -> dict[str, Any]:
    all_runs = cold_runs + reuse_runs
    ok_cold = [r for r in cold_runs if r.get("status") == "ok"]
    ok_reuse = [r for r in reuse_runs if r.get("status") == "ok"]
    all_ok = ok_cold + ok_reuse

    def nums(rows: list[dict[str, Any]], key: str) -> list[float]:
        return [float(r[key]) for r in rows if isinstance(r.get(key), (int, float)) and not isinstance(r.get(key), bool)]

    def tel_nums(rows: list[dict[str, Any]], win: str, key: str) -> list[float]:
        out: list[float] = []
        for r in rows:
            w = r.get(win)
            if isinstance(w, dict) and isinstance(w.get(key), (int, float)) and not isinstance(w.get(key), bool):
                out.append(float(w[key]))
        return out

    offered_vals = [r["drafts_offered"] for r in all_ok if isinstance(r.get("drafts_offered"), int)]
    accepted_vals = [r["drafts_accepted"] for r in all_ok if isinstance(r.get("drafts_accepted"), int)]
    drafts_off_total = sum(offered_vals) if offered_vals else None
    drafts_acc_total = sum(accepted_vals) if accepted_vals else None
    draft_rate = (
        round(drafts_acc_total / float(drafts_off_total), 4)
        if drafts_off_total is not None and drafts_acc_total is not None and drafts_off_total > 0
        else None
    )

    cold_pp = nums(ok_cold, "prefill_tok_s")
    cold_tg = nums(ok_cold, "decode_tok_s")
    reuse_tg = nums(ok_reuse, "decode_tok_s")
    pp_util = tel_nums(cold_runs, "telemetry_prefill", "gpu_util_pct_mean")
    tg_util = tel_nums(all_runs, "telemetry_decode", "gpu_util_pct_mean")
    pp_rx = tel_nums(cold_runs, "telemetry_prefill", "pcie_rx_mb_s_mean")
    tg_rx = tel_nums(all_runs, "telemetry_decode", "pcie_rx_mb_s_mean")
    pp_tx = tel_nums(cold_runs, "telemetry_prefill", "pcie_tx_mb_s_mean")
    tg_tx = tel_nums(all_runs, "telemetry_decode", "pcie_tx_mb_s_mean")
    vram_peaks = tel_nums(all_runs, "telemetry_overall", "vram_used_mib_max")
    vram_free_mins = tel_nums(all_runs, "telemetry_overall", "vram_free_mib_min")
    shared_peaks = tel_nums(all_runs, "telemetry_overall", "shared_used_mib_max")
    ram_peaks = tel_nums(all_runs, "telemetry_overall", "ram_used_gib_max")
    pcie_gens = [int(v) for v in tel_nums(all_runs, "telemetry_overall", "pcie_gen_max_observed")]
    pcie_widths = [int(v) for v in tel_nums(all_runs, "telemetry_overall", "pcie_width_max_observed")]

    def per_gpu_tel_nums(rows: list[dict[str, Any]], win: str, idx: int, key: str) -> list[float]:
        out: list[float] = []
        for r in rows:
            w = r.get(win)
            if not isinstance(w, dict):
                continue
            for item in w.get("per_gpu") or []:
                if (
                    isinstance(item, dict)
                    and item.get("index") == idx
                    and isinstance(item.get(key), (int, float))
                    and not isinstance(item.get(key), bool)
                ):
                    out.append(float(item[key]))
        return out

    gpu_ids = sorted({
        item["index"]
        for r in all_runs
        for win in ("telemetry_prefill", "telemetry_decode", "telemetry_overall")
        for item in ((r.get(win) or {}).get("per_gpu") or [])
        if isinstance(item, dict) and isinstance(item.get("index"), int) and not isinstance(item.get("index"), bool)
    })

    agg: dict[str, Any] = {
        "cold_prompt_tokens_median": _med(nums(ok_cold or cold_runs, "prompt_tokens")),
        "cold_reused_tokens_median": _med(nums(ok_cold, "reused_tokens")),
        "cold_prompt_ms_median": _med(nums(ok_cold, "prompt_ms")),
        "cold_prefill_tok_s_median": _med(cold_pp),
        "cold_prefill_spread_pct": _spread_pct(cold_pp),
        "cold_decode_tok_s_median": _med(cold_tg),
        "cold_decode_spread_pct": _spread_pct(cold_tg),
        "cold_ttft_ms_median": _med(nums(ok_cold, "ttft_ms")),
        "reuse_prompt_tokens_median": _med(nums(ok_reuse, "prompt_tokens")),
        "reuse_reused_tokens_median": _med(nums(ok_reuse, "reused_tokens")),
        "reuse_ratio_median": round(statistics.median(nums(ok_reuse, "reuse_ratio")), 4) if nums(ok_reuse, "reuse_ratio") else None,
        "reuse_prompt_ms_median": _med(nums(ok_reuse, "prompt_ms")),
        "reuse_effective_prompt_tok_s_median": _med(nums(ok_reuse, "effective_prompt_tok_s")),
        "reuse_decode_tok_s_median": _med(reuse_tg),
        "reuse_decode_spread_pct": _spread_pct(reuse_tg),
        "reuse_ttft_ms_median": _med(nums(ok_reuse, "ttft_ms")),
        "drafts_offered_total": drafts_off_total,
        "drafts_accepted_total": drafts_acc_total,
        "draft_acceptance_rate": draft_rate,
        "expert_cache_hit_rate_median": round(statistics.median(nums(all_ok, "expert_cache_hit_rate")), 4) if nums(all_ok, "expert_cache_hit_rate") else None,
        "prefill_gpu_util_pct_mean": round(sum(pp_util) / len(pp_util), 1) if pp_util else None,
        "decode_gpu_util_pct_mean": round(sum(tg_util) / len(tg_util), 1) if tg_util else None,
        "prefill_pcie_rx_mb_s_mean": round(sum(pp_rx) / len(pp_rx), 2) if pp_rx else None,
        "decode_pcie_rx_mb_s_mean": round(sum(tg_rx) / len(tg_rx), 2) if tg_rx else None,
        "prefill_pcie_tx_mb_s_mean": round(sum(pp_tx) / len(pp_tx), 2) if pp_tx else None,
        "decode_pcie_tx_mb_s_mean": round(sum(tg_tx) / len(tg_tx), 2) if tg_tx else None,
        "peak_vram_used_mib": round(max(vram_peaks), 1) if vram_peaks else None,
        "min_vram_free_mib": round(min(vram_free_mins), 1) if vram_free_mins else None,
        "peak_shared_used_mib": round(max(shared_peaks), 1) if shared_peaks else None,
        "wddm_spill": None,
        "peak_ram_used_gib": round(max(ram_peaks), 2) if ram_peaks else None,
        "pcie_gen_under_load": max(pcie_gens) if pcie_gens else None,
        "pcie_width_under_load": max(pcie_widths) if pcie_widths else None,
    }
    if len(gpu_ids) > 1:
        per_gpu_agg: list[dict[str, Any]] = []
        for idx in gpu_ids:
            g_pp_u = per_gpu_tel_nums(cold_runs, "telemetry_prefill", idx, "gpu_util_pct_mean")
            g_tg_u = per_gpu_tel_nums(all_runs, "telemetry_decode", idx, "gpu_util_pct_mean")
            g_pp_rx = per_gpu_tel_nums(cold_runs, "telemetry_prefill", idx, "pcie_rx_mb_s_mean")
            g_tg_rx = per_gpu_tel_nums(all_runs, "telemetry_decode", idx, "pcie_rx_mb_s_mean")
            g_pp_tx = per_gpu_tel_nums(cold_runs, "telemetry_prefill", idx, "pcie_tx_mb_s_mean")
            g_tg_tx = per_gpu_tel_nums(all_runs, "telemetry_decode", idx, "pcie_tx_mb_s_mean")
            g_vram = per_gpu_tel_nums(all_runs, "telemetry_overall", idx, "vram_used_mib_max")
            g_vfree = per_gpu_tel_nums(all_runs, "telemetry_overall", idx, "vram_free_mib_min")
            g_shared = per_gpu_tel_nums(all_runs, "telemetry_overall", idx, "shared_used_mib_max")
            g_gen = [int(v) for v in per_gpu_tel_nums(all_runs, "telemetry_overall", idx, "pcie_gen_max_observed")]
            g_wid = [int(v) for v in per_gpu_tel_nums(all_runs, "telemetry_overall", idx, "pcie_width_max_observed")]
            per_gpu_agg.append(_allow_dict({
                "index": idx,
                "prefill_gpu_util_pct_mean": round(sum(g_pp_u) / len(g_pp_u), 1) if g_pp_u else None,
                "decode_gpu_util_pct_mean": round(sum(g_tg_u) / len(g_tg_u), 1) if g_tg_u else None,
                "prefill_pcie_rx_mb_s_mean": round(sum(g_pp_rx) / len(g_pp_rx), 2) if g_pp_rx else None,
                "decode_pcie_rx_mb_s_mean": round(sum(g_tg_rx) / len(g_tg_rx), 2) if g_tg_rx else None,
                "prefill_pcie_tx_mb_s_mean": round(sum(g_pp_tx) / len(g_pp_tx), 2) if g_pp_tx else None,
                "decode_pcie_tx_mb_s_mean": round(sum(g_tg_tx) / len(g_tg_tx), 2) if g_tg_tx else None,
                "peak_vram_used_mib": round(max(g_vram), 1) if g_vram else None,
                "min_vram_free_mib": round(min(g_vfree), 1) if g_vfree else None,
                "peak_shared_used_mib": round(max(g_shared), 1) if g_shared else None,
                "pcie_gen_under_load": max(g_gen) if g_gen else None,
                "pcie_width_under_load": max(g_wid) if g_wid else None,
            }, ALLOWED_PER_GPU_DEPTH_AGG_KEYS))
        agg["per_gpu"] = per_gpu_agg
    return _allow_dict(agg, ALLOWED_DEPTH_AGG_KEYS)


_RE_OVERFLOW_PROMPT = re.compile(r"prompt\s*\((\d+)\s*tokens\)", re.IGNORECASE)


def _execute_measured_request(
    client: TinteroClient,
    model_id: str,
    prompt_text: str,
    max_tokens: int,
    *,
    phase: str,
    repeat: int,
    target_prompt_tokens: int,
    temperature: float,
    reasoning_effort: str | None,
    seed: int,
    nvml_reader: T._Reader | None,
    gpu_index: int,
    sample_interval_s: float,
    gpu_indices: list[int] | None = None,
    win_shared_reader: T.WinSharedMemory | None = None,
) -> tuple[dict[str, Any], int | None]:
    """Run one request with live telemetry and reconcile against GET /metrics?requests=all.

    Returns (result_dict, overflow_reported_prompt_tokens_or_None).
    """
    before = client.get_json("/metrics?requests=all", timeout=10.0)
    before_total = clean_int(((before or {}).get("totals") or {}).get("requests"))

    sampler = PhaseTelemetrySampler(
        client=client, nvml_reader=nvml_reader, gpu_index=gpu_index,
        gpu_indices=gpu_indices, win_shared_reader=win_shared_reader,
        interval_s=sample_interval_s,
    )
    sampler.start()
    try:
        stream_res = client.stream_chat(
            model_id, prompt_text, max_tokens,
            temperature=temperature, reasoning_effort=reasoning_effort, seed=seed,
        )
    except DoctorHttpError as exc:
        sampler.stop()
        if exc.status == 400:
            m = _RE_OVERFLOW_PROMPT.search(exc.message)
            reported = int(m.group(1)) if m else None
            return _error_request_result(phase, repeat, target_prompt_tokens, "http_400_context_or_request"), reported
        code = f"http_{exc.status}" if exc.status is not None else "connection_error"
        return _error_request_result(phase, repeat, target_prompt_tokens, code), None
    finally:
        sampler.stop()

    after = client.get_json("/metrics?requests=all", timeout=10.0)
    metrics_row = None
    if isinstance(after, dict):
        after_total = clean_int((after.get("totals") or {}).get("requests"))
        reqs = after.get("requests") or []
        if reqs and isinstance(reqs[0], dict):
            if before_total is None or after_total is None or after_total > before_total:
                metrics_row = reqs[0]

    tel_pp, tel_tg, tel_all = sampler.split_summary(
        stream_res["t_start"], stream_res["t_first"], stream_res["t_end"]
    )
    result = _extract_request_result(
        phase, repeat, target_prompt_tokens, stream_res, metrics_row, tel_pp, tel_tg, tel_all
    )
    return result, None


def _signed_drift_pct(baseline: float | None, recheck: float | None) -> float | None:
    if baseline is None or recheck is None or baseline <= 0:
        return None
    return round((recheck - baseline) / baseline * 100.0, 2)


def compute_drift_check(
    nominal_depth: int,
    baseline_summary: dict[str, Any],
    recheck_run: dict[str, Any],
    *,
    threshold_pct: float = DRIFT_WARN_THRESHOLD_PCT,
) -> dict[str, Any]:
    """Compare end-of-sweep re-check at the first measured depth against its initial baseline."""
    base_pp = clean_float(baseline_summary.get("cold_prefill_tok_s_median"), 2)
    base_tg = clean_float(baseline_summary.get("cold_decode_tok_s_median"), 2)
    if recheck_run.get("status") != "ok":
        return _allow_dict({
            "nominal_depth": nominal_depth,
            "status": "error",
            "skip_reason": None,
            "baseline_prefill_tok_s": base_pp,
            "recheck_prefill_tok_s": None,
            "prefill_drift_pct": None,
            "baseline_decode_tok_s": base_tg,
            "recheck_decode_tok_s": None,
            "decode_drift_pct": None,
            "drift_pct": None,
            "threshold_pct": threshold_pct,
            "warning": False,
            "warning_message": None,
            "run": recheck_run,
        }, ALLOWED_DRIFT_CHECK_KEYS)

    rec_pp = clean_float(recheck_run.get("prefill_tok_s"), 2)
    rec_tg = clean_float(recheck_run.get("decode_tok_s"), 2)
    pp_drift = _signed_drift_pct(base_pp, rec_pp)
    tg_drift = _signed_drift_pct(base_tg, rec_tg)
    mags = [abs(x) for x in (tg_drift, pp_drift) if x is not None]
    drift_pct = round(max(mags), 2) if mags else None
    warning = bool(drift_pct is not None and drift_pct > threshold_pct)
    warning_msg = None
    if warning and drift_pct is not None:
        parts: list[str] = []
        if tg_drift is not None and abs(tg_drift) > threshold_pct:
            parts.append(f"decode {tg_drift:+.1f}% ({base_tg} -> {rec_tg} tok/s)")
        if pp_drift is not None and abs(pp_drift) > threshold_pct:
            parts.append(f"prefill {pp_drift:+.1f}% ({base_pp} -> {rec_pp} tok/s)")
        detail = ", ".join(parts) or f"{drift_pct:.1f}%"
        warning_msg = (
            f"Drift check at {format_depth_label(nominal_depth)} varied by {drift_pct:.1f}% "
            f"(>{threshold_pct:.0f}% threshold: {detail}); possible thermal throttling or external contention."
        )
    return _allow_dict({
        "nominal_depth": nominal_depth,
        "status": "ok",
        "skip_reason": None,
        "baseline_prefill_tok_s": base_pp,
        "recheck_prefill_tok_s": rec_pp,
        "prefill_drift_pct": pp_drift,
        "baseline_decode_tok_s": base_tg,
        "recheck_decode_tok_s": rec_tg,
        "decode_drift_pct": tg_drift,
        "drift_pct": drift_pct,
        "threshold_pct": threshold_pct,
        "warning": warning,
        "warning_message": warning_msg,
        "run": recheck_run,
    }, ALLOWED_DRIFT_CHECK_KEYS)


def check_dispersion(
    depth_entries: list[dict[str, Any]],
    *,
    threshold_ratio: float = DISPERSION_MIN_MAX_RATIO_THRESHOLD,
) -> list[dict[str, Any]]:
    """Flag same-mode (same depth and phase) request throughput where min drops below 60% of max."""
    alerts: list[dict[str, Any]] = []
    checks = (
        ("prefill_cold", "cold_runs", "prefill_tok_s"),
        ("prefill_cold", "cold_runs", "decode_tok_s"),
        ("prefix_reuse", "reuse_runs", "decode_tok_s"),
    )
    for entry in depth_entries:
        if entry.get("status") not in ("ok", "partial"):
            continue
        nominal = entry.get("nominal_depth")
        lbl = format_depth_label(nominal) if isinstance(nominal, int) else str(nominal)
        for phase_label, runs_key, metric_key in checks:
            vals = [
                float(r[metric_key])
                for r in (entry.get(runs_key) or [])
                if r.get("status") == "ok"
                and isinstance(r.get(metric_key), (int, float))
                and not isinstance(r.get(metric_key), bool)
                and math.isfinite(float(r[metric_key]))
                and float(r[metric_key]) > 0.0
            ]
            if len(vals) < 2:
                continue
            v_min = min(vals)
            v_max = max(vals)
            ratio = v_min / v_max
            if ratio < threshold_ratio - 1e-9:
                pct_of_max = round(ratio * 100.0, 1)
                thresh_pct = round(threshold_ratio * 100.0, 0)
                alerts.append(_allow_dict({
                    "nominal_depth": nominal,
                    "phase": phase_label,
                    "metric": metric_key,
                    "sample_count": len(vals),
                    "min_value": round(v_min, 2),
                    "max_value": round(v_max, 2),
                    "min_to_max_ratio": round(ratio, 4),
                    "threshold_ratio": threshold_ratio,
                    "message": (
                        f"High dispersion at {lbl} ({phase_label} {metric_key}): "
                        f"min {v_min:.2f} is {pct_of_max:.1f}% of max {v_max:.2f} "
                        f"(<{thresh_pct:.0f}% threshold across {len(vals)} runs); "
                        f"possible late disk I/O (PLE or tier-3) or CPU/GPU contention."
                    ),
                }, ALLOWED_DISPERSION_ALERT_KEYS))
    return alerts


def run_benchmark(
    client: TinteroClient,
    model_id: str,
    max_context: int | None,
    *,
    depths: list[int],
    gen_tokens: int,
    repeats: int,
    warmup_runs: int,
    run_prefix_reuse: bool,
    temperature: float,
    reasoning_effort: str | None,
    prompt_gen: DoctorPromptGenerator,
    nvml_reader: T._Reader | None,
    gpu_index: int = 0,
    gpu_indices: list[int] | None = None,
    win_shared_reader: T.WinSharedMemory | None = None,
    sample_interval_s: float = 0.5,
    simulated_engine: bool = False,
    coding: bool = False,
    log=lambda s: None,
) -> dict[str, Any]:
    """Run warmup + multi-depth cold-prefill and prefix-reuse benchmarks."""
    exact_tok = prompt_gen.tokenizer is not None
    profile = "coding" if (coding or prompt_gen.profile == "coding") else "standard"
    corpus_id = prompt_gen.corpus_id
    corpus_seed = prompt_gen.seed
    reuse_turns = CODING_EDIT_TURNS if (profile == "coding" and run_prefix_reuse) else 1
    warmup_results: list[dict[str, Any]] = []

    if max_context is None or max_context <= 0:
        return _allow_dict({
            "enabled": False,
            "skipped_reason": "unknown_max_context",
            "simulated_engine": simulated_engine,
            "workload_profile": profile,
            "corpus_id": corpus_id,
            "corpus_seed": corpus_seed,
            "sizing_method": "exact_local_tokenizer" if exact_tok else "calibrated_chars",
            "calibrated_chars_per_token": prompt_gen.chars_per_token if not exact_tok else None,
            "calibrated_template_overhead": prompt_gen.template_overhead if not exact_tok else None,
            "requested_depths": list(depths),
            "gen_tokens": gen_tokens,
            "repeats": repeats,
            "warmup_runs_requested": warmup_runs,
            "prefix_reuse_enabled": run_prefix_reuse,
            "temperature": temperature,
            "reasoning_effort_sent": reasoning_effort or "server-default",
            "max_context": max_context,
            "warmup": [],
            "depths": plan_depths(depths, max_context, gen_tokens,
                                  run_prefix_reuse=run_prefix_reuse, exact_tokenizer=exact_tok,
                                  reuse_turns=reuse_turns),
            "decode_summary": [],
            "drift_check": None,
            "dispersion_alerts": [],
        }, ALLOWED_BENCHMARK_KEYS)

    # 1. Warmup (separate from measured runs; also calibrates chars_per_token if no local tokenizer).
    warmup_gen = min(DEFAULT_WARMUP_GEN, max(1, max_context - MIN_PROMPT_TOKENS - 16))
    warmup_target = min(DEFAULT_WARMUP_TOKENS, max(MIN_PROMPT_TOKENS, max_context - warmup_gen - 32))
    if max_context > MIN_PROMPT_TOKENS + 16:
        for w_idx in range(max(0, warmup_runs)):
            log(f"[doctor] warmup {w_idx + 1}/{warmup_runs} (target ~{warmup_target} prompt tok, {warmup_gen} gen tok) ...")
            w_prompt = prompt_gen.build_prompt(
                warmup_target, tag=f"warmup-{w_idx + 1}", block_offset=w_idx * 17,
                reasoning_effort=reasoning_effort, max_tokens_cap=max_context - warmup_gen - 16,
            )
            w_res, overflow_n = _execute_measured_request(
                client, model_id, w_prompt, warmup_gen,
                phase="warmup", repeat=w_idx + 1, target_prompt_tokens=warmup_target,
                temperature=temperature, reasoning_effort=reasoning_effort, seed=100 + w_idx,
                nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
                win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
            )
            if w_res["status"] == "ok" and not exact_tok and w_res.get("prompt_tokens"):
                prompt_gen.update_calibration(w_prompt, w_res["prompt_tokens"])
            elif overflow_n and not exact_tok:
                prompt_gen.update_calibration(w_prompt, overflow_n)
            warmup_results.append(w_res)

    # 2. Plan depths respecting real max_context and reserving output room.
    plans = plan_depths(
        depths, max_context, gen_tokens,
        run_prefix_reuse=run_prefix_reuse, exact_tokenizer=exact_tok,
        reuse_turns=reuse_turns,
    )

    depth_entries: list[dict[str, Any]] = []
    decode_summary: list[dict[str, Any]] = []

    for d_idx, plan in enumerate(plans):
        nominal = plan["nominal_depth"]
        if plan["status"] != "planned":
            log(f"[doctor] depth {format_depth_label(nominal)}: skipped ({plan['skip_reason']})")
            depth_entries.append(_allow_dict({
                **plan,
                "cold_runs": [],
                "reuse_runs": [],
                "summary": None,
            }, ALLOWED_DEPTH_SUMMARY_KEYS))
            continue

        cold_target = plan["target_cold_prompt_tokens"]
        reuse_target = plan["target_reuse_prompt_tokens"]
        cold_runs: list[dict[str, Any]] = []
        reuse_runs: list[dict[str, Any]] = []

        for rep in range(1, repeats + 1):
            offset = (d_idx + 1) * 1000 + rep * 137
            tag_cold = f"cold-d{nominal}-r{rep}"
            cold_prompt = prompt_gen.build_prompt(
                cold_target, tag=tag_cold, block_offset=offset,
                reasoning_effort=reasoning_effort, max_tokens_cap=cold_target,
            )
            log(
                f"[doctor] depth {format_depth_label(nominal)} rep {rep}/{repeats}: "
                f"cold prefill (target {cold_target} tok, gen {gen_tokens}) ..."
            )
            cold_res, overflow_n = _execute_measured_request(
                client, model_id, cold_prompt, gen_tokens,
                phase="prefill_cold", repeat=rep, target_prompt_tokens=cold_target,
                temperature=temperature, reasoning_effort=reasoning_effort, seed=42 + rep,
                nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
                win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
            )
            # If character-calibrated prompt slightly overshot max_context, recalibrate once and retry.
            if cold_res["status"] == "error" and overflow_n and not exact_tok:
                prompt_gen.update_calibration(cold_prompt, overflow_n)
                suffix_res_total = DEFAULT_PREFIX_SUFFIX_TOKENS * reuse_turns if run_prefix_reuse else 0
                safe_cap = max(MIN_PROMPT_TOKENS, max_context - gen_tokens - suffix_res_total - 96)
                retry_target = min(cold_target, safe_cap)
                cold_prompt = prompt_gen.build_prompt(
                    retry_target, tag=tag_cold + "-cal", block_offset=offset,
                    reasoning_effort=reasoning_effort, max_tokens_cap=retry_target,
                )
                cold_res, _ = _execute_measured_request(
                    client, model_id, cold_prompt, gen_tokens,
                    phase="prefill_cold", repeat=rep, target_prompt_tokens=retry_target,
                    temperature=temperature, reasoning_effort=reasoning_effort, seed=42 + rep,
                    nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
                    win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
                )
            elif cold_res["status"] == "ok" and not exact_tok and cold_res.get("prompt_tokens"):
                prompt_gen.update_calibration(cold_prompt, cold_res["prompt_tokens"])

            cold_runs.append(cold_res)

            if run_prefix_reuse and cold_res["status"] == "ok":
                actual_cold_toks = cold_res.get("prompt_tokens") or cold_target
                running_prompt = cold_prompt
                running_tokens = actual_cold_toks
                for turn in range(1, reuse_turns + 1):
                    remaining_for_suffix = max_context - gen_tokens - running_tokens - 16
                    if remaining_for_suffix < 16:
                        break
                    suffix_budget = min(DEFAULT_PREFIX_SUFFIX_TOKENS, remaining_for_suffix)
                    reuse_tag = (
                        f"reuse-d{nominal}-r{rep}-e{turn}" if profile == "coding"
                        else f"reuse-d{nominal}-r{rep}"
                    )
                    reuse_prompt = prompt_gen.build_prefix_followup(
                        running_prompt, suffix_tokens=suffix_budget, tag=reuse_tag, edit_turn=turn,
                    )
                    turn_label = f" edit {turn}/{reuse_turns}" if profile == "coding" else ""
                    log(
                        f"[doctor] depth {format_depth_label(nominal)} rep {rep}/{repeats}: "
                        f"prefix reuse{turn_label} (+~{suffix_budget} tok, gen {gen_tokens}) ..."
                    )
                    reuse_repeat_idx = (rep - 1) * reuse_turns + turn if profile == "coding" else rep
                    target_reuse = (
                        (running_tokens + suffix_budget) if profile == "coding"
                        else (reuse_target or (running_tokens + suffix_budget))
                    )
                    reuse_res, _ = _execute_measured_request(
                        client, model_id, reuse_prompt, gen_tokens,
                        phase="prefix_reuse", repeat=reuse_repeat_idx,
                        target_prompt_tokens=target_reuse,
                        temperature=temperature, reasoning_effort=reasoning_effort,
                        seed=142 + reuse_repeat_idx,
                        nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
                        win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
                    )
                    reuse_runs.append(reuse_res)
                    if reuse_res["status"] != "ok":
                        break
                    running_prompt = reuse_prompt
                    running_tokens = reuse_res.get("prompt_tokens") or (running_tokens + suffix_budget)

        agg = _aggregate_depth(cold_runs, reuse_runs)
        status = "ok"
        if not any(r["status"] == "ok" for r in cold_runs):
            status = "error"
        elif any(r["status"] != "ok" for r in cold_runs + reuse_runs):
            status = "partial"
        depth_entries.append(_allow_dict({
            **plan,
            "status": status,
            "cold_runs": cold_runs,
            "reuse_runs": reuse_runs,
            "summary": agg,
        }, ALLOWED_DEPTH_SUMMARY_KEYS))

        if status == "ok":
            decode_summary.append({
                "nominal_depth": nominal,
                "actual_prompt_tokens_median": agg.get("cold_prompt_tokens_median"),
                "cold_decode_tok_s": agg.get("cold_decode_tok_s_median"),
                "reuse_decode_tok_s": agg.get("reuse_decode_tok_s_median"),
                "draft_acceptance_rate": agg.get("draft_acceptance_rate"),
                "expert_cache_hit_rate": agg.get("expert_cache_hit_rate_median"),
                "decode_gpu_util_pct": agg.get("decode_gpu_util_pct_mean"),
                "decode_pcie_rx_mb_s": agg.get("decode_pcie_rx_mb_s_mean"),
            })

    # 3. End-of-sweep drift check: repeat the first measured depth cold to detect throttling/contention.
    first_measured = next(
        (
            d for d in depth_entries
            if d.get("status") in ("ok", "partial")
            and isinstance(d.get("summary"), dict)
            and d.get("target_cold_prompt_tokens") is not None
        ),
        None,
    )
    if first_measured is not None:
        drift_nominal = first_measured["nominal_depth"]
        drift_target = first_measured["target_cold_prompt_tokens"]
        drift_prompt = prompt_gen.build_prompt(
            drift_target, tag=f"drift-d{drift_nominal}", block_offset=900000,
            reasoning_effort=reasoning_effort, max_tokens_cap=drift_target,
        )
        log(
            f"[doctor] drift check: repeating {format_depth_label(drift_nominal)} cold prefill "
            f"(target {drift_target} tok, gen {gen_tokens}) ..."
        )
        drift_res, overflow_n = _execute_measured_request(
            client, model_id, drift_prompt, gen_tokens,
            phase="drift_check", repeat=1, target_prompt_tokens=drift_target,
            temperature=temperature, reasoning_effort=reasoning_effort, seed=43,
            nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
            win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
        )
        if drift_res["status"] == "error" and overflow_n and not exact_tok:
            prompt_gen.update_calibration(drift_prompt, overflow_n)
            safe_cap = max(MIN_PROMPT_TOKENS, max_context - gen_tokens - 96)
            retry_target = min(drift_target, safe_cap)
            drift_prompt = prompt_gen.build_prompt(
                retry_target, tag=f"drift-d{drift_nominal}-cal", block_offset=900000,
                reasoning_effort=reasoning_effort, max_tokens_cap=retry_target,
            )
            drift_res, _ = _execute_measured_request(
                client, model_id, drift_prompt, gen_tokens,
                phase="drift_check", repeat=1, target_prompt_tokens=retry_target,
                temperature=temperature, reasoning_effort=reasoning_effort, seed=43,
                nvml_reader=nvml_reader, gpu_index=gpu_index, gpu_indices=gpu_indices,
                win_shared_reader=win_shared_reader, sample_interval_s=sample_interval_s,
            )
        drift_check = compute_drift_check(drift_nominal, first_measured["summary"], drift_res)
        if drift_check.get("warning") and drift_check.get("warning_message"):
            log(f"[doctor] warning: {drift_check['warning_message']}")
    else:
        drift_check = _allow_dict({
            "nominal_depth": None,
            "status": "skipped",
            "skip_reason": "no_measured_depth",
            "baseline_prefill_tok_s": None,
            "recheck_prefill_tok_s": None,
            "prefill_drift_pct": None,
            "baseline_decode_tok_s": None,
            "recheck_decode_tok_s": None,
            "decode_drift_pct": None,
            "drift_pct": None,
            "threshold_pct": DRIFT_WARN_THRESHOLD_PCT,
            "warning": False,
            "warning_message": None,
            "run": None,
        }, ALLOWED_DRIFT_CHECK_KEYS)

    # 4. Same-mode dispersion alerts (min < 60% of max within a single depth and phase).
    dispersion_alerts = check_dispersion(depth_entries)
    for alert in dispersion_alerts:
        if alert.get("message"):
            log(f"[doctor] warning: {alert['message']}")

    return _allow_dict({
        "enabled": True,
        "skipped_reason": None,
        "simulated_engine": simulated_engine,
        "workload_profile": profile,
        "corpus_id": corpus_id,
        "corpus_seed": corpus_seed,
        "sizing_method": "exact_local_tokenizer" if exact_tok else "calibrated_chars",
        "calibrated_chars_per_token": prompt_gen.chars_per_token if not exact_tok else None,
        "calibrated_template_overhead": prompt_gen.template_overhead if not exact_tok else None,
        "requested_depths": list(depths),
        "gen_tokens": gen_tokens,
        "repeats": repeats,
        "warmup_runs_requested": warmup_runs,
        "prefix_reuse_enabled": run_prefix_reuse,
        "temperature": temperature,
        "reasoning_effort_sent": reasoning_effort or "server-default",
        "max_context": max_context,
        "warmup": warmup_results,
        "depths": depth_entries,
        "decode_summary": decode_summary,
        "drift_check": drift_check,
        "dispersion_alerts": dispersion_alerts,
    }, ALLOWED_BENCHMARK_KEYS)


def analyze_wddm_spill(
    hardware: dict[str, Any],
    benchmark: dict[str, Any],
    *,
    gpu_index: int = 0,
) -> dict[str, Any]:
    """Detect silent Windows WDDM shared-memory spill without false positives from CUDA pinned host memory.

    Legitimate CUDA host pinned allocations (HostExpertStore, TINTERO_QWEN4_ZERO_COPY) appear in Windows
    shared GPU memory while dedicated VRAM still has headroom. Spill is flagged only when free dedicated VRAM
    drops below WDDM_SPILL_FREE_VRAM_MIB (1024 MiB) and shared GPU memory grows in a sustained way during a
    measured phase or relative to the last healthy baseline (or grows moderately alongside a sharp decode drop).
    """
    gpus = (hardware or {}).get("gpus") or []
    target_gpu = next((g for g in gpus if isinstance(g, dict) and g.get("index") == gpu_index), None)
    if target_gpu is None and gpus and isinstance(gpus[0], dict):
        target_gpu = gpus[0]

    gpu_vram_total = (
        float(target_gpu["vram_total_mib"])
        if isinstance(target_gpu, dict)
        and isinstance(target_gpu.get("vram_total_mib"), (int, float))
        and not isinstance(target_gpu.get("vram_total_mib"), bool)
        else None
    )
    baseline_shared = (
        float(target_gpu["shared_used_mib"])
        if isinstance(target_gpu, dict)
        and isinstance(target_gpu.get("shared_used_mib"), (int, float))
        and not isinstance(target_gpu.get("shared_used_mib"), bool)
        else None
    )
    baseline_free = (
        float(target_gpu["vram_free_mib"])
        if isinstance(target_gpu, dict)
        and isinstance(target_gpu.get("vram_free_mib"), (int, float))
        and not isinstance(target_gpu.get("vram_free_mib"), bool)
        else None
    )

    def _is_num(val: Any) -> bool:
        return isinstance(val, (int, float)) and not isinstance(val, bool)

    def _win_vram_free(w: Any) -> float | None:
        if not isinstance(w, dict):
            return None
        if _is_num(w.get("vram_free_mib_min")):
            return float(w["vram_free_mib_min"])
        if gpu_vram_total is not None and _is_num(w.get("vram_used_mib_max")):
            return max(0.0, gpu_vram_total - float(w["vram_used_mib_max"]))
        return None

    def _run_windows(run: dict[str, Any]) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for k in ("telemetry_prefill", "telemetry_decode", "telemetry_overall"):
            w = run.get(k)
            if isinstance(w, dict):
                out.append(w)
        return out

    warmup_runs = (benchmark or {}).get("warmup") or []
    depths = (benchmark or {}).get("depths") or []

    all_measured_runs: list[dict[str, Any]] = []
    for d in depths:
        if isinstance(d, dict):
            all_measured_runs.extend(d.get("cold_runs") or [])
            all_measured_runs.extend(d.get("reuse_runs") or [])

    has_run_shared = any(
        _is_num(w.get("shared_used_mib_max")) or _is_num(w.get("shared_used_mib_mean"))
        for r in (list(warmup_runs) + all_measured_runs)
        if isinstance(r, dict)
        for w in _run_windows(r)
    )
    has_any_shared = baseline_shared is not None or has_run_shared

    if not (benchmark or {}).get("enabled"):
        return _allow_dict({
            "available": has_any_shared,
            "detected": False,
            "reason": "benchmark_not_run" if has_any_shared else "shared_memory_telemetry_unavailable",
            "vram_free_threshold_mib": WDDM_SPILL_FREE_VRAM_MIB,
            "shared_growth_threshold_mib": WDDM_SPILL_GROWTH_MIB,
            "baseline_shared_used_mib": clean_float(baseline_shared, 1),
            "peak_shared_used_mib": clean_float(baseline_shared, 1),
            "max_shared_growth_mib": None,
            "min_vram_free_mib": clean_float(baseline_free, 1),
            "affected_depths": [],
            "warnings": [],
        }, ALLOWED_WDDM_SPILL_KEYS)

    if not has_any_shared:
        for d in depths:
            if isinstance(d, dict) and isinstance(d.get("summary"), dict):
                d["summary"]["wddm_spill"] = None
        return _allow_dict({
            "available": False,
            "detected": False,
            "reason": "shared_memory_telemetry_unavailable",
            "vram_free_threshold_mib": WDDM_SPILL_FREE_VRAM_MIB,
            "shared_growth_threshold_mib": WDDM_SPILL_GROWTH_MIB,
            "baseline_shared_used_mib": None,
            "peak_shared_used_mib": None,
            "max_shared_growth_mib": None,
            "min_vram_free_mib": None,
            "affected_depths": [],
            "warnings": [],
        }, ALLOWED_WDDM_SPILL_KEYS)

    ref_shared: float | None = baseline_shared
    peak_shared: float | None = baseline_shared
    min_vram_free: float | None = baseline_free
    max_growth_under_pressure: float | None = None
    any_vram_pressure = False
    affected_depths: list[int] = []
    trigger_kinds: set[str] = set()

    # Warmup runs with healthy VRAM headroom establish the pinned-host baseline before measured depths.
    for w_run in warmup_runs:
        if not isinstance(w_run, dict):
            continue
        ov = w_run.get("telemetry_overall")
        if not isinstance(ov, dict):
            continue
        w_free = _win_vram_free(ov)
        w_peak = float(ov["shared_used_mib_max"]) if _is_num(ov.get("shared_used_mib_max")) else None
        if w_peak is not None:
            peak_shared = w_peak if peak_shared is None else max(peak_shared, w_peak)
            if w_free is None or w_free >= WDDM_SPILL_FREE_VRAM_MIB:
                ref_shared = w_peak if ref_shared is None else max(ref_shared, w_peak)

    shallow_decode_tok_s: float | None = None

    for d in depths:
        if not isinstance(d, dict) or d.get("status") == "skipped" or not isinstance(d.get("summary"), dict):
            continue
        summary = d["summary"]
        runs = [r for r in ((d.get("cold_runs") or []) + (d.get("reuse_runs") or [])) if isinstance(r, dict)]

        depth_shared_peaks: list[float] = []
        depth_shared_means: list[float] = []
        depth_vram_frees: list[float] = []

        for r in runs:
            ov = r.get("telemetry_overall")
            if isinstance(ov, dict):
                if _is_num(ov.get("shared_used_mib_mean")):
                    depth_shared_means.append(float(ov["shared_used_mib_mean"]))
            for w in _run_windows(r):
                if _is_num(w.get("shared_used_mib_max")):
                    depth_shared_peaks.append(float(w["shared_used_mib_max"]))
                wf = _win_vram_free(w)
                if wf is not None:
                    depth_vram_frees.append(wf)

        if not depth_shared_peaks and not depth_shared_means:
            summary["wddm_spill"] = None
            continue

        depth_peak = max(depth_shared_peaks) if depth_shared_peaks else max(depth_shared_means)
        peak_shared = depth_peak if peak_shared is None else max(peak_shared, depth_peak)
        if summary.get("peak_shared_used_mib") is None:
            summary["peak_shared_used_mib"] = round(depth_peak, 1)

        depth_min_free = min(depth_vram_frees) if depth_vram_frees else None
        if depth_min_free is not None:
            if summary.get("min_vram_free_mib") is None:
                summary["min_vram_free_mib"] = round(depth_min_free, 1)
            min_vram_free = depth_min_free if min_vram_free is None else min(min_vram_free, depth_min_free)

        cur_decode = (
            float(summary["cold_decode_tok_s_median"])
            if _is_num(summary.get("cold_decode_tok_s_median"))
            else (float(summary["reuse_decode_tok_s_median"]) if _is_num(summary.get("reuse_decode_tok_s_median")) else None)
        )

        # Gate 1: >1 GiB free VRAM means shared GPU memory growth is legitimate host pinned memory, not WDDM spill.
        if depth_min_free is None or depth_min_free >= WDDM_SPILL_FREE_VRAM_MIB:
            summary["wddm_spill"] = False
            ref_shared = depth_peak if ref_shared is None else max(ref_shared, depth_peak)
            if shallow_decode_tok_s is None and cur_decode is not None:
                shallow_decode_tok_s = cur_decode
            continue

        any_vram_pressure = True

        # Within-window sustained growth while VRAM free is below threshold.
        within_deltas: list[float] = []
        for r in runs:
            for w in _run_windows(r):
                wf = _win_vram_free(w)
                if (wf is None or wf < WDDM_SPILL_FREE_VRAM_MIB) and _is_num(w.get("shared_used_mib_delta")):
                    within_deltas.append(float(w["shared_used_mib_delta"]))
        within_growth = max(within_deltas) if within_deltas else None

        # Cross-depth sustained growth relative to the last healthy shared-memory baseline.
        sustained_level = max(depth_shared_means) if depth_shared_means else depth_peak
        ref_growth = (sustained_level - ref_shared) if ref_shared is not None else None

        candidates = [v for v in (within_growth, ref_growth) if v is not None]
        depth_growth = max(candidates) if candidates else None
        if depth_growth is not None:
            max_growth_under_pressure = (
                depth_growth if max_growth_under_pressure is None else max(max_growth_under_pressure, depth_growth)
            )

        decode_drop_ratio = (
            (shallow_decode_tok_s - cur_decode) / shallow_decode_tok_s
            if shallow_decode_tok_s is not None and shallow_decode_tok_s > 0 and cur_decode is not None
            else None
        )

        sustained_spill = depth_growth is not None and depth_growth >= WDDM_SPILL_GROWTH_MIB
        decode_drop_spill = (
            depth_growth is not None
            and depth_growth >= WDDM_SPILL_DECODE_DROP_GROWTH_MIB
            and decode_drop_ratio is not None
            and decode_drop_ratio >= WDDM_SPILL_DECODE_DROP_RATIO
        )

        if sustained_spill or decode_drop_spill:
            summary["wddm_spill"] = True
            nominal = clean_int(d.get("nominal_depth"))
            if nominal is not None and nominal not in affected_depths:
                affected_depths.append(nominal)
            if sustained_spill:
                trigger_kinds.add("sustained")
            if decode_drop_spill:
                trigger_kinds.add("decode_drop")
        else:
            summary["wddm_spill"] = False
            if shallow_decode_tok_s is None and cur_decode is not None:
                shallow_decode_tok_s = cur_decode
            if ref_shared is None and depth_shared_means:
                ref_shared = min(depth_shared_means)

    detected = bool(affected_depths)
    warnings: list[str] = []
    if detected:
        reason = (
            "sustained_shared_growth_under_vram_pressure"
            if "sustained" in trigger_kinds
            else "shared_growth_and_decode_drop_under_vram_pressure"
        )
        depth_labels = ", ".join(format_depth_label(dep) for dep in affected_depths)
        min_free_s = f"{min_vram_free:.0f}" if min_vram_free is not None else "N/A"
        growth_s = f"+{max_growth_under_pressure:.0f}" if max_growth_under_pressure is not None else "N/A"
        peak_s = f"{peak_shared:.0f}" if peak_shared is not None else "N/A"
        if reason == "shared_growth_and_decode_drop_under_vram_pressure":
            warnings.append(
                f"WDDM spill detected (`wddm_spill`) at depth(s) {depth_labels}: "
                f"free VRAM dropped to {min_free_s} MiB (< {WDDM_SPILL_FREE_VRAM_MIB:.0f} MiB), "
                f"shared GPU memory grew by {growth_s} MiB (peak {peak_s} MiB), and decode throughput dropped sharply. "
                "Reduce --max-context, increase VRAM reserve, or lower expert/KV cache budget."
            )
        else:
            warnings.append(
                f"WDDM spill detected (`wddm_spill`) at depth(s) {depth_labels}: "
                f"free VRAM dropped to {min_free_s} MiB (< {WDDM_SPILL_FREE_VRAM_MIB:.0f} MiB) "
                f"while shared GPU memory grew by {growth_s} MiB (peak {peak_s} MiB). "
                "Reduce --max-context, increase VRAM reserve, or lower expert/KV cache budget."
            )
    elif not any_vram_pressure:
        reason = "vram_headroom_above_threshold"
    else:
        reason = "no_sustained_spill_detected"

    return _allow_dict({
        "available": True,
        "detected": detected,
        "reason": reason,
        "vram_free_threshold_mib": WDDM_SPILL_FREE_VRAM_MIB,
        "shared_growth_threshold_mib": WDDM_SPILL_GROWTH_MIB,
        "baseline_shared_used_mib": clean_float(baseline_shared, 1),
        "peak_shared_used_mib": clean_float(peak_shared, 1),
        "max_shared_growth_mib": clean_float(max_growth_under_pressure, 1),
        "min_vram_free_mib": clean_float(min_vram_free, 1),
        "affected_depths": affected_depths,
        "warnings": warnings,
    }, ALLOWED_WDDM_SPILL_KEYS)


# ------------------------------------------------------------------------------------------------ availability & notes
def build_availability_and_notes(
    hardware: dict[str, Any],
    gguf: dict[str, Any],
    engine_config: dict[str, Any],
    benchmark: dict[str, Any],
    diagnostics: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Explicitly separate unavailable metrics from real zeros and explain measurement limits."""
    gpus = hardware.get("gpus") or []
    drv = hardware.get("drivers") or {}
    probe_src = drv.get("probe_source") or "none"

    has_pcie_link = any(
        g.get("pcie_gen_current") is not None or g.get("pcie_gen_max") is not None or g.get("pcie_width_current") is not None
        for g in gpus
    )
    has_pcie_xfer = any(g.get("pcie_rx_mb_s") is not None or g.get("pcie_tx_mb_s") is not None for g in gpus)

    all_runs: list[dict[str, Any]] = []
    for d in benchmark.get("depths") or []:
        all_runs.extend(d.get("cold_runs") or [])
        all_runs.extend(d.get("reuse_runs") or [])
    ok_runs = [r for r in all_runs if r.get("status") == "ok"]

    has_per_req_hit = any(r.get("expert_cache_hit_rate") is not None for r in ok_runs)
    has_agg_ecache = bool(
        diagnostics.get("expert_cache_summary")
        or diagnostics.get("expert_traffic")
        or diagnostics.get("expert_cache_gpu_experts") is not None
    )
    has_draft_counters = any(r.get("drafts_offered") is not None for r in ok_runs)
    any_drafts_offered = any((r.get("drafts_offered") or 0) > 0 for r in ok_runs)
    reuse_runs = [r for d in (benchmark.get("depths") or []) for r in (d.get("reuse_runs") or []) if r.get("status") == "ok"]
    has_reused_field = any(r.get("reused_tokens") is not None for r in reuse_runs)
    any_prefix_reused = any((r.get("reused_tokens") or 0) > 0 for r in reuse_runs)
    wddm_info = benchmark.get("wddm_spill") if isinstance(benchmark.get("wddm_spill"), dict) else {}
    has_shared_mem = (
        any(g.get("shared_used_mib") is not None for g in gpus)
        or bool(wddm_info.get("available"))
        or any(
            isinstance(r.get("telemetry_overall"), dict) and r["telemetry_overall"].get("shared_used_mib_max") is not None
            for r in all_runs
        )
    )

    availability = _allow_dict({
        "gpu_telemetry": {
            "available": bool(gpus),
            "source": probe_src,
            "reason": None if gpus else "no_supported_gpu_telemetry_detected",
        },
        "pcie_link": {
            "available": has_pcie_link,
            "reason": None if has_pcie_link else (
                "windows_dxgi_pdh_has_no_pcie_counters" if probe_src == "windows_dxgi_pdh"
                else "pcie_link_counters_unavailable"
            ),
        },
        "pcie_transfers": {
            "available": has_pcie_xfer,
            "reason": (
                "nvml_20ms_sampled_throughput_not_total_bytes"
                if has_pcie_xfer
                else "pcie_throughput_not_supported_by_driver_or_backend"
            ),
        },
        "driver_info": {
            "available": bool(drv.get("nvidia_driver_version") or drv.get("amdgpu_driver_version")),
            "reason": None if (drv.get("nvidia_driver_version") or drv.get("amdgpu_driver_version"))
            else "driver_version_not_detected",
        },
        "gguf_metadata": {
            "available": bool(gguf.get("available")),
            "reason": gguf.get("unavailable_reason"),
        },
        "expert_cache_per_request": {
            "available": has_per_req_hit,
            "reason": None if has_per_req_hit else (
                "engine_did_not_emit_per_request_hits_lookups_in_done_line"
                if ok_runs else "benchmark_not_run"
            ),
        },
        "expert_cache_aggregate": {
            "available": has_agg_ecache,
            "reason": None if has_agg_ecache else "requires_managed_config_mode_or_engine_log",
        },
        "speculative_decoding": {
            "available": has_draft_counters,
            "drafts_observed": any_drafts_offered,
            "reason": (
                None if (has_draft_counters and any_drafts_offered)
                else "draft_counters_reported_zero_offered" if has_draft_counters
                else "engine_did_not_report_draft_counters" if ok_runs
                else "benchmark_not_run"
            ),
        },
        "prefix_reuse": {
            "available": has_reused_field,
            "reuse_observed": any_prefix_reused,
            "reason": (
                None if (has_reused_field and any_prefix_reused)
                else "prefix_reuse_reported_zero_reused_tokens" if has_reused_field
                else "prefix_reuse_not_run_or_not_reported"
            ),
        },
        "wddm_shared_memory": {
            "available": has_shared_mem,
            "reason": None if has_shared_mem else (
                "windows_wddm_only" if not T.WINDOWS else "windows_pdh_shared_memory_unavailable"
            ),
        },
    }, ALLOWED_AVAILABILITY_KEYS)

    notes: list[str] = [
        "Null/N/A values indicate unavailable metrics and are never coerced to 0; numeric 0 is a measured zero.",
        "Synthetic deterministic prompts isolate prefill, prefix reuse, and decode under fixed inputs; they do not match real chat workloads or different sampling/reasoning/context settings.",
    ]
    if benchmark.get("simulated_engine"):
        notes.append("SIMULATED ENGINE: results were collected against Tintero's mock engine and do not reflect real GPU performance.")
    if benchmark.get("workload_profile") == "coding":
        notes.append(
            f"Coding profile (`--coding`, corpus `{CODING_CORPUS_ID}`) uses synthetic source-code snapshots and repeated-edit turns; do not compare directly against default `{CORPUS_ID}` runs."
        )
    drift_info = benchmark.get("drift_check")
    if isinstance(drift_info, dict) and drift_info.get("warning") and drift_info.get("warning_message"):
        notes.append(str(drift_info["warning_message"]))
    for alert in benchmark.get("dispersion_alerts") or []:
        if isinstance(alert, dict) and alert.get("message"):
            notes.append(str(alert["message"]))
    if benchmark.get("sizing_method") == "calibrated_chars":
        notes.append(
            "Prompt lengths were character-calibrated against server-reported prompt_tokens (no local GGUF tokenizer loaded); compare actual_prompt_tokens rather than nominal depth labels."
        )
    if engine_config.get("reasoning_effort_default") and benchmark.get("reasoning_effort_sent") == "server-default":
        notes.append(
            f"Requests used the server's default reasoning effort ({engine_config['reasoning_effort_default']}); throughput differs between thinking-on and thinking-off runs."
        )
    if not has_agg_ecache:
        notes.append(
            "Aggregate expert-cache/host-store counters require either running `tintero doctor --config <preset>` (managed launch) or passing `--log <engine-log>`."
        )
    if drv.get("nvml_skipped_calls"):
        notes.append(
            "Some NVML calls were skipped for safety after crashing or timing out: " + ", ".join(drv["nvml_skipped_calls"])
        )
    wmma_diag = (diagnostics or {}).get("wmma_probe")
    if isinstance(wmma_diag, dict) and wmma_diag.get("status") == "fail":
        notes.append(
            f"RDNA 4 WMMA startup probe failed on {wmma_diag.get('arch') or 'unknown'} "
            f"(reason: {wmma_diag.get('reason') or 'layout_mismatch'})."
        )
    notes.extend(hardware.get("pcie_warnings") or [])
    if wddm_info.get("detected"):
        notes.extend(wddm_info.get("warnings") or [])
    return availability, notes


# ------------------------------------------------------------------------------------------------ schema validation
def validate_report_schema(report: dict[str, Any]) -> None:
    """Verify the final JSON report strictly obeys the top-level and section allowlists."""
    extra_top = set(report.keys()) - ALLOWED_TOP_LEVEL_KEYS
    if extra_top:
        raise ValueError(f"Disallowed top-level report keys: {sorted(extra_top)}")
    checks = [
        ("environment", ALLOWED_ENV_KEYS),
        ("hardware", ALLOWED_HARDWARE_KEYS),
        ("build", ALLOWED_BUILD_KEYS),
        ("gguf", ALLOWED_GGUF_KEYS),
        ("engine_config", ALLOWED_ENGINE_CONFIG_KEYS),
        ("benchmark", ALLOWED_BENCHMARK_KEYS),
        ("engine_diagnostics", ALLOWED_DIAGNOSTICS_KEYS),
        ("availability", ALLOWED_AVAILABILITY_KEYS),
    ]
    for section, allowed in checks:
        val = report.get(section)
        if not isinstance(val, dict):
            raise ValueError(f"Report section {section!r} must be a dict")
        extra = set(val.keys()) - allowed
        if extra:
            raise ValueError(f"Disallowed keys in {section}: {sorted(extra)}")
    memory = report["hardware"].get("memory", {})
    if not isinstance(memory, dict) or set(memory) - ALLOWED_MEMORY_KEYS:
        raise ValueError("Invalid hardware.memory")
    if "cgroup_v2" in memory:
        limits = memory["cgroup_v2"]
        if (report.get("mode") != "probe_only" or not isinstance(limits, dict)
                or set(limits) != CGROUP_BYTE_KEYS | {"status"} or limits["status"] not in CGROUP_STATUSES
                or any(v is not None and (type(v) is not int or not 0 <= v < 1 << 64)
                       for v in (limits[k] for k in CGROUP_BYTE_KEYS))):
            raise ValueError("Invalid hardware.memory.cgroup_v2")
    for gpu in (report.get("hardware") or {}).get("gpus") or []:
        extra = set(gpu.keys()) - ALLOWED_GPU_KEYS
        if extra:
            raise ValueError(f"Disallowed keys in hardware.gpus: {sorted(extra)}")
    for parent in ("build", "engine_diagnostics"):
        wp = (report.get(parent) or {}).get("wmma_probe")
        if wp is not None:
            if not isinstance(wp, dict):
                raise ValueError(f"{parent}.wmma_probe must be a dict")
            extra_w = set(wp.keys()) - ALLOWED_WMMA_PROBE_KEYS
            if extra_w:
                raise ValueError(f"Disallowed keys in {parent}.wmma_probe: {sorted(extra_w)}")

    remote = report["engine_diagnostics"].get("gpu1")
    if remote is not None:
        if not isinstance(remote, dict) or set(remote) - GPU1_FIELDS:
            raise ValueError("Invalid GPU 1 diagnostics")
        for layer in remote.get("layers", []):
            if not isinstance(layer, dict) or set(layer) - GPU1_LAYER_FIELDS:
                raise ValueError("Invalid GPU 1 layer")
        for phase in ("prefill", "decode"):
            metrics = remote.get(phase, {})
            if not isinstance(metrics, dict) or set(metrics) - GPU1_PHASE_FIELDS:
                raise ValueError("Invalid GPU 1 phase")

    def _validate_run_telemetry(run: dict[str, Any]) -> None:
        for win in ("telemetry_prefill", "telemetry_decode", "telemetry_overall"):
            w = run.get(win)
            if not isinstance(w, dict):
                continue
            extra_w = set(w.keys()) - ALLOWED_TELEMETRY_WINDOW_KEYS
            if extra_w:
                raise ValueError(f"Disallowed keys in {win}: {sorted(extra_w)}")
            for item in w.get("per_gpu") or []:
                extra_pg = set(item.keys()) - ALLOWED_PER_GPU_TELEMETRY_WINDOW_KEYS
                if extra_pg:
                    raise ValueError(f"Disallowed keys in {win}.per_gpu: {sorted(extra_pg)}")

    bench_sec = report.get("benchmark") or {}
    wp_prof = bench_sec.get("workload_profile")
    if wp_prof is not None and wp_prof not in ("standard", "coding"):
        raise ValueError(f"Invalid benchmark.workload_profile: {wp_prof!r}")
    for run in bench_sec.get("warmup") or []:
        extra_w = set(run.keys()) - ALLOWED_REQUEST_RESULT_KEYS
        if extra_w:
            raise ValueError(f"Disallowed keys in warmup result: {sorted(extra_w)}")
        _validate_run_telemetry(run)
    for depth in bench_sec.get("depths") or []:
        extra = set(depth.keys()) - ALLOWED_DEPTH_SUMMARY_KEYS
        if extra:
            raise ValueError(f"Disallowed keys in benchmark.depths: {sorted(extra)}")
        for run in (depth.get("cold_runs") or []) + (depth.get("reuse_runs") or []):
            extra_r = set(run.keys()) - ALLOWED_REQUEST_RESULT_KEYS
            if extra_r:
                raise ValueError(f"Disallowed keys in request result: {sorted(extra_r)}")
            _validate_run_telemetry(run)
        if isinstance(depth.get("summary"), dict):
            extra_s = set(depth["summary"].keys()) - ALLOWED_DEPTH_AGG_KEYS
            if extra_s:
                raise ValueError(f"Disallowed keys in depth summary: {sorted(extra_s)}")
            for item in depth["summary"].get("per_gpu") or []:
                extra_pg = set(item.keys()) - ALLOWED_PER_GPU_DEPTH_AGG_KEYS
                if extra_pg:
                    raise ValueError(f"Disallowed keys in depth summary.per_gpu: {sorted(extra_pg)}")
    dc = bench_sec.get("drift_check")
    if dc is not None:
        if not isinstance(dc, dict):
            raise ValueError("benchmark.drift_check must be a dict or None")
        extra_dc = set(dc.keys()) - ALLOWED_DRIFT_CHECK_KEYS
        if extra_dc:
            raise ValueError(f"Disallowed keys in benchmark.drift_check: {sorted(extra_dc)}")
        if dc.get("run") is not None:
            if not isinstance(dc["run"], dict):
                raise ValueError("benchmark.drift_check.run must be a dict or None")
            extra_dr = set(dc["run"].keys()) - ALLOWED_REQUEST_RESULT_KEYS
            if extra_dr:
                raise ValueError(f"Disallowed keys in drift_check.run: {sorted(extra_dr)}")
            _validate_run_telemetry(dc["run"])
    disp = bench_sec.get("dispersion_alerts")
    if disp is not None:
        if not isinstance(disp, list):
            raise ValueError("benchmark.dispersion_alerts must be a list")
        for alert in disp:
            if not isinstance(alert, dict):
                raise ValueError("Each item in benchmark.dispersion_alerts must be a dict")
            extra_da = set(alert.keys()) - ALLOWED_DISPERSION_ALERT_KEYS
            if extra_da:
                raise ValueError(f"Disallowed keys in benchmark.dispersion_alerts: {sorted(extra_da)}")
    wddm_spill = bench_sec.get("wddm_spill")
    if wddm_spill is not None:
        if not isinstance(wddm_spill, dict):
            raise ValueError("benchmark.wddm_spill must be a dict")
        extra_ws = set(wddm_spill.keys()) - ALLOWED_WDDM_SPILL_KEYS
        if extra_ws:
            raise ValueError(f"Disallowed keys in benchmark.wddm_spill: {sorted(extra_ws)}")
        if not isinstance(wddm_spill.get("available"), bool) or not isinstance(wddm_spill.get("detected"), bool):
            raise ValueError("benchmark.wddm_spill available and detected must be bool")
        if not isinstance(wddm_spill.get("affected_depths"), list) or any(
            type(d) is not int for d in wddm_spill["affected_depths"]
        ):
            raise ValueError("benchmark.wddm_spill.affected_depths must be a list of ints")
        if not isinstance(wddm_spill.get("warnings"), list) or any(
            not isinstance(w, str) for w in wddm_spill["warnings"]
        ):
            raise ValueError("benchmark.wddm_spill.warnings must be a list of strings")


# ------------------------------------------------------------------------------------------------ markdown renderer
def _fmt(val: Any, suffix: str = "", digits: int | None = None) -> str:
    if val is None:
        return "N/A"
    if isinstance(val, bool):
        return "yes" if val else "no"
    if isinstance(val, float) and digits is not None:
        return f"{val:.{digits}f}{suffix}"
    return f"{val}{suffix}"


def _fmt_wmma_probe(wp: dict[str, Any] | None) -> str | None:
    if not isinstance(wp, dict) or not wp.get("status"):
        return None
    st = wp["status"]
    if st == "pass":
        return (
            f"`pass` (`{_fmt(wp.get('arch'))}`, "
            f"f16 `{_fmt(wp.get('f16_passed'))}/{_fmt(wp.get('f16_total'))}`, "
            f"iu8 `{_fmt(wp.get('iu8_passed'))}/{_fmt(wp.get('iu8_total'))}`, "
            f"`{_fmt(wp.get('elapsed_ms'), ' ms', 2)}`)"
        )
    if st == "fail":
        extra = f", reason `{wp['reason']}`" if wp.get("reason") else ""
        return f"`fail` (`{_fmt(wp.get('arch'))}`{extra})"
    if st == "skip":
        reason = wp.get("reason") or "not_applicable"
        return f"`skip` (`{_fmt(wp.get('backend'))}`, arch `{_fmt(wp.get('arch'))}`, reason `{reason}`)"
    reason = wp.get("reason") or "unavailable"
    return f"`N/A` (reason: `{reason}`)"


def _render_gpu1(gpu: dict[str, Any]) -> list[str]:
    lines = [
        "", "### Qwen4 remote experts on GPU 1", "",
        f"- Copy path `{_fmt(gpu.get('copy_path'))}`, tile size `{_fmt(gpu.get('tile'))}` tokens",
    ]
    layers = gpu.get("layers", [])
    if layers:
        experts = sum(layer["experts"] for layer in layers)
        weight_mib = sum(layer["bytes"] for layer in layers) / 2**20
        ids = ", ".join(str(layer["index"]) for layer in layers)
        lines.append(f"- {experts} resident experts ({weight_mib:.1f} MiB) across {len(layers)} layers (`{ids}`)")
    if "bytes" in gpu:
        lines.append(f"- {gpu['prompt_rows']} prefill and {gpu['decode_rows']} decode expert-layer rows, "
                     f"{gpu['bytes']} payload bytes in total")
    if "prefill" in gpu or "decode" in gpu:
        lines += [
            "", "| Phase | Rows | Tiles | Payload (bytes) | Input (ms) | Output (ms) | GPU 1 compute (ms) | GPU 0 wait (ms) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for phase in ("prefill", "decode"):
            if phase in gpu:
                cells = [_fmt(gpu[phase].get(k)) for k in
                         ("rows", "tiles", "bytes", "input_ms", "output_ms", "compute_ms", "wait_ms")]
                lines.append(f"| {phase} | " + " | ".join(cells) + " |")
        lines += ["", "Engine totals include warmup. CUDA intervals overlap. Their sum does not measure wall time.",
                  "Enable `TINTERO_QWEN4_GPU1_PROFILE=1` for timings. Profiling can affect throughput."]
    lines.append("")
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    """Render a compact, readable Markdown report suitable for sharing in an issue."""
    env = report["environment"]
    hw = report["hardware"]
    cpu = hw["cpu"]
    mem = hw["memory"]
    drv = hw["drivers"]
    bld = report["build"]
    gguf = report["gguf"]
    cfg = report["engine_config"]
    bench = report["benchmark"]
    diag = report["engine_diagnostics"]
    avail = report["availability"]

    lines: list[str] = [
        "# Tintero Doctor Report",
        "",
        f"- Generated (UTC): `{report['generated_at_utc']}` | Mode: `{report['mode']}` | Schema: `v{report['schema_version']}`",
        f"- Tintero: `{_fmt(bld.get('tintero_version'))}` (`{bld.get('package_type')}`, commit `{_fmt(bld.get('git_commit'))}`, server `{_fmt(bld.get('server_engine_version'))}`)",
        f"- Binary: `{_fmt(bld.get('engine_binary_name'))}` (sha256 `{_fmt(bld.get('engine_binary_sha256_prefix'))}`)"
        + (f" | Bundled CUDA DLLs: `{', '.join(bld['bundled_cuda_dlls'])}`" if bld.get("bundled_cuda_dlls") else ""),
        *(
            [f"- WMMA probe: {_fmt_wmma_probe(bld.get('wmma_probe'))}"]
            if _fmt_wmma_probe(bld.get("wmma_probe")) is not None
            else []
        ),
        "",
        "## Hardware, Drivers & Memory",
        "",
        f"- OS: `{env.get('os_system')} {env.get('os_release')}` (`{env.get('architecture')}`), Python `{env.get('python_version')}`",
        f"- CPU: `{_fmt(cpu.get('name'))}` ({_fmt(cpu.get('physical_cores'))} cores / {_fmt(cpu.get('logical_threads'))} threads)",
        f"- RAM: `{_fmt(mem.get('ram_used_gib'), ' GiB', 2)}` used / `{_fmt(mem.get('ram_total_gib'), ' GiB', 2)}` total (`{_fmt(mem.get('ram_available_gib'), ' GiB', 2)}` available) | Pagefile/Swap: `{_fmt(mem.get('pagefile_or_swap_used_gib'), ' GiB', 2)}` / `{_fmt(mem.get('pagefile_or_swap_total_gib'), ' GiB', 2)}`",
        f"- Drivers: NVIDIA `{_fmt(drv.get('nvidia_driver_version'))}` | CUDA driver `{_fmt(drv.get('cuda_driver_version'))}` | AMDGPU `{_fmt(drv.get('amdgpu_driver_version'))}` (probe: `{drv.get('probe_source')}`)",
    ]

    if "cgroup_v2" in mem:
        limits = mem["cgroup_v2"]
        lines.append(
            f"- Local doctor cgroup v2 (`{limits['status']}`), bytes: "
            f"available estimate `{_fmt(limits['available_bytes'])}`, "
            f"host available `{_fmt(limits['host_available_bytes'])}`, "
            f"headroom to memory.max `{_fmt(limits['max_headroom_bytes'])}`, "
            f"to memory.high (pressure only) `{_fmt(limits['high_headroom_bytes'])}`. "
            "Visible limits only. Partial estimates can overstate available memory."
        )

    if hw["gpus"]:
        lines += [
            "",
            "| GPU | Vendor | Arch | VRAM used / total (MiB) | Shared (MiB) | Util % | PCIe link (cur / max) | PCIe RX / TX (MB/s) | Temp / Power |",
            "|---|---|---|---:|---:|---:|---|---:|---|",
        ]
        for g in hw["gpus"]:
            vram = f"{_fmt(g.get('vram_used_mib'), '', 0)} / {_fmt(g.get('vram_total_mib'), '', 0)}"
            shared_col = _fmt(g.get("shared_used_mib"), "", 0)
            cur_l = f"Gen{_fmt(g.get('pcie_gen_current'))} x{_fmt(g.get('pcie_width_current'))}"
            max_l = f"Gen{_fmt(g.get('pcie_gen_max'))} x{_fmt(g.get('pcie_width_max'))}"
            xfer = f"{_fmt(g.get('pcie_rx_mb_s'), '', 1)} / {_fmt(g.get('pcie_tx_mb_s'), '', 1)}"
            tp = f"{_fmt(g.get('temp_c'), ' C', 0)} / {_fmt(g.get('power_w'), ' W', 0)}"
            lines.append(
                f"| #{g.get('index')} {_fmt(g.get('name'))} | {_fmt(g.get('vendor'))} | {_fmt(g.get('arch'))} | {vram} | {shared_col} | "
                f"{_fmt(g.get('util_pct'), '%', 1)} | {cur_l} / {max_l} | {xfer} | {tp} |"
            )
    else:
        lines.append("- GPUs: none detected (`N/A`)")

    lines += ["", "## Model (GGUF) & Effective Engine Configuration", ""]
    if gguf.get("available"):
        routed = ", ".join(f"{k}:{v}" for k, v in (gguf.get("routed_expert_tensor_types") or {}).items()) or "N/A"
        lines += [
            f"- GGUF: `{_fmt(gguf.get('file_name'))}` (header sha256 `{_fmt(gguf.get('header_sha256_prefix'))}`, arch `{_fmt(gguf.get('architecture'))}`, name `{_fmt(gguf.get('general_name'))}`)",
            f"- Geometry: blocks `{_fmt(gguf.get('block_count'))}`, trained ctx `{_fmt(gguf.get('context_length'))}`, experts `{_fmt(gguf.get('expert_used_count'))}/{_fmt(gguf.get('expert_count'))}`, vocab `{_fmt(gguf.get('vocab_size'))}`, shards `{_fmt(gguf.get('shards_found'))}/{_fmt(gguf.get('split_count'))}` (`{_fmt(gguf.get('total_shards_size_gib'), ' GiB', 2)}`)",
            f"- Routed expert quant mix: `{routed}` | MTP tensors: `{_fmt(gguf.get('has_mtp_tensors'))}` | PLE tensors: `{_fmt(gguf.get('has_ple_tensors'))}`",
        ]
    else:
        lines.append(f"- GGUF: `N/A` (reason: `{_fmt(gguf.get('unavailable_reason'))}`)")

    lines += [
        f"- Engine: `{_fmt(cfg.get('engine'))}` (`{_fmt(cfg.get('backend'))}`), model `{_fmt(cfg.get('model_id'))}`, preset `{_fmt(cfg.get('preset_name'))}`",
        f"- Context & slots: `max_context={_fmt(cfg.get('max_context'))}` (trained `{_fmt(cfg.get('trained_context'))}`), active slots `{_fmt(cfg.get('active_slots'))}`, cache slots `{_fmt(cfg.get('cache_slots'))}`",
        f"- Memory/caching: KV `{_fmt(cfg.get('kv_cache_mode'))}`, elastic VMM `{_fmt(cfg.get('kv_elastic_vmm'))}`, prefix cache `{_fmt(cfg.get('prefix_cache_enabled'))}`",
        f"- Decoding: reasoning default `{_fmt(cfg.get('reasoning_effort_default'))}`, speculation `{', '.join(cfg.get('speculation_modes') or []) or 'off/unknown'}` (MTP=`{_fmt(cfg.get('mtp_enabled'))}`, DFlash2=`{_fmt(cfg.get('dflash_enabled'))}`, suffix_limit=`{_fmt(cfg.get('suffix_limit'))}`)",
    ]
    if cfg.get("effective_env_knobs"):
        knobs = ", ".join(f"{k}={v}" for k, v in sorted(cfg["effective_env_knobs"].items()))
        lines.append(f"- Allowlisted engine knobs: `{knobs}`")

    if diag.get("available"):
        lines += ["", "## Engine Diagnostics (Structured Log Counters)", ""]
        if diag.get("gpu1"):
            lines.extend(_render_gpu1(diag["gpu1"]))
        if _fmt_wmma_probe(diag.get("wmma_probe")) is not None:
            lines.append(f"- RDNA 4 WMMA startup probe: {_fmt_wmma_probe(diag.get('wmma_probe'))}")
        if diag.get("expert_cache_gpu_experts") is not None:
            if diag.get("host_pool_fallback_reason") is not None and diag.get("host_pool_experts") is None:
                host_pool_desc = (
                    f"pinned host pool `unavailable` "
                    f"(reason `{diag['host_pool_fallback_reason']}`, fallback `mmap-staging`)"
                )
            else:
                host_pool_desc = (
                    f"pinned host pool `{_fmt(diag.get('host_pool_experts'))}/{_fmt(diag.get('host_pool_total_experts'))}` "
                    f"(`{_fmt(diag.get('host_pool_gib'), ' GiB', 2)}`, tier `{_fmt(diag.get('host_pool_tier'))}`)"
                )
            lines.append(
                f"- Startup residency: GPU weights `{_fmt(diag.get('gpu_weights_gib'), ' GiB', 2)}`, "
                f"GPU expert cache `{diag['expert_cache_gpu_experts']}/{_fmt(diag.get('expert_cache_total_experts'))}` (`{_fmt(diag.get('expert_cache_gib'), ' GiB', 2)}`), "
                f"{host_pool_desc}"
            )
        elif diag.get("host_pool_fallback_reason") is not None:
            lines.append(
                f"- Pinned host pool: `unavailable` (reason `{diag['host_pool_fallback_reason']}`, fallback `mmap-staging`)"
            )
        if diag.get("host_pool_requested_gib") is not None and diag.get("host_pool_backed_off_gib") is not None:
            lines.append(
                f"- Pinned host pool backoff: requested `{_fmt(diag.get('host_pool_requested_gib'), ' GiB', 2)}` -> "
                f"allocated `{_fmt(diag.get('host_pool_backed_off_gib'), ' GiB', 2)}` (pinned allocation limit)"
            )
        if diag.get("kv_cache_mode") is not None:
            est = f", est. populated ~`{diag['kv_estimated_ctx']}` ctx" if diag.get("kv_estimated_ctx") is not None else ""
            lines.append(
                f"- KV cache: `{diag['kv_cache_mode']}`, mapped `{_fmt(diag.get('kv_mapped_gib'), ' GiB', 2)}` for `{_fmt(diag.get('kv_mapped_ctx'))}/{_fmt(diag.get('kv_max_ctx'))}` ctx, elastic=`{_fmt(diag.get('kv_elastic_mode'))}`{est}"
            )
        gate = diag.get("mtp_confidence")
        if gate:
            lines.append(f"- MTP confidence gate {'on' if gate['enabled'] else 'off'}, source `{gate['source']}`, "
                         f"min_p `{gate['min_p']:g}`, max steps `{gate['steps']}`")
        if diag.get("mtp_chains"):
            lines.append(f"- MTP chains shorter than requested: {diag['mtp_shortened']}/{diag['mtp_chains']}")
        ecs = diag.get("expert_cache_summary")
        if isinstance(ecs, dict):
            hr = f"{ecs['hit_rate'] * 100:.1f}%" if ecs.get("hit_rate") is not None else "N/A"
            dhr = f"{ecs['decode_hit_rate'] * 100:.1f}%" if ecs.get("decode_hit_rate") is not None else "N/A"
            lines.append(
                f"- Expert cache summary: `{ecs['hits']}` hits / `{ecs['misses']}` misses ({hr}), "
                f"decode `{ecs['decode_hits']}` hits / `{ecs['decode_misses']}` misses ({dhr}, bypass `{ecs['decode_bypasses']}`)"
            )
        for tr in diag.get("expert_traffic") or []:
            lines.append(
                f"- Expert traffic ({tr['phase']}): `{tr['tokens']}` tokens, `{tr['misses_per_token']}` misses/tok, `{tr['uploaded_mib_per_token']}` MiB/tok uploaded"
            )
        hs = diag.get("host_store_summary")
        if isinstance(hs, dict):
            rhr = f"{hs['ram_hit_rate'] * 100:.1f}%" if hs.get("ram_hit_rate") is not None else "N/A"
            lines.append(
                f"- Host store: `{hs['ram_hits']}` RAM hits, `{hs['disk_reads']}` disk reads (`{hs['disk_gib']}` GiB, {rhr} RAM hit, `{hs['demotes']}` demotes)"
            )

    lines += ["", "## Benchmark Results", ""]
    if not bench.get("enabled"):
        lines.append(f"Benchmark not executed (`{_fmt(bench.get('skipped_reason'))}`).")
    else:
        if bench.get("simulated_engine"):
            lines.append("> **WARNING: SIMULATED / MOCK ENGINE** — numbers below are synthetic test data, not real GPU measurements.")
            lines.append("")
        wddm_spill = bench.get("wddm_spill")
        if isinstance(wddm_spill, dict) and wddm_spill.get("detected"):
            for warn in wddm_spill.get("warnings") or ["WDDM shared GPU memory spill detected (`wddm_spill`)."]:
                lines.append(f"> **WARNING: WDDM shared memory spill (`wddm_spill`).** {warn}")
            lines.append("")
        profile_note = f", `profile={bench['workload_profile']}`" if bench.get("workload_profile") == "coding" else ""
        lines.append(
            f"- Corpus: `{bench['corpus_id']}` (seed `{bench['corpus_seed']}`, sizing `{bench['sizing_method']}`{profile_note}), "
            f"`gen={bench['gen_tokens']}`, `repeats={bench['repeats']}`, `temperature={bench['temperature']}`, "
            f"`reasoning_effort={bench['reasoning_effort_sent']}`, `max_context={bench['max_context']}`"
        )
        # Warmup section (explicitly separated)
        lines += ["", "### Warmup (Excluded from Depth Medians)", ""]
        if bench.get("warmup"):
            lines += [
                "| Run | Prompt tok | Reused | Output tok | Prompt (ms) | Prefill (tok/s) | Decode (tok/s) | TTFT (ms) | Status |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---|",
            ]
            for w in bench["warmup"]:
                lines.append(
                    f"| {w['repeat']} | {_fmt(w.get('prompt_tokens'))} | {_fmt(w.get('reused_tokens'))} | "
                    f"{_fmt(w.get('output_tokens'))} | {_fmt(w.get('prompt_ms'), '', 1)} | "
                    f"{_fmt(w.get('prefill_tok_s'), '', 1)} | {_fmt(w.get('decode_tok_s'), '', 1)} | "
                    f"{_fmt(w.get('ttft_ms'), '', 1)} | {w['status']} |"
                )
        else:
            lines.append("- No warmup runs executed.")

        # Main depth matrix separating cold prefill, prefix reuse, and decode
        lines += [
            "",
            "### Prefill (Cold), Prefix Reuse & Decode by Depth",
            "",
            "| Depth (actual tok) | Cold prefill (s / tok/s) | Cold decode (tok/s) | Prefix reuse (reused / prompt, s) | Warm decode (tok/s) | Draft acc | Expert hit | GPU util PP/TG | PCIe RX PP/TG (MB/s) | Peak VRAM (MiB) | Peak Shared (MiB) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        skipped_rows: list[str] = []
        for d in bench.get("depths") or []:
            lbl = format_depth_label(d["nominal_depth"])
            if d["status"] == "skipped":
                skipped_rows.append(f"- `{lbl}` (`{d['nominal_depth']}`): skipped (`{d['skip_reason']}`)")
                continue
            s = d.get("summary") or {}
            clamp_mark = "*" if d.get("clamped_for_output_reserve") else ""
            actual_str = _fmt(s.get("cold_prompt_tokens_median"), "", 0)
            shared_col = _fmt(s.get("peak_shared_used_mib"), "", 0)
            if s.get("wddm_spill") is True and shared_col != "N/A":
                shared_col += " (wddm_spill)"
            if d["status"] == "partial":
                counts = []
                for phase, key in (("cold", "cold_runs"), ("reuse", "reuse_runs")):
                    runs = d[key]
                    if runs:
                        passed = sum(r["status"] == "ok" for r in runs)
                        counts.append(f"{phase} {passed}/{len(runs)}")
                errors = sorted({r["error_code"] for r in d["cold_runs"] + d["reuse_runs"] if r.get("error_code")})
                lbl += f" **PARTIAL** ({', '.join(counts)} passed, {', '.join(errors)})"
            if d["status"] == "error":
                err_codes = sorted({r.get("error_code") or "error" for r in (d.get("cold_runs") or []) if r.get("status") == "error"})
                err_lbl = f"ERROR ({', '.join(err_codes) or 'error'})"
                util_col = f"{_fmt(s.get('prefill_gpu_util_pct_mean'), '%', 0)} / {_fmt(s.get('decode_gpu_util_pct_mean'), '%', 0)}"
                rx_col = f"{_fmt(s.get('prefill_pcie_rx_mb_s_mean'), '', 0)} / {_fmt(s.get('decode_pcie_rx_mb_s_mean'), '', 0)}"
                vram_col = _fmt(s.get("peak_vram_used_mib"), "", 0)
                lines.append(
                    f"| {lbl}{clamp_mark} ({actual_str}) | {err_lbl} | N/A | skipped | N/A | N/A | N/A | {util_col} | {rx_col} | {vram_col} | {shared_col} |"
                )
                continue
            pp_s = _fmt(s["cold_prompt_ms_median"] / 1000.0, "s", 2) if s.get("cold_prompt_ms_median") is not None else "N/A"
            pp_r = _fmt(s.get("cold_prefill_tok_s_median"), "", 1)
            cold_tg = _fmt(s.get("cold_decode_tok_s_median"), "", 1)
            if s.get("reuse_prompt_tokens_median") is not None:
                r_s = _fmt(s["reuse_prompt_ms_median"] / 1000.0, "s", 2) if s.get("reuse_prompt_ms_median") is not None else "N/A"
                reuse_col = f"{_fmt(s.get('reuse_reused_tokens_median'), '', 0)}/{_fmt(s.get('reuse_prompt_tokens_median'), '', 0)}, {r_s}"
            else:
                reuse_col = "N/A"
            warm_tg = _fmt(s.get("reuse_decode_tok_s_median"), "", 1)
            if s.get("draft_acceptance_rate") is not None:
                draft_col = f"{s['draft_acceptance_rate'] * 100:.1f}% ({s['drafts_accepted_total']}/{s['drafts_offered_total']})"
            elif s.get("drafts_offered_total") == 0:
                draft_col = "0 offered"
            else:
                draft_col = "N/A"
            ec_hit = f"{s['expert_cache_hit_rate_median'] * 100:.1f}%" if s.get("expert_cache_hit_rate_median") is not None else "N/A"
            util_col = f"{_fmt(s.get('prefill_gpu_util_pct_mean'), '%', 0)} / {_fmt(s.get('decode_gpu_util_pct_mean'), '%', 0)}"
            rx_col = f"{_fmt(s.get('prefill_pcie_rx_mb_s_mean'), '', 0)} / {_fmt(s.get('decode_pcie_rx_mb_s_mean'), '', 0)}"
            vram_col = _fmt(s.get("peak_vram_used_mib"), "", 0)
            lines.append(
                f"| {lbl}{clamp_mark} ({actual_str}) | {pp_s} / {pp_r} | {cold_tg} | {reuse_col} | "
                f"{warm_tg} | {draft_col} | {ec_hit} | {util_col} | {rx_col} | {vram_col} | {shared_col} |"
            )

        if any(d.get("clamped_for_output_reserve") for d in bench.get("depths") or []):
            lines.append("")
            lines.append(f"`*` Target prompt length was clamped below nominal depth to reserve `{bench['gen_tokens']}` output tokens and safety margin inside `max_context={bench['max_context']}`.")
        per_gpu_depths = [
            d for d in (bench.get("depths") or [])
            if d.get("status") != "skipped" and len((d.get("summary") or {}).get("per_gpu") or []) > 1
        ]
        if per_gpu_depths:
            lines += [
                "",
                "### Per-GPU Telemetry by Depth",
                "",
                "| Depth | GPU | GPU util PP/TG | PCIe RX PP/TG (MB/s) | PCIe TX PP/TG (MB/s) | Peak VRAM (MiB) | Peak Shared (MiB) | Link under load |",
                "|---|---|---:|---:|---:|---:|---:|---|",
            ]
            for d in per_gpu_depths:
                lbl = format_depth_label(d["nominal_depth"])
                for g in (d.get("summary") or {}).get("per_gpu") or []:
                    u_col = f"{_fmt(g.get('prefill_gpu_util_pct_mean'), '%', 0)} / {_fmt(g.get('decode_gpu_util_pct_mean'), '%', 0)}"
                    rx_col = f"{_fmt(g.get('prefill_pcie_rx_mb_s_mean'), '', 0)} / {_fmt(g.get('decode_pcie_rx_mb_s_mean'), '', 0)}"
                    tx_col = f"{_fmt(g.get('prefill_pcie_tx_mb_s_mean'), '', 0)} / {_fmt(g.get('decode_pcie_tx_mb_s_mean'), '', 0)}"
                    v_col = _fmt(g.get("peak_vram_used_mib"), "", 0)
                    sh_col = _fmt(g.get("peak_shared_used_mib"), "", 0)
                    link_col = (
                        f"Gen{g['pcie_gen_under_load']} x{g['pcie_width_under_load']}"
                        if g.get("pcie_gen_under_load") is not None and g.get("pcie_width_under_load") is not None
                        else "N/A"
                    )
                    lines.append(f"| {lbl} | #{g.get('index')} | {u_col} | {rx_col} | {tx_col} | {v_col} | {sh_col} | {link_col} |")
        if skipped_rows:
            lines += ["", "### Skipped Depths", ""] + skipped_rows

        drift_info = bench.get("drift_check")
        disp_alerts = bench.get("dispersion_alerts")
        if isinstance(drift_info, dict) or disp_alerts is not None:
            lines += ["", "### Reliability Checks (Drift & Dispersion)", ""]
            if isinstance(drift_info, dict):
                d_st = drift_info.get("status")
                if d_st == "ok":
                    d_lbl = format_depth_label(drift_info["nominal_depth"]) if isinstance(drift_info.get("nominal_depth"), int) else "N/A"
                    d_pct = _fmt(drift_info.get("drift_pct"), "%", 1)
                    tg_d = f"{drift_info['decode_drift_pct']:+.1f}%" if drift_info.get("decode_drift_pct") is not None else "N/A"
                    pp_d = f"{drift_info['prefill_drift_pct']:+.1f}%" if drift_info.get("prefill_drift_pct") is not None else "N/A"
                    verdict = "**WARNING**" if drift_info.get("warning") else "OK"
                    lines.append(
                        f"- End-of-sweep drift ({d_lbl} cold re-check): {verdict}, max variation `{d_pct}` "
                        f"(decode `{tg_d}`: `{_fmt(drift_info.get('baseline_decode_tok_s'), '', 1)}` -> `{_fmt(drift_info.get('recheck_decode_tok_s'), '', 1)}` tok/s; "
                        f"prefill `{pp_d}`: `{_fmt(drift_info.get('baseline_prefill_tok_s'), '', 1)}` -> `{_fmt(drift_info.get('recheck_prefill_tok_s'), '', 1)}` tok/s)"
                    )
                    if drift_info.get("warning") and drift_info.get("warning_message"):
                        lines.append(f"  - {drift_info['warning_message']}")
                elif d_st == "error":
                    d_lbl = format_depth_label(drift_info["nominal_depth"]) if isinstance(drift_info.get("nominal_depth"), int) else "N/A"
                    err_code = ((drift_info.get("run") or {}).get("error_code") or "error")
                    lines.append(f"- End-of-sweep drift ({d_lbl} cold re-check): error (`{err_code}`)")
                else:
                    lines.append(f"- End-of-sweep drift: skipped (`{_fmt(drift_info.get('skip_reason'))}`)")
            if disp_alerts:
                for alert in disp_alerts:
                    lines.append(f"- **WARNING** (dispersion): {alert.get('message')}")
            elif disp_alerts is not None:
                lines.append("- Request dispersion: OK (no same-mode min/max ratio below 60%).")

    lines += ["", "## Metric Availability & Limits", ""]
    for key, info in avail.items():
        state = "available" if info.get("available") else "unavailable (N/A)"
        reason = f" — {info['reason']}" if info.get("reason") else ""
        lines.append(f"- `{key}`: **{state}**{reason}")

    if report.get("comparability_notes"):
        lines += ["", "## Comparability & Privacy Notes", ""]
        for note in report["comparability_notes"]:
            lines.append(f"- {note}")
    lines.append(
        "- Privacy: generated strictly locally from an explicit field allowlist. No prompts, replies, API keys, personal paths, raw logs, or automatic uploads are included."
    )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------ managed server helper
def _free_loopback_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_server_ready(client: TinteroClient, proc: subprocess.Popen, timeout_s: float = 600.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"managed Tintero server exited early with code {proc.returncode}")
        health = client.get_json("/health", timeout=2.0)
        if isinstance(health, dict) and health.get("ready"):
            return health
        time.sleep(0.5)
    raise RuntimeError(f"managed Tintero server did not become ready within {timeout_s:.0f}s")


def _stop_managed_server(proc: subprocess.Popen) -> None:
    stdin = getattr(proc, "stdin", None)
    if stdin is not None:
        try:
            stdin.close()
        except OSError:
            pass
    if proc.poll() is not None:
        return
    if stdin is not None:
        try:
            proc.wait(timeout=30)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    if sys.platform == "win32" and hasattr(signal, "CTRL_BREAK_EVENT"):
        try:
            proc.send_signal(signal.CTRL_BREAK_EVENT)
            proc.wait(timeout=30)
            return
        except (OSError, subprocess.SubprocessError):
            pass
    try:
        proc.terminate()
        proc.wait(timeout=30)
    except (OSError, subprocess.SubprocessError):
        try:
            proc.kill()
            proc.wait(timeout=10)
        except (OSError, subprocess.SubprocessError):
            pass


def _cleanup_temp_dir(
    temp_dir: tempfile.TemporaryDirectory,
    log: Any = None,
    *,
    retries: int = 5,
    delay_s: float = 0.2,
) -> None:
    """Clean up a temporary directory without discarding a completed report on Windows file-lock errors."""
    last_exc: OSError | None = None
    attempts = max(1, retries)
    for attempt in range(attempts):
        try:
            temp_dir.cleanup()
            return
        except OSError as exc:
            last_exc = exc
            if attempt + 1 < attempts:
                time.sleep(delay_s)
    if log is not None and last_exc is not None:
        log(f"[doctor] warning: could not remove temporary directory ({last_exc}); continuing to save report.")


# ------------------------------------------------------------------------------------------------ orchestrator
def run_doctor(
    *,
    url: str | None = None,
    config_path: str | Path | None = None,
    model_path: str | Path | None = None,
    tokenizer_dir: str | Path | None = None,
    log_path: str | Path | None = None,
    api_key: str = "",
    depths: list[int] | None = None,
    gen_tokens: int = DEFAULT_GEN_TOKENS,
    repeats: int = 1,
    warmup_runs: int = 1,
    run_prefix_reuse: bool = True,
    no_bench: bool = False,
    coding: bool = False,
    memory_limits: bool = False,
    temperature: float = 0.0,
    reasoning_effort: str = "server-default",
    gpu_index: int = 0,
    max_context_override: int | None = None,
    request_timeout: float = 1800.0,
    startup_timeout: float = 600.0,
    sample_interval_s: float = 0.5,
    root: Path = ROOT,
    nvml_reader: T._Reader | None = None,
    win_shared_reader: T.WinSharedMemory | None = None,
    allow_nvidia_smi: bool = True,
    log=lambda s: None,
) -> dict[str, Any]:
    """Run hardware/config/GGUF probes and (optionally) the reproducible benchmark."""
    if memory_limits and (not no_bench or url):
        raise ValueError("--memory-limits requires local --no-bench without --url")
    cfg_p = Path(config_path) if config_path else None
    config_data: dict[str, Any] | None = None
    if cfg_p is not None:
        raw_cfg = json.loads(cfg_p.read_text(encoding="utf-8-sig"))
        if not isinstance(raw_cfg, dict):
            raise ValueError("config file must contain a JSON object")
        config_data = maya_names.env_in(raw_cfg)

    managed_proc: subprocess.Popen | None = None
    temp_dir: tempfile.TemporaryDirectory | None = None
    managed_log_path: Path | None = None
    effective_url = url
    mode = "probe_only" if no_bench and not url else ("attach" if url else "managed")

    # Resolve model path from CLI arg or config.
    resolved_model: Path | None = Path(model_path) if model_path else None
    if resolved_model is None and isinstance(config_data, dict):
        args_list = config_data.get("args") or []
        if "--model" in args_list[:-1]:
            m_arg = args_list[args_list.index("--model") + 1]
            cand = Path(config_data.get("cwd") or root) / m_arg
            resolved_model = cand

    own_nvml = nvml_reader is None
    reader = nvml_reader or T._Reader(quiet=True)
    reader.quiet = True
    owned_win_shared: T.WinSharedMemory | None = None

    try:
        # Start managed server when --config is given without --url and benchmarking is enabled.
        if effective_url is None and cfg_p is not None and not no_bench:
            mode = "managed"
            temp_dir = tempfile.TemporaryDirectory(prefix="tintero-doctor-")
            managed_log_path = Path(temp_dir.name) / "engine.log"
            managed_cfg_path = Path(temp_dir.name) / "doctor-config.json"
            port = _free_loopback_port()
            managed_cfg = dict(config_data or {})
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
            managed_cfg["env"] = managed_env
            managed_cfg_path.write_text(json.dumps(managed_cfg), encoding="utf-8")

            cmd = [
                sys.executable, str(root / "serve" / "server.py"),
                "--engine", "tintero",
                "--config", str(managed_cfg_path),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--parent-pipe",
            ]
            if model_path:
                cmd.extend(["--model", str(model_path)])
            if api_key:
                cmd.extend(["--api-key", api_key])
            env = {**os.environ, "MAYA_SERVER_LOG": "0"}
            log(f"[doctor] starting temporary local Tintero server on 127.0.0.1:{port} ...")
            popen_kwargs: dict[str, Any] = {
                "cwd": str(root),
                "env": env,
                "stdin": subprocess.PIPE,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if sys.platform == "win32" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
                popen_kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            managed_proc = subprocess.Popen(cmd, **popen_kwargs)
            effective_url = f"http://127.0.0.1:{port}"
            client = TinteroClient(effective_url, api_key=api_key, timeout=request_timeout)
            _wait_server_ready(client, managed_proc, timeout_s=startup_timeout)
            log("[doctor] managed server ready.")
        elif effective_url is not None:
            client = TinteroClient(effective_url, api_key=api_key, timeout=request_timeout)
        else:
            client = None

        server_health = client.get_json("/health") if client else None
        server_models = client.get_json("/v1/models") if client else None
        server_status = client.get_json("/v1/status") if client else None
        server_props = client.get_json("/props") if client else None
        server_metrics = client.get_json("/metrics?requests=all") if client else None

        if client is not None and server_health is None and server_metrics is None and server_models is None:
            raise RuntimeError("could not reach Tintero server at the specified URL")

        # Try reading local GGUF path from /props only if user didn't pass --model/--config model.
        if resolved_model is None and isinstance(server_props, dict) and server_props.get("model_path"):
            cand = Path(str(server_props["model_path"]))
            if cand.is_file():
                resolved_model = cand

        hardware = probe_hardware(nvml_reader=reader, server_metrics=server_metrics,
                                  allow_nvidia_smi=allow_nvidia_smi, memory_limits=memory_limits,
                                  win_shared_reader=win_shared_reader)
        build = probe_build(
            root=root, config=config_data, server_metrics=server_metrics,
            server_health=server_health, server_props=server_props,
        )
        gguf = probe_gguf(resolved_model)

        # Optional local tokenizer for exact prompt sizing.
        tok = None
        tmpl = None
        if tokenizer_dir and (Path(tokenizer_dir) / "vocab.json").is_file():
            try:
                import strata_tokenizer as ST
                tok = ST.Tokenizer.from_dir(Path(tokenizer_dir))
            except Exception:  # noqa: BLE001
                tok = None
        elif resolved_model is not None and resolved_model.is_file() and gguf.get("available"):
            try:
                from serve.server import gguf_frontend
                tok, tmpl = gguf_frontend(resolved_model)
            except Exception:  # noqa: BLE001
                tok = tmpl = None

        # Pre-benchmark engine config & diagnostics (may be enriched after managed shutdown).
        pre_diag = (
            parse_engine_log(Path(log_path).read_text(encoding="utf-8", errors="replace").splitlines(), source="user_log")
            if log_path and Path(log_path).is_file()
            else _allow_dict({"source": "none", "available": False, "unavailable_reason": "no_engine_log_provided"}, ALLOWED_DIAGNOSTICS_KEYS)
        )
        engine_config = collect_engine_config(
            url=effective_url,
            api_key_configured=bool(api_key),
            config_path=cfg_p,
            config_data=config_data,
            server_health=server_health,
            server_models=server_models,
            server_status=server_status,
            server_props=server_props,
            server_metrics=server_metrics,
            diagnostics=pre_diag,
        )

        # Detect whether target server is Tintero's mock engine.
        simulated_engine = bool(
            engine_config.get("backend") == "mock"
            or (engine_config.get("model_id") == "mock" and engine_config.get("engine") is None)
        )

        depth_list = list(depths) if depths is not None else list(DEFAULT_DEPTHS)
        profile = "coding" if coding else "standard"
        corpus_id = CODING_CORPUS_ID if coding else CORPUS_ID
        corpus_seed = CODING_CORPUS_SEED if coding else CORPUS_SEED
        reuse_turns = CODING_EDIT_TURNS if (coding and run_prefix_reuse) else 1
        if no_bench or client is None:
            benchmark = _allow_dict({
                "enabled": False,
                "skipped_reason": "no_bench_flag" if no_bench else "no_server_configured",
                "simulated_engine": simulated_engine,
                "workload_profile": profile,
                "corpus_id": corpus_id,
                "corpus_seed": corpus_seed,
                "sizing_method": "exact_local_tokenizer" if tok is not None else "calibrated_chars",
                "calibrated_chars_per_token": None,
                "calibrated_template_overhead": None,
                "requested_depths": depth_list,
                "gen_tokens": gen_tokens,
                "repeats": repeats,
                "warmup_runs_requested": warmup_runs,
                "prefix_reuse_enabled": run_prefix_reuse,
                "temperature": temperature,
                "reasoning_effort_sent": reasoning_effort,
                "max_context": engine_config.get("max_context"),
                "warmup": [],
                "depths": plan_depths(depth_list, engine_config.get("max_context"), gen_tokens,
                                      run_prefix_reuse=run_prefix_reuse, exact_tokenizer=tok is not None,
                                      reuse_turns=reuse_turns),
                "decode_summary": [],
                "drift_check": None,
                "dispersion_alerts": [],
            }, ALLOWED_BENCHMARK_KEYS)
        else:
            model_id = engine_config.get("model_id") or "qwen4"
            prompt_gen = DoctorPromptGenerator(seed=corpus_seed, tokenizer=tok, template=tmpl, profile=profile)
            probed_gpu_indices = [
                g["index"] for g in (hardware.get("gpus") or [])
                if isinstance(g.get("index"), int) and not isinstance(g.get("index"), bool)
            ]
            bench_gpu_indices = probed_gpu_indices if len(probed_gpu_indices) > 1 else None
            effective_win_shared = win_shared_reader
            if effective_win_shared is None and T.WINDOWS and probed_gpu_indices:
                probe_src = hardware["drivers"].get("probe_source")
                if probe_src == "nvml":
                    info_rep = reader.call({"op": "info", "idx": probed_gpu_indices}) or {}
                    shared_cards = [
                        {"index": clean_int(g.get("index")), "vendor": "nvidia", "pci": g.get("pci"), "name": g.get("name")}
                        for g in (info_rep.get("gpus") or [])
                        if isinstance(g, dict) and g.get("ok")
                    ]
                    if shared_cards:
                        owned_win_shared = T.WinSharedMemory(shared_cards)
                        effective_win_shared = owned_win_shared
                elif probe_src == "nvidia_smi":
                    shared_cards = [
                        {"index": g.get("index"), "vendor": "nvidia", "name": g.get("name")}
                        for g in (hardware.get("gpus") or [])
                        if isinstance(g, dict)
                    ]
                    if shared_cards:
                        owned_win_shared = T.WinSharedMemory(shared_cards)
                        effective_win_shared = owned_win_shared
            benchmark = run_benchmark(
                client,
                model_id,
                engine_config.get("max_context"),
                depths=depth_list,
                gen_tokens=gen_tokens,
                repeats=repeats,
                warmup_runs=warmup_runs,
                run_prefix_reuse=run_prefix_reuse,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                prompt_gen=prompt_gen,
                nvml_reader=reader if hardware["drivers"].get("probe_source") == "nvml" else None,
                gpu_index=gpu_index,
                gpu_indices=bench_gpu_indices,
                win_shared_reader=effective_win_shared,
                sample_interval_s=sample_interval_s,
                simulated_engine=simulated_engine,
                coding=coding,
                log=log,
            )

        benchmark["wddm_spill"] = analyze_wddm_spill(hardware, benchmark, gpu_index=gpu_index)

        # Shut down managed server cleanly so engine flushes its expert-cache shutdown summary.
        if managed_proc is not None:
            log("[doctor] stopping temporary local server to collect engine summary ...")
            _stop_managed_server(managed_proc)
            managed_proc = None

        diagnostics = pre_diag
        if managed_log_path is not None and managed_log_path.is_file():
            diagnostics = parse_engine_log(
                managed_log_path.read_text(encoding="utf-8", errors="replace").splitlines(),
                source="managed_engine_log",
            )
            # Re-collect engine config with parsed KV/elastic facts from managed log.
            engine_config = collect_engine_config(
                url=effective_url,
                api_key_configured=bool(api_key),
                config_path=cfg_p,
                config_data=config_data,
                server_health=server_health,
                server_models=server_models,
                server_status=server_status,
                server_props=server_props,
                server_metrics=server_metrics,
                diagnostics=diagnostics,
            )

        availability, notes = build_availability_and_notes(
            hardware, gguf, engine_config, benchmark, diagnostics
        )

        report = _allow_dict({
            "schema_version": SCHEMA_VERSION,
            "tool": "tintero-doctor",
            "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "mode": mode,
            "environment": _allow_dict({
                "os_system": platform.system() or None,
                "os_release": platform.release() or None,
                "os_version": platform.version()[:120] if platform.version() else None,
                "architecture": platform.machine() or None,
                "python_version": platform.python_version(),
            }, ALLOWED_ENV_KEYS),
            "hardware": hardware,
            "build": build,
            "gguf": gguf,
            "engine_config": engine_config,
            "benchmark": benchmark,
            "engine_diagnostics": diagnostics,
            "availability": availability,
            "comparability_notes": notes,
        }, ALLOWED_TOP_LEVEL_KEYS)
        validate_report_schema(report)
        return report
    finally:
        if managed_proc is not None:
            _stop_managed_server(managed_proc)
        if temp_dir is not None:
            _cleanup_temp_dir(temp_dir, log=log)
        if owned_win_shared is not None:
            owned_win_shared.close()
        if own_nvml:
            reader._stop()


# ------------------------------------------------------------------------------------------------ CLI
def build_parser(prog: str = "tintero.py doctor") -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog=prog,
        description=(
            "Run hardware, driver, PCIe, GGUF, and reproducible multi-depth performance diagnostics "
            "and write an anonymized JSON report plus Markdown summary locally."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  Attach to a running Tintero server:\n"
            "    START-TINTERO.bat doctor --url http://127.0.0.1:19257 --depths 1k,8k,32k,64k,128k,256k\n"
            "  Launch temporarily from a Qwen4 preset (captures engine cache diagnostics too):\n"
            "    START-TINTERO.bat doctor --config docs\\qwen4\\native-iq3-xxs.json --model C:\\Models\\Qwen4.gguf --quick\n"
            "  Probe hardware/build/GGUF without running inference:\n"
            "    START-TINTERO.bat doctor --no-bench --config docs\\qwen4\\native-iq3-xxs.json\n"
        ),
    )
    ap.add_argument("--url", help="base URL of an already-running Tintero server (e.g. http://127.0.0.1:19257)")
    ap.add_argument("--config", help="preset/config JSON (used to inspect settings or launch a temporary local server)")
    ap.add_argument("--model", help="local GGUF model path (for GGUF metadata inspection and exact tokenization)")
    ap.add_argument("--tokenizer", help="optional exported tokenizer directory for exact prompt sizing")
    ap.add_argument("--log", help="optional existing engine log file to parse allowlisted cache/KV counters from")
    ap.add_argument("--api-key", default=os.environ.get("TINTERO_API_KEY") or os.environ.get("MAYA_API_KEY") or "",
                    help="API key for protected server endpoints (never written to the report)")
    ap.add_argument("--depths", default=None,
                    help="comma-separated context depths (default: 1k,8k,32k,64k,128k,256k)")
    ap.add_argument("--quick", action="store_true",
                    help="shorthand for --depths 1k,8k,32k")
    ap.add_argument("--coding", action="store_true",
                    help="use synthetic coding and repeated-edit workload profile (privacy-safe)")
    ap.add_argument("--gen", type=int, default=DEFAULT_GEN_TOKENS,
                    help=f"output tokens reserved & generated per measured request (default: {DEFAULT_GEN_TOKENS})")
    ap.add_argument("--repeats", type=int, default=1,
                    help="measured repeats per depth (default: 1)")
    ap.add_argument("--warmup", type=int, default=1,
                    help="separate warmup requests before measured depths (default: 1)")
    ap.add_argument("--no-prefix-reuse", action="store_true",
                    help="skip the prefix-reuse follow-up phase")
    ap.add_argument("--no-bench", action="store_true",
                    help="collect hardware, driver, PCIe, build, GGUF, and config info without running inference")
    ap.add_argument("--memory-limits", action="store_true",
                    help="include local Linux cgroup v2 RAM headroom with --no-bench (without --url)")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help="sampling temperature for benchmark requests (default: 0 for deterministic greedy decode)")
    ap.add_argument("--reasoning-effort", default="server-default",
                    help="reasoning effort sent in requests: server-default, off/none, low, medium, high, max")
    ap.add_argument("--gpu", type=int, default=0,
                    help="GPU index for local NVML/AMD telemetry polling (default: 0)")
    ap.add_argument("--max-context", type=int, default=None,
                    help="override --max-context when launching a temporary managed server with --config")
    ap.add_argument("--timeout", type=float, default=1800.0,
                    help="per-request HTTP timeout in seconds (default: 1800)")
    ap.add_argument("--startup-timeout", type=float, default=600.0,
                    help="managed server startup timeout in seconds (default: 600)")
    ap.add_argument("--out", help="output path prefix without extension (writes <out>.json and <out>.md)")
    ap.add_argument("--out-json", help="explicit output path for the anonymized JSON report")
    ap.add_argument("--out-md", help="explicit output path for the human-readable Markdown summary")
    ap.add_argument("--out-dir", default=".", help="directory for default timestamped report files (default: .)")
    ap.add_argument("--stdout", action="store_true", help="also print the full Markdown summary to stdout")
    ap.add_argument("--tune", action="store_true",
                    help="run bounded local knob autotuning with exact token parity (same as `tintero.py tune`)")
    ap.add_argument("--quiet", action="store_true", help="suppress progress messages on stderr")
    return ap


def main(argv: list[str] | None = None, *, prog: str = "tintero.py doctor") -> int:
    raw_args = list(sys.argv[1:] if argv is None else argv)
    if "--tune" in raw_args:
        from serve.tune import main as tune_main
        tune_args = [a for a in raw_args if a != "--tune"]
        return tune_main(tune_args, prog=f"{prog} --tune")

    ap = build_parser(prog=prog)
    args = ap.parse_args(raw_args)

    if args.gen < 1:
        ap.error("--gen must be at least 1")
    if args.repeats < 1:
        ap.error("--repeats must be at least 1")
    if args.warmup < 0:
        ap.error("--warmup must be non-negative")
    if args.max_context is not None and args.max_context < MIN_PROMPT_TOKENS:
        ap.error(f"--max-context must be at least {MIN_PROMPT_TOKENS}")
    if not (0.0 <= args.temperature < float("inf")):
        ap.error("--temperature must be finite and non-negative")
    if not args.no_bench and not args.url and not args.config:
        ap.error("pass --url <server-url> to test a running server, --config <preset.json> to launch one locally, or --no-bench for a hardware/build probe")

    try:
        if args.depths is not None:
            depth_list = parse_depths(args.depths)
        elif args.quick:
            depth_list = list(QUICK_DEPTHS)
        else:
            depth_list = list(DEFAULT_DEPTHS)
    except ValueError as exc:
        ap.error(str(exc))

    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    if args.out:
        base = Path(args.out)
        json_path = Path(args.out_json) if args.out_json else base.with_suffix(".json")
        md_path = Path(args.out_md) if args.out_md else base.with_suffix(".md")
    else:
        out_dir = Path(args.out_dir)
        json_path = Path(args.out_json) if args.out_json else out_dir / f"tintero-doctor-{stamp}.json"
        md_path = Path(args.out_md) if args.out_md else out_dir / f"tintero-doctor-{stamp}.md"

    log = (lambda _s: None) if args.quiet else (lambda s: print(s, file=sys.stderr, flush=True))

    try:
        report = run_doctor(
            url=args.url,
            config_path=args.config,
            model_path=args.model,
            tokenizer_dir=args.tokenizer,
            log_path=args.log,
            api_key=args.api_key,
            depths=depth_list,
            gen_tokens=args.gen,
            repeats=args.repeats,
            warmup_runs=args.warmup,
            run_prefix_reuse=not args.no_prefix_reuse,
            no_bench=args.no_bench,
            coding=args.coding,
            memory_limits=args.memory_limits,
            temperature=args.temperature,
            reasoning_effort=args.reasoning_effort,
            gpu_index=args.gpu,
            max_context_override=args.max_context,
            request_timeout=args.timeout,
            startup_timeout=args.startup_timeout,
            log=log,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"tintero doctor: {exc}", file=sys.stderr)
        return 2

    md_text = render_markdown(report)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    md_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    md_path.write_text(md_text, encoding="utf-8")

    if args.stdout:
        sys.stdout.write(md_text)
    else:
        print(f"Tintero Doctor report written locally:\n  JSON: {json_path}\n  Markdown: {md_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
