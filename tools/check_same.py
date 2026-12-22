#!/usr/bin/env python3
"""Multi-temperature speculative and prefill parity verification tool for Tintero.

Subcommands:
  same   Run 3 passes from the same prefix (serial control 1, serial control 2, speculative)
         across temperatures (default 0.0, 0.7, 1.0) with a fixed seed, verifying token-ID
         and stop-reason identity.
  check  Compare token-by-token serial decode against block prefill (top-1 agreement and
         KL divergence when float32 logits are exposed).
  audit  Print the RNG / position-seeding parity capability matrix across Qwen4, Inkling,
         Glimmer, and NemoChonk.
"""
from __future__ import annotations

import argparse
from array import array
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
from typing import Any
import urllib.error
import urllib.request

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None  # type: ignore


DEFAULT_TEMPS = (0.0, 0.7, 1.0)
DEFAULT_SEED = 42
DEFAULT_GEN = 32
DEFAULT_CTX = 4096
DEFAULT_BLOCK_CHUNK = 128


# ------------------------------------------------------------------------------------------------ RNG capability audit
ENGINE_CAPABILITIES: dict[str, dict[str, Any]] = {
    "qwen4": {
        "engine_kind": "qwen4",
        "binary": "tintero",
        "seed_supported": True,
        "rng_kind": "sequential_mt19937_64",
        "position_seeded_rng": False,
        "spec_modes": ["mtp", "dflash", "dflash-coupled", "suffix"],
        "t_gt_0_spec_parity": {
            "mtp": True,
            "dflash-coupled": True,
            "suffix": True,
            "dflash": False,
        },
        "prefill_chunk_knob": "TINTERO_QWEN4_PREFILL_CHUNK",
        "logit_dump_knob": "TINTERO_QWEN4_DUMP_LOGITS",
        "source_refs": ["src/qwen4/protocol.cpp", "src/ik2/ik2_sampler.hpp"],
        "notes": (
            "Uses sequential per-request std::mt19937_64 (not position-hashed). "
            "MTP, suffix, and coupled DFlash2 (TINTERO_QWEN4_DFLASH_COUPLED=1) consume 1 RNG draw per "
            "committed position, matching serial at T>0 when verification logits agree. "
            "Default uncoupled DFlash2 rejection sampling consumes 1 or 2 draws per position."
        ),
    },
    "inkling": {
        "engine_kind": "inkling",
        "binary": "tintero",
        "seed_supported": True,
        "rng_kind": "sequential_mt19937_64",
        "position_seeded_rng": False,
        "spec_modes": ["draft", "suffix"],
        "t_gt_0_spec_parity": {
            "suffix": True,
            "draft": False,
        },
        "prefill_chunk_knob": "--chunk",
        "logit_dump_knob": "IK2_PREFILL_LOGITS_OUT",
        "source_refs": ["src/ik2/ik2_main.cu", "src/ik2/ik2_decode.cu", "src/ik2/ik2_sampler.hpp"],
        "notes": (
            "Uses sequential per-request std::mt19937_64 (not position-hashed). "
            "IK2_SUFFIX consumes 1 RNG draw per committed token and matches serial at T>0. "
            "--draft (DFlash/DSpark) draws draft uniforms and rejection samples from the shared request RNG, "
            "so only T=0.0 matches serial token-for-token until position-seeded RNG is wired."
        ),
    },
    "glimmer": {
        "engine_kind": "glimmer",
        "binary": "tintero-glimmer",
        "seed_supported": False,
        "rng_kind": "none_greedy_only",
        "position_seeded_rng": False,
        "spec_modes": ["draft"],
        "t_gt_0_spec_parity": {
            "draft": False,
        },
        "prefill_chunk_knob": "progressive_serve_reuse",
        "logit_dump_knob": "TINTERO_GLIMMER_LOGITS",
        "source_refs": ["src/glimmer/main.cu"],
        "notes": (
            "Greedy-only (T=0.0). --serve rejects sampling options other than temperature=0 "
            "and has no stochastic sampler or RNG."
        ),
    },
    "nemochonk": {
        "engine_kind": "nemochonk",
        "binary": "tintero",
        "seed_supported": True,
        "rng_kind": "sequential_mt19937_64",
        "position_seeded_rng": False,
        "spec_modes": [],
        "t_gt_0_spec_parity": {},
        "prefill_chunk_knob": "--chunk",
        "logit_dump_knob": None,
        "source_refs": ["src/nemochonk/protocol.cpp", "src/nemochonk/engine.cu"],
        "notes": (
            "Uses sequential per-request std::mt19937_64 (not position-hashed). "
            "Serial control runs are reproducible across T=0.0, 0.7, 1.0 with fixed seed. "
            "Speculation is off by default. TINTERO_NEMOCHONK_SPEC=1 enables suffix drafts, which can change tokens. "
            "No float32 logit dump is wired yet."
        ),
    },
}


# ------------------------------------------------------------------------------------------------ data models
@dataclass
class PassResult:
    label: str
    token_ids: list[int]
    stop_reason: str
    accepted: int = 0
    drafted: int = 0
    reused: int = 0
    prompt_ms: float | None = None
    decode_ms: float | None = None
    raw_text: str | None = None


@dataclass
class TempParityResult:
    temperature: float
    seed: int
    status: str  # "pass" | "fail" | "pass_serial_only" | "skipped"
    serial_match: bool | None = None
    spec_match: bool | None = None
    spec_status: str = "checked"  # "checked" | "skipped_unsupported" | "not_run"
    reason: str | None = None
    first_mismatch_index: int | None = None
    serial_1: dict[str, Any] | None = None
    serial_2: dict[str, Any] | None = None
    spec: dict[str, Any] | None = None


@dataclass
class LogitMetrics:
    rows: int
    vocab: int
    top1_matches: int
    top1_agreement: float
    first_top1_mismatch: int | None
    kl_serial_to_block_mean: float
    kl_serial_to_block_median: float
    kl_serial_to_block_max: float
    kl_serial_to_block_worst_row: int
    kl_block_to_serial_mean: float
    kl_block_to_serial_median: float
    kl_block_to_serial_max: float
    kl_block_to_serial_worst_row: int
    max_abs_diff: float
    min_cosine: float


# ------------------------------------------------------------------------------------------------ parsing helpers
def parse_tokens(spec: str) -> list[int]:
    raw = spec.strip()
    if raw.startswith("@"):
        raw = Path(raw[1:]).read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError("empty token list")
    parts = [p for p in re.split(r"[\s,]+", raw) if p]
    ids: list[int] = []
    for p in parts:
        val = int(p)
        if val < 0:
            raise ValueError(f"token ID must be non-negative, got {val}")
        ids.append(val)
    return ids


def parse_temps(spec: str) -> list[float]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if not parts:
        raise ValueError("at least one temperature is required")
    temps = [float(p) for p in parts]
    for t in temps:
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"invalid temperature {t!r}; expected finite >= 0")
    return temps


def parse_env_pairs(pairs: list[str] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in pairs or []:
        if "=" not in item:
            raise ValueError(f"invalid KEY=VALUE env assignment: {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = v
    return out


def detect_engine_kind(engine_path: Path | None, model_path: Path | None, explicit: str = "auto") -> str:
    if explicit != "auto":
        if explicit not in ENGINE_CAPABILITIES:
            raise ValueError(f"unknown engine kind {explicit!r}")
        return explicit
    if engine_path is not None and "glimmer" in engine_path.name.lower():
        return "glimmer"
    if model_path is not None and model_path.is_file():
        try:
            tools_dir = Path(__file__).resolve().parent
            if str(tools_dir) not in sys.path:
                sys.path.insert(0, str(tools_dir))
            import gguf_reader as GR  # type: ignore

            header = GR.read_gguf_header(model_path)
            arch = str((header.get("metadata") or {}).get("general.architecture") or "").lower()
            if arch in ("qwen4exp", "qwen35", "qwen4"):
                return "qwen4"
            if arch == "nemochonk":
                return "nemochonk"
            if "glimmer" in arch:
                return "glimmer"
            if arch:
                return "inkling"
        except Exception:
            pass
        lower_name = model_path.name.lower()
        if "qwen4" in lower_name or "qwen35" in lower_name or "qwen3.5" in lower_name:
            return "qwen4"
        if "nemochonk" in lower_name or "nemo" in lower_name:
            return "nemochonk"
        if "glimmer" in lower_name:
            return "glimmer"
    return "inkling"


def resolve_spec_mode(engine_kind: str, requested: str, has_draft: bool) -> str | None:
    if engine_kind == "nemochonk":
        return None
    if engine_kind == "glimmer":
        return "draft" if has_draft else None
    if engine_kind == "qwen4":
        if requested == "auto":
            return "dflash" if has_draft else "mtp"
        if requested in ("mtp", "dflash", "dflash-coupled", "suffix"):
            return requested
        raise ValueError(f"unsupported Qwen4 --spec-mode {requested!r}")
    if engine_kind == "inkling":
        if requested == "auto":
            return "draft" if has_draft else "suffix"
        if requested in ("draft", "suffix"):
            return requested
        raise ValueError(f"unsupported Inkling --spec-mode {requested!r}")
    raise ValueError(f"unknown engine kind {engine_kind!r}")


def check_spec_support(engine_kind: str, spec_mode: str | None, temp: float) -> tuple[bool, str | None]:
    """Return (supported, reason_if_unsupported) for running the speculative pass at `temp`."""
    if engine_kind == "nemochonk":
        return False, "nemochonk_no_speculative_decoder"
    if engine_kind == "glimmer":
        if temp > 0.0:
            return False, "glimmer_greedy_only_no_rng"
        if spec_mode is None:
            return False, "glimmer_no_draft_model_provided"
        return True, None
    if spec_mode is None:
        return False, f"{engine_kind}_no_spec_mode_configured"
    if temp == 0.0:
        return True, None
    cap = ENGINE_CAPABILITIES[engine_kind]
    if cap["t_gt_0_spec_parity"].get(spec_mode, False):
        return True, None
    if engine_kind == "inkling" and spec_mode == "draft":
        return False, "inkling_draft_non_position_seeded_rng"
    if engine_kind == "qwen4" and spec_mode == "dflash":
        return False, "qwen4_dflash_uncoupled_non_position_seeded_rng"
    return False, f"{engine_kind}_{spec_mode}_t_gt_0_unsupported"


# ------------------------------------------------------------------------------------------------ logit & KL math
def load_logits_matrix(path: Path, vocab: int | None = None) -> tuple[list[list[float]] | Any, int, int]:
    """Load a 2D float32 logit matrix from `.npy` or raw little-endian float32 binary."""
    if path.suffix.lower() == ".npy":
        if np is None:
            raise RuntimeError("numpy is required to read .npy logit files")
        arr = np.load(path, allow_pickle=False)
        if arr.ndim == 1:
            arr = arr.reshape(1, arr.shape[0])
        if arr.ndim != 2 or arr.dtype.kind != "f":
            raise ValueError(f"{path}: expected 1D/2D floating-point array, got {arr.dtype} {arr.shape}")
        arr = np.asarray(arr, dtype=np.float32)
        return arr, int(arr.shape[0]), int(arr.shape[1])

    size = path.stat().st_size
    if size == 0 or size % 4 != 0:
        raise ValueError(f"{path}: invalid raw float32 size {size}")
    total_floats = size // 4
    if vocab is None:
        rows, cols = 1, total_floats
    else:
        if vocab <= 0 or total_floats % vocab != 0:
            raise ValueError(
                f"{path}: {total_floats} float32 values are not divisible by --vocab {vocab}"
            )
        rows, cols = total_floats // vocab, vocab

    if np is not None:
        arr = np.fromfile(path, dtype="<f4").reshape(rows, cols)
        return arr, rows, cols

    buf = array("f")
    with path.open("rb") as fh:
        buf.frombytes(fh.read())
    if sys.byteorder != "little":
        buf.byteswap()
    matrix = [list(buf[r * cols : (r + 1) * cols]) for r in range(rows)]
    return matrix, rows, cols


def _row_log_softmax_py(row: list[float]) -> tuple[list[float], list[float], int]:
    best_idx = 0
    best_val = row[0]
    for i, x in enumerate(row):
        if not math.isfinite(x):
            raise ValueError("non-finite logit value")
        if x > best_val:
            best_val = x
            best_idx = i
    exps = [math.exp(x - best_val) for x in row]
    denom = sum(exps)
    log_denom = math.log(denom)
    log_probs = [(x - best_val) - log_denom for x in row]
    probs = [e / denom for e in exps]
    return log_probs, probs, best_idx


def compare_logit_matrices(serial_data: Any, block_data: Any) -> LogitMetrics:
    """Compute top-1 agreement, bidirectional KL divergence, max abs diff, and cosine similarity."""
    if np is not None and isinstance(serial_data, np.ndarray) and isinstance(block_data, np.ndarray):
        s_arr = np.asarray(serial_data, dtype=np.float64)
        b_arr = np.asarray(block_data, dtype=np.float64)
        if s_arr.ndim == 1:
            s_arr = s_arr.reshape(1, -1)
        if b_arr.ndim == 1:
            b_arr = b_arr.reshape(1, -1)
        if s_arr.shape != b_arr.shape:
            raise ValueError(f"logit shape mismatch: serial {s_arr.shape} vs block {b_arr.shape}")
        rows, vocab = int(s_arr.shape[0]), int(s_arr.shape[1])
        if rows == 0 or vocab == 0:
            raise ValueError("empty logit matrix")
        if not (np.isfinite(s_arr).all() and np.isfinite(b_arr).all()):
            raise ValueError("non-finite logit value detected")

        s_top = np.argmax(s_arr, axis=1)
        b_top = np.argmax(b_arr, axis=1)
        mismatches = np.flatnonzero(s_top != b_top)
        top1_matches = int(rows - len(mismatches))
        first_mismatch = int(mismatches[0]) if len(mismatches) else None

        s_shift = s_arr - np.max(s_arr, axis=1, keepdims=True)
        b_shift = b_arr - np.max(b_arr, axis=1, keepdims=True)
        s_logp = s_shift - np.log(np.sum(np.exp(s_shift), axis=1, keepdims=True))
        b_logp = b_shift - np.log(np.sum(np.exp(b_shift), axis=1, keepdims=True))
        s_prob = np.exp(s_logp)
        b_prob = np.exp(b_logp)

        kl_sb = np.maximum(0.0, np.sum(s_prob * (s_logp - b_logp), axis=1))
        kl_bs = np.maximum(0.0, np.sum(b_prob * (b_logp - s_logp), axis=1))
        max_abs = float(np.max(np.abs(s_arr - b_arr)))
        norms = np.linalg.norm(s_arr, axis=1) * np.linalg.norm(b_arr, axis=1)
        dots = np.sum(s_arr * b_arr, axis=1)
        cosines = np.where(norms > 0.0, dots / np.where(norms > 0.0, norms, 1.0), 1.0)

        worst_sb = int(np.argmax(kl_sb))
        worst_bs = int(np.argmax(kl_bs))
        return LogitMetrics(
            rows=rows,
            vocab=vocab,
            top1_matches=top1_matches,
            top1_agreement=top1_matches / rows,
            first_top1_mismatch=first_mismatch,
            kl_serial_to_block_mean=float(np.mean(kl_sb)),
            kl_serial_to_block_median=float(np.median(kl_sb)),
            kl_serial_to_block_max=float(kl_sb[worst_sb]),
            kl_serial_to_block_worst_row=worst_sb,
            kl_block_to_serial_mean=float(np.mean(kl_bs)),
            kl_block_to_serial_median=float(np.median(kl_bs)),
            kl_block_to_serial_max=float(kl_bs[worst_bs]),
            kl_block_to_serial_worst_row=worst_bs,
            max_abs_diff=max_abs,
            min_cosine=float(np.min(cosines)),
        )

    s_rows = serial_data.tolist() if hasattr(serial_data, "tolist") else serial_data
    b_rows = block_data.tolist() if hasattr(block_data, "tolist") else block_data
    if len(s_rows) != len(b_rows) or not s_rows:
        raise ValueError(f"logit row count mismatch: {len(s_rows)} vs {len(b_rows)}")
    rows = len(s_rows)
    vocab = len(s_rows[0])
    top1_matches = 0
    first_mismatch: int | None = None
    kl_sb_list: list[float] = []
    kl_bs_list: list[float] = []
    max_abs = 0.0
    min_cos = 1.0

    for idx, (sr, br) in enumerate(zip(s_rows, b_rows)):
        if len(sr) != vocab or len(br) != vocab:
            raise ValueError(f"row {idx}: vocab width mismatch")
        s_lp, s_p, s_top = _row_log_softmax_py(sr)
        b_lp, b_p, b_top = _row_log_softmax_py(br)
        if s_top == b_top:
            top1_matches += 1
        elif first_mismatch is None:
            first_mismatch = idx
        kl_sb = max(0.0, sum(p * (lp - blp) for p, lp, blp in zip(s_p, s_lp, b_lp)))
        kl_bs = max(0.0, sum(p * (lp - slp) for p, lp, slp in zip(b_p, b_lp, s_lp)))
        kl_sb_list.append(kl_sb)
        kl_bs_list.append(kl_bs)
        row_abs = max(abs(a - b) for a, b in zip(sr, br))
        if row_abs > max_abs:
            max_abs = row_abs
        na = math.sqrt(sum(a * a for a in sr))
        nb = math.sqrt(sum(b * b for b in br))
        cos = sum(a * b for a, b in zip(sr, br)) / (na * nb) if (na > 0 and nb > 0) else 1.0
        if cos < min_cos:
            min_cos = cos

    worst_sb = max(range(rows), key=lambda i: kl_sb_list[i])
    worst_bs = max(range(rows), key=lambda i: kl_bs_list[i])
    return LogitMetrics(
        rows=rows,
        vocab=vocab,
        top1_matches=top1_matches,
        top1_agreement=top1_matches / rows,
        first_top1_mismatch=first_mismatch,
        kl_serial_to_block_mean=statistics.fmean(kl_sb_list),
        kl_serial_to_block_median=statistics.median(kl_sb_list),
        kl_serial_to_block_max=kl_sb_list[worst_sb],
        kl_serial_to_block_worst_row=worst_sb,
        kl_block_to_serial_mean=statistics.fmean(kl_bs_list),
        kl_block_to_serial_median=statistics.median(kl_bs_list),
        kl_block_to_serial_max=kl_bs_list[worst_bs],
        kl_block_to_serial_worst_row=worst_bs,
        max_abs_diff=max_abs,
        min_cosine=min_cos,
    )


# ------------------------------------------------------------------------------------------------ native --serve client
class NativeServeSession:
    """Line-protocol client for `tintero --serve` and `tintero-glimmer --serve`."""

    def __init__(self, cmd: list[str], env: dict[str, str], *, engine_kind: str, timeout: float = 600.0):
        self.cmd = cmd
        self.env = env
        self.engine_kind = engine_kind
        self.timeout = timeout
        self.info: dict[str, str] = {}
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> "NativeServeSession":
        self.proc = subprocess.Popen(
            self.cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=self.env,
        )
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                code = self.proc.wait(timeout=5)
                raise RuntimeError(f"engine exited {code} before READY: {err.strip()}")
            s = line.strip()
            if s.startswith("INFO "):
                for tok in s.split()[1:]:
                    if "=" in tok:
                        k, v = tok.split("=", 1)
                        self.info[k] = v
            elif s.startswith("READY "):
                break
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.proc is None:
            return
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
                self.proc.stdin.close()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        for stream in (self.proc.stdin, self.proc.stdout, self.proc.stderr):
            if stream is not None and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass
        self.proc = None

    def generate(
        self,
        prompt_ids: list[int],
        *,
        limit: int,
        temperature: float,
        seed: int | None,
        label: str,
    ) -> PassResult:
        assert self.proc is not None and self.proc.stdin is not None and self.proc.stdout is not None
        ids_csv = ",".join(str(x) for x in prompt_ids)
        if self.engine_kind == "glimmer":
            if temperature != 0.0:
                raise ValueError("Glimmer only supports temperature=0")
            req = f"GEN {limit} temperature=0 {ids_csv}\n"
        else:
            temp_s = "0" if temperature == 0.0 else f"{temperature:g}"
            parts = ["GEN", str(limit), f"temperature={temp_s}"]
            if seed is not None and seed >= 0:
                parts.append(f"seed={seed}")
            parts.append(ids_csv)
            req = " ".join(parts) + "\n"

        self.proc.stdin.write(req)
        self.proc.stdin.flush()

        tokens: list[int] = []
        stop_reason = "unknown"
        accepted = 0
        drafted = 0
        reused = 0
        prompt_ms: float | None = None
        decode_ms: float | None = None

        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read() if self.proc.stderr else ""
                raise RuntimeError(f"engine closed stdout during {label}: {err.strip()}")
            s = line.strip()
            if not s or s.startswith("PP "):
                continue
            if s.startswith("ERR "):
                raise RuntimeError(f"engine error during {label}: {s[4:]}")
            if s.startswith("T "):
                tokens.append(int(s.split()[1]))
                continue
            if s.startswith("DONE "):
                # DONE <out> <prompt> <prompt_ms> <decode_ms> <reason> [accepted] [drafted] [reused] ...
                fields = s.split()
                if len(fields) >= 6:
                    prompt_ms = float(fields[3])
                    decode_ms = float(fields[4])
                    stop_reason = fields[5]
                if len(fields) >= 8:
                    accepted = int(fields[6])
                    drafted = int(fields[7])
                if len(fields) >= 9:
                    reused = int(fields[8])
                break

        return PassResult(
            label=label,
            token_ids=tokens,
            stop_reason=stop_reason,
            accepted=accepted,
            drafted=drafted,
            reused=reused,
            prompt_ms=prompt_ms,
            decode_ms=decode_ms,
        )


# ------------------------------------------------------------------------------------------------ HTTP client
def _http_json(url: str, payload: dict[str, Any] | None, *, api_key: str | None = None, timeout: float = 120.0) -> dict[str, Any]:
    headers = {"Accept": "application/json"}
    data: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def run_http_pass(
    base_url: str,
    *,
    prompt: str,
    limit: int,
    temperature: float,
    seed: int,
    label: str,
    model: str | None = None,
    api_key: str | None = None,
    timeout: float = 120.0,
) -> PassResult:
    base = base_url.rstrip("/")
    body: dict[str, Any] = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": limit,
        "temperature": temperature,
        "seed": seed,
        "stream": False,
    }
    if model:
        body["model"] = model
    reply = _http_json(f"{base}/v1/chat/completions", body, api_key=api_key, timeout=timeout)
    choices = reply.get("choices") or []
    if not choices:
        raise RuntimeError(f"HTTP server returned no choices during {label}")
    choice = choices[0]
    msg = choice.get("message") or {}
    content = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    finish_reason = str(choice.get("finish_reason") or "unknown")
    # Obtain token IDs via /tokenize when available; otherwise encode UTF-8 byte sequence as deterministic proxy IDs.
    token_ids: list[int]
    try:
        tok_resp = _http_json(f"{base}/tokenize", {"content": content}, api_key=api_key, timeout=timeout)
        raw_toks = tok_resp.get("tokens")
        if isinstance(raw_toks, list) and all(isinstance(x, int) for x in raw_toks):
            token_ids = list(raw_toks)
        else:
            token_ids = list(content.encode("utf-8"))
    except (urllib.error.URLError, OSError, ValueError):
        token_ids = list(content.encode("utf-8"))
    return PassResult(
        label=label,
        token_ids=token_ids,
        stop_reason=finish_reason,
        raw_text=content,
    )


# ------------------------------------------------------------------------------------------------ parity comparison
def first_token_diff(a: list[int], b: list[int]) -> int | None:
    for idx, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return idx
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


def compare_three_passes(
    *,
    temperature: float,
    seed: int,
    serial_1: PassResult,
    serial_2: PassResult,
    spec: PassResult | None,
    spec_skip_reason: str | None = None,
) -> TempParityResult:
    ctrl_diff = first_token_diff(serial_1.token_ids, serial_2.token_ids)
    serial_ok = ctrl_diff is None and serial_1.stop_reason == serial_2.stop_reason
    if not serial_ok:
        reason = (
            f"serial_control_stop_reason_mismatch:{serial_1.stop_reason}!={serial_2.stop_reason}"
            if ctrl_diff is None
            else f"serial_control_token_mismatch_at_{ctrl_diff}"
        )
        return TempParityResult(
            temperature=temperature,
            seed=seed,
            status="fail",
            serial_match=False,
            spec_match=None,
            spec_status="not_run" if spec is None else "checked",
            reason=reason,
            first_mismatch_index=ctrl_diff,
            serial_1=asdict(serial_1),
            serial_2=asdict(serial_2),
            spec=asdict(spec) if spec is not None else None,
        )

    if spec is None:
        return TempParityResult(
            temperature=temperature,
            seed=seed,
            status="pass_serial_only",
            serial_match=True,
            spec_match=None,
            spec_status="skipped_unsupported",
            reason=spec_skip_reason,
            serial_1=asdict(serial_1),
            serial_2=asdict(serial_2),
            spec=None,
        )

    spec_diff = first_token_diff(serial_1.token_ids, spec.token_ids)
    spec_ok = spec_diff is None and serial_1.stop_reason == spec.stop_reason
    if not spec_ok:
        reason = (
            f"spec_stop_reason_mismatch:{serial_1.stop_reason}!={spec.stop_reason}"
            if spec_diff is None
            else f"spec_token_mismatch_at_{spec_diff}"
        )
        return TempParityResult(
            temperature=temperature,
            seed=seed,
            status="fail",
            serial_match=True,
            spec_match=False,
            spec_status="checked",
            reason=reason,
            first_mismatch_index=spec_diff,
            serial_1=asdict(serial_1),
            serial_2=asdict(serial_2),
            spec=asdict(spec),
        )

    return TempParityResult(
        temperature=temperature,
        seed=seed,
        status="pass",
        serial_match=True,
        spec_match=True,
        spec_status="checked",
        reason=None,
        serial_1=asdict(serial_1),
        serial_2=asdict(serial_2),
        spec=asdict(spec),
    )


# ------------------------------------------------------------------------------------------------ native command builders
def build_native_serve_cmd(
    *,
    engine: Path,
    model: Path,
    engine_kind: str,
    ctx: int,
    speculative: bool,
    spec_mode: str | None,
    draft: Path | None,
    draft_width: int,
    extra_args: list[str],
    base_env: dict[str, str],
    extra_env: dict[str, str],
    verify_decode_math: bool = False,
) -> tuple[list[str], dict[str, str]]:
    env = dict(base_env)
    if engine_kind == "glimmer":
        cmd = [str(engine), "--serve", str(model), str(ctx)]
        if speculative and draft is not None:
            cmd.extend([str(draft), str(draft_width)])
        env["TINTERO_GLIMMER_NO_REUSE"] = "1"
    else:
        cmd = [str(engine), "--model", str(model), "--serve", "--ctx", str(ctx)]
        if engine_kind == "qwen4":
            env["TINTERO_QWEN4_PREFIX"] = "0"
            if not speculative:
                env["TINTERO_QWEN4_MTP"] = "0"
                env["TINTERO_QWEN4_SUFFIX_DRAFT"] = "0"
                env["TINTERO_QWEN4_SUFFIX_ONLY"] = "0"
            else:
                if verify_decode_math:
                    env["TINTERO_QWEN4_VERIFY_DECODE_MATH"] = "1"
                if spec_mode == "mtp":
                    env["TINTERO_QWEN4_MTP"] = "1"
                elif spec_mode == "suffix":
                    env["TINTERO_QWEN4_MTP"] = "0"
                    env["TINTERO_QWEN4_SUFFIX_ONLY"] = "1"
                    env["TINTERO_QWEN4_SUFFIX_MIN_PROMPT"] = "0"
                elif spec_mode in ("dflash", "dflash-coupled"):
                    if draft is None:
                        raise ValueError(f"--spec-mode {spec_mode} requires --draft")
                    cmd.extend(["--draft", str(draft)])
                    if spec_mode == "dflash-coupled":
                        env["TINTERO_QWEN4_DFLASH_COUPLED"] = "1"
        elif engine_kind == "inkling":
            if not speculative:
                env["IK2_SUFFIX"] = "0"
            else:
                if spec_mode == "draft":
                    if draft is None:
                        raise ValueError("--spec-mode draft requires --draft")
                    cmd.extend(["--draft", str(draft)])
                    env["IK2_SUFFIX"] = "0"
                elif spec_mode == "suffix":
                    env.setdefault("IK2_SUFFIX", "16")
        cmd.extend(extra_args)

    env.update(extra_env)
    return cmd, env


# ------------------------------------------------------------------------------------------------ subcommand: same
def run_same(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    temps = parse_temps(args.temps)
    seed = int(args.seed)
    limit = int(args.gen)
    results: list[TempParityResult] = []

    if args.url:
        if not args.prompt:
            raise ValueError("--url mode requires --prompt")
        spec_url = args.spec_url
        for temp in temps:
            s1 = run_http_pass(
                args.url, prompt=args.prompt, limit=limit, temperature=temp, seed=seed,
                label="serial_1", model=args.http_model, api_key=args.api_key, timeout=args.timeout,
            )
            s2 = run_http_pass(
                args.url, prompt=args.prompt, limit=limit, temperature=temp, seed=seed,
                label="serial_2", model=args.http_model, api_key=args.api_key, timeout=args.timeout,
            )
            sp = (
                run_http_pass(
                    spec_url, prompt=args.prompt, limit=limit, temperature=temp, seed=seed,
                    label="spec", model=args.http_model, api_key=args.api_key, timeout=args.timeout,
                )
                if spec_url
                else None
            )
            results.append(
                compare_three_passes(
                    temperature=temp,
                    seed=seed,
                    serial_1=s1,
                    serial_2=s2,
                    spec=sp,
                    spec_skip_reason=None if spec_url else "no_spec_url_provided",
                )
            )
        failed = any(r.status == "fail" for r in results) or (
            args.strict and any(r.spec_status != "checked" for r in results)
        )
        payload = {
            "mode": "same",
            "transport": "http",
            "seed": seed,
            "gen": limit,
            "temperatures": temps,
            "results": [asdict(r) for r in results],
            "passed": not failed,
        }
        return payload, int(failed)

    if not args.model or not args.tokens:
        raise ValueError("native `same` mode requires --model and --tokens (or pass --url and --prompt)")
    prompt_ids = parse_tokens(args.tokens)
    engine_path = Path(args.engine)
    model_path = Path(args.model)
    draft_path = Path(args.draft) if args.draft else None
    engine_kind = detect_engine_kind(engine_path, model_path, args.engine_kind)
    spec_mode = resolve_spec_mode(engine_kind, args.spec_mode, draft_path is not None)
    cap = ENGINE_CAPABILITIES[engine_kind]
    serial_extra_env = parse_env_pairs(args.serial_env)
    spec_extra_env = parse_env_pairs(args.spec_env)

    serial_cmd, serial_env = build_native_serve_cmd(
        engine=engine_path, model=model_path, engine_kind=engine_kind, ctx=args.ctx,
        speculative=False, spec_mode=None, draft=None, draft_width=args.draft_width,
        extra_args=args.extra_arg or [], base_env=dict(os.environ), extra_env=serial_extra_env,
    )

    need_spec_proc = any(
        check_spec_support(engine_kind, spec_mode, t)[0] or (args.force_spec_stochastic and spec_mode is not None and (engine_kind != "glimmer" or t == 0.0))
        for t in temps
    )
    spec_cmd: list[str] | None = None
    spec_env: dict[str, str] | None = None
    if need_spec_proc:
        spec_cmd, spec_env = build_native_serve_cmd(
            engine=engine_path, model=model_path, engine_kind=engine_kind, ctx=args.ctx,
            speculative=True, spec_mode=spec_mode, draft=draft_path, draft_width=args.draft_width,
            extra_args=args.extra_arg or [], base_env=dict(os.environ), extra_env=spec_extra_env,
            verify_decode_math=args.verify_decode_math,
        )

    def _run_temp(temp: float, serial_sess: NativeServeSession | None, spec_sess: NativeServeSession | None) -> TempParityResult:
        if engine_kind == "glimmer" and temp > 0.0:
            return TempParityResult(
                temperature=temp,
                seed=seed,
                status="skipped",
                serial_match=None,
                spec_match=None,
                spec_status="skipped_unsupported",
                reason="glimmer_greedy_only_no_rng",
            )
        spec_supported, skip_reason = check_spec_support(engine_kind, spec_mode, temp)
        run_spec = spec_supported or (args.force_spec_stochastic and spec_mode is not None and (engine_kind != "glimmer" or temp == 0.0))

        if args.fresh_per_pass:
            with NativeServeSession(serial_cmd, serial_env, engine_kind=engine_kind, timeout=args.timeout) as s1_s:
                s1 = s1_s.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="serial_1")
            with NativeServeSession(serial_cmd, serial_env, engine_kind=engine_kind, timeout=args.timeout) as s2_s:
                s2 = s2_s.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="serial_2")
            sp: PassResult | None = None
            if run_spec and spec_cmd is not None and spec_env is not None:
                with NativeServeSession(spec_cmd, spec_env, engine_kind=engine_kind, timeout=args.timeout) as sp_s:
                    sp = sp_s.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="spec")
        else:
            assert serial_sess is not None
            s1 = serial_sess.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="serial_1")
            s2 = serial_sess.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="serial_2")
            sp = (
                spec_sess.generate(prompt_ids, limit=limit, temperature=temp, seed=seed, label="spec")
                if (run_spec and spec_sess is not None)
                else None
            )

        return compare_three_passes(
            temperature=temp,
            seed=seed,
            serial_1=s1,
            serial_2=s2,
            spec=sp,
            spec_skip_reason=None if run_spec else skip_reason,
        )

    if args.fresh_per_pass:
        for temp in temps:
            results.append(_run_temp(temp, None, None))
    else:
        with NativeServeSession(serial_cmd, serial_env, engine_kind=engine_kind, timeout=args.timeout) as serial_sess:
            if spec_cmd is not None and spec_env is not None:
                with NativeServeSession(spec_cmd, spec_env, engine_kind=engine_kind, timeout=args.timeout) as spec_sess:
                    for temp in temps:
                        results.append(_run_temp(temp, serial_sess, spec_sess))
            else:
                for temp in temps:
                    results.append(_run_temp(temp, serial_sess, None))

    failed = any(r.status == "fail" for r in results) or (
        args.strict and any(r.status in ("skipped", "pass_serial_only") for r in results)
    )
    payload = {
        "mode": "same",
        "transport": "native",
        "engine_kind": engine_kind,
        "spec_mode": spec_mode,
        "rng_audit": cap,
        "seed": seed,
        "gen": limit,
        "prompt_len": len(prompt_ids),
        "temperatures": temps,
        "results": [asdict(r) for r in results],
        "passed": not failed,
    }
    return payload, int(failed)


# ------------------------------------------------------------------------------------------------ subcommand: check
def _parse_cli_generated_tokens(stdout: str, engine_kind: str) -> list[int]:
    for line in stdout.splitlines():
        s = line.strip()
        if s.startswith("generated:"):
            return [int(x) for x in s[len("generated:") :].split()]
    # Inkling CLI prints comma-separated token IDs on one line.
    if engine_kind == "inkling":
        for line in reversed(stdout.splitlines()):
            s = line.strip()
            if re.fullmatch(r"\d+(?:,\d+)*", s):
                return [int(x) for x in s.split(",")]
    return []


def run_check(args: argparse.Namespace) -> tuple[dict[str, Any], int]:
    # 1. Offline float32 logit-file comparison mode
    if args.serial_logits or args.block_logits:
        if not (args.serial_logits and args.block_logits):
            raise ValueError("offline `check` mode requires both --serial-logits and --block-logits")
        s_mat, s_rows, s_vocab = load_logits_matrix(Path(args.serial_logits), args.vocab)
        b_mat, b_rows, b_vocab = load_logits_matrix(Path(args.block_logits), args.vocab)
        if (s_rows, s_vocab) != (b_rows, b_vocab):
            raise ValueError(f"shape mismatch: serial {(s_rows, s_vocab)} vs block {(b_rows, b_vocab)}")
        metrics = compare_logit_matrices(s_mat, b_mat)
        passed = (
            metrics.top1_agreement >= args.min_top1
            and metrics.kl_serial_to_block_max <= args.max_kl
            and metrics.kl_block_to_serial_max <= args.max_kl
        )
        payload = {
            "mode": "check",
            "transport": "offline_logits",
            "kl_available": True,
            "metrics": asdict(metrics),
            "thresholds": {"min_top1": args.min_top1, "max_kl": args.max_kl},
            "passed": passed,
        }
        return payload, int(not passed)

    # 2. Native engine mode: serial token-by-token vs block prefill
    if not args.model or not args.tokens:
        raise ValueError("native `check` mode requires --model and --tokens (or --serial-logits and --block-logits)")
    prompt_ids = parse_tokens(args.tokens)
    engine_path = Path(args.engine)
    model_path = Path(args.model)
    engine_kind = detect_engine_kind(engine_path, model_path, args.engine_kind)
    cap = ENGINE_CAPABILITIES[engine_kind]
    extra_env = parse_env_pairs(args.env)
    ids_csv = ",".join(str(x) for x in prompt_ids)
    block_chunk = int(args.block_chunk)
    gen = int(args.gen)

    with tempfile.TemporaryDirectory(prefix="tintero_check_") as tmpdir:
        tmp = Path(tmpdir)
        serial_logits_file = tmp / "serial.f32"
        block_logits_file = tmp / "block.f32"
        serial_tokens: list[int] = []
        block_tokens: list[int] = []
        kl_available = False
        kl_reason: str | None = None
        logit_metrics: LogitMetrics | None = None

        if engine_kind == "inkling":
            base = [str(engine_path), "--model", str(model_path), "--tokens", ids_csv, "--gen", str(gen), "--ctx", str(args.ctx)]
            base.extend(args.extra_arg or [])
            env_s = {**os.environ, **extra_env, "IK2_SUFFIX": "0", "IK2_PREFILL_LOGITS_OUT": str(serial_logits_file)}
            env_b = {**os.environ, **extra_env, "IK2_SUFFIX": "0", "IK2_PREFILL_LOGITS_OUT": str(block_logits_file)}
            rs = subprocess.run([*base, "--chunk", "1"], capture_output=True, text=True, env=env_s, timeout=args.timeout)
            if rs.returncode != 0:
                raise RuntimeError(f"inkling serial prefill failed ({rs.returncode}): {rs.stderr.strip()}")
            rb = subprocess.run([*base, "--chunk", str(block_chunk)], capture_output=True, text=True, env=env_b, timeout=args.timeout)
            if rb.returncode != 0:
                raise RuntimeError(f"inkling block prefill failed ({rb.returncode}): {rb.stderr.strip()}")
            serial_tokens = _parse_cli_generated_tokens(rs.stdout, "inkling")
            block_tokens = _parse_cli_generated_tokens(rb.stdout, "inkling")
            if serial_logits_file.is_file() and block_logits_file.is_file() and serial_logits_file.stat().st_size > 0:
                total_f = serial_logits_file.stat().st_size // 4
                vocab = args.vocab or (total_f // len(prompt_ids))
                s_mat, _, _ = load_logits_matrix(serial_logits_file, vocab)
                b_mat, _, _ = load_logits_matrix(block_logits_file, vocab)
                logit_metrics = compare_logit_matrices(s_mat, b_mat)
                kl_available = True

        elif engine_kind == "qwen4":
            base = [str(engine_path), "--model", str(model_path), "--tokens", ids_csv, "--gen", str(gen), "--ctx", str(args.ctx)]
            base.extend(args.extra_arg or [])
            common_env = {
                **os.environ,
                **extra_env,
                "TINTERO_QWEN4_MTP": "0",
                "TINTERO_QWEN4_SUFFIX_DRAFT": "0",
                "TINTERO_QWEN4_SUFFIX_ONLY": "0",
                "TINTERO_QWEN4_PREFIX": "0",
            }
            env_s = {**common_env, "TINTERO_QWEN4_PREFILL_CHUNK": "1", "TINTERO_QWEN4_DUMP_LOGITS": str(serial_logits_file)}
            env_b = {**common_env, "TINTERO_QWEN4_PREFILL_CHUNK": str(block_chunk), "TINTERO_QWEN4_DUMP_LOGITS": str(block_logits_file)}
            rs = subprocess.run(base, capture_output=True, text=True, env=env_s, timeout=args.timeout)
            if rs.returncode != 0:
                raise RuntimeError(f"qwen4 serial prefill failed ({rs.returncode}): {rs.stderr.strip()}")
            rb = subprocess.run(base, capture_output=True, text=True, env=env_b, timeout=args.timeout)
            if rb.returncode != 0:
                raise RuntimeError(f"qwen4 block prefill failed ({rb.returncode}): {rb.stderr.strip()}")
            serial_tokens = _parse_cli_generated_tokens(rs.stdout, "qwen4")
            block_tokens = _parse_cli_generated_tokens(rb.stdout, "qwen4")
            if serial_logits_file.is_file() and block_logits_file.is_file() and serial_logits_file.stat().st_size > 0:
                s_mat, _, _ = load_logits_matrix(serial_logits_file, args.vocab)
                b_mat, _, _ = load_logits_matrix(block_logits_file, args.vocab)
                logit_metrics = compare_logit_matrices(s_mat, b_mat)
                kl_available = True

        elif engine_kind == "glimmer":
            # Block prefill: single cold request in direct JSON mode with TINTERO_GLIMMER_LOGITS.
            cmd_b = [str(engine_path), str(model_path), str(args.ctx)]
            env_b = {**os.environ, **extra_env, "TINTERO_GLIMMER_LOGITS": str(block_logits_file)}
            req_b = f"{gen} 1 " + " ".join(str(x) for x in prompt_ids) + "\n"
            rb = subprocess.run(cmd_b, input=req_b, capture_output=True, text=True, env=env_b, timeout=args.timeout)
            if rb.returncode != 0:
                raise RuntimeError(f"glimmer block prefill failed ({rb.returncode}): {rb.stderr.strip()}")
            row_b = json.loads(rb.stdout.strip().splitlines()[-1])
            block_tokens = [int(x) for x in row_b["tokens"]]

            # Token-by-token serial prefill: progressive 1-token steps in --serve mode with reuse enabled.
            cmd_s = [str(engine_path), "--serve", str(model_path), str(args.ctx)]
            env_s = {
                **os.environ,
                **extra_env,
                "TINTERO_GLIMMER_REUSE": "1",
                "TINTERO_GLIMMER_NO_REUSE": "0",
                "TINTERO_GLIMMER_LOGITS": str(serial_logits_file),
            }
            with NativeServeSession(cmd_s, env_s, engine_kind="glimmer", timeout=args.timeout) as sess:
                last_res: PassResult | None = None
                for k in range(1, len(prompt_ids) + 1):
                    step_limit = gen if k == len(prompt_ids) else 1
                    last_res = sess.generate(prompt_ids[:k], limit=step_limit, temperature=0.0, seed=None, label=f"step_{k}")
                assert last_res is not None
                serial_tokens = last_res.token_ids
            if serial_logits_file.is_file() and block_logits_file.is_file() and serial_logits_file.stat().st_size > 0:
                # Glimmer appends one vocab vector per request; take the final row from the serial dump.
                b_mat, _, vocab = load_logits_matrix(block_logits_file, args.vocab)
                s_all, s_rows, _ = load_logits_matrix(serial_logits_file, vocab)
                s_last = s_all[-1:] if hasattr(s_all, "__getitem__") else [s_all[s_rows - 1]]
                logit_metrics = compare_logit_matrices(s_last, b_mat)
                kl_available = True

        elif engine_kind == "nemochonk":
            base = [str(engine_path), "--model", str(model_path), "--tokens", ids_csv, "--gen", str(gen), "--ctx", str(args.ctx)]
            base.extend(args.extra_arg or [])
            env = {**os.environ, **extra_env}
            rs = subprocess.run([*base, "--chunk", "1"], capture_output=True, text=True, env=env, timeout=args.timeout)
            if rs.returncode != 0:
                raise RuntimeError(f"nemochonk serial prefill failed ({rs.returncode}): {rs.stderr.strip()}")
            rb = subprocess.run([*base, "--chunk", str(block_chunk)], capture_output=True, text=True, env=env, timeout=args.timeout)
            if rb.returncode != 0:
                raise RuntimeError(f"nemochonk block prefill failed ({rb.returncode}): {rb.stderr.strip()}")
            serial_tokens = _parse_cli_generated_tokens(rs.stdout, "nemochonk")
            block_tokens = _parse_cli_generated_tokens(rb.stdout, "nemochonk")
            kl_available = False
            kl_reason = "nemochonk_no_logit_dump_exposed"

        else:
            raise ValueError(f"unsupported engine kind {engine_kind!r}")

    tok_len = max(len(serial_tokens), len(block_tokens))
    tok_matches = sum(1 for a, b in zip(serial_tokens, block_tokens) if a == b)
    tok_agreement = (tok_matches / tok_len) if tok_len > 0 else 1.0
    tok_diff = first_token_diff(serial_tokens, block_tokens)

    if logit_metrics is not None:
        passed = (
            logit_metrics.top1_agreement >= args.min_top1
            and logit_metrics.kl_serial_to_block_max <= args.max_kl
            and logit_metrics.kl_block_to_serial_max <= args.max_kl
            and (tok_len == 0 or tok_agreement >= args.min_top1)
        )
    else:
        passed = tok_len > 0 and tok_agreement >= args.min_top1

    payload = {
        "mode": "check",
        "transport": "native",
        "engine_kind": engine_kind,
        "block_chunk": block_chunk,
        "prompt_len": len(prompt_ids),
        "gen": gen,
        "rng_audit": cap,
        "token_comparison": {
            "serial_tokens": serial_tokens,
            "block_tokens": block_tokens,
            "matches": tok_matches,
            "total": tok_len,
            "agreement": tok_agreement,
            "first_mismatch_index": tok_diff,
        },
        "kl_available": kl_available,
        "kl_unavailable_reason": kl_reason,
        "logit_metrics": asdict(logit_metrics) if logit_metrics is not None else None,
        "thresholds": {"min_top1": args.min_top1, "max_kl": args.max_kl},
        "passed": passed,
    }
    return payload, int(not passed)


# ------------------------------------------------------------------------------------------------ subcommand: audit
def run_audit() -> tuple[dict[str, Any], int]:
    return {"mode": "audit", "engines": ENGINE_CAPABILITIES}, 0


# ------------------------------------------------------------------------------------------------ formatting
def format_human(payload: dict[str, Any]) -> str:
    mode = payload["mode"]
    if mode == "audit":
        lines = [
            "Tintero RNG & Parity Capability Audit",
            "",
            "| Engine | Seed | RNG Kind | Position-Seeded | T>0 Spec Parity | Prefill Chunk Knob | Logit Dump Knob |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, info in payload["engines"].items():
            t_map = info["t_gt_0_spec_parity"]
            spec_str = ", ".join(f"{k}:{'yes' if v else 'no'}" for k, v in t_map.items()) if t_map else "none"
            lines.append(
                f"| {name} | {'yes' if info['seed_supported'] else 'no'} | {info['rng_kind']} | "
                f"{'yes' if info['position_seeded_rng'] else 'no'} | {spec_str} | "
                f"{info['prefill_chunk_knob']} | {info['logit_dump_knob'] or 'none'} |"
            )
        lines.append("")
        for name, info in payload["engines"].items():
            lines.append(f"- {name}: {info['notes']}")
        return "\n".join(lines)

    if mode == "same":
        header = f"check_same same ({payload['transport']}"
        if "engine_kind" in payload:
            header += f", engine={payload['engine_kind']}, spec_mode={payload.get('spec_mode') or 'none'}"
        header += f", seed={payload['seed']}, gen={payload['gen']})"
        lines = [header]
        if "rng_audit" in payload:
            ra = payload["rng_audit"]
            lines.append(
                f"  rng_audit: kind={ra['rng_kind']} position_seeded={'yes' if ra['position_seeded_rng'] else 'no'}"
            )
        for r in payload["results"]:
            t = r["temperature"]
            st = r["status"].upper()
            extra = f" reason={r['reason']}" if r.get("reason") else ""
            if r.get("spec"):
                sp = r["spec"]
                extra += f" spec_acc={sp['accepted']}/{sp['drafted']} stop={sp['stop_reason']}"
            elif r.get("serial_1"):
                extra += f" stop={r['serial_1']['stop_reason']}"
            lines.append(
                f"  T={t:g}: {st} serial_match={r['serial_match']} spec_match={r['spec_match']}{extra}"
            )
        lines.append(f"RESULT: {'PASS' if payload['passed'] else 'FAIL'}")
        return "\n".join(lines)

    if mode == "check":
        lines = [f"check_same check ({payload['transport']})"]
        lm = payload.get("logit_metrics") or payload.get("metrics")
        if lm is not None:
            lines.append(
                f"  logits: rows={lm['rows']} vocab={lm['vocab']} "
                f"top1={lm['top1_matches']}/{lm['rows']} ({lm['top1_agreement'] * 100:.2f}%) "
                f"KL(serial||block) mean={lm['kl_serial_to_block_mean']:.6g} max={lm['kl_serial_to_block_max']:.6g} "
                f"(row {lm['kl_serial_to_block_worst_row']}) "
                f"KL(block||serial) max={lm['kl_block_to_serial_max']:.6g} "
                f"max_abs={lm['max_abs_diff']:.6g} min_cos={lm['min_cosine']:.6f}"
            )
        else:
            lines.append(f"  logits: unavailable ({payload.get('kl_unavailable_reason')})")
        tc = payload.get("token_comparison")
        if tc is not None:
            lines.append(
                f"  tokens: {tc['matches']}/{tc['total']} ({tc['agreement'] * 100:.2f}%) "
                f"first_mismatch={tc['first_mismatch_index']}"
            )
        lines.append(f"RESULT: {'PASS' if payload['passed'] else 'FAIL'}")
        return "\n".join(lines)

    return json.dumps(payload, indent=2)


# ------------------------------------------------------------------------------------------------ CLI
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_same = sub.add_parser("same", help="Run 3-pass multi-temperature speculative parity checks")
    p_same.add_argument("--engine", default="build/tintero", help="Native engine binary (tintero or tintero-glimmer)")
    p_same.add_argument("--model", help="Path to local GGUF model")
    p_same.add_argument("--engine-kind", default="auto", choices=("auto", "qwen4", "inkling", "glimmer", "nemochonk"))
    p_same.add_argument("--tokens", help="Comma-separated prompt token IDs or @FILE")
    p_same.add_argument("--temps", default="0.0,0.7,1.0", help="Comma-separated temperatures (default: 0.0,0.7,1.0)")
    p_same.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed RNG seed (default: 42)")
    p_same.add_argument("--gen", type=int, default=DEFAULT_GEN, help="Generated tokens per pass (default: 32)")
    p_same.add_argument("--ctx", type=int, default=DEFAULT_CTX, help="Context size (default: 4096)")
    p_same.add_argument("--draft", help="Draft model path (DFlash2/DSpark/Glimmer)")
    p_same.add_argument("--draft-width", type=int, default=15, help="Glimmer draft width (default: 15)")
    p_same.add_argument(
        "--spec-mode",
        default="auto",
        choices=("auto", "mtp", "dflash", "dflash-coupled", "suffix", "draft"),
        help="Speculative mode to test against serial controls",
    )
    p_same.add_argument("--verify-decode-math", action="store_true",
                        help="Set TINTERO_QWEN4_VERIFY_DECODE_MATH=1 on Qwen4 speculative pass")
    p_same.add_argument("--fresh-per-pass", action="store_true",
                        help="Spawn a fresh engine process for every pass instead of reusing sessions")
    p_same.add_argument("--force-spec-stochastic", action="store_true",
                        help="Run speculative pass at T>0 even when RNG audit flags non-position-seeded RNG")
    p_same.add_argument("--strict", action="store_true",
                        help="Fail if any requested temperature or speculative pass is skipped as unsupported")
    p_same.add_argument("--serial-env", action="append", default=[], help="Extra KEY=VALUE env for serial pass")
    p_same.add_argument("--spec-env", action="append", default=[], help="Extra KEY=VALUE env for speculative pass")
    p_same.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg passed to native engine")
    p_same.add_argument("--url", help="Serial Tintero HTTP server base URL (alternative to --engine)")
    p_same.add_argument("--spec-url", help="Speculative Tintero HTTP server base URL (with --url)")
    p_same.add_argument("--prompt", help="Text prompt for HTTP --url mode")
    p_same.add_argument("--http-model", help="Optional model field for HTTP /v1/chat/completions")
    p_same.add_argument("--api-key", help="Optional Bearer API key for HTTP mode")
    p_same.add_argument("--timeout", type=float, default=600.0, help="Per-pass timeout in seconds")
    p_same.add_argument("--json", action="store_true", help="Emit JSON output")

    p_check = sub.add_parser("check", help="Compare token-by-token serial decode against block prefill")
    p_check.add_argument("--engine", default="build/tintero", help="Native engine binary (tintero or tintero-glimmer)")
    p_check.add_argument("--model", help="Path to local GGUF model")
    p_check.add_argument("--engine-kind", default="auto", choices=("auto", "qwen4", "inkling", "glimmer", "nemochonk"))
    p_check.add_argument("--tokens", help="Comma-separated prompt token IDs or @FILE")
    p_check.add_argument("--ctx", type=int, default=DEFAULT_CTX, help="Context size (default: 4096)")
    p_check.add_argument("--block-chunk", type=int, default=DEFAULT_BLOCK_CHUNK,
                         help="Block prefill chunk size to compare against chunk=1 (default: 128)")
    p_check.add_argument("--gen", type=int, default=16, help="Greedy tokens to compare after prefill (default: 16)")
    p_check.add_argument("--serial-logits", help="Offline float32/.npy logits file for serial token-by-token run")
    p_check.add_argument("--block-logits", help="Offline float32/.npy logits file for block prefill run")
    p_check.add_argument("--vocab", type=int, help="Vocabulary width for raw float32 logit files")
    p_check.add_argument("--min-top1", type=float, default=1.0, help="Minimum top-1 agreement ratio (default: 1.0)")
    p_check.add_argument("--max-kl", type=float, default=1e-3, help="Maximum allowed KL divergence (default: 1e-3)")
    p_check.add_argument("--env", action="append", default=[], help="Extra KEY=VALUE env for native engine")
    p_check.add_argument("--extra-arg", action="append", default=[], help="Extra CLI arg passed to native engine")
    p_check.add_argument("--timeout", type=float, default=600.0, help="Subprocess timeout in seconds")
    p_check.add_argument("--json", action="store_true", help="Emit JSON output")

    p_audit = sub.add_parser("audit", help="Print the audited RNG/position-seeding parity matrix across engines")
    p_audit.add_argument("--json", action="store_true", help="Emit JSON output")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "audit":
            payload, code = run_audit()
        elif args.command == "same":
            payload, code = run_same(args)
        elif args.command == "check":
            payload, code = run_check(args)
        else:  # pragma: no cover
            parser.error(f"unknown command {args.command}")
            return 2
    except (ValueError, OSError, RuntimeError, subprocess.TimeoutExpired, urllib.error.URLError) as exc:
        if getattr(args, "json", False):
            print(json.dumps({"error": str(exc), "passed": False}, indent=2))
        else:
            print(f"check_same: {exc}", file=sys.stderr)
        return 1

    if getattr(args, "json", False):
        print(json.dumps(payload, indent=2))
    else:
        print(format_human(payload))
    return code


if __name__ == "__main__":
    sys.exit(main())
