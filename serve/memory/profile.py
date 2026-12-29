"""Build a Mini cost forecast from an operator declaration and a proposed launch.

The caller supplies the authenticated worker binding. This module cannot
authorize a prefix, start the worker or change the launch.
"""
from __future__ import annotations

import hashlib
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from . import calibration
from .calibration import Unavailable, check, private_file
from .hip_facts import inventory
from .mini import MIB, STEP, Workload, editing, readers
from .policy import Admission, count

# The gfx1201 prefill preset and the controls for the reference workloads.
PREFILL = {
    "IK2_FAST_LOAD": "1", "IK2_HOST": "mmap", "IK2_KV": "fp8", "IK2_GATE_TILE": "256",
    "IK2_GATE_BF16": "1", "IK2_Q8_UNROLL": "1", "IK2_BATCH_PREFILL": "1", "IK2_PREFILL_WMMA": "1",
    "IK2_PREFILL_TILE": "auto", "IK2_PREFILL_SWIGLU": "1", "IK2_EXPERT_TILE_LDS": "1",
    "IK2_PREFILL_DENSE": "2", "IK2_FLASH": "1", "IK2_FLASH_WAVES": "4", "IK2_DENSE_WMMA": "1",
    "IK2_DECODE_SUBWAVE": "1", "IK2_ATTN_MMA": "3", "IK2_GRAPH_PAIR": "1", "IK2_ATTN_STAGED": "1",
    "IK2_SHARED_COMBINE": "1", "IK2_RESIDENT_ONLY": "1", "IK2_EXPERT_LIMB": "0", "IK2_F16_MV": "2",
    "IK2_IQ4_MV": "1", "IK2_Q8_MV": "1", "IK2_DECODE_PROJ": "1", "IK2_Q8_TILE": "1",
}
CONTROLS = {
    "IK2_KV_SLABS": "0", "IK2_PAGED_KV": "0", "IK2_RELB": "1", "IK2_SUFFIX": "0",
    "IK2_SPEC_SUFFIX": "0", "IK2_SPARSE_DECODE": "0", "IK2_ABLATE_MODE": "off", "IK2_GRAPH": "1",
    "ROCBLAS_USE_HIPBLASLT": "0",
}


def cuts(data: bytes) -> tuple[int, ...]:
    """Strict subset of the native parser, canonical IDs and no empty grants."""
    lines = data.removesuffix(b"\n").split(b"\n", 128)
    check(1 <= len(lines) <= 128 and len(set(lines)) == len(lines), "catalog_entries")
    lengths = []
    for line in lines:
        n = line.count(b",") + 1
        check(1024 <= n <= 9216 and n % 1024 == 0, "catalog_length")
        for token in line.split(b","):
            check(len(token) <= 6 and token.isdigit() and int(token) < 200058
                  and (len(token) == 1 or token[0] != 48), "catalog_token")
        lengths.append(n)
    return tuple(lengths)


def _catalog(path: Path) -> bytes:
    try:
        return private_file(path, 8 * MIB)
    except Unavailable:
        raise
    except (OSError, ValueError):
        raise Unavailable("invalid_catalog") from None


@dataclass(frozen=True, repr=False)
class Profile:
    work: Workload
    worker_scope: str
    calibration_file: Path
    catalog: Path | None
    catalog_stamp: bytes
    lengths: tuple[int, ...]
    quality: str
    latency_us: int
    limits: tuple[tuple[str, int], ...]

    @classmethod
    def load(cls, cfg: dict, *, authenticated: bool, worker_scope: str) -> Profile:
        """Pin the trusted caller's worker identity before reading any catalog."""
        check(isinstance(cfg, dict) and sys.platform == "linux" and cfg.get("backend") == "hip", "backend")
        check(cfg.get("model_name") == "inkling-2-mini" and not cfg.get("vision"), "model")
        env = cfg.get("env", {})
        check(isinstance(env, dict), "policy_config")
        scope = env.get("TINTERO_PREFIX_SCOPE", os.environ.get("TINTERO_PREFIX_SCOPE"))
        check(authenticated is True and isinstance(scope, str) and scope.strip(), "dedicated_scope")
        check(isinstance(worker_scope, str) and re.fullmatch(r"[a-f0-9]{64}", worker_scope), "worker_scope")
        sampling = cfg.get("sampling")
        check(isinstance(sampling, dict) and sampling == {"temperature": 0, "top_p": 1}
              and all(type(v) in (int, float) for v in sampling.values())
              and not cfg.get("tool_sampling") and not cfg.get("ablate"), "sampling")
        spec = cfg.get("memory_policy")
        keys = {"calibration", "workload", "catalog", "quality", "latency_ms", "limit_mib"}
        check(isinstance(spec, dict) and {"calibration", "workload"} <= spec.keys() <= keys
              and isinstance(spec["calibration"], str)
              and ("catalog" not in spec or isinstance(spec["catalog"], str)), "policy_config")
        try:
            work = Workload(**spec["workload"])
        except (TypeError, ValueError):
            raise Unavailable("workload") from None
        check(work.sessions in (1, 4), "sessions")
        quality = spec.get("quality", "original")
        check(quality in ("original", "evaluated"), "quality")
        latency = count(spec.get("latency_ms", 0), 0, 86400000) * 1000
        limits = spec.get("limit_mib", {})
        check(isinstance(limits, dict) and limits.keys() <= {"ram", "gpu"}, "limits")
        caps = tuple((k, count(v, 0, 1 << 30) * MIB) for k, v in limits.items())
        catalog, stamp, lengths = None, b"", ()
        if "catalog" in spec:
            check(work.sessions == 4, "unexpected_catalog")
            catalog = Path(spec["catalog"])
            raw = _catalog(catalog)
            lengths, stamp = cuts(raw), hashlib.sha256(raw).digest()
        return cls(work, worker_scope, Path(spec["calibration"]), catalog, stamp, lengths, quality, latency, caps)

    def inputs(self, spawn) -> tuple[Path, Path]:
        """Accept only the effective Mini command and environment used by the cost model."""
        check(isinstance(spawn, (tuple, list)) and len(spawn) == 5, "command")
        exe, args, cwd, _, env = spawn
        n = self.work.sessions
        ctx, chunk = (32768, STEP) if n == 1 else (10240, 1024)
        check(isinstance(exe, (str, Path)) and os.path.dirname(exe)
              and (cwd is None or isinstance(cwd, (str, Path)))
              and isinstance(args, list) and len(args) == 6 and args[0] == "--model"
              and isinstance(args[1], str) and args[1]
              and args[2:] == ["--max-context", str(ctx * n), "--chunk", str(chunk)], "command")
        check(isinstance(env, dict) and all(isinstance(k, str) and isinstance(v, str)
                                            for k, v in env.items()), "engine_flags")
        check(env.get("TINTERO_PREFIX_SCOPE") == self.worker_scope
              and not any(k in env for k in ("TINTERO_API_KEY", "MAYA_API_KEY", "STRATA_API_KEY")),
              "worker_scope")
        expected = PREFILL | CONTROLS | {"IK2_CACHE_SLOTS": str(n), "IK2_BATCH": str(n)}
        check(all(env.get(k) == v for k, v in expected.items()), "engine_flags")
        # An absent IK2_WARM reads a mutable profile, unlike an explicit empty value.
        check(env.get("IK2_SLOT_TRACE", "0") in ("0", "1") and env.get("IK2_WARM") == "",
              "engine_flags")
        allowed = expected.keys() | {"IK2_SLOT_TRACE", "IK2_WARM", "TINTERO_PREFIX_SCOPE"}
        prefixes = ("IK2_", "TINTERO_IK2_", "TINTERO_PREFIX_", "TINTERO_SLOT_", "ROCBLAS_", "HIPBLASLT_")
        # Mini's host store also reads the background warm switch shared with Qwen.
        overrides = {"TINTERO_QWEN4_HOST_BG_WARM", "TINTERO_SKIP_WMMA_PROBE",
                     "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE"}
        check(not any(k.startswith(prefixes) and k not in allowed for k in env)
              and not overrides.intersection(env), "explicit_settings")
        root = Path(cwd or ".")
        return root / exe, root / args[1]

    def prepare(self, spawn) -> Admission:
        """Recheck the proposed launch and files, then sample capacity for one forecast."""
        paths = self.inputs(spawn)
        record = calibration.load_record(self.calibration_file)
        if self.catalog is not None:
            check(hashlib.sha256(_catalog(self.catalog)).digest() == self.catalog_stamp, "catalog_changed")
        sample = inventory()
        active = calibration.validate(record, sample, spawn[4], *paths)
        card, link = active.card, active.link
        check(card.local_memory and card.power_limit_uw == 250000000
              and re.search(r"\bAMD Ryzen 9 9900X\b", sample.cpu), "cost_profile")
        gpu = card.resource
        available = {k: v for k, v in sample.available().items() if k in ("ram", gpu)}
        for kind, cap in self.limits:
            pool = "ram" if kind == "ram" else gpu
            check(pool in available, "unobserved_resource")
            available[pool] = min(available[pool], cap)
        if self.work.sessions == 1:
            offers = editing(self.work, gpu, link)
        else:
            offers = readers(self.work, gpu, link, self.lengths)
        age = time.monotonic_ns() - sample.sampled_ns
        return Admission("ik2/hip/" + str(self.work.sessions), available, offers, age,
                         self.quality, self.latency_us)
