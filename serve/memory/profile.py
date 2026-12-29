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
from .policy import MAX_AGE_NS, Admission, Decision, count, decide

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

    @property
    def geometry(self):
        return (32768, STEP) if self.work.sessions == 1 else (10240, 1024)

    def inputs(self, spawn) -> tuple[Path, Path]:
        """Accept only the effective Mini command and environment used by the cost model."""
        check(isinstance(spawn, (tuple, list)) and len(spawn) == 5, "command")
        exe, args, cwd, _, env = spawn
        n = self.work.sessions
        ctx, chunk = self.geometry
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
        return self.snapshot(spawn).request

    def read_catalog(self) -> bytes:
        if self.catalog is None:
            return b""
        data = _catalog(self.catalog)
        check(hashlib.sha256(data).digest() == self.catalog_stamp, "catalog_changed")
        return data

    def snapshot(self, spawn) -> Prepared:
        paths = self.inputs(spawn)
        record = calibration.load_record(self.calibration_file)
        data = self.read_catalog()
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
        request = Admission("ik2/hip/" + str(self.work.sessions), available, offers, age,
                            self.quality, self.latency_us)
        return Prepared(self, request, paths, record, sample.sampled_ns, gpu, data)


@dataclass(frozen=True, repr=False)
class Prepared:
    """Short-lived facts local to one launch. Never accept a serialized decision as input."""

    profile: Profile
    request: Admission
    paths: tuple[Path, Path]
    record: dict
    sampled_ns: int
    gpu: str
    data: bytes

    def change(self, choice: Decision, catalog_fd: int | None) -> dict[str, str]:
        check(choice.admitted and choice == decide(self.request), "unqualified")
        offer = next(o for o in self.request.offers if o.name == choice.selected)
        edits = {"IK2_REPORT_PLAN": "1"}
        if offer.name == "points":
            check(catalog_fd is None and not self.data, "unexpected_catalog")
            edits["IK2_PREFIX_STEP"] = str(STEP)
        else:
            check(offer.name in ("share", "copy") and self.data and type(catalog_fd) is int and catalog_fd >= 0,
                  "grant")
            edits.update(IK2_BATCH_PREFIX=offer.name, IK2_BATCH_PREFIX_TTL="64",
                         IK2_BATCH_PREFIX_POLICY="lru", IK2_BATCH_PREFIX_FILE=f"/proc/self/fd/{catalog_fd}",
                         IK2_SLOT_PARK_MIB=str(offer.counters["cache_bytes"] // MIB))
        check(0 <= time.monotonic_ns() - self.sampled_ns < MAX_AGE_NS, "stale")
        return edits

    def confirm(self, choice: Decision, spawn, ready, env) -> None:
        """Check the child's actual configuration and both device identities before publishing READY."""
        check(self.profile.inputs(spawn) == self.paths, "command_changed")
        self.profile.read_catalog()
        check(calibration.load_record(self.profile.calibration_file) == self.record,
              "calibration_changed")
        sample = inventory()
        active = calibration.validate(self.record, sample, env, *self.paths, ready=True)
        check(active.card.resource == self.gpu, "device_changed")
        info, ctx, multi, stop, _ = ready
        size, chunk = self.profile.geometry
        width = self.profile.work.sessions
        check(ctx == size and multi == (0 if width == 1 else width) and stop, "ready_geometry")
        expected = {"engine_kind": "ik2", "kv": "fp8", "gpus": 1, "ctx": size, "chunk": chunk, "cache_slots": width,
                    "dflash": 0, "mtp": 0, "live_lora": 0, "ablate": 0, "experts_disk": 0, "experts_ram": 0,
                    "plan_pci": active.card.pci, "plan_hip": self.record["link"]["runtime"],
                    "slot_park_mib": int(env.get("IK2_SLOT_PARK_MIB", 0)),
                    "prefix_step": int(env.get("IK2_PREFIX_STEP", 0))}
        if width == 4:
            # The batch worker only reports the policy after parsing
            # the supplied catalog. Bind the input to the sealed bytes
            # instead of requiring a public list of grants or their count.
            expected.update(batch_prefix=choice.selected, prefix_ttl=64, prefix_policy="lru", prefix_device_mib=0)
        else:
            check("batch_prefix" not in info, "unexpected_prefix")
            expected.update(slot_disk_mib=0, lookup=0)
        check(all(type(info.get(k)) is type(v) and info[k] == v for k, v in expected.items()), "engine_receipt")
        check(info.get("experts_total") == 3072 and info.get("experts_vram") == 3072,
              "expert_placement")
        for pool, key in (("ram", "plan_ram_bytes"), (self.gpu, "plan_vram_bytes")):
            check(type(info.get(key)) is int and 0 < info[key] <= choice.reservation[pool], "underestimated")
        # The remaining headroom must cover lazy host snapshots and (batch
        # only) global pages. Do not charge already resident weights twice.
        remaining = sample.available()
        cache = next(o.counters["cache_bytes"] for o in self.request.offers if o.name == choice.selected)
        check(remaining.get("ram", 0) >= cache + 512*MIB and
              remaining.get(self.gpu, 0) >= (640*MIB if width == 4 else 0) + 512*MIB, "ready_pressure")
        check(0 <= time.monotonic_ns() - sample.sampled_ns < MAX_AGE_NS, "stale")

    def fallback_ready(self) -> bool:
        """A reaped PID alone does not establish that the device has reclaimed its memory."""
        sample = inventory()
        available = sample.available()
        needed = self.request.offers[0].peak
        return (all(available.get(pool, 0) >= amount for pool, amount in needed.items())
                and 0 <= time.monotonic_ns() - sample.sampled_ns < MAX_AGE_NS)
