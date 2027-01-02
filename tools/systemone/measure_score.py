#!/usr/bin/env python3
"""Latency/throughput/time/energy measurement of native System One SCORE.

Scenario mode spawns the engine over StdioTransport and measures short/long
states x 1/8 questions plus multi-question (16/32) on the long state.  By
default every repeat uses a DISTINCT realistic prefix built from teacher-case
texts: ~65 tokens for short states and ~1024 tokens (>=500 unique ids) for long
states.  ``--state-mode synthetic`` keeps the old repeated-phrase mode
("synthetic repeated phrase").

Reports p50/p95/p99 latency, requests/s, decisions/s, per-request engine
prefill_ms/rows_ms from SDONE (p50/p95/p99), VRAM (Intel xe / AMD amdgpu DRM
fdinfo or rocm-smi per-pid), RSS / peak RSS and energy per decision.  For
amdgpu the energy source is power1_average sampled at 20 Hz: labelled "GPU
package power (amdgpu PPT, power1_average), gross, not board power".  Loaded
idle is measured for 30 s before and after the scenarios (beyond warm-up in
concurrency mode), ``power1_cap`` is recorded with a >=95% cap flag, and net
J/decision = gross minus loaded-idle is reported.

With ``--http-url URL`` the tool instead runs a concurrency benchmark through a
running server's ``POST /v1/systemone`` at 1/2/4/8 concurrent HTTP clients.

Requires the `venv-ref` interpreter because DeciderAdapter needs its
tokenizers package.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.systemone.adapters.decider import DeciderAdapter, render_state  # noqa: E402
from serve.systemone.native_backend import NativeBackend, StdioTransport  # noqa: E402
from serve.systemone.types import ParsedRequest, Question  # noqa: E402

TEACHER_CASES = ROOT / "tests" / "fixtures" / "systemone" / "cases-teacher-v1.jsonl"
STATE_MODE_TEACHER = "teacher"
STATE_MODE_SYNTHETIC = "synthetic"
STATE_MODE_LABELS = {
    STATE_MODE_TEACHER: "teacher cases (distinct realistic prefixes)",
    STATE_MODE_SYNTHETIC: "synthetic repeated phrase",
}
AMDGPU_ENERGY_LABEL = ("GPU package power (amdgpu PPT, power1_average), "
                       "gross, not board power")


def clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    env.update(extra)
    return env


def make_state(adapter: DeciderAdapter, target_tokens: int) -> str:
    """Old synthetic repeated-phrase state (kept behind --state-mode synthetic)."""
    phrase = (
        "ticket customer refund invoice account payment charge duplicate delivery package "
        "billing technical support sales shipping return request urgent normal low high "
        "policy rule approval manager queue agent review note context record message "
        "order status product service issue resolve pending closed open review escalated "
        "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"
    )
    lo, hi = 1, max(2, target_tokens)
    while len(adapter._encode("Context:\n" + " ".join([phrase] * hi))) < target_tokens:
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        tokens = len(adapter._encode("Context:\n" + " ".join([phrase] * mid)))
        if tokens >= target_tokens:
            hi = mid
        else:
            lo = mid + 1
    return " ".join([phrase] * lo)


def _seed(*parts) -> int:
    return int.from_bytes(hashlib.sha256(":".join(map(str, parts)).encode()).digest()[:8], "big")


class TeacherStateBuilder:
    """Build distinct realistic state strings from teacher-case texts."""

    def __init__(self, adapter: DeciderAdapter, cases_path: Path = TEACHER_CASES):
        self.adapter = adapter
        self.pieces: list[dict] = []
        try:
            lines = cases_path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise RuntimeError(f"cannot read teacher cases {cases_path}: {exc}") from None
        for line in lines:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            state = rec.get("state") if isinstance(rec, dict) else None
            if state is None:
                continue
            text = render_state(state)
            if not text.strip():
                continue
            ids = adapter._encode(text)
            if not ids:
                continue
            self.pieces.append({"text": text, "len": len(ids), "unique": set(ids)})
        if not self.pieces:
            raise RuntimeError(f"no usable teacher-case texts in {cases_path}")
        ranked = sorted(
            range(len(self.pieces)),
            key=lambda i: (-(len(self.pieces[i]["unique"]) / max(1, self.pieces[i]["len"])),
                           -len(self.pieces[i]["unique"]), i),
        )
        self.rich = [i for i in ranked if self.pieces[i]["len"] <= 100] or ranked

    def build(self, target_tokens: int, seed: int, *, min_unique: int | None = None
              ) -> tuple[str, int, int]:
        if min_unique is None:
            min_unique = 500 if target_tokens >= 900 else 0
        if target_tokens >= 900:
            lo_slack, hi_slack = 14, 24
        elif target_tokens >= 64:
            lo_slack, hi_slack = 6, 6
        else:
            lo_slack, hi_slack = min(4, max(1, target_tokens // 2)), min(6, max(2, target_tokens // 2))
        for attempt in range(16):
            rng = random.Random(seed + attempt * 1000003)
            pool = self.rich[:600].copy()
            rng.shuffle(pool)
            text = ""
            ids = self.adapter._encode("Context:\n")
            for idx in pool:
                piece = self.pieces[idx]["text"]
                trial = text + ("\n\n" if text else "") + piece
                tids = self.adapter._encode("Context:\n" + trial)
                if len(tids) > target_tokens + hi_slack:
                    continue
                text = trial
                ids = tids
                if len(ids) >= target_tokens - lo_slack and len(set(ids)) >= min_unique:
                    return text, len(ids), len(set(ids))
        raise RuntimeError(
            f"could not build a teacher-derived state near {target_tokens} tokens "
            f"(min_unique={min_unique})")


def make_questions(n_questions: int) -> list[Question]:
    return [
        Question(
            id=f"q{i}",
            type="choice",
            instructions=f"Which option fits the context for question {i}?",
            criteria=["alpha", "beta", "gamma", "delta"],
            isolated=True,
        )
        for i in range(n_questions)
    ]


def make_plan(adapter: DeciderAdapter, state: str, n_questions: int):
    request = ParsedRequest(
        model="decider-2b",
        state=state,
        questions=tuple(make_questions(n_questions)),
        independent=True,
        abstain_below=0.0,
        max_state_tokens=32768,
        layout="state_first",
    )
    return adapter.plan(request)[0]


def make_http_body(state: str, n_questions: int) -> dict:
    return {
        "model": "decider-2b",
        "state": state,
        "questions": {
            f"q{i}": {
                "type": "choice",
                "instructions": f"Which option fits the context for question {i}?",
                "criteria": ["alpha", "beta", "gamma", "delta"],
                "isolated": True,
            }
            for i in range(n_questions)
        },
        "options": {
            "independent": True,
            "abstain_below": 0.0,
            "max_state_tokens": 32768,
            "layout": "state_first",
        },
    }


def proc_status(pid: int) -> dict[str, int]:
    out = {}
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith(("VmRSS:", "VmHWM:", "VmSize:")):
                key, value = line.split(":", 1)
                out[key] = int(value.strip().split()[0]) * 1024
    except OSError:
        pass
    return out


def _parse_kib(value: str) -> int | None:
    parts = value.split()
    if len(parts) != 2:
        return None
    n, unit = parts
    try:
        num = int(n)
    except ValueError:
        try:
            num = float(n)
        except ValueError:
            return None
    scale = {"B": 1, "KiB": 1024, "MiB": 1024 ** 2, "GiB": 1024 ** 3}.get(unit)
    if scale is None:
        return None
    return int(num * scale)


def fdinfo_memory(pid: int, backend: str | None = None) -> dict[str, int]:
    """GPU client memory from the engine's DRM render fdinfo (bytes), xe or amdgpu."""
    best: dict[str, int] = {}
    best_vram = -1
    wanted = {"sycl": "xe", "hip": "amdgpu"}.get(backend or "")
    try:
        fds = list(Path(f"/proc/{pid}/fdinfo").iterdir())
    except OSError:
        return best
    for fd in fds:
        try:
            lines = fd.read_text().splitlines()
        except OSError:
            continue
        info: dict[str, str] = {}
        for line in lines:
            if ":" in line:
                key, value = line.split(":", 1)
                info[key.strip()] = value.strip()
        driver = info.get("drm-driver")
        if driver not in ("xe", "amdgpu"):
            continue
        if wanted and driver != wanted:
            continue
        mem: dict[str, int] = {}
        for key, value in info.items():
            if key.startswith("drm-total-") or key.startswith("drm-resident-") or key == "amd-requested-vram":
                parsed = _parse_kib(value)
                if parsed is not None:
                    mem[key] = parsed
        vram = mem.get("drm-total-vram0", mem.get("drm-total-vram", 0))
        if vram > best_vram:
            best_vram = vram
            best = mem
    return best


def rocm_smi_memory(pid: int) -> dict[str, int]:
    """Per-pid VRAM from ``rocm-smi --showpids --json`` (fallback for amdgpu fdinfo)."""
    try:
        result = subprocess.run(["rocm-smi", "--showpids", "--json"], capture_output=True,
                                text=True, timeout=15)
        if result.returncode != 0:
            return {}
        data = json.loads(result.stdout)
    except Exception:
        return {}
    system = data.get("system") if isinstance(data, dict) else None
    if not isinstance(system, dict):
        return {}
    for key, value in system.items():
        if str(key) == f"PID{pid}" or str(key) == str(pid):
            parts = [p.strip() for p in str(value).split(",")]
            if len(parts) >= 3:
                try:
                    return {"rocm-smi-vram": int(parts[2])}
                except ValueError:
                    pass
    return {}


_BDF_RE = re.compile(r"^[0-9a-fA-F]{4}:[0-9a-fA-F]{2}:[0-9a-fA-F]{2}\.[0-7]$")


def _pci_from_path(path) -> str | None:
    for part in reversed(Path(os.path.realpath(str(path))).parts):
        if _BDF_RE.match(part):
            return part.lower()
    return None


def _hwmon_pci(hw: Path) -> str | None:
    dev = hw / "device"
    if dev.exists() or dev.is_symlink():
        pci = _pci_from_path(dev)
        if pci:
            return pci
    return _pci_from_path(hw)


def _parse_duration_ns(value: str) -> int:
    parts = value.split()
    if not parts:
        return 0
    try:
        number = int(parts[0])
    except ValueError:
        return 0
    unit = parts[1].lower() if len(parts) > 1 else "ns"
    scale = {"ns": 1, "us": 1_000, "ms": 1_000_000, "s": 1_000_000_000}.get(unit, 1)
    return number * scale


def _proc_drm_pcis(pids, driver: str, *, proc_root: Path,
                   sysfs_root: Path) -> dict[str, tuple[int, int]]:
    """PCI -> (engine time ns, device-resident bytes) of DRM fds opened by the given processes."""
    out: dict[str, list[int]] = {}
    for pid in pids or ():
        if pid is None:
            continue
        pdir = Path(proc_root) / str(pid)
        try:
            fdinfos = sorted((pdir / "fdinfo").iterdir())
        except OSError:
            continue
        for fdinfo in fdinfos:
            try:
                lines = fdinfo.read_text(encoding="utf-8", errors="replace").splitlines()
            except OSError:
                continue
            info: dict[str, str] = {}
            for line in lines:
                if ":" in line:
                    key, value = line.split(":", 1)
                    info[key.strip()] = value.strip()
            if info.get("drm-driver") != driver:
                continue
            pdev = info.get("drm-pdev") or info.get("pci-pdev")
            if pdev and _BDF_RE.match(pdev):
                pci = pdev.lower()
            else:
                try:
                    target = os.readlink(pdir / "fd" / fdinfo.name)
                except OSError:
                    target = ""
                pci = _pci_from_path(target) if target else None
                if pci is None and "renderD" in target:
                    node = target.rsplit("/", 1)[-1]
                    pci = _pci_from_path(Path(sysfs_root) / "class" / "drm" / node / "device")
            if not pci:
                continue
            engine_ns = sum(_parse_duration_ns(v) for k, v in info.items()
                            if k.startswith("drm-engine-"))
            memory = sum(
                _parse_kib(v) or 0 for k, v in info.items()
                if (k.startswith("drm-memory-vram") or k.startswith("drm-memory-gtt")
                    or k.startswith("drm-total-")))
            activity = out.setdefault(pci, [0, 0])
            activity[0] += engine_ns
            activity[1] += memory
    return {pci: (vals[0], vals[1]) for pci, vals in out.items()}


def _hwmon_dirs(backend: str, override: str | None = None, sysfs=None) -> list[Path]:
    if override:
        return [Path(override)]
    wanted = {"sycl": "xe", "hip": "amdgpu"}.get(backend)
    root = Path(sysfs) if sysfs is not None else Path("/sys")
    out = []
    for hw in sorted((root / "class" / "hwmon").glob("hwmon*")):
        try:
            name = (hw / "name").read_text().strip()
        except OSError:
            continue
        if wanted is not None and name != wanted:
            continue
        if wanted is None and name not in ("xe", "amdgpu"):
            continue
        out.append(hw)
    return out


def _select_hwmon_dirs(backend: str, override: str | None, *, sysfs: Path, proc: Path,
                       compute_pci: str | None = None, compute_pids=None) -> list[Path]:
    if override:
        return [Path(override)]
    candidates = _hwmon_dirs(backend, None, sysfs)
    if not candidates:
        return []
    wanted = {"sycl": "xe", "hip": "amdgpu"}.get(backend)
    activity: dict[str, tuple[int, int]] = {}
    pcis: set[str] = set()
    if compute_pids and wanted is not None:
        activity = _proc_drm_pcis(compute_pids, wanted, proc_root=proc, sysfs_root=sysfs)

    def activity_winner() -> str | None:
        if not activity:
            return None
        if len(activity) == 1:
            return next(iter(activity))
        best = max(activity.values())
        winners = [pci for pci, score in activity.items() if score == best]
        if best != (0, 0) and len(winners) == 1:
            return winners[0]
        return None

    if compute_pci:
        pci = str(compute_pci).strip().lower()
        if not _BDF_RE.match(pci):
            raise RuntimeError(f"invalid compute GPU PCI identity {compute_pci!r}")
        fdinfo_winner = activity_winner()
        if fdinfo_winner is not None and fdinfo_winner != pci:
            raise RuntimeError(
                f"--compute-pci {pci} disagrees with fdinfo winner {fdinfo_winner}; "
                "refusing to guess the energy sensor (pass --energy-hwmon to override)")
        pcis.add(pci)
    else:
        winner = activity_winner()
        if winner is not None:
            pcis.add(winner)
        elif activity:
            pcis = set(activity)
    if pcis:
        matched = [hw for hw in candidates if _hwmon_pci(hw) in pcis]
        if len(matched) == 1:
            return matched
        if not matched:
            raise RuntimeError(
                f"no {wanted or backend} hwmon sensor matches compute GPU PCI/DRM identity "
                f"{sorted(pcis)} (candidates: {', '.join(str(h) for h in candidates)}); "
                "pass --energy-hwmon or --compute-pci to select one explicitly")
        if activity:
            matched_pcis = {_hwmon_pci(hw) for hw in matched}
            ranked = {pci: activity.get(pci, (0, 0)) for pci in matched_pcis}
            best = max(ranked.values())
            winners = [pci for pci, score in ranked.items() if score == best]
            if best != (0, 0) and len(winners) == 1:
                return [hw for hw in matched if _hwmon_pci(hw) == winners[0]]
        raise RuntimeError(
            f"multiple {wanted or backend} hwmon sensors match compute GPU PCI/DRM identity "
            f"{sorted(pcis)} ({', '.join(str(h) for h in matched)}) with no unique active fd; "
            "pass --energy-hwmon or --compute-pci to select one explicitly")
    if len(candidates) == 1:
        return candidates
    raise RuntimeError(
        f"multiple {wanted or backend} hwmon sensors are candidates "
        f"({', '.join(str(h) for h in candidates)}) and the compute GPU identity is unknown; "
        "pass --energy-hwmon or --compute-pci to select one explicitly")


class PowerSampler:
    """Integrate hwmon power*_input / power*_average samples at >=10 Hz (default 20 Hz)."""

    def __init__(self, sensors: dict[str, tuple[Path, float]], hz: float = 20.0):
        self.sensors = sensors
        self.interval = 1.0 / max(hz, 10.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: dict[str, float] = {}
        self._acc: dict[str, float] = {}
        self._min: dict[str, float] = {}
        self._max: dict[str, float] = {}
        self._samples = 0
        self._t0 = 0.0
        self._last_t = 0.0

    def _read(self) -> dict[str, float]:
        out = {}
        for label, (path, scale) in self.sensors.items():
            try:
                out[label] = int(path.read_text().strip()) * scale
            except (OSError, ValueError):
                pass
        return out

    def _observe(self, cur: dict[str, float]) -> None:
        for label, value in cur.items():
            self._min[label] = min(self._min.get(label, value), value)
            self._max[label] = max(self._max.get(label, value), value)

    def _integrate(self, t: float, cur: dict[str, float]) -> None:
        dt = t - self._last_t
        if dt <= 0:
            return
        for label, value in cur.items():
            if label in self._last:
                avg = 0.5 * (value + self._last[label])
                self._acc[label] = self._acc.get(label, 0.0) + avg * dt
        if dt >= self.interval * 0.5:
            self._samples += 1

    def start(self) -> "PowerSampler":
        self._t0 = self._last_t = time.monotonic()
        self._last = self._read()
        self._acc = {k: 0.0 for k in self._last}
        self._min = dict(self._last)
        self._max = dict(self._last)
        self._samples = 0
        self._thread = threading.Thread(target=self._run, name="power-sampler", daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            t = time.monotonic()
            cur = self._read()
            self._observe(cur)
            self._integrate(t, cur)
            self._last = cur
            self._last_t = t

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        t = time.monotonic()
        cur = self._read()
        self._observe(cur)
        self._integrate(t, cur)
        elapsed = max(t - self._t0, 1e-9)
        return {
            label: {
                "joules": self._acc.get(label, 0.0),
                "mean_w": self._acc.get(label, 0.0) / elapsed,
                "min_w": self._min.get(label, self._last.get(label, 0.0)),
                "max_w": self._max.get(label, self._last.get(label, 0.0)),
                "samples": self._samples,
                "seconds": elapsed,
            }
            for label in self._last
        }


class EnergyMeter:
    """Energy source selection: hwmon energy counter, else >=10 Hz power sampling."""

    def __init__(self, backend: str, hwmon_override: str | None = None, hz: float = 20.0, *,
                 sysfs=None, proc=None, compute_pci: str | None = None, compute_pids=None):
        self.backend = backend
        self.hz = hz
        self.energy_sources: dict[str, Path] = {}
        self.power_sensors: dict[str, tuple[Path, float]] = {}
        self.hwmon_dir: Path | None = None
        self.power_cap_w: float | None = None
        self.power1_average = False
        self.method = "none"
        dirs = _select_hwmon_dirs(
            backend, hwmon_override,
            sysfs=Path(sysfs) if sysfs is not None else Path("/sys"),
            proc=Path(proc) if proc is not None else Path("/proc"),
            compute_pci=compute_pci, compute_pids=compute_pids)
        for hw in dirs:
            energy: dict[str, Path] = {}
            for path in sorted(hw.glob("energy*_input")):
                label_path = path.with_name(path.name.replace("_input", "_label"))
                try:
                    label = label_path.read_text().strip() if label_path.exists() else path.stem
                except OSError:
                    label = path.stem
                energy[label] = path
            if energy:
                self.energy_sources = energy
                self.hwmon_dir = hw
                self.method = "hwmon-energy-counter"
                break
        if not self.energy_sources:
            best = None
            for hw in dirs:
                power: dict[str, tuple[Path, float]] = {}
                for name in ("power1_average", "power1_input"):
                    path = hw / name
                    if path.exists():
                        label_path = hw / "power1_label"
                        try:
                            label = (label_path.read_text().strip() if label_path.exists()
                                     else name)
                        except OSError:
                            label = name
                        if label in power:
                            label = f"{label}:{name}"
                        power[label] = (path, 1e-6)   # uW -> W
                if power:
                    score = 2 if "power1_average" in [p.name for p, _ in power.values()] else 1
                    if best is None or score > best[0]:
                        best = (score, hw, power)
            if best is not None:
                _, self.hwmon_dir, self.power_sensors = best
                self.method = f"power-sampling@{self.hz:g}Hz"
                self.power1_average = any(p.name == "power1_average"
                                          for p, _ in self.power_sensors.values())
        if self.hwmon_dir is not None:
            cap_path = self.hwmon_dir / "power1_cap"
            try:
                self.power_cap_w = int(cap_path.read_text().strip()) * 1e-6
            except (OSError, ValueError):
                self.power_cap_w = None

    def has_counter(self) -> bool:
        return bool(self.energy_sources)

    def has_power(self) -> bool:
        return bool(self.power_sensors)

    def counter_snapshot(self) -> dict[str, int]:
        values = {}
        for label, path in self.energy_sources.items():
            try:
                values[label] = int(path.read_text().strip())
            except (OSError, ValueError):
                pass
        return values

    def start_power(self) -> PowerSampler:
        return PowerSampler(self.power_sensors, hz=self.hz).start()

    def measure_idle(self, seconds: float) -> dict:
        if seconds <= 0:
            return {"seconds": 0.0, "method": "skipped", "power_w": {}}
        if self.power_sensors:
            sampler = self.start_power()
            time.sleep(seconds)
            stats = sampler.stop()
            out = {
                "method": self.method,
                "seconds": seconds,
                "power_w": {k: v["mean_w"] for k, v in stats.items()},
                "power_min_w": {k: v["min_w"] for k, v in stats.items()},
                "power_max_w": {k: v["max_w"] for k, v in stats.items()},
                "samples": next(iter(stats.values()), {}).get("samples", 0),
            }
            out.update(_cap_fields(self, out["power_w"]))
            return out
        if self.energy_sources:
            start = time.monotonic()
            end = start + seconds
            first = self.counter_snapshot()
            prev = dict(first)
            prev_t = start
            samples: dict[str, list[float]] = {k: [] for k in first}
            while True:
                remaining = end - time.monotonic()
                if remaining <= 0:
                    break
                time.sleep(min(0.1, remaining))
                now = time.monotonic()
                cur = self.counter_snapshot()
                dt = now - prev_t
                if dt > 0:
                    for label, value in cur.items():
                        if label in prev:
                            samples.setdefault(label, []).append(
                                max(0.0, (value - prev[label]) / 1e6 / dt))
                prev = cur
                prev_t = now
            elapsed = max(time.monotonic() - start, 1e-9)
            final = self.counter_snapshot()
            power = {}
            for label in first:
                if label in final:
                    power[label] = (final[label] - first[label]) / 1e6 / elapsed
                elif samples.get(label):
                    power[label] = float(np.mean(samples[label]))
            out = {"method": self.method, "seconds": elapsed, "power_w": power}
            if power:
                out["power_min_w"] = {
                    k: (min(samples[k]) if samples.get(k) else power[k]) for k in power
                }
                out["power_max_w"] = {
                    k: (max(samples[k]) if samples.get(k) else power[k]) for k in power
                }
                out["samples"] = max((len(v) for v in samples.values()), default=0)
                out.update(_cap_fields(self, out["power_w"]))
            return out
        return {"method": "none", "seconds": seconds, "power_w": {}}


def _meter_from_args(args, compute_pids=None) -> EnergyMeter:
    return EnergyMeter(args.backend, hwmon_override=args.energy_hwmon, hz=args.energy_hz,
                       compute_pci=getattr(args, "compute_pci", None),
                       compute_pids=compute_pids)


def _primary_label(labels) -> str | None:
    labels = list(labels)
    if not labels:
        return None
    for label in labels:
        low = label.lower()
        if "ppt" in low or "card" in low:
            return label
    return labels[0]


def _cap_fields(meter: EnergyMeter, mean_by_label: dict[str, float]) -> dict:
    if meter.power_cap_w is None or not mean_by_label:
        return {}
    label = _primary_label(mean_by_label)
    if label is None:
        return {}
    mean_w = float(mean_by_label[label])
    cap = float(meter.power_cap_w)
    return {
        "power_cap_w": cap,
        "power1_cap_w": cap,
        "power_cap_95pct_w": 0.95 * cap,
        "mean_power_ge_95pct_cap": bool(mean_w >= 0.95 * cap),
    }


def _energy_label(meter: EnergyMeter) -> str:
    if meter.backend == "hip" and meter.has_power():
        return AMDGPU_ENERGY_LABEL
    if meter.backend == "sycl" and meter.has_counter():
        labels = ", ".join(sorted(meter.energy_sources))
        return ("Intel xe hwmon energy counter (" + labels +
                "; card=energy1_input, pkg=energy2_input), gross, not wall-plug board power")
    if meter.has_power():
        return f"{meter.backend} package power, gross, not board power"
    return "gross card J/decision, no idle subtraction"


def _loaded_idle_power(idle_before: dict | None, idle_after: dict | None) -> dict[str, float]:
    before = (idle_before or {}).get("power_w") or {}
    after = (idle_after or {}).get("power_w") or {}
    labels = sorted(set(before) | set(after))
    out = {}
    for label in labels:
        vals = [v for v in (before.get(label), after.get(label)) if isinstance(v, (int, float))]
        if vals:
            out[label] = float(sum(vals) / len(vals))
    return out


def _timing_summary(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "p50": None, "p95": None, "p99": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
    }


def _net_per_decision(energy_joules: dict[str, float], elapsed_s: float, decisions: int,
                      idle_by_label: dict[str, float], primary_idle_w: float | None
                      ) -> dict[str, float]:
    if decisions <= 0 or idle_by_label is None:
        return {}
    out = {}
    for label, joules in energy_joules.items():
        idle_w = idle_by_label.get(label, primary_idle_w)
        if idle_w is None:
            continue
        out[label] = (joules - idle_w * elapsed_s) / decisions
    return out


def sample_intel_gpu_top(pid: int | None = None):
    """Read the JSON snapshot from intel_gpu_top when available (for VRAM context)."""
    try:
        result = subprocess.run(
            ["intel_gpu_top", "-J", "-n", "1", "-s", "100", "-d", "pci:slot=0000:07:00.0"],
            capture_output=True, text=True, timeout=15,
        )
    except Exception:
        return None
    text = result.stdout.strip()
    if result.returncode or not text:
        return None
    try:
        return json.loads(text)
    except Exception:
        return None


def scenario_specs(args) -> list[tuple[str, str, int]]:
    out = []
    for nq in args.short_questions:
        out.append((f"short_state_{nq}q", "short", nq))
    for nq in args.long_questions:
        out.append((f"long_state_{nq}q", "long", nq))
    return out


def build_scenario_requests(args, adapter: DeciderAdapter):
    builder = (TeacherStateBuilder(adapter, Path(args.teacher_cases))
               if args.state_mode == STATE_MODE_TEACHER else None)
    requests_by_key: dict[str, list] = {}
    meta: dict[str, dict] = {}
    label = STATE_MODE_LABELS[args.state_mode]
    for key, state_name, nq in scenario_specs(args):
        repeats = args.repeats_1q if nq == 1 else args.repeats_other
        total = args.warmup + repeats
        reqs = []
        if args.state_mode == STATE_MODE_SYNTHETIC:
            target = args.short_tokens if state_name == "short" else args.long_tokens
            state = make_state(adapter, target)
            req = make_plan(adapter, state, nq)
            reqs = [req] * total
        else:
            target = args.short_tokens + 1 if state_name == "short" else args.long_tokens
            min_unique = 500 if state_name == "long" and target >= 900 else 0
            seen: set[tuple[int, ...]] = set()
            for idx in range(total):
                for attempt in range(8):
                    seed = _seed("teacher-state", key, target, idx, attempt)
                    state, _tokens, _uniq = builder.build(target, seed, min_unique=min_unique)
                    req = make_plan(adapter, state, nq)
                    prefix = tuple(req.prefix_ids)
                    if prefix in seen:
                        continue
                    unique_ids = len(set(req.prefix_ids))
                    if unique_ids < min_unique:
                        continue
                    seen.add(prefix)
                    reqs.append(req)
                    break
                else:
                    raise RuntimeError(f"could not build a distinct state for {key} repeat {idx}")
        tokens = [len(r.prefix_ids) for r in reqs]
        uniques = [len(set(r.prefix_ids)) for r in reqs]
        request_distinct = len({tuple(r.prefix_ids) for r in reqs})
        if args.state_mode == STATE_MODE_TEACHER and request_distinct != len(reqs):
            raise RuntimeError(f"{key}: teacher states are not all distinct ({request_distinct}/{len(reqs)})")
        if (args.state_mode == STATE_MODE_TEACHER and state_name == "long"
                and args.long_tokens >= 900 and min(uniques) < 500):
            raise RuntimeError(f"{key}: long state has fewer than 500 unique ids ({min(uniques)})")
        requests_by_key[key] = reqs
        meta[key] = {
            "state_mode": args.state_mode,
            "state_mode_label": label,
            "distinct_prefixes": request_distinct,
            "state_tokens_min": min(tokens),
            "state_tokens_max": max(tokens),
            "prefix_unique_ids_min": min(uniques),
            "prefix_unique_ids_max": max(uniques),
        }
    return requests_by_key, meta


def build_concurrency_bodies(args, adapter: DeciderAdapter) -> tuple[list[bytes], dict]:
    nq = args.concurrency_questions
    count = 1 + sum(args.concurrency_levels) * args.concurrency_requests
    bodies: list[bytes] = []
    tokens: list[int] = []
    uniques: list[int] = []
    if args.state_mode == STATE_MODE_SYNTHETIC:
        state = make_state(adapter, args.short_tokens)
        body = json.dumps(make_http_body(state, nq), ensure_ascii=False).encode("utf-8")
        bodies = [body] * count
        ids = adapter._encode("Context:\n" + state)
        tokens = [len(ids)] * count
        uniques = [len(set(ids))] * count
    else:
        builder = TeacherStateBuilder(adapter, Path(args.teacher_cases))
        target = args.short_tokens + 1
        seen: set[tuple[int, ...]] = set()
        for idx in range(count):
            for attempt in range(8):
                seed = _seed("teacher-short", args.concurrency_questions, target, idx, attempt)
                state, _tokens, _uniq = builder.build(target, seed, min_unique=0)
                ids = adapter._encode("Context:\n" + state)
                key = tuple(ids)
                if key in seen:
                    continue
                seen.add(key)
                bodies.append(json.dumps(make_http_body(state, nq), ensure_ascii=False).encode("utf-8"))
                tokens.append(len(ids))
                uniques.append(len(set(ids)))
                break
            else:
                raise RuntimeError(f"could not build distinct short state {idx}")
    meta = {
        "state_mode": args.state_mode,
        "state_mode_label": STATE_MODE_LABELS[args.state_mode],
        "distinct_prefixes": len({tuple(adapter._encode("Context:\n" + json.loads(b)["state"]))
                                  for b in bodies}) if bodies else 0,
        "state_tokens_min": min(tokens) if tokens else 0,
        "state_tokens_max": max(tokens) if tokens else 0,
        "prefix_unique_ids_min": min(uniques) if uniques else 0,
        "prefix_unique_ids_max": max(uniques) if uniques else 0,
    }
    return bodies, meta


def run_scenarios(args, adapter: DeciderAdapter, requests_by_key: dict, scenario_meta: dict,
                  meter: EnergyMeter | None = None) -> dict:
    env_extra = dict(pair.split("=", 1) for pair in args.env)
    env = clean_env(env_extra)
    argv = [
        str(args.engine), "--model", str(args.model),
        "--max-context", str(args.max_context), *args.engine_arg,
    ]
    results = {}
    final_status: dict = {}
    final_vram: dict = {}
    engine_log = ""
    with StdioTransport(argv, env=env, backend=args.backend, device=args.device,
                         timeout=args.timeout) as transport:
        backend = NativeBackend(transport)
        pid = transport._proc.pid
        if meter is None:
            meter = _meter_from_args(args, compute_pids=[pid])
        energy_label = _energy_label(meter)
        # Loaded-idle baseline BEFORE any request (engine loaded, GPU otherwise idle).
        idle_before = meter.measure_idle(args.idle_seconds)
        for key, state_name, nq in scenario_specs(args):
            reqs = requests_by_key[key]
            repeats = args.repeats_1q if nq == 1 else args.repeats_other
            warmup_reqs = reqs[:args.warmup]
            timed_reqs = reqs[args.warmup:args.warmup + repeats]
            first = timed_reqs[0]
            n_slots = sum(len(row.slots) for row in first.rows)
            state_used = len(first.prefix_ids)
            for warm in warmup_reqs:
                backend.score(warm)
            times: list[float] = []
            prefill_ms_values: list[float] = []
            rows_ms_values: list[float] = []
            sampler = None
            e_before = meter.counter_snapshot() if meter.has_counter() else {}
            if not meter.has_counter() and meter.has_power():
                sampler = meter.start_power()
            rss_before = proc_status(pid)
            started = time.perf_counter()
            try:
                for req in timed_reqs:
                    t0 = time.perf_counter()
                    backend.score(req)
                    times.append(time.perf_counter() - t0)
                    timings = getattr(backend, "last_timings", None)
                    if isinstance(timings, dict):
                        if isinstance(timings.get("prefill_ms"), (int, float)):
                            prefill_ms_values.append(float(timings["prefill_ms"]))
                        if isinstance(timings.get("rows_ms"), (int, float)):
                            rows_ms_values.append(float(timings["rows_ms"]))
            finally:
                elapsed = time.perf_counter() - started
                power_stats = sampler.stop() if sampler is not None else None
                e_after = meter.counter_snapshot() if meter.has_counter() else {}
            rss_after = proc_status(pid)
            arr = np.asarray(times, dtype=np.float64)
            total_elapsed = float(arr.sum())
            decisions = repeats * nq
            meta = scenario_meta[key]
            entry = {
                "state_mode": meta.get("state_mode"),
                "state_mode_label": meta.get("state_mode_label"),
                "distinct_prefixes": meta.get("distinct_prefixes"),
                "state_tokens_used": state_used,
                "state_tokens_min": meta.get("state_tokens_min"),
                "state_tokens_max": meta.get("state_tokens_max"),
                "prefix_unique_ids_min": meta.get("prefix_unique_ids_min"),
                "prefix_unique_ids_max": meta.get("prefix_unique_ids_max"),
                "rows": len(first.rows),
                "slots": n_slots,
                "questions_per_request": nq,
                "repeats": repeats,
                "wall_s": elapsed,
                "latency_ms": {
                    "mean": float(arr.mean() * 1000.0),
                    "p50": float(np.percentile(arr, 50) * 1000.0),
                    "p95": float(np.percentile(arr, 95) * 1000.0),
                    "p99": float(np.percentile(arr, 99) * 1000.0),
                    "max": float(arr.max() * 1000.0),
                },
                "engine_timings_ms": {
                    "prefill_ms": _timing_summary(prefill_ms_values),
                    "rows_ms": _timing_summary(rows_ms_values),
                },
                "engine_timings_ms_per_request": {
                    "prefill_ms": prefill_ms_values,
                    "rows_ms": rows_ms_values,
                },
                "requests_per_s": repeats / total_elapsed,
                "questions_per_s": decisions / total_elapsed,
                "decisions_per_s": decisions / total_elapsed,
                "rss_bytes_before": rss_before.get("VmRSS"),
                "rss_bytes_after": rss_after.get("VmRSS"),
                "rss_hwm_bytes": rss_after.get("VmHWM"),
                "vram_after_bytes": fdinfo_memory(pid, args.backend),
            }
            if args.backend == "hip" and not entry["vram_after_bytes"]:
                entry["vram_rocm_smi_bytes"] = rocm_smi_memory(pid)
            if meter.has_counter() and e_before and e_after:
                energy = {label: (e_after[label] - e_before[label]) / 1e6
                          for label in e_before if label in e_after}
                entry["energy_joules"] = energy
                entry["energy_joules_per_decision"] = {
                    label: value / decisions for label, value in energy.items()
                }
                entry["energy_method"] = meter.method
                entry["energy_label"] = energy_label
                mean_power = {k: v / elapsed for k, v in energy.items()} if elapsed > 0 else {}
                entry.update(_cap_fields(meter, mean_power))
            elif power_stats:
                energy = {label: v["joules"] for label, v in power_stats.items()}
                entry["energy_joules"] = energy
                entry["energy_joules_per_decision"] = {
                    label: value / decisions for label, value in energy.items()
                }
                entry["power_w_mean"] = {label: v["mean_w"] for label, v in power_stats.items()}
                entry["power_w_min"] = {label: v["min_w"] for label, v in power_stats.items()}
                entry["power_w_max"] = {label: v["max_w"] for label, v in power_stats.items()}
                entry["power_samples"] = next(iter(power_stats.values()), {}).get("samples", 0)
                entry["energy_method"] = meter.method
                entry["energy_label"] = energy_label
                entry.update(_cap_fields(meter, entry["power_w_mean"]))
            results[key] = entry
            print(f"{key}: state_tokens={meta.get('state_tokens_min')}..{meta.get('state_tokens_max')} "
                  f"distinct={meta.get('distinct_prefixes')} rows={len(first.rows)} slots={n_slots} "
                  f"n={repeats} p50={entry['latency_ms']['p50']:.1f}ms "
                  f"p95={entry['latency_ms']['p95']:.1f}ms p99={entry['latency_ms']['p99']:.1f}ms "
                  f"decisions/s={entry['decisions_per_s']:.2f} "
                  f"engine_prefill_p50={entry['engine_timings_ms']['prefill_ms']['p50']}ms "
                  f"engine_rows_p50={entry['engine_timings_ms']['rows_ms']['p50']}ms", flush=True)
            if "energy_joules_per_decision" in entry:
                for label, value in entry["energy_joules_per_decision"].items():
                    print(f"  {label} gross energy: {value:.3f} J/decision ({energy_label})", flush=True)
        # Loaded-idle baseline AFTER all scenarios, engine still loaded and idle.
        idle_after = meter.measure_idle(args.idle_seconds)
        idle_by_label = _loaded_idle_power(idle_before, idle_after)
        primary_idle_w = None
        if idle_by_label:
            primary = _primary_label(idle_by_label)
            if primary is not None:
                primary_idle_w = idle_by_label[primary]
        if primary_idle_w is not None:
            for entry in results.values():
                if "energy_joules" in entry and entry.get("wall_s"):
                    net = _net_per_decision(entry["energy_joules"], entry["wall_s"], entry["repeats"] *
                                            entry["questions_per_request"], idle_by_label, primary_idle_w)
                    if net:
                        entry["energy_joules_per_decision_net"] = net
        final_status = proc_status(pid)
        final_vram = fdinfo_memory(pid, args.backend)
        engine_log = transport.stderr_tail(4000)
    summary = {
        "modes": ["scenarios"],
        "state_mode": args.state_mode,
        "state_mode_label": STATE_MODE_LABELS[args.state_mode],
        "energy_method": meter.method,
        "energy_hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
        "energy_label": energy_label,
        "power_cap_w": meter.power_cap_w,
        "power1_cap_w": meter.power_cap_w,
        "idle_before": idle_before,
        "idle_after": idle_after,
        "loaded_idle_power_w": idle_by_label,
        "idle_power_w": primary_idle_w,
        "idle_power": {"before": idle_before, "after": idle_after,
                       "combined_power_w": idle_by_label},
        "scenarios": results,
        "final_rss": final_status,
        "final_vram_bytes": final_vram,
        "vram_method": ("proc fdinfo DRM client memory (xe/amdgpu, KiB/MiB converted to bytes); "
                        "rocm-smi --showpids per-pid fallback for HIP"),
        "engine_stderr_tail": engine_log,
    }
    if args.backend != "hip":
        summary["intel_gpu_top"] = sample_intel_gpu_top()
    return summary


def _pid_descendants(pid: int) -> list[int]:
    out = [pid]
    try:
        children: dict[int, list[int]] = {}
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            try:
                stat = (entry / "stat").read_text()
                ppid = int(stat.rsplit(")", 1)[1].split()[1])
                children.setdefault(ppid, []).append(int(entry.name))
            except (OSError, ValueError, IndexError):
                continue
        stack = [pid]
        while stack:
            cur = stack.pop()
            for child in children.get(cur, []):
                if child not in out:
                    out.append(child)
                    stack.append(child)
    except Exception:
        pass
    return out


def _post_body(url: str, body_bytes: bytes, timeout: float) -> tuple[int, float, bytes]:
    from urllib.parse import urlsplit
    parts = urlsplit(url)
    endpoint = parts.path or "/v1/systemone"
    if not endpoint.endswith("/v1/systemone"):
        endpoint = endpoint.rstrip("/") + "/v1/systemone"
    conn_cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = conn_cls(parts.hostname or "127.0.0.1", parts.port or (443 if parts.scheme == "https" else 80),
                    timeout=timeout)
    try:
        t0 = time.perf_counter()
        conn.request("POST", endpoint, body=body_bytes,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        raw = resp.read()
        latency = time.perf_counter() - t0
        status = resp.status
    finally:
        conn.close()
    return status, latency, raw


def _engine_timings_from_body(raw: bytes) -> tuple[float | None, float | None]:
    try:
        payload = json.loads(raw.decode("utf-8"))
        xt = payload.get("x_tintero") if isinstance(payload, dict) else None
        et = xt.get("engine_timings") if isinstance(xt, dict) else None
        if isinstance(et, dict):
            pre = et.get("prefill_ms")
            rows = et.get("rows_ms")
            return (float(pre) if isinstance(pre, (int, float)) and not isinstance(pre, bool) else None,
                    float(rows) if isinstance(rows, (int, float)) and not isinstance(rows, bool) else None)
    except Exception:
        pass
    return None, None


def run_concurrency(args, meter: EnergyMeter, bodies: list[bytes], state_meta: dict) -> dict:
    nq = args.concurrency_questions
    url = args.http_url.rstrip("/")
    if not url.endswith("/v1/systemone"):
        url += "/v1/systemone"
    energy_label = _energy_label(meter)
    # Loaded idle reading BEFORE the warm-up request (the engine is loaded and still idle).
    idle_before = meter.measure_idle(args.idle_seconds)
    idle_by_label = _loaded_idle_power(idle_before, None)
    primary_idle_w = None
    if idle_by_label:
        primary = _primary_label(idle_by_label)
        if primary is not None:
            primary_idle_w = idle_by_label[primary]
    status, _, _ = _post_body(url, bodies[0], args.timeout)
    if status != 200:
        raise RuntimeError(f"warm-up POST {url} returned HTTP {status}")
    levels = {}
    body_offset = 1
    for clients in args.concurrency_levels:
        total = clients * args.concurrency_requests
        level_bodies = bodies[body_offset:body_offset + total]
        body_offset += total
        if len(level_bodies) != total:
            raise RuntimeError("not enough distinct concurrency bodies")
        per_client_lat: list[list[float]] = [[] for _ in range(clients)]
        errors: list[str] = []
        prefill_ms_values: list[float] = []
        rows_ms_values: list[float] = []
        state_lock = threading.Lock()
        start_event = threading.Event()
        ready = threading.Barrier(clients + 1)
        job_iter = iter(range(total))

        def worker(index: int):
            ready.wait()
            start_event.wait()
            while True:
                with state_lock:
                    try:
                        job = next(job_iter)
                    except StopIteration:
                        return
                try:
                    status, latency, raw = _post_body(url, level_bodies[job], args.timeout)
                    if status != 200:
                        with state_lock:
                            errors.append(f"HTTP {status}")
                        continue
                    pre_ms, rows_ms = _engine_timings_from_body(raw)
                    with state_lock:
                        per_client_lat[index].append(latency)
                        if pre_ms is not None:
                            prefill_ms_values.append(pre_ms)
                        if rows_ms is not None:
                            rows_ms_values.append(rows_ms)
                except Exception as exc:  # noqa: BLE001
                    with state_lock:
                        errors.append(f"{type(exc).__name__}: {exc}")

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(clients)]
        for thread in threads:
            thread.start()
        sampler = None
        e_before = meter.counter_snapshot() if meter.has_counter() else {}
        if not meter.has_counter() and meter.has_power():
            sampler = meter.start_power()
        pids = _pid_descendants(args.server_pid) if args.server_pid else []
        rss_before = sum(proc_status(p).get("VmRSS", 0) for p in pids) if pids else None
        ready.wait()
        t0 = time.perf_counter()
        start_event.set()
        for thread in threads:
            thread.join()
        wall = time.perf_counter() - t0
        power_stats = sampler.stop() if sampler is not None else None
        e_after = meter.counter_snapshot() if meter.has_counter() else {}
        rss_after = sum(proc_status(p).get("VmRSS", 0) for p in pids) if pids else None
        vram = {str(p): fdinfo_memory(p, args.backend) for p in pids} if pids else None
        lat = [x for group in per_client_lat for x in group]
        arr = np.asarray(lat, dtype=np.float64)
        decisions = len(lat) * nq
        entry = {
            "clients": clients,
            "requests_per_client": args.concurrency_requests,
            "total_requests": total,
            "completed_requests": len(lat),
            "errors": errors[:10],
            "error_count": len(errors),
            "wall_s": wall,
            "latency_ms": {
                "mean": float(arr.mean() * 1000.0) if arr.size else None,
                "p50": float(np.percentile(arr, 50) * 1000.0) if arr.size else None,
                "p95": float(np.percentile(arr, 95) * 1000.0) if arr.size else None,
                "p99": float(np.percentile(arr, 99) * 1000.0) if arr.size else None,
                "max": float(arr.max() * 1000.0) if arr.size else None,
            },
            "engine_timings_ms": {
                "prefill_ms": _timing_summary(prefill_ms_values),
                "rows_ms": _timing_summary(rows_ms_values),
            },
            "engine_timings_ms_per_request": {
                "prefill_ms": prefill_ms_values,
                "rows_ms": rows_ms_values,
            },
            "requests_per_s": len(lat) / wall if wall > 0 else None,
            "questions_per_s": decisions / wall if wall > 0 else None,
            "decisions_per_s": decisions / wall if wall > 0 else None,
            "rss_bytes_before": rss_before,
            "rss_bytes_after": rss_after,
            "vram_bytes": vram,
        }
        energy = {}
        if meter.has_counter() and e_before and e_after:
            energy = {label: (e_after[label] - e_before[label]) / 1e6
                      for label in e_before if label in e_after}
            entry["energy_method"] = meter.method
            entry["energy_label"] = energy_label
            mean_power = {k: v / wall for k, v in energy.items()} if wall > 0 else {}
            entry.update(_cap_fields(meter, mean_power))
        elif power_stats:
            energy = {label: v["joules"] for label, v in power_stats.items()}
            entry["power_w_mean"] = {label: v["mean_w"] for label, v in power_stats.items()}
            entry["power_w_min"] = {label: v["min_w"] for label, v in power_stats.items()}
            entry["power_w_max"] = {label: v["max_w"] for label, v in power_stats.items()}
            entry["power_samples"] = next(iter(power_stats.values()), {}).get("samples", 0)
            entry["energy_method"] = meter.method
            entry["energy_label"] = energy_label
            entry.update(_cap_fields(meter, entry["power_w_mean"]))
        if energy:
            entry["energy_joules"] = energy
            entry["energy_joules_per_decision"] = (
                {label: value / decisions for label, value in energy.items()} if decisions else {})
            if primary_idle_w is not None:
                net = _net_per_decision(energy, wall, decisions, idle_by_label, primary_idle_w)
                if net:
                    entry["energy_joules_per_decision_net"] = net
        levels[f"clients_{clients}"] = entry
        print(f"concurrency {clients}: requests={len(lat)}/{total} wall={wall:.2f}s "
              f"req/s={entry['requests_per_s']:.2f} decisions/s={entry['decisions_per_s']:.2f} "
              f"p50={entry['latency_ms']['p50']:.1f}ms p95={entry['latency_ms']['p95']:.1f}ms "
              f"engine_prefill_p50={entry['engine_timings_ms']['prefill_ms']['p50']}ms "
              f"engine_rows_p50={entry['engine_timings_ms']['rows_ms']['p50']}ms "
              f"errors={len(errors)}", flush=True)
    return {
        "modes": ["concurrency"],
        "http_url": url,
        "state_mode": args.state_mode,
        "state_mode_label": STATE_MODE_LABELS[args.state_mode],
        "state_meta": state_meta,
        "questions_per_request": nq,
        "concurrency_questions": nq,
        "concurrency_levels": args.concurrency_levels,
        "concurrency_requests": args.concurrency_requests,
        "energy_method": meter.method,
        "energy_hwmon": str(meter.hwmon_dir) if meter.hwmon_dir else None,
        "energy_label": energy_label,
        "power_cap_w": meter.power_cap_w,
        "power1_cap_w": meter.power_cap_w,
        "idle_before": idle_before,
        "loaded_idle_power_w": idle_by_label,
        "idle_power_w": primary_idle_w,
        "idle_power": idle_before,
        "concurrency": levels,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--backend", default="sycl")
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-context", type=int, default=4096)
    parser.add_argument("--engine-arg", action="append", default=[])
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--short-tokens", type=int, default=64)
    parser.add_argument("--long-tokens", type=int, default=1024)
    parser.add_argument("--repeats-1q", type=int, default=20)
    parser.add_argument("--repeats-8q", type=int, default=10)
    parser.add_argument("--repeats-other", type=int, default=None,
                        help="repeats for 16q/32q (default: --repeats-8q)")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--short-questions", default="1,8")
    parser.add_argument("--long-questions", default="1,8,16,32")
    parser.add_argument("--state-mode", choices=[STATE_MODE_TEACHER, STATE_MODE_SYNTHETIC],
                        default=STATE_MODE_TEACHER,
                        help="teacher (default): distinct realistic prefixes from teacher-case texts; "
                             "synthetic: old repeated phrase")
    parser.add_argument("--synthetic-states", action="store_true",
                        help="alias for --state-mode synthetic (synthetic repeated phrase)")
    parser.add_argument("--teacher-cases", type=Path, default=TEACHER_CASES)
    parser.add_argument("--idle-seconds", type=float, default=30.0)
    parser.add_argument("--energy-hz", type=float, default=20.0)
    parser.add_argument("--energy-hwmon", default=None)
    parser.add_argument("--compute-pci", default=None,
                        help="PCI address of the benchmarked GPU (e.g. 0000:03:00.0) for hwmon sensor selection")
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--http-url", default=None,
                        help="run the 1/2/4/8 HTTP-client concurrency benchmark against this server")
    parser.add_argument("--concurrency-levels", default="1,2,4,8")
    parser.add_argument("--concurrency-questions", type=int, default=1)
    parser.add_argument("--concurrency-requests", type=int, default=10)
    parser.add_argument("--server-pid", type=int, default=None)
    args = parser.parse_args()
    args.short_questions = [int(x) for x in str(args.short_questions).split(",") if x.strip()]
    args.long_questions = [int(x) for x in str(args.long_questions).split(",") if x.strip()]
    args.concurrency_levels = [int(x) for x in str(args.concurrency_levels).split(",") if x.strip()]
    if args.synthetic_states:
        args.state_mode = STATE_MODE_SYNTHETIC
    if args.repeats_other is None:
        args.repeats_other = args.repeats_8q

    adapter = DeciderAdapter(str(args.model_dir))
    if args.http_url:
        bodies, state_meta = build_concurrency_bodies(args, adapter)
        compute_pids = _pid_descendants(args.server_pid) if args.server_pid else None
        meter = _meter_from_args(args, compute_pids=compute_pids)
        summary = run_concurrency(args, meter, bodies, state_meta)
        summary.update({
            "engine": str(args.engine) if args.engine else None,
            "model": str(args.model) if args.model else None,
            "model_dir": str(args.model_dir),
            "backend": args.backend,
            "max_context": args.max_context,
            "engine_args": args.engine_arg,
            "short_tokens": args.short_tokens,
            "vram_method": ("proc fdinfo DRM client memory (xe/amdgpu); server pid + descendants"),
        })
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(summary, indent=2) + "\n")
        print(json.dumps({k: summary[k] for k in ("concurrency", "idle_before", "energy_method")}, indent=2))
        return 0

    if args.engine is None or args.model is None:
        parser.error("--engine and --model are required unless --http-url is used")
    requests_by_key, scenario_meta = build_scenario_requests(args, adapter)
    summary = run_scenarios(args, adapter, requests_by_key, scenario_meta)
    summary.update({
        "engine": str(args.engine),
        "model": str(args.model),
        "model_dir": str(args.model_dir),
        "backend": args.backend,
        "max_context": args.max_context,
        "engine_args": args.engine_arg,
        "short_tokens": args.short_tokens,
        "long_tokens": args.long_tokens,
        "warmup": args.warmup,
        "repeats_1q": args.repeats_1q,
        "repeats_other": args.repeats_other,
        "state_mode": args.state_mode,
        "state_mode_label": STATE_MODE_LABELS[args.state_mode],
    })
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("state_mode", "state_mode_label", "scenarios",
                                              "final_rss", "idle_before", "idle_after")}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
