#!/usr/bin/env python3
"""Build docs/systemone/BENCHMARKS.md from benchmark JSON (no hand-typed numbers).

Inputs:
  --hip-dir   m04-bench-out/   (bench/hip-{q}-snapshot-on.json, snapshot-off.json, concurrency.json)
  --sycl-dir  m06-sycl-bench-out/ (bench/sycl-{q}-*.json)

The like-for-like comparison is HIP snapshot-OFF (recompute) vs SYCL (recompute).
HIP snapshot-ON is shown separately as the HIP state-reuse advantage.
Q8_0 is the preferred configuration.  Engine fidelity and quantization quality
are out of scope (links only).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

QUANTS = [("q8_0", "Q8_0"), ("q4km", "Q4_K_M")]
SCENARIO_ORDER = [
    "short_state_1q", "short_state_8q",
    "long_state_1q", "long_state_8q", "long_state_16q", "long_state_32q",
]
CONCURRENCY_ORDER = ["clients_1", "clients_2", "clients_4", "clients_8"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(value: Any, digits: int = 2) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return str(value)


def ratio(a: Any, b: Any, digits: int = 2) -> str:
    if a is None or b in (None, 0):
        return "—"
    try:
        return f"{float(a) / float(b):.{digits}f}×"
    except (TypeError, ValueError, ZeroDivisionError):
        return "—"


def pick_energy_key(mapping: dict[str, Any] | None) -> str | None:
    if not isinstance(mapping, dict) or not mapping:
        return None
    for key in ("PPT", "card", "pkg"):
        if key in mapping:
            return key
    return sorted(mapping)[0]


def energy_gross(entry: dict[str, Any]) -> float | None:
    mapping = entry.get("energy_joules_per_decision")
    key = pick_energy_key(mapping)
    return float(mapping[key]) if key is not None else None


def energy_net(entry: dict[str, Any]) -> float | None:
    mapping = entry.get("energy_joules_per_decision_net")
    key = pick_energy_key(mapping) or pick_energy_key(entry.get("energy_joules_per_decision"))
    if isinstance(mapping, dict) and key in mapping:
        return float(mapping[key])
    return None


def energy_key(entry: dict[str, Any]) -> str | None:
    return pick_energy_key(entry.get("energy_joules_per_decision"))


def lat_p50(entry: dict[str, Any]) -> float | None:
    return (entry.get("latency_ms") or {}).get("p50")


def lat_p95(entry: dict[str, Any]) -> float | None:
    return (entry.get("latency_ms") or {}).get("p95")


def lat_p99(entry: dict[str, Any]) -> float | None:
    return (entry.get("latency_ms") or {}).get("p99")


def lat_p95_p99(entry: dict[str, Any], which: str) -> float | None:
    return (entry.get("latency_ms") or {}).get(which)


def decisions_per_s(entry: dict[str, Any]) -> float | None:
    return entry.get("decisions_per_s")


def engine_p50(entry: dict[str, Any], which: str) -> float | None:
    return ((entry.get("engine_timings_ms") or {}).get(which) or {}).get("p50")


def power_cap(entry: dict[str, Any], top: dict[str, Any] | None = None) -> float | None:
    if entry.get("power_cap_w") is not None:
        return float(entry["power_cap_w"])
    if top and top.get("power_cap_w") is not None:
        return float(top["power_cap_w"])
    return None


def ge95(entry: dict[str, Any]) -> bool | None:
    value = entry.get("mean_power_ge_95pct_cap")
    return None if value is None else bool(value)


def vram_bytes(entry: dict[str, Any], concurrency: bool = False) -> int | None:
    if concurrency:
        blob = entry.get("vram_bytes")
        best = 0
        if isinstance(blob, dict):
            for mem in blob.values():
                if not isinstance(mem, dict):
                    continue
                for key in ("drm-total-vram", "drm-total-vram0"):
                    if isinstance(mem.get(key), (int, float)):
                        best = max(best, int(mem[key]))
        return best or None
    blob = entry.get("vram_after_bytes")
    if isinstance(blob, dict):
        best = 0
        for key in ("drm-total-vram", "drm-total-vram0", "amd-requested-vram"):
            if isinstance(blob.get(key), (int, float)):
                best = max(best, int(blob[key]))
        return best or None
    return None


def vram_gib(entry: dict[str, Any], concurrency: bool = False) -> float | None:
    value = vram_bytes(entry, concurrency=concurrency)
    return value / float(1 << 30) if value else None


def rss_mib(entry: dict[str, Any], concurrency: bool = False) -> float | None:
    value = entry.get("rss_bytes_after") if concurrency else (
        entry.get("rss_hwm_bytes") or entry.get("rss_bytes_after"))
    return float(value) / float(1 << 20) if isinstance(value, (int, float)) else None


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def find_sycl_scenario_file(sycl_dir: Path, quant: str) -> Path | None:
    candidates = [
        sycl_dir / "bench" / f"sycl-{quant}-snapshot-off.json",
        sycl_dir / "bench" / f"sycl-{quant}-recompute.json",
        sycl_dir / "bench" / f"sycl-{quant}-snapshot-on.json",
        sycl_dir / "bench" / f"sycl-{quant}.json",
        sycl_dir / f"sycl-{quant}-snapshot-off.json",
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return None


def find_sycl_conc_file(sycl_dir: Path, quant: str) -> Path | None:
    for candidate in (
        sycl_dir / "bench" / f"sycl-{quant}-concurrency.json",
        sycl_dir / f"sycl-{quant}-concurrency.json",
    ):
        if candidate.exists():
            return candidate
    return None


def scenario_order(scenarios: dict[str, Any]) -> list[str]:
    known = [name for name in SCENARIO_ORDER if name in scenarios]
    return known + sorted(name for name in scenarios if name not in known)


def conc_order(levels: dict[str, Any]) -> list[str]:
    known = [name for name in CONCURRENCY_ORDER if name in levels]
    return known + sorted(name for name in levels if name not in known)


def first_meta(files: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for doc in files:
        for key in keys:
            if key in doc and key not in out:
                out[key] = doc[key]
    return out


def display_path(path: Path, hip_dir: Path, sycl_dir: Path) -> str:
    """Show a source file relative to a placeholder, never as a local absolute path."""
    for base, label in ((hip_dir, "<m04-bench-out>"), (sycl_dir, "<m06-sycl-bench-out>")):
        try:
            return f"{label}/{Path(path).resolve().relative_to(Path(base).resolve()).as_posix()}"
        except ValueError:
            continue
    return f"<local>/{Path(path).name}"


def build(hip_dir: Path, sycl_dir: Path) -> str:
    hip_files: dict[str, dict[str, Path]] = {}
    sycl_files: dict[str, dict[str, Path | None]] = {}
    hip_docs: dict[str, dict[str, dict[str, Any] | None]] = {}
    sycl_docs: dict[str, dict[str, dict[str, Any] | None]] = {}
    missing: dict[str, list[str]] = {}
    source_paths: list[Path] = []
    for q, _label in QUANTS:
        hip_files[q] = {
            "on": hip_dir / "bench" / f"hip-{q}-snapshot-on.json",
            "off": hip_dir / "bench" / f"hip-{q}-snapshot-off.json",
            "concurrency": hip_dir / "bench" / f"hip-{q}-concurrency.json",
        }
        sycl_files[q] = {
            "scenarios": find_sycl_scenario_file(sycl_dir, q),
            "concurrency": find_sycl_conc_file(sycl_dir, q),
        }
        missing[q] = [str(p) for p in hip_files[q].values() if not p.exists()]
        for kind, p in sycl_files[q].items():
            if p is None or not p.exists():
                missing[q].append(f"sycl-{q}-{kind} (not found under {sycl_dir})")
        hip_docs[q] = {k: (load_json(p) if p.exists() else None) for k, p in hip_files[q].items()}
        sycl_docs[q] = {k: (load_json(p) if p is not None and p.exists() else None)
                        for k, p in sycl_files[q].items()}
        source_paths.extend(p for p in hip_files[q].values() if p.exists())
        source_paths.extend(p for p in sycl_files[q].values() if p is not None and p.exists())
    hip_summary_path = hip_dir / "summary.json"
    sycl_summary_path = sycl_dir / "summary.json"
    hip_summary = load_json(hip_summary_path) if hip_summary_path.exists() else {}
    sycl_summary = load_json(sycl_summary_path) if sycl_summary_path.exists() else {}
    if hip_summary_path.exists():
        source_paths.append(hip_summary_path)
    if sycl_summary_path.exists():
        source_paths.append(sycl_summary_path)

    all_hip_docs = [doc for q in hip_docs for doc in hip_docs[q].values() if doc is not None]
    all_sycl_docs = [doc for q in sycl_docs for doc in sycl_docs[q].values() if doc is not None]
    hip_meta = first_meta(all_hip_docs, ("state_mode", "state_mode_label", "warmup", "repeats_1q",
                                         "repeats_other", "short_tokens", "long_tokens",
                                         "energy_method", "energy_label", "max_context",
                                         "engine_args"))
    sycl_meta = first_meta(all_sycl_docs, ("state_mode", "state_mode_label", "warmup", "repeats_1q",
                                           "repeats_other", "short_tokens", "long_tokens",
                                           "energy_method", "energy_label", "max_context",
                                           "engine_args"))
    hip_device = hip_summary.get("device_label") or "AMD Radeon AI PRO R9700"
    sycl_device = sycl_summary.get("device_label") or "Intel(R) Arc(TM) Pro B50 Graphics"
    hip_engine_sha = (hip_summary.get("paths") or {}).get("engine_sha256")
    sycl_engine_sha = sycl_summary.get("engine_sha256")
    hip_caps = sorted({power_cap(v, hip_docs[q][mode])
                       for q in hip_docs if hip_docs[q].get("on") and hip_docs[q].get("off")
                       for mode in ("on", "off")
                       for v in hip_docs[q][mode].get("scenarios", {}).values()
                       if power_cap(v, hip_docs[q][mode]) is not None})
    sycl_caps = sorted({power_cap(v, sycl_docs[q]["scenarios"]) for q in sycl_docs
                        if sycl_docs[q].get("scenarios")
                        for v in sycl_docs[q]["scenarios"].get("scenarios", {}).values()
                        if power_cap(v, sycl_docs[q]["scenarios"]) is not None})
    hip_idle_s = next(((d.get("idle_before") or {}).get("seconds")
                       for q in hip_docs for d in (hip_docs[q].get("on"), hip_docs[q].get("off"))
                       if d and (d.get("idle_before") or {}).get("seconds") is not None), None)
    sycl_idle_s = next(((sycl_docs[q]["scenarios"].get("idle_before") or {}).get("seconds")
                        for q in sycl_docs if sycl_docs[q].get("scenarios")
                        if (sycl_docs[q]["scenarios"].get("idle_before") or {}).get("seconds") is not None), None)
    hip_conc_requests = first_meta([hip_docs[q]["concurrency"] for q in hip_docs
                                    if hip_docs[q].get("concurrency")],
                                   ("concurrency_requests", "concurrency_questions"))
    sycl_conc_requests = first_meta([sycl_docs[q]["concurrency"] for q in sycl_docs
                                      if sycl_docs[q].get("concurrency")],
                                    ("concurrency_requests", "concurrency_questions"))

    lines: list[str] = []
    lines += [
        "# System One benchmarks: HIP R9700 vs SYCL B50",
        "",
        "Generated by `tools/systemone/bench_compare.py` from the benchmark JSON files listed below. "
        "No benchmark value in this document is entered by hand. "
        "For the confirmed R9700 kernel-level attribution of the fixed per-request cost, see "
        "[M06_PROFILING.md](M06_PROFILING.md).",
        "",
        "**Q8_0 is the preferred reference configuration.** Engine fidelity and quantization quality "
        "are out of scope here; see [M04.md](M04.md) §1–§3 and [Q4KM.md](Q4KM.md).",
        "",
        "## Scope and comparison conditions",
        "",
        "- **Like-for-like path:** HIP **snapshot-off** (`TINTERO_SCORE_NO_SNAPSHOT=1`, recompute) vs "
        "SYCL (the SYCL SCORE engine has no snapshot path and always recomputes each row).",
        "- **HIP state-reuse advantage:** HIP **snapshot-on** is shown separately, never mixed into "
        "the like-for-like table.",
        "- **HIP vs SYCL HTTP concurrency:** HIP uses its default snapshot-on decision engine, while "
        "SYCL recomputes; these tables are context, not like-for-like.",
        "",
        "| condition | HIP (R9700) | SYCL (B50) |",
        "| --- | --- | --- |",
        f"| GPU | {hip_device} | {sycl_device} |",
        f"| Engine binary sha256 | `{hip_engine_sha or '—'}` | `{sycl_engine_sha or '—'}` |",
        "| Backend / driver | HIP on ROCm 10.0.0 (amdgpu kernel driver 7.1.3, Linux 7.0.0-48-generic) | "
        "SYCL on Intel oneAPI 2026.2.1 (Level Zero, xe DRM kernel driver, Linux 7.0.0-48-generic) |",
        f"| Engine args | `{hip_meta.get('engine_args')}` | `{sycl_meta.get('engine_args')}` |",
        f"| State mode | `{hip_meta.get('state_mode')}` ({hip_meta.get('state_mode_label')}) | "
        f"`{sycl_meta.get('state_mode')}` ({sycl_meta.get('state_mode_label')}) |",
        f"| Prefix tokens (short / long) | {hip_meta.get('short_tokens')} (+1) / {hip_meta.get('long_tokens')} | "
        f"{sycl_meta.get('short_tokens')} (+1) / {sycl_meta.get('long_tokens')} |",
        f"| Repeats (1q / other), warm-up | {hip_meta.get('repeats_1q')} / {hip_meta.get('repeats_other')}, "
        f"warm-up {hip_meta.get('warmup')} | {sycl_meta.get('repeats_1q')} / {sycl_meta.get('repeats_other')}, "
        f"warm-up {sycl_meta.get('warmup')} |",
        f"| Loaded-idle window | {fnum(hip_idle_s, 0)} s before and after | {fnum(sycl_idle_s, 0)} s before and after |",
        f"| Power cap | {', '.join(fnum(c, 1) for c in hip_caps)} W | "
        f"{', '.join(fnum(c, 1) for c in sycl_caps)} W |",
        f"| Energy sensor | {hip_meta.get('energy_label')} (`{hip_meta.get('energy_method')}`) | "
        f"{sycl_meta.get('energy_label')} (`{sycl_meta.get('energy_method')}`) |",
        "| Clocks | Not locked/pinned; sustained load at the power cap (see ≥95% cap flags) | "
        "Not locked/pinned; sustained load at the power cap (see ≥95% cap flags) |",
        f"| Loaded-idle / energy definition | net = gross minus loaded-idle; see JSON | "
        "net = gross minus loaded-idle; SYCL tables use the xe `card` (`energy1_input`) sensor as primary "
        "(`pkg`/`energy2_input` is also recorded in JSON) |",
        "",
        f"HTTP concurrency settings: HIP requests={hip_conc_requests.get('concurrency_requests')}, "
        f"questions={hip_conc_requests.get('concurrency_questions')}; "
        f"SYCL requests={sycl_conc_requests.get('concurrency_requests')}, "
        f"questions={sycl_conc_requests.get('concurrency_questions')}.",
        "",
    ]

    for q, label in QUANTS:
        if missing.get(q):
            lines += [
                f"## {label}",
                "",
                "Absent: missing recorded input(s): " + ", ".join(f"`{p}`" for p in missing[q]),
                "",
            ]
            continue
        hip_on = hip_docs[q]["on"]
        hip_off = hip_docs[q]["off"]
        hip_conc = hip_docs[q]["concurrency"]
        sycl = sycl_docs[q]["scenarios"]
        sycl_conc = sycl_docs[q]["concurrency"]
        pref = " (preferred)" if q == "q8_0" else ""
        lines += [f"## {label}{pref}", ""]

        # Like-for-like latency / throughput table
        scenarios = scenario_order(hip_off.get("scenarios", {}))
        sycl_sc = sycl.get("scenarios", {})
        lines += [
            f"### {label} — like-for-like recompute: HIP snapshot-off vs SYCL",
            "",
            "| scenario | HIP off p50 ms | SYCL p50 ms | SYCL/HIP | HIP off p95 ms | SYCL p95 ms | "
            "HIP off p99 ms | SYCL p99 ms | HIP off decisions/s | SYCL decisions/s |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in scenarios:
            h = hip_off["scenarios"].get(name, {})
            s = sycl_sc.get(name, {})
            lines.append(
                f"| {name} | {fnum(lat_p50(h))} | {fnum(lat_p50(s))} | "
                f"{ratio(lat_p50(s), lat_p50(h))} | {fnum(lat_p95(h))} | {fnum(lat_p95(s))} | "
                f"{fnum(lat_p99(h))} | {fnum(lat_p99(s))} | {fnum(decisions_per_s(h))} | "
                f"{fnum(decisions_per_s(s))} |")
        lines += [
            "",
            "| scenario | HIP off prefill_ms p50 | SYCL prefill_ms p50 | HIP off rows_ms p50 | "
            "SYCL rows_ms p50 | HIP off gross J/dec | SYCL gross J/dec | HIP off net J/dec | "
            "SYCL net J/dec | HIP off cap W | SYCL cap W |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in scenarios:
            h = hip_off["scenarios"].get(name, {})
            s = sycl_sc.get(name, {})
            lines.append(
                f"| {name} | {fnum(engine_p50(h, 'prefill_ms'))} | {fnum(engine_p50(s, 'prefill_ms'))} | "
                f"{fnum(engine_p50(h, 'rows_ms'))} | {fnum(engine_p50(s, 'rows_ms'))} | "
                f"{fnum(energy_gross(h), 3)} | {fnum(energy_gross(s), 3)} | "
                f"{fnum(energy_net(h), 3)} | {fnum(energy_net(s), 3)} | "
                f"{fnum(power_cap(h, hip_off), 1)} | {fnum(power_cap(s, sycl), 1)} |")
        lines += [
            "",
            "| scenario | HIP off ≥95% cap | SYCL ≥95% cap | HIP off VRAM GiB | SYCL VRAM GiB | "
            "HIP off RSS HWM MiB | SYCL RSS HWM MiB | SYCL sensor key |",
            "| --- | :---: | :---: | ---: | ---: | ---: | ---: | --- |",
        ]
        for name in scenarios:
            h = hip_off["scenarios"].get(name, {})
            s = sycl_sc.get(name, {})
            lines.append(
                f"| {name} | {'yes' if ge95(h) else 'no'} | {'yes' if ge95(s) else 'no'} | "
                f"{fnum(vram_gib(h))} | {fnum(vram_gib(s))} | {fnum(rss_mib(h), 1)} | "
                f"{fnum(rss_mib(s), 1)} | `{energy_key(s) or '—'}` |")
        lines.append("")

        # HIP snapshot-on full table
        lines += [
            f"### {label} — HIP snapshot-on (state-reuse path, not like-for-like with SYCL)",
            "",
            "| scenario | p50 ms | p95 ms | p99 ms | decisions/s | prefill_ms p50 | rows_ms p50 | "
            "gross J/dec | net J/dec | cap W | ≥95% cap | VRAM GiB | RSS HWM MiB |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |",
        ]
        for name in scenario_order(hip_on.get("scenarios", {})):
            h = hip_on["scenarios"].get(name, {})
            lines.append(
                f"| {name} | {fnum(lat_p50(h))} | {fnum(lat_p95(h))} | {fnum(lat_p99(h))} | "
                f"{fnum(decisions_per_s(h))} | {fnum(engine_p50(h, 'prefill_ms'))} | "
                f"{fnum(engine_p50(h, 'rows_ms'))} | {fnum(energy_gross(h), 3)} | "
                f"{fnum(energy_net(h), 3)} | {fnum(power_cap(h, hip_on), 1)} | "
                f"{'yes' if ge95(h) else 'no'} | {fnum(vram_gib(h))} | {fnum(rss_mib(h), 1)} |")
        lines += [
            "",
            "| scenario | HIP on p50 ms | HIP off p50 ms | off/on speedup | HIP on decisions/s | "
            "HIP off decisions/s | HIP on rows_ms/row | HIP off rows_ms/row |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in scenarios:
            on = hip_on["scenarios"].get(name, {})
            off = hip_off["scenarios"].get(name, {})
            on_rows = on.get("rows") or 1
            off_rows = off.get("rows") or 1
            on_rows_ms = engine_p50(on, "rows_ms")
            off_rows_ms = engine_p50(off, "rows_ms")
            lines.append(
                f"| {name} | {fnum(lat_p50(on))} | {fnum(lat_p50(off))} | "
                f"{ratio(lat_p50(off), lat_p50(on))} | {fnum(decisions_per_s(on))} | "
                f"{fnum(decisions_per_s(off))} | "
                f"{fnum(on_rows_ms / on_rows if on_rows_ms is not None else None)} | "
                f"{fnum(off_rows_ms / off_rows if off_rows_ms is not None else None)} |")
        lines.append("")

        # Concurrency
        lines += [
            f"### {label} — HTTP concurrency (HIP default snapshot-on vs SYCL recompute; context only)",
            "",
            "| clients | HIP req/s | SYCL req/s | HIP decisions/s | SYCL decisions/s | HIP p50 ms | "
            "SYCL p50 ms | HIP p95 ms | SYCL p95 ms | HIP prefill_ms p50 | SYCL prefill_ms p50 | "
            "HIP rows_ms p50 | SYCL rows_ms p50 |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        hip_levels = hip_conc.get("concurrency", {})
        sycl_levels = sycl_conc.get("concurrency", {})
        for name in conc_order(hip_levels):
            h = hip_levels.get(name, {})
            s = sycl_levels.get(name, {})
            clients = h.get("clients") or s.get("clients") or name
            lines.append(
                f"| {clients} | {fnum(h.get('requests_per_s'))} | {fnum(s.get('requests_per_s'))} | "
                f"{fnum(decisions_per_s(h))} | {fnum(decisions_per_s(s))} | "
                f"{fnum(lat_p50(h))} | {fnum(lat_p50(s))} | {fnum(lat_p95(h))} | {fnum(lat_p95(s))} | "
                f"{fnum(engine_p50(h, 'prefill_ms'))} | {fnum(engine_p50(s, 'prefill_ms'))} | "
                f"{fnum(engine_p50(h, 'rows_ms'))} | {fnum(engine_p50(s, 'rows_ms'))} |")
        lines += [
            "",
            "| clients | HIP gross J/dec | SYCL gross J/dec | HIP net J/dec | SYCL net J/dec | "
            "HIP cap W | SYCL cap W | HIP errors | SYCL errors | HIP VRAM GiB | SYCL VRAM GiB | "
            "HIP RSS MiB | SYCL RSS MiB |",
            "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name in conc_order(hip_levels):
            h = hip_levels.get(name, {})
            s = sycl_levels.get(name, {})
            clients = h.get("clients") or s.get("clients") or name
            lines.append(
                f"| {clients} | {fnum(energy_gross(h), 3)} | {fnum(energy_gross(s), 3)} | "
                f"{fnum(energy_net(h), 3)} | {fnum(energy_net(s), 3)} | "
                f"{fnum(power_cap(h, hip_conc), 1)} | {fnum(power_cap(s, sycl_conc), 1)} | "
                f"{h.get('error_count', '—')} | {s.get('error_count', '—')} | "
                f"{fnum(vram_gib(h, concurrency=True))} | {fnum(vram_gib(s, concurrency=True))} | "
                f"{fnum(rss_mib(h, concurrency=True), 1)} | {fnum(rss_mib(s, concurrency=True), 1)} |")
        lines.append("")

    lines += [
        "## Source files (sha256)",
        "",
        "These files are local benchmark outputs and are not committed to the repository; "
        "the paths use neutral placeholders for the local output directories.",
        "",
        "| file | sha256 |",
        "| --- | --- |",
    ]
    for path in sorted(set(source_paths)):
        lines.append(f"| `{display_path(path, hip_dir, sycl_dir)}` | `{sha256_file(path)}` |")
    lines.append("")
    return "\n".join(lines) + "\n"


def resolve_dir(ap: argparse.ArgumentParser, value: Path | None, env_name: str, flag: str) -> Path:
    if value is not None:
        return value
    env_value = os.environ.get(env_name)
    if env_value:
        return Path(env_value)
    ap.error(f"{flag} or {env_name} is required (no default)")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--hip-dir", type=Path, default=None)
    ap.add_argument("--sycl-dir", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "docs/systemone/BENCHMARKS.md")
    args = ap.parse_args()
    hip_dir = resolve_dir(ap, args.hip_dir, "M06_HIP_BENCH_DIR", "--hip-dir")
    sycl_dir = resolve_dir(ap, args.sycl_dir, "M06_SYCL_BENCH_DIR", "--sycl-dir")
    text = build(hip_dir, sycl_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    print(f"wrote {args.out} ({len(text)} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
