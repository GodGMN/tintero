#!/usr/bin/env python3
"""Recompute net energy in existing bench_matrix.py results from a fixed idle baseline.

For result JSONs that stored per-cell ``energy.gross_joules`` and
``energy.timed_wall_s``, this replaces the per-cell net-energy fields with

    net_J(label) = gross_J(label) - fixed_idle_power_W(label) * timed_wall_s

using a stable idle baseline measured with no engine loaded (see
``bench_matrix.py --idle-only``).  Gross energy, latency and wall time are
left untouched; the pre-postprocess energy metadata is kept under
``energy.pre_postprocess`` and a provenance record is appended to the
top-level ``postprocessing`` list.

Usage:
  python tools/systemone/bench_matrix_rebaseline.py \
      --baseline results/idle-baseline.json \
      --input results/sycl-decider.json results/sycl-d1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load_baseline(path: Path) -> tuple[dict[str, float], dict[str, Any], str]:
    doc = json.loads(path.read_text())
    baseline = doc.get("idle_baseline") or {}
    power = baseline.get("power_w") or {}
    if not isinstance(power, dict) or not power:
        raise SystemExit(f"baseline file {path} has no idle_baseline.power_w mapping")
    clean = {}
    for label, value in power.items():
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise SystemExit(f"invalid baseline power for {label!r}: {value!r}")
        clean[str(label)] = float(value)
    return clean, baseline, sha256_file(path)


def recompute_result(doc: dict[str, Any], baseline_power: dict[str, float],
                     baseline_meta: dict[str, Any], baseline_path: Path,
                     baseline_sha: str, description: str) -> dict[str, Any]:
    top_energy = doc.get("energy") or {}
    existing = [rec for rec in (doc.get("postprocessing") or [])
                if rec.get("tool") == "tools/systemone/bench_matrix_rebaseline.py"]
    if existing or doc.get("fixed_idle_baseline") is not None:
        raise SystemExit("refusing to rebaseline a result that already has a "
                         "bench_matrix_rebaseline.py record; running twice would corrupt "
                         "energy.pre_postprocess")
    power_cap_w = top_energy.get("power_cap_w")
    if power_cap_w is None:
        power_cap_w = baseline_meta.get("power_cap_w")
    skipped = []
    recomputed = 0
    for cid, cell in (doc.get("cells") or {}).items():
        energy = cell.get("energy")
        if not isinstance(energy, dict):
            skipped.append({"cell": cid, "reason": "missing energy object"})
            continue
        gross = energy.get("gross_joules")
        wall = energy.get("timed_wall_s")
        if not isinstance(gross, dict) or not gross:
            skipped.append({"cell": cid, "reason": "gross_joules not stored"})
            continue
        if not isinstance(wall, (int, float)) or isinstance(wall, bool) or wall <= 0:
            skipped.append({"cell": cid, "reason": "timed_wall_s not stored"})
            continue
        repeats = cell.get("repeats")
        decisions = cell.get("decisions")
        if not isinstance(repeats, int) or repeats < 1:
            repeats = len(cell.get("latency_ms_values") or []) or None
        if not isinstance(decisions, int) or decisions < 1:
            nq = cell.get("question_count")
            decisions = (repeats * nq) if (isinstance(repeats, int) and isinstance(nq, int)) else None
        old_summary = {
            "idle_baseline": energy.get("idle_baseline"),
            "idle_power_w": energy.get("idle_power_w"),
            "net_joules": energy.get("net_joules"),
            "net_joules_per_request": energy.get("net_joules_per_request"),
            "net_joules_per_decision": energy.get("net_joules_per_decision"),
            "primary_idle_power_w": energy.get("primary_idle_power_w"),
            "primary_net_joules": energy.get("primary_net_joules"),
            "primary_net_joules_per_request": energy.get("primary_net_joules_per_request"),
            "primary_net_joules_per_decision": energy.get("primary_net_joules_per_decision"),
        }
        missing_labels = [label for label in gross if label not in baseline_power]
        if missing_labels:
            raise SystemExit(f"cell {cid}: baseline has no power for label(s) "
                             f"{missing_labels} (refusing to substitute 0 W)")
        idle_w = {label: float(baseline_power[label]) for label in gross}
        net_j = {label: float(gross[label]) - idle_w[label] * float(wall)
                 for label in gross}
        primary = energy.get("primary_label")
        if primary is None and gross:
            primary = next(iter(sorted(gross)))
        mean_w = {label: float(gross[label]) / float(wall) for label in gross}
        power_cap_fraction = None
        if power_cap_w and primary is not None and mean_w.get(primary) is not None:
            power_cap_fraction = float(mean_w[primary]) / float(power_cap_w)
        energy["pre_postprocess"] = old_summary
        energy["gross_joules"] = {k: float(v) for k, v in gross.items()}
        energy["gross_joules_per_decision"] = (
            {k: float(v) / decisions for k, v in gross.items()} if decisions else {})
        energy["gross_joules_per_request"] = (
            {k: float(v) / repeats for k, v in gross.items()} if repeats else {})
        energy["net_joules"] = net_j
        energy["net_joules_per_decision"] = (
            {k: v / decisions for k, v in net_j.items()} if decisions else {})
        energy["net_joules_per_request"] = (
            {k: v / repeats for k, v in net_j.items()} if repeats else {})
        energy["idle_power_w"] = idle_w
        energy["idle_baseline"] = {
            "index": "fixed-postprocess-baseline",
            "method": baseline_meta.get("method"),
            "power_w": idle_w,
            "stable": baseline_meta.get("stable"),
            "seconds": baseline_meta.get("seconds"),
            "chunks": baseline_meta.get("chunks"),
            "source": "fixed idle baseline measured with no engine loaded and applied post hoc",
        }
        energy["mean_power_w"] = mean_w
        energy["power_cap_w"] = power_cap_w
        energy["power_cap_fraction"] = power_cap_fraction
        energy["power_cap_fraction_method"] = "mean gross power over timed_wall_s / power1_cap"
        energy["mean_power_ge_95pct_cap"] = bool(
            power_cap_fraction is not None and power_cap_fraction >= 0.95)
        energy["primary_label"] = primary
        if primary is not None:
            energy["primary_idle_power_w"] = idle_w.get(primary)
            energy["primary_gross_joules"] = float(gross[primary])
            energy["primary_net_joules"] = net_j[primary]
            if repeats:
                energy["primary_gross_joules_per_request"] = float(gross[primary]) / repeats
                energy["primary_net_joules_per_request"] = net_j[primary] / repeats
            if decisions:
                energy["primary_gross_joules_per_decision"] = float(gross[primary]) / decisions
                energy["primary_net_joules_per_decision"] = net_j[primary] / decisions
            energy["primary_mean_power_w"] = mean_w[primary]
            energy["primary_power_cap_fraction"] = power_cap_fraction
        recomputed += 1
    doc.setdefault("fixed_idle_baseline", {
        "source_file": str(baseline_path),
        "source_sha256": baseline_sha,
        "power_w": baseline_power,
        "method": baseline_meta.get("method"),
        "stable": baseline_meta.get("stable"),
        "seconds": baseline_meta.get("seconds"),
        "chunks": baseline_meta.get("chunks"),
    })
    record = {
        "tool": "tools/systemone/bench_matrix_rebaseline.py",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "description": description,
        "baseline_file": str(baseline_path),
        "baseline_sha256": baseline_sha,
        "baseline_power_w": baseline_power,
        "formula": "net_J(label) = gross_J(label) - baseline_power_W(label) * timed_wall_s",
        "cells_recomputed": recomputed,
        "cells_skipped": skipped,
        "note": "gross_joules and timed_wall_s are the stored per-cell values; "
                "latency and gross values are unchanged",
    }
    doc.setdefault("postprocessing", []).append(record)
    if skipped:
        raise SystemExit(f"could not recompute {len(skipped)} cell(s): {skipped[:5]}")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--input", nargs="+", required=True, type=Path)
    ap.add_argument("--out-dir", type=Path, default=None,
                    help="write updated files here instead of in-place")
    ap.add_argument("--description", default=(
        "recomputed net J from stored gross_joules and timed_wall_s using the fixed "
        "no-engine-load idle baseline"))
    args = ap.parse_args()
    baseline_power, baseline_meta, baseline_sha = load_baseline(args.baseline.resolve())
    loaded = []
    for path in args.input:
        p = path.resolve()
        doc = json.loads(p.read_text())
        original_sha = sha256_file(p)
        updated = recompute_result(doc, baseline_power, baseline_meta, args.baseline.resolve(),
                                   baseline_sha, args.description)
        updated["postprocessing"][-1]["input_sha256_before"] = original_sha
        loaded.append((p, updated))
    for p, updated in loaded:
        out = (args.out_dir / p.name).resolve() if args.out_dir else p
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=1) + "\n")
        tmp.replace(out)
        skipped = updated["postprocessing"][-1]["cells_skipped"]
        print(f"rebaselined {p} -> {out}: cells={updated['postprocessing'][-1]['cells_recomputed']} "
              f"skipped={len(skipped)} baseline_w={baseline_power}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
