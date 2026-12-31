#!/usr/bin/env python3
"""Re-derive shared_device_suspected in existing bench_matrix.py result JSONs.

The first flag heuristic compared the absolute card-wide-minus-process memory
delta with the threshold, so fixed driver/runtime overhead (constant per
engine, not attributed to process fdinfo) triggered false positives.  This
script applies the corrected rule:

    delta_change = (card_wide_peak - process_fdinfo_peak) - baseline_fixed_overhead
    delta_rule = delta_change > threshold
    baseline_suspect = baseline_fixed_overhead > 512 MiB ceiling
    shared_device_suspected = delta_rule or baseline_suspect

The baseline fixed overhead can be given explicitly (``--baseline-overhead-bytes``)
or is derived from the first cell's start snapshot
(``card_wide_sysfs_raw_start`` minus process ``fdinfo_start``).  The baseline
sanity guard catches a foreign process already resident before the baseline
(absorbed into the baseline).  The card-wide peak fallback sums VRAM+GTT from
the raw max-sampled snapshot; cells whose peaks cannot be derived (e.g. the
old ``sysfs_peak`` schema) are marked unknown (``shared_device_suspected=null``
plus a reason).  The script refuses to run twice on the same file, preserves
the old flag under ``shared_device_suspected_absolute_delta`` and appends
provenance to ``postprocessing``.

Usage:
  python tools/systemone/bench_matrix_rederive_shared_device.py \
      --input results/hip-d1.json results/hip-decider-snapshot-off.json \
              results/hip-decider-snapshot-on.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools" / "systemone"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_matrix import (  # noqa: E402
    SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES,
    _card_wide_sysfs_bytes,
    _snapshot_process_device_bytes,
    compute_shared_device_flag,
)

TOOL = "tools/systemone/bench_matrix_rederive_shared_device.py"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def derive_start_overhead(cell: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    mem = cell.get("memory") or {}
    sysfs = mem.get("card_wide_sysfs_raw_start")
    if sysfs is None:
        sysfs = mem.get("sysfs_start")
    fdinfo = mem.get("fdinfo_start")
    card = _card_wide_sysfs_bytes(sysfs or {})
    proc = _snapshot_process_device_bytes({"fdinfo": fdinfo or {}})
    if card is None or proc is None:
        raise SystemExit("cannot derive baseline overhead from first cell: missing "
                         "card_wide_sysfs_raw_start/start or fdinfo_start")
    return card - proc, {
        "card_wide_sysfs_bytes": card,
        "process_fdinfo_bytes": proc,
        "source_cell": cell.get("cell_id"),
    }


def rederive_result(doc: dict[str, Any], input_path: Path, input_sha: str,
                    baseline_override: int | None, threshold_override: int | None
                    ) -> dict[str, Any]:
    existing = [rec for rec in (doc.get("postprocessing") or [])
                if rec.get("tool") == TOOL]
    if existing:
        raise SystemExit(f"{input_path}: already rederived by {TOOL}; refusing a second run")
    cells = doc.get("cells") or {}
    if not cells:
        raise SystemExit(f"{input_path}: no cells")
    first_cell = next(iter(cells.values()))
    if baseline_override is None:
        baseline_overhead, baseline_detail = derive_start_overhead(first_cell)
        baseline_source = "first cell start snapshot: card_wide_sysfs_raw_start minus fdinfo_start"
    else:
        baseline_overhead = int(baseline_override)
        baseline_detail = {}
        baseline_source = "explicit --baseline-overhead-bytes"
    threshold_default = int(threshold_override if threshold_override is not None else 64 * 1024 * 1024)
    baseline_suspect = bool(
        baseline_overhead > SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES)
    before_flags = 0
    after_flags = 0
    unknown_cells = 0
    delta_changes = []
    rechecked = []
    for cid, cell in cells.items():
        mem = cell.setdefault("memory", {})
        card_peak = mem.get("card_wide_sysfs_max_sampled_bytes")
        if card_peak is None:
            # Fallback: sum VRAM + GTT from the raw max-sampled snapshot (the
            # old code took max(), which underestimates the card-wide peak).
            raw_max = mem.get("card_wide_sysfs_raw_max_sampled")
            card_peak = _card_wide_sysfs_bytes(raw_max or {})
        proc_peak = mem.get("max_sampled_between_requests_fdinfo_bytes")
        if proc_peak is None:
            raw_fd = mem.get("fdinfo_max_sampled_between_requests") or mem.get("fdinfo_peak")
            proc_peak = _snapshot_process_device_bytes({"fdinfo": raw_fd or {}})
        threshold = int(mem.get("shared_device_threshold_bytes", threshold_default))
        if threshold_override is not None:
            threshold = int(threshold_override)
        old_flag = bool(mem.get("shared_device_suspected"))
        if old_flag:
            before_flags += 1
        mem["shared_device_baseline_fixed_overhead_bytes"] = baseline_overhead
        mem["shared_device_baseline_fixed_overhead_ceiling_bytes"] = (
            SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES)
        mem["shared_device_baseline_source"] = baseline_source
        mem["shared_device_baseline_suspect"] = baseline_suspect
        mem["shared_device_threshold_bytes"] = threshold
        mem["shared_device_suspected_pre_fix"] = old_flag
        if card_peak is None or proc_peak is None:
            # Old schema (e.g. sysfs_peak) cannot yield a card-wide or process
            # peak: mark unknown instead of silently reporting False.
            missing = []
            if card_peak is None:
                missing.append("card_wide_peak")
            if proc_peak is None:
                missing.append("process_fdinfo_peak")
            mem["shared_device_delta_change_bytes"] = None
            # A suspect baseline still flags the cell: the delta rule is
            # unknown, but the baseline guard alone is sufficient.
            mem["shared_device_suspected"] = True if baseline_suspect else None
            mem["shared_device_suspected_delta_rule"] = None
            mem["shared_device_suspected_absolute_delta"] = None
            mem["shared_device_suspect_reason"] = (
                ("baseline_suspect; delta rule " if baseline_suspect else "")
                + "unknown: cannot derive " + " and ".join(missing)
                + " from this schema")
            mem["shared_device_flag_rule"] = (
                "(card_wide_peak - process_fdinfo_peak) - baseline_fixed_overhead > "
                "threshold OR baseline_fixed_overhead > baseline_overhead_ceiling; "
                "unknown when a peak is unavailable")
            unknown_cells += 1
            if baseline_suspect:
                after_flags += 1
            rechecked.append(cid)
            continue
        flag = compute_shared_device_flag(card_peak, proc_peak, baseline_overhead, threshold)
        mem["shared_device_delta_change_bytes"] = flag["delta_change_bytes"]
        mem["shared_device_suspected"] = flag["suspected"]
        mem["shared_device_suspected_delta_rule"] = flag["suspected_delta_rule"]
        mem["shared_device_suspected_absolute_delta"] = bool(
            flag["suspected_absolute_delta"])
        mem["shared_device_flag_rule"] = (
            "(card_wide_peak - process_fdinfo_peak) - baseline_fixed_overhead > "
            "threshold OR baseline_fixed_overhead > baseline_overhead_ceiling")
        if flag["baseline_suspect"]:
            mem["shared_device_suspect_reason"] = (
                "baseline_fixed_overhead exceeds baseline_overhead_ceiling")
        else:
            mem.pop("shared_device_suspect_reason", None)
        if flag["suspected"]:
            after_flags += 1
        if flag["delta_change_bytes"] is not None:
            delta_changes.append(flag["delta_change_bytes"])
        rechecked.append(cid)
    record = {
        "tool": TOOL,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "action": "rederive_shared_device_flag_relative_to_fixed_overhead",
        "input_file": str(input_path),
        "input_sha256_before": input_sha,
        "baseline_fixed_overhead_bytes": baseline_overhead,
        "baseline_fixed_overhead_ceiling_bytes": SHARED_DEVICE_BASELINE_OVERHEAD_CEILING_BYTES,
        "baseline_suspect": baseline_suspect,
        "baseline_source": baseline_source,
        "baseline_detail": baseline_detail,
        "threshold_bytes": threshold_default,
        "cells_rechecked": len(rechecked),
        "cells_unknown": unknown_cells,
        "cells_flagged_before": before_flags,
        "cells_flagged_after": after_flags,
        "delta_change_bytes_min": min(delta_changes) if delta_changes else None,
        "delta_change_bytes_max": max(delta_changes) if delta_changes else None,
        "note": ("absolute card-wide minus process delta includes fixed driver/runtime "
                 "overhead; the flag uses its change relative to baseline and also "
                 "flags a baseline above the baseline sanity ceiling (a foreign "
                 "process resident before the baseline is absorbed into it); cells "
                 "with unavailable peaks are marked unknown (None)"),
    }
    doc.setdefault("postprocessing", []).append(record)
    return doc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", nargs="+", required=True, type=Path)
    ap.add_argument("--baseline-overhead-bytes", type=int, default=None)
    ap.add_argument("--threshold-bytes", type=int, default=None)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args()
    loaded = []
    for path in args.input:
        p = path.resolve()
        doc = json.loads(p.read_text())
        before = sha256_file(p)
        updated = rederive_result(doc, p, before, args.baseline_overhead_bytes,
                                  args.threshold_bytes)
        loaded.append((p, updated))
    for p, updated in loaded:
        out = (args.out_dir / p.name).resolve() if args.out_dir else p
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(updated, ensure_ascii=False, indent=1) + "\n")
        tmp.replace(out)
        rec = updated["postprocessing"][-1]
        print(f"{p} -> {out}: baseline_overhead={rec['baseline_fixed_overhead_bytes']} "
              f"baseline_suspect={rec['baseline_suspect']} "
              f"flagged {rec['cells_flagged_before']} -> {rec['cells_flagged_after']} "
              f"unknown={rec['cells_unknown']} "
              f"delta_change=[{rec['delta_change_bytes_min']}, {rec['delta_change_bytes_max']}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
