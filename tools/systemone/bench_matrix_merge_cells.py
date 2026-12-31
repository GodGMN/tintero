#!/usr/bin/env python3
"""Replace selected cells in an existing bench_matrix.py result JSON with rerun cells.

Keeps a backup of the original JSON when ``--backup`` is given, records the
old cell summary in each replaced cell under ``cell_provenance`` and appends a
top-level ``postprocessing`` record.  No benchmark values are computed here;
cells come verbatim from the rerun JSON.

Usage:
  python tools/systemone/bench_matrix_merge_cells.py \
      --base results/hip-d1.json --rerun results/hip-d1-rerun.json \
      --cells ctx1024_q16_noul-choice-score,ctx1024_q17_noul-choice-score \
      --reason "contended cells rerun cleanly" \
      --backup results/hip-d1.pre-rerun.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--rerun", required=True, type=Path)
    ap.add_argument("--cells", required=True,
                    help="comma-separated cell ids to replace with the rerun cells")
    ap.add_argument("--reason", required=True)
    ap.add_argument("--backup", type=Path, default=None,
                    help="copy the original base file here before overwriting")
    ap.add_argument("--out", type=Path, default=None,
                    help="output path (default: overwrite --base)")
    args = ap.parse_args()

    base_path = args.base.resolve()
    rerun_path = args.rerun.resolve()
    out_path = args.out.resolve() if args.out else base_path
    wanted = [x.strip() for x in args.cells.split(",") if x.strip()]
    if not wanted:
        raise SystemExit("--cells must name at least one cell")
    base_sha = sha256_file(base_path)
    rerun_sha = sha256_file(rerun_path)
    base_doc = json.loads(base_path.read_text())
    rerun_doc = json.loads(rerun_path.read_text())
    rerun_cells = rerun_doc.get("cells") or {}
    missing = [cid for cid in wanted if cid not in rerun_cells]
    if missing:
        raise SystemExit(f"rerun JSON lacks requested cell(s): {missing}")
    if args.backup:
        backup_path = args.backup.resolve()
        backup_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base_path, backup_path)
    else:
        backup_path = None
    replaced = []
    for cid in wanted:
        old = (base_doc.get("cells") or {}).get(cid)
        if old is None:
            raise SystemExit(f"base JSON has no cell {cid!r}")
        old_summary = {
            "latency_ms": old.get("latency_ms"),
            "engine_timings_ms": old.get("engine_timings_ms"),
            "memory": old.get("memory"),
            "energy": old.get("energy"),
        }
        new_cell = json.loads(json.dumps(rerun_cells[cid]))
        new_cell["cell_provenance"] = {
            "action": "replaced_from_rerun",
            "base_file": str(base_path),
            "base_sha256_before": base_sha,
            "backup_file": str(backup_path) if backup_path else None,
            "rerun_file": str(rerun_path),
            "rerun_sha256": rerun_sha,
            "rerun_repo": rerun_doc.get("repo"),
            "rerun_engine_sha256": rerun_doc.get("engine_sha256"),
            "rerun_parameters": rerun_doc.get("parameters"),
            "rerun_idle_baselines": rerun_doc.get("idle_baselines"),
            "reason": args.reason,
            "old_cell_summary": old_summary,
        }
        base_doc["cells"][cid] = new_cell
        replaced.append(cid)
    base_doc.setdefault("postprocessing", []).append({
        "tool": "tools/systemone/bench_matrix_merge_cells.py",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "action": "replace_cells_with_rerun",
        "base_file": str(base_path),
        "base_sha256_before": base_sha,
        "backup_file": str(backup_path) if backup_path else None,
        "rerun_file": str(rerun_path),
        "rerun_sha256": rerun_sha,
        "cells_replaced": replaced,
        "reason": args.reason,
    })
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    tmp.write_text(json.dumps(base_doc, ensure_ascii=False, indent=1) + "\n")
    tmp.replace(out_path)
    print(f"replaced {len(replaced)} cell(s) in {out_path} from {rerun_path}: {replaced}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
