#!/usr/bin/env python3
"""Parse TINTERO_SCORE_PROFILE=1 logs and rocprofv3 traces into a breakdown.

Attributes each SCORE request to:
  - host phases from SPROF lines (reset, prefix/suffix prefill, save, restore,
    logits download, backend sub-phases),
  - kernel dispatch time from rocprofv3 kernel_trace.csv,
  - memory copy time/bytes from memory_copy_trace.csv,
  - HIP synchronization calls from hip_api_trace.csv,
  - host gaps = request wall time minus the union of device activity intervals.

Usage:
  parse_hip_score_profile.py --out-dir OUT [--out-json report.json] [--out-md report.md]

It auto-discovers OUT/sprof-*/ (manifest.json + engine.log) and
OUT/rocprof-*/ (manifest.json + engine.log + rocprof/**/*.csv).
"""
from __future__ import annotations

import argparse
import csv
import json
import sqlite3
import statistics
from pathlib import Path
from typing import Any


def norm_key(key: str) -> str:
    return "".join(ch for ch in key.lower() if ch.isalnum())


def parse_sp_events(path: Path) -> list[dict[str, Any]]:
    events = []
    if not path.exists():
        return events
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not raw.startswith("SPROF "):
            continue
        tokens = raw.split()[1:]
        if not tokens:
            continue
        event: dict[str, Any] = {"event": tokens[0]}
        for token in tokens[1:]:
            if "=" not in token:
                continue
            key, value = token.split("=", 1)
            try:
                if "." in value:
                    event[key] = float(value)
                else:
                    event[key] = int(value)
            except ValueError:
                event[key] = value
        events.append(event)
    return events


def load_manifest(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def assign_requests(events: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[int, dict[str, Any]]:
    by_rid = {str(r["rid"]): r for r in manifest.get("requests", [])}
    reqs: dict[int, dict[str, Any]] = {}
    current_req = None
    in_request = False
    pending_cmd: list[dict[str, Any]] = []
    for ev in events:
        kind = ev["event"]
        if kind == "req_begin":
            current_req = int(ev["req"])
            rid = str(ev.get("rid", ""))
            meta = by_rid.get(rid, {})
            reqs[current_req] = {
                "req": current_req,
                "rid": rid,
                "meta": meta,
                "scenario": meta.get("scenario", "?"),
                "warmup": bool(meta.get("warmup", False)),
                "repeat": meta.get("repeat"),
                "snapshot": int(ev.get("snapshot", 0)),
                "prefix_tokens": int(ev.get("prefix_tokens", 0)),
                "rows": int(ev.get("rows", 0)),
                "start_us": float(ev.get("start_us", 0.0)),
                "end_us": None,
                "total_us": None,
                "phases": [],
                "subphases": [],
                "cmd_phases": [],
            }
            if pending_cmd:
                # capture_gen_state is logged before req_begin; attach buffered
                # leading cmd_phase events to the request they precede.
                reqs[current_req]["cmd_phases"].extend(pending_cmd)
                pending_cmd.clear()
            in_request = True
        elif kind == "req_end":
            req = int(ev["req"])
            if req in reqs:
                reqs[req]["end_us"] = float(ev.get("end_us", 0.0))
                reqs[req]["total_us"] = float(ev.get("total_us", 0.0))
                reqs[req]["path"] = ev.get("path")
            in_request = False
        elif kind == "phase":
            req = int(ev["req"])
            if req in reqs:
                reqs[req]["phases"].append(ev)
        elif kind in ("engine_phase", "gpu_phase", "gpu_chunk", "sycl_phase"):
            req = ev.get("req")
            if req is not None:
                req = int(req)
                if req in reqs:
                    reqs[req]["subphases"].append(ev)
        elif kind == "cmd_phase":
            if in_request and current_req is not None and current_req in reqs:
                reqs[current_req]["cmd_phases"].append(ev)
            elif ev.get("name") == "capture_gen_state":
                # Leading event for the next request (logged before req_begin).
                pending_cmd.append(ev)
            elif current_req is not None and current_req in reqs:
                # Trailing phases (run_score/restore_gen_state/emit_lines) are
                # logged after req_end and belong to the request that just ended.
                reqs[current_req]["cmd_phases"].append(ev)
            else:
                pending_cmd.append(ev)
    return reqs


def phase_sum(req: dict[str, Any], name: str, field: str = "total_us") -> float:
    return sum(float(p.get(field, 0.0)) for p in req["phases"] if p.get("name") == name)


def phase_host(req: dict[str, Any], name: str, field: str = "host_us") -> float:
    return sum(float(p.get(field, 0.0)) for p in req["phases"] if p.get("name") == name)


def subphase_sum(req: dict[str, Any], event: str, name: str, field: str) -> float:
    total = 0.0
    for ev in req["subphases"]:
        if ev["event"] == event and ev.get("name") == name:
            total += float(ev.get(field, 0.0))
    return total


def num(row: dict[str, str], *names: str) -> Any:
    wanted = {norm_key(n) for n in names}
    for key, value in row.items():
        if norm_key(key) in wanted:
            return value
    return None


def as_int(value: Any) -> int | None:
    if value is None or value == "":
        return None
    text = str(value).strip()
    try:
        return int(text)
    except ValueError:
        try:
            return int(float(text))
        except ValueError:
            return None


def as_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(str(value).strip())
    except ValueError:
        return None


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    try:
        with open(path, newline="", encoding="utf-8-sig", errors="replace") as fh:
            reader = csv.DictReader(fh)
            return [row for row in reader if row]
    except OSError:
        return []


def classify_roc_files(root: Path) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {"kernel": [], "copy": [], "hip_api": [], "marker": [], "stats": [], "rocpd": []}
    if not root.exists():
        return out
    out["rocpd"] = sorted(root.rglob("*.db"))
    for path in sorted(root.rglob("*.csv")):
        name = path.name.lower()
        if "stats" in name or "summary" in name:
            out["stats"].append(path)
        elif "kernel" in name and "trace" in name:
            out["kernel"].append(path)
        elif "memory_copy" in name or ("copy" in name and "trace" in name):
            out["copy"].append(path)
        elif "hip_api" in name or ("hip" in name and "trace" in name):
            out["hip_api"].append(path)
        elif "marker" in name or "roctx" in name:
            out["marker"].append(path)
    return out


def copy_direction(text: str) -> str:
    low = text.lower()
    if "h2d" in low or "host_to_device" in low or "host to device" in low:
        return "H2D"
    if "d2h" in low or "device_to_host" in low or "device to host" in low:
        return "D2H"
    if "d2d" in low or "device_to_device" in low or "device to device" in low:
        return "D2D"
    return "OTHER"


def load_rocprof_events(roc_dir: Path) -> dict[str, list[dict[str, Any]]]:
    files = classify_roc_files(roc_dir)
    kernels: list[dict[str, Any]] = []
    for path in files["kernel"]:
        for row in read_csv_rows(path):
            start = as_int(num(row, "Start_Timestamp", "start_timestamp", "Start"))
            end = as_int(num(row, "End_Timestamp", "end_timestamp", "End"))
            if start is None or end is None:
                continue
            dur = end - start
            name = num(row, "Kernel_Name", "Kernel Name", "Name") or "?"
            kernels.append({"name": str(name), "start": start, "end": end, "dur": dur,
                            "grid": num(row, "Grid_Size", "Grid Size"),
                            "wg": num(row, "Workgroup_Size", "Workgroup Size")})
    copies: list[dict[str, Any]] = []
    # rocprofv3 1.3.5 CSV omits copy size; the rocpd SQLite output retains bytes
    # and stream_id.  Prefer it when present.
    for db_path in files.get("rocpd", []):
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
            rows = conn.execute(
                "SELECT m.start, m.end, s.string, m.size, m.stream_id "
                "FROM rocpd_memory_copy m JOIN rocpd_string s "
                "ON s.id = m.name_id AND s.guid = m.guid ORDER BY m.start"
            ).fetchall()
            conn.close()
        except sqlite3.Error:
            continue
        for start, end, direction_text, size, stream_id in rows:
            direction = copy_direction(str(direction_text))
            copies.append({
                "name": str(direction_text), "kind": str(direction_text), "direction": direction,
                "start": int(start), "end": int(end), "dur": int(end) - int(start),
                "bytes": float(size) if size is not None else None,
                "stream": str(stream_id) if stream_id is not None else None,
            })
        if copies:
            break
    if not copies:
        for path in files["copy"]:
            for row in read_csv_rows(path):
                start = as_int(num(row, "Start_Timestamp", "start_timestamp", "Start"))
                end = as_int(num(row, "End_Timestamp", "end_timestamp", "End"))
                if start is None or end is None:
                    continue
                fn = str(num(row, "Function", "Name", "Operation", "Kind") or "?")
                kind = str(num(row, "Kind", "Direction", "Copy_Kind", "Operation") or fn)
                blob = " ".join(str(v) for v in row.values() if v).lower()
                direction = copy_direction(blob + " " + fn + " " + kind)
                copies.append({
                    "name": fn, "kind": kind, "direction": direction,
                    "start": start, "end": end, "dur": end - start,
                    "bytes": as_float(num(row, "Bytes", "bytes", "Size")),
                    "stream": str(num(row, "Stream_Id", "Stream Id") or ""),
                })
    hip_apis: list[dict[str, Any]] = []
    for path in files["hip_api"]:
        for row in read_csv_rows(path):
            start = as_int(num(row, "Start_Timestamp", "start_timestamp", "Start"))
            end = as_int(num(row, "End_Timestamp", "end_timestamp", "End"))
            if start is None or end is None:
                continue
            fn = str(num(row, "Function", "Name", "API") or "?")
            hip_apis.append({"name": fn, "start": start, "end": end, "dur": end - start})
    markers: list[dict[str, Any]] = []
    for path in files["marker"]:
        for row in read_csv_rows(path):
            start = as_int(num(row, "Start_Timestamp", "start_timestamp", "Start"))
            end = as_int(num(row, "End_Timestamp", "end_timestamp", "End"))
            if start is None or end is None:
                continue
            fn = str(num(row, "Function", "Name", "Marker", "Region") or "?")
            clean = fn.split("@", 1)[0].split("#", 1)[0]
            markers.append({"name": clean, "raw_name": fn, "start": start, "end": end, "dur": end - start})
    return {"kernels": kernels, "copies": copies, "hip_apis": hip_apis, "markers": markers,
            "marker_files": [str(p) for p in files["marker"]],
            "stats_files": [str(p) for p in files["stats"]]}


def union_ns(intervals: list[tuple[int, int]], lo: int, hi: int) -> int:
    clipped = []
    for start, end in intervals:
        s = max(start, lo)
        e = min(end, hi)
        if e > s:
            clipped.append((s, e))
    if not clipped:
        return 0
    clipped.sort()
    total = 0
    cur_s, cur_e = clipped[0]
    for start, end in clipped[1:]:
        if start <= cur_e:
            cur_e = max(cur_e, end)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = start, end
    total += cur_e - cur_s
    return total


def drop_unfinished(reqs: dict[int, dict[str, Any]]) -> tuple[dict[int, dict[str, Any]], int]:
    finished = {req_id: req for req_id, req in reqs.items() if req.get("end_us") is not None}
    return finished, len(reqs) - len(finished)


def analyze_rocprof_run(events: list[dict[str, Any]], manifest: dict[str, Any],
                        roc_dir: Path) -> dict[str, Any]:
    reqs, unfinished_dropped = drop_unfinished(assign_requests(events, manifest))
    roc = load_rocprof_events(roc_dir)
    kernel_intervals = [(k["start"], k["end"]) for k in roc["kernels"]]
    copy_intervals = [(c["start"], c["end"]) for c in roc["copies"]]
    sync_calls = [h for h in roc["hip_apis"] if "synchronize" in h["name"].lower()]
    score_markers = sorted((m for m in roc["markers"] if m["name"] == "score_request"),
                           key=lambda m: m["start"])
    window_source = "sprof"
    ordered = sorted(reqs.values(), key=lambda r: r["req"])
    if len(score_markers) == len(ordered) and ordered:
        window_source = "roctx_markers"
        for req, marker in zip(ordered, score_markers):
            req["window_start"] = marker["start"]
            req["window_end"] = marker["end"]
            req["marker_wall_us"] = marker["dur"] / 1000.0
    for req in reqs.values():
        if "window_start" not in req:
            req["window_start"] = int(float(req.get("start_us", 0.0)) * 1000)
            req["window_end"] = int(float(req.get("end_us", 0.0)) * 1000)

    matched = 0
    for req in reqs.values():
        lo, hi = req["window_start"], req["window_end"]
        if hi <= lo:
            continue
        if any(k["end"] > lo and k["start"] < hi for k in roc["kernels"]):
            matched += 1

    for req in reqs.values():
        lo, hi = req["window_start"], req["window_end"]
        if hi <= lo:
            req["roc"] = {"wall_us": 0.0, "kernel_sum_us": 0.0, "copy_sum_us": 0.0,
                          "device_union_us": 0.0, "host_gap_us": 0.0, "sync_api_us": 0.0,
                          "top_kernels": [], "marker_phases": []}
            continue
        wall_us = (hi - lo) / 1000.0
        req_kernels = [k for k in roc["kernels"] if k["end"] > lo and k["start"] < hi]
        req_copies = [c for c in roc["copies"] if c["end"] > lo and c["start"] < hi]
        req_syncs = [h for h in sync_calls if h["end"] > lo and h["start"] < hi]
        k_dur = sum(min(k["end"], hi) - max(k["start"], lo) for k in req_kernels) / 1000.0
        c_dur = sum(min(c["end"], hi) - max(c["start"], lo) for c in req_copies) / 1000.0
        k_union = union_ns(kernel_intervals, lo, hi) / 1000.0
        c_union = union_ns(copy_intervals, lo, hi) / 1000.0
        device_union = union_ns(kernel_intervals + copy_intervals, lo, hi) / 1000.0
        sync_api = sum(min(h["end"], hi) - max(h["start"], lo) for h in req_syncs) / 1000.0
        by_kernel: dict[str, float] = {}
        for k in req_kernels:
            d = (min(k["end"], hi) - max(k["start"], lo)) / 1000.0
            by_kernel[k["name"]] = by_kernel.get(k["name"], 0.0) + d
        by_dir: dict[str, float] = {}
        by_dir_bytes: dict[str, float] = {}
        for c in req_copies:
            d = (min(c["end"], hi) - max(c["start"], lo)) / 1000.0
            by_dir[c["direction"]] = by_dir.get(c["direction"], 0.0) + d
            if c["bytes"]:
                by_dir_bytes[c["direction"]] = by_dir_bytes.get(c["direction"], 0.0) + c["bytes"]
        marker_phases = []
        for m in roc["markers"]:
            if m["name"] == "score_request" or m["end"] <= lo or m["start"] >= hi:
                continue
            mlo, mhi = max(lo, m["start"]), min(hi, m["end"])
            m_kern = [k for k in roc["kernels"] if k["end"] > mlo and k["start"] < mhi]
            m_copy = [c for c in roc["copies"] if c["end"] > mlo and c["start"] < mhi]
            m_sync = [h for h in sync_calls if h["end"] > mlo and h["start"] < mhi]
            m_dur = (mhi - mlo) / 1000.0
            m_kern_us = sum(min(k["end"], mhi) - max(k["start"], mlo) for k in m_kern) / 1000.0
            m_copy_us = sum(min(c["end"], mhi) - max(c["start"], mlo) for c in m_copy) / 1000.0
            m_dev = union_ns(kernel_intervals + copy_intervals, mlo, mhi) / 1000.0
            m_sync_us = sum(min(h["end"], mhi) - max(h["start"], mlo) for h in m_sync) / 1000.0
            m_by_kernel: dict[str, float] = {}
            for k in m_kern:
                d = (min(k["end"], mhi) - max(k["start"], mlo)) / 1000.0
                m_by_kernel[k["name"]] = m_by_kernel.get(k["name"], 0.0) + d
            copy_groups: dict[tuple[str, float | None, str], dict[str, float]] = {}
            for c in m_copy:
                key = (str(c.get("direction") or "?"), c.get("bytes"), str(c.get("stream") or ""))
                slot = copy_groups.setdefault(key, {"count": 0.0, "us": 0.0})
                slot["count"] += 1
                slot["us"] += (min(c["end"], mhi) - max(c["start"], mlo)) / 1000.0
            marker_phases.append({
                "name": m["name"], "start_us": m["start"] / 1000.0, "end_us": m["end"] / 1000.0,
                "total_us": m_dur, "kernel_us": m_kern_us, "copy_us": m_copy_us,
                "device_us": m_dev, "host_gap_us": max(0.0, m_dur - m_dev),
                "sync_api_us": m_sync_us,
                "copy_bytes": sum(c["bytes"] or 0.0 for c in m_copy),
                "copy_count": len(m_copy),
                "streams": sorted({str(c.get("stream")) for c in m_copy if c.get("stream")}),
                "top_kernels": sorted(m_by_kernel.items(), key=lambda kv: -kv[1])[:8],
                "copy_groups": [
                    {"direction": d, "bytes": b, "stream": st, "count": v["count"], "us": v["us"]}
                    for (d, b, st), v in sorted(copy_groups.items(), key=lambda kv: -kv[1]["us"])
                ],
            })
        req["roc"] = {
            "wall_us": wall_us,
            "kernel_sum_us": k_dur,
            "kernel_union_us": k_union,
            "copy_sum_us": c_dur,
            "copy_union_us": c_union,
            "device_union_us": device_union,
            "host_gap_us": max(0.0, wall_us - device_union),
            "sync_api_us": sync_api,
            "kernel_count": len(req_kernels),
            "copy_count": len(req_copies),
            "copy_bytes": sum(c["bytes"] or 0.0 for c in req_copies),
            "copy_by_direction_us": by_dir,
            "copy_by_direction_bytes": by_dir_bytes,
            "copy_streams": sorted({str(c.get("stream")) for c in req_copies if c.get("stream")}),
            "top_kernels": sorted(by_kernel.items(), key=lambda kv: -kv[1])[:12],
            "marker_phases": marker_phases,
        }
    total_wall_us = sum((req["roc"].get("wall_us") or 0.0) for req in reqs.values())
    # Add SPROF-based breakdowns to each request.
    for req in reqs.values():
        by_name: dict[str, dict[str, float]] = {}
        for p in req["phases"]:
            name = p.get("name", "?")
            slot = by_name.setdefault(name, {"count": 0.0, "host_us": 0.0, "sync_us": 0.0,
                                             "total_us": 0.0, "tokens": 0.0})
            slot["count"] += 1
            slot["host_us"] += float(p.get("host_us", 0.0))
            slot["sync_us"] += float(p.get("sync_us", 0.0))
            slot["total_us"] += float(p.get("total_us", 0.0))
            slot["tokens"] += float(p.get("tokens", 0.0))
        req["phase_totals"] = by_name
        req["sprof"] = {
            "total_us": req.get("total_us") or 0.0,
            "reset_us": phase_sum(req, "reset"),
            "prefill_prefix_us": phase_sum(req, "prefill_prefix_chunk"),
            "prefill_suffix_us": phase_sum(req, "prefill_suffix_chunk"),
            "prefill_row_us": phase_sum(req, "prefill_row_chunk"),
            "save_state_us": phase_sum(req, "save_state"),
            "restore_state_us": phase_sum(req, "restore_state"),
            "sync_us": sum(float(p.get("sync_us", 0.0)) for p in req["phases"]),
            "host_us": sum(float(p.get("host_us", 0.0)) for p in req["phases"]),
            "gpu_logits_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                 if s["event"] == "gpu_phase" and s.get("name") == "logits_download"),
            "gpu_chunk_us": sum(float(s.get("total_us", 0.0)) for s in req["subphases"]
                                if s["event"] == "gpu_chunk"),
            "sycl_prefill_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                   if s["event"] == "sycl_phase" and s.get("name") == "prefill_batch"),
            "sycl_logits_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                  if s["event"] == "sycl_phase" and s.get("name") == "logits_step"),
        }
    return {
        "requests": list(reqs.values()),
        "unfinished_requests_dropped": unfinished_dropped,
        "matched_kernel_requests": matched,
        "window_source": window_source,
        "total_wall_us": total_wall_us,
        "rocprof_counts": {"kernels": len(roc["kernels"]), "copies": len(roc["copies"]),
                           "hip_apis": len(roc["hip_apis"]), "markers": len(roc["markers"])},
    }

def analyze_sprof_run(events: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    reqs, unfinished_dropped = drop_unfinished(assign_requests(events, manifest))
    for req in reqs.values():
        by_name: dict[str, dict[str, float]] = {}
        for p in req["phases"]:
            name = p.get("name", "?")
            slot = by_name.setdefault(name, {"count": 0.0, "host_us": 0.0, "sync_us": 0.0,
                                             "total_us": 0.0, "tokens": 0.0})
            slot["count"] += 1
            slot["host_us"] += float(p.get("host_us", 0.0))
            slot["sync_us"] += float(p.get("sync_us", 0.0))
            slot["total_us"] += float(p.get("total_us", 0.0))
            slot["tokens"] += float(p.get("tokens", 0.0))
        req["phase_totals"] = by_name
        req["sprof"] = {
            "total_us": req.get("total_us") or 0.0,
            "reset_us": phase_sum(req, "reset"),
            "prefill_prefix_us": phase_sum(req, "prefill_prefix_chunk"),
            "prefill_suffix_us": phase_sum(req, "prefill_suffix_chunk"),
            "prefill_row_us": phase_sum(req, "prefill_row_chunk"),
            "save_state_us": phase_sum(req, "save_state"),
            "restore_state_us": phase_sum(req, "restore_state"),
            "sync_us": sum(float(p.get("sync_us", 0.0)) for p in req["phases"]),
            "host_us": sum(float(p.get("host_us", 0.0)) for p in req["phases"]),
            "gpu_logits_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                 if s["event"] == "gpu_phase" and s.get("name") == "logits_download"),
            "gpu_chunk_us": sum(float(s.get("total_us", 0.0)) for s in req["subphases"]
                                if s["event"] == "gpu_chunk"),
            "sycl_prefill_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                   if s["event"] == "sycl_phase" and s.get("name") == "prefill_batch"),
            "sycl_logits_us": sum(float(s.get("us", 0.0)) for s in req["subphases"]
                                  if s["event"] == "sycl_phase" and s.get("name") == "logits_step"),
        }
    return {"requests": list(reqs.values()),
            "unfinished_requests_dropped": unfinished_dropped}


def aggregate_marker_phases(req: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Sum each named marker phase over all invocations within one request."""
    by_phase: dict[str, dict[str, Any]] = {}
    for ph in (req.get("roc", {}).get("marker_phases") or []):
        name = ph["name"]
        slot = by_phase.setdefault(name, {
            "total_us": 0.0, "kernel_us": 0.0, "copy_us": 0.0, "copy_bytes": 0.0,
            "device_us": 0.0, "host_gap_us": 0.0, "sync_api_us": 0.0, "streams": set(),
        })
        for key in ("total_us", "kernel_us", "copy_us", "copy_bytes",
                    "device_us", "host_gap_us", "sync_api_us"):
            slot[key] += float(ph.get(key, 0.0))
        slot["streams"].update(ph.get("streams") or [])
    return by_phase


def med(values: list[float]) -> float | None:
    vals = [v for v in values if isinstance(v, (int, float))]
    return statistics.median(vals) if vals else None


def group_timed(requests: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    groups: dict[str, list[dict[str, Any]]] = {}
    all_groups: dict[str, list[dict[str, Any]]] = {}
    for req in requests:
        if req.get("total_us") is None and req.get("end_us") is None:
            continue
        all_groups.setdefault(req["scenario"], []).append(req)
        if req.get("warmup") or req.get("end_us") is None:
            continue
        groups.setdefault(req["scenario"], []).append(req)
    # Partial/aborted runs may contain only warm-up requests; keep them visible
    # in the summary (the per-request table labels warm-up).
    for scenario, reqs in all_groups.items():
        if scenario not in groups:
            groups[scenario] = reqs
    return groups


def fmt_ms(us: float | None) -> str:
    return "n/a" if us is None else f"{us / 1000.0:.2f}"


def fnum_ms(us: float | None) -> str:
    return "n/a" if us is None else f"{us:.1f}"


def fnum(value: float | None, digits: int = 2) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def summarize_groups(groups: dict[str, list[dict[str, Any]]], fields: list[str]) -> dict[str, dict[str, float | None]]:
    out = {}
    for scenario, reqs in groups.items():
        slots: dict[str, float | None] = {}
        for field in fields:
            vals = []
            for req in reqs:
                cur: Any = req
                for part in field.split("."):
                    if isinstance(cur, dict):
                        cur = cur.get(part)
                    else:
                        cur = None
                        break
                if isinstance(cur, (int, float)):
                    vals.append(float(cur))
            slots[field] = med(vals)
        out[scenario] = slots
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, default=None)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--title", default="HIP SCORE profile report",
                    help="Markdown report title (default: HIP SCORE profile report)")
    ap.add_argument("--mode", default=None,
                    help="Override per-run mode label (default: snapshot=on/off from manifest; "
                         "for SYCL use e.g. 'recompute, backend=sycl')")
    ap.add_argument("--run", action="append", default=[],
                    help="optional LABEL:LEAF_DIR[:ROCPROF_SUBDIR] instead of auto-discovery")
    args = ap.parse_args()

    run_specs: list[tuple[str, Path, Path | None]] = []
    if args.run:
        for spec in args.run:
            parts = spec.split(":")
            if len(parts) < 2:
                raise SystemExit(f"bad --run spec: {spec}")
            leaf = Path(parts[1])
            roc = leaf / parts[2] if len(parts) > 2 else None
            run_specs.append((parts[0], leaf, roc))
    else:
        for child in sorted(args.out_dir.iterdir()):
            if not child.is_dir():
                continue
            manifest = child / "manifest.json"
            log = child / "engine.log"
            if not (manifest.exists() and log.exists()):
                continue
            roc = child / "rocprof" if child.name.startswith("rocprof") else None
            if roc is not None and not roc.exists():
                roc = None
            run_specs.append((child.name, child, roc))

    report: dict[str, Any] = {"title": args.title, "mode": args.mode, "runs": {}, "summary": {}}
    md_lines = [f"# {args.title}", ""]
    for label, leaf, roc_dir in run_specs:
        manifest = load_manifest(leaf / "manifest.json")
        events = parse_sp_events(leaf / "engine.log")
        if roc_dir is not None:
            analyzed = analyze_rocprof_run(events, manifest, roc_dir)
            kind = "rocprof"
        else:
            analyzed = analyze_sprof_run(events, manifest)
            kind = "sprof"
        requests = analyzed["requests"]
        report["runs"][label] = {
            "kind": kind,
            "snapshot": manifest.get("snapshot"),
            "unfinished_requests_dropped": analyzed.get("unfinished_requests_dropped", 0),
            "matched_kernel_requests": analyzed.get("matched_kernel_requests"),
            "window_source": analyzed.get("window_source"),
            "rocprof_counts": analyzed.get("rocprof_counts"),
            "requests": requests,
        }
        groups = group_timed(requests)
        if kind == "rocprof":
            fields = [
                "sprof.total_us", "sprof.reset_us", "sprof.prefill_prefix_us",
                "sprof.prefill_suffix_us", "sprof.save_state_us", "sprof.restore_state_us",
                "sprof.sync_us", "roc.wall_us", "roc.kernel_sum_us", "roc.kernel_union_us",
                "roc.copy_sum_us", "roc.copy_union_us", "roc.device_union_us",
                "roc.host_gap_us", "roc.sync_api_us", "roc.copy_bytes",
            ]
            summary = summarize_groups(groups, fields)
        else:
            fields = [
                "sprof.total_us", "sprof.reset_us", "sprof.prefill_prefix_us",
                "sprof.prefill_suffix_us", "sprof.prefill_row_us", "sprof.save_state_us",
                "sprof.restore_state_us", "sprof.host_us", "sprof.sync_us",
                "sprof.gpu_logits_us", "sprof.gpu_chunk_us", "sprof.sycl_prefill_us",
                "sprof.sycl_logits_us",
            ]
            summary = summarize_groups(groups, fields)
        report["summary"][label] = summary
        run_mode = args.mode if args.mode is not None else (
            f"snapshot={'on' if manifest.get('snapshot') else 'off'}")
        md_lines += [f"## {label} ({kind}, {run_mode})", "",
                     f"- unfinished requests dropped: {analyzed.get('unfinished_requests_dropped', 0)}", ""]
        if kind == "rocprof":
            md_lines += [
                f"- rocprof records: {analyzed.get('rocprof_counts')}; requests with matched kernels: "
                f"{analyzed.get('matched_kernel_requests')}",
                "",
                "| scenario | wall ms | kernel ms | copy ms | device union ms | host gap ms | sync API ms |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for scenario, row in summary.items():
                md_lines.append(
                    f"| {scenario} | {fmt_ms(row.get('roc.wall_us'))} | {fmt_ms(row.get('roc.kernel_sum_us'))} | "
                    f"{fmt_ms(row.get('roc.copy_sum_us'))} | {fmt_ms(row.get('roc.device_union_us'))} | "
                    f"{fmt_ms(row.get('roc.host_gap_us'))} | {fmt_ms(row.get('roc.sync_api_us'))} |")
            md_lines += [
                "",
                "| scenario | SPROF total | reset | prefix prefill | save | restore | suffix prefill | sync |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for scenario, row in summary.items():
                md_lines.append(
                    f"| {scenario} | {fmt_ms(row.get('sprof.total_us'))} | {fmt_ms(row.get('sprof.reset_us'))} | "
                    f"{fmt_ms(row.get('sprof.prefill_prefix_us'))} | {fmt_ms(row.get('sprof.save_state_us'))} | "
                    f"{fmt_ms(row.get('sprof.restore_state_us'))} | {fmt_ms(row.get('sprof.prefill_suffix_us'))} | "
                    f"{fmt_ms(row.get('sprof.sync_us'))} |")
            # marker-phase attribution (from timed requests)
            md_lines += ["", "### rocprof marker-phase attribution (median ms per request)", "",
                         "| scenario | phase | marker total | kernel | copy | copy MB | device union | host gap | sync API | streams |",
                         "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
            for scenario, reqs in groups.items():
                by_phase: dict[str, list[dict[str, Any]]] = {}
                for req in reqs:
                    for name, aggregated in aggregate_marker_phases(req).items():
                        by_phase.setdefault(name, []).append(aggregated)
                for name, entries in sorted(by_phase.items()):
                    def pmed(key: str) -> float | None:
                        return med([float(e.get(key, 0.0)) for e in entries])
                    streams = sorted({s for e in entries for s in e["streams"]})
                    md_lines.append(
                        f"| {scenario} | {name} | {fmt_ms(pmed('total_us'))} | {fmt_ms(pmed('kernel_us'))} | "
                        f"{fmt_ms(pmed('copy_us'))} | {fnum(pmed('copy_bytes') / (1024.0 * 1024.0), 2)} | "
                        f"{fmt_ms(pmed('device_us'))} | "
                        f"{fmt_ms(pmed('host_gap_us'))} | {fmt_ms(pmed('sync_api_us'))} | "
                        f"{','.join(streams) or '—'} |")
            md_lines += ["", "### Top kernels inside marker phases (timed requests, median ms per request)", ""]
            for scenario, reqs in groups.items():
                by_name: dict[str, list[float]] = {}
                for req in reqs:
                    req_totals: dict[str, float] = {}
                    for ph in (req.get("roc", {}).get("marker_phases") or []):
                        for kname, kus in (ph.get("top_kernels") or []):
                            key = f"{ph['name']} / {kname}"
                            req_totals[key] = req_totals.get(key, 0.0) + float(kus)
                    for key, total in req_totals.items():
                        by_name.setdefault(key, []).append(total)
                top = sorted(((med(v) or 0.0, k) for k, v in by_name.items()), reverse=True)[:12]
                md_lines.append(f"- **{scenario}**: " + ", ".join(
                    f"`{k}` {v / 1000.0:.2f} ms" for v, k in top))
            # per-scenario top kernels and copy directions (from timed requests)
            md_lines += ["", "### Top kernels (timed requests, median total us per request)", ""]
            for scenario, reqs in groups.items():
                totals: dict[str, list[float]] = {}
                for req in reqs:
                    for name, us in (req.get("roc", {}).get("top_kernels") or []):
                        totals.setdefault(name, []).append(us)
                top = sorted(((med(v) or 0.0, k) for k, v in totals.items()), reverse=True)[:8]
                md_lines.append(f"- **{scenario}**: " + ", ".join(
                    f"`{k}` {v / 1000.0:.2f} ms" for v, k in top))
                dirs: dict[str, list[float]] = {}
                for req in reqs:
                    for d, us in (req.get("roc", {}).get("copy_by_direction_us") or {}).items():
                        dirs.setdefault(d, []).append(us)
                md_lines.append("  - copy directions: " + (", ".join(
                    f"{d} {((med(v) or 0.0) / 1000.0):.2f} ms" for d, v in sorted(dirs.items())) or "none"))
        else:
            md_lines += [
                "| scenario | total ms | reset | prefix prefill | suffix prefill | row prefill | save | restore | sync | logits |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for scenario, row in summary.items():
                logits = row.get("sprof.gpu_logits_us") or row.get("sprof.sycl_logits_us")
                md_lines.append(
                    f"| {scenario} | {fmt_ms(row.get('sprof.total_us'))} | {fmt_ms(row.get('sprof.reset_us'))} | "
                    f"{fmt_ms(row.get('sprof.prefill_prefix_us'))} | {fmt_ms(row.get('sprof.prefill_suffix_us'))} | "
                    f"{fmt_ms(row.get('sprof.prefill_row_us'))} | {fmt_ms(row.get('sprof.save_state_us'))} | "
                    f"{fmt_ms(row.get('sprof.restore_state_us'))} | {fmt_ms(row.get('sprof.sync_us'))} | "
                    f"{fmt_ms(logits)} |")
            md_lines += ["", "### Backend sub-phases (median per request)", "",
                         "| scenario | sub-phase | calls | median ms |", "| --- | --- | ---: | ---: |"]
            for scenario, reqs in groups.items():
                sums: dict[tuple[str, str], list[float]] = {}
                counts: dict[tuple[str, str], list[float]] = {}
                for req in reqs:
                    req_sums: dict[tuple[str, str], float] = {}
                    req_counts: dict[tuple[str, str], int] = {}
                    for sub in req.get("subphases") or []:
                        key = (sub.get("event", "?"), sub.get("name", sub.get("path", "?")))
                        if sub["event"] == "sycl_phase":
                            metric = float(sub.get("us", 0.0))
                        elif sub["event"] == "gpu_chunk":
                            metric = float(sub.get("total_us", 0.0))
                        elif sub["event"] == "gpu_phase":
                            metric = float(sub.get("total_us", sub.get("us", 0.0)))
                        else:
                            metric = float(sub.get("host_us", sub.get("us", 0.0)))
                        req_sums[key] = req_sums.get(key, 0.0) + metric
                        req_counts[key] = req_counts.get(key, 0) + 1
                    for key, total in req_sums.items():
                        sums.setdefault(key, []).append(total)
                        counts.setdefault(key, []).append(float(req_counts[key]))
                for (event, name), vals in sorted(sums.items()):
                    calls = med(counts.get((event, name), [])) or 0.0
                    md_lines.append(
                        f"| {scenario} | {event}/{name} | {calls:.0f} | "
                        f"{fmt_ms(med(vals))} |")
        md_lines += ["", f"### Per-request detail ({label})", ""]
        md_lines.append("| rid | scenario | warmup | total ms | wall ms | phase breakdown |")
        md_lines.append("| --- | --- | :---: | ---: | ---: | --- |")
        for req in requests:
            sp = req.get("sprof", {})
            roc = req.get("roc", {})
            parts = []
            for name, vals in (req.get("phase_totals") or {}).items():
                parts.append(f"{name}:{vals['total_us'] / 1000.0:.2f}")
            md_lines.append(
                f"| {req['rid']} | {req['scenario']} | {'yes' if req['warmup'] else 'no'} | "
                f"{(sp.get('total_us') or 0.0) / 1000.0:.2f} | "
                f"{((roc.get('wall_us') or 0.0) / 1000.0):.2f} | {' '.join(parts)} |")
        md_lines.append("")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text("\n".join(md_lines) + "\n")
    print("\n".join(md_lines[:120]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
