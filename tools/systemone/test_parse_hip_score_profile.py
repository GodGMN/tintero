#!/usr/bin/env python3
"""Unit tests for parse_hip_score_profile.py request/event assignment."""
from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import parse_hip_score_profile as P


def write_run(
    root: Path,
    *,
    name: str,
    log_lines: list[str],
    manifest_requests: list[dict],
    markers: list[tuple[int, int, str]] | None = None,
    kernels: list[tuple[int, int, str]] | None = None,
    copies: list[tuple[int, int, str, int, str]] | None = None,
) -> None:
    leaf = root / name
    leaf.mkdir(parents=True)
    (leaf / "manifest.json").write_text(
        json.dumps({"requests": manifest_requests}), encoding="utf-8")
    (leaf / "engine.log").write_text("\n".join(log_lines) + "\n", encoding="utf-8")
    if markers is None and kernels is None and copies is None:
        return
    roc = leaf / "rocprof"
    roc.mkdir()
    if markers is not None:
        with open(roc / "marker_trace.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["Start_Timestamp", "End_Timestamp", "Function"])
            writer.writeheader()
            for start, end, name_ in markers:
                writer.writerow({"Start_Timestamp": start, "End_Timestamp": end, "Function": name_})
    if kernels is not None:
        with open(roc / "kernel_trace.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=["Start_Timestamp", "End_Timestamp", "Kernel_Name"])
            writer.writeheader()
            for start, end, name_ in kernels:
                writer.writerow({"Start_Timestamp": start, "End_Timestamp": end, "Kernel_Name": name_})
    if copies is not None:
        with open(roc / "memory_copy_trace.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(
                fh, fieldnames=["Start_Timestamp", "End_Timestamp", "Operation", "Bytes", "Stream_Id"])
            writer.writeheader()
            for start, end, operation, size, stream in copies:
                writer.writerow({
                    "Start_Timestamp": start, "End_Timestamp": end, "Operation": operation,
                    "Bytes": size, "Stream_Id": stream,
                })


def run_report(root: Path) -> tuple[int, dict, str]:
    out_json = root / "report.json"
    out_md = root / "report.md"
    argv = [
        "parse_hip_score_profile.py", "--out-dir", str(root),
        "--out-json", str(out_json), "--out-md", str(out_md),
    ]
    with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()):
        rc = P.main()
    return rc, json.loads(out_json.read_text(encoding="utf-8")), out_md.read_text(encoding="utf-8")


class AssignRequestsTest(unittest.TestCase):
    def test_capture_gen_state_attaches_to_following_request(self):
        log = "\n".join([
            "SPROF cmd_phase name=capture_gen_state ok=1 us=10.0",
            "SPROF req_begin req=1 rid=1 rows=1 prefix_tokens=2 snapshot=1 start_us=100.0",
            "SPROF phase req=1 name=reset status=ok host_us=1.0 sync_us=0.5 total_us=1.5 tokens=0 logits=0 start_us=110.0 end_us=111.5",
            "SPROF req_end req=1 path=snapshot total_us=20.0 start_us=100.0 end_us=120.0",
            "SPROF cmd_phase name=run_score us=10.0",
            "SPROF cmd_phase name=restore_gen_state ok=1 us=2.0",
            "SPROF cmd_phase name=emit_lines us=1.0",
            "SPROF cmd_phase name=capture_gen_state ok=1 us=11.0",
            "SPROF req_begin req=2 rid=2 rows=1 prefix_tokens=2 snapshot=1 start_us=200.0",
            "SPROF phase req=2 name=reset status=ok host_us=1.0 sync_us=0.5 total_us=1.5 tokens=0 logits=0 start_us=210.0 end_us=211.5",
            "SPROF req_end req=2 path=error total_us=5.0 start_us=200.0 end_us=205.0",
            "SPROF cmd_phase name=run_score us=4.0",
        ]) + "\n"
        manifest = {"requests": [
            {"rid": "1", "scenario": "short_state_1q", "warmup": False, "repeat": 0},
            {"rid": "2", "scenario": "short_state_1q", "warmup": False, "repeat": 1},
        ]}
        with tempfile.TemporaryDirectory(prefix="profile-parse-") as td:
            path = Path(td) / "engine.log"
            path.write_text(log, encoding="utf-8")
            reqs = P.assign_requests(P.parse_sp_events(path), manifest)

        self.assertEqual([c["name"] for c in reqs[1]["cmd_phases"]],
                         ["capture_gen_state", "run_score", "restore_gen_state", "emit_lines"])
        self.assertEqual([c["name"] for c in reqs[2]["cmd_phases"]],
                         ["capture_gen_state", "run_score"])
        self.assertEqual(reqs[1]["path"], "snapshot")
        self.assertEqual(reqs[2]["path"], "error")
        self.assertEqual(len(reqs[1]["phases"]), 1)
        self.assertEqual(len(reqs[2]["phases"]), 1)


class MarkerPhaseAggregationTest(unittest.TestCase):
    def test_repeated_marker_phases_are_summed_per_request_before_median(self):
        log = [
            "SPROF req_begin req=1 rid=1 rows=8 prefix_tokens=8 snapshot=0 start_us=0.0",
            "SPROF req_end req=1 path=recompute total_us=1000.0 start_us=0.0 end_us=1000.0",
            "SPROF req_begin req=2 rid=2 rows=8 prefix_tokens=8 snapshot=0 start_us=2000.0",
            "SPROF req_end req=2 path=recompute total_us=1000.0 start_us=2000.0 end_us=3000.0",
        ]
        manifest = [
            {"rid": "1", "scenario": "multi", "warmup": False, "repeat": 0},
            {"rid": "2", "scenario": "multi", "warmup": False, "repeat": 1},
        ]
        markers = [
            (1_000, 101_000, "prefill_suffix_chunk"),
            (200_000, 300_000, "prefill_suffix_chunk"),
            (2_001_000, 2_301_000, "prefill_suffix_chunk"),
            (2_600_000, 2_900_000, "prefill_suffix_chunk"),
        ]
        kernels = [
            (1_000, 41_000, "k1"),
            (200_000, 240_000, "k1"),
            (2_001_000, 2_061_000, "k1"),
            (2_600_000, 2_660_000, "k1"),
        ]
        copies = [
            (1_000, 101_000, "H2D", 1048576, 1),
            (200_000, 300_000, "H2D", 1048576, 1),
            (2_001_000, 2_301_000, "H2D", 3 * 1048576, 1),
            (2_600_000, 2_900_000, "H2D", 3 * 1048576, 1),
        ]
        with tempfile.TemporaryDirectory(prefix="profile-marker-") as td:
            root = Path(td)
            write_run(root, name="rocprof-multi", log_lines=log, manifest_requests=manifest,
                      markers=markers, kernels=kernels, copies=copies)
            rc, report, md = run_report(root)

        self.assertEqual(rc, 0)
        run = report["runs"]["rocprof-multi"]
        self.assertEqual(len(run["requests"]), 2)
        # Two 100 us invocations in request 1 and two 300 us invocations in
        # request 2: per-request sums are 200 us and 600 us, median 400 us.
        self.assertIn("| multi | prefill_suffix_chunk | 0.40 | 0.10 | 0.40 | 4.00 |", md)
        # k1 is 40 us x 2 and 60 us x 2 per request: sums 80/120 us, median 100 us.
        self.assertIn("`prefill_suffix_chunk / k1` 0.10 ms", md)


class UnfinishedRequestTest(unittest.TestCase):
    def test_unfinished_request_is_dropped_and_counted(self):
        log = [
            "SPROF req_begin req=1 rid=1 rows=1 prefix_tokens=2 snapshot=0 start_us=100.0",
            "SPROF req_end req=1 path=recompute total_us=5.0 start_us=100.0 end_us=105.0",
            "SPROF req_begin req=2 rid=2 rows=1 prefix_tokens=2 snapshot=0 start_us=200.0",
        ]
        manifest = [
            {"rid": "1", "scenario": "short_state_1q", "warmup": False, "repeat": 0},
            {"rid": "2", "scenario": "short_state_1q", "warmup": False, "repeat": 1},
        ]
        with tempfile.TemporaryDirectory(prefix="profile-unfinished-") as td:
            root = Path(td)
            write_run(root, name="rocprof-partial", log_lines=log, manifest_requests=manifest,
                      markers=[], kernels=[], copies=[])
            write_run(root, name="sprof-partial", log_lines=log, manifest_requests=manifest)
            rc, report, md = run_report(root)

        self.assertEqual(rc, 0)
        for label in ("rocprof-partial", "sprof-partial"):
            run = report["runs"][label]
            self.assertEqual(run["unfinished_requests_dropped"], 1)
            self.assertEqual([r["rid"] for r in run["requests"]], ["1"])
        self.assertIn("unfinished requests dropped: 1", md)


if __name__ == "__main__":
    unittest.main()
