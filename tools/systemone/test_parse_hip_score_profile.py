#!/usr/bin/env python3
"""Unit tests for parse_hip_score_profile.py request/event assignment."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import parse_hip_score_profile as P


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


if __name__ == "__main__":
    unittest.main()
