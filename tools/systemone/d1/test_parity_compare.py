#!/usr/bin/env python3
"""Unit tests for parity_compare.py --fail-on-answer (and default behaviour)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOOL = HERE / "parity_compare.py"


def record(engine: str, answer: dict) -> dict:
    return {
        "engine": engine,
        "cases": {
            "case-a": {
                "sets": [
                    {
                        "set_index": 0,
                        "tokens": [1, 2],
                        "state_len": 1,
                        "q_lens": [1],
                        "slots": [1],
                        "slot_records": [],
                        "answers": {"q0": answer},
                    }
                ]
            }
        },
    }


class FailOnAnswerTest(unittest.TestCase):
    def run_pair(self, ref_answer: dict, cand_answer: dict, *extra: str):
        with tempfile.TemporaryDirectory(prefix="parity-answer-") as td:
            ref = Path(td) / "ref.json"
            cand = Path(td) / "cand.json"
            out = Path(td) / "out.json"
            ref.write_text(json.dumps(record("ref-engine", ref_answer)))
            cand.write_text(json.dumps(record("cand-engine", cand_answer)))
            cmd = [sys.executable, str(TOOL), "--reference", str(ref),
                   "--candidate", str(cand), "--out", str(out), *extra]
            proc = subprocess.run(cmd, capture_output=True, text=True)
            report = json.loads(out.read_text()) if out.exists() else None
            return proc, report

    def test_disagree_default_keeps_old_behaviour(self):
        proc, report = self.run_pair(
            {"type": "choice", "choice": "A"},
            {"type": "choice", "choice": "B"},
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["answer_agreement"]["agree"], 0)
        self.assertNotIn("answer_mismatches", report)

    def test_disagree_fail_on_answer(self):
        proc, report = self.run_pair(
            {"type": "choice", "choice": "A"},
            {"type": "choice", "choice": "B"},
            "--fail-on-answer",
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertIn("answer mismatches: 1", proc.stderr)
        self.assertEqual(report["answer_mismatches"]["mismatch_count"], 1)
        mismatch = report["answer_mismatches"]["mismatches"][0]
        self.assertEqual((mismatch["case"], mismatch["set"], mismatch["question"]),
                         ("case-a", 0, "q0"))
        self.assertEqual((mismatch["reference"], mismatch["candidate"]), ("A", "B"))

    def test_agree_fail_on_answer_passes(self):
        proc, report = self.run_pair(
            {"type": "choice", "choice": "A"},
            {"type": "choice", "choice": "A"},
            "--fail-on-answer",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(report["answer_mismatches"]["mismatch_count"], 0)

    def test_noul_disagreement(self):
        proc, report = self.run_pair(
            {"type": "noul", "noul": 0.2},
            {"type": "noul", "noul": 0.8},
            "--fail-on-answer",
        )
        self.assertEqual(proc.returncode, 1, proc.stderr)
        self.assertEqual(report["answer_mismatches"]["mismatches"][0]["reference"], "no")
        self.assertEqual(report["answer_mismatches"]["mismatches"][0]["candidate"], "yes")


if __name__ == "__main__":
    unittest.main()
