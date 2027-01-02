#!/usr/bin/env python3
"""Unit tests for parity_compare.py --fail-on-answer (and default behaviour)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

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


def make_set(set_index=0, *, answers=None, full_logits_file=None, slot_records=None):
    s = {
        "set_index": set_index,
        "tokens": [1, 2],
        "state_len": 1,
        "q_lens": [1],
        "slots": [0],
        "slot_records": slot_records or [],
        "answers": answers if answers is not None else {},
    }
    if full_logits_file is not None:
        s["full_logits_file"] = full_logits_file
    return s


def make_doc(engine: str, sets: list[dict]) -> dict:
    return {"engine": engine, "cases": {"case-a": {"sets": sets}}}


def slot_record(candidate_logits: list[float]) -> dict:
    return {
        "slot_index": 0,
        "position": 0,
        "question_index": 0,
        "kind": "choice",
        "groups": [],
        "candidate_ids": ["a", "b"],
        "candidate_logits": candidate_logits,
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


class ParityGatesTest(unittest.TestCase):
    def run_docs(self, td: Path, ref_doc: dict, cand_doc: dict, *extra: str):
        ref = td / "ref.json"
        cand = td / "cand.json"
        out = td / "out.json"
        ref.write_text(json.dumps(ref_doc))
        cand.write_text(json.dumps(cand_doc))
        cmd = [sys.executable, str(TOOL), "--reference", str(ref),
               "--candidate", str(cand), "--out", str(out), *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        report = json.loads(out.read_text()) if out.exists() else None
        return proc, report

    def _two_sets(self, td: Path, *, candidate_set1_full=True, candidate_file_exists=True):
        np.save(td / "r0.npy", np.array([[1.0, 2.0, 3.0]]))
        np.save(td / "c0.npy", np.array([[1.0, 2.0, 3.0]]))
        np.save(td / "r1.npy", np.array([[4.0, 5.0, 6.0]]))
        if candidate_file_exists:
            np.save(td / "c1.npy", np.array([[4.0, 5.0, 6.0]]))
        ref = make_doc("ref", [
            make_set(0, full_logits_file="r0.npy"),
            make_set(1, full_logits_file="r1.npy"),
        ])
        cset1 = make_set(1, full_logits_file="c1.npy" if candidate_set1_full else None)
        cand = make_doc("cand", [
            make_set(0, full_logits_file="c0.npy"),
            cset1,
        ])
        return ref, cand

    def test_index_integrity(self):
        slot = slot_record([1.0, 2.0])
        base = make_set(slot_records=[slot])
        ref = make_doc("ref", [base])
        cases = [
            ("slot_index", [make_set(slot_records=[dict(slot, slot_index=1)])]),
            ("duplicate_slot_index", [make_set(slot_records=[slot, slot])]),
            ("duplicate_set_index", [make_set(answers={"q0": {"type": "choice", "choice": "B"}}), base]),
        ]
        for kind, sets in cases:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as td:
                proc, report = self.run_docs(Path(td), ref, make_doc("cand", sets), "--fail-on-answer")
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn(kind, [m["kind"] for m in report["structure_mismatches"]])

    def test_invalid_full_logits_in_one_set_fails_even_when_other_set_matches(self):
        for shape in [(0, 3), (1, 0), (2, 3), (3,)]:
            with self.subTest(shape=shape), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                ref, cand = self._two_sets(root)
                for name in ("r1.npy", "c1.npy"):
                    np.save(root / name, np.zeros(shape))
                proc, report = self.run_docs(root, ref, cand, "--fail-on-argmax")
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertEqual(report["full_vocab_sets_compared"], 1)
                self.assertEqual(report["structure_mismatches"][0]["kind"], "full_logits_shape")

    def test_argmax_requires_at_least_one_comparison(self):
        with tempfile.TemporaryDirectory() as td:
            empty = make_doc("empty", [])
            proc, _ = self.run_docs(Path(td), empty, empty, "--fail-on-argmax")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("no full-vocab logits", proc.stderr)

    def test_missing_full_logits_subset_fails_argmax_gate(self):
        with tempfile.TemporaryDirectory(prefix="parity-gate-") as td:
            ref, cand = self._two_sets(Path(td), candidate_set1_full=False)
            proc, report = self.run_docs(Path(td), ref, cand, "--fail-on-argmax")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("full-vocab", proc.stderr)
            self.assertIn("missing", proc.stderr.lower())
            self.assertEqual(report["full_vocab_sets_compared"], 1)

    def test_missing_full_logits_npy_subset_fails_max_abs_gate(self):
        with tempfile.TemporaryDirectory(prefix="parity-gate-") as td:
            ref, cand = self._two_sets(Path(td), candidate_file_exists=False)
            proc, report = self.run_docs(Path(td), ref, cand, "--max-abs", "0.01")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("full-vocab", proc.stderr)
            self.assertIn("missing", proc.stderr.lower())
            self.assertEqual(report["full_vocab_sets_compared"], 1)

    def test_nonfinite_full_logits_fail_max_abs_gate(self):
        with tempfile.TemporaryDirectory(prefix="parity-nan-") as td:
            td = Path(td)
            np.save(td / "r0.npy", np.array([[1.0, 2.0, 3.0]]))
            np.save(td / "c0.npy", np.array([[1.0, float("nan"), 3.0]]))
            ref = make_doc("ref", [make_set(0, full_logits_file="r0.npy")])
            cand = make_doc("cand", [make_set(0, full_logits_file="c0.npy")])
            proc, report = self.run_docs(td, ref, cand, "--max-abs", "0.001")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("non-finite", proc.stderr.lower())
            self.assertEqual(report["non_finite"]["full_vocab_count"], 1)
            self.assertEqual(report["non_finite"]["total_count"], 1)
            self.assertEqual(report["full_vocab_abs_delta"]["max"], 0.0)

    def test_nonfinite_candidate_logits_fail_max_abs_gate(self):
        with tempfile.TemporaryDirectory(prefix="parity-nan-") as td:
            td = Path(td)
            np.save(td / "r0.npy", np.array([[1.0, 2.0, 3.0]]))
            np.save(td / "c0.npy", np.array([[1.0, 2.0, 3.0]]))
            ref = make_doc("ref", [make_set(
                0, full_logits_file="r0.npy",
                slot_records=[slot_record([1.0, 2.0])])])
            cand = make_doc("cand", [make_set(
                0, full_logits_file="c0.npy",
                slot_records=[slot_record([1.0, float("nan")])])])
            proc, report = self.run_docs(td, ref, cand, "--max-abs", "0.001")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("non-finite", proc.stderr.lower())
            self.assertEqual(report["non_finite"]["candidate_logits_count"], 1)
            self.assertEqual(report["non_finite"]["total_count"], 1)

    def test_missing_answer_key_fails_fail_on_answer(self):
        with tempfile.TemporaryDirectory(prefix="parity-answer-keys-") as td:
            ref = make_doc("ref", [make_set(0, answers={
                "q0": {"type": "choice", "choice": "A"}})])
            cand = make_doc("cand", [make_set(0, answers={})])
            proc, report = self.run_docs(Path(td), ref, cand, "--fail-on-answer")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("missing", proc.stderr.lower())
            self.assertEqual(report["answer_key_mismatches"]["missing_count"], 1)
            self.assertEqual(report["answer_key_mismatches"]["extra_count"], 0)

    def test_extra_answer_key_fails_fail_on_answer(self):
        with tempfile.TemporaryDirectory(prefix="parity-answer-keys-") as td:
            ref = make_doc("ref", [make_set(0, answers={
                "q0": {"type": "choice", "choice": "A"}})])
            cand = make_doc("cand", [make_set(0, answers={
                "q0": {"type": "choice", "choice": "A"},
                "q1": {"type": "choice", "choice": "B"}})])
            proc, report = self.run_docs(Path(td), ref, cand, "--fail-on-answer")
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertIn("extra", proc.stderr.lower())
            self.assertEqual(report["answer_key_mismatches"]["missing_count"], 0)
            self.assertEqual(report["answer_key_mismatches"]["extra_count"], 1)


if __name__ == "__main__":
    unittest.main()
