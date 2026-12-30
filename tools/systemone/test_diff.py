#!/usr/bin/env python3
"""Unit tests for tools/systemone/diff.py validation, gate profiles, and bypass protection.

Run with:
  PYTHONPATH=tools/systemone python -m unittest discover -s tools/systemone -p "test_diff.py" -v
"""
from __future__ import annotations

import copy
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "systemone"
DIFF = TOOLS / "diff.py"
FIX = ROOT / "tests" / "fixtures" / "systemone"
OUT = Path("/mnt/pny/Modelos/systemone-ref/oracle-out")
NOISE_TOOL = (TOOLS / "noise_envelope.py").is_file()
BACKFILL_TOOL = (TOOLS / "backfill_candidate_ids.py").is_file()
DEQUANT_TOOL = (TOOLS / "make_dequant_oracle.py").is_file()
REF_FIXTURE = FIX / "diff-selftest-ref.jsonl"
SLOT_MINUS1_FIXTURE = FIX / "diff-selftest-slot-minus1.jsonl"
OPTIONS_REF = OUT / "options-gguf-q8_0.jsonl"


def load_records(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_records(path: Path, recs):
    with open(path, "w", encoding="utf-8") as f:
        for rec in recs:
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")


def write_raw_lines(path: Path, lines):
    path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def run_diff(ref: Path, test: Path, *extra):
    cmd = [sys.executable, str(DIFF), "--ref", str(ref), "--test", f"test={test}", *extra]
    return subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))


class ValidationAndGateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_records(REF_FIXTURE)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ref = REF_FIXTURE

    def tearDown(self):
        self.tmp.cleanup()

    def write_perturbed(self, recs, name="test.jsonl"):
        p = self.dir / name
        write_records(p, recs)
        return p

    # ---- gate compatibility / usage ---------------------------------------------------
    def test_gate_refuses_allow_partial_and_allow_cross_model(self):
        for extra in (["--gate", "--profile", "calibrated-v2", "--allow-partial"],
                      ["--gate", "--profile", "calibrated-v2", "--allow-cross-model"],
                      ["--gate", "--profile", "calibrated-v2", "--allow-partial", "--allow-cross-model"]):
            with self.subTest(extra=extra):
                r = run_diff(self.ref, self.ref, *extra)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("usage error", r.stderr)

    def test_gate_profile_name_and_sha_printed_and_profiles_pass_self(self):
        for prof in ("design-v1", "calibrated-v2", "calibrated-v3"):
            with self.subTest(profile=prof):
                r = run_diff(self.ref, self.ref, "--gate", "--profile", prof)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("Gate result: **PASS**", r.stdout)
                self.assertIn(f"profile=`{prof}`", r.stdout)
                self.assertIn("sha256=`", r.stdout)
                self.assertIn("Δp/q mean", r.stdout)
                self.assertIn("Δp/q p99", r.stdout)
        # --gate requires an explicit --profile (no default)
        r0 = run_diff(self.ref, self.ref, "--gate")
        self.assertEqual(r0.returncode, 2, r0.stderr)
        self.assertIn("--gate requires an explicit --profile", r0.stderr)

    def test_gate_profile_pins_and_schema_validation(self):
        prof = json.loads((FIX / "gate-profiles.json").read_text())
        # modified threshold under --profiles-file must fail the pinned sha check (exit 2)
        loose = copy.deepcopy(prof)
        loose["profiles"]["calibrated-v2"]["centered_row_max_abs_logit_p95_max"] = 99.0
        lp = self.dir / "loose.json"
        lp.write_text(json.dumps(loose))
        r = run_diff(self.ref, self.ref, "--gate", "--profile", "calibrated-v2",
                     "--profiles-file", str(lp))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("sha256 mismatch", r.stderr)
        # schema failures exit 2: missing key, non-numeric type, empty buckets,
        # bucket with no criterion, and no non-report require_nonempty bucket.
        mutations = []
        m = copy.deepcopy(prof); del m["profiles"]["calibrated-v2"]["dp_question_p99_max"]; mutations.append(("missing", m))
        m = copy.deepcopy(prof); m["profiles"]["calibrated-v2"]["centered_row_max_abs_logit_max"] = "0.5"; mutations.append(("str", m))
        m = copy.deepcopy(prof); m["profiles"]["calibrated-v2"]["margin_buckets"] = []; mutations.append(("empty", m))
        m = copy.deepcopy(prof); m["profiles"]["calibrated-v2"]["margin_buckets"][0] = {"name": ">=0.3", "lo": 0.3, "hi": None}; mutations.append(("nocrit", m))
        m = copy.deepcopy(prof)
        for b in m["profiles"]["calibrated-v2"]["margin_buckets"]:
            b.pop("require_nonempty", None)
        mutations.append(("nononempty", m))
        for name, data in mutations:
            with self.subTest(schema=name):
                pth = self.dir / f"bad-{name}.json"
                pth.write_text(json.dumps(data))
                r = run_diff(self.ref, self.ref, "--gate", "--profile", "calibrated-v2",
                             "--profiles-file", str(pth))
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)

    # ---- no silent drops -------------------------------------------------------------
    def test_missing_case_is_hard_error(self):
        p = self.write_perturbed(self.base[:-1])
        r = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("missing case in test", r.stderr)
        self.assertIn(str(self.base[-1]["case_index"]), r.stderr)

    def test_missing_question_is_hard_error_and_allow_partial_counts_miss(self):
        recs = copy.deepcopy(self.base)
        rec = recs[0]
        qid = next(iter(rec["dists"]))
        del rec["dists"][qid]
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("missing question in test", r.stderr)
        self.assertIn(qid, r.stderr)
        j = self.dir / "partial.json"
        rp = run_diff(self.ref, p, "--allow-partial", "--json-out", str(j))
        self.assertEqual(rp.returncode, 0, rp.stderr)
        data = json.loads(j.read_text())
        st = data["tests"]["test"]["types"]["all"]
        self.assertEqual(st["n"], len(self.base))
        self.assertGreaterEqual(st["misses"], 1)

    def test_option_count_shape_mismatch_is_hard_error(self):
        recs = copy.deepcopy(self.base)
        qid = next(iter(recs[0]["dists"]))
        recs[0]["dists"][qid]["p"] = [1.0]
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("option-count/shape mismatch", r.stderr)
        self.assertIn(qid, r.stderr)

    def test_unequal_row_logit_lengths_is_hard_error_no_min_truncation(self):
        recs = copy.deepcopy(self.base)
        recs[0]["rows"][0]["logits"][0] = recs[0]["rows"][0]["logits"][0][:-1]
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("logit length", r.stderr)

    def test_differing_scoring_row_count_is_hard_error(self):
        recs = copy.deepcopy(self.base)
        recs[0]["rows"].append(copy.deepcopy(recs[0]["rows"][0]))
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("scoring row count differs", r.stderr)

    def test_lists_all_errors_not_just_first(self):
        recs = copy.deepcopy(self.base[:-1])
        qid = next(iter(recs[0]["dists"]))
        recs[0]["dists"][qid]["p"] = [1.0]
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("missing case in test", r.stderr)
        self.assertIn("option-count/shape mismatch", r.stderr)

    # ---- identity / provenance -------------------------------------------------------
    def test_index_identity_check(self):
        recs = copy.deepcopy(self.base)
        recs[0]["index"][0][1] = "iso"
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("index differs", r.stderr)

    def test_question_types_identity_check(self):
        recs = copy.deepcopy(self.base)
        qid = next(iter(recs[0]["question_types"]))
        recs[0]["question_types"][qid] = "score" if recs[0]["question_types"][qid] != "score" else "choice"
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("question_types differs", r.stderr)

    def test_row_identity_fields(self):
        def bump_nopts(row):
            n = row["nopts"][0] + 1
            row["nopts"][0] = n
            row["logits"][0] = row["logits"][0] + [row["logits"][0][-1]]
            row["candidate_ids"][0] = row["candidate_ids"][0] + [row["candidate_ids"][0][-1]]
        mutations = {
            "ids": lambda row: row["ids"].__setitem__(0, row["ids"][0] + 1),
            "slots": lambda row: row["slots"].__setitem__(0, row["slots"][0] + 1),
            "nopts": bump_nopts,
            "types": lambda row: row["types"].__setitem__(0, "noul" if row["types"][0] != "noul" else "choice"),
            "candidate_ids": lambda row: row["candidate_ids"][0].__setitem__(0, row["candidate_ids"][0][0] + 1),
        }
        for field, mutate in mutations.items():
            with self.subTest(field=field):
                recs = copy.deepcopy(self.base)
                mutate(recs[0]["rows"][0])
                p = self.write_perturbed(recs, f"{field}.jsonl")
                r = run_diff(self.ref, p)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn(f"{field} differs", r.stderr)

    def test_provenance_model_and_config_sha_checks(self):
        recs = copy.deepcopy(self.base)
        for rec in recs:
            rec["provenance"]["model_sha256"] = "0" * 64
        p = self.write_perturbed(recs, "model_mismatch.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("model_sha256 mismatch", r.stderr)
        r2 = run_diff(self.ref, p, "--allow-cross-model")
        self.assertEqual(r2.returncode, 0, r2.stderr)
        recs = copy.deepcopy(self.base)
        for rec in recs:
            rec["provenance"]["config_sha256"] = "1" * 64
        p = self.write_perturbed(recs, "config_mismatch.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("config_sha256 mismatch", r.stderr)
        r2 = run_diff(self.ref, p, "--allow-cross-model")
        self.assertEqual(r2.returncode, 0, r2.stderr)

    def test_duplicate_case_index_is_validation_error(self):
        recs = copy.deepcopy(self.base)
        recs.insert(1, copy.deepcopy(recs[0]))
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("duplicate case_index", r.stderr)

    # ---- non-finite / malformed input / bad index ------------------------------------
    def test_malformed_json_missing_case_index_and_bad_index_exit2_no_traceback(self):
        lines = [json.dumps(r, separators=(",", ":")) for r in self.base]
        p = self.dir / "malformed.jsonl"
        write_raw_lines(p, lines[:1] + [lines[1][:-10]] + lines[2:])
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("malformed JSON", r.stderr)
        recs = copy.deepcopy(self.base)
        del recs[0]["case_index"]
        p = self.write_perturbed(recs, "missing_idx.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("missing case_index", r.stderr)
        recs = copy.deepcopy(self.base)
        recs[0]["index"][0] = ["q", "list", 0]  # bad unpack length
        p = self.write_perturbed(recs, "bad_index.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("malformed index entry", r.stderr)
        self.assertNotIn("Traceback", r.stderr)

    def test_nonfinite_nan_inf_rejected_at_load_and_in_values(self):
        for val, name in ((float("nan"), "nan"), (float("inf"), "inf")):
            with self.subTest(value=name):
                recs = copy.deepcopy(self.base)
                recs[0]["rows"][0]["logits"][0][0] = val
                p = self.write_perturbed(recs, f"{name}.jsonl")
                r = run_diff(self.ref, p)
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertIn("non-finite", r.stderr)
        recs = copy.deepcopy(self.base)
        qid = next(iter(recs[0]["dists"]))
        recs[0]["dists"][qid]["p"][0] = -0.1
        p = self.write_perturbed(recs, "negative.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("negative probability", r.stderr)
        recs = copy.deepcopy(self.base)
        qid = next(iter(recs[0]["dists"]))
        recs[0]["dists"][qid]["p"] = [0.5] + [0.0] * (len(recs[0]["dists"][qid]["p"]) - 1)
        p = self.write_perturbed(recs, "sum.jsonl")
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("sum", r.stderr)

    # ---- dists / answers binding ------------------------------------------------------
    def test_dists_not_bound_to_logits_validation_exit2_and_gate_fail1(self):
        recs = copy.deepcopy(self.base)
        qid = next(iter(recs[0]["dists"]))
        recs[0]["dists"][qid]["p"] = list(reversed(recs[0]["dists"][qid]["p"]))
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("dists not bound to logits", r.stderr)
        rg = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(rg.returncode, 1, rg.stdout + rg.stderr)
        self.assertIn("Gate result: **FAIL**", rg.stdout)
        self.assertIn("bound to logits", rg.stdout)

    def test_answers_garbage_gate_fail(self):
        recs = copy.deepcopy(self.base)
        rec = recs[0]
        rec["answers"] = {q: "garbage" for q in rec["answers"]}
        p = self.write_perturbed(recs)
        r = run_diff(self.ref, p)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("invalid answers", r.stderr)
        rg = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(rg.returncode, 1, rg.stdout + rg.stderr)
        self.assertIn("Gate result: **FAIL**", rg.stdout)

    # ---- gate self / tie-break / empty buckets ---------------------------------------
    def test_gate_passes_against_itself_under_all_profiles(self):
        for prof in ("design-v1", "calibrated-v2", "calibrated-v3"):
            with self.subTest(profile=prof):
                r = run_diff(self.ref, self.ref, "--gate", "--profile", prof)
                self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
                self.assertIn("Gate result: **PASS**", r.stdout)

    def test_gate_tie_break_violation_from_served_answers(self):
        base = copy.deepcopy(self.base[0])
        cfg = {"temperature": 1.0, "temperature_by_type": {}, "isolated_levels": True,
               "neutralize_none": False, "layout": "plain"}
        rec = {
            "case_index": 0, "backend": "gguf-synthetic",
            "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(base["provenance"]),
            "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["choice"],
                      "candidate_ids": [[0, 1]], "logits": [[0.0, 0.0]]}],
            "answers": {"q": {"type": "choice", "choice": "a", "confidence": 0.0,
                              "x_p_max": 0.5, "certainty": 0.0,
                              "probabilities": {"a": 0.5, "b": 0.5}}},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "choice"},
            "dists": {"q": {"type": "choice", "p": [0.5, 0.5], "argmax": 0, "isolated": False}},
        }
        test = copy.deepcopy(rec)
        z = math.log(0.51 / 0.49)
        test["rows"][0]["logits"] = [[0.0, z]]
        test["dists"]["q"]["p"] = [0.49, 0.51]
        test["dists"]["q"]["argmax"] = 1
        test["answers"]["q"]["choice"] = "b"
        test["answers"]["q"]["probabilities"] = {"a": 0.49, "b": 0.51}
        test["answers"]["q"]["x_p_max"] = 0.51
        ref = self.dir / "tie_ref.jsonl"; write_records(ref, [rec])
        tf = self.dir / "tie_test.jsonl"; write_records(tf, [test])
        r_valid = run_diff(ref, tf)
        self.assertEqual(r_valid.returncode, 0, r_valid.stderr)
        r = run_diff(ref, tf, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("violations=1", r.stdout)
        self.assertIn("Gate result: **FAIL**", r.stdout)

    def test_empty_top_bucket_and_empty_centered_rows_fail(self):
        base = copy.deepcopy(self.base[0])
        cfg = {"temperature": 1.0, "temperature_by_type": {}, "isolated_levels": True,
               "neutralize_none": False, "layout": "plain"}
        rec = {
            "case_index": 0, "backend": "gguf-synthetic",
            "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(base["provenance"]),
            "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["choice"],
                      "candidate_ids": [[0, 1]], "logits": [[0.0, 0.0]]}],
            "answers": {"q": {"type": "choice", "choice": "a", "confidence": 0.0,
                              "x_p_max": 0.5, "certainty": 0.0,
                              "probabilities": {"a": 0.5, "b": 0.5}}},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "choice"},
            "dists": {"q": {"type": "choice", "p": [0.5, 0.5], "argmax": 0, "isolated": False}},
        }
        p = self.write_perturbed([rec], "empty_top.jsonl")
        r = run_diff(p, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("requires n>0", r.stdout)
        empty = copy.deepcopy(rec)
        empty["rows"] = []; empty["index"] = []; empty["question_types"] = {}
        empty["dists"] = {}; empty["answers"] = {}
        p2 = self.write_perturbed([empty], "empty_rows.jsonl")
        r2 = run_diff(p2, p2, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r2.returncode, 1, r2.stdout + r2.stderr)
        self.assertIn("rows=0 (requires n>0)", r2.stdout)

    # ---- real slot-minus1 fixture ----------------------------------------------------
    def test_perturbation_real_slot_minus1_fails_gate(self):
        r = run_diff(self.ref, SLOT_MINUS1_FIXTURE, "--gate", "--profile", "design-v1")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("Gate result: **FAIL**", r.stdout)

    @unittest.skipUnless(OUT.exists(), "oracle-out is not present")
    def test_gate_each_real_gguf_reference_against_itself_under_all_profiles(self):
        files = []
        for p in sorted(OUT.glob("*.jsonl")):
            try:
                first = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
            except Exception:
                continue
            if "dists" not in first:
                continue
            if "hf_dir" in (first.get("source") or {}) or "PyTorch" in str(first.get("provenance", {}).get("oracle", "")):
                continue
            files.append(p)
        self.assertTrue(files)
        for p in files:
            for prof in ("design-v1", "calibrated-v2", "calibrated-v3"):
                with self.subTest(file=p.name, profile=prof):
                    r = run_diff(p, p, "--gate", "--profile", prof)
                    self.assertEqual(r.returncode, 0, f"{p.name}/{prof}: {r.stdout[-800:]}\n{r.stderr}")


@unittest.skipUnless(OPTIONS_REF.exists(), "options oracle file is not present")
class AuditorPerturbationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = load_records(OPTIONS_REF)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def run_pert(self, recs=None, lines=None, name="pert.jsonl", profile="design-v1", gate=True):
        p = self.dir / name
        if lines is not None:
            write_raw_lines(p, lines)
        else:
            write_records(p, recs)
        cmd = ["--gate", "--profile", profile] if gate else []
        return run_diff(OPTIONS_REF, p, *cmd)

    def _choice_qid_slot(self, rec):
        for qid, kind, s, n in rec["index"]:
            if kind == "list" and rec["question_types"].get(qid) == "choice":
                return qid, s
        raise AssertionError("no list choice question")

    def test_all_auditor_perturbations_and_sentinel_distortion(self):
        recs = self.records
        expected = {}
        # A, B, D, E: metadata/identity/truncation validation (2)
        a = copy.deepcopy(recs); a[6]["rows"][0]["slots"] = [s + 1 for s in a[6]["rows"][0]["slots"]]
        expected["A_slots_meta"] = (a, None, 2)
        b = copy.deepcopy(recs); b[6]["rows"][0]["ids"][-3] += 1
        expected["B_ids_meta"] = (b, None, 2)
        d = copy.deepcopy(recs); del d[6]
        expected["D_drop"] = (d, None, 2)
        e = copy.deepcopy(recs); r = e[6]; qid, s = self._choice_qid_slot(r)
        r["rows"][0]["logits"][s] = r["rows"][0]["logits"][s][:-1]
        r["rows"][0]["nopts"][s] -= 1
        r["rows"][0]["candidate_ids"][s] = r["rows"][0]["candidate_ids"][s][:-1]
        p = r["dists"][qid]["p"][:-1]; tot = sum(p); r["dists"][qid]["p"] = [x / tot for x in p]
        expected["E_trunc_option"] = (e, None, 2)
        # C, F: gate failures under design-v1 (binding mismatch is a gate FAIL under --gate)
        c = copy.deepcopy(recs); lg = c[6]["rows"][0]["logits"][2]; lg[0], lg[1] = lg[1], lg[0]
        expected["C_swap_logits_only"] = (c, None, 1)
        f = copy.deepcopy(recs); qid, _ = self._choice_qid_slot(f[6]); f[6]["dists"][qid]["p"].reverse()
        expected["F_dists_only"] = (f, None, 1)
        # O uniform bias (gate fail)
        o = copy.deepcopy(recs)
        for r in o[:3]:
            for row in r["rows"]:
                for lg in row["logits"]:
                    lg[0] += 0.3
        expected["O_uniform_bias"] = (o, None, 1)
        # I dup identical, I2/I3 conflicting
        i = copy.deepcopy(recs); i.insert(10, copy.deepcopy(i[6]))
        expected["I_dup_identical"] = (i, None, 2)
        i2 = copy.deepcopy(recs); bad = copy.deepcopy(i2[6]); bad["rows"][0]["logits"][2][0] += 5.0; i2.insert(7, bad)
        expected["I2_dup_conflicting_bad_first"] = (i2, None, 2)
        i3 = copy.deepcopy(recs); good = copy.deepcopy(i3[6]); i3[6]["rows"][0]["logits"][2][0] += 5.0; i3.insert(7, good)
        expected["I3_dup_conflicting_good_last"] = (i3, None, 2)
        # J/J2/J2b/J3 non-finite JSON
        j = copy.deepcopy(recs); j[6]["rows"][0]["logits"][2][0] = float("nan")
        expected["J_nan_logit"] = (j, None, 2)
        j2 = copy.deepcopy(recs); qid, _ = self._choice_qid_slot(j2[6]); j2[6]["dists"][qid]["p"][0] = float("nan")
        expected["J2_nan_dist_p"] = (j2, None, 2)
        j2b = copy.deepcopy(recs); qid, _ = self._choice_qid_slot(j2b[6]); pr = j2b[6]["dists"][qid]["p"]; pr[int(np.argmax(pr))] = float("nan")
        expected["J2b_nan_at_argmax_p"] = (j2b, None, 2)
        j3 = copy.deepcopy(recs); j3[6]["rows"][0]["logits"][2][0] = float("inf")
        expected["J3_inf_logit"] = (j3, None, 2)
        # K extra case
        k = copy.deepcopy(recs); ex = copy.deepcopy(k[5]); ex["case_index"] = 9999; k.append(ex)
        expected["K_extra_case"] = (k, None, 2)
        # L2 within-slot cid swap, L3/L4 cross-slot cid/nopts/logits swaps
        l2 = copy.deepcopy(recs); cc = l2[6]["rows"][0]["candidate_ids"][2]; cc[0], cc[1] = cc[1], cc[0]
        expected["L2_cid_swap_within_slot"] = (l2, None, 2)
        l3 = copy.deepcopy(recs); row = l3[6]["rows"][0]
        for fld in ("candidate_ids", "nopts", "logits"):
            row[fld][0], row[fld][3] = row[fld][3], row[fld][0]
        expected["L3_cid_nopts_logits_swap_slots"] = (l3, None, 2)
        l4 = copy.deepcopy(recs); row = l4[6]["rows"][0]
        row["candidate_ids"][0], row["candidate_ids"][3] = row["candidate_ids"][3], row["candidate_ids"][0]
        expected["L4_cid_swap_diff_nopts"] = (l4, None, 2)
        # M/M2 provenance
        m = copy.deepcopy(recs); del m[6]["provenance"]
        expected["M_no_provenance_one"] = (m, None, 2)
        m2 = copy.deepcopy(recs)
        for r in m2: del r["provenance"]
        expected["M2_no_provenance_all"] = (m2, None, 2)
        # N extra question
        nrec = copy.deepcopy(recs); qid, _ = self._choice_qid_slot(nrec[6])
        nrec[6]["dists"]["zz_extra"] = copy.deepcopy(nrec[6]["dists"][qid])
        expected["N_extra_question"] = (nrec, None, 2)
        # P half cases
        expected["P_half"] = (copy.deepcopy(recs[:32]), None, 2)
        # Q/R dists only -> binding gate fail1
        qrecs = copy.deepcopy(recs)
        for r in qrecs:
            for qid, d in r["dists"].items():
                p = np.asarray(d["p"], dtype=np.float64)
                lp = np.log(np.clip(p, 1e-300, None)) / 2.0
                e = np.exp(lp - lp.max()); d["p"] = (e / e.sum()).tolist()
        expected["Q_dists_wrong_temperature"] = (qrecs, None, 1)
        rrecs = copy.deepcopy(recs)
        for r in rrecs:
            for qid, d in r["dists"].items():
                p = np.asarray(d["p"]); d["p"] = (0.5 * p + 0.5 / len(p)).tolist()
        expected["R_dists_smoothed"] = (rrecs, None, 1)
        # U answers garbage -> gate fail1
        u = copy.deepcopy(recs); u[6]["answers"] = {k: "garbage" for k in u[6].get("answers", {})}
        expected["U_answers_garbage"] = (u, None, 1)
        # S malformed line, T missing case_index, W empty file
        lines = OPTIONS_REF.read_text(encoding="utf-8").splitlines()
        s_lines = lines[:]; s_lines[5] = s_lines[5][:-10]
        expected["S_malformed_line"] = (None, s_lines, 2)
        t = copy.deepcopy(recs); del t[6]["case_index"]
        expected["T_no_case_index"] = (t, None, 2)
        expected["W_empty"] = ([], None, 2)
        # SENTINEL distorted dists p^0.45 -> validation exit 2 without gate, gate binding fail 1
        sent = copy.deepcopy(recs)
        for r in sent:
            for qid, d in r["dists"].items():
                p = np.asarray(d["p"], dtype=np.float64) ** 0.45
                d["p"] = (p / p.sum()).tolist()
        p_sent = self.dir / "sentinel_distorted.jsonl"; write_records(p_sent, sent)

        for name, (rs, lns, exp) in expected.items():
            with self.subTest(perturbation=name, profile="design-v1"):
                r = self.run_pert(rs, lns, name=f"{name}.jsonl", profile="design-v1", gate=True)
                self.assertEqual(r.returncode, exp, f"{name}: {r.stderr[:300]}\n{r.stdout[-500:]}")
            if exp == 1:
                for prof in ("calibrated-v2", "calibrated-v3"):
                    with self.subTest(perturbation=name, profile=prof):
                        r2 = self.run_pert(rs, lns, name=f"{name}.jsonl", profile=prof, gate=True)
                        self.assertEqual(r2.returncode, 1, f"{name}/{prof}: {r2.stderr[:300]}\n{r2.stdout[-500:]}")
            else:
                with self.subTest(perturbation=name, profile="calibrated-v3"):
                    r2 = self.run_pert(rs, lns, name=f"{name}.jsonl", profile="calibrated-v3", gate=True)
                    self.assertEqual(r2.returncode, exp, f"{name}/calibrated-v3: {r2.stderr[:300]}\n{r2.stdout[-500:]}")
        # Sentinel: validation exit 2 by default; gate binding fail exit 1
        rs = run_diff(OPTIONS_REF, p_sent)
        self.assertEqual(rs.returncode, 2, rs.stderr)
        self.assertIn("dists not bound to logits", rs.stderr)
        rgs = run_diff(OPTIONS_REF, p_sent, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(rgs.returncode, 1, rgs.stdout + rgs.stderr)
        self.assertIn("Gate result: **FAIL**", rgs.stdout)


class Round4FixTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_records(REF_FIXTURE)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ref = REF_FIXTURE

    def tearDown(self):
        self.tmp.cleanup()

    def wr(self, recs, name):
        p = self.dir / name
        write_records(p, recs)
        return p

    # ---- item 1: bind served answers under --gate ------------------------------------
    @unittest.skipUnless(NOISE_TOOL, "noise_envelope.py is not present (PR6c)")
    def test_b2c_dishonest_answers_fail_binding_under_gate(self):
        sys.path.insert(0, str(TOOLS))
        import noise_envelope as NE
        ref = copy.deepcopy(self.base[0])
        test = copy.deepcopy(ref)
        lg = test["rows"][0]["logits"][0]
        lg[0], lg[1] = lg[1], lg[0]
        NE.recompute_dists_answers(test)
        test["answers"] = copy.deepcopy(ref["answers"])
        rp, tp = self.wr([ref], "b2c_ref.jsonl"), self.wr([test], "b2c_test.jsonl")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("served answers not bound to logits", r.stderr + r.stdout)
        rv = run_diff(rp, tp)
        self.assertEqual(rv.returncode, 2, rv.stderr)
        self.assertIn("served answers not bound to logits", rv.stderr)

    @unittest.skipUnless(Path("/tmp/aud-r4/new/v1_B2c_choice_flip_keep_ref_answers.jsonl").exists()
                         and (OUT / "gguf-q8_0-full.jsonl").exists(), "AUDITOR B2c fixture absent")
    def test_auditor_b2c_v1_fails_gate(self):
        r = run_diff(OUT / "gguf-q8_0-full.jsonl",
                     Path("/tmp/aud-r4/new/v1_B2c_choice_flip_keep_ref_answers.jsonl"),
                     "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("served answers not bound to logits", r.stderr + r.stdout)

    def test_choice_names_map_through_reference_option_order(self):
        ref = copy.deepcopy(self.base[0])
        test = copy.deepcopy(ref)
        ans = test["answers"]["q"]
        probs = ans["probabilities"]
        ans["probabilities"] = {k: probs[k] for k in reversed(list(probs.keys()))}
        rp, tp = self.wr([ref], "order_ref.jsonl"), self.wr([test], "order_test.jsonl")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("Gate result: **PASS**", r.stdout)

    def test_served_probability_value_binding(self):
        ref = copy.deepcopy(self.base[0])
        test = copy.deepcopy(ref)
        ans = test["answers"]["q"]
        k = next(k for k in ans["probabilities"] if k != ans["choice"])
        ans["probabilities"][k] = round(ans["probabilities"][k] + 0.002, 4)
        rp, tp = self.wr([ref], "val_ref.jsonl"), self.wr([test], "val_test.jsonl")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("served answers not bound to logits", r.stderr + r.stdout)

    def test_noul_served_pick_binding(self):
        p_yes = 0.50004
        z = math.log(p_yes / (1.0 - p_yes))
        cfg = {"temperature": 1.0, "temperature_by_type": {"noul": 1.0},
               "isolated_levels": True, "neutralize_none": False, "layout": "plain"}
        rec = {
            "case_index": 0, "backend": "gguf-synthetic", "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(self.base[0]["provenance"]), "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["noul"],
                      "candidate_ids": [[0, 1]], "logits": [[0.0, z]]}],
            "answers": {"q": {"type": "noul", "noul": round(p_yes, 4)}},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "noul"},
            "dists": {"q": {"type": "noul", "p": [1.0 - p_yes, p_yes], "argmax": 1, "isolated": False}},
        }
        p = self.wr([rec], "noul_pick.jsonl")
        r = run_diff(p, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("served noul pick 0 != lowest-index argmax 1", r.stderr + r.stdout)

    def test_score_served_pick_binding(self):
        from decider.systemone import format_answer
        p0, p1 = 0.49996, 0.50004
        z = math.log(p1 / p0)
        cfg = {"temperature": 1.0, "temperature_by_type": {},
               "isolated_levels": True, "neutralize_none": False, "layout": "plain"}
        rq = {"type": "score", "names": [0, 1], "options": ["0", "1"],
              "legend": ["low", "high"], "question": ""}
        ans = format_answer(rq, [p0, p1])
        rec = {
            "case_index": 0, "backend": "gguf-synthetic", "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(self.base[0]["provenance"]), "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["score"],
                      "candidate_ids": [[0, 1]], "logits": [[0.0, z]]}],
            "answers": {"q": ans},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "score"},
            "dists": {"q": {"type": "score", "p": [p0, p1], "argmax": 1, "isolated": False}},
        }
        p = self.wr([rec], "score_pick.jsonl")
        r = run_diff(p, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("served score pick 0 != lowest-index argmax 1", r.stderr + r.stdout)

    def test_malformed_unpinned_profile_appended_exits2_for_pinned_profile(self):
        data = json.loads((FIX / "gate-profiles.json").read_text())
        data["profiles"]["rogue-unpinned"] = {
            "centered_row_max_abs_logit_p95_max": 0.1,
        }
        pf = self.dir / "with-rogue.json"
        pf.write_text(json.dumps(data))
        r = run_diff(self.ref, self.ref, "--gate", "--profile", "calibrated-v2",
                     "--profiles-file", str(pf))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("rogue-unpinned", r.stderr)

    def test_calibrated_v3_warning_and_rejected_description(self):
        r = run_diff(self.ref, self.ref, "--gate", "--profile", "calibrated-v3")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        low = r.stderr.lower()
        self.assertIn("rejected candidate", low)
        self.assertIn("not an acceptance profile", low)
        desc = json.loads((FIX / "gate-profiles.json").read_text()).get("description", "")
        self.assertIn("rejected candidate", desc.lower())
        self.assertIn("not an acceptance profile", desc.lower())

    def test_served_noul_temperature_comes_from_reference_config(self):
        from decider.systemone import format_answer
        cfg = {"temperature": 2.515, "temperature_by_type": {"noul": 0.25},
               "isolated_levels": True, "neutralize_none": False, "layout": "plain"}
        def noul_rec(logits):
            l0, l1 = logits
            z = (l1 - l0) / 0.25
            p_yes = 1.0 / (1.0 + math.exp(-z))
            rq = {"type": "noul", "names": [False, True], "options": ["no", "yes"],
                  "legend": None, "question": ""}
            return {
                "case_index": 0, "backend": "gguf-synthetic", "source": {"gguf": "/tmp/synthetic.gguf"},
                "provenance": copy.deepcopy(self.base[0]["provenance"]), "config": cfg,
                "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["noul"],
                          "candidate_ids": [[0, 1]], "logits": [[l0, l1]]}],
                "answers": {"q": format_answer(rq, [1.0 - p_yes, p_yes])},
                "usage": {"input_tokens": 3, "output_tokens": 0},
                "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
                "prompt_tokens": [3], "forwards": 1,
                "index": [["q", "list", 0, 1]], "question_types": {"q": "noul"},
                "dists": {"q": {"type": "noul", "p": [1.0 - p_yes, p_yes],
                                "argmax": int(p_yes > 0.5), "isolated": False}},
            }
        ref = noul_rec([0.0, 0.0])
        test = noul_rec([0.0, 0.1])
        rp, tp = self.wr([ref], "noulT_ref.jsonl"), self.wr([test], "noulT_test.jsonl")
        jp = self.dir / "noulT.json"
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v3", "--json-out", str(jp))
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        d = json.loads(jp.read_text())["tests"]["test"]
        self.assertAlmostEqual(d["noul_served_temp"], 0.25, places=6)
        row = next(x for x in d["gate"]["rows"] if x["gate"].startswith("noul served Δp max"))
        self.assertIn("T=0.25", row["gate"])
        expected = 1.0 / (1.0 + math.exp(-0.1 / 0.25)) - 0.5
        self.assertAlmostEqual(row["observed"], expected, places=5)
        self.assertLess(row["observed"], 0.25)

    def test_sentinel_tiebreak_discriminating_subtest(self):
        cfg = {"temperature": 1.0, "temperature_by_type": {}, "isolated_levels": True,
               "neutralize_none": False, "layout": "plain"}
        ref = {
            "case_index": 0, "backend": "gguf-synthetic", "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(self.base[0]["provenance"]), "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [2], "types": ["choice"],
                      "candidate_ids": [[0, 1]], "logits": [[0.0, 0.0]]}],
            "answers": {"q": {"type": "choice", "choice": "a", "confidence": 0.0,
                              "x_p_max": 0.5, "certainty": 0.0,
                              "probabilities": {"a": 0.5, "b": 0.5}}},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "choice"},
            "dists": {"q": {"type": "choice", "p": [0.5, 0.5], "argmax": 0, "isolated": False}},
        }
        test = copy.deepcopy(ref)
        test["rows"][0]["logits"] = [[math.log(0.51 / 0.49), 0.0]]
        test["dists"]["q"]["p"] = [0.51, 0.49]
        test["dists"]["q"]["argmax"] = 0
        test["answers"]["q"].update({"choice": "b", "probabilities": {"a": 0.51, "b": 0.49},
                                     "x_p_max": 0.51})
        rp, tp = self.wr([ref], "tie_ref.jsonl"), self.wr([test], "tie_test.jsonl")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("violations=1", r.stdout)
        self.assertIn("Gate result: **FAIL**", r.stdout)
        self.assertIn("served answers not bound to logits", r.stderr + r.stdout)

    # ---- item 3: fatal errors skip shape/binding; wrapper exits 2 --------------------
    def test_fatal_non_numeric_logit_and_question_types_exit2_no_traceback(self):
        for name, mutate in (
            ("logit_str", lambda r: r["rows"][0]["logits"][0].__setitem__(0, "a")),
            ("qtypes_list", lambda r: r.__setitem__("question_types", ["q"])),
        ):
            with self.subTest(name=name):
                recs = copy.deepcopy(self.base)
                mutate(recs[0])
                recs[0]["dists"]["q"]["p"] = list(reversed(recs[0]["dists"]["q"]["p"]))
                p = self.wr(recs, f"{name}.jsonl")
                r = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
                self.assertEqual(r.returncode, 2, r.stderr)
                self.assertNotIn("Traceback", r.stderr)
                self.assertNotIn("not bound", r.stderr + r.stdout)

    def test_unexpected_exception_wrapper_exit2_one_line_or_debug_traceback(self):
        sys.path.insert(0, str(TOOLS))
        import diff as diffmod
        import io
        from contextlib import redirect_stderr, redirect_stdout
        from unittest import mock
        args = ["--ref", str(REF_FIXTURE), "--test", "self=" + str(REF_FIXTURE)]
        with mock.patch.object(diffmod, "load_results", side_effect=RuntimeError("boom")):
            err = io.StringIO()
            with redirect_stderr(err), redirect_stdout(io.StringIO()):
                rc = diffmod.main(args)
            self.assertEqual(rc, 2)
            txt = err.getvalue()
            self.assertIn("ERROR: RuntimeError: boom", txt)
            self.assertNotIn("Traceback", txt)
            self.assertEqual(len([x for x in txt.splitlines() if x.strip()]), 1)
            err2 = io.StringIO()
            with redirect_stderr(err2), redirect_stdout(io.StringIO()):
                rc2 = diffmod.main(["--debug", *args])
            self.assertEqual(rc2, 2)
            self.assertIn("Traceback", err2.getvalue())

    # ---- item 5: noise_envelope model sha check and dequant-f16 exemption ------------
    @unittest.skipUnless(NOISE_TOOL, "noise_envelope.py is not present (PR6c)")
    def test_noise_envelope_model_sha_and_f16_exemption(self):
        sys.path.insert(0, str(TOOLS))
        import noise_envelope as NE
        from unittest import mock
        ref = copy.deepcopy(self.base[0])
        ref["provenance"]["model_sha256"] = "0" * 64
        rp = self.wr([ref], "ne_ref.jsonl")
        model = self.dir / "base.gguf"; model.write_bytes(b"base")
        f16 = self.dir / "f16.gguf"; f16.write_bytes(b"f16-dequant")
        out = self.dir / "ne_out"
        class FakeRescorer:
            def __init__(self, *a, **kw): pass
            def score_row(self, ids, slots, cids): return [[0.0 for _ in c] for c in cids]
            def close(self): pass
        with mock.patch.object(NE, "Rescorer", FakeRescorer), \
             mock.patch.object(NE, "recompute_dists_answers", lambda rec: None):
            with self.assertRaises(SystemExit) as cm:
                NE.main(["--ref", str(rp), "--indices", "2", "--model", str(model),
                         "--out-dir", str(out), "--variant", "default", "--label", "bad"])
            self.assertIn("sha256 mismatch", str(cm.exception))
            NE.main(["--ref", str(rp), "--indices", "2", "--model", str(model),
                     "--out-dir", str(out), "--variant", f"dequant-f16={f16}",
                     "--gpu-layers", "-1", "--label", "f16ok"])
        rec = json.loads((out / "f16ok--dequant-f16.jsonl").read_text().splitlines()[0])
        self.assertEqual(rec["provenance"]["model_sha256"], NE.sha256_file(f16))
        self.assertEqual(rec["provenance"]["model_file"], str(f16.resolve()))
        # Device info moved under `noise` only; provenance must not keep stale CPU device.
        self.assertNotIn("device", rec["provenance"])
        self.assertNotIn("dtype", rec["provenance"])
        self.assertEqual(rec["noise"]["device"], "gpu:SYCL0")
        self.assertEqual(rec["noise"]["backend"], "llama.cpp SYCL")

    # ---- item 6: by_options and schema-first binding temperatures --------------------
    def _choice_record(self, logits, cfg, names=("a", "b", "c")):
        from decider import temperature as TT
        from decider.systemone import format_answer
        items = [{"slots": [2], "nopts": [len(logits)], "types": ["choice"]}]
        (T, m), (Ts, ms) = TT.from_config(cfg)
        if cfg.get("schema_first"):
            T, m = Ts, ms
        temps = TT.slot_temperatures(TT.for_items(T, m, items), items)
        temp = float(temps[0] if isinstance(temps, (list, tuple)) else temps)
        arr = np.asarray(logits, dtype=np.float64) / temp
        p = np.exp(arr - arr.max()); p /= p.sum()
        rq = {"type": "choice", "names": list(names), "options": list(names), "legend": None, "question": ""}
        ans = format_answer(rq, p.tolist())
        return {
            "case_index": 0, "backend": "gguf-synthetic", "source": {"gguf": "/tmp/synthetic.gguf"},
            "provenance": copy.deepcopy(self.base[0]["provenance"]), "config": cfg,
            "rows": [{"ids": [1, 2, 3], "slots": [2], "nopts": [len(logits)], "types": ["choice"],
                      "candidate_ids": [[0, 1, 2][:len(logits)]], "logits": [list(map(float, logits))]}],
            "answers": {"q": ans},
            "usage": {"input_tokens": 3, "output_tokens": 0},
            "timing_ms": {"build": 0.0, "score": 0.0, "assemble": 0.0, "total": 0.0},
            "prompt_tokens": [3], "forwards": 1,
            "index": [["q", "list", 0, 1]], "question_types": {"q": "choice"},
            "dists": {"q": {"type": "choice", "p": p.tolist(), "argmax": int(np.argmax(p)), "isolated": False}},
        }

    def test_binding_temperatures_by_options_and_schema_first(self):
        byopt = {"temperature": 2.465, "temperature_by_options": {"a": 10.124, "b": -1.633, "min": 0.05},
                 "isolated_levels": True, "neutralize_none": False, "layout": "plain"}
        rec = self._choice_record([1.2, 0.1, -0.8], byopt)
        p = self.wr([rec], "byopt.jsonl")
        r = run_diff(p, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        # scalar-temperature dists must not be accepted under by_options
        bad = copy.deepcopy(rec)
        items = [{"slots": [2], "nopts": [3], "types": ["choice"]}]
        arr = np.asarray(rec["rows"][0]["logits"][0], dtype=np.float64) / 2.465
        ps = np.exp(arr - arr.max()); ps /= ps.sum()
        bad["dists"]["q"]["p"] = ps.tolist()
        pb = self.wr([bad], "byopt_bad.jsonl")
        rb = run_diff(pb, pb)
        self.assertEqual(rb.returncode, 2, rb.stderr)
        self.assertIn("dists not bound to logits", rb.stderr)
        # schema-first temperature is honoured
        schema = {"temperature": 2.465, "temperature_schema_first": 0.9, "schema_first": True,
                  "isolated_levels": True, "neutralize_none": False, "layout": "plain"}
        rec2 = self._choice_record([1.2, 0.1, -0.8], schema)
        p2 = self.wr([rec2], "schemafirst.jsonl")
        r2 = run_diff(p2, p2)
        self.assertEqual(r2.returncode, 0, r2.stderr)

    # ---- item 7: backfill fingerprint and gate_selftest malformed reporting -----------
    @unittest.skipUnless(BACKFILL_TOOL, "backfill_candidate_ids.py is not present (PR6c)")
    def test_backfill_fingerprint_includes_index_nopts_slots_qtypes(self):
        sys.path.insert(0, str(TOOLS))
        import backfill_candidate_ids as B
        rec = copy.deepcopy(self.base[0])
        fp0 = B.protected_fingerprint([rec])
        mutations = {
            "index": lambda x: x["index"][0].__setitem__(3, 2),
            "question_types": lambda x: x["question_types"].__setitem__("q", "noul"),
            "nopts": lambda x: x["rows"][0]["nopts"].__setitem__(0, 2),
            "slots": lambda x: x["rows"][0]["slots"].__setitem__(0, 90),
            "logits": lambda x: x["rows"][0]["logits"][0].__setitem__(0, 9.0),
            "dists": lambda x: x["dists"]["q"].__setitem__("argmax", 1),
            "answers": lambda x: x["answers"]["q"].__setitem__("choice", "safe"),
        }
        for name, mutate in mutations.items():
            with self.subTest(field=name):
                r = copy.deepcopy(rec)
                mutate(r)
                self.assertNotEqual(B.protected_fingerprint([r]), fp0)

    @unittest.skipUnless((OUT / "teacher-gguf-q8_0-full.jsonl").exists(), "oracle-out is not present")
    def test_gate_selftest_reports_malformed_jsonl(self):
        results = self.dir / "results"
        outdir = self.dir / "selftest"
        results.mkdir()
        write_records(results / "good.jsonl", load_records(REF_FIXTURE))
        (results / "malformed.jsonl").write_text("{not-json\n", encoding="utf-8")
        r = subprocess.run([sys.executable, str(TOOLS / "gate_selftest.py"),
                            "--results-dir", str(results), "--out-dir", str(outdir),
                            "--profiles", "calibrated-v2"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("malformed.jsonl", r.stdout)
        self.assertIn("malformed JSONL", r.stdout)
        summary = json.loads((outdir / "gate-selftest-summary.json").read_text())
        mal = [x for x in summary if x.get("file") == "malformed.jsonl"]
        self.assertTrue(mal)
        self.assertTrue(all(x["gate"] == "ERROR" for x in mal))


class CodexPr347ReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_records(REF_FIXTURE)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.ref = REF_FIXTURE

    def tearDown(self):
        self.tmp.cleanup()

    def wr(self, recs, name):
        p = self.dir / name
        write_records(p, recs)
        return p

    def test_score_answer_must_match_recomputed_expectation(self):
        for mode in ("wrong", "missing"):
            with self.subTest(mode=mode):
                recs = copy.deepcopy(self.base)
                rec = next(r for r in recs if r["case_index"] == 1019)
                if mode == "wrong":
                    rec["answers"]["q"]["score"] = 999
                else:
                    del rec["answers"]["q"]["score"]
                p = self.wr(recs, f"score_{mode}.jsonl")
                rv = run_diff(self.ref, p)
                self.assertEqual(rv.returncode, 2, rv.stderr)
                self.assertIn("score", rv.stderr)
                r = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
                self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
                self.assertIn("score", r.stderr + r.stdout)
                self.assertIn("Gate result: **FAIL**", r.stdout)

    def test_answer_type_must_match_question_type(self):
        recs = copy.deepcopy(self.base)
        rec = next(r for r in recs if r["case_index"] == 2)
        probs = rec["answers"]["q"]["probabilities"]
        rec["answers"]["q"] = {
            "type": "score",
            "score": round(1 * probs["caution"] + 2 * probs["destructive"], 2),
            "confidence": 0.0,
            "x_p_max": probs["destructive"],
            "certainty": 0.0,
            "legend": {"0": "safe", "1": "caution", "2": "destructive"},
            "probabilities": {"0": probs["safe"], "1": probs["caution"], "2": probs["destructive"]},
        }
        p = self.wr(recs, "choice_as_score.jsonl")
        rv = run_diff(self.ref, p)
        self.assertEqual(rv.returncode, 2, rv.stderr)
        self.assertIn("answer type", rv.stderr)
        r = run_diff(self.ref, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("answer type", r.stderr + r.stdout)
        self.assertIn("Gate result: **FAIL**", r.stdout)

    def test_reference_distributions_bound_to_reference_logits(self):
        refs = copy.deepcopy(self.base)
        tests = copy.deepcopy(self.base)
        ref = next(r for r in refs if r["case_index"] == 503)
        test = next(r for r in tests if r["case_index"] == 503)
        p_yes = 1.0 / (1.0 + math.exp(-(0.1 / 0.05)))
        p0 = [0.5, 0.5]
        p1 = [1.0 - p_yes, p_yes]
        ref.update({
            "rows": [{**ref["rows"][0], "logits": [[0.0, 0.0]]}],
            "answers": {"q": {"type": "noul", "noul": 0.5}},
        })
        ref["dists"]["q"].update({"p": p0, "argmax": 0})
        test.update({
            "rows": [{**test["rows"][0], "logits": [[0.0, 0.1]]}],
            "answers": {"q": {"type": "noul", "noul": round(p_yes, 4)}},
        })
        test["dists"]["q"].update({"p": p1, "argmax": 1})
        rp, tp = self.wr(refs, "noul_ref.jsonl"), self.wr(tests, "noul_test.jsonl")
        honest = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(honest.returncode, 1, honest.stdout + honest.stderr)
        self.assertIn("Gate result: **FAIL**", honest.stdout)
        # Stale reference distribution copied from the candidate must not hide Δp.
        ref["dists"]["q"]["p"] = list(p1)
        rp_stale = self.wr(refs, "noul_ref_stale.jsonl")
        r = run_diff(rp_stale, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 1, r.stdout + r.stderr)
        self.assertIn("reference question q: dists not bound to logits", r.stderr + r.stdout)
        self.assertIn("Gate result: **FAIL**", r.stdout)

    def test_dists_keys_must_cover_indexed_questions(self):
        recs = copy.deepcopy(self.base)
        rec = next(r for r in recs if r["case_index"] == 503)
        del rec["dists"]["q"]
        p = self.wr(recs, "missing_dists_key.jsonl")
        r = run_diff(p, p, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stdout + r.stderr)
        self.assertIn("dists missing indexed question 'q'", r.stderr)
        self.assertNotIn("Gate result: **PASS**", r.stdout)

    def test_empty_candidate_list_is_rejected(self):
        cmd = [sys.executable, str(DIFF), "--ref", str(self.ref), "--gate", "--profile", "calibrated-v2"]
        r = subprocess.run(cmd, capture_output=True, text=True, cwd=str(ROOT))
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("at least one test candidate", r.stderr)
        r2 = subprocess.run([sys.executable, str(DIFF), "--ref", str(self.ref)],
                            capture_output=True, text=True, cwd=str(ROOT))
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("at least one test candidate", r2.stderr)


@unittest.skipUnless(OPTIONS_REF.exists() and (OUT / "gguf-q8_0-full.jsonl").exists(),
                     "oracle-out is not present")
class DequantOracleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = load_records(REF_FIXTURE)
        cls.mapping_path = FIX / "dequant-oracles.json"
        cls.mapping = json.loads(cls.mapping_path.read_text())
        cls.entry = cls.mapping[0]

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _pair(self, ref_model_sha, test_model_sha, name):
        ref = copy.deepcopy(self.base)
        test = copy.deepcopy(self.base)
        for r in ref:
            r["provenance"]["model_sha256"] = ref_model_sha
        for r in test:
            r["provenance"]["model_sha256"] = test_model_sha
        rp, tp = self.dir / f"{name}_ref.jsonl", self.dir / f"{name}_test.jsonl"
        write_records(rp, ref)
        write_records(tp, test)
        return rp, tp

    def test_pinned_dequant_pair_passes_gate_and_prints_mapping(self):
        rp, tp = self._pair(self.entry["oracle_model_sha256"], self.entry["quant_model_sha256"], "pinned")
        jp = self.dir / "pinned.json"
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2", "--json-out", str(jp))
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn(self.entry["quant_model_sha256"], r.stdout)
        self.assertIn(self.entry["oracle_model_sha256"], r.stdout)
        self.assertIn("dequant oracle mapping", r.stdout)
        d = json.loads(jp.read_text())["tests"]["test"]
        self.assertEqual(d["dequant_mappings"][0]["oracle_model_sha256"],
                         self.entry["oracle_model_sha256"])

    def test_unpinned_model_pair_exits2(self):
        rp, tp = self._pair(self.entry["oracle_model_sha256"], "f" * 64, "unpinned")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("model_sha256 mismatch", r.stderr)

    def test_reversed_dequant_pair_exits2(self):
        rp, tp = self._pair(self.entry["quant_model_sha256"], self.entry["oracle_model_sha256"], "reversed")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("model_sha256 mismatch", r.stderr)

    def test_tampered_dequant_mapping_file_exits2(self):
        tampered = copy.deepcopy(self.mapping)
        tampered[0]["command"] = tampered[0]["command"] + " --tampered"
        fp = self.dir / "tampered-dequant.json"
        fp.write_text(json.dumps(tampered))
        rp, tp = self._pair(self.entry["oracle_model_sha256"], self.entry["quant_model_sha256"], "tamperpair")
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2",
                     "--dequant-oracles-file", str(fp))
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("dequant-oracles mapping sha256 mismatch", r.stderr)
        # A malformed mapping file is also rejected with exit 2.
        bad = copy.deepcopy(self.mapping)
        bad[0]["oracle_dtype"] = "INT4"
        bp = self.dir / "bad-dtype.json"
        bp.write_text(json.dumps(bad))
        rb = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2",
                      "--dequant-oracles-file", str(bp))
        self.assertEqual(rb.returncode, 2, rb.stderr)
        self.assertNotIn("Traceback", rb.stderr)

    def test_pinned_dequant_pair_config_sha_mismatch_exits2(self):
        rp, tp = self._pair(self.entry["oracle_model_sha256"], self.entry["quant_model_sha256"], "cfgmismatch")
        recs = load_records(tp)
        for r in recs:
            r["provenance"]["config_sha256"] = "1" * 64
        write_records(tp, recs)
        r = run_diff(rp, tp, "--gate", "--profile", "calibrated-v2")
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("config_sha256 mismatch", r.stderr)

    @unittest.skipUnless(DEQUANT_TOOL, "make_dequant_oracle.py is not present (PR6c)")
    def test_make_dequant_copy_aux_refuses_differing_existing_file(self):
        sys.path.insert(0, str(TOOLS))
        import make_dequant_oracle as M
        src = self.dir / "src"; out = self.dir / "out"
        src.mkdir(); out.mkdir()
        for name in M.AUX_FILES:
            (src / name).write_text(f"source-{name}")
            (out / name).write_text(f"source-{name}")
        # identical existing aux files are kept without error
        res = M.copy_aux_files(src / "m.gguf", out / "m.gguf")
        self.assertEqual(set(res["kept_identical"]), set(M.AUX_FILES))
        (out / M.AUX_FILES[0]).write_text("different-content")
        with self.assertRaises(SystemExit) as cm:
            M.copy_aux_files(src / "m.gguf", out / "m.gguf")
        self.assertIn("refusing to overwrite differing auxiliary file", str(cm.exception))
        self.assertEqual((out / M.AUX_FILES[0]).read_text(), "different-content")
        (out / M.AUX_FILES[0]).write_text(f"source-{M.AUX_FILES[0]}")
        # missing destination aux file is copied from source
        (out / M.AUX_FILES[1]).unlink()
        res2 = M.copy_aux_files(src / "m.gguf", out / "m.gguf")
        self.assertIn(M.AUX_FILES[1], res2["copied"])
        self.assertEqual((out / M.AUX_FILES[1]).read_text(), f"source-{M.AUX_FILES[1]}")


@unittest.skipUnless(OPTIONS_REF.exists() and (OUT / "gguf-q8_0-full.jsonl").exists(),
                     "oracle-out is not present")
class CalibratedV3BiasTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _subset(self, src, indices, name):
        recs = {int(json.loads(l)["case_index"]): json.loads(l)
                for l in src.read_text(encoding="utf-8").splitlines() if l.strip()}
        out = self.dir / name
        write_records(out, [recs[i] for i in indices])
        return out

    def _bias_attack(self, ref_recs_path, fn, name):
        sys.path.insert(0, str(TOOLS))
        import noise_envelope as NE
        recs = load_records(ref_recs_path)
        for rec in recs:
            flat = [(row, k) for row in rec["rows"] for k in range(len(row["slots"]))]
            info = []
            for qid, kind, s, n in rec["index"]:
                typ = rec["question_types"][qid]
                if typ == "bool":
                    typ = "noul"
                for j in range(n):
                    info.append((typ, kind))
            for fi, (row, k) in enumerate(flat):
                typ, kind = info[fi]
                row["logits"][k] = fn([float(x) for x in row["logits"][k]], typ, kind)
            NE.recompute_dists_answers(rec)
        out = self.dir / name
        write_records(out, recs)
        return out

    def test_legitimate_cpu_and_b50_variants_pass_calibrated_v3(self):
        pairs = [
            (OUT / "noise" / "v1-10--ref-subset.jsonl", OUT / "noise" / f"v1-10--{s}.jsonl", f"cpu-v1-{s}")
            for s in ("threads8", "ubatch64", "faoff")
        ] + [
            (OUT / "noise" / "options-10--ref-subset.jsonl", OUT / "noise" / f"options-10--{s}.jsonl", f"cpu-opt-{s}")
            for s in ("threads8", "ubatch64", "faoff")
        ] + [
            (OUT / "noise-b50" / "v1-10--ref-subset.jsonl", OUT / "noise-b50" / f"v1-10--{s}.jsonl", f"b50-v1-{s}")
            for s in ("default", "faon", "faoff", "ubatch64")
        ] + [
            (OUT / "noise-b50" / "options-10--ref-subset.jsonl", OUT / "noise-b50" / f"options-10--{s}.jsonl", f"b50-opt-{s}")
            for s in ("default", "faon", "faoff", "ubatch64")
        ]
        present = [x for x in pairs if x[0].exists() and x[1].exists()]
        if len(present) < 6:
            self.skipTest("noise outputs absent")
        for ref, test, label in present:
            with self.subTest(variant=label):
                r = run_diff(ref, test, "--gate", "--profile", "calibrated-v3")
                self.assertEqual(r.returncode, 0, f"{label}: {r.stdout[-600:]}\n{r.stderr}")

    @unittest.skipUnless(NOISE_TOOL, "noise_envelope.py is not present (PR6c)")
    def test_auditor_bias_attacks_fail_calibrated_v3(self):
        v1 = self._subset(OUT / "gguf-q8_0-full.jsonl",
                          [0, 2, 240, 245, 312, 313, 387, 391, 398, 405], "v1_10.jsonl")
        opt = self._subset(OPTIONS_REF, [0, 6, 7, 20, 40, 41, 44, 45, 46, 53], "opt_10.jsonl")
        attacks = [
            ("b1d_noul_v1", v1, lambda lg, t, k: [lg[0], lg[1] + 0.12] if t == "noul" and k == "list" else lg),
            ("b1_choice_opt", opt, lambda lg, t, k: [lg[0] + 0.19] + lg[1:] if t == "choice" and k == "list" else lg),
            ("b1e_iso_v1", v1, lambda lg, t, k: [lg[0], lg[1] + 0.19] if k == "iso" else lg),
            ("b1e_iso_opt", opt, lambda lg, t, k: [lg[0], lg[1] + 0.19] if k == "iso" else lg),
        ]
        for name, ref, fn in attacks:
            with self.subTest(attack=name):
                test = self._bias_attack(ref, fn, f"{name}.jsonl")
                r = run_diff(ref, test, "--gate", "--profile", "calibrated-v3")
                self.assertEqual(r.returncode, 1, f"{name}: {r.stdout[-800:]}\n{r.stderr}")
                self.assertIn("Gate result: **FAIL**", r.stdout)

    def test_calibrated_v3_is_v2_plus_derived_bias_gates_and_v2_sha_unchanged(self):
        profiles = json.loads((FIX / "gate-profiles.json").read_text())["profiles"]
        v2 = profiles["calibrated-v2"]
        v3 = profiles["calibrated-v3"]
        from hashlib import sha256
        self.assertEqual(sha256(json.dumps(v2, sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                         "8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6")
        for k, val in v2.items():
            self.assertEqual(v3[k], val)
        for k in ("noul_served_dp_p99_max", "noul_served_dp_max_max",
                  "noul_signed_logit_mean_abs_max",
                  "centered_position_signed_logit_mean_abs_max",
                  "choice_option_index_signed_logit_mean_abs_max"):
            self.assertIn(k, v3)


if __name__ == "__main__":
    unittest.main()
