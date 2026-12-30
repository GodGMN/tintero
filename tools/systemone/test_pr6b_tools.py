#!/usr/bin/env python3
"""Regression tests for PR6b Codex review fixes.

Run with:
  PYTHONPATH=tools/systemone /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python -m unittest \
      discover -s tools/systemone -p "test_pr6b_tools.py" -v
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "systemone"
sys.path.insert(0, str(TOOLS))

import config_ablation  # noqa: E402
import eval_gold  # noqa: E402
import ref_decider  # noqa: E402
import stats  # noqa: E402

SCORE_QUESTION = {
    "type": "score",
    "instructions": "How good?",
    "criteria": ["none", "some", "lots"],
}


def _fake_system_one_items(self, state, questions, independent=True, max_state_tokens=32768,
                           layout=None, isolated=None):
    from decider.systemone import plan_rows, render_question, row_types

    self.isolated_calls.append(isolated)
    iso = (self.isolated_levels if isolated is None else isolated) and independent
    rqs = {k: render_question(v) for k, v in questions.items()}
    flat, index = plan_rows(rqs, iso)
    rows = [[r] for r in flat] if independent else [flat]
    types = row_types(rqs, index)
    items = []
    for row, ts in zip(rows, [[t] for t in types] if independent else [types]):
        items.append({
            "ids": [1, 2, 3],
            "slots": [2] * len(row),
            "nopts": [len(r["options"]) for r in row],
            "types": ts,
            "golds": [0] * len(row),
        })
    return rqs, index, items


class _FakeD:
    T = 1.0
    T_by_type = {}
    neutralize_none = False
    dev = "cpu"

    def __init__(self, isolated_levels=True):
        self.isolated_levels = isolated_levels
        self.isolated_calls = []

    def _system_one_items(self, *a, **kw):
        return _fake_system_one_items(self, *a, **kw)


class _FakeTok:
    pad_token_id = 0


class _FakeModel:
    tok = _FakeTok()

    def slot_logits(self, input_ids, attention_mask, slot_idx, slot_batch, nopts):
        import torch

        n = int(len(slot_idx))
        lg = torch.zeros((n, 255))
        lg[:, 0] = 2.0
        lg[:, 1] = 1.0
        lg[:, 2] = 0.0
        return lg


class _FakeEng:
    n_seq_max = 1

    def __init__(self):
        self.stats = {"forwards": 0}

    def _decode(self, pairs):
        self.stats["forwards"] += 1
        _ids, slots = pairs[0]
        out = np.zeros((len(slots), 255), dtype=np.float32)
        out[:, 0] = 2.0
        out[:, 1] = 1.0
        out[:, 2] = 0.0
        return out


def _score_request(options):
    return {"state": "ctx", "questions": {"q": dict(SCORE_QUESTION)}, "options": options}


class RefDeciderIsolationTests(unittest.TestCase):
    def _torch_oracle(self, isolated_levels=True):
        o = object.__new__(ref_decider.TorchOracle)
        o.d = _FakeD(isolated_levels=isolated_levels)
        o.d.m = _FakeModel()
        o.letters = [0, 1, 2]
        return o

    def _gguf_oracle(self, isolated_levels=True):
        o = object.__new__(ref_decider.GGUFOracle)
        o.d = _FakeD(isolated_levels=isolated_levels)
        o.eng = _FakeEng()
        o.letters = [0, 1, 2]
        return o

    def _assert_isolation(self, oracle, options, expected_isolated, expected_calls):
        res = oracle.score_case(_score_request(options))
        self.assertEqual(oracle.d.isolated_calls, expected_calls)
        self.assertEqual(res["dists"]["q"]["isolated"], expected_isolated)
        self.assertEqual(len(res["rows"]), 3 if expected_isolated else 1)

    def test_torch_honors_request_isolated_false(self):
        self._assert_isolation(self._torch_oracle(True), {"isolated": False}, False, [False])

    def test_torch_honors_request_isolated_true_over_config(self):
        self._assert_isolation(self._torch_oracle(False), {"isolated": True}, True, [True])

    def test_torch_defaults_to_config_and_independent(self):
        self._assert_isolation(self._torch_oracle(True), {}, True, [None])
        self._assert_isolation(self._torch_oracle(True), {"independent": False, "isolated": True},
                               False, [True])

    def test_gguf_honors_request_isolated_false(self):
        self._assert_isolation(self._gguf_oracle(True), {"isolated": False}, False, [False])

    def test_gguf_honors_request_isolated_true_over_config(self):
        self._assert_isolation(self._gguf_oracle(False), {"isolated": True}, True, [True])

    def test_verify_forwards_request_isolated(self):
        calls = []

        class FakeSystemOne:
            def system_one(self, state, questions, independent=True, max_state_tokens=32768,
                           isolated=None):
                calls.append(isolated)
                return {"answers": {"q": {"type": "score", "score": 1.0}}}

        class FakeOracle:
            backend = "fake"
            provenance = {}

            def __init__(self, *a, **kw):
                self.d = FakeSystemOne()

            def score_case(self, req):
                return {
                    "rows": [], "answers": {"q": {"type": "score", "score": 1.0}},
                    "dists": {}, "usage": {}, "timing_ms": {}, "prompt_tokens": [],
                    "forwards": 0, "index": [], "question_types": {},
                }

            def effective_config(self):
                return {}

        original = ref_decider.TorchOracle
        ref_decider.TorchOracle = FakeOracle
        try:
            with tempfile.TemporaryDirectory() as td:
                cases = Path(td) / "cases.jsonl"
                cases.write_text(json.dumps(_score_request({"isolated": False})) + "\n",
                                 encoding="utf-8")
                ref_decider.main([
                    "--backend", "torch", "--model", str(Path(td) / "model"),
                    "--cases", str(cases), "--out", str(Path(td) / "out.jsonl"),
                    "--verify",
                ])
        finally:
            ref_decider.TorchOracle = original
        self.assertEqual(calls, [False])


class ConfigAblationTemperatureTests(unittest.TestCase):
    BYOPT = {
        "temperature": 2.465,
        "temperature_by_options": {"a": 10.124, "b": -1.633, "min": 0.05},
        "isolated_levels": True,
        "neutralize_none": False,
        "layout": "plain",
    }

    def test_by_options_resolves_per_slot_temperature(self):
        logits = [1.2, 0.1, -0.8]
        rec = {
            "case_index": 0,
            "rows": [{"slots": [2], "nopts": [3], "types": ["choice"],
                      "logits": [logits]}],
            "index": [["q", "list", 0, 1]],
            "question_types": {"q": "choice"},
        }
        dists = config_ablation.recompute_case(rec, self.BYOPT)
        T = 10.124 - 1.633 * math.log(3)
        self.assertAlmostEqual(T, 8.330, places=3)
        z = np.asarray(logits, dtype=np.float64) / T
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        np.testing.assert_allclose(dists["q"]["p"], p.tolist(), rtol=0, atol=1e-12)

    def test_by_options_uses_each_slot_nopts(self):
        rows = [
            {"slots": [1, 5], "nopts": [2, 4], "types": ["choice", "choice"],
             "logits": [[1.0, -0.5], [0.7, -0.3, 0.1, -0.9]]},
        ]
        rec = {
            "case_index": 0, "rows": rows,
            "index": [["q2", "list", 0, 1], ["q4", "list", 1, 1]],
            "question_types": {"q2": "choice", "q4": "choice"},
        }
        dists = config_ablation.recompute_case(rec, self.BYOPT)
        for qid, logits, n in (("q2", rows[0]["logits"][0], 2),
                               ("q4", rows[0]["logits"][1], 4)):
            T = 10.124 - 1.633 * math.log(n)
            z = np.asarray(logits, dtype=np.float64) / T
            z -= z.max()
            p = np.exp(z)
            p /= p.sum()
            np.testing.assert_allclose(dists[qid]["p"], p.tolist(), rtol=0, atol=1e-12)

    def test_eval_gold_uses_by_options_via_recompute_case(self):
        logits = [1.2, 0.1, -0.8]
        rec = {
            "case_index": 0,
            "rows": [{"slots": [2], "nopts": [3], "types": ["choice"],
                      "logits": [logits]}],
            "index": [["q", "list", 0, 1]],
            "question_types": {"q": "choice"},
        }
        T = 10.124 - 1.633 * math.log(3)
        z = np.asarray(logits, dtype=np.float64) / T
        z -= z.max()
        p = np.exp(z)
        p /= p.sum()
        expected_nll = -math.log(float(p[0]))
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "res.jsonl"
            path.write_text(json.dumps(rec) + "\n", encoding="utf-8")
            out = eval_gold.eval_file(str(path), self.BYOPT,
                                      {0: [{"case_index": 0, "qid": "q", "gold": 0}]})
        self.assertAlmostEqual(out["types"]["choice"]["nll"], expected_nll, places=10)


class StatsMaxPromptRowTests(unittest.TestCase):
    def test_subset_max_uses_per_row_max_not_token_sum(self):
        records = [
            {"i": 1019, "tokens": 644, "max_this": 162, "rows": 4, "state_tokens": 50},
            {"i": 5, "tokens": 300, "max_this": 100, "rows": 1, "state_tokens": 20},
        ]
        with tempfile.TemporaryDirectory() as td:
            subset = Path(td) / "subset.json"
            subset.write_text(json.dumps({"indices": [1019], "seed": 1}), encoding="utf-8")
            out = stats.subset_stats(str(subset), records)
        self.assertEqual(out["max_prompt_row_tokens"], 162)
        self.assertEqual(out["total_prompt_tokens"], 644)

    @unittest.skipUnless(Path(stats.DEFAULT_TOKENIZER_DIR).is_dir(), "tokenizer dir not present")
    def test_token_case_stats_records_max_and_subset_reports_it(self):
        questions = {}
        for k in range(4):
            questions[f"q{k}"] = {
                "type": "choice",
                "instructions": "Pick one " + ("word " * (k + 1)),
                "criteria": {f"o{j}": None for j in range(2 + k)},
            }
        req = {"model": "synthetic", "state": "context", "questions": questions,
               "options": {"independent": True, "abstain_below": 0.0,
                           "max_state_tokens": 32768}}
        with tempfile.TemporaryDirectory() as td:
            cases = Path(td) / "cases.jsonl"
            cases.write_text(json.dumps(req) + "\n", encoding="utf-8")
            cs, records = stats.token_case_stats(str(cases), stats.DEFAULT_TOKENIZER_DIR)
            self.assertEqual(len(records), 1)
            self.assertIn("max_this", records[0])
            self.assertEqual(records[0]["tokens"], cs["total_prompt_tokens"])
            self.assertEqual(records[0]["max_this"], cs["max_prompt_row_tokens"])
            self.assertGreater(records[0]["tokens"], records[0]["max_this"])
            subset = Path(td) / "subset.json"
            subset.write_text(json.dumps({"indices": [0], "seed": 1}), encoding="utf-8")
            out = stats.subset_stats(str(subset), records)
        self.assertEqual(out["max_prompt_row_tokens"], cs["max_prompt_row_tokens"])
        self.assertEqual(out["total_prompt_tokens"], cs["total_prompt_tokens"])


if __name__ == "__main__":
    unittest.main()
