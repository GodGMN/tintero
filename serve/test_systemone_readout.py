"""Readout equality: our logits -> answers == decider.systemone.assemble + softmax.

Two layers:
* ``ReadoutMathTest`` runs in a clean CI venv (no tokenizers/decider-ai): it
  uses the tiny deterministic tokenizer and checks softmax/temperature math,
  confidence/formatting/rounding and isolated level assembly independently.
* ``ReadoutEqualityTest`` compares probabilities and rounded answers against
  the official ``decider.systemone.assemble`` + ``decider.temperature`` on 56
  random-logit trials; skipped if decider-ai is not importable.
"""

from __future__ import annotations

import math
import random
import unittest

from serve.systemone.types import Answers, ParsedRequest, Question
from serve.test_systemone_common import (
    PINNED_TEMPERATURE_CONFIG,
    make_tiny_adapter,
)


def _softmax(logits, T):
    scaled = [float(x) / T for x in logits]
    m = max(scaled)
    e = [math.exp(x - m) for x in scaled]
    tot = sum(e)
    return [x / tot for x in e]


def _certainty(p):
    h = -sum(x * math.log(x) for x in p if x > 0)
    return max(0.0, 1.0 - h / math.log(len(p))) if len(p) > 1 else 1.0


def _score_confidence(p):
    n = len(p)
    k = max(range(n), key=p.__getitem__)
    spread = sum(x * abs(i - k) for i, x in enumerate(p))
    uniform = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return min(1.0, max(0.0, 1.0 - spread / uniform))


RAW_QUESTIONS = {
    "team": {
        "type": "choice",
        "instructions": "Which team?",
        "criteria": {"billing": "charges", "technical": None, "sales": {"what": "upsell"}},
    },
    "sev": {
        "type": "score",
        "instructions": "How severe?",
        "criteria": ["none", "low", "medium", "high"],
    },
    "refund": {"type": "noul", "instructions": "Refund?", "criteria": {"true": "money back"}},
    "wide": {
        "type": "choice",
        "instructions": "Which label?",
        "criteria": {f"L{j}": (None if j % 2 else f"desc {j}") for j in range(14)},
    },
    "mood": {
        "type": "score",
        "instructions": "Mood?",
        "criteria": {"2": "furious", "0": "calm", "1": "annoyed"},
        "isolated": False,
    },
    "flag_noinstr": {
        "type": "noul",
        "criteria": {"false": "not requested", "true": {"ask": "refund"}},
    },
}


def _to_questions(raw):
    qs = []
    for qid, spec in raw.items():
        qt = spec.get("type", "choice")
        if qt == "bool":
            qt = "noul"
        qs.append(
            Question(
                id=qid,
                type=qt,
                instructions=spec["instructions"] if "instructions" in spec else spec.get("question", ""),
                criteria=spec.get("criteria", spec.get("options")),
                isolated=bool(spec.get("isolated", True)),
            )
        )
    return tuple(qs)


def _plan_cases():
    return [
        ("mixed-independent", RAW_QUESTIONS, True, None),
        ("mixed-packed", RAW_QUESTIONS, False, None),
        ("isolated-off", RAW_QUESTIONS, True, False),
        ("wide-only", {"wide": RAW_QUESTIONS["wide"]}, True, None),
        ("noul-only", {"refund": RAW_QUESTIONS["refund"], "flag": RAW_QUESTIONS["flag_noinstr"]}, True, None),
        ("scores-only", {"sev": RAW_QUESTIONS["sev"], "mood": RAW_QUESTIONS["mood"]}, True, True),
        ("packed-score", {"sev": RAW_QUESTIONS["sev"], "mood": RAW_QUESTIONS["mood"]}, False, True),
    ]


class ReadoutMathTest(unittest.TestCase):
    """Core readout math; needs no tokenizers/decider-ai/pinned model."""

    def test_softmax_temperature_and_answer_formatting(self):
        import copy

        from serve.test_systemone_common import TINY_CONFIG

        adapter = make_tiny_adapter(config=copy.deepcopy(TINY_CONFIG))
        questions = (
            Question("dept", "choice", "Which team?", ["billing", "technical"], True),
            Question("sev", "score", "Severity?", ["none", "low", "high"], True),
            Question("refund", "noul", "Refund?", None, True),
        )
        request = ParsedRequest(model="tiny", state="customer asks", questions=questions)
        score_request, plan_state = adapter.plan(request)
        self.assertEqual(len(score_request.rows), 5)
        self.assertEqual(plan_state.temperatures, [2.0, 1.0, 1.0, 1.0, 0.5])

        logits = [
            [[0.0, 2.0]],
            [[0.0, 0.0]],
            [[0.0, 1.0]],
            [[0.0, -1.0]],
            [[0.0, math.log(3.0) / 2.0]],
        ]
        got_probs = adapter.read_probabilities(plan_state, logits)
        flat = [slot for row in logits for slot in row]
        ref_probs = [_softmax(lg, T) for lg, T in zip(flat, plan_state.temperatures)]
        for a, b in zip(got_probs, ref_probs):
            for x, y in zip(a, b):
                self.assertLessEqual(abs(x - y), 1e-12)

        answers = adapter.read(plan_state, logits)
        self.assertIsInstance(answers, Answers)
        self.assertEqual(set(answers), {"dept", "sev", "refund"})

        # choice at T=2.0: logits [0,2] -> scaled [0,1] -> sigmoid probabilities
        p_choice = _softmax([0.0, 2.0], 2.0)
        dept = answers["dept"]
        self.assertEqual(dept["choice"], "technical")
        self.assertEqual(dept["probabilities"], {"billing": round(p_choice[0], 4), "technical": round(p_choice[1], 4)})
        self.assertEqual(dept["confidence"], round((2 * max(p_choice) - 1), 4))
        self.assertEqual(dept["x_p_max"], round(max(p_choice), 4))
        self.assertEqual(dept["certainty"], round(_certainty(p_choice), 4))

        # isolated score: each level judged yes/no with the score temperature
        fit = [0.5, 1.0 / (1.0 + math.exp(-1.0)), 1.0 / (1.0 + math.exp(1.0))]
        mass = sum(fit)
        p_score = [x / mass for x in fit]
        sev = answers["sev"]
        self.assertEqual(sev["legend"], {"0": "none", "1": "low", "2": "high"})
        self.assertEqual(sev["level_fit"], {str(i): round(x, 4) for i, x in enumerate(fit)})
        self.assertEqual(sev["fit_mass"], round(mass, 4))
        self.assertEqual(sev["probabilities"], {str(i): round(x, 4) for i, x in enumerate(p_score)})
        self.assertEqual(sev["score"], round(sum(i * x for i, x in enumerate(p_score)), 2))
        self.assertEqual(sev["confidence"], round(_score_confidence(p_score), 4))
        self.assertEqual(sev["x_p_max"], round(max(p_score), 4))
        self.assertEqual(sev["certainty"], round(_certainty(p_score), 4))

        # noul at T=0.5: logits [0, log(3)/2] -> scaled [0, log(3)] -> p(yes)=0.75
        self.assertEqual(answers["refund"], {"type": "noul", "noul": 0.75})

    def test_readout_on_random_logits_and_joint_plan(self):
        adapter = make_tiny_adapter(config=PINNED_TEMPERATURE_CONFIG)
        rng = random.Random(4242)
        for independent in (True, False):
            request = ParsedRequest(
                model="tiny",
                state={"ticket": {"id": 7}, "items": [{"n": j} for j in range(9)]},
                questions=_to_questions(RAW_QUESTIONS),
                independent=independent,
            )
            score_request, plan_state = adapter.plan(request)
            self.assertTrue(all(t > 0 for t in plan_state.temperatures))
            for _ in range(5):
                logits = [
                    [[rng.uniform(-6.0, 6.0) for _ in row.candidate_ids[k]] for k in range(len(row.slots))]
                    for row in score_request.rows
                ]
                flat_logits = [slot for row in logits for slot in row]
                got = adapter.read_probabilities(plan_state, logits)
                for probs, lg, T in zip(got, flat_logits, plan_state.temperatures):
                    ref = _softmax(lg, T)
                    for x, y in zip(probs, ref):
                        self.assertLessEqual(abs(x - y), 1e-12)
                answers = adapter.read(plan_state, logits)
                self.assertEqual(set(answers), set(RAW_QUESTIONS))


class ReadoutEqualityTest(unittest.TestCase):
    """Official decider-ai readout equality; skipped without decider-ai."""

    @classmethod
    def setUpClass(cls):
        try:
            from decider import systemone as S1
            from decider import temperature as TT
        except Exception as exc:  # pragma: no cover - clean venv
            raise unittest.SkipTest(f"decider-ai is not importable: {exc}")
        cls.S1, cls.TT = S1, TT

    def test_readout_matches_decider_assemble_and_softmax(self):
        S1, TT = self.S1, self.TT
        adapter = make_tiny_adapter(config=PINNED_TEMPERATURE_CONFIG)
        (T, m), _ = TT.from_config(PINNED_TEMPERATURE_CONFIG)
        self.assertEqual(T, 2.515)
        self.assertEqual(m, {"choice": 2.465, "noul": 0.05, "score": 2.833})
        rng = random.Random(9173)
        total_rows = 0
        total_checks = 0

        for name, raw_questions, independent, isolated_override in _plan_cases():
            with self.subTest(plan=name):
                questions = _to_questions(raw_questions)
                request = ParsedRequest(
                    model="tiny",
                    state={"ticket": {"id": 7}, "items": [{"n": j} for j in range(9)]},
                    questions=questions,
                    independent=independent,
                    isolated=isolated_override,
                )
                score_request, plan_state = adapter.plan(request)

                rqs = {k: S1.render_question(v) for k, v in raw_questions.items()}
                isolated = (adapter.isolated_levels if isolated_override is None else isolated_override) and independent
                flat, index = S1.plan_rows(rqs, isolated)
                types = S1.row_types(rqs, index)
                item_types = [[t] for t in types] if independent else [types]
                item_nopts = (
                    [[len(r["options"])] for r in flat]
                    if independent
                    else [[len(r["options"]) for r in flat]]
                )
                items_meta = [dict(types=ts, nopts=ns) for ts, ns in zip(item_types, item_nopts)]
                temps = TT.for_items(T, m, items_meta)
                flat_temps = [T] * len(flat) if not m else [x for row in temps for x in row]
                self.assertEqual(plan_state.temperatures, flat_temps)
                if isolated:
                    for k, kind, s, n in index:
                        if kind == "iso":
                            self.assertEqual(plan_state.temperatures[s : s + n], [m["score"]] * n)

                for trial in range(8):
                    logits = []
                    for row in score_request.rows:
                        row_logits = []
                        for k, slot in enumerate(row.slots):
                            n = len(row.candidate_ids[k])
                            if trial == 7:
                                vals = [rng.uniform(-40.0, 40.0) for _ in range(n)]
                            else:
                                vals = [rng.uniform(-6.0, 6.0) for _ in range(n)]
                            row_logits.append(vals)
                        logits.append(row_logits)

                    flat_logits = [slot for row in logits for slot in row]
                    ref_probs = [_softmax(lg, temp) for lg, temp in zip(flat_logits, flat_temps)]
                    got_probs = adapter.read_probabilities(plan_state, logits)
                    self.assertEqual(len(got_probs), len(ref_probs))
                    for a, b in zip(got_probs, ref_probs):
                        self.assertEqual(len(a), len(b))
                        for x, y in zip(a, b):
                            self.assertLessEqual(abs(x - y), 1e-9, (name, trial, x, y))

                    ref_answers = S1.assemble(rqs, index, ref_probs)
                    got_answers = adapter.read(plan_state, logits)
                    self.assertIsInstance(got_answers, Answers)
                    self.assertEqual(got_answers.answers, ref_answers, (name, trial))
                    self.assertEqual(got_answers, ref_answers, (name, trial))
                    total_checks += 1
                total_rows += len(flat)
        self.assertGreater(total_rows, 0)
        self.assertEqual(total_checks, len(_plan_cases()) * 8)
