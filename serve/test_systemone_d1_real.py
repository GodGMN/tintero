"""Black-box invariant tests for the d1 adapter against a real tokenizer."""

from __future__ import annotations

import math
import os
import unittest

from serve.systemone.adapters.d1 import D1Adapter
from serve.systemone.types import ParsedRequest, Question, SetScoreRequest
from serve.test_systemone_set_common import (
    d1_model_dir,
    real_d1_available,
)


@unittest.skipUnless(
    real_d1_available(),
    "TINTERO_D1_MODEL_DIR with tokenizer.json/config.json and tokenizers are required",
)
class RealD1InvariantTest(unittest.TestCase):
    def test_construction_and_real_tokenizer_invariants(self):
        model_dir = d1_model_dir()
        self.assertIsNotNone(model_dir)
        adapter = D1Adapter(model_dir)
        description = adapter.describe()
        self.assertEqual(description["name"], "d1")
        self.assertEqual(description["readout"], "set")

        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        special_literals = [
            "<|im_start|>",
            "<|im_end|>",
            "<" + "think>",
            "</" + "think>",
        ]
        for literal in special_literals:
            encoding = tokenizer.encode(literal, add_special_tokens=False)
            self.assertEqual(len(encoding.ids), 1, literal)

        request_one = ParsedRequest(
            model="d1-2b",
            state="hello",
            questions=(Question("q", "noul", "Is it urgent?"),),
        )
        score_one, _ = adapter.plan(request_one)
        self._check_plan_invariants(adapter, request_one, score_one)

        mixed_questions = (
            Question("flag", "noul", "Is it urgent?"),
            Question(
                "dept",
                "choice",
                "Which department?",
                {"billing": "charges", "technical": None},
            ),
            Question(
                "multi",
                "choice",
                "Which apply?",
                {"billing": "charges", "shipping": None},
                params={"multiple": True},
            ),
            Question("sev", "score", "How severe?", ["low", "medium", "high"]),
        )
        request_two = ParsedRequest(
            model="d1-2b",
            state={"ticket": {"id": 7, "note": "café"}},
            questions=mixed_questions,
        )
        score_two, state_two = adapter.plan(request_two)
        self._check_plan_invariants(adapter, request_two, score_two)

        request_three = ParsedRequest(
            model="d1-2b",
            state="state",
            questions=(
                Question("a", "noul", "Is it first?"),
                Question("b", "noul", "Is it second?"),
                Question("c", "noul", "Is it third?"),
            ),
        )
        score_three, _ = adapter.plan(request_three)
        self._check_plan_invariants(adapter, request_three, score_three)

        logits = []
        for set_index, row in enumerate(score_two.sets):
            set_logits = []
            for slot_index, candidates in enumerate(row.candidate_ids):
                set_logits.append(
                    [
                        ((set_index * 7 + slot_index * 11 + position * 13) % 17 - 8) / 3.0
                        for position in range(len(candidates))
                    ]
                )
            logits.append(set_logits)

        answers = adapter.read(state_two, logits)
        self.assertEqual(list(answers.keys()), [q.id for q in mixed_questions])
        for question in mixed_questions:
            answer = answers[question.id]
            if question.type == "noul":
                self.assertEqual(list(answer.keys()), ["type", "noul"])
                self.assertEqual(answer["type"], "noul")
                self.assertIsInstance(answer["noul"], float)
                self.assertGreaterEqual(answer["noul"], 0.0)
                self.assertLessEqual(answer["noul"], 1.0)
            elif question.type == "choice" and not question.params.get("multiple", False):
                labels = list(question.criteria.keys())
                self.assertEqual(
                    list(answer.keys()),
                    ["type", "choice", "confidence", "probabilities"],
                )
                self.assertEqual(answer["type"], "choice")
                self.assertIn(answer["choice"], labels)
                self.assertEqual(list(answer["probabilities"].keys()), labels)
                self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0, places=9)
                self.assertAlmostEqual(
                    answer["confidence"],
                    answer["probabilities"][answer["choice"]],
                    places=12,
                )
                for probability in answer["probabilities"].values():
                    self.assertGreaterEqual(probability, 0.0)
                    self.assertLessEqual(probability, 1.0)
            elif question.type == "choice":
                labels = list(question.criteria.keys())
                self.assertEqual(
                    list(answer.keys()), ["type", "choices", "probabilities"]
                )
                self.assertEqual(answer["type"], "choice")
                self.assertEqual(list(answer["probabilities"].keys()), labels)
                for probability in answer["probabilities"].values():
                    self.assertTrue(math.isfinite(probability))
                self.assertEqual(
                    answer["choices"],
                    [
                        label
                        for label in labels
                        if answer["probabilities"][label] >= 0.5
                    ],
                )
            else:
                levels = len(question.criteria)
                self.assertEqual(
                    list(answer.keys()),
                    ["type", "score", "confidence", "probabilities", "legend"],
                )
                self.assertEqual(answer["type"], "score")
                self.assertEqual(
                    answer["legend"],
                    {str(i): question.criteria[i] for i in range(levels)},
                )
                self.assertEqual(
                    list(answer["probabilities"].keys()),
                    [str(i) for i in range(levels)],
                )
                self.assertAlmostEqual(sum(answer["probabilities"].values()), 1.0, places=9)
                self.assertAlmostEqual(
                    answer["confidence"], max(answer["probabilities"].values()), places=12
                )
                self.assertIsInstance(answer["score"], float)
                self.assertGreaterEqual(answer["score"], 0.0)
                self.assertLessEqual(answer["score"], float(levels - 1))

    def _check_plan_invariants(self, adapter, request, score_request):
        self.assertIsInstance(score_request, SetScoreRequest)
        prefix_ids = score_request.prefix_ids
        self.assertGreater(len(prefix_ids), 0)
        self.assertEqual(score_request.state_tokens, len(prefix_ids))
        self.assertEqual(score_request.state_tokens_used, len(prefix_ids))
        self.assertFalse(score_request.state_truncated)

        questions = list(request.questions)
        set_size = adapter.describe()["d1_set_size"]
        expected_sets = (len(questions) + set_size - 1) // set_size
        self.assertEqual(len(score_request.sets), expected_sets)

        for set_index, row in enumerate(score_request.sets):
            self.assertEqual(row.prefix_ids, prefix_ids)
            chunk = questions[set_index * set_size : (set_index + 1) * set_size]
            self.assertEqual(len(row.q_lens), len(chunk))
            self.assertTrue(all(length > 0 for length in row.q_lens))
            self.assertEqual(sum(row.q_lens), len(row.suffix_ids))
            self.assertEqual(len(row.slots), len(row.candidate_ids))
            self.assertTrue(
                all(a < b for a, b in zip(row.slots, row.slots[1:]))
            )
            total_tokens = len(prefix_ids) + len(row.suffix_ids)
            for slot in row.slots:
                self.assertGreaterEqual(slot, 0)
                self.assertLess(slot, total_tokens)
            for candidates in row.candidate_ids:
                self.assertGreater(len(candidates), 0)
                self.assertEqual(len(candidates), len(set(candidates)))

            slot_cursor = 0
            token_cursor = len(prefix_ids)
            for question, q_len in zip(chunk, row.q_lens):
                multiple = question.type == "choice" and bool(
                    question.params.get("multiple", False)
                )
                slot_count = len(question.criteria) if multiple else 1
                question_slots = row.slots[slot_cursor : slot_cursor + slot_count]
                self.assertEqual(len(question_slots), slot_count)
                self.assertEqual(question_slots[-1], token_cursor + q_len - 1)
                slot_cursor += slot_count
                token_cursor += q_len
            self.assertEqual(slot_cursor, len(row.slots))


if __name__ == "__main__":
    unittest.main()
