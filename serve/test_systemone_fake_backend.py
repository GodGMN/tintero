"""FakeBackend tests: determinism, shape, and end-to-end handle_systemone.

Uses only the tiny deterministic tokenizer adapter, so these tests run in the
clean CI venv without tokenizers/decider-ai/the pinned model directory.
"""

from __future__ import annotations

import json
import unittest

from serve.systemone.api import handle_systemone
from serve.systemone.backend import DecisionBackend
from serve.systemone.fake_backend import FakeBackend
from serve.systemone.registry import ModelRegistry
from serve.systemone.tokens import row_sequence, unique_tokens, unique_tokens_for_rows
from serve.systemone.types import ParsedRequest, Question, ScoreRequest, ScoreRow
from serve.test_systemone_common import make_tiny_adapter


QUESTIONS = {
    "dept": {
        "type": "choice",
        "instructions": "Which department?",
        "criteria": {"billing": "charges", "technical": "api", "sales": None},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent?",
        "criteria": ["none", "low", "high"],
    },
    "refund": {
        "type": "noul",
        "instructions": "Does the user ask for a refund?",
        "criteria": {"true": "money back", "false": "other"},
    },
    "wide": {
        "type": "choice",
        "instructions": "Which label?",
        "criteria": {f"L{j}": (None if j % 2 else f"label {j}") for j in range(12)},
    },
}


class FakeBackendTest(unittest.TestCase):
    def test_fake_backend_is_deterministic_and_marks_simulated(self):
        backend = FakeBackend()
        self.assertEqual(backend.describe().get("name"), "fake")
        self.assertIs(backend.describe().get("simulated"), True)
        self.assertIsInstance(backend.describe().get("max_context"), int)
        self.assertGreater(backend.describe()["max_context"], 0)
        prefix = [1, 2, 3]
        request = ScoreRequest(
            prefix_ids=prefix,
            rows=[
                ScoreRow(suffix_ids=[4], slots=[3], candidate_ids=[[10, 11, 12]], prefix_ids=prefix),
                ScoreRow(suffix_ids=[5, 6], slots=[4], candidate_ids=[[20, 21]], prefix_ids=prefix),
            ],
            state_tokens=3,
            state_tokens_used=3,
            state_truncated=False,
        )
        a = backend.score(request)
        b = backend.score(request)
        self.assertEqual(a, b)
        self.assertEqual([len(row) for row in a], [1, 1])
        self.assertEqual([len(row[0]) for row in a], [3, 2])
        for row in a:
            for slot in row:
                for value in slot:
                    self.assertIsInstance(value, float)
                    self.assertGreaterEqual(value, -4.0)
                    self.assertLessEqual(value, 4.0)

        changed_ids = ScoreRequest(
            rows=[ScoreRow(suffix_ids=[9], slots=[3], candidate_ids=[[10, 11, 12]])],
            prefix_ids=prefix,
        )
        other = backend.score(changed_ids)[0][0]
        self.assertNotEqual(other, a[0][0])
        changed_cands = ScoreRequest(
            rows=[ScoreRow(suffix_ids=[4], slots=[3], candidate_ids=[[10, 11, 99]])],
            prefix_ids=prefix,
        )
        cand_other = backend.score(changed_cands)[0][0]
        self.assertEqual(cand_other[0], a[0][0][0])
        self.assertEqual(cand_other[1], a[0][0][1])
        self.assertNotEqual(cand_other[2], a[0][0][2])

    def test_fake_backend_rejects_mismatched_row_shape(self):
        backend = FakeBackend()
        bad = ScoreRequest(
            prefix_ids=[],
            rows=[ScoreRow(suffix_ids=[1], slots=[0, 1], candidate_ids=[[2]])],
        )
        with self.assertRaises(ValueError):
            backend.score(bad)

    def test_fake_backend_custom_max_context(self):
        backend = FakeBackend(max_context=123)
        self.assertEqual(backend.describe()["max_context"], 123)
        with self.assertRaises(ValueError):
            FakeBackend(max_context=0)


class FakeBackendEndToEndTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = make_tiny_adapter()
        cls.registry = ModelRegistry().register("decider-2b", lambda: cls.adapter)

    def _questions_payload(self):
        return json.loads(json.dumps(QUESTIONS))

    def _assert_e2e(self, state):
        backend = FakeBackend()
        body = {
            "model": "decider-2b",
            "state": state,
            "questions": self._questions_payload(),
            "options": {"independent": True, "abstain_below": 0.0, "max_state_tokens": 32768},
        }
        status, payload = handle_systemone(body, self.registry, {"decider-2b": backend})
        self.assertEqual(status, 200, payload)
        json.dumps(payload)
        self.assertEqual(payload["model"], "decider-2b")
        self.assertEqual(set(payload["answers"]), set(QUESTIONS))

        dept = payload["answers"]["dept"]
        self.assertEqual(dept["type"], "choice")
        self.assertIn(dept["choice"], QUESTIONS["dept"]["criteria"])
        self.assertEqual(set(dept["probabilities"]), set(QUESTIONS["dept"]["criteria"]))
        self.assertGreaterEqual(dept["confidence"], 0.0)
        self.assertLessEqual(dept["confidence"], 1.0)
        self.assertIn("x_p_max", dept)

        urgency = payload["answers"]["urgency"]
        self.assertEqual(urgency["type"], "score")
        self.assertEqual(set(urgency["probabilities"]), {"0", "1", "2"})
        self.assertEqual(set(urgency["level_fit"]), {"0", "1", "2"})
        self.assertGreaterEqual(urgency["fit_mass"], 0.0)
        self.assertEqual(urgency["legend"], {"0": "none", "1": "low", "2": "high"})

        refund = payload["answers"]["refund"]
        self.assertEqual(set(refund), {"type", "noul"})
        self.assertEqual(refund["type"], "noul")
        self.assertGreaterEqual(refund["noul"], 0.0)
        self.assertLessEqual(refund["noul"], 1.0)

        # 1 choice + 3 isolated score rows + 1 noul + 1 wide choice = 6 rows
        xt = payload["x_tintero"]
        self.assertEqual(xt["rows"], 6)
        self.assertEqual(xt["backend"], "fake")
        self.assertIs(xt["simulated"], True)
        self.assertEqual(xt["model_version_label"], "tiny-v1")
        for identity_key in ("config_sha256", "tokenizer_sha256"):
            self.assertIn(identity_key, xt)
        self.assertGreaterEqual(xt["latency_ms"], 0.0)
        self.assertGreaterEqual(xt["plan_ms"], 0.0)
        self.assertGreaterEqual(xt["score_ms"], 0.0)
        for key in ("state_tokens", "state_tokens_used"):
            self.assertIsInstance(xt[key], int)
        self.assertIsInstance(xt["state_truncated"], bool)
        self.assertEqual(payload["usage"]["output_tokens"], 0)

        request = ParsedRequest(
            model="decider-2b",
            state=state,
            questions=tuple(
                Question(
                    id=qid,
                    type=spec["type"],
                    instructions=spec.get("instructions", ""),
                    criteria=spec.get("criteria"),
                    isolated=bool(spec.get("isolated", True)),
                )
                for qid, spec in QUESTIONS.items()
            ),
            independent=True,
            max_state_tokens=32768,
        )
        score_request, _ = self.adapter.plan(request)
        self.assertEqual(len(score_request.rows), 6)
        expected_tokens = unique_tokens_for_rows(score_request.prefix_ids, score_request.rows)
        self.assertEqual(
            expected_tokens,
            unique_tokens([row_sequence(score_request.prefix_ids, row) for row in score_request.rows]),
        )
        self.assertEqual(payload["usage"]["input_tokens"], expected_tokens)
        self.assertGreater(len(score_request.prefix_ids), 0)
        for row in score_request.rows:
            self.assertIs(row.prefix_ids, score_request.prefix_ids)

        status2, payload2 = handle_systemone(body, self.registry, backend)
        self.assertEqual(status2, 200)
        self.assertEqual(payload2["answers"], payload["answers"])
        self.assertEqual(payload2["usage"], payload["usage"])

    def test_fake_backend_end_to_end_text_state(self):
        self._assert_e2e("customer charged twice")

    def test_fake_backend_end_to_end_json_state(self):
        self._assert_e2e({"ticket": {"id": 5}, "rows": [{"v": j} for j in range(9)]})

    def test_fake_backend_end_to_end_joint_rows(self):
        backend = FakeBackend()
        body = {
            "model": "decider-2b",
            "state": "customer charged twice",
            "questions": self._questions_payload(),
            "options": {"independent": False},
        }
        status, payload = handle_systemone(body, self.registry, {"decider-2b": backend})
        self.assertEqual(status, 200, payload)
        self.assertEqual(set(payload["answers"]), set(QUESTIONS))
        # joint mode disables isolated score levels: 1 row with 4 slots
        self.assertEqual(payload["x_tintero"]["rows"], 1)
        urgency = payload["answers"]["urgency"]
        self.assertEqual(urgency["type"], "score")
        self.assertNotIn("level_fit", urgency)
        self.assertEqual(set(urgency["probabilities"]), {"0", "1", "2"})

        request = ParsedRequest(
            model="decider-2b",
            state="customer charged twice",
            questions=tuple(
                Question(
                    id=qid,
                    type=spec["type"],
                    instructions=spec.get("instructions", ""),
                    criteria=spec.get("criteria"),
                    isolated=bool(spec.get("isolated", True)),
                )
                for qid, spec in QUESTIONS.items()
            ),
            independent=False,
        )
        score_request, _ = self.adapter.plan(request)
        self.assertEqual(len(score_request.rows), 1)
        self.assertEqual(len(score_request.rows[0].slots), 4)
        self.assertEqual(
            payload["usage"]["input_tokens"],
            len(score_request.prefix_ids) + len(score_request.rows[0].suffix_ids),
        )

    def test_recording_backend_sees_shared_prefix_rows(self):
        seen = []

        class RecordingBackend(DecisionBackend):
            def __init__(self):
                self.inner = FakeBackend()

            def describe(self):
                return {"name": "recording", "simulated": True, "max_context": 100000}

            def score(self, request):
                seen.append(request)
                return self.inner.score(request)

        body = {
            "model": "decider-2b",
            "state": "hello",
            "questions": {"flag": {"type": "noul", "instructions": "Is it hello?"}},
        }
        status, payload = handle_systemone(body, self.registry, RecordingBackend())
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(seen), 1)
        req = seen[0]
        self.assertEqual(len(req.rows), 1)
        row = req.rows[0]
        self.assertEqual(len(row.slots), 1)
        self.assertEqual(len(row.candidate_ids), 1)
        self.assertEqual(len(row.candidate_ids[0]), 2)
        self.assertGreater(len(req.prefix_ids), 0)
        self.assertGreater(len(row.suffix_ids), 0)
        self.assertEqual(row.ids, req.prefix_ids + row.suffix_ids)
        self.assertEqual(row.ids[row.slots[0]], row.ids[-1])
        self.assertEqual(payload["answers"]["flag"], {"type": "noul", "noul": payload["answers"]["flag"]["noul"]})


if __name__ == "__main__":
    unittest.main()
