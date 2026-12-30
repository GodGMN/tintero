"""Row limit counts scoring rows, not slots; bounded adapter caches."""

import unittest

from serve.systemone.adapter import DecisionAdapter
from serve.systemone.api import handle_systemone
from serve.systemone.fake_backend import FakeBackend
from serve.systemone.registry import ModelRegistry
from serve.systemone.types import ScoreRequest, ScoreRow


class _JointAdapter(DecisionAdapter):
    """Packs every question into one row, one slot per question."""

    def __init__(self, max_rows):
        self.max_rows = max_rows

    def capabilities(self):
        return {
            "question_types": ["noul"],
            "question_keys": {"noul": ["type", "instructions"]},
            "joint": True,
            "limits": {"max_rows": self.max_rows},
        }

    def plan(self, request):
        n = len(request.questions)
        row = ScoreRow(suffix_ids=list(range(100, 100 + n)), slots=list(range(1, n + 1)),
                       candidate_ids=[[1, 2]] * n)
        return ScoreRequest(prefix_ids=[1], rows=[row]), [q.id for q in request.questions]

    def read(self, plan_state, logits):
        return {qid: {"answer": True} for qid in plan_state}


class RowLimitTest(unittest.TestCase):
    def _call(self, max_rows):
        reg = ModelRegistry().register("joint", lambda: _JointAdapter(max_rows))
        body = {
            "model": "joint",
            "state": "s",
            "questions": {"a": {"type": "noul", "instructions": "x"},
                          "b": {"type": "noul", "instructions": "y"}},
            "options": {"independent": False},
        }
        return handle_systemone(body, reg, FakeBackend())

    def test_one_row_with_two_slots_fits_max_rows_1(self):
        status, payload = self._call(1)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["x_tintero"]["rows"], 1)


class DeciderJointRowLimitTest(unittest.TestCase):
    def _call(self, max_rows, independent):
        from serve.test_systemone_common import make_tiny_adapter

        adapter = make_tiny_adapter(limits={"max_rows": max_rows})
        reg = ModelRegistry().register("decider-2b", lambda: adapter)
        body = {
            "model": "decider-2b",
            "state": "s",
            "questions": {"a": {"type": "noul", "instructions": "x"},
                          "b": {"type": "noul", "instructions": "y"}},
            "options": {"independent": independent},
        }
        return handle_systemone(body, reg, FakeBackend())

    def test_joint_request_counts_one_packed_row(self):
        status, payload = self._call(1, False)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["x_tintero"]["rows"], 1)

    def test_independent_request_still_counts_each_row(self):
        status, payload = self._call(1, True)
        self.assertEqual(status, 413, payload)


class DeciderOptionCacheTest(unittest.TestCase):
    def test_option_cache_is_bounded(self):
        from serve.systemone.adapters import decider
        from serve.test_systemone_common import make_tiny_adapter

        adapter = make_tiny_adapter()
        for i in range(decider.OPT_CACHE_MAX + 50):
            adapter._enc_opt(f"option {i}")
        self.assertEqual(len(adapter._opt_cache), decider.OPT_CACHE_MAX)
        self.assertNotIn("option 0", adapter._opt_cache)
        self.assertIn(f"option {decider.OPT_CACHE_MAX + 49}", adapter._opt_cache)


if __name__ == "__main__":
    unittest.main()
