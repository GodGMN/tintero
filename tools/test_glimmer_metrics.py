import unittest

from tools.glimmer import draft_metrics


class GlimmerMetrics(unittest.TestCase):
    def test_aggregate_by_round_and_proposal(self):
        rows = [dict(decode_tokens=10, accepted=8, offered=24),
                dict(decode_tokens=6, accepted=2, offered=8)]
        metrics = draft_metrics(iter(rows))
        self.assertEqual(metrics["verification_rounds"], 6)
        self.assertEqual(metrics["tokens_per_round"], 16 / 6)
        self.assertEqual(metrics["acceptance_per_proposal"], 10 / 32)

    def test_single_target_step_has_no_proposals(self):
        metrics = draft_metrics([dict(decode_tokens=1, accepted=0, offered=0)])
        self.assertEqual(metrics["verification_rounds"], 1)
        self.assertEqual(metrics["tokens_per_round"], 1)
        self.assertIsNone(metrics["acceptance_per_proposal"])
