import json
import unittest

from tools.spec_metrics import PREFIX, summarize


def line(emitted, modes, engine="ik2", path="serve"):
    return PREFIX + json.dumps(dict(version=1, engine=engine, path=path, emitted=emitted, modes=modes))


class SpecMetricsTest(unittest.TestCase):
    def test_merge_uses_token_totals_and_decided_positions(self):
        first = dict(rounds=2, zero_proposal_rounds=0, full_accept_rounds=1, censored_rounds=0,
                     emitted_accepted=2, emitted_target=2, draft_ms=12, verify_ms=24,
                     proposed=[2, 1], accepted=[1, 1], first_reject=[1, 0])
        second = dict(rounds=1, zero_proposal_rounds=0, full_accept_rounds=0, censored_rounds=1,
                      emitted_accepted=1, emitted_target=0, draft_ms=3, verify_ms=6,
                      proposed=[1, 1, 1], accepted=[1, 0, 0], first_reject=[0, 0, 0])

        group = summarize(["other log\n", line(5, {"dflash2": first}), line(3, {"dflash2": second}),
                           line(2, {})])["ik2/serve"]
        mode = group["modes"]["dflash2"]
        self.assertEqual((group["requests"], group["emitted"], group["emitted_outside_windows"]), (3, 10, 5))
        self.assertEqual(mode["proposed"], [3, 2, 1])
        self.assertEqual(mode["accepted"], [2, 1, 0])
        self.assertEqual(mode["first_reject_per_decision_by_position"], [1 / 3, 0, None])
        self.assertEqual(mode["acceptance_per_proposal"], 3 / 6)
        self.assertEqual(mode["acceptance_per_decision"], 3 / 4)
        self.assertEqual(mode["draft_ms_per_window_token"], 3)
        self.assertEqual(mode["verify_ms_per_window_token"], 6)
        self.assertEqual(group["draft_ms_per_request_token"], 1.5)

    def test_zero_denominators_and_paths(self):
        empty_round = dict(rounds=1, zero_proposal_rounds=1, full_accept_rounds=0, censored_rounds=0,
                           emitted_accepted=0, emitted_target=0, draft_ms=1, verify_ms=2,
                           proposed=[], accepted=[], first_reject=[])
        result = summarize([line(0, {"mtp": empty_round}, "qwen4"),
                            line(2, {}, "ik2", "batch"),
                            line(4, {}, "nemochonk", "serve")])
        mode = result["qwen4/serve"]["modes"]["mtp"]
        self.assertIsNone(mode["acceptance_per_proposal"])
        self.assertIsNone(mode["draft_ms_per_window_token"])
        self.assertIsNone(result["qwen4/serve"]["verify_ms_per_request_token"])
        self.assertEqual(result["ik2/batch"]["verify_ms_per_request_token"], 0)
        self.assertEqual(result["nemochonk/serve"]["emitted"], 4)

    def test_inconsistent_emission_counts_are_rejected(self):
        mode = dict(rounds=1, zero_proposal_rounds=1, full_accept_rounds=0, censored_rounds=0,
                    emitted_accepted=0, emitted_target=1, draft_ms=0, verify_ms=2,
                    proposed=[], accepted=[], first_reject=[])
        with self.assertRaisesRegex(ValueError, "record on line 2"):
            summarize(["other log\n", line(0, {"dflash2": mode}, "qwen4", "cli")])

    def test_request_total_is_counted_once_with_multiple_modes(self):
        mode = dict(rounds=1, zero_proposal_rounds=0, full_accept_rounds=1, censored_rounds=0,
                    emitted_accepted=1, emitted_target=1, draft_ms=2, verify_ms=4,
                    proposed=[1], accepted=[1], first_reject=[0])
        group = summarize([line(5, {"dflash2": mode, "adaptive_suffix": mode})])["ik2/serve"]
        self.assertEqual((group["requests"], group["emitted"], group["emitted_outside_windows"]), (1, 5, 1))
        self.assertEqual(group["draft_ms_per_request_token"], 4 / 5)
