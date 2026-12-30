from __future__ import annotations

import itertools
import json
import unittest
from dataclasses import replace

from serve.memory.policy import MAX_AGE_NS, Admission, Offer, decide, replay, trace


class PolicyTest(unittest.TestCase):
    def setUp(self):
        self.base = Offer("original", {"gpu/0": 100, "ram": 40}, {"gpu/0": 20}, 5000, 100)
        self.alt = Offer("candidate", {"gpu/0": 80, "ram": 55}, {"gpu/0": 30, "ram": 5}, 3000, 150)
        self.request = Admission("test", {"gpu/0": 120, "ram": 60}, (self.base, self.alt), 0, "evaluated")

    def test_return_peak_by_physical_pool(self):
        chosen = decide(self.request)
        self.assertEqual(chosen.selected, "candidate")
        self.assertEqual(chosen.reservation, {"gpu/0": 120, "ram": 60})
        # The candidate alone would fit. The original, when needed, would not.
        decision = decide(replace(self.request, available={"gpu/0": 119, "ram": 65}))
        self.assertFalse(decision.admitted)
        self.assertEqual(decision.selected, "original")
        self.assertEqual(decision.reservation, {})
        self.assertIn("short:gpu/0", decision.rejected["candidate"])

    def test_quality_age_latency_and_uncertainty(self):
        self.assertEqual(decide(replace(self.request, quality="original")).selected, "original")
        self.assertFalse(decide(replace(self.request, age_ns=MAX_AGE_NS)).admitted)
        self.assertTrue(decide(replace(self.request, age_ns=MAX_AGE_NS-1)).admitted)
        self.assertFalse(decide(replace(self.request, latency_us=3149)).admitted)
        self.assertEqual(decide(replace(self.request, latency_us=3150)).selected, "candidate")
        base = replace(self.base, expected_us=4300)
        for error, name in [(1001, "original"), (1000, "original"), (999, "candidate")]:
            req = replace(self.request, offers=(base, replace(self.alt, error_us=error)))
            self.assertEqual(decide(req).selected, name)
        blocked = replace(self.base, blocked=("bad_model",))
        self.assertFalse(decide(replace(self.request, offers=(blocked, self.alt))).admitted)

    def test_missing_secondary_or_disk_not_interchangeable(self):
        for resource in ("disk/259:3", "gpu/1"):
            alt = replace(self.alt, steady={**self.alt.steady, resource: 20})
            for available in (None, 0, 19, 20):
                pools = {**self.request.available, "ram": 200000}
                if available is not None:
                    pools[resource] = available
                d = decide(replace(self.request, available=pools, offers=(self.base, alt)))
                self.assertEqual(d.selected, "candidate" if available == 20 else "original")
                if available is None:
                    self.assertIn("unknown:" + resource, d.rejected["candidate"])

    def test_cannot_buy_compatibility_and_order_independence(self):
        for offers in itertools.permutations((
                self.alt, replace(self.alt, name="wrong", expected_us=1, blocked=("device",)),
                replace(self.alt, name="faster", expected_us=2999))):
            self.assertEqual(decide(replace(self.request, offers=(self.base, *offers))).selected, "faster")

    def test_trace_does_not_execute_or_trust_saved_decision(self):
        original = trace(self.request)
        saved = json.loads(json.dumps(original))
        saved["decision"] = {"selected": "some_other_option"}
        self.assertEqual(replay(saved), original)
        saved["request"]["available"]["ram"] = 59
        self.assertEqual(replay(saved)["decision"]["selected"], "original")
        saved["request"]["offers"][0]["command"] = "unused"
        with self.assertRaises(ValueError):
            replay(saved)
        for reason in ("", "a b", "a" * 64):
            with self.assertRaises(ValueError):
                replace(self.alt, blocked=(reason,))

    def test_strict_data(self):
        for n in (-1, 0.1, True, 2**65, float("nan"), "1000"):
            with self.assertRaises(ValueError):
                replace(self.request, age_ns=n)
            with self.assertRaises(ValueError):
                replace(self.alt, steady={"ram": n})
        for offers in ((), (self.alt,), (self.base, self.base)):
            with self.assertRaises(ValueError):
                replace(self.request, offers=offers)
        with self.assertRaises(ValueError):
            replace(self.base, staging={"missing": 1})
        with self.assertRaises(ValueError):
            replace(self.request, quality="unchecked")

    def test_bounds_and_stable_replay(self):
        with self.assertRaises(ValueError):
            replace(self.base, expected_us=(1 << 63) - 1)
        with self.assertRaises(ValueError):
            replace(self.base, steady={"gpu/0": (1 << 63) - 1})
        with self.assertRaises(ValueError):
            replace(self.request, offers=(self.base, object()))
        with self.assertRaises(ValueError):
            replace(self.request, offers=(self.base,) + tuple(
                replace(self.alt, name="opt" + str(i)) for i in range(64)))
        alt = replace(self.alt, steady={"ram": 55, "gpu/0": 80})
        req = replace(self.request, available={}, offers=(self.base, alt))
        record = trace(req)
        self.assertEqual(replay(json.loads(json.dumps(record, sort_keys=True))), record)

    def test_transfer_tie_then_name(self):
        options = [replace(self.alt, name=name, counters={"transfer_bytes": n})
                   for name, n in [("alpha", 300), ("charlie", 200), ("bravo", 200)]]
        for order in itertools.permutations(options):
            d = decide(replace(self.request, offers=(self.base, *order)))
            self.assertEqual(d.selected, "bravo")
            self.assertEqual(d.reservation, {"ram": 60, "gpu/0": 120})
