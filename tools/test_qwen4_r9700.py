import contextlib
import io
import unittest
from unittest.mock import Mock, patch

from tools.qwen4_r9700 import generate, measure_decode


class DecodeBenchmark(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.generate.side_effect = self.generate
        self.calls = []

    def generate(self, ids, limit, sampling, cancel):
        self.calls.append((len(ids), limit))
        self.assertEqual(sampling["temperature"], 0)
        self.engine.last = {"reused": 0, "prompt_tokens": len(ids), "generated": limit,
                            "prompt_ms": 5000, "decode_ms": 2000, "drafts_accepted": 4, "drafts_offered": 7}
        return list(range(limit))

    def test_only_times_tokens_after_the_first(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            measure_decode(self.engine, [1], [2] * 4096, [3] * 32768)
        self.assertEqual(self.calls, [(4096, 65)] + [(n, 257) for n in (1, 4096, 32768) for _ in range(3)])
        self.assertEqual(output.getvalue().count("median 128.000 tok/s"), 3)
        self.assertEqual(output.getvalue().count("drafts accepted/offered 4/7"), 9)

    def test_rejects_changed_output_or_speculation(self):
        for field in ("token", "drafts_accepted", "drafts_offered"):
            def changed(*args, field=field):
                tokens = self.generate(*args)
                if len(self.calls) == 3:
                    if field == "token":
                        tokens[-1] += 1
                    else:
                        self.engine.last[field] += 1
                return tokens

            self.calls.clear()
            self.engine.generate.side_effect = changed
            with (self.subTest(field=field), contextlib.redirect_stdout(io.StringIO()),
                  self.assertRaisesRegex(RuntimeError, "changed for python, run 2")):
                measure_decode(self.engine, [1], [2])

    def test_latency_rejects_zero_prompt_time(self):
        def missing_time(*args):
            tokens = self.generate(*args)
            self.engine.last["prompt_ms"] = 0
            return tokens

        self.engine.generate.side_effect = missing_time
        with (contextlib.redirect_stdout(io.StringIO()),
              self.assertRaisesRegex(RuntimeError, "Invalid prefill time for python, run 1")):
            measure_decode(self.engine, [1], [2], latency=True)

    def test_latency_uses_only_delivered_tokens(self):
        self.engine.last = {"reused": 0, "prompt_tokens": 1, "generated": 3}
        self.engine.generate.side_effect = lambda *args: iter([None, 42, 0, None, 1])
        with patch("tools.qwen4_r9700.time.monotonic_ns", side_effect=[1000000000, 1003000000, 1011000000]), \
                patch("tools.qwen4_r9700.storage_read_bytes", side_effect=[4096, 16384]):
            tokens, timing = generate(self.engine, [1], 3, latency=True)
        self.assertEqual(tokens, [42, 0, 1])
        self.assertEqual(timing["max_gap_ms"], 8)
        self.assertEqual(timing["decode_read_bytes"], 12288)
        self.assertNotIn("max_gap_ms", self.engine.last)

    def test_first_vs_repeats_without_process_counters(self):
        def slower_first(*args):
            tokens = self.generate(*args)
            if len(self.calls) in (2, 5):
                self.engine.last["decode_ms"] = 4000
                self.engine.last["prompt_ms"] = 10000
            return tokens

        self.engine.generate.side_effect = slower_first
        with patch("tools.qwen4_r9700.storage_read_bytes", return_value=None), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            measure_decode(self.engine, [1], [2], latency=True)
        self.assertEqual(output.getvalue().count("first vs repeats -50.00%"), 2)
        self.assertEqual(output.getvalue().count("process reads n/a"), 6)
        self.assertIn("prose prefill first 0.100 tok/s, repeat mean 0.200 tok/s", output.getvalue())
