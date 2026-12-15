import contextlib
import io
import unittest
from unittest.mock import Mock

from tools.qwen4_r9700 import measure_decode


class DecodeBenchmark(unittest.TestCase):
    def setUp(self):
        self.engine = Mock()
        self.engine.generate.side_effect = self.generate
        self.calls = []

    def generate(self, ids, limit, sampling, cancel):
        self.calls.append((len(ids), limit))
        self.assertEqual(sampling["temperature"], 0)
        self.engine.last = dict(reused=0, prompt_tokens=len(ids), generated=limit,
                                prompt_ms=5000, decode_ms=2000, drafts_accepted=4, drafts_offered=7)
        return list(range(limit))

    def test_only_times_tokens_after_the_first(self):
        with contextlib.redirect_stdout(io.StringIO()) as output:
            measure_decode(self.engine, [1], [2] * 4096, [3] * 32768)
        self.assertEqual(self.calls, [(4096, 65)] + [(n, 257) for n in (1, 4096, 32768) for _ in range(3)])
        self.assertEqual(output.getvalue().count("median 128.000 tok/s"), 3)
        self.assertEqual(output.getvalue().count("drafts accepted/offered 4/7"), 9)

    def test_rejects_changed_output_or_speculation(self):
        for field in ("token", "drafts_accepted", "drafts_offered"):
            def changed(*args):
                tokens = self.generate(*args)
                if len(self.calls) == 3:
                    if field == "token":
                        tokens[-1] += 1
                    else:
                        self.engine.last[field] += 1
                return tokens

            self.calls.clear()
            self.engine.generate.side_effect = changed
            with self.subTest(field=field), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "changed for python, run 2"):
                    measure_decode(self.engine, [1], [2])
