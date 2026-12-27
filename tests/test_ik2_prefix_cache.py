"""Exercise the untagged --serve cancellation check without loading weights."""
import io
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ik2_prefix_cache import check_cancelled_prefill


def transcript(extra="", cached=17):
    def done(n, prompt, reused=0):
        return "T 9\n" * n + f"DONE {n} {prompt} 2.0 1.0 length 0 0 {reused}{extra}\n"

    return (done(4, 14) + "PP 2 15\nPP 4 15\n" + f"DONE 0 15 1.0 0.0 cancel 0 0 0{extra}\n"
            + done(2, 2) + done(8, 18, cached) + done(1, 2) + done(1, 2) + done(8, 18))


class CancelledPrefillTests(unittest.TestCase):
    def replay(self, data):
        engine = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(data))
        with patch("sys.stdout", new=io.StringIO()):
            check_cancelled_prefill(engine, [3, 5], 2)
        return [s.split()[0] for s in engine.stdin.getvalue().splitlines()]

    def test_reuse_precedes_optional_fields(self):
        for extra in ("", " 12 23 5.5 0.0", " 12 23 5.5 8.0 3", " shared=2 tier=ram"):
            with self.subTest(extra=extra):
                self.assertEqual(self.replay(transcript(extra)), ["GEN", "GEN", "STOP"] + ["GEN"] * 5)

    def test_rejects_missing_reuse_tagged_done_and_short_output(self):
        for data in (transcript().replace("length 0 0 0", "length", 1),
                     transcript().replace("DONE 4", "DONE 7 4", 1),
                     transcript().replace("T 9\n", "", 1),
                     transcript().replace("PP 2 15\nPP 4 15\n", ""),
                     transcript(" 17 20 1.0 17", cached=0)):
            with self.subTest(data=data), self.assertRaises(RuntimeError):
                self.replay(data)
