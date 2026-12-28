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

    def test_interior_reuse_and_cancelled_checkpoint(self):
        def reply(n, used, length=8):
            return "T 1\n" * length + f"DONE {length} {n} 1 1 length 0 0 {used} 42 100 0 0\n"

        def replay(data):
            engine = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(data))
            with patch("sys.stdout", new=io.StringIO()):
                check_cancelled_prefill(engine, [3, 5], 2, points=True)
            self.assertEqual(engine.stdin.getvalue().splitlines()[5], "STOP")

        stop = "PP 2 15\nPP 4 15\nDONE 0 15 1 0 cancel 0 0 0\n"
        data = (reply(15, 0) + reply(15, 15) + reply(15, 8) + reply(15, 15) + stop
                + reply(15, 0) + reply(15, 15) + reply(8, 4)
                + "".join(reply(2, 0, 1) * 2 + reply(n, 0) for n in (15, 15, 8))
                + reply(15, 8) + stop + reply(8, 8) * 2 + reply(15, 15))
        replay(data)
        # Rewinding the source on the second repeat loses its longer endpoint.
        with self.assertRaises(RuntimeError):
            replay(data.removesuffix(reply(15, 15)) + reply(15, 8))
        for bad in (data.replace("PP 4 15\n", ""), data.replace(" 8 42", " 4 42"),
                    data.replace(stop + reply(15, 0), stop + reply(15, 4)),
                    data.replace(reply(8, 4), reply(8, 8)), data.replace("T 1", "T 2", 1)):
            with self.assertRaises(RuntimeError):
                replay(bad)
