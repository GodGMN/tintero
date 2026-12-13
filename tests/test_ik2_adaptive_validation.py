"""CPU checks for grading Inkling's final channel and for concurrent request routing."""
from io import StringIO
import json
import unittest
from unittest.mock import patch

from ik2_adaptive_validation import FINAL, score
from ik2_adaptive_slots import main as slots
from ik2_draw_compare import compare


class ValidationTests(unittest.TestCase):
    def test_numeric(self):
        for text, finish, correct in (
                ("92", "stop", False),
                ("92" + FINAL + "#### 87", "stop", False),
                (FINAL + "no answer", "stop", False),
                (FINAL + "#### 92", "length", False),
                (FINAL + "83 - 27 + 36 = 92.<|end_message|> 7", "stop", True)):
            with self.subTest(text=text):
                self.assertEqual(score("numeric", "92", text, finish)[1], correct)

    def test_direct_answers(self):
        self.assertTrue(score("choice", "D", "(D).<|end_message|>", "stop")[1])
        self.assertFalse(score("choice", "D", "B or D", "stop")[1])
        self.assertTrue(score("retrieval", "red blue", "Red blue.", "stop")[1])
        self.assertFalse(score("retrieval", "red blue", "red blue green", "stop")[1])

    def test_draw_format(self):
        self.assertTrue(score("draw", None, "Pick blue<|end_message|>", "stop")[1])
        self.assertFalse(score("draw", None, "Pick blue", "length")[1])
        self.assertFalse(score("draw", None, "Pick red\nPick blue", "stop")[1])

    def test_paired_draws(self):
        stop = dict(answer="Pick red", finish="stop", ids=[33836, 150682, 200010], rounds=1)
        more = dict(answer="Pick red\nPick blue", finish="length", ids=[33836, 150682, 198], rounds=1)
        adaptive = {7: stop, 9: more}
        plain = {9: dict(stop, rounds=0), 7: dict(more, rounds=0)}
        result = compare(adaptive, plain)
        self.assertEqual((result["adaptive_only"], result["plain_only"]), (1, 1))
        self.assertEqual(result["adaptive"]["red"], dict(count=2, end_message=1, newline=1))
        with self.assertRaises(ValueError):
            compare(adaptive, {8: plain[7], 9: plain[9]})
        with self.assertRaises(ValueError):
            compare(adaptive, adaptive)

    def test_concurrent(self):
        argv = ["test", "--engine", "fake", "--draft", "df", "--preset", "fake"]
        cfg = json.dumps(dict(env={}, args=[], tokenizer="unused"))
        reply = "READY 4096 multi=8\n" + ("PP 1 1\n" + "".join(f"T {i} 7\nDONE {i} 1 20 1 1 stop\n"
                                                               for i in range(108, 100, -1))) * 4
        with patch("sys.argv", argv), patch("pathlib.Path.read_text", side_effect=[cfg, "question"]), \
                patch("ik2_adaptive_slots.Tokenizer.from_dir") as tokenizer, \
                patch("subprocess.Popen") as popen, patch("sys.stdout", new=StringIO()) as out:
            tokenizer.return_value.encode.return_value = [7]
            tokenizer.return_value.decode.return_value = "123456"
            server = popen.return_value.__enter__.return_value
            server.stdout, server.stdin = StringIO(reply), StringIO()
            server.wait.return_value = 0
            slots()
        rows = [json.loads(line) for line in out.getvalue().splitlines()]
        self.assertEqual(len({r["expected"] for r in rows}), 32)
        self.assertEqual([r["temperature"] for r in rows[:8]], [1, 0] * 4)
        self.assertEqual([r["temperature"] for r in rows[8:16]], [0, 1] * 4)


if __name__ == "__main__":
    unittest.main()
