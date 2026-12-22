import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_kv_bench as bench


class Text:
    def encode(self, text, **kwargs):
        return list(text)

    def render(self, messages, **kwargs):
        return messages[0]["content"]


class KVPrompts(unittest.TestCase):
    def setUp(self):
        with patch.object(bench, "gguf_frontend", return_value=(Text(), Text())):
            self.prompt, _ = bench.prompt_factory(None)

    def test_token_parity(self):
        self.assertIsNone(bench.divergence([3, 5], [3, 5]))
        self.assertEqual(bench.divergence([3, 5], [3, 9]), 2)
        self.assertEqual(bench.divergence([3, 5], [3]), 2)

    def test_increments(self):
        prev = []
        for size in bench.STAGES:
            ids, codes = self.prompt(size)
            self.assertEqual(len(ids), size * 1024)
            # Even replay of the entire final 2K tile fits the cap.
            boundary = max(0, len(prev) - 2048)
            self.assertEqual(prev[:boundary], ids[:boundary])
            self.assertLessEqual(len(ids) - boundary, 120000)
            self.assertEqual(len(codes), 3 if size in bench.SIZES else 0)
            for code in codes:
                self.assertIn("sample number " + code, "".join(ids))
            prev = ids

    def test_conversations(self):
        inputs, answers = zip(*(self.prompt(8, i) for i in range(4)))
        self.assertEqual(len(set(map(tuple, answers))), 4)
        for i in range(1, 4):
            self.assertEqual(inputs[i][:-2048], inputs[0][:-2048])
            self.assertNotEqual(inputs[i][-2048:], inputs[0][-2048:])
            other, _ = self.prompt(8, i, independent=True)
            self.assertNotEqual(other[:2048], inputs[0][:2048])


if __name__ == "__main__":
    unittest.main()
