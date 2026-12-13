"""CPU checks for matched-process generation and prefill comparisons."""
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest

from ik2_repeat_compare import compare, compare_capture, load


class RepeatTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.a, self.b = Path(tmp.name) / "a", Path(tmp.name) / "b"

    def test_tokens(self):
        row = dict(width=8, requests=2, tokens=2, prompt_offset=4, concurrency=2, pass_number=1,
                   ids=[[2, 4], [3, 5]])
        self.a.write_text(json.dumps(row))
        self.b.write_text(json.dumps(dict(row, ids=[[2, 4], [3, 6]])))
        result = compare(load(self.a), load(self.b))[2]
        self.assertEqual((result["exact"], result["total"]), (1, 2))
        self.assertEqual(result["differences"], [dict(pass_number=1, prompt=5, token=2, left=5, right=6)])
        for change in (dict(ids=[[2], [3, 5]]), dict(pass_number=2), dict(prompt_offset=0)):
            self.b.write_text(json.dumps(dict(row, **change)))
            with self.assertRaises(ValueError):
                compare(load(self.a), load(self.b))

    def test_reference_load_matches_pass_and_prompt(self):
        def row(ids):
            return dict(width=8, requests=2, tokens=2, prompt_offset=4, ids=ids)
        runs = {(1, 1): row([[2, 4], [3, 5]]), (2, 1): row([[2, 4], [3, 6]]),
                (1, 2): row([[8, 1], [3, 5]]), (2, 2): row([[8, 1], [3, 5]])}
        result = compare(runs, runs, reference_load=1)
        self.assertEqual(result[1]["exact"], 4)
        self.assertEqual(result[2]["exact"], 3)
        self.assertEqual(result[2]["differences"], [dict(pass_number=1, prompt=5, token=2, left=5, right=6)])
        with self.assertRaises(ValueError):
            compare(runs, runs, reference_load=8)

    def test_captures(self):
        def row(visit, x, pos=7):
            return struct.pack("=iiiff", visit, pos, 2, x, 1)
        pair = row(0, 1) + row(1, 2)
        self.a.write_bytes(pair * 2)
        self.b.write_bytes(pair + row(0, 1.5) + row(1, 3))
        result = compare_capture(self.a, self.b, 2, 2, 2)
        self.assertEqual(result["exact"], 1)
        self.assertEqual(result["first_changed_visits"], {0: 1})
        self.assertEqual(result["earliest"], dict(request=1, visit=0, position=7, max_abs=.5))
        for bad in (pair[:-1], pair + pair, row(0, 1, 8) + row(1, 2)):
            self.b.write_bytes(pair + bad)
            with self.assertRaises(ValueError):
                compare_capture(self.a, self.b, 2, 2, 2)


if __name__ == "__main__":
    unittest.main()
