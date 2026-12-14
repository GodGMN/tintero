"""CPU checks for matched-process generation and prefill comparisons."""
from io import StringIO
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from ik2_repeat_compare import compare, compare_capture, load, main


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

    def test_comparing_server_slots_is_explicit_and_load_matched(self):
        row = dict(width=1, requests=1, tokens=2, prompt_offset=0, ids=[[3, 4]])
        multi = dict(row, width=8, ids=[[3, 5]])
        left, right = {(1, 1): row}, {(1, 1): multi}
        with self.assertRaises(ValueError):
            compare(left, right)
        diff = compare(left, right, compare_slots=True)[1]["differences"]
        self.assertEqual(diff, [dict(pass_number=1, prompt=0, token=2, left=4, right=5)])
        for bad in (dict(multi, width=0), dict(multi, prompt_offset=1), dict(multi, tokens=3)):
            with self.assertRaises(ValueError):
                compare(left, {(1, 1): bad}, compare_slots=True)
        with self.assertRaises(ValueError):
            compare({(2, 1): row}, {(2, 1): multi}, compare_slots=True)
        with self.assertRaises(ValueError):
            compare(left, right, reference_load=1, compare_slots=True)
        with self.assertRaises(ValueError):
            compare({**left, (1, 2): row}, {**right, (1, 2): row}, compare_slots=True)

    def test_slot_comparison_includes_only_one_warmup_per_pass(self):
        row = dict(requests=1, tokens=2, prompt_offset=0, concurrency=1, ids=[[3, 4]])
        capture = b"".join(struct.pack("=iii", v, 9, 2304) + bytes(2304 * 4) for v in range(48))
        for path, width in ((self.a, 1), (self.b, 8)):
            path.write_text("\n".join(json.dumps(dict(row, width=width, pass_number=i)) for i in (1, 2)))
            for stage in (".attn", ".layer"):
                path.with_suffix(stage).write_bytes(capture * 4)
        argv = ["compare", str(self.a), str(self.b), "--compare-slots", "--captures"]
        with patch("sys.argv", argv), patch("sys.stdout", new=StringIO()) as out:
            main()
        report = json.loads(out.getvalue())
        self.assertEqual(report["server_widths"], [1, 8])
        self.assertEqual(report["decode"]["1"]["exact"], 2)
        for stage in ("attn", "layer"):
            self.assertEqual(report[stage]["exact"], 4)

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
