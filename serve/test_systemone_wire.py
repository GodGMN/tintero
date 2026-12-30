"""Contract v2 of the native SCORE wire format (serve/systemone/wire.py)."""

import struct
import unittest

from serve.systemone.types import ScoreRequest, ScoreRow
from serve.systemone.wire import WireError, decode_score, encode_score, format_logit


def _request():
    return ScoreRequest(
        prefix_ids=[10, 11, 12],
        rows=[
            ScoreRow(suffix_ids=[20, 21], slots=[4], candidate_ids=[[1, 2, 3]]),
            ScoreRow(suffix_ids=[30, 31, 32], slots=[3, 5], candidate_ids=[[1, 2], [1, 2, 3, 4]]),
        ],
    )


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class EncodeTest(unittest.TestCase):
    def test_line(self):
        self.assertEqual(
            encode_score("7", _request()),
            "SCORE rid=7 v=2 prefix=10,11,12 row=4/1,2,3/20,21 row=3,5/1,2;1,2,3,4/30,31,32",
        )

    def test_empty_prefix_and_suffix(self):
        req = ScoreRequest(prefix_ids=[], rows=[ScoreRow(suffix_ids=[5], slots=[0], candidate_ids=[[7]])])
        self.assertEqual(encode_score("1", req), "SCORE rid=1 v=2 prefix=- row=0/7/5")
        req = ScoreRequest(prefix_ids=[5], rows=[ScoreRow(suffix_ids=[], slots=[0], candidate_ids=[[7]])])
        self.assertEqual(encode_score("1", req), "SCORE rid=1 v=2 prefix=5 row=0/7/-")

    def test_rejects(self):
        bad = [
            ScoreRequest(prefix_ids=[1], rows=[]),
            ScoreRequest(prefix_ids=[1], rows=[ScoreRow(suffix_ids=[2], slots=[2], candidate_ids=[[1]])]),
            ScoreRequest(prefix_ids=[1], rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[])]),
            ScoreRequest(prefix_ids=[1], rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[]])]),
            ScoreRequest(prefix_ids=[-1], rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[1]])]),
            ScoreRequest(prefix_ids=[1], rows=[ScoreRow(suffix_ids=[2, 3], slots=[2, 1], candidate_ids=[[1], [1]])]),
            ScoreRequest(prefix_ids=[1], rows=[ScoreRow(suffix_ids=[2, 3], slots=[1, 1], candidate_ids=[[1], [1]])]),
        ]
        for req in bad:
            with self.subTest(req=req), self.assertRaises(WireError):
                encode_score("3", req)
        for rid in ("has space", "r1", "", "1" * 19, "-1"):
            with self.subTest(rid=rid), self.assertRaises(WireError):
                encode_score(rid, _request())


class DecodeTest(unittest.TestCase):
    def _lines(self, values):
        out = []
        for r, row in enumerate(values):
            for s, slot in enumerate(row):
                out.append(f"SL 7 {r} {s} " + ",".join(format_logit(v) for v in slot))
        out.append("SDONE 7 rows=2 prefix_tokens=3 row_tokens=5 prefill_ms=1.5 rows_ms=2.25")
        return out

    def test_roundtrip_bit_exact(self):
        values = [[[0.1, -2.5, 3e-8]], [[1.0, 7.25], [_f32(1 / 3), -0.0, 1e30, -1e-30]]]
        logits, t = decode_score("7", _request(), self._lines(values))
        self.assertEqual(logits, [[[_f32(v) for v in s] for s in r] for r in values])
        self.assertEqual((t.rows, t.prefix_tokens, t.row_tokens, t.prefill_ms, t.rows_ms), (2, 3, 5, 1.5, 2.25))

    def test_errors(self):
        good = self._lines([[[0.0, 0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
        cases = {
            "serr": ["SERR 7 too_long row 1 has 70000 tokens"],
            "missing_done": good[:-1],
            "missing_sl": good[:1] + good[-1:],
            "misordered": [good[1], good[0]] + good[2:],
            "count": ["SL 7 0 0 0x0p+0,0x0p+0"] + good[1:],
            "nonfinite": ["SL 7 0 0 inf,0x0p+0,0x0p+0"] + good[1:],
            "other_rid": ["SL 8 0 0 0x0p+0,0x0p+0,0x0p+0"] + good[1:],
            "junk": ["T 7 5"] + good,
            "bad_row": ["SL 7 x 0 0x0p+0,0x0p+0,0x0p+0"] + good[1:],
            "bad_logit": ["SL 7 0 0 oops,0x0p+0,0x0p+0"] + good[1:],
            "overflow_logit": ["SL 7 0 0 0x1p+1024,0x0p+0,0x0p+0"] + good[1:],
            "bad_done": good[:-1] + ["SDONE 7 rows=x"],
            "after_serr": good[:1] + ["SERR 7 engine_error boom"] + good[1:],
            "rows": good[:-1] + ["SDONE 7 rows=1 prefix_tokens=3 row_tokens=5 prefill_ms=1 rows_ms=1"],
        }
        for name, lines in cases.items():
            with self.subTest(name), self.assertRaises(WireError):
                decode_score("7", _request(), lines)
        with self.assertRaises(WireError) as cm:
            decode_score("7", _request(), ["SERR 7 too_long row 1 has 70000 tokens"])
        self.assertEqual(cm.exception.code, "too_long")
        with self.assertRaises(WireError) as cm:
            decode_score("7", _request(), good[:1] + ["SERR 7 decision_disabled engine started without --decision"])
        self.assertEqual(cm.exception.code, "decision_disabled")
        with self.assertRaises(WireError) as cm:
            decode_score("7", _request(), ["SERR 7 weird_code x"])
        self.assertEqual(cm.exception.code, "engine_error")


if __name__ == "__main__":
    unittest.main()
