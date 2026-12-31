"""SETSCORE v1 wire codec tests (serve/systemone/wire_set.py)."""

import struct
import unittest

from serve.systemone.types import SetRow, SetScoreRequest
from serve.systemone.wire import WireError, format_logit
from serve.systemone.wire_set import (
    decode_set_score,
    encode_set_score,
)


def _request():
    return SetScoreRequest(
        prefix_ids=[10, 11, 12],
        sets=[
            SetRow(suffix_ids=[20, 21], q_lens=[2], slots=[4], candidate_ids=[[1, 2, 3]]),
            SetRow(
                suffix_ids=[30, 31, 32, 33],
                q_lens=[2, 2],
                slots=[4, 6],
                candidate_ids=[[1, 2], [3]],
            ),
        ],
    )


def _f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


class EncodeSetTest(unittest.TestCase):
    def test_line(self):
        self.assertEqual(
            encode_set_score("7", _request()),
            "SETSCORE rid=7 v=1 prefix=10,11,12 "
            "set=2/4/1,2,3/20,21 set=2,2/4,6/1,2;3/30,31,32,33",
        )

    def test_accepts_multiple_slots_inside_question_spans_with_last_at_end(self):
        req = SetScoreRequest(
            prefix_ids=[10],
            sets=[
                SetRow(
                    suffix_ids=[20, 21, 22, 23],
                    q_lens=[2, 2],
                    slots=[1, 2, 4],
                    candidate_ids=[[1], [2], [3]],
                )
            ],
        )
        self.assertEqual(
            encode_set_score("1", req),
            "SETSCORE rid=1 v=1 prefix=10 set=2,2/1,2,4/1;2;3/20,21,22,23",
        )

    def test_rejects_empty_prefix_like_native_engine(self):
        req = SetScoreRequest(
            prefix_ids=[],
            sets=[SetRow(suffix_ids=[5], q_lens=[1], slots=[0], candidate_ids=[[7]])],
        )
        with self.assertRaisesRegex(WireError, "invalid_request: prefix must not be empty"):
            encode_set_score("1", req)
        with self.assertRaisesRegex(WireError, "invalid_request: prefix must not be empty"):
            decode_set_score("1", req, [])

    def test_rejects_empty_suffix(self):
        req = SetScoreRequest(
            prefix_ids=[5],
            sets=[SetRow(suffix_ids=[], q_lens=[], slots=[0], candidate_ids=[[7]])],
        )
        with self.assertRaises(WireError):
            encode_set_score("1", req)

    def test_rejects_strictly(self):
        bad = [
            SetScoreRequest(prefix_ids=[1], sets=[]),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[0], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[-1], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=["1"], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2, 3], q_lens=[1], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[2], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[1], candidate_ids=[])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[1], candidate_ids=[[]])],
            ),
            SetScoreRequest(
                prefix_ids=[-1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[-1], q_lens=[1], slots=[1], candidate_ids=[[1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[1], candidate_ids=[[-1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2, 3], q_lens=[2], slots=[1, 1], candidate_ids=[[1], [1]])],
            ),
            SetScoreRequest(
                prefix_ids=[1],
                sets=[SetRow(suffix_ids=[2, 3], q_lens=[2], slots=[2, 1], candidate_ids=[[1], [1]])],
            ),
            # slot inside the prefix
            SetScoreRequest(
                prefix_ids=[1, 2],
                sets=[SetRow(suffix_ids=[3], q_lens=[1], slots=[0], candidate_ids=[[1]])],
            ),
            # a question span with no slot (second question has none)
            SetScoreRequest(
                prefix_ids=[10],
                sets=[SetRow(suffix_ids=[20, 21], q_lens=[1, 1], slots=[1], candidate_ids=[[1]])],
            ),
            # last slot of a question is not its last token
            SetScoreRequest(
                prefix_ids=[10],
                sets=[SetRow(suffix_ids=[20, 21], q_lens=[2], slots=[1], candidate_ids=[[1]])],
            ),
            # second question's last slot is not its last token
            SetScoreRequest(
                prefix_ids=[10],
                sets=[SetRow(suffix_ids=[20, 21, 22], q_lens=[1, 2], slots=[1, 2], candidate_ids=[[1], [1]])],
            ),
        ]
        for req in bad:
            with self.subTest(req=req), self.assertRaises(WireError) as cm:
                encode_set_score("3", req)
            self.assertIn(cm.exception.code, ("invalid_request", "engine_error"))
        for rid in ("has space", "r1", "", "1" * 19, "-1", 7):
            with self.subTest(rid=rid), self.assertRaises(WireError):
                encode_set_score(rid, _request())


class DecodeSetTest(unittest.TestCase):
    def _lines(self, values):
        out = []
        for s, set_row in enumerate(values):
            for k, slot in enumerate(set_row):
                out.append(f"SL 7 {s} {k} " + ",".join(format_logit(v) for v in slot))
        out.append(
            "SDONE 7 sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=1.5 sets_ms=2.25"
        )
        return out

    def test_roundtrip_bit_exact(self):
        values = [[[0.1, -2.5, 3e-8]], [[1.0, 7.25], [_f32(1 / 3)]]]
        logits, t = decode_set_score("7", _request(), self._lines(values))
        self.assertEqual(logits, [[[_f32(v) for v in s] for s in r] for r in values])
        self.assertEqual(
            (t.sets, t.prefix_tokens, t.set_tokens, t.prefill_ms, t.sets_ms),
            (2, 3, 6, 1.5, 2.25),
        )

    def test_errors_are_wire_error(self):
        good = self._lines([[[0.0, 0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]])
        cases = {
            "serr": ["SERR 7 too_long set 1 has 70000 tokens"],
            "missing_done": good[:-1],
            "missing_sl": good[:1] + good[-1:],
            "misordered": [good[1], good[0]] + good[2:],
            "count": ["SL 7 0 0 0x0p+0,0x0p+0"] + good[1:],
            "nonfinite": ["SL 7 0 0 inf,0x0p+0,0x0p+0"] + good[1:],
            "overflow_logit": ["SL 7 0 0 0x1p999999999,0x0p+0,0x0p+0"] + good[1:],
            "other_rid": ["SL 8 0 0 0x0p+0,0x0p+0,0x0p+0"] + good[1:],
            "junk": ["T 7 5"] + good,
            "bad_set": ["SL 7 x 0 0x0p+0,0x0p+0,0x0p+0"] + good[1:],
            "bad_slot": ["SL 7 0 y 0x0p+0,0x0p+0,0x0p+0"] + good[1:],
            "bad_logit": ["SL 7 0 0 oops,0x0p+0,0x0p+0"] + good[1:],
            "bad_done": good[:-1] + ["SDONE 7 sets=x"],
            "missing_done_field": good[:-1]
            + ["SDONE 7 sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=1"],
            "nonfinite_prefill": good[:-1]
            + ["SDONE 7 sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=inf sets_ms=1"],
            "nonfinite_sets_ms": good[:-1]
            + ["SDONE 7 sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=1 sets_ms=nan"],
            "overflow_timing": good[:-1]
            + ["SDONE 7 sets=2 prefix_tokens=3 set_tokens=6 prefill_ms=1e999 sets_ms=1"],
            "after_serr": good[:1] + ["SERR 7 engine_error boom"] + good[1:],
            "sets": good[:-1]
            + ["SDONE 7 sets=1 prefix_tokens=3 set_tokens=6 prefill_ms=1 sets_ms=1"],
        }
        for name, lines in cases.items():
            with self.subTest(name), self.assertRaises(WireError) as cm:
                decode_set_score("7", _request(), lines)
            self.assertIn(
                cm.exception.code, ("invalid_request", "too_long", "engine_error", "decision_disabled")
            )
        with self.assertRaises(WireError) as cm:
            decode_set_score("7", _request(), ["SERR 7 too_long row 1 has 70000 tokens"])
        self.assertEqual(cm.exception.code, "too_long")
        with self.assertRaises(WireError) as cm:
            decode_set_score("7", _request(), ["SERR 7 decision_disabled no decision mode"])
        self.assertEqual(cm.exception.code, "decision_disabled")
        with self.assertRaises(WireError) as cm:
            decode_set_score("7", _request(), ["SERR 7 weird_code x"])
        self.assertEqual(cm.exception.code, "engine_error")
        with self.assertRaises(WireError) as cm:
            decode_set_score("7", _request(), ["SERR 8 engine_error wrong rid"])
        self.assertEqual(cm.exception.code, "engine_error")


if __name__ == "__main__":
    unittest.main()
