import contextlib
import io
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from tools.qwen4_r9700 import check_chunk_parity, generate, measure_decode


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

    def test_additional_document_keeps_32k_case(self):
        with contextlib.redirect_stdout(io.StringIO()):
            measure_decode(self.engine, [1], [2] * 4096, [3] * 32768, document_120k=[3] * 122880)
        self.assertEqual(self.calls[-6:], [(32768, 257)] * 3 + [(122880, 257)] * 3)

    def test_chunk_parity_detects_one_bit_even_with_matching_ids(self):
        def start(*args, env, **kwargs):
            def generate_with_dump(*args):
                row = bytearray(248320 * 4)
                row[-1] = int(env["TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM"])
                Path(env["TINTERO_QWEN4_DUMP_LOGITS"]).write_bytes(row)
                return self.generate(*args)

            self.engine.generate.side_effect = generate_with_dump
            return self.engine

        with patch("tools.qwen4_r9700.StrataEngine", side_effect=start) as engine:
            with self.assertRaisesRegex(RuntimeError, "Different logits at 2048 tokens"):
                check_chunk_parity(Mock(), 8192, {}, [[1] * 2048])
        self.assertEqual([call.kwargs["env"]["TINTERO_QWEN4_PREFILL_CHUNK"] for call in engine.call_args_list],
                         ["1024", "2048"])
        self.assertEqual(self.engine.close.call_count, 2)

    def test_prefix_parity_checks_reuse_and_replays_the_partial_turn(self):
        self.check_prefix_hits(None, [0, 4096, 3072, 3072, 4096, 5120])
        self.check_prefix_hits("0", [0, 4096, 2048, 2048, 4096, 4096])
        self.check_prefix_hits("1", [0, 4096, 3072, 3072, 4096, 5120])

    def check_prefix_hits(self, adaptive, expected):
        requests = []

        def start(*args, env, **kwargs):
            cached = env["TINTERO_QWEN4_PREFIX"] == "1"
            hits = iter(expected if cached else [0] * 4)
            if cached:
                self.assertNotIn("TINTERO_QWEN4_PREFIX_TURN", env)
                self.assertNotIn("TINTERO_PREFIX_PERSIST_DIR", env)

            def generate_with_dump(ids, *args):
                requests.append(ids)
                tokens = self.generate(ids, *args)
                self.engine.last["reused"] = next(hits)
                Path(env["TINTERO_QWEN4_DUMP_LOGITS"]).write_bytes(bytes([ids[-8] % 256]) * (248320 * 4))
                return tokens

            self.engine.generate.side_effect = generate_with_dump
            return self.engine

        env = {"TINTERO_QWEN4_PREFIX_TURN": "1", "TINTERO_PREFIX_PERSIST_DIR": "/unused"}
        if adaptive is not None:
            env["TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX"] = adaptive
        with patch("tools.qwen4_r9700.StrataEngine", side_effect=start), contextlib.redirect_stdout(io.StringIO()):
            check_chunk_parity(Mock(), 8192, env, [[1] * 4096], followup=[42])
        self.assertEqual(requests[4:], [requests[i] for i in (0, 0, 1, 0, 2, 3)])
        self.assertEqual(requests[-1], requests[-2] + list(range(33)) + [42])

    def test_expected_prefix_hit_cannot_silently_run_cold(self):
        with self.assertRaisesRegex(RuntimeError, "prefix reuse"):
            generate(self.engine, [1] * 4096, 33, expected_reuse=2048)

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
