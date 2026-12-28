import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from tools import sycl_decode_bench as bench


class DecodeBench(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.record = Path(tmp.name) / "reference.json"
        self.config = Path(tmp.name) / "config.json"
        self.config.write_text(json.dumps(dict(exe="sycl", args=["--model", "test.gguf"])))

    def measure(self, outputs, *options):
        engine = Mock()
        self.engine = engine
        results = iter(outputs)

        def generate(ids, limit, sampling, stop):
            output = next(results)
            engine.last = dict(prompt_tokens=len(ids), prompt_ms=10, decode_ms=40)
            return iter([None, *output])

        engine.generate.side_effect = generate
        tokenizer, template = Mock(), Mock()
        template.render.side_effect = lambda messages, **kwargs: messages[0]["content"]
        tokenizer.encode.side_effect = lambda text, **kwargs: list(text.encode())
        argv = ["bench", "--config", str(self.config), "--tokens", "3", "--runs", "2",
                "--prompt", "abc", *map(str, options)]
        stdout = io.StringIO()
        with patch.object(sys, "argv", argv), patch.object(bench, "StrataEngine", return_value=engine) as launch, \
                patch.object(bench, "gguf_frontend", return_value=(tokenizer, template)), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(io.StringIO()):
            bench.main()
        self.engine_args = launch.call_args.args[1]
        return stdout.getvalue()

    def test_preload_projections(self):
        outputs = [[4, 5], [1, 2, 3], [1, 2, 3]]
        self.measure(outputs, "--sustained")
        self.assertNotIn("--preload-projections", self.engine_args)
        self.measure(outputs, "--sustained", "--preload-projections", "--mtp")
        self.assertEqual(self.engine_args.count("--preload-projections"), 1)
        self.assertIn("--mtp", self.engine_args)
        self.config.write_text(json.dumps(dict(exe="sycl", args=["--model", "test.gguf", "--preload-projections"])))
        self.measure(outputs, "--sustained", "--preload-projections")
        self.assertEqual(self.engine_args.count("--preload-projections"), 1)

    def test_host_vocabulary_is_opt_in(self):
        outputs = [[4, 5], [1, 2, 3], [1, 2, 3]]
        self.measure(outputs, "--sustained")
        self.assertNotIn("--host-vocab", self.engine_args)
        self.measure(outputs, "--sustained", "--host-vocab", "--mtp")
        self.assertEqual(self.engine_args.count("--host-vocab"), 1)
        self.assertIn("--mtp", self.engine_args)
        self.config.write_text(json.dumps(dict(exe="sycl", args=["--model", "test.gguf", "--host-vocab"])))
        self.measure(outputs, "--sustained", "--host-vocab")
        self.assertEqual(self.engine_args.count("--host-vocab"), 1)
        self.assertNotIn("--mtp", self.engine_args)

    def test_xe_monitor_skips_warmup(self):
        with patch.object(bench, "XeMonitor") as monitor:
            monitor.return_value.__enter__.return_value.report.return_value = '{"samples": 2}'
            text = self.measure([[4, 5], [1, 2, 3], [1, 2, 3]], "--sustained", "--xe")
        self.assertEqual(monitor.call_count, 2)
        self.assertEqual(monitor.return_value.__exit__.call_count, 2)
        self.assertEqual(text.count('xe {"samples": 2}'), 2)

    def test_hot_reference_excludes_short_warmup(self):
        outputs = [[4, 5], [1, 2, 3], [1, 2, 3]]
        result = self.measure(outputs, "--sustained", "--write-reference", self.record)
        calls = self.engine.generate.call_args_list
        self.assertEqual([call.args[1] for call in calls], [48, 3, 3])
        self.assertNotEqual(calls[0].args[0], calls[1].args[0])
        self.assertEqual(json.loads(self.record.read_text())["tokens"], [1, 2, 3])
        self.assertIn("Median: 50.000 tok/s", result)
        self.measure(outputs, "--sustained", "--mtp", "--reference", self.record)
        with self.assertRaisesRegex(RuntimeError, "run 1 at output 2, expected 2, got 7"):
            self.measure([[4], [1, 7, 3]], "--sustained", "--reference", self.record)
        self.engine.close.assert_called_once()
        with self.assertRaises(SystemExit):
            self.measure([], "--prompt", "abd", "--reference", self.record)
        self.engine.generate.assert_not_called()

    def test_short_output_cannot_be_recorded_as_sustained(self):
        with self.assertRaisesRegex(RuntimeError, "generated 2 of 3"):
            self.measure([[1], [1, 2]], "--sustained", "--write-reference", self.record)
        self.engine.close.assert_called_once()
        self.assertFalse(self.record.exists())

    def test_bad_reference_fails_before_launch(self):
        self.measure([[4], [1, 2, 3], [1, 2, 3]], "--sustained", "--write-reference", self.record)
        record = json.loads(self.record.read_text())
        for tokens in (None, [], [True, 2, 3], [-1, 2, 3], [1, 2], [1, 2, 3, 4]):
            with self.subTest(tokens=tokens):
                self.record.write_text(json.dumps({**record, "tokens": tokens}))
                with self.assertRaises(SystemExit):
                    self.measure([], "--sustained", "--reference", self.record)
                self.engine.generate.assert_not_called()

    def test_default_still_checks_the_first_request(self):
        with self.assertRaisesRegex(RuntimeError, "run 2 at output 3, expected 3, got end"):
            self.measure([[1, 2, 3], [1, 2, 3], [1, 2]])
        self.engine.close.assert_called_once()

    def test_arrival_windows_use_steps_and_skip_warmup(self):
        times = [0, 10_000_000, 30_000_000, 60_000_000]
        with patch.object(bench, "perf_counter_ns", side_effect=times * 2):
            result = self.measure([[8], [1, 2, 3, 4], [1, 2, 3, 4]], "--sustained",
                                  "--tokens", 4, "--window", 2, "--window", 3)
        self.assertEqual(result.count("client window 2 (2 samples) min 40.000, median 53.333, max 66.667"), 2)
        self.assertEqual(result.count("client window 3 (1 samples) min 50.000"), 2)
        self.assertIn("Median: 75.000 tok/s", result)

    def test_unmeasurable_windows(self):
        for width in (-1, 0, 3):
            with self.subTest(width=width), self.assertRaises(SystemExit):
                self.measure([], "--window", width)
            self.engine.generate.assert_not_called()
        self.assertEqual(bench.arrival_window([1, 2], 2), "window 2 unavailable")
        self.assertEqual(bench.arrival_window([1, 1], 1), "window 1 unavailable")


if __name__ == "__main__":
    unittest.main()
