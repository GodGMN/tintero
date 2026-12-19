"""Unit tests for tests/ik2_batch_decode.py concurrency schedules, env handling, and benchmark dispatch."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import ik2_batch_decode as batch_decode


class BatchDecodeTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.preset = Path(tmp.name) / "preset.json"
        self.preset.write_text(json.dumps({"env": {"IK2_KV": "fp8", "IK2_BATCH_GROUP_MOE": "1"}}))

    def test_parity_runs_include_requested_width(self):
        self.assertEqual(batch_decode.parity_runs(2), [(1, 1), (2, 1), (2, 2)])
        self.assertEqual(batch_decode.parity_runs(4), [(1, 1), (4, 1), (4, 4)])
        self.assertEqual(batch_decode.parity_runs(8), [(1, 1), (8, 1), (8, 8)])
        self.assertEqual(batch_decode.parity_runs(32), [(1, 1), (32, 1), (32, 8), (32, 32)])

    def test_build_env_preserves_explicit_batch_group_moe(self):
        preset = {"IK2_KV": "fp8", "IK2_BATCH_GROUP_MOE": "1"}
        env = batch_decode.build_env(preset, {"PATH": "/bin", "IK2_KV": "f16", "IK2_BATCH_GROUP_MOE": "2"})
        self.assertEqual(env["IK2_KV"], "fp8")
        self.assertEqual(env["IK2_BATCH_GROUP_MOE"], "2")

        env_default = batch_decode.build_env(preset, {"PATH": "/bin"})
        self.assertEqual(env_default["IK2_BATCH_GROUP_MOE"], "1")

    def test_plain_benchmark_runs_without_draft(self):
        calls = []

        def fake_run(args, engine, ids, width, concurrency, env, **kwargs):
            calls.append((engine, width, concurrency, env.get("IK2_BATCH_GROUP_MOE"), kwargs))
            return [[1]] * len(ids)

        argv = [
            "ik2_batch_decode",
            "--baseline", "tintero",
            "--engine", "tintero",
            "--model", "model.gguf",
            "--tokenizer", "tok",
            "--preset", str(self.preset),
            "--benchmark",
            "--width", "4",
            "--concurrency", "2",
            "--count", "4",
        ]
        with patch("sys.argv", argv), \
             patch.dict("os.environ", {"IK2_BATCH_GROUP_MOE": "2"}, clear=False), \
             patch.object(batch_decode, "prompts", return_value=[[1, 2]] * 8), \
             patch.object(batch_decode, "run", side_effect=fake_run):
            batch_decode.main()

        self.assertEqual(calls, [("tintero", 4, 2, "2", {"timed": True})])

    def test_plain_benchmark_compares_distinct_baseline(self):
        calls = []

        def fake_run(args, engine, ids, width, concurrency, env, **kwargs):
            calls.append((engine, width, concurrency, kwargs))
            return [[1]] * len(ids)

        argv = [
            "ik2_batch_decode",
            "--baseline", "base-bin",
            "--engine", "new-bin",
            "--model", "model.gguf",
            "--tokenizer", "tok",
            "--preset", str(self.preset),
            "--benchmark",
            "--width", "4",
            "--count", "4",
        ]
        with patch("sys.argv", argv), \
             patch.object(batch_decode, "prompts", return_value=[[1, 2]] * 8), \
             patch.object(batch_decode, "run", side_effect=fake_run):
            batch_decode.main()

        self.assertEqual(calls, [
            ("base-bin", 4, 4, {"timed": True}),
            ("new-bin", 4, 4, {"timed": True}),
        ])

    def test_draft_benchmark_rejects_width_over_eight(self):
        argv = [
            "ik2_batch_decode",
            "--baseline", "tintero",
            "--engine", "tintero",
            "--model", "model.gguf",
            "--draft", "draft.gguf",
            "--tokenizer", "tok",
            "--preset", str(self.preset),
            "--benchmark",
            "--width", "12",
            "--count", "12",
        ]
        with patch("sys.argv", argv), \
             patch.object(batch_decode, "prompts", return_value=[[1, 2]] * 16), \
             contextlib.redirect_stderr(io.StringIO()) as err:
            with self.assertRaises(SystemExit) as caught:
                batch_decode.main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("width <= 8", err.getvalue())


if __name__ == "__main__":
    unittest.main()
