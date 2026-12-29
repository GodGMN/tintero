from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from serve.memory.layout import FORMATS, inspect_payload, layout
from serve.memory.replay import main
from serve.test_memory_cli import report


class LayoutTest(unittest.TestCase):
    def test_independent_m2_restore_counters(self):
        # Bytes read, not bytes allocated on the GPU or total file sizes.
        checks = (
            ("qwen4-35b", 7168, None, [218567696, 149754896, 133698576, 117642256, 275584016]),
            ("inkling-2-mini", 4096, 1024, [305823744, 238714880, 154828800, 125468672, 88768512]),
            ("muse-glimmer-1.5", 6144, None, [163577856, 151650304]),
        )
        for model, n, chunk, measured in checks:
            for kv, expected in zip(FORMATS[model], measured, strict=True):
                with self.subTest(model=model, kv=kv):
                    self.assertEqual(layout(model, kv, n, chunk, context=16384).restore_bytes, expected)

    def test_private_context_includes_the_ring_headroom(self):
        mini = layout("inkling-2-mini", "fp8", 32768, 4096)
        self.assertEqual(mini.kv_bytes, 912 << 20)
        self.assertEqual(mini.local_bytes - mini.restore_rings, 320 << 20)
        self.assertEqual(layout("inkling-2-mini", "fp8", 10240, 1024).kv_bytes*4, 1280 << 20)
        glimmer = layout("muse-glimmer-1.5", "q8", 131072)
        self.assertEqual(glimmer.global_bytes, (131072-4096)*7488)
        self.assertEqual(glimmer.local_bytes+glimmer.recent_bytes-glimmer.restore_rings,
                         1024*(39*128 + 13*256))
        self.assertEqual(layout("qwen4-35b", "q8-recent", 32768).recent_bytes, 120 << 20)

    def test_only_exact_doctor_limits_are_used(self):
        for status, available in (("limited", 0), ("limited", 8), ("partial", None),
                                  ("unavailable", None), ("no_visible_limit", 12)):
            hard = None if status == "no_visible_limit" else available
            sample = report(status=status, hard=hard, available=available)
            with self.subTest(status=status, available=available), tempfile.TemporaryDirectory() as folder:
                path = Path(folder) / "report.json"
                path.write_text(json.dumps(sample))
                stdout = io.StringIO()
                with contextlib.redirect_stdout(stdout):
                    main(["footprint", str(path), "--model", "qwen4-35b", "--kv", "q8",
                          "--context", "16384", "--sessions", "4", "--restore", "7168"])
                result = json.loads(stdout.getvalue())
                self.assertEqual(result["kv_and_index_bytes"], 4 * (180 << 20))
                self.assertEqual(result["restore_payload_shortfall_in_ram"],
                                 None if available is None else 4 * 149754896 - (available << 20))
                self.assertEqual(result["policy"], "original")
                self.assertEqual(result["reference_backend"], "hip_gfx1201")
                self.assertNotIn("kv_only_shortfall_by_device", result)
                self.assertNotIn("nvme_detected", result)

    def test_restore_length_does_not_determine_ring_mode(self):
        mini = {"model": "inkling-2-mini", "kv": "fp8", "restore": 4096, "chunk": 4096}
        for context, expected in ((4096, 406487040), (5120, 406487040), (5248, 154828800), (32768, 154828800)):
            self.assertEqual(inspect_payload(ram_bytes=None, context=context, **mini)["one_restore_per_session_bytes"],
                             expected)
        glimmer = {"model": "muse-glimmer-1.5", "kv": "q8", "restore": 6144}
        with self.assertRaises(ValueError):
            inspect_payload(ram_bytes=None, context=8192, **glimmer)
        with self.assertRaises(ValueError):
            layout("muse-glimmer-1.5", "q8", 6144)
        self.assertEqual(inspect_payload(ram_bytes=None, context=16384, **glimmer)["one_restore_per_session_bytes"],
                         151650304)

    def test_capacity_and_interior_alignment(self):
        mini = layout("inkling-2-mini", "fp8", 4096, 4096, context=16384)
        self.assertEqual((mini.local_bytes, mini.restore_rings), (400 << 20, 80 << 20))
        for model, kv, chunk in (("inkling-2-mini", "fp8", 4096), ("qwen4-35b", "q8", None)):
            with self.subTest(model=model):
                with self.assertRaises(ValueError):
                    layout(model, kv, 4096, chunk, context=16385)
                with self.assertRaises(ValueError):
                    inspect_payload(ram_bytes=None, model=model, kv=kv, context=16384, chunk=chunk, restore=4224)
                # The full-capacity estimate is independent of the interior step.
                self.assertGreater(layout(model, kv, 4224, chunk).kv_bytes, 0)

    def test_bad_geometry(self):
        for bad in ({"model": "other"}, {"kv": "fp4"}, {"chunk": 1024}, {"sessions": False},
                    {"restore": 16385}, {"context": 8193}, {"restore": 0}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                inspect_payload(ram_bytes=None, **({"model": "qwen4-35b", "kv": "q8", "context": 16384} | bad))
        with self.assertRaises(ValueError):
            layout("inkling-2-mini", "fp8", 32768)
