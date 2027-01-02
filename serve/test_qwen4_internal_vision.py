"""Internal CUDA vision encoder wiring: no helper process, mmproj on the engine."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from serve.server import Vision, engine_args


class InternalVision(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.projector = self.root / "mmproj.gguf"
        self.projector.write_bytes(b"projector")
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"model")

    def test_internal_encoder_starts_without_a_helper_process(self):
        vision = Vision({
            "encoder": "internal",
            "mmproj": str(self.projector),
            "model": str(self.model),
        }, start=False)
        self.addCleanup(vision.close)
        self.assertTrue(vision.internal)
        self.assertIsNone(vision.proc)
        self.assertEqual(vision.ready_line, "READY 2048")
        self.assertEqual(vision.projection_width, 2048)
        self.assertFalse(vision.loaded)

    def test_internal_encode_requires_a_bound_engine(self):
        vision = Vision({
            "encoder": "internal",
            "mmproj": str(self.projector),
            "model": str(self.model),
        }, start=False)
        self.addCleanup(vision.close)
        source = self.root / "image.png"
        source.write_bytes(b"png")
        with self.assertRaisesRegex(ValueError, "started engine"):
            vision._encode("ENC", source, self.root / "out.sve", "image", None)

    def test_engine_args_pass_mmproj_for_the_internal_encoder(self):
        args = engine_args({
            "args": ["--model", "model.gguf"],
            "vision": {"encoder": "internal", "mmproj": "mmproj.gguf", "max_tokens": 1024},
        })
        self.assertEqual(args[-4:], ["--mmproj", "mmproj.gguf", "--vision-max-tokens", "1024"])

    def test_engine_args_leave_the_helper_encoder_alone(self):
        args = engine_args({
            "args": ["--model", "model.gguf"],
            "vision": {"encoder": "tintero-vision", "mmproj": "mmproj.gguf"},
        })
        self.assertEqual(args, ["--model", "model.gguf"])


if __name__ == "__main__":
    unittest.main()
