"""Nano image preparation using the real tokenizer without a GPU or a projector."""
import os
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from serve.server import ContextOverflow, Service, gguf_frontend


@unittest.skipUnless(os.getenv("NEMO_GGUF"), "set NEMO_GGUF to exercise a real tokenizer")
class NanoVision(unittest.TestCase):
    def setUp(self):
        tok, template = gguf_frontend(Path(os.environ["NEMO_GGUF"]))
        self.engine = SimpleNamespace(max_context=4096)
        self.service = Service(self.engine, tok, template, vision=object())
        self.messages = [{"role": "user", "content": [
            {"type": "image", "source": "card.png"},
            {"type": "text", "text": "Compare [IMG] with"},
            {"type": "image", "source": "screen.png"},
        ]}]

    def test_expanded_rows_count_towards_context(self):
        @contextmanager
        def embeddings(media, cancel):
            self.assertEqual(list(media), [("image", "card.png"), ("image", "screen.png")])
            yield [("image", 101), ("image", 593)], None

        with patch("serve.server.Vision.check_source"), patch.object(self.service, "_media_embeddings", embeddings):
            ids, _, _ = self.service.prepare(self.messages, None, {}, 64)
            self.assertEqual(ids.count(10), 694)
            first = ids.index(10)
            self.assertEqual(ids[first:first+102], [10]*101 + [13])
            self.assertEqual(ids[-595:], [10]*593 + [13, 4])
            self.engine.max_context = 512
            with self.assertRaises(ContextOverflow):
                self.service.prepare(self.messages, None, {}, 64)

    def test_text_preset_rejects_images(self):
        self.service.vision = None
        with self.assertRaisesRegex(ValueError, "without a vision encoder"):
            self.service.prepare(self.messages, None, {}, 64)
