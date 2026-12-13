"""Protect saved R9700 runs before generating requests or starting the engine."""
import contextlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from ik2_r9700 import main


class SavedRunTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.preset = self.folder / "preset.json"
        self.preset.write_text('{"tokenizer": "unused"}')
        self.log = self.folder / "engine.log"
        self.log.write_bytes(b"saved reference\n")

    def reject(self, *args):
        argv = ["ik2_r9700", str(self.preset), str(self.folder), *map(str, args)]
        with patch("sys.argv", argv), contextlib.redirect_stderr(io.StringIO()) as errors:
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code, 2)
        self.assertIn("same file", errors.getvalue())
        self.assertEqual(self.log.read_bytes(), b"saved reference\n")
        self.assertFalse((self.folder / "background.jsonl").exists())

    def test_compare_output(self):
        self.reject("--compare", self.log)

    def test_compare_symlink(self):
        alias = self.folder / "reference.log"
        try:
            alias.symlink_to(self.log)
        except OSError as error:
            self.skipTest(str(error))
        self.reject("--compare", alias)

    def test_compare_hard_link(self):
        alias = self.folder / "reference.log"
        alias.hardlink_to(self.log)
        self.reject("--compare", alias)

    def test_rescore_alias(self):
        self.reject("--compare", self.log, "--score", self.log)

    def test_rescore_would_overwrite_input(self):
        path = self.folder / "short.log"
        path.hardlink_to(self.log)
        self.reject("--score", path)


if __name__ == "__main__":
    unittest.main()
