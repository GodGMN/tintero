import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.qwen4_native_check import FIXTURE, check_case, select_reference


class NativeReferenceTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.model = Path(tmp.name) / "model.gguf"
        self.model.write_bytes(b"single")
        self.parts = []
        self.fixture = {
            "model_bytes": 6,
            "model_sha256": hashlib.sha256(b"single").hexdigest(),
            "shards": [],
        }
        for i, data in enumerate((b"a", b"bb", b"ccc"), 1):
            part = self.model.with_name(f"model-{i:05d}-of-00003.gguf")
            part.write_bytes(data)
            self.parts.append(part)
            self.fixture["shards"].append({"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})

    def test_select_by_layout(self):
        self.assertEqual(select_reference(self.model, self.fixture, check_hash=True), "fp32")
        self.assertEqual(select_reference(self.model, self.fixture, "llama-cuda"), "llama-cuda")
        self.assertEqual(select_reference(self.parts[0], self.fixture, check_hash=True), "sharded-cuda")
        with self.assertRaises(ValueError):
            select_reference(self.parts[1], self.fixture)
        with self.assertRaises(ValueError):
            select_reference(self.parts[0], self.fixture, "fp32")
        with self.assertRaises(ValueError):
            select_reference(self.model, self.fixture, "sharded-cuda")

    def test_missing_or_truncated_part(self):
        self.parts[1].unlink()
        with self.assertRaises(FileNotFoundError):
            select_reference(self.parts[0], self.fixture)
        self.parts[1].write_bytes(b"b")
        with self.assertRaisesRegex(ValueError, "00002.*size"):
            select_reference(self.parts[0], self.fixture)

    def test_wrong_content_in_last_part(self):
        self.parts[-1].write_bytes(b"xyz")
        with self.assertRaisesRegex(ValueError, "00003.*SHA-256"):
            select_reference(self.parts[0], self.fixture, check_hash=True)

    @patch("tools.qwen4_native_check.subprocess.run")
    def test_first_difference_is_reported(self, run):
        case = json.loads(FIXTURE.read_text())["cases"][0]
        ids = case["sharded-cuda"]["generated_ids"].copy()
        ids[1] += 1
        run.return_value.returncode = 0
        run.return_value.stdout = "generated: " + " ".join(map(str, ids))
        with self.assertRaisesRegex(ValueError, "token 2: expected"):
            check_case("engine", self.parts[0], case, 60, "sharded-cuda")

    def test_fixture_covers_every_prompt(self):
        fixture = json.loads(FIXTURE.read_text())
        self.assertEqual(set(fixture["references"]), {"fp32", "llama-cuda", "sharded-cuda"})
        for case in fixture["cases"]:
            count = len(case["fp32"]["generated_ids"])
            for name in fixture["references"]:
                self.assertEqual(len(case[name]["generated_ids"]), count)
                self.assertEqual(len(case[name]["top_two_logprob_gaps"]), count)
