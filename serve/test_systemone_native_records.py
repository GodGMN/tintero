"""Unit tests for native record provenance rewriting (tools/systemone/native_records.py)."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tools" / "systemone"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import native_records  # noqa: E402


class NativeRecordProvenanceTest(unittest.TestCase):
    def test_native_record_has_no_inherited_oracle_provenance(self):
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td)
            template = tmp / "oracle-template.jsonl"
            template.write_text('{"case_index": 0}\n', encoding="utf-8")
            template_sha = hashlib.sha256(template.read_bytes()).hexdigest()
            model = tmp / "model.gguf"
            model.write_bytes(b"model")
            model_dir = tmp / "model-dir"
            model_dir.mkdir()
            inherited = {
                "case_index": 0,
                "source": {"gguf": "/oracle/original.gguf", "gguf_dir": "/oracle"},
                "provenance": {
                    "oracle": "decider-ai GGUFEngine (n_seq_max=1) + _system_one_items/assemble",
                    "model_file": "/oracle/original.gguf",
                    "model_sha256": "oracle-sha",
                    "config_file": "/oracle/decider_config.json",
                    "config_sha256": "config-sha",
                    "decider_ai_commit": "91b6fa9b",
                    "llama_cpp_python_version": "0.3.36",
                    "llama_cpp_vendored_commit": "0c1e5709",
                    "torch_version": "2.16.0+cpu",
                    "transformers_version": "5.27.1",
                    "device": "cpu",
                    "dtype": "GGUF llama.cpp",
                },
                "rows": [{"ids": [1], "slots": [0], "logits": [[1.0, 2.0]]}],
                "answers": {"q": {"type": "choice", "choice": "A"}},
            }
            record = json.loads(json.dumps(inherited))
            provenance = native_records.build_native_provenance(
                engine="tintero-qwen4-sycl",
                engine_commit="deadbeef",
                device="Intel(R) Arc(TM) Pro B50 Graphics",
                backend="sycl",
                model_file=model,
                model_sha256="native-model-sha",
                config_sha256="config-sha",
                template_source=template,
                template_source_sha256=template_sha,
            )
            native_records.apply_native_metadata(record, provenance, model, model_dir)

            self.assertEqual(
                set(record["provenance"]),
                {"engine", "engine_commit", "device", "backend", "model_file",
                 "model_sha256", "config_sha256", "template_source"},
            )
            p = record["provenance"]
            self.assertEqual(p["engine"], "tintero-qwen4-sycl")
            self.assertEqual(p["engine_commit"], "deadbeef")
            self.assertEqual(p["device"], "Intel(R) Arc(TM) Pro B50 Graphics")
            self.assertEqual(p["backend"], "sycl")
            self.assertEqual(p["model_file"], str(model.resolve()))
            self.assertEqual(p["model_sha256"], "native-model-sha")
            self.assertEqual(p["config_sha256"], "config-sha")
            self.assertEqual(p["template_source"], {
                "file": str(template.resolve()), "sha256": template_sha,
            })
            for inherited_key in ("oracle", "dtype", "decider_ai_commit",
                                  "llama_cpp_python_version", "llama_cpp_vendored_commit",
                                  "torch_version", "transformers_version", "stamped"):
                self.assertNotIn(inherited_key, p)
            self.assertNotEqual(p["device"], "cpu")
            self.assertNotIn("original.gguf", str(record["source"]))
            self.assertEqual(record["source"], {
                "gguf": str(model.resolve()), "gguf_dir": str(model_dir.resolve()),
            })
            self.assertEqual(record["rows"], inherited["rows"])
            self.assertEqual(record["answers"], inherited["answers"])

    def test_include_logits_diagnostic_is_off_by_default(self):
        import os
        from serve.systemone import api
        saved = os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
        try:
            self.assertFalse(api.include_logits_enabled())
            for value in ("1", "yes"):
                os.environ[api.INCLUDE_LOGITS_ENV] = value
                self.assertTrue(api.include_logits_enabled())
            for value in ("", "0"):
                os.environ[api.INCLUDE_LOGITS_ENV] = value
                self.assertFalse(api.include_logits_enabled())
        finally:
            os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
            if saved is not None:
                os.environ[api.INCLUDE_LOGITS_ENV] = saved


if __name__ == "__main__":
    unittest.main()
