"""Unit tests for native record provenance rewriting (tools/systemone/native_records.py)."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
for path in (ROOT, ROOT / "tools" / "systemone"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import native_records  # noqa: E402


class _FakeResponse:
    def __init__(self, payload: dict):
        self.data = json.dumps(payload).encode("utf-8")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self):
        return self.data


class ResumeProvenanceTest(unittest.TestCase):
    def _expected(self, tmp: Path) -> dict:
        template = tmp / "oracle.jsonl"
        template.write_text('{"case_index": 0}\n', encoding="utf-8")
        return native_records.build_native_provenance(
            engine="tintero-hip", engine_commit="aaaaaaaa", device="hip0", backend="hip",
            model_file=tmp / "model.gguf", model_sha256="m" * 64,
            config_sha256="c" * 64, template_source=template, template_source_sha256=None)

    def test_matching_provenance_can_resume(self):
        with tempfile.TemporaryDirectory() as td:
            expected = self._expected(Path(td))
            records = [{"case_index": 0, "provenance": copy.deepcopy(expected)}]
            native_records.validate_resume_provenance(records, expected)

    def test_mismatched_provenance_refuses_resume(self):
        with tempfile.TemporaryDirectory() as td:
            expected = self._expected(Path(td))
            mutations = {
                "engine_commit": lambda p: p.__setitem__("engine_commit", "bbbbbbbb"),
                "model_sha256": lambda p: p.__setitem__("model_sha256", "x" * 64),
                "config_sha256": lambda p: p.__setitem__("config_sha256", "y" * 64),
                "template_sha256": lambda p: p["template_source"].__setitem__("sha256", "z" * 64),
                "template_file": lambda p: p["template_source"].__setitem__("file", "/other/oracle.jsonl"),
            }
            for name, mutate in mutations.items():
                with self.subTest(field=name):
                    old = copy.deepcopy(expected)
                    mutate(old)
                    records = [{"case_index": 0, "provenance": old}]
                    with self.assertRaisesRegex(RuntimeError, "refusing to resume"):
                        native_records.validate_resume_provenance(records, expected)

    def test_main_refuses_resume_when_engine_commit_changed(self):
        with tempfile.TemporaryDirectory() as td:
            adapter, argv = _resume_fixture(Path(td), old_commit="oldcommit")
            # The current run is at a different commit.
            argv[argv.index("oldcommit")] = "newcommit"
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(native_records, "DeciderAdapter", lambda *a, **k: adapter), \
                    mock.patch("urllib.request.urlopen",
                               side_effect=AssertionError("network must not be reached")):
                with self.assertRaisesRegex(RuntimeError, "refusing to resume"):
                    native_records.main()


def _resume_fixture(tmp: Path, *, old_commit: str, template_source: dict | None = None):
    """Write a minimal --http fixture whose only oracle case is already recorded."""
    from serve.test_systemone_common import make_tiny_adapter

    adapter = make_tiny_adapter()
    model = tmp / "model.gguf"
    model.write_bytes(b"model-bytes")
    model_sha = hashlib.sha256(model.read_bytes()).hexdigest()
    oracle = tmp / "oracle.jsonl"
    oracle.write_text(json.dumps({
        "case_index": 0,
        "provenance": {"model_sha256": model_sha, "config_sha256": adapter.config_sha256},
    }) + "\n", encoding="utf-8")
    template_sha = hashlib.sha256(oracle.read_bytes()).hexdigest()
    cases = tmp / "cases.jsonl"
    cases.write_text('{"model": "decider-2b", "state": "x", "questions": {}}\n', encoding="utf-8")
    model_dir = tmp / "model-dir"
    model_dir.mkdir()
    out = tmp / "out.jsonl"
    provenance = {
        "engine": "tintero-hip",
        "engine_commit": old_commit,
        "device": "hip",
        "backend": "hip",
        "model_file": str(model.resolve()),
        "model_sha256": model_sha,
        "config_sha256": adapter.config_sha256,
        "template_source": template_source or {
            "file": str(oracle.resolve()), "sha256": template_sha},
    }
    out.write_text(json.dumps({"case_index": 0, "provenance": provenance}) + "\n", encoding="utf-8")
    argv = [
        "native_records.py", "--http", "http://127.0.0.1:1", "--model", str(model),
        "--model-dir", str(model_dir), "--cases", str(cases), "--oracle", str(oracle),
        "--out", str(out), "--backend", "hip", "--engine-commit", old_commit,
        "--device", "hip", "--resume", "--limit", "1",
    ]
    return adapter, argv


class ServerModelHashTest(unittest.TestCase):
    def _payload(self, model_sha="a" * 64, *, include_entry=True, include_sha=True):
        backend = {"name": "native", "device": "hip0"}
        if include_sha:
            backend["model_sha256"] = model_sha
        entries = [{"id": "other", "backend": {"model_sha256": "b" * 64}}]
        if include_entry:
            entries.append({"id": "decider-2b", "backend": backend})
        return {"object": "list", "data": entries}

    def test_matching_server_model_hash_is_accepted(self):
        with mock.patch("urllib.request.urlopen", return_value=_FakeResponse(self._payload())):
            entry = native_records.http_verify_model_sha(
                "http://127.0.0.1:8080", 5.0, "decider-2b", "a" * 64)
        self.assertEqual(entry["id"], "decider-2b")
        self.assertEqual(entry["backend"]["device"], "hip0")

    def test_mismatched_or_missing_server_model_hash_raises(self):
        cases = {
            "mismatch": self._payload("c" * 64),
            "missing-sha": self._payload(include_sha=False),
            "missing-entry": self._payload(include_entry=False),
        }
        for name, payload in cases.items():
            with self.subTest(case=name), \
                    mock.patch("urllib.request.urlopen", return_value=_FakeResponse(payload)), \
                    self.assertRaises(RuntimeError):
                native_records.http_verify_model_sha(
                    "http://127.0.0.1:8080", 5.0, "decider-2b", "a" * 64)

    def test_main_refuses_mismatched_server_model_hash(self):
        with tempfile.TemporaryDirectory() as td:
            adapter, argv = _resume_fixture(Path(td), old_commit="samecommit")
            payload = self._payload("f" * 64)
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.object(native_records, "DeciderAdapter", lambda *a, **k: adapter), \
                    mock.patch("urllib.request.urlopen", return_value=_FakeResponse(payload)):
                with self.assertRaisesRegex(RuntimeError, "model_sha256"):
                    native_records.main()


class _FakeTemperature:
    """Row-aware slice of decider.temperature, enough to exercise by_options resolution."""

    @staticmethod
    def from_config(cfg):
        T = float(cfg.get("temperature", 1.0))
        if cfg.get("temperature_by_options"):
            spec = cfg["temperature_by_options"]
            m = {"by_options": (float(spec["a"]), float(spec["b"]), float(spec.get("min", 0.05)))}
        else:
            m = {k: float(v) for k, v in (cfg.get("temperature_by_type") or {}).items()}
        schema = (float(cfg.get("temperature_schema_first", T)), {})
        return (T, m), schema

    @staticmethod
    def for_types(T, m, types):
        if not m:
            return T
        return [m.get(t, T) for t in types]

    @staticmethod
    def for_items(T, m, items):
        if not m:
            return T
        if "by_options" in m:
            a, b, lo = m["by_options"]
            return [[max(lo, a + b * math.log(max(int(n), 2))) for n in it["nopts"]]
                    for it in items]
        return [[m.get(t, T) for t in it["types"]] for it in items]

    @staticmethod
    def slot_temperatures(temperature, items):
        if not isinstance(temperature, (list, tuple)):
            return temperature
        flat = []
        for t, it in zip(temperature, items):
            n = len(it["slots"])
            flat += list(t) if isinstance(t, (list, tuple)) else [t] * n
        return flat


class SlotTemperatureTest(unittest.TestCase):
    def test_temperature_by_options_is_resolved_per_slot(self):
        cfg = {"temperature": 2.465,
               "temperature_by_options": {"a": 10.124, "b": -1.633, "min": 0.05},
               "layout": "plain"}
        rows = [{"slots": [0, 1], "nopts": [3, 2], "types": ["choice", "choice"]}]
        temps = native_records.resolve_record_temperatures(cfg, rows, _FakeTemperature)
        expected3 = max(0.05, 10.124 - 1.633 * math.log(3))
        self.assertEqual(len(temps), 2)
        self.assertAlmostEqual(temps[0], expected3, places=6)
        self.assertAlmostEqual(temps[1], 10.124 - 1.633 * math.log(2), places=6)
        self.assertNotAlmostEqual(temps[0], 2.465, places=3)

    def test_scalar_temperature_without_by_options(self):
        cfg = {"temperature": 2.465, "temperature_by_type": {"choice": 2.465}, "layout": "plain"}
        rows = [{"slots": [0], "nopts": [3], "types": ["choice"]}]
        temps = native_records.resolve_record_temperatures(cfg, rows, _FakeTemperature)
        self.assertEqual(temps, [2.465])

    def test_rows_missing_slots_or_nopts_are_rejected(self):
        cfg = {"temperature": 2.465, "layout": "plain"}
        bad_rows = [
            {"nopts": [3], "types": ["choice"]},
            {"slots": [0], "types": ["choice"]},
            {"slots": None, "nopts": [3]},
            {"slots": [0], "nopts": None},
        ]
        for row in bad_rows:
            with self.subTest(row=row), self.assertRaisesRegex(RuntimeError, "slots/nopts"):
                native_records.resolve_record_temperatures(cfg, [row], _FakeTemperature)

    def test_reference_distributions_uses_row_aware_temperature(self):
        import types
        import numpy as np

        cfg = {"temperature": 2.465,
               "temperature_by_options": {"a": 10.124, "b": -1.633, "min": 0.05},
               "layout": "plain"}
        record = {
            "config": cfg,
            "rows": [{"slots": [2], "nopts": [3], "types": ["choice"],
                      "logits": [[1.2, 0.1, -0.8]]}],
            "index": [["q", "list", 0, 1]],
            "question_types": {"q": "choice"},
            "dists": {"q": {"type": "choice"}},
        }
        temp_mod = types.ModuleType("decider.temperature")
        temp_mod.from_config = _FakeTemperature.from_config
        temp_mod.for_types = _FakeTemperature.for_types
        temp_mod.for_items = _FakeTemperature.for_items
        temp_mod.slot_temperatures = _FakeTemperature.slot_temperatures
        def scaled_softmax(lg, temperature):
            z = np.asarray(lg, dtype=np.float64) / float(temperature)
            e = np.exp(z - z.max(axis=-1, keepdims=True))
            return e / e.sum(axis=-1, keepdims=True)
        temp_mod.scaled_softmax = scaled_softmax
        systemone_mod = types.ModuleType("decider.systemone")
        def combine_isolated(fits):
            total = sum(fits) or 1e-9
            return [f / total for f in fits], total
        systemone_mod.combine_isolated = combine_isolated
        decider_mod = types.ModuleType("decider")
        decider_mod.temperature = temp_mod
        decider_mod.systemone = systemone_mod
        torch_mod = types.ModuleType("torch")
        torch_mod.float32 = "float32"
        torch_mod.tensor = lambda arr, dtype=None: np.asarray(arr, dtype=np.float64)
        modules = {"decider": decider_mod, "decider.temperature": temp_mod,
                   "decider.systemone": systemone_mod, "torch": torch_mod}
        with mock.patch.dict(sys.modules, modules):
            got = native_records.reference_distributions(record)["q"][0]
        temp = max(0.05, 10.124 - 1.633 * math.log(3))
        z = np.asarray([1.2, 0.1, -0.8], dtype=np.float64) / temp
        e = np.exp(z - z.max())
        expected = (e / e.sum()).tolist()
        for a, b in zip(got, expected):
            self.assertAlmostEqual(a, b, places=6)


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
