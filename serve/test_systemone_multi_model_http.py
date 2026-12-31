"""Multi-model System One HTTP tests: Decider (SCORE v2) + d1 (SETSCORE v1).

Two resident fake ``--decision`` engines are spawned (``test_systemone_http_fake_engine``):
one speaking SCORE v2 and one speaking SETSCORE v1 (``--fake-setscore``).  The tiny
tokenizer adapters keep these tests runnable in the clean CI venv (no ``tokenizers``
extension, no model files, no GPU).  No d1-2B artifacts or values are present.
"""

from __future__ import annotations

import contextlib
import copy
import http.client
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine,  # noqa: E402
                          close_decision_stack, configured_decisions, decision_config,
                          decisions_config, serve, start_decision_stacks, wire_decision_stack)
from serve.server import main as server_main  # noqa: E402
from serve.systemone import registry as registry_mod  # noqa: E402
from serve.systemone.api import _resolve_model_id, select_model_id  # noqa: E402
from serve.systemone.fake_backend import FakeBackend  # noqa: E402
from serve.systemone.http import _http_model_id  # noqa: E402
from serve.systemone.native_backend import NativeBackend  # noqa: E402
from serve.systemone.registry import ModelRegistry  # noqa: E402
from serve.systemone.server_transport import DecisionEngineManager, ServerScoreTransport  # noqa: E402
from serve.systemone.types import SetRow, SetScoreRequest  # noqa: E402
from serve.systemone.wire_set import encode_set_score  # noqa: E402
from serve.test_systemone_common import make_tiny_adapter  # noqa: E402
from serve.test_systemone_set_common import make_tiny_d1_adapter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FAKE_ENGINE_MODULE = "serve.test_systemone_http_fake_engine"
DECIDER_QUESTIONS = {
    "dept": {
        "type": "choice",
        "instructions": "Which department?",
        "criteria": {"billing": "charges", "technical": "api"},
    },
    "urgency": {
        "type": "score",
        "instructions": "How urgent?",
        "criteria": ["none", "low", "high"],
    },
    "refund": {
        "type": "noul",
        "instructions": "Does the user ask for a refund?",
    },
}
D1_QUESTIONS = {
    "flag": {"type": "noul", "instructions": "Is it urgent?"},
    "dept": {
        "type": "choice",
        "instructions": "Which department?",
        "criteria": {"billing": "charges", "technical": None},
    },
    "multi": {
        "type": "choice",
        "instructions": "Which apply?",
        "criteria": {"billing": "charges", "shipping": None},
        "multiple": True,
    },
    "sev": {
        "type": "score",
        "instructions": "How severe?",
        "criteria": ["low", "medium", "high"],
    },
}


def _decider_body(**overrides):
    body = {
        "model": "decider-2b",
        "state": "customer wants a refund",
        "questions": copy.deepcopy(DECIDER_QUESTIONS),
    }
    body.update(overrides)
    return body


def _d1_body(**overrides):
    body = {
        "model": "d1-2b",
        "state": {"ticket": {"id": 7, "note": "café"}},
        "questions": copy.deepcopy(D1_QUESTIONS),
    }
    body.update(overrides)
    return body


def _script_exe(directory: Path, name: str) -> str:
    script = directory / f"{name}.py"
    script.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        f"from {FAKE_ENGINE_MODULE} import main\n"
        "sys.exit(main())\n",
        encoding="utf-8",
    )
    if os.name == "nt":
        bat = directory / f"{name}.bat"
        bat.write_text(f'@"{sys.executable}" "{script}" %*\r\n', encoding="utf-8")
        return str(bat)
    script.chmod(0o755)
    return str(script)


def _spawn_engine(directory: Path, name: str, *, setscore: bool,
                  extra_args: list[str] | None = None) -> StrataEngine:
    exe = _script_exe(directory, name)
    args = ["--decision", "--model", "fake.gguf"]
    if setscore:
        args.append("--fake-setscore")
    if extra_args:
        args.extend(extra_args)
    engine = StrataEngine(exe, args, cwd=str(ROOT))
    engine.route_score_lines = True
    return engine


def _send(port: int, method: str, path: str, body=None, headers: dict | None = None,
          timeout: float = 10.0):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        raw = body if isinstance(body, bytes) else (
            None if body is None else json.dumps(body).encode("utf-8"))
        hdrs = {"Content-Type": "application/json"}
        if headers:
            hdrs.update(headers)
        conn.request(method, path, body=raw, headers=hdrs)
        response = conn.getresponse()
        payload = response.read()
        return response.status, dict(response.getheaders()), payload
    finally:
        conn.close()


def _json(payload: bytes):
    return json.loads(payload.decode("utf-8"))


def _bounded_call(fn, timeout: float = 5.0, label: str = "call"):
    result = {}

    def run():
        try:
            result["value"] = (True, fn())
        except BaseException as exc:  # noqa: BLE001
            result["value"] = (False, exc)

    thread = threading.Thread(target=run, name=f"watchdog-{label}", daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise AssertionError(f"watchdog: {label} did not finish within {timeout:g} s")
    ok, value = result["value"]
    if not ok:
        raise value
    return value


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _reap(engine):
    if engine is None:
        return
    try:
        proc = getattr(engine, "proc", None)
        if proc is None:
            return
        if proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass
            proc.wait(timeout=5)
        for pipe in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
    except Exception:
        pass



def _reaped_within(pid: int, timeout_s: float) -> bool:
    """True once ``pid`` no longer exists (it was stopped and reaped by this process)."""
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        if time.monotonic() >= deadline:
            return False
        time.sleep(0.02)

class StartupAdapter:
    """Cheap adapter class for start_decision_stacks tests (no tokenizers needed)."""

    def __init__(self, model_dir=None, *, limits=None):
        self.model_dir = model_dir
        self.limits = limits

    def capabilities(self):
        return {"question_types": ["choice"], "state_formats": ["text", "json"],
                "readout": "rows"}

    def describe(self):
        return {"name": "startup"}


class StartupSetAdapter(StartupAdapter):
    def capabilities(self):
        return {**super().capabilities(), "readout": "set"}


class MultiModelHttpTest(unittest.TestCase):
    DECIDER_LIMIT = 2048
    D1_LIMIT = 4096

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="systemone-multi-http-")
        cls.dir = Path(cls.tmp.name)
        cls.decider_delay = cls.dir / "decider-delay"
        cls.decider_engine = _spawn_engine(
            cls.dir, "fake_score", setscore=False,
            extra_args=["--fake-delay-file", str(cls.decider_delay)])
        cls.d1_engine = _spawn_engine(cls.dir, "fake_setscore", setscore=True)
        cls.decider_manager = DecisionEngineManager(
            cls.decider_engine,
            ServerScoreTransport(cls.decider_engine, timeout_s=5.0),
            lambda tr: NativeBackend(tr, model_sha256="a" * 64),
            start_timeout_s=5.0,
        )
        cls.d1_manager = DecisionEngineManager(
            cls.d1_engine,
            ServerScoreTransport(cls.d1_engine, timeout_s=5.0),
            lambda tr: NativeBackend(tr, model_sha256="b" * 64),
            start_timeout_s=5.0,
        )
        decider_adapter = make_tiny_adapter(limits={
            "max_request_bytes": cls.DECIDER_LIMIT,
            "max_state_bytes": cls.DECIDER_LIMIT,
            "max_questions": 8,
            "max_rows": 16,
        })
        d1_adapter = make_tiny_d1_adapter(limits={
            "max_request_bytes": cls.D1_LIMIT,
            "max_state_bytes": cls.D1_LIMIT,
            "max_questions": 16,
            "max_rows": 32,
        })
        cls.registry = ModelRegistry()
        cls.registry.register("decider-2b", lambda: decider_adapter)
        cls.registry.register("d1-2b", lambda: d1_adapter)
        cls.registry.get("decider-2b")
        cls.registry.get("d1-2b")
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="mock")
        cfg = {"decisions": [
            {"model": "decider-2b", "adapter": "decider", "gguf": "decider.gguf",
             "max_requests": 2},
            {"model": "d1-2b", "adapter": "d1", "gguf": "d1.gguf", "max_requests": 3},
        ]}
        decisions = decisions_config(cfg)
        stack = (
            [cls.decider_engine, cls.d1_engine],
            cls.registry,
            {"decider-2b": cls.decider_manager, "d1-2b": cls.d1_manager},
            {"decider-2b": cls.DECIDER_LIMIT, "d1-2b": cls.D1_LIMIT},
        )
        wire_decision_stack(cls.svc, cfg, decisions, stack)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.decider_manager.close()
        cls.d1_manager.close()
        _reap(cls.decider_engine)
        _reap(cls.d1_engine)
        cls.tmp.cleanup()

    def post(self, body, timeout: float = 10.0):
        return _bounded_call(
            lambda: _send(self.port, "POST", "/v1/systemone", body=body, timeout=timeout),
            timeout=timeout, label="POST")

    def test_routes_by_model_to_score_and_setscore_engines(self):
        status, _, raw = self.post(_decider_body())
        self.assertEqual(status, 200, raw)
        payload = _json(raw)
        self.assertEqual(payload["model"], "decider-2b")
        self.assertEqual(set(payload["answers"]), set(DECIDER_QUESTIONS))
        self.assertEqual(payload["answers"]["dept"]["type"], "choice")
        self.assertEqual(payload["answers"]["urgency"]["type"], "score")
        self.assertEqual(payload["answers"]["refund"]["type"], "noul")
        self.assertEqual(payload["x_tintero"]["rows"], 5)
        self.assertIs(payload["x_tintero"]["simulated"], False)
        self.assertIn("rows_ms", payload["x_tintero"]["engine_timings"])
        self.assertNotIn("sets_ms", payload["x_tintero"]["engine_timings"])

        status, _, raw = self.post(_d1_body())
        self.assertEqual(status, 200, raw)
        payload = _json(raw)
        self.assertEqual(payload["model"], "d1-2b")
        self.assertEqual(set(payload["answers"]), set(D1_QUESTIONS))
        self.assertEqual(payload["answers"]["flag"]["type"], "noul")
        self.assertIn(payload["answers"]["dept"]["choice"], {"billing", "technical"})
        self.assertEqual(payload["answers"]["multi"]["type"], "choice")
        self.assertIn("choices", payload["answers"]["multi"])
        self.assertEqual(payload["answers"]["sev"]["type"], "score")
        self.assertEqual(payload["answers"]["sev"]["legend"],
                         {"0": "low", "1": "medium", "2": "high"})
        # One packed set of four questions (multiple contributes two slots).
        self.assertEqual(payload["x_tintero"]["rows"], 1)
        self.assertIn("sets_ms", payload["x_tintero"]["engine_timings"])
        self.assertNotIn("rows_ms", payload["x_tintero"]["engine_timings"])
        self.assertEqual(payload["usage"], {
            "input_tokens": payload["usage"]["input_tokens"], "output_tokens": 0})

    def test_capabilities_and_unsupported_features_are_per_model(self):
        # multiple is supported by d1 and rejected for Decider.
        decider_multi = _decider_body()
        decider_multi["questions"]["dept"]["multiple"] = True
        status, _, raw = self.post(decider_multi)
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "unsupported_capability")

        d1_multi = _d1_body()
        status, _, raw = self.post(d1_multi)
        self.assertEqual(status, 200, raw)

        # d1 option keys do not include abstain_below / max_state_tokens / isolated.
        for option in ({"abstain_below": 0.2}, {"max_state_tokens": 16},
                       {"isolated": True}):
            with self.subTest(option=option):
                body = _d1_body(options=option)
                status, _, raw = self.post(body)
                self.assertEqual(status, 400, raw)
                self.assertEqual(_json(raw)["error"]["code"], "unsupported_capability")
        # Decider accepts abstain_below 0.0 and isolated.
        status, _, raw = self.post(_decider_body(options={"abstain_below": 0.0,
                                                          "isolated": False}))
        self.assertEqual(status, 200, raw)

        # d1 rejects state=null; Decider accepts null state (the generic core does).
        status, _, raw = self.post(_d1_body(state=None))
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "unsupported_capability")
        # d1 requires an explicit question type; Decider defaults to choice.
        d1_no_type = _d1_body()
        del d1_no_type["questions"]["flag"]["type"]
        status, _, raw = self.post(d1_no_type)
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "invalid_request")
        decider_no_type = _decider_body()
        del decider_no_type["questions"]["dept"]["type"]
        status, _, raw = self.post(decider_no_type)
        self.assertEqual(status, 200, raw)

        # independent=false is supported by Decider (joint rows), rejected by d1.
        status, _, raw = self.post(_d1_body(independent=False))
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "unsupported_capability")
        status, _, raw = self.post(_decider_body(independent=False))
        self.assertEqual(status, 200, raw)

    def test_models_lists_every_decision_model_with_capabilities_and_backend(self):
        status, _, raw = _send(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200, raw)
        entries = {e["id"]: e for e in _json(raw)["data"]}
        self.assertEqual(list(entries), ["mock", "decider-2b", "d1-2b"])
        self.assertNotIn("capabilities", entries["mock"])
        decider = entries["decider-2b"]
        d1 = entries["d1-2b"]
        self.assertEqual(decider["status"], {"value": "loaded"})
        self.assertEqual(d1["status"], {"value": "loaded"})
        self.assertEqual(decider["context_length"], 4096)
        self.assertEqual(d1["context_length"], 4096)
        self.assertIs(decider["simulated"], False)
        self.assertIs(d1["simulated"], False)
        self.assertIn("choice", decider["capabilities"]["question_types"])
        self.assertNotIn("readout", decider["capabilities"])
        self.assertEqual(decider["backend"]["name"], "native")
        self.assertNotIn("readout", decider["backend"])
        self.assertEqual(d1["capabilities"]["readout"], "set")
        self.assertEqual(d1["capabilities"]["option_keys"], ["independent", "layout"])
        self.assertIn("multiple", d1["capabilities"]["question_keys"]["choice"])
        self.assertFalse(d1["capabilities"]["null_state"])
        self.assertEqual(d1["capabilities"]["limits"], {
            "max_request_bytes": self.D1_LIMIT,
            "max_state_bytes": self.D1_LIMIT,
            "max_questions": 16,
            "max_rows": 32,
        })
        self.assertEqual(d1["capabilities"]["limits"]["max_questions"], 16)
        self.assertEqual(decider["capabilities"]["limits"]["max_questions"], 8)
        self.assertEqual(d1["backend"]["readout"], "set")
        self.assertEqual(d1["backend"]["set_limits"]["max_slots_per_set"], 256)
        self.assertEqual(d1["adapter"]["name"], "d1")
        self.assertEqual(d1["adapter"]["readout"], "set")

    def test_unknown_and_missing_model_errors(self):
        status, _, raw = self.post(_d1_body(model="does-not-exist"))
        self.assertEqual(status, 503, raw)
        self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")
        self.assertIn("does-not-exist", _json(raw)["error"]["message"])
        status, _, raw = self.post(_decider_body(model="does-not-exist"))
        self.assertEqual(status, 503, raw)
        self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")
        body = _decider_body()
        body.pop("model")
        status, _, raw = self.post(body)
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "invalid_request")

    def test_unknown_and_nonstring_model_with_saturated_admission_in_multi_mode(self):
        decider_slot = self.svc.systemone_model_admissions["decider-2b"]
        d1_slot = self.svc.systemone_model_admissions["d1-2b"]
        for _ in range(2):
            self.assertTrue(decider_slot.acquire(blocking=False))
        for _ in range(3):
            self.assertTrue(d1_slot.acquire(blocking=False))
        try:
            status, _, raw = self.post(_decider_body(model="does-not-exist"))
            self.assertEqual(status, 503, raw)
            msg = _json(raw)["error"]["message"]
            self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")
            self.assertIn("does-not-exist", msg)
            self.assertNotIn("busy", msg)
            status, _, raw = self.post(_decider_body(model=123))
            self.assertEqual(status, 400, raw)
            self.assertEqual(_json(raw)["error"]["code"], "invalid_request")
            self.assertNotIn("busy", _json(raw)["error"]["message"])
        finally:
            for _ in range(2):
                decider_slot.release()
            for _ in range(3):
                d1_slot.release()

    def test_d1_request_completes_while_decider_request_is_in_flight(self):
        self.decider_delay.write_text("0.8", encoding="utf-8")
        result = {}
        errors = []

        def slow_decider():
            try:
                result["decider"] = _send(self.port, "POST", "/v1/systemone",
                                          body=_decider_body(), timeout=10.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        thread = threading.Thread(target=slow_decider, daemon=True)
        thread.start()
        try:
            self.assertTrue(
                _wait_until(lambda: bool(self.decider_engine._routes), timeout=2.0),
                "Decider request did not enter the engine transport")
            started = time.monotonic()
            status, _, raw = self.post(_d1_body())
            elapsed = time.monotonic() - started
            self.assertEqual(status, 200, raw)
            self.assertLess(elapsed, 0.5, "d1 waited for the in-flight Decider request")
            self.assertTrue(thread.is_alive(), "Decider request finished before the d1 check")
        finally:
            self.decider_delay.write_text("0", encoding="utf-8")
            thread.join(timeout=5.0)
        self.assertFalse(thread.is_alive(), "watchdog: Decider request did not finish")
        self.assertEqual(errors, [])
        self.assertEqual(result["decider"][0], 200)

    def test_per_model_body_limits(self):
        # Same-sized state: above Decider's 2048-byte limit, below d1's 4096.
        large = "s" * 2500
        status, _, raw = self.post(_decider_body(state=large))
        self.assertEqual(status, 413, raw)
        error = _json(raw)["error"]
        self.assertEqual(error["code"], "request_too_large")
        self.assertIn("2048", error["message"])
        status, _, raw = self.post(_d1_body(state=large))
        self.assertEqual(status, 200, raw)
        # Over the largest configured raw body limit: 413 before JSON parsing.
        status, _, raw = self.post(b"x" * (self.D1_LIMIT + 100))
        self.assertEqual(status, 413, raw)
        self.assertEqual(_json(raw)["error"]["code"], "request_too_large")

    def test_per_model_question_limits(self):
        questions = {
            f"q{i}": {"type": "noul", "instructions": f"Is it number {i}?"}
            for i in range(10)
        }
        status, _, raw = self.post(_decider_body(questions=questions))
        self.assertEqual(status, 413, raw)
        self.assertEqual(_json(raw)["error"]["code"], "request_too_large")
        self.assertIn("max_questions", _json(raw)["error"]["message"])
        status, _, raw = self.post(_d1_body(questions=questions))
        self.assertEqual(status, 200, raw)
        self.assertEqual(len(_json(raw)["answers"]), 10)

    def test_per_model_admission_limits(self):
        decider_slot = self.svc.systemone_model_admissions["decider-2b"]
        d1_slot = self.svc.systemone_model_admissions["d1-2b"]
        for _ in range(2):
            self.assertTrue(decider_slot.acquire(blocking=False))
        try:
            status, _, raw = self.post(_decider_body())
            self.assertEqual(status, 503, raw)
            error = _json(raw)["error"]["code"]
            self.assertEqual(error, "model_not_loaded")
            self.assertIn("System One is busy: 2 request", _json(raw)["error"]["message"])
            self.assertIn("decisions[0].max_requests", _json(raw)["error"]["message"])
            # d1 has its own admission slots and still answers.
            for _ in range(3):
                status, _, raw = self.post(_d1_body())
                self.assertEqual(status, 200, raw)
        finally:
            for _ in range(2):
                decider_slot.release()
        for _ in range(3):
            self.assertTrue(d1_slot.acquire(blocking=False))
        try:
            status, _, raw = self.post(_d1_body())
            self.assertEqual(status, 503, raw)
            self.assertIn("System One is busy: 3 request", _json(raw)["error"]["message"])
            self.assertIn("decisions[1].max_requests", _json(raw)["error"]["message"])
            status, _, raw = self.post(_decider_body())
            self.assertEqual(status, 200, raw)
        finally:
            for _ in range(3):
                d1_slot.release()
        # Both models work again after release.
        self.assertEqual(self.post(_decider_body())[0], 200)
        self.assertEqual(self.post(_d1_body())[0], 200)

    def test_mixed_concurrent_requests_do_not_mix_or_serialize_wrongly(self):
        decider_bodies = [
            _decider_body(state=f"decider case {i}")
            for i in range(2)
        ]
        d1_bodies = [
            _d1_body(state={"ticket": {"id": i, "note": f"note {i}"}})
            for i in range(2)
        ]
        expected = {}
        for i, body in enumerate(decider_bodies):
            status, _, raw = self.post(body)
            self.assertEqual(status, 200, raw)
            expected[("decider", i)] = (body["model"], _json(raw)["answers"])
        for i, body in enumerate(d1_bodies):
            status, _, raw = self.post(body)
            self.assertEqual(status, 200, raw)
            expected[("d1", i)] = (body["model"], _json(raw)["answers"])

        requests = []
        for i in range(2):
            requests.append((("decider", i), decider_bodies[i], expected[("decider", i)]))
            requests.append((("d1", i), d1_bodies[i], expected[("d1", i)]))
        results = {}
        errors = []

        def one(key, body):
            try:
                results[key] = _send(self.port, "POST", "/v1/systemone", body=body, timeout=10.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append((key, exc))

        threads = [threading.Thread(target=one, args=(key, body), daemon=True)
                   for key, body, _exp in requests]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 15.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        self.assertFalse(any(thread.is_alive() for thread in threads),
                         "watchdog: mixed concurrent requests did not finish")
        self.assertEqual(errors, [])
        model_ids = {"decider": "decider-2b", "d1": "d1-2b"}
        for key, _body, (_model, answers) in requests:
            status, _, raw = results[key]
            self.assertEqual(status, 200, (key, raw))
            payload = _json(raw)
            self.assertEqual(payload["model"], model_ids[key[0]])
            self.assertEqual(payload["answers"], answers, key)

    def test_one_engine_failure_does_not_affect_the_other(self):
        # SERR failure from the SCORE engine (synthetic sentinel token 1003 -> engine_error).
        status, _, raw = self.post(_decider_body(state="before\x03after"))
        self.assertEqual(status, 500, raw)
        self.assertEqual(_json(raw)["error"]["code"], "engine_error")
        status, _, raw = self.post(_d1_body())
        self.assertEqual(status, 200, raw)

        # SERR failure from the SETSCORE engine (token 1001 -> too_long -> 413).
        status, _, raw = self.post(_d1_body(state="before\x01after"))
        self.assertEqual(status, 413, raw)
        self.assertEqual(_json(raw)["error"]["code"], "state_too_long")
        status, _, raw = self.post(_decider_body())
        self.assertEqual(status, 200, raw)

        # Process death of the SETSCORE engine: Decider keeps serving; d1 reports
        # error in /v1/models and recovers on demand on the next request.
        status, _, raw = self.post(_d1_body(state="kill\x04me"))
        self.assertEqual(status, 500, raw)
        self.assertEqual(_json(raw)["error"]["code"], "engine_error")
        status, _, raw = self.post(_decider_body())
        self.assertEqual(status, 200, raw)
        self.assertTrue(_wait_until(lambda: not self.d1_engine.alive(), timeout=2.0))
        status, _, raw = _send(self.port, "GET", "/v1/models")
        entries = {e["id"]: e for e in _json(raw)["data"]}
        self.assertEqual(entries["d1-2b"]["status"], {"value": "error"})
        self.assertEqual(entries["decider-2b"]["status"], {"value": "loaded"})
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status, _, raw = self.post(_d1_body())
        self.assertEqual(status, 200, raw)
        self.assertTrue(self.d1_engine.alive())

        # Process death of the SCORE engine: d1 keeps serving; decider recovers.
        status, _, raw = self.post(_decider_body(state="kill\x04me"))
        self.assertEqual(status, 500, raw)
        status, _, raw = self.post(_d1_body())
        self.assertEqual(status, 200, raw)
        self.assertTrue(_wait_until(lambda: not self.decider_engine.alive(), timeout=2.0))
        status, _, raw = _send(self.port, "GET", "/v1/models")
        entries = {e["id"]: e for e in _json(raw)["data"]}
        self.assertEqual(entries["decider-2b"]["status"], {"value": "error"})
        self.assertEqual(entries["d1-2b"]["status"], {"value": "loaded"})
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status, _, raw = self.post(_decider_body())
        self.assertEqual(status, 200, raw)
        self.assertTrue(self.decider_engine.alive())


class SetScoreStallTest(unittest.TestCase):
    def test_setscore_write_respects_deadline_and_retires_stalled_engine(self):
        with tempfile.TemporaryDirectory(prefix="systemone-stall-setscore-") as tmp:
            engine = _spawn_engine(
                Path(tmp), "fake_setscore_stall", setscore=True,
                extra_args=["--fake-stdin-stall"])
            try:
                transport = ServerScoreTransport(engine, timeout_s=0.2)
                rid = transport.next_rid()
                request = SetScoreRequest(
                    prefix_ids=[1] * 60000,
                    sets=[SetRow(suffix_ids=[2], q_lens=[1], slots=[60000],
                                 candidate_ids=[[1]])],
                )
                line = encode_set_score(rid, request)
                self.assertGreater(len(line), 65536)
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    _bounded_call(
                        lambda: list(transport.score_lines(rid, line)),
                        timeout=3.0, label="stalled-setscore-write")
                self.assertLess(time.monotonic() - started, 1.0)
                self.assertTrue(_wait_until(lambda: not engine.alive(), timeout=2.0),
                                "stalled SETSCORE engine was not retired after write timeout")
                self.assertTrue(engine.ended)
                acquired = engine._stdin_lock.acquire(timeout=0.5)
                if acquired:
                    engine._stdin_lock.release()
                self.assertTrue(acquired, "engine _stdin_lock stayed held after SETSCORE write timeout")
                self.assertTrue(transport.wait_for_drains(2.0))
                self.assertNotIn(int(rid), engine._routes)
            finally:
                _reap(engine)


class DecisionsConfigTest(unittest.TestCase):
    def _entry(self, model, **overrides):
        entry = {
            "model": model,
            "adapter": "decider",
            "gguf": f"{model}.gguf",
            "exe": "/bin/fake-engine",
            "args": ["--max-context", "4096"],
            "env": {"TINTERO_FAKE": model},
            "cwd": ".",
            "start_timeout_s": 5,
            "max_requests": 3,
            "limits": {"max_request_bytes": 1234},
        }
        entry.update(overrides)
        return entry

    def test_single_decision_object_is_unchanged(self):
        cfg = {"decision": self._entry("decider-2b")}
        single = decision_config(cfg)
        self.assertEqual(single["model"], "decider-2b")
        self.assertIn("--decision", single["args"])
        self.assertEqual(configured_decisions(cfg), [single])

    def test_decisions_list_parses_entries_and_independent_fields(self):
        cfg = {"decisions": [
            self._entry("decider-2b"),
            self._entry("d1-2b", adapter="d1", exe="/bin/lfm3",
                        args=["--model", "d1.gguf"], env={"D1": "1"},
                        cwd="/tmp", start_timeout_s=9, max_requests=2,
                        limits={"max_request_bytes": 4321}),
        ]}
        decisions = decisions_config(cfg)
        self.assertEqual([d["model"] for d in decisions], ["decider-2b", "d1-2b"])
        self.assertEqual(decisions[0]["exe"], "/bin/fake-engine")
        self.assertEqual(decisions[1]["exe"], "/bin/lfm3")
        self.assertEqual(decisions[0]["adapter"], "decider")
        self.assertEqual(decisions[1]["adapter"], "d1")
        self.assertEqual(decisions[1]["args"], ["--model", "d1.gguf", "--decision"])
        self.assertEqual(decisions[1]["env"], {"D1": "1"})
        self.assertEqual(decisions[1]["cwd"], "/tmp")
        self.assertEqual(decisions[1]["start_timeout_s"], 9.0)
        self.assertEqual(decisions[1]["max_requests"], 2)
        self.assertEqual(decisions[1]["limits"], {"max_request_bytes": 4321})
        self.assertEqual(configured_decisions(cfg), decisions)

    def test_decisions_validation_rejects_bad_blocks(self):
        entry = self._entry("decider-2b")
        bad = [
            {"decision": entry, "decisions": [entry]},
            {"decisions": []},
            {"decisions": "nope"},
            {"decisions": [entry, entry]},
            {"decisions": [entry, self._entry("decider-2b", exe="/bin/other")]},
            {"decisions": [entry, {**entry, "model": "d1-2b", "adapter": "nope"}]},
            {"decisions": [entry, {**entry, "model": "d1-2b", "max_requests": 0}]},
            {"decisions": [entry, "not-an-object"]},
        ]
        for cfg in bad:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                configured_decisions(cfg)

    def test_start_decision_stacks_starts_and_closes_every_engine(self):
        with tempfile.TemporaryDirectory(prefix="systemone-stacks-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            spawn_score = tmpdir / "spawn-score"
            spawn_set = tmpdir / "spawn-set"
            cfg = {
                "exe": exe,
                "decisions": [
                    {
                        "model": "decider-2b",
                        "adapter": "decider",
                        "gguf": "score.gguf",
                        "exe": exe,
                        "args": ["--max-context", "4096", "--fake-spawn-file", str(spawn_score)],
                        "limits": {"max_request_bytes": 2048},
                    },
                    {
                        "model": "d1-2b",
                        "adapter": "d1",
                        "gguf": "set.gguf",
                        "exe": exe,
                        "args": ["--max-context", "4096", "--fake-setscore",
                                 "--fake-spawn-file", str(spawn_set)],
                        "limits": {"max_request_bytes": 4096},
                    },
                ],
            }
            with mock.patch.dict(registry_mod.ADAPTERS, {
                "decider": (__name__, "StartupAdapter"),
                "d1": (__name__, "StartupSetAdapter"),
            }):
                decisions = configured_decisions(cfg)
                stack = start_decision_stacks(cfg, decisions,
                                              native_backend_factory=NativeBackend)
            self.assertIsNotNone(stack)
            engines, registry, backends, model_limits = stack
            try:
                self.assertEqual(len(engines), 2)
                self.assertEqual(registry.model_ids(), ["decider-2b", "d1-2b"])
                self.assertEqual(set(backends), {"decider-2b", "d1-2b"})
                self.assertEqual(model_limits, {"decider-2b": 2048, "d1-2b": 4096})
                self.assertTrue(all(e.alive() for e in engines))
                self.assertEqual(backends["decider-2b"].describe()["engine"], "fake")
                d1_desc = backends["d1-2b"].describe()
                self.assertEqual(d1_desc["readout"], "set")
                self.assertEqual(d1_desc["set_limits"]["max_slots_per_set"], 256)
                self.assertEqual(
                    len(spawn_score.read_text(encoding="utf-8").splitlines()), 1)
                self.assertEqual(
                    len(spawn_set.read_text(encoding="utf-8").splitlines()), 1)
            finally:
                close_decision_stack(engines, list(backends.values()))
            self.assertTrue(_wait_until(lambda: all(e.proc.poll() is not None for e in engines),
                                        timeout=3.0))
            self.assertTrue(all(not e.alive() for e in engines))

    def _service(self):
        tok = ByteTokenizer()
        return Service(MockEngine(tok, "hello", max_context=4096), tok,
                       ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="mock")

    def test_wire_decision_stack_legacy_single_and_saturated_unknown_model(self):
        cfg = {"decision": self._entry("decider-2b", max_requests=1,
                                       limits={"max_request_bytes": 1234})}
        decision = decision_config(cfg)
        registry = ModelRegistry().register("decider-2b", lambda: make_tiny_adapter())
        backend = FakeBackend()
        svc = self._service()
        engines, managers = wire_decision_stack(
            svc, cfg, [decision],
            ([], registry, {"decider-2b": backend}, {"decider-2b": 1234}))
        self.assertEqual(engines, [])
        self.assertEqual(managers, [backend])
        self.assertIs(svc.systemone_registry, registry)
        self.assertEqual(svc.systemone_backends, {"decider-2b": backend})
        self.assertEqual(svc.systemone_model_limits, {})
        self.assertEqual(svc.systemone_model_admissions, {})
        self.assertEqual(svc.systemone_model_max_requests, {})
        self.assertEqual(svc.systemone_model_labels, {})
        self.assertEqual(svc.systemone_max_request_bytes, 1234)
        self.assertEqual(svc.systemone_max_requests, 1)
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            self.assertTrue(svc.systemone_admission.acquire(blocking=False))
            try:
                for model in ("no-such-model", 123):
                    status, _, raw = _send(port, "POST", "/v1/systemone",
                                           body=_decider_body(model=model))
                    self.assertEqual(status, 503, raw)
                    err = _json(raw)["error"]
                    self.assertEqual(err["code"], "model_not_loaded")
                    self.assertIn("busy", err["message"])
                    self.assertIn("decision.max_requests", err["message"])
            finally:
                svc.systemone_admission.release()
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_wire_decision_stack_multi_models_per_model_maps(self):
        cfg = {"decisions": [
            self._entry("decider-2b", max_requests=2, limits={"max_request_bytes": 2048}),
            self._entry("d1-2b", adapter="d1", max_requests=5,
                        limits={"max_request_bytes": 4096}),
        ]}
        decisions = decisions_config(cfg)
        registry = ModelRegistry()
        registry.register("decider-2b", lambda: make_tiny_adapter())
        registry.register("d1-2b", lambda: make_tiny_d1_adapter())
        backends = {"decider-2b": FakeBackend(), "d1-2b": FakeBackend()}
        svc = self._service()
        engines = [object(), object()]
        got_engines, managers = wire_decision_stack(
            svc, cfg, decisions,
            (engines, registry, backends, {"decider-2b": 2048, "d1-2b": 4096}))
        self.assertIs(got_engines, engines)
        self.assertEqual(managers, [backends["decider-2b"], backends["d1-2b"]])
        self.assertIs(svc.systemone_registry, registry)
        self.assertEqual(svc.systemone_backends, backends)
        self.assertEqual(svc.systemone_model_limits, {"decider-2b": 2048, "d1-2b": 4096})
        self.assertEqual(svc.systemone_model_max_requests, {"decider-2b": 2, "d1-2b": 5})
        self.assertEqual(svc.systemone_model_labels,
                         {"decider-2b": "decisions[0]", "d1-2b": "decisions[1]"})
        self.assertEqual(svc.systemone_max_request_bytes, 4096)
        self.assertEqual(set(svc.systemone_model_admissions), {"decider-2b", "d1-2b"})

    def test_duplicate_model_ids_rejected_through_main_argparse(self):
        entry = self._entry("decider-2b")
        cfg = {"decisions": [entry, {**entry, "exe": "/bin/other"}]}
        with tempfile.TemporaryDirectory(prefix="systemone-dup-") as tmp:
            path = Path(tmp) / "dup.json"
            path.write_text(json.dumps(cfg), encoding="utf-8")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    server_main(["--engine", "mock", "--config", str(path)])
        self.assertEqual(cm.exception.code, 2)
        self.assertIn("decisions[1].model", err.getvalue())
        self.assertIn("duplicated", err.getvalue())

    def test_start_errors_name_decisions_index(self):
        with tempfile.TemporaryDirectory(prefix="systemone-entry-errors-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            cfg = {"decisions": [
                {"model": "decider-2b", "adapter": "decider", "gguf": "a.gguf", "exe": exe},
                {"model": "d1-2b", "adapter": "d1", "gguf": "b.gguf"},
            ]}
            decisions = decisions_config(cfg)
            factory = mock.Mock(side_effect=AssertionError("engine must not spawn"))
            with self.assertRaises(ValueError) as cm:
                start_decision_stacks(cfg, decisions, engine_factory=factory)
            self.assertIn("decisions[1]", str(cm.exception))
            self.assertIn("exe", str(cm.exception))
            factory.assert_not_called()

            model0 = tmpdir / "m0.gguf"
            model1 = tmpdir / "m1.gguf"
            model0.write_bytes(b"a")
            model1.write_bytes(b"b")
            cfg = {"decisions": [
                {"model": "decider-2b", "adapter": "decider", "gguf": str(model0), "exe": exe},
                {"model": "d1-2b", "adapter": "d1", "gguf": str(model1), "exe": exe,
                 "model_sha256": "0" * 64},
            ]}
            with mock.patch.dict(registry_mod.ADAPTERS, {
                "decider": (__name__, "StartupAdapter"),
                "d1": (__name__, "StartupSetAdapter"),
            }):
                decisions = decisions_config(cfg)
                with self.assertRaises(ValueError) as cm:
                    start_decision_stacks(cfg, decisions, engine_factory=factory)
            self.assertIn("decisions[1].model_sha256 mismatch", str(cm.exception))
            factory.assert_not_called()

    def test_readout_mismatch_refused_with_entry_label(self):
        with tempfile.TemporaryDirectory(prefix="systemone-readout-mismatch-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            spawn_score = tmpdir / "spawn-score"
            spawn_set = tmpdir / "spawn-set"
            cfg = {
                "exe": exe,
                "decisions": [
                    {
                        "model": "decider-2b",
                        "adapter": "decider",
                        "gguf": "score.gguf",
                        "exe": exe,
                        "args": ["--max-context", "4096", "--fake-spawn-file", str(spawn_score)],
                    },
                    {
                        "model": "d1-2b",
                        "adapter": "d1",
                        "gguf": "set.gguf",
                        "exe": exe,
                        "args": ["--max-context", "4096", "--fake-setscore",
                                 "--fake-spawn-file", str(spawn_set)],
                    },
                ],
            }
            # Both adapters claim rows while the d1 engine speaks SETSCORE (readout=set).
            with mock.patch.dict(registry_mod.ADAPTERS, {
                "decider": (__name__, "StartupAdapter"),
                "d1": (__name__, "StartupAdapter"),
            }):
                decisions = configured_decisions(cfg)
                with self.assertRaises(ValueError) as cm:
                    start_decision_stacks(cfg, decisions,
                                          native_backend_factory=NativeBackend)
            self.assertIn("decisions[1]", str(cm.exception))
            self.assertIn("readout", str(cm.exception))
            self.assertIn("'rows'", str(cm.exception))
            self.assertIn("'set'", str(cm.exception))
            # Both engines were started; the failed startup must have stopped and reaped them.
            for spawn in (spawn_score, spawn_set):
                pids = [int(x) for x in spawn.read_text(encoding="utf-8").split()]
                self.assertEqual(len(pids), 1, spawn.name)
                self.assertTrue(_reaped_within(pids[0], 5.0), f"{spawn.name} pid {pids[0]} still running")

    def test_shared_model_resolution_matches_api_and_http(self):
        one = ModelRegistry().register("decider-2b", lambda: make_tiny_adapter())
        registries = [one, {"decider-2b": object()}, {"a": object(), "b": object()}, {}, None]
        bodies = [
            {"model": "decider-2b"}, {"model": "nope"}, {}, {"model": None},
            {"model": ""}, {"model": 123}, {"model": True}, "not-a-dict", None,
        ]
        for registry in registries:
            for body in bodies:
                with self.subTest(registry=type(registry).__name__, body=body):
                    got = _http_model_id(body, registry)
                    self.assertEqual(select_model_id(body, registry), got)
                    if isinstance(body, dict):
                        if got is None:
                            with self.assertRaises(Exception):
                                _resolve_model_id(body, registry)
                        else:
                            self.assertEqual(_resolve_model_id(body, registry), got)


if __name__ == "__main__":
    unittest.main()
