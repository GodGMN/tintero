"""System One HTTP endpoint, /v1/models listing, transport and server config tests.

All engine interaction goes through a test-only fake ``--decision`` engine script
(``serve/test_systemone_http_fake_engine.py``) speaking contract v2, spawned as the
real resident engine would be.  The tiny tokenizer adapter keeps these tests runnable
in the clean CI venv (no ``tokenizers`` extension, no model download, no GPU).
"""

from __future__ import annotations

import contextlib
import hashlib
import http.client
import io
import itertools
import json
import os
import queue
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.prefix_scope import DOMAIN  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, StrataEngine, decision_config,  # noqa: E402
                          decision_engine_args, decision_engine_env, engine_args, serve,
                          start_decision_stack, worker_env)
from serve.systemone import registry as registry_mod  # noqa: E402
from serve.systemone.errors import (EngineError, InvalidRequest, ModelNotLoaded,  # noqa: E402
                                    StateTooLong, SystemOneError)
from serve.systemone.fake_backend import FakeBackend  # noqa: E402
from serve.systemone.http import (DEFAULT_MAX_REQUESTS, systemone_model_entries,  # noqa: E402
                                  handle_systemone_http)
from serve.systemone.registry import ModelRegistry  # noqa: E402
from serve.systemone.server_transport import (DEFAULT_MAX_RESPONSE_TIMEOUTS,  # noqa: E402
                                                DEFAULT_SCORE_TIMEOUT_S, DEFAULT_START_TIMEOUT_S,
                                                DecisionEngineManager, ServerScoreTransport)
from serve.systemone.types import ScoreRequest, ScoreRow  # noqa: E402
from serve.systemone.wire import WireError, decode_score, encode_score  # noqa: E402
from serve.test_systemone_common import make_tiny_adapter  # noqa: E402

try:  # SO-M02b lands later; the real-backend tests are skipped until then.
    from serve.systemone.native_backend import NativeBackend as RealNativeBackend
except ImportError:
    RealNativeBackend = None

ROOT = Path(__file__).resolve().parents[1]
FAKE_ENGINE_MODULE = "serve.test_systemone_http_fake_engine"
QUESTIONS = {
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


def _body(state="customer wants a refund", **overrides):
    body = {
        "model": "decider-2b",
        "state": state,
        "questions": json.loads(json.dumps(QUESTIONS)),
    }
    body.update(overrides)
    return body


def _script_exe(directory: Path, name: str) -> str:
    """Create an executable wrapper around the fake engine module using this Python."""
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


def _spawn_fake_engine(directory: Path, *, decoy: bool = False, decision: bool = True,
                       extra_args: list[str] | None = None,
                       route_score_lines: bool | None = None) -> StrataEngine:
    exe = _script_exe(directory, "fake_engine")
    args: list[str] = []
    if decision:
        args.append("--decision")
    args.extend(["--model", "fake.gguf"])
    if decoy:
        args.append("--fake-decoy")
    if extra_args:
        args.extend(extra_args)
    engine = StrataEngine(exe, args, cwd=str(ROOT))
    engine.route_score_lines = decision if route_score_lines is None else route_score_lines
    return engine


def _kill_engine(engine) -> None:
    """Force-kill a live fake engine (used when it is deliberately stuck sleeping)."""
    try:
        proc = getattr(engine, "proc", None)
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    except Exception:
        pass
    try:
        engine.ended = True
    except Exception:
        pass


def _reap_engine(engine) -> None:
    if engine is None:
        return
    try:
        proc = getattr(engine, "proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                engine.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=5)
            except Exception:
                pass
        for pipe in (proc.stdin, proc.stdout):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
    except Exception:
        pass


def _bounded_call(fn, timeout: float = 5.0, label: str = "call"):
    """Run fn in a daemon thread; fail the test instead of hanging on a routing bug."""
    result: queue.Queue = queue.Queue(1)

    def run():
        try:
            result.put((True, fn()))
        except BaseException as exc:  # noqa: BLE001 - forwarded to the caller below
            result.put((False, exc))

    thread = threading.Thread(target=run, name=f"watchdog-{label}", daemon=True)
    thread.start()
    try:
        ok, value = result.get(timeout=timeout)
    except queue.Empty:
        raise AssertionError(f"watchdog: {label} did not finish within {timeout:g} s") from None
    if not ok:
        raise value
    return value


def _wait_until(predicate, timeout: float = 5.0, label: str = "condition") -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


class StartupAdapter:
    """Cheap adapter factory for start_decision_stack tests (no tokenizers needed)."""

    def __init__(self, model_dir=None, *, limits=None):
        if not model_dir or not os.path.isdir(model_dir):
            raise FileNotFoundError(f"decider model directory not found: {model_dir!r}")
        self.model_dir = model_dir
        self.limits = limits

    def capabilities(self):
        return {"question_types": ["choice"], "state_formats": ["text", "json"]}

    def describe(self):
        return {"name": "startup"}


class BadDirAdapter(StartupAdapter):
    pass


class TestNativeBackend:
    """Test-only reference implementation of the contract's NativeBackend (SO-M02b)."""

    def __init__(self, transport, *, model_sha256=None, require_info: bool = True):
        info = transport.engine_info()
        if require_info and (info.get("decision") != "1" or info.get("score_v") != "2"):
            raise RuntimeError("engine did not advertise decision=1 score_v=2")
        raw_ctx = info.get("ctx")
        if raw_ctx is None or not str(raw_ctx).isdigit() or int(raw_ctx) < 1:
            raise RuntimeError("engine INFO has no positive ctx=")
        self.transport = transport
        self.max_context = int(raw_ctx)
        self.model_sha256 = model_sha256

    def describe(self):
        info = self.transport.engine_info()
        desc = {
            "name": "native",
            "simulated": False,
            "max_context": self.max_context,
            "backend": info.get("backend", "unknown"),
            "device": info.get("device", "unknown"),
            "engine": info.get("engine", "fake"),
        }
        if self.model_sha256 is not None:
            desc["model_sha256"] = self.model_sha256
        return desc

    def score(self, request: ScoreRequest):
        rid = self.transport.next_rid()
        try:
            line = encode_score(rid, request)
        except WireError as exc:
            raise self._map_error(exc) from None
        try:
            lines = list(self.transport.score_lines(rid, line))
        except (OSError, RuntimeError, TimeoutError) as exc:
            raise EngineError(f"System One engine failure: {exc}") from None
        try:
            logits, _timings = decode_score(rid, request, lines)
        except WireError as exc:
            raise self._map_error(exc) from None
        return logits

    @staticmethod
    def _map_error(exc: WireError) -> SystemOneError:
        if exc.code == "too_long":
            return StateTooLong(exc.message)
        if exc.code == "invalid_request":
            return InvalidRequest(exc.message)
        if exc.code == "decision_disabled":
            return ModelNotLoaded(exc.message)
        return EngineError(f"{exc.code}: {exc.message}")


def _make_service(directory: Path, *, decoy: bool = False, limit: int = 16384,
                  decision: bool = True, engine_extra: list[str] | None = None,
                  backend_require_info: bool = True, timeout_s: float | None = None,
                  max_requests: int = DEFAULT_MAX_REQUESTS,
                  restart_failures: int = 3, restart_backoff_s: float = 30.0,
                  start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
                  max_response_timeouts: int = DEFAULT_MAX_RESPONSE_TIMEOUTS,
                  backend_cls=TestNativeBackend, route_score_lines: bool | None = None):
    engine = _spawn_fake_engine(directory, decoy=decoy, decision=decision,
                                extra_args=engine_extra, route_score_lines=route_score_lines)
    transport = ServerScoreTransport(engine, timeout_s=timeout_s,
                                     max_response_timeouts=max_response_timeouts)
    if backend_cls is TestNativeBackend:
        def factory(tr):
            return backend_cls(tr, model_sha256="a" * 64, require_info=backend_require_info)
    else:
        def factory(tr):
            return backend_cls(tr, model_sha256="a" * 64)
    manager = DecisionEngineManager(
        engine, transport, factory,
        max_restart_failures=restart_failures,
        restart_backoff_s=restart_backoff_s,
        start_timeout_s=start_timeout_s,
    )
    adapter = make_tiny_adapter()
    registry = ModelRegistry().register("decider-2b", lambda: adapter)
    registry.get("decider-2b")
    tok = ByteTokenizer()
    svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                  ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="mock")
    svc.systemone_registry = registry
    svc.systemone_backends = {"decider-2b": manager}
    svc.systemone_max_request_bytes = limit
    svc.systemone_max_requests = max_requests
    svc.systemone_admission = threading.BoundedSemaphore(max_requests)
    return engine, svc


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


class SystemOneHttpTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix="systemone-http-")
        cls.engine, cls.svc = _make_service(Path(cls.tmp.name), decoy=True)
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        _reap_engine(cls.engine)
        cls.tmp.cleanup()

    def post(self, body, path="/v1/systemone"):
        status, headers, raw = _bounded_call(
            lambda: _send(self.port, "POST", path, body=body), timeout=10.0, label="POST")
        return status, headers, raw

    def test_single_question_text_state(self):
        body = {
            "model": "decider-2b",
            "state": "customer charged twice",
            "questions": {
                "dept": {
                    "type": "choice",
                    "instructions": "Which department?",
                    "criteria": {"billing": "charges", "technical": "api"},
                }
            },
        }
        status, headers, raw = self.post(body)
        self.assertEqual(status, 200, raw)
        self.assertEqual(headers.get("Content-Type"), "application/json")
        self.assertEqual(int(headers["Content-Length"]), len(raw))
        payload = _json(raw)
        self.assertEqual(payload["model"], "decider-2b")
        self.assertEqual(set(payload["answers"]), {"dept"})
        answer = payload["answers"]["dept"]
        self.assertEqual(answer["type"], "choice")
        self.assertIn(answer["choice"], {"billing", "technical"})
        self.assertEqual(set(answer["probabilities"]), {"billing", "technical"})
        self.assertEqual(payload["usage"]["output_tokens"], 0)
        xt = payload["x_tintero"]
        self.assertEqual(xt["backend"], "native")
        self.assertIs(xt["simulated"], False)
        self.assertEqual(xt["rows"], 1)
        self.assertEqual(xt["model_version_label"], "tiny-v1")
        for key in ("config_sha256", "tokenizer_sha256", "latency_ms", "plan_ms", "score_ms",
                    "state_tokens", "state_tokens_used", "state_truncated"):
            self.assertIn(key, xt)

    def test_multiple_questions_json_state(self):
        state = {"ticket": {"id": 5}, "messages": [{"text": f"msg {i}"} for i in range(9)]}
        status, _, raw = self.post(_body(state=state))
        self.assertEqual(status, 200, raw)
        payload = _json(raw)
        self.assertEqual(set(payload["answers"]), set(QUESTIONS))
        self.assertEqual(payload["answers"]["dept"]["type"], "choice")
        self.assertEqual(payload["answers"]["urgency"]["type"], "score")
        self.assertEqual(set(payload["answers"]["urgency"]["probabilities"]), {"0", "1", "2"})
        self.assertEqual(payload["answers"]["refund"]["type"], "noul")
        # 1 choice + 3 isolated score rows + 1 noul
        self.assertEqual(payload["x_tintero"]["rows"], 5)
        self.assertEqual(payload["x_tintero"]["state_truncated"], False)
        self.assertIs(payload["x_tintero"]["simulated"], False)

    def test_unknown_model_returns_503_model_not_loaded(self):
        status, _, raw = self.post(_body(model="does-not-exist"))
        self.assertEqual(status, 503)
        self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")

    def test_malformed_json_returns_400_invalid_request(self):
        for raw_body in (b"{not json", b"", b"[1, 2, 3]"):
            with self.subTest(raw_body=raw_body):
                status, _, raw = self.post(raw_body)
                self.assertEqual(status, 400, raw)
                self.assertEqual(_json(raw)["error"]["code"], "invalid_request")

    def test_oversize_body_is_413_before_json_parsing(self):
        # Not valid JSON on purpose: the body limit must trip before json.loads.
        raw_body = b"x" * (16 * 1024 + 100)
        status, _, raw = self.post(raw_body)
        self.assertEqual(status, 413, raw)
        error = _json(raw)["error"]
        self.assertEqual(error["code"], "request_too_large")
        self.assertIn("message", error)

    def test_capability_rejection_returns_400_unsupported_capability(self):
        body = _body()
        body["questions"]["num"] = {"type": "number", "instructions": "How many?"}
        status, _, raw = self.post(body)
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "unsupported_capability")
        status2, _, raw2 = self.post(_body(options={"no_such_option": 1}))
        self.assertEqual(status2, 400, raw2)
        self.assertEqual(_json(raw2)["error"]["code"], "unsupported_capability")

    def test_state_too_long_returns_413(self):
        # Fake engine advertises ctx=4096; a 5000-character state overflows before SCORE.
        status, _, raw = self.post(_body(state="a" * 5000))
        self.assertEqual(status, 413, raw)
        self.assertEqual(_json(raw)["error"]["code"], "state_too_long")

    def test_engine_serr_lines_map_to_api_errors(self):
        cases = [
            ("\x01", 413, "state_too_long"),
            ("\x02", 400, "invalid_request"),
            ("\x03", 500, "engine_error"),
            # SERR after partial SL lines: the partial logits are discarded.
            ("\x05", 500, "engine_error"),
            ("\x06", 413, "state_too_long"),
        ]
        for state, want_status, want_code in cases:
            with self.subTest(want_code=want_code, state=repr(state)):
                status, _, raw = self.post(_body(state=f"before{state}after"))
                self.assertEqual(status, want_status, raw)
                error = _json(raw)["error"]
                self.assertEqual(error["code"], want_code)
                self.assertIsInstance(error["message"], str)
                self.assertTrue(error["message"])

    def test_models_listing_adds_decision_model_with_capabilities_and_backend(self):
        status, _, raw = _send(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200, raw)
        payload = _json(raw)
        self.assertEqual(payload["object"], "list")
        entries = payload["data"]
        self.assertEqual(len(entries), 2)
        model, decision = entries
        # Existing generative entry stays exactly the same shape.
        self.assertEqual(model["id"], "mock")
        self.assertEqual(model["object"], "model")
        self.assertEqual(model["status"], {"value": "loaded"})
        self.assertEqual(model["meta"], {"n_ctx": 4096})
        self.assertEqual(model["context_length"], 4096)
        self.assertEqual(model["architecture"], {"input_modalities": ["text"], "output_modalities": ["text"]})
        self.assertNotIn("capabilities", model)
        self.assertNotIn("backend", model)
        # Additive decision entry.
        self.assertEqual(decision["id"], "decider-2b")
        self.assertEqual(decision["object"], "model")
        self.assertEqual(decision["status"], {"value": "loaded"})
        self.assertEqual(decision["context_length"], 4096)
        self.assertIn("choice", decision["capabilities"]["question_types"])
        self.assertEqual(decision["adapter"]["name"], "decider")
        self.assertEqual(decision["backend"]["name"], "native")
        self.assertIs(decision["backend"]["simulated"], False)
        self.assertIs(decision["simulated"], False)
        self.assertEqual(decision["backend"]["model_sha256"], "a" * 64)

    def test_simulated_flag_is_visible_for_a_simulated_backend(self):
        # FakeBackend is test-only and used here only to prove the simulated flag is surfaced.
        entries = systemone_model_entries(self.svc.systemone_registry, {"decider-2b": FakeBackend()})
        self.assertEqual(len(entries), 1)
        self.assertIs(entries[0]["backend"]["simulated"], True)
        self.assertIs(entries[0]["simulated"], True)

    def test_cors_matches_the_rest_of_v1(self):
        self.svc.cors_origins = ["http://example.test"]
        try:
            headers = {"Origin": "http://example.test", "Access-Control-Request-Headers": "content-type"}
            status, response_headers, _ = _send(self.port, "OPTIONS", "/v1/systemone", headers=headers)
            self.assertEqual(status, 204)
            self.assertEqual(response_headers.get("Access-Control-Allow-Origin"), "http://example.test")
            body = _body()
            status, response_headers, _ = _send(self.port, "POST", "/v1/systemone", body=body,
                                                headers={"Origin": "http://example.test"})
            self.assertEqual(status, 200)
            self.assertEqual(response_headers.get("Access-Control-Allow-Origin"), "http://example.test")
            self.assertEqual(response_headers.get("Vary"), "Origin")
            # A listed origin on an error response gets the header too (via end_headers).
            status, response_headers, raw = _send(self.port, "POST", "/v1/systemone", body=b"{bad",
                                                  headers={"Origin": "http://example.test"})
            self.assertEqual(status, 400)
            self.assertEqual(response_headers.get("Access-Control-Allow-Origin"), "http://example.test")
            # A foreign page is refused before systemone handling, like every other POST route.
            status, response_headers, raw = _send(self.port, "POST", "/v1/systemone", body=body,
                                                  headers={"Origin": "http://evil.test"})
            self.assertEqual(status, 403)
            self.assertNotIn("Access-Control-Allow-Origin", response_headers)
        finally:
            self.svc.cors_origins = []

    def test_concurrent_requests_do_not_mix_lines(self):
        def body_for(i: int):
            return {
                "model": "decider-2b",
                "state": f"case-{i}-" + "x" * (i % 7),
                "questions": {
                    f"q{i}": {
                        "type": "choice",
                        "instructions": f"Which option for case {i}?",
                        "criteria": {"alpha": f"a{i}", "beta": f"b{i}"},
                    }
                },
            }

        bodies = [body_for(i) for i in range(16)]
        expected = {}
        for i, body in enumerate(bodies):
            status, _, raw = self.post(body)
            self.assertEqual(status, 200, raw)
            expected[i] = _json(raw)["answers"]

        results = {}
        errors = []

        def one(i):
            try:
                results[i] = _send(self.port, "POST", "/v1/systemone", body=bodies[i], timeout=8.0)
            except BaseException as exc:  # noqa: BLE001 - reported below
                errors.append((i, exc))

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(16)]
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + 12.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        # Watchdog: a routing regression must fail the test instead of hanging it.
        self.assertFalse(any(thread.is_alive() for thread in threads),
                         "watchdog: concurrent /v1/systemone requests did not finish within 12 s")
        self.assertEqual(errors, [])
        for i in range(16):
            status, _, raw = results[i]
            self.assertEqual(status, 200, (i, raw))
            payload = _json(raw)
            self.assertEqual(payload["answers"], expected[i], i)
            self.assertEqual(payload["x_tintero"]["rows"], 1)


class EngineDeathHttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-death-")
        self.engine, self.svc = _make_service(Path(self.tmp.name))
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def _assert_death(self, state: str):
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=_body(state=state))
        self.assertEqual(status, 500, raw)
        error = _json(raw)["error"]
        self.assertEqual(error["code"], "engine_error")
        self.assertTrue(error["message"])
        old_proc = self.engine.proc
        self.assertTrue(_wait_until(lambda: old_proc.poll() is not None, timeout=2.0),
                        "dead fake engine not reaped")
        # The next request restarts the dead engine on demand and succeeds.
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status2, _, raw2 = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-after-death")
        self.assertEqual(status2, 200, raw2)
        payload = _json(raw2)
        self.assertEqual(set(payload["answers"]), set(QUESTIONS))
        self.assertTrue(self.engine.alive())
        self.assertFalse(self.engine.ended)
        self.assertIsNotNone(old_proc.poll())

    def test_engine_death_maps_to_500_engine_error(self):
        self._assert_death("kill\x04me")

    def test_engine_death_mid_response_maps_to_500_engine_error(self):
        self._assert_death("kill\x07mid")


class DecisionDisabledHttpTest(unittest.TestCase):
    """An engine started without --decision answers SERR decision_disabled -> 503."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-nodecision-")
        self.engine, self.svc = _make_service(
            Path(self.tmp.name), decision=False, route_score_lines=True,
            backend_require_info=False)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def test_engine_without_decision_flag_answers_decision_disabled(self):
        info = ServerScoreTransport(self.engine).engine_info()
        self.assertIsNone(info.get("decision"))
        self.assertIsNone(info.get("score_v"))
        transport = ServerScoreTransport(self.engine)
        rid = transport.next_rid()
        request = ScoreRequest(
            prefix_ids=[1],
            rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[1, 2]])],
        )
        lines = _bounded_call(
            lambda: list(transport.score_lines(rid, encode_score(rid, request))),
            timeout=5.0, label="decision-disabled")
        self.assertEqual(len(lines), 1)
        self.assertTrue(lines[0].startswith(f"SERR {rid} decision_disabled "))

    def test_decision_disabled_maps_to_503_model_not_loaded(self):
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=_body())
        self.assertEqual(status, 503, raw)
        self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")


class NoDecisionConfigTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tok = ByteTokenizer()
        cls.svc = Service(MockEngine(tok, "hello", max_context=4096), tok,
                          ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="mock")
        cls.httpd = serve(cls.svc, port=0)
        cls.port = cls.httpd.server_address[1]

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def test_defaults_have_no_systemone_and_models_unchanged(self):
        self.assertIsNone(self.svc.systemone_registry)
        self.assertEqual(self.svc.systemone_backends, {})
        status, _, raw = _send(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200)
        payload = _json(raw)
        self.assertEqual(payload, {"object": "list", "data": [{
            "id": "mock",
            "object": "model",
            "status": {"value": "loaded"},
            "meta": {"n_ctx": 4096},
            "context_length": 4096,
            "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
        }]})

    def test_systemone_answers_503_model_not_loaded(self):
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=_body())
        self.assertEqual(status, 503, raw)
        self.assertEqual(_json(raw)["error"]["code"], "model_not_loaded")
        status2, _, raw2 = _send(self.port, "POST", "/v1/systemone", body={})
        self.assertEqual(status2, 503, raw2)
        self.assertEqual(_json(raw2)["error"]["code"], "model_not_loaded")

    def test_body_limit_and_json_errors_still_precede_backend_check(self):
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=b"{broken")
        self.assertEqual(status, 400, raw)
        self.assertEqual(_json(raw)["error"]["code"], "invalid_request")


class SystemOneAuthParityTest(unittest.TestCase):
    CHAT = {"model": "mock", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 1}

    def _service(self, *, api_key: str, worker_domain: bool):
        tok = ByteTokenizer()
        engine = MockEngine(tok, "hello", max_context=4096)
        svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"), model_name="mock")
        svc.api_key = api_key
        registry = ModelRegistry().register("decider-2b", lambda: make_tiny_adapter())
        registry.get("decider-2b")
        svc.systemone_registry = registry
        svc.systemone_backends = {"decider-2b": FakeBackend(max_context=4096)}
        if worker_domain:
            with mock.patch.dict(os.environ, {}, clear=True):
                engine._worker_env = worker_env({"env": {DOMAIN: "fixture"}}, api_key, None, None)
        return svc

    def _assert_parity(self, svc, cases):
        httpd = serve(svc, port=0)
        port = httpd.server_address[1]
        try:
            for label, headers, want in cases:
                with self.subTest(case=label):
                    s_sys, _, raw_sys = _send(port, "POST", "/v1/systemone", body=_body(),
                                              headers=headers, timeout=5.0)
                    s_chat, _, raw_chat = _send(port, "POST", "/v1/chat/completions",
                                                body=self.CHAT, headers=headers, timeout=5.0)
                    self.assertEqual(s_sys, s_chat, (label, raw_sys, raw_chat))
                    self.assertEqual(s_sys, want, (label, raw_sys, raw_chat))
        finally:
            httpd.shutdown()
            httpd.server_close()

    def test_plain_no_key_matches_chat_completions(self):
        svc = self._service(api_key="", worker_domain=False)
        self._assert_parity(svc, [
            ("no-key", {}, 200),
            ("foreign-origin", {"Origin": "http://evil.test"}, 403),
        ])

    def test_plain_key_matches_chat_completions(self):
        svc = self._service(api_key="secret", worker_domain=False)
        self._assert_parity(svc, [
            ("no-key", {}, 401),
            ("wrong-bearer", {"Authorization": "Bearer wrong"}, 401),
            ("wrong-x-api-key", {"x-api-key": "wrong"}, 401),
            ("correct-bearer", {"Authorization": "Bearer secret"}, 200),
            ("correct-x-api-key", {"x-api-key": "secret"}, 200),
            ("foreign-origin", {"Origin": "http://evil.test", "Authorization": "Bearer secret"}, 403),
            ("foreign-origin-no-key", {"Origin": "http://evil.test"}, 401),
        ])

    def test_worker_domain_matches_chat_completions(self):
        svc = self._service(api_key="secret", worker_domain=True)
        self._assert_parity(svc, [
            ("no-key", {}, 401),
            ("wrong-bearer", {"Authorization": "Bearer wrong"}, 401),
            ("wrong-x-api-key", {"x-api-key": "wrong"}, 401),
            ("correct-bearer", {"Authorization": "Bearer secret"}, 200),
            ("correct-x-api-key", {"x-api-key": "secret"}, 200),
            ("foreign-origin", {"Origin": "http://evil.test", "Authorization": "Bearer secret"}, 403),
            ("foreign-origin-no-key", {"Origin": "http://evil.test"}, 401),
        ])


class SystemOneTransportTest(unittest.TestCase):
    def test_engine_info_next_rid_and_rid_demux_over_fake_engine(self):
        with tempfile.TemporaryDirectory(prefix="systemone-transport-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), decoy=True, extra_args=["--fake-noisy"])
            try:
                self.assertTrue(engine.route_score_lines)
                transport = ServerScoreTransport(engine)
                info = transport.engine_info()
                self.assertEqual(info.get("decision"), "1")
                self.assertEqual(info.get("score_v"), "2")
                self.assertEqual(info.get("ctx"), "4096")
                self.assertTrue(all(isinstance(k, str) and isinstance(v, str) for k, v in info.items()))
                rid = transport.next_rid()
                self.assertTrue(rid.isdigit())
                # next_rid draws from the server engine's shared counter (GEN uses the same one).
                self.assertEqual(next(engine._rids), int(rid) + 1)
                request = ScoreRequest(
                    prefix_ids=[10, 11, 12],
                    rows=[
                        ScoreRow(suffix_ids=[20, 21], slots=[4], candidate_ids=[[1, 2, 3]]),
                        ScoreRow(suffix_ids=[30], slots=[2], candidate_ids=[[1, 2]]),
                    ],
                )
                lines = _bounded_call(
                    lambda: list(transport.score_lines(rid, encode_score(rid, request))),
                    timeout=5.0, label="basic-score")
                self.assertEqual(len(lines), 3)
                self.assertTrue(lines[-1].startswith(f"SDONE {rid} "))
                self.assertTrue(all(rid in line.split()[1] for line in lines))
                self.assertFalse(any("999999999" in line for line in lines))
                self.assertTrue(any(line.startswith(f"SL {rid} 1 0 ") for line in lines))
                logits, timings = decode_score(rid, request, lines)
                self.assertEqual([[len(slot) for slot in row] for row in logits], [[3], [2]])
                # SDONE row_tokens is the sum of suffix lengths: 2 + 1.
                self.assertEqual(timings.prefix_tokens, 3)
                self.assertEqual(timings.row_tokens, 3)
                # Tagged SL/SDONE/SERR lines are rid-routed (or dropped when stale), never
                # shared; NOISY NOTE/JUNK lines from the decision engine are drained too.
                self.assertTrue(engine.lines.empty())
            finally:
                _reap_engine(engine)

    def test_generative_engine_does_not_route_score_lines(self):
        with tempfile.TemporaryDirectory(prefix="systemone-flag-") as tmp:
            plain = _spawn_fake_engine(Path(tmp), decision=False)
            try:
                self.assertFalse(plain.route_score_lines)
                self.assertFalse(plain._route("SL 999 0 0 0x0p+0"))
                self.assertFalse(plain._route("SDONE 999 rows=1 prefix_tokens=0 row_tokens=0 "
                                              "prefill_ms=0 rows_ms=0"))
                self.assertFalse(plain._route("SERR 999 engine_error x"))
            finally:
                _reap_engine(plain)

    def test_fake_engine_rejects_bad_v_unknown_and_repeated_keys(self):
        with tempfile.TemporaryDirectory(prefix="systemone-transport-v2-") as tmp:
            engine = _spawn_fake_engine(Path(tmp))
            try:
                transport = ServerScoreTransport(engine)
                bad_lines = [
                    "SCORE rid={rid} v=1 prefix=1 row=0/1/-",
                    "SCORE rid={rid} v=2 foo=1 prefix=1 row=0/1/-",
                    "SCORE rid={rid} v=2 prefix=1 prefix=1 row=0/1/-",
                    "SCORE rid={rid} v=2 rid={rid} prefix=1 row=0/1/-",
                    "SCORE rid={rid} v=2 prefix=1 row=0,0/1;1/-",
                ]
                for template in bad_lines:
                    rid = transport.next_rid()
                    line = template.format(rid=rid)
                    lines = _bounded_call(
                        lambda rid=rid, line=line: list(transport.score_lines(rid, line)),
                        timeout=5.0, label="bad-line")
                    self.assertEqual(len(lines), 1, (line, lines))
                    self.assertTrue(lines[0].startswith(f"SERR {rid} invalid_request "), (line, lines))
                # Repeated row= is valid; k is the row's slot index.
                rid = transport.next_rid()
                lines = _bounded_call(
                    lambda: list(transport.score_lines(
                        rid, f"SCORE rid={rid} v=2 prefix=1 row=0/1/- row=0/2/-")),
                    timeout=5.0, label="repeated-row")
                self.assertEqual(len(lines), 3, lines)
                self.assertTrue(lines[0].startswith(f"SL {rid} 0 0 "))
                self.assertTrue(lines[1].startswith(f"SL {rid} 1 0 "))
                self.assertTrue(lines[2].startswith(f"SDONE {rid} rows=2 "))
            finally:
                _reap_engine(engine)

    def test_transport_drops_lines_for_other_rids(self):
        class StubEngine:
            info = {"decision": 1, "score_v": 2, "ctx": 4096}
            _rids = itertools.count(100)
            route_score_lines = True

            def __init__(self):
                self.routes = {}

            def alive(self):
                return True

            def next_rid(self):
                return str(next(self._rids))

            def open_route(self, rid):
                q = queue.Queue()
                self.routes[rid] = q
                return q

            def close_route(self, rid, q):
                self.routes.pop(rid, None)

            def write_command(self, line):
                q = self.routes["7"]
                q.put("SL 8 0 0 0x0p+0\n")
                q.put("SDONE 8 rows=1 prefix_tokens=0 row_tokens=0 prefill_ms=0 rows_ms=0\n")
                q.put("SL 7 0 0 0x1p+0,0x0p+0\n")
                q.put("SDONE 7 rows=1 prefix_tokens=1 row_tokens=0 prefill_ms=0 rows_ms=0\n")

        engine = StubEngine()
        transport = ServerScoreTransport(engine)
        self.assertEqual(transport.engine_info()["score_v"], "2")
        self.assertEqual(transport.next_rid(), "100")
        lines = _bounded_call(
            lambda: list(transport.score_lines("7", "SCORE rid=7 v=2 prefix=1 row=0/1,2/-")),
            timeout=5.0, label="stub-drop")
        self.assertEqual(lines, [
            "SL 7 0 0 0x1p+0,0x0p+0",
            "SDONE 7 rows=1 prefix_tokens=1 row_tokens=0 prefill_ms=0 rows_ms=0",
        ])
        self.assertEqual(engine.routes, {})

    def test_transport_timeout_is_bounded_route_closed_and_next_request_works(self):
        with tempfile.TemporaryDirectory(prefix="systemone-timeout-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), extra_args=["--fake-delay", "0.15"])
            try:
                fast = ServerScoreTransport(engine, timeout_s=0.1)
                rid = fast.next_rid()
                request = ScoreRequest(
                    prefix_ids=[1],
                    rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[1, 2]])],
                )
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    _bounded_call(
                        lambda: list(fast.score_lines(rid, encode_score(rid, request))),
                        timeout=3.0, label="timeout-score")
                self.assertLess(time.monotonic() - started, 0.5)
                # Mutant M7: the abandoned rid's route must be closed after the drain.
                self.assertTrue(fast.wait_for_drains(2.0))
                self.assertNotIn(int(rid), engine._routes)
                # The timed-out request's late response is drained/discarded; a later
                # request on the same engine still gets its own response.
                slower = ServerScoreTransport(engine, timeout_s=3.0)
                rid2 = slower.next_rid()
                lines2 = _bounded_call(
                    lambda: list(slower.score_lines(rid2, encode_score(rid2, request))),
                    timeout=5.0, label="after-timeout")
                logits, _ = decode_score(rid2, request, lines2)
                self.assertEqual([[len(slot) for slot in row] for row in logits], [[2]])
            finally:
                _reap_engine(engine)

    def test_next_score_waits_for_abandoned_drain_within_deadline(self):
        with tempfile.TemporaryDirectory(prefix="systemone-drainwait-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), extra_args=["--fake-delay", "0.4"])
            try:
                writes = []
                original_write = engine.write_command_deadline

                def counting_write(line, deadline):
                    writes.append(line)
                    return original_write(line, deadline)

                request = ScoreRequest(
                    prefix_ids=[1],
                    rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[1, 2]])],
                )
                with mock.patch.object(engine, "write_command_deadline", side_effect=counting_write):
                    fast = ServerScoreTransport(engine, timeout_s=0.1)
                    rid = fast.next_rid()
                    with self.assertRaises(TimeoutError):
                        _bounded_call(
                            lambda: list(fast.score_lines(rid, encode_score(rid, request))),
                            timeout=3.0, label="first-timeout")
                    self.assertEqual(len(writes), 1)
                    # A second request with a shorter deadline must wait for the drain
                    # (which does not finish before its deadline) and time out WITHOUT
                    # sending its SCORE behind the abandoned one.
                    fast.timeout_s = 0.03
                    second = fast
                    rid2 = second.next_rid()
                    with self.assertRaises(TimeoutError):
                        _bounded_call(
                            lambda: list(second.score_lines(rid2, encode_score(rid2, request))),
                            timeout=3.0, label="drain-wait-timeout")
                    self.assertEqual(len(writes), 1)
                self.assertTrue(fast.wait_for_drains(2.0))
                self.assertNotIn(int(rid), engine._routes)
            finally:
                _reap_engine(engine)

    def test_score_write_respects_deadline_and_retires_stalled_engine(self):
        with tempfile.TemporaryDirectory(prefix="systemone-stall-write-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), extra_args=["--fake-stdin-stall"])
            try:
                transport = ServerScoreTransport(engine, timeout_s=0.2)
                rid = transport.next_rid()
                # Larger than the pipe capacity: write_command blocks once the pipe fills.
                request = ScoreRequest(
                    prefix_ids=[1] * 60000,
                    rows=[ScoreRow(suffix_ids=[2], slots=[0], candidate_ids=[[1]])],
                )
                line = encode_score(rid, request)
                self.assertGreater(len(line), 65536)
                started = time.monotonic()
                with self.assertRaises(TimeoutError):
                    _bounded_call(
                        lambda: list(transport.score_lines(rid, line)),
                        timeout=3.0, label="stalled-write")
                self.assertLess(time.monotonic() - started, 1.0)
                # A timed-out or partially written SCORE must retire/break the stalled engine.
                self.assertTrue(_wait_until(lambda: not engine.alive(), timeout=2.0),
                                "stalled engine was not retired after write timeout")
                self.assertTrue(engine.ended)
                # The engine's stdin lock must be released, not held forever by the SCORE writer.
                acquired = engine._stdin_lock.acquire(timeout=0.5)
                if acquired:
                    engine._stdin_lock.release()
                self.assertTrue(acquired, "engine _stdin_lock stayed held after the write timeout")
                self.assertTrue(transport.wait_for_drains(2.0))
                self.assertNotIn(int(rid), engine._routes)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)

    def test_score_write_lock_held_by_other_writer_times_out_without_killing_engine(self):
        # A chat/GEN writer holding the stdin lock past the SCORE deadline must not make
        # SCORE kill the engine: nothing of the SCORE line was written, so it is intact.
        with tempfile.TemporaryDirectory(prefix="systemone-lock-held-") as tmp:
            engine = _spawn_fake_engine(Path(tmp))
            try:
                transport = ServerScoreTransport(engine, timeout_s=0.2)
                rid = transport.next_rid()
                request = ScoreRequest(
                    prefix_ids=[1],
                    rows=[ScoreRow(suffix_ids=[2], slots=[0], candidate_ids=[[1]])],
                )
                self.assertTrue(engine._stdin_lock.acquire(timeout=1.0))
                try:
                    with self.assertRaises(TimeoutError):
                        _bounded_call(
                            lambda: list(transport.score_lines(rid, encode_score(rid, request))),
                            timeout=3.0, label="lock-held-write")
                finally:
                    engine._stdin_lock.release()
                self.assertTrue(engine.alive(), "engine was killed although nothing was written")
                self.assertFalse(engine.ended)
                self.assertNotIn(int(rid), engine._routes)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)

    def test_client_giving_up_mid_response_is_drained(self):
        with tempfile.TemporaryDirectory(prefix="systemone-drain-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), extra_args=["--fake-line-delay", "0.03"])
            try:
                transport = ServerScoreTransport(engine)
                rid = transport.next_rid()
                request = ScoreRequest(
                    prefix_ids=[1, 2],
                    rows=[ScoreRow(suffix_ids=[3, 4], slots=[1, 2, 3],
                                   candidate_ids=[[1, 2], [1, 2], [1, 2]])],
                )
                gen = transport.score_lines(rid, encode_score(rid, request))
                first = _bounded_call(lambda: next(gen), timeout=3.0, label="first-line")
                self.assertTrue(first.startswith(f"SL {rid} 0 0 "))
                started = time.monotonic()
                gen.close()                                   # client gives up mid-response
                self.assertLess(time.monotonic() - started, 1.0)
                self.assertTrue(transport.wait_for_drains(3.0))
                self.assertNotIn(int(rid), engine._routes)    # drained through SDONE and closed
                # The next request gets only its own lines.
                rid2 = transport.next_rid()
                lines2 = _bounded_call(
                    lambda: list(transport.score_lines(rid2, encode_score(rid2, request))),
                    timeout=5.0, label="after-abandon")
                decode_score(rid2, request, lines2)
            finally:
                _reap_engine(engine)

    def test_engine_dying_mid_response_raises(self):
        with tempfile.TemporaryDirectory(prefix="systemone-middeath-") as tmp:
            engine = _spawn_fake_engine(Path(tmp))
            try:
                transport = ServerScoreTransport(engine)
                rid = transport.next_rid()
                request = ScoreRequest(
                    prefix_ids=[1007],
                    rows=[ScoreRow(suffix_ids=[5, 6], slots=[1, 2],
                                   candidate_ids=[[1, 2], [1, 2]])],
                )
                with self.assertRaises((OSError, RuntimeError)):
                    _bounded_call(
                        lambda: list(transport.score_lines(rid, encode_score(rid, request))),
                        timeout=5.0, label="middeath")
            finally:
                _reap_engine(engine)

    def test_transport_raises_when_engine_ends(self):
        with tempfile.TemporaryDirectory(prefix="systemone-transport-death-") as tmp:
            engine = _spawn_fake_engine(Path(tmp))
            try:
                transport = ServerScoreTransport(engine)
                rid = transport.next_rid()
                request = ScoreRequest(
                    prefix_ids=[1004],
                    rows=[ScoreRow(suffix_ids=[5], slots=[1], candidate_ids=[[1]])],
                )
                with self.assertRaises((OSError, RuntimeError)):
                    _bounded_call(
                        lambda: list(transport.score_lines(rid, encode_score(rid, request))),
                        timeout=5.0, label="engine-death")
            finally:
                _reap_engine(engine)


class AuditorTimeoutScenarioTest(unittest.TestCase):
    """4 concurrent requests, timeout_s=1, engine delay 1.5 s (+ admission)."""

    def _run_concurrent(self, svc, port, bodies, count, timeout=8.0):
        results = [None] * count
        errors = []

        def one(i):
            started = time.monotonic()
            try:
                status, _, raw = _send(port, "POST", "/v1/systemone", body=bodies[i], timeout=timeout)
                results[i] = (status, time.monotonic() - started, raw)
            except BaseException as exc:  # noqa: BLE001
                errors.append((i, exc))

        threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(count)]
        start = time.monotonic()
        for thread in threads:
            thread.start()
        deadline = time.monotonic() + timeout + 2.0
        for thread in threads:
            thread.join(timeout=max(0.0, deadline - time.monotonic()))
        wall = time.monotonic() - start
        self.assertFalse(any(thread.is_alive() for thread in threads), "watchdog: scenario hung")
        self.assertEqual(errors, [])
        return results, wall

    def test_four_concurrent_requests_end_within_timeout(self):
        with tempfile.TemporaryDirectory(prefix="systemone-auditor-") as tmp:
            engine, svc = _make_service(
                Path(tmp), engine_extra=["--fake-delay", "1.5"], timeout_s=1.0)
            httpd = serve(svc, port=0)
            try:
                bodies = [_body(state=f"case-{i}") for i in range(4)]
                results, wall = self._run_concurrent(svc, httpd.server_address[1], bodies, 4)
                self.assertLess(wall, 1.8)
                for status, elapsed, raw in results:
                    self.assertEqual(status, 500, raw)
                    self.assertEqual(_json(raw)["error"]["code"], "engine_error")
                    self.assertLess(elapsed, 1.8)
            finally:
                httpd.shutdown()
                httpd.server_close()
                _kill_engine(engine)
                _reap_engine(engine)

    def test_admission_limit_triggers_503_immediately(self):
        with tempfile.TemporaryDirectory(prefix="systemone-admission-") as tmp:
            engine, svc = _make_service(
                Path(tmp), engine_extra=["--fake-delay", "1.5"], timeout_s=1.0, max_requests=2)
            httpd = serve(svc, port=0)
            try:
                bodies = [_body(state=f"case-{i}") for i in range(4)]
                results, wall = self._run_concurrent(svc, httpd.server_address[1], bodies, 4)
                statuses = sorted(status for status, _, _ in results)
                self.assertEqual(statuses, [500, 500, 503, 503])
                for status, elapsed, raw in results:
                    if status == 503:
                        self.assertLess(elapsed, 0.5)
                        err = _json(raw)["error"]
                        self.assertEqual(err["code"], "model_not_loaded")
                        self.assertIn("busy", err["message"])
                        self.assertIn("overloaded", err["message"])
                    else:
                        self.assertLess(elapsed, 1.8)
                        self.assertEqual(_json(raw)["error"]["code"], "engine_error")
                self.assertLess(wall, 1.8)
            finally:
                httpd.shutdown()
                httpd.server_close()
                _kill_engine(engine)
                _reap_engine(engine)


class DecisionEngineRestartHttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-restart-")
        self.dir = Path(self.tmp.name)
        self.spawn_file = self.dir / "spawns.txt"
        self.fail_file = self.dir / "fail-start"
        self.bad_info_file = self.dir / "bad-info"
        self.engine, self.svc = _make_service(
            self.dir,
            engine_extra=[
                "--fake-spawn-file", str(self.spawn_file),
                "--fake-fail-start-file", str(self.fail_file),
                "--fake-bad-info-file", str(self.bad_info_file),
            ],
            timeout_s=5.0,
            restart_failures=2,
            restart_backoff_s=60.0,
        )
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def _spawns(self) -> int:
        try:
            return len(self.spawn_file.read_text(encoding="utf-8").splitlines())
        except OSError:
            return 0

    def _kill(self):
        proc = self.engine.proc
        proc.kill()
        proc.wait(timeout=5)
        self.assertFalse(self.engine.alive())

    def _models_entry(self):
        status, _, raw = _send(self.port, "GET", "/v1/models")
        self.assertEqual(status, 200, raw)
        entries = _json(raw)["data"]
        return next(e for e in entries if e["id"] == "decider-2b")

    def test_kill_then_next_request_restarts_and_models_reports_error_until_then(self):
        self.assertEqual(self._models_entry()["status"], {"value": "loaded"})
        old_pid = self.engine.proc.pid
        self._kill()
        down = self._models_entry()
        self.assertEqual(down["status"], {"value": "error"})
        self.assertEqual(down["error"]["code"], "model_not_loaded")
        before = self._spawns()
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status, _, raw = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-request")
        self.assertEqual(status, 200, raw)
        self.assertEqual(set(_json(raw)["answers"]), set(QUESTIONS))
        self.assertEqual(self._spawns(), before + 1)
        self.assertTrue(self.engine.alive())
        self.assertNotEqual(self.engine.proc.pid, old_pid)
        self.assertEqual(self._models_entry()["status"], {"value": "loaded"})

    def test_models_reports_error_while_restarting(self):
        self._kill()
        real_restart = self.engine.restart
        started = threading.Event()
        release = threading.Event()

        def slow_restart():
            started.set()
            release.wait(5.0)
            return real_restart()

        response = {}

        def request():
            response["value"] = _send(self.port, "POST", "/v1/systemone", body=_body(), timeout=10.0)

        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None), \
                mock.patch.object(self.engine, "restart", side_effect=slow_restart):
            thread = threading.Thread(target=request, daemon=True)
            thread.start()
            self.assertTrue(started.wait(3.0), "watchdog: restart did not start")
            during = self._models_entry()
            self.assertEqual(during["status"], {"value": "error"})
            self.assertEqual(during["error"]["code"], "model_not_loaded")
            release.set()
            thread.join(timeout=10.0)
        self.assertFalse(thread.is_alive(), "watchdog: request did not finish")
        self.assertEqual(response["value"][0], 200, response["value"][2])
        self.assertEqual(self._models_entry()["status"], {"value": "loaded"})

    def test_concurrent_requests_restart_engine_only_once(self):
        self._kill()
        before = self._spawns()
        results = [None] * 4
        errors = []

        def one(i):
            try:
                results[i] = _send(self.port, "POST", "/v1/systemone", body=_body(), timeout=10.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append((i, exc))

        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(4)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=10.0)
        self.assertFalse(any(thread.is_alive() for thread in threads), "watchdog: restart concurrency hung")
        self.assertEqual(errors, [])
        self.assertTrue(all(r[0] == 200 for r in results))
        self.assertEqual(self._spawns(), before + 1)

    def test_consecutive_restart_failures_backoff_without_respawning(self):
        self._kill()
        self.fail_file.write_text("1", encoding="utf-8")
        before = self._spawns()
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status1, _, raw1 = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-fail-1")
            self.assertEqual(status1, 500, raw1)
            self.assertEqual(_json(raw1)["error"]["code"], "engine_error")
            self.assertEqual(self._spawns(), before + 1)
            status2, _, raw2 = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-fail-2")
            self.assertEqual(status2, 503, raw2)
            self.assertEqual(_json(raw2)["error"]["code"], "model_not_loaded")
            self.assertEqual(self._spawns(), before + 2)
            # Inside the backoff: 503 model_not_loaded, no respawn.
            status3, _, raw3 = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-backoff")
            self.assertEqual(status3, 503, raw3)
            self.assertEqual(_json(raw3)["error"]["code"], "model_not_loaded")
            self.assertIn("retry in", _json(raw3)["error"]["message"])
            self.assertEqual(self._spawns(), before + 2)
        entry = self._models_entry()
        self.assertEqual(entry["status"], {"value": "error"})

    def test_restart_with_invalid_info_is_rejected_before_backend(self):
        self._kill()
        self.bad_info_file.write_text("1", encoding="utf-8")
        before = self._spawns()
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status, _, raw = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="bad-info-restart")
        # restart_failures=2: first invalid INFO is a failed restart (500).
        self.assertEqual(status, 500, raw)
        self.assertEqual(_json(raw)["error"]["code"], "engine_error")
        self.assertEqual(self._spawns(), before + 1)
        self.assertFalse(self.engine.alive())
        self.assertEqual(self._models_entry()["status"], {"value": "error"})


@unittest.skipIf(RealNativeBackend is None, "serve.systemone.native_backend is not importable")
class RealNativeBackendHttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-realbackend-")
        self.engine, self.svc = _make_service(
            Path(self.tmp.name), backend_cls=RealNativeBackend)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def test_real_native_backend_over_fake_engine(self):
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=_body())
        self.assertEqual(status, 200, raw)
        payload = _json(raw)
        self.assertEqual(set(payload["answers"]), set(QUESTIONS))
        self.assertEqual(payload["x_tintero"]["backend"], "native")
        self.assertIs(payload["x_tintero"]["simulated"], False)
        status2, _, raw2 = _send(self.port, "POST", "/v1/systemone",
                                 body=_body(state="too\x01long"))
        self.assertEqual(status2, 413, raw2)
        self.assertEqual(_json(raw2)["error"]["code"], "state_too_long")


class DecisionConfigTest(unittest.TestCase):
    def test_default_timeout_admission_and_validation(self):
        self.assertEqual(DEFAULT_SCORE_TIMEOUT_S, 600.0)
        self.assertEqual(DEFAULT_MAX_REQUESTS, 16)
        self.assertEqual(DEFAULT_START_TIMEOUT_S, 120.0)
        self.assertEqual(DEFAULT_MAX_RESPONSE_TIMEOUTS, 2)
        with self.assertRaises(ValueError):
            ServerScoreTransport(mock.Mock(), timeout_s=0)
        with self.assertRaises(ValueError):
            ServerScoreTransport(mock.Mock(), timeout_s=True)
        with self.assertRaises(ValueError):
            ServerScoreTransport(mock.Mock(), max_response_timeouts=0)
        with self.assertRaises(ValueError):
            DecisionEngineManager(mock.Mock(), mock.Mock(), lambda t: None, max_restart_failures=0)
        with self.assertRaises(ValueError):
            DecisionEngineManager(mock.Mock(), mock.Mock(), lambda t: None, start_timeout_s=0)
        with self.assertRaises(ValueError):
            DecisionEngineManager(mock.Mock(), mock.Mock(), lambda t: None, start_timeout_s=True)

    def test_no_decision_block_returns_none(self):
        self.assertIsNone(decision_config({}))
        self.assertIsNone(decision_config({"args": ["--model", "gen.gguf"]}))

    def test_decision_args_isolated_from_generative_args(self):
        cfg = {
            "exe": "build/tintero",
            "args": ["--model", "gen.gguf", "--max-context", "4096"],
            "decision": {
                "model": "decider-2b",
                "adapter": "decider",
                "model_dir": "models/decider",
                "gguf": "models/decider-2b-v12-Q8_0.gguf",
                "args": ["--max-context", "8192"],
                "gpu": [0, 1],
                "timeout_s": 12.5,
                "max_requests": 4,
                "restart_failures": 2,
                "restart_backoff_s": 7.5,
                "start_timeout_s": 9.5,
                "max_response_timeouts": 4,
                "limits": {"max_request_bytes": 2048},
            },
        }
        decision = decision_config(cfg)
        self.assertIsNotNone(decision)
        self.assertIn("--decision", decision["args"])
        self.assertNotIn("--decision", engine_args(cfg))
        self.assertEqual(decision["args"],
                         ["--max-context", "8192", "--model", "models/decider-2b-v12-Q8_0.gguf",
                          "--decision"])
        self.assertEqual(decision_engine_args(cfg, decision)[-2:], ["--gpus", "2"])
        self.assertEqual(decision["model"], "decider-2b")
        self.assertEqual(decision["adapter"], "decider")
        self.assertEqual(decision["model_dir"], "models/decider")
        self.assertEqual(decision["timeout_s"], 12.5)
        self.assertEqual(decision["max_requests"], 4)
        self.assertEqual(decision["restart_failures"], 2)
        self.assertEqual(decision["restart_backoff_s"], 7.5)
        self.assertEqual(decision["start_timeout_s"], 9.5)
        self.assertEqual(decision["max_response_timeouts"], 4)

    def test_decision_defaults(self):
        decision = decision_config({
            "decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf"}
        })
        self.assertEqual(decision["max_requests"], 16)
        self.assertEqual(decision["restart_failures"], 3)
        self.assertEqual(decision["restart_backoff_s"], 30.0)
        self.assertEqual(decision["start_timeout_s"], 120.0)
        self.assertEqual(decision["max_response_timeouts"], 2)

    def test_decision_env_explicit_not_generative(self):
        cfg = {
            "env": {"TINTERO_TEST_GENERATIVE_ONLY": "gen"},
            "decision": {
                "model": "m", "adapter": "decider", "gguf": "x.gguf",
                "env": {"TINTERO_TEST_DECISION_ONLY": "dec"},
            },
        }
        decision = decision_config(cfg)
        env = decision_engine_env(cfg, decision)
        self.assertEqual(env.get("TINTERO_TEST_DECISION_ONLY"), "dec")
        self.assertNotIn("TINTERO_TEST_GENERATIVE_ONLY", env)

    def test_decision_env_strips_inherited_worker_identity_and_ik2(self):
        exported = {
            "TINTERO_WORKER_DOMAIN": "worker-a",
            "TINTERO_PREFIX_SCOPE": "a" * 64,
            "TINTERO_PREFIX_PERSIST_DIR": "/tmp/private-worker",
            "IK2_BATCH_PREFIX": "share",
            "IK2_BATCH_PREFIX_FILE": "/tmp/catalog",
            "IK2_BATCH_PREFIX_POLICY": "lru",
            "IK2_BATCH": "4",
            "IK2_SLOT_PARK_MIB": "128",
            "TINTERO_UNRELATED": "kept",
        }
        cfg = {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf"}}
        decision = decision_config(cfg)
        with mock.patch.dict(os.environ, exported):
            env = decision_engine_env(cfg, decision)
        for name in ("TINTERO_WORKER_DOMAIN", "TINTERO_PREFIX_SCOPE", "TINTERO_PREFIX_PERSIST_DIR",
                     "IK2_BATCH_PREFIX", "IK2_BATCH_PREFIX_FILE", "IK2_BATCH_PREFIX_POLICY",
                     "IK2_BATCH", "IK2_SLOT_PARK_MIB"):
            self.assertNotIn(name, env)
        self.assertEqual(env.get("TINTERO_UNRELATED"), "kept")

    def test_decision_env_domain_only_in_cfg_env_stays_unscoped(self):
        cfg = {
            "env": {DOMAIN: "worker-a"},
            "decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf"},
        }
        decision = decision_config(cfg)
        with mock.patch.dict(os.environ, {}, clear=True):
            env = decision_engine_env(cfg, decision)
        self.assertNotIn(DOMAIN, env)
        self.assertNotIn("TINTERO_PREFIX_SCOPE", env)

    def test_start_decision_stack_gives_engine_no_worker_identity_or_memory(self):
        with tempfile.TemporaryDirectory(prefix="systemone-env-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            cfg = self._stack_cfg(tmpdir, exe)
            exported = {
                "TINTERO_WORKER_DOMAIN": "worker-a",
                "TINTERO_PREFIX_SCOPE": "a" * 64,
                "TINTERO_PREFIX_PERSIST_DIR": "/tmp/private-worker",
                "IK2_BATCH_PREFIX": "share",
                "IK2_BATCH_PREFIX_FILE": "/tmp/catalog",
                "IK2_BATCH": "4",
            }
            captured = {}
            import serve.server as S

            def factory(*args, **kwargs):
                captured["args"] = args
                captured["kwargs"] = kwargs
                return S.StrataEngine(*args, **kwargs)

            with mock.patch.dict(os.environ, exported), \
                    mock.patch.dict(registry_mod.ADAPTERS, {"decider": (__name__, "StartupAdapter")}):
                decision = decision_config(cfg)
                stack = start_decision_stack(cfg, decision, engine_factory=factory,
                                             native_backend_factory=TestNativeBackend)
                self.assertIsNotNone(stack)
                engine = stack[0]
                try:
                    self.assertTrue(engine.protocol_ready)
                    self.assertNotIn("memory", captured["kwargs"])
                    child_env = captured["kwargs"]["env"]
                    for name in exported:
                        self.assertNotIn(name, child_env)
                    self.assertNotIn("TINTERO_WORKER_DOMAIN", child_env)
                    self.assertNotIn("TINTERO_PREFIX_SCOPE", child_env)
                    self.assertNotIn("TINTERO_PREFIX_PERSIST_DIR", child_env)
                finally:
                    _reap_engine(engine)

    def test_existing_decision_flag_is_not_duplicated(self):
        decision = decision_config({
            "decision": {
                "model": "m",
                "adapter": "decider",
                "args": ["--decision", "--model", "x.gguf"],
            }
        })
        self.assertEqual(decision["args"], ["--decision", "--model", "x.gguf"])

    def test_invalid_decision_blocks_raise_value_error(self):
        bad = [
            {"decision": "nope"},
            {"decision": {"adapter": "decider", "gguf": "x.gguf"}},
            {"decision": {"model": "m", "gguf": "x.gguf"}},
            {"decision": {"model": "m", "adapter": "decider"}},
            {"decision": {"model": "m", "adapter": "nope", "gguf": "x.gguf"}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "args": "bad"}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf",
                          "limits": {"unknown": 1}}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "env": []}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "timeout_s": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "timeout_s": True}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "max_requests": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "restart_failures": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "restart_backoff_s": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "start_timeout_s": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf", "start_timeout_s": True}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf",
                          "max_response_timeouts": 0}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf",
                          "max_response_timeouts": True}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf",
                          "model_sha256": "abc"}},
            {"decision": {"model": "m", "adapter": "decider", "gguf": "x.gguf",
                          "model_sha256": "z" * 64}},
        ]
        for cfg in bad:
            with self.subTest(cfg=cfg), self.assertRaises(ValueError):
                decision_config(cfg)

    def test_registry_register_adapter_rejects_unknown_adapter(self):
        with self.assertRaises(ValueError):
            ModelRegistry().register_adapter("m", "no-such-adapter")

    def _stack_cfg(self, tmpdir: Path, exe: str, *, model_bytes: bytes = b"fake-model",
                   adapter: str = "decider") -> dict:
        gguf = tmpdir / "fake.gguf"
        gguf.write_bytes(model_bytes)
        return {
            "exe": exe,
            "args": ["--model", "gen.gguf"],
            "backend": "hip",
            "decision": {
                "model": "decider-2b",
                "adapter": adapter,
                "model_dir": str(tmpdir),
                "gguf": str(gguf),
                "exe": exe,
                "args": ["--max-context", "4096"],
                "timeout_s": 30,
                "limits": {"max_request_bytes": 1234},
            },
        }

    def test_start_decision_stack_with_fake_engine_and_verified_sha(self):
        with tempfile.TemporaryDirectory(prefix="systemone-stack-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            cfg = self._stack_cfg(tmpdir, exe, model_bytes=b"known model bytes")
            digest = hashlib.sha256(b"known model bytes").hexdigest()
            cfg["decision"]["model_sha256"] = digest
            out = io.StringIO()
            with mock.patch.dict(registry_mod.ADAPTERS, {"decider": (__name__, "StartupAdapter")}):
                decision = decision_config(cfg)
                with contextlib.redirect_stdout(out):
                    stack = start_decision_stack(cfg, decision,
                                                 native_backend_factory=TestNativeBackend)
                self.assertIsNotNone(stack)
                engine, registry, backends, max_bytes = stack
                try:
                    self.assertEqual(registry.model_ids(), ["decider-2b"])
                    self.assertEqual(set(backends), {"decider-2b"})
                    self.assertIsInstance(backends["decider-2b"], DecisionEngineManager)
                    self.assertEqual(max_bytes, 1234)
                    self.assertIs(backends["decider-2b"].describe()["simulated"], False)
                    self.assertEqual(backends["decider-2b"].describe()["model_sha256"], digest)
                    self.assertIn("--decision", engine.spawn[1])
                    self.assertTrue(engine.route_score_lines)
                    self.assertNotIn("--decision", engine_args(cfg))
                    self.assertEqual(backends["decider-2b"].start_timeout_s, 120.0)
                    transport = ServerScoreTransport(engine)
                    self.assertEqual(transport.engine_info()["decision"], "1")
                    self.assertEqual(transport.engine_info()["score_v"], "2")
                finally:
                    _reap_engine(engine)
            self.assertIn("hashed", out.getvalue())
            self.assertRegex(out.getvalue(), r"hashed .* in \d+\.\d\d s")

    def test_bad_model_dir_rejected_before_engine_spawn(self):
        with tempfile.TemporaryDirectory(prefix="systemone-baddir-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            cfg = self._stack_cfg(tmpdir, exe)
            engine_factory = mock.Mock(side_effect=AssertionError("engine must not spawn"))
            with mock.patch.dict(registry_mod.ADAPTERS, {"decider": (__name__, "StartupAdapter")}):
                cfg["decision"]["model_dir"] = str(tmpdir / "missing")
                decision = decision_config(cfg)
                with self.assertRaises(FileNotFoundError):
                    start_decision_stack(cfg, decision, engine_factory=engine_factory,
                                         native_backend_factory=TestNativeBackend)
                engine_factory.assert_not_called()

    def test_hash_mismatch_refused_before_engine_spawn(self):
        with tempfile.TemporaryDirectory(prefix="systemone-badsha-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            cfg = self._stack_cfg(tmpdir, exe, model_bytes=b"model bytes")
            cfg["decision"]["model_sha256"] = "0" * 64
            engine_factory = mock.Mock(side_effect=AssertionError("engine must not spawn"))
            with mock.patch.dict(registry_mod.ADAPTERS, {"decider": (__name__, "StartupAdapter")}):
                decision = decision_config(cfg)
                with self.assertRaises(ValueError) as cm:
                    start_decision_stack(cfg, decision, engine_factory=engine_factory,
                                         native_backend_factory=TestNativeBackend)
                self.assertIn("mismatch", str(cm.exception))
                engine_factory.assert_not_called()

    def test_missing_native_backend_is_reported_as_none(self):
        with mock.patch("serve.systemone.server_transport.load_native_backend_class", return_value=None):
            cfg = {"exe": "unused", "decision": {
                "model": "decider-2b", "adapter": "decider", "gguf": "fake.gguf",
            }}
            self.assertIsNone(start_decision_stack(cfg, decision_config(cfg)))

    def test_boot_start_timeout_aborts_hung_decision_engine(self):
        with tempfile.TemporaryDirectory(prefix="systemone-boot-timeout-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            delay_file = tmpdir / "start-delay"
            spawn_file = tmpdir / "spawns"
            delay_file.write_text("10000", encoding="utf-8")
            cfg = self._stack_cfg(tmpdir, exe)
            cfg["decision"]["args"] = [
                "--max-context", "4096",
                "--fake-start-delay-file", str(delay_file),
                "--fake-spawn-file", str(spawn_file),
            ]
            cfg["decision"]["start_timeout_s"] = 0.2
            with mock.patch.dict(registry_mod.ADAPTERS, {"decider": (__name__, "StartupAdapter")}):
                decision = decision_config(cfg)
                started = time.monotonic()
                with self.assertRaises(Exception) as cm:
                    _bounded_call(
                        lambda: start_decision_stack(cfg, decision,
                                                     native_backend_factory=TestNativeBackend),
                        timeout=3.0, label="boot-start-timeout")
                elapsed = time.monotonic() - started
            self.assertLess(elapsed, 1.0)
            self.assertIn("did not become ready within 0.2 s", str(cm.exception))
            spawns = spawn_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(spawns), 1)


class _SingleLine:
    """A tiny SCORE line that does not need the Decider adapter."""

    LINE = "SCORE rid={rid} v=2 prefix=1,2 row=0/5,6/3"


class EndedRaceReproTest(unittest.TestCase):
    """SENTINEL's repro_ended_race: an in-flight failure must not re-mark a successful restart ended."""

    def test_inflight_failure_does_not_kill_concurrent_successful_restart(self):
        class StubTransport:
            def engine_info(self):
                return {"decision": "1", "score_v": "2"}

        class StubEngine:
            def __init__(self):
                self.ended = False
                self._loaded = True
                self.info = {}
                self.gate = threading.Event()       # models the model load
                self.loading = threading.Event()    # set right after ended=False in restart
                self.restarts = 0

            def alive(self):
                return not self.ended and self._loaded

            def restart(self):
                self.restarts += 1
                self.ended = False
                self.loading.set()                  # B is now inside the load window
                self.gate.wait(5.0)
                self._loaded = True                 # READY seen; ended stays as an error handler left it

        class StubBackend:
            def __init__(self):
                self.on_score = None

            def score(self, request):
                if self.on_score:
                    self.on_score()
                raise RuntimeError("the System One engine stopped unexpectedly")

            def describe(self):
                return {"max_context": 10}

        engine = StubEngine()
        backend = StubBackend()
        mgr = DecisionEngineManager(engine, StubTransport(), lambda t: backend, start_timeout_s=10.0)
        self.assertEqual(mgr.describe(), {"max_context": 10})
        restarts_before = engine.restarts
        b_threads = []

        def on_score():
            engine._loaded = False                  # engine dies while A is in flight
            b = threading.Thread(target=lambda: mgr.describe(), daemon=True)
            b_threads.append(b)
            b.start()
            self.assertTrue(engine.loading.wait(3.0), "B did not enter its load window")
            threading.Timer(0.15, engine.gate.set).start()

        backend.on_score = on_score
        with self.assertRaises(RuntimeError):
            mgr.score({})
        for b in b_threads:
            b.join(timeout=5.0)
            self.assertFalse(b.is_alive())
        self.assertEqual(engine.restarts, restarts_before + 1)
        self.assertFalse(mgr._restarting)
        self.assertTrue(engine.alive(), f"healthy restarted engine marked ended={engine.ended}")
        self.assertFalse(engine.ended)
        # The next request must reuse the healthy restart, not respawn it.
        self.assertEqual(mgr.describe(), {"max_context": 10})
        self.assertEqual(engine.restarts, restarts_before + 1)


class HungEngineRecoveryTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-hung-")
        self.delay_file = Path(self.tmp.name) / "delay"
        self.engine, self.svc = _make_service(
            Path(self.tmp.name),
            engine_extra=["--fake-delay-file", str(self.delay_file)],
            timeout_s=0.15,
        )
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _kill_engine(self.engine)
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def test_hung_engine_times_out_is_killed_then_next_request_restarts(self):
        self.delay_file.write_text("10000", encoding="utf-8")
        started = time.monotonic()
        status, _, raw = _send(self.port, "POST", "/v1/systemone", body=_body(), timeout=5.0)
        self.assertEqual(status, 500, raw)
        self.assertEqual(_json(raw)["error"]["code"], "engine_error")
        self.assertLess(time.monotonic() - started, 1.0)
        # Drain timeout gives up, marks the engine ended and kills it.
        self.assertTrue(_wait_until(lambda: not self.engine.alive(), timeout=3.0),
                        "hung engine was not killed after drain timeout")
        self.assertTrue(self.engine.ended)
        # /v1/models reports the decision error, generative model still loaded.
        status, _, raw = _send(self.port, "GET", "/v1/models")
        entries = {e["id"]: e for e in _json(raw)["data"]}
        self.assertEqual(entries["decider-2b"]["status"], {"value": "error"})
        self.assertEqual(entries["mock"]["status"], {"value": "loaded"})
        # Once the engine is healthy again the next request restarts it and succeeds.
        self.delay_file.write_text("0", encoding="utf-8")
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status2, _, raw2 = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="restart-after-hang")
        self.assertEqual(status2, 200, raw2)
        self.assertEqual(set(_json(raw2)["answers"]), set(QUESTIONS))
        self.assertTrue(self.engine.alive())

    def test_slow_engine_with_terminating_drains_never_killed(self):
        # AUDITOR slowkill scenario: response > timeout_s but every drain reaches
        # SDONE (terminator), which must reset the consecutive-timeout counter.
        transport = self.svc.systemone_backends["decider-2b"].transport
        pid0 = self.engine.proc.pid
        self.delay_file.write_text("0.22", encoding="utf-8")
        for attempt in range(3):
            status, _, raw = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=5.0, label=f"slow-{attempt}")
            self.assertEqual(status, 500, raw)
            self.assertEqual(_json(raw)["error"]["code"], "engine_error")
            self.assertTrue(transport.wait_for_drains(2.0))
            self.assertEqual(transport._consecutive_response_timeouts, 0)
            self.assertTrue(self.engine.alive())
            self.assertEqual(self.engine.proc.pid, pid0)
        entry = next(e for e in _json(_send(self.port, "GET", "/v1/models")[2])["data"]
                     if e["id"] == "decider-2b")
        self.assertEqual(entry["status"], {"value": "loaded"})

    def test_backlog_of_slow_engine_requests_is_bounded_and_recovers(self):
        # AUDITOR backlog scenario, shortened: a slow engine must not leave a
        # permanent queue of abandoned work; each request ends near timeout_s.
        service = None
        engine = None
        httpd = None
        tmp = tempfile.TemporaryDirectory(prefix="systemone-backlog-")
        try:
            engine, service = _make_service(
                Path(tmp.name),
                engine_extra=["--fake-delay-file", str(self.delay_file)],
                timeout_s=0.2,
            )
            httpd = serve(service, port=0)
            port = httpd.server_address[1]
            self.delay_file.write_text("0.5", encoding="utf-8")
            results = [None] * 4
            errors = []

            def one(i):
                t0 = time.monotonic()
                try:
                    status, _, raw = _send(port, "POST", "/v1/systemone", body=_body(), timeout=5.0)
                    results[i] = (status, time.monotonic() - t0, raw)
                except BaseException as exc:  # noqa: BLE001
                    errors.append((i, exc))

            threads = []
            for i in range(4):
                th = threading.Thread(target=one, args=(i,), daemon=True)
                th.start()
                threads.append(th)
                time.sleep(0.05)
            wall = time.monotonic()
            for th in threads:
                th.join(timeout=6.0)
            self.assertFalse(any(th.is_alive() for th in threads), "watchdog: backlog hung")
            self.assertEqual(errors, [])
            self.assertLess(time.monotonic() - wall, 2.5)
            for status, elapsed, raw in results:
                self.assertEqual(status, 500, raw)
                self.assertEqual(_json(raw)["error"]["code"], "engine_error")
                self.assertLess(elapsed, 1.5)
            self.assertTrue(_wait_until(lambda: not engine.alive(), timeout=3.0))
            self.delay_file.write_text("0", encoding="utf-8")
            with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
                status, _, raw = _bounded_call(
                    lambda: _send(port, "POST", "/v1/systemone", body=_body()),
                    timeout=10.0, label="backlog-recover")
            self.assertEqual(status, 200, raw)
        finally:
            if httpd is not None:
                httpd.shutdown()
                httpd.server_close()
            if engine is not None:
                _kill_engine(engine)
                _reap_engine(engine)
            tmp.cleanup()


class StartTimeoutTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="systemone-start-")
        self.dir = Path(self.tmp.name)
        self.start_delay_file = self.dir / "start-delay"
        self.spawn_file = self.dir / "spawns"
        self.engine, self.svc = _make_service(
            self.dir,
            engine_extra=[
                "--fake-start-delay-file", str(self.start_delay_file),
                "--fake-spawn-file", str(self.spawn_file),
            ],
            timeout_s=1.0,
            start_timeout_s=0.25,
            restart_failures=3,
            restart_backoff_s=30.0,
        )
        self.mgr = self.svc.systemone_backends["decider-2b"]
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        _kill_engine(self.engine)
        _reap_engine(self.engine)
        self.tmp.cleanup()

    def _spawns(self) -> int:
        try:
            return len(self.spawn_file.read_text(encoding="utf-8").splitlines())
        except OSError:
            return 0

    def _kill(self):
        proc = self.engine.proc
        proc.kill()
        proc.wait(timeout=5)
        self.assertFalse(self.engine.alive())

    def test_hangstart_times_out_counts_one_failure_and_models_error(self):
        self._kill()
        self.start_delay_file.write_text("10000", encoding="utf-8")
        before = self._spawns()
        results = [None] * 3
        errors = []

        def one(i):
            t0 = time.monotonic()
            try:
                results[i] = _send(self.port, "POST", "/v1/systemone", body=_body(), timeout=5.0)
            except BaseException as exc:  # noqa: BLE001
                errors.append((i, exc))
            results[i] = results[i] + (time.monotonic() - t0,) if results[i] else results[i]

        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            threads = [threading.Thread(target=one, args=(i,), daemon=True) for i in range(3)]
            if threads:
                threads[0].start()
                time.sleep(0.02)
                for th in threads[1:]:
                    th.start()
            started = time.monotonic()
            for th in threads:
                th.join(timeout=max(0.0, 2.5 - (time.monotonic() - started)))
        self.assertFalse(any(th.is_alive() for th in threads), "watchdog: hangstart blocked")
        self.assertEqual(errors, [])
        self.assertEqual(self._spawns(), before + 1)
        self.assertEqual(self.mgr._restart_failures, 1)
        self.assertFalse(self.engine.alive())
        for status, _, raw, elapsed in results:
            self.assertIn(status, (500, 503), raw)
            self.assertLess(elapsed, 1.5)
            err = _json(raw)["error"]
            if status == 503:
                self.assertEqual(err["code"], "model_not_loaded")
                self.assertIn("restarting", err["message"])
            else:
                self.assertEqual(err["code"], "engine_error")
        entry = next(e for e in _json(_send(self.port, "GET", "/v1/models")[2])["data"]
                     if e["id"] == "decider-2b")
        self.assertEqual(entry["status"], {"value": "error"})
        # After the hang condition is gone a later request restarts and succeeds.
        self.start_delay_file.write_text("0", encoding="utf-8")
        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            status, _, raw = _bounded_call(
                lambda: _send(self.port, "POST", "/v1/systemone", body=_body()),
                timeout=10.0, label="after-hangstart")
        self.assertEqual(status, 200, raw)
        self.assertTrue(self.engine.alive())

    def test_waiter_lock_timeout_answers_503_restarting(self):
        class BlockingEngine:
            def __init__(self):
                self.ended = False
                self._loaded = True
                self.info = {}
                self.gate = threading.Event()
                self.restarts = 0

            def alive(self):
                return not self.ended and self._loaded

            def restart(self):
                self.restarts += 1
                self.ended = False
                self.gate.wait(5.0)
                self._loaded = True

        class StubTransport:
            def engine_info(self):
                return {"decision": "1", "score_v": "2"}

            def set_failure_handler(self, handler):
                self.handler = handler

        class StubBackend:
            def describe(self):
                return {"max_context": 10}

            def score(self, request):
                return []

        engine = BlockingEngine()
        mgr = DecisionEngineManager(engine, StubTransport(), lambda t: StubBackend(),
                                    start_timeout_s=0.2)
        engine._loaded = False

        def first():
            try:
                mgr._ensure_backend()
            except BaseException:  # noqa: BLE001
                pass

        first_thread = threading.Thread(target=first, daemon=True)
        first_thread.start()
        self.assertTrue(_wait_until(lambda: mgr._restarting, timeout=2.0))
        started = time.monotonic()
        with self.assertRaises(ModelNotLoaded) as cm:
            mgr._ensure_backend()
        elapsed = time.monotonic() - started
        self.assertLess(elapsed, 0.8)
        self.assertIn("restarting", str(cm.exception))
        engine.gate.set()
        first_thread.join(timeout=5.0)
        self.assertFalse(first_thread.is_alive())
        self.assertEqual(engine.restarts, 1)

    def test_manager_close_aborts_start_in_progress(self):
        self._kill()
        self.start_delay_file.write_text("10000", encoding="utf-8")
        self.mgr.start_timeout_s = 5.0
        result = {}

        def request():
            try:
                result["value"] = self.mgr._ensure_backend()
            except BaseException as exc:  # noqa: BLE001
                result["value"] = exc

        with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
            old_proc = self.engine.proc
            thread = threading.Thread(target=request, daemon=True)
            thread.start()
            self.assertTrue(_wait_until(lambda: self.mgr._restarting, timeout=2.0))
            self.assertTrue(_wait_until(
                lambda: self.engine.proc is not old_proc and self.engine.proc.pid is not None,
                timeout=1.0, label="new-proc"))
            started = time.monotonic()
            self.mgr.close()
            thread.join(timeout=3.0)
        self.assertFalse(thread.is_alive(), "watchdog: shutdown did not abort the restart")
        self.assertLess(time.monotonic() - started, 1.5)
        self.assertTrue(getattr(self.engine, "ended", False))
        self.assertIsInstance(result.get("value"), Exception)


class RoutePreservationTest(unittest.TestCase):
    def test_routes_and_rids_preserved_during_restart_startup_window(self):
        with tempfile.TemporaryDirectory(prefix="systemone-race-") as tmp:
            tmpdir = Path(tmp)
            start_delay_file = tmpdir / "start-delay"
            engine, svc = _make_service(
                tmpdir,
                engine_extra=["--fake-start-delay-file", str(start_delay_file)],
                timeout_s=3.0,
                start_timeout_s=5.0,
            )
            mgr = svc.systemone_backends["decider-2b"]
            transport = mgr.transport
            try:
                rid0 = transport.next_rid()
                lines0 = _bounded_call(
                    lambda: list(transport.score_lines(
                        rid0, _SingleLine.LINE.format(rid=rid0))), timeout=3.0, label="pre-race")
                self.assertTrue(lines0[-1].startswith(f"SDONE {rid0} "))
                routes_before = engine._routes
                old_pid = engine.proc.pid
                proc = engine.proc
                proc.kill()
                proc.wait(timeout=5)
                self.assertTrue(_wait_until(lambda: not engine.alive(), timeout=2.0))
                start_delay_file.write_text("0.7", encoding="utf-8")
                restart_errors = []

                def do_restart():
                    try:
                        mgr._ensure_backend()
                    except BaseException as exc:  # noqa: BLE001
                        restart_errors.append(exc)

                with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None):
                    restart_thread = threading.Thread(target=do_restart, daemon=True)
                    restart_thread.start()
                    self.assertTrue(_wait_until(
                        lambda: mgr._restarting and engine.proc.pid != old_pid and engine.proc.pid is not None,
                        timeout=2.0, label="new-proc"))
                    # Before READY arrives: rid counter and route table are the SAME objects.
                    during_rid = transport.next_rid()
                    self.assertGreater(int(during_rid), int(rid0))
                    self.assertIs(engine._routes, routes_before)
                    lines = _bounded_call(
                        lambda: list(transport.score_lines(
                            during_rid, _SingleLine.LINE.format(rid=during_rid))),
                        timeout=3.0, label="during-startup")
                    self.assertTrue(lines[-1].startswith(f"SDONE {during_rid} "))
                    self.assertTrue(any(line.startswith(f"SL {during_rid} ") for line in lines))
                    restart_thread.join(timeout=5.0)
                self.assertFalse(restart_thread.is_alive())
                self.assertEqual(restart_errors, [])
                self.assertTrue(_wait_until(lambda: not engine._routes, timeout=2.0))
                self.assertTrue(engine.alive())
            finally:
                _kill_engine(engine)
                _reap_engine(engine)


class RetiredReaderEofTest(unittest.TestCase):
    def test_retired_reader_eof_does_not_end_the_starting_engine(self):
        # restart() resets `ended` before the new process replaces self.proc; the old
        # reader's EOF in that window must not mark the starting engine as ended.
        import io
        from serve.server import StrataEngine

        engine = object.__new__(StrataEngine)
        old = mock.Mock()
        old.stdout = io.StringIO("")
        engine.proc = old
        engine._supervisor = None
        engine.multi = 0
        engine.lines = queue.Queue()
        engine._lora_replies = queue.Queue()
        engine._routes, engine._routes_lock = {}, threading.Lock()
        with StrataEngine._END_LOCK:          # what restart() does before spawning
            engine._retired_proc = engine.proc
            engine.ended, engine.end_reason = False, ""
        engine._pump(old, engine.lines)
        self.assertFalse(engine.ended)
        # A live (not retired) engine's EOF still marks it ended.
        engine._retired_proc = None
        old.stdout = io.StringIO("")
        engine._pump(old, engine.lines)
        self.assertTrue(engine.ended)


class ReaderEofAfterCheckTest(unittest.TestCase):
    def test_reader_past_eof_check_does_not_notify_routes_of_the_next_engine(self):
        # The old reader passes its EOF check (sets ended) before restart(); restart()
        # then retires it and the new engine opens a route.  The old reader's EOF
        # notification must reach only who was waiting on the old engine.
        import io
        from serve.server import StrataEngine

        engine = object.__new__(StrataEngine)
        old = mock.Mock()
        old.stdout = io.StringIO("")
        engine.proc = old
        engine._supervisor = None
        engine.multi = 0
        engine._retired_proc = None
        engine.ended = False
        old_route = queue.Queue()
        engine._routes, engine._routes_lock = {"7": old_route}, threading.Lock()
        engine._lora_replies = queue.Queue()
        old_lora = engine._lora_replies
        entered, release = threading.Event(), threading.Event()

        class PausingQueue(queue.Queue):
            def put(self, item, *a, **k):
                entered.set()
                release.wait(5.0)
                super().put(item, *a, **k)

        reader = threading.Thread(target=engine._pump, args=(old, PausingQueue()), daemon=True)
        reader.start()
        self.assertTrue(entered.wait(5.0))       # reader is past the check: ended is set
        self.assertTrue(engine.ended)
        with StrataEngine._END_LOCK:             # restart(): retire, reset, the next engine
            engine._retired_proc = engine.proc
            engine.ended = False
        engine.proc = mock.Mock()
        engine._lora_replies = queue.Queue()
        new_route = queue.Queue()
        with engine._routes_lock:
            del engine._routes["7"]
            engine._routes["23"] = new_route
        release.set()
        reader.join(5.0)
        self.assertFalse(reader.is_alive())
        self.assertTrue(new_route.empty(), "the next engine's route got the old engine's EOF")
        self.assertTrue(engine._lora_replies.empty())
        self.assertIsNone(old_route.get_nowait())
        self.assertIsNone(old_lora.get_nowait())
        self.assertFalse(engine.ended)


class DrainThreadStartFailureTest(unittest.TestCase):
    def test_start_drain_cleans_up_when_thread_start_raises(self):
        class Stub:
            def __init__(self):
                self.closed = []

            def close_route(self, rid, route):
                self.closed.append((rid, route))

        engine = Stub()
        transport = ServerScoreTransport(engine, timeout_s=1.0)
        route = queue.Queue()
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            with self.assertRaises(RuntimeError):
                transport._start_drain("1", route)
        self.assertEqual(transport._drains, 0)
        self.assertEqual(engine.closed, [("1", route)])
        self.assertTrue(transport.wait_for_drains(0.1))


class NvmlNoneRestartTest(unittest.TestCase):
    def test_default_start_timeout_reaches_ready_after_gpu_release_without_nvml(self):
        with tempfile.TemporaryDirectory(prefix="systemone-nvml-") as tmp:
            engine, svc = _make_service(
                Path(tmp), timeout_s=2.0, start_timeout_s=DEFAULT_START_TIMEOUT_S)
            mgr = svc.systemone_backends["decider-2b"]
            try:
                proc = engine.proc
                proc.kill()
                proc.wait(timeout=5)
                self.assertTrue(_wait_until(lambda: not engine.alive(), timeout=2.0))
                started = time.monotonic()
                with mock.patch("serve.telemetry.gpu_pids", lambda: None):
                    backend = _bounded_call(mgr._ensure_backend, timeout=10.0, label="nvml-none")
                self.assertIsNotNone(backend)
                self.assertLess(time.monotonic() - started, 9.0)  # includes the 5 s no-NVML wait
                self.assertTrue(engine.alive())
                self.assertFalse(engine.ended)
                self.assertIs(mgr.describe_status()["simulated"], False)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)


class NarratorCleanupTest(unittest.TestCase):
    def _narrators(self):
        import serve.server as S
        return sum(1 for t in threading.enumerate()
                   if getattr(t, "_target", None) is S.narrate_start)

    def test_aborted_starts_leave_no_narrators_and_close_log(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-narrator-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"], log=str(log_path))
            real_popen = S.subprocess.Popen

            def aborting_popen(*args, **kwargs):
                proc = real_popen(*args, **kwargs)
                engine._abort_start_requested = True      # abort arrives while Popen runs
                return proc

            try:
                self.assertTrue(_wait_until(lambda: self._narrators() == 0, timeout=2.0))
                with mock.patch("serve.server.wait_gpu_release", lambda *a, **k: None), \
                        mock.patch("serve.server.subprocess.Popen", side_effect=aborting_popen):
                    for _ in range(3):
                        with self.assertRaises(RuntimeError):
                            engine.restart()
                        self.assertTrue(engine.log.closed)
                self.assertTrue(_wait_until(lambda: self._narrators() == 0, timeout=2.0),
                                "narrate_start threads left after aborted starts")
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()

    def test_abort_during_gpu_release_aborts_before_popen(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-narrator-pre-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"])
            try:
                def abort_during_release(pid, *a, **k):
                    engine._abort_start_requested = True

                with mock.patch("serve.server.wait_gpu_release", abort_during_release), \
                        mock.patch("serve.server.subprocess.Popen",
                                   side_effect=AssertionError("Popen must not run")):
                    with self.assertRaises(RuntimeError) as cm:
                        engine.restart()
                self.assertIn("aborted", str(cm.exception))
                self.assertTrue(engine.ended)
                self.assertEqual(self._narrators(), 0)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()


class StartFailureCleanupTest(unittest.TestCase):
    def test_timeout_during_read_ready_kills_child_and_closes_pipes(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-timeout-ready-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"],
                                    log=str(log_path), start=False)
            seen = {}

            def fake_read_ready(this, *args, **kwargs):
                seen["proc"] = this.proc
                time.sleep(0.2)
                raise TimeoutError("forced _read_ready timeout")

            try:
                with mock.patch.object(S.StrataEngine, "_read_ready", fake_read_ready):
                    with self.assertRaises(TimeoutError):
                        engine.restart(start_timeout_s=0.05)
                proc = seen["proc"]
                self.assertTrue(engine.ended)
                self.assertIsNotNone(proc.poll())
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(engine.log.closed)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine, "log") and hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()

    def test_read_ready_timeout_without_timer_uses_generic_path(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-generic-timeout-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            # Non-decision/generative engine, no start_timeout_s timer.
            engine = S.StrataEngine(exe, ["--model", "fake.gguf"],
                                    log=str(log_path), start=False)
            seen = {}

            def fake_read_ready(this, *args, **kwargs):
                seen["proc"] = this.proc
                raise TimeoutError("forced generic read timeout")

            try:
                with mock.patch.object(S.StrataEngine, "_read_ready", fake_read_ready):
                    with self.assertRaises(TimeoutError) as cm:
                        engine.restart()
                self.assertIn("forced generic read timeout", str(cm.exception))
                self.assertNotIn("did not confirm", str(cm.exception))
                proc = seen["proc"]
                self.assertTrue(engine.ended)
                self.assertTrue(engine.log.closed)
                # Not the start-timer cleanup path: the generic path raises
                # without killing/closing this child's pipes.
                self.assertIsNone(proc.poll())
                self.assertFalse(proc.stdin.closed)
                self.assertFalse(proc.stdout.closed)
            finally:
                if "proc" in seen:
                    with contextlib.suppress(Exception):
                        proc.kill()
                        proc.wait(timeout=5)
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine, "log") and hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()

    def test_timeout_during_batch_confirm_kills_child_and_closes_pipes(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-timeout-confirm-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"],
                                    log=str(log_path), start=False)
            seen = {}

            class RaisingGrant:
                def confirm(self, env, info, ctx, width, stops):
                    time.sleep(0.2)
                    raise TimeoutError("forced confirm timeout")

            def fake_read_ready(this, *args, **kwargs):
                seen["proc"] = this.proc
                return {}, 4096, 1, True, False

            try:
                with mock.patch.object(S.BatchGrant, "bind", return_value=RaisingGrant()), \
                        mock.patch.object(S.StrataEngine, "_read_ready", fake_read_ready):
                    with self.assertRaises(TimeoutError):
                        engine.restart(start_timeout_s=0.05)
                proc = seen["proc"]
                self.assertTrue(engine.ended)
                self.assertIsNotNone(proc.poll())
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(engine.log.closed)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine, "log") and hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()

    def test_timer_firing_after_last_recheck_is_reported_as_timeout(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-timeout-postcheck-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"],
                                    log=str(log_path), start=False)
            seen = {}
            timers = []

            class ManualTimer:
                def __init__(self, interval, function):
                    self.function = function
                    self.daemon = False
                    timers.append(self)

                def start(self):
                    pass

                def cancel(self):
                    pass

            class ReadyAfterTimer:
                def __iter__(self):
                    # _read_ready has returned the READY tuple and the last
                    # timed_out re-check has passed; fire the start timer now.
                    timers[0].function()
                    yield from ({}, 4096, 1, True, False)

            def fake_read_ready(this, *args, **kwargs):
                seen["proc"] = this.proc
                return ReadyAfterTimer()

            try:
                with mock.patch.object(S.threading, "Timer", ManualTimer), \
                        mock.patch.object(S.StrataEngine, "_read_ready", fake_read_ready):
                    with self.assertRaises(TimeoutError) as cm:
                        engine.restart(start_timeout_s=0.05)
                self.assertIn("did not become ready within 0.05 s", str(cm.exception))
                proc = seen["proc"]
                self.assertTrue(engine.ended)
                self.assertIsNotNone(proc.poll())
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(engine.log.closed)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine, "log") and hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()

    def test_timer_firing_during_batch_confirm_is_rechecked(self):
        import serve.server as S
        with tempfile.TemporaryDirectory(prefix="systemone-timeout-f2-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            log_path = tmpdir / "engine.log"
            engine = S.StrataEngine(exe, ["--model", "fake.gguf", "--decision"],
                                    log=str(log_path), start=False)
            seen = {}

            class SlowGrant:
                def confirm(self, env, info, ctx, width, stops):
                    time.sleep(0.35)

            def fake_read_ready(this, *args, **kwargs):
                seen["proc"] = this.proc
                return {}, 4096, 1, True, False

            try:
                with mock.patch.object(S.BatchGrant, "bind", return_value=SlowGrant()), \
                        mock.patch.object(S.StrataEngine, "_read_ready", fake_read_ready):
                    started = time.monotonic()
                    with self.assertRaises(TimeoutError):
                        engine.restart(start_timeout_s=0.05)
                    self.assertLess(time.monotonic() - started, 1.5)
                proc = seen["proc"]
                self.assertTrue(engine.ended)
                self.assertIsNotNone(proc.poll())
                self.assertTrue(proc.stdin.closed)
                self.assertTrue(proc.stdout.closed)
                self.assertTrue(engine.log.closed)
            finally:
                _kill_engine(engine)
                _reap_engine(engine)
                if hasattr(engine, "log") and hasattr(engine.log, "close"):
                    with contextlib.suppress(Exception):
                        engine.log.close()


class SystemOneHttpHardeningTest(unittest.TestCase):
    def test_slow_body_timeout_does_not_hold_admission_slot(self):
        with tempfile.TemporaryDirectory(prefix="systemone-slowbody-") as tmp:
            engine, svc = _make_service(Path(tmp), max_requests=1)
            httpd = serve(svc, port=0)
            port = httpd.server_address[1]
            sock = None
            try:
                with mock.patch("serve.systemone.http.DEFAULT_BODY_READ_TIMEOUT_S", 0.25):
                    sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
                    sock.sendall(
                        b"POST /v1/systemone HTTP/1.0\r\nHost: 127.0.0.1\r\n"
                        b"Content-Type: application/json\r\nContent-Length: 100\r\n\r\n"
                    )
                    time.sleep(0.1)
                    # The slow request must not hold the only admission slot.
                    status, _, raw = _send(port, "POST", "/v1/systemone", body=_body(), timeout=3.0)
                    self.assertEqual(status, 200, raw)
                    sock.settimeout(3.0)
                    chunks = []
                    while True:
                        chunk = sock.recv(4096)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    reply = b"".join(chunks)
                    self.assertIn(b"400", reply.split(b"\r\n", 1)[0])
                    self.assertIn(b"timed out reading request body", reply)
                status2, _, raw2 = _send(port, "POST", "/v1/systemone", body=_body(), timeout=3.0)
                self.assertEqual(status2, 200, raw2)
            finally:
                if sock is not None:
                    sock.close()
                httpd.shutdown()
                httpd.server_close()
                _kill_engine(engine)
                _reap_engine(engine)

    def test_internal_exception_text_is_logged_not_returned(self):
        class RaisingBackend:
            def __init__(self, transport, *, model_sha256=None):
                self.transport = transport

            def describe(self):
                return {"name": "raising", "simulated": False, "max_context": 4096}

            def score(self, request):
                raise RuntimeError("secret backend detail")

        with tempfile.TemporaryDirectory(prefix="systemone-hideerr-") as tmp:
            engine, svc = _make_service(Path(tmp), backend_cls=RaisingBackend)
            httpd = serve(svc, port=0)
            try:
                with mock.patch("serve.systemone.http._log_internal_error") as logged:
                    status, _, raw = _send(httpd.server_address[1], "POST", "/v1/systemone",
                                           body=_body(), timeout=5.0)
                self.assertEqual(status, 500, raw)
                error = _json(raw)["error"]
                self.assertEqual(error["code"], "engine_error")
                self.assertEqual(error["message"], "internal engine error")
                self.assertNotIn("secret backend detail", raw.decode())
                self.assertTrue(logged.called)
                self.assertIn("secret backend detail", repr(logged.call_args_list))
            finally:
                httpd.shutdown()
                httpd.server_close()
                _kill_engine(engine)
                _reap_engine(engine)


class BookkeepingLockTimeoutTest(unittest.TestCase):
    def _manager(self):
        class StubTransport:
            def engine_info(self):
                return {"decision": "1", "score_v": "2"}

        class StubEngine:
            def __init__(self):
                self.ended = False
                self._loaded = True
                self.info = {}

            def alive(self):
                return not self.ended and self._loaded

            def restart(self):
                self._loaded = True

        class FailingBackend:
            def describe(self):
                return {"max_context": 10}

            def score(self, request):
                raise RuntimeError("score failed")

        engine = StubEngine()
        mgr = DecisionEngineManager(engine, StubTransport(), lambda t: FailingBackend(),
                                    start_timeout_s=10.0)
        return engine, mgr

    def test_score_error_path_lock_timeout_skips_bookkeeping_and_logs(self):
        engine, mgr = self._manager()
        backend = mgr._backend
        mgr._ensure_backend = lambda: backend
        out = io.StringIO()
        mgr._lock.acquire()
        try:
            with mock.patch("serve.systemone.server_transport.BOOKKEEPING_LOCK_TIMEOUT_S", 0.05), \
                    contextlib.redirect_stdout(out):
                started = time.monotonic()
                with self.assertRaises(RuntimeError):
                    mgr.score({})
                elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.5)
            self.assertIn("skipping ended-mark bookkeeping", out.getvalue())
            self.assertFalse(engine.ended)
        finally:
            mgr._lock.release()

    def test_transport_failure_lock_timeout_skips_kill_and_logs(self):
        engine, mgr = self._manager()
        out = io.StringIO()
        mgr._lock.acquire()
        try:
            with mock.patch("serve.systemone.server_transport.BOOKKEEPING_LOCK_TIMEOUT_S", 0.05), \
                    contextlib.redirect_stdout(out):
                started = time.monotonic()
                mgr._on_transport_failure("hung SCORE", None)
                elapsed = time.monotonic() - started
            self.assertLess(elapsed, 0.5)
            self.assertIn("skipping unresponsive-engine bookkeeping", out.getvalue())
            self.assertTrue(engine.alive())
            self.assertFalse(engine.ended)
        finally:
            mgr._lock.release()


class DeadlineLaunchToReadyTest(unittest.TestCase):
    def test_deadline_measures_launch_to_ready_not_gpu_release(self):
        class StubTransport:
            def engine_info(self):
                return {"decision": "1", "score_v": "2"}

            def set_failure_handler(self, handler):
                self.handler = handler

        class StubBackend:
            def __init__(self, transport, **kwargs):
                self.transport = transport

            def describe(self):
                return {"max_context": 10}

        with tempfile.TemporaryDirectory(prefix="systemone-m6-") as tmp:
            tmpdir = Path(tmp)
            exe = _script_exe(tmpdir, "fake_engine")
            delay = tmpdir / "start-delay"
            spawn = tmpdir / "spawns"
            engine = StrataEngine(
                exe,
                ["--model", "fake.gguf", "--decision",
                 "--fake-start-delay-file", str(delay),
                 "--fake-spawn-file", str(spawn)],
            )
            try:
                engine.proc.kill()
                engine.proc.wait(timeout=5)
                engine.ended = True
                before = len(spawn.read_text(encoding="utf-8").splitlines()) if spawn.exists() else 0
                mgr = DecisionEngineManager(engine, StubTransport(), StubBackend,
                                            start_timeout_s=0.3)
                delay.write_text("10000", encoding="utf-8")

                def slow_release(pid, *a, **k):
                    time.sleep(0.6)

                started = time.monotonic()
                with mock.patch("serve.server.wait_gpu_release", slow_release):
                    with self.assertRaises(Exception) as cm:
                        _bounded_call(mgr._ensure_backend, timeout=3.0, label="launch-to-ready")
                elapsed = time.monotonic() - started
                after = len(spawn.read_text(encoding="utf-8").splitlines()) if spawn.exists() else 0
                self.assertEqual(after - before, 1,
                                 "abort must happen after Popen (deadline is launch->READY)")
                self.assertGreaterEqual(elapsed, 0.85,
                                        "abort must not fire during the GPU-release wait")
                self.assertIn("did not become ready within 0.3 s", str(cm.exception))
                self.assertFalse(engine.alive())
            finally:
                _kill_engine(engine)
                _reap_engine(engine)


class TimeoutBeforeDrainOrderTest(unittest.TestCase):
    def test_note_timeout_before_drain_and_instant_terminator_never_kills(self):
        with tempfile.TemporaryDirectory(prefix="systemone-order-") as tmp:
            engine = _spawn_fake_engine(Path(tmp), extra_args=["--fake-delay", "0.3"])
            try:
                transport = ServerScoreTransport(engine, timeout_s=0.1, max_response_timeouts=2)
                order = []
                original_note = transport._note_response_timeout
                original_start = transport._start_drain

                def note(*args, **kwargs):
                    order.append("note")
                    return original_note(*args, **kwargs)

                def start(*args, **kwargs):
                    order.append("start")
                    return original_start(*args, **kwargs)

                transport._note_response_timeout = note
                transport._start_drain = start
                transport._drain = lambda *a, **k: "terminator"   # instant terminating drain
                request = ScoreRequest(
                    prefix_ids=[1],
                    rows=[ScoreRow(suffix_ids=[2], slots=[1], candidate_ids=[[1, 2]])],
                )
                for attempt in range(2):
                    rid = transport.next_rid()
                    with self.assertRaises(TimeoutError):
                        _bounded_call(
                            lambda: list(transport.score_lines(rid, encode_score(rid, request))),
                            timeout=3.0, label=f"timeout-order-{attempt}")
                    self.assertTrue(transport.wait_for_drains(2.0))
                    self.assertEqual(transport._consecutive_response_timeouts, 0)
                    self.assertTrue(engine.alive(),
                                    f"engine killed after timeout {attempt} with terminating drain")
                    self.assertEqual(order, ["note", "start"] * (attempt + 1))
            finally:
                _kill_engine(engine)
                _reap_engine(engine)


if __name__ == "__main__":
    unittest.main()
