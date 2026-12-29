"""Validation, capability-driven parsing, limits and error JSON tests.

Core tests run in the clean CI venv using only the tiny deterministic
tokenizer adapter (no tokenizers/decider-ai/pinned model dependency).
"""

from __future__ import annotations

import copy
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from serve.systemone.adapter import DecisionAdapter
from serve.systemone.api import handle_systemone
from serve.systemone.backend import DecisionBackend
from serve.systemone.errors import (
    EngineError,
    InvalidRequest,
    ModelConfigError,
    ModelNotLoaded,
    RequestTooLarge,
    StateTooLong,
    SystemOneError,
    UnsupportedCapability,
)
from serve.systemone.fake_backend import FakeBackend
from serve.systemone.registry import ModelRegistry, default_registry
from serve.systemone.types import Answers, ParsedRequest, ScoreRequest, ScoreRow
from serve.test_systemone_common import TINY_CONFIG, make_tiny_adapter


def _body(**overrides):
    body = {
        "model": "decider-2b",
        "state": "customer wants a refund",
        "questions": {
            "dept": {
                "type": "choice",
                "instructions": "Which department?",
                "criteria": {"billing": "charges", "technical": "api"},
            }
        },
    }
    body.update(overrides)
    return body


class _SlowBackend(FakeBackend):
    def score(self, request):
        time.sleep(0.02)
        return super().score(request)


class _SlowAdapter(DecisionAdapter):
    def __init__(self, inner):
        self.inner = inner

    def capabilities(self):
        return self.inner.capabilities()

    def describe(self):
        return self.inner.describe()

    def plan(self, request):
        time.sleep(0.02)
        return self.inner.plan(request)

    def read(self, plan_state, logits):
        return self.inner.read(plan_state, logits)


class _NumberAdapter(DecisionAdapter):
    """Stub adapter declaring a 'number' question type to prove the core uses capabilities."""

    def __init__(self):
        self.seen = []

    def capabilities(self):
        return {
            "question_types": ["number"],
            "question_type_aliases": {"int": "number"},
            "default_question_type": "number",
            "question_keys": {
                "number": ["type", "instructions", "criteria", "range", "step", "unit", "multiple"]
            },
            "question_field_aliases": {"question": "instructions"},
            "option_keys": ["independent", "max_state_tokens", "custom"],
            "layouts": ["state_first", "plain"],
            "layout_aliases": {"plain": "state_first"},
            "default_layout": "state_first",
            "request_fields": ["model", "state", "questions", "options", "independent", "layout"],
            "media_fields": ["assets", "files", "images", "audio", "videos"],
            "max_options": 10,
            "max_levels": 5,
            "joint": True,
            "images": False,
            "state_formats": ["text", "json"],
            "model_version_label": "stub-number-v0",
            "config_sha256": "stub-number-config-sha",
            "tokenizer_sha256": "stub-number-tokenizer-sha",
            "limits": {
                "max_request_bytes": 10000,
                "max_state_bytes": 10000,
                "max_questions": 8,
                "max_rows": 16,
            },
        }

    def plan(self, request):
        self.seen.append(request)
        return (
            ScoreRequest(
                rows=[ScoreRow(suffix_ids=[7], slots=[0], candidate_ids=[[8, 9]])],
                prefix_ids=[],
                state_tokens=3,
                state_tokens_used=3,
                state_truncated=False,
            ),
            request,
        )

    def read(self, plan_state, logits):
        return Answers(
            {
                q.id: {"type": "number", "value": "ok", "opts": len(logits[0][0])}
                for q in plan_state.questions
            }
        )


class _RegistryProbeAdapter(DecisionAdapter):
    def __init__(self, model_dir=None, limits=None):
        self.model_dir = model_dir
        self._limits = limits

    def capabilities(self):
        caps = {
            "question_types": ["choice"],
            "question_type_aliases": {},
            "default_question_type": "choice",
            "question_keys": {"choice": ["type", "instructions", "criteria", "isolated"]},
            "question_field_aliases": {},
            "option_keys": ["independent"],
            "layouts": ["state_first"],
            "layout_aliases": {},
            "default_layout": "state_first",
            "request_fields": ["model", "state", "questions", "options", "independent"],
            "media_fields": ["assets", "files", "images", "audio", "videos"],
            "max_options": 255,
            "max_levels": 10,
            "joint": True,
            "images": False,
            "state_formats": ["text", "json"],
            "model_version_label": "probe",
            "config_sha256": "probe-config-sha",
            "tokenizer_sha256": "probe-tokenizer-sha",
        }
        if self._limits is not None:
            caps["limits"] = {
                "max_request_bytes": self._limits.max_request_bytes,
                "max_state_bytes": self._limits.max_state_bytes,
                "max_questions": self._limits.max_questions,
                "max_rows": self._limits.max_rows,
            }
        return caps

    def plan(self, request):  # pragma: no cover - rejected earlier by limits
        raise AssertionError("plan should not run past question limit")

    def read(self, plan_state, logits):  # pragma: no cover
        raise AssertionError("read should not be reached")


class _StubAdapter(DecisionAdapter):
    def __init__(self, caps, *, plan_error=None):
        self._caps = caps
        self.plan_error = plan_error
        self.plan_called = False

    def capabilities(self):
        return dict(self._caps)

    def plan(self, request):
        self.plan_called = True
        if self.plan_error:
            raise self.plan_error
        return (
            ScoreRequest(
                rows=[ScoreRow(suffix_ids=[1], slots=[0], candidate_ids=[[2, 3]])],
                prefix_ids=[],
                state_tokens=1,
                state_tokens_used=1,
            ),
            request,
        )

    def read(self, plan_state, logits):
        return Answers({"q": {"type": "noul", "noul": 0.5}})


def _base_stub_caps(**overrides):
    caps = {
        "question_types": ["choice"],
        "question_type_aliases": {},
        "default_question_type": "choice",
        "question_keys": {"choice": ["type", "instructions", "criteria", "isolated"]},
        "question_field_aliases": {},
        "option_keys": ["independent"],
        "layouts": ["state_first"],
        "layout_aliases": {},
        "default_layout": "state_first",
        "request_fields": ["model", "state", "questions", "options", "independent", "layout"],
        "media_fields": ["assets", "files", "images", "audio", "videos"],
        "max_options": 255,
        "max_levels": 10,
        "joint": True,
        "images": False,
        "state_formats": ["text", "json"],
        "model_version_label": "stub-v0",
        "config_sha256": "stub-config-sha",
        "tokenizer_sha256": "stub-tokenizer-sha",
    }
    caps.update(overrides)
    return caps


class CoreValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.adapter = make_tiny_adapter()
        cls.registry = ModelRegistry().register("decider-2b", lambda: cls.adapter)
        cls.backend = FakeBackend()

    def assertError(self, status, payload, expected_status, expected_code, message_part=None):
        self.assertEqual(status, expected_status, payload)
        self.assertEqual(set(payload), {"error"})
        self.assertEqual(set(payload["error"]), {"code", "message"})
        self.assertEqual(payload["error"]["code"], expected_code)
        self.assertIsInstance(payload["error"]["message"], str)
        self.assertTrue(payload["error"]["message"])
        if message_part is not None:
            self.assertIn(message_part, payload["error"]["message"])

    def test_error_classes_have_stable_codes_and_statuses(self):
        self.assertEqual((InvalidRequest.code, InvalidRequest.status), ("invalid_request", 400))
        self.assertEqual((UnsupportedCapability.code, UnsupportedCapability.status), ("unsupported_capability", 400))
        self.assertEqual((StateTooLong.code, StateTooLong.status), ("state_too_long", 413))
        self.assertEqual((RequestTooLarge.code, RequestTooLarge.status), ("request_too_large", 413))
        self.assertEqual((ModelNotLoaded.code, ModelNotLoaded.status), ("model_not_loaded", 503))
        self.assertEqual((ModelConfigError.code, ModelConfigError.status), ("model_config_error", 503))
        self.assertEqual((EngineError.code, EngineError.status), ("engine_error", 500))
        for cls in (InvalidRequest, UnsupportedCapability, StateTooLong, RequestTooLarge, SystemOneError):
            exc = cls("boom")
            self.assertEqual(exc.code, cls.code)
            self.assertEqual(exc.status, cls.status)
            self.assertEqual(exc.to_json(), {"error": {"code": cls.code, "message": "boom"}})

    def test_smoke_valid_request_and_capability_contract(self):
        caps = self.adapter.capabilities()
        for key in (
            "question_types",
            "question_type_aliases",
            "question_keys",
            "option_keys",
            "layouts",
            "layout_aliases",
            "joint",
            "images",
            "state_formats",
            "limits",
            "model_version_label",
            "config_sha256",
            "tokenizer_sha256",
        ):
            self.assertIn(key, caps)
        self.assertNotIn("joint_supported", caps)
        self.assertNotIn("model_version", caps)
        self.assertIs(caps["joint"], True)
        self.assertIs(caps["images"], False)
        self.assertEqual(
            caps["limits"],
            {
                "max_request_bytes": 4 * 1024 * 1024,
                "max_state_bytes": 4 * 1024 * 1024,
                "max_questions": 64,
                "max_rows": 512,
            },
        )
        status, payload = handle_systemone(_body(), self.registry, self.backend)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["model"], "decider-2b")
        self.assertEqual(set(payload["answers"]), {"dept"})
        self.assertGreater(payload["usage"]["input_tokens"], 0)
        self.assertEqual(payload["usage"]["output_tokens"], 0)
        xt = payload["x_tintero"]
        self.assertEqual(xt["backend"], "fake")
        self.assertIs(xt["simulated"], True)
        self.assertEqual(xt["model_version_label"], "tiny-v1")
        self.assertNotIn("model_version", xt)
        self.assertEqual(xt["config_sha256"], caps["config_sha256"])
        self.assertIsNone(xt["tokenizer_sha256"])
        self.assertGreaterEqual(xt["latency_ms"], 0.0)
        self.assertGreaterEqual(xt["plan_ms"], 0.0)
        self.assertGreaterEqual(xt["score_ms"], 0.0)
        self.assertEqual(xt["rows"], 1)
        self.assertIsInstance(xt["state_tokens"], int)
        self.assertIsInstance(xt["state_tokens_used"], int)
        self.assertIsInstance(xt["state_truncated"], bool)

    def test_include_logits_diagnostic_default_response_unchanged(self):
        # The diagnostic is env-only: with TINTERO_SYSTEMONE_INCLUDE_LOGITS unset,
        # empty or "0", the response must not contain x_tintero.logits, and the
        # payload must equal the on-payload except for the volatile timing fields.
        import os

        from serve.systemone import api

        volatile = {"latency_ms", "plan_ms", "score_ms"}
        saved = os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
        try:
            status, default_payload = handle_systemone(_body(), self.registry, self.backend)
            self.assertEqual(status, 200, default_payload)
            self.assertNotIn("logits", default_payload["x_tintero"])

            os.environ[api.INCLUDE_LOGITS_ENV] = "1"
            status, on_payload = handle_systemone(_body(), self.registry, self.backend)
            self.assertEqual(status, 200, on_payload)
            self.assertIn("logits", on_payload["x_tintero"])
            logits = on_payload["x_tintero"]["logits"]
            self.assertIsInstance(logits, list)
            self.assertEqual(len(logits), on_payload["x_tintero"]["rows"])

            def strip_volatile(payload):
                # Drop the diagnostic key and timing: the rest must be identical.
                xt = {k: v for k, v in payload["x_tintero"].items()
                      if k not in volatile and k != "logits"}
                return {"x_tintero": xt, **{k: v for k, v in payload.items() if k != "x_tintero"}}

            self.assertEqual(strip_volatile(default_payload), strip_volatile(on_payload))

            for off in ("", "0"):
                os.environ[api.INCLUDE_LOGITS_ENV] = off
                status, off_payload = handle_systemone(_body(), self.registry, self.backend)
                self.assertEqual(status, 200, off_payload)
                self.assertNotIn("logits", off_payload["x_tintero"])
                self.assertEqual(strip_volatile(off_payload), strip_volatile(default_payload))
        finally:
            os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
            if saved is not None:
                os.environ[api.INCLUDE_LOGITS_ENV] = saved

    def test_include_logits_cannot_be_enabled_by_request(self):
        # No request field exists for the diagnostic; unknown fields are rejected
        # and known fields must never add x_tintero.logits while the env is unset.
        import os

        from serve.systemone import api

        saved = os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
        try:
            for body in (
                {**_body(), "logits": True},
                {**_body(), "include_logits": True},
                {**_body(), "x_tintero": {"logits": True}},
            ):
                status, payload = handle_systemone(body, self.registry, self.backend)
                if status == 200:
                    self.assertNotIn("logits", payload["x_tintero"])
                else:
                    self.assertError(status, payload, 400, "invalid_request")
        finally:
            os.environ.pop(api.INCLUDE_LOGITS_ENV, None)
            if saved is not None:
                os.environ[api.INCLUDE_LOGITS_ENV] = saved

    def test_engine_timings_are_optional(self):
        status, payload = handle_systemone(_body(), self.registry, self.backend)
        self.assertEqual(status, 200, payload)
        self.assertNotIn("engine_timings", payload["x_tintero"])

        class TimedBackend(FakeBackend):
            last_timings = {"prefill_ms": 1.5, "rows_ms": 2.25,
                            "prefix_tokens": 3, "row_tokens": 5}

        status, payload = handle_systemone(_body(), self.registry, {"decider-2b": TimedBackend()})
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["x_tintero"]["engine_timings"],
                         {"prefill_ms": 1.5, "rows_ms": 2.25})

    def test_body_must_be_object(self):
        for body in ("not an object", [], 123):
            with self.subTest(body=body):
                status, payload = handle_systemone(body, self.registry, self.backend)
                self.assertError(status, payload, 400, "invalid_request")

    def test_invalid_top_level_shapes(self):
        mutations = [
            lambda b: b.pop("state"),
            lambda b: b.__setitem__("state", 5),
            lambda b: b.__setitem__("state", None),
            lambda b: b.__setitem__("state", True),
            lambda b: b.pop("questions"),
            lambda b: b.__setitem__("questions", []),
            lambda b: b.__setitem__("questions", {}),
            lambda b: b.__setitem__("questions", {"q": "not dict"}),
            lambda b: b.__setitem__("questions", {"": {"type": "noul", "instructions": "x"}}),
            lambda b: b.__setitem__("unknown_field", 1),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                body = _body()
                mutate(body)
                status, payload = handle_systemone(body, self.registry, self.backend)
                self.assertError(status, payload, 400, "invalid_request")

    def test_invalid_question_shapes(self):
        cases = [
            ({"type": "choice", "instructions": "p", "criteria": {"only": None}}, "2..255 options"),
            (
                {"type": "choice", "instructions": "p", "criteria": {str(i): None for i in range(256)}},
                "2..255 options",
            ),
            ({"type": "choice", "instructions": "p", "criteria": "not-map"}, "2..255 options"),
            ({"type": "choice", "criteria": {"a": None, "b": None}}, "question without instructions"),
            ({"type": "score", "instructions": "p", "criteria": ["only"]}, "2..10 level"),
            ({"type": "score", "instructions": "p", "criteria": [str(i) for i in range(11)]}, "2..10 level"),
            ({"type": "score", "instructions": "p", "criteria": "bad"}, "2..10 level"),
            ({"type": "score", "instructions": "p", "criteria": {"x": "a", "y": "b"}}, "legend keys"),
            ({"type": "score", "criteria": ["a", "b"]}, "question without instructions"),
            ({"type": "noul", "instructions": "p", "criteria": ["bad"]}, "noul criteria"),
            ({"type": "noul", "instructions": "p", "criteria": False}, "noul criteria"),
            ({"type": "noul"}, "noul question without instructions"),
            ({"type": "noul", "criteria": {}}, "noul question without instructions"),
            ({"type": "noul", "criteria": {"true": None, "false": ""}}, "noul question without instructions"),
            ({"type": "noul", "criteria": ["bad"]}, "noul criteria"),
            ({"type": "choice", "instructions": "p", "criteria": ["a", "b"], "isolated": "yes"}, "isolated"),
            ({"type": 7, "instructions": "p"}, "type must be a string"),
        ]
        for i, (question, message_part) in enumerate(cases):
            with self.subTest(case=i, question=question):
                body = _body(questions={"q": question})
                status, payload = handle_systemone(body, self.registry, self.backend)
                self.assertError(status, payload, 400, "invalid_request", message_part)

    def test_unsupported_capabilities_are_explicit(self):
        mutations = [
            lambda b: b.__setitem__("questions", {"q": {"type": "number", "instructions": "x"}}),
            lambda b: b.__setitem__("questions", {"q": {"type": "box", "instructions": "x"}}),
            lambda b: b.__setitem__("questions", {"q": {"type": "boxes", "instructions": "x"}}),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "multiple": True}}
            ),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "range": [0, 1]}}
            ),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "step": 1}}
            ),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "max": 2}}
            ),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "unit": "kg"}}
            ),
            lambda b: b.__setitem__(
                "questions", {"q": {"type": "choice", "instructions": "x", "criteria": ["a", "b"], "unknown_extra": 1}}
            ),
            lambda b: b.__setitem__("questions", {"q": {"type": "frobnicate", "instructions": "x"}}),
            lambda b: b.__setitem__("options", {"unknown_option": 1}),
            lambda b: b.__setitem__("layout", "schema_first"),
            lambda b: b.__setitem__("layout", "chat"),
            lambda b: b.__setitem__("options", {"layout": "schema_first"}),
            lambda b: b.__setitem__("assets", {}),
            lambda b: b.__setitem__("files", [{"data": "x"}]),
            lambda b: b.__setitem__("images", ["data:image/png;base64,AAAA"]),
            lambda b: b.__setitem__("audio", ["base64"]),
            lambda b: b.__setitem__("videos", ["data:video/mp4;base64,AAAA"]),
            lambda b: b.__setitem__("options", {"abstain_below": 0.5}),
        ]
        for i, mutate in enumerate(mutations):
            with self.subTest(case=i):
                body = _body()
                mutate(body)
                status, payload = handle_systemone(body, self.registry, self.backend)
                self.assertError(status, payload, 400, "unsupported_capability")

    def test_bool_alias_is_declared_and_applied_from_capabilities(self):
        caps = self.adapter.capabilities()
        self.assertEqual(caps["question_type_aliases"], {"bool": "noul"})
        body = _body(questions={"flag": {"type": "bool", "instructions": "Refund?"}})
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["answers"]["flag"]["type"], "noul")

    def test_abstain_below_zero_is_accepted(self):
        body = _body(options={"abstain_below": 0.0})
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertEqual(status, 200, payload)

    def test_invalid_option_shapes(self):
        option_cases = [
            {"independent": 1},
            {"independent": "true"},
            {"abstain_below": -0.1},
            {"abstain_below": 1.1},
            {"abstain_below": float("nan")},
            {"abstain_below": True},
            {"abstain_below": "0.5"},
            {"max_state_tokens": 0},
            {"max_state_tokens": -5},
            {"max_state_tokens": 1.5},
            {"max_state_tokens": True},
            {"max_state_tokens": "100"},
            {"isolated": 1},
            {"layout": 5},
        ]
        for i, options in enumerate(option_cases):
            with self.subTest(case=i, options=options):
                status, payload = handle_systemone(_body(options=options), self.registry, self.backend)
                self.assertError(status, payload, 400, "invalid_request")

    def test_conflicting_option_aliases(self):
        body = _body(options={"independent": False}, independent=True)
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertError(status, payload, 400, "invalid_request")
        body = _body(options={"layout": "state_first"}, layout="plain")
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertEqual(status, 200, payload)
        body = _body(options={"layout": "state_first"}, layout="schema_first")
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertError(status, payload, 400, "unsupported_capability")

    def test_options_must_be_object(self):
        status, payload = handle_systemone(_body(options=[]), self.registry, self.backend)
        self.assertError(status, payload, 400, "invalid_request")

    def test_stub_adapter_declaring_number_is_accepted_while_decider_rejects(self):
        stub = _NumberAdapter()
        reg = ModelRegistry().register("stub-num", lambda: stub)
        body = {
            "model": "stub-num",
            "state": "abc",
            "questions": {
                "num": {
                    "type": "number",
                    "instructions": "How many?",
                    "range": [0, 10],
                    "step": 2,
                    "unit": "kg",
                    "multiple": False,
                },
                "alias": {
                    "type": "int",
                    "question": "How many more?",
                    "range": [1, 3],
                },
            },
            "options": {"custom": "value"},
        }
        status, payload = handle_systemone(body, reg, FakeBackend())
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["model"], "stub-num")
        xt = payload["x_tintero"]
        self.assertEqual(xt["model_version_label"], "stub-number-v0")
        self.assertEqual(xt["config_sha256"], "stub-number-config-sha")
        self.assertEqual(xt["tokenizer_sha256"], "stub-number-tokenizer-sha")
        self.assertEqual(set(payload["answers"]), {"num", "alias"})
        self.assertEqual(len(stub.seen), 1)
        request = stub.seen[0]
        self.assertEqual([q.type for q in request.questions], ["number", "number"])
        q = request.questions[0]
        self.assertEqual(q.instructions, "How many?")
        self.assertEqual(q.params, {"range": [0, 10], "step": 2, "unit": "kg", "multiple": False})
        self.assertEqual(request.extra_options, {"custom": "value"})
        self.assertEqual(request.questions[1].instructions, "How many more?")
        self.assertEqual(request.questions[1].params, {"range": [1, 3]})

        # DeciderAdapter still rejects the same type with 400 unsupported_capability.
        body_dec = _body(questions={"q": {"type": "number", "instructions": "x", "range": [0, 1]}})
        status, payload = handle_systemone(body_dec, self.registry, self.backend)
        self.assertError(status, payload, 400, "unsupported_capability")

    def test_capabilities_are_enforced_generically(self):
        cases = [
            (
                _base_stub_caps(question_types=["choice"]),
                lambda b: b.__setitem__(
                    "questions", {"q": {"type": "score", "instructions": "x", "criteria": ["a", "b"]}}
                ),
            ),
            (
                _base_stub_caps(joint=False),
                lambda b: b.__setitem__("options", {"independent": False}),
            ),
            (
                _base_stub_caps(state_formats=["text"]),
                lambda b: b.__setitem__("state", {"a": 1}),
            ),
            (
                _base_stub_caps(option_keys=["independent"]),
                lambda b: b.__setitem__("options", {"max_state_tokens": 10}),
            ),
            (
                _base_stub_caps(layouts=["state_first"], layout_aliases={}, default_layout="state_first"),
                lambda b: b.__setitem__("layout", "plain"),
            ),
            (
                _base_stub_caps(question_type_aliases={}),
                lambda b: b.__setitem__("questions", {"q": {"type": "bool", "instructions": "x"}}),
            ),
        ]
        for i, (caps, mutate) in enumerate(cases):
            with self.subTest(case=i):
                stub = _StubAdapter(caps)
                reg = ModelRegistry().register("stub", lambda stub=stub: stub)
                body = _body(model="stub")
                mutate(body)
                status, payload = handle_systemone(body, reg, FakeBackend())
                self.assertError(status, payload, 400, "unsupported_capability")
                self.assertFalse(stub.plan_called)

    def test_limits_questions_rows_state_and_request_bytes(self):
        adapter_q = make_tiny_adapter(limits={"max_questions": 2})
        reg_q = ModelRegistry().register("decider-2b", lambda: adapter_q)
        body = _body(
            questions={f"q{i}": {"type": "noul", "instructions": "x"} for i in range(3)}
        )
        status, payload = handle_systemone(body, reg_q, self.backend)
        self.assertError(status, payload, 413, "request_too_large", "too many questions")

        adapter_r = make_tiny_adapter(limits={"max_rows": 2})
        reg_r = ModelRegistry().register("decider-2b", lambda: adapter_r)
        body = _body(
            questions={
                "sev": {"type": "score", "instructions": "x", "criteria": ["a", "b", "c"]}
            }
        )
        status, payload = handle_systemone(body, reg_r, self.backend)
        self.assertError(status, payload, 413, "request_too_large", "too many scoring rows")

        adapter_s = make_tiny_adapter(limits={"max_state_bytes": 32})
        reg_s = ModelRegistry().register("decider-2b", lambda: adapter_s)
        body = _body(state="x" * 33)
        status, payload = handle_systemone(body, reg_s, self.backend)
        self.assertError(status, payload, 413, "state_too_long", "max_state_bytes")

        adapter_b = make_tiny_adapter(limits={"max_request_bytes": 200})
        reg_b = ModelRegistry().register("decider-2b", lambda: adapter_b)
        body = _body(
            state="hi",
            questions={
                "q": {"type": "noul", "instructions": "y" * 300},
            },
        )
        status, payload = handle_systemone(body, reg_b, self.backend)
        self.assertError(status, payload, 413, "request_too_large", "max_request_bytes")

    def test_decider_model_env_fallback_is_in_adapter_not_registry(self):
        import serve.systemone.adapters.decider as decider_mod
        import serve.systemone.registry as registry_mod

        original = dict(registry_mod.MODEL_ADAPTERS)
        try:
            registry_mod.MODEL_ADAPTERS = {
                "probe": ("serve.test_systemone_validation", "_RegistryProbeAdapter")
            }
            with mock.patch.dict(os.environ, {"DECIDER_MODEL": "/decider-family"}, clear=True):
                adapter = default_registry().get("probe")
                self.assertIsNone(adapter.model_dir)
            with mock.patch.dict(os.environ, {"TINTERO_SYSTEMONE_MODEL_DIR": "/generic",
                                              "DECIDER_MODEL": "/decider-family"}, clear=True):
                adapter = default_registry().get("probe")
                self.assertEqual(adapter.model_dir, "/generic")
        finally:
            registry_mod.MODEL_ADAPTERS = original

        with tempfile.TemporaryDirectory(prefix="decider-env-fallback-") as tmp:
            (Path(tmp) / "tokenizer.json").write_text("{}", encoding="utf-8")
            (Path(tmp) / "decider_config.json").write_text("{}", encoding="utf-8")
            with mock.patch.dict(os.environ, {"DECIDER_MODEL": tmp}, clear=True), \
                    mock.patch.object(decider_mod.DeciderAdapter, "_load_tokenizer",
                                      staticmethod(lambda _path: object())):
                adapter = decider_mod.DeciderAdapter()
            self.assertEqual(adapter.model_dir, tmp)

    def test_limits_configurable_via_registry(self):
        import serve.systemone.registry as registry_mod

        original = dict(registry_mod.MODEL_ADAPTERS)
        try:
            registry_mod.MODEL_ADAPTERS = {
                "probe": ("serve.test_systemone_validation", "_RegistryProbeAdapter")
            }
            reg = default_registry(None, limits={"max_questions": 1})
            adapter = reg.get("probe")
            self.assertEqual(adapter.capabilities()["limits"]["max_questions"], 1)
            self.assertEqual(adapter.capabilities()["limits"]["max_rows"], 512)
            body = _body(
                model="probe",
                questions={
                    "q1": {"type": "choice", "instructions": "a", "criteria": ["x", "y"]},
                    "q2": {"type": "choice", "instructions": "b", "criteria": ["x", "y"]},
                },
            )
            status, payload = handle_systemone(body, reg, self.backend)
            self.assertError(status, payload, 413, "request_too_large", "too many questions")
        finally:
            registry_mod.MODEL_ADAPTERS = original

    def test_backend_max_context_enforced_and_state_metadata(self):
        small_backend = FakeBackend(max_context=5)
        status, payload = handle_systemone(_body(state="hi"), self.registry, small_backend)
        self.assertError(status, payload, 413, "state_too_long", "max_context")

        big_backend = FakeBackend(max_context=10000)
        status, payload = handle_systemone(_body(state="hi"), self.registry, big_backend)
        self.assertEqual(status, 200, payload)

        body = _body(state="hi", options={"max_state_tokens": 100000})
        status, payload = handle_systemone(body, self.registry, big_backend)
        self.assertEqual(status, 200, payload)

        cfg = copy.deepcopy(TINY_CONFIG)
        cfg["max_state_tokens"] = 5
        cfg["version"] = "2b-v11"
        adapter = make_tiny_adapter(config=cfg)
        reg = ModelRegistry().register("decider-2b", lambda: adapter)
        state = "abcdefghij"
        status, payload = handle_systemone(_body(state=state), reg, big_backend)
        self.assertEqual(status, 200, payload)
        xt = payload["x_tintero"]
        self.assertEqual(xt["state_tokens"], 19)
        self.assertEqual(xt["state_tokens_used"], 19)
        self.assertIs(xt["state_truncated"], False)
        self.assertEqual(xt["model_version_label"], "2b-v11")
        self.assertEqual(payload["model"], "decider-2b")

        status, payload = handle_systemone(
            _body(state=state, options={"max_state_tokens": 5}), reg, big_backend
        )
        self.assertEqual(status, 200, payload)
        xt = payload["x_tintero"]
        self.assertEqual(xt["state_tokens"], 19)
        self.assertEqual(xt["state_tokens_used"], 5)
        self.assertIs(xt["state_truncated"], True)

    def test_identity_surfaced_in_capabilities_describe_and_response(self):
        cfg = copy.deepcopy(TINY_CONFIG)
        cfg["version"] = "2b-v11"
        adapter = make_tiny_adapter(config=cfg)
        caps = adapter.capabilities()
        desc = adapter.describe()
        self.assertEqual(caps["model_version_label"], "2b-v11")
        self.assertEqual(desc["model_version_label"], "2b-v11")
        self.assertEqual(len(caps["config_sha256"]), 64)
        self.assertEqual(caps["config_sha256"], desc["config_sha256"])
        self.assertIn("tokenizer_sha256", caps)
        self.assertIn("tokenizer_sha256", desc)
        reg = ModelRegistry().register("my-model-id", lambda: adapter)
        status, payload = handle_systemone(_body(model="my-model-id"), reg, self.backend)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["model"], "my-model-id")
        xt = payload["x_tintero"]
        self.assertEqual(xt["model_version_label"], "2b-v11")
        self.assertEqual(xt["config_sha256"], caps["config_sha256"])
        self.assertEqual(xt["tokenizer_sha256"], caps["tokenizer_sha256"])

    def test_question_keys_missing_fails_closed_for_non_core_fields(self):
        caps = _base_stub_caps()
        caps.pop("question_keys", None)
        stub = _StubAdapter(caps)
        reg = ModelRegistry().register("stub-nokeys", lambda: stub)
        body = _body(
            model="stub-nokeys",
            questions={
                "q": {
                    "type": "choice",
                    "instructions": "x",
                    "criteria": ["a", "b"],
                    "isolated": False,
                }
            },
        )
        status, payload = handle_systemone(body, reg, FakeBackend())
        self.assertError(status, payload, 400, "unsupported_capability")
        self.assertFalse(stub.plan_called)
        # Without the non-core field the fallback core keys still pass through.
        body["questions"]["q"].pop("isolated")
        status, payload = handle_systemone(body, reg, FakeBackend())
        self.assertEqual(status, 200, payload)

    def test_independent_null_is_invalid_request(self):
        for body in (
            _body(options={"independent": None}),
            _body(independent=None),
            _body(independent=None, options={"independent": False}),
        ):
            with self.subTest(body=body):
                status, payload = handle_systemone(body, self.registry, self.backend)
                self.assertError(status, payload, 400, "invalid_request")

    def test_score_request_rejects_legacy_prefix_len(self):
        with self.assertRaises(TypeError):
            ScoreRequest(rows=[], prefix_len=0)
        with self.assertRaises(TypeError):
            ScoreRequest(prefix_ids=[1], prefix_len=1)
        req = ScoreRequest(rows=[], prefix_ids=[1, 2])
        self.assertEqual(req.prefix_len, 2)

    def test_adapter_layout_config_errors_are_model_config_error(self):
        for label, override in (
            ("chat", {"layout": "chat"}),
            ("schema_first", {"layout": "plain", "schema_first": True}),
        ):
            with self.subTest(layout=label):
                cfg = copy.deepcopy(TINY_CONFIG)
                cfg.update(override)
                reg = ModelRegistry().register("bad-layout", lambda cfg=cfg: make_tiny_adapter(config=cfg))
                status, payload = handle_systemone(_body(model="bad-layout"), reg, self.backend)
                self.assertError(status, payload, 503, "model_config_error")
                self.assertIn("layout", payload["error"]["message"])

    def test_latency_breakdown_covers_whole_request(self):
        adapter = _SlowAdapter(make_tiny_adapter())
        reg = ModelRegistry().register("decider-2b", lambda: adapter)
        status, payload = handle_systemone(_body(), reg, _SlowBackend())
        self.assertEqual(status, 200, payload)
        xt = payload["x_tintero"]
        self.assertGreaterEqual(xt["plan_ms"], 15.0)
        self.assertGreaterEqual(xt["score_ms"], 15.0)
        self.assertGreaterEqual(xt["latency_ms"], 35.0)
        self.assertGreaterEqual(xt["latency_ms"] + 1.0, xt["plan_ms"] + xt["score_ms"])

    def test_model_and_backend_resolution_errors(self):
        status, payload = handle_systemone(_body(model="missing"), self.registry, self.backend)
        self.assertError(status, payload, 503, "model_not_loaded")
        status, payload = handle_systemone(_body(), self.registry, {"fake": FakeBackend()})
        self.assertError(status, payload, 503, "model_not_loaded")
        status, payload = handle_systemone(_body(), self.registry, {"default": FakeBackend()})
        self.assertError(status, payload, 503, "model_not_loaded")
        status, payload = handle_systemone(_body(), self.registry, {})
        self.assertError(status, payload, 503, "model_not_loaded")
        status, payload = handle_systemone(_body(), self.registry, FakeBackend())
        self.assertEqual(status, 200, payload)
        body = _body()
        body.pop("model")
        status, payload = handle_systemone(body, self.registry, self.backend)
        self.assertEqual(status, 200, payload)
        self.assertEqual(payload["model"], "decider-2b")
        reg2 = ModelRegistry()
        reg2.register("a", lambda: self.adapter)
        reg2.register("b", lambda: self.adapter)
        status, payload = handle_systemone(body, reg2, FakeBackend())
        self.assertError(status, payload, 400, "invalid_request")

    def test_adapter_configuration_errors_are_model_config_error(self):
        def bad_factory():
            raise ValueError("bad decider config")

        reg_bad = ModelRegistry().register("bad", bad_factory)
        status, payload = handle_systemone(_body(model="bad"), reg_bad, self.backend)
        self.assertError(status, payload, 503, "model_config_error", "bad decider config")

        cfg = copy.deepcopy(TINY_CONFIG)
        cfg["temperature"] = 0
        reg_real = ModelRegistry().register("bad-real", lambda: make_tiny_adapter(config=cfg))
        status, payload = handle_systemone(_body(model="bad-real"), reg_real, self.backend)
        self.assertError(status, payload, 503, "model_config_error")
        self.assertIn("temperature", payload["error"]["message"])

        from serve.systemone.adapters.decider import DeciderAdapter

        reg_missing = ModelRegistry().register(
            "missing-dir", lambda: DeciderAdapter("/no/such/systemone-model")
        )
        status, payload = handle_systemone(_body(model="missing-dir"), reg_missing, self.backend)
        self.assertError(status, payload, 503, "model_config_error")

    def test_bad_backend_contract_and_errors(self):
        class NoMaxContextBackend(DecisionBackend):
            def describe(self):
                return {"name": "bad", "simulated": True}

            def score(self, request):  # pragma: no cover
                return []

        status, payload = handle_systemone(_body(), self.registry, NoMaxContextBackend())
        self.assertError(status, payload, 500, "engine_error", "max_context")

        class BadRowsBackend(DecisionBackend):
            def describe(self):
                return {"name": "bad", "simulated": True, "max_context": 10000}

            def score(self, request):
                return []

        status, payload = handle_systemone(_body(), self.registry, BadRowsBackend())
        self.assertError(status, payload, 500, "engine_error")

        class RaisingBackend(DecisionBackend):
            def describe(self):
                return {"name": "raising", "simulated": True, "max_context": 10000}

            def score(self, request):
                raise RuntimeError("engine exploded")

        status, payload = handle_systemone(_body(), self.registry, RaisingBackend())
        self.assertError(status, payload, 500, "engine_error", "engine exploded")

    def test_json_and_array_states_accepted(self):
        for state in (
            {"ticket": "x", "items": [{"n": j} for j in range(9)]},
            [1, 2, 3, 4, 5, 6, 7, 8, 9],
            {"nested": {"rows": [1, 2, 3, 4, 5, 6, 7, 8]}},
        ):
            with self.subTest(state=state):
                status, payload = handle_systemone(_body(state=state), self.registry, self.backend)
                self.assertEqual(status, 200, payload)
                self.assertIn("dept", payload["answers"])


if __name__ == "__main__":
    unittest.main()
