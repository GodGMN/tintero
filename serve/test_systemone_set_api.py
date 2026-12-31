"""Generic SETSCORE dispatch/limits and synthetic d1 adapter tests."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import unittest
from unittest import mock

from serve.systemone.adapter import DecisionAdapter
from serve.systemone.api import handle_systemone
from serve.systemone.backend import DecisionBackend
from serve.systemone.errors import ModelConfigError, UnsupportedCapability
from serve.systemone.fake_backend import FakeBackend
from serve.systemone.registry import ADAPTERS, MODEL_ADAPTERS, ModelRegistry
from serve.systemone.server_transport import DecisionEngineManager
from serve.systemone.types import (
    Answers,
    ParsedRequest,
    Question,
    SetLimits,
    SetRow,
    SetScoreRequest,
)
from serve.test_systemone_set_common import (
    SYN_IM_END_ID,
    SYN_IM_START_ID,
    SYN_BOS_ID,
    TinyD1Tokenizer,
    make_tiny_d1_adapter,
    make_tiny_d1_calibration,
    make_tiny_d1_config,
)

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


def _d1_body(**overrides):
    body = {
        "model": "d1-2b",
        "state": {"ticket": {"id": 7, "note": "café"}},
        "questions": copy.deepcopy(D1_QUESTIONS),
    }
    body.update(overrides)
    return body


def _make_logits(score_request, plan_state, value_fn):
    logits = []
    for set_i, (set_row, slot_plans) in enumerate(
        zip(score_request.sets, plan_state.sets)
    ):
        set_logits = []
        for slot_i, (candidates, slot_plan) in enumerate(
            zip(set_row.candidate_ids, slot_plans)
        ):
            values = [0.0] * len(candidates)
            for group_i, group in enumerate(slot_plan.groups):
                for idx in group:
                    values[idx] = value_fn(set_i, slot_i, group_i, candidates[idx])
            set_logits.append(values)
        logits.append(set_logits)
    return logits


class _SetStubAdapter(DecisionAdapter):
    """Minimal readout='set' adapter returning a fixed SetScoreRequest."""

    def __init__(self, request: SetScoreRequest):
        self.request = request

    def capabilities(self):
        return {
            "question_types": ["noul"],
            "default_question_type": "noul",
            "question_keys": {"noul": ["type", "instructions", "criteria"]},
            "option_keys": ["independent", "layout"],
            "layouts": ["state_first"],
            "default_layout": "state_first",
            "request_fields": ["model", "state", "questions", "options", "independent", "layout"],
            "media_fields": ["assets", "files", "images", "audio", "videos"],
            "joint": False,
            "images": False,
            "state_formats": ["text", "json"],
            "readout": "set",
            "limits": {
                "max_request_bytes": 4 * 1024 * 1024,
                "max_state_bytes": 4 * 1024 * 1024,
                "max_questions": 64,
                "max_rows": 512,
            },
        }

    def plan(self, request):
        return self.request, request

    def read(self, plan_state, logits):
        return Answers({"q": {"type": "noul", "noul": logits[0][0][0]}})


class _RecordingSetBackend(DecisionBackend):
    def __init__(self, describe_extra=None):
        self.calls = []
        self.describe_extra = describe_extra or {}

    def describe(self):
        desc = {"name": "recording-set", "simulated": True, "max_context": 10000}
        desc.update(self.describe_extra)
        return desc

    def score(self, request):  # pragma: no cover - must not be called for readout=set
        raise AssertionError("score() must not be called for readout='set'")

    def score_set(self, request):
        self.calls.append(request)
        return [
            [[float(set_i * 10 + slot_i) for _ in candidates] for slot_i, candidates in enumerate(row.candidate_ids)]
            for set_i, row in enumerate(request.sets)
        ]


class RegistryTest(unittest.TestCase):
    def test_registry_maps_d1_model_and_adapter_names(self):
        self.assertEqual(MODEL_ADAPTERS["d1-2b"], ("serve.systemone.adapters.d1", "D1Adapter"))
        self.assertEqual(ADAPTERS["d1"], ("serve.systemone.adapters.d1", "D1Adapter"))
        registry = ModelRegistry().register_adapter("d1-2b", "d1")
        self.assertIn("d1-2b", registry)


class GenericDispatchTest(unittest.TestCase):
    def _request(self, **kwargs):
        defaults = dict(
            prefix_ids=[1, 2],
            sets=[
                SetRow(
                    suffix_ids=[3, 4],
                    q_lens=[2],
                    slots=[3],
                    candidate_ids=[[5, 6]],
                )
            ],
        )
        defaults.update(kwargs)
        return SetScoreRequest(**defaults)

    def test_dispatches_to_score_set_not_score(self):
        adapter = _SetStubAdapter(self._request())
        registry = ModelRegistry().register("stub-set", lambda: adapter)
        backend = _RecordingSetBackend({"set_limits": {"max_slots_per_set": 4}})
        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            backend,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(payload["x_tintero"]["rows"], 1)
        self.assertEqual(payload["x_tintero"]["backend"], "recording-set")
        self.assertIs(payload["x_tintero"]["simulated"], True)
        self.assertEqual(payload["usage"]["input_tokens"], 4)
        self.assertEqual(payload["answers"]["q"]["noul"], 0.0)

    def test_missing_backend_score_set_rejected_at_selection(self):
        adapter = _SetStubAdapter(self._request())
        registry = ModelRegistry().register("stub-set", lambda: adapter)

        class OnlyRows:
            def describe(self):
                return {"name": "rows-only", "simulated": True, "max_context": 100}

            def score(self, request):  # pragma: no cover
                return []

        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            OnlyRows(),
        )
        self.assertEqual(status, 500, payload)
        self.assertEqual(payload["error"]["code"], "engine_error")
        self.assertIn("score_set", payload["error"]["message"])

        class RowsOnlyBackend(DecisionBackend):
            def describe(self):
                return {"name": "rows-only", "simulated": True, "max_context": 100}

            def score(self, request):  # pragma: no cover
                return []

        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            RowsOnlyBackend(),
        )
        self.assertEqual(status, 503, payload)
        self.assertEqual(payload["error"]["code"], "model_not_loaded")
        self.assertIn("SETSCORE", payload["error"]["message"])

    def test_set_limits_return_413_before_backend_call(self):
        cases = [
            (
                self._request(sets=[
                    SetRow(
                        suffix_ids=[3, 4],
                        q_lens=[1, 1],
                        slots=[2, 3],
                        candidate_ids=[[5], [6]],
                    )
                ]),
                {"set_limits": {"max_questions_per_set": 1}},
                "request_too_large",
                413,
                "setscore_max_questions",
            ),
            (
                self._request(sets=[
                    SetRow(suffix_ids=[3, 4], q_lens=[2], slots=[2, 3], candidate_ids=[[5], [6]])
                ]),
                {"set_limits": {"max_slots_per_set": 1}},
                "request_too_large",
                413,
                "setscore_max_slots",
            ),
            (
                self._request(sets=[
                    SetRow(suffix_ids=[3], q_lens=[1], slots=[2], candidate_ids=[[5, 6, 7, 8]])
                ]),
                {"set_limits": {"max_candidates_per_slot": 3}},
                "request_too_large",
                413,
                "setscore_max_candidates",
            ),
            (
                self._request(sets=[
                    SetRow(suffix_ids=[3], q_lens=[1], slots=[2], candidate_ids=[[5]]),
                    SetRow(suffix_ids=[4], q_lens=[1], slots=[2], candidate_ids=[[5]]),
                ]),
                {"set_limits": {"max_sets_per_request": 1}},
                "request_too_large",
                413,
                "setscore_max_sets",
            ),
            (
                self._request(),
                {"set_limits": {"max_tokens_per_set": 3}},
                "state_too_long",
                413,
                "setscore_max_tokens",
            ),
            (
                self._request(),
                {"max_context": 3},
                "state_too_long",
                413,
                "max_context",
            ),
        ]
        for request, desc, code, status_want, message in cases:
            with self.subTest(code=code, message=message):
                adapter = _SetStubAdapter(request)
                registry = ModelRegistry().register("stub-set", lambda: adapter)
                backend = _RecordingSetBackend(desc)
                status, payload = handle_systemone(
                    {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
                    registry,
                    backend,
                )
                self.assertEqual(status, status_want, payload)
                self.assertEqual(payload["error"]["code"], code)
                self.assertIn(message, payload["error"]["message"])
                self.assertEqual(backend.calls, [])

    def test_bad_set_limits_in_backend_describe_is_engine_error(self):
        adapter = _SetStubAdapter(self._request())
        registry = ModelRegistry().register("stub-set", lambda: adapter)
        backend = _RecordingSetBackend({"set_limits": {"max_slots_per_set": 0}})
        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            backend,
        )
        self.assertEqual(status, 500, payload)
        self.assertEqual(payload["error"]["code"], "engine_error")

    def test_bad_set_logits_shape_is_engine_error(self):
        adapter = _SetStubAdapter(self._request())

        class BadLogits(_RecordingSetBackend):
            def score_set(self, request):
                return [[[]]]

        registry = ModelRegistry().register("stub-set", lambda: adapter)
        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            BadLogits(),
        )
        self.assertEqual(status, 500, payload)
        self.assertEqual(payload["error"]["code"], "engine_error")

    def test_readout_capability_is_validated(self):
        class BadCaps(_SetStubAdapter):
            def capabilities(self):
                caps = super().capabilities()
                caps["readout"] = "bogus"
                return caps

        registry = ModelRegistry().register("bad", lambda: BadCaps(self._request()))
        status, payload = handle_systemone(
            {"model": "bad", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            FakeBackend(),
        )
        self.assertEqual(status, 503, payload)
        self.assertEqual(payload["error"]["code"], "model_config_error")


class _AliveEngine:
    def __init__(self):
        self.ended = False
        self._loaded = True
        self.info = {}
        self.restarts = 0

    def alive(self):
        return not self.ended and self._loaded

    def restart(self):
        self.restarts += 1
        self.ended = False
        self._loaded = True

    def close(self):
        pass


class _ManagerTransport:
    def __init__(self, info=None):
        self.info = info or {"decision": "1", "score_v": "2"}

    def engine_info(self):
        return dict(self.info)

    def set_failure_handler(self, handler):
        self.handler = handler


class ManagerSetScoreTest(unittest.TestCase):
    def _request(self):
        return SetScoreRequest(
            prefix_ids=[1, 2],
            sets=[
                SetRow(
                    suffix_ids=[3, 4],
                    q_lens=[2],
                    slots=[3],
                    candidate_ids=[[5, 6]],
                )
            ],
        )

    def test_manager_facade_dispatches_set_request(self):
        adapter = _SetStubAdapter(self._request())
        registry = ModelRegistry().register("stub-set", lambda: adapter)
        backend = _RecordingSetBackend({"set_limits": {"max_slots_per_set": 4}})
        engine = _AliveEngine()
        manager = DecisionEngineManager(
            engine, _ManagerTransport(), lambda t: backend, start_timeout_s=2.0
        )
        status, payload = handle_systemone(
            {"model": "stub-set", "state": "s", "questions": {"q": {"type": "noul", "instructions": "x"}}},
            registry,
            manager,
        )
        self.assertEqual(status, 200, payload)
        self.assertEqual(len(backend.calls), 1)
        self.assertEqual(manager.describe()["set_limits"], {"max_slots_per_set": 4})

    def test_manager_score_set_lifecycle_and_metadata(self):
        class ConsumerBackend:
            def __init__(self):
                self.set_limits = {"max_slots_per_set": 4}
                self.last_timings = {"sets_ms": 1.0}
                self.calls = []
                self.fail = False

            def describe(self):
                return {
                    "name": "recording-set",
                    "simulated": True,
                    "max_context": 1000,
                    "set_limits": self.set_limits,
                }

            def score(self, request):  # pragma: no cover
                raise AssertionError("score() must not be called for readout='set'")

            def score_set(self, request):
                if self.fail:
                    engine._loaded = False
                    raise RuntimeError("boom")
                self.calls.append(request)
                return [[[0.5]]]

        engine = _AliveEngine()
        backend = ConsumerBackend()
        manager = DecisionEngineManager(
            engine, _ManagerTransport(), lambda t: backend, start_timeout_s=2.0
        )
        request = self._request()
        self.assertEqual(manager.score_set(request), [[[0.5]]])
        self.assertEqual(backend.calls, [request])
        self.assertEqual(manager.last_timings, {"sets_ms": 1.0})
        self.assertEqual(manager.set_limits, {"max_slots_per_set": 4})

        backend.fail = True
        with self.assertRaises(RuntimeError):
            manager.score_set(request)
        self.assertTrue(engine.ended)
        backend.fail = False
        self.assertEqual(manager.score_set(request), [[[0.5]]])
        self.assertEqual(engine.restarts, 1)


if __name__ == "__main__":
    unittest.main()
