"""Black-box acceptance tests for the d1 System One adapter (clean-room)."""

from __future__ import annotations

import copy
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock

from serve.systemone.adapters.d1 import D1Adapter
from serve.systemone.api import handle_systemone
from serve.systemone.errors import (
    InvalidRequest,
    ModelConfigError,
    RequestTooLarge,
    StateTooLong,
    UnsupportedCapability,
)
from serve.systemone.fake_backend import FakeBackend
from serve.systemone.limits import set_limits_to_dict
from serve.systemone.registry import ModelRegistry
from serve.systemone.types import (
    ParsedRequest,
    Question,
    SetLimits,
    SetScoreRequest,
)
from serve.test_systemone_set_common import (
    D1_TINY_CALIBRATION,
    D1_TINY_CONFIG,
    SYN_BOS_ID,
    TinyD1Tokenizer,
    make_tiny_d1_adapter,
    make_tiny_d1_calibration,
    make_tiny_d1_config,
)

_DEFAULT_CALIBRATION = object()
_EXPECTED_CONFIG_SHA = "701f3023c6941e32d4d2eb6f27a20b9928163338c7585eb5d4e4c031efcc1486"


class ExtraTokenTokenizer(TinyD1Tokenizer):
    """TinyD1Tokenizer with extra tokens at highest matching priority."""

    def __init__(self, extras=(), *, pairs=True):
        super().__init__(pairs=pairs)
        self._extra_by_id = {}
        for text, token_id in extras:
            self._tokens.insert(0, (text, token_id))
            self._extra_by_id[token_id] = text

    def id_to_token(self, token_id):
        if token_id in self._extra_by_id:
            return self._extra_by_id[token_id]
        return super().id_to_token(token_id)


class RuleBackend:
    """Logit-rule test backend from the protocol specification."""

    def __init__(self, tokenizer, rule):
        self.tokenizer = tokenizer
        self.rule = rule
        self.requests = []

    def describe(self):
        return {
            "name": "rule",
            "simulated": True,
            "max_context": 262144,
            "set_limits": set_limits_to_dict(SetLimits()),
        }

    def score(self, request):  # pragma: no cover - SETSCORE only
        raise AssertionError("score() must not be called")

    def score_set(self, request):
        self.requests.append(request)
        output = []
        for set_index, row in enumerate(request.sets):
            set_logits = []
            for slot_index, candidates in enumerate(row.candidate_ids):
                specific = self.rule.get(f"{set_index}:{slot_index}")
                wildcard = self.rule.get("*")
                values = []
                for candidate in candidates:
                    token = self.tokenizer.id_to_token(candidate)
                    if specific is not None and token in specific:
                        value = specific[token]
                    elif wildcard is not None and token in wildcard:
                        value = wildcard[token]
                    else:
                        value = 0.0
                    values.append(float(value))
                set_logits.append(values)
            output.append(set_logits)
        return output


class _NoD1EnvTestCase(unittest.TestCase):
    def setUp(self):
        super().setUp()
        patcher = mock.patch.dict(os.environ)
        patcher.start()
        self.addCleanup(patcher.stop)
        os.environ.pop("TINTERO_D1_MODEL_DIR", None)


def _make_adapter(
    *,
    tokenizer=None,
    config=None,
    calibration=_DEFAULT_CALIBRATION,
    allow_missing_calibration=False,
    limits=None,
):
    tok = TinyD1Tokenizer() if tokenizer is None else tokenizer
    cfg = make_tiny_d1_config() if config is None else config
    cal = make_tiny_d1_calibration() if calibration is _DEFAULT_CALIBRATION else calibration
    return D1Adapter(
        None,
        tokenizer=tok,
        config=cfg,
        calibration=cal,
        allow_missing_calibration=allow_missing_calibration,
        limits=limits,
    )


def _expected_capabilities(*, limits=None, version=None):
    if limits is None:
        limits = {
            "max_request_bytes": 4194304,
            "max_state_bytes": 4194304,
            "max_questions": 64,
            "max_rows": 512,
        }
    return {
        "question_types": ["choice", "noul", "score"],
        "question_type_aliases": {"bool": "noul"},
        "default_question_type": "choice",
        "question_keys": {
            "choice": ["type", "instructions", "criteria", "multiple"],
            "noul": ["type", "instructions", "criteria"],
            "score": ["type", "instructions", "criteria"],
        },
        "question_field_aliases": {"question": "instructions", "options": "criteria"},
        "option_keys": ["independent", "layout"],
        "layouts": ["state_first", "plain"],
        "layout_aliases": {"plain": "state_first"},
        "default_layout": "state_first",
        "request_fields": [
            "model",
            "state",
            "questions",
            "options",
            "independent",
            "layout",
        ],
        "media_fields": ["assets", "files", "images", "audio", "videos"],
        "max_options": 702,
        "max_levels": 10,
        "joint": False,
        "images": False,
        "state_formats": ["text", "json"],
        "null_state": False,
        "require_question_type": True,
        "readout": "set",
        "model_version_label": version,
        "config_sha256": _EXPECTED_CONFIG_SHA,
        "tokenizer_sha256": None,
        "limits": limits,
    }


def _assert_answers_almost(test, got, expected, places=12):
    if isinstance(expected, dict):
        test.assertIsInstance(got, dict)
        test.assertEqual(list(got.keys()), list(expected.keys()))
        for key, value in expected.items():
            _assert_answers_almost(test, got[key], value, places)
    elif isinstance(expected, list):
        test.assertIsInstance(got, list)
        test.assertEqual(len(got), len(expected))
        for item, want in zip(got, expected):
            _assert_answers_almost(test, item, want, places)
    elif isinstance(expected, float):
        test.assertNotIsInstance(got, bool)
        test.assertIsInstance(got, (int, float))
        test.assertAlmostEqual(got, expected, places=places)
    else:
        test.assertEqual(got, expected)


def _encode_ids(tokenizer, text):
    result = tokenizer.encode(text, add_special_tokens=False)
    if hasattr(result, "ids"):
        return list(result.ids)
    return list(result)


def _check_success_vector(
    test,
    *,
    tokenizer,
    body,
    rule,
    expected,
    config=None,
    calibration=_DEFAULT_CALIBRATION,
    allow_missing_calibration=False,
):
    adapter = _make_adapter(
        tokenizer=tokenizer,
        config=config,
        calibration=calibration,
        allow_missing_calibration=allow_missing_calibration,
    )
    registry = ModelRegistry().register("d1-2b", lambda: adapter)
    backend = RuleBackend(tokenizer, rule)
    status, payload = handle_systemone(body, registry, backend)
    test.assertEqual(status, 200, payload)
    test.assertEqual(len(backend.requests), 1)
    request = backend.requests[0]
    test.assertIsInstance(request, SetScoreRequest)

    prefix_ids = request.prefix_ids
    test.assertEqual(tokenizer.decode(prefix_ids), expected["prefix_text"])
    if "prefix_ids" in expected:
        test.assertEqual(prefix_ids, expected["prefix_ids"])
    else:
        test.assertEqual(prefix_ids, _encode_ids(tokenizer, expected["prefix_text"]))
    test.assertEqual(request.state_tokens, len(prefix_ids))
    test.assertEqual(request.state_tokens_used, len(prefix_ids))
    test.assertIs(request.state_truncated, False)
    test.assertEqual(payload["x_tintero"]["state_tokens"], expected["prefix_length"])
    test.assertEqual(payload["x_tintero"]["state_tokens_used"], expected["prefix_length"])
    test.assertIs(payload["x_tintero"]["state_truncated"], False)
    test.assertEqual(payload["x_tintero"]["rows"], len(expected["sets"]))
    test.assertEqual(len(request.sets), len(expected["sets"]))

    for set_row, want in zip(request.sets, expected["sets"]):
        test.assertEqual(set_row.prefix_ids, prefix_ids)
        test.assertEqual(tokenizer.decode(set_row.suffix_ids), want["suffix_text"])
        if "suffix_ids" in want:
            test.assertEqual(set_row.suffix_ids, want["suffix_ids"])
        else:
            test.assertEqual(
                set_row.suffix_ids, _encode_ids(tokenizer, want["suffix_text"])
            )
        test.assertEqual(set_row.q_lens, want["q_lens"])
        test.assertEqual(set_row.slots, want["slots"])
        test.assertEqual(set_row.candidate_ids, want["candidate_ids"])
        if "candidate_strings" in want:
            decoded = [
                [tokenizer.decode([cid]) for cid in candidates]
                for candidates in set_row.candidate_ids
            ]
            test.assertEqual(decoded, want["candidate_strings"])

    test.assertEqual(payload["usage"]["input_tokens"], expected["usage"])
    test.assertEqual(payload["usage"]["output_tokens"], 0)
    _assert_answers_almost(test, payload["answers"], expected["answers"])
    return payload


class ConstructionVectorTest(_NoD1EnvTestCase):
    def test_construction_vectors(self):
        tok = TinyD1Tokenizer()

        for bad_size in (1, 129, True, 16.0):
            with self.subTest(d1_set_size=bad_size):
                with self.assertRaises(ModelConfigError):
                    _make_adapter(
                        tokenizer=tok,
                        config=make_tiny_d1_config(d1_set_size=bad_size),
                    )

        for good_size in (2, 128):
            with self.subTest(d1_set_size=good_size):
                adapter = _make_adapter(
                    tokenizer=tok,
                    config=make_tiny_d1_config(d1_set_size=good_size),
                )
                self.assertEqual(adapter.describe()["d1_set_size"], good_size)

        cfg = make_tiny_d1_config()
        cfg.pop("d1_set_size")
        self.assertEqual(
            _make_adapter(tokenizer=tok, config=cfg).describe()["d1_set_size"], 16
        )

        with self.assertRaises(ModelConfigError):
            _make_adapter(tokenizer=tok, config=make_tiny_d1_config(d1_codes=3))
        cfg = make_tiny_d1_config()
        cfg.pop("d1_codes")
        self.assertEqual(_make_adapter(tokenizer=tok, config=cfg).describe()["d1_codes"], 1)

        for attention in (None, "causal"):
            cfg = make_tiny_d1_config()
            if attention is None:
                cfg.pop("d1_attention")
            else:
                cfg["d1_attention"] = attention
            with self.subTest(d1_attention=attention), self.assertRaises(ModelConfigError):
                _make_adapter(tokenizer=tok, config=cfg)

        cfg = make_tiny_d1_config()
        cfg.pop("bos_token_id")
        with self.assertRaises(ModelConfigError):
            _make_adapter(tokenizer=tok, config=cfg)
        with self.assertRaises(ModelConfigError):
            _make_adapter(tokenizer=tok, config=make_tiny_d1_config(bos_token_id=-1))

        with self.assertRaises(ModelConfigError):
            D1Adapter(
                None,
                tokenizer=TinyD1Tokenizer(),
                config=make_tiny_d1_config(),
                calibration=None,
            )

        adapter = D1Adapter(
            None,
            tokenizer=TinyD1Tokenizer(),
            config=make_tiny_d1_config(),
            calibration=None,
            allow_missing_calibration=True,
        )
        self.assertIsNone(adapter.describe()["calibration_sha256"])
        self.assertEqual(adapter.capabilities()["readout"], "set")

        with self.assertRaises(ModelConfigError):
            D1Adapter(
                None,
                tokenizer=TinyD1Tokenizer(),
                config=make_tiny_d1_config(),
                calibration=make_tiny_d1_calibration(),
                allow_missing_calibration=1,
            )

        with tempfile.TemporaryDirectory() as empty_dir:
            with self.assertRaises(ModelConfigError):
                D1Adapter(
                    empty_dir,
                    tokenizer=TinyD1Tokenizer(),
                    config=make_tiny_d1_config(),
                    calibration=None,
                )

        for table in (
            [[0.5, 0.5], [0.2, 0.2]],
            [[0.5, 0.5], [0.5, 0.6]],
            [[0, 0, 0]],
        ):
            with self.subTest(table=table), self.assertRaises(ModelConfigError):
                _make_adapter(
                    tokenizer=tok,
                    calibration=make_tiny_d1_calibration(tables={"multiple": table}),
                )
        with self.assertRaises(ModelConfigError):
            _make_adapter(
                tokenizer=tok, calibration=make_tiny_d1_calibration(tables=[1])
            )
        for temperatures in ({"noul": 0}, {"noul": True}):
            with self.subTest(temperatures=temperatures), self.assertRaises(ModelConfigError):
                _make_adapter(
                    tokenizer=tok,
                    calibration=make_tiny_d1_calibration(temperatures=temperatures),
                )
        with self.assertRaises(ModelConfigError):
            _make_adapter(
                tokenizer=tok, calibration=make_tiny_d1_calibration(default=None)
            )
        with self.assertRaises(ModelConfigError):
            make_tiny_d1_adapter(tokenizer=tok, calibration=[1])

        for calibration in ({}, {"x": 1, "default": 1.5}):
            with self.subTest(calibration=calibration):
                adapter = make_tiny_d1_adapter(tokenizer=tok, calibration=calibration)
                self.assertEqual(adapter.describe()["name"], "d1")

        with self.assertRaises(ValueError):
            make_tiny_d1_adapter(tokenizer=tok, limits={"max_questions": 0})

        adapter = make_tiny_d1_adapter(tokenizer=tok, limits={"max_questions": 5})
        self.assertEqual(
            adapter.capabilities()["limits"],
            {
                "max_request_bytes": 4194304,
                "max_state_bytes": 4194304,
                "max_questions": 5,
                "max_rows": 512,
            },
        )

        adapter = make_tiny_d1_adapter(tokenizer=tok)
        self.assertEqual(adapter.capabilities(), _expected_capabilities())
        self.assertEqual(
            adapter.describe(),
            {
                "name": "d1",
                "model_version_label": None,
                "config_sha256": _EXPECTED_CONFIG_SHA,
                "tokenizer_sha256": None,
                "calibration_sha256": None,
                "readout": "set",
                "d1_codes": 2,
                "d1_set_size": 16,
            },
        )


class DirectPlanVectorTest(_NoD1EnvTestCase):
    def setUp(self):
        super().setUp()
        self.adapter = make_tiny_d1_adapter(
            limits={"max_questions": 2, "max_state_bytes": 10}
        )
        self.base_question = (Question("q", "noul", "Ask?"),)

    def _request(self, **overrides):
        values = {
            "model": "d1-2b",
            "state": "s",
            "questions": self.base_question,
        }
        values.update(overrides)
        return ParsedRequest(**values)

    def _assert_plan_error(self, request, error_type):
        with self.assertRaises(error_type):
            self.adapter.plan(request)

    def test_direct_plan_vectors(self):
        self._assert_plan_error(
            self._request(state=None), UnsupportedCapability
        )
        self._assert_plan_error(self._request(state=5), InvalidRequest)
        self._assert_plan_error(
            self._request(abstain_below=0.5), UnsupportedCapability
        )
        self._assert_plan_error(
            self._request(max_state_tokens=10), UnsupportedCapability
        )
        for isolated in (False, True):
            with self.subTest(isolated=isolated):
                self._assert_plan_error(
                    self._request(isolated=isolated), UnsupportedCapability
                )
        self._assert_plan_error(
            self._request(independent=False), UnsupportedCapability
        )
        self._assert_plan_error(self._request(layout="chat"), UnsupportedCapability)
        for layout in ("plain", None):
            with self.subTest(layout=layout):
                planned, _ = self.adapter.plan(self._request(layout=layout))
                self.assertIsInstance(planned, SetScoreRequest)
        self._assert_plan_error(
            self._request(extra_options={"set_size": 16}), UnsupportedCapability
        )
        self._assert_plan_error(
            self._request(questions=()), InvalidRequest
        )
        three = tuple(Question(f"q{i}", "noul", "Ask?") for i in range(3))
        self._assert_plan_error(
            self._request(questions=three), RequestTooLarge
        )
        self._assert_plan_error(
            self._request(state="01234567890"), StateTooLong
        )
        self._assert_plan_error(
            self._request(
                state="01234567890",
                questions=(Question("q", "zzz", "Ask?"),),
            ),
            StateTooLong,
        )
        self._assert_plan_error(
            self._request(
                questions=(
                    Question("q0", "zzz", "Ask?"),
                    Question("q1", "noul", "Ask?"),
                    Question("q2", "noul", "Ask?"),
                )
            ),
            RequestTooLarge,
        )
        self._assert_plan_error(
            self._request(
                questions=(
                    Question("a", "noul", "Ask?"),
                    Question("a", "noul", "Ask?"),
                )
            ),
            InvalidRequest,
        )
        self._assert_plan_error(
            self._request(questions=(Question("", "noul", "Ask?"),)),
            InvalidRequest,
        )
        self.adapter.plan(
            self._request(questions=(Question("q", "bool", "Ask?"),))
        )
        self._assert_plan_error(
            self._request(questions=(Question("q", "range", "Ask?"),)),
            UnsupportedCapability,
        )
        self._assert_plan_error(
            self._request(
                questions=(
                    Question(
                        "q",
                        "choice",
                        "Pick?",
                        {"a": None, "b": None},
                        params={"step": 1},
                    ),
                )
            ),
            UnsupportedCapability,
        )
        self._assert_plan_error(
            self._request(
                questions=(
                    Question("q", "noul", "Ask?", params={"multiple": False}),
                )
            ),
            UnsupportedCapability,
        )
        self._assert_plan_error(
            self._request(
                questions=(
                    Question("q", "choice", "Pick?", {1: None}),
                )
            ),
            InvalidRequest,
        )
        self._assert_plan_error(
            self._request(
                questions=(Question("q", "noul", ["x"]),)
            ),
            InvalidRequest,
        )
        self.adapter.plan(
            self._request(
                questions=(Question("q", "score", "How?", ("p", "q")),)
            )
        )

    def test_direct_plan_tokenizer_guard(self):
        adapter = make_tiny_d1_adapter(
            tokenizer=ExtraTokenTokenizer([("\nA", 9999)]),
            limits={"max_questions": 2, "max_state_bytes": 10},
        )
        with self.assertRaises(UnsupportedCapability):
            adapter.plan(
                ParsedRequest(
                    model="d1-2b",
                    state="s",
                    questions=(Question("q", "noul", "Ask?"),),
                )
            )


class ApiErrorVectorTest(_NoD1EnvTestCase):
    def _tokenizer(self, key):
        if key == "tiny":
            return TinyD1Tokenizer()
        if key == "merge_nA":
            return ExtraTokenTokenizer([("\nA", 9999)])
        if key == "nl2":
            return ExtraTokenTokenizer([("\n\n", 9998)])
        if key == "colon_quote":
            return ExtraTokenTokenizer([(":\n\"", 9996)])
        raise AssertionError(key)

    def _run(self, tokenizer_key, extra_body, status_want, code):
        tokenizer = self._tokenizer(tokenizer_key)
        adapter = _make_adapter(tokenizer=tokenizer)
        registry = ModelRegistry().register("d1-2b", lambda: adapter)
        backend = FakeBackend()
        body = {"model": "d1-2b"}
        body.update(extra_body)
        status, payload = handle_systemone(body, registry, backend)
        self.assertEqual(status, status_want, payload)
        if code is not None:
            self.assertEqual(payload["error"]["code"], code, payload)
        else:
            self.assertIn("answers", payload, payload)

    def test_api_error_vectors(self):
        noul = {"q": {"type": "noul", "instructions": "Ask?"}}
        cases = [
            (
                "E01_first_boundary_guard",
                "merge_nA",
                {"state": "x", "questions": noul},
                400,
                "unsupported_capability",
            ),
            (
                "E02_later_question_header_guard",
                "merge_nA",
                {
                    "state": "x",
                    "questions": {
                        "q1": {"type": "noul", "instructions": "Bravo?"},
                        "q2": {"type": "noul", "instructions": "Ask?"},
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E03_leading_newline_position_dependent",
                "nl2",
                {
                    "state": "x",
                    "questions": {
                        "q": {"type": "noul", "instructions": "\nAsk?"}
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E03b_leading_newline_later_question_also_rejected",
                "nl2",
                {
                    "state": "x",
                    "questions": {
                        "p": {"type": "noul", "instructions": "P?"},
                        "q": {"type": "noul", "instructions": "\nAsk?"},
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E04_marker_colon_token_bad",
                "colon_quote",
                {
                    "state": "s",
                    "questions": {
                        "m": {
                            "type": "choice",
                            "instructions": "Which?",
                            "criteria": {"a": None, "b": None},
                            "multiple": True,
                        }
                    },
                },
                503,
                "model_config_error",
            ),
            (
                "E05_state_null",
                "tiny",
                {"state": None, "questions": noul},
                400,
                "unsupported_capability",
            ),
            (
                "E06_state_number",
                "tiny",
                {"state": 5, "questions": noul},
                400,
                "invalid_request",
            ),
            (
                "E07_missing_type",
                "tiny",
                {"state": "s", "questions": {"q": {"instructions": "x"}}},
                400,
                "invalid_request",
            ),
            (
                "E08_option_set_size",
                "tiny",
                {
                    "state": "s",
                    "questions": noul,
                    "options": {"set_size": 16},
                },
                400,
                "unsupported_capability",
            ),
            (
                "E09_option_abstain_below",
                "tiny",
                {
                    "state": "s",
                    "questions": noul,
                    "options": {"abstain_below": 0.0},
                },
                400,
                "unsupported_capability",
            ),
            (
                "E10_independent_false",
                "tiny",
                {"state": "s", "questions": noul, "independent": False},
                400,
                "unsupported_capability",
            ),
            (
                "E11_type_text",
                "tiny",
                {
                    "state": "s",
                    "questions": {"q": {"type": "text", "instructions": "x"}},
                },
                400,
                "unsupported_capability",
            ),
            (
                "E12_choice_extra_field_isolated",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {"a": None},
                            "isolated": False,
                        }
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E13_noul_multiple",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "noul",
                            "instructions": "x",
                            "multiple": True,
                        }
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E14_media_instructions",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "noul",
                            "instructions": {"type": "audio", "path": "x"},
                        }
                    },
                },
                400,
                "unsupported_capability",
            ),
            (
                "E15_blank_instructions",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {"type": "noul", "instructions": "   "}
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E16_choice_list_criteria",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": ["a", "b"],
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E17_score_one_level",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "score",
                            "instructions": "x",
                            "criteria": ["only"],
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E18_score_eleven_levels",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "score",
                            "instructions": "x",
                            "criteria": [str(i) for i in range(11)],
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E19_multiple_non_bool",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {"a": None},
                            "multiple": "yes",
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E20_noul_list_criteria",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "noul",
                            "instructions": "x",
                            "criteria": ["bad"],
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E21_choice_703_options",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {f"o{i}": None for i in range(703)},
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E22_choice_702_options_ok",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {f"o{i}": None for i in range(702)},
                        }
                    },
                },
                200,
                None,
            ),
            (
                "E23_multiple_257_options_413",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {f"o{i}": None for i in range(257)},
                            "multiple": True,
                        }
                    },
                },
                413,
                "request_too_large",
            ),
            (
                "E24_images_field",
                "tiny",
                {"state": "s", "questions": noul, "images": ["x"]},
                400,
                "unsupported_capability",
            ),
            (
                "E25_empty_choice_criteria",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "choice",
                            "instructions": "x",
                            "criteria": {},
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E26_score_nonstring_level",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "score",
                            "instructions": "x",
                            "criteria": ["a", 1],
                        }
                    },
                },
                400,
                "invalid_request",
            ),
            (
                "E27_noul_null_criteria_ok",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        "q": {
                            "type": "noul",
                            "instructions": "x",
                            "criteria": None,
                        }
                    },
                },
                200,
                None,
            ),
            (
                "E28_layout_chat",
                "tiny",
                {"state": "s", "questions": noul, "layout": "chat"},
                400,
                "unsupported_capability",
            ),
            (
                "E29_too_many_questions",
                "tiny",
                {
                    "state": "s",
                    "questions": {
                        f"q{i}": {"type": "noul", "instructions": "x"}
                        for i in range(65)
                    },
                },
                413,
                "request_too_large",
            ),
        ]
        for name, tokenizer_key, body, status_want, code in cases:
            with self.subTest(name=name):
                self._run(tokenizer_key, body, status_want, code)


def _det_random_logits(score_request):
    logits = []
    for set_index, row in enumerate(score_request.sets):
        set_logits = []
        for slot_index, candidates in enumerate(row.candidate_ids):
            slot_values = []
            for position, candidate in enumerate(candidates):
                numerator = (candidate * 31 + slot_index * 7 + set_index * 13 + position * 5) % 23
                slot_values.append((numerator - 11) / 4.0)
            set_logits.append(slot_values)
        logits.append(set_logits)
    return logits


def _request_key(score_request):
    return (
        tuple(score_request.prefix_ids),
        score_request.state_tokens,
        score_request.state_tokens_used,
        score_request.state_truncated,
        tuple(
            (
                tuple(row.suffix_ids),
                tuple(row.q_lens),
                tuple(row.slots),
                tuple(tuple(candidates) for candidates in row.candidate_ids),
            )
            for row in score_request.sets
        ),
    )


class CacheAndConcurrencyTest(_NoD1EnvTestCase):
    def test_cache_bounds_and_eviction_keep_results_stable(self):
        adapter = _make_adapter()
        sequences = []
        for a in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
            for b in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZ":
                    if len({a, b, c}) == 3:
                        sequences.append((a, b, c))
                    if len(sequences) >= 1030:
                        break
                if len(sequences) >= 1030:
                    break
            if len(sequences) >= 1030:
                break

        def plan_one(letters):
            criteria = {letter: None for letter in letters}
            question = Question("q", "choice", "Pick", criteria)
            request = ParsedRequest(model="d1-2b", state="s", questions=(question,))
            return adapter.plan(request)

        first_letters = sequences[0]
        first_request, first_state = plan_one(first_letters)
        first_answers = adapter.read(first_state, _det_random_logits(first_request))
        for letters in sequences[1:]:
            plan_one(letters)
        again_request, again_state = plan_one(first_letters)
        again_answers = adapter.read(again_state, _det_random_logits(again_request))
        self.assertEqual(_request_key(again_request), _request_key(first_request))
        self.assertEqual(again_answers, first_answers)

    def test_concurrent_planning_is_deterministic(self):
        adapter = _make_adapter()
        mixed_questions = (
            Question("flag", "noul", "Is it urgent?"),
            Question(
                "dept",
                "choice",
                "Which department?",
                {"billing": "charges", "technical": None},
            ),
            Question(
                "multi",
                "choice",
                "Which apply?",
                {"billing": "charges", "shipping": None},
                params={"multiple": True},
            ),
            Question("sev", "score", "How severe?", ["low", "medium", "high"]),
        )
        duplicate_choice = (
            Question(
                "dup",
                "choice",
                "Pick",
                {"A": "first", " A": "second", "B": "third"},
            ),
        )
        variants = [
            mixed_questions,
            duplicate_choice,
            (
                Question(
                    "wide",
                    "choice",
                    "Which?",
                    {f"opt{i}": None for i in range(27)},
                ),
            ),
            (
                Question(
                    "tag",
                    "choice",
                    "Tags?",
                    {"say \"hi\"": None, "<think>": "thinking", "x_y": None},
                    params={"multiple": True},
                ),
            ),
        ]

        def run_once(questions):
            request = ParsedRequest(
                model="d1-2b",
                state={"ticket": {"id": 7, "note": "café"}},
                questions=questions,
            )
            score_request, plan_state = adapter.plan(request)
            answers = adapter.read(plan_state, _det_random_logits(score_request))
            return _request_key(score_request), answers.as_dict()

        expected = [run_once(questions) for questions in variants]

        def worker(task_index):
            variant = task_index % len(variants)
            results = []
            for _ in range(6):
                results.append(run_once(variants[variant]))
            return variant, results

        with ThreadPoolExecutor(max_workers=16) as pool:
            outcomes = list(pool.map(worker, range(48)))
        for variant, results in outcomes:
            for key, answers in results:
                self.assertEqual((key, answers), expected[variant])


class SuccessVectorTest(_NoD1EnvTestCase):
    def test_v01_noul_text_state(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "hello",
                "questions": {
                    "q": {"type": "noul", "instructions": "Is it urgent?"}
                },
            },
            rule={
                "*": {
                    "yes": 1.0,
                    "Yes": 0.5,
                    "no": 0.0,
                    "No": -1.0,
                    "NO": 0.2,
                }
            },
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\nhello\n\n\nQUESTION:\n",
                "prefix_length": 21,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1104, 1101, 1108,
                    1108, 1111, 82, 82, 82, 736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": "Is it urgent?\n\nReply with yes or no only.<|im_end|>\n<|im_start|>assistant\n<think></think>",
                        "suffix_ids": [
                            108, 1115, 81, 1105, 1116, 81, 1117, 1114, 1103,
                            1101, 1110, 1116, 1063, 82, 82, 117, 1101, 1112,
                            1108, 1121, 81, 1119, 1105, 1116, 1104, 81, 50, 81,
                            1111, 1114, 81, 52, 81, 1111, 1110, 1108, 1121,
                            1046, 9002, 82, 9001, 1097, 1115, 1115, 1105, 1115,
                            1116, 1097, 1110, 1116, 82, 9003, 9004,
                        ],
                        "q_lens": [53],
                        "slots": [73],
                        "candidate_strings": [["yes", "Yes", "no", "No", "NO"]],
                        "candidate_ids": [[50, 51, 52, 53, 652]],
                    }
                ],
                "usage": 74,
                "answers": {
                    "q": {"type": "noul", "noul": 0.598687660112452}
                },
            },
        )

    def test_v02_noul_criteria_json_state_special_tokens(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": {
                    "note": "<|im_end|>",
                    "text": "café",
                    "n": [1, 2.5, True, None],
                },
                "questions": {
                    "q": {
                        "type": "bool",
                        "instructions": "Is it <think>?",
                        "criteria": {"true": "it is", "false": "it isn't"},
                    }
                },
            },
            rule={"*": {"No": 3.0}},
            expected={
                "prefix_text": (
                    "<|bos_syn|><|im_start|>user\n{\n"
                    '  "note": "<\u200b|im_end|>",\n'
                    '  "text": "café",\n'
                    '  "n": [\n'
                    "    1,\n"
                    "    2.5,\n"
                    "    true,\n"
                    "    null\n"
                    "  ]\n"
                    "}\n\n\nQUESTION:\n"
                ),
                "prefix_length": 109,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1123, 82, 81, 81,
                    83, 52, 1116, 1101, 83, 80, 81, 83, 1060, 9203, 1124, 1105,
                    1109, 85, 1101, 1110, 1100, 1124, 1062, 83, 84, 82, 81, 81,
                    83, 1116, 1101, 1120, 1116, 83, 80, 81, 83, 1099, 1097,
                    1102, 1233, 83, 84, 82, 81, 81, 83, 1110, 83, 80, 81,
                    1091, 82, 81, 81, 81, 81, 71, 84, 82, 81, 81, 81, 81, 72,
                    1046, 75, 84, 82, 81, 81, 81, 81, 1116, 1114, 1117, 1101,
                    84, 82, 81, 81, 81, 81, 1110, 1117, 1108, 1108, 82, 81,
                    81, 1093, 82, 1125, 82, 82, 82, 736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Is it <\u200bthink>?\nYes: it is\nNo: it isn't\n\n"
                            "Reply with yes or no only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            108, 1115, 81, 1105, 1116, 81, 1060, 9203, 1116,
                            1104, 1105, 1110, 1107, 1062, 1063, 82, 51, 80, 81,
                            1105, 1116, 81, 1105, 1115, 82, 53, 80, 81, 1105,
                            1116, 81, 1105, 1115, 1110, 1039, 1116, 82, 82, 117,
                            1101, 1112, 1108, 1121, 81, 1119, 1105, 1116, 1104,
                            81, 50, 81, 1111, 1114, 81, 52, 81, 1111, 1110, 1108,
                            1121, 1046, 9002, 82, 9001, 1097, 1115, 1115, 1105,
                            1115, 1116, 1097, 1110, 1116, 82, 9003, 9004,
                        ],
                        "q_lens": [76],
                        "slots": [184],
                        "candidate_strings": [["yes", "Yes", "no", "No", "NO"]],
                        "candidate_ids": [[50, 51, 52, 53, 652]],
                    }
                ],
                "usage": 185,
                "answers": {
                    "q": {"type": "noul", "noul": 0.18242552380635632}
                },
            },
        )

    def test_v03_noul_partial_criteria_and_empty_criteria(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "a": {
                        "type": "noul",
                        "instructions": "A?",
                        "criteria": {"true": 1},
                    },
                    "b": {
                        "type": "noul",
                        "instructions": "B?",
                        "criteria": {},
                    },
                },
            },
            rule={"0:0": {"yes": 2.0}, "0:1": {"no": 2.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "A?\nYes: 1\nNo: None\n\nReply with yes or no only."
                            "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                            "QUESTION:\nB?\n\nReply with yes or no only."
                            "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            100, 1063, 82, 51, 80, 81, 71, 82, 53, 80, 81, 53,
                            1110, 1101, 82, 82, 117, 1101, 1112, 1108, 1121, 81,
                            1119, 1105, 1116, 1104, 81, 50, 81, 1111, 1114, 81,
                            52, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82, 9001,
                            1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116,
                            82, 9003, 9004, 736, 422, 802, 677, 80, 82, 101,
                            1063, 82, 82, 117, 1101, 1112, 1108, 1121, 81, 1119,
                            1105, 1116, 1104, 81, 50, 81, 1111, 1114, 81, 52, 81,
                            1111, 1110, 1108, 1121, 1046, 9002, 82, 9001, 1097,
                            1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116, 82,
                            9003, 9004,
                        ],
                        "q_lens": [54, 48],
                        "slots": [70, 118],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                        ],
                    }
                ],
                "usage": 119,
                "answers": {
                    "a": {"type": "noul", "noul": 0.7310585786300049},
                    "b": {"type": "noul", "noul": 0.2689414213699951},
                },
            },
        )

    def test_v04_choice_letters_underscore_falsy_desc(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "ticket",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Which department?",
                        "criteria": {
                            "billing": "charges",
                            "tech_support": None,
                            "sales": "",
                            "other_x": 0,
                        },
                    }
                },
            },
            rule={"*": {"A": 0.5, "B": 2.0, "C": 1.0, "D": 0.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\nticket\n\n\nQUESTION:\n",
                "prefix_length": 22,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1116, 1105, 1099,
                    1107, 1101, 1116, 82, 82, 82, 736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Which department?\n\nOptions:\n"
                            "A charges\n"
                            "B tech support\n"
                            "C sales\n"
                            "D other x\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            122, 1104, 1105, 1099, 1104, 81, 1100, 1101, 1112,
                            1097, 1114, 1116, 1109, 1101, 1110, 1116, 1063, 82,
                            82, 114, 1112, 1116, 1105, 1111, 1110, 1115, 80, 82,
                            100, 81, 1099, 1104, 1097, 1114, 1103, 1101, 1115, 82,
                            101, 81, 1116, 1101, 1099, 1104, 81, 1115, 1117, 1112,
                            1112, 1111, 1114, 1116, 82, 102, 81, 1115, 1097, 1108,
                            1101, 1115, 82, 103, 81, 1111, 1116, 1104, 1101, 1114,
                            81, 1120, 82, 82, 117, 1101, 1112, 1108, 1121, 81,
                            1119, 1105, 1116, 1104, 81, 1116, 1104, 1101, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 81, 1099, 1111,
                            1100, 1101, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004,
                        ],
                        "q_lens": [119],
                        "slots": [140],
                        "candidate_strings": [["A", "B", "C", "D"]],
                        "candidate_ids": [[100, 101, 102, 103]],
                    }
                ],
                "usage": 141,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "tech_support",
                        "confidence": 0.4087009733881603,
                        "probabilities": {
                            "billing": 0.19305666990126247,
                            "tech_support": 0.4087009733881603,
                            "sales": 0.2478896710143163,
                            "other_x": 0.15035268569626095,
                        },
                    }
                },
            },
        )

    def test_v05_choice_single_letter_labels_are_codes(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Pick",
                        "criteria": {"B": "bee", "A": "aye"},
                    }
                },
            },
            rule={"*": {"A": 1.0, "B": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Pick\n\nOptions:\nB bee\nA aye\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            115, 1105, 1099, 1107, 82, 82, 114, 1112, 1116,
                            1105, 1111, 1110, 1115, 80, 82, 101, 81, 1098, 1101,
                            1101, 82, 100, 81, 1097, 1121, 1101, 82, 82, 117,
                            1101, 1112, 1108, 1121, 81, 1119, 1105, 1116, 1104,
                            81, 1116, 1104, 1101, 81, 1111, 1112, 1116, 1105,
                            1111, 1110, 81, 1099, 1111, 1100, 1101, 81, 1111,
                            1110, 1108, 1121, 1046, 9002, 82, 9001, 1097, 1115,
                            1115, 1105, 1115, 1116, 1097, 1110, 1116, 82, 9003,
                            9004,
                        ],
                        "q_lens": [75],
                        "slots": [91],
                        "candidate_strings": [["B", "A"]],
                        "candidate_ids": [[101, 100]],
                    }
                ],
                "usage": 92,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "B",
                        "confidence": 0.5,
                        "probabilities": {"B": 0.5, "A": 0.5},
                    }
                },
            },
        )

    def test_v06_choice_lowercase_labels_tie(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Pick",
                        "criteria": {"a": None, "b": None},
                    }
                },
            },
            rule={},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Pick\n\nOptions:\na a\nb b\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            115, 1105, 1099, 1107, 82, 82, 114, 1112, 1116,
                            1105, 1111, 1110, 1115, 80, 82, 1097, 81, 1097, 82,
                            1098, 81, 1098, 82, 82, 117, 1101, 1112, 1108, 1121,
                            81, 1119, 1105, 1116, 1104, 81, 1116, 1104, 1101, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 81, 1099, 1111,
                            1100, 1101, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004,
                        ],
                        "q_lens": [71],
                        "slots": [87],
                        "candidate_strings": [["a", "b"]],
                        "candidate_ids": [[1097, 1098]],
                    }
                ],
                "usage": 88,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "a",
                        "confidence": 0.5,
                        "probabilities": {"a": 0.5, "b": 0.5},
                    }
                },
            },
        )


    def test_v07_choice_28_labels_d1_codes_2(self):
        labels = {f"opt{i}": None for i in range(28)}
        lines = [f"{chr(65 + i)} opt{i}" for i in range(26)] + ["AA opt26", "AB opt27"]
        probs = {f"opt{i}": 0.021943515168815143 for i in range(28)}
        probs["opt25"] = 0.16214186459011076
        probs["opt27"] = 0.26732674102069554
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": labels,
                    }
                },
            },
            rule={"*": {"AB": 5.0, "Z": 4.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Which?\n\nOptions:\n"
                            + "\n".join(lines)
                            + "\n\nReply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "q_lens": [279],
                        "slots": [295],
                        "candidate_strings": [
                            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["AA", "AB"]
                        ],
                        "candidate_ids": [list(range(100, 126)) + [300, 301]],
                    }
                ],
                "usage": 296,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "opt27",
                        "confidence": 0.26732674102069554,
                        "probabilities": probs,
                    }
                },
            },
        )

    def test_v08_choice_28_labels_d1_codes_1(self):
        labels = {f"opt{i}": None for i in range(28)}
        lines = [f"{chr(65 + i)} opt{i}" for i in range(26)] + ["a opt26", "b opt27"]
        probs = {f"opt{i}": 0.03490557189450298 for i in range(28)}
        probs["opt1"] = 0.057549558848419634
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            config=make_tiny_d1_config(d1_codes=1),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": labels,
                    }
                },
            },
            rule={"*": {"B": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Which?\n\nOptions:\n"
                            + "\n".join(lines)
                            + "\n\nReply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "q_lens": [279],
                        "slots": [295],
                        "candidate_strings": [
                            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["a", "b"]
                        ],
                        "candidate_ids": [
                            list(range(100, 126)) + [1097, 1098]
                        ],
                    }
                ],
                "usage": 296,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "opt1",
                        "confidence": 0.057549558848419634,
                        "probabilities": probs,
                    }
                },
            },
        )

    def test_v09_choice_27_labels_no_pair_tokens_fallback(self):
        labels = {f"opt{i}": None for i in range(27)}
        lines = [f"{chr(65 + i)} opt{i}" for i in range(26)] + ["a opt26"]
        probs = {f"opt{i}": 0.03280658095069629 for i in range(27)}
        probs["opt26"] = 0.1470288952818965
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(pairs=False),
            body={
                "model": "d1-2b",
                "state": "x",
                "questions": {
                    "w": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": labels,
                    }
                },
            },
            rule={"*": {"a": 3.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\nx\n\n\nQUESTION:\n",
                "prefix_length": 21,
                "sets": [
                    {
                        "suffix_text": (
                            "Which?\n\nOptions:\n"
                            + "\n".join(lines)
                            + "\n\nReply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "q_lens": [271],
                        "slots": [291],
                        "candidate_strings": [
                            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["a"]
                        ],
                        "candidate_ids": [list(range(100, 126)) + [1097]],
                    }
                ],
                "usage": 292,
                "answers": {
                    "w": {
                        "type": "choice",
                        "choice": "opt26",
                        "confidence": 0.1470288952818965,
                        "probabilities": probs,
                    }
                },
            },
        )

    def test_v10_choice_duplicate_stripped_letter_labels(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Pick",
                        "criteria": {"A": "first", " A": "second", "B": "third"},
                    }
                },
            },
            rule={"*": {"C": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Pick\n\nOptions:\nA first\nB second\nC third\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            115, 1105, 1099, 1107, 82, 82, 114, 1112, 1116,
                            1105, 1111, 1110, 1115, 80, 82, 100, 81, 1102, 1105,
                            1114, 1115, 1116, 82, 101, 81, 1115, 1101, 1099,
                            1111, 1110, 1100, 82, 102, 81, 1116, 1104, 1105,
                            1114, 1100, 82, 82, 117, 1101, 1112, 1108, 1121, 81,
                            1119, 1105, 1116, 1104, 81, 1116, 1104, 1101, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 81, 1099, 1111,
                            1100, 1101, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004,
                        ],
                        "q_lens": [88],
                        "slots": [104],
                        "candidate_strings": [["A", "B", "C"]],
                        "candidate_ids": [[100, 101, 102]],
                    }
                ],
                "usage": 105,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "B",
                        "confidence": 0.45186276187760605,
                        "probabilities": {
                            "A": 0.274068619061197,
                            " A": 0.274068619061197,
                            "B": 0.45186276187760605,
                        },
                    }
                },
            },
        )

    def test_v11_score_median_differs_from_argmax(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "s": {
                        "type": "score",
                        "instructions": "How severe?",
                        "criteria": ["low", "mid", "high"],
                    }
                },
            },
            rule={"*": {"0": 3.0, "1": 0.0, "2": 2.9}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "How severe?\n\n0 low\n1 mid\n2 high\n\n"
                            "Reply with a single digit 0-2 only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            107, 1111, 1119, 81, 1115, 1101, 1118, 1101, 1114,
                            1101, 1063, 82, 82, 70, 81, 1108, 1111, 1119, 82, 71,
                            81, 1109, 1105, 1100, 82, 72, 81, 1104, 1105, 1103,
                            1104, 82, 82, 117, 1101, 1112, 1108, 1121, 81, 1119,
                            1105, 1116, 1104, 81, 1097, 81, 1115, 1105, 1110,
                            1103, 1108, 1101, 81, 1100, 1105, 1103, 1105, 1116,
                            81, 70, 86, 72, 81, 1111, 1110, 1108, 1121, 1046,
                            9002, 82, 9001, 1097, 1115, 1115, 1105, 1115, 1116,
                            1097, 1110, 1116, 82, 9003, 9004,
                        ],
                        "q_lens": [83],
                        "slots": [99],
                        "candidate_strings": [["0", "1", "2"]],
                        "candidate_ids": [[70, 71, 72]],
                    }
                ],
                "usage": 100,
                "answers": {
                    "s": {
                        "type": "score",
                        "score": 1.0,
                        "confidence": 0.459905531292958,
                        "probabilities": {
                            "0": 0.459905531292958,
                            "1": 0.10261879485054642,
                            "2": 0.4374756738564956,
                        },
                        "legend": {"0": "low", "1": "mid", "2": "high"},
                    }
                },
            },
        )

    def test_v12_score_bucket_temperature_override(self):
        body = {
            "model": "d1-2b",
            "state": "s",
            "questions": {
                "s": {
                    "type": "score",
                    "instructions": "How severe?",
                    "criteria": ["low", "mid", "high"],
                }
            },
        }
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            calibration=make_tiny_d1_calibration(
                temperatures={"score:3": 0.5}
            ),
            body=body,
            rule={"*": {"0": 3.0, "1": 0.0, "2": 2.9}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "How severe?\n\n0 low\n1 mid\n2 high\n\n"
                            "Reply with a single digit 0-2 only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            107, 1111, 1119, 81, 1115, 1101, 1118, 1101, 1114,
                            1101, 1063, 82, 82, 70, 81, 1108, 1111, 1119, 82, 71,
                            81, 1109, 1105, 1100, 82, 72, 81, 1104, 1105, 1103,
                            1104, 82, 82, 117, 1101, 1112, 1108, 1121, 81, 1119,
                            1105, 1116, 1104, 81, 1097, 81, 1115, 1105, 1110,
                            1103, 1108, 1101, 81, 1100, 1105, 1103, 1105, 1116,
                            81, 70, 86, 72, 81, 1111, 1110, 1108, 1121, 1046,
                            9002, 82, 9001, 1097, 1115, 1115, 1105, 1115, 1116,
                            1097, 1110, 1116, 82, 9003, 9004,
                        ],
                        "q_lens": [83],
                        "slots": [99],
                        "candidate_strings": [["0", "1", "2"]],
                        "candidate_ids": [[70, 71, 72]],
                    }
                ],
                "usage": 100,
                "answers": {
                    "s": {
                        "type": "score",
                        "score": 0.0,
                        "confidence": 0.5490856472661427,
                        "probabilities": {
                            "0": 0.5490856472661427,
                            "1": 0.0013610472433372076,
                            "2": 0.4495533054905201,
                        },
                        "legend": {"0": "low", "1": "mid", "2": "high"},
                    }
                },
            },
        )


    def test_v13_multiple_two_options(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "m": {
                        "type": "choice",
                        "instructions": "Which apply?",
                        "criteria": {"billing": "charges", "shipping": None},
                        "multiple": True,
                    }
                },
            },
            rule={"0:0": {"yes": 1.0}, "0:1": {"no": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Which apply?\n\nOptions:\n"
                            '"billing": charges\n'
                            '"shipping": shipping\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"billing":\n"shipping":'
                        ),
                        "suffix_ids": [
                            122, 1104, 1105, 1099, 1104, 81, 1097, 1112, 1112,
                            1108, 1121, 1063, 82, 82, 114, 1112, 1116, 1105,
                            1111, 1110, 1115, 80, 82, 83, 1098, 1105, 1108,
                            1108, 1105, 1110, 1103, 83, 80, 81, 1099, 1104,
                            1097, 1114, 1103, 1101, 1115, 82, 83, 1115, 1104,
                            1105, 1112, 1112, 1105, 1110, 1103, 83, 80, 81,
                            1115, 1104, 1105, 1112, 1112, 1105, 1110, 1103, 82,
                            82, 117, 1101, 1112, 1108, 1121, 81, 1119, 1105,
                            1116, 1104, 81, 50, 81, 1111, 1114, 81, 52, 81,
                            1102, 1111, 1114, 81, 1101, 1097, 1099, 1104, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097,
                            1110, 1116, 82, 9003, 9004, 83, 1098, 1105, 1108,
                            1108, 1105, 1110, 1103, 83, 80, 82, 83, 1115, 1104,
                            1105, 1112, 1112, 1105, 1110, 1103, 83, 80,
                        ],
                        "q_lens": [135],
                        "slots": [139, 151],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                        ],
                    }
                ],
                "usage": 152,
                "answers": {
                    "m": {
                        "type": "choice",
                        "choices": ["billing"],
                        "probabilities": {
                            "billing": 0.8234820100820068,
                            "shipping": 0.17651798991799314,
                        },
                    }
                },
            },
        )

    def test_v14_multiple_json_quoted_and_special_labels(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "m": {
                        "type": "choice",
                        "instructions": "Tags?",
                        "criteria": {
                            'say "hi"': None,
                            "<think>": "thinking",
                            "x_y": None,
                        },
                        "multiple": True,
                    }
                },
            },
            rule={
                "0:0": {"Yes": 0.2},
                "0:1": {"yes": 0.0, "no": 0.0},
                "0:2": {"NO": 4.0},
            },
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            'Tags?\n\nOptions:\n"say \\"hi\\"": say "hi"\n'
                            '"<\u200bthink>": thinking\n'
                            '"x_y": x_y\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"say \\"hi\\"":\n'
                            '"<\u200bthink>":\n"x_y":'
                        ),
                        "suffix_ids": [
                            119, 1097, 1103, 1115, 1063, 82, 82, 114, 1112,
                            1116, 1105, 1111, 1110, 1115, 80, 82, 83, 1115,
                            1097, 1121, 81, 1092, 83, 1104, 1105, 1092, 83, 83,
                            80, 81, 1115, 1097, 1121, 81, 83, 1104, 1105, 83,
                            82, 83, 1060, 9203, 1116, 1104, 1105, 1110, 1107,
                            1062, 83, 80, 81, 1116, 1104, 1105, 1110, 1107,
                            1105, 1110, 1103, 82, 83, 1120, 85, 1121, 83, 80,
                            81, 1120, 85, 1121, 82, 82, 117, 1101, 1112, 1108,
                            1121, 81, 1119, 1105, 1116, 1104, 81, 50, 81, 1111,
                            1114, 81, 52, 81, 1102, 1111, 1114, 81, 1101, 1097,
                            1099, 1104, 81, 1111, 1112, 1116, 1105, 1111, 1110,
                            1046, 9002, 82, 9001, 1097, 1115, 1115, 1105, 1115,
                            1116, 1097, 1110, 1116, 82, 9003, 9004, 83, 1115,
                            1097, 1121, 81, 1092, 83, 1104, 1105, 1092, 83, 83,
                            80, 82, 83, 1060, 9203, 1116, 1104, 1105, 1110,
                            1107, 1062, 83, 80, 82, 83, 1120, 85, 1121, 83, 80,
                        ],
                        "q_lens": [153],
                        "slots": [150, 162, 169],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                        ],
                    }
                ],
                "usage": 170,
                "answers": {
                    "m": {
                        "type": "choice",
                        "choices": ['say "hi"', "<think>"],
                        "probabilities": {
                            'say "hi"': 0.5697675962374691,
                            "<think>": 0.5,
                            "x_y": 0.010791725977254934,
                        },
                    }
                },
            },
        )

    def test_v15_mixed_four_questions_one_set(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": {"ticket": {"id": 7, "note": "café"}},
                "questions": {
                    "flag": {
                        "type": "noul",
                        "instructions": "Is it urgent?",
                    },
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
                },
            },
            rule={
                "0:0": {"yes": 0.4},
                "0:1": {"B": 0.7},
                "0:2": {"yes": 2.0},
                "0:3": {"no": 0.3},
                "0:4": {"2": 1.0},
            },
            expected={
                "prefix_text": (
                    "<|bos_syn|><|im_start|>user\n{\n"
                    '  "ticket": {\n'
                    '    "id": 7,\n'
                    '    "note": "café"\n'
                    "  }\n"
                    "}\n\n\nQUESTION:\n"
                ),
                "prefix_length": 68,
                "sets": [
                    {
                        "suffix_text": (
                            "Is it urgent?\n\nReply with yes or no only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                            "QUESTION:\nWhich department?\n\nOptions:\n"
                            "A charges\nB technical\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                            "QUESTION:\nWhich apply?\n\nOptions:\n"
                            '"billing": charges\n"shipping": shipping\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"billing":\n'
                            '"shipping":QUESTION:\nHow severe?\n\n0 low\n1 medium\n'
                            "2 high\n\nReply with a single digit 0-2 only."
                            "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                        ),
                        "q_lens": [53, 104, 141, 92],
                        "slots": [120, 224, 353, 365, 457],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["A", "B"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["0", "1", "2"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [100, 101],
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                            [70, 71, 72],
                        ],
                    }
                ],
                "usage": 458,
                "answers": {
                    "flag": {"type": "noul", "noul": 0.549833997312478},
                    "dept": {
                        "type": "choice",
                        "choice": "technical",
                        "confidence": 0.5866175789173301,
                        "probabilities": {
                            "billing": 0.41338242108267,
                            "technical": 0.5866175789173301,
                        },
                    },
                    "multi": {
                        "type": "choice",
                        "choices": ["billing"],
                        "probabilities": {
                            "billing": 0.9284782467867294,
                            "shipping": 0.3957804764636774,
                        },
                    },
                    "sev": {
                        "type": "score",
                        "score": 1.0,
                        "confidence": 0.45186276187760605,
                        "probabilities": {
                            "0": 0.274068619061197,
                            "1": 0.274068619061197,
                            "2": 0.45186276187760605,
                        },
                        "legend": {"0": "low", "1": "medium", "2": "high"},
                    },
                },
            },
        )

    def test_v16_seventeen_noul_two_sets(self):
        def suffix(question):
            return (
                question
                + "?\n\nReply with yes or no only.<|im_end|>\n"
                "<|im_start|>assistant\n<think></think>"
            )

        set0_suffix = suffix("Q0") + "".join(
            "QUESTION:\n" + suffix(f"Q{i}") for i in range(1, 16)
        )
        set1_suffix = suffix("Q16")
        noul_candidates = [["yes", "Yes", "no", "No", "NO"]] * 16
        noul_ids = [[50, 51, 52, 53, 652]] * 16
        answers = {f"q{i}": {"type": "noul", "noul": 0.5} for i in range(17)}
        answers["q16"] = {"type": "noul", "noul": 0.6224593312018546}
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "state",
                "questions": {
                    f"q{i}": {"type": "noul", "instructions": f"Q{i}?"}
                    for i in range(17)
                },
            },
            rule={"1:0": {"yes": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\nstate\n\n\nQUESTION:\n",
                "prefix_length": 21,
                "sets": [
                    {
                        "suffix_text": set0_suffix,
                        "q_lens": [43, 49, 49, 49, 49, 49, 49, 49, 49, 49, 50, 50, 50, 50, 50, 50],
                        "slots": [63, 112, 161, 210, 259, 308, 357, 406, 455, 504, 554, 604, 654, 704, 754, 804],
                        "candidate_strings": noul_candidates,
                        "candidate_ids": noul_ids,
                    },
                    {
                        "suffix_text": set1_suffix,
                        "q_lens": [44],
                        "slots": [64],
                        "candidate_strings": [["yes", "Yes", "no", "No", "NO"]],
                        "candidate_ids": [[50, 51, 52, 53, 652]],
                    },
                ],
                "usage": 870,
                "answers": answers,
            },
        )

    def test_v17_set_size_2_three_questions(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            config=make_tiny_d1_config(d1_set_size=2),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "n": {"type": "noul", "instructions": "N?"},
                    "s": {
                        "type": "score",
                        "instructions": "S?",
                        "criteria": ["a", "b"],
                    },
                    "c": {
                        "type": "choice",
                        "instructions": "C?",
                        "criteria": {"x": None, "y": None},
                    },
                },
            },
            rule={"0:1": {"1": 1.0}, "1:0": {"B": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "N?\n\nReply with yes or no only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                            "QUESTION:\nS?\n\n0 a\n1 b\n\n"
                            "Reply with a single digit 0-1 only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            113, 1063, 82, 82, 117, 1101, 1112, 1108, 1121, 81,
                            1119, 1105, 1116, 1104, 81, 50, 81, 1111, 1114, 81,
                            52, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82, 9001,
                            1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116,
                            82, 9003, 9004, 736, 422, 802, 677, 80, 82, 118,
                            1063, 82, 82, 70, 81, 1097, 82, 71, 81, 1098, 82, 82,
                            117, 1101, 1112, 1108, 1121, 81, 1119, 1105, 1116,
                            1104, 81, 1097, 81, 1115, 1105, 1110, 1103, 1108,
                            1101, 81, 1100, 1105, 1103, 1105, 1116, 81, 70, 86,
                            71, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82, 9001,
                            1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116,
                            82, 9003, 9004,
                        ],
                        "q_lens": [42, 69],
                        "slots": [58, 127],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["0", "1"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [70, 71],
                        ],
                    },
                    {
                        "suffix_text": (
                            "C?\n\nOptions:\nx x\ny y\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            102, 1063, 82, 82, 114, 1112, 1116, 1105, 1111,
                            1110, 1115, 80, 82, 1120, 81, 1120, 82, 1121, 81,
                            1121, 82, 82, 117, 1101, 1112, 1108, 1121, 81, 1119,
                            1105, 1116, 1104, 81, 1116, 1104, 1101, 81, 1111,
                            1112, 1116, 1105, 1111, 1110, 81, 1099, 1111, 1100,
                            1101, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004,
                        ],
                        "q_lens": [69],
                        "slots": [85],
                        "candidate_strings": [["x", "y"]],
                        "candidate_ids": [[1120, 1121]],
                    },
                ],
                "usage": 214,
                "answers": {
                    "n": {"type": "noul", "noul": 0.5},
                    "s": {
                        "type": "score",
                        "score": 1.0,
                        "confidence": 0.6224593312018546,
                        "probabilities": {
                            "0": 0.37754066879814546,
                            "1": 0.6224593312018546,
                        },
                        "legend": {"0": "a", "1": "b"},
                    },
                    "c": {
                        "type": "choice",
                        "choice": "x",
                        "confidence": 0.5,
                        "probabilities": {"x": 0.5, "y": 0.5},
                    },
                },
            },
        )

    def test_v18_space_prefixed_variants_max_pool(self):
        _check_success_vector(
            self,
            tokenizer=ExtraTokenTokenizer([(" A", 9100), (" B", 9101)]),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "instructions": "Pick",
                        "criteria": {"xa": None, "yb": None, "zc": None},
                    }
                },
            },
            rule={
                "*": {
                    "A": 0.0,
                    " A": 2.0,
                    "B": 1.0,
                    " B": -5.0,
                    "C": 1.5,
                }
            },
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Pick\n\nOptions:\nA xa\nB yb\nC zc\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            115, 1105, 1099, 1107, 82, 82, 114, 1112, 1116,
                            1105, 1111, 1110, 1115, 80, 82, 100, 81, 1120, 1097,
                            82, 101, 81, 1121, 1098, 82, 102, 81, 1122, 1099, 82,
                            82, 117, 1101, 1112, 1108, 1121, 81, 1119, 1105,
                            1116, 1104, 81, 1116, 1104, 1101, 81, 1111, 1112,
                            1116, 1105, 1111, 1110, 81, 1099, 1111, 1100, 1101,
                            81, 1111, 1110, 1108, 1121, 1046, 9002, 82, 9001,
                            1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004,
                        ],
                        "q_lens": [78],
                        "slots": [94],
                        "candidate_strings": [["A", " A", "B", " B", "C"]],
                        "candidate_ids": [[100, 9100, 101, 9101, 102]],
                    }
                ],
                "usage": 95,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "xa",
                        "confidence": 0.4192289516096977,
                        "probabilities": {
                            "xa": 0.4192289516096977,
                            "yb": 0.25427521259046565,
                            "zc": 0.3264958357998367,
                        },
                    }
                },
            },
        )


    def test_v19_array_state_layout_plain_instructions_whitespace(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": [1, "x", {"k": None}, True, 1.5, [], {}],
                "questions": {
                    "q": {"type": "noul", "question": "  Spaced?  "}
                },
                "layout": "plain",
            },
            rule={"*": {"yes": -1.0}},
            expected={
                "prefix_text": (
                    '<|bos_syn|><|im_start|>user\n[\n  1,\n  "x",\n'
                    '  {\n    "k": null\n  },\n  true,\n  1.5,\n  [],\n'
                    "  {}\n]\n\n\nQUESTION:\n"
                ),
                "prefix_length": 80,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1091, 82, 81, 81,
                    71, 84, 82, 81, 81, 83, 1120, 83, 84, 82, 81, 81, 1123, 82,
                    81, 81, 81, 81, 83, 1107, 83, 80, 81, 1110, 1117, 1108,
                    1108, 82, 81, 81, 1125, 84, 82, 81, 81, 1116, 1114, 1117,
                    1101, 84, 82, 81, 81, 71, 1046, 75, 84, 82, 81, 81, 1091,
                    1093, 84, 82, 81, 81, 1123, 1125, 82, 1093, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "  Spaced?  \n\nReply with yes or no only."
                            "<|im_end|>\n<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            81, 81, 118, 1112, 1097, 1099, 1101, 1100, 1063,
                            81, 81, 82, 82, 117, 1101, 1112, 1108, 1121, 81,
                            1119, 1105, 1116, 1104, 81, 50, 81, 1111, 1114, 81,
                            52, 81, 1111, 1110, 1108, 1121, 1046, 9002, 82, 9001,
                            1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116,
                            82, 9003, 9004,
                        ],
                        "q_lens": [51],
                        "slots": [130],
                        "candidate_strings": [["yes", "Yes", "no", "No", "NO"]],
                        "candidate_ids": [[50, 51, 52, 53, 652]],
                    }
                ],
                "usage": 131,
                "answers": {
                    "q": {"type": "noul", "noul": 0.5}
                },
            },
        )

    def test_v20_choice_nonstring_truthy_desc_and_field_aliases(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "c": {
                        "type": "choice",
                        "question": "Which?",
                        "options": {"n": 5, "t": True, "l": ["x"], "o": {"k": 1}},
                    }
                },
            },
            rule={"*": {"D": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            "Which?\n\nOptions:\nn 5\nt True\nl ['x']\n"
                            "o {'k': 1}\n\n"
                            "Reply with the option code only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "suffix_ids": [
                            122, 1104, 1105, 1099, 1104, 1063, 82, 82, 114,
                            1112, 1116, 1105, 1111, 1110, 1115, 80, 82, 1110,
                            81, 75, 82, 1116, 81, 119, 1114, 1117, 1101, 82,
                            1108, 81, 1091, 1039, 1120, 1039, 1093, 82, 1111, 81,
                            1123, 1039, 1107, 1039, 80, 81, 71, 1125, 82, 82,
                            117, 1101, 1112, 1108, 1121, 81, 1119, 1105, 1116,
                            1104, 81, 1116, 1104, 1101, 81, 1111, 1112, 1116,
                            1105, 1111, 1110, 81, 1099, 1111, 1100, 1101, 81,
                            1111, 1110, 1108, 1121, 1046, 9002, 82, 9001, 1097,
                            1115, 1115, 1105, 1115, 1116, 1097, 1110, 1116, 82,
                            9003, 9004,
                        ],
                        "q_lens": [95],
                        "slots": [111],
                        "candidate_strings": [["n", "t", "l", "o"]],
                        "candidate_ids": [[1110, 1116, 1108, 1111]],
                    }
                ],
                "usage": 112,
                "answers": {
                    "c": {
                        "type": "choice",
                        "choice": "n",
                        "confidence": 0.25,
                        "probabilities": {
                            "n": 0.25,
                            "t": 0.25,
                            "l": 0.25,
                            "o": 0.25,
                        },
                    }
                },
            },
        )

    def test_v21_no_calibration_opt_out(self):
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            calibration=None,
            allow_missing_calibration=True,
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "n": {"type": "noul", "instructions": "N?"},
                    "m": {
                        "type": "choice",
                        "instructions": "M?",
                        "criteria": {"p": None, "q": None},
                        "multiple": True,
                    },
                    "s": {
                        "type": "score",
                        "instructions": "S?",
                        "criteria": ["a", "b", "c", "d"],
                    },
                },
            },
            rule={
                "0:0": {"yes": 1.0},
                "0:1": {"yes": 0.1},
                "0:3": {"3": 2.0, "0": 1.0},
            },
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "sets": [
                    {
                        "suffix_text": (
                            "N?\n\nReply with yes or no only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                            "QUESTION:\nM?\n\nOptions:\n"
                            '"p": p\n"q": q\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"p":\n'
                            '"q":QUESTION:\nS?\n\n0 a\n1 b\n2 c\n3 d\n\n'
                            "Reply with a single digit 0-3 only.<|im_end|>\n"
                            "<|im_start|>assistant\n<think></think>"
                        ),
                        "q_lens": [42, 92, 77],
                        "slots": [58, 145, 150, 227],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["0", "1", "2", "3"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                            [70, 71, 72, 73],
                        ],
                    }
                ],
                "usage": 228,
                "answers": {
                    "n": {"type": "noul", "noul": 0.7310585786300049},
                    "m": {
                        "type": "choice",
                        "choices": ["p", "q"],
                        "probabilities": {
                            "p": 0.52497918747894,
                            "q": 0.5,
                        },
                    },
                    "s": {
                        "type": "score",
                        "score": 3.0,
                        "confidence": 0.6102956854136232,
                        "probabilities": {
                            "0": 0.22451523569930606,
                            "1": 0.08259453944353537,
                            "2": 0.08259453944353537,
                            "3": 0.6102956854136232,
                        },
                        "legend": {"0": "a", "1": "b", "2": "c", "3": "d"},
                    },
                },
            },
        )

    def test_v22_choice_temperature_bucket_mid_and_inventory(self):
        mid_lines = [f"{chr(65 + i)} o{i}" for i in range(4)]
        inv_lines = [f"{chr(65 + i)} o{i}" for i in range(26)] + ["AA o26"]
        suffix_text = (
            "M?\n\nOptions:\n"
            + "\n".join(mid_lines)
            + "\n\nReply with the option code only.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
            "QUESTION:\nI?\n\nOptions:\n"
            + "\n".join(inv_lines)
            + "\n\nReply with the option code only.<|im_end|>\n"
            "<|im_start|>assistant\n<think></think>"
        )
        mid_probs = {"o0": 0.7112345942275939}
        mid_probs.update({f"o{i}": 0.09625513525746873 for i in range(1, 4)})
        inv_probs = {"o0": 0.047061436026312756}
        inv_probs.update({f"o{i}": 0.0366514832297572 for i in range(1, 27)})
        _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            calibration=make_tiny_d1_calibration(
                temperatures={"choice:mid": 0.5, "choice:inventory": 4.0}
            ),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "mid": {
                        "type": "choice",
                        "instructions": "M?",
                        "criteria": {f"o{i}": None for i in range(4)},
                    },
                    "inv": {
                        "type": "choice",
                        "instructions": "I?",
                        "criteria": {f"o{i}": None for i in range(27)},
                    },
                },
            },
            rule={"0:0": {"A": 1.0}, "0:1": {"A": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "sets": [
                    {
                        "suffix_text": suffix_text,
                        "q_lens": [81, 219],
                        "slots": [97, 316],
                        "candidate_strings": [
                            ["A", "B", "C", "D"],
                            list("ABCDEFGHIJKLMNOPQRSTUVWXYZ") + ["AA"],
                        ],
                        "candidate_ids": [
                            [100, 101, 102, 103],
                            list(range(100, 126)) + [300],
                        ],
                    }
                ],
                "usage": 317,
                "answers": {
                    "mid": {
                        "type": "choice",
                        "choice": "o0",
                        "confidence": 0.7112345942275939,
                        "probabilities": mid_probs,
                    },
                    "inv": {
                        "type": "choice",
                        "choice": "o0",
                        "confidence": 0.047061436026312756,
                        "probabilities": inv_probs,
                    },
                },
            },
        )

    def test_v23_multiple_colon_token_with_newline(self):
        _check_success_vector(
            self,
            tokenizer=ExtraTokenTokenizer([(":\n", 9997)]),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "m": {
                        "type": "choice",
                        "instructions": "Which?",
                        "criteria": {"a": None, "b": None},
                        "multiple": True,
                    }
                },
            },
            rule={"0:0": {"yes": 1.0}},
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 16,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 9997,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            'Which?\n\nOptions:\n"a": a\n"b": b\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"a":\n"b":'
                        ),
                        "suffix_ids": [
                            122, 1104, 1105, 1099, 1104, 1063, 82, 82, 114,
                            1112, 1116, 1105, 1111, 1110, 1115, 9997, 83, 1097,
                            83, 80, 81, 1097, 82, 83, 1098, 83, 80, 81, 1098, 82,
                            82, 117, 1101, 1112, 1108, 1121, 81, 1119, 1105,
                            1116, 1104, 81, 50, 81, 1111, 1114, 81, 52, 81,
                            1102, 1111, 1114, 81, 1101, 1097, 1099, 1104, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097,
                            1110, 1116, 82, 9003, 9004, 83, 1097, 83, 9997, 83,
                            1098, 83, 80,
                        ],
                        "q_lens": [88],
                        "slots": [99, 103],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                        ],
                    }
                ],
                "usage": 104,
                "answers": {
                    "m": {
                        "type": "choice",
                        "choices": ["a", "b"],
                        "probabilities": {
                            "a": 0.8234820100820068,
                            "b": 0.5,
                        },
                    }
                },
            },
        )

    def test_v24_multiple_table_knot_edges(self):
        payload = _check_success_vector(
            self,
            tokenizer=TinyD1Tokenizer(),
            calibration=make_tiny_d1_calibration(
                tables={"multiple": [[0.3, 0.1], [0.5, 0.5], [0.6, 0.9]]}
            ),
            body={
                "model": "d1-2b",
                "state": "s",
                "questions": {
                    "m": {
                        "type": "choice",
                        "instructions": "W?",
                        "criteria": {"p": None, "q": None, "r": None},
                        "multiple": True,
                    }
                },
            },
            rule={
                "0:0": {"yes": 0.0, "no": 0.0},
                "0:1": {"yes": -2.0, "Yes": -2.0, "no": 0.0},
                "0:2": {"yes": 3.0},
            },
            expected={
                "prefix_text": "<|bos_syn|><|im_start|>user\ns\n\n\nQUESTION:\n",
                "prefix_length": 17,
                "prefix_ids": [
                    9000, 9001, 1117, 1115, 1101, 1114, 82, 1115, 82, 82, 82,
                    736, 422, 802, 677, 80, 82,
                ],
                "sets": [
                    {
                        "suffix_text": (
                            'W?\n\nOptions:\n"p": p\n"q": q\n"r": r\n\n'
                            "Reply with yes or no for each option.<|im_end|>\n"
                            '<|im_start|>assistant\n<think></think>"p":\n'
                            '"q":\n"r":'
                        ),
                        "suffix_ids": [
                            122, 1063, 82, 82, 114, 1112, 1116, 1105, 1111,
                            1110, 1115, 80, 82, 83, 1112, 83, 80, 81, 1112, 82,
                            83, 1113, 83, 80, 81, 1113, 82, 83, 1114, 83, 80, 81,
                            1114, 82, 82, 117, 1101, 1112, 1108, 1121, 81, 1119,
                            1105, 1116, 1104, 81, 50, 81, 1111, 1114, 81, 52, 81,
                            1102, 1111, 1114, 81, 1101, 1097, 1099, 1104, 81,
                            1111, 1112, 1116, 1105, 1111, 1110, 1046, 9002, 82,
                            9001, 1097, 1115, 1115, 1105, 1115, 1116, 1097, 1110,
                            1116, 82, 9003, 9004, 83, 1112, 83, 80, 82, 83, 1113,
                            83, 80, 82, 83, 1114, 83, 80,
                        ],
                        "q_lens": [98],
                        "slots": [104, 109, 114],
                        "candidate_strings": [
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                            ["yes", "Yes", "no", "No", "NO"],
                        ],
                        "candidate_ids": [
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                            [50, 51, 52, 53, 652],
                        ],
                    }
                ],
                "usage": 115,
                "answers": {
                    "m": {
                        "type": "choice",
                        "choices": ["p", "r"],
                        "probabilities": {
                            "p": 0.5000000000000001,
                            "q": 0.1,
                            "r": 0.9,
                        },
                    }
                },
            },
        )
        self.assertEqual(
            payload["answers"]["m"]["probabilities"]["p"], 0.5000000000000001
        )


if __name__ == "__main__":
    unittest.main()
