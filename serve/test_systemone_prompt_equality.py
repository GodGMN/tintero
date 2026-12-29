"""Byte-identical prompt/slot equality against official decider-ai.

We compare :class:`serve.systemone.adapters.decider.DeciderAdapter` with
``decider.prompt.build`` plus the ``Decider._system_one_items`` orchestration
for 340 cases covering narrow/wide choice, score list/legend, noul with/without
instructions, isolation, independent/joint rows, text/JSON states (with index
annotation), unicode and state truncation.

The official test keeps its oracle tokenizer loaded through transformers'
``AutoTokenizer`` (its own Rust backend over the pinned tokenizer.json), while
the adapter uses the ``tokenizers`` library directly.  ``decider.infer`` imports
torch at module import; because torch is deliberately not installed here, the
two tiny pure-Python helpers it contributes (``neutralize_options`` and
``_NoShuffle``) are semantically identical, reformatted copies of the functions
in ``decider/infer.py``.  The prompt construction itself is the official
``decider.prompt.build`` and ``decider.systemone`` code.

In a clean venv without decider-ai/tokenizers/transformers/the pinned model
directory, the whole class is skipped with an explicit reason.
"""

from __future__ import annotations

import copy
import json
import os
import random
import shutil
import tempfile
import unittest
from pathlib import Path

from serve.systemone.tokens import row_sequence, unique_tokens, unique_tokens_for_rows
from serve.systemone.types import ParsedRequest, Question
from serve.test_systemone_common import (
    make_adapter,
    make_temp_model_dir,
    model_dir,
    tokenizers_available,
    transformers_available,
)

NEUTRAL_NONE = "not listed here"


def _neutralize_options(options):
    # Semantically identical, reformatted from decider/infer.py @ 91b6fa9b
    # (infer.py imports torch, which is not installed).
    out, back = [], {}
    for o in options:
        key = o.strip().lower()
        if key.startswith("none of the above") or key in (
            "none of the above",
            "none",
            "n/a",
            "none of these",
        ):
            out.append(NEUTRAL_NONE)
            back[NEUTRAL_NONE] = o
        else:
            out.append(o)
    return out, back


class _NoShuffle:
    # Semantically identical, reformatted from decider/infer.py @ 91b6fa9b.
    def shuffle(self, x):
        pass

    def sample(self, xs, k):
        return xs[:k]


class _Q:
    def __init__(self, text, options, gold=0):
        self.text, self.options, self.gold = text, options, gold


class _Ex:
    def __init__(self, context, qs):
        self.context, self.qs = context, qs


def oracle_items(
    P,
    S1,
    tok,
    state,
    raw_questions,
    *,
    independent,
    max_state_tokens,
    isolated,
    neutralize_none,
    isolated_levels,
):
    """decider.infer.Decider._system_one_items @ 91b6fa9b, using official modules."""
    isolated = (isolated_levels if isolated is None else isolated) and independent
    ctx = S1.render_state(state)
    rqs = {k: S1.render_question(v) for k, v in raw_questions.items()}
    opts = (
        (lambda r: _neutralize_options(r["options"])[0])
        if neutralize_none
        else (lambda r: list(r["options"]))
    )
    flat, index = S1.plan_rows(rqs, isolated)
    rows = [[r] for r in flat] if independent else [flat]
    items = [
        P.build(
            _Ex(ctx, [_Q(r["question"], opts(r), 0) for r in row]),
            tok,
            _NoShuffle(),
            max_options=P.MAX_OPTIONS,
            max_ctx_tokens=max_state_tokens,
            layout="state_first",
            chat=None,
        )
        for row in rows
    ]
    return rqs, index, items


def _question(qid: str, spec: dict) -> Question:
    qtype = spec.get("type", "choice")
    if qtype == "bool":
        qtype = "noul"
    instructions = spec["instructions"] if "instructions" in spec else spec.get("question", "")
    criteria = spec["criteria"] if "criteria" in spec else spec.get("options")
    return Question(
        id=qid,
        type=qtype,
        instructions=copy.deepcopy(instructions),
        criteria=copy.deepcopy(criteria),
        isolated=bool(spec.get("isolated", True)),
    )


# ---- case generation --------------------------------------------------------
_WORDS = ["billing", "technical", "sales", "returns", "fraude", "cuenta", "soporte", "envío"]


def _choice_spec(rng, i, n, *, wide=False, isolated=True):
    kind = i % 5
    if kind == 0:
        crit = {f"option {j}": None for j in range(n)}
    elif kind == 1:
        crit = {f"option {j}": f"description for option {j}" for j in range(n)}
    elif kind == 2:
        crit = {
            f"option {j}": (
                {"what": f"thing {j}", "tags": [j, "ü"], "ok": j % 2 == 0}
                if j % 2 == 0
                else [j, {"nested": True, "label": f"öz{j}"}]
            )
            for j in range(n)
        }
    elif kind == 3:
        crit = {
            f"option {j} é": (
                None if j % 3 == 0 else ("" if j % 3 == 1 else {"n": j, "ok": j % 2 == 0})
            )
            for j in range(n)
        }
    else:
        crit = {_WORDS[j % len(_WORDS)] + f"_{j}": {"desc": j} if j % 2 else None for j in range(n)}
    if kind == 4 and i % 10 == 9:
        # decider accepts a plain list for choice criteria too
        crit = [f"item {j} ü" for j in range(n)]
    instr_kind = i % 4
    if instr_kind == 0:
        instructions = "Which option fits the context?"
    elif instr_kind == 1:
        instructions = {"question": "Pick one", "locale": "es-ES", "index": i}
    elif instr_kind == 2:
        instructions = ["choose", {"from": n}, i]
    else:
        instructions = f"¿Qué opción aplica? caso {i} 🙂"
    return {
        "type": "choice",
        "instructions": instructions,
        "criteria": crit,
        "isolated": isolated,
    }


def _score_spec(rng, i, n, *, legend=False, isolated=True):
    if legend:
        keys = [str(k) for k in range(n)]
        rng.shuffle(keys)
        crit = {}
        for k in keys:
            idx = int(k)
            if idx % 3 == 0:
                crit[k] = f"level {idx} desc"
            elif idx % 3 == 1:
                crit[k] = {"level": idx, "meaning": f"nivel {idx} é"}
            else:
                crit[k] = [idx, {"text": f"lvl{idx}"}]
    else:
        crit = []
        for idx in range(n):
            if idx % 3 == 0:
                crit.append(f"level {idx} desc")
            elif idx % 3 == 1:
                crit.append({"level": idx, "meaning": f"nivel {idx} é"})
            else:
                crit.append([idx, {"text": f"lvl{idx}"}])
    instructions = (
        f"How severe? caso {i}" if i % 3 else {"ask": "severity", "scale": n, "case": i}
    )
    return {"type": "score", "instructions": instructions, "criteria": crit, "isolated": isolated}


def _noul_spec(rng, i, *, without_instructions=False, isolated=True):
    kind = i % 4
    if without_instructions:
        if kind == 0:
            return {
                "type": "noul",
                "criteria": {"true": "money back", "false": "anything else"},
                "isolated": isolated,
            }
        if kind == 1:
            return {
                "type": "noul",
                "instructions": None,
                "criteria": {"true": {"what": "a refund request"}, "false": ""},
                "isolated": isolated,
            }
        if kind == 2:
            return {
                "type": "bool",
                "instructions": "",
                "criteria": {"false": ["no refund", {"why": "not asked"}]},
                "isolated": isolated,
            }
        return {
            "type": "noul",
            "criteria": {"true": None, "false": "no refund asked"},
            "isolated": isolated,
        }
    instructions = f"Does the user ask for a refund? caso {i}" if i % 2 else {"ask": "refund?", "i": i}
    if kind == 0:
        crit = None
    elif kind == 1:
        crit = {"true": "money back", "false": "anything else"}
    elif kind == 2:
        crit = {"true": {"what": "refund", "sure": i % 2 == 0}}
    else:
        crit = {"false": ["other", i]}
    spec = {"type": "noul", "instructions": instructions, "isolated": isolated}
    if crit is not None:
        spec["criteria"] = crit
    return spec


def _state(rng, i):
    kind = i % 8
    if kind == 0:
        return "My card was charged twice for the same purchase and I want a refund."
    if kind == 1:
        return ""
    if kind == 2:
        return "árvíztűrő tükörfúrógép 🙂\n\nlínea dos\n" + " ".join(_WORDS[: i % 4 + 1])
    if kind == 3:
        return {
            "ticket": {"id": i, "body": "x" * (40 + i * 7), "tags": ["a", "b"]},
            "rows": [{"v": j, "label": f"fila {j} é"} for j in range(i % 5)],
        }
    if kind == 4:
        return {
            "ticket": {"body": "long body", "nested": {"notes": list(range(10 + i % 5))}},
            "items": [{"v": j, "ok": j % 2 == 0} for j in range(8 + i % 7)],
            "empty": [],
            "scalars": list(range(8 + i % 4)),
        }
    if kind == 5:
        return [{"idx": j, "text": f"entry {j}"} if j % 2 else j for j in range(9 + i % 4)]
    if kind == 6:
        return json.dumps({"wrapped": [{"i": j, "é": True} for j in range(8)]}, ensure_ascii=False)
    return " ".join(
        rng.choice(["alpha", "beta", "gamma", "delta", "ticket", "refund", "{", "}", "é"])
        for _ in range(400 + (i % 7) * 60)
    )


def build_cases():
    rng = random.Random(20260220)
    cases = []

    edge_states = [
        "plain state",
        "",
        "árvíztűrő 🙂\nline two",
        {"items": [{"a": j} for j in range(9)], "n": 3},
        list(range(10)),
        json.dumps({"z": [{"i": j} for j in range(8)]}, ensure_ascii=False),
    ]
    edge_questions = [
        {
            "q_choice": {
                "type": "choice",
                "instructions": "Which team?",
                "criteria": {
                    "billing": "charges",
                    "returns": {"what": "refunds", "not_for": "delivery"},
                    "other": None,
                },
            }
        },
        {
            "q_wide": {
                "type": "choice",
                "instructions": "Which label?",
                "criteria": {f"L{j}": (None if j % 2 else f"label {j}") for j in range(255)},
            }
        },
        {
            "q_score_list": {
                "type": "score",
                "instructions": "How angry?",
                "criteria": ["calm", "annoyed", {"level": "furious", "n": 2}],
            }
        },
        {
            "q_score_legend": {
                "type": "score",
                "instructions": "Severity?",
                "criteria": {"2": "high", "0": "none", "1": "low"},
            }
        },
        {
            "q_noul_plain": {"type": "noul", "instructions": "Refund?"},
            "q_noul_desc": {
                "type": "noul",
                "instructions": {"ask": "refund?"},
                "criteria": {"true": "money back", "false": "other"},
            },
            "q_noul_noinstr": {
                "type": "noul",
                "criteria": {"true": {"what": "a refund request"}},
            },
            "q_bool_alias": {
                "type": "bool",
                "instructions": "",
                "criteria": {"false": "no refund"},
            },
        },
        {
            "q_isolated_off": {
                "type": "score",
                "instructions": "Mood?",
                "criteria": ["a", "b", "c"],
                "isolated": False,
            },
            "q_narrow_list": {
                "type": "choice",
                "instructions": "Pick",
                "criteria": ["one", "two", "trés", {"k": "v"}],
            },
        },
        {
            "q_mix": {
                "type": "choice",
                "instructions": "Which?",
                "criteria": {"a": "d", "b": None, "c": ["x", 1]},
            },
        },
    ]
    for s_i, state in enumerate(edge_states):
        for q_i, questions in enumerate(edge_questions):
            for independent in (True, False):
                for isolated in (None, False):
                    cases.append(
                        dict(
                            name=f"edge-state{s_i}-q{q_i}-ind{independent}-iso{isolated}",
                            state=state,
                            questions=questions,
                            independent=independent,
                            max_state_tokens=32768,
                            isolated=isolated,
                            config="pinned",
                        )
                    )

    long_state = " ".join(["word"] * 500)
    for cap in (1, 2, 5, 17, 64, 127):
        for questions in (edge_questions[0], edge_questions[4], edge_questions[1]):
            cases.append(
                dict(
                    name=f"trunc-cap{cap}-q{len(cases)}",
                    state=long_state,
                    questions=questions,
                    independent=True,
                    max_state_tokens=cap,
                    isolated=None,
                    config="pinned",
                )
            )

    target_generated = 140
    g = 0
    while g < target_generated:
        n = 2 + (g % 9)
        q = _choice_spec(rng, g, n, isolated=bool((g // 2) % 2))
        state = _state(rng, g)
        ind = bool((g // 3) % 2)
        iso = None if g % 5 else False
        max_state = 32768 if g % 17 else 23
        cases.append(
            dict(
                name=f"gen{g}-narrow-choice-n{n}",
                state=state,
                questions={f"c{g}": q},
                independent=ind,
                max_state_tokens=max_state,
                isolated=iso,
                config="pinned",
            )
        )
        g += 1
        if g >= target_generated:
            break

        wide_ns = [11, 12, 13, 20, 26, 27, 40, 64, 100, 127, 200, 254, 255]
        n = wide_ns[(g // 2) % len(wide_ns)]
        q = _choice_spec(rng, g, n, wide=True, isolated=bool((g // 3) % 2))
        state = _state(rng, g + 3)
        cases.append(
            dict(
                name=f"gen{g}-wide-choice-n{n}",
                state=state,
                questions={f"w{g}": q},
                independent=bool((g // 4) % 2),
                max_state_tokens=32768 if g % 19 else 31,
                isolated=None,
                config="pinned",
            )
        )
        g += 1
        if g >= target_generated:
            break

        n = 2 + (g % 9)
        q = _score_spec(rng, g, n, legend=bool(g % 2), isolated=bool((g // 2) % 2))
        state = _state(rng, g + 5)
        cases.append(
            dict(
                name=f"gen{g}-score-n{n}-legend{bool(g % 2)}",
                state=state,
                questions={f"s{g}": q},
                independent=bool((g // 3) % 2),
                max_state_tokens=32768 if g % 13 else 12,
                isolated=None if g % 3 else True,
                config="pinned",
            )
        )
        g += 1
        if g >= target_generated:
            break

        q1 = _noul_spec(rng, g, without_instructions=bool(g % 2), isolated=bool((g // 2) % 2))
        q2 = _noul_spec(rng, g + 1, without_instructions=bool((g + 1) % 2), isolated=True)
        state = _state(rng, g + 7)
        cases.append(
            dict(
                name=f"gen{g}-noul",
                state=state,
                questions={f"n{g}": q1, f"n{g}b": q2},
                independent=bool((g // 3) % 2),
                max_state_tokens=32768,
                isolated=None if g % 4 else False,
                config="pinned",
            )
        )
        g += 1
        if g >= target_generated:
            break

        mix = {
            f"m{g}_choice": _choice_spec(rng, g + 1, 2 + (g % 8), isolated=True),
            f"m{g}_score": _score_spec(rng, g + 2, 2 + (g % 9), legend=bool(g % 2), isolated=bool(g % 3)),
            f"m{g}_noul": _noul_spec(rng, g + 3, without_instructions=bool(g % 2)),
        }
        if g % 4 == 0:
            mix[f"m{g}_wide"] = _choice_spec(rng, g + 4, 11 + (g % 15), wide=True)
        state = _state(rng, g + 11)
        cases.append(
            dict(
                name=f"gen{g}-multi-pinned",
                state=state,
                questions=mix,
                independent=bool((g // 2) % 2),
                max_state_tokens=32768 if g % 11 else 7,
                isolated=None if g % 3 else False,
                config="pinned",
            )
        )
        g += 1

    alt_questions = {
        "team": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": ["billing", "technical", "None of the above", "N/A"],
        },
        "sev": {
            "type": "score",
            "instructions": "How severe?",
            "criteria": ["none", "low", "high"],
        },
        "flag": {"type": "noul", "instructions": "Refund?", "criteria": {"true": "yes", "false": "no"}},
    }
    for i in range(14):
        cases.append(
            dict(
                name=f"alt-config-{i}",
                state=_state(rng, i),
                questions=alt_questions,
                independent=bool(i % 2),
                max_state_tokens=32768,
                isolated=None if i % 3 else True,
                config="alt",
            )
        )

    return cases


CASES = build_cases()


def _check_case(case, adapter, P, S1, tok, *, neutralize_none, isolated_levels, expected_temp_cfg):
    raw_questions = case["questions"]
    questions = tuple(_question(qid, spec) for qid, spec in raw_questions.items())
    request = ParsedRequest(
        model="decider-2b",
        state=copy.deepcopy(case["state"]),
        questions=questions,
        independent=case["independent"],
        max_state_tokens=case["max_state_tokens"],
        isolated=case["isolated"],
    )
    score_request, plan_state = adapter.plan(request)
    rqs, index, items = oracle_items(
        P,
        S1,
        tok,
        copy.deepcopy(case["state"]),
        raw_questions,
        independent=case["independent"],
        max_state_tokens=case["max_state_tokens"],
        isolated=case["isolated"],
        neutralize_none=neutralize_none,
        isolated_levels=isolated_levels,
    )
    assert plan_state.rqs == rqs, f"{case['name']}: rendered questions differ"
    assert plan_state.index == index, f"{case['name']}: plan index differs"
    assert len(score_request.rows) == len(items), (
        f"{case['name']}: {len(score_request.rows)} rows != {len(items)}"
    )
    expected_prefix = list(
        tok.encode("Context:\n" + S1.render_state(copy.deepcopy(case["state"])), add_special_tokens=False)
    )[: case["max_state_tokens"]]
    assert score_request.prefix_ids == expected_prefix, f"{case['name']}: prefix ids differ"
    assert score_request.state_tokens is not None and score_request.state_tokens_used == len(expected_prefix)

    letter = list(P.label_table(tok)[1])
    for i, (row, item) in enumerate(zip(score_request.rows, items)):
        assert row.prefix_ids is score_request.prefix_ids, f"{case['name']}: prefix not shared"
        assert row.suffix_ids == item["ids"][len(expected_prefix):], (
            f"{case['name']}: row {i} suffix ids differ"
        )
        assert row.ids == item["ids"], f"{case['name']}: row {i} ids differ"
        assert row.slots == item["slots"], f"{case['name']}: row {i} slots differ"
        assert len(row.slots) == len(item["nopts"])
        for j, nopts in enumerate(item["nopts"]):
            expected_candidates = letter[:nopts]
            assert row.candidate_ids[j] == expected_candidates, (
                f"{case['name']}: row {i} slot {j} candidate ids differ"
            )
        assert all(0 <= s < len(row.ids) for s in row.slots)

    full_rows = [row_sequence(score_request.prefix_ids, row) for row in score_request.rows]
    assert unique_tokens_for_rows(score_request.prefix_ids, score_request.rows) == unique_tokens(full_rows) == (
        S1.unique_tokens(items)
    ), f"{case['name']}: unique_tokens differs"

    from decider import temperature as TT

    types = S1.row_types(rqs, index)
    items_meta = [
        dict(types=ts, nopts=[item["nopts"]])
        for item, ts in zip(items, [[t] for t in types] if case["independent"] else [types])
    ]
    T, m = expected_temp_cfg
    if not m:
        expected_temps = [T] * len(types)
    else:
        per_item = TT.for_items(T, m, items_meta)
        expected_temps = [x for row in per_item for x in row]
    assert plan_state.temperatures == expected_temps, f"{case['name']}: temperatures differ"


class PromptEqualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from decider import prompt as P
            from decider import systemone as S1
            from decider import temperature as TT
        except Exception as exc:  # pragma: no cover - clean venv
            raise unittest.SkipTest(f"decider-ai is not importable: {exc}")
        if not tokenizers_available():
            raise unittest.SkipTest("tokenizers is not installed")
        if not transformers_available():
            raise unittest.SkipTest("transformers is not installed (AutoTokenizer oracle)")
        if not os.path.isdir(model_dir()):
            raise unittest.SkipTest(f"pinned decider model directory is missing: {model_dir()}")
        try:
            from transformers import AutoTokenizer

            cls.tok = AutoTokenizer.from_pretrained(model_dir(), local_files_only=True)
        except Exception as exc:
            raise unittest.SkipTest(f"cannot load pinned AutoTokenizer: {exc}")
        cls.P, cls.S1, cls.TT = P, S1, TT
        cls.adapter_pin = make_adapter()
        cfg_path = Path(model_dir()) / "decider_config.json"
        cls.cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        (cls.T_pin, cls.m_pin), _ = TT.from_config(cls.cfg)
        cls.tempdir = tempfile.mkdtemp(prefix="systemone_alt_")
        alt_cfg = {
            "temperature": 2.515,
            "temperature_by_type": {"choice": 2.465, "noul": 0.05, "score": 2.833},
            "neutralize_none": True,
            "isolated_levels": False,
            "layout": "plain",
            "max_options": 255,
            "max_state_tokens": 32768,
            "schema_first": False,
            "version": "2b-v11-alt-test",
        }
        alt_dir = make_temp_model_dir(Path(cls.tempdir), alt_cfg)
        from serve.systemone.adapters.decider import DeciderAdapter

        cls.adapter_alt = DeciderAdapter(str(alt_dir))
        cls.alt_cfg = alt_cfg
        (cls.T_alt, cls.m_alt), _ = TT.from_config(alt_cfg)

    @classmethod
    def tearDownClass(cls):
        tempdir = getattr(cls, "tempdir", None)
        if tempdir:
            shutil.rmtree(tempdir, ignore_errors=True)

    def test_prompt_ids_slots_equal_decider(self):
        self.assertGreaterEqual(len(CASES), 200, f"need >= 200 equality cases, have {len(CASES)}")
        self.assertEqual(
            self.adapter_pin.neutralize_none, bool(self.cfg.get("neutralize_none", True))
        )
        self.assertEqual(
            self.adapter_pin.isolated_levels, bool(self.cfg.get("isolated_levels", False))
        )
        self.assertEqual(self.adapter_pin.model_version, self.cfg.get("version"))
        caps_pin = self.adapter_pin.capabilities()
        desc_pin = self.adapter_pin.describe()
        self.assertEqual(caps_pin.get("model_version_label"), self.cfg.get("version"))
        self.assertEqual(desc_pin.get("model_version_label"), self.cfg.get("version"))
        pinned_cfg_sha = "bbe0f382362b23a5ab9115e23d01a1b0511bf334c9355092a3b4d2ea0ddb5e1d"
        self.assertEqual(caps_pin.get("config_sha256"), pinned_cfg_sha)
        self.assertEqual(desc_pin.get("config_sha256"), pinned_cfg_sha)
        self.assertEqual(
            caps_pin.get("tokenizer_sha256"),
            "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523",
        )
        self.assertEqual(desc_pin.get("tokenizer_sha256"), caps_pin.get("tokenizer_sha256"))
        self.assertIs(self.adapter_alt.neutralize_none, True)
        self.assertIs(self.adapter_alt.isolated_levels, False)

        checked = 0
        for case in CASES:
            with self.subTest(case=case["name"]):
                if case["config"] == "pinned":
                    _check_case(
                        case,
                        self.adapter_pin,
                        self.P,
                        self.S1,
                        self.tok,
                        neutralize_none=self.adapter_pin.neutralize_none,
                        isolated_levels=self.adapter_pin.isolated_levels,
                        expected_temp_cfg=(self.T_pin, self.m_pin),
                    )
                else:
                    _check_case(
                        case,
                        self.adapter_alt,
                        self.P,
                        self.S1,
                        self.tok,
                        neutralize_none=True,
                        isolated_levels=False,
                        expected_temp_cfg=(self.T_alt, self.m_alt),
                    )
            checked += 1
        self.assertEqual(checked, len(CASES))
        self.assertGreaterEqual(checked, 200)
