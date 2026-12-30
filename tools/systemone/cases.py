#!/usr/bin/env python3
"""Deterministic generator for /v1/systemone differential-test cases (v1).

The generated file is pure request objects (no test-only fields) accepted by decider-ai's
decider.systemone renderer:

    {"model": "decider-2b", "state": ..., "questions": {...}, "options": {...}}

Coverage (default 512 cases, seed 20261020):
  * text and JSON states (dicts, top-level lists, arrays >= 8 that trigger annotate_indices)
  * state lengths from ~32 tokens to ~16384 tokens (measured with the pinned Decider tokenizer)
  * choice 2..255 options: narrow (<= 10, the "(A) .. (J)" rendering) and wide (> 10, one label
    token per option up to 255)
  * score 2..10 levels, list and legend-map criteria, isolated (default) and isolated=false
  * noul with and without instructions, one/both true/false descriptions, and the legacy bool alias
  * 1..8 questions per request, independently scored rows, mixed types
  * unicode text, JSON keys/values, option names and question ids

Also emits the options/truncation fixture `cases-v1-options.jsonl` (independent:false
multi-question rows with several slots per row, mixed choice/score/noul, plus small
max_state_tokens truncation cases) and can regenerate `cases-v1-subset.json` from its seed.

The pinned tokenizer is mandatory: if it cannot be loaded the generator raises instead of
falling back to a word-count length estimate.

Usage:
    python tools/systemone/cases.py --out tests/fixtures/systemone/cases-v1.jsonl \
        --options-out tests/fixtures/systemone/cases-v1-options.jsonl \
        --subset-out tests/fixtures/systemone/cases-v1-subset.json
    python tools/systemone/cases.py --out /tmp/cases.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

SEED = 20261020
DEFAULT_COUNT = 512
OPTIONS_SEED = 20261021
OPTIONS_COUNT = 64
DEFAULT_SUBSET_COUNT = 128
DEFAULT_TOKENIZER = "/mnt/pny/Modelos/decider-2b-hf-7614a6c7/tokenizer.json"

WORDS = (
    "ticket customer refund invoice account payment charge duplicate delivery package "
    "billing technical support sales shipping return request urgent normal low high "
    "policy rule approval manager queue agent review note context record message "
    "order status product service issue resolve pending closed open review escalated "
    "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi"
).split()
UNICODE_WORDS = [
    "factura", "pedido", "reembolso", "envío", "ñandú", "café", "résumé", "über",
    "Москва", "запрос", "поддержка", "退款", "订单", "客服", "東京", "問題",
    "café", "naïve", "São Paulo", "Αθήνα", "مرحبا", "שלום", "🚀", "✅", "⚠️",
    "日本語", "한국어", "português", "español",
]


def load_tokenizer(path: str):
    """Load the pinned tokenizer; fail loudly if it is missing or unreadable."""
    if not path:
        raise FileNotFoundError("pinned Decider tokenizer path is required (--tokenizer-json)")
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"pinned Decider tokenizer not found: {p}")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(p))
    # sanity check: encode works and returns ids
    ids = tok.encode("hello", add_special_tokens=False).ids
    if not ids:
        raise RuntimeError(f"pinned Decider tokenizer returned no ids for sanity text: {p}")
    return tok


def token_len(tok, text: str) -> int:
    return len(tok.encode(text, add_special_tokens=False).ids)


def make_words(rng: random.Random, n: int, unicode_ratio: float = 0.0) -> list[str]:
    out = []
    for _ in range(n):
        if unicode_ratio and rng.random() < unicode_ratio:
            out.append(rng.choice(UNICODE_WORDS))
        else:
            out.append(rng.choice(WORDS))
    return out


def _render_words(words: list[str], n: int) -> str:
    chunk = words[:n]
    out = []
    for i, w in enumerate(chunk):
        out.append(w)
        if i == n - 1:
            break
        if (i + 1) % 11 == 0:
            out.append("\n")
        elif (i + 1) % 5 == 0:
            out.append(". ")
        else:
            out.append(" ")
    return "".join(out).strip()


def make_approx_text(rng: random.Random, target_tokens: int, unicode_ratio: float = 0.0) -> str:
    """Short option/level description text with deterministic word-count sizing (not token-targeted)."""
    target_tokens = max(4, int(target_tokens))
    nwords = max(16, int(target_tokens * 2.0))
    words = make_words(rng, nwords, unicode_ratio)
    n = max(4, int(target_tokens * 0.75))
    return _render_words(words, min(n, nwords))


def make_text(rng: random.Random, target_tokens: int, tok, unicode_ratio: float = 0.0) -> str:
    """Deterministic prose whose tokenization length is close to target_tokens (tokenizer required)."""
    if tok is None:
        raise ValueError("make_text requires the pinned tokenizer")
    target_tokens = max(4, int(target_tokens))
    # Generate enough words, then binary-search the word prefix.
    nwords = max(16, int(target_tokens * 2.0))
    words = make_words(rng, nwords, unicode_ratio)

    def render(n: int) -> str:
        return _render_words(words, n)

    lo, hi = 1, nwords
    while lo < hi:
        mid = (lo + hi) // 2
        if token_len(tok, render(mid)) < target_tokens:
            lo = mid + 1
        else:
            hi = mid
    # trim a little if the final word overshoots by a lot (common with unicode multi-byte tokens)
    while lo > 4 and token_len(tok, render(lo - 1)) >= target_tokens * 0.97:
        lo -= 1
    return render(lo)


def make_json_state(rng: random.Random, target_tokens: int, tok, unicode_ratio: float = 0.15,
                    array_len: int | None = None) -> dict:
    if tok is None:
        raise ValueError("make_json_state requires the pinned tokenizer")
    """A JSON state with nested objects and arrays (>= 8 when requested/needed for index annotation)."""
    n_arr = array_len if array_len is not None else rng.choice([0, 3, 7, 8, 9, 10, 12, 16])
    # reserve some tokens for the structural keys/values; the long note carries the target length
    overhead = 40 + n_arr * 14
    note_tokens = max(12, target_tokens - overhead)
    note = make_text(rng, note_tokens, tok, unicode_ratio=unicode_ratio)
    rows = []
    for i in range(n_arr):
        row = {
            "id": i,
            "kind": rng.choice(["refund", "charge", "delivery", "question", "escalation"]),
            "amount": round(rng.uniform(5, 950), 2),
            "open": bool(rng.random() < 0.5),
        }
        if i == 0 and unicode_ratio:
            row["etiqueta"] = rng.choice(UNICODE_WORDS)
        rows.append(row)
    state = {
        "ticket": {
            "subject": make_text(rng, max(4, min(16, target_tokens // 12)), tok, unicode_ratio),
            "note": note,
            "tags": [rng.choice(WORDS) for _ in range(rng.choice([3, 7, 8, 9, 12]))],
        },
        "rows": rows,
        "meta": {"source": "cases-v1", "unicode": bool(unicode_ratio), "priority": rng.randint(0, 5)},
    }
    if unicode_ratio:
        state["备注"] = rng.choice(UNICODE_WORDS) + " " + rng.choice(UNICODE_WORDS)
    return state


def make_option_name(rng: random.Random, i: int, unicode: bool = False) -> str:
    if unicode and rng.random() < 0.35:
        return f"{rng.choice(UNICODE_WORDS)}_{i}"
    return rng.choice([
        f"option_{i}", f"label-{i}", f"team {i}", f"queue.{i}", f"dpto_{i}",
    ])


def make_choice_spec(rng: random.Random, n_options: int, unicode: bool = False,
                     described: bool | None = None, instructions=None) -> dict:
    if instructions is None:
        instructions = rng.choice([
            "Which option fits the context?",
            "Select the best category for this request.",
            "Which department should handle it?",
            "Clasifica la solicitud según el criterio adecuado.",
        ])
        if unicode and rng.random() < 0.5:
            instructions = rng.choice([
                "¿Cuál es la categoría correcta? 请选择正确选项。",
                "Оберіть найкращий варіант для цього контексту.",
                "どの選択肢が文脈に最も適していますか？",
            ])
    names = []
    used = set()
    i = 0
    while len(names) < n_options:
        if n_options == 255 and len(names) >= 250:
            # fixed tail for the 255-option case, still unique
            nm = f"tail_{i}"
        else:
            nm = make_option_name(rng, len(names), unicode)
        i += 1
        if nm in used:
            continue
        used.add(nm)
        names.append(nm)
    if described is None:
        described = rng.random() < 0.55
    if rng.random() < 0.15 and n_options <= 20:
        # list criteria form: bare option names
        crit = names
        # add an abstain-like option sometimes, still within the list
    elif described:
        crit = {}
        for j, nm in enumerate(names):
            if rng.random() < 0.45:
                crit[nm] = None
            else:
                choice = rng.random()
                if choice < 0.65:
                    desc = make_approx_text(rng, rng.randint(3, 10), unicode_ratio=0.1)
                elif choice < 0.85:
                    desc = {"what": make_approx_text(rng, rng.randint(2, 6)), "not_for": "the other options"}
                else:
                    desc = [make_approx_text(rng, rng.randint(1, 3)) for _ in range(rng.randint(1, 3))]
                crit[nm] = desc
        if rng.random() < 0.18 and n_options >= 3:
            crit[names[-1]] = None
        if rng.random() < 0.10 and n_options >= 4:
            # abstain-style option name for neutralize_none coverage (config says false, so kept verbatim)
            crit[list(crit)[-1]] = "none of the above"
    else:
        crit = names
    spec = {"type": "choice", "instructions": instructions, "criteria": crit}
    return spec


def make_score_spec(rng: random.Random, n_levels: int, unicode: bool = False,
                    isolated: bool | None = None, as_map: bool | None = None) -> dict:
    if rng.random() < 0.5:
        instructions = rng.choice([
            "How urgent is this request?",
            "Rate the severity of the issue.",
            "How confident are you that the user is upset?",
            "¿Qué tan grave es el problema?",
        ])
        if unicode:
            instructions = "Оцените срочность запроса."
    else:
        instructions = "Rate the level."
    levels = []
    for i in range(n_levels):
        if unicode and rng.random() < 0.25:
            base = f"{i}: {rng.choice(UNICODE_WORDS)} — nivel {i}"
        else:
            base = f"level {i}: {make_approx_text(rng, rng.randint(2, 7))}"
        # Sometimes carry a "k: text" prefix: strip_level_number removes it for isolated rows.
        if rng.random() < 0.25:
            levels.append(base)
        else:
            levels.append(base.split(": ", 1)[1] if ": " in base else base)
    if as_map is None:
        as_map = rng.random() < 0.35
    if as_map:
        keys = [str(i) for i in range(n_levels)]
        rng.shuffle(keys)
        crit = {k: levels[int(k)] for k in keys}
    else:
        crit = levels
    spec = {"type": "score", "instructions": instructions, "criteria": crit}
    if isolated is not None:
        spec["isolated"] = isolated
    return spec


def make_noul_spec(rng: random.Random, unicode: bool = False, mode: str = "auto") -> dict:
    if mode == "auto":
        mode = rng.choice(["plain", "plain", "criteria_both", "criteria_true", "criteria_false",
                           "no_instr_true", "no_instr_false", "no_instr_both", "bool_alias"])
    if mode == "bool_alias":
        return {"type": "bool", "instructions": "Does this need human review?",
                "criteria": {"true": "needs a human", "false": "routine"}}
    if mode.startswith("no_instr"):
        if mode == "no_instr_true":
            crit = {"true": make_approx_text(rng, rng.randint(3, 10))}
        elif mode == "no_instr_false":
            crit = {"false": make_approx_text(rng, rng.randint(3, 10))}
        else:
            crit = {"true": make_approx_text(rng, rng.randint(3, 8)),
                    "false": make_approx_text(rng, rng.randint(3, 8))}
        spec = {"type": "noul", "criteria": crit}
        if rng.random() < 0.25:
            spec["instructions"] = None
        return spec
    instructions = rng.choice([
        "Does the user ask for a refund?",
        "Is human review required?",
        "Does this message contain a complaint?",
        "¿El usuario solicita un reembolso?",
    ])
    if unicode and rng.random() < 0.4:
        instructions = rng.choice([
            "用户是否在申请退款？", "Нужен ли ответ человека?", "¿Pide el cliente una devolución?",
        ])
    spec = {"type": "noul", "instructions": instructions}
    if mode == "criteria_both":
        spec["criteria"] = {"true": make_approx_text(rng, rng.randint(3, 8)),
                            "false": make_approx_text(rng, rng.randint(3, 8))}
    elif mode == "criteria_true":
        spec["criteria"] = {"true": make_approx_text(rng, rng.randint(3, 8))}
    elif mode == "criteria_false":
        spec["criteria"] = {"false": make_approx_text(rng, rng.randint(3, 8))}
    else:
        spec["criteria"] = None
    return spec


def make_request(state, questions: dict, model: str = "decider-2b") -> dict:
    return {
        "model": model,
        "state": state,
        "questions": questions,
        "options": {"independent": True, "abstain_below": 0.0, "max_state_tokens": 32768},
    }


def generate_cases(seed: int = SEED, count: int = DEFAULT_COUNT, tokenizer_path: str | None = DEFAULT_TOKENIZER):
    """-> list of (request, tags).  Deterministic for a fixed seed/count/tokenizer."""
    rng = random.Random(seed)
    tok = load_tokenizer(tokenizer_path)
    cases: list[tuple[dict, list[str]]] = []

    def add(req, tags):
        cases.append((req, sorted(set(tags))))

    # ---- 1. narrow choice, 2..10 options (176) -------------------------------------------------
    length_cycle = [32, 48, 64, 96, 128, 160, 192, 256, 320, 384, 512]
    for i in range(176):
        unicode = i % 9 == 0
        target = length_cycle[i % len(length_cycle)]
        if i % 17 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.2 if unicode else 0.0,
                                    array_len=rng.choice([3, 7, 8, 10, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.25 if unicode else 0.0)
            st_tag = "state:text"
        n_opts = rng.choice([2, 3, 4, 5, 6, 7, 8, 9, 10])
        q = make_choice_spec(rng, n_opts, unicode=unicode)
        req = make_request(state, {f"q{i}": q})
        tags = ["group:narrow", st_tag, f"opts:{n_opts}"] + (["unicode"] if unicode else [])
        add(req, tags)

    # ---- 2. wide choice, 11..255 options (64) --------------------------------------------------
    wide_sizes = [11, 12, 13, 16, 20, 24, 26, 27, 30, 40, 50, 64, 75, 100, 127, 128, 160, 200, 255]
    for i in range(64):
        n_opts = wide_sizes[i % len(wide_sizes)]
        if i in (0, 1, 17, 18, 36, 37, 55, 56):
            # make sure boundary sizes are present more than once
            n_opts = [11, 12, 26, 27, 128, 255][i % 6]
        unicode = i % 11 == 0
        target = rng.choice([32, 64, 128, 256])
        if i % 5 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.15 if unicode else 0.0,
                                    array_len=rng.choice([8, 9, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.2 if unicode else 0.0)
            st_tag = "state:text"
        q = make_choice_spec(rng, n_opts, unicode=unicode, described=(i % 3 != 0))
        req = make_request(state, {f"wide_{i}": q})
        tags = ["group:wide", st_tag, f"opts:{n_opts}"] + (["unicode"] if unicode else [])
        if n_opts == 255:
            tags.append("opts:255")
        add(req, tags)

    # ---- 3. score, 2..10 levels (72) -----------------------------------------------------------
    for i in range(72):
        n_levels = [2, 3, 4, 5, 6, 7, 8, 9, 10][i % 9]
        unicode = i % 8 == 0
        target = rng.choice([32, 48, 64, 96, 128, 160, 192, 256])
        if i % 6 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.15)
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.2 if unicode else 0.0)
            st_tag = "state:text"
        iso = False if i % 5 == 0 else None  # default isolated from config on the rest
        q = make_score_spec(rng, n_levels, unicode=unicode, isolated=iso,
                            as_map=(i % 3 == 0))
        req = make_request(state, {f"score_{i}": q})
        tags = ["group:score", st_tag, f"levels:{n_levels}"] + (["unicode"] if unicode else [])
        if iso is False:
            tags.append("isolated_false")
        add(req, tags)

    # ---- 4. noul with/without instructions (72) ------------------------------------------------
    noul_modes = ["plain", "criteria_both", "criteria_true", "criteria_false",
                  "no_instr_true", "no_instr_false", "no_instr_both", "bool_alias"]
    for i in range(72):
        mode = noul_modes[i % len(noul_modes)]
        if i >= len(noul_modes):
            mode = "plain" if i % 3 else noul_modes[i % len(noul_modes)]
        unicode = i % 7 == 0
        target = rng.choice([32, 64, 128, 256, 512])
        if i % 5 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.2 if unicode else 0.0,
                                    array_len=rng.choice([7, 8, 9, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.2 if unicode else 0.0)
            st_tag = "state:text"
        q = make_noul_spec(rng, unicode=unicode, mode=mode)
        req = make_request(state, {f"noul_{i}": q})
        tags = ["group:noul", st_tag, f"noul:{mode}"] + (["unicode"] if unicode else [])
        add(req, tags)

    # ---- 5. multi-question requests, 2..8 questions (40) --------------------------------------
    for i in range(40):
        nq = [2, 3, 4, 5, 6, 7, 8][i % 7]
        unicode = i % 6 == 0
        target = rng.choice([32, 48, 64, 96, 128])
        if i % 4 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.15,
                                    array_len=rng.choice([8, 9, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.15 if unicode else 0.0)
            st_tag = "state:text"
        questions = {}
        for k in range(nq):
            kind = (i + k) % 3
            qid = f"q{k}" if k else "department"
            if unicode and k == nq - 1:
                qid = f"ü_{k}"
            if kind == 0:
                n_opts = rng.choice([2, 3, 5, 11, 24]) if i % 5 == 0 else rng.choice([2, 3, 4, 6])
                q = make_choice_spec(rng, n_opts, unicode=unicode)
            elif kind == 1:
                q = make_score_spec(rng, rng.choice([2, 2, 3, 4, 5]), unicode=unicode)
            else:
                q = make_noul_spec(rng, unicode=unicode, mode="auto")
            questions[qid] = q
        req = make_request(state, questions)
        tags = ["group:multi", st_tag, f"questions:{nq}"] + (["unicode"] if unicode else [])
        add(req, tags)

    # ---- 6. JSON state focused, arrays >= 8 (40) -----------------------------------------------
    for i in range(40):
        arr_len = [8, 9, 10, 12, 16, 24, 32][i % 7]
        target = rng.choice([64, 96, 128, 192, 256, 384, 512])
        state = make_json_state(rng, target, tok, unicode_ratio=0.25 if i % 5 == 0 else 0.1,
                                array_len=arr_len)
        if i % 9 == 0:
            # top-level list state (render_state annotates >= 8 scalars/objects)
            state = [{"_index": False, "id": j, "label": rng.choice(WORDS)} for j in range(arr_len)]
        elif i % 11 == 0:
            state = list(range(8 + (i % 5)))  # scalar list >= 8 -> {"_index": i, "value": i}
        unicode = i % 5 == 0
        if i % 3 == 0:
            qs = {f"j{i}": make_choice_spec(rng, rng.choice([2, 4, 11]), unicode=unicode)}
        elif i % 3 == 1:
            qs = {f"j{i}": make_score_spec(rng, rng.choice([2, 3, 4]), unicode=unicode)}
        else:
            qs = {f"j{i}": make_noul_spec(rng, unicode=unicode, mode="auto")}
        req = make_request(state, qs)
        tags = ["group:json", "state:json", f"array:{arr_len}"] + (["unicode"] if unicode else [])
        if isinstance(state, list):
            tags.append("state:list")
        add(req, tags)

    # ---- 7. unicode focused (20) --------------------------------------------------------------
    unicode_phrases = [
        "El cliente escribió: «Necesito un reembolso por el pedido nº 12345». café €19,99",
        "Пользователь просит вернуть деньги за заказ №42. Срочно!",
        "用户说：订单重复扣款了，请尽快退款。加急处理。",
        "お客様からの問い合わせ：返品と返金をお願いします。",
        "한국어 고객 문의: 중복 결제 환불 요청입니다.",
        "طلب العميل استرداد المبلغ بسبب خصم مكرر.",
        "הלקוח מבקש החזר כספי על חיוב כפול.",
        "Emoji: 🚀✅⚠️📦💳 — só um teste de largura variável com émojis.",
        "Lorem ipsum — ¿qué? — «guillemets» — naïve façade — ÆØÅ — こんにちは",
        "mixed Ελληνικά, Русский, 中文, العربية, עברית, 한국어, 日本語, emoji 🎯",
    ]
    for i in range(20):
        base = unicode_phrases[i % len(unicode_phrases)]
        target = [32, 64, 128, 256][i % 4]
        # pad with unicode-heavy deterministic words to the requested approximate length
        pad = make_text(rng, max(8, target - token_len(tok, base)), tok, unicode_ratio=0.7)
        state = base + "\n" + pad
        if i % 4 == 0:
            state = {"estado": base, "datos": [{"_index": j, "valor": rng.choice(UNICODE_WORDS)}
                                               for j in range(8 + i % 4)], "nota": pad}
            st_tag = "state:json"
        else:
            st_tag = "state:text"
        kind = i % 4
        if kind == 0:
            qs = {"pregunta": make_choice_spec(rng, 4, unicode=True)}
        elif kind == 1:
            qs = {"puntaje": make_score_spec(rng, 5, unicode=True)}
        elif kind == 2:
            qs = {"¿reembolso?": make_noul_spec(rng, unicode=True, mode="auto")}
        else:
            qs = {"q1": make_choice_spec(rng, 11, unicode=True),
                  "q2": make_noul_spec(rng, unicode=True, mode="plain"),
                  "q3": make_score_spec(rng, 3, unicode=True)}
        req = make_request(state, qs)
        add(req, ["group:unicode", st_tag, "unicode"])

    # ---- 8. long states, ~1024..16384 tokens (28) ---------------------------------------------
    long_targets = [16384, 16384, 8192, 8192, 4096, 4096, 4096, 4096]
    long_targets += [2048] * 6 + [1024] * 14
    for i, target in enumerate(long_targets):
        is_json = (i in (1, 3, 5, 7)) or (i >= 8 and i % 2 == 1)
        unicode = i % 6 == 0
        if is_json:
            state = make_json_state(rng, target, tok, unicode_ratio=0.05 if unicode else 0.0,
                                    array_len=rng.choice([8, 12, 16]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.05 if unicode else 0.0)
            st_tag = "state:text"
        # One row per long state: independent=True otherwise duplicates the state per row, and
        # isolated score levels would duplicate it once per level.  Use listwise score only on 2048s.
        qs = {}
        if target >= 4096:
            if i % 2 == 0:
                q = make_choice_spec(rng, rng.choice([2, 4, 11]), unicode=unicode)
            else:
                q = make_noul_spec(rng, unicode=unicode, mode="auto")
            qs["long_0"] = q
        elif target == 2048:
            if i % 4 == 0:
                qs["long_0"] = make_choice_spec(rng, rng.choice([2, 4, 11]), unicode=unicode)
            elif i % 4 == 1:
                qs["long_0"] = make_score_spec(rng, rng.choice([2, 3]), unicode=unicode, isolated=False)
            elif i % 4 == 2:
                qs["long_0"] = make_noul_spec(rng, unicode=unicode, mode="auto")
            else:
                qs["long_0"] = make_choice_spec(rng, rng.choice([3, 7, 20]), unicode=unicode)
        else:
            if i % 3 == 0:
                qs["long_0"] = make_choice_spec(rng, rng.choice([2, 4, 11]), unicode=unicode)
            elif i % 3 == 1:
                qs["long_0"] = make_noul_spec(rng, unicode=unicode, mode="auto")
            else:
                qs["long_0"] = make_score_spec(rng, rng.choice([2, 3]), unicode=unicode, isolated=False)
        req = make_request(state, qs)
        add(req, ["group:long", st_tag, f"target_tokens:{target}"] + (["unicode"] if unicode else []))

    # pad / trim to the exact requested count using deterministic short cases
    while len(cases) < count:
        i = len(cases)
        target = [32, 48, 64, 96, 128][i % 5]
        state = make_text(rng, target, tok) if i % 3 else make_json_state(rng, target, tok, array_len=8)
        kind = i % 4
        if kind == 0:
            q = make_choice_spec(rng, rng.choice([2, 5, 10, 12]), unicode=(i % 11 == 0))
        elif kind == 1:
            q = make_score_spec(rng, rng.choice([2, 4, 7, 10]), unicode=(i % 11 == 0))
        elif kind == 2:
            q = make_noul_spec(rng, unicode=(i % 11 == 0), mode="auto")
        else:
            q = make_choice_spec(rng, rng.choice([3, 8]), unicode=(i % 11 == 0))
        add(make_request(state, {f"extra_{i}": q}), ["group:extra"])
    return cases[:count]


def generate_options_cases(seed: int = OPTIONS_SEED, count: int = OPTIONS_COUNT,
                           tokenizer_path: str = DEFAULT_TOKENIZER):
    """Options/truncation fixture: independent:false multi-slot rows and max_state_tokens truncation."""
    tok = load_tokenizer(tokenizer_path)
    rng = random.Random(seed)
    cases: list[tuple[dict, list[str]]] = []

    def add(req, tags):
        cases.append((req, sorted(set(tags))))

    # 40 independent:false mixed multi-question rows (one prompt row, several slots)
    for i in range(40):
        unicode = i % 6 == 0
        target = [32, 64, 96, 128, 192, 256][i % 6]
        if i % 4 == 0:
            state = make_json_state(rng, target, tok, unicode_ratio=0.2 if unicode else 0.1,
                                    array_len=rng.choice([8, 9, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.25 if unicode else 0.0)
            st_tag = "state:text"
        nq = [2, 3, 4, 5, 6, 7, 8][i % 7]
        qs = {}
        for k in range(nq):
            kind = (i + k) % 3
            qid = f"q{k}" if k else "department"
            if kind == 0:
                nopt = rng.choice([2, 3, 4, 5, 11]) if i % 5 == 0 else rng.choice([2, 3, 4, 6])
                q = make_choice_spec(rng, nopt, unicode=unicode)
            elif kind == 1:
                q = make_score_spec(rng, rng.choice([2, 3, 4, 5, 8, 10]) if i % 4 == 0 else rng.choice([2, 3, 4, 5]),
                                    unicode=unicode)
            else:
                q = make_noul_spec(rng, unicode=unicode, mode="auto")
            qs[qid] = q
        req = make_request(state, qs)
        req["options"] = {"independent": False, "abstain_below": 0.0, "max_state_tokens": 32768}
        add(req, ["group:independent_false", st_tag, f"questions:{nq}", "multi_slot",
                  "mixed_types"] + (["unicode"] if unicode else []))

    # 8 small max_state_tokens truncation cases (64/128/256/512)
    trunc = [(64, "text", True), (64, "json", False), (128, "text", False), (256, "json", True),
             (512, "text", True), (512, "json", False), (64, "text", False), (512, "text", False)]
    for j, (mst, stkind, indep) in enumerate(trunc):
        target = max(mst * 4, 600) if mst >= 128 else 500
        unicode = j % 3 == 0
        if stkind == "json":
            state = make_json_state(rng, target, tok, unicode_ratio=0.15, array_len=rng.choice([8, 12]))
            st_tag = "state:json"
        else:
            state = make_text(rng, target, tok, unicode_ratio=0.1 if unicode else 0.0)
            st_tag = "state:text"
        nq = rng.choice([1, 2, 3])
        qs = {}
        for k in range(nq):
            kind = (j + k) % 3
            if kind == 0:
                qs[f"t{k}"] = make_choice_spec(rng, rng.choice([2, 4, 11]), unicode=unicode)
            elif kind == 1:
                qs[f"t{k}"] = make_score_spec(rng, rng.choice([2, 3, 5]), unicode=unicode)
            else:
                qs[f"t{k}"] = make_noul_spec(rng, unicode=unicode, mode="auto")
        req = make_request(state, qs)
        req["options"] = {"independent": indep, "abstain_below": 0.0, "max_state_tokens": mst}
        add(req, ["group:truncation", st_tag, f"max_state_tokens:{mst}",
                  "multi_slot" if indep is False else "independent_true"])

    # 8 independent:false wide/unicode multi-slot cases (11..255 options)
    for j, nopt in enumerate([11, 26, 27, 64, 128, 255, 12, 20]):
        unicode = j % 3 == 0
        state = make_text(rng, rng.choice([32, 48, 64]), tok, unicode_ratio=0.3 if unicode else 0.0)
        qs = {"wide": make_choice_spec(rng, nopt, unicode=unicode),
              "score": make_score_spec(rng, rng.choice([2, 4, 10]), unicode=unicode),
              "flag": make_noul_spec(rng, unicode=unicode, mode="auto")}
        req = make_request(state, qs)
        req["options"] = {"independent": False, "abstain_below": 0.0, "max_state_tokens": 32768}
        add(req, ["group:independent_false", "state:text", "multi_slot",
                  f"opts:{nopt}"] + (["unicode"] if unicode else []))

    # 8 independent:false mixed noul-mode / score / choice rows
    modes = ["no_instr_true", "no_instr_false", "no_instr_both", "bool_alias",
             "plain", "criteria_both", "criteria_true", "criteria_false"]
    for j, mode in enumerate(modes):
        if j % 2:
            state = make_json_state(rng, rng.choice([48, 64, 96]), tok, array_len=8, unicode_ratio=0.1)
            st_tag = "state:json"
        else:
            state = make_text(rng, rng.choice([32, 48, 64]), tok)
            st_tag = "state:text"
        qs = {"n": make_noul_spec(rng, mode=mode),
              "s": make_score_spec(rng, rng.choice([2, 3, 5])),
              "c": make_choice_spec(rng, rng.choice([2, 3, 10, 11]))}
        req = make_request(state, qs)
        req["options"] = {"independent": False, "abstain_below": 0.0, "max_state_tokens": 32768}
        add(req, ["group:independent_false", st_tag, "multi_slot", f"noul:{mode}"])

    while len(cases) < count:
        j = len(cases)
        state = make_text(rng, 48, tok)
        qs = {"a": make_choice_spec(rng, 3), "b": make_score_spec(rng, 3), "c": make_noul_spec(rng)}
        req = make_request(state, qs)
        req["options"] = {"independent": False, "abstain_below": 0.0, "max_state_tokens": 32768}
        add(req, ["group:independent_false", "state:text", "multi_slot"])
    return cases[:count]


_SUBSET_DESCRIPTION = (
    "128-case differential subset of cases-v1.jsonl covering all question types, wide 11..255, "
    "score 2..10 levels + isolated=false, all noul modes, multi 2..8, JSON arrays >= 8, "
    "top-level lists, unicode, and state lengths 32..~16K tokens."
)
_SUBSET_LONG_PICKS = [(16384, "state:text"), (8192, "state:json"), (4096, "state:json"),
                      (2048, "state:text"), (1024, "state:text"), (1024, "state:json")]
_SUBSET_FEATURE_TAGS = [
    "opts:255", "opts:128", "opts:11", "opts:26", "opts:27", "opts:2", "opts:10",
    "levels:2", "levels:3", "levels:4", "levels:5", "levels:6", "levels:7", "levels:8",
    "levels:9", "levels:10", "isolated_false",
    "noul:plain", "noul:criteria_both", "noul:criteria_true", "noul:criteria_false",
    "noul:no_instr_true", "noul:no_instr_false", "noul:no_instr_both", "noul:bool_alias",
    "questions:2", "questions:3", "questions:4", "questions:5", "questions:6",
    "questions:7", "questions:8",
    "array:8", "array:9", "array:10", "array:12", "array:16", "array:24", "array:32",
    "state:list", "group:unicode", "state:json", "state:text",
]
_SUBSET_GROUP_QUOTAS = {"group:narrow": 32, "group:wide": 22, "group:score": 16,
                        "group:noul": 15, "group:multi": 12, "group:json": 10,
                        "group:unicode": 5, "group:long": 6}


def _case_prompt_tokens(req: dict, tok_hf) -> int:
    """Sum of independent prompt row token counts, exactly as ref_decider/decider builds them."""
    from decider.systemone import render_question, render_state, plan_rows
    from decider.prompt import build, MAX_OPTIONS
    from decider.infer import Example, Q, _NoShuffle
    ctx = render_state(req["state"])
    rqs = {k: render_question(v) for k, v in req["questions"].items()}
    flat, _index = plan_rows(rqs, True)
    total = 0
    for r in flat:
        it = build(Example(ctx, [Q(r["question"], r["options"], 0)]), tok_hf, _NoShuffle(),
                   max_options=MAX_OPTIONS, max_ctx_tokens=32768, layout="state_first")
        total += len(it["ids"])
    return total


def select_subset(cases_with_tags, tokenizer_path: str = DEFAULT_TOKENIZER,
                  count: int = DEFAULT_SUBSET_COUNT):
    """Deterministic (seed 20261020) 128-case subset selection; regenerates cases-v1-subset.json."""
    from transformers import AutoTokenizer
    tok_hf = AutoTokenizer.from_pretrained(str(Path(tokenizer_path).parent))
    meta = []
    for i, (req, tags) in enumerate(cases_with_tags):
        meta.append({"i": i, "tags": list(tags), "tokens": _case_prompt_tokens(req, tok_hf)})
    sel = set()

    def pick(pred):
        cand = [m for m in meta if m["i"] not in sel and pred(m)]
        if not cand:
            return None
        cand.sort(key=lambda m: (m["tokens"], m["i"]))
        sel.add(cand[0]["i"])
        return cand[0]["i"]

    for tgt, st in _SUBSET_LONG_PICKS:
        pick(lambda m, t=tgt, s=st: f"target_tokens:{t}" in m["tags"] and s in m["tags"])
    for tag in _SUBSET_FEATURE_TAGS:
        pick(lambda m, t=tag: t in m["tags"])
    for g, q in _SUBSET_GROUP_QUOTAS.items():
        have = [m for m in meta if m["i"] in sel and g in m["tags"]]
        need = max(0, q - len(have))
        cand = [m for m in meta if m["i"] not in sel and g in m["tags"]]
        cand.sort(key=lambda m: (m["tokens"], m["i"]))
        for m in cand[:need]:
            sel.add(m["i"])
    while len(sel) < count:
        pick(lambda m: True)
    idxs = sorted(sel)
    assert len(idxs) == count, (len(idxs), count)
    return {
        "description": _SUBSET_DESCRIPTION,
        "source": "cases-v1.jsonl",
        "seed": SEED,
        "count": len(idxs),
        "indices": idxs,
    }


def write_jsonl(path: str | Path, cases):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for req, _tags in cases:
            f.write(json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default="tests/fixtures/systemone/cases-v1.jsonl")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--count", type=int, default=DEFAULT_COUNT)
    ap.add_argument("--tokenizer-json", default=DEFAULT_TOKENIZER)
    ap.add_argument("--options-out", default="", help="write cases-v1-options.jsonl to this path")
    ap.add_argument("--options-seed", type=int, default=OPTIONS_SEED)
    ap.add_argument("--options-count", type=int, default=OPTIONS_COUNT)
    ap.add_argument("--subset-out", default="", help="regenerate the cases-v1-subset.json fixture")
    ap.add_argument("--subset-count", type=int, default=DEFAULT_SUBSET_COUNT)
    ap.add_argument("--subset-indices", default="", help="also write a JSONL of the selected line indices")
    ap.add_argument("--tags-out", default="", help="optional JSON file with per-case tags (not part of the fixture)")
    a = ap.parse_args(argv)
    cases = generate_cases(a.seed, a.count, a.tokenizer_json)
    write_jsonl(a.out, cases)
    if a.tags_out:
        Path(a.tags_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.tags_out).write_text(json.dumps([t for _, t in cases], ensure_ascii=False, indent=1), encoding="utf-8")
    if a.options_out:
        opt_cases = generate_options_cases(a.options_seed, a.options_count, a.tokenizer_json)
        write_jsonl(a.options_out, opt_cases)
        print(f"wrote {len(opt_cases)} options cases to {a.options_out} ({Path(a.options_out).stat().st_size} bytes)")
    if a.subset_out:
        subset_obj = select_subset(cases, a.tokenizer_json, a.subset_count)
        Path(a.subset_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.subset_out).write_text(json.dumps(subset_obj, indent=1) + "\n", encoding="utf-8")
        print(f"wrote subset {subset_obj['count']} indices to {a.subset_out}")
    if a.subset_indices:
        idxs = [int(x) for x in a.subset_indices.split(",") if x.strip() != ""]
        subset = [cases[j][0] for j in idxs]
        out_p = Path(a.out).with_name(Path(a.out).stem + "-subset.jsonl")
        write_jsonl(out_p, [(r, []) for r in subset])
        print(f"wrote {len(cases)} cases to {a.out}; subset {len(subset)} cases to {out_p}")
    else:
        print(f"wrote {len(cases)} cases to {a.out}")
    # report size and state token coverage
    size = Path(a.out).stat().st_size
    print(f"bytes={size}")
    counts = {}
    for _, tags in cases:
        for t in tags:
            if t.startswith("group:") or t.startswith("state:") or t == "unicode":
                counts[t] = counts.get(t, 0) + 1
    print("tags:", json.dumps(counts, sort_keys=True))


if __name__ == "__main__":
    main()
