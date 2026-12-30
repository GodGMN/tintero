"""Exact pure-Python port of decider-ai's plain state-first System One path.

Reference: Mapika/decider-ai @ 91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc
(``decider/prompt.py`` plain layout, ``decider/systemone.py``,
``decider/temperature.py``, and the relevant slice of ``decider/infer.py``).

The port intentionally has no runtime dependency on ``decider-ai`` or torch:
only the pinned ``tokenizer.json`` (via the ``tokenizers`` library, imported
lazily so tests can inject a tiny tokenizer) and ``decider_config.json`` are
read.  Tests compare the token ids, slots and readout against the official
package.

State truncation behaviour (matches decider-ai): the request state is
rendered (text as-is, JSON via ``annotate_indices`` + ``json.dumps``), the
combined string ``"Context:\\n" + state`` is encoded once, then truncated to
``max_state_tokens`` (the request option, defaulting to 32768 exactly as
decider-ai; ``decider_config.json``'s ``max_state_tokens`` is ignored because
decider-ai ignores it).  Truncation is never silent: the API reports
``x_tintero.state_tokens`` (before truncation), ``x_tintero.state_tokens_used``
and ``x_tintero.state_truncated`` on every response.  The hard row context
limit comes from the backend's ``describe()["max_context"]`` rather than the
tokenizer's ``model_max_length``; the API rejects a row longer than that with
``state_too_long`` (413).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any

from ..adapter import DecisionAdapter
from ..errors import InvalidRequest, ModelConfigError, UnsupportedCapability
from ..limits import (
    check_question_count,
    check_row_count,
    check_state_bytes,
    limits_to_dict,
    normalize_limits,
)
from ..tokens import unique_tokens_for_rows
from ..types import Answers, Limits, ParsedRequest, Question, ScoreRequest, ScoreRow

# ---- constants from decider.prompt / decider.systemone ----------------------
LETTERS = "ABCDEFGHIJ"
NARROW = len(LETTERS)
MAX_OPTIONS = 255
MAX_LEVELS = 10
# Upper bound on cached option-text encodings (request-supplied text).
OPT_CACHE_MAX = 4096
ANNOTATE_MIN = 8
NEUTRAL_NONE = "not listed here"
NOUL_WITHOUT_INSTRUCTIONS = "Which answer fits the context?"
ISOLATED = "{q}\nProposed answer: {level}\nDoes the proposed answer fit?"
DEFAULT_MAX_STATE_TOKENS = 32768
TYPES = ("choice", "noul", "score")
_KEYS_TEXT = (
    'the keys are "choice", "noul" and "score" (a /decide "bool" field is "noul", a "scale" field is "score"; '
    'a /v1/systemone "bool" question is "noul")'
)

_DECIDER_QUESTION_KEYS = ["type", "instructions", "criteria", "isolated"]


# ---- decider.temperature port ------------------------------------------------
def positive(value: Any, where: str) -> float:
    """A temperature: finite and > 0 (numeric strings allowed for scalars, as in 1.3.0)."""
    if isinstance(value, bool):
        raise ValueError(f"{where} must be a finite number > 0, got {value!r}")
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{where} must be a finite number > 0, got {value!r}") from None
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{where} must be a finite number > 0, got {value!r}")
    return v


def by_type(m: Any, where: str) -> dict[str, float]:
    if m is None:
        return {}
    if not isinstance(m, dict):
        raise ValueError(
            f"{where} must be a map {{answer type: temperature}}, got {type(m).__name__}; " + _KEYS_TEXT
        )
    out: dict[str, float] = {}
    for k, v in m.items():
        if k not in TYPES:
            raise ValueError(f"{where} has the unknown key {k!r}; " + _KEYS_TEXT)
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise ValueError(f"{where}[{k!r}] must be a finite number > 0, got {v!r}")
        out[k] = positive(v, f"{where}[{k!r}]")
    return out


def by_options(spec: Any, where: str) -> tuple[float, float, float] | None:
    if spec is None:
        return None
    if not isinstance(spec, dict) or set(spec) - {"a", "b", "min"} or not {"a", "b"} <= set(spec):
        raise ValueError(
            f'{where} must be {{"a": number, "b": number, "min": number > 0 (optional)}}, got {spec!r}'
        )
    ab = []
    for k in ("a", "b"):
        v = spec[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"{where}[{k!r}] must be a finite number, got {v!r}")
        ab.append(float(v))
    return ab[0], ab[1], positive(spec.get("min", 0.05), f"{where}['min']")


def T_of_options(spec: tuple[float, float, float], n: int) -> float:
    a, b, lo = spec
    return max(lo, a + b * math.log(max(int(n), 2)))


def from_config(cfg: dict[str, Any], temperature: Any = None, temperature_by_type: Any = None):
    """Faithful port of decider.temperature.from_config."""
    cfg = cfg or {}
    where = "decider_config.json"
    if temperature is not None:
        T = positive(temperature, "temperature")
        m = by_type(temperature_by_type, "temperature_by_type") if temperature_by_type is not None else {}
    else:
        T = positive(cfg.get("temperature", 1.0), f'{where} "temperature"')
        m = (
            by_type(temperature_by_type, "temperature_by_type")
            if temperature_by_type is not None
            else by_type(cfg.get("temperature_by_type"), f'{where} "temperature_by_type"')
        )
    ms = by_type(cfg.get("temperature_schema_first_by_type"), f'{where} "temperature_schema_first_by_type"')
    opt = by_options(cfg.get("temperature_by_options"), f'{where} "temperature_by_options"')
    if opt is not None and temperature is None:
        if m:
            raise ValueError(f'{where}: "temperature_by_options" and "temperature_by_type" cannot both be set')
        m = {"by_options": opt}  # type: ignore[assignment]
    if "temperature_schema_first" in cfg:
        schema = (
            positive(cfg["temperature_schema_first"], f'{where} "temperature_schema_first"'),
            ms,
        )
    else:
        schema = (T, {**{k: v for k, v in m.items() if k != "by_options"}, **ms})
    return (T, m), schema


def for_types(T: float, m: dict[str, Any], types: list[str]) -> Any:
    """Scalar T when there is no map, else one temperature per answer type."""
    if not m:
        return T
    return [m.get(t, T) for t in types]


def resolve_layout(cfg: dict[str, Any]) -> str:
    cfg = cfg or {}
    layout = cfg.get("layout")
    if layout is None:
        layout = "chat" if cfg.get("chat_template") is True else "plain"
    if layout not in ("plain", "chat"):
        raise ValueError(
            f"decider_config.json names the prompt layout {layout!r}; this version of decider-ai knows "
            f"'plain', 'chat'. Upgrade decider-ai, or check the model's config."
        )
    if layout == "plain" and cfg.get("chat_template") is True:
        raise ValueError(
            'decider_config.json says "layout": "plain" and "chat_template": true; these contradict each other'
        )
    return layout


# ---- decider.systemone port --------------------------------------------------
def _txt(v: Any) -> str:
    return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)


def annotate_indices(x: Any, min_len: int = ANNOTATE_MIN) -> Any:
    """Write each element's position into long arrays ({"_index": i, ...})."""
    if isinstance(x, list):
        if len(x) >= min_len:
            return [
                (
                    {"_index": i, **annotate_indices(v, min_len)}
                    if isinstance(v, dict)
                    else {"_index": i, "value": annotate_indices(v, min_len)}
                )
                for i, v in enumerate(x)
            ]
        return [annotate_indices(v, min_len) for v in x]
    if isinstance(x, dict):
        return {k: annotate_indices(v, min_len) for k, v in x.items()}
    return x


def render_state(state: Any, index_arrays: bool = True) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(annotate_indices(state) if index_arrays else state, ensure_ascii=False)


def render_question(question: Question) -> dict[str, Any]:
    """Render a parsed Question into decider.systemone.render_question's shape."""
    if question.params:
        fields = ", ".join(sorted(question.params))
        raise UnsupportedCapability(
            f"question {question.id!r}: field(s) {fields} are not supported by the Decider adapter"
        )
    t = question.type
    if t == "bool":
        t = "noul"
    if t not in ("choice", "score", "noul"):
        raise UnsupportedCapability(f"question type {t!r} is not supported by the Decider adapter")
    crit = question.criteria
    raw = question.instructions
    if t == "noul" and raw in (None, ""):  # NOUL_WITHOUT_INSTRUCTIONS
        ins = NOUL_WITHOUT_INSTRUCTIONS
        described = isinstance(crit, dict) and any(
            d not in (None, "") for d in (crit.get("true", crit.get(True)), crit.get("false", crit.get(False)))
        )
        if not described and (crit is None or isinstance(crit, dict)):
            raise InvalidRequest("noul question without instructions: criteria must describe true or false")
    else:
        ins = _txt(raw)
    if not ins:
        raise InvalidRequest("question without instructions")
    if t == "choice":
        if isinstance(crit, (list, tuple)):
            crit = {str(c): None for c in crit}
        if not isinstance(crit, dict) or not 2 <= len(crit) <= MAX_OPTIONS:
            raise InvalidRequest(f"choice criteria: a map of 2..{MAX_OPTIONS} options")
        names = list(crit)
        opts = [n if crit[n] in (None, "") else f"{n}: {_txt(crit[n])}" for n in names]
    elif t == "score":
        if isinstance(crit, dict):  # legend form {"0": "...", "1": "..."}
            try:
                crit = [crit[k] for k in sorted(crit, key=float)]
            except (TypeError, ValueError, KeyError, OverflowError):
                raise InvalidRequest("score criteria: legend keys must be finite numbers") from None
        if not isinstance(crit, (list, tuple)) or not 2 <= len(crit) <= MAX_LEVELS:
            raise InvalidRequest(
                f"score criteria: an ordered list of 2..{MAX_LEVELS} level descriptions"
            )
        names = list(range(len(crit)))
        opts = [f"{i}: {_txt(c)}" for i, c in enumerate(crit)]
    else:  # noul
        if crit is not None and not isinstance(crit, dict):
            raise InvalidRequest("noul criteria: a map of optional true/false descriptions")
        names = [False, True]
        c = crit if crit is not None else {}
        f, tr = c.get("false", c.get(False)), c.get("true", c.get(True))
        opts = [
            "no" if f in (None, "") else f"no: {_txt(f)}",
            "yes" if tr in (None, "") else f"yes: {_txt(tr)}",
        ]
    return dict(
        question=ins,
        options=opts,
        type=t,
        names=names,
        legend=[_txt(c) for c in crit] if t == "score" else None,
        isolated=bool(question.isolated),
    )


def strip_level_number(text: str) -> str:
    return re.sub(r"^\s*-?\d+\s*:\s*", "", text)


def isolated_rows(question: str, levels: list[str]) -> list[tuple[str, list[str]]]:
    return [(ISOLATED.format(q=question, level=strip_level_number(level)), ["no", "yes"]) for level in levels]


def combine_isolated(p_yes: list[float]) -> tuple[list[float], float]:
    tot = sum(p_yes) or 1e-9
    return [x / tot for x in p_yes], tot


def plan_rows(
    rqs: dict[str, dict[str, Any]], isolated: bool = True
) -> tuple[list[dict[str, Any]], list[tuple[str, str, int, int]]]:
    rows: list[dict[str, Any]] = []
    index: list[tuple[str, str, int, int]] = []
    for k, r in rqs.items():
        if isolated and r["type"] == "score" and r.get("isolated", True):
            rws = isolated_rows(r["question"], r["legend"])
            index.append((k, "iso", len(rows), len(rws)))
            rows += [dict(question=t, options=o) for t, o in rws]
        else:
            index.append((k, "list", len(rows), 1))
            rows.append(dict(question=r["question"], options=r["options"]))
    return rows, index


def row_types(rqs: dict[str, dict[str, Any]], index: list[tuple[str, str, int, int]]) -> list[str]:
    types: list[Any] = [None] * sum(n for _, _, _, n in index)
    for k, _, s, n in index:
        types[s : s + n] = [rqs[k]["type"]] * n
    return types


def certainty(p: list[float]) -> float:
    h = -sum(x * math.log(x) for x in p if x > 0)
    return max(0.0, 1.0 - h / math.log(len(p))) if len(p) > 1 else 1.0


def _clip01(x: float) -> float:
    return min(1.0, max(0.0, x))


def _normalised(p: list[float]) -> list[float]:
    tot = sum(p)
    return [1.0 / len(p)] * len(p) if tot == 0 else [x / tot for x in p]


def choice_confidence(p: list[float]) -> float:
    n = len(p)
    p = _normalised(p)
    return 1.0 if n <= 1 else _clip01((n * max(p) - 1) / (n - 1))


def score_confidence(p: list[float]) -> float:
    n = len(p)
    p = _normalised(p)
    if n <= 1:
        return 1.0
    k = max(range(n), key=p.__getitem__)
    spread = sum(x * abs(i - k) for i, x in enumerate(p))
    uniform = sum(abs(i - (n - 1) / 2) for i in range(n)) / n
    return _clip01(1.0 - spread / uniform)


def format_answer(rq: dict[str, Any], p: list[float], nd: int = 4) -> dict[str, Any]:
    p = [float(x) for x in p[: len(rq["options"])]]
    s = sum(p) or 1.0
    p = [x / s for x in p]
    j = max(range(len(p)), key=p.__getitem__)
    if rq["type"] == "noul":
        return {"type": "noul", "noul": round(p[1], nd)}
    if rq["type"] == "choice":
        return {
            "type": "choice",
            "choice": rq["names"][j],
            "confidence": round(choice_confidence(p), nd),
            "x_p_max": round(p[j], nd),
            "certainty": round(certainty(p), nd),
            "probabilities": {n: round(x, nd) for n, x in zip(rq["names"], p)},
        }
    return {
        "type": "score",
        "score": round(sum(i * x for i, x in enumerate(p)), 2),
        "confidence": round(score_confidence(p), nd),
        "x_p_max": round(p[j], nd),
        "certainty": round(certainty(p), nd),
        "legend": {str(i): d for i, d in enumerate(rq["legend"])},
        "probabilities": {str(i): round(x, nd) for i, x in enumerate(p)},
    }


def assemble(
    rqs: dict[str, dict[str, Any]],
    index: list[tuple[str, str, int, int]],
    probs: list[list[float]],
) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for k, kind, s, n in index:
        if kind == "iso":
            fit = [float(probs[s + j][1]) for j in range(n)]
            p, mass = combine_isolated(fit)
            a = format_answer(rqs[k], p)
            a["level_fit"] = {str(j): round(x, 4) for j, x in enumerate(fit)}
            a["fit_mass"] = round(mass, 4)
            out[k] = a
        else:
            out[k] = format_answer(rqs[k], probs[s])
    return out


# ---- decider.infer helpers used by system_one --------------------------------
def neutralize_options(options: list[str]) -> tuple[list[str], dict[str, str]]:
    out: list[str] = []
    back: dict[str, str] = {}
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
    """Keep option order as given (decider.infer._NoShuffle)."""

    def shuffle(self, x: list[Any]) -> None:
        pass

    def sample(self, xs: list[Any], k: int) -> list[Any]:
        return xs[:k]


# ---- the adapter -------------------------------------------------------------
@dataclass
class _PlanState:
    rqs: dict[str, dict[str, Any]]
    index: list[tuple[str, str, int, int]]
    temperatures: list[float]
    independent: bool
    n_rows: int
    n_slots: int
    input_tokens: int


class DeciderAdapter(DecisionAdapter):
    """decider-ai plain state-first System One adapter (independent True/False).

    ``tokenizer`` and ``config`` can be injected for tests that must not load
    the ``tokenizers`` extension or the pinned model directory.  ``limits``
    configures the request-work limits exposed through ``capabilities()``.
    """

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        tokenizer: Any = None,
        config: dict[str, Any] | None = None,
        limits: Limits | dict[str, Any] | None = None,
    ):
        if model_dir is None:
            model_dir = os.environ.get("DECIDER_MODEL")
        self.model_dir = model_dir
        self.limits = normalize_limits(limits)

        if config is not None:
            cfg = dict(config)
            self.config_sha256 = hashlib.sha256(
                json.dumps(cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
        elif model_dir is not None:
            if not os.path.isdir(model_dir):
                raise FileNotFoundError(f"decider model directory not found: {model_dir!r}")
            cfg_path = os.path.join(model_dir, "decider_config.json")
            cfg = {}
            self.config_sha256 = None
            if os.path.exists(cfg_path):
                with open(cfg_path, "rb") as fh:
                    raw_cfg = fh.read()
                self.config_sha256 = hashlib.sha256(raw_cfg).hexdigest()
                cfg = json.loads(raw_cfg.decode("utf-8"))
        else:
            cfg = {}
            self.config_sha256 = None
        self.config = cfg
        layout = resolve_layout(cfg)
        if layout != "plain":
            raise ModelConfigError(
                f"decider model requests the {layout!r} prompt layout; only the plain layout is supported"
            )
        if cfg.get("schema_first") is True:
            raise ModelConfigError("schema_first layout is not supported; only plain state-first is supported")
        self._T, self._T_by_type = from_config(cfg)[0]
        self.temperature = self._T
        self.temperature_by_type = dict(self._T_by_type)
        self.neutralize_none = bool(cfg.get("neutralize_none", True))
        self.isolated_levels = bool(cfg.get("isolated_levels", False))
        self.model_version = cfg.get("version")

        if tokenizer is not None:
            self._tokenizer = tokenizer
            self.tokenizer_sha256 = None
        else:
            if not model_dir or not os.path.isdir(model_dir):
                raise FileNotFoundError(f"decider model directory not found: {model_dir!r}")
            tok_path = os.path.join(model_dir, "tokenizer.json")
            if not os.path.isfile(tok_path):
                raise FileNotFoundError(f"decider tokenizer.json not found in {model_dir!r}")
            self.tokenizer_sha256 = _sha256_file(tok_path)
            self._tokenizer = self._load_tokenizer(tok_path)
        self._labels: tuple[list[str], list[int], list[int]] | None = None
        # Option text comes from requests, so the cache is bounded (LRU).  Adapters
        # are shared by concurrent HTTP requests, so cache operations are locked.
        self._opt_cache: OrderedDict[str, list[int]] = OrderedDict()
        self._opt_lock = threading.Lock()

    @staticmethod
    def _load_tokenizer(tok_path: str) -> Any:
        # Lazy import: the pure-Python core/tests with an injected tokenizer
        # must work in environments without the tokenizers extension.
        from tokenizers import Tokenizer

        return Tokenizer.from_file(tok_path)

    # -- capabilities ---------------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
        return {
            "question_types": ["choice", "score", "noul"],
            "question_type_aliases": {"bool": "noul"},
            "default_question_type": "choice",
            "question_keys": {
                "choice": list(_DECIDER_QUESTION_KEYS),
                "score": list(_DECIDER_QUESTION_KEYS),
                "noul": list(_DECIDER_QUESTION_KEYS),
            },
            "question_field_aliases": {"question": "instructions", "options": "criteria"},
            "option_keys": ["independent", "abstain_below", "max_state_tokens", "isolated", "layout"],
            "layouts": ["state_first", "plain"],
            "layout_aliases": {"plain": "state_first"},
            "default_layout": "state_first",
            "request_fields": ["model", "state", "questions", "options", "independent", "layout"],
            "media_fields": ["assets", "files", "images", "audio", "videos"],
            "max_options": MAX_OPTIONS,
            "max_levels": MAX_LEVELS,
            "joint": True,
            "images": False,
            "state_formats": ["text", "json"],
            "model_version_label": self.model_version,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "limits": limits_to_dict(self.limits),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": "decider",
            "model_version_label": self.model_version,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "layout": "plain",
        }

    # -- tokenization ---------------------------------------------------------
    def _encode(self, text: str) -> list[int]:
        enc = self._tokenizer.encode(text, add_special_tokens=False)
        ids = enc.ids if hasattr(enc, "ids") else enc
        return list(ids)

    def _enc_opt(self, text: str) -> list[int]:
        # get+move_to_end must be atomic: another request's insert/evict must not
        # remove the key between the lookup and the LRU touch.  Encoding runs outside
        # the lock; the insert re-checks for a concurrent insert of the same text.
        with self._opt_lock:
            v = self._opt_cache.get(text)
            if v is not None:
                self._opt_cache.move_to_end(text)
                return v
        v = self._encode(") " + text)
        with self._opt_lock:
            cached = self._opt_cache.get(text)
            if cached is not None:
                self._opt_cache.move_to_end(text)
                return cached
            self._opt_cache[text] = v
            while len(self._opt_cache) > OPT_CACHE_MAX:
                self._opt_cache.popitem(last=False)
        return v

    def _label_table(self) -> tuple[list[str], list[int], list[int]]:
        with self._opt_lock:
            if self._labels is None:
                import string

                U = string.ascii_uppercase
                names = list(U) + [a + b for a in U for b in U]
                out: list[tuple[str, int]] = []
                for n in names:
                    t = self._encode(n)
                    if len(t) == 1:
                        out.append((n, t[0]))
                    if len(out) == MAX_OPTIONS:
                        break
                if len(out) != MAX_OPTIONS or len({i for _, i in out}) != MAX_OPTIONS:
                    raise ValueError("tokenizer does not provide 255 single-token option labels")
                self._labels = (
                    [n for n, _ in out],
                    [i for _, i in out],
                    self._encode("\n("),
                )
            return self._labels

    def _build_row_suffix(
        self, row_rqs: list[dict[str, Any]]
    ) -> tuple[list[int], list[int], list[list[int]]]:
        suffix: list[int] = []
        slots: list[int] = []
        candidate_ids: list[list[int]] = []
        _, lab_ids, open_ids = self._label_table()
        multi = len(row_rqs) > 1
        for k, r in enumerate(row_rqs):
            options = neutralize_options(r["options"])[0] if self.neutralize_none else list(r["options"])
            opts = list(range(len(options)))
            # prompt.build with _NoShuffle and max_options=MAX_OPTIONS keeps every option in order.
            head = f"\n\nQuestion{' ' + str(k + 1) if multi else ''}: {r['question']}\nOptions:"
            tail = f"\nAnswer{' ' + str(k + 1) if multi else ''}: ("
            if len(opts) <= NARROW:
                lines = [head] + [f"\n({LETTERS[j]}) {options[oi]}" for j, oi in enumerate(opts)] + [tail]
                piece = self._encode("".join(lines))
            else:  # wide: "\n(" + <label token> + ") text", built from ids
                piece = self._encode(head)
                for j, oi in enumerate(opts):
                    piece += open_ids + [lab_ids[j]] + self._enc_opt(options[oi])
                piece += self._encode(tail)
            suffix.extend(piece)
            slots.append(len(suffix) - 1)  # position of the " (" token, relative to suffix
            candidate_ids.append(list(lab_ids[: len(opts)]))
        return suffix, slots, candidate_ids

    # -- planning -------------------------------------------------------------
    def plan(self, request: ParsedRequest) -> tuple[ScoreRequest, Any]:
        if request.abstain_below != 0.0:
            raise UnsupportedCapability(
                "abstain_below is not supported by the Decider adapter (only 0.0 is accepted)"
            )
        layout = "state_first" if request.layout in (None, "state_first", "plain") else request.layout
        if layout != "state_first":
            raise UnsupportedCapability(
                f"layout {request.layout!r} is not supported; only plain state-first is supported"
            )
        if request.extra_options:
            keys = ", ".join(sorted(request.extra_options))
            raise UnsupportedCapability(f"unsupported option(s) for the Decider adapter: {keys}")
        if not isinstance(request.state, (str, dict, list)):
            raise InvalidRequest("state must be a string, object or array")
        if not request.questions:
            raise InvalidRequest("questions must be a non-empty mapping")
        check_question_count(len(request.questions), self.limits)
        check_state_bytes(request.state, self.limits)
        max_state_tokens = (
            DEFAULT_MAX_STATE_TOKENS if request.max_state_tokens is None else request.max_state_tokens
        )
        if isinstance(max_state_tokens, bool) or not isinstance(max_state_tokens, int) or max_state_tokens < 1:
            raise InvalidRequest("max_state_tokens must be a positive integer")

        rqs: dict[str, dict[str, Any]] = {}
        for q in request.questions:
            if not isinstance(q.id, str) or not q.id:
                raise InvalidRequest("question ids must be non-empty strings")
            if q.id in rqs:
                raise InvalidRequest(f"duplicate question id {q.id!r}")
            rqs[q.id] = render_question(q)
        ctx = render_state(request.state)

        isolated = (self.isolated_levels if request.isolated is None else request.isolated) and request.independent
        flat, index = plan_rows(rqs, isolated)
        # Enforce the row cap before tokenizing the state. Joint requests pack
        # every slot into a single backend row.
        check_row_count(len(flat) if request.independent else 1, self.limits)
        types = row_types(rqs, index)
        temperatures = self._row_temperatures(flat, types)

        # Encode the state prefix once and share it by reference across rows.
        ctx_ids = self._encode("Context:\n" + ctx)
        state_tokens = len(ctx_ids)
        prefix_ids = ctx_ids[:max_state_tokens]
        state_tokens_used = len(prefix_ids)
        state_truncated = state_tokens > state_tokens_used

        rows_of_rqs = [[r] for r in flat] if request.independent else [flat]
        score_rows: list[ScoreRow] = []
        for row_rqs in rows_of_rqs:
            suffix_ids, rel_slots, candidate_ids = self._build_row_suffix(row_rqs)
            slots = [len(prefix_ids) + s for s in rel_slots]
            score_rows.append(
                ScoreRow(
                    suffix_ids=suffix_ids,
                    slots=slots,
                    candidate_ids=candidate_ids,
                    prefix_ids=prefix_ids,
                )
            )
        score_request = ScoreRequest(
            rows=score_rows,
            prefix_ids=prefix_ids,
            state_tokens=state_tokens,
            state_tokens_used=state_tokens_used,
            state_truncated=state_truncated,
        )
        plan_state = _PlanState(
            rqs=rqs,
            index=index,
            temperatures=temperatures,
            independent=request.independent,
            n_rows=len(score_rows),
            n_slots=len(flat),
            input_tokens=unique_tokens_for_rows(prefix_ids, score_rows),
        )
        return score_request, plan_state

    def _row_temperatures(self, flat: list[dict[str, Any]], types: list[str]) -> list[float]:
        m = self._T_by_type
        T = self._T
        if not m:
            return [T] * len(flat)
        if "by_options" in m:
            return [T_of_options(m["by_options"], len(row["options"])) for row in flat]
        return [m.get(t, T) for t in types]

    # -- readout --------------------------------------------------------------
    def read_probabilities(self, plan_state: _PlanState, logits: list[list[list[float]]]) -> list[list[float]]:
        flat_logits: list[list[float]] = []
        for row_logits in logits:
            for slot_logits in row_logits:
                flat_logits.append(slot_logits)
        if len(flat_logits) != len(plan_state.temperatures):
            raise ValueError(
                f"expected {len(plan_state.temperatures)} slot logit lists, got {len(flat_logits)}"
            )
        probs: list[list[float]] = []
        for slot_logits, T in zip(flat_logits, plan_state.temperatures):
            probs.append(_scaled_softmax(slot_logits, T))
        return probs

    def read(self, plan_state: _PlanState, logits: list[list[list[float]]]) -> Answers:
        probs = self.read_probabilities(plan_state, logits)
        return Answers(assemble(plan_state.rqs, plan_state.index, probs))


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _scaled_softmax(logits: list[float], temperature: float) -> list[float]:
    if not logits:
        return []
    scaled = [float(x) / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    tot = sum(exps)
    return [x / tot for x in exps]
