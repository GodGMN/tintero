"""Independent implementation of the d1 prompt/readout protocol.

This module is an independent implementation of the d1 prompt/readout protocol,
written from a behaviour specification.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from ..adapter import DecisionAdapter
from ..errors import InvalidRequest, ModelConfigError, UnsupportedCapability
from ..limits import check_question_count, check_state_bytes, limits_to_dict, normalize_limits
from ..types import Answers, Limits, ParsedRequest, Question, SetRow, SetScoreRequest

ZWSP = "\u200b"
USER_OPEN = "<|im_start|>user\n"
QUESTION_HEADER = "QUESTION:\n"
ASSISTANT_OPEN = "<|im_end|>\n<|im_start|>assistant\n"
THINK_LEAD = "<think></think>"
OPTIONS_HEADING = "\n\nOptions:\n"
CHOICE_INSTRUCTION = "\n\nReply with the option code only."
MULTIPLE_INSTRUCTION = "\n\nReply with yes or no for each option."
NOUL_INSTRUCTION = "\n\nReply with yes or no only."
SCORE_INSTRUCTION = "\n\nReply with a single digit 0-{k} only."

MAX_OPTIONS = 702
MAX_LEVELS = 10
CACHE_LIMIT = 1024

_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LOWER = "abcdefghijklmnopqrstuvwxyz"
_PAIRS = tuple(a + b for a in _UPPER for b in _UPPER)
_CODES_TWO = tuple(_UPPER) + _PAIRS
_ALIAS_POOL = (
    tuple(_UPPER)
    + tuple(f"{i:02d}" for i in range(100))
    + tuple(_LOWER)
    + tuple(f"#{i}" for i in range(200))
    + _PAIRS
)


class _BoundedCache:
    """Thread-safe bounded LRU cache keyed by small immutable values."""

    def __init__(self, max_entries: int = CACHE_LIMIT):
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError("max_entries must be a positive integer")
        self.max_entries = max_entries
        self._items: OrderedDict[Any, Any] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: Any) -> Any:
        with self._lock:
            if key not in self._items:
                return None
            value = self._items[key]
            self._items.move_to_end(key)
            return value

    def put(self, key: Any, value: Any) -> None:
        with self._lock:
            if key in self._items:
                self._items.move_to_end(key)
            self._items[key] = value
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


@dataclass(frozen=True)
class _Calibration:
    default: float = 1.0
    temperatures: dict[str, float] = field(default_factory=dict)
    tables: dict[str, list[tuple[float, float]]] = field(default_factory=dict)

    def temperature(self, bucket: str) -> float:
        return self.temperatures.get(bucket, self.default)

    def calibrate(self, table_name: str, value: float) -> float:
        table = self.tables.get(table_name)
        if not table:
            return value
        if value <= table[0][0]:
            return table[0][1]
        if value > table[-1][0]:
            return table[-1][1]
        for k in range(1, len(table)):
            a0, b0 = table[k - 1]
            a1, b1 = table[k]
            if a0 < value <= a1:
                return b0 + ((value - a0) * (b1 - b0)) / (a1 - a0)
        return table[-1][1]


@dataclass
class _QuestionSpec:
    qid: str
    qtype: str
    instructions: str
    criteria: Any
    multiple: bool


@dataclass
class _RenderedQuestion:
    spec: _QuestionSpec
    suffix_text: str
    labels: list[str]
    codes: list[str]
    groups: list[list[int]]
    candidate_ids: list[int]
    marker_tokens: list[tuple[int, int]]
    colon_positions: list[int]
    compat_offsets: list[int]

    @property
    def slot_count(self) -> int:
        if self.spec.multiple:
            return len(self.marker_tokens)
        return 1


@dataclass
class _SlotPlan:
    question_index: int
    option_index: int
    groups: list[list[int]]
    n_candidates: int


@dataclass
class _AnswerPlan:
    qid: str
    qtype: str
    multiple: bool
    labels: list[str]
    criteria: Any
    slot_count: int


@dataclass
class _PlanState:
    sets: list[list[_SlotPlan]]
    answers: list[_AnswerPlan]


def _finite_number(value: Any, where: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ModelConfigError(f"{where} must be a finite number")
    result = float(value)
    if not math.isfinite(result):
        raise ModelConfigError(f"{where} must be a finite number")
    return result


def _positive_number(value: Any, where: str) -> float:
    result = _finite_number(value, where)
    if result <= 0:
        raise ModelConfigError(f"{where} must be a positive number")
    return result


def _parse_calibration(data: Mapping[str, Any]) -> _Calibration:
    if not isinstance(data, Mapping):
        raise ModelConfigError("calibration must be an object")

    raw_temperatures = data.get("temperatures")
    if raw_temperatures is None:
        raw_temperatures = {}
    if not isinstance(raw_temperatures, Mapping):
        raise ModelConfigError("calibration temperatures must be an object")
    temperatures: dict[str, float] = {}
    for key, value in raw_temperatures.items():
        if not isinstance(key, str):
            raise ModelConfigError("calibration temperature keys must be strings")
        temperatures[key] = _positive_number(value, f"calibration temperature {key!r}")

    default_value = data.get("default", 1.0)
    default = _positive_number(default_value, "calibration default")

    raw_tables = data.get("tables")
    if raw_tables is None:
        raw_tables = {}
    if not isinstance(raw_tables, Mapping):
        raise ModelConfigError("calibration tables must be an object")
    tables: dict[str, list[tuple[float, float]]] = {}
    for name, entries in raw_tables.items():
        if not isinstance(name, str):
            raise ModelConfigError("calibration table names must be strings")
        if not isinstance(entries, (list, tuple)):
            raise ModelConfigError(f"calibration table {name!r} must be a list")
        table: list[tuple[float, float]] = []
        previous_raw: float | None = None
        for pair in entries:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ModelConfigError(f"calibration table {name!r} entries must be [raw, calibrated]")
            raw_value = _finite_number(pair[0], f"calibration table {name!r} raw value")
            calibrated = _finite_number(pair[1], f"calibration table {name!r} calibrated value")
            if previous_raw is not None and not raw_value > previous_raw:
                raise ModelConfigError(f"calibration table {name!r} raw values must strictly increase")
            previous_raw = raw_value
            table.append((raw_value, calibrated))
        tables[name] = table

    return _Calibration(default=default, temperatures=temperatures, tables=tables)


def _entry_content(entry: Any) -> Any:
    if isinstance(entry, Mapping):
        return entry.get("content")
    if isinstance(entry, str):
        return entry
    return getattr(entry, "content", None)


def _resolve_bos(tokenizer: Any, bos_token_id: int) -> str:
    id_to_token = getattr(tokenizer, "id_to_token", None)
    if callable(id_to_token):
        try:
            token = id_to_token(bos_token_id)
        except Exception:
            token = None
        if isinstance(token, str) and token:
            return token

    getter = getattr(tokenizer, "get_added_tokens_decoder", None)
    if callable(getter):
        try:
            decoder = getter()
        except Exception:
            decoder = None
        if isinstance(decoder, Mapping):
            entry = decoder.get(bos_token_id)
            if entry is None:
                entry = decoder.get(str(bos_token_id))
            content = _entry_content(entry)
            if isinstance(content, str) and content:
                return content

    bos_token = getattr(tokenizer, "bos_token", None)
    if isinstance(bos_token, str) and bos_token:
        return bos_token
    raise ModelConfigError("unable to resolve the BOS token text from the tokenizer")


def _collect_specials(tokenizer: Any) -> tuple[str, ...]:
    found: set[str] = set()

    def add(value: Any) -> None:
        if isinstance(value, str) and len(value) > 1 and ZWSP not in value:
            found.add(value)

    all_special = getattr(tokenizer, "all_special_tokens", None)
    if all_special is not None:
        try:
            for entry in all_special:
                add(entry)
        except TypeError:
            pass

    def collect_mapping(mapping: Any) -> None:
        if not isinstance(mapping, Mapping):
            return
        for entry in mapping.values():
            if isinstance(entry, Mapping):
                special = entry.get("special")
                content = entry.get("content")
            else:
                special = getattr(entry, "special", False)
                content = getattr(entry, "content", None)
            if special is True:
                add(content)

    collect_mapping(getattr(tokenizer, "added_tokens_decoder", None))
    getter = getattr(tokenizer, "get_added_tokens_decoder", None)
    if callable(getter):
        try:
            collect_mapping(getter())
        except Exception:
            pass

    return tuple(sorted(found, key=len, reverse=True))


class D1Adapter(DecisionAdapter):
    """Adapter for the d1 set-attention prompt and readout protocol."""

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        tokenizer: Any = None,
        config: Mapping[str, Any] | None = None,
        calibration: Mapping[str, Any] | None = None,
        allow_missing_calibration: bool = False,
        limits: Limits | Mapping[str, Any] | None = None,
    ):
        if not isinstance(allow_missing_calibration, bool):
            raise ModelConfigError("allow_missing_calibration must be a boolean")
        self.limits = normalize_limits(limits)

        if model_dir is None:
            model_dir = os.environ.get("TINTERO_D1_MODEL_DIR")
        self.model_dir = model_dir

        # Configuration is validated before any other runtime file is loaded.
        if config is not None:
            if not isinstance(config, Mapping):
                raise ModelConfigError("config must be a mapping")
            cfg = dict(config)
            payload = json.dumps(
                cfg, ensure_ascii=False, sort_keys=True, separators=(",", ":")
            ).encode("utf-8")
            self.config_sha256 = hashlib.sha256(payload).hexdigest()
        elif model_dir is not None:
            cfg_path = os.path.join(model_dir, "config.json")
            if not os.path.isdir(model_dir) or not os.path.isfile(cfg_path):
                raise FileNotFoundError(f"d1 config.json not found in {model_dir!r}")
            with open(cfg_path, "rb") as handle:
                raw_cfg = handle.read()
            self.config_sha256 = hashlib.sha256(raw_cfg).hexdigest()
            cfg = json.loads(raw_cfg.decode("utf-8"))
            if not isinstance(cfg, dict):
                raise ModelConfigError("config.json must contain a JSON object")
        else:
            cfg = {}
            self.config_sha256 = None
        self.config = cfg

        attention = cfg.get("d1_attention", "causal")
        if attention != "set":
            raise ModelConfigError("d1_attention must be 'set'")
        codes = cfg.get("d1_codes", 1)
        if isinstance(codes, bool) or not isinstance(codes, int) or codes not in (1, 2):
            raise ModelConfigError("d1_codes must be 1 or 2")
        set_size = cfg.get("d1_set_size", 16)
        if (
            isinstance(set_size, bool)
            or not isinstance(set_size, int)
            or not 2 <= set_size <= 128
        ):
            raise ModelConfigError("d1_set_size must be an integer in 2..128")
        if "bos_token_id" not in cfg:
            raise ModelConfigError("bos_token_id is required")
        bos_token_id = cfg["bos_token_id"]
        if isinstance(bos_token_id, bool) or not isinstance(bos_token_id, int) or bos_token_id < 0:
            raise ModelConfigError("bos_token_id must be a non-negative integer")
        self.model_version = cfg.get("version", None)
        self.d1_codes = codes
        self.d1_set_size = set_size
        self._d1_numbers = cfg.get("d1_numbers")

        if tokenizer is not None:
            self._tokenizer = tokenizer
            self.tokenizer_sha256 = None
        else:
            if not model_dir or not os.path.isdir(model_dir):
                raise FileNotFoundError(f"d1 model directory not found: {model_dir!r}")
            tok_path = os.path.join(model_dir, "tokenizer.json")
            if not os.path.isfile(tok_path):
                raise FileNotFoundError(f"d1 tokenizer.json not found in {model_dir!r}")
            with open(tok_path, "rb") as handle:
                raw_tok = handle.read()
            self.tokenizer_sha256 = hashlib.sha256(raw_tok).hexdigest()
            from tokenizers import Tokenizer

            self._tokenizer = Tokenizer.from_file(tok_path)

        self.bos = _resolve_bos(self._tokenizer, bos_token_id)
        self._specials = _collect_specials(self._tokenizer)

        if calibration is not None:
            if not isinstance(calibration, Mapping):
                raise ModelConfigError("calibration must be an object")
            self.calibration: _Calibration | None = _parse_calibration(calibration)
            self.calibration_sha256 = None
        elif model_dir is not None:
            cal_path = os.path.join(model_dir, "calibration.json")
            if not os.path.exists(cal_path):
                if not allow_missing_calibration:
                    raise ModelConfigError(f"d1 calibration.json not found in {model_dir!r}")
                self.calibration = None
                self.calibration_sha256 = None
            else:
                try:
                    with open(cal_path, "rb") as handle:
                        raw_cal = handle.read()
                except OSError as exc:
                    raise ModelConfigError(f"d1 calibration.json cannot be read: {exc}") from exc
                self.calibration_sha256 = hashlib.sha256(raw_cal).hexdigest()
                try:
                    cal_data = json.loads(raw_cal.decode("utf-8"))
                except Exception as exc:
                    raise ModelConfigError(f"d1 calibration.json is not valid JSON: {exc}") from exc
                if not isinstance(cal_data, dict):
                    raise ModelConfigError("calibration.json must contain a JSON object")
                self.calibration = _parse_calibration(cal_data)
        else:
            if not allow_missing_calibration:
                raise ModelConfigError("calibration is required unless explicitly opted out")
            self.calibration = None
            self.calibration_sha256 = None

        self._single_cache = _BoundedCache(CACHE_LIMIT)
        self._alias_cache = _BoundedCache(CACHE_LIMIT)

    # -- capabilities ---------------------------------------------------------
    def capabilities(self) -> dict[str, Any]:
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
            "max_options": MAX_OPTIONS,
            "max_levels": MAX_LEVELS,
            "joint": False,
            "images": False,
            "state_formats": ["text", "json"],
            "null_state": False,
            "require_question_type": True,
            "readout": "set",
            "model_version_label": self.model_version,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "limits": limits_to_dict(self.limits),
        }

    def describe(self) -> dict[str, Any]:
        return {
            "name": "d1",
            "model_version_label": self.model_version,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "calibration_sha256": self.calibration_sha256,
            "readout": "set",
            "d1_codes": self.d1_codes,
            "d1_set_size": self.d1_set_size,
        }

    # -- text and tokenization helpers ---------------------------------------
    def _neutralize(self, text: str) -> str:
        if not self._specials or not text:
            return text
        current = text
        while True:
            pieces: list[str] = []
            i = 0
            changed = False
            n = len(current)
            while i < n:
                match = None
                for special in self._specials:
                    if current.startswith(special, i):
                        match = special
                        break
                if match is not None:
                    pieces.append(match[0] + ZWSP + match[1:])
                    i += len(match)
                    changed = True
                else:
                    pieces.append(current[i])
                    i += 1
            if not changed:
                return current
            current = "".join(pieces)

    def _plain(self, text: str) -> str:
        return self._neutralize(text)

    def _prefix_text(self, state: Any) -> str:
        if isinstance(state, str):
            state_block = state + "\n\n"
        else:
            state_block = json.dumps(state, ensure_ascii=False, indent=2) + "\n\n"
        return self.bos + USER_OPEN + self._plain(state_block) + "\nQUESTION:\n"

    def _encode_with_result(self, text: str) -> tuple[list[int], Any]:
        result = self._tokenizer.encode(text, add_special_tokens=False)
        if hasattr(result, "ids"):
            ids = list(result.ids)
        else:
            ids = list(result)
        return ids, result

    def _encode(self, text: str) -> list[int]:
        ids, _ = self._encode_with_result(text)
        return ids

    def _single_token_id(self, text: str) -> int | None:
        cached = self._single_cache.get(text)
        if cached is not None:
            return None if cached < 0 else cached
        ids = self._encode(text)
        value = ids[0] if len(ids) == 1 else -1
        self._single_cache.put(text, value)
        return None if value < 0 else value

    # -- question validation and rendering ------------------------------------
    def _validate_question(self, question: Question) -> _QuestionSpec:
        qtype = "noul" if question.type == "bool" else question.type
        if qtype not in ("choice", "noul", "score"):
            raise UnsupportedCapability(f"question type {question.type!r} is not supported")

        instructions = question.instructions
        if isinstance(instructions, Mapping):
            raise UnsupportedCapability("media instructions are not supported")
        if not isinstance(instructions, str) or not instructions.strip():
            raise InvalidRequest("question instructions must be a non-empty string")

        params = question.params if question.params is not None else {}
        multiple = False
        if qtype == "choice":
            if any(key != "multiple" for key in params):
                raise UnsupportedCapability("unsupported choice question field")
            if "multiple" in params:
                value = params["multiple"]
                if not isinstance(value, bool):
                    raise InvalidRequest("multiple must be a boolean")
                multiple = value
            criteria = question.criteria
            if (
                not isinstance(criteria, Mapping)
                or len(criteria) == 0
                or not all(isinstance(key, str) for key in criteria)
            ):
                raise InvalidRequest("choice criteria must be a non-empty object with string keys")
            if len(criteria) > MAX_OPTIONS:
                raise InvalidRequest(f"choice allows at most {MAX_OPTIONS} options")
        elif qtype == "noul":
            if len(params) > 0:
                raise UnsupportedCapability("noul questions accept no extra fields")
            criteria = question.criteria
            if criteria is not None and not isinstance(criteria, Mapping):
                raise InvalidRequest("noul criteria must be null or an object")
        else:
            if len(params) > 0:
                raise UnsupportedCapability("score questions accept no extra fields")
            criteria = question.criteria
            if (
                not isinstance(criteria, (list, tuple))
                or not 2 <= len(criteria) <= MAX_LEVELS
                or not all(isinstance(level, str) for level in criteria)
            ):
                raise InvalidRequest("score criteria must be a list of 2..10 strings")

        return _QuestionSpec(
            qid=question.id,
            qtype=qtype,
            instructions=instructions,
            criteria=criteria,
            multiple=multiple,
        )

    def _yes_no_ids(self, words: tuple[str, ...]) -> list[int]:
        ids: list[int] = []
        for word in words:
            token_id = self._single_token_id(word)
            if token_id is not None and token_id not in ids:
                ids.append(token_id)
        if not ids:
            raise ModelConfigError("tokenizer has no single-token yes/no candidates")
        return ids

    def _generate_codes(self, labels: list[str]) -> list[str]:
        stripped = [label.strip() for label in labels]
        if all(len(item) == 1 and item.isalpha() for item in stripped):
            return stripped
        count = len(labels)
        if count <= 26:
            return list(_UPPER[:count])
        if self.d1_codes == 2:
            return list(_CODES_TWO[:count])
        return [str(i).zfill(2) for i in range(count)]

    def _resolve_codes(self, codes: list[str]) -> tuple[tuple[str, int], ...]:
        key = tuple(codes)
        cached = self._alias_cache.get(key)
        if cached is not None:
            return cached
        taken: set[int] = set()
        resolved: list[tuple[str, int]] = []
        for code in codes:
            token_id = self._single_token_id(code)
            if token_id is not None and token_id not in taken:
                resolved.append((code, token_id))
                taken.add(token_id)
                continue
            chosen: tuple[str, int] | None = None
            for alias in _ALIAS_POOL:
                alias_id = self._single_token_id(alias)
                if alias_id is not None and alias_id not in taken:
                    chosen = (alias, alias_id)
                    break
            if chosen is None:
                raise ModelConfigError("no single-token option code alias is available")
            resolved.append(chosen)
            taken.add(chosen[1])
        result = tuple(resolved)
        self._alias_cache.put(key, result)
        return result

    def _validate_markers(
        self, suffix_text: str, colon_positions: list[int]
    ) -> list[tuple[int, int]]:
        result = self._tokenizer.encode(suffix_text, add_special_tokens=False)
        if hasattr(result, "ids"):
            ids = list(result.ids)
        else:
            ids = list(result)
        offsets_raw = getattr(result, "offsets", None)
        if offsets_raw is None:
            raise ModelConfigError("tokenizer did not provide offsets for multiple-choice markers")
        try:
            offsets = list(offsets_raw)
        except TypeError as exc:
            raise ModelConfigError("tokenizer offsets are not a sequence") from exc
        if len(offsets) != len(ids):
            raise ModelConfigError("tokenizer offsets do not align with token ids")

        markers: list[tuple[int, int]] = []
        total = len(ids)
        for colon in colon_positions:
            hits: list[tuple[int, int, int]] = []
            for index, span in enumerate(offsets):
                if not isinstance(span, (list, tuple)) or len(span) != 2:
                    raise ModelConfigError("tokenizer offset span must be a pair")
                start, stop = span
                if start <= colon < stop:
                    hits.append((index, start, stop))
            if len(hits) != 1:
                raise ModelConfigError("marker colon is not covered by exactly one token")
            token_index, _start, stop = hits[0]
            tail = suffix_text[colon + 1 : stop]
            if any(not ch.isspace() for ch in tail):
                raise ModelConfigError("non-whitespace characters follow a marker colon in the same token")
            try:
                decoded = self._tokenizer.decode([ids[token_index]])
            except Exception as exc:
                raise ModelConfigError(f"cannot decode marker token: {exc}") from exc
            if not isinstance(decoded, str) or not decoded.rstrip().endswith(":"):
                raise ModelConfigError("marker token does not end with a colon")
            markers.append((token_index, total))
        return markers

    def _build_question(self, spec: _QuestionSpec) -> _RenderedQuestion:
        labels: list[str] = []
        codes: list[str] = []
        colon_positions: list[int] = []
        marker_tokens: list[tuple[int, int]] = []

        if spec.qtype == "noul":
            body = spec.instructions
            criteria = spec.criteria
            if isinstance(criteria, Mapping) and len(criteria) > 0:
                body += f"\nYes: {criteria.get('true')}\nNo: {criteria.get('false')}"
            body += NOUL_INSTRUCTION
            suffix_text = self._neutralize(body) + ASSISTANT_OPEN + THINK_LEAD
            raw_groups = [
                self._yes_no_ids(("yes", "Yes", "YES")),
                self._yes_no_ids(("no", "No", "NO")),
            ]
        elif spec.qtype == "score":
            criteria = list(spec.criteria)
            levels = len(criteria)
            legend = "\n".join(f"{i} {criteria[i]}" for i in range(levels))
            body = (
                spec.instructions
                + "\n\n"
                + legend
                + SCORE_INSTRUCTION.format(k=levels - 1)
            )
            suffix_text = self._neutralize(body) + ASSISTANT_OPEN + THINK_LEAD
            raw_groups = []
            for i in range(levels):
                token_id = self._single_token_id(str(i))
                if token_id is None:
                    raise ModelConfigError(f"score digit {i} is not a single token")
                raw_groups.append([token_id])
        else:
            criteria = spec.criteria
            labels = list(criteria.keys())
            if spec.multiple:
                lines = []
                for label in labels:
                    description = criteria[label]
                    if description:
                        text = description if isinstance(description, str) else str(description)
                    else:
                        text = label
                    lines.append(json.dumps(label, ensure_ascii=False) + ": " + text)
                body = (
                    spec.instructions
                    + OPTIONS_HEADING
                    + "\n".join(lines)
                    + MULTIPLE_INSTRUCTION
                )
                base = self._neutralize(body) + ASSISTANT_OPEN + THINK_LEAD
                parts = [base]
                position = len(base)
                for i, label in enumerate(labels):
                    if i > 0:
                        parts.append("\n")
                        position += 1
                    marker = self._neutralize(json.dumps(label, ensure_ascii=False)) + ":"
                    colon_positions.append(position + len(marker) - 1)
                    parts.append(marker)
                    position += len(marker)
                suffix_text = "".join(parts)
                marker_tokens = self._validate_markers(suffix_text, colon_positions)
                raw_groups = [
                    self._yes_no_ids(("yes", "Yes", "YES")),
                    self._yes_no_ids(("no", "No", "NO")),
                ]
            else:
                generated = self._generate_codes(labels)
                resolved = self._resolve_codes(generated)
                codes = [code for code, _ in resolved]
                alias_ids = [token_id for _, token_id in resolved]
                lines = []
                for label, code in zip(labels, codes):
                    description = criteria[label]
                    if description:
                        text = description if isinstance(description, str) else str(description)
                    else:
                        text = label.replace("_", " ")
                    lines.append(f"{code} {text}")
                body = (
                    spec.instructions
                    + OPTIONS_HEADING
                    + "\n".join(lines)
                    + CHOICE_INSTRUCTION
                )
                suffix_text = self._neutralize(body) + ASSISTANT_OPEN + THINK_LEAD
                raw_groups = []
                for code, alias_id in zip(codes, alias_ids):
                    group = [alias_id]
                    spaced = self._single_token_id(" " + code)
                    if spaced is not None and spaced != alias_id:
                        group.append(spaced)
                    raw_groups.append(group)

        candidate_ids: list[int] = []
        positions: dict[int, int] = {}
        for group in raw_groups:
            for token_id in group:
                if token_id not in positions:
                    positions[token_id] = len(candidate_ids)
                    candidate_ids.append(token_id)
        groups = [[positions[token_id] for token_id in group] for group in raw_groups]
        if not candidate_ids:
            raise ModelConfigError("question has no candidate token ids")

        compat_offsets = (
            [len(suffix_text) - 1 - colon for colon in colon_positions]
            if spec.multiple
            else []
        )
        return _RenderedQuestion(
            spec=spec,
            suffix_text=suffix_text,
            labels=labels,
            codes=codes,
            groups=groups,
            candidate_ids=candidate_ids,
            marker_tokens=marker_tokens,
            colon_positions=colon_positions,
            compat_offsets=compat_offsets,
        )

    def _suffix_layout(self, spec: _QuestionSpec) -> tuple[str, list[int]]:
        rendered = self._build_question(spec)
        return rendered.suffix_text, rendered.compat_offsets

    # -- planning -------------------------------------------------------------
    def plan(self, request: ParsedRequest) -> tuple[SetScoreRequest, Any]:
        if request.state is None:
            raise UnsupportedCapability("state=null is not supported")
        if not isinstance(request.state, (str, dict, list)):
            raise InvalidRequest("state must be a string, object or array")
        if request.abstain_below != 0.0:
            raise UnsupportedCapability("abstain_below is not supported")
        if request.max_state_tokens is not None:
            raise UnsupportedCapability("max_state_tokens is not supported")
        if request.isolated is not None:
            raise UnsupportedCapability("isolated is not supported")
        if request.independent is not True:
            raise UnsupportedCapability("independent=false is not supported")
        if request.layout not in (None, "state_first", "plain"):
            raise UnsupportedCapability("only state_first/plain layout is supported")
        if request.extra_options:
            raise UnsupportedCapability("unsupported request options")
        if not request.questions:
            raise InvalidRequest("questions must not be empty")
        check_question_count(len(request.questions), self.limits)
        check_state_bytes(request.state, self.limits)

        seen_ids: set[str] = set()
        specs: list[_QuestionSpec] = []
        for question in request.questions:
            if not isinstance(question.id, str) or not question.id:
                raise InvalidRequest("question ids must be non-empty strings")
            if question.id in seen_ids:
                raise InvalidRequest(f"duplicate question id {question.id!r}")
            seen_ids.add(question.id)
            specs.append(self._validate_question(question))

        rendered = [self._build_question(spec) for spec in specs]
        prefix_text = self._prefix_text(request.state)
        prefix_ids = self._encode(prefix_text)
        if not prefix_ids:
            raise ModelConfigError("tokenizer produced an empty prefix")

        set_rows: list[SetRow] = []
        set_slot_plans: list[list[_SlotPlan]] = []
        answer_plans: list[_AnswerPlan] = []

        size = self.d1_set_size
        for start in range(0, len(rendered), size):
            chunk = rendered[start : start + size]
            suffix_ids: list[int] = []
            q_lens: list[int] = []
            slots: list[int] = []
            candidate_ids: list[list[int]] = []
            slot_plans: list[_SlotPlan] = []

            for offset, item in enumerate(chunk):
                question_index = start + offset
                if offset == 0:
                    suffix_text = item.suffix_text
                    full_ids = self._encode(prefix_text + suffix_text)
                    own_ids = self._encode(suffix_text)
                    if (
                        not own_ids
                        or len(full_ids) < len(prefix_ids)
                        or full_ids[: len(prefix_ids)] != prefix_ids
                        or full_ids[len(prefix_ids) :] != own_ids
                    ):
                        raise UnsupportedCapability(
                            "set tokenization guard: prefix boundary changed tokenization"
                        )
                    scope_ids = own_ids
                else:
                    suffix_text = item.suffix_text
                    own_ids = self._encode(suffix_text)
                    scope_ids = self._encode(QUESTION_HEADER + suffix_text)
                    if (
                        not own_ids
                        or len(scope_ids) < len(own_ids)
                        or scope_ids[len(scope_ids) - len(own_ids) :] != own_ids
                    ):
                        raise UnsupportedCapability(
                            "question tokenization guard: header boundary changed tokenization"
                        )

                end_position = len(prefix_ids) + len(suffix_ids) + len(scope_ids) - 1
                if item.spec.multiple:
                    question_slots = [
                        (end_position - (total - 1 - token_index), option_index)
                        for option_index, (token_index, total) in enumerate(item.marker_tokens)
                    ]
                else:
                    question_slots = [(end_position, 0)]

                suffix_ids.extend(scope_ids)
                q_lens.append(len(scope_ids))
                for slot_position, option_index in question_slots:
                    slots.append(slot_position)
                    candidate_ids.append(list(item.candidate_ids))
                    slot_plans.append(
                        _SlotPlan(
                            question_index=question_index,
                            option_index=option_index,
                            groups=[list(group) for group in item.groups],
                            n_candidates=len(item.candidate_ids),
                        )
                    )

                if item.spec.qtype == "choice":
                    labels = list(item.labels)
                else:
                    labels = []
                criteria = (
                    list(item.spec.criteria) if item.spec.qtype == "score" else None
                )
                answer_plans.append(
                    _AnswerPlan(
                        qid=item.spec.qid,
                        qtype=item.spec.qtype,
                        multiple=item.spec.multiple,
                        labels=labels,
                        criteria=criteria,
                        slot_count=item.slot_count,
                    )
                )

            if any(a >= b for a, b in zip(slots, slots[1:])):
                raise UnsupportedCapability(
                    "set tokenization guard: slots are not strictly increasing"
                )
            set_rows.append(
                SetRow(
                    suffix_ids=suffix_ids,
                    q_lens=q_lens,
                    slots=slots,
                    candidate_ids=candidate_ids,
                    prefix_ids=prefix_ids,
                )
            )
            set_slot_plans.append(slot_plans)

        score_request = SetScoreRequest(
            sets=set_rows,
            prefix_ids=prefix_ids,
            state_tokens=len(prefix_ids),
            state_tokens_used=len(prefix_ids),
            state_truncated=False,
        )
        return score_request, _PlanState(sets=set_slot_plans, answers=answer_plans)

    # -- readout --------------------------------------------------------------
    def _temperature(self, bucket: str) -> float:
        if self.calibration is None:
            return 1.0
        return self.calibration.temperature(bucket)

    @staticmethod
    def _choice_bucket(count: int) -> str:
        if count <= 3:
            return "choice:small"
        if count <= 8:
            return "choice:mid"
        if count <= 26:
            return "choice:large"
        return "choice:inventory"

    @staticmethod
    def _group_scores(groups: list[list[int]], slot_logits: list[float]) -> list[float]:
        scores: list[float] = []
        for group in groups:
            best = float(slot_logits[group[0]])
            for position in group[1:]:
                value = float(slot_logits[position])
                if value > best:
                    best = value
            scores.append(best)
        return scores

    @staticmethod
    def _softmax(scores: list[float], temperature: float) -> list[float]:
        scaled = [score / temperature for score in scores]
        maximum = max(scaled)
        exps = [math.exp(value - maximum) for value in scaled]
        total = sum(exps)
        return [value / total for value in exps]

    def _calibrate_multiple(self, value: float) -> float:
        if self.calibration is None:
            return value
        return self.calibration.calibrate("multiple", value)

    def read(self, plan_state: _PlanState, logits: list[list[list[float]]]) -> Answers:
        if not isinstance(logits, (list, tuple)) or len(logits) != len(plan_state.sets):
            raise ValueError("logits do not match the planned set count")
        flat: list[tuple[_SlotPlan, Any]] = []
        for set_index, (slot_plans, set_logits) in enumerate(zip(plan_state.sets, logits)):
            if not isinstance(set_logits, (list, tuple)) or len(set_logits) != len(slot_plans):
                raise ValueError(f"logits for set {set_index} do not match the planned slot count")
            for slot_index, (slot_plan, slot_logits) in enumerate(zip(slot_plans, set_logits)):
                if not isinstance(slot_logits, (list, tuple)) or len(slot_logits) != slot_plan.n_candidates:
                    raise ValueError(
                        f"logits for set {set_index} slot {slot_index} do not match candidates"
                    )
                flat.append((slot_plan, slot_logits))

        total_slots = sum(answer.slot_count for answer in plan_state.answers)
        if total_slots != len(flat):
            raise ValueError("plan state slot count mismatch")

        answers: dict[str, dict[str, Any]] = {}
        cursor = 0
        for answer_plan in plan_state.answers:
            chunk = flat[cursor : cursor + answer_plan.slot_count]
            cursor += answer_plan.slot_count
            if len(chunk) != answer_plan.slot_count:
                raise ValueError("missing slot logits for an answer")

            if answer_plan.qtype == "noul":
                slot_plan, slot_logits = chunk[0]
                scores = self._group_scores(slot_plan.groups, slot_logits)
                probs = self._softmax(scores, self._temperature("noul"))
                answers[answer_plan.qid] = {"type": "noul", "noul": probs[0]}
                continue

            if answer_plan.multiple:
                values: list[float] = []
                for slot_plan, slot_logits in chunk:
                    scores = self._group_scores(slot_plan.groups, slot_logits)
                    probs = self._softmax(scores, 1.0)
                    values.append(self._calibrate_multiple(probs[0]))
                probabilities = {
                    label: value for label, value in zip(answer_plan.labels, values)
                }
                choices = [
                    label for label, value in zip(answer_plan.labels, values) if value >= 0.5
                ]
                answers[answer_plan.qid] = {
                    "type": "choice",
                    "choices": choices,
                    "probabilities": probabilities,
                }
                continue

            if answer_plan.qtype == "choice":
                slot_plan, slot_logits = chunk[0]
                scores = self._group_scores(slot_plan.groups, slot_logits)
                bucket = self._choice_bucket(len(answer_plan.labels))
                probs = self._softmax(scores, self._temperature(bucket))
                best = 0
                for index in range(1, len(probs)):
                    if probs[index] > probs[best]:
                        best = index
                probabilities = {
                    label: probs[index]
                    for index, label in enumerate(answer_plan.labels)
                }
                answers[answer_plan.qid] = {
                    "type": "choice",
                    "choice": answer_plan.labels[best],
                    "confidence": probs[best],
                    "probabilities": probabilities,
                }
                continue

            # score
            slot_plan, slot_logits = chunk[0]
            levels = len(answer_plan.criteria)
            scores = self._group_scores(slot_plan.groups, slot_logits)
            probs = self._softmax(scores, self._temperature(f"score:{levels}"))
            confidence = probs[0]
            for value in probs[1:]:
                if value > confidence:
                    confidence = value
            total = sum(probs)
            if total == 0.0:
                total = 1.0
            score = float(levels - 1)
            cumulative = 0.0
            for index, value in enumerate(probs):
                cumulative = cumulative + value / total
                if cumulative >= 0.5:
                    score = float(index)
                    break
            probabilities = {str(i): probs[i] for i in range(levels)}
            legend = {str(i): answer_plan.criteria[i] for i in range(levels)}
            answers[answer_plan.qid] = {
                "type": "score",
                "score": score,
                "confidence": confidence,
                "probabilities": probabilities,
                "legend": legend,
            }

        if cursor != len(flat):
            raise ValueError("logits contain unassigned slots")
        return Answers(answers)
