"""Shared synthetic helpers for SETSCORE and d1 adapter tests (not a test module).

Nothing here imports ``tokenizers`` at import time.  Real-tokenizer tests skip
unless the tokenizer extension is installed and ``TINTERO_D1_MODEL_DIR`` is set
and points at a directory containing the tokenizer/config files.
"""

from __future__ import annotations

import copy
import importlib.util
import os
from pathlib import Path

SYN_BOS_ID = 9000
SYN_IM_START_ID = 9001
SYN_IM_END_ID = 9002
SYN_THINK_ID = 9003
SYN_ENDTHINK_ID = 9004
SYN_IMAGE_ID = 9005

D1_TINY_CONFIG = {
    "bos_token_id": SYN_BOS_ID,
    "d1_codes": 2,
    "d1_attention": "set",
    "d1_numbers": True,
    "d1_set_size": 16,
}

# Synthetic calibration with a non-trivial monotone multiple table (not d1-2B's).
D1_TINY_CALIBRATION = {
    "default": 2.0,
    "temperatures": {},
    "tables": {
        "multiple": [
            [0.0, 0.0],
            [0.25, 0.15],
            [0.5, 0.5],
            [0.75, 0.85],
            [1.0, 1.0],
        ]
    },
}


def tokenizers_available() -> bool:
    return importlib.util.find_spec("tokenizers") is not None


def d1_model_dir() -> str | None:
    return os.environ.get("TINTERO_D1_MODEL_DIR") or None


def real_d1_available() -> bool:
    if not tokenizers_available():
        return False
    raw = d1_model_dir()
    if not raw:
        return False
    root = Path(raw)
    return all((root / name).is_file() for name in ("tokenizer.json", "config.json"))


class _Encoding:
    def __init__(self, ids, offsets):
        self.ids = ids
        self.offsets = offsets
        self.tokens = [str(i) for i in ids]


class _AddedToken:
    def __init__(self, content: str, special: bool = True):
        self.content = content
        self.special = special

    def __str__(self) -> str:
        return self.content


_SPECIALS = {
    "<|bos_syn|>": SYN_BOS_ID,
    "<|im_start|>": SYN_IM_START_ID,
    "<|im_end|>": SYN_IM_END_ID,
    "<think>": SYN_THINK_ID,
    "</think>": SYN_ENDTHINK_ID,
    "<|image_syn|>": SYN_IMAGE_ID,
}
_SPECIALS_BY_ID = {i: s for s, i in _SPECIALS.items()}

_WORDS = {
    "yes": 50,
    "Yes": 51,
    "no": 52,
    "No": 53,
    "NO": 54,
}
_WORDS_BY_ID = {i: s for s, i in _WORDS.items()}

_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
_LETTER_IDS = {c: 100 + i for i, c in enumerate(_LETTERS)}
_LETTER_BY_ID = {i: c for c, i in _LETTER_IDS.items()}
_PAIR_IDS = {
    a + b: 300 + 26 * i + j for i, a in enumerate(_LETTERS) for j, b in enumerate(_LETTERS)
}
_PAIR_BY_ID = {i: p for p, i in _PAIR_IDS.items()}
_DIGIT_IDS = {str(d): 70 + d for d in range(10)}
_DIGIT_BY_ID = {i: str(d) for d, i in _DIGIT_IDS.items()}
_PUNCT = {":": 80, " ": 81, "\n": 82, '"': 83, ",": 84, "_": 85, "-": 86}


class TinyD1Tokenizer:
    """Deterministic tiny tokenizer with d1-ish single-token forms and offsets.

    Uppercase letters A-Z, uppercase pairs AA-ZZ, digits, yes/Yes/no/No/NO and
    the d1 special tokens are single tokens; other characters map to one token
    each.  ``YES`` is not one token, matching the reference dropping it.
    """

    bos_token = "<|bos_syn|>"

    def __init__(self, *, pairs: bool = True):
        self._pair_ids = dict(_PAIR_IDS) if pairs else {}
        self._pair_by_id = dict(_PAIR_BY_ID) if pairs else {}
        specials = sorted(_SPECIALS.items(), key=lambda kv: -len(kv[0]))
        multi = sorted(
            [(w, i) for w, i in _WORDS.items() if len(w) > 1],
            key=lambda kv: -len(kv[0]),
        )
        self._tokens = []
        for text, tid in specials:
            self._tokens.append((text, tid))
        for text, tid in sorted(self._pair_ids.items(), key=lambda kv: -len(kv[0])):
            self._tokens.append((text, tid))
        for text, tid in multi:
            self._tokens.append((text, tid))

    def get_added_tokens_decoder(self):
        return {i: _AddedToken(s, True) for i, s in _SPECIALS_BY_ID.items()}

    @property
    def all_special_tokens(self):
        return list(_SPECIALS)

    def id_to_token(self, tid: int):
        if tid in _SPECIALS_BY_ID:
            return _SPECIALS_BY_ID[tid]
        if tid in _WORDS_BY_ID:
            return _WORDS_BY_ID[tid]
        if tid in _LETTER_BY_ID:
            return _LETTER_BY_ID[tid]
        if tid in self._pair_by_id:
            return self._pair_by_id[tid]
        if tid in _DIGIT_BY_ID:
            return _DIGIT_BY_ID[tid]
        for ch, cid in _PUNCT.items():
            if cid == tid:
                return ch
        if 1000 <= tid <= 1000 + 0x110000:
            try:
                return chr(tid - 1000)
            except ValueError:
                return None
        return None

    def encode(self, text: str, add_special_tokens: bool = False):
        ids: list[int] = []
        offsets: list[tuple[int, int]] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for tok, tid in self._tokens:
                if text.startswith(tok, i):
                    ids.append(tid)
                    offsets.append((i, i + len(tok)))
                    i += len(tok)
                    matched = True
                    break
            if matched:
                continue
            ch = text[i]
            if ch in _LETTER_IDS:
                tid = _LETTER_IDS[ch]
            elif ch in _DIGIT_IDS:
                tid = _DIGIT_IDS[ch]
            elif ch in _PUNCT:
                tid = _PUNCT[ch]
            else:
                tid = 1000 + ord(ch)
            ids.append(tid)
            offsets.append((i, i + 1))
            i += 1
        return _Encoding(ids, offsets)

    def decode(self, ids, skip_special_tokens: bool = False):
        out = []
        for tid in ids:
            tok = self.id_to_token(int(tid))
            out.append("" if tok is None else tok)
        return "".join(out)


def make_tiny_d1_config(**overrides):
    cfg = copy.deepcopy(D1_TINY_CONFIG)
    cfg.update(overrides)
    return cfg


def make_tiny_d1_calibration(**overrides):
    cal = copy.deepcopy(D1_TINY_CALIBRATION)
    cal.update(overrides)
    return cal


def make_tiny_d1_adapter(*, config=None, calibration=None, tokenizer=None, limits=None):
    from serve.systemone.adapters.d1 import D1Adapter

    return D1Adapter(
        None,
        tokenizer=TinyD1Tokenizer() if tokenizer is None else tokenizer,
        config=make_tiny_d1_config() if config is None else config,
        calibration=make_tiny_d1_calibration() if calibration is None else calibration,
        limits=limits,
    )
