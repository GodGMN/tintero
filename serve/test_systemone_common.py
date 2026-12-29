"""Shared helpers for the System One unittest files (not a test module itself).

Nothing here imports pytest, ``tokenizers``, ``transformers`` or decider-ai at
import time: the core tests run in a clean CI venv with only
``docker/requirements.txt`` installed.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import os
import string
from pathlib import Path

DEFAULT_MODEL_DIR = "/mnt/pny/Modelos/decider-2b-v12"

TINY_CONFIG = {
    "temperature": 2.0,
    "temperature_by_type": {"choice": 2.0, "noul": 0.5, "score": 1.0},
    "layout": "plain",
    "neutralize_none": False,
    "isolated_levels": True,
    "version": "tiny-v1",
}

PINNED_TEMPERATURE_CONFIG = {
    "temperature": 2.515,
    "temperature_by_type": {"choice": 2.465, "noul": 0.05, "score": 2.833},
    "layout": "plain",
    "neutralize_none": False,
    "isolated_levels": True,
    "version": "2b-v11",
}

_U = string.ascii_uppercase
_SINGLE = {c: i + 1 for i, c in enumerate(_U)}
_PAIRS = {a + b: 27 + i for i, (a, b) in enumerate((a + b for a in _U for b in _U))}


class _TinyEncoding:
    def __init__(self, ids):
        self.ids = ids


class TinyTokenizer:
    """Deterministic character-level tokenizer for core tests (no extensions).

    Uppercase single letters and two-letter uppercase combinations are single
    tokens in the exact order decider.prompt.label_table needs (A..J first for
    narrow labels, then two-letter labels up to 255).  All other characters
    encode to one deterministic id >= 1000.
    """

    def encode(self, text, add_special_tokens=False):
        ids = []
        i = 0
        n = len(text)
        while i < n:
            ch = text[i]
            if i + 1 < n:
                pair = text[i : i + 2]
                if pair in _PAIRS:
                    ids.append(_PAIRS[pair])
                    i += 2
                    continue
            if ch in _SINGLE:
                ids.append(_SINGLE[ch])
            else:
                ids.append(1000 + ord(ch))
            i += 1
        return _TinyEncoding(ids)


def model_dir() -> str:
    return (
        os.environ.get("TINTERO_SYSTEMONE_MODEL_DIR")
        or os.environ.get("DECIDER_MODEL")
        or DEFAULT_MODEL_DIR
    )


def tokenizers_available() -> bool:
    return importlib.util.find_spec("tokenizers") is not None


def transformers_available() -> bool:
    return importlib.util.find_spec("transformers") is not None


def make_tiny_adapter(*, config=None, limits=None, tokenizer=None, version=None):
    from serve.systemone.adapters.decider import DeciderAdapter

    cfg = copy.deepcopy(TINY_CONFIG if config is None else config)
    if version is not None:
        cfg["version"] = version
    return DeciderAdapter(
        None,
        tokenizer=TinyTokenizer() if tokenizer is None else tokenizer,
        config=cfg,
        limits=limits,
    )


def make_adapter():
    from serve.systemone.adapters.decider import DeciderAdapter

    return DeciderAdapter(model_dir())


def make_temp_model_dir(base: Path, config: dict) -> Path:
    """Create a model dir with symlinks to the pinned tokenizer and a custom config."""
    src = Path(model_dir())
    base.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer.json", "tokenizer_config.json"):
        target = src / name
        link = base / name
        if not link.exists() and target.exists():
            link.symlink_to(target)
    (base / "decider_config.json").write_text(
        json.dumps(config, ensure_ascii=False), encoding="utf-8"
    )
    return base
