#!/usr/bin/env python3
"""Build a Qwen4 draft vocabulary from a public frequency table and Spanish catalogs.

Only the GGUF header, seed ranking and local gettext catalogs are needed.
See data/qwen4-draft/ for sources and expected hashes.
"""

import argparse
import gettext
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path

TRAIN = ("git", "gcc", "bash", "nvim", "tar", "diffutils", "sed", "nano")
BASE_SHA = "63222ae75b95f135ad2da4b1e4926fb14d019fd810122da6b7e3c8ae8f1caee1"
N = 248320


def checksum(b):
    return hashlib.sha256(b).hexdigest()


def validate(condition, msg):
    if not condition:
        raise ValueError(msg)


def read_ids(path, digest):
    b = path.read_bytes()
    validate(checksum(b) == digest, f"Unexpected reference file: {path}")
    v = [k for (k,) in struct.iter_unpack("<I", b)]
    validate(len(set(v)) == len(v) and max(v) < N, "Bad source token table")
    return v


def catalog(root):
    lines = set()
    for name in TRAIN:
        fn = root / (name + ".mo")
        with fn.open("rb") as f:
            strings = gettext.GNUTranslations(f)._catalog
        lines.update(x for k, x in strings.items() if k and isinstance(x, str) and x.strip())
    return lines


def build(stock, mandatory, counts, size, *, project=False):
    # Keep 90% of the slots for seed terms, active special tokens and raw bytes.
    # Top up with terms from the separate Spanish calibration data, then low IDs.
    ordered = dict.fromkeys(mandatory)
    target = size // 2 if project else size * 9 // 10
    for t in stock:
        if len(ordered) >= target:
            break
        ordered[t] = None
    n_seed = len(ordered)
    for t in sorted(counts, key=lambda x: (-counts[x], x)):
        if len(ordered) >= size:
            break
        ordered[t] = None
    n_es = len(ordered) - n_seed
    for t in (stock if project else range(N)):
        if len(ordered) >= size:
            break
        ordered[t] = None
    result = list(ordered)
    validate(len(result) == size and size % 4096 == 0, "Invalid table size")
    validate(
        set(result).issuperset(mandatory) and min(result) >= 0 and max(result) < N, "Bad table IDs"
    )
    return result, {"seed": n_seed, ("project" if project else "spanish"): n_es, "filler": size - n_es - n_seed}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--project", nargs="+", type=Path, help="explicit local UTF-8 code or dependency files")
    sources.add_argument("--seed", type=Path, help="AMD-XTX-Qwen4-Engine data/draft_vocab.u32")
    parser.add_argument("--locale-dir", type=Path, default=Path("/usr/share/locale/es/LC_MESSAGES"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    from gguf_reader import GGUFFile
    from strata_tokenizer import BYTE_TO_UNICODE, Tokenizer

    md = GGUFFile(args.gguf).metadata
    tok = Tokenizer.from_metadata(md)
    validate(tok.pre == "qwen4" and len(tok.tokens) == N, "Expected Qwen4 tokenizer")
    special = [
        i
        for i, (tag, s) in enumerate(zip(tok.token_types, tok.tokens))
        if tag in (2, 3, 4) and not s.startswith("[PAD")
    ]
    byte_ids = sorted(tok.ids[s] for s in BYTE_TO_UNICODE.values())
    validate(
        byte_ids == list(range(256)) and special == list(range(248044, 248077)),
        "Unexpected control/byte vocabulary",
    )
    validate(tok.tokens[248044] == "<|endoftext|>", "Unexpected stop token")
    fingerprint = checksum(json.dumps(tok.tokens, ensure_ascii=False).encode("utf-8"))
    validate(
        fingerprint == "49d2b7a591524ed8445681d348f965ed46110e5717924418e866a378bd0b8ed0",
        "Qwen4 token IDs differ",
    )
    if args.project:
        base = Path(__file__).resolve().parents[1] / "data/qwen4-draft/qwen4-code-es-40960.u32"
        stock = read_ids(base, "958b6b2aaf4e5eda5f8638b1fe1b14d37b5455f8237ec3c2f1851d70b599c123")
        counts = Counter()
        for source in args.project:
            counts.update(tok.encode(source.read_text(encoding="utf-8")))
        validate(bool(counts), "Empty project sample")
        for size in (8192, 16384):
            ordered, info = build(stock, special + byte_ids, counts, size, project=True)
            path = args.out / f"qwen4-project-{size}.u32"
            payload = struct.pack(f"<{size}I", *ordered)
            path.write_bytes(payload)
            print(path.name, info, checksum(payload))
        return
    stock = read_ids(args.seed, BASE_SHA)
    counts = Counter()
    for message in sorted(catalog(args.locale_dir)):
        counts.update(tok.encode(message))
    for size in (40960, 81920):
        ordered, info = build(stock, special + byte_ids, counts, size)
        payload = struct.pack(f"<{size}I", *ordered)
        path = args.out / f"qwen4-code-es-{size}.u32"
        path.write_bytes(payload)
        print(path.name, info, checksum(payload))


if __name__ == "__main__":
    main()
