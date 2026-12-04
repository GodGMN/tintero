"""The streaming detokenizer (perf-review F-1): the incremental one emits exactly what the old re-decode did, token
by token, and its cost per token does not grow with the reply.

    python -m unittest serve.test_detok
"""
import json
import os
import random
import sys
import tempfile
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))

from serve.server import ByteTokenizer, Detokenizer  # noqa: E402

try:
    import strata_tokenizer as ST  # noqa: E402
except ImportError:
    ST = None


def find_tokenizer():
    cands = [os.environ.get("MAYA_TOKENIZER", "")]
    cands += [str(p) for p in ROOT.glob("packs/*/tokenizer")] + [str(p) for p in ROOT.glob("pack/*/tokenizer")]
    for c in cands:
        if c and (Path(c) / "vocab.json").exists():
            return Path(c)
    return None


def _b2u(raw: bytes) -> str:
    return "".join(ST.BYTE_TO_UNICODE[b] for b in raw)


def inkling_tokenizer():
    """Self-contained Inkling-style BPE tokenizer with partial UTF-8 merges and special tokens."""
    tokens = list(ST.BYTE_TO_UNICODE.values())
    token_types = [1] * len(tokens)
    merges = []

    def add_merge(left: str, right: str) -> str:
        merged = left + right
        if merged not in tokens:
            tokens.append(merged)
            token_types.append(1)
            merges.append(f"{left} {right}")
        return merged

    # Partial multi-byte UTF-8 prefixes so CJK and 4-byte emoji split across token boundaries.
    add_merge(_b2u(b"\xe4"), _b2u(b"\xbd"))  # first 2 bytes of '你' (E4 BD A0)
    add_merge(_b2u(b"\xe5"), _b2u(b"\xa5"))  # first 2 bytes of '好' (E5 A5 BD)
    p_emoji = add_merge(_b2u(b"\xf0"), _b2u(b"\x9f"))  # first 2 bytes of 4-byte emoji (🌊, 🦊, 👩)
    add_merge(p_emoji, _b2u(b"\x8c"))  # first 3 bytes of '🌊' (F0 9F 8C 8A)

    # Whole-word pieces for ignore_merges hits and fast 16K-token timing checks.
    for word in ("The", " quick", " brown", " fox", " jumps", " over", " the", " lazy", " dog", " and",
                 " ASCII", " code", " return", " def"):
        piece = _b2u(word.encode("utf-8"))
        if piece not in tokens:
            tokens.append(piece)
            token_types.append(1)

    for ctrl in ("<|message_user|>", "<|message_model|>", "<|content_text|>", "<|content_thinking|>",
                 "<|end_message|>", "<|content_model_end_sampling|>", "<|content_image|>", "<|unused_200054|>"):
        tokens.append(ctrl)
        token_types.append(3)

    tokens.append("<think>")
    token_types.append(4)

    return ST.Tokenizer(tokens, merges, token_types=token_types, pre="inkling")


class OldDetokenizer:
    """The pre-0.1.22 algorithm: re-decode every generated id, hold a trailing U+FFFD."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0

    def push(self, t):
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("\ufffd"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


class _DetokContract:
    def same_stream(self, ids):
        """The same text as the old re-decode, never behind it (the old one held complete characters too while
        the tail was an incomplete one; the new one holds only the incomplete bytes), and never ahead of what the
        ids so far decode to."""
        a, b = OldDetokenizer(self.tok), Detokenizer(self.tok)
        self.assertIsNotNone(b.inc)
        old = new = ""
        for i, t in enumerate(ids):
            old += a.push(t)
            new += b.push(t)
            self.assertTrue(new.startswith(old), f"token {i} ({t}): behind the old stream")
            self.assertTrue(self.tok.decode(ids[:i + 1]).startswith(new), f"token {i} ({t}): ahead of the ids")
        if not self.tok.decode(ids).endswith("\ufffd"):
            self.assertEqual(old, new)

    def test_text_with_split_characters(self):
        text = ("Grüße aus Zürich! 你好，世界。日本語のテキスト 🌊🦊👩‍💻 and ASCII code: def f(x): return x**2\n" * 40)
        self.same_stream(self.tok.encode(text))

    def test_random_ids_and_broken_bytes(self):
        rng = random.Random(5)
        n = len(self.tok.tokens)
        for _ in range(20):   # random ids: split and invalid UTF-8 sequences everywhere (no U+FFFD token itself)
            ids = [rng.randrange(n) for _ in range(300)]
            ids = [t for t in ids if "\ufffd" not in self.tok.decode([t], errors="replace")
                   or len(self.tok.token_bytes(t)) < 3]
            self.same_stream(ids)

    def test_constant_cost(self):
        ids = self.tok.encode("The quick brown fox jumps over the lazy dog. " * 2000)[:16384]
        d = Detokenizer(self.tok)
        for t in ids[:1024]:
            d.push(t)
        t0 = time.perf_counter()
        for t in ids[1024:1124]:
            d.push(t)
        early = time.perf_counter() - t0
        for t in ids[1124:16000]:
            d.push(t)
        t0 = time.perf_counter()
        for t in ids[16000:16100]:
            d.push(t)
        late = time.perf_counter() - t0
        self.assertLess(late / 100, 0.0002, "a token after 16K tokens costs more than 0.2 ms")
        self.assertLess(late, early * 5 + 0.002)


@unittest.skipUnless(ST, "optional regex is not installed")
class InklingDetok(_DetokContract, unittest.TestCase):
    """Self-contained Inkling tokenizer coverage: always runs in CI without local pack weights."""

    @classmethod
    def setUpClass(cls):
        cls.tok = inkling_tokenizer()

    def test_split_utf8_and_special_tokens(self):
        d = Detokenizer(self.tok)
        self.assertIsNotNone(d.inc)
        # 2-byte 'ü' (C3 BC), 3-byte '你' (E4 BD + A0), 4-byte '🦊' (F0 9F + A6 + 8A)
        parts = [
            (self.tok.ids[_b2u(b"\xc3")], ""),
            (self.tok.ids[_b2u(b"\xbc")], "ü"),
            (self.tok.ids[_b2u(b"\xe4\xbd")], ""),
            (self.tok.ids[_b2u(b"\xa0")], "你"),
            (self.tok.ids[_b2u(b"\xf0\x9f")], ""),
            (self.tok.ids[_b2u(b"\xa6")], ""),
            (self.tok.ids[_b2u(b"\x8a")], "🦊"),
            (self.tok.ids[_b2u(b"\xff")], "\ufffd"),
            (self.tok.ids["<|end_message|>"], "<|end_message|>"),
            (self.tok.ids["<think>"], "<think>"),
        ]
        for tid, expected in parts:
            self.assertEqual(d.push(tid), expected)

    def test_from_dir_and_aliases(self):
        tok = inkling_tokenizer()
        alias_id = tok.ids["<|content_thinking|>"]
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            (tdir / "vocab.json").write_text(json.dumps(tok.ids), encoding="utf-8")
            (tdir / "merges.txt").write_text(
                "\n".join(f"{a} {b}" for a, b in sorted(tok.ranks, key=tok.ranks.get)),
                encoding="utf-8",
            )
            (tdir / "token_type.json").write_text(json.dumps(tok.token_types), encoding="utf-8")
            (tdir / "tokenizer.json").write_text(
                json.dumps({"pre": "inkling", "aliases": {str(alias_id): "<think>"}}),
                encoding="utf-8",
            )
            loaded = ST.Tokenizer.from_dir(tdir)
        d = Detokenizer(loaded)
        self.assertEqual(d.push(alias_id), "<think>")
        text = "Grüße 你好 🌊🦊"
        self.assertEqual("".join(d.push(t) for t in loaded.encode(text)), text)


class DetokenizerFallback(unittest.TestCase):
    """Fallback path when a tokenizer does not expose token_bytes (e.g., ByteTokenizer)."""

    def test_holds_incomplete_utf8_bytes(self):
        tok = ByteTokenizer()
        d = Detokenizer(tok)
        self.assertIsNone(d.inc)
        text = "Grüße 你好 🦊"
        out = "".join(d.push(t) for t in tok.encode(text))
        self.assertEqual(out, text)


@unittest.skipIf(ST is None or find_tokenizer() is None, "no pack tokenizer here")
class Detok(_DetokContract, unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ST.Tokenizer.from_dir(find_tokenizer())


if __name__ == "__main__":
    unittest.main()
