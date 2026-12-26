"""Generate exact-length token fixtures using the DMix tokenizer, offline."""
import argparse
import hashlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools/nemochonk"))
from bench_context import Tokenizer, chat, prompt


def code(tok, n):
    start = tok.encode(chat("").removesuffix("[/INST]"), parse_special=True)
    body = "".join(f"def step_{i}(x):\n    return (x + {17*i+9}) % 255\n\n" for i in range(600))
    end = tok.encode("\nWrite a Python function that applies step_1 through step_5 in order. "
                     "Output only code.[/INST]", parse_special=True)
    return start + tok.encode(body, parse_special=False)[:n-len(start)-len(end)] + end


def fixtures():
    yield prompt, 2047, 8, "ABCEK"
    yield prompt, 2048, 8, "AC"
    yield prompt, 2049, 8, "ABCDEFKML"
    for make, order in [(code, "ABCDEFKML"), (prompt, "ALMKFEDCB")]:
        yield make, 64*128, 48, order+order[::-1]
    yield prompt, 64000, 48, "ABCDKLLKDCBA"


def followup():
    # Re-test the fastest 8 Ki pair at 64k. Give code room to finish.
    yield prompt, 2049, 8, "ACM"
    yield code, 8192, 256, "ACMMCA"
    yield prompt, 64000, 48, "ACMMCA"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--followup", action="store_true")
    args = parser.parse_args()
    tokenizer = Tokenizer.from_gguf(args.model)
    for make, size, limit, order in (followup() if args.followup else fixtures()):
        ids = make(tokenizer, size)
        assert len(ids) == size and min(ids) >= 0 and max(ids) < 262144
        print(size, limit, order, *ids)
        h = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        print(make.__name__, size, order, h, file=sys.stderr)
