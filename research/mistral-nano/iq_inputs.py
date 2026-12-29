"""Generate IQ calibration, warm-up and mirrored trials with the local GGUF."""
import hashlib
import sys
from pathlib import Path

from rad_inputs import Tokenizer, code, prompt, chat


def calibration(tok, n):
    head = tok.encode(chat("").removesuffix("[/INST]"), parse_special=True)
    records = "".join(f"Item {i} has coordinates ({i % 37}, {i * 3 - 25}).\n" for i in range(n//4))
    return head + tok.encode(records, parse_special=False)[:n-len(head)]


def fixtures():
    yield calibration, 512, 1, "T"
    yield calibration, 2048, 1, "U"
    yield prompt, 2049, 8, "ACEFIMJ"
    for make, n, limit, order in [(code, 8192, 256, "ACEFIMJ"),
                                   (prompt, 8192, 48, "AJMIFEC"),
                                   (prompt, 64000, 48, "AECFIMJ")]:
        yield make, n, limit, order + order[::-1]


if __name__ == "__main__":
    tokenizer = Tokenizer.from_gguf(Path(sys.argv[1]))
    for make, n, limit, order in fixtures():
        ids = make(tokenizer, n)
        assert len(ids) == n and min(ids) >= 0 and max(ids) < 262144
        print(n, limit, order, *ids)
        h = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
        print(make.__name__, n, order, h, file=sys.stderr)
