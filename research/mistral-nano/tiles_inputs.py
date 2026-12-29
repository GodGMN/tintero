"""Independent calibration and the same four held-out fixtures as PROFILE.md."""
import hashlib
import sys
from pathlib import Path

from iq_inputs import Tokenizer, calibration, code, prompt

if __name__ == "__main__":
    tokenizer = Tokenizer.from_gguf(Path(sys.argv[1]))
    root = Path(sys.argv[2])
    expected = (Path(__file__).parent/"gpu/iq/prompts.txt").read_text().splitlines()[2:]
    with (root/"control.in").open("x") as control, (root/"trace.in").open("x") as trace:
        for i, (name, make, n, limit, order, replay) in enumerate([
                ("cal", calibration, 61952, 1, "P", None),
                ("warm", prompt, 2049, 8, "JKIB", "JB"),
                ("code", code, 8192, 256, "JKIBBIKJ", "JB"),
                ("records", prompt, 8192, 48, "JBIKKIBJ", "JB"),
                ("long", prompt, 64000, 48, "JKIBBIKJ", "JB")]):
            ids = make(tokenizer, n)
            digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
            if len(ids) != n or (i and digest != expected[i-1].split()[-1]):
                raise ValueError(f"{name} input changed")
            print(name, n, order, digest)
            print(name, n, limit, order, *ids, file=control)
            if replay:
                print(name, n, limit, replay, *ids, file=trace)
