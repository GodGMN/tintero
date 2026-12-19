"""Compare complete next-token logit vectors and verify speculative decoding on a real model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from glimmer import CASES, GGUFFile, GlimmerTemplate, Tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--reference", required=True, help="compiled tests/glimmer_logits.cpp")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--long", action="store_true", help="cross the 2048-token local attention window")
    args = parser.parse_args()
    metadata = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(metadata)
    template = GlimmerTemplate(metadata, tokenizer)
    prompts = {k: tokenizer.encode(template.render([{"role": "user", "content": text}]), parse_special=True)
               for k, text in CASES.items()}
    for name, text in (("capital", "The capital of France is"), ("code", "def add(a, b):\n    return a +")):
        prompts[name] = [metadata["tokenizer.ggml.bos_token_id"], *tokenizer.encode(text)]
    if args.long:
        prompts["window"] = prompts["python"] * 14
    lines = [" ".join(map(str, ids)) + "\n" for ids in prompts.values()]
    shape = (len(lines), len(tokenizer.tokens))
    ref = subprocess.check_output([args.reference, args.model], input="".join(lines).encode())
    reference = np.frombuffer(ref, dtype=np.float32).reshape(shape)

    def evaluate(draft, dump):
        cmd = [args.exe, args.model, "8192"]
        if draft:
            cmd.extend([draft, str(args.width)])
        requests = "".join("32 1 " + line for line in lines)
        result = subprocess.check_output(cmd, input=requests, text=True,
                                         env=dict(os.environ, TINTERO_GLIMMER_LOGITS=str(dump)))
        rows = [json.loads(line) for line in result.splitlines()]
        if len(rows) != len(lines) or any(len(row["tokens"]) != 32 for row in rows):
            raise RuntimeError("incomplete native generation")
        return np.fromfile(dump, dtype=np.float32).reshape(shape), [r["tokens"] for r in rows]

    with tempfile.TemporaryDirectory() as tmp:
        native, tokens = evaluate(None, Path(tmp)/"plain.bin")
        if args.draft:
            speculative, proposed = evaluate(args.draft, Path(tmp)/"draft.bin")
            np.testing.assert_array_equal(native, speculative)
            np.testing.assert_array_equal(tokens, proposed)
            print(f"Identical native greedy tokens with and without draft: {32*len(lines)}")
    ok = True
    for name, a, b in zip(prompts, reference, native):
        cosine = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        print(f"{name} n={len(prompts[name])} top={a.argmax()}/{b.argmax()} "
              f"cosine={cosine:.6f} max_abs={abs(a-b).max():.5f}")
        ok &= a.argmax() == b.argmax() and cosine > 0.99
    if not ok:
        raise SystemExit("logit comparison failed")


if __name__ == "__main__":
    main()
