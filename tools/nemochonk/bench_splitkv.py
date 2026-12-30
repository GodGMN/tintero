"""Measure resident NemoChonk decode and verify exact token parity across the sparse boundary."""
import argparse
import json
from pathlib import Path
import subprocess

from bench import Tokenizer, cases, chat, native, read_line
from profile_hip import sparse_prompt


def inputs(model, boundaries, extra=()):
    tok = Tokenizer.from_gguf(model)
    for name, text, limit in cases():
        yield name, tok.encode(chat(text), parse_special=True), limit
    yield sparse_prompt(tok)
    if boundaries:
        # Keep the same instruction at the end of each exact-length prompt.
        code = next(text for name, text, _ in cases() if name == "code")
        prefix = chat("").removesuffix("[/INST]")
        start = tok.encode(prefix, parse_special=True)
        end = tok.encode("\n" + code + "[/INST]", parse_special=True)
        filler = tok.encode(" Datos de prueba." * 4096, parse_special=False)
        sizes = [(n, 64) for n in (2046, 2047, 2048, 2049, 4032)]
        for size, limit in [*sizes, *extra]:
            ids = start + filler[:size-len(start)-len(end)] + end
            if len(ids) != size:
                raise ValueError("Unexpected prompt length")
            yield f"ctx{size}", ids, limit


def run(args):
    examples = list(inputs(args.model, args.boundaries))
    ref = None
    if args.reference:
        ref = [json.loads(line) for line in args.reference.read_text().splitlines()]
    cmd = [str(args.exe.resolve()), "--model", str(args.model), "--serve", "--max-context", "4096", "--chunk", "512"]
    with args.out.open("x") as log, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                     text=True) as proc:
        try:
            while read_line(proc)[0] != "READY":
                pass
            index = 0
            for iteration in range(2):
                for name, ids, limit in examples:
                    if iteration and (name == "warm" or name.startswith("ctx")):
                        continue
                    tokens, pp, tg, extra = native(proc, ids, limit)
                    row = dict(case=name, iteration=iteration, ids=ids, output=tokens, pp_ms=pp, tg_ms=tg, **extra)
                    print(json.dumps(row), file=log, flush=True)
                    print(iteration, name, len(ids), len(tokens), pp, tg, flush=True)
                    if ref is not None and (index >= len(ref) or any(
                            row[k] != ref[index][k] for k in ("case", "iteration", "ids", "output"))
                            or row["done"][5] != ref[index]["done"][5]):
                        raise ValueError(f"Parity failure for {name} in round {iteration}")
                    index += 1
            if ref is not None and len(ref) != index:
                raise ValueError("Reference has extra requests")
            if args.check_prefix:
                # The last measured request is the sparse retrieval prompt.
                # Restore its checkpoint after decode has advanced the KV position.
                # Skipped boundary cases still update the loop variables.
                ids = row["ids"]
                name = row["case"]
                limit = next(cap for label, _, cap in examples if label == name)
                replay, _, _, info = native(proc, ids, limit, expected_reuse=len(ids))
                if replay != tokens or info["done"][5] != row["done"][5] or info["done"][9:11] != row["done"][9:11]:
                    raise ValueError(f"Prefix restore changed the output or expert traffic for {name}")
                print("Verified prefix restore", name, len(ids), len(replay), flush=True)
                for force_logits in (True, False):
                    replay, _, _, info = native(proc, ids, limit, expected_reuse=len(ids), force_logits=force_logits)
                    if replay != tokens or info["done"][5] != row["done"][5]:
                        raise ValueError("Switching between full logits and greedy selection changed the output")
                print("Verified full logits and greedy selection on the same prefix", flush=True)
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        if proc.wait():
            raise RuntimeError(f"Engine exited with status {proc.returncode}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--boundaries", action="store_true")
    parser.add_argument("--check-prefix", action="store_true",
                        help="repeat the final sparse prompt outside the timed rounds and verify full reuse")
    run(parser.parse_args())
