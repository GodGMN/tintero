"""Run exact-length greedy prompts with resident experts and verify full-prefix replay."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from bench import Tokenizer, chat, native, read_line


def prompt(tok, size):
    start = tok.encode(chat("").removesuffix("[/INST]"), parse_special=True)
    records = "".join(f"El registro {i:06d} contiene el número {i*11+23}.\n" for i in range(size//6))
    filler = tok.encode(records, parse_special=False)
    end = tok.encode("\n¿Qué número contiene el registro 000052? Responde solo con el número.[/INST]",
                     parse_special=True)
    n = size - len(start) - len(end)
    if not 0 <= n <= len(filler):
        raise ValueError(f"Cannot construct {size}-token prompt")
    return start + filler[:n] + end


def run(args):
    tok = Tokenizer.from_gguf(args.model)
    refs = {}
    if args.reference:
        refs = {r["size"]: r for r in map(json.loads, args.reference.read_text().splitlines())}
    cmd = [str(args.exe.resolve()), "--model", str(args.model), "--serve", "--max-context", str(args.context),
           "--chunk", str(args.chunk)]
    with args.out.open("x") as log, subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                     text=True) as proc:
        try:
            while read_line(proc)[0] != "READY":
                pass
            for size in args.sizes:
                ids = prompt(tok, size)
                digest = hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()
                tokens, pp, tg, info = native(proc, ids, args.limit)
                done = info["done"]
                if not tokens or done[5] == "cancel" or float(done[11]) or done[9] != done[10]:
                    raise ValueError(f"Empty result, cancelled or nonresident run at {size}")
                result = dict(size=size, prompt_sha256=digest, output=tokens, stop=done[5])
                if args.reference and any(refs[size][k] != v for k, v in result.items()):
                    raise ValueError(f"Parity failure at {size}")
                replay, _, _, extra = native(proc, ids, args.limit, expected_reuse=size)
                if replay != tokens or extra["done"][5] != done[5] or float(extra["done"][11]):
                    raise ValueError(f"Replay failure at {size}")
                result.update(pp_ms=pp, tg_ms=tg, context=args.context, chunk=args.chunk,
                              text=tok.decode(tokens), replay=True)
                print(json.dumps(result), file=log, flush=True)
                print(size, len(tokens), pp, tg, result["text"][:150], flush=True)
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
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=512)
    parser.add_argument("--limit", type=int, default=32)
    parser.add_argument("--sizes", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.limit < 1 or max(args.sizes) + args.limit > args.context:
        parser.error("leave room for the generated tokens in the context")
    run(args)
