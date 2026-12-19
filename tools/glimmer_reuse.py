"""Verify Glimmer resident cache hits against cold greedy generation."""
import argparse
import subprocess
import time

from glimmer import CASES, GGUFFile, GlimmerTemplate, Tokenizer


def generate(engine, ids, limit):
    start = time.monotonic()
    print("GEN", limit, ",".join(map(str, ids)), file=engine.stdin, flush=True)
    tokens = []
    for line in engine.stdout:
        fields = line.split()
        if fields[0] == "T":
            if not tokens:
                first_ms = (time.monotonic() - start) * 1000
            tokens.append(int(fields[1]))
        elif fields[0] == "DONE":
            if not tokens or int(fields[1]) != len(tokens) or fields[5] == "cancel":
                raise RuntimeError(line)
            return tokens, int(fields[8]), first_ms
        else:
            raise RuntimeError(line)
    raise RuntimeError("engine exited")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, default=15)
    parser.add_argument("--length", type=int, default=4231)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()
    if args.length < 256 or args.tokens < 1:
        parser.error("use at least 256 prompt tokens and one output token")
    meta = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(meta)
    text = GlimmerTemplate(meta, tokenizer).render([{"role": "user", "content": CASES["python"]}])
    seed = tokenizer.encode(text, parse_special=True)
    ids = (seed * (args.length // len(seed) + 1))[:args.length]
    cmd = [args.exe, "--serve", args.model, str(args.length + args.tokens + 1024)]
    if args.draft:
        cmd.extend([args.draft, str(args.width)])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        if not engine.stdout.readline().startswith("READY "):
            raise RuntimeError("startup failed")
        try:
            cold, used, ms = generate(engine, ids, args.tokens)
            print(f"cold n={len(ids)} reused={used} first_ms={ms:.2f}", flush=True)
            for _ in range(2):
                warm, used, ms = generate(engine, ids, args.tokens)
                print(f"repeat n={len(ids)} reused={used} first_ms={ms:.2f}", flush=True)
                if warm != cold or used != len(ids):
                    raise RuntimeError("repeated prompt mismatch")
            # Force an unrelated request before each control so the next
            # generation must read the entire prompt again.
            def compare(name, prompt, minimum):
                warm, used, ms = generate(engine, prompt, args.tokens)
                print(f"{name} n={len(prompt)} reused={used} first_ms={ms:.2f}", flush=True)
                generate(engine, [(prompt[0] + 1) % len(tokenizer.tokens)], 1)
                control, baseline, _ = generate(engine, prompt, args.tokens)
                if warm != control or used < minimum or baseline != 0:
                    raise RuntimeError(f"{name} cache mismatch")

            extended = ids + seed[:47]
            compare("append", extended, len(ids) // 128 * 128)
            changed = extended.copy()
            changed[-1] = (changed[-1] + 1) % len(tokenizer.tokens)
            compare("edit", changed, (len(changed) - 1) // 128 * 128)
            compare("truncate", changed[:-1], (len(changed) - 2) // 128 * 128)
            changed[0] = (changed[0] + 1) % len(tokenizer.tokens)
            compare("unrelated", changed, 0)
        finally:
            print("QUIT", file=engine.stdin, flush=True)
        if engine.wait():
            raise RuntimeError("engine exited with an error")


if __name__ == "__main__":
    main()
