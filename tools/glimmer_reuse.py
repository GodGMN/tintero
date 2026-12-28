"""Verify Glimmer resident cache hits against cold greedy generation."""
import argparse
import os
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
    parser.add_argument("--cancel-after", type=float, help="interrupt initial prefill after this many seconds and resume")
    parser.add_argument("--quick", action="store_true", help="skip additional cold controls for long prompts")
    args = parser.parse_args()
    if args.length < 256 or args.tokens < 1 or args.length + args.tokens + 47 > 1048576:
        parser.error("use at least 256 prompt tokens and leave room for the extension and output")
    if args.cancel_after is not None and args.cancel_after <= 0:
        parser.error("--cancel-after must be positive")
    meta = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(meta)
    text = GlimmerTemplate(meta, tokenizer).render([{"role": "user", "content": CASES["python"]}])
    seed = tokenizer.encode(text, parse_special=True)
    ids = (seed * (args.length // len(seed) + 1))[:args.length]
    cmd = [args.exe, "--serve", args.model, str(min(1048576, args.length + args.tokens + 1024))]
    if args.draft:
        cmd.extend([args.draft, str(args.width)])
    # Reuse is the default; drop the opt-out so this tests the shipped path. The cold
    # controls also rely on a one-token request evicting every earlier prompt.
    drop = {"TINTERO_GLIMMER_NO_REUSE", "TINTERO_GLIMMER_ARCHIVE_MIB", "TINTERO_GLIMMER_CHECKPOINT_STEP",
            "TINTERO_GLIMMER_MAX_PREFILL", "TINTERO_GLIMMER_PARALLEL", "TINTERO_PREFIX_PERSIST_DIR"}
    env = {k: v for k, v in os.environ.items() if k not in drop}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as engine:
        if not engine.stdout.readline().startswith("READY "):
            raise RuntimeError("startup failed")
        try:
            if args.cancel_after is not None:
                print("GEN", args.tokens, ",".join(map(str, ids)), file=engine.stdin, flush=True)
                time.sleep(args.cancel_after)
                print("STOP", file=engine.stdin, flush=True)
                line = engine.stdout.readline()
                if not line.startswith("DONE 0 ") or " cancel " not in line:
                    raise RuntimeError("expected prefill cancellation, adjust --cancel-after")
            cold, used, ms = generate(engine, ids, args.tokens)
            if args.cancel_after is not None and not 0 < used < len(ids):
                raise RuntimeError("interrupted prefill was not resumed")
            label = "resume" if args.cancel_after is not None else "cold"
            print(f"{label} n={len(ids)} reused={used} first_ms={ms:.2f}", flush=True)
            for _ in range(2):
                warm, used, ms = generate(engine, ids, args.tokens)
                print(f"repeat n={len(ids)} reused={used} first_ms={ms:.2f}", flush=True)
                if warm != cold or used != len(ids):
                    raise RuntimeError("repeated prompt mismatch")

            # An unrelated one-token prompt forces a cold control.
            def check_cold(prompt, expected):
                generate(engine, [(prompt[0] + 1) % len(tokenizer.tokens)], 1)
                control, baseline, _ = generate(engine, prompt, args.tokens)
                if expected != control or baseline:
                    raise RuntimeError("cold generation mismatch")

            def compare(name, prompt, minimum):
                warm, used, ms = generate(engine, prompt, args.tokens)
                print(f"{name} n={len(prompt)} reused={used} first_ms={ms:.2f}", flush=True)
                if used < minimum or (not minimum and used):
                    raise RuntimeError(f"{name} unexpected reuse count")
                if not args.quick:
                    check_cold(prompt, warm)

            if args.cancel_after is not None and not args.quick:
                check_cold(ids, cold)
            extended = ids + seed[:47]
            compare("append", extended, len(ids) // 128 * 128)
            changed = extended.copy()
            changed[-1] = (changed[-1] + 1) % len(tokenizer.tokens)
            compare("edit", changed, (len(changed) - 1) // 128 * 128)
            compare("truncate", changed[:-1], (len(changed) - 2) // 128 * 128)
            if not args.quick:
                if len(changed) > 2432:
                    # Rewind in small steps. Each individual change fits the
                    # ring slack, but together they exceed the retained history.
                    aligned = changed[:len(changed) // 128 * 128]
                    generate(engine, [(aligned[0] + 1) % len(tokenizer.tokens)], 1)
                    generate(engine, aligned, 1)
                    _, kept, _ = generate(engine, aligned[:-64], 1)
                    if not kept:
                        raise RuntimeError("expected first rewind to fit")
                    compare("evicted", aligned[:-128], 0)
                changed[0] = (changed[0] + 1) % len(tokenizer.tokens)
                compare("unrelated", changed, 0)
        finally:
            print("QUIT", file=engine.stdin, flush=True)
        if engine.wait():
            raise RuntimeError("engine exited with an error")


if __name__ == "__main__":
    main()
