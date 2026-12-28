"""Measure full prompts or the last 128 tokens after an empty synthetic KV prefix."""
import argparse
import json
import subprocess

from glimmer import CASES, GGUFFile, GlimmerTemplate, Tokenizer, draft_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, default=15)
    parser.add_argument("--tokens", type=int, default=96)
    parser.add_argument("--context", type=int, default=1048576)
    tail = parser.add_mutually_exclusive_group()
    tail.add_argument("--tail", action="store_true", help="time only the final 128 input tokens with zero KV history")
    tail.add_argument("--fixed-tail", action="store_true",
                      help="time the same first 128 input IDs at each position with zero KV history")
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 2048, 8192, 16384])
    args = parser.parse_args()
    if args.tokens < 2 or not all(0 < n <= args.context - args.tokens for n in args.lengths):
        parser.error("lengths must leave room for at least two generated tokens")
    metadata = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(metadata)
    template = GlimmerTemplate(metadata, tokenizer)
    prompt = template.render([{"role": "user", "content": CASES["python"]}])
    seed = tokenizer.encode(prompt, parse_special=True)
    cmd = [args.exe, args.model, str(args.context)]
    if args.draft:
        cmd.extend([args.draft, str(args.width)])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        for index, length in enumerate([min(128, args.lengths[0])] + args.lengths):
            prefix = max(0, length - 128) if args.tail or args.fixed_tail else 0
            start = 0 if args.fixed_tail else prefix
            ids = [seed[(start + i) % len(seed)] for i in range(length - prefix)]
            mode = f"2 {prefix}" if prefix else "1"
            print(args.tokens, mode, *ids, file=engine.stdin, flush=True)
            line = engine.stdout.readline()
            if not line:
                raise RuntimeError(f"engine stopped with {engine.wait()}")
            row = json.loads(line)
            if row.get("zero_prefix", 0) != prefix or len(row["tokens"]) != args.tokens:
                raise RuntimeError("engine did not complete the requested benchmark mode")
            if not index:
                continue
            if args.draft:
                row.update(draft_metrics([row]))
            row.update(length=length, zero_prefix=prefix, prompt_tokens=len(ids),
                       prefill_tps=1000 * len(ids) / row["prompt_ms"],
                       decode_tps=1000 * row["decode_tokens"] / row["decode_ms"])
            print(json.dumps(row), flush=True)
        engine.stdin.close()
        if engine.wait():
            raise RuntimeError(f"engine stopped with {engine.returncode}")


if __name__ == "__main__":
    main()
