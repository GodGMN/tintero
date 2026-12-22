"""Measure sequential or concurrent synthetic agent traces on a resident Glimmer process."""
import argparse
import hashlib
import json
import os
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import FairLock, StrataEngine
from tools.glimmer import CASES, GGUFFile, GlimmerTemplate, Tokenizer


@contextmanager
def resident(exe, command, env):
    engine = StrataEngine(exe, command, env=env)
    with engine.proc:
        try:
            yield engine
        finally:
            engine.shutdown()


def generate(engine, fifo, prompt, limit, *embeddings):
    start = time.monotonic()
    fifo.acquire(units=1)
    try:
        acquired = time.monotonic()
        tokens = []
        for token in engine.generate(prompt, limit, {}, threading.Event(), *embeddings):
            if token is not None:
                if not tokens:
                    first = time.monotonic()
                tokens.append(token)
        end = time.monotonic()
        stats = engine.last.copy()
    finally:
        fifo.release(units=1)
    if (not tokens or stats["generated"] != len(tokens) or stats["prompt_tokens"] != len(prompt)
            or stats["finish"] not in ("length", "stop") or not 0 <= stats["reused"] <= len(prompt)):
        raise RuntimeError(f"incomplete generation: {stats}")
    return tokens, dict(stats, prefill_tokens=len(prompt) - stats["reused"],
                        queue_ms=(acquired - start) * 1000, first_ms=(first - start) * 1000,
                        wall_ms=(end - start) * 1000,
                        output_sha256=hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


def run(engine, seeds, args):
    fifo = FairLock(getattr(engine, "multi", 0) or 1)
    barrier = threading.Barrier(len(seeds)) if args.mode == "concurrent" else None

    def agent(index):
        seed = seeds[index]
        prompt = []
        rows = []
        if barrier:
            barrier.wait()
        for turn in range(args.turns):
            count = args.append if turn else args.length
            prompt.extend((seed * (count // len(seed) + 1))[:count])
            tokens, stats = generate(engine, fifo, prompt, args.tokens)
            row = dict(agent=index, turn=turn, **stats)
            print(json.dumps(row), flush=True)
            rows.append(row)
            prompt.extend(tokens)
        return rows

    start = time.monotonic()
    if barrier:
        with ThreadPoolExecutor(max_workers=len(seeds)) as workers:
            groups = list(workers.map(agent, range(len(seeds))))
    else:
        groups = [agent(i) for i in range(len(seeds))]
    elapsed = time.monotonic() - start
    rows = [r for group in groups for r in group]
    return {"shared_rounds_per_request": [r.get("shared_rounds", 0) for r in rows],
            "wall_s": elapsed, "generated": sum(r["generated"] for r in rows),
            "reused": sum(r["reused"] for r in rows), "prefill_tokens": sum(r["prefill_tokens"] for r in rows),
            "max_queue_ms": max(r["queue_ms"] for r in rows), "max_first_ms": max(r["first_ms"] for r in rows),
            "prompt_ms": sum(r["prompt_ms"] for r in rows), "decode_ms": sum(r["decode_ms"] for r in rows)}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, choices=range(1, 16), default=15)
    parser.add_argument("--mode", choices=["sequential", "concurrent"], default="sequential")
    parser.add_argument("--agents", type=int, default=2)
    parser.add_argument("--parallel", type=int, choices=range(1, 5), default=1, help="resident GPU slots")
    parser.add_argument("--turns", type=int, default=2)
    parser.add_argument("--context", type=int, default=500000)
    parser.add_argument("--length", type=int, default=4096, help="first prompt tokens per agent")
    parser.add_argument("--append", type=int, default=128, help="extra input after each answer")
    parser.add_argument("--tokens", type=int, default=96, help="maximum output per turn")
    args = parser.parse_args(argv)
    if not 1 <= args.agents <= len(CASES) or min(args.turns, args.tokens, args.length, args.append) < 1:
        parser.error(f"use 1 to {len(CASES)} agents and positive lengths and turns")
    longest = args.length + (args.turns - 1) * (args.tokens + args.append)
    if longest + args.tokens > args.context or args.context > 500000:
        parser.error("leave room for all inputs and outputs within a context of at most 500000 tokens")
    if args.length > 120000 or (args.turns > 1 and args.append + args.tokens > 120000):
        parser.error("a turn exceeds 120000 prefill tokens before block alignment")
    args.needs_limit = longest > 120000
    return args


def main():
    args = parse_args()
    meta = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(meta)
    template = GlimmerTemplate(meta, tokenizer)
    seeds = []
    for i, task in enumerate(list(CASES.values())[:args.agents]):
        text = template.render([{"role": "user", "content": task}])
        seeds.append(tokenizer.encode(f"Agent {i}\n" + text, parse_special=True))
    command = [args.model, str(args.context)]
    if args.draft:
        command.extend([args.draft, str(args.width)])
    env = dict(os.environ, TINTERO_GLIMMER_PARALLEL=str(args.parallel))
    # Older builds can run matched controls if even a cold prompt fits.
    if args.needs_limit:
        limit = int(env.get("TINTERO_GLIMMER_MAX_PREFILL", "0")) or 120000
        env["TINTERO_GLIMMER_MAX_PREFILL"] = str(min(limit, 120000))
    flags = {k: v for k, v in env.items() if k.startswith("TINTERO_GLIMMER_")}
    print(json.dumps({"config": vars(args), "env": flags}), flush=True)
    with resident(args.exe, command, env) as engine:
        if (engine.multi or 1) != args.parallel:
            raise RuntimeError("engine did not enable the requested number of slots")
        if args.needs_limit and not 0 < engine.info.get("max_prefill", 0) <= 120000:
            raise RuntimeError("long histories require an engine with a 120000-token prefill guard")
        generate(engine, FairLock(), [1] * min(128, args.length), min(args.tokens, 16))
        print(json.dumps({"summary": run(engine, seeds, args)}), flush=True)


if __name__ == "__main__":
    main()
