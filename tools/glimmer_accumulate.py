"""Grow a Glimmer conversation to a 500K window and probe early references at each turn."""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.glimmer import GGUFFile, GlimmerParser, GlimmerTemplate, Tokenizer
from tools.glimmer_agents import FairLock, generate, resident

REFERENCES = [
    ("Northwind", "MANGO-7439"),
    ("Highland", "JASPER-2571"),
    ("Seaside", "BIRCH-8316"),
    ("Evergreen", "VIOLET-5168"),
    ("Firelight", "CORAL-3902"),
]


def targets(context, tokens):
    return [min(turn * context // 5, context - tokens) for turn in range(1, 6)]


def extend(ids, filler, query, target):
    gap = target - len(ids) - len(query)
    if gap < 0:
        raise ValueError("insufficient space for the next turn")
    ids.extend((filler * (gap // len(filler) + 1))[:gap])
    ids.extend(query)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--draft")
    parser.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--context", type=int, default=500000)
    parser.add_argument("--tokens", type=int, default=256)
    parser.add_argument("--distinct", action="store_true", help="ask for a different early code each turn")
    parser.add_argument("--probe", action="store_true", help="run a second short request during each prefill")
    args = parser.parse_args()
    if not 4096 <= args.context <= 500000 or not 1 <= args.tokens <= args.context // 10:
        parser.error("use 4096 to 500000 context positions and reserve up to 10% for output")
    meta = GGUFFile(args.model).metadata
    tokenizer = Tokenizer.from_metadata(meta)
    template = GlimmerTemplate(meta, tokenizer)
    start, end = template.render([{"role": "user", "content": "PLACEHOLDER"}]).split("PLACEHOLDER")

    def encode(text):
        return tokenizer.encode(text, parse_special=True)

    refs = REFERENCES if args.distinct else REFERENCES[:1]
    ids = encode(start + "".join(f"Project {name} has reference code {code}. Remember this code.\n"
                                 for name, code in refs))
    filler = encode("The weekly inventory report lists routine deliveries of paper, pencils and envelopes.\n")
    cmd = [args.model, str(args.context)]
    if args.draft:
        cmd.extend([args.draft, "15"])
    slots = 2 if args.probe else 1
    env = dict(os.environ, TINTERO_GLIMMER_MAX_PREFILL="120000", TINTERO_GLIMMER_PARALLEL=str(slots))
    with resident(args.exe, cmd, env) as engine, ThreadPoolExecutor(max_workers=1) as worker:
        if engine.info.get("max_prefill") != 120000 or (engine.multi or 1) != slots:
            raise RuntimeError("engine lacks the requested prefill guard or slots")
        fifo = FairLock(slots)
        for turn, target in enumerate(targets(args.context, args.tokens), 1):
            name, code = refs[(turn - 1) % len(refs)]
            query = encode(f"\nWhat is the reference code for Project {name}? Reply only with the code." + end)
            extend(ids, filler, query, target)
            future = worker.submit(generate, engine, fifo, ids, args.tokens)
            if args.probe:
                time.sleep(1)
                short = encode(start + f"Write the sum of {turn} and 10 as a numeral." + end)
                _, probe = generate(engine, fifo, short, 32)
                print(json.dumps(dict(probe, probe=turn, before_long_finished=not future.done())), flush=True)
            tokens, stats = future.result()
            answer = "".join(e.text for e in GlimmerParser().feed(tokenizer.decode(tokens))).strip()
            print(json.dumps(dict(stats, turn=turn, exact=answer == code,
                                  decode_tps=1000 * (len(tokens) - 1) / stats["decode_ms"]
                                  if stats["decode_ms"] else None)), flush=True)
            ids.extend(tokens)
            if turn < 5:
                if stats["finish"] != "stop":
                    ids.extend(encode("<|eot|>"))
                ids.extend(encode("<|start|>user<|message|>"))

        # Early EOS leaves some of the output reservation unused. Exercise
        # the very last position separately without scoring this synthetic tail.
        if len(ids) < args.context:
            extend(ids, filler, [], args.context - 1)
            _, stats = generate(engine, fifo, ids, 1)
            print(json.dumps(dict(stats, boundary=args.context)), flush=True)


if __name__ == "__main__":
    main()
