"""Measure native Inkling throughput and greedy token parity with one model load per profile."""
import argparse
import json
import os
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from ik2_batch_decode import prompts


def wave(p, multi, inputs, limit):
    """Submit one simultaneous wave and wait for every request before reusing IDs."""
    tokens = [[] for _ in inputs]
    first = {}
    pending = set(range(len(inputs)))
    start = perf_counter()
    for i, ids in enumerate(inputs):
        tag = f" rid={i+1}" if multi else ""
        p.stdin.write(f"GEN {limit} temperature=0{tag} " + ",".join(map(str, ids)) + "\n")
    p.stdin.flush()
    while pending:
        line = p.stdout.readline()
        now = perf_counter()
        if not line:
            raise RuntimeError(f"server exited: {p.wait()}")
        fields = line.split()
        if not fields or fields[0] == "PP":
            continue
        if fields[0] not in ("T", "DONE"):
            raise RuntimeError(line)
        i = int(fields[1]) - 1 if multi else 0
        data = fields[2:] if multi else fields[1:]
        if i not in pending:
            raise RuntimeError(line)
        if fields[0] == "T":
            first.setdefault(i, now)
            tokens[i].append(int(data[0]))
        else:
            if len(tokens[i]) != int(data[0]) or len(tokens[i]) != limit or data[4] != "length":
                raise RuntimeError(f"incomplete generation: {line}")
            pending.remove(i)
            yield dict(index=i, ids=tokens[i], ttft_ms=1000 * (first[i] - start),
                       decode_tok_s=(limit - 1) / (now - first[i]), elapsed_s=now - start)


def measure(p, args, ids, n, reference, pass_number=1):
    results = []
    elapsed = 0
    for offset in range(0, args.count, n):
        group = list(wave(p, args.width > 1, ids[offset:offset+n], args.tokens))
        elapsed += max(r["elapsed_s"] for r in group)
        results.extend(sorted(group, key=lambda r: r["index"]))
    actual = [r["ids"] for r in results]
    mismatches = [i for i, seq in enumerate(actual) if reference is not None and seq != reference[i]]
    print(json.dumps(dict(width=args.width, draft=args.draft, concurrency=n, pass_number=pass_number,
                          requests=len(results),
                          tokens=args.tokens, draft_width=args.draft_width,
                          draft_probe=args.draft_probe, prompt_offset=args.prompt_offset,
                          aggregate_tok_s=args.tokens * len(results) / elapsed,
                          median_decode_tok_s=median(r["decode_tok_s"] for r in results),
                          median_ttft_ms=median(r["ttft_ms"] for r in results),
                          mismatches=mismatches if reference is not None else None, ids=actual)), flush=True)
    return actual


def levels(width, single_active=False):
    return [1] if single_active else [n for n in (1, 2, 4, 8) if n <= width]


def references(rows, args):
    """Match passes by load, allowing one baseline pass or a full repeated sweep."""
    width = None
    runs = {}
    single_active = getattr(args, "single_active", False)
    for ref in rows:
        if width is None:
            width = ref["width"]
        n = ref["concurrency"]
        if (ref["draft"] or ref["width"] != width or width not in (1, args.width)
                or ref.get("prompt_offset", 0) != args.prompt_offset
                or n not in levels(width, single_active) or len(ref["ids"]) != args.count or ref["tokens"] != args.tokens
                or any(len(seq) != args.tokens for seq in ref["ids"])):
            raise ValueError("incompatible reference run")
        passes = runs.setdefault(n, {})
        # Older logs contain one row per pass in measurement order.
        number = ref.get("pass_number", len(passes) + 1)
        if type(number) is not int or not 1 <= number <= args.repeat or number in passes:
            raise ValueError("invalid or duplicate reference pass")
        passes[number] = ref["ids"]
    if not runs or set(runs) != set(levels(width, single_active)):
        raise ValueError("incomplete reference sweep")
    single = all(set(passes) == {1} for passes in runs.values())
    if not single and any(len(passes) != args.repeat for passes in runs.values()):
        raise ValueError("expected one reference pass or a complete set of passes at each load")
    return {(n, i): runs[1 if width == 1 else n][1 if single else i]
            for n in levels(args.width, single_active) for i in range(1, args.repeat + 1)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", required=True)
    parser.add_argument("--preset", type=Path, required=True)
    parser.add_argument("--draft")
    parser.add_argument("--repeat", type=int, default=1, help="timed passes per load, each with a fresh warmup")
    parser.add_argument("--draft-width", type=int, choices=range(2, 9),
                        help="fix the verification window and disable adaptation")
    parser.add_argument("--draft-probe", type=int,
                        help="plain tokens before retrying adaptive speculation (single slot, 0 always probes)")
    parser.add_argument("--prompt-offset", type=int, default=0, help="first lesson index in the prompt corpus")
    parser.add_argument("--width", type=int, default=1)
    parser.add_argument("--single-active", action="store_true",
                        help="submit one request at a time without reducing the server slot count")
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--reference", type=Path, help="plain JSONL run with one slot or the same slot count")
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    if args.draft_width and not args.draft:
        parser.error("--draft-width requires --draft")
    if args.draft_probe is not None and (not args.draft or args.draft_width or args.width != 1
                                         or not 0 <= args.draft_probe <= 2**31 - 1):
        parser.error("--draft-probe requires a nonnegative int, --draft, one slot and adaptive width")
    cfg = json.loads(args.preset.read_text())
    ids = prompts(cfg["tokenizer"])
    group = 1 if args.single_active else args.width
    if (args.width not in (1, 2, 4, 8) or not group <= args.count <= len(ids)
            or not 0 <= args.prompt_offset <= len(ids) - args.count
            or args.count % group or args.tokens < 2):
        parser.error("use 1/2/4/8 slots, a wave multiple fitting the 32 prompts from the offset and >=2 tokens")
    warmup = ids[-args.width:]
    ids = ids[args.prompt_offset:args.prompt_offset + args.count]
    refs = {}
    if args.reference:
        with args.reference.open() as f:
            refs = references(map(json.loads, f), args)
    env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_")}
    env.update(cfg["env"], IK2_BATCH=str(args.width), TINTERO_SPEC_METRICS="1")
    if args.draft_width:
        env.update(IK2_DRAFT_ADAPT="0", IK2_DRAFT_WIDTH=str(args.draft_width))
    if args.draft_probe is not None:
        env.update(IK2_DRAFT_ADAPT="1", IK2_DRAFT_PROBE=str(args.draft_probe))
    cmd = [args.engine, "--serve", *cfg["args"]]
    if "--draft" in cmd:
        parser.error("use a target-only preset and supply --draft separately")
    if args.draft:
        cmd.extend(["--draft", args.draft])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, text=True) as p:
        try:
            for line in p.stdout:
                if line.startswith("READY "):
                    if (f"multi={args.width}" in line.split()) != (args.width > 1):
                        raise RuntimeError(line)
                    break
            else:
                raise RuntimeError(f"startup failed: {p.wait()}")
            baseline = None
            for n in levels(args.width, args.single_active):
                for i in range(1, args.repeat + 1):
                    list(wave(p, args.width > 1, warmup[-n:], 32))
                    reference = refs[n, i] if refs else baseline
                    actual = measure(p, args, ids, n, reference, i)
                    if not refs and baseline is None:
                        baseline = actual
        finally:
            if p.poll() is None:
                p.stdin.write("QUIT\n")
                p.stdin.close()
        if p.wait():
            raise RuntimeError(f"engine exited: {p.returncode}")


if __name__ == "__main__":
    main()
