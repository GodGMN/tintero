#!/usr/bin/env python3
"""Native Qwen4 KV benchmark. Run with an isolated, idle gfx1201 device."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import threading

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine, gguf_frontend
from tools.qwen4_batch_bench import generate

SIZES = (8, 32, 64, 120, 256, 500)
STAGES = (8, 32, 64, 120, 224, 256, 360, 464, 500)


def prompt_factory(model):
    tok, template = gguf_frontend(model)

    def enc(text):
        return tok.encode(text, parse_special=True)

    filler = enc("".join(f"Observation {i}: rain in sector {i % 43}, wind {i % 19} knots.\n"
                         for i in range(1024)))
    body = (filler * (512000 // len(filler) + 1))[:512000]
    rng = random.Random(314159)
    positions = [512] + [n for s in SIZES for n in (s * 512, s * 1024 - 1550)]
    keys = {p: str(rng.randrange(100000, 1000000)) for p in positions}
    for p, code in keys.items():
        ids = enc(f"\nIMPORTANT: Station S{p} has sample number {code}.\n")
        body[p:p + len(ids)] = ids

    def prompt(size, agent=0, independent=False):
        points = (512, size * 512, size * 1024 - 1550)
        # Agents branch inside the final chunk and request distinct permutations.
        if agent:
            points = ((points[2], points[0], points[1]), (points[1], points[2], points[0]),
                      tuple(reversed(points)))[agent - 1]
        names = ", ".join(f"S{p}" for p in points)
        question = (f"Report the sample numbers for stations {names} in order, numbers only. "
                    "Then list the integers from 1 to 100, separated by commas.")
        if agent:
            question = f"Agent {agent}. " + question
        text = f"Log {agent if independent else 0}.\nDOCUMENT\n{question}"
        rendered = template.render([dict(role="user", content=text)], enable_thinking=False)
        head, tail = map(enc, rendered.split("DOCUMENT"))
        ids = head + body[:size * 1024 - len(head) - len(tail)] + tail
        return ids, [keys[p] for p in points] if size in SIZES else []

    return prompt, tok


def measure(engine, args, size, agent, phase, limit):
    ids, expected = args.prompt(size, agent, args.independent)
    peak = int(args.vram.read_text())
    done = threading.Event()

    def sample():
        nonlocal peak
        while not done.is_set():
            peak = max(peak, int(args.vram.read_text()))
            done.wait(.025)

    monitor = threading.Thread(target=sample)
    monitor.start()
    try:
        r = generate(engine, ids, limit)
        stats = engine.last.copy()
    finally:
        done.set()
        monitor.join()
    if r["reread"] > 120000:
        raise RuntimeError("engine exceeded prefill limit")
    answer = args.tok.decode(r["ids"])
    codes = re.findall(r"(?<![S0-9])\d{6}(?!\d)", answer)
    row = dict(mode=args.mode, size=size, agent=agent, phase=phase, **stats,
               read=r["reread"], peak_mib=round(peak / 2**20, 1),
               ttft_ms=round((r["events"][0] - r["start"]) * 1000, 2),
               elapsed_ms=round((r["end"] - r["start"]) * 1000, 2),
               expected=expected, codes=codes, answer=answer[:90],
               digest=hashlib.sha256(str(r["ids"]).encode()).hexdigest())
    row.update(pp_tps=round(1000 * r["reread"] / max(.001, stats["prompt_ms"]), 2),
               decode_tps=round(1000 * (r["tokens"] - 1) / max(.001, stats["decode_ms"]), 2),
               correct=codes == expected if expected else None)
    print(json.dumps(row), flush=True)
    return r


def group(engine, args, size, width, phase, parallel):
    def work(i):
        return measure(engine, args, size, i, phase, 129)

    offset = args.log.stat().st_size
    if parallel:
        with ThreadPoolExecutor(width) as pool:
            rows = list(pool.map(work, range(width)))
    else:
        rows = list(map(work, range(width)))
    elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
    with args.log.open("rb") as f:
        f.seek(offset)
        trace = re.findall(rb"gpu_batch_width=(\d+)", f.read())
    print(json.dumps(dict(group=phase, size=size, width=width, mode=args.mode,
                          gpu_width=max(map(int, trace), default=1),
                          seconds=round(elapsed, 4), tps=round(sum(r["tokens"] for r in rows) / elapsed, 2),
                          overlap=max(r["events"][0] for r in rows) < min(r["events"][-1] for r in rows))),
          flush=True)
    return [r["ids"] for r in rows]


def divergence(a, b):
    """First mismatched token (one-based), including early stops."""
    if a == b:
        return None
    return next((i for i, (x, y) in enumerate(zip(a, b), 1) if x != y), min(len(a), len(b)) + 1)


def batch(engine, args, size):
    width = min(args.batch, engine.multi)
    if width < 2:
        return
    group(engine, args, size, width, "branches", True)
    for n in (2, 4):
        if n <= width:
            serial = group(engine, args, size, n, f"serial{n}", False)
            concurrent = group(engine, args, size, n, f"parallel{n}", True)
            different = [divergence(a, b) for a, b in zip(serial, concurrent)]
            print(json.dumps(dict(size=size, width=n, parity=[d is None for d in different],
                                  first_difference=different)), flush=True)


def run(args):
    args.prompt, args.tok = prompt_factory(args.model)
    env = dict(os.environ, TINTERO_QWEN4_KV=args.mode, TINTERO_QWEN4_PLE_VRAM_CACHE_MIB="512",
               TINTERO_QWEN4_PREFILL_CHUNK="2048", TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM="1",
               TINTERO_QWEN4_MAX_PREFILL="120000", TINTERO_QWEN4_BATCH=str(args.batch),
               TINTERO_QWEN4_SUFFIX_DRAFT=str(int(args.suffix)), TINTERO_QWEN4_MTP_STEPS="3",
               TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_SPEC_STATS="1")
    env.setdefault("TINTERO_QWEN4_MTP", "1")
    if args.batch > 1:
        env["TINTERO_QWEN4_BATCH_TRACE"] = "1"
    if args.archive:
        args.archive.mkdir(mode=0o700, parents=True, exist_ok=True)
        env.update(TINTERO_PREFIX_PERSIST_DIR=str(args.archive.resolve()),
                   TINTERO_PREFIX_PERSIST_MIB="16384", TINTERO_PREFIX_PERSIST_STEP="2048")
    with redirect_stdout(sys.stderr):
        config = ["--model", str(args.model), "--max-context", str(args.context)]
        engine = StrataEngine(str(args.engine.resolve()), config, log=str(args.log), env=env)
    try:
        print(json.dumps(dict(info=engine.info, mode=args.mode, suffix=args.suffix)), flush=True)
        if engine.info.get("max_prefill") != 120000:
            raise RuntimeError("rebuild the engine with TINTERO_QWEN4_MAX_PREFILL support")
        if args.admission:
            return
        if args.batch > 1 and engine.multi < 2:
            return
        generate(engine, args.tok.encode("Write a poem about solar power."), 32)
        if args.repeat_32k:
            measure(engine, args, 32, 0, "seed", 129)
            for _ in range(2):
                batch(engine, args, 32)
            return
        if args.control:
            for size, agent in args.control:
                # A disjoint prompt evicts the resident prefix between trials.
                generate(engine, args.tok.encode("Reset."), 1)
                result = measure(engine, args, size, agent, "control", 129)
                if result["reused"]:
                    raise RuntimeError("cold control unexpectedly reused a checkpoint")
            return
        if args.replay:
            for i in (0, 0, 1, 0):
                measure(engine, args, 8, i, "replay", 129)
            return
        if args.independent:
            if args.batch == 1:
                group(engine, args, 8, 4, "cold-serial", False)
                return
            if engine.multi < args.batch:
                return
            group(engine, args, 8, args.batch, "cold", True)
            batch(engine, args, 8)
            return
        for size in STAGES:
            if size * 1024 + 129 > args.context:
                break
            measure(engine, args, size, 0, "increment", 129 if size in SIZES else 1)
            if args.batch > 1 and size in SIZES:
                batch(engine, args, size)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--mode", choices=("f16", "q8", "q8-recent"), required=True)
    parser.add_argument("--batch", type=int, choices=(1, 2, 4), default=1)
    parser.add_argument("--repeat-32k", action="store_true", help="repeat the 32K batch parity check")
    parser.add_argument("--control", nargs=2, type=int, action="append", metavar=("K", "AGENT"),
                        help="cold control for an 8/32/64K branch (agent 0 to 3), repeatable")
    parser.add_argument("--admission", action="store_true", help="inspect slot and expert residency only")
    parser.add_argument("--suffix", action="store_true", help="allow suffix extensions to MTP drafts")
    parser.add_argument("--archive", type=Path, help="dedicated private directory for persistent checkpoints")
    parser.add_argument("--independent", action="store_true", help="unrelated 8K conversations")
    parser.add_argument("--replay", action="store_true", help="repeat and edit a single 8K prompt")
    parser.add_argument("--context", type=int, default=514048)
    parser.add_argument("--vram", type=Path, default=Path("/sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used"))
    args = parser.parse_args()
    if args.repeat_32k and (args.batch == 1 or args.context < 32768 + 129):
        parser.error("--repeat-32k requires multiple slots and capacity for the prompt and output")
    if args.control and (args.archive or args.batch != 1 or
                         any(k not in (8, 32, 64) or a not in range(4) or k * 1024 + 129 > args.context
                             for k, a in args.control)):
        parser.error("--control requires a single slot, no archive and valid size and agent")
    if args.batch > 1 and not args.archive and args.context > 120000 and not (
            args.replay or args.independent or args.admission or args.repeat_32k):
        parser.error("long branches require --archive")
    run(args)
