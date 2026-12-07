"""Compare default, trace-only, and preload runs on single-GPU Inkling offload."""

import argparse
from array import array
import math
import os
from pathlib import Path
import re
import subprocess
import tempfile


DECODE_STEPS = 33
PRELOAD = re.compile(r"expert preload: (\d+) copies, (\d+) bytes, (\d+) evicted slot bytes")
SIM_PRELOAD = re.compile(r"^preload: (\d+) copies, (\d+) copied bytes, (\d+) evicted slot bytes")
DECODE = re.compile(r"^expert decode (first|following): (\d+) steps, .*", re.MULTILINE)


def run_engine(args, work, mode):
    env = {key: value for key, value in os.environ.items() if not key.startswith("IK2_")}
    logits = work / f"{mode}.f32"
    trace = work / f"{mode}.trace"
    env.update(IK2_WARM="", IK2_POP_OUT="", IK2_FORCE=str(work / "force"),
               IK2_LOGITS_OUT=str(logits))
    if mode != "default":
        env["IK2_EXPERT_CACHE_TRACE"] = str(trace)
    if mode == "preload":
        env["IK2_EXPERT_WARMUP_MIB"] = str(args.warmup_mib)
    cmd = [args.engine, "--model", args.model, "--tokens", ",".join(map(str, range(1, 73))),
           "--gen", str(DECODE_STEPS + 1), "--gpus", "1", "--ctx", "256", "--chunk", "16",
           "--cache-gb", args.cache_gb]
    if args.ram_gb is not None:
        cmd.extend(["--ram-gb", args.ram_gb])
    result = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    if result.returncode:
        raise RuntimeError(f"{mode} exited {result.returncode}\n{result.stdout}\n{result.stderr}")
    return logits, trace, result.stderr


def compare_logits(reference, trial, vocab, atol):
    largest_delta = 0.0
    with reference.open("rb") as baseline, trial.open("rb") as candidate:
        for i in range(DECODE_STEPS):
            a, b = array("f"), array("f")
            a.fromfile(baseline, vocab)
            b.fromfile(candidate, vocab)
            if any(not (math.isfinite(x) and math.isfinite(y)) for x, y in zip(a, b)):
                raise RuntimeError(f"non-finite logits in step {i + 1}")
            if max(range(vocab), key=a.__getitem__) != max(range(vocab), key=b.__getitem__):
                raise RuntimeError(f"argmax mismatch in step {i + 1}")
            largest_delta = max(largest_delta, max(abs(x - y) for x, y in zip(a, b)))
        if baseline.read(1) or candidate.read(1):
            raise RuntimeError("unexpected extra logits")
    if largest_delta > atol:
        raise RuntimeError(f"maximum logit difference {largest_delta:g} exceeds {atol:g}")
    return largest_delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--sim", type=Path, required=True)
    parser.add_argument("--cache-gb", required=True)
    parser.add_argument("--ram-gb")
    parser.add_argument("--vocab", type=int, required=True)
    parser.add_argument("--warmup-mib", type=int, default=64)
    parser.add_argument("--atol", type=float, default=1e-5)
    args = parser.parse_args()
    args.engine, args.sim = args.engine.resolve(), args.sim.resolve()
    if args.vocab <= 72 or args.warmup_mib <= 0 or not math.isfinite(args.atol) or args.atol < 0:
        parser.error("use a vocabulary above 72, a positive preload budget, and a finite nonnegative tolerance")

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "force").write_text(",".join(map(str, range(1, DECODE_STEPS + 2))), encoding="ascii")
        baseline, _, off = run_engine(args, work, "default")
        traced, trace, passive = run_engine(args, work, "trace")
        warmed, warm_trace, enabled = run_engine(args, work, "preload")
        if DECODE.search(off) or PRELOAD.search(off) or PRELOAD.search(passive):
            raise RuntimeError("unexpected expert instrumentation or preload")
        for mode, diagnostics in (("trace", passive), ("preload", enabled)):
            if DECODE.findall(diagnostics) != [("first", "1"), ("following", "31")]:
                raise RuntimeError(f"{mode}: expected first and sustained measurements\n{diagnostics}")
            print(mode, *(match.group() for match in DECODE.finditer(diagnostics)), sep="\n")
        copy_stats = PRELOAD.search(enabled)
        if not copy_stats or not 0 < int(copy_stats[2]) <= args.warmup_mib * 1048576:
            raise RuntimeError(f"expected a preload within the configured budget\n{enabled}")
        print(copy_stats.group())

        for source in (trace, warm_trace):
            simulation = subprocess.check_output([args.sim, source, str(args.warmup_mib)], text=True)
            print(simulation, end="")
            if source == warm_trace:
                simulated = SIM_PRELOAD.match(simulation)
                if not simulated or simulated.groups() != copy_stats.groups():
                    raise RuntimeError("preload plan differs from replay of its handoff snapshot")
        for mode, trial in (("trace", traced), ("preload", warmed)):
            delta = compare_logits(baseline, trial, args.vocab, args.atol)
            print(f"{mode}: matching argmax at {DECODE_STEPS} steps, maximum logit difference {delta:g}")


if __name__ == "__main__":
    main()
