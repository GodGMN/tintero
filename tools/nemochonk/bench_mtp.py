"""Compare the HIP or B50 draft path with a plain HIP target under identical sampling."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import subprocess

from bench import Tokenizer, chat, read_line
from bench_context import prompt
from bench_splitkv import inputs


def requests(model, check_policy=False):
    tok = Tokenizer.from_gguf(model)
    ids = tok.encode(chat("Escribe un relato breve sobre un faro."), parse_special=True)
    yield "one", ids, 1, "temperature=0", 0
    yield "two", ids, 2, "temperature=0", len(ids)
    yield "seed", ids, 96, "temperature=0.7 seed=130 top_k=40 top_p=0.9 penalty_repeat=1.1 penalty_freq=0.2", len(ids)
    yield "budget", ids, 64, "temperature=0 think_budget=4 logit_bias=34:10", len(ids)
    yield "stop", ids, 32, "temperature=0 think_budget=2 stop_token=35", len(ids)
    more = ids + tok.encode("El faro", parse_special=False)
    yield "extend", more, 48, "temperature=0", len(ids)
    if check_policy:
        # A seeded choice among unrelated IDs keeps acceptance low enough
        # to exercise multiple pauses and KV repairs on the same prefix.
        bias = ",".join(f"{i}:80" for i in range(12000, 12032))
        options = f"temperature=2 seed=348 top_k=32 top_p=1 logit_bias={bias}"
        for name in ("probe", "probe_replay"):
            yield name, more, 192, options, len(more)
    long_ids = prompt(tok, 8160)
    yield "long", long_ids, 32, "temperature=0", 0
    yield "replay", long_ids, 32, "temperature=0", len(long_ids)


def throughput_cases(model, extended=False):
    extra = [(4064, 128), (6144, 128), (8064, 128)] if extended else []
    examples = list(inputs(model, True, extra))
    for iteration in range(2):
        for name, ids, cap in examples:
            if iteration and (name == "warm" or name.startswith("ctx")):
                continue
            yield f"{name}-{iteration}", ids, cap, "temperature=0", 0


def run_engine(exe, model, cases, head=None, depth=0, graphs=True, overlap=False, policy=None, *, worker, context):
    env = os.environ.copy()
    env.pop("NEMO_MTP_B50", None)
    env.pop("NEMO_MTP_HIP", None)
    if not head:
        env.pop("TINTERO_NEMOCHONK_SPEC", None)
    env["NEMO_HIP_GRAPHS"] = str(int(graphs))
    env["NEMO_MTP_OVERLAP"] = "auto" if overlap == "auto" else str(int(overlap))
    if head:
        if policy:
            env["NEMO_MTP_POLICY"] = policy
        env["NEMO_MTP_STEPS"] = str(depth)
        env["NEMO_MTP_HIP" if worker == "hip" else "NEMO_MTP_B50"] = str(head.resolve())
    cmd = [exe.resolve(), "--model", model, "--serve", "--max-context", str(context), "--chunk", "512"]
    print("depth", depth, "graphs", int(graphs), "overlap", env["NEMO_MTP_OVERLAP"],
          "policy", env.get("NEMO_MTP_POLICY", "always"), flush=True)
    results = {}
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
        try:
            info = {}
            while True:
                line = read_line(proc)
                if line[0] == "INFO":
                    info.update(item.split("=", 1) for item in line[1:] if "=" in item)
                if line[0] == "READY":
                    break
            if int(info.get("mtp", "0")) != depth:
                raise ValueError(f"Expected MTP depth {depth}, got {info}")
            for name, ids, cap, options, reuse in cases:
                proc.stdin.write(f"GEN {cap} {options} " + ",".join(map(str, ids)) + "\n")
                proc.stdin.flush()
                tokens = []
                while True:
                    row = read_line(proc)
                    if row[0] == "T":
                        tokens.append(int(row[1]))
                    elif row[0] == "DONE":
                        break
                accepted, offered = map(int, row[6:8])
                if (not tokens or len(tokens) != int(row[1]) or int(row[2]) != len(ids)
                        or row[5] == "cancel" or int(row[8]) != reuse or float(row[11])
                        or not 0 <= accepted <= offered or bool(offered) != bool(head and cap > 2)):
                    raise ValueError(f"{name} invalid result {row}")
                results[name] = dict(output=tokens, stop=row[5], accepted=accepted, offered=offered,
                                     size=len(ids), pp_ms=float(row[3]), tg_ms=float(row[4]))
                print(name, len(tokens), row[5], accepted, offered, row[3], row[4], flush=True)
        finally:
            if proc.poll() is None:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
        if proc.wait():
            raise RuntimeError(f"Engine exited with status {proc.returncode}")
    if "replay" in results:
        if (any(results["long"][k] != results["replay"][k] for k in ("output", "stop", "accepted", "offered"))
                or results["stop"]["stop"] != "stop"):
            raise ValueError("Unexpected prefix replay or stop behavior")
    if "probe" in results and any(results["probe"][k] != results["probe_replay"][k]
                                  for k in ("output", "stop", "accepted", "offered")):
        raise ValueError("Policy changed on prefix replay")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe", type=Path, required=True)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--worker", choices=("hip", "b50"), default="b50")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--head", type=Path, required=True)
    parser.add_argument("--steps", type=int, nargs="+", choices=range(1, 8), default=[1])
    parser.add_argument("--throughput", action="store_true", help="include greedy cases and sparse boundaries")
    parser.add_argument("--compare-graphs", action="store_true", help="also measure direct launches on greedy cases")
    parser.add_argument("--compare-overlap", action="store_true", help="also run with worker lookahead during verification")
    parser.add_argument("--adaptive", action="store_true", help="run adaptive overlap instead of serial")
    parser.add_argument("--check-policy", action="store_true",
                        help="compare always-on and acceptance-based drafting, including low-acceptance replays")
    parser.add_argument("--extended", action="store_true", help="include the 4096 crossing and longer code prompts")
    parser.add_argument("--out", type=Path, help="write one JSON line per run")
    args = parser.parse_args()
    if max(args.steps) > 3 and (args.worker != "hip" or args.compare_overlap or args.adaptive):
        parser.error("more than three MTP steps require serial HIP")
    if args.extended and not args.throughput:
        parser.error("--extended requires --throughput")
    if args.compare_graphs and not args.throughput:
        parser.error("--compare-graphs requires --throughput")
    if args.out:
        args.out.touch(exist_ok=False)
    greedy = list(throughput_cases(args.model, args.extended)) if args.throughput else []
    cases = greedy + list(requests(args.model, args.check_policy))
    run = partial(run_engine, worker=args.worker, context=args.context)
    ref = run(args.baseline or args.exe, args.model, cases)

    selected = "auto" if args.check_policy else os.getenv("NEMO_MTP_POLICY", "always")

    def record(depth, graphs, rows, overlap=False, policy=selected):
        for name, row in rows.items():
            if any(row[key] != ref[name][key] for key in ("output", "stop")):
                raise ValueError(f"Parity failure for {name} with depth {depth}, graphs={graphs}, overlap={overlap}")
        if args.out:
            with args.out.open("a") as out:
                print(json.dumps(dict(depth=depth, graphs=graphs, overlap=overlap,
                                      policy=policy if depth else None,
                                      worker=args.worker, context=args.context,
                                      vocab=(os.getenv("NEMO_MTP_HIP_ROWS", "32768") if args.worker == "hip"
                                             else os.getenv("NEMO_MTP_VOCAB", "shortlist")) if depth else None,
                                      shortlist=os.getenv("NEMO_MTP_SHORTLIST", "0") if depth and args.worker == "hip" else None,
                                      recent=int(os.getenv("NEMO_MTP_RECENT", "0")) if depth and args.worker == "hip" else None,
                                      min_gap=os.getenv("NEMO_MTP_MIN_GAP") if depth and args.worker == "hip" else None,
                                      results=rows)), file=out)
        print("Matched output tokens", sum(len(row["output"]) for row in rows.values()), flush=True)

    record(0, True, ref)
    for depth in args.steps:
        mode = "auto" if args.adaptive else False
        if args.check_policy:
            fixed = run(args.exe, args.model, cases, args.head, depth, overlap=mode, policy="always")
            record(depth, True, fixed, mode, "always")
        draft = run(args.exe, args.model, cases, args.head, depth, overlap=mode, policy=selected)
        record(depth, True, draft, mode)
        if args.check_policy and not 4*depth < draft["probe"]["offered"] < fixed["probe"]["offered"]:
            raise ValueError("Expected drafting to pause and retry on the low-acceptance request")
        if args.compare_overlap:
            if args.adaptive:
                record(depth, True, run(args.exe, args.model, cases, args.head, depth, policy=selected))
            record(depth, True, run(args.exe, args.model, cases, args.head, depth, overlap=True, policy=selected), True)
        if args.compare_graphs:
            direct = run(args.exe, args.model, greedy, args.head, depth, False, mode, policy=selected)
            for name, row in direct.items():
                if any(row[key] != draft[name][key] for key in ("accepted", "offered")):
                    raise ValueError(f"Draft counters changed for {name}, depth {depth}")
            record(depth, False, direct, mode)
