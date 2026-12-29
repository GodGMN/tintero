"""Recalculate the Nano study on the CPU, using archived files only."""
import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
FREQ_SHA = "fd453c2e0e0d382422183da3a73900a805ebd5323e043ff53ada90dd9d035338"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_done(row, n, reused):
    d = row["done"]
    require(d[0] == "DONE" and d[5] in ("length", "stop")
            and int(d[1]) == len(row["output"]) and 0 < int(d[1])
            and int(d[2]) == n and int(d[8]) == reused
            and d[9] == d[10] and float(d[11]) == 0
            and all(math.isfinite(float(d[i])) and float(d[i]) >= 0 for i in (3, 4)),
            f"Bad counts, stop, reuse, time or expert traffic: {d}")


def rate(batch):
    steps = sum(len(r["output"]) - 1 for r in batch)
    return 1000 * steps / sum(r["tg_ms"] for r in batch)


def boundary(data):
    base = rows(data / "nemo-hip-da29e364/split-c8768716-cOWHhv/base1.jsonl")
    review = data / "nemo-review-d366ab67-jMmfis"
    candidate = rows(review / "after.jsonl")
    require(len(base) == 16 and sum(len(r["ids"]) for r in base) == 19646
            and sum(len(r["output"]) for r in base) == 1078, "Incomplete benchmark")
    print("PR 248 | 4096 | input steps pp_ms tg_ms pp_tok/s tg_tok/s")
    for label, batch in [("base", base), ("after", candidate), ("ram0", rows(review / "resident.jsonl"))]:
        for old, r in zip(base, batch, strict=True):
            check_done(r, len(r["ids"]), 0)
            d = r["done"]
            require(all(type(i) is int and 0 <= i < 262144 for i in r["ids"] + r["output"]), "Invalid token")
            require(all(old[k] == r[k] for k in ("case", "iteration", "ids", "output"))
                    and d[5] == old["done"][5] and int(d[7]) == 0
                    and [r["pp_ms"], r["tg_ms"]] == [float(d[3]), float(d[4])],
                    f"Mismatch: {label} {r['case']}")
        for offset in (0, 1):
            subset = batch[offset:]
            n = sum(len(r["ids"]) for r in subset)
            steps = sum(len(r["output"]) - 1 for r in subset)
            pp, tg = (sum(r[key] for r in subset) for key in ("pp_ms", "tg_ms"))
            print(label, "no-warm" if offset else "all", n, steps,
                  f"{pp:.3f} {tg:.3f} {1000*n/pp:.2f} {rate(subset):.2f}")
    return candidate


def mtp(data, short):
    runs = rows(data / "nemo-accept-5c7f0f00-N8Nq5S/bench.jsonl")
    standard = [f"{r['case']}-{r['iteration']}" for r in short]
    checks = ["one", "two", "seed", "budget", "stop", "extend", "long", "replay"]
    stress = ["probe", "probe_replay"]
    reference = runs[0]["results"]
    require(set(reference) == set(standard + checks + stress)
            and sum(len(r["output"]) for r in reference.values()) == 1735, "Incomplete MTP suite")
    for key, r in zip(standard, short, strict=True):
        require(reference[key]["output"] == r["output"] and reference[key]["stop"] == r["done"][5],
                f"Different target output: {key}")
    modes = [(0, None), (1, "always"), (1, "auto"), (3, "always"), (3, "auto")]
    print("\nMTP | 8192 | mode pp_ms tg_ms pp_tok/s tg_tok/s total_s hits/offers "
          "[tok/s] code json retrieval checks stress")
    for run, mode in zip(runs, modes, strict=True):
        r = run["results"]
        require((run["depth"], run["policy"]) == mode and run["graphs"]
                and (not run["depth"] or run["overlap"] == "auto")
                and r.keys() == reference.keys()
                and all(r[k][field] == reference[k][field] for k in r for field in ("output", "stop", "size")),
                f"Inconsistent MTP run: {mode}")
        subset = [r[k] for k in standard]
        pp, tg, n, hits, offered = (sum(x[key] for x in subset)
                                     for key in ("pp_ms", "tg_ms", "size", "accepted", "offered"))
        groups = [standard, ["code-0", "code-1"], ["json-0", "json-1"],
                  ["long-0", "long-1", "sparse-0", "sparse-1"], checks, stress]
        rates = [rate([r[k] for k in group]) for group in groups]
        print(*mode, f"{pp:.3f} {tg:.3f} {1000*n/pp:.2f} {rates[0]:.2f} {(pp+tg)/1000:.3f}",
              f"{hits}/{offered}", *(f"{v:.2f}" for v in rates[1:]))


def long_prompts(data):
    async_dir = data / "nemo-async-ef3f5a95-2mxbt0"
    accept = data / "nemo-accept-5c7f0f00-N8Nq5S"
    print("\n65536 | case mode runs pp_ms first_tg_ms first_total_s pp_tok/s all_tg_tok/s hits/offers")
    for label, ref, subdir, count in [("code", async_dir / "code64-target", "code64-auto", 3),
                                     ("retrieval", accept / "profile", "mtp64", 11)]:
        for i, directory in enumerate([ref, async_dir / subdir, accept / subdir]):
            row, = rows(directory / "control.jsonl")
            if i == 0:
                target = row
            batch = [row, *row["decode_replays"]]
            require(len(batch) == count and row["prompt"] == 65536 and row["context"] == 256000
                    and row["prompt_sha256"] == target["prompt_sha256"], "Wrong long prompt")
            for j, r in enumerate(batch):
                check_done(r, 65536, 65536 if j else 0)
                require(r["output"] == target["output"] and r["done"][5] == target["done"][5]
                        and (int(r["done"][7]) > 0) == bool(i), "Invalid long replay")
            pp, tg = map(float, row["done"][3:5])
            steps = count * (len(row["output"]) - 1)
            total = sum(float(r["done"][4]) for r in batch)
            hits, offers = (sum(int(r["done"][k]) for r in batch) for k in (6, 7))
            print(label, ["off", "always", "auto"][i], count,
                  f"{pp:.3f} {tg:.3f} {(pp+tg)/1000:.3f} {65536000/pp:.2f} {steps*1000/total:.2f}",
                  f"{hits}/{offers}")


def cache(data):
    print("\nPR 290 | 32768 | run input reused pp_ms tg_tok/s")
    batches = []
    for name in ("original7", "nuevo7", "nuevo8"):
        batch = [r for r in rows(data / f"nemo-cache-build-GGVAK8/gpu/{name}.out") if "case" in r]
        require(len(batch) == 40, "Incomplete cache run")
        if batches:
            require(all(r[k] == ref[k] for r, ref in zip(batch, batches[0], strict=True)
                        for k in ("case", "n", "out")), "Different cache workloads or outputs")
        batches.append(batch)
        steps = sum(len(r["out"]) - 1 for r in batch)
        print(name, sum(r["n"] for r in batch), sum(r["reuse"] for r in batch),
              f"{sum(r['pp_ms'] for r in batch):.3f} {1000*steps/sum(r['tg_ms'] for r in batch):.2f}")
    print("TTFT median_ms | case before after_pooled")
    for case in ("chat_full", "chat_noreason", "edit_last", "edit_after_reply", "same_system", "alternate"):
        print(case, *(f"{median(r['ttft_ms'] for r in group if r['case'] == case):.2f}"
                      for group in (batches[0], batches[1] + batches[2])))
    return [r["out"] for r in batches[1]]


def trace(data):
    directory = data / "nemo-remaining-35360818-Uy0xhM/profile"
    script = ROOT / "tools/nemochonk/summarize_hip.py"
    phases = json.loads(subprocess.check_output([sys.executable, script, directory]))
    for p, expected in zip(phases, (65536, 308), strict=True):
        require(p["tokens"] == expected, "Wrong profile size")
        print(f"\n{p['phase']} | {expected} tokens, {p['launches']} dispatches | "
              f"control {p['control_ms']:.3f} ms, traced {p['traced_ms']:.3f} ms, "
              f"kernels {p['kernel_ms']:.3f} ms")
        for group in p["groups"]:
            if group["pct"] >= 1 or group["name"] == "pack_q6_input":
                print(f"{group['ms']:10.3f} ms {group['pct']:6.3f}% {group['name']}")
        shape = p["q6_shapes"][0]
        print(f"Top shape {shape['name']} | {shape['count']} calls, {shape['ms']:.3f} ms")
        for prefix in ("dense Q6_K", "pack_q6", "expert", "index", "attention", "split_kv"):
            ms = sum(g["ms"] for g in p["groups"] if g["name"].startswith(prefix))
            if ms:
                print(f"Sum {prefix} | {ms:.3f} ms {100*ms/p['kernel_ms']:.3f}%")
        for interval in p.get("spans", []):
            index = sum(g["ms"] for g in interval["groups"] if g["name"].startswith("index"))
            print(f"16 Ki ending at {interval['through']} | {interval['kernel_ms']:.3f} ms, index {index:.3f} ms")


def coverage(data, short, turns):
    raw = (data / "draft-vocab.txt").read_bytes()
    require(hashlib.sha256(raw).hexdigest() == FREQ_SHA, "Unexpected vocabulary revision")
    ranking = list(map(int, raw.split()))
    print("\nCPU coverage | workload steps rows static +IDs0..999 +last128 max_Q8_MiB")
    for name, outputs in [("suite", [r["output"] for r in short]), ("turns", turns)]:
        for k in (16384, 32768, 49152, 65536):
            fixed = set(ranking[:k])
            static = special = recent = steps = 0
            for ids in outputs:
                for j, token in enumerate(ids[1:], 1):
                    steps += 1
                    static += token in fixed
                    special += token in fixed or token < 1000
                    recent += token in fixed or token < 1000 or token in ids[max(0, j-128):j]
            print(name, steps, k, static, special, recent, f"{(k+1128)*3072*34/32/2**20:.3f}")


def fixtures(short):
    # A stop before the cap may be proposed at the last step. Only a match with
    # room for another emitted token can save a target step.
    payload = ""
    for r in short:
        check_done(r, len(r["ids"]), 0)
        require((r["output"][-1] == 2) == (r["done"][5] == "stop"), "Expected EOS 2")
        limit = len(r["output"]) + (r["done"][5] == "stop")
        payload += " ".join(map(str, [len(r["ids"]), len(r["output"]), limit, *r["ids"], *r["output"]])) + "\n"
    return payload


def replay(exe, short):
    lines = subprocess.check_output([exe], input=fixtures(short), text=True).splitlines()
    print("\nCPU replay | case iter n steps pp_ms tg_ms reuse0 reuse512 proposed/matched/saved (6 then 4)")
    totals = [0] * 8
    costs = [0., 0.]
    for r, line in zip(short, lines, strict=True):
        values = list(map(int, line.split()))
        steps = len(r["output"]) - 1
        print(r["case"], r["iteration"], len(r["ids"]), steps, r["pp_ms"], r["tg_ms"], *values)
        totals = [a + b for a, b in zip(totals, values, strict=True)]
        for i, offset in enumerate((2, 5)):
            offered, hits, saved = values[offset:offset+3]
            require(0 <= saved <= hits <= offered and saved + offered <= steps, "Invalid suffix replay")
            costs[i] += r["tg_ms"] * (offered + saved) / steps if steps else 0
    print("totals", *totals)
    for minimum, cost, proposals in [(6, costs[0], totals[2]), (4, costs[1], totals[5])]:
        if proposals:
            print(f"match {minimum} | replaced_ms {cost:.3f} break_even_ms {cost/proposals:.3f}")


def build(work, name):
    exe = Path(work) / name
    cmd = ["c++", "-std=c++20", "-O2", "-ffp-contract=off", "-I", ROOT / "src", HERE / f"{name}.cpp"]
    if name == "replay":
        cmd.extend([ROOT / "src/prefix_archive.cpp", "-pthread"])
    subprocess.run([*cmd, "-o", exe], check=True)
    return exe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("archive", nargs="?", type=Path, help="Local copy of the archived inputs")
    inputs.add_argument("--fixtures", type=Path, help="Convert one bench_splitkv JSONL to trial input on stdout")
    args = parser.parse_args()
    if args.fixtures:
        sys.stdout.write(fixtures(rows(args.fixtures)))
        return
    with tempfile.TemporaryDirectory() as work:
        for name in ("check_q6", "check_index"):
            subprocess.run([build(work, name)], check=True)
        if args.archive:
            short = boundary(args.archive)
            mtp(args.archive, short)
            long_prompts(args.archive)
            turns = cache(args.archive)
            trace(args.archive)
            coverage(args.archive, short, turns)
            replay(build(work, "replay"), short)


if __name__ == "__main__":
    main()
