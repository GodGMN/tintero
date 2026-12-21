"""Measure one, two or four Qwen4 coding tasks in a four-slot engine on one GPU with shared or independent documents."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import sys
from contextlib import redirect_stdout
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.qwen4_batch_bench import StrataEngine, generate, gguf_frontend


TASKS = ("an LRU cache with expiration", "a CSV parser using only the standard library",
         "a weighted graph with shortest path search", "a merge of sorted iterators")


def prompts(model, size, independent=False):
    tok, template = gguf_frontend(model)

    def enc(s):
        return tok.encode(s, parse_special=True)

    records = ("Log record {}: test run completed, status OK.",
               "Job {}: decoded CSV with four columns and no missing fields.",
               "Node {}: updated graph distances after edge insertion.",
               "Input {}: merged two sorted partitions successfully.")
    result = []
    for i, task in enumerate(TASKS):
        if i == 0 or independent:
            block = enc("".join(records[i].format(j) + "\n" for j in range(1024)))
            body = (block * (size // len(block) + 1))[:size]
        msg = ("Ignore this test log.\nDOCUMENT\nEnd of log. Implement " + task +
               " in Python with type annotations, docstrings, error handling and complete unittest tests. "
               "Output only the code.")
        rendered = template.render([dict(role="user", content=msg)], enable_thinking=False)
        head, tail = map(enc, rendered.split("DOCUMENT"))
        result.append(head + body[:size - len(head) - len(tail)] + tail)
    return result


def stages(size):
    # Leave enough headroom to replay a partial checkpoint.
    return [*range(110592, size, 110592), size]


def validate_trial(rows, tokens, widths, overlap, require_grouped=False, grouped_widths=(), agents=4):
    width = str(agents).encode()
    if (len(rows) != agents or (agents > 1 and (not overlap or width not in widths)) or
            any(r["read"] or r["tokens"] != tokens for r in rows)):
        raise RuntimeError("invalid warm trial, require full length, reuse and overlap")
    if require_grouped and agents > 1 and width not in grouped_widths:
        raise RuntimeError(f"RDNA4 batch verification requested but never used at width {agents}")
    for r in rows:
        if r.get("serial_match") is False:
            raise RuntimeError(f"agent {r['agent']} differs from serial at token {r['first_difference']}")


def check_shared_head(trace, observed):
    sizes = re.findall(rb"qwen4 verify: gpu_batch_width=\d+ total_tokens=(\d+) rdna4=1", trace)
    eligible = Counter(int(n) for n in sizes if int(n) in (12, 15, 16))
    if eligible != observed:
        raise RuntimeError(f"shared Q6_K head dispatch mismatch, expected {eligible}, observed {observed}")


def ple_summary(trace):
    # Host time through the upload enqueue, including any wait for indices.
    samples = re.findall(rb"qwen4 batch PLE: queued=(\d+) rows=(\d+) device_hits=(\d+) gather_us=([\d.]+)", trace)
    if not samples:
        return None
    queued, rows, hits, us = zip(*samples)
    return dict(batches=len(samples), queued=sum(map(int, queued)), rows=sum(map(int, rows)),
                device_hits=sum(map(int, hits)), host_gather_ms=round(sum(map(float, us)) / 1000, 3))


def meets_target(rows, target, agents=4):
    # Check unrounded rates before reporting the two-decimal display values.
    return len(rows) == agents and all((r["tokens"] - 1) >= target * (r["end"] - r["events"][0])
                                  for r in rows)


def trial_signature(rows, agents=4):
    """Include draft counts so identical output cannot hide an MTP regression."""
    signature = {r["agent"]: (r["digest"], r["accepted"], r["offered"]) for r in rows}
    if len(rows) != agents or set(signature) != set(range(agents)):
        raise ValueError("expected exactly one row per agent")
    return signature


def load_reference(lines, k, tokens, independent, steps, agents=4):
    records = (json.loads(line) for line in lines if line.strip())
    header = next(records, {})
    if header.get("independent") != independent or header.get("mtp_steps") != steps:
        raise ValueError("reference prompt mode or MTP steps differ")
    reference_agents = header.get("agents", 4)
    if reference_agents not in (1, 2, 4) or reference_agents < agents:
        raise ValueError("reference does not cover the requested agents")
    signature = None
    for r in records:
        if r.get("turn", -1) < 0:
            continue
        if r["k"] != k or any(v["tokens"] != tokens or v.get("serial_match") is not True for v in r["rows"]):
            raise ValueError("need a serial-checked reference with the same context and output lengths")
        observed = trial_signature(r["rows"], reference_agents)
        if signature is not None and observed != signature:
            raise ValueError("inconsistent reference output or draft counts")
        signature = observed
    if signature is None:
        raise ValueError("reference contains no measured rounds")
    return {i: signature[i] for i in range(agents)}


def run(args):
    agents = args.agents
    size = 1024 * args.k
    ids = prompts(args.model, size, args.independent)
    args.archive.mkdir(mode=0o700, parents=True, exist_ok=True)
    env = dict(os.environ, TINTERO_QWEN4_BATCH="4", TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_KV="q8",
               TINTERO_QWEN4_MTP="1", TINTERO_QWEN4_MAX_PREFILL="120000",
               TINTERO_QWEN4_PREFILL_CHUNK="2048", TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM="1",
               TINTERO_QWEN4_BATCH_TRACE="1", TINTERO_QWEN4_SPEC_STATS="1",
               TINTERO_PREFIX_PERSIST_DIR=str(args.archive.resolve()), TINTERO_PREFIX_PERSIST_MIB="16384",
               TINTERO_PREFIX_PERSIST_STEP="2048")
    env.setdefault("TINTERO_QWEN4_MTP_STEPS", "3")
    reference = None
    if args.reference:
        with args.reference.open() as f:
            reference = load_reference(f, args.k, args.tokens, args.independent, env["TINTERO_QWEN4_MTP_STEPS"], agents)
    config = ["--model", str(args.model), "--max-context", str(size + 2048)]
    with redirect_stdout(sys.stderr):
        engine = StrataEngine(str(args.engine.resolve()), config, log=str(args.log), env=env)
    try:
        info = engine.info
        print(json.dumps(dict(info=info, agents=agents, mtp_steps=env["TINTERO_QWEN4_MTP_STEPS"],
                              batch_verify=env.get("TINTERO_QWEN4_RDNA4_BATCH_VERIFY", "0"),
                              shared_head=env.get("TINTERO_QWEN4_RDNA4_SHARED_HEAD", "0"),
                              batch_recurrent=env.get("TINTERO_QWEN4_RDNA4_BATCH_RECURRENT", "0"),
                              batch_rollback=env.get("TINTERO_QWEN4_RDNA4_BATCH_ROLLBACK", "0"),
                              batch_iq=env.get("TINTERO_QWEN4_RDNA4_BATCH_IQ", "0"),
                              batch_mixer=env.get("TINTERO_QWEN4_RDNA4_BATCH_MIXER", "0"),
                              batch_router=env.get("TINTERO_QWEN4_RDNA4_BATCH_ROUTER", "0"),
                              mtp_min_p=env.get("TINTERO_QWEN4_MTP_MIN_P", "0.55"),
                              group_proxy=env.get("TINTERO_QWEN4_RDNA4_GROUP_PROXY", "0"),
                              packed_q5=env.get("TINTERO_QWEN4_RDNA4_PACKED_Q5", "0"),
                              direct_qsa=env.get("TINTERO_QWEN4_RDNA4_DIRECT_QSA", "0"),
                              batch_draft=env.get("TINTERO_QWEN4_RDNA4_BATCH_DRAFT", "0"),
                              batch_ple=env.get("TINTERO_QWEN4_RDNA4_BATCH_PLE", "0"),
                              ple_cache_limit_mib=env.get("TINTERO_QWEN4_PLE_VRAM_CACHE_MIB", "0"),
                              independent=args.independent, target_per_agent=args.target)), flush=True)
        if (engine.multi != 4 or info.get("max_prefill") != 120000 or not info.get("mtp")
                or not info.get("experts_total") or info["experts_total"] != info.get("experts_vram")):
            raise RuntimeError("need four slots, resident experts, MTP and prefill guard")
        for i in range(agents if args.independent else 1):
            for end in ([size] if args.resume else stages(size)):
                seed = generate(engine, ids[i][:end], 1)
                print(json.dumps(dict(seed=end, agent=i, read=seed["reread"],
                                      elapsed=seed["end"] - seed["start"])), flush=True)

        def request(i, count, barrier=None):
            if barrier:
                barrier.wait(timeout=10)
            r = generate(engine, ids[i], count)
            if not r["events"]:
                raise RuntimeError(f"agent {i} generated no output")
            r.update(agent=i, stats=engine.last.copy())
            return r

        serial = {}
        for turn in range(-1, args.rounds):
            if turn == 0 and args.serial:
                # Use the same engine, positions and resident prefixes. A lone
                # request takes verify_group's single-sequence path.
                for i in range(agents):
                    r = request(i, args.tokens)
                    if r["reread"] or r["tokens"] != args.tokens:
                        raise RuntimeError("serial control lost its prefix or stopped early")
                    serial[i] = r["ids"]
                    print(json.dumps(dict(serial=i, tokens=r["tokens"], read=r["reread"],
                                          elapsed=r["end"] - r["start"],
                                          decode=(r["tokens"] - 1) / (r["end"] - r["events"][0]))), flush=True)
            offset = args.log.stat().st_size
            barrier = threading.Barrier(agents)
            with ThreadPoolExecutor(agents) as pool:
                rows = list(pool.map(lambda i: request(i, args.tokens if turn >= 0 else 33, barrier), range(agents)))
            with args.log.open("rb") as f:
                f.seek(offset)
                trace = f.read()
                widths = re.findall(rb"gpu_batch_width=(\d+)", trace)
                grouped = re.findall(rb"qwen4 verify: gpu_batch_width=(\d+) total_tokens=\d+ rdna4=1", trace)
                shared = Counter(map(int, re.findall(rb"qwen4 verify: shared_q6_head=(\d+)", trace)))
            overlap = agents > 1 and max(r["events"][0] for r in rows) < min(r["events"][-1] for r in rows)
            elapsed = max(r["end"] for r in rows) - min(r["start"] for r in rows)
            results = []
            for r in rows:
                t = r["events"][0]
                serial_ids = serial.get(r["agent"])
                diff = None if serial_ids is None else next(
                    (j for j, pair in enumerate(zip(r["ids"], serial_ids), 1) if pair[0] != pair[1]), None)
                results.append(dict(agent=r["agent"], tokens=r["tokens"], read=r["reread"],
                                    serial_match=r["ids"] == serial_ids if serial_ids is not None else None,
                                    first_difference=diff,
                                    ttft_ms=round(1000 * (t - r["start"]), 2),
                                    decode=round((r["tokens"] - 1) / (r["end"] - t), 2),
                                    digest=hashlib.sha256(str(r["ids"]).encode()).hexdigest(),
                                    accepted=r["stats"]["drafts_accepted"], offered=r["stats"]["drafts_offered"]))
            used = args.vram.read_text() if args.vram else None
            print(json.dumps(dict(turn=turn, k=args.k, overlap=overlap, width=max(map(int, widths), default=1),
                                  fast_batches=len(grouped), four_way_batches=grouped.count(b"4"),
                                  shared_head_batches=shared,
                                  ple=ple_summary(trace),
                                  all_at_target=meets_target(rows, args.target, agents) if turn >= 0 else None,
                                  vram_gib=round(int(used) / 2**30, 2) if used else None,
                                  total=round(sum(r["tokens"] for r in rows) / elapsed, 2),
                                  slowest=min(r["decode"] for r in results),
                                  median=statistics.median(r["decode"] for r in results), rows=results)), flush=True)
            if turn >= 0:
                # Preserve the failing round and its per-agent diagnostics in the JSONL.
                validate_trial(results, args.tokens, widths, overlap,
                               env.get("TINTERO_QWEN4_RDNA4_BATCH_VERIFY") == "1", grouped, agents)
                if reference is not None:
                    observed = trial_signature(results, agents)
                    for agent, expected in reference.items():
                        if observed[agent] != expected:
                            raise RuntimeError(f"agent {agent} output or MTP counts differ from {args.reference}")
                if env.get("TINTERO_QWEN4_RDNA4_SHARED_HEAD") == "1":
                    check_shared_head(trace, shared)
    finally:
        engine.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "model", "archive", "log"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--k", type=int, default=256, choices=(8, 32, 64, 120, 256))
    parser.add_argument("--agents", type=int, choices=(1, 2, 4), default=4,
                        help="run the first N tasks concurrently while keeping four engine slots")
    parser.add_argument("--tokens", type=int, default=257)
    parser.add_argument("--independent", action="store_true", help="build a separate log prefix for each active agent")
    parser.add_argument("--target", type=float, default=80.0, help="minimum decode tok/s for every agent")
    parser.add_argument("--resume", action="store_true", help="reuse a completed archive from the same binary and settings")
    parser.add_argument("--serial", action="store_true", help="compare generated IDs with resident serial controls")
    parser.add_argument("--reference", type=Path, help="check outputs and MTP counts against a prior --serial JSONL")
    parser.add_argument("--vram", type=Path, help="sample PCI mem_info_vram_used after each group")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if not 2 <= args.tokens <= 2048 or args.rounds <= 0 or not args.target > 0:
        parser.error("need 2..2048 tokens and a positive round count and target")
    run(args)
