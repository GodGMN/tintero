#!/usr/bin/env python3
"""Check native Qwen4 token parity or exercise staggered HTTP clients against a local server."""
import argparse
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine, gguf_frontend


def request(url, path, body=None):
    data = None if body is None else json.dumps(body).encode()
    return urlopen(Request(url.rstrip("/") + path, data, {"Content-Type": "application/json"}), timeout=7200)


def prompt(i, lines=0):
    tasks = (
        "Implement a Python CSV parser using only the standard library.",
        "Implement a Python LRU cache with a doubly linked list.",
        "Implement a Python topological sort with cycle detection.",
        "Implement a Python merge of sorted iterators.",
        "Implement a Python interval tree with search.",
        "Implement a Python tokenizer for arithmetic expressions.",
        "Implement a Python trie with prefix lookup.",
        "Implement a Python union-find data structure.",
        "Implement a Python JSON parser using only the standard library.",
        "Implement a Python min-heap priority queue with decrease-key.",
        "Implement a Python A* shortest path search on a 2D grid.",
        "Implement a Python Bloom filter with configurable false-positive rate.",
        "Implement a Python Myers diff algorithm for lines of text.",
        "Implement a Python recursive-descent boolean expression evaluator.",
        "Implement a Python suffix array with binary search queries.",
        "Implement a Python token-bucket rate limiter with monotonic time.",
    )
    task = tasks[i % len(tasks)]
    variant = "" if i < len(tasks) else f" (variant {i // len(tasks) + 1})"
    code = "\n".join(f"def fixture_{i}_{j}(x): return (x + {j}) % {37 + i}" for j in range(lines))
    return f"{task}{variant} Include a complete implementation and tests.\n\n{code}"


def summarize(results):
    first = min(r["start"] for r in results)
    last = max(r["end"] for r in results)
    rows = []
    for r in results:
        stats = {k: v for k, v in r.items() if k not in ("ids", "start", "end", "events")}
        stats["ttft_s"] = round(r["events"][0] - r["start"], 4) if r["events"] else None
        stats["tok_s"] = round(r["tokens"] / max(1e-6, r["end"] - r["start"]), 2)
        stats["decode_tok_s"] = round((r["tokens"] - 1) / max(1e-6, r["end"] - r["events"][0]), 2) if r["events"] else None
        rows.append(stats)
    return {"aggregate_tok_s": round(sum(r["tokens"] for r in results) / (last - first), 2), "clients": rows}


def overlap(a, b):
    start, end = max(a["start"], b["start"]), min(a["end"], b["end"])
    return all(any(start <= t < end for t in r["events"]) for r in (a, b))


def concurrent(work, width, stagger):
    started = threading.Event()
    with ThreadPoolExecutor(width) as pool:
        first = pool.submit(work, 0, started)
        if width > 1 and stagger and not started.wait(timeout=600):
            raise RuntimeError("first client did not stream a token within 600 s")
        rest = [pool.submit(work, i, None) for i in range(1, width)]
        return [first.result(), *(f.result() for f in rest)]


def http(args):
    with request(args.url, "/health") as response:
        health = json.load(response)
    width = args.widths[0]
    active = health.get("active_slots", 1)
    if width > active:
        print(json.dumps({"http_requested": width, "active_slots": active, "skipped": "admission"}))
        return
    def work(i, first):
        start = time.perf_counter()
        events, usage, timings = [], {}, {}
        data = {"model": health["model"], "messages": [{"role": "user", "content": prompt(i)}],
                "temperature": 0, "max_tokens": args.tokens, "stream": True}
        with request(args.url, "/v1/chat/completions", data) as response:
            for line in response:
                if not line.startswith(b"data: ") or line.strip() == b"data: [DONE]":
                    continue
                chunk = json.loads(line[6:])
                delta = (chunk.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    events.append(time.perf_counter())
                    if first:
                        first.set()
                usage = chunk.get("usage") or usage
                timings = chunk.get("timings") or timings
        return dict(start=start, end=time.perf_counter(), events=events, tokens=usage["completion_tokens"],
                    reused=usage.get("prompt_tokens_details", {}).get("cached_tokens"), reread=timings.get("prompt_n"))
    results = concurrent(work, width, stagger=True)
    overlapped = width > 1 and overlap(*results[:2])
    print(json.dumps({"http_width": width, "active_slots": active, "overlap": overlapped, **summarize(results)}))
    if width > 1 and not overlapped:
        raise RuntimeError("the two staggered HTTP clients never streamed while both were active")


@contextmanager
def memory_peaks(pid, gpu):
    """Sample whole-device VRAM and read the engine's peak resident memory."""
    finished = threading.Event()
    peaks = {"peak_rss_mib": None, "sampled_peak_gpu_used_mib": None}
    smi = shutil.which("nvidia-smi")

    def sample():
        while not finished.is_set():
            try:
                status = Path(f"/proc/{pid}/status").read_text()
                rss = int(re.search(r"^VmHWM:\s+(\d+)", status, re.M)[1]) / 1024
            except (OSError, TypeError):
                try:
                    import psutil
                    info = psutil.Process(pid).memory_info()
                    rss = getattr(info, "peak_wset", info.rss) / (1024 * 1024)
                except (ImportError, OSError):
                    rss = None
            if rss is not None:
                peaks["peak_rss_mib"] = round(max(rss, peaks["peak_rss_mib"] or 0), 2)
            if smi:
                try:
                    value = subprocess.check_output(
                        [smi, "-i", str(gpu), "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                        text=True, timeout=5, stderr=subprocess.DEVNULL,
                    )
                    used = int(value.strip())
                    peaks["sampled_peak_gpu_used_mib"] = max(used, peaks["sampled_peak_gpu_used_mib"] or 0)
                except (OSError, ValueError, subprocess.SubprocessError):
                    pass
            finished.wait(0.25)

    thread = threading.Thread(target=sample)
    thread.start()
    try:
        yield peaks
    finally:
        finished.set()
        thread.join()


def launch(args, width, context, park=0, draft=None, mtp=False):
    args.logs.mkdir(parents=True, exist_ok=True)
    log = args.logs / f"native-b{width}-ctx{context}-park{park}-draft{int(bool(draft))}-mtp{int(mtp)}.log"
    log.unlink(missing_ok=True)
    env = {**os.environ, "TINTERO_QWEN4_BATCH": str(width),
           "TINTERO_QWEN4_CACHE_SLOTS": str(max(width, 2 if park else 1)), "TINTERO_QWEN4_SLOT_PARK_MIB": str(park),
           "TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_MTP": "1" if mtp else "0", "TINTERO_QWEN4_BATCH_TRACE": "1"}
    if args.target_reference:
        env["TINTERO_QWEN4_PREFIX"] = "0"
    config = ["--model", str(args.model), "--max-context", str(context)]
    if draft:
        config += ["--draft", str(draft)]
    return StrataEngine(str(args.engine.resolve()), config, log=str(log), env=env), log


def generate(engine, ids, limit, first=None, cancel_at=None, *, signal_at=1):
    cancel = threading.Event()
    start = time.perf_counter()
    out, events = [], []
    for token in engine.generate(ids, limit, {"temperature": 0, "seed": 1}, cancel):
        if token is not None:
            out.append(int(token))
            events.append(time.perf_counter())
            if first and len(out) == signal_at:
                first.set()
            if cancel_at is not None and len(out) == cancel_at:
                cancel.set()
    last = engine.last
    return dict(start=start, end=time.perf_counter(), events=events, tokens=len(out), ids=out,
                finish=last.get("finish"), offered=last.get("drafts_offered", 0),
                accepted=last.get("drafts_accepted", 0),
                reused=last.get("reused", 0), reread=len(ids) - last.get("reused", 0))


def parity(result, reference, where="request"):
    want, got = reference["ids"], result["ids"]
    if got != want:
        i = next((i for i, (a, b) in enumerate(zip(want, got)) if a != b), min(len(got), len(want)))
        raise RuntimeError(f"{where}: greedy token IDs differ from serial at token {i + 1} "
                           f"(serial={want[i:i + 1]}, batch={got[i:i + 1]}, lengths={len(want)}/{len(got)})")
    if result["finish"] != reference["finish"]:
        raise RuntimeError(f"{where}: finish differs from serial ({reference['finish']} vs {result['finish']})")


def draft_parity(result, alone, where="request"):
    """Exact token checks hide a wrong MTP residual: it only changes what is drafted."""
    want, got = ((r["accepted"], r["offered"]) for r in (alone, result))
    if got != want:
        raise RuntimeError(f"{where}: accepted/offered drafts differ from the same request alone "
                           f"({got[0]}/{got[1]} vs {want[0]}/{want[1]})")


def batch_widths(trace):
    def peak(pattern):
        return max(map(int, re.findall(pattern, trace)), default=0)
    return (peak(r"gpu_batch_width=(\d+)"), peak(r"qwen4 verify: gpu_batch_width=(\d+)"),
            peak(r"qwen4 verify: scheduled_width=(\d+) mode=exact-per-slot"))


def has_coverage(width, overlaps, offered, mode, gpu_width, verify_width, scheduled_width):
    if not overlaps:
        return False
    if mode == "exact":
        return len(offered) == width and all(offered) and scheduled_width >= width
    if mode == "fast":
        return len(offered) == width and all(offered) and verify_width >= width
    return gpu_width >= width


def native(args):
    tokenizer, template = gguf_frontend(args.model)

    def tokens(text):
        rendered = template.render([{"role": "user", "content": text}], enable_thinking=True)
        return tokenizer.encode(rendered, parse_special=True)

    # To compare drafts, later clients read several prompt chunks while the first
    # one decodes, so their prefill runs between its verification and rollback.
    inputs = [tokens(prompt(i, 150 if args.compare_drafts and i else 0)) for i in range(max(3, max(args.widths)))]
    engine, _ = launch(args, 1, args.context, draft=None if args.target_reference else args.draft,
                       mtp=args.mtp and not args.target_reference)
    try:
        if args.target_reference and (engine.info.get("mtp", 0) or engine.info.get("dflash", 0)):
            raise RuntimeError("target-only reference unexpectedly loaded a draft head")
        with memory_peaks(engine.proc.pid, args.gpu) as peaks:
            serial = [generate(engine, ids, args.tokens) for ids in inputs]
        print(json.dumps({"serial": {**summarize(serial), **peaks},
                          "mtp": engine.info.get("mtp", 0), "dflash": engine.info.get("dflash", 0)}), flush=True)
    finally:
        engine.close()

    alone = []
    if args.compare_drafts:
        engine, _ = launch(args, 1, args.context, draft=args.draft, mtp=True)
        try:
            if engine.info.get("mtp_verify") != "exact":
                raise RuntimeError("--compare-drafts needs exact MTP verification")
            alone = [generate(engine, ids, args.tokens) for ids in inputs]
        finally:
            engine.close()
        for i, (result, reference) in enumerate(zip(alone, serial), 1):
            parity(result, reference, f"MTP alone, prompt {i}")
        print(json.dumps({"mtp_alone": {k: [r[k] for r in alone] for k in ("accepted", "offered")}}), flush=True)

    for width in args.widths:
        if width == 1:
            continue
        engine, log = launch(args, width, args.context, draft=args.draft, mtp=args.mtp)
        try:
            active = max(1, engine.multi)
            print(json.dumps({"requested": width, "admitted": active, "cache_slots": engine.info["cache_slots"],
                              "mtp": engine.info.get("mtp", 0), "dflash": engine.info.get("dflash", 0)}), flush=True)
            if active < width:
                if args.require_coverage:
                    raise RuntimeError(f"B{width} requested, only {active} active (no parity coverage)")
                continue
            def many(i, first):
                return generate(engine, inputs[i], args.tokens, first)
            with memory_peaks(engine.proc.pid, args.gpu) as peaks:
                results = concurrent(many, width, stagger=True)
            gpu_width, verify_width, scheduled_width = batch_widths(log.read_text(encoding="utf-8", errors="replace"))
            mode = engine.info.get("mtp_verify")
            if not mode and engine.info.get("mtp", 0):
                mode = "fast" if verify_width else None  # logs from before the mode field existed
            if args.expect_mtp_verify and mode != args.expect_mtp_verify:
                raise RuntimeError(f"B{width} expected MTP {args.expect_mtp_verify}, got {mode!r}")
            offered = [r["offered"] for r in results]
            overlaps = overlap(*results[:2])
            covered = has_coverage(width, overlaps, offered, mode, gpu_width, verify_width, scheduled_width)
            if (args.mtp or args.expect_mtp_verify) and not engine.info.get("mtp", 0):
                covered = False
            print(json.dumps({"width": width, "covered": covered, "overlap": overlaps,
                              "gpu_peak_width": gpu_width, "gpu_peak_verify_width": verify_width,
                              "scheduled_exact_verify_width": scheduled_width, "mtp_verify": mode,
                              "drafts_offered": offered, "drafts_accepted": [r["accepted"] for r in results]}), flush=True)
            for i, (result, reference) in enumerate(zip(results, serial), 1):
                parity(result, reference, f"B{width} client {i}")
            for i, (result, reference) in enumerate(zip(results, alone), 1):
                draft_parity(result, reference, f"B{width} client {i}")
            if not covered:
                raise RuntimeError(f"B{width} did not exercise the requested path with overlapping streams (see {log})")
            serial_rate = summarize(serial[:width])["aggregate_tok_s"]
            print(json.dumps({"width": width, "gpu_peak_width": gpu_width,
                              "serial_same_prompts_tok_s": serial_rate, **summarize(results), **peaks}), flush=True)
            if width == 2:
                def cancelling(i, first):
                    return generate(engine, inputs[i], args.tokens, first, cancel_at=3 if i == 1 else None)
                surviving, cancelled = concurrent(cancelling, width, stagger=True)
                parity(surviving, serial[0])
                if cancelled["tokens"] != 3 or cancelled["finish"] != "cancel":
                    raise RuntimeError("directed cancellation failed")
                parity(generate(engine, inputs[0], args.tokens), serial[0])
                parity(generate(engine, inputs[2], args.tokens), serial[2])
                after_cancel = "followup_after_cancel" if args.target_reference else "reuse_after_cancel"
                print(json.dumps({"directed_cancel": "pass", after_cancel: "pass"}), flush=True)
        finally:
            engine.close()

    if args.long_lines:
        histories = [tokens(prompt(i, args.long_lines)) for i in range(2)]
        if any(len(ids) + 2 > 131072 or len(ids) < 110000 for ids in histories):
            raise ValueError(f"adjust --long-lines to reach 110K–131K tokens: {[len(ids) for ids in histories]}")
        engine, log = launch(args, args.long_width, 131072, park=args.park_mib)
        try:
            with memory_peaks(engine.proc.pid, args.gpu) as peaks:
                results = [generate(engine, histories[i], 2) for i in (0, 1, 0, 1)]
            for i in range(2):
                parity(results[i + 2], results[i])
                if results[i + 2]["reused"] != len(histories[i]):
                    raise RuntimeError(f"long history {i} was reread after switching")
            print(json.dumps({"context": 131072, "history_lengths": list(map(len, histories)),
                              "active_slots": engine.info["active_slots"], "cache_slots": engine.info["cache_slots"],
                              "park_bytes": list(map(int, re.findall(r"parked_bytes=(\d+) total", log.read_text()))),
                              **summarize(results), **peaks}), flush=True)
        finally:
            engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="Local Tintero endpoint for --http")
    parser.add_argument("--http", action="store_true", help="Run staggered SSE clients against the existing engine")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--model", type=Path, help="Stock GGUF")
    parser.add_argument("--draft", type=Path, help="Optional explicit MTP or DFlash2 drafter GGUF")
    parser.add_argument("--mtp", action="store_true", help="Enable embedded MTP during batching")
    parser.add_argument("--target-reference", action="store_true",
                        help="Compare with width-one, one-token decode without a draft; test without prefix reuse")
    parser.add_argument("--require-coverage", action="store_true", help="Fail if any requested width is not admitted")
    parser.add_argument("--expect-mtp-verify", choices=("exact", "fast"), help="Require this observed native MTP policy")
    parser.add_argument("--compare-drafts", action="store_true",
                        help="With --mtp --target-reference, require the draft counts of each request run alone")
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--widths", nargs="+", type=int, choices=(1, 2, 4, 8, 9, 10, 12, 16, 24, 32), default=[1, 2, 4, 8])
    parser.add_argument("--logs", type=Path, default=Path("qwen4-batch-logs"))
    parser.add_argument("--gpu", type=int, default=0, help="nvidia-smi device index for VRAM measurements")
    parser.add_argument("--long-lines", type=int, default=0, help="Source lines per history, long-history test is opt-in")
    parser.add_argument("--long-width", type=int, choices=(1, 2), default=2,
                        help="Request one active slot to exercise host parking even when two fit")
    parser.add_argument("--park-mib", type=int, default=6144)
    args = parser.parse_args()
    if (args.target_reference or args.require_coverage or args.expect_mtp_verify) and (
            args.http or not any(width > 1 for width in args.widths)):
        parser.error("MTP parity and coverage options need native mode and a batch width greater than one")
    if args.target_reference and args.long_lines:
        parser.error("target-reference disables prefix reuse; run the long-prefix test separately")
    if args.compare_drafts and not (args.mtp and args.target_reference):
        parser.error("--compare-drafts needs --mtp and --target-reference")
    if args.http:
        if not args.url:
            parser.error("--url is required for --http")
        http(args)
    elif not args.engine or not args.model:
        parser.error("--engine and --model are required for native token parity")
    else:
        native(args)


if __name__ == "__main__":
    main()
