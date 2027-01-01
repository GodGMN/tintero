"""Sweep Qwen4 MTP or DFlash2 policies against seeded single-token decoding.

Pass one comma-separated token ID file per prompt. Each configuration uses a
fresh native process. The first run of each prompt is included in the output.
"""
import argparse
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple


class Policy(NamedTuple):
    steps: int
    threshold: float
    suffix_cap: int


def generate(proc, prompt, length, sampled, seed, prefix=False, stop_tokens=(), *, arrivals=None):
    sampling = "temperature=1 top_k=20 top_p=0.95" if sampled else "temperature=0"
    stops = "".join(f" stop_token={token}" for token in stop_tokens)
    start = time.perf_counter_ns() if arrivals is not None else None
    proc.stdin.write(f"GEN {length} {sampling} seed={seed}{stops} {prompt}\n")
    proc.stdin.flush()
    tokens = []
    for line in proc.stdout:
        if line.startswith("T "):
            if arrivals is not None:
                arrivals.append((time.perf_counter_ns() - start) / 1e6)
            tokens.append(int(line.split()[1]))
        elif line.startswith("ERR"):
            raise RuntimeError(line.strip())
        elif line.startswith("DONE "):
            fields = line.split()
            if len(fields) < 9 or int(fields[1]) != len(tokens) or int(fields[2]) != prompt.count(",") + 1:
                raise RuntimeError(f"incomplete request: {line}")
            if not prefix and int(fields[8]):
                raise RuntimeError("unexpected prefix reuse")
            prompt_ms, elapsed = map(float, fields[3:5])
            if not all(math.isfinite(ms) and ms >= 0 for ms in (prompt_ms, elapsed)):
                raise RuntimeError(f"invalid timing: {line}")
            accepted, offered = map(int, fields[6:8])
            traffic = {}
            if len(fields) >= 13:
                traffic = dict(hits=int(fields[9]), lookups=int(fields[10]),
                               upload_mib=float(fields[11]), disk_mib=float(fields[12]))
            return dict(**traffic, tokens=tokens, generated=len(tokens), finish=fields[5], reused=int(fields[8]),
                        prompt_ms=prompt_ms, decode_ms=elapsed,
                        tok_s=(len(tokens) - 1) * 1000 / elapsed if elapsed > 0 else None,
                        accepted=accepted, offered=offered,
                        accepted_per_ms=accepted / elapsed if elapsed > 0 else None)
    raise RuntimeError("engine exited before DONE")


def first_mismatch(reference, tokens):
    for i, (a, b) in enumerate(zip(reference, tokens), 1):
        if a != b:
            return i
    if len(reference) != len(tokens):
        return min(len(reference), len(tokens)) + 1
    return None


def exact_verify_enabled(args, *, drafting=True):
    """CLI and nonempty env settings override the draft mode's default."""
    flag = args.exact_verify
    if flag is not None:
        return flag
    value = os.environ.get("TINTERO_QWEN4_VERIFY_DECODE_MATH")
    if value:
        return value != "0"
    # An ordinary reference has no draft head. A serial verification reference
    # deliberately uses the old multi-row math, as do DFlash2 runs by default.
    return drafting and not args.dflash and not args.serial_verify


def storage_read_bytes(pid):
    """Linux storage reads charged to the engine process, including its worker threads."""
    if sys.platform == "linux":
        try:
            for line in Path(f"/proc/{pid}/io").read_text().splitlines():
                if line.startswith("read_bytes:"):
                    return int(line.partition(":")[2])
        except (OSError, ValueError):
            pass
    return None


def read_expert_profile(path):
    try:
        data = Path(path).read_bytes()
    except OSError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc
    header = struct.Struct("=4I")
    if len(data) >= header.size:
        magic, version, layers, experts = header.unpack_from(data)
        if (magic, version) == (0x54494550, 1) and layers and experts and len(data) == header.size + 4 * layers * experts:
            return data
    raise argparse.ArgumentTypeError(f"invalid Qwen4 expert profile: {path}")


FEATURES = {"graph": "GRAPH", "chain": "FIXED_CHAIN", "direct": "DIRECT", "adaptive": "ADAPTIVE",
            "hybrid": "HYBRID", "suffix": "SUFFIX", "iq3": "IQ3_DOWN",
            "head": "HEAD", "fused": "FUSED", "project": "PROJECT"}


def feature_env(features, candidate):
    selected = set(features) if candidate else set()
    # Chain requires the graph. Use graph-only controls for incremental tests.
    if {"chain", "hybrid"}.intersection(features) and "graph" not in features:
        selected.add("graph")
    return {"TINTERO_QWEN4_MTP_" + key: str(int(name in selected)) for name, key in FEATURES.items()}


def depth_metrics(log):
    rows = []
    for line in log.splitlines():
        if line.startswith("qwen4 MTP depth: "):
            row = dict(item.split("=") for item in line.split()[3:])
            row = {k: float(v) if k.endswith("_ms") else int(v) for k, v in row.items()}
            row["acceptance"] = row["accepted"] / row["offered"]
            rows.append(row)
    return rows


def check_work(log, features):
    graph = re.search(r"resident MTP graph: (\d+) launches, (\d+) first launches, (\d+) replays", log)
    work = re.search(r"MTP work: fixed_chains=(\d+) fixed_steps=(\d+) direct_picks=(\d+)", log)
    launches, first, replays = map(int, graph.groups()) if graph else (0, 0, 0)
    chains, steps, direct = map(int, work.groups()) if work else (0, 0, 0)
    if ("graph" in features or "chain" in features) and not replays:
        raise RuntimeError("no resident MTP graph replay")
    if "chain" in features and not chains:
        raise RuntimeError("no fixed GPU chain ran")
    if "direct" in features and not direct:
        raise RuntimeError("no direct MTP picks")
    paths = re.search(r"MTP paths: suffix_skips=(\d+) hybrid_tails=(\d+) hybrid_stops=(\d+) iq3_dispatches=(\d+)", log)
    skips, tails, stops, iq3 = map(int, paths.groups()) if paths else (0, 0, 0, 0)
    for name, count in (("suffix", skips), ("hybrid", tails), ("iq3", iq3)):
        if name in features and not count:
            raise RuntimeError(f"no {name} work observed")
    head = re.search(r"MTP head: picks=(\d+) rows=(\d+) reduced=(\d+)", log)
    picks, rows, reduced = map(int, head.groups()) if head else (0, 0, 0)
    if ("head" in features and not reduced) or ("fused" in features and not picks):
        raise RuntimeError("no requested head work observed")
    return dict(head_picks=picks, head_rows=rows, reduced=reduced, launches=launches, first=first, replays=replays, chains=chains, steps=steps, direct=direct,
                suffix_skips=skips, hybrid_tails=tails, hybrid_stops=stops, iq3_dispatches=iq3)


@contextmanager
def benchmark_process(cmd, env, profile, stderr=None):
    # The engine writes the updated profile at shutdown. Each policy must
    # start with the same snapshot, including after a draft warmup.
    workspace = tempfile.TemporaryDirectory() if profile is not None else nullcontext()
    with workspace as directory:
        if profile is not None:
            path = Path(directory) / "experts.bin"
            path.write_bytes(profile)
            env["TINTERO_QWEN4_EXPERT_PROFILE"] = str(path)
        start = time.perf_counter_ns()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=stderr, text=True, env=env) as proc:
            yield proc, start


def chat_delivery(tokenizer, tokens, arrivals, finish):
    """Measure delivery after the thinking boundary using client arrival times."""
    close, = tokenizer.encode("</think>", parse_special=True)
    end, = tokenizer.encode("<|im_end|>", parse_special=True)
    boundary = tokens.index(close) if close in tokens else None
    start = boundary + 1 if boundary is not None else len(tokens)
    stop = tokens.index(end, start) if end in tokens[start:] else len(tokens)
    count = stop - start
    elapsed = arrivals[stop - 1] - arrivals[boundary] if count else None
    return dict(think_closed=boundary is not None, answer_tokens=count,
                answer_first_ms=arrivals[start] if count else None,
                answer_ms=elapsed,
                answer_tok_s=count * 1000 / elapsed if elapsed and elapsed > 0 else None,
                answer_complete=bool(count and stop < len(tokens) and finish == "stop"))


def run(args, prompts, policy, reference, edit_checks=None, workspaces=None, *, prime=False, chats=(),
        arm=None, records=None):
    steps, threshold, suffix_cap = policy
    env = {**os.environ, **args.preset_env}
    features = getattr(args, "mtp_features", None)
    if getattr(args, "trace", False):
        env["TINTERO_QWEN4_MTP_TRACE"] = str(int(bool(steps)))
    if features:
        if arm == "candidate" and getattr(args, "project_vocab", None):
            env["TINTERO_QWEN4_DRAFT_VOCAB_FILE"] = str(args.project_vocab.resolve())
        env.update(feature_env(features, arm == "candidate"))
        if {"chain", "hybrid"}.intersection(features):
            # Host PLE hints consume each intermediate ID and prevent unrolling.
            env["TINTERO_QWEN4_PLE_MTP_HINTS"] = "0"
        env.update(TINTERO_QWEN4_SPEC_STATS="1", TINTERO_QWEN4_MTP_DEPTH_STATS="1")
    exact_verify = exact_verify_enabled(args, drafting=bool(steps))
    env.update(TINTERO_QWEN4_MTP=str(int(steps != 0 or args.serial_verify)),
               TINTERO_QWEN4_SERIAL_VERIFY=str(int(not steps and args.serial_verify)),
               TINTERO_QWEN4_MTP_STEPS=str(max(1, steps)), TINTERO_QWEN4_MTP_MIN_P=str(threshold),
               TINTERO_QWEN4_PREFIX=str(int(args.prefix)), TINTERO_QWEN4_SUFFIX_DRAFT=str(int(args.suffix_first or args.suffix_after)),
               TINTERO_QWEN4_SUFFIX_FIRST=str(int(args.suffix_first)),
               TINTERO_QWEN4_EXPERT_PROFILE="0", TINTERO_SPEC_METRICS="1",
               TINTERO_QWEN4_VERIFY_DECODE_MATH=str(int(exact_verify)))
    if workspaces and not steps:
        env["TINTERO_QWEN4_PREFIX_WINDOWS"] = "0"
        env["TINTERO_QWEN4_PREFIX_FORK"] = "0"
    if args.suffix_first:
        env["TINTERO_QWEN4_SUFFIX_MAX_EXTRA"] = str(suffix_cap - 1)
    elif args.suffix_after:
        env["TINTERO_QWEN4_SUFFIX_MAX_EXTRA"] = "2"
    cmd = [str(args.engine.resolve()), "--model", str(args.model), "--max-context", str(args.context), "--serve"]
    mode = "reference" if not steps else "dflash" if args.dflash else "mtp"
    if mode == "dflash":
        env["TINTERO_QWEN4_DRAFT_N"] = str(steps)
        cmd.extend(["--draft", str(args.dflash)])
    ok = True
    capture = tempfile.TemporaryDirectory() if features else nullcontext()
    with (capture as directory,
          (open(Path(directory) / "stderr", "wb") if features else nullcontext()) as log,
          benchmark_process(cmd, env, args.expert_profile, log) as (proc, start)):
        offset = fifo_rows = changes = 0
        observed_depths = set()

        def read_log():
            nonlocal offset
            with open(log.name, "rb") as reader:
                reader.seek(offset)
                text = reader.read().decode(errors="replace")
                offset = reader.tell()
            sys.stderr.write(text)
            return text

        try:
            info = {}
            for line in proc.stdout:
                if line.startswith("INFO "):
                    info.update(item.split("=", 1) for item in line.split() if "=" in item)
                if line.startswith("READY"):
                    break
            else:
                raise RuntimeError("engine exited before READY")
            startup_ms = (time.perf_counter_ns() - start) / 1e6
            residency = {key: int(info[key]) for key in ("experts_total", "experts_vram", "experts_ram",
                                                          "experts_disk", "expert_cache_mib", "host_pool_mib")
                         if key in info}
            if steps and info.get(mode) != "1":
                raise RuntimeError(f"requested {mode} head is inactive")
            limit = int(info.get("suffix_limit", 7))
            if steps and args.suffix_first and limit < suffix_cap:
                raise RuntimeError(f"requested {suffix_cap} suffix proposals, engine supports {limit}")
            for rep in range(1 if prime else args.repeat):
                for name, prompt in prompts.items():
                    check_edit = edit_checks and name in edit_checks
                    arrivals = [] if check_edit or name in chats else None
                    before = storage_read_bytes(proc.pid)
                    result = generate(proc, prompt, args.length, args.sampled, args.seed, args.prefix,
                                      args.stop_token, arrivals=arrivals)
                    process_elapsed_ms = (time.perf_counter_ns() - start) / 1e6
                    if features:
                        request_log = read_log()
                        fifo_rows += sum(map(int, re.findall(r"draft fifo: updates=\d+ rows=(\d+)", request_log)))
                        result["mtp_depth"] = depth_metrics(request_log)
                        result["mtp_positions"] = [
                            dict(index=int(i), tried=int(n), matched=int(k), acceptance=int(k) / int(n))
                            for i, n, k in re.findall(r"MTP position: index=(\d+) tried=(\d+) matched=(\d+)", request_log)]
                        changes += sum(map(int, re.findall(r"MTP depth_changes=(\d+)", request_log)))
                        observed_depths.update(row["requested"] for row in result["mtp_depth"])
                        result["mtp_features"] = [name for name, key in FEATURES.items()
                                                  if env["TINTERO_QWEN4_MTP_" + key] == "1"]
                        result["ms_per_token"] = result["decode_ms"] / max(1, result["generated"] - 1)
                    after = storage_read_bytes(proc.pid)
                    reads = after - before if before is not None and after is not None and after >= before else None
                    if not result["tokens"] or (not steps and result["offered"]):
                        raise RuntimeError("invalid generation or unexpected drafts in the reference")
                    if steps and result["generated"] > 2 and not result["offered"]:
                        raise RuntimeError("no drafts offered")
                    if args.coding_ab and (
                            result["finish"] not in ("stop", "length") or result["generated"] > args.length or
                            (result["finish"] == "length" and result["generated"] != args.length)):
                        raise RuntimeError(f"incomplete generation for {name}")
                    expected, finish = reference.setdefault(name, (result["tokens"], result["finish"]))
                    mismatch = first_mismatch(expected, result["tokens"])
                    finish_matches = finish == result["finish"]
                    ok &= mismatch is None and finish_matches
                    if name in chats:
                        result.update(chat_delivery(bench_frontend(args.model)[0], result["tokens"],
                                                    arrivals, result["finish"]))
                    if name in getattr(args, "repo_answers", {}):
                        result.update(repository_delivery(bench_frontend(args.model)[0], result["tokens"],
                                                          arrivals, args.repo_answers[name]))
                        ok &= result["repo_correct"]
                    if check_edit:
                        tokenizer, prefix, edits = edit_checks[name]
                        result.update(edit_delivery(tokenizer, result["tokens"], prefix, arrivals, edits))
                    if workspaces and name in workspaces:
                        text = bench_frontend(args.model)[0].decode(result["tokens"])
                        result["workspace_correct"] = workspace_correct(text, workspaces[name])
                        ok &= result["workspace_correct"]
                    if prime:
                        if mismatch is not None:
                            raise RuntimeError(f"draft warmup failed for {name}, first mismatch {mismatch}")
                        if not finish_matches:
                            raise RuntimeError(f"draft warmup stop reason changed for {name}")
                        if not ok:
                            raise RuntimeError(f"incorrect workspace answer during draft warmup for {name}")
                        print(f"primed {mode} steps={steps} min_p={threshold} prompt={name} "
                              f"storage_read_bytes={reads}", file=sys.stderr, flush=True)
                        continue
                    if args.coding_ab:
                        result["arm"] = arm or "serial"
                    if arm:
                        records.append((name, rep, result))
                    print(json.dumps(dict(prompt=name, repeat=rep, mode=mode, steps=steps,
                                          startup_ms=startup_ms, process_elapsed_ms=process_elapsed_ms, **residency,
                                          expert_profile_supplied=args.expert_profile is not None,
                                          storage_read_bytes=reads,
                                          stop_tokens=args.stop_token, serial_verify=args.serial_verify,
                                          verify_decode_math=exact_verify,
                                          sampled=args.sampled, seed=args.seed,
                                          suffix_first=args.suffix_first, suffix_after=args.suffix_after,
                                          suffix_cap=suffix_cap if args.suffix_first else None,
                                          suffix_limit=limit if mode == "mtp" and args.suffix_first else None,
                                          prompt_tokens=prompt.count(",") + 1,
                                          total_ms=result["prompt_ms"] + result["decode_ms"],
                                          min_p=threshold if mode == "mtp" else None,
                                          first_mismatch=mismatch, finish_matches=finish_matches, **result)), flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60):
                if log:
                    read_log()
                raise RuntimeError("engine exited with an error")
            if features and steps:
                work = check_work(read_log(), result["mtp_features"])
                if not fifo_rows or not observed_depths:
                    raise RuntimeError("coding run did not exercise draft FIFO updates and MTP depth telemetry")
                if "adaptive" in result["mtp_features"] and not changes:
                    raise RuntimeError("no adaptive depth change, try a longer generation")
                print("MTP_WORK", json.dumps(dict(arm=arm, fifo_rows=fifo_rows, changes=changes, **work)), file=sys.stderr)
        finally:
            if proc.poll() is None:
                proc.terminate()
            if log:
                read_log()
    return ok


EDIT_SOURCE = """import csv
from collections import defaultdict
from pathlib import Path


def summarize(path, threshold):
    totals = defaultdict(int)
    rejected = []
    with Path(path).open(newline="", encoding="utf-8") as stream:
        for i, record in enumerate(csv.DictReader(stream), start=2):
            name = record["name"].strip()
            if not name:
                rejected.append((i, "missing name"))
                continue
            try:
                value = int(record["value"])
            except ValueError:
                rejected.append((i, "invalid value"))
                continue
            if value >= threshold:
                totals[name] += value
    return dict(totals), rejected


def report(inputs, threshold, output):
    with Path(output).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "name", "total"])
        for path in sorted(inputs):
            totals, rejected = summarize(path, threshold)
            for name in sorted(totals):
                writer.writerow([path, name, totals[name]])
            for line, problem in rejected:
                print(f"{path} at line {line} has {problem}")
"""


SINGLE_EDIT = (("threshold", "cutoff"),)
PAIRED_EDIT = (("threshold", "max_batch_size"), ("totals", "counts_by_name"))


def edit_file_end(text, prefix, edits=SINGLE_EDIT):
    """Character offset just after the first complete, correct file in generated text."""
    if prefix is None:
        thinking, marker, answer = text.partition("</think>")
        offset = len(thinking) + len(marker)
    else:
        answer = prefix + text
        offset = -len(prefix)
    answer = answer.removesuffix("<|im_end|>")
    revised = EDIT_SOURCE
    for old, new in edits:
        revised = revised.replace(old, new)
    target = revised.splitlines()
    content = answer.splitlines()
    for i, line in enumerate(content):
        if line == target[0] and content[i:i + len(target)] == target:
            lines = answer.splitlines(keepends=True)
            return offset + sum(map(len, lines[:i + len(target) - 1])) + len(target[-1])
    return None


def edit_metrics(text, prefix):
    return {"edit_file_present": edit_file_end(text, prefix) is not None}


def edit_delivery(tokenizer, tokens, prefix, arrivals, edits=SINGLE_EDIT):
    """Locate the file offline so checking the stream never stalls generation."""
    text = tokenizer.decode(tokens)
    end = edit_file_end(text, prefix, edits)
    result = dict(edit_file_present=end is not None, edit_file_tokens=None,
                  edit_file_ms=None, edit_tail_tokens=None, edit_tail_ms=None)
    if end is None:
        return result
    # Match the final text, including the last line. An incomplete line can
    # look correct until the next token appends more characters to it.
    through_file = text[:end]
    lo, hi = 1, len(tokens)
    while lo < hi:
        mid = (lo + hi) // 2
        if tokenizer.decode(tokens[:mid]).startswith(through_file):
            hi = mid
        else:
            lo = mid + 1
    elapsed = arrivals[lo - 1]
    result.update(edit_file_tokens=lo, edit_file_ms=elapsed,
                  edit_tail_tokens=len(tokens) - lo, edit_tail_ms=arrivals[-1] - elapsed)
    return result


@lru_cache(maxsize=1)
def bench_frontend(model):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from serve.server import gguf_frontend

    return gguf_frontend(model)


def code_prompts(model):
    """Four source continuations and two coding requests using the model's chat template."""
    tokenizer, template = bench_frontend(model)

    def chat(text):
        prompt = template.render([{"role": "user", "content": text}], enable_thinking=True)
        return tokenizer.encode(prompt, parse_special=True)

    return {
        "python": tokenizer.encode(
            'def merge_sorted_intervals(intervals):\n'
            '    """Merge overlapping intervals and return a sorted list."""\n    '),
        "rust": tokenizer.encode("fn longest_common_prefix(words: &[String]) -> String {\n    "),
        "typescript": tokenizer.encode(
            "// Implement a generic asynchronous work queue with bounded concurrency, "
            "per-item cancellation and an ordered result list. Include tests.\n"
            "export class WorkQueue<T, R> {\n"
            "    private readonly concurrency: number;\n"
            "    constructor(concurrency: number) {\n"),
        "cpp": tokenizer.encode(
            "// Implement a weighted LRU cache with eviction by total byte size and constant-time lookups. "
            "Include a usage example and tests.\n"
            "#include <list>\n#include <unordered_map>\n#include <string>\n"
            "template <typename Key, typename Value>\nclass WeightedLRU {\npublic:\n"),
        "go": chat("Write a Go package for merging sorted iterators with a heap. Return errors, "
                   "handle empty input and provide table-driven unit tests. Give complete code."),
        "pychat": chat("Implement a Python CSV aggregator. For each product and UTC hour, report median "
                       "and p95 order size. Handle malformed rows and include pytest tests. Return a full module."),
    }


def repository_tasks():
    """Successive in-memory edits on real Tintero source. Never execute generated code."""
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/qwen4/cache_decay.hpp").read_text()
    function = source[source.index("constexpr int cache_decay_interval"):].split("\n}", 1)[0] + "\n}"
    if "interval > 256" not in function or "fast ? 8 : 64" not in function:
        raise ValueError("update repository fixtures for cache_decay_interval")
    broken = function.replace("interval > 256", "inteval > 256")
    changed = function.replace("interval > 256", "interval > 512")
    renamed = changed.replace("fallback", "default_interval")
    tests = (root / "tests/qwen4_cache_decay_test.cpp").read_text()
    example = next(line for line in tests.splitlines() if line.startswith('static_assert(cache_decay_interval("1",'))
    return [
        ("compile", broken, "error: 'inteval' was not declared in this scope",
         "Fix only the misspelled identifier. Return the complete function.", function),
        ("limit", function, "static assertion failed: cache_decay_interval(\"512\", false) == 512",
         "Raise the inclusive upper bound to 512. Change only the literal. Return the complete function.", changed),
        ("rename", changed, "Build passed.",
         "Rename the local variable fallback to default_interval everywhere. Return the complete function.", renamed),
        ("tests", renamed, "Existing test style:\n" + example,
         "Write exactly two static_assert lines in that style for inputs 512 and 513 in order, fast=false. "
         "Check the exact integer results. Do not include the function.",
         'static_assert(cache_decay_interval("512", false) == 512);\n'
         'static_assert(cache_decay_interval("513", false) == 64);'),
    ]


def repository_prompts(model, budgets, output):
    tokenizer, template = bench_frontend(model)
    root = Path(__file__).resolve().parents[1] / "src/qwen4"
    context = []
    # Only project source. Exclude the answer file and the matching tests.
    for name in ("model.cpp", "attention.cpp", "recurrent.cpp", "moe.cpp", "cpu_experts.cpp",
                 "suffix_draft.hpp", "protocol.cpp", "gpu_engine.cu"):
        context.extend(tokenizer.encode(f"\n--- {name} ---\n" + (root / name).read_text()))
        if len(context) >= max(budgets):
            break
    tools = [{"type": "function", "function": {"name": "inspect_build",
              "description": "Read the workspace and latest compiler output.",
              "parameters": {"type": "object", "properties": {}}}}]
    marker = "__WORKSPACE_SOURCE__"
    for budget in budgets:
        for label, code, log, instruction, expected in repository_tasks():
            messages = [
                {"role": "user", "content": "Inspect the current repository and apply the requested edit. "
                 "Preserve formatting. Return only the requested C++ code."},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"type": "function", "id": "inspect_1", "function": {"name": "inspect_build", "arguments": {}}}]},
                {"role": "tool", "tool_call_id": "inspect_1", "content":
                    f"{marker}\n--- src/qwen4/cache_decay.hpp (excerpt) ---\n{code}\n--- build ---\n{log}"},
                {"role": "user", "content": instruction},
            ]
            rendered = template.render(messages, tools=tools, enable_thinking=True)
            if rendered.count(marker) != 1 or not template.opens_thinking(rendered):
                raise ValueError("repository suite requires tool results and open thinking")
            head, tail = [tokenizer.encode(part, parse_special=True) for part in rendered.split(marker)]
            room = budget - output - len(head) - len(tail)
            if not 0 <= room <= len(context):
                raise ValueError(f"insufficient repository source or context for budget {budget} with {output} output tokens")
            yield f"repo-{budget}-{label}", head + context[:room] + tail, expected


def repository_delivery(tokenizer, tokens, arrivals, expected):
    text = tokenizer.decode(tokens)
    _, boundary, answer = text.partition("</think>")
    code = answer.split("<|im_end|>", 1)[0].strip()
    if code.startswith("```") and code.endswith("```"):
        code = code.partition("\n")[2][:-3].strip()
    if not boundary or not code or code != expected:
        return dict(repo_correct=False, useful_code_ms=None)
    end = text.index(expected, len(text) - len(answer)) + len(expected)
    lo, hi = 1, len(tokens)
    while lo < hi:
        mid = (lo + hi) // 2
        if tokenizer.decode(tokens[:mid]).startswith(text[:end]):
            hi = mid
        else:
            lo = mid + 1
    return dict(repo_correct=True, useful_code_ms=arrivals[lo - 1])


def agent_prompt(model, length):
    """Render a coding turn with a tool result, test logs and a file to edit."""
    tokenizer, template = bench_frontend(model)
    command = {"name": "inspect_project", "arguments": {"path": "report.py"}}
    tools = [{"type": "function", "function": {
        "name": command["name"], "description": "Read a source file and the latest test log.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
    }}]
    marker = "__TEST_LOG_INSERT__"
    messages = [
        {"role": "user", "content": "Rename threshold to cutoff in report.py. Preserve every other line. "
         "Check the test output first, then return the complete file."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "read_1", "function": command}]},
        {"role": "tool", "tool_call_id": "read_1",
         "content": f"pytest -q\n{marker}\nTests passed.\n$ cat report.py\n{EDIT_SOURCE}"},
    ]
    text = template.render(messages, tools=tools, enable_thinking=True)
    if not template.opens_thinking(text) or text.count(marker) != 1:
        raise ValueError("the GGUF chat template must include the tool result and open <think>")
    before, after = text.split(marker)
    head = tokenizer.encode(before, parse_special=True)
    tail = tokenizer.encode(after, parse_special=True)
    room = length - len(head) - len(tail)
    if room < 0:
        raise ValueError(f"--agent-tokens requires at least {length - room} tokens")
    logs = []
    i = 0
    while len(logs) < room:
        logs.extend(tokenizer.encode(f"tests/test_report.py::test_import[batch_{i}] PASSED\n"))
        i += 1
    return head + logs[:room] + tail


def rust_workspace(model, length, *, revisit=False):
    """Change one constant per request in a workspace with files at 10%, 50% and 90%."""
    tokenizer, template = bench_frontend(model)
    command = {"name": "read_workspace", "arguments": {}}
    tools = [{"type": "function", "function": {
        "name": command["name"], "description": "Read repository files and logs.",
        "parameters": {"type": "object", "properties": {}},
    }}]
    marker = "__RUST_FILES__"
    messages = [
        {"role": "user", "content": "Look up three Rust constants in this repository. Return exactly one JSON "
         "object with integer values for MAX_RETRIES, PAGE_LIMIT and FLUSH_MS, in that order. No explanation."},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "read_1", "function": command}]},
        {"role": "tool", "tool_call_id": "read_1", "content": f"$ cargo test --workspace\n{marker}\ntest result: ok.\n"},
    ]
    text = template.render(messages, tools=tools, enable_thinking=True)
    if not template.opens_thinking(text) or text.count(marker) != 1:
        raise ValueError("the GGUF chat template must include the tool result and open <think>")
    head, tail = [tokenizer.encode(part, parse_special=True) for part in text.split(marker)]
    filler = []
    i = 0
    while len(filler) < length:
        filler.extend(tokenizer.encode(f"test suite_{i // 100}::batch_{i}::test_roundtrip ... ok\n"))
        i += 1
    names = ("MAX_RETRIES", "PAGE_LIMIT", "FLUSH_MS")
    files = ("network", "storage", "telemetry")
    versions = [(731, 482, 963), (731, 482, 147), (731, 258, 147), (395, 258, 147), (395, 258, 963)]
    if revisit:
        # Alternate the middle file, then change only the tail, to measure
        # whether learning the edit point costs us the recent checkpoint.
        versions[3:3] = [versions[1], versions[2], versions[1], versions[2], (731, 258, 963), versions[2]]
    for values in versions:
        ids = head.copy()
        offset = fifo_rows = changes = 0
        observed_depths = set()
        for depth, name, path, value in zip((10, 50, 90), names, files, values):
            gap = length * depth // 100 - len(ids)
            if gap < 0:
                raise ValueError("workspace too short for the requested file positions")
            ids.extend(filler[offset:offset + gap])
            offset += gap
            ids.extend(tokenizer.encode(f"\n$ cat src/{path}.rs\npub const {name}: usize = {value};\n$ cargo test --workspace\n"))
        gap = length - len(tail) - len(ids)
        if gap < 0:
            raise ValueError("workspace too short for the tool result")
        yield ids + filler[offset:offset + gap] + tail, dict(zip(names, values))


def workspace_correct(text, expected):
    answer = text.partition("</think>")[2].removesuffix("<|im_end|>").strip()
    try:
        actual = json.loads(answer, object_pairs_hook=list)
    except ValueError:
        return False
    return actual == list(expected.items()) and all(type(v) is int for _, v in actual)


def edit_prompt(model, length, *, prefix=EDIT_SOURCE[:80], edits=SINGLE_EDIT):
    """Build an exact-length source-editing prompt from the model's own tokenizer."""
    tokenizer, _ = bench_frontend(model)
    instruction = " and ".join(f"{old} to {new}" for old, new in edits)
    edit = tokenizer.encode(
        "Original Python source:\n\n" + EDIT_SOURCE +
        f"\nRevised Python source (rename {instruction} everywhere, preserving all other code):\n\n" +
        prefix)
    if length < len(edit):
        raise ValueError(f"--edit-tokens must be at least {len(edit)} for this tokenizer")
    context = []
    i = 0
    while len(context) < length - len(edit):
        context.extend(tokenizer.encode(f"# Build log {i}: checked file {i % 41}, all tests passed.\n"))
        i += 1
    return context[:length - len(edit)] + edit


def coding_policies(args, parser):
    """Bracket one MTP change with fresh copies of the shipped coding preset."""
    if args.dflash or args.suffix_after:
        parser.error("--coding-ab uses the coding preset's embedded MTP and suffix policy")
    if bool(args.mtp_features) + len(args.steps or []) + len(args.min_p or []) + int(args.suffix_cap is not None) != 1:
        parser.error("--coding-ab requires one candidate: --steps N, --min-p P or --suffix-cap N or --mtp-features")
    root = Path(__file__).resolve().parents[1]
    preset = json.loads((root / "docs/qwen4/native-iq3-xxs-code.json").read_text())
    env = preset["env"]
    env["TINTERO_PREFIX_PERSIST_DIR"] = ""
    env["TINTERO_QWEN4_DUMP_LOGITS"] = ""
    args.preset_env = env
    table = "TINTERO_QWEN4_DRAFT_VOCAB_FILE"
    env[table] = str(root / env[table])
    args.sampled = args.serial_verify = args.prefix = args.suffix_first = True
    control = Policy(int(env["TINTERO_QWEN4_MTP_STEPS"]), float(env["TINTERO_QWEN4_MTP_MIN_P"]),
                     int(env["TINTERO_QWEN4_SUFFIX_MAX_EXTRA"]) + 1)
    candidate = Policy(args.steps[0] if args.steps else control.steps,
                       args.min_p[0] if args.min_p else control.threshold,
                       args.suffix_cap or control.suffix_cap)
    if candidate == control and not args.mtp_features:
        parser.error("candidate matches the coding preset")
    return [control, candidate, control]


def report_comparison(runs, code_names):
    """Compare matching requests only. Keep cold and repeated turns separate."""
    groups = {}
    for triplet in zip(*runs, strict=True):
        name, rep, _ = triplet[0]
        rows = [row for _, _, row in triplet]
        if (any((n, r) != (name, rep) for n, r, _ in triplet) or
                len({row["reused"] for row in rows}) != 1 or
                any(row["generated"] < 2 or row["decode_ms"] <= 0 or not row.get("edit_file_present", True)
                    for row in rows)):
            print(f"invalid comparison: {name} repeat={rep}", file=sys.stderr)
            return False
        group = "code-suite" if name in code_names else name
        groups.setdefault((group, rep), []).append(rows)
    for (name, rep), samples in groups.items():
        rates, medians = [], []
        for arm in zip(*samples):
            rates.append(1000 * sum(row["generated"] - 1 for row in arm) / sum(row["decode_ms"] for row in arm))
            medians.append(statistics.median(row["tok_s"] for row in arm))
        summary = dict(prompt=name, repeat=rep, samples=len(samples), pooled_tok_s=rates, median_tok_s=medians,
                       control_drift_pct=100 * (rates[2] / rates[0] - 1),
                       decode_vs_faster_control_pct=100 * (rates[1] / max(rates[0], rates[2]) - 1),
                       faster_decode_than_both=rates[1] > max(rates[0], rates[2]))
        if "useful_code_ms" in samples[0][0]:
            summary["useful_code_ms"] = [row["useful_code_ms"] for row in samples[0]]
        if "edit_file_ms" in samples[0][0]:
            times = [row["edit_file_ms"] for row in samples[0]]
            summary.update(edit_file_ms=times, faster_edit_than_both=times[1] < min(times[0], times[2]))
        print("CODING_AB", json.dumps(summary), file=sys.stderr)
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path, nargs="*")
    parser.add_argument("--steps", type=int, nargs="+", choices=range(1, 8))
    drafting = parser.add_mutually_exclusive_group()
    drafting.add_argument("--min-p", type=float, nargs="+")
    drafting.add_argument("--dflash", type=Path, help="DFlash2 GGUF to sweep instead of embedded MTP")
    parser.add_argument("--length", type=int, default=256)
    parser.add_argument("--repeat", type=int, default=2)
    parser.add_argument("--expert-profile", type=read_expert_profile, metavar="FILE",
                        help="start each process with a private copy of a saved Qwen4 expert profile")
    parser.add_argument("--prime-drafts", action="store_true",
                        help="run each draft policy once in a separate process before timing the sweep")
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--sampled", action="store_true", help="use the IQ3_XXS preset sampling parameters")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--stop-token", type=int, action="append", default=[],
                        help="additional stop token ID for both reference and drafts (repeatable)")
    suffix = parser.add_mutually_exclusive_group()
    suffix.add_argument("--suffix-after", action="store_true", help="extend one MTP proposal with up to two suffix tokens")
    suffix.add_argument("--suffix-first", action="store_true", help="try suffix matches before chaining MTP")
    parser.add_argument("--suffix-cap", type=int, choices=range(7, 16),
                        help="maximum suffix proposals with --suffix-first (default 7)")
    parser.add_argument("--prefix", action="store_true", help="enable prompt caching and report reused tokens")
    parser.add_argument("--repo-suite", nargs="+", type=int, choices=(4096, 16384, 32768, 65536, 131072),
                        help="repository edit budgets including output tokens")
    parser.add_argument("--code-suite", action="store_true", help="include four code completions and two coding chats")
    parser.add_argument("--workspace-revisit", action="store_true",
                        help="include repeated middle edits followed by tail changes in --workspace-tokens")
    parser.add_argument("--workspace-tokens", type=int, help="check five successive Rust workspace revisions")
    parser.add_argument("--agent-tokens", type=int, help="include a coding chat with tool output and open thinking")
    parser.add_argument("--edit-tokens", type=int, help="include a synthetic Python edit with this many input tokens")
    parser.add_argument("--edit-pair", action="store_true", help="rename two identifiers in the Python completion")
    parser.add_argument("--edit-line-prefix", action="store_true",
                        help="end the edit prompt before the first function instead of inside its name")
    parser.add_argument("--serial-verify", action="store_true",
                        help="advance one token at a time using the multi-row verification arithmetic")
    parser.add_argument("--coding-ab", action="store_true",
                        help="compare one MTP depth, confidence or suffix cap change between two IQ3_XXS coding controls")
    parser.add_argument("--exact-verify", action=argparse.BooleanOptionalAction, default=None,
                        help="verify drafts with single-token decode arithmetic "
                             "(TINTERO_QWEN4_VERIFY_DECODE_MATH) for greedy parity with the "
                             "one-row reference; --no-exact-verify forces fast multi-row "
                             "arithmetic. An unset or empty environment uses the draft mode default. Rows record "
                             "the effective mode as verify_decode_math")
    parser.add_argument("--mtp-features", nargs="+", choices=list(FEATURES),
                        help="coding A/B candidate switches. Chain alone uses graph-only controls")
    parser.add_argument("--project-vocab", type=Path, help="candidate .u32 vocabulary with --mtp-features project")
    parser.add_argument("--trace", action="store_true", help="emit uncensored MTP_TRACE rows to stderr")
    args = parser.parse_args()
    if args.project_vocab and ("project" not in (args.mtp_features or []) or not args.project_vocab.is_file()):
        parser.error("--project-vocab requires an existing file and --mtp-features project")
    if args.trace:
        if args.dflash or args.coding_ab or args.suffix_first or args.suffix_after or args.prime_drafts or args.min_p not in (None, [0.0]):
            parser.error("--trace requires plain MTP without warmup, suffix or confidence gating")
        args.min_p = [0.0]
        args.steps = args.steps or list(range(1, 8))
    if args.mtp_features and (not args.coding_ab or args.prime_drafts):
        parser.error("--mtp-features needs --coding-ab without --prime-drafts")
    if {"hybrid", "chain"}.issubset(args.mtp_features or []):
        parser.error("choose either hybrid or fixed chain")
    args.preset_env = {}
    if args.coding_ab:
        policies = coding_policies(args, parser)
    else:
        policies = [Policy(s, p, args.suffix_cap or 7)
                    for s in args.steps or [3, 5, 7] for p in args.min_p or [0.55]]
    if any(token < 0 for token in args.stop_token):
        parser.error("stop token IDs must be nonnegative")
    if args.workspace_revisit and args.workspace_tokens is None:
        parser.error("--workspace-revisit needs --workspace-tokens")
    if not args.prompts and not args.repo_suite and not args.code_suite and args.edit_tokens is None and args.agent_tokens is None and args.workspace_tokens is None:
        parser.error("provide a prompt file, --code-suite, --edit-tokens, --agent-tokens or --workspace-tokens")
    if args.edit_pair and args.edit_tokens is None:
        parser.error("--edit-pair requires --edit-tokens")
    if args.edit_line_prefix and args.edit_tokens is None:
        parser.error("--edit-line-prefix requires --edit-tokens")
    if args.edit_tokens is not None and not 0 < args.edit_tokens <= args.context - args.length:
        parser.error("edit prompt and output must fit the context")
    if args.serial_verify and exact_verify_enabled(args):
        parser.error("--serial-verify measures fast multi-row arithmetic and cannot "
                     "combine with exact verification; use --no-exact-verify or unset "
                     "TINTERO_QWEN4_VERIFY_DECODE_MATH")
    if args.suffix_cap is not None and not args.suffix_first:
        parser.error("--suffix-cap requires --suffix-first")
    if (args.suffix_first or args.suffix_after) and args.dflash:
        parser.error("suffix drafting requires embedded MTP")
    if args.length < 3 or args.repeat < 1 or any(not 0 <= p.threshold <= 1 for p in policies):
        parser.error("length must be >=3, repeat >=1 and thresholds in [0,1]")
    prompts = {}
    for path in args.prompts:
        ids = [int(x) for x in path.read_text().strip().split(",")]
        if len(ids) + args.length > args.context or min(ids) < 0:
            parser.error(f"invalid token or context exceeded in {path}")
        prompts[str(path)] = ",".join(map(str, ids))
    chats = set()
    code_names = set()
    args.repo_answers = {}
    if args.repo_suite:
        if max(args.repo_suite) > args.context:
            parser.error("repository budget exceeds --context")
        try:
            for name, ids, expected in repository_prompts(args.model, args.repo_suite, args.length):
                prompts[name] = ",".join(map(str, ids))
                chats.add(name)
                args.repo_answers[name] = expected
        except ValueError as exc:
            parser.error(str(exc))
    if args.code_suite:
        chats.update(("code-go", "code-pychat"))
        for name, ids in code_prompts(args.model).items():
            if len(ids) + args.length > args.context:
                parser.error(f"code prompt {name} and output must fit the context")
            code_names.add(f"code-{name}")
            prompts[f"code-{name}"] = ",".join(map(str, ids))
    edit_checks = {}
    if args.edit_tokens is not None:
        prefix = EDIT_SOURCE.partition("def summarize")[0] if args.edit_line_prefix else EDIT_SOURCE[:80]
        edits = PAIRED_EDIT if args.edit_pair else SINGLE_EDIT
        try:
            ids = edit_prompt(args.model, args.edit_tokens, prefix=prefix, edits=edits)
        except ValueError as exc:
            parser.error(str(exc))
        name = f"python-edit-{'pair-' if args.edit_pair else ''}{'line-' if args.edit_line_prefix else ''}{len(ids)}"
        edit_checks[name] = (bench_frontend(args.model)[0], prefix, edits)
        prompts[name] = ",".join(map(str, ids))
    if args.agent_tokens is not None:
        if not 0 < args.agent_tokens <= args.context - args.length:
            parser.error("agent prompt and output must fit the context")
        try:
            ids = agent_prompt(args.model, args.agent_tokens)
        except ValueError as exc:
            parser.error(str(exc))
        chats.add(f"agent-edit-{len(ids)}")
        edit_checks[f"agent-edit-{len(ids)}"] = (bench_frontend(args.model)[0], None, SINGLE_EDIT)
        prompts[f"agent-edit-{len(ids)}"] = ",".join(map(str, ids))
    workspaces = {}
    if args.workspace_tokens is not None:
        if not 0 < args.workspace_tokens <= args.context - args.length:
            parser.error("workspace and output must fit the context")
        try:
            revisions = rust_workspace(args.model, args.workspace_tokens, revisit=args.workspace_revisit)
            for i, (ids, expected) in enumerate(revisions):
                name = f"rust-workspace-{len(ids)}-{i}"
                prompts[name] = ",".join(map(str, ids))
                chats.add(name)
                workspaces[name] = expected
        except ValueError as exc:
            parser.error(str(exc))
    reference = {}
    serial = Policy(0, 0, policies[0].suffix_cap)
    ok = run(args, prompts, serial, reference, edit_checks, workspaces, chats=chats)
    if args.prime_drafts:
        # Rejected drafts can touch PLE rows the serial reference never reads.
        # Restart before measuring so the warmup cannot seed expert or prefix caches.
        for policy in dict.fromkeys(policies):
            run(args, prompts, policy, reference, edit_checks, workspaces, prime=True, chats=chats)
    runs = []
    for index, policy in enumerate(policies):
        arm = ("before", "candidate", "after")[index] if args.coding_ab else None
        rows = []
        ok &= run(args, prompts, policy, reference, edit_checks, workspaces, chats=chats,
                  arm=arm, records=rows)
        runs.append(rows)
    if args.coding_ab and ok:
        ok = report_comparison(runs, code_names)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
