"""Sweep Qwen4 MTP or DFlash2 policies against seeded single-token decoding.

Pass one comma-separated token ID file per prompt. Each configuration uses a
fresh native process. The first run of each prompt is included in the output.
"""
import argparse
from contextlib import contextmanager, nullcontext
from functools import lru_cache
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import time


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
            elapsed = float(fields[4])
            accepted, offered = map(int, fields[6:8])
            return dict(tokens=tokens, generated=len(tokens), finish=fields[5], reused=int(fields[8]),
                        prompt_ms=float(fields[3]), decode_ms=elapsed,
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


@contextmanager
def benchmark_process(cmd, env, profile):
    # The engine writes the updated profile at shutdown. Each policy must
    # start with the same snapshot, including after a draft warmup.
    workspace = tempfile.TemporaryDirectory() if profile is not None else nullcontext()
    with workspace as directory:
        if profile is not None:
            path = Path(directory) / "experts.bin"
            path.write_bytes(profile)
            env["TINTERO_QWEN4_EXPERT_PROFILE"] = str(path)
        start = time.perf_counter_ns()
        with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, env=env) as proc:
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


def run(args, prompts, steps, threshold, reference, edit_checks=None, workspaces=None, *, prime=False, chats=()):
    env = dict(os.environ, TINTERO_QWEN4_MTP=str(int(steps != 0 or args.serial_verify)),
               TINTERO_QWEN4_SERIAL_VERIFY=str(int(not steps and args.serial_verify)),
               TINTERO_QWEN4_MTP_STEPS=str(max(1, steps)), TINTERO_QWEN4_MTP_MIN_P=str(threshold),
               TINTERO_QWEN4_PREFIX=str(int(args.prefix)), TINTERO_QWEN4_SUFFIX_DRAFT=str(int(args.suffix_first or args.suffix_after)),
               TINTERO_QWEN4_SUFFIX_FIRST=str(int(args.suffix_first)),
               TINTERO_QWEN4_EXPERT_PROFILE="0", TINTERO_SPEC_METRICS="1")
    if workspaces and not steps:
        env["TINTERO_QWEN4_PREFIX_WINDOWS"] = "0"
        env["TINTERO_QWEN4_PREFIX_FORK"] = "0"
    suffix_cap = getattr(args, "suffix_cap", None) or 7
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
    with benchmark_process(cmd, env, args.expert_profile) as (proc, start):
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
                    after = storage_read_bytes(proc.pid)
                    reads = after - before if before is not None and after is not None and after >= before else None
                    if not result["tokens"] or (not steps and result["offered"]):
                        raise RuntimeError("invalid generation or unexpected drafts in the reference")
                    if steps and result["generated"] > 2 and not result["offered"]:
                        raise RuntimeError("no drafts offered")
                    mismatch = first_mismatch(reference.setdefault(name, result["tokens"]), result["tokens"])
                    ok &= mismatch is None
                    if name in chats:
                        result.update(chat_delivery(bench_frontend(args.model)[0], result["tokens"],
                                                    arrivals, result["finish"]))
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
                        if not ok:
                            raise RuntimeError(f"incorrect workspace answer during draft warmup for {name}")
                        print(f"primed {mode} steps={steps} min_p={threshold} prompt={name} "
                              f"storage_read_bytes={reads}", file=sys.stderr, flush=True)
                        continue
                    print(json.dumps(dict(prompt=name, repeat=rep, mode=mode, steps=steps,
                                          startup_ms=startup_ms, process_elapsed_ms=process_elapsed_ms,
                                          expert_profile_supplied=args.expert_profile is not None,
                                          storage_read_bytes=reads,
                                          stop_tokens=args.stop_token, serial_verify=args.serial_verify,
                                          sampled=args.sampled, seed=args.seed,
                                          suffix_first=args.suffix_first, suffix_after=args.suffix_after,
                                          suffix_cap=suffix_cap if args.suffix_first else None,
                                          suffix_limit=limit if mode == "mtp" and args.suffix_first else None,
                                          prompt_tokens=prompt.count(",") + 1,
                                          total_ms=result["prompt_ms"] + result["decode_ms"],
                                          min_p=threshold if mode == "mtp" else None,
                                          first_mismatch=mismatch, **result)), flush=True)
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60):
                raise RuntimeError("engine exited with an error")
        finally:
            if proc.poll() is None:
                proc.terminate()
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
        offset = 0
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
        actual = json.loads(answer)
    except ValueError:
        return False
    return actual == expected and list(actual) == list(expected) and all(type(v) is int for v in actual.values())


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("prompts", type=Path, nargs="*")
    parser.add_argument("--steps", type=int, nargs="+", choices=range(1, 8), default=[3, 5, 7])
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument("--min-p", type=float, nargs="+", default=[0.55])
    policy.add_argument("--dflash", type=Path, help="DFlash2 GGUF to sweep instead of embedded MTP")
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
    args = parser.parse_args()
    if any(token < 0 for token in args.stop_token):
        parser.error("stop token IDs must be nonnegative")
    if args.workspace_revisit and args.workspace_tokens is None:
        parser.error("--workspace-revisit needs --workspace-tokens")
    if not args.prompts and not args.code_suite and args.edit_tokens is None and args.agent_tokens is None and args.workspace_tokens is None:
        parser.error("provide a prompt file, --code-suite, --edit-tokens, --agent-tokens or --workspace-tokens")
    if args.edit_pair and args.edit_tokens is None:
        parser.error("--edit-pair requires --edit-tokens")
    if args.edit_line_prefix and args.edit_tokens is None:
        parser.error("--edit-line-prefix requires --edit-tokens")
    if args.edit_tokens is not None and not 0 < args.edit_tokens <= args.context - args.length:
        parser.error("edit prompt and output must fit the context")
    if args.suffix_cap is not None and not args.suffix_first:
        parser.error("--suffix-cap requires --suffix-first")
    if (args.suffix_first or args.suffix_after) and args.dflash:
        parser.error("suffix drafting requires embedded MTP")
    if args.length < 3 or args.repeat < 1 or any(not 0 <= p <= 1 for p in args.min_p):
        parser.error("length must be >=3, repeat >=1 and thresholds in [0,1]")
    prompts = {}
    for path in args.prompts:
        ids = [int(x) for x in path.read_text().strip().split(",")]
        if len(ids) + args.length > args.context or min(ids) < 0:
            parser.error(f"invalid token or context exceeded in {path}")
        prompts[str(path)] = ",".join(map(str, ids))
    chats = set()
    if args.code_suite:
        chats.update(("code-go", "code-pychat"))
        for name, ids in code_prompts(args.model).items():
            if len(ids) + args.length > args.context:
                parser.error(f"code prompt {name} and output must fit the context")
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
    ok = run(args, prompts, 0, 0, reference, edit_checks, workspaces, chats=chats)
    policies = [(steps, threshold) for steps in args.steps for threshold in args.min_p]
    if args.prime_drafts:
        # Rejected drafts can touch PLE rows the serial reference never reads.
        # Restart before measuring so the warmup cannot seed expert or prefix caches.
        for steps, threshold in policies:
            run(args, prompts, steps, threshold, reference, edit_checks, workspaces, prime=True, chats=chats)
    for steps, threshold in policies:
        ok &= run(args, prompts, steps, threshold, reference, edit_checks, workspaces, chats=chats)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
