"""Run a text prompt or compare native Glimmer and llama-server on the same token IDs."""
import argparse
import json
from pathlib import Path
import sys
import subprocess
import time
import urllib.error
import urllib.request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import mongrelkv as mongrelkv_api
from serve.glimmer import GlimmerParser, GlimmerTemplate, run_server

from tools.gguf_reader import GGUFFile
from tools.strata_tokenizer import Tokenizer


CASES = {
    "python": "Write a Python function merge_intervals(intervals) that merges overlapping intervals. Include tests.",
    "typescript": "Implement a typed asynchronous retry helper in TypeScript with exponential backoff and jitter.",
    "sql": "Write a PostgreSQL query for monthly customer retention by signup cohort using users and events tables.",
    "rust": "Implement binary search over a sorted slice of generic ordered values in Rust. Include tests.",
}


def post(url, payload):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def reference(args, cases):
    url = f"http://127.0.0.1:{args.port}"
    cmd = [args.server, "-m", args.model, "-ngl", "99", "-c", str(args.context), "-np", "1",
           "--host", "127.0.0.1", "--port", str(args.port), "--jinja", "--no-mmproj"]
    if args.draft:
        cmd.extend(["-md", args.draft, "-ngld", "99", "--spec-type", "draft-dflash2",
                    "--spec-draft-n-max", str(args.width)])
    with subprocess.Popen(cmd) as server:
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if server.poll() is not None:
                    raise RuntimeError(f"llama-server exited with {server.returncode}")
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as response:
                        if json.load(response)["status"] == "ok":
                            break
                except (urllib.error.URLError, TimeoutError):
                    pass
                time.sleep(1)
            else:
                raise TimeoutError("llama-server not ready")
            for name, ids in cases:
                result = post(url + "/completion", dict(prompt=ids, n_predict=args.tokens,
                              temperature=0, cache_prompt=False, return_tokens=True, ignore_eos=True))
                timing = result["timings"]
                if timing["prompt_n"] != len(ids) or len(result["tokens"]) != args.tokens:
                    raise RuntimeError(f"unexpected lengths for {name}: {timing}")
                yield name, dict(tokens=result["tokens"], prompt_ms=timing["prompt_ms"],
                                 decode_ms=timing["predicted_ms"], decode_tokens=len(result["tokens"])-1,
                                 accepted=timing.get("draft_n_accepted", 0), offered=timing.get("draft_n", 0))
        finally:
            server.terminate()
            try:
                server.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server.kill()


def native(args, cases):
    cmd = [args.exe, args.model, str(args.context)]
    if args.draft:
        cmd.extend([args.draft, str(args.width)])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as engine:
        for name, ids in cases:
            engine.stdin.write(f"{args.tokens} {int(args.bench)} " + " ".join(map(str, ids)) + "\n")
            engine.stdin.flush()
            line = engine.stdout.readline()
            if not line:
                raise RuntimeError(f"native engine stopped with {engine.wait()}")
            yield name, json.loads(line)
        engine.stdin.close()
        if engine.wait():
            raise RuntimeError(f"native engine stopped with {engine.returncode}")


def draft_metrics(rows):
    """Fixed-length native benchmarks commit one target token per verification round."""
    decoded = accepted = offered = 0
    for row in rows:
        decoded += row["decode_tokens"]
        accepted += row["accepted"]
        offered += row["offered"]
    rounds = decoded - accepted
    return dict(verification_rounds=rounds, tokens_per_round=decoded / rounds if rounds else None,
                acceptance_per_proposal=accepted / offered if offered else None)


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(description=__doc__, prog=prog)
    parser.add_argument("model")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--prompt")
    mode.add_argument("--serve", action="store_true", help="serve local greedy chat")
    parser.add_argument("--effort", choices=["low", "medium", "high", "xhigh"], default="low")
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--draft")
    parser.add_argument("--width", type=int, choices=range(1, 16), default=15)
    backend = parser.add_mutually_exclusive_group()
    backend.add_argument("--server", help="llama-server binary for reference benchmarks")
    parser.add_argument("--mmproj", help="Glimmer vision projector GGUF for --serve")
    parser.add_argument("--vision-exe", default="build-vision/bin/tintero-vision")
    backend.add_argument("--exe", default="build/tintero-glimmer")
    parser.add_argument("--parallel", type=int, choices=range(1, 5), help="resident conversation slots (serve only)")
    parser.add_argument("--port", type=int)
    parser.add_argument("--save", type=Path, help="benchmark JSON including input and output token IDs")
    mongrelkv_api.add_cli_arguments(parser)
    args = parser.parse_args(argv)
    try:
        mk_policy = mongrelkv_api.policy_from_args(args)
    except mongrelkv_api.MongrelKVRequestError as exc:
        parser.error(str(exc))
    mk_flags_used = (
        mk_policy.enabled
        or mk_policy.manifest_required
        or bool(mk_policy.expected_model_fingerprint)
        or bool(mk_policy.expected_tokenizer_fingerprint)
        or bool(mk_policy.expected_adapter_fingerprint)
        or mk_policy.max_inline_bytes != mongrelkv_api.DEFAULT_MAX_INLINE_BYTES
        or mk_policy.max_page_bytes != mongrelkv_api.DEFAULT_MAX_PAGE_BYTES
        or mk_policy.max_store_pages != mongrelkv_api.DEFAULT_MAX_STORE_PAGES
        or mk_policy.max_store_bytes != mongrelkv_api.DEFAULT_MAX_STORE_BYTES
    )
    if mk_flags_used and not args.serve:
        parser.error("MongrelKV options require --serve")
    if (mk_policy.manifest_required or mk_policy.expected_model_fingerprint or mk_policy.expected_tokenizer_fingerprint
            or mk_policy.expected_adapter_fingerprint) and not mk_policy.enabled:
        parser.error("MongrelKV policy options require --enable-mongrel-kv-dir or --mongrel-kv-allow-inline")
    if args.parallel is not None and not args.serve:
        parser.error("--parallel requires --serve")
    if args.port is None:
        args.port = 8085 if args.serve else 18089
    if not 1 <= args.context <= 1048576:
        parser.error("context must be between 1 and 1048576")
    if args.tokens < (2 if args.bench else 1):
        parser.error("use a positive generation length and at least two tokens for benchmarks")
    if args.mmproj and not args.serve:
        parser.error("--mmproj requires --serve")
    if (args.server or args.save) and not args.bench:
        parser.error("--server and --save require --bench")
    metadata = GGUFFile(args.model).metadata
    if metadata.get("general.architecture") != "muse-glimmer":
        parser.error("expected a Muse Glimmer text GGUF")
    tokenizer = Tokenizer.from_metadata(metadata)
    prompts = CASES if args.bench else {"user": args.prompt}
    template = GlimmerTemplate(metadata, tokenizer, args.effort)
    if args.serve:
        return run_server(args, tokenizer, template)
    cases = [(name, tokenizer.encode(template.render([{"role": "user", "content": prompt}]), parse_special=True))
             for name, prompt in prompts.items()]
    if any(len(ids) + args.tokens > args.context for _, ids in cases):
        parser.error("prompt and generation exceed context")
    if args.bench:
        cases.insert(0, ("warmup", cases[0][1]))
    rows = {}
    runner = reference if args.server else native
    for name, row in runner(args, cases):
        if not args.bench:
            reply = tokenizer.decode(row["tokens"])
            answer = "".join(event.text for event in GlimmerParser().feed(reply))
            if not answer:
                raise SystemExit("No final answer yet. Increase --tokens.")
            print(answer)
        elif name != "warmup":
            if len(row["tokens"]) != args.tokens:
                raise RuntimeError(f"incomplete generation for {name}")
            if args.draft and not args.server:
                row.update(draft_metrics([row]))
            row["prompt"] = dict(cases)[name]
            rows[name] = row
            print(name, {k: v for k, v in row.items() if k not in ("tokens", "prompt")}, flush=True)
    if rows:
        speed = 1000 * sum(r["decode_tokens"] for r in rows.values()) / sum(r["decode_ms"] for r in rows.values())
        print(f"Decode {speed:.2f} tokens/s")
        if args.draft and not args.server:
            metrics = draft_metrics(rows.values())
            acceptance = metrics["acceptance_per_proposal"]
            rate = f"{acceptance:.2%}" if acceptance is not None else "n/a"
            print(f"DFlash {metrics['verification_rounds']} rounds, "
                  f"{metrics['tokens_per_round']:.3f} tokens/round, {rate} accepted")
        if args.save:
            args.save.write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
