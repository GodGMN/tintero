"""Measure resident SYCL prefill and decode throughput from the repository root."""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import threading
from time import perf_counter_ns

from serve.frontend import effort_kwargs
from serve.server import StrataEngine, engine_args, gguf_frontend
from tools.sycl_xe import XeMonitor

QUESTION = "Explica en español cómo se forma un arcoíris en unas 60 palabras."


def read_bytes(pid):
    """Linux storage reads charged to the engine, including decode."""
    try:
        for line in Path(f"/proc/{pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def arrival_window(times, width):
    """Report all overlapping spans of width decode steps after the first token."""
    intervals = [b - a for a, b in zip(times, times[width:])]
    if not intervals or min(intervals) <= 0:
        return f"window {width} unavailable"
    rates = [width * 1e9 / delta for delta in intervals]
    return (f"window {width} ({len(rates)} samples) min {min(rates):.3f}, "
            f"median {statistics.median(rates):.3f}, max {max(rates):.3f} tok/s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("docs/qwen4/sycl-b50-resident.json"))
    parser.add_argument("--exe", help="Override the executable from the preset")
    parser.add_argument("--no-xmx", action="store_true", help="Remove --xmx from the preset for comparison")
    parser.add_argument("--xe", action="store_true",
                        help="Sample Linux Xe card power, clocks, temperatures and engine VRAM during decode")
    parser.add_argument("--preload-projections", action="store_true",
                        help="Load experts and cached projections before the first request")
    parser.add_argument("--host-vocab", action="store_true",
                        help="Split eligible B50 Q6_K vocabulary projections with an AVX-512 host")
    parser.add_argument("--mtp", action="store_true", help="Use the embedded predictor for greedy decoding")
    parser.add_argument("--mtp-vocab", type=int,
                        help="Use this many vocabulary rows for proposals only (0 uses all). Enables --mtp")
    parser.add_argument("--prompt", default=QUESTION)
    parser.add_argument("--max-context", type=int, help="Override the context for this benchmark only")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--pad-to", type=int, help="Prepend synthetic context to reach this many input tokens")
    source.add_argument("--document", type=Path, action="append",
                        help="Prepend a UTF-8 document to the question. Repeat to join files with blank lines")
    parser.add_argument("--document-tokens", type=int, help="Use this many document tokens before chat formatting")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions after one warm-up")
    parser.add_argument("--sustained", action="store_true",
                        help="Warm up with the short default question and require all requested output tokens")
    parser.add_argument("--window", type=int, action="append", default=[], metavar="N",
                        help="Measure client arrival rates across N decode steps. Repeat for multiple widths")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--write-reference", type=Path, help="Save the input hash and greedy IDs after a successful run")
    checks.add_argument("--reference", type=Path, help="Check all runs against a saved greedy reference")
    options = parser.parse_args()
    if options.tokens < 2 or options.runs < 1:
        parser.error("Choose at least two tokens and one timed repetition")
    if any(w < 1 or w >= options.tokens for w in options.window):
        parser.error("--window must be positive and smaller than --tokens")
    if options.document_tokens is not None and (not options.document or options.document_tokens < 1):
        parser.error("--document-tokens requires --document and a positive token count")
    cfg = json.loads(options.config.read_text())
    args = engine_args(cfg)
    if options.max_context is not None:
        if options.max_context < 1:
            parser.error("Choose a positive context length")
        if "--max-context" in args:
            args[args.index("--max-context") + 1] = str(options.max_context)
        else:
            args.extend(["--max-context", str(options.max_context)])
    if options.no_xmx:
        args = [arg for arg in args if arg != "--xmx"]
    if options.preload_projections and "--preload-projections" not in args:
        args.append("--preload-projections")
    if options.host_vocab and "--host-vocab" not in args:
        args.append("--host-vocab")
    if options.mtp_vocab is not None:
        if options.mtp_vocab < 0:
            parser.error("--mtp-vocab must be nonnegative")
        if "--mtp-vocab" in args:
            args[args.index("--mtp-vocab") + 1] = str(options.mtp_vocab)
        else:
            args.extend(["--mtp-vocab", str(options.mtp_vocab)])
    elif options.mtp and "--mtp" not in args and "--mtp-vocab" not in args:
        args.append("--mtp")
    tokenizer, template = gguf_frontend(Path(args[args.index("--model") + 1]))

    def render(text):
        prompt = template.render([dict(role="user", content=text)], **effort_kwargs("none"))
        return tokenizer.encode(prompt, parse_special=True)

    if options.document:
        text = "\n\n".join(path.read_text(encoding="utf-8") for path in options.document)
        if options.document_tokens is not None:
            doc = tokenizer.encode(text, parse_special=False)
            if options.document_tokens > len(doc):
                parser.error(f"The document only has {len(doc)} tokens")
            text = tokenizer.decode(doc[:options.document_tokens])
        ids = render(text + "\n" + options.prompt)
    else:
        ids = render(options.prompt)
    length = options.pad_to if options.pad_to is not None else len(ids)
    if "--max-context" in args and length + options.tokens - 1 > int(args[args.index("--max-context") + 1]):
        parser.error("Prompt and generation exceed the configured context")
    if options.pad_to is not None:
        extra = options.pad_to - len(ids)
        if extra < 0:
            parser.error(f"The rendered prompt already has {len(ids)} tokens")
        block = tokenizer.encode("La luz del sol se refleja en las gotas de lluvia. " * 32, parse_special=False)
        ids = (block * ((extra + len(block) - 1) // len(block)))[:extra] + ids
    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    if options.document or options.sustained or options.reference or options.write_reference:
        print("input", len(ids), "sha256", digest, flush=True)
    reference = None
    if options.reference:
        record = json.loads(options.reference.read_text())
        if (not isinstance(record, dict) or not isinstance(record.get("tokens"), list)
                or not record["tokens"] or len(record["tokens"]) > options.tokens
                or any(type(token) is not int or token < 0 for token in record["tokens"])):
            parser.error("Expected a greedy reference saved with --write-reference")
        if record.get("input_sha256") != digest or record.get("limit") != options.tokens:
            parser.error("Reference prompt or generation limit differs")
        reference = record["tokens"]
        if options.sustained and len(reference) != options.tokens:
            parser.error("The reference ended before the requested sustained length")
    if options.sustained:
        warm = render(QUESTION)
        if "--max-context" in args and len(warm) + 47 > int(args[args.index("--max-context") + 1]):
            parser.error("The configured context cannot hold the short warm-up")
    engine = StrataEngine(options.exe or cfg["exe"], args)
    speeds, prompts = [], []

    def generate(inputs, limit=options.tokens, arrivals=None):
        stream = engine.generate(inputs, limit, {"temperature": 0}, threading.Event())
        result = []
        for token in stream:
            if token is not None:
                if arrivals is not None:
                    arrivals.append(perf_counter_ns())
                result.append(token)
        return result

    try:
        if options.sustained:
            # Populate the weight cache without processing the measured document.
            generate(warm, 48)
        elif options.document:
            # Warm weights and kernels using only the question.
            generate(render("\n" + options.prompt))
        first = 1 if options.sustained else 0
        for i in range(first, options.runs + 1):
            before = read_bytes(engine.proc.pid) if options.document else None
            arrivals = [] if i and (options.window or options.xe) else None
            if options.xe and i:
                with XeMonitor(engine.proc.pid) as monitor:
                    output = generate(ids, arrivals=arrivals)
            else:
                output = generate(ids, arrivals=arrivals)
            timing = engine.last
            if (len(output) < 2 or timing["decode_ms"] <= 0 or timing.get("reused", 0)
                    or timing["prompt_tokens"] != len(ids) or timing["prompt_ms"] <= 0):
                raise RuntimeError(f"Unusable timing or reused prompt: {timing}")
            speed = (len(output) - 1) * 1000 / timing["decode_ms"]
            if options.sustained and len(output) != options.tokens:
                raise RuntimeError(f"Run {i} generated {len(output)} of {options.tokens} requested tokens")
            if reference is None:
                reference = output
            elif output != reference:
                common = min(len(reference), len(output))
                mismatch = next((j for j in range(common) if output[j] != reference[j]), common)
                expected = reference[mismatch] if mismatch < len(reference) else "end"
                actual = output[mismatch] if mismatch < len(output) else "end"
                raise RuntimeError(f"Greedy mismatch on run {i} at output {mismatch + 1}, "
                                   f"expected {expected}, got {actual}")
            if i == first:
                print("tokens", json.dumps(output), flush=True)
            if i:
                speeds.append(speed)
                prompts.append(timing["prompt_ms"])
            if options.document:
                after = read_bytes(engine.proc.pid)
                reads = after - before if before is not None and after is not None else "unavailable"
                prefill = len(ids) * 1000 / timing["prompt_ms"]
                print(i or "first-document", timing, f"decode {speed:.3f} tok/s, prefill {prefill:.3f} tok/s, "
                      f"read_bytes {reads}", flush=True)
            else:
                print(i or "warmup", timing, f"{speed:.3f} tok/s", flush=True)
            if arrivals is not None:
                if options.xe:
                    print(i, "xe", monitor.report(arrivals), flush=True)
                for width in options.window:
                    print(i, "client", arrival_window(arrivals, width), flush=True)
    finally:
        engine.close()
    if options.write_reference:
        record = dict(input_sha256=digest, limit=options.tokens, tokens=reference)
        options.write_reference.write_text(json.dumps(record) + "\n")
    prompt_ms = statistics.median(prompts)
    print(f"Median: {statistics.median(speeds):.3f} tok/s, prompt {prompt_ms:.2f} ms, "
          f"prefill {len(ids) * 1000 / prompt_ms:.3f} tok/s")


if __name__ == "__main__":
    main()
