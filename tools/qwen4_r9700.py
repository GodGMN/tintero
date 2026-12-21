#!/usr/bin/env python3
"""Check Qwen4 chat and measure repeatable greedy generation in one resident process."""

import argparse
import hashlib
import os
import statistics
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import effort_kwargs
from serve.server import StrataEngine, gguf_frontend
from tools.qwen4_mtp_bench import storage_read_bytes

OUTPUT_TOKENS = 48
DECODE_TOKENS = 256
LONG_CONTEXT = 256 * 1024


def generate(engine, ids, limit, *, latency=False, expected_reuse=0):
    stream = engine.generate(ids, limit, {"temperature": 0.0}, threading.Event())
    tokens = []
    previous = before = None
    max_gap = 0
    for token in stream:
        if token is None:
            continue
        if latency:
            now = time.monotonic_ns()
            if previous is None:
                before = storage_read_bytes(engine.proc.pid)
            else:
                max_gap = max(max_gap, now - previous)
            previous = now
        tokens.append(token)
    timing = engine.last
    if (timing["reused"] != expected_reuse or timing["prompt_tokens"] != len(ids) or
            timing["generated"] != len(tokens) or not tokens):
        raise RuntimeError(f"Unexpected token counts or prefix reuse: {timing}")
    if latency:
        after = storage_read_bytes(engine.proc.pid)
        reads = None if before is None or after is None else after - before
        timing = dict(timing, max_gap_ms=max_gap / 1e6, decode_read_bytes=reads)
    return tokens, timing


def measure(engine, tokenizer, ids):
    reference, _ = generate(engine, ids, OUTPUT_TOKENS)
    if len(reference) != OUTPUT_TOKENS:
        raise RuntimeError(f"Expected {OUTPUT_TOKENS} tokens, got {len(reference)}: {tokenizer.decode(reference)!r}")
    print(f"Warm-up ({len(ids)} input tokens): {tokenizer.decode(reference)!r}", reference, flush=True)
    prompts, speeds = [], []
    for i in range(3):
        tokens, timing = generate(engine, ids, OUTPUT_TOKENS)
        if tokens != reference:
            raise RuntimeError(f"Greedy output changed in repetition {i + 1}: {tokens}")
        if timing["prompt_ms"] <= 0 or timing["decode_ms"] <= 0:
            raise RuntimeError(f"Invalid timing: {timing}")
        prompts.append(timing["prompt_ms"])
        # The first token is sampled from the final prompt logits.
        speeds.append((len(tokens) - 1) * 1000 / timing["decode_ms"])
        print(f"Run {i + 1}: prompt {prompts[-1]:.3f} ms, decode {speeds[-1]:.3f} tok/s", flush=True)
    ms = statistics.median(prompts)
    print(f"PASS {len(ids)} tokens, 3/3 identical to warm-up. Median prompt {ms:.3f} ms "
          f"({len(ids) * 1000 / ms:.2f} tok/s), decode {statistics.median(speeds):.3f} tok/s", flush=True)


def measure_document(engine, source, lengths, block, chat):
    """Keep the first pass, then repeat each disjoint excerpt without prefix reuse."""
    warm = 4096 - len(chat)
    generate(engine, (block * (warm // len(block) + 1))[:warm] + chat, OUTPUT_TOKENS)
    offset = 0
    for length in lengths:
        ids = source[offset:offset + length - len(chat)] + chat
        offset += length
        reference = None
        runs = 3 if length <= 32768 else 2
        for run in range(1, runs + 1):
            before = storage_read_bytes(engine.proc.pid)
            tokens, timing = generate(engine, ids, OUTPUT_TOKENS)
            after = storage_read_bytes(engine.proc.pid)
            if reference is None:
                reference = tokens
            if tokens != reference or len(tokens) != OUTPUT_TOKENS:
                raise RuntimeError(f"Unexpected greedy output at {length} tokens, run {run}: {tokens}")
            if timing["prompt_ms"] <= 0 or timing["decode_ms"] <= 0:
                raise RuntimeError(f"Invalid timing: {timing}")
            reads = "n/a" if before is None or after is None else f"{(after - before) / 2**20:.2f} MiB"
            digest = hashlib.sha256(str(tokens).encode("ascii")).hexdigest()[:16]
            print(f"{length} tokens, run {run}, prefill {timing['prompt_ms']:.3f} ms, "
                  f"decode {(len(tokens) - 1) * 1000 / timing['decode_ms']:.2f} tok/s, "
                  f"process reads {reads}, output SHA256 {digest}", flush=True)


def measure_decode(engine, short, prose, document=None, *, document_120k=None, latency=False):
    """Measure resident decode after the prompt's first output token."""
    generate(engine, prose, 65)
    cases = [("python", short), ("prose", prose)]
    if document is not None:
        cases.append(("document", document))
    if document_120k is not None:
        cases.append(("document-120k", document_120k))
    for name, ids in cases:
        reference = None
        speeds = []
        prefill = []
        for run in range(1, 4):
            tokens, timing = generate(engine, ids, DECODE_TOKENS + 1, latency=latency)
            if len(tokens) != DECODE_TOKENS + 1 or timing["decode_ms"] <= 0:
                raise RuntimeError(f"Expected {DECODE_TOKENS} timed tokens for {name}, got {timing}")
            accepted, offered = timing["drafts_accepted"], timing["drafts_offered"]
            if reference is None:
                reference = tokens, accepted, offered
            elif reference != (tokens, accepted, offered):
                raise RuntimeError(f"Greedy output or draft counts changed for {name}, run {run}")
            speeds.append(DECODE_TOKENS * 1000 / timing["decode_ms"])
            print(f"{name} ({len(ids)} input tokens), run {run}, decode {speeds[-1]:.3f} tok/s, "
                  f"drafts accepted/offered {accepted}/{offered}", flush=True)
            if latency:
                if timing["prompt_ms"] <= 0:
                    raise RuntimeError(f"Invalid prefill time for {name}, run {run}")
                prefill.append(len(ids) * 1000 / timing["prompt_ms"])
                reads = timing["decode_read_bytes"]
                volume = "n/a" if reads is None else f"{reads / 2**20:.2f} MiB"
                print(f"  Maximum token gap {timing['max_gap_ms']:.3f} ms, process reads {volume}")
        if latency:
            print(f"{name} prefill first {prefill[0]:.3f} tok/s, "
                  f"repeat mean {statistics.mean(prefill[1:]):.3f} tok/s")
            repeat = statistics.mean(speeds[1:])
            print(f"{name} first {speeds[0]:.3f} tok/s, repeat mean {repeat:.3f} tok/s, "
                  f"first vs repeats {100 * (speeds[0] / repeat - 1):+.2f}%")
        digest = hashlib.sha256(str(tokens).encode("ascii")).hexdigest()
        print(f"{name} median {statistics.median(speeds):.3f} tok/s, output SHA256 {digest}", flush=True)


def check_chunk_parity(args, context, env, prompts, *, followup=None):
    """Compare every prompt logit, greedy IDs and draft counts across resident runs."""
    reference = {}
    spacing = 2048 if env.get("TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX") == "0" else 1024
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp) / "prompt.bin"
        for chunk in (1024, 2048):
            cached = chunk == 2048 and followup is not None
            settings = dict(env, TINTERO_QWEN4_PREFILL_CHUNK=str(chunk), TINTERO_QWEN4_TOP20="0",
                            TINTERO_QWEN4_PREFIX=str(int(cached)),
                            TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM=str(int(chunk == 2048)),
                            TINTERO_QWEN4_DUMP_LOGITS=str(dump))
            # Exercise the default checkpoint policy in a fresh resident process.
            if cached:
                for key in ("TINTERO_PREFIX_PERSIST_DIR", "TINTERO_QWEN4_PREFIX_TURN",
                            "TINTERO_QWEN4_PREFIX_WINDOWS", "TINTERO_QWEN4_APPEND_END",
                            "TINTERO_QWEN4_PREFIX_FORK", "TINTERO_QWEN4_SYSTEM_PREFIX_MIB"):
                    settings.pop(key, None)
            engine = StrataEngine(args.engine, ["--model", str(args.model), "--max-context", str(context)],
                                  log=args.log, env=settings)
            try:
                def check(name, ids, reuse=0):
                    dump.unlink(missing_ok=True)
                    tokens, timing = generate(engine, ids, 33, expected_reuse=reuse if cached else 0)
                    logits = dump.read_bytes()
                    if len(logits) != 248320 * 4 or len(tokens) != 33:
                        raise RuntimeError(f"Incomplete IQ3_XXS output at {len(ids)} tokens")
                    result = logits, tokens, timing["drafts_accepted"], timing["drafts_offered"]
                    key = len(ids), name
                    if chunk == 1024:
                        reference[key] = result
                        return tokens
                    for field, a, b in zip(("logits", "IDs", "accepted", "offered"), reference[key], result):
                        if a != b:
                            raise RuntimeError(f"Different {field} at {len(ids)} tokens ({name})")
                    print(f"{name}: {len(ids)} tokens matched, reused {timing['reused']}, "
                          f"prompt SHA256 {hashlib.sha256(logits).hexdigest()}", flush=True)
                    return tokens

                for ids in prompts:
                    check("seed", ids)
                    if followup is None:
                        continue
                    n = len(ids)
                    if cached:
                        check("seed", ids, n)
                    check("edit", ids[:-8] + [300 if ids[-8] != 300 else 301] + ids[-7:], n - spacing)
                    if cached:
                        check("seed", ids, n - spacing)
                    partial = ids + prompts[0][:1027]
                    reply = check("append", partial, n)
                    check("turn", partial + reply + followup, len(partial) // spacing * spacing)
            finally:
                engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="First shard of the IQ3_XXS GGUF")
    parser.add_argument("--engine", default="build-hip/tintero")
    parser.add_argument("--log", default="qwen4-r9700.log", help="Append engine diagnostics here")
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--long", action="store_true", help="Also test 32K, 128K and a full 256K context including output")
    suite.add_argument("--decode", action="store_true",
                       help="Time 256 greedy decode steps at short and 4K inputs, plus 32K with --document")
    suite.add_argument("--decode-latency", action="store_true",
                       help="Run the decode suite with first vs repeat speeds, token gaps and Linux process reads")
    suite.add_argument("--chunk-parity", action="store_true",
                       help="Compare 1024 and split 2048 prefill on the R9700 with full FP32 prompt logits")
    suite.add_argument("--prefix-parity", action="store_true",
                       help="Compare cold 1024 with cached split 2048 across repeats, edits and chat turns")
    parser.add_argument("--document", type=Path, help="Benchmark excerpts of this UTF-8 file and their repeats")
    parser.add_argument("--include-120k", action="store_true",
                        help="Also decode after 122880 input tokens from --document in a 128K context")
    args = parser.parse_args()
    decode = args.decode or args.decode_latency or args.chunk_parity or args.prefix_parity
    if args.include_120k and not (decode and args.document):
        parser.error("--include-120k requires --document and a decode or parity test")
    tokenizer, template = gguf_frontend(args.model)

    def chat_ids(text):
        prompt = template.render([{"role": "user", "content": text}], **effort_kwargs("none"))
        return tokenizer.encode(prompt, parse_special=True)

    repeated = "La luz del sol se refleja en las gotas de lluvia. "
    if decode:
        context = 131072 if args.include_120k else 65536
        short = chat_ids("Escribe un módulo de Python completo de 150 líneas para procesar ficheros CSV grandes. "
                         "Incluye pruebas unitarias y ejemplos. Empieza con el código.")
        prose = chat_ids("Escribe en español una guía detallada de 900 palabras sobre la formación del arcoíris "
                         "y la óptica, con ejemplos y experimentos sencillos.")
        prose = tokenizer.encode(repeated * 600)[:4096 - len(prose)] + prose
        required = (122880 if args.include_120k else 32768) - len(short)
    else:
        context = LONG_CONTEXT if args.long else 8192
        chat = chat_ids("Explica en español cómo se forma un arcoíris en unas 60 palabras.")
        block = tokenizer.encode(repeated * 32)
        lengths = [4096]
        if args.long:
            lengths.extend([32 * 1024, 128 * 1024, LONG_CONTEXT - OUTPUT_TOKENS])
        required = sum(lengths) - len(chat)
    if args.document:
        source = tokenizer.encode(args.document.read_text(encoding="utf-8"))
        if len(source) < required:
            parser.error(f"--document needs at least {required} tokens, got {len(source)}")
    env = dict(os.environ, TINTERO_QWEN4_KV="f16", TINTERO_QWEN4_PREFIX="0")
    if args.chunk_parity or args.prefix_parity:
        prompts = [prose] if args.prefix_parity else [prose[-n:] for n in (1025, 2047, 2048, 2049, 3073, 4095, 4096)]
        if args.document:
            prompts.append(source[:32768 - len(short)] + short)
            if args.include_120k:
                prompts.append(source[:required] + short)
        check_chunk_parity(args, context, env, prompts, followup=short if args.prefix_parity else None)
        return
    if args.document and not decode:
        env["TINTERO_QWEN4_PLE_STATS"] = "1"
    start = time.monotonic()
    engine = StrataEngine(args.engine, ["--model", str(args.model), "--max-context", str(context)],
                          log=args.log, env=env)
    try:
        print(f"Startup {time.monotonic() - start:.3f} s", engine.info, flush=True)
        if engine.info.get("engine") != "qwen4-native" or engine.info.get("gpus") != 1:
            raise RuntimeError("Expected the single-GPU native Qwen4 engine")
        if decode:
            measure_decode(engine, short, prose, source[:32768 - len(short)] + short if args.document else None,
                           document_120k=source[:required] + short if args.include_120k else None,
                           latency=args.decode_latency)
            return
        if args.document:
            measure_document(engine, source, lengths, block, chat)
            return
        for question, answer in (("Responde solo con el nombre de la capital de España.", "Madrid"),
                                 ("¿Cuánto es 17 + 25? Responde solo con el número.", "42")):
            tokens, _ = generate(engine, chat_ids(question), 16)
            response = tokenizer.decode(tokens).split("<|im_end|>")[0].strip()
            print(question, repr(response), tokens, flush=True)
            if response.rstrip(".") != answer:
                raise RuntimeError(f"Expected {answer!r}")
        for length in [len(chat), 512, *lengths]:
            extra = length - len(chat)
            ids = (block * (extra // len(block) + 1))[:extra] + chat
            measure(engine, tokenizer, ids)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
