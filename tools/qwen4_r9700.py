#!/usr/bin/env python3
"""Check Qwen4 chat and measure repeatable greedy generation in one resident process."""

import argparse
import os
import statistics
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import effort_kwargs
from serve.server import StrataEngine, gguf_frontend

OUTPUT_TOKENS = 48
LONG_CONTEXT = 256 * 1024


def generate(engine, ids, limit):
    stream = engine.generate(ids, limit, {"temperature": 0.0}, threading.Event())
    tokens = [token for token in stream if token is not None]
    timing = engine.last
    if (timing["reused"] or timing["prompt_tokens"] != len(ids) or
            timing["generated"] != len(tokens) or not tokens):
        raise RuntimeError(f"Unexpected token counts or prefix reuse: {timing}")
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="First shard of the IQ3_XXS GGUF")
    parser.add_argument("--engine", default="build-hip/tintero")
    parser.add_argument("--log", default="qwen4-r9700.log", help="Append engine diagnostics here")
    parser.add_argument("--long", action="store_true", help="Also test 32K, 128K and a full 256K context including output")
    args = parser.parse_args()
    tokenizer, template = gguf_frontend(args.model)

    def chat_ids(text):
        prompt = template.render([{"role": "user", "content": text}], **effort_kwargs("none"))
        return tokenizer.encode(prompt, parse_special=True)

    env = dict(os.environ, TINTERO_QWEN4_KV="f16", TINTERO_QWEN4_PREFIX="0")
    start = time.monotonic()
    context = LONG_CONTEXT if args.long else 8192
    engine = StrataEngine(args.engine, ["--model", str(args.model), "--max-context", str(context)],
                          log=args.log, env=env)
    try:
        print(f"Startup {time.monotonic() - start:.3f} s", engine.info, flush=True)
        if engine.info.get("engine") != "qwen4-native" or engine.info.get("gpus") != 1:
            raise RuntimeError("Expected the single-GPU native Qwen4 engine")
        for question, answer in (("Responde solo con el nombre de la capital de España.", "Madrid"),
                                 ("¿Cuánto es 17 + 25? Responde solo con el número.", "42")):
            tokens, _ = generate(engine, chat_ids(question), 16)
            response = tokenizer.decode(tokens).split("<|im_end|>")[0].strip()
            print(question, repr(response), tokens, flush=True)
            if response.rstrip(".") != answer:
                raise RuntimeError(f"Expected {answer!r}")
        chat = chat_ids("Explica en español cómo se forma un arcoíris en unas 60 palabras.")
        block = tokenizer.encode("La luz del sol se refleja en las gotas de lluvia. " * 32)
        lengths = [len(chat), 512, 4096]
        if args.long:
            lengths.extend([32 * 1024, 128 * 1024, LONG_CONTEXT - OUTPUT_TOKENS])
        for length in lengths:
            extra = length - len(chat)
            ids = (block * (extra // len(block) + 1))[:extra] + chat
            measure(engine, tokenizer, ids)
    finally:
        engine.close()


if __name__ == "__main__":
    main()
