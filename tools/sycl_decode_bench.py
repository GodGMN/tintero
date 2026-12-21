"""Measure resident SYCL prefill and decode throughput from the repository root."""
import argparse
import json
from pathlib import Path
import statistics
import threading

from serve.frontend import effort_kwargs
from serve.server import StrataEngine, engine_args, gguf_frontend


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("docs/qwen4/sycl-b50-resident.json"))
    parser.add_argument("--exe", help="Override the executable from the preset")
    parser.add_argument("--no-xmx", action="store_true", help="Remove --xmx from the preset for comparison")
    parser.add_argument("--prompt", default="Explica en español cómo se forma un arcoíris en unas 60 palabras.")
    parser.add_argument("--max-context", type=int, help="Override the context for this benchmark only")
    parser.add_argument("--pad-to", type=int, help="Prepend synthetic context to reach this many input tokens")
    parser.add_argument("--tokens", type=int, default=48)
    parser.add_argument("--runs", type=int, default=3, help="Timed repetitions after one warm-up")
    options = parser.parse_args()
    if options.tokens < 2 or options.runs < 1:
        parser.error("Choose at least two tokens and one timed repetition")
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
    tokenizer, template = gguf_frontend(Path(args[args.index("--model") + 1]))
    prompt = template.render([dict(role="user", content=options.prompt)], **effort_kwargs("none"))
    ids = tokenizer.encode(prompt, parse_special=True)
    length = options.pad_to if options.pad_to is not None else len(ids)
    if "--max-context" in args and length + options.tokens - 1 > int(args[args.index("--max-context") + 1]):
        parser.error("Prompt and generation exceed the configured context")
    if options.pad_to is not None:
        extra = options.pad_to - len(ids)
        if extra < 0:
            parser.error(f"The rendered prompt already has {len(ids)} tokens")
        block = tokenizer.encode("La luz del sol se refleja en las gotas de lluvia. " * 32, parse_special=False)
        ids = (block * ((extra + len(block) - 1) // len(block)))[:extra] + ids
    engine = StrataEngine(options.exe or cfg["exe"], args)
    speeds, prompts = [], []
    try:
        for i in range(options.runs + 1):
            stream = engine.generate(ids, options.tokens, {"temperature": 0}, threading.Event())
            output = [token for token in stream if token is not None]
            timing = engine.last
            if (len(output) < 2 or timing["decode_ms"] <= 0 or timing.get("reused", 0)
                    or timing["prompt_tokens"] != len(ids) or timing["prompt_ms"] <= 0):
                raise RuntimeError(f"Unusable timing or reused prompt: {timing}")
            speed = (len(output) - 1) * 1000 / timing["decode_ms"]
            if i == 0:
                reference = output
                print("tokens", json.dumps(output), flush=True)
            else:
                if output != reference:
                    raise RuntimeError(f"Greedy tokens differ from warm-up on run {i}: {output}")
                speeds.append(speed)
                prompts.append(timing["prompt_ms"])
            print(i or "warmup", timing, f"{speed:.3f} tok/s", flush=True)
    finally:
        engine.close()
    prompt_ms = statistics.median(prompts)
    print(f"Median: {statistics.median(speeds):.3f} tok/s, prompt {prompt_ms:.2f} ms, "
          f"prefill {len(ids) * 1000 / prompt_ms:.3f} tok/s")


if __name__ == "__main__":
    main()
