#!/usr/bin/env python3
"""Check Qwen4 system checkpoint reuse against cold prefill with a local GGUF."""

import argparse
import hashlib
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from serve.server import Service, StrataEngine, gguf_frontend


def run(args, frontend, directory, mib):
    logits = directory / "logits.bin"
    env = dict(os.environ, TINTERO_QWEN4_PREFIX=str(int(mib > 0)), TINTERO_QWEN4_BATCH="1",
               TINTERO_QWEN4_SLOT_PARK_MIB="0", TINTERO_QWEN4_SYSTEM_PREFIX_MIB=str(mib),
               TINTERO_QWEN4_PREFILL_CHUNK="512", TINTERO_QWEN4_PREFILL_WINDOW="2048",
               TINTERO_QWEN4_DUMP_LOGITS=str(logits))
    engine = StrataEngine(str(args.engine.resolve()), ["--model", str(args.model), "--max-context", "8192"],
                          log=str(args.logs / f"prefix-{mib}.log"), env=env)
    try:
        service = Service(engine, *frontend, model_name="qwen4")
        results = []
        # The user text spans more than a chunk, so the ordinary last-chunk
        # checkpoint cannot cover a switch between A and B.
        sequence = (("A", "cold"), ("B", "system"), ("A", "system"),
                    ("C", "cold"), ("A", "system"), ("A", "exact"))
        for name, source in sequence:
            system = ("Use inventory policy " + ("2" if name == "C" else "1") + ".\n" +
                      "".join(f"Rule {i}: verify the warehouse and the item code before booking a shipment.\n"
                              for i in range(72)))
            user = f"Summarize list {name}.\n" + "".join(f"Item {i}, aisle {name}, stock count pending.\n"
                                                        for i in range(60))
            tools = [{"type": "function", "function": {"name": "find_item", "description": "Check inventory",
                                                         "parameters": {"type": "object", "properties": {}}}}]
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            kwargs = {"enable_thinking": False}
            ids, _, limit = service.prepare(messages, tools, kwargs, 24, guard=False)
            hint = kwargs.get("_qwen4_system")
            if mib and not hint:
                raise RuntimeError("no system checkpoint advertised or no eligible Qwen4 template")
            sampling = {"temperature": 0, "seed": 42, "_qwen4_system": hint}
            logits.unlink(missing_ok=True)
            start = time.perf_counter()
            out = [t for t in engine.generate(ids, limit, sampling, threading.Event()) if t is not None]
            elapsed = (time.perf_counter() - start) * 1000
            fingerprint = hashlib.sha256(logits.read_bytes()).hexdigest()
            reused = engine.last["reused"]
            if not out:
                raise RuntimeError("empty model output")
            print(f"{mib:4} MiB {name}  reused {reused:4}/{len(ids)}  "
                  f"prefill {engine.last['prompt_ms']:7.1f} ms  total {elapsed:7.1f} ms")
            if mib:
                target = {"cold": 0, "system": hint.tokens // 512 * 512, "exact": len(ids)}[source]
                if reused != target:
                    raise RuntimeError(f"expected {target} reused tokens, got {reused}. Check the RAM budget.")
            results.append((out, fingerprint))
        return results
    finally:
        engine.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("build/tintero"))
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--logs", type=Path, required=True)
    parser.add_argument("--mib", type=int, default=384)
    args = parser.parse_args()
    if not 1 <= args.mib <= 16384:
        parser.error("--mib must be in 1..16384")
    args.logs.mkdir(parents=True, exist_ok=True)
    frontend = gguf_frontend(args.model)
    with tempfile.TemporaryDirectory() as directory:
        cold = run(args, frontend, Path(directory), 0)
        warm = run(args, frontend, Path(directory), args.mib)
    for i, (reference, actual) in enumerate(zip(cold, warm, strict=True)):
        if reference != actual:
            raise RuntimeError(f"output IDs or initial logits differ on turn {i + 1}")
    print("System prefix reuse, token IDs and first logits match the cold reference.")


if __name__ == "__main__":
    main()
