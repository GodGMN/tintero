"""Compare cold, RAM and disk prefix reuse on the same A/B/C/A greedy workload."""
import argparse
from contextlib import redirect_stdout
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.server import StrataEngine
from gguf_reader import GGUFFile
from tools.qwen4_batch_bench import generate, memory_peaks, parity, summarize


def run(args, mode, directory, prompts):
    disk = args.disk_mib if mode == "disk" else 0
    ram = args.ram_mib if mode == "ram" else 0
    slots = 1 if mode == "cold" else 3
    # The common launcher checks Inkling's slot count before dispatching to Qwen4.
    env = dict(os.environ, TINTERO_PREFIX_PERSIST_DIR="", TINTERO_SLOT_DISK_DIR=str(directory), IK2_BATCH="1",
               IK2_CACHE_SLOTS="1", IK2_SLOT_PARK_MIB="0", IK2_SLOT_DISK_MIB="0")
    if args.arch in ("qwen4exp", "qwen35"):
        env.update(TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_BATCH="1", TINTERO_QWEN4_BATCH_TRACE="1",
                   TINTERO_QWEN4_CACHE_SLOTS=str(slots), TINTERO_QWEN4_SLOT_PARK_MIB=str(ram),
                   TINTERO_QWEN4_SLOT_DISK_MIB=str(disk), TINTERO_QWEN4_MTP="0")
    else:
        env.update(IK2_CACHE_SLOTS=str(slots), IK2_SLOT_PARK_MIB=str(ram),
                   IK2_SLOT_DISK_MIB=str(disk), IK2_SLOT_TRACE="1")
    log = directory / f"{mode}.log"
    config = ["--model", str(args.model), "--max-context", str(args.context), "--eos", "999999"]
    engine = StrataEngine(str(args.engine.resolve()), config, log=str(log), env=env)
    try:
        if engine.info.get("cache_slots") != slots or engine.info.get("slot_disk_mib", 0) != disk:
            raise RuntimeError(f"unexpected {mode} settings: {engine.info}")
        with memory_peaks(engine.proc.pid, args.gpu) as peaks:
            results = []
            for i in (0, 1, 2, 0):
                result = generate(engine, prompts[i], args.tokens)
                for key in ("prompt_ms", "hits", "lookups", "upload_mib", "disk_mib"):
                    if key in engine.last:
                        result[key] = engine.last[key]
                results.append(result)
    finally:
        engine.close()
    if any(r["tokens"] != args.tokens or r["finish"] != "length" for r in results):
        raise RuntimeError(f"incomplete {mode} generation")
    parity(results[-1], results[0])
    reused = results[-1]["reused"]
    if reused != (0 if mode == "cold" else args.depth):
        raise RuntimeError(f"{mode} reused {reused} of {args.depth} tokens")
    reads = re.findall(r"disk_restored_bytes=(\d+) disk_restore_ms=([\d.]+)", log.read_text(errors="replace"))
    if bool(reads) != bool(disk):
        raise RuntimeError(f"unexpected {mode} disk restores: {reads}")
    report = {"mode": mode, "prompt_tokens": args.depth, **summarize(results), **peaks,
              "disk_reads": [{"bytes": int(n), "ms": float(ms)} for n, ms in reads]}
    return results[-1], report


def restart(args, directory, prompt):
    cache = directory / "persistent"
    cache.mkdir(mode=0o700)
    env = dict(os.environ, TINTERO_PREFIX_PERSIST_MIB=str(args.disk_mib),
               IK2_BATCH="1", IK2_CACHE_SLOTS="1", IK2_SLOT_PARK_MIB="0", IK2_SLOT_DISK_MIB="0",
               TINTERO_QWEN4_PREFIX="1", TINTERO_QWEN4_MTP="0", TINTERO_QWEN4_BATCH="1",
               TINTERO_QWEN4_CACHE_SLOTS="1", TINTERO_QWEN4_SLOT_PARK_MIB="0", TINTERO_QWEN4_SLOT_DISK_MIB="0")
    config = ["--model", str(args.model), "--max-context", str(args.context), "--eos", "999999"]
    qwen = args.arch in ("qwen4exp", "qwen35")
    if qwen:
        # Allow the default 4096-token smoke test to save a checkpoint.
        env.setdefault("TINTERO_PREFIX_PERSIST_STEP", "1024")
    saved = args.depth
    extended = prompt + [101, 102, 103, 104]
    refs = {}
    for mode, ids in (("save", prompt), ("resume", prompt), ("append", extended), ("cold_append", extended)):
        log = directory / f"{mode}.log"
        env["TINTERO_PREFIX_PERSIST_DIR"] = "" if mode == "cold_append" else str(cache)
        start = time.perf_counter()
        with redirect_stdout(sys.stderr):
            engine = StrataEngine(str(args.engine.resolve()), config, log=str(log), env=env)
        startup = time.perf_counter() - start
        try:
            result = generate(engine, ids, args.tokens)
        finally:
            engine.close()
        if result["tokens"] != args.tokens or result["finish"] != "length":
            raise RuntimeError(f"incomplete {mode} generation")
        trace = log.read_text(errors="replace")
        if qwen and mode == "save":
            ends = re.findall(r"prefix archive: saved_tokens=\d+\.\.(\d+) bytes=", trace)
            if not ends or not 0 < int(ends[-1]) < args.depth:
                raise RuntimeError(f"no Qwen4 checkpoint before the prompt end, check depth, step and budget: {trace[-800:]}")
            saved = int(ends[-1])
        label = "prefix archive" if qwen else "persistent prefix"
        hit = re.search(label + r": loaded_tokens=(\d+) bytes=(\d+) read_ms=([\d.]+)", trace)
        expected = saved if mode in ("resume", "append") else 0
        if bool(hit) != bool(expected) or (hit and int(hit[1]) != expected):
            raise RuntimeError(f"unexpected {mode} persistence trace: {trace[-800:]}")
        if result["reused"] != expected:
            raise RuntimeError(f"unexpected {mode} reuse of {result['reused']} tokens, expected {expected}")
        if len(ids) in refs:
            parity(result, refs[len(ids)])
        refs[len(ids)] = result
        print(json.dumps({"mode": mode, "prompt_tokens": len(ids), "startup_s": round(startup, 3),
                          "restored_bytes": int(hit[2]) if hit else 0, "read_ms": float(hit[3]) if hit else 0,
                          **summarize([result])["clients"][0]}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--directory", type=Path, help="Existing directory on the target SSD")
    parser.add_argument("--depth", type=int, default=4096)
    parser.add_argument("--context", type=int, default=8192)
    parser.add_argument("--tokens", type=int, default=16)
    parser.add_argument("--disk-mib", type=int, default=4096)
    parser.add_argument("--ram-mib", type=int, default=2048, help="Use 0 to skip the RAM control")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--restart", action="store_true", help="Restart between turns and test exact and extended prompts")
    args = parser.parse_args()
    if args.tokens < 2 or args.depth < 1 or args.depth + args.tokens + (4 if args.restart else 0) > args.context:
        parser.error("use at least two generated tokens and a prompt that fits with the reply")
    if args.disk_mib <= 0 or args.ram_mib < 0:
        parser.error("invalid cache budget")
    args.arch = GGUFFile(args.model).metadata.get("general.architecture")
    if args.arch not in ("qwen4exp", "qwen35", "inkling2", "inkling2_loop"):
        parser.error(f"unsupported model architecture: {args.arch}")
    # Distinct token IDs from the first position prevent accidental shared prefixes.
    prompts = [[1000 + i + 3 * ((j * 47 + j // 127) % 4000) for j in range(args.depth)] for i in range(3)]
    with tempfile.TemporaryDirectory(dir=args.directory) as tmp:
        if args.restart:
            restart(args, Path(tmp), prompts[0])
            return
        modes = ("cold", "ram", "disk") if args.ram_mib else ("cold", "disk")
        for mode in modes:
            with redirect_stdout(sys.stderr):
                result, report = run(args, mode, Path(tmp), prompts)
            if mode == "cold":
                cold = result
            else:
                parity(result, cold)
            print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
