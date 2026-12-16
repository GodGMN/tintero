#!/usr/bin/env python3
"""Download verified GGUF shards and benchmark Tintero's text protocol on Apple Silicon."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tarfile
import tempfile
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "iq2": ("unsloth/Qwen4-35B-A3B-GGUF", [
        ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf", 11876524128,
         "a3279790ac5ed52479275f9d7877f473f98261620541184d51a46d4414e2cc3b"),
        ("UD-IQ2_XXS/Qwen4-35B-A3B-UD-IQ2_XXS-00002-of-00002.gguf", 11520258240,
         "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4")]),
    "iq3-mmap": ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF", [
        ("Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf", 15537914144,
         "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"),
        ("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf", 21760487616,
         "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e")]),
}

# Qwen4 GGUF token IDs for "The capital of France is", Python Fibonacci and Spanish prose.
SMOKE = [760, 6511, 314, 9338, 369]
IQ2_REFERENCE = [11751, 13, 561, 6511, 314, 9564, 369, 19241]
CODE = [727, 73111, 1393, 1590, 198, 262, 413, 307, 361, 220, 17, 25, 198, 285, 460,
        307, 198, 262, 460, 73111, 1393, 12, 16, 8, 478, 73111, 1393, 12, 17, 8, 271]
PROSE = [1642, 1147, 193133, 1538, 89249, 18292, 49293, 88411, 4931, 48633, 13, 4770,
         42076, 85125, 10122, 240570, 1147, 181961, 374, 220522, 4931, 72969, 13, 198]


def download(quant, first):
    repo, shards = MODELS[quant]
    first.parent.mkdir(exist_ok=True)
    for i, (name, size, digest) in enumerate(shards, 1):
        target = first.with_name(first.name.replace("00001-of", f"{i:05d}-of"))
        part = target.with_suffix(".part")
        path = target if target.exists() else part
        print("Checking", target, flush=True)
        if path == part:
            have = part.stat().st_size if part.exists() else 0
            if shutil.disk_usage(first.parent).free < size - have + (5 << 30):
                raise RuntimeError(f"Insufficient disk space for {name} plus 5 GiB reserve")
            if have < size:
                subprocess.run(["curl", "-fL", "--retry", "4", "-C", "-", "-o", str(part),
                                f"https://huggingface.co/{repo}/resolve/main/{name}"], check=True)
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for data in iter(lambda: f.read(4 << 20), b""):
                sha.update(data)
        if path.stat().st_size != size or sha.hexdigest() != digest:
            raise RuntimeError(f"Wrong size or SHA256 for {path}. Move it aside before retrying.")
        if path == part:
            part.rename(target)


def benchmark(cmd, cases, out, timeout=1800, reference=None):
    with (out / "engine.log").open("w") as log, (out / "results.jsonl").open("w") as results:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True)
        timer = threading.Timer(timeout, proc.kill)
        timer.start()
        try:
            def read():
                line = proc.stdout.readline()
                if not line or line.startswith(("ERR", "END")):
                    raise RuntimeError(line or "Engine exited or timed out. Check engine.log")
                print(line, end="", file=log, flush=True)
                return line.split()

            info = read()
            if "engine_kind=qwen4" not in info or read()[0] != "READY":
                raise RuntimeError(f"Unexpected handshake {info}")
            for label, prompt, count in cases:
                print(label, len(prompt), flush=True)
                print("GEN", count, "temperature=0", ",".join(map(str, prompt)), file=proc.stdin, flush=True)
                tokens = []
                while True:
                    row = read()
                    if row[0] == "T":
                        tokens.append(int(row[1]))
                    elif row[0] == "DONE":
                        break
                if (row[5] not in ("length", "stop") or int(row[2]) != len(prompt)
                        or int(row[1]) != len(tokens) or (count and not tokens) or int(row[-1])):
                    raise RuntimeError(f"Bad or cached result {row}")
                pp, dec = map(float, row[3:5])
                result = dict(case=label, prompt=len(prompt), tokens=tokens, prefill_ms=pp, decode_ms=dec,
                              prefill_tps=1000 * len(prompt) / pp if pp else None,
                              decode_tps=1000 * (len(tokens)-1) / dec if dec and len(tokens)>1 else None)
                if label == "smoke" and reference is not None:
                    result["cpu_reference_match"] = tokens == reference
                    if tokens != reference:
                        print("Greedy tokens differ from CPU. Continuing for diagnostics.", flush=True)
                print(json.dumps(result), file=results, flush=True)
                print(result, flush=True)
            print("QUIT", file=proc.stdin, flush=True)
            if proc.wait(timeout=30):
                raise RuntimeError("Engine failed on shutdown")
        finally:
            timer.cancel()
            if proc.poll() is None:
                proc.kill()
            proc.wait()


def memory_summary(log):
    # sysctl uses the Mac's decimal separator, including in vm.swapusage.
    swap = [float(value.replace(",", ".")) for value in re.findall(
        r"vm\.swapusage:.*?used\s*=\s*(\d+(?:[.,]\d+)?)M", log)]
    free = [int(value) for value in re.findall(r"System-wide memory free percentage:\s*(\d+)%", log)]
    summary = {}
    if swap:
        summary.update(swap_start_mib=swap[0], swap_peak_mib=max(swap), swap_last_mib=swap[-1])
    if free:
        summary["min_free_percent"] = min(free)
    page_size = re.search(r"page size of (\d+) bytes", log)
    wired = [int(value) for value in re.findall(r"Pages wired down:\s*(\d+)", log)]
    if page_size and wired:
        summary["peak_wired_mib"] = round(max(wired) * int(page_size[1]) / (1 << 20), 2)
    return summary


def monitor(out, stop):
    with (out / "memory.log").open("w") as log:
        while True:
            print(time.time(), file=log, flush=True)
            for cmd in (["vm_stat"], ["sysctl", "vm.swapusage"], ["memory_pressure", "-Q"]):
                subprocess.run(cmd, stdout=log, stderr=log)
            if stop.wait(5):
                return


@contextmanager
def wired_limit(out, raise_limit):
    key = "iogpu.wired_limit_mb"
    previous = None
    try:
        if raise_limit:
            value = int(subprocess.check_output(["sysctl", "-n", key]))
            if value < 13312:
                subprocess.run(["sudo", "sysctl", f"{key}=13312"], check=True)
                previous = value
        with (out / "system.log").open("a") as log:
            subprocess.run(["sysctl", key], stdout=log, stderr=log)
        yield
    finally:
        if previous is not None:
            subprocess.run(["sudo", "sysctl", f"{key}={previous}"], check=True)
            restored = int(subprocess.check_output(["sysctl", "-n", key]))
            with (out / "system.log").open("a") as log:
                print(f"{key} after restore: {restored}", file=log)
            if restored != previous:
                raise RuntimeError(f"Expected {key}={previous} after restore, got {restored}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("quant", choices=MODELS, default="iq2", nargs="?")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--cpu-moe", action="store_true",
                        help="map routed experts on CPU with the same IQ2 shards (already on for iq3-mmap)")
    parser.add_argument("--wired-13", action="store_true", help="temporarily request 13312 MiB via sudo")
    args = parser.parse_args()
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        parser.error("Use an Apple Silicon Mac with native Python 3")
    os.chdir(ROOT)
    run(args)


def run(args):
    cfg = json.loads((ROOT / f"docs/qwen4/metal-16gb-{args.quant}.json").read_text())
    engine_args = cfg["args"]
    if args.cpu_moe and "--cpu-moe" not in engine_args:
        engine_args.append("--cpu-moe")
    mode = "iq2-mmap" if args.quant == "iq2" and "--cpu-moe" in engine_args else args.quant
    out = Path(tempfile.mkdtemp(prefix=f"metal-{mode}-", dir="."))
    try:
        with (out / "system.log").open("w") as log:
            subprocess.run(["sw_vers"], stdout=log)
            subprocess.run(["sysctl", "machdep.cpu.brand_string", "hw.memsize", "iogpu.wired_limit_mb"],
                           stdout=log, stderr=log)
            print("free_bytes", shutil.disk_usage(".").free, file=log)
            print("engine_args", json.dumps(engine_args), file=log)
        subprocess.run([cfg["exe"], "--help"], check=True)
        download(args.quant, Path(engine_args[engine_args.index("--model") + 1]))
        cases = [("smoke", SMOKE, 8)]
        for n in ([512] if args.quick else [512, 2048, 8192]):
            for label, ids in [("code", CODE), ("prose", PROSE)]:
                cases.append((label, (ids * (n // len(ids) + 1))[:n], 0 if n == 8192 else 64))
        stop = threading.Event()
        thread = threading.Thread(target=monitor, args=(out, stop), daemon=True)
        thread.start()
        try:
            with wired_limit(out, args.wired_13):
                benchmark([cfg["exe"], "--serve", *engine_args], cases, out,
                          reference=IQ2_REFERENCE if args.quant == "iq2" else None)
        finally:
            stop.set()
            thread.join()
            memory = out / "memory.log"
            if memory.exists():
                summary = memory_summary(memory.read_text(errors="replace"))
                (out / "memory.json").write_text(json.dumps(summary, indent=2) + "\n")
                print("System memory:", summary, flush=True)
    except BaseException:
        (out / "failure.log").write_text(traceback.format_exc())
        raise
    finally:
        archive = out.with_suffix(".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(out, arcname=out.name)
        print("Diagnostics:", archive.resolve())


if __name__ == "__main__":
    main()
