"""One resident model, greedy decoding and the same token IDs for both engines.

Run once per binary. Apply the same external RAM and GPU limits to both runs.
The JSONL results include prompt and generated token IDs for logits.cpp replay.
"""
import argparse
import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from strata_tokenizer import Tokenizer


def cases():
    yield "warm", "Responde con la letra A.", 12
    yield "arith", "¿Cuánto es 37 multiplicado por 19? Responde únicamente con el número entero.", 128
    yield "json", ("Devuelve solo un objeto JSON sin markdown con las claves ciudad y pais para la "
                   "capital de Portugal. Usa los nombres en español."), 160
    yield "code", ("Write just a Python function named stable_unique(xs) that returns unique integers "
                   "preserving first occurrence, in linear time. Include no tests."), 192
    records = [f"El registro {i:03d} contiene el número {i*11+23}." for i in range(84)]
    yield "long", "\n".join(records) + "\n¿Qué número contiene el registro 052? Responde solo con el número.", 128


def chat(text):
    return '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]' + text + '[/INST]'


def disk_reads(proc):
    try:
        for line in Path(f"/proc/{proc.pid}/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


def read_line(proc):
    line = proc.stdout.readline()
    if not line or line.startswith("ERR"):
        raise RuntimeError(line.strip() or f"engine exited ({proc.poll()})")
    return line.split()


def native(proc, ids, limit, *, expected_reuse=0, progress=None, force_logits=False):
    # A neutral bias exercises full-logit sampling with the same greedy result.
    bias = "logit_bias=0:0 " if force_logits else ""
    proc.stdin.write(f"GEN {limit} temperature=0 {bias}" + ",".join(map(str, ids)) + "\n")
    proc.stdin.flush()
    tokens = []
    while True:
        row = read_line(proc)
        if row[0] == "PP" and progress is not None:
            progress.append((int(row[1]), float(row[3])))
        elif row[0] == "T":
            tokens.append(int(row[1]))
        elif row[0] == "DONE":
            if int(row[8]) != expected_reuse or int(row[2]) != len(ids) or int(row[1]) != len(tokens):
                raise ValueError(f"unexpected reuse or token count {row}")
            return tokens, float(row[3]), float(row[4]), {"done": row}


def request(port, path, body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as response:
        return json.load(response)


def reference(port, ids, limit):
    result = request(port, "completion", dict(prompt=ids, n_predict=limit, temperature=0, seed=42,
                                              cache_prompt=False, return_tokens=True))
    timing = result["timings"]
    if timing["prompt_n"] != len(ids):
        raise ValueError(f"reference evaluated {timing['prompt_n']} of {len(ids)} prompt tokens")
    return result["tokens"], timing["prompt_ms"], timing["predicted_ms"], {"timings": timing}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", choices=("llama", "tintero"))
    parser.add_argument("model", type=Path)
    parser.add_argument("--exe")
    parser.add_argument("--port", type=int, default=8811)
    parser.add_argument("--max-tokens", type=int, default=192)
    parser.add_argument("--rounds", type=int, default=1)
    parser.add_argument("--chunk", type=int)
    args = parser.parse_args()
    tok = Tokenizer.from_gguf(args.model)
    prompts = [(label, tok.encode(chat(text), parse_special=True), min(limit, args.max_tokens))
               for label, text, limit in cases()]
    is_ref = args.engine == "llama"
    if is_ref:
        cmd = [args.exe or "llama-server", "-m", args.model, "--port", str(args.port), "-c", "4096",
               "-np", "1", "-b", "512", "-ub", "256", "-t", "8", "--no-cache-prompt", "--cache-ram", "0",
               "--fit", "on", "--fit-target", "512", "--no-warmup", "--no-context-shift"]
    else:
        cmd = [args.exe or "build/tintero", "--model", args.model, "--serve", "--max-context", "4096"]
        if args.chunk:
            cmd += ["--chunk", str(args.chunk)]
    launched = time.monotonic()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=sys.stderr if is_ref else subprocess.PIPE, text=True)
    try:
        if is_ref:
            deadline = time.monotonic() + 600
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    request(args.port, "health")
                    break
                except urllib.error.URLError:
                    time.sleep(.5)
            else:
                raise RuntimeError("llama-server did not become ready")
        else:
            while read_line(proc)[0] != "READY":
                pass
        ready_s = time.monotonic() - launched
        for iteration in range(args.rounds):
            for label, ids, limit in prompts:
                if iteration and label == "warm":
                    continue
                before = disk_reads(proc)
                start = time.monotonic()
                tokens, pp, tg, extra = (reference(args.port, ids, limit) if is_ref else native(proc, ids, limit))
                wall = time.monotonic() - start
                after = disk_reads(proc)
                if before is not None and after is not None:
                    extra["read_bytes"] = after - before
                print(json.dumps(dict(engine=args.engine, model=args.model.name, case=label, iteration=iteration,
                                      ids=ids, output=tokens, pp_ms=pp, tg_ms=tg, wall_s=wall, ready_s=ready_s,
                                      text=tok.decode(tokens), **extra), ensure_ascii=False), flush=True)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


if __name__ == "__main__":
    main()
