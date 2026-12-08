#!/usr/bin/env python3
"""Sweep the native Qwen4 VRAM expert cache cap and record expert traffic.

For each cap (and with or without the MTP head) the engine runs two workloads in its own process:

* ``code``: the four coding prompts of ``tools/ik2_http_bench.py --suite code``, ``--rounds`` times in one engine
  process (chat template, thinking off, greedy); the last round shows the warm, steady-state cache;
* ``long``: one long prompt (the first N tokens of ``serve/frontend.py``) followed by a short reply.

It reads the counters that ``TINTERO_QWEN4_PROFILE=1`` prints at exit (misses, bytes uploaded to VRAM and
bytes read from disk, split into prompt reading and decode) and the ``TINTERO_QWEN4_CACHE_TRACE`` lines, and
writes one JSON line per run plus a Markdown summary. The counters do not depend on the GPU's speed, so a run
on any CUDA card gives the miss counts for that cap. A HIP build runs it once the native Qwen4 engine is built for
HIP; until then the engine refuses Qwen4 models and the sweep stops with that message. The tok/s columns are estimates
from ``--base-tps``, ``--pcie-gbs`` and ``--nvme-gbs``, not measurements.

Example (24 GB card, 16 GB of RAM):

    python3 tools/qwen4_expert_cap_sweep.py --engine build/tintero \\
        --model models/qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \\
        --draft models/qwen4/mtp-Qwen4-35B-A3B-Q8_0.gguf --caps full,16384,14336,12288 --out sweep-out
"""

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "serve"), str(ROOT)]

CODE_PROMPTS = [
    "Write a complete Python module implementing an LRU cache with capacity, get and put. Include type hints, edge cases and unit tests. Return code only.",
    "Implement a TypeScript async function mapLimit that preserves input order and caps concurrency. Include tests and error handling. Return only code.",
    "Write PostgreSQL queries and test fixtures for ranking product sales per region. Include ties and months with no sales. Return SQL only.",
    "Implement a Rust iterator that merges two sorted vectors without duplicates. Include examples and tests. Return only code.",
]

TRAFFIC = re.compile(r"qwen4 expert traffic, (decode|prefill): (\d+) tokens, ([\d.]+) misses/token, ([\d.]+) MiB/token uploaded, "
                     r"([\d.]+) MiB/token from disk \((\d+) disk reads\), ([\d.]+) GiB uploaded")
TRACE = re.compile(r"qwen4 cache trace: tokens=(\d+) misses=(\d+) uploaded_mib=([\d.]+) disk_mib=([\d.]+) rows=(\d+)")
CACHE = re.compile(r"Qwen4 expert cache: (\d+) of (\d+) experts, ([\d.]+) GiB")
HOST = re.compile(r"Qwen4 pinned host expert pool: (\d+) of (\d+) experts, ([\d.]+) GiB")
LOADED = re.compile(r"Qwen4 GPU weights loaded: ([\d.]+) GiB on GPU \((\d+)/(\d+) MoE")
DONE = re.compile(r"^DONE (\d+) (\d+) ([\d.]+) ([\d.]+) (\S+) (\d+) (\d+)")


def tokenize(model: Path, long_tokens: int):
    from server import gguf_frontend   # noqa: E402  (serve/ on sys.path)
    tok, template = gguf_frontend(model)
    code = []
    for text in CODE_PROMPTS:
        rendered = template.render([{"role": "user", "content": text}], enable_thinking=False)
        code.append(tok.encode(rendered, parse_special=True))
    source = (ROOT / "serve/frontend.py").read_text(encoding="utf-8")
    ids = []
    while len(ids) < long_tokens:   # repeat the file if a longer prompt is asked for
        ids += tok.encode(source)
    return code, ids[:long_tokens]


def drop_page_cache(paths):
    """Ask the kernel to drop clean cached pages of the model files (unified-memory boxes such as the DGX Spark report
    page cache as used GPU memory, which would shrink the expert cache the engine sizes at start)."""
    for path in paths:
        try:
            fd = os.open(path, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
        except (OSError, AttributeError):
            pass


def run_engine(args, env, prompts, gen, log_path):
    if args.drop_page_cache:
        shards = sorted(args.model.parent.glob(re.sub(r"-\d{5}-of-(\d{5})", r"-*-of-\1", args.model.name)))
        drop_page_cache(shards + ([Path(env["_DRAFT"])] if env.get("_DRAFT") else []))
    cmd = [str(args.engine), "--model", str(args.model), "--ctx", str(args.ctx), "--serve"]
    if env.get("_DRAFT"):
        cmd += ["--draft", env.pop("_DRAFT")]
    full_env = dict(os.environ, **env)
    t0 = time.time()
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            env=full_env, text=True, bufsize=1)
    lines = []

    def pump():
        for line in proc.stdout:
            lines.append(line.rstrip("\n"))

    reader = threading.Thread(target=pump, daemon=True)
    reader.start()
    for ids in prompts:
        proc.stdin.write(f"GEN {gen} {','.join(map(str, ids))}\n")
    proc.stdin.flush()
    want = len(prompts)
    deadline = time.time() + args.timeout
    while sum(1 for x in lines if x.startswith("DONE ")) < want and proc.poll() is None and time.time() < deadline:
        time.sleep(0.2)
    proc.stdin.close()
    try:
        proc.wait(timeout=120)
    except subprocess.TimeoutExpired:
        proc.kill()
    reader.join(timeout=10)
    log_path.write_text("\n".join(x for x in lines if not x.startswith("T ")) + "\n")
    return lines, time.time() - t0, proc.returncode


def parse(lines):
    out = {"requests": [], "trace": []}
    for line in lines:
        if m := TRAFFIC.search(line):
            out[m[1]] = {"tokens": int(m[2]), "misses_per_token": float(m[3]), "upload_mib_per_token": float(m[4]),
                         "disk_mib_per_token": float(m[5]), "disk_reads": int(m[6]), "upload_gib": float(m[7])}
        elif m := TRACE.search(line):
            out["trace"].append({"tokens": int(m[1]), "misses": int(m[2]), "upload_mib": float(m[3]),
                                 "disk_mib": float(m[4]), "rows": int(m[5])})
        elif m := CACHE.search(line):
            out["cache_rows"], out["experts"], out["cache_gib"] = int(m[1]), int(m[2]), float(m[3])
        elif m := HOST.search(line):
            out["host_rows"], out["host_gib"] = int(m[1]), float(m[3])
        elif m := LOADED.search(line):
            out["gpu_gib"], out["resident_layers"] = float(m[1]), int(m[2])
        elif m := DONE.match(line):
            out["requests"].append({"emitted": int(m[1]), "prompt": int(m[2]), "prompt_ms": float(m[3]),
                                    "decode_ms": float(m[4]), "accepted": int(m[6]), "drafted": int(m[7]),
                                    "trace_len": len(out["trace"])})
        elif line.startswith("ERR ") or "tintero: " in line and ("error" in line.lower() or "requires" in line):
            out.setdefault("errors", []).append(line)
    return out


def per_request(res):
    """Split the cumulative decode trace at each DONE (trace granularity: TINTERO_QWEN4_CACHE_TRACE calls)."""
    rows, prev = [], {"tokens": 0, "misses": 0, "upload_mib": 0.0, "disk_mib": 0.0}
    for req in res["requests"]:
        cur = res["trace"][req["trace_len"] - 1] if req["trace_len"] else prev
        d_tok = cur["tokens"] - prev["tokens"]
        emitted = max(1, req["emitted"] - 1)
        rows.append({"emitted": req["emitted"], "fwd_tokens": d_tok,
                     "misses_per_emitted": (cur["misses"] - prev["misses"]) / emitted,
                     "upload_mib_per_emitted": (cur["upload_mib"] - prev["upload_mib"]) / emitted,
                     "disk_mib_per_emitted": (cur["disk_mib"] - prev["disk_mib"]) / emitted})
        prev = cur
    return rows


def estimate(upload_mib, disk_mib, args):
    """Decode tok/s range on the target card: serial (no overlap) and fully overlapped transfers."""
    base_s = 1.0 / args.base_tps
    xfer_s = upload_mib * (1 << 20) / (args.pcie_gbs * 1e9) + disk_mib * (1 << 20) / (args.nvme_gbs * 1e9)
    return 1.0 / (base_s + xfer_s), 1.0 / max(base_s, xfer_s)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", type=Path, default=ROOT / "build/tintero")
    ap.add_argument("--model", type=Path, required=True, help="first shard of the Qwen4 GGUF")
    ap.add_argument("--draft", type=Path, help="MTP head GGUF; runs every cap with and without it")
    ap.add_argument("--no-plain", action="store_true", help="with --draft, skip the runs without the head")
    ap.add_argument("--caps", default="full,16384,15360,14336,13312,12288",
                    help="comma list of TINTERO_QWEN4_EXPERT_CACHE_MIB values; 'full' leaves it unset")
    ap.add_argument("--host-mib", default="8192",
                    help="TINTERO_QWEN4_HOST_CACHE_MIB for every run ('auto' leaves it unset; 8192 ~ a 16 GB RAM box)")
    ap.add_argument("--workloads", default="code,long")
    ap.add_argument("--gen", type=int, default=512, help="max tokens per code prompt")
    ap.add_argument("--rounds", type=int, default=2,
                    help="times the four code prompts run in one process; the last round is the steady state")
    ap.add_argument("--long-tokens", type=int, default=16384)
    ap.add_argument("--long-gen", type=int, default=128)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--kv", default="", help="TINTERO_QWEN4_KV value (f16, q8, q4)")
    ap.add_argument("--trace", type=int, default=8, help="TINTERO_QWEN4_CACHE_TRACE period in decode calls")
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--base-tps", type=float, default=120.0, help="decode tok/s with every expert resident")
    ap.add_argument("--pcie-gbs", type=float, default=23.0)
    ap.add_argument("--nvme-gbs", type=float, default=4.0)
    ap.add_argument("--out", type=Path, default=Path("qwen4-expert-cap-sweep"))
    ap.add_argument("--drop-page-cache", action="store_true",
                    help="drop the model files' cached pages before each run (unified-memory GPUs)")
    ap.add_argument("--extra-env", action="append", default=[], help="KEY=VALUE added to every run")
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    code, long_ids = tokenize(args.model, args.long_tokens)
    if args.ctx < args.long_tokens + args.long_gen + 16:
        args.ctx = args.long_tokens + args.long_gen + 16
    drafts = [None]
    if args.draft:
        drafts = [str(args.draft)] if args.no_plain else [None, str(args.draft)]
    results = []
    for cap in args.caps.split(","):
        for draft in drafts:
            for wl in args.workloads.split(","):
                env = {"TINTERO_QWEN4_PROFILE": "1", "TINTERO_QWEN4_CACHE_TRACE": str(args.trace)}
                if cap != "full":
                    env["TINTERO_QWEN4_EXPERT_CACHE_MIB"] = cap
                if args.host_mib != "auto":
                    env["TINTERO_QWEN4_HOST_CACHE_MIB"] = args.host_mib
                if args.kv:
                    env["TINTERO_QWEN4_KV"] = args.kv
                for kv in args.extra_env:
                    k, _, v = kv.partition("=")
                    env[k] = v
                if draft:
                    env["_DRAFT"] = draft
                tag = f"cap{cap}-{'mtp' if draft else 'plain'}-{wl}"
                prompts, gen = (code * args.rounds, args.gen) if wl == "code" else ([long_ids], args.long_gen)
                print(f"[sweep] {tag} ...", flush=True)
                lines, wall, rc = run_engine(args, env, prompts, gen, args.out / f"{tag}.log")
                if any("native Qwen4 requires a CUDA build" in x for x in lines):
                    sys.exit("[sweep] this engine build has no native Qwen4 engine (HIP builds do not include it yet)")
                res = parse(lines)
                res.update(tag=tag, cap=cap, mtp=bool(draft), workload=wl, wall_s=round(wall, 1), returncode=rc,
                           host_mib=args.host_mib)
                res["per_request"] = per_request(res)
                res.pop("trace")
                emitted = sum(max(0, r["emitted"] - 1) for r in res["requests"])
                dec = res.get("decode")
                if dec and emitted:
                    scale = dec["tokens"] / emitted   # forward tokens per emitted token (MTP verifies 2)
                    res["decode_per_emitted"] = {
                        "misses": dec["misses_per_token"] * scale,
                        "upload_mib": dec["upload_mib_per_token"] * scale,
                        "disk_mib": dec["disk_mib_per_token"] * scale,
                    }
                with open(args.out / "results.jsonl", "a") as f:
                    f.write(json.dumps(res) + "\n")
                results.append(res)
                if res.get("errors") or rc not in (0, None):
                    print(f"[sweep] {tag}: rc={rc} {res.get('errors', [])[:3]}", flush=True)

    md = ["| cap MiB | MTP | workload | VRAM cache GiB | misses/tok (all) | misses/tok (steady) | MiB up/tok (steady) "
          "| MiB disk/tok (steady) | prefill MiB/prompt tok | est. decode tok/s (steady) |",
          "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in results:
        d = r.get("decode_per_emitted", {})
        pre = r.get("prefill", {})
        n_last = len(CODE_PROMPTS) if r["workload"] == "code" and len(r["per_request"]) > len(CODE_PROMPTS) else 1
        steady = r["per_request"][-n_last:]
        n_tok = sum(max(1, x["emitted"] - 1) for x in steady) or 1
        st = {k: sum(x[k] * max(1, x["emitted"] - 1) for x in steady) / n_tok
              for k in ("misses_per_emitted", "upload_mib_per_emitted", "disk_mib_per_emitted")}
        r["steady"] = st
        lo, hi = estimate(st["upload_mib_per_emitted"], st["disk_mib_per_emitted"], args)
        md.append(f"| {r['cap']} | {'yes' if r['mtp'] else 'no'} | {r['workload']} | {r.get('cache_gib', 0):.2f} | "
                  f"{d.get('misses', 0):.2f} | {st['misses_per_emitted']:.2f} | {st['upload_mib_per_emitted']:.1f} | "
                  f"{st['disk_mib_per_emitted']:.2f} | {pre.get('upload_mib_per_token', 0):.2f} | {lo:.0f}-{hi:.0f} |")
    with open(args.out / "steady.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps({"tag": r["tag"], **r["steady"]}) + "\n")
    note = (f"\nEstimates assume {args.base_tps:g} tok/s with every expert resident, PCIe {args.pcie_gbs:g} GB/s and "
            f"NVMe {args.nvme_gbs:g} GB/s; the low end adds transfer time to compute, the high end assumes full overlap.\n")
    (args.out / "summary.md").write_text("\n".join(md) + "\n" + note)
    print("\n".join(md) + "\n" + note)


if __name__ == "__main__":
    main()
