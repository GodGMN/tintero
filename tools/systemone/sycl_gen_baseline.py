#!/usr/bin/env python3
"""Record or verify a SYCL ``GEN`` baseline (tokens and per-step full logits).

``record`` runs the engine in CLI mode with ``TINTERO_QWEN4_DUMP_LOGITS`` for
each fixed prompt, stores the generated token IDs and the SHA-256 of every
float32 logits row, and checks the serve-mode greedy tokens against them.
``check`` repeats the run (optionally with ``--decision`` and with ``SCORE``
requests interleaved between GEN requests in serve mode) and requires the
tokens and every logits row hash to match the baseline bit for bit.

Usage::

    python tools/systemone/sycl_gen_baseline.py record ENGINE MODEL --out FILE
    python tools/systemone/sycl_gen_baseline.py check ENGINE MODEL --baseline FILE \
        [--decision] [--interleave-score]

The caller selects the device (e.g. ``ONEAPI_DEVICE_SELECTOR=level_zero:gpu``)
and serializes B50 runs with ``flock /tmp/tintero-b50.lock``.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

PROMPTS = [
    ("hello", [9419], 16),
    ("capital_fr", [760, 6511, 314, 9338, 369], 16),
    ("arith", [17, 478, 220, 17, 283], 16),
    ("sentence", [7734, 264, 2716, 11316, 883, 279, 9117, 13], 16),
    ("capital_es", [8482, 6511, 401, 54614, 1477], 16),
]


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    if extra:
        env.update(extra)
    return env


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def common_args(args) -> list[str]:
    flags = ["--max-context", str(args.max_context)]
    if getattr(args, "backend", "sycl") == "sycl":
        flags += ["--cache-mib", str(args.cache_mib), "--preload-projections"]
    return flags


def cli_run(engine: Path, model: Path, prompt: list[int], gen: int, args, *extra: str):
    with tempfile.TemporaryDirectory(prefix="sycl-gen-baseline-") as td:
        dump = Path(td) / "logits.f32"
        env = clean_env({"TINTERO_QWEN4_DUMP_LOGITS": str(dump)})
        cmd = [
            str(engine), "--model", str(model),
            "--tokens", ",".join(map(str, prompt)),
            "--gen", str(gen),
            *common_args(args),
            *extra,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=args.timeout, env=env)
        if result.returncode:
            raise RuntimeError(f"CLI failed rc={result.returncode}: {' '.join(cmd)}\n{result.stderr}")
        line = next((l for l in result.stdout.splitlines() if l.startswith("generated:")), None)
        if line is None:
            raise RuntimeError(f"missing generated line: {result.stdout!r}")
        tokens = [int(x) for x in line.split(":", 1)[1].split()]
        raw = dump.read_bytes()
        if not raw or len(raw) % 4:
            raise RuntimeError(f"malformed logits dump: {len(raw)} bytes")
        if len(tokens) != gen:
            raise RuntimeError(f"generated {len(tokens)} tokens, expected {gen}")
        if len(raw) % (4 * gen):
            raise RuntimeError(f"logits dump {len(raw)} not a multiple of 4*{gen}")
        row_bytes = len(raw) // gen
        hashes = [
            hashlib.sha256(raw[i * row_bytes:(i + 1) * row_bytes]).hexdigest()
            for i in range(gen)
        ]
        return tokens, hashes, len(raw) // 4 // gen, result.stderr


class ServeClient:
    def __init__(self, engine: Path, model: Path, args, *extra: str):
        cmd = [
            str(engine), "--model", str(model), "--serve",
            *common_args(args),
            *extra,
        ]
        self.proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=clean_env(),
        )
        self.info = None
        self.ready = None
        for line in self.proc.stdout:
            text = line.rstrip("\r\n")
            if text.startswith("INFO "):
                self.info = text
            elif text.startswith("READY"):
                self.ready = text
                break
        else:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"serve exited before READY: {err}")

    def gen(self, prompt: list[int], gen: int, options: str = "") -> list[int]:
        assert self.proc.stdin is not None
        words = ["GEN", str(gen)]
        if options:
            words.extend(options.split())
        words.append(",".join(map(str, prompt)))
        self.proc.stdin.write(" ".join(words) + "\n")
        self.proc.stdin.flush()
        tokens: list[int] = []
        for line in self.proc.stdout:
            text = line.strip()
            if text.startswith("T "):
                tokens.append(int(text.split()[1]))
            elif text.startswith("DONE "):
                return tokens
            elif text.startswith("ERR "):
                raise RuntimeError(f"serve GEN error: {text}")
        raise RuntimeError("serve exited during GEN")

    def score(self, rid: int) -> str:
        assert self.proc.stdin is not None
        self.proc.stdin.write(f"SCORE rid={rid} v=2 prefix=1 row=0/1/1\n")
        self.proc.stdin.flush()
        for line in self.proc.stdout:
            text = line.strip()
            if text.startswith("SDONE ") or text.startswith("SERR "):
                return text
        raise RuntimeError("serve exited during SCORE")

    def close(self) -> None:
        proc = self.proc
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass


SAMPLED = [
    ("capital_es_sampled", [8482, 6511, 401, 54614, 1477], 8, "temp=0.8 top_k=8 seed=123"),
    ("hello_sampled", [9419], 8, "temp=0.8 top_k=8 seed=123"),
]


def run_sampled(engine: Path, model: Path, args) -> list[dict]:
    out = []
    client = ServeClient(engine, model, args)
    try:
        for prompt_id, prompt_ids, gen, options in SAMPLED:
            first = client.gen(prompt_ids, gen, options)
            second = client.gen(prompt_ids, gen, options)
            if first != second:
                raise AssertionError(
                    f"sampled serve GEN is not repeatable for {prompt_id}: {first} != {second}")
            out.append({
                "prompt_id": prompt_id,
                "prompt_ids": prompt_ids,
                "gen": gen,
                "options": options,
                "tokens": first,
            })
    finally:
        client.close()
    return out


def serve_check(engine: Path, model: Path, baseline: dict, args, *extra: str,
                interleave_score: bool = False, decision: bool = False) -> None:
    client = ServeClient(engine, model, args, *extra)
    try:
        if decision:
            for key in ("decision=1", "score_v=2", "score_max_rows=", "score_max_slots=",
                        "score_max_candidates="):
                if not client.info or key not in client.info:
                    raise AssertionError(f"decision INFO missing {key}: {client.info!r}")
        elif client.info and "decision=" in client.info:
            raise AssertionError(f"decision field present without --decision: {client.info!r}")
        rid = 9000
        for entry in baseline["prompts"]:
            if interleave_score:
                reply = client.score(rid)
                rid += 1
                if decision:
                    if not reply.startswith(f"SDONE {rid - 1} "):
                        raise AssertionError(f"interleaved SCORE failed: {reply}")
                elif not reply.startswith(f"SERR {rid - 1} decision_disabled "):
                    raise AssertionError(f"disabled SCORE reply: {reply}")
            tokens = client.gen(entry["prompt_ids"], entry["gen"])
            if tokens != entry["tokens"]:
                raise AssertionError(
                    f"serve GEN tokens differ for {entry['prompt_id']}: {tokens} != {entry['tokens']}")
        for entry in baseline.get("sampled", []):
            tokens = client.gen(entry["prompt_ids"], entry["gen"], entry.get("options", ""))
            if tokens != entry["tokens"]:
                raise AssertionError(
                    f"serve sampled GEN tokens differ for {entry['prompt_id']}: "
                    f"{tokens} != {entry['tokens']}")
        if interleave_score:
            reply = client.score(rid)
            if decision and not reply.startswith(f"SDONE {rid} "):
                raise AssertionError(f"trailing SCORE failed: {reply}")
            if not decision and not reply.startswith(f"SERR {rid} decision_disabled "):
                raise AssertionError(f"trailing disabled SCORE reply: {reply}")
    finally:
        client.close()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    for name in ("record", "check"):
        p = sub.add_parser(name)
        p.add_argument("engine", type=Path)
        p.add_argument("model", type=Path)
        p.add_argument("--baseline", type=Path, required=(name == "check"))
        p.add_argument("--out", type=Path, required=(name == "record"))
        p.add_argument("--max-context", type=int, default=2048)
        p.add_argument("--cache-mib", type=int, default=4096)
        p.add_argument("--timeout", type=int, default=600)
        p.add_argument("--backend", choices=["sycl", "hip"], default="sycl")
        p.add_argument("--max-prompts", type=int, default=0)
        p.add_argument("--gen-override", type=int, default=None)
        p.add_argument("--no-sampled", action="store_true")
        if name == "check":
            p.add_argument("--decision", action="store_true")
            p.add_argument("--interleave-score", action="store_true")
    args = parser.parse_args()

    engine = args.engine.resolve()
    model = args.model.resolve()
    backend = args.backend
    if args.command == "record":
        model_sha = sha256_file(model)
        prompts = []
        entries = PROMPTS[: args.max_prompts] if args.max_prompts else list(PROMPTS)
        for prompt_id, prompt_ids, gen in entries:
            if args.gen_override is not None:
                gen = args.gen_override
            tokens, hashes, vocab, stderr = cli_run(engine, model, prompt_ids, gen, args)
            if backend == "sycl":
                if "backend=level_zero" not in stderr or "host_layers=0" not in stderr:
                    raise RuntimeError(f"device/capability check failed:\n{stderr}")
            elif backend == "hip":
                if "gfx1201" not in stderr:
                    raise RuntimeError(f"HIP gfx1201 device check failed:\n{stderr}")
            prompts.append({
                "prompt_id": prompt_id,
                "prompt_ids": prompt_ids,
                "gen": gen,
                "tokens": tokens,
                "vocab": vocab,
                "logits_rows_sha256": hashes,
            })
            print(f"recorded {prompt_id}: vocab={vocab} tokens={tokens[:4]}...")
        baseline = {
            "format": "tintero-sycl-gen-baseline-v1",
            "backend": backend,
            "model": str(model),
            "model_sha256": model_sha,
            "max_context": args.max_context,
            "cache_mib": args.cache_mib,
            "flags": ["--preload-projections"] if backend == "sycl" else [],
            "prompts": prompts,
            "sampled": [] if args.no_sampled else run_sampled(engine, model, args),
        }
        serve_check(engine, model, baseline, args, interleave_score=False, decision=False)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(baseline, indent=1) + "\n")
        print(f"wrote {args.out} sha256={sha256_file(args.out)}")
        return 0

    baseline = json.loads(args.baseline.read_text())
    model_sha = sha256_file(model)
    if baseline.get("model_sha256") != model_sha:
        raise SystemExit(f"model sha256 mismatch: baseline={baseline.get('model_sha256')} model={model_sha}")
    extra = ["--decision"] if args.decision else []
    ok = True
    entries = baseline["prompts"][: args.max_prompts] if args.max_prompts else baseline["prompts"]
    for entry in entries:
        tokens, hashes, vocab, _ = cli_run(
            engine, model, entry["prompt_ids"], entry["gen"], args, *extra)
        same_tokens = tokens == entry["tokens"]
        same_logits = hashes == entry["logits_rows_sha256"]
        print(f"[{'PASS' if same_tokens and same_logits else 'FAIL'}] {entry['prompt_id']} "
              f"cli tokens={'same' if same_tokens else 'DIFF'} "
              f"logits={'bit-identical' if same_logits else 'DIFF'}")
        ok &= same_tokens and same_logits
    serve_check(engine, model, {"prompts": entries, "sampled": baseline.get("sampled", [])},
                args, *extra, interleave_score=args.interleave_score, decision=args.decision)
    print(f"[PASS] serve tokens (greedy + sampled) {'with' if args.decision else 'without'} --decision"
          + (" and interleaved SCORE" if args.interleave_score else ""))
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
