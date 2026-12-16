#!/usr/bin/env python3
"""Compare the native Qwen4 CLI's greedy tokens with a fixed Q4_K_M reference."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


FIXTURE = Path(__file__).resolve().parents[1] / "tests" / "qwen4_native_greedy.json"


def generated_ids(stdout):
    lines = [line for line in stdout.splitlines() if line.startswith("generated:")]
    if len(lines) != 1:
        raise ValueError(f"expected one 'generated:' line, found {len(lines)}")
    if not re.fullmatch(r"generated:(?:\s+\d+)+\s*", lines[0]):
        raise ValueError(f"empty or malformed token IDs in {lines[0]!r}")
    return [int(token) for token in lines[0][len("generated:"):].split()]


def check_case(engine, model, case, timeout, reference):
    target = case[reference]
    expected = target["generated_ids"]
    prompt = ",".join(str(token) for token in case["prompt_ids"])
    command = [str(engine), "--model", str(model), "--tokens", prompt, "--gen", str(len(expected))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    if result.returncode:
        diagnostic = (result.stdout + result.stderr).strip().splitlines()[-8:]
        raise ValueError(f"engine exited {result.returncode}\n" + "\n".join(diagnostic))
    actual = generated_ids(result.stdout)
    for position, (got, want) in enumerate(zip(actual, expected)):
        if got != want:
            gap = target["top_two_logprob_gaps"][position]
            raise ValueError(f"token {position + 1}: expected {want}, got {got} "
                             f"(reference top-two log-probability gap {gap:.4f})")
    if len(actual) != len(expected):
        raise ValueError(f"expected {len(expected)} tokens, got {len(actual)}")
    return len(actual)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_reference(model, fixture, requested=None, check_hash=False):
    size = model.stat().st_size
    if size == fixture["model_bytes"]:
        files = [(model, fixture["model_sha256"])]
        available = ("fp32", "llama-cuda")
    else:
        shards = fixture["shards"]
        suffix = f"-00001-of-{len(shards):05d}.gguf"
        if not model.name.endswith(suffix):
            raise ValueError(f"expected the single-file Q4_K_M or its first shard (*{suffix})")
        stem = model.name[:-len(suffix)]
        files = []
        for i, shard in enumerate(shards, 1):
            path = model.with_name(f"{stem}-{i:05d}-of-{len(shards):05d}.gguf")
            if path.stat().st_size != shard["bytes"]:
                raise ValueError(f"{path.name}: size differs from the reference Q4_K_M shard")
            files.append((path, shard["sha256"]))
        available = ("sharded-cuda",)
    if requested and requested not in available:
        raise ValueError(f"reference {requested} does not apply to this model, use {', '.join(available)}")
    if check_hash:
        for path, digest in files:
            if sha256(path) != digest:
                raise ValueError(f"{path.name}: SHA-256 differs from the reference Q4_K_M")
    return requested or available[0]


def main():
    reference = json.loads(FIXTURE.read_text())
    cases = reference["cases"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("build/tintero"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--case", action="append", choices=[case["name"] for case in cases],
                        help="run a named prompt (repeatable); defaults to all prompts")
    parser.add_argument("--reference", choices=reference["references"],
                        help="default: fp32 for the original GGUF, sharded-cuda for the split release")
    parser.add_argument("--check-hash", action="store_true", help="verify SHA-256 for every model file")
    parser.add_argument("--check-model", action="store_true", help="only check that the model has a matching reference")
    parser.add_argument("--timeout", type=int, default=600, help="maximum seconds for each prompt")
    args = parser.parse_args()
    engine = args.engine.resolve()
    try:
        try:
            target = select_reference(args.model, reference, args.reference, args.check_hash)
        except ValueError as exc:
            parser.error(str(exc))
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        print(reference["references"][target], flush=True)
        if args.check_model:
            return 0
        failed = False
        for case in cases:
            if args.case and case["name"] not in args.case:
                continue
            try:
                count = check_case(engine, args.model, case, args.timeout, target)
                print(f"{case['name']}: {count}/{count} greedy token IDs matched", flush=True)
            except (ValueError, subprocess.TimeoutExpired) as exc:
                print(f"{case['name']}: {exc}", file=sys.stderr, flush=True)
                failed = True
        return int(failed)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
