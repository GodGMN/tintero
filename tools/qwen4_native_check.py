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


def main():
    reference = json.loads(FIXTURE.read_text())
    cases = reference["cases"]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=Path("build/tintero"))
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--case", action="append", choices=[case["name"] for case in cases],
                        help="run a named prompt (repeatable); defaults to all prompts")
    parser.add_argument("--reference", choices=reference["references"], default="fp32",
                        help="fp32 matches native activation arithmetic; llama-cuda compares quantized GPU activations")
    parser.add_argument("--check-hash", action="store_true", help="also read and hash the full model")
    parser.add_argument("--timeout", type=int, default=600, help="maximum seconds for each prompt")
    args = parser.parse_args()
    engine = args.engine.resolve()
    try:
        if args.model.stat().st_size != reference["model_bytes"]:
            parser.error("model size differs from the reference Q4_K_M GGUF")
        if args.check_hash and sha256(args.model) != reference["model_sha256"]:
            parser.error("model SHA-256 differs from the reference Q4_K_M GGUF")
        if args.timeout <= 0:
            parser.error("--timeout must be positive")
        print(reference["references"][args.reference], flush=True)
        failed = False
        for case in cases:
            if args.case and case["name"] not in args.case:
                continue
            try:
                count = check_case(engine, args.model, case, args.timeout, args.reference)
                print(f"{case['name']}: {count}/{count} greedy token IDs matched", flush=True)
            except (ValueError, subprocess.TimeoutExpired) as exc:
                print(f"{case['name']}: {exc}", file=sys.stderr, flush=True)
                failed = True
        return int(failed)
    except OSError as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    sys.exit(main())
