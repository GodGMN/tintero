"""Check the SYCL System One SCORE adapter and --decision flag on synthetic qwen35.

Covers the contract v2 flag-off INFO/READY and decision_disabled reply, the
flag-on INFO suffix, SCORE against cold SYCL and scalar-reference evaluations,
determinism/SERR recovery (tools/systemone/score_check.py --backend sycl), and
GEN tokens/logits bit-identical with and without --decision and with SCORE
requests interleaved in serve mode.
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools", ROOT / "tools/systemone"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from qwen35_gpu_parity import build_mini_qwen35  # noqa: E402
from score_check import clean_env, run_synthetic_suite  # noqa: E402

ENGINE = Path(sys.argv[1]).resolve()
FLAGS = sys.argv[2:]
CPU = "--cpu" in FLAGS
if not CPU and "ONEAPI_DEVICE_SELECTOR" not in os.environ:
    os.environ["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"
CTX = 256


def start_serve(model: Path, decision: bool):
    args = [str(ENGINE), "--model", str(model), "--max-context", str(CTX), "--serve", *FLAGS]
    if decision:
        args.append("--decision")
    proc = subprocess.Popen(
        args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        text=True, encoding="utf-8", errors="replace", bufsize=1, env=clean_env({}),
    )
    info = ready = None
    for line in proc.stdout:
        text = line.rstrip("\r\n")
        if text.startswith("INFO "):
            info = text
        elif text.startswith("READY"):
            ready = text
            break
    else:
        err = proc.stderr.read() if proc.stderr else ""
        raise RuntimeError(f"serve exited before READY: {err}")
    return proc, info, ready


def stop_serve(proc) -> str:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    rest = proc.stdout.read()
    proc.stdin.close()
    proc.stdout.close()
    if proc.stderr is not None:
        proc.stderr.close()
    return rest


def send_score(proc, line: str) -> list[str]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(line + "\n")
    proc.stdin.flush()
    lines = []
    for raw in proc.stdout:
        text = raw.strip()
        lines.append(text)
        if text.startswith("SDONE ") or text.startswith("SERR "):
            return lines
    raise RuntimeError("serve exited during SCORE")


def send_gen(proc, prompt: list[int], gen: int) -> list[int]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write("GEN " + str(gen) + " " + ",".join(map(str, prompt)) + "\n")
    proc.stdin.flush()
    tokens = []
    for raw in proc.stdout:
        text = raw.strip()
        if text.startswith("T "):
            tokens.append(int(text.split()[1]))
        elif text.startswith("DONE "):
            return tokens
        elif text.startswith("ERR "):
            raise RuntimeError(f"GEN failed: {text}")
    raise RuntimeError("serve exited during GEN")


def cli_logits(model: Path, prompt: list[int], gen: int, decision: bool):
    with tempfile.TemporaryDirectory(prefix="sycl-score-cli-") as td:
        dump = Path(td) / "logits.f32"
        args = [
            str(ENGINE), "--model", str(model), "--tokens", ",".join(map(str, prompt)),
            "--gen", str(gen), "--max-context", str(CTX), *FLAGS,
        ]
        if decision:
            args.append("--decision")
        env = clean_env({"TINTERO_QWEN4_DUMP_LOGITS": str(dump)})
        result = subprocess.run(args, capture_output=True, text=True, timeout=120, env=env)
        if result.returncode:
            raise RuntimeError(result.stderr)
        line = next(l for l in result.stdout.splitlines() if l.startswith("generated:"))
        tokens = [int(x) for x in line.split(":", 1)[1].split()]
        return tokens, dump.read_bytes()


# Device-capability fields that an explicit CPU test device may legitimately
# change: a CPU without FP16 keeps attention on the host
# (host_layers=1 host_layer_list=blk.3.attention), which CPU mode permits.
CPU_CAPABILITY_FIELDS = ("host_layers", "host_layer_list")


def cpu_info_matches(info: str, expected: str) -> bool:
    """Compare INFO lines field by field, ignoring CPU capability fields."""
    def fields(line: str) -> list[tuple[str, str]]:
        out = []
        for tok in line.split()[1:]:
            key, _, val = tok.partition("=")
            out.append((key, "*" if key in CPU_CAPABILITY_FIELDS else val))
        return out
    return info.startswith("INFO ") and fields(info) == fields(expected)


def main() -> int:
    with tempfile.TemporaryDirectory(prefix="sycl-score-smoke-") as td:
        tmp = Path(td)
        model = build_mini_qwen35(tmp, ctx_len=512)

        # Cold GPU/scalar-reference parity, determinism, SERR and recovery.
        ok = run_synthetic_suite(
            ENGINE, model, context=CTX, cold_context=512, backend="sycl",
            check_cpu_ref=True, verbose=True, extra_args=FLAGS,
        )
        if not ok:
            raise AssertionError("score_check suite failed")

        gpus = 0 if CPU else 1
        base_info = (
            "INFO engine=qwen4-sycl engine_kind=qwen4 model=Qwen4 arch=qwen35 "
            "host_layers=0 host_layer_list=none allow_host_layers=0 "
            f"gpus={gpus} cache_slots=1 active_slots=1 image_input=off dflash=0 mtp=0 "
            f"ablate=0 live_lora=0 ctx={CTX}"
        )
        decision_suffix = (
            " decision=1 score_v=2 score_max_rows=512 score_max_slots=4096 score_max_candidates=1024"
        )

        # Flag off: INFO/READY unchanged; every SCORE line gets exactly one SERR.
        proc, info, ready = start_serve(model, decision=False)
        try:
            if info != base_info and not (CPU and cpu_info_matches(info, base_info)):
                raise AssertionError(f"flag-off INFO changed:\n{info}\n!=\n{base_info}")
            off_info = info
            if ready != f"READY {CTX} stop":
                raise AssertionError(f"flag-off READY changed: {ready!r}")
            for line, rid in (
                ("SCORE rid=7 v=2 prefix=- row=0/1/1", "7"),
                ("SCORE not-a-request", "0"),
                ("SCORE", "0"),
            ):
                got = send_score(proc, line)
                if len(got) != 1 or not got[0].startswith(f"SERR {rid} decision_disabled "):
                    raise AssertionError(f"flag-off SCORE reply: {got}")
            tail = stop_serve(proc)
            if tail.strip():
                raise AssertionError(f"unexpected output after disabled SCORE: {tail!r}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        print("[PASS] flag off INFO/READY and single decision_disabled SERR")

        # Flag on: INFO appends exactly the contract fields.
        proc, info, ready = start_serve(model, decision=True)
        try:
            # The flag must only append the contract suffix to whatever the
            # flag-off INFO was on this device.
            if info != off_info + decision_suffix:
                raise AssertionError(f"flag-on INFO mismatch:\n{info}\n!=\n{off_info + decision_suffix}")
            if ready != f"READY {CTX} stop":
                raise AssertionError(f"flag-on READY changed: {ready!r}")
            stop_serve(proc)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        print("[PASS] flag on INFO suffix")

        # GEN logits/tokens are bit-identical with and without --decision.
        prompt = [1, 7, 3, 11, 42]
        tokens_off, logits_off = cli_logits(model, prompt, 5, decision=False)
        tokens_on, logits_on = cli_logits(model, prompt, 5, decision=True)
        if tokens_off != tokens_on or logits_off != logits_on:
            raise AssertionError("GEN CLI output differs with --decision")
        print("[PASS] GEN CLI tokens and logits bit-identical with --decision")

        # Serve GEN tokens identical with/without --decision and interleaved SCORE.
        def serve_run(decision: bool, interleave: bool) -> list[int]:
            proc, _info, _ready = start_serve(model, decision=decision)
            try:
                if interleave:
                    lines = send_score(proc, "SCORE rid=90 v=2 prefix=1 row=0/1/1")
                    if decision:
                        if not lines[-1].startswith("SDONE 90 "):
                            raise AssertionError(f"interleaved SCORE failed: {lines}")
                    elif not lines[-1].startswith("SERR 90 decision_disabled "):
                        raise AssertionError(f"disabled interleaved SCORE reply: {lines}")
                first = send_gen(proc, prompt, 4)
                if interleave:
                    lines = send_score(proc, "SCORE rid=91 v=2 prefix=2,3 row=1/1,2/4")
                    expected = "SDONE 91 " if decision else "SERR 91 decision_disabled "
                    if not lines[-1].startswith(expected):
                        raise AssertionError(f"interleaved SCORE reply: {lines}")
                second = send_gen(proc, prompt, 4)
                if interleave:
                    lines = send_score(proc, "SCORE rid=92 v=2 prefix=2,3 row=1/1,2/4")
                    expected = "SDONE 92 " if decision else "SERR 92 decision_disabled "
                    if not lines[-1].startswith(expected):
                        raise AssertionError(f"trailing SCORE reply: {lines}")
                return first + second
            finally:
                if proc.poll() is None:
                    stop_serve(proc)

        base_tokens = serve_run(decision=False, interleave=False)
        if serve_run(decision=True, interleave=False) != base_tokens:
            raise AssertionError("serve GEN tokens differ with --decision")
        if serve_run(decision=True, interleave=True) != base_tokens:
            raise AssertionError("serve GEN tokens differ with interleaved SCORE (decision)")
        if serve_run(decision=False, interleave=True) != base_tokens:
            raise AssertionError("serve GEN tokens differ with interleaved disabled SCORE")
        print("[PASS] serve GEN tokens bit-identical with/without --decision and interleaved SCORE")

    print("ALL PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
