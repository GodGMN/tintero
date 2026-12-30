#!/usr/bin/env python3
"""Reproduce the batched Qwen4 serve stdin-EOF spin.

Starts the native Qwen4 engine with TINTERO_QWEN4_BATCH=N, sends two GEN
requests on stdin and closes stdin.  The engine should drain both requests
and exit; on the defective scheduler it spins at 100% CPU and never replies.
CPU time is read from RUSAGE_CHILDREN, so no external tools are required.
"""
from __future__ import annotations

import argparse
import os
import queue
import resource
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUESTS = [
    "GEN 8 rid=1 temperature=0 1,7,3",
    "GEN 8 rid=2 temperature=0 2,8,4",
]


def _cpu_seconds():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


def _process_cpu_seconds(pid: int) -> float:
    """CPU seconds a live child has used so far (Linux /proc; 0.0 elsewhere)."""
    try:
        with open(f"/proc/{pid}/stat", encoding="ascii") as f:
            fields = f.read().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0


class ServeProcess:
    def __init__(self, engine: Path, model: Path, *, batch: int = 2,
                 extra_env: dict[str, str] | None = None):
        env = os.environ.copy()
        env.pop("TINTERO_QWEN4_CPU_REF", None)
        env.update({
            "TINTERO_QWEN4_BATCH": str(batch),
            "TINTERO_QWEN4_MTP": "0",
            "TINTERO_QWEN4_PREFIX": "0",
        })
        env.update(extra_env or {})
        self.engine = Path(engine)
        self.model = Path(model)
        self.lines: list[str] = []
        self.queue: queue.Queue[str | None] = queue.Queue()
        self.proc = subprocess.Popen(
            [str(self.engine), "--model", str(self.model), "--max-context", "128", "--serve"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, bufsize=1, env=env,
        )
        self._reader = threading.Thread(target=self._read_stdout, daemon=True)
        self._reader.start()

    def _read_stdout(self):
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self.lines.append(line)
                self.queue.put(line)
        finally:
            self.queue.put(None)

    def wait_ready(self, timeout: float = 30.0):
        deadline = time.monotonic() + timeout
        info = []
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("engine did not print READY")
            try:
                line = self.queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                raise RuntimeError("engine exited before READY")
            info.append(line)
            if line.startswith("INFO "):
                continue
            if line.startswith("READY "):
                return info

    def send(self, lines: list[str], *, close: bool = False):
        assert self.proc.stdin is not None
        self.proc.stdin.write("\n".join(lines) + "\n")
        self.proc.stdin.flush()
        if close:
            self.proc.stdin.close()

    def wait_done(self, rids: set[str], timeout: float):
        deadline = time.monotonic() + timeout
        seen = set()
        for line in self.lines:
            if line.startswith("DONE "):
                seen.add(line.split()[1])
        while not rids <= seen:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"missing DONE for {sorted(rids - seen)}")
            try:
                line = self.queue.get(timeout=remaining)
            except queue.Empty:
                continue
            if line is None:
                break
            if line.startswith("DONE "):
                seen.add(line.split()[1])

    def finish(self, timeout: float):
        try:
            self.proc.wait(timeout=timeout)
            timed_out = False
        except subprocess.TimeoutExpired:
            timed_out = True
            self.proc.kill()
            self.proc.wait()
        self._reader.join(timeout=2.0)
        stderr = self.proc.stderr.read() if self.proc.stderr is not None else ""
        return timed_out, stderr


def parse_replies(lines: list[str]):
    tokens: dict[str, list[int]] = {}
    done: dict[str, dict] = {}
    errors: list[str] = []
    for line in lines:
        parts = line.split()
        if not parts:
            continue
        if parts[0] == "T" and len(parts) >= 3:
            tokens.setdefault(parts[1], []).append(int(parts[2]))
        elif parts[0] == "DONE" and len(parts) >= 7:
            done[parts[1]] = {
                "tokens": int(parts[2]),
                "prompt": int(parts[3]),
                "reason": parts[6],
                "accepted": int(parts[7]) if len(parts) > 7 else 0,
                "drafted": int(parts[8]) if len(parts) > 8 else 0,
            }
        elif parts[0] == "ERR":
            errors.append(line.strip())
    return tokens, done, errors


def run_eof(engine: Path, model: Path, *, timeout: float = 10.0, batch: int = 2,
            requests: list[str] | None = None, extra_env: dict[str, str] | None = None):
    """Send requests, close stdin, and return timing plus parsed replies."""
    cpu0 = _cpu_seconds()
    proc = ServeProcess(engine, model, batch=batch, extra_env=extra_env)
    try:
        proc.wait_ready()
        # RUSAGE_CHILDREN only counts the engine once reaped, so its startup
        # CPU is taken from /proc at READY and excluded from the budget.
        startup_cpu = _process_cpu_seconds(proc.proc.pid)
        start = time.monotonic()
        proc.send(requests or REQUESTS, close=True)
    except Exception:
        proc.proc.kill()
        proc.proc.wait()
        raise
    timed_out, stderr = proc.finish(timeout)
    wall = time.monotonic() - start
    cpu = max(0.0, _cpu_seconds() - cpu0 - startup_cpu)
    tokens, done, errors = parse_replies(proc.lines)
    return {
        "returncode": proc.proc.returncode,
        "timed_out": timed_out,
        "wall_s": wall,
        "cpu_s": cpu,
        "tokens": tokens,
        "done": done,
        "errors": errors,
        "lines": proc.lines,
        "stderr": stderr,
    }


def run_control(engine: Path, model: Path, *, timeout: float = 30.0, batch: int = 2,
                requests: list[str] | None = None, extra_env: dict[str, str] | None = None):
    """Keep stdin open until both requests finish, then send QUIT."""
    request_lines = requests or REQUESTS
    rids = {line.split("rid=", 1)[1].split()[0] for line in request_lines if "rid=" in line}
    cpu0 = _cpu_seconds()
    proc = ServeProcess(engine, model, batch=batch, extra_env=extra_env)
    try:
        proc.wait_ready()
        # RUSAGE_CHILDREN only counts the engine once reaped, so its startup
        # CPU is taken from /proc at READY and excluded from the budget.
        startup_cpu = _process_cpu_seconds(proc.proc.pid)
        start = time.monotonic()
        proc.send(request_lines)
        proc.wait_done(rids, timeout)
        proc.send(["QUIT"], close=True)
    except Exception:
        proc.proc.kill()
        proc.proc.wait()
        raise
    timed_out, stderr = proc.finish(timeout)
    wall = time.monotonic() - start
    cpu = max(0.0, _cpu_seconds() - cpu0 - startup_cpu)
    tokens, done, errors = parse_replies(proc.lines)
    return {
        "returncode": proc.proc.returncode,
        "timed_out": timed_out,
        "wall_s": wall,
        "cpu_s": cpu,
        "tokens": tokens,
        "done": done,
        "errors": errors,
        "lines": proc.lines,
        "stderr": stderr,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path, default=ROOT / "build/tintero")
    parser.add_argument("--model", type=Path, help="mini Qwen4 GGUF; built when omitted")
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        if args.model is not None:
            model = args.model
        else:
            sys.path.insert(0, str(ROOT))
            from tools.qwen4_gpu_parity import build_mini_qwen4
            model, _, _ = build_mini_qwen4(Path(tmp))
        result = run_eof(args.engine, model, timeout=args.timeout, batch=args.batch)
        print(f"timed_out={result['timed_out']} returncode={result['returncode']} "
              f"wall_s={result['wall_s']:.3f} cpu_s={result['cpu_s']:.3f} "
              f"cpu_to_wall={result['cpu_s'] / max(result['wall_s'], 1e-9):.2f}")
        print(f"tokens={result['tokens']}")
        print(f"done={result['done']}")
        if result["errors"]:
            print("errors:", *result["errors"], sep="\n  ")
        if result["timed_out"] or result["returncode"] != 0:
            print("FAIL: batched serve did not drain and exit after stdin EOF", file=sys.stderr)
            return 1
        expected = {line.split("rid=", 1)[1].split()[0] for line in REQUESTS if "rid=" in line}
        if set(result["done"]) != expected or any(d["reason"] == "cancel" for d in result["done"].values()):
            print("FAIL: batched serve did not finish all queued requests", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
