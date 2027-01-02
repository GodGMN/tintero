#!/usr/bin/env python3
"""Regression test: batched native Qwen4 serve drains queued GENs on stdin EOF.

Runs the engine with TINTERO_QWEN4_BATCH=2 on a miniature synthetic Qwen4
model.  The reference run keeps stdin open until both GEN requests print DONE
and then sends QUIT.  The EOF run sends the same two GEN lines and closes
stdin immediately.  It must exit within the bounded timeout, finish both
requests with the same tokens and length reason, and not busy-spin.

Exit code 77 means NumPy or a usable engine backend is not available.
"""
from __future__ import annotations

import argparse
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from qwen4_serve_eof_repro import run_control, run_eof  # noqa: E402

# Four requests exceed the two active slots, so EOF has both in-flight and queued work.
REQUESTS = [
    "GEN 8 rid=1 temperature=0 1,7,3",
    "GEN 8 rid=2 temperature=0 2,8,4",
    "GEN 8 rid=3 temperature=0 5,11,9",
    "GEN 8 rid=4 temperature=0 6,12,10",
]
EXPECTED_RIDS = {"1", "2", "3", "4"}


def check(engine: Path, model: Path, *, timeout: float) -> bool:
    control = run_control(engine, model, timeout=max(30.0, timeout * 3), requests=REQUESTS)
    print(f"control: wall_s={control['wall_s']:.3f} cpu_s={control['cpu_s']:.3f} "
          f"tokens={control['tokens']} done={control['done']}")
    if control["timed_out"] or control["returncode"] != 0 or control["errors"]:
        print(f"FAIL: control run failed rc={control['returncode']} "
              f"timed_out={control['timed_out']} errors={control['errors']}", file=sys.stderr)
        if control["stderr"]:
            print(control["stderr"][-2000:], file=sys.stderr)
        return False
    if set(control["done"]) != EXPECTED_RIDS:
        print(f"FAIL: control did not finish every request: {control['done']}", file=sys.stderr)
        return False

    eof = run_eof(engine, model, timeout=timeout, requests=REQUESTS)
    print(f"eof: timed_out={eof['timed_out']} rc={eof['returncode']} "
          f"wall_s={eof['wall_s']:.3f} cpu_s={eof['cpu_s']:.3f} "
          f"cpu_to_wall={eof['cpu_s'] / max(eof['wall_s'], 1e-9):.2f} "
          f"tokens={eof['tokens']} done={eof['done']}")
    ok = True
    if eof["timed_out"]:
        print(f"FAIL: engine did not exit within {timeout:.1f}s after stdin EOF", file=sys.stderr)
        ok = False
    if eof["returncode"] != 0:
        print(f"FAIL: engine exited {eof['returncode']} after stdin EOF", file=sys.stderr)
        ok = False
    if eof["errors"]:
        print(f"FAIL: engine reported errors: {eof['errors']}", file=sys.stderr)
        ok = False
    if eof["cpu_s"] > 5.0:
        print(f"FAIL: engine burned {eof['cpu_s']:.3f}s CPU after READY waiting for EOF", file=sys.stderr)
        ok = False
    if eof["tokens"] != control["tokens"]:
        print(f"FAIL: EOF tokens differ from control\n  control={control['tokens']}\n  eof={eof['tokens']}",
              file=sys.stderr)
        ok = False
    if eof["done"] != control["done"]:
        print(f"FAIL: EOF DONE fields differ from control\n  control={control['done']}\n  eof={eof['done']}",
              file=sys.stderr)
        ok = False
    if set(eof["done"]) != EXPECTED_RIDS or any(d["reason"] != "length" for d in eof["done"].values()):
        print(f"FAIL: EOF did not drain all queued GENs: {eof['done']}", file=sys.stderr)
        ok = False
    if eof["stderr"] and not ok:
        print("stderr tail:", eof["stderr"][-2000:], file=sys.stderr)
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine", type=Path,
                        default=Path(os.environ.get("TINTERO_ENGINE", ROOT / "build/tintero")))
    parser.add_argument("--model", type=Path, help="mini Qwen4 GGUF; built when omitted")
    parser.add_argument("--timeout", type=float, default=10.0)
    args = parser.parse_args()
    if not args.engine.is_file():
        print(f"engine not found: {args.engine}", file=sys.stderr)
        return 77
    if args.model is None:
        try:
            import numpy  # noqa: F401
        except ImportError:
            print("NumPy is not installed", file=sys.stderr)
            return 77
        sys.path.insert(0, str(ROOT))
        from tools.qwen4_gpu_parity import build_mini_qwen4
        tmp = tempfile.TemporaryDirectory()
        model, _, _ = build_mini_qwen4(Path(tmp.name))
    else:
        tmp = None
        model = args.model
    try:
        return 0 if check(args.engine.resolve(), model.resolve(), timeout=args.timeout) else 1
    finally:
        if tmp is not None:
            tmp.cleanup()


if __name__ == "__main__":
    raise SystemExit(main())
