#!/usr/bin/env python3
"""Drive System One SCORE requests for TINTERO_SCORE_PROFILE=1 and rocprofv3.

Two modes:
  run         spawn the engine, send warm-up + timed requests for the selected
              scenarios, capture engine stderr (including SPROF lines) to a log
              and write a rid -> scenario manifest JSON.
  trace       spawn rocprofv3 around the engine (interactive stdin/stdout
              pipe, one request line per response) so the engine never sees
              EOF/QUIT before the queued requests are answered.
  emit-lines  write the same SCORE lines to a file and manifest without
              spawning the engine.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "systemone"
for p in (ROOT, ROOT / "tools", TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve.systemone.adapters.decider import DeciderAdapter  # noqa: E402
from serve.systemone.wire import encode_score  # noqa: E402
import measure_score as m  # noqa: E402


def parse_scenario(name: str) -> tuple[str, int]:
    # short_state_1q / long_state_8q
    parts = name.split("_")
    if len(parts) != 3 or parts[1] != "state" or not parts[2].endswith("q"):
        raise ValueError(f"bad scenario name: {name}")
    return parts[0], int(parts[2][:-1])


def build_requests(args) -> list[dict]:
    adapter = DeciderAdapter(str(args.model_dir))
    builder = m.TeacherStateBuilder(adapter, m.TEACHER_CASES)
    out = []
    for scenario in args.scenarios.split(","):
        scenario = scenario.strip()
        if not scenario:
            continue
        state_name, nq = parse_scenario(scenario)
        target = args.short_tokens + 1 if state_name == "short" else args.long_tokens
        min_unique = 500 if state_name == "long" and target >= 900 else 0
        total = args.warmup + args.repeats
        seen: set[tuple[int, ...]] = set()
        for idx in range(total):
            for attempt in range(8):
                seed = m._seed("teacher-state", scenario, target, idx, attempt)
                state, tokens, uniq = builder.build(target, seed, min_unique=min_unique)
                req = m.make_plan(adapter, state, nq)
                prefix = tuple(req.prefix_ids)
                if prefix in seen:
                    continue
                if len(set(req.prefix_ids)) < min_unique:
                    continue
                seen.add(prefix)
                out.append({
                    "scenario": scenario,
                    "state_name": state_name,
                    "questions": nq,
                    "warmup": idx < args.warmup,
                    "repeat": idx - args.warmup,
                    "state_tokens": len(req.prefix_ids),
                    "rows": len(req.rows),
                    "request": req,
                })
                break
            else:
                raise RuntimeError(f"could not build distinct state for {scenario} idx {idx}")
    return out


def write_manifest(path: Path, args, rid_map: list[dict], snapshot_on: bool) -> None:
    manifest = {
        "mode": args.mode,
        "snapshot": snapshot_on,
        "state_mode": m.STATE_MODE_TEACHER,
        "short_tokens": args.short_tokens,
        "long_tokens": args.long_tokens,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "scenarios": args.scenarios.split(","),
        "requests": rid_map,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["run", "trace", "emit-lines"], required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--engine", type=Path, default=None)
    ap.add_argument("--model", type=Path, default=None)
    ap.add_argument("--max-context", type=int, default=4096)
    ap.add_argument("--engine-arg", action="append", default=[])
    ap.add_argument("--rocprof", type=Path, default=Path("/opt/rocm/bin/rocprofv3"))
    ap.add_argument("--rocprof-dir", type=Path, default=None)
    ap.add_argument("--rocprof-output-file", default="run")
    ap.add_argument("--env", action="append", default=[])
    ap.add_argument("--scenarios", default="short_state_1q,short_state_8q,long_state_1q,long_state_8q")
    ap.add_argument("--short-tokens", type=int, default=64)
    ap.add_argument("--long-tokens", type=int, default=1024)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--snapshot", choices=["on", "off"], default="on")
    ap.add_argument("--out-lines", type=Path, default=None)
    ap.add_argument("--out-log", type=Path, default=None)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--timeout", type=float, default=3600.0)
    args = ap.parse_args()

    env = os.environ.copy()
    for pair in args.env:
        key, value = pair.split("=", 1)
        env[key] = value
    env["TINTERO_SCORE_NO_SNAPSHOT"] = "0" if args.snapshot == "on" else "1"

    requests = build_requests(args)
    rid_map: list[dict] = []
    lines: list[str] = []
    for index, item in enumerate(requests, start=1):
        rid = str(index)
        item["rid"] = rid
        item["line"] = encode_score(rid, item["request"])
        rid_map.append({
            "rid": rid,
            "scenario": item["scenario"],
            "state_name": item["state_name"],
            "questions": item["questions"],
            "warmup": item["warmup"],
            "repeat": item["repeat"],
            "state_tokens": item["state_tokens"],
            "rows": item["rows"],
        })
        lines.append(item["line"])
    write_manifest(args.manifest, args, rid_map, args.snapshot == "on")

    if args.mode == "emit-lines":
        if args.out_lines is None:
            raise SystemExit("--out-lines is required for emit-lines")
        args.out_lines.parent.mkdir(parents=True, exist_ok=True)
        args.out_lines.write_text("\n".join(lines) + "\nQUIT\n", encoding="utf-8")
        return 0

    if args.engine is None or args.model is None or args.out_log is None:
        raise SystemExit("--engine, --model and --out-log are required for run/trace")
    if args.mode == "trace":
        if args.rocprof_dir is None:
            raise SystemExit("--rocprof-dir is required for trace")
        args.rocprof_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            str(args.rocprof),
            "--kernel-trace", "--hip-trace", "--memory-copy-trace", "--marker-trace", "--stats",
            "--output-format", "csv", "rocpd",
            "--output-directory", str(args.rocprof_dir),
            "--output-file", args.rocprof_output_file,
            "--",
            str(args.engine), "--model", str(args.model),
            "--max-context", str(args.max_context), "--serve", "--decision",
            *args.engine_arg,
        ]
    else:
        cmd = [
            str(args.engine), "--model", str(args.model),
            "--max-context", str(args.max_context), "--serve", "--decision",
            *args.engine_arg,
        ]
    args.out_log.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_log, "w", encoding="utf-8") as errf:
        proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errf,
            text=True, encoding="utf-8", errors="replace", bufsize=1, env=env,
        )
        assert proc.stdin is not None and proc.stdout is not None
        ready = False
        while True:
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError(f"engine exited before READY (see {args.out_log})")
            if line.startswith("READY"):
                ready = True
                break
        if not ready:
            raise RuntimeError("engine did not report READY")
        try:
            for item in requests:
                t0 = time.perf_counter()
                proc.stdin.write(item["line"] + "\n")
                proc.stdin.flush()
                got_done = False
                while True:
                    raw = proc.stdout.readline()
                    if raw == "":
                        raise RuntimeError(f"engine EOF during SCORE rid={item['rid']}")
                    if raw.startswith(f"SDONE {item['rid']} "):
                        got_done = True
                        break
                    if raw.startswith(f"SERR {item['rid']} "):
                        raise RuntimeError(f"engine SCORE error: {raw.strip()}")
                if not got_done:
                    raise RuntimeError("missing SDONE")
                wall_us = (time.perf_counter() - t0) * 1e6
                for entry in rid_map:
                    if entry["rid"] == item["rid"]:
                        entry["driver_wall_us"] = wall_us
                        break
                print(f"[driver] rid={item['rid']} {item['scenario']} "
                      f"{'warmup' if item['warmup'] else 'timed'} wall={wall_us / 1000:.2f}ms",
                      flush=True)
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.stdin.close()
            except (BrokenPipeError, OSError, ValueError):
                pass
            proc.wait(timeout=args.timeout)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=10)
    # rewrite manifest with driver wall times
    write_manifest(args.manifest, args, rid_map, args.snapshot == "on")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
