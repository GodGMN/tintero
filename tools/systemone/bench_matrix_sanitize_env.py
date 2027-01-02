#!/usr/bin/env python3
"""Sanitize engine_env in existing bench_matrix.py result JSONs to the whitelist.

Earlier result files may contain unrelated host environment variables.
This utility filters ``engine_env`` to the whitelist using
``bench_matrix.public_engine_env`` and records provenance when it changes a
file.

Usage:
  python tools/systemone/bench_matrix_sanitize_env.py --input results/*.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "tools" / "systemone"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from bench_matrix import public_engine_env  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", nargs="+", required=True, type=Path)
    args = ap.parse_args()
    for path in args.input:
        p = path.resolve()
        doc = json.loads(p.read_text())
        env = doc.get("engine_env")
        if not isinstance(env, dict):
            print(f"{p}: no engine_env dict (skipped)")
            continue
        clean = public_engine_env(env)
        if clean == env:
            print(f"{p}: engine_env already whitelisted ({sorted(clean)})")
            continue
        before = sha256_file(p)
        doc["engine_env"] = clean
        doc.setdefault("postprocessing", []).append({
            "tool": "tools/systemone/bench_matrix_sanitize_env.py",
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "action": "filter_engine_env_to_whitelist",
            "input_sha256_before": before,
            "kept_keys": sorted(clean),
        })
        tmp = p.with_suffix(p.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n")
        tmp.replace(p)
        print(f"{p}: filtered engine_env to {sorted(clean)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
