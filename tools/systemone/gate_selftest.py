#!/usr/bin/env python3
"""Run diff.py --gate on every GGUF result file in a directory against itself.

Skips input files without `dists` and torch results (source.hf_dir / PyTorch provenance).
Reads gate results from diff.py's JSON output (`--json-out`), never by parsing markdown.
Requires `--out-dir` (no default; never writes into oracle-out implicitly) and tests both
versioned profiles by default. Exits non-zero if any file/profile fails validation or gate.

Usage:
  python tools/systemone/gate_selftest.py --results-dir /mnt/pny/Modelos/systemone-ref/oracle-out \
    --out-dir /mnt/pny/Modelos/systemone-ref/oracle-out/gate-selftest
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="/mnt/pny/Modelos/systemone-ref/oracle-out")
    ap.add_argument("--out-dir", required=True, help="directory for gate self-test outputs (required)")
    ap.add_argument("--diff", default=str(Path(__file__).with_name("diff.py")))
    ap.add_argument("--profiles", default="design-v1,calibrated-v2",
                    help="comma-separated profiles to test (default both)")
    a = ap.parse_args(argv)
    OUT = Path(a.results_dir)
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    diff = Path(a.diff).resolve()
    profiles = [p.strip() for p in a.profiles.split(",") if p.strip()]
    files = []
    malformed = []
    for p in sorted(OUT.glob("*.jsonl")):
        lines = [l for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
        if not lines:
            malformed.append((p, "empty JSONL file"))
            continue
        recs = []
        bad = None
        for lineno, line in enumerate(lines, 1):
            try:
                rec = json.loads(line)
            except Exception as e:
                bad = f"line {lineno}: {e}"
                break
            if not isinstance(rec, dict):
                bad = f"line {lineno}: record is not a JSON object"
                break
            recs.append(rec)
        if bad is not None:
            malformed.append((p, bad))
            continue
        first = recs[0]
        if "dists" not in first:
            continue
        if "hf_dir" in (first.get("source") or {}) or "PyTorch" in str(first.get("provenance", {}).get("oracle", "")):
            continue
        files.append((p, recs))
    rows = []
    failed = False
    combined = []
    for p, bad in malformed:
        for prof in profiles:
            msg = f"malformed JSONL: {bad}"
            print(f"{p.name:48s} {prof:14s} exit=2 ERROR: {msg}")
            failed = True
            rows.append({"file": p.name, "profile": prof, "exit": 2,
                         "gate": "ERROR", "error": msg})
            combined.append(f"# {p.name} [{prof}]\nMALFORMED: {msg}\n")
    for p, recs in files:
        for prof in profiles:
            with tempfile.TemporaryDirectory() as td:
                jp = Path(td) / "out.json"
                cmd = [sys.executable, str(diff), "--ref", str(p), "--test", f"self={p}",
                       "--gate", "--profile", prof, "--json-out", str(jp)]
                r = subprocess.run(cmd, capture_output=True, text=True)
                if r.returncode not in (0, 1) or not jp.exists():
                    print(f"{p.name:48s} {prof:14s} exit={r.returncode} ERROR: {r.stderr.strip()[:200]}")
                    failed = True
                    rows.append({"file": p.name, "profile": prof, "exit": r.returncode,
                                 "gate": "ERROR", "error": r.stderr.strip()})
                    continue
                data = json.loads(jp.read_text(encoding="utf-8"))
                gate = data["tests"]["self"].get("gate")
                if gate is None:
                    print(f"{p.name:48s} {prof:14s} exit={r.returncode} ERROR: missing gate JSON")
                    failed = True
                    rows.append({"file": p.name, "profile": prof, "exit": r.returncode,
                                 "gate": "ERROR", "error": "missing gate JSON"})
                    continue
                gate_ok = bool(gate["passed"]) and r.returncode == 0
                qs = sum(len(x.get("dists", {})) for x in recs)
                rows.append({
                    "file": p.name, "profile": prof, "profile_sha256": gate.get("profile_sha256"),
                    "cases": len(recs), "questions": qs, "exit": r.returncode,
                    "gate": "PASS" if gate_ok else "FAIL",
                    "tie_break_violations": gate.get("tie_break_violations"),
                    "rows": gate.get("rows", []),
                })
                combined.append(f"# {p.name} [{prof}]\n```\n{r.stdout}\n```\n")
                print(f"{p.name:48s} {prof:14s} exit={r.returncode} gate={'PASS' if gate_ok else 'FAIL'} "
                      f"tb={gate.get('tie_break_violations')} cases={len(recs)} q={qs}")
                if not gate_ok:
                    failed = True
    (out_dir / "gate-selftest-summary.json").write_text(
        json.dumps(rows, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    (out_dir / "gate-selftest-all-gguf.md").write_text("\n".join(combined), encoding="utf-8")
    print(f"gate self-test: {len(files)} GGUF reference files + {len(malformed)} malformed x {len(profiles)} "
          f"profiles = {len(rows)} runs, all pass={not failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
