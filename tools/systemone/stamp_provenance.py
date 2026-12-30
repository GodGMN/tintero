#!/usr/bin/env python3
"""Add provenance metadata to result JSONL produced before provenance existed (logits untouched).

Rewrites each record with the canonical `provenance` block (model/config sha256, stale
config version only as `config_version_label`, decider-ai commit, llama-cpp-python version +
vendored llama.cpp commit, torch/transformers versions) plus
`provenance.stamped = {"tool": ..., "date": ...}`, removes the old `config.version`
identity key, checks `--model` against `rec["source"]["gguf"]` for GGUF files, and optionally
fixes old `forwards` semantics.

Flags:
  --results PATH [PATH ...]     result files to rewrite in place (or use --out-dir)
  --backend torch|gguf          kind of oracle that produced them
  --model FILE                  model.safetensors (torch) or .gguf file
  --config-dir DIR              directory holding decider_config.json/tokenizer.json
  --cumulative-forwards         old GGUF files stored cumulative forwards: convert to per-case deltas
                                (idempotent: skipped if forwards are already per-case == len(rows))
  --torch-missing-forwards      old torch files omitted forwards: compute forward-call count from chunking
  --stamp-date YYYY-MM-DD       date recorded in provenance.stamped (default: today)
  --out-dir DIR                 write stamped files to DIR instead of overwriting
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
from pathlib import Path

from ref_decider import GGUFOracle, TorchOracle, provenance


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--backend", choices=["torch", "gguf"], required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--config-dir", required=True)
    ap.add_argument("--cumulative-forwards", action="store_true")
    ap.add_argument("--torch-missing-forwards", action="store_true")
    ap.add_argument("--stamp-date", default=datetime.date.today().isoformat())
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args(argv)
    desc = TorchOracle.backend_desc if a.backend == "torch" else GGUFOracle.backend_desc
    prov = provenance(a.backend, desc, a.model, a.config_dir,
                      device="cpu", dtype="torch.bfloat16" if a.backend == "torch" else "GGUF llama.cpp")
    prov = dict(prov)
    prov["stamped"] = {"tool": "tools/systemone/stamp_provenance.py", "date": a.stamp_date}
    model_norm = str(Path(a.model))
    for path_s in a.results:
        path = Path(path_s)
        recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        for rec in recs:
            if a.backend == "gguf":
                src_gguf = (rec.get("source") or {}).get("gguf")
                if src_gguf != model_norm:
                    raise SystemExit(f"{path} case {rec.get('case_index')}: source.gguf {src_gguf!r} != --model {model_norm!r}")
            rec["provenance"] = prov
            cfg = dict(rec.get("config") or {})
            cfg.pop("version", None)
            rec["config"] = cfg
        if a.cumulative_forwards:
            already_delta = all(rec.get("forwards") == len(rec.get("rows", [])) for rec in recs)
            if not already_delta:
                prev_fwd = 0
                for rec in recs:
                    cur = int(rec["forwards"])
                    delta = cur - prev_fwd
                    prev_fwd = cur
                    if delta != len(rec.get("rows", [])):
                        raise AssertionError(f"{path} case {rec.get('case_index')}: delta forwards {delta} != rows {len(rec.get('rows', []))}")
                    rec["forwards"] = delta
        if a.torch_missing_forwards:
            for rec in recs:
                if "forwards" not in rec:
                    pts = rec.get("prompt_tokens") or [max((len(r["ids"]) for r in rec.get("rows", [])), default=1)]
                    per = max(1, 65536 // max(pts))
                    rec["forwards"] = int(math.ceil(len(rec.get("rows", [])) / per))
        out_path = Path(a.out_dir) / path.name if a.out_dir else path
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        print(f"stamped {len(recs)} records in {out_path}")


if __name__ == "__main__":
    main()
