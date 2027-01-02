#!/usr/bin/env python3
"""Runnable token/length and run-statistics reports for the committed fixtures/results.

Token/length statistics use the pinned Decider tokenizer and decider-ai's prompt builder with
each request's own options (independent, max_state_tokens, config isolated_levels=true).
Percentiles use numpy.percentile(..., method="linear").

Examples:
  python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-v1.jsonl \
      --subset tests/fixtures/systemone/cases-v1-subset.json
  python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-v1-options.jsonl
  python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-teacher-v1.jsonl
  python tools/systemone/stats.py --results /mnt/.../gguf-q8_0-full.jsonl /mnt/.../torch-bf16-subset.jsonl
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

DEFAULT_TOKENIZER_DIR = "/mnt/pny/Modelos/decider-2b-hf-7614a6c7"


def token_case_stats(path: str, tokenizer_dir: str):
    from transformers import AutoTokenizer
    from decider.systemone import render_question, render_state, plan_rows
    from decider.prompt import build, MAX_OPTIONS
    from decider.infer import Example, Q, _NoShuffle
    tok = AutoTokenizer.from_pretrained(tokenizer_dir)
    rows = 0
    slots = 0
    total_tokens = 0
    state_lens = []
    max_prompt = 0
    qtypes = Counter()
    indep = Counter()
    mst_counts = Counter()
    truncated = 0
    multi_slot_rows = 0
    n_cases = 0
    case_records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            req = json.loads(line)
            n_cases += 1
            opts = req.get("options") or {}
            independent = bool(opts.get("independent", True))
            mst = int(opts.get("max_state_tokens", 32768))
            indep[str(independent)] += 1
            mst_counts[str(mst)] += 1
            ctx = render_state(req["state"])
            st_len = len(tok.encode("Context:\n" + ctx, add_special_tokens=False))
            state_lens.append(st_len)
            if st_len > mst:
                truncated += 1
            rqs = {k: render_question(v) for k, v in req["questions"].items()}
            for rq in rqs.values():
                qtypes[rq["type"]] += 1
            flat, _index = plan_rows(rqs, independent)
            prompt_rows = [[r] for r in flat] if independent else ([flat] if flat else [])
            toks_this = 0
            max_this = 0
            for row in prompt_rows:
                it = build(Example(ctx, [Q(r["question"], r["options"], 0) for r in row]), tok,
                           _NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=mst, layout="state_first")
                rows += 1
                slots += len(it["slots"])
                if len(it["slots"]) > 1:
                    multi_slot_rows += 1
                toks_this += len(it["ids"])
                max_this = max(max_this, len(it["ids"]))
            total_tokens += toks_this
            max_prompt = max(max_prompt, max_this)
            case_records.append({"i": n_cases - 1, "tokens": toks_this, "max_this": max_this,
                                 "rows": len(prompt_rows), "state_tokens": st_len})
    buckets = {
        "<64": sum(1 for x in state_lens if x < 64),
        "64-256": sum(1 for x in state_lens if 64 <= x < 256),
        "256-1k": sum(1 for x in state_lens if 256 <= x < 1024),
        "1k-4k": sum(1 for x in state_lens if 1024 <= x < 4096),
        "4k-8k": sum(1 for x in state_lens if 4096 <= x < 8192),
        "8k-16k": sum(1 for x in state_lens if 8192 <= x < 16384),
        ">=16k": sum(1 for x in state_lens if x >= 16384),
    }
    return {
        "file": path, "bytes": Path(path).stat().st_size, "cases": n_cases,
        "rows": rows, "slots": slots, "multi_slot_rows": multi_slot_rows,
        "total_prompt_tokens": total_tokens,
        "state_tokens": {"min": min(state_lens), "max": max(state_lens),
                         "p50": float(np.percentile(state_lens, 50, method="linear")),
                         "p99": float(np.percentile(state_lens, 99, method="linear")),
                         "buckets": buckets},
        "max_prompt_row_tokens": max_prompt,
        "question_types": dict(qtypes),
        "independent": dict(indep),
        "max_state_tokens": dict(mst_counts),
        "truncated_cases": truncated,
    }, case_records


def subset_stats(subset_path: str, case_records):
    obj = json.loads(Path(subset_path).read_text(encoding="utf-8"))
    idxs = obj["indices"] if isinstance(obj, dict) else obj
    by_i = {r["i"]: r for r in case_records}
    sel = [by_i[i] for i in idxs if i in by_i]
    return {
        "file": subset_path, "count": len(sel), "rows": sum(r["rows"] for r in sel),
        "total_prompt_tokens": sum(r["tokens"] for r in sel),
        "max_prompt_row_tokens": max((r["max_this"] for r in sel), default=0),
        "seed": obj.get("seed") if isinstance(obj, dict) else None,
    }


def result_stats(path: str):
    cases = rows = tokens = 0
    qtypes = Counter()
    total_ms, score_ms, build_ms = [], [], []
    bytes_ = Path(path).stat().st_size
    provs = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            cases += 1
            rows += len(rec.get("rows", []))
            tokens += sum(rec.get("prompt_tokens", []))
            for m in rec.get("dists", {}).values():
                qtypes[m["type"]] += 1
            t = rec.get("timing_ms", {})
            total_ms.append(float(t.get("total", 0.0)))
            score_ms.append(float(t.get("score", 0.0)))
            build_ms.append(float(t.get("build", 0.0)))
            if "provenance" in rec:
                p = rec["provenance"]
                provs.add((p.get("model_sha256"), p.get("config_sha256"),
                           p.get("config_version_label"), p.get("decider_ai_commit"),
                           p.get("llama_cpp_python_version"), p.get("llama_cpp_vendored_commit"),
                           p.get("torch_version")))
    def stats(xs):
        if not xs:
            return {}
        return {
            "sum_s": sum(xs) / 1000.0,
            "mean_ms": float(np.mean(xs)),
            "p50_ms": float(np.percentile(xs, 50, method="linear")),
            "p95_ms": float(np.percentile(xs, 95, method="linear")),
            "p99_ms": float(np.percentile(xs, 99, method="linear")),
            "max_ms": float(np.max(xs)),
        }
    return {
        "file": path, "bytes": bytes_, "cases": cases, "rows": rows,
        "total_prompt_tokens": tokens, "question_types": dict(qtypes),
        "timing_percentile_method": "numpy.percentile(..., method='linear')",
        "total_ms": stats(total_ms), "score_ms": stats(score_ms), "build_ms": stats(build_ms),
        "provenance_count": len(provs),
        "provenance_distinct": [list(x) for x in sorted(provs, key=lambda z: str(z))],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cases", default=None, help="case JSONL for token/length stats")
    ap.add_argument("--subset", default=None, help="subset JSON to summarize against --cases")
    ap.add_argument("--tokenizer-dir", default=DEFAULT_TOKENIZER_DIR)
    ap.add_argument("--results", nargs="*", default=None, help="result JSONL files for run/timing stats")
    a = ap.parse_args(argv)
    out = {}
    if a.cases:
        cs, case_records = token_case_stats(a.cases, a.tokenizer_dir)
        out["cases"] = cs
        if a.subset:
            out["subset"] = subset_stats(a.subset, case_records)
    if a.results:
        out["results"] = [result_stats(p) for p in a.results]
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
