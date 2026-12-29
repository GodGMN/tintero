#!/usr/bin/env python3
"""Accuracy / NLL / top-label ECE of oracle result files against gold answers.

Recomputes each question's distribution from the saved raw logits under a given
decider_config.json (so multi-slot rows and alternative noul temperatures are handled by
config_ablation.recompute_case), then evaluates the gold option/level index from a sidecar
JSONL produced by cases_teacher.py / labeled_teacher.py.

Usage:
  python tools/systemone/eval_gold.py \
    --config tests/fixtures/systemone/configs/decider_config-v12.json \
    --golds tests/fixtures/systemone/cases-teacher-v1-golds.jsonl \
    --results q8_0=/mnt/.../teacher-gguf-q8_0.jsonl \
    --results q4_k_m=/mnt/.../teacher-gguf-q4_k_m.jsonl \
    --results bf16_gguf=/mnt/.../teacher-gguf-bf16.jsonl \
    --results torch_bf16=/mnt/.../teacher-torch-bf16.jsonl

To reproduce the calibrated-noul row add `--noul-temp 3.185`.
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from config_ablation import load_config, recompute_case


def ece_10bin(correct: np.ndarray, conf: np.ndarray) -> float:
    n = len(correct)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, 11)
    ece = 0.0
    for j in range(10):
        lo, hi = bins[j], bins[j + 1]
        mask = (conf >= lo) & (conf <= hi) if j == 9 else (conf >= lo) & (conf < hi)
        cnt = int(mask.sum())
        if cnt:
            ece += (cnt / n) * abs(float(correct[mask].mean() - conf[mask].mean()))
    return float(ece)


def load_golds(path: str):
    golds = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            g = json.loads(line)
            golds[int(g["case_index"])].append(g)
    return golds


def eval_file(path: str, cfg: dict, golds: dict):
    buckets = {k: {"n": 0, "correct": [], "conf": [], "nll": []} for k in ("choice", "score", "noul", "all")}
    n_questions = 0
    n_with_gold = 0
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        rec = json.loads(line)
        ci = int(rec["case_index"])
        dists = recompute_case(rec, cfg)
        n_questions += len(dists)
        for g in golds.get(ci, []):
            qid = g.get("qid", "q")
            if qid not in dists:
                continue
            d = dists[qid]
            p = np.asarray(d["p"], dtype=np.float64)
            gi = int(g["gold"])
            if not (0 <= gi < len(p)):
                continue
            typ = d["type"]
            if typ not in ("choice", "score", "noul"):
                typ = "choice"
            pred = int(np.argmax(p))
            ok = 1.0 if pred == gi else 0.0
            conf = float(p[pred])
            nll = -math.log(max(float(p[gi]), 1e-300))
            n_with_gold += 1
            for k in (typ, "all"):
                b = buckets[k]
                b["n"] += 1
                b["correct"].append(ok)
                b["conf"].append(conf)
                b["nll"].append(nll)
    out = {"n_questions": n_questions, "n_with_gold": n_with_gold, "types": {}}
    for k, b in buckets.items():
        n = b["n"]
        if n == 0:
            out["types"][k] = {"n": 0}
            continue
        c = np.asarray(b["correct"], dtype=np.float64)
        p = np.asarray(b["conf"], dtype=np.float64)
        out["types"][k] = {
            "n": n,
            "accuracy": float(c.mean()),
            "mean_confidence": float(p.mean()),
            "nll": float(np.mean(b["nll"])),
            "ece_10bin": ece_10bin(c, p),
        }
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--golds", required=True)
    ap.add_argument("--results", action="append", default=[], help="[label=]result.jsonl (repeatable)")
    ap.add_argument("--noul-temp", type=float, default=None, help="override temperature_by_type.noul")
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)
    if not a.results:
        ap.error("at least one --results is required")
    cfg = load_config(a.config)
    if a.noul_temp is not None:
        cfg = dict(cfg)
        m = dict(cfg.get("temperature_by_type") or {})
        m["noul"] = float(a.noul_temp)
        cfg["temperature_by_type"] = m
    golds = load_golds(a.golds)
    md = ["# Gold evaluation", "",
          f"- config: `{a.config}`" + (f" (noul T override {a.noul_temp})" if a.noul_temp is not None else ""),
          f"- golds: `{a.golds}` ({sum(len(v) for v in golds.values())} questions)", ""]
    md.append("| backend | type | n | accuracy | mean confidence | NLL | ECE (10-bin) |")
    md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
    json_out = {"config": a.config, "noul_temperature": (cfg.get("temperature_by_type") or {}).get("noul"),
                "golds": a.golds, "results": {}}
    for spec in a.results:
        if "=" in spec and not Path(spec).exists():
            label, path = spec.split("=", 1)
        else:
            label, path = Path(spec).stem, spec
        res = eval_file(path, cfg, golds)
        json_out["results"][label] = {"path": path, **res}
        for t in ("choice", "score", "noul", "all"):
            s = res["types"][t]
            if not s.get("n"):
                continue
            md.append(f"| {label} | {t} | {s['n']} | {s['accuracy']:.4f} | {s['mean_confidence']:.4f} | "
                      f"{s['nll']:.4f} | {s['ece_10bin']:.4f} |")
    md.append("")
    text = "\n".join(md)
    print(text)
    if a.md_out:
        Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md_out).write_text(text + "\n", encoding="utf-8")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(json_out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
