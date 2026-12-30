#!/usr/bin/env python3
"""Build the seeded, stratified realistic fixture from decider-src teacher_data.

Sources: the pinned decider-ai clone's teacher_data/ (commands.jsonl, routing_terse.jsonl,
routing_messages.jsonl, custom_questions.jsonl), which has 46,782 questions with `answer`
gold labels at commit 91b6fa9b.  All questions are retained as candidates; anything rejected
by decider.systemone render/gold validation is counted in the manifest with its reason (at
this pinned commit the skipped count is 0).

Strata: (source file, recipe).  Per answer type, 500 questions are allocated across strata
proportionally to stratum size using the largest-remainder method, then sampled without
replacement with random.Random(seed).  Outputs:
  * cases-teacher-v1.jsonl       — pure /v1/systemone requests (one question per request, qid "q")
  * cases-teacher-v1-golds.jsonl — sidecar {case_index, qid, gold, type, source, row, qidx, ...}
  * cases-teacher-v1-manifest.json (optional --manifest-out)

Usage:
  python tools/systemone/cases_teacher.py \
      --teacher-dir /mnt/pny/Modelos/systemone-ref/decider-src/teacher_data \
      --out tests/fixtures/systemone/cases-teacher-v1.jsonl \
      --golds-out tests/fixtures/systemone/cases-teacher-v1-golds.jsonl \
      --manifest-out tests/fixtures/systemone/cases-teacher-v1-manifest.json
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from decider.systemone import render_question

SEED = 20261020
PER_TYPE = 500
FILES = ["commands.jsonl", "routing_terse.jsonl", "routing_messages.jsonl", "custom_questions.jsonl"]


def clean_spec(q: dict) -> dict:
    return {k: q[k] for k in ("type", "instructions", "criteria", "isolated") if k in q}


def gold_for(q: dict, rq: dict):
    typ = rq["type"]
    ans = q.get("answer")
    if typ == "choice":
        if ans in rq["names"]:
            return rq["names"].index(ans), None
        return None, "choice_answer_not_in_criteria"
    if typ == "noul":
        if isinstance(ans, bool):
            return (1 if ans else 0), None
        if isinstance(ans, (int, float)) and ans in (0, 1):
            return int(ans), None
        if isinstance(ans, str) and ans.strip().lower() in ("true", "yes", "1", "false", "no", "0"):
            return (1 if ans.strip().lower() in ("true", "yes", "1") else 0), None
        return None, "noul_answer_not_boolean"
    if typ == "score":
        if isinstance(ans, bool):
            return None, "score_answer_is_bool"
        try:
            g = int(ans)
        except Exception:
            return None, "score_answer_not_int"
        if 0 <= g < len(rq["names"]):
            return g, None
        return None, "score_answer_out_of_range"
    return None, f"unknown_type:{typ}"


def allocate_largest_remainder(sizes: dict, total: int) -> dict:
    grand = sum(sizes.values())
    quotas = {}
    floors = {}
    for k, n in sizes.items():
        exact = total * n / grand if grand else 0.0
        fl = int(exact)
        floors[k] = fl
        quotas[k] = exact - fl
    left = total - sum(floors.values())
    order = sorted(quotas, key=lambda k: (-quotas[k], k))
    for k in order[:left]:
        floors[k] += 1
    return floors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher-dir", default="/mnt/pny/Modelos/systemone-ref/decider-src/teacher_data")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--per-type", type=int, default=PER_TYPE)
    ap.add_argument("--out", required=True)
    ap.add_argument("--golds-out", required=True)
    ap.add_argument("--manifest-out", default=None)
    ap.add_argument("--subset-out", default=None,
                    help="optional deterministic subset JSON (stratified per type from the 1500)")
    ap.add_argument("--subset-per-type", type=int, default=300)
    ap.add_argument("--small-subset-out", default=None,
                    help="optional smaller deterministic per-type subset JSON (e.g. for torch)")
    ap.add_argument("--small-per-type", type=int, default=100)
    a = ap.parse_args(argv)

    teacher = Path(a.teacher_dir)
    candidates = defaultdict(list)
    skipped = Counter()
    total_questions = 0
    files_seen = []
    for fname in FILES:
        path = teacher / fname
        if not path.exists():
            continue
        files_seen.append(fname)
        with open(path, encoding="utf-8") as f:
            for row_idx, line in enumerate(f):
                if not line.strip():
                    continue
                row = json.loads(line)
                state = row.get("state")
                recipe = row.get("recipe")
                domain = row.get("domain")
                for qidx, q in enumerate(row.get("questions", [])):
                    total_questions += 1
                    if "answer" not in q:
                        skipped["missing_answer"] += 1
                        continue
                    spec = clean_spec(q)
                    try:
                        rq = render_question(spec)
                    except Exception as e:
                        skipped[f"render_error:{type(e).__name__}"] += 1
                        continue
                    g, why = gold_for(q, rq)
                    if g is None:
                        skipped[why or "bad_gold"] += 1
                        continue
                    typ = rq["type"]
                    candidates[typ].append({
                        "source": fname, "row": row_idx, "qidx": qidx,
                        "recipe": recipe, "domain": domain, "state": state,
                        "spec": spec, "gold": g, "type": typ,
                        "stratum": f"{fname}:{recipe}",
                    })

    rng = random.Random(a.seed)
    selected = []
    manifest_strata = {}
    for typ in ("choice", "score", "noul"):
        cands = candidates[typ]
        groups = defaultdict(list)
        for c in cands:
            groups[c["stratum"]].append(c)
        sizes = {k: len(v) for k, v in groups.items()}
        quotas = allocate_largest_remainder(sizes, a.per_type)
        got = 0
        typ_strata = {}
        for stratum in sorted(groups):
            g = groups[stratum]
            q = quotas[stratum]
            if q > len(g):
                raise RuntimeError(f"quota {q} > candidate count {len(g)} for {stratum}")
            if q == 0:
                typ_strata[stratum] = {"candidates": len(g), "selected": 0}
                continue
            idxs = sorted(rng.sample(range(len(g)), q))
            picked = [g[j] for j in idxs]
            selected.extend(picked)
            got += len(picked)
            typ_strata[stratum] = {"candidates": len(g), "selected": len(picked)}
        if got != a.per_type:
            raise RuntimeError(f"{typ}: selected {got}, expected {a.per_type}")
        manifest_strata[typ] = {"candidates": len(cands), "selected": got, "strata": typ_strata}

    # Stable output order: type, source file order, row, qidx
    order = {"choice": 0, "noul": 1, "score": 2}
    selected.sort(key=lambda c: (order[c["type"]], FILES.index(c["source"]), c["row"], c["qidx"]))
    cases_path, golds_path = Path(a.out), Path(a.golds_out)
    cases_path.parent.mkdir(parents=True, exist_ok=True)
    golds_path.parent.mkdir(parents=True, exist_ok=True)
    with open(cases_path, "w", encoding="utf-8") as fc, open(golds_path, "w", encoding="utf-8") as fg:
        for i, c in enumerate(selected):
            req = {
                "model": "decider-2b",
                "state": c["state"],
                "questions": {"q": c["spec"]},
                "options": {"independent": True, "abstain_below": 0.0, "max_state_tokens": 32768},
            }
            fc.write(json.dumps(req, ensure_ascii=False, separators=(",", ":")) + "\n")
            fg.write(json.dumps({
                "case_index": i, "qid": "q", "gold": c["gold"], "type": c["type"],
                "source": c["source"], "row": c["row"], "qidx": c["qidx"],
                "recipe": c["recipe"], "domain": c["domain"], "stratum": c["stratum"],
            }, ensure_ascii=False) + "\n")
    manifest = {
        "seed": a.seed, "per_type": a.per_type, "teacher_dir": str(teacher), "files": files_seen,
        "total_questions": total_questions, "skipped_total": sum(skipped.values()),
        "skipped_reasons": dict(skipped),
        "candidates_by_type": {t: len(candidates[t]) for t in ("choice", "score", "noul")},
        "selected_by_type": dict(Counter(c["type"] for c in selected)),
        "selected_total": len(selected),
        "strata": manifest_strata,
        "cases_file": str(cases_path), "golds_file": str(golds_path),
        "cases_bytes": cases_path.stat().st_size,
    }
    if a.subset_out:
        sub_rng = random.Random(a.seed + 1)
        by_type = defaultdict(list)
        for idx, c in enumerate(selected):
            by_type[c["type"]].append(idx)
        sub_idxs = []
        for typ in ("choice", "noul", "score"):
            pool = by_type[typ]
            k = min(a.subset_per_type, len(pool))
            sub_idxs.extend(sorted(sub_rng.sample(pool, k)))
        sub_idxs.sort()
        sub_obj = {
            "description": f"Deterministic {a.subset_per_type}-per-type subset of cases-teacher-v1.jsonl (seed {a.seed + 1}), used for torch and Q4_K_M/BF16 GGUF comparison when smaller than the full 1500 set.",
            "source": "cases-teacher-v1.jsonl", "seed": a.seed + 1,
            "subset_per_type": a.subset_per_type, "count": len(sub_idxs), "indices": sub_idxs,
        }
        Path(a.subset_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.subset_out).write_text(json.dumps(sub_obj, indent=1) + "\n", encoding="utf-8")
        manifest["subset"] = {"file": str(a.subset_out), "seed": a.seed + 1,
                              "per_type": a.subset_per_type, "count": len(sub_idxs)}
    if a.small_subset_out:
        small_rng = random.Random(a.seed + 2)
        by_type = defaultdict(list)
        base_pool = set(sub_idxs) if a.subset_out else set(range(len(selected)))
        for idx, c in enumerate(selected):
            if idx in base_pool:
                by_type[c["type"]].append(idx)
        small_idxs = []
        for typ in ("choice", "noul", "score"):
            pool = sorted(by_type[typ])
            k = min(a.small_per_type, len(pool))
            small_idxs.extend(sorted(small_rng.sample(pool, k)))
        small_idxs.sort()
        small_obj = {
            "description": f"Deterministic {a.small_per_type}-per-type subset of cases-teacher-v1.jsonl drawn from cases-teacher-v1-subset900.json (seed {a.seed + 2}), used for the torch BF16 teacher run (>=300 questions) on the same cases as Q4_K_M/BF16.",
            "source": "cases-teacher-v1.jsonl", "seed": a.seed + 2,
            "subset_per_type": a.small_per_type, "count": len(small_idxs), "indices": small_idxs,
        }
        Path(a.small_subset_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.small_subset_out).write_text(json.dumps(small_obj, indent=1) + "\n", encoding="utf-8")
        manifest["small_subset"] = {"file": str(a.small_subset_out), "seed": a.seed + 2,
                                    "per_type": a.small_per_type, "count": len(small_idxs)}
    if a.manifest_out:
        Path(a.manifest_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.manifest_out).write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(selected)} teacher questions to {cases_path} ({cases_path.stat().st_size} bytes)")
    print(f"golds: {golds_path}; total candidates={total_questions}; skipped={sum(skipped.values())} {dict(skipped)}")
    print("selected by type:", dict(Counter(c["type"] for c in selected)))


if __name__ == "__main__":
    main()
