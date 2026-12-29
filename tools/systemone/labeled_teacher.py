#!/usr/bin/env python3
"""Extract a deterministic labelled sample from decider-ai's teacher_data for calibration checks.

The pinned decider-ai clone @ 91b6fa9b has its labelled teacher data at `teacher_data/` (not
`tests/teacher_data/`): commands.jsonl, custom_questions.jsonl, routing_messages.jsonl and
routing_terse.jsonl carry `questions[*].answer` gold answers.  This tool turns a deterministic
seed sample (default 60 questions per answer type) into /v1/systemone requests plus a sidecar
JSONL with the gold option/level index for every question, suitable for ref_decider.py and
config_ablation.py.

Usage:
  python tools/systemone/labeled_teacher.py \
      --teacher-dir /mnt/pny/Modelos/systemone-ref/decider-src/teacher_data \
      --out-cases /mnt/pny/Modelos/systemone-ref/oracle-out/labeled-teacher-cases.jsonl \
      --out-golds /mnt/pny/Modelos/systemone-ref/oracle-out/labeled-teacher-golds.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from decider.systemone import render_question

SEED = 20261020
FILES = ["commands.jsonl", "routing_terse.jsonl", "routing_messages.jsonl", "custom_questions.jsonl"]


def clean_spec(q: dict) -> dict:
    spec = {}
    if "type" in q:
        spec["type"] = q["type"]
    if "instructions" in q:
        spec["instructions"] = q["instructions"]
    if "criteria" in q:
        spec["criteria"] = q["criteria"]
    if "isolated" in q:
        spec["isolated"] = q["isolated"]
    return spec


def gold_for(q: dict, rq: dict):
    typ = rq["type"]
    ans = q.get("answer")
    if typ == "choice":
        if ans in rq["names"]:
            return rq["names"].index(ans)
        return None
    if typ == "noul":
        if isinstance(ans, bool):
            return 1 if ans else 0
        if isinstance(ans, (int, float)) and ans in (0, 1):
            return int(ans)
        if isinstance(ans, str):
            low = ans.strip().lower()
            if low in ("true", "yes", "1"):
                return 1
            if low in ("false", "no", "0"):
                return 0
        return None
    if typ == "score":
        if isinstance(ans, bool):
            return None
        try:
            g = int(ans)
        except Exception:
            return None
        return g if 0 <= g < len(rq["names"]) else None
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teacher-dir", default="/mnt/pny/Modelos/systemone-ref/decider-src/teacher_data")
    ap.add_argument("--per-type", type=int, default=60)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out-cases", required=True)
    ap.add_argument("--out-golds", required=True)
    a = ap.parse_args(argv)

    teacher = Path(a.teacher_dir)
    candidates = {"choice": [], "noul": [], "score": []}
    for fname in FILES:
        path = teacher / fname
        if not path.exists():
            continue
        with open(path, encoding="utf-8") as f:
            for row_idx, line in enumerate(f):
                row = json.loads(line)
                state = row.get("state")
                for qidx, q in enumerate(row.get("questions", [])):
                    if "answer" not in q:
                        continue
                    spec = clean_spec(q)
                    try:
                        rq = render_question(spec)
                    except Exception:
                        continue
                    g = gold_for(q, rq)
                    if g is None:
                        continue
                    candidates[rq["type"]].append({
                        "source": fname, "row": row_idx, "qidx": qidx,
                        "state": state, "spec": spec, "gold": g, "type": rq["type"],
                    })

    rng = random.Random(a.seed)
    selected = []
    for typ in ("choice", "noul", "score"):
        cands = candidates[typ]
        k = min(a.per_type, len(cands))
        if k == 0:
            continue
        if k == len(cands):
            idxs = list(range(len(cands)))
        else:
            idxs = sorted(rng.sample(range(len(cands)), k))
        selected.extend(cands[i] for i in idxs)
    # deterministic output order by type, source, row, qidx
    order = {"choice": 0, "noul": 1, "score": 2}
    selected.sort(key=lambda c: (order[c["type"]], FILES.index(c["source"]), c["row"], c["qidx"]))

    cases_path, golds_path = Path(a.out_cases), Path(a.out_golds)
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
            }, ensure_ascii=False) + "\n")
    print(f"wrote {len(selected)} labelled requests to {cases_path} and golds to {golds_path}")
    from collections import Counter
    print("types:", dict(Counter(c["type"] for c in selected)))
    print("sources:", dict(Counter(c["source"] for c in selected)))


if __name__ == "__main__":
    main()
