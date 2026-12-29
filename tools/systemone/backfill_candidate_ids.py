#!/usr/bin/env python3
"""Backfill per-row `candidate_ids` into existing oracle result JSONL files.

Recomputes the candidate label token ids from the pinned tokenizer (`label_table` order
A..Z, AA.. up to 255 labels) and the case file, verifies the result's row/nopts structure
against decider-ai's prompt planning for that case, and adds `candidate_ids` per row
(list per slot, one token-id list per candidate label) without touching logits or any other
field.

Usage:
  python tools/systemone/backfill_candidate_ids.py --cases tests/fixtures/systemone/cases-v1.jsonl \
      --results out/a.jsonl out/b.jsonl
  python tools/systemone/backfill_candidate_ids.py --mode decide_gguf \
      --cases tests/fixtures/systemone/cases-v1.jsonl --results out/decide_gguf-q8_0-choice.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from transformers import AutoTokenizer
from decider.prompt import label_table, build, MAX_OPTIONS
from decider.systemone import render_question, render_state, plan_rows
from decider.infer import Example, Q, _NoShuffle

DEFAULT_TOKENIZER = "/mnt/pny/Modelos/decider-2b-hf-7614a6c7/tokenizer.json"


def protected_fingerprint(recs):
    payload = []
    for rec in recs:
        rows = rec.get("rows", [])
        payload.append({
            "logits": [row.get("logits") for row in rows],
            "dists": rec.get("dists"),
            "answers": rec.get("answers"),
            "index": rec.get("index"),
            "question_types": rec.get("question_types"),
            "row_nopts_slots": [{"nopts": row.get("nopts"), "slots": row.get("slots")} for row in rows],
        })
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def expected_rows(req: dict, mode: str, tok_hf, letters: list[int]):
    if mode == "decide_gguf":
        rqs = {qid: render_question(spec) for qid, spec in req["questions"].items()}
        nopts = [[len(rq["options"]) for rq in rqs.values()]]
    else:
        opts = req.get("options") or {}
        independent = bool(opts.get("independent", True))
        mst = int(opts.get("max_state_tokens", 32768))
        ctx = render_state(req["state"])
        rqs = {qid: render_question(spec) for qid, spec in req["questions"].items()}
        flat, _index = plan_rows(rqs, independent)  # config isolated_levels=true
        prompt_rows = [[r] for r in flat] if independent else ([flat] if flat else [])
        nopts = []
        for row in prompt_rows:
            it = build(Example(ctx, [Q(r["question"], r["options"], 0) for r in row]), tok_hf,
                       _NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=mst, layout="state_first")
            nopts.append([int(n) for n in it["nopts"]])
    return [[[int(x) for x in letters[:n]] for n in row_nopts] for row_nopts in nopts], nopts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", nargs="+", required=True)
    ap.add_argument("--cases", required=True)
    ap.add_argument("--tokenizer-json", default=DEFAULT_TOKENIZER)
    ap.add_argument("--mode", choices=["system_one", "decide_gguf"], default="system_one")
    a = ap.parse_args(argv)
    tok_json = Path(a.tokenizer_json)
    if not tok_json.is_file():
        raise SystemExit(f"pinned tokenizer not found: {tok_json}")
    tok_hf = AutoTokenizer.from_pretrained(str(tok_json.parent))
    letters = [int(x) for x in label_table(tok_hf)[1]]
    cases = [json.loads(line) for line in open(a.cases, encoding="utf-8") if line.strip()]
    total_records = total_rows = updated = verified = 0
    for path_s in a.results:
        path = Path(path_s)
        recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        fp_before_write = protected_fingerprint(recs)
        for rec in recs:
            ci = int(rec["case_index"])
            if not (0 <= ci < len(cases)):
                raise SystemExit(f"{path}: case_index {ci} not in {a.cases}")
            cand_expected, nopts_expected = expected_rows(cases[ci], a.mode, tok_hf, letters)
            rows = rec.get("rows", [])
            got_nopts = [list(row.get("nopts", [])) for row in rows]
            if got_nopts != nopts_expected:
                raise SystemExit(f"{path} case {ci}: row/nopts {got_nopts} != expected {nopts_expected}")
            old_fp = hashlib.sha256(json.dumps([r.get("logits") for r in rows], separators=(",", ":")).encode()).hexdigest()
            for row, cand in zip(rows, cand_expected):
                if "candidate_ids" in row:
                    if row["candidate_ids"] != cand:
                        raise SystemExit(f"{path} case {ci}: candidate_ids differ from computed")
                    verified += 1
                else:
                    row["candidate_ids"] = cand
                    updated += 1
                total_rows += 1
            new_fp = hashlib.sha256(json.dumps([r.get("logits") for r in rows], separators=(",", ":")).encode()).hexdigest()
            if old_fp != new_fp:
                raise AssertionError(f"{path} case {ci}: logits fingerprint changed")
            total_records += 1
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            for rec in recs:
                f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
        tmp_recs = [json.loads(line) for line in open(tmp, encoding="utf-8") if line.strip()]
        if len(tmp_recs) != len(recs):
            raise AssertionError(f"{path}: .tmp record count {len(tmp_recs)} != {len(recs)}")
        fp_tmp = protected_fingerprint(tmp_recs)
        if fp_tmp != fp_before_write:
            raise AssertionError(
                f"{path}: .tmp fingerprint changed before os.replace: {fp_before_write} != {fp_tmp}")
        os.replace(tmp, path)
        reread = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
        fp_after = protected_fingerprint(reread)
        if fp_after != fp_before_write:
            raise AssertionError(
                f"{path}: logits/dists/answers fingerprint changed across write: {fp_before_write} != {fp_after}")
        print(f"backfilled {path.name}: {len(recs)} records; logits/dists/answers fingerprint equal after re-read")
    print(f"records={total_records} rows={total_rows} updated_rows={updated} verified_existing_rows={verified}")


if __name__ == "__main__":
    main()
