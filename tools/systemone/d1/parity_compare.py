#!/usr/bin/env python3
"""Compare full-vocab logits and per-slot candidate logits between two d1 records.

Used for HIP-vs-SYCL (or any engine pair) parity: loads each set's full-vocab
FP32 logits array (``full_logits_file``) and every slot's candidate logits, and
reports absolute deltas plus structure/answer agreement.  No model values are
embedded here; records and logits are read from the paths given.

Usage:
  python -I parity_compare.py --reference /path/to/reference/record.json \
      --candidate /path/to/candidate/record.json --out /path/to/parity-report.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def discrete_answer(ans: dict):
    if ans["type"] == "noul":
        return "yes" if float(ans["noul"]) >= 0.5 else "no"
    if ans["type"] == "choice":
        if "choices" in ans:
            return list(ans["choices"])
        return ans["choice"]
    if ans["type"] == "score":
        return float(ans["score"])
    raise ValueError(ans["type"])


def pct(vals):
    a = np.asarray(vals, dtype=np.float64)
    if a.size == 0:
        return {"n": 0}
    return {
        "n": int(a.size),
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(a.max()),
        "mean": float(a.mean()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reference", required=True)
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--max-abs", type=float, default=None,
                    help="fail when full-vocab max abs delta exceeds this bound")
    ap.add_argument("--fail-on-argmax", action="store_true",
                    help="fail on any full-vocab slot argmax mismatch")
    ap.add_argument("--fail-on-answer", action="store_true",
                    help="fail on any discrete answer mismatch")
    args = ap.parse_args()

    ref_path = Path(args.reference).resolve()
    cand_path = Path(args.candidate).resolve()
    ref = json.loads(ref_path.read_text())
    cand = json.loads(cand_path.read_text())

    structure_mismatches = []
    full_max = 0.0
    full_sum = 0.0
    full_count = 0
    full_sets_compared = 0
    full_slot_max = []
    argmax_mismatch_count = 0
    argmax_mismatches = []
    cand_uncentered = []
    cand_centered = []
    slot_max_uncentered = []
    slot_max_centered = []
    sets_compared = 0
    slots_compared = 0
    entries = 0
    answers_total = 0
    answers_agree = 0
    answer_mismatch_count = 0
    answer_mismatches = []
    missing_sets = []

    if set(ref["cases"]) != set(cand["cases"]):
        structure_mismatches.append({
            "kind": "case_set",
            "missing_in_candidate": sorted(set(ref["cases"]) - set(cand["cases"])),
            "extra_in_candidate": sorted(set(cand["cases"]) - set(ref["cases"])),
        })

    for cid, rcase in ref["cases"].items():
        ccase = cand["cases"].get(cid)
        if ccase is None:
            continue
        r_sets = {s["set_index"]: s for s in rcase["sets"]}
        c_sets = {s["set_index"]: s for s in ccase["sets"]}
        if set(r_sets) != set(c_sets):
            structure_mismatches.append({"case": cid, "kind": "set_index",
                                         "ref": sorted(r_sets), "candidate": sorted(c_sets)})
        for si, rs in r_sets.items():
            cs = c_sets.get(si)
            if cs is None:
                missing_sets.append({"case": cid, "set": si})
                continue
            sets_compared += 1
            for key in ("tokens", "state_len", "q_lens", "slots"):
                if rs.get(key) != cs.get(key):
                    structure_mismatches.append({"case": cid, "set": si, "kind": key})
            r_sr = {s["slot_index"]: s for s in rs.get("slot_records", [])}
            c_sr = {s["slot_index"]: s for s in cs.get("slot_records", [])}
            if len(r_sr) != len(c_sr):
                structure_mismatches.append({"case": cid, "set": si, "kind": "slot_count",
                                             "ref": len(r_sr), "candidate": len(c_sr)})
            for sj, rslot in r_sr.items():
                cslot = c_sr.get(sj)
                if cslot is None:
                    continue
                for key in ("position", "question_index", "kind", "groups", "candidate_ids"):
                    if rslot.get(key) != cslot.get(key):
                        structure_mismatches.append({"case": cid, "set": si, "slot": sj,
                                                     "kind": f"slot.{key}"})
                        break
                a = np.asarray(rslot["candidate_logits"], dtype=np.float64)
                b = np.asarray(cslot["candidate_logits"], dtype=np.float64)
                if a.shape != b.shape:
                    structure_mismatches.append({"case": cid, "set": si, "slot": sj,
                                                 "kind": "candidate_shape",
                                                 "ref": list(a.shape), "candidate": list(b.shape)})
                    continue
                slots_compared += 1
                du = np.abs(b - a)
                dc = np.abs((b - b.max()) - (a - a.max()))
                entries += int(a.size)
                cand_uncentered.extend(float(x) for x in du)
                cand_centered.extend(float(x) for x in dc)
                slot_max_uncentered.append(float(du.max()))
                slot_max_centered.append(float(dc.max()))

            r_rel = rs.get("full_logits_file")
            c_rel = cs.get("full_logits_file")
            if r_rel and c_rel:
                rp = ref_path.parent / r_rel
                cp = cand_path.parent / c_rel
                if rp.is_file() and cp.is_file():
                    ra = np.load(rp)
                    ca = np.load(cp)
                    if ra.shape != ca.shape:
                        structure_mismatches.append({"case": cid, "set": si,
                                                     "kind": "full_logits_shape",
                                                     "ref": list(ra.shape),
                                                     "candidate": list(ca.shape)})
                    else:
                        # Stream the full-vocab delta statistics: one set at a
                        # time (no giant Python list over all slots*vocab).
                        full_sets_compared += 1
                        d = np.abs(ra.astype(np.float64) - ca.astype(np.float64))
                        full_max = max(full_max, float(d.max()))
                        full_sum += float(d.sum())
                        full_count += int(d.size)
                        full_slot_max.extend(float(x) for x in d.max(axis=1))
                        if args.fail_on_argmax:
                            r_arg = np.argmax(ra, axis=1)
                            c_arg = np.argmax(ca, axis=1)
                            bad_rows = np.nonzero(r_arg != c_arg)[0]
                            argmax_mismatch_count += int(bad_rows.size)
                            slots_list = rs.get("slots", [])
                            for row_idx in bad_rows:
                                if len(argmax_mismatches) >= 100:
                                    break
                                row_i = int(row_idx)
                                argmax_mismatches.append({
                                    "case": cid,
                                    "set": si,
                                    "slot_position": (slots_list[row_i]
                                                      if row_i < len(slots_list) else row_i),
                                    "ref": int(r_arg[row_i]),
                                    "candidate": int(c_arg[row_i]),
                                })
            for qname in sorted(set(rs.get("answers", {})) & set(cs.get("answers", {}))):
                answers_total += 1
                r_ans = discrete_answer(rs["answers"][qname])
                c_ans = discrete_answer(cs["answers"][qname])
                agree = r_ans == c_ans
                answers_agree += int(agree)
                if not agree:
                    answer_mismatch_count += 1
                    if len(answer_mismatches) < 100:
                        answer_mismatches.append({
                            "case": cid,
                            "set": si,
                            "question": qname,
                            "reference": r_ans,
                            "candidate": c_ans,
                        })

    report = {
        "schema": "tintero.systemone.d1.parity-report.v1",
        "reference_engine": ref.get("engine"),
        "candidate_engine": cand.get("engine"),
        "sets_compared": sets_compared,
        "slots_compared": slots_compared,
        "structure_mismatch_count": len(structure_mismatches),
        "structure_mismatches": structure_mismatches[:100],
        "missing_sets": missing_sets,
        "full_vocab_sets_compared": full_sets_compared,
        "full_vocab_abs_delta": {
            "n": full_count,
            "max": full_max if full_count else None,
            "mean": (full_sum / full_count) if full_count else None,
        },
        "full_vocab_slot_max_abs_delta": pct(full_slot_max),
        "candidate_logits_abs_delta": pct(cand_uncentered),
        "candidate_logits_slot_max_abs_delta": pct(slot_max_uncentered),
        "candidate_logits_centered_abs_delta": pct(cand_centered),
        "candidate_logits_centered_slot_max_abs_delta": pct(slot_max_centered),
        "answer_agreement": {
            "total": answers_total,
            "agree": answers_agree,
            "rate": answers_agree / answers_total if answers_total else None,
        },
    }
    if args.fail_on_argmax:
        report["full_vocab_argmax"] = {
            "mismatch_count": argmax_mismatch_count,
            "mismatches": argmax_mismatches,
        }
    if args.fail_on_answer:
        report["answer_mismatches"] = {
            "mismatch_count": answer_mismatch_count,
            "mismatches": answer_mismatches,
        }
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, ensure_ascii=False, indent=1))
    print(f"reference: {report['reference_engine']}  candidate: {report['candidate_engine']}")
    print(f"sets={sets_compared} slots={slots_compared} entries={entries} "
          f"structure_mismatches={len(structure_mismatches)}")
    print("full-vocab |d|:", report["full_vocab_abs_delta"],
          "slot-max:", {k: report["full_vocab_slot_max_abs_delta"].get(k)
                        for k in ("p95", "max")})
    print("candidate |d|:", {k: report["candidate_logits_abs_delta"].get(k)
                             for k in ("p95", "max", "mean")})
    print("candidate centered |d|:", {k: report["candidate_logits_centered_abs_delta"].get(k)
                                      for k in ("p95", "max", "mean")})
    print("answers:", report["answer_agreement"])
    if args.fail_on_argmax:
        print("full-vocab argmax mismatches:", argmax_mismatch_count)
    if args.fail_on_answer:
        print("discrete answer mismatches:", answer_mismatch_count)
    failures = []
    if structure_mismatches:
        failures.append(f"structure mismatches: {len(structure_mismatches)}")
    if args.max_abs is not None:
        if full_count == 0:
            failures.append("no full-vocab logits compared for --max-abs")
        elif full_max > args.max_abs:
            failures.append(f"full-vocab max abs delta {full_max:.6g} > {args.max_abs:.6g}")
    if args.fail_on_argmax and argmax_mismatch_count:
        failures.append(f"argmax mismatches: {argmax_mismatch_count}")
    if args.fail_on_answer and answer_mismatch_count:
        failures.append(f"answer mismatches: {answer_mismatch_count}")
    if failures:
        print("FAIL: " + "; ".join(failures), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
