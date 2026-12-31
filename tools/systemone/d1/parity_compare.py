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
    missing_full_logits = []
    full_non_finite_count = 0
    candidate_non_finite_count = 0
    answer_key_missing_count = 0
    answer_key_extra_count = 0
    answer_key_mismatches = []
    require_full_logits = bool(args.fail_on_argmax or args.max_abs is not None)

    def index_records(records, key, side, **location):
        indexed = {}
        for record in records:
            index = record[key]
            if index in indexed:
                structure_mismatches.append({
                    **location, "kind": f"duplicate_{key}", "side": side, key: index,
                })
                continue
            indexed[index] = record
        return indexed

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
        r_sets = index_records(rcase["sets"], "set_index", "reference", case=cid)
        c_sets = index_records(ccase["sets"], "set_index", "candidate", case=cid)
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
            r_sr = index_records(rs.get("slot_records", []), "slot_index", "reference", case=cid, set=si)
            c_sr = index_records(cs.get("slot_records", []), "slot_index", "candidate", case=cid, set=si)
            if r_sr.keys() != c_sr.keys():
                structure_mismatches.append({"case": cid, "set": si, "kind": "slot_index",
                                             "ref": sorted(r_sr), "candidate": sorted(c_sr)})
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
                entry_count = int(a.size)
                ab_good = np.isfinite(a) & np.isfinite(b)
                with np.errstate(invalid="ignore", over="ignore"):
                    du_full = np.abs(b - a)
                a_fin = a[ab_good]
                b_fin = b[ab_good]
                if a_fin.size:
                    a_shift = float(np.max(a)) if np.isfinite(a).all() else float(np.max(a_fin))
                    b_shift = float(np.max(b)) if np.isfinite(b).all() else float(np.max(b_fin))
                    with np.errstate(invalid="ignore", over="ignore"):
                        dc_fin = np.abs((b_fin - b_shift) - (a_fin - a_shift))
                    good_fin = np.isfinite(du_full[ab_good]) & np.isfinite(dc_fin)
                    du_vals = du_full[ab_good][good_fin]
                    dc_vals = dc_fin[good_fin]
                else:
                    du_vals = np.empty(0)
                    dc_vals = np.empty(0)
                good_count = int(du_vals.size)
                bad_count = entry_count - good_count
                if bad_count:
                    candidate_non_finite_count += bad_count
                entries += entry_count
                if good_count:
                    cand_uncentered.extend(float(x) for x in du_vals)
                    cand_centered.extend(float(x) for x in dc_vals)
                    slot_max_uncentered.append(float(np.max(du_vals)))
                    slot_max_centered.append(float(np.max(dc_vals)))

            r_rel = rs.get("full_logits_file")
            c_rel = cs.get("full_logits_file")
            rp = ref_path.parent / r_rel if r_rel else None
            cp = cand_path.parent / c_rel if c_rel else None
            r_exists = bool(rp is not None and rp.is_file())
            c_exists = bool(cp is not None and cp.is_file())
            if require_full_logits and (not r_exists or not c_exists):
                reasons = []
                if not r_rel:
                    reasons.append("reference full_logits_file absent")
                elif not r_exists:
                    reasons.append("reference full-logits array file missing")
                if not c_rel:
                    reasons.append("candidate full_logits_file absent")
                elif not c_exists:
                    reasons.append("candidate full-logits array file missing")
                missing_full_logits.append({"case": cid, "set": si, "reasons": reasons})
            if r_exists and c_exists:
                ra = np.load(rp)
                ca = np.load(cp)
                if (ra.shape != ca.shape or ra.ndim != 2 or not ra.size
                        or ra.shape[0] != len(rs["slots"])):
                    structure_mismatches.append({"case": cid, "set": si,
                                                 "kind": "full_logits_shape",
                                                 "expected_rows": len(rs["slots"]),
                                                 "ref": list(ra.shape),
                                                 "candidate": list(ca.shape)})
                else:
                    # Stream the full-vocab delta statistics: one set at a
                    # time (no giant Python list over all slots*vocab).
                    full_sets_compared += 1
                    ra64 = ra.astype(np.float64)
                    ca64 = ca.astype(np.float64)
                    bad = ~np.isfinite(ra64) | ~np.isfinite(ca64)
                    with np.errstate(invalid="ignore", over="ignore"):
                        d = np.abs(ra64 - ca64)
                    bad |= ~np.isfinite(d)
                    bad_entries = int(bad.sum())
                    if bad_entries:
                        full_non_finite_count += bad_entries
                    good = ~bad
                    if good.any():
                        d_good = d[good]
                        full_max = max(full_max, float(d_good.max()))
                        full_sum += float(d_good.sum())
                        full_count += int(d_good.size)
                        row_max = np.where(good, d, -np.inf).max(axis=1)
                        full_slot_max.extend(float(x) for x in row_max[np.isfinite(row_max)])
                    if args.fail_on_argmax:
                        r_arg = np.argmax(ra64, axis=1)
                        c_arg = np.argmax(ca64, axis=1)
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
            r_answers = rs.get("answers", {})
            c_answers = cs.get("answers", {})
            if args.fail_on_answer:
                r_keys = set(r_answers)
                c_keys = set(c_answers)
                missing_keys = sorted(r_keys - c_keys)
                extra_keys = sorted(c_keys - r_keys)
                if missing_keys or extra_keys:
                    answer_key_missing_count += len(missing_keys)
                    answer_key_extra_count += len(extra_keys)
                    if len(answer_key_mismatches) < 100:
                        answer_key_mismatches.append({
                            "case": cid,
                            "set": si,
                            "missing_in_candidate": missing_keys,
                            "extra_in_candidate": extra_keys,
                        })
            for qname in sorted(set(r_answers) & set(c_answers)):
                answers_total += 1
                r_ans = discrete_answer(r_answers[qname])
                c_ans = discrete_answer(c_answers[qname])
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
        "missing_full_logits_count": len(missing_full_logits),
        "missing_full_logits": missing_full_logits[:100],
        "full_vocab_sets_compared": full_sets_compared,
        "full_vocab_abs_delta": {
            "n": full_count,
            "max": full_max if full_count else None,
            "mean": (full_sum / full_count) if full_count else None,
            "non_finite_count": full_non_finite_count,
        },
        "non_finite": {
            "full_vocab_count": full_non_finite_count,
            "candidate_logits_count": candidate_non_finite_count,
            "total_count": full_non_finite_count + candidate_non_finite_count,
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
        report["answer_key_mismatches"] = {
            "missing_count": answer_key_missing_count,
            "extra_count": answer_key_extra_count,
            "mismatches": answer_key_mismatches,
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
    if require_full_logits:
        print(f"missing full-vocab logits sets: {len(missing_full_logits)}")
    non_finite_total = full_non_finite_count + candidate_non_finite_count
    print(f"non-finite entries: {non_finite_total} "
          f"(full-vocab={full_non_finite_count}, candidate={candidate_non_finite_count})")
    if args.fail_on_argmax:
        print("full-vocab argmax mismatches:", argmax_mismatch_count)
    if args.fail_on_answer:
        print("discrete answer mismatches:", answer_mismatch_count,
              f"key mismatches: missing={answer_key_missing_count}, "
              f"extra={answer_key_extra_count}")
    failures = []
    if structure_mismatches:
        failures.append(f"structure mismatches: {len(structure_mismatches)}")
    if require_full_logits and missing_full_logits:
        failures.append(f"missing full-vocab logits for {len(missing_full_logits)} set(s)")
    if non_finite_total and (args.max_abs is not None or args.fail_on_argmax):
        failures.append(f"non-finite logits/deltas: {non_finite_total} entries "
                        f"(full-vocab={full_non_finite_count}, "
                        f"candidate={candidate_non_finite_count})")
    if args.max_abs is not None:
        if full_count == 0:
            failures.append("no full-vocab logits compared for --max-abs")
        elif full_max > args.max_abs:
            failures.append(f"full-vocab max abs delta {full_max:.6g} > {args.max_abs:.6g}")
    if args.fail_on_argmax and not full_count:
        failures.append("no full-vocab logits compared for --fail-on-argmax")
    if args.fail_on_argmax and argmax_mismatch_count:
        failures.append(f"argmax mismatches: {argmax_mismatch_count}")
    if args.fail_on_answer and answer_mismatch_count:
        failures.append(f"answer mismatches: {answer_mismatch_count}")
    if args.fail_on_answer and (answer_key_missing_count or answer_key_extra_count):
        failures.append(f"answer key mismatches: missing {answer_key_missing_count}, "
                        f"extra {answer_key_extra_count}")
    if failures:
        print("FAIL: " + "; ".join(failures), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
