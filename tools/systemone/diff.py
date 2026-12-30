#!/usr/bin/env python3
"""Compare two oracle result JSONL files produced by tools/systemone/ref_decider.py.

Strict comparison by default (no silent drops):
  * missing/mismatched cases, questions, options, row logit lengths or scoring-row counts
    are hard errors listing every error and exiting 2;
  * duplicate `case_index`, malformed JSON, non-finite JSON constants, missing `case_index`,
    malformed index entries and non-finite/negative/non-normalised probabilities are hard
    input/validation errors (exit 2, no traceback);
  * identity checks require identical per-case `index`, `question_types`, and per-row `ids`,
    `slots`, `nopts`, `types`, `candidate_ids`;
  * provenance requires equal `model_sha256` and `config_sha256` unless
    `--allow-cross-model` is passed (report-only; rejected with `--gate`); under `--gate`,
    a native test model sha differing from the oracle sha is accepted only when the ordered
    (native, oracle) pair is pinned in `dequant-oracles.json` (canonical mapping sha pinned
    in `diff.py`; `--dequant-oracles-file` selects the file; report prints the mapping);
  * distributions are bound to the logits: every test (and reference) question's p is
    recomputed from its own row logits with the reference config temperatures and
    decider-ai's `combine_isolated` for isolated levels; mismatch > 1e-6 is exit 2;
  * each record's `dists` keys exactly cover its indexed questions;
  * served answers are bound under `--gate` (validation error without `--gate`):
    answer `type` matches `question_types[qid]` (with the `bool` alias normalised to
    `noul`) before dispatch, served pick equals lowest-index argmax of the recomputed p,
    choice names map through the reference option order, served probability values match
    recomputed p within format_answer's 4-dp rounding, and score answers carry a finite
    `score` matching the distribution expectation within format_answer's 2-dp rounding;
  * fatal validation errors skip shape and binding checks for that case; unexpected
    exceptions exit 2 with a one-line error (`--debug` adds traceback);
  * binding temperatures use `TT.slot_temperatures(TT.for_items(T, m, items), items)`
    (`temperature_by_options` and schema-first settings honoured);
  `--allow-partial` downgrades missing/mismatched structure to counted misses and is
  report-only; rejected with `--gate`.

Metrics per question type (choice / score / noul) and overall:
  (a) tie-aware agreement: served test pick in reference top set; reference torch BF16 eps
      = 1 BF16 ulp at p_max, float32/GGUF eps = 0;
  (b) margin buckets on raw reference logits (top1-top2 of option logits; isolated score
      uses top1-top2 of per-level (l_yes-l_no) decision logits);
  (c) centered row-max |Δlogit| p50/p95/max, and noul |Δ(l_yes-l_no)|;
  (d) Δp per QUESTION (max over options), mean/p99/max;
  (e) KL(ref||test) mean, median, max;
  (f) noul Δp at T=0.05, T=1.0, T=3.185;
  (g) isolated score per-level |Δlevel_fit|.

`--gate` requires an explicit `--profile` and evaluates the pinned, schema-validated
versioned profile from `tests/fixtures/systemone/gate-profiles.json`
(`design-v1` reference-only, `calibrated-v2` acceptance profile, `calibrated-v3` REJECTED
candidate kept pinned only for reproducibility; using it prints a warning), prints profile
name + sha256 and a PASS/FAIL table with n/counts, and exits 1 on any FAIL. A profile name
whose canonical sha differs from the hard-coded pin exits 2. Under `--gate`, pinned
dequant-oracle model-sha mappings are loaded from `dequant-oracles.json` (canonical file sha
pinned) and only pinned (native, oracle) pairs bypass the model-sha equality check.
`--gate` refuses `--allow-partial` and `--allow-cross-model` (exit 2). Binding errors under
`--gate` compute Δp metrics from the recomputed test dists.
Percentiles use numpy.percentile(..., method="linear").
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np

TYPE_ORDER = ["choice", "score", "noul"]
BUCKETS = [(">=0.2", 0.2, float("inf")), ("[0.05,0.2)", 0.05, 0.2), ("<0.05", -float("inf"), 0.05)]
NOUL_TEMPS = [0.05, 1.0, 3.185]
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PROFILES = ROOT / "tests" / "fixtures" / "systemone" / "gate-profiles.json"
DEFAULT_DEQUANT_ORACLES = ROOT / "tests" / "fixtures" / "systemone" / "dequant-oracles.json"
PINNED_DEQUANT_ORACLES_SHA256 = "e61055c8651d6efc48b0c605672237707870cd778ce2e7718d50e912acc59b1c"
PINNED_PROFILE_SHAS = {
    "design-v1": "3fed57c88d94c2d0f21b3eba679b5ca99b4a4c3c3bb228f690b105e9c6b223b3",
    "calibrated-v2": "8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6",
    "calibrated-v3": "a09958a5a41d2145f07c16cbc1f5515767621c40aea657feebc632fa55f65777",
}


class DiffInputError(Exception):
    pass


def _reject_constant(x):
    raise ValueError(f"non-finite JSON constant {x}")


def load_results(path: str):
    out = {}
    line_of = {}
    backends = set()
    try:
        f = open(path, encoding="utf-8")
    except OSError as e:
        raise DiffInputError(f"{path}: cannot open: {e}") from None
    with f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line, parse_constant=_reject_constant)
            except Exception as e:
                raise DiffInputError(f"{path}:{lineno}: malformed JSON: {e}") from None
            if not isinstance(rec, dict):
                raise DiffInputError(f"{path}:{lineno}: record is not a JSON object")
            if "case_index" not in rec:
                raise DiffInputError(f"{path}:{lineno}: missing case_index")
            ci_raw = rec["case_index"]
            if isinstance(ci_raw, bool) or not isinstance(ci_raw, int):
                raise DiffInputError(f"{path}:{lineno}: bad case_index {ci_raw!r}")
            if ci_raw in out:
                raise DiffInputError(
                    f"{path}:{lineno}: duplicate case_index {ci_raw} (previous at line {line_of[ci_raw]})")
            out[ci_raw] = rec
            line_of[ci_raw] = lineno
            if rec.get("backend"):
                backends.add(str(rec["backend"]))
    label = next(iter(backends)) if len(backends) == 1 else Path(path).stem
    return out, label


def kl_div(ref: np.ndarray, test: np.ndarray) -> float:
    mask = ref > 0
    if not np.any(mask):
        return 0.0
    r = ref[mask].astype(np.float64)
    t = np.clip(test[mask].astype(np.float64), 1e-12, None)
    val = float(np.sum(r * np.log(r / t)))
    return max(0.0, val)


def pct(vals, q):
    if len(vals) == 0:
        return None
    return float(np.percentile(np.asarray(vals, dtype=np.float64), q, method="linear"))


def bf16_ulp(x: float) -> float:
    if x <= 0 or not math.isfinite(x):
        return 0.0
    _m, e = math.frexp(x)
    return 2.0 ** (e - 8)


def _ref_is_torch(ref: dict) -> bool:
    for rec in ref.values():
        if str(rec.get("backend", "")).lower().startswith("torch"):
            return True
        if "hf_dir" in (rec.get("source") or {}):
            return True
    return False


def flatten_raw(rec: dict):
    flat_logits, flat_nopts, flat_types = [], [], []
    rows = rec.get("rows")
    if not isinstance(rows, list):
        return None, None, None
    for row in rows:
        if not isinstance(row, dict):
            return None, None, None
        logits = row.get("logits", [])
        nopts = row.get("nopts", [])
        types = row.get("types", [])
        slots = row.get("slots", [])
        if not isinstance(logits, list) or not isinstance(nopts, list) or not isinstance(slots, list):
            return None, None, None
        for k in range(len(slots)):
            if k >= len(logits) or k >= len(nopts):
                return None, None, None
            flat_logits.append(np.asarray(logits[k], dtype=np.float64))
            flat_nopts.append(int(nopts[k]))
            flat_types.append(types[k] if isinstance(types, list) and k < len(types) else None)
    return flat_logits, flat_nopts, flat_types


def expected_question_len(rec: dict, qid: str):
    _fl, flat_nopts, _ft = flatten_raw(rec)
    if flat_nopts is None:
        return None
    index = rec.get("index")
    if not isinstance(index, list):
        return None
    for entry in index:
        if not isinstance(entry, list) or len(entry) != 4:
            continue
        q, kind, s, n = entry
        if str(q) != str(qid):
            continue
        if kind == "iso":
            return int(n)
        if isinstance(s, int) and 0 <= s < len(flat_nopts):
            return flat_nopts[s]
        return None
    return None


def question_raw(rec_flat, qid, kind, s, n):
    flat_logits, _nopts, _types = rec_flat
    if flat_logits is None:
        return None, None
    if kind == "iso":
        if s + n > len(flat_logits):
            return None, None
        vals = []
        for j in range(n):
            lg = flat_logits[s + j]
            if len(lg) < 2:
                return None, None
            vals.append(float(lg[1] - lg[0]))
        return np.asarray(vals, dtype=np.float64), "iso_levels"
    if s >= len(flat_logits):
        return None, None
    lg = flat_logits[s]
    if len(lg) < 2:
        return None, None
    return lg, "list"


def top_margin(vals: np.ndarray) -> float:
    if vals is None or len(vals) < 2:
        return 0.0
    q = np.sort(vals)[::-1]
    return float(q[0] - q[1])


def sigmoid_yes(lg: np.ndarray, T: float) -> float:
    z = np.asarray(lg, dtype=np.float64) / float(T)
    z = z - np.max(z)
    e = np.exp(z)
    return float(e[1] / e.sum())


def _softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def recompute_distributions(rec: dict, cfg: dict):
    """Recompute per-question p from the record's row logits with reference assembly rules."""
    import torch
    from decider import temperature as TT
    from decider.systemone import combine_isolated
    (T, m), (T_schema, m_schema) = TT.from_config(cfg or {})
    if bool(cfg.get("schema_first")) or (cfg.get("layout") == "schema_first") or (cfg.get("system_one_layout") == "schema_first"):
        T, m = T_schema, m_schema
    flat_logits, flat_nopts, flat_types = flatten_raw(rec)
    if flat_logits is None:
        return None, "cannot flatten rows/logits"
    rows = rec.get("rows")
    if not isinstance(rows, list):
        return None, "rows missing or not a list"
    items = []
    for row in rows:
        if not isinstance(row, dict):
            return None, "row not object"
        slots, nopts, types = row.get("slots"), row.get("nopts"), row.get("types")
        if not isinstance(slots, list) or not isinstance(nopts, list):
            return None, "row missing slots/nopts lists"
        items.append({"slots": slots, "nopts": nopts, "types": types if isinstance(types, list) else None})
    try:
        slot_temps = TT.slot_temperatures(TT.for_items(T, m, items), items)
    except Exception as e:
        return None, f"cannot resolve temperatures: {e}"
    qtypes = rec.get("question_types") if isinstance(rec.get("question_types"), dict) else {}
    index = rec.get("index")
    if not isinstance(index, list):
        return None, "index missing or not a list"

    def temp_at(slot: int) -> float:
        if isinstance(slot_temps, (list, tuple)):
            return float(slot_temps[slot])
        return float(slot_temps)

    def p_torch(lg: np.ndarray, temp: float):
        t = torch.tensor(np.asarray(lg, dtype=np.float32)[None, :], dtype=torch.float32)
        return TT.scaled_softmax(t, float(temp))[0].tolist()

    out = {}
    for entry in index:
        if not isinstance(entry, list) or len(entry) != 4:
            return None, f"malformed index entry {entry!r}"
        qid, kind, s, n = entry
        if not isinstance(s, int) or not isinstance(n, int):
            return None, f"malformed index entry {entry!r}"
        typ = qtypes.get(str(qid))
        if typ is None and 0 <= s < len(flat_types):
            typ = flat_types[s]
        typ = typ or "choice"
        if typ == "bool":
            typ = "noul"
        if kind == "iso":
            if s < 0 or s + n > len(flat_logits):
                return None, f"index entry {entry!r} out of scoring rows/slots"
            fits = []
            for j in range(n):
                p = p_torch(flat_logits[s + j], temp_at(s + j))
                if len(p) < 2:
                    return None, f"isolated row {s + j} has fewer than 2 logits"
                fits.append(float(p[1]))
            p, _mass = combine_isolated(fits)
            out[str(qid)] = np.asarray(p, dtype=np.float64)
        else:
            if s < 0 or s >= len(flat_logits):
                return None, f"index entry {entry!r} out of scoring rows/slots"
            p = p_torch(flat_logits[s], temp_at(s))
            out[str(qid)] = np.asarray(p, dtype=np.float64)
    return out, None


def _answer_entry(rec: dict, qid: str):
    answers = rec.get("answers")
    if not isinstance(answers, dict):
        return None
    ans = answers.get(qid)
    if not isinstance(ans, dict) and isinstance(answers.get("decide_gguf"), list):
        # literal decide_gguf.py backend stores its choice list under "decide_gguf"
        order = [str(e[0]) for e in rec.get("index", []) if isinstance(e, list) and len(e) == 4]
        if not order and isinstance(rec.get("question_types"), dict):
            order = list((rec.get("question_types") or {}).keys())
        if str(qid) in order:
            k = order.index(str(qid))
            if k < len(answers["decide_gguf"]):
                ans = answers["decide_gguf"][k]
    return ans if isinstance(ans, dict) else None


def choice_option_order(rec: dict, qid: str):
    """Option-name order from a choice answer's probabilities dict (reference order)."""
    ans = _answer_entry(rec, qid)
    if not isinstance(ans, dict):
        return None
    typ = ans.get("type")
    if typ != "choice" and not (typ is None and "choice" in ans and ("probs" in ans or "probabilities" in ans)):
        return None
    probs = ans.get("probabilities") if ans.get("probabilities") is not None else ans.get("probs")
    return list(probs.keys()) if isinstance(probs, dict) else None


def _normalise_qtype(typ):
    return "noul" if typ == "bool" else typ


def _answer_type(ans: dict):
    typ = ans.get("type")
    if typ is None and "choice" in ans and ("probs" in ans or "probabilities" in ans):
        typ = "choice"
    return _normalise_qtype(typ)


def served_pick(rec: dict, qid: str, option_order=None, expected_type=None):
    """The decision actually served in `answers`: -> (option/level index or None, reason)."""
    ans = _answer_entry(rec, qid)
    if not isinstance(ans, dict):
        return None, "answer missing or not object"
    typ = _answer_type(ans)
    if expected_type is not None:
        exp = _normalise_qtype(expected_type)
        if typ != exp:
            return None, f"answer type {typ!r} != question type {exp!r}"
    if typ == "choice":
        probs = ans.get("probabilities") if ans.get("probabilities") is not None else ans.get("probs")
        choice = ans.get("choice")
        if not isinstance(probs, dict) or not isinstance(choice, str) or choice not in probs:
            return None, "invalid choice answer"
        if option_order is not None:
            if choice not in option_order:
                return None, f"choice {choice!r} not in reference option order"
            return option_order.index(choice), None
        return list(probs.keys()).index(choice), None
    if typ == "noul":
        v = ans.get("noul")
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)):
            return None, "invalid noul answer"
        return (1 if float(v) > 0.5 else 0), None
    if typ == "score":
        probs = ans.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            return None, "invalid score answer"
        best_idx, best_val = None, None
        for k, v in probs.items():
            try:
                idx = int(k); fv = float(v)
            except Exception:
                return None, "invalid score answer"
            if not math.isfinite(fv):
                return None, "non-finite score answer"
            if best_idx is None or fv > best_val or (fv == best_val and idx < best_idx):
                best_val, best_idx = fv, idx
        return best_idx, None
    return None, f"unknown answer type {typ!r}"


def _finite(x):
    return (not isinstance(x, bool)) and isinstance(x, (int, float)) and math.isfinite(float(x))


def _within_rounding(served, recomputed, nd=4):
    if not _finite(served) or not _finite(recomputed):
        return False
    # Half a unit in the last printed digit, plus a 1e-6 margin for float32 recomputation
    # differences around a .00005 format_answer 4-dp rounding boundary.
    return abs(float(served) - float(recomputed)) <= 0.5 * (10.0 ** -nd) + 1e-6


def served_answer_binding_errors(ci, qid, rec, p_recomputed, ref_rec):
    """Binding details comparing `rec.answers[qid]` with recomputed p (in reference option order)."""
    ans = _answer_entry(rec, qid)
    if not isinstance(ans, dict):
        return [f"test case {ci} question {qid}: answers not bound to logits: missing/invalid answer"]
    p = np.asarray(p_recomputed, dtype=np.float64)
    if p.size == 0:
        return []
    argmax_p = int(np.argmax(p))
    qtypes = rec.get("question_types") if isinstance(rec.get("question_types"), dict) else {}
    expected_type = qtypes.get(str(qid))
    typ = _answer_type(ans)
    if expected_type is not None and typ != _normalise_qtype(expected_type):
        return [f"test case {ci} question {qid}: served answers not bound to logits: "
                f"answer type {typ!r} != question type {_normalise_qtype(expected_type)!r}"]
    details = []
    if typ == "choice":
        ref_order = choice_option_order(ref_rec, qid)
        test_probs = ans.get("probabilities") if ans.get("probabilities") is not None else ans.get("probs")
        if not isinstance(test_probs, dict):
            details.append("invalid choice probabilities")
        elif ref_order is None:
            details.append("reference choice option order unavailable")
        else:
            if len(ref_order) != len(p):
                details.append(f"reference option count {len(ref_order)} != recomputed p length {len(p)}")
            for i, name in enumerate(ref_order):
                if name not in test_probs:
                    details.append(f"missing served probability for option {name!r}")
                    continue
                if i < len(p) and not _within_rounding(test_probs[name], p[i], 4):
                    details.append(
                        f"choice probability for option {name!r}={test_probs[name]!r} != "
                        f"recomputed {float(p[i]):.8g} within format_answer 4-dp rounding")
            extra = set(test_probs) - set(ref_order)
            if extra:
                details.append(f"extra served choice probability keys {sorted(extra)!r}")
        pick, why = served_pick(rec, qid, option_order=ref_order, expected_type=expected_type)
        if pick is None:
            details.append(f"invalid served choice answer: {why}")
        elif pick != argmax_p:
            details.append(f"served pick index {pick} != lowest-index argmax {argmax_p}")
    elif typ == "noul":
        v = ans.get("noul")
        if not _finite(v):
            details.append("invalid noul value")
        else:
            if len(p) < 2 or not _within_rounding(v, p[1], 4):
                details.append(
                    f"noul value {v!r} != recomputed p_yes {float(p[1]) if len(p) > 1 else float('nan'):.8g} "
                    "within format_answer 4-dp rounding")
            pick = 1 if float(v) > 0.5 else 0
            if pick != argmax_p:
                details.append(f"served noul pick {pick} != lowest-index argmax {argmax_p}")
    elif typ == "score":
        probs = ans.get("probabilities")
        if not isinstance(probs, dict) or not probs:
            details.append("invalid score probabilities")
        else:
            expected_keys = {str(i) for i in range(len(p))}
            if set(probs) != expected_keys:
                details.append(f"score probability keys {sorted(probs)} != expected {sorted(expected_keys)}")
            for i in range(len(p)):
                key = str(i)
                if key in probs and not _within_rounding(probs[key], p[i], 4):
                    details.append(
                        f"score probability for level {i}={probs[key]!r} != recomputed {float(p[i]):.8g} "
                        "within format_answer 4-dp rounding")
        expected_score = float(sum(i * float(p[i]) for i in range(len(p))))
        score = ans.get("score")
        if not _finite(score):
            details.append("invalid or missing score value")
        elif not _within_rounding(score, expected_score, 2):
            details.append(
                f"score {score!r} != recomputed expectation {expected_score:.8g} "
                "within format_answer 2-dp rounding")
        pick, why = served_pick(rec, qid, expected_type=expected_type)
        if pick is None:
            details.append(f"invalid served score answer: {why}")
        elif pick != argmax_p:
            details.append(f"served score pick {pick} != lowest-index argmax {argmax_p}")
    else:
        details.append(f"unknown answer type {typ!r}")
    return [f"test case {ci} question {qid}: served answers not bound to logits: {d}" for d in details]


def validate_pair(ref: dict, test: dict, allow_cross_model: bool = False, dequant_pairs=None):
    """Return (errors, bad_cases, bad_qids, binding_errors, recomputed_test, binding_cases).
    Lists ALL errors; no exception escapes."""
    errors = []
    binding_errors = []
    bad_cases = set()
    bad_qids = set()
    recomputed_map = {}
    binding_cases = set()

    def bind_err(msg, ci=None):
        errors.append(msg)
        binding_errors.append(msg)
        if ci is not None:
            binding_cases.add(ci)

    if not ref:
        errors.append("reference has no records")
    if not test:
        errors.append("test has no records")

    shas = {"ref": set(), "test": set()}
    for role, data in (("ref", ref), ("test", test)):
        for ci in sorted(data):
            rec = data[ci]
            p = rec.get("provenance")
            if not isinstance(p, dict):
                errors.append(f"{role} case {ci}: missing provenance block")
                continue
            ms, cs = p.get("model_sha256"), p.get("config_sha256")
            if not ms:
                errors.append(f"{role} case {ci}: provenance.model_sha256 missing")
            if not cs:
                errors.append(f"{role} case {ci}: provenance.config_sha256 missing")
            if ms and cs:
                shas[role].add((ms, cs))
        if len(shas[role]) > 1:
            errors.append(f"{role}: multiple provenance (model/config sha) tuples: {sorted(shas[role])}")
    if not allow_cross_model and shas["ref"] and shas["test"]:
        pairs = set(dequant_pairs or ())
        for rm, rc in sorted(shas["ref"]):
            for tm, tc in sorted(shas["test"]):
                if rm != tm:
                    if (tm, rm) in pairs:
                        # Pinned native-quantized -> dequantized-oracle model mapping.
                        pass
                    else:
                        errors.append(f"model_sha256 mismatch without --allow-cross-model: ref={rm} test={tm}")
                if rc != tc:
                    errors.append(f"config_sha256 mismatch without --allow-cross-model: ref={rc} test={tc}")

    ref_only = sorted(set(ref) - set(test))
    test_only = sorted(set(test) - set(ref))
    for ci in ref_only:
        errors.append(f"missing case in test: {ci}")
    for ci in test_only:
        errors.append(f"extra case in test: {ci}")

    def validate_internal(role, ci, rec):
        errs = []
        if not isinstance(rec.get("config"), dict):
            errs.append(f"{role} case {ci}: config missing or not object")
        rows = rec.get("rows")
        if not isinstance(rows, list):
            return [f"{role} case {ci}: rows missing or not a list"], True
        total_slots = 0
        for j, row in enumerate(rows):
            if not isinstance(row, dict):
                errs.append(f"{role} case {ci} row {j}: row not object")
                continue
            missing = [k for k in ("ids", "slots", "nopts", "types", "candidate_ids", "logits") if k not in row]
            if missing:
                errs.append(f"{role} case {ci} row {j}: missing fields {missing}")
                continue
            slots, nopts, types = row.get("slots"), row.get("nopts"), row.get("types")
            cids, logits, ids = row.get("candidate_ids"), row.get("logits"), row.get("ids")
            if not all(isinstance(x, list) for x in (slots, nopts, types, cids, logits, ids)):
                errs.append(f"{role} case {ci} row {j}: non-list field among ids/slots/nopts/types/candidate_ids/logits")
                continue
            nslots = len(slots)
            for fname, val in (("nopts", nopts), ("types", types), ("candidate_ids", cids), ("logits", logits)):
                if len(val) != nslots:
                    errs.append(f"{role} case {ci} row {j}: {fname} length {len(val)} != slots {nslots}")
            for fname, vals in (("logits", logits), ("candidate_ids", cids)):
                if len(vals) == nslots:
                    for k in range(nslots):
                        if not isinstance(vals[k], list):
                            errs.append(f"{role} case {ci} row {j} slot {k}: {fname} item not list")
            if len(nopts) == nslots and len(cids) == nslots and len(logits) == nslots:
                for k in range(nslots):
                    n = nopts[k]
                    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
                        errs.append(f"{role} case {ci} row {j} slot {k}: invalid nopts {n!r}")
                        continue
                    if not isinstance(logits[k], list) or len(logits[k]) != n:
                        errs.append(f"{role} case {ci} row {j} slot {k}: logit length {len(logits[k]) if isinstance(logits[k], list) else 'n/a'} != nopts {n}")
                    else:
                        for x in logits[k]:
                            if not _finite(x):
                                errs.append(f"{role} case {ci} row {j} slot {k}: non-finite/ non-numeric logit {x!r}")
                                break
                    if not isinstance(cids[k], list) or len(cids[k]) != n:
                        errs.append(f"{role} case {ci} row {j} slot {k}: candidate_ids length {len(cids[k]) if isinstance(cids[k], list) else 'n/a'} != nopts {n}")
            total_slots += nslots
        index = rec.get("index")
        index_bad = False
        if not isinstance(index, list):
            errs.append(f"{role} case {ci}: index missing or not a list")
            index_bad = True
        else:
            qtypes = rec.get("question_types")
            if not isinstance(qtypes, dict):
                errs.append(f"{role} case {ci}: question_types missing or not object")
                qtypes = {}
                index_bad = True
            else:
                for qk, qv in qtypes.items():
                    if not isinstance(qk, str) or not isinstance(qv, str):
                        errs.append(f"{role} case {ci}: question_types must map strings to strings, got {qk!r}: {qv!r}")
                        index_bad = True
            seen = set()
            for entry in index:
                if not isinstance(entry, list) or len(entry) != 4:
                    errs.append(f"{role} case {ci}: malformed index entry {entry!r}")
                    index_bad = True
                    continue
                qid, kind, s, n = entry
                if isinstance(s, bool) or isinstance(n, bool) or not isinstance(s, int) or not isinstance(n, int) \
                        or s < 0 or n < 1 or s + n > total_slots:
                    errs.append(f"{role} case {ci}: index entry {entry!r} out of scoring rows/slots {total_slots}")
                    index_bad = True
                if str(qid) not in qtypes:
                    errs.append(f"{role} case {ci}: question_types missing index qid {qid!r}")
                if str(qid) in seen:
                    errs.append(f"{role} case {ci}: duplicate index qid {qid!r}")
                    index_bad = True
                seen.add(str(qid))
            for qid in qtypes:
                if qid not in seen:
                    errs.append(f"{role} case {ci}: index missing question_types qid {qid!r}")
                    index_bad = True
        dists = rec.get("dists")
        if not isinstance(dists, dict):
            errs.append(f"{role} case {ci}: dists missing or not object")
            index_bad = True
        else:
            for qid, d in dists.items():
                if not isinstance(d, dict):
                    errs.append(f"{role} case {ci} question {qid}: dists entry not object")
                    index_bad = True
                    continue
                p = d.get("p")
                if not isinstance(p, list) or not p:
                    errs.append(f"{role} case {ci} question {qid}: dists.p missing/empty")
                    index_bad = True
                    continue
                if any(not _finite(x) or float(x) < 0 for x in p):
                    errs.append(f"{role} case {ci} question {qid}: non-finite or negative probability in dists.p")
                    index_bad = True
                    continue
                ssum = sum(float(x) for x in p)
                if abs(ssum - 1.0) > 1e-6:
                    errs.append(f"{role} case {ci} question {qid}: dists.p sum {ssum:.9f} != 1 +- 1e-6")
                    index_bad = True
            if isinstance(index, list):
                indexed = {str(entry[0]) for entry in index
                           if isinstance(entry, list) and len(entry) == 4}
                for qid in sorted(indexed - set(dists)):
                    errs.append(f"{role} case {ci}: dists missing indexed question {qid!r}")
                for qid in sorted(set(dists) - indexed):
                    errs.append(f"{role} case {ci}: dists extra question {qid!r} not in index")
        fatal = (index_bad
                 or any(("row" in e or "rows missing" in e or "config missing" in e or "question_types missing" in e)
                        for e in errs))
        return errs, fatal

    for ci in sorted(set(ref) & set(test)):
        r, t = ref[ci], test[ci]
        r_int, r_fatal = validate_internal("ref", ci, r)
        t_int, t_fatal = validate_internal("test", ci, t)
        for e in r_int:
            errors.append(e)
        for e in t_int:
            errors.append(e)
        if r_fatal or t_fatal:
            # Fatal validation errors make shape/comparison/binding checks unsafe: skip them.
            bad_cases.add(ci)
            continue
        case_bad = False
        if r.get("index") != t.get("index"):
            errors.append(f"case {ci}: index differs: ref={r.get('index')} test={t.get('index')}")
            case_bad = True
        if r.get("question_types") != t.get("question_types"):
            errors.append(f"case {ci}: question_types differs: ref={r.get('question_types')} test={t.get('question_types')}")
            case_bad = True
        rr, tr = r.get("rows") if isinstance(r.get("rows"), list) else [], t.get("rows") if isinstance(t.get("rows"), list) else []
        if len(rr) != len(tr):
            errors.append(f"case {ci}: scoring row count differs: ref={len(rr)} test={len(tr)}")
            case_bad = True
        for j in range(min(len(rr), len(tr))):
            if not isinstance(rr[j], dict) or not isinstance(tr[j], dict):
                case_bad = True
                continue
            for fld in ("ids", "slots", "nopts", "types", "candidate_ids"):
                if rr[j].get(fld) != tr[j].get(fld):
                    errors.append(f"case {ci} row {j}: {fld} differs")
                    case_bad = True
            rlog, tlog = rr[j].get("logits") or [], tr[j].get("logits") or []
            if len(rlog) != len(tlog):
                errors.append(f"case {ci} row {j}: scoring slot count differs: ref={len(rlog)} test={len(tlog)}")
                case_bad = True
            for k in range(min(len(rlog), len(tlog))):
                if not isinstance(rlog[k], list) or not isinstance(tlog[k], list) or len(rlog[k]) != len(tlog[k]):
                    llr = len(rlog[k]) if isinstance(rlog[k], list) else "n/a"
                    llt = len(tlog[k]) if isinstance(tlog[k], list) else "n/a"
                    errors.append(f"case {ci} row {j} slot {k}: logit length differs: ref={llr} test={llt}")
                    case_bad = True
        rd = r.get("dists") if isinstance(r.get("dists"), dict) else {}
        td = t.get("dists") if isinstance(t.get("dists"), dict) else {}
        for qid in sorted(set(rd) - set(td)):
            errors.append(f"case {ci}: missing question in test: {qid}")
        for qid in sorted(set(td) - set(rd)):
            errors.append(f"case {ci}: extra question in test: {qid}")
        for qid in sorted(set(rd) & set(td)):
            rp, tp = rd[qid].get("p"), td[qid].get("p")
            if not isinstance(rp, list) or not isinstance(tp, list):
                errors.append(f"case {ci} question {qid}: dists.p missing or not a list")
                bad_qids.add((ci, str(qid)))
                continue
            if len(rp) != len(tp):
                errors.append(f"case {ci} question {qid}: option-count/shape mismatch: ref_len={len(rp)} test_len={len(tp)}")
                bad_qids.add((ci, str(qid)))
                continue
            er, et = expected_question_len(r, qid), expected_question_len(t, qid)
            if er is not None and len(rp) != er:
                errors.append(f"case {ci} question {qid}: option-count/shape mismatch: ref p len {len(rp)} != expected {er}")
                bad_qids.add((ci, str(qid)))
            if et is not None and len(tp) != et:
                errors.append(f"case {ci} question {qid}: option-count/shape mismatch: test p len {len(tp)} != expected {et}")
                bad_qids.add((ci, str(qid)))
        r_qt = r.get("question_types") if isinstance(r.get("question_types"), dict) else {}
        t_qt = t.get("question_types") if isinstance(t.get("question_types"), dict) else {}
        ref_orders = {}
        if not case_bad:
            for qid in sorted(set(r_qt) | set(rd)):
                order = choice_option_order(r, qid)
                ref_orders[str(qid)] = order
                pick, why = served_pick(r, qid, option_order=order, expected_type=r_qt.get(str(qid)))
                if pick is None:
                    bind_err(f"ref case {ci} question {qid}: invalid answers: {why}", ci)
            for qid in sorted(set(t_qt) | set(td)):
                order = ref_orders.get(str(qid), choice_option_order(r, qid))
                pick, why = served_pick(t, qid, option_order=order, expected_type=t_qt.get(str(qid)))
                if pick is None:
                    bind_err(f"case {ci} question {qid}: test invalid answers: {why}", ci)
        # Bind test dists and served answers to test logits using the reference config/order.
        if not case_bad:
            ref_cfg = r.get("config")
            if not isinstance(ref_cfg, dict):
                errors.append(f"case {ci}: reference config missing or not object")
            else:
                try:
                    recomputed_ref, why_ref = recompute_distributions(r, ref_cfg)
                except Exception as e:
                    recomputed_ref, why_ref = None, f"{type(e).__name__}: {e}"
                if recomputed_ref is None:
                    errors.append(f"case {ci}: reference dists cannot be recomputed from logits: {why_ref}")
                else:
                    rdists = r.get("dists") if isinstance(r.get("dists"), dict) else {}
                    for qid, p_stored in rdists.items():
                        if str(qid) not in recomputed_ref:
                            errors.append(f"case {ci}: reference dists question {qid} not in index")
                            continue
                        pa = np.asarray(p_stored.get("p"), dtype=np.float64)
                        pr = np.asarray(recomputed_ref[str(qid)], dtype=np.float64)
                        if pa.shape != pr.shape:
                            errors.append(f"case {ci}: reference question {qid}: dists shape {pa.shape} != logits {pr.shape}")
                            continue
                        md = float(np.max(np.abs(pa - pr))) if pa.size else 0.0
                        if md > 1e-6:
                            bind_err(f"case {ci}: reference question {qid}: dists not bound to logits (max |Δp|={md:.3g} > 1e-6)", ci)
                try:
                    recomputed, why = recompute_distributions(t, ref_cfg)
                except Exception as e:
                    recomputed, why = None, f"{type(e).__name__}: {e}"
                if recomputed is None:
                    errors.append(f"case {ci}: test dists cannot be recomputed from logits: {why}")
                else:
                    recomputed_map[ci] = recomputed
                    dists = t.get("dists") if isinstance(t.get("dists"), dict) else {}
                    for qid, p_stored in dists.items():
                        if str(qid) not in recomputed:
                            errors.append(f"case {ci}: test dists question {qid} not in index")
                            continue
                        pa = np.asarray(p_stored.get("p"), dtype=np.float64)
                        pr = np.asarray(recomputed[str(qid)], dtype=np.float64)
                        if pa.shape != pr.shape:
                            errors.append(f"case {ci}: test question {qid}: dists shape {pa.shape} != logits {pr.shape}")
                            continue
                        md = float(np.max(np.abs(pa - pr))) if pa.size else 0.0
                        if md > 1e-6:
                            bind_err(f"case {ci}: test question {qid}: dists not bound to logits (max |Δp|={md:.3g} > 1e-6)", ci)
                    for qid in sorted(set(t_qt) | set(td)):
                        if str(qid) not in recomputed:
                            continue
                        for detail in served_answer_binding_errors(ci, str(qid), t, recomputed[str(qid)], r):
                            bind_err(detail, ci)
        if case_bad:
            bad_cases.add(ci)
    return errors, bad_cases, bad_qids, binding_errors, recomputed_map, binding_cases


def served_noul_temperature(ref):
    """Served noul temperature from the reference config (temperature_by_type.noul, else temperature)."""
    for rec in ref.values():
        cfg = rec.get("config")
        if not isinstance(cfg, dict):
            continue
        by_type = cfg.get("temperature_by_type")
        if isinstance(by_type, dict) and _is_numeric(by_type.get("noul")) and float(by_type["noul"]) > 0:
            return float(by_type["noul"])
        t = cfg.get("temperature")
        if _is_numeric(t) and float(t) > 0:
            return float(t)
        return 1.0
    return 1.0


def compare_pair(ref, test, validation=None):
    ref_torch = _ref_is_torch(ref)
    if validation is None:
        _errors, bad_cases, bad_qids, _binding, recomputed_map, binding_cases = validate_pair(
            ref, test, allow_cross_model=True)
    else:
        _errors, bad_cases, bad_qids = validation[0], validation[1], validation[2]
        recomputed_map = validation[4] if len(validation) > 4 else {}
        binding_cases = validation[5] if len(validation) > 5 else set()
    stats = {k: {
        "n": 0, "agree_tie": 0, "agree_strict": 0, "agree_gate": 0, "misses": 0,
        "tie_breaks": 0, "dp_q": [], "kl": [],
    } for k in TYPE_ORDER + ["all"]}
    buckets = {(t, b[0]): {"n": 0, "agree": 0, "agree_gate": 0} for t in TYPE_ORDER + ["all"] for b in BUCKETS}
    margin_records = []
    centered_diffs = []
    centered_by_type_kind = {}
    choice_raw_by_index = {}
    noul_ldiffs = []
    noul_signed_ldiffs = []
    noul_temp = {T: [] for T in NOUL_TEMPS}
    served_noul_temp = served_noul_temperature(ref)
    noul_served_dp = []
    level_fits = []
    raw_rows_checked = 0
    missing_cases = sorted(set(ref) ^ set(test))
    missing_questions = []
    BIAS_MIN_N = 5

    def pct_summary(vals):
        if not vals:
            return {"n": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {"n": int(arr.size), "mean": float(arr.mean()), "p50": pct(arr, 50),
                "p95": pct(arr, 95), "p99": pct(arr, 99), "max": float(arr.max())}

    def add_miss(typ):
        if typ == "bool":
            typ = "noul"
        if typ not in stats:
            typ = "choice"
        for k in (typ, "all"):
            st = stats[k]
            st["n"] += 1
            st["misses"] += 1
            st["dp_q"].append(1.0)
            st["kl"].append(1e9)

    for ci in sorted(set(ref) - set(test)):
        rd_only = ref[ci].get("dists") if isinstance(ref[ci].get("dists"), dict) else {}
        for qid, rd in rd_only.items():
            if isinstance(rd, dict):
                add_miss(rd.get("type", "choice"))
    for ci in sorted(set(test) - set(ref)):
        td_only = test[ci].get("dists") if isinstance(test[ci].get("dists"), dict) else {}
        for qid, td in td_only.items():
            if isinstance(td, dict):
                add_miss(td.get("type", "choice"))

    for ci in sorted(set(ref) & set(test)):
        rr, tr = ref[ci], test[ci]
        rd = rr.get("dists") if isinstance(rr.get("dists"), dict) else {}
        td = tr.get("dists") if isinstance(tr.get("dists"), dict) else {}
        if ci in bad_cases:
            qtypes = rr.get("question_types") if isinstance(rr.get("question_types"), dict) else (
                tr.get("question_types") if isinstance(tr.get("question_types"), dict) else {})
            qids = set(rd) | set(td) | set(qtypes)
            for qid in sorted(qids):
                typ = (rd.get(qid) if isinstance(rd.get(qid), dict) else
                       td.get(qid) if isinstance(td.get(qid), dict) else {}).get("type", qtypes.get(qid, "choice"))
                add_miss(typ)
            missing_questions.append((ci, "case failed identity/structure checks"))
            continue
        ref_flat = flatten_raw(rr)
        test_flat = flatten_raw(tr)
        ref_index = {}
        for entry in rr.get("index", []) if isinstance(rr.get("index"), list) else []:
            if isinstance(entry, list) and len(entry) == 4:
                qid, kind, s, n = entry
                if isinstance(s, int) and isinstance(n, int):
                    ref_index[str(qid)] = (str(kind), s, n)
        qtypes = rr.get("question_types") if isinstance(rr.get("question_types"), dict) else {}
        if ref_flat[0] is not None and test_flat[0] is not None:
            fl_r, fl_t = ref_flat[0], test_flat[0]
            if len(fl_r) == len(fl_t):
                slot_info = [None] * len(fl_r)
                for qid, kind, s, n in (rr.get("index") or []) if isinstance(rr.get("index"), list) else []:
                    if not isinstance(qid, str) and not isinstance(qid, (int, float)):
                        continue
                    typ = qtypes.get(str(qid))
                    if typ is None and isinstance(ref_flat[2], list) and 0 <= s < len(ref_flat[2]):
                        typ = ref_flat[2][s]
                    if typ == "bool":
                        typ = "noul"
                    if typ not in TYPE_ORDER:
                        typ = "choice"
                    if isinstance(s, int) and isinstance(n, int):
                        for j in range(n):
                            if 0 <= s + j < len(slot_info):
                                slot_info[s + j] = (typ, str(kind))
                for slot_idx, (rlg, tlg) in enumerate(zip(fl_r, fl_t)):
                    if len(rlg) != len(tlg) or len(rlg) == 0:
                        continue
                    a = rlg - np.max(rlg)
                    b = tlg - np.max(tlg)
                    centered_diffs.append(float(np.max(np.abs(a - b))))
                    info = slot_info[slot_idx] if slot_idx < len(slot_info) else None
                    if info is not None:
                        typ, kind = info
                        dc = b - a
                        for pos, val in enumerate(dc):
                            centered_by_type_kind.setdefault((typ, kind), {}).setdefault(pos, []).append(float(val))
                        if typ == "choice":
                            raw_delta = tlg - rlg
                            for pos, val in enumerate(raw_delta):
                                choice_raw_by_index.setdefault(pos, []).append(float(val))
                raw_rows_checked += 1
        for qid in sorted(set(rd) | set(td)):
            if qid not in rd or qid not in td:
                typ = (rd.get(qid) or td.get(qid) or {}).get("type", qtypes.get(qid, "choice"))
                add_miss(typ)
                missing_questions.append((ci, f"missing question {qid}"))
                continue
            if (ci, str(qid)) in bad_qids:
                add_miss(rd[qid].get("type", qtypes.get(qid, "choice")))
                missing_questions.append((ci, f"shape mismatch {qid}"))
                continue
            rq, tq = rd[qid], td[qid]
            typ = rq.get("type", qtypes.get(qid, "choice"))
            if typ == "bool":
                typ = "noul"
            if typ not in stats:
                typ = "choice"
            pra = np.asarray(rq["p"], dtype=np.float64)
            if ci in binding_cases and str(qid) in recomputed_map.get(ci, {}):
                pte = np.asarray(recomputed_map[ci][str(qid)], dtype=np.float64)
            else:
                pte = np.asarray(tq["p"], dtype=np.float64)
            if pra.shape != pte.shape or pra.size == 0:
                add_miss(typ)
                missing_questions.append((ci, f"shape mismatch {qid}"))
                continue
            pmax = float(np.max(pra))
            eps = bf16_ulp(pmax) if ref_torch else 0.0
            top_set = {int(i) for i, v in enumerate(pra) if (v == pmax if eps == 0 else v >= pmax - eps)}
            ref_order = choice_option_order(rr, str(qid))
            qtype = qtypes.get(str(qid))
            pick_r, why_r = served_pick(rr, qid, option_order=ref_order, expected_type=qtype)
            pick_t, why_t = served_pick(tr, qid, option_order=ref_order, expected_type=qtype)
            tie_agree = pick_t is not None and pick_t in top_set
            strict_agree = pick_t is not None and pick_r is not None and pick_t == pick_r
            if not ref_torch and pick_t is not None and len(top_set) > 1:
                tie_break_violation = tie_agree and pick_t != min(top_set)
            else:
                tie_break_violation = False
            gate_agree = tie_agree and not tie_break_violation
            dp_q = float(np.max(np.abs(pra - pte)))
            kl = kl_div(pra, pte)
            for k in (typ, "all"):
                st = stats[k]
                st["n"] += 1
                st["agree_tie"] += 1 if tie_agree else 0
                st["agree_strict"] += 1 if strict_agree else 0
                st["agree_gate"] += 1 if gate_agree else 0
                st["misses"] += 0 if tie_agree else 1
                st["tie_breaks"] += 1 if tie_break_violation else 0
                st["dp_q"].append(dp_q)
                st["kl"].append(kl)
            rawinfo = ref_index.get(str(qid))
            if rawinfo is not None and ref_flat[0] is not None and test_flat[0] is not None:
                kind, s, n = rawinfo
                vals, _source = question_raw(ref_flat, qid, kind, s, n)
                tvals, _ = question_raw(test_flat, qid, kind, s, n)
                if vals is not None and tvals is not None and len(vals) == len(tvals):
                    margin = top_margin(vals)
                    margin_records.append({
                        "case_index": ci, "qid": str(qid), "type": typ, "margin": margin,
                        "tie_agree": bool(tie_agree), "gate_agree": bool(gate_agree),
                        "miss": not tie_agree,
                    })
                    for bname, lo, hi in BUCKETS:
                        if (margin >= lo) and (margin < hi):
                            for k in (typ, "all"):
                                buckets[(k, bname)]["n"] += 1
                                buckets[(k, bname)]["agree"] += 1 if tie_agree else 0
                                buckets[(k, bname)]["agree_gate"] += 1 if gate_agree else 0
                            break
                    if typ == "noul" and kind == "list" and len(vals) >= 2 and len(tvals) >= 2:
                        signed_delta = float((tvals[1] - tvals[0]) - (vals[1] - vals[0]))
                        noul_signed_ldiffs.append(signed_delta)
                        noul_ldiffs.append(abs(signed_delta))
                        noul_served_dp.append(abs(sigmoid_yes(vals, served_noul_temp)
                                                   - sigmoid_yes(tvals, served_noul_temp)))
                        for T in NOUL_TEMPS:
                            noul_temp[T].append(abs(sigmoid_yes(vals, T) - sigmoid_yes(tvals, T)))
            if typ == "score" and rq.get("isolated") and "level_fit" in rq and "level_fit" in tq:
                lf_r = np.asarray(rq["level_fit"], dtype=np.float64)
                lf_t = np.asarray(tq["level_fit"], dtype=np.float64)
                if lf_r.shape == lf_t.shape:
                    level_fits.extend(abs(lf_r - lf_t).tolist())

    def _centered_pos_summary(groups, min_n=BIAS_MIN_N):
        cells = {}
        best_by_type_kind = {}
        for (typ, kind), posmap in sorted(groups.items()):
            eligible = [(pos, vals) for pos, vals in sorted(posmap.items()) if len(vals) >= min_n]
            best = None
            for pos, vals in eligible:
                mean = float(np.mean(vals))
                cell = {"n": len(vals), "mean": mean, "abs_mean": abs(mean)}
                cells[f"{typ}/{kind}:{pos}"] = cell
                if best is None or cell["abs_mean"] > best["abs_mean"]:
                    best = {"kind": kind, "position": pos, **cell}
            if best is not None:
                best_by_type_kind[f"{typ}/{kind}"] = best
        by_type = {}
        for key, best in best_by_type_kind.items():
            typ = key.split("/")[0]
            cur = by_type.get(typ)
            if cur is None or best["abs_mean"] > cur["max_abs_mean"]:
                by_type[typ] = {"max_abs_mean": best["abs_mean"], "kind": best["kind"],
                                "position": best["position"], "n": best["n"], "mean": best["mean"]}
        max_cell = None
        for key, best in best_by_type_kind.items():
            typ = key.split("/")[0]
            if max_cell is None or best["abs_mean"] > max_cell["abs_mean"]:
                max_cell = {"type": typ, **best}
        return {"min_n": min_n, "max_abs_mean": max_cell["abs_mean"] if max_cell else None,
                "max_cell": max_cell, "by_type": by_type, "cells": cells}

    def _choice_option_index_summary(bypos, min_n=BIAS_MIN_N):
        eligible = [(pos, vals) for pos, vals in sorted(bypos.items()) if len(vals) >= min_n]
        cells = {}
        max_cell = None
        for pos, vals in eligible:
            mean = float(np.mean(vals))
            cell = {"n": len(vals), "mean": mean, "abs_mean": abs(mean)}
            cells[str(pos)] = cell
            if max_cell is None or cell["abs_mean"] > max_cell["abs_mean"]:
                max_cell = {"index": pos, **cell}
        return {"min_n": min_n, "n_indices": len(eligible),
                "max_abs_mean": max_cell["abs_mean"] if max_cell else None,
                "max_cell": max_cell, "cells": cells}

    def _signed_summary(vals):
        if not vals:
            return {"n": 0, "mean": None, "abs_mean": None, "p50": None}
        arr = np.asarray(vals, dtype=np.float64)
        return {"n": int(arr.size), "mean": float(arr.mean()), "abs_mean": abs(float(arr.mean())),
                "p50": pct(arr, 50)}

    out = {"reference_torch_bf16_ulp": ref_torch, "types": {}, "buckets": {}, "raw": {},
           "noul_temps": {}, "isolated_level_fit": pct_summary(level_fits),
           "noul_served_temp": served_noul_temp,
           "noul_served_dp": pct_summary(noul_served_dp),
           "bias": {
               "noul_signed_delta_yes_minus_no_logit": _signed_summary(noul_signed_ldiffs),
               "centered_position_signed_mean": _centered_pos_summary(centered_by_type_kind),
               "choice_option_index_signed_mean_delta": _choice_option_index_summary(choice_raw_by_index),
           },
           "_margins": margin_records,
           "_cases": {"common": len(set(ref) & set(test)), "missing_cases": missing_cases,
                      "missing_questions": missing_questions[:10],
                      "raw_rows_checked": raw_rows_checked,
                      "bad_cases": sorted(bad_cases),
                      "bad_qids_count": len(bad_qids)}}
    for k in TYPE_ORDER + ["all"]:
        st = stats[k]
        n = st["n"]
        out["types"][k] = {
            "n": n,
            "agree_tie_n": st["agree_tie"], "agree_tie": st["agree_tie"] / n if n else None,
            "agree_strict_n": st["agree_strict"], "agree_strict": st["agree_strict"] / n if n else None,
            "agree_gate_n": st["agree_gate"], "agree_gate": st["agree_gate"] / n if n else None,
            "misses": st["misses"], "tie_break_violations": st["tie_breaks"],
            "dp_question": pct_summary(st["dp_q"]),
            "kl": ({"n": n, "mean": float(np.mean(st["kl"])), "median": float(np.median(st["kl"])),
                    "max": float(np.max(st["kl"]))} if n else {"n": 0}),
        }
        out["buckets"][k] = {}
    for t in TYPE_ORDER + ["all"]:
        for bname, _lo, _hi in BUCKETS:
            x = buckets[(t, bname)]
            out["buckets"][t][bname] = {
                "n": x["n"], "agree_n": x["agree"], "agree": x["agree"] / x["n"] if x["n"] else None,
                "agree_gate_n": x["agree_gate"], "agree_gate": x["agree_gate"] / x["n"] if x["n"] else None,
            }
    out["raw"] = {
        "centered_row_max_abs_logit": {
            "n_rows": len(centered_diffs), "p50": pct(centered_diffs, 50),
            "p95": pct(centered_diffs, 95), "max": float(np.max(centered_diffs)) if centered_diffs else None,
        },
        "noul_abs_delta_yes_minus_no_logit": pct_summary(noul_ldiffs),
    }
    for T in NOUL_TEMPS:
        out["noul_temps"][f"{T:g}"] = pct_summary(noul_temp[T])
    return out


PROFILE_REQUIRED_KEYS = (
    "centered_row_max_abs_logit_p95_max",
    "centered_row_max_abs_logit_max",
    "noul_abs_delta_yes_minus_no_logit_max",
    "margin_buckets",
    "dp_question_mean_max",
    "dp_question_p99_max",
    "strict_tie_break",
)
PROFILE_OPTIONAL_NUMERIC_KEYS = (
    "noul_served_dp_p99_max",
    "noul_served_dp_max_max",
    "noul_signed_logit_mean_abs_max",
    "centered_position_signed_logit_mean_abs_max",
    "choice_option_index_signed_logit_mean_abs_max",
)
PROFILE_NUMERIC_KEYS = tuple(
    k for k in PROFILE_REQUIRED_KEYS + PROFILE_OPTIONAL_NUMERIC_KEYS if k not in ("margin_buckets", "strict_tie_break"))


def _is_numeric(x):
    return (not isinstance(x, bool)) and isinstance(x, (int, float)) and math.isfinite(float(x))


def validate_profile_schema(name: str, p: dict):
    if not isinstance(p, dict):
        raise DiffInputError(f"profile {name!r}: must be an object")
    allowed = set(PROFILE_REQUIRED_KEYS) | set(PROFILE_OPTIONAL_NUMERIC_KEYS)
    unknown = sorted(set(p) - allowed)
    if unknown:
        raise DiffInputError(f"profile {name!r}: unknown key(s) {unknown}")
    missing = [k for k in PROFILE_REQUIRED_KEYS if k not in p]
    if name == "calibrated-v3":
        missing += [k for k in PROFILE_OPTIONAL_NUMERIC_KEYS if k not in p]
    if missing:
        raise DiffInputError(f"profile {name!r}: missing required key(s) {missing}")
    for k in PROFILE_NUMERIC_KEYS:
        if k not in p:
            continue
        if not _is_numeric(p[k]) or float(p[k]) < 0:
            raise DiffInputError(f"profile {name!r}: {k} must be a finite non-negative number, got {p[k]!r}")
    if not isinstance(p["strict_tie_break"], bool):
        raise DiffInputError(f"profile {name!r}: strict_tie_break must be boolean")
    buckets = p["margin_buckets"]
    if not isinstance(buckets, list) or not buckets:
        raise DiffInputError(f"profile {name!r}: margin_buckets must be a non-empty list")
    allowed_bucket = {"name", "lo", "hi", "require_agreement", "max_miss_fraction",
                      "report_only", "require_nonempty"}
    any_nonreport_nonempty = False
    seen_names = set()
    for i, b in enumerate(buckets):
        where = f"profile {name!r} margin_buckets[{i}]"
        if not isinstance(b, dict):
            raise DiffInputError(f"{where}: must be an object")
        unknown_b = sorted(set(b) - allowed_bucket)
        if unknown_b:
            raise DiffInputError(f"{where}: unknown key(s) {unknown_b}")
        bname = b.get("name")
        if not isinstance(bname, str) or not bname:
            raise DiffInputError(f"{where}: name must be a non-empty string")
        if bname in seen_names:
            raise DiffInputError(f"{where}: duplicate bucket name {bname!r}")
        seen_names.add(bname)
        for k in ("lo", "hi"):
            if k not in b:
                raise DiffInputError(f"{where}: missing {k}")
            if b[k] is not None and not _is_numeric(b[k]):
                raise DiffInputError(f"{where}: {k} must be a finite number or null")
        if b["lo"] is not None and b["hi"] is not None and float(b["lo"]) >= float(b["hi"]):
            raise DiffInputError(f"{where}: lo must be < hi")
        criteria = [k for k in ("require_agreement", "max_miss_fraction", "report_only") if k in b]
        if len(criteria) != 1:
            raise DiffInputError(
                f"{where}: must have exactly one of require_agreement, max_miss_fraction, report_only (got {criteria})")
        criterion = criteria[0]
        if criterion == "report_only":
            if b["report_only"] is not True:
                raise DiffInputError(f"{where}: report_only must be true")
        elif criterion == "require_agreement":
            v = b["require_agreement"]
            if not _is_numeric(v) or not (0 < float(v) <= 1):
                raise DiffInputError(f"{where}: require_agreement must be a number in (0, 1], got {v!r}")
        else:
            v = b["max_miss_fraction"]
            if not _is_numeric(v) or not (0 <= float(v) <= 1):
                raise DiffInputError(f"{where}: max_miss_fraction must be a number in [0, 1], got {v!r}")
        if "require_nonempty" in b and not isinstance(b["require_nonempty"], bool):
            raise DiffInputError(f"{where}: require_nonempty must be boolean")
        if criterion != "report_only" and b.get("require_nonempty") is True:
            any_nonreport_nonempty = True
    if not any_nonreport_nonempty:
        raise DiffInputError(
            f"profile {name!r}: at least one non-report margin bucket must have require_nonempty=true")


def load_profiles(path: str | Path = DEFAULT_PROFILES):
    p = Path(path)
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except Exception as e:
        raise DiffInputError(f"cannot load gate profiles {p}: {e}") from None
    profiles = data.get("profiles") if isinstance(data, dict) else None
    if not isinstance(profiles, dict) or not profiles:
        raise DiffInputError(f"gate profiles {p}: missing profiles object")
    for name, prof in profiles.items():
        validate_profile_schema(str(name), prof)
    return profiles, hashlib.sha256(raw).hexdigest()


def profile_sha256(profile: dict) -> str:
    canonical = json.dumps(profile, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


DEQUANT_ENTRY_REQUIRED_KEYS = (
    "quant_model_sha256",
    "oracle_model_sha256",
    "oracle_dtype",
    "command",
    "llama_cpp_revision",
)


def dequant_oracles_sha256(data) -> str:
    canonical = json.dumps(data, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def load_dequant_oracles(path: str | Path = DEFAULT_DEQUANT_ORACLES):
    p = Path(path)
    try:
        raw = p.read_bytes()
        data = json.loads(raw.decode("utf-8"))
    except Exception as e:
        raise DiffInputError(f"cannot load dequant-oracles mapping {p}: {e}") from None
    if isinstance(data, list):
        entries = data
    elif isinstance(data, dict) and isinstance(data.get("entries"), list):
        entries = data["entries"]
    else:
        raise DiffInputError(f"dequant-oracles mapping {p}: expected a list of entries or an object with entries list")
    if not entries:
        raise DiffInputError(f"dequant-oracles mapping {p}: entries must be non-empty")
    for i, e in enumerate(entries):
        where = f"dequant-oracles mapping {p} entry[{i}]"
        if not isinstance(e, dict):
            raise DiffInputError(f"{where}: must be an object")
        missing = [k for k in DEQUANT_ENTRY_REQUIRED_KEYS if k not in e]
        if missing:
            raise DiffInputError(f"{where}: missing required key(s) {missing}")
        for k in DEQUANT_ENTRY_REQUIRED_KEYS:
            if not isinstance(e[k], str) or not e[k]:
                raise DiffInputError(f"{where}: {k} must be a non-empty string")
        if e["oracle_dtype"] not in ("F32", "F16"):
            raise DiffInputError(f"{where}: oracle_dtype must be F32 or F16, got {e['oracle_dtype']!r}")
    sha = dequant_oracles_sha256(data)
    if sha != PINNED_DEQUANT_ORACLES_SHA256:
        raise DiffInputError(
            f"dequant-oracles mapping sha256 mismatch: got {sha}, pinned {PINNED_DEQUANT_ORACLES_SHA256}")
    return entries, sha


def used_dequant_mappings(ref: dict, test: dict, entries):
    ref_shas = {str((rec.get("provenance") or {}).get("model_sha256"))
                for rec in ref.values() if isinstance(rec.get("provenance"), dict)}
    test_shas = {str((rec.get("provenance") or {}).get("model_sha256"))
                 for rec in test.values() if isinstance(rec.get("provenance"), dict)}
    out = []
    for e in entries:
        if (e["quant_model_sha256"] in test_shas
                and e["oracle_model_sha256"] in ref_shas
                and e["quant_model_sha256"] != e["oracle_model_sha256"]):
            out.append(e)
    return out


def _bucket_matches(margin, b):
    lo, hi = b.get("lo"), b.get("hi")
    if lo is not None and margin < lo:
        return False
    if hi is not None and margin >= hi:
        return False
    return True


def evaluate_gate(cmp, profile, profile_name="design-v1", profile_sha256=None, binding_errors=None):
    rows = []
    if binding_errors:
        add_binding = len(binding_errors)
        rows.append({"gate": "dists/answers bound to logits", "threshold": "0 binding errors",
                     "n": add_binding, "counts": f"errors={add_binding}", "observed": add_binding,
                     "passed": False, "report_only": False})
    centered = cmp["raw"]["centered_row_max_abs_logit"]
    noul = cmp["raw"]["noul_abs_delta_yes_minus_no_logit"]
    margins = cmp.get("_margins", [])
    dpq = cmp["types"]["all"]["dp_question"]
    tb = cmp["types"]["all"]["tie_break_violations"]
    n_all = cmp["types"]["all"]["n"]

    def add(name, threshold, n, counts, observed, passed, report_only=False):
        rows.append({"gate": name, "threshold": threshold, "n": n, "counts": counts,
                     "observed": observed, "passed": bool(passed) if not report_only else True,
                     "report_only": bool(report_only)})

    if centered["n_rows"] == 0:
        add("centered row-max |Δlogit| p95", f"<= {profile['centered_row_max_abs_logit_p95_max']}",
            0, "rows=0 (requires n>0)", None, False)
        add("centered row-max |Δlogit| max", f"<= {profile['centered_row_max_abs_logit_max']}",
            0, "rows=0 (requires n>0)", None, False)
    else:
        p95 = centered["p95"]
        add("centered row-max |Δlogit| p95",
            f"<= {profile['centered_row_max_abs_logit_p95_max']}",
            centered["n_rows"], f"rows={centered['n_rows']}", p95,
            p95 is not None and p95 <= profile["centered_row_max_abs_logit_p95_max"])
        mx = centered["max"]
        add("centered row-max |Δlogit| max",
            f"<= {profile['centered_row_max_abs_logit_max']}",
            centered["n_rows"], f"rows={centered['n_rows']}", mx,
            mx is not None and mx <= profile["centered_row_max_abs_logit_max"])
    nmx = noul["max"]
    noul_thr = profile["noul_abs_delta_yes_minus_no_logit_max"]
    noul_pass = (noul["n"] == 0) or (nmx is not None and nmx <= noul_thr)
    add("noul |Δ(l_yes-l_no)| max", f"<= {noul_thr}", noul["n"], f"noul={noul['n']}",
        nmx if noul["n"] else None, noul_pass)

    for b in profile["margin_buckets"]:
        bname = b["name"]
        matched = [m for m in margins if _bucket_matches(m["margin"], b)]
        n = len(matched)
        agree = sum(1 for m in matched if m["gate_agree"])
        misses = n - agree
        require_nonempty = bool(b.get("require_nonempty"))
        if b.get("report_only"):
            add(f"margin {bname} agreement (report only)", "report", n, f"{agree}/{n}",
                agree / n if n else None, True, report_only=True)
            continue
        if b.get("require_agreement") is not None:
            thr = float(b["require_agreement"])
            if n > 0:
                ok = agree / n >= thr
            else:
                ok = not require_nonempty
            guard = " (requires n>0)" if require_nonempty else ""
            add(f"margin {bname} tie-broken agreement", f">= {100*thr:g}%{guard}",
                n, f"{agree}/{n}" + (" (requires n>0)" if require_nonempty and n == 0 else ""),
                agree / n if n else None, ok)
        elif b.get("max_miss_fraction") is not None:
            frac = float(b["max_miss_fraction"])
            allowed = math.floor(frac * n + 1e-12)
            ok = misses <= allowed
            if require_nonempty and n == 0:
                ok = False
            add(f"margin {bname} misses", f"misses <= floor({frac:g}*n)",
                n, f"misses={misses}, allowed={allowed}" + (" (requires n>0)" if require_nonempty and n == 0 else ""),
                misses, ok)
    if profile.get("strict_tie_break", True):
        add("tie_break_violations", "0", n_all, f"violations={tb}", tb, tb == 0)
    else:
        add("tie_break_violations", "report", n_all, f"violations={tb}", tb, True, report_only=True)
    # Δp/q gates from profile
    mean_thr = profile["dp_question_mean_max"]
    p99_thr = profile["dp_question_p99_max"]
    if dpq["n"] == 0:
        add("Δp/q mean", f"<= {mean_thr}", 0, "questions=0 (requires n>0)", None, False)
        add("Δp/q p99", f"<= {p99_thr}", 0, "questions=0 (requires n>0)", None, False)
    else:
        add("Δp/q mean", f"<= {mean_thr}", dpq["n"], f"questions={dpq['n']}", dpq["mean"],
            dpq["mean"] is not None and dpq["mean"] <= mean_thr)
        add("Δp/q p99", f"<= {p99_thr}", dpq["n"], f"questions={dpq['n']}", dpq["p99"],
            dpq["p99"] is not None and dpq["p99"] <= p99_thr)

    # Optional calibrated-v3 systematic-bias gates (enabled only when profile has the thresholds).
    if "noul_served_dp_p99_max" in profile:
        nt = cmp.get("noul_served_dp", {"n": 0, "p99": None, "max": None})
        temp = cmp.get("noul_served_temp")
        thr_p99 = profile["noul_served_dp_p99_max"]
        thr_max = profile["noul_served_dp_max_max"]
        n_noul = nt.get("n", 0)
        label_t = f"T={temp:g}" if isinstance(temp, (int, float)) else "T=ref noul temp"
        add(f"noul served Δp p99 ({label_t})", f"<= {thr_p99}", n_noul, f"noul={n_noul}",
            nt.get("p99"), n_noul == 0 or (nt.get("p99") is not None and nt["p99"] <= thr_p99))
        add(f"noul served Δp max ({label_t})", f"<= {thr_max}", n_noul, f"noul={n_noul}",
            nt.get("max"), n_noul == 0 or (nt.get("max") is not None and nt["max"] <= thr_max))
        ns = cmp.get("bias", {}).get("noul_signed_delta_yes_minus_no_logit", {"n": 0, "mean": None, "abs_mean": None})
        thr_x = profile["noul_signed_logit_mean_abs_max"]
        add("noul signed mean Δ(l_yes-l_no)", f"|mean| <= {thr_x}", ns.get("n", 0), f"noul={ns.get('n', 0)}",
            ns.get("mean"), ns.get("n", 0) == 0 or (ns.get("abs_mean") is not None and ns["abs_mean"] <= thr_x))
        cp = cmp.get("bias", {}).get("centered_position_signed_mean", {})
        thr_y = profile["centered_position_signed_logit_mean_abs_max"]
        by_type = cp.get("by_type", {})
        for typ in TYPE_ORDER:
            info = by_type.get(typ)
            if info is None:
                add(f"centered logit signed mean ({typ})", f"|mean| <= {thr_y}", 0, "n=0", None, True)
            else:
                obs = info["max_abs_mean"]
                counts = f"max={info['kind']}@{info['position']} n={info['n']}"
                add(f"centered logit signed mean ({typ})", f"|mean| <= {thr_y}", info["n"], counts,
                    obs, obs <= thr_y)
        co = cmp.get("bias", {}).get("choice_option_index_signed_mean_delta", {})
        thr_z = profile["choice_option_index_signed_logit_mean_abs_max"]
        mc = co.get("max_cell")
        n_indices = co.get("n_indices", 0)
        obs_z = co.get("max_abs_mean")
        counts_z = f"indices={n_indices}" + (f", max_index={mc['index']}" if mc else "")
        add("choice per-option-index signed mean Δ", f"|mean| <= {thr_z}", n_indices, counts_z,
            obs_z, n_indices == 0 or (obs_z is not None and obs_z <= thr_z))
    return {"profile": profile_name, "profile_sha256": profile_sha256,
            "rows": rows, "passed": all(r["passed"] for r in rows if not r["report_only"]),
            "tie_break_violations": tb}


def fmt_pct(agree, agree_n, n):
    if agree is None:
        return "n/a"
    return f"{100.0 * agree:.2f}% ({agree_n}/{n})"


def fmt(x, nd=6):
    if x is None:
        return "n/a"
    if isinstance(x, int):
        return str(x)
    if x == 0:
        return "0"
    ax = abs(x)
    if ax < 1e-4:
        return f"{x:.3e}"
    return f"{x:.{nd}f}"


def markdown_section(ref_label, lbl, cmp, gate=None, warnings=None):
    md = [f"## {ref_label} vs {lbl}", ""]
    if warnings:
        md += ["Validation errors/warnings:"]
        md += [f"- WARNING: {w}" for w in warnings]
        md.append("")
    if cmp["reference_torch_bf16_ulp"]:
        eps_note = "reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)"
    else:
        eps_note = "reference is float32/GGUF: eps = 0; exact ties use lowest-index tie-break in gate"
    md += [f"Tie-aware agreement ({eps_note}). Agreement uses served decisions from `answers`; "
           "Δp is per-question max over options; percentiles use numpy.percentile(method='linear').", ""]
    md.append("| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for t in TYPE_ORDER + ["all"]:
        s = cmp["types"][t]
        if s["n"] == 0:
            continue
        dp, kl = s["dp_question"], s["kl"]
        md.append(f"| {t} | {s['n']} | {fmt_pct(s['agree_tie'], s['agree_tie_n'], s['n'])} | "
                  f"{fmt_pct(s['agree_strict'], s['agree_strict_n'], s['n'])} | "
                  f"{fmt(dp['mean'])} | {fmt(dp['p99'])} | {fmt(dp['max'])} | "
                  f"{fmt(kl['mean'])} | {fmt(kl['median'])} | {fmt(kl['max'])} |")
    tb = cmp["types"]["all"]["tie_break_violations"]
    md += ["", f"`tie_break_violations`: **{tb}**", "",
           "### Margin buckets on raw reference logits (top1-top2)", "",
           "| margin bucket | n | tie-aware agree | gate tie-broken agree | choice n/agree | score n/agree | noul n/agree |",
           "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for bname, _lo, _hi in BUCKETS:
        a = cmp["buckets"]["all"][bname]
        parts = []
        for t in TYPE_ORDER:
            x = cmp["buckets"][t][bname]
            parts.append(f"{x['n']} / {fmt_pct(x['agree'], x['agree_n'], x['n'])}")
        md.append(f"| {bname} | {a['n']} | {fmt_pct(a['agree'], a['agree_n'], a['n'])} | "
                  f"{fmt_pct(a.get('agree_gate'), a.get('agree_gate_n', 0), a['n'])} | " + " | ".join(parts) + " |")
    raw = cmp["raw"]
    c = raw["centered_row_max_abs_logit"]
    nl = raw["noul_abs_delta_yes_minus_no_logit"]
    lf = cmp["isolated_level_fit"]
    md += ["", "### Logit-space metrics", "",
           f"- centered row-max |Δlogit| (each row's max subtracted): rows={c['n_rows']}, "
           f"p50={fmt(c['p50'])}, p95={fmt(c['p95'])}, max={fmt(c['max'])}",
           f"- noul |Δ(l_yes - l_no)|: n={nl['n']}, mean={fmt(nl['mean'])}, "
           f"p50={fmt(nl['p50'])}, p95={fmt(nl['p95'])}, max={fmt(nl['max'])}",
           f"- isolated score per-level |Δlevel_fit|: n_levels={lf['n']}, mean={fmt(lf['mean'])}, "
           f"p50={fmt(lf['p50'])}, p99={fmt(lf['p99'])}, max={fmt(lf['max'])}",
           "", "### Noul Δp at T=0.05, T=1 and T=3.185", "",
           "| T | n | mean | p50 | p99 | max |", "| ---: | ---: | ---: | ---: | ---: | ---: |"]
    for T in NOUL_TEMPS:
        s = cmp["noul_temps"][f"{T:g}"]
        md.append(f"| {T:g} | {s['n']} | {fmt(s['mean'])} | {fmt(s['p50'])} | {fmt(s['p99'])} | {fmt(s['max'])} |")
    bias = cmp.get("bias")
    if bias:
        ns = bias.get("noul_signed_delta_yes_minus_no_logit", {})
        cp = bias.get("centered_position_signed_mean", {})
        co = bias.get("choice_option_index_signed_mean_delta", {})
        md += ["", "### Systematic-bias metrics", "",
               f"- noul signed mean Δ(l_yes-l_no): n={ns.get('n')}, mean={fmt(ns.get('mean'))}, "
               f"|mean|={fmt(ns.get('abs_mean'))}",
               f"- centered logit signed mean, max per type/readout/position (min n={cp.get('min_n')}): "
               f"max |mean|={fmt(cp.get('max_abs_mean'))} cell={cp.get('max_cell')}",
               f"- choice per-option-index signed mean Δ (min n={co.get('min_n')}): "
               f"max |mean|={fmt(co.get('max_abs_mean'))} cell={co.get('max_cell')}"]
    if gate is not None:
        md += ["", f"### Gate (profile `{gate['profile']}`, sha256 `{gate['profile_sha256']}`)", "",
               "| gate | threshold | n | counts | observed | result |",
               "| --- | --- | ---: | --- | --- | --- |"]
        for r in gate["rows"]:
            if r["gate"].startswith("margin "):
                obs = fmt_pct(r["observed"], r["counts"].split("/")[0] if "/" in r["counts"] else 0, r["n"])
            elif r["gate"] == "tie_break_violations" or r["gate"].endswith("misses") or "bound" in r["gate"]:
                obs = str(r["observed"])
            else:
                obs = fmt(r["observed"])
            result = "REPORT" if r["report_only"] else ("PASS" if r["passed"] else "FAIL")
            gate_name = r["gate"].replace("|", "\\|")
            md.append(f"| {gate_name} | {r['threshold']} | {r['n']} | {r['counts']} | {obs} | {result} |")
        md += ["", f"Gate result: **{'PASS' if gate['passed'] else 'FAIL'}**; "
               f"`tie_break_violations`={gate['tie_break_violations']}; "
               f"profile=`{gate['profile']}` sha256=`{gate['profile_sha256']}`", ""]
    md.append("")
    mc = cmp["_cases"]
    if mc["missing_cases"]:
        md += [f"WARNING: {len(mc['missing_cases'])} cases present in only one file: {mc['missing_cases'][:10]}", ""]
    if mc["missing_questions"]:
        md += [f"WARNING: unmatched questions/shapes: {mc['missing_questions']}", ""]
    return md


def _run_main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*", help="ref.jsonl test.jsonl [test2.jsonl ...]")
    ap.add_argument("--ref", default=None)
    ap.add_argument("--test", action="append", default=[], help="[label=]test.jsonl (repeatable)")
    ap.add_argument("--ref-label", default=None)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--json-out", default=None)
    ap.add_argument("--allow-partial", action="store_true",
                    help="report-only: downgrade missing/mismatched structure to misses (rejected with --gate)")
    ap.add_argument("--allow-cross-model", action="store_true",
                    help="report-only: allow different provenance model/config sha (rejected with --gate)")
    ap.add_argument("--gate", action="store_true", help="evaluate gate profile; exit 1 on FAIL; refuses report-only flags")
    ap.add_argument("--profile", default=None, help="gate profile name (required with --gate)")
    ap.add_argument("--profiles-file", default=str(DEFAULT_PROFILES), help="gate profiles JSON path")
    ap.add_argument("--dequant-oracles-file", default=str(DEFAULT_DEQUANT_ORACLES),
                    help="pinned dequantized-oracle mapping JSON path (used with --gate)")
    ap.add_argument("--debug", action="store_true", help="show traceback on unexpected exceptions")
    a = ap.parse_args(argv)

    if a.gate and (a.allow_partial or a.allow_cross_model):
        print("usage error: --gate cannot be combined with --allow-partial or --allow-cross-model "
              "(those flags are report-only)", file=sys.stderr)
        return 2
    if a.gate:
        if not a.profile:
            print("usage error: --gate requires an explicit --profile", file=sys.stderr)
            return 2
        try:
            profiles, _file_sha = load_profiles(a.profiles_file)
        except DiffInputError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        if a.profile not in profiles:
            print(f"usage error: unknown gate profile {a.profile!r}; available: {sorted(profiles)}", file=sys.stderr)
            return 2
        profile = profiles[a.profile]
        profile_sha = profile_sha256(profile)
        expected_sha = PINNED_PROFILE_SHAS.get(a.profile)
        if expected_sha is None:
            print(f"ERROR: gate profile {a.profile!r} is not pinned", file=sys.stderr)
            return 2
        if profile_sha != expected_sha:
            print(f"ERROR: gate profile {a.profile!r} sha256 mismatch: got {profile_sha}, pinned {expected_sha}",
                  file=sys.stderr)
            return 2
        if a.profile == "calibrated-v3":
            print("WARNING: gate profile 'calibrated-v3' is a REJECTED candidate, NOT an acceptance "
                  "profile (kept pinned only for historical reproducibility); acceptance profile is "
                  "'calibrated-v2'.", file=sys.stderr)
        try:
            dequant_entries, _dequant_sha = load_dequant_oracles(a.dequant_oracles_file)
            dequant_pairs = {(e["quant_model_sha256"], e["oracle_model_sha256"]) for e in dequant_entries}
        except DiffInputError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
    else:
        profiles = None; profile = None; profile_sha = None
        dequant_entries = []; dequant_pairs = set()

    ref_path = a.ref
    test_specs = list(a.test)
    if ref_path is None:
        if len(a.files) < 2:
            ap.error("give --ref and at least one --test, or positional ref test [...]")
        ref_path = a.files[0]
        test_specs += a.files[1:]
    if not test_specs:
        ap.error("at least one test candidate is required (use --test or positional ref test [...])")

    try:
        ref, ref_label = load_results(ref_path)
    except DiffInputError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 2
    if a.ref_label:
        ref_label = a.ref_label
    tests = []
    for spec in test_specs:
        if "=" in spec and not Path(spec).exists():
            label, path = spec.split("=", 1)
        else:
            path = spec
            label = None
        try:
            data, auto_label = load_results(path)
        except DiffInputError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 2
        tests.append((label or auto_label, path, data))

    all_validations = []
    strict_failed = False
    for lbl, path, data in tests:
        errors, bad_cases, bad_qids, binding_errors, recomputed_map, binding_cases = validate_pair(
            ref, data, allow_cross_model=a.allow_cross_model,
            dequant_pairs=dequant_pairs if a.gate else None)
        all_validations.append((lbl, path, data, errors, bad_cases, bad_qids, binding_errors,
                                recomputed_map, binding_cases))
        if errors and not a.allow_partial:
            structural = [e for e in errors if e not in set(binding_errors)]
            if a.gate and not structural:
                # binding failures are gate FAIL (exit 1) under --gate, validation exit 2 otherwise
                for e in binding_errors:
                    print(f"ERROR: {e}", file=sys.stderr)
            else:
                strict_failed = True
                for e in errors:
                    print(f"ERROR: {e}", file=sys.stderr)
                print(f"VALIDATION FAILED for {lbl} ({path}): {len(errors)} error(s)", file=sys.stderr)
    if strict_failed:
        return 2

    md = ["# Oracle differential comparison", "",
          f"- reference: `{ref_label}` ({ref_path}, {len(ref)} cases)"]
    for lbl, path, data, errors, _bc, _bq, _be, _rm, _bcase in all_validations:
        md.append(f"- test: `{lbl}` ({path}, {len(data)} cases)")
        for e in used_dequant_mappings(ref, data, dequant_entries) if a.gate else []:
            md.append(f"  - dequant oracle mapping: native `{e['quant_model_sha256']}` -> oracle "
                      f"`{e['oracle_model_sha256']}` ({e['oracle_dtype']}, llama.cpp revision "
                      f"`{e['llama_cpp_revision']}`); command: `{e['command']}`")
    if a.gate:
        md.append(f"- gate profile: `{a.profile}` sha256 `{profile_sha}`")
    md.append("")
    json_out = {"reference": {"label": ref_label, "path": ref_path, "cases": len(ref)}, "tests": {}}

    gate_failed = False
    for lbl, path, data, errors, bad_cases, bad_qids, binding_errors, recomputed_map, binding_cases in all_validations:
        if errors and a.allow_partial:
            for e in errors:
                print(f"WARNING (--allow-partial): {e}", file=sys.stderr)
        cmp = compare_pair(ref, data, validation=(errors, bad_cases, bad_qids, binding_errors,
                                                   recomputed_map, binding_cases))
        gate = evaluate_gate(cmp, profile, a.profile, profile_sha,
                             binding_errors=binding_errors if a.gate else None) if a.gate else None
        if gate is not None and not gate["passed"]:
            gate_failed = True
        cmp_public = {k: v for k, v in cmp.items() if k != "_margins"}
        json_out["tests"][lbl] = {"path": path, "validation_errors": errors, **cmp_public}
        used_maps = used_dequant_mappings(ref, data, dequant_entries) if a.gate else []
        if used_maps:
            json_out["tests"][lbl]["dequant_mappings"] = used_maps
        if gate is not None:
            json_out["tests"][lbl]["gate"] = gate
        md.extend(markdown_section(ref_label, lbl, cmp, gate=gate,
                                   warnings=errors if (a.allow_partial or (a.gate and binding_errors)) else None))
    text = "\n".join(md)
    print(text)
    if a.md_out:
        Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md_out).write_text(text + "\n", encoding="utf-8")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(json_out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    if gate_failed:
        return 1
    return 0


def main(argv=None):
    debug = "--debug" in (list(argv) if argv is not None else sys.argv[1:])
    try:
        return _run_main(argv)
    except SystemExit:
        raise
    except Exception as e:
        if debug:
            traceback.print_exc()
        else:
            print(f"ERROR: {type(e).__name__}: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
