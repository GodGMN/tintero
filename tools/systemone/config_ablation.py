#!/usr/bin/env python3
"""Compare two decider_config.json files on saved oracle raw logits.

Reads result JSONL from tools/systemone/ref_decider.py (raw option-letter logits per row before
temperature), recomputes every question's final distribution under config A and config B and
reports:
  * field-by-field config differences;
  * decision (argmax) changes per question type — temperature alone cannot change argmax, but
    isolated_levels / neutralize_none / abstain_below would, and this tool states when they differ;
  * probability shifts: max |Δp|, mean |Δp|, mean per-question max |Δp|, clipped KL(A||B);
  * if --golds is given (sidecar from labeled_teacher.py): NLL, top-label 10-bin ECE and
    accuracy under each config, overall and per type.

Usage:
  python tools/systemone/config_ablation.py \
    --results /mnt/pny/Modelos/systemone-ref/oracle-out/gguf-q8_0-full.jsonl \
    --config-a tests/fixtures/systemone/configs/decider_config-v11.json \
    --config-b tests/fixtures/systemone/configs/decider_config-v12.json \
    --md-out /mnt/pny/Modelos/systemone-ref/oracle-out/config-v11-vs-v12.md
"""
from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np


def load_config(path: str) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def field_diff(a: dict, b: dict):
    keys = sorted(set(a) | set(b))
    rows = []
    for k in keys:
        if k in a and k in b:
            if a[k] == b[k]:
                rows.append((k, "same", a[k], b[k]))
            else:
                rows.append((k, "diff", a[k], b[k]))
        elif k in a:
            rows.append((k, "only_a", a[k], None))
        else:
            rows.append((k, "only_b", None, b[k]))
    return rows


def softmax(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def config_sig(cfg: dict):
    return {
        "temperature": cfg.get("temperature"),
        "temperature_by_type": cfg.get("temperature_by_type"),
        "temperature_by_options": cfg.get("temperature_by_options"),
        "isolated_levels": cfg.get("isolated_levels"),
        "neutralize_none": cfg.get("neutralize_none"),
        "layout": cfg.get("layout"),
        "abstain_below": cfg.get("abstain_below"),
    }


def slot_temperatures(cfg: dict, items: list[dict]):
    """Per-slot temperatures via decider-ai's temperature resolver (by_options/by_type/schema-first)."""
    from decider import temperature as TT
    (T, m), (T_schema, m_schema) = TT.from_config(cfg or {})
    if bool(cfg.get("schema_first")) or (cfg.get("layout") == "schema_first") or (cfg.get("system_one_layout") == "schema_first"):
        T, m = T_schema, m_schema
    return TT.slot_temperatures(TT.for_items(T, m, items), items)


def recompute_case(rec: dict, cfg: dict):
    """-> {qid: {"type":..., "p":[...], "argmax": int}} from raw row logits and config temps.

    Rows may hold several slots (independent:false packed prompts). Flat slot index s in
    rec["index"] is the concatenated slot order across rec["rows"], matching the flat
    logits/nopts/types lists below."""
    flat_logits = []
    flat_nopts = []
    flat_types = []
    items = []
    for row in rec["rows"]:
        logits = row.get("logits", [])
        nopts = row.get("nopts", [])
        types = row.get("types", [])
        n_slots = len(row.get("slots", []))
        items.append({"slots": row.get("slots", []), "nopts": nopts,
                      "types": types if isinstance(types, list) else None})
        for k in range(n_slots):
            flat_logits.append(logits[k])
            flat_nopts.append(int(nopts[k]))
            flat_types.append(types[k] if k < len(types) else None)
    slot_temps = slot_temperatures(cfg, items)

    def temp_at(slot: int) -> float:
        if isinstance(slot_temps, (list, tuple)):
            return float(slot_temps[slot])
        return float(slot_temps)

    qtypes = rec.get("question_types", {})
    dists = {}
    isolated = bool(cfg.get("isolated_levels", True))
    for qid, kind, s, n in rec.get("index", []):
        typ = qtypes.get(qid)
        if typ is None:
            typ = flat_types[s] if s < len(flat_types) and flat_types[s] else "choice"
        if typ == "bool":
            typ = "noul"
        if kind == "iso":
            if not isolated:
                raise ValueError(f"{qid}: result used isolated rows but config has isolated_levels=false; cannot recompute listwise without prompt rows")
            fits = []
            for j in range(n):
                lg = flat_logits[s + j]
                p = softmax(np.asarray(lg, dtype=np.float64) / temp_at(s + j))
                fits.append(float(p[1]))
            tot = sum(fits) or 1e-9
            p = [x / tot for x in fits]
            dists[qid] = {"type": typ, "p": p, "argmax": int(np.argmax(p)), "isolated": True}
        else:
            lg = flat_logits[s]
            p = softmax(np.asarray(lg, dtype=np.float64) / temp_at(s))
            dists[qid] = {"type": typ, "p": [float(x) for x in p], "argmax": int(np.argmax(p)), "isolated": False}
    return dists


def kl(a: np.ndarray, b: np.ndarray) -> float:
    mask = a > 0
    if not np.any(mask):
        return 0.0
    x = a[mask].astype(np.float64)
    y = np.clip(b[mask].astype(np.float64), 1e-12, None)
    return max(0.0, float(np.sum(x * np.log(x / y))))


def evaluate_pair(results, cfg_a, cfg_b, golds=None):
    stats = {k: {"n": 0, "flips": 0, "sum_abs": 0.0, "entries": 0, "max_abs": 0.0,
                 "sum_qmax": 0.0, "kl_sum": 0.0, "flip_examples": []}
             for k in ("choice", "score", "noul", "all")}
    nll = {"a": defaultdict(list), "b": defaultdict(list)}
    correct = {"a": defaultdict(list), "b": defaultdict(list)}
    conf = {"a": defaultdict(list), "b": defaultdict(list)}
    max_shift = None
    mismatch_flags = []
    for rec in results:
        ci = int(rec["case_index"])
        da = recompute_case(rec, cfg_a)
        db = recompute_case(rec, cfg_b)
        gold = None
        if golds is not None:
            g = golds.get(ci)
            if g is not None:
                gold = g
        for qid in da:
            a, b = da[qid], db[qid]
            typ = a["type"]
            pa = np.asarray(a["p"], dtype=np.float64)
            pb = np.asarray(b["p"], dtype=np.float64)
            if pa.shape != pb.shape:
                continue
            diff = np.abs(pa - pb)
            max_abs = float(diff.max()) if diff.size else 0.0
            sum_abs = float(diff.sum())
            n_entries = int(diff.size)
            flip = bool(a["argmax"] != b["argmax"])
            if flip:
                for k in (typ, "all"):
                    if len(stats[k]["flip_examples"]) < 5:
                        stats[k]["flip_examples"].append({"case": ci, "qid": qid, "a": a["argmax"], "b": b["argmax"]})
            for k in (typ, "all"):
                st = stats[k]
                st["n"] += 1
                st["flips"] += 1 if flip else 0
                st["sum_abs"] += sum_abs
                st["entries"] += n_entries
                st["sum_qmax"] += max_abs
                st["kl_sum"] += kl(pa, pb)
                if max_abs > st["max_abs"]:
                    st["max_abs"] = max_abs
            if max_shift is None or max_abs > max_shift[0]:
                max_shift = (max_abs, ci, qid, typ, float(pa[0]), float(pb[0]))
            if gold is not None and gold.get("qid") == qid:
                gi = int(gold["gold"])
                if 0 <= gi < len(pa):
                    for tag, p in (("a", pa), ("b", pb)):
                        nll[tag][typ].append(-math.log(max(float(p[gi]), 1e-300)))
                        nll[tag]["all"].append(-math.log(max(float(p[gi]), 1e-300)))
                        pred = int(np.argmax(p))
                        ok = 1 if pred == gi else 0
                        correct[tag][typ].append(ok)
                        correct[tag]["all"].append(ok)
                        conf[tag][typ].append(float(p[pred]))
                        conf[tag]["all"].append(float(p[pred]))

    out = {"config_a": config_sig(cfg_a), "config_b": config_sig(cfg_b),
           "flag_differences": [k for k in ("isolated_levels", "neutralize_none", "abstain_below")
                                if cfg_a.get(k) != cfg_b.get(k)],
           "stats": {}}
    for k, st in stats.items():
        n = st["n"]
        out["stats"][k] = {
            "n": n, "flips": st["flips"], "flip_rate": st["flips"] / n if n else None,
            "max_abs_dp": st["max_abs"],
            "mean_abs_dp": st["sum_abs"] / st["entries"] if st["entries"] else None,
            "mean_question_max_abs_dp": st["sum_qmax"] / n if n else None,
            "mean_kl": st["kl_sum"] / n if n else None,
            "flip_examples": st["flip_examples"],
        }
    out["max_shift"] = max_shift

    def ece_stats(tag):
        res = {}
        for typ in ("choice", "score", "noul", "all"):
            c = np.asarray(correct[tag].get(typ, []), dtype=np.float64)
            p = np.asarray(conf[tag].get(typ, []), dtype=np.float64)
            n = len(c)
            if n == 0:
                res[typ] = {"n": 0}
                continue
            bins = np.linspace(0.0, 1.0, 11)
            ece = 0.0
            for j in range(10):
                lo, hi = bins[j], bins[j + 1]
                if j == 9:
                    mask = (p >= lo) & (p <= hi)
                else:
                    mask = (p >= lo) & (p < hi)
                cnt = int(mask.sum())
                if cnt:
                    ece += (cnt / n) * abs(float(c[mask].mean() - p[mask].mean()))
            res[typ] = {
                "n": n,
                "accuracy": float(c.mean()),
                "mean_confidence": float(p.mean()),
                "nll": float(np.mean(nll[tag][typ])),
                "ece_10bin": ece,
            }
        return res

    if golds is not None:
        out["calibration"] = {"a": ece_stats("a"), "b": ece_stats("b")}
    return out


def fmt(x, nd=6):
    if x is None:
        return "n/a"
    if x == 0:
        return "0"
    if abs(x) < 1e-4:
        return f"{x:.3e}"
    return f"{x:.{nd}f}"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", required=True)
    ap.add_argument("--config-a", required=True)
    ap.add_argument("--config-b", required=True)
    ap.add_argument("--golds", default=None)
    ap.add_argument("--md-out", default=None)
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args(argv)

    cfg_a = load_config(a.config_a)
    cfg_b = load_config(a.config_b)
    results = [json.loads(line) for line in open(a.results, encoding="utf-8") if line.strip()]
    golds = None
    if a.golds:
        golds = {}
        for line in open(a.golds, encoding="utf-8"):
            if line.strip():
                g = json.loads(line)
                golds[int(g["case_index"])] = g
    res = evaluate_pair(results, cfg_a, cfg_b, golds=golds)

    md = ["# decider_config.json A vs B on oracle raw logits", "",
          f"- config A: `{a.config_a}` — temperature={cfg_a.get('temperature')}, "
          f"temperature_by_type={cfg_a.get('temperature_by_type')}, "
          f"isolated_levels={cfg_a.get('isolated_levels')}, neutralize_none={cfg_a.get('neutralize_none')}",
          f"- config B: `{a.config_b}` — temperature={cfg_b.get('temperature')}, "
          f"temperature_by_type={cfg_b.get('temperature_by_type')}, "
          f"isolated_levels={cfg_b.get('isolated_levels')}, neutralize_none={cfg_b.get('neutralize_none')}",
          f"- results: `{a.results}` ({len(results)} cases)",
          f"- structural flag differences (isolated_levels/neutralize_none/abstain_below): "
          f"{res['flag_differences'] or 'none'}", ""]
    md.append("## Field differences")
    md.append("")
    md.append("| field | status | v11/A | v12/B |")
    md.append("| --- | --- | --- | --- |")
    for k, status, va, vb in field_diff(cfg_a, cfg_b):
        if status == "same":
            continue
        sa = json.dumps(va, ensure_ascii=False) if va is not None else "—"
        sb = json.dumps(vb, ensure_ascii=False) if vb is not None else "—"
        if len(sa) > 160:
            sa = sa[:157] + "…"
        if len(sb) > 160:
            sb = sb[:157] + "…"
        md.append(f"| `{k}` | {status} | {sa} | {sb} |")
    md.append("")
    md.append("## Probability shifts and decision changes")
    md.append("")
    md.append("| type | n | argmax changes | max \\|Δp\\| | mean \\|Δp\\| | mean per-question max \\|Δp\\| | mean KL(A\\|\\|B) |")
    md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for k in ("choice", "score", "noul", "all"):
        st = res["stats"][k]
        if st["n"] == 0:
            continue
        md.append(f"| {k} | {st['n']} | {st['flips']} | {fmt(st['max_abs_dp'])} | {fmt(st['mean_abs_dp'])} | "
                  f"{fmt(st['mean_question_max_abs_dp'])} | {fmt(st['mean_kl'])} |")
    md.append("")
    if res["max_shift"]:
        ms = res["max_shift"]
        md.append(f"Largest single-entry shift: {ms[0]:.6g} at case {ms[1]} question `{ms[2]}` ({ms[3]}).")
        md.append("")
    if golds is not None:
        md.append("## Labelled calibration (teacher_data sample)")
        md.append("")
        md.append("| config | type | n | accuracy | mean confidence | NLL | ECE (10-bin) |")
        md.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for tag, cfgname in (("a", "A/v11"), ("b", "B/v12")):
            for k in ("choice", "score", "noul", "all"):
                st = res["calibration"][tag].get(k, {"n": 0})
                if not st.get("n"):
                    continue
                md.append(f"| {cfgname} | {k} | {st['n']} | {st['accuracy']:.4f} | {st['mean_confidence']:.4f} | "
                          f"{st['nll']:.4f} | {st['ece_10bin']:.4f} |")
        md.append("")
    text = "\n".join(md)
    print(text)
    if a.md_out:
        Path(a.md_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.md_out).write_text(text + "\n", encoding="utf-8")
    if a.json_out:
        Path(a.json_out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json_out).write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
