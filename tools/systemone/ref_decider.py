#!/usr/bin/env python3
"""Official reference oracle runner for /v1/systemone differential tests.

Runs a JSONL case file through one of:
  * torch (default oracle): decider-ai `Decider(<hf dir>)` in PyTorch BF16, using decider-ai's
    `_system_one_items` (state-first, config isolated_levels unless the request's
    options.isolated overrides it, independent as requested) and
    `DecisionModel.slot_logits` for raw option-letter logits, then decider-ai `assemble`.
  * gguf (default GGUF oracle): decider-ai's `GGUFEngine` with n_seq_max=1 (ONE PROMPT PER
    llama_decode, memory cleared per row), the same `_system_one_items` prompt planner and
    `assemble` readout, with temperatures/isolation from decider_config.json and the
    request's options (options.isolated overrides the config when present).
    This is decider-ai's GGUF path, NOT decide_gguf.py.
  * decide_gguf (extra cross-check only): literally runs the pinned `decide_gguf.py`
    `GGUFDecider` on choice-only cases. Note that `decide_gguf.py` is a standalone Choice-only
    readout: every question is treated as Choice at the Choice temperature, questions are
    packed in one prompt row, and max_ctx_tokens=1536 (see the pinned GGUF README). It does
    not implement Score/Noul/isolated readouts or system_one text/JSON rendering; it is only
    useful as an extra cross-check on short single-question choice cases.

Each output JSONL line contains, for one request:
  * provenance: model file sha256, config sha256, stale config version label (only as
    `config_version_label`), decider-ai commit, llama-cpp-python version + vendored llama.cpp
    commit, torch/transformers versions;
  * prompt token ids, slot positions, nopts, answer type and `candidate_ids` per row;
    `--label` is honoured by all backends including torch;
  * raw option-letter logits at each slot BEFORE temperature (valid options only, label order);
  * full-precision final distributions per question id and the decider-ai `answers` object;
  * per-case `forwards` (delta llama_decode/official forward count for this case);
  * timing in milliseconds.

The raw logits are the differential reference a native backend is diffed against and let
downstream scripts recompute answers under an alternative decider_config.json (v11 vs v12).

`--verify` additionally runs decider-ai `Decider.system_one` and checks that the rounded
4-decimal `answers` dict is identical (it does NOT compare raw logits or unrounded
probabilities; the raw logits are captured directly from the model/engine path).

Examples:
  python tools/systemone/ref_decider.py --backend torch \\
      --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 \\
      --cases tests/fixtures/systemone/cases-v1.jsonl \\
      --indices-file tests/fixtures/systemone/cases-v1-subset.json \\
      --out /mnt/pny/Modelos/systemone-ref/oracle-out/torch-bf16-subset.jsonl

  python tools/systemone/ref_decider.py --backend gguf \\
      --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label gguf-q8_0 \\
      --threads 24 --cases tests/fixtures/systemone/cases-v1.jsonl \\
      --out /mnt/pny/Modelos/systemone-ref/oracle-out/gguf-q8_0-full.jsonl

  python tools/systemone/ref_decider.py --backend decide_gguf \\
      --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \\
      --cases tests/fixtures/systemone/cases-v1.jsonl \\
      --indices-file tests/fixtures/systemone/cases-v1-decide-gguf.json \\
      --out /mnt/pny/Modelos/systemone-ref/oracle-out/decide_gguf-q8_0-choice.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

DECIDER_AI_COMMIT = "91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc"
LLAMA_CPP_VENDORED_COMMIT = "0c1e57098bba43ac29e6e3b677cdceebdd22334f"
DEFAULT_DECIDE_GGUF = "/mnt/pny/Modelos/decider-2b-v12/decide_gguf.py"


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _decider_commit() -> str:
    try:
        import decider
        src = Path(decider.__file__).resolve().parent.parent
        out = subprocess.check_output(["git", "-C", str(src), "rev-parse", "HEAD"],
                                      stderr=subprocess.DEVNULL).decode().strip()
        return out
    except Exception:
        return DECIDER_AI_COMMIT


def _llama_cpp_provenance():
    try:
        import llama_cpp
        return getattr(llama_cpp, "__version__", None), LLAMA_CPP_VENDORED_COMMIT
    except Exception:
        return None, None


def provenance(kind: str, oracle_desc: str, model_file: str | Path, config_dir: str | Path,
               device: str | None = None, dtype: str | None = None) -> dict:
    model_path = Path(model_file)
    cfg_path = Path(config_dir) / "decider_config.json"
    tok_path = Path(config_dir) / "tokenizer.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    try:
        import transformers
        tr_version = transformers.__version__
    except Exception:
        tr_version = None
    lver, lcommit = _llama_cpp_provenance()
    return {
        "oracle": oracle_desc,
        "model_file": str(model_path),
        "model_sha256": sha256_file(model_path),
        "config_file": str(cfg_path),
        "config_sha256": sha256_file(cfg_path) if cfg_path.exists() else None,
        "config_version_label": cfg.get("version"),
        "tokenizer_sha256": sha256_file(tok_path) if tok_path.exists() else None,
        "decider_ai_commit": _decider_commit(),
        "llama_cpp_python_version": lver,
        "llama_cpp_vendored_commit": lcommit,
        "torch_version": torch.__version__,
        "transformers_version": tr_version,
        "device": device,
        "dtype": dtype,
    }


def load_indices(spec: str | None, path: str | None) -> list[int] | None:
    if spec:
        return [int(x) for x in spec.split(",") if x.strip() != ""]
    if not path:
        return None
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except Exception:
        return [int(x) for x in text.replace(",", " ").split()]
    if isinstance(data, dict):
        data = data.get("indices", data.get("cases", []))
    return [int(x) for x in data]


def load_cases(path: str, indices: list[int] | None):
    keep = set(indices) if indices is not None else None
    cases = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            if keep is not None and i not in keep:
                continue
            cases.append((i, json.loads(line)))
    return cases


def row_letter_logits_from_full(full, nopts_list):
    """full: [n_slots, 255] tensor/array raw letter logits; -> list of lists with valid nopts."""
    out = []
    for k, n in enumerate(nopts_list):
        row = full[k][:int(n)]
        out.append([float(x) for x in row.tolist()])
    return out


def candidate_ids_for(nopts_list, letters):
    """Per slot: token ids of the candidate label letters (A.. up to 255 labels in label_table order)."""
    return [[int(x) for x in letters[:int(n)]] for n in nopts_list]


def dists_from_probs(rqs, index, flatp):
    """Full-precision per-question distributions from the flat row probability lists."""
    from decider.systemone import combine_isolated
    dists = {}
    for qid, kind, s, n in index:
        rq = rqs[qid]
        if kind == "iso":
            fit = [float(flatp[s + j][1]) for j in range(n)]
            p, _mass = combine_isolated(fit)
            dists[qid] = {"type": rq["type"], "p": [float(x) for x in p], "argmax": int(np.argmax(p)),
                          "level_fit": fit, "isolated": True}
        else:
            p = [float(x) for x in flatp[s][:len(rq["options"])]]
            tot = sum(p)
            p = [x / tot for x in p] if tot else [1.0 / len(p)] * len(p)
            dists[qid] = {"type": rq["type"], "p": p, "argmax": int(np.argmax(p)), "isolated": False}
    return dists


def config_summary(d):
    """Effective behavior only; the stale config version lives in provenance.config_version_label."""
    return {
        "temperature": float(d.T),
        "temperature_by_type": {k: float(v) for k, v in (d.T_by_type or {}).items()},
        "isolated_levels": bool(d.isolated_levels),
        "neutralize_none": bool(d.neutralize_none),
        "layout": getattr(d, "layout", None),
    }


class TorchOracle:
    backend_desc = "decider-ai Decider (PyTorch BF16) + _system_one_items/slot_logits/assemble"

    def __init__(self, model_dir: str, device: str = "cpu", threads: int | None = None,
                 label: str | None = None):
        from decider.infer import Decider
        from decider.prompt import label_table
        if threads:
            torch.set_num_threads(int(threads))
        self.d = Decider(model_dir, device=device, dtype=torch.bfloat16, use_graphs=False)
        self.dtype = str(torch.bfloat16)
        self.model_dir = model_dir
        self.backend = label or "torch-bf16"
        self.device = device
        self.letters = [int(x) for x in label_table(self.d.m.tok)[1]]
        self.provenance = provenance("torch", self.backend_desc,
                                     Path(model_dir) / "model.safetensors", model_dir,
                                     device=device, dtype="torch.bfloat16")

    def score_case(self, req: dict):
        from decider.model import collate
        from decider.systemone import assemble, unique_tokens
        from decider import temperature as TT

        d = self.d
        options = req.get("options") or {}
        independent = bool(options.get("independent", True))
        max_state_tokens = int(options.get("max_state_tokens", 32768))

        t0 = time.perf_counter()
        rqs, index, items = d._system_one_items(
            req["state"], req["questions"], independent=independent,
            max_state_tokens=max_state_tokens, layout="state_first",
            isolated=options.get("isolated"))
        build_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        T = TT.for_items(d.T, d.T_by_type, items)
        per = max(1, 65536 // max(len(it["ids"]) for it in items))
        rows_out = []
        flatp = []
        forwards = 0
        with torch.no_grad():
            for i in range(0, len(items), per):
                chunk = items[i:i + per]
                T_chunk = TT.item_slice(T, i, i + per)
                b = collate(chunk, d.m.tok.pad_token_id)
                lg = d.m.slot_logits(*[b[k].to(d.dev) for k in ("input_ids", "attention_mask", "slot_idx", "slot_batch", "nopts")])
                forwards += 1
                pr = TT.scaled_softmax(lg, TT.slot_temperatures(T_chunk, chunk)).cpu()
                off = 0
                for j, it in enumerate(chunk):
                    n_slots = len(it["slots"])
                    rows_out.append({
                        "ids": [int(x) for x in it["ids"]],
                        "slots": [int(x) for x in it["slots"]],
                        "nopts": [int(x) for x in it["nopts"]],
                        "types": list(it.get("types", [])),
                        "candidate_ids": candidate_ids_for(it["nopts"], self.letters),
                        "logits": row_letter_logits_from_full(lg[off:off + n_slots], it["nopts"]),
                    })
                    for k in range(n_slots):
                        flatp.append(pr[off + k].tolist())
                    off += n_slots
        score_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        answers = assemble(rqs, index, flatp)
        dists = dists_from_probs(rqs, index, flatp)
        assemble_ms = (time.perf_counter() - t2) * 1000.0
        usage = {"input_tokens": unique_tokens(items), "output_tokens": 0}
        return {
            "rows": rows_out, "answers": answers, "dists": dists, "usage": usage,
            "timing_ms": {"build": round(build_ms, 3), "score": round(score_ms, 3),
                          "assemble": round(assemble_ms, 3),
                          "total": round(build_ms + score_ms + assemble_ms, 3)},
            "prompt_tokens": [len(it["ids"]) for it in items],
            "forwards": forwards,
            "index": [[str(qid), str(kind), int(s), int(n)] for qid, kind, s, n in index],
            "question_types": {str(k): str(v["type"]) for k, v in rqs.items()},
        }


class GGUFOracle:
    backend_desc = "decider-ai GGUFEngine (n_seq_max=1, one prompt per llama_decode) + _system_one_items/assemble"

    def __init__(self, gguf_path: str, label: str | None = None, threads: int | None = None,
                 n_ctx: int = 40960, gpu_layers: int = 0):
        from decider.infer import Decider
        from decider.prompt import label_table
        self.d = Decider(gguf_path, device="cpu", gguf_options=dict(
            n_ctx=n_ctx, n_seq_max=1, n_gpu_layers=gpu_layers,
            n_threads=int(threads) if threads else None))
        self.eng = self.d.eng
        if self.eng.n_seq_max != 1:
            raise RuntimeError("GGUF oracle must run one prompt per decode (n_seq_max=1)")
        self.gguf_path = gguf_path
        self.backend = label or ("gguf-" + Path(gguf_path).name.lower().replace(".gguf", ""))
        self.letters = [int(x) for x in label_table(self.d.m.tok)[1]]
        self.provenance = provenance("gguf", self.backend_desc, gguf_path, Path(gguf_path).parent,
                                     device="cpu", dtype="GGUF llama.cpp")

    def score_case(self, req: dict):
        from decider.systemone import assemble, unique_tokens
        from decider import temperature as TT

        d = self.d
        options = req.get("options") or {}
        independent = bool(options.get("independent", True))
        max_state_tokens = int(options.get("max_state_tokens", 32768))

        t0 = time.perf_counter()
        rqs, index, items = d._system_one_items(
            req["state"], req["questions"], independent=independent,
            max_state_tokens=max_state_tokens, layout="state_first",
            isolated=options.get("isolated"))
        build_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        T = TT.for_items(d.T, d.T_by_type, items)
        f0 = int(self.eng.stats.get("forwards", 0))
        # Raw letter logits from one llama_decode per prompt (the exact GGUFEngine._decode path,
        # n_seq_max=1, memory cleared per call).
        raw_full = []  # list of [slots, 255] torch tensors, one per item
        for it in items:
            out = self.eng._decode([(it["ids"], it["slots"])])  # np.float32 [n_slots, 255]
            lg = torch.from_numpy(np.asarray(out, dtype=np.float32))
            if lg.shape[1] < 255:
                lg = torch.cat([lg, torch.full((lg.shape[0], 255 - lg.shape[1]), float("-inf"))], 1)
            nopts = torch.tensor([int(n) for n in it["nopts"]])
            lg = lg.masked_fill(torch.arange(255)[None, :] >= nopts[:, None], float("-inf"))
            raw_full.append(lg)
        # Match GGUFEngine.score_items: one tensor over all slots, then per-item split.
        lg_cat = torch.cat(raw_full, 0) if raw_full else torch.empty((0, 255))
        Tlist = TT.slot_temperatures(T, items)
        pr = TT.scaled_softmax(lg_cat, Tlist)
        off = 0
        rows_out = []
        flatp = []
        for k_item, it in enumerate(items):
            n_slots = len(it["slots"])
            sl = pr[off:off + n_slots]
            lg = raw_full[k_item]
            rows_out.append({
                "ids": [int(x) for x in it["ids"]],
                "slots": [int(x) for x in it["slots"]],
                "nopts": [int(x) for x in it["nopts"]],
                "types": list(it.get("types", [])),
                "candidate_ids": candidate_ids_for(it["nopts"], self.letters),
                "logits": row_letter_logits_from_full(lg, it["nopts"]),
            })
            for k in range(n_slots):
                flatp.append(sl[k].tolist())
            off += n_slots
        score_ms = (time.perf_counter() - t1) * 1000.0

        t2 = time.perf_counter()
        answers = assemble(rqs, index, flatp)
        dists = dists_from_probs(rqs, index, flatp)
        assemble_ms = (time.perf_counter() - t2) * 1000.0
        usage = {"input_tokens": unique_tokens(items), "output_tokens": 0}
        return {
            "rows": rows_out, "answers": answers, "dists": dists, "usage": usage,
            "timing_ms": {"build": round(build_ms, 3), "score": round(score_ms, 3),
                          "assemble": round(assemble_ms, 3),
                          "total": round(build_ms + score_ms + assemble_ms, 3)},
            "prompt_tokens": [len(it["ids"]) for it in items],
            "forwards": int(self.eng.stats.get("forwards", 0)) - f0,
            "index": [[str(qid), str(kind), int(s), int(n)] for qid, kind, s, n in index],
            "question_types": {str(k): str(v["type"]) for k, v in rqs.items()},
        }


class DecideGGUFOracle:
    """Literal pinned decide_gguf.py Choice-only cross-check (packed row, Choice T, ctx cap 1536)."""
    backend_desc = "pinned decide_gguf.py GGUFDecider (Choice-only, packed one row, Choice temperature, max_ctx_tokens=1536)"

    def __init__(self, gguf_path: str, script_path: str = DEFAULT_DECIDE_GGUF,
                 label: str | None = None, threads: int | None = None):
        spec = importlib.util.spec_from_file_location("pinned_decide_gguf", script_path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        self.mod = mod
        self.d = mod.GGUFDecider(gguf_path, folder=str(Path(gguf_path).parent), n_ctx=32768,
                                 n_gpu_layers=0, n_threads=threads)
        self.script_path = script_path
        self.gguf_path = gguf_path
        self.backend = label or ("decide_gguf-" + Path(gguf_path).name.lower().replace(".gguf", ""))
        cfg_path = Path(gguf_path).parent / "decider_config.json"
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.d.T = float(cfg.get("temperature", 1.0))
        self.d.T_by_type = {k: float(v) for k, v in (cfg.get("temperature_by_type") or {}).items()}
        from decider.prompt import label_table
        self.letters = [int(x) for x in label_table(self.d.tok)[1]]
        self.provenance = provenance("decide_gguf", self.backend_desc, gguf_path, Path(gguf_path).parent,
                                     device="cpu", dtype="GGUF llama.cpp (pinned decide_gguf.py)")

    def effective_config(self):
        cfg = json.loads((Path(self.gguf_path).parent / "decider_config.json").read_text(encoding="utf-8"))
        return {
            "temperature": float(cfg.get("temperature", 1.0)),
            "temperature_by_type": {k: float(v) for k, v in (cfg.get("temperature_by_type") or {}).items()},
            "isolated_levels": bool(cfg.get("isolated_levels", True)),
            "neutralize_none": bool(cfg.get("neutralize_none", False)),
            "layout": cfg.get("layout", "plain"),
        }

    def score_case(self, req: dict):
        from decider.infer import Example, Q, _NoShuffle
        from decider.prompt import MAX_OPTIONS, build
        from decider.systemone import render_state, render_question
        from decider import temperature as TT

        d = self.d
        for qid, spec in req["questions"].items():
            if spec.get("type", "choice") != "choice":
                raise ValueError(f"decide_gguf backend supports choice-only cases; {qid} is {spec.get('type')!r}")
        t0 = time.perf_counter()
        rqs = {qid: render_question(spec) for qid, spec in req["questions"].items()}
        qlist = [{"question": rq["question"], "options": list(rq["options"])} for rq in rqs.values()]
        item = build(Example(render_state(req["state"]), [Q(q["question"], q["options"], 0) for q in qlist]),
                     d.tok, _NoShuffle(), max_options=MAX_OPTIONS, max_ctx_tokens=1536)
        build_ms = (time.perf_counter() - t0) * 1000.0

        t1 = time.perf_counter()
        raw = d._slot_logits(item["ids"], item["slots"])  # np.float64 [n_slots, 255], one decode per prompt
        T = TT.for_types(d.T, d.T_by_type, ["choice"] * len(qlist))
        probs = []
        rows_out = []
        for k, (rq, n, t) in enumerate(zip(rqs.values(), item["nopts"], T if isinstance(T, list) else [T] * len(qlist))):
            lg = np.asarray(raw[k][:int(n)], dtype=np.float64) / float(t)
            p = np.exp(lg - lg.max()); p /= p.sum()
            probs.append(p.tolist())
        logits_full = torch.from_numpy(np.asarray(raw, dtype=np.float32))
        rows_out.append({
            "ids": [int(x) for x in item["ids"]],
            "slots": [int(x) for x in item["slots"]],
            "nopts": [int(x) for x in item["nopts"]],
            "types": ["choice"] * len(qlist),
            "candidate_ids": candidate_ids_for(item["nopts"], self.letters),
            "logits": row_letter_logits_from_full(logits_full, item["nopts"]),
        })
        score_ms = (time.perf_counter() - t1) * 1000.0
        qids = list(rqs)
        dists = {}
        decide_answers = []
        for k, (qid, rq) in enumerate(rqs.items()):
            p = probs[k]
            j = int(np.argmax(p))
            dists[qid] = {"type": "choice", "p": [float(x) for x in p], "argmax": j, "isolated": False}
            decide_answers.append({"choice": qlist[k]["options"][j], "confidence": float(p[j]),
                                   "probs": dict(zip(qlist[k]["options"], [float(x) for x in p]))})
        usage = {"input_tokens": len(item["ids"]), "output_tokens": 0}
        return {
            "rows": rows_out,
            "answers": {"decide_gguf": decide_answers},
            "dists": dists, "usage": usage,
            "timing_ms": {"build": round(build_ms, 3), "score": round(score_ms, 3),
                          "assemble": 0.0, "total": round(build_ms + score_ms, 3)},
            "prompt_tokens": [len(item["ids"])],
            "forwards": 1,
            "index": [[qid, "list", k, 1] for k, qid in enumerate(qids)],
            "question_types": {qid: "choice" for qid in qids},
        }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--backend", choices=["torch", "gguf", "decide_gguf"], required=True)
    ap.add_argument("--model", help="HF model directory for --backend torch")
    ap.add_argument("--gguf", help="GGUF file for --backend gguf or decide_gguf")
    ap.add_argument("--decide-gguf-script", default=DEFAULT_DECIDE_GGUF,
                    help="path to pinned decide_gguf.py for --backend decide_gguf")
    ap.add_argument("--label", default=None, help="backend label stored in the output (e.g. gguf-q8_0)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--indices", default=None, help="comma-separated 0-based case indices")
    ap.add_argument("--indices-file", default=None, help="JSON list / {\"indices\": [...]} / text list")
    ap.add_argument("--limit", type=int, default=0, help="first N selected cases (after indices)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--device", default="cpu", help="torch device (default cpu)")
    ap.add_argument("--n-ctx", type=int, default=40960)
    ap.add_argument("--gpu-layers", type=int, default=0)
    ap.add_argument("--verify", action="store_true",
                    help="also run Decider.system_one and assert identical 4-dp rounded answers")
    a = ap.parse_args(argv)

    indices = load_indices(a.indices, a.indices_file)
    cases = load_cases(a.cases, indices)
    if a.limit:
        cases = cases[:a.limit]
    if not cases:
        raise SystemExit("no cases selected")

    t_init = time.perf_counter()
    if a.backend == "torch":
        if not a.model:
            raise SystemExit("--model is required for --backend torch")
        oracle = TorchOracle(a.model, device=a.device, threads=a.threads, label=a.label)
        src = {"hf_dir": a.model, "revision": Path(a.model, "REVISION").read_text().strip()
               if Path(a.model, "REVISION").exists() else None}
    elif a.backend == "gguf":
        if not a.gguf:
            raise SystemExit("--gguf is required for --backend gguf")
        oracle = GGUFOracle(a.gguf, label=a.label, threads=a.threads, n_ctx=a.n_ctx,
                            gpu_layers=a.gpu_layers)
        src = {"gguf": str(a.gguf), "gguf_dir": str(Path(a.gguf).parent)}
    else:
        if not a.gguf:
            raise SystemExit("--gguf is required for --backend decide_gguf")
        oracle = DecideGGUFOracle(a.gguf, script_path=a.decide_gguf_script, label=a.label,
                                  threads=a.threads)
        src = {"gguf": str(a.gguf), "gguf_dir": str(Path(a.gguf).parent),
               "decide_gguf_script": a.decide_gguf_script}
    init_ms = (time.perf_counter() - t_init) * 1000.0
    print(f"[ref_decider] loaded {oracle.backend} in {init_ms:.1f} ms; running {len(cases)} cases",
          file=sys.stderr, flush=True)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    t_all = time.perf_counter()
    with open(out_path, "w", encoding="utf-8") as f:
        for n, (case_idx, req) in enumerate(cases):
            res = oracle.score_case(req)
            cfg = oracle.effective_config() if hasattr(oracle, "effective_config") else config_summary(oracle.d)
            rec = {
                "case_index": case_idx,
                "backend": oracle.backend,
                "source": src,
                "provenance": oracle.provenance,
                "config": cfg,
                "request_options": req.get("options") or {},
                "rows": res["rows"],
                "answers": res["answers"],
                "dists": res["dists"],
                "usage": res["usage"],
                "timing_ms": res["timing_ms"],
                "prompt_tokens": res["prompt_tokens"],
                "forwards": res["forwards"],
                "index": res["index"],
                "question_types": res["question_types"],
            }
            if a.verify:
                if a.backend == "decide_gguf":
                    raise SystemExit("--verify is not supported for --backend decide_gguf")
                opts = req.get("options") or {}
                expected = oracle.d.system_one(
                    req["state"], req["questions"],
                    independent=bool(opts.get("independent", True)),
                    max_state_tokens=int(opts.get("max_state_tokens", 32768)),
                    isolated=opts.get("isolated"))
                # Compares only the 4-decimal rounded answers produced by decider-ai assemble.
                if expected["answers"] != res["answers"]:
                    raise AssertionError(f"case {case_idx}: oracle readout differs from Decider.system_one")
            f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            if (n + 1) % 25 == 0 or n + 1 == len(cases):
                el = time.perf_counter() - t_all
                print(f"[ref_decider] {oracle.backend} {n + 1}/{len(cases)} cases, {el:.1f}s elapsed",
                      file=sys.stderr, flush=True)
    print(f"[ref_decider] wrote {out_path} ({out_path.stat().st_size} bytes) in {time.perf_counter() - t_all:.1f}s",
          file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
