#!/usr/bin/env python3
"""Re-score N cases from an oracle result file with llama.cpp variants (noise envelope).

Uses a low-level llama-cpp-python re-scorer (one row per decode, memory cleared each row,
logits gathered at the record slots from `candidate_ids`) and writes records in the normal
oracle JSONL format, recomputing `dists` and `answers` from the new logits with the
reference config (so diff.py's logits<->dists binding passes).

Variants are passed as `--variant key=value` (repeatable), changing only the named knobs:
  threads=N        context threads (base default 24)
  ubatch=N         n_ubatch (alias n_ubatch=N; base default 2048)
  fa=on|off|auto   flash-attn type (alias flash-attn=...)
  kv=f32|f16       KV cache type
  dequant-f16[=PATH]  use a dequantized-F16 GGUF copy at PATH (or --f16-model)
  default/base     keep base knobs (explicit CPU/GPU baseline variant)
`--gpu-layers N` is passed to llama_model_default_params (default 0 = CPU). GPU flags:
  --offload-token-embd       override token_embd buffer type to SYCL0 (otherwise llama.cpp
                             keeps the input embedding GET_ROWS on CPU)
  --reload-model-per-decode  load/free a fresh model per output-slot decode (SYCL workaround:
                             subsequent decodes return zero logits, and chunked prefill loses
                             all but the first output slot)
  --llama-log-dir DIR        write llama.cpp log per variant to DIR/<label>--<slug>.llama.log

Outputs one `<label>--<variant>.jsonl` per variant plus optional ref-subset slice in --out-dir.

Usage:
  python tools/systemone/noise_envelope.py \
    --ref out/gguf-q8_0-full.jsonl --indices 0,2,240,245,312,313,387,391,398,405 \
    --label v1-10 --out-dir out/noise --variant threads=8 --variant ubatch=64 --variant fa=off
"""
from __future__ import annotations

import argparse
import copy
import ctypes
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np

DEFAULT_MODEL = "/mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_variant(spec: str, base: dict, f16_default: str | None):
    ov = {}
    for part in spec.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
        else:
            k, v = part, None
        k = k.strip()
        if k in ("default", "base"):
            continue
        if k in ("threads", "t"):
            ov["threads"] = int(v)
        elif k in ("ubatch", "n_ubatch"):
            ov["ubatch"] = int(v)
        elif k in ("fa", "flash-attn", "flash_attn"):
            ov["fa"] = str(v).lower()
        elif k == "kv":
            ov["kv"] = str(v).lower()
        elif k in ("dequant-f16", "f16", "dequant_f16"):
            ov["f16"] = v or f16_default
            if not ov["f16"]:
                raise SystemExit("dequant-f16 variant requires a path (=PATH or --f16-model)")
        else:
            raise SystemExit(f"unknown variant key {k!r} in {spec!r}")
    cfg = dict(base)
    cfg.update(ov)
    if cfg.get("fa") not in ("on", "off", "auto"):
        raise SystemExit(f"fa must be on/off/auto, got {cfg.get('fa')!r}")
    if cfg.get("kv") not in ("f16", "f32"):
        raise SystemExit(f"kv must be f16/f32, got {cfg.get('kv')!r}")
    if cfg.get("f16") and not Path(cfg["f16"]).is_file():
        raise SystemExit(f"dequantized-F16 GGUF not found: {cfg['f16']}")
    return cfg


def variant_slug(spec: str) -> str:
    parts = []
    for part in spec.split(","):
        k, v = (part.split("=", 1) + [None])[:2] if "=" in part else (part, None)
        if k in ("dequant-f16", "f16", "dequant_f16"):
            parts.append("dequant-f16")
        elif k in ("ubatch", "n_ubatch"):
            parts.append(f"ubatch{v}")
        elif k in ("flash-attn", "flash_attn"):
            parts.append(f"fa{v}")
        else:
            parts.append(f"{k}{v}" if v is not None else k)
    return "_".join(parts).replace("/", "_")


class Rescorer:
    def __init__(self, model_path: str, threads: int, ubatch: int, fa: str, kv: str,
                 n_ctx: int = 40960, gpu_layers: int = 0, log_path: str | None = None,
                 offload_token_embd: bool = False):
        import llama_cpp as L
        self.L = L
        self._log_fh = None
        if log_path:
            self._log_fh = open(log_path, "w", encoding="utf-8", buffering=1)

            def _cb(level, text, data):
                try:
                    self._log_fh.write(text.decode("utf-8", "replace"))
                    self._log_fh.flush()
                except Exception:
                    pass
            self._quiet = L.llama_log_callback(_cb)
        else:
            self._quiet = L.llama_log_callback(lambda level, text, data: None)
        L.llama_log_set(self._quiet, ctypes.c_void_p(0))
        L.llama_backend_init()
        mp = L.llama_model_default_params()
        mp.n_gpu_layers = int(gpu_layers)
        self._override_keepalive = None
        if offload_token_embd:
            if int(gpu_layers) == 0:
                raise SystemExit("--offload-token-embd requires --gpu-layers != 0")
            libdir = Path(os.environ.get("LLAMA_CPP_LIB_PATH", ""))
            sycl_lib = ctypes.CDLL(str(libdir / "libggml-sycl.so"), mode=ctypes.RTLD_GLOBAL)
            fn = sycl_lib.ggml_backend_sycl_buffer_type
            fn.argtypes = [ctypes.c_int]
            fn.restype = ctypes.c_void_p
            sycl_buft = fn(0)
            if not sycl_buft:
                raise RuntimeError("could not get SYCL0 buffer type from libggml-sycl.so")

            class Override(ctypes.Structure):
                _fields_ = [("pattern", ctypes.c_char_p), ("buft", ctypes.c_void_p)]

            arr = (Override * 2)()
            arr[0].pattern = b"token_embd"
            arr[0].buft = sycl_buft
            arr[1].pattern = None
            arr[1].buft = None
            mp.tensor_buft_overrides = ctypes.cast(arr, ctypes.c_void_p)
            self._override_keepalive = (arr, sycl_lib, fn, sycl_buft)
        self.model = L.llama_model_load_from_file(os.fsencode(model_path), mp)
        if not self.model:
            raise RuntimeError(f"llama.cpp could not load {model_path}")
        cp = L.llama_context_default_params()
        cp.n_ctx = n_ctx
        cp.n_batch = n_ctx
        cp.n_ubatch = min(int(ubatch), n_ctx)
        cp.n_seq_max = 1
        cp.kv_unified = True
        cp.n_threads = cp.n_threads_batch = int(threads)
        cp.flash_attn_type = {
            "auto": L.LLAMA_FLASH_ATTN_TYPE_AUTO,
            "on": L.LLAMA_FLASH_ATTN_TYPE_ENABLED,
            "off": L.LLAMA_FLASH_ATTN_TYPE_DISABLED,
        }[fa]
        cp.type_k = cp.type_v = {"f16": L.GGML_TYPE_F16, "f32": L.GGML_TYPE_F32}[kv]
        self.ctx = L.llama_init_from_model(self.model, cp)
        if not self.ctx:
            raise RuntimeError("llama.cpp could not create context")
        self.n_ctx = n_ctx
        self.n_vocab = L.llama_vocab_n_tokens(L.llama_model_get_vocab(self.model))
        self.batch = L.llama_batch_init(n_ctx, 0, 1)

    def close(self):
        L = self.L
        try:
            if getattr(self, "batch", None):
                L.llama_batch_free(self.batch)
            if getattr(self, "ctx", None):
                L.llama_free(self.ctx)
            if getattr(self, "model", None):
                L.llama_model_free(self.model)
        except Exception:
            pass
        self.batch = self.ctx = self.model = None
        if getattr(self, "_log_fh", None):
            try:
                self._log_fh.close()
            except Exception:
                pass
            self._log_fh = None

    def score_row(self, ids, slots, candidate_ids):
        L, b = self.L, self.batch
        if len(ids) > self.n_ctx:
            raise ValueError(f"prompt row {len(ids)} tokens exceeds n_ctx {self.n_ctx}")
        L.llama_memory_clear(L.llama_get_memory(self.ctx), True)
        want = set(int(s) for s in slots)
        for i, t in enumerate(ids):
            b.token[i] = int(t)
            b.pos[i] = i
            b.n_seq_id[i] = 1
            b.seq_id[i][0] = 0
            b.logits[i] = 1 if i in want else 0
        b.n_tokens = len(ids)
        rc = L.llama_decode(self.ctx, b)
        if rc != 0:
            raise RuntimeError(f"llama_decode returned {rc}")
        # Use the contiguous logits block in token-position order (positive
        # llama_get_logits_ith indices rely on ctx->output_ids, which can be stale
        # across memory_clear calls on the SYCL backend).
        ptr = ctypes.cast(L.llama_get_logits(self.ctx), ctypes.POINTER(ctypes.c_float))
        block = np.ctypeslib.as_array(ptr, shape=(len(slots), self.n_vocab))
        order = sorted(range(len(slots)), key=lambda k: int(slots[k]))
        rank = {idx: rk for rk, idx in enumerate(order)}
        out = []
        for idx, cids in enumerate(candidate_ids):
            row = block[rank[idx]]
            out.append([float(row[int(j)]) for j in cids])
        return out


def recompute_dists_answers(rec: dict):
    """Update dists and answers from rec['rows'][*]['logits'] using record config."""
    import torch
    from decider import temperature as TT
    from decider.systemone import combine_isolated, format_answer
    cfg = rec.get("config") or {}
    (T, by_type), (T_schema, m_schema) = TT.from_config(cfg)
    if bool(cfg.get("schema_first")) or cfg.get("layout") == "schema_first" or cfg.get("system_one_layout") == "schema_first":
        T, by_type = T_schema, m_schema
    items = [{"slots": row["slots"], "nopts": row["nopts"],
              "types": row.get("types") if isinstance(row.get("types"), list) else None}
             for row in rec["rows"]]
    slot_temps = TT.slot_temperatures(TT.for_items(T, by_type, items), items)
    flat = []
    for row in rec["rows"]:
        for k in range(len(row["slots"])):
            flat.append(np.asarray(row["logits"][k], dtype=np.float32))
    qtypes = rec.get("question_types") or {}

    def temp_at(slot):
        return float(slot_temps[slot] if isinstance(slot_temps, (list, tuple)) else slot_temps)

    def softmax32(lg, temp):
        t = torch.tensor(np.asarray(lg, dtype=np.float32)[None, :], dtype=torch.float32)
        return TT.scaled_softmax(t, float(temp))[0].tolist()

    new_dists = {}
    new_answers = dict(rec.get("answers") or {})
    for qid, kind, s, n in rec["index"]:
        typ = qtypes.get(qid, "choice")
        if typ == "bool":
            typ = "noul"
        orig_ans = (rec.get("answers") or {}).get(qid)
        if orig_ans is None:
            raise RuntimeError(f"case {rec.get('case_index')} question {qid}: original answer missing")
        orig_type = orig_ans.get("type", typ)
        if kind == "iso":
            fits = [float(softmax32(flat[s + j], temp_at(s + j))[1]) for j in range(n)]
            p, mass = combine_isolated(fits)
            new_dists[qid] = {"type": orig_type, "p": [float(x) for x in p],
                              "argmax": int(np.argmax(p)), "level_fit": fits, "isolated": True}
            legend = orig_ans.get("legend") or {str(i): str(i) for i in range(n)}
            rq = {"type": "score", "names": list(range(n)), "options": [str(i) for i in range(n)],
                  "legend": [legend[str(i)] for i in range(n)], "question": "", "isolated": True}
            ans = format_answer(rq, p)
            ans["type"] = "score"
            ans["level_fit"] = {str(j): round(float(x), 4) for j, x in enumerate(fits)}
            ans["fit_mass"] = round(float(mass), 4)
            new_answers[qid] = ans
        else:
            p = softmax32(flat[s], temp_at(s))
            new_dists[qid] = {"type": orig_type, "p": [float(x) for x in p],
                              "argmax": int(np.argmax(p)), "isolated": False}
            if orig_type == "choice":
                names = list((orig_ans.get("probabilities") or {}).keys())
                if len(names) != len(p):
                    raise RuntimeError(f"case {rec.get('case_index')} {qid}: option names mismatch")
                rq = {"type": "choice", "names": names, "options": names, "legend": None, "question": ""}
            elif orig_type == "noul":
                rq = {"type": "noul", "names": [False, True], "options": ["no", "yes"], "legend": None, "question": ""}
            elif orig_type == "score":
                legend = orig_ans.get("legend") or {str(i): str(i) for i in range(len(p))}
                rq = {"type": "score", "names": list(range(len(p))),
                      "options": [str(i) for i in range(len(p))],
                      "legend": [legend[str(i)] for i in range(len(p))], "question": ""}
            else:
                raise RuntimeError(f"unknown answer type {orig_type!r}")
            new_answers[qid] = format_answer(rq, p)
    rec["dists"] = new_dists
    rec["answers"] = new_answers


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True, help="oracle result JSONL to re-score")
    ap.add_argument("--indices", default="", help="comma-separated case_index list (default first --limit)")
    ap.add_argument("--limit", type=int, default=10)
    ap.add_argument("--model", default=DEFAULT_MODEL, help="base GGUF path")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--variant", action="append", default=[],
                    help="variant spec, e.g. threads=8 / ubatch=64 / fa=off / kv=f32 / dequant-f16=PATH")
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--fa", default="auto")
    ap.add_argument("--kv", default="f16")
    ap.add_argument("--f16-model", default=None)
    ap.add_argument("--dequant-f16", default=None, help="add/use a dequantized-F16 GGUF variant at PATH")
    ap.add_argument("--gpu-layers", type=int, default=0)
    ap.add_argument("--n-ctx", type=int, default=40960)
    ap.add_argument("--write-ref-subset", action="store_true")
    ap.add_argument("--llama-log-dir", default=None,
                    help="write llama.cpp stderr/log for each variant to <dir>/<label>--<slug>.llama.log")
    ap.add_argument("--offload-token-embd", action="store_true",
                    help="override token_embd buffer type to SYCL0 (otherwise llama.cpp keeps input embedding on CPU)")
    ap.add_argument("--reload-model-per-decode", action="store_true",
                    help="load/free a fresh model per output slot decode (workaround for SYCL zero logits after first decode when token_embd is overridden, and missing logits for later outputs when chunked prefill splits a row across ubatches)")
    a = ap.parse_args(argv)

    variants = list(a.variant)
    if a.dequant_f16:
        variants.append(f"dequant-f16={a.dequant_f16}")
    if not variants:
        ap.error("at least one --variant (or --dequant-f16 PATH) is required")
    recs = {}
    with open(a.ref, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[int(r["case_index"])] = r
    if a.indices:
        wanted = [int(x) for x in a.indices.split(",") if x.strip() != ""]
    else:
        wanted = sorted(recs)[:a.limit]
    for ci in wanted:
        if ci not in recs:
            raise SystemExit(f"case_index {ci} not found in {a.ref}")
    ref_shas = set()
    for ci in wanted:
        prov = recs[ci].get("provenance")
        if not isinstance(prov, dict) or not prov.get("model_sha256"):
            raise SystemExit(f"reference case {ci}: missing provenance.model_sha256")
        ref_shas.add(str(prov["model_sha256"]))
    if len(ref_shas) != 1:
        raise SystemExit(f"reference provenance.model_sha256 is not unique: {sorted(ref_shas)}")
    ref_model_sha = next(iter(ref_shas))
    base = {"threads": a.threads, "ubatch": a.ubatch, "fa": a.fa, "kv": a.kv,
            "f16": a.f16_model, "gpu_layers": a.gpu_layers}
    label = a.label or Path(a.ref).stem
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if a.write_ref_subset:
        sub = out_dir / f"{label}--ref-subset.jsonl"
        with open(sub, "w", encoding="utf-8") as f:
            for ci in wanted:
                f.write(json.dumps(recs[ci], ensure_ascii=False, separators=(",", ":")) + "\n")
    manifest = {"ref": str(Path(a.ref).resolve()), "label": label, "indices": wanted,
                "base_model": str(Path(a.model).resolve()), "variants": []}
    for spec in variants:
        cfg = parse_variant(spec, base, a.f16_model)
        model_path = cfg["f16"] or a.model
        slug = variant_slug(spec)
        print(f"[noise_envelope] variant {spec} ({slug}) model={model_path} "
              f"threads={cfg['threads']} ubatch={cfg['ubatch']} fa={cfg['fa']} kv={cfg['kv']} "
              f"gpu_layers={cfg['gpu_layers']}", flush=True)
        log_path = None
        if a.llama_log_dir:
            log_dir = Path(a.llama_log_dir)
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = str(log_dir / f"{label}--{slug}.llama.log")
            Path(log_path).write_text("", encoding="utf-8")
        out_path = out_dir / f"{label}--{slug}.jsonl"
        try:
            model_sha = sha256_file(Path(model_path))
        except OSError as e:
            raise SystemExit(f"cannot read model file {model_path}: {e}")
        if not cfg["f16"] and model_sha != ref_model_sha:
            raise SystemExit(
                f"model sha256 mismatch for variant {spec!r}: --model {model_path} has sha256 {model_sha}, "
                f"reference provenance.model_sha256 is {ref_model_sha} (dequant-f16 variants record their own sha)")

        first_log_flag = [True]

        def make_rs(with_log):
            return Rescorer(model_path, threads=cfg["threads"], ubatch=cfg["ubatch"], fa=cfg["fa"],
                            kv=cfg["kv"], n_ctx=a.n_ctx, gpu_layers=cfg["gpu_layers"],
                            log_path=(log_path if with_log else None),
                            offload_token_embd=a.offload_token_embd)

        def process_case(rs, ci, load_ms_case):
            rec = copy.deepcopy(recs[ci])
            t0 = time.perf_counter()
            new_rows = []
            load_total = load_ms_case
            for row in rec["rows"]:
                if "candidate_ids" not in row:
                    raise RuntimeError(f"case {ci}: row missing candidate_ids")
                if a.reload_model_per_decode:
                    # One fresh model and one output slot per decode: SYCL with the
                    # token_embd override returns zero logits on subsequent decodes, and
                    # chunked prefill (ubatch=64) loses all but the first output row when
                    # a row has several output slots.
                    new_logits = []
                    for slot, cids in zip(row["slots"], row["candidate_ids"]):
                        t_l = time.perf_counter()
                        rs_row = make_rs(first_log_flag[0])
                        first_log_flag[0] = False
                        load_total += (time.perf_counter() - t_l) * 1000.0
                        try:
                            new_logits.append(rs_row.score_row(row["ids"], [slot], [cids])[0])
                        finally:
                            rs_row.close()
                else:
                    new_logits = rs.score_row(row["ids"], row["slots"], row["candidate_ids"])
                nrow = copy.deepcopy(row)
                nrow["logits"] = new_logits
                new_rows.append(nrow)
            score_ms = (time.perf_counter() - t0) * 1000.0
            load_ms_case = load_total
            rec["rows"] = new_rows
            recompute_dists_answers(rec)
            prov = dict(rec.get("provenance") or {})
            prov.pop("stamped", None)
            # Device/backend live under `noise` only: never keep the reference oracle's CPU device here.
            prov.pop("device", None)
            prov.pop("dtype", None)
            if cfg["f16"]:
                prov["model_file"] = str(Path(model_path).resolve())
                prov["model_sha256"] = model_sha
            rec["provenance"] = prov
            rec["timing_ms"] = {"build": 0.0, "score": round(score_ms, 3),
                                "assemble": 0.0, "total": round(score_ms, 3)}
            rec["noise"] = {
                "generator": "tools/systemone/noise_envelope.py", "label": label,
                "variant": spec, "variant_slug": slug,
                "base_model": str(Path(a.model).resolve()),
                "model_file": str(Path(model_path).resolve()),
                "model_sha256": model_sha,
                "params": {"threads": cfg["threads"], "n_ubatch": min(cfg["ubatch"], a.n_ctx),
                           "flash_attn_type": cfg["fa"], "kv_type": cfg["kv"],
                           "n_gpu_layers": cfg["gpu_layers"], "n_ctx": a.n_ctx,
                           "offload_token_embd": bool(a.offload_token_embd),
                           "reload_model_per_decode": bool(a.reload_model_per_decode)},
                "device": ("cpu" if int(cfg["gpu_layers"]) == 0 else "gpu:SYCL0"),
                "backend": ("llama.cpp CPU" if int(cfg["gpu_layers"]) == 0 else "llama.cpp SYCL"),
                "llama_cpp_lib_path": os.environ.get("LLAMA_CPP_LIB_PATH"),
                "oneapi_device_selector": os.environ.get("ONEAPI_DEVICE_SELECTOR"),
                "llama_log": log_path,
                "load_ms": round(load_ms_case, 1),
            }
            return rec

        if a.reload_model_per_decode:
            with open(out_path, "w", encoding="utf-8") as f:
                for ci in wanted:
                    rec = process_case(None, ci, 0.0)
                    f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                    f.flush()
        else:
            t_load = time.perf_counter()
            rs = make_rs(True)
            load_ms = (time.perf_counter() - t_load) * 1000.0
            try:
                with open(out_path, "w", encoding="utf-8") as f:
                    for ci in wanted:
                        rec = process_case(rs, ci, load_ms)
                        f.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
                        f.flush()
            finally:
                rs.close()
        manifest["variants"].append({"variant": spec, "slug": slug, "output": str(out_path),
                                     "params": cfg, "model_sha256": model_sha})
        print(f"[noise_envelope] wrote {out_path} ({len(wanted)} cases)", flush=True)
    (out_dir / f"{label}--manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
