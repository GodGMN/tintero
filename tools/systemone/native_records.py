#!/usr/bin/env python3
"""Produce native System One records in the ``ref_decider`` oracle JSONL format.

For each oracle record (``--oracle``) the matching request from ``--cases`` is
run through the generic API (``handle_systemone``) with the Decider adapter
and ``NativeBackend`` over the engine's SCORE transport.  The tool verifies
that the planned rows (ids, slots, candidate_ids) match the oracle, replaces
the row logits with the native logits, recomputes per-question ``dists`` from
those logits with the adapter's temperatures/isolation rules, and stores the
served ``answers``.  The model/config provenance is checked against the
oracle before recording so Q4_K_M can never be compared with a Q8_0 record.
With ``--resume``, existing records must match the current run's provenance
(engine commit, model/config hashes and template identity); on any mismatch
the tool refuses to resume and leaves the existing file untouched.

Usage::

    python tools/systemone/native_records.py \\
        --engine build-sycl/tintero-qwen4-sycl \\
        --model <model-dir>/decider-2b-v12-Q8_0.gguf \\
        --model-dir <model-dir> \\
        --cases /path/cases-v1.jsonl \\
        --oracle /path/gguf-q8_0-full.jsonl \\
        --out /tmp/native-sycl-q8_0-full.jsonl \\
        --backend sycl --max-context 32768 --engine-arg=--cache-mib --engine-arg=4096 \\
        --engine-arg=--preload-projections
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve.systemone.adapters.decider import DeciderAdapter, combine_isolated  # noqa: E402
from serve.systemone.api import handle_systemone  # noqa: E402
from serve.systemone.backend import DecisionBackend  # noqa: E402
from serve.systemone.native_backend import NativeBackend, StdioTransport  # noqa: E402
from serve.systemone.registry import ModelRegistry  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        head = subprocess.check_output(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
            text=True, stderr=subprocess.DEVNULL,
        ).strip()
        return head + ("-dirty" if status else "")
    except Exception:
        return "unknown"


def engine_label(backend: str, engine: Path) -> str:
    if backend == "sycl":
        return "tintero-qwen4-sycl"
    if backend == "hip":
        return "tintero-hip"
    return Path(engine).name


def resolve_device(requested: str | None, info: dict, stderr: str) -> str:
    if requested:
        return requested
    for line in stderr.splitlines():
        match = re.match(r"SYCL (?:Intel GPU|CPU) (.+?) backend=", line)
        if match:
            return match.group(1).strip()
    device = info.get("device")
    return str(device) if device else "unknown"


def build_native_provenance(*, engine: str, engine_commit: str, device: str, backend: str,
                            model_file: Path, model_sha256: str, config_sha256: str,
                            template_source: Path, template_source_sha256: str | None = None) -> dict:
    if template_source_sha256 is None:
        template_source_sha256 = sha256_file(Path(template_source))
    return {
        "engine": engine,
        "engine_commit": engine_commit,
        "device": device,
        "backend": backend,
        "model_file": str(Path(model_file).resolve()),
        "model_sha256": model_sha256,
        "config_sha256": config_sha256,
        "template_source": {
            "file": str(Path(template_source).resolve()),
            "sha256": template_source_sha256,
        },
    }


def apply_native_metadata(record: dict, provenance: dict, model_file: Path, model_dir: Path) -> None:
    """Replace inherited oracle/template metadata; logits/answers are untouched."""
    record["provenance"] = copy.deepcopy(provenance)
    record["source"] = {
        "gguf": str(Path(model_file).resolve()),
        "gguf_dir": str(Path(model_dir).resolve()),
    }


class PlanCaptureBackend(DecisionBackend):
    """Plan-only backend for --http mode: captures the ScoreRequest, returns zeros.

    Used only to run the same validation/planning path as the server and verify
    that the rows match the oracle; the real logits come from the HTTP response.
    """

    def __init__(self, max_context: int):
        self.max_context = max_context
        self.requests: list = []

    def score(self, request):
        self.requests.append(request)
        return [[[0.0 for _ in candidates] for candidates in row.candidate_ids]
                for row in request.rows]

    def describe(self):
        return {"name": "plan-capture", "simulated": True, "max_context": self.max_context}


def http_post(url: str, body: dict, timeout: float):
    base = url.rstrip("/")
    endpoint = base if base.endswith("/v1/systemone") else base + "/v1/systemone"
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(endpoint, data=data, method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = resp.status
            raw = resp.read()
    except urllib.error.HTTPError as exc:
        status = exc.code
        raw = exc.read()
    except Exception as exc:
        raise RuntimeError(f"HTTP POST {endpoint} failed: {type(exc).__name__}: {exc}") from None
    try:
        payload = json.loads(raw.decode("utf-8"))
    except Exception:
        raise RuntimeError(f"HTTP POST {endpoint} returned status {status} with invalid JSON: "
                           f"{raw[:500]!r}") from None
    return status, payload


def http_model_entry(url: str, timeout: float, model_id: str = "decider-2b") -> dict:
    base = url.rstrip("/")
    models_url = base[:-len("/v1/systemone")] + "/v1/models" if base.endswith("/v1/systemone") else base + "/v1/models"
    try:
        with urllib.request.urlopen(models_url, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        raise RuntimeError(f"GET {models_url} failed: {type(exc).__name__}: {exc}") from None
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        raise RuntimeError(f"{models_url} returned no data list")
    for entry in entries:
        if isinstance(entry, dict) and entry.get("id") == model_id:
            return entry
    raise RuntimeError(f"{models_url} has no entry for model {model_id!r}")


def http_verify_model_sha(url: str, timeout: float, model_id: str,
                          expected_sha256: str) -> dict:
    """Return the /v1/models entry after checking backend.model_sha256 matches the local model."""
    entry = http_model_entry(url, timeout, model_id)
    backend = entry.get("backend")
    backend = backend if isinstance(backend, dict) else {}
    got = backend.get("model_sha256")
    if not isinstance(got, str) or got.lower() != str(expected_sha256).lower():
        raise RuntimeError(
            f"server model_sha256 for {model_id!r} is {got!r}, expected local model_sha256 "
            f"{expected_sha256}; refusing to stamp provenance")
    return entry


def http_resolve_device(url: str, timeout: float) -> str:
    try:
        desc = http_model_entry(url, timeout).get("backend") or {}
        dev = desc.get("device") if isinstance(desc, dict) else None
        if isinstance(dev, str) and dev:
            return dev
    except Exception:
        pass
    return "unknown"


def validate_resume_provenance(records: list[dict], expected: dict) -> None:
    """Refuse --resume when any existing record came from a different run."""
    expected_tpl = expected.get("template_source")
    expected_tpl = expected_tpl if isinstance(expected_tpl, dict) else {}
    for rec in records:
        prov = rec.get("provenance")
        prov = prov if isinstance(prov, dict) else {}
        mismatches = []
        for key in ("engine_commit", "model_sha256", "config_sha256"):
            if prov.get(key) != expected.get(key):
                mismatches.append(f"{key}: record={prov.get(key)!r} current={expected.get(key)!r}")
        old_tpl = prov.get("template_source")
        old_tpl = old_tpl if isinstance(old_tpl, dict) else {}
        for key in ("file", "sha256"):
            if old_tpl.get(key) != expected_tpl.get(key):
                mismatches.append(
                    f"template_source.{key}: record={old_tpl.get(key)!r} "
                    f"current={expected_tpl.get(key)!r}")
        if mismatches:
            raise RuntimeError(
                f"refusing to resume: case {rec.get('case_index')} provenance does not match "
                f"the current run (" + "; ".join(mismatches) + ")")


class CaptureBackend(DecisionBackend):
    def __init__(self, inner: DecisionBackend):
        self.inner = inner
        self.results: list = []
        self.score_ms: list[float] = []

    def score(self, request):
        started = time.perf_counter()
        result = self.inner.score(request)
        self.score_ms.append((time.perf_counter() - started) * 1000.0)
        self.results.append(result)
        return result

    def describe(self):
        return self.inner.describe()


def clean_env(extra: dict[str, str]) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    env.update(extra)
    return env


def resolve_record_temperatures(cfg: dict, rows: list[dict], TT):
    """Per-slot temperatures via the row-aware TT.for_items/slot_temperatures path."""
    (T, m), (T_schema, m_schema) = TT.from_config(cfg or {})
    if (bool(cfg.get("schema_first")) or cfg.get("layout") == "schema_first"
            or cfg.get("system_one_layout") == "schema_first"):
        T, m = T_schema, m_schema
    items = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            raise RuntimeError(f"row {idx} is not an object")
        slots = row.get("slots")
        nopts = row.get("nopts")
        if not isinstance(slots, list) or not isinstance(nopts, list):
            raise RuntimeError(f"row {idx} missing slots/nopts lists")
        types = row.get("types")
        items.append({
            "slots": slots,
            "nopts": nopts,
            "types": types if isinstance(types, list) else None,
        })
    return TT.slot_temperatures(TT.for_items(T, m, items), items)


def reference_distributions(record: dict):
    """Recompute dists p (and isolated level_fit) exactly as tools/systemone/diff.py does.

    diff.py binds test dists to logits with the reference decider torch
    float32 scaled_softmax and combine_isolated; using the same arithmetic
    here keeps max |Δp| <= 1e-6.  Requires the venv with torch/decider.
    """
    import numpy as np
    import torch
    from decider import temperature as TT
    from decider.systemone import combine_isolated as ref_combine

    cfg = record.get("config") or {}
    flat_logits = []
    for row in record["rows"]:
        for logits in row["logits"]:
            flat_logits.append(np.asarray(logits, dtype=np.float32))
    slot_temps = resolve_record_temperatures(cfg, record["rows"], TT)

    def temp_at(slot: int) -> float:
        if isinstance(slot_temps, (list, tuple)):
            return float(slot_temps[slot])
        return float(slot_temps)

    out = {}

    def p_torch(lg, temp):
        t = torch.tensor(np.asarray(lg, dtype=np.float32)[None, :], dtype=torch.float32)
        return TT.scaled_softmax(t, float(temp))[0].tolist()

    for entry in record["index"]:
        qid, kind, s, n = entry
        qkey = str(qid)
        if kind == "iso":
            fits = []
            for j in range(n):
                p = p_torch(flat_logits[s + j], temp_at(s + j))
                if len(p) < 2:
                    raise RuntimeError(f"isolated row {s + j} has fewer than 2 logits")
                fits.append(float(p[1]))
            p, _mass = ref_combine(fits)
            out[qkey] = ([float(x) for x in p], fits)
        else:
            out[qkey] = ([float(x) for x in p_torch(flat_logits[s], temp_at(s))], None)
    return out


def apply_reference_dists(record: dict) -> None:
    ref = reference_distributions(record)
    for qkey, (p, fits) in ref.items():
        d = record["dists"][qkey]
        d["p"] = p
        d["argmax"] = int(max(range(len(p)), key=lambda k: p[k]))
        if fits is not None:
            d["level_fit"] = fits
        else:
            d.pop("level_fit", None)


def repair_file(path: Path) -> int:
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for record in records:
        apply_reference_dists(record)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record) + "\n")
    tmp.replace(path)
    return len(records)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repair-dists", type=Path, default=None,
                        help="recompute dists p from already recorded logits and rewrite the JSONL in place")
    parser.add_argument("--engine", type=Path)
    parser.add_argument("--http", default=None, metavar="URL",
                        help="POST each case to a running serve.server (/v1/systemone) instead of spawning the engine; "
                             "requires TINTERO_SYSTEMONE_INCLUDE_LOGITS=1 on the server")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--model-dir", type=Path)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--oracle", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--backend", default=None)
    parser.add_argument("--engine-label", default=None)
    parser.add_argument("--engine-commit", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--max-context", type=int, default=32768)
    parser.add_argument("--timeout", type=float, default=3600.0)
    parser.add_argument("--engine-arg", action="append", default=[])
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--allow-adapter-dists", action="store_true",
                        help="allow falling back to the adapter's Python softmax when torch/decider "
                             "is unavailable (recorded in provenance)")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--record-backend", default=None)
    parser.add_argument("--progress-every", type=int, default=1)
    args = parser.parse_args()

    if args.repair_dists is not None:
        count = repair_file(args.repair_dists)
        print(f"repaired {count} records in {args.repair_dists}")
        return 0
    required = ["model", "model_dir", "cases", "oracle", "out"]
    if args.http is None:
        required.insert(0, "engine")
    for name in required:
        if getattr(args, name) is None:
            parser.error(f"--{name.replace('_', '-')} is required unless --repair-dists is used")
    if args.backend is None:
        args.backend = "hip" if args.http is not None else "sycl"

    model_sha = sha256_file(args.model)
    template_sha = sha256_file(args.oracle)
    cases = [json.loads(line) for line in args.cases.read_text().splitlines() if line.strip()]
    oracle_records = [json.loads(line) for line in args.oracle.read_text().splitlines() if line.strip()]
    if args.limit:
        oracle_records = oracle_records[: args.limit]

    adapter = DeciderAdapter(str(args.model_dir))
    if adapter.config_sha256 is None:
        raise SystemExit("adapter has no config_sha256")
    for rec in oracle_records:
        prov = rec.get("provenance") or {}
        if prov.get("model_sha256") != model_sha:
            raise SystemExit(
                f"oracle case {rec['case_index']} model_sha256 {prov.get('model_sha256')} != model {model_sha}")
        if prov.get("config_sha256") != adapter.config_sha256:
            raise SystemExit(
                f"oracle case {rec['case_index']} config_sha256 {prov.get('config_sha256')} "
                f"!= adapter {adapter.config_sha256}")

    existing_records: list[dict] = []
    existing: set[int] = set()
    if args.resume and args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                rec = json.loads(line)
                existing_records.append(rec)
                existing.add(rec["case_index"])
    mode = "a" if args.resume else "w"
    env_extra = dict(pair.split("=", 1) for pair in args.env)
    env = clean_env(env_extra)
    record_backend = args.record_backend or (
        f"native-{args.backend}-http" if args.http is not None else f"native-{args.backend}-score")

    orig_plan = adapter.plan
    plans: list = []

    def plan(request):
        result = orig_plan(request)
        plans.append(result)
        return result

    adapter.plan = plan  # type: ignore[method-assign]
    registry = ModelRegistry().register("decider-2b", lambda: adapter)

    def verify_plan(ci: int, sr, rec: dict) -> None:
        orows = rec["rows"]
        if len(orows) != len(sr.rows):
            raise RuntimeError(f"case {ci}: row count {len(sr.rows)} != oracle {len(orows)}")
        for j, (prow, orow) in enumerate(zip(sr.rows, orows)):
            pids = list(sr.prefix_ids) + list(prow.suffix_ids)
            if pids != orow["ids"]:
                raise RuntimeError(f"case {ci} row {j}: planned ids differ from oracle")
            if list(prow.slots) != orow["slots"]:
                raise RuntimeError(f"case {ci} row {j}: planned slots differ from oracle")
            if [list(c) for c in prow.candidate_ids] != orow["candidate_ids"]:
                raise RuntimeError(f"case {ci} row {j}: planned candidate_ids differ from oracle")

    def verify_logits(ci: int, sr, logits) -> None:
        if not isinstance(logits, list) or len(logits) != len(sr.rows):
            raise RuntimeError(f"case {ci}: logits row count mismatch")
        for j, (row_logits, row) in enumerate(zip(logits, sr.rows)):
            if not isinstance(row_logits, list) or len(row_logits) != len(row.slots):
                raise RuntimeError(f"case {ci} row {j}: logits slot count mismatch")
            for s, (slot_logits, candidates) in enumerate(zip(row_logits, row.candidate_ids)):
                if not isinstance(slot_logits, list) or len(slot_logits) != len(candidates):
                    raise RuntimeError(f"case {ci} row {j} slot {s}: logits candidate count mismatch")

    def write_record(output, rec: dict, ci: int, sr, ps, logits, payload: dict,
                     score_ms: float, elapsed_ms: float, progress: dict) -> None:
        record = copy.deepcopy(rec)
        record["backend"] = record_backend
        apply_native_metadata(record, progress["provenance"], args.model, args.model_dir)
        for j, row in enumerate(record["rows"]):
            row["logits"] = logits[j]
        probs = adapter.read_probabilities(ps, logits)
        dists = {}
        for qid, kind, s, n in ps.index:
            qkey = str(qid)
            d = copy.deepcopy(record["dists"][qkey])
            if kind == "iso":
                fit = [float(probs[s + j][1]) for j in range(n)]
                p, _mass = combine_isolated(fit)
                d["p"] = [float(x) for x in p]
                d["argmax"] = int(max(range(len(p)), key=lambda k: p[k]))
                d["level_fit"] = fit
            else:
                p = [float(x) for x in probs[s]]
                d["p"] = p
                d["argmax"] = int(max(range(len(p)), key=lambda k: p[k]))
                d.pop("level_fit", None)
            dists[qkey] = d
        record["dists"] = dists
        try:
            apply_reference_dists(record)
        except ImportError as exc:
            if not args.allow_adapter_dists:
                raise RuntimeError(
                    "apply_reference_dists requires torch/decider (use the venv-ref interpreter); "
                    "pass --allow-adapter-dists to record adapter Python-softmax dists instead"
                ) from exc
            record["provenance"]["dists_source"] = "adapter (--allow-adapter-dists)"
        record["answers"] = payload["answers"]
        record["usage"] = payload.get("usage", record.get("usage"))
        record["timing_ms"] = {
            "score": round(score_ms, 3),
            "total": round(elapsed_ms, 3),
        }
        output.write(json.dumps(record) + "\n")
        output.flush()
        progress["done"] += 1
        done = progress["done"]
        if args.progress_every and (done % args.progress_every == 0):
            print(f"case {ci}: rows={len(sr.rows)} score_ms={score_ms:.1f} "
                  f"total_ms={elapsed_ms:.1f}", flush=True)

    done = 0
    progress = {"done": 0}
    if args.http is not None:
        http_entry = None
        if args.device:
            device = args.device
        else:
            http_entry = http_verify_model_sha(args.http, args.timeout, "decider-2b", model_sha)
            backend_desc = http_entry.get("backend")
            backend_desc = backend_desc if isinstance(backend_desc, dict) else {}
            dev = backend_desc.get("device")
            device = dev if isinstance(dev, str) and dev else "unknown"
        provenance = build_native_provenance(
            engine=args.engine_label or engine_label(args.backend, Path("http")),
            engine_commit=args.engine_commit or git_commit(),
            device=device,
            backend=args.backend,
            model_file=args.model,
            model_sha256=model_sha,
            config_sha256=adapter.config_sha256,
            template_source=args.oracle,
            template_source_sha256=template_sha,
        )
        if existing_records:
            validate_resume_provenance(existing_records, provenance)
        if http_entry is None:
            http_verify_model_sha(args.http, args.timeout, "decider-2b", model_sha)
        capture = PlanCaptureBackend(args.max_context)
        backends = {"decider-2b": capture}
        with open(args.out, mode, encoding="utf-8") as output:
            for rec in oracle_records:
                ci = rec["case_index"]
                if ci in existing:
                    continue
                if ci < 0 or ci >= len(cases):
                    raise RuntimeError(f"case_index {ci} outside cases file ({len(cases)})")
                body = dict(cases[ci])
                body.setdefault("model", "decider-2b")
                plans.clear()
                started = time.perf_counter()
                status, _local_payload = handle_systemone(body, registry, backends)
                if status != 200:
                    raise RuntimeError(f"case {ci} local plan failed status={status}: {_local_payload}")
                if len(plans) != 1:
                    raise RuntimeError(f"case {ci}: unexpected plan count {len(plans)}")
                sr, ps = plans[0]
                verify_plan(ci, sr, rec)
                started = time.perf_counter()
                status, payload = http_post(args.http, body, args.timeout)
                elapsed = (time.perf_counter() - started) * 1000.0
                if status != 200:
                    raise RuntimeError(f"case {ci} HTTP failed status={status}: {payload}")
                xt = payload.get("x_tintero") if isinstance(payload, dict) else None
                if not isinstance(xt, dict):
                    raise RuntimeError(f"case {ci}: HTTP response has no x_tintero object")
                if "logits" not in xt:
                    raise RuntimeError(
                        f"case {ci}: HTTP response has no x_tintero.logits; start serve.server with "
                        "TINTERO_SYSTEMONE_INCLUDE_LOGITS=1")
                if xt.get("simulated") is not False:
                    raise RuntimeError(
                        f"case {ci}: HTTP x_tintero.simulated must be false, got {xt.get('simulated')!r}")
                response_backend = xt.get("backend")
                if response_backend != "native":
                    raise RuntimeError(
                        f"case {ci}: HTTP x_tintero.backend must be 'native', got {response_backend!r}")
                if xt.get("config_sha256") != adapter.config_sha256:
                    raise RuntimeError(
                        f"case {ci}: HTTP config_sha256 {xt.get('config_sha256')} != adapter {adapter.config_sha256}")
                if xt.get("rows") != len(sr.rows):
                    raise RuntimeError(f"case {ci}: HTTP rows {xt.get('rows')} != planned {len(sr.rows)}")
                logits = xt["logits"]
                verify_logits(ci, sr, logits)
                http_provenance = copy.deepcopy(provenance)
                http_provenance["api_backend"] = response_backend
                http_provenance["simulated"] = False
                write_record(output, rec, ci, sr, ps, logits, payload,
                             float(xt.get("score_ms") or 0.0), float(xt.get("latency_ms") or elapsed),
                             {"provenance": http_provenance, "done": progress["done"]})
                progress["done"] += 1
    else:
        argv = [
            str(args.engine), "--model", str(args.model),
            "--max-context", str(args.max_context), *args.engine_arg,
        ]
        with StdioTransport(argv, env=env, backend=args.backend, device=args.device, timeout=args.timeout) as transport, \
                open(args.out, mode, encoding="utf-8") as output:
            native = NativeBackend(transport, model_sha256=model_sha)
            provenance = build_native_provenance(
                engine=args.engine_label or engine_label(args.backend, args.engine),
                engine_commit=args.engine_commit or git_commit(),
                device=resolve_device(args.device, native.info, transport.stderr_tail()),
                backend=args.backend,
                model_file=args.model,
                model_sha256=model_sha,
                config_sha256=adapter.config_sha256,
                template_source=args.oracle,
                template_source_sha256=template_sha,
            )
            if existing_records:
                validate_resume_provenance(existing_records, provenance)
            capture = CaptureBackend(native)
            backends = {"decider-2b": capture}
            for rec in oracle_records:
                ci = rec["case_index"]
                if ci in existing:
                    continue
                if ci < 0 or ci >= len(cases):
                    raise RuntimeError(f"case_index {ci} outside cases file ({len(cases)})")
                body = dict(cases[ci])
                body.setdefault("model", "decider-2b")
                plans.clear()
                capture.results.clear()
                capture.score_ms.clear()
                started = time.perf_counter()
                status, payload = handle_systemone(body, registry, backends)
                elapsed = (time.perf_counter() - started) * 1000.0
                if status != 200:
                    raise RuntimeError(f"case {ci} failed status={status}: {payload}")
                if len(plans) != 1 or len(capture.results) != 1:
                    raise RuntimeError(f"case {ci}: unexpected plan/score count")
                sr, ps = plans[0]
                logits = capture.results[0]
                verify_plan(ci, sr, rec)
                verify_logits(ci, sr, logits)
                write_record(output, rec, ci, sr, ps, logits, payload,
                             sum(capture.score_ms), elapsed,
                             {"provenance": provenance, "done": progress["done"]})
                progress["done"] += 1
    done = progress["done"]
    print(f"wrote {done} records to {args.out} (model_sha256={model_sha})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
