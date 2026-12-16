#!/usr/bin/env python3
"""Parity harness for Loyal 6GB (dense qwen35): compare candidate logits/hidden states
or a native Tintero engine run against reference dumps from ``tools/loyal_reference.py``.

Examples:
    # Compare two dump directories (e.g. numpy oracle vs external reference or engine dumps)
    python tools/loyal_parity.py --reference /path/to/ref_dumps --candidate /path/to/cand_dumps --markdown

    # Run the native Tintero engine and verify top-1 + KL against reference dumps
    python tools/loyal_parity.py --reference /path/to/ref_dumps \\
        --engine build/tintero --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf

    # Run greedy top-1 check against the small committed JSON fixture
    python tools/loyal_parity.py --fixture tests/loyal_reference_fixture.json \\
        --engine build/tintero --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf
"""
from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import re
import subprocess
import sys
import tempfile
from typing import Any

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from tools.loyal_reference import kl_divergence, log_softmax_f64  # noqa: E402

DEFAULT_FIXTURE = ROOT / "tests" / "loyal_reference_fixture.json"


def load_vector(path: pathlib.Path, expected_len: int | None = None) -> np.ndarray:
    """Load a 1-D float32 vector from ``.npy`` or raw binary ``.f32``."""
    if path.suffix == ".npy":
        arr = np.load(path).astype(np.float32, copy=False)
    else:
        arr = np.fromfile(path, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[-1]
    elif arr.ndim != 1:
        raise ValueError(f"{path}: expected 1-D or 2-D vector, got shape {arr.shape}")
    if expected_len is not None and arr.size != expected_len:
        raise ValueError(f"{path}: expected {expected_len} floats, got {arr.size}")
    return arr


def load_hidden_map(base_dir: pathlib.Path, prompt_name: str, entry: dict[str, Any] | None = None) -> dict[str, np.ndarray]:
    """Load hidden states from ``hidden_states.npz`` or a directory of ``.npy`` / ``.f32`` files."""
    if entry and entry.get("hidden_states_file"):
        npz_path = base_dir / entry["hidden_states_file"]
        if npz_path.is_file():
            with np.load(npz_path) as data:
                return {k: (data[k][-1] if data[k].ndim == 2 else data[k]).astype(np.float32) for k in data.files}

    pdir = base_dir / prompt_name
    npz_path = pdir / "hidden_states.npz"
    if npz_path.is_file():
        with np.load(npz_path) as data:
            return {k: (data[k][-1] if data[k].ndim == 2 else data[k]).astype(np.float32) for k in data.files}

    out: dict[str, np.ndarray] = {}
    for search_dir in (pdir / "hidden", pdir):
        if not search_dir.is_dir():
            continue
        for f in sorted(search_dir.iterdir()):
            if not f.is_file():
                continue
            if f.name in ("last_logits.npy", "last_logits.f32"):
                continue
            if f.suffix in (".npy", ".f32"):
                key = f.stem
                if key not in out:
                    out[key] = load_vector(f)
    return out


def load_logits_from_dir(base_dir: pathlib.Path, prompt_name: str, n_vocab: int | None,
                         entry: dict[str, Any] | None = None) -> np.ndarray | None:
    candidates: list[pathlib.Path] = []
    if entry and entry.get("logits_file"):
        candidates.append(base_dir / entry["logits_file"])
    candidates.extend([
        base_dir / prompt_name / "last_logits.npy",
        base_dir / prompt_name / "last_logits.f32",
        base_dir / f"{prompt_name}.npy",
        base_dir / f"{prompt_name}.f32",
    ])
    for path in candidates:
        if path.is_file():
            return load_vector(path, expected_len=n_vocab)
    return None


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a64 = np.asarray(a, dtype=np.float64)
    b64 = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a64))
    nb = float(np.linalg.norm(b64))
    if na == 0.0 or nb == 0.0:
        return 1.0 if na == nb else 0.0
    return float(np.dot(a64, b64) / (na * nb))


def compare_logits(ref_logits: np.ndarray, cand_logits: np.ndarray) -> dict[str, Any]:
    ref_top5 = np.argsort(ref_logits)[-5:][::-1]
    cand_top5 = np.argsort(cand_logits)[-5:][::-1]
    diff = np.asarray(cand_logits, dtype=np.float64) - np.asarray(ref_logits, dtype=np.float64)
    ref_lp = log_softmax_f64(ref_logits)
    gap = float(ref_lp[ref_top5[0]] - ref_lp[ref_top5[1]])
    return {
        "top1_ref": int(ref_top5[0]),
        "top1_cand": int(cand_top5[0]),
        "top1_match": int(ref_top5[0]) == int(cand_top5[0]),
        "top5_overlap": len(set(ref_top5.tolist()) & set(cand_top5.tolist())),
        "kl_ref_cand": kl_divergence(ref_logits, cand_logits),
        "kl_cand_ref": kl_divergence(cand_logits, ref_logits),
        "max_abs_diff": float(np.max(np.abs(diff))),
        "rmse_diff": float(math.sqrt(float(np.mean(diff * diff)))),
        "cosine": cosine_similarity(ref_logits, cand_logits),
        "ref_top2_gap": gap,
    }


def _layer_sort_key(name: str) -> tuple[int, int, str]:
    if name == "embd":
        return (0, 0, name)
    m = re.match(r"^blk\.(\d+)\.(.+)$", name)
    if m:
        return (1, int(m.group(1)), m.group(2))
    if name == "final_norm":
        return (2, 0, name)
    return (3, 0, name)


def compare_hidden_states(
    ref_hidden: dict[str, np.ndarray],
    cand_hidden: dict[str, np.ndarray],
    rel_l2_tol: float,
) -> dict[str, Any]:
    common = sorted(set(ref_hidden) & set(cand_hidden), key=_layer_sort_key)
    per_layer: list[dict[str, Any]] = []
    worst_rel_l2 = 0.0
    worst_layer = None
    first_bad = None
    for name in common:
        a = np.asarray(ref_hidden[name], dtype=np.float64)
        b = np.asarray(cand_hidden[name], dtype=np.float64)
        if a.shape != b.shape:
            raise ValueError(f"hidden state {name!r}: shape mismatch ref {a.shape} vs cand {b.shape}")
        diff = b - a
        ref_norm = float(np.linalg.norm(a))
        rel_l2 = float(np.linalg.norm(diff) / ref_norm) if ref_norm > 0 else float(np.linalg.norm(diff))
        max_abs = float(np.max(np.abs(diff)))
        cos = cosine_similarity(a, b)
        rec = {
            "name": name,
            "rel_l2": rel_l2,
            "max_abs": max_abs,
            "cosine": cos,
        }
        per_layer.append(rec)
        if rel_l2 >= worst_rel_l2:
            worst_rel_l2 = rel_l2
            worst_layer = name
        if first_bad is None and rel_l2 > rel_l2_tol:
            first_bad = rec
    return {
        "n_compared": len(common),
        "worst_layer": worst_layer,
        "worst_rel_l2": worst_rel_l2,
        "first_exceeding": first_bad,
        "layers": per_layer,
    }


def parse_generated_ids(stdout: str) -> list[int]:
    lines = [line for line in stdout.splitlines() if line.startswith("generated:")]
    if len(lines) != 1:
        raise ValueError(f"expected one 'generated:' line, found {len(lines)}")
    if not re.fullmatch(r"generated:(?:\s+\d+)+\s*", lines[0]):
        raise ValueError(f"malformed generated line: {lines[0]!r}")
    return [int(x) for x in lines[0][len("generated:"):].split()]


def run_engine_prompt(
    engine: pathlib.Path,
    model: pathlib.Path,
    token_ids: list[int],
    n_vocab: int | None,
    timeout: int,
    extra_args: list[str],
    dump_dir: pathlib.Path | None = None,
) -> tuple[int, np.ndarray | None]:
    prompt_csv = ",".join(str(t) for t in token_ids)
    with tempfile.TemporaryDirectory(prefix="loyal-parity-") as tmp:
        logits_file = pathlib.Path(tmp) / "last_logits.f32"
        env = dict(os.environ, TINTERO_QWEN4_DUMP_LOGITS=str(logits_file))
        cmd = [str(engine), "--model", str(model), "--tokens", prompt_csv, "--gen", "1", *extra_args]
        if dump_dir is not None:
            env["TINTERO_QWEN4_DUMP_DIR"] = str(dump_dir)
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if res.returncode != 0:
            tail = (res.stdout + "\n" + res.stderr).strip().splitlines()[-10:]
            raise RuntimeError(f"engine exited {res.returncode}:\n" + "\n".join(tail))
        gen = parse_generated_ids(res.stdout)
        logits = load_vector(logits_file, expected_len=n_vocab) if logits_file.is_file() else None
        return gen[0], logits


def format_table(rows: list[dict[str, Any]], markdown: bool = False) -> str:
    has_kl = any("kl_ref_cand" in r for r in rows)
    has_hidden = any(r.get("hidden", {}).get("n_compared", 0) > 0 for r in rows)
    headers = ["Prompt", "Tokens", "Ref top-1", "Cand top-1", "Match"]
    if has_kl:
        headers.extend(["Top-5", "KL(ref||cand)", "KL(cand||ref)", "Max |diff|", "Cosine"])
    if has_hidden:
        headers.extend(["Hidden layers", "Worst rel L2"])

    lines: list[list[str]] = []
    for r in rows:
        row = [
            str(r["name"]),
            str(r["n_tokens"]),
            str(r["top1_ref"]),
            str(r["top1_cand"]),
            "YES" if r["top1_match"] else "NO",
        ]
        if has_kl:
            if "kl_ref_cand" in r:
                row.extend([
                    f"{r['top5_overlap']}/5",
                    f"{r['kl_ref_cand']:.3e}",
                    f"{r['kl_cand_ref']:.3e}",
                    f"{r['max_abs_diff']:.4f}",
                    f"{r['cosine']:.6f}",
                ])
            else:
                row.extend(["-", "-", "-", "-", "-"])
        if has_hidden:
            h = r.get("hidden") or {}
            if h.get("n_compared", 0) > 0:
                row.extend([
                    str(h["n_compared"]),
                    f"{h['worst_rel_l2']:.3e} ({h['worst_layer']})",
                ])
            else:
                row.extend(["0", "-"])
        lines.append(row)

    if markdown:
        out = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
        ]
        out.extend("| " + " | ".join(r) + " |" for r in lines)
        return "\n".join(out)

    widths = [max(len(headers[i]), *(len(r[i]) for r in lines)) for i in range(len(headers))]
    fmt = "  ".join(f"{{:<{w}}}" for w in widths)
    out = [fmt.format(*headers), "  ".join("-" * w for w in widths)]
    out.extend(fmt.format(*r) for r in lines)
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--reference", type=pathlib.Path, help="Reference dump directory containing manifest.json")
    src.add_argument("--fixture", type=pathlib.Path, help="Small JSON fixture file (top-1 parity)")
    ap.add_argument("--candidate", type=pathlib.Path, help="Candidate dump directory to compare against --reference")
    ap.add_argument("--engine", type=pathlib.Path, help="Native Tintero engine executable to run")
    ap.add_argument("--model", type=pathlib.Path, help="GGUF model path (required with --engine)")
    ap.add_argument("--prompt", action="append", help="Check only named prompt(s) (repeatable)")
    ap.add_argument("--extra-arg", action="append", default=[], help="Extra argument passed to --engine (repeatable)")
    ap.add_argument("--max-kl", type=float, default=1e-2, help="Max allowed KL(ref || cand) in nats (default 1e-2)")
    ap.add_argument("--hidden-rel-l2-tol", type=float, default=5e-2, help="Per-layer hidden rel L2 threshold")
    ap.add_argument("--allow-top1-mismatch", action="store_true", help="Do not fail on top-1 mismatch alone")
    ap.add_argument("--timeout", type=int, default=600, help="Per-prompt engine timeout in seconds")
    ap.add_argument("--markdown", action="store_true", help="Print results as a Markdown table")
    ap.add_argument("--json-out", type=pathlib.Path, help="Optional path to write full JSON report")
    args = ap.parse_args(argv)

    if bool(args.candidate) == bool(args.engine):
        ap.error("provide exactly one of --candidate or --engine")
    if args.engine and not args.model:
        ap.error("--engine requires --model")

    if args.reference:
        ref_dir = args.reference.expanduser().resolve()
        manifest = json.loads((ref_dir / "manifest.json").read_text(encoding="utf-8"))
        prompts = manifest["prompts"]
        n_vocab = manifest.get("n_vocab")
    else:
        ref_dir = None
        manifest = json.loads(args.fixture.expanduser().resolve().read_text(encoding="utf-8"))
        prompts = manifest["prompts"]
        n_vocab = manifest.get("n_vocab")

    if args.prompt:
        wanted = set(args.prompt)
        prompts = [p for p in prompts if p["name"] in wanted]
        if not prompts:
            ap.error(f"no prompts matched {sorted(wanted)}")

    cand_dir = args.candidate.expanduser().resolve() if args.candidate else None
    cand_manifest: dict[str, dict[str, Any]] = {}
    if cand_dir and (cand_dir / "manifest.json").is_file():
        cm = json.loads((cand_dir / "manifest.json").read_text(encoding="utf-8"))
        cand_manifest = {p["name"]: p for p in cm.get("prompts", [])}

    rows: list[dict[str, Any]] = []
    passed = True

    for entry in prompts:
        name = entry["name"]
        token_ids = entry["token_ids"]
        row: dict[str, Any] = {
            "name": name,
            "n_tokens": len(token_ids),
            "top1_ref": int(entry["top1_id"]),
        }

        ref_logits = load_logits_from_dir(ref_dir, name, n_vocab, entry) if ref_dir else None
        ref_hidden = load_hidden_map(ref_dir, name, entry) if ref_dir else {}

        cand_logits: np.ndarray | None = None
        cand_hidden: dict[str, np.ndarray] = {}

        if cand_dir is not None:
            centry = cand_manifest.get(name)
            cand_logits = load_logits_from_dir(cand_dir, name, n_vocab, centry)
            if cand_logits is None:
                raise FileNotFoundError(f"{cand_dir}: missing logits for prompt {name!r}")
            cand_hidden = load_hidden_map(cand_dir, name, centry)
            row["top1_cand"] = int(np.argmax(cand_logits))
        else:
            with tempfile.TemporaryDirectory(prefix=f"loyal-hidden-{name}-") as htmp:
                # load_hidden_map reads the states of a prompt from a directory with its name.
                (pathlib.Path(htmp) / name).mkdir()
                top1_id, cand_logits = run_engine_prompt(
                    args.engine.expanduser().resolve(),
                    args.model.expanduser().resolve(),
                    token_ids,
                    n_vocab,
                    args.timeout,
                    args.extra_arg,
                    dump_dir=pathlib.Path(htmp) / name,
                )
                row["top1_cand"] = int(top1_id)
                cand_hidden = load_hidden_map(pathlib.Path(htmp), name)

        if ref_logits is not None and cand_logits is not None:
            metrics = compare_logits(ref_logits, cand_logits)
            row.update(metrics)
            if metrics["kl_ref_cand"] > args.max_kl:
                passed = False
        else:
            row["top1_match"] = row["top1_ref"] == row["top1_cand"]

        if not args.allow_top1_mismatch and not row["top1_match"]:
            passed = False

        if ref_hidden and cand_hidden:
            hcmp = compare_hidden_states(ref_hidden, cand_hidden, args.hidden_rel_l2_tol)
            row["hidden"] = hcmp
            if hcmp["first_exceeding"] is not None:
                passed = False

        rows.append(row)

    print(format_table(rows, markdown=args.markdown))

    if args.json_out:
        out_path = args.json_out.expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"passed": passed, "max_kl": args.max_kl, "prompts": rows}
        out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
