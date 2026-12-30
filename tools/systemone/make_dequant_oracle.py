#!/usr/bin/env python3
"""Generate a dequantized GGUF oracle (F32) and verify it tensor-by-tensor.

The output is made with llama.cpp's own quantizer (`llama_model_quantize`, vendored
revision 0c1e57098bba43ac29e6e3b677cdceebdd22334f in llama-cpp-python 0.3.36) using
LLAMA_FTYPE_ALL_F32. It then checks that every output tensor is F32, that its values equal
gguf.quants.dequantize(source_tensor.data, source_tensor.tensor_type) with max |Δ| = 0 (and
0 unequal elements), and that all GGUF metadata/tokenizer keys match the source except
general.file_type (which changes to F32).

Usage:
  /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python tools/systemone/make_dequant_oracle.py \
    --source /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf \
    --out /mnt/pny/Modelos/systemone-ref/decider-2b-v12-Q4_K_M-dequant-f32.gguf \
    --dtype F32 --threads 16 --copy-aux
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

LLAMA_CPP_REVISION = "0c1e57098bba43ac29e6e3b677cdceebdd22334f"
LLAMA_CPP_PYTHON_VERSION = "0.3.36"
AUX_FILES = ("decider_config.json", "tokenizer.json", "tokenizer_config.json")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _import_gguf(source: Path):
    """Import gguf-py, falling back to sibling systemone-ref venvs if needed."""
    try:
        import gguf  # noqa: F401
        return gguf
    except ImportError:
        pass
    candidates = []
    env_path = os.environ.get("GGUF_PY_PATH")
    if env_path:
        candidates.append(Path(env_path))
    for base in (Path("/mnt/pny/Modelos/systemone-ref"), source.parent.parent / "systemone-ref"):
        if base.is_dir():
            candidates.extend(sorted(base.glob("venv-*/lib/python*/site-packages")))
    for cand in candidates:
        if (cand / "gguf" / "__init__.py").is_file():
            sys.path.insert(0, str(cand))
            import gguf  # noqa: F401
            return gguf
    raise SystemExit(
        "gguf-py is required for verification; run with a Python that has gguf-py or set "
        "GGUF_PY_PATH to its site-packages directory (e.g. venv-m02a-clean/lib/python3.12/site-packages)")


def copy_aux_files(source: Path, out: Path):
    """Copy source auxiliary config/tokenizer files; refuse to overwrite differing ones."""
    copied, kept = [], []
    for name in AUX_FILES:
        src_aux = source.parent / name
        if not src_aux.is_file():
            raise SystemExit(f"missing source auxiliary file: {src_aux}")
        dst_aux = out.parent / name
        if dst_aux.exists():
            src_sha = sha256_file(src_aux)
            dst_sha = sha256_file(dst_aux)
            if src_sha != dst_sha:
                raise SystemExit(
                    f"refusing to overwrite differing auxiliary file {dst_aux}: source sha256 {src_sha} != existing {dst_sha}")
            kept.append(name)
        else:
            shutil.copy2(src_aux, dst_aux)
            copied.append(name)
    return {"copied": copied, "kept_identical": kept}


def verify_aux_files(source: Path, out: Path):
    """If the output directory carries auxiliary files, verify byte equality with source."""
    checked = []
    for name in AUX_FILES:
        src_aux = source.parent / name
        dst_aux = out.parent / name
        if dst_aux.exists():
            if sha256_file(src_aux) != sha256_file(dst_aux):
                raise AssertionError(f"auxiliary file {name} differs from source: {dst_aux}")
            checked.append(name)
    return checked


def quantize_llama_cpp(source: Path, out: Path, threads: int):
    import llama_cpp as L
    ftype = int(L.LLAMA_FTYPE_ALL_F32)
    params = L.llama_model_quantize_default_params()
    params.ftype = ftype
    params.allow_requantize = True
    params.nthread = int(threads)
    rc = L.llama_model_quantize(os.fsencode(str(source)), os.fsencode(str(out)), params)
    if rc != 0:
        raise SystemExit(f"llama_model_quantize failed with rc={rc}")


def verify_gguf_metadata_matches_source(src, dst):
    skip = {"general.file_type"}
    src_keys = set(src.fields)
    dst_keys = set(dst.fields)
    if src_keys != dst_keys:
        raise AssertionError(f"GGUF metadata keys differ: missing={sorted(src_keys - dst_keys)} extra={sorted(dst_keys - src_keys)}")
    checked = []
    for key in sorted(src_keys):
        if key in skip:
            continue
        sf, df = src.fields[key], dst.fields[key]
        if [str(x) for x in sf.types] != [str(x) for x in df.types]:
            raise AssertionError(f"GGUF metadata {key}: value types differ {sf.types} != {df.types}")
        if len(sf.parts) != len(df.parts):
            raise AssertionError(f"GGUF metadata {key}: part count differs {len(sf.parts)} != {len(df.parts)}")
        for j, (sp, dp) in enumerate(zip(sf.parts, df.parts)):
            if sp.dtype != dp.dtype or sp.shape != dp.shape or not np.array_equal(sp, dp):
                raise AssertionError(f"GGUF metadata {key}: value part {j} differs from source")
        checked.append(key)
    return checked


def verify_f32_against_source(source: Path, out: Path, dtype: str):
    _import_gguf(source)
    from gguf import GGUFReader
    from gguf.quants import dequantize
    src = GGUFReader(str(source))
    dst = GGUFReader(str(out))
    metadata_checked = verify_gguf_metadata_matches_source(src, dst)
    if len(src.tensors) != len(dst.tensors):
        raise AssertionError(f"tensor count differs: source={len(src.tensors)} output={len(dst.tensors)}")
    dst_by_name = {t.name: t for t in dst.tensors}
    src_names = {t.name for t in src.tensors}
    if set(dst_by_name) != src_names:
        raise AssertionError("tensor names differ between source and output")
    total_elements = 0
    max_abs = 0.0
    nonzero_diffs = 0
    tensor_types = {}
    for st in src.tensors:
        tensor_types[st.tensor_type.name] = tensor_types.get(st.tensor_type.name, 0) + 1
        ot = dst_by_name[st.name]
        if ot.tensor_type.name != dtype:
            raise AssertionError(f"output tensor {st.name}: type {ot.tensor_type.name} != {dtype}")
        ref = dequantize(st.data, st.tensor_type)
        out_data = ot.data
        if tuple(ref.shape) != tuple(out_data.shape):
            raise AssertionError(
                f"tensor {st.name}: output shape {out_data.shape} != dequantized source shape {ref.shape}")
        if ref.dtype != np.float32 or out_data.dtype != np.float32:
            raise AssertionError(f"tensor {st.name}: dtypes ref={ref.dtype} out={out_data.dtype}")
        # Compare in row blocks to bound extra memory on the largest tensors.
        if ref.ndim == 0:
            blocks = [(ref, out_data)]
        else:
            rows = ref.shape[0]
            step = max(1, min(rows, max(1, (1 << 20) // max(1, int(np.prod(ref.shape[1:])) if ref.ndim > 1 else 1))))
            if ref.ndim == 1:
                block_len = max(1, (1 << 20) // 4)
                blocks = [(ref[i:i + block_len], out_data[i:i + block_len])
                          for i in range(0, ref.shape[0], block_len)]
            else:
                blocks = [(ref[i:i + step], out_data[i:i + step]) for i in range(0, rows, step)]
        for a, b in blocks:
            d = np.abs(a.astype(np.float64, copy=False) - b.astype(np.float64, copy=False))
            if d.size:
                md = float(d.max())
                if md > max_abs:
                    max_abs = md
            nonzero_diffs += int(np.count_nonzero(d != 0))
        total_elements += int(ref.size)
        del ref
    if max_abs != 0.0 or nonzero_diffs != 0:
        raise AssertionError(f"dequant mismatch: max |Δ|={max_abs}, nonzero_diffs={nonzero_diffs}")
    return {
        "tensors": len(src.tensors),
        "source_tensor_types": tensor_types,
        "elements": total_elements,
        "max_abs_diff": max_abs,
        "nonzero_diffs": nonzero_diffs,
        "metadata_keys_checked": len(metadata_checked),
        "metadata_keys_skipped": ["general.file_type"],
        "metadata_mismatches": 0,
        "aux_files_checked": verify_aux_files(source, out),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--source", required=True, help="source quantized GGUF (e.g. Q4_K_M)")
    ap.add_argument("--out", required=True, help="output dequantized GGUF")
    ap.add_argument("--dtype", choices=["F32"], default="F32")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--copy-aux", action="store_true",
                    help="copy decider_config.json/tokenizer files from source parent to output parent")
    ap.add_argument("--verify-only", action="store_true", help="skip generation and verify existing output")
    a = ap.parse_args(argv)
    source = Path(a.source).resolve()
    out = Path(a.out).resolve()
    if not source.is_file():
        raise SystemExit(f"source not found: {source}")
    aux_result = None
    if not a.verify_only:
        out.parent.mkdir(parents=True, exist_ok=True)
        quantize_llama_cpp(source, out, a.threads)
        if a.copy_aux:
            aux_result = copy_aux_files(source, out)
    if not out.is_file():
        raise SystemExit(f"output not found: {out}")
    summary = verify_f32_against_source(source, out, a.dtype)
    out = {
        "source": str(source),
        "source_sha256": sha256_file(source),
        "out": str(out),
        "out_sha256": sha256_file(out),
        "dtype": a.dtype,
        "llama_cpp_revision": LLAMA_CPP_REVISION,
        "llama_cpp_python_version": LLAMA_CPP_PYTHON_VERSION,
        "verification": summary,
    }
    if aux_result is not None:
        out["aux_files"] = aux_result
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
