#!/usr/bin/env python3
"""SO-M04 R9700 window runner: all exclusive-GPU System One work in one resumable pass.

Real window (device hip) acquires ``flock /tmp/tintero-r9700.lock``, refuses to start if
any process holds the R9700 (rocm-smi --showpids / KFD), sets
``ROCR_VISIBLE_DEVICES=GPU-2efd8f23eda6409f`` and ``TINTERO_QWEN4_MTP=0``, and never
starts, stops or restarts systemd units (stop ``tintero-qwen4.service`` yourself first).

Dry-run mode exercises the same pipeline with tiny limits on the B50 (device sycl); run it
under the B50 lock after sourcing oneAPI::

    flock /tmp/tintero-b50.lock bash -c 'source /opt/intel/oneapi/setvars.sh >/dev/null; \\
      ONEAPI_DEVICE_SELECTOR=level_zero:gpu \\
      /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python tools/systemone/m04_run.py \\
      --dry-run --device sycl --out /tmp/m04-dryrun'

Real window::

    /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python tools/systemone/m04_run.py \\
      --device hip --out /mnt/pny/Modelos/systemone-ref/m04-out

Steps (each checkpointed under OUT/steps and resumable by re-running the same command):
  a. differential records via the real HTTP endpoint (/v1/systemone), Q8_0 and Q4_K_M
  b. calibrated-v2 gates vs Q8_0 and pinned dequant-F32 oracles, plus report-only Q4 vs Q8
  c. determinism repeat + snapshot-on vs snapshot-off logit difference
  d. HIP vs SYCL cross-engine report-only diff
  e. benchmarks: snapshot-on, snapshot-off, HTTP concurrency 1/2/4/8
  f. generative regressions: qwen35 parity, HIP GEN baseline, production Qwen4 parity
  g. summary.json + summary.md with commit shas and file sha256s
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import os
import shlex
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools" / "systemone"
for p in (ROOT, ROOT / "tools", TOOLS):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

REF_DIR = Path("/mnt/pny/Modelos/systemone-ref")
ORACLE_DIR = REF_DIR / "oracle-out"
SYCL_NATIVE_OUT = REF_DIR / "native-out"
VENV_REF = REF_DIR / "venv-ref" / "bin" / "python"
PY_REF = str(VENV_REF if VENV_REF.exists() else Path(sys.executable))
DECIDER_DIR = Path("/mnt/pny/Modelos/decider-2b-v12")
CASES_DIR = ROOT / "tests" / "fixtures" / "systemone"
PROD_CONFIG = Path("/mnt/ai/tintero/servicios/qwen4/01594f53/qwen4-254k.json")
# Accepted baseline re-recorded from main a7cc972d with the m04 replay method (3 repeats).
# M04_HIP_BASELINE still overrides it for one-off comparisons.
HIP_BASELINE = Path(os.environ.get(
    "M04_HIP_BASELINE", str(REF_DIR / "baseline" / "hip-gen-main-a7cc972d-m04.jsonl")))

QUANTS = {
    "q8_0": {
        "model": DECIDER_DIR / "decider-2b-v12-Q8_0.gguf",
        "sha": "b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27",
        "gates": {
            "cases-v1": ORACLE_DIR / "gguf-q8_0-full.jsonl",
            "options": ORACLE_DIR / "options-gguf-q8_0.jsonl",
            "teacher300": ORACLE_DIR / "teacher-gguf-q8_0-subset300.jsonl",
        },
        "sycl": {
            "cases-v1": SYCL_NATIVE_OUT / "sycl-q8_0-cases-v1-clean.jsonl",
            "options": SYCL_NATIVE_OUT / "sycl-q8_0-options-clean.jsonl",
            "teacher300": SYCL_NATIVE_OUT / "sycl-q8_0-teacher300-clean.jsonl",
        },
    },
    "q4km": {
        "model": DECIDER_DIR / "decider-2b-v12-Q4_K_M.gguf",
        "sha": "e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340",
        "gates": {
            "cases-v1": ORACLE_DIR / "gguf-q4km-deq-f32-full.jsonl",
            "options": ORACLE_DIR / "options-gguf-q4km-deq-f32.jsonl",
            "teacher300": ORACLE_DIR / "teacher-gguf-q4km-deq-f32-subset300.jsonl",
        },
        "sycl": {
            "cases-v1": SYCL_NATIVE_OUT / "sycl-q4km-cases-v1.jsonl",
            "options": SYCL_NATIVE_OUT / "sycl-q4km-options.jsonl",
            "teacher300": SYCL_NATIVE_OUT / "sycl-q4km-teacher300.jsonl",
        },
    },
}
DATASETS = {
    "cases-v1": {"cases": CASES_DIR / "cases-v1.jsonl", "oracle_suffix": "full"},
    "options": {"cases": CASES_DIR / "cases-v1-options.jsonl", "oracle_suffix": "options"},
    "teacher300": {"cases": CASES_DIR / "cases-teacher-v1.jsonl", "oracle_suffix": "subset300"},
}
Q8_ORACLES = {
    "cases-v1": ORACLE_DIR / "gguf-q8_0-full.jsonl",
    "options": ORACLE_DIR / "options-gguf-q8_0.jsonl",
    "teacher300": ORACLE_DIR / "teacher-gguf-q8_0-subset300.jsonl",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def git_commit() -> str:
    try:
        head = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       text=True, stderr=subprocess.DEVNULL).strip()
        status = subprocess.check_output(["git", "-C", str(ROOT), "status", "--porcelain", "--untracked-files=no"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
        return head + ("-dirty" if status else "")
    except Exception:
        return "unknown"


def tail_text(path: Path, n: int = 5000) -> str:
    try:
        data = path.read_text(errors="replace")
        return data[-n:]
    except OSError:
        return ""


def run_cmd(cmd, log_path: Path, *, env: dict | None = None, timeout: float | None = None,
            cwd: Path = ROOT, allow_fail: bool = False, append: bool = True) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if append else "wb"
    with open(log_path, mode) as f:
        f.write(("$ " + " ".join(shlex.quote(str(c)) for c in cmd) + "\n").encode())
        f.flush()
        try:
            proc = subprocess.run([str(c) for c in cmd], stdout=f, stderr=subprocess.STDOUT,
                                  env=env, cwd=str(cwd), timeout=timeout)
            rc = proc.returncode
        except subprocess.TimeoutExpired:
            f.write(f"\n[TIMEOUT after {timeout}s]\n".encode())
            raise RuntimeError(f"timeout after {timeout}s: {shlex.join(str(c) for c in cmd)} (log {log_path})")
    if rc != 0 and not allow_fail:
        tail = tail_text(log_path)
        raise RuntimeError(f"command failed rc={rc}: {shlex.join(str(c) for c in cmd)}\n"
                           f"log: {log_path}\n--- tail ---\n{tail}")
    return rc


def run_py(script: Path, args: list, log_path: Path, *, env: dict | None = None,
           timeout: float | None = None, allow_fail: bool = False) -> int:
    return run_cmd([PY_REF, str(script), *args], log_path, env=env, timeout=timeout, allow_fail=allow_fail)


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def http_get_json(url: str, timeout: float = 5.0):
    with urllib.request.urlopen(url, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def clean_engine_env(extra: dict | None = None, *, keep_hip: bool = False) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
    if keep_hip:
        env["ROCR_VISIBLE_DEVICES"] = os.environ.get("ROCR_VISIBLE_DEVICES", "GPU-2efd8f23eda6409f")
        env["TINTERO_QWEN4_MTP"] = "0"
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


class ServerHandle:
    def __init__(self, cfg_path: Path, port: int, proc_log: Path, model_id: str = "decider-2b",
                 start_timeout: float = 600.0, extra_env: dict | None = None):
        self.cfg_path = cfg_path
        self.port = port
        self.proc_log = proc_log
        self.model_id = model_id
        self.start_timeout = start_timeout
        self.proc = None
        self.wait_s = 0.0
        self.extra_env = dict(extra_env or {})

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def __enter__(self):
        self.proc_log.parent.mkdir(parents=True, exist_ok=True)
        # Never leak inherited TINTERO_* settings into the server (same rule as clean_engine_env).
        env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
        env.update({str(k): str(v) for k, v in self.extra_env.items()})
        env.setdefault("TINTERO_SYSTEMONE_SCORE_TIMEOUT_S", "3600")
        logf = open(self.proc_log, "ab")
        self._logf = logf
        self.proc = subprocess.Popen(
            [PY_REF, "-m", "serve.server", "--engine", "mock", "--config", str(self.cfg_path),
             "--host", "127.0.0.1", "--port", str(self.port)],
            cwd=str(ROOT), stdout=logf, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, env=env, start_new_session=True,
        )
        t0 = time.monotonic()
        deadline = t0 + self.start_timeout
        last_err = None
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"server exited rc={self.proc.returncode} before ready (log {self.proc_log})\n"
                                   f"{tail_text(self.proc_log)}")
            try:
                models = http_get_json(self.url + "/v1/models", timeout=2.0)
                entries = models.get("data") or models.get("models") or []
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("id") == self.model_id:
                        status = (entry.get("status") or {}).get("value")
                        if status == "loaded":
                            self.wait_s = time.monotonic() - t0
                            return self
                        last_err = f"decision model status={status!r}"
            except Exception as exc:  # noqa: BLE001
                last_err = f"{type(exc).__name__}: {exc}"
            time.sleep(0.25)
        self.__exit__(None, None, None)
        raise RuntimeError(f"server not ready within {self.start_timeout:g}s ({last_err}; log {self.proc_log})\n"
                           f"{tail_text(self.proc_log)}")

    def __exit__(self, *exc):
        proc = self.proc
        if proc is not None and proc.poll() is None:
            try:
                proc.send_signal(signal.SIGTERM)
            except OSError:
                pass
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
        with contextlib.suppress(Exception):
            self._logf.close()
        return False


def write_server_config(path: Path, *, engine: Path, model: Path, model_sha: str, model_dir: Path,
                        device: str, ctx: int, log_path: Path, env_extra: dict | None = None) -> Path:
    decision_args = ["--max-context", str(ctx)]
    if device == "sycl":
        decision_args += ["--cache-mib", "4096", "--preload-projections"]
    decision = {
        "model": "decider-2b",
        "adapter": "decider",
        "model_dir": str(model_dir),
        "gguf": str(model),
        "exe": str(engine),
        "args": decision_args,
        "backend": device,
        "model_sha256": model_sha,
        "timeout_s": 3600,
        "start_timeout_s": 600,
        "max_requests": 16,
        "log": str(log_path),
    }
    decision_env: dict[str, str] = {}
    if device == "hip":
        decision_env["TINTERO_QWEN4_MTP"] = "0"
    if env_extra:
        decision_env.update({str(k): str(v) for k, v in env_extra.items()})
    if decision_env:
        decision["env"] = decision_env
    cfg = {"backend": device, "exe": str(engine), "args": [], "log": str(log_path), "decision": decision}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return path


def probe_engine_info(engine: Path, model: Path, device: str, env_extra: dict | None,
                      log_path: Path) -> dict:
    cmd = [str(engine), "--model", str(model), "--max-context", "4096", "--serve", "--decision"]
    if device == "sycl":
        cmd += ["--cache-mib", "4096", "--preload-projections"]
    env = clean_engine_env(env_extra, keep_hip=(device == "hip"))
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, env=env)
    info = None
    ready = None
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            text = line.rstrip("\r\n")
            if text.startswith("INFO "):
                info = text
            elif text.startswith("READY"):
                ready = text
                break
        if ready is None:
            raise RuntimeError(f"engine exited before READY: {proc.stderr.read()[-2000:] if proc.stderr else ''}")
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except Exception:
            pass
        proc.wait(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=5)
    result = {"info": info, "ready": ready, "cmd": cmd}
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def prepare_q4_template(oracle: Path, out_path: Path, model: Path, model_sha: str, model_dir: Path) -> Path:
    records = [json.loads(line) for line in oracle.read_text().splitlines() if line.strip()]
    for rec in records:
        prov = rec.setdefault("provenance", {})
        prov["model_file"] = str(model.resolve())
        prov["model_sha256"] = model_sha
        rec["source"] = {"gguf": str(model.resolve()), "gguf_dir": str(model_dir.resolve())}
        rec["template_note"] = ("stamped from the dequantized-F32 oracle for a Q4_K_M native "
                                "record template; logits are overwritten by the native run")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec) + "\n")
    return out_path


def align_ref_for_test(ref_path: Path, test_path: Path, out_dir: Path, tag: str) -> Path:
    ref_recs = [json.loads(l) for l in ref_path.read_text().splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in test_path.read_text().splitlines() if l.strip()]
    ref_idx = [r["case_index"] for r in ref_recs]
    test_idx = [r["case_index"] for r in test_recs]
    if set(ref_idx) == set(test_idx) and len(ref_idx) == len(test_idx):
        return ref_path
    by_idx = {r["case_index"]: r for r in ref_recs}
    missing = [i for i in test_idx if i not in by_idx]
    if missing:
        raise RuntimeError(f"reference {ref_path} lacks case indices {missing[:5]} present in {test_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{tag}-ref-subset.jsonl"
    with open(out, "w", encoding="utf-8") as fh:
        for ci in test_idx:
            fh.write(json.dumps(by_idx[ci]) + "\n")
    return out


def load_records(path: Path) -> dict[int, dict]:
    """case_index -> record.  A duplicate case_index is an error, never an overwrite."""
    out = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            ci = int(rec["case_index"])
            if ci in out:
                raise ValueError(f"{path}: duplicate case_index {ci}")
            out[ci] = rec
    return out


def _f32_bits(value: float) -> bytes:
    return struct.pack("<f", float(value))


def compare_record_logits(path_a: Path, path_b: Path) -> dict:
    import numpy as np
    a = load_records(path_a)
    b = load_records(path_b)
    common = sorted(set(a) & set(b))
    # Structural differences (missing cases, or unequal row / slot / logit counts) are counted, never
    # skipped: zip() alone would silently compare only the shared prefix.
    structure_mismatches = []
    exact_values = 0
    total_values = 0
    exact_slots = 0
    total_slots = 0
    raw_max = 0.0
    centered_maxima = []
    answers_equal = 0
    for ci in common:
        ra, rb = a[ci], b[ci]
        if ra.get("answers") == rb.get("answers"):
            answers_equal += 1
        rows_a, rows_b = ra.get("rows") or [], rb.get("rows") or []
        if len(rows_a) != len(rows_b):
            structure_mismatches.append(f"case {ci}: {len(rows_a)} vs {len(rows_b)} rows")
        for ri, (row_a, row_b) in enumerate(zip(rows_a, rows_b)):
            slots_a, slots_b = row_a.get("logits") or [], row_b.get("logits") or []
            if len(slots_a) != len(slots_b):
                structure_mismatches.append(f"case {ci} row {ri}: {len(slots_a)} vs {len(slots_b)} slots")
            for si, (slot_a, slot_b) in enumerate(zip(slots_a, slots_b)):
                if len(slot_a) != len(slot_b):
                    structure_mismatches.append(
                        f"case {ci} row {ri} slot {si}: {len(slot_a)} vs {len(slot_b)} logits")
                    continue
                arr_a = np.asarray(slot_a, dtype=np.float64)
                arr_b = np.asarray(slot_b, dtype=np.float64)
                total_slots += 1
                if all(_f32_bits(x) == _f32_bits(y) for x, y in zip(slot_a, slot_b)):
                    exact_slots += 1
                exact_values += sum(_f32_bits(x) == _f32_bits(y) for x, y in zip(slot_a, slot_b))
                total_values += len(slot_a)
                raw_max = max(raw_max, float(np.max(np.abs(arr_a - arr_b))) if arr_a.size else 0.0)
                ca = arr_a - (arr_a.max() if arr_a.size else 0.0)
                cb = arr_b - (arr_b.max() if arr_b.size else 0.0)
                centered_maxima.append(float(np.max(np.abs(ca - cb))) if ca.size else 0.0)
    arr = np.asarray(centered_maxima, dtype=np.float64)
    pct = (lambda q: float(np.percentile(arr, q))) if arr.size else (lambda q: None)
    return {
        "cases_a": len(a),
        "cases_b": len(b),
        "common_cases": len(common),
        "only_a": sorted(set(a) - set(b)),
        "only_b": sorted(set(b) - set(a)),
        "rows_values": total_values,
        "exact_values": exact_values,
        "exact_value_fraction": (exact_values / total_values) if total_values else None,
        "slots": total_slots,
        "exact_slots": exact_slots,
        "answers_equal_cases": answers_equal,
        "structure_mismatches": structure_mismatches,
        "bitwise_identical": bool(total_values > 0 and exact_values == total_values
                                  and set(a) == set(b) and not structure_mismatches
                                  and answers_equal == len(common)),
        "raw_abs_logit_max": raw_max,
        "centered_row_max_abs_logit": {
            "n_slots": int(arr.size),
            "p50": pct(50), "p95": pct(95), "p99": pct(99),
            "max": float(arr.max()) if arr.size else None,
        },
    }


def stamp_repo_info() -> dict:
    try:
        branch = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "--abbrev-ref", "HEAD"],
                                         text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        branch = "unknown"
    return {"branch": branch, "commit": git_commit()}


def detect_hip_device() -> str:
    try:
        out = subprocess.check_output(["rocm-smi", "--showid", "--json"], text=True,
                                      stderr=subprocess.DEVNULL, timeout=20)
        data = json.loads(out)
        for key in sorted(data):
            if str(key).startswith("card"):
                name = (data[key] or {}).get("Device Name")
                if isinstance(name, str) and name:
                    return name
    except Exception:
        pass
    return "AMD Radeon AI PRO R9700"


def check_r9700_idle(log_path: Path) -> None:
    """Refuse unless occupancy is definitively known and empty.

    A definitive answer comes from either ``rocm-smi --showpids --json`` returning a
    ``system`` mapping or a readable ``/sys/class/kfd/kfd/proc`` directory. Any listed
    process is a refusal; if neither source is definitive, refuse as well.
    """
    pids: list[str] = []
    notes: list[str] = []
    rocm_definitive = False
    kfd_definitive = False
    try:
        proc = subprocess.run(["rocm-smi", "--showpids", "--json"], capture_output=True,
                              text=True, timeout=30)
        if proc.returncode == 0:
            data = json.loads(proc.stdout)
            system = data.get("system") if isinstance(data, dict) else None
            if isinstance(system, dict):
                rocm_definitive = True
                for key, value in system.items():
                    pids.append(f"{key}: {value}")
            else:
                notes.append("rocm-smi --showpids JSON has no 'system' object")
        else:
            notes.append(f"rocm-smi --showpids rc={proc.returncode}")
    except Exception as exc:  # noqa: BLE001
        notes.append(f"rocm-smi --showpids unavailable/parse error: {exc}")
    try:
        kfd_dir = Path("/sys/class/kfd/kfd/proc")
        if kfd_dir.is_dir():
            kfd_definitive = True
            for entry in sorted(kfd_dir.iterdir(), key=lambda p: p.name):
                if entry.name.isdigit():
                    pids.append(f"KFD pid {entry.name}")
        else:
            notes.append("KFD proc directory absent")
    except OSError as exc:
        notes.append(f"KFD proc unreadable: {exc}")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(f"{time.strftime('%Y-%m-%dT%H:%M:%S%z')} pid={os.getpid()} "
                 f"rocm_definitive={rocm_definitive} kfd_definitive={kfd_definitive} "
                 f"pids={pids!r} notes={notes!r}\n")
    if pids:
        raise RuntimeError(
            "refusing to proceed: the R9700 is in use by another process (" +
            "; ".join(pids) +
            "). Stop the service/manual holder yourself; this runner never starts, stops or restarts "
            "systemd units (tintero-qwen4.service).")
    if not (rocm_definitive or kfd_definitive):
        raise RuntimeError(
            "refusing to proceed: could not determine R9700 occupancy definitively; neither rocm-smi "
            "nor KFD answered (" + "; ".join(notes) + ")")

def acquire_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    fh = open(path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        raise RuntimeError(f"could not acquire {path}: another process holds it")
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()} started={time.strftime('%Y-%m-%dT%H:%M:%S%z')}\n")
    fh.flush()
    return fh


class Runner:
    def __init__(self, args):
        self.args = args
        self.out = Path(args.out).resolve()
        self.out.mkdir(parents=True, exist_ok=True)
        self.steps = self.out / "steps"
        self.logs = self.out / "logs"
        self.steps.mkdir(exist_ok=True)
        self.logs.mkdir(exist_ok=True)
        self.device = args.device
        self.dry = bool(args.dry_run)
        self.bench_only = bool(getattr(args, "bench_only", False))
        self.dry_limit = args.dry_run_limit if self.dry else 0
        if self.device == "hip":
            self.hip_engine = Path(args.hip_engine or ROOT / "build-hip" / "tintero")
            self.sycl_engine = Path(args.sycl_engine or ROOT / "build-sycl" / "tintero-qwen4-sycl")
            self.engine = self.hip_engine
        else:
            self.sycl_engine = Path(args.sycl_engine or ROOT / "build-sycl" / "tintero-qwen4-sycl")
            self.hip_engine = Path(args.hip_engine or ROOT / "build-hip" / "tintero")
            self.engine = self.sycl_engine
        self.main_binary = Path(args.main_binary or ROOT / "build-hip-main-a7cc972d" / "tintero")
        self.device_label = detect_hip_device() if self.device == "hip" else "Intel(R) Arc(TM) Pro B50 Graphics"
        self.engine_label = "tintero-hip" if self.device == "hip" else "tintero-qwen4-sycl"
        self.record_prefix = "hip" if self.device == "hip" else f"dryrun-{self.device}"
        self.repo = stamp_repo_info()
        self.ctx = 32768
        self.env = os.environ.copy()

    def qinfo(self, quant: str) -> dict:
        info = dict(QUANTS[quant])
        info["model"] = Path(info["model"])
        return info

    def template_for(self, quant: str, dataset: str) -> Path:
        oracle = QUANTS[quant]["gates"][dataset]
        if quant == "q8_0":
            return oracle
        return prepare_q4_template(
            oracle, self.out / "templates" / f"q4km-{dataset}-template.jsonl",
            QUANTS[quant]["model"], QUANTS[quant]["sha"], DECIDER_DIR)

    def run_step(self, name: str, config: dict, fn):
        cfg_hash = hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]
        marker = self.steps / f"{name}.json"
        if self.args.resume and marker.exists():
            try:
                data = json.loads(marker.read_text())
                files = data.get("files") or []
                if data.get("config_hash") == cfg_hash and all(Path(f).exists() for f in files):
                    print(f"[resume] {name}: checkpoint {marker}", flush=True)
                    return data.get("result") or {}
            except Exception:
                pass
        print(f"[step] {name} ...", flush=True)
        t0 = time.monotonic()
        result, files = fn()
        elapsed = time.monotonic() - t0
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(json.dumps({
            "name": name,
            "config_hash": cfg_hash,
            "elapsed_s": round(elapsed, 3),
            "result": result,
            "files": [str(Path(f).resolve()) for f in files],
            "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        }, indent=2) + "\n")
        print(f"[done] {name} in {elapsed:.1f}s", flush=True)
        return result

    # ---------------------------------------------------------------- step a
    def step_http_records(self, quant: str):
        q = self.qinfo(quant)
        if not q["model"].exists():
            raise RuntimeError(f"model missing: {q['model']}")
        if sha256_file(q["model"]) != q["sha"]:
            raise RuntimeError(f"model sha mismatch: {q['model']}")
        cfg = self.out / "configs" / f"{self.record_prefix}-{quant}-http.json"
        log = self.out / "logs" / f"server-{self.record_prefix}-{quant}-http.log"
        engine_log = log.with_suffix(".engine.log")
        port = free_port()
        write_server_config(cfg, engine=self.engine, model=q["model"], model_sha=q["sha"],
                            model_dir=DECIDER_DIR, device=self.device, ctx=self.ctx,
                            log_path=engine_log)
        files = []
        datasets = ["cases-v1", "options", "teacher300"]
        with ServerHandle(cfg, port, log, extra_env={"TINTERO_SYSTEMONE_INCLUDE_LOGITS": "1"}) as srv:
            for dataset in datasets:
                cases = DATASETS[dataset]["cases"]
                template = self.template_for(quant, dataset)
                out_file = self.out / "http" / f"{self.record_prefix}-{quant}-{dataset}.jsonl"
                out_file.parent.mkdir(parents=True, exist_ok=True)
                log_rec = self.out / "logs" / f"record-{self.record_prefix}-{quant}-{dataset}.log"
                cmd_args = [
                    "--http", srv.url, "--model", str(q["model"]), "--model-dir", str(DECIDER_DIR),
                    "--cases", str(cases), "--oracle", str(template), "--out", str(out_file),
                    "--backend", self.device, "--engine-label", self.engine_label,
                    "--engine-commit", self.repo["commit"], "--device", self.device_label,
                    "--max-context", str(self.ctx), "--timeout", "3600",
                    "--progress-every", "10", "--record-backend", f"native-{self.device}-http",
                ]
                if self.dry_limit:
                    cmd_args += ["--limit", str(self.dry_limit)]
                if self.args.resume:
                    cmd_args.append("--resume")
                run_py(TOOLS / "native_records.py", cmd_args, log_rec, timeout=7200)
                files.append(out_file)
            files.append(cfg)
        result = {
            "quant": quant,
            "datasets": {d: {"path": str(self.out / "http" / f"{self.record_prefix}-{quant}-{d}.jsonl"),
                             "sha256": sha256_file(self.out / "http" / f"{self.record_prefix}-{quant}-{d}.jsonl")}
                         for d in datasets},
            "server_wait_s": round(srv.wait_s, 3),
        }
        return result, files

    # ---------------------------------------------------------------- step b
    def step_gates(self, quant: str):
        q = self.qinfo(quant)
        out_dir = self.out / "gates"
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        result = {"quant": quant, "gates": {}, "report_only_q4_vs_q8": {}}
        for dataset in ("cases-v1", "options", "teacher300"):
            test = self.out / "http" / f"{self.record_prefix}-{quant}-{dataset}.jsonl"
            if not test.exists():
                raise RuntimeError(f"missing native records: {test}")
            ref = QUANTS[quant]["gates"][dataset]
            ref_used = align_ref_for_test(ref, test, out_dir / "refs", f"{quant}-{dataset}")
            js = out_dir / f"{quant}-{dataset}.json"
            md = out_dir / f"{quant}-{dataset}.md"
            txt = out_dir / f"{quant}-{dataset}.txt"
            cmd = [PY_REF, str(TOOLS / "diff.py"), "--ref", str(ref_used), "--test", str(test),
                   "--json-out", str(js), "--md-out", str(md),
                   "--gate", "--profile", "calibrated-v2"]
            rc = run_cmd(cmd, txt, allow_fail=self.dry)
            gate_passed = None
            if js.exists():
                data = json.loads(js.read_text())
                test_entry = next(iter(data.get("tests", {}).values()), {})
                gate = test_entry.get("gate")
                gate_passed = bool(gate.get("passed")) if isinstance(gate, dict) else None
            result["gates"][dataset] = {"exit": rc, "passed": gate_passed,
                                        "json": str(js), "md": str(md), "txt": str(txt)}
            files += [js, md, txt]
            if rc != 0 and not self.dry:
                raise RuntimeError(f"gate FAILED for {quant}/{dataset} (rc={rc}, see {txt})")
        # Report-only: Q4_K_M vs Q8_0 oracle (quantization quality cost, separate from engine fidelity)
        if quant == "q4km":
            quality_dir = self.out / "quality"
            quality_dir.mkdir(parents=True, exist_ok=True)
            for dataset in ("cases-v1", "options", "teacher300"):
                test = self.out / "http" / f"{self.record_prefix}-q4km-{dataset}.jsonl"
                ref = Q8_ORACLES[dataset]
                ref_used = align_ref_for_test(ref, test, quality_dir / "refs", f"q4km-vs-q8-{dataset}")
                js = quality_dir / f"q4km-vs-q8_0-{dataset}.json"
                md = quality_dir / f"q4km-vs-q8_0-{dataset}.md"
                txt = quality_dir / f"q4km-vs-q8_0-{dataset}.txt"
                cmd = [PY_REF, str(TOOLS / "diff.py"), "--ref", str(ref_used), "--test", str(test),
                       "--json-out", str(js), "--md-out", str(md), "--allow-cross-model"]
                rc = run_cmd(cmd, txt)
                label = "# Quantization quality (report-only, not a gate)\n\n"
                if md.exists():
                    body = md.read_text(encoding="utf-8")
                    if not body.startswith(label):
                        md.write_text(label + body, encoding="utf-8")
                result["report_only_q4_vs_q8"][dataset] = {"exit": rc, "json": str(js), "md": str(md),
                                                           "label": "Quantization quality (report-only, not a gate)"}
                files += [js, md, txt]
        return result, files

    # ---------------------------------------------------------------- step c
    def step_determinism(self, quant: str):
        q = self.qinfo(quant)
        out_dir = self.out / "determinism"
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        options_cases = DATASETS["options"]["cases"]
        template = self.template_for(quant, "options")

        def record_options(tag: str, env_extra: dict | None):
            cfg = self.out / "configs" / f"{self.record_prefix}-{quant}-{tag}.json"
            log = self.out / "logs" / f"server-{self.record_prefix}-{quant}-{tag}.log"
            engine_log = log.with_suffix(".engine.log")
            port = free_port()
            write_server_config(cfg, engine=self.engine, model=q["model"], model_sha=q["sha"],
                                model_dir=DECIDER_DIR, device=self.device, ctx=self.ctx,
                                log_path=engine_log, env_extra=env_extra)
            out_file = out_dir / f"{self.record_prefix}-{quant}-{tag}.jsonl"
            log_rec = self.out / "logs" / f"record-{self.record_prefix}-{quant}-{tag}.log"
            with ServerHandle(cfg, port, log, extra_env={"TINTERO_SYSTEMONE_INCLUDE_LOGITS": "1"}) as srv:
                args = [
                    "--http", srv.url, "--model", str(q["model"]), "--model-dir", str(DECIDER_DIR),
                    "--cases", str(options_cases), "--oracle", str(template), "--out", str(out_file),
                    "--backend", self.device, "--engine-label", self.engine_label,
                    "--engine-commit", self.repo["commit"], "--device", self.device_label,
                    "--max-context", str(self.ctx), "--timeout", "3600",
                    "--progress-every", "10", "--record-backend", f"native-{self.device}-http",
                ]
                if self.dry_limit:
                    args += ["--limit", str(self.dry_limit)]
                if self.args.resume:
                    args.append("--resume")
                run_py(TOOLS / "native_records.py", args, log_rec, timeout=7200)
            return out_file, cfg

        base = self.out / "http" / f"{self.record_prefix}-{quant}-options.jsonl"
        if not base.exists():
            raise RuntimeError(f"missing first options run: {base}")
        repeat_path, cfg_repeat = record_options("options-repeat", None)
        repeat_cmp = compare_record_logits(base, repeat_path)

        off_path, cfg_off = record_options("options-snapshot-off", {"TINTERO_SCORE_NO_SNAPSHOT": "1"})
        snapshot_cmp = compare_record_logits(base, off_path)

        info_probe = {}
        if self.device == "hip":
            default_info = probe_engine_info(self.engine, q["model"], self.device, None,
                                             out_dir / f"{quant}-info-default.json")
            off_info = probe_engine_info(self.engine, q["model"], self.device,
                                         {"TINTERO_SCORE_NO_SNAPSHOT": "1"},
                                         out_dir / f"{quant}-info-snapshot-off.json")
            if not default_info["info"] or "score_snapshot=0" in default_info["info"]:
                raise RuntimeError(f"default INFO unexpectedly has score_snapshot=0: {default_info['info']}")
            if not off_info["info"] or "score_snapshot=0" not in off_info["info"]:
                raise RuntimeError(f"snapshot-off INFO lacks score_snapshot=0: {off_info['info']}")
            if "decision=1 score_v=2" not in off_info["info"]:
                raise RuntimeError(f"snapshot-off INFO lacks decision fields: {off_info['info']}")
            info_probe = {"default": default_info["info"], "snapshot_off": off_info["info"]}
            files += [out_dir / f"{quant}-info-default.json", out_dir / f"{quant}-info-snapshot-off.json"]

        result = {
            "quant": quant,
            "repeat": repeat_cmp,
            "snapshot_on_vs_off": snapshot_cmp,
            "info_probe": info_probe,
            "paths": {"repeat": str(repeat_path), "snapshot_off": str(off_path)},
        }
        files += [base, repeat_path, off_path, cfg_repeat, cfg_off]
        if not repeat_cmp["bitwise_identical"]:
            raise RuntimeError(f"determinism repeat is NOT bitwise identical for {quant}: {repeat_cmp}")
        return result, files

    # ---------------------------------------------------------------- step d
    def step_cross(self, quant: str):
        out_dir = self.out / "cross"
        out_dir.mkdir(parents=True, exist_ok=True)
        files = []
        result = {"quant": quant, "datasets": {}}
        for dataset in ("cases-v1", "options", "teacher300"):
            test = self.out / "http" / f"{self.record_prefix}-{quant}-{dataset}.jsonl"
            ref = QUANTS[quant]["sycl"][dataset]
            if not ref.exists():
                raise RuntimeError(f"missing SYCL record file {ref} (regenerate SYCL Q8_0/Q4_K_M records first)")
            ref_used = align_ref_for_test(ref, test, out_dir / "refs", f"{quant}-{dataset}-sycl")
            js = out_dir / f"{quant}-{dataset}.json"
            md = out_dir / f"{quant}-{dataset}.md"
            txt = out_dir / f"{quant}-{dataset}.txt"
            cmd = [PY_REF, str(TOOLS / "diff.py"), "--ref", str(ref_used), "--test", str(test),
                   "--json-out", str(js), "--md-out", str(md)]
            rc = run_cmd(cmd, txt)
            result["datasets"][dataset] = {"exit": rc, "json": str(js), "md": str(md), "txt": str(txt)}
            files += [js, md, txt]
        return result, files

    # ---------------------------------------------------------------- step e
    def measure_cmd(self, quant: str, variant: str, out_json: Path, log: Path):
        q = self.qinfo(quant)
        cmd_args = [
            "--engine", str(self.engine), "--model", str(q["model"]), "--model-dir", str(DECIDER_DIR),
            "--backend", self.device, "--max-context", "4096", "--out", str(out_json),
        ]
        if self.device == "sycl":
            cmd_args += ["--engine-arg=--cache-mib", "--engine-arg=4096", "--engine-arg=--preload-projections"]
        if self.device == "hip":
            cmd_args += ["--env", "TINTERO_QWEN4_MTP=0"]
        if variant == "snapshot-off":
            cmd_args += ["--env", "TINTERO_SCORE_NO_SNAPSHOT=1"]
        if self.dry:
            cmd_args += ["--short-tokens", "8", "--long-tokens", "16",
                         "--short-questions", "1,2", "--long-questions", "1,2",
                         "--repeats-1q", "1", "--repeats-8q", "1", "--warmup", "1",
                         "--idle-seconds", "1"]
        else:
            cmd_args += ["--short-tokens", "64", "--long-tokens", "1024",
                         "--short-questions", "1,8", "--long-questions", "1,8,16,32",
                         "--repeats-1q", "20", "--repeats-8q", "10", "--repeats-other", "10",
                         "--warmup", "2", "--idle-seconds", "30"]
        env = clean_engine_env(None, keep_hip=(self.device == "hip"))
        run_py(TOOLS / "measure_score.py", cmd_args, log, env=env, timeout=14400)
        return out_json

    def step_bench_scenarios(self, quant: str, variant: str):
        out_json = self.out / "bench" / f"{self.record_prefix}-{quant}-{variant}.json"
        log = self.out / "logs" / f"measure-{self.record_prefix}-{quant}-{variant}.log"
        self.measure_cmd(quant, variant, out_json, log)
        data = json.loads(out_json.read_text())
        result = {"quant": quant, "variant": variant, "json": str(out_json),
                  "state_mode": data.get("state_mode"),
                  "state_mode_label": data.get("state_mode_label"),
                  "energy_label": data.get("energy_label"),
                  "power_cap_w": data.get("power_cap_w"),
                  "scenarios": {k: {
                      "p50_ms": v.get("latency_ms", {}).get("p50"),
                      "p95_ms": v.get("latency_ms", {}).get("p95"),
                      "p99_ms": v.get("latency_ms", {}).get("p99"),
                      "decisions_per_s": v.get("decisions_per_s"),
                      "engine_prefill_ms_p50": v.get("engine_timings_ms", {}).get("prefill_ms", {}).get("p50"),
                      "engine_rows_ms_p50": v.get("engine_timings_ms", {}).get("rows_ms", {}).get("p50"),
                      "energy_joules_per_decision": v.get("energy_joules_per_decision"),
                      "energy_joules_per_decision_net": v.get("energy_joules_per_decision_net"),
                      "mean_power_ge_95pct_cap": v.get("mean_power_ge_95pct_cap"),
                      "distinct_prefixes": v.get("distinct_prefixes"),
                      "state_tokens_min": v.get("state_tokens_min"),
                      "state_tokens_max": v.get("state_tokens_max"),
                  } for k, v in data.get("scenarios", {}).items()},
                  "idle_before": data.get("idle_before"),
                  "idle_after": data.get("idle_after"),
                  "idle_power_w": data.get("idle_power_w"),
                  "energy_method": data.get("energy_method")}
        return result, [out_json]

    def step_bench_concurrency(self, quant: str):
        q = self.qinfo(quant)
        out_json = self.out / "bench" / f"{self.record_prefix}-{quant}-concurrency.json"
        log_meas = self.out / "logs" / f"measure-{self.record_prefix}-{quant}-concurrency.log"
        cfg = self.out / "configs" / f"{self.record_prefix}-{quant}-concurrency.json"
        log_srv = self.out / "logs" / f"server-{self.record_prefix}-{quant}-concurrency.log"
        engine_log = log_srv.with_suffix(".engine.log")
        port = free_port()
        write_server_config(cfg, engine=self.engine, model=q["model"], model_sha=q["sha"],
                            model_dir=DECIDER_DIR, device=self.device, ctx=self.ctx,
                            log_path=engine_log)
        with ServerHandle(cfg, port, log_srv) as srv:
            cmd_args = [
                "--http-url", srv.url, "--model-dir", str(DECIDER_DIR), "--backend", self.device,
                "--out", str(out_json), "--server-pid", str(srv.proc.pid),
                "--concurrency-levels", "1,2,4,8",
                "--concurrency-questions", "1",
                "--concurrency-requests", "2" if self.dry else "10",
            ]
            if self.dry:
                cmd_args += ["--short-tokens", "8", "--idle-seconds", "1"]
            else:
                cmd_args += ["--short-tokens", "64", "--idle-seconds", "30"]
            env = clean_engine_env(None, keep_hip=(self.device == "hip"))
            run_py(TOOLS / "measure_score.py", cmd_args, log_meas, env=env, timeout=14400)
            data = json.loads(out_json.read_text())
        result = {"quant": quant, "json": str(out_json),
                  "state_mode": data.get("state_mode"),
                  "state_mode_label": data.get("state_mode_label"),
                  "state_meta": data.get("state_meta"),
                  "energy_label": data.get("energy_label"),
                  "power_cap_w": data.get("power_cap_w"),
                  "levels": {k: {
                      "clients": v.get("clients"),
                      "requests_per_s": v.get("requests_per_s"),
                      "decisions_per_s": v.get("decisions_per_s"),
                      "p50_ms": v.get("latency_ms", {}).get("p50"),
                      "p95_ms": v.get("latency_ms", {}).get("p95"),
                      "p99_ms": v.get("latency_ms", {}).get("p99"),
                      "engine_prefill_ms_p50": v.get("engine_timings_ms", {}).get("prefill_ms", {}).get("p50"),
                      "engine_rows_ms_p50": v.get("engine_timings_ms", {}).get("rows_ms", {}).get("p50"),
                      "energy_joules_per_decision": v.get("energy_joules_per_decision"),
                      "energy_joules_per_decision_net": v.get("energy_joules_per_decision_net"),
                      "mean_power_ge_95pct_cap": v.get("mean_power_ge_95pct_cap"),
                      "error_count": v.get("error_count"),
                  } for k, v in data.get("concurrency", {}).items()},
                  "idle_before": data.get("idle_before"),
                  "idle_power_w": data.get("idle_power_w")}
        return result, [out_json]

    # ---------------------------------------------------------------- step f
    def step_parity(self):
        log = self.logs / "qwen35-parity.log"
        if self.device == "hip":
            run_py(ROOT / "tools" / "qwen35_gpu_parity.py", [str(self.engine)], log, timeout=3600)
            result = {"kind": "qwen35_gpu_parity", "engine": str(self.engine), "rc": 0}
        else:
            args = [str(self.engine), "--weight-types", "Q8_0", "--prompt-lengths", "6",
                    "--gen", "2", "--cache-mib", "512"]
            run_py(ROOT / "tools" / "qwen35_sycl_parity.py", args, log, timeout=1800)
            result = {"kind": "qwen35_sycl_parity(dry)", "engine": str(self.engine), "rc": 0}
        return result, [log]

    def step_gen_baseline(self):
        if self.device == "hip":
            return self.run_hip_gen_baseline()
        q = self.qinfo("q8_0")
        out_base = self.out / "gen" / "dryrun-sycl-decider-gen-baseline.json"
        out_base.parent.mkdir(parents=True, exist_ok=True)
        log = self.logs / "gen-baseline.log"
        # sycl_gen_baseline CLI: record/check subcommands.
        rec_args = [str(self.engine), str(q["model"]), "--out", str(out_base), "--backend", "sycl",
                    "--max-context", "2048", "--cache-mib", "4096", "--timeout", "60",
                    "--max-prompts", "1", "--gen-override", "2", "--no-sampled"]
        run_py(TOOLS / "sycl_gen_baseline.py", ["record", *rec_args], log, timeout=600)
        checks = {}
        for label, flags in (("without_decision", []), ("with_decision", ["--decision"]),
                             ("with_decision_interleaved", ["--decision", "--interleave-score"]),
                             ("without_decision_interleaved", ["--interleave-score"])):
            chk_log = self.logs / f"gen-baseline-{label}.log"
            chk_args = [str(self.engine), str(q["model"]), "--baseline", str(out_base), "--backend", "sycl",
                        "--max-context", "2048", "--cache-mib", "4096", "--timeout", "60",
                        "--max-prompts", "1", *flags]
            run_py(TOOLS / "sycl_gen_baseline.py", ["check", *chk_args], chk_log, timeout=600)
            checks[label] = {"log": str(chk_log), "rc": 0}
        result = {"kind": "sycl_gen_baseline(dry)", "baseline": str(out_base), "checks": checks}
        return result, [out_base, log, *[Path(v["log"]) for v in checks.values()]]

    def _run_cli_gen(self, engine: Path, model: Path, prompt: list[int], gen: int, *,
                     decision: bool, dump: Path, env: dict, ctx: int, extra_args: list[str]) -> tuple[list[int], str]:
        dump.unlink(missing_ok=True)
        cmd = [str(engine), "--model", str(model), "--tokens", ",".join(map(str, prompt)),
               "--gen", str(gen), "--max-context", str(ctx), *extra_args]
        if decision:
            cmd.append("--decision")
        child_env = dict(env)
        child_env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump)
        res = subprocess.run(cmd, env=child_env, capture_output=True, text=True, timeout=600)
        if res.returncode != 0:
            raise RuntimeError(f"CLI gen failed rc={res.returncode}: {res.stderr[-1500:]}")
        line = next((l for l in res.stdout.splitlines() if l.startswith("generated:")), None)
        if line is None:
            raise RuntimeError(f"no generated line: {res.stdout[-1000:]}")
        tokens = [int(x) for x in line.split(":", 1)[1].split()]
        if not dump.exists():
            raise RuntimeError(f"no logits dump at {dump}")
        return tokens, sha256_file(dump)

    def _serve_session(self, engine: Path, model: Path, *, decision: bool, ctx: int,
                       dump: Path, env: dict, extra_args: list[str], eos_sentinel: int):
        class Session:
            def __init__(s):
                cmd = [str(engine), "--model", str(model), "--max-context", str(ctx), "--serve",
                       "--eos", str(eos_sentinel), *extra_args]
                if decision:
                    cmd.append("--decision")
                s.env = dict(env)
                s.env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump)
                s.dump = dump
                s.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=subprocess.PIPE, text=True, bufsize=1, env=s.env)
                s.info = None
                s.ready = None
                assert s.proc.stdout is not None
                for line in s.proc.stdout:
                    text = line.rstrip("\r\n")
                    if text.startswith("INFO "):
                        s.info = text
                    elif text.startswith("READY"):
                        s.ready = text
                        break
                else:
                    err = s.proc.stderr.read()[-2000:] if s.proc.stderr else ""
                    raise RuntimeError(f"serve exited before READY: {err}")

            def score(s, line: str) -> str:
                assert s.proc.stdin is not None and s.proc.stdout is not None
                s.proc.stdin.write(line + "\n")
                s.proc.stdin.flush()
                last = None
                for raw in s.proc.stdout:
                    text = raw.rstrip("\r\n")
                    if text.startswith(("SDONE ", "SERR ")):
                        last = text
                        break
                    if text.startswith("SL "):
                        continue
                if last is None:
                    raise RuntimeError("engine EOF during SCORE")
                return last

            def gen(s, prompt: list[int], limit: int, options: str = "") -> tuple[list[int], str | None]:
                assert s.proc.stdin is not None and s.proc.stdout is not None
                s.dump.unlink(missing_ok=True)
                words = ["GEN", str(limit)]
                if options:
                    words.extend(options.split())
                words.append(",".join(map(str, prompt)))
                s.proc.stdin.write(" ".join(words) + "\n")
                s.proc.stdin.flush()
                tokens = []
                err = None
                for raw in s.proc.stdout:
                    text = raw.rstrip("\r\n")
                    if text.startswith("T "):
                        tokens.append(int(text.split()[1]))
                    elif text.startswith("ERR "):
                        err = text
                    elif text.startswith("DONE "):
                        if err:
                            raise RuntimeError(err)
                        h = sha256_file(s.dump) if s.dump.exists() else None
                        return tokens, h
                raise RuntimeError("engine EOF during GEN")

            def close(s):
                try:
                    if s.proc.stdin:
                        s.proc.stdin.write("QUIT\n")
                        s.proc.stdin.flush()
                except Exception:
                    pass
                try:
                    s.proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    s.proc.kill()
                    s.proc.wait(timeout=5)

        return Session()

    def run_hip_gen_baseline(self):
        q = self.qinfo("q8_0")
        if not HIP_BASELINE.exists():
            raise RuntimeError(f"HIP GEN baseline missing: {HIP_BASELINE}")
        base_records = [json.loads(l) for l in HIP_BASELINE.read_text().splitlines() if l.strip()]
        first = {}
        order = []
        for rec in base_records:
            pid = rec["prompt_id"]
            if pid not in first:
                first[pid] = rec
                order.append(pid)
        env = clean_engine_env(None, keep_hip=True)
        log = self.logs / "hip-gen-replay.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        details = {"cli": {}, "serve": {}, "sampled": {}}
        ok = True
        dump_dir = self.out / "gen" / "logits"
        dump_dir.mkdir(parents=True, exist_ok=True)
        dump = dump_dir / "hip-gen.f32"
        with open(log, "a", encoding="utf-8") as lf:
            for decision in (False, True):
                label = "cli_decision_on" if decision else "cli_decision_off"
                rows = {}
                for pid in order:
                    base = first[pid]
                    prompt = base["prompt_ids"]
                    tokens, s1 = self._run_cli_gen(self.engine, q["model"], prompt, base["gen"],
                                                   decision=decision, dump=dump, env=env, ctx=128, extra_args=[])
                    tokens2, s2 = self._run_cli_gen(self.engine, q["model"], prompt + [tokens[0]], 1,
                                                    decision=decision, dump=dump, env=env, ctx=128, extra_args=[])
                    match = (tokens == base["tokens"] and s1 == base["first_steps"][0]["logits_sha256"]
                             and s2 == base["first_steps"][1]["logits_sha256"])
                    ok &= match
                    rows[pid] = {"match": match, "tokens_match": tokens == base["tokens"],
                                 "step1_match": s1 == base["first_steps"][0]["logits_sha256"],
                                 "step2_match": s2 == base["first_steps"][1]["logits_sha256"]}
                    lf.write(f"[{label}] {pid}: {rows[pid]}\n")
                details["cli"][label] = rows

            sampled_specs = [
                ("capital_es_sampled", [8482, 6511, 401, 54614, 1477], 8,
                 "temperature=0.8 top_k=8 seed=123"),
                ("hello_sampled", [9419], 8, "temperature=0.8 top_k=8 seed=123"),
            ]
            sampled_ref = None
            for mode_name, decision, interleave in (
                ("serve_off", False, False),
                ("serve_on", True, False),
                ("serve_on_interleaved", True, True),
            ):
                session = self._serve_session(self.engine, q["model"], decision=decision, ctx=128,
                                              dump=dump, env=env, extra_args=[], eos_sentinel=248320)
                try:
                    if decision:
                        if not sess_info_has(session.info, ("decision=1", "score_v=2")):
                            ok = False
                            lf.write(f"[{mode_name}] bad INFO: {session.info}\n")
                    else:
                        if session.info and "decision=" in session.info:
                            ok = False
                            lf.write(f"[{mode_name}] decision field without --decision: {session.info}\n")
                    rows = {}
                    for pi, pid in enumerate(order):
                        base = first[pid]
                        p = base["prompt_ids"]
                        if interleave:
                            L = len(p)
                            suffix = [11, 22]
                            slots = [L - 1, L + 1] if L > 1 else [0, 1]
                            cands = [0, 1, 11, 353, 248044]
                            row_slots = ",".join(map(str, slots))
                            row_cands = ";".join(",".join(map(str, cands)) for _ in slots)
                            row_suffix = ",".join(map(str, suffix))
                            reply = session.score(
                                f"SCORE rid={1000 + pi} v=2 prefix={','.join(map(str, p))} "
                                f"row={row_slots}/{row_cands}/{row_suffix}")
                            if not reply.startswith(f"SDONE {1000 + pi} "):
                                ok = False
                                lf.write(f"[{mode_name}] SCORE failed: {reply}\n")
                        elif not decision:
                            reply = session.score(f"SCORE rid={7000 + pi} v=2 prefix=- row=0/1/5")
                            if not reply.startswith(f"SERR {7000 + pi} decision_disabled "):
                                ok = False
                                lf.write(f"[{mode_name}] disabled SCORE reply: {reply}\n")
                        tokens, s1 = session.gen(p, base["gen"])
                        if interleave:
                            reply = session.score(
                                f"SCORE rid={2000 + pi} v=2 prefix={','.join(map(str, p[:max(1, len(p) // 2)]))} "
                                f"row=0/0,1/{','.join(map(str, p))}")
                            if not reply.startswith(f"SDONE {2000 + pi} "):
                                ok = False
                        tokens2, s2 = session.gen(p + [tokens[0]], 1)
                        match = (tokens == base["tokens"] and s1 == base["first_steps"][0]["logits_sha256"]
                                 and s2 == base["first_steps"][1]["logits_sha256"])
                        ok &= match
                        rows[pid] = {"match": match, "tokens_match": tokens == base["tokens"],
                                     "step1_match": s1 == base["first_steps"][0]["logits_sha256"],
                                     "step2_match": s2 == base["first_steps"][1]["logits_sha256"]}
                        lf.write(f"[{mode_name}] {pid}: {rows[pid]}\n")
                    details["serve"][mode_name] = rows
                    # Sampled GEN: repeatable and identical across --decision / interleaved SCORE.
                    sampled_tokens = {}
                    for sid, prompt, gen, options in sampled_specs:
                        a, _ = session.gen(prompt, gen, options)
                        b, _ = session.gen(prompt, gen, options)
                        match = a == b
                        ok &= match
                        sampled_tokens[sid] = {"tokens": a, "repeatable": match}
                    if sampled_ref is None:
                        sampled_ref = {sid: v["tokens"] for sid, v in sampled_tokens.items()}
                    else:
                        for sid, v in sampled_tokens.items():
                            same = v["tokens"] == sampled_ref.get(sid)
                            v["matches_first_mode"] = same
                            ok &= same
                    details["sampled"][mode_name] = sampled_tokens
                    lf.write(f"[{mode_name}] sampled: {sampled_tokens}\n")
                finally:
                    session.close()
        result = {"kind": "hip_gen_baseline_replay", "baseline": str(HIP_BASELINE),
                  "all_pass": bool(ok), "details": details, "log": str(log)}
        out_json = self.out / "gen" / "hip-gen-baseline-replay.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(result, indent=2) + "\n")
        if not ok:
            raise RuntimeError(f"HIP GEN baseline replay FAILED (see {out_json} / {log})")
        return result, [out_json, log]

    def _cli_gen_prompts(self, binary: Path, model: Path, prompts: list[list[int]], gen: int,
                         ctx: int, env: dict, extra_args: list[str], dump: Path) -> list[dict]:
        out = []
        for prompt in prompts:
            tokens, h1 = self._run_cli_gen(binary, model, prompt, gen, decision=False,
                                           dump=dump, env=env, ctx=ctx, extra_args=extra_args)
            tokens2, h2 = self._run_cli_gen(binary, model, prompt + [tokens[0]], 1, decision=False,
                                            dump=dump, env=env, ctx=ctx, extra_args=extra_args)
            if tokens2 and tokens2[0] != tokens[1]:
                raise RuntimeError(f"step2 token mismatch: {tokens2[0]} != {tokens[1]}")
            out.append({"prompt_ids": prompt, "tokens": tokens, "step1_logits_sha256": h1,
                        "step2_logits_sha256": h2})
        return out

    def _serve_gen_prompts(self, binary: Path, model: Path, prompts: list[list[int]], gen: int,
                           ctx: int, env: dict, extra_args: list[str], eos_sentinel: int,
                           dump: Path, timeout: float = 1800.0) -> list[dict]:
        session_env = dict(env)
        session_env["TINTERO_QWEN4_DUMP_LOGITS"] = str(dump)
        cmd = [str(binary), "--model", str(model), "--max-context", str(ctx), "--serve"]
        if eos_sentinel is not None:
            cmd += ["--eos", str(eos_sentinel)]
        cmd += extra_args
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1, env=session_env)
        info = None
        ready = None
        try:
            assert proc.stdin is not None and proc.stdout is not None
            for line in proc.stdout:
                text = line.rstrip("\r\n")
                if text.startswith("INFO "):
                    info = text
                elif text.startswith("READY"):
                    ready = text
                    break
            if ready is None:
                raise RuntimeError(f"{binary} serve exited before READY: {proc.stderr.read()[-2000:] if proc.stderr else ''}")
            out = []
            for prompt in prompts:
                dump.unlink(missing_ok=True)
                proc.stdin.write(f"GEN {gen} " + ",".join(map(str, prompt)) + "\n")
                proc.stdin.flush()
                tokens = []
                err = None
                for raw in proc.stdout:
                    text = raw.rstrip("\r\n")
                    if text.startswith("T "):
                        tokens.append(int(text.split()[1]))
                    elif text.startswith("ERR "):
                        err = text
                    elif text.startswith("DONE "):
                        if err:
                            raise RuntimeError(err)
                        break
                else:
                    raise RuntimeError("engine EOF during GEN")
                if len(tokens) != gen:
                    raise RuntimeError(f"expected {gen} tokens, got {len(tokens)} (DONE {text})")
                if not dump.exists():
                    raise RuntimeError(f"missing dump {dump}")
                h1 = sha256_file(dump)
                dump.unlink(missing_ok=True)
                proc.stdin.write(f"GEN 1 " + ",".join(map(str, prompt + [tokens[0]])) + "\n")
                proc.stdin.flush()
                tokens2 = []
                err = None
                for raw in proc.stdout:
                    text = raw.rstrip("\r\n")
                    if text.startswith("T "):
                        tokens2.append(int(text.split()[1]))
                    elif text.startswith("ERR "):
                        err = text
                    elif text.startswith("DONE "):
                        if err:
                            raise RuntimeError(err)
                        break
                else:
                    raise RuntimeError("engine EOF during GEN step2")
                if tokens2 and tokens2[0] != tokens[1]:
                    raise RuntimeError(f"step2 token mismatch: {tokens2[0]} != {tokens[1]}")
                h2 = sha256_file(dump) if dump.exists() else None
                out.append({"prompt_ids": prompt, "tokens": tokens, "step1_logits_sha256": h1,
                            "step2_logits_sha256": h2})
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            except Exception:
                pass
            proc.wait(timeout=30)
            return out
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)

    def step_production_parity(self):
        out_dir = self.out / "gen"
        out_dir.mkdir(parents=True, exist_ok=True)
        log = self.logs / "production-parity.log"
        if self.device == "hip":
            if not self.main_binary.exists():
                raise RuntimeError(f"main @a7cc972d binary missing: {self.main_binary}; build it in prep")
            orig = json.loads(PROD_CONFIG.read_text())
            reduced = json.loads(PROD_CONFIG.read_text())
            args = list(reduced.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = "32768"
            elif "--ctx" in args[:-1]:
                args[args.index("--ctx") + 1] = "32768"
            else:
                args += ["--max-context", "32768"]
            reduced["args"] = args
            reduced_cfg = out_dir / "qwen4-254k-reduced.json"
            reduced_cfg.write_text(json.dumps(reduced, indent=2) + "\n")
            cwd = Path(orig.get("cwd") or ".")
            model_arg = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--model", "--native")), None)
            if not model_arg:
                raise RuntimeError("production config has no --model")
            model = Path(model_arg)
            if not model.is_absolute():
                model = (cwd / model).resolve()
            if not model.exists():
                raise RuntimeError(f"production model missing: {model}")
            env = clean_engine_env(None, keep_hip=True)
            for k, v in (reduced.get("env") or {}).items():
                env[str(k)] = str(v)
            env["TINTERO_QWEN4_MTP"] = "0"   # window constraint, same for both binaries
            env["TINTERO_QWEN4_BATCH"] = "1"  # single-session GEN protocol for the parity replay
            env["ROCR_VISIBLE_DEVICES"] = os.environ.get("ROCR_VISIBLE_DEVICES", "GPU-2efd8f23eda6409f")
            # Tokenize fixed text prompts with the model's own tokenizer.
            prompts_text = [
                "The capital of France is",
                "What is 17 + 17?",
                "Write a short greeting.",
                "Explain in one sentence why the sky is blue.",
                "List three primary colors.",
            ]
            from serve.server import gguf_frontend
            tok, _tmpl = gguf_frontend(model)
            prompts = [tok.encode(t) for t in prompts_text]
            extra_args: list[str] = []
            eos_sentinel = 2147483647
            gen = 128
            ctx = 32768
        else:
            # Dry-run: synthetic mini qwen35 with the branch SYCL binary as both sides.
            import tempfile
            from qwen35_gpu_parity import build_mini_qwen35
            mini_dir = out_dir / "dryrun-mini"
            mini_dir.mkdir(parents=True, exist_ok=True)
            mini = mini_dir / "mini_qwen35.gguf"
            if not mini.exists():
                model_path = build_mini_qwen35(mini_dir, ctx_len=128)
                if Path(model_path) != mini:
                    Path(model_path).rename(mini)
            model = mini
            reduced_cfg = out_dir / "dryrun-mini-config.json"
            reduced_cfg.write_text(json.dumps({"model": str(mini), "context": 64}, indent=2) + "\n")
            prompts_text = []
            prompts = [[1, 2, 3, 4], [5, 6, 7], [8, 9], [10, 11, 12], [13, 14]]
            env = clean_engine_env({"TINTERO_QWEN4_MTP": "0"})
            extra_args = ["--cache-mib", "512", "--preload-projections"]
            eos_sentinel = None
            gen = 2
            ctx = 64
            self.main_binary = self.engine  # dry-run: same SYCL binary stands in for main
        dump_dir = out_dir / "logits"
        dump_dir.mkdir(parents=True, exist_ok=True)
        if self.device == "hip":
            branch_rows = self._serve_gen_prompts(self.engine, model, prompts, gen, ctx, env,
                                                  extra_args, eos_sentinel, dump_dir / "branch.f32")
            main_rows = self._serve_gen_prompts(self.main_binary, model, prompts, gen, ctx, env,
                                                extra_args, eos_sentinel, dump_dir / "main.f32")
        else:
            branch_rows = self._cli_gen_prompts(self.engine, model, prompts, gen, ctx, env,
                                                extra_args, dump_dir / "branch.f32")
            main_rows = self._cli_gen_prompts(self.main_binary, model, prompts, gen, ctx, env,
                                              extra_args, dump_dir / "main.f32")
        comparisons = []
        ok = True
        for i, (b, m) in enumerate(zip(branch_rows, main_rows)):
            tokens_equal = b["tokens"] == m["tokens"]
            h1_equal = b["step1_logits_sha256"] == m["step1_logits_sha256"]
            h2_equal = b["step2_logits_sha256"] == m["step2_logits_sha256"]
            match = tokens_equal and h1_equal and h2_equal
            ok &= match
            comparisons.append({
                "prompt_index": i,
                "prompt_text": prompts_text[i] if i < len(prompts_text) else None,
                "prompt_ids_len": len(prompts[i]),
                "tokens_equal": tokens_equal,
                "step1_logits_equal": h1_equal,
                "step2_logits_equal": h2_equal,
                "match": match,
                "branch_step1_sha256": b["step1_logits_sha256"],
                "main_step1_sha256": m["step1_logits_sha256"],
            })
        result = {
            "kind": "production_qwen4_parity" if self.device == "hip" else "dryrun_synthetic_parity",
            "all_pass": bool(ok),
            "model": str(model),
            "model_sha256": sha256_file(model) if self.device == "hip" else None,
            "config_source": str(PROD_CONFIG) if self.device == "hip" else None,
            "config_source_sha256": sha256_file(PROD_CONFIG) if self.device == "hip" and PROD_CONFIG.exists() else None,
            "reduced_config": str(reduced_cfg),
            "context": ctx,
            "gen": gen,
            "branch_binary": str(self.engine),
            "main_binary": str(self.main_binary),
            "comparisons": comparisons,
        }
        out_json = out_dir / "production-parity.json"
        out_json.write_text(json.dumps(result, indent=2) + "\n")
        log.write_text(json.dumps(result, indent=2) + "\n")
        if not ok:
            raise RuntimeError(f"production/synthetic GEN parity FAILED (see {out_json})")
        return result, [out_json, reduced_cfg]

    def _serve_gen_tokens(self, binary: Path, model: Path, prompts: list[list[int]], gen: int,
                          ctx: int, env: dict, extra_args: list[str], eos_sentinel: int | None,
                          timeout: float = 1800.0) -> list[list[int]]:
        """Greedy GEN tokens only; supports both single-serve and batched rid= protocols.

        ``timeout`` is one monotonic deadline for the whole session (READY and every GEN line).
        stdout and stderr are read on threads so a silent engine cannot block past it and a chatty
        stderr cannot fill its pipe; on timeout or error the child is killed and reaped."""
        import collections
        import queue
        import threading

        deadline = time.monotonic() + float(timeout)
        session_env = dict(env)
        cmd = [str(binary), "--model", str(model), "--max-context", str(ctx), "--serve"]
        if eos_sentinel is not None:
            cmd += ["--eos", str(eos_sentinel)]
        cmd += extra_args
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1, env=session_env)
        lines: queue.Queue = queue.Queue()
        err_tail: collections.deque = collections.deque(maxlen=200)

        def pump_stdout():
            try:
                for raw in proc.stdout:
                    lines.put(raw)
            finally:
                lines.put(None)

        def pump_stderr():
            for raw in proc.stderr:
                err_tail.append(raw)

        readers = [threading.Thread(target=pump_stdout, daemon=True),
                   threading.Thread(target=pump_stderr, daemon=True)]
        for t in readers:
            t.start()

        def next_line(what: str) -> str | None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"{binary} serve timed out after {timeout:g} s waiting for {what}")
            try:
                return lines.get(timeout=remaining)
            except queue.Empty:
                raise TimeoutError(f"{binary} serve timed out after {timeout:g} s waiting for {what}") from None

        try:
            assert proc.stdin is not None
            ready = None
            while True:
                raw = next_line("READY")
                if raw is None:
                    break
                if raw.startswith("READY"):
                    ready = raw.rstrip("\r\n")
                    break
            if ready is None:
                readers[1].join(timeout=1.0)
                raise RuntimeError(f"{binary} serve exited before READY: {''.join(err_tail)[-2000:]}")
            use_rid = "multi=" in ready
            out = []
            for index, prompt in enumerate(prompts):
                rid = str(index + 1)
                head = f"GEN {gen} temperature=0"
                if use_rid:
                    head += f" rid={rid}"
                proc.stdin.write(head + " " + ",".join(map(str, prompt)) + "\n")
                proc.stdin.flush()
                tokens = []
                done = False
                while True:
                    raw = next_line(f"GEN output for prompt {index}")
                    if raw is None:
                        raise RuntimeError("engine EOF during GEN")
                    parts = raw.split()
                    if not parts:
                        continue
                    if parts[0] == "T":
                        if use_rid:
                            if len(parts) >= 3 and parts[1] == rid:
                                tokens.append(int(parts[2]))
                        else:
                            if len(parts) >= 2:
                                tokens.append(int(parts[1]))
                    elif parts[0] == "ERR":
                        if not use_rid or (len(parts) >= 2 and parts[1] == rid):
                            raise RuntimeError(f"engine GEN error: {raw.strip()}")
                    elif parts[0] == "DONE":
                        if not use_rid or (len(parts) >= 2 and parts[1] == rid):
                            done = True
                            break
                if not done or len(tokens) != gen:
                    raise RuntimeError(f"expected {gen} tokens for prompt {index}, got {len(tokens)}")
                out.append(tokens)
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
            except Exception:
                pass
            proc.wait(timeout=max(0.1, min(30.0, deadline - time.monotonic())))
            return out
        finally:
            if proc.poll() is None:
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=5)
            for t in readers:
                t.join(timeout=1.0)

    def step_production_parity_original_env(self):
        out_dir = self.out / "gen"
        out_dir.mkdir(parents=True, exist_ok=True)
        if self.device == "hip":
            if not self.main_binary.exists():
                raise RuntimeError(f"main @a7cc972d binary missing: {self.main_binary}")
            orig = json.loads(PROD_CONFIG.read_text())
            reduced = json.loads(PROD_CONFIG.read_text())
            args = list(reduced.get("args") or [])
            if "--max-context" in args[:-1]:
                args[args.index("--max-context") + 1] = "32768"
            elif "--ctx" in args[:-1]:
                args[args.index("--ctx") + 1] = "32768"
            else:
                args += ["--max-context", "32768"]
            reduced["args"] = args
            # Original production env block is preserved verbatim in the copied config.
            reduced_cfg = out_dir / "qwen4-254k-reduced-original-env.json"
            reduced_cfg.write_text(json.dumps(reduced, indent=2) + "\n")
            cwd = Path(orig.get("cwd") or ".")
            model_arg = next((args[i + 1] for i, a in enumerate(args[:-1]) if a in ("--model", "--native")), None)
            if not model_arg:
                raise RuntimeError("production config has no --model")
            model = Path(model_arg)
            if not model.is_absolute():
                model = (cwd / model).resolve()
            if not model.exists():
                raise RuntimeError(f"production model missing: {model}")
            env = clean_engine_env(None, keep_hip=True)
            env.update({str(k): str(v) for k, v in (orig.get("env") or {}).items()})
            env["ROCR_VISIBLE_DEVICES"] = os.environ.get("ROCR_VISIBLE_DEVICES", "GPU-2efd8f23eda6409f")
            prompts_text = [
                "The capital of France is",
                "What is 17 + 17?",
                "Write a short greeting.",
                "Explain in one sentence why the sky is blue.",
                "List three primary colors.",
            ]
            from serve.server import gguf_frontend
            tok, _tmpl = gguf_frontend(model)
            prompts = [tok.encode(t) for t in prompts_text]
            eos_sentinel = 2147483647
            gen = 128
            ctx = 32768
            extra_args: list[str] = []
        else:
            from qwen35_gpu_parity import build_mini_qwen35
            mini_dir = out_dir / "dryrun-mini"
            mini_dir.mkdir(parents=True, exist_ok=True)
            mini = mini_dir / "mini_qwen35.gguf"
            if not mini.exists():
                model_path = build_mini_qwen35(mini_dir, ctx_len=128)
                if Path(model_path) != mini:
                    Path(model_path).rename(mini)
            model = mini
            reduced_cfg = out_dir / "dryrun-mini-original-env-config.json"
            reduced_cfg.write_text(json.dumps({"model": str(mini), "context": 64}, indent=2) + "\n")
            prompts_text = []
            prompts = [[1, 2, 3, 4], [5, 6, 7], [8, 9], [10, 11, 12], [13, 14]]
            env = clean_engine_env({"TINTERO_QWEN4_MTP": "0"})
            eos_sentinel = None
            gen = 2
            ctx = 64
            extra_args = ["--cache-mib", "512", "--preload-projections"]
            self.main_binary = self.engine
        if self.device == "hip":
            branch_tokens = self._serve_gen_tokens(self.engine, model, prompts, gen, ctx, env,
                                                   extra_args, eos_sentinel)
            main_tokens = self._serve_gen_tokens(self.main_binary, model, prompts, gen, ctx, env,
                                                 extra_args, eos_sentinel)
        else:
            dump_dir = out_dir / "logits"
            dump_dir.mkdir(parents=True, exist_ok=True)
            branch_rows = self._cli_gen_prompts(self.engine, model, prompts, gen, ctx, env,
                                                extra_args, dump_dir / "branch-orig.f32")
            main_rows = self._cli_gen_prompts(self.main_binary, model, prompts, gen, ctx, env,
                                              extra_args, dump_dir / "main-orig.f32")
            branch_tokens = [row["tokens"] for row in branch_rows]
            main_tokens = [row["tokens"] for row in main_rows]
        comparisons = []
        ok = True
        for index, (bt, mt) in enumerate(zip(branch_tokens, main_tokens)):
            match = bt == mt
            ok &= match
            comparisons.append({
                "prompt_index": index,
                "prompt_text": prompts_text[index] if index < len(prompts_text) else None,
                "prompt_ids_len": len(prompts[index]),
                "tokens_match": match,
                "branch_tokens": bt,
                "main_tokens": mt,
            })
        result = {
            "kind": ("production_qwen4_original_env_tokens" if self.device == "hip"
                     else "dryrun_synthetic_original_env_tokens"),
            "all_pass": bool(ok),
            "model": str(model),
            "model_sha256": sha256_file(model) if self.device == "hip" else None,
            "config_source": str(PROD_CONFIG) if self.device == "hip" else None,
            "config_source_sha256": sha256_file(PROD_CONFIG) if self.device == "hip" and PROD_CONFIG.exists() else None,
            "reduced_config": str(reduced_cfg),
            "context": ctx,
            "gen": gen,
            "tokens_only": True,
            "branch_binary": str(self.engine),
            "main_binary": str(self.main_binary),
            "env_used": {k: env.get(k) for k in (
                "TINTERO_QWEN4_MTP", "TINTERO_QWEN4_MTP_STEPS", "TINTERO_QWEN4_BATCH",
                "TINTERO_QWEN4_KV", "TINTERO_QWEN4_PLE_VRAM_CACHE_MIB", "TINTERO_QWEN4_PREFIX")},
            "comparisons": comparisons,
        }
        out_json = out_dir / "production-parity-original-env.json"
        out_json.write_text(json.dumps(result, indent=2) + "\n")
        if not ok:
            raise RuntimeError(f"production original-env GEN token parity FAILED (see {out_json})")
        return result, [out_json, reduced_cfg]

    # ---------------------------------------------------------------- step g
    def write_summary(self):
        all_files = []
        for path in sorted(self.out.rglob("*")):
            if path.is_file() and path.name not in ("summary.json", "summary.md"):
                all_files.append({"path": str(path), "sha256": sha256_file(path),
                                  "bytes": path.stat().st_size})
        step_data = {}
        for marker in sorted(self.steps.glob("*.json")):
            try:
                data = json.loads(marker.read_text())
                step_data[marker.stem] = {
                    "elapsed_s": data.get("elapsed_s"),
                    "result": data.get("result"),
                    "completed_at": data.get("completed_at"),
                }
            except Exception:
                continue
        summary = {
            "task": "SO-M04 HIP preparation window",
            "dry_run": self.dry,
            "bench_only": self.bench_only,
            "device": self.device,
            "device_label": self.device_label,
            "repo": self.repo,
            "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "paths": {
                "out": str(self.out),
                "engine": str(self.engine),
                "engine_sha256": sha256_file(self.engine) if self.engine.exists() else None,
                "main_binary": str(self.main_binary),
                "main_binary_sha256": sha256_file(self.main_binary) if self.main_binary.exists() else None,
                "sycl_engine": str(self.sycl_engine),
                "sycl_engine_sha256": sha256_file(self.sycl_engine) if self.sycl_engine.exists() else None,
                "decider_model_dir": str(DECIDER_DIR),
            },
            "models": {
                q: {"path": str(v["model"]), "sha256": v["sha"],
                    "sha256_actual": sha256_file(v["model"]) if v["model"].exists() else None}
                for q, v in QUANTS.items()
            },
            "inputs": {
                "decider_config": {
                    "path": str(DECIDER_DIR / "decider_config.json"),
                    "sha256": sha256_file(DECIDER_DIR / "decider_config.json")
                    if (DECIDER_DIR / "decider_config.json").exists() else None,
                },
                "oracles": {
                    q: {ds: {"path": str(path), "sha256": sha256_file(path) if path.exists() else None}
                        for ds, path in v["gates"].items()}
                    for q, v in QUANTS.items()
                },
                "q8_oracles": {ds: {"path": str(path), "sha256": sha256_file(path) if path.exists() else None}
                               for ds, path in Q8_ORACLES.items()},
                "sycl_records": {
                    q: {ds: {"path": str(path), "sha256": sha256_file(path) if path.exists() else None}
                        for ds, path in v["sycl"].items()}
                    for q, v in QUANTS.items()
                },
                "production_config": {
                    "path": str(PROD_CONFIG),
                    "sha256": sha256_file(PROD_CONFIG) if PROD_CONFIG.exists() else None,
                },
                "hip_gen_baseline": {
                    "path": str(HIP_BASELINE),
                    "sha256": sha256_file(HIP_BASELINE) if HIP_BASELINE.exists() else None,
                },
            },
            "steps": step_data,
            "files": all_files,
        }
        (self.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

        md = ["# SO-M04 R9700 window summary" + (" (DRY RUN)" if self.dry else ""), "",
              f"- device: `{self.device}` ({self.device_label})",
              f"- branch: `{self.repo['branch']}` commit `{self.repo['commit']}`",
              f"- engine: `{self.engine}` sha256 `{summary['paths']['engine_sha256']}`",
              f"- main binary: `{self.main_binary}` sha256 `{summary['paths']['main_binary_sha256']}`",
              f"- finished: {summary['finished_at']}", "",
              "## Step timings", ""]
        total = 0.0
        for name, data in step_data.items():
            elapsed = float(data.get("elapsed_s") or 0.0)
            total += elapsed
            md.append(f"- `{name}`: {elapsed:.1f} s ({data.get('completed_at')})")
        md += ["", f"Total measured step time: {total:.1f} s", ""]
        # Gates table
        md += ["## Gates (calibrated-v2)", ""]
        for quant in ("q8_0", "q4km"):
            res = (step_data.get(f"b_gates_{quant}", {}).get("result") or {})
            for ds, entry in (res.get("gates") or {}).items():
                md.append(f"- {quant} / {ds}: exit={entry.get('exit')} passed={entry.get('passed')} "
                          f"report=`{entry.get('md')}`")
        md += ["", "## Quantization quality (report-only, not a gate)", ""]
        for ds, entry in ((step_data.get("b_gates_q4km", {}).get("result") or {})
                          .get("report_only_q4_vs_q8") or {}).items():
            md.append(f"- q4km vs q8_0 / {ds}: report=`{entry.get('md')}`")
        md += ["", "## Determinism / snapshot", ""]
        for quant in ("q8_0", "q4km"):
            res = (step_data.get(f"c_determinism_{quant}", {}).get("result") or {})
            rep = res.get("repeat") or {}
            snap = res.get("snapshot_on_vs_off") or {}
            md.append(f"- {quant} repeat bitwise identical: {rep.get('bitwise_identical')} "
                      f"({rep.get('exact_values')}/{rep.get('rows_values')} values exact)")
            md.append(f"- {quant} snapshot on-vs-off: centered p95={snap.get('centered_row_max_abs_logit', {}).get('p95')} "
                      f"max={snap.get('centered_row_max_abs_logit', {}).get('max')} "
                      f"raw max={snap.get('raw_abs_logit_max')}")
        md += ["", "## Benchmarks", ""]
        for quant in ("q8_0", "q4km"):
            for variant in ("snapshot-on", "snapshot-off"):
                res = (step_data.get(f"e_bench_{quant}_{variant}", {}).get("result") or {})
                for name, sc in (res.get("scenarios") or {}).items():
                    md.append(f"- {quant} {variant} {name}: p50={sc.get('p50_ms')} ms p95={sc.get('p95_ms')} "
                              f"decisions/s={sc.get('decisions_per_s')} energy/decision={sc.get('energy_joules_per_decision')}")
            res = (step_data.get(f"e_bench_{quant}_concurrency", {}).get("result") or {})
            for lvl, st in (res.get("levels") or {}).items():
                md.append(f"- {quant} concurrency {lvl}: req/s={st.get('requests_per_s')} "
                          f"p50={st.get('p50_ms')} ms p95={st.get('p95_ms')} errors={st.get('error_count')}")
        md += ["", "## Generative regressions", ""]
        for name in ("f_parity", "f_gen_baseline", "f_production_parity",
                     "f_production_parity_original_env"):
            if name not in step_data:
                continue
            res = (step_data.get(name, {}).get("result") or {})
            md.append(f"- `{name}`: ok={res.get('all_pass', True)}")
        md += ["", "## Output files (sha256)", ""]
        for entry in all_files:
            md.append(f"- `{entry['path']}` `{entry['sha256']}` ({entry['bytes']} bytes)")
        (self.out / "summary.md").write_text("\n".join(md) + "\n")
        return summary

    def run(self):
        print(f"[m04] device={self.device} dry_run={self.dry} out={self.out} commit={self.repo['commit']}", flush=True)
        if not self.engine.exists():
            raise RuntimeError(f"engine binary missing: {self.engine}")
        if self.device == "sycl":
            os.environ.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
        lock = None
        if self.device == "hip":
            lock = acquire_lock(Path("/tmp/tintero-r9700.lock"))
            try:
                check_r9700_idle(self.logs / "occupancy-check.log")
            except Exception:
                fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                lock.close()
                lock = None
                raise
            os.environ["ROCR_VISIBLE_DEVICES"] = "GPU-2efd8f23eda6409f"
            os.environ["TINTERO_QWEN4_MTP"] = "0"
        try:
            if not self.dry and self.device != "hip":
                raise RuntimeError("non-dry runs are only supported for --device hip")
            base_cfg = {"device": self.device, "dry_run": self.dry, "commit": self.repo["commit"]}

            def checked_step(name, config, fn):
                # Occupancy is re-checked between steps; a failure raises and releases the lock.
                if self.device == "hip":
                    check_r9700_idle(self.logs / "occupancy-check.log")
                return self.run_step(name, config, fn)

            for quant in ("q8_0", "q4km"):
                if not self.bench_only:
                    checked_step(f"a_http_records_{quant}",
                                 {**base_cfg, "step": "a", "quant": quant, "limit": self.dry_limit},
                                 lambda q=quant: self.step_http_records(q))
                    checked_step(f"b_gates_{quant}",
                                 {**base_cfg, "step": "b", "quant": quant, "limit": self.dry_limit},
                                 lambda q=quant: self.step_gates(q))
                    checked_step(f"c_determinism_{quant}",
                                 {**base_cfg, "step": "c", "quant": quant, "limit": self.dry_limit},
                                 lambda q=quant: self.step_determinism(q))
                    checked_step(f"d_cross_{quant}",
                                 {**base_cfg, "step": "d", "quant": quant, "limit": self.dry_limit},
                                 lambda q=quant: self.step_cross(q))
                for variant in ("snapshot-on", "snapshot-off"):
                    checked_step(f"e_bench_{quant}_{variant}",
                                 {**base_cfg, "step": "e", "quant": quant, "variant": variant,
                                  "limit": self.dry_limit},
                                 lambda q=quant, v=variant: self.step_bench_scenarios(q, v))
                checked_step(f"e_bench_{quant}_concurrency",
                             {**base_cfg, "step": "e", "quant": quant, "variant": "concurrency",
                              "limit": self.dry_limit},
                             lambda q=quant: self.step_bench_concurrency(q))
            if not self.bench_only:
                checked_step("f_parity", {**base_cfg, "step": "f", "kind": "parity"},
                             self.step_parity)
                checked_step("f_gen_baseline", {**base_cfg, "step": "f", "kind": "gen_baseline"},
                             self.step_gen_baseline)
                checked_step("f_production_parity",
                             {**base_cfg, "step": "f", "kind": "production_parity"},
                             self.step_production_parity)
                checked_step("f_production_parity_original_env",
                             {**base_cfg, "step": "f", "kind": "production_parity_original_env"},
                             self.step_production_parity_original_env)
            summary = self.write_summary()
            print(f"[m04] wrote {self.out / 'summary.json'} and {self.out / 'summary.md'} "
                  f"({len(summary['files'])} files hashed)", flush=True)
        finally:
            if lock is not None:
                with contextlib.suppress(Exception):
                    fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
                lock.close()
        return 0


def sess_info_has(info: str | None, needles) -> bool:
    return bool(info) and all(n in info for n in needles)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--device", choices=["hip", "sycl"], default="hip")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dry-run-limit", type=int, default=3)
    ap.add_argument("--bench-only", action="store_true",
                    help="run only step e benchmarks (snapshot on/off + concurrency) and loaded-idle energy")
    ap.add_argument("--resume", dest="resume", action="store_true", default=True)
    ap.add_argument("--no-resume", dest="resume", action="store_false")
    ap.add_argument("--hip-engine", default=None)
    ap.add_argument("--sycl-engine", default=None)
    ap.add_argument("--main-binary", default=None)
    args = ap.parse_args()
    if args.device != "hip" and not args.dry_run:
        ap.error("--device sycl requires --dry-run; the real window is --device hip")
    try:
        return Runner(args).run()
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
