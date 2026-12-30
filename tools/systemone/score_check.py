#!/usr/bin/env python3
"""Check the native ``SCORE`` command against cold evaluations and the FP32 host reference.

The default suite builds the small synthetic qwen35 model used by
``tools/qwen35_gpu_parity.py`` and checks:

* every slot of every row against a cold prefill of that prefix (separate
  ``--serve`` GEN requests with ``TINTERO_QWEN4_DUMP_LOGITS``) on the same
  engine and on ``TINTERO_QWEN4_CPU_REF=1``;
* ``SCORE`` run by a CPU-reference ``--decision`` engine against the same cold
  CPU-reference logits;
* determinism (same request twice, and across an engine restart);
* SERR codes for invalid requests (ids, slots, limits, context overflow).

Usage::

    python tools/systemone/score_check.py build-hip/tintero [mini_qwen35.gguf]

If the model argument is omitted a temporary synthetic model is built with
numpy (``tools/qwen35_gpu_parity.py:build_mini_qwen35``).
"""

from __future__ import annotations

import argparse
import array
import os
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from serve.systemone.native_backend import NativeBackend, StdioTransport  # noqa: E402
from serve.systemone.types import ScoreRequest, ScoreRow  # noqa: E402


def clean_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    for name in (
        "TINTERO_QWEN4_FP32",
        "TINTERO_QWEN4_DENSE_Q8",
        "TINTERO_QWEN4_EXPERT_CACHE_MIB",
        "TINTERO_QWEN4_PREFILL_CHUNK",
        "TINTERO_QWEN4_PREFILL_WINDOW",
        "TINTERO_QWEN4_KV",
        "TINTERO_QWEN4_KV_Q8",
        "TINTERO_QWEN4_KV_Q4",
        "TINTERO_QWEN4_ELASTIC",
        "TINTERO_QWEN4_CPU_REF",
        "TINTERO_QWEN4_NO_GRAPH",
        "TINTERO_QWEN4_MTP",
        "TINTERO_QWEN4_PREFIX",
        "TINTERO_QWEN4_PREFIX_TURN",
        "TINTERO_QWEN4_PREFIX_FORK",
        "TINTERO_QWEN4_PREFIX_WINDOWS",
        "TINTERO_QWEN4_TOP20",
        "TINTERO_QWEN4_HEAD_PROXY",
        "TINTERO_QWEN4_DUMP_LOGITS",
    ):
        env.pop(name, None)
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    # The cold-reference engine is always serial: its GEN command has no
    # numeric rid, and the batched reader rejects that without emitting DONE,
    # which would hang ColdEngine._read_done().
    # Parking multiple slots also selects serve_batch, even at batch size one.
    env["TINTERO_QWEN4_BATCH"] = "1"
    env["TINTERO_QWEN4_CACHE_SLOTS"] = "1"
    env["TINTERO_QWEN4_SLOT_PARK_MIB"] = "0"
    env["TINTERO_QWEN4_SLOT_DISK_MIB"] = "0"
    return env


def f32_bits(value: float) -> bytes:
    return struct.pack("<f", value)


def diff_stats(got: list, want: list) -> dict:
    if len(got) != len(want):
        raise ValueError(f"length mismatch {len(got)} != {len(want)}")
    max_abs = 0.0
    max_rel = 0.0
    exact = 0
    for a, b in zip(got, want):
        fa, fb = float(a), float(b)
        if f32_bits(fa) == f32_bits(fb):
            exact += 1
        d = abs(fa - fb)
        max_abs = max(max_abs, d)
        max_rel = max(max_rel, d / max(abs(fb), 1e-30))
    return {"count": len(got), "exact": exact, "max_abs": max_abs, "max_rel": max_rel}


class ColdEngine:
    """A separate ``--serve`` engine used to cold-prefill a prompt and dump its last logits."""

    def __init__(
        self,
        engine: str | os.PathLike,
        model: str | os.PathLike,
        *,
        context: int,
        env: dict[str, str] | None = None,
        dump_path: str | os.PathLike,
        timeout: float = 300.0,
        extra_args: list[str] | None = None,
        use_cli: bool = False,
    ):
        self.engine = str(engine)
        self.model = str(model)
        self.context = int(context)
        self.extra_args = list(extra_args or [])
        self.timeout = timeout
        self.dump_path = Path(dump_path)
        self.dump_path.unlink(missing_ok=True)
        child_env = clean_env(env)
        child_env["TINTERO_QWEN4_DUMP_LOGITS"] = str(self.dump_path)
        self.env = child_env
        self._use_cli = use_cli
        if use_cli:
            self.proc = None
            return
        self.proc = subprocess.Popen(
            [str(engine), "--model", str(model), "--max-context", str(context), "--serve",
             *(extra_args or [])],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=child_env,
        )
        assert self.proc.stdout is not None
        self._stderr = []
        # Wait for INFO/READY.
        for line in self.proc.stdout:
            line = line.rstrip("\r\n")
            if line.startswith("INFO "):
                self.info_line = line
            elif line.startswith("READY"):
                break
        else:
            err = ""
            if self.proc.stderr is not None:
                err = self.proc.stderr.read()[-2000:]
            raise RuntimeError(f"cold engine exited before READY: {err}")

    def _read_done(self) -> None:
        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            text = line.rstrip("\r\n")
            if text.startswith("ERR "):
                # The engine follows ERR with DONE; keep consuming until DONE.
                err = text
                for line2 in self.proc.stdout:
                    if line2.startswith("DONE "):
                        raise RuntimeError(f"cold GEN failed: {err}")
            if text.startswith("DONE "):
                return
        raise RuntimeError("cold engine exited during GEN")

    def logits(self, prompt: list[int]) -> list[float]:
        if not prompt:
            raise ValueError("cold prompt must not be empty")
        self.dump_path.unlink(missing_ok=True)
        if self._use_cli:
            cmd = [
                self.engine, "--model", self.model,
                "--max-context", str(max(self.context, len(prompt))),
                "--tokens", ",".join(str(int(t)) for t in prompt),
                "--gen", "1", *self.extra_args,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True,
                                    timeout=self.timeout, env=self.env)
            if result.returncode:
                raise RuntimeError(f"cold CLI failed rc={result.returncode}: {result.stderr}")
            raw = self.dump_path.read_bytes()
            if len(raw) % 4 or not raw:
                raise RuntimeError(f"cold logits dump missing or malformed ({len(raw)} bytes)")
            values = array.array("f")
            values.frombytes(raw)
            if sys.byteorder != "little":
                values.byteswap()
            return list(values)
        assert self.proc.stdin is not None
        self.proc.stdin.write("GEN 1 " + ",".join(str(int(t)) for t in prompt) + "\n")
        self.proc.stdin.flush()
        self._read_done()
        raw = self.dump_path.read_bytes()
        if len(raw) % 4 or not raw:
            raise RuntimeError(f"cold logits dump missing or malformed ({len(raw)} bytes)")
        values = array.array("f")
        values.frombytes(raw)
        if sys.byteorder != "little":
            values.byteswap()
        return list(values)

    def close(self) -> None:
        proc = self.proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                if proc.stdin is not None:
                    proc.stdin.write("QUIT\n")
                    proc.stdin.flush()
                    proc.stdin.close()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    def __enter__(self) -> "ColdEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ScoreEngineClient:
    """StdioTransport + NativeBackend for SCORE requests."""

    def __init__(self, engine, model, *, context, env=None, backend="hip", device=None,
                 extra_args=None):
        self.transport = StdioTransport(
            [str(engine), "--model", str(model), "--max-context", str(context), *(extra_args or [])],
            env=clean_env(env),
            backend=backend,
            device=device,
        )
        try:
            self.backend = NativeBackend(self.transport)
            self.info = dict(self.transport.engine_info())
        except Exception:
            self.transport.close()
            raise

    def close(self):
        self.transport.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _all_candidates(vocab: int) -> list[int]:
    return list(range(vocab))


def _request_from_spec(prefix: list[int], rows: list[dict], vocab: int) -> ScoreRequest:
    score_rows = []
    for row in rows:
        suffix = list(row["suffix"])
        slots = list(row["slots"])
        if "candidates" in row:
            cands = [list(c) for c in row["candidates"]]
        else:
            candidates = _all_candidates(vocab)
            cands = [list(candidates) for _ in slots]
        score_rows.append(ScoreRow(suffix_ids=suffix, slots=slots, candidate_ids=cands, prefix_ids=prefix))
    return ScoreRequest(rows=score_rows, prefix_ids=prefix)


def _slot_cold_logits(cold: ColdEngine, row_ids: list[int], slot: int, cache: dict[tuple, list[float]]):
    prompt = tuple(row_ids[: slot + 1])
    if prompt not in cache:
        cache[prompt] = cold.logits(list(prompt))
    return cache[prompt]


def synthetic_cases(vocab: int, context: int) -> list[dict]:
    def row(suffix, slots, **kw):
        return {"suffix": suffix, "slots": slots, **kw}

    cases = [
        {
            "name": "empty prefix, slot at position 0",
            "prefix": [],
            "rows": [row([5], [0])],
        },
        {
            "name": "empty suffix, slots at first and last prefix positions",
            "prefix": [1, 2, 3, 4, 5],
            "rows": [row([], [0, 2, 4])],
        },
        {
            "name": "several slots per row",
            "prefix": [10, 20, 30],
            "rows": [
                row([40, 50, 60, 70], [0, 3, 4, 6]),
                row([80, 90, 100], [2, 5]),
            ],
        },
        {
            "name": "many rows",
            "prefix": [3, 7, 11, 13],
            "rows": [
                row([(r * 3 + k) % vocab for k in range(1 + r % 5)],
                    sorted({r % 4, 4 + (r % (1 + r % 5))}))
                for r in range(24)
            ],
        },
        {
            "name": "slot at last position",
            "prefix": [21, 22, 23],
            "rows": [
                row([30, 31, 32, 33, 34, 35], [8]),
                row([40, 41, 42], [5]),
            ],
        },
        {
            "name": "prefix longer than one prefill chunk",
            "prefix": [(i * 7 + 5) % vocab for i in range(70)],
            "rows": [
                row([(i * 3) % vocab for i in range(5)], [0, 40, 69, 70, 74]),
                row([(i * 5 + 1) % vocab for i in range(17)], [12, 69, 86]),
            ],
        },
        {
            "name": "row at the context limit",
            "context_limit": context,
            "prefix": [(i * 11 + 3) % vocab for i in range(context - 30)],
            "rows": [
                row([(i * 13 + 1) % vocab for i in range(30)], [0, 31, context - 1]),
            ],
        },
    ]
    return cases


def invalid_requests(vocab: int, context: int, limits: dict[str, int]) -> list[tuple[str, str, str]]:
    """(name, SCORE line, expected SERR code)."""
    cases = [
        ("bad version", "SCORE rid=101 v=1 prefix=- row=0/1/1", "invalid_request"),
        ("duplicate key", "SCORE rid=102 v=2 v=2 prefix=- row=0/1/1", "invalid_request"),
        ("unknown field", "SCORE rid=103 v=2 prefix=- row=0/1/1 extra=1", "invalid_request"),
        ("missing rid", "SCORE v=2 prefix=- row=0/1/1", "invalid_request"),
        ("bad rid", "SCORE rid=abc v=2 prefix=- row=0/1/1", "invalid_request"),
        ("long rid", "SCORE rid=" + "1" * 19 + " v=2 prefix=- row=0/1/1", "invalid_request"),
        ("token >= vocab", f"SCORE rid=104 v=2 prefix=- row=0/1/{vocab}", "invalid_request"),
        ("candidate >= vocab", f"SCORE rid=105 v=2 prefix=1 row=0/{vocab}/1", "invalid_request"),
        ("slot out of range", "SCORE rid=106 v=2 prefix=1 row=2/1/1", "invalid_request"),
        ("slots not increasing", "SCORE rid=107 v=2 prefix=1 row=2,1/1;1/1,2,3", "invalid_request"),
        ("duplicate slots", "SCORE rid=108 v=2 prefix=1 row=1,1/1;1/1,2", "invalid_request"),
        ("empty candidate list", "SCORE rid=109 v=2 prefix=1 row=0//1", "invalid_request"),
        ("slot/candidate mismatch", "SCORE rid=110 v=2 prefix=1 row=0,1/1/1,2", "invalid_request"),
        ("bad row shape", "SCORE rid=111 v=2 prefix=1 row=0/1", "invalid_request"),
        ("malformed ids", "SCORE rid=112 v=2 prefix=1,x row=0/1/1", "invalid_request"),
        ("no rows", "SCORE rid=113 v=2 prefix=1", "invalid_request"),
        ("too long", f"SCORE rid=114 v=2 prefix=- row=0/1/{','.join(['1'] * (context + 1))}", "too_long"),
    ]
    m_rows = max(1, int(limits.get("score_max_rows", 1)))
    too_many_rows = " ".join(f"row={i % 2}/1/1" for i in range(m_rows + 1))
    cases.append(("too many rows", f"SCORE rid=115 v=2 prefix=- {too_many_rows}", "invalid_request"))
    m_slots = max(1, int(limits.get("score_max_slots", 1)))
    slots_csv = ",".join(str(i) for i in range(m_slots + 1))
    cands_csv = ";".join(["1"] * (m_slots + 1))
    suffix_csv = ",".join(["1"] * (m_slots + 1))
    cases.append((
        "too many slots",
        f"SCORE rid=116 v=2 prefix=1 row={slots_csv}/{cands_csv}/{suffix_csv}",
        "invalid_request",
    ))
    m_cands = max(1, int(limits.get("score_max_candidates", 1)))
    cand_csv = ",".join(["1"] * (m_cands + 1))
    cases.append((
        "too many candidates",
        f"SCORE rid=117 v=2 prefix=1 row=0/{cand_csv}/1",
        "invalid_request",
    ))
    return cases


def error_rid(line: str) -> str:
    """The rid the engine uses in a SERR line (0 when it cannot be parsed)."""
    values = [tok[4:] for tok in line.split() if tok.startswith("rid=")]
    if len(values) == 1 and 1 <= len(values[0]) <= 18 and values[0].isascii() and values[0].isdigit():
        return values[0]
    return "0"


def run_synthetic_suite(
    engine,
    model=None,
    *,
    context: int = 256,
    cold_context: int = 512,
    env: dict[str, str] | None = None,
    backend: str = "hip",
    device: str | None = None,
    check_cpu_ref: bool = True,
    verbose: bool = True,
    extra_args: list[str] | None = None,
) -> bool:
    try:
        import numpy as np  # noqa: F401
        from qwen35_gpu_parity import build_mini_qwen35
    except Exception as exc:  # pragma: no cover - depends on test environment
        raise RuntimeError(f"synthetic model support needs numpy/tools: {exc}") from None

    tmp = tempfile.TemporaryDirectory(prefix="score-check-")
    tmp_path = Path(tmp.name)
    ok = True
    try:
        if model is None:
            model = build_mini_qwen35(tmp_path, ctx_len=cold_context)
        base_env = {"TINTERO_QWEN4_MTP": "0", "TINTERO_QWEN4_PREFILL_CHUNK": "16"}
        extra_args = list(extra_args or [])
        is_sycl = backend == "sycl"
        if is_sycl and "ONEAPI_DEVICE_SELECTOR" not in os.environ and "--cpu" not in extra_args:
            base_env["ONEAPI_DEVICE_SELECTOR"] = "level_zero:gpu"
        if env:
            base_env.update(env)
        cpu_ref_extra = ["--scalar-reference"] if is_sycl else []
        cpu_env = base_env if is_sycl else {**base_env, "TINTERO_QWEN4_CPU_REF": "1"}
        raw = {}
        for case in synthetic_cases(128, context):
            raw[case["name"]] = case
        vocab = 128
        # Infer the real vocabulary from the model by asking INFO? The mini model uses 128.
        with ScoreEngineClient(engine, model, context=context, env=base_env, backend=backend, device=device,
                               extra_args=extra_args) as client:
            info = client.info
            limits = {
                "score_max_rows": int(info.get("score_max_rows", 512)),
                "score_max_slots": int(info.get("score_max_slots", 4096)),
                "score_max_candidates": int(info.get("score_max_candidates", 1024)),
            }
            with ColdEngine(engine, model, context=cold_context, env=base_env,
                            dump_path=tmp_path / "cold-gpu.bin", extra_args=extra_args,
                            use_cli=is_sycl) as cold_gpu:
                cpu_cold = None
                if check_cpu_ref:
                    cpu_cold = ColdEngine(engine, model, context=cold_context,
                                          env=cpu_env, extra_args=cpu_ref_extra,
                                          dump_path=tmp_path / "cold-cpu.bin", use_cli=is_sycl)
                try:
                    for name, case in raw.items():
                        req = _request_from_spec(case["prefix"], case["rows"], vocab)
                        score = client.backend.score(req)
                        cache_gpu: dict[tuple, list[float]] = {}
                        cache_cpu: dict[tuple, list[float]] = {}
                        gpu_exact = 0
                        gpu_count = 0
                        gpu_max = 0.0
                        cpu_exact = 0
                        cpu_count = 0
                        cpu_max = 0.0
                        for r, row in enumerate(case["rows"]):
                            full = list(case["prefix"]) + list(row["suffix"])
                            for s, slot in enumerate(row["slots"]):
                                cold_vals = _slot_cold_logits(cold_gpu, full, slot, cache_gpu)
                                got = score[r][s]
                                want = [cold_vals[c] for c in range(vocab)]
                                st = diff_stats(got, want)
                                gpu_exact += st["exact"]
                                gpu_count += st["count"]
                                gpu_max = max(gpu_max, st["max_abs"])
                                if cpu_cold is not None:
                                    cold_cpu = _slot_cold_logits(cpu_cold, full, slot, cache_cpu)
                                    want_cpu = [cold_cpu[c] for c in range(vocab)]
                                    st2 = diff_stats(got, want_cpu)
                                    cpu_exact += st2["exact"]
                                    cpu_count += st2["count"]
                                    cpu_max = max(cpu_max, st2["max_abs"])
                        # Splitting at slot boundaries changes chunk shapes on the GPU;
                        # documented tolerance for the random synthetic model is 0.1.
                        passed = gpu_max <= 0.1 and (not check_cpu_ref or cpu_max <= 0.1)
                        ok &= passed
                        if verbose:
                            line = (
                                f"[{'PASS' if passed else 'FAIL'}] {name}: GPU-vs-cold-GPU "
                                f"exact={gpu_exact}/{gpu_count} max|d|={gpu_max:.3e}"
                            )
                            if cpu_cold is not None:
                                line += (
                                    f"; GPU-vs-CPU-ref exact={cpu_exact}/{cpu_count} max|d|={cpu_max:.3e}"
                                )
                            print(line)
                        # Determinism: same SCORE twice bit-identical.
                        again = client.backend.score(req)
                        det = all(
                            f32_bits(a) == f32_bits(b)
                            for ra, rb in zip(score, again)
                            for sa, sb in zip(ra, rb)
                            for a, b in zip(sa, sb)
                        )
                        if not det:
                            ok = False
                            if verbose:
                                print(f"[FAIL] {name}: repeated SCORE is not bit-identical")
                    # CPU-reference SCORE engine (recompute path) vs CPU-reference cold.
                    if cpu_cold is not None:
                        with ScoreEngineClient(engine, model, context=context,
                                               env=cpu_env, extra_args=cpu_ref_extra,
                                               backend=backend, device=device) as cpu_client:
                            case = raw["several slots per row"]
                            req = _request_from_spec(case["prefix"], case["rows"], vocab)
                            got_cpu = cpu_client.backend.score(req)
                            cache = {}
                            all_exact = True
                            for r, row in enumerate(case["rows"]):
                                full = list(case["prefix"]) + list(row["suffix"])
                                for s, slot in enumerate(row["slots"]):
                                    cold_cpu = _slot_cold_logits(cpu_cold, full, slot, cache)
                                    want = [cold_cpu[c] for c in range(vocab)]
                                    if [f32_bits(v) for v in got_cpu[r][s]] != [f32_bits(v) for v in want]:
                                        all_exact = False
                            ok &= all_exact
                            if verbose:
                                print(f"[{'PASS' if all_exact else 'FAIL'}] CPU_REF SCORE vs CPU_REF cold full-row: "
                                      f"{'bit-identical' if all_exact else 'DIFFERENT'}")
                    # Restart determinism through a fresh transport.
                    case = raw["several slots per row"]
                    req = _request_from_spec(case["prefix"], case["rows"], vocab)
                    first = client.backend.score(req)
                    with ScoreEngineClient(engine, model, context=context, env=base_env,
                                           backend=backend, device=device, extra_args=extra_args) as client2:
                        second = client2.backend.score(req)
                    restart_det = all(
                        f32_bits(a) == f32_bits(b)
                        for ra, rb in zip(first, second)
                        for sa, sb in zip(ra, rb)
                        for a, b in zip(sa, sb)
                    )
                    ok &= restart_det
                    if verbose:
                        print(f"[{'PASS' if restart_det else 'FAIL'}] determinism across engine restart: "
                              f"{'bit-identical' if restart_det else 'DIFFERENT'}")
                    # SERR cases directly on the wire (no client-side encode validation).
                    for bad_name, line, want_code in invalid_requests(vocab, context, limits):
                        rid = error_rid(line)
                        try:
                            lines = list(client.transport.score_lines(rid, line))
                            text = lines[0] if lines else ""
                        except Exception as exc:  # pragma: no cover
                            text = f"<exception {exc}>"
                        passed = text.startswith(f"SERR {rid} {want_code} ")
                        ok &= passed
                        if verbose:
                            print(f"[{'PASS' if passed else 'FAIL'}] SERR {bad_name}: {text[:120]}")
                    # Engine still ready after SERR: a valid request succeeds.
                    valid = _request_from_spec([1, 2], [{"suffix": [3], "slots": [2]}], vocab)
                    after = client.backend.score(valid)
                    ready_ok = len(after) == 1 and len(after[0]) == 1 and len(after[0][0]) == vocab
                    ok &= ready_ok
                    if verbose:
                        print(f"[{'PASS' if ready_ok else 'FAIL'}] engine ready after SERR")
                finally:
                    if cpu_cold is not None:
                        cpu_cold.close()
    finally:
        tmp.cleanup()
    return ok


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("engine", help="path to native tintero engine built with --decision support")
    parser.add_argument("model", nargs="?", help="GGUF model (default: build synthetic mini qwen35)")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--cold-context", type=int, default=512)
    parser.add_argument("--env", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--backend", default="hip")
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-cpu-ref", action="store_true")
    parser.add_argument("--engine-arg", action="append", default=[], metavar="ARG",
                        help="extra engine argument (repeatable, e.g. --cpu or --cache-mib 512)")
    args = parser.parse_args()
    env = dict(pair.split("=", 1) for pair in args.env)
    ok = run_synthetic_suite(
        args.engine,
        args.model,
        context=args.context,
        cold_context=args.cold_context,
        env=env,
        backend=args.backend,
        device=args.device,
        check_cpu_ref=not args.no_cpu_ref,
        extra_args=args.engine_arg,
    )
    print("ALL PASS" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
