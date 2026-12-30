"""Replay GEN checkpoints, parking, MTP, live LoRA and stale ablation across SCORE.

Requires an explicit native engine binary (``TINTERO_SYSTEMONE_ENGINE``) and
numpy for the synthetic model builders; otherwise these tests skip.

Every isolation test compares a no-SCORE control run (same engine flags) with
the SCORE-interleaved run on tokens, prompt-logit dump SHA-256 and reuse
counts.  The interleaved SCORE requests use a different prefix and two rows,
one shorter and one longer than the active GEN live position.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

ENGINE = os.environ.get("TINTERO_SYSTEMONE_ENGINE")
if ENGINE and not Path(ENGINE).is_file():
    ENGINE = None
DECIDER_MODEL = os.environ.get(
    "TINTERO_SYSTEMONE_ABLATE_MODEL",
    "/mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf",
)
DECIDER_SHA = "b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _clean_env(extra=None):
    env = os.environ.copy()
    for k in list(env):
        if k.startswith("TINTERO_") or k.startswith("QWEN4_"):
            env.pop(k)
    env["TINTERO_QWEN4_MTP"] = "0"
    if extra:
        env.update({str(k): str(v) for k, v in extra.items()})
    return env


def score_for_live(rid: int, live_pos: int, seed: int, context: int = 128) -> str:
    """A SCORE request with a different prefix and one short + one long row."""
    prefix = [80, 81, 82, 83, 84, 85]
    short_total = max(len(prefix) + 1, live_pos - 6)
    long_total = min(context - 1, live_pos + 10)
    if not short_total < live_pos < long_total:
        raise AssertionError((short_total, live_pos, long_total))
    suffix_short = [(20 + seed + i) % 100 for i in range(1, short_total - len(prefix) + 1)]
    suffix_long = [(60 + seed + i) % 100 for i in range(1, long_total - len(prefix) + 1)]
    cands = "0,1,2,3,7,11"
    return (
        f"SCORE rid={rid} v=2 prefix={','.join(map(str, prefix))} "
        f"row={short_total - 1}/{cands}/{','.join(map(str, suffix_short))} "
        f"row={long_total - 1}/{cands}/{','.join(map(str, suffix_long))}"
    )


class Engine:
    def __init__(self, args, env, log_path: Path):
        self.dump = Path(env["TINTERO_QWEN4_DUMP_LOGITS"])
        self.dump.unlink(missing_ok=True)
        self.log_path = log_path
        self.log = open(log_path, "w", encoding="utf-8")
        self.proc = subprocess.Popen(
            [str(ENGINE), *args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.log,
            text=True,
            bufsize=1,
            env=env,
        )
        self.info = None
        for line in self.proc.stdout:
            line = line.rstrip("\r\n")
            if line.startswith("INFO "):
                self.info = line
            elif line.startswith("READY"):
                break
        else:
            self.close()
            raise RuntimeError("engine exited before READY: " + log_path.read_text()[-3000:])

    def write(self, line):
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def score(self, line, expect_ok=True):
        self.write(line)
        lines = []
        for raw in self.proc.stdout:
            text = raw.rstrip("\r\n")
            lines.append(text)
            if text.startswith("SDONE ") or text.startswith("SERR "):
                break
        if expect_ok and (not lines or not lines[-1].startswith("SDONE ")):
            raise RuntimeError(f"SCORE failed: {lines[:4]}")
        return lines

    def control(self, prefix):
        for raw in self.proc.stdout:
            text = raw.rstrip("\r\n")
            if text.startswith(prefix):
                return text
        raise RuntimeError("no control line " + prefix)

    def gen(self, line):
        self.dump.unlink(missing_ok=True)
        self.write(line)
        batch = " rid=" in line
        tokens = []
        err = None
        for raw in self.proc.stdout:
            text = raw.rstrip("\r\n")
            if text.startswith("T "):
                tokens.append(int(text.split()[-1]))
            elif text.startswith("ERR "):
                err = text
                if batch:
                    raise RuntimeError(err)
            elif text.startswith("DONE "):
                if err:
                    raise RuntimeError(err)
                parts = text.split()
                reason_i = next(i for i, p in enumerate(parts) if p in ("length", "stop", "cancel"))
                reused = int(parts[reason_i + 3])
                data = self.dump.read_bytes() if self.dump.exists() else b""
                return tokens, reused, hashlib.sha256(data).hexdigest()
        raise RuntimeError("engine exited during GEN")

    def gen_expect_error(self, line):
        self.write(line)
        for raw in self.proc.stdout:
            text = raw.rstrip("\r\n")
            if text.startswith("ERR "):
                return text
            if text.startswith("DONE "):
                raise RuntimeError("expected ERR, got " + text)
        raise RuntimeError("engine exited during GEN")

    def close(self):
        proc = getattr(self, "proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                self.write("QUIT")
                proc.wait(timeout=10)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        for item in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            if item is not None:
                try:
                    item.close()
                except OSError:
                    pass
        try:
            self.log.close()
        except Exception:
            pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _write_adapter(path: Path, name: str, shape_a, shape_b):
    from qwen4_gpu_parity import GGML_F32, GGUF_TYPE_FLOAT32, GGUF_TYPE_STRING, write_gguf

    rng = np.random.default_rng(11)
    a = rng.normal(0, 0.05, shape_a).astype(np.float32)
    b = rng.normal(0, 0.05, shape_b).astype(np.float32)
    kvs = [
        ("general.type", GGUF_TYPE_STRING, "adapter"),
        ("general.architecture", GGUF_TYPE_STRING, "qwen4exp"),
        ("adapter.type", GGUF_TYPE_STRING, "lora"),
        ("adapter.lora.alpha", GGUF_TYPE_FLOAT32, 2.0),
    ]
    tensors = [
        (name + ".lora_a", tuple(shape_a), GGML_F32, a.tobytes()),
        (name + ".lora_b", tuple(shape_b), GGML_F32, b.tobytes()),
    ]
    write_gguf(path, kvs, tensors)


@unittest.skipIf(ENGINE is None, "no native engine (set TINTERO_SYSTEMONE_ENGINE)")
class GenIsolationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(prefix="systemone-isolation-")
        cls.tmp = Path(cls.tmp_dir.name)
        from qwen35_gpu_parity import build_mini_qwen35

        cls.mini = build_mini_qwen35(cls.tmp, ctx_len=512)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def _env(self, name, extra):
        dump = self.tmp / name
        return _clean_env({"TINTERO_QWEN4_DUMP_LOGITS": str(dump), **extra}), dump

    def test_prefix_checkpoints_and_score(self):
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        Q = [70, 71, 72, 73, 74, 75, 76]
        ext_token = {}

        def run(interleave: bool):
            env, _ = self._env(f"prefix-{interleave}.f32", {"TINTERO_QWEN4_PREFIX": "1"})
            results = []
            score_rid = 9000
            with Engine(["--model", str(self.mini), "--max-context", "128", "--serve", "--decision",
                         "--eos", "100000"], env, self.tmp / f"prefix-{interleave}.log") as eng:
                def gen(prompt, limit):
                    nonlocal score_rid
                    res = eng.gen(f"GEN {limit} " + ",".join(map(str, prompt)))
                    results.append(res)
                    if interleave:
                        score_rid += 1
                        live = len(prompt) + max(0, len(res[0]) - 1)
                        eng.score(score_for_live(score_rid, live, score_rid % 97))
                    return res

                gen(P, 8)
                gen(P, 8)
                ext = P + [ext_token.get("t", 0)]
                gen(ext, 8)
                gen(P, 8)
                gen(Q, 4)
                gen(ext, 8)
            return results

        # Learn the first token from a control call before building the extension prompt.
        control_env, _ = self._env("prefix-learn.f32", {"TINTERO_QWEN4_PREFIX": "1"})
        with Engine(["--model", str(self.mini), "--max-context", "128", "--serve", "--decision",
                     "--eos", "100000"], control_env, self.tmp / "prefix-learn.log") as eng:
            first, _, _ = eng.gen("GEN 8 " + ",".join(map(str, P)))
        ext_token["t"] = first[0]

        control = run(False)
        test = run(True)
        self.assertEqual(test, control)
        self.assertEqual(control[0][1], 0)
        self.assertEqual(control[1][1], len(P))      # exact repeat
        self.assertGreaterEqual(control[2][1], len(P))  # extension

    def test_batch_disabled_and_parking_after_score(self):
        # Batched path without --decision: exactly one SERR decision_disabled line.
        env, _ = self._env("boff.f32", {
            "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "2",
        })
        with Engine(["--model", str(self.mini), "--max-context", "128", "--serve", "--eos", "100000"],
                    env, self.tmp / "boff.log") as eng:
            eng.write("SCORE rid=7 v=2 prefix=- row=0/1/1")
            line = eng.proc.stdout.readline().strip()
            self.assertTrue(line.startswith("SERR 7 decision_disabled "), line)
            eng.write("SCORE broken")
            line = eng.proc.stdout.readline().strip()
            self.assertTrue(line.startswith("SERR 0 decision_disabled "), line)
            toks, _, _ = eng.gen("GEN 4 rid=1 1,2,3,4")
            self.assertEqual(len(toks), 4)

        P = [5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
        Q = [20, 21, 22, 23, 24, 25, 26, 27]
        R = [30, 31, 32, 33, 34, 35, 36, 37]
        steps = [
            (1, P, 4), (2, P, 4), (3, Q, 4), (4, R, 4), (5, P, 4), (6, Q, 4),
        ]

        def run(interleave: bool):
            env, _ = self._env(f"bon-{interleave}.f32", {
                "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "4",
                "TINTERO_QWEN4_SLOT_PARK_MIB": "32", "TINTERO_QWEN4_PREFIX": "1",
                "TINTERO_QWEN4_BATCH_TRACE": "1",
            })
            results = []
            score_rid = 8000
            log = self.tmp / f"bon-{interleave}.log"
            with Engine(["--model", str(self.mini), "--max-context", "128", "--serve", "--decision",
                         "--eos", "100000"], env, log) as eng:
                for rid, prompt, limit in steps:
                    res = eng.gen(f"GEN {limit} rid={rid} " + ",".join(map(str, prompt)))
                    results.append(res)
                    if interleave:
                        score_rid += 1
                        live = len(prompt) + max(0, len(res[0]) - 1)
                        eng.score(score_for_live(score_rid, live, score_rid % 89))
            return results, log.read_text(encoding="utf-8")

        control, control_log = run(False)
        test, test_log = run(True)
        self.assertEqual(test, control)
        self.assertEqual(control[1][1], len(P))
        self.assertEqual(control[4][1], len(P))
        self.assertEqual(control[5][1], len(Q))
        for log in (control_log, test_log):
            self.assertIn("parked_bytes=", log)
            self.assertIn("restored_bytes=", log)

    def test_mtp_state_after_score(self):
        from qwen4_gpu_parity import build_mini_qwen4

        mtp_dir = self.tmp / "mtp"
        mtp_dir.mkdir()
        model, _, draft = build_mini_qwen4(mtp_dir, with_ple=False, vocab=128)
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        Q = [30, 31, 32, 33, 34, 35]
        common = {
            "TINTERO_QWEN4_MTP": "1",
            "TINTERO_QWEN4_EXPERT_CACHE_MIB": "32",
            "TINTERO_QWEN4_ELASTIC": "0",
            "TINTERO_QWEN4_PREFIX": "1",
        }

        def run(interleave: bool):
            env, _ = self._env(f"mtp-{interleave}.f32", common)
            results = []
            score_rid = 7000
            with Engine(["--model", str(model), "--draft", str(draft), "--max-context", "64",
                         "--serve", "--decision", "--eos", "100000"], env,
                        self.tmp / f"mtp-{interleave}.log") as eng:
                self.assertIn(" mtp=1 ", eng.info)
                for prompt, limit in ((P, 6), (P, 6), (Q, 4), (P, 6)):
                    res = eng.gen(f"GEN {limit} " + ",".join(map(str, prompt)))
                    results.append(res)
                    if interleave:
                        score_rid += 1
                        live = len(prompt) + max(0, len(res[0]) - 1)
                        eng.score(score_for_live(score_rid, live, score_rid % 83, context=64))
            return results

        control = run(False)
        test = run(True)
        self.assertEqual(test, control)
        self.assertEqual(control[1][1], len(P))

    def test_lora_base_weights_and_gen_state(self):
        from qwen4_gpu_parity import build_mini_qwen4

        lora_dir = self.tmp / "lora"
        lora_dir.mkdir()
        model, _, _ = build_mini_qwen4(lora_dir, with_ple=False, vocab=128)
        adapter = lora_dir / "adapter.gguf"
        _write_adapter(adapter, "blk.0.ssm_out.weight", (512, 2), (2, 256))
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        Q = [40, 41, 42, 43, 44]
        base_line = (
            "SCORE rid=6000 v=2 prefix=1,2,3,4,5 row=0,4/0,1,2,3;0,1,2,3/- "
        )

        def run(interleave: bool, record_base: list | None = None):
            env, _ = self._env(f"lora-{interleave}.f32", {
                "TINTERO_QWEN4_PREFIX": "1",
                "TINTERO_QWEN4_LIVE_LORA": "1",
                "TINTERO_QWEN4_LORA_CACHE_MIB": "32",
                "TINTERO_QWEN4_EXPERT_CACHE_MIB": "32",
                "TINTERO_QWEN4_ELASTIC": "0",
            })
            results = []
            score_rid = 6000
            with Engine(["--model", str(model), "--max-context", "64", "--serve", "--decision",
                         "--eos", "100000"], env, self.tmp / f"lora-{interleave}.log") as eng:
                if interleave and record_base is not None:
                    record_base.append(eng.score(base_line))
                hexpath = str(adapter).encode().hex()
                eng.write(f"LORA_LOAD 5 {hexpath}")
                resp = eng.control("LORA_")
                if not resp.startswith("LORA_OK"):
                    self.skipTest(f"build/model refused live LoRA load: {resp}")
                if interleave and record_base is not None:
                    # Same base SCORE while LoRA is loaded but before selecting it.
                    record_base.append(eng.score(base_line.replace("rid=6000", "rid=6001")))

                def gen(prompt, limit):
                    nonlocal score_rid
                    res = eng.gen(f"GEN {limit} lora_generation=5 " + ",".join(map(str, prompt)))
                    results.append(res)
                    if interleave:
                        score_rid += 1
                        live = len(prompt) + max(0, len(res[0]) - 1)
                        lines = eng.score(score_for_live(score_rid, live, score_rid % 79, context=64))
                        if record_base is not None:
                            record_base.append(lines)

                gen(P, 4)
                gen(P, 4)
                ext = P + [results[0][0][0]]
                gen(ext, 4)
                gen(Q, 4)
                if interleave and record_base is not None:
                    record_base.append(eng.score(
                        "SCORE rid=6100 v=2 prefix=1,2,3,4,5 row=0,4/0,1,2,3;0,1,2,3/-"))
                eng.write("LORA_UNLOAD 5")
                self.assertTrue(eng.control("LORA_").startswith("LORA_OK "))
            return results

        control = run(False)
        base_records: list = []
        test = run(True, base_records)
        self.assertEqual(test, control)
        self.assertEqual(control[1][1], len(P))
        # Base SCORE before loading, after loading, and while LoRA 5 is active/used.
        sl_base = [l.split(" ", 2)[2] for l in base_records[0] if l.startswith("SL ")]
        sl_loaded = [l.split(" ", 2)[2] for l in base_records[1] if l.startswith("SL ")]
        sl_last = [l.split(" ", 2)[2] for l in base_records[-1] if l.startswith("SL ")]
        self.assertEqual(sl_loaded, sl_base)
        self.assertEqual(sl_last, sl_base)

    def test_lora_base_weights_cpu_reference(self):
        from qwen4_gpu_parity import build_mini_qwen4

        lora_dir = self.tmp / "lora-cpu"
        lora_dir.mkdir()
        model, _, _ = build_mini_qwen4(lora_dir, with_ple=False, vocab=128)
        adapter = lora_dir / "adapter.gguf"
        _write_adapter(adapter, "blk.0.ssm_out.weight", (512, 2), (2, 256))
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        base_line = (
            "SCORE rid=6200 v=2 prefix=1,2,3,4,5 row=0,4/0,1,2,3;0,1,2,3/- "
        )
        env, _ = self._env("lora-cpu.f32", {
            "TINTERO_QWEN4_CPU_REF": "1",
            "TINTERO_QWEN4_PREFIX": "1",
            "TINTERO_QWEN4_LIVE_LORA": "1",
            "TINTERO_QWEN4_LORA_CACHE_MIB": "32",
            "TINTERO_QWEN4_EXPERT_CACHE_MIB": "32",
            "TINTERO_QWEN4_ELASTIC": "0",
        })
        with Engine(["--model", str(model), "--max-context", "64", "--serve", "--decision",
                     "--eos", "100000"], env, self.tmp / "lora-cpu.log") as eng:
            base = [l.split(" ", 2)[2] for l in eng.score(base_line) if l.startswith("SL ")]
            hexpath = str(adapter).encode().hex()
            eng.write(f"LORA_LOAD 5 {hexpath}")
            resp = eng.control("LORA_")
            if not resp.startswith("LORA_OK"):
                self.skipTest(f"build/model refused live LoRA load: {resp}")
            gen1 = eng.gen("GEN 4 lora_generation=5 " + ",".join(map(str, P)))
            active = [l.split(" ", 2)[2]
                      for l in eng.score(base_line.replace("rid=6200", "rid=6201"))
                      if l.startswith("SL ")]
            self.assertEqual(active, base)
            gen2 = eng.gen("GEN 4 lora_generation=5 " + ",".join(map(str, P)))
            self.assertEqual(gen2, gen1)
            eng.write("LORA_UNLOAD 5")
            self.assertTrue(eng.control("LORA_").startswith("LORA_OK "))

    def test_failed_restore_invalidates_gen_reuse(self):
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        env, _ = self._env("fault.f32", {
            "TINTERO_QWEN4_PREFIX": "1",
            "TINTERO_QWEN4_SCORE_FAIL_RESTORE": "1",
        })
        log_path = self.tmp / "fault.log"
        with Engine(["--model", str(self.mini), "--max-context", "128", "--serve", "--decision",
                     "--eos", "100000"], env, log_path) as eng:
            first = eng.gen("GEN 4 " + ",".join(map(str, P)))
            self.assertEqual(first[1], 0)
            live = len(P) + len(first[0]) - 1
            lines = eng.score(score_for_live(900, live, 3), expect_ok=False)
            self.assertEqual(len(lines), 1, lines)
            self.assertTrue(lines[0].startswith("SERR 900 engine_error "), lines[0])
            second = eng.gen("GEN 4 " + ",".join(map(str, P)))
            self.assertEqual(second[1], 0)
            self.assertEqual((second[0], second[2]), (first[0], first[2]))
        log = log_path.read_text(encoding="utf-8")
        self.assertIn("SCORE restore failed", log)
        self.assertIn("invalidated GEN prompt reuse state", log)

    def test_stale_ablation_and_gen_state(self):
        model = Path(DECIDER_MODEL)
        if not model.is_file():
            self.skipTest(f"Decider model not present: {model}")
        if _sha256_file(model) != DECIDER_SHA:
            self.skipTest("Decider model sha256 mismatch")
        fixture = self.tmp / "ablate.f32"
        if not fixture.exists():
            rng = np.random.default_rng(123)
            fixture.write_bytes(rng.normal(size=(24, 2, 2048)).astype("<f4").tobytes())
        P = [7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
        S = [7, 8, 9, 10, 11, 12, 13, 14]
        env, _ = self._env("ablate-dump.f32", {
            "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "2",
            "TINTERO_QWEN4_PREFIX": "1", "TINTERO_QWEN4_MAX_PREFILL": "8",
            "QWEN4_ABLATE_VEC": str(fixture),
            "QWEN4_ABLATE_LAYERS": "4:20", "QWEN4_ABLATE_SCALE": "1.55",
        })
        base_line = "SCORE rid=900 v=2 prefix=40,41,42,43,44 row=4/0,1,2,3/50,51,52"
        with Engine(["--model", str(model), "--max-context", "128", "--serve", "--decision",
                     "--eos", "999999"], env, self.tmp / "ablate.log") as eng:
            self.assertIn(" ablate=1 ", eng.info)
            base = [l.split(" ", 2)[2] for l in eng.score(base_line) if l.startswith("SL ")]
            # First job fails after set_ablate(true) (prompt 10 > max prefill 8) and
            # forgets the slot session, leaving resident[0].session == nullptr with
            # slot 0 still ablated.
            err = eng.gen_expect_error("GEN 1 rid=1 ablate=1 " + ",".join(map(str, P)))
            self.assertTrue(err.startswith("ERR 1 "), err)
            after = [l.split(" ", 2)[2] for l in eng.score(base_line.replace("rid=900", "rid=901"))
                     if l.startswith("SL ")]
            self.assertEqual(after, base)
            # A successful ablated conversation must also keep its checkpoints and
            # reuse across SCORE (also kills a no-restore mutant).
            g1 = eng.gen("GEN 4 rid=2 ablate=1 " + ",".join(map(str, S)))
            live = len(S) + len(g1[0]) - 1
            eng.score(score_for_live(902, live, 5))
            g2 = eng.gen("GEN 4 rid=3 ablate=1 " + ",".join(map(str, S)))
            self.assertEqual(g2, (g1[0], len(S), g1[2]))


if __name__ == "__main__":
    unittest.main()
