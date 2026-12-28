"""Unit and integration tests for tools/check_same.py."""
from __future__ import annotations

import http.server
import io
import json
import os
from pathlib import Path
import struct
import sys
import tempfile
import threading
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "tools"
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import check_same as CS  # noqa: E402


# Fake native `tintero` binary supporting qwen4, inkling, and nemochonk in both `--serve` and CLI modes.
FAKE_TINTERO_SCRIPT = r"""#!/usr/bin/env python3
import hashlib
import os
import random
import struct
import sys

args = sys.argv[1:]
serve = "--serve" in args
draft = None
chunk = 128
gen = 16
tokens = []
model = ""
i = 0
while i < len(args):
    a = args[i]
    if a == "--model":
        model = args[i + 1]; i += 2
    elif a == "--draft":
        draft = args[i + 1]; i += 2
    elif a == "--chunk":
        chunk = int(args[i + 1]); i += 2
    elif a == "--gen":
        gen = int(args[i + 1]); i += 2
    elif a == "--tokens":
        tokens = [int(x) for x in args[i + 1].split(",") if x]; i += 2
    elif a in ("--ctx", "--max-context"):
        i += 2
    else:
        i += 1

kind = os.environ.get("FAKE_ENGINE_KIND", "qwen4")
spec_active = (
    (kind == "qwen4" and (os.environ.get("TINTERO_QWEN4_MTP") == "1" or draft is not None or os.environ.get("TINTERO_QWEN4_SUFFIX_ONLY") == "1"))
    or (kind == "inkling" and (draft is not None or int(os.environ.get("IK2_SUFFIX", "0")) > 0))
)

def synth_tokens(prompt_ids, limit, temp, seed):
    if temp == 0.0:
        base = sum(prompt_ids) % 97
        toks = [(base + idx * 7 + 3) % 1000 for idx in range(limit)]
    else:
        rng = random.Random((seed if seed is not None else 0) ^ (int(round(temp * 1000)) << 16) ^ len(prompt_ids))
        toks = [rng.randint(10, 999) for _ in range(limit)]
    stop_reason = "length"
    if os.environ.get("FAKE_BREAK_SPEC_TEMP") and spec_active:
        if abs(temp - float(os.environ["FAKE_BREAK_SPEC_TEMP"])) < 1e-6:
            toks[min(3, len(toks) - 1)] ^= 1
    if os.environ.get("FAKE_BREAK_SPEC_STOP") == "1" and spec_active:
        stop_reason = "stop"
    if os.environ.get("FAKE_BREAK_SERIAL_NONDET") == "1" and not spec_active:
        marker = os.environ["FAKE_COUNTER_FILE"]
        n = int(open(marker).read()) if os.path.exists(marker) else 0
        open(marker, "w").write(str(n + 1))
        if n % 2 == 1:
            toks[1] ^= 2
    return toks, stop_reason

if serve:
    print(f"INFO engine={kind}-fake engine_kind={kind} ctx=4096", flush=True)
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        s = line.strip()
        if not s or s == "QUIT":
            break
        parts = s.split()
        assert parts[0] == "GEN"
        limit = int(parts[1])
        temp = 0.0
        seed = None
        ids = []
        for p in parts[2:]:
            if "=" in p:
                k, v = p.split("=", 1)
                if k == "temperature":
                    temp = float(v)
                elif k == "seed":
                    seed = int(v)
            else:
                ids = [int(x) for x in p.split(",") if x]
        toks, reason = synth_tokens(ids, limit, temp, seed)
        for t in toks:
            print(f"T {t}", flush=True)
        acc = max(0, len(toks) // 2) if spec_active else 0
        drafted = len(toks) if spec_active else 0
        print(f"DONE {len(toks)} {len(ids)} 1.0 2.0 {reason} {acc} {drafted} 0", flush=True)
    sys.exit(0)

# CLI mode (used by `check`)
vocab = 16
effective_chunk = int(os.environ.get("TINTERO_QWEN4_PREFILL_CHUNK", str(chunk))) if kind == "qwen4" else chunk
delta = float(os.environ.get("FAKE_BLOCK_DELTA", "0.0")) if effective_chunk > 1 else 0.0
flip = os.environ.get("FAKE_BLOCK_FLIP_TOP1") == "1" and effective_chunk > 1

def row_logits(pos, tok):
    row = [((pos + 1) * 0.13 + (tok % 5) * 0.21 + (v - 7) * 0.17) for v in range(vocab)]
    peak = (pos + tok) % vocab
    row[peak] += 4.0
    if delta:
        row = [x + (delta if v % 2 == 0 else -delta) for v, x in enumerate(row)]
    if flip and pos == len(tokens) - 1:
        other = (peak + 1) % vocab
        row[other] = row[peak] + 5.0
    return row

if kind == "inkling":
    out_path = os.environ.get("IK2_PREFILL_LOGITS_OUT")
    if out_path:
        with open(out_path, "wb") as fh:
            for pos, tok in enumerate(tokens):
                fh.write(struct.pack(f"<{vocab}f", *row_logits(pos, tok)))
    toks, _ = synth_tokens(tokens, gen, 0.0, 0)
    if flip:
        toks[0] ^= 1
    print(",".join(str(x) for x in toks))
elif kind == "qwen4":
    out_path = os.environ.get("TINTERO_QWEN4_DUMP_LOGITS")
    if out_path:
        with open(out_path, "wb") as fh:
            fh.write(struct.pack(f"<{vocab}f", *row_logits(len(tokens) - 1, tokens[-1])))
    toks, _ = synth_tokens(tokens, gen, 0.0, 0)
    if flip:
        toks[0] ^= 1
    print("generated: " + " ".join(str(x) for x in toks))
elif kind == "nemochonk":
    toks, _ = synth_tokens(tokens, gen, 0.0, 0)
    if flip:
        toks[0] ^= 1
    print("generated: " + " ".join(str(x) for x in toks))
"""


FAKE_GLIMMER_SCRIPT = r"""#!/usr/bin/env python3
import json
import os
import struct
import sys

args = sys.argv[1:]
serving = False
if args and args[0] == "--serve":
    serving = True
    args = args[1:]
has_draft = len(args) == 4
vocab = 16
dump_path = os.environ.get("TINTERO_GLIMMER_LOGITS")
dump_fh = open(dump_path, "wb") if dump_path else None

def make_logits(ids):
    row = [((len(ids) * 0.11) + (v - 4) * 0.19) for v in range(vocab)]
    row[(sum(ids) + len(ids)) % vocab] += 4.5
    return row

def make_tokens(ids, limit):
    base = sum(ids) % 31
    return [(base + i * 5 + 1) % 200 for i in range(limit)]

if serving:
    print("READY 4096 stop", flush=True)
    for line in sys.stdin:
        s = line.strip()
        if not s or s == "QUIT":
            break
        parts = s.split()
        assert parts[0] == "GEN"
        limit = int(parts[1])
        ids = []
        bad = False
        for p in parts[2:]:
            if p == "temperature=0":
                continue
            if "=" in p:
                bad = True
                break
            ids = [int(x) for x in p.split(",") if x]
        if bad or not ids:
            print("ERR unsupported Glimmer generation options", flush=True)
            continue
        toks = make_tokens(ids, limit)
        if dump_fh is not None:
            dump_fh.write(struct.pack(f"<{vocab}f", *make_logits(ids)))
            dump_fh.flush()
        for t in toks:
            print(f"T {t}", flush=True)
        acc = len(toks) // 2 if has_draft else 0
        off = len(toks) if has_draft else 0
        print(f"DONE {len(toks)} {len(ids)} 1.0 2.0 length {acc} {off} 0", flush=True)
else:
    for line in sys.stdin:
        parts = [int(x) for x in line.split()]
        if not parts:
            continue
        limit = parts[0]
        ids = parts[2:]
        toks = make_tokens(ids, limit)
        if dump_fh is not None:
            dump_fh.write(struct.pack(f"<{vocab}f", *make_logits(ids)))
            dump_fh.flush()
        print(json.dumps({"tokens": toks, "prompt_ms": 1.0, "decode_ms": 2.0,
                          "decode_tokens": len(toks) - 1, "accepted": 0, "offered": 0}), flush=True)
if dump_fh is not None:
    dump_fh.close()
"""


def _write_exe(path: Path, body: str) -> Path:
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


class CheckSameUnitTests(unittest.TestCase):
    def test_audit_covers_all_four_engines(self):
        payload, code = CS.run_audit()
        self.assertEqual(code, 0)
        self.assertEqual(set(payload["engines"].keys()), {"qwen4", "inkling", "glimmer", "nemochonk"})
        for name, cap in payload["engines"].items():
            self.assertFalse(cap["position_seeded_rng"], f"{name} should document sequential/absent RNG honestly")
        self.assertTrue(payload["engines"]["qwen4"]["t_gt_0_spec_parity"]["mtp"])
        self.assertTrue(payload["engines"]["qwen4"]["t_gt_0_spec_parity"]["dflash-coupled"])
        self.assertFalse(payload["engines"]["qwen4"]["t_gt_0_spec_parity"]["dflash"])
        self.assertFalse(payload["engines"]["inkling"]["t_gt_0_spec_parity"]["draft"])
        self.assertTrue(payload["engines"]["inkling"]["t_gt_0_spec_parity"]["suffix"])
        self.assertFalse(payload["engines"]["glimmer"]["seed_supported"])
        text = CS.format_human(payload)
        self.assertIn("Tintero RNG & Parity Capability Audit", text)
        self.assertIn("nemochonk", text)

    def test_compare_three_passes_cases(self):
        s1 = CS.PassResult("serial_1", [1, 2, 3, 4], "length")
        s2 = CS.PassResult("serial_2", [1, 2, 3, 4], "length")
        sp = CS.PassResult("spec", [1, 2, 3, 4], "length", accepted=3, drafted=4)

        res = CS.compare_three_passes(temperature=0.7, seed=42, serial_1=s1, serial_2=s2, spec=sp)
        self.assertEqual(res.status, "pass")
        self.assertTrue(res.serial_match)
        self.assertTrue(res.spec_match)

        # Serial control mismatch
        s2_bad = CS.PassResult("serial_2", [1, 2, 99, 4], "length")
        res = CS.compare_three_passes(temperature=0.7, seed=42, serial_1=s1, serial_2=s2_bad, spec=sp)
        self.assertEqual(res.status, "fail")
        self.assertFalse(res.serial_match)
        self.assertEqual(res.first_mismatch_index, 2)

        # Spec token mismatch
        sp_bad = CS.PassResult("spec", [1, 2, 3, 5], "length")
        res = CS.compare_three_passes(temperature=1.0, seed=42, serial_1=s1, serial_2=s2, spec=sp_bad)
        self.assertEqual(res.status, "fail")
        self.assertTrue(res.serial_match)
        self.assertFalse(res.spec_match)
        self.assertEqual(res.first_mismatch_index, 3)

        # Spec stop-reason mismatch
        sp_stop = CS.PassResult("spec", [1, 2, 3, 4], "stop")
        res = CS.compare_three_passes(temperature=0.0, seed=42, serial_1=s1, serial_2=s2, spec=sp_stop)
        self.assertEqual(res.status, "fail")
        self.assertIn("spec_stop_reason_mismatch", res.reason or "")

        # Serial-only pass when spec is unsupported
        res = CS.compare_three_passes(
            temperature=0.7, seed=42, serial_1=s1, serial_2=s2, spec=None,
            spec_skip_reason="nemochonk_no_speculative_decoder",
        )
        self.assertEqual(res.status, "pass_serial_only")
        self.assertEqual(res.spec_status, "skipped_unsupported")

    def test_compare_logit_matrices_numpy_and_pure_python_fallback(self):
        rows_s = [[0.1, 4.0, -0.5, 0.2], [2.5, 0.0, -1.0, 0.4]]
        rows_b = [[0.1, 4.0, -0.5, 0.2], [2.49, 0.01, -1.0, 0.4]]
        m_py = CS.compare_logit_matrices(rows_s, rows_b)
        self.assertEqual(m_py.rows, 2)
        self.assertEqual(m_py.vocab, 4)
        self.assertEqual(m_py.top1_matches, 2)
        self.assertEqual(m_py.top1_agreement, 1.0)
        self.assertIsNone(m_py.first_top1_mismatch)
        self.assertLess(m_py.kl_serial_to_block_max, 1e-4)
        self.assertGreater(m_py.min_cosine, 0.9999)

        # Force pure-python path even when numpy is installed
        with mock.patch.object(CS, "np", None):
            with tempfile.TemporaryDirectory() as tmp:
                s_p = Path(tmp) / "s.f32"
                b_p = Path(tmp) / "b.f32"
                s_p.write_bytes(struct.pack("<8f", *(rows_s[0] + rows_s[1])))
                b_p.write_bytes(struct.pack("<8f", *(rows_b[0] + rows_b[1])))
                s_m, r1, v1 = CS.load_logits_matrix(s_p, vocab=4)
                b_m, r2, v2 = CS.load_logits_matrix(b_p, vocab=4)
                self.assertEqual((r1, v1), (2, 4))
                self.assertEqual((r2, v2), (2, 4))
                m_fallback = CS.compare_logit_matrices(s_m, b_m)
                self.assertAlmostEqual(m_fallback.kl_serial_to_block_max, m_py.kl_serial_to_block_max, places=9)
                self.assertEqual(m_fallback.top1_matches, 2)

        # Argmax flip detection
        rows_flip = [[0.1, 4.0, -0.5, 0.2], [0.0, 3.5, -1.0, 0.4]]
        m_flip = CS.compare_logit_matrices(rows_s, rows_flip)
        self.assertEqual(m_flip.top1_matches, 1)
        self.assertEqual(m_flip.first_top1_mismatch, 1)
        self.assertGreater(m_flip.kl_serial_to_block_max, 0.5)


class CheckSameIntegrationTests(unittest.TestCase):
    def _run_cli(self, argv: list[str]) -> tuple[int, dict]:
        buf = io.StringIO()
        with mock.patch.object(sys, "stdout", buf):
            code = CS.main([*argv, "--json"])
        return code, json.loads(buf.getvalue())

    def test_same_qwen4_mtp_multi_temp_pass_and_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            exe = _write_exe(tdir / "tintero", FAKE_TINTERO_SCRIPT)
            model = tdir / "Qwen4-35B.gguf"
            model.write_bytes(b"fake")

            # Passing across T=0.0, 0.7, 1.0
            code, data = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "10,11,12,13",
                "--temps", "0.0,0.7,1.0", "--seed", "42", "--gen", "12",
                "--serial-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_ENGINE_KIND=qwen4",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(data["passed"])
            self.assertEqual(len(data["results"]), 3)
            for row in data["results"]:
                self.assertEqual(row["status"], "pass")
                self.assertTrue(row["serial_match"])
                self.assertTrue(row["spec_match"])

            # Spec token mismatch at T=0.7
            code_bad, data_bad = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "10,11,12,13",
                "--temps", "0.0,0.7,1.0", "--seed", "42", "--gen", "12",
                "--serial-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_BREAK_SPEC_TEMP=0.7",
            ])
            self.assertEqual(code_bad, 1)
            self.assertFalse(data_bad["passed"])
            by_t = {r["temperature"]: r for r in data_bad["results"]}
            self.assertEqual(by_t[0.0]["status"], "pass")
            self.assertEqual(by_t[0.7]["status"], "fail")
            self.assertEqual(by_t[0.7]["first_mismatch_index"], 3)
            self.assertEqual(by_t[1.0]["status"], "pass")

            # Stop-reason mismatch fails
            code_stop, data_stop = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "10,11,12,13",
                "--temps", "0.0", "--seed", "42", "--gen", "8",
                "--serial-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_BREAK_SPEC_STOP=1",
            ])
            self.assertEqual(code_stop, 1)
            self.assertIn("spec_stop_reason_mismatch", data_stop["results"][0]["reason"])

            # Serial control non-determinism fails immediately
            counter = tdir / "cnt.txt"
            code_nd, data_nd = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "10,11,12,13",
                "--temps", "0.7", "--seed", "42", "--gen", "8",
                "--serial-env", "FAKE_ENGINE_KIND=qwen4",
                "--serial-env", "FAKE_BREAK_SERIAL_NONDET=1",
                "--serial-env", f"FAKE_COUNTER_FILE={counter}",
                "--spec-env", "FAKE_ENGINE_KIND=qwen4",
            ])
            self.assertEqual(code_nd, 1)
            self.assertFalse(data_nd["results"][0]["serial_match"])

    def test_same_inkling_glimmer_and_nemochonk_rng_reporting(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            exe = _write_exe(tdir / "tintero", FAKE_TINTERO_SCRIPT)
            glimmer_exe = _write_exe(tdir / "tintero-glimmer", FAKE_GLIMMER_SCRIPT)
            model = tdir / "model.gguf"
            draft = tdir / "draft.gguf"
            model.write_bytes(b"fake")
            draft.write_bytes(b"fake")

            # Inkling with --draft: T=0 checks spec, T=0.7/1.0 verify serial controls & skip spec cleanly
            code, data = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model), "--draft", str(draft),
                "--engine-kind", "inkling", "--tokens", "5,6,7,8",
                "--temps", "0.0,0.7,1.0", "--seed", "7", "--gen", "10",
                "--serial-env", "FAKE_ENGINE_KIND=inkling",
                "--spec-env", "FAKE_ENGINE_KIND=inkling",
            ])
            self.assertEqual(code, 0)
            by_t = {r["temperature"]: r for r in data["results"]}
            self.assertEqual(by_t[0.0]["status"], "pass")
            self.assertEqual(by_t[0.7]["status"], "pass_serial_only")
            self.assertEqual(by_t[0.7]["reason"], "inkling_draft_non_position_seeded_rng")
            self.assertEqual(by_t[1.0]["status"], "pass_serial_only")

            # Same Inkling --draft under --strict fails because T>0 spec is unsupported
            code_strict, _ = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model), "--draft", str(draft),
                "--engine-kind", "inkling", "--tokens", "5,6,7,8",
                "--temps", "0.0,0.7", "--seed", "7", "--gen", "6", "--strict",
                "--serial-env", "FAKE_ENGINE_KIND=inkling",
                "--spec-env", "FAKE_ENGINE_KIND=inkling",
            ])
            self.assertEqual(code_strict, 1)

            # Glimmer: T=0 passes all 3 passes, T=0.7/1.0 skipped as greedy-only
            code_g, data_g = self._run_cli([
                "same", "--engine", str(glimmer_exe), "--model", str(model), "--draft", str(draft),
                "--engine-kind", "glimmer", "--tokens", "1,2,3,4",
                "--temps", "0.0,0.7,1.0", "--gen", "8",
            ])
            self.assertEqual(code_g, 0)
            by_tg = {r["temperature"]: r for r in data_g["results"]}
            self.assertEqual(by_tg[0.0]["status"], "pass")
            self.assertEqual(by_tg[0.7]["status"], "skipped")
            self.assertEqual(by_tg[0.7]["reason"], "glimmer_greedy_only_no_rng")

            # NemoChonk: serial_1 == serial_2 across all 3 temps, spec reported unavailable
            code_n, data_n = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "nemochonk", "--tokens", "1,2,3,4",
                "--temps", "0.0,0.7,1.0", "--seed", "99", "--gen", "8",
                "--serial-env", "FAKE_ENGINE_KIND=nemochonk",
            ])
            self.assertEqual(code_n, 0)
            for row in data_n["results"]:
                self.assertEqual(row["status"], "pass_serial_only")
                self.assertTrue(row["serial_match"])
                self.assertEqual(row["reason"], "nemochonk_no_speculative_decoder")

    def test_check_prefill_parity_across_all_four_engines(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            exe = _write_exe(tdir / "tintero", FAKE_TINTERO_SCRIPT)
            glimmer_exe = _write_exe(tdir / "tintero-glimmer", FAKE_GLIMMER_SCRIPT)
            model = tdir / "model.gguf"
            model.write_bytes(b"fake")

            # Inkling: full per-position logits + KL
            code_i, data_i = self._run_cli([
                "check", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "inkling", "--tokens", "1,2,3,4,5,6",
                "--block-chunk", "128", "--gen", "8",
                "--env", "FAKE_ENGINE_KIND=inkling", "--env", "FAKE_BLOCK_DELTA=0.001",
            ])
            self.assertEqual(code_i, 0)
            self.assertTrue(data_i["kl_available"])
            self.assertEqual(data_i["logit_metrics"]["rows"], 6)
            self.assertEqual(data_i["logit_metrics"]["top1_agreement"], 1.0)
            self.assertLess(data_i["logit_metrics"]["kl_serial_to_block_max"], 1e-4)

            # Qwen4: final-position logits + KL + greedy tokens
            code_q, data_q = self._run_cli([
                "check", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "1,2,3,4",
                "--block-chunk", "64", "--gen", "8",
                "--env", "FAKE_ENGINE_KIND=qwen4",
            ])
            self.assertEqual(code_q, 0)
            self.assertTrue(data_q["kl_available"])
            self.assertEqual(data_q["logit_metrics"]["rows"], 1)
            self.assertEqual(data_q["token_comparison"]["agreement"], 1.0)

            # Qwen4 divergence fails check
            code_qf, data_qf = self._run_cli([
                "check", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "qwen4", "--tokens", "1,2,3,4",
                "--block-chunk", "64", "--gen", "8",
                "--env", "FAKE_ENGINE_KIND=qwen4", "--env", "FAKE_BLOCK_FLIP_TOP1=1",
            ])
            self.assertEqual(code_qf, 1)
            self.assertFalse(data_qf["passed"])
            self.assertEqual(data_qf["logit_metrics"]["top1_matches"], 0)

            # Glimmer: progressive serve vs block prefill + logits
            code_g, data_g = self._run_cli([
                "check", "--engine", str(glimmer_exe), "--model", str(model),
                "--engine-kind", "glimmer", "--tokens", "2,4,6,8", "--gen", "6",
            ])
            self.assertEqual(code_g, 0)
            self.assertTrue(data_g["kl_available"])
            self.assertEqual(data_g["logit_metrics"]["top1_agreement"], 1.0)
            self.assertEqual(data_g["token_comparison"]["agreement"], 1.0)

            # NemoChonk: chunk=1 vs chunk=128 greedy token agreement, KL marked unavailable
            code_n, data_n = self._run_cli([
                "check", "--engine", str(exe), "--model", str(model),
                "--engine-kind", "nemochonk", "--tokens", "1,2,3,4", "--gen", "8",
                "--env", "FAKE_ENGINE_KIND=nemochonk",
            ])
            self.assertEqual(code_n, 0)
            self.assertFalse(data_n["kl_available"])
            self.assertEqual(data_n["kl_unavailable_reason"], "nemochonk_no_logit_dump_exposed")
            self.assertEqual(data_n["token_comparison"]["agreement"], 1.0)

    def test_fresh_per_pass_and_offline_logits_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            exe = _write_exe(tdir / "tintero", FAKE_TINTERO_SCRIPT)
            model = tdir / "qwen4.gguf"
            draft = tdir / "dflash.safetensors"
            model.write_bytes(b"fake")
            draft.write_bytes(b"fake")

            code, data = self._run_cli([
                "same", "--engine", str(exe), "--model", str(model), "--draft", str(draft),
                "--engine-kind", "qwen4", "--spec-mode", "dflash-coupled",
                "--tokens", "10,11,12", "--temps", "0.0,0.7,1.0", "--seed", "123",
                "--gen", "6", "--fresh-per-pass",
                "--serial-env", "FAKE_ENGINE_KIND=qwen4",
                "--spec-env", "FAKE_ENGINE_KIND=qwen4",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(data["passed"])
            self.assertEqual(data["spec_mode"], "dflash-coupled")

            # Offline logit comparison via CLI
            s_bin = tdir / "serial.f32"
            b_bin = tdir / "block.f32"
            s_vals = [0.2, 3.0, -0.5, 0.1, 1.5, -0.2, 0.0, 0.3]
            b_vals = [0.2, 3.001, -0.5, 0.1, 1.499, -0.2, 0.0, 0.3]
            s_bin.write_bytes(struct.pack("<8f", *s_vals))
            b_bin.write_bytes(struct.pack("<8f", *b_vals))
            code_off, data_off = self._run_cli([
                "check", "--serial-logits", str(s_bin), "--block-logits", str(b_bin),
                "--vocab", "4", "--min-top1", "1.0", "--max-kl", "1e-4",
            ])
            self.assertEqual(code_off, 0)
            self.assertTrue(data_off["passed"])
            self.assertEqual(data_off["metrics"]["rows"], 2)
            self.assertEqual(data_off["metrics"]["top1_matches"], 2)

            # Non-matching offline logits fail threshold
            b_bad = tdir / "block_bad.f32"
            b_bad.write_bytes(struct.pack("<8f", 5.0, 0.0, -0.5, 0.1, 1.5, -0.2, 0.0, 0.3))
            code_bad, data_bad = self._run_cli([
                "check", "--serial-logits", str(s_bin), "--block-logits", str(b_bad),
                "--vocab", "4", "--min-top1", "1.0", "--max-kl", "1e-4",
            ])
            self.assertEqual(code_bad, 1)
            self.assertFalse(data_bad["passed"])
            self.assertEqual(data_bad["metrics"]["first_top1_mismatch"], 0)

    def test_same_http_mode(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_args):
                return

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                if self.path == "/v1/chat/completions":
                    t = float(body.get("temperature", 0.0))
                    seed = int(body.get("seed", 0))
                    text = f"reply-t{t:g}-s{seed}"
                    resp = {
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }]
                    }
                elif self.path == "/tokenize":
                    content = body.get("content", "")
                    resp = {"tokens": [ord(c) for c in content]}
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                raw = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}"
            code, data = self._run_cli([
                "same", "--url", url, "--spec-url", url,
                "--prompt", "Hello world", "--temps", "0.0,0.7,1.0", "--seed", "42", "--gen", "16",
            ])
            self.assertEqual(code, 0)
            self.assertTrue(data["passed"])
            self.assertEqual(len(data["results"]), 3)
            for row in data["results"]:
                self.assertEqual(row["status"], "pass")
                self.assertEqual(row["serial_1"]["stop_reason"], "stop")
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
