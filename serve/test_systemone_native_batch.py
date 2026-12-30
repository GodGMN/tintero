"""Batched serve fairness and immediate decision_disabled responses."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from serve.test_systemone_native_isolation import ENGINE, Engine  # noqa: E402


def _score_line(rid: int, prefix: list[int], suffix: list[int]) -> str:
    total = len(prefix) + len(suffix)
    return (
        f"SCORE rid={rid} v=2 prefix={','.join(map(str, prefix))} "
        f"row={total - 1}/0,1,2/{','.join(map(str, suffix))}"
    )


class ScoreCheckEnvironmentTest(unittest.TestCase):
    def test_reference_stays_serial_with_parked_slots(self):
        from tools.systemone.score_check import clean_env

        for parking in ("TINTERO_QWEN4_SLOT_PARK_MIB", "TINTERO_QWEN4_SLOT_DISK_MIB"):
            settings = {"TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "4", parking: "12288"}
            with self.subTest(parking=parking), patch.dict(os.environ, settings):
                for env in (clean_env(), clean_env(settings)):
                    self.assertEqual(env["TINTERO_QWEN4_BATCH"], "1")
                    self.assertEqual(env["TINTERO_QWEN4_CACHE_SLOTS"], "1")
                    self.assertEqual(env[parking], "0")


@unittest.skipIf(ENGINE is None, "no native engine (set TINTERO_SYSTEMONE_ENGINE)")
class BatchFairnessTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir = tempfile.TemporaryDirectory(prefix="systemone-fairness-")
        cls.tmp = Path(cls.tmp_dir.name)
        from qwen35_gpu_parity import build_mini_qwen35

        cls.mini = build_mini_qwen35(cls.tmp, ctx_len=512)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir.cleanup()

    def _engine(self, name, extra, decision=True):
        env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
        env.update({"TINTERO_QWEN4_MTP": "0",
                    "TINTERO_QWEN4_DUMP_LOGITS": str(self.tmp / f"{name}.f32"),
                    **{k: str(v) for k, v in extra.items()}})
        args = ["--model", str(self.mini), "--max-context", "128", "--serve"]
        if decision:
            args.append("--decision")
        args.append("--eos")
        args.append("100000")
        return Engine(args, env, self.tmp / f"{name}.log")

    def _read_until(self, eng, pred, limit=1000):
        for _ in range(limit):
            raw = eng.proc.stdout.readline()
            if raw == "":
                raise RuntimeError("engine exited")
            text = raw.rstrip("\r\n")
            if pred(text):
                return text
        raise RuntimeError("condition not reached")

    def _collect(self, eng, gen_rids, score_rids):
        order = []
        seen_gen, seen_score = set(), set()
        while seen_gen != set(gen_rids) or seen_score != set(score_rids):
            raw = eng.proc.stdout.readline()
            if raw == "":
                raise RuntimeError("engine exited")
            text = raw.rstrip("\r\n")
            parts = text.split()
            if len(parts) >= 2 and parts[0] == "DONE" and parts[1] in gen_rids:
                seen_gen.add(parts[1])
                order.append(("GEN", parts[1]))
            elif len(parts) >= 2 and parts[0] == "SDONE" and parts[1] in score_rids:
                seen_score.add(parts[1])
                order.append(("SCORE", parts[1]))
            elif len(parts) >= 2 and parts[0] == "SERR" and parts[1] in score_rids:
                raise AssertionError(text)
        return order

    def test_score_not_starved_by_gen_flood_and_gen_not_starved_by_score_flood(self):
        prompt = [(i * 3 + 7) % 100 for i in range(20)]
        csv = ",".join(map(str, prompt))
        # Direction 1: 6 GENs queued; while two are active, 3 SCOREs arrive.
        # Active GENs finish, the SCORE runs before the remaining queued GENs.
        with self._engine("genflood", {
            "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "2",
            "TINTERO_QWEN4_PREFIX": "1",
        }) as eng:
            eng.write("GEN 32 rid=1 " + csv)
            self._read_until(eng, lambda l: l.startswith(("T ", "PP ")))
            for rid in (2, 3, 4):
                eng.write(f"GEN 24 rid={rid} " + csv)
            for rid in (901, 902, 903):
                eng.write(_score_line(rid, [40, 41, 42], [50, 51]))
            order = self._collect(eng, {"1", "2", "3", "4"}, {"901", "902", "903"})
            first_score = next(i for i, x in enumerate(order) if x[0] == "SCORE")
            last_gen = max(i for i, x in enumerate(order) if x[0] == "GEN")
            gen_done_before = sum(1 for x in order[:first_score] if x[0] == "GEN")
            self.assertLess(first_score, last_gen)
            self.assertLessEqual(gen_done_before, 2)
            self.assertEqual(len(order), 7)

        # Direction 2: SCORE flood + one queued GEN. At most one SCORE runs per
        # outer iteration, so the GEN is admitted after the first SCORE instead
        # of waiting behind the whole flood.
        with self._engine("scoreflood", {
            "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "2",
            "TINTERO_QWEN4_PREFIX": "1",
        }) as eng:
            eng.write("GEN 32 rid=201 " + csv)
            self._read_until(eng, lambda l: l.startswith(("T ", "PP ")))
            for rid in (911, 912, 913, 914):
                eng.write(_score_line(rid, [40, 41, 42], [50, 51]))
            eng.write("GEN 8 rid=202 " + csv)
            order = self._collect(eng, {"201", "202"}, {"911", "912", "913", "914"})
            gen202 = next(i for i, x in enumerate(order) if x == ("GEN", "202"))
            last_score = max(i for i, x in enumerate(order) if x[0] == "SCORE")
            self.assertLess(gen202, last_score)
            self.assertEqual(len(order), 6)

    def test_decision_rejected_for_other_architectures(self):
        import subprocess
        from qwen4_gpu_parity import GGUF_TYPE_STRING, write_gguf

        path = self.tmp / "other-arch.gguf"
        write_gguf(path, [("general.architecture", GGUF_TYPE_STRING, "inkling2")], [])
        env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
        res = subprocess.run(
            [str(ENGINE), "--model", str(path), "--serve", "--decision"],
            capture_output=True, text=True, timeout=60, env=env,
        )
        self.assertEqual(res.returncode, 1, (res.stdout, res.stderr))
        self.assertIn("--decision is only supported for native qwen4exp/qwen35 models", res.stderr)

    def test_decision_rejected_with_startup_lora(self):
        import subprocess

        env = {k: v for k, v in os.environ.items() if not k.startswith("TINTERO_")}
        res = subprocess.run(
            [str(ENGINE), "--model", str(self.mini), "--serve", "--decision",
             "--lora", str(self.tmp / "missing-adapter.gguf")],
            capture_output=True, text=True, timeout=60, env=env,
        )
        self.assertEqual(res.returncode, 1, (res.stdout, res.stderr))
        self.assertIn("--decision requires a base model without startup --lora", res.stderr)

    def test_decision_disabled_answered_while_gen_is_active(self):
        prompt = [(i * 5 + 3) % 100 for i in range(20)]
        with self._engine("disabled", {
            "TINTERO_QWEN4_BATCH": "2", "TINTERO_QWEN4_CACHE_SLOTS": "2",
        }, decision=False) as eng:
            eng.write("GEN 32 rid=1 " + ",".join(map(str, prompt)))
            self._read_until(eng, lambda l: l.startswith(("T ", "PP ")))
            eng.write("SCORE rid=77 v=2 prefix=- row=0/1/1")
            seen_serr = None
            done_seen = False
            for _ in range(1000):
                raw = eng.proc.stdout.readline()
                if raw == "":
                    raise RuntimeError("engine exited")
                text = raw.rstrip("\r\n")
                if text.startswith("SERR "):
                    seen_serr = text
                    break
                if text.startswith("DONE 1 "):
                    done_seen = True
                    break
            self.assertIsNotNone(seen_serr)
            self.assertFalse(done_seen)
            self.assertTrue(seen_serr.startswith("SERR 77 decision_disabled "), seen_serr)
            # The active GEN still finishes normally.
            self._read_until(eng, lambda l: l.startswith("DONE 1 "))


if __name__ == "__main__":
    unittest.main()
