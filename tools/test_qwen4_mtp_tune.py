import io
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen4_draft_vocab as vocab
import qwen4_mtp_bench as bench
import qwen4_mtp_sim as sim
import qwen4_mtp_tune as tune


class ExperimentTests(unittest.TestCase):
    def test_project_tables(self):
        stock = list(x for x, in struct.iter_unpack("<I", (tune.HERE.parent /
                     "data/qwen4-draft/qwen4-code-es-40960.u32").read_bytes()))
        mandatory = list(range(256)) + list(range(248044, 248077))
        rare = next(iter(set(range(200000)) - set(stock)))
        for size in (8192, 16384):
            ids, stats = vocab.build(stock, mandatory, {rare: 20}, size, project=True)
            self.assertEqual(len(set(ids)), size)
            self.assertTrue(set(mandatory + [rare]).issubset(ids))
            self.assertEqual(stats["project"], 1)

    def test_truncation(self):
        self.assertEqual(sim.truncate([.2, .8, .8], 3, .5), (1, 1))
        self.assertEqual(sim.truncate([.9, .2, .8], 3, .5), (1, 2))
        self.assertEqual(sim.truncate([.9, .5, .2], 3, .5), (2, 3))
        self.assertEqual(sim.truncate([.9, .5, .2], 2, .5), (2, 2))

    def test_calibration(self):
        rows = ["MTP_TRACE 50 1 1 2 0 .9", "MTP_TRACE 60 2 2 3 0 .9 .2",
                "MTP_TRACE 5000 1 1 2 0 .9"]
        data = list(sim.simulate(sim.load_trace(rows)))
        self.assertEqual(len(data), 202)
        self.assertEqual(data[-1]["estimated_tok_s"], 2000 / 3)
        self.assertEqual(data[151]["estimated_tok_s"], 500)
        self.assertEqual(data[101]["estimated_tok_s"], 600)
        for row in ("MTP_TRACE 0 2 1 2 3 .7", "MTP_TRACE 0 0 nan 1 2 .3", "no data"):
            with self.assertRaises(ValueError):
                sim.load_trace([row])

    def test_inactive_head(self):
        log = "qwen4 MTP head: picks=7 rows=14336 reduced=0"
        self.assertEqual(bench.check_work(log, ["fused"])["head_rows"], 14336)
        with self.assertRaises(RuntimeError):
            bench.check_work(log, ["head"])

    def test_conflicts_and_drift(self):
        self.assertEqual(tune.combine(dict(chain=1, hybrid=2, head=1, fused=3)), ["fused", "hybrid"])
        with self.assertRaises(ValueError):
            tune.score('CODING_AB {"repeat":0,"control_drift_pct":7,"decode_vs_faster_control_pct":10}', 1)

    def test_resume_and_reject_failed_candidate(self):
        calls = []
        def run(cmd, stdout, stderr, env):
            calls.append(cmd)
            if "head" in cmd:
                return SimpleNamespace(returncode=1)
            if "--repeat" in cmd:
                for i in range(int(cmd[cmd.index("--repeat") + 1])):
                    print("CODING_AB", json.dumps(dict(repeat=i, control_drift_pct=1,
                          decode_vs_faster_control_pct=4 if "project" in cmd else 2)), file=stderr)
            return SimpleNamespace(returncode=0)
        with tempfile.TemporaryDirectory() as td, patch.object(tune.subprocess, "run", run), \
                patch.object(sys, "stdout", io.StringIO()), patch.object(sys, "stderr", io.StringIO()):
            root = Path(td)
            model = root / "tiny.gguf"
            model.write_bytes(b"fixture")
            out = root / "experiment"
            argv = ["tune", __file__, str(model), str(out), "--features", "head", "project", "graph"]
            with patch.object(sys, "argv", argv):
                self.assertEqual(tune.main(), 0)
                count = len(calls)
                self.assertTrue(any("graph" in c and "project" in c for c in calls))
                self.assertEqual(tune.main(), 0)
                self.assertEqual(count, len(calls))
                candidate = json.loads((out / "candidate.json").read_text())
                self.assertEqual(candidate["env"]["TINTERO_QWEN4_MTP_PROJECT"], "1")
                self.assertEqual(candidate["env"]["TINTERO_QWEN4_MTP_HEAD"], "0")
                model.write_bytes(b"changed")
                with self.assertRaises(SystemExit):
                    tune.main()


if __name__ == "__main__":
    unittest.main()
