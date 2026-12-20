import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import prefix_disk_bench as bench


class RestartTest(unittest.TestCase):
    def run_fixture(self, arch, saved, loaded, reused):
        args = SimpleNamespace(arch=arch, engine=Path("test"), model="fixture", tokens=2,
                               depth=4096, disk_mib=1024, context=8192)
        qwen = arch == "qwen4exp"

        def engine(*args, log, env):
            mode = Path(log).stem
            count = 0
            trace = ""
            if mode == "save" and qwen:
                trace = "".join(f"prefix archive: saved_tokens={a}..{b} bytes=256\n"
                                for a, b in [(0, 1024), (1024, saved)])
            elif mode in ("resume", "append"):
                label = "prefix archive" if qwen else "persistent prefix"
                trace = f"{label}: loaded_tokens={loaded} bytes=512 read_ms=0.1\n"
                count = reused
            Path(log).write_text(trace)
            return SimpleNamespace(generate=lambda *args: iter([1, 2]), close=lambda: None,
                                   last={"finish": "length", "reused": count})

        output = io.StringIO()
        with TemporaryDirectory() as tmp, patch.object(bench, "StrataEngine", engine), redirect_stdout(output):
            bench.restart(args, Path(tmp), [1] * args.depth)
        return [json.loads(row)["reused"] for row in output.getvalue().splitlines()]

    def test_partial_qwen_and_full_inkling(self):
        self.assertEqual(self.run_fixture("qwen4exp", 3072, 3072, 3072), [0, 3072, 3072, 0])
        self.assertEqual(self.run_fixture("inkling2", 4096, 4096, 4096), [0, 4096, 4096, 0])

    def test_mismatched_checkpoint_or_reuse(self):
        with self.assertRaisesRegex(RuntimeError, "persistence trace"):
            self.run_fixture("qwen4exp", 3072, 1024, 1024)
        with self.assertRaisesRegex(RuntimeError, "unexpected resume reuse"):
            self.run_fixture("qwen4exp", 3072, 3072, 1024)
        with self.assertRaisesRegex(RuntimeError, "no Qwen4 checkpoint"):
            self.run_fixture("qwen4exp", 4096, 4096, 4096)
