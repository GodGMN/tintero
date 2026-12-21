"""Small synthetic Qwen4 test for the libllama adapter."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from qwen4_gpu_parity import build_mini_qwen4
from qwen4_metal_testkit import benchmark

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    model = build_mini_qwen4(root)[0]
    for flags in ([], ["--cpu-moe"]):
        try:
            benchmark([sys.argv[1], "--serve", "--model", str(model), "--ctx", "256", "--chunk", "8", *flags],
                      [("prefill", list(range(1, 19)), 0), ("decode", [4, 3, 2, 1], 4)], root, 120)
            result = json.loads((root / "results.jsonl").read_text().splitlines()[-1])
            if len(result["tokens"]) != 4:
                raise RuntimeError("Incomplete synthetic generation")
            if flags and "buffer type overridden to CPU" not in (root / "engine.log").read_text():
                raise RuntimeError("No experts mapped to CPU")
        except Exception:
            print((root / "engine.log").read_text()[-3000:])
            raise
