"""Run from an extracted CUDA package with its release dependencies installed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import gguf

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "tools"))
from strata_tokenizer import bytes_to_unicode

PRESET = "docs/qwen4/native-q4-k-m.json"


def model_header(path):
    tokens = [*bytes_to_unicode().values(), "ab"]
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("qwen4")
    writer.add_token_list(tokens)
    writer.add_token_types([1] * len(tokens))
    writer.add_token_merges(["a b"])
    writer.add_chat_template("{{ messages[0].content }}")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()


def run(command, expected, env):
    result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    output = result.stdout + result.stderr
    if result.returncode == 0 or expected not in output:
        raise AssertionError(f"{command} exited {result.returncode}\n{output}")
    if "exporting tokenizer" in output:
        raise AssertionError(f"Launcher tried to export the embedded tokenizer\n{output}")
    print(f"{command[0]}: {expected}")


def main(platform):
    for name in (
        "docs/qwen4/native-iq3-xxs.json", "docs/qwen4/native-iq3-xxs-code.json",
        PRESET, "docs/qwen4/native-q4-k-m-mtp.json", "docs/qwen4/native-q4-k-m-dflash2.json",
        "docs/qwen4/native-q4-k-m-vision.json", "docs/qwen4/README.md",
        "tools/vision/CMakeLists.txt", "tools/vision/strata_vision.cpp", "tools/vision/ggml_vision_precision.py",
        "tools/qwen4_native_check.py", "tests/qwen4_native_greedy.json",
        "serve/doctor.py", "docs/DOCTOR.md", "tools/spec_metrics.py",
        "docs/inkling2-mini/cuda-24gb-fp4.json", "tools/ik2/chat_template.jinja",
    ):
        if not Path(name).is_file():
            raise AssertionError(f"Missing package file: {name}")
    coding = json.loads(Path("docs/qwen4/native-iq3-xxs-code.json").read_text(encoding="utf-8"))
    table = ROOT / coding["env"]["TINTERO_QWEN4_DRAFT_VOCAB_FILE"]
    if table.stat().st_size != 40960 * 4:
        raise AssertionError(f"Invalid IQ3_XXS draft vocabulary: {table}")
    for path in ROOT.rglob("*"):
        if not path.is_file() or ".venv" in path.relative_to(ROOT).parts:
            continue
        with path.open("rb") as stream:
            if (path.suffix.lower() in {".gguf", ".safetensors", ".onnx", ".npy", ".npz", ".pt", ".pth"}
                    or stream.read(4) == b"GGUF"):
                raise AssertionError(f"Unexpected weights or tensors: {path}")
    print("Qwen4 and Inkling release files present. No weights or tensors found.")

    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MAYA_SERVER_LOG": "0"}
    no_device = "load native CUDA kernel for this GPU"
    reached_engine = "the engine exited before it was ready"
    with tempfile.TemporaryDirectory(prefix="tintero-package-") as tmp:
        model = Path(tmp) / "metadata only.gguf"
        model_header(model)
        engine = "build/tintero.exe" if platform == "windows" else "./build/tintero"
        run([engine, "--model", str(model), "--tokens", "1", "--gen", "1"], no_device, env)
        if platform == "windows":
            run(["cmd", "/c", "START-TINTERO.bat", "--config", PRESET,
                 "--model", str(model), "--port", "0"], reached_engine, env)
            doc = subprocess.run(
                ["cmd", "/c", "START-TINTERO.bat", "doctor", "--no-bench", "--config", PRESET,
                 "--model", str(model), "--out", str(Path(tmp) / "doctor-smoke"), "--quiet"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            if doc.returncode != 0 or not (Path(tmp) / "doctor-smoke.json").is_file():
                raise AssertionError(f"doctor smoke failed ({doc.returncode}): {doc.stdout}\n{doc.stderr}")
        else:
            run(["./tintero.sh", "--config", PRESET, "--model", str(model), "--port", "0"], reached_engine, env)
            doc = subprocess.run(
                ["./tintero.sh", "doctor", "--no-bench", "--config", PRESET,
                 "--model", str(model), "--out", str(Path(tmp) / "doctor-smoke"), "--quiet"],
                env=env, capture_output=True, text=True, timeout=30,
            )
            if doc.returncode != 0 or not (Path(tmp) / "doctor-smoke.json").is_file():
                raise AssertionError(f"doctor smoke failed ({doc.returncode}): {doc.stdout}\n{doc.stderr}")
            env.update(TINTERO_CONFIG=PRESET, TINTERO_HOST="127.0.0.1", TINTERO_PORT="0")
            run(["./entrypoint.sh", "--model", str(model)], reached_engine, env)
            env["TINTERO_MODEL"] = str(model)
            run(["./entrypoint.sh"], reached_engine, env)


if __name__ == "__main__":
    main(sys.argv[1])
