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
        "docs/qwen4/native-q4-k-s.json",
        PRESET, "docs/qwen4/native-q4-k-m-mtp.json", "docs/qwen4/native-q4-k-m-dflash2.json",
        "docs/qwen4/native-q4-k-m-vision.json", "docs/qwen4/README.md",
        "tools/vision/CMakeLists.txt", "tools/vision/strata_vision.cpp", "tools/vision/ggml_vision_precision.py",
        "tools/qwen4_native_check.py", "tests/qwen4_native_greedy.json",
        "serve/doctor.py", "docs/DOCTOR.md", "tools/spec_metrics.py",
        "docs/inkling2-mini/cuda-24gb-fp4.json", "tools/ik2/chat_template.jinja",
        "tools/ik2_ablate/directions/v21-pc4.f32", "tools/ik2_ablate/directions/v21-pc4.json",
        "tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32",
        "tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.json",
    ):
        if not Path(name).is_file():
            raise AssertionError(f"Missing package file: {name}")
    qwen4_dir = ROOT / "tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32"
    if qwen4_dir.stat().st_size != 40 * 2 * 2048 * 4:
        raise AssertionError(f"Invalid Qwen4 refusal direction size: {qwen4_dir}")
    ik2_dir = ROOT / "tools/ik2_ablate/directions/v21-pc4.f32"
    if ik2_dir.stat().st_size != 2304 * 4:
        raise AssertionError(f"Invalid Inkling refusal direction size: {ik2_dir}")
    sys.path.insert(0, str(ROOT))
    from serve.server import child_env
    qwen4_cfg = json.loads(Path(PRESET).read_text(encoding="utf-8"))
    ik2_cfg = json.loads(Path("docs/inkling2-mini/cuda-24gb-fp4.json").read_text(encoding="utf-8"))
    if Path(child_env(qwen4_cfg)["QWEN4_ABLATE_VEC"]).resolve() != qwen4_dir.resolve():
        raise AssertionError("Qwen4 preset did not auto-resolve bundled direction relative to install root")
    ik2_env = child_env(ik2_cfg)
    if Path(ik2_env["IK2_ABLATE"]).resolve() != ik2_dir.resolve():
        raise AssertionError("Inkling preset did not auto-resolve bundled direction relative to install root")
    if (ik2_env.get("IK2_ABLATE_SCALE"), ik2_env.get("IK2_ABLATE_VISITS"), ik2_env.get("IK2_ABLATE_KEEP_NORM")) != (
        "1.6", "22:48", "1"
    ):
        raise AssertionError(f"Unexpected bundled Inkling ablation defaults: {ik2_env}")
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
            # The server starts the bundled encoder from the preset's extensionless path, in a work directory of its own
            from serve.server import Vision
            vision_cfg = json.loads(Path("docs/qwen4/native-q4-k-m-vision.json").read_text(encoding="utf-8"))["vision"]
            try:
                Vision({**vision_cfg, "mmproj": str(Path(tmp) / "missing mmproj.gguf"), "model": str(model)}).close()
            except RuntimeError as e:
                if "the vision encoder did not start: ERR cannot" not in str(e):
                    raise
                print(f"{vision_cfg['exe']}: {e}")
            else:
                raise AssertionError("the image encoder started without a projector")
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
