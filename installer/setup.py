"""Install into the checkout and validate a candidate profile before saving it."""

import json
import os
import shutil
import socket
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path

from serve import doctor

from .artifacts import fetch, files, prebuilt
from .planner import HOME, ROOT, build_errors, hip_compiler, preset, rocm

PYTHON = HOME / "venv" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CONFIG = HOME / "config.json"


def run(*cmd):
    subprocess.run(cmd, check=True)


def cmake_commands(plan):
    arch = plan["arch"]
    dest = HOME / f"build-{arch}"
    cmd = [
        "cmake",
        "-S",
        ".",
        "-B",
        str(dest),
        "-G",
        "Ninja",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DTINTERO_BUILD_TESTS=OFF",
    ]
    if plan["backend"] == "cuda":
        cmd += ["-DTINTERO_ENABLE_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}-real"]
    else:
        cmd += [
            "-DTINTERO_ENABLE_HIP=ON",
            f"-DCMAKE_PREFIX_PATH={rocm()}",
            f"-DCMAKE_HIP_COMPILER={hip_compiler()}",
            f"-DCMAKE_HIP_ARCHITECTURES={arch}",
            f"-DGPU_TARGETS={arch}",
        ]
    jobs = min(4, os.cpu_count() or 1, max(1, int(plan["hardware"]["available"] // 4)))
    return cmd, ["cmake", "--build", str(dest), "--target", "tintero", "--parallel", str(jobs)]


def check_engine(exe):
    test = subprocess.run([exe], check=False, capture_output=True, timeout=30)
    if test.returncode != 1 or b"usage: tintero --model" not in test.stdout + test.stderr:
        raise RuntimeError(
            f"Engine failed to load ({test.returncode}). Check runtime libraries and drivers. "
            + test.stderr.decode(errors="replace")[:500]
        )


def engine(plan):
    if plan["asset"]:
        exe = prebuilt(plan["asset"], HOME)
        try:
            check_engine(exe)
            return exe
        except (OSError, RuntimeError) as error:
            if build_errors(plan["backend"]):
                raise
            print(f"{error}\nFalling back to a source build.")
    run(PYTHON, "-m", "pip", "install", "cmake>=3.24", "ninja")
    os.environ["PATH"] = str(PYTHON.parent) + os.pathsep + os.environ.get("PATH", "")
    for cmd in cmake_commands(plan):
        run(*cmd)
    exe = HOME / ("build-" + plan["arch"]) / ("tintero.exe" if os.name == "nt" else "tintero")
    check_engine(exe)
    return exe


def check_port(port):
    with socket.socket() as sock:
        # Match the HTTP server so a recent TCP connection in TIME_WAIT
        # does not block an immediate restart on the same port.
        if os.name != "nt":
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind(("127.0.0.1", port))


def server(config, port):
    check_port(port)
    return subprocess.Popen([PYTHON, "tintero.py", "--config", config, "--host", "127.0.0.1", "--port", str(port)])


@contextmanager
def ready_server(config, port):
    url = f"http://127.0.0.1:{port}"
    key = os.getenv("TINTERO_API_KEY") or os.getenv("MAYA_API_KEY", "")
    client = doctor.TinteroClient(url, api_key=key.split(",")[0].strip(), timeout=180)
    proc = server(config, port)
    try:
        doctor._wait_server_ready(client, proc)
        yield proc, client
    finally:
        doctor._stop_managed_server(proc)


def launch(config, port, keep_running, on_valid=None):
    cfg = json.loads(config.read_text(encoding="utf-8"))
    url = f"http://127.0.0.1:{port}"
    key = os.getenv("TINTERO_API_KEY") or os.getenv("MAYA_API_KEY", "")
    client = doctor.TinteroClient(url, api_key=key.split(",")[0].strip(), timeout=180)
    proc = server(config, port)
    try:
        doctor._wait_server_ready(client, proc)
        if on_valid:
            reply = client.stream_chat(cfg["model_name"], "Say hello", 16)
            if reply["stream_error"] or not reply["delta_chunks"]:
                raise RuntimeError("The engine did not generate any text.")
            on_valid()
            print(
                "Inference passed. Profile saved. Restart with ./install.sh --start or INSTALL-TINTERO.bat --start."
            )
        if keep_running:
            print(f"Tintero ready at {url}. Press Ctrl+C to stop.", flush=True)
            return proc.wait()
        return 0
    finally:
        doctor._stop_managed_server(proc)


def install(plan, opts):
    if not opts.no_model:
        check_port(opts.port)
    HOME.mkdir(exist_ok=True)
    if not PYTHON.is_file():
        run(sys.executable, "-m", "venv", PYTHON.parent.parent)
    run(PYTHON, "-m", "pip", "install", "-r", "docker/requirements.txt")
    exe = engine(plan)
    if opts.no_model:
        print(f"Engine verified at {exe}. Run again without --no-model to configure inference.")
        return 0
    parts = list(files(plan["model"], plan["profile"], Path(plan["models_dir"])))
    for artifact in parts:
        fetch(*artifact)
    model = parts[0][0]
    cfg = preset(plan["profile"])
    cfg.update(exe=str(exe.relative_to(ROOT)), gpu=plan["gpu"])
    cfg["args"][cfg["args"].index("--model") + 1] = str(model)
    if "--draft" in cfg["args"]:
        cfg["args"][cfg["args"].index("--draft") + 1] = str(parts[1][0])
    if not cfg.get("tokenizer_from_model"):
        run(
            PYTHON,
            "tools/strata_tokenizer.py",
            "--gguf",
            model,
            "--out",
            HOME,
            "--chat-template",
            "tools/ik2/chat_template.jinja",
        )
        cfg["tokenizer"] = str((HOME / "tokenizer").relative_to(ROOT))
    # The server keeps its --config path to save context and thinking-budget changes,
    # so validate the profile in place and put the previous one back if that fails.
    backup = CONFIG.with_name(CONFIG.name + ".bak")
    previous = CONFIG.exists()
    if previous:
        shutil.copy2(CONFIG, backup)
    CONFIG.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    valid = []
    try:
        return launch(CONFIG, opts.port, not opts.no_start, on_valid=lambda: valid.append(True))
    finally:
        if valid:
            backup.unlink(missing_ok=True)
        elif previous:
            os.replace(backup, CONFIG)
        else:
            CONFIG.unlink(missing_ok=True)
