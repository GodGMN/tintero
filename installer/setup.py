"""Install into the checkout and validate a candidate profile before saving it."""

import json
import os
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


def engine(plan, report=None):
    if plan["asset"]:
        exe = prebuilt(plan["asset"], HOME, report)
        try:
            check_engine(exe)
            return exe
        except (OSError, RuntimeError) as error:
            if build_errors(plan["backend"]):
                raise
            print(f"{error}\nFalling back to a source build.")
    if report:
        report("Building the engine from source")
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
    cmd = [PYTHON, "tintero.py", "--config", config, "--host", "127.0.0.1", "--port", str(port)]
    if config != CONFIG:
        # Stop validation by EOF. Keep any fallback Ctrl+Break inside the
        # validation group and leave the live server attached to Ctrl+C.
        flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
        return subprocess.Popen([*cmd, "--parent-pipe"], stdin=subprocess.PIPE, creationflags=flags)
    return subprocess.Popen(cmd)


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


def launch(config, port, keep_running):
    if config != CONFIG:
        cfg = json.loads(config.read_text(encoding="utf-8"))
        # Keep the requested port for the live server. Validation must finish
        # and release the GPU before the saved profile is loaded.
        with ready_server(config, doctor._free_loopback_port()) as (_, client):
            reply = client.stream_chat(cfg["model_name"], "Say hello", 16)
            if reply["stream_error"] or not reply["delta_chunks"]:
                raise RuntimeError("The engine did not generate any text.")
        config.replace(CONFIG)
        print("Inference passed. Profile saved. Restart with ./install.sh --start or INSTALL-TINTERO.bat --start.")
    if not keep_running:
        return 0
    # The server retains its startup path for live settings and context writes.
    with ready_server(CONFIG, port) as (proc, client):
        print(f"Tintero ready at {client.base_url}. Press Ctrl+C to stop.", flush=True)
        return proc.wait()


@contextmanager
def installation_lock():
    """Serialize writes to the shared environment, downloads and candidate profile."""
    HOME.mkdir(exist_ok=True)
    with (HOME / "install.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Cannot lock this checkout. Is another installation running?") from exc
        yield


def install(plan, opts):
    prepare(plan, opts)
    if not opts.no_model and not opts.no_start:
        return launch(CONFIG, opts.port, True)
    return 0


def prepare(plan, opts, report=None):
    """Install and validate without starting the long-running server."""
    with installation_lock():
        _prepare(plan, opts, report)


def _prepare(plan, opts, report):
    if not opts.no_model and not opts.no_start:
        check_port(opts.port)
    if report:
        report("Installing Python dependencies")
    if not PYTHON.is_file():
        run(sys.executable, "-m", "venv", PYTHON.parent.parent)
    run(PYTHON, "-m", "pip", "install", "-r", "docker/requirements.txt")
    if report:
        report("Preparing the engine")
    exe = engine(plan, report)
    if opts.no_model:
        print(f"Engine verified at {exe}. Run again without --no-model to configure inference.")
        return 0
    parts = list(files(plan["model"], plan["profile"], Path(plan["models_dir"])))
    for artifact in parts:
        fetch(*artifact, report=report)
    model = parts[0][0]
    cfg = preset(plan["profile"])
    cfg.update(exe=str(exe.relative_to(ROOT)), gpu=plan["gpu"])
    cfg["args"][cfg["args"].index("--model") + 1] = str(model)
    if "--draft" in cfg["args"]:
        cfg["args"][cfg["args"].index("--draft") + 1] = str(parts[1][0])
    if not cfg.get("tokenizer_from_model"):
        if report:
            report("Exporting the tokenizer")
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
    candidate = HOME / "candidate.json"
    candidate.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    if report:
        report("Testing inference")
    launch(candidate, opts.port, False)
