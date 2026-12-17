"""Read-only hardware inventory and conservative, preset-based capacity checks."""

import ctypes
import importlib.util
import json
import os
import platform
import re
import shutil
import subprocess
from pathlib import Path

from serve import doctor

from .artifacts import ENGINES, RELEASE, files

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / ".tintero"
GIB = 1 << 30
# Minimum nominal VRAM, free VRAM and installed host RAM in GiB.
# Allow for display/firmware reservations when matching nominal capacities.
PROFILES = {
    "cuda-12gb-tiered": ("inkling", "cuda", 12, 9, 32),
    "cuda-24gb-fp4": ("inkling", "cuda", 24, 21, 16),
    "cuda-80gb": ("inkling", "cuda", 80, 32, 16),
    "dgx-spark-quality": ("inkling", "121", 0, 0, 96),
    "ik2-mini-gfx1100": ("inkling", "gfx1100", 24, 22, 16),
    # docs/HIP-PORT.md documents staged loading on a 5.7 GiB host.
    "ik2-mini-gfx1201": ("inkling", "gfx1201", 32, 21, 6),
    "native-iq3-xxs": ("iq3", "cuda", 12, 9, 32),
    "native-q4-k-s": ("q4", "cuda", 24, 22, 16),
}


def preset(name):
    folder = "inkling2-mini" if PROFILES[name][0] == "inkling" else "qwen4"
    return json.loads((ROOT / "docs" / folder / (name + ".json")).read_text(encoding="utf-8"))


def output(*args):
    try:
        return subprocess.check_output(args, timeout=10, text=True, errors="replace", stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return ""


def architectures(vendor):
    if vendor == "nvidia":
        data = output("nvidia-smi", "--query-gpu=index,compute_cap", "--format=csv,noheader,nounits")
        return {int(i): major + minor for i, major, minor in re.findall(r"(\d+),\s*(\d+)\.(\d+)", data)}
    if os.name == "nt":
        info = output("hipInfo.exe")
        return {int(i): arch for i, arch in re.findall(r"device#\s*(\d+)[^#]*?(gfx\w+)", info)}
    # Match the KFD node ordering used by serve.telemetry.amd_device_dir.
    result = {}
    nodes = Path("/sys/class/kfd/kfd/topology/nodes")
    for path in sorted(nodes.glob("[0-9]*/properties"), key=lambda p: int(p.parent.name)):
        try:
            props = dict(line.split(maxsplit=1) for line in path.read_text().splitlines() if " " in line)
            version = int(props["gfx_target_version"])
            if version and int(props["simd_count"]):
                result[len(result)] = f"gfx{version // 10000}{version // 100 % 100:x}{version % 100:x}"
        except (OSError, ValueError, KeyError):
            continue
    return result


def inventory():
    hw = doctor.probe_hardware()
    gpus = hw["gpus"]
    if gpus:
        arch = architectures(gpus[0]["vendor"])
        for gpu in gpus:
            gpu["arch"] = arch.get(gpu["index"])
    machine = platform.machine().lower()
    return {
        "system": platform.system(),
        "machine": {"amd64": "x86_64", "arm64": "aarch64"}.get(machine, machine),
        "cpu": hw["cpu"]["name"],
        "ram": hw["memory"]["ram_total_gib"],
        "available": hw["memory"]["ram_available_gib"],
        "disk": shutil.disk_usage(ROOT).free,
        "driver": hw["drivers"]["nvidia_driver_version"],
        "gpus": gpus,
        "kfd_access": os.access("/dev/kfd", os.R_OK | os.W_OK) if platform.system() == "Linux" else None,
    }


def runtime_present(libraries):
    try:
        for lib in libraries:
            ctypes.CDLL(lib)
        return True
    except OSError:
        return False


def asset_for(hw, arch):
    if (ROOT / "VERSION").read_text().strip() != RELEASE:
        return None
    driver = int((hw["driver"] or "0").split(".")[0]) if not arch.startswith("gfx") else 0
    if hw["system"] == "Windows":
        if arch in ("80", "86", "89", "120") and driver >= 570:
            return "windows-x86_64-cuda.zip"
        return None
    if arch == "gfx1100":
        flavor, libs = "hip-gfx1100", ["libamdhip64.so.7", "libhipblas.so.3"]
    elif driver >= 580 and arch in ("80", "86", "89", "90", "120", "121"):
        flavor, libs = "cuda", ["libcuda.so.1", "libcudart.so.13", "libcublas.so.13"]
    else:
        return None
    asset = f"linux-{hw['machine']}-{flavor}.tar.gz"
    if asset in ENGINES and runtime_present(libs + ["libgomp.so.1"]):
        return asset
    return None


def rocm():
    return Path(os.environ.get("ROCM_PATH") or os.environ.get("HIP_PATH") or "/opt/rocm")


def hip_compiler():
    return rocm() / ("bin/clang++.exe" if os.name == "nt" else "llvm/bin/clang++")


def build_errors(backend):
    errors = []
    if os.name == "nt":
        if not shutil.which("cl"):
            errors.append("Install Visual Studio C++ Build Tools and run from Developer PowerShell (x64).")
    elif not shutil.which(os.environ.get("CXX", "c++")):
        errors.append("Install a C++20 compiler (e.g. build-essential).")
    if backend == "cuda" and not shutil.which("nvcc"):
        errors.append("Install CUDA Toolkit with nvcc on PATH or the CUDA 13 runtime for Linux binaries.")
    if backend == "hip" and not hip_compiler().is_file():
        errors.append("Install ROCm with clang++ and hipBLAS or set ROCM_PATH.")
    return errors


def plan(hw, opts):
    errors, warnings = [], []
    result = {"hardware": hw, "errors": errors, "warnings": warnings, "profiles": {}}
    if (hw["system"], hw["machine"]) not in (("Windows", "x86_64"), ("Linux", "x86_64"), ("Linux", "aarch64")):
        errors.append("Installer supports Windows x64 and Linux x86_64/aarch64.")
    if not all(importlib.util.find_spec(m) for m in ("venv", "ensurepip")):
        errors.append("Install Python venv with ensurepip (e.g. python3-venv).")
    candidates = [g for g in hw["gpus"] if opts.gpu is None or g["index"] == opts.gpu]
    if not candidates:
        errors.append("No matching GPU detected. Check the driver, device access and --gpu.")
        return result
    gpu = max(candidates, key=lambda g: g["vram_free_mib"] or 0)
    arch = gpu["arch"]
    backend = "cuda" if gpu["vendor"] == "nvidia" else "hip"
    result.update(gpu=gpu["index"], backend=backend, arch=arch)
    if not arch:
        errors.append("Cannot identify architecture. Check nvidia-smi or AMD KFD/hipInfo.")
    elif backend == "cuda" and (int(arch) < 80 and arch != "75"):
        errors.append("CUDA requires SM 75 (experimental) or SM 80+.")
    elif backend == "hip" and arch not in ("gfx1100", "gfx1201"):
        errors.append(f"No automatic HIP preset for {arch}.")
    if arch in ("75", "gfx1201") or (backend == "hip" and hw["system"] == "Windows"):
        warnings.append("Experimental GPU or platform. Verify the inference test.")
    if backend == "cuda" and not re.match(r"^\d+(?:\.|$)", hw["driver"] or ""):
        errors.append("NVIDIA driver version unavailable.")
    elif backend == "cuda":
        minimum = 570 if hw["system"] == "Windows" else 580
        if int(hw["driver"].split(".")[0]) < minimum:
            warnings.append(f"Release binary needs NVIDIA driver {minimum}+. Trying the installed toolkit.")
    if backend == "hip" and hw.get("kfd_access") is False:
        errors.append("Check read/write access to /dev/kfd and the render group.")
    total, free = (gpu[k] or 0 for k in ("vram_total_mib", "vram_free_mib"))
    for name, (key, target, vram, needed, ram) in PROFILES.items():
        reasons = []
        if target not in (backend, arch):
            reasons.append(f"requires {target}")
        if total < vram * 1000:
            reasons.append(f"requires a {vram} GB GPU")
        if free < needed * 1024:
            reasons.append(f"needs about {needed} GiB free VRAM")
        if (hw["ram"] or 0) < ram * 0.93:
            reasons.append(f"recommended RAM {ram} GB")
        required_ram = 16 if key == "iq3" or name == "cuda-12gb-tiered" else 4
        if name == "dgx-spark-quality":
            required_ram = 32
        if name == "ik2-mini-gfx1201":
            required_ram = 2
        if (hw["available"] or 0) < required_ram:
            reasons.append(f"needs about {required_ram} GiB available RAM")
        result["profiles"][name] = reasons
    choices = [
        name
        for name, reasons in result["profiles"].items()
        if not reasons
        and (opts.model is None or (opts.model == "inkling") == (PROFILES[name][0] == "inkling"))
        and opts.profile in ("auto", name)
    ]
    if not choices and backend == "hip" and opts.model != "qwen4":
        # Still show disk and build requirements when a supported Radeon is busy.
        choices = [p for p, spec in PROFILES.items() if spec[1] == arch and opts.profile in ("auto", p)]
        if choices:
            errors.extend(result["profiles"][choices[0]])
    if not choices:
        errors.append("No matching model profile. Use --list-profiles for details.")
    else:
        name = choices[-1]
        if opts.model is None:
            name = next((p for p in reversed(choices) if PROFILES[p][0] == "inkling"), name)
        key = PROFILES[name][0]
        args = preset(name)["args"]
        result.update(profile=name, model=key, context=int(args[args.index("--max-context") + 1]))
        directory = opts.models_dir or Path("models")
        result["models_dir"] = str(directory)
        remaining = 0
        if not opts.no_model:
            for path, _, size, _ in files(key, name, directory):
                if path.exists():
                    if path.stat().st_size != size:
                        errors.append(f"Unexpected size for {path}. Move it aside and retry.")
                else:
                    part = path.with_suffix(path.suffix + ".part")
                    remaining += size - (min(size, part.stat().st_size) if part.exists() else 0)
        result["download_bytes"] = remaining
        if arch and (backend == "hip" or not errors):
            asset = None if opts.build else asset_for(hw, arch)
            result["asset"] = asset
            if not asset:
                errors.extend(build_errors(backend))
            required = (3 if asset else 6) * GIB
            if not opts.no_model:
                volume = directory.resolve()
                while not volume.exists() and volume != volume.parent:
                    volume = volume.parent
                if not volume.is_dir() or not os.access(volume, os.W_OK):
                    errors.append(f"Cannot write models under {volume}.")
                elif volume.stat().st_dev == ROOT.stat().st_dev:
                    required += remaining
                elif shutil.disk_usage(volume).free < remaining:
                    errors.append(f"Insufficient model space on {volume}.")
            result["required_bytes"] = required
            if hw["disk"] < required:
                errors.append("Insufficient free space. Consider --models-dir on another disk.")
    return result
