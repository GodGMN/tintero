"""Pinned release binaries and GGUF files. Download into private staging paths."""

import hashlib
import json
import os
import shutil
import tarfile
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

RELEASE = "0.4.0"
# Size, mtime and digest of files already checked, so a re-run skips hashing tens of GB.
VERIFIED = Path(__file__).resolve().parents[1] / ".tintero" / "verified.json"
ENGINES = {
    "linux-aarch64-cuda.tar.gz": "2ae12e7988cb3bb6da014b5244b959324a5962a9fc81531d4c5baaaa1723c315",
    "linux-x86_64-cuda.tar.gz": "ad1127a255f7195f87e9c3d1aea41b9cb3cb1e4c5ee542cf6ef0f3acc86cb5f9",
    "linux-x86_64-hip-gfx1100.tar.gz": "32fbf8158380d77daf76c2cd0c6ddf10717f471c05278c44b0184d29cd82e7c6",
    "windows-x86_64-cuda.zip": "bd812d91749de3daee4c1795a95257ebe9fb4cfdd397ca46b5a310e8d92c5e93",
}

# Remote path, exact size, LFS SHA-256. The engine discovers adjacent numbered shards.
MODELS = {
    "inkling": (
        "ggml-org/Inkling-2-Mini-GGUF",
        "0bdc580634ceac4c4d921f452777bf44228de9af",
        [
            (
                "Inkling-2-Mini-IQ4_NL.gguf",
                17627940768,
                "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4",
            ),
        ],
    ),
    "q4": (
        "ggml-org/Qwen4-35B-A3B-GGUF",
        "a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11",
        [
            (
                "Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf",
                10948032,
                "3541f3a49fa532033534566924d059f408365636fb0bb7e43743e3a1868e972c",
            ),
            (
                "Qwen4-35B-A3B-Q4_K_M-00002-of-00003.gguf",
                27989660224,
                "5adee87dac6970b651dae0221d822f8ffbe99f3dbd49b9f654c750ae091a0634",
            ),
            (
                "Qwen4-35B-A3B-Q4_K_M-00003-of-00003.gguf",
                4897230240,
                "70d8ede707bb6c36bdd91c3d728b76378e61a991177cdcc7b65bee70dde5f5e7",
            ),
        ],
    ),
    "iq3": (
        "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
        "5ad37d0645bfce69cab202c1077fad1243e25bed",
        [
            (
                "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf",
                15537914144,
                "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033",
            ),
            (
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf",
                21760487616,
                "537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e",
            ),
        ],
    ),
}


def files(key, profile=None, directory=Path("models")):
    repo, revision, parts = MODELS[key]
    for remote, size, digest in parts:
        name = remote if key != "iq3" or "/" not in remote else parts[0][0].replace("00001", "00002")
        yield directory / name, f"https://huggingface.co/{repo}/resolve/{revision}/{remote}", size, digest
    if profile == "dgx-spark-quality":
        yield (
            directory / "mtp.safetensors",
            (
                "https://huggingface.co/thinkingmachines/Inkling-2-Mini/resolve/"
                "5703cc202c340ac1bfcaa761345d5fd4cfc1d21c/mtp.safetensors"
            ),
            635801416,
            "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
        )


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _stamp(path, digest):
    stat = path.stat()
    return str(path.resolve()), [digest, stat.st_size, stat.st_mtime_ns]


def _verified():
    try:
        return json.loads(VERIFIED.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def remember(path, digest):
    cache = _verified()
    key, stamp = _stamp(path, digest)
    cache[key] = stamp
    VERIFIED.parent.mkdir(parents=True, exist_ok=True)
    VERIFIED.write_text(json.dumps(cache, indent=2) + "\n", encoding="utf-8")


def fetch(path, url, size, digest, report=None):
    if path.exists():
        key, stamp = _stamp(path, digest)
        if _verified().get(key) == stamp:
            return
        if report:
            report(f"Verifying {path.name}")
        print(f"Verifying {path}", flush=True)
        if sha256(path) != digest:
            raise RuntimeError(f"Unexpected SHA-256 for {path}. Move it aside and retry.")
        remember(path, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(path.suffix + ".part")
    if size and part.exists() and part.stat().st_size >= size:
        if sha256(part) == digest:
            part.replace(path)
            remember(path, digest)
            return
        part.unlink()
    offset = part.stat().st_size if size and part.exists() else 0
    headers = {"Range": f"bytes={offset}-"} if offset else {}
    if report:
        report(f"Downloading {path.name}")
    print(f"Downloading {path.name}", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=120) as src:
        resume = src.status == 206
        if resume and not src.headers.get("Content-Range", "").startswith(f"bytes {offset}-"):
            raise RuntimeError("Unexpected server range. Retry the download.")
        with part.open("ab" if resume else "wb") as out:
            start = time.monotonic()
            initial = out.tell()
            total = size or int(src.headers.get("Content-Length", 0))
            for block in iter(lambda: src.read(4 << 20), b""):
                out.write(block)
                if report and total:
                    speed = (out.tell() - initial) / max(time.monotonic() - start, 0.001)
                    report(
                        f"Downloading {path.name}",
                        {"name": path.name, "done": out.tell(), "total": total, "speed": speed},
                    )
                if size and out.tell() % (512 << 20) < len(block):
                    print(f"  {out.tell() / size:.0%}", flush=True)
    if size and part.stat().st_size < size:
        raise RuntimeError(f"Incomplete download of {path}. Run installer again to resume.")
    if report:
        report(f"Verifying {path.name}")
    if sha256(part) != digest:
        part.unlink()
        raise RuntimeError(f"SHA-256 mismatch for {path}")
    part.replace(path)
    remember(path, digest)


def unpack(archive, dest):
    """Only copy the executable and sibling CUDA DLLs. Never extract archive paths."""
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as bundle:
            for entry in bundle.infolist():
                path = Path(entry.filename)
                if path.parent.name == "build" and (path.name == "tintero.exe" or path.suffix == ".dll"):
                    with bundle.open(entry) as src, (dest / path.name).open("wb") as out:
                        shutil.copyfileobj(src, out)
        return dest / "tintero.exe"
    with tarfile.open(archive, "r:gz") as bundle:
        for entry in bundle:
            if entry.isfile() and Path(entry.name) in (Path("build/tintero"), Path("build-ik2/tintero")):
                exe = dest / "tintero"
                with bundle.extractfile(entry) as src, exe.open("wb") as out:
                    shutil.copyfileobj(src, out)
                exe.chmod(0o755)
                return exe
    raise RuntimeError("Missing release executable")


def prebuilt(asset, home, report=None):
    filename = f"tintero-v{RELEASE}-{asset}"
    archive = home / filename
    fetch(
        archive,
        f"https://github.com/GodGMN/tintero/releases/download/v{RELEASE}/{filename}",
        None,
        ENGINES[asset],
        report,
    )
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        exe = unpack(archive, Path(tmp))
        if not exe.is_file():
            raise RuntimeError("Missing release executable")
        dest = home / ("bin-" + filename)
        dest.mkdir(exist_ok=True)
        for file in exe.parent.iterdir():
            os.replace(file, dest / file.name)
        return dest / exe.name
