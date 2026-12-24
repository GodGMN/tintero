"""Apply container overrides and prepare the tokenizer before the server starts."""
import argparse
import fcntl
import hashlib
import itertools
import json
import os
import re
import shutil
import struct
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from strata_tokenizer import Tokenizer, extract  # noqa: E402

INKLING_TOKENIZER = Path("ik2/tokenizer")
INSTANCE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")
VISION_EXES = {"cpu": "vision/tintero-vision-cpu", "hip": "vision/tintero-vision-hip"}
BACKENDS = ("cuda", "hip")
DEFAULT_MMPROJ = "models/mmproj-F16.gguf"
DEFAULT_VISION_CACHE_MIB = 1024
TRUE, FALSE = ("1", "true", "yes", "on"), ("0", "false", "no", "off")
INKLING_TEMPLATE = ROOT / "tools/ik2/chat_template.jinja"
EXPORT_FILES = ("tokenizer.json", "token_type.json")


def usable_tokenizer(path, required=()):
    try:
        files = (path / name for name in required)
        if any(not file.is_file() or file.stat().st_size == 0 for file in files):
            return False
        return bool(Tokenizer.from_dir(path).tokens)
    except (OSError, ValueError, AttributeError, IndexError, TypeError):
        return False


def remove_cache_path(path):
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def cached_tokenizer(model, template):
    model = model.resolve(strict=True)
    if not model.is_file():
        raise ValueError(f"expected a GGUF file at {model}")
    stat = model.stat()
    identity = (str(model), stat.st_ino, stat.st_size, stat.st_mtime_ns)
    key = hashlib.sha256(repr(identity).encode())
    key.update((ROOT / "tools/strata_tokenizer.py").read_bytes())
    if template:
        key.update(template.read_bytes())
    key = key.hexdigest()

    cache = Path(os.getenv("TINTERO_TOKENIZER_CACHE") or ROOT / ".cache/tokenizers").resolve()
    cache.mkdir(parents=True, exist_ok=True)
    target = cache / key
    staged = cache / f".{key}.tmp"
    required = EXPORT_FILES + (("chat_template.jinja",) if template else ())
    with (cache / f"{key}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        remove_cache_path(staged)
        if usable_tokenizer(target / "tokenizer", required):
            print(f"[tintero] using cached tokenizer for {model.name}", file=sys.stderr)
            return target / "tokenizer"

        print(f"[tintero] exporting tokenizer from {model.name}", file=sys.stderr)
        try:
            extract(model, staged, chat_template=template)
            if not usable_tokenizer(staged / "tokenizer", required):
                raise ValueError(f"tokenizer export is incomplete for {model}")
            remove_cache_path(target)
            staged.rename(target)
        finally:
            remove_cache_path(staged)
    return target / "tokenizer"


def flag(environ, name):
    """True or False when `name` is set to a boolean word, None when it is unset or empty."""
    value = (environ.get(name) or "").strip().lower()
    if not value:
        return None
    if value not in TRUE + FALSE:
        raise ValueError(f"{name} must be one of {', '.join(TRUE + FALSE)}, not {value!r}")
    return value in TRUE


def positive(environ, name, kind=int, minimum=1):
    value = (environ.get(name) or "").strip()
    if not value:
        return None
    try:
        number = kind(value)
    except ValueError:
        number = None
    if number is None or number != number or number < minimum:
        raise ValueError(f"{name} must be a number >= {minimum}, not {value!r}")
    return number


def private_directory(environ, name, instance):
    """The directory `name` points at, below the instance's own subdirectory when TINTERO_INSTANCE is set, created
    private (0700) because the engine and the vision cache refuse anything else."""
    base = (environ.get(name) or "").strip()
    if not base:
        return None
    path = Path(base)
    if not path.is_absolute():
        raise ValueError(f"{name} must be an absolute path, not {base!r}")
    path = Path(os.path.normpath(path / instance if instance else path))
    path.mkdir(mode=0o700, parents=True, exist_ok=True)
    path.chmod(0o700)
    return path


def apply_service(cfg, environ=os.environ):
    """Per-container settings of a multi-instance deployment. Returns True when the config changed.

    TINTERO_INSTANCE gives each container its own subdirectory below the shared state directories, so containers can
    mount one volume without taking each other's prefix-cache lock or vision projections."""
    instance = (environ.get("TINTERO_INSTANCE") or "").strip()
    if instance and not INSTANCE_NAME.fullmatch(instance):
        raise ValueError(f"TINTERO_INSTANCE must match {INSTANCE_NAME.pattern}, not {instance!r}")
    changed = False
    env = dict(cfg.get("env") or {})

    backend = (environ.get("TINTERO_BACKEND") or "").strip().lower()
    if backend and cfg.get("backend") != backend:    # (a CUDA-named Qwen4 preset in the HIP image reads the card from sysfs)
        if backend not in BACKENDS:
            raise ValueError(f"TINTERO_BACKEND must be one of {', '.join(BACKENDS)}, not {backend!r}")
        cfg["backend"], changed = backend, True

    state = {name: private_directory(environ, name, instance)
             for name in ("TINTERO_PREFIX_PERSIST_DIR", "TINTERO_SLOT_DISK_DIR", "TINTERO_VISION_CACHE_DIR")}
    set_dirs = {name: path for name, path in state.items() if path}
    for (a, one), (b, other) in itertools.combinations(set_dirs.items(), 2):
        if one == other or one in other.parents or other in one.parents:
            raise ValueError(f"{a} and {b} must be separate directories, got {one} and {other}")
    if "TINTERO_PREFIX_PERSIST_DIR" in set_dirs:
        mib = positive(environ, "TINTERO_PREFIX_PERSIST_MIB")
        if mib is None:
            raise ValueError("TINTERO_PREFIX_PERSIST_DIR needs TINTERO_PREFIX_PERSIST_MIB (the budget in MiB)")
        env["TINTERO_PREFIX_PERSIST_MIB"] = str(mib)
    for name in ("TINTERO_PREFIX_PERSIST_DIR", "TINTERO_SLOT_DISK_DIR"):
        if name in set_dirs:
            env[name] = str(set_dirs[name])
    if env != (cfg.get("env") or {}):
        cfg["env"], changed = env, True

    mode = (environ.get("TINTERO_VISION") or "").strip().lower()
    if mode not in ("", "off", *VISION_EXES):
        raise ValueError(f"TINTERO_VISION must be off, cpu or hip, not {mode!r}")
    if mode == "off":
        changed |= cfg.pop("vision", None) is not None
    elif mode:
        args = cfg.get("args") or []
        if "--model" not in args[:-1]:
            raise ValueError("TINTERO_VISION needs a preset with a --model argument")
        vision = dict(cfg.get("vision") or {})
        vision.setdefault("model", args[args.index("--model") + 1])
        vision["mmproj"] = environ.get("TINTERO_MMPROJ") or vision.get("mmproj") or DEFAULT_MMPROJ
        vision.setdefault("threads", positive(environ, "TINTERO_VISION_THREADS") or 4)
        vision.setdefault("max_tokens", 1024)
        vision.setdefault("resident", True)
        vision["exe"] = environ.get("TINTERO_VISION_EXE") or VISION_EXES[mode]
        vision["gpu"] = mode == "hip"
        cfg["vision"], changed = vision, True
    cache = state["TINTERO_VISION_CACHE_DIR"]
    if cache:
        if not cfg.get("vision"):
            raise ValueError("TINTERO_VISION_CACHE_DIR needs an image encoder: set TINTERO_VISION=cpu or hip")
        mib = positive(environ, "TINTERO_VISION_CACHE_MIB") or DEFAULT_VISION_CACHE_MIB
        cfg["vision"] = {**cfg["vision"], "cache": {"directory": str(cache), "max_bytes": mib << 20}}
        changed = True

    start_unloaded = flag(environ, "TINTERO_START_UNLOADED")
    if start_unloaded is not None:
        cfg["start_unloaded"], changed = start_unloaded, True
    idle = positive(environ, "TINTERO_IDLE_UNLOAD_S", float, 0.0)
    if idle is not None:
        cfg["idle_unload_s"], changed = idle, True
    return changed


def prepare(config, export=True, tokenizer_path=None, environ=os.environ):
    cfg = json.loads(config.read_text(encoding="utf-8-sig"))
    env = cfg.get("env") or {}
    overrides = {k: environ[k] for k in env if k.startswith("IK2_") and k in environ}
    model = environ.get("TINTERO_MODEL")
    args = cfg.get("args") or []
    model_index = args.index("--model") + 1 if "--model" in args[:-1] else None
    if model:
        if model_index is None:
            raise ValueError("TINTERO_MODEL requires a preset with a --model argument")
        args[model_index] = model
        if cfg.get("vision"):
            cfg["vision"]["model"] = model
    if overrides:
        cfg["env"] = {**env, **overrides}
    service = apply_service(cfg, environ)

    tokenizer = None
    if export and cfg.get("tokenizer_from_model") is not True:
        tokenizer = resolve_tokenizer(cfg, config, args, model_index, tokenizer_path)
    if tokenizer is not None:
        cfg["tokenizer"] = str(tokenizer)

    if not (model or overrides or tokenizer or service):
        return config
    effective = Path(tempfile.mkdtemp(prefix="tintero-")) / config.name
    effective.write_text(json.dumps(cfg), encoding="utf-8")
    return effective


def resolve_tokenizer(cfg, config, args, model_index, tokenizer_path):
    configured = Path(cfg.get("tokenizer") or tokenizer_path or "pack/full/tokenizer")
    inkling = configured.resolve() == INKLING_TOKENIZER.resolve()
    required = EXPORT_FILES + ("chat_template.jinja",) if inkling else ()
    if usable_tokenizer(configured, required):
        print(f"[tintero] using configured tokenizer at {configured}", file=sys.stderr)
        return None
    if model_index is None:
        raise ValueError(f"tokenizer at {configured} is missing or incomplete; set a valid tokenizer in {config}")
    gguf = Path(cfg.get("cwd") or ".") / args[model_index]
    if configured.exists():
        print(f"[tintero] keeping incomplete tokenizer at {configured} and using the cache", file=sys.stderr)
    return cached_tokenizer(gguf, INKLING_TEMPLATE if inkling else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--config", type=Path, default=Path(sys.argv[1]))
    parser.add_argument("--engine", default="tintero")
    parser.add_argument("--tokenizer", type=Path)
    options, _ = parser.parse_known_args(sys.argv[2:])
    try:
        print(prepare(options.config, export=options.engine != "mock", tokenizer_path=options.tokenizer))
    except (OSError, ValueError, KeyError, struct.error) as exc:
        sys.exit(f"[tintero] could not prepare startup: {exc}")
