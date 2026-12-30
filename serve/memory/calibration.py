"""Local, short-lived calibration for the Mini adapter. Never run a probe during serving."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import stat
import subprocess
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from statistics import median

from .hip_facts import Card, Snapshot, inventory
from .mini import MIB, Bandwidth
from .policy import count
from .replay import decode_json

# Reference Inkling-2-Mini IQ4_NL from tools/gpu_smoke.sh.
MODEL_BYTES = 17627940768
MODEL_SHA = "cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4"
VALID_NS = 86400 * 10**9
RUNTIME = Path("/opt/rocm/lib/libamdhip64.so")


class Unavailable(ValueError):
    """Only these constant reason codes may be logged by the launcher."""


def check(ok, reason: str) -> None:
    if not ok:
        raise Unavailable(reason)


def _stat(s: os.stat_result) -> list[int]:
    check(stat.S_ISREG(s.st_mode), "not_regular")
    return [s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns]


def _artifact(path: Path) -> dict:
    with path.open("rb") as f:
        stamp = _stat(os.fstat(f.fileno()))
        digest = hashlib.sha256()
        while data := f.read(4 * MIB):
            digest.update(data)
        check(stamp == _stat(os.fstat(f.fileno())) == _stat(path.stat()), "file_changed")
    return {"stamp": stamp, "sha256": digest.hexdigest()}


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _platform(snapshot: Snapshot, card: Card, env: dict) -> str:
    """Bind the physical route, not volatile capacity or DRM enumeration order."""
    boot = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    return _digest([boot, env["ROCR_VISIBLE_DEVICES"], snapshot.system, snapshot.cpu,
                    snapshot.threads, snapshot.ram_total, card.device, card.driver, card.pci,
                    card.arch, card.total, card.power_limit_uw,
                    [asdict(replace(hop, mt_s=None)) for hop in card.path]])


def _state(card):
    return [[p.pci, p.mt_s, p.width] for p in card.path]


def _valid_link(hop) -> bool:
    return (all(type(v) is int and v > 0 for v in (hop.width, hop.max_width, hop.mt_s, hop.max_mt_s))
            and hop.width <= hop.max_width and hop.mt_s <= hop.max_mt_s)


def route(card: Card, link: dict, idle: list, *, ready: bool) -> None:
    # Accept only the observed pre-probe state or the measured route. By
    # READY the whole path must match all twelve round trips under DMA.
    active = link.get("active")
    check(isinstance(active, list) and isinstance(idle, list)
          and 0 < len(card.path) == len(active) == len(idle), "route_changed")
    for hop, initial, loaded in zip(card.path, idle, active):
        for port in (initial, loaded):
            check(isinstance(port, list) and len(port) == 3 and type(port[1]) is int
                  and type(port[2]) is int, "route_changed")
        check(_valid_link(hop) and initial[0] == loaded[0] == hop.pci and initial[2] == loaded[2] == hop.width
              and 0 < initial[1] <= loaded[1] <= hop.max_mt_s
              and loaded[1] in (16000, 32000, 64000), "route_changed")
    state = _state(card)
    check(state == active or (not ready and state == idle), "link_changed")


def visible_card(snapshot: Snapshot, env: dict) -> Card:
    check(snapshot.system.startswith("Linux ") and snapshot.system.endswith(" x86_64"), "platform")
    check(not any(k in env for k in ("HIP_VISIBLE_DEVICES", "GPU_DEVICE_ORDINAL", "CUDA_VISIBLE_DEVICES",
                                      "LD_PRELOAD", "LD_AUDIT", "HSA_OVERRIDE_GFX_VERSION")),
          "device_override")
    check(not env.get("LD_LIBRARY_PATH"), "runtime_override")
    visible = env.get("ROCR_VISIBLE_DEVICES", "")
    check(re.fullmatch("GPU-[0-9a-f]{16}", visible), "device_visibility")
    matches = []
    for card in snapshot.cards:
        if (card.driver, card.arch, card.device) != ("amdgpu", "gfx1201", "1002:7551"):
            continue
        uuid = (Path("/sys/bus/pci/devices") / card.pci / "unique_id").read_text().strip()
        if visible == "GPU-" + uuid:
            matches.append(card)
    check(len(matches) == 1, "unsupported_gpu")
    card = matches[0]
    check(card.path and all(_valid_link(p) for p in card.path),
          "incomplete_pcie")
    check(card.power_limit_uw and card.available is not None, "sensor")
    return card


def bandwidth(values: dict, card: Card) -> Bandwidth:
    check(isinstance(values, dict) and set(values) == {
        "version", "pci", "arch", "runtime", "bytes", "h2d_ns", "d2h_ns", "active"
    }, "link_schema")
    count(values["version"], 2, 2)
    check(isinstance(values["pci"], str) and values["pci"].lower() == card.pci
          and isinstance(values["arch"], str) and values["arch"].split(":")[0] == card.arch, "wrong_link")
    count(values["runtime"], 1)
    size = 64 * MIB
    count(values["bytes"], size, size)

    def rate(durations):
        check(isinstance(durations, list) and len(durations) == 12, "link_samples")
        ns = sorted(count(t, 1, 10**10) for t in durations)
        typical = median(ns)
        # Allow one slow transfer in twelve. The estimate uses the median.
        check(ns[-2] <= 1.5 * typical, "unstable_link")
        return int(size * 1000 / typical)

    return Bandwidth(rate(values["h2d_ns"]), rate(values["d2h_ns"]))


def calibrate(engine: Path, model: Path, probe: Path) -> dict:
    env = os.environ
    check(model.stat().st_size == MODEL_BYTES, "unknown_model")
    check(os.access(engine, os.X_OK) and os.access(probe, os.X_OK), "not_executable")
    runtime = _stat(RUNTIME.stat())
    source = _artifact(model)
    check(source["sha256"] == MODEL_SHA, "unknown_model")
    binary = _artifact(engine)
    instrument = _artifact(probe)
    before = inventory()
    card = visible_card(before, env)
    idle = _state(card)
    fingerprint = _platform(before, card, env)
    # Pass no server settings or credentials to the diagnostic process.
    child_env = {k: env[k] for k in ("PATH", "LD_LIBRARY_PATH", "ROCR_VISIBLE_DEVICES") if k in env}
    run = subprocess.run([str(probe.resolve()), "--measure"], env=child_env, capture_output=True,
                         check=True, timeout=60)
    values = decode_json(run.stdout)
    bandwidth(values, card)
    route(card, values, idle, ready=False)
    after = inventory()
    current = visible_card(after, env)
    check(fingerprint == _platform(after, current, env), "platform_changed")
    route(current, values, idle, ready=False)
    check(runtime == _stat(RUNTIME.stat()), "runtime_changed")
    for path, artifact in ((engine, binary), (model, source), (probe, instrument)):
        check(_stat(path.stat()) == artifact["stamp"], "file_changed")
    return {"version": 1, "platform": fingerprint, "measured_ns": after.sampled_ns,
            "runtime": runtime, "model": source, "engine": binary, "probe": instrument,
            "link": values, "idle": idle}


def private_file(path: Path, limit: int) -> bytes:
    """Read bounded, owner-only regular files. Do not follow a link or block on a FIFO."""
    check(path.is_absolute() and os.name == "posix", "private_path")
    with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as f:
        st = os.fstat(f.fileno())
        stamp = _stat(st)
        check(st.st_uid == os.geteuid() and st.st_nlink == 1 and not (st.st_mode & 0o077),
              "private_permissions")
        check(0 < st.st_size <= limit, "private_size")
        data = f.read(limit + 1)
        check(len(data) == st.st_size and _stat(os.fstat(f.fileno())) == stamp == _stat(path.lstat()),
              "file_changed")
    return data


def load_record(path: Path) -> dict:
    """Decode a private record. Only validate() can qualify it for a given installation."""
    try:
        record = decode_json(private_file(path, 16384))
    except Unavailable:
        raise
    except (OSError, ValueError, RecursionError):
        raise Unavailable("invalid_record") from None
    check(isinstance(record, dict), "invalid_record")
    return record


@dataclass(frozen=True)
class Calibrated:
    card: Card
    link: Bandwidth


def validate(record: dict, snapshot: Snapshot, env: dict, engine: Path, model: Path,
             *, ready: bool = False) -> Calibrated:
    try:
        return _validate(record, snapshot, env, engine, model, ready)
    except Unavailable:
        raise
    except (OSError, ValueError, TypeError, KeyError):
        raise Unavailable("invalid_record") from None


def _validate(record, snapshot, env, engine, model, ready):
    check(isinstance(record, dict) and set(record) == {
        "version", "platform", "measured_ns", "runtime", "model", "engine", "probe", "link", "idle"
    }, "invalid_record")
    for name in ("engine", "model", "probe"):
        artifact = record[name]
        check(isinstance(artifact, dict) and set(artifact) == {"stamp", "sha256"}
              and isinstance(artifact["sha256"], str)
              and re.fullmatch("[0-9a-f]{64}", artifact["sha256"]), "invalid_record")
    for stamp in (record["runtime"], *(record[k]["stamp"] for k in ("engine", "model", "probe"))):
        check(isinstance(stamp, list) and len(stamp) == 5 and all(type(n) is int for n in stamp),
              "invalid_record")
    count(record["version"], 1, 1)
    check(0 <= snapshot.sampled_ns - count(record["measured_ns"]) < VALID_NS, "calibration_expired")
    card = visible_card(snapshot, env)
    check(_platform(snapshot, card, env) == record["platform"], "platform_changed")
    check(_stat(RUNTIME.stat()) == record["runtime"], "runtime_changed")
    link = bandwidth(record["link"], card)
    route(card, record["link"], record["idle"], ready=ready)
    # Local, immutable installation: full hashes at calibration, metadata on every launch.
    # This avoids scanning 17 GB on every cold start. Keep the profile under operator control.
    for name, path in (("engine", engine), ("model", model)):
        check(_stat(path.stat()) == record[name]["stamp"], name + "_changed")
    check(record["model"]["sha256"] == MODEL_SHA and model.stat().st_size == MODEL_BYTES, "unknown_model")
    return Calibrated(card, link)


def verify_process(pid: int, record: dict) -> None:
    """Confirm the real executable and HIP library in the live worker."""
    try:
        _verify_process(pid, record)
    except Unavailable:
        raise
    except (OSError, ValueError, TypeError, KeyError):
        raise Unavailable("process_unavailable") from None


def _verify_process(pid: int, record: dict) -> None:
    process = Path("/proc") / str(count(pid, 1))
    check(_stat((process / "exe").stat()) == record["engine"]["stamp"], "executable_changed")
    runtime = RUNTIME.stat()
    check(_stat(runtime) == record["runtime"], "runtime_changed")
    expected = os.major(runtime.st_dev), os.minor(runtime.st_dev), runtime.st_ino
    loaded = set()
    with (process / "maps").open(encoding="utf-8", errors="replace") as maps:
        for line in maps:
            if "/libamdhip64.so" in line:
                _, _, _, dev, inode, _ = line.split(maxsplit=5)
                major, minor = dev.split(":")
                loaded.add((int(major, 16), int(minor, 16), int(inode)))
    check(loaded == {expected}, "runtime_changed")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("engine", "model", "probe", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args(argv)
    if os.name != "posix" or not args.output.is_absolute() or os.path.lexists(args.output):
        parser.error("choose an unused absolute output path on Linux")
    try:
        record = calibrate(args.engine, args.model, args.probe)
        with os.fdopen(os.open(args.output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "w") as out:
            json.dump(record, out, sort_keys=True, indent=2)
            out.write("\n")
    except Unavailable as exc:
        parser.error(str(exc))
    except (OSError, ValueError, TypeError, KeyError, RecursionError, subprocess.SubprocessError):
        parser.error("cannot qualify this installation or link")


if __name__ == "__main__":
    main()
