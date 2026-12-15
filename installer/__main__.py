"""Native installer entry point. Run from the repository root."""

import sys

if sys.version_info < (3, 10):  # noqa: UP036
    sys.exit("Install Python 3.10+ with venv and retry.")

import argparse
import http.client
import json
import os
import subprocess
import tarfile
import zipfile
from pathlib import Path

from .planner import GIB, PROFILES, ROOT, inventory, plan
from .setup import CONFIG, PYTHON, cmake_commands, install, launch


def arguments(argv):
    parser = argparse.ArgumentParser(description="Install Tintero or inspect hardware without downloads.")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--web", action="store_true", help="open the local graphical installer")
    action.add_argument("--check", action="store_true", help="check compatibility only")
    action.add_argument("--list-profiles", action="store_true", help="show profile requirements")
    action.add_argument("--dry-run", action="store_true", help="show installation plan without changes")
    action.add_argument("--start", action="store_true", help="launch saved configuration")
    action.add_argument("--auto", action="store_true", help="accept the plan and download without prompting")
    parser.add_argument("--json", action="store_true", help="machine-readable diagnostics (implies --check)")
    parser.add_argument("--model", choices=["inkling", "qwen4"])
    parser.add_argument("--profile", default="auto", choices=["auto", *PROFILES])
    parser.add_argument("--models-dir", type=Path, help="directory for model downloads and reuse")
    parser.add_argument("--gpu", type=int, help="device index from --check")
    parser.add_argument("--build", action="store_true", help="force a native source build")
    parser.add_argument("--no-model", action="store_true", help="stop after checking the engine")
    parser.add_argument("--no-start", action="store_true", help="stop the temporary server after inference")
    parser.add_argument("--port", type=int, default=8085)
    opts = parser.parse_args(argv)
    if not 1 <= opts.port <= 65535:
        parser.error("port must be 1..65535")
    if opts.json and (opts.auto or opts.start or opts.web):
        parser.error("--json is only for diagnostics")
    if opts.start and (
        opts.no_start
        or opts.no_model
        or opts.model
        or opts.models_dir
        or opts.build
        or opts.gpu is not None
        or opts.profile != "auto"
    ):
        parser.error("--start uses the saved configuration. Only --port may be changed.")
    return opts


def report(result, opts):
    if opts.json:
        print(json.dumps(result, indent=2))
        return
    hw = result["hardware"]
    print(f"Tintero | {hw['system']} {hw['machine']} | {hw['cpu']}")
    print(f"RAM {hw['available']} / {hw['ram']} GiB available | Disk {hw['disk'] / GIB:.1f} GiB free")
    for g in hw["gpus"]:
        print(
            f"GPU {g['index']} | {g['name']} | {g['arch'] or 'unknown'} | "
            f"VRAM {g['vram_free_mib']} / {g['vram_total_mib']} MiB available"
        )
    if hw["driver"]:
        print("NVIDIA driver", hw["driver"])
    if opts.list_profiles or opts.check or (result["errors"] and "profile" not in result):
        for name, reasons in result["profiles"].items():
            print(f"  {name:24} {', '.join(reasons) or 'fits memory and architecture'}")
    if "profile" in result:
        print("Model directory", result["models_dir"])
        print(f"GPU {result['gpu']} | {result['profile']} | {result['context']} tokens")
        print(
            f"Model download {result['download_bytes'] / GIB:.2f} GiB | "
            f"Engine {result.get('asset') or 'source build'}"
        )
        if opts.dry_run and result["arch"] and not result.get("asset"):
            for cmd in cmake_commands(result):
                print(subprocess.list2cmdline(cmd))
    for warning in result["warnings"]:
        print("Warning:", warning)
    for reason in result["errors"]:
        print("Blocked:", reason)


def main(argv=None):
    opts = arguments(argv)
    if opts.models_dir:
        opts.models_dir = opts.models_dir.expanduser().resolve()
    os.chdir(ROOT)
    if opts.web:
        from .web import serve

        return serve(opts)
    if opts.start:
        if not CONFIG.exists() or not PYTHON.exists():
            raise RuntimeError("No verified installation yet. Run the installer first.")
        return launch(CONFIG, opts.port, True)
    hw = inventory()
    inspect = opts.check or opts.json or opts.list_profiles or opts.dry_run
    while True:
        result = plan(hw, opts)
        report(result, opts)
        if inspect or result["errors"]:
            return 2 if result["errors"] else 0
        if opts.auto:
            break
        if not sys.stdin.isatty():
            raise RuntimeError("Use --auto to accept the download in non-interactive mode.")
        choice = input("Install [y], select profile [p], build from source [b], quit [Enter]? ").lower().strip()
        if choice == "y":
            break
        if choice == "b":
            opts.build = True
        elif choice == "p":
            choices = [name for name, reasons in result["profiles"].items() if not reasons]
            for i, name in enumerate(choices, 1):
                print(i, name)
            selected = input("Profile number: ").strip()
            if selected in map(str, range(1, len(choices) + 1)):
                opts.profile, opts.model = choices[int(selected) - 1], None
        else:
            return 0
    return install(result, opts)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except (
        OSError,
        RuntimeError,
        ValueError,
        subprocess.SubprocessError,
        http.client.HTTPException,
        tarfile.TarError,
        zipfile.BadZipFile,
        EOFError,
    ) as exc:
        sys.exit(f"Tintero installer: {exc}")
