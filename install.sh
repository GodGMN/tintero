#!/bin/sh
cd "$(dirname "$0")" || exit 1
if ! command -v python3 >/dev/null; then
    echo "Install Python 3.10+ with venv and retry." >&2
    exit 1
fi
exec python3 -B -m installer "$@"
