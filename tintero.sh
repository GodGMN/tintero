#!/bin/sh
cd "$(dirname "$0")" || exit 1
if [ -x .venv/bin/python ]; then
    exec .venv/bin/python tintero.py "$@"
fi
exec python3 tintero.py "$@"
