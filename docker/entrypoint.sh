#!/bin/sh
set -eu

if [ "${1:-}" = "doctor" ]; then
    shift
    exec python3 tintero.py doctor "$@"
fi

if [ "${1:-}" = "tune" ]; then
    shift
    exec python3 tintero.py tune "$@"
fi

for arg in "$@"; do
    case "$arg" in
        -h|--help) exec python3 serve/server.py --help ;;
    esac
done

config=${TINTERO_CONFIG:?set TINTERO_CONFIG to a preset JSON path}
config=$(python3 docker/prepare-config.py "$config" "$@")
exec python3 serve/server.py --engine tintero \
    --host "${TINTERO_HOST:-0.0.0.0}" --port "${TINTERO_PORT:-8080}" "$@" --config "$config"
