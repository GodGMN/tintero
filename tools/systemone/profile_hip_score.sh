#!/usr/bin/env bash
# SO-M06b: ready-to-run R9700 profiling session for the HIP SCORE fixed cost.
#
# - takes flock /tmp/tintero-r9700.lock (refuses if held)
# - refuses if the R9700 is occupied (rocm-smi --showpids / KFD), never touches systemd
# - Q8_0 only; short (~65-token) and long (~1024-token) teacher states, 1q and 8q,
#   snapshot on and off
# - phase 1: TINTERO_SCORE_PROFILE=1 host phase timings (stderr SPROF lines)
# - phase 2: rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --marker-trace --stats
# - phase 3: parser attributes time to kernels, copies, syncs and host gaps
#
# Expected duration: ~2-4 min on an exclusive R9700 (4 engine loads, ~9 s SCORE work
# per mode plus the 16-request traces).  Never starts/stops/restarts any systemd unit.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

require_env() {
    local name="$1"
    if [[ -z "${!name:-}" ]]; then
        echo "refusing: $name is required (no default)" >&2
        exit 2
    fi
}
require_env M06_PROFILE_OUT
require_env M06_MODEL
require_env M06_MODEL_DIR

HIP_DEVICE="${TINTERO_HIP_DEVICE:-${ROCR_VISIBLE_DEVICES:-}}"
if [[ -z "$HIP_DEVICE" ]]; then
    echo "refusing: set TINTERO_HIP_DEVICE or ROCR_VISIBLE_DEVICES to select the HIP device (never guessed)" >&2
    exit 2
fi

OUT="$M06_PROFILE_OUT"
ENGINE="${M06_HIP_ENGINE:-$ROOT/build-hip/tintero}"
MODEL="$M06_MODEL"
MODEL_DIR="$M06_MODEL_DIR"
PY="${M06_PY:-python3}"
if [[ "$PY" != */* ]]; then
    PY="$(command -v "$PY" || true)"
    [[ -n "$PY" ]] || { echo "refusing: python interpreter not found (set M06_PY)" >&2; exit 2; }
fi
ROCPROF="${ROCPROF_BIN:-/opt/rocm/bin/rocprofv3}"
REPEATS="${M06_REPEATS:-3}"
WARMUP="${M06_WARMUP:-1}"
LOCK="/tmp/tintero-r9700.lock"
export ROCR_VISIBLE_DEVICES="$HIP_DEVICE"
export TINTERO_QWEN4_MTP=0

for path in "$ENGINE" "$MODEL" "$PY" "$ROCPROF"; do
    if [[ ! -e "$path" ]]; then
        echo "refusing: missing $path" >&2
        exit 2
    fi
done
mkdir -p "$OUT/logs"

# Hold the R9700 lock for the entire session; refuse rather than wait.
exec 9>"$LOCK"
if ! flock -n 9; then
    echo "refusing: $LOCK is held by another process" >&2
    exit 3
fi

check_r9700_idle() {
    "$PY" - "$ROOT" "$OUT/logs/occupancy-check.log" <<'PY'
import sys
from pathlib import Path
root = Path(sys.argv[1])
sys.path[:0] = [str(root), str(root / "tools"), str(root / "tools" / "systemone")]
from m04_run import check_r9700_idle
check_r9700_idle(Path(sys.argv[2]))
PY
}

check_r9700_idle

echo "[profile] out=$OUT"
echo "[profile] engine=$ENGINE sha256=$(sha256sum "$ENGINE" | awk '{print $1}')"
echo "[profile] repo=$(git -C "$ROOT" rev-parse HEAD) branch=$(git -C "$ROOT" rev-parse --abbrev-ref HEAD)"

# --- Phase 1: TINTERO_SCORE_PROFILE=1 host phase timings (no trace overhead) ---
for mode in on off; do
    dir="$OUT/sprof-$mode"
    mkdir -p "$dir"
    check_r9700_idle
    echo "[profile] sprof snapshot=$mode ..."
    env TINTERO_SCORE_PROFILE=1 TINTERO_QWEN4_MTP=0 \
        "$PY" "$ROOT/tools/systemone/score_profile_driver.py" \
        --mode run --snapshot "$mode" \
        --engine "$ENGINE" --model "$MODEL" --model-dir "$MODEL_DIR" \
        --max-context 4096 \
        --scenarios short_state_1q,short_state_8q,long_state_1q,long_state_8q \
        --short-tokens 64 --long-tokens 1024 \
        --warmup "$WARMUP" --repeats "$REPEATS" \
        --out-log "$dir/engine.log" --manifest "$dir/manifest.json" \
        > "$dir/driver.log" 2>&1
done

# --- Phase 2: rocprofv3 trace session (also enables SPROF for correlation) ---
# Drive stdin interactively over a pipe: the non-batch engine treats QUIT/EOF
# on stdin as a shutdown that discards queued lines (ik2_metal::serve), so a
# redirected request file would only run the in-flight request.
for mode in on off; do
    dir="$OUT/rocprof-$mode"
    rm -rf "$dir/rocprof"
    mkdir -p "$dir/rocprof"
    check_r9700_idle
    echo "[profile] rocprofv3 snapshot=$mode ..."
    env TINTERO_SCORE_PROFILE=1 TINTERO_QWEN4_MTP=0 \
        "$PY" "$ROOT/tools/systemone/score_profile_driver.py" \
        --mode trace --snapshot "$mode" \
        --rocprof "$ROCPROF" --rocprof-dir "$dir/rocprof" \
        --engine "$ENGINE" --model "$MODEL" --model-dir "$MODEL_DIR" \
        --max-context 4096 \
        --scenarios short_state_1q,short_state_8q,long_state_1q,long_state_8q \
        --short-tokens 64 --long-tokens 1024 \
        --warmup "$WARMUP" --repeats "$REPEATS" \
        --out-log "$dir/engine.log" --manifest "$dir/manifest.json" \
        > "$dir/driver.log" 2>&1
done

# --- Phase 3: parser ---
echo "[profile] parsing ..."
"$PY" "$ROOT/tools/systemone/parse_hip_score_profile.py" \
    --out-dir "$OUT" --out-json "$OUT/profile.json" --out-md "$OUT/profile.md" \
    > "$OUT/parse.log" 2>&1
echo "[profile] wrote $OUT/profile.md and $OUT/profile.json"
