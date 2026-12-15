#!/usr/bin/env bash
# First-run checks of the native Qwen4 engine on an AMD GPU (HIP build, RDNA 3 gfx1100).
#
#   tools/qwen4_hip_testkit.sh [--build] [--model FIRST-SHARD.gguf] [--mtp mtp-Qwen4-35B-A3B-Q8_0.gguf]
#                              [--build-dir build-hip] [--out DIR] [--quick] [--no-long]
#
# Runs every step even when an earlier one fails, writes each step's output to its own log, and packs the
# logs into DIR.tar.gz. A step that fails on the real model is retried with the fallbacks of docs/qwen4/HIP.md
# (no decode graph, no elastic VMM, FP16 MoE, FP32 kernels) to show which part breaks.
#
#   step 1  unit tests (MMA emulation, RDNA 3 WMMA parity, top-20, head proxy, IQ decoding, top-k, elastic VMM, gfx1201 projections, mixer, recurrent and MoE kernels)
#   step 2  tools/qwen4_gpu_parity.py on a synthetic model (no download)
#   step 3  tools/qwen4_native_check.py on the real Q4_K_M GGUF (with --model)
#   step 4  prompt reading (4K and 16K tokens) and decode, KV f16 and q8, with and without the MTP head
#   step 5  long context, KV q8: 60K, 120K and 250K-token prompts, with and without the MTP head (--no-long skips it)
set -u

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
build_dir="$root/build-hip"
model=""
mtp=""
do_build=0
quick=0
long=1
out="$root/qwen4-hip-results-$(date +%Y%m%d-%H%M%S)"
arch="${QWEN4_HIP_ARCH:-gfx1100}"

while [ $# -gt 0 ]; do
    case "$1" in
        --build) do_build=1 ;;
        --model) model=$2; shift ;;
        --mtp) mtp=$2; shift ;;
        --build-dir) build_dir=$2; shift ;;
        --out) out=$2; shift ;;
        --quick) quick=1 ;;
        --no-long) long=0 ;;
        -h|--help) sed -n '2,15p' "$0"; exit 0 ;;
        *) echo "unknown argument: $1" >&2; exit 2 ;;
    esac
    shift
done

mkdir -p "$out"
summary="$out/summary.txt"
: > "$summary"
failures=0
engine="$build_dir/tintero"
python=${PYTHON:-python3}

note() { echo "$*" | tee -a "$summary"; }

# run NAME TIMEOUT_SECONDS COMMAND...: log to $out/NAME.log, record PASS/FAIL/SKIP, never stop the script.
run() {
    local name=$1 limit=$2
    shift 2
    local log="$out/$name.log"
    echo "== $name: $*" | tee -a "$summary"
    { echo "# $(date -Is)"; echo "# $*"; env | grep -E '^(TINTERO_|HIP_|AMD_|HSA_|ROC)' | sort; echo; } > "$log"
    local start=$SECONDS
    timeout --kill-after=30 "$limit" "$@" >> "$log" 2>&1
    local rc=$?
    local took=$((SECONDS - start))
    if [ $rc -eq 0 ]; then
        note "   PASS ($took s)"
    elif [ $rc -eq 77 ]; then
        note "   SKIP ($took s)"
    else
        [ $rc -eq 124 ] && note "   TIMEOUT after $limit s"
        note "   FAIL rc=$rc ($took s); last lines:"
        tail -n 6 "$log" | sed 's/^/     | /' | tee -a "$summary"
        failures=$((failures + 1))
    fi
    return $rc
}

# The engine's speed lines, if any, into the summary.
speeds() {
    grep -hE '^(prompt|decode|draft):' "$out/$1.log" 2>/dev/null | sed 's/^/     /' | tee -a "$summary"
}

# ---------------------------------------------------------------- system
{
    echo "date: $(date -Is)"
    echo "repo: $(git -C "$root" rev-parse --short HEAD 2>/dev/null) $(git -C "$root" status --porcelain 2>/dev/null | wc -l) modified"
    uname -a
    grep -m1 'model name' /proc/cpuinfo
    free -m
    df -h "$root" ${model:+"$(dirname "$model")"}
    echo
    command -v hipconfig >/dev/null && hipconfig --version
    cat /opt/rocm/.info/version 2>/dev/null
    command -v rocminfo >/dev/null && rocminfo | grep -E 'Marketing Name|Name: +gfx|Wavefront|Compute Unit' | head -12
    command -v rocm-smi >/dev/null && rocm-smi --showproductname --showmeminfo vram --showuse 2>&1
    command -v amd-smi >/dev/null && amd-smi static --asic --vram 2>&1 | head -40
} > "$out/system.log" 2>&1
note "results: $out"
note "system: $(grep -m1 'Marketing Name' "$out/system.log" | sed 's/.*: *//') / $(awk '/^Mem:/{print $2" MiB RAM"}' "$out/system.log")"

# ---------------------------------------------------------------- build
unit_tests=(
    qwen4_mma_emulation_test qwen4_top20_test qwen4_head_proxy_test qwen4_iq_lowbit_test
    qwen4_elastic_vmm_test qwen4_qsa_topk_test qwen4_mma_wmma_parity_test qwen4_dense_wmma_parity_test
    qwen4_router_fp32_test qwen4_prefill_fp16_test qwen4_mixer_test qwen4_recurrent_test qwen4_moe_down_test
)
if [ $do_build -eq 1 ] || [ ! -x "$engine" ]; then
    rocm=${ROCM_PATH:-/opt/rocm}
    run build-configure 600 cmake -S "$root" -B "$build_dir" -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_PREFIX_PATH="$rocm" \
        -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" -DCMAKE_HIP_ARCHITECTURES="$arch" -DGPU_TARGETS="$arch"
    run build 5400 cmake --build "$build_dir" -j"$(nproc)" --target tintero "${unit_tests[@]}"
fi
if [ ! -x "$engine" ]; then
    note "no engine at $engine; stopping"
    tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
    exit 1
fi

# ---------------------------------------------------------------- step 1: unit tests
for test in "${unit_tests[@]}"; do
    if [ -x "$build_dir/$test" ]; then
        run "1-$test" 300 "$build_dir/$test"
    else
        note "== 1-$test: not built (cmake --build $build_dir --target $test)"
    fi
done

# ---------------------------------------------------------------- step 2: synthetic parity
if "$python" -c 'import numpy' 2>/dev/null; then
    # The parity script sets the graph, FP32 and elastic switches per case; a failing case names its setting.
    # These two switches it leaves alone, so a failure repeats with each to narrow it down.
    if ! run 2-gpu-parity 3600 "$python" "$root/tools/qwen4_gpu_parity.py" "$engine"; then
        TINTERO_QWEN4_MOE_FP16=1 run 2-gpu-parity-moe-fp16 3600 "$python" "$root/tools/qwen4_gpu_parity.py" "$engine"
        TINTERO_QWEN4_NO_WY=1 run 2-gpu-parity-no-wy 3600 "$python" "$root/tools/qwen4_gpu_parity.py" "$engine"
        TINTERO_QWEN4_DENSE_WMMA=0 run 2-gpu-parity-no-dense-wmma 3600 "$python" "$root/tools/qwen4_gpu_parity.py" "$engine"
    fi
else
    note "== 2-gpu-parity: SKIP, $python has no numpy (python3 -m venv .venv && .venv/bin/pip install numpy; PYTHON=.venv/bin/python)"
    failures=$((failures + 1))
fi

# ---------------------------------------------------------------- steps 3-4: real model
if [ -z "$model" ] || [ ! -f "$model" ]; then
    note "== steps 3-4 skipped: pass --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf (the first shard of a split GGUF)"
    [ -n "$model" ] && failures=$((failures + 1)) && note "   no file at $model"
else
    note "page cache before loading: $(free -m | awk '/^Mem:/{print "available "$7" MiB"}')"
    reference_bytes=$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["model_bytes"])' \
        "$root/tests/qwen4_native_greedy.json")
    check() { "$python" "$root/tools/qwen4_native_check.py" --engine "$engine" --model "$model" "$@"; }
    if [ "$(stat -c %s "$model")" = "$reference_bytes" ]; then
        if ! run 3-native-check 3600 check; then
            # Which fallback fixes it, one at a time, on the code prompt.
            TINTERO_QWEN4_NO_GRAPH=1 run 3-native-check-no-graph 1800 check --case code
            TINTERO_QWEN4_ELASTIC=0 run 3-native-check-no-elastic 1800 check --case code
            TINTERO_QWEN4_MOE_FP16=1 run 3-native-check-moe-fp16 1800 check --case code
            TINTERO_QWEN4_NO_WY=1 run 3-native-check-no-wy 1800 check --case code
            TINTERO_QWEN4_DENSE_WMMA=0 run 3-native-check-no-dense-wmma 1800 check --case code
            TINTERO_QWEN4_FP32=1 run 3-native-check-fp32 1800 check --case code
        fi
    else
        # The reference tokens belong to ggml-org's single-file Q4_K_M; any other GGUF only shows it runs
        # (prompt: the "code" case, "def add(a, b):\n    return").
        note "== 3-native-check: SKIP, $(basename "$model") is not the $reference_bytes-byte reference GGUF"
        run 3-smoke 1800 "$engine" --model "$model" --tokens 727,884,2784,11,292,1590,198,262,460 \
            --gen 64 --ctx 4096
        TINTERO_QWEN4_FP32=1 run 3-smoke-fp32 1800 "$engine" --model "$model" \
            --tokens 727,884,2784,11,292,1590,198,262,460 --gen 64 --ctx 4096
        grep -h '^generated:' "$out/3-smoke.log" "$out/3-smoke-fp32.log" 2>/dev/null | sed 's/^/     /' | tee -a "$summary"
    fi

    # Prompts: deterministic token IDs (not text), the same on every machine, so runs compare with each other.
    for n in 4096 16384 60000 120000 250000; do
        "$python" - "$n" > "$out/prompt-$n.txt" <<'EOF'
import sys
n, x, ids = int(sys.argv[1]), 12345, []
for _ in range(n):
    x = (1103515245 * x + 12345) % 2**31
    ids.append(1000 + x % 120000)
print(",".join(map(str, ids)))
EOF
    done
    bench() {   # bench NAME PROMPT_LEN GEN [extra engine args...]
        local name=$1 len=$2 gen=$3
        shift 3
        run "4-$name" 1800 "$engine" --model "$model" --tokens "@$out/prompt-$len.txt" --gen "$gen" \
            --ctx $((len + gen + 256)) "$@"
        speeds "4-$name"
    }
    kvs="f16 q8"
    lens="4096 16384"
    [ $quick -eq 1 ] && kvs="f16" && lens="4096"
    for kv in $kvs; do
        for len in $lens; do
            TINTERO_QWEN4_KV=$kv bench "target-kv$kv-$len" "$len" 256
        done
    done
    if [ -n "$mtp" ]; then
        for kv in $kvs; do
            for len in $lens; do
                TINTERO_QWEN4_KV=$kv bench "mtp-kv$kv-$len" "$len" 256 --draft "$mtp"
            done
        done
    else
        note "== MTP runs skipped: pass --mtp /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf"
    fi
    # Where the time goes, once, and the same run without the decode graph.
    TINTERO_QWEN4_PROFILE=1 bench profile-4096 4096 128
    TINTERO_QWEN4_NO_GRAPH=1 bench no-graph-4096 4096 128

    # Step 5: how much context fits on the card, and how fast a long prompt reads. --ctx is the context
    # limit; when its KV does not fit beside every expert, the engine moves the experts to its VRAM cache.
    if [ $long -eq 1 ] && [ $quick -eq 0 ]; then
        note "page cache before long runs: $(free -m | awk '/^Mem:/{print "available "$7" MiB"}')"
        long_run() {   # long_run NAME PROMPT_LEN CTX [extra engine args...]
            local name=$1 len=$2 ctx=$3
            shift 3
            TINTERO_QWEN4_KV=q8 run "5-$name" 5400 "$engine" --model "$model" --tokens "@$out/prompt-$len.txt" \
                --gen 128 --ctx "$ctx" "$@"
            speeds "5-$name"
            grep -hE 'Qwen4 (KV|expert cache)|out of|VRAM' "$out/5-$name.log" | head -4 | sed 's/^/     /' | tee -a "$summary"
        }
        long_run target-60k 60000 65536
        long_run target-120k 120000 131072
        if [ -n "$mtp" ]; then
            long_run mtp-60k 60000 65536 --draft "$mtp"
            long_run mtp-120k 120000 131072 --draft "$mtp"
            long_run mtp-250k 250000 262144 --draft "$mtp"
        fi
        long_run target-250k 250000 262144
    fi
fi

# ---------------------------------------------------------------- collect
{
    command -v rocm-smi >/dev/null && rocm-smi --showmeminfo vram --showuse --showtemp --showpower 2>&1
    echo
    dmesg 2>/dev/null | grep -iE 'amdgpu|gpu reset|page fault|ring .* timeout' | tail -n 60 ||
        echo "(dmesg needs root: sudo dmesg | grep -i amdgpu)"
} > "$out/after.log" 2>&1
note "failed steps: $failures"
tar -czf "$out.tar.gz" -C "$(dirname "$out")" "$(basename "$out")"
note "send back: $out.tar.gz"
[ $failures -eq 0 ]
