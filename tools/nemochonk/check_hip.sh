#!/usr/bin/env bash
set -euo pipefail

rocm=${ROCM:-/opt/rocm}
if [[ ${1:-} =~ ^gfx[0-9]+$ ]]; then
    arch=$1
    shift
else
    arch=$("$rocm/llvm/bin/amdgpu-arch" | sort -u) || exit 77
fi
if (( $# > 1 )) || [[ ! $arch =~ ^gfx[0-9]+$ ]]; then
    echo "Select one RDNA target: $0 [HIP_ARCH] [MODEL.gguf]  (example: $0 gfx1100)" >&2
    exit 2
fi
if (( $# == 1 )); then
    model=$(realpath -e -- "$1")
    [[ -f $model && -r $model ]] || { echo "Expected a readable GGUF" >&2; exit 2; }
fi

cd "$(dirname "$0")/../.."
echo "Tintero $(git rev-parse HEAD 2>/dev/null || echo unknown), HIP $arch"
"$rocm/bin/hipconfig" --version
echo
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
    -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
    -DCMAKE_PREFIX_PATH="$rocm" -DCMAKE_HIP_COMPILER="$rocm/llvm/bin/clang++" \
    -DCMAKE_HIP_ARCHITECTURES="$arch" -DGPU_TARGETS="$arch"
cmake --build build-hip --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" \
    --target nemochonk_cache_test nemochonk_cuda_test
build-hip/nemochonk_cache_test
timeout -k 10 300 build-hip/nemochonk_cuda_test
if (( $# == 0 )); then
    echo "Cache and GPU kernels passed. Run again with a GGUF to test inference."
    exit 0
fi

cmake --build build-hip --parallel "${CMAKE_BUILD_PARALLEL_LEVEL:-2}" --target tintero
echo "Model: $(basename "$model")"
sha256sum < "$model"
NEMO_GGUF="$model" python3 -m unittest serve.test_nemochonk

log=$(mktemp build-hip/nano-server.XXXXXX)
echo "Server log: $log"
python3 serve/server.py --engine tintero --config docs/nemochonk/dmix-hip.json \
    --model "$model" --host 127.0.0.1 --port 0 >"$log" 2>&1 &
server=$!
stop_server() {
    kill "$server" 2>/dev/null || true
    wait "$server" 2>/dev/null || true
}
trap stop_server EXIT
deadline=$((SECONDS + 600))
while kill -0 "$server" 2>/dev/null && (( SECONDS < deadline )); do
    port=$(sed -nE 's|^ready: http://127\.0\.0\.1:([0-9]+)/v1 .*|\1|p' "$log")
    if [[ -n $port ]]; then
        python3 tools/nemochonk/smoke.py --port "$port"
        echo "NemoChonk HIP inference passed."
        exit 0
    fi
    sleep 1
done
echo "Server failed to start within 600 seconds" >&2
tail -n 25 "$log" >&2
exit 1
