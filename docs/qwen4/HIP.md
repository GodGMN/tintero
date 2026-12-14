# Native Qwen4 on AMD (HIP)

The native Qwen4 engine builds for RDNA 2 (`gfx1030`–`gfx1036`), RDNA 3 and 3.5 (`gfx1100`–`gfx1103`, `gfx1150`, `gfx1151`), and RDNA 4 (`gfx1200`, `gfx1201`) from the same sources as the CUDA engine, through the HIP shim in `include/strata/hip_compat`. Support is experimental. An earlier build ran Qwen4 on a Windows RX 7900 XTX using fixed KV allocations. Use the test kit below to check your driver and build.

## What differs from CUDA

| Piece | CUDA | HIP |
|---|---|---|
| Tensor-core products (`mma.sync` m16n8k16 FP16 and m16n8k32 INT8) in the MoE prompt tiles, the INT8 Q4_K experts, GatedDeltaNet chunks and prompt attention | PTX instructions | [`src/qwen4/mma_emulation.cuh`](../../src/qwen4/mma_emulation.cuh): each lane gathers its rows and columns with DPP and `ds_bpermute` and multiplies with `v_dot2_f32_f16` or `v_dot4_i32_iu8` (`v_dot4_i32_i8` on RDNA 2). Same fragments and results, slower than a native WMMA kernel. |
| `__dp4a` INT8 decode kernels | native | `v_dot4_i32_iu8` on RDNA 3/3.5/4, `v_dot4_i32_i8` on RDNA 2 (existing shim) |
| bfloat16 conversions | `cuda_bf16.h` | `hip_bf16.h` |
| Top-20 and head-proxy block sorts | CUB | hipCUB |
| Elastic KV and expert pools | CUDA driver VMM (`cuMem*`) | `hipMem*` with the same calls |
| Dense GEMMs | cuBLAS, TF32 allowed | hipBLAS, FP32 stays FP32 |
| Decode and verify graphs | CUDA graphs | HIP graphs (stream capture) |

To run the emulated products on NVIDIA, build with `-DCMAKE_CUDA_FLAGS=-DQWEN4_EMULATE_MMA`. The parity script passes with that build on the DGX Spark, so the kernels and the emulation agree. The synthetic model never has Q4_K gate and down experts together, so the INT8 prompt tiles (`mma16832_s8`) only run on the real GGUF; their emulation is checked exactly against the PTX instruction by `qwen4_mma_emulation_test`. What only an AMD GPU can test is the DPP lane exchange, hipCUB, `hipMem*`, HIP graphs and hipBLAS.

## Build

Linux with ROCm 7.2 under `/opt/rocm`, the same toolchain as the Inkling HIP build in the [README](../../README.md):

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100
cmake --build build-hip -j --target tintero qwen4_mma_emulation_test qwen4_top20_test \
  qwen4_head_proxy_test qwen4_iq_lowbit_test qwen4_elastic_vmm_test
```

`gpu_engine.cu` compiles in about 75 seconds for one target. Without a local ROCm, the `rocm/dev-ubuntu-24.04:7.2-complete` image builds the same binary; the host then needs the ROCm 7.2 runtime and hipBLAS. For RDNA 2 (`gfx1030`–`gfx1036`), pass `-DCMAKE_HIP_ARCHITECTURES=gfx1030 -DGPU_TARGETS=gfx1030` (on `gfx1031`/`gfx1032`, set `HSA_OVERRIDE_GFX_VERSION=10.3.0` if `hipBLAS` does not ship prebuilt kernels for those sub-targets).

Windows HIP uses fixed KV allocations by default. On an RX 7900 XTX with ROCm 7.2, growing a virtual mapping failed the data-preservation test and the synthetic parity fixture crashed. The real model ran with fixed allocations. Set `TINTERO_QWEN4_ELASTIC=1` to test virtual memory on another driver.

To serve over HTTP, copy a preset such as `docs/qwen4/native-q4-k-m.json` and set `"backend": "hip"` and `"exe": "build-hip/tintero"`, so the server reads the AMD card's memory from sysfs instead of NVML.

## Radeon AI PRO R9700

On a Linux host with integrated graphics, export
`ROCR_VISIBLE_DEVICES` with the R9700 UUID from `rocminfo`. The following commands
build the engine and all Qwen4 tests with two parallel jobs for a low-RAM host.

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DGPU_TARGETS=gfx1201
cmake --build build-hip -j2 --target tintero \
  $(ninja -C build-hip -t targets all | sed -n 's/^\(qwen4_.*_test\): .*/\1/p')
/opt/rocm/llvm/bin/llvm-objdump --offloading build-hip/tintero | grep gfx1201
ctest --test-dir build-hip -R '^qwen4_' --output-on-failure
```

For the real-model check, put the GSQ-RCO IQ3_XXS first shard and its Q8_0
n-gram companion in the same directory. The companion must be accessible as
`Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf`. A symlink works.
Run from the repository root with NumPy, regex and Jinja2 installed.

```sh
model=models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf
python3 tools/qwen4_r9700.py --model "$model"
TINTERO_QWEN4_MTP=0 python3 tools/qwen4_r9700.py --model "$model" --log engine-no-mtp.log
python3 tools/qwen4_gpu_parity.py build-hip/tintero
```

The [resident benchmark](../../tools/qwen4_r9700.py) asks two short questions
in Spanish, then measures greedy chat with thinking disabled, FP16 KV, an
8,192-token context and no prefix reuse. It prepends repeated text to the
short chat for the 512- and 4,096-token inputs. Each length gets one warm-up
and three timed requests in the same process. All 48 output IDs must match
the warm-up at that length. Decode throughput counts the 47 steps after the
first token. The first run uses the GGUF's built-in MTP head with the
default three draft steps. The second disables it to measure the target
model alone. Clear other `TINTERO_QWEN4_*` overrides before running.

The separate synthetic parity script checks against a CPU reference. The
Q4_K_M greedy fixture uses different weights.

### Qwen4-35B-A3B GSQ-RCO IQ3_XXS baseline

Measured at `b84673e2` on one 32 GiB R9700 with Ubuntu 24.04, ROCm Core
10.0.0, HIP 7.15 and a Ryzen 3 2200G with 7.2 GiB usable RAM. The first
shard was on a SATA HDD and the n-gram shard on a SATA SSD. The engine
read PLE rows from the SSD through buffered host reads. All routed experts
fit on the GPU. The reported weight sizes were 14.46 GiB with MTP and
14.01 GiB without it. Startup took 98.3 s and 92.0 s respectively in
these two runs. File cache state was uncontrolled.

Median throughput in tokens per second, excluding startup and warm-up.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 412.82 | 419.94 | 63.24 | 101.07 |
| 512 | 1,115.43 | 1,120.18 | 63.00 | 92.39 |
| 4,096 | 1,261.24 | 1,263.07 | 60.89 | 88.18 |

Both runs answered Madrid and 42. For each input length, the 48 generated
IDs agreed across repetitions and across the two modes. Speculative speed
depends on the prompt and the accepted drafts. These measurements cover a
single stream with repetitive padding and short outputs.

All 13 Qwen4 CTest targets passed. The synthetic parity script reported
474 passes and zero failures. The 348 comparisons in its main CPU/GPU
matrix matched all greedy IDs, with some differences in logits. A separate
Q4_0 KV test accepts finite logits with cosine similarity above 0.99 and
the expected output length. Its short dense case passed at 0.99951 even
though zero of 12 token IDs matched. Keep FP16 KV for this baseline.

## Test kit

`tools/qwen4_hip_testkit.sh` runs every step, keeps going after a failure, and packs the logs into one `.tar.gz`. The parity step needs `numpy`.

```sh
python3 -m venv .venv && .venv/bin/pip install numpy
PYTHON=.venv/bin/python tools/qwen4_hip_testkit.sh --build \
  --model /nvme/Qwen4-35B-A3B-Q4_K_M.gguf --mtp /nvme/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

1. Unit tests of the ported pieces (seconds): the mma emulation against a host reference, top-20, head proxy, elastic VMM.
2. `tools/qwen4_gpu_parity.py` on a synthetic model of a few megabytes, no download: every weight format, FP32 and tensor-core kernels, expert cache, elastic VMM, decode graph, MTP and DFlash2 heads. This is the quickest full signal.
3. With `--model`: `tools/qwen4_native_check.py`, greedy tokens against the reference. The reference belongs to [ggml-org's single-file Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (36,007,915,136 bytes); with any other GGUF the kit only generates 64 tokens with the tensor-core and FP32 kernels so they can be compared by eye. A failed check repeats on the code prompt with each fallback below, so the logs show which piece breaks.
4. Prompt reading at 4,096 and 16,384 tokens and 256 decoded tokens, KV `f16` and `q8`, with and without the MTP head; one profiled run and one without the decode graph. The prompts are fixed pseudo-random token IDs, so speeds compare across machines but not with the README tables, which read source code.

5. Long context with KV `q8`: prompts of 60,000, 120,000 and 250,000 tokens with `--ctx` at 64K, 128K and 256K, with and without the MTP head. This shows how much context fits on the card and how fast a long prompt reads. The 250K runs can take 15 minutes each.

Without `--model` the kit stops after step 2. `--quick` runs only KV `f16` at 4,096 tokens and skips step 5; `--no-long` skips only step 5.

### Memory on a 24 GB card with 16 GB of RAM

Estimates, not yet measured: the Q4_K_M weights the engine keeps on the GPU take about 19.9 GiB (16.9 GiB routed experts, 3.0 GiB dense layers, output and embeddings); the per-layer token embedding table (10.7 GiB) stays on disk and is read on demand; FP16 KV takes about 20 KiB a token; the engine leaves 1.1 GiB free (`TINTERO_QWEN4_VRAM_RESERVE_MIB`). The MTP head adds about 1.9 GB, so with it some experts may not fit and the engine switches to its expert cache, which reads the rest from RAM or disk. Keep the GGUF on an NVMe drive, close the desktop session's heavy GPU users, and check the engine's `Qwen4 KV cache` and expert cache lines on stderr.

## If something breaks

| Symptom | Try |
|---|---|
| Crash or wrong tokens only with the decode graph (parity case "... graph", or `native-check-no-graph` passes) | `TINTERO_QWEN4_NO_GRAPH=1` |
| Error in `hipMem*`, "VMM", or growing the KV cache | `TINTERO_QWEN4_ELASTIC=0` (fixed KV for the whole context; lower `--ctx`) |
| Wrong tokens in long prompts, right with `TINTERO_QWEN4_MOE_FP16=1` | INT8 Q4_K expert kernels (emulated `mma16832_s8` or `__dp4a`) |
| Wrong tokens, right with `TINTERO_QWEN4_NO_WY=1` | GatedDeltaNet chunk kernels |
| Wrong tokens, right only with `TINTERO_QWEN4_FP32=1` | an emulated FP16 product or hipBLAS; FP32 avoids every emulated product |
| Wrong top tokens with sampling | `TINTERO_QWEN4_TOP20=0` (hipCUB block sort) |
| Out of GPU memory at load | `TINTERO_QWEN4_EXPERT_CACHE_MIB=15000`, a smaller `--ctx`, or no MTP head |
| Out of RAM | `TINTERO_QWEN4_HOST_CACHE_MIB=2048` |
| A kernel fault without a name | `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 AMD_LOG_LEVEL=3` and the last kernel in the log; `sudo dmesg | grep -i amdgpu` |

The engine prints `native Qwen4 CUDA` on stderr in the HIP build too; the name refers to the engine, not the vendor.
