# Native Qwen4 on AMD (HIP)

The native Qwen4 engine builds for RDNA 2 (`gfx1030`–`gfx1036`), RDNA 3 and 3.5 (`gfx1100`–`gfx1103`, `gfx1150`, `gfx1151`), and RDNA 4 (`gfx1200`, `gfx1201`) from the same sources as the CUDA engine, through the HIP shim in `include/strata/hip_compat`. Support is experimental. The mixed-quant port was built with ROCm 7.2 and run on an RX 7900 XT (`gfx1100`). Other AMD targets were not covered by this run.

## What differs from CUDA

| Piece | CUDA | HIP |
|---|---|---|
| Tensor-core products (`mma.sync` m16n8k16 FP16 and m16n8k32 INT8) in the MoE prompt tiles, the INT8 Q4_K experts, GatedDeltaNet chunks and prompt attention | PTX instructions | [Native INT8 WMMA](../../src/qwen4/iq_wmma.cuh) for IQ expert tiles on `gfx1201`; native wave32 FP16 WMMA on `gfx1100` for FP16 routed-expert prompt tiles and `S = K @ Q^T` in flash attention; [general emulation](../../src/qwen4/mma_emulation.cuh) elsewhere via DPP and `ds_bpermute` with `v_dot2_f32_f16` or `v_dot4_i32_iu8` (`v_dot4_i32_i8` on RDNA 2). |
| `__dp4a` INT8 decode kernels | native | `v_dot4_i32_iu8` on RDNA 3/3.5/4, `v_dot4_i32_i8` on RDNA 2 (existing shim) |
| bfloat16 conversions | `cuda_bf16.h` | `hip_bf16.h` |
| Top-20 and head-proxy block sorts | CUB | hipCUB |
| LM-head shortlist screen (`proxy_gemv_dp4a_kernel`, the MTP draft head and the opt-in 2-bit decode proxy) | `__dp4a` over the packed 1-bit/2-bit proxy, one int8 quantization of the activation per block | same kernel: the shim maps `__dp4a` to `v_dot4_i32_iu8`, and hipcc reports `gfx1100` as 11.0, so the sm_75 gate that guards the kernel body selects it. The startup line prints `dp4a screen` or `smem screen`. |
| Elastic KV and expert pools | CUDA driver VMM (`cuMem*`) | `hipMem*` with the same calls |
| Dense GEMMs | cuBLAS, TF32 allowed | On `gfx1100`, large aligned FP16 prompt projections use native WMMA with FP32 accumulation and output. BF16, small shapes, verify/decode, and unsupported devices keep hipBLAS. |
| Low-bit IQ expert tiles (IQ2_XXS/XS/S, IQ3_S/XXS, IQ4_XS) | Signed INT8 tensor-core products | Kept on the FP16 expert tiles by default (`QWEN4_IQ_I8_TILES_PORTED = 0`, using native wave32 WMMA FP16 on `gfx1100`), because emulated `mma16832_s8` measured 2.1× slower on `gfx1100`. Set `TINTERO_QWEN4_IQ_I8=1` to run the emulated INT8 tiles. See [RDNA 3 INT8 tiles](#rdna-3-int8-tiles). |
| Decode and verify graphs | CUDA graphs | HIP graphs (stream capture). Measured on `gfx1100`: disabling them costs 3.2 % of non-speculative decode and 8 % of MTP decode, so capture works and pays. |

To run the emulated products on NVIDIA, build with `-DCMAKE_CUDA_FLAGS=-DQWEN4_EMULATE_MMA`. The parity script passes with that build on the DGX Spark, so the kernels and the emulation agree. The synthetic model never has Q4_K gate and down experts together, so the INT8 prompt tiles (`mma16832_s8`) only run on the real GGUF; their emulation is checked exactly against the PTX instruction by `qwen4_mma_emulation_test`. What only an AMD GPU can test is the DPP lane exchange, hipCUB, `hipMem*`, HIP graphs and hipBLAS.

## Build

Linux with ROCm under `/opt/rocm`: the release container uses ROCm 7.2, which is what the verification below used.

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100
cmake --build build-hip -j --target tintero qwen4_mma_emulation_test qwen4_top20_test \
  qwen4_head_proxy_test qwen4_elastic_vmm_test qwen4_iq_lowbit_test qwen4_qsa_topk_test \
  qwen4_mma_wmma_parity_test qwen4_dense_wmma_parity_test qwen4_router_fp32_test \
  qwen4_prefill_fp16_test qwen4_mixer_test qwen4_ple_prefill_test qwen4_recurrent_test qwen4_moe_down_test
```

`TINTERO_QWEN4_RDNA3_WMMA` is on by default for HIP. The fast path is limited to `gfx1100`; other targets keep the portable paths. Configure with `-DTINTERO_QWEN4_RDNA3_WMMA=OFF` to turn off all native WMMA tiles, or set `TINTERO_QWEN4_DENSE_WMMA=0` to disable only the dense projection tiles at runtime.

Every dense projection of a prefill chunk larger than 128 tokens now takes the same product whichever plan drives it: `dense_base_linear` hands the projections whose input is not the hidden state (`o_proj`, `ssm_out`, `down_shexp`) to the tile only when the windowed FP16 cache is on, so `launch_linear` takes the same decision for the rest instead of running hipBLAS. Without that, a cached-prefix prefill compared a windowed chunk against a single-chunk one and the prompt logits stopped being bit-identical to a cold prefill above 128 tokens per chunk, which is what `tools/qwen4_gpu_parity.py`'s `chunks of 130` cases check.

On `gfx1100`, prefill chunks of 128 tokens or more default to the ordinary chunked recurrent scan: it was faster than the emulated WY path at 512, 8,192 and 16,384 prompt tokens. Set `TINTERO_QWEN4_NO_WY=0` to re-enable WY, or `=1` to disable it regardless of device and chunk size.

`gpu_engine.cu` compiles in about 75 seconds for one target. Without a local ROCm, the `rocm/dev-ubuntu-24.04:7.2-complete` image builds the same binary; the host then needs the ROCm 7.2 runtime and hipBLAS. For RDNA 2 (`gfx1030`–`gfx1036`), pass `-DCMAKE_HIP_ARCHITECTURES=gfx1030 -DGPU_TARGETS=gfx1030` (on `gfx1031`/`gfx1032`, set `HSA_OVERRIDE_GFX_VERSION=10.3.0` if `hipBLAS` does not ship prebuilt kernels for those sub-targets).

Windows HIP uses fixed KV allocations by default. On an RX 7900 XTX with ROCm 7.2, growing a virtual mapping failed the data-preservation test and the synthetic parity fixture crashed. The real model ran with fixed allocations. Set `TINTERO_QWEN4_ELASTIC=1` to test virtual memory on another driver.

To serve over HTTP, copy a preset such as `docs/qwen4/native-q4-k-m.json` and set `"backend": "hip"` and `"exe": "build-hip/tintero"`, so the server reads the AMD card's memory from sysfs instead of NVML.

## RX 7900 XT verification

These measurements use the default FP16 IQ expert tiles on HIP (`QWEN4_IQ_I8_TILES_PORTED = 0`)
and predate the latest `main` merge. The automatic 2,048-token prefill chunk stays gated at
60 GiB (matching `main`); set `TINTERO_QWEN4_PREFILL_CHUNK=2048` to opt in on 20–24 GiB RDNA 3 cards.

- `qwen4_iq_lowbit_test`: GPU decode matched ggml for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_S and IQ1_M; `qwen4_qsa_topk_test` also passed.
- Two split synthetic models, covering the newer low-bit formats and IQ3_XXS/IQ4_XS, matched the CPU reference on all eight greedy tokens in both FP32 and Q8 KV runs. The FP32 max logit delta was below 0.0007 in each case.
- The two-shard Qwen4-35B-A3B GSQ-RCO IQ3_XXS model loaded 14.46 GiB of weights on the GPU and kept PLE on host mmap. For the same 8,192 prompt IDs at 32,768 context (Q8 KV, graphs/prefix reuse/MTP off, 32 generated), HIP with the native MoE tiles alone (`TINTERO_QWEN4_NO_WY=1 TINTERO_QWEN4_DENSE_WMMA=0`) measured **1,776 prefill / 102.8 decode tok/s**; with the defaults it measured **2,504 / 103.0 tok/s** (two runs each, medians). All 32 greedy output IDs matched the previous HIP run. The same prompt in llama.cpp Vulkan `b13186` measured **2,213 / 95.0 tok/s** (median of two runs). This is a throughput comparison for this shape, not a long-context quality evaluation. At 65,536 / 131,072 / 262,144 context the default configuration measured 2,351 / 2,291 / 2,074 prefill and 101.7 / 100.8 / 98.7 decode tok/s (run-to-run spread on this card is about ±0.5 %).
- `qwen4_mma_wmma_parity_test` and `qwen4_dense_wmma_parity_test` checked the native products against dense host references. Additional split-model checks matched the CPU reference's greedy output with both resident and cached experts.
- **Speculative decoding runs on HIP.** The GSQ-RCO IQ3_XXS GGUF carries an embedded MTP block, and with it the engine accepts 2.94 tokens per verify round (16 rounds, 47 of 47 drafts accepted, 0.002 ms of kept-token work) — enough that decode is dominated by the verify pass rather than the draft. Same 8,192-token prompt, Q8 KV, graphs on, 128 greedy tokens: **216.6 tok/s** at the default `TINTERO_QWEN4_MTP_STEPS=3`, **267.8 at 7**, and 268.2 at 11 and 15, i.e. the confidence gate stops chaining at about seven and deeper ceilings buy nothing. Non-speculative (`TINTERO_QWEN4_MTP=0`) is 106.9 tok/s. All arms produce identical IDs. The published comparison table quotes the non-speculative numbers on both engines, so it understates what serving this model looks like.
- **Prefill chunk.** The 20 GiB RX 7900 XT measured 2,428 → 2,591 tok/s at 32,672 tokens and 2,387 → 2,516 at 8,192 tokens with identical IDs when moving from 1,024 to 2,048 tokens. Set `TINTERO_QWEN4_PREFILL_CHUNK=2048` to try the larger chunk on this card. The default below 60 GiB is 1,024 to leave more room for experts.
- Where a 32,672-token prefill spends its time (`TINTERO_QWEN4_PROFILE=1`): MoE 32 %, recurrent scan 26.5 %, attention 24.6 %, mixer 13.9 %, PLE 2.9 %. Decode at the same context, non-speculative: MoE 28.8 %, mixer 27.6 %, recurrent 22 %, attention 13.9 %, head 5.1 %. The two largest shares are therefore a decode-bound low-bit MoE staging path and a serial recurrent scan, not the tensor-core products.
- **The WY scan is not product-bound, so native WMMA does not rescue it.** `recurrent_wy_scan_wmma_kernel` (written on `perf/qwen4-rdna3-wy`, host layout test `qwen4_wy_wmma_layout_test` passing at 7.2e-4 of the operand size for `V_new` and 8.9e-5 for the output) runs the same chunk walk as the `mma16816` scan on the matrix core. Measured at 8,192 tokens: native WMMA 2,133 prefill tok/s, the `mma16816` scan 2,139 (`TINTERO_QWEN4_WY_PTX=1`), the default chunked recurrent scan 2,556 — so the two WY forms are indistinguishable and both are 16 % behind the chunked scan, which is what the default keeps. That branch was not merged: the scan's cost is its serial per-token dependency, not the four products per chunk.
- Knobs measured and left alone on this card: `TINTERO_QWEN4_MOE_MMA_MIN_M=2` costs 18 % of MTP decode (the sm_89 crossover at M=9 is right for RDNA 3 too, the multi-token `__dp4a` GEMV wins below it); `TINTERO_QWEN4_DENSE_OPT=1` (the sm_89-scoped fusions) adds 0.2 %; `TINTERO_QWEN4_PREFILL_WINDOW` 0..32,768 changes nothing at 32 K; Q8 KV against FP16 KV is 0.5 % at most, so Q8 stays for the memory.
- The native attention scores and the dp4a head-proxy screen were measured by interleaving the pre-change and post-change binaries in one window, so thermal drift hits both. `TINTERO_QWEN4_PROFILE=1` puts prefill attention at 20 % of a 8,192-token prefill and 25 % of a 32,672-token one; moving `S = K @ Q^T` to the matrix core measured **+1.12 %** prefill at 8,192 tokens (2,501 -> 2,529 tok/s, three alternating rounds) and **+1.47 %** at 32,672 (2,417 -> 2,453, two rounds) with identical generated IDs. The same product for the value half, rewritten both as a key-axis gather into the fragment and as one 32-byte load, measured 0.3–0.6 % *slower* than the emulation and was dropped. The dp4a head-proxy screen is at parity with the shared-memory one on this card (105 tok/s decode either way, identical tokens), because the shortlist is a small share of a decode step here; the port exists so the AMD build runs the kernel the CUDA build runs, not for the throughput.

## <a name="rdna-3-int8-tiles"></a>RDNA 3 INT8 tiles

By default, HIP keeps the low-bit IQ gate/up and down tiles on the FP16 tile
path (`QWEN4_IQ_I8_TILES_PORTED = 0`, which runs native wave32 WMMA FP16 on
`gfx1100`). Enabling the emulated signed INT8 products (`mma16832_s8` via
`v_dot4_i32_iu8`) measured 2.1× slower on an RX 7900 XT (2,651 → 1,245 prefill
tok/s at 8,192 tokens and 2,595 → 1,228 at 32,672, identical greedy IDs). Set
`TINTERO_QWEN4_IQ_I8=1` to force the emulated INT8 IQ tiles on any backend for
A/B comparison; keep the chunk size fixed when comparing.

The [native INT8 wrapper](../../src/qwen4/rdna3_wmma_iu8.cuh) is experimental.
Only the [standalone layout probe](../../tests/qwen4_rdna3_wmma_iu8_layout.hip)
uses it. Run the probe on a matching GPU with the following commands.

```sh
hipcc --offload-arch=gfx1100 -O2 -DSTRATA_USE_HIP -o /tmp/wmma_i8_layout \
  tests/qwen4_rdna3_wmma_iu8_layout.hip
/tmp/wmma_i8_layout
```

The probe mirrors each 16-byte input fragment in both halves of a wave32.
It records the two operands in separate ranges, checks that their mappings
and the 256 accumulator slots cover the tile exactly once, then compares
four dense signed products with a scalar reference. An exit code of 77
indicates a skipped test.

Run on an RX 7900 XT (ROCm 7.2.0) it passes: `layout discovered and 4 dense
signed trials match the host reference exactly`. The map it verifies is the one
the kernel port would have to pack for, and it is not the f16 WMMA shape:

| Fragment | Layout |
| --- | --- |
| `A` | tile row `r` in lane `2r` for `r < 8` and lane `2(r - 8) + 17` for `r >= 8`, its 16 bytes being `A[r][0..15]`; odd lanes below 16 and even lanes from 16 up carry nothing |
| `B` | tile column `c` in lanes `c` and `c + 16`, both carrying `B[0..15][c]` |
| `D` | slot (lane `L`, int `i`) is `D[i + 8 * (L >= 16)][L & 15]` |

so the instruction is two 8-row halves that share one `B`, and half of an `A`
fragment is padding.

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

Use [`--decode`](#decode-with-and-without-mtp-on-gfx1201) for longer
generation runs with draft acceptance counts and output hashes.

Pass `--long` to `tools/qwen4_r9700.py` to add inputs of 32,768,
131,072 and 262,096 tokens. The last request fills the 262,144-token
context with its 48 generated tokens. This uses the same warm-up and
three timed requests at every size and can take several minutes per
mode. Set `TINTERO_QWEN4_MTP=0` for the separate target-only run.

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

### Native INT8 WMMA for IQ experts on gfx1201

The gate/up and down kernels stage IQ weights and Q8 activations in LDS.
The first native implementation multiplied 32 tokens by 32 output rows
per wave using four 16 × 16 tiles. Only down retains this shape after
the [gate/up update](#smaller-iq-gateup-tiles-on-gfx1201). With
activations on the left, each half-wave writes consecutive output rows.
IQ2_XS and IQ2_S apply separate scales to the two 16-byte
products. Other supported IQ formats accumulate both products in INT32
before applying one scale. Both cases keep the original FP32 FMA order.
The single-token kernels, Q4_K tiles and other targets keep their existing
paths. To build the previous implementation in a separate build directory,
add `-DCMAKE_HIP_FLAGS=-DQWEN4_NO_RDNA4_WMMA` to the configure command.

The original MMA test compared 2,048 outputs against scalar products
with both scale layouts. To compare both GPU engines, run the following
with the emulation build in `build-emu` and the native build in `build-hip`.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --iq-reference build-emu/tintero
```

The original 28 checks use two synthetic GGUFs covering six IQ types and
lengths 13, 31, 32, 63, 129, 160 and 301. Another 14 cover the FP16
IQ1_M projection [below](#iq1_m-gateup-on-gfx1201). The script forces
tiled gate/up below the usual threshold, tests both resident and cached
experts, and compares eight greedy tokens and the 128 FP32 prompt logits
bit for bit in each case.

On the same R9700, all 13 CTest targets and all 28 IQ comparisons passed.
In the resident benchmark the real model reproduced the baseline's 48
greedy IDs at all three input lengths with and without MTP. Median
throughput in tokens per second with native WMMA follows.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 467.92 | 470.81 | 63.32 | 101.19 |
| 512 | 2,851.38 | 2,834.40 | 63.03 | 92.59 |
| 4,096 | 2,904.31 | 2,896.26 | 60.97 | 87.46 |

With MTP enabled, median prefill time fell from 457 to 181 ms for 512
tokens and from 3,243 to 1,414 ms for 4,096 tokens. All six median decode
rates were within 1% of the baseline. Only gfx1201 ran on hardware. HIP
syntax checks also passed on gfx1030, gfx1100, gfx1151, gfx1200 and on
gfx1201 with the fallback enabled.

The first native build unrolled both 32-byte groups, using 436 bytes
of scratch per thread for IQ2_XS and IQ2_S gate/up. Keeping one group
live at a time brought the 4,096-token prefill from 1,597 to 1,414 ms
with MTP. Disassembly of all 24 compiled IQ gate/up and down variants
showed `v_wmma_i32_16x16x16_iu8` and no scratch loads or stores.

For a separate kernel breakdown, we captured one run per binary with
`rocprofv3 --kernel-trace --stats` and `TINTERO_QWEN4_PROFILE=1`. Each
run used the same 4,096-token input, FP16 KV, an 8,192-token context,
one output token, no prefix reuse and MTP off. The following times sum
GPU dispatch durations. The resident medians above exclude profiling.

| Kernel | Emulation (ms) | Native WMMA (ms) |
| --- | ---: | ---: |
| `moe_tile_gate_up_iq_q8_kernel` | 1,724.6 | 143.5 |
| `moe_tile_down_iq_q8_kernel` | 377.6 | 64.3 |
| `recurrent_wy_scan_kernel` | 344.3 | 344.6 |
| All kernels | 3,264.0 | 1,465.5 |

The two IQ kernels went from 64.4% to 14.2% of summed GPU time.
The recurrent WY scan now accounts for the largest share at 23.5%.

The two profiler captures produced different first tokens (6374 and
1743). Of 8,560 dispatches in each trace, 320 differed by kernel name
or launch geometry. All 320 were FP32 BLAS products (64 × 64 × 16
versus 16 × 8 × 64 tiles). A separate resident check without `rocprofv3`
used `TINTERO_QWEN4_DUMP_LOGITS` on the same input with MTP off.
All 248,320 FP32 logits matched byte for byte across three requests
per binary and the eight generated IDs agreed each time.

For a controlled comparison we repeated the profiler captures with
`ROCBLAS_USE_HIPBLASLT=0` and a separate `TINTERO_QWEN4_DUMP_LOGITS`
file for each binary. Both traces had the same counts for every kernel
name and launch geometry (8,674 dispatches). The logits matched byte
for byte and both runs generated 1743. As in the
[Inkling investigation](../RDNA4.md#investigating-link-order), changing
the BLAS backend can change greedy output. Use the override on both
sides for diagnostics and keep the default backend for benchmarks.

### Recurrent WY scan on gfx1201

The scan keeps a 32 × 128 slice of the recurrent state in FP32 across
32-token chunks. On gfx1201 the compiler unrolled both 128-wide products
with the old state and spilled registers to scratch. Disabling unrolling
for those two K loops lets the scan reuse registers across eight 16-wide
tiles. The final state update stays unrolled to preserve the fused
multiply-add for the decay and first addition.

An isolated A/B test compiled the scan from `3c3800b1` and the new scan
in one HIP translation unit at `-O3`. Both kernels received identical
random FP16 operands and nonzero FP32 initial states. The output and
final state matched bit for bit at 20 lengths from 32 to 2,048 tokens,
including partial chunks. In the engine's disassembly, static scratch
loads/stores fell from 851/345 to 0/0. The change only applies to gfx1201.

Repeating the resident IQ3_XXS benchmark above on the same R9700 gave
the following medians in tokens per second.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 491.91 | 494.35 | 63.15 | 101.33 |
| 512 | 3,558.57 | 3,551.39 | 62.74 | 92.45 |
| 4,096 | 3,643.66 | 3,620.44 | 60.88 | 88.28 |

With MTP enabled, median prefill time fell from 181 to 144 ms at 512
tokens and from 1,414 to 1,131 ms at 4,096 tokens. All six runs matched
the 48 greedy IDs from `3c3800b1`. Median decode rates stayed within 1%.

All 13 CTest targets passed. In 14 additional synthetic comparisons
against `3c3800b1`, all 128 FP32 prompt logits and 16 greedy IDs matched
exactly. These covered lengths one below, at and one above 32, 64, 128
and 256 tokens, plus 301 tokens in 64- and 128-token prefill chunks.
With `ROCBLAS_USE_HIPBLASLT=0` on both sides, the 4,096-token real-model
check also matched all 248,320 FP32 logits byte for byte.

In the default-backend profile above, the 120 scan dispatches fell from
344.6 to 46.6 ms (23.5% to 4.3% of summed GPU time). Scratch per thread
fell from 1,468 bytes to zero. The two default traces again selected
different FP32 BLAS kernels and generated different first tokens (1743
and 6374). With the BLAS override, both traces generated 1743 and the
scan fell from 356.9 to 49.3 ms. In the new default trace, four IQ1_M
`moe_tile_gate_up_kernel` calls still took 123.7 ms with 1,084 bytes of
scratch per thread.

### IQ1_M gate/up on gfx1201

The IQ1_M gate and up projections read FP16 rows directly from LDS with
`v_dot2_f32_f16`. Each lane accumulates eight half pairs in the same order
as the emulated MMA, then adds the result to the FP32 accumulator. The
kernel processes 16 or 64 tokens per tile. Staging zero-fills the tail
and the original store bounds exclude padded tokens.

To check the change, pass a binary from `e07b146f` as `--iq-reference`.
The IQ1_M fixture routes every token to all four experts so the input
length controls each expert's token count. Cases cover 15, 16, 17, 63,
64, 65 and 81 tokens, both resident and with a 1 MiB expert cache.

In an isolated HIP test, the FP16 output matched `e07b146f` bit for bit
in 32 configurations, including empty experts, partial rows and remapped
slots. With 256 experts, input width 2,048 and 512 output rows, the median
of seven launches fell from 33.03 to 3.28 ms for uneven loads of 0–129
tokens per expert. With exactly 24 tokens on every expert the new kernel
calculated a full 64-token tile and took 3.09 ms versus 2.94 ms before.

On the R9700 the resident IQ3_XXS benchmark gave these medians in
tokens per second. All six runs reproduced the 48 greedy IDs from
`e07b146f` and median decode rates varied by less than 0.6%.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 495.99 | 498.52 | 63.13 | 101.20 |
| 512 | 3,882.76 | 3,878.79 | 62.95 | 92.23 |
| 4,096 | 4,045.64 | 4,016.55 | 60.78 | 87.79 |

All 13 CTest targets and all 42 IQ comparisons passed on the R9700.
HIP syntax checks also passed for gfx1030, gfx1100, gfx1151 and gfx1200.
With `ROCBLAS_USE_HIPBLASLT=0`, the 4,096-token profile matched all
248,320 FP32 logits from `e07b146f` byte for byte. The four IQ1_M
gate/up dispatches fell from 123.8 to 11.9 ms in that comparison.

With the default BLAS backend, the same four dispatches fell from
123.7 to 10.8 ms and scratch usage fell from 1,084 bytes per thread to
zero. The two profiler runs again selected different FP32 BLAS kernels
and generated different first tokens (6374 and 1743). The two flash
attention kernels together accounted for 199.6 ms of the new trace's
976.1 ms of summed GPU time.

### FP16 Flash Attention on gfx1201

The first R9700 specialization for 256-wide heads with FP16 KV shared
32 keys and values across four queries in dense attention. It read query
and key rows from LDS and unrolled the 16 output tiles to keep them in
registers. For selected attention, each wave kept its query fragment in
registers and read keys directly from the cache. Each thread read two
adjacent value columns and reused them across the query heads. The
[current kernel](#one-query-per-block-for-fp16-flash-attention-on-gfx1201)
uses the same value layout for both scans.

To compare against a binary from `a8c523c4`, run the following from the
repository root. The BLAS override is only for the parity check.

```sh
ROCBLAS_USE_HIPBLASLT=0 python3 tools/qwen4_gpu_parity.py build-hip/tintero \
  --flash-reference build-before/tintero
```

The fixtures use two KV heads and one to eight query heads per KV
head. With a budget of 64 keys and four tokens per pool, a 67-token
prompt uses dense attention and a 68-token prompt takes the selected
path. The fixtures for three to six query heads per KV head use a
256-key budget to exercise longer softmax scans. Other cases cover
partial tiles, multiple prefill chunks, 128-wide heads and Q8 and Q4 KV.

On the same R9700 the resident IQ3_XXS benchmark gave these medians in
tokens per second. The 48 greedy IDs matched `a8c523c4` in all six runs.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 498.89 | 497.81 | 63.23 | 101.23 |
| 512 | 3,972.50 | 3,976.67 | 63.06 | 92.33 |
| 4,096 | 4,466.68 | 4,429.76 | 60.85 | 88.21 |

With MTP, median prefill time fell from 1,020 to 925 ms at 4,096 tokens
and from 132 to 129 ms at 512 tokens. At 41 tokens the median rose by
0.12 ms. All six median decode rates stayed within 0.5%.

All 13 CTest targets, 30 Flash Attention comparisons and 42 IQ
comparisons passed on gfx1201. In isolated HIP tests, all 41 dense
and 81 selected cases matched bit for bit with 1, 2, 4, 7 or 8 query
heads per KV head. HIP syntax checks passed for gfx1030, gfx1100,
gfx1151, gfx1200 and gfx1201.

With `ROCBLAS_USE_HIPBLASLT=0`, the 4,096-token real-model check
matched all 248,320 FP32 prompt logits from `a8c523c4` byte for byte.
Both builds generated token 1743. The dense kernel's scratch usage fell
from 272 bytes per thread to zero. The selected kernel's LDS usage fell
from 24,032 to 2,784 bytes per block.

In the default BLAS profile with 4,096 tokens and MTP off, 20 dense
dispatches fell from 74.0 to 42.8 ms and 20 selected dispatches fell
from 125.6 to 62.5 ms. Together they took 105.3 ms of 871.1 ms of
summed GPU time, down from 199.6 ms of 976.1 ms. The two traces used
different FP32 BLAS kernels for 320 dispatches and generated different
first tokens (1743 and 6374). With the BLAS override, the combined
attention time fell from 214.2 to 109.6 ms.

### Parallel QSA pool updates on gfx1201

For 128-wide index keys, the R9700 now runs one wave per completed
pool when a prefill chunk completes at least two pools. Each wave adds
the keys in token order. Only the first wave reads the previous partial
sum and saves any trailing keys for the next chunk. Graph execution and
verification that needs intermediate sums keep the serial update.

To compare against `8c396e2d`, use the `--flash-reference` command above
with that binary in `build-before`. Six additional cases use three or
four chunks of 33, 34 or 35 tokens. Each splits a four-token pool across
chunks, then starts decode with a partial or empty pool.

In an isolated HIP test on the R9700, both kernels produced bitwise
identical FP16 pooled keys and FP32 carry sums in 284 comparisons.
The tests used pool sizes 2, 3, 4, 8, 16 and 32, chunks up to 2,048
tokens, nonzero starting positions and both text and image coordinates.

On the same R9700, the resident IQ3_XXS benchmark gave these medians
in tokens per second. All six runs matched the 48 greedy IDs from
`8c396e2d`. Median decode rates varied by less than 0.3%.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 502.46 | 503.61 | 63.18 | 101.10 |
| 512 | 4,173.12 | 4,140.59 | 63.05 | 92.56 |
| 4,096 | 4,695.26 | 4,659.67 | 60.83 | 88.14 |

At 4,096 tokens, median prefill time fell from 925 to 879 ms with
MTP and from 917 to 872 ms without it.

All 13 CTest targets and all 36 attention comparisons passed on the
R9700. With `ROCBLAS_USE_HIPBLASLT=0`, both builds produced identical
bytes for all 248,320 FP32 logits from the 4,096-token prompt. Of 8,674
dispatches, only the 40 QSA pool updates changed kernel or launch
geometry. Their summed GPU time fell from 57.48 to 0.27 ms.

With the default BLAS backend, the same 40 updates fell from 54.58
to 0.26 ms. Summed GPU time across all 8,560 dispatches fell from
871.1 to 818.9 ms. Both builds generated token 6374 with the default
backend and 1743 with the override.

### Smaller IQ gate/up tiles on gfx1201

The INT8 WMMA gate/up kernel now processes 64 routed tokens per block.
Each wave accumulates 32 rows by 16 tokens for both projections. This
halves the number of FP32 accumulators per lane and leaves room to
decode two 64-column slices before the first LDS barrier. The slices
still pass through LDS one at a time and use the original scale and
FMA order. The down projection keeps its 32-row by 32-token wave tile.

For resident prefill chunks longer than 64 tokens with a full expert
grid, both kernels distribute the work of busy experts across blocks.
Expert `e` starts at tile `e + floor(offset[e] / 64)`. Each block finds
its expert by binary search over the existing token offsets. The extra
slot per expert covers partial tiles without another prefix scan.
In a diagnostic run on the 4,096-token input, the busiest expert in
each layer received a median of 782.5 out of 1,024 tokens across 160
layer/chunk pairs. Smaller tiles alone increased prefill time with MTP
from 879 to 888 ms because each block still processed all its expert's
tiles in sequence.

At this stage the MMA test checked both wave shapes and both scale
layouts against 3,072 scalar products. To compare the GPU engines, run the
`--iq-reference` command above with a binary from `b2dc0581`.
Twelve new checks route every token to four experts at lengths 64, 65,
127, 128, 129 and 257, both resident and with a 1 MiB expert cache.
In an isolated HIP test, all 144 comparisons with the original kernels
matched bit for bit. These covered six IQ formats, mixed gate/up pairs,
partial rows, empty experts, remapped slots and up to 257 tokens per
expert.

With 256 experts, input width 2,048 and 512 output rows, the median
of nine isolated gate/up launches at 32 tokens per expert fell from
0.98 to 0.78 ms for IQ3_S and from 1.17 to 0.78 ms for IQ2_S. The
smaller tile can repeat weight decoding for busy experts. With exactly
96 tokens per expert, IQ3_S took 1.76 ms versus 1.59 ms before.

On the R9700 the resident IQ3_XXS benchmark gave these medians in
tokens per second. All six runs matched the 48 greedy IDs from
`b2dc0581`. Median decode rates varied by less than 0.7%.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 497.13 | 497.09 | 63.16 | 100.56 |
| 512 | 4,357.15 | 4,355.19 | 63.11 | 92.01 |
| 4,096 | 4,872.82 | 4,839.64 | 60.79 | 88.16 |

With MTP, median prefill time fell from 879 to 846 ms at 4,096 tokens
and from 124 to 118 ms at 512 tokens. At 41 tokens the median rose by
1.07 ms with MTP and 0.88 ms without it. These short prompts do not use
the new work distribution.

All 13 CTest targets and all 54 IQ comparisons passed on the R9700.
HIP syntax checks passed for gfx1030, gfx1100, gfx1151, gfx1200 and
gfx1201, including gfx1201 with native WMMA disabled.

With `ROCBLAS_USE_HIPBLASLT=0`, both builds produced identical bytes
for all 248,320 FP32 logits at 4,096 tokens. Only the 316 IQ dispatches
changed kernel or launch geometry, with summed time falling from
222.1 to 176.8 ms. Both builds generated token 1743.

With the default BLAS backend, gate/up fell from 148.4 to 117.1 ms
and down from 65.2 to 60.6 ms. IQ3_S gate/up used 120 VGPRs per lane
and 17,920 bytes of LDS per block, down from 184 and 23,552. All 24
compiled IQ variants used native INT8 WMMA with no scratch loads or
stores. The two traces also selected different kernels for 320 FP32
BLAS products and generated different first tokens (6374 and 1743).
Summed time across all 8,560 GPU dispatches rose from 818.9 to 821.9 ms
in these single captures. The resident medians above exclude profiling.

### Stable FP32 router products on gfx1201

The 4,096-token IQ3_XXS prompt at `86776eff` issued 320 FP32 SGEMMs.
Each of four 1,024-token chunks visits 40 MoE layers. Each layer
projects the same 2,048-wide hidden state onto 256 router scores and
one shared-expert gate. The BLAS tile choice affected both latency and
rounding. The resulting scores can change which experts run.

On gfx1201, prompt chunks longer than 128 tokens now use two fixed HIP
kernels for those shapes with GPU-resident, 16-byte-aligned FP32 weights.
One Wave32 block computes 32 tokens by 32 experts using 16 columns of
each operand in padded LDS. The shared gate assigns one thread per token.
Both accumulate in FP32, starting at column `64 * floor(token / 64)`
modulo 2,048 and wrapping at the end of each row. The token index is
local to the chunk. This matches the FMA order observed with the
64 × 64 × 16 BLAS tile on this machine. Short chunks, decode, other
shapes and other GPU targets retain their previous paths.

Set `TINTERO_QWEN4_RDNA4_ROUTER=0` before starting the process to
restore BLAS for both products. This also lets you reproduce the older
`ROCBLAS_USE_HIPBLASLT=0` comparisons above. With both variables set to
zero, the 4,096-token test restored all 320 SGEMMs and reproduced the
old override's logits byte for byte, including the greedy ID 1743.
The new path leaves backend selection for other BLAS products untouched.

The original HIP test `qwen4_router_fp32_test` compared all outputs with scalar
host FMA and checked for writes past partial tiles at ten lengths from
129 to 2,048 tokens. In a separate microbenchmark on the R9700 both
kernels matched the default hipBLAS results byte for byte at ten input
lengths. At 1,024 tokens the two launches together took 146 µs versus
303 µs for BLAS. At 2,048 tokens the 256-output kernel alone took
228 µs versus 208 µs, while the pair took 246 µs versus 353 µs.

All 14 Qwen4 CTest targets passed on the R9700. The engine and the new
test passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200
and gfx1201. In a separate synthetic test with width 2,048 and four
experts, the shared gate matched the previous engine and the opt-out
path at 128, 129, 191, 257 and 301 tokens. All 128 prompt logits and
eight greedy IDs matched, including a cached, windowed run. The BLAS
trace confirmed the switch between 128 and 129 tokens.

The resident IQ3_XXS benchmark reproduced all 48 greedy IDs from
`86776eff` at each length with and without MTP. Median throughput
in tokens per second over three measured requests follows.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 498.95 | 497.31 | 63.26 | 101.13 |
| 512 | 4,662.43 | 4,666.93 | 63.05 | 92.23 |
| 4,096 | 5,012.51 | 4,976.70 | 60.90 | 88.05 |

With MTP, median prefill time fell from 117.6 to 109.7 ms at 512 tokens
and from 846.3 to 823.0 ms at 4,096 tokens. Without MTP it fell from
117.5 to 109.8 ms and from 840.6 to 817.2 ms. Median decode rates
changed by less than 0.6% in every case.

In matched default-backend profiles without a logits dump, only the
320 FP32 launches changed kernel name or geometry out of 8,560.
Their summed time fell from 65.3 to 21.6 ms and total kernel time
from 821.9 to 774.9 ms. These are single captures. The first token
changed from 1743 to 6374, matching the unprofiled resident benchmark.

With MTP off, the 4,096-token `rocprofv3` captures with a logits dump
showed 160 router and 160 shared-gate launches with zero scratch.
Together they took 22.0 ms with the default backend and 22.1 ms with
`ROCBLAS_USE_HIPBLASLT=0`. The latter capture changed only those 320
kernel names or launch shapes out of 8,674 dispatches compared with
the same override at `86776eff`.

The default capture matched all 248,320 FP32 logits from the original
unprofiled engine. Both new captures generated token 6374. Switching
the global BLAS backend still changed the final logits (mean absolute
difference 0.432, 17 of 20 top IDs in common). Other FP16 and BF16
projections still use different BLAS kernels under the override.
When fed identical inputs in isolation, the two new kernels produced
identical bytes across both settings for all 1,554,336 output values.

### FP16 prefill projections on gfx1201

The 4,096-token profile at `82817cc7` spent 146.9 ms in FP16 BLAS
products. The largest recurrent input projection accounted for 49.7 ms.
An isolated sweep of 64 hipBLASLt candidates per shape at 512 and
1,024 tokens found no consistent improvement for that projection while
preserving all output bits. The mixer down projection also ran faster
with the existing BLAS kernel than with the WMMA variants tested.

The shared expert's Q8_0 down projection has 2,048 output rows and
512 input columns. On gfx1201 a wave now computes 64 rows by 16 tokens
using FP16 operands and FP32 accumulation. The conversions write both
operands directly into 16 × 16 tiles in the existing scratch buffers.
For each 16-token group the first K coordinate advances by 128 columns
modulo 512, matching the observed `MT128x16x32` reduction order.
This path needs a multiple of 16 tokens above 128, resident weights
and FP32 output. Windowed weight caching retains the BLAS projection.

For regular FP16 BLAS inputs, four lanes convert a contiguous Q8_0
block together, eight values per lane. The mixer activation also writes
the FP16 input of the up projection directly, skipping its separate
conversion. The last multiply must still round to FP32 before the FP16
cast. Combining the two into `v_fma_mixlo_f16` changed 520 out of
8,388,608 values in an isolated activation test and changed greedy
output on the real model. Keeping the FP32 intermediate in a register
preserved all test values. The unit test covers a rounding boundary
where the two instructions differ by one FP16 step.

Set `TINTERO_QWEN4_RDNA4_FP16=0` to disable these changes
and the shared projection together. Decode retains its previous path.

In an isolated comparison with the previous Q8_0 conversion and
hipBLAS, the shared projection matched bit for bit at twelve lengths
from 144 to 2,048 tokens. Including the operand conversions, the
1,024-token median fell from 108 to 66 µs. The HIP test
`qwen4_prefill_fp16_test` checks the ordinary conversion, a partial
block and the packed projection against a row-major WMMA reference
with independently converted inputs.

All 15 Qwen4 CTest targets passed on the R9700. The engine and the
new test passed HIP syntax checks for gfx1030, gfx1100, gfx1151,
gfx1200 and gfx1201, including gfx1201 with native WMMA disabled.
The R9700 binary uses native FP16 WMMA for the shared projection
and separate FP32 multiply and FP16 cast instructions for the mixer.

In a separate four-layer synthetic model with width 2,048 and a
512-wide Q8_0 shared projection, all 128 logits and eight greedy IDs
matched both `82817cc7` and the opt-out at 128, 129, 144, 256, 257 and
301 tokens. The last case used 160-token chunks. The BLAS trace showed
that only the first chunk used WMMA with resident experts. With an
8 MiB expert cache and a 320-token window both chunks retained BLAS.

The resident IQ3_XXS benchmark reproduced all 48 greedy IDs from
`82817cc7` at each length with and without MTP. Median throughput
in tokens per second over three measured requests follows.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 497.73 | 500.48 | 63.15 | 101.28 |
| 512 | 4,782.63 | 4,778.75 | 63.03 | 92.56 |
| 4,096 | 5,085.43 | 5,051.12 | 60.92 | 88.12 |

With MTP, median prefill time fell from 109.7 to 107.1 ms at 512 tokens
and from 823.0 to 810.9 ms at 4,096 tokens. Without MTP it fell from
109.8 to 107.1 ms and from 817.2 to 805.4 ms. The 41-token prompt does
not use these paths. Its median rose 0.20 ms without MTP and fell
0.52 ms with MTP. Decode throughput varied by less than 0.4%.

With MTP off, both 4,096-token profiles reproduced token 6374 and
all 248,320 FP32 logits matched byte for byte. Across 160 shared down
projections, summed GPU time fell from 14.27 to 9.96 ms, including
both operand conversions. The product fell from 9.32 to 4.33 ms,
weight conversion from 4.33 to 1.31 ms, and activation packing rose
from 0.63 to 4.31 ms. The mixer eliminated 320 FP16 casts that took
8.85 ms. Across all projections, Q8_0 weight conversion fell from
20.62 to 13.84 ms, including the shared weights counted above.
These are single profiler captures. The resident medians exclude
profiling and model loading.

### Four-stream mixer on gfx1201

The compact FP16 mixer uses two specialized kernels for prompt chunks
above 128 tokens with four streams of width 2,048. Set
`TINTERO_QWEN4_RDNA4_MIXER=0` to restore the previous mixer independently
of the FP16 projection switch. Decode and BF16 mixers keep their old paths.

The initial version used one block per stream for pending residual
updates. The grouped version below also supports one block per token.
It reads the old residual with non-temporal vector loads and writes the
updated value in place. Each wave finishes the eight partial sums in
the same order, so the block needs only one barrier. The last multiply
rounds to FP32 before the FP16 cast, as in the mixer activation.

The reduction computes two columns per lane and writes both the FP32
hidden state and the FP16 input of the next projection. It only does
this when the existing FP16 cache can hold the entire chunk. On first
use or after a chunk size increase, the regular projection can still
allocate the cache on demand. The mixer allocates no extra VRAM.

In an isolated test including both hipBLAS products and the following
FP16 conversion, the median for 1,024 tokens fell from 340 to 317 µs.
Changing only RMSNorm took 328 µs and changing only the reduction took
325 µs. A repeat of the original path took 337 µs. The R9700 binary
uses one workgroup barrier in RMSNorm and no scratch loads or stores
in either kernel.

All 16 Qwen4 CTest targets passed on the R9700. The new
`qwen4_mixer_test` compares the residual, normalized streams, hidden
state and FP16 cache bit for bit with scalar references at 257 tokens,
including an all-zero stream. The engine and test passed HIP syntax
checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201, including
gfx1201 with native WMMA disabled.

On a four-layer synthetic model of width 2,048, all 128 logits and
eight greedy IDs matched both `20085571` and the opt-out at 128, 129,
257 and 301 tokens. The last case used a split GGUF, 160-token chunks,
a 320-token window and an 8 MiB expert cache.

On the resident IQ3_XXS model, all 48 greedy IDs matched `20085571`
at each length with and without MTP. The table shows median tokens
per second from three warm requests with prefix reuse disabled.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 496.73 | 496.75 | 63.26 | 101.27 |
| 512 | 4,833.61 | 4,829.55 | 63.04 | 92.49 |
| 4,096 | 5,122.47 | 5,091.86 | 60.70 | 88.05 |

At 4,096 tokens, median prefill time fell from 805.4 to 799.6 ms
without MTP and from 810.9 to 804.4 ms with MTP. At 512 tokens both
modes saved 1.1 ms. The 41-token prompt bypasses the new kernels.
Its median rose 0.17 ms without MTP and 0.62 ms with MTP. Decode
throughput varied by less than 0.4%.

With MTP off, both 4,096-token profiles produced token 6374 and all
248,320 FP32 logits matched byte for byte. Of 320 mixer calls, 312
used the new RMSNorm and 319 wrote the FP16 cache directly. Summed
RMSNorm time fell from 37.06 to 36.89 ms. Reduction rose from 12.10
to 12.58 ms, but the separate hidden-state conversions fell from
6.76 to 0.10 ms. Together these steps fell from 55.92 to 49.57 ms.
Across the entire model, summed kernel time rose from 746 to 762 ms
in these single captures as other kernels ran slower. The end-to-end
prefill medians above were measured without the profiler.

### Recurrent convolution and WY preparation on gfx1201

These optimizations apply to prompt chunks of at least 32 tokens
with 128-wide recurrent heads. Decode and speculative verification
keep their existing kernels. Set `TINTERO_QWEN4_RDNA4_RECURRENT=0`
to restore both previous paths.

For merged QKV and gate projections with four convolution taps, one
wave processes four tokens of a single head. It reuses seven input
rows and the same weights across all four outputs. Only the first
tile reads the history ring. The separate state update still runs
after all readers finish. The wave applies SiLU and normalizes Q and K
in registers before writing the output. V keeps the SiLU result.
This fusion also works with `TINTERO_QWEN4_NO_WY=1`.

During WY preparation, each wave stages one row at a time, four
adjacent values per lane. Wave zero solves the 32 × 32 unit triangular
system with one column per lane. Keeping that column in registers
lets the other waves start staging K and V immediately. Shared memory
per workgroup falls from 28,800 to 24,576 bytes.

The final FMA of each inverse entry must round to FP32 before the FP16
cast. In a 1,024-token trial, omitting this rounding changed 277 entries
of W and 101 of U. The HIP test `qwen4_recurrent_test` includes a case
where direct rounding selects the next FP16 value above 0.125. It
compares the full inverse with a CPU FP32 solve and checks all four
ring positions, partial tiles and a zero head against separate GPU
convolution and normalization kernels.

In isolated comparisons with `5090f411`, the fused output and all six
WY outputs matched bit for bit at 22 lengths from 32 to 2,048 tokens.
At 1,024 tokens, median convolution plus normalization time fell from
176 to 67 µs and WY preparation from 302 to 181 µs. At 512 tokens the
same measurements fell from 84 to 29 µs and from 151 to 102 µs.

All 17 Qwen4 CTest targets passed on the R9700. The engine and the
new test passed HIP syntax checks for gfx1030, gfx1100, gfx1151,
gfx1200 and gfx1201, including gfx1201 with native WMMA disabled.
The R9700 binary uses five workgroup barriers in WY preparation,
down from six, and no scratch loads or stores in either new kernel.

On the four-layer synthetic model, all 128 FP32 logits and 16 greedy
IDs matched both `5090f411` and the opt-out in 13 cases. These covered
merged and separate projections, lengths around 32 and 64 tokens,
301 tokens in multiple chunks, a split GGUF with an 8 MiB expert cache
and a run with WY disabled.

On the resident IQ3_XXS model, all 48 greedy IDs matched `5090f411`
at each length with and without MTP. The table shows median tokens
per second from three warm requests with prefix reuse disabled.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 504.68 | 503.23 | 63.22 | 101.37 |
| 512 | 4,939.46 | 4,955.19 | 62.90 | 92.64 |
| 4,096 | 5,274.85 | 5,234.57 | 60.81 | 88.15 |

At 4,096 tokens, median prefill time fell from 799.6 to 776.5 ms
without MTP and from 804.4 to 782.5 ms with MTP. At 512 tokens the
savings were 2.3 and 2.7 ms respectively. Decode throughput varied
by less than 0.3%.

With MTP off, both 4,096-token profiles produced token 6374 and all
248,320 FP32 logits matched byte for byte. Across 120 calls, WY
preparation fell from 38.16 to 24.72 ms. The previous convolution
and L2 normalization took 21.21 and 3.65 ms respectively. The fused
kernel took 13.96 ms, eliminating 120 launches. Together these steps
fell from 63.02 to 38.68 ms (38.6%). These are summed GPU times from
single captures. The resident medians above exclude profiling.

### IQ expert down projection and reduction on gfx1201

With eight routed experts, a 1,024-token chunk produces 64 MiB of
FP32 expert outputs before the weighted sum. The R9700 now projects
1,024 columns at a time and reduces them immediately, reusing 32 MiB
of slot storage. Only the slot matrix is packed. The weights retain
their full stride between experts, including cached experts with
remapped slots. The shared expert and final output retain their
2,048-column stride.

The specialized reduction handles two columns per lane. It accumulates
the eight routed products in routing order and adds the gated shared
expert last, all with FP32 FMA. It applies to IQ × Q8 prompt projections
from 512 to 2,048 features with eight routes. The following sizes
balance the smaller working set against the extra kernel launches.

| Tokens in chunk | Columns per projection | Passes |
| ---: | ---: | ---: |
| 128–703 | 2,048 | 1 |
| 704–1,791 | 1,024 | 2 |
| 1,792 and above | 512 | 4 |

Shorter chunks, decode, verification and the windowed MoE path keep
the general reduction. Set `TINTERO_QWEN4_RDNA4_MOE_DOWN=0` to restore
the full-width projection and general reduction. The gfx1201 INT8 WMMA
down kernel also uses a compile-time launch bound of `(256, 12)` in
both modes. Gate/up retains its previous launch bound.

In isolated tests with recorded expert counts and random operands,
the output matched `0255a0d3` bit for bit for all six IQ formats at
512 and 1,024 tokens. A second test remapped expert slots and scaled
the counts from layer 16 to 13 lengths from 128 to 2,048 tokens.
With IQ3_S weights, median projection plus reduction time over 17
launch sequences fell from 321 to 286 µs at 512 tokens, from 514 to
442 µs at 1,024 tokens and from 911 to 750 µs at 2,048 tokens.

All 18 Qwen4 CTest targets passed on the R9700. The new
`qwen4_moe_down_test` compares all three stripe widths with a scalar
FP32 reference using shuffled bucket positions. The engine and test
passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and
gfx1201, including gfx1201 with native WMMA disabled. The R9700 binary
uses native INT8 WMMA in all six IQ down kernels and no scratch loads
or stores in these kernels or the three reductions.

On a four-layer synthetic model with 12 experts and eight routes,
all 128 FP32 logits and eight greedy IDs matched `0255a0d3` in 11
comparisons. These included 127/128, 703/704 and 1,791/1,792 tokens,
1,825 tokens in two chunks and a split GGUF with a 40 MiB expert cache.
The opt-out also matched at 128, 704 and 1,792 tokens and in the
cached case.

With the resident IQ3_XXS model, all 48 greedy IDs matched
`0255a0d3` at each length with and without MTP. The table shows
median tokens per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 498.43 | 501.76 | 63.24 | 101.30 |
| 512 | 5,000.34 | 4,972.71 | 63.06 | 92.52 |
| 4,096 | 5,306.57 | 5,282.92 | 60.65 | 88.10 |

At 4,096 tokens, median prefill time fell from 776.5 to 771.9 ms
without MTP and from 782.5 to 775.3 ms with MTP. At 512 tokens it
fell by 1.26 and 0.36 ms respectively. The 41-token prompt uses the
general reduction. Its median rose by 1.02 ms without MTP and 0.24 ms
with MTP. Decode throughput varied by less than 0.3%.

With MTP off, both 4,096-token profiles generated token 6374 and all
248,320 FP32 logits matched byte for byte. The two stripes doubled
both launch counts from 160 to 320. Summed projection time rose from
60.04 to 60.59 ms, while the reduction fell from 19.26 to 9.14 ms.
Together they fell from 79.30 to 69.73 ms (12.1%). IQ3_S down used
96 VGPRs per lane, down from 144. These are single profiler captures.
The resident medians above exclude profiling and model loading.

In further 1,024-token replays, precomputing the expert for each
tile, decoding two weight slices together and loading both activation
scales at once all failed to improve combined time consistently.

### IQ gate/up activation scales and LDS layout on gfx1201

The native INT8 WMMA gate/up kernel stages only the FP16 scale from
each Q8_1 record. The IQ products never use the other half, which
holds the scaled sum. Each of the two K32 groups has 64 consecutive
scales in LDS, so a half-wave can load its eight scales together.
Weights and activations use 72 bytes per row instead of 80, including
eight bytes of padding for the WMMA operand reads. Odd rows have
eight-byte alignment. The 16-byte activation copies use `memcpy` to
respect that alignment. At this stage the down projection still used
its original layout.

This version of the MMA test checked 6,144 scalar products across both
scale layouts, all four 16-token gate/up offsets and the 32-token down
tile. In an isolated comparison with `7356956b`, the FP16 outputs
matched bit for bit in 54 cases across six IQ types and 12 mixed
gate/up pairs. Cases included empty experts, partial rows, remapped
slots, active lists and up to 257 tokens per expert. With these small
matrices (64–131 output rows), median time over 31 launches fell
in 42 cases, was unchanged in one and rose by at most 0.8 µs in 11.

With random operands and the recorded layer 16 expert counts for
1,024 tokens, median gate/up time over 17 launches fell by 9.8–13.7%
across the six IQ types. IQ3_S went from 740 to 668 µs and IQ2_S
from 804 to 713 µs. Both improved at all 15 lengths tested by scaling
the counts from 128 to 2,048 tokens. These timings exclude routing
and the down projection.

All 18 Qwen4 CTest targets passed on the R9700. The engine and MMA
test passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200,
gfx1201 and gfx1201 with `QWEN4_NO_RDNA4_WMMA`. All 18 gate/up
specializations in the gfx1201 binary use native INT8 WMMA with
no scratch loads or stores. All 54 `--iq-reference` comparisons
against `7356956b` matched on eight greedy IDs and all 128 FP32
logits per case, including resident and cached experts.

On the resident IQ3_XXS model, all 48 greedy IDs matched `7356956b`
at each length with and without MTP. The table shows median tokens
per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 500.34 | 502.60 | 63.32 | 101.22 |
| 512 | 5,072.72 | 5,047.12 | 63.06 | 92.37 |
| 4,096 | 5,394.34 | 5,356.97 | 60.88 | 88.20 |

At 4,096 tokens, median prefill time fell from 771.9 to 759.3 ms
without MTP and from 775.3 to 764.6 ms with MTP. At 512 tokens it
fell by 1.46 and 1.52 ms respectively. The 41-token prompt bypasses
the tiled gate/up path. Decode throughput varied by less than 0.4%.

The two 4,096-token profiler captures with MTP off generated token
6374 and matched byte for byte on all 248,320 FP32 logits. Across
156 IQ gate/up launches, summed GPU time fell from 117.97 to
104.15 ms (11.7%). LDS per block fell from 17,920 to 16,128 bytes.
IQ3_S used 112 VGPRs per lane instead of 120, and IQ2_S used 120
instead of 128. These single captures are separate from the resident
medians above.

### Shared IQ activation layout for down and gate/up on gfx1201

The native INT8 WMMA down kernel now uses the same 72-byte rows and
two contiguous groups of 64 FP16 activation scales as gate/up. Both
kernels call the same loader. Each set of four threads copies one
64-byte row and zeroes it for an inactive token. Down still processes
32 tokens per wave. The stripe sizes, expert reduction and FP32 FMA
order are unchanged.

The MMA test uses the production loader with 64 and 37 live tokens.
It checks 16,384 outputs including padding, both wave shapes and both
weight scale layouts. In a separate comparison against `da921109`, all
54 isolated down cases matched bit for bit across six IQ types, with
partial rows, empty experts, active lists and remapped slots.

In a replay with random operands, each layer used its recorded expert
counts and down weight format. Each timing includes the projection
and eight-expert reduction. The sum of 17-run medians for the 160
layer calls in four 1,024-token chunks fell from 66.80 to 64.18 ms
(3.9%). For one 512-token chunk it fell from 12.01 to 11.31 ms (5.8%).
All 200 outputs matched bit for bit. A separate sweep with scaled
layer 16 counts from 128 to 2,048 tokens improved 37 of 42 cases.
The largest slowdown was 1.1% for IQ2_S at 1,792 tokens.

All 18 Qwen4 CTest targets passed on the R9700. The engine and MMA
test passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200
and gfx1201, including gfx1201 with native WMMA disabled. The six
down and 18 gate/up specializations in the gfx1201 binary use native
INT8 WMMA with no scratch loads or stores. All 54 `--iq-reference`
comparisons against `da921109` passed with bitwise matching logits
and identical greedy IDs.

A 2,048-wide synthetic model with eight routes matched `da921109` on
eight greedy IDs and all 128 FP32 logits in 11 cases. These covered
both sides of the 704 and 1,792-token stripe thresholds, multiple
chunks and a 40 MiB expert cache. Four additional cases matched with
`TINTERO_QWEN4_RDNA4_MOE_DOWN=0` for the full-width projection.

On the resident IQ3_XXS model, all 48 greedy IDs matched `da921109`
at each length with and without MTP. The table shows median tokens
per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 500.71 | 504.65 | 63.35 | 101.08 |
| 512 | 5,086.99 | 5,088.15 | 63.14 | 92.45 |
| 4,096 | 5,410.52 | 5,375.67 | 60.93 | 88.25 |

At 4,096 tokens, median prefill time fell from 759.31 to 757.04 ms
without MTP and from 764.61 to 761.95 ms with MTP. At 512 tokens it
fell by 0.28 and 0.82 ms respectively. Decode throughput varied by
less than 0.2%. Differences below 1% in three runs are small enough
that run-to-run variation may affect the comparison.

Both 4,096-token profiler captures with MTP off generated token 6374
and matched on all 248,320 FP32 logits byte for byte. Across 320 IQ
down launches, summed GPU time fell from 60.39 to 58.52 ms (3.1%).
LDS per block fell from 17,920 to 16,128 bytes. These are single
captures. Gate/up rose from 104.15 to 105.80 ms and the sum across
all kernels rose from 711.36 to 717.19 ms. In a separate gate/up
replay with the same recorded counts and alternating launch order,
all 195 cases matched bit for bit. The sum of medians fell by 0.6%
at 1,024 tokens and 0.8% at 512. The resident medians above exclude
profiling and model loading.

### One query per block for FP16 Flash Attention on gfx1201

For FP16 KV and 256-wide heads, each 128-thread block handles one
query and one KV head. It keeps up to eight query heads in LDS. Four
lanes read a contiguous 64-byte segment of a key and exchange pairs
of FP16 elements within the quad. Each wave computes online softmax
for two heads over 32 keys. All heads reuse the same value loads.

The two scans preserve distinct FP32 summation orders. Dense attention
adds sixteen K16 products in sequence. Selected attention sums the
two 128-element halves independently before adding them. This choice
applies to the entire chunk, including contiguous rows before the
first indexed row. Other head sizes, Q8 and Q4 KV, decode and other
GPU targets retain their previous paths.

In isolated comparisons against `f218ba45`, all 114 dense and 226
selected cases matched bit for bit with one to eight query heads per
KV head. A further 31 tests used sorted pools of four tokens and
partial tails. All outputs matched. With eight query heads per KV
head, the median of 17 dense launches for 1,024 queries with 1,024
prior tokens fell from 3.41 to 2.33 ms. The selected median with
2,048 prior tokens fell from 3.64 to 3.31 ms.

At longer contexts the result depends on the KV working set. In a
separate test with 1,024 queries, eight query heads per KV head and
up to 2,051 visible keys, the selected kernel took 3.61 vs 3.62 ms
at 32,768 prior tokens and 4.87 vs 6.69 ms at 131,072. At 65,536,
varying the head ratio from one to eight gave changes from 4.1%
faster to 1.2% slower. These are medians of six batches of 21 launches
per version, alternating the order. The inputs were synthetic.

All 18 Qwen4 CTest targets passed on the R9700. The engine passed
HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201,
including gfx1201 with `QWEN4_NO_RDNA4_WMMA`. Both specializations
use `v_dot2_f32_f16` and quad broadcasts, with no scratch loads or
stores in the gfx1201 binary.

All 44 `--flash-reference` comparisons against `f218ba45` matched on
eight greedy IDs and all 128 FP32 prompt logits per case with the
default BLAS settings. The eight new cases use one or seven query
heads per KV head. Both leave one head pair partially occupied.
Lengths 67 and 68 straddle the switch from dense to selected attention.

On the resident IQ3_XXS model, all 48 greedy IDs matched `f218ba45`
at each length with and without MTP. The table shows median tokens
per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 501.16 | 507.50 | 63.06 | 101.25 |
| 512 | 5,188.01 | 5,160.04 | 62.84 | 92.43 |
| 4,096 | 5,533.19 | 5,480.30 | 60.49 | 87.96 |

At 4,096 tokens, median prefill time fell from 757.04 to 740.26 ms
without MTP and from 761.95 to 747.41 ms with MTP. The three new
times ranged from 739.71 to 741.78 ms without MTP and from 745.68 to
773.00 ms with MTP. At 512 tokens, the medians fell by 1.96 and
1.40 ms respectively. Decode throughput varied by less than 0.8%.

In separate 4,096-token profiles with MTP off, both binaries generated
token 6374 and all 248,320 FP32 logits matched byte for byte. Across
20 launches per scan, dense time fell from 47.30 to 29.88 ms (36.8%)
and selected time from 67.62 to 63.14 ms (6.6%). Combined time fell
from 114.92 to 93.02 ms (19.1%). The dense kernel went from 248 to
96 VGPRs per lane and the selected kernel from 128 to 104. Both now
use 6,752 bytes of LDS per block, down from 40,832 for dense and up
from 2,784 for selected. These are single profiler captures. The
resident medians above exclude profiling and model loading.

### Direct FP16 dot products in the gfx1201 WY scan

The second WY pass still assigns each 128-thread block 32 value rows
of a 128-wide FP32 state. On gfx1201 each lane reads 16 consecutive
half values from LDS and reuses the same state fragment for both
`S @ W^T` and `S @ Qs^T`. It computes four adjacent value rows for
two tokens. Once all lanes have finished those products, the block
reuses the W and Q storage for transposed keys. The state update
uses four rows and eight columns per lane.

To match the previous `mma16816` emulation, each 16-element dot
product starts at zero and consumes pairs in order 0, 4, 1, 5, 2, 6,
3, 7. Only the first 16-token contribution is fused with state decay.
Rounding the decay separately changed the final state in isolated
tests. The preparation pass, other GPU targets and decode are unchanged.

Against `588edf11`, the isolated scan matched every output and final
state bit at 24 lengths from 32 to 4,096 tokens, starting with nonzero
FP32 states. The new `qwen4_recurrent_test` case uses a scalar GPU
reference for two heads and 65 tokens. It also checks the untouched
output rows past the last token.

In a separate timing sweep, the new scan was faster in all 25 cases
with 4, 16, 32, 48 or 64 value heads and 32, 41, 128, 512 or 1,024
tokens. The table shows median microseconds per launch at 32 heads.
Each version ran 12 batches of 21 launches, alternating the order.
The inputs were synthetic.

| Tokens | Previous scan (µs) | Direct scan (µs) |
| ---: | ---: | ---: |
| 32 | 17.20 | 11.76 |
| 41 | 28.41 | 18.15 |
| 128 | 51.26 | 31.37 |
| 512 | 187.15 | 110.40 |
| 1,024 | 357.00 | 197.07 |

All 18 Qwen4 CTest targets passed on the R9700. The engine passed HIP
syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201,
including gfx1201 with `QWEN4_NO_RDNA4_WMMA`. The gfx1201 scan has
four workgroup barriers, no cross-lane `ds_bpermute` instructions
and no scratch loads or stores.

The two engines matched all 128 FP32 prompt logits byte for byte
and all 16 greedy IDs in 14 synthetic model comparisons. These
covered lengths one below, at and one above 32, 64, 128 and 256
tokens, plus 301 tokens split into 64- or 128-token prefill chunks.

On the resident IQ3_XXS model with FP16 KV, all 48 greedy IDs matched
`588edf11` at each length with and without MTP. The table shows median
tokens per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 506.71 | 507.16 | 62.89 | 101.27 |
| 512 | 5,302.51 | 5,289.20 | 62.98 | 92.35 |
| 4,096 | 5,700.13 | 5,658.10 | 60.91 | 88.08 |

At 4,096 tokens, median prefill time fell from 740.26 to 718.58 ms
without MTP and from 747.41 to 723.92 ms with MTP. The three new
times ranged from 717.06 to 745.47 ms without MTP and from 723.58
to 724.38 ms with MTP. At 512 tokens, throughput rose by 2.21% and
2.50% respectively. At 41 tokens with MTP, prefill took 0.055 ms
longer. Decode throughput varied by less than 0.7% across all cases.

Separate 4,096-token profiles with MTP off generated token 6374 and
matched all 248,320 FP32 logits byte for byte. Across 120 calls, the
scan fell from 51.04 to 26.81 ms (47.5%). Both versions used 184
VGPRs per lane and zero scratch. LDS per block rose from 25,088 to
31,232 bytes. Summed GPU time across all 8,116 launches fell from
694.60 to 667.23 ms. These are single profiler captures. The resident
medians above exclude profiling and model loading.

### Grouped mixer RMSNorm on gfx1201

For FP16 prefill chunks of 512 through 1,024 tokens, one 256-thread
block normalizes all four 2,048-wide streams of a token. Each lane
reads eight values from the preceding block once and applies the four
scatter weights. It loads gamma early and writes the updated FP32
residual alongside the FP16 normalization. Each stream has its own
eight partial sums in LDS. The four reductions keep the previous
summation order and share a single workgroup barrier.

The range applies to each prefill chunk, so a 4,096-token prompt
split into four 1,024-token chunks uses the grouped path. The earlier
one-stream schedule remains available outside this range. In two
preliminary trials, grouping increased the full mixer median by
2–4% at 256 tokens and 0.3–0.5% at 2,048. Decode, BF16 and the
`TINTERO_QWEN4_RDNA4_MIXER=0` opt-out are unchanged.

The following isolated measurements compare `dfbb1877` with the
final dispatch on the R9700. The mixer includes both hipBLAS
projections, Q8 weight conversion, activation and the final reduction.
Each pair alternated launch order, with a 64 MiB copy followed by a
write to the block output before timing. Times are medians in µs
over 13 batches of 12 calls after warm-up.

| Tokens | RMSNorm before | RMSNorm after | Mixer before | Mixer after |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 69.22 | 65.18 | 186.42 | 182.82 |
| 513 | 69.02 | 65.39 | 188.38 | 184.47 |
| 640 | 82.72 | 78.39 | 235.24 | 230.47 |
| 768 | 98.05 | 94.54 | 258.87 | 256.63 |
| 896 | 115.25 | 111.24 | 292.69 | 288.51 |
| 1,024 | 130.60 | 126.57 | 320.61 | 315.46 |

All 18 Qwen4 CTest targets passed on the R9700. The expanded
`qwen4_mixer_test` checks the residual, normalized streams, hidden
state and packed FP16 cache bit for bit at 257, 511, 512, 513,
1,024 and 1,025 tokens, including one all-zero stream per case.
The engine and test passed HIP syntax checks for gfx1030, gfx1100,
gfx1151, gfx1200 and gfx1201. The engine also passed with native
WMMA disabled on gfx1201. In the R9700 binary the grouped kernel
uses 18 `global_load_b128` instructions per lane for four streams,
down from six per lane in each of four blocks. Both variants have
one barrier per block and no scratch loads or stores.

On a four-layer synthetic model of width 2,048, all 128 FP32 prompt
logits and eight greedy IDs matched both `dfbb1877` and the opt-out
at 128, 129, 257, 511, 512, 513, 768, 1,024, 1,025 and 1,091 tokens.
The last case used a split GGUF, 576-token chunks, a 1,152-token
window and an 8 MiB expert cache.

On the resident IQ3_XXS model with FP16 KV, all 48 greedy IDs matched
`dfbb1877` at each length with and without MTP. These are medians in
tokens per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 506.65 | 507.60 | 63.25 | 101.31 |
| 512 | 5,331.72 | 5,298.23 | 63.05 | 91.82 |
| 4,096 | 5,709.93 | 5,666.76 | 60.84 | 88.13 |

At 4,096 tokens, median prefill time fell from 718.58 to 717.35 ms
without MTP and from 723.92 to 722.81 ms with MTP. The three new
times ranged from 717.01 to 719.33 ms without MTP and from 722.15
to 723.48 ms with MTP. The median gains are small relative to
run-to-run variation. At 512 tokens, the medians fell by 0.53 and
0.17 ms respectively. The 41-token prompt bypasses grouped RMSNorm.
Decode throughput varied by less than 0.6%.

Separate 4,096-token profiles with MTP off generated token 6374 and
matched all 248,320 FP32 logits byte for byte. Across 312 affected
calls, RMSNorm fell from 36.51 to 34.09 ms (6.6%). The grouped
kernel used 88 VGPRs per lane and 128 bytes of LDS per block, up
from 24 and 32 respectively. In these single captures, summed GPU
time over 8,116 launches rose from 667.23 to 674.22 ms. The IQ gate/up
and Flash Attention kernels each took about 2 ms longer. The resident
medians above exclude profiling and model loading.

### Prefetching the FP32 router on gfx1201

The 256-expert router stages a 16-column tile in LDS and issues the
loads for the next tile before computing the current one. The final
iteration skips the lookahead. Unrolling eight columns at a time
keeps the original order of all 2,048 FP32 FMAs, including the
starting column that rotates every 64 tokens.

The prefetch schedule runs on chunks of 129 through 512 tokens and
larger multiples of 512. Each 512 tokens launch 128 Wave32 blocks.
The earlier schedule performed better at several lengths with a
partial group after the first 128 blocks, including 513 and 1,025,
so those chunks keep it. The shared gate, short prompts, decode,
other GPU targets and `TINTERO_QWEN4_RDNA4_ROUTER=0` are unchanged.

The expanded `qwen4_router_fp32_test` checks both products against
scalar host FMA at 14 lengths through 2,049 tokens. It checks all
scores bit for bit and guards the output past each partial tile.
An additional cancellation case makes expert 1 win for tokens
0–63, expert 0 for 64–127 and expert 1 again at 128. A change to
the accumulation order can flip the winner on identical input rows.

The isolated comparison against `0d4060ea` used identical random
operands and checked all router scores byte for byte. Before each
timed launch, a 64 MiB copy displaced cached data and another copy
refreshed the hidden state. Times are median µs per launch over 21
batches of 12 calls after warm-up, alternating the order. The table
includes lengths on both sides of the dispatch boundaries.

| Tokens | Previous | New | Prefetch |
| ---: | ---: | ---: | :--- |
| 129 | 58.42 | 47.73 | Yes |
| 256 | 59.14 | 50.05 | Yes |
| 511 | 67.06 | 56.16 | Yes |
| 512 | 66.57 | 55.62 | Yes |
| 513 | 80.48 | 82.82 | No |
| 768 | 83.97 | 83.59 | No |
| 1,024 | 111.29 | 102.88 | Yes |
| 1,025 | 138.80 | 142.24 | No |
| 1,536 | 152.96 | 144.18 | Yes |
| 2,048 | 199.82 | 191.27 | Yes |
| 2,049 | 212.40 | 210.50 | No |

All 18 Qwen4 CTest targets passed on the R9700. The engine and router
test passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200
and gfx1201. The engine also passed with native WMMA disabled on
gfx1201. The R9700 disassembly shows the next eight 128-bit loads
before the current tile's FP32 FMAs. Neither schedule spills to scratch.

On a synthetic single-layer model with width 2,048 and 256 experts,
the two engines matched all 128 FP32 prompt logits byte for byte
and all eight greedy IDs at 128, 129, 191, 257, 512, 1,024, 1,025
and 1,091 tokens. The last case used 576-token chunks and a
1,152-token window.

On the resident IQ3_XXS model with FP16 KV, all 48 greedy IDs matched
`0d4060ea` at each length with and without MTP. The table shows median
tokens per second over three warm requests without prefix reuse.

| Input tokens | Prefill, MTP off | Prefill, MTP on | Decode, MTP off | Decode, MTP on |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 503.22 | 504.62 | 62.96 | 101.29 |
| 512 | 5,318.93 | 5,329.00 | 63.05 | 92.47 |
| 4,096 | 5,710.38 | 5,674.36 | 60.85 | 88.22 |

At 4,096 tokens, median prefill time fell from 717.35 to 717.29 ms
without MTP and from 722.81 to 721.84 ms with MTP. The new times
ranged from 715.11 to 719.20 ms without MTP and from 721.30 to
722.85 ms with MTP. The changes are small relative to run-to-run
variation. At 512 tokens, throughput fell 0.24% without MTP and rose
0.58% with MTP. The 41-token prompt bypasses the router specialization.
Decode rates varied by less than 0.8%.

Separate 4,096-token profiles with MTP off generated token 6374 and
matched all 248,320 FP32 logits byte for byte. Across 160 calls the
router fell from 19.35 to 17.74 ms (8.3%). Register use fell from
216 to 200 VGPRs per lane. LDS stayed at 4,608 bytes per block.
Summed GPU time across 8,116 launches fell from 674.22 to 664.24 ms.
Other kernels also ran faster in these single captures. The resident
medians above exclude profiling and model loading.

### Long prompts on gfx1201

For buffered PLE reads on gfx1201 with resident layers and experts, the
engine uses the host row cache and overlaps reads for the next window
with GPU work for the current one. Each window holds one chunk in this
configuration. The initial gather reads on demand. The worker starts
after the gather and joins before the next window. This avoids launching
another worker to hash and look up the same rows at the next window's
start. The GPU still determines which rows to consume. A miss or a
failed prefetch goes through the synchronous reader.

The default packed row budget is 32 MiB plus the index. Setting only
`TINTERO_QWEN4_PLE_READ_AHEAD=0` restores uncached synchronous reads.
Explicit [PLE settings](README.md#overlapping-ple-reads-across-prompt-windows),
direct I/O, mapped PLE tables and expert-cache runs keep their previous policies.

On the R9700, two 32,768-token inputs replaced the repeated text in
the resident benchmark with source code. The prefixes started at token
offsets 0 and 35,000 in the first 250,000 characters of
`src/qwen4/gpu_engine.cu` from `50c6a386`. Both ended with the same
Spanish chat. Each process loaded IQ3_XXS with MTP off, FP16 KV, a
262,144-token context and no prefix reuse, then warmed up at 4,096 tokens.
The manual run used the original binary with both PLE read-ahead and
next-window reads enabled. The last run includes the FP16 changes below.

| 32K code, prefill seconds | First A | Repeat A¹ | First B | Repeat B | Read calls, repeat A¹ |
| --- | ---: | ---: | ---: | ---: | ---: |
| `50c6a386` | 20.94 | 6.73 | 9.39 | 6.69 | 271,218 |
| Manual prefetch | 9.79 | 6.59 | 6.70 | 6.61 | 50,323 |
| Automatic prefetch | 12.72 | 6.56 | 6.91 | 6.59 | 48,622 |

¹ Mean of two repeats. The other columns are single observations.
Read calls are changes in the engine's Linux `/proc/PID/io` `syscr`
counter over the full request, including decode. They include reads
served from the OS cache. Physical reads on the first A request were
474, 168 and 221 MiB respectively. The OS cache was uncontrolled,
so first-pass times cannot isolate the effect of prefetching.
All three configurations produced the same 48 greedy IDs for each input.

### FP16 weight conversion for long rows on gfx1201

The IQ4_XS prefill kernel expands one 256-weight block per wave.
Each group of four lanes shares one signed scale. Each lane unpacks
eight consecutive values, applies the original IQ4_NL lookup and
stores eight halves in row-major order. For Q4_K, Q5_K and Q6_K,
the existing kernel processes compact rows wider than 1,024 and
divisible by 1,024 as independent 1,024-weight segments. Each segment
contains four complete quantization blocks. Padded rows keep the
original stride. Set `TINTERO_QWEN4_RDNA4_FP16=0` to disable these
changes along with the other gfx1201 FP16 specializations.

In an isolated comparison with the previous GPU kernel, all FP16
bits matched on random inputs for 12,288 × 2,048, 8,192 × 2,048 and
2,048 × 4,096 matrices (rows × columns). The table shows microseconds
per launch, using the median of 12 batches of 41 launches each,
alternating the order across batches.

| Format | 12,288 × 2,048 before | After | 2,048 × 4,096 before | After |
| --- | ---: | ---: | ---: | ---: |
| IQ4_XS | 81.36 | 39.11 | 37.10 | 15.13 |
| Q4_K | 46.06 | 44.50 | 20.76 | 16.30 |
| Q5_K | 50.78 | 49.77 | 22.33 | 18.00 |
| Q6_K | 74.03 | 69.61 | 20.90 | 16.49 |

The IQ4_XS unit test checks all 64 scales, signed block multipliers
and a final partial workgroup against a CPU reference. A separate GPU
comparison on those 65,792 weights also matched the old kernel bit for
bit, including zero signs. All 18 Qwen4 CTest targets passed. The engine
passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200, gfx1201
and gfx1201 with native WMMA disabled. On IQ3_XXS with MTP off, the
4,096-token prompt matched all 248,320 FP32 logits from `50c6a386`.

### QSA profile at 128K on gfx1201

One `rocprofv3 --kernel-trace -f csv` capture used `987d18fa`, the IQ3_XXS
model, FP16 KV, a 262,144-token context and the repeated 131,072-token
prompt with MTP and prefix reuse disabled. `TINTERO_QWEN4_PROFILE=1`
synchronizes stages. The engine generated one token (6374). With
`TINTERO_QWEN4_DUMP_LOGITS`, all 248,320 FP32 prompt logits matched
the unprofiled run of this build byte for byte.

The trace contains 273,212 dispatches in total. In dispatch ID order,
each `embed_broadcast_kernel` starts a 1,024-token chunk. For each of
11,400 reductions (`qsa_relu_sum_heads_kernel`), the preceding hipBLAS
kernel scores pooled keys. For each of 1,260 `qsa_q_norm_rope_kernel`
launches the preceding hipBLAS kernel projects index queries. Other
QSA time below combines that projection, normalization with RoPE and
pool updates. Flash Attention includes dense and selected launches.

| Input range | Pool scores (ms) | Head reduction (ms) | Top-k (ms) | Other QSA (ms) | Flash Attention (ms) | All kernels in range (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0–32K | 36.99 | 34.06 | 94.40 | 20.25 | 1,071.91 | 5,682.78 |
| 32–64K | 74.65 | 86.06 | 277.35 | 21.55 | 1,065.39 | 5,966.63 |
| 64–96K | 194.89 | 124.97 | 574.39 | 21.55 | 1,066.15 | 6,417.74 |
| 96–128K | 321.80 | 162.66 | 958.79 | 21.60 | 1,040.86 | 6,930.68 |

These are summed GPU kernel durations. They exclude setup before the
first chunk and differ from end-to-end timings. The QSA operations
above took 3,025.98 ms, of which 1,904.93 ms (63%) went to
[`qsa_topk_select_kernel`](../../src/qwen4/qsa_topk.cuh#L804).
Flash Attention took another 4,244.31 ms. Their combined share of
kernel time rose from 22.1% to 36.2% across the four ranges.
The [gfx1201 optimization](#parallel-qsa-pool-selection-on-gfx1201)
below targets the histogram passes and the final ordered scan.

Across all chunks, IQ4_XS and Q4_K through Q6_K conversion to FP16
took 474.30 ms. The first four chunks used 15.67 ms for these formats.
The earlier 4,096-token trace used 17.02 ms on the same weights.
The two captures differ in prompt length and context allocation.
Q8_0 conversions are counted separately.

### Resident FP16 KV at 256K on gfx1201

The same build ran on the 32 GiB R9700 with a 262,144-token context,
one request at a time, greedy generation and prefix reuse disabled.
After one warm-up at 4,096 tokens, this sweep took three measurements
at 4,096 and two each at 131,072 and 262,096. Inputs used the repeated
text and Spanish question from `tools/qwen4_r9700.py`. The no-MTP
process also ran the two code inputs before measuring repeated text
and dumped the prompt logits. The MTP process used the default
verification arithmetic. These runs excluded the profiler.

Medians below exclude model loading. Decode counts 47 steps after the
first token. VRAM is total card usage after the request, in GiB.
The last prompt plus 48 generated tokens fills all 262,144 positions.

| Input | MTP | Prefill (tokens/s) | Prefill (s) | Decode (tokens/s) | VRAM (GiB) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,679.81 | 0.72 | 60.85 | 15.85 |
| 4,096 | On | 5,697.63 | 0.72 | 88.49 | 16.61 |
| 131,072 | Off | 4,870.40 | 26.91 | 59.94 | 18.31 |
| 131,072 | On | 4,858.69 | 26.98 | 86.46 | 19.36 |
| 262,096 | Off | 4,159.55 | 63.01 | 59.11 | 20.83 |
| 262,096 | On | 4,134.60 | 63.39 | 90.56 | 22.13 |

Within each mode, all repeated outputs matched. At 4,096 and 131,072
they also matched the corresponding outputs of `50c6a386`. With
131,072 input tokens the two modes first differed at generated token
30, as in the older build. At 262,096 the modes first differed at token 40.
All experts stayed on the GPU. These short responses measure decode
after a long input. They do not measure retrieval accuracy or sustained
generation over thousands of tokens.

### Parallel QSA pool selection on gfx1201

The [gfx1201 selector](../../src/qwen4/qsa_topk.cuh) keeps the 256-thread
launch and the ordered FP32 keys. Each thread reads up to 16 adjacent
scores at a time. Four counters share the updates for each histogram
bin. A parallel reverse scan selects the next byte of the threshold.
When a winning bin fits exactly, its lower bound and the remaining tie
quota already select the entire bin, so the kernel skips the lower bytes.

For the final pass each wave handles 256 consecutive pools. Two ballot
masks per group of 32 preserve the ranks above and at the threshold.
One block scan combines both counts per 2,048-pool tile. The count of
preceding winners is the count above threshold plus the count of ties
clamped to the remaining quota. This keeps the earliest tied indices
and writes all winners in ascending pool order. The partial pool at
the end still uses the shared tail code.

The HIP build now includes `qwen4_qsa_topk_test`. The test compares
against a CPU partial sort with nonzero offsets, odd strides, signed
zeros, close scores, ties and partial tails. A separate comparison
against the previous GPU kernel matched every index, visibility count
and selection flag across 532 configurations (3,793 rows), including
pool sizes 1, 3, 4 and 16 and up to 131,072 complete pools per first row.

Isolated medians in microseconds on the R9700 used 12 alternating
batches of 13 launches, 512 selected pools of four tokens and random
scores. The query count follows the engine's score buffer limit.
The last two columns use identical scores to stress ties.

| Score stride | Queries | Random before | Random after | Tied before | Tied after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 256 | 68.22 | 28.80 | 79.84 | 28.88 |
| 8,192 | 256 | 97.77 | 40.11 | 171.16 | 43.43 |
| 16,384 | 128 | 136.31 | 40.80 | 215.29 | 70.95 |
| 32,768 | 64 | 189.06 | 86.86 | 234.25 | 95.12 |
| 65,536 | 32 | 366.07 | 175.10 | 378.74 | 177.02 |

A second [128K trace](#qsa-profile-at-128k-on-gfx1201) used the same
input, engine settings, profiler and chunk boundaries. Both traces
contain 11,420 launches of `qsa_topk_select_kernel`. Reported VGPRs
per lane rose from 24 to 48 and LDS per block from 1,536 to 5,632
bytes. Scratch remained at zero.

| Input range | Previous top-k (ms) | New top-k (ms) |
| --- | ---: | ---: |
| 0–32K | 94.40 | 36.88 |
| 32–64K | 277.35 | 91.04 |
| 64–96K | 574.39 | 184.10 |
| 96–128K | 958.79 | 314.26 |
| Total | 1,904.93 | 626.29 |

Top-k duration fell 67.1%. The QSA operations in the earlier breakdown
fell from 3,025.98 to 1,758.30 ms, excluding Flash Attention. Total
kernel time across all 128 chunks fell from 25.00 to 23.78 seconds.
The single profiled requests took 32.13 and 33.01 seconds respectively,
including first-use costs and synchronization. Both produced token
6374 and identical FP32 logits across all 248,320 entries.

The unprofiled comparison uses the [resident benchmark inputs](#resident-fp16-kv-at-256k-on-gfx1201)
before and after this change. The earlier engine was built from
`987d18fa`, with the same engine sources as `5596a888`. Each mode
started a fresh process with a 4,096-token warm-up. These medians
use three requests at 4K and two each at 128K and 256K. The previous
target-only process also read code before measuring repeated text.
Small differences can reflect warm-up and clock variation.

| Input | MTP | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,679.81 | 5,762.00 | 60.85 | 60.95 |
| 4,096 | On | 5,697.63 | 5,702.20 | 88.49 | 88.48 |
| 131,072 | Off | 4,870.40 | 5,087.25 | 59.94 | 59.70 |
| 131,072 | On | 4,858.69 | 5,043.38 | 86.46 | 86.33 |
| 262,096 | Off | 4,159.55 | 4,581.97 | 59.11 | 59.00 |
| 262,096 | On | 4,134.60 | 4,542.30 | 90.56 | 90.92 |

At each input length all 48 greedy IDs matched the previous engine
within each mode. With MTP disabled, every FP32 prompt logit matched
byte for byte at all three lengths. All 19 Qwen4 CTest targets passed
on the R9700. The engine passed HIP syntax checks for gfx1030, gfx1100,
gfx1151, gfx1200 and gfx1201, including gfx1201 without native WMMA.

### Unrolled FP16 Flash Attention on gfx1201

The [one-query scan](#one-query-per-block-for-fp16-flash-attention-on-gfx1201)
now exposes the eight independent 64-byte key segments to the compiler
in a single unrolled loop. A target of 16 waves per execution unit
limits register use. Both the dense and selected paths retain their
original FP32 dot product order.

The softmax maximum and sum use wave32 XOR permutations with constant
offsets of 16, 8, 4, 2 and 1. Every lane needs the maximum. Only lane
zero writes the sum, and its addition order matches the earlier
shuffle-down reduction. The changes apply only to gfx1201 prefill
with FP16 KV and 256-wide heads.

Isolated comparisons against `d419664e` matched every FP32 output bit
in 128 dense and 136 selected cases covering one to eight query heads
per KV head. For timing, each version ran ten batches of 17 launches,
alternating order. These medians of batch medians use 1,024 queries,
two KV heads and eight query heads per KV head. Selected rows use
512 randomly chosen, sorted pools of four tokens plus the partial
tail. The access pattern can differ from the repeated-text benchmark
below.

| Prior tokens | Scan | Before (ms) | After (ms) |
| ---: | :--- | ---: | ---: |
| 0 | Dense | 0.7629 | 0.7228 |
| 1,024 | Dense | 2.1696 | 2.0814 |
| 2,048 | Selected | 3.0633 | 2.9229 |
| 32,768 | Selected | 3.5956 | 3.0851 |
| 65,536 | Selected | 3.9048 | 3.1102 |
| 131,072 | Selected | 4.8545 | 3.4223 |
| 261,072 | Selected | 5.7176 | 4.8384 |

All 19 Qwen4 CTest targets and all 52 `--flash-reference` comparisons
passed on the R9700. The latter matched eight greedy IDs and all 128
FP32 prompt logits per case against the earlier engine. The eight
added cases use 255 and 291 tokens to check both scans with three,
four, five and six query heads per KV head. HIP syntax checks passed
for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201, including gfx1201
with `QWEN4_NO_RDNA4_WMMA`.

The [128K trace](#qsa-profile-at-128k-on-gfx1201) used the same
repeated input and 1,024-token chunks as the top-k comparison.
The profiler reported 80 VGPRs per lane for both paths, down from
96 for dense and 104 for selected. LDS stayed at 7,168 bytes per
block and scratch stayed at zero. The 20 dense launches took 28.15 ms,
down from 29.67 ms. The median of the 1,260 selected launches fell
from 3.323 to 3.044 ms.

| Input range | Previous Flash Attention (ms) | New Flash Attention (ms) |
| --- | ---: | ---: |
| 0–32K | 998.95 | 916.96 |
| 32–64K | 1,051.08 | 1,001.01 |
| 64–96K | 1,063.97 | 998.08 |
| 96–128K | 1,089.44 | 1,016.83 |
| Total | 4,203.43 | 3,932.89 |

Flash Attention took 6.4% less GPU time. Both profiled runs generated
token 6374 and identical prompt logits across all 248,320 FP32 entries.
The sum of all kernel durations fell from 23.78 to 23.66 seconds.
These single captures include outliers. One IQ expert down projection
took 143.28 ms in the new trace, while the median for that quantization
was 0.167 ms in both traces.

The [resident benchmark](#resident-fp16-kv-at-256k-on-gfx1201) ran
without the profiler or prefix reuse. Each mode used a 4K warm-up,
then three requests at 4K and two each at 128K and 256K. The table
shows medians for repeated text and 48 tokens of greedy output.

| Input | MTP | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,762.00 | 5,822.24 | 60.95 | 60.91 |
| 4,096 | On | 5,702.20 | 5,747.11 | 88.48 | 88.34 |
| 131,072 | Off | 5,087.25 | 5,158.24 | 59.70 | 59.69 |
| 131,072 | On | 5,043.38 | 5,101.18 | 86.33 | 86.37 |
| 262,096 | Off | 4,581.97 | 4,627.93 | 59.00 | 59.03 |
| 262,096 | On | 4,542.30 | 4,589.40 | 90.92 | 90.45 |

Prefill throughput increased by 0.8–1.4% in these runs. At 256K this
saved 0.57 seconds with MTP off and 0.59 seconds with MTP on. Decode
throughput changed by at most 0.6%. With just two long requests per
mode, small timing changes can reflect run-to-run variation.

All 48 IDs matched the previous engine at each length within each
mode. The first differences between modes remained at output token 30
at 128K and token 40 at 256K. With MTP disabled, all FP32 prompt
logits matched byte for byte at each length.

### Scheduling IQ gate/up on gfx1201

The [native INT8 tile](../../src/qwen4/iq_wmma.cuh) now unrolls both
32-column groups for gate/up. For IQ2_XS and IQ2_S each group requires
two integer products with separate scales. A compiler scheduling
barrier at each 16-row tile limits how many of those products stay
live together. The FP32 accumulation order is unchanged. At this
stage the down projection still processed one group at a time.

The [gate/up kernel](../../src/qwen4/gpu_engine.cu) synchronizes the
block before consuming and before overwriting each shared tile. On
gfx1201 the fences cover LDS only. All global inputs are read-only
and each thread writes its own output. Other targets and the build
with native WMMA disabled retain the full block fences.

An isolated replay used the recorded per-expert counts from four
1,024-token chunks and one 512-token chunk. Weights, activations and
token assignments were synthetic. Each version ran 17 launches per
case, with launch order alternating by layer. All 195 cases matched
`1894a3fd` bit for bit. The sums of the per-case medians were lower
for every format.

| Tokens per chunk | Cases | Before (ms) | After (ms) | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 156 | 101.40 | 96.93 | 4.4% |
| 512 | 39 | 18.72 | 17.71 | 5.4% |

Another 54 isolated cases matched on all FP16 outputs. They covered
six same-format and twelve mixed gate/up pairs, including partial
rows, empty experts, remapped slots and multiple tiles per expert.
The mixed pairs were tested by launching the kernels directly. The
engine's mixed-format dispatch on gfx1201 is unchanged.

All 19 Qwen4 CTest targets passed on the R9700. The engine passed HIP
syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201,
including gfx1201 with `QWEN4_NO_RDNA4_WMMA`. In the gfx1201 binary,
all 18 gate/up specializations retain the four block barriers and
have no scratch loads or stores. The four global cache invalidations
per loop body are gone. Unrolling doubles the static WMMA instruction
count from 16 to 32 without changing the number of products.

All 60 `--iq-reference` comparisons matched the earlier engine on eight
greedy IDs and all 128 FP32 prompt logits. The six new checks use
512 input columns so each projection accumulates across two weight
blocks. Each expert receives 191, 192 or 193 tokens, crossing the
third 64-token tile boundary, with resident or cached experts.

Two [128K profile](#qsa-profile-at-128k-on-gfx1201) comparisons used
identical tokens, FP16 KV, 1,024-token chunks and MTP off. The repeat
ran the new binary first. Each capture produced token 6374 and identical
FP32 logits. The table gives summed GPU durations including outliers.
Each column covers the same number of launches.

| Format | Calls | First before (ms) | First after (ms) | Repeat before (ms) | Repeat after (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ3_S | 2,304 | 1,592.00 | 1,512.54 | 1,584.61 | 1,518.96 |
| IQ2_S | 1,152 | 821.21 | 790.33 | 826.59 | 796.11 |
| IQ2_XS | 512 | 366.50 | 348.90 | 363.90 | 355.70 |
| IQ2_XXS | 640 | 361.97 | 399.66 | 365.29 | 349.36 |
| IQ3_XXS | 384 | 236.20 | 227.08 | 238.51 | 228.21 |
| Total | 4,992 | 3,377.89 | 3,278.50 | 3,378.90 | 3,248.35 |

Gate/up took 2.9% and 3.9% less GPU time. The median launch was faster
for all five formats in both comparisons. The first new IQ2_XXS total
includes one 52.97 ms launch. Its median fell from 564 to 542 µs.
In the repeat the longest new IQ2_XXS launch took 0.68 ms and the
median fell from 566 to 541 µs. LDS remained at 16,384 bytes per
block and scratch stayed at zero.

The [resident benchmark](#resident-fp16-kv-at-256k-on-gfx1201) used
the same IQ3_XXS model, FP16 KV and repeated prompt with prefix reuse
disabled. Each mode ran a 4K warm-up followed by three requests at 4K
and two each at 128K and 256K. These medians exclude profiling.

| Input | MTP | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,822.24 | 5,847.73 | 60.91 | 60.82 |
| 4,096 | On | 5,747.11 | 5,786.45 | 88.34 | 88.16 |
| 131,072 | Off | 5,158.24 | 5,179.03 | 59.69 | 59.60 |
| 131,072 | On | 5,101.18 | 5,139.95 | 86.37 | 86.47 |
| 262,096 | Off | 4,627.93 | 4,654.10 | 59.03 | 58.89 |
| 262,096 | On | 4,589.40 | 4,614.32 | 90.45 | 91.28 |

Prefill throughput increased by 0.4–0.8%. At 256K, median prefill
time fell by 0.32 seconds without MTP and by 0.31 seconds with MTP.
Decode throughput varied by less than 1%. These differences are small
relative to run-to-run variation, especially for 48-token responses.

All 48 greedy IDs matched the previous engine at each input length
within each mode. The first differences between modes remained at
output token 30 for 128K and 40 for 256K. Without MTP, all 248,320
FP32 prompt logits matched byte for byte at each length.

### Scheduling IQ expert down projections on gfx1201

The [down kernel](../../src/qwen4/gpu_engine.cu) now limits both
workgroup fences per 64 columns to LDS, as in gate/up. Only the
shared tile passes between waves. Other targets and builds without
native WMMA retain the full fences.

For IQ2 and IQ3 the kernel starts loading Q8_1 values and scales
before decoding the weights. The [WMMA tile](../../src/qwen4/iq_wmma.cuh)
unrolls both 32-column groups for IQ2_XXS, IQ3_XXS and IQ3_S.
IQ2_XS and IQ2_S still process one group at a time because they need
separate integer products for each 16-column half. A compiler
scheduling barrier limits live products across row tiles. IQ4_XS
keeps immediate staging and one group per iteration to limit register
use. The FP32 accumulation order and the
[output stripe widths](#iq-expert-down-projection-and-reduction-on-gfx1201)
are unchanged.

An isolated replay compared against `217e2218` using recorded expert
counts and formats with synthetic operands. The table sums per-layer
medians over 17 runs of the projection and eight-expert reduction.
Launch order alternated by layer. All 200 cases matched bit for bit
and 194 ran faster.

| Tokens per chunk | Cases | Before (ms) | After (ms) | Reduction |
| ---: | ---: | ---: | ---: | ---: |
| 1,024 | 160 | 65.59 | 62.10 | 5.3% |
| 512 | 40 | 11.45 | 10.81 | 5.6% |

Two sweeps scaled layer 16's counts from 128 to 2,048 tokens. Each
case used six batches of 31 runs per version, alternating in ABBA
order. In each sweep 40 of 42 cases improved. The largest slowdown
was 0.45% for IQ4_XS at 2,048 tokens. Applying the IQ3 schedule to
IQ4_XS had slowed that case by 2.7–3.0% in two earlier sweeps.

Another 54 direct comparisons matched all FP32 projection outputs
across six formats, including partial rows, empty experts, active
lists and remapped slots. Gate/up retains its original load order.
All 195 gate/up cases matched bit for bit and their summed medians
increased by 0.12%.

All 19 Qwen4 CTest targets passed on the R9700. The WMMA test now
checks both down schedules and gate/up against a CPU reference with
64 and 37 live tokens. The engine and the test passed HIP syntax
checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201, including
gfx1201 with `QWEN4_NO_RDNA4_WMMA`. All six gfx1201 down kernels
retain two workgroup barriers in the inner loop with no global cache
invalidations or scratch loads or stores.

All 66 `--iq-reference` comparisons matched `217e2218` on eight
greedy IDs and all 128 FP32 prompt logits. The six new cases use
the 35B model's 512 intermediate columns, so down accumulates over
two weight blocks. Each expert receives 95, 96 or 97 tokens to cross
the 32-token wave boundary in the second tile, with and without the
expert cache. A separate 2,048-wide model with eight routes matched
in 11 cases using the default stripes and four more with
`TINTERO_QWEN4_RDNA4_MOE_DOWN=0`.

The [128K profile](#qsa-profile-at-128k-on-gfx1201) used the same
IQ3_XXS model, tokens, 1,024-token chunks, FP16 KV and MTP off.
Both builds produced token 6374 with byte-identical FP32 prompt
logits. The table includes all down launches, including outliers.

| Format | Calls | Total before (ms) | Total after (ms) | Median before (µs) | Median after (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ3_S | 7,680 | 1,396.93 | 1,324.86 | 182.0 | 172.2 |
| IQ2_S | 1,024 | 207.71 | 183.12 | 201.0 | 177.5 |
| IQ3_XXS | 1,024 | 171.54 | 166.70 | 167.6 | 162.6 |
| IQ2_XS | 256 | 45.40 | 40.62 | 177.0 | 158.8 |
| IQ2_XXS | 256 | 35.66 | 34.07 | 139.4 | 132.7 |
| Total | 10,240 | 1,857.24 | 1,749.37 | — | — |

Down took 107.87 ms less GPU time (5.8%) and improved in every
32K interval. IQ3_S accounted for 72.07 ms of the saving. Its VGPR
allocation fell from 96 to 88 per lane. IQ3_XXS went from 96 to 112.
All five formats still used 16,384 bytes of LDS per block and zero
scratch. IQ4_XS did not occur in this model's down projections.

Gate/up medians fell by less than 1% in each format, but its total
rose from 3,278.50 to 3,306.70 ms. The two captures include a
52.97 ms IQ2_XXS launch before and an 82.53 ms IQ2_S launch after.
Summed GPU time across the 128 prefill chunks went from 23,398.75
to 23,291.65 ms.

The [resident benchmark](#resident-fp16-kv-at-256k-on-gfx1201) ran
without profiling or prefix reuse, with FP16 KV and a repeated
prompt. After a 4K warm-up, each mode ran three requests at 4K and
two each at 128K and 256K. The table shows median throughput.

| Input | MTP | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,847.73 | 5,875.16 | 60.82 | 60.92 |
| 4,096 | On | 5,786.45 | 5,825.17 | 88.16 | 87.87 |
| 131,072 | Off | 5,179.03 | 5,198.54 | 59.60 | 59.73 |
| 131,072 | On | 5,139.95 | 5,165.13 | 86.47 | 86.37 |
| 262,096 | Off | 4,654.10 | 4,671.78 | 58.89 | 59.00 |
| 262,096 | On | 4,614.32 | 4,636.24 | 91.28 | 90.95 |

Prefill throughput increased by 0.4–0.7% in these runs. At 256K
the median prefill saved 0.21 seconds without MTP and 0.27 seconds
with MTP. Decode throughput varied by less than 0.4%. With two long
requests per mode and 48 output tokens, small differences can reflect
run-to-run variation.

All 48 generated IDs matched the previous engine at each length
within each mode. The first differences between modes remained at
output token 30 for 128K and 40 for 256K. Without MTP, all 248,320
FP32 prompt logits matched byte for byte at each length.

### Reusing mixer RMSNorm weights across tokens on gfx1201

The [FP16 mixer](../../src/qwen4/mixer.cuh) now processes four tokens
and two streams per workgroup for chunks of 256 to 508 tokens divisible
by four. Two adjacent workgroups cover all four streams. Each lane
reuses its gamma values across four tokens and each block output
across two streams. Chunks of 512 through 1,024 retain one workgroup
per token, with all four streams together. Other sizes keep one
workgroup per stream.

On gfx1201 the four-token wave sum uses fixed lane permutations for offsets
16, 8 and 4 and DPP quad permutations for 2 and 1. This preserves the
FP32 reduction order. Only the eight partial sums per row cross waves,
so the barrier fences LDS. All three specializations have one barrier
and no scratch loads or stores. Decode and BF16 use their existing paths.

The [isolated mixer benchmark](#grouped-mixer-rmsnorm-on-gfx1201)
compared against `4492e1fc`. Each entry is the mean of two medians in
µs, with chunk sizes swept in opposite orders. Each median covers 13
batches of 12 calls after warm-up, alternating the two versions.
The full mixer includes both hipBLAS projections, weight conversion,
activation and the final reduction.

| Tokens | RMSNorm before | RMSNorm after | Mixer before | Mixer after |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 37.55 | 32.78 | 150.78 | 149.05 |
| 320 | 44.94 | 38.86 | 145.21 | 142.84 |
| 384 | 52.17 | 44.28 | 155.91 | 155.10 |
| 448 | 60.66 | 53.16 | 171.81 | 167.26 |
| 508 | 68.53 | 61.72 | 186.71 | 180.68 |
| 512 | 65.34 | 65.39 | 182.68 | 182.14 |
| 768 | 95.51 | 95.34 | 266.60 | 263.62 |
| 1,024 | 126.67 | 126.40 | 318.35 | 317.25 |

For the five sizes using the new tile, RMSNorm time fell by 9.9–15.1%
and the full mixer by 0.5–3.2%. At 384 tokens the full mixer changed
by +0.03% in one sweep and −1.06% in the other. The last three sizes
use the previous layout and serve as controls.

The four-token schedule was also tested at 1,024 tokens and rejected.
In a 128K trace it reduced RMSNorm from 1,079.81 to 1,072.10 ms but
the first GEMM took 35.67 ms longer. Summed time for all seven kernels
in these mixer calls rose from 3,145.54 to 3,173.93 ms. The two
isolated sweeps also showed slower complete mixers at 1,024.

With the original workgroup layout and the new wave reduction,
RMSNorm took 1,088.46 ms at 1,024 tokens per chunk. The final
dispatch keeps the old reduction for these chunks.

All 19 Qwen4 CTest targets passed on the R9700. The expanded mixer test
rotates a zero stream through a full four-token tile, covers every
remainder modulo four and compares FP32 residuals, FP16 normalized
streams, hidden states and packed outputs bit for bit. Both engine
and test passed HIP syntax checks for gfx1030, gfx1100, gfx1151,
gfx1200 and gfx1201, including gfx1201 with native WMMA disabled.

For four full tokens, the new tile executes 28 vector loads per lane
in each of two workgroups, versus six loads in each of 16 one-stream
workgroups. These are counts of `global_load_b128` instructions.
Disassembly of the unchanged one-token schedules matched
`4492e1fc` instruction for instruction (186 instructions for one
stream and 450 for four).

A four-layer model of width 2,048 matched both `4492e1fc` and the
`TINTERO_QWEN4_RDNA4_MIXER=0` fallback at 13 prompt lengths from 128
to 1,091. All eight generated IDs and all 128 FP32 prompt logits
matched in each case, including a split model with an 8 MiB expert
cache.

The final [128K trace](#qsa-profile-at-128k-on-gfx1201) recorded 9,984
RMSNorm launches on 1,024-token chunks using one workgroup per
token. RMSNorm accounted for 1,081.37 ms versus
1,079.81 ms before. The seven kernels together took 3,150.65 versus
3,145.54 ms. Both changes were under 0.2%. Register allocation stayed
at 88 VGPRs per lane. Both traces generated token 6374 with identical
FP32 prompt logits.

The resident IQ3_XXS model ran a 4K warm-up followed by five requests
per short input length with MTP and prefix reuse off. These medians
include the full prefill. The final two rows use the original schedule.

| Input | Before (tok/s) | After (tok/s) | Change | Before (ms) | After (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 3,896.08 | 3,929.21 | +0.85% | 65.71 | 65.15 |
| 320 | 4,431.34 | 4,420.19 | -0.25% | 72.21 | 72.39 |
| 384 | 4,811.19 | 4,861.93 | +1.05% | 79.81 | 78.98 |
| 448 | 5,092.47 | 5,097.80 | +0.10% | 87.97 | 87.88 |
| 508 | 5,161.92 | 5,182.88 | +0.41% | 98.41 | 98.02 |
| 512 | 5,335.45 | 5,326.90 | -0.16% | 95.96 | 96.12 |
| 1,024 | 6,214.04 | 6,223.75 | +0.16% | 164.79 | 164.53 |

The largest median saving was 0.83 ms at 384 tokens. At 320 the median
increased by 0.18 ms. These small differences include run-to-run
variation. All 48 generated IDs matched at each size.

The [long-context benchmark](#resident-fp16-kv-at-256k-on-gfx1201)
used repeated text, three requests at 4K and two each at 128K and
256K. These are control measurements on the original 1,024-token
schedule. The last 256K chunk has 976 tokens and also uses that
schedule. Without MTP, the new engine ran the short sweep above
between warm-up and the 4K measurement.

| Input | MTP | Prefill before (tok/s) | Prefill after (tok/s) | Decode before (tok/s) | Decode after (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 5,875.16 | 5,807.98 | 60.92 | 60.89 |
| 4,096 | On | 5,825.17 | 5,817.51 | 87.87 | 88.43 |
| 131,072 | Off | 5,198.54 | 5,184.41 | 59.73 | 59.71 |
| 131,072 | On | 5,165.13 | 5,158.77 | 86.37 | 86.49 |
| 262,096 | Off | 4,671.78 | 4,667.90 | 59.00 | 58.99 |
| 262,096 | On | 4,636.24 | 4,632.58 | 90.95 | 90.52 |

Prefill throughput was 1.14% lower at 4K without MTP and within
0.3% of the baseline in the other five cases. These controls show
no long-context speedup. All 48 IDs matched the previous engine
within each mode. The first differences between modes remained at
output token 30 at 128K and 40 at 256K. Without MTP every FP32
prompt logit matched byte for byte at all ten input lengths.

### Host reads and prompt diversity on the R9700

The first GGUF shard (14.47 GiB) is on a SATA hard drive. The second
shard links to a 20.27 GiB n-gram file on a SATA SSD. On the Ryzen 3
2200G with 7.2 GiB of usable RAM, one launch of `4492e1fc` with MTP
off took 89.3 seconds and read 14,349 MiB before the engine was ready.
All routed experts were in VRAM. PLE used buffered host reads and the
[automatic next-window policy](#long-prompts-on-gfx1201).

Both engines ran two source code prompts three times each without
prefix reuse. The baseline ran them after a 4K warm-up. The updated
engine also ran the short and long repeated-text tests first. A and B started
at token offsets 0 and 35,000 in the first 250,000 characters of
`src/qwen4/gpu_engine.cu` from `4492e1fc`. Each ended with the same
Spanish chat. The first request for a given input is compared with
the mean of the next two. The OS page cache was left intact.

| Version | Prompt | Prefill first (s) | Repeat (s) | Read first (MiB) | Repeat (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Baseline | 4K A | 1.820 | 0.749 | 125.35 | 0.01 |
| Baseline | 4K B | 0.999 | 0.744 | 51.30 | 0.00 |
| Updated | 4K A | 1.999 | 0.766 | 124.42 | 0.00 |
| Updated | 4K B | 1.011 | 0.761 | 51.45 | 0.00 |
| Updated | 32K | 6.987 | 6.583 | 305.22 | 67.07 |

Read volumes are changes in the engine's Linux `/proc/PID/io`
`read_bytes` over the entire request, including 48 output tokens.
They include reads outside PLE. The 32K test extended the source
from A, so some rows were already cached. Reads fell from 305.22 to
117.91 to 16.23 MiB over those three requests. In contrast, the two
updated 256K repeated-text requests without MTP read 0.82 and 0 MiB.
All 48 IDs matched between repeats and across builds for A and B.

The first-pass differences include both the host row cache and OS
caching. These samples illustrate how much I/O depends on the input
and prior requests. Both tests used the same SATA drives and DDR4 memory.

### Hybrid PLE cache on gfx1201

The optional VRAM cache stores packed rows of a single immutable PLE
tensor. The host tracks four slots per set and replaces them in round-robin
order. Next-window reads skip rows already on the card. Demand uses the
GPU's indices, including the actual n-gram history at window boundaries.
Only misses go through the RAM cache and file reader. The GPU gathers
from the old slots and a contiguous upload of misses, then updates slots
on the same stream. A collision cannot overwrite an input to that gather.
The [memory limits](README.md#overlapping-ple-reads-across-prompt-windows)
apply at startup. The feature is opt-in.

To reproduce the inputs from the repository root, set `model` to the first
IQ3_XXS shard and use a checkout containing the baseline commit.

```sh
export LC_ALL=C
for file in docs/qwen4/README.md docs/qwen4/HIP.md src/qwen4/gpu_engine.cu src/ik2/*.cu
do
    git show "35284c7a:$file"
done > ple-corpus.txt
for budget in 0 2048 512
do
    TINTERO_QWEN4_MTP=0 TINTERO_QWEN4_PLE_IO_DEPTH=0 \
      TINTERO_QWEN4_PLE_VRAM_CACHE_MIB="$budget" \
      python3 tools/qwen4_r9700.py --model "$model" --document ple-corpus.txt \
        --long --log "ple-$budget.log"
done
```

With `--document`, the resident benchmark warms up once on repeated
text at 4K. It then uses disjoint excerpts at token offsets 0, 4,096,
36,864 and 167,936 with the same Spanish chat suffix. It requires enough
UTF-8 text to fill the excerpts. Omit `--long` to test only 4K. Each run
prints the first 16 hex digits of a SHA-256 digest of the 48 output IDs.
The engine log includes cumulative PLE counters without enabling the
synchronizing GPU profiler.

The R9700 ran the baseline at `35284c7a`, then the new engine with a
2,048 MiB limit, then a 512 MiB limit. Each process used the IQ3_XXS
model with Q8_0 n-grams, resident experts, FP16 KV, MTP off and no prefix
reuse. The baseline and 2,048 MiB runs also dumped FP32 prompt logits.
The startup and warm-up times are excluded. The first request at each
length is a single sample. Repeat is the mean of two more requests at
4K and 32K and a single additional request at 128K and 256K.

| Input | Pass | Base (s) | 512 MiB (s) | 2 GiB (s) | Base reads (MiB) | 512 MiB reads (MiB) | 2 GiB reads (MiB) |
| ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | First | 2.437 | 2.395 | 2.509 | 169.23 | 169.21 | 169.23 |
| 4K | Repeat | 0.743 | 0.727 | 0.726 | 0.00 | 0.00 | 0.00 |
| 32K | First | 14.666 | 12.800 | 14.213 | 1,024.16 | 951.34 | 959.25 |
| 32K | Repeat | 12.478 | 6.171 | 6.158 | 858.14 | 0.01 | 0.00 |
| 128K | First | 32.620 | 29.376 | 38.932 | 1,780.82 | 1,514.07 | 1,525.83 |
| 128K | Repeat | 33.422 | 26.543 | 26.402 | 1,808.46 | 0.96 | 0.00 |
| 256K | First | 70.758 | 60.022 | 60.210 | 4,018.52 | 2,663.80 | 2,653.53 |
| 256K | Repeat | 70.818 | 58.498 | 58.365 | 4,014.03 | 20.25 | 0.13 |

Times cover prefill only. Linux `read_bytes` covers the whole request
including decode, other reads and the effects of the OS page cache.
The page cache was left intact. The machine was shared and had only
7.2 GiB of usable RAM. During the 2 GiB test swap usage grew from
roughly 2.4 to 3.4 GiB. Its warm-up took 11.6 s of prefill versus 2.7 s
for the baseline. Its first 32K decode ran at 21.23 tok/s versus 57.30,
then recovered above 60 tok/s on both repeats. At 128K the first prefill
took 19% longer despite fewer reads. These runs cannot isolate the cause
of the outliers or predict first-pass gains on another host.

The 2 GiB allocation held 15,773,452 packed slots plus upload scratch.
Its directory used about 75 MiB of RAM. Total VRAM in use after the
256K request rose from 20.83 to 22.83 GiB. On the second 256K input,
the read-ahead worker skipped 4,177,088 resident rows. Process reads
fell from 4,014.03 to 0.13 MiB. Prefill still took 58.365 s on the GPU
and host together.

All 48 generated IDs and all 248,320 FP32 prompt logits matched byte
for byte between baseline and 2 GiB in each of the ten measured requests.
The 512 MiB run checked the generated ID digests. A separate four-layer
model matched the baseline with Q8_0, Q5_0 and IQ4_NL rows, including
MTP, split weights and a 32-slot cache forced to evict rows.

For this workload, start with 512 MiB. Its 3,930,712 slots used an
index of about 19 MiB. Larger or more diverse working sets can change
the trade-off. The experiment measures repeated input processing without
prefix reuse. It does not establish a general decode speedup.

### Linux page read-ahead for PLE on gfx1201

The [hybrid cache](#hybrid-ple-cache-on-gfx1201) enables page-aware
buffered reads on Linux. For each sorted batch the reader coalesces
rows over at most 16 KiB, breaking at gaps of one or more unused pages.
The calculation includes the file offset of the tensor and both pages
of any row that crosses a boundary. Small batches read directly. With the
default depth of 64, batches larger than 64 ranges start by requesting
the first 64 via `POSIX_FADV_WILLNEED`. Each worker requests another
range before reading its own. The OS may ignore these hints. After
each read the engine leaves the pages available for reuse. Only
successful exact reads populate the row cache. Setting the depth to
zero restores the old grouping and page discard policy.

When the worker finishes reading the next window early, it can request
pages for one more window. It skips resident rows, stops issuing hints when the
current window finishes and joins before the caller releases the prompt.
The second window only warms the OS cache. This keeps the next window's
packed rows in the host cache. The GPU still computes all demand indices.

To compare both policies on the same binary, use the corpus above and
run the following commands. The standard tool adds a second repeat
at 4K and 32K.

```sh
for depth in 0 64
do
    TINTERO_QWEN4_MTP=0 TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
      TINTERO_QWEN4_PLE_IO_DEPTH="$depth" python3 tools/qwen4_r9700.py \
        --model "$model" --document ple-corpus.txt --long --log "io-$depth.log"
done
```

On the R9700 with the SATA SSD, the baseline at `a440e961` and the
updated engine used 512 MiB of PLE VRAM, FP16 KV, no prefix reuse and
no MTP. Both ran the same warm-up and four disjoint excerpts, with one
repeat per excerpt. Each row reports the first pass only. Seconds are
prefill time. MiB are Linux process storage reads over the entire request,
including decode. Hints count advisory ranges in the second upcoming
window. Wait measures time the host spent joining the worker at window
boundaries. It can overlap outstanding GPU execution.

| Input | Base (s) | New (s) | Change | Base (MiB) | New (MiB) | Hints | Wait (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 2.938 | 9.496 | +223.2% | 169.22 | 168.16 | 0 | 1.528 |
| 32K | 13.312 | 23.557 | +77.0% | 963.71 | 942.27 | 1,234 | 18.083 |
| 128K | 29.555 | 28.207 | -4.6% | 1,545.64 | 1,504.70 | 3,254 | 13.399 |
| 256K | 60.150 | 58.855 | -2.2% | 2,720.44 | 2,652.91 | 3,469 | 22.711 |

This first run had large outliers. The new process took 13.02 s for
the warm-up including decode versus 3.61 s for the baseline. Its first
4K and 32K inputs coincided with memory pressure on the shared machine.
Linux reported a 10-second full memory stall average of 41.86% during
the first 32K request. The page cache was left intact. These single
observations cannot establish the cause of the slowdown. The four repeat
prefills were within 0.4% of baseline. All 48 generated IDs and all
248,320 FP32 prompt logits matched byte for byte on each of the eight
requests.

An isolated buffered reader test used eight workers, 12 batches of
10,000 random 136-byte rows per policy and a fresh host row cache per
batch. It rotated the order of the three policies. Median elapsed time
was 511 ms with the previous reader, 518 ms with page grouping and
retention alone and 438 ms with the 64-run look-ahead as well. This
measures the reader without model execution or the second window.

To check the short inputs, we ran the same binary at depth 64 and
then depth 0. Each process alternated three disjoint 4K excerpts with
three 32K excerpts. The page cache appears to have favored depth 0
on the first pair. The first 32K request read 370 MiB at depth 0 and
938 MiB at depth 64, making those times hard to compare.

We repeated the six excerpts at depth 0 and then 64, starting a fresh
process per setting. Before the warm-up and each request, outside the
timed interval, we asked Linux to discard cached pages of the Q8_0
n-gram file alone. The engine's RAM and VRAM caches stayed populated
between requests. The following call is advisory and can affect other
processes using the same file.

```python
import os

with ngram_path.open("rb") as shard:
    os.posix_fadvise(shard.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
```

Offsets are in corpus tokens. Stall is the increase in the system-wide
memory pressure counter (the `full` total in `/proc/pressure/memory`)
during each entire request, converted to seconds.

| Input | Offset | Depth 0 (s) | Depth 64 (s) | Change | Reads 0 (MiB) | Reads 64 (MiB) | Stall 0 (s) | Stall 64 (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 0 | 2.373 | 2.091 | -11.9% | 169.27 | 167.95 | 0.000 | 0.000 |
| 32K | 4,096 | 12.681 | 10.984 | -13.4% | 954.27 | 947.20 | 0.011 | 0.019 |
| 4K | 36,864 | 1.472 | 1.234 | -16.2% | 92.60 | 92.20 | 0.000 | 0.000 |
| 32K | 40,960 | 8.310 | 7.473 | -10.1% | 576.95 | 573.77 | 0.000 | 0.000 |
| 4K | 73,728 | 1.294 | 1.153 | -10.9% | 84.89 | 84.47 | 0.000 | 0.000 |
| 32K | 77,824 | 6.462 | 6.371 | -1.4% | 269.74 | 268.88 | 0.000 | 0.000 |

Across the three excerpts per size, mean prefill fell from 1.713 to
1.493 s at 4K (12.8%) and from 9.151 to 8.276 s at 32K (9.6%).
The amount read differed by less than 1% in each pair. The two
excluded warm-ups had different process reads (6.47 and 128.31 MiB).
Benefits varied with the excerpt and the rows already in RAM or VRAM.
There was no consistent decode gain. All 12 pairs from the two
short-input comparisons matched on all 48 generated IDs and all
248,320 FP32 prompt logits, byte for byte. A small GPU model also
matched the baseline with Q8_0, Q5_0 and IQ4_NL, including MTP and
a 32-slot cache.

### PLE normalization and dilated convolution on gfx1201

The 35B model has one PLE layer. Its four streams each have 2,048
channels. The gate kernel now unrolls the eight columns per lane while
keeping the same 256-thread reduction order. The convolution uses four
taps spaced three tokens apart. Three groups of blocks start at offsets
0, 1 and 2 within a 24-token tile. For one channel, each lane loads
eleven normalized values and four weights to produce eight outputs.
The original loop read four samples per output.

Only the first tile reads the ten-slot history ring. It skips samples
before the start of the sequence. A partial last tile loads only valid
rows and writes only the outputs present. The separate history update
still runs after the convolution. The specialization runs on gfx1201
for this geometry and chunks of at least 17 tokens, independently of
the PLE cache policy. Other shapes and GPUs use the generic kernels.
Decode and speculative verification keep their existing per-token path.

On the R9700, HIP events measured the two kernels together, excluding
the projections, history update and file reads. The test alternated
the order of the original kernels from `41cd271f`, the specialization
and the generic path. Each cell is the median time per pair in µs over
18 batches of 24 pairs after two warm-ups. All three paths produced
identical FP32 gates, normalized values and residuals on the same
random inputs before timing.

| Tokens | Start position | Original (µs) | Specialized (µs) | Change |
| ---: | ---: | ---: | ---: | ---: |
| 33 | 17 | 23.03 | 13.75 | -40.3% |
| 129 | 9 | 65.48 | 30.24 | -53.8% |
| 256 | 257 | 122.76 | 69.94 | -43.0% |
| 512 | 0 | 219.37 | 113.27 | -48.4% |
| 1,024 | 0 | 464.32 | 325.34 | -29.9% |
| 1,024 | 1,024 | 470.83 | 328.29 | -30.3% |
| 2,048 | 2,048 | 947.04 | 727.01 | -23.2% |

A separate `rocprofv3 --kernel-trace` run used the same 128K repeated
text, 1,024-token chunks and buffered PLE reads without the VRAM cache
as the earlier mixer profile at `35284c7a`. The PLE normalization and
convolution kernels were unchanged between that build and `41cd271f`.
Across 128 launches each, gate normalization fell from 27.704 to
23.713 ms and convolution from 31.747 to 22.564 ms. Together they
saved 13.174 ms (22.2%). The prompt logits matched byte for byte.
These kernels accounted for only 0.20% of the earlier profiled prefill.
The full traced run took 30.613 s versus 29.968 s previously. The
instrumented runs use a synchronizing profiler and cannot establish
a speedup for the whole model.

For the full-model comparison, the R9700 ran the IQ3_XXS model with
Q8_0 n-grams, FP16 KV, 512 MiB of PLE VRAM, default page read-ahead,
no prefix reuse and MTP off. Both binaries processed the same
[document excerpts](#hybrid-ple-cache-on-gfx1201) in order, in separate
processes. Only repeats are shown here. Each cell uses the median of
seven repeats at 4K, three at 32K and one at each longer length. Times
measure prefill, decode rates are in tokens/s and process reads include
decode. The 256K context includes 48 generated tokens.

| Context | Old (s) | New (s) | Change | Old decode | New decode | Old reads (MiB) | New reads (MiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | 0.7266 | 0.7239 | -0.38% | 61.04 | 61.12 | 0.00 | 0.00 |
| 32K | 6.1753 | 6.1660 | -0.15% | 60.65 | 60.69 | 0.02 | 0.02 |
| 128K | 26.5043 | 26.4412 | -0.24% | 60.32 | 60.27 | 1.05 | 1.23 |
| 256K | 58.4266 | 58.3405 | -0.15% | 59.46 | 59.56 | 22.39 | 23.41 |

The differences in whole-document prefill are small relative to
run-to-run variation. For example, the original 32K repeats spanned
38 ms and the two medians differed by 9 ms. The two longer contexts
have only one repeat each. First-pass prefill changed from 2.079 to
2.018 s at 4K, 11.019 to 10.945 s at 32K, 28.034 to 28.176 s at 128K
and 58.942 to 58.957 s at 256K. First-pass decode at 128K fell from
60.00 to 56.11 tokens/s and recovered on the repeat. This experiment
does not establish a consistent decode change.

All 16 requests including first passes matched the original binary on
all 248,320 FP32 prompt logits and 48 greedy IDs, byte for byte.
`qwen4_ple_prefill_test` compares the generic and specialized GPU paths
at 47 combinations of length and position, including all remainders
modulo 24, partial history and zero inputs. All 20 Qwen4 CTest targets
passed on the R9700. The engine and the new test passed HIP syntax
checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201. The engine
also passed with native WMMA disabled on gfx1201.

### Selecting and grouping MoE experts on gfx1201

The [routing kernels](../../src/qwen4/moe_route.cuh) run after the
[FP32 router projection](#stable-fp32-router-products-on-gfx1201).
They specialize prefill chunks longer than 16 tokens and
[decode and verification](#decode-with-and-without-mtp-on-gfx1201)
up to 16 tokens on gfx1201 for 256 experts and eight routes.
Set `TINTERO_QWEN4_RDNA4_MOE_ROUTE=0`
before startup to restore generic selection and grouping without
changing the projection.

One Wave32 selects the eight experts for one token. Each lane holds
eight adjacent scores as ordered integer keys. The wave reduces the
maximum eight times, retiring each winner. The first matching lane
and its lowest matching ID resolve ties, including signed zeros.
The softmax accumulates the eight exponentials in rank order, as in
the original FP32 router.

A single 1,024-thread block groups up to 16,384 assignments. The first
atomic increment gives each assignment its slot within the expert.
One wave computes the assignment offsets and the sorted list of active
experts in the same prefix scan. The scatter reuses the saved slots.
Order within a bucket can vary. The inverse map lets the final reduction
visit the experts in the original routing order. Layer-major windows
above 2,048 tokens keep the generic grouping kernel.

On the R9700 a HIP event benchmark alternated the original pair from
`a48650b4` and the new pair. Times below are medians per pair over
18 batches of 32 launches of each pair, following two warm-up batches.
The input logits were uniform random FP32 values in [-5, 5]. IDs,
weights, offsets and active lists matched. The test also verified the
inverse maps, including the case where every score was equal.

| Tokens | Original (µs) | Wave32 and parallel grouping (µs) | Change |
| ---: | ---: | ---: | ---: |
| 17 | 21.82 | 10.54 | -51.7% |
| 64 | 23.68 | 10.52 | -55.6% |
| 128 | 25.70 | 10.62 | -58.7% |
| 256 | 47.23 | 11.08 | -76.5% |
| 512 | 45.34 | 12.66 | -72.1% |
| 1,024 | 90.52 | 15.97 | -82.4% |
| 2,048 | 139.69 | 44.76 | -68.0% |

Two [128K traces](#qsa-profile-at-128k-on-gfx1201) used identical
tokens, FP16 KV, 1,024-token chunks, buffered PLE reads without the
VRAM cache and MTP off. Both generated token 6374 with byte-identical
prompt logits. Totals include every launch, including outliers.

| Stage | Calls | Old (ms) | New (ms) | Old median (µs) | New median (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top eight | 5,120 | 299.51 | 38.93 | 63.68 | 7.56 |
| Grouping | 5,120 | 155.65 | 43.33 | 30.48 | 8.44 |
| IQ gate/up | 4,992 | 3,253.58 | 3,248.03 | 649.88 | 648.16 |
| IQ down | 10,240 | 1,752.70 | 1,749.55 | 171.12 | 171.00 |
| IQ1_M gate/up | 128 | 344.94 | 342.65 | 2685.72 | 2673.51 |
| Eight-way sum | 10,240 | 316.52 | 292.15 | 28.12 | 28.04 |

Selection and grouping fell from 455.15 to 82.26 ms in total (81.9%).
The two stages together took 112.9–114.7 ms per 32K interval before
and 20.4–20.7 ms after. Neither new kernel used scratch. Allocation
rose from 24 to 40 VGPRs per lane for selection and from 16 to 56 for
grouping. The two large IQ projection medians changed by less than
0.3%. The old eight-way sum total includes an 18.99 ms outlier. The
full traced prompt took 30.613 s before and 29.895 s after. Changes
in other kernels and profiler overhead also affect that difference.

The full-engine test used IQ3_XXS with Q8_0 n-grams, FP16 KV, resident
experts, 512 MiB of PLE VRAM, prefix reuse off and no profiler. It
compared `a48650b4` with the optimized engine on the same
[disjoint excerpts](#hybrid-ple-cache-on-gfx1201). The reference without
MTP reuses the previous PLE benchmark's binary, timings and logits.
Times are median prefill seconds for repeats, excluding the first pass.
With MTP off there were seven repeats at 4K, three at 32K and one each
at 128K and 256K. With MTP on there were three at 4K and two at 32K.
Decode rates are in tokens/s. The 256K context includes 48 output tokens.

| Context | MTP | Old (s) | New (s) | Change | Old decode | New decode |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Off | 0.7239 | 0.7159 | -1.10% | 61.12 | 61.03 |
| 32K | Off | 6.1660 | 6.0851 | -1.31% | 60.69 | 60.62 |
| 128K | Off | 26.4412 | 26.1350 | -1.16% | 60.27 | 60.25 |
| 256K | Off | 58.3405 | 57.6896 | -1.12% | 59.56 | 59.50 |
| 4K | On | 0.7294 | 0.7229 | -0.90% | 89.49 | 89.16 |
| 32K | On | 6.1968 | 6.1362 | -0.98% | 92.40 | 93.11 |

Without MTP, all 12 repeats took less prefill time than the matching
reference. At 128K the difference was 306 ms and at 256K it was 651 ms.
The two longer contexts have only one repeat each. First-pass timings
were mixed. Without MTP they rose from 2.018 to 2.081 s at 4K and
10.945 to 11.095 s at 32K, then fell from 28.176 to 27.907 s at 128K
and 58.957 to 58.382 s at 256K. First passes include SSD reads and
depend on the OS page cache. The MTP baseline overlapped a CPU build
on a shared host with 7.2 GiB of RAM and memory pressure during model
startup, so treat its timings as indicative.

The expanded `qwen4_router_fp32_test` compares the winners with a
stable CPU sort and the weights with a serial GPU softmax. It covers
ties, signed zeros, adjacent FP32 scores, negative infinity, partial
blocks and all tokens choosing the same eight experts. It checks every
slot, weight and inverse mapping against the expected expert ranges.
All 20 Qwen4 CTest targets passed on the R9700. The engine and test
passed HIP syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and
gfx1201, and the engine also passed on gfx1201 with WMMA disabled.

Across the 16 requests without MTP and seven with MTP, including first
passes, the original and new engines matched byte for byte on all
248,320 FP32 prompt logits and all 48 generated IDs within each mode.
A separate four-layer model with 256 experts per layer and eight
routes matched on all 128 FP32 logits and eight greedy IDs between the
old binary, the new binary and the new binary with the switch off.
It used 16, 17, 129, 1,024 and 2,048 tokens with resident experts.
A split model with a 44 MiB expert cache (361 of 1,024 experts) also
matched at 273 and 2,065 tokens with window sizes of 256 and 4,096.

### Fused IQ gate/up and Q8 output on gfx1201

The [IQ gate/up kernel](../../src/qwen4/gpu_engine.cu) can now write the
quantized input of the IQ down projection directly. Each 16-lane group
owns 32 rows for one routed token. Each lane rounds two SwiGLU results
through FP16 before the [Q8 reduction](../../src/qwen4/iq_wmma.cuh).
This preserves the rounding of the old intermediate buffer. The scale
is stored in the low half of the usual pair. The high half is zero
because the IQ tile only reads the scale. Q4_K down still uses the
separate quantizer to compute the sum. The fused tile also fetches the
four input scales for each 128-column step together.

This applies to native gfx1201 WMMA during normal prompt processing,
with at least 160 tokens, matching IQ gate/up types, tiled gate/up and
INT8 IQ down. Grouped, mixed, layer-major window, verification and
decode paths retain their existing stores. Set
`TINTERO_QWEN4_RDNA4_MOE_GATE_Q8=0` to restore the separate pass.
At 1,024 tokens, eight routes and 512 intermediate rows, the fused
path avoids writing and reading an 8 MiB FP16 buffer per eligible
layer. Other layers can still allocate that buffer.

An isolated replay compared the fused kernel with `c8ae2869` gate/up
followed by its FP16-to-Q8 kernel. It used the recorded expert counts
from four 1,024-token chunks and one 512-token chunk, synthetic
weights, input activations and bucket assignments, 2,048 input columns
and 512 output rows. Each case used 17 timed launches per version,
alternating order by layer. All 195 cases matched byte for byte on
the INT8 outputs and FP16 scales. The fused path was faster in 188
cases. Summed medians fell from 104.46 to 100.42 ms at 1,024 tokens
and from 18.79 to 18.18 ms at 512 tokens.

Two [128K traces](#qsa-profile-at-128k-on-gfx1201) compared the same
131,072 tokens with FP16 KV, MTP off, 1,024-token chunks and buffered
PLE reads without a PLE VRAM cache. Both generated token 6374 with
byte-identical FP32 prompt logits. For each of the 39 eligible layers,
the reference time adds the gate/up launch and the following FP16-to-Q8
launch in dispatch order. The new time covers both operations in one
launch. The other layer uses IQ1_M and kept its separate pass.

| Format | Calls | Old (ms) | Fused (ms) | Old median (µs) | Fused median (µs) |
| --- | ---: | ---: | ---: | ---: | ---: |
| IQ3_S | 2,304 | 1,643.43 | 1,575.20 | 709.58 | 681.38 |
| IQ2_S | 1,152 | 854.42 | 838.57 | 743.66 | 728.08 |
| IQ2_XS | 512 | 373.41 | 374.98 | 729.66 | 719.32 |
| IQ2_XXS | 640 | 378.81 | 362.49 | 588.72 | 564.04 |
| IQ3_XXS | 384 | 255.29 | 234.52 | 653.22 | 626.08 |
| Total | 4,992 | 3,505.35 | 3,385.76 | | |

Previously gate/up took 3,248.03 ms and quantizing its FP16 output
took 257.32 ms. Fusion removed 4,992 launches and saved 119.60 ms
(3.41%) across the two operations. All four 32K intervals were faster.
Totals include outliers, including a 9.06 ms fused IQ2_XS launch.
The median fell for each format. The fused kernels used 120–128 VGPRs
per lane, 16 KiB LDS per block and zero scratch. Total profiled prefill
fell from 29.895 to 29.594 s, which also includes profiler overhead
and timing variation in other kernels.

The [WMMA test](../../tests/qwen4_mma_emulation_test.cu) checks zero
blocks, half-way ties after FP16 conversion, maxima in either half
and a guarded tail with one active half-wave. All 20 Qwen4 CTest
targets passed on the R9700. The engine and test passed HIP syntax checks for
gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201, including gfx1201 with
native WMMA disabled. Disassembly of all 24 gate/up specializations
showed 32 static INT8 WMMA instructions per kernel and no scratch
loads or stores.

The unprofiled [document benchmark](#hybrid-ple-cache-on-gfx1201)
compared the same IQ3_XXS GGUF, Q8_0 n-grams, FP16 KV, resident
experts, 512 MiB PLE VRAM cache and prefix reuse disabled. The reference
uses the previous routing benchmark's binary, timings and logits.
Times below are medians after the first request at each length.
The 256K context includes 48 output tokens.

| Context | MTP | Repeats | Old prefill (s) | New prefill (s) | Change | Old decode (tok/s) | New decode (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4K | Off | 7 | 0.7159 | 0.7107 | -0.73% | 61.03 | 61.13 |
| 32K | Off | 3 | 6.0851 | 6.0443 | -0.67% | 60.62 | 60.74 |
| 128K | Off | 1 | 26.1350 | 25.9757 | -0.61% | 60.25 | 60.26 |
| 256K | Off | 1 | 57.6896 | 57.3489 | -0.59% | 59.50 | 59.58 |
| 4K | On | 3 | 0.7229 | 0.7179 | -0.69% | 89.16 | 89.75 |
| 32K | On | 2 | 6.1362 | 6.0896 | -0.76% | 93.11 | 93.21 |

The long contexts have only one repeat each. First passes include SSD
reads and were mixed. Without MTP, 32K took 12.941 s versus 11.095 s
before, while 128K fell from 27.907 to 27.647 s and 256K from 58.382
to 57.969 s. These runs used a shared host with 7.2 GiB of RAM.

All 23 document requests, including first passes, matched the reference
within each MTP mode on all 248,320 FP32 prompt logits and 48 greedy
IDs. All 76 unprofiled [IQ comparisons](../../tools/qwen4_gpu_parity.py)
also matched the previous binary on all 128 FP32 logits and eight
greedy IDs. These include resident and cached experts at 159, 160 and
161 tokens, plus an IQ gate/up and Q4_K down fixture at 161 tokens.

A separate `rocprofv3` check on the four-layer IQ fixture used 159,
160 and 161 tokens. At each length the old binary and new binary with
fusion off issued four separate FP16-to-Q8 launches. With fusion on
the counts were four, zero and zero. Q4_K down retained all four at
161 tokens. Across 18 serial IQ runs the eight greedy IDs matched
at each length. With the default BLAS backend the profiled logits
varied, even between repetitions of the old binary at 159 and 160.
The traces show different FP32 BLAS tiles, including 128×64×8 and
128×64×16. Runs at a given length with the same sequence of BLAS
kernel names produced identical logits.
With `ROCBLAS_USE_HIPBLASLT=0` for the diagnostic only, all 12
profiled runs matched byte for byte within each prompt length.
The engine's default BLAS configuration is unchanged.

### Decode with and without MTP on gfx1201

The R9700 showed a latency spike at 65,536 threads (2,048 waves) per grid.
With 4,096 input tokens and 128 timed steps, a kernel trace of
`daf04abf` without MTP recorded 312 such launches per step across
the mixer, GEMV, shared expert, MoE down and conditional QSA projections.
Most took about 28 µs each. An isolated sweep of the same projections
also showed the spike when launching 512 four-wave blocks or 256
eight-wave blocks. Adding four blocks took the single-token Q8
mixer projection from about 22 to 9 µs with rotating weights.

The [engine](../../src/qwen4/gpu_engine.cu) pads those grids by four
workgroups on gfx1201 during decode and verification. Each extra
workgroup exits at the row bound. The number of waves per row and
the split-K summation order stay the same. The Wave32 router also
handles decode and verification with up to 16 tokens, 256 experts
and eight routes. Set `TINTERO_QWEN4_RDNA4_DECODE=0` before startup to
disable both changes. `TINTERO_QWEN4_RDNA4_MOE_ROUTE=0` disables the
Wave32 router independently.

To repeat the [resident benchmark](../../tools/qwen4_r9700.py), use
the first IQ3_XXS shard and the [PLE corpus](#hybrid-ple-cache-on-gfx1201).
Omit `--document` for the two shorter prompts.

```sh
for mtp in 0 1
do
    TINTERO_QWEN4_MTP="$mtp" TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
      python3 tools/qwen4_r9700.py --model "$model" --decode \
        --document ple-corpus.txt --log "decode-$mtp.log"
done
```

The test used FP16 KV, resident experts, a 65,536-token context
and no prefix reuse. After one warm-up on repeated text, each process
ran three requests per input. The table shows median tokens/s for
256 greedy steps after the first output token. Startup and prefill
are excluded. The short task requested Python code. The 4K task
requested Spanish prose after repeated text. The 32K task prepended
a repository excerpt to the Python request.

| Input | MTP | Before (tok/s) | After (tok/s) | Change | Accepted / offered |
| --- | :---: | ---: | ---: | ---: | ---: |
| Python, 57 | Off | 63.95 | 105.36 | +64.8% | — |
| Python, 57 | On | 138.60 | 203.70 | +47.0% | 174 / 210 |
| Prose, 4K | Off | 61.84 | 99.71 | +61.2% | — |
| Prose, 4K | On | 100.33 | 147.18 | +46.7% | 142 / 233 |
| Code, 32K | Off | 61.28 | 98.70 | +61.1% | — |
| Code, 32K | On | 134.51 | 191.87 | +42.6% | 175 / 206 |

All 18 timed requests matched the reference for their mode
on all 257 output IDs and both draft counts.
In the reference, the modes first differed at output indices 20, 76
and 50 respectively (zero-based).
Default MTP [verifies with multi-row arithmetic](README.md#comparing-mtp-and-dflash2-with-greedy-single-token-decoding).
A comparison between the modes can therefore include different work.

For a comparison on identical continuations, the optimized binary
also ran with `TINTERO_QWEN4_MTP=1 TINTERO_QWEN4_VERIFY_DECODE_MATH=1`.
All nine requests matched all 257 greedy IDs from the non-MTP run.
This agreement applies to these inputs and this checkpoint.

| Input | MTP with single-token arithmetic (tok/s) | Speedup over optimized non-MTP | Accepted / offered |
| --- | ---: | ---: | ---: |
| Python, 57 | 190.34 | 1.81× | 172 / 208 |
| Prose, 4K | 145.12 | 1.46× | 149 / 240 |
| Code, 32K | 189.02 | 1.92× | 180 / 201 |

Separate `rocprofv3 --kernel-trace` runs used the 4K prose input
with `--ctx 8192 --gen 129`. The table sums device kernel durations
after prompt sampling over 128 steps, excluding host time and gaps
between launches. These sums are diagnostic. The throughput table
above uses unprofiled runs.

| Mode | Before (ms) | After (ms) | Top-eight selection (ms) | Grouping (ms) |
| --- | ---: | ---: | ---: | ---: |
| No MTP | 1,905.63 | 1,131.73 | 32.39 → 15.51 | — |
| MTP | 1,241.71 | 811.16 | 16.59 → 8.15 | 20.89 → 5.00 |

Of the GEMV, mixer-up, shared gate/up and MoE down launches that
used 65,536 threads, all 39,936 moved off that size without MTP.
With MTP, 284 of 20,263 remained at that size (184 Q4_K and 100
split-K launches, 7.75 ms combined). The two grouped MoE kernels
accounted for 133.7 ms or 16.5% of the new MTP kernel time.

The median of the 5,120 eight-wave split-K GEMV launches dropped
from about 28 to 4.72 µs without MTP. All 129 output IDs matched
the old binary in each trace. The [router test](../../tests/qwen4_router_fp32_test.cu)
now includes one to 16 tokens, with signed-zero ties for one and 16.
All 20 Qwen4 CTest targets passed on gfx1201. The engine passed HIP
syntax checks for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201,
including gfx1201 with native WMMA disabled.

### Grouped IQ projections during MTP verification on gfx1201

The [grouped MoE path](../../src/qwen4/gpu_engine.cu) specializes
single-request verification of two to four rows at model width 2,048,
expert width 512 and eight routes. The projections cover IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.

- Gate/up uses eight 256-weight blocks per row. When one or two tokens
  select an expert, the kernel unrolls four blocks at a time. Larger groups retain
  the original loop to limit register use. Verification with single-token
  arithmetic keeps the original floating-point gate/up path.
- Down assigns two adjacent rows to one wave and visits one slot at a
  time. Both rows use the same FP32 post-SwiGLU activations. Each lane
  visits both weight blocks in the original order.
- The [eight-expert reduction](../../src/qwen4/moe_down.cuh) combines
  the slots in routing order, including the final shared-expert FMA.
  This step also applies to other weight types at the same dimensions.

Set `TINTERO_QWEN4_RDNA4_GROUPED_MOE=0` to disable these changes alone.
The broader `TINTERO_QWEN4_RDNA4_DECODE=0` switch disables them too.
Prompt processing and ordinary single-token decode keep their previous paths.

Run the [GPU parity check](../../tools/qwen4_gpu_parity.py) with
`python3 tools/qwen4_gpu_parity.py build-hip/tintero --grouped-verify`.
It builds a four-layer GGUF with 12 experts and compares the two paths
in both verification modes. Short generations force one, two or three
proposals. A longer request exercises successive rounds. All eight
comparisons matched on prompt logits, greedy IDs and draft traces on
the R9700. The [reduction test](../../tests/qwen4_moe_down_test.cu)
also checks two, three and four rows against a scalar reference.

The [resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
uses the same three inputs, model and settings as the previous section.
The baseline is `72aa753d`. Values are medians of three unprofiled
requests per case, each with 256 timed decode steps. The single-token
arithmetic rows use `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`.

| Verification | Input | Before (tok/s) | After (tok/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Default MTP | Python, 57 | 203.70 | 213.83 | +4.97% |
| Default MTP | Prose, 4K | 147.18 | 153.02 | +3.97% |
| Default MTP | Code, 32K | 191.87 | 199.47 | +3.96% |
| Single-token arithmetic | Python, 57 | 190.34 | 197.19 | +3.60% |
| Single-token arithmetic | Prose, 4K | 145.12 | 149.82 | +3.24% |
| Single-token arithmetic | Code, 32K | 189.02 | 197.33 | +4.40% |
| MTP off | Python, 57 | 105.36 | 105.94 | +0.55% |
| MTP off | Prose, 4K | 99.71 | 100.14 | +0.43% |
| MTP off | Code, 32K | 98.70 | 98.77 | +0.08% |

All 27 requests matched their references on 257 output IDs and both
draft counts. With single-token arithmetic all nine outputs matched
non-MTP decode too. The non-MTP differences were below 0.6% and are
consistent with run-to-run variation. Other GPUs were syntax-checked
only (gfx1030, gfx1100, gfx1151 and gfx1200). All 20 Qwen4 CTest targets
passed on gfx1201.

Separate `rocprofv3` traces on the same 4K prose input with MTP
and 128 timed steps matched on all 129 generated IDs. The table
sums GPU kernel durations after prompt sampling. The slot reduction
includes 37 additional Q4_K groups.

| Operation | Launches | Before (ms) | After (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| IQ gate/up | 2,400 | 67.90 | 63.29 | -6.8% |
| IQ down | 2,400 | 65.77 | 44.26 | -32.7% |
| Slot reduction | 2,437 | 7.31 | 3.79 | -48.1% |
| Combined | | 140.98 | 111.34 | -21.0% |

The grouped IQ timings include the unchanged IQ1_M gate/up layer.
The 37 Q4_K groups used the generic reduction in both traces.
The two traces accepted the same 68 of 116 proposals. Instrumented
wall time for decode rose from 1.568 to 1.602 s despite lower kernel
times. The traces include profiler overhead and gaps between launches.
Use the separate unprofiled measurements above for throughput.

### Q5_K and Q6_K projections during verification on gfx1201

The [multi-token GEMV kernels](../../src/qwen4/gpu_engine.cu) use
constant input strides for two to four verification tokens at widths
2,048 and 4,096. Unrolling two consecutive 256-weight blocks lets the
compiler overlap their loads. Each lane keeps one FP32 accumulator
per token, with the original FMA sequence and wave reduction. At width
2,048, Q5_K with two tokens retains the generic loop. In isolated
measurements on the R9700, specializing that case cost about 3% on
both the 8,192-row and 12,288-row projections.

Set `TINTERO_QWEN4_RDNA4_K_GEMV=0` to disable just this specialization.
It also respects `TINTERO_QWEN4_RDNA4_DECODE=0`. Prompt processing
and ordinary single-token decoding use the previous dispatch.

Run `python3 tools/qwen4_gpu_parity.py build-hip/tintero --k-gemv-verify`
to compare the two paths with a four-layer GGUF. The Q5_K attention
projections and Q6_K recurrent and vocabulary projections exercise
both widths. The test compares prompt logits, greedy IDs and draft
traces for one to three proposals and repeated verification rounds.
All eight comparisons passed on the R9700.

The [resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
uses the same three inputs, model and settings as the previous section.
The baseline is `2063107a`. Values are medians of three unprofiled
requests per case, each with 256 timed decode steps. The single-token
arithmetic rows use `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`.

| Verification | Input | Before (tok/s) | After (tok/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Default MTP | Python, 57 | 213.83 | 215.76 | +0.90% |
| Default MTP | Prose, 4K | 153.02 | 154.41 | +0.91% |
| Default MTP | Code, 32K | 199.47 | 203.13 | +1.83% |
| Single-token arithmetic | Python, 57 | 197.19 | 197.62 | +0.22% |
| Single-token arithmetic | Prose, 4K | 149.82 | 148.37 | -0.97% |
| Single-token arithmetic | Code, 32K | 197.33 | 197.10 | -0.12% |
| MTP off | Python, 57 | 105.94 | 105.98 | +0.04% |
| MTP off | Prose, 4K | 100.14 | 99.92 | -0.21% |
| MTP off | Code, 32K | 98.77 | 98.74 | -0.04% |

All 27 timed requests matched their references on all 257 output IDs
and both draft counts. With single-token arithmetic all nine outputs
also matched non-MTP decode. Only default MTP uses the optimized
kernels in this benchmark. The other modes serve as controls.

With default MTP, the first request for each input was about 10–13% slower
than the mean of the two repeats in both builds. The medians therefore
describe repeated requests better than the first use of a new input.
Prefix reuse was disabled throughout.

One baseline and two optimized `rocprofv3` runs with MTP on the 4K
prose input matched on 129 output IDs and accepted 68 of 116 proposals.
The table sums GPU kernel times across 128 timed steps in each run.
It excludes gaps between launches and profiler overhead on the host.

| Operation | Launches | Before (ms) | After 1 (ms) | After 2 (ms) |
| --- | ---: | ---: | ---: | ---: |
| Q5_K | 2,220 | 53.90 | 53.24 | 53.23 |
| Q6_K internal | 540 | 11.31 | 10.81 | 10.78 |
| Q6_K vocabulary | 60 | 45.47 | 40.68 | 40.69 |
| Combined | 2,820 | 110.69 | 104.73 | 104.70 |

Q5_K and Q6_K together took 5.4% less GPU time in both traces.
Total decode kernel time rose from 706.49 ms to 723.81 and 785.25 ms.
Each optimized trace had one unusually long grouped IQ gate/up
launch (16.96 and 84.12 ms at different steps, with medians near
26 µs). The baseline maximum for that kernel was 45 µs. The cause
is unresolved. These totals include the outliers. Use the unprofiled
measurements above for throughput.

### First-request decode latency on gfx1201

The [resident benchmark](../../tools/qwen4_r9700.py) accepts
`--decode-latency` in place of `--decode`. It reports the first request
for each input separately from the mean of the next two. The largest
gap measures client token arrivals, including speculative bursts.
The storage counter covers the engine process from the first output
token to request completion on Linux. It includes other engine I/O
and reports `n/a` when unavailable. The engine's decode timer remains
the source for throughput.

With `c58ffce6`, the first Python request read 16.36 MiB during
decode, the 4K prose request 11.31 MiB and the 32K code request
9.73 MiB. All six repeats read zero bytes. In a separate diagnostic
run, the union of short `pread` intervals across threads took 195,
187 and 125 ms respectively. The 32K request also spent 16 ms
instantiating three HIP graphs. There were no such reads or graph
instantiations during the six repeated decodes.

When the [hybrid PLE cache](#hybrid-ple-cache-on-gfx1201) uses Linux
page hints, the MTP head can overlap SSD reads with draft generation.
Before each prediction the host hashes the latest known input from
emitted tokens and any proposals in this round. It skips incomplete
n-grams and rows already in RAM or VRAM. Each prediction issues at
most `TINTERO_QWEN4_PLE_IO_DEPTH` advisory hints. Rejected proposals
can warm OS pages but never enter the next round's history. The GPU
still computes all required indices and demand reads validate the bytes
before cache admission. No extra thread or device buffer is needed.

Set `TINTERO_QWEN4_PLE_MTP_HINTS=0` to disable just the new hints.
The optimization requires the existing gfx1201 buffered file path,
a nonempty PLE device cache and enabled page read-ahead. Without
MTP, the existing demand path is unchanged.

```sh
for hints in 0 1
do
    TINTERO_QWEN4_MTP=1 TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
      TINTERO_QWEN4_PLE_STATS=1 TINTERO_QWEN4_PLE_MTP_HINTS="$hints" \
      python3 tools/qwen4_r9700.py --model "$model" --decode-latency \
        --document ple-corpus.txt --log "latency-$hints.log"
done
```

For a controlled comparison we ran the same R9700 executable in
separate processes with the above settings, off first. Before each
startup we requested `POSIX_FADV_DONTNEED` on the idle, read-only
Q8_0 n-gram file on the SATA SSD. This is advisory and does not
flush the system cache. We recorded short reads and HIP calls on
the host in both runs, without GPU kernel tracing. Each input has
one first request and two repeats, each with 256 timed decode steps.
The three inputs are the [same as above](#decode-with-and-without-mtp-on-gfx1201).

| Input | First off (tok/s) | First on (tok/s) | Change | Repeat mean off | Repeat mean on |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python, 57 | 184.60 | 203.63 | +10.3% | 215.34 | 215.57 |
| Prose, 4K | 138.83 | 148.32 | +6.8% | 154.31 | 152.75 |
| Code, 32K | 177.82 | 191.79 | +7.9% | 203.20 | 202.96 |

The first requests read 16.50, 15.75 and 9.80 MiB with hints off
and 16.49, 15.75 and 9.68 MiB with hints on. Time inside short
`pread` calls, counting overlapping intervals once, went from
207.48, 197.07 and 125.60 ms to 53.21, 53.03 and 33.90 ms.
Issuing the hints cost 19.21, 18.48 and 11.49 ms respectively.
No hints were issued during the repeated decodes.
All 18 timed outputs matched `c58ffce6` on all 257 IDs and both draft
counts. Results apply to these inputs on one R9700 with a SATA SSD.
The 4K input includes repeated text and the same prompt as the warm-up
request. The numbers are sensitive to OS cache state and scheduling.

An earlier pair of runs without file cache control illustrates this
variation. With hints on, the first 32K request reached 174.46 tok/s
with a 98.08 ms gap. With hints off, the first two inputs read zero
bytes from storage. Two repeated Python requests had gaps of 84.35
and 62.19 ms even though neither read from storage.

In the controlled run with hints off, a 51.48 ms gap at 32K included
0.58 ms of short reads. They finished before the verification graph
launched. About 48 ms elapsed between graph submission and the
stream synchronization call after result transfer. This interval
includes GPU work and host activity. The measurement cannot attribute
the gap to a particular kernel. With hints on, a repeat of the
4K input had a 44.80 ms gap, including 42 ms in the same interval
and no physical reads. These pauses are included in the table.

### Checking grouped IQ gate/up latency on gfx1201

Both long launches in the previous traces used IQ3_S. An isolated
test replayed the same verification kernel with width 2,048, expert
width 512 and eight routes. The three-token case used 21 active
experts and the four-token case used 28. Each HIP graph rotated
through eight weight sets. HIP events timed 6,400 replays per case
after one warm-up. No PLE, draft head or model file was involved.

| Run | Longest 8-launch graph at 3 tokens (ms) | At 4 tokens (ms) |
| --- | ---: | ---: |
| Without profiler, first | 1.42 | 0.99 |
| With kernel tracing, first | 148.81 | 3.93 |
| Without profiler, second | 1.43 | 1.42 |
| With kernel tracing, second | 114.96 | 2.85 |

In the two `rocprofv3 --kernel-trace` runs the longest individual
launches were 148.45 and 114.61 ms. The unprofiled runs covered
204,800 timed launches. Neither reproduced a pause of this size.
Tracing may amplify the stalls. This comparison does not identify
the underlying driver or profiler mechanism. The grouped IQ kernel
is unchanged.

### Timing resident verification and returning the top 20 on gfx1201

Set `TINTERO_QWEN4_VERIFY_LATENCY_MS=20` to print resident verification
graph calls taking at least 20 ms to stderr. This requires the gfx1201
decode path. A zero or unset threshold disables the two timing events.
The host intervals in each line are consecutive.

* `prepare_ms` covers entry to verification through input staging and PLE.
* `submit_ms` includes graph maintenance, capture, instantiation and submission.
  `captures` counts new instantiations in this call.
* `result_ms` covers waiting for the result, copying it and unpacking
  candidates when `compact=1`.
* `total_ms` spans those three intervals. Drafting, token sampling and
  transport to the client are outside this timer.

`gpu_ms` measures the interval on the stream around graph replay, after
capture and before candidate selection. It overlaps the host intervals.
The existing result synchronization completes both events. Timing adds
event overhead even for calls below the threshold.

On the R9700 we used an external HIP event probe without kernel tracing
to alternate three result paths separately for each verification width.
The same resident Qwen4 35B engine ran 2,619 verification graphs, including
warm-up. The table gives medians. The last column subtracts the replay
interval from the wall time from submission through synchronization
for each call before taking the median.

| Rows | Host memory and wait | Calls | Replay (ms) | Top 20 (µs) | Transfer interval (µs) | Wall minus replay (µs) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 2 | Pageable | 269 | 10.97 | 87 | 46 | 177 |
| 2 | Pinned | 270 | 10.96 | 87 | 11 | 143 |
| 2 | Pinned with blocking event | 269 | 10.98 | 87 | 10 | 151 |
| 3 | Pageable | 79 | 11.66 | 131 | 46 | 222 |
| 3 | Pinned | 80 | 11.78 | 131 | 12 | 186 |
| 3 | Pinned with blocking event | 79 | 11.85 | 130 | 10 | 192 |
| 4 | Pageable | 524 | 12.41 | 150 | 47 | 241 |
| 4 | Pinned | 525 | 12.39 | 150 | 12 | 206 |
| 4 | Pinned with blocking event | 524 | 12.41 | 151 | 10 | 213 |

With pageable memory the copy call itself waited for the graph. With
pinned memory it returned in about 3 µs and the wait moved to stream
synchronization. Both paths consumed close to one CPU core during
replay, even when we added a blocking event before synchronization.
The transfer interval includes event and submission overhead. The
roughly 35 µs saving is a small fraction of a verification round.

Resident gfx1201 graph engines now reuse a 2,560-byte pinned host
buffer for compact results, with or without MTP. The first compact
read reserves GPU scratch for the configured verification width.
That avoids invalidating captured graphs when the shortlist grows
from one row to several. Set `TINTERO_QWEN4_RDNA4_PINNED_TOP20=0`
to restore the previous allocation and copy path. A failed host
allocation falls back automatically. Full logits and expert-cache
graphs retain their own result paths.

The parity check below alternates greedy, penalized and seeded requests
on a small model. It compares tokens, prompt logits and draft traces
with the optimization disabled and enabled, first without MTP and then
with MTP. It also checks the timer on compact and full results. On the
R9700 both comparisons passed, including a separate run that forced
the 2,560-byte host allocations to fail.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --resident-top20
TINTERO_QWEN4_MTP=1 TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
  TINTERO_QWEN4_VERIFY_LATENCY_MS=20 python3 tools/qwen4_r9700.py \
    --model "$model" --decode-latency --document ple-corpus.txt --log verify.log
```

An earlier external probe around the original `a4c5d6d8` executable
recorded 1,639 verification graphs. The longest replay was 13.50 ms.
In a 41.27 ms gap during a repeated 4K request, 29.28 ms passed before
submission. In the first 32K request, 32.43 ms of a 46.97 ms gap
preceded submission. These differ from the earlier stalls observed
after submission. Neither this run nor the alternating experiment
reproduced a 48 ms replay.

With the built-in timer set to 0.1 ms, the new engine logged 3,207
verification calls over the warm-up, 15 Python and 15 prose requests
and three 32K code requests. All eight calls above 20 ms instantiated
graphs. Five occurred during warm-up. The other three occurred at
positions 32,768, 32,770 and 32,772 on the first code request, for
three, two and four rows respectively. Their submission phases took
10.72, 8.06 and 7.51 ms. Neither 32K repeat needed a new capture.
The longest GPU interval across all calls was 13.63 ms. The 3,199
calls without capture had a median total of 12.44 ms, a p99 of
13.70 ms and a maximum of 15.12 ms. These timings isolate the cost
of recapture on this run. They leave the previous post-launch delays
unexplained.

We also compared `a4c5d6d8` with the new executable without HIP timing
or kernel tracing. We used the [resident decode inputs](#decode-with-and-without-mtp-on-gfx1201)
and the 512 MiB PLE device cache. Each process warmed up once. We ran
seven requests per shorter input without MTP, ten with MTP and three
32K requests per mode. Speeds are medians, including the first request.
The gap columns show before / after in milliseconds across all client
token intervals for that input and mode. The p99 uses the nearest rank.

| Input | MTP | Before (tok/s) | After (tok/s) | Change | Gap p99 (ms) | Max gap (ms) |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Python, 57 | Off | 105.04 | 105.58 | +0.51% | 12.34 / 11.67 | 20.65 / 17.32 |
| Prose, 4K | Off | 99.09 | 99.38 | +0.29% | 12.64 / 12.57 | 66.06 / 23.93 |
| Code, 32K | Off | 97.79 | 98.19 | +0.41% | 12.96 / 12.96 | 92.36 / 24.99 |
| Python, 57 | On | 214.34 | 215.59 | +0.59% | 16.83 / 16.03 | 20.29 / 17.97 |
| Prose, 4K | On | 152.78 | 153.54 | +0.50% | 17.18 / 16.84 | 316.94 / 17.92 |
| Code, 32K | On | 201.61 | 202.87 | +0.63% | 19.40 / 17.76 | 43.38 / 32.46 |

All 40 paired requests matched on all 257 IDs and both draft counts
within each mode. The 66.06 ms and 316.94 ms gaps occurred during
repeated 4K requests with zero and 16 KiB of process reads respectively.
Host compilation overlapped some runs, including the 316.94 ms outlier.
Storage cache state and host load varied. The sub-percent throughput
changes are small enough to include run-to-run noise, and the lower
maxima do not establish that the rare stalls are gone.

### Reusing attention graphs across prompt lengths on gfx1201

The resident engine used to invalidate every graph whenever any GPU
buffer grew and freed its old address. With `8eef68fc`, an external
probe of HIP allocations, frees, launches and graph destruction
identified two sources of unnecessary invalidation on the R9700.

* During MTP warm-up, attention in the draft head grew three Split-KV
  buffers. This discarded two verification graphs. Short eager passes
  now use the existing verification workspace when available. They
  execute serially on the same stream and fit its row and split limits.
* At longer prompts, the QSA raw dot products and pool scores grew
  with each chunk. Graphs of up to 16 rows skip the raw dot products
  and use separate storage for scores. Growing these two eager buffers
  no longer invalidates graphs. The first sparse chunk reserves space
  for the remaining full chunks, subject to the 32 MiB raw-dot budget.
  Selection and GEMM still use the actual pool count. The protocol
  supplies the remaining prompt length and PLE still looks ahead at
  most two windows.

The change requires resident experts, enabled graphs and the gfx1201
decode path. `TINTERO_QWEN4_RDNA4_REUSE_ATTN=0` restores the previous
attention allocation behavior. Buffers that can be referenced by a
graph still invalidate it when their addresses change.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --resident-graph-reuse
```

The synthetic check uses 128-token chunks and prompt lengths of 128,
256, 384, 451 and 128. It compares tokens, prompt logits, proposals
and verification positions and widths. The longer inputs went from
six captures to zero with both default and single-token arithmetic.

On the 35B IQ3_XXS model, each MTP process used FP16 KV, a 135,168-token
context, a 512 MiB PLE device cache and no prefix reuse. After the 4K
warm-up it ran the 57-token Python and 4K prose prompts, three 32K code
requests and one 128K code request. Both code inputs used the same
corpus prefix followed by the Python task. The engine timed graph
verification with `TINTERO_QWEN4_VERIFY_LATENCY_MS=0.1` alongside the
external HIP probe. No kernel tracing was enabled.

| MTP request | Captures before / after | First token gap (ms) before / after | Decode (tok/s) before / after |
| --- | ---: | ---: | ---: |
| 4K warm-up | 5 / 3 | 27.96 / 27.98 | 149.93 / 158.01 |
| First 32K | 3 / 0 | 32.10 / 19.77 | 191.98 / 194.50 |
| Second 32K | 0 / 0 | 17.74 / 17.94 | 203.87 / 203.55 |
| Third 32K | 0 / 0 | 17.82 / 17.76 | 203.05 / 203.28 |
| 128K | 0 / 0 | 17.00 / 17.07 | 168.43 / 168.91 |

The gap measures client time between the first and second output tokens.
At 32K, QSA grew the two buffers 56 times in total before the change
and twice afterwards. The first three verification calls at positions
32,768, 32,770 and 32,772 took 68.41 ms combined before and 40.55 ms
after. Their submission phases fell from 27.26 to 0.34 ms. GPU replay
time was similar at 37.46 and 37.29 ms. At 128K the buffers were
already at their 32 MiB and 8 MiB limits in both runs. All 1,607
output IDs and both draft counts matched across the seven requests.

These are individual measurements, sensitive to disk and host activity.
The first 32K prefill took 11.35 s before and 12.07 s after. Time
waiting for PLE read-ahead rose from 9.32 to 10.53 s in that request.
Both repeats took about 6.1 s in each process. At 128K prefill took
37.92 and 35.93 s. These results establish a reduction in graph
captures but do not show a consistent prefill or steady decode speedup.

Without MTP we repeated the sequence through 32K with a 65,536-token
context. All 1,350 IDs matched across six requests. The first 32K
request went from 56 QSA reallocations to two and from one decode
graph replacement to zero. The first output gap fell from 28.27 to
13.62 ms. During the Python request both runs still replaced the
decode graph after a shared projection buffer grew.

The initial 4K warm-up without MTP had a 20.45 ms first gap before
and 109.06 ms after. In the latter, the probe recorded the first
graph launch 9.03 ms into the gap, leaving 100.02 ms until the
next client token. No buffer was freed in that interval. The probe
cannot separate GPU execution from host or client delays here.

### Recurrent decode and speculative rollback on gfx1201

On the R9700, the recurrent kernels in `50f1bb40` accounted for 14.0%
of summed decode kernel time with MTP and 5.1% without it. With MTP,
the largest recurrent costs were the DeltaNet update during verification
and replaying the accepted prefix after a rejection. Without MTP, the
single-token update took 10.04 µs per layer at the median. Convolution
and Q/K normalization added two launches per recurrent layer.

The [engine](../../src/qwen4/gpu_engine.cu) now assigns four 256-thread
blocks per value head to short DeltaNet updates and rollback with
128-channel heads, 16, 32 or 48 value heads and up to 16 tokens.
Each wave processes four independent rows in sequence. The reduction
order within a row stays the same, and the kernel still saves the
original state before verification. A HIP event sweep with 30 rotating layer
states found regressions for some rounds with four and 64 heads, so
those shapes keep the original grid. Longer chunks are unchanged.

For single-token decode, [one wave](../../src/qwen4/recurrent.cuh)
now computes the four-tap convolution, SiLU and Q/K normalization
for one 128-channel head. The device position selects the ring slot
on each graph replay. The kernel saves the unfiltered input there
and leaves the adjacent gate values untouched. Other tap counts and
channel widths keep the separate kernels.

Set `TINTERO_QWEN4_RDNA4_RECURRENT_DECODE=0` to disable these two
changes. They also require both `TINTERO_QWEN4_RDNA4_DECODE` and
`TINTERO_QWEN4_RDNA4_RECURRENT` to be enabled. The prefill WY path
is independent of the new switch.

```sh
ctest --test-dir build-hip -R qwen4_recurrent_test --output-on-failure
python3 tools/qwen4_gpu_parity.py build-hip/tintero --recurrent-decode
```

The unit test compares the fused output, gate and ring bit for bit
at all four starting slots. An additional isolated comparison covered
180 cases across 16, 32 and 48 value heads, two and 16 key heads,
merged and separate projections, and verification widths 2 through
16. The raw output, final state, initial snapshot and rollback state
all matched the original grid bit for bit.

The synthetic parity test compares token IDs, logits and draft traces
with the switch off and on for each of the three head counts. All
nine cases passed, covering plain decode and MTP with both settings
of `TINTERO_QWEN4_VERIFY_DECODE_MATH`. Each MTP case requires a
rejection followed by another round to exercise the restored state.

The [resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
used Qwen4-35B-A3B-GSQ-RCO IQ3_XXS, FP16 KV, a 512 MiB PLE cache
in VRAM and a 65,536-token context without prefix reuse. After a
65-token warm-up, each process ran three requests per input. The
table reports median tokens/s for the 256 greedy steps after the
first token. All 4,626 output IDs across the 18 paired requests
matched within each mode, as did the counts of drafts offered and
accepted.

| Input | MTP | `50f1bb40` (tok/s) | Optimized (tok/s) | Change |
| --- | :---: | ---: | ---: | ---: |
| Python, 57 | Off | 105.58 | 107.05 | +1.39% |
| Spanish prose, 4,096 | Off | 99.24 | 100.79 | +1.56% |
| Repository, 32,768 | Off | 98.29 | 99.83 | +1.56% |
| Python, 57 | On | 215.45 | 228.30 | +5.96% |
| Spanish prose, 4,096 | On | 152.48 | 164.99 | +8.20% |
| Repository, 32,768 | On | 200.62 | 213.68 | +6.51% |

Physical reads varied on the first request for each input. Comparing
only the means of the last two requests, when the engine recorded
zero physical read bytes during decode, gave gains of 1.19–1.39%
without MTP and 5.92–7.72% with MTP. These are small samples on
one card. The throughput gains do not imply shorter worst-case gaps
between tokens.

For the kernel breakdown, each binary ran the 4,096-token prose
prompt once per mode under `rocprofv3 --kernel-trace` with
`--ctx 8192 --gen 129`. Times below sum the GPU dispatches for
128 steps after the prefill top-20 result was copied back. They
exclude the host and gaps between dispatches. The throughput table
above uses separate runs without the profiler.

| GPU work | MTP | `50f1bb40` (ms) | Optimized (ms) | Change |
| --- | :---: | ---: | ---: | ---: |
| Convolution, SiLU and Q/K normalization | Off | 15.769 | 7.290 | −53.8% |
| All recurrent kernels | Off | 54.420 | 46.380 | −14.8% |
| DeltaNet verification | On | 57.579 | 14.819 | −74.3% |
| DeltaNet rollback | On | 24.449 | 8.198 | −66.5% |
| All recurrent kernels | On | 97.237 | 38.006 | −60.9% |

Without MTP, the fused kernel replaced 7,680 launches with 3,840.
The single-token DeltaNet update was unchanged. Quantized GEMV
remained the largest cost at 355.3 ms, including 94.1 ms for the
128 Q6_K vocabulary projections over 248,320 rows.

With MTP, both traces contained 1,800 DeltaNet verification launches
and 900 rollback launches. Both runs accepted 68 of 116 drafts.
Grouped IQ gate/up took 62.6 ms after the change, followed by Q5_K
and Q6_K multi-row GEMV at 52.7 and 51.4 ms respectively. All 129
output IDs matched the baseline in each mode.

### Single-token GEMV and IQ expert projections on gfx1201

The [engine](../../src/qwen4/gpu_engine.cu) overlaps loads from
consecutive 256-weight blocks in two decode paths on the R9700.
Each lane keeps the original FP32 accumulation order, and the wave
reduces the same partial sums.

* Single-token Q5_K and Q6_K GEMV unrolls four blocks at input width
  2,048 and two at width 4,096. Split-K and the multi-token Q8_1
  verification kernels keep their existing dispatch.
* For separate gate and up tensors, single-token decode unrolls all
  eight blocks for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. This
  requires model width 2,048, expert width 512 and eight routes.
  The expert cache still maps the selected IDs to physical rows.

Set `TINTERO_QWEN4_RDNA4_DECODE_PROJECTIONS=0` to turn off both
specializations. They also respect `TINTERO_QWEN4_RDNA4_DECODE=0`.
The dense kernels additionally require `TINTERO_QWEN4_RDNA4_K_GEMV`.
All three switches default to on for gfx1201.

The engine retains grouped MTP verification. An experimental build
that processed one IQ2_S or IQ3_S slot at a time lost about 3% on
the three resident inputs. Restoring the previous gate/up kernel
alone left the slowdown in place. The shared dot product also
forced an unroll count of one on generic callers, including the
two-block grouped down projection. Only the new specializations
now set an explicit unroll count.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --decode-projections
```

The synthetic test toggles the new switch on a four-layer GGUF
with Q5_K attention, Q6_K recurrent output and separate IQ3_S
expert tensors. It checks prompt logits and greedy output IDs
without MTP, then includes proposal traces in both verification
modes. A separate direct kernel comparison matched FP32 outputs
and guard regions bit for bit in 35 cases. The 25 dense cases
included 2,047, 2,048 and 2,049 output rows. The ten MoE cases
covered all five IQ formats with direct and remapped expert IDs.

The [resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
compared the new build with `22905678` on Qwen4-35B-A3B-GSQ-RCO
IQ3_XXS. It used FP16 KV, a 512 MiB PLE cache in VRAM, a 65,536-token
context and no prefix reuse. Each process generated 65 warm-up tokens,
then ran three requests per input. The table shows median tokens/s
for 256 greedy steps after the first token.

| Input | MTP | `22905678` (tok/s) | Optimized (tok/s) | Change |
| --- | :---: | ---: | ---: | ---: |
| Python, 57 | Off | 107.50 | 118.19 | +9.95% |
| Spanish prose, 4,096 | Off | 101.24 | 110.91 | +9.56% |
| Repository, 32,768 | Off | 100.22 | 109.21 | +8.97% |
| Python, 57 | On | 226.80 | 228.65 | +0.81% |
| Spanish prose, 4,096 | On | 164.19 | 165.21 | +0.62% |
| Repository, 32,768 | On | 212.73 | 212.64 | −0.04% |

All 4,626 IDs across the 18 paired requests matched within each
mode, including the first token. Draft counts also matched. The
differences with MTP were under 1% and are consistent with variation
between runs. Comparing the means of just the last two requests per
input, all with zero physical read bytes during decode, gave gains
of 9.06–9.86% without MTP.

First-request latency varied on this host. A preliminary non-MTP
baseline run during compilation had a 7.93 s gap on the 32K input.
The table uses a fresh baseline run without concurrent compilation.
An intermediate build also had 48 gaps over 25 ms on its first 32K
request without a concurrent build. The longest gap on that request
in the final run was 12.4 ms. The cause of the earlier stalls is
unresolved.

Separate `rocprofv3 --kernel-trace` runs used the 4,096-token prose
input, `--ctx 8192 --gen 129` and the same FP16 KV and PLE settings.
The table sums GPU time over the 128 steps after prompt sampling
without MTP. Gate/up includes the unchanged IQ1_M layer.

| Projection | Launches | `22905678` (ms) | Optimized (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| Q5_K | 4,736 | 115.370 | 108.839 | −5.66% |
| Q6_K internal | 1,152 | 19.919 | 18.935 | −4.94% |
| Q6_K vocabulary | 128 | 94.051 | 85.075 | −9.54% |
| IQ gate/up | 5,120 | 191.919 | 98.175 | −48.85% |

With MTP, the sum of grouped and separate MoE down kernel times
was 45.145 ms on the baseline, 67.614 ms with forced single-block
iteration and 45.037 ms in the final build. Each trace included
2,500 down launches. All 129 output IDs matched the baseline in
each mode. Both final and baseline MTP traces accepted 68 of 116
proposals.

### HC mixing and IQ expert reduction during decode on gfx1201

The [mixer](../../src/qwen4/mixer.cuh) specializes Q8_0 projections
for four streams of width 2,048 and rank 256. For one token, a lane
loads eight weights and two FP32 vectors per group. Eight waves
split the down projection and add their partial sums in the original
order. The up projection accumulates the four streams in order.
A 256-row down projection launches four extra blocks that return
before accessing memory. This avoids the slow 2,048-wave grid on
the R9700. The guard also covers the BF16 and Q4_K heads.

For two to four verification tokens, the engine can quantize the
normalized input during RMSNorm and quantize both the low-rank and
hidden activations inside the up projection. The next projection can
reuse the packed hidden state. This applies to Q8_0 mixers outside
batched verification and keeps the existing exact-row fallback.
The usual `TINTERO_QWEN4_OPT_QFUSE` and
`TINTERO_QWEN4_OPT_HC_FUSED_H` overrides still apply.

For single-token MoE down, the compiler now knows the model width
(2,048), expert width (512) and route count (eight) for IQ2_XXS,
IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S. The kernel preserves the expert
cache lookup and the order of the weighted sum.

Set `TINTERO_QWEN4_RDNA4_DECODE_REDUCTIONS=0` to restore the previous
dispatch. The new paths also require `TINTERO_QWEN4_RDNA4_DECODE`
and their respective `TINTERO_QWEN4_RDNA4_MIXER` or
`TINTERO_QWEN4_RDNA4_MOE_DOWN` flag. All default to on for gfx1201.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --decode-reductions
```

The synthetic GGUF covers separate and merged HC injections. It
compares prompt logits and greedy output IDs with the switch off
and on, plus draft traces with both verification arithmetic modes.
The mixer unit test checks the low-rank vector, scatter weights,
hidden output and untouched slots bit for bit for 256 and 260 rows.
A separate GPU comparison matched the original FP32 MoE outputs
and guard regions bit for bit for all five IQ formats, both with
direct expert IDs and with a nontrivial cache mapping.

The [resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
used Qwen4-35B-A3B-GSQ-RCO IQ3_XXS, FP16 KV, a 512 MiB PLE cache
in VRAM, a 65,536-token context and no prefix reuse. Each process
generated 65 warm-up tokens. The table compares median tokens/s
over three requests per input, timing 256 steps after the first token.

| Input | MTP | `6ed78d51` (tok/s) | Optimized (tok/s) | Change |
| --- | :---: | ---: | ---: | ---: |
| Python, 57 | Off | 118.19 | 122.46 | +3.61% |
| Spanish prose, 4,096 | Off | 110.91 | 114.83 | +3.53% |
| Repository, 32,768 | Off | 109.21 | 113.04 | +3.50% |
| Python, 57 | On | 228.65 | 234.81 | +2.70% |
| Spanish prose, 4,096 | On | 165.21 | 170.16 | +3.00% |
| Repository, 32,768 | On | 212.64 | 219.42 | +3.19% |

All 4,626 token IDs in the 18 paired requests matched within each
mode. Draft and acceptance counts matched as well. The last two
requests per input recorded zero physical read bytes during decode.
Comparing just their means gave gains of 3.51–3.63% without MTP and
2.76–3.02% with MTP.

The first 32K request without MTP had one 99.1 ms gap between
tokens and ran at 103.85 tokens/s, down from 105.11. The longest
gap in its two repeats was 11.8 ms. With MTP the longest gap rose
from 22.4 to 25.5 ms, also on the first 32K request. The cause is
unresolved. The medians include the first requests.

Separate `rocprofv3 --kernel-trace` runs used the 4,096-token prose
prompt with `--ctx 8192 --gen 129`. The table sums GPU kernel time
for 128 steps after prompt sampling without MTP. Launch counts were
the same in both runs. The HC rows include the BF16 head.

| GPU work | Launches | `6ed78d51` (ms) | Optimized (ms) | Change |
| --- | ---: | ---: | ---: | ---: |
| HC down | 10,368 | 74.716 | 63.401 | −15.14% |
| HC up and reduction | 10,368 | 65.483 | 54.851 | −16.24% |
| MoE down and reduction | 5,120 | 65.376 | 51.279 | −21.56% |
| Total | 25,856 | 205.575 | 169.531 | −17.53% |

For the 128 BF16 head projections, padding the grid reduced median
kernel time from 27.16 to 8.36 microseconds. Across all kernels,
GPU time fell from 947.047 to 912.039 ms. These sums exclude host
work and gaps between dispatches.

With MTP, 4,800 Q8_0 mixers each saved three quantization launches.
Standalone Q8_1 launches across the model fell from 19,629 to 5,229.
The fused up projection includes work previously done separately.
Summing HC projections, HC RMSNorm and all standalone Q8_1 kernels
gave 110.467 ms before and 104.953 ms after the change.

The first optimized MTP trace recorded 687.391 ms across all kernels
versus 635.855 ms for the baseline. Two individual Q5_K and Q6_K
dispatches took 36.625 and 18.744 ms. The medians for those same
kernel shapes were 18.40 and 684.32 microseconds, close to the
baseline values of 18.28 and 684.38 microseconds.
A repeat with the same binary took 629.129 ms across all kernels,
including 104.283 ms for HC, RMSNorm and standalone Q8_1. No single
dispatch exceeded 0.7 ms in that repeat. Both traces retained the
same 80,753 launches, down from 95,153. All 129 IDs matched the
reference in each mode. All three MTP runs accepted 68 of 116 drafts.

### Short MoE groups on gfx1201

The [eight-way router](../../src/qwen4/moe_route.cuh) uses a block of
256 threads for up to 16 tokens. One slot per thread covers all 128
possible assignments and lets the block clear all 256 expert counters
in parallel. Windows of 17 to 2,048 tokens keep 1,024 threads and
16 slots per thread. The [router test](../../tests/qwen4_router_fp32_test.cu)
checks ties on both sides of the cutoff, including the inverse mapping
from each route to its position in the bucket.

During single-request MTP verification with two to four tokens, each
token can select a given expert only once. The grouped IQ gate/up
kernel therefore processes each nonempty bucket in a single pass.
At model width 2,048, expert width 512 and eight routes, the gate/up
and down kernels also tell the compiler that the weight row index
is uniform across each Wave32. The arithmetic order stays the same.

Use `TINTERO_QWEN4_RDNA4_GROUPED_MOE=0` to disable the grouped
verification specialization. `TINTERO_QWEN4_RDNA4_MOE_ROUTE=0`
disables the wave router and its bucket kernel.

On Ubuntu 26.04.1 LTS with kernel 7.0.0-48, the Radeon AI PRO R9700
ran two gfx1201 release binaries built before the OS upgrade. One used
`b49925a5` and the other used these changes. Both used
Qwen4-35B-A3B-GSQ-RCO IQ3_XXS, an FP16 KV cache, 512 MiB of PLE
cache in VRAM, greedy sampling and no prefix reuse.
After a warm-up, each measurement covered 256 decode steps following
the first output token. The table reports medians of six requests
per input and mode across two rounds of three. The second round
reversed the order of the binaries.

| MTP | Input | Baseline (tok/s) | Updated (tok/s) | Change |
| --- | --- | ---: | ---: | ---: |
| On | Python, 57 | 240.79 | 242.54 | +0.73% |
| On | Prose, 4K | 174.02 | 175.23 | +0.69% |
| On | Code, 32K | 226.44 | 227.88 | +0.63% |
| Off | Python, 57 | 123.62 | 123.56 | -0.04% |
| Off | Prose, 4K | 115.68 | 115.80 | +0.10% |
| Off | Code, 32K | 114.62 | 114.64 | +0.02% |

All 9,252 output IDs matched within each mode, along with the counts
of drafts offered and accepted.

Two alternating pairs of `rocprofv3` traces used the 4K prose prompt
with MTP, `--ctx 8192 --gen 129`. Times sum the kernel durations over
the 128 decode steps after prompt sampling.

| GPU work | Launches | Base 1 (ms) | Updated 1 (ms) | Base 2 (ms) | Updated 2 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Grouped IQ gate/up | 2,400 | 62.513 | 61.515 | 62.236 | 61.383 |
| Grouped down | 2,400 | 43.158 | 41.553 | 42.883 | 41.486 |
| Expert buckets | 2,437 | 5.021 | 4.463 | 5.016 | 4.435 |
| Combined | 7,237 | 110.692 | 107.531 | 110.136 | 107.305 |
| All kernels | 80,753 | 609.429 | 606.831 | 607.763 | 606.307 |

The combined GPU time for the three operations fell by 2.71% on
average, from 110.41 to 107.42 ms. The corresponding change across
all kernels was 0.33%. Each trace produced the same 129 IDs and
accepted 68 of 116 drafts. A fresh build on Ubuntu 26.04.1 reproduced
those IDs and acceptance counts on the same input.

The MTP gains are small. The first baseline round included storage
reads during decode after reboot. The second round recorded none
for either binary. The short and 4K MTP results changed direction
between rounds. Only the 32K case improved in both rounds with MTP
(+0.50% and +0.67%). The measured gains depend on the input and
cache state.

## Test kit

`tools/qwen4_hip_testkit.sh` runs every step, keeps going after a failure, and packs the logs into one `.tar.gz`. The parity step needs `numpy`.

```sh
python3 -m venv .venv && .venv/bin/pip install numpy
PYTHON=.venv/bin/python tools/qwen4_hip_testkit.sh --build \
  --model /nvme/Qwen4-35B-A3B-Q4_K_M.gguf --mtp /nvme/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

1. Unit tests cover MMA emulation, both RDNA 3 native FP16 WMMA products against host references, top-20, head proxy, IQ decoding (`qwen4_iq_lowbit_test`), elastic VMM, QSA pool selection, the gfx1201 FP32 and FP16 projections, the four-stream mixer, the recurrent kernels and the eight-expert reduction.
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
| Wrong tokens in long prompts, right with `TINTERO_QWEN4_MOE_FP16=1` | INT8 Q4_K expert kernels (emulated `mma16832_s8` or `__dp4a`). By default the low-bit IQ formats use the FP16 tiles on HIP (unless `TINTERO_QWEN4_IQ_I8=1` is set), so they are not affected. |
| Wrong tokens, right with `TINTERO_QWEN4_NO_WY=1` | GatedDeltaNet chunk kernels |
| Wrong tokens, right only with `TINTERO_QWEN4_FP32=1` | an emulated FP16 product or hipBLAS; FP32 avoids every emulated product |
| Wrong top tokens with sampling | `TINTERO_QWEN4_TOP20=0` (hipCUB block sort) |
| Out of GPU memory at load | `TINTERO_QWEN4_EXPERT_CACHE_MIB=15000`, a smaller `--ctx`, or no MTP head |
| Out of RAM | `TINTERO_QWEN4_HOST_CACHE_MIB=2048` |
| A kernel fault without a name | `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 AMD_LOG_LEVEL=3` and the last kernel in the log; `sudo dmesg | grep -i amdgpu` |

The engine prints `native Qwen4 CUDA` on stderr in the HIP build too; the name refers to the engine, not the vendor.
