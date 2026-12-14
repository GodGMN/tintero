# Native Qwen4 on AMD (HIP)

The native Qwen4 engine builds for RDNA 2 (`gfx1030`–`gfx1036`), RDNA 3 and 3.5 (`gfx1100`–`gfx1103`, `gfx1150`, `gfx1151`), and RDNA 4 (`gfx1200`, `gfx1201`) from the same sources as the CUDA engine, through the HIP shim in `include/strata/hip_compat`. Support is experimental. The mixed-quant port was built with ROCm 7.2 and run on an RX 7900 XT (`gfx1100`). Other AMD targets were not covered by this run.

## What differs from CUDA

| Piece | CUDA | HIP |
|---|---|---|
| Tensor-core products (`mma.sync` m16n8k16 FP16 and m16n8k32 INT8) in the MoE prompt tiles, the INT8 Q4_K experts, GatedDeltaNet chunks and prompt attention | PTX instructions | [`src/qwen4/mma_emulation.cuh`](../../src/qwen4/mma_emulation.cuh): each lane gathers its rows and columns with DPP and `ds_bpermute` and multiplies with `v_dot2_f32_f16` or `v_dot4_i32_iu8` (`v_dot4_i32_i8` on RDNA 2). Same fragments and results. On `gfx1100`, the FP16 routed-expert prompt tiles and the `S = K @ Q^T` product of both flash-attention kernels bypass this emulation and use native wave32 WMMA directly. |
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
  qwen4_mma_wmma_parity_test qwen4_dense_wmma_parity_test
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

## Test kit

`tools/qwen4_hip_testkit.sh` runs every step, keeps going after a failure, and packs the logs into one `.tar.gz`. The parity step needs `numpy`.

```sh
python3 -m venv .venv && .venv/bin/pip install numpy
PYTHON=.venv/bin/python tools/qwen4_hip_testkit.sh --build \
  --model /nvme/Qwen4-35B-A3B-Q4_K_M.gguf --mtp /nvme/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

1. Unit tests of the ported pieces (seconds): the MMA emulation and both native FP16 WMMA products against host references, top-20, head proxy, elastic VMM, the QSA top-k selection, and `qwen4_iq_lowbit_test`, which checks the low-bit block decoder against ggml's `dequantize_row_*` on the host and on the GPU for every IQ2/IQ3/IQ1 format.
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
