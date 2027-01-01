# Native Qwen4 on AMD (HIP)

See [selective KV on gfx1201](SELECTIVE_KV.md) for the experimental Q8 history, FP16 window and checkpoint tests.
See [four simultaneous coding requests](FOUR_SESSIONS.md) for the experimental Q8 MTP verification path and its 256K benchmark.

The native Qwen4 engine builds for RDNA 2 (`gfx1030`–`gfx1036`), RDNA 3 and 3.5 (`gfx1100`–`gfx1103`, `gfx1150`, `gfx1151`), and RDNA 4 (`gfx1200`, `gfx1201`) from the same sources as the CUDA engine, through the HIP shim in `include/strata/hip_compat`. Support is experimental. The mixed-quant port was built with ROCm 7.2 and run on an RX 7900 XT (`gfx1100`). The Strix Halo checks below cover the single-request path on an AMD Radeon 8060S (`gfx1151`).

On the R9700, eligible resident Qwen4-35B-A3B IQ3_XXS runs with FP16 KV
use 2,048-token prefill and preserve sensitive 1,024-token GEMM shapes by default.
With prefix reuse enabled, the last checkpoint can fall halfway through
a block. See [adaptive prefill](#r9700-adaptive-prefill) for eligibility,
overrides and measurements with and without MTP.

## Strix Halo single-request verification

On gfx1151, strict single-slot MTP verification uses fused kernels by
default for the 40-layer, 2048-wide model on one GPU. Set
`TINTERO_QWEN4_HALO_VERIFY=0` for the unfused control. Keep the same
weights, draft settings, prompt and prefill chunk size when comparing
the two. `TINTERO_QWEN4_SPEC_STATS=1` prints `gfx1151 fused verification`
when the path is enabled. Disable statistics for throughput runs.

For two to eight rows, the recurrent kernel saves the incoming state,
updates each head in registers, then normalizes and gates its output in
the same workgroup. The saved state is needed when the target rejects a
draft. Compatible MoE layers group routes as the router selects experts.
The projection kernels share activations across adjacent output rows.
Unsupported shapes keep their existing dispatch.

The [IQ3_XXS coding preset](native-iq3-xxs-code-gfx1151.json) uses six
draft steps, a 0.75 confidence threshold and the bundled 40,960-token
draft vocabulary plus an 8,192-entry FIFO. Run from the repository root
with both GGUF shards together. The preset targets a single request
with a 131,072-token context on a 128 GB Ryzen AI Max+ 395.

```sh
python3 -m serve.server --engine tintero \
  --config docs/qwen4/native-iq3-xxs-code-gfx1151.json \
  --model "$MODEL"
```

The preset also enables `TINTERO_QWEN4_HALO_PREFILL=1` for wide dense
WMMA tiles, routed expert projections and a fused HC down projection
that writes the activated FP16 rank and four FP32 scatter weights.
This switch is independent of verification. The preset sets
`TINTERO_QWEN4_PREFILL_CHUNK=4096`. Changing the chunk size can change
floating-point results and greedy output, even with fusion disabled.
The [Q4_K_M coding preset](native-q4-k-m-code-gfx1151.json) keeps the
engine's default chunk size. Both presets disable prefix reuse for
independent requests. For greedy timing, send `temperature: 0` and
`reasoning_effort: "none"` in each request. The server defaults allow
sampling and reasoning.

Build the following targets with tests enabled, then run on gfx1151.

```sh
cmake --build build --target tintero qwen4_mixer_test qwen4_recurrent_test qwen4_moe_route_test
build/qwen4_mixer_test
build/qwen4_recurrent_test
build/qwen4_moe_route_test
python3 tools/qwen4_gpu_parity.py build/tintero --halo-verify
```

## Experimental resident MTP graphs on Strix Halo

On gfx1151, set `TINTERO_QWEN4_MTP_GRAPH=1` to capture the MTP draft step
for a single slot with fully resident experts and a draft head proxy.
Leaving it unset preserves eager resident drafting on this GPU.
`TINTERO_QWEN4_MTP_GRAPH=0` disables the draft graphs, including those
used with the expert cache. Target verification has its own graph.

Run this check on gfx1151 before benchmarking a new build.

```sh
python3 tools/qwen4_gpu_parity.py build/tintero --resident-mtp-graph
```

It compares prompt logits, draft proposals, acceptance and output tokens
with eager execution across several prompt lengths. It fails if no graph
is replayed. For a real model set `TINTERO_QWEN4_SPEC_STATS=1` as well
and check the resident MTP graph counts on stderr at engine shutdown.
Each row count warms up before capture. Changes to scratch addresses can
require recapture. A zero replay count means the run did not demonstrate
graph reuse.

### Coding experiments

All switches below default to off. The synthetic parity check covers
single-step graphs, direct inputs, fixed chains and hybrid chains at confidence thresholds
0 and 0.75. Use a real Qwen4 model for the coding vocabulary and FIFO.

| Switch | Effect |
|---|---|
| `TINTERO_QWEN4_MTP_FIXED_CHAIN=1` | With resident graphs and device embeddings, capture the requested depth and return all picks in one transfer. The host keeps the confidence-qualified prefix. Discarded steps still cost GPU time. |
| `TINTERO_QWEN4_MTP_HYBRID=1` | Read the first pick and check confidence before capturing the remaining two or more steps together. Requires resident graphs and device embeddings. Select either hybrid or fixed chains. |
| `TINTERO_QWEN4_MTP_SUFFIX=1` | With fast verification, suffix-first and `TINTERO_QWEN4_SUFFIX_STATE_ONLY=1`, update only KV and the pooled index when a direct suffix supplies the proposals. |
| `TINTERO_QWEN4_MTP_IQ3_DOWN=1` | Experimental IQ3_XXS grouped down projection for 2–8 rows, width 2048 and FFN 512. Quantizes intermediate activations to Q8_1. This can change target tokens. Reject divergent runs before comparing throughput. |
| `TINTERO_QWEN4_MTP_DIRECT=1` | On single-slot gfx1151 with resident experts and embeddings, read chained residuals directly, omit the final graph save and fuse eager embedding and input setup for up to four rows. |
| `TINTERO_QWEN4_MTP_ADAPTIVE=1` | In single-request mode, compare adjacent depths over eight eligible rounds each. Switch for a reduction of at least 3% in milliseconds per token, up to the configured MTP depth. Each request starts at the maximum. |
| `TINTERO_QWEN4_MTP_DEPTH_STATS=1` | Report totals by requested depth and conditional matches by proposal position. Direct suffix rounds are excluded. Verify time includes any suffix extension. |

Run each experiment with the same model, seed and prompts. Repeat for
IQ3_XXS and Q4_K_M. The coding harness uses the same IQ3 coding preset
for both and checks the output against seeded serial verification.

```sh
for features in graph direct chain adaptive "graph chain direct adaptive"; do
  python3 tools/qwen4_mtp_bench.py build/tintero "$MODEL" --coding-ab \
    --code-suite --length 512 --repeat 3 --mtp-features $features || break
done
```

Each candidate runs between two control processes. For `chain` alone
both controls use graphs. Include `graph chain` to compare against eager
controls. Chain experiments disable host PLE draft hints in every arm
because those hints need the intermediate IDs. The harness requires
FIFO uploads, depth telemetry and evidence that each requested feature
ran. JSON rows include milliseconds per decoded token and acceptance
by position. The process totals appear on stderr as `MTP_WORK`.

### Repository edits on gfx1151

Run the rollback and IQ3 checks separately. The IQ3 check compares greedy
output with the normal grouped projection and reports the first divergence.
The IQ3 dispatch counter counts host submissions including graph capture,
so it does not count every replay.

```sh
python3 tools/qwen4_gpu_parity.py build/tintero --halo-suffix
python3 tools/qwen4_gpu_parity.py build/tintero --halo-iq3
for feature in hybrid suffix iq3; do
  python3 tools/qwen4_mtp_bench.py build/tintero "$MODEL" --coding-ab \
    --repo-suite 4096 16384 32768 65536 131072 --length 1024 --repeat 2 \
    --mtp-features "$feature" || break
done
```

Use `iq3` only with IQ3_XXS down weights. As with fixed chains, a
`hybrid` comparison enables graphs in both controls and disables host
draft hints in every arm. Add `graph` explicitly to use eager controls.

Each budget includes the output allowance. The suite sends real Qwen4
sources and four successive in-memory revisions of `cache_decay.hpp` as
tool results with simulated build feedback. It asks for a typo fix, a
boundary change, a rename and two compile-time tests. The revisions
use reference edits so every engine sees the same prompts. The tool
never executes generated code. It requires the expected source after
thinking, allowing an optional Markdown fence. Equivalent alternatives
with different formatting can fail. The `useful_code_ms` field measures
time from request submission through the last token of the expected
code, including prefill and reasoning. A missing match gives null and
invalidates the comparison.

### Draft head and project vocabulary

On gfx1151, `TINTERO_QWEN4_MTP_FUSED=1` uses one workgroup to find the
histogram cutoff and collect candidate IDs. This saves one launch but
reduces parallelism. `TINTERO_QWEN4_MTP_HEAD=1` adds a variable budget
using the approximate gap between the top two proxy logits. Gaps of
at least 4, 2 and 1 choose 256, 512 and 1024 rows respectively. Smaller
gaps keep up to 2048. The configured proxy size remains an upper bound.
These thresholds are experimental. A smaller shortlist can change the
draft winner and estimated confidence. Check acceptance and final tokens.

`TINTERO_QWEN4_MTP_PROJECT=1` seeds each request's FIFO by prompt token
frequency with recency breaking ties. Generated tokens then enter the
usual FIFO. To build optional 8192 and 16384 row tables from explicit
local files, use a matching Qwen4 GGUF and keep calibration files separate
from benchmark tasks.

```sh
python3 tools/qwen4_draft_vocab.py --gguf "$MODEL" --out "$OUT/vocab" \
  --project src/qwen4/attention.cpp src/qwen4/moe.cpp CMakeLists.txt
python3 tools/qwen4_mtp_bench.py build/tintero "$MODEL" --coding-ab --code-suite \
  --mtp-features project --project-vocab "$OUT/vocab/qwen4-project-8192.u32"
```

Half the rows come from the shipped ranking including required bytes
and control IDs. Project frequencies fill the remaining slots with the
shipped ranking as fallback. The generated tables inherit the seed's
[attribution and license requirements](../../data/qwen4-draft/README.md).

### Offline simulation and resumable search

```sh
python3 tools/qwen4_mtp_bench.py build/tintero "$MODEL" --code-suite --trace \
  --serial-verify --length 512 > "$OUT/requests.jsonl" 2> "$OUT/trace.log" &&
python3 tools/qwen4_mtp_sim.py "$OUT/trace.log" > "$OUT/estimates.jsonl"
python3 tools/qwen4_mtp_tune.py build/tintero "$MODEL" "$OUT/search" --length 512
```

Collect a separate trace for each model and machine with sequential drafts
and no fixed, hybrid or adaptive depth switches. Trace mode sweeps depths
1–7 at zero threshold. Each complete round records context position,
accepted count, draft/verify/keep times in ms and per-pick confidences.
Only the stderr lines starting with `MTP_TRACE` enter the simulator.
The simulator uses deepest observed prefixes and median costs for each
width from the same 4096-token context band. It skips incomplete bands.
It charges for the first rejected low-confidence pick. Estimates omit
changes to future trajectories and are only for screening.

The tuner starts fresh processes and clears inherited Qwen4 overrides.
It compares each candidate against two controls and checks seeded serial
token parity. It skips invalid runs or control drift above 5%, combines
positive results, and retests up to three finalists with another seed.
The score is the median decode gain over the faster control. Use
`--features graph hybrid head project iq3` to narrow the search and include
the optional IQ3 kernel. Use `--project-vocab FILE` with `project` to try
one calibrated table. An optional `--repo-suite 4096 16384` replaces
the coding suite with checked repository edits.

Repeat the same command to reuse completed trials, including recorded
failures. Interrupted trials restart. Use a fresh directory after changing
the configuration or to retry failed checks. The manifest checks file
hashes for code and binaries and file metadata for model shards. Logs and
request rows stay in the output directory. Review `report.json` and the
optional `candidate.json` before using the preset. Nothing is installed.

## What differs from CUDA

| Piece | CUDA | HIP |
|---|---|---|
| Tensor-core products (`mma.sync` m16n8k16 FP16 and m16n8k32 INT8) in the MoE prompt tiles, the INT8 Q4_K experts, GatedDeltaNet chunks and prompt attention | PTX instructions | [Native INT8 WMMA](../../src/qwen4/iq_wmma.cuh) for IQ expert tiles on `gfx1201`; native wave32 FP16 WMMA on `gfx1100` for FP16 routed-expert prompt tiles and `S = K @ Q^T` in flash attention; [general emulation](../../src/qwen4/mma_emulation.cuh) elsewhere via DPP and `ds_bpermute` with `v_dot2_f32_f16` or `v_dot4_i32_iu8` (`v_dot4_i32_i8` on RDNA 2). |
| `__dp4a` INT8 decode kernels | native | `v_dot4_i32_iu8` on RDNA 3/3.5/4, `v_dot4_i32_i8` on RDNA 2 (existing shim) |
| bfloat16 conversions | `cuda_bf16.h` | `hip_bf16.h` |
| Top-20 and head-proxy block sorts | CUB | Wave32 merges for full-vocabulary Top-20 on gfx1201 up to 262,144 tokens, hipCUB otherwise |
| LM-head shortlist screen (`proxy_gemv_dp4a_kernel`, the MTP draft head and the opt-in 2-bit decode proxy) | `__dp4a` over the packed 1-bit/2-bit proxy, one int8 quantization of the activation per block | same kernel: the shim maps `__dp4a` to `v_dot4_i32_iu8` (RDNA 3/3.5/4) or `v_dot4_i32_i8` (RDNA 2), and `HeadProxy::init` enables it for `gfx103*`, `gfx11*` and `gfx12*`. The startup line prints `dp4a screen` or `smem screen`. |
| Elastic KV and expert pools | CUDA driver VMM (`cuMem*`) | `hipMem*` with the same calls on Linux ROCm; Windows HIP defaults to fixed allocations (`TINTERO_QWEN4_ELASTIC=0`) unless overridden. |
| Dense GEMMs | cuBLAS, TF32 allowed | On `gfx1100`, large aligned FP16 prompt projections use native WMMA with FP32 accumulation and output. BF16, small shapes, verify/decode, and unsupported devices keep hipBLAS. |
| Low-bit IQ expert tiles (IQ2_XXS/XS/S, IQ3_S/XXS, IQ4_XS) | Signed INT8 tensor-core products | RDNA 2 (`gfx103x`, `v_dot4_i32_i8`) and `gfx1201` (native INT8 WMMA) run INT8 tiles by default (`iq_i8_tiles_ported()`). RDNA 3/3.5 (`gfx11xx`) and `gfx1200` default to the FP16 expert tiles (native wave32 WMMA FP16 on `gfx1100`), because emulated `mma16832_s8` measured 2.1× slower on `gfx1100`. Set `TINTERO_QWEN4_IQ_I8=1` to run the INT8 tiles on every target. See [RDNA 3 INT8 tiles](#rdna-3-int8-tiles). |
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

## RX 7900 XTX fused MTP verification

On gfx1100, single-slot, single-GPU Qwen4 with width 2,048 and strict MTP
verification can combine routing and expert bucketing for 2–16 tokens
with resident experts. For 2–8 tokens the recurrent path uses 32 waves
per value head to combine the DeltaNet update, snapshot, RMS normalization
and output gate. Set `TINTERO_QWEN4_RDNA3_VERIFY_FUSION=0` to disable both.

On a 24 GiB RX 7900 XTX with ROCm 7.2.1, the same binary ran with the
default, disabled, disabled and default settings in that order. The
GSQ-RCO IQ3_XXS run used `native-iq3-xxs-code-gfx1100.json`, 131,072
context, prefix caching off, one hardware queue, temperature zero and
thinking off. Rates are total generated tokens divided by total decode
time. The seven coding tasks ran three times per process, followed by
two longer edits.

| Workload | Disabled (tok/s) | Default (tok/s) |
|---|---:|---:|
| Seven coding tasks | 381.6 | 387.2 |
| 32,767 input tokens | 412.8 | 418.6 |
| 129,799 input tokens | 398.1 | 403.4 |

All 92 responses passed their functional checks and matched the response
hash for their task. The short edits accepted 7,290 of 8,304 proposed
tokens in each arm. These rates reflect the high overlap of code edits
with the prompt. A separate ROCm trace of one 89-token edit counted
17,166 kernel launches with fusion disabled and 16,186 with it enabled.

The HIP tests `qwen4_moe_route_test` and `qwen4_recurrent_test` compare
the fused kernels with separate operations. Routing checks include tied
logits and bucket positions. The recurrent test compares the saved state,
updated state and gated output, including the guard after the output.

## RX 7900 XT verification

These measurements use the default FP16 IQ expert tiles on RDNA 3 (`iq_i8_tiles_ported() == false`)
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

By default, RDNA 3/3.5 (`gfx11xx`) keeps the low-bit IQ gate/up and down tiles on the FP16 tile
path (`iq_i8_tiles_ported()` is false outside RDNA 2 and `gfx1201`, running native wave32 WMMA FP16 on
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
MTP [verified with multi-row arithmetic](README.md#measuring-the-fast-verification-path) by default
when this was measured. That path now needs `TINTERO_QWEN4_VERIFY_DECODE_MATH=0`.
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
arithmetic rows use `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`, now the default
for MTP. The fast rows need `TINTERO_QWEN4_VERIFY_DECODE_MATH=0`.

| Verification | Input | Before (tok/s) | After (tok/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Fast MTP | Python, 57 | 203.70 | 213.83 | +4.97% |
| Fast MTP | Prose, 4K | 147.18 | 153.02 | +3.97% |
| Fast MTP | Code, 32K | 191.87 | 199.47 | +3.96% |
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
arithmetic rows use `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`, now the default
for MTP. The fast rows need `TINTERO_QWEN4_VERIFY_DECODE_MATH=0`.

| Verification | Input | Before (tok/s) | After (tok/s) | Change |
| --- | --- | ---: | ---: | ---: |
| Fast MTP | Python, 57 | 213.83 | 215.76 | +0.90% |
| Fast MTP | Prose, 4K | 153.02 | 154.41 | +0.91% |
| Fast MTP | Code, 32K | 199.47 | 203.13 | +1.83% |
| Single-token arithmetic | Python, 57 | 197.19 | 197.62 | +0.22% |
| Single-token arithmetic | Prose, 4K | 149.82 | 148.37 | -0.97% |
| Single-token arithmetic | Code, 32K | 197.33 | 197.10 | -0.12% |
| MTP off | Python, 57 | 105.94 | 105.98 | +0.04% |
| MTP off | Prose, 4K | 100.14 | 99.92 | -0.21% |
| MTP off | Code, 32K | 98.77 | 98.74 | -0.04% |

All 27 timed requests matched their references on all 257 output IDs
and both draft counts. With single-token arithmetic all nine outputs
also matched non-MTP decode. Only fast MTP uses the optimized
kernels in this benchmark. The other modes serve as controls.

With fast MTP, the first request for each input was about 10–13% slower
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

### Ubuntu migration and QSA ordering on gfx1201

The same pre-upgrade executable (SHA-256 prefix `1bc8cfed4c22`) ran
on the Ryzen 9 9900X and R9700 before and after the migration. These
are means of requests two and three in each resident process, with
zero process storage reads during those decode intervals. The first
request for each input is excluded even when it did no physical I/O.
The first 26.04.1 column combines two rounds. All rates are in tokens/s.
The December 17 retest used kernel 7.0.0-48, ROCm 10.0 and HIP 7.15. Each row
uses the same input IDs and 256 timed decode steps.

| Input | MTP | Ubuntu 24.04 | Ubuntu 26.04.1 | 26.04.1 retest | Retest after rebuild |
| --- | :---: | ---: | ---: | ---: | ---: |
| Prose 4K | Off | 118.69 | 115.88 | 113.58 | 113.34 |
| Code 32K | Off | 117.65 | 114.69 | 112.45 | 112.38 |
| Prose 4K | On | 180.67 | 175.34 | 173.39 | 171.47 |
| Code 32K | On | 233.56 | 228.13 | 224.66 | 222.94 |

The decode retest used the old executable with MTP on then off, followed by the rebuild in reverse mode order.
The rebuild did not recover the difference. Warm prefill on the
same old executable was much closer between 24.04 and the retest.
At 4K it went from 6,482 to 6,468 tokens/s without MTP and from
6,491 to 6,468 with MTP. At 32K it went from 5,658 to 5,660 and
from 5,657 to 5,644 respectively. The archived results and retest
also differ within Ubuntu 26.04.1. They cannot isolate the effect of
the OS, driver, runtime or background load. Boot logs show a kernel
change from 7.0.0-44 to 7.0.0-48. Both reported amdgpu DRM 3.64.0
and SMU firmware 104.79.0 for the R9700.

For the same binary and 4K MTP input, each `rocprofv3 --kernel-trace`
capture had 80,753 decode dispatches over 128 steps. The median
positive gap between kernels rose from 3.12 and 3.16 µs on 24.04 to
3.52 µs in both archived 26.04.1 traces and the retest. Summing
only gaps below 10 µs gave 253.50 and 256.09 ms before the upgrade,
284.40 and 284.02 ms after it and 285.37 ms in the retest.
Summed kernel times were 601.65 and 629.11 ms, 606.83 and 606.31 ms,
then 606.54 ms. The short gaps consistently grew. Profiling itself
adds overhead and gaps can include untraced copies or host work.
These times cannot be subtracted from unprofiled request latency.

To inspect a single CLI capture with `--ctx 8192 --gen 129`, IQ
prefill and top-20 sampling, run
`python3 tools/qwen4_rocprof.py path/to/dec_kernel_trace.csv`.
The [analyzer](../../tools/qwen4_rocprof.py) starts at the first
embedding kernel and assigns the first top-20 gather and result
copy after the last tiled IQ gate/up to prefill. It counts gaps
between covered intervals and sums individual kernel durations.
Use [the resident benchmark](#decode-with-and-without-mtp-on-gfx1201)
with `--decode-latency` for unprofiled first and repeat rates.

In the retest, 4K prefill spent 144–146 ms in Tensile kernels,
98 ms in tiled IQ gate/up and 89 ms in Flash Attention. Doubling
`TINTERO_QWEN4_PREFILL_CHUNK` from 1,024 to 2,048 reduced the second
32K prompt time from 5.740 to 5.324 s without MTP and from 5.770
to 5.384 s with MTP in a separate logits check. It changed the
third greedy output ID at 4K from 202023 to 174992 in both modes.
Maximum absolute differences across 248,320 prompt logits were
3.161 at 4K and 2.732 at 32K. Keep 1,024 for comparable results.

#### Separating dispatch gaps from profiling overhead

On December 17 we matched the two pairs of archived 4K MTP traces
from Ubuntu 24.04 and 26.04.1 by decode position. Both neighbours
must have identical names and grid and workgroup shapes across runs.
Within each trace the neighbours must share a device, queue and stream,
with a positive uncovered gap below 10 µs. The correlation IDs are
compared **within** a trace, since their values can change between runs.

| Trace pair | Correlation ID | Matched gaps | Median paired change | Sum of changes |
| --- | --- | ---: | ---: | ---: |
| 1 | Same | 70,192 | +400 ns | +26.870 ms |
| 1 | Different | 10,065 | +400 ns | +4.003 ms |
| 2 | Same | 70,179 | +360 ns | +24.107 ms |
| 2 | Different | 9,995 | +360 ns | +3.861 ms |

This excludes 495 and 578 transitions respectively. About 86–87%
of the additional time occurred within a single correlation ID.
The increase extends beyond the boundaries between host calls.
An ID alone does not establish which work took place in the gap.

Two archived microbenchmarks also slowed down **without rocprofv3**.
We reran their original executables with HIP event timing on the
same machine. These timings include execution and dispatch.

* The 256-thread expert bucket graph repeated one kernel 200 times.
  The median across 15 routing cases was 3.024 µs per launch before
  migration and 3.418 and 3.374 µs in two reruns after IQ projections.
  During 32 consecutive processes the first measured 3.407 µs and
  the final 22 ranged from 3.271 to 3.322 µs. The original clock and
  temperature history is unavailable.
* Eager IQ gate/up and down projections used 32 launches per interval.
  All 396 configurations were slower in both reruns. Median paired
  increases were 0.955 and 0.942 µs per launch (3.70% and 3.72%
  median relative change). The old timings spanned 16.3–57.8 µs.
  A constant dispatch penalty alone does not describe this spread.

The [HIP probe](../../tools/qwen4_hip_dispatch.hip) reads the device
wall clock in block zero. It alternates eager and graph submission,
with eight warm-ups and 16 measured rounds of 256 launches per case.
The interval between samples includes the end of one kernel and the
start of the next, including the timestamp store and any remaining
blocks. It differs from the kernel boundaries reported by rocprofv3.

```sh
python3 tools/qwen4_rocprof.py --compare-gaps before.csv after.csv
hipcc -O3 --offload-arch=gfx1201 tools/qwen4_hip_dispatch.hip -o dispatch
./dispatch > plain.csv
rocprofv3 --kernel-trace -f csv -d trace -o probe -- "$PWD/dispatch" > traced.csv
```

With 128 blocks and 64 dependent integer iterations, two passes in
reverse order gave the following medians in µs. The interval is the
median of per-round medians. Period is the median of per-round mean
start-to-start times, so long pauses affect it more.

| Submission | Tracing | Body | Interval | Period |
| --- | --- | ---: | ---: | ---: |
| Eager | Off | 1.40 | 2.36 | 3.76 |
| Eager | On | 1.40 | 4.04 | 5.46 |
| Graph | Off | 0.96 | 2.36 | 3.30 |
| Graph | On | 0.96 | 4.04 | 6.78 |

Tracing inflated the interval by 1.68 µs here. This probe was run
only on 26.04.1. Its overhead cannot be used as a correction factor
for the archived model traces.

Finally we kept the ROCm 10 math libraries and ran the same
pre-upgrade Qwen4 executable in six resident processes in mirrored
order. We alternated the default stack, HIP and HSA from the installed
7.14 tree, and HSA alone from that tree, then reversed the order.
The medians over four warm 4K MTP requests per configuration were
172.40, 172.31 and 172.24 tokens/s respectively. All 18 measured
requests including first runs produced the same 257 IDs and accepted
142 of 233 drafts. Loading the entire 7.14 tree in separate CLI checks
changed output ID three and acceptance (71/117 versus 68/116), so
those speeds were discarded. No runtime override was retained.

Both boot logs show a translated IOMMU domain and the same upstream
PCIe limit (32 GT/s ×8). These checks narrow the search without
isolating a driver or kernel regression. The next test controls for power and kernel version.

#### Power limits and kernel crossover on the R9700

The power limit changed between the historical runs. The 15-second
Prometheus samples of `node_hwmon_power_cap_watt` for PCI 03:00.0
record the configured cap separately from average board power.
All times below are CET. The dates refer to December 2026.

| Window | Workload | Cap |
| --- | --- | ---: |
| Dec 16, 14:25–14:55 | Earlier 9900X comparison, different binary | 300 W |
| Dec 16, 16:38–16:49 | Ubuntu 24.04, archived IQ benchmarks and traces | 250 W |
| Dec 16, 17:31–17:40 | Ubuntu 26.04.1, first archived runs and traces | 300 W |
| Dec 17, 09:59–10:28 | Ubuntu 26.04.1 retest and QSA evaluation | 250 W |

The two December 16 trace sets therefore mix power limits. The
December 17 retest and the Ubuntu 24.04 measurements used the same
250 W cap. Compare those rows when estimating migration effects.

On 7.0.0-48, two consecutive warm 4K MTP requests at 250 W averaged
172.98 decode tokens/s. The next two at 300 W averaged 175.64 (+1.54%).
The corresponding prefill rates were 6,323 and 6,750 tokens/s. This
was a one-way check. Junction temperature reached 113 °C in the
300 W series, above the 110 °C critical reading reported by hwmon.
We stopped the higher-power experiment, restored 250 W and excluded
the interrupted request. There is no reverse-order or MTP-off
300 W comparison. The first 26.04.1 results can partly reflect the
higher cap. It cannot explain the slowdown at equal power.

We then booted 7.0.0-48, 7.0.0-44 and 7.0.0-48 in that order on
Ubuntu 26.04.1, measuring the first leg on the already running OS.
All legs used the same pre-upgrade executable, HIP 7.15, FP16 KV,
512 MiB PLE, no prefix reuse and the same 65,536-position context.
We sampled the cap, board power, junction temperature and clocks
every 100 ms. The installed DKMS build for -44 failed to load
(`amddrm_buddy` reported a `module_layout` mismatch). For that boot
only, we built the same AMDGPU sources against the installed -44
headers in a temporary DKMS tree and loaded the modules directly.
Both kernels reported AMDGPU 7.1.3.31500000 and module source ID
`5A3A0FDD1FB9C594289DBDD`. The installed -44 modules were left
unchanged. This is a comparison of the two Ubuntu 26.04.1 kernel
packages, not a reconstruction of the older 24.04 installation.

For each mode we warmed up with 65 output IDs on prose, then ran
one untimed 257-ID request on each input. Two timed rounds followed,
each with two 4K requests and one 32K request. Rates below are
medians in tokens/s, with 256 decode steps following prompt sampling.
The first -48 run includes a 106.52 tokens/s 4K request without MTP
with a 71.06 ms inter-token gap and no physical reads during decode.
We retained it in the sample.

| Phase | Input | MTP | -48 initial | -44 | -48 final |
| --- | --- | :---: | ---: | ---: | ---: |
| Prefill | 4K | On | 6,345 | 6,391 | 6,402 |
| Prefill | 32K | On | 5,643 | 5,665 | 5,671 |
| Prefill | 4K | Off | 6,407 | 6,396 | 6,410 |
| Prefill | 32K | Off | 5,674 | 5,676 | 5,685 |
| Decode | 4K | On | 171.93 | 172.48 | 173.20 |
| Decode | 32K | On | 223.67 | 224.25 | 225.02 |
| Decode | 4K | Off | 113.50 | 113.41 | 113.54 |
| Decode | 32K | Off | 112.55 | 112.42 | 112.58 |

Compared with the mean of the two -48 medians, -44 differed by
at most 0.14% in decode and 0.28% in prefill. All 36 timed requests
matched their mode-specific output IDs and draft counts and recorded
zero process storage reads in decode. Junction temperature peaked at
100, 101 and 101 °C in the three 250 W runs.

Each 4K MTP trace had 80,753 decode dispatches and produced the same
129 IDs with 68 of 116 drafts accepted. Short gaps below 10 µs summed
to 286.704, 286.738 and 285.539 ms. For same-correlation neighbours
the median paired gap delta was 0 ns from the first -48 to -44 and
−1 ns from -44 to the final -48. Relative to the first archived
Ubuntu 24.04 trace at 250 W the deltas were +400, +400 and +399 ns.
Neither the power mismatch nor switching these two kernel builds
accounts for the historical gap. The comparison does not isolate
the earlier kernel build, firmware, compiler or system libraries.

#### Driver, firmware and energy policy at 250 W

The December 16 pre-upgrade boot and the final December 17 boot
reported the same R9700 VBIOS (`113-R9700AT-F50`, build 00166725),
32 GiB BAR, upstream PCIe bottleneck (32 GT/s ×8), BACO runtime PM,
SMU 104.79.0, DMUB 0x0A000C00, VCN encoder 1.13 and decoder 9
revision 1. CPU microcode was 0x0b404038 on both. The original DKMS
build logs show GCC 13.3 and 15.2 respectively. Only the kernel paths
and release differ among the 445 sorted configure checks. Matching
module source IDs do not imply identical machine code. The system
libdrm changed from 2.4.125 to 2.4.134. Neither libdrm nor libdrm_amdgpu
appeared in the engine's memory map when sampled during decode.

Ubuntu updated `linux-firmware-amd-graphics`. The AMD DKMS firmware
package remained at its September 3 version and passed `dpkg -V`.
The running GPU's debugfs versions for ME, MEC, PFP and SMU match
`updates/amdgpu` (0xc08, 0xd66, 0xc6c, 0x684f00). The corresponding
distribution files report 0xb9a, 0xcda, 0xbea and 0x684c00. We have
no pre-upgrade debugfs dump to verify which ME, MEC and PFP versions
were loaded then. Historical telemetry under load shows 1258 MHz
memory, 1280 MHz SoC and 2016 MHz fabric in both runs. Repeated
samples 10 seconds apart cannot resolve individual decode phases.

After power-profiles-daemon changed from 0.21 to 0.30 we tested
two settings independently on 26.04.1 with the archived executable.
For each MTP mode, two warm-ups preceded six blocks of two 4K requests
each. The order was default, GPU, CPU, CPU, GPU, default. The default
was automatic GPU management and CPU EPP `balance_performance`.
The GPU test used manual mode with profile 5 (COMPUTE). The CPU test
set EPP to `performance` on all 24 policies with automatic GPU management.

| Policy | Mean decode with MTP (tok/s) | Mean decode without MTP (tok/s) |
| --- | ---: | ---: |
| Default | 173.26 | 113.64 |
| GPU COMPUTE | 173.23 | 113.63 |
| CPU performance | 173.45 | 113.63 |

All 24 timed requests matched mode-specific IDs and draft counts
with zero physical reads during decode. Median sampled board power
during decode was 249–250 W across cells. Peak junction temperature
was 100 °C. Both policy effects were within the spread between default
blocks. The original settings were restored.

#### Ordering selected pools during decode

At 4K the largest decode kernel families were quantized GEMV without
MTP (332.43 ms) and grouped IQ gate/up with MTP (61.45 ms). QSA
finalization was smaller but spent 41.83 ms without MTP on a single
workgroup per launch. The [gfx1201 path](../../src/qwen4/gpu_engine.cu)
now also uses the verification kernels for a single query, with
zero row strides. Their parallel scans replace serial radix scans.
Set `TINTERO_QWEN4_RDNA4_QSA_SINGLE=0` to restore the serial scans.

For up to 16,384 complete pools the [finalizer](../../src/qwen4/qsa_topk.cuh)
marks the distinct winners in a 2 KiB shared bitmap. Each thread
owns 64 consecutive indices. An exclusive scan of population counts
gives each thread its output offset. Enumerating low bits first
restores ascending order. The cutoff, smaller-index tie rule and
partial tail are unchanged. Larger pool counts retain bitonic sorting.
The [QSA test](../../tests/qwen4_qsa_topk_test.cu) exercises zero strides
and 16,383, 16,384 and 16,385 pools with 37, 512 and 2,048 winners.

The following 4K traces use the Ubuntu 26.04.1 rebuild of `01594f53`
and a matching release build with the QSA changes. The intermediate
experiment added only bitmap ordering to both finalizers. Times
are milliseconds of GPU work for 128 steps, one capture per cell.

| MTP | Dispatches | Finalize baseline | Bitmap only | Bitmap + parallel scans | All kernels baseline | All kernels updated |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 109,045 | 41.79 | 34.21 | 7.87 | 911.49 | 867.93 |
| On | 80,753 | 11.45 | 6.88 | 4.69 | 606.07 | 599.17 |

All 129 IDs per trace matched within each mode. MTP accepted 68 of
116 drafts. Separate 4K and 32K runs with `TINTERO_QWEN4_DUMP_LOGITS`
matched all 248,320 FP32 prompt logits byte for byte per input and
mode. The Qwen4 CTest suite passed 21 tests and skipped the two
RDNA3 WMMA parity tests on gfx1201. The engine also passed HIP
syntax checks for gfx1200 and gfx1151.

The resident A/B used the same two release builds without profiling
or logits dumps. With MTP the order was updated, baseline, baseline,
updated. Without MTP it was baseline, updated, updated, baseline.
Each process warmed up on 4K prose with 65 output tokens, then
generated 257 tokens three times per input. The table gives means
for the four repeats per build, input and mode. All rates are in
tokens/s. The last column compares decode.

| Input | MTP | Prefill baseline | Prefill updated | Decode baseline | Decode updated | Change |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Python 57 | Off | 385 | 383 | 120.62 | 121.10 | +0.40% |
| Prose 4K | Off | 6,464 | 6,461 | 113.40 | 116.88 | +3.07% |
| Code 32K | Off | 5,651 | 5,656 | 112.32 | 116.06 | +3.32% |
| Python 57 | On | 382 | 381 | 236.90 | 236.94 | +0.02% |
| Prose 4K | On | 6,395 | 6,385 | 171.54 | 172.90 | +0.79% |
| Code 32K | On | 5,600 | 5,600 | 223.23 | 224.97 | +0.78% |

All 9,252 output IDs across 36 paired requests matched within each
mode, including first requests. Draft counts and acceptance matched
and no prefix was reused. No repeat recorded physical reads during
decode. The 4K and 32K gains held in both orders. Short MTP changed
direction between rounds. Prefill changed by less than 0.2% on the
two longer inputs. The updated MTP rates still trail the December 16
medians in the previous section, which used a different binary and
included first requests.

#### Remaining decode difference at 250 W

On December 17 we compared the archived executable A (`1bc8cfed4c22`)
directly with the QSA rebuild B (`82341f0ad4af`) on 7.0.0-48.
The order was A then B with MTP, B then A without MTP. The reference
is A on December 16 before migration, also at 250 W. Each cell averages
requests two and three after a separate 65-ID warm-up and a first
request per input. The changes compare each build to the 24.04 rate.
This measures the remaining difference including rebuild effects.
Use the matched release builds above to isolate the QSA change.

| Input | MTP | 24.04 A (tok/s) | 26.04.1 A | Change A | 26.04.1 B | Change B |
| --- | :---: | ---: | ---: | ---: | ---: | ---: |
| Python 57 | On | 249.35 | 239.67 | −3.88% | 238.13 | −4.50% |
| Prose 4K | On | 180.67 | 173.35 | −4.05% | 173.74 | −3.84% |
| Code 32K | On | 233.55 | 224.96 | −3.68% | 226.13 | −3.18% |
| Python 57 | Off | 125.72 | 120.91 | −3.83% | 120.90 | −3.83% |
| Prose 4K | Off | 118.69 | 113.35 | −4.50% | 116.82 | −1.57% |
| Code 32K | Off | 117.65 | 112.39 | −4.47% | 115.97 | −1.42% |

All 36 full-length requests matched the archived IDs and draft
counts within mode. None of the 24 timed repeats read from storage
during decode. Warm prefill on A fell 0.21–0.67% at 4K and 32K.
On B the corresponding losses were 0.06–1.25%. At 4K, 256 decode
steps on A cost about 60 ms extra with MTP and 102 ms without it.
On B the excess fell to 57 and 34 ms respectively.

In the final -48 4K MTP trace, the two most frequent same-correlation
transitions below 10 µs were HC RMSNorm to Q8 down and Q8 down to
fused HC up. Each occurred 4,800 times over 128 steps, summing to
16.91 and 16.99 ms respectively. These are total traced intervals
including profiler overhead. A fusion experiment should check
unprofiled latency and parity before claiming any of this time
as recoverable.

### Fusing expert reduction into the HC mixer on gfx1201

On December 17 we tried two ways of removing a launch during MTP
verification. Both ran on the R9700 at 250 W under Ubuntu 26.04.1,
kernel 7.0.0-48, ROCm 10 and HIP 7.15.

**RMSNorm and the down projection.** Each projection row needs all
four normalized streams. A cooperative HIP kernel normalized the
input, synchronized the grid and assigned 260 projection rows to
resident blocks in strides of the grid size. Occupancy allowed at most
256 blocks. We tried 64, 96, 128, 130, 160, 192, 224 and 256 blocks.
Residuals, normalized values, Q8 bytes, scales, low-rank activations
and scatter weights matched the separate kernels bit for bit at
each size. The cooperative kernel was slower at every size.

| Verification rows | Fastest cooperative grid | Separate (µs) | Cooperative (µs) |
| ---: | ---: | ---: | ---: |
| 2 | 224 | 8.78 | 16.60 |
| 3 | 130 | 9.78 | 16.92 |
| 4 | 96 | 10.14 | 17.26 |

These are HIP event times per operation using the fastest fused grid
for each row count and its paired control. Each graph contained 32
operations and ran 16 times per measurement in ABBA order. We left
the projections separate.

**Eight-expert sum and RMSNorm.** For a 2–4 token verification graph,
the next attention mixer can read the [expert slots](../../src/qwen4/moe_down.cuh)
directly. Each of four residual streams repeats the eight FMAs in
routing order followed by the shared expert FMA. This avoids an
intermediate write and a separate launch. No inter-block barrier
is needed. Layers before PLE, the last layer and ablation keep the
materialized sum. Prefill and single-token decode keep their existing
paths. Set `TINTERO_QWEN4_RDNA4_HC_SUM=0` to disable this fusion.
It also requires the gfx1201 mixer and grouped MoE paths.

The prototype used a single binary with the switch off (A) or on (B).
We ran ABBA then BAAB, each in separate resident processes, with the
same IQ3_XXS weights, FP16 KV, 512 MiB PLE and prefix reuse disabled.
After a 65-ID warm-up each process generated 257 IDs three times per
input. These are means of the eight warm repeats per setting, excluding
the first request per input and process. No timed decode read from
storage. All 18,504 output IDs and draft counts matched across 72 full
requests. Peak sampled junction temperature was 101 °C.

| Input | Prefill A | Prefill B | Decode A | Decode B | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 57 | 383.43 | 383.48 | 237.82 | 239.23 | +0.60% |
| Prose 4K | 6,417.69 | 6,412.11 | 173.49 | 174.42 | +0.53% |
| Code 32K | 5,617.83 | 5,615.59 | 225.52 | 226.82 | +0.57% |

All rates are in tokens/s. Decode improved in both orders on average
for each input. Individual runs overlapped. A low-priority build ran
during the middle of BAAB, so differences below 1% warrant a separate
check without concurrent compilation.

The final implementation passes the slot pointers as the input to
the existing normalization kernel. In the 4K MTP `rocprofv3` runs,
both settings returned the same 129 IDs and accepted 68 of 116 drafts.
Over 128 steps, 2,280 of 2,400 standalone expert sums disappeared.
Total decode dispatches fell from 80,753 to 78,473. Uncovered gaps
below 10 µs fell from 285.96 to 277.74 ms. Combined execution time
for expert sums and HC RMSNorm fell from 14.08 to 12.63 ms, including
the repeated sums in the fused version. These are profiled times.

For each of 2, 3 and 4 verification rows, an isolated comparison with
32 shuffled routing orders matched the FP32 residual and normalized
output, Q8 bytes and paired half scales and sums bit for bit. The
[MoE test](../../tests/qwen4_moe_down_test.cu) checks the vectorized
slot reader against a scalar reference. To check the actual model,
we disabled top-20 selection and temporarily recorded the full rows
returned by MTP verification in a separate protocol build. Across
33 generated IDs per input, the three prompt logit hashes matched,
as did all 29,301,760 FP32 verification logits (118 rows of 248,320).
The 36 verification calls included 10 pairs, 6 triples and 20 groups
of four. The dump code was excluded from the timing binary.

A separate unprofiled ABBA on the final release build (`69c738806d18`)
used 4K prose with MTP and no concurrent build. We discarded the
65-ID warm-up and first 257-ID request in each process, then averaged
four repeats per process. The process means were 173.24, 174.37,
174.38 and 173.28 tokens/s. Decode rose from 173.26 to 174.38
(+0.64%, about 9.5 ms saved over 256 steps). Prefill was 6,396
and 6,397 tokens/s. Separate default runs matched the archived
output IDs and draft counts at all three lengths both with and
without MTP. Only the MTP verification path uses the new fusion.
The synthetic `--decode-reductions` check also passed with the HC
switch toggled at generation lengths 3, 4, 5 and 24 in both
verification math modes.

### Fusing shared-expert SwiGLU and Q8_1 packing on gfx1201

The shared expert used to store its SwiGLU result in FP32, then read
it back to pack the input for the Q8_0 down projection. During
non-batched verification with 2–4 rows of width 512, the
[fused kernel](../../src/qwen4/gpu_engine.cu) now computes
`(gate * sigmoid(gate)) * up` in registers. Each wave packs 32
values using the same rounding, scale and scaled integer sum as
the standalone quantizer. The projection still uses the original
multi-row GEMV. This requires the gfx1201 decode projection path.
Set `TINTERO_QWEN4_RDNA4_SWIGLU_Q8=0` to restore separate launches.
Single-row decode, exact verification, LoRA on the down projection,
the existing QFUSE path and non-Q8_0 down weights retain their
previous behavior.

On December 17, two 4K MTP `rocprofv3` traces on the R9700 at
250 W returned identical 129 IDs and accepted 68 of 116 drafts.
Of 2,437 adjacent SwiGLU and packing pairs, 2,400 fed Q8_0 and 37
fed Q4_K. The latter stayed separate. Both traces contained 7,591
prefill dispatches.

| 128 decode steps | Separate | Fused |
| --- | ---: | ---: |
| Decode dispatches | 78,473 | 76,073 |
| Eligible activation and packing kernels | 4,800 | 2,400 |
| Execution time of those kernels | 5.44 ms | 3.39 ms |
| Gaps inside those pairs | 8.63 ms | 0 ms |
| All uncovered gaps below 10 µs | 278.58 ms | 269.61 ms |

The pair gaps are part of the trace, so adding them to the overall
gap reduction would double count time. We measured throughput without
the profiler or logits dumps.

**Parity.** A standalone HIP comparison against the pre-change kernels
matched the packed bytes and both half values bit for bit in 128
cases per row count, including zero and random inputs. The synthetic
GGUF checks generation lengths 3, 4, 5 and 24 in both verification
math modes.

```sh
python3 tools/qwen4_gpu_parity.py build-hip/tintero --swiglu-q8
```

In a separate protocol build with top-20 selection disabled, we
generated 33 IDs per input at 57, 4,096 and 32,768 prompt tokens.
Both settings matched the previous HC build's prompt logit hashes,
IDs, draft counts and all 29,301,760 FP32 verification logits byte
for byte, including rejected proposals. The 118 rows came from
10 calls with two rows, 6 with three and 20 with four.

**Resident A/B.** The same release binary (`37d67d2687c2`) ran with
the switch off, on, on and off on Ubuntu 26.04.1, kernel 7.0.0-48,
ROCm 10 and HIP 7.15. We used the 35B A3B IQ3_XXS model with MTP,
FP16 KV, 512 MiB PLE, a 65,536-position context and no prefix reuse.
Each process warmed up with 65 IDs on prose, then generated 257 IDs
three times per input. The table gives mean tokens/s over four warm
repeats per setting, excluding the first request per input in each
process. All 9,252 IDs across 36 requests matched the previous HC
build, including the first requests. Draft counts matched and no
warm decode recorded physical reads.

| Input | Prefill off | Prefill on | Decode off | Decode on | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 57 | 384.26 | 382.73 | 239.57 | 240.86 | +0.54% |
| Prose 4K | 6,420.74 | 6,404.26 | 174.68 | 175.66 | +0.56% |
| Code 32K | 5,620.90 | 5,612.06 | 226.89 | 228.40 | +0.67% |

Both fused process means exceeded both controls on each input.
Prefill varied by up to 0.40% on the unchanged prompt path.
A separate run without MTP matched the prior build's output IDs
on all three inputs. Its warm rates were 120.78, 116.74 and 115.78
tokens/s respectively. These are control measurements only.

A second 4K run reversed the order to on, off, off, on. With four
warm repeats per process the means were 175.52, 174.33, 174.34 and
175.74 tokens/s. Decode rose from 174.34 to 175.63 (+0.74%, saving
10.82 ms per 256 steps). Prefill was 6,382 and 6,399 tokens/s.
All 20 full requests matched the reference IDs and draft counts.
The cap stayed at 250 W throughout both runs. Peak sampled junction
temperature was 101 °C in the first run and 100 °C in the second.

### Fusing short recurrent verification on gfx1201

The December 17 R9700 trace after shared SwiGLU packing showed 1,800
recurrent layer calls over 128 decode steps with MTP on 4K prose.
Each called separate kernels for convolution with SiLU, Q/K L2
normalization and saving the inputs needed to replay an accepted
prefix. Each also packed the gated output for a quantized projection
in a separate launch.

* The [four-tap verification kernel](../../src/qwen4/recurrent.cuh)
  assigns one Wave32 to each 128-channel head. The wave reads the
  device position on every graph replay and keeps the inputs for
  two to four rows in registers. It updates the physical ring with
  unfiltered values, normalizes Q and K in the original lane order
  and saves the ring, QKV and beta/alpha for every proper prefix.
  The last row updates the live state only.
* The output path uses the existing Q8_1 packing in the recurrent
  RMSNorm and gate kernel when the following projection supports
  the packed input. It retains the FP32 result and skips packing
  for exact-row verification.

The [recurrent test](../../tests/qwen4_recurrent_test.cu) checks
2, 3 and 4 tokens at each of four ring positions with separate and
merged rows. It compares QKV, the adjacent gate, live ring, saved
prefixes and guard rows bit for bit. All 24 combinations passed.
The synthetic `--recurrent-decode` test passed all nine cases for
16, 32 and 48 value heads, including rejection and subsequent
verification in both arithmetic modes.

Both paths require `TINTERO_QWEN4_RDNA4_RECURRENT_DECODE` and apply
to non-batched verification of 2–4 rows with 128-channel heads.
Set `TINTERO_QWEN4_RDNA4_VERIFY_CONV=0` to disable the convolution
fusion and `TINTERO_QWEN4_RDNA4_RECURRENT_Q8=0` to disable automatic
output packing. Explicit `TINTERO_QWEN4_OPT_QFUSE` overrides still
take precedence for packing.

**Model parity.** We recorded full MTP logits in a separate protocol
build with top-20 selection disabled. For each optimization alone
and for both together, all 118 verification rows (29,301,760 FP32
values) matched the previous SwiGLU build byte for byte. The prompt
logit hashes, 33 generated IDs per input and draft counts matched at
57, 4,096 and 32,768 prompt tokens.

**Trace comparison.** Four 4K `rocprofv3` runs each returned the
same 129 IDs, accepted 68 of 116 drafts and used 7,591 prefill
dispatches. Times below are in ms over the 128 decode steps.
The convolution column includes normalization and saving the prefix.
Output includes RMSNorm, the gate and packing. Gaps count uncovered
intervals below 10 µs across the entire decode trace.

| Enabled | Decode dispatches | Convolution | Output | Short gaps |
| --- | ---: | ---: | ---: | ---: |
| Neither | 76,073 | 11.69 | 5.26 | 269.55 |
| Convolution | 72,473 | 5.31 | 5.28 | 257.03 |
| Output Q8 | 74,273 | 11.67 | 3.44 | 262.96 |
| Both | 70,673 | 5.25 | 3.47 | 250.44 |

**Unprofiled A/B.** The same release binary (`875b76a3b32d`) ran
on Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10 and HIP 7.15 with the
250 W cap. We used the 35B A3B IQ3_XXS model, MTP, FP16 KV,
512 MiB PLE, 65,536 positions and no prefix reuse. The order was
neither, both, both, neither. Each process generated 65 warm-up IDs
on prose and 257 IDs three times per input. The table gives mean
tokens/s for requests two and three per input, four samples per
setting. No timed decode recorded physical reads. All 9,252 IDs
and draft counts across 36 full requests matched the SwiGLU build.

| Input | Prefill neither | Prefill both | Decode neither | Decode both | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 57 | 384.00 | 382.57 | 241.28 | 245.88 | +1.91% |
| Prose 4K | 6,414.76 | 6,385.28 | 175.97 | 179.53 | +2.02% |
| Code 32K | 5,605.60 | 5,599.24 | 228.44 | 233.02 | +2.00% |

Each optimized process beat both controls on every input. The
unchanged prefill path varied by up to 0.46%. Relative to the
December 16 Ubuntu 24.04 results at the same cap, the remaining
decode differences were about −1.39%, −0.63% and −0.23%. This
historical comparison includes the intervening engine changes.
The reduced dispatch count compensates for longer intervals without
establishing why the intervals increased.

**Isolating each change at 4K.** We ran both, output only,
convolution only, neither and then the reverse order. Each process
warmed up on 65 IDs and one 257-ID request before three timed
repeats. With six repeats per configuration, decode measured
175.76 tokens/s with neither, 178.52 with convolution alone (+1.57%),
177.16 with output packing alone (+0.80%) and 179.52 with both
(+2.14%, saving 30.46 ms per 256 steps). The combined benefit is
smaller than the sum of the individual gains. All 32 full requests
matched the reference IDs and draft counts.

Without MTP, the unchanged single-row path matched the reference
IDs at all three lengths and measured 120.83, 116.75 and 115.78
tokens/s. The cap read 250 W in all 3,929 samples across both
sessions. Peak sampled junction temperature was 101 °C.

### Shared expert gate and up during gfx1201 verification

The [engine](../../src/qwen4/gpu_engine.cu) reuses the four-wave
`shexp_fused_gate_up_swiglu_q8_multi_kernel` for 2–4 verification
rows. It reads the packed hidden state once for both projections,
keeps their reduction order and writes FP32 SwiGLU. A separate
kernel packs this result once for the regular Q8_0 down projection.
This removes one launch per shared expert call.

The automatic path requires 2048 hidden channels, 512 intermediate
channels and GPU Q8_0 weights without LoRA on all three projections.
It inherits the alignment checks and excludes batches and exact-row
math. Set `TINTERO_QWEN4_RDNA4_SHARED_GATE_UP=0` to restore separate
projections with fused SwiGLU packing. Disabling
`TINTERO_QWEN4_RDNA4_SWIGLU_Q8` also disables the new automatic path.
Explicit dense QFUSE settings retain precedence.

**Isolated HIP graphs.** We rotated four graph variants over 48 sets
of random Q8_0 weights. Each cell gives the median µs per complete
shared expert through down, measured with HIP events over 28 replays
after four warm-ups. All three alternatives matched all 884,736 FP32
output values bit for bit across row counts.

| Rows | Separate | Fused, pack once | Fused, pack per down block | Fused, pack once without gate/up padding |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 17.511 | 14.905 | 15.594 | 22.078 |
| 3 | 18.126 | 15.240 | 18.091 | 22.242 |
| 4 | 18.637 | 15.751 | 20.943 | 22.415 |

Keep the four extra blocks on the fused projection (516 blocks
of four waves). The 512-block grid regressed at every row count.
Repeating packing in shared memory also lost to packing once.

**Parity.** The [synthetic test](../../tools/qwen4_gpu_parity.py)
with `--swiglu-q8` alternates Q8_0 and mixed gate/up layers. Both
switches passed lengths 3, 4, 5 and 24 in both arithmetic modes.
On the 35B IQ3_XXS model, a separate build recorded 118 verification
rows with top-20 selection disabled. All 29,301,760 FP32 logits
matched byte for byte with the switch off, on and in the preceding
recurrent build. Prompt hashes, generated IDs and draft counts
matched for 57, 4,096 and 32,768 input tokens.

**4K trace.** Both `rocprofv3` runs generated the same 129 IDs,
accepted 68 of 116 drafts and used 7,591 prefill dispatches. Across
128 decode steps we checked the kernel sequence for each of 2,400
shared expert calls. Times in ms include gate through down. Internal
gaps run from each kernel's end to the next start within the call.

| Gate/up | All decode dispatches | Expert kernels | Internal gaps | Expert total |
| --- | ---: | ---: | ---: | ---: |
| Separate | 70,673 | 28.01 | 25.68 | 53.69 |
| Fused | 68,273 | 25.24 | 17.14 | 42.38 |

Removing one of three gaps per call accounted for most of the
savings. Time in gaps fell by 8.54 of the 11.31 ms saved, while
the median gap went from 3.52 to 3.56 µs and the 95th percentile
held at 3.72 µs. Across the entire decode, uncovered intervals below
10 µs fell from 250.44 to 242.36 ms. These two gap measurements
overlap and use different boundaries.

**Unprofiled A/B.** The December 17 release build (`f8c30967a47c`)
ran on Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10 and HIP 7.15 with
the 250 W cap. We used MTP, FP16 KV, 512 MiB PLE, 65,536 positions
and no prefix reuse. Order was off, on, on, off. After a 65-ID
warm-up, each process generated 257 IDs three times per input.
Rates in tokens/s average requests two and three per input, four
samples per setting. All 9,252 IDs and draft counts matched the
previous build. Timed decode recorded no physical reads.

| Input | Prefill off | Prefill on | Decode off | Decode on | Decode change |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python 57 | 383.90 | 382.20 | 246.41 | 248.06 | +0.67% |
| Prose 4K | 6,408.34 | 6,388.63 | 179.85 | 181.12 | +0.71% |
| Code 32K | 5,609.19 | 5,601.85 | 233.14 | 234.93 | +0.77% |

Both fused processes beat both controls on decode for every input.
Prefill used the same path and measured 0.13–0.45% lower. Relative
to the December 16 Ubuntu 24.04 reference at 250 W, decode is now
−0.52%, +0.25% and +0.59% respectively. These small historical
differences include all intervening changes and run-to-run variation.

**Reverse order at 4K.** We repeated on, off, off, on with a 65-ID
warm-up and five 257-ID requests per process. Using the last four
requests per process, decode rose from 179.63 to 181.13 tokens/s
(+0.84%, 11.83 ms saved per 256 steps). Prefill changed by +0.01%.
All 20 full requests matched the reference IDs and draft counts.

Without MTP, the unchanged single-row path matched the previous
build and measured 120.82, 116.77 and 115.91 tokens/s at the three
input lengths. The power cap read 250 W in all 3,131 samples across
the three sessions. Peak sampled junction temperature was 101 °C.

### Computing the shared expert's scalar gate with the FP32 router

The 35B model has a 256 × 2048 FP32 router and a separate 1 × 2048
gate that controls the shared expert's contribution. Both read the
same hidden state. This scalar gate is distinct from the 512-row
gate used in SwiGLU above.

On gfx1201 the [engine](../../src/qwen4/gpu_engine.cu) launches
260 blocks of eight waves for the router to avoid the 2,048-wave
grid. The existing `gemv_quant_multi_aux_kernel` uses block 256
for the scalar gate and returns early in blocks 257–259. For one
token the original split-K dot product already calls
`dot_quant_rows` with one row. Both implementations add the eight
wave partials in order. With 2–4 verification rows the same block
computes a separate scalar for each row.

The automatic path requires resident FP32 weights of these shapes
without LoRA, RDNA4 decode projections and non-batched execution.
It excludes prefill, exact-row verification and multi-row verification
without tensor cores. Set `TINTERO_QWEN4_RDNA4_ROUTER_AUX=0` to
disable this automatic choice. Explicit dense QFUSE overrides still
apply.

**Tests.** Run `tools/qwen4_gpu_parity.py <engine> --router-aux`
with about 4.1 GiB of temporary disk space. The 256-expert fixture
passed both single-token requests and verification at lengths 3, 4,
5 and 24 in both arithmetic modes. The Qwen4 CTest suite passed
21 tests and skipped the two WMMA parity tests.

**Model parity.** A separate protocol build recorded the full FP32
vectors with top-20 selection disabled. For each of the 57-token
Python, 4K prose and 32K code prompts we generated 33 IDs. Without
MTP all 96 decode rows (23,838,720 finite values) matched byte for
byte between separate and fused projections.
With MTP all 118 verification rows (29,301,760 finite values) also
matched the previous shared gate/up build. Prompt hashes, generated
IDs and draft counts matched between settings in both modes.

**Router trace.** We profiled the release binary (`498b93ed5fac`)
with `rocprofv3 --kernel-trace` on 4K prose, generating 129 IDs.
The times below in ms cover 128 decode steps. The span starts at
the router projection and ends after the scalar projection or, when
fused, after expert selection. Gaps count only intervals within
that span. Launch counts cover the entire decode.

| MTP | Projections | Launches | Projection time | Selection | Gaps | Span |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Separate | 109,045 | 40.53 | 15.49 | 36.10 | 92.11 |
| Off | Fused | 103,925 | 33.44 | 15.73 | 17.93 | 67.09 |
| On | Separate | 68,273 | 21.68 | 7.91 | 17.95 | 47.54 |
| On | Fused | 65,773 | 17.69 | 7.96 | 9.08 | 34.73 |

Without MTP this saves 40 launches per step. Internal gap count
fell from 10,240 to 5,120 and median duration from 3.52 to 3.48 µs.
Across the full decode, uncovered intervals below 10 µs fell from
385.84 to 367.13 ms. Both runs matched the preceding build's IDs
and 7,515 prefill launches.

With MTP the trace showed 100 fused calls for one row, 1,120 for
two, 320 for three and 960 for four. Another 37 multi-row calls
kept separate projections. Both traces returned the same IDs and
accepted 68 of 116 drafts with 7,591 prefill launches. The median
internal gap stayed at 3.52 µs. Total uncovered intervals below
10 µs fell from 242.22 to 233.67 ms across decode.

**Unprofiled A/B.** On December 17 we ran the same executable on
Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10 and HIP 7.15 at 250 W.
We used the 35B A3B IQ3_XXS model with FP16 KV, 512 MiB PLE,
65,536 positions and prefix reuse disabled. We ran separate, fused,
fused, separate without MTP first and repeated the sequence with
MTP. Each process warmed up with 65 IDs and generated 257 IDs
three times per input. The rates in tokens/s average requests two
and three, four samples per setting.

| MTP | Input | Prefill separate | Prefill fused | Decode separate | Decode fused | Decode change |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Python 57 | 385.55 | 383.59 | 121.20 | 122.47 | +1.05% |
| Off | Prose 4K | 6,458.92 | 6,436.35 | 116.88 | 118.29 | +1.21% |
| Off | Code 32K | 5,647.43 | 5,644.12 | 116.12 | 117.16 | +0.90% |
| On | Python 57 | 383.17 | 383.31 | 248.27 | 250.25 | +0.80% |
| On | Prose 4K | 6,389.80 | 6,381.46 | 181.17 | 182.69 | +0.84% |
| On | Code 32K | 5,595.45 | 5,594.73 | 234.86 | 236.76 | +0.81% |

Both fused processes beat both separate processes on decode for
each input and mode. All 18,504 IDs and draft counts across 72 full
requests matched the preceding build. No timed decode recorded
physical reads. Prefill used the same path and varied by −0.51%
to +0.04%. All 4,424 samples from the reference profile and full
benchmark session reported a 250 W cap. Peak sampled junction
temperature was 102 °C.

Relative to the December 16 Ubuntu 24.04 results at 250 W, decode
without MTP measured −2.59%, −0.33% and −0.41% at 57, 4K and 32K.
With MTP the differences were +0.36%, +1.12% and +1.38%. This
historical comparison includes engine changes and measurement
variation. Only the within-build A/B isolates the router change.

### Q6_K output projection on the R9700 at 250 W

The 35B IQ3_XXS output matrix has 248,320 rows of eight 210-byte
Q6_K blocks. Each full projection reads 417,177,600 bytes of
weights, whether it produces one logit vector or verifies several
tokens together. The single-token path keeps FP32 activations.
Verification packs activations into Q8_1 and reuses the weights
across the input rows.

Use the [trace analyzer](../../tools/qwen4_rocprof.py) on a
`rocprofv3 --kernel-trace` CSV from the IQ benchmark:

```sh
python3 tools/qwen4_rocprof.py --q6-head dec_kernel_trace.csv
```

This selects fixed-width 2048 Q6_K kernels with 248,320 waves
after the prompt result copy. It excludes the smaller recurrent
projections. Effective GB/s divides the size of one matrix by
mean duration per launch. It does not measure physical VRAM traffic.

**Isolated tests.** We rotated variants on a full-size random
matrix, timing batches with HIP events. Each GEMV variant matched the
baseline output byte for byte. For one token we discarded 12
rounds and took the median of 48 batches of six launches. For
2–4 tokens we discarded 12 rounds and used 24 batches of four.
All times are µs per projection.

| Input rows | Blocks unrolled | 2 waves/block | 4 waves/block | 8 waves/block |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 2 | 702.37 | 701.30 | 693.35 |
| 1 | 4 | 676.70 | 677.06 | 677.33 |
| 1 | 8 | 681.97 | 679.52 | 678.45 |
| 2 | 2 | 683.17 | 682.66 | 682.57 |
| 3 | 2 | 690.59 | 690.66 | 690.37 |
| 4 | 2 | 697.53 | 699.22 | 700.78 |

Staging pairs of blocks in shared memory took 694.44 µs for one
output row per wave and 712.22 µs for two. A streaming read of the
same weights with a checksum took 667.46 µs, within 1.5% of the
current single-token kernel. This comparison applies to the isolated
test. The full model uses a different mix of kernels and clock rates.

**Model experiment.** On December 17 an isolated release build
(`0945e02c85a7`) compared the current launch geometry with two
waves per block at one, three and four input rows. The two-row
path kept four waves as a control. Only the fixed-width vocabulary
projection changed. The unroll factors stayed at four for FP32 and
two for Q8_1. We used the same Ubuntu 26.04.1, kernel 7.0.0-48,
ROCm 10, HIP 7.15, FP16 KV and 512 MiB PLE settings as above.

The 4K traces without MTP returned identical 129 IDs and used
103,925 decode launches. Across 128 output projections the time
went from 85.106 to 85.048 ms, a saving of 0.45 µs per step.
The preceding executable measured 85.075 ms.

With MTP, both traces returned the same 129 IDs, accepted 68 of
116 drafts and used 65,773 decode launches. Total head time went
from 40.665 to 40.649 ms. The unchanged two-row control accounted
for 7.81 µs of the 16.13 µs difference.

| Input rows | Calls | Current µs/call | Experimental µs/call |
| ---: | ---: | ---: | ---: |
| 1 | 128 | 664.89 | 664.44 |
| 2 | 28 | 671.70 | 671.42 |
| 3 | 8 | 678.63 | 678.31 |
| 4 | 24 | 684.51 | 684.27 |

With top-20 selection disabled, we recorded 33 generated IDs per
input at 57, 4,096 and 32,768 prompt tokens. The prompt hashes, IDs
and draft counts matched. All 23,838,720 FP32 logits from 96 decode
rows and 29,301,760 from 118 MTP verification rows matched both
the control and the previous router build byte for byte.

**Unprofiled 4K prose.** We ran control, experimental, experimental,
control in each mode. Each process generated 65 warm-up IDs and
five 257-ID requests. We averaged the last four requests per
process (eight per setting). All 40 full requests matched the router
build's IDs and draft counts. Timed decode recorded no physical reads.

| MTP | Current tok/s | Experimental tok/s | Change |
| :---: | ---: | ---: | ---: |
| Off | 118.636 | 118.551 | −0.071% |
| On | 183.141 | 183.148 | +0.004% |

Keep the current geometry. The differences were smaller than the
variation between control processes. The experimental switch stays
outside the engine. All 2,360 power cap samples across the isolated
and model runs read 250 W. Peak sampled junction temperature was
100 °C.

### Exact Wave32 Top-20 on gfx1201

The [selector](../../src/qwen4/top20.cuh) keeps the original 64-bit
ranking keys. Higher scores win, equal scores prefer the smaller ID,
and both signs of zero have the same rank. Invalid scores rank first
so the host can detect a non-finite value anywhere in the row.
The final gather reads the original FP32 score, including its sign bit.

* Eight waves process a 1,024-logit tile. Each wave sorts four
  32-key lists with shuffle instructions. Reversing the second list
  before a pairwise maximum retains the larger half of a bitonic
  sequence. Five shuffle steps restore descending order. Discarded
  keys cannot enter the first 20.
* The waves merge their lists in shared memory and write 20 keys
  per tile. The 248,320-token vocabulary produces 243 lists per row.
* A block merges up to 16 lists. The first merge leaves 16 lists
  and the last writes scores and IDs directly, saving one dispatch.
  At most 16 input tiles need only the final merge.

Set `TINTERO_QWEN4_RDNA4_TOP20=0` to restore hipCUB. Larger
vocabularies, other architectures and the head-proxy candidate sort
retain their original paths. The change does not alter eligibility
for compact sampling or the scratch allocation.

**Isolated selection.** On the R9700 at 250 W we rotated the
baseline and four first-stage block sizes on random FP32 logits.
The table gives median µs per selection over 40 timed batches of
40 calls after ten warm-up batches, using HIP events. Every variant
returned identical IDs and score bits. These repeated calls run
under different clock and cache conditions than the model traces.

| Rows | hipCUB | 4 waves | 8 waves | 16 waves | 32 waves |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 124.13 | 18.00 | 17.94 | 18.19 | 20.21 |
| 2 | 140.29 | 23.77 | 23.44 | 24.04 | 28.50 |
| 3 | 225.11 | 28.37 | 27.41 | 29.12 | 36.10 |
| 4 | 242.46 | 32.95 | 32.70 | 34.68 | 45.04 |

**Parity.** The [GPU test](../../tests/qwen4_top20_test.cu)
compares both paths for 12 vocabulary sizes from 1 to 262,145,
including partial tiles, signed zeros, ties, NaN and both infinities.
The [resident test](../../tools/qwen4_gpu_parity.py) with
`--resident-top20` checks greedy, penalized and seeded requests with
and without MTP. Both tests passed on gfx1201. The Qwen4 CTest suite
passed 21 tests and skipped two WMMA parity tests.

For the 35B IQ3_XXS model, a separate protocol build recorded
every compact candidate list before sampling. We generated 33 IDs
on each of the 57-token Python, 4K prose and 32K code prompts.
The 96 single-token rows and 118 MTP verification rows included
all positions in a verification call, even when a draft was rejected.
All 4,280 ordered (ID, FP32 score) pairs matched hipCUB byte for
byte. An independent stable descending CPU sort of the previous
router build's 53,140,480 full logits returned the same IDs and
score bits. Prompt logit hashes, generated IDs and draft counts
also matched across the two settings.

**4K traces.** The December 17 release build (`33054a5984eb`) ran
on Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10 and HIP 7.15 with the
250 W cap. Times in ms sum the Top-20 stages over 128 decode steps
in `rocprofv3`. The span includes gaps from the first tile kernel
through the final gather. Dispatch counts cover the full decode.

| MTP | Selector | Calls | All dispatches | First stage | Later kernels | Internal gaps | Span |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | hipCUB | 128 | 103,925 | 4.932 | 2.801 | 1.898 | 9.631 |
| Off | Wave32 | 128 | 103,797 | 1.054 | 0.617 | 0.935 | 2.605 |
| On | hipCUB | 60 | 65,773 | 4.861 | 1.338 | 0.833 | 7.031 |
| On | Wave32 | 60 | 65,713 | 1.129 | 0.285 | 0.439 | 1.854 |

Both A/B pairs produced the same 129 IDs within each mode. Both
MTP runs accepted 68 of 116 drafts. Prompt sampling also saved
one launch in each mode.

**Unprofiled A/B.** We used FP16 KV, 512 MiB PLE, 65,536 positions
and no prefix reuse. Order was hipCUB, Wave32, Wave32, hipCUB for
each mode. Each process generated 65 warm-up IDs, then 257 IDs
three times per input. Rates in tokens/s average requests two and
three, four samples per setting.

| MTP | Input | Prefill hipCUB | Prefill Wave32 | Decode hipCUB | Decode Wave32 | Decode change |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Python 57 | 383.91 | 384.63 | 122.66 | 123.05 | +0.32% |
| Off | Prose 4K | 6,454.64 | 6,428.68 | 118.33 | 118.53 | +0.17% |
| Off | Code 32K | 5,645.93 | 5,637.29 | 117.11 | 117.83 | +0.62% |
| On | Python 57 | 381.81 | 383.03 | 250.73 | 252.11 | +0.55% |
| On | Prose 4K | 6,389.00 | 6,382.05 | 182.83 | 183.85 | +0.56% |
| On | Code 32K | 5,591.85 | 5,590.16 | 236.77 | 238.44 | +0.70% |

With MTP both Wave32 processes beat both controls at each input
length. Without MTP this held only for 32K. In particular the 4K
control means differed by 0.57 tokens/s, more than the 0.20 tokens/s
mean gain. All 18,504 IDs and draft counts across 72 full requests
matched the router build. Timed decode recorded no physical reads.

**Reverse order at 4K.** We repeated Wave32, hipCUB, hipCUB,
Wave32 in each mode. Each process generated 65 warm-up IDs and
five 257-ID requests. The last four requests per process gave
eight timed samples per setting. Without MTP, decode went from
118.21 to 118.65 tokens/s (+0.37%). With MTP it went from 182.76
to 184.12 (+0.75%). Both Wave32 processes beat both controls in
each mode. All 40 full requests matched the reference IDs and
draft counts. All 5,710 power cap samples across the isolated
test and both model sessions read 250 W. The highest sampled
junction temperature was 101 °C.

### Wave32 Split-KV reduction on gfx1201

The [reduction](../../src/qwen4/splitkv.cuh) combines the partial
attention outputs for one 256-channel query head. In the 35B
configuration single-token decode uses 48 splits and normal MTP
verification uses 24. The preceding kernel still partitions the
visible positions in exactly the same way.

* One Wave32 loads the per-split maxima and softmax sums, taking
  a second split in the first 16 lanes for the 48-split case.
  Shuffles reduce the maximum and each lane computes its own
  exponential. Every lane accumulates the denominator in the
  original split order using FP32 fused multiply-adds.
* The wave publishes normalized weights in shared memory. When
  all weights are nonzero, the 256 threads can issue independent
  loads for the whole head before consuming them in split order.
  Otherwise they skip zero weights. Empty splits leave the partial
  vector unwritten. A nonempty split can also have zero weight
  after exponential underflow.
* Both paths use the same gate and optional Q8_1 packing. Other
  split counts and architectures use the serial weight calculation.
  Set `TINTERO_QWEN4_RDNA4_SPLITKV=0` to restore it on gfx1201.

**Isolated timings.** The R9700 ran at a 250 W cap. We rotated
three variants over 16 heads and measured 24 batches of 100 calls
with HIP events after three warm-up batches. The table gives median
µs per call. The middle variant always checked weights before
loading partial vectors. The last used the unrolled path whenever
every normalized weight was nonzero.

| Splits | Rows | Active splits | Serial | Wave32 checked | Wave32 adaptive |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 48 | 1 | 48 | 16.72 | 12.25 | 4.98 |
| 24 | 2 | 24 | 10.28 | 7.94 | 4.23 |
| 24 | 3 | 24 | 10.31 | 7.92 | 4.67 |
| 24 | 4 | 24 | 10.30 | 7.94 | 5.05 |
| 48 | 1 | 11 | 9.42 | 6.92 | 6.96 |
| 24 | 4 | 5 | 6.34 | 5.33 | 5.30 |
| 48 | 1 | 0 | 7.15 | 5.46 | 5.68 |

The [GPU test](../../tests/qwen4_splitkv_test.cu) compares FP32
outputs, Q8_1 bytes and packed scales and sums bit for bit. All 16
combinations of split count, 1–4 input rows and packing passed.
Cases include tied maxima and NaN-filled partial vectors for empty
or underflowed splits. Qwen4 CTest passed 22 tests and skipped two
WMMA tests.

**Model parity.** A separate protocol build captured full logits
with Top-20 disabled for 33 generated IDs on each of the 57-token
Python, 4K prose and 32K code prompts. All 96 single-token rows
(23,838,720 FP32 values) and 118 MTP verification rows (29,301,760
values) matched byte for byte with the optimization off and on
and against the archived router build. Prompt hashes, generated
IDs and draft counts matched between the two settings.

**Trace comparison.** On December 17 we profiled release build
`5910cd0b1fea` on Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10 and HIP
7.15 with `rocprofv3 --kernel-trace`. We used the 35B A3B IQ3_XXS
model with FP16 KV, 512 MiB PLE and no prefix reuse. The 4K prose
and 32K code captures used 8,192 and 65,536 positions respectively.
Times in ms sum the reduction kernels over 128 decode steps.

| MTP | Input | Reductions | Serial | Wave32 | Saved |
| :---: | --- | ---: | ---: | ---: | ---: |
| Off | 4K | 1,280 | 24.20 | 4.99 | 19.21 |
| Off | 32K | 1,280 | 24.25 | 4.98 | 19.27 |
| On | 4K | 737 | 8.57 | 3.13 | 5.43 |
| On | 32K | 534 | 6.44 | 2.44 | 3.99 |

Each A/B pair returned the same 129 IDs and had identical dispatch
counts. MTP accepted 68 of 116 drafts at 4K and 86 of 104 at 32K.
Gaps between the partial attention and reduction kernels changed by
less than 0.005 ms in aggregate per trace. The gain comes from the
reduction itself. The preceding Top-20 binary measured 23.43 ms
without MTP at 4K, slightly faster than the recompiled serial control.

**Unprofiled A/B.** We ran serial, Wave32, Wave32, serial in each
mode with 65,536 positions. Each process generated 65 warm-up IDs
followed by three 257-ID requests per input. The table gives mean
tokens/s on requests two and three, four samples per setting.

| MTP | Input | Prefill serial | Prefill Wave32 | Decode serial | Decode Wave32 | Decode change |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Python 57 | 384.45 | 383.14 | 123.34 | 125.21 | +1.52% |
| Off | Prose 4K | 6,443.20 | 6,432.53 | 118.77 | 120.69 | +1.62% |
| Off | Code 32K | 5,641.52 | 5,639.71 | 118.02 | 119.90 | +1.60% |
| On | Python 57 | 382.20 | 382.42 | 252.82 | 254.07 | +0.49% |
| On | Prose 4K | 6,391.25 | 6,382.21 | 184.32 | 185.37 | +0.56% |
| On | Code 32K | 5,591.23 | 5,589.25 | 238.62 | 240.18 | +0.65% |

Both Wave32 processes beat both controls on decode for every input
and mode. Prefill varied between −0.34% and +0.06%. All 18,504 IDs
and draft counts from 72 full requests matched the preceding Top-20
build. Timed decode recorded no physical reads.

Relative to the December 16 Ubuntu 24.04 results at the same cap,
decode without MTP measured −0.41%, +1.69% and +1.91% at 57, 4K
and 32K. With MTP the differences were +1.89%, +2.60% and +2.84%.
This historical comparison includes all intervening changes and
variation between runs.

**Direct 4K comparison.** To check the recompiled control, we ran
the new default, the archived Top-20 executable (`33054a5984eb`)
twice and the new default again. Each process generated 65 warm-up
IDs and five 257-ID requests. Averaging the last four requests per
process, decode rose from 118.67 to 120.85 tokens/s without MTP
(+1.83%) and from 184.13 to 185.57 with MTP (+0.79%). All 40 full
requests matched the reference IDs and draft counts. No timed
decode recorded physical reads. The cap read 250 W in all 6,096
samples across the isolated test and both model sessions. Peak
sampled junction temperature was 101 °C.

### FP16 Split-KV attention on gfx1201

The [partial attention kernel](../../src/qwen4/splitkv.cuh) runs
before the Wave32 reduction above. The specialization applies to
FP16 KV, 16 query heads, two KV heads, 256 channels and one to
four rows. Other configurations retain the generic kernel.
Set `TINTERO_QWEN4_RDNA4_SPLITKV_DECODE=0` to disable this change
independently of the reduction.

Each of eight waves stages one position for all eight query heads
sharing a KV head. Keeping K and V in their original FP16 format
halves the shared memory per eight-position tile to 8 KiB. Each
wave converts its inputs to FP32 when reading the tile. The score,
softmax and value accumulators stay in FP32.

* One or two rows alternate between two tiles. The barrier after
  filling the next tile also protects reads of the previous tile,
  saving one barrier per iteration. Full tiles have a separate
  unrolled path. At one row rocprofv3 reported 16 KiB LDS for both
  kernels, 64 to 96 VGPRs and zero scratch.
* Three or four rows use one tile and retain both barriers. The
  second buffer gave mixed results across working sets. For example,
  four rows took 34.26 µs with one buffer and 38.45 µs with two in
  an earlier isolated run. The larger test below slightly favored
  two buffers. We kept the lower LDS footprint for these rows.

**Isolated checks.** HIP events measured the median of 21 batches
of 32 launches after nine warm-up batches, rotating all three
variants. Groups of four positions were selected across 32K KV
entries. The first row had 2,051 positions and each following row
had one fewer. Times are µs per launch at a 250 W cap.

| Rows | Splits | Generic | One FP16 tile | Two FP16 tiles |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 48 | 17.66 | 15.80 | **13.44** |
| 2 | 24 | 30.99 | 26.94 | **22.37** |
| 3 | 24 | 42.55 | **32.73** | 31.83 |
| 4 | 24 | 50.95 | **37.81** | 37.64 |

An early version contracted the softmax sum rescaling and first
probability addition into an FMA. This changed some low bits of
the sum. A register constraint now preserves the intermediate
FP32 rounding. Both variants matched the generic partial maxima,
sums and vectors byte for byte in all nine cases, including empty
splits, indexed tails, dense input and 48-split verification.

**Full model.** Ubuntu 26.04.1, kernel 7.0.0-48, ROCm 10.0,
R9700 at 250 W, 35B A3B IQ3_XXS, FP16 KV, 512 MiB PLE and
prefix reuse off. The A/B used the same executable (`5a28db98c810`)
with only the producer switch changed. Both used Wave32 reduction.
For logit dumps we disabled Top-20 and instrumented the serving
protocol. With 33 greedy IDs per input (57, 4K and 32K), prompt
hashes, IDs and draft counts matched. The entire FP32 output
matched byte for byte both across the switch and against the
archived dumps. This covered 96 decode rows (23,838,720 logits)
and 118 MTP rows (29,301,760 logits across 10 two-row, 6 three-row
and 20 four-row calls).

**rocprofv3.** Times in ms sum the partial attention kernels and
the gaps from each kernel's end to the following reduction over
128 decode steps. The 4K trace used an 8K context and the 32K
trace used 64K. Both sides produced the same 129 IDs and dispatch
counts. MTP accepted 68/116 and 86/104 proposals respectively.

| MTP | Input | Calls | Generic | FP16 tiles | Time saved | Gap before | Gap after |
| :---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Off | 4K | 1,280 | 19.49 | 15.26 | 21.70% | 4.621 | 4.626 |
| Off | 32K | 1,280 | 19.66 | 15.19 | 22.73% | 4.651 | 4.632 |
| On | 4K | 737 | 22.77 | 17.17 | 24.59% | 2.681 | 2.688 |
| On | 32K | 534 | 18.75 | 14.33 | 23.55% | 1.968 | 1.959 |

The reduction itself changed by at most 0.031 ms per trace.
All four row counts improved. At 4K with MTP, two rows went
from 26.48 to 18.99 µs per call and four from 40.68 to 31.25 µs.
The single-tile kernel used 8 KiB LDS, 56 VGPRs and zero scratch.

**Unprofiled A/B.** The 64K-context runs used the normal Top-20
path. Each mode ran generic, specialized, specialized, generic in
fresh processes. After 65 warm-up IDs, each input generated three
257-ID requests. Means below use the last two requests per input
and process, four samples per setting, in tokens/s.

| MTP | Input | Prefill generic | Prefill FP16 tiles | Decode generic | Decode FP16 tiles | Decode change |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | Python 57 | 383.63 | 383.27 | 125.42 | 125.21 | −0.17% |
| Off | Prose 4K | 6,459.83 | 6,441.81 | 120.81 | 121.19 | +0.32% |
| Off | Code 32K | 5,653.46 | 5,648.80 | 119.94 | 120.42 | +0.40% |
| On | Python 57 | 383.00 | 382.65 | 254.35 | 254.20 | −0.06% |
| On | Prose 4K | 6,405.90 | 6,391.90 | 185.33 | 186.76 | +0.77% |
| On | Code 32K | 5,606.37 | 5,604.21 | 240.14 | 242.07 | +0.80% |

Both specialized processes beat both controls at 4K and 32K.
At 57 tokens the specialized results fell between the two controls
in both modes. The first and last controls without MTP averaged
125.69 and 125.15 tokens/s at sampled mean clocks of 3,008 and
2,973 MHz. There is no clear short-context gain. Prefill changed
by −0.28% to −0.04%. All 18,504 generated IDs and draft counts
across 72 full requests matched the preceding build. Timed decode
recorded no physical reads.

**Direct 4K check.** Reversing the order, we ran the new default,
the archived Wave32 reduction binary (`5910cd0b1fea`) twice and
the new default again. Each process generated 65 warm-up IDs and
five 257-ID requests. Over the last four requests per process,
decode rose from 120.92 to 121.63 tokens/s without MTP (+0.59%)
and from 185.58 to 186.99 with MTP (+0.76%). All 40 full requests
matched the reference IDs and draft counts. No timed decode
recorded physical reads.

**Regression tests.** `qwen4_splitkv_test` checks both tile layouts
and split counts against exact host sums with position-independent
keys, mixed dense and indexed rows, and sentinels in empty splits.
`python3 tools/qwen4_gpu_parity.py build/tintero --splitkv-decode`
uses 6, 193 and 453 prompt tokens, a 400-token selection budget
and four-token prefill chunks to exercise Split-KV during prompt
evaluation as well as generation. It checks prompt logits, IDs and
draft traces with MTP off, normal verification and exact verification.

The initial synthetic run with default prefill chunks intermittently
gave different prompt logits at 193 and 453 tokens, even comparing
two generic processes with the specialization disabled. The largest
observed absolute difference in that control was 0.01904. This
separate prefill issue is investigated below. The four-token test
retains byte equality and passed twice in all three modes. The
35B comparisons used normal prefill. The final GPU suite passed
22 tests and skipped two WMMA tests. All 7,386 hardware samples
across the investigation reported a 250 W cap. The peak sampled
junction temperature was 101 °C.

### Prefill reproducibility and QSA costs on gfx1201

**Synthetic reproducer.** On the same R9700 at 250 W, each fresh
process ran the 6, 193 and 453 token prompts twice with MTP and
the Split-KV specialization off. The repeats agreed within each
process. The longer inputs varied across processes even with Flash
Attention off. At 193 tokens all keys fit the 400-token budget, so
the difference can occur before any sparse selection is needed.

Six rocprofv3 captures of the same executable showed different
FP32 GEMM kernels. Each process used one tile for all 64 affected
calls. The first changed dispatch preceded the first recurrent
convolution. The columns below are SHA-256 prefixes of FP32 prompt
logits. A tile change did not always change the output.

| GEMM tile | Processes | 193 tokens | 453 tokens |
| --- | ---: | --- | --- |
| MT64x64x32 | 3 | `2f5ec8c` | `993db0e` |
| MT64x64x16 | 1 | `2f5ec8c` | `993db0e` |
| MT16x8x64 | 2 | `c4ef478` | `6f0adf5` |

With `ROCBLAS_USE_HIPBLASLT=0`, eight fresh processes returned
byte-identical arrays across all six requests. The [Split-KV parity
test](../../tools/qwen4_gpu_parity.py) now runs both the original
four-token chunks and a 512-token chunk limit. Only the latter
fixture sets this variable. Two complete runs passed with MTP off,
normal MTP and exact verification at both chunk sizes. This isolates
the library-dependent variation for the test. It does not explain
why the library selected different tiles across launches.

**35B cross-check.** The four 35B traces did not contain the
synthetic fixture's FP32 GEMM family. With the normal backend, the
57, 4K and 32K prompt hashes, 33 greedy IDs per request, draft
counts and all 53,140,480 FP32 decode and verification logits
matched the archived Split-KV run exactly. Across four warm samples
per length and mode from the two preceding optimized processes,
prefill throughput had a sample coefficient of variation of 0.016%
to 0.067% at 4K and 32K, versus 0.18% to 0.44% at 57 tokens.

Do not apply the synthetic workaround to the service. In a separate
diagnostic A/B with full logit dumps, disabling hipBLASLt changed
the 4K and 32K prompt hashes in both modes. Without MTP the IDs
still matched. With MTP the 4K draft counts changed and the 32K
output diverged at ID five. Single 32K prefill times went from
5.70 to 17.14 seconds without MTP and from 5.81 to 17.56 seconds
with MTP. These are diagnostic samples, not steady-state rates.
All 1,963 cap readings in this follow-up were 250 W. Peak sampled
junction temperature was 103 °C.

**QSA breakdown.** Run `python3 tools/qwen4_rocprof.py --qsa
dec_kernel_trace.csv` on a 35B CLI trace from `rocprofv3 --kernel-trace
-f csv`. The table reuses the four optimized traces above. Times
are summed kernel durations in ms, excluding generic index projections
that cannot be identified by name. We include the same-stream Tensile
GEMM feeding each ReLU sum and explicitly named conditional GEMVs.
Decode covers 128 steps. Top-k includes pivot, filter and finalization.
Gaps cover the three boundaries from scoring through finalization
and are separate from kernel time. Other streams can overlap them.

| MTP | Input | Prefill QSA | Decode QSA | Of which scoring | Of which top-k | Internal gaps |
| :---: | --- | ---: | ---: | ---: | ---: | ---: |
| Off | 4K | 3.68 | 32.15 | 4.52 | 14.49 | 13.89 |
| Off | 32K | 106.26 | 37.37 | 9.43 | 14.79 | 13.95 |
| On | 4K | 3.73 | 21.97 | 3.80 | 8.78 | 8.04 |
| On | 32K | 106.64 | 23.41 | 9.35 | 6.83 | 5.89 |

At 32K without MTP the pool dot products, top-k selection and
ReLU head sum cost 37.08, 31.16 and 30.86 ms in prefill. The
separate Flash Attention kernel took 929.77 ms. For decode, the
next candidate is reducing dispatches in the score and selection
chain while preserving tie ordering. The measured gaps are not a
prediction of achievable savings.

### Flash Attention at 4K, 32K and 120K on gfx1201

The 17 December 2026 run used the R9700 at 250 W, Ryzen 9 9900X,
ROCm 10.0, IQ3_XXS 35B A3B, FP16 KV, a 512 MiB PLE cache and the
default hipBLASLt policy. A was the integrated `247d80ac` reference
(`bench/pr.FXLs/build/tintero`). B was a private Release build from
the same revision. Logs, CSV files, microbenchmarks and both versions
of the scan are under `bench/flash.4iNc` on inference-motor.

**Dispatch and reuse.** In `run_attention_mma`, the FP16 gfx1201
specialization requires 256-wide heads and the non-graph Flash path
(M > 16). The dense template applies while all pools fit the budget.
The selected template can also handle contiguous rows at the transition.
Preserve its two independent 128-element sums even for those rows.
One 128-thread workgroup handles a query and a KV head. A quad shares K
through DPP permutations across eight query heads. Each lane reuses
two V columns across those same heads. Sharing between queries would
also require accounting for different selected pools and causal tails.

**Experiment.** B changed the Q row stride from 296 to 260 halves,
removed padding from the 32-entry score and probability rows and used
a uniform fast path for each complete 16-value group. Partial groups
kept checked loads and zero fill. The barrier after PV was removed.
The next score barrier already separates reads of probabilities and
alpha from their next writes. Disassembly of the selected kernel showed
four versus three static barrier signals including setup. The compiler
still emitted 384 static FP16 dot-pair instructions in both binaries.

Single 32K rocprofv3 kernel traces without MTP, in ms, using the
document prompt and two output tokens. Each workgroup had four Wave32
waves. Both scans used 80 VGPRs and zero scratch. Allocated LDS per
workgroup fell from 7,168 to 6,144 bytes.

| Kernel | Launches | A total | B total | A median | B median |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 20 | 28.697 | 29.167 | 1.4365 | 1.4446 |
| Selected | 300 | 891.494 | 890.140 | 2.9623 | 2.9645 |

Total Flash time moved from 920.191 to 919.307 ms. Identified QSA
took 105.423 and 106.552 ms separately. Use
`python3 tools/qwen4_rocprof.py --flash *kernel_trace.csv` for the
scan breakdown and `--qsa` for the selection chain.

**Resident runs.** Each mode ran A/B/B/A in fresh processes without
profiling or prefix reuse. Each process warmed up on 4K prose with
65 output tokens, then ran 4K twice, 32K twice and 120K once. The
document cases used the same code corpus prefix with a Python task
at the end. Context capacity was 131,072. Medians in tokens/s exclude
warm-up and use 256 decode steps after the first token. The 120K
medians have only two samples per binary and mode. For the same input
sizes with the standard three repeats, use `tools/qwen4_r9700.py`
with `--decode-latency --document corpus.txt --include-120k`.

| Input | MTP | Prefill A | Prefill B | Change | Decode A | Decode B |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 6,483.17 | 6,470.49 | −0.20% | 121.34 | 121.10 |
| 32,768 | Off | 5,664.35 | 5,669.72 | +0.09% | 120.23 | 120.20 |
| 122,880 | Off | 5,349.29 | 5,367.45 | +0.34% | 115.20 | 116.97 |
| 4,096 | On | 6,398.20 | 6,437.41 | +0.61% | 186.53 | 186.66 |
| 32,768 | On | 5,602.27 | 5,628.88 | +0.48% | 241.72 | 241.48 |
| 122,880 | On | 5,306.42 | 5,327.66 | +0.40% | 200.35 | 205.31 |

The first 120K A runs gave 113.47 and 195.50 decode tokens/s.
The second A runs recovered most of the apparent difference. The
modified scan does not run in single-token decode or graph verification.
All 40 timed requests agreed on IDs and draft counts within each
input and mode.

**Decision.** Keep A. The changes in prefill were below 0.7% and
inconsistent across modes. The selected median barely changed.
A separate HIP event sweep with 1,024 queries, two KV heads and eight
query heads per KV head exposed a downside on randomly selected pools.
At a starting offset of 131,072, the complete-group fast path with the
original padding and one fewer barrier took 3.774 versus 3.380 ms.
Removing only the barrier took 3.422 ms. Relaxing the waves-per-EU
target to 12 with the fast path caused spills (260 bytes of scratch
for selected) and took 14.339 ms. Removing Q padding entirely also
hurt, taking 6.300 versus 3.048 ms at offset 32,768 in another sweep.
These inputs use sorted random pools of four, unlike the real document.

In a final alternating sweep, HIP's occupancy API estimated 9 active
blocks per multiprocessor for A and 11 for B on the isolated kernels.
This is a residency limit, not measured wave utilization. B took
1.996 versus 2.035 ms dense and 3.844 versus 3.438 ms selected at
offset 131,072. Forcing the two head sums to advance together after
each dot pair improved dense time to 1.924 ms but took 3.688 ms at
that long offset. Keep the existing scheduler freedom. All sweeps used
median HIP event times over four batches of 17 launches per variant.

**Parity.** Separate instrumented processes with top-20 sampling
disabled compared all 248,320 FP32 prompt logits at each length and
mode by SHA-256. For 33 output tokens per request, byte comparisons
matched 95,354,880 bytes of decode rows without MTP and 116,213,760
bytes of verification rows with MTP across the three lengths. These
checks cover the first 32 steps after sampling the prompt. The longer
timings checked IDs and draft counts only. All 52 flash-reference
comparisons passed. Qwen4 CTest passed 25 targets and skipped three.
The NumPy Hadamard test passed separately in the server virtual
environment. Two WMMA tests remained skipped. All 7,269 power-cap
samples across the session read 250 W.

### Adaptive IQ expert tiles on gfx1201

The 35B IQ3_XXS model uses several expert formats. IQ3_S accounted
for 1,920 of the 2,560 tiled IQ down launches in a 32K prompt. The
existing gate/up kernel already skips WMMA for waves without tokens.
In the down kernel, each active wave computed two 16-token fragments
even when the second was empty.

**Routing measurements.** A separate instrumented build of `247d80ac`
copied the 257 expert offsets after bucketing. These synchronized
runs were excluded from timing. All 6,240 layer/chunk histograms
matched with MTP on and off. The table counts only nonempty tiles.
The last column counts redundant 16-token fragments in down, before
restricting the optimization to IQ3_S.

| Input | Layer/chunks | Mean active experts | Mean tiles | ≤16 tokens | ≤32 tokens | Redundant fragments |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 160 | 77.75 | 183.5 | 25.6% | 32.8% | 9.2% |
| 32,768 | 1,280 | 199.24 | 269.7 | 43.2% | 57.7% | 18.4% |
| 122,880 | 4,800 | 204.24 | 274.3 | 43.8% | 59.1% | 18.8% |

**Implementation.** With the Wave32 router, 256 experts, eight routes
and 160–2,048 prompt tokens, the bucket kernel scans the number of
64-token tiles per expert alongside the assignment counts. It writes
the expert ID, first slot and valid count for each tile in expert
order. Unused grid entries have count zero. The buffer takes at most
8 KiB. Fused IQ gate/up and tiled IQ down reuse these entries instead
of searching the offsets in each workgroup. The grid shape, bucket
order used for reduction and 1,024-token prompt chunk stay unchanged.
For IQ3_S down, waves with 1–16 valid tokens skip the second WMMA
fragment. Both projections keep their original K accumulation order.
Decode and verification retain their existing paths.

**Rejected variants.** Isolated tests replayed counts from six
1,024-token chunks with synthetic operands and alternating order.
All variants matched the reference on 234 gate/up and 240 down
layer cases. Summing per-case medians of seven HIP event intervals,
skipping gate/up LDS activation stores for unused groups cost 0.27%.
Precomputing the tile list saved 2.17% in gate/up before charging for
list construction. Splitting up to 32 tokens across two sets of
waves in down cost 4.03%. Skipping empty second fragments across all
formats cost 0.42% overall. IQ3_XXS alone regressed 13.69% with
84 bytes of scratch. With the tile list, IQ3_S down improved 3.38%
when skipping empty fragments versus 1.23% with the list alone.

**Integrated profile.** Two rocprofv3 kernel traces at 32K without
MTP used the same document. Times are summed milliseconds. The
bucket row includes the cost of constructing the list in B.

| Kernel | Launches | A | B |
| --- | ---: | ---: | ---: |
| Expert bucketing | 1,280 | 10.310 | 10.469 |
| Tiled IQ gate/up | 1,248 | 1,043.923 | 1,021.927 |
| Tiled IQ down | 2,560 | 554.396 | 531.548 |
| Total | 5,088 | 1,608.629 | 1,563.944 |

IQ3_S down used 120 VGPRs per lane versus 88. Its median fell
from 216.18 to 205.60 µs. Bucketing used 56 versus 40 VGPRs.
All the above kernels reported zero scratch in both traces.

**Resident measurements.** On 17 December 2026 the Ryzen 9 9900X
and R9700 at 250 W ran the same IQ3_XXS model, FP16 KV, 512 MiB PLE
cache and default hipBLASLt policy as in the Flash Attention comparison.
No prefix reuse or profiler. A was `247d80ac` in `bench/pr.FXLs`.
B was the adaptive build. Each mode used two processes per binary,
in A/B/B/A order. After a 4K warm-up each process ran two 4K prose
requests, two 32K code requests and one 120K code request in a 128K
context. Medians in tokens/s exclude warm-up. Decode covers 256
steps after the prompt token. The first A process ran while a CPU
build was finishing.

| Input | MTP | Prefill A | Prefill B | Change | Decode A | Decode B |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 6,485.00 | 6,484.38 | −0.01% | 121.51 | 120.96 |
| 32,768 | Off | 5,676.30 | 5,688.09 | +0.21% | 120.41 | 120.03 |
| 122,880 | Off | 5,359.19 | 5,381.81 | +0.42% | 116.95 | 116.90 |
| 4,096 | On | 6,400.30 | 6,448.17 | +0.75% | 186.23 | 186.50 |
| 32,768 | On | 5,603.98 | 5,645.01 | +0.73% | 241.42 | 241.16 |
| 122,880 | On | 5,307.49 | 5,342.46 | +0.66% | 205.19 | 205.06 |

The first A process without MTP was faster than the second on the
shorter inputs. A separate B/A/A/B repeat without MTP warmed each
process on 32K instead of 4K and kept the same timed requests.
Keep the series separate because both order and warm-up changed.

| Input | Prefill A | Prefill B | Change | Decode A | Decode B |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | 6,383.09 | 6,454.38 | +1.12% | 120.81 | 121.28 |
| 32,768 | 5,660.33 | 5,717.31 | +1.01% | 120.05 | 120.43 |
| 122,880 | 5,353.88 | 5,395.81 | +0.78% | 116.87 | 116.94 |

Keep the adaptive prefill path. Both long inputs improved in each
series. The 4K effect depends on run conditions. Each 120K median
uses just two samples. Decode differences changed sign across runs.
The measurements do not establish a decode gain.

**Validation.** All 60 timed requests matched on 257 greedy IDs and
accepted/offered draft counts within each input and mode. Separate
instrumented runs with top-20 disabled matched SHA-256 hashes of all
248,320 FP32 prompt logits at each length and mode. Byte comparisons
of the next 32 steps per request matched 95,354,880 bytes of decode
rows without MTP and 116,213,760 bytes of verification rows with MTP.

The router test checks the plan against CPU offsets including ties,
unused entries and the allocation boundary. All 82 `--iq-reference`
comparisons passed, including six new 256-expert cases at 160, 161
and 257 tokens with resident and cached weights. Qwen4 CTest passed
25 targets and skipped three. NumPy Hadamard passed separately,
leaving two WMMA skips. HIP syntax checks passed for gfx1030,
gfx1100, gfx1151, gfx1200, gfx1201 and gfx1201 without RDNA4 WMMA.
All 11,265 cap readings were 250 W. The raw traces, routing counts
and logs are in `bench/adapt.3owm` on inference-motor.

### R9700 — 2,048-token prefill and the first differing float

On 17 December 2026 the adaptive MoE build above was the **1,024**
reference. The **plain 2,048** variant changed only
`TINTERO_QWEN4_PREFILL_CHUNK`. Both ran the IQ3_XXS 35B model,
FP16 KV, 512 MiB PLE, hipBLASLt enabled, no prefix reuse, 128K
capacity and a 250 W cap. Keep these results separate from the
earlier comparison with `247d80ac`.

**Where the outputs diverge.** On the 4K prose prompt without MTP,
probes compared two 1,024-row slices of the first 2,048 tokens.
All tensor indices below start at zero. Embedding, residual and
normalized FP16 mixer inputs matched. Two different questions
identify two different first differences, both in layer 0.

| Order | Projection | Token | Column | FP32 at 1,024 | FP32 at plain 2,048 |
| --- | --- | ---: | ---: | --- | --- |
| First operation | `run_mixer_read` → `hc_down` | 1,024 | 0 | −5.389607 (`c0ac77a9`) | −5.3896227 (`c0ac77ca`) |
| Earliest token | `run_recurrent` → `ssm_beta_alpha` | 0 | 32 | 1.2461168 (`3f9f80c1`) | 1.2461178 (`3f9f80ca`) |

The first 1,024 rows of `hc_down` matched. In the second half
259,925 of 266,240 FP32 elements differed, with maximum absolute
difference 0.00061035156. After the activation and FP16 conversion
the first difference was at (1,025, 30). For the merged beta/alpha
projection the first alpha changed by nine ULPs. In the first half
56,039 of 65,536 values differed, maximum 0.000009536743. The QKV
projection and convolution matched in this half. The first changed
scan output was at (10, 3328).

An interposed `hipblasGemmEx` ran both shapes on **the same device
operands**, comparing one 2,048-column product with two 1,024-column
products. This reproduced the changes in FP16 260×8192 and 2048×4096
and BF16 64×2048, 128×2048, 2048×2048 and 8192×2048 (outputs × K).
At 32K rocprofv3 showed the merged beta/alpha kernel switching
from MT32x32x256 to MT64x64x32. The mixer kept MT64x64x32 but
doubled grid X from 10,240 to 20,480. A matching kernel name alone
does not establish the same summation order.

Splitting the products alone still changed final logits. The next
difference in layer 0 appeared at (1,024, 0) in the FP32 router
(`c09efeae` vs `c09efead`). The router and the shared gate rotate
their starting K coordinate by 64-token groups within each launch.
Restarting both at 1,024 restored the original accumulation order.
These differences precede the first Flash Attention layer.

Plain 2,048 changed all six prompt hashes. Counting generated IDs
from one, the first differences were ID 3 at 4K (202023 → 174992)
and ID 13 at 32K (41489 → 19133) in both modes. At 120K, ID 6
changed without MTP (48441 → 12309). With MTP all 33 IDs in the
diagnostic run agreed despite different FP32 logits.

In the timed 257-ID run the first different ID with MTP at 120K
was number 39. The plain variant is unsuitable for an exact comparison
of decode speed because it generated a different continuation.

| Input | MTP | Prefill 1,024 | Plain 2,048 | Change | Decode 1,024 | Plain 2,048 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 6,511.31 | 6,637.70 | +1.94% | 120.94 | 120.83 |
| 32,768 | Off | 5,697.90 | 6,129.17 | +7.57% | 120.20 | 119.91 |
| 122,880 | Off | 5,389.46 | 5,806.85 | +7.74% | 116.88 | 116.07 |
| 4,096 | On | 6,432.69 | 6,571.40 | +2.16% | 186.16 | 186.12 |
| 32,768 | On | 5,637.44 | 6,077.70 | +7.81% | 241.35 | 243.89 |
| 122,880 | On | 5,338.29 | 5,754.60 | +7.80% | 205.14 | 213.68 |

**Selective split.** The first selective implementation missed a
second 8192×2048 product. The PLE projection used BF16 while the
attention query/gate used FP16 operands. Grouping by dimensions and
output type hid the latter. In a separate same-input check the FP16
product differed in 8,114,682 elements starting at (1,024, 0). After
including this projection, a full 2,048-token block kept the original
1,024-token BLAS shapes for BF16 linear projections, FP16 mixer
down, 2048×4096 output and 8192×2048 query/gate. The two FP32 router
calls per projection also use 1,024 tokens. The MoE tiles, attention,
conversions and other projections still process the larger block.

The original opt-in required gfx1201, 40 layers, width 2048, 8 of 256 experts,
tensor cores and FP32 GEMM output. A final resident window of
1,025–2,047 tokens runs as 1,024 plus the remainder. The persistent
prefix layout has a separate suffix for split 2,048. To reproduce
the fixed split experiment with the current defaults, set these variables.

```sh
export TINTERO_QWEN4_PREFILL_CHUNK=2048
export TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM=1
export TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX=0
```

**Kernel costs.** Each column is one 32K rocprofv3 trace without
MTP. Times are summed milliseconds. The IQ gate/up and down pair
saved 293.314 ms with the selective split. Flash Attention changed by
2.627 ms. The mixer norm and WY preparation were slower at 2,048.

| Prefill | 1,024 | Plain 2,048 | Split 2,048 |
| --- | ---: | ---: | ---: |
| Kernel launches | 62,032 | 35,380 | 39,882 |
| Tensile | 1,204.147 | 1,113.722 | 1,192.230 |
| IQ gate/up | 1,023.252 | 820.206 | 817.167 |
| IQ down | 532.236 | 445.814 | 445.007 |
| Flash Attention | 940.938 | 945.673 | 943.565 |
| FP16 mixer RMS norm | 274.216 | 317.015 | 317.560 |
| WY preparation | 193.465 | 223.861 | 224.173 |
| FP32 router | 148.830 | 143.061 | 147.508 |
| All kernels | 5,555.428 | 5,184.037 | 5,271.791 |

**Parity.** All 248,320 FP32 logits of the last prompt row matched
by SHA-256 at 4K, 32K and 120K with MTP off and on. A diagnostic
binary with top-20 disabled also matched all full FP32 decode and
verification rows for the next 32 steps byte for byte (95,354,880
bytes off, 116,213,760 on). Nine more inputs of 1,025, 2,047, 2,048,
2,049, 3,072, 3,073, 4,095, 4,113 and 6,143 tokens passed the same
prompt and eight-step checks in both modes (71,516,160 and 80,455,680
bytes respectively). These checks cover 24 prompt pairs. They do
not establish equality of every internal state or other models,
offloaded windows, persistent prefix reuse or other BLAS versions.

For a repeatable comparison with a release binary, run this inside
the GPU lock with the benchmark environment. The helper sets both
chunk sizes in separate processes and checks full prompt logits,
33 greedy IDs and draft counts. Comparing full decode rows additionally
requires the instrumented binary.

```sh
for mtp in 0 1; do
    TINTERO_QWEN4_MTP=$mtp TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
        python3 tools/qwen4_r9700.py --engine "$engine" --model "$model" \
        --chunk-parity --document "$corpus" --include-120k
done
```

**Resident performance.** The two timing tables use separate interleaved
series, without profiling or dumps. Each variant ran twice per mode
in separate processes. The order within a mode was A/B/B/A or
B/A/A/B. Each process warmed on 4K then measured two 4K, two 32K
and one 120K request. Values are median tokens/s. Decode covers 256
steps after the prompt token. Some plain-series requests overlapped
a CPU build. Both sides of the split series use the same release
binary with no concurrent build.

| Input | MTP | Prefill 1,024 | Split 2,048 | Change | Decode 1,024 | Split 2,048 |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 6,498.03 | 6,547.78 | +0.77% | 120.86 | 120.99 |
| 32,768 | Off | 5,695.75 | 6,047.99 | +6.18% | 120.01 | 120.11 |
| 122,880 | Off | 5,390.22 | 5,734.58 | +6.39% | 116.88 | 116.93 |
| 4,096 | On | 6,435.44 | 6,483.38 | +0.75% | 186.14 | 186.04 |
| 32,768 | On | 5,640.16 | 5,992.85 | +6.25% | 241.22 | 241.16 |
| 122,880 | On | 5,341.92 | 5,683.50 | +6.39% | 205.23 | 205.30 |

All 40 timed requests in this series matched the reference on 257
greedy IDs and accepted/offered draft counts. Both orders improved
long prefill, with paired gains of 5.92–6.47%. Each 120K median
uses two samples. At 120K with MTP this saves about 1.38 seconds
per prompt. Decode medians moved by at most 0.11%. One 32K MTP
sample at 232.92 tokens/s brought the first pair down by 1.64%,
but the reverse pair gained 0.05%. The split remained opt-in
pending prefix tests. The evidence supports a long
prefill improvement and no reproducible decode change.

**Checks and artifacts.** Qwen4 CTest passed 25 targets and skipped
three. Hadamard passed separately with the NumPy environment, leaving
two WMMA skips. The first run lacked the draft vocabulary in the
isolated build tree. Restoring the test data fixed that failure.
HIP syntax passed for gfx1030, gfx1100, gfx1151, gfx1200, gfx1201
and the gfx1201 fallback without RDNA4 WMMA. The release helper
passed all seven prose lengths in both modes. All 15,074 cap samples
were 250 W. The server directory `bench/chunk.n5NF` contains the
probes, BLAS replay, logs, traces and raw comparisons. File stems
`Bsplitdump` identify the incomplete selective implementation,
`Bextradump` the corrected one and `[AB]split[12][01]` the final
release timings. The reference binaries and service profile were
left in place.

### R9700 — prefix reuse with split 2,048-token prefill

On 17 December 2026 the same R9700 ran the IQ3_XXS model with FP16
KV, 512 MiB PLE, hipBLASLt enabled, a 128K context and the 250 W cap.
Both MTP off and three-step MTP were tested. The checkpoint before
this investigation is `edb69d83`.

**Live turns.** A sequence of 14 requests covered exact repeats,
extensions of partial blocks, a half-block boundary, edits, a new
first token, truncation and a follow-up containing the previous
greedy response. Cold 1,024 and cold split 2,048 matched throughout.
With the old default live-turn policy, both sizes differed from cold
on seven requests per mode. Two continuations changed IDs without
MTP and three with MTP. These counts include later requests that
inherited the first changed state.

The first difference appeared when growing from 2,054 to 3,072
tokens. The repeated prose also matched eight tokens from decode, so
the engine continued at 2,062. Cold prefill would have read from
2,048. A separate chat continuation resumed at 4,131 after a
4,123-token prompt. Both paths changed FP32 logits. Restoring the
last full block instead fixed all 14 cases in each mode.

**Policy.** With `TINTERO_QWEN4_PREFIX=1`, active split 2,048 now
reuses full prompt repeats, aligned extensions and saved boundaries
by default. It replays an unfinished block and generated text as
prompt rows on the next turn. Setting `TINTERO_QWEN4_PREFIX_TURN=1`
explicitly retains live continuation at the cost of cold parity.
Other chunk modes keep their defaults. For a strict 1,024 reference,
set `TINTERO_QWEN4_PREFILL_CHUNK=1024` and `TINTERO_QWEN4_PREFIX_TURN=0`. Persistent snapshots from split
replay have their own layout, separate from ordinary 2,048 and
older live-turn snapshots.

**Long-context parity.** The instrumented run compared cached split
2,048 with cold 1,024 for the same input IDs. Each mode used the
following six requests at N = 4,096, 32,768 and 122,880.

| Request | Expected and observed reused tokens |
| --- | ---: |
| Initial prompt | 0 |
| Identical repeat | N |
| Replace the eighth token from the end | N − 2,048 |
| Undo the edit | N − 2,048 |
| Append 1,027 tokens | N |
| Append the 33 generated IDs and a 57-token follow-up | N |

All 36 comparisons matched on SHA-256 of the full 248,320-element
FP32 prompt row, the following 32 decode or verification steps,
33 greedy IDs and draft counts. The decode and verification hashes
covered 572,129,280 bytes without MTP and 702,248,960 with MTP.
All 30 nonzero reuse counts matched. Inputs reached 123,997 tokens.

**Restart and isolation.** Two fresh processes per MTP mode loaded a
4,123-token prompt from the same private disk cache. Appending 57
tokens after reload restored the 4,096-token boundary. The repeats
and extensions matched cold prompt logits, greedy IDs, draft counts
and FP32 decode or verification rows. Ordinary 2,048, explicit
live continuation and a change of MTP mode all missed as expected.
These checks exercise both configuration and layout isolation. Keep
the same `TINTERO_QWEN4_DUMP_LOGITS` path across restarts. The first
diagnostic changed it between processes and got an expected miss
because the persistent fingerprint includes Qwen4 environment settings.

The new `--prefix-parity` check compares a cold 1,024 process with
a resident split 2,048 process. It verifies actual reuse counts,
prompt bytes, greedy IDs and draft counts and disables persistent
cache reads for the test. The follow-up contains the generated reply.
The helper uses a prose extension of 1,027 tokens, while the
instrumented experiment above used a code extension and additionally
hashed full decode rows. The release helper passed at 4K in both
modes. To cover all lengths, use the normal benchmark environment
with the GPU lock held.

```sh
for mtp in 0 1; do
    TINTERO_QWEN4_MTP=$mtp TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 \
        python3 tools/qwen4_r9700.py --engine "$engine" --model "$model" \
        --prefix-parity --document "$corpus" --include-120k
done
```

**Resident latency.** A and B used the same release binary, prefix
reuse enabled, no profiler, no dumps and no disk persistence. A used
1,024 with live turns explicitly off. B used fixed split 2,048 with
replay enabled. Each mode ran twice per configuration in A/B/B/A or
B/A/A/B order. Each process warmed on 4K and invalidated that
checkpoint before the measured requests. Each length used the same
six operations as above. The repeat generated 257 IDs for a separate
256-step decode measurement. Other requests generated 33.

Values below are median engine prompt times in milliseconds for
A → B. The edit column pools the edit and undo (four measurements
per configuration). Other columns have two measurements per
configuration. A repeat restores logits and reads no new rows, so
dividing the entire prefix length by its elapsed time would inflate
prefill throughput.

| Input | MTP | Initial | Repeat | Edit | Append | Follow-up | Repeat decode (tok/s) |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 629.6 → 635.3 | 0.364 → 0.344 | 173.6 → 339.0 | 204.3 → 204.0 | 174.3 → 356.6 | 117.45 → 120.74 |
| 32,768 | Off | 5735.5 → 5437.1 | 0.405 → 0.406 | 186.9 → 357.0 | 201.5 → 203.3 | 175.8 → 361.8 | 119.67 → 119.79 |
| 122,880 | Off | 22789.1 → 21471.2 | 0.478 → 0.504 | 207.0 → 398.1 | 222.0 → 221.7 | 174.8 → 382.8 | 117.02 → 116.96 |
| 4,096 | On | 639.4 → 645.1 | 0.338 → 0.336 | 175.0 → 342.5 | 207.4 → 207.3 | 176.2 → 358.8 | 185.96 → 184.58 |
| 32,768 | On | 5806.6 → 5489.9 | 0.399 → 0.401 | 188.6 → 359.5 | 204.9 → 206.7 | 176.4 → 365.4 | 241.30 → 239.74 |
| 122,880 | On | 23002.6 → 21658.9 | 0.478 → 0.482 | 210.0 → 401.5 | 224.8 → 223.4 | 176.0 → 386.1 | 205.28 → 205.33 |

All 144 timed requests agreed across variants and repetitions on
input IDs, greedy outputs and draft counts for each case and mode.
At 120K with MTP, B saved 1.34 s on the initial prompt. It spent
0.19 s more on the edit and 0.21 s more on the follow-up. At that
follow-up A could restore N + 1,024 and read 93 tokens while B
restored N and read 1,117. The extra cost depends on alignment.
The aligned append and exact repeat cost about the same. With only
two samples per size, the repeat decode data do not establish a
speedup. In particular one 4K run of A without MTP fell to 114.19
tokens/s. These timings compare two replay policies. They do not
measure the latency of continuing directly from live decode.

Fixed split 2,048 helped long cold prompts but cost more on suffix
edits. This motivated the finer checkpoint below.
The running service was unchanged. All 9,474 power cap
readings were 250 W. The raw logs, row hashes and benchmark scripts
are in `bench/prefix.T1Lz` on inference-motor.

### R9700 adaptive prefill

The engine selects split 2,048 by default on gfx1201 with at least
30 GiB of VRAM, FP16 KV, tensor cores and FP32 GEMM output. It checks
for 40 layers, width 2,048, expert width 512, 8 of 256 experts, PLE,
QSA, matching gate/up formats per layer and at least one IQ3_XXS
expert gate. The measured GGUF mixes quantizations across layers.
The engine budgets scratch before weight placement and promotes the
chunk only if dense weights and experts are resident, with no expert
row cache, DFlash or LoRA weights. MTP is optional.

With `TINTERO_QWEN4_PREFIX=1`, single-session text requests use
adaptive checkpoints by default. Without prefix reuse, the split
compute path still applies. The startup log confirms the compute
path with `gfx1201 prefill 2048, split GEMM 1024`.

- Set `TINTERO_QWEN4_PREFILL_CHUNK=1024` for the smaller chunk.
  Add `TINTERO_QWEN4_PREFIX_TURN=0` for the cold parity reference.
- Set `TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX=0` for fixed checkpoints.
- Set `TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM=0` to disable automatic
  promotion and splitting. Combining this with an explicit 2,048
  chunk reproduces the plain 2,048 arithmetic that diverged above.

The experiment on 17 December 2026 starts at `8cee099e`. A fixed
2,048-token block made a late edit twice as expensive to replay as
a 1,024-token block. The adaptive path keeps the 2,048 compute size
for the body but saves the last full 1,024 boundary strictly before
the prompt end. It stops a launch at this checkpoint and never
subdivides a running kernel. A restored half block first advances
to the next aligned 2,048 boundary. There is still just one saved
block boundary in addition to the prompt end.

For example, 4,096 tokens run as 2,048 + 1,024 + 1,024, saving at
3,072. A 5,123-token prompt runs as 2,048 + 2,048 + 1,024 + 3,
saving at 5,120. Editing token N − 8 at 120K reuses 121,856 tokens.
After an append of 1,027, the next turn can restore 123,904 and
read the remaining 93, just like the 1,024 reference.

The original benchmark explicitly selected the new defaults.

```sh
export TINTERO_QWEN4_PREFIX=1
export TINTERO_QWEN4_PREFILL_CHUNK=2048
export TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM=1
export TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX=1
```

The scheduler skips live turns, DFlash, live LoRA, image requests,
system-prefix caching, prefix windows, forks, tiled appends and
larger prefill windows. Explicit overrides are part of the existing
persistent cache fingerprint. The `--prefix-parity` helper checks
the finer reuse counts unless adaptive spacing is disabled.

**Numerical validation.** The same IQ3_XXS model, FP16 KV, 512 MiB
PLE, hipBLASLt, 128K capacity and 250 W cap ran with MTP off and
with three-step MTP. With top-20 disabled, all 96 prompt pairs
matched the cold 1,024 reference on SHA-256 of the full 248,320
FP32 prompt logits and all subsequent decode or verification rows,
greedy IDs and draft counts. All expected reuse counts matched,
including 80 nonzero hits.

- The six operations from the previous section at 4K, 32K and
  120K used the saved cold hashes from the previous prefix experiment. They
  covered 33 IDs per request.
- The 14-request edit and chat sequence used the saved cold hashes
  for nine IDs per request.
- A fresh cold reference checked nine IDs at each of 16 growing
  lengths, including 1,023/1,024/1,025, 2,047/2,048/2,049,
  3,071/3,072/3,073, 4,095/4,096/4,097, 5,120/5,121, 9,216
  and 13,312. These exercise single-token tails and resuming from
  a half block before several full blocks.

After each of two restarts per mode, the isolated disk cache
restored a 5,123-token prompt. Extending it by 57 tokens restored
5,120. Results matched a fresh cold 1,024 process. A fixed split
2,048 process sharing the directory correctly missed. The release
helper passed the 4K prefix suite in both modes.

**Timing.** The same release binary ran all three modes without
profiling, dumps or disk persistence. A used 1,024 with live turns
disabled, B used fixed split 2,048, and C enabled adaptive prefix
spacing on top of B. The process order was A/B/C/C/B/A without
MTP and C/B/A/A/B/C with MTP, interleaved across the two modes.
Each process warmed up, invalidated its warm-up prefix, then ran
the same initial prompt, repeat, edit, undo, append and follow-up
as the preceding experiment. The repeat generated 257 IDs for
256 decode steps. The other requests generated 33.

Each cell lists A / B / C. Times are median prompt milliseconds
except for repeat decode in tokens/s. Edit includes both the edit
and undo, giving four observations per variant. Other cells have
two observations per variant.

| Input | MTP | Initial | Repeat | Edit | Append | Follow-up | Repeat decode |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 628.9 / 635.2 / 623.7 | 0.357 / 0.369 / 0.320 | 173.5 / 339.1 / 174.0 | 202.1 / 205.7 / 204.1 | 173.4 / 355.8 / 174.8 | 121.11 / 120.76 / 120.77 |
| 32,768 | Off | 5730.0 / 5432.8 / 5435.6 | 0.372 / 0.394 / 0.384 | 185.8 / 356.7 / 186.9 | 201.7 / 203.4 / 202.0 | 174.4 / 361.1 / 175.6 | 120.17 / 119.84 / 119.91 |
| 122,880 | Off | 22766.8 / 21452.9 / 21448.7 | 0.472 / 0.365 / 0.477 | 206.8 / 397.5 / 207.1 | 221.4 / 221.5 / 222.2 | 175.0 / 382.6 / 175.3 | 116.97 / 116.99 / 116.98 |
| 4,096 | On | 639.7 / 645.4 / 632.7 | 0.373 / 0.385 / 0.250 | 175.1 / 342.6 / 175.1 | 206.7 / 207.9 / 206.7 | 175.6 / 358.9 / 175.9 | 185.97 / 185.94 / 186.01 |
| 32,768 | On | 5805.8 / 5487.7 / 5487.9 | 0.368 / 0.402 / 0.379 | 188.6 / 359.9 / 188.9 | 205.0 / 217.0 / 204.1 | 176.4 / 364.8 / 176.4 | 241.50 / 241.19 / 241.46 |
| 122,880 | On | 23011.0 / 21656.3 / 21667.1 | 0.489 / 0.476 / 0.469 | 210.9 / 401.7 / 209.9 | 225.7 / 223.8 / 225.1 | 176.0 / 385.7 / 176.5 | 205.34 / 205.32 / 205.49 |

All 216 measured requests agreed on input IDs, generated IDs and
draft counts across variants and repetitions for each case and mode.
Compared with A, C improved initial throughput by 5.42–5.79% at
32K and 6.15–6.20% at 120K. B and C were within 0.06% of each
other at those lengths. Compared with B, C reduced edit latency by
47.5–48.9% and follow-up latency by 50.9–54.2%. At 120K with MTP
this saved 1.34 s on cold prefill versus A and 209 ms on the
follow-up versus B. Repeat decode medians for C stayed within
0.3% of A. These samples do not establish a decode gain.

The benefit depends on suffix alignment and the amount of shared
text. The short sample series does not establish a speedup at 4K.
The service and launch profiles were left unchanged.
All 7,824 cap readings were 250 W. The raw timing
logs, scripts and comparison hashes are in `bench/adaptive.FuIC`
on inference-motor.

**Automatic selection.** After integrating `main` at `07c91d9e`, we
rebuilt for gfx1201 and repeated the 96 comparisons above with
`TINTERO_QWEN4_PREFILL_CHUNK`, `TINTERO_QWEN4_RDNA4_SPLIT_PROMPT_GEMM`
and `TINTERO_QWEN4_RDNA4_ADAPTIVE_PREFIX` unset for the candidate.
The startup log confirmed the split. Every checked FP32 row, ID,
draft count and reuse count matched expectations. The release binary
also loaded at a capacity of 260,096 tokens with MTP off and on.
It reused 4,096 tokens for an identical prompt and 3,072 for the edit.
This was a capacity check with a 4K input. The longest timed input
was 122,880 tokens. Qwen4 CTest passed 25 targets and skipped three.
Hadamard passed separately with NumPy, leaving two WMMA tests skipped.
The isolated disk restart and extension tests passed again in both
MTP modes, including the fixed-checkpoint cache miss. All 2,351
cap readings during automatic selection and disk tests were 250 W.
The validation artifacts are in `bench/defaults.6Xs5` on inference-motor.

### R9700 split FP16 mixer experiment

On the resident gfx1201 IQ3_XXS model, set
`TINTERO_QWEN4_RDNA4_SPLIT_MIXER=1` to try two complete 1,024-row
mixers within a full 2,048-token prompt block. Leave the chunk,
split GEMM and adaptive prefix settings unset. The default stays
off. This experiment requires the split prompt path, FP16 mixer
and activation, a pending residual update and enough FP16 hidden
cache for the whole block. Decode, verification and the two final
1,024-token blocks keep their existing paths.

The first half completes both projections and the reduction before
the second starts. The halves reuse temporary buffers on one stream.
Residuals, block outputs, scatter weights and both hidden outputs
advance by the row offset. Only the complete result is marked as
cached. The two FP16 reduction inputs total 32 MiB per half versus
64 MiB in a full block. We did not measure cache hit rates.

**Profile.** One rocprofv3 kernel trace per binary at 32K without MTP.
Times sum all mixers beginning with the specialized FP16 RMSNorm,
including the two final 1,024-token blocks. The last row extends each
interval to the start of the next kernel after the reduction.

| Stage, ms | Published | Split mixer |
| --- | ---: | ---: |
| RMSNorm | 314.955 | 301.881 |
| Down weight conversion | 16.044 | 28.799 |
| Down GEMM | 247.438 | 219.347 |
| Activation | 9.241 | 11.711 |
| Up weight conversion | 13.273 | 20.772 |
| Up GEMM | 118.474 | 128.989 |
| Reduction | 169.608 | 89.181 |
| Sum of kernels | 889.033 | 800.680 |
| Including dispatch gaps | 928.513 | 866.938 |

The reduction saved 80.4 ms. Six extra launches per full mixer
increased total prompt dispatches from 42,219 to 49,239. The
additional conversions and the slower up GEMM absorbed some of the
gain. The complete mixer intervals saved 61.6 ms under profiling.

**Validation.** With top-20 disabled, SHA-256 matched on the full
248,320 FP32 logits of the last prompt row and on all 1,975 subsequent
decode or verification rows across 80 prompt pairs. Greedy IDs, draft
counts and reused token counts also matched. The six operations from
the adaptive prefill test used 33 output IDs at four lengths with MTP
off and on. Another 32 pairs used the 16 growing boundary cases with
nine IDs per request. The reference hashes up to 120K and the boundary
cases came from `defaults.6Xs5`. The 250K reference ran fresh with
260,096 positions. A late edit at 256,000 reused 254,976 tokens.

**Timing.** On 18 December 2026 the Ryzen 9 9900X and R9700 at 250 W
ran the published `defaults.6Xs5/replay/build/tintero` (A) and the
isolated candidate (B) with hipBLASLt, FP16 KV, 512 MiB PLE, prefix
reuse, 260,096 positions and automatic block selection. No profiler
or logits dumps. Each mode used A/B/B/A in fresh processes, with and
without three-step MTP interleaved. Each process warmed on unrelated
4K input, then ran 4K prose and 32K, 120K and 250K code prompts.
Each initial rate divides the prompt length by the median prompt
time. Repeat decode covers 256 steps after the first token. Edits
include undo. Each cell has two observations per variant, four for
edits. Times are milliseconds and rates are tokens/s.

| Tokens | MTP | Initial A / B | Prefill A / B | Gain | Decode A / B | Edit A / B |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 631.7 / 625.6 | 6484.27 / 6547.39 | +0.97% | 118.45 / 120.67 | 174.9 / 174.4 |
| 4,096 | On | 635.8 / 630.3 | 6442.33 / 6498.96 | +0.88% | 184.36 / 185.88 | 175.1 / 175.2 |
| 32,768 | Off | 5441.1 / 5384.4 | 6022.33 / 6085.72 | +1.05% | 119.13 / 119.83 | 187.5 / 186.5 |
| 32,768 | On | 5485.6 / 5438.3 | 5973.41 / 6025.44 | +0.87% | 239.94 / 241.18 | 188.8 / 187.8 |
| 122,880 | Off | 21511.2 / 21241.3 | 5712.37 / 5784.95 | +1.27% | 115.48 / 116.99 | 207.5 / 207.8 |
| 122,880 | On | 21658.9 / 21452.7 | 5673.42 / 5727.96 | +0.96% | 204.10 / 205.50 | 209.2 / 209.6 |
| 256,000 | Off | 49456.8 / 48969.7 | 5176.23 / 5227.72 | +0.99% | 112.19 / 113.82 | 252.0 / 252.0 |
| 256,000 | On | 49850.6 / 49416.0 | 5135.35 / 5180.51 | +0.88% | 185.99 / 187.27 | 252.0 / 252.6 |

All 16 paired initial prefills favored B. At 250K the median savings
were 487 ms without MTP and 435 ms with MTP. All 192 measured
requests matched on input IDs, generated IDs, draft counts and
prefix reuse within each case and mode. The first A process in each
mode had slower decode. In the reverse pair the decode rates were
within 0.1% at all four lengths, so these results do not establish
a decode gain. Median edit latency changed by at most 1.1 ms.
Keep this path opt-in pending more workloads and repetitions.
The traces, raw measurements and validation hashes are in
`bench/mixer.zbiA` on inference-motor.

### R9700 BF16 n-gram table with IQ3_XXS

The existing host reader can unpack BF16 PLE rows. To try the packed
device cache with those rows, set both
`TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512` and
`TINTERO_QWEN4_RDNA4_PLE_BF16=1`. The latter flag only admits a BF16
table to the existing gfx1201 cache. It neither chooses the GGUF nor
converts Q8_0 weights. With the flag unset BF16 still uses the host
reader. At this budget a 256-byte BF16 row gives 2,063,868 cache slots
versus 3,913,848 with 136-byte Q8_0 rows, including space for a cold
chunk and the scatter map.

On 18 December 2026 we used the same first IQ3_XXS shard with two
different second shards from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF/tree/38e9fe264223145a2c0b52e77d569da0a1161e9f/ngram).
Separate directories paired the original weights with the Q8_0
and BF16 tables. Each has 160,003,584 rows of 128 values. The BF16
file was 40,960,917,696 bytes with SHA-256
`7acac59cc1bc60d702b85cb99bee81f9912a011b91e6051f836af5d45f70ad49`.

**Cache validation.** The BF16 host path at `cce8485b` and the BF16
device cache matched bit for bit in 48 pairs. With top-20 disabled,
we compared SHA-256 of all 248,320 FP32 logits of the last prompt row
and all 1,709 subsequent decode or verification rows. Generated IDs,
draft counts and prefix reuse matched, including 40 nonzero hits.
We used the six operations from the adaptive prefill test, 33 output
IDs, four lengths and both MTP modes. Switching between Q8_0 and
BF16 changes the actual embeddings and the logits.

**Performance.** The release build ran the two tables with the same
512 MiB cache budget, FP16 KV, hipBLASLt, automatic adaptive prefill,
the default mixer, 260,096 positions and a 250 W cap. No profiler
or logits dumps. With Q8_0 as A and BF16 as B the order was A/B/B/A
without MTP and B/A/A/B with three-step MTP, interleaved. Each fresh
process warmed up on 4K, then ran 4K prose and 32K, 120K and 250K
code prompts with prefix reuse. Both formats received the same
input IDs, including a fixed follow-up. Generated IDs and draft
counts repeated within each format and mode.

Cells show Q8_0 / BF16. Prefill divides input length by median
initial prompt time. Decode measures 256 steps on the repeated
prompt. Rates are tokens/s. There are two samples per format and
mode, four for edits including undo. The final column counts from
one within the 257 generated IDs. Different continuations and MTP
acceptance make decode comparisons workload dependent.

| Tokens | MTP | Initial ms | Prefill | Change | Decode | Edit ms | First different ID |
| ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | Off | 630.5 / 630.1 | 6496.85 / 6500.33 | +0.05% | 118.44 / 119.52 | 174.8 / 174.2 | 3 |
| 4,096 | On | 637.5 / 636.2 | 6425.48 / 6438.70 | +0.21% | 183.58 / 183.91 | 175.1 / 176.1 | 3 |
| 32,768 | Off | 5436.0 / 5440.0 | 6027.97 / 6023.55 | -0.07% | 119.16 / 119.30 | 187.2 / 186.3 | 51 |
| 32,768 | On | 5489.8 / 5495.5 | 5968.93 / 5962.75 | -0.10% | 239.81 / 238.70 | 188.2 / 188.9 | 152 |
| 122,880 | Off | 21497.8 / 21459.9 | 5715.93 / 5726.04 | +0.18% | 115.46 / 115.20 | 207.6 / 207.4 | 6 |
| 122,880 | On | 21661.6 / 21667.5 | 5672.72 / 5671.16 | -0.03% | 204.01 / 201.69 | 209.5 / 209.0 | 17 |
| 256,000 | Off | 49448.9 / 49421.1 | 5177.06 / 5179.98 | +0.06% | 112.24 / 112.62 | 251.8 / 252.1 | 6 |
| 256,000 | On | 49860.7 / 49867.0 | 5134.31 / 5133.65 | -0.01% | 186.02 / 183.46 | 253.2 / 252.8 | 6 |

**Quality checks.** Each format saw the same synthetic Spanish
inputs with reasoning disabled. On 192 balanced four-choice questions
without MTP, the highest FP32 logit among the four answer letters
was correct 111 times with Q8_0 and 112 with BF16. Seven answers were
correct only with Q8_0 and eight only with BF16. With MTP, both
recovered all 16 requested keys across four prompts up to 256,000
tokens. In 100 free responses, exact JSON scored 2/100 for both.
Allowing Markdown fences gave 24/100 and 22/100. The 64-token cap
truncated 54 and 58 responses. Repeating the 96 short tasks with
the opening bracket supplied and up to 192 more tokens gave 31/96
and 29/96 exact matches. These repeated task templates do not
establish an accuracy advantage for either table.

**File reads.** Two other 32K excerpts used three-step MTP and no
prefix reuse. After warming up with 4K prose, each process read its
excerpt twice. No OS page cache flush. Each series has one sample per
excerpt. Entries are first / repeated prompt time in ms and storage
reads charged to the process during each request in MiB.

| Excerpt | Table and device cache | Prompt ms | Reads MiB |
| --- | --- | ---: | ---: |
| 1 | Q8_0, 512 MiB | 5550 / 5469 | 258.61 / 0.00 |
| 1 | BF16, 512 MiB | 5516 / 5473 | 199.40 / 0.00 |
| 1 | BF16, off | 5495 / 5510 | 1.17 / 0.11 |
| 2 | BF16, off | 5697 / 5532 | 434.44 / 2.75 |
| 2 | BF16, 512 MiB | 5484 / 5482 | 0.27 / 0.00 |
| 2 | Q8_0, 512 MiB | 5678 / 5481 | 528.02 / 0.00 |

The second BF16 process on each excerpt benefited from the first
process's reads. These samples do not measure cold-start performance.
Repeated BF16 prefill with the device cache saved 37 and 50 ms
against the host reader on the same inputs. Keep the existing Q8_0
setup. The BF16 cache remains experimental. Logs and scripts are in
`bench/ngram.c5Zi` on inference-motor.

### R9700 full-tile WY preparation

On gfx1201 the Wave32 prompt path specializes the first WY pass
when the row count is a multiple of 64. Each workgroup still owns
one 32-token tile of one value head. The grid now visits two tiles
per head before moving to the next pair across the sequence. Storage
stays head-major. A compile-time length of 32 removes the tail checks.
An odd tile count or a partial last tile keeps the masked kernel for
the whole launch. The triangular solve, scan, decode, verification
and other devices keep the previous implementation.

The two Gram products and the W and U transforms read FP16 fragments
from LDS and use the scan's `wy_dot16`. Each K16 partial starts from
zero and accumulates pairs in order 0, 4, 1, 5, 2, 6, 3, 7 before the
FP32 add. Each lane computes eight rows by four columns of W and U.
Keeping the two K16 iterations separate prevents register spills.

**Isolated checks.** Synthetic inputs used 16 key heads, 32 value
heads and a width of 128. All six outputs (W, U, Qs, Ks, causal M
and final decay) matched the previous kernel bit for bit at 26
lengths from 32 to 2,048, including partial tiles. Median HIP event
times per launch across 12 batches in randomized order follow.

| Tokens | Previous µs | Full tiles µs |
| ---: | ---: | ---: |
| 64 | 24.11 | 13.99 |
| 128 | 28.41 | 18.08 |
| 256 | 54.73 | 32.26 |
| 512 | 109.59 | 57.74 |
| 1,024 | 203.16 | 117.38 |
| 1,536 | 334.90 | 201.59 |
| 1,984 | 475.24 | 252.54 |
| 2,048 | 494.01 | 261.22 |

**Discarded variants.** Separate sweeps compared the following
variants within each run. At 2,048 tokens, grouping four tiles per
head took 355 µs. Pairing value heads that share a key head raised
that to 402 µs. With complete tiles and direct products, groups of
1, 2, 4 and 8 took 285, 277, 292 and 309 µs. Explicit alignment hints
and a wave shuffle for the decay prefix did not improve the result.
The first integrated candidate unrolled both K16 iterations. It used
192 VGPRs and 72 scratch bytes per lane, with actual scratch loads
and stores in the generated code. In a separate sweep, keeping the
loop reduced 297 to 263 µs. Processing four rows per lane at a time
tied at 2,048 and was slower at 1,024 (121 vs 118 µs).

**Profile.** One rocprofv3 kernel trace per binary at 32,768 tokens
without MTP, excluding warmup, decode and the prefix edit. Both
dispatched 42,219 kernels, including 450 preparations of 2,048 rows
and 60 of 1,024. The new specialization uses 160 VGPRs per thread
versus 144. Both use 24 KiB LDS per workgroup and zero scratch.

| Metric | Previous | Full tiles |
| --- | ---: | ---: |
| Mean preparation per 2,048 rows, µs | 463.440 | 272.855 |
| Mean preparation per 1,024 rows, µs | 199.859 | 129.187 |
| All WY preparation, ms | 220.539 | 130.536 |
| WY scan, ms | 222.517 | 223.085 |
| Mixer FP16 RMSNorm, ms | 315.063 | 315.227 |
| Flash attention, ms | 930.069 | 932.850 |
| Tiled IQ MoE gate/up and down, ms | 1,266.595 | 1,271.493 |
| Sum of all prefill kernels, ms | 5,253.670 | 5,174.641 |

Preparation saved 90.003 ms (40.8%). Its previous share of summed
kernel time was 4.2%. Use the unprofiled measurements below for the
effect on total throughput.

The HIP recurrent test compares the FP32 Gram product and both
FP16 transforms bitwise against scalar GPU references. On gfx1201
25 Qwen4 CTest cases passed and three skipped. The NumPy Hadamard
test passed separately in the Python environment. The two native
WMMA parity tests were unavailable. HIP syntax checks passed for
gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201 with the native WMMA
define omitted on gfx1201.

**Model validation.** With top-20 disabled, SHA-256 matched for
all 248,320 FP32 logits of the last prompt row in 80 pairs and
all 1,975 subsequent decode or verification rows. Greedy IDs, draft
offer and acceptance counts and prefix reuse counts matched. The
reference hashes came from `defaults.6Xs5` through 120K and
`mixer.zbiA/Cref{0,1}.jsonl` at 250K. Both MTP modes used 16 growing
boundary cases (nine IDs each) and six operations at each of four
lengths (33 IDs each). Editing near the end of a 256,000-token
prompt reused 254,976 tokens.

**Timing.** On 18 December 2026 the R9700 at 250 W ran IQ3_XXS with
Q8_0 n-grams, prefix reuse, 512 MiB PLE, FP16 KV, hipBLASLt and
260,096 positions. Both binaries chose the default 2,048-token
prefill with 1,024-row split GEMMs. The control was the pre-WY
build in `ngram.c5Zi/replay` (local `cce8485b` plus the inactive
BF16 cache option). The candidate in `wy.0gL3/pass2` had the same
settings. Neither used the experimental split mixer.

Each MTP mode ran A/B/B/A in fresh processes interleaved with
the other mode. Each process warmed on 4,096 tokens with a different
first token to prevent prefix reuse.
No profiler or logit dumps. Prefill uses the input length divided
by mean time with zero reused tokens. Decode averages rates for
256 steps on an exact repeat. Edit is the median prompt time for
four edits and undos, each recomputing 1,024 tokens.

| Tokens | MTP | Prefill tok/s A → B | Change | Decode tok/s A → B | Edit ms A → B |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | off | 6,491.65 → 6,617.35 | +1.94% | 118.50 → 120.65 | 174.32 → 172.13 |
| 4,096 | on | 6,449.94 → 6,534.72 | +1.31% | 184.31 → 186.17 | 175.09 → 173.87 |
| 32,768 | off | 6,027.50 → 6,125.85 | +1.63% | 118.63 → 119.91 | 186.35 → 184.64 |
| 32,768 | on | 5,971.52 → 6,065.05 | +1.57% | 237.63 → 241.46 | 188.79 → 186.37 |
| 122,880 | off | 5,729.13 → 5,816.90 | +1.53% | 115.01 → 117.01 | 207.19 → 204.36 |
| 122,880 | on | 5,674.80 → 5,761.98 | +1.54% | 202.30 → 205.52 | 209.62 → 207.10 |
| 256,000 | off | 5,182.00 → 5,251.40 | +1.34% | 111.65 → 113.83 | 251.49 → 248.84 |
| 256,000 | on | 5,136.47 → 5,207.75 | +1.39% | 184.23 → 187.41 | 252.46 → 250.02 |

Prefill improved in all 16 paired comparisons. At 256,000 tokens
the mean savings were 653 ms without MTP and 682 ms with MTP.
Edit medians fell by 1.23–2.83 ms. The apparent decode gain depends
on the slower first control run. Comparing B2 with A2 gives only
+0.01% to +0.29%. WY preparation runs during prefill, so these
measurements do not establish a decode improvement. Both passes
per binary matched IDs, draft counts and reuse for all 192 timed
requests, including append and next-turn operations. Logs, the
isolated builds, `stages.py`, `validate.py`, `perf2.py` and
`report.json` are in `bench/wy.0gL3` on inference-motor.

### R9700 FP16 mixer RMSNorm at 2,048 tokens

At 2,048 tokens the gfx1201 FP16 prompt mixer assigns one 256-thread
workgroup to the four streams of a token. The workgroups visit tokens
in reverse index order. Low block indices now read the last block
outputs, and high indices write the first normalized rows used by the
split down projection. Correctness is independent of execution order.
Each workgroup reads the block output once and shares it across the
four streams. The scatter FMA, per-stream FP32 reduction tree, single
barrier and FP32 rounding before narrowing are unchanged. The new
dispatch requires no extra buffers, launches or block size overrides.
All other lengths keep their previous dispatch, including 1,024-token
prefix edits. Decode and verification are unchanged.

**Screening.** Each isolated call followed a device copy restoring
the residual, block output and scatter weights. The full mixer used
Q8_0 conversions, two 1,024-row down GEMMs, activation, one up GEMM
and reduction. Median HIP event times cover 12 batches of eight calls
in randomized order after two warmup batches.

An experimental XOR swap of the two halves indexed outside the
grid at 1,536 tokens. Discarded the variant and interrupted sweeps,
including retries with incorrect GEMM tail sizing and multi-token
indexing in the standalone harness. The corrected sweep compared
11 variants at 512, 1,024, 1,536 and 2,048 tokens. Every FP32 residual
and FP16 normalized element matched bitwise at each size.

At 2,048 tokens the first candidate reversed the stream order, used
ordinary loads for the residual and non-temporal stores for its update.
In isolation it reduced RMSNorm from 272.98 to 231.44 µs and the full
mixer from 730.75 to 613.65 µs. On the resident model at 32K without
MTP, rocprofv3 showed RMSNorm **increasing** from 315.16 to 334.54 ms
while the complete mixer intervals fell from 926.01 to 894.99 ms.
The synthetic setup does not reproduce the preceding model kernels.
We dropped the store change and screened alternatives directly on
the model.

**Order and grouping.** The model sweep used a separate experimental
binary at 32K without MTP. Each of 15 alternatives and a control ran
once under rocprofv3. The four-stream reverse order had the lowest
RMSNorm time. The slightly lower mixer intervals with one and two
streams have not been confirmed in an unprofiled comparison. The
isolated columns come from a separate run of the final kernels.

| Streams and order | Isolated norm µs | Isolated mixer µs | Model norm ms | Model mixer ms |
| --- | ---: | ---: | ---: | ---: |
| One, forward | 273.00 | 729.90 | 315.44 | 936.25 |
| Four, forward | 267.45 | 736.82 | — | — |
| One, reverse | 240.33 | 658.93 | 312.41 | 884.78 |
| Two, reverse | — | — | 310.55 | 886.30 |
| Four, reverse | 234.90 | 667.36 | 305.72 | 889.27 |

With four streams in reverse order, non-temporal residual stores
raised model RMSNorm to 332.11 ms. Switching to ordinary loads as
well raised it to 337.86 ms. The two-stream variant with local fences,
wave permutations and non-temporal stores took 335.24 ms. Retain the
existing non-temporal loads and ordinary stores. Cache hit rates were
not measured.

**Final profile.** Separate rocprofv3 captures of the control and
the selected build at 32,768 tokens without MTP. Both traces had
42,219 prefill dispatches. The 1,170 full mixer calls each used
2,048 tokens. Another 156 calls kept the 1,024-token schedule.
The new full-block kernel uses 88 VGPRs per thread versus 24.
Both report 512 bytes LDS and zero scratch per workgroup in the
trace. Mean full-block normalization fell from 254.68 to 246.14 µs.

| Stage, ms | 5ef28a6f | Four streams in reverse order |
| --- | ---: | ---: |
| RMSNorm | 315.146 | 305.179 |
| Down weight conversion | 15.807 | 17.390 |
| Down GEMMs | 249.400 | 236.598 |
| Activation | 9.239 | 9.332 |
| Up weight conversion | 13.042 | 13.207 |
| Up GEMM | 118.470 | 118.788 |
| Reduction | 167.969 | 143.655 |
| Mixer kernels | 889.072 | 844.150 |
| Mixer intervals including dispatch gaps | 928.539 | 883.713 |
| All prefill kernels | 5,181.242 | 5,148.894 |

RMSNorm saved 9.97 ms (3.16%). The largest change was in the final
reduction, which rereads the normalized streams. The two down GEMMs
also changed in opposite directions. The mean first call dropped
from 119.68 to 92.20 µs and the second rose from 81.72 to 98.11 µs.
The full mixer intervals saved 44.83 ms (4.83%).

**Parity.** The HIP mixer test now includes 1,536, 2,047 and 2,048
tokens. It checks residuals, normalized streams, hidden rows and
the FP16 cache bit for bit. On gfx1201, 25 Qwen4 CTest cases passed
and three skipped. NumPy Hadamard passed separately. The two native
WMMA tests were unavailable. The engine passed HIP syntax checks on
gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201, with native WMMA
omitted on gfx1201.

The diagnostic build matched the WY reference hashes from
`wy.0gL3/Cboundary{0,1}` and `wy.0gL3/Cfinal{0,1}` in 80 pairs.
This covers all 248,320 FP32 logits of the last row of each prompt
and 1,975 subsequent decode or verification rows with top-20 disabled.
Greedy IDs, draft offer and acceptance counts and prefix reuse also
matched. The boundary cases used nine output IDs. At each of four
lengths with MTP off and on, the initial prompt, exact repeat, late
edit, undo, append and next turn used 33 IDs per request.

**Timing.** The control was the WY build in `wy.0gL3/pass2` at
`5ef28a6f`. The candidate in `rms.paVV/chosen` changed only
`mixer.cuh` in the engine. Both ran on the R9700 at 250 W with
IQ3_XXS, Q8_0 n-grams, FP16 KV, 512 MiB PLE, hipBLASLt, automatic
prefill sizing, prefix reuse and 260,096 positions. Each MTP mode
ran A/B/B/A in fresh processes interleaved with the other mode.
There was no profiler or logit dump. The first request warmed the
engine using a different first token. Prefill divides input length
by mean initial prompt time. Decode averages rates for 256 steps
on the repeat. Edit uses the median of four edit and undo times
after reusing all but the last 1,024 tokens.

| Tokens | MTP | Prefill tok/s A → B | Change | Decode tok/s A → B | Edit ms A → B |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | off | 6,623.51 → 6,634.72 | +0.17% | 119.06 → 120.67 | 171.62 → 172.17 |
| 4,096 | on | 6,543.19 → 6,565.44 | +0.34% | 184.42 → 186.25 | 173.77 → 173.98 |
| 32,768 | off | 6,127.71 → 6,165.00 | +0.61% | 118.62 → 119.92 | 184.11 → 183.96 |
| 32,768 | on | 6,065.30 → 6,109.15 | +0.72% | 239.15 → 241.67 | 187.21 → 186.91 |
| 122,880 | off | 5,817.13 → 5,855.59 | +0.66% | 115.11 → 117.01 | 204.22 → 205.41 |
| 122,880 | on | 5,762.09 → 5,802.92 | +0.71% | 202.30 → 205.50 | 207.39 → 206.89 |
| 256,000 | off | 5,252.64 → 5,284.93 | +0.61% | 112.74 → 113.86 | 248.91 → 248.72 |
| 256,000 | on | 5,206.88 → 5,240.77 | +0.65% | 184.77 → 187.28 | 249.88 → 249.97 |

All 12 pairs from 32K through 250K favored the candidate. At
256,000 tokens it saved 298 ms without MTP and 318 ms with MTP.
The first control process in each mode had slower decode. In the
reverse pairs, decode changes ranged from −0.19% to +0.20%.
Edit medians changed by −0.50 to +1.18 ms with no consistent
direction. Neither decode nor prefix edits show a reliable gain.
All 192 timed requests matched on prompt hashes, generated IDs,
draft counts and prefix reuse within each case and mode.

**4K follow-up.** The first pair without MTP was 0.10% slower and
the reverse pair was 0.44% faster. A second A/B/B/A sweep measured
ten initial prompts per process, alternating with another 4K prompt
whose first token differed. All 80 measured requests reused zero
tokens and matched the reference IDs and draft counts. With 20
samples per binary and mode, median times fell from 617.462 to
616.006 ms without MTP (+0.24% throughput) and from 625.116 to
622.811 ms with MTP (+0.37%). Without MTP the first pair of process
medians still differed by only 0.104 ms in favor of the control.
The 4K effect is small compared with the timing variation.

Scripts, traces, raw results and binaries are in `bench/rms.paVV`
on inference-motor. The final comparison used `chosen/build`,
`trace2.py`, `validate2.py`, `timing2.py`, `report.json` and
`short4k.py`. The `replay` and `search` builds are experimental.

### R9700 joint IQ3_S group decoding during MoE prefill

The GSQ-RCO IQ3_XXS checkpoint mixes formats. Its IQ3_S expert
weights account for 36 gate/up and 30 down tensors. Each live lane
of the tiled WMMA path already owns 32 weights. In `3ba497e3` the
compiler unrolls four eight-weight decoders and coalesces their
index and sign loads. Explicitly grouping the reads alone gave
little benefit.

The gfx1201 specialization computes the group's scale once, uses
the eight high index bits from one byte and keeps the two-byte
alignment guaranteed by the 110-byte blocks. Each grid lookup
returns four nonzero magnitudes. Subtraction from `0x01010100`
gives the four bytewise negatives modulo 2³². A single
`v_perm_b32` selects positive or negative bytes using four sign
bits. Returning the packed weights and scale by value lets the
compiler schedule this work without an output pointer. Both
16-weight halves receive the same scale. The input format, LDS
layout, inactive lanes, accumulation order and token generation
kernels are unchanged.

**Isolated kernels.** Six routing histograms from one IQ3_S layer
were replayed with synthetic weights, activations and shuffled
token indices. The 2,048-token cases combine consecutive 1,024-token
histograms. HIP events measured 15 batches of three launches after
three warm-up batches, shuffling variant order each time. The table
sums the six per-case medians in µs. Every byte of the gate/up Q8
output and scale pairs and the independent FP32 down output matched.

| Tokens | Projection | Baseline µs | Joint µs | Time change |
| ---: | :--- | ---: | ---: | ---: |
| 1,024 | gate/up | 4,435.4 | 4,282.5 | −3.45% |
| 1,024 | down | 2,221.2 | 2,184.0 | −1.68% |
| 2,048 | gate/up | 8,217.4 | 7,800.7 | −5.07% |
| 2,048 | down | 4,077.3 | 3,989.8 | −2.15% |

**Discarded variants.** At 2,048 tokens, grouping the reads with
the old sign arithmetic changed gate/up by +0.88% and down by
−0.12% in elapsed time. Wide copies increased down time by 16.73%
and introduced scratch. A 32 KiB signed grid indexed by code and
sign nibble cost 17.78% more on gate/up and 31.98% more on down
with paired index loads. Passing the output array by reference
with the byte permutation saved 3.04% on gate/up but cost 0.15%
on down. Its 32K model trace saved 7.53 ms on IQ3_S gate/up and
lost 7.15 ms on IQ3_S down. Only the by-value variant proceeded
to the full timing sweep.

**32K profile.** One rocprofv3 trace per build without MTP captured
42,219 prefill kernels each. IQ3_S gate/up took 368.819 → 357.576 ms
(306 launches) and down took 332.375 → 326.689 ms (1,920 launches).
Together they saved 16.929 ms, about 0.33% of baseline GPU kernel
time. Both builds used 128 VGPRs for gate/up, 120 for down, 16 KiB
LDS per block and zero scratch. Total kernel time went from
5,124.296 to 5,129.916 ms, including 932.139 → 945.049 ms in
Flash Attention. Comparing all 2,150 device function bodies in the
two `gpu_engine.cu` objects found just 11 differences, all IQ3_S
MoE tile specializations. Both Flash Attention bodies were identical.
Use the unprofiled comparison below for end-to-end effects.

**Validation.** The GPU unit test compared all 512 grid entries
under all 16 sign nibbles against the eight-weight decoder across
128 consecutive blocks. It also checked the FP32 scale bits. All
25 executed Qwen4 CTests passed. The NumPy Hadamard test passed
separately and two WMMA parity tests were skipped. HIP syntax checks
passed for gfx1030, gfx1100, gfx1151, gfx1200 and gfx1201 with
native RDNA4 WMMA disabled on the last target.

The diagnostic builds compared 80 pairs against saved `3ba497e3`
results. Each MTP mode covered 16 boundary prompts (1,023 through
13,312 tokens) and six requests at each of four lengths (initial,
repeat, edit, undo, append and next turn). SHA-256 digests of the
full FP32 prompt rows and all 1,975 decode/verification rows matched.
Generated IDs, draft counts offered and accepted, and reused token
counts also matched.

**Unprofiled A/B.** A was `3ba497e3` and B used the joint decoder.
Both ran the same IQ3_XXS checkpoint with Q8_0 n-grams, FP16 KV,
512 MiB PLE, hipBLASLt enabled, 260,096 positions, prefix reuse
and automatic prefill sizing at 250 W. The process order was A−,
A+, B−, B+, B+, B−, A+, A− where + denotes MTP. Each process
warmed up with a different first token. Prefill divides prompt
length by mean initial prompt time. Decode averages rates for
256 steps on the full repeat. Edit is the median of four edit
and undo times after reusing all but the last 1,024 tokens.

| Tokens | MTP | Prefill tok/s A → B | Change | Decode tok/s A → B | Edit ms A → B |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | off | 6,644.25 → 6,661.37 | +0.258% | 118.79 → 120.53 | 171.86 → 171.14 |
| 4,096 | on | 6,569.09 → 6,579.34 | +0.156% | 184.18 → 186.07 | 173.94 → 173.22 |
| 32,768 | off | 6,168.70 → 6,186.43 | +0.287% | 118.72 → 119.88 | 184.36 → 183.72 |
| 32,768 | on | 6,112.17 → 6,128.86 | +0.273% | 238.17 → 241.42 | 186.97 → 186.24 |
| 122,880 | off | 5,856.86 → 5,873.07 | +0.277% | 115.11 → 117.01 | 204.41 → 203.99 |
| 122,880 | on | 5,807.24 → 5,820.33 | +0.225% | 202.48 → 205.38 | 206.42 → 207.02 |
| 256,000 | off | 5,286.54 → 5,291.55 | +0.095% | 112.75 → 113.89 | 248.78 → 248.47 |
| 256,000 | on | 5,243.12 → 5,254.42 | +0.215% | 186.05 → 187.42 | 250.19 → 249.21 |

The candidate won 15 of 16 paired prefill comparisons. It saved
14.6–15.2 ms at 32K and 47.6–57.9 ms at 120K. All 192 measured
requests matched the prompt hashes, generated IDs, draft counts and
prefix reuse across builds. The first A process in each mode had
slower decode. Reversing the order gave −0.15% to +0.08% in decode.
Edit medians moved by less than 1 ms. Neither result establishes a
repeatable benefit for token generation or prefix editing.

**250K follow-up without MTP.** The initial pairs were −0.059%
and +0.249%. A separate B/A/A/B sweep went straight from warm-up
to the same 256,000-token prompt. Both additional pairs favored B
(+0.550% and +0.248%). Mean prompt time in the follow-up fell
from 48,349.104 to 48,157.102 ms. Across all four pairs the
throughput difference was +0.246%. The effect is small enough
that a single run can give the opposite sign.

The isolated builds and data are in `bench/iq32.8MtW` on
inference-motor. The final candidate is in `candidate/build`.
Use `final3.py` and `micro3.py` for the isolated comparison,
`stages3.py` for the traces, `validate23.py` for diagnostic parity,
`timing23.py` and `report.json` for the main sweep and `confirm.py`
for the follow-up. The `chosen` directory holds the discarded
output-array build.

### R9700 byte permutations for expert GEMV during decode

The baseline is `56db4d32` with joint IQ3_S prefill decoding. For
the five IQ2 and IQ3 expert formats on gfx1201, each lane decodes
eight weights at a time during GEMV. The new path reuses the
`v_perm_b32` sign selection from the 32-weight prefill decoder.
It changes how the two packed words get their signs and preserves
the order of FP32 accumulation and wave reductions.

* The 2,048-wide single-token path uses the permutation on both
  separate gate/up and fused down/reduction, with FP32 activations.
* Grouped verification uses it for the one- and two-slot Q8_1
  gate/up loops that process four weight blocks per iteration.
  Three- and four-slot loops keep their existing sign arithmetic.
* Prefill tiles, generic GEMV callers and other architectures keep
  their previous algorithms. Disabling native RDNA4 WMMA also
  disables the specialized byte permutation.

**Screening.** The first candidate also applied the permutation to
the grouped FP32 down projection. Two 128-step greedy repeats at
4K were isolated in each rocprofv3 kernel trace after warm-up.
Without MTP, the five specialized IQ gate/up and down projections
took 288.680 → 271.618 ms in total. With MTP, grouped IQ gate/up
fell from 120.576 to 119.402 ms. Grouped down went from 84.513 to
84.724 ms. IQ3_S alone accounted for 64.602 → 64.682 ms of that
down time. The final candidate leaves grouped down unchanged.

The first candidate's unprofiled screening run used A/B/B/A without
MTP and B/A/A/B with MTP, four 256-step repeats per process and
context. Averaging process medians gave +0.61% at 4K and +0.68% at
32K without MTP, and +0.12% and +0.16% with MTP. These numbers
only guided the selection of the next experiment.

**Final profile.** Repeating the traces in reverse build order
gave the following totals in ms for the five specialized IQ
formats. A is the baseline and B the final candidate.

| MTP | Projection | A ms | B ms | Change |
| :---: | :--- | ---: | ---: | ---: |
| off | gate/up | 188.663 | 174.678 | −7.41% |
| off | down | 100.745 | 96.923 | −3.79% |
| on | grouped gate/up | 120.731 | 119.334 | −1.16% |
| on | grouped down | 84.538 | 84.565 | +0.03% |

Without MTP all five formats were faster on each projection. For
IQ3_S alone, single-token gate/up went from 96.242 to 87.086 ms
and down from 76.471 to 73.685 ms. The gate/up kernels for IQ3_S
and IQ2_S increased VGPR use from 104 to 112 and 96 to 104,
respectively. In the two-token grouped gate/up kernel IQ3_S fell
from 104 to 96 VGPRs and IQ3_XXS rose from 96 to 104. No measured
specialization used scratch. Disassembly of IQ3_S showed 32 static
`v_perm_b32` instructions for single-token gate/up, four for down
and 48 in each grouped gate/up kernel. Grouped down had none.
Summed GPU kernel times went from 1,684.353 to 1,667.372 ms
without MTP and 1,146.929 to 1,144.936 ms with MTP.

**Validation.** The sign test covered all 256 sign bytes against
127 varying packed words. Every byte position visits all 127
nonzero magnitudes. The 8,192 IQ3_S code/sign combinations also
matched the eight-weight reference. All 25 executed Qwen4 CTests
passed. NumPy Hadamard passed separately and two WMMA parity tests
were skipped. HIP syntax checks passed for gfx1030, gfx1100,
gfx1151, gfx1200 and gfx1201 with native RDNA4 WMMA disabled on
the last target.

The same 80 diagnostic pairs as the joint decoder experiment
matched the saved baseline, covering both MTP modes, 16 boundary
prompts per mode and the six prefix operations at each context.
SHA-256 digests of the full FP32 prompt logits and 1,975 decode
and verification rows matched bit for bit. Generated IDs, counts
of offered and accepted drafts and reused tokens also matched.

**Unprofiled A/B.** The 250 W R9700 ran the same IQ3_XXS model,
Q8_0 n-grams, FP16 KV, 512 MiB PLE, hipBLASLt, automatic prefill
sizing and prefix reuse at 260,096 positions. Each mode ran
A/B/B/A in fresh processes interleaved with the other mode.
After a separate warm-up, each context used an initial prompt
and five full-cache repeats of 256 decode steps. The first repeat
warmed up decode. Rates below average the two process medians
of the other four repeats. Prefill divides length by mean initial
prompt time. Edit uses the median of four edit and undo timings
with 1,024 tokens to recompute.

| Tokens | MTP | Decode tok/s A → B | Change | Prefill tok/s A → B | Edit ms A → B |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | off | 121.26 → 122.27 | +0.830% | 6,665.57 → 6,664.57 | 171.70 → 171.87 |
| 4,096 | on | 187.04 → 187.31 | +0.148% | 6,589.92 → 6,592.62 | 173.59 → 173.32 |
| 32,768 | off | 120.42 → 121.39 | +0.807% | 6,179.32 → 6,180.36 | 183.52 → 183.88 |
| 32,768 | on | 242.50 → 242.89 | +0.162% | 6,119.83 → 6,117.73 | 186.33 → 186.21 |
| 122,880 | off | 117.21 → 118.45 | +1.059% | 5,873.68 → 5,873.54 | 204.02 → 203.67 |
| 122,880 | on | 206.21 → 206.48 | +0.133% | 5,821.97 → 5,820.33 | 206.41 → 206.37 |
| 256,000 | off | 114.40 → 115.26 | +0.747% | 5,298.72 → 5,300.10 | 248.02 → 248.00 |
| 256,000 | on | 188.16 → 188.40 | +0.130% | 5,256.24 → 5,256.49 | 249.40 → 249.26 |

All 16 paired decode comparisons favored B. Individual pair
differences ranged from +0.735% to +1.074% without MTP and
+0.046% to +0.263% with MTP. The gain during verification is
small relative to run-to-run variation. Prefill changes ranged
from −0.034% to +0.041% and edit medians moved by less than
0.4 ms. All 320 requests after the separate process warm-up
matched on prompt hashes, generated IDs, draft counts and reuse
within each mode and case. The power cap stayed at 250 W.

Artifacts are under `bench/perm.SFy3` on inference-motor. The
first candidate is in `candidate/build` and the final one in
`final/build`. Use `profstat.py R F` for the final traces,
`validate23.py` for the FP32 comparisons and `ftiming23.py`,
`freport.py` and `report.json` for the unprofiled measurements.

### R9700 Q5_K and Q6_K GEMV during MTP verification

The control is `c1e949c7`. The two multi-row projections accounted
for 208.429 ms of 1,145.649 ms of GPU kernel time in a 4K MTP trace.
The Q6_K vocabulary projection alone took 81.325 ms. Earlier tests
of this projection found little headroom over streaming the weights.
This experiment focused on the internal projections.

**Kernel changes on gfx1201.**

* At width 4,096 for two to four tokens, and width 2,048 for four
  tokens, Q5_K uses integer masks to select scales and minima from
  the two header layouts. This removes the divergent paths for the
  two halves of the wave. At width 4,096 with two tokens the static
  instruction count fell from 333 to 291. With four tokens it fell
  from 399 to 355.
* At width 2,048 with three tokens, Q5_K broadcasts the row index
  from the first lane. Each Wave32 computes one row. The two-token
  case at this width keeps the generic loop.
* At width 4,096 with two or three tokens, Q6_K copies four adjacent
  Q8_1 scale/sum pairs together and selects the two low halves it
  needs. The 16-byte copy uses the original alignment. For two
  tokens, eight 32-bit loads became four 128-bit loads in the
  unrolled body. Four tokens and the vocabulary head keep the
  previous loads.

The existing `TINTERO_QWEN4_RDNA4_K_GEMV` switch gates these fixed
widths. Accumulation order, reductions and launch geometry are
unchanged. Of 2,150 device functions in the two GPU engine objects,
only five Q5_K and two Q6_K multi-row GEMV bodies differed.

**Isolated sweep.** The harness extracts the two dot products and
kernels from the engine and compares the FP32 outputs and guard
regions byte for byte. It rotates through 24 synthetic matrices
per batch for the internal projections. For the 417 MB vocabulary
matrix it uses four launches per batch on one matrix. HIP events
measure the median of 19 batches after five warm-ups, shuffling
the variants before each batch. The table shows µs per launch
for the final code on the changed shapes.

| Format | Width | Rows | 2 tokens A → B | 3 tokens A → B | 4 tokens A → B |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Q5_K | 4,096 | 2,048 | 14.740 → 13.365 | 15.966 → 14.720 | 17.476 → 15.778 |
| Q5_K | 2,048 | 8,192 | unchanged | 26.803 → 25.945 | 28.273 → 27.481 |
| Q5_K | 2,048 | 12,288 | unchanged | 36.023 → 34.780 | 39.248 → 38.631 |
| Q6_K | 4,096 | 2,048 | 16.462 → 15.925 | 16.115 → 15.992 | unchanged |

**Discarded variants.** Changing the number of waves per block or
the unroll factor alone gave inconsistent results. Unrolling eight
blocks on the four-token Q5_K projection with 8,192 rows increased
time from 28.053 to 31.175 µs. A shift-based header selector saved
less than the mask at width 4,096. Rewriting the Q5_K minimum
correction as a conditional result gave little benefit. Combining
Q6_K weight scale loads, simplifying the packed subtraction and
broadcasting every row index failed to improve all token counts.
Grouping the Q8_1 scale loads at width 2,048 had no repeatable
benefit on the vocabulary head.

**Full model.** Separate rocprofv3 traces captured two 128-step
repeats after warming up a 4,096-token prompt. Both MTP traces
had 131,360 launches. Times below are summed GPU durations in ms.

| Projection | Control | Candidate | Change |
| :--- | ---: | ---: | ---: |
| Q5_K width 2,048 | 64.833 | 64.488 | −0.53% |
| Q5_K width 4,096 | 40.788 | 39.155 | −4.00% |
| Q6_K width 4,096 | 21.482 | 21.337 | −0.68% |
| Q6_K vocabulary | 81.325 | 81.305 | −0.02% |
| Combined | 208.429 | 206.285 | −1.03% |

Three-token Q5_K at width 2,048 went from 64 to 56 VGPRs.
Two- and three-token Q6_K at width 4,096 went from 56 to 64 and
64 to 72 VGPRs respectively. All measured GEMV shapes used zero
scratch and zero LDS. Total MTP GPU time was 1,139.131 ms in the
candidate. The non-MTP traces ran none of the changed kernels.

**Correctness.** All eight `--k-gemv-verify` comparisons passed,
including the single-token arithmetic control. All 25 executed
Qwen4 CTests passed. NumPy Hadamard passed separately and two WMMA
parity tests were skipped. HIP syntax checks covered gfx1030,
gfx1100, gfx1151, gfx1200 and gfx1201 with native WMMA disabled
on the last target.

The diagnostic builds matched on all 80 pairs against saved
`c1e949c7` results. Each MTP mode covered 16 boundary prompts and
six operations per context (seed, repeat, edit, undo, append and
next turn). SHA-256 digests of the full FP32 prompt logits and all
1,975 decode and verification rows matched. Generated IDs, counts
of offered and accepted drafts and reused tokens also matched.

**Unprofiled A/B.** The R9700 ran at 250 W with hipBLASLt, the
IQ3_XXS checkpoint, Q8_0 n-grams, FP16 KV, 512 MiB PLE, automatic
prefill sizing, prefix reuse and 260,096 positions. Fresh processes
ran A/B/B/A per mode interleaved with the other mode. Each context
had five full-cache repeats of 256 decode steps after the initial
prompt. The first repeat warmed up decode. Rates average the two
process medians of the remaining four repeats. Prefill divides
length by mean initial prompt time. Edit uses the median of four
edit and undo times with 1,024 tokens to recompute.

| Tokens | MTP | Decode tok/s A → B | Change | Prefill tok/s A → B | Edit ms A → B |
| ---: | :---: | ---: | ---: | ---: | ---: |
| 4,096 | off | 122.15 → 122.17 | +0.015% | 6,670.86 → 6,647.70 | 171.66 → 171.63 |
| 4,096 | on | 187.22 → 187.61 | +0.211% | 6,582.78 → 6,591.51 | 173.61 → 173.53 |
| 32,768 | off | 121.35 → 121.35 | -0.003% | 6,175.34 → 6,173.41 | 184.07 → 184.12 |
| 32,768 | on | 242.76 → 243.47 | +0.293% | 6,113.04 → 6,115.47 | 186.51 → 186.28 |
| 122,880 | off | 118.41 → 118.37 | -0.035% | 5,869.68 → 5,869.43 | 204.24 → 204.55 |
| 122,880 | on | 206.45 → 207.01 | +0.271% | 5,818.20 → 5,816.06 | 206.78 → 206.80 |
| 256,000 | off | 115.26 → 115.23 | -0.028% | 5,296.83 → 5,296.84 | 248.04 → 247.52 |
| 256,000 | on | 188.36 → 188.70 | +0.183% | 5,252.37 → 5,252.56 | 249.36 → 248.99 |

All eight MTP decode pairs favored B, with individual gains from
+0.159% to +0.332%. Without MTP, mean decode rates changed by
less than 0.04% at every length. Edit medians moved by less than
0.6 ms. All 320 requests after the separate process warm-up
matched on prompt hashes, generated IDs, draft counts and prefix
reuse within each mode and case. The power cap stayed at 250 W.

**4K follow-up.** The initial non-MTP prefill result was 0.347%
slower. A separate B/A/A/B sweep measured ten initial prompts per
process, alternating with prompts that changed the first token.
All 40 measured prompts reused zero tokens and matched IDs and
draft counts. With 20 samples per build, median time was
613.238 → 613.202 ms and mean time was 613.305 → 613.706 ms.
The process medians favored opposite builds in the two pairs.
The initial slowdown did not reproduce consistently.

Binaries, traces and raw data are in `bench/gemvk.CY3X` on
inference-motor. The candidate is in `final/build`. The isolated
sweeps used `gen.py`, `gen2.py`, `gen3.py` and `actual.py`.
Use `stats.py CprofR1 CprofF1` for the MTP traces, `validate23.py`
for FP32 parity, `ftiming23.py` and `report.json` for the main
comparison and `short.py` for the follow-up.

## Test kit

`tools/qwen4_hip_testkit.sh` runs every step, keeps going after a failure, and packs the logs into one `.tar.gz`. The parity step needs `numpy`.

```sh
python3 -m venv .venv && .venv/bin/pip install numpy
PYTHON=.venv/bin/python tools/qwen4_hip_testkit.sh --build \
  --model /nvme/Qwen4-35B-A3B-Q4_K_M.gguf --mtp /nvme/mtp-Qwen4-35B-A3B-Q8_0.gguf
```

1. Unit tests cover MMA emulation, both RDNA 3 native FP16 WMMA products against host references, top-20, head proxy, IQ decoding (`qwen4_iq_lowbit_test`), elastic VMM, QSA pool selection, the gfx1201 FP32 and FP16 projections, the four-stream mixer, the recurrent kernels and the eight-expert reduction.
2. `tools/qwen4_gpu_parity.py` on a synthetic model of a few megabytes, no download: every weight format, FP32 and tensor-core kernels, expert cache, elastic VMM, decode graph, MTP and DFlash2 heads. This is the quickest full signal.
3. With `--model`: `tools/qwen4_native_check.py`, greedy tokens against the reference. The kit recognizes the original single-file Q4_K_M and the [three-shard Q4_K_M](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11). Pass the first shard. For other GGUFs the kit generates 64 tokens with the tensor-core and FP32 kernels for manual comparison. A failed check repeats on the code prompt with each fallback below, so the logs show which piece breaks.
4. Prompt reading at 4,096 and 16,384 tokens and 256 decoded tokens, KV `f16` and `q8`, with and without the MTP head; one profiled run and one without the decode graph. The prompts are fixed pseudo-random token IDs, so speeds compare across machines but not with the README tables, which read source code.

5. Long context with KV `q8`: prompts of 60,000, 120,000 and 250,000 tokens with `--ctx` at 64K, 128K and 256K, with and without the MTP head. This shows how much context fits on the card and how fast a long prompt reads. The 250K runs can take 15 minutes each.

Without `--model` the kit stops after step 2. `--quick` runs only KV `f16` at 4,096 tokens and skips step 5; `--no-long` skips only step 5.

### Memory on a 24 GB card with 16 GB of RAM

Estimates, not yet measured: the Q4_K_M weights the engine keeps on the GPU take about 19.9 GiB (16.9 GiB routed experts, 3.0 GiB dense layers, output and embeddings); the per-layer token embedding table (10.7 GiB) stays on disk and is read on demand; FP16 KV takes about 20 KiB a token; the engine leaves 640 MiB free by default (`TINTERO_QWEN4_VRAM_RESERVE_MIB`, or 832 MiB on constrained 35B runs between 4,800 and 6,400 MiB free). The MTP head adds about 1.9 GB, so with it some experts may not fit and the engine switches to its expert cache, which reads the rest from RAM or disk. Keep the GGUF on an NVMe drive, close the desktop session's heavy GPU users, and check the engine's `Qwen4 KV cache` and expert cache lines on stderr.

## If something breaks

| Symptom | Try |
|---|---|
| Crash or wrong tokens only with the decode graph (parity case "... graph", or `native-check-no-graph` passes) | `TINTERO_QWEN4_NO_GRAPH=1` |
| Error in `hipMem*`, "VMM", or growing the KV cache | `TINTERO_QWEN4_ELASTIC=0` (fixed KV for the whole context; lower `--ctx`) |
| Wrong tokens in long prompts, right with `TINTERO_QWEN4_MOE_FP16=1` | INT8 expert kernels (Q4_K, or low-bit IQ on RDNA 2 / `gfx1201`, or with `TINTERO_QWEN4_IQ_I8=1`). RDNA 3/3.5 defaults to FP16 tiles for low-bit IQ formats. |
| Wrong tokens in prompts > 128 tokens on `gfx1100`, right with `TINTERO_QWEN4_DENSE_WMMA=0` | RDNA 3 native FP16 dense WMMA projection tiles (`src/qwen4/dense_rdna3_wmma.cuh`). |
| Wrong tokens, right with `TINTERO_QWEN4_NO_WY=1` | GatedDeltaNet chunk kernels |
| Wrong tokens, right only with `TINTERO_QWEN4_FP32=1` | an emulated FP16 product or hipBLAS; FP32 avoids every emulated product |
| Wrong top tokens with sampling | `TINTERO_QWEN4_TOP20=0` (hipCUB block sort) |
| Out of GPU memory at load | `TINTERO_QWEN4_EXPERT_CACHE_MIB=15000`, a smaller `--ctx`, or no MTP head |
| Out of RAM | `TINTERO_QWEN4_HOST_CACHE_MIB=2048` |
| A kernel fault without a name | `AMD_SERIALIZE_KERNEL=3 HIP_LAUNCH_BLOCKING=1 AMD_LOG_LEVEL=3` and the last kernel in the log; `sudo dmesg | grep -i amdgpu` |

The engine prints `native Qwen4 CUDA` on stderr in the HIP build too; the name refers to the engine, not the vendor.
