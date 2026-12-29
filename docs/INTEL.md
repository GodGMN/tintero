# Experimental Intel SYCL backend

For the Arc Pro B50, see the [32K resident preset](qwen4/sycl-b50-32k.json),
[installed decode results](#installed-b50-decode-results-at-f1e791ad),
[direct decode](#b50-dense-projections-and-recurrent-decode),
[XMX at short and long positions](#xmx-at-short-and-long-decode-positions-on-b50),
[verified MTP decode](#b50-verified-mtp-decode),
[optional CPU vocabulary split](#optional-host-vocabulary-projection-on-the-b50),
[sustained decode comparisons](#repeating-sustained-greedy-decode-across-builds),
[16,384 continuous decode steps](#continuous-decode-from-16384-to-32768-positions),
[editing real Markdown](#editing-a-real-markdown-document-up-to-32k),
[arithmetic calibration](#b50-arithmetic-calibration-and-the-cost-of-a-direct-step),
[streaming bandwidth](#streaming-reads-for-the-decode-workload),
[Xe power and residency](#measuring-sustained-xe-performance-on-linux)
and [prefill measurements](#b50-grouped-iq-loads-and-device-resident-mixer-outputs).
The [default resident preset](qwen4/sycl-b50-resident.json) keeps a
2,048-position context.

The initial target is the Intel Arc Pro B50. The hybrid Qwen4 engine uses SYCL
for dense, shared-expert and routed-expert matrix-vector products. The existing
Qwen4 reference model handles sparse position selection, routing and
stochastic sampling on the host. Standalone dense projections synchronize
with the host after each output chunk. Selected single-token kernels
write their results directly to host USM.

For greedy decoding without penalties or logit dumps, the GPU reduces
cached vocabulary projections to a score and token ID per tile. The host
resolves the final maximum, preferring the lowest ID on ties and rejecting
non-finite scores. At 248,320 Q6_K rows of width 2,048 and 64 MiB chunks
this returns 249 pairs (1,992 bytes) per step in place of 993,280 bytes of
logits. Cold or uncached output weights use the full projection.

On devices with FP16 and work-groups of at least 256, attention with
256-channel heads runs on the device when all four projections fit in
the cache and each fits in one chunk. The host indexer sends selected
positions for sparse attention. Each layer stores keys and values in FP16
and doubles its capacity as the sequence grows, starting at 16 positions.
At 2,048 tokens the 35B test model uses 40 MiB of KV memory across ten
layers, in addition to the weight cache. Reset releases the sequence's KV
storage. Other configurations use the host attention path.

For recurrent layers with 128 channels per head, the SYCL engine keeps the
delta state on the device. Layers with merged QKV/gate and beta/alpha
projections and a four-tap convolution can run the entire recurrent block
on the GPU. Only the input and final projection cross PCIe. This requires
the three matrices to fit together in the weight cache and each to fit in
one transfer chunk. Otherwise the host handles the convolution, decay,
normalization and gating around the device delta update.

The sequence owns the state and releases it on reset. The 30 recurrent
layers of the 35B test model use 60 MiB for delta matrices and about
7.5 MiB for convolution histories and parameters outside the weight cache.
Other head sizes and scalar reference mode use the host recurrence.

On the B50 with resident experts, prefill processes one causal sequence
in chunks of up to 256 prompt tokens. The first token primes the cache. Each
layer then projects a whole chunk before moving to the next layer. The
Q4_K, Q5_K, Q6_K and IQ4_XS kernels reuse each decoded weight across
tiles of up to 16 input vectors. On Battlemage G21 with large GRF
support, Q4_K, Q5_K and IQ4_XS instead share activations across
four output rows and weights across eight prompt tokens when both
dimensions are divisible by the tile size. On the same device, the
four-row Q8_0 projection uses up to 16 prompt vectors except for wide
mixers with 256-lane reductions. Those mixers, BF16 and F32 use up
to eight vectors. PLE hashes each
token against its own causal prefix and the history of earlier chunks.
On Linux the SYCL loader gives the kernel a random-access hint for
the mapped n-gram table. PLE projects all keys and values in a chunk
before applying the causal convolution. For a following chunk of at
least 16 tokens, the host can prepare one chunk of hashed embeddings
while the GPU works on later layers. The engine joins this task before
returning and checks both position and token IDs before reuse.
Each dot product has its own FP32 accumulator. The router
selects and weights experts independently per token. During prefill
the router and experts share one upload of the hidden vectors. For IQ3_XXS, IQ3_S,
IQ2_XXS, IQ2_XS, IQ2_S and IQ1_M matrices with up to 256 experts, the
host groups up to eight slots using the same expert and uploads the
groups once for the gate, up and down projections. A 32-lane subgroup
on the B50 can process four rows together with 256 registers per
hardware thread. The grouped IQ kernels load eight contiguous FP32
activations per lane, decode each eight-weight code once and store the
two or four adjacent output rows together after subgroup reduction.
Results go back to the original slots before the weighted sum in
router order. Attention, convolution and delta updates respect
causal order. Unsupported layers can fall back to individual projections.
Chunks of 128, 64, 32, 16, eight and four handle the tail. Up to three remaining
tokens and the token predicting the first output use the single-token
path. Cancellation and progress reporting occur between chunks. The
scalar reference, CPU device and nonresident modes continue to advance
one token at a time.

The engine serves one text request at a time. Direct decode is the default.
With resident experts, `--mtp` can verify proposals from an embedded predictor
or a prompt continuation against the full greedy target. Sampling and penalties
still use direct decode. Image inputs, LoRA, concurrent slots, engine-integrated
Intel GPU telemetry and Inkling inference remain outside this implementation.

## Linux build

Use CMake 3.24+, Intel oneAPI DPC++ (icpx), an Intel GPU compute runtime and a
Python environment with the packages in [docker/requirements.txt](../docker/requirements.txt).
From the repository root in a oneAPI shell, run

```sh
sycl-ls
cmake -S . -B build-intel -DCMAKE_CXX_COMPILER=icpx -DTINTERO_ENABLE_SYCL=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-intel -j2
ctest --test-dir build-intel -V
```

The SYCL executables select the first visible Intel GPU. If more than one
is available, restrict visibility with `ONEAPI_DEVICE_SELECTOR` and check
the printed device name and backend. A missing Intel GPU is an error. CPU execution
requires an explicit option. Use a separate build directory from HIP or CUDA.

CMake uses oneTBB 2021 or later when its package is visible. During
batched prefill the host uses up to six threads to normalize independent
residuals, look up PLE embeddings and rank sparse keys. The serial
fallback keeps the same
per-token reduction order. To test it, configure a separate build with
`-DCMAKE_DISABLE_FIND_PACKAGE_TBB=ON`.

### Optional B50 matrix check

The standalone check uses the experimental oneAPI `joint_matrix` extension.
Run it on the B50 in the oneAPI shell after the normal build.

```sh
icpx -O3 -std=c++20 -fsycl -DTINTERO_SYCL -Isrc tests/sycl_b50_matrix.cpp -o build-intel/b50-matrix-check
ONEAPI_DEVICE_SELECTOR=level_zero:gpu build-intel/b50-matrix-check
```

The four cases compare every output to a scalar host reference. FP16 uses
FP32 accumulation and tiles of 1×16×16 and 8×16×16 (M×N×K). Signed INT8
uses INT32 accumulation and tiles of 1×16×32 and 8×16×32. A pass establishes
that these operations work on the selected GPU. The Qwen4 projections still
decode packed IQ weights directly and use subgroup reductions. The check
does not measure XMX utilization during inference.

### XMX attention

The Qwen4 SYCL executable accepts `--xmx` on Intel GPUs that advertise
16-wide subgroups and FP16 4×16×16 matrix multiplication with FP32
accumulation. The build uses the experimental oneAPI matrix headers.
Tested compilers include icpx 2026.1 and 2026.2.1. Use a separate CPU test build.

```sh
cmake -S . -B build-intel -DTINTERO_SYCL_TEST_XMX=ON
cmake --build build-intel -j2
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ctest --test-dir build-intel --output-on-failure
```

In grouped attention, four query heads share one tile from the value cache.
During prefill, a device advertising 8×16×16 FP16 matrix products can
share it across eight heads when the group size is divisible by eight.
Consecutive queries with the same number of complete tiles and the same
dense or sparse layout share a launch. Each query keeps its own causal
length, softmax and partial tail.
The kernel multiplies softmax probabilities by cached values in blocks of
16 positions and 16 channels. Each probability is split into its FP16
approximation and an FP16 residual. Both products accumulate in FP32.
For sparse attention the host scores 16 pools at a time, retaining the
FP16 rounding of pooled keys. On x86-64 hosts with AVX-512F, the
four-head, 128-channel indexer reuses a key across all four heads and
rounds each FP32 product before adding. The host appends pooled keys
in token order while the GPU projects Q, K and V. Each query ranks only
the pools complete at its own position.

Sparse prefill loads selected rows directly from the KV cache into
the XMX value tile with Intel's indexed `joint_matrix_apply`. Single-token
decode still gathers the rows into a compact buffer (2 MiB for 2,048
positions and two 256-channel KV heads). In the tiled decode path,
the subgroup scoring the first four query heads for a KV head also
writes the selected V rows into contiguous 16-column strips for XMX.
Each complete tile uses the original row order. The ordinary kernel handles
the final partial tile and groups whose query count per KV head is not
divisible by four. A 32-lane subgroup scores two keys across four query
heads starting at 16 positions during decode. Prompt batches use tiled
scoring from 256 positions and can share keys across eight query heads
when the group size permits.
On shutdown, `xmx_attention_calls` counts layer/token pairs using XMX.
`xmx_attention_launches` counts the actual value-product kernel launches.
Both can be zero for short prompts or uncached attention.

The optional test compares logits and greedy tokens against the scalar
engine, including the switch to sparse attention. It checks the number of
matrix launches as well. A single multiply in the standalone test did not
catch an incorrect multi-tile result with a 1×16×16 prototype on the B50.
The smoke test covers four and eight heads per KV head and a sparse budget
that leaves a partial tile.

## First model run

Use the [Qwen4 GGUF instructions](qwen4/README.md) to put both IQ3_XXS shards
in `models/`. Start with a short token sequence and keep the first shard's
original filename. The engine resolves subsequent shards from the split metadata.

```sh
build-intel/tintero-qwen4-sycl \
  --model models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --tokens 1,7,3 --gen 4 --max-context 2048 --cache-mib 8192
```

The CLI takes token IDs and emits greedy token IDs. To use the Python server
with the same model and its embedded tokenizer, try the [experimental preset](qwen4/sycl-b50.json).

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50.json
```

The preset starts at 2,048 context tokens and an 8 GiB weight cache. These
are trial settings. The CLI default is 512 MiB. The cache holds compressed
matrix chunks of up to 64 MiB each and uses least-recently-used eviction.
Only selected expert slices are staged. By default the weight budget is capped at 75%
of reported device memory. It excludes runtime allocations, host copies and
KV state. Set `--cache-mib 0` to stream all matrices. On exit, the engine prints
cache hits, misses and byte counts. Staged bytes count buffers created on
cache misses, not measured PCIe traffic.

### Optional expert preload

The [resident preset](qwen4/sycl-b50-resident.json) disables thinking by default,
preloads the routed experts and enables XMX attention on the B50. Remove
`--xmx` from its arguments for devices without the required matrix shape.
Run it from the repository root with

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50-resident.json
```

The [32K preset](qwen4/sycl-b50-32k.json) changes only the context limit
from 2,048 to 32,768 positions. The engine predicts the first output from
the final prompt position. Leave at least `generated_tokens - 1` positions
free for decoding. A request for 48 outputs can use 32,721 prompt tokens,
including the chat template.

```sh
python3 -m serve.server --engine tintero --config docs/qwen4/sycl-b50-32k.json
```

For the CLI, try `--preload-experts --cache-mib 13824` in place of
`--cache-mib 8192` on a dedicated 16 GiB B50 with the IQ3_XXS checkpoint.
This mode raises the budget ceiling to 87.5% of reported memory and reserves
space for all routed expert tensors in the main model. The remainder caches
dense projections. The command checks the budget and maximum allocation size
before copying tensors in file order. If allocation fails, omit
`--preload-experts` to return to on-demand loading.

With up to eight active experts, the preloaded path passes the selected IDs
as kernel arguments and processes all selected matrices in one launch per
projection. The gate and up projections share one input upload. SwiGLU
runs on the device, followed by a down projection per expert in the same
batch. The device accumulates the outputs in router order and sends back
one vector. This works with separate or fused gate/up tensors. When all four
shared-expert matrices are cached, that expert uses the same input upload
and contributes to the same output vector.
Larger selections and on-demand mode use the single-expert path.

The merged stream mixer also keeps both projections and the gating step
on the device when its two matrices are cached. It returns the mixed hidden
vector and the residual weights together. For a cached recurrent block,
the mixed vector stays on device and the host receives the projected
block output and the residual weights together. A cold or partially evicted chain
uses the ordinary per-projection path to populate the cache. Floating-point
rounding can differ slightly between these paths.

Preloading trades a longer startup for fewer random reads during decoding.
The embedding tables still use host file mappings. The 21.76 GB n-gram shard
supplies only selected rows per token, so page cache misses on that file can
still affect latency. Compare the first request with a repeat in the same
engine process and record the time to load the model separately.

## Numerical checks

The projection checker tests all 65,536 binary16 encodings against the host
decoder, including signed zeros and subnormals. It checks NaNs by class.
The SYCL device converts packed scales directly through `sycl::half`.

For one 2D tensor, pass its actual shard and name to the diagnostic.

```sh
build-intel/tintero-sycl-check models/model.gguf output.weight
```

It checks up to 64 rows against a scalar reference with a deterministic input.
The width limit is 1,048,576 elements. Non-finite results and absolute errors
above `1e-4 * (1 + abs(reference))` fail. Specialized kernels cover Q8_0,
Q4_K, Q5_K, Q6_K, IQ4_XS, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S.
The general kernel shares the Qwen4 scalar decoders for F32, F16, BF16,
Q5_0, Q2_K, Q3_K and IQ4_NL.
On GPUs advertising 32-wide subgroups, a decode subgroup can share
activations between two Q4_K, Q5_K or rank-256 Q8_0 rows, or four
IQ4_XS rows. Other heights use a single row per subgroup. Batched
Q8_0 retains a work-group reduction.
Wide single-matrix Q8_0 projections with at least 4,096 columns
and at most 512 rows use 256 work-items per row on supported GPUs.
Single F32 and BF16 matrices use the same work-group size with at least
2,048 columns and at most 256 rows.
Devices without 32-wide subgroups use work-group reductions throughout.

## Development without an Intel GPU

The [Intel SYCL workflow](../.github/workflows/intel.yml) builds both SYCL
executables with oneAPI DPC++ 2026.2 on Ubuntu 24.04. It runs the projection,
GGUF and Qwen4 tests on an OpenCL CPU using generated fixtures. It needs no
model download or GPU credentials. Level Zero execution, XMX attention and
the standalone matrix checks still require a compatible Intel GPU.

With a SYCL CPU runtime visible in `sycl-ls`, configure a separate build
with `-DTINTERO_SYCL_TEST_CPU=ON` in addition to the SYCL flags above.
This adds `--cpu` to CTest commands. Both executables also accept `--cpu`
for manual tests. The engine's `--scalar-reference` bypasses SYCL entirely
for matrix products and accumulates in double precision.

The Qwen4 smoke test generates two miniature mixed-quantization models, expands
their weights independently with Python's gguf package and compares greedy
tokens and logits against the expanded FP32 models. It exercises split files,
cache eviction, sparse attention and the server's StrataEngine protocol,
including cancellation and subsequent requests. A separate 129-token test
crosses KV growth and softmax boundaries, then checks the transition to
sparse selection against the scalar engine.

If `ocloc` is available during CPU test configuration, CTest also invokes
the Intel offline compiler for PCI ID `0xe212`. For versioned executables,
set `-DTINTERO_OCLOC=/absolute/path/to/ocloc`. This check requires the OpenCL
CPU runtime and SYCL image dumping. It validates compilation for Battlemage G21.

## Arc Pro B50 validation

Tested on an Intel Arc Pro B50 (8086:e212) with the Linux xe driver, oneAPI
2026.1.1 and the Level Zero runtime on a Ryzen 3 2200G. The GPU exposed a
16 GiB BAR. Both miniature models matched the scalar reference token IDs with
512 MiB, 1 MiB and zero cache. The largest absolute logit difference was
0.003841. The 18 projection formats also passed individually with 64 rows
and 2,048 columns. The CPU and GPU executions use separate build settings.

The platform negotiated PCIe 3.0 ×1 on the upstream bridge (01:00.0 on this
system). During transfers it sustained 0.83 GB/s to the GPU and 0.91 GB/s back
using 16 synchronous 64 MiB copies per direction from pinned host memory.
Check the upstream bridge under load before comparing results on another system.
A separate device allocation test wrote and verified a 12 GiB pattern.

To check the negotiated width, locate the CPU root port and the GPU's upstream
bridge with `lspci -t`. On this machine the two ends of the physical link are
`0000:00:01.1` and `0000:01:00.0`. The internal GPU endpoint reports a
different link. Check both ends while transferring data and compare with
the kernel's boot log.

```sh
for dev in 0000:00:01.1 0000:01:00.0; do
    grep . /sys/bus/pci/devices/"$dev"/{current,max}_link_{width,speed}
done
journalctl -k -b -g '01:00.0:.*available PCIe bandwidth'
```


### Qwen4-35B-A3B IQ3_XXS, 2,048-token context

The test used the ISTA GSQ-RCO IQ3_XXS first shard on a mechanical disk and
the Q8_0 n-gram shard on a SATA SSD. The engine received the five tokens for
`La capital de España es` and generated six tokens greedily, twice in the
same process. All four outputs had identical token IDs. Decode speed counts
the five steps after the first token. Engine setup and prompt time are separate.

| Mode | Engine setup | First prompt | First decode | Repeated prompt | Repeated decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| On demand, 8 GiB | 3.7 s | 110.3 s | 0.15 tok/s | 2.50 s | 4.24 tok/s |
| Preloaded, 13.5 GiB | 66.3 s | 16.0 s | 3.73 tok/s | 1.12 s | 4.30 tok/s |

The preloaded process used 13.31 GiB of resident VRAM after the first request.
It decoded a different code completion at 4.11 tok/s and a short chat at
4.08 tok/s. These are individual runs. The OS page cache was shared across
runs, so startup timings depend on which file pages were already cached.

To isolate storage, we read 16 mapped Q8_0 rows per input token for the same
32 tokens on each disk. With cold file pages the 512 reads took 26.05 s on the
HDD and 0.277 s on the SSD. Repeats took less than 1 ms on both. This measures
row retrieval alone. A symlink from the second shard name beside the main GGUF
to the n-gram file on the SSD is sufficient.

The resident preset also served two streaming chat completions over loopback.
After a 73 s server startup, the first answer was “Madrid” (22.5 s to first
content, including the initial dense weight uploads). The second prompt used
41 input tokens and generated 69 tokens in Spanish at a server-reported
4.4 tok/s. First content arrived after 8.7 s and the request took 24.4 s total.

### Resident expert batching on the B50

The same PCIe 3.0 ×1 system ran the resident preset with a 41-token chat
prompt (“Explica en español cómo se forma un arcoíris en unas 60 palabras.”),
thinking off and temperature zero. Each process generated 48 tokens four
times without prefix reuse. The table shows medians of the last three runs,
excluding startup and the first request. Decode counts 47 steps after the
first token. All twelve runs emitted the same token IDs.

| Implementation | Prompt time | Decode |
| --- | ---: | ---: |
| Single expert per projection (8605a804) | 7.59 s | 4.85 tok/s |
| Batched experts and device SwiGLU | 5.45 s | 6.47 tok/s |
| Also defer dense projection waits until readback | 5.05 s | 6.88 tok/s |

The final version improved median decode throughput by 42% on this prompt.
These measurements include CPU work and transfers. They do not predict
performance at other PCIe link widths or with a different CPU.

### Recurrent state and quantized projections

After enabling the integrated Vega as the primary display, we repeated the
same resident benchmark with GitLab stopped. The B50 still negotiated PCIe
3.0 ×1. We reran the previous executable as a control with the same BIOS
settings. The three builds produced identical token IDs across 12 runs.

| Implementation | Median warm prompt | Median warm decode |
| --- | ---: | ---: |
| Previous binary (f16e1af2) | 5.07 s | 6.88 tok/s |
| Device delta state and Q6_K block decoding | 4.81 s | 7.32 tok/s |
| Also use packed IQ4_XS lookups, unrolled blocks and 32-wide subgroups | 3.96 s | 8.99 tok/s |

The final build improved median warm decode by 31% and reduced prompt time
by 22% versus the control. Its three warm runs ranged from 8.988 to 9.002
tok/s. The first request after loading took 22.87 s for the prompt and
decoded at 7.74 tok/s. Greedy token agreement on this prompt does not
guarantee bit-identical logits when parallel reductions change summation order.

### Cached stream mixers and shared experts

Run the benchmark from the repository root with the Python serving dependencies
installed and the oneAPI environment active. Use `--exe` to compare a previous
build with the same model and configuration.

```sh
ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1 \
    python3 -m tools.sycl_decode_bench
```

The benchmark prints the greedy token IDs, checks each repetition against the
first request and rejects prefix reuse. The medians exclude model loading
and the first request. For 48 output tokens, decode speed uses the 47 timed
steps after the first token. The defaults use 41 input tokens with the
resident preset and the tokenizer from the test checkpoint.

The PRIME A320M-K ran BIOS 6265 with the integrated Vega as primary display
and GitLab stopped. The B50 negotiated PCIe 3.0 ×1. The previous binary was
retested on this configuration because the earlier 8.99 tok/s measurement
predates the BIOS change.

| Implementation | Median warm prompt | Median warm decode |
| --- | ---: | ---: |
| Previous binary (4cc1ed86) | 3.96 s | 8.99 tok/s |
| Wide Q8_0, cached mixers and device expert accumulation | 3.42 s | 10.21 tok/s |
| Also reuse the input for the cached shared expert | 3.27 s | 10.61 tok/s |

The final build decoded at 10.636, 10.610 and 10.591 tok/s in the three
warm runs. Its first request after loading took 20.26 s for the prompt
and decoded at 8.37 tok/s. Results apply to this short prompt and context.
All twelve requests across the three builds produced the same 48 tokens.
The control ranged from 8.994 to 9.564 tok/s. The median throughput gain
was 18% and median prompt time fell by 17%.

### Device recurrent blocks

Using the same BIOS, resident preset and 41-input/48-output benchmark,
keeping all 30 recurrent blocks on the GPU raised median warm decode
from 10.61 tok/s (76c5a8f7) to 11.39 tok/s. The three warm runs measured
11.130, 11.387 and 11.386 tok/s with median prompt time 3.09 s.
The first request took 19.98 s for the prompt and decoded at 8.88 tok/s.
All four requests reproduced the previous build's 48 greedy token IDs.

### Q5_K block decoding

The Q5_K projection now reads the block's two half scales and each lane's
high bits once for eight groups of 32 columns. This checkpoint uses Q5_K
in 14 of 30 merged recurrent input projections and 16 of 30 recurrent
output projections.

On the same resident benchmark the warm runs measured 13.293, 13.287 and
12.869 tok/s. Median prompt time was 2.50 s and median decode improved
by 17% over ef9a88a6. The first request took 19.60 s for the prompt and
decoded at 10.14 tok/s. All four generated token sequences matched the
previous benchmark.

### Attention and device KV cache

The B50 ran the same short test and a 256-token context test with 48
greedy output tokens each. To reproduce the longer input, add
`--pad-to 256` to `python3 -m tools.sycl_decode_bench`. The padding
is a synthetic prefix of 215 token IDs before the original chat template.
Each request starts a new sequence. The measurements below are medians
of three warm requests per case.

| Implementation | Input tokens | Prompt time | Decode |
| --- | ---: | ---: | ---: |
| Host attention (cd6dd2aa) | 41 | 2.50 s | 13.29 tok/s |
| Device attention | 41 | 2.47 s | 14.21 tok/s |
| Host attention (cd6dd2aa) | 256 | 18.54 s | 10.08 tok/s |
| Device attention | 256 | 15.50 s | 13.95 tok/s |

With device attention the three warm decode samples were 14.252, 14.213
and 14.205 tok/s for the short input and 12.906, 13.950 and 13.966 tok/s
for the longer one. The short input ran first and warmed the model for
the longer input. The first cold short request took 18.81 s for the
prompt and decoded at 11.10 tok/s. All seven requests matched the
corresponding host-attention token IDs. The 129-token miniature test
on the B50 had maximum absolute logit error 0.000273.

### Cached greedy selection

With the same Q6_K output head and resident preset, the short-input warm
decode samples were 14.573, 14.555 and 14.916 tok/s. The median was
14.57 tok/s with 2.45 s for the prompt, up from 14.21 tok/s on 47d78f8e.
The cold request after model loading took 19.44 s for the prompt and
decoded at 11.47 tok/s. Temperature, penalties and logit dumps affect
which path runs. The smoke test checks ties across tiles and verifies
that a presence penalty still changes the selected IDs.

The three 256-token requests measured 13.523, 14.686 and 14.690 tok/s
with a median prompt time of 15.04 s. All seven requests matched the
corresponding 48 token IDs from the device-attention run. Two-second
samples of the engine's DRM counters reached 13.39 GiB of resident VRAM.
The upstream port reported 8 GT/s ×1 throughout sampling. A separate
llama-server process appeared in six of 75 samples, including during
the benchmark. Treat small throughput differences as indicative.

### Ryzen 9 9900X and PCIe 5.0 ×8

On 16 December 2026 we repeated the resident benchmark on an ASUS ProArt
X870E-CREATOR WIFI (BIOS 2402) with 32 GiB of RAM and both GGUF shards
on NVMe. The executable from e1522d10 matched the original 2200G binary
byte for byte. Level Zero selected the Arc Pro B50 with the xe driver and
a 16 GiB BAR.

The CPU root port `0000:00:01.3` and Intel upstream bridge `0000:05:00.0`
both reported 32 GT/s ×8 before the run and in all 159 samples taken at
half-second intervals. The internal endpoint `0000:07:00.0` reported
2.5 GT/s ×1. Use the upstream link for the host connection. Five runs of
the same pinned-memory transfer test (16 copies of 64 MiB per direction)
gave medians of 28.56 GB/s to the B50 and 28.89 GB/s back to the host.

| Input tokens | Platform | Median warm prompt | Median warm decode |
| ---: | --- | ---: | ---: |
| 41 | 2200G, PCIe 3.0 ×1 | 2.45 s | 14.57 tok/s |
| 41 | 9900X, PCIe 5.0 ×8 | 2.10 s | 16.69 tok/s |
| 256 | 2200G, PCIe 3.0 ×1 | 15.04 s | 14.69 tok/s |
| 256 | 9900X, PCIe 5.0 ×8 | 13.28 s | 16.21 tok/s |

One short warm-up preceded three short and three padded requests in the
same process. Each generated 48 greedy tokens without prefix reuse. All
seven sequences matched their 2200G counterparts. The first 41-token prompt
after model loading took 5.40 s and decoded at 16.45 tok/s. Warm decode
samples were 16.736, 16.694 and 16.645 tok/s for 41 input tokens and
16.207, 16.248 and 16.198 tok/s for 256. Peak sampled resident VRAM was
13.39 GiB.

The 14.6% and 10.4% warm decode gains measure the platform change as a whole.
CPU, memory, storage and PCIe changed together. The resident preset keeps
expert weights and much of the inference state on the B50, so the transfer
benchmark by itself is a poor predictor of decode speed.

### Intel compute runtime update on the 9900X

On the same host we upgraded seven packages together on 16 December 2026.
The Level Zero GPU driver and OpenCL runtime moved from 26.31.39395.14 to
26.44.40734.11, the Level Zero loader and headers from 1.32.0 to 1.34.0,
IGC and its OpenCL frontend from 2.40.13 to 2.43.10, and GMM from 22.10.1
to 22.10.2. Linux, the xe kernel driver, firmware and the 70 W power cap
stayed unchanged.

We reused the e1522d10 executable and the resident preset above. A fresh
control run preceded the upgrade. Each of two processes after the upgrade
ran one warm-up, three short requests and three padded requests. The last
column pools the six warm samples for each input length.

| Input tokens | Original reference | Fresh control | Updated run 1 | Updated run 2 | Updated median |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 41 | 16.69 | 16.71 | 19.25 | 18.92 | 19.07 tok/s |
| 256 | 16.21 | 16.28 | 18.69 | 18.53 | 18.61 tok/s |

Median warm prompt time fell from 2.099 s to 1.983 s for 41 tokens and
from 13.251 s to 12.565 s for 256. The 14 post-upgrade generations all
matched the corresponding 48 greedy token IDs. These results measure the
seven packages together. They cannot isolate the effect of any one library.

During the two updated runs, the engine used the B50 at `0000:07:00.0`.
Peak sampled resident VRAM was 13.39 GiB. The package reached 66 °C and
VRAM reached 62 °C. Of 258 half-second samples with an active engine, 252
reported `pl2` and six reported `none`. Neither `reason_thermal` nor
`reason_prochot` was asserted. The xe boot warning about the thermal mailbox
coexisted with working temperature sensors.

### IQ2 expert projections on the B50

For IQ2_XS and IQ2_XXS, each of 32 lanes now reads eight adjacent values
in a 256-weight block. This lets a single lane reuse the grid index and
sign bits. In an isolated test with eight experts from the two GGUF shards,
the median time per projection fell by roughly 6–9% at widths 512 and
2,048. IQ2_S, IQ3_S and IQ3_XXS slowed down with this layout alone, so that
build kept the strided mapping. Grouping four or eight rows per work-group also failed
to improve these IQ3 measurements.

With the updated runtime, two consecutive runs using matching compiler
options measured the following warm medians. Each cell represents three
generations after warm-up.

| Input tokens | Original mapping | Adjacent IQ2_XS and IQ2_XXS | Decode gain |
| ---: | ---: | ---: | ---: |
| 41 | 18.90 tok/s | 19.46 tok/s | 2.9% |
| 256 | 18.51 tok/s | 19.07 tok/s | 3.0% |

The changed accumulation order can affect FP32 rounding. All seven greedy
sequences in this comparison matched the original IDs. Other prompts can
still diverge, especially when competing logits are close.

A clean Release build with the new mapping passed all three SYCL tests
and matched the same seven sequences. Its three warm runs per prompt gave
medians of 19.65 tok/s for 41 input tokens and 19.19 tok/s for 256.
Median prompt times were 1.920 s and 12.178 s respectively.

### Native scale conversion and XMX attention on the B50

On 16 December 2026 we reran the resident Qwen4-35B-A3B IQ3_XXS preset
on the 9900X with compute runtime 26.44.40734.11. The control used de472ac8.
The next two columns use a single new executable with XMX off and on.
For the 48-token requests we report the median of three warm generations.
The 512-token check used a different prompt and one generation per mode.
Decode timing excludes the first token.

| Input / generated tokens | Control | Native scales | Native scales + XMX |
| ---: | ---: | ---: | ---: |
| 41 / 48 | 19.97 tok/s | 21.35 tok/s | 21.80 tok/s |
| 256 / 48 | 19.40 tok/s | 20.90 tok/s | 21.49 tok/s |
| 62 / 512 | 19.05 tok/s | 20.96 tok/s | 21.52 tok/s |

All seven short generations and the 512-token output matched the
corresponding control IDs. The 512-token run dispatched 5,580 XMX attention
kernels. Its measured gain was 12.9% over the control and 2.7% over the
same binary without XMX. These single-run differences include clock and
temperature variation. Other prompts can produce different greedy tokens
because the matrix path changes the order and precision of accumulation.
The card energy counter averaged about 70 W under load with the original
power settings.

To compare the two paths with repeated generations, run the following
from the repository root in the oneAPI Python environment.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
python3 -m tools.sycl_decode_bench --no-xmx
python3 -m tools.sycl_decode_bench
python3 -m tools.sycl_decode_bench --pad-to 256
python3 -m tools.sycl_decode_bench --tokens 512 --runs 1 \
  --prompt 'Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
```

### Packed IQ expert projections on the B50

For the next comparison on 16 December, the 9900X host was running Ubuntu
26.04.1, Linux 7.0.0-48 and icpx 2026.2.1 with the same B50 compute driver.
We reran the installed 6bb94f81 binary under the current runtime. All runs
used the resident preset, XMX attention, both original GGUF shards and the
factory power limit. Each median excludes one warm-up and uses three fresh
requests. For the long prompt above, replace `--runs 1` with `--runs 3`.

In a separate instrumented build we summed SYCL command start-to-end times
over 16 decode steps following 20 input tokens. Per step, 66 IQ3_S projections
took 8.81 ms, 22 IQ2_S took 2.79 ms, ten IQ3_XXS took 1.86 ms and two IQ1_M
took 1.49 ms. The two Q8_0 stream mixer projections across 80 mixers took
5.85 ms. Profiling adds overhead, so throughput below uses ordinary queues.

Each lane now decodes eight consecutive weights from one block. The kernel
reuses scales, grid indices and signs, applies four signs at a time to packed
bytes and performs the dot product in FP32. IQ1_M uses signed grid bytes
and its separate offset. The stored weights and weight cache are unchanged.
Comparing eight real experts per available format and width against the
previous mapping gave a maximum absolute projection difference of 6.26e-7.
The reduction order changed for four formats, so other prompts can diverge.

| Projection implementation | 41 in / 48 out | 62 in / 512 out |
| --- | ---: | ---: |
| 6bb94f81 control | 21.900 tok/s | 21.284 tok/s |
| Packed IQ3_S, IQ3_XXS and IQ2_S | 27.626 tok/s | 27.126 tok/s |
| Also pack IQ1_M, IQ2_XS and IQ2_XXS | 29.999 tok/s | 29.473 tok/s |

The six-format build measured 29.473, 29.460 and 29.505 tok/s over 511
timed steps per request. Median prompt time for 41 tokens fell from
1,714.67 to 1,208.19 ms. Both prompts matched the archived XMX token IDs
on every run, including warm-up.

### Dense dispatch and XXS loads

For a single matrix, the host now resolves the selected expert offset and
launches a one-dimensional kernel. This also covers the common dense case.
The Q4_K, Q5_K and Q8_0 loops unroll four blocks at a time. The specialized
dense kernels use the same binary16 conversion as the IQ kernels. Two
16-bit loads read the packed scale and signs in IQ2_XXS and IQ3_XXS, even
when the word begins two bytes past a four-byte boundary.

We repeated the same three warm generations per case, including the
synthetic 256-token input. The baseline and final results use the 6bb94f81
control and the new build respectively. Times before the slash are median
prompt milliseconds and rates after the slash are median decode tokens/s.

| Input / output | Control | Packed IQ (1cd20847) | Packed IQ + dense dispatch and XXS loads |
| --- | ---: | ---: | ---: |
| 41 / 48 | 1714.67 / 21.900 | 1208.19 / 29.999 | 940.65 / 36.947 |
| 256 / 48 | 10856.90 / 21.426 | 7607.87 / 29.661 | 5970.51 / 36.135 |
| 62 / 512 | 2653.53 / 21.284 | 1845.81 / 29.473 | 1441.89 / 36.243 |

The 512-token runs measured 36.356, 36.224 and 36.243 tok/s, a median gain
of 70.3% over the fresh control. All twelve requests reproduced the archived
token IDs. Peak sampled resident memory on the xe device at 0000:07:00.0
was 13.43 GiB. The profile now puts IQ3_S at 2.39 ms per step and the Q8_0
mixer pair at 3.25 ms. The Q6_K vocabulary projection took 3.27 ms.

A separate full-logit test used `--tokens 1,7,3,5,7,1,7,3,1,2,3,4,5,6,7,8,9,10,11,12`
and `--gen 32` with `TINTERO_QWEN4_DUMP_LOGITS` set. All 32 argmax IDs agreed
with the control. Across 7,946,240 logits, the maximum absolute difference
was 0.000282 (rounded up) and the RMS difference was 0.0000293. The two
optimized builds produced identical logit dumps. The CPU suite passed all
three tests, the B50 suite passed all four including XMX, and both shapes
of the standalone FP16 and INT8 matrix checks passed.

### Q6_K scale loads

The output head still reads the original 210-byte Q6_K blocks. For each
half block, two unaligned word loads fetch all eight signed scales. Lanes
select the byte for their 16-column group. This leaves both the order of
accumulation and the cache size unchanged.

In two isolated sweeps of a 39,945-row chunk from `output.weight`, median
time fell from 669 and 671 µs to 423 and 449 µs. Every FP32 output matched
bit for bit. An experimental 256-byte layout with precomputed FP32 scales
took 440 and 448 µs and used more memory. It was discarded. Flattening the
eight expert routes also showed inconsistent gains across IQ formats.

| Input / output | 91421b4b | Paired Q6_K scale loads | Median prompt |
| --- | ---: | ---: | ---: |
| 41 / 48 | 36.947 tok/s | 39.121 tok/s | 932.91 ms |
| 256 / 48 | 36.135 tok/s | 38.298 tok/s | 5926.25 ms |
| 62 / 512 | 36.243 tok/s | 38.208 tok/s | 1433.19 ms |

Warm long runs measured 38.359, 38.208 and 38.126 tok/s. All three prompts
matched their reference IDs on warm-up and all three repetitions. The
32-step logit dump was byte-identical to 91421b4b. Peak sampled resident
memory was 13.43 GiB.

With XMX disabled on 91421b4b, the 41-token prompt gave 37.525 tok/s and
the 512-token generation gave 35.060 tok/s. The corresponding XMX rates
were 36.947 and 36.243. The preset retains XMX for sustained generation.
The expert projections use packed integer decoding and FP32 arithmetic.

### XMX experiment on routed IQ3_S weights

We compared direct IQ decoding with an isolated XMX projection using the
first eight experts in `blk.7.ffn_gate_exps.weight`. The projection has
2,048 inputs and 4,096 outputs. The XMX prototype expanded and transposed
the weights before timing. Each repetition reused the same weights and
input. These are warm kernel timings, excluding conversion, upload and
routing. They favor the expanded layout compared with real decoding.

For one vector, FP16 1×16×16 tiles with FP32 accumulation took 20.5–31.2 µs
in two sweeps. Against a double-precision dot product with the original
decoded weights, 1,775 of 4,096 outputs exceeded the projection checker's
tolerance. Splitting both operands into a leading FP16 value and an FP16
residual and accumulating all four products reduced maximum absolute error
from 0.0006925 to 0.00000164. It took 145.6–146.2 µs, versus about 31 µs
for direct packed IQ3_S. The two FP16 weight planes also require 32 MiB
for this slice alone, compared with 3.44 MiB in GGUF. Four-row tiles with
duplicate inputs still took 147–148 µs with residuals. We retained the
packed expert path and kept XMX for grouped attention.

### Q4_K, Q5_K, IQ4_XS and wide floating-point projections

Q4_K and Q5_K now load the 12-byte scale and minimum field as three words.
IQ4_XS uses a 16-entry table. An isolated comparison across the tested
dense shapes produced byte-identical projections. The next change splits
wide F32 and BF16 projections over 256 work-items per row, including the
router and recurrent controls. Unrolling the original 32-lane loop alone
and fusing the shared expert's scalar gate with its activation did not
produce consistent gains. The preset and the GGUF shards are unchanged.

| Input / output | 5f43fc14 | New Q4_K, Q5_K and IQ4_XS | Also split F32 and BF16 | Final prompt |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 39.121 tok/s | 39.891 tok/s | 41.694 tok/s | 870.50 ms |
| 256 / 48 | 38.298 tok/s | 39.554 tok/s | 41.325 tok/s | 5444.55 ms |
| 62 / 512 | 38.208 tok/s | 39.383 tok/s | 41.360 tok/s | 1311.07 ms |

With the resident preset and XMX, the three warm long runs measured
41.424, 41.360 and 41.303 tok/s. That median is 94.3% above the 21.284
tok/s fresh baseline. Peak sampled VRAM was 13.43 GiB. Each of the twelve
requests matched the archived IDs, including the three warm-ups.
The wider reduction changes the order of addition. In the 32-step
full-logit comparison against 6bb94f81 the maximum absolute difference
was 0.000377, RMS was 0.0000284, and all argmax IDs agreed.

Three additional prompts requested a Python queue, a comparison of
photosynthesis and respiration, and a Madrid walking itinerary. All
384 greedy IDs matched the original executable. The SYCL CPU suite
passed 3/3 tests and the B50 suite passed 4/4 including XMX. Both 2,049
column F32 and BF16 cases exercise a partial final stride.

A separate 512-token check on the installed executable measured 41.336
tok/s and reproduced all IDs, with 5,580 XMX attention dispatches.
During the 24 half-second samples with over 14,000,000 KiB resident, the
card averaged 69.98 W from its energy counter. Package and VRAM temperatures
peaked at 64 °C and 62 °C. Both upstream ports reported 32 GT/s ×8. The
driver reported `pl2` in 23 samples, with no thermal or PROCHOT flags.
The board retained its 70 W limit.

In the final event profile, the two Q8_0 stream mixer projections cost
3.22 ms per step, IQ3_S experts 2.39 ms and the Q6_K vocabulary projection
2.16 ms. These measurements identify remaining work. Power limiting during
this run does not establish a maximum token rate for the hardware.

As a final compiler control, we rebuilt the unmodified 6bb94f81 sources
with the same icpx 2026.2.1 Release settings as dba1d5eb. The 512-token
warm runs measured 21.303, 21.266 and 21.240 tok/s. All IDs matched.
The gain with a common compiler was 94.5% (21.266 to 41.360 tok/s).

### Resident prefill and sparse XMX on the B50

We compared 50e81a95 against a saved copy of the installed 6a2a35a7
executable on the same B50, with icpx 2026.2.1, the original split
IQ3_XXS GGUF, 13,824 MiB of cache, preloaded experts, XMX, greedy decoding
and thinking disabled. The board stayed at its factory 70 W setting.
Measurements and experimental programs are in
`benchmarks/b50-context-6a2a35a7/` on the Intel host. The original
executables and source snapshot are also there.

For the 2,048-token preset the table reports medians of three timed
requests after one warm-up. Decode excludes the first generated token.
Prompt time includes predicting that token. The 41-token control comes
from the preceding measurement series. The other controls were rerun.

| Input / output | Control prompt | New prompt | Control decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 870.50 ms | 502.21 ms | 41.694 tok/s | 41.721 tok/s |
| 256 / 48 | 5,419.89 ms | 2,586.61 ms | 41.477 tok/s | 41.799 tok/s |
| 62 / 512 | 1,324.53 ms | 679.61 ms | 41.082 tok/s | 41.311 tok/s |

All archived IDs matched, including the warm-ups. The 512-token runs
measured 41.448, 41.311 and 41.263 tok/s. The small decode difference is
within the variation between runs. Prefill throughput for 256 tokens
improved from 47.23 to 98.97 tok/s. The three additional 128-token
prompts also reproduced the control IDs.

The first version batched just mixers and recurrent projections and
took 3.286 s for 256 tokens. Batching the router, shared experts and
routed projections brought this to 2.938 s. Batching attention and
indexer projections brought it to 2.600 s. Keeping the small routing
arguments for single-token decode recovered the throughput lost when
passing 64 expert indices per token. In a separate batch-size sweep,
four, eight and sixteen inputs took 2.875, 2.582 and 2.581 s respectively.
That sweep used an experimental recurrent kernel retaining a whole row
in registers across tokens. We kept eight inputs and the existing
ordered delta updates, which gave essentially the same prompt time.

On this model, pools contain four keys and the budget is 512 pools.
Sparse selection starts at position 2,052 counting from one. In a
single-pass comparison with 2,048 input tokens and 48 outputs, decode
measured 28.43 tok/s in the control, 29.18 with tiled indexer scores
and 37.69 with sparse XMX as well. Splitting the value product across
more subgroups gave no clear gain. Sharing keys across four queries
improved the score kernel without requiring a second reduction.

The short 20-input, 32-output check reproduced all 7,946,240 FP32 logits
bit for bit. On the padded 2,048-token prompt, 48 full vocabulary
projections had maximum absolute error 0.001639 and RMS error 0.0000442
against the control. All argmax IDs agreed. XMX dispatched 20,800
times in this test. The sparse matrix path changes the summation order
and rounds the probability residual to FP16, so other prompts can differ.
The SYCL CPU tests passed 3/3, GPU tests passed 4/4 including XMX, and
the four standalone FP16 and INT8 matrix tests passed.

#### Longer inputs

We changed the context limit only for these measurements. The benchmark
prepends the same tokenized Spanish sentence used for the 256-token
test. It checks that no prefix was reused. The controls through 4,096
tokens are individual requests after a 41-token warm-up in an 8,192
token window. We discarded an overlapping 4,096-token timing and repeated
the control with exclusive GPU access. All subsequent B50 jobs used a
common lock. The candidate results below use one, two and three requests
respectively and give the median for repeated runs. Every request
reproduced the 48 control IDs at its input length.

| Input | Control prompt | New prompt | New prefill | Control decode | New decode |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 21.882 s | 10.246 s | 99.94 tok/s | 39.73 tok/s | 40.12 tok/s |
| 2,048 | 44.555 s | 20.701 s | 98.93 tok/s | 28.43 tok/s | 39.04 tok/s |
| 4,096 | 114.173 s | 42.989 s | 95.28 tok/s | 27.04 tok/s | 38.76 tok/s |

The three 4,096-token requests took 42.989, 42.997 and 42.969 s and
decoded at 38.802, 38.713 and 38.762 tok/s. The engine reported 521
weight-cache misses and 1,907,236,864 staged bytes across the complete
candidate series. These figures matched the control after the sparse
indexer projections entered the cache.

For independent repetitions with a full-length warm-up, run the following
from the repository root in the SYCL environment. The extra space in the
last window accommodates the output and leaves the preset unchanged.

```sh
.venv/bin/python -m tools.sycl_decode_bench --max-context 8192 --pad-to 2048
.venv/bin/python -m tools.sycl_decode_bench --max-context 8192 --pad-to 4096
.venv/bin/python -m tools.sycl_decode_bench --max-context 8448 --pad-to 8192 --runs 1
```

At 8,192 input tokens the warm-up took 88.227 s and decoded at 38.428
tok/s. The timed request took 88.153 s (92.93 input tok/s) and decoded
at 38.394 tok/s. These requests matched each other on all 48 output IDs.
There is no previous-binary control at this length. Peak sampled process
residency was 13.80 GiB. These padded inputs measure throughput and cache
growth. They do not measure long-range retrieval quality.

On the installed binary with XMX disabled, a full 2,048-token warm-up
followed by one timed request took 24.136 s for the timed prompt and
decoded at 30.525 tok/s. Both reproduced the control IDs. The resident
preset keeps XMX enabled.

#### Installed executable and remaining limits

An independent 512-token generation on the installed executable reproduced
all 512 archived IDs at 41.322 tok/s and dispatched 5,580 XMX calls.
The 25 samples with over 14,000,000 KiB resident showed a peak of
13.46 GiB, mean board power of 70.07 W from the energy counter and
peak package and memory temperatures of 67 °C and 68 °C. Both upstream
ports reported 32 GT/s ×8. The driver reported PL2 in 24 samples and
no thermal or PROCHOT events. No power settings were changed.

An isolated SYCL read test streamed through 512 MiB of device memory,
summing 16-byte vectors into one result per work-item. With 262,144
work-items the median input rate across 40 profiled kernels was
244.83 GB/s. The 1,886,265,344 bytes of cached matrices and 378,404,864
bytes of selected expert slices per short decode step correspond to
about 93.6 GB/s of logical weights at 41.311 tok/s. This estimate
excludes KV, recurrent state, activations and other traffic. Caching
can also change the number of bytes read from VRAM. Weight decoding,
data reuse and kernel launches still warrant investigation. The absolute
token-rate ceiling remains unknown.

We also tested a Q8_0 layout grouping eight signed bytes per lane with
a separate FP16 scale plane. Cycling through 16 matrices reduced the
8,192 × 260 mixer projection from 22.24 to 19.18 µs and the 256 × 8,192
projection from 18.01 to 17.19 µs. Repeating a single matrix slowed both
projections. A full-engine prototype kept a second layout for decode,
using about 343 MiB of additional device storage. The 41-token and
512-output cases measured 41.699 and 41.359 tok/s with matching IDs.
The maximum absolute difference in the short logit dump was 0.000376.
The sustained difference of 0.048 tok/s was smaller than the spread of
the original runs. We discarded the extra layout.

### B50 prefill in a 32,768-position window

We compared the installed executable at `275aa68d` with the same two
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards, 13,824 MiB of cache, preloaded
experts, greedy decoding, thinking disabled and XMX enabled. The B50
ran at factory settings with oneAPI 2026.2.1 and Level Zero. The Intel
workspace contains the control binaries, scripts, logs, prototypes and
token IDs in `benchmarks/b50-32k-275aa68d/`. All GPU jobs used one lock.

#### Profile and experiments

On the control, host timings around the synchronous stages of a
3,072-token request gave the following breakdown after sparse selection
started. The sample covers three 256-token intervals ending at
positions 2,305, 2,561 and 2,817. These times
include host work, submissions and waits.

| Stage | ms/input token | Share |
| --- | ---: | ---: |
| MoE | 4.938 | 45.7% |
| Attention | 2.128 | 19.7% |
| Recurrent blocks | 2.092 | 19.3% |
| Stream mixers | 1.395 | 12.9% |
| Residuals and PLE | 0.261 | 2.4% |

In a prompt chunk of eight tokens the 64 routes visited roughly 30
different experts per layer. Single warm requests with a common prompt
show the effect of reusing the packed weight codes. The last row also
includes faster pool ranking above 2,051 positions.

| Prefill variant | 1,024 tokens | 3,072 tokens |
| --- | ---: | ---: |
| Batched XMX value product | 10.220 s | 31.445 s |
| Also using XMX for Q × K | 10.151 s | 31.476 s |
| Reuse IQ weights across pairs | 8.962 s | 27.898 s |
| Reuse IQ weights across up to four routes | 8.552 s | 26.644 s |

All these runs matched the 48 reference IDs per length. Gathering K
and splitting Q into FP16 and residual planes gave no consistent benefit.
We kept FP32 scores and XMX for the value product. On a 2,048-token
prompt with 48 outputs, 20,800 logical XMX operations took 4,340 launches.
The short and sparse checks against the control produced byte-identical
dumps of 32 and 48 full FP32 vocabulary projections respectively
(19,865,600 logits total).

We also tried XMX INT8 8×16×32 products with three signed residual
planes for eight synthetic inputs and the original Q8_0 blocks. Timings
are medians of nine batches of 40 kernels after three warm-ups. These
optimistic numbers exclude transposition and input packing.

| Layer 0 matrix | Packed FP32 accumulation | INT8 XMX + FP32 scales |
| --- | ---: | ---: |
| hc_attn_down_inject | 37.85 µs | 69.18 µs |
| hc_attn_up | 26.98 µs | 4.95 µs |
| ffn_gate_shexp | 13.79 µs | 18.07 µs |

With only one plane all three matrices exceeded the projection tolerance
of `1e-4 × (1 + abs(reference))`. With two planes the first two matrices
still had 45 and 17 failures. Three planes passed for these test inputs.

An engine prototype applied INT8 XMX only to the 256-input, 8,192-output
Q8_0 mixer projections. It transposed the original blocks on the GPU
and formed four residual planes with a power-of-two scale per batch.
Two warm 1,024-token requests took 8.424 and 8.454 s. The greedy IDs
matched, but the maximum absolute logit difference reached 0.670 on the
2,048-token check (RMS 0.0231). We discarded this variant.

#### Host indexer

For 8,192 pools of 128 channels and four index heads, the AVX-512F scoring
kernel took 49.87 µs per query and layer versus 194.59 µs for the
portable tiled loop. The first prototype contracted multiply and add
and changed a few scores. Explicit FP32 rounding of the product restored
agreement. The portable selector packs nonnegative scores and reversed
pool IDs into 64-bit ranks. On AVX-512F hosts the large-pool path instead
partitions scores in groups of 16, finds the threshold for the requested
rank, and takes the earliest ties while scanning in causal order.
At 8,192 pools and a budget of 512, selection took 7.15 µs versus
33.99 µs for the portable ranking code. The resulting indices matched
in 10,000 randomized trials. The checker also covers sorted, reversed,
all-equal, tied and partial-vector inputs.

#### Retuning the chunk size after IQ reuse

With eight-token chunks and up to four slots per expert group, a warm
16,384-token input took 151.860 s. At 32,721 tokens it took 311.013 s.
The corresponding decode speeds were 38.20 and 37.91 tok/s. All 48 IDs
at each length agreed with the control. This run issued 65,640 XMX
value-product kernels for 492,420 layer/token pairs including warm-up
and decode. The original executable issued 492,420 kernels.

Reusing expert weights changed the best chunk size. For 16 inputs and
eight routes per input, a single 64-bit word holds an eight-bit expert ID
and eight seven-bit slot indices. Slot zero is always first when present,
so subsequent zeros indicate unused slots. A subgroup evaluates one,
two, four or eight columns depending on the number of valid slots.
The following results include the 4- and 8-token tail kernels.

| Layout for 16 inputs | 1,024 tokens | 3,072 tokens |
| --- | ---: | ---: |
| Separate ID and slot arrays, four slots | 8.999 s | 28.170 s |
| Separate ID and slot arrays, eight slots | 10.327 s | 32.121 s |
| Packed word, four slots | 7.602 s | 23.806 s |
| Packed word, eight slots | 7.512 s | 23.549 s |

A second sweep reversed the order of the packed variants. Three warm
1,024-token requests took 7.519, 7.541 and 7.534 s with eight slots,
versus 7.590, 7.602 and 7.605 s with four. All output IDs agreed.
We also tried 32 inputs with four slots in separate arrays and 32
accumulators per dense row. Two 256-token requests took 6.757 and
6.747 s, versus 2.416 and 2.421 s with 16 inputs and the same layout.
We stopped the slower experiment before completing the longer cases.

The first use of new SYCL kernels can include device compilation.
In the initial sweep the first 41-token prompt took 3.355 s with the
packed eight-slot build. The warm-up of the repeat sweep took 0.558 s.
The throughput measurements below exclude process startup and warm-up.

#### Reproducing the measurements

For the long-window comparison we started each engine once, warmed it
with a 41-token prompt and then ran one 16,384-token request followed
by one 32,721-token request. Each used the same padding sentence as
`tools.sycl_decode_bench`. The engine reported zero reused tokens.
The last prompt plus 47 decode steps fills the 32,768 positions.
These tests measure throughput, memory growth and output agreement.
They do not measure long-range retrieval.

To repeat each input length with a full-length warm-up and a separate
timed request, run the following in the oneAPI shell. The regular
benchmark uses the median prompt time to report prefill throughput and
excludes the first generated token from the decode rate.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1
for n in 16384 32721; do
  .venv/bin/python -m tools.sycl_decode_bench \
    --config docs/qwen4/sycl-b50-32k.json --pad-to "$n" --tokens 48 --runs 1
done
```

#### Long-window results on `f23bc7e3`

| Input | Previous prefill | New prefill | Change | Previous time | New time | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 91.43 tok/s | 122.44 tok/s | +33.9% | 179.191 s | 133.816 s | 37.32 tok/s | 38.31 tok/s |
| 32,721 | 87.13 tok/s | 119.03 tok/s | +36.6% | 375.533 s | 274.904 s | 35.96 tok/s | 38.19 tok/s |

All 48 greedy IDs at each length matched `275aa68d`. The two requests
and warm-up used 34,970 XMX value-product launches for 492,420 logical
operations, a 92.9% reduction in launches. Both runs reported 521
weight-cache misses and 1,907,236,864 staged bytes. We sampled process
residency on Intel PCI function `0000:07:00.0` every two seconds.
It peaked at 14.11 GiB for the control and 14.27 GiB for the new build.
The expert allocation stayed at 12,108,955,648 bytes. The sample interval
can miss short peaks.

The final build also matched the control byte for byte in the two full
logit comparisons. Its 2,048-input, 48-output run used 3,050 launches
for 20,800 logical XMX operations. The CPU suite passed 3/3 tests and
the B50 suite passed 4/4 including XMX. All four standalone FP16 and
INT8 matrix checks passed. The GPU tests cover the smaller tail kernels,
nonconsecutive routes with shared and separate inputs, and a 20-position
sparse budget with eight query heads per KV head.

For a less repetitive input we tokenized the first 2,048 tokens of
`docs/INTEL.md` at `275aa68d`, decoded that excerpt and appended
“Resume las limitaciones técnicas en español. Incluye las cifras
significativas y sus unidades.” The rendered prompt was 2,089 tokens.
Two requests after a short warm-up took 24.554 and 21.356 s on the
control, 18.560 and 18.447 s on the intermediate eight-token build,
and 20.035 and 16.305 s on the final build. All six responses agreed
on all 48 output IDs. The second full pass went from 97.82 to 128.12
input tok/s. Results depend on routing and input content.

#### XMX control on the same binary

The 1,024-token figures are medians of three timed requests. The
3,072-token case is a single warm request per setting. Both used the
32K window. All requests produced the same 48 IDs with and without XMX.

| Input | Prefill without XMX | Prefill with XMX | Decode without XMX | Decode with XMX |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | 131.79 tok/s | 135.92 tok/s | 35.66 tok/s | 40.63 tok/s |
| 3,072 | 121.73 tok/s | 130.45 tok/s | 29.56 tok/s | 39.06 tok/s |

The marginal gain from the matrix path is smaller than the total change
from the older build, which already used XMX. The preset retains XMX for
attention and the original packed GGUF weights for all projections.

#### Warm resident comparison and installation

A fresh run of the previous binary followed the candidate measurements.
Each case used the original 2,048-position preset, a full warm-up and
three timed requests. The figures below are medians. All archived IDs
matched, including the 512-token sequence and the three independent
128-token prompts. For 512 outputs the control measured 41.234, 41.275
and 41.219 tok/s, and the candidate 41.325, 41.718 and 41.644 tok/s.

| Input / output | Previous prompt | New prompt | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 506.35 ms | 384.83 ms | 41.650 tok/s | 41.587 tok/s |
| 256 / 48 | 2,632.74 ms | 1,937.60 ms | 41.178 tok/s | 41.458 tok/s |
| 62 / 512 | 681.79 ms | 506.96 ms | 41.234 tok/s | 41.644 tok/s |

The previous installation used the tested binaries from `pack8-build/`.
The engine SHA-256 is
`5d65ae0fc12c12e0da5ab34cbdd4013f710e29ca38ba8cb07b5cd357229fd642`.
The original engine and checker remain in `benchmarks/b50-32k-275aa68d/`.
The previous engine SHA-256 is
`d8b9c44b84ddb3748e857be1814955c5678061ca4a80b36c974a3692dc9752be`.

An independent post-install run reproduced 512/512 IDs at 41.247 tok/s.
The 25 samples with over 14,000,000 KiB resident showed a mean board
power of 70.00 W, peak package and memory temperatures of 67 °C and
66 °C, 32 GT/s ×8 links, PL2 in all samples and no thermal or PROCHOT
events. No power limits were changed. The 32K preset also reproduced
the 48 archived IDs on a 256-token prompt at 131.82 input tok/s after
a full warm-up. These rates are measured operating points. Neither
the power-limit indication nor the batch sweep establishes an absolute
throughput ceiling for the B50.

### B50 recurrent and MoE prefill

These measurements use the same two-part Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
model, 13,824 MiB cache, resident experts, greedy sampling, thinking off
and XMX attention as the preceding 32K runs. The control is the engine
installed at `2fc72ee0`. The binaries, scripts, logs, token IDs and
experimental builds are in `benchmarks/b50-moe-2fc72ee0/` on the Intel
server. The two presets are unchanged.

#### Recurrent updates

The old loop submitted the convolution, delta update and normalization
for each token. The new path submits four kernels per chunk. Convolution
reads the previous ring and the raw inputs in parallel. A separate copy
saves the last four samples after all reads finish. Chunk lengths are
multiples of four, so the ring cursor stays in place. Each subgroup of
32 lanes keeps one 128-element FP32 delta row in registers across the
chunk, updating it sequentially. The final normalization and gate run
across the whole chunk.

In a 16-token microbenchmark with 32 value heads and 16 key heads,
the median time fell from 192.29 to 49.68 µs. This excludes the input
and output projections. Interleaving tap selection with accumulation
changed rounding on the B50. We kept the four samples in registers
before applying the original dot product. The device test primes the
ring, processes 64, 32, 16, eight and four tokens and resumes decode.

#### Expert projection sweep

The router still chooses and scales experts separately for each input.
Each IQ kernel evaluates exactly one to eight active columns, including
odd counts. Power-of-two fanouts use shifts to recover token indices.
A group can reference any of 512 route slots. Its 16-bit indices and
the FP32 mixture weights live in device memory. The generic multi-token
path passes up to 128 IDs per submission. Passing all arguments by value
exceeded the B50's 2,048-byte kernel argument limit at 64 inputs.
The single-token path still passes its small arrays by value.

Dense projections cover independent tiles of at most 16 inputs. The
first sparse query projection now stages its matrix on a cache miss
before submission. Previously a cold query could force an entire
64-token chunk through the single-token attention path. The 66-token
XMX test with a 20-position sparse budget caught this regression.

Screening used a short warm-up, no prefix reuse and 48 greedy outputs.
At 1,024 inputs the 16-token implementation reached 143.33 tok/s with
batched recurrence alone. A shared table for expert groups reached
145.98 tok/s, using shifts reached 150.65 and specializing odd counts
reached 153.99. Transposing the activations fell to 129.16 tok/s.
We also rejected vector loads, a fused gate/up experiment and a different
dense tile order. These screening points are individual measurements or
two-request averages, not independent speedups to add together.

| Maximum prompt chunk | 1,024 inputs (tok/s) | 3,072 inputs (tok/s) |
| ---: | ---: | ---: |
| 16, original engine | 138.76 | 132.56 |
| 16, new recurrent and expert code | 154.09 | 146.88 |
| 32 | 167.80 | 159.68 |
| 64 | 177.18 | 167.78 |
| 128 | 177.22 | 167.51 |
| 256 | 172.90 | 160.94 |
| 512 | 171.57 | 153.87 |

The two 16-token rows use medians of three requests at 1,024 inputs.
The 256 and 512 rows average two requests at that length and cap the
attention scratch batch at 32. The remaining cells are single requests.
Repeating the 64 and 128 tests gave 175.82 and 177.35 tok/s at 1,024
inputs and 166.71 and 167.34 at 3,072. We chose 64 for its smaller
temporary buffers and shorter intervals between cancellation checks.

#### End-to-end results on `445ddd67`

All requests used a 32,768-position window with no prefix reuse. The
first two rows are medians of three timed requests. The other rows use
one warm request per length. The 16K and 32K controls come from the
archived `pack8Long` measurements above. The shorter controls were
rerun from the saved binary. The synthetic prompt includes the same
rainbow question and padding used by the benchmark.

| Input | Previous tok/s | New tok/s | Change | Previous time | New time | New decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 135.22 | 165.70 | +22.5% | 1.893 s | 1.545 s | 41.64 |
| 1,024 | 138.76 | 176.89 | +27.5% | 7.380 s | 5.789 s | 40.95 |
| 3,072 | 132.56 | 168.51 | +27.1% | 23.174 s | 18.231 s | 39.39 |
| 16,384 | 122.44 | 154.79 | +26.4% | 133.816 s | 105.845 s | 37.94 |
| 32,721 | 119.03 | 150.38 | +26.3% | 274.904 s | 217.591 s | 38.21 |

Each request matched all 48 output IDs. At 32,721 inputs the 47
subsequent decode steps fill the window. Across the two long requests
and their shared warm-up, the number of XMX launches fell from 34,970 to
11,830 for the same 492,420 logical operations. The B50 process peaked
at 14.32 GiB resident in two-second samples, up from 14.27 GiB.
Cache misses stayed at 521 with 1,907,236,864 bytes staged.

We sampled the Intel card once per second during the long requests.
The monitor started partway through the 16K request. Dropping the first
and last two samples of each interval left 92 and 215 samples. Both
intervals averaged 70.00 W with a median frequency of 2,050 MHz. All
307 samples indicated PL2. None indicated thermal throttling or PROCHOT.
Peak package and VRAM temperatures were 69 and 66 °C. These measurements
describe the tested workload at factory power. The chunk sweep cannot
establish an absolute hardware ceiling.

Byte comparisons of the complete FP32 logits passed for 20 inputs and
32 outputs and for 2,048 inputs and 48 outputs, covering 19,865,600
finite scores. The latter used 2,110 XMX launches for 20,800 logical
operations. The CPU suite passed 3/3 tests, the B50 passed 4/4 including
XMX, and both shapes of the standalone FP16 and INT8 checks passed.
The IQ routing tests compare all 512 slots against generic projections.

#### Time per input token

We instrumented the host around the layer stages in separate profiling
builds. These are elapsed times including queue waits, copies and host
work. They average three consecutive 256-token intervals ending at
positions 2,305, 2,561 and 2,817 of a 3,072-token request. Each entry
sums the corresponding work across all layers.

| Stage | Control (ms) | Optimized, 16 inputs (ms) | Optimized, 64 inputs (ms) |
| --- | ---: | ---: | ---: |
| Embedding and remaining work | 0.260 | 0.259 | 0.259 |
| Mixers | 1.231 | 1.243 | 1.071 |
| Recurrent blocks | 1.864 | 1.522 | 1.506 |
| Attention | 1.570 | 1.601 | 1.535 |
| MoE | 3.192 | 2.670 | 2.062 |

The recurrent stage spent 19.2% less time per token and MoE spent
35.4% less. MoE remains the largest measured stage. Launching a
separate kernel per group size reached 173.27 tok/s at 1,024 inputs
and 165.79 at 3,072. At 1,024 inputs a cap of four routes per group
averaged 169.63 tok/s and a cap of 16 averaged 162.99. We retained one
grouped submission per projection with at most eight routes per group.

A second paired test after the long runs gave 136.11 and 175.60 input
tok/s at 1,024 tokens (three-run medians), then 130.50 and 167.83 at
3,072 tokens (single requests). Decode measured 40.72 and 40.60 tok/s
at 1,024 and 39.09 on both builds at 3,072. All 48 IDs matched again.

#### Text and sustained decode

Using the same 2,089-token technical excerpt described above, the saved
engine took 20.803 and 16.543 s. The new build took 13.889 and 12.578 s.
The second passes reached 126.28 and 166.08 tok/s. All four replies had
identical 48-token sequences.

With the original 2,048-position preset, the following medians use a
full warm-up followed by three timed requests. The two binaries matched
the archived IDs for each input and all three additional 128-output
prompts. The 512-output decode rates were 41.225, 41.188 and 41.276
tok/s on the saved engine and 41.204, 41.163 and 41.177 on the new one.

| Input / output | Previous prefill | New prefill | Previous decode | New decode |
| --- | ---: | ---: | ---: | ---: |
| 41 / 48 | 381.96 ms | 346.76 ms | 41.678 tok/s | 41.287 tok/s |
| 256 / 48 | 1,915.89 ms | 1,569.43 ms | 41.808 tok/s | 41.311 tok/s |
| 62 / 512 | 507.46 ms | 451.13 ms | 41.225 tok/s | 41.177 tok/s |

For a second long-context check, we padded the 62-token list request
to 16,384 inputs in the 32K preset. Each binary first processed the
unpadded prompt with 48 outputs. Both then produced the same 512 IDs
on the padded input with no prefix reuse. The control took 134.666 s
for prefill (121.66 tok/s) and decoded at 35.81 tok/s. The candidate
took 105.839 s (154.80 tok/s) and decoded at 38.57 tok/s. This is one
paired run. The shorter repeated tests do not show a consistent decode
speedup.

#### Installation

The Intel workspace uses the engine and checker from `stage64-build/`.
The engine SHA-256 is
`2b551796f21fd9746b0fb5be0f88483aba66a67902613dcad47249227a3bde5e`.
The previous executables and original sources remain under
`benchmarks/b50-moe-2fc72ee0/`. The installed engine reproduced all
512 archived IDs on the 2K preset at 39.81 tok/s in a separate run.
The 26 high-residency samples averaged 69.99 W with no thermal or
PROCHOT events. The 32K preset reproduced all 48 IDs after a full
256-token warm-up at 163.34 input tok/s and 41.43 decode tok/s.

### B50 prefill with four-row expert projections

We kept the two original Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards, 13,824 MiB
cache, resident experts, greedy decoding, thinking disabled and XMX
attention. The control is the engine at `08ff9130`. The control binaries,
profiling builds, XMX prototype and request logs are in
`benchmarks/b50-moe-08ff9130/` on the Intel server. The B50 ran at the
factory power limit with oneAPI 2026.2.1 and Level Zero.

#### Routed experts

We profiled the SYCL events for the 15 full 64-token chunks of a
1,024-token prompt. Across 600 layer calls, 26,325 groups contained
eight routes each, covering 68.6% of the 307,200 route slots. IQ3_S
accounted for 57.3% of routed projection time. The profiling build
waits after each projection, so we measured throughput separately.
The same route histogram appeared in both runs. Summing the gate,
up and down kernel times across the 40 layers gave 1.534 ms per
input token on the control and 1.129 ms on the new build, a 26.4%
reduction. This excludes routing, the shared expert, uploads and
the final weighted sum.

Reusing an activation across four rows gives each lane up to 32 live
FP32 accumulators plus the decoded weights. With default register
allocation, an early four-row prototype fell to 75.81 input tok/s.
Requesting 256 general-purpose registers per hardware thread through
the Intel SYCL GRF property gave 211.28 tok/s with four rows and
202.63 with two in single warm screening runs including the new dense
and PLE projections. Automatic allocation gave 211.04 with four rows.

The four-row kernel runs on Battlemage G21 when the compiler provides
the GRF extension and the row count is divisible by four. Other even
heights use two rows. Odd heights use individual route slots. The
single-vector path still uses one row. The router order, per-lane
channel order and subgroup reduction are unchanged. The projection
checker covers all six routed IQ formats, including 512 slots, and
tests six-row and three-row IQ3_S experts.

For shared experts and other dense projections we reuse activations
across four Q8_0, BF16 or F32 rows where the output height allows it.
Wide projections with few rows keep their 256-lane reduction. PLE
constructs the n-gram hashes in order with a temporary token history,
then projects keys and values in two batches. Only the original causal
loop updates convolution history. If a matrix does not fit, the token
path resumes with the previous history intact. The mixer reuses two
host buffers across the layers of each chunk.

#### XMX INT8 experiment

The isolated test used 64 IQ3_S experts with eight synthetic vectors
each. Each timing is the median of nine groups of 40 submissions after
three warm-ups. The XMX kernels used 8×16×32 signed integer tiles,
applied each 32-channel scale in FP32 and decoded the grids in the
kernel. Timings exclude the rearrangement of packed codes and splitting
the inputs into signed residual planes. The control uses the original
one-row kernel on the same weights and inputs.

| IQ3_S projection | Packed FP32 | XMX 1 plane | XMX 2 planes | XMX 3 planes |
| --- | ---: | ---: | ---: | ---: |
| Layer 7 gate, 2,048 → 512 | 1,041.47 µs | 176.61 µs | 263.42 µs | 296.09 µs |
| Layer 0 down, 512 → 2,048 | 982.16 µs | 231.21 µs | 263.62 µs | 292.40 µs |

One plane failed the projection tolerance. Three planes reduced maximum
absolute differences to 2.51e-6 or less on these inputs. In a separate
end-to-end trial, we kept the original GGUF layout in VRAM, gathered
the actual route groups and formed four residual planes on device.
This reached 183.16 tok/s at 1,024 inputs versus 195.05 and 195.03 for
the corresponding two-row FP32 implementation. The 48 greedy IDs
matched at 2,048 inputs, but the maximum logit difference was 0.670
and RMS was 0.0232. We discarded this variant. XMX remains in attention.

#### End-to-end results on `899da8fd`

The 32K preset ran a 41-token warm-up followed by timed requests with
48 greedy outputs and zero prefix reuse. The synthetic prompts use the
same Spanish padding as `tools.sycl_decode_bench`. The control ran three
times at 1,024 and once at 3,072. The 256 and long-context controls are
the archived `stage64` runs above with the same executable hash. The
new build ran three times at 256, five at 1,024, twice at 3,072 and
once at each longer length. The table gives medians for repeated runs.

| Input tokens | Control tok/s | New tok/s | New prefill time | New decode tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 165.70 | 194.11 | 1.319 s | 41.62 |
| 1,024 | 179.71 | 213.13 | 4.805 s | 41.27 |
| 3,072 | 170.79 | 202.37 | 15.180 s | 39.36 |
| 16,384 | 154.79 | 183.71 | 89.182 s | 38.34 |
| 32,721 | 150.38 | 177.60 | 184.245 s | 38.28 |

All 48 IDs matched at each length. At 1,024 inputs the five rates
ranged from 212.97 to 213.35 tok/s. The two 3,072-token requests reached
202.79 and 201.95. At 32,721 inputs the 47 additional decode steps fill
the 32,768-position window. On these two long requests and the warm-up
the engine recorded 521 cache misses, 1,907,236,864 bytes staged and
11,830 XMX attention launches. Sampling every two seconds gave a peak
process residency of 14.25 GiB.

The 2,089-token technical excerpt used above reached 128.64 then
166.69 tok/s on the saved executable and 197.69 then 198.31 on the
new one. All four responses matched. The 200 tok/s result depends on
prompt content and length.

After dropping the first and last two seconds of each long request,
the 86 and 182 remaining one-second samples averaged 70.00 W on each
request. All reported PL2. None reported thermal throttling or PROCHOT.
Peak package and VRAM temperatures were 69 and 66 °C. These measurements
do not establish an absolute throughput limit.

#### Precision and sustained decode

The CPU suite passed 3/3 tests and the B50 passed 4/4 including XMX.
The standalone FP16 and INT8 checks passed both tile shapes. The
20-input / 32-output and 2,048-input / 48-output dumps matched the
reference byte for byte across 19,865,600 finite FP32 logits.

On the 2,048-position preset, the 62-token list request generated the
same 512 IDs in a warm-up and three timed runs. Decode reached 41.428,
41.342 and 41.322 tok/s. The previous median was 41.177 tok/s.

With the list request padded to 16,384 tokens, each run started with
an unpadded 48-output warm-up. The new engine, the saved control and
a repeat after installation all reproduced the 512 archived IDs.

| 16,384 inputs / 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| New build | 183.98 | 37.18 |
| Saved control | 155.00 | 38.50 |
| Same new build after installation | 183.71 | 38.68 |

Both new runs shortened prefill by more than 16 seconds. The first
decode slowdown did not repeat. These runs show no consistent change
in sustained decode.

#### Installed engine and XMX control

The installed engine has SHA-256
`7104d686d504c5b540ae511efd71f22e6f1837477f91adada8bb6dc11121e4f5`.
We retained the previous engine and checker in the benchmark directory.
After a full 1,024-token warm-up, two timed runs per setting of the
same installed executable gave the following medians. All 48 output
IDs matched with and without XMX attention.

| Attention | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| XMX disabled | 200.77 | 35.27 |
| XMX enabled | 209.82 | 40.71 |

To reproduce this comparison, run each command in the Intel environment
with the same two GGUF shards and no competing GPU workload.

```sh
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 1024 --runs 2
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 1024 --runs 2 --no-xmx
```

### Long-context prefill on the B50

The control is the saved `70e745aa` engine (SHA-256 starting with
`7104d686d504`). The hardware, IQ3_XXS shards, 13,824 MiB weight
cache, resident experts and XMX settings match the preceding tests.

#### Profiling and implementation

A separate instrumented control run reached 185.19 tok/s at 16,384
inputs. The time spent on host selection across ten attention layers
grew from 81 µs per input token around position 3,073 to 199 µs around
8,193 and 366 µs around 15,361. The device attention block, including
projections and transfers, rose from 605 µs just before sparse selection
to 1,166 µs just after it. In a separate event trace, copying selected
values alone took about 399 µs per token, compared with 267 µs for
query-key scores and 120 µs for the XMX value product.

Reading selected values directly into matrix B removed a 128 MiB
temporary for a 64-token batch. At position 3,073 the attention block
fell to 742 µs, then to 666 µs with eight heads sharing each key.
The direct load was slower for single-token decode, which retains the
compact buffer. With oneTBB, host selection at this point fell to
about 28 µs. The combined build also overlaps selection with GPU
projections and normalizes independent mixer inputs concurrently.
It preserves each dot product's reduction order and the two FP16
probability terms accumulated in FP32.

#### First comparison with 64-token chunks

At `9b0ec88e`, the 32K preset ran one 41-input warm-up, then two requests at each
length in the same process. Each generated 48 greedy tokens with
thinking off and zero prefix reuse. The input uses the same repeated
Spanish sentence and question as `tools.sycl_decode_bench`. The control
column uses the archived single run per length from the preceding
section. Medians use the two new timings.

| Inputs | Control tok/s | Run 1 tok/s | Run 2 tok/s | Median tok/s | Median prefill | Median decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 183.71 | 209.54 | 208.43 | 208.98 | 78.400 s | 38.35 |
| 32,721 | 177.60 | 207.13 | 207.09 | 207.11 | 157.989 s | 38.31 |

All four requests matched all 48 control IDs. The last prompt and 47
subsequent positions fill the 32,768-position window. Median prefill
throughput increased by 13.8% and 16.6%. Over the warm-up and four
requests the engine recorded 23,120 XMX attention launches, 521 cache
misses and 1,907,236,864 bytes staged. Sampling the process every two
seconds gave a peak of 14.13 GiB resident in VRAM.

Excluding the first and last two seconds of each request, the four
runs averaged 70.00 W each. All 461 one-second samples reported PL2.
None reported thermal throttling or PROCHOT. Package and VRAM
temperatures peaked at 69 and 66 °C. Power limits were unchanged.

For independent measurements with a full-length warm-up per command,
use the same preset and GGUF shards in a oneAPI shell.

```sh
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 16384 --tokens 48 --runs 2
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json --pad-to 32721 --tokens 48 --runs 2
```

#### Precision and cache state with 64-token chunks

The SYCL CPU tests passed 3/3. The B50 passed 4/4 with and without
oneTBB, including the 386-token test with eight heads per KV head, a
dense-to-sparse transition and a subsequent fully sparse chunk. The four
standalone FP16 and INT8 XMX checks passed.

Fresh processes dumped 32, 48 and 48 steps of 248,320 logits for
prompts of 20, 2,048 and 4,096 tokens. All 31,784,960 finite FP32
values matched the saved control byte for byte. The 4,096-token dump
also matched with oneTBB disabled.

Cache state matters on the 4,096-token prompt. With both the saved
control and the new build, the first server response matched the CLI
dump. On the second request the first change was at output token 30.
Comparing like for like, the two builds agreed on all 48 IDs for both
the first and second requests. With a warm weight cache, prefill rose
from 197.41 to 211.48 tok/s on this pair. No prompt prefix was reused.

The short list prompt reproduced the 512 reference IDs in three warm
runs, with median decode of 41.25 tok/s. Padding it to 16,384 inputs
gave 208.59 tok/s prefill and 35.26 tok/s decode, again matching all
512 IDs. This run followed substantial host paging during the document
tests below.

#### File-backed embeddings and larger MoE batches

The synthetic prompt repeats a small set of n-grams. To exercise a
larger set, we tokenized the following files from `70e745aa`, joined
by two newlines in this order.

1. `docs/INTEL.md`
2. `docs/API.md`
3. `docs/BENCHMARK.md`
4. `docs/qwen4/README.md`

We decoded the first 16,343 or 32,680 document tokens, appended a
newline and the question “Resume las limitaciones técnicas en español.
Incluye las cifras significativas y sus unidades.” and rendered the user
message with thinking disabled. This gave 16,384 and 32,721 inputs
respectively. The first request in each process used just the question
and its leading newline (40 tokens).

On the first document pair, the 64-token build reached 120.38 and
182.20 tok/s. The saved control subsequently reached 143.13 and
161.56 tok/s. All IDs matched. These are measurements with different
file cache states. On the first 16K request the process read over 10 GB
from storage and the host experienced memory pressure. The n-gram
shard alone occupies about 20.27 GiB on a machine with 32 GiB of RAM.

On Linux we applied `MADV_RANDOM` to the embedding table mapping to
avoid reading neighboring pages on each scattered lookup. Independent
lookups run concurrently when oneTBB is available. The convolution
still advances the history in token order, including at EOS boundaries.
With 64-token chunks, the next pair of requests read 621 and 496 MiB
from storage and reached 187.39 and 191.25 tok/s. Repeating the pair
with zero physical reads gave 195.29 and 194.94 tok/s. File cache
warmth and reuse of a model's KV prefix are independent. Every request
in these comparisons processed every prompt token again.

With the direct XMX value loads, the B50 had room for larger chunks.
More tokens per chunk let the engine reuse a routed expert's weights
across more inputs. Groups still contain at most eight slots. A full
chunk can now contain 2,048 routes. On the first 4,055 document tokens
plus the same question and template, two warm requests per setting gave
the following prefill rates.

| Chunk size | Run 1 tok/s | Run 2 tok/s |
| ---: | ---: | ---: |
| 64 | 198.94 | 199.00 |
| 128 | 206.66 | 206.68 |
| 256 | 207.84 | 207.86 |

The second requests all generated the same 48 IDs. Parallelizing the
router with 128-token chunks gave 207.04 and 207.46 tok/s. We kept
the serial router and the 256-token chunk. This increases the interval
between cancellation checks to about 1.25 seconds at 205 tok/s.

#### Results with 256-token chunks

We ran each workload in a separate warm process with oneTBB enabled.
The sentence benchmark used the 41-token warm-up and length order
described above. The technical benchmark used a 40-token warm-up, then
alternated the two lengths twice. All four technical requests recorded
zero physical reads in the engine's Linux `/proc/PID/io` counters.
Medians divide input length by median prompt time.

| Input | Tokens | Run 1 tok/s | Run 2 tok/s | Median tok/s | Median prefill | Median decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Repeated sentence | 16,384 | 210.76 | 210.92 | 210.84 | 77.708 s | 38.35 |
| Repeated sentence | 32,721 | 209.92 | 210.06 | 209.99 | 155.820 s | 38.21 |
| Technical document | 16,384 | 205.86 | 205.05 | 205.45 | 79.745 s | 38.55 |
| Technical document | 32,721 | 204.58 | 204.46 | 204.52 | 159.990 s | 38.18 |

All eight requests processed the complete prompt without prefix reuse.
The 384 output IDs agreed with the corresponding saved control outputs.
On the repeated sentence the two median rates improved by 14.8% and
18.2% over `70e745aa`. Warm technical throughput improved by 5.2%
and 4.9% over the 64-token version with the same PLE changes. These
tests do not establish cold-storage performance, long-range retrieval
quality or an absolute hardware limit.

On the repeated sentence, the warm-up and four requests used 11,680
XMX attention launches, 521 cache misses and 1,907,236,864 bytes staged.
Peak sampled VRAM residency was 14.24 GiB. All 456 interior one-second
samples reported PL2, with no thermal or PROCHOT events. The four
requests averaged 70.00 W each. Package and VRAM temperatures peaked
at 69 and 66 °C.

#### Validation of `919efae9`

The 256-token build passed 3/3 SYCL CPU tests and 4/4 GPU tests.
The 450-token XMX test covers an EOS inside the first full chunk,
another at its end, a mixed dense/sparse chunk and a fully sparse
chunk. Its maximum absolute logit error against the miniature scalar
model was 0.000063. The standalone FP16 and INT8 checks passed both
tile sizes. All three full-model dumps again matched the saved
`70e745aa` control byte for byte across 31,784,960 FP32 logits.

The 16,384-input list prompt reached 212.24 tok/s prefill and 38.71
tok/s decode over 512 outputs. The corresponding saved control reached
183.71 and 38.68. On the 2,048-position preset, the 62-token list
prompt reached 41.328, 41.309 and 41.302 decode tok/s in three warm
512-output runs. Every list generation matched the 512 reference IDs.
The standard 41- and 256-token prompts also matched all 48 IDs each.

The separate build without oneTBB passed 4/4 GPU tests and matched
the 4,096-input FP32 dump exactly. The regular build reproduced both
the first and second 4,096-input server responses of the saved control
at 214.32 and 215.61 tok/s respectively. The cache-state difference
described above remains observable.

The validated engine SHA-256 is
`e13b30a68615d305fa0aa19b6901f3bed74d676096764e8e472ec593059471f1`.
The previous engine, checker and raw measurements are in
`benchmarks/b50-long-70e745aa/` in the Intel benchmark workspace.

### Cold document prefill and vectorized MoE on the B50

The control was a fresh build of `8d5a71fc` and the candidate was
`60f42017`. Both ran on the same 16 GiB Arc Pro B50 with oneAPI
2026.2.1, oneTBB, Level Zero, the 32K preset, 13,824 MiB of cache,
resident experts, XMX attention, greedy sampling and thinking off.
The GGUF shards and the stock 70 W setting were unchanged.

#### Profiling routed experts

We enabled SYCL queue event profiling in separate builds and summed
device kernel times for the three full 256-token chunks of the
1,024-token sentence benchmark. Each figure is the mean of two runs,
in microseconds per input token across the model. The extra event
waits make the profiling builds unsuitable for end-to-end timing.

| Grouped projection variant | Routed IQ | IQ3_S subset | Down subset |
| --- | ---: | ---: | ---: |
| Control | 1,063.21 | 630.02 | 473.06 |
| Vector loads only | 985.62 | 580.37 | 437.43 |
| Vector stores only | 989.19 | 588.43 | 424.17 |
| Both in the final kernel | 914.26 | 536.80 | 393.82 |

IQ3_S and down overlap. The combined change saved 149 µs per token
(14.0% of routed projection time). The inner loop visits the same
eight channels in the same order. Lane zero stores consecutive rows
of the same route together. The single-row kernel retains scalar
loads. Expert selection, mixture weights and quantization are unchanged.

Sorting groups by expert, transposing activations, grouping four
subgroups per work-group and unrolling the block loop did not produce
a repeatable gain. A specialized host top-eight insertion loop gave
217.55 and 217.30 tok/s against 217.36 and 217.58 for the original
router. We retained the original. With the first lookahead prototype,
512-token chunks reached 198.12 cold and 201.57 warm on a 4,096-input
technical document, below 203.25 and 208.37 for 256-token chunks.

#### Isolating file reads

We used the technical prompts described above, with the same files at
`70e745aa`, tokenizer, question and 48 greedy outputs. The first shard
was unchanged. The second was a private, byte-for-byte copy on the same
NVMe filesystem. Before opening a fresh engine for each pair, the
benchmark requested `POSIX_FADV_DONTNEED` on that private copy
only. We never cleared the system page cache. Each engine first
processed the 40-token question alone to warm the weights and kernels.
The first full document request is called cold here. The next request
repeated the whole input with no KV reuse. Timings exclude loading
the model and preparing the private file.

Linux `/proc/PID/io` read-byte deltas cover the whole request including
decode. They include other file reads by the engine. We used these
counters to check the cache state because the advice is best effort.
At 16,384 inputs the initial control took 83.404 s and read 610.09 MiB.
A repeat took 82.534 s and read 566.68 MiB. With the same 566.68 MiB
read, sharing the prompt task arena for lookahead took 81.235 s.
Using one background reader took 79.723 s. This leaves the arena
available to normalize mixer inputs and rank sparse keys.

The final implementation also prepares shorter tail chunks. One
full 256-token lookahead holds 2 MiB of FP32 embeddings at width
2,048. The convolution and token history still advance only in the
ordered model loop. Reset discards unused embeddings.

#### Reproducing the document workload

Run the following from the repository root with the B50 environment
active. This extracts the original corpus without changing the checkout.
Use `32680` in place of `16343` for 32,721 inputs. The 47 decode steps
after the first output fill the remaining positions of the 32K preset.

```bash
corpus=$(mktemp -d)
git archive 70e745aa docs/INTEL.md docs/API.md docs/BENCHMARK.md docs/qwen4/README.md | tar -C "$corpus" -xf -
.venv/bin/python -m tools.sycl_decode_bench \
    --config docs/qwen4/sycl-b50-32k.json \
    --document "$corpus/docs/INTEL.md" --document "$corpus/docs/API.md" \
    --document "$corpus/docs/BENCHMARK.md" --document "$corpus/docs/qwen4/README.md" \
    --document-tokens 16343 --tokens 48 --runs 1 \
    --prompt 'Resume las limitaciones técnicas en español. Incluye las cifras significativas y sus unidades.'
```

The benchmark prints the SHA-256 of the JSON input IDs, warms the
engine with the question alone and reports the first full request
separately. The median covers only the subsequent full requests. Each
must reproduce the first document response with zero reused inputs.
On Linux, `read_bytes` includes storage reads during generation.
The tool leaves the page cache alone, so the first request can already
be warm. To reproduce the isolated cold test, point a temporary preset
at a private model directory with a link to shard one and an independent
copy of shard two. After syncing the copy and closing any previous
engine, apply the file advice described above only to that copy before
each process launch.

| Inputs | SHA-256 of input IDs |
| ---: | --- |
| 16,384 | `9ba0ecbb1191b6d164e0ec61fb9674641382d56b870d0f68bcf6c76fb2da3063` |
| 32,721 | `0bec0b9231856e90cce1f0a0124f795ef10e3b7925af3c3591ce3ea74457f07c` |

#### Long document measurements

The candidate ran two independent pairs per length. Each pair used a
fresh process, a question-only warm-up, a first full request after file
advice and a second full request. The rates below use input tokens
divided by median prefill time. The read columns give both measurements
in MiB. Decode rates exclude the first output token.

| Input | Pass | Prefill A tok/s | Prefill B tok/s | Median tok/s | Median time | Reads A / B | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | Cold | 211.32 | 211.49 | 211.41 | 77.500 s | 566.68 / 566.68 | 36.92 |
| 16,384 | Repeat | 211.34 | 211.60 | 211.47 | 77.477 s | 0 / 0 | 38.97 |
| 32,721 | Cold | 210.77 | 210.69 | 210.73 | 155.273 s | 1,051.84 / 1,051.84 | 37.48 |
| 32,721 | Repeat | 209.35 | 210.74 | 210.04 | 155.785 s | 20.56 / 0 | 39.12 |

All 384 output IDs agreed with the saved technical references. The
first 32K repeat still incurred physical reads. Additional experimental
builds ran on the host during that request. In the other 32K pair the
repeat read zero bytes and prefill times differed by 31 ms. Lookahead
can hide most of the storage latency for known prompt tokens. It
cannot prepare the next generated token before sampling it.

Each process logged 521 weight cache misses and 1,907,236,864 bytes
staged, with the same number of bytes still cached at exit. Peak
sampled residency was 14.27 GiB. After dropping the first and last
two samples of each request, all 899 one-second samples showed PL2.
Each request averaged 70.00 W. Median frequency was 2,000 MHz and
peak package and VRAM temperatures were 69 and 66 °C. There were
no thermal or PROCHOT events. This describes the observed range at
stock power for this model and corpus. It does not establish a
hardware upper bound or measure model startup or retrieval quality.

The control also ran twice from cold per length. Its single second
pass per length read zero bytes.

| Inputs | Cold A tok/s | Cold B tok/s | Cold median tok/s | Repeat tok/s | Cold reads A / B MiB | Candidate cold speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 196.44 | 198.51 | 197.47 | 204.25 | 610.09 / 566.68 | +7.06% |
| 32,721 | 197.54 | 199.45 | 198.49 | 205.04 | 1,095.75 / 1,051.84 | +6.17% |

Comparing only the second cold control with the candidate median at
the same read volume, prefill fell from 82.534 to 77.500 seconds at
16K and from 164.056 to 155.273 seconds at 32K.

For an independent check with few distinct n-grams, the 1,024-input
repeated sentence ran three times after a 41-token warm-up. These
builds used normal queues without per-kernel profiling. All 48 output
IDs matched on every run.

| Build | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Median tok/s |
| --- | ---: | ---: | ---: | ---: |
| Control | 216.12 | 216.35 | 216.26 | 216.26 |
| PLE lookahead | 216.80 | 216.59 | 216.52 | 216.59 |
| PLE lookahead and vectorized MoE | 223.65 | 223.66 | 223.70 | 223.66 |

#### Validation of `60f42017`

The SYCL CPU suite passed 3/3 tests and the B50 passed 4/4 including
XMX. The 770-token miniature model now exercises three full 256-token
chunks with EOS boundaries. Maximum absolute logit error against the
scalar model was 0.000273. Both shapes of the standalone FP16 and
INT8 XMX checks passed. The full model matched all 31,784,960 finite
FP32 logits byte for byte on the 20/32, 2,048/48 and 4,096/48
input/output tests. As in the previous release, the 4,096-token
synthetic prompt can give different outputs on the first and second
server requests. We compared corresponding cache states.

On the 2,048-position preset, the standard 41- and 256-token prompts
reproduced the 48 reference IDs each. Decode medians were 41.59 and
41.45 tok/s. The 62-token list request matched the 512 reference IDs
and reached 41.36 tok/s across three warm runs.

With the list request padded to 16,384 tokens and the 32K preset,
each fresh engine first generated 48 tokens on the unpadded question.
All three long generations matched the 512 saved IDs.

| 16,384 inputs / 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Candidate first run | 219.52 | 37.17 |
| Fresh control | 211.32 | 39.00 |
| Candidate repeat | 217.86 | 39.18 |

Both prefill measurements beat the control. These observations show
no consistent decode gain.

### Four-row dense prefill on the B50

After the routed MoE changes, profiling still showed substantial
device time in the large dense matrices. Build `f59dcf87` adds a
Battlemage G21 path for Q4_K, Q5_K and IQ4_XS to `60f42017`. For
each 256-channel block a lane decodes eight weights per output row.
The four rows share one input load per channel and prompt token.
The kernel requests 256 registers per hardware thread, accumulates
32 FP32 sums per lane and stores four neighboring results together.
This preserves the channel sequence and subgroup reduction. It
requires no additional persistent copies of model weights. XMX
continues to accelerate attention.

With a 41-token warm-up and the 1,024-token repeated sentence, changing
the shape of the dense tile gave the following results. Each build
matched all 48 output IDs in both trials.

| Output rows × prompt tokens | Run 1 tok/s | Run 2 tok/s |
| --- | ---: | ---: |
| 2 × 16 | 257.28 | 258.09 |
| 4 × 16 | 80.76 | 80.45 |
| 8 × 4 | 203.05 | 203.28 |
| 4 × 8 | 259.52 | 259.67 |

An earlier set of three runs of the selected 4 × 8 kernel gave 251.76,
253.09 and 257.09 tok/s, compared with 223.66 median before tiling.
The small difference between 2 × 16 and 4 × 8 is within the observed
variation. Vectorizing only the stores of the shared expert and other
four-row Q8_0, BF16 and F32 projections gave 224.31 and 223.98 against
224.99 and 223.49 on the same baseline. We did not retain that change.

#### Precision and generation

The final projection checker exercises both 37-row fallback and 36-row
tiled Q4_K matrices, plus 36-row Q5_K and IQ4_XS matrices. It checks
prompt sizes from four through 256 against independent projections.
The CPU suite passed 3/3 tests and the GPU suite passed 4/4. The
standalone XMX FP16 and INT8 checks passed both shapes. The 770-token
XMX test had maximum absolute error 0.000273. All three full-model
logit dumps matched the saved reference byte for byte across 31,784,960
finite FP32 values.

The 41- and 256-token prompts matched all 48 output IDs each, with
median decode rates of 41.49 and 41.60 tok/s. The latter reached
228.68 tok/s prefill. The 62-token list request gave 41.46, 41.50 and
41.45 decode tok/s in three warm 512-output trials. With 16,384 inputs
and 512 outputs on the 32K preset the list request reached 253.20
tok/s prefill and 39.25 tok/s decode, compared with 211.32 and 39.00
on `8d5a71fc`. All 512 IDs agreed in every comparison.

The 4,096-input synthetic server test reproduced the control's first
and second responses exactly. Both builds changed at output token 30
between requests. The final build ran at 254.18 and 257.35 tok/s.
Separately, the document benchmark in `072d1d20` reproduced the
4,096-input technical workload and all 48 expected IDs on `60f42017`.
It reported 209,510,400 and zero bytes read on consecutive requests.

#### Cold technical documents with the final kernel

We repeated the [isolated file test](#isolating-file-reads) and
[document workload](#reproducing-the-document-workload) with the same
two inputs and fresh processes. Both copies of the 20.27 GiB n-gram
shard had SHA-256
`537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e`.
Each column below divides the input length by the median of two
first-pass prefill times. Speedup is relative to the original control.

| Input | `8d5a71fc` tok/s | `60f42017` tok/s | `f59dcf87` tok/s | Final time | Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 197.47 | 211.41 | 243.92 | 67.170 s | +23.52% |
| 32,721 | 198.49 | 210.73 | 242.43 | 134.973 s | +22.13% |

The cold 16K requests took 67.151 and 67.188 seconds. Each read
566.68 MiB. The cold 32K requests took 134.901 and 135.045 seconds.
Each read 1,051.84 MiB. Against the control runs with equal read
volumes this saved 15.36 and 29.08 seconds respectively.

All four repeat requests read zero bytes. Median repeat prefill was
243.82 tok/s at 16K and 242.32 at 32K. Median decode was 36.95 and
37.52 tok/s on the first requests, then 38.89 and 39.22 on repeats.
All eight requests processed the entire prompt and reproduced all
384 reference output IDs.

Each pair again recorded 521 misses and 1,907,236,864 bytes staged
and retained. Peak sampled residency was 14.27 GiB. All 775 interior
one-second samples indicated PL2. Mean power was 70.00 W for each
request. Median clock was 1,983 MHz and peak package and VRAM
temperatures were 69 and 66 °C, with no thermal or PROCHOT events.
This gives a measured range of 242–244 input tok/s for these technical
documents at stock power. Other kernels, inputs and model layouts may
give different results.

#### Projection time by format

The same [event profiling procedure](#profiling-routed-experts)
gave these mean device times in microseconds per input token.
Totals cover the profiled projection kernels only.

| Build | Routed IQ | Q4_K and Q5_K | IQ4_XS | Q8_0 | Other | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `8d5a71fc` | 1,063.21 | 1,168.81 | 472.28 | 679.39 | 242.09 | 3,625.79 |
| `60f42017` | 914.26 | 1,147.64 | 469.59 | 676.47 | 238.94 | 3,446.91 |
| `f59dcf87` | 922.23 | 638.79 | 368.20 | 682.87 | 241.27 | 2,853.36 |

Total projection time fell 21.3% relative to the original build.
Routed IQ remains the largest measured group. Reducing the time
spent reading the n-gram shard further would have little impact on
these runs because prefill already overlaps the reads with compute.

The validated engine SHA-256 is
`59c1165200c6ea1f181bdc5c8149b72a0ff1c4f590f01f3acac1d2c9b5db5490`.
The previous engine and checker, benchmark scripts, per-request IDs
and telemetry are in `benchmarks/b50-cold-8d5a71fc/` in the Intel
workspace. The private n-gram copy is temporary.

After installation, the standard 1,024-token padded benchmark with the
32K preset gave 260.89 tok/s prefill and 41.16 tok/s decode over
three warm repetitions. The warm-up and all three repetitions matched
the saved 48 output IDs.

### B50 MoE input reuse and shared expert tiles

We compared the installed `acb5d121` build with `1f05cc1d` using the
same [technical inputs](#reproducing-the-document-workload), 32K
preset and [isolated file procedure](#isolating-file-reads). This is
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with 13,824 MiB of cache, resident
experts, XMX attention, greedy sampling, thinking off and 48 outputs.
Each process starts with the 40-token question alone. Cold refers to
the first full document after advising away the private n-gram copy.
Prefill excludes engine startup and processes the whole document on
each request without KV reuse.

#### Activation transfers and routing

Commit `f7f2ba6e` keeps mixer outputs contiguous in token order with
the stream injection factors after the hidden vectors. This avoids
unpacking into one vector per token and packing the same data again
for the next projection. Host normalization writes into a reusable
SYCL host USM buffer on devices supporting it. The largest such
buffer here is 8 MiB for 256 tokens, four streams and 2,048 FP32
elements per stream.

The MoE router uploads the hidden vectors once. While the device
input stays in place, the host selects experts independently for
each token, writing IDs and scales into disjoint slots. Gate, up and
shared projections then use the same device input. This removes one
2 MiB upload per MoE layer per full chunk, or 80 MiB for 40 layers.
On the scalar fallback the layer state still advances in token order.
The parallel residual updates only run after a complete batch.

Commit `1f05cc1d` uses 4 × 16 Q8_0 tiles on Battlemage G21 with
large GRFs. The shared experts and other eligible Q8_0 projections
reuse each weight across twice as many prompt tokens. The wide
256-lane reductions retain their original tiles. Routed experts
still use their packed IQ formats and the same FP32 reduction order.

#### Screening experiments

The following measurements used the 1,024-token padded question
after the standard 41-token warm-up. All 48 output IDs matched the
reference on each run. The two-run variants were exploratory.

| Variant | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s |
| --- | ---: | ---: | ---: |
| Installed control | 258.22 | 258.26 | 258.95 |
| Fused routed gate, up and activation | 252.90 | 251.45 | |
| Width-specific 512 and 2,048 channel IQ kernels | 255.90 | 258.72 | |
| Larger Q8_0 tiles only on wide reductions | 256.94 | 257.53 | |
| Larger Q8_0 tiles only on four-row projections | 264.46 | 263.91 | |
| Packed mixer output and parallel residuals | 264.75 | 264.52 | |
| Transfer and routing changes in `f7f2ba6e` | 267.20 | 266.96 | 264.53 |
| Combined build `1f05cc1d` | 274.01 | 273.84 | 273.34 |

All 40 layers in this model use matching gate and up quantization
formats. A fused prototype evaluated two rows from each matrix per
subgroup and applied the activation before writing the intermediate
vector. Despite saving traffic it ran slower, so the two projections
remain separate. Holding the packed mixer, host USM and Q8_0 changes
fixed, a separate pair without the new routing and input reuse
reached 270.36 and 270.28 tok/s.

With separate [profiling builds](#profiling-routed-experts), the
Q8_0 matrices at the shared expert shapes (2,048 × 512 and
512 × 2,048) fell from a combined 149.24 to 108.61 µs per token.
This compares two runs each against the archived profile of the
installed build. Routed IQ kernel time was 938.63 µs per token,
compared with 922.23 before. Across all profiled projections the
totals were 2,867.43 and 2,853.36 respectively. These events exclude
activation transfers, host work and waits between projections.
The end-to-end gain includes the improved data path around MoE.

#### Long documents

Each length ran twice in independent processes. Each process
handled the question alone, then two full requests. Both cold 16K
requests read 566.68 MiB, and both cold 32K requests read 1,051.84
MiB. All repeats read zero bytes. The table uses length divided by
median prefill time and reports the median decode throughput for
the 47 steps after the first output.

| Inputs | Pass | A tok/s | B tok/s | Median tok/s | Median time | Decode tok/s |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 16,384 | Cold | 256.25 | 255.95 | 256.10 | 63.975 s | 36.64 |
| 16,384 | Repeat | 256.26 | 256.09 | 256.17 | 63.957 s | 39.09 |
| 32,721 | Cold | 255.16 | 255.19 | 255.18 | 128.230 s | 37.50 |
| 32,721 | Repeat | 255.13 | 255.23 | 255.18 | 128.228 s | 39.22 |

We reran the control from cold before and after the candidate trials
at each length. The control had the same physical read volumes as the
candidate. Some initial control measurements overlapped low-priority
prototype compilation on the CPU. The final control ran without
compilation. Both controls were slower than every candidate trial at
the same length.

| Inputs | Control A tok/s | Control B tok/s | Control median tok/s | Candidate cold tok/s | Speedup | Time saved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 244.40 | 243.03 | 243.71 | 256.10 | +5.08% | 3.25 s |
| 32,721 | 239.68 | 242.35 | 241.01 | 255.18 | +5.88% | 7.54 s |

All eight full requests exceeded 250 input tok/s and reproduced the
384 archived output IDs. An earlier screening run at 32,721 inputs
gave 255.77 tok/s with 1,057.19 MiB read. We excluded it from the
paired measurements.

Each pair recorded 521 cache misses and retained all 1,907,236,864
bytes staged. Peak sampled VRAM was 14.27 GiB. All 737 interior
one-second samples indicated PL2. Median frequency was 1,933 MHz,
and each request averaged 70.00 W. Package and VRAM temperatures
peaked at 69 and 66 °C, with no thermal or PROCHOT events.

#### Numerical checks and sustained generation

The CPU suite passed 3/3 tests and the GPU suite passed 4/4 both
with and without oneTBB. The checker compares a 36-row Q8_0 fixture
against separate projections for batch sizes 4 through 256 and keeps
the 37-row fallback case. Both FP16 and both INT8 XMX checks passed.
The 770-token XMX fixture had a maximum absolute error of 0.000273
against the scalar model.

The 20/32, 2,048/48 and 4,096/48 full-model dumps matched all
31,784,960 reference FP32 logits byte for byte. The build without
oneTBB also matched the 4,096-input dump. The existing cache-state
difference on the synthetic 4,096-input server workload remains.
Both builds changed at output token 30 on the second request and
agreed on all 48 IDs when comparing corresponding passes. First and
second prefill rates were 253.17 and 256.10 on the control, 266.63
and 269.83 tok/s on the candidate.

The 41- and 256-token prompts reproduced their 48 output IDs with
median decode rates of 41.76 and 41.64 tok/s. The latter reached
236.50 tok/s prefill. The 62-token list request gave 41.496, 41.454
and 41.446 decode tok/s across three warm 512-output trials.

| Padded list with 16,384 inputs and 512 outputs | Prefill tok/s | Decode tok/s |
| --- | ---: | ---: |
| Candidate first run | 268.17 | 37.48 |
| Control in consecutive comparison | 254.49 | 39.36 |
| Candidate in consecutive comparison | 265.86 | 39.03 |

Every list generation matched the 512 saved IDs. In the consecutive
comparison prefill improved by 4.5% and decode was 0.8% slower.
The two longer candidate trials show more decode variation than
the difference in this comparison. The document results describe
prefill for the measured corpus, with the model already loaded.
They do not establish an absolute device limit.

The engine SHA-256 is
`1120b5761a350774ea0500dbe7289f841ba92b3381f2f625664d165de76571a2`.
The previous engine and checker are in
`benchmarks/b50-moe-acb5d121/base-build/` on the Intel host.
The parent directory contains the raw measurements, scripts,
output IDs and source backup. We checked the temporary n-gram
copy against the original using SHA-256.

After installation the 1,024-token padded question with the 32K
preset reached 274.29 tok/s prefill and 41.24 tok/s decode over
three warm repetitions. The warm-up and all timed outputs matched
the 48 archived IDs. We removed the private n-gram copy.

### B50 expert IQ projection screening

We repeated the cold technical document benchmark on the installed
`b4b727b4` tree with the 32K preset. The first 16,384-input request
ran at 258.50 tok/s and the 32,721-input request at 254.55 tok/s.
The private n-gram shard accounted for 566.68 and 1,051.84 MiB of
reads respectively. Both reproduced the 48 reference output IDs.

We used the [same event profiling procedure](#profiling-routed-experts)
on the 1,024-token padded question. These two-run means include all
routed gate, up and down projections across 40 layers. The uninstrumented
control reached 278.97 tok/s over three warm runs (median).

| Experimental kernel | Routed IQ µs/input | Instrumented prefill tok/s |
| --- | ---: | ---: |
| Four rows, up to eight slots, SIMD32 | 934.06 | 264.45 |
| Precompute signed IQ3_S grids | 920.05 | 263.25 |
| Decode weights two rows at a time | 1,171.47 | 254.77 |
| Load all activations before decoding each row | 1,138.07 | 253.87 |
| Eight rows, up to eight slots | 5,411.31 | 122.48 |
| SIMD16 with two channel halves per lane | 994.17 | 263.52 |

Each entry reproduced all 48 output IDs in both trials. The signed
grid lookup saved little time and the other projections also ran
slightly faster during that trial. We kept the original grid.
A separate activation layout experiment and a two-row SIMD16 variant
changed the output IDs and were rejected. The logs and source
snapshots are under `benchmarks/b50-iq-b4b727b4/` on the Intel host.

#### Four-row reductions for the router and mixers

Commit `481c5c16` uses each input across four rows of the wide
Q8_0, F32 and BF16 projections on Battlemage G21 during prefill.
The eight 32-lane subgroups share at most 1 KiB of local memory.
One work-group barrier covers all the dots. Each output combines
the eight partial sums at distances four, two and one. A standalone
probe reproduced this order for all 256 random work-groups tested.
The single-token path and the fallback for odd row counts are unchanged.

The event profiles on the padded 1,024-token question gave these
two-run means, in µs per input across the model.

| Projection | Original | Four rows | Four rows with shared partial sums |
| --- | ---: | ---: | ---: |
| Q8_0 mixer, 8,192 × 260 | 297 | 237 | 186 |
| F32 MoE router, 2,048 × 256 | 61 | | 22 |

The Q6_K output projections in `b935513b` use the four-row,
eight-token dense tile. The 4,096 × 2,048 matrices fell from 104
to 72 µs per input in isolation. The checker now exercises even
and odd row counts, a final partial 256-lane stride, the full
mixer and router shapes, BF16 controls and tiled Q6_K.

The combined build passed the CPU (3/3) and GPU (4/4) suites,
including the 770-token XMX case. All 19,865,600 FP32 logits from
the 20/32 and 2,048/48 checks matched byte for byte. Three warm
1,024-token runs gave 287.81, 286.33 and 286.66 tok/s compared with
269.03, 270.03 and 273.51 on a second series with the installed engine.
The first cold 32,721-input document took 122.103 s (267.98 tok/s),
with 1,051.84 MiB read and all 48 output IDs matching. The two
installed controls took 128.543 and 128.500 seconds.

### B50 grouped IQ loads and device-resident mixer outputs

These results use the 32K preset, 13,824 MiB cache, resident experts,
XMX attention, greedy sampling and thinking off. We kept both
Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS shards and the stock 70 W setting.

#### IQ and mixer comparisons

Commit `bdf04da6` checks the device input address before telling the
compiler that each grouped IQ activation load is 32-byte aligned.
The input width is a multiple of 256 floats. Each lane advances by
eight floats and reads one float8 through memcpy. Unaligned inputs
can use the generic path. The quantization tables and channel order
are unchanged. Commit `2a4d0cbd` specializes the Q8_0 mixer for its
256 input channels and keeps the general path for other ranks.

We timed three warm 1,024-token padded questions per build with event
profiling disabled. All nine requests reproduced the 48 reference IDs.
The last row used a prototype with the same fixed rank and stride.

| Build | Run 1 tok/s | Run 2 tok/s | Run 3 tok/s | Median tok/s |
| --- | ---: | ---: | ---: | ---: |
| Router, wide mixers and Q6_K | 285.72 | 286.10 | 286.31 | 286.10 |
| Also align grouped IQ reads | 288.12 | 288.34 | 288.10 | 288.12 |
| Also specialize the Q8_0 mixer rank | 290.91 | 291.64 | 291.48 | 291.48 |

Ten- and twelve-slot IQ groups took 936.64 and 940.68 µs per input
in the profiling builds. We kept eight slots. Splitting the float8
loads in half took 1,006.80 µs. Disabling large GRFs for the routed
kernel dropped instrumented prefill to 106.76 tok/s. Compacting
intermediate activations in expert order and restoring router order
at the down projection also failed to improve throughput.

#### Mixer transfers and causal attention

Commit `12b07c3c` tiles four key positions by eight query heads during
grouped prefill. The final partial tile reads a valid key for unused
lanes and only writes visible positions. Scores still accumulate in
FP32. The two FP16 probability terms for XMX remain unchanged.

Commit `df7dcb8c` swaps the roles of the mixer scratch buffers before
recurrent and MoE layers. The hidden vectors land directly in the
next projection's device input. The CPU still receives the injection
factors. If the batch cannot run, the scalar fallback downloads the
hidden vectors before processing the tokens in order. With 30
recurrent and 40 MoE blocks this saves 70 round trips of 2 MiB per
full chunk, or 280 MiB of combined transfers. Attention layers with
a host indexer still receive the full mixed vectors.

The screening runs below each used a fresh engine, a 41-token warm-up
and a 4,096-token padded question with 48 greedy outputs. All outputs
matched the reference for that cache state.

| Variant | Prefill tok/s |
| --- | ---: |
| Aligned IQ and fixed mixer rank | 289.05 |
| Also keep hidden vectors on the device | 292.10 |
| Also tile four keys, with host hidden vectors | 294.57 |
| Both changes | 298.72 |

#### Validation of `df7dcb8c`

The SYCL CPU suite passed 3/3 tests and the GPU suite passed 4/4.
Both FP16 and both INT8 XMX shapes passed. The 770-token XMX
case with eight heads per KV head and three full chunks had maximum
absolute error 0.000273 against the scalar model. The 20/32,
2,048/48 and 4,096/48 full-model dumps reproduced all 31,784,960
finite reference FP32 logits byte for byte.

The synthetic 4,096-token server case still changes at output 30
between the first and second requests in both engines. All 48 IDs
agreed when comparing corresponding passes. The control reached
266.62 and 269.45 tok/s, the candidate 292.85 and 297.15 tok/s.

On the 2,048-position preset, the 41- and 256-token prompts matched
all 48 IDs with median decode rates of 41.65 and 41.55 tok/s. The
256-token prompt reached 252.15 tok/s prefill. The 62-token list
request matched the 512 reference IDs and reached a median 41.39
decode tok/s across three warm runs. With that request padded to
16,384 tokens on the 32K preset, prefill took 55.229 s (296.65 tok/s)
and decode reached 37.35 tok/s with all 512 IDs matching. The padded
input has fewer distinct n-grams than the technical documents below.

#### Technical documents in cold and warm runs

We repeated the [isolated file test](#isolating-file-reads) twice
per length on the control (`b4b727b4`) and twice on `df7dcb8c`.
Each fresh engine first handled the 40-token question alone. We
excluded model loading and the warm-up from prefill. Cold means the
first document after evicting only the private n-gram file from the
page cache. The candidate then processed the entire document again
without KV reuse. Reads were 566.68 and 1,051.84 MiB for the cold
documents and zero for the warm repeats. The 32K test reserves room
for the 48 outputs in a 32,768-position context.

Rates below divide input tokens by the median elapsed time of the
two runs. The speedup compares cold requests.

| Input tokens | Control cold tok/s | Candidate cold tok/s | Candidate warm tok/s | Cold speedup | Seconds saved |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 257.15 | 282.58 | 282.70 | +9.89% | 5.73 |
| 32,721 | 254.60 | 281.68 | 281.70 | +10.64% | 12.36 |

| Input tokens | Cold A tok/s | Warm A tok/s | Cold B tok/s | Warm B tok/s |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 282.57 | 282.66 | 282.59 | 282.73 |
| 32,721 | 281.68 | 281.73 | 281.67 | 281.68 |

All eight document requests exceeded 275 tok/s and reproduced all
384 expected output IDs. Cold median decode rates were 36.55 and
37.43 tok/s against 36.79 and 37.51 on the control. Warm candidate
decode rates were 39.03 and 39.20 tok/s. The results show a prefill
improvement on this corpus. They do not establish an absolute device
limit or a decode speedup.

Peak sampled VRAM was 14.27 GiB. Each pair reported 521 misses and
retained all 1,907,236,864 staged bytes. All 664 interior one-second
samples indicated PL2 with a median frequency of 1,917 MHz. Each
request averaged 70.00 W to two decimal places. Peak package and
VRAM temperatures were 69 and 66 °C, with no thermal or PROCHOT
events.

The installed engine SHA-256 is
`fd8bdb0bb64122867caa500c7ddbb870491deb4ed4bef6d66281805c020ad50f`.
The previous engine and checker are backed up in
`benchmarks/b50-iq-b4b727b4/base-build/` on the Intel host.
The parent directory contains the control and candidate sources,
run scripts, output IDs, profiles and telemetry.

The private n-gram shard matched the original by SHA-256 and was
removed after testing. After installation, the 1,024-token padded
question on the 32K preset reproduced the 48 reference IDs, with a
median 300.02 tok/s prefill and 41.59 tok/s decode over three warm runs.

### B50 single-token projections and MoE routing

We compared `31691144` with `ba5d7809` on the same Arc Pro B50 at
the stock 70 W limit. Both used the same two Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
shards, 13,824 MiB weight cache, preloaded experts, XMX attention,
greedy sampling and no thinking. We used the 2,048-position preset
except for the long-context tests.

A temporary profiling build timed projection events on the in-order
queue. The routed IQ kernels accounted for about 4.5 ms per token,
the two Q8 mixer projections for 3.5 ms and the Q6_K vocabulary
projection for 2.2 ms. Profiling itself slowed generation. We used
the event times to select experiments and disabled profiling for all
throughput comparisons. Reordering expert routes and fixing the IQ
projection dimensions gave no consistent gain.

* `584e28cf` and `eab9b5ca` use reusable host USM for single-token
  mixer, expert, attention and recurrent outputs. The host waits for
  the queue before reading the results. The projection checker compares
  device and host output bytes.
* `8ebb472f` specializes the common Q8_0, Q6_K, F32 and BF16 widths.
  The packed weights, lane assignments and FP32 accumulation order stay
  the same.
* `ba5d7809` interleaves four independent RMS sums and runs the cached
  MoE router directly on the mixer output. The host receives the router
  logits and injection factors together. The experts reuse the same
  hidden vector on the GPU. One subgroup computes the paired 2,048-wide
  Q8_0 gate and up rows and their SwiGLU product for the 512-channel
  shared expert. Uncached or unsupported shapes retain the fallback.

#### Decode measurements

The short tests used `python3 -m tools.sycl_decode_bench` with the
default question, `--pad-to 256`, and the 62-token list request with
`--tokens 512`. Each short test used two independent engine starts per
version, each with a full warm-up and three timed requests. The table
reports the median across all six timed requests. Decode rates exclude
the first output token and all prefill time. Prompt reuse was disabled.

| Input tokens | Output tokens | Control tok/s | Candidate tok/s | Change |
| ---: | ---: | ---: | ---: | ---: |
| 41 | 48 | 41.70 | 44.62 | +7.0% |
| 256 | 48 | 41.97 | 44.41 | +5.8% |
| 62 | 512 | 41.51 | 44.32 | +6.8% |

For the sustained list request the two control medians were 41.642
and 41.406 tok/s. The two candidate medians were 44.334 and 44.264
tok/s. All runs reproduced the 512 reference IDs. The 41-token prompt
also matched all 48 IDs with `--no-xmx`, at 41.47 and 44.36 tok/s
respectively across three warm runs per build.

For longer contexts we padded the same list request with the repeated
sentence from the benchmark. Each engine first answered a short
request, then processed the full input with zero prompt reuse on the
32K preset. These are individual runs with synthetic padding. They
do not measure cold document throughput.

| Input tokens | Output tokens | Control decode tok/s | Candidate decode tok/s | Control prefill tok/s | Candidate prefill tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16,384 | 512 | 38.17 | 42.32 | 292.60 | 296.71 |
| 32,257 | 512 | 38.37 | 42.10 | 293.22 | 293.59 |

All 512 IDs agreed at each length. The longer case uses 32,257 input
positions plus 511 decode steps to fill the 32,768-position context.
The first output comes from the last prefill position.

#### Validation and recovery

All three CPU and four GPU tests passed, including XMX attention.
The independent FP16 and INT8 matrix tests passed for both tile heights.
We compared finite FP32 logits from both executables at 20, 2,048 and
4,096 input tokens (32, 48 and 48 outputs). All 31,784,960 entries were
byte-identical. The known variation between the first and second server
requests on the synthetic 4,096-token case still starts at output 30 in
both builds. All 48 IDs matched between builds on each corresponding
pass.

The Intel workspace retains the previous engine and checker in
`benchmarks/b50-decode-31691144/base-build/`, alongside the control
sources, test logs, output IDs and profiling experiments in the parent
directory. The candidate engine SHA-256 is
`4f076fb16e99d16697e5ff5de39b8a948a510baeb3980ac7266e58fa57b601ab`.

After installation the default 41-token benchmark reproduced all
48 IDs at a median 44.97 decode tok/s across three warm runs.

### B50 two-row IQ decode

During single-token MoE decode, a 32-lane subgroup now computes two
adjacent output rows from the same expert. Each lane loads eight FP32
activations per block once and uses them in two independent sums.
Adjacent subgroups traverse rows of the same expert. The gate and up
projections share the token input across routes. The down projection
uses the activation for its own route.

The kernel reuses the IQ dot product from grouped prefill. Odd row
counts, unaligned inputs, single routes and devices without 32-lane
subgroups retain their previous paths. No weights are repacked and
the accumulation order within each row is unchanged. The projection
checker now compares eight permuted single-token routes against
independent projections for both shared and per-expert inputs.

#### Kernel selection

A temporary build timed SYCL events for the 120 routed IQ projections
per token (40 layers). We averaged the last 24 steps of each of three
48-output requests to exclude the prompt. Profiling adds overhead,
so the throughput tests below used separate, uninstrumented builds.

| Rows per subgroup | Gate and up µs/token | Down µs/token | Total IQ µs/token |
| --- | ---: | ---: | ---: |
| Original single row | 2,627 | 1,550 | 4,176 |
| One with vector loads and reordered groups | 2,584 | 1,510 | 4,094 |
| Two | 2,430 | 1,377 | 3,807 |
| Four | 2,479 | 1,423 | 3,902 |
| Eight | 3,275 | 1,321 | 4,596 |

Times are rounded independently. Two rows reduced measured IQ time by
8.8%. Separate builds fusing gate, up and SwiGLU reached 45.91 and
45.95 tok/s over 512 outputs. Neither showed a consistent gain over
two rows alone. A fixed-width down kernel failed exact IQ2_XXS parity
on the synthetic 512-channel fixture. We discarded those variants.

#### Sustained generation

On the same B50 at 70 W we compared the installed `f977beed` build
against `b5682700` with Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, the 2,048-position
preset, 13,824 MiB cache, resident experts, greedy decoding, thinking
disabled and XMX attention enabled. Each A/B round started a fresh
engine per build, warmed it with the full request, then measured
three runs without prompt reuse. Rates cover the 511 decode steps
after the first output. All outputs matched the same 512 reference IDs.

```bash
.venv/bin/python -m tools.sycl_decode_bench --tokens 512 --prompt \
  'Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
```

| Build | Round A tok/s | Round B tok/s | Six-run median tok/s |
| --- | --- | --- | ---: |
| Control | 45.730, 45.210, 44.866 | 44.827, 44.628, 44.442 | 44.8465 |
| Two rows | 46.246, 46.076, 45.988 | 45.931, 45.870, 45.787 | 45.9595 |

The six-run median rose by 2.48%. Every candidate run exceeded 45 tok/s.

The 41- and 256-token prompts with 48 outputs reached 46.845 and
45.970 decode tok/s respectively, compared with 45.112 and 44.939 on
the control (three warm runs per build). Both reproduced all 48 IDs.

#### Equivalence and context length

All three CPU and four GPU tests passed, including XMX attention.
Both FP16 and both INT8 matrix shapes passed the standalone check.
The 20-, 2,048- and 4,096-token inputs reproduced all 31,784,960
archived FP32 logits byte for byte. The synthetic 4,096-token server
case still diverges at token 30 between its first and second requests
on both builds. Corresponding passes matched all 48 IDs.

We also ran the padded list prompt on the 32K preset after warming
the engine with the list request alone. Each input was processed in
full with zero prompt reuse. These are individual runs with repeated
text. The sustained target above applies to the 62-token prompt.

| Input tokens | Output tokens | Prefill tok/s | Decode tok/s | Matching IDs |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 512 | 296.70 | 42.31 | 512 |
| 32,257 | 512 | 294.19 | 42.41 | 512 |

The default 41-token prompt also matched all 48 IDs with XMX disabled
at a median 45.695 tok/s across three warm runs.

The Intel host keeps the stable engine and checker from `f977beed` in
`benchmarks/b50-iq-f977beed/base-build/`. The parent directory holds
the profiles, test logs, reference IDs and experimental builds. The
new engine SHA-256 is
`5f215fd11573a46a996fe64a7acde20d99cb3cd7a4f1de98d1e50d4dff274d79`.

### B50 dense projections and recurrent decode

We continued from `351cc3e2` with the same two GGUF shards, quantization,
13,824 MiB cache, resident experts, greedy sampling, thinking disabled,
XMX attention and the stock 70 W limit. We reused the list request and
timing convention from [two-row IQ decode](#b50-two-row-iq-decode).
Each 512-output request measures 511 decode steps after the first token.
The 62-token input uses the 2,048-position preset.

* `966173d3` shares each set of activations across four Q4_K, Q5_K or
  IQ4_XS rows. The Q6_K vocabulary projection retained its original
  kernel because four rows increased its measured GPU time.
* `109ba31a` pairs rank-256 Q8_0 mixer rows, loads both IQ3_S grid codes
  together and specializes 2,048-channel BF16 projections. The order of
  FP32 additions within each lane and across the subgroup stays unchanged.
* `e59e330f` reuses host USM for mixer normalization and small single-chunk
  readbacks. `5e5a6214` keeps the recurrent input on the in-order queue.
  Scratch buffers are sized before submitting either operation.
* `a55c6a4f` scores two keys per subgroup during tiled decode and packs
  sparse values during the score kernel. This removes a separate gather
  launch for each eligible layer without increasing the KV allocation.
* `0289af36` projects the cached shared expert gate alongside the 256
  F32 router rows. The shared scalar stays in device memory until the
  expert sum consumes it. The original projection remains available for
  other shapes and cache misses.
* `0b7b3220` uses two rows for Q4_K and Q5_K and keeps four for IQ4_XS.
  It also starts tiled attention scoring at 16 positions for decode.
* `897d42aa` keeps the best eight expert scores in descending order as
  the host visits the router outputs. Strict comparisons preserve the
  lower expert ID on ties. Dense kernels now use 32-bit block offsets
  when the entire matrix fits. Larger matrices retain full-width offsets.

Event profiling guided the kernel choices. Combining multiple subgroups
per work-group increased GPU time for both dense and IQ projections.
Separate Q8 scale storage, larger IQ3_S lookup tables and integer
reassociation of K-quant scales did not yield a consistent speedup.
Throughput measurements used builds without event profiling.

We rejected an interleaved two-row recurrent update despite 50.89 tok/s on the
41-token question. It failed the comparison between scalar steps and
batched recurrence. On the 20-token fixture, its maximum absolute
logit difference was 0.000386. The released kernel still updates one
state row per group. A separate prototype that handled the two rows
sequentially matched the short logits but reached 49.975 tok/s over
512 outputs, close to the single-row control at 49.929. Host builds
with AVX2 or AVX-512 changed the captured logits and were discarded.

#### Sustained decode measurements

For the list request we started a fresh engine per build in each round,
warmed it with one full request and timed three more. The table compares
the original control with the final build. Each build's second round
followed long-context tests. Every request reproduced the 512 reference IDs.

| Build | Round A tok/s | Round B tok/s | Six-run median tok/s |
| --- | --- | --- | ---: |
| `351cc3e2` | 47.136, 46.975, 46.485 | 45.599, 45.683, 45.738 | 46.1115 |
| `897d42aa` | 50.396, 50.299, 50.159 | 49.873, 50.102, 50.077 | 50.1305 |

The median rose by 8.72%. Across all 3,066 timed steps the new engine
averaged 50.15 tok/s. The two round medians were 50.299 and 50.077.
Five of the six requests exceeded 50 tok/s. One fell to 49.873.

For comparison, `0b7b3220` reached 50.719, 49.931 and 49.929 tok/s
in three rounds of three requests. Its nine-run median was 49.968.
The small difference between these two candidates is within the
observed run-to-run variation.

For 48 outputs, the 41- and 256-token prompts reached 50.830 and
50.435 tok/s respectively, up from 46.567 and 46.632 for the same three
warm requests. With XMX disabled, the 41-token prompt reached 49.983
tok/s. All three cases reproduced the archived token IDs.

#### Long-context checks

The long tests used the 32K preset with the same list request padded
with repeated text. Each context length used two engine starts. After
warming each engine with 48 outputs on the unpadded question, we ran
one full padded request on the first start and two on the second.
Every request processed its entire input. At 32,257 input tokens the
511 measured steps fill the 32,768 positions exactly.

| Input tokens | Decode runs in tok/s | Median decode tok/s | Median prefill tok/s | Matching IDs |
| ---: | --- | ---: | ---: | ---: |
| 16,384 | 46.495, 47.799, 47.864 | 47.799 | 295.14 | 1,536 / 1,536 |
| 32,257 | 46.347, 47.725, 47.737 | 47.725 | 294.18 | 1,536 / 1,536 |

The previous individual runs on the same inputs reached 42.31 and
42.41 decode tok/s. All six new runs exceeded 45 tok/s. These timings
apply to synthetic padding. Real documents can have different expert
routes and page-cache behavior.

To reproduce the inputs with the standard benchmark, use the list
prompt above with `--config docs/qwen4/sycl-b50-32k.json --tokens 512`
and `--pad-to 16384` or `--pad-to 32257`. The standard CLI warms up
with the entire padded request. The recorded long runs used only the
short question for warm-up.

#### Correctness and deployment

The three CPU and four GPU tests passed, including XMX attention.
Both FP16 shapes and both INT8 shapes passed the standalone matrix
check. The expanded projection checker covers odd mixer rows, the
257-row BF16 path and heights divisible by two but not four. The
20-, 2,048- and 4,096-token cases reproduced all 31,784,960 archived
FP32 logits byte for byte. The synthetic 4,096-token server case
still diverges at token 30 between its first and second requests on
both builds. Like-for-like requests matched all 48 IDs.

A separate host comparison against the previous partial sort checked
20,000 router inputs with random scores, ties and all-equal scores.
All selected IDs and normalized FP32 weights matched bit for bit.
The selector also rejected NaN and both infinities.

The Intel workspace retains the previous engine and checker in
`benchmarks/b50-decode-351cc3e2/base-build/`. The parent directory holds
the profiles, test logs, recorded tokens and experimental builds. The
validated engine SHA-256 is
`714d94e0d9a7b1a39a132d415152e2fc592f06ea7089c6f215d5e5cd52865921`.

### B50 single-token bandwidth calibration

The standalone read check sweeps a 16, 128 or 512 MiB working set with
one to sixteen 16-byte vectors per lane. Each sample reads 4 GiB. The
program checks an XOR reduction against the host before taking nine
wall-clock samples on the in-order queue. The rates count input bytes
only. Run it on an idle Intel GPU with the same oneAPI environment as
the engine.

```bash
icpx -O3 -std=c++20 -fsycl -DTINTERO_SYCL -Isrc tests/sycl_b50_bandwidth.cpp -o /tmp/b50-read
ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/b50-read
```

On the 70 W B50, eight vectors per lane reached median rates of
219.46 GB/s for 128 MiB and 220.11 GB/s for 512 MiB. The 16 MiB case
reached 1,713.21 GB/s with substantial cache reuse. Use the larger
working sets to estimate the cost of streaming the weights.

For the 41-token prompt on `72bf4c78`, we counted matrix dimensions
and formats in a separate event trace of twelve decode steps. The
following counts include the shared expert, router and all vocabulary
tiles. Each active expert reads one of 256 slices in each projection.

| Data per decode step | Bytes |
| --- | ---: |
| Dense and shared weights | 1,886,265,344 |
| Routed weights, 8 of 256 experts | 378,404,864 |
| Recurrent FP32 state, read and write | 125,829,120 |
| Total for these operations | 2,390,499,328 |

Streaming those bytes once at 220.11 GB/s would take 10.86 ms per
step, equivalent to 92.1 tok/s. This estimate assumes negligible reuse
between steps, the same speed for writes as reads and no other work.
It omits activation and KV traffic, dequantization, arithmetic, launches
and host synchronization. The byte counts describe logical accesses.
Physical DRAM traffic can differ due to caching and transaction sizes.

With event profiling disabled the stable engine reached 50.962 and
50.221 tok/s in two rounds of three warm 512-output requests. All IDs
matched. The corresponding runs reached 51.629 and 50.664 tok/s on
the 41-token input. The card reported the PL2 power limit in 214 of 216
and 186 of 186 active samples respectively (250 ms polling, at least
65 W and a nonzero GPU clock). The median active clocks were 2,017
and 1,950 MHz. Compare builds in alternating order after warm-up.
The host keeps the scripts and logs in `benchmarks/b50-limit-72bf4c78/`.

#### B50 single-token projections and PLE reads

We measured the same greedy, resident, XMX-enabled Qwen4 checkpoint
with a 2,048-token context and 13,824 MiB weight budget. Each entry is
the median of three requests after one warm-up. The 41-token question
has 48 outputs. The 62-token numbered list has 512 outputs. We count
the first output in prompt time and the other 47 or 511 in decode time.

| Cumulative change | 41-token question, tok/s | 512 outputs, tok/s |
| --- | ---: | ---: |
| `72bf4c78` control, warm round B | 50.66 | 50.22 |
| `2b5d1da8` share Q8 inputs across mixer and shared expert rows | 51.34 | 50.65 |
| `5be9443d` interleave resident IQ3_S expert rows | 51.80 | 51.20 |
| `bc180c10` pack dense IQ4_XS codes per lane | 53.04 | 52.86 |
| `95273acb` overlap independent PLE page reads | 52.74 | 52.23 |
| `bd5eb31f` four-input K tiles and shorter IQ groups | 52.40 | 52.82 |

All generated IDs matched the archived controls. Other 512-output
control rounds reached 50.19, 50.06 and 49.82 tok/s. Small differences
between successive rows are within the observed variation. Each IQ3_S
quartet and each IQ4_XS block occupies the same bytes as in the GGUF.
The loader permutes the data in place on the device. IQ4_XS uses an
exact integer table of the 64 signed factors times 16 grid entries.
The original half scale and FP32 accumulation order are preserved.

On `bc180c10` the 20-ID numerical check (32 outputs), the 2,048-token
and 4,096-token checks (48 outputs each) gave byte-for-byte identical
FP32 logits to `72bf4c78`. This covers 31,784,960 logits across three
runs. CPU CTest passed 3/3, GPU CTest 4/4, and the standalone FP16
and INT8 matrix tests passed all four shapes. The 16,384 and 32,257
token padded prompts matched all 512 output IDs each, at 48.45 and
47.07 tok/s respectively in one run. At the 4,096-token probe the
first and second requests of a single server can still differ from
output 30 onward. Each request matched the corresponding cold or
warm control. The first request populates the weight cache through
fallback projections, so compare like cache states.

On Linux the PLE table uses random access hints. As soon as a token
is known, the same n-gram visitor used by the embedding lookup issues
`MADV_WILLNEED` for the pages of the individual rows. A failed hint
is harmless. The regular lookup always runs. To isolate storage latency
we first warmed the model projections with eight steps, then replayed
the same 600 pseudorandom input IDs three times, alternating the hint
on and off in ABBA order and reversing it on the middle pass. No
system-wide cache flush was used. We excluded the first 24 steps
from each timing, leaving 288 samples per condition per pass.

| PLE working set | Ordinary read, ms/step | Early page reads, ms/step |
| --- | ---: | ---: |
| First pass | 23.509 | 19.620 |
| Replay 1 | 19.033 | 19.057 |
| Replay 2 | 19.210 | 19.204 |

All 600 greedy predictions agreed across all three passes, including
the steps excluded from timing. This is a fixed-input latency probe.
Use free generation for sustained throughput. The logs and reproducer
are `plethree.log`, `plethree` and `pleprimed/` in the same experiment
directory. The model files, global page cache settings and power limits
were unchanged.

### B50 verified MTP decode

The resident presets still run direct decoding by default. To use the
prediction layer embedded in Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, add
`--mtp` to the engine arguments alongside `--preload-experts`. The
benchmark accepts the same switch. From the repository root, after
sourcing oneAPI and selecting the Intel GPU, run

```bash
prompt='Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
.venv/bin/python -m tools.sycl_decode_bench --mtp --prompt "$prompt" --tokens 512
.venv/bin/python -m tools.sycl_decode_bench --mtp --prompt "$prompt" --tokens 512 \
    --max-context 32768 --pad-to 32257
```

In the second command, change `--pad-to` to `16384` for the 16K case.
The prompt produces the first output. The 511 subsequent decode steps
fill the remaining positions at the maximum length. Remove `--mtp`
for a direct control. To isolate the vocabulary cost of the predictor,
use `--mtp-vocab 0` for all rows or `--mtp-vocab N` for the first N.
Use `--mtp-vocab 32768` to reproduce the fixed vocabulary in this
experiment. Since `2154dbde`, omitting the option on the B50 adapts
the proposal vocabulary to the request. The target always evaluates
all 248,320 rows with its original weights.

The predictor consumes token embeddings and the previous target
residual. During prefill only its KV history is needed. During greedy
generation it proposes three IDs. One four-input target pass scores
the current token and those proposals causally. The engine emits the
matching prefix followed by the target's next ID. It restores the
recurrent matrix, convolution history, PLE history and attention
position at the accepted prefix, including partial sparse index pools.
Accepted inputs rebuild the predictor's KV with target residuals.
All this work counts toward decode time. A new request resets both
states. Sampling, penalties, logit dumps and short tails use direct
decoding. The miniature model test covers ties, rejection, cancellation,
stop tokens and the transition to sparse attention.

Starting with `065ff9f9`, a first proposal with less than four logit
units of margin over the best other tile triggers one direct step.
This estimate can miss a runner-up in the winning tile. It affects
scheduling only. Once at least 24 proposals have been checked, a
request with less than one third accepted finishes in direct mode.

For long contexts the 13,824 MiB weight budget holds 12,561,940,480
bytes of experts and 1,933,299,712 bytes of cached projections. A
further 7,602,176 bytes of predictor weights use pinned host USM.
Three extra recurrent matrices per layer take 180 MiB across 30
layers, outside the weight cache. Allow additional room for convolution
windows, KV, work buffers and the driver.

#### First MTP comparisons

On the 70 W B50, `065ff9f9` produced the same 512 IDs as the direct
controls on all three list prompts. The 62-token case used three warm
measurements after a 41-token question. Each longer case used one
measured request after a 48-output warm-up, without prompt reuse.
Long inputs here are synthetic padding. Rates depend on how often
the target agrees with the proposals.

| Input tokens | Accepted / checked | Prefill tok/s | Decode tok/s |
| ---: | ---: | ---: | ---: |
| 62 | 292 / 384 | 199.88 | 79.34 |
| 16,384 | 299 / 387 | 293.24 | 73.95 |
| 32,257 | 278 / 372 | 290.89 | 69.46 |

The three short-context decode rates were 79.36, 79.34 and 79.15
tok/s. The same build in direct mode measured 52.36 tok/s over 512
outputs. In separate 192-output runs, MTP reached 56.26 tok/s on a
Spanish networking explanation, 56.87 on English fiction, 84.67 on
Python code and 94.34 on literal copying. All four outputs matched
the direct controls. Logs are in `benchmarks/b50-limit-72bf4c78/`
under `mtp5-a.log`, `mtp5-mt-long512.log`, `mtp5-mt-full32.log`,
`mtp5512.log` and `var-mtp5.log`.

### Resident IQ pairs, recurrent replay and fused stream mixers

The B50 resident layout now interleaves four IQ2_S rows (`3c49620e`)
and two IQ2_XXS, IQ2_XS or IQ3_XXS rows (`9fd5ba06`). One subgroup
reads all rows at the same column, expands the grid and applies the
original signs and scales. The GGUF files, device byte counts, dot
product order and FP32 accumulators are unchanged. Only complete
resident matrices with a supported shape use this layout.

In `f3b31eb1` each recurrent layer records the decay, key and delta
for each proposed position. The next invocation applies the accepted
updates in order to the matrix already in VRAM. Alternating buffers
keep new writes separate from updates still being replayed. A verified
prefix also selects the corresponding four consecutive convolution
taps. For this model, two sets of 32 updates and their tap windows
occupy 116,244,480 bytes (110.86 MiB) across 30 layers, allocated on
first verification. The previous four-position scheme used 180 MiB
for three extra matrices alone. The recurrence test compares every
output, the final matrix and the complete tap ring with scalar decode.

The single-token Q8_0 mixer in `1e084718` folds the activation and
injection factors into the down projection. The up projection computes
the same output channel across four streams and combines it in stream
order. A projection test compares the fused kernels with independent
matrix products and activation kernels on random Q8_0 weights.

| Revision | Direct tok/s | Verified MTP tok/s, two runs |
| --- | ---: | ---: |
| `9fd5ba06` | 53.58 | 80.24, 80.21 |
| `f3b31eb1` | 53.23 | 80.75, 80.76 |
| `1e084718` | 53.93 | 81.07, 81.13 |

The direct column gives the median of three warm runs of the 62-token
list prompt with 512 outputs. Both MTP runs followed a 48-output warm-up.
All IDs matched the direct control at `72bf4c78`. Separately, each
build reproduced all 7,946,240 FP32 logits from a 20-token input and
32 outputs byte for byte. The short runs do not establish the size of
sub-percent differences. The logs use the prefixes `ix1`, `ixreplay`
and `ix4` under `benchmarks/b50-limit-72bf4c78/`.

A separate prototype recorded and replayed the mixer through SYCL
Graph. Four warm 512-output runs measured 52.56–53.11 tok/s with
capture enabled and 53.44–53.62 with it disabled in the same binary.
That experiment used an earlier fusion that changed some logits. We
discarded both that fusion and graph capture. The measurements above
use the ordinary in-order queue.

### Adaptive SYCL verification

The stock preset keeps direct decoding. To enable the extra layer on
this model, append `--mtp` to the resident engine arguments. The
measurements in this section used 32,768 proposal rows. Every accepted
token and every correction comes from a full target vocabulary search.
Only greedy generation without penalties uses this path.

* `9a5571f1` shares the Q8_0 gate and up loads across the short batch
  and passes up to 32 mixture coefficients as kernel arguments.
* `d86d205b` checks the last eight output IDs against the current
  prompt. On a match, it offers the continuation to the target, with
  room for the seed and up to 31 proposed tokens. Verification starts
  with at most eight positions and grows to 16 and then 32 after
  uninterrupted matches. A request never reads another request's text.
* `71e97ee3` adds two-position kernels for marginal proposals. A
  first tile margin below 3.5 gives a direct step. Between 3.5 and 5
  it checks the seed and one proposal. At 5 or above it tries to
  verify four positions, falling back to two if the second margin is
  below 3. These are scheduling thresholds for this GPU. Ties still
  select the lowest target token ID. After 36 checked auxiliary
  proposals, a hit rate below 4/15 switches the request to direct
  decoding. Matches from the prompt do not influence this test.

The 62-token list at `71e97ee3` measured 84.82 and 84.98 tok/s over
two warm 512-output requests (288 of 329 proposals accepted). The
following single-request trials each used one warm engine per column,
a 48-output warm-up, no prefix reuse and the same nine tokenized inputs.
Every output matched the original direct engine. Two requests stopped
at EOS before 512 outputs. Copying is particularly favorable to prompt
lookup and is a poor estimate for independent prose.

| Task | Outputs | Direct `72bf4c78` | MTP `065ff9f9` | MTP `71e97ee3` |
| --- | ---: | ---: | ---: | ---: |
| Spanish networking explanation | 512 | 50.16 | 56.68 | 61.25 |
| English fiction | 512 | 50.19 | 56.53 | 62.40 |
| Python | 512 | 50.17 | 89.59 | 93.91 |
| Chinese prose | 512 | 50.11 | 52.20 | 53.36 |
| Mathematics | 512 | 50.12 | 83.03 | 88.64 |
| JSON | 512 | 50.06 | 72.73 | 79.17 |
| Spanish essay | 512 | 50.07 | 52.37 | 61.57 |
| Literal copy | 455 | 49.88 | 95.01 | 196.70 |
| Editing | 430 | 49.72 | 92.57 | 104.11 |

Rates are generated tokens per second after the first token. The
inputs, outputs and timings are recorded under `series/`, `sbase.series`,
`track5.series`, `it2.series` and `ixtwo-m.log` in the same experiment
directory. The miniature MTP test forces a 32-position match and
rejections at three different points, reaching the context limit.

An instrumented build of `71e97ee3` recorded the full target scores
before the greedy reduction. After discarding uncommitted suffixes
we compared every FP32 bit pattern with a direct `72bf4c78` logit dump.
The 512-position list, 256-position copy and 256-position edit agreed
on all 254,279,680 logits. This exercised widths 1, 2, 4, 8, 16 and
32 with 37 partially rejected blocks. The score dumps were disabled
for every throughput measurement. See `audit.py` and `audit-audit1.log`.

#### Cold technical documents

The local corpus joins the frozen Intel, API, benchmark and Qwen4
documentation. The user question requests a Spanish technical summary.
We used one fresh engine per length, warmed only with the question,
and requested 512 outputs. Before each measurement we released the
file cache of a private copy of the n-gram shard. This leaves other
users' model files and the global page cache alone. The 32K case
occupies exactly 32,768 positions including the 511 decode advances.

| Input | Mode | Prefill tok/s | Decode tok/s | Engine reads, MiB |
| ---: | --- | ---: | ---: | ---: |
| 16,384 | `72bf4c78` direct | 282.12 | 44.51 | 642 |
| 16,384 | `71e97ee3` MTP | 278.01 | 65.08 | 593 |
| 32,257 | `72bf4c78` direct | 282.39 | 44.59 | 1,089 |
| 32,257 | `71e97ee3` MTP | 274.05 | 66.58 | 1,063 |

Both documents reproduced all 512 reference IDs. The individual
requests accepted 239 of 333 and 254 of 346 proposals respectively.
The host logs are `ref.tech` and `it2.tech`. The inputs and output IDs
are identified by their hashes in the associated `technical/` records.

#### Single-token IQ expert activation

In `16205cdf` one subgroup expands a tile from each resident gate and up
matrix, accumulates both projections, and writes the SwiGLU product to
the input of the down projection. It skips two intermediate arrays and
two launches. This path requires eight active experts, 2,048 inputs,
512 hidden channels and matching interleaved IQ formats. The checker
compares five formats with separate projections using permuted and
repeated expert IDs.

An ABBA experiment with two 512-output requests per phase measured
53.40 tok/s without fusion and 53.87 with fusion (medians of four runs
per mode, `fxsteady-*.log`). A larger register allocation lost this
gain in the shorter screening runs. The version on the branch reached
54.39 tok/s over three warm 512-output runs (`ixfx512.log`), with the
same tokens and a byte-exact short logit check.

### IQ metadata and four-stream Q8 tiles on the B50

Commit `1bf2b201` collects the high code bits for the four IQ2_S or
IQ3_S rows of a lane into one byte. A 16-bit word holds the four
corresponding scale nibbles. The projection can extract both with
constant shifts. The eight activation channels of an individual route
can still start at an unaligned address. In the isolated IQ3_S test
(`iqplane.log`) the 2,048-input projection dropped from 35.38 to
29.39 µs and the 512-input projection from 37.60 to 31.06 µs.
Two warm 512-output requests measured 54.85 and 55.32 tok/s
(`xalt4-m.log`, direct mode).

On Battlemage G21 with preloaded experts, `cbea753e` rearranges the
cached Q8_0 stream mixers at their first upload. The down projection
groups four consecutive rows. The up projection groups the same channel
from all four streams. A lane reads four signed bytes and four FP16
scales, keeping the original per-channel FP32 products and reductions.
The largest conversion shares a reusable 2,263,040-byte staging buffer.
The stored weight size and the 13,824 MiB cache budget are unchanged.
Both prefill and decode read the same layout.

The isolated test rotated through 48 sets of weights. The down
projection took 13.57 µs compared with 16.78 µs in GGUF order. The
up projection took 12.61 µs compared with 17.34 µs (`q8inter.log`).
The SYCL checker compares all dots with the original layout for batches
of 1 through 256 in powers of two. It also checks the single-token
activation, injection factors and hidden vector.

For the end-to-end comparison, each engine warmed up with a 41-token
question and 48 outputs, then generated two 512-token lists from the
same 62-token prompt. We ran four engines per mode in ABBA order with
the layout selected at startup. The table gives the four warm rates
per layout and their median in generated tokens per second.

| Mode | Layout | Four runs | Median |
| --- | --- | --- | ---: |
| Direct | GGUF | 55.061, 55.110, 54.646, 54.666 | 54.864 |
| Direct | Four rows | 56.897, 56.861, 56.729, 56.609 | 56.795 |
| MTP | GGUF | 85.219, 84.940, 84.263, 84.447 | 84.694 |
| MTP | Four rows | 87.171, 87.345, 86.963, 86.498 | 87.067 |

Every list matched all 512 IDs. The final direct executable measured
56.93 tok/s at 41 input tokens, 57.11 at 256 and 56.94 on the sustained
list, each a median of three warm requests. The 20-input, 32-output
comparison against `72bf4c78` matched all 7,946,240 FP32 logits
byte for byte. Logs under `benchmarks/b50-limit-72bf4c78/` use the
prefixes `pq8ab-`, `pq8mt-` and `ixpq2`. The selection switch was
confined to the comparison build.

### Overlapping the QSA indexer with QKV on B50

Commit `4555e316` passes the mixed attention input directly to both the
indexer and the QKV projections. When the complete chain fits in cache,
the CPU waits on a single event covering the index keys and queries.
It then updates the causal pools and ranks them while the in-order
queue works on QKV. For one to four inputs the index projections can
write directly to host USM. The fallback handles smaller caches, and
MTP still records the partial pool for each possible rollback point.

On the `16205cdf` comparison build we alternated the original path,
the combined change, just the paired index projections, the combined
change again and finally the original path. The workload was a padded
4,096-token prompt followed by 512 greedy outputs after warm-up.
All five runs in each mode produced identical IDs. All MTP runs
accepted 309 of 346 proposals.

| Mode | Original, tok/s | Paired indexer only | Paired and resident, tok/s |
| --- | ---: | ---: | ---: |
| Direct | 51.271, 51.676 | 51.863 | 52.223, 52.045 |
| MTP | 81.529, 80.817 | 82.419 | 82.566, 81.908 |

On top of the IQ and Q8 changes, the final direct build measured
57.55 tok/s for the 41-token prompt and 56.98 tok/s for the sustained
list (medians of three warm requests). Its short logit dump matched
`72bf4c78` byte for byte. CPU CTest, the SYCL projection and GGUF
checks, and the small XMX MTP rejection and tie cases passed.

We also ran the fixed technical document from the previous section
once per length and mode, requesting eviction of the private PLE file
from the page cache before starting each engine. Each request started from an empty
context after a separate 48-output warm-up. All four 512-token
generations matched their respective direct reference IDs.

| Input tokens | Mode | Prefill, tok/s | Decode, tok/s | Proposals accepted/offered |
| ---: | --- | ---: | ---: | ---: |
| 16,384 | Direct | 287.79 | 52.143 | — |
| 32,257 | Direct | 290.86 | 52.177 | — |
| 16,384 | MTP | 279.60 | 67.213 | 239/333 |
| 32,257 | MTP | 282.13 | 69.240 | 254/346 |

The long tests use a 32,768-position window. Each decode rate counts
511 steps since prefill supplies the first ID. See `idxres*.log`,
`indclean*.log` and `icl-tech-*.tech` in
`benchmarks/b50-limit-72bf4c78/`.

### Lane-major Q4_K and Q5_K decode

Commit `867f1c94` rearranges the dense resident weights once during
upload. Each lane reads one word of low nibbles and, for Q5_K, a byte
of high bits. Three words hold all sixteen six-bit factors. The two
FP16 scales, input GGUFs, row strides and cache capacity stay unchanged.
The decode and prompt paths consume the same packed weights.

In a standalone projection with 2,048 inputs and 12,288 outputs the
median fell from 111.51 to 88.72 µs for Q5_K and from 91.14 to 80.98 µs
for Q4_K. Splitting the codes and factors into separate planes did
not produce a repeatable additional gain. The Q6_K output projection
also kept its original layout after testing several alternatives.

For the engine comparison we used the same binary with packing toggled
at upload. We ran control, Q5_K only, both, both, Q5_K only and control
for direct decode, and control, both, both and control for MTP. Each
process ran a 48-output warm-up followed by two independent 512-output
requests using the list prompt. All 20 generations matched the direct
reference. Rates below are medians of four runs per configuration.

| Mode | Original, tok/s | Q5_K only | Both formats | Gain |
| --- | ---: | ---: | ---: | ---: |
| Direct | 57.169 | 57.931 | 58.142 | 1.7% |
| Verified MTP | 86.992 | — | 89.298 | 2.7% |

The production build without switches measured 59.104 and 58.940
tok/s on the 41- and 256-token prompts with 48 outputs, and 58.419
tok/s direct or 89.972 tok/s with MTP on the list (three warm runs).
CPU CTest, the SYCL projection and GGUF tests passed. All 7,946,240
logits from a 32-output diagnostic run matched `72bf4c78` byte for
byte. Logs are under `benchmarks/b50-limit-72bf4c78/` on the B50 host
(`kpack`, `kplane`, `q6new`, `kdab*`, `ixkd*`).

### Odd IQ3_S magnitudes and local MTP vocabulary

All magnitudes in the IQ3_S grid are odd. For an odd byte `v`,
`v ^ 0xfe` gives the byte representation of `-v`. Commit `7406944e`
checks that property at compile time and uses one sign XOR without
the additional per-byte increment. Across eight routes the median
2048→512 projection fell from 30.24 to 28.62 µs and 512→2048 from
32.46 to 31.02 µs. A direct A/B/B/A test with two warm 512-output
requests per process measured 57.977 versus 58.275 tok/s. All eight
sequences were identical.

With `--mtp`, commit `2154dbde` offers the predictor the first 24,576
rows of the B50 resident 2,048-wide Q6_K head and up to 128 additional
pages of 256 rows each. Recent IDs come from the last 256 tokens of
the current prompt and emitted text combined. Pages are aligned within
each cached chunk, sorted and deduplicated. Incomplete pages are
skipped. A proposal can miss a good token, so every target search
still uses the full vocabulary. The stock preset uses direct decode.

The first tile winner must beat the temperature-scaled log-sum-exp
of the other tile winners by at least 1 to try a two-input check.
A first margin of at least 5 and a second of at least 2 allow four
inputs. The temperature is 1.25. An explicit `--mtp-vocab N` retains
the previous fixed search and confidence rule, including `0` for all
rows. Prompt lookup still uses the target to verify copied spans.

We compared fixed 32,768 against the adaptive algorithm on `867f1c94`,
before combining it with the IQ3_S change. Each process warmed up with
48 outputs. The independent set included Japanese, Russian, French,
C++, Catalan, SQL, Spanish, Chinese and YAML tasks, each with 512
outputs. We ran fixed, adaptive, adaptive, fixed. All 18,432 IDs
matched direct reference runs. For each task we took the median rate
then divided total decode steps by the sum of the corresponding times.

| Workload | Fixed, tok/s | Adaptive, tok/s | Change |
| --- | ---: | ---: | ---: |
| Nine independent tasks | 67.11 | 70.96 | +5.7% |
| Seven earlier tasks, one run each | 71.55 | 74.47 | +4.1% |
| List, four warm runs per mode | 89.619 | 89.721 | +0.1% |

The list difference is within run-to-run variation. An instrumented
build compared every emitted target logit with direct `72bf4c78` for
512 list, 256 copy and 256 editing outputs. All 254,279,680 float
values matched bit for bit, including 56 blocks with rejections.
CPU, SYCL projection, GGUF and miniature XMX generation tests passed.
Projection tests cover nonadjacent pages, chunk boundaries and caps.

We also tried moving residual normalization onto the GPU and combining
routed gate/up activation across two or four inputs. Neither produced
a consistent enough gain to keep. Logs and scripts on the B50 host
are in `benchmarks/b50-limit-72bf4c78/` (`iqodd`, `iq3xor*`, `ha-*`,
`vas-*`, `vplist-*`, `audit-auditVP.log`).

### Shared expert scheduling, cache planning and IQ4_XS

Commit `ddc3b263` submits the shared Q8_0 gate and up, SiLU product and
shared down projection immediately after the router. For one, two or four
inputs, the CPU only waits for the scores needed to select the experts.
The shared branch uses separate scratch until the final sum completes.
A fallback or exception drains outstanding work before releasing the
borrowed mixed input.

In separate A/B/B/A tests on `867f1c94`, each process generated 48
warm-up outputs and two 512-token lists. Overlapping the shared branch
raised direct decode from 58.028 to 58.358 tok/s and MTP from 89.258
to 89.871 tok/s (four-run medians). A second direct test including the
odd IQ3_S sign change measured 58.249 and 58.624 tok/s. All IDs agreed
with the direct reference.

#### Exact router storage for long-context MTP

The two original GGUF files contain 41 routers of 2048 × 256 FP32
weights. In this model, all 21,495,808 low 16-bit words are zero.
When the MTP plan exceeds the B50 cache, `f243f8e0` checks each eligible
router and stops when the plan fits. Upload rechecks every word and
stores the high half only. The BF16 reader reconstructs the original
FP32 bit pattern. Any nonzero low word excludes the whole tensor.
The scalar gate of the shared expert retains its own FP32 row.
The projection checker includes signed zero, subnormal and normal
patterns, and rejects a single changed low bit.

At a 32,768-position limit and 13,824 MiB cache, seven eligible routers
save 7,340,032 bytes. This keeps the predictor on the GPU. The plan
uses 1,933,561,856 of the remaining 1,933,574,144 bytes after expert
preload. The log shows 539 misses and identical staged and cached bytes
after warm-up and generation. The original plan placed 7,602,176 bytes
in pinned host memory. No cache size or model file changed.

On a 4,096-token padded prompt with 512 outputs, the A/B/B/A medians
were 87.838 and 90.585 tok/s with MTP. Prefill measured 309.88 and
313.69 tok/s. Every run accepted 320 of 361 proposals and reproduced
all 512 direct IDs. These timings use a 32K allocation with 4K of
actual input. Longer document measurements are reported separately.

#### IQ4_XS factors in the original 136-byte blocks

Commit `aff8c2f0` collects each six-bit factor into one field except
for the third, split across the two header words. The FP16 scale
stays in place. The 1,024 precomputed signed products are exact in
FP32. Four-block unrolling reduced instruction overhead in the dense
two-row kernel. The 2048→12288 projection fell from 106.88 to 95.47 µs
and 4096→2048 from 34.76 to 30.87 µs.

The in-place format reached 58.898 tok/s, a layout with separate
planes reached 58.755, and the original reached 58.029 in a six-process
A/B/C/C/B/A direct test. We kept the in-place version. All twelve
512-output requests and six short logit comparisons matched. The
combined build measured 59.526, 59.730 and 59.075 tok/s for the
41-token question, 256-token padded question and 512-output list
respectively (three warm runs each). The CPU suite, SYCL projection
and GGUF tests passed, with all 7,946,240 diagnostic logits equal to
`72bf4c78`. Logs are in `benchmarks/b50-limit-72bf4c78/` on the host
(`es-ab-*`, `es-mt-*`, `joinab-*`, `rtc.py`, `half7mt*`, `i4b.log`,
`iq4check-*`, `i4prod1*`, `pgprod1-cpu.log`).

### Short sparse attention batches and long-context selection

Commit `81c7452e` keeps pooled index keys as their existing FP16 words
on AVX-512 hosts for four index heads and 128 channels. A group of
64 pools uses four 16-lane vectors. The last group uses a mask. Keys
expand back to FP32 before the ordered multiply and add. Other shapes
and hosts keep the FP32 path. Checks compare against scalar scores
at 63, 64, 65 and 8,179 pools.

On the Ryzen 9 9900X the isolated 8,179-pool scoring time fell from
82.27 to 39.55 µs. Splitting the work further across CPU threads did
not improve the interleaved end-to-end test. A separate direct A/B/B/A
run on `867f1c94` used 32,257 input tokens and 512 outputs after a
48-output warm-up in each process. The two controls measured 53.892
and 54.784 tok/s and the two compact runs reached 55.312 and 55.145.
The median increased from 54.338 to 55.229 tok/s. All 2,048 IDs matched.
All four runs staged and cached 1,907,236,864 bytes with 521 misses.

Commit `284fd858` extends the XMX strip buffer to sparse two- and
four-input batches. Each query owns its selected V rows. The score
kernel writes them in 16-column strips for the subsequent matrix loads.
At 2,048 selected keys and 512 channels this uses 2 MiB per input,
up to 8 MiB in total. The standalone matrix test checks both four and
eight query heads per subgroup against indexed reads with distinct
selections and partial pools of length 1, 2, 3 and 0.

On a padded 4,096-token prompt with MTP on `867f1c94`, extending the
strip buffer to four inputs raised median decode from 86.486 to 87.825
tok/s. All runs reproduced the 512 direct outputs, accepting 309 of
346 proposals. Raising the cap to 8, 16 or 32 reduced prefill from
310.94–311.05 to 300.17–301.96 tok/s. Larger batches keep indexed reads.

We also ran the combined build with MTP on the cold technical document
and checked all outputs against independent direct references. Each
case used a 32,768-position limit and 512 outputs.

| Document input | Prefill, tok/s | Decode, tok/s | Accepted / offered | Matching IDs |
| ---: | ---: | ---: | ---: | ---: |
| 16,384 | 298.23 | 70.582 | 252 / 367 | 512 |
| 32,257 | 299.66 | 75.600 | 267 / 364 | 512 |

These are single cold runs. The difference in acceptance makes the rates
content-dependent. See `benchmarks/b50-limit-72bf4c78/` on the B50 host
(`pools1.log`, `poolhost.log`, `pk32ab.log`, `part32*`, `gatherSweep.log`,
`pgprod1*`, `pgmatrix.log`, `pg-tech-m.tech`).

### Direct router projection and fewer waits during verification

Commit `e416f423` applies the exact high-word check to every eligible
B50 router before planning the cache. Four router rows share an input
in each 256-lane work-group. The final group evaluates the shared gate
with the original FP32 row. The projection checker compares all 257
scores bit for bit with independent FP32 projections. On this model
we saved 40 MiB of resident weights with direct decode and 41 MiB with
MTP, relative to storing all low words.

An A/B/B/A test of the router on `aff8c2f0` yielded direct medians of
59.080 and 59.563 tok/s. Each phase started a new process and generated
48 warm-up outputs followed by two independent 512-output requests.

Commit `80bbb1c0` lets the CPU consume the stream injection factors
after the next projection returns. The in-order queue writes at most
16 of these floats to a dedicated host USM buffer. Scratch growth,
cache eviction and early exits wait before releasing borrowed buffers.
Short router and mixture outputs can also go straight to host USM.

In a six-process sweep on `284fd858` we measured four warm list runs
per mode, in the order A/B/C/C/B/A, with 512 outputs in each run.

| Verification path | Median tok/s |
| --- | ---: |
| A. Separate factor readback | 91.325 |
| B. Deferred factors and host USM router scores | 93.237 |
| C. As above, also write the expert mixture to host USM | 93.455 |

Direct attention alone gained 0.09 tok/s in a separate A/B/B/A run.
All the above requests reproduced the direct IDs. The new combined
build reached 60.074 tok/s on the 41-token question, 59.716 on its
256-token padded version and 59.552 for 512 list outputs. These were
medians of three warm direct requests. Verified MTP reached 93.734
tok/s on the same list (range 93.725–93.898). All three MTP runs
accepted 296 of 354 proposals.

With 250 ms monitoring during the three MTP decode phases, the B50
reported PL2 in 63 of 63 samples. Card power averaged 69.99–70.00 W.
The xe process counters peaked at 14,685,072 KiB of resident VRAM
with zero unbacked KiB sampled. The original `72bf4c78` direct control
measured 50.206 tok/s with the same monitor. Neither power settings
nor model quantization changed.

All three CPU checks, both SYCL projection and GGUF tests, the XMX
rejection and tie cases and the short full-logit comparison passed.
In a separate instrumented MTP build, 254,279,680 emitted FP32 logits
matched `72bf4c78` byte for byte over 512 list, 256 copy and 256 editing
outputs, including 56 blocks with rejections.

Some isolated kernels gave misleading rankings. Substituting individual
Q6_K scale loads for the two packed words dropped direct decode from
59.413 to 55.277 tok/s. Unrolling the short XMX value loop four times
reached 92.772 tok/s against 93.190 on the 4,096-token padded input.
We kept the original kernels. Rebuilding the accepted predictor KV
entries in a batch also failed to improve sustained throughput.
The logs are in `benchmarks/b50-limit-72bf4c78/` (`routerFast-*`,
`late-direct-*`, `late-verify-*`, `lateprod1*`, `base-sensor.measure`,
`late-sensor.measure`, `audit-auditLAT.log`, `q6actual-*`, `vrollab.log`).

### B50 arithmetic calibration and the cost of a direct step

Run the arithmetic check on the idle B50 in the oneAPI environment.

```bash
icpx -O3 -std=gnu++20 -fsycl -DNDEBUG -DTINTERO_SYCL=1 -Isrc tests/sycl_b50_compute.cpp -o /tmp/b50-compute
ONEAPI_DEVICE_SELECTOR=level_zero:gpu /tmp/b50-compute
```

This standalone test runs 4,096 work-groups with 2,048 iterations
per launch. The FP32 vector kernel uses subgroups of 32. The two XMX
kernels use subgroups of 16, load the operands once, accumulate in FP32
or INT32 and store each result once. Every A pattern starts eight rows
after the last one, even for one-row tiles. In a separate diagnostic,
a 32-byte step between one-row A patterns gave incorrect results for
odd patterns on this stack. The padded step passed all comparisons.

The program counts a multiply and an add as two operations. It checks
every output against exact small-integer products on the host. The
table shows median rates from nine warm wall-clock samples including
the final wait. Independent accumulator chains expose instruction
parallelism. All 15 configurations passed on the stock 70 W B50.

| Operation | One chain | Four chains | Eight chains |
| --- | ---: | ---: | ---: |
| FP32 vector, TFLOP/s | 9.47 | 9.74 | 9.76 |
| XMX FP16, 1×16×16, TFLOP/s | 20.72 | 21.21 | — |
| XMX FP16, 4×16×16, TFLOP/s | 68.35 | 70.14 | — |
| XMX FP16, 8×16×16, TFLOP/s | 72.53 | 74.36 | — |
| XMX INT8, 1×16×32, TOP/s | 38.69 | 39.92 | — |
| XMX INT8, 4×16×32, TOP/s | 123.18 | 127.30 | — |
| XMX INT8, 8×16×32, TOP/s | 133.51 | 137.03 | — |

The matrix shapes are M×N×K. The arithmetic loop reuses its operands.
A single-token projection instead streams quantized weights, decodes
the grids and scales, and has only one activation vector. The drop at
M=1 is relevant when considering XMX for experts. The test by itself
cannot predict the speed of a GGUF kernel.

After the 40 MiB router saving in `e416f423`, the earlier direct-step
byte count becomes 2,348,556,288 bytes. At 220.11 GB/s this would take
10.67 ms (93.72 tok/s) with the same streaming assumptions as the
bandwidth calibration above. At 59.552 direct tok/s the logical rate
is 139.86 GB/s. Neither number is a measured DRAM counter or a strict
ceiling. MTP amortizes some reads across several outputs and also
pays for proposals and rejected rows.

The `80bbb1c0` event trace covered 63 direct steps with 788 recorded
events per step. The wide and narrow stream mixers together averaged
2.25 ms of device time, six full Q6_K output chunks 1.97 ms and the
IQ3_S expert gate/up and down projections 1.74 ms. Profiling added
overhead, so compare throughput with event tracing disabled.

A separate cold 76-token algebra prompt reproduced all 512 direct
outputs and 127,139,840 FP32 scores from `72bf4c78` byte for byte with
MTP, including 37 blocks with rejections. Its first cold/warm difference
was output 247. The warm direct run matched its warm reference. The
logs are under `benchmarks/b50-limit-72bf4c78/` on the B50 host
(`cal2.log`, `caldiag.log`, `perf5-direct.summary`, `pengine.log`,
`audit-coldmath.log`, `costall.series`).

### Short Q8 mixer batches on the B50

Commit `453125ac` specializes the 8,192-channel, rank-256 Q8_0 down
projection for one, two and four inputs. Eight 32-lane subgroups share
the four-row tile. A single work-group barrier precedes the original
4, 2, 1 FP32 reduction tree. For two and four inputs, writing the
activated values and the four residual factors directly removes a
separate kernel from each of the 80 mixers. A separate path still
handles other shapes. The resident weight format and size are unchanged.

The same process alternated the reference and the new kernel. Each
mode ran six warm 512-token lists after short warm-ups. Both modes
used the 62-token question, a 2,048-position context, XMX and the
13,824 MiB resident cache. Rates below are medians, in generated
tokens per second after the first token.

| Mode | Previous | Specialized | Mean paired difference |
| --- | ---: | ---: | ---: |
| Direct | 59.558 | 59.865 | +0.311 |
| MTP | 92.958 | 94.027 | +0.963 |

Each MTP run accepted 296 of 354 proposals. Reusing the generic wide
prompt kernel for all three batch sizes hurt direct throughput
(58.730 tok/s in the separate build). We discarded it. Fusing the
routed gate/up and activation for multi-input batches also slowed
MTP. Single-input expert fusion remains enabled.

A clean build measured 60.149 and 59.847 tok/s on the 41- and
256-token questions and 60.026 tok/s over three 512-output lists.
All IDs matched. The short direct logit check and all 254,279,680
emitted FP32 scores across the list, copy and editing requests matched
`72bf4c78` byte for byte. The latter covered 56 partially rejected
blocks and batch sizes 1, 2, 4, 8, 16 and 32. The CPU suite, SYCL
projection and GGUF tests and miniature XMX generation passed. The
projection check now compares every activated value and residual
factor of the two- and four-input mixers with separate kernels.

See `ifd2-d.log`, `ifd2-m.log`, `fdprod2*.log`, `audit-auditFD2.log`,
`tiny-fdprod2.log`, `cwprod1512.log` and `isgiq.log` under
`benchmarks/b50-limit-72bf4c78/` on the B50 host.

### Repeating sustained greedy decode across builds

Use `--sustained` with a prompt long enough to exhaust the requested
output budget. A separate 41-token question warms the weights and
kernels with up to 48 outputs. Each timed request then processes its
entire prompt. An early stop, a reused prefix or different greedy IDs
fails the run. The reference file records the SHA-256 of the rendered
input ID list, the generation limit and all output IDs. Keep the
model, context, warm-up and sampling settings the same across builds.

```bash
prompt='Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
bench=(.venv/bin/python -m tools.sycl_decode_bench --sustained --prompt "$prompt" --tokens 1536 --runs 2)
"${bench[@]}" --exe "$stable" --write-reference /tmp/b50-1536.json
"${bench[@]}" --exe "$candidate" --reference /tmp/b50-1536.json
"${bench[@]}" --exe "$candidate" --mtp --reference /tmp/b50-1536.json
```

Set `stable` and `candidate` to the two executables. These runs used the
62-token list request, the 2,048-position B50 preset, XMX and 13,824 MiB
of cache on the stock card. Each decode interval covers 1,535 outputs
after the first token. All 1,536 IDs matched on both repetitions of
each build. MTP accepted 897 of 1,071 proposals each time.

| Build and path | Run 1 (tok/s) | Run 2 (tok/s) | Median (tok/s) |
| --- | ---: | ---: | ---: |
| `72bf4c78` direct | 47.242 | 49.521 | 48.382 |
| `453125ac` direct | 58.838 | 58.665 | 58.751 |
| `453125ac` MTP | 93.454 | 93.555 | 93.504 |

The two reference runs varied by 2.28 tok/s. The list is particularly
predictable for MTP. Use the multilingual tasks as well when comparing
proposal policies. The files on the B50 host are `hot-1536.json` and
`hot-1536-{control,fd2,fd2m}.log` under `benchmarks/b50-limit-72bf4c78/`.
Run `python3 -m unittest tools.test_sycl_decode_bench` for the
comparison and error-path tests without a GPU.

### Reusing accepted target scores for MTP proposals

With automatic `--mtp`, the proposal head starts with 16,384 rows on
the resident 2,048-wide Q6_K configuration. To the recent IDs it adds
up to 16 winners of 1,024-row target tiles outside this prefix, in
descending score order with lower IDs first on ties. The existing
128-page cap, chunk boundaries and 256-row page size still apply.
Only the row that supplied the last emitted target ID can contribute.
A request reset clears the snapshot. The target still searches all
248,320 rows. Direct decode and explicit `--mtp-vocab` keep their
previous behavior.

The table reports total decode steps divided by total decode time
for 512 outputs per prompt. Each prompt ran all four policies in
one warm engine with varying order. The first eight prompts covered
lists, prose, code, math, JSON, science and Chinese. The other nine
included Japanese, Russian, French, Catalan, Spanish, Chinese, C++,
SQL and YAML. All 34,816 output IDs matched the direct references.

| Prefix rows | Extra tile winners | First 8 (tok/s) | Held-out 9 (tok/s) |
| ---: | ---: | ---: | ---: |
| 24,576 | 0 | 80.496 | 74.504 |
| 24,576 | 16 | 81.751 | 75.277 |
| 16,384 | 16 | 81.796 | 75.522 |
| 16,384 | 24 | 81.433 | 74.920 |

The selected policy improved the geometric means by 1.71% and 1.42%.
It accepted 1,989/2,615 and 1,936/2,700 proposals respectively. The
clean build generated the 512-token list at 95.719, 95.717 and 95.702
tok/s with 296/346 proposals accepted in each run. These figures
depend on the prompt.

The CPU suite, SYCL projection and GGUF tests and miniature XMX
generation passed. A separate instrumented build reproduced all
254,279,680 emitted FP32 scores from `72bf4c78` byte for byte on the
list, copy and edit requests, including 52 blocks with rejections.
See `tpc.paired`, `tpd.paired`, `tpv-list.log` and `audit-auditTP.log`
under `benchmarks/b50-limit-72bf4c78/` on the B50 host.

### Varying B50 work-group sizes

Run `/tmp/b50-compute --sweep` after the arithmetic check above.
The sweep keeps 4,096 independent subgroups and tests 1, 2, 4, 8, 16
and 32 subgroups per work-group. Each XMX tile uses either two or four
independent accumulators. The FP32 vector kernel uses eight. The B50
passed all 102 numerical checks and the 15 default configurations.

| Tile rows M | XMX FP16, TFLOP/s | XMX INT8, TOP/s |
| ---: | ---: | ---: |
| 1 | 21.20 | 39.94 |
| 2 | 39.85 | 73.37 |
| 4 | 70.18 | 127.33 |
| 8 | 74.02 | 137.08 |

Each cell is the highest median in the sweep. Four chains reached
every reported XMX peak. The FP32 vector medians ranged from 9.70 to
9.76 TFLOP/s. With four chains and M=8 the range was 73.68–74.02
TFLOP/s for FP16 and 136.68–137.08 TOP/s for INT8. More subgroups did
little for this register-resident loop. Increasing M from one to four
had a much larger effect. The model still uses its original GGUF
quantizations and full FP32 target scores.

The B50 host returned `ZE_RESULT_ERROR_INSUFFICIENT_PERMISSIONS` for
Sysman memory and PCIe bandwidth counters. The byte counts in this
document remain estimates. No access settings or power limits changed.
Raw timing samples are summarized in `calsweep-one.log` and
`calsweep.log` under `benchmarks/b50-limit-72bf4c78/`.

### Short sparse XMX strips at 4K and 32K

The B50 path for one to four queries uses 32-bit offsets and a fixed
loop over 128 strips of 16 keys. It only applies to the gathered
2,048-key region with 16 query heads, two KV heads and 256 channels
per head. The four-way unroll keeps the two FP16 components and the
order of the FP32 matrix accumulations. Partial pools still use the
same tail loop. Other geometries keep the variable-size path.

Each cell below is the mean of two warm 512-output requests in a
32,768-position process. The inputs have synthetic padding. At 4K
we also tried interchanging four- and eight-head tiles in the same
process. At 32K the order was ABBA for direct and BAAB for MTP.

| Prompt IDs | Path | Variable bounds (tok/s) | Fixed bounds (tok/s) |
| ---: | --- | ---: | ---: |
| 4,096 | Direct | 56.665 | 57.461 |
| 4,096 | MTP | 95.588 | 96.325 |
| 32,257 | Direct | 56.464 | 57.100 |
| 32,257 | MTP | 87.806 | 88.694 |

With the tile heights interchanged, the 4K results were 57.345 and
96.283 tok/s. All twenty requests reproduced their reference IDs.
MTP accepted 320/361 and 290/339 proposals on the two inputs. The
32,257-token input uses the entire 32K context after the last decode
step. See `vf4k-d.log`, `vf4k-m.log`, `vf32-d.log`, `vf32-m.log` and
the corresponding `*-0.engine` mode logs in
`benchmarks/b50-limit-72bf4c78/` on the B50 host.

The miniature eight-head test also exposed an unnecessary scalar
fallback when attention is wider than all residual streams together.
In `69d14275` the resident path waits for the Q, K and V readers
before growing the input buffer if needed. CPU CTest passed 3/3 and
GPU CTest passed 4/4. The standalone matrix check compared indexed
and gathered values at 256 keys with four queries and at 2,048 keys
with one, two and four queries.

The short, sparse and cold 4K captures matched all 31,784,960 FP32
scores from `72bf4c78` byte for byte. The cold 4K output differs from
the warm service reference, as in the original build. Compare the
same warm-up state. See `widebase-gpu.log`, `widevf-gpu.log`,
`widevf-matrix.log` and `widevf-4096.log` in the same directory.

### Verifying two proposals in a three-input batch

The automatic B50 MTP path now evaluates the current token and two
proposals together when the second margin is at least 2 and below 5.
The first margin must reach 3 to request the second proposal. Below 1
the target steps directly. Other cases still verify one or three
proposals. Explicit vocabulary settings retain their previous policy.
Only verification takes an exact three-input chunk. Ordinary prompt
chunks still use powers of two.

Each prompt ran the policies in varying order with a fixed set of 512
reference IDs. The aggregate divides the total number of decode steps
by the sum of decode times. The geometric mean gives equal weight to
each prompt's relative speed.

| Set | Previous aggregate | New aggregate | Geometric mean gain | Accepted / offered, new |
| --- | ---: | ---: | ---: | ---: |
| 8 prompts | 80.784 tok/s | 82.186 tok/s | 1.65% | 2,012 / 2,647 |
| 9 held-out prompts | 74.300 tok/s | 75.190 tok/s | 1.02% | 1,986 / 2,765 |

A more aggressive policy accepted 2,036 of 2,807 proposals on the
first set but averaged 80.636 tok/s. All runs reproduced the direct
IDs. The selected build generated the 512-token list at 98.226,
97.869 and 97.972 tok/s with 300 of 353 proposals accepted each time.

The projection, mixer, recurrent replay and sparse value tests now
cover three inputs. All three CPU and four GPU tests passed, as did
the standalone XMX matrix checks and miniature MTP rejection and tie
tests. The list, copy and edit audit matched 254,279,680 FP32 target
scores byte for byte against `72bf4c78` with 54 rejected or partially
accepted blocks across the three requests. See `tri2a.paired`,
`tri2b.paired`, `triwide-list.log` and `audit-auditTRv3.log` under
`benchmarks/b50-limit-72bf4c78/` on the B50 host.

### Interleaving Q8_0 blocks in the shared expert

The B50 cache now stores the codes of four consecutive Q8_0 blocks
in a word per lane within each shared expert row. The original FP16
scales follow the codes. Each subgroup reads adjacent words, keeps
the original channel order and reduces the same 32 partials. The
gate and up projections share their activation loads. The layout
covers 2,048×512 and 512×2,048, leaves pinned weights alone and costs
the same number of bytes as GGUF.

We tested the change on two builds of the engine. Each comparison
ran four processes in ABBA or BAAB order. Every process warmed up on
the 41-token question and then generated the 512-token list twice.
All 32 lists matched the direct IDs. The table gives the median of
four timed decodes per configuration.

| Build | Path | Original Q8_0 (tok/s) | Interleaved (tok/s) |
| --- | --- | ---: | ---: |
| `453125ac` with the scratch fix from `69d14275` | Direct | 59.645 | 60.032 |
| Same control | MTP | 94.534 | 94.879 |
| `e8a06b49` | Direct | 60.182 | 60.537 |
| `e8a06b49` | MTP | 96.090 | 96.523 |

The projection checker compares both directions for every supported
batch and the fused activation for one to four inputs. GPU CTest
passed all four tests. The short and sparse captures matched all
19,865,600 reference scores bit for bit. See `shq-d-*`, `shq-m-*`,
`shtr-ab-*`, `shtr1-gpu.log` and `check-shtr1.log` under
`benchmarks/b50-limit-72bf4c78/` on the B50 host.

### Expanding IQ signs during expert preload

IQ3_S and IQ2_S already store four rows together on the B50. For
each lane, transpose the four sign bytes once when loading the
experts. Each group of four magnitudes now gets its signs by
shifting a word and masking one bit per byte. IQ2_S puts the sign
word next to four one-byte indices in the same eight-byte load.
Neither the GGUF representation nor the device allocation changes.

The Intel BMG offline disassembly of the IQ3_S SwiGLU kernel had
106 `mul` and zero `macl` instructions after this change, down from
138 and 32. These are static instruction counts. The following
throughputs use the regular Level Zero JIT and the same 41-token
warm-up and two 512-token list generations in each ABBA process.

| Control | Path | Original signs (tok/s) | Transposed signs (tok/s) |
| --- | --- | ---: | ---: |
| `c2e50e5a` | Direct | 60.171 | 60.287 |
| `c2e50e5a` | MTP | 94.967 | 95.768 |
| `7958ba1b` | Direct | 60.678 | 60.987 |
| `7958ba1b` | MTP | 96.478 | 96.964 |

All 32 lists matched. The short and sparse checks matched all
19,865,600 reference logits. A separate capture for the list,
copy and edit prompts matched all 254,279,680 committed scores
from `72bf4c78` bit for bit, including runs with 54 rejected
continuations. CPU CTest passed 3/3 and GPU CTest passed 4/4.
The logs are `sbitab-*`, `sbsh-ab-*`, `check-sbsh1.log`,
`sbsh1-{cpu,gpu}.log` and `audit-auditSBv3.log` under
`benchmarks/b50-limit-72bf4c78/` on the test host.

### Keeping the eight expert IDs and mixture coefficients in registers

The single-token IQ kernels select one of eight captured IDs with
constant indices. The 2,048-channel mixture also selects the eight
weights for each token at constant indices, for up to four tokens.
For IQ3_S the Intel BMG offline binary reported zero private bytes
for the fused gate and up, the eight-route down projection and the
specialized mixture. The previous kernels reported 2,048, 3,072 and
2,560 bytes respectively for one input. These are compiler metadata,
not measurements of DRAM traffic.

A first version unrolled the mixture with ordinary multiply-adds.
Its 512 greedy IDs matched, but the BMG compiler reversed the first
two products and the logits changed. The accepted version uses
explicit FP32 FMA in route order. A regression test constructs binary
fractions with denominator 65,536, evaluates each multiply-add in
double and rounds once to float. This also avoids relying on the host
compiler to fuse a reference expression.

Both runs below used the same list, 41-token warm-up, two 512-output
generations per process and the regular JIT. Each cell is a median
over four generations. The second run moved the mixture to the
projection library for direct testing and reversed the order.

| Order | Path | `2cba2435` (tok/s) | Constant indices (tok/s) |
| --- | --- | ---: | ---: |
| ABBA | Direct | 60.240 | 60.879 |
| ABBA | MTP | 96.243 | 96.975 |
| BAAB | Direct | 60.918 | 61.087 |
| BAAB | MTP | 97.108 | 97.423 |

All 32 lists matched. CPU CTest passed 3/3 and GPU CTest passed
4/4 including XMX. Both builds reproduced the short and sparse
captures and all 254,279,680 committed logits from the separate
list, copy and edit check bit for bit. See `ord-ab-*`, `fma-ab-*`,
`ordered1-{cpu,gpu}.log`, `check-ordered1.log`, `audit-auditORDv3.log`
and `audit-auditFMAv3.log` in `benchmarks/b50-limit-72bf4c78/`.

### Verifying four high-confidence MTP proposals

The adaptive B50 path can verify the seed and four proposals together.
It requests the fourth proposal only if the second and third margins
both reach 13 and at least five output positions remain. Explicit
`--mtp-vocab` and direct decode keep their earlier behavior. Prompt
lookup still has its own limit of 32. The target checks every proposed
token with the complete vocabulary, commits the accepted prefix and
returns one more target token.

Five-input verification shares the Q8_0 mixers, dense projections,
sparse XMX value strips and routed projections. A group can still hold
at most four slots. A fifth occurrence of the same expert starts a
new group. The recurrence test covers all five possible prefix lengths.

The numbered list ran at 96.971 tok/s for up to three proposals and
107.607 tok/s for up to four, with 300/353 and 337/389 proposals accepted.
These are medians of two 512-output requests per setting in a warmed
process. A separate sweep tried seven policies for a sixth input.
Their medians ranged from 103.084 to 105.857 tok/s against 106.011
for five. The sixth input stays disabled.

The following tests alternated the order of the settings by prompt.
Rates divide the total number of decode steps by total decode time.
The percentage uses the geometric mean of the per-prompt speed ratios.

| 512 outputs per prompt | Up to three (tok/s) | Up to four (tok/s) | Geometric change |
| --- | ---: | ---: | ---: |
| Eight development prompts | 82.599 | 83.965 | +1.98% |
| Nine held-out prompts | 76.129 | 77.343 | +1.65% |

All 17,408 outputs in these two settings matched the direct controls.
The held-out set also tested a margin of 10. Its aggregate rate was
76.738 tok/s. The list alone overstates the gain on free-form prose.

A clean build with the stock power limit, XMX, the resident cache and
a separate 48-output warm-up gave the following list results. The
long inputs use padding. Each run checked all 512 output IDs against
`72bf4c78`. In the last row, 32,257 input tokens and 511 decode steps
fill the 32,768 positions.

| Input | Runs | MTP tok/s | Accepted / offered per run | Peak Xe resident KiB |
| ---: | ---: | ---: | ---: | ---: |
| 62 | 3 | 107.595 | 337 / 389 | 14,652,328 |
| 16,384 | 1 | 102.091 | 342 / 398 | 15,531,668 |
| 32,257 | 1 | 99.268 | 335 / 391 | 15,531,672 |

The card reported PL2 in all 40 interior decode samples of the two
long runs. Xe reported equal totals for allocated and resident VRAM
at each of those samples. CTest passed 3/3 on CPU and 4/4 on GPU.
The standalone XMX checks passed for sparse batches of one to five.
Short and sparse logit captures matched bit for bit.
The 512-output list and two 256-output copy and edit requests matched
all 254,279,680 emitted FP32 scores from `72bf4c78` byte for byte,
including 51 blocks with rejections.

See `ifth1.log`, `isix1.log`, `five-{check,held}.paired`,
`q5-sensor-m-*.measure`, `quint1-{gpu,matrix}.log`, `quint2-cpu.log`
and `audit-auditQ5v5.log` in `benchmarks/b50-limit-72bf4c78/`.

### Sharing Q6_K vocabulary reads across verification inputs

On BMG G21 one 32-lane subgroup can handle four consecutive rows of
the 2,048-channel output projection for two to five inputs. All inputs
reuse the unpacked weights. Three or more inputs use 256 GRFs. The
last tile of a 39,945-row cache entry overlaps the preceding tile and
only writes the previously uncovered rows. The allocation size and
the single-input path stay unchanged.

In the 384-output sweep, the median time for projecting the full
vocabulary in a five-input block fell from 3.642 to 2.965 ms. Four
runs per setting gave 107.000 and 109.532 tok/s for the control and
selected setting. All five settings reproduced the 7,680 IDs in total.

A separate ABBA comparison used two 512-output lists per process after
a 48-output warm-up. These medians cover four lists per cell.

| Mode | `c97f3382` (tok/s) | Four-row projection (tok/s) |
| --- | ---: | ---: |
| Direct | 61.2165 | 61.4640 |
| Verified MTP | 106.9995 | 109.5525 |

The MTP increase was 2.39%. Both builds accepted 337 of 389 proposals
on each list. The direct figures are a control for run-to-run variation.
The CPU and GPU suites passed 3/3 and 4/4 including XMX. The Q6_K
test checks every tail length, the guard immediately after the output,
and bitwise equality to independent single-input projections.
The short and sparse captures matched. A separate list, copy and edit
test matched 1,024 IDs and 254,279,680 FP32 logits byte for byte
against `72bf4c78` with 51 blocks containing rejections.

See `iqwt.log`, `qwr-ab-*.log`, `qwprod2-{cpu,gpu}.log`,
`check-qwprod2.log` and `audit-auditQWv5.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Cold technical documents with five-input verification

These measurements use `c97f3382`, before the four-row Q6_K change.
We froze the document, chat input and reference outputs separately
for each length. The query asks for a Spanish summary of technical
limitations with units and figures. The text comes from the earlier
snapshot of the Intel, API, benchmark and Qwen4 guides. Every run used
a fresh engine, XMX, a 13,824 MiB cache, a 32,768-position limit and
a short warm-up. The cold read hint only applied to the private PLE
file used by this test.

| Input | Mode | Prefill (tok/s) | Decode (tok/s) | Accepted / offered | IDs matched |
| ---: | --- | ---: | ---: | ---: | ---: |
| 16,384 | Direct | 293.28 | 56.643 | — | 512 |
| 16,384 | MTP | 287.67 | 79.083 | 267 / 367 | 512 |
| 32,257 | Direct | 291.89 | 57.094 | — | 512 |
| 32,257 | MTP | 288.03 | 84.179 | 284 / 363 | 512 |

Each cell is one cold run. The two continuations differ, including
their proposal acceptance rates. The `72bf4c78` direct controls ran at
44.505 and 44.588 tok/s on these same inputs. See `ref.tech`,
`q5cold-d.tech`, `q5cold-m.tech` and `technical.py` in
`benchmarks/b50-limit-72bf4c78/` on the B50 host.

### Fusing the Q8_0 output of the four-stream mixer

For two to five inputs on BMG G21, one subgroup computes all four
packed Q8_0 gates for the same channel. The first lanes take one
input each and fold the gates into the residual in stream order with
FP32 FMA. This removes one kernel and the intermediate 8,192 floats
per input per mixer. It keeps the original reduction order and leaves
the single-input path alone.

We compared against `225c50a9` in ABBA order. Each process warmed up
with 48 outputs and generated two 512-token lists. The median MTP
rate rose from 110.694 to 111.683 tok/s (+0.89%). All eight lists
matched the reference. The projection checker now compares the fused
output bit for bit with a separate gate projection and fold at all
four batch sizes. CPU CTest passed 3/3 and GPU CTest passed 4/4
including XMX. Short and sparse captures matched, and a separate
instrumented build matched all 254,279,680 direct FP32 logits
across the 512-output list, 256-output copy and 256-output edit
cases. They included 51 blocks with rejections.

See `mup-ab-*.log`, `foldM1-{cpu,gpu}.log`, `check-foldM1.log` and
`audit-auditFupv5.log` under `benchmarks/b50-limit-72bf4c78/`.

### Decode traffic and arithmetic at 32K and 2K

Two diagnostic builds use `225c50a9` before the Q8_0 gate fusion.
The event trace used 32,257 input tokens and 512 outputs. Both direct
and MTP reproduced their 512 direct reference IDs. In direct decode,
169 profiled steps averaged 808 device events and 15.20 ms of device
time. The full vocabulary took 2.04 ms, both stream mixer projections
2.22 ms, the IQ3_S expert projections 1.73 ms and the tiled attention
score and value gather 0.41 ms. In 20 five-input verification blocks,
the IQ3_S projections took 4.46 ms and tiled attention scoring and
gathering took 1.42 ms per block, including auxiliary predictions.
Event tracing adds overhead. Its times serve to rank kernel costs.

We also counted the work requested by the engine without timing
individual kernels. Each run warmed up separately and used the
62-token list in a 2,048-position context with 512 outputs. Counts
exclude the first output and include the predictor and rejected rows.
We count one set of matrix bytes per projection tile, once per group
of routed columns for IQ experts, plus reads and writes of the FP32
recurrent matrix. The dot count uses two operations per weight per
input, even when several inputs share a weight read.

| Per emitted decode token | Direct | Verified MTP |
| --- | ---: | ---: |
| Projection and recurrent matrix bytes | 2,348,556,288 | 996,535,025 |
| Of which routed expert bytes | 378,404,864 | 252,737,099 |
| Of which full target vocabulary bytes | 417,177,600 | 142,052,647 |
| Dot product operations, billions | 6.622 | 7.619 |
| Two warm runs, tok/s | 60.647, 60.549 | 108.095, 108.238 |
| Logical bandwidth, GB/s | 142.43, 142.20 | 107.72, 107.86 |
| Dot products, TFLOP/s | 0.402, 0.401 | 0.824, 0.825 |

At 337 accepted proposals out of 389, the grouped path evaluated
15.0% more dot product operations while requesting 57.6% fewer
matrix bytes per emitted token. Grouping by expert accounted for
252.7 MB per output versus 429.0 MB if the same routed rows had been
read independently. Acceptance and expert reuse vary with the text.

These logical counts exclude KV traffic, activations, dequantization
work, nonlinearities and hardware cache behavior. Multiplying by
throughput gives a workload rate. Comparing it with the standalone
read or arithmetic test cannot establish a hardware token-rate limit.
See `tmq32-{d,m}.summary`, `bq6.summary`, `tbytes2.py` and the
`timeQ8` and `traffic1` sources in `benchmarks/b50-limit-72bf4c78/`.

### Choosing a fourth MTP proposal from two margins

In adaptive mode only, add half of the second tile margin (capped
at 18) to the third. A sum of at least 11 makes one more proposal
worth testing. The third margin must therefore reach at least two.
The remaining output budget, full-vocabulary target, greedy selection
and acceptance checks are unchanged.

A paired experiment against the two independent thresholds of 13
used the kernels from `225c50a9`. Each prompt ran for 512 outputs.
Rates divide all decode intervals by total decode time. The last
column is the geometric mean of the per-prompt speed ratios.

| Prompt set | Before, tok/s | After, tok/s | Mean change |
| --- | ---: | ---: | ---: |
| Eight development prompts | 85.272 | 85.611 | +0.53% |
| Nine held-out prompts | 78.050 | 79.031 | +1.49% |

The policy accepted 2,049 of 2,866 held-out proposals, up from
2,005 of 2,788. All 8,704 output IDs matched direct decode. The
62-token list alone was nearly flat in a separate A/B/B/A test of
the clean builds, with four-run medians of 109.679 and 109.734 tok/s.
CPU passed 3/3 and GPU passed 4/4 including XMX. All 254,279,680
emitted target scores and 1,024 IDs in the list, copy and edit
audit matched `72bf4c78` exactly, including 51 blocks with rejections.

See `pfast-{ser,held}.paired` (modes 0 and 2), `joint-ab-*.log`,
`jointA-{cpu,gpu}.log` and `audit-auditJv5.log` under
`benchmarks/b50-limit-72bf4c78/`.

### Sharing the output head and replaying accepted MTP rows

For two to five verification inputs, the unmerged four-stream
output head can project the normalized rows together. Activation
and folding keep the scalar stream order. The auxiliary KV replay
can also share projections for supported counts of accepted inputs.
It skips a previously consumed seed and restores only the committed
prefix from the target residuals. Prompt lookup still replays the
seed. Three replay inputs use two projections of eight and four
streams, avoiding an unsupported twelve-stream batch.

On the 62-token list, an instrumented version reduced median head
time from 0.338 to 0.125 ms and replay from 0.524 to 0.307 ms over
272 five-row blocks per mode. A clean A/B/B/A against `225c50a9`
with the same margin policy on both sides measured 109.971 and
110.485 tok/s (medians of four warm 512-output runs per version). Each run
accepted 337 of 389 proposals. The experiment isolates this change
from the subsequent mixer and margin changes.

One earlier variant preserved the IDs but changed 27,294,425
target scores by up to 1.91e-6 and was discarded. The retained
version matched all 254,279,680 FP32 target scores and 1,024 IDs
against `72bf4c78` for the list, copy and edit cases. CPU passed
3/3 and GPU passed 4/4 including XMX.

See `ibatchhd.engine`, `mcost5.py`, `hfold-ab-*.log`,
`foldQ1-{cpu,gpu}.log`, `audit-auditHPv5.log` and
`audit-auditFQv5.log` under `benchmarks/b50-limit-72bf4c78/`.

### Finer B50 draft pages and clustered token IDs

Keep the 16,384-row prefix. Cover recent token IDs and up to 64
winners from the last committed target row with 16-row pages. When
at least 30% of a history of four or more tokens falls in the same
16K interval above the prefix, sample pages throughout that interval
as well. The earliest interval wins a tie. Deduplicate pages, respect
matrix chunk boundaries and cap the extra work at 32,768 vocabulary
rows as before. These rows affect only the proposal. Each target
still scores all 248,320 tokens.

Paired runs on `225c50a9` isolated this policy from the margin change.
Each prompt used 512 outputs. Both settings matched the same 8,704
direct IDs. Aggregate rates use total decode time. The geometric
means give equal weight to each prompt.

| Prompt set | 256-row pages, tok/s | 16-row pages, tok/s | Mean change |
| --- | ---: | ---: | ---: |
| Eight development prompts | 85.434 | 86.646 | +1.41% |
| Nine held-out prompts | 78.274 | 78.843 | +0.89% |

Individual changes ranged from −2.18% for Russian to +2.86% for SQL.
A separate A/B/B/A kept the new margin rule on both sides. Four warm
512-output list runs per version gave medians of 109.917 and 110.592
tok/s, with 338/397 and 339/401 proposals accepted. CPU passed 3/3,
GPU passed 4/4 including XMX. Tests cover chunk boundaries, ties in
target tiles, the exact 30% threshold, repeated IDs and the page cap.
All 1,024 IDs and 254,279,680 target scores matched `72bf4c78` for the
list, copy and edit audit, including 54 blocks with rejected proposals.

See `cluster-{ser,held}.paired` (modes 0 and 1), `local-ab-*.log`,
`localA-{cpu,gpu}.log` and `audit-auditLAv5.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Sharing IQ3_S and IQ2_S tables in direct SwiGLU

On BMG G21, a 512-lane work-group now stages one IQ grid for
16 subgroups of the fused single-input gate and up projection.
Each subgroup retains ownership of its four rows. The decode
layout, signed codes, FP32 accumulator order and cache size stay
unchanged. Down projections and grouped verification continue to
use the original tables.

We alternated kernels at matched output positions inside the same
engine, rotating the order over repeated warm requests. The first
experiment measured 60.497 to 60.762 tok/s for gate and up alone.
Staging only the down table instead cost 24.7 µs per step. A second
test of just the retained change ran twelve 512-output requests.
The combined rates from all 3,066 paired steps were 60.626 and
61.218 tok/s. After skipping the first nine positions and excluding
pairs outside 70–130% of the median time, the 3,012 remaining
pairs saved a mean of 159.8 µs per step.

The size of the gain depends on the run. Separate A/B/B/A processes
against `225c50a9` measured 61.493 and 61.411 tok/s direct, and
109.184 and 109.069 with MTP, within the variation between starts.
All IDs matched. CPU passed 3/3, GPU passed 4/4 including XMX. All
254,279,680 target scores and 1,024 IDs matched `72bf4c78` for the
list, copy and edit requests.

A separate ten-way experiment on short grouped routes showed no
gain from sorting by expert ID or group size or from compressing
the route table. Passing 40 packed entries as kernel arguments
added 1.60–2.01 ms per verification block across the tested forms.

See `igst-d.summary`, `gridsure-d.summary`, `iqgate-ab-*.log`,
`grid1q-{cpu,gpu}.log`, `audit-auditGQv5.log` and `routes40.summary`
in `benchmarks/b50-limit-72bf4c78/`.

### Reusing recurrent inputs across two state rows

During prefill and verification on BMG G21, each 32-lane subgroup
updates two adjacent rows of the same head. Both rows read the same
query, key and controls. Each keeps its original FP32 accumulation
order and reduction tree. The state still has the same layout. Replay
of a committed prefix follows the same row grouping. Single-token
updates and other devices retain a single row per subgroup.

A standalone state update fell from 28.39 to 19.65 µs for eight
positions and from 868.12 to 527.06 µs for 256. In a separate
experiment alternating the one-, two- and four-row paths at matched
output positions, the two-row variant saved 121.8 µs per verification
block on average across 680 retained pairs of 696. Four rows gave
essentially the same saving. We kept two to limit register use.

We isolated this change on `dbb7b9a5` with XMX and MTP enabled and
four warm 512-output requests per version and prompt. The 4K case
pads the list prompt. These are medians in tokens per second.

| Measurement | One row | Two rows |
| --- | ---: | ---: |
| Decode after 62 inputs | 110.338 | 111.241 |
| Prefill of 4,096 inputs | 303.455 | 306.610 |
| Decode after 4,096 inputs | 109.429 | 109.739 |

All 8,192 generated IDs matched. A separate audit of the list, copy
and edit prompts reproduced all 1,024 IDs and 254,279,680 FP32 target
scores from `72bf4c78`, including 51 blocks with rejections. CPU
passed 3/3 and GPU passed 4/4 including XMX. The architecture check
is now inline so the standalone kernel tests can use it too.

See `rwprompt.log`, `rw-v5.summary`, `r2-ab-m-*.log`, `r2-pp.log`,
`recur2-{cpu,gpu}.log` and `audit-auditR2v5.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Measuring the rate delivered to the client

Repeat `--window N` to report minimum, median and maximum rates
over all overlapping intervals of N decode steps in each timed
request. The client uses its own monotonic clock when it receives
each token ID. Prompt progress and warm-up tokens are excluded.
The main median continues to use engine decode time.

For example, reuse the 1,536-output command and reference above.

```bash
"${bench[@]}" --exe "$candidate" --mtp --reference /tmp/b50-1536.json \
    --window 128 --window 256 --window 512
```

A 512-step window spans 513 timestamps. With 1,536 outputs this
gives 1,024 overlapping observations. They share most of their
tokens, so use separate requests to measure run-to-run variation.
Short windows are sensitive to MTP bursts and host scheduling.
The tool reports an unavailable window when generation ends too
soon or the clock cannot resolve every interval.

### The IQ4_XS scale grid in shared local memory

On BMG G21, a 512-lane work-group now copies the 1,024 FP32 table
entries once and shares them among 16 subgroups. The single-token
path processes two rows per subgroup and unrolls four blocks.
For two or three inputs it processes four rows and uses 256 GRFs.
Other batch sizes and incomplete work-groups retain the old kernels.

For a 2,048 by 12,288 projection, one input fell from 97.71 to
85.52 µs and two inputs from 115.69 to 99.03 µs. At five inputs
the four-row variant cost 174.14 µs against 145.76 µs, so extending
it across the whole verification range would lose throughput.

With kernels rotated across matching positions, 1,506 of 1,533
direct pairs passed the same warm-up and outlier filter as the IQ3_S
test. The mean saving was 129.1 µs per step. On `dbb7b9a5`, separate
A/B/B/A processes with four warm 512-output requests per version
and path measured a median of 61.112 to 61.837 tok/s direct and
109.856 to 110.118 tok/s with MTP. The gain was mainly in direct
decode. All 8,192 IDs matched.

CPU passed 3/3 and GPU 4/4 including XMX. The projection tests now
cover both a full four-row tile and a matrix that tiles only on the
two-row path. The list, copy and edit audit matched all 1,024 IDs
and 254,279,680 FP32 target scores against `72bf4c78`.

See `sli4.log`, `sliq-{d,m}.summary`, `sl-ab-*.log`,
`slimA-{cpu,gpu}.log` and `audit-auditSLv5.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Short sparse attention at the 32K boundary

For 16 query heads, two KV heads of width 256 and 512 selected
four-token pools, the complete selection has 2,048 positions. Up to
three more keys form a causal tail. The BMG G21 XMX path now uses
32-bit offsets in score and gather for this shape up to position
32,768 and at most five query rows. Each softmax lane keeps its
16 full scores in registers, then handles the tail in the original
order. It still writes the FP16 high part and FP16 correction.
All other shapes use the general path.

With a 4,096-token padded prompt, rotating kernels across repeated
512-output requests gave 58.465 to 58.932 tok/s direct and 106.266
to 107.043 with MTP. At matched positions the mean savings were
136.9 µs per direct step and 212.0 µs per verification block after
filtering. We also compared separate processes with 32,257 inputs
and 512 outputs on `225c50a9`. The two control runs measured 57.906
and 58.173 direct tok/s. The two candidate runs measured 58.231
and 58.681. All four runs used the full 32,768 positions, reproduced
the same IDs and staged 1,865,293,824 bytes without eviction.

Across prompts of 2,044 and 4,096 tokens, all 320 IDs and 79,462,400
emitted scores matched `72bf4c78` byte for byte, including 20 blocks
with rejections. CPU passed 3/3 and GPU 4/4. The standalone XMX test
also matched gathered and ordinary values for one through five query
rows. The cold 4K full-logit dump matched the cold reference. Its
known difference from a second warm request remains.

See `satsa-{d,m}.summary`, `sat32-d.log`, `audit-auditSATv5.log`,
`satprodA-cpu.log`, `satprodB-gpu.log` and `check-satprodB.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Checking both MTP scheduling changes together

The same process alternated the old and new vocabulary pages and
fourth-proposal rule, with identical target kernels. Each prompt
produced 512 IDs. All 8,704 IDs per setting matched direct greedy
decode. Fourteen of 17 prompts ran faster. The largest gain was
5.00% for science. The Russian prompt slowed down by 6.28%, and
the two Chinese prompts lost 1.34% and 2.41%.

| Prompts | Before, tok/s | Combined, tok/s | Geometric mean change | Accepted / offered, combined |
| --- | ---: | ---: | ---: | ---: |
| 8 development | 86.680 | 88.059 | +1.70% | 2,116 / 2,839 |
| 9 held out | 78.223 | 79.336 | +1.73% | 2,053 / 2,937 |

The rates use total elapsed decode time, excluding the first token
of each request. The geometric mean gives equal weight to each
prompt. A single paired pass measures workload sensitivity. Use
repeated runs of the same workload to resolve small kernel gains.

See `pol-both-{dev,held}.paired` in
`benchmarks/b50-limit-72bf4c78/`.

### Longer prompt continuations in greedy decode

Literal copies can use a longer verification batch after repeated
target confirmation. With eight matching IDs we start with eight
rows, then permit 16, 32, 64 and 128 after runs of 8, 40, 72 and 136
confirmed positions. A rejection resets the run. The ordinary MTP
limit stays at four proposals. Recurrent layers grow only the
inactive window, retaining the preceding convolution taps and
updates until the next batch has read them.

In a paired sweep of the copy and edit requests, increasing the cap
from 32 to 128 gave 146.253 to 149.820 aggregate tok/s. All 1,770
IDs per setting matched. The copy accounted for nearly all of the
gain. Earlier growth cost more on edits with rejected continuations.

| Input tokens | Outputs | Accepted / offered | MTP tok/s | Peak Xe resident KiB |
| ---: | ---: | ---: | ---: | ---: |
| 497 | 416 | 403 / 403 | 218.788 | 15,114,000 |
| 32,353 | 416 | 403 / 403 | 208.168 | 15,928,784 |

These are literal copy requests, two runs at 497 and one at
32,353 after warm-up. The longer prompt fills a 32,768-position
context. Xe reported zero missing KiB. All 1,248 output IDs matched
the corresponding direct runs of `72bf4c78`.

The copy, edit and list audit matched 1,344 IDs and 333,742,080 FP32
scores byte for byte, including 67 blocks with rejected proposals.
CPU passed 3/3 and GPU 4/4 with XMX. Tests now exercise one row kept,
one row rejected and full acceptance at widths 64 and 128.

See `copypolicy.paired` (0 and 2), `cplong-mem-*.log`,
`audit-cpl-replay.log` and `cplongA-{cpu,gpu}.log` under
`benchmarks/b50-limit-72bf4c78/`.

### Interleaving four Q6_K output rows without expanding the cache

The 2,048 by 248,320 vocabulary consumes 417,177,600 bytes. Each
64 MiB slice packs complete four-row tiles in place. A tile holds
6,144 bytes of codes, 512 bytes of factors and 64 bytes of FP16
scales. The low and high bit planes now provide four codes at once.
Flipping the high bit of each unsigned code during packing leaves
a signed byte representing four times the original signed value.
Its product with the signed factor fits in INT16. Multiplication by
one quarter of the scale is exact in FP32. Every activation still
enters the same FP32 accumulator and the same subgroup reduction.

One to three trailing rows keep their GGUF layout. The prefix for
an MTP proposal can also stop inside a packed tile. The implementation
uses the stored extent to decode the tile and the requested extent
to bound the writes. Pages start at multiples of four rows relative
to the start of their slice. Repacking is restricted to resident
BMG G21 configurations so that a streaming cache avoids this cost
on each token.

On the two reference shards, the conservative plan reserves
1,874,841,600 bytes at 2K and 1,897,910,272 at 32K. With 13,824 MiB
and MTP enabled this leaves 58,732,544 and 35,663,872 bytes in the
projection cache respectively. Direct decode has more space because
it omits the auxiliary layer's experts.

The kernel comparison used `54ee3d41` in A/B/B/A order, a 41-token
warm-up and two 512-token list generations per process. All 8,192
output IDs matched. The rates below are medians of four runs.

| Path | GGUF order, tok/s | Four rows, tok/s | Change |
| --- | ---: | ---: | ---: |
| Direct | 61.430 | 63.182 | +2.85% |
| MTP | 111.146 | 114.282 | +2.82% |

The projection checker covered tails of every length, partial prefixes,
reordered draft pages, batches of 1–5 and 8, and a guard past the last
output. GPU passed 4/4 including XMX. All 254,279,680 target logits
and 1,024 IDs matched `72bf4c78` byte for byte, including 54 blocks
with rejections. CPU passed 3/3 after adding the cache capacity check.

See `quad-ab-*.log`, `oq3-gpu.log`, `audit-oq-ab-audit.log`,
`outQ6A-cpu.log` and `projplan.log` under
`benchmarks/b50-limit-72bf4c78/`.

### Sharing the IQ gate and up dispatch during verification

For two to five inputs on BMG G21, submit both interleaved IQ
projections in the same ND-range. Adjacent jobs read the same list
of at most four route slots. Each subgroup still computes only one
matrix. Keep the existing SwiGLU step and grouped down projection.
The checker compares both outputs with separate projections, including
repeated expert IDs that require several jobs.

Two trials alternated implementations at the same positions of a
512-token greedy list. All timings below include the draft and the
target. The last column gives the mean paired change after removing
the first nine positions and observations outside 70–130% of the
median for that batch width on either path.

| Trial | Separate, tok/s | Paired, tok/s | Retained blocks | Change per block |
| --- | ---: | ---: | ---: | ---: |
| Five variants, three passes | 108.903 | 110.010 | 510 / 522 | −271 µs |
| Two variants, six passes | 110.577 | 111.686 | 1,014 / 1,032 | −262 µs |

For five inputs the second trial saved 382 µs per block. The effect
is small enough to disappear across processes. A separate A/B/B/A
on `foldM1` and `pairG1` gave 111.513 and 111.439 tok/s. Staging
the IQ3_S and IQ2_S tables in local memory during verification
reduced all nine variants to 109.662–113.328 tok/s against 113.974.
The direct one-input path keeps its own local tables.

The isolated change passed CPU 3/3 and GPU 4/4 including XMX.
All 1,024 IDs and 254,279,680 FP32 target scores matched
`72bf4c78` byte for byte, including 51 rejected blocks.

See `igs512.summary` (0 and 2), `pairconf.summary`, `ipair-ab-*.log`,
`gstage-m.summary`, `pairG1-{cpu,gpu}.log` and `audit-auditPGv5.log`
under `benchmarks/b50-limit-72bf4c78/`.

### Isolating SYCL submission time from the work on the B50

An instrumented build of `e04242fb` recorded the in-order command
stream for six direct steps of the 512-token list (positions 80,
91, 111, 132, 205 and 296). Each step had 788 commands including
88 explicit transfers. Capture saved the actual host inputs and
the initial contents of all 30 recurrent matrices. Before each replay
it restored those matrices outside the timed interval. The timer
included submission and the final queue wait.

The first and last passes compared the final partial maxima and
all recurrent matrices byte for byte with the recorded step. All
four variants passed. The table shows medians across the six steps,
each measured in 11 shuffled passes after three warm-ups.

| Submission | Explicit copies | Submit, µs | Elapsed, ms |
| --- | --- | ---: | ---: |
| In order | Host buffers | 1,247 | 15.866 |
| In order | Device buffers | 1,293 | 15.621 |
| SYCL graph | Host buffers | 3.6 | 15.531 |
| SYCL graph | Device buffers | 3.7 | 15.313 |

Much of the host submission time overlaps execution. Even with
all inputs known, the graph saved about 0.34 ms per direct step
with host buffers. Building it took a median 1.71 ms. Three
five-input verification blocks, including the predictor, took
32.430 ms in order and 31.689 ms as graphs with host buffers.
Real generation still needs new routing decisions, attention indices
and rejection handling. These fixed replays cannot generate new
tokens or establish a hard hardware limit.

A smaller reusable graph with the Q8 mixer, upload and router
reduced host submission from 5.99 to 1.55 µs for one input. Including
the dependent wait, elapsed time increased from 39.80 to 40.43 µs.
At five inputs it increased from 64.84 to 65.45 µs. Keep ordinary
in-order submission in the engine.

See `playM2.py`, `pdl2.engine`, `pml2.engine`, `playstat.py`,
`play2.summary` and `graphmix1.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Sharing BF16 key and value work on BMG G21

The target has ten attention layers with 512 by 2,048 BF16 keys and
values. One subgroup projects a row for up to eight inputs in order.
Keys and values share a submission with separate buffers. Indexer
queries of the same shape can use the single-matrix kernel. Other
sizes and types retain their existing paths, including the draft's
Q4_K keys and values.

We first rotated kernels at matching steps in one process. With
three passes per variant, 1,506 of 1,533 direct positions and 507
of 516 MTP blocks passed the timing filter. The mean paired savings
were 24 ± 8 µs per direct token and 243 ± 17 µs per verification
block (standard errors). For five inputs the saving was 328 µs.

Separate builds used A/B/B/A order, with a 41-token prompt and
48 warm-up outputs at each start, then two 62-token requests with
512 outputs apiece. The table gives medians of four runs per build.
Each row has its own control. The direct BF16 difference changed
sign across the two protocols and is small compared with the
variation across starts.

| Increment | Decode | Control tok/s | Candidate tok/s |
| --- | --- | ---: | ---: |
| Q6_K vocabulary on `547f9890` | Direct | 62.279 | 63.934 |
| Q6_K vocabulary on `547f9890` | MTP | 112.373 | 115.285 |
| Paired IQ projections on `a46df462` | MTP | 117.404 | 118.295 |
| BF16 projections on `762f3ad1` | Direct | 63.701 | 63.601 |
| BF16 projections on `762f3ad1` | MTP | 115.473 | 116.037 |

All measured IDs matched. All three builds passed CPU 3/3 and
GPU 4/4 including XMX. Each audit reproduced the 512-token list,
416-token copy and 416-token edit, including 67 rejected blocks
and all 333,742,080 committed FP32 target scores, bit for bit
against `72bf4c78`. A separate device check compares single and
paired BF16 results with the generic projection and checks the
output guards.

See `kvb-{d,m}.summary`, `bfkv0.log`, `{q6prod,pairq6,bfkv-ab}-*.log`,
`{outQ6A,outPG6,kvbProdA}-{cpu,gpu}.log` and
`audit-{q6prod,pairq6,bfkv}-audit.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Returning the shared gate with the B50 verification router

For two to five inputs the compact 256-row router can issue the
single shared-expert gate in its final work-group. Each of the
other groups reads two rows. All FP32 dot products keep the existing
256-lane reduction tree. The router omits low words only if every
one was zero in the GGUF. The additional row still uses its full
FP32 weights.

A two-pass rotation of nine variants on the 512-token list retained
337 of 344 matching verification blocks. Mode 2 reduced the mean
time per block by 265 ± 25 µs (standard error), or 408 µs for five
inputs. Aggregate MTP throughput was 110.869 and 111.982 tok/s.
This comparison isolates routing from subsequent model changes.

With the BF16 projection change included on both sides, a separate
four-run A/B/B/A gave 116.623 and 116.775 tok/s with MTP, and 63.682
and 64.017 tok/s for direct decode. The timing ranges overlapped.
All 8,192 IDs matched. All three CPU tests and four GPU tests passed,
including XMX and random comparisons with the two separate projections.
The 1,344-output audit against `72bf4c78` matched all 333,742,080
committed scores, including 67 blocks with rejected proposals.

See `rotr-m.summary`, `routerg-ab-*.log`, `rprojA-{cpu,gpu}.log` and
`audit-rproj-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### Packed sparse values on the B50

For the 2,048-key compact selection above, the score kernel already
reads either two or four successive selected keys. It now writes a
pair of FP16 values for each channel into the 16-column strip. XMX
can load operand B in Intel packed layout with a stride of 32 half
elements. The split probabilities, FP32 accumulator and causal tail
are unchanged. Other selections continue to use row-major strips.
The standalone test compares every packed entry against the selected
cache row as well as comparing the final attention output with the
indexed path for batches of one through five.

At 4,096 input tokens we alternated layouts at the same positions
in one warm process. All nine 512-token runs matched. For direct
generation, packing B reduced mean step time by 96 ± 11 µs across
502 paired steps after filtering outliers. With MTP the reduction
was 324 ± 46 µs per verification block across 149 pairs. Here ±
is the standard error of paired differences. Grouping probabilities
by channel tile or forcing M8 for single queries did not help.

We then ran the production build and afda9c56 in A/B/B/A order
with 4,096 input tokens and 512 generated tokens per trial. Median
decode changed from 61.148 to 61.750 tokens/s in direct mode and
from 118.301 to 119.662 with MTP. All 4,096 generated IDs matched
the references and verification accepted 358 of 407 proposals
each time. CPU, GPU and XMX checks passed, including the cold
4,096-position comparison. See `vnni-{d,m}.summary`,
`vprod-ab-{d,m}.log` and `check-vpprod.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Replay and expert dispatch on the packed attention build

To measure the cost of host submission on 02498bca we repeated
the graph experiment with 14 captured direct steps and 28 MTP
blocks, including the predictor. Each replay restored the 30
recurrent states outside the timer. We checked the partial target
maxima and the final states against the capture in all four modes.
The normal runs used a 62-token prompt and matched all 512 output
IDs. The first output comes from prefill.

| Fixed work | In order, host | In order, device | Graph, host | Graph, device |
| --- | ---: | ---: | ---: | ---: |
| Median direct step, ms | 15.496 | 15.245 | 15.185 | 14.959 |
| Median five-input block, ms | 31.280 | 30.638 | 30.532 | 30.043 |
| Weighted 172 MTP blocks, ms | 4,288 | 4,212 | 4,186 | 4,116 |

For the last row, take the median time per pair of input count
and accepted length including the bonus or correction, weighted
by the actual frequencies in the 511-token decode. The most
optimistic replay saved 3.5% of direct step time and 4.0% of
weighted block time. Even with precomputed routes and device
buffers, the direct step still took almost 15 ms. The host cannot
know the next routing and acceptance decisions ahead of time.

We also tried moving the expert ID and up to four activation
indices per job into a packed 32-bit kernel argument. In two
in-process passes over the same positions, all ten modes produced
the correct IDs. The best packed variant decreased MTP throughput
from 117.914 to 110.904 tokens/s. Alternating high- and low-reuse
jobs with the existing buffer measured 118.023 tokens/s. The paired
difference of −21 ± 18 µs per block across 338 of 344 positions did
not justify changing the order.

See `playVP.py`, `playvp.summary`, `playweighted.py`,
`routew2-m.engine` and `rcheck-routew2-m` under
`benchmarks/b50-limit-72bf4c78/`.

### Q6_K attention and recurrent outputs

Seven recurrent output matrices and two attention output matrices
use Q6_K at 4,096 inputs and 2,048 outputs. The resident B50 backend
now uses the same four-row layout as the vocabulary, with sixteen
256-channel blocks per row instead of eight. Each matrix is packed
in place once. Their combined size stays at 61,931,520 bytes.
A streaming cache or a different shape keeps the original path.

The projection test checks the bits of every output against independent
single-input projections on the original GGUF layout, including an
output guard, for 1, 2, 3, 4, 5 and 8 inputs. CPU 3/3, GPU 4/4 and
standalone XMX checks passed. On list, copy and edit, all 1,344 IDs
and 333,742,080 committed FP32 scores matched 72bf4c78 across 67
blocks with rejected suffixes.

| 62 input + 512 output, warm median | 02498bca | Packed block outputs |
| --- | ---: | ---: |
| Direct, tokens/s | 63.829 | 64.459 |
| MTP, tokens/s | 117.598 | 118.924 |

Each A/B/B/A process generated two measured sequences after warm-up.
All 8,192 generated IDs matched. See `q6block-ab-*.log`,
`q6block-{cpu,gpu}.log` and `audit-q6block-audit.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Streaming reads for the decode workload

You can estimate the logical work of a warm direct step without
loading the model onto the GPU. Use the first shard of the two-file
reference preset, which contains all the projection weights. The
tool checks the low words of each eligible FP32 router and charges
BF16 storage only for lossless high-word copies. It counts eight
experts per target layer and one read plus one write of each
recurrent state. It excludes activation and KV traffic, token and
PLE lookups and normalization. The number of multiply-accumulates
(MACs) covers the matrix projections only.

From the repository root, with oneAPI active and the preset model
present, run the following. Choose a new sizes file for each run.

```bash
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu OPENBLAS_NUM_THREADS=1
tmpdir=$(mktemp -d)
python3 -m tools.sycl_decode_traffic --visible 62 --sizes "$tmpdir/direct.txt"
python3 -m tools.sycl_decode_traffic --visible 32257 --sizes "$tmpdir/long.txt"
icpx -O3 -std=c++20 -fsycl -DTINTERO_SYCL -Isrc tests/sycl_b50_bandwidth.cpp -o "$tmpdir/b50-read"
"$tmpdir/b50-read" --sizes "$tmpdir/direct.txt"
"$tmpdir/b50-read" --sizes "$tmpdir/long.txt"
```

The optional file contains positive byte counts separated by
whitespace. The benchmark rounds each read up to an 8 KiB work-group
boundary and accepts 16 MiB to 4 GiB total after padding. It measures
one continuous read and then disjoint reads of the same bytes,
with one submission per entry. Each setting checks the result
against the host before taking nine samples. Without a file it still
runs the 16, 128 and 512 MiB sweep.

On afda9c56, all 511 steps after prefill for the 62-token list
had exactly the same 532 logical sizes in the same order as the
GGUF estimate. The sum was 2,348,556,288 bytes and 3,311,222,784
projection MACs. At 32,257 visible positions, the ten additional
indexer query projections bring this to 2,369,527,808 bytes and
3,321,708,544 MACs. In both cases the recurrent read and write
are modelled as a single read of twice the state size.

| Path | Blocks | Output IDs | Reads per block | Padded bytes in sample | One read, GB/s | Separate reads, GB/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Direct | 511 | 511 | 532 | 2,349,056,000 | 220.25 | 205.61 |
| MTP, 1 input | 35 | 35 | 553 | 2,423,693,312 | 220.27 | 205.47 |
| MTP, 2 inputs | 45 | 74 | 553 | 2,567,421,952 | 220.66 | 206.08 |
| MTP, 3 inputs | 5 | 10 | 574 | 2,734,292,992 | 220.91 | 206.62 |
| MTP, 4 inputs | 2 | 7 | 601 | 3,003,990,016 | 220.93 | 206.92 |
| MTP, 5 inputs | 85 | 385 | 622 | 3,254,288,384 | 220.92 | 207.41 |

For each width we used the actual block closest to the mean
logical size. The rates above are the best medians across the
vector widths. Dividing the direct sample by 205.61 GB/s gives
11.42 ms of streaming reads, equivalent to 87.5 steps/s. Weighting
the MTP samples by the observed block counts gives a read-only
equivalent of 212.7 output IDs/s. These are calibration figures.
They assume disjoint reads, no cache reuse and no model computation.
They cannot predict acceptance on a new workload or establish a
hard throughput ceiling.

In two warm runs the logical counters gave 148.7–149.0 GB/s at
63.31–63.44 direct tokens/s, and 113.7–113.8 GB/s at 117.01–117.12
with MTP. MTP used 971,530,754 logical bytes per output on this
sequence. Only a hardware counter could measure the actual DRAM
traffic. The driver denied access to that counter on the test host.

See `brpf.summary`, `t6stream-{d,m}.engine`, `bwsteps.txt`,
`bw-layout-*.log` and `logical-*.sizes` under
`benchmarks/b50-limit-72bf4c78/`.

### Short BF16 control projections

For one 2,048-channel input and 64 or 128 outputs on BMG G21,
recurrent controls and indexer keys share each input between
two rows. The kernel uses the same eight-subgroup FP32 reduction
as the router. A randomized test compares both shapes byte for
byte against the uncompressed FP32 reference and checks a guard
after the last output.

In two rotations of ten modes the two-row kernel saved 89 ± 4 µs
per direct step across 1,004 of 1,022 paired positions. In the
separate A/B/B/A comparison against 845ec8a9 the median of four
warm 512-token runs changed from 64.395 to 64.649 tokens/s direct
and from 118.855 to 118.740 with MTP. The optimization targets
single-input projections. There was no measurable advantage on
the MTP workload. All 8,192 IDs matched, as did 333,742,080
committed scores in the list, copy and edit audit. CPU, GPU and
standalone XMX checks passed.

See `strip-d.summary`, `ctrl-ab-*.log`, `check-ctrlprod.log`
and `audit-ctrl-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### Two Q4_K rows per subgroup for the predictor

The prediction layer has eight active Q4_K experts. Gate and up
project a common 2,048-channel vector onto 512 rows per expert.
Down projects a distinct 512-channel vector for each active slot
onto 2,048 rows. On the B50 each subgroup now reads two adjacent
rows per slot and reuses the activation. It shares the dense
projection's inner loop and the constant-index expert selection.
Other shapes keep the general kernel. The unit test covers
nonconsecutive expert IDs, both input layouts and an output guard.

The in-process comparison measured a reduction of 191 ± 24 µs
per verification block across 338 of 344 paired positions. In
A/B/B/A order, four 512-token runs on the 62-token list gave a
median of 119.896 tokens/s with 65c132ba and 120.567 with the new
kernel (range 120.158 to 121.355). Both builds matched the reference
IDs. The acceptance rate and speed depend on the prompt.

The list, copy and edit audit checked the predictor as well as the
target. All 55,143 selected page IDs and 10,810,992 FP32 proposal
scores from 606 projections matched the previous kernel, including
proposals later rejected. Both builds matched 333,742,080 committed
target scores against 72bf4c78. CPU 3/3, GPU 4/4 and the standalone
XMX checks passed.

See `dqroute-m.summary`, `drp-ab-m-*.log`, `audit-da-{base,test}.log`
and `dacmp.py` in `benchmarks/b50-limit-72bf4c78/`.

### Measuring sustained Xe performance on Linux

Add `--xe` to a decode benchmark to sample the engine's Xe DRM
client and the card's read-only sensors. Use the same input IDs and
a saved reference for comparisons. For example, with the resident
preset and a 2,048-token context run

```bash
python3 -m tools.sycl_decode_bench --sustained --tokens 1536 --runs 3 \
    --prompt 'Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.' \
    --window 128 --window 512 --xe --write-reference /tmp/b50-list.json
```

Repeat with `--mtp --reference /tmp/b50-list.json` in place of
`--write-reference /tmp/b50-list.json`. The two options for reading
and writing references are mutually exclusive. Warm-up and prompt
processing are excluded from the sensor summary.

Each timed request reports a JSON object after `xe`. Samples are
about 250 ms apart. Only samples between the first and last token
observed by the client count. `card_w` comes from the difference
between card energy readings over the reported time span. The card
counter includes all activity on that card. A counter reset or wrap
suppresses the power and energy estimates. `median_mhz` and `throttle` use
tile 0, GT 0. Package and VRAM temperatures are sampled maxima.
`peak_resident_kib` and `max_nonresident_kib` cover VRAM region 0
for the engine's DRM clients, counting each client only once. Zero
sampled nonresident memory cannot rule out a brief eviction between
samples.

`sampled_tokens` counts client deliveries after the first counter
timestamp through the last one, inclusive at the end. `sampled_tok_s`
uses that same interval, which is shorter than the whole decode.
`card_mj_per_token` divides the change in card energy by that count.
It is omitted if there are no deliveries between the two readings.
With MTP, a burst near either boundary can move several IDs into or
out of the sample. Use long runs and the same prompt and output IDs
for energy comparisons. Host energy is outside this measurement.

The monitor selects the single Xe PCI address in the engine's
`fdinfo`. Ambiguous devices, missing counters or too few samples
produce an `unavailable` report. The timing and token checks still
run. No card settings are changed. Tests use synthetic DRM entries,
including duplicate descriptors, batched token arrivals and a simulated
energy counter reset. On the B50 host all 17 benchmark, traffic and sensor tests
passed.

### First-request consistency with resident projections

The optional `--preload-projections` flag on the SYCL executable
or `tools.sycl_decode_bench` implies `--preload-experts`. It fills
the same matrix cache that subsequent requests use, including the
row-aligned slices of the vocabulary head. It skips unused predictor
layers in direct mode and omits the indexer query when the context
is entirely dense. A model must fit the conservative projection
budget after expert placement. The default loading policy is unchanged.

This option matters for comparing the first request with a warm
engine. A cold mixer can take a different FP32 evaluation path
until its weights are cached. For the first token of the 41-token
prompt the largest difference across 80 residual vectors was
0.000015259.
Removing only the attention and FFN mixer weights, router and shared
expert projections from the cache reproduced the cold result. Removing
only the attention or recurrent projections left it unchanged.

On the synthetic 4,096-token case, the first cold output diverged
from the warm reference at ID 31 (one-based). Preloading the
projections matched both times. In an exploratory run, load time
went from 0.99 to 1.18 seconds, first prefill from 13.38 to 13.12
seconds, and load plus first prefill from 14.37 to 14.30 seconds.
Use this option for repeatability. Disk and OS cache state affect
startup timing.

For a separate validation, six fresh engines generated 512 outputs
each on the 62-token list, the 4,096-token input and a 76-token
math question, in direct and MTP modes. All 3,072 IDs and all
762,839,040 committed FP32 scores matched a warm direct 72bf4c78
reference. This includes 105 blocks with rejected proposals. In
the 32K configuration the cache staged 1,865,293,824 projection
bytes direct and 1,897,910,272 with MTP. The staged byte count
did not increase during generation. CPU 3/3, GPU 4/4, XMX and
archived logit comparisons passed.

See `cold-spot.log`, `prep-run.log`, `warm-pw1.log`,
`audit/warm-pw1-*.engine` and `check-preW1.log` under
`benchmarks/b50-limit-72bf4c78/`.

### One subgroup per recurrent state row in direct decode

On BMG G21 a 32-lane subgroup updates each 128-element state row.
Both FP32 reductions use that subgroup explicitly. Other devices
retain work-group reductions. The checker now returns immediately
to direct decode after committing one, two, three or four inputs
of a five-input verification and compares the resulting state and
outputs with the sequential reference.

Two rotations of ten variants over 512 outputs saved 81 ± 5 µs
per direct step on 1,004 of 1,022 paired positions. Two and four
rows per subgroup were slower than one here. Combining the state
update and normalization in a larger work-group also lost time.
For the separate A/B/B/A test against 534efa08, median direct
throughput increased from 64.088 to 64.619 tokens/s. The four
new runs ranged from 64.528 to 64.845. MTP changed from 119.185
to 119.355 tokens/s on the same list. All 8,192 IDs matched.
The three full-score checks matched 333,742,080 committed logits
against 72bf4c78. CPU, GPU and standalone XMX checks passed.

See `rdshape-{d,m}.summary`, `rfstep.log`, `rsg-ab-*.log` and
`audit-rsg-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### Eight-input Q6_K tiles for prefill and verified copies

For packed Q6_K projections with input counts divisible by eight,
the B50 now shares each group of four expanded rows across eight
inputs. The single-token path and ordinary MTP verification with up
to five inputs are unchanged. The projection checker also exercises
two consecutive tiles, including partial vocabulary tails.

| Isolated shape | Four inputs per tile, µs | Eight inputs per tile, µs |
| --- | ---: | ---: |
| 4,096 to 2,048, 8 inputs | 60.65 | 41.94 |
| 4,096 to 2,048, 256 inputs | 1,860.96 | 1,287.70 |
| 2,048 to 39,945, 8 inputs | 725.76 | 394.59 |
| 2,048 to 39,945, 128 inputs | 11,538.11 | 9,332.06 |

The 16-input variant was slower on both projections. In A/B/B/A
order against 2d8d352f, the median for a 497-token verbatim copy
request rose from 230.129 to 243.193 tokens/s across eight runs of
416 outputs per version. All 403 proposals were accepted on each
run. The new range was 242.184 to 244.590. This is a prompt lookup
result on a highly predictable copy task.

Four 4,096-input runs per version with direct decode measured
314.28 to 316.56 tokens/s for prefill and 62.395 to 62.406 for
decode. All output IDs matched in both comparisons. The list,
copy and edit audit matched 333,742,080 committed logits with
72bf4c78. CPU 3/3, GPU 4/4 and standalone XMX checks passed.

See `qwide8.log`, `qp8-copy-*.log`, `qp8-4k-d.log` and
`audit-qp8-audit.log` under `benchmarks/b50-limit-72bf4c78/`.

### Continuous decode from 16,384 to 32,768 positions

This run generated 16,385 greedy IDs from 16,384 input tokens. The
first output comes from prefill. The remaining 16,384 steps fill the
context exactly. Measurements below are one uninterrupted request per
path after a separate 41-input warm-up with 48 outputs. The windows
cover all 15,873 overlapping spans of 512 decode steps, measured
between token arrivals at the client.

| Version and path | Decode, tokens/s | Slowest window | Median window | Fastest window | Xe peak, KiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| 72bf4c78 direct | 45.611 | 42.674 | 46.264 | 46.560 | 14,923,864 |
| 534efa08 direct | 60.276 | 58.979 | 60.329 | 61.262 | 14,884,936 |
| 534efa08 MTP | 105.086 | 94.857 | 105.814 | 116.598 | 15,446,100 |

All three sequences were identical. The output contains 349 complete,
distinct JSON objects and the start of object 350. MTP accepted 10,396
of 12,814 proposals on this repetitive format. Expect other acceptance
rates on prose and code. Xe reported 69.99 to 70.00 W on average and
zero missing device KiB at the sampled instants. PL2 was active in
1,429/1,432, 1,084/1,084 and 622/622 samples respectively.

Use the current benchmark client with the reference binary first.
Repeat with the candidate by replacing `--write-reference` with
`--reference` and changing the executable. Add `--mtp` for verification.

```bash
python3 -m tools.sycl_decode_bench --config docs/qwen4/sycl-b50-32k.json \
  --exe "$REFERENCE" --pad-to 16384 --tokens 16385 --sustained --runs 1 \
  --window 512 --xe --write-reference /tmp/b50-islands.json \
  --prompt 'Write a JSON Lines catalogue of 1000 fictional islands. Output one compact JSON object per line, in numerical order from 1 through 1000, without markdown or extra text. Each object has the keys "id", "name", "climate", "population", "industry" and "landmark". Use varied values for the last five fields and give each landmark a short description. Start with id 1 and continue until the catalogue is complete.'
```

The SHA-256 of the UTF-8 bytes of Python's default `json.dumps(ids)`
was `291030b8e2c1c52310b7df790121b69e3debbf1aa9591bfa05b53e41254fb14d`
for the input and
`2988b9454d73804b9c667a7f5aff8ffbb53fab356ddadf3d5a107560266051cd`
for the output. See `islands-base-d.log`, `islands-mid-{d,m}.log` and
`islandcheck.log` in `benchmarks/b50-limit-72bf4c78/`.

On the separate 62-input list with 512 outputs, ahead-of-time
compilation for `bmg` on 534efa08 gave medians of 64.168 direct and
119.077 with MTP versus 64.005 and 118.978 with the standard build.
All 8,192 IDs matched in A/B/B/A order. These differences were small
relative to run variability, so the default build stays portable.
See `aot-dp-*.log` in the same directory.

### Running the shared expert alongside B50 routing

For resident, packed Q8_0 experts the shared SwiGLU and down projection
can start as soon as the mixer finishes. A second in-order SYCL queue
uses the same device, context and allocations. It waits on the mixer
event. The route projection, CPU selection and routed expert work run
on their existing path. The CPU waits for the shared down projection
before submitting the mixture. A router leaving through an error or
fallback drains outstanding work before the input can be reused.

The device reported one compute queue index. The timing measures
scheduling and overlap, without assuming independent compute engines.
Two rotations of five modes at the same decode positions on 534efa08
favored the shared queue with an early dependency and a host join.
Savings averaged 79 ± 4 µs per direct step and 226 ± 14 µs per MTP
block after filtering. Changing only how the router waited saved at
most 8 ± 4 µs per direct step across eight wait variants.

The separate A/B/B/A process medians on 593c816a changed from
64.551 to 64.694 tokens/s direct and 119.167 to 119.412 with MTP.
These smaller differences overlap the individual ranges. All 8,192
IDs matched. The full-score audit matched 333,742,080 committed
logits against 72bf4c78, including 67 rejected blocks. CPU 3/3,
GPU 4/4 and standalone XMX checks passed.

See `ccs-{d,m}.summary`, `evt-wait.summary`, `opc-ab-*.log` and
`audit-opc-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### Including the runner-up within a draft vocabulary tile

The adaptive MTP scheduler now keeps the two best scores per 1,024
draft rows. Both can occur in the same lane. The second plane carries
scores only. An absent runner-up contributes zero mass, and equal
scores on two distinct IDs both count. Only the winning plane selects
IDs. The target still checks the full vocabulary with the same tie rule.
An explicit `--mtp-vocab` keeps the original fixed-prefix scheduling.

For a proposed winner with score s, the confidence is s minus the
temperature-scaled log-sum-exp of the other retained scores, using
1.5 for the temperature. A negative margin is valid. The scheduler
uses the first two margins to limit depth, then drops a late proposal
with negative margin. This changes the work offered to the target.

| Matched prompts | One score per tile, tokens/s | Two scores, tokens/s | Geometric mean change |
| --- | ---: | ---: | ---: |
| 8 development prompts | 92.640 | 93.868 | +1.39% |
| 9 held-out prompts | 84.447 | 85.331 | +0.90% |

Rates use total decode time over 512 outputs per prompt in the policy
sweep. All 8,704 IDs per setting matched. The chosen rule improved
six development and seven held-out prompts. Accumulating the mass
of every draft score on the GPU gave a similar gain on development
prompts and a smaller one on held-out prompts.

With the production kernels and shared queue, A/B/B/A process medians
on the 62-input list rose from 121.253 to 122.063 tokens/s. Acceptance
changed from 339/401 to 341/402 and all 4,096 IDs matched. All
333,742,080 committed scores in the list, copy and edit audit matched
72bf4c78, including 63 blocks with rejected proposals. CPU 3/3,
GPU 4/4 and standalone XMX checks passed. The tile tests cover
same-lane ties, separate rows, padding, a singleton and non-finite
values. See `ztrial-{dev,held}.paired` (0 and 2), `twop-ab-m-*.log`
and `audit-twop-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### Limits of earlier routing and speculative state writes

Three B50 trials used the same warm 62-token list and compared
work at matching output positions. Each rate below uses all timed
steps, before filtering. The paired time differences exclude the
first nine positions and groups outside 70–130% of the median for
their verification width. The uncertainty is the standard error
of the paired differences. Negative times mean a saving.

| Experiment | Path | Runs × IDs | Control, tok/s | Best trial, tok/s | Change per step or block, µs |
| --- | --- | ---: | ---: | ---: | ---: |
| Select eight IDs on the device before the host reads the router | Direct | 15 × 512 | 64.457 | 63.935 | +128 ± 9 |
| Specialize grouped gate and up for at most two uses of an expert | MTP | 20 × 512 | 119.614 | 119.698 | −20 ± 14 |
| Keep a second copy of the recurrent matrices | MTP | 20 × 512 | 120.007 | 120.262 | −54 ± 13 |

In the routing trial a single subgroup chose the experts. The
host still computed the original softmax weights. Starting the IQ
projection before the host finished routing did not cover the
extra selection kernel. Limiting the number of live accumulators
in grouped verification had little effect on elapsed time.

A second recurrent matrix per layer lets the verifier select the
new state directly when the whole block matches. Rejections still
need the preceding state and the accepted updates. The extra write
and 60 MiB of device memory bought only 0.21% on the list. We kept
the original storage. All 28,160 output IDs matched across the
three experiments.

See `advr-d.summary` (0 and 3), `iqcap-m.summary` (0 and 1) and
`rvdbl-m.summary` (0 and 1) under `benchmarks/b50-limit-72bf4c78/`.

### Dense K projection limits on the B50

An isolated sweep compared the resident Q4_K and Q5_K kernels with
29 variants per shape. It varied rows per subgroup, register file
size, loop unrolling, subgroups per work-group and the order in
which integer codes and scale factors convert to FP32. We used
deterministic synthetic blocks and activations, shuffled the test
order, and measured nine passes after three warm-ups. Each pass
timed 14 submissions for 2,048 inputs or 32 for 4,096 inputs.

| Type and projection | Production, one vector, µs | Best alternative, µs | Production, five vectors, µs | Best alternative, µs |
| --- | ---: | ---: | ---: | ---: |
| Q4_K, 2,048 → 12,288 | 80.75 | 103.36 | 126.64 | 180.94 |
| Q5_K, 2,048 → 12,288 | 85.95 | 101.49 | 132.33 | 176.24 |
| Q4_K, 4,096 → 2,048 | 25.32 | 32.77 | 37.92 | 55.26 |
| Q5_K, 4,096 → 2,048 | 31.03 | 34.38 | 41.03 | 55.49 |

All 464 alternative outputs equalled their controls. The production
kernels also won all two- and four-vector comparisons. The numbers
are median times for a single projection. See `kshift{4,5}.cpp`
and `kshift{4,5}.log` in `benchmarks/b50-limit-72bf4c78/`.

### Where a B50 decode step spends device time

We profiled the 62-token list on an experimental build (`pts4`)
with the shared queue, two draft peaks per tile and the short Q8
up kernel also selected for one input. Each request followed the
41-token warm-up with 48 outputs. Both 512-ID streams matched the
direct reference. Profiling changes submission and synchronization
costs. Use these samples to choose kernels to investigate, and use
uninstrumented runs to compare throughput.

We sorted events from both queues by device start time and counted
each interval once. The sample includes 169 direct steps and 22
five-input verification blocks. Each such block includes proposal
generation, verification and state recovery. A block can deliver
fewer than five tokens after rejection.

| Mean per sampled unit | Direct step | Five-input block |
| --- | ---: | ---: |
| Recorded events | 778 | 1,103 |
| Device busy, ms | 13.946 | 25.468 |
| Gaps between events, ms | 5.713 | 8.161 |
| Q8 stream mixers, ms | 2.141 | 3.055 |
| Full Q6_K vocabulary projection, ms | 1.946 | 2.146 |
| IQ3_S expert gate and up, ms | 0.828 | 2.064 |
| IQ3_S expert down, ms | 0.819 | 2.113 |
| IQ2_S expert gate and up, ms | 0.354 | 1.029 |
| IQ2_S expert down, ms | 0.097 | 0.258 |
| Shared expert projections, ms | 0.869 | 1.271 |
| Recurrent state kernels, ms | 0.492 | 0.882 |

The kernel rows are selected parts of device busy time. The
vocabulary row includes all six 39,945-row chunks and the 8,650-row
tail. It excludes the separate peak reduction and the predictor's
smaller search. The full projection costs about 0.20 ms more for
five inputs than for one. The two IQ3_S stages together cost
2.53 ms more. Which experts the inputs share matters when comparing
different prompts.

See `pts4.py`, `p4qa-{d,m}.engine`, `p4qa-{d,m}.summary` and
`p4total.py` in `benchmarks/b50-limit-72bf4c78/`.

### XMX at short and long decode positions on B50

The `9dfeada8` engine and `72bf4c78` used the same two GGUF shards,
13,824 MiB cache, resident experts and greedy settings. We removed
`--xmx` to test the ordinary SYCL attention path. The default B50
preset enables XMX. Each process generated 48 warm-up tokens before
the timed list requests. The short case uses a 2,048-position context.
The long cases use synthetic padding and a 32,768-position context.
Rates in tokens/s cover the 511 steps after the first token of each
request.

| Prompt IDs | 72bf4c78 without XMX | 9dfeada8 without XMX | 9dfeada8 with XMX | 9dfeada8 with XMX and MTP |
| ---: | ---: | ---: | ---: | ---: |
| 62 | 48.100 | 59.953 | 64.407 | 119.727 |
| 16,384 | 32.474 | 38.207 | 61.936 | 115.133 |
| 32,257 | 32.031 | 38.129 | 61.957 | 114.018 |

Short results are medians of two runs without XMX and three with
XMX. Long results are one run per cell. At the two longer lengths,
direct decode with XMX delivered 62.1% and 62.5% more tokens/s
than the same build with XMX disabled. These runs differ in some
greedy decisions. They measure the effect on end-to-end generation.
MTP accepted 341/402, 346/407 and 339/404 proposals respectively.
Peak monitored Xe residency was 15,450,344 KiB (14.73 GiB) with
long-context MTP. No monitored sample had missing residency.

Each build comparison within an attention mode preserved all 512
greedy token IDs at every length. With XMX, MTP also matched direct
decode. Across attention modes the short sequences agreed. On both
builds the first different token was number 358 at 16,384 and
number 242 at 32,257, counting from one. Each subsequent step then
conditions on a different history. Keep separate references when
checking regressions with and without XMX.

A separate instrumented run of 9dfeada8 captured all 248,320
scores at each of the last four decisions up to and including the
first difference. Both modes had the same input IDs at every
comparison. The two highest-scoring IDs swapped order. The table
gives the winner followed by the runner-up, the difference between
their logits, and the root mean square difference across the whole
vocabulary at that step.

| Prompt IDs | Output index | Ordinary SYCL IDs | Gap | XMX IDs | Gap | RMS difference |
| ---: | ---: | --- | ---: | --- | ---: | ---: |
| 16,384 | 358 | 3210, 4115 | 0.06939 | 4115, 3210 | 0.12709 | 0.08728 |
| 32,257 | 242 | 4421, 351 | 0.01060 | 351, 4421 | 0.12317 | 0.04817 |

All scores were finite. The three preceding winners agreed at
each length with gaps above 12 in both modes. These values compare
two attention implementations and do not establish which is more
accurate. See `xrowsrun.py`, `xrows.log` and `compare-matrix-*.raw`
alongside the timing files.

See `nomatrix.py`, `nx9df-*.log`, `t9df-*.log`, `xmcmp.py` and
the corresponding `.measure` files in
`benchmarks/b50-limit-72bf4c78/`.

### Learning short edits from verified prompt continuations

A request with `--mtp` can reuse a repeated edit after the target
corrects a proposed copy. The lookup waits for at least three
unchanged IDs following the differing source ID. It can replace
that one source ID with zero to three IDs from the accepted output.
If the source ID already appeared in the output, the preceding
source ID must match too. A failed prediction retires that edit for
the request. The lookup keeps at most six edits and starts empty
on each request. The target still checks every proposed token and
supplies the bonus or correction.

We compared the same greedy streams in three sets. Throughput is
total decode steps divided by total decode time. Each set has one
timed run per prompt per setting, up to 512 output IDs or EOS. The
first two used modes 0 and 6 of the exploratory build. The last
used `req9df` and the separate `lkProdA` build on previously unused
prompts. The third set's direct references came from `72bf4c78`.

| Editing tasks | Requests | Output IDs per setting | Previous MTP, tok/s | With edits, tok/s |
| --- | ---: | ---: | ---: | ---: |
| Development | 8 | 3,587 | 141.582 | 171.405 |
| Second set | 10 | 4,482 | 140.313 | 182.981 |
| Independent comparison | 10 | 4,848 | 132.239 | 153.852 |

All IDs matched. On the independent set the target accepted
4,143/5,105 proposals, up from 3,915/5,279. Repeated field renames
rose from 120.165 to 237.119 tok/s. The `subset` task fell from
184.25 to 180.55 tok/s. These are editing tasks. Free generation
rarely has long spans to copy. On a literal 416-ID copy, both builds
accepted 403/403 proposals. Four runs per build in A/B/B/A order
gave medians of 241.975 and 241.841 tok/s.

CPU passed 3/3 and GPU passed 4/4 including XMX. Unit cases include
a deletion, an expansion split across verification blocks, a failed
edit, the block growth thresholds and a short tail. All 333,742,080
committed scores and 1,344 IDs matched the direct reference on the
list, copy and edit audit, including 62 blocks with rejections.

See `lkc-{dev,hold}.paired`, `farset-ref.paired`,
`lk-{base,final}-far.paired`, `lkn-confirm-*.log`, `lkProdA-{cpu,gpu}.log`
and `audit-lkn-audit.log` in `benchmarks/b50-limit-72bf4c78/`.

### One-input Q8 stream folding on the packed path

The interleaved mixer now calls `mixer_up<1>` after `mixer_down<1>`.
This uses the same stream folding kernel as short verification
batches. It keeps the four gates in one subgroup and applies them
in the original order. Unpacked Q8 matrices use the existing code.

We rotated the dispatch at matching positions in 512-ID requests.
The first comparison saved 50.0 ± 4.0 µs per step on 1,004 of 1,022
paired positions. A second run with only those two paths measured
64.141 and 64.358 tok/s over all steps in twelve requests. After
excluding the first nine positions and outliers, the mean saving
was 52.4 ± 2.1 µs on 3,012 of 3,066 pairs. Uncertainties are
standard errors of paired differences.

Process variation can hide this small gain. Four warm requests per
build in A/B/B/A order gave medians of 64.270 and 64.293 tok/s in
direct decode and 118.737 and 118.849 with MTP. CPU passed 3/3,
GPU passed 4/4 including XMX. All 1,344 IDs and 333,742,080
committed scores matched `72bf4c78` for the list, copy and edit
audit, including 67 blocks with rejected predictions.

See `mxdir-d.summary` (0 and 1), `mixlate-d.summary`, `mxup-ab-*.log`,
`mxUpP-{cpu,gpu}.log` and `audit-mxup-audit.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Energy per delivered token at the stock B50 limit

We ran `9dfeada8` with the Xe monitor from `9c4ea65a`. Two warm
runs per mode used the 62-ID numbered-list prompt, a 2,048-position
context and 1,536 outputs. All 6,144 IDs matched the same saved
direct reference. The card limit remained at 70 W.

| Mode | Engine median, tok/s | Worst client window of 512, tok/s | Deliveries inside energy intervals | Card mJ/token |
| --- | ---: | ---: | ---: | ---: |
| Direct | 62.836 | 60.640 | 1,509 / 1,513 | 1,127.34 / 1,101.20 |
| Verified MTP | 113.570 | 105.819 | 1,504 / 1,484 | 618.25 / 614.89 |

The two energy intervals per mode correspond to runs one and two.
Direct decode averaged 70.00 W in each interval and MTP 69.99 W.
On this prompt the mean card energy per delivered token fell 44.7%.
Host energy and prompt processing are outside the measurement.
All 301 samples reported PL2. The highest sampled temperatures were
68 °C for the package and 72 °C for memory. All sampled engine VRAM
was resident. PL2 indicates a power constraint at this operating
point. Kernel efficiency and the number of accepted proposals can
still change the delivery rate.

See `checkjoules-{d,m}.log` and `hot-1536.json` under
`benchmarks/b50-limit-72bf4c78/`.

### Direct B50 dispatch and IQ experiments

We rotated kernel variants at matching output positions of the
warm 62-ID list. The table gives raw rates over every timed step
for the control and fastest alternative in each build. The last
column uses paired samples after warm-up and outlier filtering.
Positive times mean extra latency.

| Trial | Requests × IDs | Control, tok/s | Best trial, tok/s | Extra µs/step |
| --- | ---: | ---: | ---: | ---: |
| Local grids and signs for IQ2_XXS, IQ2_XS and IQ3_XXS | 20 × 512 | 64.571 | 64.535 | 8.7 ± 4.6 |
| Prefetch IQ3_S and IQ2_S gate and up blocks | 20 × 512 | 64.602 | 64.421 | 42.6 ± 9.2 |
| Fuse IQ3_S and IQ2_S down with the weighted expert sum | 20 × 512 | 64.607 | 64.432 | 41.8 ± 7.3 |
| Replay the mixer and recurrent projections in a SYCL graph | 15 × 512 | 64.614 | 64.040 | 124.8 ± 3.1 |

All 38,400 output IDs matched. Each IQ trial had one control and
nine alternatives. For the graph trial we cached four graphs per
recurrent layer to handle convolution history and compared two
queues and two wait methods. Reuse across steps did not make up
for the replay cost. None of these alternatives was retained.

See `xxgrid-d.summary` (0 and 8), `hint-d.summary` (0 and 6),
`dsink-d.summary` (0 and 8) and `grr-d.summary` (0 and 2) in
`benchmarks/b50-limit-72bf4c78/`. Uncertainties are standard errors
of the paired time differences.

### Can an earlier target residual improve MTP proposals?

We tried 25 modifications of the predictor input on top of
9dfeada8, keeping the seed and the target unchanged. Each trial
used only information available before the next proposal. These
included the preceding prediction error, an exponential moving
average of errors, a contribution from the previous target state,
and mixing the four normalized streams.

Across the eight development texts we replayed every one of the
4,088 possible starting positions, including overlapping starts.
The full vocabulary reproduced the reference seed at each start.
At later depths the predictor consumed its own proposed tokens.
We restored its position and pooling state before each trial.

The unmodified predictor matched 2,904 first IDs, 1,715 two-ID
prefixes, 1,281 three-ID prefixes and 975 four-ID prefixes. This
includes the early stop on weak first proposals. Applying the full
previous error reduced four-ID matches to 482. Even the best
alternative lost 0.02% in the geometric mean of the estimated
throughput across texts, before charging for the correction. These
estimates use fixed costs per verification width, proposal and
accepted row. They do not measure real-time generation. We kept
the original predictor.

See `feed-eval.run`, `feed-eval.stats`, `rFeed2.py`,
`feedrun.py` and `rfeedanalysis.py` under
`benchmarks/b50-limit-72bf4c78/`.

### Five uses of the same expert on B50

Up to five inputs can request the same expert during verification.
We compared reading one set of IQ weights for all five inputs
against the existing four-input group followed by a single input.
Each alternative preserved the eight selected experts per token
and their accumulation order.

| Grouping when all five inputs select an expert | MTP tok/s | Paired time change per block, µs |
| --- | ---: | ---: |
| Four then one | 121.463 | 0 |
| Five, default register allocation | 116.210 | +1130 ± 58 |
| Five, 256 registers for both projections | 121.070 | +79 ± 14 |
| Three then two | 121.450 | +2 ± 12 |

These are raw rates from nine modes rotated across 27 warm
512-output list generations. All 13,824 IDs matched the direct
reference. The last column gives means and standard errors on
501 of 510 matched blocks after filtering, including blocks shorter
than five. We kept the four-input grouping. See `slot5D.py`,
`slot5-m.log` and `slot5-m.summary` (0, 1, 2, 9) under
`benchmarks/b50-limit-72bf4c78/`.

### Reordering the sparse key cache

We arranged two, four or eight adjacent channels
per lane in the sparse key cache, optionally doing the same for
the queries. With explicit FP32 fused multiply-add, all six layouts
matched the ordinary indexed result at one through five query
rows. For five queries and eight-head tiles the best alternative
took 207.21 µs against 202.16 µs for the existing layout. One and
two queries had small wins that did not carry over to three or
more. We kept the original layout. See `kqmat3.py` and
`kqFma.mat` under `benchmarks/b50-limit-72bf4c78/`.

### Checking shared Q8 changes across processes

A shorter unroll for grouped shared projections saved 66 ± 13 µs
per verification block in a rotating in-process test. For a single
input a longer unroll with two subgroups per work-group saved
23 ± 3 µs per step. We combined the two candidates and compared
them against 9dfeada8 using independent processes, with two warm
512-output requests after a 48-output warm-up in each process.
Each build ran in eight processes per decoding mode.

| Path | Original median, tok/s | Candidate median, tok/s | Paired change |
| --- | ---: | ---: | ---: |
| Direct | 64.403 | 64.306 | −0.19% ± 0.07% |
| MTP | 120.560 | 119.949 | −0.44% ± 0.06% |

For the last column, pair adjacent processes in counterbalanced
order. Use the harmonic mean of each process's two rates and the
mean and standard error of the log ratios. All 32,768 generated IDs
matched. We discarded the change because the in-process gains did
not transfer to the compiled candidate. See `resh-{d,m}.summary`,
`shp-ab-*.log`, `shpr-v-*.log` and `rotstats.py` in
`benchmarks/b50-limit-72bf4c78/`.

### Editing a real Markdown document up to 32K

We took the first 16,302 and 32,175 content tokens from
`git show 9dfeada8:docs/INTEL.md`. The chat template with thinking
disabled and the instruction below added 82 IDs. The source was
encoded without special tokens and inserted between the separately
encoded header and footer. We put two line breaks after the instruction.

> Copy the following Markdown document, replacing every occurrence of the lowercase word "prompt" with "input". Preserve every other word, space, line break and formatting character exactly. Return the resulting document only, starting at its first heading. Do not surround it with a code fence or add commentary.

One run per cell used the 32,768-position context, XMX, a 13,824 MiB
cache and a separate 41-input, 48-output warm-up. No input was reused.
The generation limit was the remaining capacity including the first
output from prefill. Rates exclude that first output. The 16K run
ended at the model's end-of-turn token before reaching its limit.

| Input IDs | Output IDs | Decode | Prefill, tok/s | Decode, tok/s | Accepted / offered |
| ---: | ---: | --- | ---: | ---: | ---: |
| 16,384 | 16,302 | 72bf4c78 direct | 285.22 | 47.723 | — |
| 16,384 | 16,302 | 9dfeada8 MTP | 297.15 | 199.572 | 15,782 / 18,363 |
| 16,384 | 16,302 | 2492333d MTP | 297.40 | 241.323 | 16,118 / 16,553 |
| 32,257 | 512 | 72bf4c78 direct | 283.13 | 46.482 | — |
| 32,257 | 512 | 9dfeada8 MTP | 295.11 | 210.901 | 486 / 493 |
| 32,257 | 512 | 2492333d MTP | 296.66 | 211.443 | 486 / 493 |

The two MTP builds matched every direct ID at both lengths.
At 16K, learning short edits reduced rejected proposals from 2,581
to 435 and elapsed decode time from 81.68 to 67.55 s. Across
overlapping 512-step windows the minimum and median rates improved
from 127.53 and 197.90 to 177.47 and 251.29 tok/s. Delivery is bursty
when the target confirms long continuations. Peak sampled Xe
residency was 15,937,576 KiB and no sample showed missing memory.

Token equivalence checks the engine. We separately checked how
well the model followed the instruction. In the 16K source, 51
standalone lowercase occurrences of `prompt` became zero in the
response. The `input` count rose from 31 to 82. The response
differed on 15 of 1,009 lines from the literal replacement, including
changes to capitalization, plurals and articles. The 32K response
started with 136 characters of commentary and then copied 1,775
characters before reaching its limit, without encountering a
replacement in the copied text. These rates are specific to document
reuse. For free generation see the [continuous decode test](#continuous-decode-from-16384-to-32768-positions).

The files `paper.py`, `paper{16,32}-*.{log,measure}`, `papercheck.py`
and `paperquality.py` under `benchmarks/b50-limit-72bf4c78/`
record the workload, full greedy outputs and measurements.

### When to store a verified recurrent update

The first input of a verification block always commits. We tested
storing the state at that point and skipping the first update on the
next replay. The first experiment kept one strategy per request.
Storing early for five inputs improved the aggregate rate from
119.442 to 119.898 tok/s. But even single-input steps, which never
took the new branch, were 89 µs faster in those runs.

We repeated the comparison on `a461d5f9` with the strategy changing
every 16 blocks. Each position saw each of the four strategies eight
times. All 32 generations of 512 IDs matched. The table uses all
1,360 paired block positions for throughput. Mean changes and their
standard errors use the 1,336 pairs left after skipping the first
nine output positions and applying the 70–130% time filter per width.

| Store after the first input | MTP, tok/s | Extra µs/block |
| --- | ---: | ---: |
| Current replay | 119.849 | 0 |
| Always, omit its update record | 119.907 | −11.2 ± 8.6 |
| Only after pending replay | 119.931 | −16.5 ± 8.5 |
| Only for five inputs | 119.862 | −0.8 ± 8.3 |

The apparent benefit for five inputs disappeared. We kept the original
replay order. See `seedcommit-m.summary`, `seedpair-m.summary` and
`seedShift.py` in `benchmarks/b50-limit-72bf4c78/`.

### Ahead-of-time compilation for Battlemage

We built identical sources from `534efa08` with the normal Level Zero
JIT and with `-fsycl-targets=spir64_gen -Xsycl-target-backend=spir64_gen "-device bmg"`.
The native build passed 4/4 GPU checks. Two warm 512-output requests
per process in A/B/B/A order gave medians of 64.005 and 64.167 tok/s
for direct decode and 118.977 and 119.077 tok/s with MTP. All 8,192
output IDs matched. This measures steady-state execution only.

We retained the portable build. The native executable is useful for
inspecting register use and spills, but the differences in these
measurements are small. See `aot-dp-{d,m}-*.log`, `bmgAot1-gpu.log`
and `bmgAot1-build/build.ninja` in `benchmarks/b50-limit-72bf4c78/`.

### Uploading sparse positions during the KV update

With BMG G21, XMX and host USM, the short sparse path can stage
each row of 2,048 selected keys plus up to three causal keys in the
kernel that appends K and V. Each token has 4,608 lanes in this
kernel. Its first lanes copy the selected positions while the group
also normalizes and rotates its query or key. The next command on the
in-order queue consumes the indices. Separate host slices protect
each run through the wait for the output projection. Other shapes
keep the explicit copy.

We compared matching positions in alternating order. At 4,096 inputs
we used four warm 512-ID requests per path. At 16,384 inputs we used
two warm 16,385-ID generations of the JSON Lines prompt per path,
ending at the 32,768-position limit. Rates use every measured block,
including rejections. Mean savings and standard errors use pairs
after the first nine output positions and the 70–130% time filter.

| Input and path | Explicit copy, tok/s | Fused copy, tok/s | Saved µs/block | Paired samples |
| --- | ---: | ---: | ---: | ---: |
| 4,096 direct | 62.822 | 62.980 | 41.2 ± 7.9 | 1,004 / 1,022 |
| 4,096 MTP | 122.693 | 123.364 | 73.1 ± 18.2 | 298 / 306 |
| 16,384 direct | 62.279 | 62.395 | 29.7 ± 1.4 | 16,375 / 16,384 |
| 16,384 MTP | 107.124 | 107.364 | 58.8 ± 8.3 | 5,875 / 5,882 |

All 69,636 output IDs matched the direct references. The 4K run
used the proposed path on `a461d5f9` with a diagnostic switch. The
longer run used a prototype with six upload strategies, comparing
just the original copy and the fused path. CPU 3/3 and GPU 4/4
passed on the production candidate. All 19,865,600 FP32 logits
in the short and sparse checks matched byte for byte.

See `pr4k-{d,m}-4096.summary`, `position-pair-{d,m}.summary`,
`posP1-cpu.log` and `check-posP1.log` in
`benchmarks/b50-limit-72bf4c78/`.

### Learning a second edit in the same verification block

When the target has confirmed three unchanged IDs after a correction,
a later mismatch in the same output can start a second edit. Keep the
first correction and wait for evidence after the second. Each step
consumes one of the six request-local edit slots. All proposed tokens
still go through the full target model.

The comparison used separate processes based on `a461d5f9`, a 48-ID
warm-up and the same 512-output limit. The rates combine all timed
tokens and decode times. Each process reproduced the 12,917 direct
reference IDs, including early stops.

| Editing prompts | Before, tok/s | After, tok/s | Accepted / offered after |
| --- | ---: | ---: | ---: |
| 8 development | 169.994 | 170.323 | 3,163 / 3,679 |
| 10 held out | 182.113 | 200.927 | 4,172 / 4,457 |
| 10 additional | 152.895 | 152.754 | 4,140 / 5,105 |

Almost all the improvement came from one held-out request with
two repeated substitutions. It went from 409/680 to 495/502 accepted
proposals and from 113.003 to 237.110 tok/s. The additional set lost
three accepted proposals. CPU CTest passed 3/3, GPU CTest 4/4. The
lookup tests cover a partial second correction and two corrections
confirmed together. A local ASan/UBSan run exercised 1,409,689
lookup decisions on 16,000 randomized prompts.

A separate repeat of the original single-edit change with production
binaries measured 140.346 to 169.500 tok/s on development prompts
and 139.733 to 182.759 tok/s on the held-out set. See
`lk-final-re-*.paired`, `lk-chain-ab-*.paired` and
`lkChainB-{cpu,gpu}.log` in `benchmarks/b50-limit-72bf4c78/`.

### Normalizing the next mixer during short verification

For two to five verified inputs the worker updating a residual row
can also normalize it into the next mixer's upload buffer. This
removes one parallel loop per eligible mixer. We keep the original
multiply and addition order within each row. A layer with a PLE
update prepares its own input after the update. A scalar fallback,
a non-merged mixer and the end of the network leave no prepared input.

We alternated the implementations at matching positions in 16 warm
512-ID list requests. Across 1,336 paired blocks out of 1,360, elapsed
time fell by 99.8 ± 6.6 µs per block (mean difference and standard
error). Raw rates rose from 120.208 to 120.686 tok/s. The four batch
sizes saved 80, 107, 123 and 149 µs respectively. Separate processes
gave a smaller gain of 0.19 ± 0.11% across six pairs, with medians of
119.412 and 119.739 tok/s over twelve runs per build.

The candidate passed all three CPU and four GPU tests including XMX.
All 333,742,080 committed FP32 scores and 1,344 IDs matched the direct
reference on list, repeat and edit, including 62 blocks with at least
one rejected proposal. A separate audit of the preceding two-edit
lookup change also matched those requests and the 960-ID double
rename (another 238,387,200 scores).

See `rms-fine.summary`, `rms-{ab,re}-m-*.log`, `rmsP1-{cpu,gpu}.log`,
`audit-rms-audit.log` and `audit-lk-chain-audit.log` under
`benchmarks/b50-limit-72bf4c78/`.

### Separating IQ fields within one expert matrix

The B50 resident layout stores four adjacent rows together. We tested
two ways to rearrange the eight blocks of each 2,048-column gate
or up tile without changing its size. In layout I, IQ3_S used separate
code, sign, high bit, factor and scale arrays. IQ2_S grouped
the codes and signs separately from the other fields. In layout II, both
formats used the latter split. The down matrices were unchanged.

| Independent builds, warm median tok/s | Control | Trial |
| --- | ---: | ---: |
| I, direct | 64.989 | 64.734 |
| I, MTP | 121.040 | 120.867 |
| II, direct | 65.263 | 65.072 |
| II, MTP | 121.085 | 121.033 |

Each line uses four 512-ID requests per build in A/B/B/A process
order. All 16,384 IDs matched.
In a separate experiment, one executable rotated seven layouts
over 28 direct and 28 MTP requests. Layout I cost an extra
906 ± 23 µs per MTP block. The independent builds showed a smaller effect. We retained neither layout.

A separate test used 256 real gate and up matrices for each of
IQ3_S and IQ2_S, accessed eight at a time in shuffled order. We
tested the existing kernel and 33 variants per format. Duplicating
or compressing the grid in local memory did not beat a single
uncompressed copy. The fastest IQ3_S run took 49.10 µs and the
fastest IQ2_S run took 35.99 µs. Every output matched bit for bit.

See `plane-{d,m}.summary`, `flat-ab-*.log`, `flat3-ab-*.log` and
`bankGrid1.{cpp,log}` under `benchmarks/b50-limit-72bf4c78/`.

### Optional host vocabulary projection on the B50

The default presets still score the complete vocabulary on the GPU.
For the 248,320-row Q6_K output matrix with width 2,048, the optional
`--host-vocab` flag assigns the last 48,595 rows to the CPU. Five
39,945-row chunks remain on the B50. The host reads 81,639,600 bytes
per eligible projection from the original mapping. There is no new
weight copy, and the GGUF quantization and device cache are unchanged.
Both processors use the same normalized inputs and FP32 accumulation
order. MTP proposals, uncached projections and batches above five
rows retain their existing paths.

This option needs a BMG G21 device, resident experts, a SYCL build with
TBB, and an x86-64 host with AVX2, AVX-512F, F16C and FMA. It uses
the existing six-thread arena. On the first use at each batch size
from one to five, the engine also scores the entire vocabulary on the
GPU and compares every CPU score bit for bit. A mismatch disables the
split for the rest of the session and uses the full GPU result.
A successful check logs `host_vocab_verified=48595` and the batch size.
The two sets of tile winners remain in token order, including short
tiles at the ends of chunks. Equal scores keep the lowest ID.

On the Ryzen 9 9900X, submitting a copy to pageable host memory
before calculating the CPU rows serialized the two processors. We
submit that copy after the host projection. In a rotating test the
median time for the single-input vocabulary stage was 2,019 µs for
the GPU alone, 2,961 µs with the early copy and 1,618 µs with the
deferred copy. The corresponding five-input times were 2,335, 3,637
and 1,871 µs. Host memory traffic and CPU load can erase this gain.

| Warm 62-input list, 512 outputs | GPU vocabulary | Split vocabulary |
| --- | ---: | ---: |
| Direct median, tok/s | 64.463 | 66.078 |
| MTP median, tok/s | 119.665 | 121.810 |

These A/B/B/A measurements used two timed requests per process
after warm-up, four runs per setting and mode. CPU tests also ran
during part of this comparison. All 8,192 output IDs
matched. The separate list, copy and edit audit matched 1,344 IDs
and 333,742,080 committed scores, including 62 verification blocks
with rejected proposals. The B50 projection tests also compared all
one- through five-input CPU logits with the device for a randomized
fixture. The peak tests cover signed zero, ties and non-finite scores.

To compare on a different host, warm up both processes and reuse the
same direct reference. Add `--mtp` to the second command to measure
verified generation. The reference file contains all output IDs.

```bash
PROMPT='Escribe una lista numerada del 1 al 500 con una fruta o verdura en cada línea. Se admiten repeticiones. Empieza por el número 1.'
python3 -m tools.sycl_decode_bench --sustained --tokens 512 --runs 3 \
    --prompt "$PROMPT" --write-reference direct.json
python3 -m tools.sycl_decode_bench --sustained --tokens 512 --runs 3 \
    --prompt "$PROMPT" --host-vocab --reference direct.json
```

See `hysync-{d,m}.stats`, `hostAVX-*.log`, `hvCheck3-{cpu,gpu}.log`
and `audit-hv3-audit.log` under `benchmarks/b50-limit-72bf4c78/`.

### Installed B50 decode results at f1e791ad

We installed this build in the Intel workspace after all three CPU
and four GPU tests passed. Standalone XMX passed four FP16/INT8
matrix shapes and six sparse attention cases. All 18 Python tests
for the benchmark, traffic model and Xe monitor passed with the
reference weights available. The resident presets still use XMX and
a 13,824 MiB weight cache. Both MTP and host vocabulary scoring are
opt-in. There was no change to the model files or card power limit.

| Input IDs | Context limit | Prefill, tok/s | Direct decode, tok/s |
| ---: | ---: | ---: | ---: |
| 62 | 2,048 | 223.47 | 64.513 |
| 16,384 | 32,768 | 313.59 | 61.995 |
| 32,257 | 32,768 | 311.25 | 61.961 |

These runs used 512 outputs on the numbered list, with synthetic
padding for the longer prompts. The first line is a warm median,
and the two longer requests each followed a 48-output warm-up.
Every ID matched its saved reference. For 4,096 inputs the cold
logits were identical to the cold control. Both builds showed the
same first cold versus warm difference at ID 31. See
[first-request consistency](#first-request-consistency-with-resident-projections).

We then checked 1,536-output requests on the installed executable
with `--sustained` and the saved direct IDs in `hot-1536.json`.
The GPU vocabulary MTP entry uses the median of two runs. Each
other entry is one run with Xe monitoring. These rates include
the changing proposal acceptance over the longer generation.

| Vocabulary | Direct, tok/s | Verified MTP, tok/s |
| --- | ---: | ---: |
| GPU | 63.663 | 114.394 |
| GPU and CPU | 64.880 | 116.660 |

All 7,680 timed output IDs matched. All 242 monitored samples
reported PL2 and no nonresident device memory. Card power averaged
70.0 W in each of the three monitored runs. Peak package and memory
temperatures were 68 °C and 70 °C. These readings cover the card.
The split also uses host power and memory bandwidth. The figures
describe this machine and prompt at the factory power limit.

See `verify-b50Stop1.log`, `b50Stop1512.log`, `b50Stop1-long512.log`,
`full32-b50Stop1.log` and `installed-f1e791ad*.log` under
`benchmarks/b50-limit-72bf4c78/`. The previous binaries and files
are in `before-f1e791ad.tar` with checksums in `before-f1e791ad.json`.

## Dense qwen35 models

The SYCL engine also accepts dense `qwen35` GGUFs: one residual stream through
weighted RMSNorm, dense SwiGLU feed-forward blocks, GatedDeltaNet layers whose
separate `attn_qkv` and `attn_gate` projections and `ssm_beta` / `ssm_alpha`
projections run on the device, and full attention on the device for 256-channel
heads. The GatedDeltaNet output gate uses SiLU(z) on `qwen35`, whereas
`qwen4exp` keeps sigmoid(z) and its merged projections. Every new kernel path is
gated on the architecture/feature flags, so `qwen4exp` keeps its original cache
and kernel sequence. The dense device FFN and its host fallback report apply
only when `arch().name == "qwen35"`; another dense arch keeps the base host
SwiGLU path. A `block_count` that counts an absent MTP block is reduced by
`nextn_predict_layers` in `qwen4::Model` as on the native engine; SYCL MTP
itself remains restricted to `qwen4exp` MoE models and `--host-vocab` to
`qwen4exp`. Dense `qwen35` MTP verification is refused, so its prompt and
single-token paths are the only recurrent paths.

Device selection keeps the base `36a19d58` behaviour: the first Intel GPU in
`sycl::device::get_devices(gpu)` order, which is the OpenCL backend on this
machine unless `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` is set. The device line
reports `backend=<opencl|level_zero>`. The parity tool sets
`ONEAPI_DEVICE_SELECTOR=level_zero:gpu` for its device runs when the caller did
not set one and asserts `backend=level_zero`; every device command below sets
the selector explicitly.

`main` terminates the prompt task arena and calls
`oneapi::tbb::finalize(handle, std::nothrow)` before returning, logging
`SYCL prompt TBB finalize failed` on stderr if it returns false. AUDITOR measured
the exit crash as TBB RML worker threads unloading libraries concurrently with
the GPU driver's `dlclose` at process exit; explicit finalize removes it without
changing the base device selection.

For a `qwen35` model, the engine classifies every block's device paths at load
time, before READY: attention head width 256 and its tensors, GatedDeltaNet
128-channel state / four taps / merged or separate tensor presence, dense FFN
tensor presence (only when `arch().moe` is false; MoE checkpoints with
`--preload-experts` run expert preload before classification so the remaining
budget matches runtime fits), and whether each chain fits `--cache-mib` with
the per-tensor chunk bound. The static list is reported in the startup stderr
line, the `INFO` capability line and the exit line:
`SYCL ... backend=<...> cache_mib=... arch=qwen35 host_layers=N host_layer_list=... host_calls=0 allow_host_layers=<0|1>`,
`INFO engine=qwen4-sycl ... arch=qwen35 host_layers=N host_layer_list=... allow_host_layers=<0|1> ...`,
and `SYCL qwen35 host_layers=N host_calls=M` at exit. `host_calls` counts runtime
invocations only, is separate from the static `host_layers` count, and is not
included in the INFO line (it is always zero there). Without
`--allow-host-layers`, any nonempty static list refuses to start with
`SYCL qwen35 layers without an Intel GPU path: <list>; refusing to start (use
--allow-host-layers)` and prints no nonzero runtime host count. With the flag the
engine starts, logs each device-less call as `SYCL qwen35 host call: <layer>`, and
counts it in `host_calls`. `--scalar-reference` skips classification and reports
`host_layers=n/a` in the startup and exit lines; `--cpu` remains an explicit
mode and is not refused.

Matrix projections run on the SYCL device whenever a device queue exists.
Attention, recurrence, batched dense FFN and single-token dense FFN (`dense_ffn`)
run on the device when their static chain exists; if a dense FFN chain does not
fit, `blk.N.ffn` is itself listed as a host layer and `host_calls` accounts for
its host elementwise SwiGLU fallback. Host-side weighted RMSNorm (mixer
normalization) remains host elementwise glue as on `qwen4exp`. With
`--cache-mib 0` or `1`, qwen35's attention/recurrent/FFN chains fail the
per-tensor and chain fit, so every layer is listed and refused unless
`--allow-host-layers` is given; `qwen4exp` instead streams matrices through its
cache and can run without any host fallback. That asymmetry is intentional.

Build and check the selected device as usual in the oneAPI shell; wrap B50 runs
in `flock /tmp/tintero-b50.lock` when other agents may use the card.

```sh
source /opt/intel/oneapi/setvars.sh
ONEAPI_DEVICE_SELECTOR=level_zero:gpu sycl-ls
cmake -S . -B build-sycl -DCMAKE_CXX_COMPILER=icpx -DTINTERO_ENABLE_SYCL=ON \
  -DPython3_EXECUTABLE="$(command -v python3)"
cmake --build build-sycl -j2
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  ctest --test-dir build-sycl --output-on-failure
```

The parity tool builds synthetic dense `qwen35` GGUFs (four blocks, including
`block_count = 5` with one absent prediction block) with uniform matrix
formats, compares prompt logits and greedy tokens of the SYCL engine on the
Intel GPU against the explicit scalar reference (`--scalar-reference`), checks
the exit code, the `backend=level_zero` device line, `host_layers=0
host_layer_list=none host_calls=0` and the final exit line. Prompt length 260
crosses the 256-token prefill chunk. It also accepts `--model` and `--prompts`
for an external `qwen35` GGUF, decodes the generated tokens with the model's own
tokenizer, and has `--narrow-refusal-check` for the 64-channel-head refusal and
allow path.

```sh
# Python has NumPy and gguf (docker/requirements.txt); here an existing Python 3.12 venv was used.
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu python3 \
  tools/qwen35_sycl_parity.py build-sycl/tintero-qwen4-sycl \
  --weight-types F32,BF16,Q8_0,Q4_K,Q6_K --prompt-lengths 6,40,260 --gen 6 --cache-mib 512
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu python3 \
  tools/qwen35_sycl_parity.py build-sycl/tintero-qwen4-sycl \
  --narrow-refusal-check --cache-mib 512
```

Measured on the Arc Pro B50 (`07:00.0`, Level Zero `Intel(R) Arc(TM) Pro B50
Graphics backend=level_zero`, oneAPI 2026.2.1 with the 26.44.40734.11 compute
runtime); three consecutive full runs were byte-identical in their report.
Prompt columns use row 0 (the last prompt token); "all" pools the six dumped rows
(prompt and five decoded steps). Every row matched `argmax_rows=6/6`,
`greedy_tokens=6/6`, `host_layers=0 host_layer_list=none host_calls=0`.

| Format | Prompt tokens | Prompt max \|Δ\| | Prompt mean \|Δ\| | All max \|Δ\| | All mean \|Δ\| |
| --- | ---: | ---: | ---: | ---: | ---: |
| F32 | 6 | 3.999e-5 | 1.303e-5 | 7.397e-5 | 1.521e-5 |
| F32 | 40 | 2.819e-5 | 9.053e-6 | 3.189e-5 | 7.325e-6 |
| F32 | 260 | 2.407e-5 | 5.999e-6 | 2.407e-5 | 4.491e-6 |
| BF16 | 6 | 2.301e-5 | 7.466e-6 | 3.561e-5 | 5.476e-6 |
| BF16 | 40 | 2.086e-5 | 7.211e-6 | 2.861e-5 | 7.144e-6 |
| BF16 | 260 | 1.617e-5 | 4.757e-6 | 1.617e-5 | 3.964e-6 |
| Q8_0 | 6 | 1.788e-5 | 4.994e-6 | 1.575e-4 | 1.440e-5 |
| Q8_0 | 40 | 3.910e-5 | 7.548e-6 | 3.910e-5 | 6.714e-6 |
| Q8_0 | 260 | 1.305e-5 | 4.231e-6 | 2.027e-5 | 4.416e-6 |
| Q4_K | 6 | 1.526e-5 | 3.129e-6 | 3.052e-5 | 3.564e-6 |
| Q4_K | 40 | 3.052e-5 | 3.323e-6 | 3.052e-5 | 6.489e-6 |
| Q4_K | 260 | 3.052e-5 | 4.515e-6 | 3.052e-5 | 4.043e-6 |
| Q6_K | 6 | 7.051e-5 | 1.369e-5 | 1.178e-4 | 1.598e-5 |
| Q6_K | 40 | 7.057e-5 | 1.090e-5 | 7.057e-5 | 1.245e-5 |
| Q6_K | 260 | 2.146e-5 | 4.825e-6 | 4.411e-5 | 6.215e-6 |

On the real Qwen3.5-2B Decider GGUFs (24 blocks, width 2048, 256-channel
attention heads, 128-channel GDN heads, 16 key/value GDN heads, tied
`token_embd` output head, 248,320 vocabulary entries, no MTP tensors), the same
tool compared the full host reference for both files. `host_layers=0
host_layer_list=none host_calls=0` in both runs; all greedily generated tokens
and row argmax IDs agreed. Q8_0 preloaded 1,998,856,192 bytes and Q4_K_M
1,261,240,320 bytes with `--cache-mib 4096 --preload-projections`.

```sh
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  build-sycl/tintero-qwen4-sycl \
  --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --tokens 8482,6511,401,54614,1477 --gen 10 --max-context 2048 \
  --cache-mib 4096 --preload-projections
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu python3 \
  tools/qwen35_sycl_parity.py build-sycl/tintero-qwen4-sycl \
  --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --prompts "8482,6511,401,54614,1477;17,10,17,28" --gen 3 \
  --max-context 2048 --cache-mib 4096
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu python3 \
  tools/qwen35_sycl_parity.py build-sycl/tintero-qwen4-sycl \
  --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf \
  --prompts "8482,6511,401,54614,1477;760,6511,314,9338,369" --gen 3 \
  --max-context 2048 --cache-mib 4096
```

The Q8_0 regeneration from `"La capital de España es"` (token IDs
`8482,6511,401,54614,1477`) is `" Madrid.\nTrue\nFalse\n\n<think>\nWe"`; the
Q4_K_M regeneration from `"The capital of France is"` is
`" Paris.\nA. True\nB. False"`.

| Model | Prompt | Prompt max \|Δ\| | Prompt mean \|Δ\| | All max \|Δ\| | All mean \|Δ\| | Argmax rows | Greedy tokens | Continuation |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Q8_0 | La capital de España es | 3.939e-4 | 2.355e-5 | 3.939e-4 | 2.422e-5 | 3/3 | 3/3 | ` Madrid.\n` |
| Q8_0 | 2+2= | 9.608e-5 | 1.600e-5 | 1.942e-4 | 2.167e-5 | 3/3 | 3/3 | `4\n\n<think>` |
| Q4_K_M | La capital de España es | 3.415e-4 | 3.881e-5 | 3.415e-4 | 3.181e-5 | 3/3 | 3/3 | ` Madrid.\n` |
| Q4_K_M | The capital of France is | 1.228e-4 | 1.840e-5 | 2.179e-4 | 2.480e-5 | 3/3 | 3/3 | ` Paris.\n` |

The narrow refusal check (Q8_0 synthetic model with 64-channel attention heads,
prompt length 6 with `--gen 6`, i.e. six prompt tokens and five decode steps)
produced on the refused run `Qwen4 SYCL: SYCL qwen35 layers without an Intel GPU
path: blk.3.attention; refusing to start (use --allow-host-layers)` with rc 1 and
no READY/INFO and no nonzero runtime host count; on the `--allow-host-layers` run
it started with `host_layers=1 host_layer_list=blk.3.attention host_calls=0
allow_host_layers=1` and exited with `SYCL qwen35 host_layers=1 host_calls=11`.
The exact tool command is in the parity command above. In `--serve` mode the
refused run exits before READY with the same stderr message; the allowed run
prints
`INFO engine=qwen4-sycl ... arch=qwen35 host_layers=1 host_layer_list=blk.3.attention allow_host_layers=1 ...`
followed by `READY 320 stop`. With `ONEAPI_DEVICE_SELECTOR` unset the engine
picks OpenCL (`backend=opencl`), the same as the base binary; with
`ONEAPI_DEVICE_SELECTOR=level_zero:gpu` it reports `backend=level_zero`. The
fresh-GGUF crash runs with the reverted selection and selector unset (OpenCL
picked) gave 0 crashes in 300 plain runs (F32/BF16/Q8_0/Q4_K/Q6_K, prompts
6/40/260, half with `--preload-projections`) and 0 crashes in 100 runs under gdb;
100 plain runs with `level_zero:gpu` also gave 0 crashes. `TBB finalize` failure
logging was added and did not fire. The existing SYCL suite passed 3/3 tests on
the B50 (`sycl_projection`, `sycl_gguf`, `sycl_qwen4`) and 3/3 on the OpenCL CPU
build (`--cpu`). A miniature `qwen4exp` model produced byte-identical logit dumps
to the base `36a19d58` binary with `ONEAPI_DEVICE_SELECTOR` unset and with
`level_zero:gpu`, at `--cache-mib 512`, `512 --preload-experts` and `0`. The
35B-A3B `qwen4exp` GGUF is not present on this machine; its full-model benchmark
could not be rerun.

### System One SCORE on dense qwen35

The SYCL engine also implements the opt-in System One `SCORE` command for
dense `qwen35` models (`--decision`; contract v2 in
[docs/systemone/CONTRACT.md](systemone/CONTRACT.md) and details in
[docs/systemone/SCORE.md](systemone/SCORE.md)). Phase 1 recomputes each row
from a clean state (`supports_snapshot() == false`) using the full float32
output head; `SCORE` runs exclusively between serve commands. Without
`--decision` `INFO`/`READY` and `GEN` are unchanged and any `SCORE` line is
answered with one `SERR <rid> decision_disabled ...` line. With `--decision`
the engine serves `SL`/`SDONE`/`SERR` lines and keeps the SO-M05a load-time
refusal (`host_layers=0`, `host_calls=0`, no `--allow-host-layers` on the
B50). Check it with `tools/systemone/score_check.py --backend sycl` and the
SYCL CTest `sycl_score`; the B50 commands use
`flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu ...`.
