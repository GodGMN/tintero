# Experimental Intel SYCL backend

The initial target is the Intel Arc Pro B50. The hybrid Qwen4 engine uses SYCL
for dense, shared-expert and routed-expert matrix-vector products. The existing
Qwen4 reference model runs the remaining work on the host, including attention,
KV state, recurrence, routing, normalization and sampling. Each projection
synchronizes with the host. This implementation prioritizes numerical verification.

The engine supports serial text generation. Image inputs, LoRA, speculative
decoding, concurrent slots, Intel GPU telemetry and Inkling inference are outside
this first implementation.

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
the printed device name. A missing Intel GPU is an error. CPU execution
requires an explicit option. Use a separate build directory from HIP or CUDA.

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
Only selected expert slices are staged. The weight budget is capped at 75%
of reported device memory. It excludes runtime allocations, host copies and
KV state. Set `--cache-mib 0` to stream all matrices. On exit, the engine prints
cache hits, misses and byte counts. Staged bytes count buffers created on
cache misses, not measured PCIe traffic.

## Numerical checks

For one 2D tensor, pass its actual shard and name to the diagnostic.

```sh
build-intel/tintero-sycl-check models/model.gguf output.weight
```

It checks up to 64 rows against a scalar reference with a deterministic input.
The width limit is 1,048,576 elements. Non-finite results and absolute errors
above `1e-4 * (1 + abs(reference))` fail. Q8_0 and Q4_K have specialized kernels.
The general kernel shares the Qwen4 scalar decoders for F32, F16, BF16, Q5_0,
Q2_K, Q3_K, Q5_K, Q6_K, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S,
IQ4_NL and IQ4_XS.

## Development without an Intel GPU

With a SYCL CPU runtime visible in `sycl-ls`, configure a separate build
with `-DTINTERO_SYCL_TEST_CPU=ON` in addition to the SYCL flags above.
This adds `--cpu` to CTest commands. Both executables also accept `--cpu`
for manual tests. The engine's `--scalar-reference` bypasses SYCL entirely
for matrix products and accumulates in double precision.

The Qwen4 smoke test generates two miniature mixed-quantization models, expands
their weights independently with Python's gguf package and compares greedy
tokens and logits against the expanded FP32 models. It exercises split files,
cache eviction, sparse attention and the server's StrataEngine protocol,
including cancellation and subsequent requests.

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
