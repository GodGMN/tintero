# Qwen4 DFlash2 on a single NVIDIA GPU

RadixArk's DFlash2 is a separate 395M-parameter drafter for Qwen4-35B-A3B. The Q4_K_M target model still verifies its proposals. We tested the Q8_0 GGUF conversion against the same target and prompts as two-token MTP. [Drafter model card](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) · [GGUF files](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/968bfc9877f4b31a46abe753342e83eb85fb830d)

## Coding results on the L4

We ran one active chat, the same Q4_K_M weights, GPU sampling and four uncached prompts for Python, TypeScript, PostgreSQL and Rust. Each generated 192 tokens. The timing includes verification of the draft. With the stock target library, two-token MTP was faster than seven-token DFlash2 in both matched repeats. Changing the target features reversed that result.

| Dedicated L4, greedy | Decode, tokens/s across fresh processes |
|---|---:|
| Target only | 65.1 |
| MTP, two tokens | 92.8–94.4 |
| Stock DFlash2, seven tokens | 82.6–83.5 |
| DFlash2 with the target change, seven tokens | 121.4–130.6 |

The MTP and modified DFlash2 ranges cover three launches, stock DFlash2 two and target-only one. Counting the whole short request, the two matched repeat runs measured 86–87 tokens/s for MTP and 116 for modified DFlash2.

With sampling enabled (temperature 0.6, top-p 0.9, top-k 20), we compared draft widths using two seeds and reversed the launch order. MTP at width two delivered 86.6 and 90.9 tokens/s. Modified DFlash2 at width five delivered 117.0 and 133.6, and at width seven it delivered 121.2 and 121.9. A third seed run twice at width seven gave 90.8 and 110.6, so measure with the sampling settings and code you use.

We also tried the BF16 DFlash2 head. It ran out of CUDA memory mid-request on the dedicated fit at both 192 and 1,024 MiB margins. Placing the first three layers' experts in host memory let both formats complete: BF16 delivered 99–104 tokens/s, Q8 107–108 under identical placement. The Q8 profile above kept the higher-throughput placement.

In the 16 executable checks, the plain target, stock DFlash2 and the modified DFlash2 each passed eight Python exercises and seven SQLite queries. The full-function edit also passed its syntax-tree check. At the same seven-token draft width the compiled variants matched each other's tokens on the four greedy code prompts. Three of the four speculative continuations differed from plain greedy decoding.

## Expert offload with a 12 GB memory budget

A separate allocation left 11,599 MiB free before startup on the L4. We kept the routed experts in host memory, with a 7 GiB cache and initially 100% CPU processing of cache misses. Two passes in opposite order used an 8,192-token slot, GPU sampling and the default memory margin.

| Profile, 100% CPU misses | Four short coding prompts, decode | Complete edit with 6,410 input tokens |
|---|---:|---:|
| Q4 MTP, two-token draft | 46.5–49.3 tokens/s | 39.3–39.6 s |
| Q8 DFlash2, seven-token draft with target change | 52.0–54.1 tokens/s | 34.9–35.2 s |

Allowing 5% of misses to upload new experts gave 57.4–59.0 tokens/s with MTP and 70.2–73.2 with modified DFlash2 on the same short coding prompts. The complete edits took 37.2–37.3 seconds with MTP and 33.65–34.05 seconds with DFlash2. About 30 seconds in each request went into reading the source files.

All measured long edits produced 420 tokens and passed the full-function check. The measurements used a Linux Xeon host. A physical RTX 4070 under Windows remains untested. A 7.5 GiB expert cache on the same limited L4 loaded but ran out of CUDA memory during generation with MTP. Pinning the last four expert layers to the GPU and using a smaller cache for the rest gave similar short-prompt rates to the 7 GiB cache.

## Build the tested runtime

The modified DFlash2 results depend on a change to the target model's hidden states. At the layers DFlash2 reads, stock llama.cpp b12969 gives it the mean across Qwen4's residual streams. The change supplies the learned mixture that feeds attention. With five proposals on the L4 this raised the accepted fraction from 35.5% to 60.1% over four code completions. [Upstream source](https://github.com/ggml-org/llama.cpp/blob/74e7f44650e264c311e777cd894e24f9847dc050/src/models/qwen4exp.cpp) · [winjw7's change](https://github.com/winjw7/llama.cpp/commit/eba0494f349858e208317b8e845ff036d936f3f0)

From a CUDA development environment with Git and CMake, create a separate llama.cpp checkout. The commands below target Ada (SM 89), which includes the L4 and RTX 4070.

```sh
git init llama-qwen4-dflash
cd llama-qwen4-dflash
git fetch --depth=1 https://github.com/ggml-org/llama.cpp.git 74e7f44650e264c311e777cd894e24f9847dc050
git checkout --detach FETCH_HEAD
git fetch --depth=2 https://github.com/winjw7/llama.cpp.git eba0494f349858e208317b8e845ff036d936f3f0
git diff FETCH_HEAD^ FETCH_HEAD -- src/models/qwen4exp.cpp > qwen4-dflash.patch
git apply --check qwen4-dflash.patch
git apply qwen4-dflash.patch
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --target llama-server -j 4
```

## Run from the Tintero checkout

Put the Q4_K_M target and the Q8_0 DFlash2 GGUF in `models/`. On the dedicated L4, run:

```sh
LLAMA_ARG_BACKEND_SAMPLING=1 \
LLAMA_ARG_FIT_TARGET=192 \
LLAMA_ARG_SPEC_TYPE=draft-dflash2 \
LLAMA_ARG_SPEC_DRAFT_MODEL=models/dflash2-Qwen4-35B-A3B-Q8_0.gguf \
LLAMA_ARG_SPEC_DRAFT_N_MAX=7 \
./tintero.sh --config docs/qwen4/q4-k-m.json \
  --llama-bin /path/to/llama-qwen4-dflash/build/bin/llama-server \
  --model models/Qwen4-35B-A3B-Q4_K_M.gguf
```

For the constrained profile, omit the dedicated-card `LLAMA_ARG_FIT_TARGET` override and set the variables below. Set `context` to 8192 in a copy of the preset to reproduce the long-edit test. On Windows, point `--llama-bin` at the matching CUDA `llama-server.exe`.

```powershell
$env:LLAMA_ARG_BACKEND_SAMPLING = "1"
$env:LLAMA_ARG_CPU_MOE = "1"
$env:LLAMA_ARG_MOE_CACHE_MIB = "7168"
$env:LLAMA_ARG_MOE_CACHE_CPU_SHARE = "0.95"
$env:LLAMA_ARG_SPEC_TYPE = "draft-dflash2"
$env:LLAMA_ARG_SPEC_DRAFT_MODEL = (Resolve-Path ".\models\dflash2-Qwen4-35B-A3B-Q8_0.gguf").Path
$env:LLAMA_ARG_SPEC_DRAFT_N_MAX = "7"
```

Measure your own code workload with `tools/ik2_http_bench.py --suite code`. [Benchmark command and 12 GB expert-cache setup](CODING.md)
