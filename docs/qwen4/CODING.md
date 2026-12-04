# External baseline for Qwen4 coding on CUDA

These measurements use the standalone llama.cpp server as a reference for [native Tintero](README.md), with Q4_K_M weights, one slot and a 2,048-token context. The tests below used b12970 (`2d4f84836`). For MTP, download the matching 1.29 GB `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` alongside the 36.0 GB main GGUF. [Weights and MTP head](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)

## Run on a 12 GB NVIDIA card

From PowerShell at the repository root, with `llama-server.exe` on PATH and both files in `models`:

```powershell
$env:LLAMA_ARG_BACKEND_SAMPLING = "1"
$env:LLAMA_ARG_SPEC_TYPE = "draft-mtp"
$env:LLAMA_ARG_SPEC_DRAFT_MODEL = (Resolve-Path ".\models\mtp-Qwen4-35B-A3B-Q4_K_M.gguf").Path
$env:LLAMA_ARG_SPEC_DRAFT_N_MAX = "1"
llama-server.exe -m .\models\Qwen4-35B-A3B-Q4_K_M.gguf -c 2048 -np 1 --alias qwen4 --jinja --reasoning off --host 127.0.0.1 --port 8080
```

The default automatic memory fit uses the free VRAM at startup and places expert weights that do not fit in host memory. Use a local SSD for the GGUF. The large per-layer embedding table is mapped on demand. On a shared desktop, keep the default free-memory margin. For a target-only reference, start the same command in a fresh shell with the MTP variables unset.

To test a larger expert cache on a card with about 11.3 GiB free before launch, add these environment variables to the same PowerShell session and restart the server:

```powershell
$env:LLAMA_ARG_CPU_MOE = "1"
$env:LLAMA_ARG_MOE_CACHE_MIB = "7168"
$env:LLAMA_ARG_MOE_CACHE_CPU_SHARE = "0.95"
$env:LLAMA_ARG_SPEC_DRAFT_N_MAX = "2"
```

This keeps the routed expert weights in host memory, caches hot experts in GPU memory and sends cache misses to the CPU when the cache is full. Compare both configurations on your own CPU and PCIe link. A constrained L4 test left 11,599 MiB free before engine startup. With four 80-token completions, automatic fit gave about 34 tokens/s without MTP and 40 tokens/s with a one-token draft. A 256 MiB explicit cache with a two-token draft fell to 12 tokens/s. With all routed experts in host memory, a 7 GiB cache and a two-token draft reached 37 tokens/s when misses were uploaded and about 47 tokens/s when the CPU handled all misses. The latter also delivered 46–56 decode tokens/s on the streamed benchmark (128 generated tokens per prompt). These were separate fresh processes. The benchmark host ran Linux with about 53 GiB of RAM. Results on a physical Windows RTX 4070 with 32 GiB of system RAM remain unverified.

For a longer edit, change the server argument to `-c 8192`. Under the same VRAM cap, one uncached prompt supplied 6,410 tokens from multiple files and requested a change to an existing function. Both profiles returned 420 tokens and passed the full-function syntax-tree comparison.

| Profile on the constrained L4 | Read the prompt | Generate the edit | Decode speed |
|---|---:|---:|---:|
| Automatic fit, target only | 43.0 s | 11.95 s | 35.1 tokens/s |
| 7 GiB expert cache, 100% CPU misses, two-token MTP | 30.7 s | 8.26 s | 50.8 tokens/s |

The tuned process peaked at about 22 GiB of resident host memory during this test, including file-backed pages. Allow for the OS and other applications on a 32 GiB desktop.

On this L4, allowing the cache to replace experts after it fills also helped. The PowerShell recipe above sets the CPU share to 0.95. In a separate sweep of four 192-token code completions, 100% CPU misses gave 47–50 tokens/s, 90% gave about 57, and 95% gave 56–59. Replaying the routing traces with upstream's cache simulator showed fewer expert-weight bytes sent to CPU computation at 95%. The best split on another CPU and PCIe link can differ.

## Run on a dedicated L4

```sh
LLAMA_ARG_FIT_TARGET=192 \
LLAMA_ARG_BACKEND_SAMPLING=1 \
LLAMA_ARG_SPEC_TYPE=draft-mtp \
LLAMA_ARG_SPEC_DRAFT_MODEL=models/mtp-Qwen4-35B-A3B-Q4_K_M.gguf \
LLAMA_ARG_SPEC_DRAFT_N_MAX=2 \
llama-server -m models/Qwen4-35B-A3B-Q4_K_M.gguf -c 2048 -np 1 \
  --alias qwen4 --jinja --reasoning off --host 127.0.0.1 --port 8080
```

For a rewrite that retains most of an existing function, try `LLAMA_ARG_SPEC_TYPE=ngram-mod,draft-mtp` with the same draft head and depth. llama.cpp can propose a matching stretch of code already in the prompt before falling back to MTP. Test on a representative edit: new code has fewer long matches. To use only prompt matching, set `LLAMA_ARG_SPEC_TYPE=ngram-mod` in a fresh shell and omit the MTP head.

For the alternate DFlash2 drafter, see the [tested CUDA build and coding results](DFLASH2.md).

## Parallel chat and long context

On one dedicated L4, four simultaneous chats with distinct prompts and 96 output tokens each reached 58.7 tokens/s with one llama.cpp slot and 121.6 with four. These are medians across six groups and include prompt processing and queue time. With one active chat, median decode was 64.3 and 64.2 tokens/s respectively. The four-slot run reserved 2,048 tokens per slot (`-c 8192 -np 4`).

In a separate single-slot run (`-c 65536 -np 1`), the server retrieved a field label from a 60,000-token prompt. Setting `LLAMA_ARG_FIT_TARGET=256` reduced uncached prefill from 42.6 to 28.2 seconds and raised decode from 41.0 to 52.1 tokens/s for 96 output tokens. Peak observed device memory rose from 21,404 to 22,400 MiB.

## Measured coding workloads

With one active chat, llama.cpp sustained 64.8 generated tokens/s without MTP and 92.6–94.3 with a two-token Q4 draft on four short prompts (Python, TypeScript, PostgreSQL and Rust, 192 output tokens each, greedy decoding, no reused prefix). The table shows one fresh upstream process per maximum draft length, with GPU sampling on throughout. Throughput is the total number of decode steps divided by their total time across prompts.

| Maximum MTP draft | Off | 1 | 2 | 3 | 4 | 6 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Decode (tokens/s) | 65.2 | 91.5 | 93.7 | 75.7 | 61.1 | 51.0 | 42.3 |

Two-token drafts accepted 71% of proposals across these prompts. At eight tokens the acceptance rate fell to 19%. In a separate sampled run (temperature 0.6, top-p 0.9, top-k 20, seed 1729), target-only and two-token MTP delivered 63.9 and 84.4 tokens/s respectively.

For the copy/edit test the prompt included Tintero's HTTP benchmark and requested one keyword rename in one function. Target-only generation took 7.44 seconds. With the default n-gram matcher and two-token MTP, it took 2.18 seconds. Both results passed a comparison of the entire function's Python syntax tree. A fresh implementation with no source to copy has a different acceptance rate.

Target-only and two-token MTP each passed eight executable Python exercises and seven of eight SQLite queries, both with greedy decoding and at the sampled settings above. The four free-form continuations did not all match token for token. These are small functional checks.

## Measure your card

Run this from another terminal against the local server. It times generation of Python, TypeScript, SQL and Rust. The server reports decode speed and draft acceptance when it includes those timings in the stream. `request_tok_s` includes the time spent reading the prompt. The benchmark measures speed; it does not grade the generated code.

```sh
python tools/ik2_http_bench.py --url http://127.0.0.1:8080 --suite code --reasoning-effort off --max-tokens 192 --repeats 3
```

## Sparse attention

Qwen4 applies its learned sparse attention automatically in 10 of its 40 layers. The GGUF specifies 2,048 selected positions, pooled in groups of four, plus the incomplete tail. Selection only becomes useful once enough history is available. The upstream CUDA backend chooses the attention kernel for the current shapes. On the L4 a trace with 7,229 input tokens captured the lightning indexer, top-k mask and Flash Attention mask-to-sparse-indices kernels. Inkling's sparse decode settings configure a different engine. [Qwen4 graph](https://github.com/ggml-org/llama.cpp/blob/2d4f84836/src/models/qwen4exp.cpp) · [CUDA sparse attention dispatch](https://github.com/ggml-org/llama.cpp/blob/2d4f84836/ggml/src/ggml-cuda/fattn.cu)
