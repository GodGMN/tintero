# Native Qwen4 chat

## Native CUDA engine

From the repository root, build `tintero` for your installed GPU. For a Tesla T4, select compute capability 7.5.

```sh
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real
cmake --build build --target tintero -j
./tintero.sh --config docs/qwen4/native-q4-k-m.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. Both native presets serve one text request at a time with an 8,192-token context budget including the reply. They default to high reasoning and the [Qwen thinking-mode sampling settings](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices): temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Set `"temperature": 0` in a request for greedy decoding.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"max_tokens":1024}'
```

To compare a coding continuation against the reference token IDs, stop the server and run the native CLI check.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --case code
```

The check compares all four prompts when you omit `--case`. Its default reference uses the llama.cpp model graph with FP32 activations and dequantized projections, matching the arithmetic of the native kernels. Use `--reference llama-cuda` to compare with the stock quantized CUDA path. In the raw arithmetic prompt those two references pick different fourth tokens.

The engine runs the whole forward pass on the GPU. It reads the prompt in chunks of 1,024 tokens (2,048 on GPUs with at least 60 GiB of memory), with dense projections, Q4_K experts (`Q4_K × Q8_1` INT8 on Ampere and newer), GatedDeltaNet chunkwise WY updates and fused online-softmax attention on tensor cores. A decode step replays one CUDA graph when every weight is in GPU memory and no draft head is loaded. Concurrent generation is not implemented.

## Drafting with the MTP head

Download `mtp-Qwen4-35B-A3B-Q8_0.gguf` from the same repository and start the server with the MTP preset, or pass the file to the engine with `--draft`:

```sh
./tintero.sh --config docs/qwen4/native-q4-k-m-mtp.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The preset expects the head at `models/mtp-Qwen4-35B-A3B-Q8_0.gguf`. After each token the head proposes the next one, and the model reads both in one pass and keeps the proposal when it is the token it would have picked. The reply is the same as without the head, apart from near-ties that arithmetic order can flip. About nine drafts in ten were accepted on the code prompts below. The head adds about 1.9 GB of GPU memory.

## Drafting with DFlash2

The engine also loads [RadixArk's Qwen4-35B-A3B DFlash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) drafter through `--draft`. Download [dflash2-Qwen4-35B-A3B-Q8_0.gguf](https://huggingface.co/foobarbif/Qwen4-35B-A3B-DFlash2-GGUF/tree/968bfc9877f4b31a46abe753342e83eb85fb830d) (411.1 MiB) to `models/dflash2-Qwen4-35B-A3B-Q8_0.gguf` and verify its digest:

```sh
echo '1e439e77bc50babc765e0797434f5b30856005e05d64ad2ce21759bc5409704a  models/dflash2-Qwen4-35B-A3B-Q8_0.gguf' | sha256sum -c -
./tintero.sh --config docs/qwen4/native-q4-k-m-dflash2.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

At each step DFlash2 reads the target model's pre-attention mixed hidden states from layers 20, 24, 28, 32 and 36, runs its five-layer sliding-window block and conditional lattice selector to propose up to seven tokens, and verifies the block in a single CUDA-graphed target pass with per-token state rollback. When sampling is active (`temperature > 0`), the drafter proposes from its conditional distribution and verifies with exact lossless rejection sampling against the target distribution after top-k, top-p, min-p and penalties. By default, sampled requests draft 5 tokens and greedy requests draft 7; set `TINTERO_QWEN4_DRAFT_N` (1 to 7) to override.

On the DGX Spark (GB10) with Q4_K_M weights, high reasoning, temperature 1.0, top-p 0.95 and top-k 20 across five executable coding tasks (including a 12K-token codebase edit) and three alternating seeds, native DFlash2 reached 96.1 tokens/s pooled decode at width 5 (107.0 tokens/s across the four completed tasks, 98.5 tokens/s on the 12K edit), compared with 77.8 tokens/s for MTP (79.0 completed, 76.4 at 12K) and 58.2 tokens/s for target-only (58.4 completed, 57.2 at 12K). Width 7 measured 90.5 tokens/s pooled (99.9 completed, 93.8 at 12K) under high-reasoning sampling and 138 to 175 tokens/s under greedy decoding.

On a card that cannot hold the routed experts (about 18 GiB in Q4_K_M), the engine uses a two-tier cache: a size-classed, decode-protected VRAM expert cache backed by a pinned host-RAM expert pool (`O_DIRECT` parallel NVMe reads for cold experts, avoiding OS page-cache/cgroup thrashing). During decode, VRAM-resident experts run concurrently with PCIe miss uploads (`TINTERO_QWEN4_HIT_OVERLAP=1`). When CUDA Virtual Memory Management is supported and full KV exceeds 128 MiB, KV caches and VRAM expert pools resize elastically so unused context capacity and transient prefill scratch convert directly into extra VRAM expert slots during decode. Per-layer token embeddings (`per_layer_token_embd.weight`) are gathered on demand via offset-sorted `O_DIRECT` reads. Prefill runs layer-major across a window of tokens (`TINTERO_QWEN4_PREFILL_WINDOW`) in causal subchunks of `TINTERO_QWEN4_PREFILL_CHUNK` so each layer's routed experts are uploaded once per window instead of once per subchunk. The loader supports FP32, FP16, BF16, Q8_0, Q5_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS and IQ4_XS tensors, including Unsloth dynamic quants.

| Environment variable | Effect |
|---|---|
| `TINTERO_QWEN4_PREFILL_CHUNK` | Prompt tokens per causal subchunk, from 1 to 2048 (default 1024; 2048 on GPUs with at least 60 GiB). |
| `TINTERO_QWEN4_PREFILL_WINDOW` | Layer-major prefill window in tokens when experts are offloaded (default 8192; 0 disables windowing). Rounded down to a multiple of `TINTERO_QWEN4_PREFILL_CHUNK`. |
| `TINTERO_QWEN4_EXPERT_CACHE_MIB` | Upper limit for the VRAM expert cache. Setting it below the size of the experts also forces the cache on a card that could hold them. |
| `TINTERO_QWEN4_HOST_CACHE_MIB` | Upper limit for the pinned host-RAM expert pool (auto-sized from available RAM and cgroup memory limit; 0 disables it). |
| `TINTERO_QWEN4_VRAM_RESERVE_MIB` | Extra GPU memory headroom left free when sizing the VRAM expert cache (default 1100 MiB). |
| `TINTERO_QWEN4_ELASTIC` | Elastic CUDA VMM for KV caches and VRAM expert pools (auto on when VMM is supported and full KV exceeds 128 MiB; 0 disables, 1 forces on). |
| `TINTERO_QWEN4_KV` | KV cache format: `f16` (default, lossless), `q8` (symmetric per-32 Q8_0), or `q4` (asymmetric per-32 Q4_0, 3.2x smaller than FP16 for 512K-1M context). `TINTERO_QWEN4_KV_Q8=1` and `TINTERO_QWEN4_KV_Q4=1` also work. |
| `TINTERO_QWEN4_KV_HOST=1` | Keep the K/V of the sparse attention layers in pinned host memory and only a cache of index pools in VRAM. See [Long context with the KV cache in host memory](#long-context-with-the-kv-cache-in-host-memory). |
| `TINTERO_QWEN4_KV_HOST_MIB` | VRAM for that pool cache, summed over the hosted layers (default: what four queries select, 4 × 513 pools a layer: 94 MiB with Q8_0 on 35B-A3B). |
| `TINTERO_QWEN4_KV_HOST_SLOTS` | Pools a layer for that cache, instead of `TINTERO_QWEN4_KV_HOST_MIB`. At least `top_k / compress_ratio + 1` (513 on 35B-A3B). |
| `TINTERO_QWEN4_KV_HOST_STATS=1` | Print the pool-cache hits and the bytes copied from host memory for each prompt (when the next one starts) and at exit. |
| `TINTERO_QWEN4_HIT_OVERLAP` | Overlap VRAM-resident decode expert compute with PCIe miss uploads (default 1; 0 disables). Bit-exact. |
| `TINTERO_QWEN4_MTP_STEPS` | Number of chained MTP draft tokens proposed per verify step, from 1 to 3 (default 1). |
| `TINTERO_QWEN4_DRAFT_PROXY` | 1-bit shortlist + exact rescore proxy for the MTP draft LM head (default 1, lossless on output; 0 disables). `TINTERO_QWEN4_DRAFT_PROXY_K` sets shortlist size (default 2048). |
| `TINTERO_QWEN4_HEAD_PROXY=1` | Opt-in 2-bit/1-bit shortlist + exact rescore proxy for target decode top-20 (default off). Configured with `TINTERO_QWEN4_HEAD_PROXY_BITS` (default 2) and `TINTERO_QWEN4_HEAD_PROXY_K` (default 4096). |
| `TINTERO_QWEN4_COLD_MIN` | Opt-in cold-expert pruning during decode (default 0, off): keeps all VRAM hits and top cold misses up to at least `COLD_MIN` experts per token with L2-RMS weight renormalization. Optional bounds: `TINTERO_QWEN4_COLD_CAP`, `TINTERO_QWEN4_COLD_MASS`, `TINTERO_QWEN4_COLD_FIRST_LAYER` (default 2), `TINTERO_QWEN4_COLD_LAST_PAD` (default 2). |
| `TINTERO_QWEN4_PREFIX=1` | Keep checkpoints of the last prompt (at prompt end and the last chunk boundary) to skip re-reading shared prefixes across turns. A prompt with pictures continues from a checkpoint while its token IDs, image rows and rotary coordinates match the saved prompt. |
| `TINTERO_QWEN4_TOP20=0` | Disable exact GPU top-20 logit reduction during decode (default on when `top_k <= 20` and no penalties are set). |
| `TINTERO_QWEN4_DRAFT_N` | Maximum draft tokens per DFlash2 round, from 1 to 7 (defaults to 5 when `temperature > 0` and 7 for greedy). |
| `TINTERO_QWEN4_SPEC_STATS=1` | Print per-request speculative decoding acceptance, histogram and draft/verify/keep timings to stderr. |
| `TINTERO_QWEN4_FP32=1` | Use the FP32 kernels everywhere. Slower, and the closest match to the reference tokens. |
| `TINTERO_QWEN4_PROFILE=1` | Print the time spent in each stage, and the cache hits and misses, when the process exits. |

Measured with Q4_K_M and greedy decoding. The prompt rows use the first tokens of `serve/frontend.py`; the code benchmark is `tools/ik2_http_bench.py --suite code --max-tokens 192` against the HTTP server.

| DGX Spark (GB10), all weights in GPU memory | Tintero | llama.cpp `2d4f84836` |
|---|---:|---:|
| Reading a 4,096-token prompt | 2,568–2,599 tokens/s | 2,169 tokens/s |
| Reading a 16,384-token prompt | 2,422–2,430 tokens/s | 2,119 tokens/s |
| Code benchmark, decode | 57 tokens/s | 59 tokens/s |
| Code benchmark, decode with the MTP head, one draft token | 76–78 tokens/s | 83–86 tokens/s |
| Decode after a 16,384-token prompt | 51 tokens/s | 57 tokens/s |
| Decode after a 16,384-token prompt, MTP head | 70 tokens/s | not measured |

With the MTP head loaded, prompts read about 2% slower, because its block reads them too. At `TINTERO_QWEN4_PREFILL_CHUNK=1024`, the 4,096-token prompt reads at 2,230 tokens/s and the 16,384-token prompt at 2,126 tokens/s.

| Tesla T4 15 GB, 10 GiB expert cache, chunk 2048, warm file cache | Tintero |
|---|---:|
| Reading a 4,096-token prompt | 220 tokens/s |
| Reading a 16,384-token prompt | 217 tokens/s |
| Decode | 24 tokens/s |

The T4 rows predate the faster decode and prompt kernels and the MTP head, which have only been measured on the DGX Spark.

## Long context with the KV cache in host memory

The sparse attention layers (10 of 40 on 35B-A3B, and the MTP head) read only the positions their indexer selects: 512 pools of four tokens plus the last partial pool, about 2,050 positions a query, whatever the context. With `TINTERO_QWEN4_KV_HOST=1` their whole K/V cache lives in pinned host memory and VRAM keeps the pooled indexer keys and a small cache of pools. Before each attention pass the GPU looks up the selected pools, copies the missing ones from host memory and points the selection at their cache slots, so the attention kernels and the decode and verify CUDA graphs are the ones used without it. New K/V rows are written to host memory, which also keeps rejected drafts, MTP and DFlash2 verification and prefix checkpoints exact. It needs the tensor-core kernels; with `TINTERO_QWEN4_FP32=1` the cache stays in VRAM.

Host memory: about 10.6 KiB a token with `TINTERO_QWEN4_KV=q8` (2.7 GiB at 256K, 7.6 GiB at 750K), 20 KiB with FP16 and 6.3 KiB with Q4_0. VRAM: 640 bytes a token of pooled indexer keys plus the pool cache (85 MiB by default with Q8_0).

Measured on the DGX Spark with Q8_0 KV, the default cache of 2,052 pools a layer and 64 generated tokens after a prompt cut from the repository's text (`TINTERO_QWEN4_KV_HOST_STATS=1`). The Spark's GPU shares its memory with the CPU, so the copies there cost no PCIe time; the last column estimates them at 24 GB/s, roughly PCIe 4.0 x16.

| Prompt | Decode cache hits | Copied a decode token | Copied while reading the prompt | Estimated PCIe time |
|---|---:|---:|---:|---|
| 32,768 tokens | 87.6% | 2.6 MiB | 21 GiB | 0.1 ms a token, 1 s for the prompt |
| 131,072 tokens | 86.3% | 2.9 MiB | 265 GiB | 0.1 ms a token, 12 s for the prompt |
| 262,144 tokens | 74.1% | 5.5 MiB | 696 GiB | 0.2 ms a token, 31 s for the prompt |
| 262,144 tokens, `TINTERO_QWEN4_KV_HOST_SLOTS=8208` (341 MiB) | 92.5% | 1.6 MiB | 142 GiB | 0.1 ms a token, 6 s for the prompt |

Decode barely notices the copies. A prompt chunk is harder: its queries together select many more pools than the cache holds, so the engine runs them in groups whose pools fit (it reads back how many pools a group needs, one host sync per try) and copies each group's misses. A larger `TINTERO_QWEN4_KV_HOST_MIB` cuts that traffic. Prompt chunks use the split-KV attention kernel instead of the flash kernel while the mode is on. With the cache on, a needle-in-a-haystack test (`tools/needle_bench.py`, depth 50%) found the code word at 30,619, 125,847 and 268,630 prompt tokens.

To check the GPU engine against the FP32 host reference on a small synthetic model, including the tensor-core kernels and the expert cache:

```sh
python3 tools/qwen4_gpu_parity.py build/tintero
```

It also loads random MTP and DFlash2 heads, whose drafts are nearly always rejected, to check that undoing a draft leaves the reply unchanged and that speculative rejection sampling matches the target distribution.

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.

## Still images

The opt-in [vision preset](native-q4-k-m-vision.json) runs the Qwen4 language model on CUDA and the image encoder on CPU. It accepts still images through OpenAI chat completions, including streaming. With `TINTERO_QWEN4_PREFIX=1`, a conversation that keeps sending the same pictures reads only its new tokens each turn. The server caches each picture's embeddings by its hash, and the engine compares the embedding rows and grid coordinates of every picture in the shared part of the prompt. A different picture reads on from the last checkpoint before it. Video, the CPU reference language model and MTP are unsupported in this profile.

Build the helper with the following llama.cpp revision. Use a separate source directory so other vision builds can keep their existing revision.

```sh
git clone https://github.com/ggml-org/llama.cpp.git third_party/llama-qwen4-vision
git -C third_party/llama-qwen4-vision checkout 2d4f84836c8c1d1722496b9eb3d5d99dd1ed1ba5
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DLLAMA_DIR="$PWD/third_party/llama-qwen4-vision" -DSTRATA_PORTABLE=ON
cmake --build build-vision --target tintero-vision
```

Download the [Qwen4 F16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/main/mmproj-F16.gguf) to `models/qwen4/mmproj-F16.gguf` (899,283,200 bytes). Reuse the text GGUF and its tokenizer. Give the first shard to `--model` for split weights.

```sh
echo '3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6  models/qwen4/mmproj-F16.gguf' | sha256sum -c -
python3 tintero.py --config docs/qwen4/native-q4-k-m-vision.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --port 8085
```

Before enabling attachments in a client, check that `/health` reports `ready: true`, `images: true` and `videos: false`, and that `/v1/models` lists `["text","image"]` under `architecture.input_modalities`. In Pi's `~/.pi/agent/models.json`, set `"input": ["text", "image"]` on the provider's `qwen4` model. Start a new Pi process and send a screenshot with `@picture.png`.

Each merged visual patch replaces one image-pad embedding in all four residual streams. The pad ID remains in the PLE n-gram history. With a grid of width W and height H, rotary positions at offset P are (P, P+y, P+x). The next text token starts at P+max(W,H). KV slots, recurrent state and causal masks continue to use physical token order. The projector produces one 2,048-float row per patch and has no DeepStack outputs. [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
