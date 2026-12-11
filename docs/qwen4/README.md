# Native Qwen4 chat

## Run a CUDA release

Use a CUDA release that includes `docs/qwen4/native-q4-k-m.json`. The presets load the tokenizer and chat template from your Qwen4 GGUF. Supply the model and any optional draft weights yourself. Native Qwen4 requires CUDA. The HIP and Metal packages serve Inkling, and Qwen4's Turing support (including Tesla T4) requires a source build.

**Linux tarball.** Extract the CUDA tarball on Ubuntu 24.04 with the CUDA 13.1 runtime libraries and an NVIDIA driver. Run these commands from the extracted directory.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json TINTERO_HOST=127.0.0.1 TINTERO_PORT=8085 \
  ./entrypoint.sh --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

**Linux container.** Put the model in `models/` and set `TAG` to the release tag for the CUDA image.

```sh
docker run --rm --gpus all -p 127.0.0.1:8085:8080 \
  -v "$PWD/models:/opt/tintero/models:ro" \
  -e TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json \
  -e TINTERO_MODEL=/opt/tintero/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  "ghcr.io/godgmn/tintero:${TAG}-cuda"
```

**Windows ZIP.** The x86-64 archive bundles the CUDA 12.8 runtime DLLs for RTX 30/40/50. Use an NVIDIA driver compatible with CUDA 12.8. The Qwen4 text launcher is experimental on Windows. The GPU measurements in this guide are from Linux.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r docker\requirements.txt
.\START-TINTERO.bat --config docs\qwen4\native-q4-k-m.json --model "C:\Models\Qwen4-35B-A3B-Q4_K_M.gguf" --port 8085
```

## Build the native CUDA engine

From the repository root, build `tintero` for your installed GPU. For a Tesla T4, select compute capability 7.5.

```sh
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real
cmake --build build --target tintero -j
./tintero.sh --config docs/qwen4/native-q4-k-m.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. The native presets serve one text request at a time with an 8,192-token context budget including the reply. They default to high reasoning and the [Qwen thinking-mode sampling settings](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices): temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Set `"temperature": 0` in a request for greedy decoding.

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

The engine runs the whole forward pass on the GPU. It reads the prompt in chunks of 1,024 tokens (2,048 on GPUs with at least 60 GiB of memory), with dense projections, Q4_K experts (`Q4_K × Q8_1` INT8 on Ampere and newer), GatedDeltaNet chunkwise WY updates and fused online-softmax attention on tensor cores. A decode step replays one CUDA graph when every weight is in GPU memory and no draft head is loaded.

## Concurrent requests and prefix slots

Set `TINTERO_QWEN4_BATCH=2` to run two clients on one native engine. The scheduler shares the model weights and expert cache. Each sequence keeps its own attention, recurrent and PLE state. In a multi-row decode step, each layer runs the attention or recurrence for each row and sends all rows through the MoE together. New requests enter between steps. A long prefill window can delay decode and cancellation until it finishes.

The default is one active request. Request 1–8 active contexts, each up to `--max-context` including the reply. The engine may admit fewer based on free VRAM, reclaimable expert cache and its VRAM reserve. The first context keeps elastic KV growth when enabled. Admission reserves full KV for each additional active context, so a smaller `--max-context` can admit more clients. When the HTTP server is running, `/health` reports `active_slots` and `cache_slots`. Requests above the active count wait in the HTTP queue.

Concurrent batching works with embedded MTP, explicit `--draft` MTP or DFlash2 drafters, and live LoRA (`TINTERO_QWEN4_LIVE_LORA=1`). You can disable embedded MTP with `TINTERO_QWEN4_MTP=0`. A configured block projection currently uses one active slot.

With `TINTERO_QWEN4_PREFIX=1`, each active slot can keep a reusable prompt. Set `TINTERO_QWEN4_CACHE_SLOTS` and `TINTERO_QWEN4_SLOT_PARK_MIB` to keep extra inactive prompts in RAM. The engine evicts the least recently used parked prompt to stay within the configured slot and payload limits. Restoring a prompt copies its KV and checkpoints back to the GPU. An alternating pair of conversations can reuse their prefixes even if only one fits actively. For example, to try the 131,072-token context preset on a memory-constrained card, launch the server with that context and these settings:

```sh
export TINTERO_QWEN4_BATCH=2 TINTERO_QWEN4_KV=q8 TINTERO_QWEN4_ELASTIC=1
export TINTERO_QWEN4_PREFIX=1 TINTERO_QWEN4_CACHE_SLOTS=2 TINTERO_QWEN4_SLOT_PARK_MIB=6144
export TINTERO_QWEN4_PREFILL_CHUNK=1024 TINTERO_QWEN4_PREFILL_WINDOW=32768
```

With a fresh log directory, the native benchmark uses the GGUF's tokenizer, compares generated token IDs to serial with embedded MTP disabled, and reports admitted widths, overlapping streams, targeted cancellation, slot reuse, time to first token, throughput and sampled memory. Run this with the HTTP server stopped so that both processes do not compete for VRAM:

```sh
python3 tools/qwen4_batch_bench.py --engine build/tintero \
  --model /path/to/stock.gguf --logs /tmp/qwen4-batch-run
```

To test two long prefixes, keep the Q8_0 and window settings above and add `--long-lines 4650 --park-mib 6144`. Add `--long-width 1` to exercise host parking even if the device can admit two active contexts. Adjust `--long-lines` if the tokenizer puts either history outside the benchmark's 110K–131K range. Native runs save the engine's actual batch-width and parking traces. VRAM is sampled across the selected NVIDIA device. Keep other GPU processes idle for comparable memory readings.

To check the full HTTP path, start the server with batching enabled and run the staggered SSE workload:

```sh
python3 tools/qwen4_batch_bench.py --http --url http://127.0.0.1:8085 --widths 2
```

AMD RDNA 3 cards build the same engine through HIP; see [HIP.md](HIP.md).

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

At each step DFlash2 reads the target model's pre-attention mixed hidden states from layers 20, 24, 28, 32 and 36, runs its five-layer sliding-window block and conditional lattice selector to propose up to seven tokens, and verifies the block in a single CUDA-graphed target pass with per-token state rollback. When sampling is active (`temperature > 0`), the drafter proposes from its conditional distribution and verifies with exact lossless rejection sampling against the target distribution after top-k, top-p, min-p and penalties. By default, sampled requests draft 5 tokens (`TINTERO_QWEN4_DRAFT_N_SAMPLED`) and greedy requests draft 7; set `TINTERO_QWEN4_DRAFT_N` (1 to 7) to override both.

On the DGX Spark (GB10) with Q4_K_M weights, high reasoning, temperature 1.0, top-p 0.95 and top-k 20 across five executable coding tasks (including a 12K-token codebase edit) and three alternating seeds, native DFlash2 reached 96.1 tokens/s pooled decode at width 5 (107.0 tokens/s across the four completed tasks, 98.5 tokens/s on the 12K edit), compared with 77.8 tokens/s for MTP (79.0 completed, 76.4 at 12K) and 58.2 tokens/s for target-only (58.4 completed, 57.2 at 12K). Width 7 measured 90.5 tokens/s pooled (99.9 completed, 93.8 at 12K) under high-reasoning sampling and 138 to 175 tokens/s under greedy decoding.

On a card that cannot hold the routed experts (about 18 GiB in Q4_K_M), the engine uses a two-tier cache: a size-classed, decode-protected VRAM expert cache backed by a pinned host-RAM expert pool (`O_DIRECT` parallel NVMe reads for cold experts, avoiding OS page-cache/cgroup thrashing). During decode, VRAM-resident experts run concurrently with PCIe miss uploads (`TINTERO_QWEN4_HIT_OVERLAP=1`). When CUDA Virtual Memory Management is supported and full KV exceeds 128 MiB, KV caches and VRAM expert pools resize elastically so unused context capacity and transient prefill scratch convert directly into extra VRAM expert slots during decode. By default, the engine gathers offloaded per-layer token embeddings (`per_layer_token_embd.weight`) with offset-sorted reads. File-backed PLE reads use the OS file cache by default. Prefill runs layer-major across a window of tokens (`TINTERO_QWEN4_PREFILL_WINDOW`) in causal subchunks of `TINTERO_QWEN4_PREFILL_CHUNK` so each layer's routed experts are uploaded once per window instead of once per subchunk. The loader supports FP32, FP16, BF16, Q8_0, Q5_0, IQ4_NL, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, IQ3_XXS and IQ4_XS tensors, including Unsloth dynamic quants.

| Environment variable | Effect |
|---|---|
| `TINTERO_QWEN4_PREFILL_CHUNK` | Prompt tokens per causal subchunk, from 1 to 2048 (default 1024; 2048 on GPUs with at least 60 GiB). |
| `TINTERO_QWEN4_PLE_ROW_CACHE` | Set to 1 to cache packed rows of file-backed per-layer embeddings in host RAM during prefill and decode. The cache holds up to 9 MiB of row data plus an index. Default 0. |
| `TINTERO_QWEN4_PLE_READ_AHEAD` | Set to 1 to read rows for one upcoming prompt chunk while the GPU processes the prompt. Enables the row cache. Default 0. Both options apply only when the engine reads this table from a file. |
| `TINTERO_QWEN4_PREFILL_WINDOW` | Layer-major prefill window in tokens when experts are offloaded (default 8192; 0 disables windowing). Rounded down to a multiple of `TINTERO_QWEN4_PREFILL_CHUNK`. |
| `TINTERO_QWEN4_PREFILL_FARTHEST` | While reading a prompt, evict the cold expert of the layer read most recently, which is needed last (default 1; 0 evicts in load order). |
| `TINTERO_QWEN4_EXPERT_CACHE_MIB` | Upper limit for the VRAM expert cache, including when elastic VMM grows it during decode. Setting it below the size of the experts also forces the cache on a card that could hold them. |
| `TINTERO_QWEN4_HOST_CACHE_MIB` | Upper limit for the pinned host-RAM expert pool (auto-sized from available RAM and cgroup memory limit; 0 disables it). |
| `TINTERO_QWEN4_PLE_HOST_MIB` | Host RAM available to pin the offloaded per-layer embedding table (MiB, default 0). CUDA can then gather its rows directly during prefill and decode. The complete table must fit within this ceiling and the remaining system and cgroup memory budgets. |
| `TINTERO_QWEN4_PLE_DIRECT` | Set to `1` to request direct reads of the mapped GGUF shard (default `0`). The startup log reports the selected reader. |
| `TINTERO_QWEN4_VRAM_RESERVE_MIB` | Extra GPU memory headroom left free when sizing the VRAM expert cache (default 1100 MiB). |
| `TINTERO_QWEN4_ELASTIC` | Elastic CUDA VMM for KV caches and VRAM expert pools (auto on when VMM is supported and full KV exceeds 128 MiB; 0 disables, 1 forces on). |
| `TINTERO_QWEN4_KV` | KV cache format: `f16` (default, lossless), `q8` (symmetric per-32 Q8_0), or `q4` (asymmetric per-32 Q4_0, 3.2x smaller than FP16 for 512K-1M context). `TINTERO_QWEN4_KV_Q8=1` and `TINTERO_QWEN4_KV_Q4=1` also work. |
| `TINTERO_QWEN4_HIT_OVERLAP` | Overlap VRAM-resident decode expert compute with PCIe miss uploads (default 1; 0 disables). Bit-exact. |
| `TINTERO_QWEN4_CACHE_GRAPH` | Run decode and MTP verify steps as CUDA graphs while the expert cache is in use (default 1; 0 disables). A graph step that routes to an expert outside VRAM is discarded and repeated on the normal path, so the tokens do not change. Graphs start after 16 steps in a row without a miss (`TINTERO_QWEN4_CACHE_GRAPH_AFTER`). |
| `TINTERO_QWEN4_NO_GRAPH=1` | Never run decode as a CUDA graph. |
| `TINTERO_QWEN4_DUAL_GATE` | Set to 1 to share FP32 activation loads between separate Q4_K or Q5_K routed gate and up projections in the expert-cache decode path. Default 0. |
| `TINTERO_QWEN4_MTP_STEPS` | Maximum chained MTP draft tokens proposed per verify step, from 1 to 7 (default 3). Chaining stops early when the top-1 draft probability drops below `TINTERO_QWEN4_MTP_MIN_P` (default 0.55; 0 disables gating). |
| `TINTERO_QWEN4_SUFFIX_MAX_EXTRA` | Extra n-gram suffix draft tokens added after a single MTP proposal on long prompts (`TINTERO_QWEN4_SUFFIX_DRAFT=1`), from 1 to 6 (default 2). |
| `TINTERO_QWEN4_DRAFT_PROXY` | 1-bit shortlist + exact rescore proxy for the MTP draft LM head (default 1, lossless on output; 0 disables). `TINTERO_QWEN4_DRAFT_PROXY_K` sets shortlist size (default 2048). |
| `TINTERO_QWEN4_HEAD_PROXY=1` | Opt-in 2-bit/1-bit shortlist + exact rescore proxy for target decode top-20 (default off). Configured with `TINTERO_QWEN4_HEAD_PROXY_BITS` (default 2) and `TINTERO_QWEN4_HEAD_PROXY_K` (default 4096). |
| `TINTERO_QWEN4_COLD_MIN` | Opt-in cold-expert pruning during decode (default 0, off): keeps all VRAM hits and top cold misses up to at least `COLD_MIN` experts per token with L2-RMS weight renormalization. Optional bounds: `TINTERO_QWEN4_COLD_CAP`, `TINTERO_QWEN4_COLD_MASS`, `TINTERO_QWEN4_COLD_FIRST_LAYER` (default 2), `TINTERO_QWEN4_COLD_LAST_PAD` (default 2). |
| `TINTERO_QWEN4_PREFIX=1` | Keep checkpoints of each cached slot’s last prompt (at prompt end and the last chunk boundary) to skip re-reading shared prefixes across turns. A prompt with pictures continues from a checkpoint while its token IDs, image rows and rotary coordinates match the saved prompt. |
| `TINTERO_QWEN4_TOP20=0` | Disable exact GPU top-20 logit reduction during decode (default on when `top_k <= 20` and no penalties are set). |
| `TINTERO_QWEN4_DRAFT_N` | Maximum draft tokens per DFlash2 round, from 1 to 7 (defaults to 5 when `temperature > 0` and 7 for greedy). |
| `TINTERO_QWEN4_DRAFT_N_SAMPLED` | DFlash2 draft tokens per round when `temperature > 0` and `TINTERO_QWEN4_DRAFT_N` is unset, from 1 to 7 (default 5). |
| `TINTERO_QWEN4_SPEC_STATS=1` | Print per-request speculative decoding acceptance, histogram and draft/verify/keep timings to stderr. |
| `TINTERO_QWEN4_DRAFT_TRACE=1` | Print each MTP round to stderr: tokens read, the proposed tokens and how many the model accepted. |
| `TINTERO_QWEN4_FP32=1` | Use the FP32 kernels everywhere. Slower, and the closest match to the reference tokens. |
| `TINTERO_QWEN4_PROFILE=1` | Print the time spent in each stage, the cache hits and misses, and the expert bytes uploaded and read from disk per token for prompt reading and decode, when the process exits. |
| `TINTERO_QWEN4_CACHE_TRACE=N` | Every N decode steps, print the running decode misses, uploaded and disk bytes, and cache rows. |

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

### DGX Spark presets

| Preset | Drafter | Settings |
|---|---|---|
| `dgx-spark.json` | none | `TINTERO_QWEN4_HEAD_PROXY=1` |
| `dgx-spark-mtp.json` | MTP head | `TINTERO_QWEN4_HEAD_PROXY=1`, `TINTERO_QWEN4_MTP_STEPS=2` |
| `dgx-spark-dflash2.json` | DFlash2 | `TINTERO_QWEN4_HEAD_PROXY=1`, `TINTERO_QWEN4_DRAFT_N_SAMPLED=4` |

Each preset reserves 131,072 positions. The head proxy left greedy tokens unchanged and raised plain decode from 59 to 64 tokens/s. The table gives decode tokens/s on GB10 with Q4_K_M, high reasoning and the preset sampling settings. Short prompts are four coding questions with seeds 1–4, 1,536 tokens each, pooled over a second round. Long prompts are the first 16,384 and 65,536 tokens of `src/qwen4/gpu_engine.cu` followed by two coding tasks, 2,048 tokens each.

| Drafter setting | Short prompts | 16K and 64K prompts |
|---|---:|---:|
| None | 64 | 62 |
| MTP, 1 step | 84 | 82 |
| MTP, 2 steps | 89 | 82 |
| MTP, 3 steps | 82 | not measured |
| DFlash2, 4 tokens | 102 | 79 |
| DFlash2, 5 tokens | 93 | 76 |
| DFlash2, 7 tokens | 80 | 74 |

The drafter rows measured the same with and without the head proxy. DFlash2 is faster on short prompts and MTP on long ones. With greedy decoding, thinking off and 512-token replies, DFlash2 measured 116 tokens/s at 4 and 119 at 5.

### 24 GB cards with 16 GB of RAM

With Q4_K_M, the routed experts take 16.9 GiB and the rest of the model 3.0 GiB, plus 1.9 GiB for the MTP head. On a 24 GB card the experts fit, but the KV cache gets only what is left: with the MTP head and `TINTERO_QWEN4_KV=q8`, about 60K tokens. Setting `TINTERO_QWEN4_EXPERT_CACHE_MIB` below 17,280 moves the experts into the VRAM expert cache and leaves the rest of the card to the KV cache.

Under elastic VMM the cache is an upper limit. KV grows on demand and shrinks the cache when it needs room. When the context limit is set with `--ctx` and its KV does not fit beside resident experts, the engine starts in cache mode by itself, so a long prompt does not run out of memory halfway.

The expert traffic below was counted on the DGX Spark. Prompts were the four `--suite code` prompts, run twice in one process, with greedy decoding, thinking off and a 512-token reply each. The host pool was limited to 8 GiB, roughly what a 16 GB machine gets. Steady state is the second round.

| Cache cap | MTP head | Misses per token, steady | Uploaded per token | Read from disk per token |
|---|---|---:|---:|---:|
| 16 GiB | no / yes | 0 | 0 | 0 |
| 14 GiB | no | 3.3 | 5.5 MiB | 0.16 MiB |
| 14 GiB | yes | 1.6 | 2.7 MiB | 0.43 MiB |
| 12 GiB | no | 8.0 | 13.5 MiB | 0.32 MiB |
| 12 GiB | yes | 4.1 | 6.9 MiB | 2.6 MiB |

The first request after start reads about 15 MiB per token from disk, because the host pool starts empty. A cold 16K-token prompt uploads 26 to 32 GiB and reads about 24 GiB from disk at every cap from 12 to 16 GiB: each 8,192-token prefill window uploads nearly every expert again. Right after that prompt, decode misses 18 times per token at 14 GiB and 34 times at 12 GiB until the decode set is back in VRAM.

Once the experts a reply uses are in VRAM, cache mode decodes as fast as resident experts. Measured on an L4 (24 GB, PCIe Gen3, 52 GB of RAM) with the four `--suite code` prompts run twice in one process, greedy decoding, thinking off and 192 tokens per reply:

| L4, Q4_K_M | Decode, first round | Decode, second round |
|---|---:|---:|
| `--ctx 8192`, every expert resident | 56 tokens/s | 56 tokens/s |
| `--ctx 65536`, cache mode | 34, 48, 48 and 51 tokens/s | 54 tokens/s |
| `--ctx 8192`, MTP head, cache mode | 44, 67, 69 and 72 tokens/s | 77 to 82 tokens/s |

The first round is slower because each expert is read from disk the first time it is routed to: 4.5 MiB per token over the round, against none in the second. A 60,000-token prompt at `--ctx 65536` reads at 1,480 tokens/s without the head and 1,400 with it, and the reply after it decodes at 50 and 64 tokens/s.

Decode and MTP verify steps run as CUDA graphs, also in cache mode once 16 steps in a row found every expert in VRAM. The graph saves host time, so it pays on a fast card and not on the L4. Second-round decode with the graph and with `TINTERO_QWEN4_NO_GRAPH=1` (resident) or `TINTERO_QWEN4_CACHE_GRAPH=0` (cache):

| Q4_K_M, `--ctx 8192` | L4, graph | L4, no graph | A100 40 GB, graph | A100 40 GB, no graph |
|---|---:|---:|---:|---:|
| Every expert resident | 56.1 | 54.8 | 96 | 87 |
| Every expert resident, MTP head | not measured | not measured | 183 | 161 |
| Cache mode | 54.0 | 54.3 | 92 | 86 |
| Cache mode, MTP head | 80.0 | 80.7 | 168 | 154 |

The L4 cache row without the head is at `--ctx 65536`. The A100 cache rows force the cache with `TINTERO_QWEN4_EXPERT_CACHE_MIB=16384`.

Suggested settings for a 24 GB card and 16 GB of RAM:

- Load the MTP head. It decodes at 76 to 81 tokens/s in cache mode on the L4, against 56 with resident experts and no head, and the engine picks cache mode by itself when the head and the KV cache of `--ctx` do not fit beside the experts.
- Set `--ctx` to the context you need and `TINTERO_QWEN4_KV=q8` for long ones. Up to about 240K tokens the experts stay resident without the head.
- Longer contexts: `TINTERO_QWEN4_EXPERT_CACHE_MIB=14336`, `TINTERO_QWEN4_KV=q8` and `--ctx` set to the context you need. That leaves room for about 500K tokens without the head.
- Leave `TINTERO_QWEN4_HOST_CACHE_MIB` unset. On 16 GB the engine sizes the pinned pool from `MemAvailable` minus 3.5 GiB, about 8 GiB on an idle machine. Set it lower, for example 6144, if the desktop needs the memory.

To repeat the counts on another card:

```sh
python3 tools/qwen4_expert_cap_sweep.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  --draft /path/to/mtp-Qwen4-35B-A3B-Q8_0.gguf \
  --caps full,16384,14336,12288 --host-mib auto --out sweep-out
```

It writes `results.jsonl`, `steady.jsonl` and `summary.md`. `TINTERO_QWEN4_PROFILE=1` slows decode, so its timings are not decode speed. For speed, rerun with `--extra-env TINTERO_QWEN4_PROFILE=0` and read `decode_ms` in `results.jsonl`.

From a source checkout, check the GPU engine against the FP32 host reference on a small synthetic model, including the tensor-core kernels and the expert cache:

```sh
python3 tools/qwen4_gpu_parity.py build/tintero
```

It also loads random MTP and DFlash2 heads, whose drafts are nearly always rejected, to check that undoing a draft leaves the reply unchanged and that speculative rejection sampling matches the target distribution.

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.

## Still images

The opt-in [vision preset](native-q4-k-m-vision.json) runs the Qwen4 language model on CUDA and the image encoder on CPU. It accepts still images through OpenAI chat completions, including streaming. With `TINTERO_QWEN4_PREFIX=1`, a conversation that keeps sending the same pictures reads only its new tokens each turn. The server caches each picture's embeddings by its hash, and the engine compares the embedding rows and grid coordinates of every picture in the shared part of the prompt. A different picture reads on from the last checkpoint before it. When a model includes embedded MTP or an MTP `--draft`, speculative drafting stays active on both text-only and still-image turns (DFlash2 drafters decode directly on turns containing images). Video and the CPU reference language model remain unsupported in this profile.

The CUDA packages include the preset and the helper sources in `tools/vision/`. To use the vision preset on Linux, build the helper separately and download the projector. The documented vision procedure is for Linux.

Build the helper with the following llama.cpp revision on the host. Run the commands from the package or repository root. For a container, build for the container's CPU architecture and mount the resulting executable read-only at `/opt/tintero/build-vision/bin/tintero-vision`. Put the projector under the mounted `models/` directory and set `TINTERO_CONFIG=docs/qwen4/native-q4-k-m-vision.json`.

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
