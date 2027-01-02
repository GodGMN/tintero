# Native Qwen4 chat

## Run a CUDA release

Use the CUDA package from [Tintero v0.4.0](https://github.com/GodGMN/tintero/releases/tag/v0.4.0) or later. The presets load the tokenizer and chat template from your Qwen4 GGUF. Supply the model and any optional draft weights yourself. The prebuilt Qwen4 packages require CUDA. The HIP and Metal packages serve Inkling, and Qwen4's Turing support (including Tesla T4) requires a source build.

For the split [ggml-org Q4_K_M model](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), keep all three shards together and use the first file, `Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf`, wherever the launch examples use `Qwen4-35B-A3B-Q4_K_M.gguf`. Mount the whole model directory when using Docker.

**Linux tarball.** Extract the CUDA tarball on Ubuntu 24.04 with the CUDA 13.1 runtime libraries and an NVIDIA driver. Run these commands from the extracted directory.

```sh
python3 -m venv .venv
. .venv/bin/activate
pip install -r requirements.txt
TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json TINTERO_HOST=127.0.0.1 TINTERO_PORT=8085 \
  ./entrypoint.sh --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

**Linux container.** Put all three [Q4_K_M shards](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) in `models/` for a 24 GB GPU. The engine finds the other shards next to the first one. For a 12 GB card, use the [IQ3_XXS preset and its two model files](#ista-gsq-rco-iq3_xxs-on-cuda) instead.

```sh
TAG=v0.4.1
docker run --rm --gpus all -p 127.0.0.1:8085:8080 \
  -v "$PWD/models:/opt/tintero/models:ro" \
  -e TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json \
  -e TINTERO_MODEL=/opt/tintero/models/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf \
  "ghcr.io/godgmn/tintero:${TAG}-cuda"
```

**Windows ZIP.** The x86-64 archive bundles the CUDA 12.8 runtime DLLs for RTX 30/40/50. Use an NVIDIA driver compatible with CUDA 12.8. The Qwen4 text launcher is experimental on Windows. The GPU measurements in this guide are from Linux. Under the default WDDM driver, the engine turns off the doorbell verify path (`TINTERO_QWEN4_DOORBELL`), because a copy queued behind its spinning kernel can wait forever and hang MTP or DFlash2 decoding. Set `TINTERO_QWEN4_DOORBELL=1` to force it on. A forced doorbell runs with a stall guard under WDDM (`TINTERO_QWEN4_DOORBELL_GUARD`): a decode round that stops moving is released and repeated without the doorbell, and the expert cache gives VRAM back when little is left free. When the doorbell is off and the offloaded experts do not all fit in pinned RAM, zero-copy slabs are off too and decode runs about 25-30% slower (measured on an RTX 3080 Ti with 16 GB of RAM); the startup log says so. Windows builds also turn on zero-copy slabs by default (`TINTERO_QWEN4_ZERO_COPY`): when every offloaded expert fits in pinned host RAM, decode reads missed experts straight from it instead of uploading them first. Set `TINTERO_QWEN4_ZERO_COPY=0` to turn it off.

```powershell
py -3 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r docker\requirements.txt
.\START-TINTERO.bat --config docs\qwen4\native-q4-k-m.json --model "C:\Models\Qwen4-35B-A3B-Q4_K_M.gguf" --port 8085
```

To collect a reproducible, anonymized hardware and multi-depth performance report from Windows PowerShell (or Linux), run [`tintero doctor`](../DOCTOR.md):

```powershell
.\START-TINTERO.bat doctor --url http://127.0.0.1:8085 --depths 1k,8k,32k,64k,128k,256k --out tintero-doctor-qwen4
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

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. The native Q4_K_M presets serve one text request at a time with an 8,192-token context budget including the reply. They default to high reasoning and the [Qwen thinking-mode sampling settings](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices): temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Set `"temperature": 0` in a request for greedy decoding.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"max_tokens":1024}'
```

To compare all four greedy continuations with llama.cpp, stop the server and point the checker at the first [Q4_K_M shard](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11). Keep all three files in the same directory.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --check-hash
```

The check selects `sharded-cuda` for the split model. The original single-file GGUF (36,007,915,136 bytes) still defaults to `fp32` and also supports `--reference llama-cuda`. File sizes are always checked. `--check-hash` reads every file to verify its SHA-256. Add `--case code` to run only the coding prompt or `--check-model` to verify the files without running inference.

The check measures exact token agreement. On an L4 with the three shards, the raw completion of `2 + 2 =` starts with ` 4` in Tintero and ` 5` in the llama.cpp reference. The checker reports this difference and exits with status 1. This prompt has no chat template.

The engine runs the whole forward pass on the GPU. It reads the prompt in chunks of 1,024 tokens (2,048 on GPUs with at least 60 GiB of memory), with dense projections, Q4_K experts (`Q4_K × Q8_1` INT8 on Ampere and newer), GatedDeltaNet chunkwise WY updates and fused online-softmax attention on tensor cores. A decode step replays one CUDA graph when every weight is in GPU memory and no draft head is loaded.

## ISTA GSQ-RCO IQ3_XXS on CUDA

The [IQ3_XXS preset](native-iq3-xxs.json) uses the embedded MTP head, Q8 KV, prefix reuse and a 131,072-token context limit. It reads the n-gram table from the second shard. Download both files from [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) and place them together under `models/`. On Linux, with the Hugging Face CLI installed and the CUDA engine built, run the following from the repository root.

```sh
hf download ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF \
  Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf --local-dir models
ln -s ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf
./tintero.sh --config docs/qwen4/native-iq3-xxs.json
```

For code completions and repeated edits on a memory-constrained GPU, try the [IQ3_XXS coding preset](native-iq3-xxs-code.json) with the same model files.

```sh
./tintero.sh --config docs/qwen4/native-iq3-xxs-code.json
```

It keeps the 131,072-token context, sampling settings and full target vocabulary. MTP searches a [40,960-token table](../../data/qwen4-draft/README.md) plus up to 8,192 distinct out-of-table IDs from the current prompt and generated text. Start the engine in the extracted package or repository root so it can resolve the table path. To restore the previous draft search, remove `TINTERO_QWEN4_DRAFT_VOCAB_FILE` and `TINTERO_QWEN4_DRAFT_FIFO` from the coding preset and set `TINTERO_QWEN4_DRAFT_VOCAB=98304`.

The IQ3_XXS, Q4_K_S and coding presets use five MTP steps and stop extending a draft when confidence falls below 0.75. The target sampler still uses temperature 1, top-p 0.95 and top-k 20. To restore the engine default cutoff, set `TINTERO_QWEN4_MTP_MIN_P` to `"0.55"` in the preset.

On an RTX 4070 with 12 GB and automatic expert cache sizing, raising the cutoff from 0.55 to 0.75 increased pooled decode from 181.93 to 190.55 tokens/s. The test ran four source completions and two coding chats with seeds 307, 1723 and 8191, up to 256 tokens each. The two policies ran in ABBA order. Consecutive seeds reused the same prompt. Across all 72 speculative requests, the 17,244 output tokens, finish reasons and initial logit hashes matched serial Q8 verification. Short chats can end during reasoning, so these rates include reasoning tokens.

On an L4 with 8,848 MiB free, the compact proxy used 18.4 MiB, down from 91.9 MiB. The engine started with 4,309 expert slots, up from 4,239. Across two runs per policy in reverse order, sampled Python and Rust rose from 119.58 to 122.45 decode tokens/s including the first and repeated requests. The six other coding cases rose from 108.23 to 109.51 tokens/s. The benchmark used MTP5, temperature 1, top-p 0.95 and top-k 20. Both policies matched the serial Q8 reference.

The expert cache chooses victims by age and frequency when all offloaded experts fit in host RAM. The suffix drafter tracks renames of up to four tokens, and three checkpoints spread across a long prompt take about 192 MiB of extra host RAM. To switch back, restart with `native-iq3-xxs.json`.

The IQ3_XXS filename describes a mixed quantization. In the first shard, 66 of the 123 routed expert tensors use IQ3_S (7.09 GiB), 10 use IQ3_XXS (0.96 GiB) and the remaining 47 use IQ1_M, IQ2 variants or Q4_K. A GPU profile can therefore show more time in IQ3_S kernels while running this preset. To check a local shard, run this from the repository root.

```sh
python3 - <<'PYTHON'
from collections import Counter
from tools.gguf_reader import GGUFFile

model = GGUFFile("models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf")
print(Counter(t.type_name for t in model.tensors if t.name.endswith("_exps.weight")))
PYTHON
```

The two files occupy about 37 GB on disk. With 10,600 MiB of free VRAM on an NVIDIA L4, the engine kept 11.28 GiB of routed experts in pinned host memory and cached 6.36 GiB on the GPU at a 16K context limit. Leave additional system memory for the OS, file cache and other buffers. The expert cache changes size with available memory and context use.

The preset allows up to five MTP guesses per step. In an earlier tuning run before the parity fixes, going from three to five raised median greedy decode from 115.15 to 121.65 tokens/s for a code continuation and from 117.65 to 125.00 for prose. Each setting ran four times per prompt with 256 output tokens, a 16K context limit and prefix reuse disabled. Both settings returned the same token IDs. These short continuations do not predict throughput for sampled chat or long prompts.

On an L4 with 10,600 MiB free, distributing IQ expert work across token tiles raised median prefill throughput from 2,290 to 2,357 tokens/s (+2.9%) on one 8,192-token prompt. Both builds included the same parity fixes. Each ran twice in an A–B–B–A sequence, processing the prompt twice per launch with prefix reuse disabled, a 131,072-token context limit, 1,024-token chunks and an 8,192-token window. A separate greedy check produced bit-identical first logits and the same 64 output tokens. This measures the prefill change on that workload only.

The IQ3_XXS preset groups up to 8,192 tokens for routed experts and processes all 256 experts in one slice. Attention and recurrent layers still process 1,024 tokens at a time. The larger batch adds about 348 MiB of temporary buffers for a full window on SM89. To restore the smaller memory footprint, remove both `TINTERO_QWEN4_WIN_MOE_BM` and `TINTERO_QWEN4_WIN_MOE_SLICE` from the preset.

### Prefill window size

When testing `TINTERO_QWEN4_PREFILL_WINDOW=16384`, keep `TINTERO_QWEN4_WIN_MOE_BM=8192` on memory-constrained cards. On an L4 starting with 10,600 MiB free, setting both to 16,384 exhausted VRAM on two 16K prompts and one 131,040-token prompt. Increasing only the window cut expert uploads from 152.18 to 79.41 GiB on the long prompt while preserving the final prompt logits byte for byte and all 32 greedy output IDs with strict MTP. The traffic reduction had little effect on latency. Across four different 16K prompts with 128 output tokens each, median per-process mean response time was 6.73 s with the default window (four processes) and 6.70 s with the larger window (two processes). Prefix reuse was disabled.

On an [RTX 3080 Ti with 12 GB on PCIe 3.0 x16](https://github.com/GodGMN/tintero/issues/174), joanproductivo kept `TINTERO_QWEN4_WIN_MOE_BM=8192` and raised `TINTERO_QWEN4_PREFILL_WINDOW` from 8,192 to 16,384. Cold prefill throughput rose 48–54% on prompts of 32,766 to 112,639 tokens. The longest prompt took 35.4 s instead of 54.7 s. On this Windows setup the first 8K prompt after warmup took longer with the larger window (6.4 s vs 2.5 s), though a separate test did not reproduce that slowdown. Check both short and long prompts on your system before changing the preset.

On an [RTX 2070 with 8 GB in a Proxmox LXC](https://github.com/GodGMN/tintero/issues/268), mikebgdev used IQ3_XXS with 256-token chunks and `TINTERO_QWEN4_WIN_MOE_BM=4096`. Raising the window from 4,096 to 16,384 cut cold prefill of 31,741 tokens from 47.00 to 32.61 s (mean of two launches). Prompts of up to 8,192 tokens gained at most 0.8 s. The steps in between did not help at that length: 8,192 took 51.05 s and 12,288 took 56.89 s. The GPU was shared, and one exploratory run with the 8,192 window finished in 35.69 s.

On a single [RTX 2060 SUPER with 8 GB on PCIe 3.0 x8](https://github.com/GodGMN/tintero/issues/283), sneemgp ran 20 paired real-workload requests in ABBA order with IQ3_XXS, Q4 KV, 65,536-token context, `max_tokens=12000` and production sampling (`temperature=1.0`, MTP5). Moving from `TINTERO_QWEN4_PREFILL_WINDOW=8192` + `TINTERO_QWEN4_MTP_MIN_P=0.55` to `16384` + `0.75` raised median completion throughput from 35.92 to 38.88 tokens/s (+8.6%, faster in 20/20 pairs), total throughput from 97.35 to 105.35 tokens/s (+10.0%) and cut median wall time from 213.0 to 191.3 s (−10.2%). The stock presets keep `TINTERO_QWEN4_PREFILL_WINDOW=8192` for VRAM headroom across cards.

Keep `TINTERO_QWEN4_PREFILL_CHUNK` fixed when testing bitwise parity. On one L4 with 10,600 MiB free, an 8,192-token prompt produced the same 32 greedy IDs with 512, 1,024 and 2,048-token chunks. The final prompt logits differed, and each alternative shared 19 of its top 20 candidates with the 1,024-token run. Median warm prefill rates with CUDA timing events were 3,037, 3,209 and 3,075 tokens/s respectively, with prefix reuse disabled.

On a separate 8,192-token code edit with 8,848 MiB free, the coding preset's original 1,024-token chunks, 8,192-token window and 8,192-token MoE batch reached a warm median of 3,037 tokens/s on an L4. Halving just the window gave 2,645 tokens/s. Halving just the MoE batch gave 2,936 tokens/s. Both kept the initial logits and all 32 greedy tokens identical. Doubling just the chunk gave 2,958 tokens/s and changed token three on all three runs. This test disabled prefix reuse and used serial Q8 verification.

On an L4 with 10,600 MiB free, the larger expert batch raised median warm prefill throughput from 2,986 to 3,083 tokens/s (+3.24%). Eight processes ran in ABBA then BAAB order. Each read the same 8,192 tokens three times with prefix reuse disabled and strict MTP verification enabled. The last two reads per process counted as warm. Across all reads the medians were 2,968 and 3,062 tokens/s. The initial logits matched byte for byte and all 32 greedy output IDs agreed in separate checks at 5,283, 8,192 and 131,040 input tokens. On the longest input, expert uploads increased from 147 to 153 GiB.

The short 32-token continuations after warm 8K reads ran at 49.39 and 48.98 tokens/s respectively. These timings include expert cache misses after prefill. With prefix reuse and sampling enabled (temperature 1, top-k 20, top-p 0.95, seed 42), both batch sizes also generated identical IDs on an 8K request, an exact repeat and an extension to 131,040 tokens.

### Expert loading after prefill

The IQ3_XXS preset sets `TINTERO_QWEN4_LAZY_AFTER_PREFILL=1`. When the elastic cache grows after prefill and all offloaded experts fit in host RAM, the engine fills the newly available rows as the router requests them. This skips a synchronous copy before the second output token. Startup still loads the saved expert profile. Disk-backed tiers retain their usual behavior. With zero-copy slabs (`TINTERO_QWEN4_ZERO_COPY`), decode reads missed experts straight from host RAM and copies each one into a free VRAM row after its first miss; once the rows are full, the usual adaptation decides what to replace. Set the option to `0` to restore eager loading.

On an L4 with 10,600 MiB free, the gap between the first two tokens after an 8,192-token prompt fell from 363 to 224 ms. Throughput over the 128-token answer rose from 85.1 to 91.3 tokens/s. Beyond the first 32 tokens it was 118.3 versus 119.2 tokens/s. These are medians from two runs per setting in ABBA order with the same saved profile, greedy sampling and strict MTP verification. On short text and code prompts with 256-token answers, throughput changed by less than 1%. On-demand loading increased decode misses from 14.61 to 14.89 per token across the mixed workload.

A separate ABBA run used prefix caching, temperature 1, top-k 20, top-p 0.95 and seed 42 without a saved profile. The first 32-token answer after 8K rose from 61.8 to 70.9 tokens/s. Repeating the same prompt with a full prefix hit gave 115.8 and 116.2 tokens/s. Both settings generated identical IDs and matched the counts of proposed and accepted tokens in both runs.

Short prompts can produce different continuations after the parity fixes. With a 14-token prose prompt, the previous cached and fully resident builds diverged at generated token 14. With the fixes, the initial logits matched bit for bit and all 256 greedy tokens agreed between the two memory configurations.

### Expert cache across topic changes

For sessions that switch topics frequently, try `TINTERO_QWEN4_FAST_CACHE_DECAY=1`. On an L4 with 10,600 MiB free, each process alternated code and prose three times, then cycled through SQL, Rust, Spanish and Chinese twice. With strict five-step MTP, a 90,112-token draft vocabulary and prefix reuse disabled, total decode uploads per process dropped from 74.64 to 56.78 GiB for greedy generation and from 82.81 to 62.45 GiB with sampling. Each reply had 256 tokens. On the second four-topic cycle, aggregate decode throughput improved by 2.7–5.7% across four paired runs. On repeated greedy code and prose, throughput fell by up to 3.6%. The preset retains the longer interval.

### Switching between short code requests

The coding preset adjusts two MTP work buffers to the current batch size. At a chunk size of 1,024, reducing both to 16 rows during decode frees 94.5 MiB on Qwen4-35B-A3B. The engine can keep up to 64 rows after a short initial prompt to reuse captured CUDA graphs. The actual change in available expert slots depends on free VRAM and the other buffers retained. With sampled eviction, experts used since the last sequence reset get extra protection when the cache fills.

An L4 started with 8,848 MiB free and all offloaded experts in host RAM. Four fresh processes ran the modified preset, control, control and modified preset in order. Both used fast verification, temperature 1, top-p 0.95, top-k 20 and seed 42. Each process generated 256 tokens for Python and Rust twice, with no prefix reuse between languages. The edit generated 128 tokens. Rates pool generated tokens after the first over decode time.

| Request | Control (tok/s) | Modified (tok/s) |
| --- | ---: | ---: |
| First Python and Rust pair | 113.42 | 113.55 |
| Second pair | 115.48 | 118.24 |
| Greedy Python | 133.03 | 133.70 |
| 8K edit, first request | 101.78 | 103.11 |
| 8K edit, cached prefix | 135.33 | 138.41 |

The first 8K edit took 0.35% longer including prefill. In a separate single comparison at 130,304 input tokens, the first request took 0.59% longer overall. Decode with a cached prefix rose from 89.38 to 90.71 tokens/s. Across the fixed-length, mixed-code and long-context tests, all 134 speculative responses matched the serial Q8 reference in token IDs and first-token logits. Set the three options below to 0 to reproduce the control.

### Eviction when long contexts leave fewer expert slots

The IQ3_XXS coding preset enables `TINTERO_QWEN4_RECENT_VICTIMS=1` alongside sampled eviction. When the current VRAM cache has room for less than 30% of the offloaded experts, each recent hit offsets 32 layer visits of age instead of 256 in the eviction score. The engine checks capacity as it chooses victims, so the usual weight returns when the cache grows. This changes which weights stay on the GPU. It does not change routing or quantization. Set the option to `0` to keep the original weight at every capacity.

On an L4 starting with 8,848 MiB free, the same 130,304-token tool prompt ran three times per process in ABBA order. Pooled decode rose from 75.94 to 81.81 tokens/s on the first request and from 84.42 to 89.52 on prefix hits. The first request still spent about 45 seconds in prefill, so its end-to-end speedup was 1.3%. With seed 42 the 768-token output budget cut off the file in both configurations. With seed 73 the complete file arrived after 3.97 s versus 3.69 s on prefix hits. All 12 speculative outputs matched serial Q8 verification, including the initial logits. A separate pair of runs with 128,000 input tokens and a 3,072-token output budget produced the complete file at token 431 and stopped at 554. On the prefix hit, time to the file fell from 5.07 to 4.76 s. Changing input length also changed the prompt, so the two tests have different reference outputs.

A separate run capped the expert cache at 3,250 MiB (2,870 rows) on the same GPU. Across ten sampled requests per process, decode uploads fell from 141.92 to 123.69 GiB. Repeated Python and Rust completions rose from 94.44 to 98.80 tokens/s. This cap simulated memory pressure and is not part of the preset. At 3,345 rows, a trial that still enabled the shorter protection interval reduced uploads by 7% but slowed pooled decode by 1.1%. The preset retains the original weight at that capacity.

### Overlapping PLE reads across prompt windows

For long prompts on slow storage, try `TINTERO_QWEN4_PLE_READ_AHEAD=1` with `TINTERO_QWEN4_PLE_NEXT_WINDOW=1`. Once the current window has gathered its per-layer embeddings, a host worker reads the next window's rows into the existing cache while the GPU runs the remaining layers. The worker finishes before the engine advances to the next window. The GPU still computes the authoritative row indices.

On gfx1201 the engine automatically caches packed PLE rows and reads one window ahead when it uses buffered file reads, the model layers and experts are resident on the GPU and the expert cache is inactive. A window then contains one chunk. The first gather reads on demand. Subsequent gathers use the rows requested by the preceding window, with a synchronous retry on a miss. The row data budget defaults to 32 MiB of host memory.

Setting any of `TINTERO_QWEN4_PLE_READ_AHEAD`, `TINTERO_QWEN4_PLE_NEXT_WINDOW` or `TINTERO_QWEN4_PLE_ROW_CACHE` selects the manual settings. To restore synchronous reads without a row cache, set only `TINTERO_QWEN4_PLE_READ_AHEAD=0`. The [R9700 measurements](HIP.md#long-prompts-on-gfx1201) include repeated text and source code.

On gfx1201, try `TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512` with the automatic policy to keep frequently reused rows on the card between requests. The value is a ceiling. At startup the engine reserves room for the full context, prefix checkpoints and GPU headroom, then uses at most half the remaining free VRAM. It also caps the host index at one sixteenth of the smaller of available RAM and cgroup headroom. The allocation stays fixed for the life of the model. The buffered RAM cache still serves misses and prefetches new rows. See the [document benchmark](HIP.md#hybrid-ple-cache-on-gfx1201) for the trade-offs.

On Linux the hybrid cache also [groups reads by page](HIP.md#linux-page-read-ahead-for-ple-on-gfx1201) and asks the OS for missing ranges ahead of demand. If the next window is ready early, the reader uses the remaining time to request pages from one more window. Set `TINTERO_QWEN4_PLE_IO_DEPTH=0` to compare with the original single-window reader while keeping the VRAM cache.

On an L4 with 10,600 MiB free, four synthetic 32,768-token prompts used 8,192-token windows and 1,024-token chunks. Each prompt replaced 512 tokens in each of the last three windows with new random IDs, causing about 98 MiB of reads on first use. With two distinct prompts per setting in BAAB order, median prefill fell from 20.76 to 12.74 seconds. Repeating each prompt with the opposite setting took about 11.78 seconds in both modes. Prompt logits and 32 generated IDs matched within every pair. The gain depends on storage latency and prompt contents. There is no overlap across windows for a single 8,192-token window.

### Repeated edits to a shared document

For multiple questions or edits that change a long suffix, start the IQ3_XXS preset with
`TINTERO_QWEN4_PREFIX_FORK=1 ./tintero.sh --config docs/qwen4/native-iq3-xxs.json`.
When two prompts diverge, the engine moves the chunk checkpoint to the last complete chunk they share. A third request can reuse that checkpoint if it shares those tokens. The prompt-end checkpoint still handles exact repeats and extensions from an aligned end. Leave this option off for mostly append-only traffic, since the first extension after a fork can replay a longer partial conversation.

The IQ3_XXS coding preset enables `TINTERO_QWEN4_PREFIX_BRANCH=1` with
`TINTERO_QWEN4_PREFIX_WINDOWS=3`. When a file changes, the engine can keep the last complete chunk before the
change in an unused host slot. A subsequent change at the same spot can resume there. The final chunk checkpoint
stays available for a later append. The extra checkpoint uses the same RAM budget as regular windows and never
evicts a planned window on capture. A full window budget, a pending system snapshot or the explicit fork policy
takes precedence. Set `TINTERO_QWEN4_PREFIX_BRANCH=0` to disable this behavior.

On an RTX 4070, a pair of eleven-request Rust workspace sequences took 61.87 seconds with the coding
preset and the edit checkpoint disabled, and 54.20 seconds with it enabled (12.4% less time).
The totals combine prompt and decode times, averaged over two runs per setting in ABBA order.
The 7,910-token sequence fell from 23.85 to 19.76 seconds and the 23,840-token sequence from 38.01 to
34.44 seconds. All 88 JSON responses were correct and matched the token IDs of serial Q8 verification.
These workloads alternate middle edits and tail changes. Use `--workspace-revisit` alongside
`--workspace-tokens 7910 --prefix --serial-verify` in `tools/qwen4_mtp_bench.py` to exercise this pattern.
An unrelated prompt cannot reuse the edit point.

On an L4 with 10,600 MiB free, the default checkpoint for an 8,192-token prompt was at 7,168. Editing token 6,145 forced a full read with either setting. On the next three edits, the new policy reused 6,144 tokens per request. Median prompt time fell from 3.055 s to 1.086 s across six such requests per policy in A–B–B–A order. Including 32 generated tokens per request, their combined time fell from 21.51 s to 9.46 s. Both policies used 134,425,632 device bytes for checkpoints. All 32 requests in the comparison matched the initial logits and generated IDs of a separate run without prefix caching. This measures reuse with a warm file cache, 1,024-token chunks, Q8 KV and strict MTP verification.

In a separate 131,040-token retrieval check, editing token 128,001 took 52.47 s of prefill. Returning to the original document reused 128,000 tokens and took 1.71 s. The model recovered all three phrases at 10%, 50% and 90% depth. The restored request matched all 248,320 initial logits byte for byte and all 21 generated IDs of the original request.

### Switching from a long prompt to short requests

The IQ3_XXS preset sets `TINTERO_QWEN4_PREFIX_TRIM=1` to return unused KV memory to the expert cache after replacing a long prompt. The engine first restores any shared prefix. It then discards obsolete checkpoint positions and trims existing mappings to the next 4,096-token boundary for a 131,072-token context. An exact repeat keeps the original checkpoints. Set the variable to `0` in the preset to disable trimming.

When an API client omits `max_tokens`, the server allows generation up to the remaining context minus eight tokens. Decode maps more pages as needed, so this allowance does not pin the old prompt in memory or limit how far the reply can grow.

On an L4 with 8,848 MiB free before launch, each process read a 130,048-token Rust workspace and then alternated four Python and Rust pairs. Across two runs per setting in ABBA order, pooled short-request decode rose from 90.7 to 115.9 tokens/s. Mean request time fell from 2.71 to 2.14 s. The first short prompt took 50 ms longer to prepare but finished 838 ms sooner. All 7,672 speculative tokens matched serial Q8. This measures recovery after a long prompt with IQ3_XXS, MTP5, sampled eviction and a 98,304-row draft vocabulary. It does not predict speedups for sessions that only use short prompts.

A separate ABBA run used the IQ3_XXS preset with its standard eviction and draft settings. Each process started with 8,848 MiB free on an L4, read a 130,048-token workspace, requested the same Rust completion twice, then alternated three Python and Rust pairs. Rust had the full server allowance of 131,050 output tokens and stopped at 209. Python had a 256-token limit. Across all eight short requests, trimming raised pooled decode from 80.2 to 105.7 tokens/s and cut mean latency from 2.96 to 2.26 s. The first Rust response took 2.20 s with trimming and 2.85 s without it. A separate 32K → 4,080 → 4,080 → 32K run generated 75 tokens on each short turn, crossing the 4,096-token allocation. All 40 speculative responses across these tests matched the serial Q8 tokens and initial logits.

### First edits inside a long prompt

With `TINTERO_QWEN4_PREFIX=1` and `TINTERO_QWEN4_PREFIX_WINDOWS` unset, the engine keeps one previous chunk checkpoint in host RAM when the GPU checkpoint advances. For example, a temporary reminder can move the checkpoint from 10,240 to 11,264 tokens. If the next turn drops the reminder and still shares 11,160 tokens, reading resumes at 10,240. The first cold read saves no host checkpoint. This fallback applies to single-request text serving without live LoRA, DFlash2 or prefix fork. Set `TINTERO_QWEN4_PREFIX_WINDOWS=0` to disable it.

Set `TINTERO_QWEN4_PREFIX_WINDOWS=4` with prefix caching to save the four most recent prefill window boundaries in host RAM. An edit can resume at the latest retained boundary whose tokens still match. The engine keeps only the state needed to continue reading, including recurrent layers and MTP. It reuses the live KV rows on the GPU. An exact repeat still uses the saved prompt logits.

An explicit count of 1 to 16 replaces the automatic fallback. It applies to single-request text inference without live LoRA or DFlash2. With the IQ3_XXS preset, each point needs about 64 MiB of RAM. A 130,048-token prompt with 8,192-token windows and a limit of 16 stores 15 points, about 962 MiB. Short prompts within one window need none. For edits before the earliest retained boundary, expect a full read. Saving the states can add time to that first read.

To compare successive edits, `--workspace-tokens` renders a tool result with three Rust files at 10%, 50% and 90% depth. It changes one constant per request and checks the final JSON values as well as token parity. The serial reference disables window and fork checkpoints.

```sh
for count in 0 4; do
    TINTERO_QWEN4_KV_Q8=1 TINTERO_QWEN4_PREFILL_CHUNK=1024 TINTERO_QWEN4_PREFILL_WINDOW=8192 \
    TINTERO_QWEN4_PREFIX_WINDOWS=$count python3 tools/qwen4_mtp_bench.py "$engine" "$model" \
        --workspace-tokens 32768 --length 384 --sampled --serial-verify --steps 5 --prefix --suffix-first --repeat 1
done
```

On one L4 with 8,848 MiB free before launch, Q8 KV and MTP5, the four 32K edits took 45.0 s in total with the default cache, 30.1 s with one host window and 24.9 s with four. These times include generation. The first read took 11.86 s by default and 11.89 s with four windows. The edit in the first 10% had no reusable window.

A separate run used 130,048 input tokens, a 1,024-token generation limit, sampled cache eviction and 98,304 draft rows. The comparison covered the original workspace, the first two edits and an exact repeat with checkpoints. The model stopped after 54–58 tokens. Each setting ran once.

| Workspace request | Shared tokens | Reused with 16 windows | Default time | Time with 16 windows |
|---|---:|---:|---:|---:|
| Initial read | 0 | 0 | 45.63 s | 46.19 s |
| Change at 90% | 117,061 | 114,688 | 44.93 s | 6.59 s |
| Change at 50% | 65,039 | 57,344 | 44.94 s | 26.54 s |

All 28 speculative responses across both context sizes matched the corresponding serial Q8 tokens and first-token logits. All 36 responses including references returned the expected values. This measures repeated edits to a shared prompt. It does not increase the raw speed of reading a new repository.

For a smaller RAM budget, try `TINTERO_QWEN4_PREFIX_WINDOWS=3` together with `TINTERO_QWEN4_PREFIX_SPREAD=1`. The two most recent boundaries stay available for small changes near the end. If the device chunk checkpoint covers the latest window, the engine uses the spare host slot for an earlier window. Remaining points go as far as possible from the start and the already selected boundaries. This trades some coverage near the end for earlier edits. With one or two points, the policies are identical. Unset `TINTERO_QWEN4_PREFIX_SPREAD` to retain only the latest windows. Neither policy copies states that would be evicted during the same read.

A separate L4 test changed the late, middle and late files in sequence over 130,048 input tokens. It used the same Q8 and MTP settings as the previous long run. Each row represents one process. Times include generation and exclude the initial read and exact repeat.

| Policy | Host state | Tokens reused per edit | Three edits |
|---|---:|---|---:|
| Last three | 192 MiB | 114,688 / 0 / 114,688 | 58.57 s |
| Three spread across the prompt | 192 MiB | 114,688 / 57,344 / 114,688 | 39.69 s |
| All fifteen | 962 MiB | 114,688 / 57,344 / 114,688 | 39.84 s |

All 15 speculative responses matched serial Q8 tokens and first-token logits. The equal reuse counts depend on the edit positions. For example, an edit just after token 106,496 can reuse that boundary with the last three checkpoints, while the spread policy falls back to 57,344.

A 123,392-token Rust workspace illustrates when the device checkpoint frees a host slot. Both the latest window and the device checkpoint landed at 122,880. Keeping that state only on the GPU made room for a host checkpoint at 90,112. Changing and reverting a constant after 111,070 shared tokens previously reused 57,344 tokens. Mean time per edit including generation fell from 24.41 to 13.32 seconds on the L4. The first read took 43.10 and 43.03 seconds respectively. Four processes ran in ABBA order with the coding preset and three host slots each. All 16 speculative responses matched serial Q8 tokens and initial logits.

This example deliberately aligns the checkpoints. Other prompt lengths may have no overlap. Resuming at a different window can also change the available checkpoints for a later edit.

### L4 decode comparison

Parallel expert grouping and CUDA byte permutations for IQ4_XS reduced decode time on the same mixed IQ3_XXS checkpoint. The table shows median tokens/s on one L4 with 10,600 MiB free before launch. Both builds used Q8 KV, five MTP steps and a 131,072-token context limit. Prefix reuse and saved expert profiles were disabled.

| Prompt and sampling | Before (7b163d5a) | After (6457c704) |
| --- | ---: | ---: |
| Prose, greedy | 108.1 | 117.9 |
| Code, greedy | 125.5 | 136.6 |
| Prose, sampled | 70.4 | 78.6 |
| Code, sampled | 105.3 | 114.1 |

Each launch alternated a 21-token code prompt and a 14-token prose prompt twice, generating 256 tokens per request. Decode timing excludes the first token. The greedy launches ran in A–B–B–A order after two 8,192-token prefills per launch. The sampled launches ran in B–A–A–B order from a fresh process with temperature 1, top-k 20, top-p 0.95 and seed 42. Each median covers four runs, including the first sampled run of B at 52.6 tokens/s for prose and 79.7 for code. Output IDs matched across builds for every paired request. Median 8,192-token prefill stayed flat at 2,413 versus 2,411 tokens/s.

In a separate capacity check, both builds processed 131,040 input tokens and generated 32 tokens at the 131,072-position limit. First-token logits matched byte for byte and all 32 token IDs agreed. The input repeated a 32,768-token sequence, so the check measures capacity and numerical parity only.

### SM89 windowed prefill

On SM89, each warp decodes 16 output rows of IQ expert weights directly into tensor-core registers. The block reuses the activations of up to 64 tokens across 128 rows. For IQ2_S and IQ2_XS the warp processes the two 16-weight scales separately, preserving the original floating-point accumulation order.

In a separate A–B–B–A run on an L4 with the same memory limit and prompts, median 8,192-token prefill rose from 2,393 to 2,515 tokens/s (+5.1%, ba4e2218 versus 2025dddd). Each launch read the prompt twice with prefix reuse disabled. Both the first and second reads improved in each pair. The greedy and sampled decode medians changed by less than 0.2%. These measurements use the L4's compute and memory bandwidth.

For sparse attention with 256 channels per head and Q8 KV, SM89 warps now stage their own K and V tiles. Each warp loads the transposed values directly into tensor-core registers. On another L4 run with the same setup, the sparse kernel took 369 ms instead of 498 ms in an 8K profile. Unprofiled A–B–B–A median prefill rose from 2,598 to 2,743 tokens/s (+5.6%, c78cdb32 versus bb8107bc). The first and second reads both improved in each pair.

For 2,048-wide models with elastic expert caching on SM89, windows up to 8,192 tokens keep the block outputs and scatter weights for each token until the next mixer. RMSNorm applies the pending residual update while reading the same values. Layers that need the residual for PLE and the final output still receive it before they run.

On one L4 with 10,600 MiB free, Q8 KV and 1,024-token chunks, the median 8K prefill rate rose from 2,742 to 2,801 tokens/s (+2.16%). Eight processes ran in ABBA then BAAB order after warming the model files. Each read the same prompt three times with prefix reuse disabled and generated 32 tokens. The last two reads per process gave 2,751 and 2,812 tokens/s (+2.23%). A separate Nsight comparison measured 408 versus 12 standalone residual updates and 322 versus 231 ms for updates and normalization together. First-token logits matched byte for byte and all 32 generated IDs agreed at both 8,192 and 131,040 input tokens.

On SM89, the 128-channel sparse attention indexer now assigns a warp to each completed key pool during prefill. The first warp handles partial pools at both ends of a chunk. A separate L4 test against 945d29cb used the same eight-process protocol above. Median 8K prefill rose from 2,952 to 2,996 tokens/s (+1.46%) over all reads and from 2,963 to 3,025 (+2.06%) over the last two reads per process. Nsight measured 84.98 ms versus 0.58 ms for the 88 pooling calls. Prompt logits and 32 generated IDs matched exactly for 1,023-token chunks on a 5,283-token prompt and for 1,024-token chunks at the 131,072-position limit.

For sparse Q8 attention with 256 channels per head on SM89, each lane keeps its query fragment in registers while the warp loads keys and values in 16 × 64 tiles. Shared memory per block dropped from 25,952 to 12,512 bytes. On an L4 with 10,600 MiB free, the same eight-process test against 9d856a54 improved median 8K prefill from 3,118 to 3,248 tokens/s (+4.17%) across all 24 reads and from 3,138 to 3,268 (+4.13%) on the last two reads per process. The model files were warm and prefix reuse was disabled. Prompt logits and 32 generated IDs matched exactly for 5,283, 8,192 and 131,040 input tokens.

Ampere (SM80 to SM88) now uses three of these paths too: the warp-owned K and V tiles for sparse Q8 attention, the pending residual update in RMSNorm and one warp per completed key pool. `TINTERO_QWEN4_AMPERE_PREFILL=0` restores the previous ones. On an RTX 3060 12 GB with IQ3_XXS, Q8 KV, 1,024-token chunks and 8,192-token windows, four rounds with alternating order and a new seed each gave these mean prefill times with prefix reuse disabled:

| Input tokens | Before | After | Prefill speed |
| ---: | ---: | ---: | ---: |
| 8,000 | 5.08 s | 4.40 s | +15.3% |
| 30,000 | 18.49 s | 15.75 s | +17.4% |
| 130,000 | 84.34 s | 71.97 s | +17.2% |

All 12 pairs produced the same 400 sampled token IDs. Prompt logits matched byte for byte at 5,283, 30,000 and 130,000 input tokens. The attention kernel gives most of the gain: its GPU time on the 30,000-token prompt fell from 3.67 to 1.39 s.

### Q5_K and Q6_K layers in the mixed IQ3_XXS checkpoint

The dense projections use several weight types even when the file is labeled IQ3_XXS. The multi-token path now unpacks pairs of Q5_K scales together and decodes four signed Q6_K values with one packed subtraction. A second paired run isolated these changes and the switch to four rows per thread block. It used the same L4 setup, prompts and generation settings as the decode comparison above. The two runs have separate baselines.

| Median tokens/s | bb8107bc | 04da6bbc |
|---|---:|---:|
| Greedy prose | 117.5 | 120.0 |
| Greedy code | 136.0 | 139.5 |
| Sampled prose | 78.9 | 79.5 |
| Sampled code | 115.6 | 117.1 |
| 8,192-token prefill | 2,669 | 2,678 |

Output IDs agreed on every paired request, including an 8K prefix repeated and then extended to 16K. All three builds produced byte-identical first-token logits and the same 32 output IDs after the repeated 131,040-token input.

For a separate warm-cache check, each process alternated six requests per prompt in greedy mode. Excluding the first request per prompt, the median gains over ten samples per build were 0.46% for prose and 0.60% for code. The last process pair favored the baseline. The small decode gains depend on run conditions.

A second 131,040-token prompt interleaved source code with three two-word phrases at 10%, 50% and 90% depth. Both c78cdb32 and 04da6bbc recovered all three associations twice. All four runs agreed on the first-token logits byte for byte and on the 32 generated IDs. In launch order, prefill took 112.7 s (candidate), 54.1 s and 56.2 s (baseline), and 52.4 s (candidate). The first run was much slower, so these timings do not establish a long-context speedup. This single retrieval prompt covers only one aspect of long-context quality.

### Comparing MTP and DFlash2 with greedy single-token decoding

Use one file of comma-separated token IDs per prompt. For example, to test the embedded MTP head at two draft lengths, run

```sh
TINTERO_QWEN4_KV_Q8=1 python3 tools/qwen4_mtp_bench.py ./build/tintero \
  models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  code.ids prose.ids --steps 4 5 --min-p 0.55 --repeat 2 > sweep.jsonl
```

To test DFlash2 on the same target, replace `--min-p 0.55` with `--dflash models/dflash2-Qwen4-35B-A3B-Q8_0.gguf`. The reference runs without the external head. The sweep sets `TINTERO_QWEN4_DRAFT_N` for each requested width and checks the active head at startup. The `mode` field identifies `reference`, `mtp` or `dflash`. For DFlash2, `offered` counts proposals examined through the first rejection. Use the `proposed` histogram in the stderr metrics to count all generated proposals.

By default, the benchmark starts a fresh process for the reference with MTP disabled and for each combination of draft length and threshold. It disables prefix reuse, suffix drafting and saved expert profiles. Each JSON line records one request, including the first after loading. Decode throughput excludes the first token. `accepted_per_ms` counts accepted drafts per millisecond of total decode time. A non-null `first_mismatch` gives the first differing token position, starting at 1, relative to the first reference run for that prompt. The sweep finishes all configurations and exits with status 1 on any mismatch.

With fast verification (the default at the time), both draft lengths reproduced all 256 reference IDs on a code continuation. On a prose continuation they agreed with each other but diverged from the reference at token 13 in both repetitions. Agreement between draft lengths alone does not establish parity with single-token decoding.

MTP now defaults to exact verification, using single-token projection arithmetic and split-KV reduction order with up to seven draft tokens. The benchmark follows this default for MTP; DFlash2 keeps its fast default. Use `--exact-verify` (or `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`) to request exact arithmetic explicitly, including single-request DFlash2, or `--no-exact-verify` to measure the fast path. Exact mode keeps the existing single-request CUDA graph paths where eligible. Each JSONL row reports its `verify_decode_math` setting. `--serial-verify` selects the fast multi-row reference when no override is supplied and cannot be combined with exact verification. Use it to check consistency of the fast path, not parity with the one-row decoder.

On the same two short prompts, five-step MTP with this option matched all 256 IDs twice per prompt. For the first 64 steps of the prose example, a separate run with full logits instead of the top-20 shortlist matched all 248,320 logits per step bit for bit. Mean greedy decode rates in tokens/s over two runs on the L4 were

| Prompt | Single token | MTP, fast (old default) | MTP, exact |
|---|---:|---:|---:|
| Prose | 56.4 | 121.9 | 91.3 |
| Code | 54.9 | 134.3 | 108.0 |

The fast MTP prose run generated a different continuation. The exact mode also matched single-token decoding for 128 output IDs after an 8,192-token prompt and for 32 output IDs after 131,040 input tokens. These measurements cover the tested prompts and checkpoint only.

#### Measuring the fast verification path

Set `TINTERO_QWEN4_VERIFY_DECODE_MATH=0` to opt in to experimental fast MTP with at most two requested slots. Its multi-row Q8 arithmetic can change output tokens compared with the serial target decoder. With more than two requested slots the engine uses exact MTP per slot even when fast was requested. For a seeded comparison with those kernels, add `--serial-verify`. This reference loads the MTP block for snapshot storage, makes no proposals and advances one token per call. A second padding row selects multi-row arithmetic. The engine consumes only the first distribution and rolls back the padding row. Fast MTP and DFlash2 also use this padding when only one output token remains to be sampled. This keeps the final step on the same arithmetic path as earlier verification rounds. Use the serial reference to check token agreement only. Without this option the reference uses the ordinary one-row decoder. Keep `TINTERO_QWEN4_VERIFY_DECODE_MATH=1` for tests against that decoder.

Use `--sampled` for temperature 1, top-k 20 and top-p 0.95. The default seed is 42. For DFlash2, set `TINTERO_QWEN4_DFLASH_COUPLED=1` to preview a copy of the target RNG and accept only tokens matching the target draw. The default rejection sampler consumes different random draws and can return different sequences under the same seed.

With coupled sampling, try `TINTERO_QWEN4_DFLASH_MIN_P=0.25` to shorten verification. DFlash2 still generates the whole block. The engine always verifies the first proposal and stops before the first subsequent proposal whose sampled token has a draft probability below the threshold. This saves target work on unlikely continuations. The default is 0 (disabled). The coupled cutoff has no effect on rejection sampling or on greedy drafts with the default settings.

For greedy DFlash2, set `TINTERO_QWEN4_DFLASH_ADAPTIVE=1` to shorten verification when the selector loses confidence. The engine multiplies the winning probabilities over successive shortlists and keeps the longest prefix with a product of at least 0.35, always keeping the first proposal. Set `TINTERO_QWEN4_DFLASH_MIN_P` to a value in (0, 1] to override that threshold. Zero or an invalid value restores 0.35 in adaptive mode. Unset the adaptive flag to restore fixed windows. DeepSpec takes precedence.

On an L4 with resident Qwen4-35B-A3B GSQ-RCO-IQ3_XXS, Q8_0 KV and the Q8_0 DFlash2 draft, adaptive verification at 0.35 matched the fixed seven-proposal run on all 18 greedy completions (six prompts, three runs each, 96 output tokens). Median decode speed per prompt rose by 1–9% for Python and Rust and 31–68% for English and Spanish prose. These short continuations used a 4096-token context limit with prefix reuse and suffix drafting disabled. The additional CUDA flags below were off.

The following commands take an engine path and the first model shard in the shell variables `engine` and `model`. The edit benchmark generates a CSV processing script with a variable rename request, preceded by enough synthetic log entries to reach the requested input length. It uses the tokenizer embedded in the model. Omit `--suffix-first` to disable suffix drafting for the control.

```sh
TINTERO_QWEN4_VERIFY_DECODE_MATH=0 python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --edit-tokens 8192 --length 128 --suffix-first
TINTERO_QWEN4_VERIFY_DECODE_MATH=0 python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --edit-tokens 131040 --length 32 --suffix-first --repeat 1
```

On an L4 starting with 10,600 MiB free, fast MTP5 matched the serial verification reference for 24 responses of 256 tokens each. The four sampled prompts covered Python, English prose, Spanish and Rust. The Python and English prompts also ran greedy. DFlash2 with three and five proposals matched on greedy requests. For sampling, coupling matched all 16 fast-mode responses tested, with a speed cost on prose. The uncoupled sampler matched none of 32 sampled responses. On the first 60 teacher-forced positions after the initial output of each of four prompts, verification widths 2, 4 and 6 gave identical full logits. Mean KL divergence from the original single-row distribution to the fast distribution was 0.00392 nats per position. Ten of 240 positions changed the top candidate.

#### Comparing a single change to the coding preset

Run the native benchmark with the IQ3_XXS model and embedded MTP. Use one of `--steps`, `--min-p` or `--suffix-cap` with `--coding-ab`. The latter two control draft confidence and the maximum number of suffix proposals. The target samples at temperature 1, top-p 0.95 and top-k 20 throughout.

```sh
python3 tools/qwen4_mtp_bench.py "$engine" "$model" --coding-ab --steps 4 --code-suite --seed 307 --repeat 1 --prime-drafts > code.jsonl 2> code.log
python3 tools/qwen4_mtp_bench.py "$engine" "$model" --coding-ab --suffix-cap 15 --edit-tokens 8192 --length 512 --seed 73 --repeat 2 > edit.jsonl 2> edit.log
```

The benchmark reads [the coding preset](native-iq3-xxs-code.json) and uses four fresh processes in order. The serial reference uses verification arithmetic. The next three run the preset, the candidate and the preset again. Each starts with the same expert profile or none. Prefix reuse is enabled within each process and disk persistence is disabled. Optional draft warmups run in separate processes after the reference. Keep other environment overrides fixed and record the engine revision, model and device.

Each JSONL row identifies its `arm`. Check `experts_vram`, `experts_ram` and `experts_disk` for changes in initial placement. The engine reports decode expert `hits` and `lookups`, plus `upload_mib` and `disk_mib` for the whole request. Look for `CODING_AB` in stderr for the three rates in run order. Each repeat gets its own summary. Pooled throughput divides total decode steps by total decode time. The median gives each request equal weight. Both include thinking. Compare `edit_file_ms` separately for edits.

`control_drift_pct` gives the percentage change in pooled throughput from the first control to the last. `decode_vs_faster_control_pct` compares the candidate with the faster control. A large swing between controls warrants a rerun under steadier conditions.

A mismatch in IDs or finish reason against serial, a missing edit, a wrong workspace answer or different prefix reuse across the three timed runs invalidates the comparison. A valid slower result still exits successfully. Repeat with independent seeds before treating a small lead over both controls as a gain. Check quality with held-out perplexity and KL divergence separately.

For long tool turns, replace `--code-suite` with `--agent-tokens 32768 --length 1024`. For retrieval, use `--workspace-tokens 65536` and then `--workspace-tokens 130048` in separate runs with `--context 131072 --length 1024`. This checks the three changing constants at 10%, 50% and 90% depth. Inspect `reused` to distinguish a fresh read from a resumed turn.

#### Generating code from scratch

Use `--code-suite` to run four source completions (Python, Rust, TypeScript and C++) followed by two chat requests (Go and Python). The chat prompts use the GGUF template with thinking enabled. The benchmark checks token agreement and reports timings. It does not execute generated code or score task completion.

For built-in coding chats, agent edits and workspace requests, check `think_closed` and `answer_complete` before comparing answer speeds. A short run can spend its entire budget on reasoning. The benchmark counts `answer_tokens` after `</think>` and before `<|im_end|>`. It marks a nonempty answer complete only when the end marker appears and the engine reports a stop. A complete answer can still contain incorrect code.

`answer_first_ms` measures time from sending the request to receiving the first answer token. `answer_ms` measures time from the end of reasoning to the last answer token. `answer_tok_s` uses that interval and is null when no answer arrived or the interval was zero. These timings use client arrival times, so several tokens from one verification round can arrive together. `tok_s` still covers the full decode.

When comparing draft policies, add `--prime-drafts` to read the n-gram rows touched by rejected proposals before timing any draft policy. The serial reference runs first as usual. Each policy then processes all prompts once in a separate process with the same parity checks. Only the reference and the measured runs appear in JSONL. The warmup writes diagnostics to stderr. Each measured process starts with fresh in-memory expert and prefix caches. File pages can still be evicted between runs.

The benchmark disables saved expert profiles by default. To measure a restart, pass `--expert-profile FILE` with a profile from the same model and configuration. The benchmark reads it once and gives every process a private copy, including the reference and warmup. `expert_profile_supplied` records this choice. Check the engine log for the number of rows seeded. Incompatible layer or expert counts can prevent loading.

With the full expert store in RAM and zero-copy slabs disabled, repeat the same benchmark with `TINTERO_QWEN4_HOT_SEED=0` to skip proactive GPU cache fills. This also disables warming after prefill. Keep the profile file and request order fixed. Unset the variable to restore the default.

`startup_ms` measures time from launching the process to `READY`. It repeats on each row for that process. `process_elapsed_ms` runs from the same start through the current response, including earlier requests and benchmark work between requests. Compare the last row of matching sequences to include startup costs. `total_ms` still covers only prompt processing and decode for one request.

On Linux, `storage_read_bytes` reports the change in the engine's `/proc/<pid>/io` read_bytes counter from immediately before each request through DONE. It covers the whole request and all engine threads, including reads unrelated to n-grams. A value of zero can include reads served from the OS cache. The field is null when the counter is unavailable.

The native benchmark stops at the engine's EOS by default. To include other turn boundaries, pass `--stop-token ID` once per additional token. For example, `--stop-token 248044` adds `<|endoftext|>` for the ISTA IQ3_XXS tokenizer. The reference and speculative runs both count the stop token. Compare the same stop settings and check `generated` and `finish` before comparing rates.

```sh
python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --code-suite --length 256 --repeat 2
```

Compare equal seeds and prompt order. The second pass measures warm execution without prefix reuse. Run a second seed with `--seed 73` to check sensitivity to the generated sequence.

#### DFlash2 prefill with offloaded experts

Set `TINTERO_QWEN4_DFLASH_PREFILL_WINDOW=1` to reuse expert uploads across several target chunks. The engine saves the target activations needed to rebuild the draft KV ring, starting at the first whole chunk that overlaps the draft sliding window. For five taps of width 2,048 and a 2,048-token ring, a full 8,192-token window with 1,024-token chunks needs 80 MiB of temporary storage. A partial window can require one more chunk. The engine splits a window at a prefix checkpoint to save the ring at the correct position.

To compare both paths, set `draft` to the DFlash2 GGUF path and run the same edit with each setting.

```sh
export TINTERO_QWEN4_DFLASH_COUPLED=1 TINTERO_QWEN4_DFLASH_MIN_P=0.55
export TINTERO_QWEN4_PREFILL_WINDOW=8192 TINTERO_QWEN4_PREFILL_CHUNK=1024
export TINTERO_QWEN4_WIN_MOE_BM=8192 TINTERO_QWEN4_WIN_MOE_SLICE=256
for window in 0 1; do
    TINTERO_QWEN4_DFLASH_PREFILL_WINDOW=$window python3 tools/qwen4_mtp_bench.py "$engine" "$model" --dflash "$draft" --steps 5 --sampled --serial-verify --edit-tokens 8192 --length 128
done
```

On an L4 with 10,600 MiB free, IQ3_XXS, Q8 KV, lazy cache warmup and no prefix reuse, warm prefill rose from 1,715 to 3,270 tokens/s. Decode fell from 144 to 134 tokens/s. Mean time for the complete edit fell from 5.66 to 3.46 seconds across two warm runs per setting. One 131,040-token edit with 32 output tokens took 82.58 seconds with chunked prefill and 43.92 seconds with windowed prefill. Both lengths matched the seeded serial Q8 reference. Measure total latency on your own prompt and output lengths, especially for short inputs.

#### Coding preset measurements

The earlier [coding preset](native-iq3-xxs-code.json) with the 98,304-row limit and the [general preset](native-iq3-xxs.json) ran in ABBA order on an L4 with 8,848 MiB free before launch. The engine started with 4,239 GPU expert slots and all offloaded experts in host RAM. Each process used temperature 1, top-p 0.95 and top-k 20. Decode rates pool tokens after the first over decode time. Latency includes prompt processing.

| Request | General tok/s | Coding tok/s | General latency | Coding latency |
|---|---:|---:|---:|---:|
| Python, warm | 105.1 | 116.3 | 2.56 s | 2.33 s |
| Rust, warm | 108.7 | 118.2 | 2.02 s | 1.87 s |
| Six coding tasks, mean latency | 88.6 | 101.8 | 2.93 s | 2.58 s |
| 8K file rename, first read | 83.6 | 91.0 | 9.07 s | 8.63 s |
| 8K file rename, cached | 90.0 | 110.5 | 5.68 s | 4.62 s |
| 32K tool chat, first read | 80.6 | 91.8 | 15.46 s | 14.97 s |
| 32K tool chat, cached | 90.2 | 108.1 | 4.05 s | 3.38 s |

Each process alternated Python and Rust twice with seed 42. The warm pair had no shared prefix. Rust stopped after 209 tokens and Python reached 256. The six tasks used seed 211 for Rust, Python, TypeScript and C++ completions and Go and Python chats. The file edit and tool chat each ran twice with seed 42 and limits of 512 and 768 tokens. Both returned the complete renamed file. The 8K edit starts before the first function, so its timing differs from tests that start inside a function name.

In a separate single pass per preset, the first 130,048-token Rust workspace took 46.62 s with the general preset and 46.76 s with the coding preset. Changing a file at 90% depth took 45.77 s and 6.67 s respectively. Changing another at 50% took 45.88 s and 26.69 s. The coding preset reused 114,688 and 57,344 tokens. All nine workspace answers including serial references returned the three correct values. Across both comparisons and a short prose check, all 64 speculative answers matched serial Q8 on the initial logits and 17,140 generated token IDs.

#### Coding with less free VRAM

Try the following settings when the desktop leaves about 8.6 GiB free before loading IQ3_XXS. The first run uses the default eviction policy and full draft search. The second enables both options for that invocation. Unset both variables or set them to zero to restore the control.

```sh
for settings in '0 0' '1 90112'; do
    TINTERO_QWEN4_SAMPLE_VICTIMS="${settings% *}" TINTERO_QWEN4_DRAFT_VOCAB="${settings#* }" \
        python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --code-suite --prefix --suffix-first --seed 107 --repeat 2
done
```

With every offloaded expert in host RAM, a full VRAM pool can select an eviction candidate from the next 16 rows on its clock. A row gains 256 layer visits of protection per recent use, capped at 64 uses. The normal frequency decay still applies. The engine skips rows needed by the current call and falls back to its full scan if all sampled rows are busy. The draft vocabulary option affects only the MTP proposal search.

On an L4 starting with 8,848 MiB free, the engine allocated 4,239 expert slots at startup. The following rates aggregate decode tokens after the first token of each 256-token response. Each process repeated a pair of Python and Rust completions, then repeated a group of four tasks covering TypeScript, C++, Go and Python. Each configuration ran twice in opposite orders with seed 42. The table counts only the repeated requests.

| Settings | Python and Rust (tok/s) | All six (tok/s) | Mean time including prompt, all six (ms) |
|---|---:|---:|---:|
| Control | 105.54 | 99.79 | 2,772 |
| Sampled eviction | 112.86 | 105.09 | 2,647 |
| Draft limit only | 105.29 | 101.03 | 2,741 |
| Both | 114.12 | 107.08 | 2,603 |

A separate seed 107 run repeated the entire suite in four processes, with both options enabled in the first and last. Warm decode rose from 93.92 to 103.32 tokens/s. Expert uploads across both passes fell from 109.71 to 91.58 GiB per process. All 162 speculative responses across the coding runs and a short prose check matched serial Q8 verification. The general preset leaves both options off. Capacity and transfer costs depend on the machine and other GPU workloads.

In a separate single pair with both options, repeated 8K Python editing slowed from 161.63 to 152.32 tokens/s. A repeated 130,944-token chat with 128 generated tokens rose from 75.71 to 77.80 tokens/s. All eight speculative outputs matched the serial reference. Keep the default settings for edits until you measure your own workload.

#### Reusing passages during edits

The IQ3_XXS preset enables `TINTERO_QWEN4_SUFFIX_FIRST=1` and `TINTERO_QWEN4_SUFFIX_MAX_EXTRA=6` with five-step MTP. To restore the previous policy, set these values to `0` and `2` respectively in the preset. A matching suffix in the prompt or generated text can supply up to seven proposals. The engine updates MTP state and sends the copied proposals through normal target verification. A mismatch discards the rest of the proposed passage. Without a match, MTP drafts as usual.

In an ABBA comparison on an L4 with 10,600 MiB free, the sampled 8K Python edit rose from 152 to 179 decode tokens/s on a repeated prompt. After changing one token in the last block, the engine reused 7,168 tokens and decode rose from 141 to 173 tokens/s. Total latency for that request fell from 1.75 to 1.59 seconds. Short Python and Rust completions changed by less than 1%. The comparison used 128 output tokens, seed 42, Q8 verification and the previous suffix policy as the control.

Check `edit_file_present` alongside speed for synthetic edits. It reports whether the complete renamed file appears with the expected lines, after thinking for chats. A length cutoff can leave the file incomplete even when all tokens match the reference. The original 8K completion uses an 80-character prefix ending in `def su`. Use `--edit-line-prefix` to end before the first function instead. Add `--edit-pair` to rename both `threshold` to `max_batch_size` and `totals` to `counts_by_name` in the Python completion. The file check requires both edits. Compare timings only for matching prompts.

For a complete edit, `edit_file_tokens` counts generated tokens through the last character of the first correct file. It includes thinking and any introductory text. `edit_file_ms` measures wall time from sending the request until the benchmark receives that token, including prefill. `edit_tail_tokens` and `edit_tail_ms` cover the remaining output through the last token. These four fields are null if the requested file is missing or incomplete. The benchmark locates the file after generation so a later token that changes its final line cannot produce a false success. Full-response throughput and token comparisons still use every output token.

```sh
TINTERO_QWEN4_VERIFY_DECODE_MATH=0 python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --edit-tokens 8192 --edit-line-prefix --length 512 --suffix-first
```

With suffix-first enabled, `TINTERO_QWEN4_SUFFIX_EDIT=1` lets the drafter remember up to four distinct substitutions during a request. Learning a new replacement for the same source tokens updates the existing entry and moves it to the front. When the list fills up, the next distinct substitution displaces the oldest one. The original and replacement may each span one to four tokens and can differ in length. It looks for seven matching tokens before the edit and three after it in the prompt. Subsequent copies can propose the replacement. If verification ends midway through a replacement, the drafter resumes at the next token. It abandons that position as soon as a committed token differs. The target model still verifies each proposal. Unset the variable or set it to `0` to restore ordinary suffix matching.

On an L4 starting with 8,848 MiB free, the original single-token rule improved the sampled 32K tool chat with cached prefix from 94.67 to 99.42 decode tokens/s at the default cap of seven. The first request rose from 85.03 to 85.91. The 8K line-aligned completion with cached prefix rose from 88.71 to 97.28. These runs used seeds 42 and 73, a 512-token limit, and `--stop-token 248044`. The chat ended after 366 or 466 tokens. Both completions reached the limit. The chat test reversed process order on a second pass, while the completion test ran once per setting. All 36 speculative outputs across caps 7 and 15 matched serial Q8 verification and contained the complete revised file.

In a separate L4 test, four multi-token renames averaged 111.28 decode tokens/s with the new rule and 107.13 with the single-token rule in v0.4.0. Time to receive the complete file fell by 2.53%. Each process handled three 8K source edits, a 32K tool chat and a single-token control, repeating each request once. The second pair of processes ran in reverse order. All 40 responses matched the serial Q8 token IDs. These timings cover repeated substitutions in Python files.

Keeping four substitutions instead of one increased pooled decode speed from 114.92 to 120.08 tokens/s on three completed double renames. The time to receive the edited file fell by 2.47%. These were two 8K Python completions and one 32K tool chat on an L4 with 8,848 MiB free, with two requests per case in each of four processes in ABBA order. A fourth double rename was incomplete even in serial mode and is excluded from these rates. The single-rename control changed by less than 0.1% in decode speed. All 40 speculative responses matched serial Q8 verification.

Tracking the source position across verification rounds reduced the number of rounds from 1,108 to 1,068 on six exact file edits. Pooled decode rose from 126.51 to 129.89 tokens/s and time to receive the edited file fell by 2.26%. A Python queue rename accounted for 28 of the 40 saved rounds. The two newly added tasks with exact files gained 0.30% together. The L4 test used the same memory budget and ABBA order, seven 8K tasks and one 32K tool chat. Two Python edits failed the file check even in serial mode. Across all eight tasks, all 64 speculative outputs matched serial Q8 verification and pooled decode rose from 126.55 to 129.15 tokens/s.

For edits that copy most of the input, try `TINTERO_QWEN4_SUFFIX_MAX_EXTRA=14` to allow up to 15 proposals. Restore `6` for the IQ3_XXS preset. This option requires a single text request on SM 8.9 with fast MTP verification and suffix snapshots enabled. MTP still chains at most seven steps. Wider verification uses two groups of at most eight rows for dense projections. Each group has at least two rows so it uses multi-row arithmetic. The engine reserves more rollback storage at startup, which can reduce expert cache capacity even when no suffix matches.

```sh
for cap in 7 15; do
    python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --prefix --suffix-first --suffix-cap "$cap" --edit-tokens 8192 --length 256
done
```

The benchmark checks the engine's reported capacity before timing MTP. The cap bounds proposals on a match. To inspect actual accepted lengths, enable `TINTERO_QWEN4_SPEC_STATS=1` and read the acceptance histogram on stderr.

With 10,600 MiB free on an L4, the higher cap reduced the expert cache from 5,785 to 5,728 entries. The table shows repeated-prompt decode rates with temperature 1, top-k 20, top-p 0.95 and Q8 KV. Each rate divides all decoded tokens after the first token of each response by total decode time.

| Task | Input tokens | Output tokens | Cap 7 (tok/s) | Cap 15 (tok/s) |
|---|---:|---:|---:|---:|
| Python edit | 8,192 | 256 | 183.27 | 206.01 |
| Coding chat with tool output | 32,768 | 366 or 466 | 125.39 | 120.68 |
| Coding chat with tool output | 130,304 | 768 | 104.97 | 104.62 |

The edit ran in ABBA order with seeds 42 and 73. The chat measurements used one process per cap, both seeds at 32K and only seed 42 at 130,304. Across cold and repeated requests including greedy edits, all 26 speculative responses matched serial Q8 verification. The IQ3_XXS preset keeps the cap at seven.

Use `--agent-tokens` for a synthetic coding conversation rendered by the model's chat template. It contains a tool call, test logs, Python source and an open `<think>` block. The requested length includes the entire input. Use `--prefix` with one prompt and two repeats to measure cold and repeated requests. Check `reused` and `first_mismatch` in the JSON output. Compare the earlier strategy (`--suffix-after`) with the IQ3_XXS preset (`--suffix-first`). Omitting both options disables suffix proposals.

```sh
for policy in --suffix-after --suffix-first; do
    python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --prefix "$policy" --agent-tokens 32768 --length 256
    python3 tools/qwen4_mtp_bench.py "$engine" "$model" --steps 5 --sampled --serial-verify --prefix "$policy" --agent-tokens 130304 --length 768
done
```

On an L4 starting with 10,600 MiB free, the following two edits retained most of the input. Rates are aggregate greedy decode tokens/s for 256-token replies, excluding the first token. Both configurations used strict verification, Q8 KV and a 90,112-token draft vocabulary.

| Edit | Standard | Suffix first | Standard, cached prefix | Suffix first, cached prefix |
|---|---:|---:|---:|---:|
| Rename a Python variable | 137.0 | 152.6 | 149.6 | 170.1 |
| Replace two words in English prose | 152.6 | 172.5 | 162.4 | 190.0 |

Each cell covers four replies. The first pair of columns includes the first request in each of two processes with prefix reuse disabled. The cached measurements use the two exact repeats after the initial request in each process, in ABBA order. All 104 replies across the configuration sweep and cache tests matched single-token decoding, including 16 sampled replies. A separate 131,040-token prompt matched all 32 output IDs and the final prompt logits byte for byte. Free-form code review and summary prompts had no direct matches. These edit rates depend on source overlap.

#### Limiting the MTP draft vocabulary

For an experimental speedup in fast or strict verification, set `TINTERO_QWEN4_DRAFT_VOCAB=90112`. The MTP proxy then searches IDs 0 through 90,111 while the last 32 prompt and generated tokens are in that range. A higher ID restores the full search for the next 32 positions. The target still verifies each proposal with the original vocabulary. The search limit can change draft probabilities, acceptance and the number of verification rounds. Check performance on your own languages and tokenizer before enabling it.

On an L4 with 10,600 MiB free, Q8 KV and five MTP steps, median warm throughput rose from 129.9 to 135.0 tokens/s for code and from 107.5 to 111.7 for English prose. Eight processes ran in ABBA then BAAB order. Each generated 256 tokens for each prompt three times with prefix reuse disabled. The last two pairs counted as warm. All 48 answers matched the saved single-token reference IDs.

Across nine additional prompts, four greedy runs per prompt reduced total decode time by 1.0%. The Spanish and Chinese prompts showed no gain. All 36 greedy outputs and 18 sampled outputs (temperature 1, top-k 20, top-p 0.95, seed 42) matched single-token decoding over 128 tokens. The sampled runs had inconsistent verification times, so they only establish parity.

#### MTP startup after long prompts

Windowed prefill uploads several chunks of token embeddings through one pinned host buffer. The engine now waits for each upload to finish before overwriting that buffer. This can change the proposals compared with older builds that reused it early.

When the MTP experts are resident, eligible prompt chunks larger than 16 tokens now update only keys, values and the pooled index. The target model supplies the residual for the next chunk. The MTP block still runs in full when proposing tokens.

Both builds in this comparison protected the host buffer. On an L4 with 10,600 MiB free, the change reduced median time from the first to the second output token from 100 to 76 ms after an 8,192-token prompt. Median prompt plus decode time fell from 2,922 to 2,818 ms for 32 output tokens and from 3,656 to 3,526 ms for 128. Throughput over the last 96 tokens was similar at 139.1 and 139.8 tokens/s.

The eight processes ran in ABBA then BAAB order with Q8 KV, 1,024-token chunks, five MTP steps, a 0.55 threshold, strict verification and the 90,112-token draft vocabulary. Timings use warm greedy requests without prefix reuse. Generated IDs and proposal traces matched across builds for all 40 greedy requests and eight sampled requests. Only the sampled requests enabled prefix caching.

#### Cumulative strict verification results

The first strict implementation (`784acc62`) and `1e780075` ran on the same L4 with 10,600 MiB free, Q8 KV and a 131,072-token context limit. Both used five MTP steps, a 0.55 threshold and single-token verification arithmetic. The newer build used the IQ3_XXS preset's larger routed batch and lazy expert loading plus the optional 90,112-token draft vocabulary. These figures measure the combined changes since the first strict build.

| Warm median (tokens/s) | First strict build | Updated strict build | Change |
|---|---:|---:|---:|
| English prose | 89.7 | 112.5 | +25.4% |
| Code | 108.2 | 138.0 | +27.6% |
| 8,192-token prefill | 2,811 | 3,147 | +12.0% |

Eight processes ran in ABBA then BAAB order with prefix reuse, suffix drafting and saved expert profiles disabled. Each processed the 8,192-token prompt three times with 32 output tokens, then alternated code and prose three times each with 256 greedy output tokens. Medians use the last two requests per prompt in each process. Decode timing excludes the first token. All 48 short-prompt outputs matched the single-token reference IDs. All 24 long-prompt outputs agreed across builds.

The two builds accepted 175 of 243 proposals for prose and 200 of 231 for code. Median verification time per response fell from 2,538 to 2,028 ms for prose and from 2,090 to 1,648 ms for code. Verification still took about 89% of decode time on both prompts.

In separate checks at 8,192 and 131,040 input tokens, both builds produced bit-identical final prompt logits and the same 32 generated IDs. The longer input repeated a 32,768-token sequence. This tests numerical parity on that input only.

#### Cost of strict verification by batch width

An instrumented build of `6e8b66e0` replayed proposals on an L4 with 10,600 MiB free, the ISTA IQ3_XXS checkpoint, Q8 KV and a 131,072-token context limit. Only the first row below measures normal generation. The other rows supply proposals from a file before timing begins. The target still verifies each batch and selects every emitted ID.

| Proposal source | Prose (tokens/s) | Code (tokens/s) |
|---|---:|---:|
| Live MTP, five steps, threshold 0.55, draft vocabulary 90,112 | 117.8 | 142.3 |
| Replay of those same proposals, including rejected tokens | 125.0 | 153.6 |
| Same rounds with the rejected tails removed in advance | 140.2 | 162.8 |
| Seven correct proposals per round whenever space permits | 213.3 | 204.5 |

The third row keeps the original 80 rounds for prose and 55 for code. The last row uses the known answer to finish in 32 rounds. To reach 160 tokens/s on prose and 180 on code with this last schedule, a drafter could spend at most 12.44 and 5.30 ms per round respectively, assuming perfect acceptance and unchanged verifier performance.

A separate sweep varied batch width from one to eight, counting the current token as the first row. Fitting a line to the median verification time at each width gave 15.22 ms plus 3.21 ms per proposal for prose and 15.39 ms plus 3.33 ms per proposal for code. The largest absolute residual was 0.43 ms. These fits describe the two short prompts tested.

Rates use median warm decode time for 255 tokens following the first token. The live run had two warm repetitions and each replay had three. All outputs matched greedy single-token decoding over 256 IDs. Replay used seven snapshot slots and live MTP used five. Both runs cached 5,911 experts. Prefix reuse, suffix drafting and saved expert profiles were disabled.

#### External drafter on the mixed IQ3_XXS checkpoint

One L4 run with 10,600 MiB free compared the embedded MTP head against Q8_0 DFlash2. Each process generated 256 tokens for code and prose twice. The table shows the second request per prompt in tokens/s, with Q8 KV, a 131,072-token context limit, prefix reuse off and suffix drafting off.

| Drafter | Strict prose | Strict code | Fast math prose | Fast math code |
|---|---:|---:|---:|---:|
| MTP, 5 steps, threshold 0.55 | 110.47 | 134.48 | 121.85 | 138.09 |
| DFlash2, 3 steps | 87.73 | 114.16 | 121.21 | 129.48 |
| DFlash2, 5 steps | 78.17 | 122.71 | 111.54 | 137.47 |
| DFlash2, 7 steps | 67.48 | 125.48 | 97.06 | 136.00 |

All strict requests reproduced the greedy reference IDs. With fast math, the prose diverged at token 13. These are single warm observations on two short prompts. DFlash2 at width seven accepted 28% of all proposed positions on strict prose and 66% on strict code. The longer block made prose verification more expensive per accepted token.

#### Reusing FP32 activations during MTP verification

On CUDA SM89, exact verification shares FP32 activations between adjacent output rows in Q4_K, Q5_K, Q6_K and IQ4_XS projections. IQ4_XS also uses byte permutations to look up four weights at a time in the multi-vector dot product. Each lane accumulates the same products in the same order as in single-token decoding.

A paired test on one L4 with 10,600 MiB free measured the Q4_K and Q6_K changes alone. Median greedy decode rose from 90.77 to 97.37 tokens/s for prose (+7.3%) and from 110.15 to 119.15 for code (+8.2%). Both sides used `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`, Q8 KV, five MTP steps and a 131,072-token context limit. The runs alternated baseline, candidate, candidate, baseline. Each process generated 256 tokens for code and prose twice, with prefix reuse and suffix drafting disabled. All 16 requests reproduced their single-token reference IDs.

A second L4 test compared that Q4_K and Q6_K baseline with the additional Q5_K and IQ4_XS changes. Four processes per build ran in ABBA then BAAB order. Counting only the second request per prompt in each process, median throughput rose from 100.94 to 110.41 tokens/s for prose (+9.38%) and from 123.82 to 133.75 for code (+8.02%). Across both passes, all 32 responses matched the reference token IDs. These figures measure greedy decoding with exact verification enabled. With it disabled, a separate ABBA run showed less than 0.3% change in warm throughput for both prompts.

## Concurrent requests and prefix slots

Set `TINTERO_QWEN4_BATCH=2` to run two clients on one native engine. The scheduler shares the model weights and expert cache. Each sequence keeps its own attention, recurrent and PLE state. In a multi-row decode step without live LoRA, dense projections, mixers, shared experts and the output head process exact single-token rows in balanced groups of up to eight, while all active rows go through the MoE together. New requests enter between steps. A long prefill window can delay decode and cancellation until it finishes.

The default is one active request. Request 1–32 active contexts (`TINTERO_QWEN4_BATCH`), each up to `--max-context` including the reply. Active admission is decoupled from the 16-token per-sequence verification window and automatically admits fewer slots when free VRAM, reclaimable expert cache, per-slot state, batch workspace scratch and VRAM headroom do not fit every requested context. The first context keeps elastic KV growth when enabled. Admission reserves full KV for each additional active context, so a smaller `--max-context` can admit more clients. When the HTTP server is running, `/health` reports `active_slots` and `cache_slots`. Requests above the active count wait in the HTTP queue.

Concurrent batching works with embedded MTP, explicit `--draft` MTP or DFlash2 drafters, per-request block projection (`ablate`), and live LoRA (`TINTERO_QWEN4_LIVE_LORA=1`). With default MTP, requests can overlap but verification runs the exact path separately per active slot. The slot retains its verified residual until the scheduler resumes that request. Fast grouped MTP is experimental and cannot be selected with more than two requested slots, except through the separate [gfx1201 kernels](FOUR_SESSIONS.md) that `TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1` selects for two to four slots. You can disable embedded MTP with `TINTERO_QWEN4_MTP=0`.

Exact verification costs some speed. On one L4 with the IQ3_XXS model, six code prompts from a single client fell from 132.3 to 122.6 tokens/s compared with fast verification. With four clients and short prompts, total decode was 97.3 tokens/s with fast verification, 93.4 with exact and 127.0 with MTP off. If you serve four clients on a similar card, compare against `TINTERO_QWEN4_MTP=0`.

With `TINTERO_QWEN4_PREFIX=1`, each active slot can keep a reusable prompt. Set `TINTERO_QWEN4_CACHE_SLOTS` (up to 64) and `TINTERO_QWEN4_SLOT_PARK_MIB` to keep extra inactive prompts in RAM. The engine evicts the least recently used parked prompt to stay within the configured slot and payload limits. Restoring a prompt copies its KV and checkpoints back to the GPU. An alternating pair of conversations can reuse their prefixes even if only one fits actively. For example, to try the 131,072-token context preset on a memory-constrained card, launch the server with that context and these settings:

```sh
export TINTERO_QWEN4_BATCH=2 TINTERO_QWEN4_KV=q8 TINTERO_QWEN4_ELASTIC=1
export TINTERO_QWEN4_PREFIX=1 TINTERO_QWEN4_CACHE_SLOTS=2 TINTERO_QWEN4_SLOT_PARK_MIB=6144
export TINTERO_QWEN4_PREFILL_CHUNK=1024 TINTERO_QWEN4_PREFILL_WINDOW=32768
```

The [256K coding preset](native-iq3-xxs-code-256k.json) is the coding preset with a 262,144-token context, four prefix slots and up to 12 GiB of RAM for parked prompts. Use it when an agent leaves a long conversation for a short one, such as a subagent, and then returns.

It was measured on an RTX 5060 Ti 16 GB (`sm_120`) with Windows 10, driver 621.47 and 96 GB of RAM, using nightly `20e07c2e`. Each run read a long document, answered a separate 15,653-token request, returned to the document, answered three short requests and returned again. The baseline is the same preset without its two parking settings, run once. The parking column is one run too.

| Request | Prompt tokens | Prompt read, no parking | Prompt read, parking |
| --- | ---: | ---: | ---: |
| First read | 232,936 | 94.6 s | 91.2 s |
| Return after the 15,653-token request | 233,187 | 95.2 s | 1.2 s |
| Return after three short requests | 233,287 | 97.2 s | 1.3 s |

With parking, both returns reused 232,448 tokens. Peak process memory rose from 13.1 to 16.2 GiB, mostly the parked conversation. Lower `TINTERO_QWEN4_SLOT_PARK_MIB` on machines with less RAM.

For more conversations than fit in RAM, set `TINTERO_QWEN4_SLOT_DISK_MIB` and increase `TINTERO_QWEN4_CACHE_SLOTS`. The [disk parking guide](../SETTINGS.md#parking-inactive-conversations-on-disk) covers storage, temporary RAM and a three-conversation benchmark.

With a fresh log directory, the native benchmark uses the GGUF's tokenizer, compares generated token IDs to serial with embedded MTP disabled, and reports admitted widths, overlapping streams, targeted cancellation, slot reuse, time to first token, throughput and sampled memory. Run this with the HTTP server stopped so that both processes do not compete for VRAM:

```sh
python3 tools/qwen4_batch_bench.py --engine build/tintero \
  --model /path/to/stock.gguf --logs /tmp/qwen4-batch-run
```

For exact MTP parity, keep a fresh log directory, use the two-shard IQ3_XXS model and compare with the serial target-only decoder. The benchmark checks token IDs, finish reason, overlap and actual draft offers for each client. `scheduled_exact_verify_width` counts overlapping verification requests handled separately, not a grouped GPU verify kernel width.

```sh
env -u TINTERO_QWEN4_VERIFY_DECODE_MATH \
  TINTERO_QWEN4_KV=q8 TINTERO_QWEN4_PREFILL_CHUNK=1024 TINTERO_QWEN4_MTP_STEPS=4 \
  python3 tools/qwen4_batch_bench.py --engine build/tintero --model "$model" \
    --widths 2 4 --tokens 128 --mtp --target-reference --require-coverage \
    --expect-mtp-verify exact --logs /tmp/qwen4-mtp-exact
```

Add `--compare-drafts` to also require each client to offer and accept as many drafts as the same request run alone. A lost MTP residual lowers acceptance without changing exact tokens.

Repeat at width four with `TINTERO_QWEN4_VERIFY_DECODE_MATH=0` instead of unsetting it to check the guard; still require `--expect-mtp-verify exact`. The prefill chunk selection is unchanged: do not force 2,048 in the 1,024-token L4 reproduction because long-prompt logits and tokens can change when the chunk size changes.

To test two long prefixes, keep the Q8_0 and window settings above and add `--long-lines 4650 --park-mib 6144`. Add `--long-width 1` to exercise host parking even if the device can admit two active contexts. Adjust `--long-lines` if the tokenizer puts either history outside the benchmark's 110K–131K range. Native runs save the engine's actual batch-width and parking traces. VRAM is sampled across the selected NVIDIA device. Keep other GPU processes idle for comparable memory readings.

To check the full HTTP path, start the server with batching enabled and run the staggered SSE workload:

```sh
python3 tools/qwen4_batch_bench.py --http --url http://127.0.0.1:8085 --widths 2
```

AMD RDNA 3 cards build the same engine through HIP; see [HIP.md](HIP.md).

### Keep system instructions and tools across conversations

The serial native Qwen4 text server can keep complete, chunk-aligned system checkpoints in host RAM. This helps when agents share a long system prompt and tool definitions but send different histories. The default budget is zero. To try it, set both variables before launching the server.

```sh
export TINTERO_QWEN4_PREFIX=1
export TINTERO_QWEN4_SYSTEM_PREFIX_MIB=384
```

The Python server renders the leading system messages and tools independently with a placeholder user, verifies the resulting IDs against the actual prompt and stops before the first user header. The engine checks the Qwen4 turn markers and matches all system IDs, including the final partial chunk. It saves only the checkpoint at the last complete chunk, with the KV rows, scales, pooled keys, recurrent state and MTP state needed to resume. No user turn, assistant output or tool result enters this extra cache. The existing last-prompt cache still operates normally.

The cache belongs to one loaded model. Its key includes the template fingerprint, LoRA generation and block projection mode. Unloading an adapter discards its entries. A cancelled request never publishes a checkpoint. Only successful text requests with an unambiguous Qwen4 system prefix are eligible. Multiple active or parked slots, images, CPU reference mode and DFlash2 bypass this feature. Direct native clients must supply a trusted `system_prefix=<token-count>:<sha256-of-template-source>` hint on `GEN` when the engine advertises a positive `INFO system_prefix` chunk size. Omit it for raw completions.

The 0–16384 MiB budget is separate from the live LoRA archive and covers the retained host entries. An entry that cannot fit is skipped. Least recently used entries are evicted before a new transfer. The ordinary device checkpoints take priority when they cover at least as many tokens. The first call pays for the snapshot, so this is most useful for repeated long prefixes. The engine logs bytes, save and load time, and the number of tokens restored.

Run the following check on an idle GPU with a Qwen4-35B-A3B GGUF. It starts two serial processes in sequence, uses 512-token chunks and a 2,048-token prefill window, and checks reuse, first logits and generated IDs against cold prefill.

```sh
python3 tools/qwen4_system_prefix_check.py --engine build/tintero \
  --model /path/to/stock.gguf --logs /tmp/qwen4-system-check
```

## Reusing repeated text without draft weights

For a single text stream, set `TINTERO_QWEN4_MTP=0` and `TINTERO_QWEN4_SUFFIX_ONLY=1` and omit `--draft`. The engine looks for the last seven tokens in the prompt and previous output, proposes the continuation and verifies it with the target model. A miss uses ordinary decoding. This experiment is off by default. It can speed up repeated code and slow down unrelated text. Images and concurrent serving use ordinary decoding in this mode.

Run `python3 tools/qwen4_suffix_check.py build/tintero /path/to/model.gguf` from the source tree to compare greedy tokens and speed with the option off and on. Each case warms up once before three measured runs.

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
| `TINTERO_QWEN4_PLE_ROW_CACHE` | Set to 1 to cache packed rows of file-backed per-layer embeddings in host RAM during prefill and decode. Default 0 outside [automatic gfx1201 reads](#overlapping-ple-reads-across-prompt-windows). |
| `TINTERO_QWEN4_PLE_ROW_CACHE_MIB` | Row data budget in MiB, default 32. The cache holds at most 131,072 rows and allocates its index separately. |
| `TINTERO_QWEN4_PLE_VRAM_CACHE_MIB` | Maximum MiB for packed PLE rows and upload scratch in VRAM. Default 0. Requires automatic gfx1201 buffered reads, no live LoRA, and Q8_0, Q5_0 or IQ4_NL rows. Normally limited to one sequence. The experimental [batch PLE option](FOUR_SESSIONS.md#ple-and-recurrent-launches) also supports two to four. For a positive budget, the engine prints the allocated size or the reason for skipping the cache to stderr at startup. If allocation fails the engine keeps the host reader. |
| `TINTERO_QWEN4_PLE_IO_DEPTH` | Linux hybrid cache only. Number of grouped reads to hint ahead in large batches, default 64, maximum 256. Set to 0 to disable the page-aware policy. |
| `TINTERO_QWEN4_PLE_MTP_HINTS` | Linux hybrid cache with MTP and page read-ahead only. Set to 0 to disable advisory OS page hints for speculative draft tokens. Default 1. |
| `TINTERO_QWEN4_PLE_STATS` | Set to 1 to print cumulative PLE counters after each protocol prefill and at exit. VRAM hits bypass the RAM counters. Grouped file reads include OS cache hits. With page read-ahead, the log also reports second-window hints and host wait time. |
| `TINTERO_QWEN4_PLE_READ_AHEAD` | Set to 1 to read rows for one upcoming prompt chunk while the GPU processes the prompt. Enables the row cache. Default 0 outside [automatic gfx1201 reads](#overlapping-ple-reads-across-prompt-windows). |
| `TINTERO_QWEN4_PLE_NEXT_WINDOW` | With file-backed PLE and read-ahead enabled, set to 1 to fetch up to one more prompt window after the last PLE gather in the current window. Default 0 outside [automatic gfx1201 reads](#overlapping-ple-reads-across-prompt-windows). This can hide random reads on slow storage. It adds cache work and can delay cancellation until the read finishes. A prompt that fits in one window has no following window to fetch. |
| `TINTERO_QWEN4_DFLASH_PREFILL_WINDOW` | Enable layer-major prefill for text with a sliding-window DFlash2 drafter, elastic KV and offloaded experts. Defaults to 0. Uses the target prefill window below. |
| `TINTERO_QWEN4_PREFILL_WINDOW` | Layer-major prefill window in tokens when experts are offloaded (default 8192; 0 disables windowing). Rounded down to a multiple of `TINTERO_QWEN4_PREFILL_CHUNK`. |
| `TINTERO_QWEN4_PREFILL_FARTHEST` | While reading a prompt, evict the cold expert of the layer read most recently, which is needed last (default 1; 0 evicts in load order). |
| `TINTERO_QWEN4_EXPERT_CACHE_MIB` | Positive upper limit in MiB for the VRAM expert cache (unset for automatic sizing), including when elastic VMM grows it during decode. Setting it below the size of the experts also forces the cache on a card that could hold them. |
| `TINTERO_QWEN4_SAMPLE_VICTIMS` | Set to 1 to choose evictions by age and recent use among 16 cache rows during decode. Requires all offloaded experts in host RAM. Default 0. |
| `TINTERO_QWEN4_RECENT_VICTIMS` | Give recency more weight when sampled eviction is active and the cache holds less than 30% of the offloaded experts. Default 0. Enabled in the IQ3_XXS coding preset. |
| `TINTERO_QWEN4_COMPACT_MTP` | Resize the last residual and MTP concatenation buffers with the activation scratch space. Default 0, enabled in the coding preset. |
| `TINTERO_QWEN4_RETAIN_SHORT` | Allow single-sequence MTP to keep scratch buffers and CUDA graphs after initial chunks of up to 64 tokens with at least 448 MiB free. Requires an elastic expert cache backed by host RAM. Default 0, enabled in the coding preset. |
| `TINTERO_QWEN4_REQUEST_VICTIMS` | In sampled eviction, reduce the eviction score of experts used since reset by 8,192 layer visits. Default 0, enabled in the coding preset. |
| `TINTERO_QWEN4_FAST_CACHE_DECAY` | Set to 1 to halve expert cache scores and admission frequencies every 8 decode calls instead of 64. Try this when requests frequently switch topics. Repeated prompts can slow down. Default 0. |
| `TINTERO_QWEN4_CACHE_DECAY_INTERVAL` | Override the interval in decode calls between halvings of expert cache scores and admission frequencies. Accepts decimal integers from 1 to 256. Missing or invalid values preserve the choice made by `TINTERO_QWEN4_FAST_CACHE_DECAY`. |
| `TINTERO_QWEN4_HOST_CACHE_MIB` | Upper limit for the pinned host-RAM expert pool (auto-sized from available RAM and cgroup memory limit; 0 disables it). |
| `TINTERO_QWEN4_BUFFERED_EXPERTS` | Windows only. Set to 1 to let Windows cache expert file reads. The pinned pool stays enabled. This can speed up repeated reads when experts spill to disk and RAM is available. Compare cold and warm runs separately. The host pool log shows `direct=off`. Default 0 prefers unbuffered reads. |
| `TINTERO_QWEN4_PLE_HOST_MIB` | Host RAM available to pin the offloaded per-layer embedding table (MiB, default 0). CUDA can then gather its rows directly during prefill and decode. The complete table must fit within this ceiling and the remaining system and cgroup memory budgets. |
| `TINTERO_QWEN4_PLE_DIRECT` | Set to `1` to request direct reads of the mapped GGUF shard (default `0`). The startup log reports the selected reader. |
| `TINTERO_QWEN4_VRAM_RESERVE_MIB` | Extra GPU memory headroom left free when sizing the VRAM expert cache (default 640 MiB). |
| `TINTERO_QWEN4_ELASTIC` | Elastic CUDA VMM for KV caches and VRAM expert pools (auto on when VMM is supported and full KV exceeds 128 MiB; 0 disables, 1 forces on). |
| `TINTERO_QWEN4_KV` | KV cache format: `f16` (default, lossless), `q8` (symmetric per-32 Q8_0), `k8v4` (hybrid Q8_0 keys + asymmetric Q4_0 values, ~21% less KV VRAM and half value bandwidth), or `q4` (asymmetric per-32 Q4_0, 3.2x smaller than FP16 for 512K-1M context). `TINTERO_QWEN4_KV_Q8=1`, `TINTERO_QWEN4_KV_K8V4=1`, and `TINTERO_QWEN4_KV_Q4=1` also work. |
| `TINTERO_QWEN4_HIT_OVERLAP` | Overlap VRAM-resident decode expert compute with PCIe miss uploads (default 1; 0 disables). Bit-exact. |
| `TINTERO_QWEN4_CPU_MISS` | Experimental, off by default. Set to 1 to run missed decode and verify experts on the CPU when their weights are already in pinned RAM. Disk misses still use the GPU upload path. Requires x86-64 CUDA with AVX2, FMA and F16C, host preload, hit overlap, separate gate and up tensors, and Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S or IQ4_XS blocks. Disables doorbell and cache graphs and zero-copy slabs. CPU computation uses Q8_1 INT8 AVX2, so tokens can differ slightly. The exit summary prints `qwen4 host experts` when the CPU handled any misses. |
| `TINTERO_QWEN4_DOORBELL_GUARD` | Stall guard for the doorbell path (default on under Windows WDDM when the doorbell is forced on, off elsewhere; `1` forces it on, `0` off). A watch thread releases a decode round that makes no progress for `TINTERO_QWEN4_DOORBELL_STALL_MS` (default 3000), the engine repeats that round without the doorbell and rests the doorbell for 60 s. Three stalls within 10 minutes turn the doorbell off until the engine restarts. The guard also starts no doorbell round while free VRAM is under `TINTERO_QWEN4_DOORBELL_MIN_FREE_MIB` (default: three quarters of `TINTERO_QWEN4_VRAM_RESERVE_MIB`, at most 512; `0` turns the check off): the expert cache first gives rows back until 256 MiB more than that are free. Each stall writes a `Qwen4 doorbell stalled` line with the round's state to the engine log, and `/metrics` counts them in `doorbell_stalls`. |
| `TINTERO_QWEN4_DOORBELL_CPU` | Set to 1 to overlap host AVX2 INT8 expert evaluation with PCIe DMA uploads inside the doorbell CUDA graph (default 0). Keeps CUDA graphs active while splitting multi-miss layers across PCIe (`TINTERO_QWEN4_DOORBELL_PCIE_FRAC`, default `0.55`) and the CPU pool. Supports Q4_K, Q5_K, Q6_K, IQ3_XXS, IQ3_S and IQ4_XS experts in pinned RAM. |
| `TINTERO_QWEN4_CPU_MISS_PROMOTE` | Upload a CPU-eligible expert into VRAM after this many recent sightings (default 24, 0 disables promotion). `TINTERO_QWEN4_CPU_MISS_PROMOTE_MAX` caps promotions per layer call (default 1). |
| `TINTERO_QWEN4_CPU_MISS_THREADS` | Host threads for `TINTERO_QWEN4_CPU_MISS` (defaults to the hardware thread count, capped at 16). Workers spin for up to 2 ms after each call. |
| `TINTERO_QWEN4_CPU_MISS_CHECK` | Set to 1 to recompute each routed slot on the CPU and report differences from the rows used by the GPU. This diagnostic can read missing weights from disk. Disable it for timing runs. |
| `TINTERO_QWEN4_CACHE_GRAPH` | Run decode and MTP verify steps as CUDA graphs while the expert cache is in use (default 1; 0 disables). A graph step that routes to an expert outside VRAM is discarded and repeated on the normal path, so the tokens do not change. Graphs start after 16 steps in a row without a miss (`TINTERO_QWEN4_CACHE_GRAPH_AFTER`). |
| `TINTERO_QWEN4_NO_GRAPH=1` | Never run decode as a CUDA graph. |
| `TINTERO_QWEN4_DUAL_GATE` | Set to 1 to share FP32 activation loads between separate Q4_K or Q5_K routed gate and up projections in the expert-cache decode path. Default 0. |
| `TINTERO_QWEN4_VERIFY_DECODE_MATH` | Exact MTP verification is on by default, with single-token arithmetic for dense projections, routed experts and split-KV attention with up to seven draft tokens per block. In concurrent MTP, exact verification runs per slot. `0` opts in to fast MTP for up to two requested slots, which can emit different tokens than serial target decode. On gfx1201, [`TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1`](FOUR_SESSIONS.md) also selects fast arithmetic for two to four slots unless this is `1`. `1` also enables the existing exact single-request DFlash2 path; DFlash2 otherwise keeps its existing default. Leaves prefill and the draft head unchanged. |
| `TINTERO_QWEN4_AMPERE_PREFILL` | CUDA SM80 to SM88. Use the [prefill paths written for SM89](#sm89-windowed-prefill) (default 1). `0` restores the previous ones. |
| `TINTERO_QWEN4_MTP_STEPS` | Maximum chained MTP draft tokens proposed per verify step, from 1 to 7 (default 3). The first proposal is always verified. Confidence is normalized over the rescored shortlist with the draft proxy, or over the full vocabulary without it. Chaining stops early when the top-1 draft probability drops below `TINTERO_QWEN4_MTP_MIN_P` (default 0.55; 0 disables gating). |
| `TINTERO_QWEN4_MTP_COND_GRAPH` | Use a CUDA conditional WHILE graph to chain MTP drafts when eligible (CUDA 12.4+). Defaults to off on Windows WDDM because [decode can crash on the first request](https://github.com/GodGMN/tintero/issues/245), on elsewhere. Set `0` to run the loop on the host while keeping MTP and per-step CUDA graphs available. Set `1` to opt in on WDDM for testing. |
| `TINTERO_QWEN4_SUFFIX_FIRST` | Search for a direct continuation before chaining MTP (default 0). Requires suffix drafting, a prompt of at least `TINTERO_QWEN4_SUFFIX_MIN_PROMPT` tokens (default 256) and a match of at least `TINTERO_QWEN4_SUFFIX_MIN_DIRECT` tokens (default 7, below 4 disables direct matches). The proposal budget is the larger of MTP steps and 1 + suffix max extra, capped at 7. |
| `TINTERO_QWEN4_SUFFIX_STATE_ONLY` | For direct suffix drafts, advance the resident MTP block's KV cache and pooled index and skip its unused prediction. Applies only to a single request with fast verification (`TINTERO_QWEN4_VERIFY_DECODE_MATH=0`) on SM 8.9 with width 2048. The coding preset sets it, but it has no effect there under the default exact verification. Set to 0 for the full MTP step. |
| `TINTERO_QWEN4_SUFFIX_MAX_EXTRA` | Extra n-gram suffix draft tokens added after a single MTP proposal on long prompts (`TINTERO_QWEN4_SUFFIX_DRAFT=1`), from 1 to 6 (default 2). Single-request fast MTP on SM 8.9 with suffix snapshots supports up to 14 extra tokens. |
| `TINTERO_QWEN4_DRAFT_VOCAB_FILE` | Optional [fixed table of MTP token IDs](../../data/qwen4-draft/README.md) for a compact draft proxy. Takes precedence over the numeric draft limit. Omit both for the full vocabulary. |
| `TINTERO_QWEN4_DRAFT_FIFO` | Extra rows for distinct prompt and emitted IDs outside that table (0–8192 per request, default 0). |
| `TINTERO_QWEN4_DRAFT_VOCAB` | Experimental MTP search limit. Requires the draft proxy. Set above the shortlist size and below the vocabulary size. Default 0 searches the full vocabulary. |
| `TINTERO_QWEN4_DRAFT_PROXY` | 1-bit shortlist + exact rescore proxy for the MTP draft LM head (default 1, lossless on output; 0 disables). `TINTERO_QWEN4_DRAFT_PROXY_K` sets shortlist size (default 2048). |
| `TINTERO_QWEN4_DRAFT_VOCAB_FILE` | Optional [fixed table of MTP token IDs](../../data/qwen4-draft/README.md) for a compact draft proxy. Omit for the full vocabulary. |
| `TINTERO_QWEN4_DRAFT_FIFO` | Extra rows for distinct prompt and emitted IDs outside that table (0–8192 per request, default 0). |
| `TINTERO_QWEN4_HEAD_PROXY=1` | Opt-in 2-bit/1-bit shortlist + exact rescore proxy for target decode top-20 (default off). Configured with `TINTERO_QWEN4_HEAD_PROXY_BITS` (default 2) and `TINTERO_QWEN4_HEAD_PROXY_K` (default 4096). |
| `TINTERO_QWEN4_COLD_MIN` | Opt-in cold-expert pruning during decode (default 0, off): keeps all VRAM hits and top cold misses up to at least `COLD_MIN` experts per token with L2-RMS weight renormalization. Optional bounds: `TINTERO_QWEN4_COLD_CAP`, `TINTERO_QWEN4_COLD_MASS`, `TINTERO_QWEN4_COLD_FIRST_LAYER` (default 2), `TINTERO_QWEN4_COLD_LAST_PAD` (default 2). |
| `TINTERO_QWEN4_PREFIX=1` | Keep checkpoints of each cached slot’s last prompt (at prompt end and the last chunk boundary) to skip re-reading shared prefixes across turns. A prompt with pictures continues from a checkpoint while its token IDs, image rows and rotary coordinates match the saved prompt. |
| `TINTERO_QWEN4_PREFIX_TRIM=1` | When replacing a cached prompt, reclaim unused elastic KV pages for experts. Single request only, without live LoRA. Enabled by the IQ3_XXS preset, otherwise off. |
| `TINTERO_QWEN4_APPEND_END` | Experimental, default 0. In single-request text serving, use fixed tiles for the incomplete final chunk on both cold and cached requests. Requires a chunk of at least 64 divisible by four. Excludes live LoRA, DFlash, system prefix caching and prefix fork. See below. |
| `TINTERO_QWEN4_PREFIX_SPREAD=1` | With at least three host windows, cover the last two boundaries and spread the rest. Count the latest boundary only once if the GPU already holds it. Default off. |
| `TINTERO_QWEN4_PREFIX_WINDOWS=N` | Unset keeps the previous chunk checkpoint when it advances unless prefix fork is enabled. Set 0 to disable or 1–16 to keep that many prefill windows instead. Single text request only, without live LoRA or DFlash2. |
| `TINTERO_QWEN4_PREFIX_BRANCH=1` | Use a spare prefix window for the shared chunk before an edit. Requires host windows. Default off. |
| `TINTERO_QWEN4_PREFIX_FORK=1` | With prefix caching enabled, save the last complete chunk shared by two prompts when their endings differ. Use this for repeated edits or questions about the same document. The first edit may still require a full read. Appending to an edited prompt can replay more of the tail. Default off. |
| `TINTERO_QWEN4_TOP20=0` | Disable exact GPU top-20 logit reduction during decode (default on when `top_k <= 20` and no penalties are set). |
| `TINTERO_QWEN4_DFLASH_ADAPTIVE=1` | Experimental greedy DFlash2. Verify at least one proposal, then stop before the product of selector probabilities falls below `TINTERO_QWEN4_DFLASH_MIN_P` (default 0.35 in this mode). The selector normalizes over its shortlist. DeepSpec takes precedence. |
| `TINTERO_QWEN4_IQ3_DOWN_Q8=1` | Experimental CUDA IQ3_XXS and IQ3_S expert down projection for 512 to 2048 channels and grouped windows of up to eight tokens. Shares Q8_1 activations across rows. Requires the default CUDA IQ down path (`TINTERO_QWEN4_IQ_DOWN_Q8=1`). Uses the same quantized inputs as that path. |
| `TINTERO_QWEN4_Q5_FIXED=1` | Experimental CUDA Q5_K GEMV specialization for input widths 2048 and 4096 during generation. |
| `TINTERO_QWEN4_Q5_DECODE_Q8=1` | Experimental CUDA serial decode without a drafter. Reuse Q8_1 hidden activations for large Q5_K projections of width 2048 on SM80+. Can change output tokens. |
| `TINTERO_QWEN4_SIDE_GATE=1` | Experimental CUDA single-token decode. Run the gate rows of a merged Q5_K recurrent projection alongside QKV when the beta/alpha stream is active. Disabled by `TINTERO_QWEN4_Q5_DECODE_Q8=1`. |
| `TINTERO_QWEN4_SIDE_ROUTE=1` | Experimental CUDA resident experts. Run top-8 routing over 256 experts in parallel with the shared expert for up to eight rows. |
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

### Deterministic tail checkpoints

With `TINTERO_QWEN4_APPEND_END=1`, full chunks use the configured prefill
window. An incomplete final chunk uses tiles of `min(128, chunk / 4)`
tokens followed by the remaining rows. For example, with 1024-token chunks,
extending 1600 tokens to 1601 restores 1536 and reads 65. At 2048 tokens
the engine replays the last chunk from 1024 to match a full cold chunk.
The tile checkpoint is separate from the aligned edit checkpoint and can
use one additional recurrent state in host memory even with PREFIX_WINDOWS=0.

This setting changes the prefill schedule even with prefix caching disabled.
Compare cold and warm runs with the same setting. Switching the option on
can change output relative to the stock schedule and can increase initial
prefill time. Use `tools/qwen4_gpu_parity.py ENGINE --append-end` to check
logits and generated IDs against cold prefill, or `--append-model MODEL`
for a real GGUF.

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

On CUDA, Qwen4 35B-A3B uses smaller prefill buffers when less than 6,400 MiB is free at engine initialization. The defaults become 256 tokens per chunk and 1,024 per window. This can slow down long prompts while preserving the configured context length. From 4,800 to 6,399 MiB free, the engine reserves 832 MiB. Below that range it keeps the usual 640 MiB to leave room for one layer of experts. Explicit environment settings take precedence.

When that reserve does not leave room for the dense weights, one layer of experts and the scratch a long prompt borrows from the expert cache, the engine lowers it and logs the result as `Qwen4 low VRAM`. It first drops to 256 tokens per chunk and 1,024 per window, even if `TINTERO_QWEN4_PREFILL_CHUNK` or `TINTERO_QWEN4_PREFILL_WINDOW` ask for more. If that is still too much it also cuts the headroom to 256 MiB, except on Windows WDDM or when `TINTERO_QWEN4_VRAM_RESERVE_MIB` is set, and warns that a long prompt may run out of GPU memory. On a Tesla T4 with the IQ3_XXS preset and the rest of the card held by another process, the engine kept the configured buffers from about 4.5 GiB free, switched to the small ones below that, and loaded with the warning between 3.3 and 3.8 GiB. With less than about 3.3 GiB free it stops with the free memory it found, what it needed by part and which settings lower the need. Whenever experts go to the cache, the `Qwen4 VRAM budget` line on stderr shows the free memory at load, the reserve and the cache size.

If a startup or prompt setup allocation fails, the engine can reclaim elastic expert memory and retry once. The cache keeps its minimum capacity. A request can still fail if the remaining buffers exceed available VRAM.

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

On x86-64 CUDA with AVX2, FMA and F16C, run `python3 tools/qwen4_gpu_parity.py build/tintero --cpu-miss` to check short prompt profiling and expert routing with full, partial and unpopulated host pools.

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.

## Still images

The opt-in [vision preset](native-q4-k-m-vision.json) runs the Qwen4 language model on CUDA and the image encoder on CPU. It accepts still images through OpenAI chat completions, including streaming. With `TINTERO_QWEN4_PREFIX=1`, a conversation that keeps sending the same pictures reads only its new tokens each turn. The server caches each picture's embeddings by its hash, and the engine compares the embedding rows and grid coordinates of every picture in the shared part of the prompt. A different picture reads on from the last checkpoint before it. When a model includes embedded MTP or an MTP `--draft`, speculative drafting stays active on both text-only and still-image turns (DFlash2 drafters decode directly on turns containing images). Video and the CPU reference language model remain unsupported in this profile.

The CUDA packages include the preset and the helper sources in `tools/vision/`. The Windows archive also ships the helper itself as `build-vision\bin\tintero-vision.exe`, so on Windows you only [download the projector](#images-on-windows). On Linux, build the helper separately and download the projector.

### Images on Linux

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

### Images on Windows

The Windows archive includes `build-vision\bin\tintero-vision.exe`, built from the same llama.cpp revision for the CPU (AVX2), so nothing needs compiling. Download the projector into the extracted folder and start the vision preset:

```powershell
New-Item -ItemType Directory -Force models\qwen4 | Out-Null
Invoke-WebRequest https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/mmproj-F16.gguf -OutFile models\qwen4\mmproj-F16.gguf
if ((Get-FileHash models\qwen4\mmproj-F16.gguf -Algorithm SHA256).Hash -ne '3805de49141d2695d7d399ec67766b9f9d9b5f7b00050c1f3e78b3793be77ac6') { throw 'mmproj-F16.gguf checksum mismatch' }
.\START-TINTERO.bat --config docs\qwen4\native-q4-k-m-vision.json --model "C:\Models\Qwen4-35B-A3B-Q4_K_M.gguf" --port 8085
```

The preset's paths are relative to the extracted folder. To keep the projector elsewhere, copy the preset and set `vision.mmproj` to a full path, written with forward slashes or doubled backslashes in JSON (`"C:/Models/mmproj-F16.gguf"`). The bundled encoder runs on the CPU only, so `"gpu": true` has no effect with it; each new picture takes several seconds, and a picture the conversation already sent is reused from the cache. For a GPU encoder, build `tools/vision` yourself with `-DSTRATA_VISION_CUDA=ON` and point `vision.exe` at that build.

### Check the server

Before enabling attachments in a client, check that `/health` reports `ready: true`, `images: true` and `videos: false`, and that `/v1/models` lists `["text","image"]` under `architecture.input_modalities`. In Pi's `~/.pi/agent/models.json`, set `"input": ["text", "image"]` on the provider's `qwen4` model. Start a new Pi process and send a screenshot with `@picture.png`.

Each merged visual patch replaces one image-pad embedding in all four residual streams. The pad ID remains in the PLE n-gram history. With a grid of width W and height H, rotary positions at offset P are (P, P+y, P+x). The next text token starts at P+max(W,H). KV slots, recurrent state and causal masks continue to use physical token order. The projector produces one 2,048-float row per patch and has no DeepStack outputs. [Model configuration](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/config.json)
