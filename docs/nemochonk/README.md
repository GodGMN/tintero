# NemoChonk Nano on CUDA and HIP

[L4 checks and benchmark results](RESULTS.md)

Experimental text and still-image support for Mistral 5 Nano 95B-A7B. Build from this checkout. The presets load the tokenizer from the GGUF and use the same Mistral v15 conversation format, including tool calls on IQ2_XXS. They select low reasoning effort, greedy decoding and 512-token prefill chunks. The standard context is 4,096 tokens.

| Preset | GGUF | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [DMix](dmix.json) | [Me-Daniel, DMix-Q2_K](https://huggingface.co/Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/dfe5881b8782dc3def8bcf25883be0b5891286f0/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf) | 30,691,576,064 | `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0` |
| [IQ2_XXS](iq2-xxs.json) | [AtomicChat, IQ2_XXS](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/resolve/main/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf) | 28,946,523,744 | `732e39afe86a93aadc70bb652716581f37943d619f45cb8ce36b851aeb47bd2d` |

Start with DMix. IQ2_XXS saves about 1.63 GiB on disk and reduces the size of the routed experts when other applications need RAM. Put one GGUF in `models/` or supply its path with `--model`.

### Still images

Build the CUDA engine as below. The [DMix vision preset](dmix-vision.json) runs Pixtral on the CPU to leave GPU memory for Nano. Tintero uses the same native decoder for text and images. The separate `tintero-vision` executable loads the vocabulary and the projector. Use a llama.cpp revision that recognizes the NemoChonk GGUF.

```sh
git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /tmp/nano-llama
git -C /tmp/nano-llama checkout e87e6459b5c1c7cb0e4262b47b70b84c98eb032c
cmake -S tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_DIR=/tmp/nano-llama
cmake --build build-vision --target tintero-vision
hf download Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF mmproj-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --local-dir models
python3 -m serve.server --engine tintero --config docs/nemochonk/dmix-vision.json --model "$GGUF"
```

The Q8_0 projector SHA-256 is `8684b6ce25ab0206fb4fdcf61d491ad9ae9d685c5f0282b580aee67778061345`. For experimental HIP, build the HIP engine below and use [the HIP vision preset](dmix-hip-vision.json) with MTP off. HIP image inference awaits hardware validation.

Send one or more OpenAI `image_url` parts in user messages. Each projected patch and row break consumes one context position, followed by one `[IMG_END]`. The server can reuse image projections. Image requests reread the conversation because identical image token counts can represent different pictures. Text requests retain the existing prefix cache. Videos are unsupported.

Run `python3 tools/nemochonk/smoke_vision.py` with Pillow and DejaVu Sans installed. It generates two code cards and a mock orders screen, checks a follow-up question and image order, then asks a text-only question. Run `python3 tools/nemochonk/smoke.py` for tool calls and streaming.

### Radeon 8060S (HIP)

See the [Strix Halo coding profile](STRIX_HALO.md) for a single active sequence with
1,048,576 positions, an optional same-device MTP worker and reproducible comparisons.
Choose the [DMix preset](dmix-hip-1m.json) or the [GSQ-RCO IQ2_XXS preset](gsq-hip-1m.json).
The GSQ preset requires the [ISTA-DASLab weights](STRIX_HALO.md#gsq-rco-on-hip).

### Radeon AI PRO R9700 (HIP)

Use ROCm with hipBLAS and select the dedicated GPU before running the tests or the server. On a multi-GPU host, set `ROCR_VISIBLE_DEVICES` to the R9700 UUID from `rocminfo`. Set `GGUF` to the DMix-Q2_K file above.

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201 -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_BUILD_TESTS=ON
cmake --build build-hip --target tintero nemochonk_cache_test nemochonk_overlap_test nemochonk_sparse_w2_test \
  nemochonk_mxfp4_test nemochonk_doorbell_test nemochonk_hip_test
ctest --test-dir build-hip -R nemochonk --output-on-failure
python3 -m serve.server --engine tintero --config docs/nemochonk/dmix-hip.json --model "$GGUF"
```

The HIP build uses the same Wave32 reductions and packed signed dot products through Tintero's HIP compatibility headers. For the benchmark below add `--exe build-hip/tintero` to the Tintero command.

#### R9700 validation

[Kernel profile, control timings and optimization priorities](R9700_PROFILE.md)

An optional [MTP worker on Intel Arc Pro B50](B50_MTP.md) can propose one, two or three tokens for the R9700 to verify in a single pass. It requires separate head weights and a Linux SYCL build. The standard presets keep drafting off. Enabling MTP automatically overlaps [prefill transfers and KV updates](B50_MTP.md#asynchronous-prefill) with later HIP chunks. During decode, [`NEMO_MTP_POLICY=auto`](B50_MTP.md#acceptance-based-drafting) pauses and retries drafting based on acceptance. Independently, `NEMO_MTP_OVERLAP=auto` reduces lookahead work and `NEMO_MTP_OVERLAP=1` overlaps every eligible window. See the [two-row verification measurements](B50_MTP.md#two-row-verification-on-gfx1201).

For long prompts on a dedicated R9700, use [dmix-hip-325k.json](dmix-hip-325k.json) in the server command above. It sets **332,800 total positions** including the chat template, prompt, reasoning and answer. For example, reserve 4,096 positions for generation by keeping the formatted input within 328,704 tokens. The standard preset remains at 4,096.

The [long-context test](R9700_PROFILE.md#long-context-memory-and-verification) used nearly all device memory. Check for `experts/layer=512` and `mode=resident` at startup. Other GPU users, driver versions and different weights can reduce the usable context. Lower `--max-context` if experts spill into on-demand mode.

On gfx1201 the [batched expert router](R9700_PROFILE.md#batched-expert-routing) computes scores for multiple tokens and experts together starting at eight tokens per chunk. It preserves the FP32 accumulation order and uses the existing workspace.

Single-token [Q6_K output projections](R9700_PROFILE.md#q6_k-residual-writes-and-expert-normalization) on gfx1201 update the three residual streams directly. For routed layers, the kernel that combines the ten experts keeps three sums per thread in registers through RMS normalization and quantizes the result for the latent expansion.

For single-token decode on gfx1201, the [combined Q6_K and Q8_0 projection](R9700_PROFILE.md#combined-q6_k-and-q8_0-decode) quantizes the attention input during the normalized stream read. Sparse attention adds the index query to the same launch using its own layer-normalized input and scales. This path uses the existing workspace and runs automatically for compatible weights.

With a Q6_K vocabulary matrix on gfx1201, [greedy decode](R9700_PROFILE.md#q6_k-vocabulary-projection-and-greedy-selection) selects the next token on the GPU at zero temperature with no active penalties or logit bias. Each step transfers an eight-byte result to the host. The first token still uses the saved prompt logits, so a later request can reuse the prefix with different sampling settings.

During [single-token decode](R9700_PROFILE.md#expert-routing-during-decode), resident gfx1201 layers with Q6_K shared FFN and latent compression weights run the FP32 router alongside the shared FFN. They select ten experts and resolve their addresses on the GPU. On-demand layers start routing before attention so that they can overlap expert transfers with computation.

For a single token on gfx1201, [IQ2 and IQ3 expert projections](R9700_PROFILE.md#iq2-and-iq3-expert-projections-in-decode) compute four rows per wave in both directions. They use the existing expert pointers and quantized activations in both resident and on-demand modes.

With all experts resident on gfx1201, [grouped MoE prefill](R9700_PROFILE.md#grouped-moe-prefill) starts automatically at 32 tokens per chunk. Chunks of 2 to 31 tokens and multi-token chunks with on-demand expert caches use the original expert projections.

When both expert matrices use IQ2_XXS, IQ2_XS or IQ3_XXS, the [adaptive scheduler](R9700_PROFILE.md#adaptive-iq2-and-iq3-expert-tiles) handles groups of up to four routes with direct dot products and groups of five to sixteen with INT8 WMMA. Each expert can use both paths in the same chunk.

Dense [Q6_K prefill with WMMA](R9700_PROFILE.md#q6_k-prefill-with-wmma) activates automatically on gfx1201 for eligible chunks of at least eight tokens. It uses the existing quantization workspace and preserves the accumulation order of the four-element dots. At 384 tokens or more, [weight packing](R9700_PROFILE.md#packing-q6_k-weights-for-long-prefill) shares unpacked weights across token tiles when the matrix fits in the existing expert workspace. The packed kernel [groups token tiles](R9700_PROFILE.md#q6_k-reuse-across-wmma-blocks) to reduce the activation working set.

With all experts resident on gfx1201 or gfx1151, the engine automatically reuses [HIP graphs](R9700_PROFILE.md#hip-graphs-through-250-ki-positions) for single-token steps and verification with 32 through 1,048,576 visible positions. The first step in each range includes graph creation. Windows crossing the dense-to-sparse boundary use direct launches. Set `NEMO_HIP_GRAPHS=0` before starting the process to run the same fused kernels with direct launches throughout.

Single-token [Q6_K decode](R9700_PROFILE.md#grouping-projections-for-q6_k-decode) on gfx1201 groups the auxiliary Q8_0 projections with Q/K/V and pairs the shared FFN input projection with latent compression. The recurrent and expert outputs feed Q6_K directly from fused normalization and quantization. These paths work with direct launches and HIP graphs.

For single-token [sparse attention](R9700_PROFILE.md#sparse-index-scoring-and-selection-in-decode) on gfx1201, eight lanes share each index key above 16,384 visible positions. From 32,769 through 1,048,576 positions the engine also distributes exact top-2,048 selection across GPU blocks, reusing existing VRAM.

Tested on 2026-12-19 with ROCm 10.0, HIP 7.15, a 32 GB R9700, Ryzen 9 9900X, 32 GB DDR5 and local NVMe. The DMix-Q2_K SHA-256 matched the table above. At 4,096 context and 512-token chunks the engine allocated 25,008 MiB of expert cache for 512 experts per routed layer. The engine preloads all 14,336 expert pairs before reporting READY when they fit.

```sh
NEMO_GGUF="$GGUF" python3 -m unittest serve.test_nemochonk
python3 tools/nemochonk/bench.py tintero "$GGUF" --exe build-hip/tintero --chunk 512 --rounds 2 > hip.jsonl
python3 tools/nemochonk/summarize.py hip.jsonl
```

Run the benchmark with the server stopped. Each round aggregates 988 prompt and 347 decoded tokens over four cases, excluding warm-up and the first generated token per answer from decode. Both rounds used the same process.

| Round | Prompt (tok/s) | Decode (tok/s) | Wall (s) |
| --- | ---: | ---: | ---: |
| First pass after short warm-up | 277.28 | 63.72 | 9.01 |
| Repeated prompts | 277.91 | 64.45 | 8.94 |

All nine generated sequences matched the earlier on-demand run at `f3f441b8` token for token. Expert uploads during inference were zero. A separate 16 GiB cache test selected 335 experts per layer and matched all four reference prefixes tested (48-token cap).

For a cold comparison on the same host we requested Linux page-cache eviction for this GGUF alone before each launch. Each column below is one run. The first request is the 12-token warm-up. The four requests include that warm-up, arithmetic, JSON and code. Times include process startup only where stated.

| Elapsed seconds | On demand (f3f441b8) | Resident |
| --- | ---: | ---: |
| Launch to READY | 6.26 | 15.91 |
| First request after READY | 6.57 | 0.27 |
| Launch through first request | 12.83 | 16.18 |
| Launch through four requests | 28.43 | 21.70 |

Arithmetic, JSON and record retrieval returned the expected answers. The benchmark capped the code case at 192 tokens. The separate HTTP smoke test finished it in 197 tokens and passed all eight checks, including tool calls and streaming. Both CTests and all five Python tests passed. These checks cover DMix-Q2_K on HIP and do not measure quality loss against full precision.

### NVIDIA (CUDA)

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero nemochonk_cache_test nemochonk_overlap_test nemochonk_sparse_w2_test \
  nemochonk_mxfp4_test nemochonk_doorbell_test nemochonk_cuda_test
ctest --test-dir build -R nemochonk --output-on-failure
python3 serve/server.py --engine tintero --config docs/nemochonk/dmix.json --model "$GGUF"
```

With the server running, use `python3 tools/nemochonk/smoke.py` to check chat, tool calls and results, streamed output, Responses, Messages and a complete Python answer. It checks generated text without executing it.

## Memory and features

- On HIP, a single GPU stores dense projections, recurrent state, a prompt checkpoint, KV and index keys. When all 512 experts per routed layer fit within the available VRAM and configured limits, startup reports `mode=resident`. The GPU resolves expert addresses directly, skipping CPU routing transfers and LRU updates. HIP stages weights through a reusable 64 MiB pinned buffer, reading full blocks in four parallel 16 MiB stripes.
- With less space, `mode=on-demand` retains an LRU cache of paired expert projections per layer and a shared overflow area. A smaller `--cache-gb` can select this path for shorter startup at the cost of transfers during inference.
- On CUDA, a single GPU stores dense projections, recurrent state, a prompt checkpoint, KV and index keys, and an LRU cache of paired expert projections per routed layer. A shared buffer holds experts that overflow the cache. If a batch needs more distinct experts than fit in both, the engine processes the routed projections in smaller groups of whole tokens. Each token still uses all ten of its selected experts. Expert selection can overlap attention and the shared FFN.
- On CUDA, set `TINTERO_NANO_HOST_OUTPUT=1` to put the output projection in pinned host RAM. This saves 630 MiB of VRAM with the DMix Q2_K file. The GPU reads the projection over PCIe for each prediction, which can slow generation. The default keeps it in VRAM. To offload more, set `TINTERO_NANO_HOST_MIB` to a minimum number of MiB. This overrides `TINTERO_NANO_HOST_OUTPUT` and rounds up to whole matrices, starting with the output projection. Pinned memory is additional to the expert budget in `--ram-gb`.
- The model file is mapped read-only. Input embeddings still come from the mapping in both modes. The OS caches file pages in RAM and reads evicted pages from storage. Use a local SSD. On Linux the disk figure in `DONE` is the change in the process's physical read counter during the request, including embeddings. Other platforms currently report zero.
- Set `--vram-gb`, `--cache-gb` or `--ram-gb` in the preset's `args`. These respectively cap engine allocations on the GPU, persistent GPU expert slots, and the model's target working set of mapped expert pairs. The RAM setting excludes the file header, embeddings, staging buffers, page boundaries and unrelated OS cache. Without a RAM limit the OS manages eviction. Reserve memory for the driver, desktop and other applications.
- `--chunk` sets the prefill batch (up to 512). Increasing it uses more workspace. Context length also consumes memory. The GGUF's training context is not a guarantee of available memory or tested accuracy.
- One active conversation, streaming, STOP, [prompt reuse](#prompt-cache) across turns and conversations, seeded sampling, penalties, logit bias, thinking budgets and tool calls. The model accepts low, high or max effort. A client asking to disable reasoning selects low effort. The server separates any generated reasoning. No target sharding, simultaneous slots or adapters.
- On CUDA, suffix speculation is off by default. Set `TINTERO_NEMOCHONK_SPEC=1` to draft tokens that repeat text already in the conversation. It can change answers, including greedy ones, because a verification window and a single-token step can compute the same expert on different hardware (GPU or CPU). On an L4 with the default settings, 11 of 15 greedy answers differed from the run without speculation, while decoding rose from 30.5 to 36.9 tokens/s. With all experts computed on the GPU, all 32 test requests gave the same tokens with speculation on and off. Leave it off when answers must repeat. [Speculation settings](../SETTINGS.md#speculation-pacing-and-nemochonk-suffix-drafts).

## Prompt cache

Nano has 32 recurrent layers and 8 attention layers. Attention rows can be cut at any token. The recurrent state cannot, so a prompt can only resume where the engine saved that state (30.2 MiB, as much as about 3,100 tokens of rows). The engine keeps states at a few positions and resumes from the longest match among:

1. The live conversation, including the answer it just generated, or the prompt it had read when a request was stopped.
2. The end of the last prompt, in VRAM.
3. Marks of the active conversation in host RAM: the end of the system prompt and tools, the start of the last user turn, the point where an earlier prompt diverged, and every 4,096 tokens. These positions round down to a whole prefill chunk. When a turn resumes from the live conversation or the last prompt, that exact position is marked too, so editing the turn reads only the turn.
4. Conversations displaced by another one, in host RAM. Blocks of rows with the same start are stored once, and only blocks the device lacks are copied back.
5. [Persistent text prefixes](../SETTINGS.md#persistent-text-prefixes) on disk, if enabled. They survive a restart.

When the budget fills up, the engine evicts the state that saves the fewest tokens per byte, adjusted for age and use. A conversation is copied to RAM only when another prompt is about to overwrite a substantial part of it, so a single growing conversation copies marks only. Marks use at most half of the budget.

| Variable | Default | Description |
| --- | --- | --- |
| `TINTERO_NANO_PREFIX_MIB` | `512` | Host RAM for marks and displaced conversations, allocated as needed. A conversation takes about 10 MiB per 1,024 tokens plus its states. This is additional to `--ram-gb`. `0` keeps only the state at the end of the last prompt, as before. |
| `TINTERO_NANO_PREFIX_TURN` | `1` (`0` without a RAM budget) | Resume after generated tokens. Decode and prefill can round differently, so set `0` to read answers again as prompt text. |

Each request logs `NemoChonk prefix: source=... reused=...`. The source is `none`, `live`, `prompt`, `mark`, `ram` or `disk`. A follow-up can only use `live` if it repeats the answer token for token. Reasoning that the client or the template leaves out ends the match at the previous prompt.

With the B50 MTP worker enabled, only the end of the last prompt is reused.

Host tests check the policy with a simulated device. The figures below come from the HIP port of the same cache, which has no suffix drafts. With drafts on, 35 shorter requests on this engine built for the same card were also bit-identical to a full read. On CUDA (RTX PRO 6000, IQ2_XXS) with every expert on the GPU, all 13 requests gave the same greedy tokens as a full read, including edits, a stopped prompt, RAM and disk restores and suffix drafts. Returning to a displaced conversation of about 3,200 tokens took 72 to 88 ms instead of about 2,900. When some experts run on the CPU, reused and full reads can round differently: 6 of 13 answers differed with this cache, and also with the previous engine.

Measured on 2026-12-22 on an R9700 with DMix-Q2_K, 32,768 context, 512-token chunks and the default 512 MiB. Median time to first token in ms, over two processes for this cache and one for the previous engine:

| Request | Prompt tokens (mean) | Previous | This cache |
| --- | ---: | ---: | ---: |
| Next turn, answer repeated in full | 6,008 | 472 | 359 |
| Next turn, reasoning left out | 6,058 | 422 | 428 |
| Last turn edited, long history | 7,605 | 6,078 | 380 |
| Turn after an answer, edited | 7,465 | 5,989 | 294 |
| New chat, same system prompt | 4,403 | 3,592 | 729 |
| Two conversations in turns | 8,535 | 6,890 | 291 |

Saving a mark takes about 10 ms. All 40 greedy answers per run matched the previous engine, and decode stayed at 97 tok/s. In a separate check, the first logits of 51 requests were bit-identical to a full read, including evictions with a 300 MiB budget, stopped prompts, RAM restores and a disk restore after a restart.

## Reproducing comparisons

Run the two commands sequentially on an otherwise idle machine with identical free GPU memory and RAM. Use llama.cpp b13468. Both evaluate the same token IDs, use one sequence, greedy decoding and a fresh prompt for each case. The first request warms the engine. The `ready_s` field is process launch to readiness in seconds, repeated on each row. JSONL includes time in milliseconds to evaluate the prompt, generation time, wall time and complete token sequences. A different continuation can change both token count and expert traffic.

```sh
NEMO_GGUF="$GGUF" python3 -m unittest serve.test_nemochonk
python3 tools/nemochonk/bench.py llama "$GGUF" --rounds 2 > llama.jsonl
python3 tools/nemochonk/bench.py tintero "$GGUF" --chunk 512 --rounds 2 > tintero.jsonl
python3 tools/nemochonk/summarize.py llama.jsonl tintero.jsonl
```

On a dedicated, single-GPU Linux VM with excess memory, prefix either command with
`python3 tools/nemochonk/limit.py --gpu-mib 10600 --ram-gib 32`. This helper uses psutil, holds GPU allocations and touches anonymous memory until the requested amount remains available. It changes memory pressure for the whole VM. The RAM target describes initial MemAvailable. Usage can change during the run. Keep other work off the machine.

To reproduce the lower-memory IQ2_XXS run, use `--gpu-mib 8848 --ram-gib 22` on the memory helper and append `--max-tokens 64` to both benchmark commands. Run llama.cpp first. The short cap measures throughput and can truncate answers.

For numerical checks, replay the reference continuations on both engines. Build the reference helper with headers and shared libraries from the same llama.cpp version. It places all routed experts on the CPU to make the comparison independent of the CUDA expert kernels. The speed comparison above lets llama.cpp fit layers to the GPU instead.

```sh
c++ -O3 -std=c++20 -DNEMO_REFERENCE tools/nemochonk/logits.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml -lggml-base -o build/nemo-reference
nvcc -O3 -std=c++20 -arch=native tools/nemochonk/logits.cpp src/nemochonk/engine.cu src/nemochonk/model.cpp -o build/nemo-logits
python3 - <<'PY' > cases.txt
import json
for row in map(json.loads, open("llama.jsonl")):
    if row["iteration"] == 0:
        print(len(row["ids"]), *row["ids"], *row["output"][:12])
PY
LLAMA_LIB="$LLAMA_LIB" build/nemo-reference "$GGUF" ref.f32 < cases.txt
build/nemo-logits "$GGUF" native.f32 < cases.txt
python3 tools/nemochonk/compare.py ref.f32 native.f32
```

Each row holds 262,144 FP32 logits (1 MiB). The comparison reports top-1 agreement, the fraction of native winners in the reference top five, KL divergence in nats and the reference log probability gap between the two winners.
