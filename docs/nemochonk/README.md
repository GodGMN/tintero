# NemoChonk Nano on CUDA

[L4 checks and benchmark results](RESULTS.md)

Experimental text support for Mistral 5 Nano 95B-A7B. Build from this checkout. Both presets load the tokenizer from the GGUF and use the same Mistral v15 conversation format, including tool calls on IQ2_XXS. The presets select low reasoning effort, greedy decoding, 512-token prefill chunks and a 4,096-token context.

| Preset | GGUF | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [DMix](dmix.json) | [Me-Daniel, DMix-Q2_K](https://huggingface.co/Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/dfe5881b8782dc3def8bcf25883be0b5891286f0/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf) | 30,691,576,064 | `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0` |
| [IQ2_XXS](iq2-xxs.json) | [AtomicChat, IQ2_XXS](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/resolve/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf) | 28,946,523,744 | `732e39afe86a93aadc70bb652716581f37943d619f45cb8ce36b851aeb47bd2d` |

Start with DMix. IQ2_XXS saves about 1.63 GiB on disk and reduces the size of the routed experts when other applications need RAM. Put one GGUF in `models/` or supply its path with `--model`.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero nemochonk_cache_test nemochonk_cuda_test
ctest --test-dir build -R nemochonk --output-on-failure
python3 serve/server.py --engine tintero --config docs/nemochonk/dmix.json --model "$GGUF"
```

With the server running, use `python3 tools/nemochonk/smoke.py` to check chat, tool calls and results, streamed output, Responses, Messages and a complete Python answer. It checks generated text without executing it.

## Memory and features

- A single GPU stores dense projections, recurrent state, a prompt checkpoint, KV and index keys, and an LRU cache of paired expert projections per routed layer. A shared buffer holds experts that overflow the cache. If a batch needs more distinct experts than fit in both, the engine processes the routed projections in smaller groups of whole tokens. Each token still uses all ten of its selected experts. Expert selection can overlap attention and the shared FFN.
- On CUDA, set `TINTERO_NANO_HOST_OUTPUT=1` to put the output projection in pinned host RAM. This saves 630 MiB of VRAM with the DMix Q2_K file. The GPU reads the projection over PCIe for each prediction, which can slow generation. The default keeps it in VRAM. To offload more, set `TINTERO_NANO_HOST_MIB` to a minimum number of MiB. This overrides `TINTERO_NANO_HOST_OUTPUT` and rounds up to whole matrices, starting with the output projection. Pinned memory is additional to the expert budget in `--ram-gb`.
- The model file is mapped read-only. Experts enter VRAM on demand. The OS caches file pages in RAM and reads evicted pages from storage. Use a local SSD. On Linux the disk figure in `DONE` is the change in the process's physical read counter during the request, including embeddings. Other platforms currently report zero.
- Set `--vram-gb`, `--cache-gb` or `--ram-gb` in the preset's `args`. These respectively cap engine allocations on the GPU, persistent GPU expert slots, and the model's target working set of mapped expert pairs. The RAM setting excludes the file header, embeddings, staging buffers, page boundaries and unrelated OS cache. Without a RAM limit the OS manages eviction. Reserve memory for the driver, desktop and other applications.
- `--chunk` sets the prefill batch (up to 512). Increasing it uses more workspace. Context length also consumes memory. The GGUF's training context is not a guarantee of available memory or tested accuracy.
- One active conversation, streaming, STOP, [prompt reuse](#prompt-cache) across turns and conversations, seeded sampling, penalties, logit bias, thinking budgets and tool calls. The model accepts low, high or max effort. A client asking to disable reasoning selects low effort. The server separates any generated reasoning. No vision, multi-GPU, simultaneous slots, adapters or draft model support.
- Suffix speculation is off by default. Set `TINTERO_NEMOCHONK_SPEC=1` to draft tokens that repeat text already in the conversation. It can change answers, including greedy ones, because a verification window and a single-token step can compute the same expert on different hardware (GPU or CPU). On an L4 with the default settings, 11 of 15 greedy answers differed from the run without speculation, while decoding rose from 30.5 to 36.9 tokens/s. With all experts computed on the GPU, all 32 test requests gave the same tokens with speculation on and off. Leave it off when answers must repeat. [Speculation settings](../SETTINGS.md#speculation-pacing-and-nemochonk-suffix-drafts).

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

Run the two commands sequentially on an otherwise idle machine with identical free GPU memory and RAM. Use llama.cpp b13468. Both evaluate the same token IDs, use one sequence, greedy decoding and a fresh prompt for each case. The first request warms the engine. JSONL includes time in milliseconds to evaluate the prompt, generation time, wall time and complete token sequences. A different continuation can change both token count and expert traffic.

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
