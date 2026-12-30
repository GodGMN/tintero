# Muse Glimmer 1.5 30B

This experimental engine runs greedy chat on one GPU with CUDA or HIP. It uses [Meta's INT4 GGUF and optional DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The two downloads total 17.57 GB. By default the model stays in VRAM. You can move part of the target weights to pinned host RAM. The draft, KV cache and working buffers still need VRAM.

The source build has its own target. The guided installer does not install Glimmer. Only the Meta Q4_K layout is supported. Mixed Q4_K_M weights, video and sampling are unsupported. Concurrent generation is experimental on POSIX systems.

## Build and run

Use Linux with a CUDA development toolkit, CMake 3.24 or newer, a C++20 compiler and a Python environment with the [server dependencies](../../docker/requirements.txt). The L4 uses compute capability 8.9. Run the following from the repository root.

```sh
python3 -m pip install -r docker/requirements.txt
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tintero-glimmer glimmer_kernels_test -j4
./build/glimmer_kernels_test

base=https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa
model=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
draft=dflash-$model
mkdir -p models
curl -fL --retry 3 "$base/$model" -o "models/$model"
curl -fL --retry 3 "$base/$draft" -o "models/$draft"
python3 tintero.py glimmer "models/$model" --prompt 'How much is 7 times 6?' --tokens 512
python3 tintero.py glimmer "models/$model" --serve --draft "models/$draft" --width 15
```

The server listens on loopback. Omit `--draft` to run the target alone. With DFlash-2, `--width` sets the number of proposed tokens per verification step (1 to 15, default 15). Set `--context` to change the 8,192-token limit, which includes the prompt and the answer. Set `--port` to change the listening port.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Name the capital of France."}],"temperature":0,"max_tokens":512,"stream":true}'
```

## Images

To accept images in OpenAI chat messages, build the optional CPU encoder against a llama.cpp checkout with Muse Glimmer support. The following example uses the model variables above and a checkout at `third_party/llama.cpp` (tested at `80d05b1e6341d6b2c40833417e9b9ce9ea82d3b7`).

```sh
cmake -S tools/vision -B build-vision -DCMAKE_BUILD_TYPE=Release
cmake --build build-vision --target tintero-vision -j4
projector=mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
curl -fL --retry 3 "$base/$projector" -o "models/$projector"
python3 tintero.py glimmer "models/$model" --serve --draft "models/$draft" \
  --mmproj "models/$projector" --vision-exe build-vision/bin/tintero-vision
```

The first `image_url` starts the encoder. It uses six CPU threads and requests up to 512 image tokens per picture. Image rows and their delimiters count toward the context. Prefix reuse identifies each picture by a digest of its embeddings, in GPU slots, RAM and disk alike. A different picture of the same size only shares the text before it. With `--parallel`, encoding waits for the running answers and then uses the server alone. Image prompts are read and answered next to other requests. Without `--mmproj` the server accepts text only.

## Function tools

`/v1/chat/completions` supports ordinary function tools with `tool_choice: "auto"` (default) or `"none"`.
The server returns at most one call per turn, with `finish_reason: "tool_calls"`, in both JSON and SSE.
It delivers the whole call at once, never partial arguments. The client runs the function and sends the original
assistant message followed by a `role: "tool"` message with the matching `tool_call_id`.

Use a GGUF with Meta's ATEM chat template (including the model pinned above). This is greedy, best-effort tool
selection, with no constrained decoding or full JSON Schema validation. Validate arguments in the client before
running the tool. Forced calls, strict schemas, namespaces, server-side MCP, and tool use in `/v1/responses` or
`/v1/messages` are not supported. Keep `temperature` at zero. Set `parallel_tool_calls: false` to express the
server's actual one-call limit. A malformed, unknown or truncated call is not returned as a callable event.

Run the CPU tests with `python3 -m unittest serve.test_glimmer`. To also use the pinned model's actual tokenizer
and template with the scripted engine, set `TINTERO_GLIMMER_GGUF_HEADER` to the GGUF or its first 32 MiB.

## Running on a 12 GB GPU

On a Linux RTX 4070 with 32 GiB of system RAM and about 9,600 MiB of free VRAM, use the same files and build as above.

```sh
TINTERO_GLIMMER_HOST_MIB=8448 python3 tintero.py glimmer "models/$model" \
  --serve --context 4096 --draft "models/$draft" --width 15
```

`TINTERO_GLIMMER_HOST_MIB` specifies the minimum amount of target weights to keep in mapped host memory, rounded up to a tensor boundary. Unset it or use 0 for fully resident weights. The GPU reads these weights over PCIe on each target pass. With the Meta file, this setting puts the input embedding and late layers in RAM. The output matrix stays in VRAM when it fits. If the remaining VRAM budget cannot hold that matrix, the engine maps the entire target in RAM, including the output matrix used by both models. The draft stays in VRAM. Check the actual split on stderr. Pinned memory cannot swap out. Leave RAM for the OS and VRAM for the desktop, context and runtime. For target-only generation on the same machine, omit `--draft` and use 6,656 MiB as a starting point.

On this RTX 4070 (PCIe 4.0 ×16, CUDA 13.5), 8,466 MiB of target weights were in RAM and 6,480 MiB were in VRAM. With DFlash width 15 the four code prompts at 96 tokens each reached 11.54 decode tokens/s in aggregate after warmup. A first version that also mapped the output matrix reached 10.65 tokens/s with 8,454 MiB in RAM. All 384 generated IDs matched. These are single runs. To reproduce the final configuration, use the command above with `--bench --tokens 96` in place of `--serve`.

## Resident prompt reuse

By default the server keeps one in-memory checkpoint of the most recent prompt. It compares token IDs after chat formatting. A repeat restores the checkpoint and the first prediction, then generates the rest of the answer normally. A continuation or edit reuses complete prefill blocks from the common prefix. The engine reprocesses a partial block so its attention shape matches a cold run. Generated tokens are not part of this checkpoint.

With FP16, global attention keeps its prefix in place. The engine saves the target and optional draft sliding-window rings before decoding can overwrite them. This costs about 83 MiB of extra VRAM without DFlash or 125 MiB with it, independent of prompt length. If the checkpoint allocation fails or an edit needs evicted history, the server runs a cold prefill. Cancelling during prefill preserves the completed blocks for a retry.

The checkpoint belongs to the engine process and is shared across its requests. Restarting clears it unless [disk persistence](#persistent-glimmer-prefixes) is enabled. Reuse is on by default in HIP and CUDA builds. It was verified on HIP (R9700) and on CUDA (L4, sm_89; see below). Set `TINTERO_GLIMMER_NO_REUSE=1` before starting the server to disable reuse, for example on a shared endpoint where matching-prefix timing could reveal information. One-shot prompts, logit dumps and the regular benchmarks keep their cold behavior.

The chat API reports `usage.prompt_tokens_details.cached_tokens` and `timings.cache_n`. The `timings.cache_tier` field identifies the source of the reused prefix (`gpu`, `ram`, `disk` or `none`). Start the native verification tool with the same model variables as above. It compares responses with cold controls and tests repeated prompts, extensions, edits, truncation and unrelated inputs.

```sh
python3 tools/glimmer_reuse.py "models/$model" --exe build/tintero-glimmer --draft "models/$draft"
```

Omit `--draft` to test target-only generation. To test cancellation, use `--cancel-after 1` with a prompt long enough to interrupt during prefill. For long prompts, `--quick` still checks the exact repeats but skips cold controls for the edited prompts. Times include token ID serialization and the engine pipe round trip up to the first token. They exclude tokenization and HTTP.

On the R9700 with DFlash width 15, global and local WMMA enabled and HIP graphs off, `--length 250000 --tokens 96 --quick` measured 468.86 s to the first token cold and 63.49 / 63.38 ms on two exact repeats. Both repeats matched the cold output. Appending 47 tokens reused 249,984 IDs and took 227.92 ms. The remaining 63 inputs include 16 replayed tokens from the previous partial block.

On an L4 (sm_89, 23034 MiB, driver 580.82.07, CUDA 13.0) with DFlash width 15, `--length 4231 --tokens 96` measured 11984.90 ms to the first token cold and 3.66 / 3.57 ms on two exact repeats. Both repeats, the append, edit, truncate and unrelated cases matched their cold controls token for token. Appending 47 tokens reused 4224 IDs and took 196.83 ms.

### Checkpoints in RAM and on disk

The resident checkpoint covers one prompt per GPU slot. Set `TINTERO_GLIMMER_ARCHIVE_MIB` to a host RAM budget in MiB to keep checkpoints of other prompts as well, and `TINTERO_PREFIX_PERSIST_DIR` to [keep them on disk](#persistent-glimmer-prefixes). Both are off by default, work separately or together, and require resident reuse.

The store follows the model's two kinds of attention. It splits each prompt into blocks of 128 tokens, one full prefill chunk, and links them in a tree.

| KV | Layers | Kept for | Size per block |
| --- | --- | --- | ---: |
| Global | 13 target layers | Every block, once, shared by all prompts that start with it | 1.625 MiB (0.91 MiB in Q8) |
| Local window | 39 target layers, 5 DFlash layers | The 16 blocks before a checkpoint | 4.875 MiB, 7.375 MiB with DFlash |
| Recent FP16 tail, Q8 only | 13 target layers | The 32 blocks before a checkpoint | 1.625 MiB |

Going back to a point in a prompt therefore costs at most 118 MiB with DFlash on top of global KV that is stored anyway. Nearby checkpoints share window blocks too. The engine takes checkpoints in three places.

- **At the end of each prompt**, at the last block boundary before its final token. This happens after the first token is sent.
- **Every `TINTERO_GLIMMER_CHECKPOINT_STEP` tokens** (default 16384, a multiple of 128, zero for none). An edit inside a long history resumes from the last one before it.
- **Where a prompt leaves a stored one**, if reading up to that point takes 1,024 tokens or more. The second agent with the same system prompt reads it again and leaves a checkpoint there. Later agents start from it.

The engine compares the resident checkpoint with the longest stored one and uses whichever covers more, preferring the GPU on a tie. A restored prompt continues at a block boundary, so its remaining chunks have the same shapes and positions as in a cold run. Global rows that the slot already holds are not copied again. Editing the conversation in a slot usually copies only the local windows.

When RAM runs out, the store gives up the checkpoint that saves the least reading time per byte it alone occupies, divided by its age in requests. Later positions count for more because global attention reads the whole history. Checkpoints inside a conversation go before the one its next turn needs. RAM also holds the prompts resident on the GPU, so budget for them. With FP16 and DFlash, allow 1.6 GiB per 120,000-token conversation plus 118 MiB per extra checkpoint. The budget covers KV data, excluding allocator overhead. A checkpoint that does not fit is skipped. The feature also takes 16 MiB of VRAM and 32 MiB of pinned RAM for transfers. It shares cache contents and timing across clients like resident reuse. Enable it only for trusted clients.

`TINTERO_GLIMMER_MAX_PREFILL` optionally caps the number of tokens the engine may actually read per request after reuse. Zero or unset leaves it unlimited within the context. A partial block that needs replay counts against this limit, as do previous answers added to the next prompt. The native server returns an error before prefill if the remaining input exceeds the limit, including on cache eviction. Context still covers the entire history and requested output.

### Parallel serving and interleaved prefill

On Linux, use `--serve --parallel 2` to admit two conversations. The default is one. The native setting is `TINTERO_GLIMMER_PARALLEL` (1 to 4). Each slot reserves its **own full context** and local rings on the GPU. All slots share the weights and scratch space. At 500,000 positions the global KV alone costs 6.20 GiB per slot in FP16 or 3.51 GiB with [selective Q8](#selective-q8-global-kv-on-the-r9700). Reduce the slot count or context if startup runs out of memory. Requests beyond the slot count wait in the HTTP FIFO.

```sh
TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1 TINTERO_GLIMMER_MAX_PREFILL=120000 \
  python3 tintero.py glimmer "models/$model" --exe build-hip/tintero-glimmer \
    --serve --draft "models/$draft" --context 500000 --parallel 2
```

The scheduler rotates through prompts one block at a time (128 tokens on the packed path, 16 on DP4A). When output is ready it allows up to four decode rounds between blocks. Each round recomputes the active set. On the packed path, one DFlash pass processes all active draft blocks, with a separate convolution boundary at every anchor. DP4A processes one draft block at a time. Both paths share the target projections and feed-forward work across ready conversations. Each conversation has its own attention, positions, tree, cancellation and stopping criteria. With DFlash the 16 verification rows are split evenly across the active set, including each anchor. This can change proposal counts and numerical rounding. Multi-slot execution bypasses HIP graph replay and does not support logit dumps.

The native protocol reports `READY ... stop multi=N`. Use a positive `rid=N` on each GEN or GENI (images) and `STOP N` to cancel only that request. The HTTP server handles these IDs. `timings.shared_rounds` counts target passes that also generated for another request. Per-request prompt and decode times include competing work. Use elapsed wall time to measure aggregate throughput. Equal-length prompts can both wait longer for their first token than the first request in a serial run.

### Persistent Glimmer prefixes

With `TINTERO_PREFIX_PERSIST_DIR` set, checkpoints also survive eviction from RAM and restarts. Use a separate private local directory for each running server. The files contain token IDs, image digests and model state in plaintext and remain after shutdown. `TINTERO_GLIMMER_HOST_MIB` moves weights without changing the saved state, so the same files stay valid when you change it.

```sh
mkdir -m 700 glimmer-prefixes
export TINTERO_PREFIX_PERSIST_DIR="$PWD/glimmer-prefixes"
export TINTERO_PREFIX_PERSIST_MIB=16384 TINTERO_PREFIX_PERSIST_STEP=16384
export TINTERO_GLIMMER_ARCHIVE_MIB=4096
```

Set these variables before starting the server. Each stored block is one file with a checksum, so conversations share files as they share RAM. A background thread writes them, and a checkpoint's own file goes last. Blocks waiting for the disk stay in host memory outside the RAM budget, up to 1 GiB or one checkpoint, until the next request. A checkpoint is written right away if it is at least `TINTERO_PREFIX_PERSIST_STEP` tokens past the previous one on disk (1,024 where prompts part). To limit wear, the end of a shorter turn is written only if it leaves RAM or the server stops, and only if it is the last of its conversation. A crash can lose those turns.

Restoring reads four blocks at a time and checks each one. A damaged or missing block discards the checkpoints that need it, and the engine tries an earlier one. A failed write turns off further writes and leaves the RAM tier working. When the budget is full, files from other builds or settings go first, then checkpoints in the same order as in RAM. Checkpoints unused for seven days are removed at startup. Archives written by earlier Glimmer builds (`tintero-archive-v1-*`) are neither read nor removed.

`tools/glimmer_checkpoints.py` measures the time to first token when returning to a prompt, sharing a system prompt, editing and restarting. It also runs against older builds.

```sh
python3 tools/glimmer_checkpoints.py "models/$model" --exe build-hip/tintero-glimmer --draft "models/$draft"
```

On the R9700 with DFlash width 15, both WMMA attention paths and 4 GiB of RAM budget, `--length 49152 --system 20480` with `TINTERO_GLIMMER_CHECKPOINT_STEP=16384` measured the following times to the first token. "Before" is `1631520c`, which kept whole-prompt snapshots.

| Case | Prompt tokens | Reused before | Reused now | Before (ms) | Now (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cold | 49,152 | 0 | 0 | 44,826 | 44,566 |
| Second agent, same system prompt | 49,152 | 0 | 16,384 | 45,214 | 31,006 |
| Back to the first conversation (RAM) | 49,152 | 49,152 | 49,024 | 175 | 179 |
| Third agent, same system prompt | 22,528 | 0 | 20,480 | 19,592 | 1,838 |
| Edit at 3/4 of the history | 49,152 | 0 | 32,768 | 45,267 | 16,255 |
| Restart, first conversation (disk) | 49,152 | 49,024 | 49,024 | 1,095 | 522 |
| Restart, second conversation (disk) | 49,152 | 49,024 | 49,024 | 802 | 253 |

Each case ran once, and the tool asked the kernel to drop the files from its page cache before the restart. Prompts that ran twice gave the same 16 tokens each time. Returning from RAM now reads the last 128 tokens again. With the tool's default 16,384-token prompts and a 4,096-token step this took 136 ms, against 84 ms before.

The following measurement predates the checkpoint tree. It used one whole-prompt snapshot per conversation in RAM and one file per conversation on disk.

On the R9700 with DFlash, `test_fall_back_through_all_three_tiers` used two 8,192-position slots, 350 MiB of RAM archive and 1,536 MiB of disk budget. The same 3,073-token prompt produced identical 32-token replies after eviction from each faster tier.

| Source | Reused tokens | Time to first token (ms) |
| --- | ---: | ---: |
| Cold | 0 | 2,465.07 |
| GPU | 3,073 | 0.87 |
| RAM | 3,073 | 39.02 |
| Disk archive | 3,072 | 141.61 |

These are single observations including engine pipe overhead and any outgoing snapshot work. The OS page cache could still hold file data. A separate restart test extended one file from 3,072 to 4,096 cached positions and restored it with a one-token prefill cap.

### Agent workload benchmark

`tools/glimmer_agents.py` drives one resident process with the server's FIFO and one to four independent client threads in concurrent mode. Sequential mode finishes all turns of one agent before starting the next. Both use the same synthetic traces. Each agent repeats a different tokenized coding prompt, appends the actual generated IDs, then adds more input for the next turn. This measures contention and prefix reuse. The benchmark excludes HTTP and tokenization and does not evaluate answer quality or execute tools. Use `--parallel 2` with `--mode concurrent` for two GPU slots. The default `--parallel 1` reproduces the serial FIFO control.

```sh
export TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1
for mode in sequential concurrent; do
  for mib in 0 1024; do
    TINTERO_GLIMMER_ARCHIVE_MIB=$mib python3 tools/glimmer_agents.py "models/$model" \
      --exe build-hip/tintero-glimmer --draft "models/$draft" --mode "$mode" \
      --agents 2 --turns 3 --length 8192 --append 128 --tokens 96 > "$mode-$mib.jsonl"
  done
done
TINTERO_GLIMMER_ARCHIVE_MIB=4096 python3 tools/glimmer_agents.py "models/$model" \
  --exe build-hip/tintero-glimmer --draft "models/$draft" --mode concurrent \
  --context 500000 --length 120000 --agents 2 --turns 2
```

The benchmark defaults to a 500,000-token context per conversation and limits each prefill to 120,000 tokens. Histories that could grow past 120,000 require a build with the prefill guard. Each JSONL record after warmup reports queue time, time from submission to first generated ID (including the queue), wall time, engine timings, reused and processed tokens, and a digest of generated IDs. Compare digests by agent and turn. The summary measures elapsed time across all agents.

To check exact restoration, eviction and prefill rejection on a GPU, run the following command. Omit `GLIMMER_TEST_DRAFT` for target-only coverage. The separate `glimmer_reuse.py` controls above disable the archive and prefill cap.

```sh
GLIMMER_TEST_MODEL="models/$model" GLIMMER_TEST_DRAFT="models/$draft" \
  GLIMMER_TEST_EXE=build-hip/tintero-glimmer python3 -m unittest tools.test_glimmer_agents tools.test_glimmer_parallel
```

#### R9700 agent measurements

One warmed run per configuration on the 32 GB R9700, ROCm 10.0, gfx1201 Release, DFlash width 15, global and local WMMA on, graphs off. The baseline was `6507fcb8` with resident reuse. Each run started a fresh engine with 500,000 context positions. The two-agent traces used 8,192 initial tokens, three turns, 128 added input tokens and up to 96 output tokens per turn.

| Schedule | Host archive | Wall (s) | Prefill tokens | Reused tokens | Prompt time (s) | Decode time (s) | Max queue (s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sequential, baseline | Off | 15.61 | 17,229 | 33,024 | 13.93 | 1.64 | <0.01 |
| Sequential | 1 GiB | 16.23 | 17,229 | 33,024 | 14.57 | 1.65 | <0.01 |
| Concurrent, baseline | Off | 42.59 | 50,253 | 0 | 40.94 | 1.64 | 7.45 |
| Concurrent | 1 GiB | 16.18 | 17,229 | 33,024 | 14.51 | 1.65 | 7.58 |

The digests for all 242 generated IDs matched across the four runs. Alternating agents finished 62% sooner with the archive. Sequential work already reused its prefixes and took 0.62 s longer with the archive in this sample. The longest queue wait still included a cold first turn. Four concurrent agents with the same settings and 1 GiB of archive took 33.91 s for 12 turns, with 34,701 tokens processed, 66,048 reused, 648 generated and a maximum queue wait of 22.03 s.

With 120,000 initial tokens per agent, two turns and a 4 GiB archive, the same two traces took 266.95 s sequentially and 267.94 s concurrently. All 299 generated IDs matched. Each continuation reused 119,936 of 120,224 tokens and read 288, including 64 replayed tokens. The engine took 0.40 s per continuation in sequence and 0.74 s after switching. The two cold prefills dominated both runs. Concurrent submissions waited up to 133.03 s in the FIFO and up to 265.13 s for the first token. Those four requests used only the first 120,320 positions of the 500,000-token window. To reproduce the sequential control, change the long command above to `--mode sequential`.

#### Multi-slot measurements

On the same R9700, two GPU slots with DFlash and 500,000 positions each used 30.09 GiB of VRAM during the accumulated-context run. The table below uses the same three-turn 8,192-token traces as above. These two runs use the new engine with both RAM and disk archives disabled. Use `--mode concurrent --parallel 1` or `--mode concurrent --parallel 2` in the first command above.

| GPU slots | Wall (s) | Prefill tokens | Reused tokens | Max queue (ms) | Max first token (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 42.96 | 50,253 | 0 | 7,505 | 14.39 |
| 2 | 15.60 | 17,229 | 33,024 | <0.01 | 13.48 |

All 242 generated IDs matched the baseline. Keeping both histories resident avoided 33,024 prefill tokens. Only two requests overlapped in decode, for 14 shared passes. The one-slot RAM archive already took 16.18 s on these traces. The reduction in queue time measures admission only. The two cold prompts still compete for compute.

With two initial 120,000-token prompts and two turns each, `--parallel 2 --mode concurrent` with the host archive off took **266.85 s**, essentially tied with the 266.95 s sequential control. All 299 generated IDs matched. Each continuation reused 119,936 positions on the GPU and read 288. With the two cold prefills interleaved, the first tokens arrived after 264.25 and 264.54 s. In the one-slot concurrent control with RAM, they arrived after 131.91 and 265.13 s. The two-slot continuations needed 0.73 and 1.21 s to first token, while one continuation in the one-slot control waited 133.79 s. Prefer a single slot if completing the first of two equally long cold prompts early matters most.

Four slots at a smaller context (`--context 32768 --parallel 4 --agents 4 --mode concurrent --length 2048 --turns 2`) completed in 10.32 s. All eight requests participated in shared target passes.

To separate batching from prefix reuse, run `tools/glimmer_agents.py` with `--mode concurrent --agents 2 --context 8192 --length 512 --tokens 192 --turns 1` and vary `--parallel` and `--draft`. All four runs read exactly 1,024 tokens with zero reuse and generated the same 384 IDs.

| Model | Wall with 1 slot (s) | Wall with 2 slots (s) | Shared target passes | Max first token, 1 → 2 slots (s) |
| --- | ---: | ---: | ---: | ---: |
| Target only | 11.15 | 6.46 | 187 | 5.98 → 0.92 |
| DFlash width 15 | 3.54 | 2.80 | 38 | 2.18 → 0.96 |

### Sharing DFlash work during generation

Each active draft sees one anchor and 15 masks. Up to four blocks fit in the existing prefill workspace. Each block keeps its own attention window and KV address. Only the rows needed for verification go through the vocabulary projection and shortlist selection. They fit in one 16-row tile. A request that needs only the target prediction skips the draft. The verifier keeps the same equal shares and the target chooses every output token.

The R9700 measurements below compare `c0dbb0d3` with batched DFlash and the [global attention changes](#tiled-global-kv-on-the-r9700). Both used DFlash width 15, both WMMA attention paths and no graph replay. These are elapsed times for one warmed run per build through the resident engine, including prefill. Each agent read a 512-token prompt and generated 192 tokens in a single turn. All 1,152 output IDs matched by agent.

| Agents and slots | Context per slot | Previous (s) | Batched (s) | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 500,000 | 2.896 | 2.744 | 5.2% |
| 4 | 32,768 | 5.014 | 4.483 | 10.6% |

```sh
export TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1
for agents in 2 4; do
  context=500000
  if [ "$agents" = 4 ]; then context=32768; fi
  python3 tools/glimmer_agents.py "models/$model" --exe build-hip/tintero-glimmer \
    --draft "models/$draft" --mode concurrent --agents "$agents" --parallel "$agents" \
    --context "$context" --length 512 --tokens 192 --turns 1
done
```

With two agents, `--length 8192 --turns 2` and the same output limit, the full trace took 16.25 s before and 16.15 s after. Both builds processed 16,849 input tokens, reused 16,384 and produced the same 412 IDs. The cold prompts dominated wall time. The 0.6% difference in one run is too small to establish a consistent end-to-end gain.

A separate two-slot decode experiment started both agents together at positions 4,096, 120,000, 250,000 and 499,712. Each agent processed the last 128 tokens of a coding prompt after a zero-filled prefix. Two pairs per position generated 160 tokens per agent, including the first prediction. Timing started after both first predictions. Across eight runs, decode took 23.71 s before and 22.20 s after (6.4% less). At position 499,712 the two pairs took 7.68 s and 7.24 s in total (5.8% less). All 2,560 IDs, proposal counts and 416 verification rounds matched. This measures the cost of reading long histories. It skips the work of building those histories and cannot establish retrieval quality.

### Accumulated context and retrieval

```sh
TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1 \
  python3 tools/glimmer_accumulate.py "models/$model" --exe build-hip/tintero-glimmer \
    --draft "models/$draft" --distinct --probe
```

The harness appends actual generated IDs and synthetic report text to a single history over five turns. The final question reserves 256 positions for output. If the answer ends early, a separate one-token request exercises position 500,000. The native engine enforces 120,000 processed input tokens per request. With `--distinct`, five different project codes appear near the beginning, and each is requested only once. Without it, earlier replies can give away the answer. With `--probe`, a second client submits a short arithmetic prompt one second into each long request. This measures coexistence and latency. It does not evaluate general long-document quality.

On the R9700 with DFlash, two 500,000-position slots and no RAM or disk archive, all five distinct answers exactly matched the requested codes. Each short request finished its 32-token allowance while its long neighbor was still reading. The first short prompt read 154 tokens. The next four reused 128 and read 26 each.

| Prompt tokens | Reused | Read | Prompt (s) | Read (tokens/s) | Decode (tokens/s) | Short request first token (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100,000 | 0 | 100,000 | 105.55 | 947 | 154 | 372 |
| 200,000 | 99,968 | 100,032 | 146.46 | 683 | 100 | 365 |
| 300,000 | 199,936 | 100,064 | 181.59 | 551 | 103 | 314 |
| 400,000 | 299,904 | 100,096 | 216.48 | 462 | 102 | 335 |
| 499,744 | 400,000 | 99,744 | 250.49 | 398 | 99 | 560 |

The boundary check reused 499,712 tokens, read 287 and generated one token at the last position. Only one history grew to the limit. The rates above include contention, and decode speed also depends on the number of accepted draft tokens. A separate single-slot run on `5bc5d7e7` with the same code requested every turn took 104.54 s for the first prompt and 250.15 s for the last. Earlier answers exposed that code, so only the distinct run tests retrieval of a new fact at each length.

## AMD RDNA (HIP)

Use `gfx1100` for the RX 7900 XTX or `gfx1201` for the Radeon AI PRO R9700. For fully resident weights, a 24 GB card also leaves room for the KV cache at the default context. Host mapping has only been tested on CUDA.

On `gfx1201`, packed projections use native INT8 WMMA for batches and integer dot products for single-token decode. Each wave reuses its Q4_K weights for up to 64 tokens. Other HIP targets use Qwen4's Wave32 MMA emulation. Both paths keep the same four K splits and FP32 reduction order. Floating-point functions in the HIP runtime can differ from those in CUDA, so greedy sequences can differ from the L4 results. `TINTERO_GLIMMER_DP4A=1` selects the alternative Q4_K kernels on HIP as well.

```sh
export ROCM="${ROCM:-/opt/rocm}"
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100
cmake --build build-hip --target tintero-glimmer glimmer_kernels_test -j4
./build-hip/glimmer_kernels_test
python3 tintero.py glimmer "models/$model" --exe build-hip/tintero-glimmer --prompt 'How much is 7 times 6?' --tokens 512
python3 tintero.py glimmer "models/$model" --exe build-hip/tintero-glimmer --bench --draft "models/$draft" --width 15 --save hip-draft-15.json
```

### Radeon AI PRO R9700 measurements

On a 32 GB R9700 with ROCm 10.0 pre4, the four code prompts below produced identical output token IDs before and after the optimization (768 tokens per configuration). These are single runs at context 8192. Prompt time includes the first prediction and is averaged over the four prompts.

| Configuration | Decode at `cd3964c0` (tokens/s) | Native gfx1201 decode (tokens/s) | Native gfx1201 prompt (ms) |
| --- | ---: | ---: | ---: |
| Target only | 31.68 | 32.39 | 195 |
| DFlash-2 width 7 | 85.90 | 90.26 | 198 |
| DFlash-2 width 15 | 70.28 | 102.48 | 197 |

To reproduce, build with `-DCMAKE_HIP_ARCHITECTURES=gfx1201` and add `--exe build-hip/tintero-glimmer` to each benchmark command below.

The kernel test compares the emulated projections with the DP4A kernels and checks tree verification and KV compaction. To compare logits with llama.cpp, build the reference with `-DGGML_HIP=ON` and pass `--exe build-hip/tintero-glimmer` to `tools/glimmer_check.py`.

The default reasoning effort is `low`. The chat template also understands `medium`, `high` and `xhigh`. Use `--effort` or the request's `reasoning_effort`. The server emits only text addressed to the user. Generation limits include all tokens, so a response can reach the limit before the answer begins.

### HIP graphs and global attention

Both experiments are opt-in. Set `TINTERO_GLIMMER_GRAPHS=1` to capture recurring target prompt and decode shapes on HIP. The engine updates the position on the GPU before replay. The final prompt chunk, shorter decode tails and the draft model use regular launches. On the R9700, graphs alone gave 99.35 vs 99.20 decode tokens/s at 16,384 input tokens and slightly increased prompt time. All output IDs matched the ordinary path in this test.

Set `TINTERO_GLIMMER_FLASH=1` on gfx1201 to share global keys and values across 16 query heads, starting at position 1024. The kernel partitions the history across waves, uses FP16 WMMA with FP32 accumulators and merges the partial softmax results. By default local attention and draft attention stay on the original path. This can change greedy output due to rounding. Leave it off when exact parity is important. With both options enabled, the engine recaptures when the number of partitions changes.

On gfx1201, `TINTERO_GLIMMER_LOCAL_FLASH=1` independently enables WMMA for local target attention during prefill batches larger than 16 tokens. It uses the 2,048-token sliding window and leaves draft and decode attention unchanged. This option is experimental. In five comparisons against global WMMA alone, the first prediction differed on one full prompt and one synthetic prefix. Leave it unset for reproducible comparisons with earlier versions.

Use the same model variables and HIP build as above. The context benchmark repeats the Python prompt from the code benchmark and writes one JSON record per length after a warmup. Prompt time includes the first prediction. Decode speed depends on how many speculative tokens are accepted. Run again without the environment variable for the control.

```sh
TINTERO_GLIMMER_FLASH=1 python3 tools/glimmer_context.py "models/$model" \
  --exe build-hip/tintero-glimmer --draft "models/$draft" --width 15 \
  --context 1048576 --lengths 128 2048 8192 16384 32768 65536 131072 250000
TINTERO_GLIMMER_FLASH=1 python3 tools/glimmer_context.py "models/$model" \
  --exe build-hip/tintero-glimmer --draft "models/$draft" --width 15 \
  --context 1048576 --tail --tokens 64 \
  --lengths 2048 8192 16384 32768 65536 131072 262144 524288 1048512
```

With `--tail`, the engine zeroes the KV cache before timing, skips the synthetic prefix and processes only the last 128 input tokens. This measures the cost at a given position. It cannot measure whole-prompt latency, retrieval accuracy or draft acceptance on real long documents. The last case reserves 64 output tokens within the model's 1,048,576-token limit.

In one R9700 run with DFlash-2 width 15 and 96 output tokens, the full 16,384-token prompt took 38.65 s at `0c62c453` and 28.64 s with WMMA attention. Decode measured 99.2 and 134.5 tokens/s respectively. At 32,768 tokens the optimized engine processed the full input in 60.41 s and decoded at 112.8 tokens/s. At 8,192 and 16,384 tokens, output diverged from the original attention after 41 and 56 matching tokens respectively.

The extended runs processed every input token with WMMA attention, DFlash-2 width 15 and HIP graphs disabled. Each length was measured once with 96 output tokens. Repeating the code prompt measures throughput and does not test retrieval quality.

| Input tokens | Time to first prediction (s) | Prefill (tokens/s) | Decode (tokens/s) |
| ---: | ---: | ---: | ---: |
| 65,536 | 129.87 | 504.64 | 104.03 |
| 131,072 | 298.03 | 439.80 | 91.03 |
| 250,000 | 678.46 | 368.48 | 88.69 |

For the synthetic sweep, the final 128 input tokens at position 1,048,512 ran at 10.2 tokens/s with standard attention and 121.2 with WMMA. Decode over the 63 subsequent steps measured 3.0 and 22.5 tokens/s respectively. The 1M allocation with DFlash and WMMA used about 30.3 GiB of VRAM on this machine.

### Tiled global KV on the R9700

On gfx1201 with `TINTERO_GLIMMER_FLASH=1` and a configured context of at least 16,384 positions, the target writes its global keys and values directly in 16-token tiles. Each wave loads the two FP16 operands in WMMA order. Complete history tiles skip the intermediate transpose and tree indexing. The last partial tile and speculative branches still look up the visible positions. The FP32 accumulation order, split count, sliding-window layers and draft cache stay the same.

During prefill and generation, a wave skips rescaling its accumulated values when every running maximum stays unchanged across a complete history tile. The merge distributes the search for the largest split score across 32 lanes and retains the original order of the weighted sums. This changes neither the stored KV format nor the number of splits. In one single-agent run of the five fixed tails below, total decode time fell from 6.329 s at `c0dbb0d3` to 6.220 s (1.7%). Initial logits, all 480 output IDs and proposal counts matched.

The layout is chosen when the engine starts. Set `TINTERO_GLIMMER_LINEAR_KV=1` to keep global WMMA with the previous row layout. A large configured context also selects tiled storage for short prompts. For a workload made up mostly of short requests, measure both modes. GPU allocations and RAM snapshots round up by at most 15 global rows (195 KiB per conversation). Disk checkpoints already end on complete tiles. The two formats have distinct archive identities. Switching layouts can lead to a cold prefill.

To isolate the effect of history length, use `--fixed-tail` to feed the same 128 IDs after a zero-filled prefix at each position. The original `--tail` continues the repeated prompt at the prefix offset. Neither option processes the skipped history.

```sh
export TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1
for linear in 1 0 0 1; do
  TINTERO_GLIMMER_LINEAR_KV=$linear python3 tools/glimmer_context.py "models/$model" \
    --exe build-hip/tintero-glimmer --draft "models/$draft" --context 499999 \
    --fixed-tail --tokens 96 --lengths 65536 120000 250000 400000 499898
done
```

The table compares `662d7933` and the tiled build on the 32 GB R9700, ROCm 10.0, DFlash width 15, both WMMA attention paths enabled and HIP graphs off. Values are mean milliseconds from two passes per version in opposite order. Prefill includes the first prediction. Decode covers the following 95 tokens. The first two rows used complete prompts, with the same large allocation. All generated IDs, proposal counts and initial logits matched across versions.

| Input positions | Tokens read | Linear prefill | Tiled prefill | Linear decode | Tiled decode |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,049 | 2,049 | 1,677.1 | 1,737.6 | 753.5 | 755.0 |
| 8,192 | 8,192 | 6,674.6 | 6,711.2 | 563.6 | 562.2 |
| 65,536 | 128 | 135.0 | 129.2 | 1,185.8 | 1,171.6 |
| 120,000 | 128 | 161.4 | 151.4 | 1,102.1 | 1,073.7 |
| 250,000 | 128 | 208.0 | 182.5 | 1,309.7 | 1,226.0 |
| 400,000 | 128 | 262.5 | 222.2 | 1,497.8 | 1,349.0 |
| 499,898 | 128 | 298.8 | 248.7 | 1,684.1 | 1,492.4 |

A separate run with tiled KV and `TINTERO_GLIMMER_GRAPHS=1` matched all five fixed-tail controls on the initial logits, generated IDs and accepted and offered proposal counts.

The [accumulated-context test](#accumulated-context-and-retrieval) reads the entire history over five turns with a second client active. On the same hardware, one run per layout gave the following results. Each long request processed at most 100,096 input tokens. Both runs recovered all five distinct codes. All 523 generated token IDs matched, including the five short probes and the one-token check at position 500,000.

| Prompt tokens | Linear prefill (s) | Tiled prefill (s) | Time saved | Tiled prefill (tokens/s) |
| ---: | ---: | ---: | ---: | ---: |
| 100,000 | 105.55 | 101.80 | 3.6% | 982 |
| 200,000 | 146.46 | 133.48 | 8.9% | 749 |
| 300,000 | 181.59 | 160.40 | 11.7% | 624 |
| 400,000 | 216.48 | 187.87 | 13.2% | 533 |
| 499,744 | 250.49 | 214.91 | 14.2% | 464 |

Total prefill time fell from 900.57 to 798.46 s (11.3%). In the fifth turn, throughput rose from 398 to 464 tokens/s (16.6%). The short requests took 389 to 570 ms end to end with tiled KV. These measurements include contention. The repeated filler and short answers limit how well they predict performance on other workloads.

### Selective Q8 global KV on the R9700

Set `TINTERO_GLIMMER_Q8_KV=1` to compress older target K and V. This is experimental and off by default. It requires gfx1201, `TINTERO_GLIMMER_FLASH=1`, tiled KV and a configured context of at least 16,384. Unset `TINTERO_GLIMMER_LINEAR_KV`. Incompatible settings fail at startup. Unset the Q8 switch to return to FP16.

The last **4,096 committed positions** stay in FP16. A 4,352-position ring allows one partially aged chunk and one in-flight chunk. When a full 128-position chunk ages out, the GPU quantizes it once. Each group of 16 values has one FP16 scale. K groups span channels and V groups span positions in the existing WMMA layout. The attention kernel expands fragments in registers. For batches divisible by eight, eight waves share the expanded fragments in LDS. All positions remain visible to global attention. Local attention and DFlash caches stay in FP16.

At 500,000 positions the 13 global layers reserve **3.51 GiB per slot** instead of 6.20 GiB (43.3% less), including the live ring. A resident prompt checkpoint also saves a copy of that ring (55.25 MiB per slot). RAM and disk snapshots store that FP16 tail and 7,488 bytes of compressed KV per cold position across all layers. Switching formats starts a separate disk archive. Changed attention scores can change greedy output even when all recent entries are still in FP16.

```sh
export TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1
TINTERO_GLIMMER_Q8_KV=1 python3 tools/glimmer_agents.py "models/$model" \
  --exe build-hip/tintero-glimmer --draft "models/$draft" --context 500000 \
  --agents 3 --parallel 3 --mode concurrent --length 5120 --tokens 128 --turns 2
TINTERO_GLIMMER_Q8_KV=1 GLIMMER_TEST_MODEL="models/$model" GLIMMER_TEST_DRAFT="models/$draft" \
  GLIMMER_TEST_EXE=build-hip/tintero-glimmer python3 -m unittest tools.test_glimmer_parallel
```

The three-agent command above reserved 500,000 positions per slot and completed six requests, reusing 15,360 positions. Total device use sampled during prefill was 28.63 GiB. Five of the six output sequences differed from the FP16 control with 32,768 positions per slot. The second turn includes the previous answer, so a change can also affect the next prompt. The three-agent run tests capacity and concurrency with short inputs.

The following decode times in milliseconds are from one warmed pass per configuration on the 32 GB R9700. The target alone generated 64 tokens per prompt and DFlash width 15 generated 96. Timing excludes the first prediction. Use the fixed-tail command above with `TINTERO_GLIMMER_Q8_KV` set to 0 and 1, tiled KV in both runs. The target-only run used `--context 500000 --tokens 64` and omitted the draft. Every generated ID matched within each pair. The zero-filled history isolates read cost and provides little evidence about quality on real text.

| Initial position | Target FP16 | Target Q8 | DFlash FP16 | DFlash Q8 |
| ---: | ---: | ---: | ---: | ---: |
| 4,096 | 1,792.7 | 1,794.2 | 973.5 | 972.7 |
| 120,000 | 1,951.3 | 1,882.1 | 1,069.7 | 1,050.7 |
| 250,000 | 2,121.4 | 1,982.7 | 1,218.2 | 1,213.1 |
| 499,898 | 2,453.6 | 2,166.4 | 1,469.4 | 1,481.2 |

At 499,898 positions, target-only decode took 11.7% less time. With DFlash it took 0.8% longer, and processing the 128-token tail took 245 ms versus 234 ms. With DFlash the main benefit here is the extra capacity.

For a full-history check, repeat the [accumulated-context test](#accumulated-context-and-retrieval) with `TINTERO_GLIMMER_Q8_KV=1`, both flash paths enabled, `--distinct --probe` and the default 500,000 positions. This run actually processed the input over five turns with a second client active. Each prefill stayed at or below 100,096 tokens. The model retrieved all five codes, all five short probes completed during prefill, and a final one-token request exercised position 500,000. The per-request digests matched the earlier tiled FP16 run above across all 523 generated IDs. The five long prefills took 770.26 s in total versus 798.46 s in the earlier run. Those runs used different engine revisions and repeated filler, so the difference does not isolate the effect of compression.

### R9700 prefill comparison

The following full-input runs compare `8577ae0c` with `43842b7f`. All used global WMMA, DFlash-2 width 15, context 1,048,576, HIP graphs off and 96 output tokens. Rates include the first prediction. Each length was measured once with the repeated code prompt. To reproduce, use the full-prompt command above with `--lengths 2048 8192 16384 32768`. For the last column, also set `TINTERO_GLIMMER_LOCAL_FLASH=1` and add 250000 to the lengths.

| Input tokens | Earlier prefill (tokens/s) | Optimized prefill (tokens/s) | With local WMMA (tokens/s) |
| ---: | ---: | ---: | ---: |
| 2,048 | 687.42 | 744.20 | 881.38 |
| 8,192 | 596.36 | 644.19 | 868.14 |
| 16,384 | 572.16 | 618.90 | 849.04 |
| 32,768 | 542.40 | 589.09 | 806.25 |
| 250,000 | 368.48 | unmeasured | 531.94 |

Without local WMMA all 384 output tokens matched the earlier engine. With local WMMA the 32,768 and 250,000 runs matched, while the three shorter runs diverged. The 250,000-token input took 469.97 s with local WMMA, down from 678.46 s. These results measure throughput on repeated input. Answer quality requires separate evaluation.

### R9700 projection and attention follow-up

A 4,096-token ROCprofiler run at `984474c6` attributed 82.82% of GPU kernel time to the 32-token projection. The gfx1201 path now loads contiguous Q8_1 scales together. The optional WMMA attention kernels also align each partial output vector and overlap reads when merging splits.

At `b3630dba`, the projection stages the two activation fragments used by each weight pair. The engine fuses SwiGLU into the down projection's Q8_1 packing for gfx1201 WMMA batches above 16 tokens. Tiled attention loads V before the wave waits to reuse the transpose buffer.

These are single warmed runs with both WMMA attention options, DFlash-2 width 15, 96 output tokens and HIP graphs off. To reproduce the latest column of prefill rates, set `TINTERO_GLIMMER_LOCAL_FLASH=1` alongside `TINTERO_GLIMMER_FLASH=1` and use the full-prompt command above with `--lengths 2048 8192 16384 32768 250000`.

| Input tokens | Prefill at `984474c6` | Prefill at `d84cdfc0` | Prefill at `b3630dba` | Decode at `b3630dba` |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 890.60 | 1,003.44 | 1,043.30 | 132.35 |
| 8,192 | 872.82 | 991.21 | 1,031.16 | 137.17 |
| 16,384 | 853.08 | 968.67 | 1,006.38 | 121.03 |
| 32,768 | — | — | 961.49 | 126.49 |
| 250,000 | — | — | 658.21 | 106.41 |

Rates are in tokens/s. All 288 generated IDs at the three shorter lengths matched across the three builds. For the two longer lengths the last available comparison is the local WMMA run at `43842b7f` above. All 480 IDs across the five lengths matched that build. The full 250,000-token input took 379.82 s, down from 469.97 s at `43842b7f`.

With global WMMA alone, the four code cases at context 8,192 and width 15 matched all 768 IDs. Across `984474c6`, `d84cdfc0` and `b3630dba`, mean time through the first prediction fell from 182.76 to 163.84 to 157.61 ms. Aggregate decode rose from 102.60 to 104.83 to 106.59 tokens/s.

### R9700 Q4_K and WMMA prefill

At `281f3235`, gfx1201 unpacks four Q4_K scales and minima in parallel. Each wave reuses its weights across four groups of 16 prompt tokens. The packer places the four activation fragments for each K group together, and each lane transfers four partial sums per LDS access. The GGUF layout and FP32 accumulation order stay unchanged.

The same full-prompt command and settings as above gave the following rates in tokens/s. Each length was measured once. All 480 generated IDs matched `b3630dba`.

| Input tokens | Prefill before | Prefill after | Gain | Decode before | Decode after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2,048 | 1043.30 | 1184.55 | +13.54% | 132.35 | 131.63 |
| 8,192 | 1031.16 | 1178.27 | +14.27% | 137.17 | 136.26 |
| 16,384 | 1006.38 | 1150.79 | +14.35% | 121.03 | 120.62 |
| 32,768 | 961.49 | 1096.14 | +14.00% | 126.49 | 125.94 |
| 250,000 | 658.21 | 722.04 | +9.70% | 106.41 | 105.95 |

Processing 250,000 tokens through the first prediction took 346.24 s, down from 379.82 s. On the four code cases with global WMMA alone, mean prompt time fell from 157.61 to 142.43 ms. Decode measured 106.17 tokens/s versus 106.59 before. All 768 generated IDs matched.

At `b6145c3b`, a final chunk of 33–63 or 97–127 tokens also uses 64-token tiles because both tile widths require the same padding. With default attention and the target alone, median time through the first prediction over three runs fell from 59.67 to 56.49 ms for 48 tokens and from 116.22 to 105.16 ms for 127 tokens versus `281f3235`. First-token logits matched exactly at 11 lengths around the tile boundaries. The full-prompt lengths above keep the same dispatch.

### Inspect projection resources

Run `build-hip/glimmer_kernels_test --resources` to print a CSV for the five projection tile sizes. This mode queries the compiled kernels with the engine's 128-thread launch shape. Run the test without arguments for numerical checks. The block count is a theoretical residency limit from the runtime. Actual occupancy depends on the work supplied and on hardware scheduling.

On the R9700, the 64-token kernel keeps the K split index uniform across each wave, loads four packed weight vectors together and delays the high nibble's activation loads. The 32-token kernel allows more overlap between nibbles. These choices favor measured prefill speed. Splitting the wide reduction into two passes cut LDS usage to 8 KiB and raised the predicted block limit to eight, but added synchronization and took slightly longer on both 2,048 and 4,096 tokens.

| Tile | VGPRs per thread at `93cfbfc5` | VGPRs at `63fe5b42` | LDS per block | Max blocks per multiprocessor |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 122 | 133 | 8 KiB | 8 |
| 64 | 175 | 164 | 16 KiB | 4 |

Neither tile spilled registers. With a 4,096-token prompt, DFlash width 15, both WMMA attention options, graphs off and one output token, ROCprofiler recorded 6,848 wide projection calls. Mean kernel time fell from 409.03 to 402.23 microseconds. The corresponding share of kernel time fell from 81.51% to 81.21%. The `SQ_WAVE_CYCLES` counter returned zero on this setup, so the trace provides no measured occupancy percentage.

### R9700 decode

On gfx1201, RMSNorm stages each lane's columns before the in-place residual update. This lets loads overlap while preserving the original rounding before the addition. The down projection packs the result of SwiGLU directly into Q8_1 for all batch sizes. Attention reads four KV pairs at a time from the confirmed history and resolves tree slots only for speculative positions.

The following measurements compare the engine at `7ff08372` and `c1f197dd` on the same R9700. The four coding prompts used the benchmark below with `TINTERO_GLIMMER_FLASH=1`, local WMMA and graphs off, context 8,192 and one warmup. Each rate counts 764 decode tokens. All 2,304 generated IDs matched across revisions, as did the acceptance counts and the first-prediction logits for each prompt.

| Mode | Before (tokens/s) | After (tokens/s) | Change |
| --- | ---: | ---: | ---: |
| Target only | 32.45 | 36.59 | +12.8% |
| DFlash width 7 | 92.48 | 102.56 | +10.9% |
| DFlash width 15 | 105.98 | 116.98 | +10.4% |

With both WMMA attention options enabled, DFlash width 15 and 96 output tokens, decode on full prompts increased from 131.16 to 148.91 tokens/s at 2,048 input tokens, from 136.03 to 154.44 at 8,192 and from 120.20 to 136.49 at 16,384. All 288 IDs matched. These are single runs per setting. Throughput varies with the fraction of proposals accepted.

In separate ROCprofiler traces of the 159-token Python prompt with 128 output tokens, mean RMSNorm time dropped from 17.43 to 3.13 microseconds without a draft and from 17.74 to 3.67 with width 15. Mean attention time fell from 12.70 to 6.78 and from 28.67 to 23.21 microseconds respectively. The traces include initialization and prompt processing.

### R9700 Q4_K decode projections

At `b7433d25`, the single-token kernel used non-temporal loads for the packed Q4_K header and weights. With DFlash, the 8- and 16-token kernels staged four weight vectors per lane for target QKV plus gate, attention output and vocabulary projections. FFN projections kept their lower-register schedule. The staged kernels used 151 and 140 VGPRs per thread respectively on this build, compared with 74 and 77 for the standard kernels reported by `--resources`. Neither schedule spilled registers.

For the 8- and 16-token paths, each wave now packs four Q8_1 groups. Each group uses eight lanes and preserves the same quantized bytes and rounded scales as the original 32-lane reduction. The 16 × 4,096 attention output now needs 128 blocks, superseding the temporary 513-block launch used to avoid a slow 512-block dispatch.

The same four code prompts at context 8,192 with global WMMA only and graphs off gave the following aggregate decode rates. All 2,304 token IDs, proposal counts and first-prediction logits matched the previous revision.

| Mode | `4ab9d961` (tokens/s) | `b7433d25` (tokens/s) | Change |
| --- | ---: | ---: | ---: |
| Target only | 36.59 | 37.07 | +1.3% |
| DFlash width 7 | 102.56 | 104.37 | +1.8% |
| DFlash width 15 | 116.98 | 120.82 | +3.3% |

In the same 159-token ROCprofiler case at width 15, mean packing time for the attention output fell from 12.61 to 2.17 microseconds. The target QKV and gate projection fell from 64.66 to 59.28 microseconds and the vocabulary projection from 1,359.89 to 1,260.59. The projection comparison uses the intermediate `611abfb6` trace, before weight staging.

With both WMMA attention options, width 15 and 96 output tokens, the full 2,048, 8,192 and 16,384-token prompts reached 152.53, 158.14 and 139.70 decode tokens/s respectively. These single runs gained 2.4% in aggregate against `4ab9d961`, with all 288 output IDs unchanged.

## Reproduce the measurements

```sh
python3 tintero.py glimmer "models/$model" --bench --save plain.json
for width in 7 15; do
    python3 tintero.py glimmer "models/$model" --bench --draft "models/$draft" --width "$width" --save "draft-$width.json"
done
```

Each process warms up on the Python prompt, then generates 192 tokens per case on four coding prompts with a fresh context. The benchmark ignores end tokens to keep lengths fixed. The output files include raw input and generated token IDs for comparison. Decode speed counts 191 tokens per case after the first token and divides their sum by total decode time. The prompt measurement includes the first prediction. The benchmark measures throughput. It does not execute the generated code.

## How verification works

The CUDA engine repacks the Q4_K weights once on the GPU. Each warp can then read a contiguous 16-row tile. The on-disk GGUF stays unchanged. Attention projections share a quantized input, as do the gate and up projections. Prompt processing handles up to 128 tokens per chunk. The tensor-core kernels use the same FP32 reduction order for every tile size. Set `TINTERO_GLIMMER_DP4A=1` to test the alternative Q4_K kernels shared with Qwen4.

DFlash-2 reads the inputs to layers 2, 14, 26, 38 and 50. It scores the transitions between the top 16 candidates at successive positions. Tintero expands the highest-probability paths into a tree with up to 15 proposed tokens in total. The draft uses a temperature of 1.3 to give alternatives more weight. The target still picks the highest-scoring token at each step.

Each proposal attends to the committed prefix, its ancestors and itself. The target verifies the tree in one pass. Tintero follows the target's predictions until the next token has no matching child, then compacts the accepted path in the KV cache and sends only those features to the draft. The reported accepted count excludes the target's extra token. The offered count includes all branches, so acceptance percentages alone do not measure throughput.

Keys and values use FP16. The 39 local attention layers rotate positions and retain a 2,048-token window plus room for one prompt chunk. The 13 global layers use the full context without rotation.

### DFlash acceptance and adaptive verification

The draft uses the complete non-causal block (one anchor and 15 masks) even when `--width` limits the number of proposals. The verification tree never exceeds that limit or the available target KV capacity. Near the output limit, up to four additional siblings can fill unused slots. Those extra paths need at least 1% draft probability and cannot extend past the last token that needs a proposal.

Native fixed-length benchmarks report `verification_rounds`, `tokens_per_round` and `acceptance_per_proposal`. Each round adds one target token plus the accepted proposals. The first prediction belongs to prompt processing. Acceptance is the fraction of all proposed nodes that the target accepted, including alternatives in the denominator. With zero proposals the rate is null. Compare throughput as well as acceptance.

On the R9700 with width 15, global WMMA only and graphs off, the default changes gave these single-run results against `533ed432`. The 16 prompts covered code, prose, math and structured output. The short runs used six of those prompts with output limits of 3, 7, 11 and 15 tokens. All output IDs matched.

| Workload | Verification rounds | Tokens per round | Proposal acceptance | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: |
| 24 short responses | 35 → 29 | 5.49 → 6.62 | 83.07% → 66.26% | 164.12 → 191.48 |
| 16 × 192 tokens | 781 → 775 | 3.91 → 3.94 | 20.36% → 20.10% | 109.25 → 109.73 |

At width 7, six held-out prompts of 192 output tokens each needed 308 rounds, down from 315. Acceptance rose from 38.60% to 39.05% and throughput from 106.83 to 107.40 tokens/s. All 1,152 output IDs matched.

On gfx1201, set `TINTERO_GLIMMER_ADAPTIVE=1` together with `TINTERO_GLIMMER_FLASH=1` and a draft to try adaptive verification. It is off by default. From position 131,072, the engine compares the probability of the next path with the estimated cost of verifying one more position. It stops adding branches when the expected tokens per unit time would decrease. The estimate is calibrated for the R9700. The target still makes every token decision. A shortened verification batch uses ordinary launches even when HIP graphs are enabled.

```sh
for adaptive in 0 1; do
    TINTERO_GLIMMER_ADAPTIVE=$adaptive TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1 \
        python3 tools/glimmer_context.py "models/$model" --exe build-hip/tintero-glimmer \
        --draft "models/$draft" --width 15 --lengths 131072 --tokens 192
done
```

With nine synthetic KV prefixes from 65,536 to 1,048,352 positions and 96 output tokens each, enabling adaptive verification increased aggregate acceptance from 22.05% to 29.38% and decode from 60.13 to 64.99 tokens/s. It verified 2,158 proposals instead of 2,948 and needed 221 rounds instead of 205. All 864 IDs matched. Gains varied by prompt. One case at 1,024,000 positions slowed from 68.27 to 65.56 tokens/s. Synthetic prefixes measure position-dependent cost with zero-filled history.

With all 131,072 input tokens processed (a repeated code prompt), both WMMA attention paths enabled and graphs off, both modes accepted 163 proposals in 28 rounds and generated the same 192 IDs. Adaptive verification reduced proposals from 419 to 406 (38.90% → 40.15% acceptance). Decode measured 132.89 → 134.16 tokens/s. This small difference comes from one run per setting.

### Feedback from accepted DFlash proposals

On gfx1201 with a draft and `TINTERO_GLIMMER_FLASH=1`, set `TINTERO_GLIMMER_FEEDBACK=1` to try an experimental policy that learns from each verification round. This includes the context policy above. Leave feedback off and use `TINTERO_GLIMMER_ADAPTIVE=1` for context-only verification. Both switches default to off.

The engine starts each generation with neutral feedback, including after a KV cache hit. The target stays greedy. The draft uses two signals.

- Below position 131,072, the engine tracks the accepted fraction of each round's proposals. The moving average starts at 20% and gives the latest round a weight of 1/8. Below 20%, the next tree uses a draft temperature of 1.6 to explore more alternatives. It returns to 1.3 when acceptance recovers.
- From position 131,072, the draft uses 1.3. The engine tracks the last accepted node in probability order. When all matches fall in the first half of the proposed nodes, or none match, the cost multiplier moves halfway toward 2.5. Accepting a node in the second half immediately resets the multiplier to 1 for the next round. The existing probability cutoff uses this adjusted cost. The width and KV limits still apply.

Native benchmark JSON with feedback enabled includes `exploration_rounds` (higher draft temperature) and `penalty_rounds` (higher verification cost). A higher cost can leave the verification width unchanged on a confident path.

```sh
for feedback in 0 1; do
    TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_ADAPTIVE=1 TINTERO_GLIMMER_FEEDBACK=$feedback \
        python3 tools/glimmer_context.py "models/$model" --exe build-hip/tintero-glimmer \
        --draft "models/$draft" --width 15 --tokens 96 --tail --lengths 65536 250000 1048352
done
```

The following R9700 measurements compare context-only verification at `d1ef8475` with feedback, width 15, global WMMA enabled and graphs off. Each setting ran once. All 7,648 output IDs matched. The short prompts included code, prose, math and structured output. Seven synthetic prefixes used 96 output tokens each and ten used 160 each.

| Workload | Accepted / offered | Rounds | Decode tokens/s |
| --- | ---: | ---: | ---: |
| 28 short prompts × 192 tokens | 3,979 / 19,942 → 3,985 / 19,841 | 1,369 → 1,363 | 108.68 → 109.42 |
| 17 synthetic prefixes from 131,072 to 1,048,352 | 1,621 / 5,225 → 1,588 / 4,336 | 634 → 667 | 57.20 → 57.39 |

On the long synthetic cases, feedback reduced proposals by 17% and raised acceptance from 31.02% to 36.62%. Extra rounds consumed most of the time saved. The ten additional long cases alone measured 55.95 → 55.86 tokens/s, including a 5.4% slowdown at 900,000 positions. The twelve additional short prompts took 594 rounds in both modes. These results do not establish a consistent throughput gain.

With all 131,072 tokens of the repeated code prompt processed and both WMMA attention paths enabled, feedback adjusted the verification cost on 16 of 28 rounds. Both modes accepted 163 tokens and produced the same 192 IDs. Proposals fell from 406 to 377 and acceptance rose from 40.15% to 43.24%. Decode measured 134.16 tokens/s in the earlier context-only run and 136.94 with feedback. To repeat this comparison, use the full-prompt command above with `TINTERO_GLIMMER_FEEDBACK=0` and `1`, keeping `TINTERO_GLIMMER_ADAPTIVE=1` in both runs.

### R9700 verification cost

On gfx1201 the engine shares local KV loads across pairs of adjacent query heads in small batches. It explicitly preserves the FP32 rounding of the single-head accumulator. Global WMMA attention stages key fragments before transposing values when verifying a tree. The target caps logits during the first ranking reduction for multi-token verification, and the draft selects its top 20 candidates with the Wave32 kernels.

ROCprofiler measured 324.5 → 88.5 µs for draft shortlist selection across 50 draft calls. For 19 full verification batches of 16 rows, the target logit cap and first ranking reduction together took 54.0 → 30.0 µs. These are per-call kernel times. The measurements below use unprofiled wall time and include the draft, tree construction, verification and KV updates. Time per round is total decode time divided by total verification rounds.

The comparison used `06ac0ddd` and `a51af6ea`, width 15, feedback enabled, global WMMA enabled and HIP graphs off. Both runs generated 192 tokens on each of the four code prompts and 96 tokens per longer input. The full prompts also enabled local WMMA. The synthetic rows used a zero-filled KV prefix followed by 128 input tokens. All 1,344 output IDs, accepted and offered counts matched. Initial logits for the four code and three synthetic cases matched byte for byte.

| Input | Rounds | ms/round | Decode tokens/s |
| --- | ---: | ---: | ---: |
| Four code prompts | 175 | 35.91 → 35.39 | 121.57 → 123.35 |
| 2,048 full | 14 | 42.39 → 40.99 | 160.07 → 165.55 |
| 8,192 full | 14 | 43.27 → 41.83 | 156.83 → 162.21 |
| 16,384 full | 16 | 42.72 → 41.37 | 139.00 → 143.53 |
| 65,536 synthetic | 28 | 46.50 → 45.28 | 72.96 → 74.92 |
| 250,000 synthetic | 27 | 48.42 → 47.61 | 72.67 → 73.90 |
| 1,048,352 synthetic | 33 | 72.60 → 69.25 | 39.65 → 41.57 |

Each row is a single comparison. Small differences can vary with GPU clocks. To repeat the full-prompt cases on each revision, run the following command.

```sh
TINTERO_GLIMMER_FLASH=1 TINTERO_GLIMMER_LOCAL_FLASH=1 TINTERO_GLIMMER_FEEDBACK=1 \
    python3 tools/glimmer_context.py "models/$model" --exe build-hip/tintero-glimmer \
    --draft "models/$draft" --width 15 --tokens 96 --lengths 2048 8192 16384
```

### R9700 Q4_K projections during DFlash verification

On gfx1201, a batch of 2 to 16 tokens fits in one projection tile. The attention kernels use non-temporal reads for the packed header and weights and skip the tile division. At `46f13097` the 8-row FFN kernel streamed gate and up, while the 16-row kernel streamed down. The 16-row draft feature projection also streams its weights. The vocabulary kernel keeps ordinary reads and loads the high nibble's activations at use. Single-token decode and tiles of 32 and 64 kept their previous schedules in this comparison.

ROCprofiler measured these median kernel times in microseconds on the same R9700 at `69411c2e` and `46f13097`. The trace covered 51 rounds across two short prompts and three synthetic prefixes. The two FFN projections traded time at each width. Summed over the trace, all 8- and 16-row projection kernels took 1,437.72 → 1,422.03 ms (−1.09%). The vocabulary kernel used 152 → 72 VGPRs at 8 rows and 144 → 80 at 16, with no scratch allocation.

| Projection | 8 rows (µs) | 16 rows (µs) |
| --- | ---: | ---: |
| Target QKV and gate | 57.16 → 54.32 | 59.08 → 55.68 |
| Attention output | 27.68 → 27.48 | 29.56 → 29.04 |
| FFN gate and up | 243.60 → 237.40 | 248.20 → 250.60 |
| FFN down | 121.88 → 125.36 | 123.32 → 120.32 |
| Vocabulary | 1,232.88 → 1,218.48 | 1,260.44 → 1,239.72 |

The unprofiled comparison used the four code prompts from `--bench`, 192 tokens each, context 8,192, global WMMA, adaptive verification and feedback. Local WMMA and HIP graphs were off. Each process warmed up on the Python prompt, then ran the four prompts twice. The second pair of processes reversed the revision order. Both pairs improved at both widths. All 6,144 measured output IDs and the accepted and offered counts matched. Initial logits matched byte for byte.

| Maximum proposals | Rounds | ms/round | Decode tokens/s | Throughput change |
| ---: | ---: | ---: | ---: | ---: |
| 7 | 836 | 34.18 → 33.71 | 106.95 → 108.43 | +1.39% |
| 15 | 700 | 35.44 → 35.14 | 123.20 → 124.24 | +0.85% |

Five additional width-15 cases generated 96 tokens each. With local WMMA also enabled, full prompts of 2,048 and 8,192 tokens measured 163.94 → 164.73 decode tokens/s in aggregate. With HIP graphs enabled and local WMMA off, zero-filled KV prefixes of 65,536, 250,000 and 1,048,352 positions followed by 128 input tokens measured 58.92 → 59.19 tokens/s in aggregate. All 480 IDs and proposal counts matched. Each case ran once, so these smaller differences may reflect clock variation.

### Fused R9700 FFN verification

At `73375f3b`, each gfx1201 block computes 32 gate and 32 up rows for a tile of 8 or 16 tokens. Sixteen waves share the four K splits through 16 KiB of LDS. After the barrier, each active wave reduces its token in the original FP32 order, applies SwiGLU and packs one Q8_1 group for down. This removes one kernel launch and avoids writing and reading two FP32 matrices per layer. At 16 tokens that saves 5,111,808 bytes of global memory traffic per layer. The packed input and output occupy separate regions of the existing scratch buffers.

At `b3df1bd2`, both stages use non-temporal weight reads. The table shows median elapsed microseconds from the start of gate/up through the end of down, including dispatch gaps under ROCprofiler. Each revision ran the Python prompt for 112 output tokens at both proposal limits. The trace contained 1,300 FFN calls with 8-row tiles at width 7 and 1,088 calls with 16-row tiles at width 15.

| Tile | Separate (`8aa525bd`) | Fused (`73375f3b`) | Fused with both weight reads streamed (`b3df1bd2`) |
| --- | ---: | ---: | ---: |
| 8 | 374.56 µs | 366.00 µs | 361.84 µs |
| 16 | 383.68 µs | 371.12 µs | 374.60 µs |

For end-to-end decode, run the four `--bench` prompts with 192 tokens each, context 8,192, global WMMA, adaptive verification and feedback enabled. Leave local WMMA and HIP graphs off. Each process warmed up on the Python prompt. The second pass reversed the revision order. Rates below use total decode tokens divided by total unprofiled decode time across both passes.

| Maximum proposals | Rounds | Separate (tokens/s) | Fused (tokens/s) | Both streamed (tokens/s) | Total gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 7 | 418 | 108.47 | 108.98 | 109.74 | +1.18% |
| 15 | 350 | 124.28 | 126.48 | 127.46 | +2.56% |

Streaming both weight sets gave the highest decode throughput in both passes, even though the profiled 16-row FFN alone was faster with ordinary gate/up reads. All three builds agreed on 3,072 measured output IDs, accepted and offered counts, and byte-exact initial logits.

At width 15, `8aa525bd` and `b3df1bd2` also matched all 480 IDs and proposal counts on five longer cases with 96 output tokens each. With both WMMA attention paths enabled, the full 2,048 and 8,192-token prompts measured 164.87 → 169.70 decode tokens/s in aggregate. With HIP graphs and global WMMA, the synthetic 65,536, 250,000 and 1,048,352-position prefixes measured 59.22 → 59.92 tokens/s in aggregate. Each case ran once. The synthetic cases processed 128 prompt tokens after a zero-filled KV history.

At `a8d87704`, single-token decode uses the same fusion with DP4A and 2 KiB of LDS. Without a draft, the four code prompts at 96 tokens each measured 37.07 → 37.35 tokens/s against `b3df1bd2` and 37.75 → 38.00 with HIP graphs. Each configuration ran once after warmup. All 768 IDs matched. A separate DFlash check at widths 7 and 15 matched the original `8aa525bd` build on 1,536 IDs, proposal counts and initial logits.

## Compare with llama.cpp

Use a separate [llama.cpp checkout](https://github.com/ggml-org/llama.cpp/tree/e922afc6eaafefa3aafe1ef5a806643171b46841) at the revision below. Tintero uses it only for comparison. Run the commands in the same shell as the download commands.

```sh
ref=third_party/llama-glimmer
git init "$ref"
git -C "$ref" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git e922afc6eaafefa3aafe1ef5a806643171b46841
git -C "$ref" checkout --detach FETCH_HEAD
cmake -S "$ref" -B "$ref/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$ref/build" --target llama-server -j4
bin="$PWD/$ref/build/bin"
c++ -std=c++17 -I"$ref/include" -I"$ref/ggml/include" tests/glimmer_logits.cpp -L"$bin" -Wl,-rpath,"$bin" -lllama -o build/glimmer-reference
python3 tools/glimmer_check.py "models/$model" --reference build/glimmer-reference --draft "models/$draft" --long
python3 tintero.py glimmer "models/$model" --bench --server "$bin/llama-server" --save reference.json
for width in 7 15; do
    python3 tintero.py glimmer "models/$model" --bench --server "$bin/llama-server" --draft "models/$draft" --width "$width" --save "reference-draft-$width.json"
done
```

The parity check compares all 202,048 next-token logits. It reports the highest-scoring token, cosine similarity and largest absolute error for each input. It also checks 32 greedy tokens per input with and without speculation. The optional long case crosses the local attention window.

## L4 results

One NVIDIA L4 with 23,034 MiB, driver 580.82.07, CUDA 13.0.88 and an 8,192-token context. One warmed run per configuration after both builds finished. The two engines received identical prompt IDs (633 tokens total) and generated 768 tokens per run. Timings exclude loading the models. Total time is the sum of input processing and generation across all four cases.

| Engine | Proposals | Prompt tokens/s | Decode tokens/s | Accepted / offered | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tintero | 0 | 528.89 | 16.09 | — | 48.68 |
| llama.cpp | 0 | 543.44 | 15.73 | — | 49.72 |
| Tintero | 7 | 530.27 | 44.85 | 538 / 1,542 | 18.23 |
| llama.cpp | 7 | 549.30 | 40.38 | 536 / 1,580 | 20.07 |
| Tintero | 15 | 560.41 | 51.26 | 576 / 2,673 | 16.03 |
| llama.cpp | 15 | 558.45 | 38.26 | 552 / 3,099 | 21.10 |

Tintero verifies a tree, while llama.cpp verifies a linear sequence. The proposal count in both cases is an upper bound per step. The previous Tintero engine at `a0e894a5` measured 13.69 tokens/s alone and 19.62 with seven linear proposals in an earlier L4 session. All three current Tintero runs reproduced the original 768 greedy tokens exactly. Sequences can differ across engines.

The separate logit comparison matched the highest-scoring token for all seven inputs. The lowest cosine similarity was 0.999603 and the largest absolute difference was 1.16066, both on the 2,226-token case. With and without speculation, Tintero also matched all 224 generated tokens in this check. These tests cover one local window wrap. They do not establish full-context accuracy or capacity.

A second set of prompts in Go, C++, Java and JavaScript was held out during tuning. Each produced 128 tokens. With 15 proposals Tintero generated 57.66 tokens/s and matched all 512 of its greedy tokens. On the same inputs llama.cpp generated 40.96 tokens/s with seven proposals and 39.42 with 15. Workload and draft acceptance affect the results.
