# NemoChonk MTP on Intel Arc Pro B50

This experimental Linux path runs the DMix-Q2_K target on a Radeon AI PRO R9700 (gfx1201) and the separate [Unsloth Q8_0 MTP head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429) on an Intel Arc Pro B50. Keep `NEMO_MTP_B50` unset for ordinary HIP decode. The target GGUF alone does not include this head.

## Build and launch

Follow the [HIP build](README.md#radeon-ai-pro-r9700-hip) first. Use a separate build directory for oneAPI. Keep the two executables together. The HIP engine resolves the worker relative to its own executable. Select the R9700 with `ROCR_VISIBLE_DEVICES` and set `GGUF` to the DMix-Q2_K file. Run on an idle pair of GPUs.

Download the [head file](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) into `models/`. Its size is 3,530,492,736 bytes.

```bash
cmake --build build-hip --target tintero nemochonk_mtp_check
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-b50 -G Ninja -DCMAKE_CXX_COMPILER=icpx \
  -DTINTERO_ENABLE_SYCL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-b50 --target nemo-mtp-b50
cp build-b50/nemo-mtp-b50 build-hip/
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu SYCL_CACHE_PERSISTENT=1
sycl-ls
head="$PWD/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
printf '%s  %s\n' 634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce "$head" | sha256sum -c -
NEMO_MTP_B50="$head" NEMO_MTP_STEPS=1 NEMO_MTP_OVERLAP=auto python3 -m serve.server --engine tintero \
  --config docs/nemochonk/dmix-hip.json --model "$GGUF" --host 127.0.0.1 --port 8085
```

Set `NEMO_MTP_STEPS` to `1` (default), `2` or `3`. Both context and chunk size must exceed the selected depth. Rebuild both binaries for overlap. With the head disabled, the draft settings have no effect.

The head has Q8_0 projections and MXFP4 routed experts. The worker expands the expert weights once into FP16 and keeps the entire head resident. A 4,096-position run reported 7.81 GiB resident in the B50 driver's process counters. Each step adds a 30.19 MiB recurrent checkpoint and a 1 MiB logits row on the R9700, before driver and graph overhead. The [325 Ki capacity measurement](R9700_PROFILE.md#long-context-memory-and-verification) applies to plain HIP. Test available memory again before increasing context with MTP.

## Vocabulary projection

`NEMO_MTP_VOCAB=shortlist` (default) keeps the original Q8_0 output matrix and adds a 384 MiB packed copy on the B50. The worker rounds each block of 32 weights to signed four-bit values once during loading. Each prediction quantizes the query to signed bytes per block and uses integer dot products to score 262,144 IDs. Each of 2,048 groups selects one candidate from 128 interleaved IDs. The worker rescores those candidates with the original Q8_0 weights and FP32 query, breaking ties by lowest ID.

The shortlist can omit the best Q8_0 draft. Set `NEMO_MTP_VOCAB=q8` to score every ID with the original weights and skip the packed copy. Both modes use the same HIP target for every emitted token.

## Verification

The [worker](../../src/nemochonk/mtp_b50.cpp) receives the current token and previous normalized target state at each position. The initial state is zero. Only the key, value and index cache need updating during prompt ingestion. The worker overlaps these updates with later HIP chunks. For prefixes longer than 2,048 positions, it scores index keys on the B50 and selects the top positions on the host. A private Unix socket carries the inputs and the complete list of proposals.

### Chaining and rollback

The B50 runs the same trained head recursively. Each step after the first uses the previous predicted token and normalized head output on the device. Only the R9700 samples tokens. Its verification window contains the last emitted token followed by up to three drafts. Each row is sampled in order using the same RNG, penalties, logit biases and reasoning budget as ordinary decode. With unbiased greedy sampling, the GPU computes the winning IDs directly, avoiding a 1 MiB host transfer per vocabulary row.

The first disagreement ends verification. The R9700 restores the convolution and GDP checkpoint just after the accepted prefix and emits the target correction. If all drafts agree, the last target row supplies the next token. The next update overwrites speculative B50 cache entries with target states. The prompt checkpoint stays independent. The engine clips draft depth near the output limit. A stop token ends the request even in the middle of a window.

### Overlap during decode

Set `NEMO_MTP_OVERLAP=1` to enable speculative work on the B50 while the R9700 verifies a window. With the default `0`, the worker waits for the next update. The private worker handshake advertises overlap with `-4`. A negative depth requests two replies. The first contains the current drafts. The second predicts the next anchor and its drafts. HIP starts verifying after the first reply. The client drains the second before checking stop conditions, including cancellation.

The next window is usable only when every draft and the next anchor match the target. Otherwise the engine discards the extra predictions. The next worker update repairs speculative KV entries with all target states since the previous update. Lookahead stops when the output budget cannot fit both windows. `NEMO_MTP_STATS=1` reports reused and launched windows to stderr, plus eligible launches skipped by the policy. The public `DONE` counters only include drafts submitted to HIP.

### Adaptive overlap

`NEMO_MTP_OVERLAP=auto` chooses whether to request the extra prediction window at each verification step. The [policy](../../src/nemochonk/mtp_overlap.hpp) resets for every request, including prefix replay. It leaves the draft depth, verification, sampling and rollback unchanged.

- Start with lookahead enabled. Pause it after six consecutive extra predictions fail to produce a reusable window. A verification without an extra prediction does not count as a miss.
- During serial execution, two consecutive windows with all drafts accepted allow a new attempt.
- Beyond 4,096 visible positions, a new attempt needs room for 16 full windows. This means at least 32, 48 or 64 remaining output tokens for depths one, two or three. A chain that already produced a usable window can continue across that boundary until it hits the miss limit.

These are deterministic heuristics for the tested R9700 and B50. The output budget is the remaining request limit. The engine cannot predict an early stop. Use `0` or `1` to force either strategy.

### Acceptance-based drafting

Set `NEMO_MTP_POLICY=auto` alongside `NEMO_MTP_B50` to let the R9700 pause and retry drafting during decode. `NEMO_MTP_POLICY=always` is the default when a head is loaded. The independent `NEMO_MTP_OVERLAP` setting controls lookahead while drafting is active. The B50 stays resident and still ingests the prompt. Leave `NEMO_MTP_B50` unset to run entirely on the R9700.

The [policy](../../src/nemochonk/mtp_overlap.hpp) starts fresh on every request, including a prefix replay. It divides accepted tokens by all proposals submitted for verification, including rejected suffixes. It ignores unused lookahead predictions and wall-clock timings.

- Probe for eight verification windows. Pause early if the first four windows have zero hits. The minimum acceptance rate is 50% through 16,384 visible positions and 62.5% beyond that point.
- After a successful probe, evaluate successive groups of 16 windows. Pause after two consecutive groups below the threshold or one group below 37.5%.
- Run 32 single-token steps before retrying. Failed probes double this interval up to 128 steps. A successful probe resets it to 32. If fewer than nine output positions would remain, finish on the R9700.

Before switching, the engine drains any lookahead reply, rolls back rejected proposals and drops the predicted next window. When a retry fits, single-token decode retains normalized states. The next update sends the missing tokens and states together to repair the B50 cache. The target still owns sampling, RNG consumption, history and stop decisions. Set `NEMO_MTP_STATS=1` to log pauses, skipped draft opportunities, retries and acceptance counts.

To compare against plain HIP and continuous drafting, run the following after the [build](#build-and-launch). The seeded stress case biases sampling toward 32 unrelated IDs to exercise pauses and retries. Its throughput is specific to that artificial distribution.

```bash
NEMO_MTP_STATS=1 python3 tools/nemochonk/bench_mtp.py "$GGUF" --exe build-hip/tintero \
  --head "$head" --steps 1 3 --throughput --adaptive --check-policy --out policy.jsonl
```

On 2026-12-20 the command above reproduced all 1,735 target IDs and stop reasons across 26 requests with both policies and both draft depths. Each configuration ran in one process with an 8,192-position context. Rates exclude prefill and the first output token.

| Decode workload | R9700 alone | One continuous | One adaptive | Three continuous | Three adaptive |
| --- | ---: | ---: | ---: | ---: | ---: |
| 16 standard requests, tok/s | 101.85 | 121.28 | 119.12 | 73.36 | 76.92 |
| 8 sampling and prefix checks, tok/s | 99.63 | 88.77 | 98.19 | 45.39 | 72.05 |
| 2 low-acceptance stress passes, tok/s | 97.86 | 76.03 | 94.39 | 38.36 | 71.70 |

With one draft, each stress pass submitted 64 proposals instead of 157, paused three times and retried twice. The policy also paused prematurely on some short code prompts. Continuous drafting was 1.8% faster on the standard suite. Extending an ambiguous initial sample to 16 windows reduced throughput to 118.94 tok/s on that suite and 96.05 tok/s on the sampling checks, so we retained the eight-window probe.

For the [64 Ki workloads](#long-prompts), we compared adaptive drafting with the continuous runs from `5c7f0f00`. Both used adaptive lookahead, a single draft, 512-token chunks and 256,000 positions reserved. All IDs and stop reasons matched on every pass.

| Workload | Continuous tok/s | Adaptive tok/s | Adaptive behavior per pass |
| --- | ---: | ---: | --- |
| Retrieval, 11 passes of 29 IDs | 88.08 | 89.69 | Accepted 4 of 8, then ran 16 target steps |
| Code, 3 passes of 192 IDs | 103.02 | 102.91 | Accepted 82 of 109, stayed active |

Retrieval was still faster on the [standalone target](#long-prompts) at 93.69 tok/s. The initial probe costs time even when it correctly suspends drafting. An earlier policy that paused after a single weak group interrupted code generation for 32 steps and delivered 99.92 tok/s. We used those runs to tune the policy, so these results describe the tested prompts.

### HIP Graphs

Resident gfx1201 targets cache separate graphs by window width and [visible position range](R9700_PROFILE.md#hip-graphs-through-250-ki-positions) from 32 through 256,000 positions. Each replay receives the actual positions alongside the embeddings. Verification graphs cover the transformer, checkpoints, vocabulary projection and greedy selection. Short final windows, windows crossing into sparse attention, and positions outside the graph ranges use direct launches. Convolution runs one sample at a time to preserve FP32 rounding. Set `NEMO_HIP_GRAPHS=0` to disable capture and replay.

The native handshake reports `gpus=2` and the requested depth in `mtp`. The two fields after the stop reason in `DONE` count accepted and proposed tokens. Proposed tokens include any discarded suffix. Any worker startup or protocol failure raises an error. Remove `NEMO_MTP_B50` and restart to use the target alone.

## Asynchronous prefill

When MTP is enabled, the [HIP engine](../../src/nemochonk/engine_hip.cu) queues a copy of each chunk's normalized FP32 states into pinned host memory and records an event. It submits the next chunk before waiting for that event. The CPU can then send the completed states to the B50 while the R9700 computes the next chunk. The same HIP stream orders all reads and writes of the device workspace.

The host slot holds one chunk plus one carry row, about 6 MiB at 512 tokens. Row zero supplies the state preceding the first token. The last row becomes the carry for the next chunk, prefix extension or decode. The socket takes a copy before the slot is reused. The [client](../../src/nemochonk/mtp_client.hpp) allows one outstanding KV update and drains the final acknowledgment before timing decode, including on cancellation. A single-chunk prompt still pays for the final update. The SYCL worker, wire format and decode overlap settings are unchanged.

On 2026-12-20 we compared against `ef3f5a95` with resident DMix-Q2_K weights, 512-token chunks, HIP graphs and a single B50 draft. Both [long prompts](#long-prompts) used a fresh 65,536-token prefix with 256,000 positions reserved. The [short suite](#reproduce) sums prefill times across 16 requests. The long measurements exclude prefix replays.

| Prefill workload | Previous | Asynchronous | Time saved |
| --- | ---: | ---: | ---: |
| 64 Ki retrieval, adaptive | 54.81 s | 51.61 s | 3.20 s |
| 64 Ki code, adaptive | 54.99 s | 52.00 s | 3.00 s |
| Short suite, adaptive | 17.22 s | 16.32 s | 0.90 s |
| Short suite, fixed | 17.17 s | 16.30 s | 0.87 s |

For code, all three passes matched 192 IDs and the length stop. The R9700 accepted 82 of 109 B50 proposals per pass. Across 573 decode steps, adaptive MTP delivered 103.02 tok/s against 94.16 tok/s for plain HIP. The first request including prefill took 53.85 s and 53.83 s respectively. Treat these as a tie given one fresh run per configuration. Each full-prefix replay saved about 173 ms with MTP. Drafting remains opt-in.

Both short runs reproduced all 1,078 IDs, stop reasons and per-request acceptance counts. Adaptive decode reached 121.03 tok/s and fixed overlap reached 121.25 tok/s. All eleven retrieval passes matched 29 output IDs each, with 110 of 198 proposals accepted in total. The eight sampling cases matched all 273 IDs and stop reasons against plain HIP at depths one and three.

The [target check](../../tools/nemochonk/check_mtp.cpp) compared the shifted state stream, final carry and prompt logits bitwise with synchronous readback for 12 prefix lengths from 1 to 4,080, including 511, 512 and 513. It also checked 288 verification rows. An integration run extended a 512-token prefix to 1,537 tokens, cancelled a later prefill after the first progress message and verified fresh generation and full replay in the same process.

## Two-row verification on gfx1201

The [target](../../src/nemochonk/engine_hip.cu) verifies the anchor and one proposal together. Both rows share unpacked Q6_K and Q8_0 weights and FP32 router reads. They keep separate accumulators, expert lists, normalization factors and causal attention bounds. IQ kernels use the input belonging to each group of ten routes. The two index selectors reuse the idle vocabulary workspace. The convolution still consumes one sample at a time and saves the anchor history before processing the draft. Ordinary two-token prefill keeps its original path.

On 2026-12-20 we compared against `d1306cc8` with resident DMix-Q2_K weights, 512-token chunks and HIP graphs. For an isolated measurement, we saved a 512-token prefix in a 4,096-position context and passed the next 512 forced IDs to `verify_greedy` in 256 pairs. We restored the prefix for each pass, excluded the first pass and averaged three timed passes. This includes returning both normalized states and winners to the host. The B50 was idle. Mean latency fell from **16.59 to 11.49 ms per pair** (30.8%). All 512 winners matched across builds and repetitions.

With the B50 drafting one token, the [16-request suite](R9700_PROFILE.md#reproduce-the-comparison) gave the following results. Each mode used one process. Rates use 1,062 decode steps, excluding the first ID of each response.

| Mode | Previous tok/s | New tok/s | Accepted / proposed | Prefill + decode |
| --- | ---: | ---: | ---: | ---: |
| R9700 alone | 102.40 | 102.06 | — | 26.44 s |
| Fixed overlap | 90.33 | 121.35 | 444 / 619 | 25.92 s |
| Adaptive overlap | 90.32 | 121.17 | 446 / 617 | 25.98 s |

Fixed overlap improved decode by 18.9% over the new standalone target. It added 1.13 s to prefill and saved 1.65 s in decode. Both overlap modes reproduced all 1,078 emitted IDs, stop reasons and per-request acceptance counts from the previous runs. Prefix replay and switching between greedy selection and full logits also passed. The [forced-window test](../../tools/nemochonk/check_mtp.cpp) matched all 144 vocabulary rows across six prefix lengths, including rejection and acceptance.

### Long prompts

The [64 Ki retrieval control](R9700_PROFILE.md#reproduce-the-repeated-decode-profile) reserved 256,000 positions and populated 65,536. We ran one fresh generation and ten full-prefix replays. Every pass matched the previous 29 IDs and stop reason. These are 11 repetitions of the same 28 decode steps. Adaptive MTP rose from 68.53 to 87.80 tok/s with the same 110 of 198 proposals accepted. Plain HIP reached 93.69 tok/s. Fresh prefill took 54.81 s with the B50 and 51.95 s without it.

For a longer response, we replaced the last 29 IDs of the same prompt with the encoded newline, [code instruction](../../tools/nemochonk/bench.py) and `[/INST]`. We capped output at 192 tokens and used three passes per mode. The outputs and length stops matched on every pass. Adaptive overlap accepted 82 of 109 proposals per pass. Across 573 decode steps, it reached **102.89 tok/s** against **93.67 tok/s** on the target alone. With a cached prefix it saved about 175 ms per response. On a fresh prefix, prefill plus decode took 56.86 s with MTP and 53.98 s without it.

These measurements predate [asynchronous prefill](#asynchronous-prefill). The two examples have different acceptance rates, so prompt length alone cannot predict a decode speedup.

The [full-context test](R9700_PROFILE.md#reproduce-long-graph-verification) separately filled the cache through 256,000 positions. At six checkpoints, direct two-row verification matched single- and four-row graphs. The test also rejected a changed proposal in each window width and checked subsequent logits. Across 132 row comparisons, all 34,603,008 FP32 logits matched bitwise, along with 48 normalized states for the draft worker and 96 greedy winners. This test runs the target alone. The [HIP tests](../../tests/nemochonk_cuda_test.cu) separately exercised two-row graph replay with changing causal bounds, tied index scores and distinct expert lists.

## After Q6_K residual fusion

On 2026-12-20 we retested the B50 with the [optimized R9700 target](R9700_PROFILE.md#q6_k-residual-writes-and-expert-normalization) before extending the single-token kernels to two-row verification. Plain decode was fastest at that revision.

| Workload | Target alone tok/s | Fixed overlap tok/s | Adaptive overlap tok/s | Adaptive accepted / proposed |
| --- | ---: | ---: | ---: | ---: |
| 16 greedy requests, 4,096 context | 102.40 | 90.33 | 90.32 | 446 / 617 |
| 65,536 input tokens, 256,000 context | 94.20 | Unmeasured | 68.53 | 110 / 198 |

All runs used the same target executable, resident DMix-Q2_K weights, 512-token chunks and HIP graphs. Each B50 run used one draft token with the default shortlist. Fixed overlap accepted 444 of 619 proposals on the short suite. Both overlap modes matched the 1,078 target IDs and stop reasons. Both also passed the additional prefix checks outside the timed suite. At 64 Ki, adaptive overlap matched all 29 IDs and the stop reason on each of 11 passes over the same prompt. Prefill took 51.76 seconds on the R9700 alone and 54.89 seconds with drafting. Each configuration used one process. These results cover a 64 Ki prefix with space reserved for 250 Ki total positions.

For the short suite, rerun the [boundary comparison](R9700_PROFILE.md#reproduce-the-comparison) with `--check-prefix` and the plain run as reference, setting `NEMO_MTP_B50` to the head, `NEMO_MTP_STEPS=1` and `NEMO_MTP_OVERLAP` to `1` or `auto`. For the 64 Ki adaptive run, use the uninstrumented control function from [profile_hip.py](../../tools/nemochonk/profile_hip.py) with the same inputs as the [repeated profile](R9700_PROFILE.md#reproduce-the-repeated-decode-profile). The profiler CLI itself requires plain HIP.

## Adaptive measurements

The one-step adaptive run matched the 1,735 output IDs and stop reasons of the plain HIP control across 27 requests. It launched 829 extra windows, down 18.5% from 1,017 with fixed overlap. That measures lookahead requests only. We did not measure energy use. Aggregate decode was 0.3% below fixed overlap. The largest gain over fixed overlap came from serial verification on the short response to the 8,160-token input.

| Decode workload | HIP alone | Serial | Fixed overlap | Adaptive |
| --- | ---: | ---: | ---: | ---: |
| Original 16 greedy requests | 80.78 | 80.81 | 90.28 | 90.12 |
| 4,064 input tokens, 128 generated | 74.00 | 78.33 | 92.18 | 92.13 |
| 6,144 and 8,064 input tokens, 128 generated each | 73.02 | 71.62 | 77.64 | 76.59 |
| 8,160 input tokens and replay, 29 generated each | 73.86 | 77.57 | 70.51 | 77.51 |
| All 27, including sampling and generation controls | 78.76 | 76.43 | 83.82 | 83.59 |

Adaptive depths two and three also matched all 1,735 IDs and stop reasons. They reached 73.95 and 65.52 tokens/s respectively across all 27 requests, compared with 83.59 for one proposal.

Rates in tokens/s divide total decode steps by total decode time. They exclude prefill and each first token. Hardware and model settings match the shortlist tests below. The plain control used `c96b88eb`. We measured serial and fixed overlap during tuning, then reran the revised policy on the same inputs. These are single runs on the tuning suite. Small differences may reflect run-to-run variation.

## Shortlist and overlap measurements

The fastest decode in the earlier shortlist comparison used one proposal and fixed overlap. It reached **90.74 tok/s** on the 16 greedy requests, 12.1% above plain HIP (80.97 tok/s) and 24.9% above the original Q8_0 one-step implementation. Prefill dropped from 978.53 to 917.52 tok/s. For long prompts with short responses, prompt ingestion can outweigh the decode savings.

| Depth | Previous Q8 tok/s | Shortlist tok/s | With overlap tok/s | Serial hits / offered | Overlap hits / offered | Windows reused / launched |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 72.67 | 80.72 | 90.74 | 460 / 603 | 444 / 619 | 313 / 610 |
| 2 | 66.97 | 76.44 | 82.58 | 593 / 937 | 581 / 959 | 122 / 348 |
| 3 | 60.38 | 71.21 | 73.43 | 653 / 1221 | 637 / 1273 | 81 / 332 |

All runs used HIP Graphs, DMix-Q2_K, 512-token chunks and 8,192 context positions. The previous Q8 column comes from the earlier run at `74a9d24f`. The new runs measured plain HIP followed by each depth in ascending order, serial first. We then repeated depth one with continuous lookahead, which replaced the initial 86.67 tok/s result in the table. On a hit, the worker refreshes the chain from the latest target states during verification. The refreshed first draft must agree with the reused draft before another window can be used. Depths two and three refresh after the reused window. Each number represents one suite. The 1,078 greedy outputs include the first token of each request, which is excluded from decode throughput.

The separate 8,160-token input and its prefix replay generated 29 tokens each. Plain HIP reached 73.90 tok/s across the two decode phases. One serial proposal reached 77.51 tok/s and one with overlap reached 70.93 tok/s. These short outputs provide limited evidence for long contexts.

Every configuration matched all 1,351 output IDs and stop reasons across 24 requests against plain HIP. The three serial shortlist runs retained the earlier Q8 acceptance counts. The [isolated B50 check](../../tools/nemochonk/check_b50.py) measured 6.240 ms/step with full Q8 and 3.762 ms/step with shortlisting over 180 timed steps on synthetic inputs. All 199 first-reply draft IDs matched, including warmup. This agreement is workload-dependent. Only the target decides what to emit.

## Earlier chained verification at `74a9d24f`

We used one build for the R9700 and B50 with DMix-Q2_K, 512-token chunks, 8,192 context positions and all experts resident. Plain HIP with graphs reached **80.53 tok/s**. The table covers the same 16 greedy requests (1,078 output tokens) in every mode. Rates divide all decode steps by total decode time, excluding startup, prefill and each first token. Capture time is included when incurred during decode.

| Draft depth | Direct tok/s | Graphs tok/s | Graph throughput change | Accepted / offered | Acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 70.69 | 72.67 | 2.8% | 460 / 603 | 76.3% |
| 2 | 65.67 | 66.97 | 2.0% | 593 / 937 | 63.3% |
| 3 | 59.48 | 60.38 | 1.5% | 653 / 1,221 | 53.5% |

For each depth the direct run disables all HIP graphs and retains the same chained worker, row projections and GPU greedy selection. The graph run came first. We ran depths 2, 3 and 1 in that order. These are aggregate measurements from one suite per configuration. Variation between runs can affect small differences.

Every MTP graph run matched all IDs and stop reasons across 24 requests (1,351 output tokens per depth), including the eight sampling and reuse checks below. Each direct run repeated the 16 greedy requests and matched all IDs, stop reasons and per-request acceptance counters. The plain greedy control also matched the saved IDs and stop reasons from the previous single-step revision. The forced tests exercised rejection at every index and full acceptance for each depth. All 216 vocabulary rows (56,623,104 finite FP32 logits) matched single-token decode byte for byte. Both HIP CTests and five Python tests passed. The HTTP smoke suite passed with three proposals.

Plain HIP was fastest in that run. With MTP enabled, one step gave the best throughput. The third step produced 284 additional proposals and only 60 additional accepted tokens compared with two steps. The extra sequential B50 predictions and wider verification windows cost more time than those hits saved.

## Original single-step measurements at 4ca53b68

On the R9700 with ROCm 10.0 and B50 with oneAPI 2026.2, both runs used the same target executable, 512-token chunks, a 4,096-position context and all 14,336 expert pairs resident. The MTP run came first. The table aggregates tokens over elapsed time, excluding startup and the first token of each response from decode. The standard subset covers arithmetic, JSON, code and retrieval over two rounds. The boundary prompts have 2,046 through 2,049 or 4,032 tokens.

| Inputs | Plain prefill tok/s | MTP prefill tok/s | Plain decode tok/s | MTP decode tok/s | Accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 16 requests | 965.77 | 913.04 | 80.48 | 68.64 | 460 / 603 |
| Standard subset | 914.97 | 862.59 | 82.33 | 70.08 | 300 / 398 |
| 2,713 tokens | 950.06 | 906.51 | 76.86 | 60.07 | 16 / 26 |
| Boundary prompts | 985.34 | 936.74 | 77.35 | 66.89 | 139 / 173 |

Acceptance was 76.3%. Decode throughput fell by 14.7%. The worker waits for the target state before proposing, then the target waits for that proposal before verifying two rows. The added work exceeded the savings from accepted drafts. Plain HIP remains the default.

All 1,078 greedy output IDs and stop reasons matched the same executable with MTP disabled and the saved plain HIP run from before this change. Restoring the 2,713-token prompt reproduced its 22 outputs. There were no expert uploads during timed requests. The forced check compared 48 full vocabulary rows, or 12,582,912 finite FP32 logits, byte for byte against single-token decode, with no mismatches.

An additional eight requests matched 273 output IDs and stop reasons against the original `acc46de8` build. They covered one- and two-token caps, seeded sampling with penalties, a reasoning budget with logit bias, a custom stop, prefix extension, an 8,160-token input and its replay. The total is 1,351 IDs across 24 paired requests. That run covered up to 8,192 positions. Both HIP CTests and five Python tests passed. The HTTP service also passed all eight smoke checks with MTP enabled.

## Reproduce

Stop the test server first. Use the same binary for the plain and MTP runs, or point `BASE` at a previous HIP executable to verify a revision change. The [paired suite](../../tools/nemochonk/bench_splitkv.py) checks greedy IDs and stop reasons. The [sampling suite](../../tools/nemochonk/bench_mtp.py) checks generation controls and prefix reuse. The [target check](../../tools/nemochonk/check_mtp.cpp) forces both acceptance and rejection and compares every FP32 logit to single-token decode.

```bash
out=$(mktemp -d)
unset NEMO_MTP_B50 NEMO_MTP_STEPS NEMO_MTP_VOCAB NEMO_MTP_OVERLAP NEMO_HIP_GRAPHS
BASE=${BASE:-build-hip/tintero}
python3 tools/nemochonk/check_b50.py "$head" --exe build-hip/nemo-mtp-b50
NEMO_MTP_STATS=1 python3 tools/nemochonk/bench_mtp.py "$GGUF" --baseline "$BASE" --exe build-hip/tintero --head "$head" \
  --steps 1 2 3 --throughput --extended --adaptive --compare-overlap --out "$out/paired.jsonl"
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe "$BASE" --boundaries --out "$out/base.jsonl"
python3 - "$out/base.jsonl" >"$out/cases.txt" <<'PY'
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    if not r["iteration"] and r["case"] in {"code", "sparse", "ctx2046"}:
        print(len(r["ids"]), *r["ids"], *r["output"][:8])
PY
for steps in 1 2 3; do
  build-hip/nemochonk_mtp_check "$GGUF" "$steps" <"$out/cases.txt"
done
```
