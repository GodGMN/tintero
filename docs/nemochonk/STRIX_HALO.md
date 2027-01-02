# Mistral 5 Nano on Radeon 8060S

The [1 Mi preset](dmix-hip-1m.json) reserves 1,048,576 positions for the formatted input, reasoning and answer together. It uses one active sequence, low reasoning effort and greedy sampling. The settings below target Python generation and editing with resident weights on a 128 GB Ryzen AI Max+ 395 system running Linux.

## Build and run

Use the [DMix-Q2_K file](README.md) and the separate [Q8_0 MTP head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf). The worker is an optional build target. Keep it beside the engine. Both processes run on the same GPU.

```sh
cmake -S . -B build-hip -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DCMAKE_PREFIX_PATH=/opt/rocm -DTINTERO_BUILD_TESTS=ON
cmake --build build-hip --target tintero nemo-mtp-hip
GGUF="$PWD/models/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf"
head="$PWD/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
printf '%s  %s\n' 634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce "$head" | sha256sum -c -
unset NEMO_MTP_B50 NEMO_MTP_OVERLAP NEMO_MTP_POLICY
export NEMO_MTP_HIP="$head" NEMO_MTP_STEPS=3 NEMO_MTP_HIP_ROWS=16384
export NEMO_MTP_RECENT=2048 NEMO_MTP_MIN_GAP=2.5
export TINTERO_NEMOCHONK_SPEC=1 TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT=3 TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH=6
python3 -m serve.server --engine tintero --config docs/nemochonk/dmix-hip-1m.json --model "$GGUF"
```

Check for `ctx=1048576`, `experts/layer=512` and `mode=resident` on startup. The target KV uses 10 GiB and the draft KV adds 1.25 GiB at this capacity. The 25,008 MiB expert cache, dense weights, draft weights, recurrent snapshots and scratch space are additional. For plain decode unset both `NEMO_MTP_HIP` and `TINTERO_NEMOCHONK_SPEC`. With only the latter enabled the engine can still propose tokens from the current text.

## DMix coding on gfx1151

The [128 Ki coding preset](dmix-hip-code-gfx1151.json) expects the two files named above in `models/`. Start from the repository root with both executables in `build-hip/`. It targets one greedy request at a time.

```sh
unset NEMO_MTP_B50 NEMO_MTP_OVERLAP NEMO_MTP_POLICY
python3 -m serve.server --engine tintero --config docs/nemochonk/dmix-hip-code-gfx1151.json --model "$GGUF"
```

The preset uses five draft steps, a gap threshold of 3.5, a 32,768-row shortlist, 2,048 recent tokens and up to seven suffix tokens after an eight-token match. The HIP worker reads `NEMO_MTP_FUSED=1` to normalize and quantize both input halves directly, group the KV and index projections, and reuse the predicted ID and hidden state on the device. Set it to `0` for the original worker. This switch is independent of the target kernels.

On gfx1151 the target can process up to 2,048 prompt tokens per chunk. Larger chunks need more temporary memory. The client splits each chunk into at most 512 rows per worker message and pairs each ID with the preceding hidden state. Other GPUs retain the 512-token ceiling. Omitting `--chunk` still selects 128.

To compare the worker replies and run the standalone coding harness with these settings, use a fresh shell from the repository root with `GGUF` and `head` set as above. Stop the server first.

```sh
export GPU_MAX_HW_QUEUES=1 NEMO_MTP_HIP="$head" NEMO_MTP_FUSED=1
export NEMO_MTP_STEPS=5 NEMO_MTP_MIN_GAP=3.5 NEMO_MTP_HIP_ROWS=32768
export NEMO_MTP_SHORTLIST=1 NEMO_MTP_RECENT=2048
export TINTERO_NEMOCHONK_SPEC=1 TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT=7
export TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH=8
python3 tools/nemochonk/check_hip_mtp.py "$head" --exe build-hip/nemo-mtp-hip
python3 tools/nemochonk/bench_coding.py "$GGUF" --exe build-hip/tintero \
  --context 131072 --chunk 2048 --limit 4096 --out coding.jsonl
```

## GSQ-RCO on HIP

The [GSQ preset](gsq-hip-1m.json) uses the original [ISTA-DASLab IQ2_XXS GGUF](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137). Use the same build, Q8_0 head and environment above. Replace the model and server command with the following.

```sh
GGUF="$PWD/models/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-IQ2_XXS.gguf"
printf '%s  %s\n' b989bc6f1353aae89e4678e8c46031fb3d699c4a245674e8d875a4c1f46b7906 "$GGUF" | sha256sum -c -
python3 -m serve.server --engine tintero --config docs/nemochonk/gsq-hip-1m.json --model "$GGUF"
```

This file mixes IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S across layers. The HIP loader also handles BF16 token embeddings and projections, FP32 residual mixing and the FP32 indexer projection. On gfx1151, dense IQ3 stays in the GGUF layout (98 or 110 bytes per 256 weights). During decode, a block shares the quantized input across 16 output rows for matrices up to 3072 columns wide. For routed layers with Q8_0 compression and a separate shared projection, the loader checks every FP32 router weight before storing it in BF16. If any low bits would be lost, the entire matrix stays in FP32. Routing still accumulates in FP32. On gfx1201, when the configured memory budget permits, the loader expands dense IQ3 to 136 bytes per block with the original levels and scales. Routed experts retain their on-disk representation and require 23,076 MiB when fully resident. The file stays unchanged.

## What changes the rate

* Wave32 matrix instructions handle prefill on gfx1151. The input fragments are replicated in both half-waves and each half reads alternating output rows. Decode groups dense projections and replays HIP graphs sized for the visible prefix and verification width.
* On gfx1151, eligible verification windows share dense Q6_K or Q8_0 weight reads across up to eight rows. Wider windows use less loop unrolling. When two routes select the same IQ expert, both consume one unpacked weight. The reduction order and the destination of each route stay fixed.
* On gfx1151 the recurrent kernel saves rollback states, applies the gate and RMS normalization and quantizes directly for projection. Resident IQ2_XXS and IQ2_XS expert up projections combine activation and Q8 quantization in the same verification kernel.
* Prompt chunks share keys across attention heads. A chunk crossing position 2,048 uses a contiguous causal prefix first and selected sparse indices for later queries. Recurrent tiles read three preceding samples directly, leaving only the first tile to update persistent history.
* The worker scores the first `NEMO_MTP_HIP_ROWS` output IDs (default 32768) and the last `NEMO_MTP_RECENT` IDs (default 0). Including recent tokens requires the full draft output matrix in memory. A positive `NEMO_MTP_MIN_GAP` ends a serial draft chain early if its top two **distinct** token logits differ by less than this value. The default 0 disables early exit.
* With greedy sampling and serial HIP drafting, a matching text suffix can supply the draft while the worker updates its KV. Otherwise the head predicts up to `NEMO_MTP_STEPS` tokens. The full target vocabulary decides every emitted token. On rejection the engine restores the corresponding recurrent and convolution states. The MTP path caches the last prompt only and accepts text input.

## Wide verification

HIP accepts up to 15 suffix tokens plus one target row. With a local HIP head and overlap disabled, `NEMO_MTP_STEPS` accepts 1 through 7. Rebuild both binaries together. Lookahead and the B50 worker still support at most three drafts. With serial HIP MTP and suffixes enabled, the engine first checks the committed text. If it needs a neural prediction, it temporarily indexes the predicted chain to look for a continuation, then restores the index before verification. Only target tokens enter the conversation. The default HIP suffix limit stays at three.

For a 16-row ceiling, set `TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT=15` before starting the server. With hybrid drafting, matches shorter than six tokens use at most four rows. Matches of six to eleven use up to eight. A direct match of at least twelve or a tracked edit that has rejoined the original text can use sixteen. Neural extensions still use at most eight rows. A neural chain shorter than three tokens can be extended to four rows including the anchor. The remaining generation budget and chunk size also bound verification. Larger windows need extra recurrent snapshots and scratch memory.

For GSQ code edits, set these variables after the build instructions above. The optional HIP shortlist scores groups of eight vocabulary rows with a two-bit approximation and rescores the winner of each group with the original Q8 head. Recent IDs bypass the filter. The approximation can change proposals and their confidence. The target still verifies every token. The row count must be divisible by eight with this option enabled.

```sh
export NEMO_MTP_STEPS=5 NEMO_MTP_MIN_GAP=3.5
export NEMO_MTP_HIP_ROWS=32768 NEMO_MTP_SHORTLIST=1
export TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT=15
export TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH=8
```

To reproduce the earlier five-step configuration, unset `NEMO_MTP_SHORTLIST`, set `NEMO_MTP_HIP_ROWS=16384` and set `TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT=7`.

When all experts fit on gfx1151 and the memory budget has room, the engine caches expanded IQ3 layer weights for prompt chunks of at least 128 tokens. This uses 1,111 MiB extra for GSQ. The output head and decode path keep the original layout.

Dense IQ prompt projections use Wave32 matrix instructions on gfx1151 and gfx1201. BF16 projections share weights across eight prompt rows. These paths also work with the default draft limit.

## Reproduce

Run the following in the same shell after stopping the server. Keep one model active at a time. The harness excludes warmup and arithmetic, then divides the total number of decode steps by the sum of first-to-last token intervals. It stores prompts, generated IDs, timing and stop reasons. Review generated code in isolation.

```sh
bench=tools/nemochonk/bench_coding.py
env -u NEMO_MTP_HIP -u TINTERO_NEMOCHONK_SPEC python3 "$bench" "$GGUF" \
  --exe build-hip/tintero --out plain.jsonl
python3 "$bench" "$GGUF" --exe build-hip/tintero --reference plain.jsonl --out draft.jsonl
python3 tools/nemochonk/bench_mtp.py "$GGUF" --exe build-hip/tintero --worker hip \
  --context 1048576 --head "$head" --steps 1 2 3 4 5 6 7 --out parity.jsonl
cmake --build build-hip --target nemochonk_graphs_check nemochonk_capacity_check
build-hip/nemochonk_graphs_check "$GGUF" --synthetic
build-hip/nemochonk_capacity_check "$GGUF"
```

Use `--files file1.txt file2.txt` to replace the six additional problems with editing prompts. The first Python task stays in both suites. For the official Strata HIP Halo engine use `--strata --exe /path/to/strata-nemochonk` with a supported GGUF and optionally `--dmtp5 "$head"`. Compare prompt IDs before comparing speeds across engines. Different quantizations and kernels can change the answers and their lengths.

The synthetic checks write deterministic KV rows directly. They exercise index selection, complete target logits, rollback and graph boundaries through 1,048,576 positions. They cannot establish retrieval quality, prefill time or sustained end-to-end throughput for an actual million-token request.

## Measurements on the 8060S

ROCm 7.2.1, Linux, gfx1151, 124 GiB reported system RAM. All runs used the full 1,048,576-position allocation, one active sequence, 512-token chunks and a 2,048-token generation limit. The editing suite contained five repository changes and the shared Python task `stable_unique`. The new-code suite included that same function and the six problems in `bench_coding.py`. The separate warmup and arithmetic requests are excluded. Both engines received identical token IDs per task. The two suites contained 10,073 and 488 prompt tokens respectively.

| Engine and weights | Edit tok/s | Passed | New code tok/s | Passed |
| --- | ---: | ---: | ---: | ---: |
| Tintero `6dd057ab`, DMix | 30.0 | 6/6 | 34.0 | 7/7 |
| Tintero fused decode, DMix, no drafts | 44.9 | 6/6 | 46.2 | 7/7 |
| Tintero `06a93bc2`, DMix, MTP and suffixes | 76.4 | 6/6 | 76.3 | 7/7 |
| Strata HIP Halo, GSQ IQ2_XXS, DMTP5 | 88.8 | 5/6 | 87.0 | 7/7 |
| Tintero `06a93bc2`, shared values, MTP and suffixes | 65.6 | 6/6 | 65.6 | 7/7 |
| Strata HIP Halo, shared values, DMTP5 | 68.3 | 5/6 | 62.4 | 6/7 |

The final Tintero and Strata rates are medians of two runs. For DMix, a minimum logit gap of 2.5 gave 76.46 and 76.43 tok/s in editing, and 76.30 and 76.34 on new functions. The earlier 1.8 setting gave 76.0 and 76.2 tok/s. The small difference may vary by task. Shared-weight and long-prompt checks used 1.8.

Earlier Tintero controls ran once per suite. The final DMix runs reproduced all 4,070 and 6,266 output IDs and stop reasons from the initial revision. Including time to the first token, those suites took 75.6 and 83.6 seconds, down from 206.0 and 187.7 seconds. Checks ran in isolated containers. The shared function appears twice, for 12 distinct tasks overall. These are small, workload-specific tests.

The [official Strata v0.2.47 HIP Halo binary](https://github.com/Niko1221/Strata/releases/download/v0.2.47/strata-nemochonk-0.1.99-linux-x86_64-hip-halo.tar.gz) (engine 0.1.99) rejected the DMix Q6_K output tensor. The native Strata run used [GSQ IQ2_XXS](https://huggingface.co/ISTA-DASLab/NemoChonk-Nano-95B-A7B-Preview-GSQ-RCO-GGUF/tree/e91443894077fb5c48c426c242fe05e277bf9137). For the second comparison we combined the AtomicChat IQ2_XXS trunk with the DMix routed experts. The only tensor representation difference between the two resulting files was lossless FP16 to FP32 widening of 72 small residual mixing matrices for Strata. The same Q8_0 head served both engines. Strata used `--dmtp5` and `NCX_W2_COLSKIP=0` to leave space for the head. With its default lookup drafting and no head, Strata achieved 66.3/60.8 tok/s on GSQ and 46.9/39.7 on the shared weights.

Strata's GSQ output failed a history edit. With shared weights and DMTP5, Strata reached the cap on the notes edit and the indentation function. Their tokens and time are included. Different outputs and lengths affect throughput even with matching weight values.

### Same-file GSQ comparison

Both engines loaded the GSQ file and Q8_0 head above. Tintero used the same speculation settings as DMix. Strata used DMTP5 with column skipping disabled. The rates below are medians of two Tintero runs and three Strata runs, including a repeat of both earlier Strata suites. The wall times include time to first token and exclude model loading.

| Engine | Edit tok/s | Edit time | Passed | New code tok/s | New code time | Passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tintero `524eb9ad` | 78.8 | 68.5 s | 4/6 | 82.9 | 43.3 s | 7/7 |
| Strata HIP Halo 0.1.99 | 89.4 | 52.6 s | 5/6 | 87.2 | 50.1 s | 7/7 |

The faster new-code completion time reflects different output lengths. Tintero generated 3,447 tokens and Strata generated 4,162. On editing they generated 3,103 and 3,339 respectively. Both missed the history change. Tintero also left Markdown delimiters inside the release summary. DMix remains the better tested choice for editing on this small suite.

Without speculation Tintero reached 47.2 and 49.1 tok/s respectively. Both speculative runs reproduced all 6,550 output IDs and stop reasons from plain greedy decoding. The synthetic graph check passed all 13 boundaries through 1,048,576 positions. This checks capacity and rollback with synthetic KV. The suite did not process a million-token prompt.

### Wide verification controls on GSQ

The same suites, model, head, context and generation limits were used for the following checks. Times include prompt processing and exclude model loading. The eight-row profile is the mean of two runs. Other rows here are single runs. The unrestricted Strata row is the earlier repeat from the same-file comparison.

| Engine and settings | Edit tok/s | Edit time | New code tok/s | New code time |
| --- | ---: | ---: | ---: | ---: |
| Strata, speculation disabled with `--spec 0` and no draft head | 52.1 | 79.3 s | 53.3 | 80.1 s |
| Strata DMTP5, `NCX_SPEC_MAXT=4 NCX_SPEC_WIDE_T=4` | 87.4 | 53.4 s | 86.8 | 50.3 s |
| Strata DMTP5, unrestricted | 89.4 | 52.6 s | 87.5 | 50.0 s |
| Tintero `e6825526`, four rows, six-token match | 79.0 | 61.7 s | 83.1 | 42.9 s |
| Tintero `e6825526`, eight rows, eight-token match | 81.3 | 60.7 s | 83.9 | 42.5 s |
| Tintero `e6825526`, up to sixteen rows, four-token match | 80.2 | 61.2 s | 82.5 | 43.2 s |

Restricting Strata to four rows reduced its editing rate by about 2 tok/s. Excluding long bursts from an unrestricted trace overstates this effect because the engine can draft again on the next cycle. Tintero's largest gain was in time to first token across the six edits, from 29.2 to 22.6 seconds. Both eight-row runs matched all 6,550 greedy output IDs and stop reasons. The expanded graph test compared logits and rollback through 1,048,576 positions with synthetic KV on both GSQ and DMix.

### Native IQ decode on Strix Halo

These single runs used the same prompts, settings and GGUF as the wide verification controls. Each rate counts decode steps after the first token. Times include prompt processing and exclude model loading. The Strata DMTP5 row is the unrestricted control above. The other Strata row is a repeat with speculation disabled.

| Engine and settings | Edit tok/s | Edit time | New code tok/s | New code time |
| --- | ---: | ---: | ---: | ---: |
| Tintero `723955bb`, no drafts | 47.30 | 88.15 s | 49.20 | 71.44 s |
| Tintero `b2af8c88`, no drafts | 52.49 | 83.36 s | 54.75 | 64.44 s |
| Strata HIP Halo 0.1.99, no drafts | 51.91 | 79.45 s | 53.25 | 80.47 s |
| Tintero `b2af8c88`, five steps, gap 2.5 | 81.71 | 62.42 s | 88.21 | 40.62 s |
| Tintero `b2af8c88`, five steps, gap 3.5 | 82.50 | 61.84 s | 88.12 | 40.66 s |
| Strata HIP Halo 0.1.99, DMTP5 | 89.41 | 52.65 s | 87.48 | 49.97 s |

The new Tintero runs reproduced all 6,550 output IDs and stop reasons from the previous greedy baseline. Tintero passed four edits and all seven new functions. Strata passed five edits and all seven new functions. Output lengths differ between engines.

The sum of first-token latencies for the six edits rose from 22.68 to 24.36 seconds without drafting. That cost also affects speculative runs. Compared with the earlier eight-row profile, five-step drafting saved time on new functions and took longer overall on edits. On edits at a gap of 3.5 Tintero emitted 2.56 tokens per 30.97 ms cycle compared with 2.74 per 30.66 ms for Strata. The small differences in rates should be checked again on other prompts.

### Tracked edits and draft shortlist

With the GSQ editing settings above, `39490417` reached 87.27 tok/s across the six edits (58.03 seconds including prompt processing) and 90.96 tok/s across the seven new functions (39.45 seconds). The previous five-step profile with gap 3.5 reached 82.50 and 88.12 tok/s. All runs used the same single-sequence setup. The final run matched all 6,550 greedy output IDs and stop reasons, including the failed notes and history edits.

An edit run with the same 32,768-row vocabulary and no shortlist reached 86.04 tok/s. A separate shortlist run reached 87.34 tok/s. The final run averaged 2.67 tokens per 30.59 ms cycle on edits. Strata DMTP5 averaged 2.74 per 30.66 ms. Summed time to first token was 22.54 seconds for Tintero and 15.37 seconds for Strata. The engines produced different continuations.

### Batched verification on Halo

With the same editing profile, `5f6c877c` saves each intermediate convolution history in the kernel that produces it. Extra waves in the same grid compute the BF16 decay and update projections. The shared IQ kernel specializes the 3,072-column input and processes two 256-column blocks per iteration. No new settings are required.

Two runs of the six edits reached 92.88 and 92.90 tok/s (55.88 and 55.95 seconds). The average cycle still emitted 2.67 tokens, now in 28.74 ms. Strata DMTP5 reached 89.41 and 88.78 tok/s (52.65 and 52.90 seconds). Tintero spent about 22.6 seconds before first tokens across the six requests, compared with 15.4 for Strata. The seven new functions reached 97.68 tok/s in one run (36.84 seconds), compared with 87.48 for Strata (49.97 seconds).

All 6,550 generated IDs and stop reasons matched Tintero's greedy control. Both engines passed all seven function checks. Tintero failed the notes and history edits and Strata failed history. Synthetic GSQ and DMix checks compared logits, greedy IDs and rollback up to 1,048,576 positions. These checks do not measure throughput at a full context.

### Longer prompts

Two additional edits included real source files before the requested change. Both used a 4,096-token output budget. At 32,768 input tokens the engine returned 3,106 tokens at 70.1 tok/s, compared with 43.9 without drafting. At 65,536 tokens it returned 916 at 73.2 tok/s, compared with 43.2. All output IDs matched the corresponding plain runs. Prompt processing took about 71 and 148 seconds with drafting.

On synthetic KV rows with plain greedy decoding, the final binary achieved 35.9 tok/s at 524,288 positions and 29.8 at 1,048,576 (median of six timed passes across two runs, each with a separate warmup). The generated IDs matched the original engine at all nine tested occupancies. The graph test compared complete logits, greedy IDs and rejected windows at 13 boundaries for both DMix and the shared weights. The 1 Mi capacity figure includes the output budget.
