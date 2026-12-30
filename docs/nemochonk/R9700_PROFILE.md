# NemoChonk on Radeon AI PRO R9700 · HIP profile

## Resident HIP comparison

Both builds ran the same 16 greedy requests on the R9700 with DMix-Q2_K, 4,096 positions, chunks of 512, all 14,336 expert pairs resident and MTP off. The baseline is the saved boundary run from the [Split-KV comparison](#comparison-against-phase-2). We replayed the same inputs on 2026-12-20 after merging `main` at `8fc83aac`.

| Metric | Resident baseline `c8768716` | Optimized `d69318de` | Change |
| --- | ---: | ---: | ---: |
| Prefill, tok/s | 277.28 | 1,226.58 | 4.42× |
| Decode, tok/s | 64.25 | 101.73 | 1.58× |
| Summed prefill + decode, seconds | 87.38 | 26.46 | −69.7% |

All 19,646 input IDs, 1,078 emitted IDs and 16 stop reasons matched. Both runs reported zero expert uploads and zero prefix reuse during measurement. We summed tokens and engine times across one process per build, including the warm-up request. Decode counts 1,062 steps because the first output token of each request comes from prefill. Rates exclude loading and HTTP overhead.

For reproduction, set `BASE_EXE` to a Release HIP build from `c8768716` and use the [boundary benchmark](../../tools/nemochonk/bench_splitkv.py) from the optimized checkout. Leave MTP and graph overrides unset. When testing a build with the [prompt cache](README.md#prompt-cache), use the settings below in the benchmark shell. The boundary prompts share filler and the second round repeats several requests. A cached hit breaks the timed suite's zero-reuse check. The last-prompt checkpoint remains available for the separate `--check-prefix` probe.

```bash
unset NEMO_MTP_B50 NEMO_HIP_GRAPHS TINTERO_PREFIX_PERSIST_DIR
export TINTERO_NANO_PREFIX_MIB=0 TINTERO_NANO_PREFIX_TURN=0
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe "$BASE_EXE" \
  --boundaries --out baseline.jsonl
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe build-hip/tintero \
  --boundaries --check-prefix --reference baseline.jsonl --out candidate.jsonl
```

## Profiling history

The [Q6_K residual writes and expert normalization](#q6_k-residual-writes-and-expert-normalization) measurements include short requests and a populated 64 Ki prefix.

For 64 Ki inputs, see [Q6_K vocabulary projection and greedy selection](#q6_k-vocabulary-projection-and-greedy-selection), [combined Q6_K and Q8_0 decode](#combined-q6_k-and-q8_0-decode), [IQ2 and IQ3 expert projections in decode](#iq2-and-iq3-expert-projections-in-decode), [expert routing during decode](#expert-routing-during-decode), [sparse index scoring and selection](#sparse-index-scoring-and-selection-in-decode), [grouping projections for Q6_K decode](#grouping-projections-for-q6_k-decode), [HIP graphs through 250 Ki positions](#hip-graphs-through-250-ki-positions) and [adaptive IQ2 and IQ3 expert tiles](#adaptive-iq2-and-iq3-expert-tiles).

Measured on 2026-12-19 at `11879b46` with the [DMix-Q2_K preset](README.md), 4,096 context, 512-token chunks and greedy decoding. The 32 GB gfx1201 ran at its existing 250 W limit with all 14,336 expert pairs resident. Host hardware was a Ryzen 9 9900X with 32 GB DDR5. Software was ROCm 10.0, HIP 7.15 and rocprofv3 1.3.5. The engine sources and binary were unchanged throughout.

## Uninstrumented throughput

Each row uses the median duration of three uninstrumented passes after a separate 22-token warm-up. Decode excludes the first generated token, which uses the prompt logits. The first case requests code and the others retrieve a value from 84 or 252 records. The output cap is 33 tokens. These are latency probes, with no assessment of code completeness.

| Prompt tokens | Decode steps | Prefill ms | Prefill tok/s | Decode ms/token | Decode tok/s |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 32 | 158.65 | 264.7 | 15.32 | 65.3 |
| 870 | 21 | 3,080.50 | 282.4 | 16.86 | 59.3 |
| 2,713 | 21 | 9,781.95 | 277.3 | 20.36 | 49.1 |

One additional process ran the same warm-up and prompts with HIP runtime, kernel and memory-copy tracing enabled. The trace matched all control output IDs. There was zero prefix reuse and zero reported expert traffic during inference. All 132,370 application launches matched HIP launch records on the R9700, including warm-up. Startup and ROCm helper kernels are excluded from the tables below.

The profiler switched to a system-memory queue for interception. Traced prefill took 0.5–1.4% longer and decode took 11.6–14.6% longer than the control medians. Kernel durations help locate work. They exclude inter-dispatch gaps and CPU work. Subtracting them from control times would mix different runs. This capture does not establish hardware bandwidth saturation or the speedup from graph replay.

## Where the GPU spends time

Percentages are independently rounded shares of summed NemoChonk kernel duration in each phase. Q6_K includes the vocabulary projection. Experts include only routed up and down projections. Attention includes `attention`, `index_scores` and `index_keys`.

| Phase | Prompt tokens | Q6_K | Experts | Attention and index | Other |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prefill | 42 | 45.8% | 45.2% | 0.1% | 9.0% |
| Prefill | 870 | 45.0% | 46.4% | 1.3% | 7.3% |
| Prefill | 2,713 | 43.8% | 45.2% | 3.9% | 7.2% |
| Decode | 42 | 57.7% | 13.5% | 1.1% | 27.7% |
| Decode | 870 | 50.8% | 11.9% | 12.8% | 24.4% |
| Decode | 2,713 | 40.8% | 9.6% | 28.9% | 20.7% |

The following values are milliseconds per decode step from the trace.

| Prompt tokens | Dense Q6_K | Vocabulary Q6_K | Experts | Attention | Index selection and scores | All NemoChonk kernels | Launches |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 | 5.860 | 1.077 | 1.627 | 0.136 | 0 | 12.033 | 1,380 |
| 870 | 5.864 | 1.077 | 1.631 | 1.752 | 0 | 13.661 | 1,380 |
| 2,713 | 5.868 | 1.078 | 1.631 | 4.265 | 0.656 | 17.017 | 1,436 |

Across the two extremes, attention and indexing account for 4.79 ms of the 4.98 ms increase in summed kernel time. The 2,713-token request crosses the 2,048-key threshold. Only its last two prefill chunks and subsequent decode steps use index selection. Further lengths need separate measurements.

## Experiments in priority order at the baseline

1. **Reuse input quantization and target Q6_K decode.** In [engine.cu](../../src/nemochonk/engine_hip.cu), Q, K, V, gate, alpha and beta consume the same input in 32 recurrent layers. Q, K, V and index K do so in eight attention layers. Sharing one quantization within each group could remove 32 × 5 + 8 × 3 = 184 of 441 quantize launches per short decode step. All 441 together cost 0.670 ms in the trace. Measure reuse independently from changes to [project](../../src/nemochonk/projections.cuh). Start Q6_K microbenchmarks with 3,072 → 9,216 (32 calls, 1.338 ms per step) and 3,072 → 262,144 (one call, 1.077 ms). Compare weight access patterns and instruction counts before changing packing.
2. **Reduce the cost of attention at longer contexts.** The [attention kernel](../../src/nemochonk/kernels.cuh) assigns one block per head and token. Test splitting the key dimension during decode. Benchmark at 2,047, 2,048, 2,049 and near 4,096 positions with the same continuation. Keep selection tie breaks and check logits for changes in reduction order. At 2,713 tokens the attention kernel alone costs 4.265 ms versus 0.607 ms for index selection.
3. **Batch expert projections for prefill.** At 870 tokens the routed IQ2_XS up projection accounts for 17.3% and IQ2_XXS down for 12.6% of all prefill kernel time. Group repeated expert IDs within a chunk, measure the sorting cost and preserve the original order in the final combine. Test separately from dense Q6_K tiling.
4. **Evaluate HIP Graphs after reducing launch count.** Compare uninstrumented latency with eager execution using the same inputs. Trace gaps include profiler overhead. A graph must handle changing KV positions and the transition to sparse attention.

For each experiment keep the same resident model, alternate baseline and candidate runs, compare generated IDs and report medians for both phases. Any accuracy differences require a separate numerical check.

## Phase 2 · activation reuse and Q6_K decode

The [projection code](../../src/nemochonk/projections.cuh) now quantizes a common activation once. In sparse attention, index K and the index projection use the original input. Index Q still quantizes after in-place layer normalization. On gfx1201, the single-vector Q6_K kernel unrolls four blocks while preserving the original per-lane accumulation and Wave32 reduction order. It reads the existing 210-byte GGUF blocks directly.

### Uninstrumented comparison

We ran the baseline, reuse alone and the combined version in that order and then in reverse. Each process loaded the resident DMix model, warmed up once and ran two rounds. Values are median rates over four rounds per variant. The [standard suite](../../tools/nemochonk/bench.py) covers arithmetic, JSON, code and record retrieval (988 prompt tokens and 347 decode steps per round). Each round also included the separate 2,713-token retrieval case from [profile_hip.py](../../tools/nemochonk/profile_hip.py) with 21 decode steps. The first generated token is excluded from decode throughput.

| Variant | Suite prefill (tok/s) | Suite decode (tok/s) | 2,713 prefill (tok/s) | 2,713 decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| Baseline · `0aa3852d` | 277.52 | 64.47 | 275.26 | 48.85 |
| Reuse · `d51d45bb` | 277.34 | 67.33 | 275.46 | 50.79 |
| Reuse and Q6_K · `dcfaf980` | 278.26 | 71.75 | 276.58 | 53.02 |

The combined change improved median decode throughput by 11.3% on the suite and 8.5% on the sparse case. Suite decode ranged from 64.26 to 64.74 tok/s at baseline and 71.68 to 71.81 tok/s with both changes. Prefill shifts were under 0.5%, within the observed variation. Median summed prompt and generation time on the suite fell from 8.94 to 8.39 seconds.

Both variants matched the baseline input and output IDs, stop reasons and lengths across 22 requests each (1,516 generated IDs per variant including repeated cases and warm-ups). All requests used greedy decoding, with zero prefix reuse and zero reported expert uploads. These measurements cover the R9700 with DMix-Q2_K.

### Verification

The [GPU test](../../tests/nemochonk_cuda_test.cu) compares shared Q6_K and Q8_0 inputs with independently quantized projections for 1 and 9 tokens. It also checks the single-vector Q6_K result bit for bit against the generic tiled projection at 768, 1,536, 3,072, 4,096 and 12,288 input columns.

A second rocprofv3 capture of the combined version matched the baseline control tokens and all Q6_K shape counts. The table shows launches and summed kernel durations per decode token. Q6_K includes the vocabulary projection.

| Prompt | Quantize launches | All launches | Quantize ms | Q6_K ms |
| ---: | ---: | ---: | ---: | ---: |
| 42 | 441 → 257 | 1,380 → 1,196 | 0.670 → 0.400 | 6.937 → 6.069 |
| 870 | 441 → 257 | 1,380 → 1,196 | 0.673 → 0.401 | 6.941 → 6.072 |
| 2,713 | 457 → 265 | 1,436 → 1,244 | 0.702 → 0.411 | 6.946 → 6.076 |

The extra eight eliminated launches in sparse decode come from sharing the input with the index projection in each attention layer. In the 42-token case the 3,072 → 4,096 projections fell from 0.939 to 0.701 ms per step, the 3,072 → 9,216 group from 1.338 to 1.243 ms and the vocabulary head from 1.077 to 1.044 ms. At 2,713 tokens the attention kernel still took 4.274 ms per step. It remains a priority for longer contexts.

The two NemoChonk CTests, five Python tests with the GGUF tokenizer and eight HTTP smoke checks passed on the HIP build. CUDA was not tested.

## Split-KV with ordered accumulation

On gfx1201, revision `72a12da3` splits a single query across groups of eight KV positions once at least 32 positions are visible. Multi-token batches, shorter contexts and other architectures retain the previous attention kernel. The sparse selector is unchanged and supplies up to 2,048 positions in the original order.

Each block computes eight raw scores for a head. The first eight heads also gather the shared values into groups of eight consecutive positions per channel. The second kernel normalizes the full score vector, using the original 256-thread softmax sum and accumulating values in position order. This avoids rounding partial weighted sums at split boundaries. Scores borrow 128 KiB from the expert workspace and packed values borrow 1 MiB from the logits buffer. Both are unused at this point, so the engine needs no extra VRAM allocation.

### Comparison against phase 2

We used the R9700 with DMix-Q2_K, a 4,096-token context and 512-token chunks. The phase 2 executable was the candidate measured above (`dcfaf980`, unchanged engine at `c8768716`). We ran baseline then Split-KV with boundary probes, followed by Split-KV then baseline without them. The standard suite and 870- and 2,713-token results are medians over four rounds per variant. The boundary probes have one sample each and use repeated filler with a common coding instruction. Each generates 64 tokens, giving 63 timed decode steps. A 2,046-token prompt starts decode at 2,047 visible positions and crosses the selection threshold during the answer.

| Prompt tokens | Phase 2 decode (tok/s) | Split-KV decode (tok/s) | Change |
| ---: | ---: | ---: | ---: |
| Standard suite | 71.70 | 72.96 | +1.8% |
| 42 | 71.97 | 73.00 | +1.4% |
| 870 | 64.96 | 72.16 | +11.1% |
| 2,713 | 53.05 | 66.59 | +25.5% |
| 2,046 | 53.48 | 67.27 | +25.8% |
| 2,047 | 53.53 | 67.14 | +25.4% |
| 2,048 | 53.17 | 67.10 | +26.2% |
| 2,049 | 53.54 | 67.15 | +25.4% |
| 4,032 | 52.63 | 65.71 | +24.8% |

The standard suite weights the four tasks by their decode steps. The 42- and 870-token cases are part of that suite. Median prefill was 277.45 → 277.75 tok/s on the suite and 275.78 → 276.02 tok/s on the 2,713-token case. These small shifts are within run variation. Prompt IDs, all 1,836 generated IDs and stop reasons matched across 27 paired requests including warm-ups and repeated cases. Each run reported zero prefix reuse and zero expert uploads.

### Correctness and profiling

The HIP CTest compares all 4,096 FP32 output elements bit for bit with the original attention kernel at 15 lengths from 32 to 4,096. Cases cover partial groups, equal scores, non-contiguous selected rows and both sides of the 2,048-position boundary.

In rocprofv3 the two Split-KV kernels together took 0.055, 0.172 and 0.442 ms per decode step for the 42-, 870- and 2,713-token prompts. The phase 2 attention kernel took 0.136, 1.755 and 4.274 ms respectively. The extra merge adds eight launches per step. On the 2,713-token prompt, the separate index selection and scoring kernels still took 0.634 ms per step. The trace matched the original control token IDs. All throughput figures above come from uninstrumented runs.

Both NemoChonk CTests, five Python tests with the GGUF tokenizer and eight HTTP smoke checks passed on the R9700. The gfx1100 build passed a syntax check only. CUDA was not tested.

### Reproduce the comparison

Save the phase 2 executable as `$BASE` and set `$NEW` to the new HIP executable. Use a fresh directory, the R9700 UUID and the same GGUF for both. The benchmark checks prompt and generated IDs, stop reasons and zero prefix reuse. The JSONL output includes warm-up requests. Exclude them from throughput and divide the generated count minus one by decode time in seconds.

```sh
out=$(mktemp -d)
bench=tools/nemochonk/bench_splitkv.py
python3 "$bench" "$GGUF" --exe "$BASE" --out "$out/base1.jsonl" --boundaries
python3 "$bench" "$GGUF" --exe "$NEW" --out "$out/split1.jsonl" --boundaries --reference "$out/base1.jsonl"
python3 "$bench" "$GGUF" --exe "$NEW" --out "$out/split2.jsonl"
python3 "$bench" "$GGUF" --exe "$BASE" --out "$out/base2.jsonl" --reference "$out/split2.jsonl"
```

## Q6_K projections and sparse index selection

Revision `db7560f3` changes three paths on gfx1201. The original GGUF layout, quantization, accumulation order and GPU memory budget are unchanged.

- During prefill a Wave32 group computes four adjacent rows for eight tokens. This reuses the activation across four weight rows. Unused slots in the last tile read the last valid token and skip the store. Small batches and row counts that cannot fill a workgroup use the generic kernel.
- During decode a single dispatch computes Q, K, V and the recurrent gate when all participating weights are Q6_K. Each wave still processes one output row. Mixed formats keep the separate projections.
- Above 2,048 visible positions, the selector loads consecutive ordered scores once per thread and reuses them for all 32 radix decisions. Two exclusive scans resolve ties by position and emit the selected rows in position order. Decode uses eight keys per thread up to 8,192 positions. Other batches up to 16,384 positions use sixteen. Longer contexts retain the original selector.

### Comparison against Split-KV

Use the [comparison commands above](#reproduce-the-comparison) with `3a87de0c` as the base and `db7560f3` as the new executable. Both include Split-KV. We used the same R9700, resident DMix-Q2_K, 4,096 context, 512-token chunks and greedy decoding. Rates are tokens per second. The suite, code (42), retrieval (870) and sparse retrieval (2,713) use medians of four rounds per variant, with the run order reversed for the second pair. The remaining rows are single probes.

| Prompt tokens | Base prefill | New prefill | Change | Base decode | New decode | Change |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Standard suite | 278.08 | 350.37 | +26.0% | 72.94 | 75.47 | +3.5% |
| 42 | 256.69 | 302.84 | +18.0% | 72.99 | 75.49 | +3.4% |
| 870 | 280.91 | 357.98 | +27.4% | 72.15 | 74.67 | +3.5% |
| 2,713 | 276.55 | 350.36 | +26.7% | 66.54 | 71.16 | +6.9% |
| 2,046 | 281.02 | 355.51 | +26.5% | 67.28 | 71.38 | +6.1% |
| 2,047 | 279.87 | 355.06 | +26.9% | 67.16 | 71.35 | +6.2% |
| 2,048 | 278.81 | 354.62 | +27.2% | 67.08 | 71.30 | +6.3% |
| 2,049 | 277.34 | 353.65 | +27.5% | 66.98 | 71.14 | +6.2% |
| 4,032 | 272.55 | 346.17 | +27.0% | 65.74 | 71.00 | +8.0% |

All 1,836 generated IDs, input IDs and stop reasons matched for 27 paired requests, including warm-ups and repeated cases. Each run reported zero prefix reuse and zero expert uploads.

### Kernel timings and checks

The rocprofv3 trace of the 2,713-token prompt matched the original control outputs. These are summed GPU durations in milliseconds per input token or decode step. Q6_K includes the vocabulary projection. We used the uninstrumented pairs above for throughput.

| Work | Split-KV | With Q6_K and index changes |
| --- | ---: | ---: |
| Prefill Q6_K | 1.570 | 0.812 |
| Decode Q6_K | 6.096 | 5.850 |
| Decode index selection | 0.586 | 0.096 |
| Decode index scoring | 0.048 | 0.051 |

Grouping removes 112 dispatches per decode step, three per recurrent layer and two per attention layer. The sparse case went from 1,252 to 1,140 launches per step. The [summarizer](../../tools/nemochonk/summarize_hip.py) reports each group as one projection with the combined output row count. The prefill projection shapes and counts matched the previous trace.

The [HIP tests](../../tests/nemochonk_cuda_test.cu) compare tiled projections bit for bit at five input widths with complete and partial tiles. They check both grouped layouts against a generic projection and exercise the mixed-format fallback. The selector is checked against the original on single queries and batches of five at nine lengths from 2,049 through 16,385, including ties, signed zeros and batches that cross the sparse threshold.

We also linked [logits.cpp](../../tools/nemochonk/logits.cpp) to each build's NemoChonk engine and model objects. For the 42-, 2,713- and 2,046-token cases we supplied the prompt and the first eight baseline output IDs as a forced continuation. With 128-token chunks we compared all 262,144 FP32 logits after each prompt and after each forced token. All 27 vectors were finite and byte-identical across builds, including the transition into sparse attention.

Both NemoChonk CTests, five Python tests with the GGUF tokenizer and eight HTTP smoke checks passed on the R9700. The gfx1100 path passed a syntax check only. CUDA was not tested.

## HIP graphs and kernel fusion

Revision `e8ad8520` records the resident single-token layer stack on gfx1201. It captures three graphs on demand for 32–256, 257–2,048 and 2,049–4,096 visible positions. Each grid covers its range's upper bound. The embedding upload carries the live position so a replay can follow a reset or prefix restore. The last range uses sparse selection. Multi-token batches, on-demand experts and lengths outside these ranges keep direct launches.

The activation kernel writes quantized values and scales directly for the dense and routed down projections. In decode, the two normalized reads in a routed layer share a launch. Each block keeps intermediate values in registers. Explicit fused multiply-add operations preserve the reference order for both the stream mixture and the sum of squares. An earlier unrolled variant changed the rounding and failed the code prompt. The [GPU test](../../tests/nemochonk_cuda_test.cu) checks this case as well as fused quantization and varying the position between graph replays.

### Measurements against the Q6_K and index revision

Use the [comparison commands above](#reproduce-the-comparison) with `776e3026` as the base and `e8ad8520` as the optimized engine. Add `--check-prefix` to the second optimized run. This repeats the final sparse prompt outside the timed rounds. To isolate fusion, use the same executable with graph replay disabled.

```sh
NEMO_HIP_GRAPHS=0 python3 "$bench" "$GGUF" --exe "$NEW" --out "$out/fused.jsonl" \
  --reference "$out/base2.jsonl" --check-prefix
```

We used the R9700 with all DMix-Q2_K experts resident, 4,096 context, 512-token chunks and greedy decoding. The table reports uninstrumented median decode rates in tokens per second. The base and optimized runs each cover four rounds with reversed order in the second pair. The fusion-only run covers two additional rounds. First use includes any capture cost.

| Prompt tokens | Previous | Fusion only | Fusion and graphs | Combined gain |
| ---: | ---: | ---: | ---: | ---: |
| Standard suite | 75.47 | 78.81 | 82.31 | +9.1% |
| 42 | 75.51 | 78.87 | 82.38 | +9.1% |
| 870 | 74.76 | 77.85 | 80.86 | +8.2% |
| 2,713 | 71.20 | 73.92 | 76.88 | +8.0% |

Repeating the 2,713-token prompt restored the full prefix and reproduced the same 22 output IDs, stop reason and expert counts with graphs both enabled and disabled.

Both NemoChonk CTests, five Python tests and eight HTTP smoke checks passed on the R9700. The gfx1100 path passed a syntax check only. CUDA was not tested.

The standard suite's prefill rate went from 350.83 to 354.19 tokens/s (+1.0%). Single probes at 2,046 through 2,049 prompt tokens gained 7.9–8.3% in decode. At 4,032 tokens the single probe went from 71.08 to 76.61 tokens/s (+7.8%).

Across 27 paired requests, all 1,836 generated IDs, input IDs and stop reasons matched the previous engine. Timed runs had zero prefix reuse and zero expert uploads. The expert counters recorded 280 lookups per decode step even on graph replay. We repeated the [full-vocabulary comparison](../../tools/nemochonk/logits.cpp) described above with 128-token chunks. All 7,077,888 FP32 logits were finite and byte-identical to the saved output of the previous revision.

### Dispatch accounting

The rocprofv3 trace recorded three captures and 76 graph replays. In dense decode each replay dispatched 1,001 kernels. In sparse decode it dispatched 1,049. Three direct launches per step read and normalize the final state, quantize it and compute vocabulary logits. The first nine warm-up steps ran directly below 32 visible positions.

For the 2,713-token prompt the fusions reduced GPU dispatches per step from 1,140 to 1,052. Combining activation and quantization saved 60 and grouping stream reads saved 28. After capture, host submission takes one graph launch and three direct kernel launches per step. The summed duration of normalized stream reads fell from 0.693 to 0.307 ms per step. The Q6_K shapes and counts matched the previous trace.

## Grouped MoE prefill

On 2026-12-20 we compared `302a2502` against `e7693694` on the R9700 with DMix-Q2_K, a 4,096-token context and 512-token chunks. Both builds used resident experts, greedy sampling and HIP graphs. For the [paired comparison](#reproduce-the-comparison), add `--check-prefix` to the second optimized run. We reversed the order of the binaries in the second pair. Rates exclude startup and profiling.

### Execution

For each routed layer, a single HIP workgroup bins the original (token, rank) slots by expert. The up and down projections share the schedule in the attention index workspace. The GPU computes the tile count and skips excess workgroups, avoiding a host synchronization. Each wave computes four rows, sharing weights across routes and inputs across rows. The up projection reads one input per token and the down projection reads one per route. Both write to the original slots, so the final weighted sum follows the same top-ten order regardless of the order of atomic reservations.

| Tokens in this chunk | Routes per tile |
| ---: | ---: |
| 1–31 | Original projection |
| 32–64 | 2 |
| 65–256 | 4 |
| 257–512 | 8 |

These thresholds trade weight reuse against padding on short chunks. Single-token decode, on-demand staging and devices other than gfx1201 keep the original dispatch path.

### Uninstrumented throughput and parity

The standard suite aggregates arithmetic, JSON, code and retrieval per round. Each rate is the median of four rounds. The 4,032-token case is a single probe per build.

| Prompt tokens | Previous prefill tok/s | Grouped prefill tok/s | Prefill gain | Previous decode tok/s | Grouped decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard suite | 353.57 | 632.32 | +78.8% | 82.23 | 82.45 |
| 42 | 307.12 | 464.66 | +51.3% | 82.31 | 82.53 |
| 870 | 360.92 | 664.85 | +84.2% | 81.06 | 80.91 |
| 2,713 | 352.74 | 642.85 | +82.2% | 77.07 | 76.97 |
| 4,032 | 348.56 | 634.41 | +82.0% | 76.78 | 76.91 |

The median prompt time at 2,713 tokens fell from 7.69 to 4.22 seconds. The change in standard decode throughput was +0.26%. In 27 paired requests, all 1,836 generated IDs, input IDs and stop reasons matched. This includes the 2,046 through 2,049 token probes. Timed runs had zero prefix reuse and zero expert uploads. A separate replay restored the 2,713-token prefix and reproduced all 22 output IDs and the same expert counts.

We repeated the [forced continuation comparison](../../tools/nemochonk/logits.cpp) with prefixes of 42, 2,713 and 2,046 tokens and eight forced tokens each. The optimized engine produced 7,077,888 finite FP32 logits byte-identical to the saved reference. Both the default 128-token chunks and a second build of the helper with `Limits{.batch=512}` produced the same bytes.

The HIP test checks that each route appears once, including skewed routing and partially filled tiles. It compares all three tile sizes against the original up and down projections bit for bit with synthetic Q2_K, IQ2_XXS, IQ2_XS and IQ3_XXS weights. Full-model tests used DMix-Q2_K. Both CTests, five Python tests and eight HTTP smoke checks passed on the R9700. The gfx1100 build received a syntax check only. CUDA was untested.

### GPU profile

The table compares the previous HIP graph trace with the new rocprofv3 trace. Expert time includes the routed up and down projections, plus scheduling on the grouped path. The last column isolates the scheduling cost for the **whole prompt**.

| Prompt tokens | Previous ms/token | Grouped ms/token | Scheduling ms/prompt |
| ---: | ---: | ---: | ---: |
| 42 | 1.528 | 0.659 | 0.072 |
| 870 | 1.600 | 0.342 | 0.371 |
| 2,713 | 1.619 | 0.346 | 1.142 |

The trace contains 28 scheduling launches and 56 expert projections per grouped chunk. The 22-token warm-up and all decode steps have zero scheduling launches. At 2,713 tokens, Q6_K accounts for 53.0% of summed prefill kernel time. The largest individual Q6_K shape is 3,072 × 9,216 at 14.7%. The trace used the original control outputs for token verification. All throughput figures above come from the separate paired runs.

## Q6_K prefill with WMMA

On 2026-12-20 we compared `00eda14f` against `c1eca86a` with grouped MoE and HIP graphs enabled in both builds. We used the [paired comparison](#reproduce-the-comparison) on the R9700 with all DMix-Q2_K experts resident, 4,096 context, 512-token chunks and greedy decoding. We added `--check-prefix` to the second optimized run. The two pairs run in opposite order.

### Preserving the reference arithmetic

- On gfx1201 the dense Q6_K path uses 16-row by 16-token tiles for chunks of at least eight tokens when the row count is a multiple of 16 and the scratch space fits. The original tiling remains available for smaller workspaces. Single-token decode keeps its existing kernels.
- `pack_q6_input` transposes the quantized input and its FP16 scales into unused space after the original arrays. Projections sharing that input reuse the transposed view. Q8_0 can still consume the original view. The last tile duplicates the last input for padding and skips its output stores. The weight layout and VRAM allocation are unchanged.
- The previous kernel scaled each four-element integer product before accumulating it into FP32. Scaling a single 16-element dot would change rounding. Each WMMA instruction masks the weights outside one group of four. Eight waves accumulate the original 32 lane contributions in GGUF block order, then exchange partial sums through 32 KiB of shared memory. The reduction follows the original XOR distances 16, 8, 4, 2 and 1.
- The gfx1201 object contains eight `v_wmma_i32_16x16x16_iu8` instructions in the kernel loop. The compiler metadata reports no register spills.

### Throughput and parity

The rates below exclude startup and profiling. They are medians over four rounds, except for the single 4,032-token probe. The standard suite aggregates arithmetic, JSON, code and retrieval per round.

| Prompt tokens | Previous prefill tok/s | WMMA prefill tok/s | Prefill gain | Previous decode tok/s | WMMA build decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard suite | 630.13 | 885.30 | +40.5% | 82.34 | 82.49 |
| 42 | 464.00 | 639.20 | +37.8% | 82.42 | 82.57 |
| 870 | 662.41 | 936.88 | +41.4% | 81.19 | 81.12 |
| 2,713 | 640.28 | 884.91 | +38.2% | 77.05 | 77.03 |
| 4,032 | 633.95 | 871.39 | +37.5% | 77.11 | 77.13 |

The 2,713-token median prefill latency fell from 4.24 to 3.07 seconds. The 27 paired requests had identical input IDs, all 1,836 generated IDs and matching stop reasons. Timed runs had zero prefix reuse and zero expert uploads. A separate replay restored all 2,713 prompt tokens and reproduced the same 22 output IDs and expert counts.

The HIP test compares Q6_K outputs bit for bit with the generic projection at five input widths from 768 through 12,288. It covers tails, mixed Q6_K and Q8_0, reuse after a Q8_0 projection and the original tile fallback. The [full-vocabulary check](../../tools/nemochonk/logits.cpp) used the same three prefixes and eight forced continuation tokens per prefix as the grouped MoE comparison. All 7,077,888 FP32 logits were finite and byte-identical to the previous engine with both 128-token and 512-token chunks. Both CTests, five Python tests and eight HTTP smoke checks passed on the R9700. The gfx1100 path received a syntax check only. CUDA was untested.

### GPU profile

The two rocprofv3 traces have identical Q6_K shapes and projection counts. Dense projection times exclude the vocabulary head. The WMMA column includes the cost of transposing the quantized input. The final column isolates this cost for the entire prompt.

| Prompt tokens | Previous ms/token | WMMA ms/token | Input packing ms/prompt |
| ---: | ---: | ---: | ---: |
| 42 | 1.028 | 0.450 | 0.480 |
| 870 | 0.810 | 0.393 | 3.353 |
| 2,713 | 0.814 | 0.396 | 12.875 |

The trace recorded 3,120 WMMA projections and 2,000 input transposes across ten prefill chunks including warm-up. Neither kernel ran in decode. At 2,713 tokens, dense Q6_K including packing fell from 53.0% to 35.6% of summed prefill kernel time. The 3,072 × 9,216 projection alone took 291.6 ms over 192 calls, down from 612.5 ms. The trace used the original control outputs for parity checks only.

## IQ2 and IQ3 expert WMMA and long context

On 2026-12-20 we compared `7de900e9` with `20ad7ee5` on the same R9700 with DMix-Q2_K, 512-token chunks and all 14,336 expert pairs resident. The Q6_K WMMA path is active in both builds.

### Expert projections

For chunks of 384 to 512 tokens, resident gfx1201 layers with IQ2_XXS, IQ2_XS or IQ3_XXS weights in both projections use tiles of 16 routes by 16 output rows. Shorter chunks and layers containing Q2_K retain the previous dispatch rules. The 16-route schedule still fits the attention index workspace. The kernel zeroes one half of each K16 input in turn to obtain two independent dot8 products. Each has the same scale, FP32 accumulator order and final reduction tree as the original projection. Results go to the original route slots.

The rocprofv3 trace recorded 336 WMMA expert projections over six eligible chunks in the 870- and 2,713-token requests. A first experiment with eight-route WMMA tiles sped up the up projection but increased down projection time. The 16-route implementation improved both. The following times sum the routed projections over the 2,713-token prefill, excluding routing, quantization and scheduling.

| Projection | Previous ms | WMMA ms | Time saved |
| --- | ---: | ---: | ---: |
| IQ2_XS up | 363.6 | 248.0 | 31.8% |
| IQ2_XXS up | 172.5 | 117.5 | 31.9% |
| IQ2_XXS down | 248.4 | 209.6 | 15.6% |
| IQ3_XXS down | 140.7 | 117.2 | 16.7% |
| All routed projections | 925.2 | 692.3 | 25.2% |

### Uninstrumented measurements

The [paired comparison](#reproduce-the-comparison) used 4,096 context and greedy sampling. The second pair reversed the order and added `--check-prefix` to the optimized run. Rates are medians over four rounds, except for the single 4,032-token probe. Startup is excluded.

| Prompt tokens | Previous prefill tok/s | New prefill tok/s | Prefill gain | Previous decode tok/s | New decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard suite | 883.34 | 921.13 | +4.3% | 82.40 | 82.43 |
| 870 | 934.80 | 983.83 | +5.2% | 81.12 | 81.04 |
| 2,713 | 882.68 | 957.03 | +8.4% | 76.92 | 77.01 |
| 4,032 | 871.07 | 950.22 | +9.1% | 77.02 | 76.88 |

All 27 paired requests had matching input IDs, stop reasons and 1,836 output IDs. There was no timed prefix reuse or expert traffic. A separate replay of the 2,713-token prefix reproduced all 22 outputs. The [forced continuation check](../../tools/nemochonk/logits.cpp) matched all 7,077,888 finite FP32 logits byte for byte with both 128- and 512-token chunks. The latter exercises expert WMMA. Both CTests, five Python tests and eight HTTP smoke checks passed on the R9700. The gfx1100 path received a syntax check only. CUDA was untested.

### Long-context memory and verification

The eight attention layers store 640 FP16 values per position each, or 10 KiB per position in total. Previously the index scores also needed one FP32 value per chunk token per context position. The new implementation reuses the expert expansion buffer for scores and splits queries into batches that fit. Each query still searches its complete causal prefix. At 332,800 positions and a batch of 512, this removes a separate 650 MiB score allocation. The KV cache occupies 3,250 MiB and the expert cache occupies 25,008 MiB.

Beyond 16,384 visible positions, the gfx1201 indexer scores up to eight queries per key load and selects the 2,048th ordered key with four byte histograms. It emits ties in position order. GPU tests compare scores bit for bit and check selected indices against the original implementation, including equal scores, signed zeros and 332,800 positions.

The [325 Ki preset](dmix-hip-325k.json) reserves 332,800 total positions. We looked for the largest whole 512-token chunk count with all experts resident and at least the engine's 384 MiB reserve still free in a HIP allocation probe after graph creation. At 332,800 positions HIP reported 388 MiB free. At 333,312 it reported 382 MiB. Both probes loaded all experts and exercised 4,096 positions. Only the former ran a full-length prompt. A separate one-second DRM sample during the long prompt tests peaked at 31.51 GiB in use, leaving about 354 MiB by that counter. These measurements apply to the dedicated test machine.

Each long test used a fresh prefill without prefix reuse and reserved 32 output tokens. After generation the engine restored the full prompt and repeated the same output. There were no expert uploads. The long preset also passed all eight HTTP smoke checks.

| Input tokens | Reference prefill s | New prefill s | New prefill tok/s | New decode tok/s | Output IDs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8,160 | 9.81 | 9.12 | 894.6 | 73.9 | 29 |
| 49,120 | 70.89 | 61.31 | 801.2 | 69.7 | 29 |
| 332,768 | 675.13 | 644.42 | 516.4 | 52.8 | 32 |

The first two rows compare the original build at 49,152 context to the optimized build at 332,800. Both returned the correct record value (595), with identical IDs and stop reasons. The 49,120-token gain includes the long-index changes. For 332,768 inputs we held the long-context changes constant and switched just the expert kernels. WMMA improved prefill throughput by 4.8%. All 32 output IDs, the length stop and the full prefix replay matched, bringing the total to 1,926 matching output IDs across 30 paired requests. The output budget ran out before the final answer in the largest case. This tests capacity and reproducibility only. Leave more space for generation in actual use.

### Reproduce the long-context checks

Use a fresh output directory and set `BASE`, `NEW` and `GGUF` to the original executable, optimized executable and DMix-Q2_K file. For the largest comparison, set `LONG_CONTROL` to a separate build of `7de900e9` with only the `else if` line that calls `grouped_moe<16>` removed from `src/nemochonk/engine.cu`. This selects the previous eight-route projections for large chunks. Run on an otherwise idle R9700. The [context probe](../../tools/nemochonk/bench_context.py) builds exact-length prompts, checks expert traffic and verifies a full prefix replay. Each JSONL row includes a prompt digest, generated IDs and stop reason. Use the same tokenizer and model on both sides.

```sh
out=$(mktemp -d)
bench=tools/nemochonk/bench_context.py
python3 "$bench" "$GGUF" --exe "$BASE" --context 49152 --sizes 8160 49120 --out "$out/base.jsonl"
python3 "$bench" "$GGUF" --exe "$NEW" --context 332800 --sizes 8160 49120 \
  --reference "$out/base.jsonl" --out "$out/new.jsonl"
python3 "$bench" "$GGUF" --exe "$NEW" --context 332800 --sizes 332768 --out "$out/max.jsonl"
python3 "$bench" "$GGUF" --exe "$LONG_CONTROL" --context 332800 --sizes 332768 \
  --reference "$out/max.jsonl" --out "$out/maxref.jsonl"
```

## 64 Ki prefill with 250 Ki reserved

On 2026-12-20 we profiled the HIP engine from `0b315e63` with rocprofv3 1.3.5 on the R9700. The DMix-Q2_K model used 512-token chunks and 25,008 MiB of resident experts. MTP was off. The request contained 65,536 tokens with a fresh prefix, 256,000 positions reserved and a 128-token output cap. The extra positions were empty. This measures a 64 Ki input from position zero. It does not measure decode with 250 Ki of history.

The uninstrumented control reached **783.46 tokens/s** in prefill (83.649 s) and **68.64 tokens/s** in decode (407.899 ms for 28 steps after the first token). Startup took 17.54 s separately. The control, full-prefix replay and instrumented run matched all 29 generated IDs and the stop reason. The retrieved value was 595. Neither fresh run uploaded experts or reused a prefix. The trace took 84.455 s for prefill and 454.287 ms for decode. This is one control and one capture with the same executable. Use the control for throughput and the capture to attribute GPU work.

### Prefill costs

All times below are summed NemoChonk kernel durations in seconds. Each column covers 32 consecutive chunks. The last column gives the share of the 83.699 s total across 180,931 dispatches.

| Work | 0–16 Ki | 16–32 Ki | 32–48 Ki | 48–64 Ki | Share |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense Q6_K and input packing | 6.494 | 6.532 | 6.545 | 6.552 | 31.21% |
| Expert up and down projections | 4.088 | 4.112 | 4.126 | 4.105 | 19.63% |
| Attention | 3.358 | 3.771 | 3.881 | 3.925 | 17.84% |
| Index scores | 1.160 | 1.659 | 2.779 | 3.936 | 11.39% |
| Router, selection and route grouping | 1.925 | 1.932 | 1.936 | 1.938 | 9.24% |
| Index selection | 0.035 | 0.099 | 0.177 | 0.266 | 0.69% |
| Other, including final logits | 2.078 | 2.095 | 2.098 | 2.100 | 10.00% |
| Total | 19.136 | 20.198 | 21.542 | 22.823 | 100% |

Dense Q6_K is the largest aggregate cost. Its 3,072 × 9,216 projection alone took 7.058 s. The largest increase with length came from scoring index keys, which accounted for 75.3% of the additional kernel time from the first to the last span. Attention and indexing together reached 35.6% in the final span. For long inputs, profile changes to `index_scores_tile<8>` and the batched attention kernel first. Keep the existing causal ranking, tie order and FP32 reductions as parity controls. Optimizing index selection alone addresses only 0.69% of total prefill time.

### Decode at 64 Ki

All 28 decode steps used direct launches above the 4,096-position graph limit. The 29,456 dispatches took 332.819 ms in total. Dense Q6_K accounted for 40.46% and the Q6_K vocabulary projection another 8.78%. Expert projections took 13.74% and attention with indexing took 13.30%. Across both phases, all 210,387 NemoChonk dispatches matched their HIP launch IDs. The totals exclude runtime copy and fill kernels.

### Reproduce the long profile

Use the GPU selection and environment described below. Keep the output directory separate from the short suite. The profiler verifies matching prompt digests, output IDs, stop reasons and expert residency. The summary includes the per-span breakdown under `spans`.

```sh
unset NEMO_MTP_B50 NEMO_HIP_GRAPHS
out=$(mktemp -d)
python3 tools/nemochonk/profile_hip.py "$GGUF" --exe build-hip/tintero \
  --context 256000 --prompt-size 65536 --out "$out"
python3 tools/nemochonk/summarize_hip.py "$out" > "$out/summary.json"
```

## Reusing index keys during sparse prefill

On 2026-12-20 we compared the new gfx1201 path against the [64 Ki baseline](#64-ki-prefill-with-250-ki-reserved) using the same R9700, DMix-Q2_K file, resident experts, context, prompt digest and sampling settings. Both controls started from position zero. The 256,000 positions are allocated capacity. The prompt occupies 65,536 positions.

### Kernel design

The earlier `index_scores_tile<8>` split one key over a Wave32. The new `index_scores_tile<6>` assigns one key to each thread in a 64-thread block. Threads read the same query elements and reuse each key across four heads and six consecutive queries. One thread reconstructs the original 32 FP32 partial dots and reduces them locally in the same XOR order (16, 8, 4, 2, 1). The last tile clamps excess query reads and masks writes beyond the causal prefix. The grid for a split batch ends at the last key visible to that batch, even when the score buffer has a longer row stride.

The new kernel runs for sparse prefill with at least six queries in the batch, including positions below the previous 16,384 cutoff. Single-token decode, MTP verification, smaller batches and other devices retain the existing fallback. The change needs no new KV storage or scratch allocation.

### Control and trace

| Uninstrumented metric | Previous | New |
| --- | ---: | ---: |
| Prefill seconds | 83.649 | 75.586 |
| Prefill tokens/s | 783.46 | 867.04 |
| Decode tokens/s | 68.64 | 68.60 |

Prefill throughput rose 10.7% in this paired workload. Each control ran once, with the original control taken from phase one. The 28 decode steps exclude the first output token. Small decode differences can reflect run-to-run variation.

Across 1,376 index scoring launches, summed GPU time fell from 9.534 s to 1.615 s (−83.1%). This includes the former untiled path below the long-context threshold. The share of prefill kernel time fell from 11.39% to 2.14%. The trace reported 168 VGPRs per thread and zero scratch bytes for the new kernel. The batched attention kernel now accounts for 19.36% of prefill kernel time, and dense Q6_K with input packing accounts for 34.68%.

| Prompt span | Previous index scoring (s) | New index scoring (s) |
| --- | ---: | ---: |
| 0–16 Ki | 1.160 | 0.104 |
| 16–32 Ki | 1.659 | 0.296 |
| 32–48 Ki | 2.779 | 0.556 |
| 48–64 Ki | 3.936 | 0.659 |

Use the [long profile procedure](#reproduce-the-long-profile) for each build and sum the `index_scores` and `index_scores_tile` entries per span. Compare prompt digests, output IDs and stop reasons across builds as well as within each run.

### Parity checks

- The fresh control, full-prefix replay and rocprofv3 capture reproduced the 29 output IDs and stop reason of the original engine. All experts stayed resident.
- The [GPU test](../../tests/nemochonk_cuda_test.cu) compares the tiled and Wave32 score buffers byte for byte at strides 2,051, 16,417, 65,536 and 256,000, including masked positions, partial tiles and a split batch. The last case tests the kernel alone.
- The [forced logits check](../../tools/nemochonk/logits.cpp) used 128-token chunks, four prompts (2,046, 2,049, 2,713 and 4,032 tokens) and eight continuation IDs per prompt. All 36 vocabulary rows, or 9,437,184 finite FP32 logits, matched byte for byte.
- All three NemoChonk CTests and five Python tests passed. The gfx1100 path received a syntax check only.

## Sharing KV across heads in sparse prefill

On 2026-12-20 we compared the new gfx1201 path against `b2669d0f` on the same R9700. The DMix-Q2_K input contained 65,536 tokens from position zero. Both builds reserved 256,000 positions, ran 512-token chunks with resident experts and used greedy sampling with MTP off. Each measurement used one fresh control and one rocprofv3 capture. The previous measurements come from the [index optimization](#reusing-index-keys-during-sparse-prefill).

### Execution and storage

All 16 attention heads of a query share a selected list of 2,048 KV positions. For a fully sparse prefill batch of at least eight tokens, two kernels replace the per-head kernel.

1. `attention_prefill_scores` reads each key once per four heads. Eight lanes cooperate on each key. The first two XOR reduction steps use registers and the remaining three use lane permutations. Each head keeps the original 256-thread softmax reduction. The kernel saves exponentials and their sums separately.
2. `attention_prefill_values` reads each selected value component once for all 16 heads. Each output keeps the original sequence of 2,048 FP32 multiply-adds, followed by one division. Normalizing the weights before the accumulation would change rounding.

The intermediate buffer uses 32,784 floats per token in the existing index workspace, which has at least 40,960 floats per token. There is no additional VRAM allocation. The original batched kernel still handles dense and mixed batches, short tails and other GPUs. Single-token decode and MTP verification keep their existing paths.

### Timings

| Metric | Previous | New |
| --- | ---: | ---: |
| Control prefill seconds | 75.586 | 63.402 |
| Control prefill tokens/s | 867.04 | 1033.66 |
| Control decode tokens/s | 68.60 | 68.71 |
| Attention GPU seconds | 14.588 | 2.250 |
| Attention share of prefill GPU time | 19.36% | 3.57% |

Prefill throughput improved by 19.2%, saving 12.18 seconds per input in this comparison. The 28 decode steps exclude the first output token. Small differences in decode are within the uncertainty of a single run.

The sum of attention kernel durations fell by 84.6%. The new trace contained 992 launches of `attention_prefill_scores`, 992 launches of `attention_prefill_values`, 32 launches of `attention`. These times exclude CPU work, transfers and gaps between dispatches.

| Prompt span | Previous attention (s) | New attention (s) |
| --- | ---: | ---: |
| 0–16 Ki | 3.377 | 0.674 |
| 16–32 Ki | 3.708 | 0.526 |
| 32–48 Ki | 3.736 | 0.525 |
| 48–64 Ki | 3.768 | 0.524 |

### Validation

The original and optimized controls, prefix replays and traces produced the same 29 output IDs and stop reason. There were no expert uploads during generation. The [GPU test](../../tests/nemochonk_cuda_test.cu) compared every attention output bit with the original kernel for 8, 37 and 512 queries, including a zero head, non-contiguous selected rows and a final visible position of 65,536. Four forced continuations at 2,046, 2,049, 2,713 and 4,032 input tokens matched all 9,437,184 finite FP32 logits byte for byte with 128-token chunks. All three native NemoChonk tests and five Python tests passed. The gfx1100 build received a syntax check only.

Use the [long profile procedure](#reproduce-the-long-profile) on both builds. Include the dense `attention` kernel and both `attention_prefill_*` kernels when comparing per-span GPU time. Index scoring and selection are separate.

## Packing Q6_K weights for long prefill

The gfx1201 WMMA kernel previously unpacked the same Q6_K weights in every 16-token tile. With 512 tokens, each matrix now unpacks once per chunk and feeds 32 tiles. Adjacent workgroups process different tokens for the same 16 rows. The packed view stores signed bytes in Wave32 order and one pair of FP32 scale products per 32 weights. Both paths use the same masked dot4 operations and reduction tree.

The temporary view shares the router and expert activation workspace on the same stream. The largest dense matrix in this run (3,072 × 12,288) uses 45 MiB of the 80 MiB already allocated for a 512-token chunk. The next matrix can overwrite it immediately. This leaves the original GGUF weights available for decode and keeps the expert and KV budgets unchanged. Chunks below 384 tokens and matrices that exceed the workspace keep the direct path. The threshold is conservative because the cost of unpacking was close to the savings in some 256-token microbenchmarks.

### Timings

On 2026-12-20 we compared against the [previous run at `97cee585`](#sharing-kv-across-heads-in-sparse-prefill) on the same R9700 with DMix-Q2_K, resident experts and MTP off. Each build used one control and one rocprofv3 capture of the [long profile](#reproduce-the-long-profile) with 65,536 input tokens, 256,000 positions reserved and 512-token chunks.

| Metric | Previous | Packed |
| --- | ---: | ---: |
| Control prefill seconds | 63.402 | 60.605 |
| Control prefill tokens/s | 1033.66 | 1081.36 |
| Control decode tokens/s | 68.71 | 68.49 |
| Dense Q6_K WMMA GPU seconds | 25.890 | 22.380 |
| Weight packing GPU seconds | 0 | 1.138 |
| Input packing GPU seconds | 0.296 | 0.294 |
| Dense Q6_K including both packing steps, GPU seconds | 26.186 | 23.813 |
| Total prefill kernel launches | 181,923 | 221,859 |

Across 39,936 projections, the combined dense Q6_K time fell 9.1% including packing, excluding the vocabulary head. The control improved 4.6% in prefill throughput. Other kernels also varied between runs. The 28 decode steps use the existing path and this single pair of runs cannot establish a change in decode speed.

### Validation

The control, prefix replay and trace matched all 29 reference output IDs and the stop reason. There were no expert uploads during inference. The profiler reported the same projection counts by matrix shape on both builds.

The [GPU projection test](../../tests/nemochonk_cuda_test.cu) compares all output bits with fresh quantization for input widths 768, 1,536, 3,072, 4,096 and 12,288. It covers mixed Q6_K and Q8_0 projections, 383, 384, 385 and 512 tokens, and a workspace one byte too small. The three native tests and five Python tests passed. The gfx1100 build received a syntax check only.

For both builds of [the logits probe](../../tools/nemochonk/logits.cpp), set the third argument of the Tintero engine constructor to `{.batch = 512}` to exercise weight packing. Four prompts of 2,046, 2,049, 2,713 and 4,032 tokens each continued for eight forced steps. All 9,437,184 finite FP32 logits matched byte for byte.

## Batched expert routing

The router multiplies an input matrix with 3,072 columns by the transpose of the 512 expert rows. The original kernel assigned one Wave32 to each token and expert pair. On gfx1201 each wave now shares input and weight loads across several dot products. Each output still follows the original 96 FP32 fused multiply-adds per lane and the same five XOR reduction steps. The sigmoid, bias, tie breaking, top-10 selection and normalization in `choose` are unchanged.

| Tokens in chunk | Tokens × experts per wave | Data layout |
| ---: | ---: | --- |
| 1–7 | 1 × 1 | Original at this revision. See the [single-token update](#expert-routing-during-decode). |
| 8–31 | 4 × 2 | Original |
| 32–127 | 4 × 4 | Original |
| 128–512 | 8 × 8 | Four interleaved rows per vector load |

For 512 tokens, `pack_router` interleaves the weights and activations in 12 MiB after the 1 MiB of logits in the existing 80 MiB workspace. The last valid token fills incomplete tiles and only valid outputs are stored. The 4 × 4 kernel handles insufficient workspace. Other architectures keep the original router.

### Measurements

On 2026-12-20 we compared the [previous build at `7dcf1e1c`](#packing-q6_k-weights-for-long-prefill) and the batched router on the same R9700 with DMix-Q2_K and MTP off. Both used the [long profile procedure](#reproduce-the-long-profile) with 65,536 tokens from position zero, 256,000 positions reserved, 512-token chunks and all 14,336 expert pairs resident. Each build had one uninstrumented control and one rocprofv3 trace.

| Metric | Previous | Batched |
| --- | ---: | ---: |
| Control prefill seconds | 60.605 | 54.089 |
| Control prefill tokens/s | 1081.36 | 1211.63 |
| Control decode tokens/s | 68.49 | 68.90 |
| Router projection GPU ms | 7440.37 | 397.42 |
| Router packing GPU ms | 0 | 91.19 |
| Projection and packing share of prefill GPU time | 12.37% | 0.91% |
| Top-10 selection GPU ms | 137.49 | 138.63 |
| Total prefill kernel launches | 221,859 | 225,443 |

Across 3,584 calls, router score computation including packing was 15.2 times faster. The separate top-10 selection was unchanged. The control saved 6.52 seconds per prompt and gained 12.0% in prefill throughput. GPU durations come from separate traces and other kernels varied between runs. The 28 decode steps still used the original router. The small decode difference is inconclusive.

### Parity checks

The 65,536-token control, full prefix replay and trace matched all 29 reference output IDs and the stop reason. There were no expert uploads during inference.

The [GPU test](../../tests/nemochonk_cuda_test.cu) compares all 512 logits per token, the ten ordered expert IDs and their normalized weights bit for bit with the original kernel. The inputs include a zero vector, identical expert rows across a tile boundary and partial tiles. The test covers 8, 11, 31, 32, 37, 127, 128, 129, 135 and 512 tokens with both full and logits-only workspace. The three native tests and five Python tests passed. The gfx1100 build received a syntax check only.

The [logits probe](../../tools/nemochonk/logits.cpp) used `{.batch = 512}` on both builds with 2,046, 2,049, 2,713 and 4,032 input tokens and eight forced continuation steps per case. All 9,437,184 finite FP32 vocabulary logits matched byte for byte.

## Q6_K reuse across WMMA blocks

The packed gfx1201 kernel now traverses two groups of token tiles. At 512 tokens each group has 16 tiles of 16 tokens, so adjacent blocks still access the same 16 packed rows while successive row tiles revisit a smaller set of activations. For a width of 3,072 this reduces the activation bytes per group from 1.5 MiB to 768 KiB, excluding scales. Cache residency depends on the hardware scheduler. An odd tile count leaves one extra block per row tile in the second group, which exits before any shared memory operations.

Each of the four masked WMMA instructions now reads the same weight fragment. Masking the activation at the corresponding K positions gives the same integer dot4. The FP32 scales, accumulation order and XOR reduction stay unchanged. This also applies to the direct WMMA path with unpacked-on-demand weights. Decode, workspace size and the number of kernel launches are unchanged.

### Isolated measurements

On the R9700 we compared three variants using the 12 dense Q6_K shapes of DMix-Q2_K at 512 tokens. HIP events timed three consecutive weight packs and projections per sample, rotating the order of variants. We discarded four warm-up rounds and used the median of 27 rounds per shape. Each variant matched the original projection bit for bit. Pairing two output tiles within a workgroup and converting integer operands to FP16 did not give consistent gains.

| Variant | Shape-weighted GPU seconds |
| --- | ---: |
| Previous kernel | 23.571 |
| Mask activations, one group | 23.293 |
| Mask activations, two groups | 23.314 |

These are sums of synthetic medians weighted by the 39,936 observed projection counts. They exclude input packing. Both activation-mask variants were about 1% faster than the original. The 0.09% gap between them does not establish a separate speedup from cache reuse.

### Long prefill and parity

On 2026-12-20 we compared the [previous build at `ed198b27`](#batched-expert-routing) with the two-group kernel on the same R9700. The [long profile](#reproduce-the-long-profile) used DMix-Q2_K, a 65,536-token prompt, 256,000 positions reserved, 512-token chunks and MTP off.

| Metric | Previous | Two groups and activation masks |
| --- | ---: | ---: |
| Control prefill seconds | 54.089 | 53.791 |
| Control prefill tokens/s | 1211.63 | 1218.34 |
| Control decode tokens/s | 68.90 | 68.79 |
| Dense Q6_K projection GPU seconds | 22.510 | 22.186 |
| Dense Q6_K including weight and input packing, GPU seconds | 23.949 | 23.620 |

The control saved 0.298 seconds per prompt, a 0.55% throughput increase. In separate rocprofv3 traces, combined Q6_K duration fell 1.37% with 225,443 total prefill launches on each build. These figures come from one control and one trace per build. Small changes in end-to-end throughput may vary between runs.

The control, prefix replay and trace matched all 29 reference output IDs and the stop reason. All 14,336 expert pairs stayed resident with zero uploads during inference. The [logits comparison](#packing-q6_k-weights-for-long-prefill) with 512-token chunks matched all 9,437,184 finite FP32 logits byte for byte. The [GPU test](../../tests/nemochonk_cuda_test.cu) covers even and odd tile counts, partially filled last tiles and the fallback with insufficient workspace. Three native tests and five Python tests passed. The gfx1100 build received a syntax check only.

## Adaptive IQ2 and IQ3 expert tiles

On gfx1201 with all experts resident, chunks of 32 to 512 tokens use one 16-slot schedule for both projections when the two matrices use IQ2_XXS, IQ2_XS or IQ3_XXS. Full groups run on [INT8 WMMA](#iq2-and-iq3-expert-wmma-and-long-context). In each expert's last group the first unused slot and all subsequent slots contain `-1`. Every thread in the block takes the same branch before any WMMA barrier.

| Live routes in the group | Computation |
| ---: | --- |
| 1 | Direct, one route |
| 2 | Direct, two routes |
| 3–4 | Direct, four routes |
| 5–16 | WMMA, sixteen routes |

For example, 18 routes to one expert use a full WMMA tile and a direct two-route tile. Both paths scatter to the original token and top-k rank, so the final summation order stays fixed. The existing index workspace holds the schedule. There are no extra launches, host readbacks or device allocations. Layers containing Q2_K keep their fixed tile sizes. Short chunks below 32 tokens, on-demand caches and single-token decode keep their original code paths.

### Choosing the cutoffs

An instrumented build timed the up and down projections with HIP events on the first two 512-token chunks of the long retrieval input. Across 56 routed layer calls, 7,607 of 27,058 groups had at most four live routes. The adaptive paths reduced unused arithmetic slots from 146,208 to 41,015 per projection direction in this sample. The schedule still stores 16 entries per group.

The timing probe rotated six variants over six measured rounds after warm-up, sharing the same inputs and expert weights. Direct tiles of 1, 2 and 4 routes followed by WMMA gave the best combined projection time at each tested chunk size. Savings on 32, 64, 128, 256, 320 and 512 tokens were 4.6%, 26.2%, 27.9%, 37.5%, 32.5% and 11.3% against the previous chunk-based dispatch. These measurements exclude scheduling, quantization and the rest of the model.

### Parity and shorter inputs

The [GPU projection test](../../tests/nemochonk_cuda_test.cu) compares both directions bit for bit with the original per-route projection for IQ2_XXS, IQ2_XS and IQ3_XXS. Shuffled groups of 1 through 9, 15, 16 and 17 routes cover the direct paths, the first WMMA group and a singleton following a full tile. All three native tests and five Python tests passed. The gfx1100 build received a syntax check only.

Both [logits probes](../../tools/nemochonk/logits.cpp) used `{.batch = 512}`. The four existing inputs (2,046, 2,049, 2,713 and 4,032 tokens) each used eight forced continuation steps. Twelve prefixes of the long retrieval input used two forced steps each at lengths 32, 63, 64, 65, 128, 255, 256, 257, 320, 383, 384 and 385. All 18,874,368 finite FP32 vocabulary logits matched byte for byte.

In the same probe the 128-token prefill fell from 142.0 to 119.2 ms and the 256-token prefill from 267.7 to 226.2 ms. Each short input was timed once per build.

### Long prefill

On 2026-12-20 we compared against [the previous run at `3d0d4758`](#q6_k-reuse-across-wmma-blocks) using the [long profile procedure](#reproduce-the-long-profile) on the same R9700 with DMix-Q2_K, MTP off, 65,536 tokens from position zero, 512-token chunks and 256,000 positions reserved. Each build had one control and one rocprofv3 capture.

| Metric | Previous | Adaptive |
| --- | ---: | ---: |
| Control prefill seconds | 53.791 | 51.747 |
| Control prefill tokens/s | 1218.34 | 1266.46 |
| Control decode tokens/s | 68.79 | 68.61 |
| IQ2_XS up GPU seconds | 5.819 | 5.249 |
| IQ2_XXS up GPU seconds | 2.749 | 2.445 |
| IQ2_XXS down GPU seconds | 4.905 | 4.224 |
| IQ3_XXS down GPU seconds | 2.863 | 2.487 |
| All expert projections GPU seconds | 16.335 | 14.404 |
| Route grouping GPU ms | 27.05 | 27.01 |

Prefill throughput improved 3.95% in the controls. In the separate traces the expert projections took 11.82% less GPU time, with 225,443 total prefill launches on each build. Decode uses the same path and the small difference over 28 steps is inconclusive. The control, full prefix replay and trace matched all 29 reference output IDs and the stop reason. All 14,336 expert pairs stayed resident with zero uploads during inference.

## Decode with a populated 64 Ki prefix

On 2026-12-20 we profiled the unchanged `bb14f648` engine on the R9700 at 250 W with DMix-Q2_K, MTP off, greedy sampling, 512-token prefill chunks and 256,000 positions reserved. Each process first processed 65,536 tokens from position zero. It then generated the same answer 11 times in total, restoring all 65,536 prefix positions before each of ten replays. All 14,336 expert pairs stayed resident and no experts were uploaded during inference.

The control and rocprofv3 processes each matched the [previous run](#adaptive-iq2-and-iq3-expert-tiles) on the prompt digest, all 29 output IDs and the stop reason. Each pass sampled its first token from the prompt logits and executed 28 single-token forwards. The sample covers 308 decode steps per process over the same positions. It measures repeatability on one retrieval task and does not establish performance over a 308-token continuation.

| Metric | Control | rocprofv3 |
| --- | ---: | ---: |
| Aggregate decode seconds | 4.476 | 5.000 |
| Mean ms per decode step | 14.534 | 16.234 |
| Aggregate decode tokens/s | 68.80 | 61.60 |
| Median pass tokens/s | 68.77 | 61.89 |
| Slowest–fastest pass tokens/s | 68.69–68.98 | 58.96–61.97 |

Use the control for throughput. Instrumentation increased elapsed decode time by 11.7%. The server's decode timer includes sampling and streaming, while the step count excludes the first output. The 51.370 s control prefill is excluded.

### Decode kernel costs

| Group | GPU ms per step | Share of kernel time |
| --- | ---: | ---: |
| Dense Q6_K | 4.807 | 40.59% |
| Vocabulary Q6_K | 1.044 | 8.81% |
| Routed IQ2 and IQ3 projections | 1.626 | 13.73% |
| Index scores, key selection and Split-KV | 1.563 | 13.20% |
| Router logits and top-10 selection | 0.762 | 6.43% |
| Dense Q8_0 | 0.430 | 3.63% |
| Remaining kernels | 1.610 | 13.59% |

All 324,016 decode dispatches matched direct HIP launches, exactly 1,052 per step. In the trace, kernel execution averaged 11.842 ms within a 15.681 ms interval from the first kernel start to the last kernel end per step. The 3.838 ms of gaps include profiler effects and cannot be treated as recoverable launch time. Device-to-host transfers of the 262,144 FP32 logits averaged 0.041 ms across 308 copies. The copy duration excludes CPU sampling and waiting for earlier kernels.

### Optimization candidates

1. Benchmark the [grouped Q6_K decode](../../src/nemochonk/projections.cuh) separately. The 32 grouped 3,072 × 18,432 launches per step account for 2.423 ms, or 20.46% of all kernel time. That shape combines several projections sharing a quantized input. The vocabulary projection adds 1.044 ms. A duration trace alone cannot establish memory bandwidth saturation.
2. Measure a long-context HIP graph against direct launches using the same output IDs and uninstrumented controls. At `bb14f648`, graph replay stopped at 4,096 positions. See the [extension and comparison](#hip-graphs-through-250-ki-positions) below.
3. Within attention, prioritize `index_keys_long` (0.619 ms) and `index_scores` (0.513 ms). Split-KV and its merge together take 0.431 ms. No engine behavior changed in this profiling pass.

### Reproduce the repeated decode profile

Follow the [long profile procedure](#reproduce-the-long-profile) with a fresh directory and add `--decode-runs 11` to the profiler command. This count includes the initial pass. The JSONL records contain the initial timing and the output IDs and DONE fields for each timed replay. The summarizer checks parity and full reuse, counts prefill once and sums all decode passes. For decode, divide `control_ms`, `traced_ms`, `kernel_ms` and `kernel_span_ms` by `tokens` for per-step averages. The default single-run mode retains the extra untimed control parity check.

## HIP graphs through 250 Ki positions

On resident gfx1201 targets, [decode and full verification windows](../../src/nemochonk/engine_hip.cu) capture graphs on first use for each row count. The ranges start at 32 visible positions and end at 256, 2,048, 4,096, 8,192, 16,384, 32,768 and 256,000. The [parallel index selector](#sparse-index-scoring-and-selection-in-decode) introduced the 32,768 boundary after the original measurements below. Each capture uses a score stride bounded by the configured context. Windows crossing from dense to sparse attention, partial verification windows and steps beyond 256,000 positions use direct launches.

The [index scorer](../../src/nemochonk/kernels.cuh) launches at most 2,048 blocks of eight waves per query during replay. Each wave advances by the grid width until the live causal limit. Long key selection reads that same limit on device, including the starting offset of each slice of a verification window. The captured stride determines which selector can handle every replay. The order of dot products and the position order of tied keys are unchanged.

### Decode at 64 Ki

On 2026-12-20 we repeated the [64 Ki retrieval task](#decode-with-a-populated-64-ki-prefix) with DMix-Q2_K, a 256,000-position context, 512-token chunks and MTP off. Each process generated one answer and ten full-prefix replays, covering the same 28 decode positions each time. The first output ID comes from the prefill logits.

| Uninstrumented control | Direct | HIP graphs |
| --- | ---: | ---: |
| Decode time for 308 steps (ms) | 4,471.768 | 4,290.639 |
| Mean ms per step | 14.519 | 13.931 |
| First pass tok/s | 68.80 | 70.79 |
| Ten replays tok/s | 68.88 | 71.89 |
| All passes tok/s | 68.88 | 71.78 |

The same executable ran with graphs first and with `NEMO_HIP_GRAPHS=0` later. Throughput rose **4.22%** including capture. The first graph pass took 6.03 ms longer than the mean replay, which includes any other first-pass effects. Both controls and the graph trace matched the previous direct run's prompt digest, all 29 output IDs and stop reason on every pass. All 14,336 expert pairs stayed resident with zero uploads.

With graphs, rocprofv3 recorded 308 calls to `hipGraphLaunch` and 924 direct kernel launches for decode. Each step submitted a graph and three direct launches, still executing 1,052 kernels in total. The traced run reached 62.95 tok/s. Dense Q6_K accounted for 41.78% of kernel time and the vocabulary projection for another 9.21%.

### Parity at the context limit

The [target check](../../tools/nemochonk/check_graphs.cpp) filled the KV cache through position 256,000 with forced inputs. It saved the prefix before eight-token windows ending at 4,100, 8,196, 16,388, 65,540 and 256,000 visible positions. With depth three configured, two-row verification always uses direct launches and provides the reference for each window.

At each checkpoint we compared eight single-row outputs, eight rows from full four-row verification and four more rows after rejecting a deliberately altered proposal. All 100 vocabulary rows (26,214,400 finite FP32 logits) matched byte for byte. All 40 GPU greedy winners matched the reference argmax. Both widths reused their long graph from the 16 Ki boundary through the final position. This check exercised the R9700 verifier without a B50 draft worker. It measures correctness at the limit. The throughput measurements above use the 64 Ki prefix.

All three NemoChonk CTests and five Python tests passed. The [GPU test](../../tests/nemochonk_cuda_test.cu) replays two slices of a four-row window with tied scores and sentinel values for future keys, then checks every score and selected index after moving forward and backward in the context.

### Reproduce long graph verification

Follow the [repeated profile procedure](#reproduce-the-repeated-decode-profile) with graphs enabled and with `NEMO_HIP_GRAPHS=0` in separate directories. Compare the control files for throughput. For the full-context check, use the [HIP test build](README.md#radeon-ai-pro-r9700-hip) and the same GGUF.

```bash
set -eo pipefail
unset NEMO_HIP_GRAPHS NEMO_MTP_B50
cmake --build build-hip --target nemochonk_graphs_check
out=$(mktemp -d)
PYTHONPATH=tools/nemochonk python3 - "$GGUF" >"$out/ids.txt" <<'PY'
import sys
from bench_context import Tokenizer, prompt
print(*prompt(Tokenizer.from_gguf(sys.argv[1]), 256000))
PY
build-hip/nemochonk_graphs_check "$GGUF" <"$out/ids.txt" 2>&1 | tee "$out/check.log"
for n in 1 4; do
  grep -Fxq "NemoChonk: captured HIP graph up to 256000 positions (rows=$n)" "$out/check.log"
done
grep -Fq "captured HIP graph up to 256000 positions (rows=1) greedy" "$out/check.log"
if grep -q 'disabling HIP graphs' "$out/check.log"; then exit 1; fi
```

## Grouping projections for Q6_K decode

The [single-token kernels](../../src/nemochonk/projections.cuh) keep the 210-byte Q6_K blocks, the two ordered products per lane and the Wave32 reduction. They use the existing quantization buffer. The vocabulary projection, multi-row verification and batched prefill retain their previous projection kernels.

- In recurrent layers one dispatch computes Q/K/V, the gate and the two small Q8_0 projections for alpha and beta. In attention layers it computes Q/K/V and index K, adding the index projection only for sparse attention. Each wave computes one output row. All matrices share one input.
- In the 28 routed layers the shared FFN and the latent compression each use a different 3,072-element input. We quantize both into separate slices in one dispatch and project both in a second dispatch. Quantization frees the FFN input buffer to hold the latent vector until the expert pass.
- The [normalization kernels](../../src/nemochonk/kernels.cuh) for recurrent heads and combined expert results quantize their outputs before writing them to the projection workspace. This saves one dispatch for each following Q6_K projection. Other formats retain separate quantization.

### Single-token controls

On 2026-12-20 we compared `f6431a4d`, grouping alone and the complete change on the R9700 with DMix-Q2_K, 512-token chunks, HIP graphs enabled and B50 drafting off. Each build ran the [boundary suite](../../tools/nemochonk/bench_splitkv.py) once in that order. The 16 requests include warm-up, two rounds of arithmetic, JSON, code and retrieval, and five boundary prompts. Rates cover 1,062 decode steps after excluding each request's first output token.

| Variant | Decode tok/s |
| --- | ---: |
| Previous HIP graphs | 80.91 |
| Grouped attention and paired FFN projections | 84.71 |
| Grouping plus fused quantization | 85.75 |

Both variants matched the previous build on all 1,078 greedy output IDs and stop reasons. Restoring the 2,713-token prefix also reproduced the same 22 IDs. All experts remained resident. The final change improved aggregate throughput by 5.98% on this suite.

### Populated 64 Ki prefix

We compared the [previous HIP graph control](#hip-graphs-through-250-ki-positions) with the complete change using the same prompt digest and 256,000 positions reserved. Each process generated the same 29 IDs and stop reason 11 times. The control and rocprofv3 processes both reused all 65,536 prefix positions for each replay with zero expert uploads. Each rate covers 308 decode steps at the same 28 positions.

| Metric | Previous | Grouped and fused |
| --- | ---: | ---: |
| Control decode tok/s | 71.78 | 75.76 |
| Control ms/step | 13.931 | 13.199 |
| Control tok/s on ten replays | 71.89 | 75.88 |
| GPU dispatches/step | 1,052 | 856 |
| Traced Q6_K and Q8_0 ms/step including vocabulary | 6.168 | 5.801 |
| Traced vocabulary ms/step | 1.044 | 1.044 |

Uninstrumented decode improved **5.54%** including graph creation. The [trace summary](../../tools/nemochonk/summarize_hip.py) counts mixed projections separately and includes the auxiliary rows in their shapes. Grouping Q8_0 with Q6_K removed 80 dispatches, pairing the FFN projections and their quantizations removed 56, and fusing normalization with quantization removed 60. These are GPU dispatches inside a step. Each step still submits one HIP graph and three direct kernel launches. The control prefill took 51.82 s versus 51.39 s previously. Each build had only one full prefill per control process.

To reproduce, use the first two [boundary comparison commands](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile) with graphs enabled. Use `f6431a4d` for the previous executable. Include the warm-up in the 16-request aggregate above.

### Q6_K parity checks

The [GPU tests](../../tests/nemochonk_cuda_test.cu) compare mixed and paired projections with independent results, including the dense and sparse index paths. They compare quantized bytes and FP16 scales with separate normalization and quantization. All three NemoChonk CTests and five Python tests passed on the HIP test host. The gfx1100 build received a syntax check only.

We repeated the [forced-input check](#reproduce-long-graph-verification) with the optimized single-row path and direct two-row verification as the reference. All five checkpoints through 256,000 positions passed. Across single-row decode, four-row verification and rollback, all 100 vocabulary rows matched bit for bit (26,214,400 FP32 logits), and all 40 GPU greedy winners matched. This checks correctness at full capacity without running the B50 worker.

## Sparse index scoring and selection in decode

The [gfx1201 single-token path](../../src/nemochonk/engine_hip.cu) switches to eight lanes per index key above 16,384 visible positions. Each lane loads 16 FP16 elements once and reuses them across the four index heads. Four accumulators per lane reproduce the original 32 FP32 partial dots. The first two XOR reduction steps use registers and the remaining three use lane shuffles. Batched prefill and multi-row verification keep their previous paths.

From 32,769 through 256,000 visible positions the [selector](../../src/nemochonk/kernels.cuh) distributes each radix pass across blocks of 4,096 keys. Three passes over 11, 11 and 10 bits find the exact ordered FP32 cutoff. A count and a scatter pass use groups of 1,024 positions. Counts of greater and equal keys in earlier groups determine each output offset, so ties favor earlier positions and the 2,048 selected indices remain in causal order. Every stage reads the live position during graph replay. The histogram and counts reuse 518,104 bytes of the idle logits buffer before split-KV uses it. The previous selector still handles longer contexts.

The [GPU tests](../../tests/nemochonk_cuda_test.cu) compare every score bit and every selected index with the original scorer and reference radix selection. Coverage includes partial groups, ties, signed zeros, and graph replay from 256,000 back to 32,771 positions with sentinel values beyond the live prefix. The three NemoChonk CTests and five Python tests passed. The gfx1100 path received a syntax check.

### Measurements with 65,536 positions occupied

On 2026-12-20 we repeated the [64 Ki profile](#reproduce-the-repeated-decode-profile) against the saved `696adb5d` runs on the R9700 with DMix-Q2_K, 256,000 positions reserved, 512-token chunks, HIP graphs enabled and B50 drafting off. Each process generated one answer followed by ten replays of the same prefix. The initial capture is included in the control. The 308 steps cover the same 28 positions 11 times.

| Metric | Previous | Parallel selection and scoring |
| --- | ---: | ---: |
| Uninstrumented decode tok/s | 75.76 | 79.22 |
| Uninstrumented ms/step | 13.199 | 12.623 |
| Ten warm replays tok/s | 75.88 | 79.32 |
| Scoring GPU ms/step | 0.472 | 0.239 |
| Selection GPU ms/step | 0.626 | 0.201 |
| Combined GPU ms/step | 1.098 | 0.440 |
| Combined share of kernel time | 10.04% | 4.28% |
| GPU dispatches/step | 856 | 912 |

Uninstrumented decode improved **4.56%**. In the separate rocprofv3 traces, scoring and selection took **59.91% less GPU time** across eight attention layers. The new selector replaces one kernel with eight per layer. Its time sums all `index_histogram`, `index_cutoff` and `index_compact` variants in the decode summary. The extra dispatches stay inside the HIP graph. We confirmed one graph launch and three direct kernel launches per step.

Both processes matched the baseline prompt digest, all 29 greedy output IDs and stop reason on every pass, including full prefix reuse on all replays. There were no expert uploads. The [short boundary suite](#reproduce-the-comparison) also reproduced all 1,078 IDs and stop reasons across 16 requests and passed the extra prefix restore check. Those inputs stay below the optimization thresholds.

The [full-context check](#reproduce-long-graph-verification) now includes an eight-token window straddling 32,768 positions. All six checkpoints through 256,000 passed against the unchanged two-row reference path. Single-token decode, four-row verification and rollback together matched 120 full vocabulary rows (31,457,280 finite FP32 logits) byte for byte. All 48 greedy GPU winners matched the reference argmax. This test checks parity at capacity with forced inputs. The throughput measurements use the 64 Ki prefix.

## Expert routing during decode

On gfx1201 with all experts resident and Q6_K weights for the shared FFN and latent compression, the [engine](../../src/nemochonk/engine_hip.cu) defers single-token routing until after attention. This keeps the original normalized router input live and reuses the score buffer once sparse attention has finished. On-demand layers retain early routing for overlap with host transfers. Multi-row verification and prefill keep their previous routing paths.

- The [paired Q6_K projection](../../src/nemochonk/projections.cuh) adds 512 waves to compute the router logits from the original FP32 inputs and weights. Each lane keeps its original sequence of 96 FP32 FMAs, followed by the same five XOR reductions.
- The [shared down projection](../../src/nemochonk/kernels.cuh) adds one block of four waves to select ten experts and write both sets of resident pointers. Each lane owns four consecutive experts. The first matching wave, lane and slot resolve ties in ascending expert ID order. Bias affects selection only. Normalization sums the unbiased sigmoid probabilities in selection order.

### Router measurements

On 2026-12-20 we compared the saved `6ae45625` runs with the fused version on the R9700. Both used DMix-Q2_K, 512-token chunks, HIP graphs and greedy decoding with B50 drafting off. All 14,336 expert pairs stayed resident with zero uploads during the measured requests.

| Metric | Previous | Fused |
| --- | ---: | ---: |
| 16-request suite tok/s | 85.74 | 90.26 |
| 64 Ki control tok/s | 79.22 | 83.24 |
| 64 Ki control ms/step | 12.623 | 12.014 |
| 64 Ki ten warm replays tok/s | 79.32 | 83.36 |
| 64 Ki router and shared projections GPU ms/step | 1.892 | 1.417 |
| 64 Ki GPU dispatches/step | 912 | 828 |

Uninstrumented throughput rose **5.28%** over the short suite and **5.07%** at 64 Ki. The short suite includes warm-up and 1,062 timed decode steps. The long control includes capture and covers 308 steps over the same 28 positions, using one initial answer and ten full-prefix replays with 256,000 positions reserved. Each build had one control process per workload.

In the separate rocprofv3 traces the combined GPU duration fell **25.07%**. The baseline sums `route_logits`, `choose`, `resident_routes`, `project_q6_pair` and the shared down projection after each pair. The fused sum covers `project_q6_pair<true>` and `project_router_down`. The latter two include the router work, so its individual duration cannot be isolated. Each of the 28 routed layers removes three GPU dispatches. The host still submits one graph and three direct launches per step.

### Router verification

The [GPU tests](../../tests/nemochonk_cuda_test.cu) check all 512 logits and the paired projection outputs against the original kernels. They compare ten expert IDs, normalized weights, twenty pointers and the complete shared down output. Cases include eleven experts tied across four waves, identical scores with different unbiased probabilities and probabilities below the normalization floor. All three native tests and five Python tests passed. The gfx1100 path received a syntax check.

To reproduce, use the [boundary comparison](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile), using `6ae45625` for the previous executable. The 16 requests matched all 1,078 greedy output IDs and stop reasons. Restoring the 2,713-token prefix reproduced the same 22 IDs. At 64 Ki the control and trace matched the previous prompt digest, all 29 output IDs and stop reason on every pass.

The [forced-input check](#reproduce-long-graph-verification) used the original two-row router as its reference at six checkpoints through 256,000 positions. Single-token decode, four-row verification and rollback together matched all 120 vocabulary rows byte for byte (31,457,280 finite FP32 logits). All 48 greedy GPU winners matched the reference argmax. This checks correctness at full capacity without the B50 worker.

## IQ2 and IQ3 expert projections in decode

The [single-token kernel](../../src/nemochonk/projections.cuh) handles ten routed vectors on gfx1201 for IQ2_XXS, IQ2_XS and IQ3_XXS. The up projection shares a 768-element activation across the ten experts and computes two output rows per Wave32. The down projection reads a separate 4,096-element activation per expert and computes four rows per wave. Both use the existing GGUF layout and the RDNA4 byte permutation for grid signs. There are no additional weight copies or workspace allocations.

Each lane keeps two or four independent FP32 accumulators. Each accumulator visits the same eight-weight groups in the same block order as one lane of the generic projection. Wave shuffles combine the high bits of the original lane index, then register additions combine the low bits. This preserves the original XOR reduction order down to the last addition. Q2_K and multi-token calls keep their existing paths.

The [GPU test](../../tests/nemochonk_cuda_test.cu) compares both directions for each format against the generic projection. Eleven single-token calls use shuffled expert pointers and independent quantized inputs. The test compares every FP32 output byte, covering 1,605,120 values across the six shapes.

### Single-token expert measurements

On 2026-12-20 we compared the saved `583ec8ae` results with the specialized kernel on the same R9700. The DMix-Q2_K runs used greedy decoding, 512-token chunks and HIP graphs with B50 drafting off. All 14,336 expert pairs were resident and the measured requests uploaded no experts.

| Uninstrumented metric | Generic | Specialized |
| --- | ---: | ---: |
| 16-request suite tok/s | 90.26 | 95.16 |
| 64 Ki control tok/s | 83.24 | 87.45 |
| 64 Ki control ms/step | 12.014 | 11.435 |
| 64 Ki ten warm replays tok/s | 83.36 | 87.57 |

Decode throughput rose **5.43%** on the short suite and **5.06%** at 64 Ki. Each build used one control process per workload. The first row includes warm-up and 1,062 timed steps. The 64 Ki control reserved 256,000 positions and included graph capture. The first pass and ten replays covered the same 28 decode positions each, for 308 timed steps in total.

The separate rocprofv3 captures measured the following GPU durations in milliseconds per decode step with 65,536 tokens of input.

| Projection | Calls/step | Generic | Specialized | Time saved |
| --- | ---: | ---: | ---: | ---: |
| IQ2_XS up | 19 | 0.580 | 0.349 | 39.87% |
| IQ2_XXS up | 9 | 0.274 | 0.151 | 44.81% |
| IQ2_XXS down | 18 | 0.451 | 0.330 | 26.77% |
| IQ3_XXS down | 10 | 0.322 | 0.246 | 23.70% |
| All routed projections | 56 | 1.627 | 1.076 | 33.87% |

The specialized projections saved 0.551 ms of GPU time per step. Both traces recorded 828 GPU dispatches per step. The [trace analyzer](../../tools/nemochonk/summarize_hip.py) uses the number of output rows to classify the new kernels alongside the generic projections.

To reproduce, use the [boundary comparison](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile), using `583ec8ae` as the reference. The 16 requests matched all 1,078 greedy output IDs and stop reasons. Restoring the 2,713-token prefix reproduced the same 22 IDs. At 64 Ki the control and trace matched the reference prompt digest, all 29 output IDs and the stop reason on every pass.

The [forced-input test](#reproduce-long-graph-verification) used generic two-row projections as the reference at six checkpoints through 256,000 positions. Single-token decode, four-row verification and rollback matched all 120 vocabulary rows byte for byte (31,457,280 finite FP32 logits). All 48 greedy GPU winners matched. This test ran without the B50 worker. All three native tests and five Python tests passed on the R9700 host. The gfx1100 path received a syntax check only.

## Combined Q6_K and Q8_0 decode

The [mixed projection](../../src/nemochonk/projections.cuh) keeps one output row per Wave32 and the original dot products and FP32 reduction order. Trials with two and four rows per wave showed no consistent improvement on the R9700. The updated [decode path](../../src/nemochonk/engine_hip.cu) instead combines work around the projection.

- The normalized stream read quantizes the first input directly. The second stream read for the router stays in FP32.
- In sparse attention the same block also computes the index query input from the normalized FP32 values in registers. It repeats the original 256-thread mean and variance reductions and writes a second 3,072-byte vector with independent FP16 scales. The mixed kernel uses this vector only for the 512 Q8_0 index query rows. The Q6_K rows and other Q8_0 rows use the first vector.
- The index key stays in the idle FFN workspace until a single block normalizes it and stores the KV entry. The index query can therefore write directly to the score kernel's input. The [cache write](../../src/nemochonk/kernels.cuh) reads the live position during graph replay.
- For recurrent layers, a 128-thread convolution block normalizes one Q or K head before storing it. V channels skip normalization. Multi-token convolution and verification retain their separate normalization step.

### Measurements with the index query included

On 2026-12-20 we compared the saved `3b9d6718` results with this version on the R9700. The DMix-Q2_K runs used greedy decoding, 512-token chunks and HIP graphs with B50 drafting off. All 14,336 expert pairs stayed resident with zero uploads during the measured requests.

| Metric | Previous | Fused |
| --- | ---: | ---: |
| 16-request suite tok/s | 95.16 | 96.51 |
| 64 Ki control tok/s | 87.45 | 89.08 |
| 64 Ki control ms/step | 11.435 | 11.226 |
| 64 Ki ten warm replays tok/s | 87.57 | 89.21 |
| 64 Ki GPU dispatches/step | 828 | 724 |
| Mixed kernel alone, GPU ms/step | 2.611 | 2.633 |
| All mixed projections including index Q, GPU ms/step | 2.654 | 2.633 |
| Projections with input and output processing, GPU ms/step | 3.069 | 3.026 |
| Same processing including traced gaps, ms/step | 3.728 | 3.314 |

Uninstrumented decode throughput rose **1.41%** on the short suite and **1.87%** at 64 Ki. Each build used one control process per workload. The short suite includes warm-up and 1,062 timed decode steps. The 64 Ki control reserved 256,000 positions and included graph capture. The first pass and ten replays covered the same 28 positions each, for 308 timed steps in total.

The separate rocprofv3 traces show an increase in the mixed kernel's duration as it takes on 512 more output rows in each of the eight sparse attention layers. Including the previously separate Q8_0 index query, projection time fell **0.76%**. The larger gain comes from eliminating 104 dispatches per step. Each recurrent layer saves two and each sparse attention layer saves five.

The final two rows cover 40 intervals per step. Each starts at the attention stream read and ends after Q/K normalization in recurrent layers or after the last of the cache write and index query in attention layers. The first measure sums kernel durations. The second sums elapsed intervals, including profiler overhead between launches. The latter overstates the saving seen in the uninstrumented control.

To reproduce, use the [boundary comparison](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile), using `3b9d6718` as the reference. The 16 requests matched all 1,078 greedy output IDs and stop reasons. Restoring the 2,713-token prefix reproduced the same 22 IDs. At 64 Ki the control and trace matched the reference prompt digest, all 29 output IDs and the stop reason on every pass.

The [GPU tests](../../tests/nemochonk_cuda_test.cu) compare quantized inputs, scales, FP32 router inputs and projection outputs byte for byte. They also check four convolution history updates and KV entries with direct and device-supplied positions. All three native tests and five Python tests passed on the R9700 host. The gfx1100 path received a syntax check only.

The [forced-input test](#reproduce-long-graph-verification) compared single-token decode, four-row verification and rollback with direct two-row verification at six checkpoints through 256,000 positions. All 120 vocabulary rows matched byte for byte (31,457,280 finite FP32 logits), and all 48 GPU greedy winners matched the reference argmax. The B50 worker was off.

## Q6_K vocabulary projection and greedy selection

On gfx1201 with a Q6_K output matrix, the [protocol](../../src/nemochonk/protocol_hip.cpp) uses `decode_greedy` for single-token steps at zero temperature with no active penalties or logit bias. The first output still uses the saved prompt logits, which permits prefix reuse with different sampling options. Requests that need modified logits or sampling probabilities keep full FP32 outputs. MTP verification keeps its multi-row implementation.

The [greedy HIP graph](../../src/nemochonk/engine_hip.cu) has a separate cache entry from ordinary single-row execution. Its last two dispatches perform the following work.

1. The final stream read normalizes and quantizes 3,072 values while clearing an eight-byte result in the idle logits workspace. The clear runs on every replay.
2. The [vocabulary kernel](../../src/nemochonk/kernels.cuh) evaluates all 262,144 rows in the original Q6_K layout with the same dot products and FP32 addition order. One lane per wave submits a 64-bit unsigned atomic maximum. The high bits encode the ordered logit and the low bits encode the complemented token ID. Equal scores select the lowest ID, with both signed zeros treated as equal.

The host retrieves just this eight-byte result. The previous path copied a 1 MiB FP32 row and scanned it on the CPU. The model weights, context allocation and workspace sizes are unchanged.

### Single-token vocabulary measurements

On 2026-12-20 we compared the saved `d8167c3b` runs with fused selection on the R9700. The DMix-Q2_K runs used greedy decoding, 512-token chunks and HIP graphs with B50 drafting off. All 14,336 expert pairs stayed resident and the measured requests uploaded no experts.

| Metric | CPU selection | Fused selection |
| --- | ---: | ---: |
| 16-request suite tok/s | 96.51 | 98.38 |
| 64 Ki control tok/s | 89.08 | 90.63 |
| 64 Ki control ms/step | 11.226 | 11.034 |
| 64 Ki ten warm replays tok/s | 89.21 | 90.77 |
| Output bytes copied to host per step | 1,048,576 | 8 |
| 64 Ki GPU dispatches/step | 724 | 723 |
| 64 Ki direct kernel launches outside the graph per step | 3 | 0 |
| Vocabulary projection GPU ms/step | 1.044 | 1.034 |
| Final read, quantization and projection GPU ms/step | 1.052 | 1.040 |

Uninstrumented decode throughput rose **1.94%** on the short suite and **1.74%** at 64 Ki. Each build used one control process per workload. The short suite includes warm-up and 1,062 timed decode steps. The 64 Ki control reserved 256,000 positions and included graph capture. The first pass and ten replays covered the same 28 positions each, for 308 timed steps in total.

The separate rocprofv3 traces recorded 308 graph launches in each build. The previous build also issued 924 direct kernel launches. The new projection duration includes selection. The previous duration excludes the CPU scan. The small change in projection time accounts for little of the 0.192 ms reduction per control step. The previous trace recorded 308 full vocabulary transfers averaging 0.042 ms each. The new trace shows synchronous HIP copy calls but no separate DMA events for the eight-byte reads. Transfer sizes come from the engine's copy arguments.

### Greedy parity checks

Use the [boundary comparison](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile), using `d8167c3b` as the reference. The 16 requests matched all 1,078 greedy output IDs and stop reasons. On the 2,713-token prefix the [boundary test](../../tools/nemochonk/bench_splitkv.py) requests full logits with a neutral bias and then returns to greedy selection. Both replays reproduced all 22 IDs. At 64 Ki the control and trace matched the reference prompt digest, all 29 output IDs and the stop reason on every pass.

The [GPU tests](../../tests/nemochonk_cuda_test.cu) check negative scores, cross-block ties, signed zeros, infinities, NaNs, stale winner data and a zero input. All three native tests and five Python tests passed on the R9700 host. The gfx1100 path received a syntax check only.

The [forced-input test](#reproduce-long-graph-verification) checked six windows through 256,000 positions against uncaptured two-row verification. All 48 single-token greedy winners and 48 four-row verification winners matched the reference argmax. The independent full-logit, verification and rollback checks matched all 120 vocabulary rows byte for byte (31,457,280 finite FP32 logits). The B50 worker was off.

We also replayed the same 41-token JSON prompt with a 48-token cap in six successive requests. The sequence covered greedy selection, a +99 bias on ID 7, repetition/frequency/presence penalties of 1.3/0.4/0.2, temperature 0.8 with top-p 0.88 and seed 421, a two-token thinking budget and greedy selection again. With graphs enabled and disabled, each run matched all 264 reference IDs and six stop reasons.

## Q6_K residual writes and expert normalization

During single-token decode on gfx1201, the [Q6_K output kernel](../../src/nemochonk/kernels.cuh) assigns each output row to one Wave32. The first lane mixes that row directly into its three residual streams. The 768-column expansion adds the shared FFN output before mixing. The recurrent, attention and dense FFN outputs use the projected value alone. All four variants retain the original ordered dot products, reduction tree and stream mixing expression.

The 28 routed layers combine ten expert outputs each. Every thread accumulates three independent coordinates in registers, keeping the expert order within each coordinate and the original order of the three squares. The 256-thread RMS reduction and per-wave quantization keep their previous grouping. This eliminates the intermediate FP32 store and reload. The four dense FFNs also quantize the normalized input during the stream read. The [engine](../../src/nemochonk/engine_hip.cu) reuses the existing workspace. Multi-row prefill and verification continue to use separate operations.

### Single-token results

On 2026-12-20 we compared the saved `35360818` runs with the updated R9700 kernels. Both builds used DMix-Q2_K, 512-token chunks, HIP graphs and greedy decoding with B50 drafting off. All 14,336 expert pairs stayed resident and the measured requests uploaded no experts.

| Metric | Previous | Fused |
| --- | ---: | ---: |
| 16-request suite tok/s | 98.38 | 102.40 |
| 64 Ki control tok/s | 90.63 | 94.20 |
| 64 Ki control ms/step | 11.034 | 10.615 |
| 64 Ki ten warm replays tok/s | 90.77 | 94.31 |
| 64 Ki GPU dispatches/step | 723 | 647 |

Uninstrumented decode throughput rose **4.09%** on the short suite and **3.94%** at 64 Ki. Each build used one control process per workload. The short suite includes warm-up and 1,062 timed decode steps. The 64 Ki control reserved 256,000 positions and included graph capture. The first pass and ten replays covered the same 28 positions each, for 308 timed steps in total.

Separate rocprofv3 traces measured the following GPU milliseconds per step. The previous projection times include the immediately following `write_streams` dispatch. The fused times include the equivalent residual write inside the projection. All times exclude gaps between kernels.

| Operation | Calls per step | Previous | Fused | Time saved |
| --- | ---: | ---: | ---: | ---: |
| Recurrent output, 1,536 columns | 32 | 0.3052 | 0.2632 | 13.77% |
| Attention output, 4,096 columns | 8 | 0.1728 | 0.1663 | 3.75% |
| Dense FFN down, 12,288 columns | 4 | 0.2093 | 0.2059 | 1.59% |
| Expert expansion, 768 columns | 28 | 0.1812 | 0.1356 | 25.19% |
| All four output projections | 72 | 0.8684 | 0.7710 | 11.22% |
| Expert combination, normalization and quantization | 28 | 0.2651 | 0.0722 | 72.78% |

To reproduce, use the [boundary comparison](#reproduce-the-comparison) with `--check-prefix` and the [repeated profile procedure](#reproduce-the-repeated-decode-profile), using `35360818` as the reference. The 16 requests matched all 1,078 greedy output IDs and stop reasons. Full logits and greedy selection both reproduced the same 22 IDs on the restored 2,713-token prefix. At 64 Ki the control and trace matched the reference prompt digest, all 29 output IDs and the stop reason on every pass.

The [GPU tests](../../tests/nemochonk_cuda_test.cu) compare every FP32 residual stream value for all four shapes and check 64 combinations of expert inputs against separate normalization and quantization, including all-zero weights. All three native tests and five Python tests passed on the R9700 host. The gfx1100 path received a syntax check only.

The [forced-input test](#reproduce-long-graph-verification) compared six windows through 256,000 positions with direct two-row verification. Single-token decode, four-row verification and rollback matched all 120 vocabulary rows byte for byte (31,457,280 finite FP32 logits). The 48 single-token winners and 48 verification winners matched the reference argmax. This check ran without a B50 worker.

## Reproduce the kernel profile

Use the [HIP build instructions](README.md), select the dedicated GPU using its UUID and stop other workloads on that device. Put rocprofv3 on PATH. Use a fresh output directory for each capture.

```sh
out=$(mktemp -d)
python3 tools/nemochonk/profile_hip.py "$GGUF" --exe build-hip/tintero --out "$out"
python3 tools/nemochonk/summarize_hip.py "$out" > "$out/summary.json"
```

The runner uses the server protocol with QUIT so the profiler can flush its CSV files. The summarizer separates chunks at `embed`, validates grid sizes, projection counts and control tokens, and infers Q6_K shapes from the most recent quantization grid within each chunk. It uses correlation IDs to match GPU dispatches to direct launches or graph replays. Launch calls recorded during capture have no corresponding GPU dispatch.
