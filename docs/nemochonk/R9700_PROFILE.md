# NemoChonk on Radeon AI PRO R9700 · HIP profile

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

1. **Reuse input quantization and target Q6_K decode.** In [engine.cu](../../src/nemochonk/engine.cu), Q, K, V, gate, alpha and beta consume the same input in 32 recurrent layers. Q, K, V and index K do so in eight attention layers. Sharing one quantization within each group could remove 32 × 5 + 8 × 3 = 184 of 441 quantize launches per short decode step. All 441 together cost 0.670 ms in the trace. Measure reuse independently from changes to [project](../../src/nemochonk/projections.cuh). Start Q6_K microbenchmarks with 3,072 → 9,216 (32 calls, 1.338 ms per step) and 3,072 → 262,144 (one call, 1.077 ms). Compare weight access patterns and instruction counts before changing packing.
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

## Reproduce the kernel profile

Use the [HIP build instructions](README.md), select the dedicated GPU using its UUID and stop other workloads on that device. Put rocprofv3 on PATH. Use a fresh output directory for each capture.

```sh
out=$(mktemp -d)
python3 tools/nemochonk/profile_hip.py "$GGUF" --exe build-hip/tintero --out "$out"
python3 tools/nemochonk/summarize_hip.py "$out" > "$out/summary.json"
```

The runner uses the server protocol with QUIT so the profiler can flush its CSV files. The summarizer separates chunks at `embed`, validates grid sizes, projection counts, control tokens and HIP launch counts, and infers Q6_K shapes from the most recent quantization grid within each chunk. This handles both the baseline and shared inputs. Revisit these checks if a future experiment fuses kernels or changes the workspace layout.
