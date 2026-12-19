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

## Experiments in priority order

1. **Reuse input quantization and target Q6_K decode.** In [engine.cu](../../src/nemochonk/engine.cu), Q, K, V, gate, alpha and beta consume the same input in 32 recurrent layers. Q, K, V and index K do so in eight attention layers. Sharing one quantization within each group could remove 32 × 5 + 8 × 3 = 184 of 441 quantize launches per short decode step. All 441 together cost 0.670 ms in the trace. Measure reuse independently from changes to [project](../../src/nemochonk/projections.cuh). Start Q6_K microbenchmarks with 3,072 → 9,216 (32 calls, 1.338 ms per step) and 3,072 → 262,144 (one call, 1.077 ms). Compare weight access patterns and instruction counts before changing packing.
2. **Reduce the cost of attention at longer contexts.** The [attention kernel](../../src/nemochonk/kernels.cuh) assigns one block per head and token. Test splitting the key dimension during decode. Benchmark at 2,047, 2,048, 2,049 and near 4,096 positions with the same continuation. Keep selection tie breaks and check logits for changes in reduction order. At 2,713 tokens the attention kernel alone costs 4.265 ms versus 0.607 ms for index selection.
3. **Batch expert projections for prefill.** At 870 tokens the routed IQ2_XS up projection accounts for 17.3% and IQ2_XXS down for 12.6% of all prefill kernel time. Group repeated expert IDs within a chunk, measure the sorting cost and preserve the original order in the final combine. Test separately from dense Q6_K tiling.
4. **Evaluate HIP Graphs after reducing launch count.** Compare uninstrumented latency with eager execution using the same inputs. Trace gaps include profiler overhead. A graph must handle changing KV positions and the transition to sparse attention.

For each experiment keep the same resident model, alternate baseline and candidate runs, compare generated IDs and report medians for both phases. Any accuracy differences require a separate numerical check.

## Reproduce

Use the [HIP build instructions](README.md), select the dedicated GPU using its UUID and stop other workloads on that device. Put rocprofv3 on PATH. Use a fresh output directory for each capture.

```sh
out=$(mktemp -d)
python3 tools/nemochonk/profile_hip.py "$GGUF" --exe build-hip/tintero --out "$out"
python3 tools/nemochonk/summarize_hip.py "$out" > "$out/summary.json"
```

The runner uses the server protocol with QUIT so the profiler can flush its CSV files. The summarizer separates chunks at `embed`, validates grid sizes, projection counts, control tokens and HIP launch counts, and infers Q6_K shapes from the preceding quantization grid. It assumes the dispatch layout at this revision. Update the shape and count checks if a future experiment fuses kernels or reuses quantization.
