# Radeon AI PRO R9700 development notes

## Scope for review

This branch targets single-GPU HIP inference. The test card is an AMD Radeon AI PRO R9700 (gfx1201). The test host runs Ubuntu 24.04 with ROCm Core 10.0.0, HIP 7.15 and a Ryzen 3 2200G with 5.7 GiB of usable RAM. A SATA HDD holds the stock ggml-org Inkling-2-Mini IQ4_NL GGUF. Its SHA-256 is `cbdf3fa9dc50a4124977980f37da4f1fa764b0cfe800d275cd43d26ce2a81af4`.

## Decisions

* Keep the initial 32,768-position FP8 preset available as a reference. Measure the effect of compute settings with the same model, context, chunk size and sampling.
* Use native contiguous accumulator rows in the dense and expert matrix products on gfx12. Output element i belongs to row 8 × half-wave + i. Choosing the row at store time removes four cross-lane transfers per A fragment. The gfx1201 attention kernel below also uses native PV output rows. Other targets keep their existing attention layout.
* Apply the existing IQ4_NL cancellation check to grouped gate and up projections on gfx12. Ten bitwise comparisons failed on the R9700 before the fix. Keep the original tolerances.
* Stage mapped expert weights through two 64 MiB buffers on RDNA 4 with `IK2_FAST_LOAD=1`. On this low-RAM machine the unstaged load repeatedly read the same file regions. The first successful staged load took 211 seconds. Exclude loading from token rates.
* Keep the CMake defaults at gfx1100 and gfx1151. The HIP Docker build also emits gfx1201 code, increasing build work and potentially image size. The CUDA and Metal presets are unchanged.

## Results

All rates are tokens per second on the R9700. The baseline uses [the original preset](inkling2-mini/ik2-mini-gfx1201.json). [Decode](inkling2-mini/ik2-mini-gfx1201-decode.json) keeps baseline prefill and enables graph pairing, vectorized projections and decode reductions. [Fast](inkling2-mini/ik2-mini-gfx1201-fast.json) combines WMMA expert and dense projections, fused SwiGLU, flash attention, tiled Q8 and decode optimizations. This comparison measures the combined changes. It does not isolate a gain for each setting.

| Profile | Input tokens | Prefill | Decode | Prefill seconds, three runs | Decode seconds, three runs |
| --- | ---: | ---: | ---: | --- | --- |
| Baseline | 512 | 738.82 | 72.40 | 0.689, 0.891, 0.693 | 0.894, 0.884, 0.884 |
| Decode | 512 | 744.19 | 92.89 | 0.687, 0.694, 0.688 | 0.688, 0.689, 0.689 |
| Fast | 512 | 1,646.30 | 97.12 | 0.311, 0.312, 0.311 | 0.658, 0.659, 0.659 |
| Baseline | 2,048 | 777.52 | 61.66 | 2.626, 2.644, 2.634 | 1.128, 0.991, 1.038 |
| Decode | 2,048 | 778.12 | 90.52 | 2.613, 2.632, 2.698 | 0.733, 0.706, 0.707 |
| Fast | 2,048 | 1,923.00 | 94.67 | 1.064, 1.070, 1.065 | 0.680, 0.675, 0.676 |

All three profiles returned `152717,13` (“ Paris.”) twice. Decode reproduced five of the six timed baseline sequences exactly. The second 2,048-token sample shared 29 output tokens before diverging. Its untimed warm-up also diverged after three tokens.

All six timed fast continuations diverged from baseline. Their common prefixes were 4, 2 and 2 tokens at 512, then 5, 50 and 3 tokens at 2,048. Greedy continuations can diverge after a small numerical change. These measurements do not establish equivalent answer quality. Keep both optimizations opt-in. Prefer Decode when closer agreement with the baseline matters and Fast when prompt throughput matters most. The engine reported 13,908 MiB free before graph capture with fast and 14,416 MiB with baseline.

### R9700 prefill chunk size

Use [Prefill](inkling2-mini/ik2-mini-gfx1201-prefill.json) for long prompts on the 32 GiB R9700 when the extra workspace fits. It changes only the Fast preset's chunk size from 512 to 4,096. At 4,096 input tokens, prefill throughput rose by 49.8% and median prefill time fell from 1.953 to 1.304 seconds. At 2,048 input tokens the gain was 47.7%. Short prompts of 512 tokens saw no median speedup.

These runs used the Fast settings and the same `3f43d5ac` executable throughout. Only `--chunk` changed. Larger chunks let more tokens share each expert's weights in a prefill pass. A 2,048-token prompt needs four passes at a chunk size of 512 and one at 2,048. The setting does not increase the 32,768-position context limit.

The table gives median tokens per second for three uncached requests. The last column counts consecutive output tokens that matched Fast from the start of each 65-token continuation, in prompt offset order.

| Input tokens | Chunk | Prefill | Decode | Common prefix with Fast |
| ---: | ---: | ---: | ---: | --- |
| 512 | 512 | 1,662.34 | 97.12 | 65, 65, 65 |
| 512 | 2,048 | 1,662.34 | 97.26 | 65, 65, 65 |
| 512 | 4,096 | 1,662.34 | 97.12 | 65, 65, 65 |
| 2,048 | 512 | 1,923.00 | 87.91 | 65, 65, 65 |
| 2,048 | 2,048 | 2,844.44 | 94.81 | 5, 5, 4 |
| 2,048 | 4,096 | 2,840.50 | 94.67 | 5, 5, 4 |
| 4,096 | 512 | 2,097.29 | 93.57 | 65, 65, 65 |
| 4,096 | 2,048 | 2,884.51 | 93.70 | 28, 46, 26 |
| 4,096 | 4,096 | 3,141.10 | 93.57 | 39, 18, 26 |

With 2,048-token chunks, median prefill time fell from 1.065 to 0.720 seconds for 2,048 input tokens and from 1.953 to 1.420 seconds for 4,096. Free VRAM before graph capture was 13,908, 13,170 and 12,198 MiB for chunk sizes 512, 2,048 and 4,096 respectively. All 3,072 experts remained on the GPU.

The 512-chunk control had variable decode times at 2,048 input tokens (0.751, 0.677 and 0.728 seconds versus 0.680, 0.675 and 0.676 in the earlier run). Treat this as a prefill improvement only. Changing chunk boundaries can change greedy outputs. All three configurations passed both short Paris checks. Answer quality on longer prompts remains unverified.

### Single-token decode on gfx1201

The [Prefill preset](inkling2-mini/ik2-mini-gfx1201-prefill.json) enables the IQ4_NL and planar Q8 paths used here. Rebuild the HIP binary to pick up the changes. No new environment variables are needed.

On the original binary, a separate `rocprofv3 --kernel-trace` run used the five-token Paris prompt and 17 output tokens. After sorting dispatches by start time, we measured the 15 intervals between consecutive final argmax kernels. IQ4_NL gate/up and down accounted for 23.9% and 12.0% of summed kernel time. Fused attention projections accounted for another 19.3%. These fractions exclude host time and gaps between dispatches.

* **IQ4_NL.** For eight picks at widths 2,304 and 1,152, each Wave32 processes one gate/up row or two down rows. Unrolling the eight-block steps exposes independent reads while retaining the lane reduction order and the cancellation check. Other shapes and grouped verification keep their existing launch dimensions.
* **Planar Q8.** Each wave covers 128 input channels per step. At width 2,304, three groups of six steps cover the entire row without a remainder. The 3,072-wide output projection keeps its existing unroll factor.
* **Expert counts.** The 128-expert router updates the usage counter in the lane that selected each expert. This saves one kernel launch per layer visit, or 48 per generated token with usage tracking enabled on this model.

#### End-to-end decode results

The control used `64b5d5c0` (the `3f43d5ac` engine with the Prefill preset). Both runs used the same GGUF, 4,096-token chunks, 32,768 positions, FP8 KV and greedy sampling. Each row shows the median of three uncached requests. Decode steps exclude the first output token. All 18 continuations matched the control exactly, covering 1,746 output token IDs. This comparison checks agreement with Prefill on the tested corpus only.

| Input tokens | Decode steps | Control tok/s | Tuned tok/s | Gain | Control prefill (s) | Tuned prefill (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 512 | 64 | 97.12 | 100.63 | 3.62% | 0.309 | 0.310 |
| 2,048 | 64 | 94.67 | 97.86 | 3.36% | 0.721 | 0.722 |
| 4,096 | 64 | 93.57 | 96.82 | 3.48% | 1.295 | 1.301 |
| 512 | 128 | 96.60 | 100.08 | 3.60% | 0.295 | 0.295 |
| 2,048 | 128 | 94.26 | 97.49 | 3.43% | 0.695 | 0.694 |
| 4,096 | 128 | 93.09 | 96.31 | 3.46% | 1.273 | 1.277 |

Use the normal CMake link order. An experimental link that placed the replacement object ahead of the static libraries produced different continuations and slower prefill. Replacing the object inside `libik2_kernels.a` and using the original link order restored agreement. Only the latter binary contributes to the table. See [the controlled BLAS comparison](#investigating-link-order) for a way to reproduce and isolate the discrepancy.

The HIP indexed test now includes a single token with eight IQ4_NL picks. It compares hidden values, down projections and the combined output bit for bit with grouped verification. On the R9700 the final library passed 894 default checks, 896 with the Prefill environment, 50 indexed checks and 196 grouped checks.

The modified translation unit passed syntax checks for gfx1100, gfx1151, gfx1200 and gfx1201. In the gfx1100 and gfx1151 device builds, all 134 original functions retained their instruction counts. Disassembly differences in those functions were address offsets in scalar adds. Both builds also contain two extra kernel specializations that the host selects only on gfx1201. No other GPU was tested physically.

### Earlier kernel experiments on gfx1201

The following experiments used synthetic inputs and HIP events. The initial chunk comparison kept the kernels from `3f43d5ac` unchanged. The later decode work combined changes in wave geometry and loop unrolling.

* **Prefill.** Explicitly selecting eight FP16 values per lane from shared memory changed the dense FP16 median by less than 1% at the default K depth of 32. The compiler already emitted 128-bit LDS reads for the IQ4_NL fused gate/up kernel. Replacing masked reads for padded rows with reads from valid rows made both IQ4_NL projections slower in a test with 32 active rows per 64-row tile.
* **Decode.** For each projection, we tested 1, 2 and 4 rows per wave with 1, 2, 4 and 8 waves per block. We rotated through eight sets of eight experts with widths 2,304 and 1,152. Results are medians of three runs, each with 64 warm-up launches and 11 intervals of 80 launches. The fastest IQ4_NL gate/up and down variants took 49.60 and 26.51 µs versus 51.23 and 27.32 µs with the current settings. Q8_0 took 76.39 and 40.53 µs versus 76.47 and 40.86 µs. The small differences in these isolated kernels do not establish an end-to-end decode gain.

## Measurement protocol

Use the native `--serve-ik2` protocol, one stream, greedy decoding and FP8 KV. Use 512-token chunks for the original profiles. For the chunk comparison, run Fast with chunks of 2,048, 512 and 4,096 in that order and include the 4,096-token input. Check the greedy output for “The capital of France is” before and after timing. Warm up on 128 input tokens with 17 generated tokens. For each of 512 and 2,048 input tokens, take three slices of the frozen `data/bench-corpus/prompt_8k.txt` at token offsets 0, 1 and 2. Require zero cached tokens and 65 output tokens per sample. Report median input tokens per prefill second and median 64 divided by decode seconds. The first output token comes from prefill.

### Repeat the timing portion

Run from the repository root with the HIP binary, model and tokenizer installed as in [the R9700 guide](HIP-PORT.md#radeon-ai-pro-r9700). Select the R9700 with `ROCR_VISIBLE_DEVICES` on multi-GPU hosts. Run each profile in a separate process with no external `IK2_*` overrides. Use commit `31ecbc9a` for the original baseline binary. The optional second argument overrides the preset's chunk size. For the decode comparison, use the Prefill preset and run the second series in reverse offset order as shown below.

```sh
python3 - docs/inkling2-mini/ik2-mini-gfx1201-fast.json <<'PYTHON'
import json, os, sys
from pathlib import Path
from statistics import median
from types import SimpleNamespace
from tools.ik2_bench import maya_requests
from tools.strata_tokenizer import Tokenizer

cfg = json.loads(Path(sys.argv[1]).read_text())
os.environ.update(cfg["env"])
tok = Tokenizer.from_dir(cfg["tokenizer"])
ids = tok.encode(Path("data/bench-corpus/prompt_8k.txt").read_text())


def option(name):
    return cfg["args"][cfg["args"].index(name) + 1]


chunk = int(sys.argv[2] if len(sys.argv) > 2 else option("--chunk"))
args = SimpleNamespace(engine=cfg["exe"], model=option("--model"), chunk=chunk,
                       report=False, draft=None, temperature=0, top_p=1)
with maya_requests(args, int(option("--max-context"))) as (request, _):
    smoke = [371, 151451, 149879, 151194, 149884]
    request(smoke, 2)
    request(ids[8:136], 17)
    for steps, offsets in [(64, (0, 1, 2)), (128, (2, 1, 0))]:
        for n in (512, 2048, 4096):
            times = [request(ids[i:i+n], steps + 1) for i in offsets]
            print(n, steps, times, median(n / p for p, _ in times), median(steps / d for _, d in times))
    request(smoke, 2)
PYTHON
```

### Isolated matrix multiplication

The dense FP16 test used 512 rows, 3,072 input channels and 2,304 output channels. Each measurement used 100 warm-up calls and 21 HIP event intervals of 100 calls. The six runs used the order old, new, new, old, old, new. Their medians were 130.623, 131.531 and 135.215 µs before the store change and 128.674, 130.247 and 128.459 µs after it. The output checksum matched in all six runs. The median duration fell by 2.2% with some run-to-run variation. Treat that figure as a microbenchmark, separate from the combined preset measurements.

## Validation boundaries

The R9700 is the only physical GPU in this comparison. Cross-compilation checks code generation. It cannot establish runtime parity on other GPUs. Keep hardware claims specific to the tested card and model.

The active HIP compiler passed syntax checks on the five changed HIP translation units targeting gfx1100, gfx1151, gfx1200 and gfx1201 together. For `ik2_rdna3.hip`, the device ELF `.text` sections on gfx1100 and gfx1151 each matched the corresponding build from `main` (`a33fb539`) byte for byte with the same compiler and release flags. This comparison covers that translation unit only.

The preprocessed device source for `ik2_matmul_kernels.cu` also matched `main` on both gfx11 targets after ignoring blank lines. On the R9700, 894 kernel checks passed with the default environment and 896 with the fast settings. The DFlash2, indexed verification and grouped MoE tests passed. The local Python compatibility, settings and metrics suites passed all 14 tests. CUDA, Metal, Windows, high concurrency and full-context performance were outside this test run.

## Quality and context checks on gfx1201

The original and Prefill presets use the same IQ4_NL model, greedy decoding and the direct answer channel. This is a small regression fixture with eight questions per subject. The code questions test Python output prediction. They do not measure writing programs or solving tasks with a reasoning budget.

Run from the repository root with the dependencies used by `tests/ik2_multiple_choice.py`. The output directory holds the raw responses and per-question JSONL scores. Use `--engine PATH` to test a separate build or `--score PATH` to rescore a matching engine log. Keep each run in a separate directory. The script rejects overlapping reference and output logs, including hard links and symlinks, before writing any files.

```sh
python3 tests/ik2_r9700.py docs/inkling2-mini/ik2-mini-gfx1201.json /tmp/r9700-original
python3 tests/ik2_r9700.py docs/inkling2-mini/ik2-mini-gfx1201-prefill.json /tmp/r9700-prefill --extended
python3 tests/ik2_r9700.py docs/inkling2-mini/ik2-mini-gfx1201-prefill.json /tmp/r9700-candidate --extended \
  --engine /path/to/candidate/tintero --compare /tmp/r9700-prefill/engine.log
```

The short questions have no shared archive. For the second pass the engine warms a 2,048-token archive from the frozen 8K prompt and must reuse it for every question. The original preset ran at its 32K capacity. The extended run overrides only the context limit to 131,072. Its first ten requests warm up and measure uncached decode with 128 timed steps at offsets 0, 1 and 2. Compare binaries using the same preset and capacity.

| Profile and input | Reasoning | Python | Facts | Total |
|---|---:|---:|---:|---:|
| Original, short | 3/8 | 4/8 | 8/8 | 15/24 |
| Prefill, short | 3/8 | 4/8 | 8/8 | 15/24 |
| Original, archive | 3/8 | 4/8 | 8/8 | 15/24 |
| Prefill, archive | 4/8 | 4/8 | 8/8 | 16/24 |

All 24 short answers agreed. With the archive, reasoning question 1 changed from C to B (correct) and question 7 from B to C (both wrong). All answers parsed. This sample cannot establish an overall quality gain.

The retrieval test places a four-word phrase halfway through repeated background text. Each input leaves 64 positions for output. A second request appends one token to the input and times 32 decode steps after prefix reuse. These are single samples per depth, with a different phrase at each depth.

## R9700 attention tuning

The fused Q8 projection takes about 19% of the earlier short-context decode trace. Sweeping 1, 2, 4 and 8 waves per block and unroll factors 6, 9 and 18 produced small differences among the best variants. In a follow-up alternating four and eight waves, sliding projections took 39.39 and 39.28 µs, full projections 30.91 and 30.81 µs. Loading 24 scales per wave and broadcasting them also failed to improve either shape. Keep the existing four waves and six steps. These synthetic runs used K=2,304, 8,576 or 6,528 Q8 rows, 24 or 88 FP16 side rows and 16 rotating weight sets. Each sample used 100 warm-up launches and nine intervals of 100 timed launches.

For attention itself, gfx1201 now permutes the K fragment index within each 256-byte LDS row. For row-major values it also permutes the destination columns during the transpose. The reader reverses each permutation with the same XOR. Already transposed paged values keep their original layout. This spreads the accesses across LDS banks without increasing the allocation. Read staged keys in even/odd order so that QK masking and softmax summation order stay unchanged. PV can use native contiguous accumulator rows as long as both rescaling and the final store use the same mapping. Non-staged QK retains the adapter.

Isolated FP8 results in µs per call, including split reduction, on gfx1201. The input used 24 query heads, eight KV heads, width 128, a linear cache and full attention. Prefill used four waves and eight splits for 512 queries. Staged single-token decode used 128 splits. Run order was old, new, new, old. Each entry averages two medians of nine HIP event intervals of four prefill or 100 decode calls. Output checksums agreed at all six shapes.

| Keys | Prefill before | Prefill after | Decode before | Decode after |
|---:|---:|---:|---:|---:|
| 1,024 | 391.17 | 274.01 | 56.82 | 55.04 |
| 8,192 | 3,095.65 | 1,967.16 | 128.65 | 117.66 |
| 32,768 | 11,728.62 | 7,468.27 | 357.15 | 319.89 |

Native rows alone changed the 32K prefill result by less than 1%. Padding K by one fragment reduced it to about 8.58 ms. The XOR layout reduced it further and retained the original allocation. These are kernel measurements. The full model also spends time in projections, experts, cache management and other work.

### End-to-end results

The Prefill profile at 131,072 positions on `5765fee8` was the control for the same profile with the attention change. All 65 responses matched in token IDs, input length, prefix reuse and finish reason. Both builds retrieved all three phrases exactly. The largest prompt used four KV slabs. Device-wide VRAM usage sampled during the control run was about 21.6 GiB with all experts resident. This is a point measurement, not a peak or a guarantee for other models.

| Uncached input | Prefill before (s) | Prefill after (s) | Decode before (tok/s) | Decode after (tok/s) |
|---:|---:|---:|---:|---:|
| 32,704 | 12.426 | 10.649 | 77.86 | 79.60 |
| 65,472 | 30.583 | 25.279 | 64.39 | 66.25 |
| 131,008 | 86.100 | 66.131 | 48.63 | 50.63 |

For shorter inputs the medians of three samples show a prefill benefit and very little change in decode. All rates below are tokens per second.

| Input | Prefill before | Prefill after | Decode before | Decode after |
|---:|---:|---:|---:|---:|
| 512 | 1,615 | 1,673 | 100.39 | 100.31 |
| 2,048 | 2,771 | 2,926 | 97.78 | 97.71 |
| 4,096 | 3,094 | 3,290 | 96.60 | 96.53 |

On the R9700 the new build passed 894 default, 896 Prefill, 50 indexed verification and 196 grouped checks. HIP syntax checks passed for gfx1100, gfx1151 and gfx1200. Only gfx1201 was tested on hardware.

## Investigating link order

We compared two builds of `5765fee8` on the same host. One replaced the matmul object inside the static archive. The other linked the identical object ahead of the archive. All twelve embedded gfx1201 code objects had matching SHA-256 digests as a set. Their order differed. For both builds we used the Prefill preset with a 32K limit and recorded kernel dispatches with `rocprofv3 --kernel-trace --stats`. Use a fresh file for each capture because the engine appends records.

1. Set `IK2_CAPTURE_ATTN_RESIDUALS` and `IK2_CAPTURE_PREFILL_RESIDUALS` to separate paths before starting the engine. Generate 65 tokens greedily on the first 512 tokens of the frozen 8K prompt, then on its first 2,048 tokens. The second request reuses 512 tokens. Do not compare it with an uncached 2K run.
2. Compare each pair of capture files in record order. Each record contains three native int32 values (zero-based visit, absolute position and width), then that many FP32 values. Each stage yielded 96 records of width 2,304. Compare bytes first, then inspect the first changed row.
3. Sort the two kernel traces by start timestamp. Compare kernel names and grid and workgroup dimensions, ignoring addresses, IDs and timing. Profiling and synchronizing at each capture make these runs unsuitable for throughput comparisons.

On both prompts, visits 0 through 17 agreed bit for bit at both capture points. The first observed difference was after attention at visit 18, the start of the second pass through the looped core. Maximum absolute differences at that point were 0.000263 and 0.000232. Both runs dispatched 103,244 kernels. All 960 differences in kernel name or launch geometry were FP32 BLAS products. The transposed products used 64×64×32 versus 128×128×8 tiles, and the non-transposed products used 256×128×8 versus 256×64×8 tiles. This includes the products around `loop_gate_mix` and `loop_gate_blend` when message gating starts. Relative bias also uses BLAS earlier, so the first different dispatch precedes the first observed change in the last-token state.

Repeating both runs with `ROCBLAS_USE_HIPBLASLT=0` in the engine environment removed the discrepancy. All 103,371 dispatches matched by name and geometry. Both pairs of capture files matched byte for byte (96 attention and 96 post-layer records), as did both 65-token continuations. The first continuation differed from the original default-backend run. Changing the backend can itself change rounding and greedy output.

This isolates BLAS algorithm selection as a source of divergence. It does not show that link order alone determines the selection. For reproducibility checks on this host, set the variable on **both** processes, use the normal CMake link and take a new reference. Only the dedicated reproducibility preset sets this variable. Keep it out of the performance presets pending broader measurements. All end-to-end attention results above used the default BLAS backend.

## Speculative decoding and concurrent requests

Run from the repository root with the Prefill preset, its tokenizer and GGUF in place.
Use the Inkling-2-Mini MTP and DFlash2 checkpoints described in [Presets](PRESETS.md).
Each invocation loads the target once. Keep the same binary and ROCm environment throughout.

```bash
set -e
sweep() {
    python3 tests/ik2_spec_sweep.py --engine build-ik2/tintero \
        --preset docs/inkling2-mini/ik2-mini-gfx1201-prefill.json "$@"
}
sweep >plain1.jsonl 2>plain1.log
sweep --width 8 --reference plain1.jsonl >plain8.jsonl 2>plain8.log
sweep --reference plain1.jsonl --draft models/mtp.safetensors >mtp1.jsonl 2>mtp1.log
for slots in 1 8; do
    sweep --width "$slots" --reference "plain$slots.jsonl" --draft models/dflash2/model.safetensors \
        >"df$slots.jsonl" 2>"df$slots.log"
done
```

Each JSONL row records a one-based `pass_number` for its concurrency level.
With `--repeat`, supply either one reference pass per level to reuse throughout,
or the same number of passes as the measured run. Repeated references match by
concurrency and pass. A single-slot reference applies to every concurrency level.
Older logs without pass numbers use file order within each level.

The native server receives the first eight lesson prompts from `tests/ik2_batch_decode.py`
at temperature zero with a fixed 128-token output. Before each concurrency level, a
separate wave generates 32 tokens per slot to warm up the server. Each measured wave
starts together and drains before the next one starts. Eight slots share the preset's
32,768 positions (4,096 per slot). A dedicated single-slot process gets the full context.
Prompts are short. These numbers exclude model load, HTTP, tokenization and network time.

* Aggregate throughput divides 1,024 tokens by the sum of wave durations through the last DONE.
* Per-request decode measures 127 tokens from the first token until DONE. TTFT measures
  time from wave submission to the first token. Both columns report medians across eight requests.
* Each JSONL row includes token IDs in prompt order and zero-based indices of responses
  differing from the reference. A null mismatch field means there was no comparison.
* Stderr includes `SPEC_METRICS` records. Exclude warmups before summarizing, for example
  `grep '^SPEC_METRICS ' df1.log | tail -n 8 | python3 tools/spec_metrics.py /dev/stdin`.

### Repeatable adaptive DFlash2 checks on the R9700

The [greedy reproducibility preset](inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json)
sets `IK2_DRAFT_DETERMINISTIC=1`, `ROCBLAS_USE_HIPBLASLT=0` and
temperature zero. It defaults to a dedicated single slot. Rebuild
the engine and restart the process after changing presets.

On gfx1201 this preset also selects `IK2_DECODE_PROJ=2`. When the
adaptive verifier falls back to one row, the attention sink, dynamic
K/V projections and router use the same FP32 summation order as in a
block. This changes some greedy responses compared with mode 1.
The standard performance profiles still use mode 1.

For cross-load checks, keep the same eight-slot server and compare
waves of 1, 2, 4 and 8 requests. Use temperature zero explicitly
if the client overrides it. See the [projection measurements](RDNA4-158-validation.md#matching-single-row-projections-on-gfx1201).

To compare a dedicated server with a multi-slot server, add
`"IK2_DRAFT_SEQUENCE_VERIFY": "1"` to the reproducibility preset's
`env` and restart. This keeps the full single-slot context and uses
the multi-slot verifier for DFlash2 windows. The switch is off by
default because it changes some dedicated greedy continuations.
Multi-slot servers use the optimized FP32-input Q8 projections
automatically on gfx1201.

On the R9700 the dedicated sequence verifier matched all 32 short
greedy continuations across the four loads of an eight-slot server.
The [FP32 Q8 measurements](RDNA4-158-validation.md#fp32-input-q8-sequence-verification-on-gfx1201)
include the dedicated control, timing protocol and limitations.

### R9700 results on 00ccbb12

One pass per configuration on the same 32 GiB gfx1201 card with IQ4_NL and FP8 KV.
The tested revision rejected batched MTP. See [batched MTP and DFlash2](HIP-PORT.md#batched-mtp-and-dflash2) for the current test procedure.
Single-slot results use the default adaptive controller. Rates are tokens per second.

| Dedicated server | Aggregate | Decode/request | TTFT (ms) | Exact vs plain |
|---|---:|---:|---:|---:|
| Plain | 91.6 | 103.1 | 165 | reference |
| MTP | 89.2 | 100.3 | 164 | 1/8 |
| DFlash2 | 99.2 | 110.8 | 165 | 0/8 |

DFlash2 accepted 56.1% of all neural proposals (75.2% of decisions), MTP 39.8%
(65.2% of decisions). These exclude adaptive suffix lookups. DFlash2 improved median
decode by 7.4% on these prompts. The first changed token followed 48–114 identical
tokens. A different greedy continuation alone does not establish a quality change.
No quality scoring or repeatability study was performed on these partial lessons.

| Eight-slot server | Active | Aggregate | Decode/request | TTFT (ms) | Exact vs plain at same load |
|---|---:|---:|---:|---:|---:|
| Plain | 1 | 91.2 | 102.8 | 160 | reference |
| DFlash2 | 1 | 90.2 | 101.7 | 165 | 0/8 |
| Plain | 2 | 98.8 | 57.5 | 366 | reference |
| DFlash2 | 2 | 84.9 | 49.0 | 322 | 8/8 |
| Plain | 4 | 123.2 | 36.2 | 613 | reference |
| DFlash2 | 4 | 95.7 | 27.4 | 615 | 8/8 |
| Plain | 8 | 140.1 | 21.1 | 1,189 | reference |
| DFlash2 | 8 | 102.9 | 15.6 | 1,242 | 8/8 |

The plain eight-slot server matched the dedicated reference on 8/8 prompts when
serving one request at a time and 1/8 at each higher load. This is why the commands
compare DFlash2 against plain output at matching concurrency. We also verified this
by directly comparing the recorded IDs. To compare every row against the dedicated
server instead, use `--reference plain1.jsonl` throughout.

Keep the existing defaults. Choose plain batching for aggregate throughput on this
workload. Evaluate dedicated DFlash2 separately when single-stream speed matters and
a change in greedy output is acceptable. Eight active requests contribute just one
timed wave, so repeat on representative traffic before sizing a deployment.

### gfx1201 grouped verification

A fixed-width DFlash2 trace with a 128-token prompt and 49 generated tokens showed
that IQ4_NL and Q8_0 grouped gate/up and down projections accounted for about 49%
of summed GPU kernel time from the first grouped gate/up dispatch onward. We used
`rocprofv3 --kernel-trace --stats` only to locate the cost. The timed runs below
had profiling disabled.

On gfx1201 the grouped block kernels now specialize on the 2,304 × 1,152 expert
shape. A wave processing one or two picks can use the actual count as a compile-time
constant even when the verification window is wider. Larger groups retain their
runtime count. This keeps the original lane assignment, FP16 inputs, dot products,
reduction order and SwiGLU. The indexed multi-slot path and preset defaults are
unchanged.

To reproduce, build the target at `00ccbb12` and the candidate separately. From
the candidate checkout, run the following for each executable with the same model,
tokenizer and environment. Use a fresh process for each configuration.

```bash
for mode in fixed adaptive; do
    set --
    if [ "$mode" = fixed ]; then set -- --draft-width 5; fi
    python3 tests/ik2_spec_sweep.py --engine "$ENGINE" --repeat 3 "$@" \
        --preset docs/inkling2-mini/ik2-mini-gfx1201-prefill.json \
        --draft models/dflash2/model.safetensors \
        >"$LABEL-$mode.jsonl" 2>"$LABEL-$mode.log"
done
```

Set `ENGINE` to the executable path and `LABEL` to a unique output prefix. Compare
the `ids` arrays across builds directly. Without a reference file, the script checks
subsequent passes against the first pass within each process. For each pass, sum
`verify_ms` across modes of the eight 128-token records, excluding the 32-token
warmup. The table reports medians across three passes with one slot. Each pass
uses the same eight prompts and 1,024 generated tokens described above.

| Mode | Build | Decode tok/s | Aggregate tok/s | TTFT ms |
|---|---|---:|---:|---:|
| Fixed 5 | Baseline | 102.47 | 91.60 | 169.9 |
| Fixed 5 | Specialized | 106.92 | 95.38 | 165.3 |
| Adaptive | Baseline | 112.28 | 100.17 | 165.8 |
| Adaptive | Specialized | 118.57 | 104.17 | 166.5 |

At width five both builds ran 388 verification windows per pass. Median total
verification time fell from 8,745 to 8,317 ms (4.9%). All 3,072 generated IDs
matched across the three paired passes. An earlier baseline with a paused GPU test
process still resident gave similar decode (102.35 tok/s) and verification time
(8,741 ms), but a lower TTFT (104.3 ms) and higher aggregate rate (95.96 tok/s).
The table uses the isolated rerun. The cause of the TTFT difference is unresolved.

Adaptive decode increased 5.6% and aggregate throughput increased 4.0%. The three
decode medians were 114.73, 112.28 and 112.09 before, then 115.70, 120.55 and
118.57 after. Timing feeds back into the controller. Even the baseline changed
four of eight greedy continuations between its first and second passes. Comparing
pass pairs across builds, 3/8, 3/8 and 4/8 continuations matched exactly. Use a
fixed window for a controlled parity check. These tests do not measure answer quality.

The R9700 passed 918 default and 920 Prefill kernel checks and all 220 grouped
checks. The grouped test now covers distinct and repeated picks for both weight
formats at the model dimensions. A separate synthetic comparison over window sizes
1–8 produced byte-identical hidden and down outputs. HIP syntax checks passed for
gfx1100, gfx1151 and gfx1200. Only gfx1201 ran on hardware.

### gfx1201 planar Q8 verification

The shared-input and separate-QKV kernels now use the same FP32 row product.
For gfx1201 with two through eight input tokens, specialize the 2,304 and 3,072
input dimensions and unroll the 128-element loop by three. The two shapes have
18 and 24 iterations respectively. This exposes independent loads without a
tail loop. The per-lane FMA chain, scale conversion and wave reduction are
unchanged. Single-token products, other shapes and other architectures retain
the generic loop. The optional FDOT2 path and the presets are unchanged.

Use the grouped verification procedure above with baseline `fdb3a806` and the
Q8 candidate. We ran fixed mode baseline first, then candidate, reversing the
order for adaptive mode. Each cell below is the median of three warm passes
in one process per build and mode on the same R9700.

| Mode | Build | Decode tok/s | Aggregate tok/s | TTFT ms |
|---|---|---:|---:|---:|
| Fixed 5 | Baseline | 106.83 | 95.27 | 164.9 |
| Fixed 5 | Q8 | 109.10 | 97.05 | 166.6 |
| Adaptive | Baseline | 117.51 | 103.15 | 166.4 |
| Adaptive | Q8 | 120.84 | 105.31 | 165.8 |

Fixed mode executed 388 verification windows per pass. The median summed verifier
time fell from 8,330 to 8,135 ms (2.3%). All 3,072 generated token IDs matched.
Decode medians by pass were 107.04, 106.83 and 106.78 before, then 109.12, 109.10
and 108.82 after. The small increase in fixed-mode TTFT was included in aggregate
throughput.

Adaptive decode medians were 117.51, 121.97 and 117.47 before, then 120.12,
122.97 and 120.84 after. Median decode improved 2.8% and aggregate throughput
improved 2.1%. Adaptive window counts varied between 241 and 272. Only 3/8,
5/8 and 3/8 greedy continuations matched across the paired passes. These short
single-slot runs measure speed, with no conclusion about answer quality,
multi-slot performance or statistical significance on other workloads.

The HIP test compares widths 2–8 with independent single-token products for both
input dimensions, both input layouts and a padded output stride. All 28 exact
checks passed in both the 946-check default and 948-check Prefill runs. A
separate synthetic comparison with the parent binary also matched byte for byte
in both run orders. HIP syntax checks passed for gfx1100, gfx1151 and gfx1200.
Hardware measurements cover gfx1201 only.

### R9700 grouped projection loops and DFlash2 retries

Starting at `1afd2c23`, the gfx1201 verifier already specialized groups with
one or two picks. Processing larger groups in pairs reread the same weights
and did not help. Instead, expose three of the nine gate/up iterations at
a time for IQ4_NL. Unrolling all nine slowed down wide windows. For down,
unroll all five iterations for IQ4_NL and Q8_0. The final iteration only has
four blocks, so keep the lane bounds check. The weight layout, dot products,
accumulator order and reduction are unchanged. Only the gfx1201 dispatch
for 2,304 input channels and 1,152 intermediate channels selects these factors.

Isolated HIP event timings in microseconds on the R9700, median of six runs
per binary, alternating candidate, baseline, baseline, candidate three times.
Each interval covers 120 launches after ten warmups. For a window of T tokens,
use 8T picks. The first expert receives T picks, every fifth group starting
at group 1 receives up to two, and the rest receive one. Use distinct device
storage for each expert. The FP16 hidden rows and FP32 output rows matched
byte for byte at widths 1 through 8 for both formats.

| Format | Width | Gate/up before | Gate/up after | Down before | Down after |
|---|---:|---:|---:|---:|---:|
| IQ4_NL | 3 | 70.89 | 64.80 | 54.53 | 41.33 |
| IQ4_NL | 5 | 163.15 | 155.78 | 88.96 | 68.26 |
| IQ4_NL | 8 | 250.87 | 240.91 | 157.19 | 117.55 |
| Q8_0 | 5 | 268.18 | 268.22 | 150.89 | 140.94 |

To check adaptive retries, use the same DFlash2 setup as above. With
`--draft-probe 0` the controller retries immediately when its acceptance
estimate favors plain decoding. It still chooses the verification width
from draft confidence. With 2 or 8 it may emit that many plain tokens before
retrying. Use `--draft-width 5` separately to check token parity.

```bash
for probe in 8 2 0; do
  python3 tests/ik2_spec_sweep.py --engine "$engine" \
    --preset docs/inkling2-mini/ik2-mini-gfx1201-prefill.json \
    --draft "$draft" --draft-probe "$probe" --repeat 3 > "probe-$probe.jsonl"
  python3 tests/ik2_spec_sweep.py --engine "$engine" \
    --preset docs/inkling2-mini/ik2-mini-gfx1201-prefill.json \
    --draft "$draft" --draft-probe "$probe" --repeat 2 \
    --prompt-offset 8 --count 16 > "holdout-$probe.jsonl"
done
```

The exploratory sweep used one model load per binary. A temporary benchmark
driver selected the mode before request reset and reinitialized SpecCtl when
the mode changed. It kept the trained cost estimates when moving from the
first eight lessons to the next sixteen in the same mode. The driver is
excluded from the production build. We used the first eight lessons for
tuning and lessons 9–24 as a separate check, with 128 greedy tokens per
request. Results are medians of three and two passes respectively.

| Build | Retry after plain tokens | First 8 decode tok/s | First 8 aggregate tok/s | Next 16 decode tok/s | Next 16 aggregate tok/s |
|---|---:|---:|---:|---:|---:|
| Baseline | 8 | 120.80 | 105.76 | 127.70 | 110.29 |
| New MoE | 8 | 122.25 | 105.66 | 127.29 | 111.34 |
| New MoE | 2 | 124.32 | 108.30 | 133.28 | 113.63 |
| New MoE | 0 | 123.18 | 108.29 | 132.17 | 112.45 |

At fixed width five, both builds ran 388 windows per pass. The median of
the summed verification times fell from 8,135 to 7,799 ms. Decode improved
from 109.08 to 113.10 tok/s and aggregate throughput from 97.14 to 100.21
tok/s. TTFT moved from 165.29 to 165.81 ms. All 3,072 output IDs matched.
The default and Prefill HIP runs passed 970 and 972 checks, including new
widths 5 and 8 at the model dimensions. All 244 grouped checks passed.
HIP syntax checks also passed on gfx1100, gfx1151 and gfx1200.

With adaptive widths, changing the kernels alone gave mixed results.
Retrying after two plain tokens gave the best median rates on both sets.
Immediate retries increased verification work. On the first eight lessons
the median window counts for the new kernels were 278, 325 and 375 with
waits of 8, 2 and 0. Keep the two-token wait in a separate
[DFlash2 preset](inkling2-mini/ik2-mini-gfx1201-dflash2.json) for greedy
single-slot use. Existing profiles and the engine default remain unchanged.

For confirmation we used the production executables without the mode-switching
driver, in reverse order (candidate first). Run the first command in the loop
above with `--count 24` and `--draft-probe 2` for the candidate. Use the same
command without `--draft-probe` on the baseline, using the updated sweep
script for both builds. Each process loaded the model once and ran three
passes with a 32-token warmup before each. Both used the Prefill configuration
and the same explicit draft path. The optional profile supplies these arguments
and environment settings for serving. Set request temperature to zero to
reproduce the greedy workload.

| Build | Decode tok/s by pass | Median decode tok/s | Aggregate tok/s | TTFT ms |
|---|---|---:|---:|---:|
| Baseline, retry 8 | 122.14, 123.59, 123.55 | 123.55 | 108.64 | 165.66 |
| New MoE, retry 2 | 124.98, 127.86, 129.54 | 127.86 | 111.57 | 166.13 |

The median decode rate rose 3.48% and the median aggregate rate rose 2.69%.
Time to first token rose 0.47 ms. These are short, single-slot, greedy
measurements on one card. The 133.28 tok/s result above covers only the
second subset. Adaptive timing changes the verification widths. Across the
paired passes 13, 10 and 10 of 24 continuations matched exactly. Even
within the baseline only 14 and 16 of 24 matched the first pass. Fixed-width
parity does not establish adaptive answer quality. Sampling, multi-slot
throughput and long-context behavior need separate measurements.

### R9700 FP8 attention at long context

The baseline is `1afd2c23`. The gfx1201 attention kernel reads a 16-byte
E4M3 fragment as four words and converts both byte pairs of each word using
`v_cvt_pk_f32_fp8`. All finite E4M3 values fit exactly in FP16. In an
exhaustive device check of 65,536 pairs, the only bit differences from the
software expansion occurred in the 1,020 pairs containing NaN. Hardware
canonicalizes NaNs. Keep this conversion inside the attention product.
The cache writer, stored bytes and public unpack operation are unchanged.

For staged token-major FP8, keep query fragments in registers across the
key loop even with a single wave. Swap the two eight-token halves of V in
shared memory for fragments 4 through 7 to spread transposed stores across
banks. Undo the swap before the matrix product. The reduction order, masks,
relative bias, splits and KV capacity are unchanged. The register and V
layout changes exclude paged caches. FP4 and FP16 retain their existing paths.

Isolated attention times in microseconds on the R9700, with 24 query heads,
eight KV heads and 128 features per head. The decode call uses 128 splits.
Prefill uses 512 queries, eight splits and four waves. Each run takes the
median of nine HIP event intervals of 32 decode or two prefill calls after
one interval of warmup. The table reports the median of three runs per
build in candidate, baseline, baseline, candidate, candidate, baseline order.
Output checksums matched in all cases. These calls use linear storage.

| Keys | Decode before | Decode after | Prefill before | Prefill after |
|---:|---:|---:|---:|---:|
| 1,024 | 56.70 | 51.81 | 292.60 | 299.50 |
| 8,192 | 117.53 | 85.94 | 2,014.58 | 1,911.88 |
| 32,768 | 319.69 | 202.61 | 7,529.63 | 7,242.31 |
| 65,536 | 635.30 | 387.87 | 14,722.37 | 13,965.05 |

At 65,536 keys, keeping Q in registers alone took 442 µs for decode in an
exploratory run. Exchanging pairs of V rows between lanes before writing to
shared memory took 700 µs with native conversion and the original query
layout. We discarded that variant. The 1,024-key prefill result above was
2.4% slower. No preset or threshold was changed.

To repeat the full-model comparison, select the R9700 and run from the
repository root with the exported tokenizer and IQ4_NL GGUF installed.
Use separate executables for the two builds.

```bash
preset=docs/inkling2-mini/ik2-mini-gfx1201-prefill.json
python3 tests/ik2_r9700.py "$preset" /tmp/fp8-base --extended --engine "$base"
python3 tests/ik2_r9700.py "$preset" /tmp/fp8-new --extended --engine "$candidate"
python3 tests/ik2_r9700.py "$preset" /tmp/fp8-check --extended \
  --score /tmp/fp8-new/engine.log --compare /tmp/fp8-base/engine.log
```

The HIP suite now also checks 392,957 keys across twelve 32K FP8 slabs
against the existing analytic reference. Null linear cache pointers force
table lookup. Both the 948-check default and 950-check Prefill runs passed.
A separate device comparison used signed finite FP8 inputs in four slabs
and 1 or 67 queries at lengths 32,767–32,769, 65,535–65,537, 131,008 and
131,071. All 1,671,168 output floats were finite and matched byte for byte.
Syntax checks passed for gfx1100, gfx1151 and gfx1200. Only gfx1201 ran on
hardware.

With default BLAS selection, the baseline ran first and the candidate second.
The model is Inkling-2-Mini IQ4_NL with FP8 KV, 4,096-token chunks, one slot
and no draft model. Each long input has one uncached prefill and one cached
32-step greedy decode per build. Rates use the decode duration only.

| Input | Prefill before (s) | Prefill after (s) | Decode before (tok/s) | Decode after (tok/s) |
|---:|---:|---:|---:|---:|
| 32,704 | 10.639 | 10.375 | 79.60 | 84.88 |
| 65,472 | 25.246 | 24.292 | 66.39 | 77.29 |
| 131,008 | 66.095 | 63.152 | 50.71 | 63.49 |

Both runs retrieved all three phrases exactly and scored 15/24 with and
without a shared prefix. Prompt lengths, prefix reuse and finish reasons
matched throughout. The strict comparison above failed on request 1.
55/65 continuations matched exactly. Eight differences were in the warmup
and short speed tests, two in cached replays at 32K and 128K.

For a second comparison, export `ROCBLAS_USE_HIPBLASLT=0` for both
executables, use new output directories and reverse the run order.
The strict comparison then passed all 65 requests, including all generated
token IDs. Both builds scored 16/24 without the prefix and 15/24 with it.
Both recovered the three phrases exactly. The change in the baseline's
score is another reason to keep the BLAS override out of presets.

| Input | Prefill before (s) | Prefill after (s) | Decode before (tok/s) | Decode after (tok/s) |
|---:|---:|---:|---:|---:|
| 32,704 | 11.020 | 10.762 | 79.60 | 84.88 |
| 65,472 | 26.019 | 25.091 | 66.39 | 77.29 |
| 131,008 | 67.669 | 64.750 | 50.71 | 63.37 |

At 131,008 input tokens, decode improved by 25.2% with default BLAS
selection and 25.0% with the override. Prefill time fell by 4.5% and
4.3% respectively. These runs cover one R9700 with one retrieval
prompt per depth. They do not measure speculative or concurrent serving.
