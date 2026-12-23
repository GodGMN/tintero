# Four simultaneous Qwen4 coding requests on gfx1201

The experimental switch `TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1` groups MTP
verification on a Radeon AI PRO R9700. The default is off. It targets
resident Qwen4 MoE models with width 2,048, four residual streams, Q8
KV, compact candidate output, and two to four simultaneous requests.
The tested model is Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS with Q8_0 n-grams.
Single requests, FP16, Q8-recent, DFlash, ablation, live adapters, CPU
expert caching and unsupported verification widths skip this grouping.

MTP verifies with exact single-token arithmetic by default, one slot at
a time. This switch selects the grouped kernels instead, which use the
fast multi-row arithmetic. Setting `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`
keeps exact verification. At startup the engine prints either
`grouped fast MTP verification on for N slots` or the reason it ignores
the switch. With three or four slots, a round that the grouped kernels
cannot take is verified with fast arithmetic one slot at a time.

## Adaptive execution with four slots

`TINTERO_QWEN4_RDNA4_ADAPTIVE=1` is an experimental profile for the
resident IQ3_XXS model above. It requires the explicit grouped mode
`TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1` and respects the exact verification
override. It also requires two to four requested slots,
plain Q8 KV, MTP and graph support. Look for `adaptive_rdna4=1` in
the native INFO line to confirm activation. The default is off.

The engine keeps each conversation's KV and recurrent state in its slot.
After 16 scheduler iterations with a single active request it enables
graph replay for decode, verification and eligible MTP proposals. This
delay avoids capturing graphs for a short tail at the end of a batch.
When a second job joins, the scheduler disables replay before resuming
the jobs and can group verification and draft scoring. The graph cache
belongs to one slot at a time. Changing the owner at launch invalidates
captured addresses, as does relocating scratch storage. A cold capture
can slow the first reply after switching conversations.

The profile enables the grouped kernels listed below, including the
shared Q6_K head, direct QSA histogram and packed Q5_K reads. Explicit
kernel settings take precedence. It keeps Q8 across load changes so no
live prefix needs requantization or a second prefill. The one-slot FP16
configuration can produce different tokens and MTP acceptance.

For the four-slot benchmark, start with the other kernel switches unset.
The benchmark sets `TINTERO_QWEN4_BATCH=4`, `TINTERO_QWEN4_KV=q8`,
three MTP steps by default, prefix reuse, a 120,000-token prefill limit
and split prompt GEMM with 2,048-token chunks.

```bash
export TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1 TINTERO_QWEN4_RDNA4_ADAPTIVE=1
export TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 TINTERO_QWEN4_PLE_STATS=1
python3 tools/qwen4_four_bench.py --model "$MODEL" --engine build/tintero \
    --independent --serial --cycle --k 256 --tokens 513 --rounds 5 \
    --archive "$work/adaptive" --log "$work/adaptive.log" \
    --vram /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used > "$work/adaptive.jsonl"
```

`--cycle` measures agent zero before and after the synchronized four-way
rounds in the same process. Each solo phase begins with a full-length
warm-up recorded as trial -1. The checks cover prefix reuse, output
IDs, draft counts and actual GPU batch width. Use `--resume` with the
same executable, archive and environment after a restart. Add
`--reference "$work/adaptive.jsonl"` to check the four-way signatures
and `--stagger` to exercise arrivals after token 80, cancellation of
one peer after nine tokens and subsequent reuse in reverse slot order.

### Adaptive results on 22 December 2026

These measurements used the adaptive changes on top of `b3a7f25d`,
before the verification policy update in #258.
The R9700 at 250 W used the same four tasks as the earlier run below,
with 262,144 tokens per independent prompt and 513 output tokens. The
engine had a 264,192-position limit and kept four slots throughout.
Preparing the four prefixes in three requests each took 247.22 s.
The largest uncached prefill was 110,592 tokens. Each phase reports
five measured rounds. Rates exclude the first token except in the
aggregate column. TTFT and aggregate rates are medians.

| Phase | Median tok/s per agent | Minimum | Aggregate tok/s incl. TTFT | TTFT, ms | MTP accepted |
| --- | ---: | ---: | ---: | ---: | ---: |
| LRU alone before the group | 211.54 | 211.43 | 206.77 | 60.45 | 74.78% |
| Four requests | 79.89 | 78.08 | 307.69 | 134.46 | 78.75% |
| LRU alone after the group | 211.57 | 211.39 | 206.88 | 59.80 | 74.78% |

With the earlier grouped switches on the unmodified `b3a7f25d` build,
the same solo task reached 197.79 tok/s with four slots. Solo decode
improved by 6.95%. The first full-length solo trial on return from the
group, excluded as warm-up, ran at 209.82 tok/s. All 30 measured outputs
matched the token hashes and draft counts from PR #276. No measured
request reread prompt tokens. Peak post-group VRAM was 31.38 GiB.

The four task medians were 78.38, 80.62, 80.16 and 79.85 tok/s.
Eight of 20 requests reached 80 tok/s. No round did so on all four.
The solo LRU task also fell short of 220 tok/s. An earlier experimental
Split-KV rewrite changed output IDs and MTP acceptance. Its higher
throughput is excluded. The profile uses the original Split-KV kernel.

After restart, each slot restored 260,096 positions from its archive
and read 2,048 tokens. Three more four-way rounds delivered a median
of 79.38 tok/s per request, a minimum of 75.70 and a median aggregate
of 308.52 tok/s. Solo medians were 212.64 before and 211.87 after.
All three surviving streams in the staggered test matched serial
execution and all four prefixes were reusable after cancellation.
With two active requests and the same four-slot configuration, three
rounds delivered 143.93 tok/s per request and 275.88 tok/s aggregate.
The 54 measured outputs across the initial cycle, restart and two-way
run matched PR #276, including accepted and offered MTP counts.

## One, two and four active agents at 256K

Measured on commit `5797bf0e` with the same four-slot HIP engine at
all three widths. Each active request used 262,144 independent input
tokens, Q8 KV, three MTP steps and 513 output tokens. Rates are in
tokens per second. Each row summarizes five synchronized rounds after
a 33-token warm-up and a serial control for each active request.

| Active agents | Decode per agent, median | Slowest decode | Group incl. TTFT | TTFT, ms | MTP accepted | VRAM, GiB |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 197.83 | 197.69 | 193.73 | 60.28 | 74.78% | 30.98 |
| 2 | 142.49 | 139.09 | 274.09 | 84.07 | 78.79% | 31.12 |
| 4 | 79.15 | 74.74 | 307.05 | 139.65 | 78.75% | 31.38 |

Individual decode measures 512 tokens after the first token. The group
rate includes the first token and runs from the earliest submission
to the last completion. The slowest decode is the minimum over every
request in the five rounds. VRAM is the highest post-round sample.
The memory figures apply to an engine configured for four slots even
when some are idle.

The first task implements an LRU cache. Its median decode rates with
one, two and four agents were 197.83, 139.47, 77.78 tok/s respectively.
The second task implements a CSV parser. Four agents add shortest paths
and a merge of sorted iterators. Task mix and concurrency both affect
the medians. These synthetic coding prompts measure generation speed.
They do not score code quality.

The two-agent task medians were 139.47 and 145.60 tok/s. With four
agents they were 77.78, 80.33, 79.56 and 79.14 tok/s. All five rounds
at one and two agents cleared 80 tok/s for every active request.
None of the four-agent rounds did. The fourth four-way round dropped
to 292.05 tok/s in aggregate and 74.74 tok/s for the slowest request.
It remains in the table. At two and four agents the same tasks run
serially delivered 199.88 and 195.73 tok/s including TTFT.

All 35 outputs matched their resident serial controls. At each width,
the token digest and both MTP counts for each task also matched the
four-way reference. All measured requests reused the entire prompt.
Fresh staged preparation of the four independent inputs took
248.04 s in total. The smaller runs loaded 260,096
positions per active agent from the same archive and read the last
2,048 before warm-up. These costs are excluded from the table.

### Reproduce the width comparison

Use an idle R9700 with a Release HIP build for gfx1201. Set `MODEL` to
the first GGUF shard and `VRAM` to the GPU's sysfs `mem_info_vram_used`
counter. Use the same binary and environment throughout. The driver
sets a 120,000-token cap per prefill and leaves the engine configured
for four slots. Allow about 13 GiB of disk for the independent prefixes.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
export TINTERO_QWEN4_MTP_MIN_P=0.55 TINTERO_QWEN4_MTP_STEPS=3
export TINTERO_QWEN4_RDNA4_GROUP_PROXY=1 TINTERO_QWEN4_RDNA4_PACKED_Q5=1 TINTERO_QWEN4_RDNA4_DIRECT_QSA=1
export TINTERO_QWEN4_RDNA4_BATCH_IQ=1 TINTERO_QWEN4_RDNA4_BATCH_ROUTER=1 TINTERO_QWEN4_RDNA4_BATCH_DRAFT=1 TINTERO_QWEN4_RDNA4_BATCH_MIXER=1
export TINTERO_QWEN4_PLE_VRAM_CACHE_MIB=512 TINTERO_QWEN4_PLE_STATS=1
export TINTERO_QWEN4_RDNA4_BATCH_PLE=1 TINTERO_QWEN4_RDNA4_BATCH_RECURRENT=1 TINTERO_QWEN4_RDNA4_BATCH_ROLLBACK=1
export TINTERO_QWEN4_RDNA4_SHARED_HEAD=1
export TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1
work=$(mktemp -d)
for n in 4 1 2; do
    extra=()
    if [ "$n" != 4 ]; then
        extra=(--resume --reference "$work/4.jsonl")
    fi
    python3 tools/qwen4_four_bench.py --engine build/tintero --model "$MODEL" \
        --archive "$work/archive" --log "$work/$n.log" --vram "$VRAM" \
        --independent --serial --agents "$n" --k 256 --tokens 513 --rounds 5 \
        "${extra[@]}" > "$work/$n.jsonl" || exit 1
done
```

The sections below document earlier development runs. They use
different revisions, prompt layouts and output lengths.

## What changes

In each round the host uploads one array of positions. The engine
projects adjacent rows together for the two mixers, recurrent inputs
and outputs, attention inputs and outputs, and the vocabulary head.
The convolutions, DeltaNet state, rotary positions, QSA selection, KV
reads, and rollback snapshots remain private to each sequence. For PLE,
each slot hashes its own history into separate rows of the index
buffer. One host lookup serves the batch, then each slot applies its
own gate and convolution. Unsupported projection layouts run the mixer
and state update per slot.
Expert routing spans the whole batch.
Both IQ projections specialize for the 2048 × 512 layer shape. The
gate/up kernel loops over the entire expert bucket, which can contain
more than four tokens when requests share experts. For grouped
verification the IQ gate/up kernel runs four Wave32s per block. It
permutes weight bytes for all bucket sizes and uses XOR shuffles in
descending order, retaining the addition order of the writer in lane
zero. The IQ down projection reuses the 512 activations across four
adjacent output rows per wave. Single-sequence verification still uses
two rows. The specialized kernels require eight routes per token.

Verification groups contain two to four rows per request, including the
current token. The multi-row GEMV kernels handle up to eight rows at
once. A group of nine splits into five and four, keeping the final row
on the same multi-row arithmetic. The head reads back the top candidates
once per group and distributes them by the original row offsets. The
scheduler, acceptance test and number of MTP steps are unchanged.

For batches of five to eight rows the grouped path specializes Q5_K
and Q6_K projections at width 2,048. Explicitly broadcast the row index
within a wave for Q5_K and for Q6_K with at least six rows. Q5_K selects
the two layouts of the scale and minimum header with masks. The fused
Q8 mixer uses 32 waves per block. Its four streams and 2,048 columns
are compile-time constants. The wave quantizing a 32-element stripe
also writes the contiguous FP32 output from shared memory.
The sparse scorer can launch up to 256 blocks.
The two-, three- and four-query QSA scorers also use a smaller shared
histogram independently of the flag. After ReLU the score is nonnegative,
so the upper bit of the ordered key is always set. Storing only bins
2,048 through 4,095 halves the local histogram to 4 KiB per query.
The global histogram and comparison order are unchanged. Only gfx1201
was tested.

## Reproduction

The runs with the switch off in this document used fast verification,
the default at the time. With `flag=0` the loop below now measures exact
verification per slot, so its baseline is not comparable with those rows.

Build the HIP Release target for gfx1201. Set `MODEL` to the first
GGUF shard, choose the dedicated GPU and run on an idle device. Use
a fresh directory on a fast local disk. Each run writes approximately
3.3 GB of synthetic prefix data. The optional VRAM path must point to
the selected GPU.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
work=$(mktemp -d)
for flag in 0 1; do
    TINTERO_QWEN4_RDNA4_BATCH_VERIFY=$flag \
    python3 tools/qwen4_four_bench.py --model "$MODEL" --engine build/tintero \
        --archive "$work/cache-$flag" --log "$work/run-$flag.log" \
        --k 256 --tokens 257 --rounds 5 --serial \
        --vram /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used \
        > "$work/run-$flag.jsonl"
done
```

The [driver](../../tools/qwen4_four_bench.py) constructs a common log
followed by four distinct Python tasks. The prompt has 262,144 tokens
per agent. Engine capacity is 264,192 to leave room for output. Prefix
construction reads 110,592, 110,592 and 40,960 tokens with the native
120,000-token prefill guard active. The first four-way request imports
checkpoints and warms the resident slots. The optional serial control
generates the same number of tokens with each resident request alone.
The driver then runs synchronized rounds and checks that all four
requests overlap, reach GPU width four, reuse their entire input, and
produce the requested number of tokens. A short response invalidates
the trial. With the switch set to `1`, each measured round must contain
at least one four-way `rdna4=1` verification. With `--serial`, a token
mismatch also fails the run. The driver prints the failing round before
exiting so the first differing token can be inspected.

With 257-token outputs each decode rate measures the 256 tokens
after the first through completion. Group throughput counts all 1,028 tokens from first
submission to last completion, including TTFT. VRAM is sampled after
each group. The benchmark excludes model load, initial prefill and
archive import from warm rates.
The default prompts share one synthetic document.
Use `--independent` with a fresh archive to seed four distinct log
documents, each in three stages at 256K. Allow about 13 GiB of disk.
Both modes truncate the generated code. These tests do not establish
cold latency or generated-code quality.

The default `--target 80` checks the unrounded decode rate of each
agent. A round passes the speed target only when all four pass. Use
`--resume` for another run with the same archive, model, executable,
capacity and Qwen4 environment. The archive identity includes the
executable and runtime settings. Without a compatible checkpoint, a
single 256K seed exceeds the prefill limit. Omit `--resume` to rebuild
it in stages.

## Initial R9700 measurements, 2026-12-21

This comparison uses one HIP Release binary built from the working
tree based on `2b7fef36`, ROCm 10, gfx1201 at 250 W, Q8 KV and three
MTP steps. The enabled run preceded the disabled run, each with a
fresh archive. Both kept all 10,496 experts resident. The following
medians exclude the warm-up. Decode and TTFT use 20 requests per
setting. Group throughput uses five rounds. Acceptance sums accepted
and offered drafts across all measured requests.

| Metric | Default | Grouped verification |
| --- | ---: | ---: |
| Group tok/s including TTFT | 185.45 | 240.73 |
| Group range, tok/s | 185.19–187.14 | 239.91–242.09 |
| Individual decode, tok/s | 48.59 | 63.40 |
| Lowest individual decode, tok/s | 46.76 | 61.01 |
| Median TTFT, ms | 115.66 | 112.10 |
| MTP acceptance | 74.63% | 74.30% |
| GPU memory after each round, GiB | 30.96 | 30.96 |
| Exact serial matches | 19/20 | 20/20 |

| Task | Default decode, tok/s | Grouped decode, tok/s |
| --- | ---: | ---: |
| LRU cache | 47.18 | 61.14 |
| CSV parser | 50.70 | 66.35 |
| Weighted graph | 49.42 | 64.55 |
| Iterator merge | 47.65 | 62.11 |

Median group throughput increased by 29.8%. In the third default
round the LRU request first differed from serial at output token 119
(one-based). The cause is unresolved. The default run recorded zero
optimized batches.

The experimental path ran in 468 verification batches across the five
rounds. Every agent generated 257 tokens in every measured round. All
20 optimized sequences matched the corresponding serial control token
for token. This is a small greedy sample. Exploratory builds showed
occasional differences between repeated requests, so keep the switch
off by default. The short staggered test also passed with one, two
and four clients, including directed cancellation and slot reuse.
The HIP test selection passed 28 tests and skipped two WMMA parity
tests. The separate NumPy Hadamard check passed.

## Profile of the initial implementation

The four agents must each sustain 80–100 tok/s. At the observed median
the group would need another 33% throughput to reach 320 tok/s including
TTFT. Its median wall time for 1,028 tokens was 4.27 s. The same work at
320 tok/s has a budget of 3.21 s. Even the fastest individual completion
was below 80 tok/s.

A separate rocprofv3 sample of the preceding grouped build covered
44,608 dispatches across 748 ms of generation. Summed kernel durations
were 494 ms, including 80 ms for the grouped expert gate/up and down
kernels, 48 ms for two QSA pool scoring kernels and 23 ms for Split-KV
decode. Gaps longer than 8 µs immediately following device-copy kernels
totaled 89 ms. The gaps alone do not identify their cause. This sample
includes tracing overhead and is excluded from throughput results.

The scheduler still calls `draft_multi` for each request before it
submits the shared verification group. In the initial grouped run, the
sum of per-request draft intervals (round count × mean draft time) was
0.765 s per group at the median. Even removing all that time with the
other costs fixed would yield about 293 tok/s. Verification and other
work also need to get faster.

## Follow-up measurements on the same GPU

The goal is at least 80 decode tok/s for **each** of four simultaneous
requests. The five-round comparisons below use 262,144 input tokens,
257 output tokens and the same four tasks as the initial measurement.
All 20 responses in each trial matched the corresponding serial control.
The variants ran in separate measurement windows. Small differences
between them can include clock and scheduling variation.

| Experiment | Group tok/s | Median individual tok/s | Minimum individual tok/s | MTP acceptance |
| --- | ---: | ---: | ---: | ---: |
| Initial grouped verification | 240.73 | 63.40 | 61.01 | 74.30% |
| Grouped PLE lookup, IQ specialization and 128 QSA blocks | 247.30 | 65.52 | 62.87 | 74.30% |
| Previous row plus deferred MTP reads | 247.56 | 65.89 | 63.10 | 74.30% |
| Retained changes with compact QSA, 256 blocks and projection tuning | 254.84 | 67.52 | 64.78 | 74.30% |
| Wider verification with five MTP steps | 218.69 | 59.38 | 55.79 | 60.88% |

The deferred-read experiment queued one draft step per active slot,
then read all picks together. It still launched separate projections
for each slot. The 0.1% difference fell within the variation between
rounds. The five-step experiment increased accepted drafts per step
from 1.81 to 2.08, while median total draft time per group rose from
0.766 to 0.998 s. Both experiments were removed.

The retained implementation improved group throughput by 5.9% over
the initial grouped build. For 257-token outputs, median TTFT was
113 ms. The four resident serial controls together delivered 179.85
tok/s including TTFT. The staggered 65-token checks passed with one,
two and four requests, including directed cancellation and slot reuse.

### Longer outputs

Repeat with `--tokens 513 --serial --rounds 5`. Omit `--resume` for the
first run of a new binary or a new set of prompts. The shared-prefix
trial restored 260,096 tokens from disk and read 2,048 tokens before
warming up. Each timed request reused all 262,144 input tokens. The
serial column divides the combined output count by the sum of four
individual request durations, including TTFT.

| Document setup | Serial tok/s | Group tok/s | Median decode tok/s | Min decode tok/s | Median TTFT | MTP acceptance | Serial matches |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared log | 186.20 | 265.72 | 67.97 | 67.11 | 104.66 ms | 76.80% | 20/20 |
| Four independent logs | 186.40 | 269.46 | 69.35 | 67.97 | 104.53 ms | 78.75% | 20/20 |

With `--independent`, the four agents read separate synthetic logs with
different record formats. Seeding the four contexts sequentially took
249.37 s in total, including checkpoint work. The twelve requests read
1,048,576 new tokens. The longest single prefill was 110,592. All
10,496 experts stayed resident. After each measured round the device
reported 30.95 GiB in use. These samples do not bound transient peaks.

The four task medians were 68.09, 69.94, 69.45 and 69.17 tok/s. All
five group rates were between 268.64 and 270.08 tok/s. Batching improved
total throughput by 44.6% over the serial control. No round met the
80 tok/s goal. The slowest observed request would need 17.7% higher
decode throughput. To deliver 320 tok/s including TTFT the group would
need 18.8% higher throughput, reducing the time for 2,052 tokens from
7.62 to 6.41 seconds.

The tests cover deterministic, fixed-length continuations. They do
not establish retrieval accuracy or performance under a mix of new
prefills and ongoing generation. Keep the experimental flag off by
default. The benchmark uses a larger context allocation than the
260,096-position service.

### Profile before tuning the expert and dense projections

A separate 65-token run with the shared log used rocprofv3 kernel,
HIP runtime and memory-copy tracing. The sample between the 164th and
30th draft screens counted back from the end covered 41,320 dispatches
in 654.3 ms. Summed kernel durations were 467.0 ms. The two grouped IQ
expert projections took 79.1 ms, Q5_K and Q6_K multi-row projections
56.2 ms, the two Q8 mixer kernels 50.2 ms, the two QSA pool scorers
35.2 ms and Split-KV decode 23.1 ms. The profile includes instrumentation
overhead and was excluded from the speed comparison.

Of 386.5 ms in HIP stream synchronization, 375.4 ms occurred at the
final candidate reads while preceding work completed. That wait
overlaps the kernel timings. Across 14 PLE index transfers the gap to
the next kernel totaled 32.2 ms, of which 32.0 ms came after the host
synchronization returned. This run continued past a 33-token warm-up,
so some PLE rows could be cold. The benchmark uses the engine's default
32 MiB host row cache. Test the service's 512 MiB cache on new
continuations before attributing that gap to a particular I/O stage.
Eliminating the observed PLE gap alone would not cover the remaining
deficit.

## Expert and matrix kernel measurements

The control here already includes grouped verification and the QSA
changes above. Compare the same launch shapes with the new kernels
extracted from the engine source. Build with HIP at `-O3` for gfx1201.
Each timing below is the median of three runs. Each run shuffles the
order of the two kernels and reports the median of 13 HIP event
intervals after three warm-ups. Durations are in microseconds per
launch. Weights and activations are synthetic.

The two GGUF headers confirm a Q6_K output matrix with 2,048 inputs
and 248,320 outputs. Of the 41 expert down tensors, 30 are IQ3_S.
The model also has 14 Q5_K tensors of shape 2,048 × 12,288. Projections
with input width 4,096 retain their prior paths.

* The IQ cases distribute 128 routes across 64 active experts with
  bucket sizes from one to sixteen. The test uses 12 launches per
  interval and rotates the weights. Gate/up projects 2,048 to 512,
  down projects 512 to 2,048.
* Dense cases project 2,048 to 12,288 for Q5_K and 2,048 to the full
  248,320 vocabulary for Q6_K. Use 14 and three launches per interval,
  respectively. The fused Q8 mixer runs 100 launches per interval.
* All 22 cases matched the control bit for bit, including both IQ
  projections for IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, and all
  three dense or mixer operations for five through eight input rows.
  The mixer check covers FP32, Q8 and the scale/sum pairs. A trailing
  guard remained intact. The comparison tests equivalence to the
  earlier kernels, not absolute quantization error.

| Kernel | Before, µs | After, µs | Time change |
| --- | ---: | ---: | ---: |
| IQ3_S gate/up | 117.61 | 114.39 | −2.7% |
| IQ3_S down | 89.97 | 81.66 | −9.2% |
| IQ3_XXS gate/up | 100.82 | 97.40 | −3.4% |
| IQ3_XXS down | 83.65 | 75.87 | −9.3% |
| Q5_K, six rows | 51.22 | 46.63 | −9.0% |
| Q5_K, eight rows | 69.96 | 53.73 | −23.2% |
| Q6_K, six rows | 883.45 | 863.67 | −2.2% |
| Q6_K, eight rows | 1196.03 | 1000.08 | −16.4% |
| Q8 mixer, six rows | 15.68 | 14.95 | −4.7% |
| Q8 mixer, eight rows | 24.66 | 17.23 | −30.1% |

Q6_K was sensitive to the test data and run order. With five rows
the explicit broadcast cost about 2% on three runs of the first data
set and saved time on a second data set. Keep the existing five-row
path. The eight-row Q6_K control also varied across runs. Use the
full-model results below for capacity planning.

### Four independent 256K contexts after tuning

Run with the switch enabled and `--independent --serial --tokens 513
--rounds 5` on a fresh archive per binary. The intermediate version
uses the IQ and K changes, including the five-row Q6_K experiment.
The final version restores that case and adds the Q8 mixer changes.

| Metric | Grouped control | IQ and K | Final |
| --- | ---: | ---: | ---: |
| Group tok/s with TTFT | 269.46 | 272.69 | 274.20 |
| Serial tok/s with TTFT | 186.40 | 188.16 | 189.71 |
| Median individual decode tok/s | 69.35 | 70.09 | 70.64 |
| Slowest individual decode tok/s | 67.97 | 68.67 | 69.07 |
| Median TTFT, ms | 104.53 | 114.10 | 116.14 |
| Median reported verify time per step, ms | 41.17 | 40.76 | 40.46 |
| Acceptance | 78.75% | 78.75% | 78.75% |
| VRAM sampled after rounds, GiB | 30.95 | 30.95 | 30.95 |
| Matches to serial | 20/20 | 20/20 | 20/20 |

Final seeding took 249.52 s including checkpoint work. All 12 reads
stayed within 110,592 tokens. Every timed request reused the entire
prefix. All 20 token sequences also matched the earlier grouped
control by digest. Median decode rates by task were 69.19, 71.37,
70.77 and 70.36 tok/s. The five group rates ranged from 273.31 to
274.47 tok/s. Median TTFT increased by 11.61 ms. The runs were
sequential in time. Group throughput rose 1.76% and the serial
control rose 1.77%, so the experiment cannot isolate how much of
the end-to-end change came from the kernels. The final group
delivered 44.5% more tokens per second than its serial control.

No round reached 80 tok/s per agent. The slowest request would
need 15.8% higher decode throughput. Delivering 320 tok/s with TTFT
requires reducing the median time per 2,052 tokens from 7.48 s to
6.41 s. In 821 of 824 four-way verifications the row count exceeded
eight. The head therefore issued two projections over the same
weights. Of those four-way verifications, 237 had 14 rows and 246
had 16.

An isolated follow-up compared two equal halves with a single
projection of 12, 14 or 16 rows. Both single-launch variants unrolled
one K block at a time and used token loop unroll factors of four or
eight. Both reproduced the outputs but ran slower in all six Q5_K
and Q6_K cases, twice. At 16 rows the Q6_K control took 1.84–1.85 ms
versus 2.81–2.93 ms for the wider variants. At 14 rows the latter
took over 33 ms. The cause of this outlier was not established.
The fully unrolled wide probes were stopped during compilation and
have no timing results. Keep the existing split. A future design
could share a weight tile between waves while bounding each wave's
live accumulators.

The final binary also passed staggered 65-token checks at widths
one, two and four, directed cancellation and slot reuse. The selected
Qwen4 and prefix tests had 28 passes and two WMMA skips. The NumPy
Hadamard comparison passed separately. The service binary and its
context limit were unchanged. Keep the switch experimental.

## Sharing decoded Q6_K weights

Set both `TINTERO_QWEN4_RDNA4_BATCH_VERIFY=1` and
`TINTERO_QWEN4_RDNA4_SHARED_HEAD=1` for this experiment. Both default
to off. The second switch affects only the output projection. Use the
independent 513-token test above with a new archive for each setting.
The archive identity includes the executable and the Qwen4 environment.

The old projection handles up to eight tokens per launch. In the
[new kernel](../../src/qwen4/q6_head_rdna4.cuh) each workgroup uses
four Wave32s and owns two vocabulary entries. Each wave decodes two
of the eight 256-element blocks for both entries. A single barrier
makes all eight blocks available to the other waves in 8 KiB of LDS.
Each wave then handles three or four tokens and reuses their activations
across the two entries. The arithmetic keeps the original lane mapping,
two FMAs per block in ascending block order, and Wave32 reduction tree.

Each mixer still runs on its original group of at most eight tokens.
Its Q8_1 data is packed into the existing batch_hidden allocation
before the next mixer can overwrite the hidden cache. Packing reads
the Q8_1 integers and expands the FP16 scales to FP32. It requires up
to 64 KiB of scratch. With 15 tokens the last lane group gets one
zero-filled token and skips its store. Routing, speculative acceptance,
prefix data and rollback remain separate from this projection.

The implementation requires the resident width-2,048 Q6_K head with
an even vocabulary size, the K GEMV path and the grouped verification
guards. The new [HIP test](../../tests/qwen4_q6_head_test.cu) compares
all outputs against an independent byte-wise CPU decoder, including
the accumulation order, and checks a guard after the logits. The
benchmark records launch counts in `shared_head_batches` and compares
them with the eligible grouped verification events when the flag is on.

### Selection on gfx1201

The sweep covered paired waves with cache reuse, staging raw compressed
weights, staging decoded weights, and reusing each activation across two
or four output rows. Staging raw weights cost more than it saved.
The four-wave decoded tile helped Q6_K with two output rows. The Q5_K
variants using LDS lost to the existing split. Keep Q5_K unchanged.
The projection uses the same general idea of tiled reuse as
[llama.cpp MMQ](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-cuda/mmq.cuh).
[MARLIN](https://arxiv.org/abs/2408.11743) discusses kernel design for
batched, weight-quantized inference with different arithmetic and hardware.
All values below were measured locally on the R9700.

Each number averages two runs of a synthetic 2,048 × 248,320 Q6_K
projection. Each run times three projections per interval, discards
three warm-ups and takes the median of 13 intervals in shuffled order.
The shared column includes both packing launches. All six output
comparisons were bitwise identical. The direct test forces the kernel
also for shapes outside the engine dispatch.

| Tokens | Split µs | Shared µs | Time change | Engine with flag |
| ---: | ---: | ---: | ---: | --- |
| 11 | 1522.32 | 1382.45 | −9.2% | Split |
| 12 | 1518.01 | 1337.16 | −11.9% | Shared |
| 13 | 1687.17 | 1878.25 | +11.3% | Split |
| 14 | 1796.18 | 1842.11 | +2.6% | Split |
| 15 | 1903.08 | 1842.22 | −3.2% | Shared |
| 16 | 2049.49 | 1840.23 | −10.2% | Shared |

Eleven tokens also improved in the final isolated sweep. This less
common case remains outside the three sizes covered by the integrated
CPU parity test. Initial timings were sensitive to unrolling and
broadcasting the wave index. Kernel savings apply only once per
eligible verification, after all transformer layers.

### Four-agent run with shared weights

The grouped control above and the new binary ran successively with
the same four independent 262,144-token inputs, three MTP steps and
513 output tokens per agent. Seeding took 249.90 s for 1,048,576 input
tokens. No single request read more than 110,592. All 20 measured
outputs matched both the serial controls and the previous version
by token digest. All measured requests reused the entire prefix.

| Metric | Previous | Shared head |
| --- | ---: | ---: |
| Median individual decode, tok/s | 70.64 | 70.77 |
| Slowest individual decode, tok/s | 69.07 | 69.41 |
| Group with TTFT, tok/s | 274.20 | 274.73 |
| Group range, tok/s | 273.31–274.47 | 272.98–274.97 |
| Serial with TTFT, tok/s | 189.71 | 189.80 |
| Median TTFT, ms | 116.14 | 108.69 |
| Median reported verify time per step, ms | 40.46 | 40.25 |
| MTP acceptance | 78.75% | 78.75% |
| VRAM sampled after rounds, GiB | 30.95 | 30.95 |

The shared projection ran in 462 of 858 grouped verifications. Counts
for 12, 15 and 16 tokens were 121, 96 and 245, respectively. All 462
matched the eligible events. Of 820 four-way verifications, 452 used
the new projection. The other ten shared launches had three requests.
The per-task decode medians were 69.89, 71.76, 71.28 and 70.73 tok/s.
No round met the target. The two ranges overlap and the observed
0.19% group increase is too small to separate from run variation.

Multiplying the isolated savings by the launch counts suggests roughly
16 ms saved per round. This estimate uses synthetic data. To reach
320 tok/s including TTFT the median round would have to fall from
7.47 s to 6.41 s. The slowest request still needs 15.3% higher decode
throughput. Keep the switch off by default.

### Profile of the integrated shared head

A separate 129-token run used rocprofv3 with kernel, HIP runtime and
copy tracing. Each independent prefix restored 260,096 positions
from the new archive and read 2,048 tokens. In the interval from the
360th to the 30th draft screen counted backwards from the end,
96,659 dispatches covered 1,594.03 ms. The 17 shared projections
took 18.70 ms and their 34 pack launches 0.05 ms. The other 16
vocabulary projections used 32 split launches totaling 22.54 ms.
Together they account for about 2.6% of this interval. The three
and four-token-per-wave kernels used 64 and 88 VGPRs respectively,
8 KiB of LDS and zero reported scratch bytes.

The two grouped IQ expert kernels took 186.17 ms together. The
33 gaps after PLE index transfers totaled 156.37 ms, mostly after
the host synchronization returned. The short warm-up, the host
cache state and profiler overhead can affect this number. Measure
with warm and cold PLE rows separately before extrapolating.
The timings here are excluded from the five throughput rounds.

The final build passed 29 selected native tests with two WMMA skips
and the separate NumPy Hadamard check. The staggered one-, two-
and four-request checks also passed, including directed cancellation
and slot reuse.

## PLE and recurrent launches

These three opt-in switches address different parts of a batched MTP step.
All default to off. The first two use the grouped verifier above.

* `TINTERO_QWEN4_RDNA4_BATCH_PLE=1` hashes each slot's token history in a
  separate block and queues a single index download before block 0. For a
  host PLE table in block 1 the host waits on the transfer event after
  submitting block 0. Missing pinned scratch uses the original synchronous
  lookup. Each sequence keeps its own history, snapshots and PLE convolution.
  Independently of grouped verification, this switch enables the packed
  row cache for two to four slots when a positive
  `TINTERO_QWEN4_PLE_VRAM_CACHE_MIB` is requested. Admission budgets full
  KV growth, checkpoints, workspace and reserve for the admitted slots
  first. The cache uses at most half the remaining free VRAM and falls
  back to buffered host reads if it cannot fit.
* `TINTERO_QWEN4_RDNA4_BATCH_RECURRENT=1` launches one convolution and one
  DeltaNet update across the requests for each eligible recurrent layer.
  Each block reads its own slot descriptor, including the row offset,
  length, state and rollback pointers. For the two to four tokens per
  slot the two shared FP32 arrays need 32 bytes per block. The ordinary
  chunk path still reserves space for the full prefill chunk.
* `TINTERO_QWEN4_RDNA4_BATCH_ROLLBACK=1` groups the independent layers of
  one partially accepted verification. One grid replays the accepted
  DeltaNet updates. A second grid restores convolution rings, pooled
  sums and PLE snapshots. The original loop handles larger models,
  non-vector-sized buffers and unsupported state dimensions.

For the comparison, use the independent 256K command above with
`--serial --tokens 513 --rounds 5`, Q8 KV, three MTP steps, grouped
verification and the shared output head. Set the cache limit to 512 MiB
and `TINTERO_QWEN4_PLE_STATS=1` on both sides. The JSONL field
`ple.host_gather_ms` includes the index wait, host lookup and time to
enqueue transfers and kernels. It does not measure GPU execution time.
The `ple` field is null without batch PLE statistics.

### Four-agent results, 2026-12-21

All three runs used the R9700 with 10,496 resident experts and four
independent 262,144-token inputs. The benchmark binary allowed 264,192
positions. The normal service limit remains 260,096. Each binary built
its own prefixes in three requests per agent with at most 110,592 new
tokens per request. Seeding all four took 249.82, 248.69 and 248.63 s
respectively, including checkpoint work. The baseline ignored the
512 MiB cache request with multiple slots. The other runs allocated
434.38 MiB. VRAM figures are samples at round boundaries.

| Metric | Shared head baseline | + PLE and recurrent grids | + grouped rollback |
| --- | ---: | ---: | ---: |
| Median individual decode, tok/s | 70.69 | 72.10 | 72.71 |
| Slowest individual decode, tok/s | 69.12 | 70.16 | 71.01 |
| Fastest individual decode, tok/s | 72.20 | 73.60 | 74.23 |
| Median group including TTFT, tok/s | 274.90 | 279.98 | 281.97 |
| Group range, tok/s | 274.13–275.24 | 278.75–281.69 | 280.71–282.52 |
| Serial including TTFT, tok/s | 189.41 | 195.82 | 196.09 |
| Median TTFT, ms | 107.37 | 94.42 | 111.45 |
| Median reported verify time per step, ms | 40.35 | 39.54 | 39.27 |
| Median reported keep time per step, ms | 0.028 | 0.030 | 0.005 |
| MTP acceptance | 78.75% | 78.75% | 78.75% |
| VRAM, GiB | 30.95 | 31.38 | 31.38 |

Every measured request matched its serial control and the corresponding
baseline token digest. This checks generation parity on the four tasks.
It does not establish semantic retrieval accuracy. Median decode for
the four tasks with all switches was 71.80, 73.61, 72.89 and 72.52
tok/s. The aggregate gain was 2.57%. The rollback-only difference is
small and the last two ranges overlap. The final median TTFT rose by
4.08 ms over the baseline. The slowest observed request still needs
12.7% higher throughput to reach 80 tok/s. All switches remain off by
default.

These were repeated generations after serial controls. All 858 grouped
steps in the final five rounds queued PLE early, with 100% device row
hits and a median of 1.94 ms total host gather time per round. The
reported keep time includes asynchronous submission. Work queued by
one step may finish during the next step.

### Restored prefixes without serial controls

A separate paired run used `--independent --resume --tokens 513 --rounds 2`
with the same executable, settings and archive for each variant as in
its initial run. Each agent restored 260,096 tokens, read 2,048 and
participated in a 33-token warm-up. No 513-token serial pass preceded
the first measured round. All digests matched the previous controls.

| Metric | Baseline first | Baseline repeat | All three first | All three repeat |
| --- | ---: | ---: | ---: | ---: |
| Median individual decode, tok/s | 67.78 | 71.26 | 72.85 | 73.37 |
| Slowest individual decode, tok/s | 66.46 | 70.05 | 71.60 | 72.67 |
| Group with TTFT, tok/s | 261.18 | 277.19 | 284.47 | 285.04 |
| Median TTFT, ms | 129.90 | 101.99 | 107.19 | 88.84 |

The first optimized round hit 15,261 of 38,272 PLE rows on the device
(39.88%). Host gather time totaled 108.37 ms, with a median of 645 µs
per batch. The repeat hit all 38,000 rows and took 1.79 ms of host
gather time. These times can overlap GPU computation. The baseline
ran first and the OS page cache was left intact. This is one pair
of runs and cannot isolate the effect of storage or cache warmth.

### Dispatch profile

A separate rocprofv3 pair used the same restored prefixes, a 33-token
warm-up and two 129-token rounds without serial generation. The trace
contained 1,147 proxy screens, with round boundaries at 129 and 638.
The comparison covers 330 screens per round, from the 360th to the
30th screen counted backwards from the round end. Profiling overhead
affects timing. The throughput table excludes these runs.

| Repeated round, 33 grouped verifications each | Baseline | All three |
| --- | ---: | ---: |
| Kernel dispatch records including runtime copies | 96,300 | 86,708 |
| HIP kernel launches | 91,464 | 84,244 |
| HIP asynchronous copies | 4,868 | 2,463 |
| Recurrent convolution and DeltaNet launches | 7,920 | 1,980 |
| Recurrent convolution and DeltaNet device time, ms | 60.08 | 37.02 |
| DeltaNet rollback launches | 1,710 | 57 |
| Wall interval, ms | 1,490.44 | 1,409.73 |

The new path also used 57 snapshot restore grids. Each replay and
restore operated on one request. The 33 PLE event waits took 0.027 ms
of host time in the repeat and 0.036 ms in the first round. The
baseline gaps following PLE downloads totaled 3.55 ms on the repeat
and 166.77 ms on the first pass (32 grouped verifications). The new
event wait excludes lookup and upload time. Those baseline gaps and
the host waits measure different intervals.

In the final repeated sample the grouped IQ gate/up and down kernels
still consumed 191.11 ms combined. The proxy projection took 57.59 ms
and the trace contained 10,928 generic multi-vector GEMVs. These are
candidates for further profiling. The host can submit asynchronous
work while the GPU executes it, so summing HIP API durations and
device times would overstate the potential savings.

The gfx1201 recurrent test compared mixed lengths 2, 3, 4 and 3 at
different ring positions, checking packed outputs and private snapshots
bit for bit. Of 31 selected native tests, 29 passed and two WMMA tests
were skipped. The NumPy Hadamard check, 36 Python tests and staggered
one-, two- and four-request checks passed, including directed
cancellation and slot reuse.

## IQ experts, router and MTP inputs

Four additional opt-in settings target the 35B A3B model on gfx1201.
The IQ, router and mixer paths require grouped verification. The draft path
can also run independently on an engine with two to four resident slots.

* `TINTERO_QWEN4_RDNA4_BATCH_IQ=1` specializes the row and expert strides
  after checking them against the tensor layout. Two waves share a
  gate/up workgroup. Each down wave handles four output rows and
  reuses their decoded weights for two slots in the same expert bucket.
  A final odd slot uses the single-vector loop. This keeps the FP32
  intermediate activations and their original accumulation order.
* `TINTERO_QWEN4_RDNA4_BATCH_ROUTER=1` evaluates the FP32 router and the
  shared expert gate with one grid. A group of eight waves handles
  four tokens of one output. The last group writes only valid tokens.
  The original eight partial sums are combined in order.
* `TINTERO_QWEN4_RDNA4_BATCH_DRAFT=1` passes small GPU-resident draft
  inputs by value to the embedding kernel. It also reads the previous
  chain residual directly in the MTP input kernel. The input read
  finishes before the next residual is saved on the same stream.
  Draft depth, shortlist, acceptance policy and target logits are unchanged.
* `TINTERO_QWEN4_RDNA4_BATCH_MIXER=1` writes mixer gate values to shared
  memory. The wave that quantizes the hidden row now loads adjacent
  normalized values and combines four streams in order. The kernel uses
  16 waves for five or six tokens and 32 waves for seven or eight.

Use the PLE and recurrent settings above, including grouped rollback,
for all runs. The first candidate used IQ, router and draft input
changes. The second added the mixer and register reuse in the proxy.
The final build keeps the mixer and drops the proxy experiment.
The benchmark's `--reference baseline.jsonl` checks each agent's output
digest, accepted and offered draft counts against a serial-checked
reference with the same prompt mode, context, length and MTP depth.
Use a fresh archive per binary and settings, then `--resume` only with
the corresponding archive.

### Isolated kernel checks

The test extracted the final kernels from the engine and compared both
launch paths on the R9700 with synthetic data. All 23 cases matched
bit for bit and retained the trailing guard. Timings are medians in
microseconds across three runs with randomized order and 13 measured
HIP event intervals per run. Each interval used 12 iterations for IQ
and 50 for the two FP32 router outputs together. The router control
ran the two projections separately for each group of up to eight tokens.

| Operation | Baseline, µs | Candidate, µs |
| --- | ---: | ---: |
| IQ3_S gate/up | 115.65 | 114.53 |
| IQ3_S down | 82.87 | 75.78 |
| IQ2_S down | 76.38 | 69.52 |
| IQ3_XXS down | 76.84 | 71.09 |
| Router and shared gate, 4 tokens | 10.47 | 6.89 |
| Router and shared gate, 8 tokens | 12.43 | 8.48 |
| Router and shared gate, 12 tokens | 22.77 | 10.06 |
| Router and shared gate, 16 tokens | 24.66 | 11.54 |

The IQ cases used 128 routes across 64 active experts with bucket
sizes from one to sixteen. Formats included IQ2_XXS, IQ2_XS, IQ2_S,
IQ3_XXS and IQ3_S. The router check covered every size from four
through sixteen tokens.

### Mixer and draft screen

For five to eight input rows the mixer test compared the FP32 hidden
output, Q8 bytes, scale/sum pairs and a trailing guard. The final
kernel matched the baseline in all cases. With 100 launches per HIP
event interval, median duration across three runs fell from 14.36 to
12.45 µs at five rows, 14.78 to 13.58 at six, 16.31 to 14.34 at seven
and 17.67 to 14.37 at eight.

The 1-bit proxy experiment used 248,320 output rows, width 2048 and
384 blocks. Holding two quantized groups per lane reduced the median
screen plus reset time from 177.68 to 170.30 µs in isolation. In the
experimental build, a native score comparison passed on four
32,768-row inputs at width 2048. However, the integrated profile
showed a slowdown on both passes. Over 330 screens, the first pass
went from 57.78 to 61.01 ms and the second from 57.80 to 61.27 ms.
The final build uses the original proxy kernel.

### Four independent 256K sessions

The original baseline is the previous grouped rollback run. Candidate
A includes IQ strides and slot pairs, fused FP32 routing and MTP input
changes. B adds the mixer and cached draft screen. Q8 KV, 3 MTP steps,
the shared Q6_K head and the PLE settings remained fixed. The table
uses 513 output tokens per agent with five measured rounds after
a 33-token warm-up and four serial controls. All experts remained
resident.

A harness error overwrote the optional reference signature with the
last serial response when both checks were requested. The first B run
stopped after one round and is excluded. The harness now keeps these
values separate and tests both modes. The repeat used B's own archive
and A was rerun with the same restore procedure. Each request restored
260,096 positions and read 2,048 before warm-up. Full prefix creation
used stages of 110,592, 110,592 and 40,960 tokens for each agent.

| Metric | Baseline | A restored | B restored |
| --- | ---: | ---: | ---: |
| Median individual decode, tok/s | 72.71 | 74.19 | 75.13 |
| Slowest individual decode, tok/s | 71.01 | 72.46 | 73.42 |
| Fastest individual decode, tok/s | 74.23 | 75.64 | 76.79 |
| Median group with TTFT, tok/s | 281.97 | 287.54 | 291.46 |
| Group range, tok/s | 280.71–282.52 | 286.94–288.19 | 290.53–293.15 |
| Serial with TTFT, tok/s | 196.09 | 198.50 | 197.97 |
| Median TTFT, ms | 111.45 | 108.25 | 117.29 |
| Median reported verify time per step, ms | 39.27 | 38.42 | 37.86 |
| Median reported draft time per step, ms | 2.103 | 2.074 | 2.106 |
| Acceptance | 78.75% | 78.75% | 78.75% |
| VRAM sampled after rounds, GiB | 31.38 | 31.37 | 31.37 |

Each set of 20 concurrent requests matched its serial controls and
the baseline digests. Counts were 1,364 accepted from 1,732 offered
per round. The per-task medians for B were 73.98, 76.17, 75.55 and
74.95 tok/s. The observed group gain over the earlier baseline was
3.37%. The earlier baseline prepared prefixes from scratch and ran
in a separate window. A's initial full-seed run measured 73.78 tok/s
per request and 286.58 tok/s aggregate with 128.34 ms median TTFT.
The matched A and B reruns isolate the last two changes together.
B gained 1.36% aggregate over restored A. Neither version met the
target, and the slowest observed B response needs 9.0% more decode
throughput. The results are specific to these four synthetic tasks.

### Retained build compared with fresh prefixes

The final build keeps the IQ, router, MTP input and mixer changes.
The proxy experiment has been removed. The following three runs used
the same full prefix preparation procedure, serial controls and five
concurrent rounds. All four 262,144-token inputs were independent.
Initial population includes archive work. Reported serial throughput
uses one pass across all four tasks.

| Metric | Baseline | A | Final |
| --- | ---: | ---: | ---: |
| Prefix preparation, s | 248.63 | 248.95 | 249.67 |
| Median individual decode, tok/s | 72.71 | 73.78 | 74.96 |
| Minimum individual decode, tok/s | 71.01 | 71.81 | 73.40 |
| Maximum individual decode, tok/s | 74.23 | 74.86 | 76.28 |
| Group with TTFT, tok/s | 281.97 | 286.58 | 291.53 |
| Group range, tok/s | 280.71–282.52 | 285.05–286.85 | 291.29–291.92 |
| Serial with TTFT, tok/s | 196.09 | 195.92 | 190.30 |
| Median TTFT, ms | 111.45 | 128.34 | 107.70 |
| Median verify time per step, ms | 39.27 | 38.71 | 38.11 |
| Median draft time per step, ms | 2.103 | 2.082 | 2.086 |
| MTP acceptance | 78.75% | 78.75% | 78.75% |
| VRAM sampled after rounds, GiB | 31.38 | 31.38 | 31.38 |

All 20 final requests matched serial generation and the earlier
reference, including draft counts per task. The four decode medians
were 73.58, 75.79, 75.11 and 74.76 tok/s. Aggregate throughput rose
3.39% and median decode rose 3.10%. The single serial pass was 2.95%
slower. No concurrent round met the target. Closing the remaining
gap requires 9.0% higher throughput on the slowest observed request
and 9.8% higher group throughput to reach 320 tok/s including TTFT.
These switches remain experimental and disabled by default.

A separate three-round test restored 260,096 positions per agent,
read 2,048 more and ran a 33-token warm-up without a serial pass.
The final build delivered median individual rates of 75.73, 75.72
and 75.52 tok/s. All twelve output digests and per-task draft counts
matched the baseline. First-pass PLE device hits were 15,293 of 38,400.
The buffered host gather took 60.57 ms in total and fell below 2 ms
on each repeat. A separate B run took 265.24 ms on its first pass.
The OS page cache was left intact. These single first passes can vary.

### Integrated profile and remaining costs

The repeated 129-token rocprofv3 sample covered the same interior
330 proxy screens as the earlier trace. It contained 33 grouped
verifications for the baseline and A, and 32 for B and the final
build. The measurements below use per-launch time or normalize by
verification count where appropriate.

| Metric | Baseline | A | B | Final |
| --- | ---: | ---: | ---: | ---: |
| IQ gate/up, µs per launch | 85.91 | 87.09 | 86.05 | 86.62 |
| IQ down, µs per launch | 58.88 | 57.45 | 57.01 | 57.40 |
| Fused Q8 mixer, µs per launch | 14.49 | 14.77 | 11.38 | 11.33 |
| Proxy screen, µs per launch | 174.53 | 175.15 | 185.66 | 174.85 |
| HIP kernel launches per verification, rounded | 2,553 | 2,441 | 2,455 | 2,455 |
| HIP async copies per verification, rounded | 75 | 49 | 50 | 50 |

The final sample used 330 inline draft embedding launches and 1,280
fused router launches. IQ gate/up did not reproduce its isolated
speedup in the full model. IQ down improved slightly. The combined
expert kernels still took 184.35 ms of the 1,340.91 ms sample.
The most expensive QSA scoring kernel took 70.30 ms and Q5_K GEMV
took 66.67 ms. The mixer shows a larger repeatable reduction than
either IQ kernel. Timings under the profiler are excluded from
throughput results.

Final validation passed 29 native tests, the separate NumPy Hadamard
check and 38 Python tests. Two WMMA checks were skipped. The staggered
one-, two- and four-request test passed, including directed cancellation
and slot reuse. The benchmark binary allowed 264,192 positions. The
restored service retains its 260,096-position limit.

## Sharing the MTP vocabulary screen

The next experiment starts from the final IQ, mixer and router configuration
above. Keep all earlier flags, use a fresh archive for a new build, and add

```sh
export TINTERO_QWEN4_RDNA4_GROUP_PROXY=1
export TINTERO_QWEN4_RDNA4_PACKED_Q5=1
export TINTERO_QWEN4_RDNA4_DIRECT_QSA=1
```

All three options default to off. The draft scheduler collects ready
requests in the current turn. At each speculative depth the draft block
runs on private sequence state. The vocabulary projection reads the same
1-bit weights and FP16 scales once for the remaining queries. A single
device transfer returns all picks at that depth. Each request retains
its own histogram, probability threshold, residual chain and pool
snapshot. A request that exits early leaves the next projection. Its
original slot still owns its state. Verification resumes in the same
scheduler turn. The per-request draft timer now includes the wait for
other requests in that group. Use wall time and kernel traces for
comparisons across scheduler versions.

This path requires the batched draft input switch, a 2048-wide resident
MTP head, the full unmapped vocabulary and the packed DP4A screen.
It excludes DFlash, live adapters, image prompts and CPU expert caching.
A single ready request runs the original draft loop. A depth with only
one surviving chain uses the single-query screen. Draft depth, shortlist
size and the full-weight rescore are unchanged.

The Q5_K path reads adjacent Q8_1 scale and sum pairs with an aligned
64-bit load. The accumulator order is unchanged. At width 2048 and
12,288 outputs, the seven-row test took 49.79 µs versus 51.19 µs in
the control. At six rows it took 44.81 µs versus 44.00 µs. The packed
path at width 2048 is restricted to seven and eight rows. The microbenchmark rotated
the weight address over 22 matrices, randomized variant order and
compared bit patterns and a guard region before timing.

For QSA, each four-wave workgroup updates the global 12-bit histogram
directly. The pivot kernel still clears the histogram between calls.
This avoids initializing and scanning 1,024 packed words per query in
each workgroup when few bins are populated locally. The direct path
requires grouped verification or an eligible MTP layer, three or four queries, four 128-wide
index heads and at least 8,192 pools. With 65,535 synthetic pools, the
three-query scorer took 49.83 µs versus 62.92 µs. With four queries
it took 62.11 µs versus 76.64 µs. These are isolated HIP event medians.

### First grouped build

All 20 independent 256K requests matched the earlier serial-checked
outputs and draft counts at the default 0.55 MTP confidence threshold.
Measured over five 513-token rounds, individual median decode reached
78.02 tok/s, with a minimum of 76.38 and a maximum of 79.15. Group
throughput including TTFT rose from 291.53 to 303.24 tok/s. Median
TTFT increased from 107.70 to 125.86 ms. VRAM sampled after a round
stayed at 31.38 GiB.

The following rocprofv3 sample aligns 32 complete steps using target
embedding launches 51 through 20 from the end of the last 129-token
round. It differs from the earlier window aligned on individual draft
screens. Each column covers the same number of target steps. Draft
counts and the distribution of matrix shapes can vary slightly.

| Counter or total duration | Earlier IQ build | First grouped build |
| --- | ---: | ---: |
| Draft input rows | 327 | 330 |
| Vocabulary screens | 327 | 96 |
| Time in those screens, ms | 57.15 | 30.40 |
| Stream synchronizations | 359 | 128 |
| QSA histogram scorers for two to four rows, ms | 84.90 | 77.25 |
| Q5_K multi-row GEMV, ms | 66.15 | 66.02 |
| Total trace window, ms | 1331.93 | 1288.87 |

The largest measured saving came from sharing the draft screen. The
first Q5_K change alone had little measurable effect on the total.
Four-query QSA scoring in grouped verification took 61.27 µs per launch,
down from 73.49 µs. The three-query path took 57.36 µs, up from 56.38 µs.

### Second grouped build

The next build keeps two 32-feature activation groups per lane and
query in registers throughout the grouped projection. The MTP mixer
writes directly to each query's contiguous screen input. In the
isolated four-query screen, the median fell from 399.97 to 300.66 µs.
The single-query screen retains its shared-memory loop.

For Q5_K projections of width 4096, five through eight rows now have
a fixed loop bound and wave-uniform row index. Six rows keep scalar
scale loads. Other supported sizes use aligned paired loads. With
2,048 outputs and rotating weights, six rows fell from 23.51 to
18.55 µs and eight from 27.90 to 20.95 µs. The direct QSA histogram
also covered two queries and the eligible MTP layer in this build. A persistent-buffer
test checks exact scores, selected indices and histogram reset for two
through four queries, including 65,536 equal scores and pool crossings.

A separate 8K experiment varied `TINTERO_QWEN4_MTP_MIN_P` on the first
grouped build using new archives, 129 tokens per request and two
concurrent rounds. All four output digests were identical across
settings. Proposal counts changed as expected.

| Minimum probability | Accepted / offered per round | Slowest individual tok/s | Group tok/s by round |
| --- | ---: | ---: | ---: |
| 0.40 | 330 / 489 | 77.86 | 313.32, 314.69 |
| 0.55 | 325 / 442 | 79.81 | 321.15, 321.33 |
| 0.65 | 322 / 415 | 81.52 | 328.52, 328.02 |

The second build with the default 0.55 threshold matched the same 8K
serial reference and proposal counts. Its slowest requests delivered
80.63 and 79.79 tok/s. The threshold is part of the archive identity.
Changing it and trying to resume a 256K archive correctly triggered
the 120,000-token prefill guard. Use staged prefill again for a new
threshold. The benchmark records the threshold in the JSONL header.

### Confidence threshold comparison at 256K

The reference is the previous IQ, mixer and router build. Both candidate
columns use the same second grouped binary. Only the MTP confidence
threshold changes between them. The 0.65 run preceded 0.55. Each run
prepared four separate documents in twelve requests, generated a
33-token warm-up per agent, ran four serial controls and then five
simultaneous rounds of 513 output tokens per agent.

| Metric | Reference | Second 0.55 | Second 0.65 |
| --- | ---: | ---: | ---: |
| Prefix preparation, s | 249.67 | 248.81 | 248.94 |
| Median individual decode, tok/s | 74.96 | 79.25 | 79.82 |
| Lowest individual decode, tok/s | 73.40 | 77.36 | 77.64 |
| Highest individual decode, tok/s | 76.28 | 80.45 | 81.70 |
| Individual requests at 80 tok/s | 0/20 | 4/20 | 10/20 |
| Rounds with all four at 80 tok/s | 0/5 | 0/5 | 0/5 |
| Group throughput with TTFT, tok/s | 291.53 | 306.89 | 306.44 |
| Group range, tok/s | 291.29–291.92 | 306.66–307.21 | 305.94–308.19 |
| Serial throughput with TTFT, tok/s | 190.30 | 196.00 | 196.94 |
| Median TTFT, ms | 107.70 | 113.87 | 129.32 |
| MTP accepted / offered per round | 1364 / 1732 | 1364 / 1732 | 1343 / 1638 |
| MTP acceptance | 78.75% | 78.75% | 81.99% |
| Sampled VRAM, GiB | 31.38 | 31.38 | 31.38 |

All 40 candidate outputs matched their own serial controls and the earlier
reference digests. The 0.55 run also matched the earlier per-agent
proposal and acceptance counts. Higher confidence filtered out more
drafts. It increased the acceptance fraction while reducing accepted
tokens by 21 per round. Each agent's median at 0.55 was 77.51, 80.29,
79.50 and 79.04 tok/s, in task order. At 0.65 the medians were 77.66,
80.59, 81.01 and 79.16 tok/s. The LRU task was the slowest in both.

Keep the default threshold of 0.55. It improved median decode by 5.72%
and group throughput by 5.27% over the previous build. Its median TTFT
rose by 6.17 ms over that build and was 15.45 ms lower than at 0.65.
The throughput ranges overlap between thresholds. The slowest observed
request at 0.55 still needs 3.41% more throughput for 80 tok/s. The
group needs 4.27% more for 320 tok/s including TTFT. This is a fixed
synthetic workload with warm prefixes. Matching token IDs does not
establish retrieval accuracy, programming quality or production safety.

The final extracted Q5_K kernels matched all 14 combinations of shape
and token count bit for bit. Guard words were unchanged, including
2,039 and 8,191 output rows. The native suite passed 29 tests with
two WMMA skips. The NumPy Hadamard check and 38 Python tests passed.
A separate staggered test covered widths one, two and four, directed
cancellation and reuse of a cancelled slot.

### Restored prefixes and two-query QSA

For each threshold on the second grouped build, a fresh process
restored 260,096 positions per agent and read 2,048 additional input
tokens. A 33-token warm-up preceded three rounds without serial
warm-up. At 0.55 the median decode rate was 79.75 tok/s and the
minimum was 78.02. At 0.65 they were 80.13 and 78.18. All 24 digests
matched the earlier reference. Each setting reproduced its own
per-agent proposal and acceptance counts. No four-way round passed
the 80 tok/s target.

In the 32-step trace, the second build spent 23.50 ms in grouped
screens, 61.84 ms in Q5_K GEMV and 80.32 ms in multi-query QSA
scorers. Two-query QSA alone accounted for 22.76 ms over 422 launches.
The earlier packed two-query histogram needed 17.78 ms over 422
launches. This integrated regression outweighed the isolated result.
The final build keeps the original local histogram for two queries.
It also resets the active MTP histograms with a single grid, one
block per query. The proxy test checks every reset bin and compares
all vocabulary scores, range and nonfinite indicators for groups of
two, three and four against separate dispatches.

### Final run with the two-query fallback

Use the second build's flags with the default 0.55 confidence threshold
and a fresh archive. The command below assumes the three switches from
this section and the earlier grouped verification settings are active.

```bash
python3 tools/qwen4_four_bench.py --model "$MODEL" --engine build/tintero \
    --independent --serial --k 256 --tokens 513 --rounds 5 \
    --archive "$work/final" --log "$work/final.log" \
    --reference "$work/iq16run.jsonl" \
    --vram /sys/bus/pci/devices/0000:03:00.0/mem_info_vram_used > "$work/final.jsonl"
```

Omit the reference argument when generating a new serial-checked
baseline. For the restart test keep the same binary and archive, omit
`--serial`, add `--resume`, use three rounds and supply the final JSONL
as the reference. Write the new log and results to separate files.

| Metric | Earlier IQ build | Final build |
| --- | ---: | ---: |
| Prefix preparation, s | 249.67 | 249.03 |
| Median individual decode, tok/s | 74.96 | 79.53 |
| Minimum individual decode, tok/s | 73.40 | 77.64 |
| Maximum individual decode, tok/s | 76.28 | 80.47 |
| Group with TTFT, tok/s | 291.53 | 307.40 |
| Serial with TTFT, tok/s | 190.30 | 198.06 |
| Median TTFT, ms | 107.70 | 123.87 |
| MTP acceptance | 78.75% | 78.75% |
| Sampled VRAM, GiB | 31.38 | 31.38 |

The final task medians were 77.95, 80.36, 79.65 and 79.32 tok/s.
Group throughput ranged from 305.88 to 307.54 tok/s. All 20 outputs
matched serial and the previous IQ reference with identical MTP counts.
The GPU verified four requests together in 828 of 857 grouped steps.
Median decode gained 6.09% and group throughput gained 5.44%. Median
TTFT increased by 16.17 ms. Six of twenty individual requests reached
80 tok/s. No round met the target on all four, and the slowest request
still needs 3.04% more throughput. These paths remain experimental
and disabled by default.

After restart, each of the four requests restored 260,096 positions
and read 2,048. All 12 outputs across three measured rounds reproduced
the serial-checked digests and per-agent proposal counts. Median
individual decode reached 80.13 tok/s, minimum 78.23 and group
throughput 309.56 tok/s. Two agents remained below 80 in each round.

In the final 32-step profile, 329 draft rows used 96 vocabulary
screens and 96 histogram resets. Total screen time was 23.77 ms,
Q5_K multi-row GEMV took 61.91 ms and the two multi-query QSA scorers
took 75.26 ms together. The original two-query scorer returned to
40.06 µs per grouped launch. The three-query path still took 57.55 µs
versus 56.38 µs for the earlier grouped verification path. The
four-query scorer fell from 73.49 to 61.51 µs. IQ gate/up and down
remain the largest combined cost at 181.81 ms of the 1,273.66 ms
trace window. The timing differences between the last two builds are
small relative to request and scheduling variation.

The benchmark used an isolated 264,192-position engine. The service
was restored after each window with four active slots and a context
limit of 260,096. None of the experimental switches was deployed.
