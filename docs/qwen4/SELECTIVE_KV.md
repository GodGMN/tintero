# Qwen4 selective KV on gfx1201

The opt-in mode `TINTERO_QWEN4_KV=q8-recent` stores all K and V in
symmetric Q8 with one FP16 scale per 32 elements. Each attention layer
also stores a private FP16 ring per live conversation. For query position
`q`, the interval from `max(0, q - 4095)` through `q` uses that ring.
QSA selects absolute positions before this choice. The ring preserves
precision only for selected recent keys. It does not force any particular
key into the selection.

A chunk can write 2,048 rows before the first query reads its keys.
The physical ring therefore has 6,144 rows, each with 512 K and 512 V
elements. The extra 12 MiB per attention layer also travel with every
saved recurrent state. On the tested model with MTP, the 11 rings cost
132 MiB per snapshot. Two prompt checkpoints and the live ring together
cost 396 MiB before allocator rounding, scratch space or speculative state.
For comparison, a token across these layers costs 22,528 bytes in FP16
and 11,968 bytes in Q8, excluding pooled index keys. At short lengths
the fixed cost can exceed the saving.

## Reproducing the measurements

Build a Release HIP engine for gfx1201 with tests enabled. Run the native
[benchmark](../../tools/qwen4_kv_bench.py) on an idle device, with
`MODEL` pointing to shard 1 and `ROCR_VISIBLE_DEVICES` selecting the
dedicated GPU. Set `--vram` to the corresponding PCI sysfs counter when
the device is not at 03:00.0. Use a fresh private directory for each
archive experiment, then reuse it to test a restart.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for mode in f16 q8 q8-recent; do
    python3 tools/qwen4_kv_bench.py --engine build/tintero --model "$MODEL" \
        --mode "$mode" --suffix --log "$mode.log" > "$mode.jsonl"
done
python3 tools/qwen4_kv_bench.py --engine build/tintero --model "$MODEL" \
    --mode q8-recent --context 16384 --replay --archive ./kv-replay --log replay.log
```

The driver requests 2,048-row prefill with split 1,024-row GEMMs in all
modes. This overrides the Q8 chunk default. Check the engine log for
`gfx1201 prefill 2048, split GEMM 1024`. A 7-token warmup precedes the
first measured prompt. Model load is excluded. Each size uses 1,024
positions per K. The stages are 8, 32, 64, 120, 224, 256, 360, 464 and
500K. The three intermediate stages generate one token each. At the six
targets the request asks for 129 greedy tokens. An edit to the end of
the prompt replays the last incomplete checkpoint interval. The engine
rejects more than 120,000 uncached tokens before the prefill loop.

The requests use generated weather logs, three sample numbers near the
start, middle and end, and a counting task to fill the decode interval.
The highly predictable continuation favors speculative decoding.
Recovery is the number of six-digit samples returned, with a separate
check for order. The same first sample recurs at all lengths. These are
functional probes, with one run per cell and no estimate of real-world
answer quality or run-to-run variance.

Prefill throughput divides newly processed tokens by the engine's prompt
time. TTFT uses the native client clock from submission to first token,
including serialization of the complete prompt. Decode throughput uses
output tokens after the first divided by engine decode time. VRAM is the
whole device sampled every 25 ms. Peaks can miss short allocations and
reflect elastic growth, including earlier requests. The single-stream
comparison allows suffix drafting alongside three MTP steps. The other
tests turn off suffix drafting to isolate MTP.

## Kernel checks

The [mixed attention test](../../tests/qwen4_splitkv_test.cu) builds an
independent FP16 reference for each query from signed bytes, unequal
scales and distinct ring contents. It compares all Flash outputs and
Split-KV partial maxima, sums and vectors bitwise. Cases include both KV
heads, a physical wrap, moving age cutoffs, noncontiguous selection,
partial tiles, dense rows and unselected rows within a selected launch.
The [QSA test](../../tests/qwen4_qsa_topk_test.cu) compares the scoring
and selection paths across a pool boundary at 512,000 positions.

On gfx1201, 28 CTests passed with the filter
`-R 'qwen4|prefix_(store|archive)' -E hadamard_numpy`. Two native
gfx1100 WMMA parity tests skipped. The NumPy Hadamard check passed
separately using the server virtual environment. The benchmark checks
passed all 28 cases with `python3 -m unittest tools.test_qwen4_kv_bench
tools.test_qwen4_mtp_bench tools.test_prefix_disk_bench`.

## Why the first version was slow

The original Flash scan unrolled eight K groups per thread. Each mixed
read also selects a source and expands Q8 bytes into FP16. On this ROCm
10.0 build, LLVM reported 309 spilled vector registers for dense mixed
attention and 300 for selected mixed attention. The corresponding
private segments were 1,232 and 1,188 bytes per lane. Keeping one
iteration live reduces those counts to zero. The final mixed kernels
use 82 and 87 VGPRs respectively. FP16 retains its eight-way unroll,
78 VGPRs and zero spills. The change is confined to the HIP Flash
kernel, now shared with the test in
[flash_rdna4.cuh](../../src/qwen4/flash_rdna4.cuh).

A separate rocprofv3 kernel trace used 8,192 input tokens, 33 output
tokens, a 16,384-position capacity and no suffix extensions. The 33
output IDs matched. These are sums of device durations under profiling.

| Kernel family | Calls per run | Prototype ms | Revised ms |
| --- | ---: | ---: | ---: |
| Flash dense | 10 | 490.64 | 29.50 |
| Flash selected | 30 | 2,784.30 | 197.51 |
| Split-KV FP16/mixed partials | 116 | 4.03 | 3.92 |
| QSA kernels with `qsa_` in their name | 1,350 | 11.62 | 12.00 |

An isolated scan at position 32,768 used 1,024 query rows and 2,048
selected positions in groups of 16. With 25% recent keys, two HIP-event
runs measured 46.06–46.47 ms originally and 4.062–4.064 ms after reducing
the unroll. An additional packed half-pair conversion measured
4.021–4.032 ms. The latter was left out given the small isolated gain
and the additional rounding path to maintain.

For the same selection, 12/24/48 splits took about 39/22/15 µs for one
decode row and 56/40/40 µs for four verification rows, excluding final
reduction. Keep 48 and 24 respectively. More splits write more partials
and can change summation order. Whole-model profiling should precede
further changes to this schedule.

## R9700 results, 21 December 2026

Radeon AI PRO R9700, gfx1201, 31.86 GiB usable, 250 W, Ryzen 9 9900X,
Ubuntu 26.04.1, HIP 7.15, hipBLASLt enabled, 512 MiB PLE, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS
and the Q8_0 n-gram shard. FP16, Q8 and the initial mixed mode used
`2b7fef36` with a local 120,000-token prefill guard. The revision exposes
that guard through `TINTERO_QWEN4_MAX_PREFILL`, disabled by default.
Passing nine uncached tokens with a limit of eight was rejected. All
measured long requests processed at most 107,520 new tokens per call
in the single-stream runs.

The total includes the three intermediate prefills, 520,192 tokens in
all. Aggregate decode uses 768 steps across the six target requests.
Each run returned all 18 requested samples in order. At 120K the FP16
answer also quoted the station label S121330, excluded from sample
matching. Suffix extension was allowed. The revised run logged zero
suffix proposals. The original runs recorded combined draft counters.

| Mode | Prefill s | Input tok/s | Decode tok/s | Peak GiB | Accepted/offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| FP16 | 124.32 | 4,184 | 269.4 | 28.84 | 572/577 |
| Q8 | 145.09 | 3,585 | 263.2 | 23.83 | 569/578 |
| Q8-recent, initial | 341.57 | 1,523 | 266.4 | 24.27 | 569/580 |
| Q8-recent, revised | 127.71 | 4,073 | 264.8 | 24.20 | 569/580 |

The revision preserved the output token ID digest and both draft counts
for each of the nine requests compared with the initial mixed mode.
The mixed and FP16 output digests differed at 64K and 120K. Successful
sample retrieval does not imply matching logits.

### Revised Q8-recent per request

| K | Reused | Read | Prefill s | Input tok/s | TTFT s | Decode ms | Decode tok/s | Peak GiB | MTP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 0 | 8,192 | 2.059 | 3,978 | 2.062 | 455.1 | 281.23 | 18.26 | 95/97 |
| 32 | 7,168 | 25,600 | 4.332 | 5,909 | 4.339 | 449.9 | 284.51 | 18.57 | 95/96 |
| 64 | 31,744 | 33,792 | 5.876 | 5,751 | 5.889 | 479.3 | 267.06 | 18.98 | 94/99 |
| 120 | 64,512 | 58,368 | 10.790 | 5,409 | 10.812 | 491.8 | 260.27 | 19.60 | 93/96 |
| 256 | 228,352 | 33,792 | 7.912 | 4,271 | 7.957 | 483.3 | 264.86 | 21.30 | 96/96 |
| 500 | 474,112 | 37,888 | 13.388 | 2,830 | 13.472 | 541.1 | 236.57 | 24.20 | 96/96 |

### Checkpoint lifetime

At 8K, a repeated GPU prompt reused 8,192 tokens in 2.7 ms to first
token. Editing the tail and returning to the original prompt reused
7,168 tokens each time. The replayed original gave identical IDs.
With one active slot and three cache slots, an unrelated conversation
evicted the first prompt. Restoring it from RAM took 173 ms to first
token, or 406 ms with disk parking alone. Each parked record was
515,058,728 bytes. Both restored all 8,192 tokens with matching output.

The persistent [archive from #246](https://github.com/GodGMN/tintero/pull/246)
survives a process restart. It imported 7,168 positions (296,457,744
bytes, 108.6 ms archive read) and replayed the remaining 1,024 tokens
for 1.11 s TTFT, versus 2.19 s on the initial request. The original,
repeat, edit and return all matched their pre-restart outputs.
The file identity includes the executable, weights, layout, context,
state size and Qwen4 environment. Use the same binary and configuration
to test a hit. Disk parking and persistent archive reuse are separate
mechanisms.

The same four prompts matched with serial verification and MTP loaded.
Disabling MTP changed wording on the edit while returning all samples.
Forcing Split-KV for prefill with `TINTERO_QWEN4_NO_FLASH_ATTN=1`
changed the output. The original question produced the correct three
numbers plus a duplicate, and the edited question omitted one within
129 tokens. Both failed strict ordered matching. The two attention
paths have different reduction and rounding orders.

### Multiple conversations

For independent 8K requests, run `--independent --context 16384` with
`--batch 1`, `2` and `4`. One slot runs all four requests sequentially.
The first two took about 4.31 s sequentially and 4.41 s together. Four
took 7.90 s sequentially and 8.05 s together. All outputs matched the
single-slot reference for the same agent. Peak VRAM was 18.24, 18.67
and 20.53 GiB respectively.

For longer runs, use `--batch 4 --context 124928 --archive ./kv-four`
or `--batch 2 --context 514048 --archive ./kv-two`. Each agent asks for
a different order of the same three samples. The initial branches load
the common prefix from the archive when no resident match exists.
Then the same resident prompts run serially and concurrently within the
same engine. Throughput below counts all generated tokens over elapsed
group wall time, including submission, TTFT and any early stops. Actual
GPU width comes from the engine trace. Single-stream decode above uses
a different denominator.

| Context | Two serial | Two together | Four serial | Four together |
| --- | ---: | ---: | ---: | ---: |
| 8K | 274.93 | 256.87 | 273.51 | 269.97 |
| 32K | 217.27 | 200.33 | 243.57 | 238.52 |
| 64K | 252.33 | 240.55 | 222.94 | 219.21 |
| 120K | 236.88 | 224.28 | 245.47 | 249.16 |
| 256K | 232.21 | 230.13 | — | — |
| 500K | 202.93 | 206.93 | — | — |

Two mixed slots at 500K peaked at 30.51 GiB. Four at 120K peaked at
25.69 GiB. At 264,192 positions, the mixed engine admitted three of
four requested slots, budgeting 4,005 MiB per additional slot with
11,335 MiB available and 33 MiB of batch scratch. At 514,048 positions,
requesting four also displaced 40 of 41 expert layers to host memory
and admitted only three. The comparison uses fully resident models.
Use `--admission` to check `active_slots` and `experts_vram` before
running another configuration.

All measured concurrent mixed outputs matched their serial counterparts.
Across four branches at 8K through 120K, 13 of 16 responses matched the
ordered answer (40 of 48 individual samples present). At 32K one agent
refused and another retrieved earlier samples from the document. At 64K
one refused. Repeating those three prompts with zero reuse in a single
slot reproduced the same token digests. Both branches at 256K and 500K
returned all three samples correctly. Reproduce the cold controls with
`--context 124928 --control 8 1 --control 32 1 --control 32 2 --control 64 3`.

### Capacity and recovery across formats

The largest fully resident runs used the following slot counts. All
throughputs are group tok/s. The setup column includes archive loads.
The two subsequent columns reuse resident checkpoints.

| KV | Agents | K per agent | Peak GiB | Setup | Serial | Concurrent |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP16 | 2 | 256 | 29.00 | 56.93 | 236.27 | 235.14 |
| FP16 | 4 | 120 | 28.95 | 78.36 | 255.08 | 259.14 |
| Q8 | 2 | 500 | 29.75 | 28.99 | 192.80 | 196.80 |
| Q8 | 4 | 256 | 30.96 | 66.26 | 233.05 | 248.83 |
| Q8-recent | 2 | 500 | 30.51 | 33.12 | 202.93 | 206.93 |
| Q8-recent | 4 | 120 | 25.69 | 99.09 | 245.47 | 249.16 |

The two-slot 500K FP16 admission probe put only 256 of 10,496 experts
in VRAM. All six measured configurations above kept 10,496 resident.
The maximum actual prefill across the batch runs was 108,544 tokens.

Across the same four branch prompts at 8, 32, 64 and 120K, FP16 returned
36/48 samples and 11/16 strictly ordered answers. Q8 returned 43/48 and
12/16. Revised Q8-recent returned 40/48 and 13/16. These counts use
the first branch setup only. Early stops, refusals and repetitions
affect the counts. No quality advantage is established.

### Serial and concurrent output parity

Q8 and Q8-recent matched the serial token IDs in every resident batch
comparison. With FP16 and MTP at 32K, two of four agents diverged.
In two further rounds with MTP, two agents diverged at output tokens
38 and 31 in the first round and all matched in the second. Both rounds
without MTP matched. Two-agent comparisons matched throughout. The
cause remains open. To repeat, use `--mode f16 --repeat-32k --context
124928 --batch 4 --archive ./kv-repeat` with `TINTERO_QWEN4_MTP=1`
and then `0`, using a fresh archive directory for each setting.

With MTP off, four concurrent agents reached 190–191 tok/s versus
115 tok/s serially in those repeats. With MTP on, four agents reached
202–203 tok/s versus 208 tok/s serially. The output lengths also
changed between settings. For this workload, batching helped most
when speculative decoding was disabled.

Keep Q8-recent opt-in. Prefer a single FP16 slot when it fits and
reproducibility matters. Before changing the default, investigate
the FP16 divergence and repeat the retrieval and speculation checks
on varied, representative prompts with several independent trials.

### Where to optimize next

At 500K the persistent loader reconstructed 509,952 positions
(6,667,736,592 bytes) in 5.37 s. The second branch saw 6.69 s TTFT.
The resident branch streamed its first token in 98 ms but took 7.63 s
to finish decoding while the other loaded. Aggregate throughput during
branch setup was 33.12 tok/s. The same two prompts reached 206.93 tok/s
once resident.

The [archive loader](../../src/prefix_archive.cpp) drains the previous
write, allocates a complete host snapshot, reads and verifies the
segments, then returns to the [scheduler](../../src/qwen4/protocol.cpp)
for GPU import. Only the last segment write runs asynchronously. A
useful next experiment is bounded asynchronous read and verification
while the resident slot continues decoding. Bind the destination only
after validating the snapshot, and retain the existing fallback on
corrupt or incompatible data. Another option for simultaneous forks
is sharing immutable completed KV pages with copy-on-write tails.
Recurrent state, partial pools, speculative state and recent rings must
remain private. Neither change is implemented here.
