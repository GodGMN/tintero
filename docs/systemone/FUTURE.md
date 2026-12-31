# SO-M06 future opportunities

Planning notes only; **none of these is implemented in phase 1** (the phase-1
branch contains instrumentation, profiling and benchmark/reporting tools only).
Numbers are from the cold realistic-state benchmarks in
[BENCHMARKS.md](BENCHMARKS.md), [M04.md](M04.md) and the confirmed R9700
profiling attribution in [M06_PROFILING.md](M06_PROFILING.md) §4.  Q8_0 is the
preferred configuration.

The confirmed bottleneck is the small-M (M <= 128) Q8 `linear_tile_kernel`
path: 76.2 ms for the 65-token prefix (95% of its kernel time, only 2.99% of
the R9700 memory roofline) and 13.2–13.7 ms per 36-token suffix row, whereas
the large-M path (`q8_to_fp16` + rocBLAS FP16 GEMM) does ~1024 tokens in
57–71 ms.  Reset (0.25 ms), save/restore (2.2 + 1.4 ms with ~0.9 ms copies),
host gaps (3–5 ms) and H2D copies (zero in prefix) are not the fixed cost.
Priority below is non-invasive-first: start with improvements behind existing
paths and knobs, then routing/batching changes that alter numerics and need a
full re-gate.

## (a) Lower the GEMM routing threshold for small M

Today `launch_linear` routes `M <= 2*kTileTokens = 128` to the fused
`linear_tile_kernel` path and `M > 128` to `q8_to_fp16` + rocBLAS FP16 GEMM.
At M=65 `linear_tile` splits into two token tiles (`ceil(65/64) = 2`, one
1-token tail) plus split-k reductions and takes 76.2 ms; the large-M path is
cheaper even at ~1024 tokens.  Route `M >= X` (candidate X between 16/32 and
128, tuned on both the 36-token suffix and 65–128-token prefixes) to the
dequantise+GEMM path, or lower the dispatch threshold with an env knob to
A/B it.  Reusing/caching the FP16 dequantised weight in the existing scratch
could avoid re-dequantising per row.

**Expected gain.**  The biggest single kernel win: replacing 76.2 ms of
`linear_tile` for M=65 with dequant (`q8_to_fp16` ~3.8 ms at M=1024) plus
GEMM could cut short-prefix kernel time by roughly 2–3× (toward ~30–40 ms),
and cut each 36-token suffix row from 13.2–13.7 ms toward a few ms; large
throughput gain for 8q–32q.  Exact gain needs measurement at M=36/65 after
routing; watch the FP16 dequantisation write/read traffic (1.46 GB Q8 to
~2.9 GB FP16) and VRAM scratch cost.

**Risk.**  High numerical risk: the large-M path changes summation order and
FP16 rounding vs `linear_tile`, so logits will change.  It must pass the
Q8_0 fidelity gates against the oracle and generative parity (greedy tokens
and step-1/step-2 logits hashes) on R9700; also check VRAM headroom for a
cached FP16 scratch and gfx1036 fallback behaviour.

**Validation needs.**  Rebuilt HIP binary; `score_check` + calibrated-v2
fidelity gates (Q8_0; Q4_K_M if affected); HIP/GEN parity; cold
realistic-state benchmark snapshot-on/off; compare both M=36 and M=65 kernel
times in the R9700 profiler.

## (b) Improve `linear_tile` occupancy and tiling for M = 36–128

Keep the existing path and semantics but fix its low efficiency:
`linear_tile_kernel<Q8>` achieves 19.1 GB/s at M=65 (2.99% of the 640 GB/s
R9700 roofline) and 108 GB/s at M=36 (16.9%).  For M=65, `kTileTokens=64`
produces two token tiles with a 1-token tail; the grid splits columns to reach
768 blocks (`split` up to 8/32/64 in the trace), adding `linear_sum_kernel`
reductions and low occupancy.  Tune token/row tile choice, avoid wasting a
full second token tile for 65 tokens (e.g. 32-token tiles, tail handling),
reduce split-k overhead, improve weight/activation staging and CTA shape for
M=36–128; keep the change behind an env knob for A/B.

**Expected gain.**  Even a 2–4× `linear_tile` speedup would cut short prefix
from ~84 ms to ~25–40 ms and suffix rows from ~20 ms to ~8–12 ms, without
changing the routing policy; it directly attacks the dominant kernel.
**Risk.**  Medium–high: tiling/reduction changes can alter numerics and must
keep parity; register/LDS pressure and gfx1201/gfx1036 differences; avoid
regressing the large-M path.  **Validation needs.**  R9700 profile on
M=36/65/128, Q8_0 fidelity gates + GEN parity, benchmark, and an env-gated
A/B showing no regression on Q4_K_M.  This is the most non-invasive first
attempt (same path, knob-off default).

## (c) Batch the suffix rows of a request into one forward pass

Snapshot-on currently processes each row serially: restore prefix state
(1.4 ms), run a 36-token suffix (`linear_tile` 13.2–13.7 ms + ~5 ms other),
download logits (~1 ms); 8q takes ~169 ms of suffix phase and 32q ~717 ms.
With the shared prefix checkpoint, the row suffixes are independent; batch
them into one forward pass (slot/row dimension with block-diagonal causal
attention or independent-slot kernels), restore the prefix once into
per-row state or restore per slot, and run the head once for all row ends.
Batching 8–32 rows also turns M=36 per row into a larger effective M that can
use the faster GEMM path.  On SYCL this only becomes useful after state reuse
(d); without it each row still has a different prefix recompute.

**Expected gain.**  Cut per-row launch/restore overhead and improve the
linear shapes; potential ~2–4× on the suffix/rows phase for 8q–32q (and even
more if routing + batching reach the large-M GEMM path); 1q is unchanged.
**Risk.**  High correctness risk (attention masks, row/slot isolation,
reduction-order parity, head gather); workspace/VRAM growth; response
ordering/error isolation.  **Validation needs.**  Per-row logits parity vs
serial SCORE/recompute, fidelity gates, 1/8/16/32q benchmark, and a
non-batched fallback path.  More invasive than (a)/(b).

## (d) SYCL state reuse (snapshot/restore)

SYCL `SyclScoreEngine::supports_snapshot()` is false, so every row recomputes
prefix + suffix from token 0; the long-row profile is ~1.38 s (about 1.36 s
in prompt batches, ~16 ms logits step) vs ~0.155 s short.  Implementing state
reuse requires a `Model` capture/restore of: `position`; per recurrent layer
`SyclDeltaState` device `memory` matrix, 4-tap history ring, `slot` and pending
prefix buffers, host mirrors if used; per attention layer KV rows `0..prefix`,
indexer positions/pool state and host mirrors, truncating logical positions on
restore; and `PleState` (`next_position`, `previous_tokens`, `previous_conv`,
prepared inputs/gating scratch).  `ScoreSession` already groups prefix slots
and calls `save_state()`/`restore_state()`; `SyclScoreEngine` needs to report
snapshots and copy into bounded reusable storage (ideally device snapshots).

**Expected gain.**  HIP shows 2.5–3.6× on long 8q–32q (long-8q 237 vs 588 ms,
long-16q 421 vs 1516 ms, long-32q 777 vs 2504 ms) and a slight loss at 1q;
on SYCL the ~1.36 s prefix dominates each row, so if save/restore is cheap
(~tens of ms) long 8q/16q/32q could drop from ~11/22/44 s toward roughly one
prefix plus suffix work (theoretical ~4–8× less row work).  1q may not
benefit.  **Risk.**  High correctness risk (missing mutable buffer/stale KV
changes logits); VRAM budget on B50; no cross-request cache needed.
**Validation needs.**  State-diff/unit tests, parity against recompute on
1q/8q/16q/32q, fidelity gates, and a fresh equivalent B50 benchmark.

## (e) Request batching or concurrency

Multiple independent SCORE requests / clients are serialized today: HIP HTTP
concurrency is flat at ~9.3–9.5 req/s from 1 to 8 clients with p50 scaling
from ~108 ms to ~847 ms; SYCL is flat at ~5.5–5.7 req/s Q8_0 and ~6.1–6.4
req/s Q4_K_M.  Batching independent requests (multi-slot state or grouping
rows after state restore) in one forward pass could turn latency scaling into
throughput and fill GPU shapes, especially alongside (c)/(d).  This is the
most invasive option and is lowest priority until single-request kernel work
(a)/(b) and (d) land.

**Expected gain.**  Up to ~2–4× throughput at 4–8 clients if batching fills
the GPU; 1 client unchanged; bounded by the 70 W B50 cap and per-request
state isolation.  **Risk.**  Very high: fairness/timeouts/per-request
isolation, ordering/nondeterminism, memory pressure, interaction with the
existing `kMaxActiveSlots`/batch decode machinery and HTTP admission.
**Validation needs.**  Multi-client isolation/timeout tests, concurrency
benchmark 1/2/4/8, fidelity/parity checks, fairness and error-path tests.

## Prioritized order (non-invasive first)

1. **(b)** knob-gated `linear_tile` tiling/occupancy for M=36–128 (same path).
2. **(a)** threshold/routing change to dequant+GEMM for small M (needs
   fidelity re-gate + generative parity, because numerics change).
3. **(c)** suffix-row batching within one request.
4. **(d)** SYCL state reuse.
5. **(e)** cross-request batching / concurrency.

None is implemented in phase 1; each should remain default-off/opt-in until
its parity gates and benchmarks pass.
