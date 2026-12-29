# SO-M06 future opportunities

Planning notes only; no code.  Numbers are from the cold realistic-state
benchmarks in [BENCHMARKS.md](BENCHMARKS.md) and [M04.md](M04.md).  Q8_0 is the
preferred configuration.

## (a) SYCL state reuse (snapshot/restore)

**What is missing.**  `SyclScoreEngine::supports_snapshot()` is false, so
`run_score` takes the recompute path: every row calls `Model::reset()` and
prefills `prefix + suffix` from token 0.  To reuse the shared prefix, the SYCL
`Model` needs an explicit capture/restore of every mutable sequence buffer at a
prefix boundary, and `SyclScoreEngine` needs to report snapshots and wire the
prefix checkpoint to `run_score`:

- `Model::position` (host counter; restored to prefix length).
- Per recurrent layer (`RecurrentState` / `SyclDeltaState`): device
  `memory` matrix, four-tap `history` ring, `slot`, and any pending
  verification replay buffers (`prefixes`); host mirrors (`convolution`,
  `next_slot`) if used by the path.
- Per attention layer (`AttentionState` / `SyclAttentionState`): device KV
  rows `0..prefix` (binary16 cache), indexer position/selection device buffer,
  and host state (`positions`, `pool_sum`, `tiled_keys` when used).  Restore
  must truncate logical positions to the prefix so the next row overwrites
  suffix rows and never reads stale KV.
- The PLE layer (`PleState`): `next_position`, `previous_tokens`,
  `previous_conv`, prepared inputs and gating scratch.
- No draft/MTP state for SCORE, but capture/restore must reject or ignore an
  active draft rather than silently mix it.

The implementation should copy into reusable per-request storage (ideally
device-side snapshot buffers with a bounded copy, not a fresh host allocation
per request) and expose `save_state()`/`restore_state()` in
`SyclScoreEngine`.  Existing `run_score` already groups prefix slots, calls
`save_state()` after the prefix and `restore_state()` per row, so the protocol
side is ready.  Tests should compare restored-row logits bitwise/within the
existing fidelity gates against recompute, and cover 1q/8q/16q/32q, empty
prefix, slots inside the prefix, and repeated requests.

**Expected gain.**  HIP shows the shape: snapshot-on vs snapshot-off p50 is
79 ms vs 85 ms at long 1q (snapshot is slightly *slower*, no gain), 237 ms vs
588 ms at long 8q (2.5×), 421 ms vs 1516 ms at long 16q (3.6×), and 777 ms vs
2504 ms at long 32q (3.2×).  On SYCL the per-row recompute is dominated by the
~1024-token prefix: the long-row profile is ~1.38 s (about 1.36 s in prompt
batches, ~16 ms in the logits step), whereas a short 65-token row is ~0.155 s.
Even with a state save/restore cost of tens of ms per request, long 8q/16q/32q
could drop from ~11 s/22 s/44 s toward roughly one prefix prefill plus the
per-row suffix work (theoretical ~4–8× less row work); 1q will not benefit and
may regress if save/restore is not cheaper than recomputing the prefix.  The
R9700 profiling window will quantify the exact save/restore cost that bounds
the achievable SYCL gain.

**Risk.**  High correctness risk: missing one mutable buffer or restoring
stale KV/positions changes logits; need strict parity gates and state
comparisons.  Memory/VRAM risk: snapshots add state buffers; B50 has a tight
weight/workspace budget and the existing KV is already allocated per context.
No cross-request prefix cache is needed for the benchmark (states are
distinct), so snapshot lifetime can stay per request.

**Complexity.**  High (model state serialization, device copy plumbing, score
engine integration, tests).  **Dependencies:** SYCL model state inventory,
device buffer copy API, existing fidelity gates and SYCL benchmark harness.

## (b) Request batching

**Multiple rows in one SCORE request.**  After the shared-prefix snapshot
exists, the per-row suffix tokens are independent.  Today the HIP snapshot-on
rows phase serializes `restore_state` + ~36-token suffix prefill + logits per
row (~22 ms/row: 717 ms for 32 rows).  A batched row pass would restore the
prefix once into per-slot/row state and evaluate the row suffixes together
(block-diagonal causal attention or slot-indexed batched kernels), then run the
output head once for the row-end positions.  On SYCL, batching rows without
snapshot reuse is not a substitute for (a) — each row still has a different
prefix recompute — but once state reuse exists the same batched suffix pass
applies.  **Expected gain:** cut the fixed per-row restore/launch/head cost;
potential 1.5–3× on the rows phase and higher throughput for 8q–32q; 1q is
unchanged.  **Risk:** batched kernels can change reduction order and fail the
engine-fidelity gates; attention masks/slot isolation and VRAM scratch growth
are error-prone; response ordering and per-slot error isolation must be
preserved.  **Complexity:** high.  **Dependencies:** (a) state reuse, batched
prefill/attention/recurrent kernels, ScoreSession multi-row scheduling and
parity gates.

**Concurrent clients.**  The server currently serializes SCORE requests: HIP
HTTP concurrency is flat at ~9.3–9.5 req/s from 1 to 8 clients, with p50
scaling linearly from ~108 ms to ~847 ms.  Batching independent requests in
one forward pass (multi-slot/model state, or grouping requests' rows after
state restore) could turn that latency scaling into throughput by using
under-filled GPU shapes at 1q and overlapping copies/syncs across clients.
**Expected gain:** up to ~2–4× throughput at 4–8 clients if attention/MoE
batch efficiency holds, but bounded by per-request state isolation and the
B50's 70 W cap; 1 client is unchanged.  **Risk:** fairness/timeouts/per-request
isolation, nondeterministic ordering, memory pressure, and interaction with
the existing `kMaxActiveSlots`/batch decode machinery; must not mix states or
leak logits across clients.  **Complexity:** very high.  **Dependencies:**
multi-slot state snapshots, scheduler/queue admission in `serve/systemone`,
batched kernels, and concurrency regression tests.

## (c) Kernel optimizations informed by profiling

**HIP.**  Static analysis points to two clusters:

1. *Small-M prefill path.*  The ~65-token prefix is slower than the
   ~1024-token prefix, so measure and then optimize the shape-specific path:
   recurrent/WY/fused threshold selection, dense projection tiling, PLE
   gather, and launch count across 24 layers.  The profile will split kernel
   time, copies and syncs; candidates are small-M GEMM/tile selection,
   fusing/removing per-layer launches, and overlapping or eliminating the PLE
   host sync.  **Expected gain:** remove much of the ~20–25 ms short-vs-long
   inversion and reduce prefill kernel time by ~10–30% (bounded by the
   profiling attribution; no guaranteed figure before the window).  **Risk:**
   numerical parity regressions on the strict logit gates, device-specific
   correctness (gfx1201/gfx1202 paths), and different behavior across Q8_0 vs
   Q4_K_M.  **Complexity:** medium–high per kernel.  **Dependencies:** R9700
   profiling window, parity harness, and a repeatable benchmark.
2. *Row/head path.*  The suffix prefill is only ~36 tokens but is run once
   per row with a full logits download/sync.  Fused small-M projection/head
   kernels or candidate-only readout (subject to the contract) could reduce the
   per-row tail; see also (d).  **Expected gain:** 1–3 ms/row unless profiling
   shows the restore or head is dominant; secondary to (a).  **Risk:** logit
   parity and contract/reporting changes.  **Complexity:** medium.
   **Dependencies:** profiling attribution of `rows_ms`.

**SYCL.**  The B50 profile shows prompt batches dominate: a ~1024-token
long row spends ~1.2 s in 256-token `prefill_batch` calls and ~16 ms in the
final `logits_step`, with a noticeable first-single-token/startup batch on a
cold process.  Kernel work to profile on B50: dense Q8_0/Q4_K_M projections
(`project`/prompt tiles), attention/DeltaNet kernels, and the TBB/host
prompt-parallel overhead.  Preload/resident projection and batch-shape tuning
are natural first levers.  **Expected gain:** 1.2–2× on prompt-prefill kernel
time if the dominant projection/attention kernels can be re-tiled or fused;
logits-step tuning is secondary for long rows but ~9% of short 1q.  **Risk:**
logit drift/parity gate failures, B50 thermal/power throttling at the 70 W
cap, and sensitivity to driver/kernel scheduling.  **Complexity:** medium–high.
**Dependencies:** B50 profiler results, parity tests, and (a) to avoid
recomputing the prefix in the first place.

## (d) Removing the fixed overhead

**HIP fixed operations to attack** (details in
[M06_PROFILING.md](M06_PROFILING.md)):

- *Device-resident snapshot.*  `save_window_state`/`restore_window_state`
  currently round-trip the whole recurrent/PLE window state through a
  zero-initialized host `std::vector` and ~100+ small `cudaMemcpyAsync`
  calls per save/restore, with a stream sync at each boundary.  Keeping the
  snapshot in a dedicated device buffer and copying D2D (or restoring in
  place) removes PCIe transfer, host zero-fill, and per-buffer API overhead;
  packing the buffers or using one contiguous staging buffer reduces the copy
  count.  **Expected gain:** removes most of the save/restore fixed cost.  In
  the current numbers snapshot-on is *slower* at 1q (106.9 vs 91.1 ms short
  1q; 85.1 vs 78.8 ms long 1q), so cutting that cost both removes the 1q
  regression and trims 8q–32q rows latency.  **Risk:** VRAM headroom and
  snapshot lifetime/correctness; keep the existing per-request copy semantics
  and parity.  **Complexity:** medium.  **Dependencies:** profiling numbers,
  VRAM budget, score parity tests.
- *Skip snapshots for 1-row requests* (or when prefix/suffix ratio is below a
  threshold): recompute is already faster for 1q; a conservative rows<=1
  fallback recovers ~15% on short 1q immediately with no kernel work.
  **Risk:** path-dependent logits?  Snapshot-on/off produce slightly different
  logits by contract (both accepted by gates), so a threshold must be
  deterministic and documented; can use the same recompute path as
  `TINTERO_SCORE_NO_SNAPSHOT`.  **Complexity:** low.  **Dependencies:**
  decide allowed numeric difference policy (existing snapshot on/off report is
  already tracked).
- *Remove the redundant second reset.*  `finish_gen_state` calls
  `gpu_model->reset()` after `run_score` when there is no GEN state to
  restore; the next request also resets.  Skipping it when there is nothing
  to restore (or making reset lazy) removes a full state-zero pass outside
  `prefill_ms`/`rows_ms` and avoids cross-request overlap.
  **Expected gain:** small per request (~0.05–0.5 ms, larger if it drains
  work) and cleaner timing.  **Risk:** low if GEN/SCORE isolation tests cover
  interleaved GEN; must preserve the guard semantics.  **Complexity:** low.
  **Dependencies:** GEN/SCORE interleaving tests and `finish_gen_state`
  invariants.
- *PLE host path sync.*  If profiling confirms `sync ple indices` and host
  read/unpack in `gather_ple_indices`, use the read-only mapped PLE table or
  an asynchronous/overlapped PLE copy so prompt chunks do not synchronize the
  stream per layer/chunk.  **Expected gain:** potentially removes a large
  part of the unexplained short-prefix prefill cost (measured by the
  profiler; the gap is ~20–25 ms in M04).  **Risk:** host RAM registration /
  page-fault behavior, file I/O on first touch, and PLE parity; `try_map_ple`
  already has budget checks.  **Complexity:** medium.  **Dependencies:**
  `TINTERO_QWEN4_PLE_STATS`/SPROF confirmation, parity tests, memory budget.
- *Logits download.*  A full 993 KB `Vec(vocab)` is allocated, copied D2H and
  stream-synchronized per row; if the score contract only needs candidate ids,
  a candidate-gather readout could shrink the copy, but the current
  `ScoreEngine::read_logits()` contract returns the full row.
  **Expected gain:** <0.1–1 ms per row unless profiling shows the sync dominates;
  likely secondary to restore/PLE.  **Risk:** contract/API changes and
  candidate-gather kernel correctness.  **Complexity:** medium.
  **Dependencies:** contract review and profiling confirmation.

**SYCL fixed overhead** is much smaller relative to recompute: our B50
profile shows reset ~0.05–0.1 ms and the final single-token/logits step
~13–16 ms per row (~9% of a 155 ms short row, ~1% of a 1.38 s long row);
state reuse (a) is the dominant lever.  The one-token step does the full
24-layer forward plus output head, not only the logits download; keeping the
prefix state is more valuable than trimming this tail.
**Expected gain:** small (<10% on short 1q, ~1% on long) before (a).
**Risk:** low; **Complexity:** low–medium for a device-resident snapshot
restore; **Dependencies:** (a) and the B50 profile.  Budget the restore against
the ~1 s prefix recompute it replaces.
