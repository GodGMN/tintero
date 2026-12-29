# SO-M06b: profiling the HIP SCORE fixed per-request cost (preparation)

This document is preparation only.  The R9700 profiling window itself is run by
`tools/systemone/profile_hip_score.sh`; it never starts, stops or restarts
systemd units and refuses to run while the R9700 is occupied.

## 1. Static analysis of the HIP SCORE request path

Scope: `src/systemone/score_session.cpp` (`run_score`),
`src/qwen4/protocol.cpp` (`GpuScoreEngine`, `score_command`,
`capture_gen_state`, `restore_gen_state`) and `src/qwen4/gpu_engine.cu`
(`GpuModel` / `Impl`: reset, `prefill_chunk`, `run_window`, `run_chunk`,
`save_window_state`, `restore_window_state`, `read_logits`,
`download_last_logits_row`, PLE gather, graph/scratch handling).

The standalone benchmark sends `SCORE` requests to an engine started with
`--serve --decision` and no live `GEN` state, so the fixed operations below are
per `SCORE` request unless marked otherwise.

### 1.1 Outside `prefill_ms` / `rows_ms` (protocol around `run_score`)

| step | code path | hypothesis / expected cost |
| --- | --- | --- |
| `capture_gen_state` | `protocol.cpp` `score_command` → `capture_gen_state` | With no live `GEN` state (`live_pos == 0`, no checkpoints) this is host bookkeeping plus `set_ablate(false)`; expected <0.1 ms. With live `GEN` state it runs `save_window_state` (D2H recurrent state + stream sync) and `download_rows(0, live_pos)` (KV D2H + sync), expected many ms to tens of ms. |
| `finish_gen_state` | `protocol.cpp` `restore_gen_state` | With `live_pos == 0` and no checkpoints it calls `forget_prefix()` + `gpu_model->reset()`. **This is a second reset after `run_score`**, outside `prefill_ms`/`rows_ms`: it launches state-zeroing work that can spill into the next request's timing. Expected ~0.05–0.5 ms host if asynchronous; more if it hits a sync or scratch/graph transition. |
| SL/SDONE emission | `score_command` → `emit(...)` | Formatting and stdout flush; expected <0.1 ms. |

### 1.2 Snapshot-on `prefill_ms` (`run_score` snapshot branch)

| phase | code path | hypothesis / expected cost |
| --- | --- | --- |
| `reset` (once per request) | `GpuScoreEngine::reset` → `Impl::reset` | Clears caches/host flags, launches zeroing of `d_mtp_h`, `d_pos`, `d_qsa_hist`, PLE previous kernels, and per-layer `d_conv_state`, `d_ssm_state`, `d_pool_sum`, `d_recent_kv`, `d_ple_hist`; calls `shrink_kv_to_floor()`. If `stashed_decode_M > 0`, also releases prefill scratch and restores decode scratch. Expected ~0.05–1 ms steady state; can sync/resize or reallocate if KV mapping/scratch changes. |
| prefix prefill chunk(s) | `GpuScoreEngine::prefill` → `GpuModel::prefill_chunk` → `run_window` → `run_chunk` | For the 2B decider the prefill chunk is 1024 (`prefill_defaults`; `split_prompt_gemm` is off because `split_compatible` requires the 40-layer/2048-wide/256-expert shape), so ~65-token and ~1024-token prefixes each run one `run_chunk` with `logits=false`. Expected cost is dominated by 24 dense/recurrent layers plus PLE, but its shape-dependent kernels and host-memory PLE path are the prime suspects for the observed inversion (short ~83–88 ms > long ~58–63 ms). See §1.5. |
|  - `enter_prefill_mode(M, M)` | `gpu_engine.cu` | `wait_adapt_pending()`, computes `retain_short` (requires MTP and `M<=64`), `stash_decode_scratch` only when an expert-cache pool is active, and `alloc_activation_scratch(M)`. Scratch only grows when M exceeds `alloc_scratch_M`; growing calls `destroy_graphs()` if `M != alloc_scratch_M && stashed_decode_M == 0`. Steady state per request should be a no-op, but the first request of each prefix-length change pays allocation + graph destruction (a candidate initialization cost, not a per-request steady cost). |
|  - `ensure_kv_capacity(pos+M)` | `gpu_engine.cu` | No-op while the elastic KV mapping already covers the context (the M04 log showed 4096/32768 mapped for `--max-context 4096`). If mapping grows, VMM remap + expert-pool shrink can sync. Expected 0 steady state. |
|  - uploads / embed | `run_chunk` | Two H2D `cudaMemcpyAsync` per chunk (`d_pos` 4 B, `d_tokens` M×4 B) and an embedding broadcast kernel; expected small fixed API overhead plus M-dependent kernel. |
|  - per-layer work | `run_chunk` | 24 layers × (PLE where present, mixer, recurrent/attention, combine, FFN/MoE, combine). Launch count is high; M=65 vs M=1024 changes GEMM/tile/recurrent kernel selection (e.g. WY/fused paths have M thresholds around 32/64/128). |
|  - PLE gather | `run_ple` → `gather_ple` → `gather_ple_indices` | When the PLE table is on host and not host-mapped via `TINTERO_QWEN4_PLE_HOST_MIB`, the host path copies indices D2H, **calls `cudaStreamSynchronize("sync ple indices")` per chunk**, reads/unpacks PLE rows from the file/mmap, then copies embeddings H2D. Read-ahead/row-cache behavior depends on `ple_auto_window`, `ple_read_ahead`, `TINTERO_QWEN4_PLE_READ_AHEAD`, `TINTERO_QWEN4_PLE_ROW_CACHE_MIB`. This is the only obvious hard device sync inside the prefix prefill; hypothesis: PLE host I/O + sync is a material part of the fixed cost and may behave differently for 65 vs 1024 tokens. `TINTERO_QWEN4_PLE_STATS=1` (and the SPROF phases) will confirm. |
|  - no logits on prefix | `run_chunk` | `logits=false`, so no head GEMM or logits D2H here. The stream is still asynchronous when `prefill_chunk` returns; the actual device work is drained by `save_window_state`. |
|  - graph capture/replay | `gpu_engine.cu` decode/verify graphs | **Not used by SCORE prefill**: `run_chunk` for M>16 (prefix 65/1024 and suffix 36) takes the prefill path, and `step_decode` graph replay is only for M==1; `destroy_graphs()` is only reachable on a scratch-size change (`alloc_activation_scratch`), LoRA switch, or an expert-cache `enter_decode_mode` release. On this dense model `cache.total_rows == 0`, so graph capture/replay is expected to contribute nothing per request; verify in the rocprof trace (hip graph launch records) and SPROF. |
|  - device syncs | `gpu_engine.cu` | No `hipDeviceSynchronize` on the steady per-request path; the explicit syncs are `cudaStreamSynchronize` under the HIP compat shim: `sync ple indices` (per PLE chunk, host PLE path), `sync logits` (per logits read), `finish saving prefix window` (once per request), `finish restoring prefix window` (once per row), and `sync win_offs` if `enter_decode_mode` flushes recorded window offsets. |
| `save_state` | `GpuScoreEngine::save_state` → `GpuModel::save_window_state` | Allocates a host `std::vector<uint8_t>` of `prefix_state_bytes()` (this value-initializes the whole buffer to zero on the CPU), then issues one `cudaMemcpyAsync(D2H)` per buffer in `prefix_buffers()`: `d_ple_prev`, optional MTP residual, and per-layer `d_ple_hist`, `d_conv_state`, `d_ssm_state`, `d_pool_sum`, `d_recent_kv` — on the order of ~100+ small copies plus the large recurrent matrices (tens of MiB total; exact `bytes` is emitted by SPROF). Then `cudaStreamSynchronize("finish saving prefix window")`, which waits for the whole prefix GPU pipeline plus the copies. **Expected fixed cost: host zero-fill of the state buffer + ~100 memcpy enqueues + PCIe D2H bandwidth + the prefix GPU work attribution point.** This is included in SDONE `prefill_ms`. |

### 1.3 Snapshot-on per-row `rows_ms`

| phase (per row) | code path | hypothesis / expected cost |
| --- | --- | --- |
| `restore_state` | `GpuScoreEngine::restore_state` → `GpuModel::restore_window_state` | Re-issues ~100+ `cudaMemcpyAsync(H2D)` of the recurrent/PLE window state from `saved_` (KV stays in the active sequence), then `cudaStreamSynchronize("finish restoring prefix window")`, then `resume_prefix` (host flags only). Expected fixed per-row cost of PCIe H2D + many small-copy API calls + sync; a prime candidate for a large part of the ~22 ms/row cost. |
| suffix prefill chunk (~36 tokens) | `GpuScoreEngine::prefill` → `prefill_chunk(count=36, logits=true)` → `run_chunk` | Same 24-layer path at M=36; `enter_prefill_mode(36, 36)` runs because 36 > `kMaxVerifyTokens` (16) and does not grow scratch once `alloc_scratch_M >= 36`; includes H2D `d_pos`/`d_tokens`, embed, layers, and `enter_decode_mode()` at the end because `GpuScoreEngine` passes `following=0`. In the dense/no-expert-cache branch `enter_decode_mode()` can still call `cudaStreamSynchronize("sync win_offs")` when `win_offs_records` is non-empty; in expert-cache mode it also flushes/shrinks/reloads pools. |
| head + logits download | `run_chunk` `need_logits` → `dense_linear(output_w, ..., rows=1)` → `read_logits(1, compact=null)` | Allocates `Vec(vocab)` (~248k floats ≈ 993 KB for this model), `cudaMemcpyAsync(D2H)` full logits row, `cudaStreamSynchronize("sync logits")`; `GpuScoreEngine` moves the vector into `last_` (no extra copy). Expected ~0.1–1 ms plus sync; SPROF logs exact `bytes`. If the fast head proxy/bitplane path is taken, `GpuScoreEngine` falls back to `download_last_logits_row` which re-projects `dense_linear` and syncs. |

### 1.4 Recompute (snapshot-off) path

Each row does `reset()` then a full-row prefill with `logits=true` over
prefix+suffix, with no save/restore.  That is why snapshot-on vs snapshot-off
comparison isolates the snapshot save/restore cost vs prefix recomputation:
at 1q snapshot-on is slower than snapshot-off, while at 8q–32q prefix reuse
wins because the prefix is not recomputed per row.

### 1.5 Why can ~65-token prefix prefill be slower than ~1024-token prefix?

Observed in M04 snapshot-on SDONE `prefill_ms` (which includes `reset`, prefix
prefill and `save_state`): ~83–88 ms for 65 tokens vs ~58–63 ms for ~1024
tokens; per-row `rows_ms` is ~22 ms in both.  Static candidates, in priority
order for the profiling window:

1. **PLE host path + per-chunk `sync ple indices`** in `gather_ple_indices`.
   If the PLE table is served from the host file/mmap without mapped gather,
   the sync and host read/unpack are paid per chunk; short prefixes have little
   GPU work to overlap, while long prefixes may overlap via `PleReadAhead` and
   amortize the read cost over 1024 tokens.  `TINTERO_QWEN4_PLE_STATS=1`
   reports row counts/hits/wait time; the SPROF `gpu_chunk` and rocprof kernel
   trace will show the gap between `sync ple indices` and the rest.
2. **Shape-dependent prefill kernel paths at M=65 vs M=1024** (WY/fused
   recurrent paths, tensor-core/tile selection, small-M tails).  The
   `gpu_chunk` host/sync split plus rocprof per-kernel time will show whether
   the extra ~20–25 ms is in specific kernels or in device idle/sync.
3. **Clock/power warm-up** is a minor possibility (short scenarios run first)
   but does not fit the steady per-row cost being equal; the SPROF timestamps
   and rocprof timestamps will show whether the first staged scenarios have
   low clock periods.
4. **Save/restore copy/zero-init cost is prefix-independent** and therefore
   only explains a constant baseline, not the short-vs-long difference.

The profiling script separates reset, prefix prefill chunk (with its
host/sync split), save, restore, suffix prefill, logits download, backend
subphases and explicit sync points via `TINTERO_SCORE_PROFILE=1`, and the
rocprofv3 trace attributes the same requests to kernels, copies, sync API
calls and host gaps.

## 2. Instrumentation (`TINTERO_SCORE_PROFILE=1`)

- Enabled only when `TINTERO_SCORE_PROFILE` is a non-empty value other than
  `0`; cached once per process.
- Default off: no device syncs, no timers, no stderr output; stdout wire
  responses and INFO/READY lines are unchanged.
- When on, emits `SPROF ...` lines on stderr only:
  - `req_begin` / `req_end` with absolute `start_us`/`end_us` (steady clock)
    for correlation with rocprof timestamps;
  - `phase` for `reset`, each `prefill_prefix_chunk`, `prefill_suffix_chunk`,
    `prefill_row_chunk`, `save_state`, `restore_state` with `host_us`,
    `sync_us` (explicit sync after the phase), `total_us`, token/logit counts;
  - backend subphases: HIP `engine_phase` (`prefill_chunk`,
    `save_state`, `restore_state`, `logits_download_fallback`),
    `gpu_phase` (`save_window_state`, `restore_window_state`,
    `logits_download`), `gpu_chunk` (each `run_window` chunk),
    `cmd_phase` (`capture_gen_state`, `restore_gen_state`, `emit_lines`);
    SYCL `sycl_phase` (`prefill_batch`, `logits_step`);
  - ROCTx ranges (`score_request`, phase names) guarded by
    `TINTERO_HAVE_ROCTX` (found by CMake when `roctracer/roctx.h` and
    `libroctx64` are available; the profile script adds `--marker-trace`).

## 3. R9700 profiling window

Run on an exclusive R9700 (no service solo; the script refuses if occupied and
never touches systemd):

```bash
tools/systemone/profile_hip_score.sh
```

Environment overrides: `M06_PROFILE_OUT` (default
`/mnt/pny/Modelos/systemone-ref/m06-hip-profile`), `M06_HIP_ENGINE` (default
`build-hip/tintero`), `M06_MODEL`, `M06_MODEL_DIR`, `M06_PY`, `ROCPROF_BIN`,
`M06_REPEATS` (default 3), `M06_WARMUP` (default 1).

The script:

1. takes `flock /tmp/tintero-r9700.lock` non-blocking and refuses if held;
2. refuses if the R9700 is occupied (`rocm-smi --showpids` / KFD via
   `m04_run.check_r9700_idle`);
3. runs Q8_0 only, `short_state_1q`, `short_state_8q`, `long_state_1q`,
   `long_state_8q`, snapshot on and off:
   - `TINTERO_SCORE_PROFILE=1` driver run (warm-up 1 + 3 timed per scenario);
   - `rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --marker-trace
     --stats --output-format csv ...` with the same requests;
4. parses with `tools/systemone/parse_hip_score_profile.py` into
   `profile.json` and `profile.md`, attributing time to kernels, copies
   (H2D/D2H/D2D + bytes), sync API calls, host gaps (`wall - device union`)
   and the SPROF phase breakdown.

Expected duration: ~5–10 minutes on an exclusive R9700 (four engine loads and
~9 s of SCORE work plus rocprofv3 overhead; no 30 s idle/energy phase).

## 4. Instrumentation validation on SYCL/B50

`build-sycl/tintero-qwen4-sycl` was built from the branch and validated with the
CPU `systemone_score_session_test` (stdout identical with/without profiling,
stderr empty when unset), an old-vs-new SYCL binary default-output check
(bit-identical stdout and INFO/READY), and a B50 profile run under
`/tmp/tintero-b50.lock` with `TINTERO_SCORE_PROFILE=1` (Q8_0, teacher states,
warm-up 1 + 2 timed, short/long × 1q/8q; output in
`/mnt/pny/Modelos/systemone-ref/m06-sycl-profile/report.md`).

SYCL does **not** show the HIP short-prefix fixed-cost anomaly: per-row time
scales with prefix tokens (short 1q ~155 ms vs long 1q ~1.38 s).  The fixed
part inside a SYCL row is reset (~0.05–0.1 ms) plus the final one-token
`Model::step` (~13 ms short, ~16 ms long), which includes the full output
head; everything else is prompt batches (`prefill_batch`).  For 8q the row
work scales ~8× with 8× `logits_step` calls (short 8q ~1.35 s, long 8q
~10.85 s).  There is no snapshot/restore path in SYCL phase 1, so the profile
confirms that SYCL state reuse (a) and prompt-batch kernels (c), not fixed
per-request copies, are the main B50 levers.
