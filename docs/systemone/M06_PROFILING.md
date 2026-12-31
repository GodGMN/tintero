# SO-M06b: profiling the HIP SCORE fixed per-request cost

This document records the profiling instrumentation, the R9700 profiling
runbook and the confirmed R9700 fixed-cost attribution.  The R9700 profiling
window itself is run by `tools/systemone/profile_hip_score.sh`; it never
starts, stops or restarts systemd units and refuses to run while the R9700 is
occupied.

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
| `reset` (once per request) | `GpuScoreEngine::reset` → `Impl::reset` | Clears caches/host flags, launches zeroing kernels; calls `shrink_kv_to_floor()`. Confirmed R9700: 0.23–0.27 ms; the extra reset in `finish_gen_state` is not the fixed cost. |
| prefix prefill chunk(s) | `GpuScoreEngine::prefill` → `GpuModel::prefill_chunk` → `run_window` → `run_chunk` | For the 2B decider the prefill chunk is 1024 (`prefill_defaults`; `split_prompt_gemm` is off because `split_compatible` requires the 40-layer/2048-wide/256-expert shape), so ~65-token and ~1024-token prefixes each run one `run_chunk` with `logits=false`. **Confirmed:** cost is 24 dense/recurrent layers; M=65 takes the small-M `linear_tile_kernel<Q8>` (76.2 ms, 95% of kernel time) while M~1024 takes `q8_to_fp16` + rocBLAS GEMM (57–71 ms total). No PLE is present. See §1.5 and §4. |
|  - `enter_prefill_mode(M, M)` | `gpu_engine.cu` | `wait_adapt_pending()`, computes `retain_short` (requires MTP and `M<=64`), `stash_decode_scratch` only when an expert-cache pool is active, and `alloc_activation_scratch(M)`. Scratch only grows when M exceeds `alloc_scratch_M`; growing calls `destroy_graphs()` if `M != alloc_scratch_M && stashed_decode_M == 0`. Steady state per request should be a no-op, but the first request of each prefix-length change pays allocation + graph destruction (a candidate initialization cost, not a per-request steady cost). |
|  - `ensure_kv_capacity(pos+M)` | `gpu_engine.cu` | No-op while the elastic KV mapping already covers the context (the M04 log showed 4096/32768 mapped for `--max-context 4096`). If mapping grows, VMM remap + expert-pool shrink can sync. Expected 0 steady state. |
|  - uploads / embed | `run_chunk` | Two H2D `cudaMemcpyAsync` per chunk (`d_pos` 4 B, `d_tokens` M×4 B) and an embedding broadcast kernel; expected small fixed API overhead plus M-dependent kernel. |
|  - per-layer work | `run_chunk` | 24 layers × (PLE where present, mixer, recurrent/attention, combine, FFN/MoE, combine). Launch count is high; M=65 vs M=1024 changes GEMM/tile/recurrent kernel selection (e.g. WY/fused paths have M thresholds around 32/64/128). |
|  - PLE gather | `run_ple` → `gather_ple` → `gather_ple_indices` | **Not applicable to Decider-2b-v12** (no `ple.layers`/`per_layer_token_embd` keys, no PLE kernels/copies).  For PLE models, the host path copies indices D2H, calls `cudaStreamSynchronize("sync ple indices")` per chunk and uploads embeddings H2D; the confirmed R9700 window shows this is not the fixed cost here. |
|  - no logits on prefix | `run_chunk` | `logits=false`, so no head GEMM or logits D2H here. The stream is still asynchronous when `prefill_chunk` returns; the actual device work is drained by `save_window_state`. |
|  - graph capture/replay | `gpu_engine.cu` decode/verify graphs | **Not used by SCORE prefill**: `run_chunk` for M>16 (prefix 65/1024 and suffix 36) takes the prefill path, and `step_decode` graph replay is only for M==1; `destroy_graphs()` is only reachable on a scratch-size change (`alloc_activation_scratch`), LoRA switch, or an expert-cache `enter_decode_mode` release. On this dense model `cache.total_rows == 0`, so graph capture/replay is expected to contribute nothing per request; verify in the rocprof trace (hip graph launch records) and SPROF. |
|  - device syncs | `gpu_engine.cu` | No `hipDeviceSynchronize` on the steady per-request path; the explicit syncs are `cudaStreamSynchronize` under the HIP compat shim: `sync ple indices` (per PLE chunk, host PLE path), `sync logits` (per logits read), `finish saving prefix window` (once per request), `finish restoring prefix window` (once per row), and `sync win_offs` if `enter_decode_mode` flushes recorded window offsets. |
| `save_state` | `GpuScoreEngine::save_state` → `GpuModel::save_window_state` | Allocates a host `std::vector<uint8_t>` of `prefix_state_bytes()` (this value-initializes the whole buffer to zero on the CPU), then issues one `cudaMemcpyAsync(D2H)` per buffer in `prefix_buffers()`: `d_ple_prev`, optional MTP residual, and per-layer `d_ple_hist`, `d_conv_state`, `d_ssm_state`, `d_pool_sum`, `d_recent_kv` — on the order of ~100+ small copies plus the large recurrent matrices (tens of MiB total; exact `bytes` is emitted by SPROF). Then `cudaStreamSynchronize("finish saving prefix window")`, which waits for the whole prefix GPU pipeline plus the copies. **Confirmed R9700:** 36 copies = 19.69 MB, copy time ~0.89 ms, save phase 2.2 ms total (host gap ~1.3 ms); it also drains the prefix GPU pipeline and is included in SDONE `prefill_ms`.  Not the fixed cost. |

### 1.3 Snapshot-on per-row `rows_ms`

| phase (per row) | code path | hypothesis / expected cost |
| --- | --- | --- |
| `restore_state` | `GpuScoreEngine::restore_state` → `GpuModel::restore_window_state` | Re-issues 36 `cudaMemcpyAsync(H2D)` of the recurrent window state from `saved_` (19.69 MB, KV stays in the active sequence), then `cudaStreamSynchronize("finish restoring prefix window")`, then `resume_prefix` (host flags only). **Confirmed R9700:** 1.4 ms per row (0.9 ms copy time); disproved as the main part of the ~22 ms/row cost. |
| suffix prefill chunk (~36 tokens) | `GpuScoreEngine::prefill` → `prefill_chunk(count=36, logits=true)` → `run_chunk` | Same 24-layer path at M=36; `enter_prefill_mode(36, 36)` runs because 36 > `kMaxVerifyTokens` (16) and does not grow scratch once `alloc_scratch_M >= 36`; includes H2D `d_pos`/`d_tokens`, embed, layers, and `enter_decode_mode()` at the end because `GpuScoreEngine` passes `following=0`. **Confirmed R9700:** ~18–19 ms kernels per row, of which `linear_tile_kernel<Q8>` is 13.2–13.7 ms; the small-M kernel is the per-row cost. |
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
tokens; per-row `rows_ms` is ~22 ms in both.  These were the pre-profiling
hypotheses, now resolved by the confirmed R9700 window (§4):

1. **PLE uploads** — **disproved for Decider**: the model has no
   `per_layer_token_embd` / `ple.layers` keys and the trace has no PLE
   kernels or prefix copies; the 275 model-load H2D copies are all before
   `score_request`.  (Keep the PLE host gather in mind only for PLE models;
   measured H2D restore copies are the recurrent state, not PLE rows.)
2. **Shape-dependent kernel path at M=65 vs M=1024** — **confirmed**:
   small M (<= 128) takes `linear_tile_kernel<Q8>` (76.2 ms for 65 tokens,
   186 calls, 95% of prefix kernel time, 2.99% of memory roofline); M > 128
   takes `q8_to_fp16` + rocBLAS FP16 GEMM and is cheaper per pass (57–71 ms
   for ~1024 tokens).  The same `linear_tile` kernel dominates the 36-token
   suffix rows (13.2–13.7 ms/row).
3. **Clock/power warm-up** — minor; steady timed requests show the same
   kernel mix, and the ~195 ms host stall in the first window was a first
   `hipLaunchKernel` warm-up artifact, not steady state.
4. **Reset / save / restore / host overhead** — **disproved as the main
   cause**: reset is 0.25 ms; save/restore phases are 2.2 + 1.4 ms with
   ~0.9 ms of copies each way; prefix copies are zero.  They do not explain
   the ~76 ms kernel cost (though save/restore adds ~12 ms across 8q rows).

The profiling script separates reset, prefix prefill chunk (with its
host/sync split), save, restore, suffix prefill, logits download, backend
subphases and explicit sync points via `TINTERO_SCORE_PROFILE=1`, and the
rocprofv3 trace attributes the same requests to kernels, copies, sync API
calls and host gaps.

## 2. Instrumentation (`TINTERO_SCORE_PROFILE=1`)

- Enabled only when `TINTERO_SCORE_PROFILE` is exactly `1`; unset, empty,
  `0` or any other value disables profiling.  Cached once per process.
- Default off: no device syncs, no timers, no stderr output; stdout wire
  responses and INFO/READY lines are unchanged.  The CTest
  `systemone_score_session_profile_test` checks that the
  `systemone_score_session_test` binary prints identical stdout with the knob
  unset vs `=1` and has empty stderr when unset.
- Instrumentation is process-global: when enabled, the instrumented GPU paths
  also add extra syncs and emit `SPROF` lines for `GEN` work with `req=0`.
  Never set `TINTERO_SCORE_PROFILE` in production.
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
  - ROCTx ranges (`score_request`, phase names) are guarded by
    `TINTERO_HAVE_ROCTX` and require an explicit
    `-DTINTERO_ENABLE_ROCTX=ON` CMake build option (default `OFF`, so the
    default production binary adds no `libroctx64` dependency); CMake then
    uses `roctracer/roctx.h` and `libroctx64` when available.  The profile
    script adds `--marker-trace`.

## 3. R9700 profiling window

Run on an exclusive R9700 (no service solo; the script refuses if occupied and
never touches systemd):

```bash
tools/systemone/profile_hip_score.sh
```

Required environment variables: `M06_PROFILE_OUT`, `M06_MODEL`,
`M06_MODEL_DIR`, and a HIP device selection via `TINTERO_HIP_DEVICE` or
`ROCR_VISIBLE_DEVICES` (the script refuses rather than guessing). Optional:
`M06_HIP_ENGINE` (default `build-hip/tintero`), `M06_PY` (default `python3`),
`ROCPROF_BIN`, `M06_REPEATS` (default 3), `M06_WARMUP` (default 1).

The script:

1. takes `flock /tmp/tintero-r9700.lock` non-blocking and refuses if held;
2. refuses if the R9700 is occupied (`rocm-smi --showpids` / KFD via
   `m04_run.check_r9700_idle`);
3. runs Q8_0 only, `short_state_1q`, `short_state_8q`, `long_state_1q`,
   `long_state_8q`, snapshot on and off, with distinct teacher states
   (`score_profile_driver.py` uses `TeacherStateBuilder`, warm-up 1 + 3 timed
   per scenario):
   - `TINTERO_SCORE_PROFILE=1` driver run (interactive stdin/stdout pipe);
   - `rocprofv3 --kernel-trace --hip-trace --memory-copy-trace --marker-trace
     --stats --output-format csv rocpd ...` driven by the same interactive
     `--mode trace` pipe (do **not** redirect a request file: see §4);
4. parses with `tools/systemone/parse_hip_score_profile.py` into
   `profile.json` and `profile.md`, attributing time to kernels, copies
   (H2D/D2H/D2D + bytes/stream from the rocpd SQLite DB), sync API calls,
   host gaps (`wall - device union`), marker phases and the SPROF phase
   breakdown.

Expected duration: ~2–4 minutes on an exclusive R9700 (four engine loads,
~9 s of SCORE work per mode and the 16-request traces; the partial first
window took ~1 minute, and the fixed rerun at `8bf137da` (PR8 cherry-pick
`afd5a9fc`, instrumentation/tools byte-identical) completed in ~2 minutes; no
30 s idle/energy phase).  Results are in §4.

## 4. R9700 results (confirmed attribution; rerun at 8bf137da ≡ afd5a9fc)

The second R9700 window ran `profile_hip_score.sh` at upstream `8bf137da`
(00:57–00:59; production restored afterwards); in this PR that commit is the
cherry-picked `afd5a9fc`, whose instrumentation/tools files are byte-identical
to `8bf137da`.  Outputs:
`<m06-hip-profile-rerun>/`; log
`../m06-hip-profile-rerun.log`; `profile.json` sha256
`0463526a5b27a21c7fa5ef014251baeafaf7ae77cec35ea4de3a91049947b992`,
`profile.md` sha256 `1d7f2474475617f25c602482215f961b10d5d1fd74f9c7aa6e8c850db999d47a`.
All 16 requests per mode matched and parsed (`window_source=roctx_markers`).

### 4.1 Confirmed snapshot-on attribution (medians of timed requests)

| phase | short_1q ms | short_8q ms | long_1q ms | long_8q ms |
| --- | ---: | ---: | ---: | ---: |
| prefix prefill total | 83.84 | 83.45 | 71.34 | 57.34 |
| prefix prefill kernels | 80.30 | 79.48 | 66.02 | 54.66 |
| prefix prefill copies | 0.00 (0 B) | 0.00 (0 B) | 0.00 (0 B) | 0.00 (0 B) |
| prefix prefill host gap | 3.54 | 3.64 | 5.32 | 2.67 |
| suffix prefill total | 20.65 | 21.15 | 21.78 | 21.93 |
| suffix prefill kernels | 17.67 | 18.21 | 18.85 | 18.95 |
| save_state total / copy | 2.24 / 0.89 | 2.24 / 0.90 | 2.20 / 0.89 | 2.30 / 0.90 |
| restore_state total / copy (per row) | 1.38 / 0.88 | 1.53 / 0.89 | 1.41 / 0.90 | 1.51 / 0.88 |
| reset total | 0.23 | 0.25 | 0.26 | 0.27 |

Kernel breakdown (snapshot-on, medians):

- **Short prefix (65 tokens), 83.8 ms / 80.3 ms kernels**:
  `linear_tile_kernel<Q8>` **76.20 ms (95% of kernel time, 186 calls)**,
  `linear_sum_kernel` 2.01 ms, other recurrent/attention/norm kernels
  <1.5 ms total; 0 copies; host gap 3.5 ms.  Cost is device-bound in the
  small-M linear path.
- **Long prefix (~1024 tokens), 57–71 ms**:
  rocBLAS FP16 GEMMs `Cijk_*` (MT64x64x64 16.11–16.51 ms + MT128x128x32
  8.09–9.08 ms), `q8_to_fp16` 3.81–3.91 ms, `recurrent_conv_silu`
  7.01–7.19 ms, `attn_flash_rdna4` 4.41–5.19 ms; `linear_tile_kernel<Q8>`
  is in the top-8 kernels of only 2 timed long-prefix requests (8.87–9.05 ms),
  plus
  `float_to_half`, `swiglu`, WY scan and recurrent kernels.
- **Per-row suffix (36 tokens), ~18–19 ms kernels**:
  `linear_tile_kernel<Q8>` **13.2–13.7 ms** (186 calls per row),
  `linear_sum_kernel` ~2.0 ms, `gemv_quant_kernel<Q8>` 0.86 ms (tied output
  head), attention/recurrent/wy < 1 ms each.
- **Save/restore**: 36 D2H copies = 19.69 MB (18×98,304 B + 18×1,048,576 B)
  on stream 1, ~0.89 ms copy time; save phase 2.2 ms, restore phase 1.4 ms;
  per-row restore for 8q = 12.0–12.4 ms total.
- **Reset**: 0.23–0.27 ms.

Snapshot-off (`profile.md`, `rocprof-off`): the same small-M kernels are
repeated per row (e.g. short_1q row prefill 89.67 ms, kernels 85.84 ms;
long_1q row prefill 140.42 ms, kernels 133.46 ms; long_8q 603.92 ms).  The
absence of save/restore is why 1q recompute is slightly faster, while 8q
snapshot-on avoids repeating the prefix (`linear_tile` / GEMM) per row.

### 4.2 Conclusion: the fixed cost is the small-M `linear_tile` path

The ~80 ms "fixed" prefix cost is **not** host overhead, copies or reset:

- reset is 0.25 ms; save/restore phases are 2.2 ms + 1.4 ms, with only ~0.9 ms
  of actual copies each way (prefix has zero copies; host gap is 2.7–5.3 ms);
- it is device compute in `linear_tile_kernel<Q8>` for **M <= 128**
  (`launch_linear` threshold `2*kTileTokens = 128`): **76.2 ms for 65 tokens**
  (95% of the 80.3 ms kernel total), and the same kernel dominates the
  36-token suffix rows at **13.2–13.7 ms/row** (186 calls per pass = 18
  recurrent layers × 8 Q8 matrices + 6 attention layers × 7 Q8 matrices);
- the large-M path (M > 128) dequantizes Q8 to FP16 (`q8_to_fp16`) and calls
  rocBLAS FP16 GEMM (`Cijk_*`), which is cheaper **per pass** despite ~15×
  more tokens: long prefix is 57–71 ms vs 83.8 ms for 65 tokens;
- at M=65 `linear_tile` splits 65 tokens into `ceil(65/64)=2` token tiles
  (one full 64-token tile and a 1-token tile) plus split-k `linear_sum`
  reductions, while at M=1024 the large-M GEMM path is used.

Consequences for earlier hypotheses:

- **PLE row uploads**: disproved for this model — Decider-2b-v12 has no PLE
  tensors/keys and no PLE kernels; the 275 H2D copies / 79.3 ms seen in the
  first window were all before `score_request` (model load/weight upload,
  2.02 GB); request H2D copies are only the 36 restore buffers (19.69 MB,
  stream 1).  Fixed by replacing the file-stdin race with the interactive
  `--mode trace` driver and adding rocpd copy sizes/streams to the parser.
- **Redundant reset as main cause**: disproved — reset is 0.25 ms; the extra
  reset in `finish_gen_state` is <1% of the cost.
- **Save/restore copy cost**: disproved as main cause — 2.2 + 1.4 ms phases
  (0.9 ms copies each); meaningful for 8q rows (12 ms total) but tiny next to
  ~169 ms of suffix kernels.
- **Host launch gap**: not the fixed cost — the 200 ms host gap in the first
  warm-up trace was a first-`hipLaunchKernel` warm-up artifact; steady runs
  show 2.7–5.3 ms host gap.  Sync API time (~80 ms) is the host waiting for
  the queued device kernels, not extra work.

### 4.3 Roofline estimate

Weight bytes for Decider-2b-v12 Q8_0 (GGUF tensor table, excluding metadata):
total tensors = **2,001,050,880 B = 2.0011 GB (1.864 GiB)**, matching the
engine's "1.86 GiB on GPU".  Of this:

- `token_embd.weight` = 540,344,320 B (0.5403 GB, 248,320×2,048 Q8_0;
  tied output head) — used for embedding gather and, for suffix logits, the
  `gemv_quant_kernel<Q8>` output head (0.86 ms measured);
- **dense block Q8 matrices** = **1,458,511,872 B = 1.4585 GB (1.358 GiB)**
  — exactly the 186 matrices read by `linear_tile_kernel<Q8>` per pass:
  `ffn_down`/`ffn_gate`/`ffn_up` 3×320,864,256 B; `attn_qkv` 240,648,192 B;
  `attn_gate` + `ssm_out` 2×80,216,064 B; `attn_q` 53,477,376 B;
  `attn_output` 26,738,688 B; `attn_k` + `attn_v` 2×6,684,672 B;
  `ssm_alpha` + `ssm_beta` 2×626,688 B (sum = 1,458,511,872 B).

R9700 memory bandwidth: **640 GB/s** (32 GB GDDR6, 256-bit, 20 Gbps pins;
`pp_dpm_mclk` max 1258 MHz, 16:1 GDDR6 data-rate relation).  The memory-bound
roofline floor for one dense-block pass is:

`1.458511872 GB / 640 GB/s = 0.0022789 s = 2.28 ms`
(if counting the tied 0.5403 GB embedding/output head too: 2.0011/640 =
3.13 ms; `linear_tile` does not read it).

Efficiency of `linear_tile_kernel<Q8>` (weight bandwidth = dense block bytes /
measured kernel time):

- **M = 65** (short prefix): `1.458511872 GB / 0.0762 s = 19.14 GB/s`
  = **2.99% of 640 GB/s**; **33.4× above the 2.28 ms roofline**.
- **M = 36** (suffix row, 13.2–13.7 ms, midpoint 13.5 ms):
  `1.458511872 GB / 0.0135 s = 108.04 GB/s` = **16.88% of 640 GB/s**
  (range 106.5–110.5 GB/s, 16.6–17.3%); **5.9× above roofline**.
- Sanity check: the tied output head `gemv` reads 0.5403 GB in 0.86 ms =
  `628 GB/s` = **98.2% of 640 GB/s**, so the bandwidth figure is right and
  small-M `linear_tile` is far from memory-bound.

### 4.4 Partial first window (warm-up only; kept as history)

The first R9700 window at `e8d5ec77` (00:30–00:31) had a rocprof stdin bug:
only request 1 (warm-up `short_state_1q`, 68 tokens) was traced in each mode,
and the old rocprof loop did not set `TINTERO_SCORE_NO_SNAPSHOT=1` so both
traces were snapshot-on.  Its SPROF phase did complete all 16 requests per
mode: snapshot-on median prefix prefill was 82.61 ms (short 1q), 82.00 ms
(short 8q), 69.33 ms (long 1q), 56.44 ms (long 8q); save 2.4–2.8 ms,
restore 1.5 ms (1q) / 12.1–12.4 ms (8q); `logits_download` in snapshot-off
absorbed the queued recompute (e.g. 88.54 ms of the 89.30 ms short-1q row),
which is why the first window could not attribute the recompute path from
host timings alone.  The single warm-up trace showed the same prefix kernel
mix: `linear_tile_kernel<Q8>` 78.62 ms of 82.90 ms kernels (186 calls), zero
prefix copies, and a first-launch host gap of 195 ms (warm-up artifact).

## 5. iGPU (gfx1036) end-to-end rocprof validation (never R9700)

All validation used `ROCR_VISIBLE_DEVICES=1` (Ryzen 9900X iGPU, gfx1036;
engine built for gfx1036 only in `build-hip-igpu/tintero`), Decider Q8_0 with
`--max-context 2048`, `TINTERO_QWEN4_MTP=0`, `TINTERO_SCORE_PROFILE=1`,
warm-up 1 + 3 timed distinct teacher states per scenario; outputs in
`<m06-hip-profile-igpu>/` (`profile.md` /
`profile.json`).  Every kernel in every trace is `Agent 2` (gfx1036); the
R9700 agent has no runtime visibility.

### 5.1 Pipeline fix and validation

- `score_profile_driver.py --mode trace` now spawns rocprofv3 with
  `stdin=PIPE/stdout=PIPE`, sends one SCORE line at a time and waits for its
  `SDONE` before sending the next; it sets `TINTERO_SCORE_NO_SNAPSHOT=0/1`
  from `--snapshot` and stops only after `QUIT` while responses are complete.
  The old file-redirect path is gone.
- rocprofv3 is invoked with the required flags plus `--output-format csv rocpd`
  and `--marker-trace`; rocprofv3 1.3.5's memory-copy CSV omits copy size, but
  the rocpd SQLite DB carries `size` and `stream_id`.  The parser reads the
  rocpd DB for copy bytes/streams, fixes direction parsing, and attributes
  kernels, copies, sync API time and host gaps per marker phase and per
  request.
- Validation runs: snapshot-off (8/8 requests matched), snapshot-on (8/8) for
  `short_state_1q`/`long_state_1q`, plus snapshot-on `short_state_8q` (4/4);
  all `score_request` markers and all requests are parsed.  Marker windows are
  used for attribution (`window_source=roctx_markers`).

### 5.2 Per-phase device attribution and copy sizes

iGPU medians (ms per timed request):

| mode / scenario | phase | marker total | kernels | copies | sync API | host gap |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| on / short_1q | prefill_prefix_chunk | 5929.56 | 5926.84 | 0.00 (0 B) | 5925.15 | 2.74 |
| on / short_1q | prefill_suffix_chunk | 2714.00 | 2710.97 | 0.05 (0.95 MB) | 0.03 | 2.97 |
| on / short_1q | save_state | 2.12 | 0.00 | 1.03 (19.69 MB) | 0.02 | 1.09 |
| on / short_1q | restore_state | 1.28 | 0.00 | 0.99 (19.69 MB) | 0.01 | 0.29 |
| on / long_1q | prefill_prefix_chunk | 5178.92 | 5171.66 | 0.00 (0 B) | 5169.49 | 7.08 |
| off / short_1q | prefill_row_chunk | 8368.11 | 8365.19 | 0.05 (0.95 MB) | 0.03 | 2.94 |

Copy groups (rocpd, timed requests): save_state = 36 D2H copies
(18×98,304 B + 18×1,048,576 B = 20,643,840 B = 19.69 MB) on stream 1;
restore_state = 36 H2D copies of the same sizes (19.69 MB, stream 1);
suffix prefill = 1 D2H logits copy of 993,280 B (0.95 MB, stream 1) per row;
snapshot-off = 1 D2H logits copy 0.95 MB per row; prefix prefill = **0 copies**
in all snapshot-on requests.  In `short_state_8q`, each of the 8 rows repeats
the 36-copy restore and the 1-copy logits download on stream 1
(8×19.69 MB H2D restoration + 8×0.95 MB D2H logits, plus one 19.69 MB D2H save
and per-batch D2H logits).

### 5.3 Short vs long prefix kernels on iGPU

- short_state_1q prefix (5929.56 ms): `linear_tile_kernel<Q8>` 5808.91 ms
  (98% of prefix kernels) + `linear_sum_kernel` 65.41 ms + recurrent/attention
  ~33 ms; 186 `linear_tile_kernel` calls.
- long_state_1q prefix (5178.92 ms): hipBLAS/rocBLAS `Cijk_*` FP16 GEMM
  kernels 3241 ms (three tiling variants), `linear_tile_kernel<Q8>` 416.46 ms,
  attention 391.20 ms, recurrent ~400 ms, `dequant_to_f16` 182 ms, etc.
  Long 1q prefix does ~15× more tokens in ~13% less time than short 65-token
  prefix because it takes the large-M GEMM path while short takes the tiled
  small-M path with 2 token tiles (65 = 64 + 1).

## 6. Instrumentation validation on SYCL/B50

`build-sycl/tintero-qwen4-sycl` was built from the branch and validated with the
CPU `systemone_score_session_test` (stdout identical with/without profiling,
stderr empty when unset), an old-vs-new SYCL binary default-output check
(bit-identical stdout and INFO/READY), and a B50 profile run under
`/tmp/tintero-b50.lock` with `TINTERO_SCORE_PROFILE=1` (Q8_0, teacher states,
warm-up 1 + 2 timed, short/long × 1q/8q; output in
`<m06-sycl-profile>/report.md`).

SYCL does **not** show the HIP short-prefix fixed-cost anomaly: per-row time
scales with prefix tokens (short 1q ~155 ms vs long 1q ~1.38 s).  The fixed
part inside a SYCL row is reset (~0.05–0.1 ms) plus the final one-token
`Model::step` (~13 ms short, ~16 ms long), which includes the full output
head; everything else is prompt batches (`prefill_batch`).  For 8q the row
work scales ~8× with 8× `logits_step` calls (short 8q ~1.35 s, long 8q
~10.85 s).  There is no snapshot/restore path in SYCL phase 1, so the profile
confirms that SYCL state reuse (a) and prompt-batch kernels (c), not fixed
per-request copies, are the main B50 levers.
