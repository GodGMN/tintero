# System One Architecture

This document describes the System One stack as merged: request flow,
engine paths, code ownership boundaries, and the validation chain. It does not
introduce new behavior; normative details live in the linked documents.

## 1. Request path

```
POST /v1/systemone
  │
  ├─ serve/server.py            auth, CORS/CSRF, /v1/systemone route, /v1/models entries
  ├─ serve/systemone/http.py    body limit + 5 s body-read timeout, JSON shape, admission,
  │                             generic engine_error boundary
  ▼
serve/systemone/api.py          handle_systemone: capability validation, limits,
  │                             plan → score → read, answers + x_tintero
  ├─ serve/systemone/registry.py   model_id → DecisionAdapter (ADAPTERS)
  ├─ serve/systemone/adapters/decider.py   Decider prompt planning, temperatures, readout
  ▼
serve/systemone/backend.py      DecisionBackend interface
  └─ serve/systemone/native_backend.py     NativeBackend over ScoreTransport
       └─ serve/systemone/server_transport.py   ServerScoreTransport /
                                                DecisionEngineManager (restart, drain, timeout)
            │  wire v2: serve/systemone/wire.py  (SCORE / SL / SDONE / SERR)
            ▼
decision engine process (`<exe> --serve ... --decision`)
  └─ src/systemone/score_session.{hpp,cpp}   handle_score_line / run_score
       ├─ HIP/CUDA: src/qwen4/protocol.cpp GpuScoreEngine + gpu_engine.{hpp,cu}
       └─ SYCL:     src/sycl/score_engine.{hpp,cpp} + src/sycl/main.cpp/weights.cpp
```

The HTTP route validates the request body and admission before touching the
adapter/backend, and maps unexpected backend failures to a generic
`engine_error` while logging details server-side (`API.md` §Configuration/§Errors;
`serve/systemone/http.py`). `serve/systemone/api.py` rejects unknown fields and
unsupported capabilities explicitly (`API.md` §Request). The frozen engine wire
v2 is `CONTRACT.md` §4 and its executable spec is `serve/systemone/wire.py`;
`SCORE` response lines (`SL`, `SDONE`, `SERR`) are routed per rid on the
decision engine, with a separate error mapping (`CONTRACT.md` §4/§6,
`SCORE.md` §2).

### Separation of generic core and Decider-specific code

The generic layers (`api.py`, `types.py`, `backend.py`, `wire.py`,
`limits.py`, `errors.py`, `transport.py`, `registry.py`, `http.py`) do not
implement Decider prompts, letters, temperatures or a model family;
`registry.py` only maps names (`decider-2b` / adapter `decider`) to adapter
modules/classes (`MODEL_ADAPTERS`, `ADAPTERS`). Decider-specific prompt
planning/tokenization/temperature/readout lives only in
`serve/systemone/adapters/decider.py` and is selected through
`registry.py:ADAPTERS` by the `"decision.adapter"` config name (`CONTRACT.md`
§1, `API.md` §Configuration, `DESIGN.md` §3). The native engine receives only
token ids, slot positions and candidate ids and returns raw FP32 logits; it
does not know question types or temperatures (`DESIGN.md` §3, `SCORE.md` §3).

## 2. Engine internals

### Shared ScoreSession and engine interface

`src/systemone/score_session.{hpp,cpp}` contains no GPU headers and defines the
small `ScoreEngine` interface (`reset`, `prefill`, `read_logits`, `save_state`,
`restore_state`). It parses/validates the v2 `SCORE` line, enforces limits,
drives the engine, gathers full-row FP32 candidate logits, and formats
`SL`/`SDONE`/`SERR` (`SCORE.md` §1–§3, `CONTRACT.md` §4–§5). Each row is an
independent causal sequence `prefix + suffix`; rows are evaluated one at a time;
no sampling/MTP/draft/LoRA/ablation/system-prefix is applied (`CONTRACT.md` §5,
`SCORE.md` §3).

### HIP/CUDA path (R9700): snapshot reuse and GEN isolation

`GpuScoreEngine` (`src/qwen4/protocol.cpp`) wraps `GpuModel`:

- Prefix prefill is done once (split only at requested prefix slots); slots
  inside the prefix are captured during that pass because causality makes them
  suffix-independent. `save_state()` snapshots recurrent/PLE window state via
  `GpuModel::save_window_state(pos)`; KV rows remain append-only in the active
  sequence. Each row restores the prefix window state and prefills its suffix
  segments to its slots (`SCORE.md` §3, §4).
- Logits always come from the full float32 output head (no top-20/head-proxy
  shortcut); `download_last_logits_row()` is the fallback if a chunk did not
  return the full row (`SCORE.md` §3).
- `capture_gen_state`/`restore_gen_state` save and restore any live GEN
  conversation's position, recurrent/PLE/draft buffers, KV rows, device prompt
  checkpoints, ablation flag and LoRA generation. SCORE never allocates a
  conversation slot, never parks/evicts conversations, and never reads or
  writes the prefix checkpoint store/archive; GEN tokens, checkpoints and
  reuse counts are unaffected (`SCORE.md` §4, `CONTRACT.md` §5.9–§5.10).
- `TINTERO_SCORE_NO_SNAPSHOT=1` is the benchmark-only switch to recompute from
  `reset()` instead of reusing the prefix snapshot (`SCORE.md` §3).

Decider 2B is a dense `qwen35` model: it has no hyper-connections, experts,
PLE or sparse attention; the native path keeps the `qwen35` recurrent/Gated
DeltaNet layers and attention layers (`DESIGN.md` §2.1–§2.2). The confirmed
R9700 profiling attribution identifies small-M `linear_tile_kernel<Q8>` as
the dominant fixed prefix/suffix cost, not reset/copies/host gaps
(`M06_PROFILING.md` §4; `FUTURE.md`). Profiling instrumentation is
`TINTERO_SCORE_PROFILE=1`, default-off, emitting stderr-only `SPROF` lines and
optional ROCTx ranges (`M06_PROFILING.md` §2,
`src/systemone/score_profile.hpp`).

### SYCL path (B50): dense qwen35 and recompute

`tintero-qwen4-sycl` supports dense `qwen35` (`src/sycl/`, `SCORE.md` §7).
`SyclScoreEngine` implements the same `ScoreEngine` interface but
`supports_snapshot()` is **false** in phase 1: each row calls `Model::reset()`
and recomputes the full `prefix + suffix` sequence, splitting at the requested
slot positions; prior tokens go through the normal SYCL prompt path and the
segment's last token uses the full float32 output head. `SDONE` reports
`prefill_ms=0` and `rows_ms` covers the per-row recomputation (`SCORE.md` §7).
The SYCL serve loop processes one command at a time, so SCORE runs exclusively
between commands and cannot disturb GEN state; there are no conversation
slots, prefix checkpoint store or prefix archive on this path (`SCORE.md` §7).
There is no silent CPU fallback: qwen35 layers with no Intel GPU path refuse to
start unless `--allow-host-layers` is explicitly given, and `--scalar-reference`
is only the explicit host reference for correctness checks (`SCORE.md` §7,
`../INTEL.md` System One SCORE section, `Q4KM.md` §1). L4 adds a `sycl_qwen35`
CTest wrapper running `tools/qwen35_sycl_parity.py` in narrow synthetic mode
(`cmake/sycl.cmake`).

### Serialization and admission

One decision engine processes one `SCORE` at a time (`CONTRACT.md` §5.7,
`SCORE.md` §2/§4). The server transport owns the whole-wait timeout, drain of
abandoned rids, and write serialization; the engine manager restarts a dead
engine on demand with a locked start deadline and backoff (`API.md`
§Configuration/§Errors, `SCORE.md` §2). The HTTP endpoint admits at most
`max_requests` (default 16) requests in flight/queued, after reading and
validating the body with a short timeout (`API.md` §Configuration/§Errors).
HTTP concurrency tables in `BENCHMARKS.md` show the resulting flat request
rate from 1 to 8 clients (`FUTURE.md` (e)).

## 3. Validation chain

Engine fidelity and quantization quality are kept strictly separate (`M04.md`;
`Q4KM.md` §4; `REFERENCES.md` §4):

1. **Pinned official oracles:** `decider-ai` PyTorch BF16 (`_system_one_items` +
   `slot_logits` + `assemble`) and GGUF `GGUFEngine` with `n_seq_max=1`, using
   the pinned Decider v12 config/tokenizer/model revisions and hashes
   (`REFERENCES.md` §1–§2). The pinned `decide_gguf.py` is only an optional
   Choice-only cross-check, not an equivalent oracle (`REFERENCES.md` §1,
   §A.1).
2. **Fixtures and provenance:** pinned cases-v1/options/teacher fixtures and
   gate profiles (`REFERENCES.md` §3); oracle records carry full provenance;
   native records carry fresh native provenance (`REFERENCES.md` §1,
   `SCORE.md` §6 tooling).
3. **`calibrated-v2` gate:** `tools/systemone/diff.py --gate --profile
   calibrated-v2` (canonical profile sha
   `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`,
   `REFERENCES.md` §4) enforces strict structure/identity/provenance,
   distributions and served answers bound to logits, and rejects bypass flags
   (`REFERENCES.md` §5, `test_diff.py`). Q8_0 HIP fidelity results vs the GGUF
   oracle are in `M04.md` §1 (e.g. cases-v1 667/677 agreement, centered p95
   0.157881, gate PASS; `M04.md` §1 table).
4. **Q4_K_M dequant-F32 oracle:** Q4_K_M is accepted against the pinned
   dequantized-F32 oracle (`tests/fixtures/systemone/dequant-oracles.json`) on
   both SYCL B50 and HIP R9700 under unchanged `calibrated-v2` (`Q4KM.md`
   Status/§4, `M04.md` §1, `REFERENCES.md` §4/§A.5). The dequantization path is
   verified against `gguf.quants.dequantize` (`max |Δ| = 0`; only sign-of-zero
   differences in the test's `q6_block` accumulator extraction, `Q4KM.md` §1);
   HIP Q4_K_M gate results are 677/677, 260/260 and 300/300 with gate PASS
   (`M04.md` §1).
5. **Quality cost reported separately:** Q4_K_M vs Q8_0 agreement is 89.1% /
   88.8% / 97.7% on cases-v1 / options / teacher300 (`Q4KM.md` §4,
   `M04.md` §2, `REFERENCES.md` §4/§A.5); passing the dequant gate proves
   arithmetic on Q4_K_M weights, not Q8_0-equivalent quality. **Q8_0 is the
   preferred configuration** (`Q4KM.md`, `M04.md`).
6. **Cross-engine and performance validation:** HIP vs SYCL discrepancies are
   report-only (`M04.md` §3); benchmarks are generated from recorded JSON by
   `tools/systemone/bench_compare.py` into `BENCHMARKS.md`; the R9700
   profiling attribution is in `M06_PROFILING.md` §4 (using
   `profile_hip_score.sh`, `score_profile_driver.py`, and
   `parse_hip_score_profile.py`), and SYCL/B50 instrumentation validation is
   in `M06_PROFILING.md` §6.

## 4. Documentation index

- [CONTRACT.md](CONTRACT.md) — frozen API-to-engine wire/engine contract v2.
- [SCORE.md](SCORE.md) — native `SCORE` command, engine interface, GEN
  isolation, numeric tolerance, HIP and SYCL backends.
- [API.md](API.md) — `POST /v1/systemone` configuration, request/response,
  `/v1/models`, errors and curl examples.
- [REFERENCES.md](REFERENCES.md) — pinned oracles/fixtures, accepted
  validation decisions and historical appendix.
- [Q4KM.md](Q4KM.md) — Q4_K_M dequantization diagnosis, accepted dequant-F32
  oracle and quality cost vs Q8_0.
- [M04.md](M04.md) — HIP R9700 acceptance gates, quality cost, cross-engine
  report and cold benchmarks.
- [BENCHMARKS.md](BENCHMARKS.md) — generated HIP R9700 vs SYCL B50 benchmark
  tables with source JSON hashes.
- [M06_PROFILING.md](M06_PROFILING.md) — `TINTERO_SCORE_PROFILE` static
  analysis, R9700 confirmed attribution and SYCL instrumentation validation.
- [FUTURE.md](FUTURE.md) — prioritized future opportunities (not implemented).
- [USER_GUIDE.md](USER_GUIDE.md) — user-facing setup, API usage, models,
  hardware, performance summary, limits and diagnostic knobs.
- [INTEGRATION.md](INTEGRATION.md) and [PR-PLAN.md](PR-PLAN.md) — integration
  conflict record and the stacked PR plan (links resolve once PR0 is merged).
