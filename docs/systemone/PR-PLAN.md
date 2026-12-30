# System One PR series plan

System One is published upstream as a 13-PR series against `main` on
GodGMN/tintero. This document records the series, its dependency DAG, the
current upstream status of each PR, and the publication policy. It is part of
PR0 (documentation only).

## Summary

| PR | Upstream | Status | Depends on | Risk to default behaviour |
| --- | --- | --- | --- | --- |
| PR0 | — | Pending | — | None (docs only) |
| PR1a | [#343](https://github.com/GodGMN/tintero/pull/343) | Merged | — | None (new package/docs) |
| PR1b | [#346](https://github.com/GodGMN/tintero/pull/346) | Merged | PR1a | None (new adapter/tests) |
| PR2 | [#351](https://github.com/GodGMN/tintero/pull/351) | Open | PR1b | Low, opt-in `--decision` |
| PR3 | [#352](https://github.com/GodGMN/tintero/pull/352) | Draft | PR1a, PR1b, PR2 | Low, gated by `decision` config block |
| PR4 | [#349](https://github.com/GodGMN/tintero/pull/349) | Merged | — | Medium, SYCL-only dense qwen35 |
| PR5 | [#353](https://github.com/GodGMN/tintero/pull/353) | Draft | PR2, PR4 | Low, opt-in `--decision` |
| PR6a | [#347](https://github.com/GodGMN/tintero/pull/347) | Merged | — | None (tools/fixtures/docs) |
| PR6b | [#348](https://github.com/GodGMN/tintero/pull/348) | Open | PR6a | None (tools/fixtures) |
| PR6c | [#350](https://github.com/GodGMN/tintero/pull/350) | Draft | PR6b | None (tools/docs) |
| PR7 | — | Pending | PR3, PR5, PR6c | None (tooling/docs/test) |
| PR8 | — | Pending | PR7 | None by default (env-gated instrumentation/tools/docs) |
| PR9 | — | Pending | PR8 | None (docs only) |

Dependency DAG:

```
PR0 (docs, independent)

PR1a -> PR1b -> PR2 -> PR3 ----+
                 |              |
PR4 -------------+-> PR5 -------+-> PR7 -> PR8 -> PR9
PR6a -> PR6b -> PR6c ----------+
```

PR0 carries `INTEGRATION.md` and this `PR-PLAN.md` only. PR9 is a separate docs
PR on top of PR8 so the user guide and architecture overview depend on, and
only describe, the merged PR8 benchmark/profiling docs and code.

## PR details

### PR0 — integration record and PR plan (docs only)

- Upstream: not opened yet (pending).
- Branch: `feat/systemone-pr0-docs`.
- Depends on: none.
- Purpose: conflict-resolution record and the series plan.
- Files: `docs/systemone/INTEGRATION.md`, `docs/systemone/PR-PLAN.md`.
- Risk to default behaviour: none; documentation only.

### PR1a — contract, wire and Python core

- Upstream: [#343](https://github.com/GodGMN/tintero/pull/343) — merged.
- Branch: `feat/systemone-pr1a-contract-core`.
- Depends on: none.
- Purpose: generic contract/wire v2 codec, `ScoreTransport` protocol, types,
  limits, backend interface, `FakeBackend`, framework-free API orchestration,
  registry (generic `TINTERO_SYSTEMONE_MODEL_DIR` only), error vocabulary and
  contract/design docs. The Decider 2B adapter is in PR1b.
- Files: `docs/systemone/CONTRACT.md`, `docs/systemone/DESIGN.md`;
  `serve/systemone/{__init__,adapter,api,backend,errors,fake_backend,limits,registry,tokens,transport,types,wire}.py`;
  `serve/test_systemone_{common,limits,wire}.py`.
- Risk to default behaviour: none; new pure-Python package and docs.

### PR1b — Decider 2B adapter and adapter-dependent core tests

- Upstream: [#346](https://github.com/GodGMN/tintero/pull/346) — merged.
- Branch: `feat/systemone-pr1b-decider-adapter`.
- Depends on: PR1a.
- Purpose: `DeciderAdapter` (prompt planning, temperature/readout, identity)
  plus adapter-dependent core tests. `DECIDER_MODEL` environment fallback
  lives in the adapter, not the generic registry.
- Files: `serve/systemone/adapters/{__init__,decider}.py`;
  `serve/test_systemone_{fake_backend,limits,prompt_equality,readout,validation}.py`.
- Risk to default behaviour: none; new adapter and tests only.

### PR2 — native SCORE behind `--decision` (CUDA/HIP)

- Upstream: [#351](https://github.com/GodGMN/tintero/pull/351) — open.
- Branch: `feat/systemone-pr2-native-score`.
- Depends on: PR1b.
- Purpose: backend-independent `ScoreSession`, `GpuScoreEngine` /
  `CpuScoreEngine`, `--decision` flag and SCORE v2 handling, GEN-isolation
  save/restore, `TINTERO_SCORE_NO_SNAPSHOT`, native backend client/tests,
  CMake test target, `SCORE.md` and `score_check.py`. In batched serve, a due
  SCORE is not overtaken by new GENs and #344's EOF drain behaviour is kept.
- Files: `CMakeLists.txt`, `docs/systemone/SCORE.md`;
  `serve/systemone/native_backend.py`,
  `serve/test_systemone_native_{backend,batch,engine,isolation}.py`;
  `src/systemone/score_session.{cpp,hpp}`,
  `src/qwen4/{protocol.cpp,protocol.hpp,gpu_engine.cu,gpu_engine.hpp}`,
  `src/ik2/ik2_main.cu`, `tests/systemone_score_session_test.cpp`,
  `tools/systemone/score_check.py`.
- Risk to default behaviour: low/opt-in. Without `--decision`, INFO/READY/GEN
  are unchanged and a SCORE line gets one `SERR <rid> decision_disabled`
  reply. `--decision` is rejected on architectures other than native
  `qwen4exp`/`qwen35` and with a startup `--lora` adapter.

### PR3 — `POST /v1/systemone` endpoint and server integration

- Upstream: [#352](https://github.com/GodGMN/tintero/pull/352) — draft;
  depends on #351.
- Branch: `feat/systemone-pr3-endpoint`.
- Depends on: PR1a, PR1b, PR2.
- Purpose: additive `POST /v1/systemone` route and optional `decision` config
  block starting a separate resident `--decision` engine;
  `ServerScoreTransport` and `DecisionEngineManager`; `/v1/models` entries;
  startup timeout, abort/recheck/cleanup and shutdown; HTTP layer with
  timeout-bounded body read/validation before admission and generic
  `engine_error` client responses; API docs and tests. Memory Manager (#340),
  worker-domain and auth paths are preserved.
- Files: `docs/API.md`, `docs/systemone/API.md`, `serve/server.py`,
  `serve/systemone/{http,server_transport}.py`,
  `serve/test_systemone_http.py`,
  `serve/test_systemone_http_fake_engine.py`.
- Risk to default behaviour: low. Everything is gated by a `decision` config
  block; without it existing endpoints are unchanged and `/v1/systemone`
  answers `503 model_not_loaded`.

### PR4 — SYCL dense qwen35

- Upstream: [#349](https://github.com/GodGMN/tintero/pull/349) — merged.
- Branch: `feat/systemone-pr4-sycl-dense`.
- Depends on: none.
- Purpose: dense qwen35 support in the SYCL engine, independent of System One:
  host-layer classification/refusal, weights/attention/recurrent/dense FFN,
  `--allow-host-layers`, parity tool and `sycl_qwen35` ctest wrapper.
- Files: `cmake/sycl.cmake`, `docs/INTEL.md`;
  `src/qwen4/{attention.cpp,model.cpp,model.hpp,moe.cpp,recurrent.cpp,weights.hpp}`;
  `src/sycl/{main.cpp,prompt_parallel.hpp,recurrent.hpp,weights.cpp}`;
  `tools/qwen35_sycl_parity.py`.
- Risk to default behaviour: medium, SYCL-only dense qwen35; qwen4exp paths
  are preserved.

### PR5 — SCORE on SYCL / Intel Arc

- Upstream: [#353](https://github.com/GodGMN/tintero/pull/353) — draft;
  depends on #351. PR4 (#349) is already merged.
- Branch: `feat/systemone-pr5-sycl-score`.
- Depends on: PR2, PR4.
- Purpose: SYCL `SyclScoreEngine` using the shared `ScoreSession`; `--decision`
  handling and INFO/READY score limits in the SYCL engine; cmake wiring, GEN
  baseline tool/fixture, smoke test and INTEL docs.
- Files: `cmake/sycl.cmake`, `docs/INTEL.md`,
  `src/sycl/{main.cpp,score_engine.cpp,score_engine.hpp}`,
  `tests/fixtures/sycl-gen-baseline-9f99c9a8.json`,
  `tests/sycl_score_smoke.py`, `tools/systemone/sycl_gen_baseline.py`.
- Risk to default behaviour: low/opt-in; without `--decision`, SYCL
  INFO/READY/GEN are unchanged.

### PR6a — acceptance gate and cases-v1 fixtures

- Upstream: [#347](https://github.com/GodGMN/tintero/pull/347) — merged.
- Branch: `feat/systemone-pr6a-gate`.
- Depends on: none.
- Purpose: strict acceptance gate, pinned profiles/self-tests, cases-v1
  fixtures/subset, dequant mapping pin, fixture generator and trimmed
  reference notes. JSONL fixtures are marked generated in `.gitattributes`.
- Files: `.gitattributes`, `docs/systemone/REFERENCES.md`;
  `tests/fixtures/systemone/{gate-profiles.json,dequant-oracles.json,diff-selftest-ref.jsonl,diff-selftest-slot-minus1.jsonl,cases-v1.jsonl,cases-v1-subset.json,cases-v1-options.jsonl,cases-v1-decide-gguf.json}`;
  `tests/fixtures/systemone/configs/{decider_config-v11.json,decider_config-v12.json}`;
  `tools/systemone/{diff.py,test_diff.py,gate_selftest.py,cases.py}`.
- Risk to default behaviour: none; tools, fixtures and docs only.

### PR6b — teacher fixtures and oracle/calibration tools

- Upstream: [#348](https://github.com/GodGMN/tintero/pull/348) — open.
- Branch: `feat/systemone-pr6b-teacher`.
- Depends on: PR6a.
- Purpose: Decider 2B teacher corpus fixtures/subsets and oracle runner, gold
  labels, evaluation, calibration and statistics utilities.
- Files: `tests/fixtures/systemone/{cases-teacher-v1.jsonl,cases-teacher-v1-golds.jsonl,cases-teacher-v1-manifest.json,cases-teacher-v1-subset300.json,cases-teacher-v1-subset900.json}`;
  `tools/systemone/{cases_teacher.py,config_ablation.py,eval_gold.py,labeled_teacher.py,ref_decider.py,stats.py}`.
- Risk to default behaviour: none; tools and fixtures only.

### PR6c — Q4_K_M dequant, noise and provenance tools

- Upstream: [#350](https://github.com/GodGMN/tintero/pull/350) — draft;
  depends on #348.
- Branch: `feat/systemone-pr6c-dequant`.
- Depends on: PR6b.
- Purpose: Q4_K_M dequant oracle/check tooling, noise envelope, provenance
  stamping, candidate-id backfill and Q4_K_M documentation (accepted against
  the pinned dequant-F32 oracle on SYCL B50 and HIP R9700 under
  `calibrated-v2`; quality cost versus Q8_0 is reported separately and Q8_0
  remains preferred).
- Files: `docs/systemone/Q4KM.md`;
  `tools/systemone/{backfill_candidate_ids.py,dequant_check.cpp,make_dequant_oracle.py,noise_envelope.py,q4km_dequant_check.py,stamp_provenance.py}`.
- Risk to default behaviour: none; tools and docs only.

### PR7 — benchmark runner, measurement and provenance tooling

- Upstream: not opened yet (pending).
- Branch: `feat/systemone-pr7-bench`.
- Depends on: PR3, PR5, PR6c.
- Purpose: benchmark runner, score measurement, native-record provenance
  rewriting, HIP GEN baseline recorder and `M04.md`.
- Files: `docs/systemone/M04.md`, `serve/test_systemone_native_records.py`,
  `tools/systemone/{hip_gen_baseline.py,m04_run.py,measure_score.py,native_records.py}`.
- Risk to default behaviour: none; tooling, docs and tests only.

### PR8 — profiling instrumentation, benchmarks and profiling runbook

- Upstream: not opened yet (pending).
- Branch: `feat/systemone-pr8-perf`.
- Depends on: PR7.
- Purpose: default-off, env-gated stderr-only `SPROF` profiling
  (`TINTERO_SCORE_PROFILE=1`) and optional ROCTx ranges
  (`TINTERO_ENABLE_ROCTX`, default OFF) for HIP and SYCL; SYCL xe energy
  labels; benchmark comparison generator, R9700 profiling driver/parser/runbook
  and benchmark/profiling/future docs.
- Files: instrumentation: `CMakeLists.txt`, `cmake/sycl.cmake`,
  `tests/systemone_score_session_profile_test.cmake`,
  `src/systemone/{score_profile.hpp,score_session.cpp,score_session.hpp}`,
  `src/qwen4/{gpu_engine.cu,gpu_engine.hpp,model.cpp,model.hpp,protocol.cpp,weights.hpp}`,
  `src/sycl/{score_engine.cpp,score_engine.hpp,weights.cpp}`,
  `tools/systemone/measure_score.py`; tools:
  `tools/systemone/{score_profile_driver.py,bench_compare.py,parse_hip_score_profile.py,profile_hip_score.sh,test_parse_hip_score_profile.py}`;
  docs: `docs/systemone/{BENCHMARKS.md,M06_PROFILING.md,FUTURE.md}`.
- Risk to default behaviour: none by default; instrumentation is
  environment-gated and off unless enabled, and the rest is tools/docs/tests.

### PR9 — user guide and architecture docs

- Upstream: not opened yet (pending).
- Branch: `feat/systemone-pr9-docs`.
- Depends on: PR8.
- Purpose: end-user setup/config/API/errors/auth/models/hardware/performance/
  limits/diagnostic-knobs guide and an architecture overview (request path,
  engine internals, generic-vs-Decider separation, validation chain and
  documentation index), including the recorded B50/SYCL configuration and
  timeout guidance. Also documents that `--experimental-memory apply` leases
  only the generative Mini worker, not the separate decision engine.
- Files: `docs/systemone/USER_GUIDE.md`, `docs/systemone/ARCHITECTURE.md`.
- Risk to default behaviour: none; documentation only.

## Publication policy

- Keep at most 6 PRs open at once across the series.
- A PR whose branch includes another PR's commits is published as a draft and
  lists its dependency files in the description, because the fork diff also
  shows the dependency files. Mark it ready and merge `main` in once the
  dependencies land.

## Remaining publication order

Merged upstream: #343 (PR1a), #346 (PR1b), #349 (PR4), #347 (PR6a).
Currently open: #351 (PR2), #352 (PR3, draft), #353 (PR5, draft), #348 (PR6b),
#350 (PR6c, draft) — 5 of the 6 open slots.

Unpublished PRs and recommended order:

1. **PR0** (this docs PR): can be opened now as ready for review; it is
   independent and fills the 6th open slot. If a slot is needed first, open it
   after one of the current open PRs merges.
2. **PR7**: open as a draft once a slot frees, listing its dependency files
   (PR3/#352, PR5/#353, PR6c/#350); mark ready after those merge.
3. **PR8**: open after PR7 is open and a slot frees; as a draft listing PR7's
   dependency files if PR7 is not merged yet.
4. **PR9**: open after PR8 is open and a slot frees; as a draft listing PR8's
   dependency files if PR8 is not merged yet.

Merge order follows the DAG: #351 (PR2) then #352 (PR3) and #353 (PR5);
#348 (PR6b) then #350 (PR6c); PR7 after PR3, PR5 and PR6c; PR8 after PR7; PR9
after PR8.
