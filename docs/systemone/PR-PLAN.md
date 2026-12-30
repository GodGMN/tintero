# System One PR stack proposal (SO-M06a, post-review v2)

All branches are **local only** (no push, no PR; `main` untouched). Current
`origin/main` is `bb66ed0ebed36838d90c1c41fae53c40104d48af` (Memory Manager
series #325–#339 plus PR #340 `feat/mini-memory-apply`). PR1a/PR1b/PR2/PR4/
PR5/PR6a–c remain on the earlier base `e7c127d8` and are merge-tree CLEAN
against `bb66ed0e`; PR3 merged `origin/main` `bb66ed0e` at `420c8b1f`
(followed by timer-expiry cleanup fix `445e47cd`), and that merge was
propagated through `stack/pr7-base`, PR7, PR8, PR9 and integration. Review
fixes were applied as new commits on the owning PR
branches (no amended commits). The union of the active PR branches equals the
integration branch `feat/systemone-m06-onmain` tree exactly (verified with
`git diff`).

The earlier `feat/systemone-pr1-contract-core` and
`feat/systemone-pr6-references` branches are superseded by the splits below
and are NOT part of the active stack. Two local integration bases make the
diamond dependencies buildable on their own (not proposed PRs):
- `stack/pr5-base` `35f61ec0ec69ddb16874dd0e21ffa5a9ae4cb814` = merge(PR2, PR4)
- `stack/pr7-base` `af5756a83607eafb34f56556863d8cda4ca18da5` = merge(PR3, PR5, PR6c), updated with origin/main `bb66ed0e` via PR3

## Summary table

| PR | Branch @ tip | Base | Depends on | Files | +/- | Main tests | Risk to default behaviour |
| --- | --- | --- | --- | ---: | ---: | --- | --- |
| PR0 | `feat/systemone-pr0-docs` (this commit) | `origin/main` `bb66ed0e` | — | 2 | +docs | none (docs only; branch docs sit on e7c, merge-tree CLEAN vs bb66ed0e) | None |
| PR1a | `feat/systemone-pr1a-contract-core` `6096a227` | `origin/main` `e7c127d8` (CLEAN vs `bb66ed0e`) | — | 16 | +2137/-0 | wire tests 5 OK | None, new pure-Python package/docs |
| PR1b | `feat/systemone-pr1b-decider-adapter` `335f844d` | PR1a `6096a227` | PR1a | 6 | +2917/-0 | 44 adapter/core tests OK (2 skipped) | None, new adapter/tests only |
| PR2 | `feat/systemone-pr2-native-score` `2a944845` | PR1b `335f844d` | PR1b | 16 | +4080/-17 | 29 Python tests OK (13 skipped); HIP gfx1201 compile OK; CPU C++ test pass | Low, opt-in `--decision`; without it INFO/READY/GEN unchanged |
| PR3 | `feat/systemone-pr3-endpoint` `445e47cd` | PR2 `2a944845` + merged `origin/main` `bb66ed0e` | PR1a, PR1b, PR2 | 7 | +4570/-37 | 77 HTTP/fake-engine tests OK; full integration suite 1146 OK (25 skipped); #340 memory tests 37 OK | Low, gated by `decision` config block; #340 supervisor/apply and System One auth/admission preserved |
| PR4 | `feat/systemone-pr4-sycl-dense` `1223b7c9` | `origin/main` `e7c127d8` (CLEAN vs `bb66ed0e`) | — | 13 | +1234/-51 | SYCL build OK; B50 `sycl_qwen35` + dense ctests pass | Medium, SYCL-only dense qwen35 |
| PR5 | `feat/systemone-pr5-sycl-score` `a3084a94` | `stack/pr5-base` `35f61ec0` (CLEAN vs `bb66ed0e`) | PR2, PR4 | 8 | +1005/-5 | SYCL build OK; CPU C++ test pass; B50 `sycl_score` + smoke ALL PASS | Low, opt-in `--decision`; SYCL GEN unchanged |
| PR6a | `feat/systemone-pr6a-gate` `7192a4cb` | `origin/main` `e7c127d8` (CLEAN vs `bb66ed0e`) | — | 16 | +4899/-0 | `test_diff.py` 49 tests OK (5 tooling skipped on 6a) | None, tools/fixtures/docs |
| PR6b | `feat/systemone-pr6b-teacher` `4f6a8e90` | PR6a `7192a4cb` | PR6a (stack order) | 11 | +5997/-0 | `test_diff.py` inherited suite; py_compile OK; fixtures/tooling only | None |
| PR6c | `feat/systemone-pr6c-dequant` `8e42185a` | PR6b `4f6a8e90` | PR6b | 7 | +1435/-0 | `test_diff.py` 49 tests OK (0 skipped) | None |
| PR7 | `feat/systemone-pr7-bench` `b2c96783` | `stack/pr7-base` `af5756a8` | PR3, PR5, PR6c | 6 | +4182/-0 | 2 native-records tests OK; tools `--help`/py_compile OK | None, tooling/docs |
| PR8 | `feat/systemone-pr8-perf` `1009ea7a` | `feat/systemone-pr7-bench` `b2c96783` | PR7 (→ PR2, PR5; full chain PR1a/1b, PR2–PR7) | 24 | +2843/-32 | Integration rerun: serve 1146 OK (25 skipped); #340 memory tests 37 OK; parser unit test OK; HIP compile OFF/ON ROCTX OK; SYCL build + B50 ctest 7/7 + smoke ALL PASS | None, env-gated default-off instrumentation + profiling tools/docs |
| PR9 | `feat/systemone-pr9-docs` `760b77ce` | PR8 `1009ea7a` | PR8 | 2 | +616/-0 | docs only (citations checked against merged docs) | None |

Dependency DAG:

```
PR1a -> PR1b -> PR2 -> PR3 --+
                 |            |
PR4 -------------+-> PR5 -----+-> PR7 -> PR8 -> PR9 (docs)
PR6a -> PR6b -> PR6c --------+          (PR8 depends PR7 → PR2, PR5)
PR0 (docs) independent
```

PR4 and PR6a are independent of System One and can be reviewed/merged in
parallel with PR1a. PR0 carries `INTEGRATION.md` and this `PR-PLAN.md` only.
PR9 is a separate docs PR on top of PR8 (rather than adding the user guide and
architecture to PR0) so the new docs depend on, and only describe, the merged
PR8 benchmark/profiling docs and code; PR0 remains the independent integration
and plan record.

---

## PR0 — integration record and PR plan (docs only)

- Branch: `feat/systemone-pr0-docs` (this commit)
- Base: `origin/main` `e7c127d8`; depends on none
- Files: `docs/systemone/INTEGRATION.md`, `docs/systemone/PR-PLAN.md`
- Tests: none (documentation only).
- Description: conflict-resolution record and the stack plan; note that these
  files are not part of any code PR.
- Risk: none.

## PR1a — contract, wire and Python core (part 1)

- Branch: `feat/systemone-pr1a-contract-core` `6096a227`
- Base: `origin/main` `e7c127d8`; depends on none
- Diff: +2137 / -0 (16 files)
- Files: `docs/systemone/CONTRACT.md` (+132), `docs/systemone/DESIGN.md` (+210);
  `serve/systemone/{__init__.py (+49), adapter.py (+67), api.py (+643),
  backend.py (+33), errors.py (+71), fake_backend.py (+62), limits.py (+95),
  registry.py (+124), tokens.py (+43), transport.py (+42), types.py (+177),
  wire.py (+163)}`; `serve/test_systemone_common.py` (+124),
  `serve/test_systemone_wire.py` (+102).
- Tests run: `unittest serve.test_systemone_wire` → 5 tests OK.
- Description: generic contract/wire v2 codec, ScoreTransport protocol, types,
  limits, backend interface, FakeBackend, framework-free API orchestration,
  registry (generic `TINTERO_SYSTEMONE_MODEL_DIR` only), error vocabulary and
  contract/design docs. N6 fixed: `CONTRACT.md` no longer forward-references
  `API.md`.
- Risk: none; new package files only.

## PR1b — Decider adapter and adapter-dependent core tests (part 2)

- Branch: `feat/systemone-pr1b-decider-adapter` `335f844d`
- Base: PR1a `6096a227`; depends on PR1a
- Diff: +2917 / -0 (6 files)
- Files: `serve/systemone/adapters/__init__.py` (+1),
  `serve/systemone/adapters/decider.py` (+721), `test_systemone_fake_backend.py`
  (+282), `test_systemone_prompt_equality.py` (+707),
  `test_systemone_readout.py` (+279), `test_systemone_validation.py` (+927).
- Tests run:
  `serve.test_systemone_wire serve.test_systemone_fake_backend
  serve.test_systemone_validation serve.test_systemone_readout
  serve.test_systemone_prompt_equality` → 44 tests OK (2 skipped).
- Description: `DeciderAdapter` (prompt planning, temperature/readout, identity)
  plus readout, prompt-equality, FakeBackend and validation tests. N5 fixed:
  `DECIDER_MODEL` env fallback moved from generic registry into the adapter,
  with regression coverage. (`native_backend.py` and its test are in PR2, not
  here.)
- Risk: none; new adapter/tests only.

## PR2 — native ScoreSession and HIP/CUDA `--decision` SCORE

- Branch: `feat/systemone-pr2-native-score` `2a944845`
- Base: PR1b `335f844d`; depends on PR1b
- Diff: +4080 / -17 (16 files)
- Files: `CMakeLists.txt` (+6), `docs/systemone/SCORE.md` (+412);
  `serve/systemone/native_backend.py` (+459),
  `serve/test_systemone_native_backend.py` (+452),
  `test_systemone_native_engine.py` (+283),
  `test_systemone_native_isolation.py` (+495),
  `test_systemone_native_batch.py` (+166);
  `src/systemone/score_session.cpp` (+468), `score_session.hpp` (+107);
  `src/qwen4/protocol.cpp` (+438/-15), `protocol.hpp` (+2/-1),
  `gpu_engine.cu` (+2), `gpu_engine.hpp` (+4);
  `src/ik2/ik2_main.cu` (+5/-1); `tests/systemone_score_session_test.cpp`
  (+178); `tools/systemone/score_check.py` (+603).
- Tests run: Python native tests 29 OK (13 skipped without engine/model env);
  HIP gfx1201 compile of `tintero` + `systemone_score_session_test` OK;
  `systemone_score_session_test` on CPU → `systemone score_session tests passed`.
  Full integration run re-verifies.
- Description: backend-independent `ScoreSession`, HIP/CUDA `GpuScoreEngine` /
  `CpuScoreEngine`, `--decision` flag/SCORE v2 handling, GEN-isolation
  save/restore, `TINTERO_SCORE_NO_SNAPSHOT`, new `native_backend.py` client +
  tests moved here, getters, CMake test target, SCORE.md and native tests.
  F3 fixed: dead `active_lora` variable removed (System One's dead code);
  M1 fixed: SCORE.md Q4_K_M acceptance/preference text updated.
- Risk: low/opt-in; without `--decision` ENGINE INFO/READY/GEN unchanged and a
  SCORE line gets one `decision_disabled` SERR.

## PR3 — `/v1/systemone` endpoint and server integration

- Branch: `feat/systemone-pr3-endpoint` `445e47cd` (merge of `origin/main`
  `bb66ed0e` at `420c8b1f`, plus timer-expiry cleanup fix `445e47cd`)
- Base: PR2 `2a944845` + merged `origin/main` `bb66ed0e`; depends on PR1a,
  PR1b, PR2
- Diff against `origin/main`: +4570 / -37 (7 files)
- Files: `docs/API.md` (+5), `docs/systemone/API.md` (+358),
  `serve/server.py` (+475/-37), `serve/systemone/http.py` (+270),
  `serve/systemone/server_transport.py` (+699),
  `serve/test_systemone_http.py` (+2483),
  `serve/test_systemone_http_fake_engine.py` (+280).
- Tests run: HTTP + fake-engine tests 77 OK on PR3 (`445e47cd`); full
  combined serve suite on integration 1146 OK (skipped=25) and #340 memory
  tests (`test_memory_launch`, `test_memory_observation`) 37 OK.
- Description: additive `POST /v1/systemone` route + `decision` config block,
  `ServerScoreTransport`/`DecisionEngineManager`, `/v1/models` entries,
  shutdown handling, HTTP layer, API docs and tests.
  Fixes applied: F1/M2 decision engine env strips inherited
  `TINTERO_WORKER_DOMAIN`/`TINTERO_PREFIX_SCOPE`/`TINTERO_PREFIX_PERSIST_DIR`/
  `IK2_*` (including `IK2_BATCH_PREFIX*`), cfg.env-only domain stays unscoped
  by design (documented); L1 outer `TimeoutError` kills child + closes
  stdin/stdout/log; F2 rechecks `timed_out` after `BatchGrant.confirm`;
  L2 request body read+validated with 5 s timeout before admission; L3
  generic `engine_error` client message, details logged server-side only;
  auth parity tests for plain and worker-domain modes; N3 stale API.md text
  refreshed; N4 dead abort-log close removed. Merge of `origin/main`
  `bb66ed0e` (#340): conflict only in `serve/server.py`; `_start_worker`/
  `_publish_ready`/supervisor/apply behavior and System One
  `start_timeout_s`/abort timer/recheck/cleanup are combined; `main()` keeps
  `memory_launch_options` apply validation beside `decision` parsing;
  `StrataEngine` keeps `route_score_lines`, `supervisor`/`managed_batch`,
  `memory`, `start_timeout_s` and abort/preserve-routing state. Auto-merged
  #340 docs/memory files untouched. `merge-tree` for PR1a/1b/2/4/5/6a–c vs
  `bb66ed0e` is CLEAN; they remain on `e7c127d8`. Follow-up `445e47cd`:
  `except TimeoutError` cleanup only runs when `timed_out.is_set()`; other
  TimeoutErrors follow #340's generic exception path (manual grant wrapping
  preserved), with a non-timer generic-path test added.
- Risk: low; everything is gated by an explicit `decision` block and main's
  Memory Manager/worker-domain/auth paths are preserved (integration merge
  `45441805`).

## PR4 — SYCL dense qwen35 (SO-M05a)

- Branch: `feat/systemone-pr4-sycl-dense` `1223b7c9`
- Base: `origin/main` `e7c127d8`; depends on none
- Diff: +1234 / -51 (13 files)
- Files: `cmake/sycl.cmake` (+5), `docs/INTEL.md` (+188/-1);
  `src/qwen4/{attention.cpp (+4/-1), model.cpp (+28/-2), model.hpp (+5),
  moe.cpp (+9), recurrent.cpp (+4/-3), weights.hpp (+14)}`;
  `src/sycl/{main.cpp (+25/-3), prompt_parallel.hpp (+46/-5),
  recurrent.hpp (+167), weights.cpp (+433/-36)}`;
  `tools/qwen35_sycl_parity.py` (+306).
- Tests run: SYCL build OK; B50 ctest includes `sycl_qwen35` (new ctest
  wrapper: `tools/qwen35_sycl_parity.py --weight-types F32 --prompt-lengths 6
  --gen 2 --cache-mib 512`) and `sycl_qwen4`/`sycl_gguf`, all pass.
- Description: accepted SO-M05a dense qwen35 support independent of System One
  (static host-layer classification/refusal, weights/attention/recurrent/dense
  FFN, `--allow-host-layers`, parity tool) plus L4 ctest wrapper.
- Risk: medium, SYCL-only; qwen4exp paths preserved.

## PR5 — SYCL SCORE (SO-M05b)

- Branch: `feat/systemone-pr5-sycl-score` `a3084a94`
- Base: `stack/pr5-base` `35f61ec0` (merge of PR2+PR4; after both land, rebase
  onto `origin/main`); depends on PR2, PR4
- Diff: +1005 / -5 (8 files)
- Files: `cmake/sycl.cmake` (+7/-1), `docs/INTEL.md` (+16),
  `src/sycl/{main.cpp (+52/-4), score_engine.cpp (+43), score_engine.hpp (+34)}`,
  `tests/fixtures/sycl-gen-baseline-9f99c9a8.json` (+293),
  `tests/sycl_score_smoke.py` (+231),
  `tools/systemone/sycl_gen_baseline.py` (+329).
- Tests run: SYCL build OK; `systemone_score_session_test` CPU pass; B50
  `sycl_score` ctest + explicit `tests/sycl_score_smoke.py` → `ALL PASS`.
- Description: SYCL `SyclScoreEngine` recompute adapter, `--decision` handling,
  INFO/READY surface, cmake wiring, GEN baseline tool/fixture, smoke test and
  INTEL docs.
- Risk: low/opt-in; without `--decision` SYCL INFO/READY/GEN unchanged.

## PR6a — acceptance gate and cases-v1 fixtures

- Branch: `feat/systemone-pr6a-gate` `7192a4cb`
- Base: `origin/main` `e7c127d8`; depends on none
- Diff: +4899 / -0 (16 files)
- Files: `.gitattributes` (+3, JSONL fixtures marked `linguist-generated`);
  `docs/systemone/REFERENCES.md` (+208, trimmed to accepted decisions with
  history appendix); fixtures `gate-profiles.json` (+97),
  `dequant-oracles.json` (+18), `diff-selftest-ref.jsonl` (+3),
  `diff-selftest-slot-minus1.jsonl` (+3), `cases-v1.jsonl` (+512),
  `cases-v1-subset.json` (+136), `cases-v1-options.jsonl` (+64),
  `cases-v1-decide-gguf.json` (+27), `configs/decider_config-v11.json` (+21),
  `configs/decider_config-v12.json` (+51); tools `diff.py` (+1662),
  `test_diff.py` (+1156), `gate_selftest.py` (+119), `cases.py` (+819).
- Tests run: `test_diff.py` 49 tests OK (5 skips for PR6c tooling modules not
  yet present; guarded tests run once PR6c is on top).
- Description: strict acceptance gate, pinned profiles/self-tests, cases-v1
  fixtures/subset, dequant mapping pin, fixture generator and trimmed
  references doc. `dequant-oracles.json` is kept in 6a because every
  `diff.py --gate` run validates its pinned sha.
- Risk: none (tools/fixtures/docs only).

## PR6b — teacher fixtures and oracle/calibration tooling

- Branch: `feat/systemone-pr6b-teacher` `4f6a8e90`
- Base: PR6a `7192a4cb`; depends on PR6a (stack order; disjoint files)
- Diff: +5997 / -0 (11 files)
- Files: teacher fixtures `cases-teacher-v1.jsonl` (+1500),
  `cases-teacher-v1-golds.jsonl` (+1500),
  `cases-teacher-v1-manifest.json` (+124),
  `cases-teacher-v1-subset300.json` (+309),
  `cases-teacher-v1-subset900.json` (+909); tools `cases_teacher.py` (+255),
  `config_ablation.py` (+342), `eval_gold.py` (+161),
  `labeled_teacher.py` (+147), `ref_decider.py` (+565), `stats.py` (+185).
- Tests run: `test_diff.py` (inherited from PR6a with guarded tooling skips)
  and `py_compile` on tools.
- Description: teacher corpus fixtures/subsets + oracle runner/gold/calibration
  utilities.
- Risk: none.

## PR6c — Q4_K_M dequant/noise/provenance tooling

- Branch: `feat/systemone-pr6c-dequant` `8e42185a`
- Base: PR6b `4f6a8e90`; depends on PR6b
- Diff: +1435 / -0 (7 files)
- Files: `docs/systemone/Q4KM.md` (+156, status updated: accepted against
  pinned dequant-F32 oracle on both SYCL B50 and HIP R9700 under
  `calibrated-v2`; quality cost vs Q8_0 (89/89/98%) reported separately; Q8_0
  preferred), `tools/systemone/{backfill_candidate_ids.py (+130),
  dequant_check.cpp (+196), make_dequant_oracle.py (+238),
  noise_envelope.py (+481), q4km_dequant_check.py (+146),
  stamp_provenance.py (+88)}`.
- Tests run: `test_diff.py` 49 tests OK (0 skipped; tooling tests guarded in
  6a now run).
- Description: Q4_K_M dequant oracle/check tooling, noise envelope,
  provenance stamping, candidate-id backfill and corrected Q4_K_M docs.
- Risk: none.

## PR7 — SO-M04 benchmark runner, measurement and provenance tooling

- Branch: `feat/systemone-pr7-bench` `b2c96783` (includes `bb66ed0e`)
- Base: `stack/pr7-base` `af5756a8` (merge of PR3+PR5+PR6c, including
  `origin/main` `bb66ed0e` via PR3; after those land, rebase onto
  `origin/main`); depends on PR3, PR5, PR6c
- Diff: +4182 / -0 (6 files)
- Files: `docs/systemone/M04.md` (+325),
  `serve/test_systemone_native_records.py` (+112),
  `tools/systemone/hip_gen_baseline.py` (+143), `m04_run.py` (+1809),
  `measure_score.py` (+1240), `native_records.py` (+553).
- Tests run: 2 native-records tests OK; `--help` smoke + `py_compile` for
  all PR7 tools; full combined serve suite includes native-records tests.
- Description: SO-M04 benchmark runner, score measurement, native-record
  provenance rewriting, HIP GEN baseline recorder and M04.md.
- Risk: none (tooling/docs/test only).

## PR8 — profiling instrumentation, benchmarks and profiling runbook

- Branch: `feat/systemone-pr8-perf` `1009ea7a` (full tip `1009ea7abbb9d2740c6987dcb34af08060732e95`)
- Base: `feat/systemone-pr7-bench` `b2c96783`; depends on PR7 (which already
  contains PR2 + PR5 and `origin/main` `bb66ed0e`; full stack also has
  PR1a/1b, PR3, PR4, PR6a–c)
- Diff: +2843 / -32 (24 files)
- Files:
  - instrumentation (`TINTERO_SCORE_PROFILE`, HIP+SYCL, env-gated default-off):
    `CMakeLists.txt` (+17; `TINTERO_ENABLE_ROCTX` default OFF),
    `cmake/sycl.cmake` (+4, profile CTest),
    `tests/systemone_score_session_profile_test.cmake` (+30),
    `src/systemone/score_profile.hpp` (+87),
    `src/systemone/score_session.cpp` (+95/-28),
    `src/systemone/score_session.hpp` (+3),
    `src/qwen4/gpu_engine.cu` (+61), `gpu_engine.hpp` (+2), `model.cpp` (+4),
    `model.hpp` (+1), `protocol.cpp` (+64/-2), `weights.hpp` (+1),
    `src/sycl/score_engine.cpp` (+30/-2), `score_engine.hpp` (+1),
    `weights.cpp` (+5), `tools/systemone/measure_score.py` (+4, xe energy
    label);
  - tools: `tools/systemone/score_profile_driver.py` (+291),
    `bench_compare.py` (+493), `parse_hip_score_profile.py` (+779;
    `--title`/`--mode`), `profile_hip_score.sh` (+108; runbook helpers
    referenced by M06_PROFILING.md),
    `test_parse_hip_score_profile.py` (+48);
  - docs: `docs/systemone/BENCHMARKS.md` (+180), `M06_PROFILING.md` (+386),
    `FUTURE.md` (+148).
- Description: brought the four commits from `feat/systemone-m06-perf`
  (`53396644`, `e8d5ec77`, `8bf137da`, `89ae0977`) by cherry-pick, resolving
  the `protocol.cpp` include conflict; `test_diff.py` keeps PR6's guarded
  version (not regressed). Adds default-off stderr-only `SPROF` profiling and
  optional ROCTx ranges, SYCL xe energy labels, benchmark comparison generator,
  R9700 profiling driver/parser/runbook and the benchmark/profiling/future docs.
  AUDITOR fixes applied: ROCTx gated behind `TINTERO_ENABLE_ROCTX` default OFF;
  M06 retitled, measured kernel ranges qualified, 8bf137da ≡ afd5a9fc noted,
  GEN instrumentation/extra syncs/req=0 documented; `systemone_score_session_profile_test`
  CTest added; BENCHMARKS sentence moved into `bench_compare.py` template;
  FUTURE gfx1036 fix; parser title/mode parameterized. SENTINEL fixes applied:
  leading `cmd_phase capture_gen_state` buffered to following request (+parser
  unit test with synthetic log and `path=error`), `req_end path=error` on
  thrown SCORE paths, `check_cuda` on `profile_sync`, strict
  `TINTERO_SCORE_PROFILE == "1"`, single-buffer atomic `SPROF` line write,
  per-request readline deadline in the driver, missing quantization reported
  `Absent` by `bench_compare.py`.
- Verification: pre-PR8 vs PR8 SYCL binaries with `TINTERO_SCORE_PROFILE`
  unset produced identical CLI stdout (normalized timing), stderr and logits
  bytes, and identical serve INFO/READY/SL/SDONE structure (normalized timing,
  no `SPROF`); `=1` keeps stdout identical with `SPROF` only on stderr; `=0`
  and `true` behave as unset. Source audit confirms every added sync/allocation
  is inside the profile-enabled guard. Default HIP build has no direct
  `libroctx64` NEEDED entry; `-DTINTERO_ENABLE_ROCTX=ON` defines
  `TINTERO_HAVE_ROCTX` and links it. Parser unit test passes; `req_end
  path=error` confirmed with `TINTERO_SCORE_PROFILE=1`; B50 ctest includes the
  new profile test (7/7 pass), and `sycl_score_smoke.py` passes both unset and
  with `TINTERO_SCORE_PROFILE=1`; `bench_compare.py` reports a missing Q4_K_M
  input set as `Absent` without aborting.
- Risk: none by default; env-gated instrumentation and tools/docs only.

## PR9 — user guide and architecture docs

- Branch: `feat/systemone-pr9-docs` `760b77ce` (full tip `760b77ce622921c556a883e4d597fe9067f78f8f`)
- Base: PR8 `1009ea7a`; depends on PR8 (includes `bb66ed0e`)
- Diff: +616 / -0 (2 files)
- Files: `docs/systemone/USER_GUIDE.md` (+416),
  `docs/systemone/ARCHITECTURE.md` (+198).
- Tests: docs only; every numeric claim cites an existing committed doc
  (`API.md`, `CONTRACT.md`, `SCORE.md`, `REFERENCES.md`, `Q4KM.md`, `M04.md`,
  `BENCHMARKS.md`, `M06_PROFILING.md`, `FUTURE.md`, `DESIGN.md`).
- Description: end-user setup/config/API/errors/auth/models/hardware/
  performance/limits/diagnostic-knobs guide and an architecture overview
  (request path, engine internals, generic-vs-Decider separation, validation
  chain and documentation index), including the recorded B50/SYCL config and
  timeout guidance. Placed on top of PR8 (instead of PR0) so it documents only
  the merged stack and PR8's benchmark/profiling docs. AUDITOR fixes applied
  (B50 example, corrected citations, server 401/403 error shape, request-field
  semantics, missing config fields/env vars, registry wording, GEN profiling
  note, PR0 link note); SENTINEL strict-enablement wording applied (`0a2fa6ce`);
  final AUDITOR doc nits applied (`64630ec5`: B50 gguf path and timeout-env
  wording); `760b77ce` documents that `--experimental-memory apply` leases
  only the generative Mini worker, not the separate decision engine, and warns
  about same-GPU headroom.
- Risk: none.

## PR #340 and Memory Manager overlap / merge order

- **Memory Manager series #325–#339** (already on `origin/main`): touches
  `serve/server.py`, `serve/memory/*`, `src/qwen4/*`, `src/ik2/*`, tests/docs.
  Only **PR3** touches `serve/server.py`; no PR touches `serve/memory/*`.
  PR3's `serve/server.py` preserves main's `memory.observe`,
  `WorkerEnvironment`, `BatchGrant`, worker-domain/auth and shadow-memory
  paths; System One hooks are additive/gated.
- **PR #340** (`d8f94087`/`d970f535`, merged as `origin/main` `bb66ed0e`,
  `feat/mini-memory-apply`): touches `serve/server.py`,
  `serve/memory/launch.py`, `serve/memory/profile.py`,
  `docs/ADAPTIVE-MEMORY.md`, `docs/DOCTOR.md`,
  `serve/test_memory_launch.py`, `serve/test_memory_observation.py`. Only
  **PR3** overlapped (`serve/server.py`); it refactors `StrataEngine`
  start/READY/restart (`_start_worker`/`_publish_ready`/`cleanup_start`) and
  `main()` memory launch options. PR3 merged `bb66ed0e` at `420c8b1f`
  (then timer-expiry cleanup fix `445e47cd`), resolving the five
  `serve/server.py` hunks while preserving both #340's supervisor/apply
  behavior and System One's endpoint/auth/admission and start-timeout/abort
  behavior; propagated through `stack/pr7-base` `af5756a8`, PR7 `b2c96783`,
  PR8 `1009ea7a`, PR9 `760b77ce` and integration. PR1a/1b/2/4/5/6a–c remain
  on `e7c127d8` (merge-tree CLEAN against `bb66ed0e`; no changes needed).
  PR0's docs branch is docs-only and merged cleanly into integration.
  `--experimental-memory apply` leases only the generative Mini worker, not
  the separate decision engine; its VRAM is counted only if already running
  when the Mini worker plans (same-GPU deployments need explicit headroom).

Recommended merge order (PR #340 is already merged on main):

1. **PR1a** then **PR1b** (core + adapter).
2. **PR4** (SYCL dense) and **PR6a → PR6b → PR6c** (references) in parallel with
   PR1a/1b; they are independent of System One.
3. **PR2** (depends PR1b).
4. **PR5** (after PR2 + PR4).
5. **PR3** (merged `origin/main` `bb66ed0e`; ready on current main).
6. **PR7** (depends PR3, PR5, PR6c); **PR0 docs** can land anytime.
7. **PR8** after PR7 (which includes PR2 + PR5); **PR9** after PR8.

## Review-fix mapping

- PR3: F1/M2 (env identity strip + cfg.env-only unscoped test/doc), L1
  (outer TimeoutError cleanup test), F2 (recheck after batch confirm test),
  L2 (body read/validate with timeout before admission + test), L3 (generic
  `engine_error` + server-side log test), auth coverage tests (plain and
  worker-domain parity with `/v1/chat/completions`), N3 (API.md stale text),
  N4 (dead abort-log close).
- PR2: F3 (dead `active_lora`), M1 (SCORE.md Q4_K_M acceptance).
- PR1a/PR1b: N5 (`DECIDER_MODEL` fallback in adapter + test), N6 (CONTRACT
  forward reference), PR1 split / native_backend move to PR2.
- PR4: L4 (`sycl_qwen35` ctest wrapper).
- PR6a/6b/6c: PR6 split, `.gitattributes` JSONL linguist-generated, trimmed
  REFERENCES with history appendix, M1 Q4KM status, guarded test_diff tooling
  tests.
- PR0 docs: N1 (`INTEGRATION.md`/`PR-PLAN.md` in tiny docs PR). N2 fixed in
  `INTEGRATION.md` (accurate `CMakeLists.txt` vs `cmake/sycl.cmake` claims).
- PR8/PR9: perf instrumentation cherry-picked from four `m06-perf` commits
  (`test_diff.py` PR6 guards preserved); PR9 docs added on top of PR8;
  AUDITOR fixes applied as new commits (`b4af9aeb`, `e7a36951`), SENTINEL
  fixes as `3e443787` (+ `0a2fa6ce` for strict-enablement docs), and final doc
  nits (`8e42185a` PR6c, `ddbccd30` PR8, `64630ec5` PR9, propagated through
  `stack/pr7-base`, PR7, PR8, PR9 and integration).

## Pre-existing defects OUT of System One scope (not fixed)

### (a) Batched serve spins at 100% CPU and never exits on stdin close with GENs queued

On `origin/main` `src/qwen4/protocol.cpp` `serve_batch`: reader sets
`closed = true` while queued GENs remain in `pending` (~1712–1715); the worker
loop breaks on `closed` without draining (~1742); `if (!jobs)` sees
`closed && pending` non-empty and loops `continue` (~1764–1767) without waiting
or draining. Reproduced on `origin/main` compiled for gfx1036 iGPU
(`ROCR_VISIBLE_DEVICES=1`, R9700 untouched) with synthetic mini model and
`TINTERO_QWEN4_BATCH=2`: after two GEN lines and stdin EOF the process stayed
alive at 99.7% CPU over 3 s and never exited. Candidate fix belongs in a
separate PR.

### (b) `tests/glimmer_scheduler_test.cpp` fails to compile in HIP build with tests enabled

On `origin/main`, `src/glimmer/scheduler.hpp:225` uses `e.rdna2` and
`e.prefill_chunk`, but the stand-in `glimmer::Engine` in
`tests/glimmer_scheduler_test.cpp` has neither member. Re-verified with
`-DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=ON` (compile only):
`error: 'struct glimmer::Engine' has no member named 'rdna2'` and
`... no member named 'prefill_chunk'`. Candidate standalone shim fix, not part
of System One.
