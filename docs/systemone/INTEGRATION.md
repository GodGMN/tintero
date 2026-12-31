# System One integration record

Current upstream base: `origin/main` at `09782e99` (merge of #347, following
#343, #346, #349 and the #344/#345 fixes). This document records the conflicts
and review fixes from landing the System One series upstream. Series status
and publication order are in `PR-PLAN.md`.

## PR2 `serve_batch` resolution with #344

#344 changed the batched serve loop so that input EOF drains queued and
in-flight GENs, and only QUIT, read errors or exceptions cancel them; pending
GENs are no longer refused once input is closed. PR2 (#351) adds SCORE to the
same loop.

The PR2 branch carries both sets of behaviour:

- input EOF no longer stops admission of queued GENs (`closed` is not part of
  the admission break), and pending GENs drain at EOF;
- the reader sets a `cancel` flag on QUIT, read errors (including `badbit`) or
  exceptions, and only cancellation marks active requests stopped;
- a due SCORE is not overtaken by new GENs: SCORE runs before admitting new
  GENs, only one SCORE runs per outer scheduler iteration, and queued GENs are
  admitted after that SCORE has run;
- pending SCOREs are answered at EOF, and pending GENs continue to drain.

The #344 regression test `tests/test_qwen4_serve_eof.py` is kept.

## PR3 merge with #340 (mini-memory-apply)

PR3 (#352) targets `main` after #340. The only conflict was in
`serve/server.py`; the other #340 files auto-merged and `serve/memory/*` is
untouched by System One. Resolution preserves #340's Memory Manager,
supervisor, worker-domain and auth behaviour while adding the System One
endpoint as opt-in `decision` configuration:

- `StrataEngine` keeps #340's `_supervisor`/`_managed_batch` state,
  keyword-only `memory`/`supervisor` arguments, `_start_worker`/
  `_publish_ready`/`cleanup_start` paths and batch/ambiguity checks.
- The System One `start_timeout_s` timer, pre-Popen abort check,
  post-`BatchGrant.confirm` timeout re-check and cleanup are applied inside
  `_start_worker` around the READY wait. With `start_timeout_s=None` the
  startup path is #340's.
- `main()` keeps #340's `memory_launch_options` apply/shadow/off validation for
  the generative engine and starts the decision engine separately only when a
  `decision` block is configured. The decision engine environment strips the
  generative worker's domain, prefix and `IK2_*` variables.
- `serve/test_systemone_http.py` fake `_read_ready` shims were updated for
  #340's tuple return `(source, info, candidate)`.

Other overlapping files (`CMakeLists.txt`, `cmake/sycl.cmake`,
`src/qwen4/gpu_engine.*`, `src/ik2/ik2_main.cu`) auto-merged; System One
additions are active only through `decision` configuration or `--decision`.

## PR3 start-timer fix

After the reviewed version of PR3, the start timer could fire after the last
`timed_out` re-check but before the `finally` block cancelled it, allowing
`_start_worker` to report a killed worker as ready. The fix re-checks
`timed_out` after the `try`/`finally`, cleans up the failed worker and raises
the same start-timeout `TimeoutError`. A regression test fires the timer
between the final re-check and the `finally`.

## Review fixes

- **#343 (PR1a):** `max_rows` counts scoring rows rather than rows plus slots
  (per-row slots remain bounded by the engine's `score_max_slots`,
  `SERR too_long` → 413); `decode_score` maps `OverflowError` from
  `float.fromhex` to `WireError`. Tests added in
  `serve/test_systemone_limits.py` and `serve/test_systemone_wire.py`.
- **#346 (PR1b):** joint requests (`independent=false`) count one packed row
  in the early row-limit check; the adapter's request-supplied option-text
  encoding cache is bounded to 4096 entries (LRU). Tests added in
  `serve/test_systemone_limits.py`.
- **#347 (PR6a):** `tools/systemone/diff.py` gate validation is hardened:
  exact `dists` coverage of indexed questions, served answer type matched to
  question type (`bool` normalised to `noul`), finite score bound to the
  recomputed expectation, reference distributions bound to logits, and at
  least one test candidate required. Tests added in
  `tools/systemone/test_diff.py`.
- **#351 (PR2):** `--decision` is rejected with a startup `--lora` adapter
  (live LoRA remains usable); SCORE request writes, including partial writes,
  share the response deadline via non-blocking stdin writes; a partial write
  followed by a failure marks the transport broken; close/shutdown paths are
  hardened; the cold reference engine runs serially; CPU-reference SCORE
  selects base generation 0 and restores the active LoRA generation. Tests
  and `docs/systemone/SCORE.md` updated.
