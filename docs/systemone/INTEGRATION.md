# System One integration onto current main (SO-M06a)

Local integration branch: `feat/systemone-m06-onmain`.
Current base: `origin/main` at `bb66ed0ebed36838d90c1c41fae53c40104d48af`
(Memory Manager series PRs #325–#339 plus PR #340 `feat/mini-memory-apply`).
The initial System One integration was on `e7c127d8` (merge
`45441805b90fca1bab53f4fd999453bfaef6e665`); `bb66ed0e` was merged into PR3
at `420c8b1f` (followed by timer-expiry cleanup fix `445e47cd`) and propagated
up the stack/integration.
Integrated source: `feat/systemone-m04-hip` at
`a350d60ca26c29a3ffd3c93abc26f4b0d274c149`.

`git merge-tree --write-tree origin/main feat/systemone-m04-hip` predicted
content conflicts in exactly two files: `serve/server.py` and
`src/qwen4/protocol.cpp`. The other overlapping files
(`CMakeLists.txt`, `cmake/sycl.cmake`, `src/ik2/ik2_main.cu`,
`src/qwen4/gpu_engine.cu`, `src/qwen4/gpu_engine.hpp`) auto-merged cleanly.
Resolution policy: **main's Memory Manager, worker-domain, batch-prefix and
auth behaviour always wins**; System One hooks are additive and active only
through the `decision` config block / `--decision` engine flag.

## Conflicts and resolutions

| File | Hunk | Main side | System One side | Resolution / rationale |
| --- | --- | --- | --- | --- |
| `serve/server.py` | `StrataEngine.__init__` signature and setup (conflict 1, old lines ~923–935) | Added keyword-only `*, memory=None` and `self._memory = memory` | Added `start_timeout_s: float | None = None`, updated docstring, `self._abort_start_requested = False` guard | Kept both: signature is `(..., start=True, start_timeout_s=None, *, memory=None)`; both `self._memory` and `_abort_start_requested` are initialised. `memory` stays keyword-only and `start_timeout_s` defaults to `None` so the generative engine keeps its old unbounded start. |
| `serve/server.py` | `StrataEngine.__init__` pre-Popen setup (conflict 2, old lines ~976–993) | `memory.observe((exe, args, cwd, log, env))` snapshot block, then opens `self.log` | Validates `start_timeout_s`; sets `self.log = subprocess.DEVNULL` and performs an early abort check before opening the real log | Kept main's `memory.observe` block unchanged first, then System One's validation/abort handling. Memory observation still runs on every configured launch; timeout validation and abort check only affect the decision engine's bounded start. |
| `serve/server.py` | `StrataEngine.__init__` post-Popen READY wait (conflict 3, old lines ~1009–1091) | Extracted `_read_ready()` with batch-prefix ambiguity checks; `_batch_grant.confirm(...)` and strict `"engine did not confirm the requested batch prefix policy"` cleanup | Added abort checks around `Popen`, `threading.Timer` start deadline, timeout kill, and `TimeoutError` | Kept main's `_read_ready()` and exact `_batch_grant.confirm` / `batch_prefix` policy logic. Wrapped the `_read_ready()` + confirm sequence in System One's optional timer; `TimeoutError` is propagated distinctly before the batch-policy exception handler, abort kills/closes before READY, and timer/log/loading cleanup always runs. Main's batch policy remains authoritative; with `start_timeout_s=None` the behaviour is main's. |
| `serve/server.py` | `StrataEngine.restart` (conflict 4, old lines ~1387–1391) | `self.__init__(*self.spawn, memory=self._memory)` | `self.__init__(*self.spawn, start_timeout_s=start_timeout_s)` | Combined to `self.__init__(*self.spawn, start_timeout_s=start_timeout_s, memory=self._memory)`. Main's `_worker_env` failure handling, System One's `_preserve_routing` and `_abort_start_requested` reset are all retained. |
| `serve/server.py` | `main()` config/startup block (conflict 5, old lines ~7429–7444) | `TINTERO_WORKER_DOMAIN` validation against `--api-key`/config key, then `a.api_key` default from `MAYA_API_KEY` | Parses `cfg["decision"]` through `decision_config`, initialises `decision_engine`/`decision_manager` | Kept main's domain/key validation and key default verbatim, then added the optional `decision` parsing after it. `decision_config` only runs when a `decision` block exists; no decision engine is created without it. |
| `src/qwen4/protocol.cpp` | Top includes (old line ~15) | Added `#include "../prefix_identity.hpp"` (scoped disk prefix profiles) | Added `#include "../systemone/score_session.hpp"` | Kept both includes; both are used by the merged file. |

### Auto-merged hooks checked for additive behaviour

- `StrataEngine.route_score_lines` defaults to `False`; `_SCORE_TAGGED`
  (`SL`/`SDONE`/`SERR`) routing runs only when a decision engine sets it. The
  generative `GEN` routing and main's `BatchGrant`/`WorkerEnvironment`
  behaviour are unchanged.
- `Service` fields (`systemone_registry`, `systemone_backends`, admission
  semaphore) and the `/v1/systemone` route are additive; `/v1/models` appends
  decision entries only when configured.
- `main()` keeps main's `worker_env(cfg, api_key, tok, template)`,
  `memory_launch_options`/`Observer` shadow path, `--api-key` resolution and
  worker-domain checks; the decision stack starts separately only when
  `decision` is configured, and shutdown closes `decision_manager` /
  `decision_engine` in addition to the generative engine.
- `serve/memory/*`, `serve/prefix_scope.py`, and all other Memory Manager files
  are untouched.
- `CMakeLists.txt` (HIP/CUDA build path) adds `src/systemone/score_session.cpp`
  to `qwen4_sources` and registers the `systemone_score_session_test` target;
  `cmake/sycl.cmake` (SYCL path, separate because CMakeLists returns early for
  SYCL) adds `src/sycl/score_engine.cpp` + `src/systemone/score_session.cpp`,
  registers `systemone_score_session_test` and `sycl_score`, and (PR4's dense
  qwen35 slice) adds the `sycl_qwen35` ctest wrapper running
  `tools/qwen35_sycl_parity.py` in narrow synthetic F32 mode.
- `src/ik2/ik2_main.cu`, `src/qwen4/gpu_engine.cu` and
  `src/qwen4/gpu_engine.hpp` keep main's changes and add System One's
  `--decision` flag and `ablate_enabled()` / `active_lora_generation()`
  getters; no main behaviour was removed.

## Origin/main `bb66ed0e` (PR #340 mini-memory-apply) merge into PR3

`git merge-tree --write-tree origin/main feat/systemone-pr3-endpoint` predicted
one conflict, in `serve/server.py`. `origin/main` (`bb66ed0e`, containing
#340 commits `d8f94087` and `d970f535`) was merged into PR3 by
`420c8b1f`; no rebase/amend was used. Auto-merged #340 files:
`docs/ADAPTIVE-MEMORY.md`, `docs/DOCTOR.md`, `serve/memory/launch.py`,
`serve/memory/profile.py`, `serve/test_memory_launch.py`,
`serve/test_memory_observation.py`.

| File | Hunk | #340 side | System One side | Resolution / rationale |
| --- | --- | --- | --- | --- |
| `serve/server.py` | class attrs / `__init__` signature | `_supervisor`, `_managed_batch`, keyword-only `memory=None, supervisor=None` | `route_score_lines`, `start_timeout_s`, `_abort_start_requested` guard | Combined: `start_timeout_s` before `*`, keyword-only `memory`/`supervisor`; class attrs and all instance state initialized. |
| `serve/server.py` | `__init__` setup | `self._supervisor = supervisor`, supervisor validation (`_worker_env`/`_batch_grant`) | pre-Popen abort check, `_abort_start_requested` default | Kept both; supervisor validation unchanged, abort flag set safely. |
| `serve/server.py` | startup/READY wait | `_start_worker(env)` with supervisor.start/publish, `_publish_ready`, `_read_ready(source, info, candidate)` tuple return | post-Popen abort check, `threading.Timer` `start_timeout_s`, recheck after `BatchGrant.confirm`, `TimeoutError` kill/close cleanup | Kept #340 `_start_worker`/`_publish_ready`/supervisor path; moved System One timer/abort/recheck/cleanup into `_start_worker`, preserving #340 batch/ambiguity checks and supervisor handshake. `start_timeout_s` now stored per launch and applied around the READY/confirm window. |
| `serve/server.py` | `abort_start`/`cleanup_start` | supervisor lifecycle cancel + `cleanup_start()` | `_abort_start_requested = True` and kill/wait | Combined: sets `_abort_start_requested`, keeps supervisor cancel/state reset, then calls `cleanup_start()`; #340 cleanup_start retained. |
| `serve/server.py` | `restart` | `self.__init__(*self.spawn, memory=self._memory, supervisor=self._supervisor)`; supervisor restart geometry/reader handling | `start_timeout_s=start_timeout_s`; preserve routing and abort reset | Combined to pass `start_timeout_s`, `memory` and `supervisor`; preserved routing, supervisor geometry/reader rollback and failure cleanup. |
| `serve/server.py` | `main()` startup | `memory_launch_options` (`apply`/`shadow`/`off`), apply domain validation, launch_options passed to StrataEngine | `decision` config parsing, separate decision stack startup/shutdown | Kept #340 apply validation and launch_options beside `decision_config`; generative engine gets #340 launch_options, decision engine remains separate with System One env/limits; both shutdown paths retained. |
| `serve/test_systemone_http.py` | start-failure tests | `_read_ready` now takes `(source, info, candidate)` and returns metadata tuple | tests patched old `(self)` signature/return int | Updated fake `_read_ready` shims to accept `*args, **kwargs` and return `({}, ctx, multi, stop, wrap)`; all 76 PR3 HTTP tests pass. |

Merge-tree checks against `origin/main` `bb66ed0e`: **PR1a, PR1b, PR2, PR4,
PR5, PR6a, PR6b, PR6c are CLEAN** and were deliberately left on `e7c127d8`
(no conflicting files). PR3 `445e47cd` carries `bb66ed0e` (merge `420c8b1f`)
plus the timeout-cleanup restriction; propagated via `stack/pr7-base`
`af5756a8`, PR7 `b2c96783`, PR8 `1009ea7a`, PR9 `760b77ce`, and integration
merges `1f6a19d8` (PR8) / `b2fa3ff2` (PR9) / `c6f10f71` (PR0 docs).
Validation after the merge: PR3 HTTP tests `77 OK`; #340 memory tests
(`test_memory_launch`, `test_memory_observation`) `37 OK`; full serve suite
`1146 tests OK (skipped=25)`.
Follow-up fix `445e47cd`: `except TimeoutError` cleanup in `_start_worker`
runs only when `timed_out.is_set()`; a non-timer `TimeoutError` follows the
generic #340 exception path (including manual-grant wrapping), covered by a
new non-decision generic-path test.

**Memory apply + System One:** `--experimental-memory apply` applies only to
the generative Mini worker through `memory_launch_options`; the separate
System One decision engine does not take #340's memory lease. Its VRAM is
only accounted for when the Mini worker plans if the decision engine is
already running at that time. Do not run the apply worker and the decision
engine on the same GPU without explicit headroom (or use separate GPUs).

## Review fixes and stack (SO-M06a follow-up)

The architecture review fixes were applied as new commits on the owning PR
branches (no amended commits, no push/PR): PR1 split into PR1a/PR1b with
`native_backend.py` + test in PR2; PR2 removes the dead `active_lora` and
corrects `Q4_K_M` acceptance docs; PR3 strips generative worker identity from
the decision engine, hardens start timeout cleanup/rechecks, reads/validates
bodies with a timeout before admission, returns generic `engine_error` text
with server-side logging, adds auth parity tests, updates API docs and removes
the dead abort-log close; PR4 adds the `sycl_qwen35` ctest wrapper; PR6 split
into PR6a/6b/6c with `.gitattributes`, trimmed `REFERENCES.md`, updated Q4KM
status and guarded tooling tests. `DECIDER_MODEL` fallback moved from the
generic registry to the adapter, `CONTRACT.md` no longer forward-references
API.md, and `INTEGRATION.md`/`PR-PLAN.md` live in the tiny docs PR
(`feat/systemone-pr0-docs`). The stack and exact branch shas are in
`PR-PLAN.md`.

## Validation (final split stack)

- Serve suite (integration branch):
  `/mnt/pny/Modelos/systemone-ref/venv-m02a-clean/bin/python -m unittest discover -s serve -p 'test_*.py' -t .`
  → `Ran 1120 tests ... OK (skipped=25)`.
- Memory tests:
  `/mnt/pny/Modelos/systemone-ref/venv-m02a-clean/bin/python -m unittest discover -s serve -p 'test_memory*.py' -t .`
  → `Ran 101 tests ... OK`.
- Reference gate self-tests:
  `PYTHONPATH=tools/systemone /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python -m unittest discover -s tools/systemone -p "test_diff.py" -v`
  → `Ran 49 tests ... OK` (all 49 run on the split PR6c stack).
- HIP compile-only (gfx1201, target `tintero` + `systemone_score_session_test`,
  no R9700 use): configure/build succeeded;
  `systemone_score_session_test` → `systemone score_session tests passed`.
- SYCL build: configured with `icpx`, `-DTINTERO_ENABLE_SYCL=ON`,
  `-DTINTERO_BUILD_TESTS=ON`, `-DPython3_EXECUTABLE=/mnt/pny/Modelos/systemone-ref/venv-m02a-clean/bin/python`,
  built `tintero-qwen4-sycl`, `tintero-sycl-check` and
  `systemone_score_session_test` → succeeded.
- B50 tests (`flock /tmp/tintero-b50.lock`,
  `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`, R9700 untouched):
  `ctest --test-dir /tmp/opencode/build-sycl-m06b --output-on-failure` →
  `100% tests passed, 0 tests failed out of 6` (`sycl_projection`,
  `systemone_score_session_test`, `sycl_gguf`, `sycl_qwen4`, `sycl_qwen35`,
  `sycl_score`; 29.26 s). Explicit
  `tests/sycl_score_smoke.py /tmp/opencode/build-sycl-m06b/tintero-qwen4-sycl`
  on the B50 → `ALL PASS` (exit 0).

## PR8/PR9 follow-up

PR8 (`feat/systemone-pr8-perf`, current tip
`1009ea7abbb9d2740c6987dcb34af08060732e95`) was cherry-picked from the four
`feat/systemone-m06-perf` commits, then received AUDITOR fixes in `b4af9aeb`,
SENTINEL fixes in `3e443787`, doc nit `ddbccd30`, the `bb66ed0e` propagation
merge `33667204`, and the PR3 timer-expiry fix propagation merge `1009ea7a`.
PR9 (`feat/systemone-pr9-docs`, current tip
`760b77ce622921c556a883e4d597fe9067f78f8f`) adds `USER_GUIDE.md` +
`ARCHITECTURE.md`, AUDITOR fixes (`e7a36951`), strict-enablement docs
(`0a2fa6ce`), doc nits (`64630ec5`), the `bb66ed0e` propagation merge
`9c046463` and memory-lease warning `760b77ce`. PR6c's Q4KM citation fix
(`8e42185a`) was propagated through `stack/pr7-base` (`226fbf6f`), PR7
(`ef2c13a3`), PR8, PR9 and integration.
PR0's `PR-PLAN.md` marks PR8/PR9 created.
Final rerun on the combined branch (after the `bb66ed0e` merge and PR3
timer-expiry fix): serve suite `1146 tests OK (skipped=25)`, #340 memory
tests (`test_memory_launch`, `test_memory_observation`) `37 OK`, PR3 HTTP
tests `77 OK`. Earlier profiling checks remain:
`test_diff.py` `49 tests OK`, parser unit test OK, HIP gfx1201 compile with
ROCTx OFF and ON succeed (`systemone_score_session_test` CPU pass; default
binary has no direct `libroctx64` NEEDED entry), SYCL build succeeded, B50
ctest `7/7 passed` (including `systemone_score_session_profile_test`; 28.23 s),
`sycl_score_smoke.py` `ALL PASS` both unset and with `TINTERO_SCORE_PROFILE=1`.
`req_end path=error` confirmed on injected error with profiling on; `=0`/
`true` behave as unset. With `TINTERO_SCORE_PROFILE` unset, pre-PR8 vs PR8
SYCL binaries produced identical CLI/serve output (timings normalized), stderr
and logits bytes with no `SPROF`; `=1` keeps stdout identical and emits
`SPROF` only on stderr; `=0` behaves as unset.
