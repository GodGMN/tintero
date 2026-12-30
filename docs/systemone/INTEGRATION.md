# System One integration onto current main (SO-M06a)

Local integration branch: `feat/systemone-m06-onmain`.
Base: `origin/main` at `e7c127d8fbe75c0f1d474468938475b26d40477e`
(Memory Manager series PRs #325–#339 already merged).
Integrated source: `feat/systemone-m04-hip` at
`a350d60ca26c29a3ffd3c93abc26f4b0d274c149`.
Merge commit: `45441805b90fca1bab53f4fd999453bfaef6e665` (initial merge;
documentation commit follows).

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
`ddbccd300edb718aea66a80a3a091aa4018ba5da`) was cherry-picked from the four
`feat/systemone-m06-perf` commits, then received AUDITOR fixes in `b4af9aeb`,
SENTINEL fixes in `3e443787`, and doc nit `ddbccd30`, and was folded into
`feat/systemone-m06-onmain` (initial merge `62e0c8cd`, auditor merge
`4b65b513`, SENTINEL merge `91192d42`, doc-nit merge `24005d57`). PR9
(`feat/systemone-pr9-docs`, current tip
`64630ec5361d05993e4e9b1153ae527b91935ffd`) adds `USER_GUIDE.md` +
`ARCHITECTURE.md`, AUDITOR fixes (`e7a36951`), strict-enablement docs
(`0a2fa6ce`) and doc nits (`64630ec5`), folded by merge `92f60b00`, auditor
merge `de3bbd3b`, SENTINEL merge `9e42910d` and doc-nit merge `87741b62`.
PR6c's Q4KM citation fix (`8e42185a`) was propagated through
`stack/pr7-base` (`22117872`), PR7 (`2e68e23b`), PR8, PR9 and integration.
PR0's `PR-PLAN.md` marks PR8/PR9 created.
Final rerun on the combined branch: serve suite `1120 tests OK (skipped=25)`,
`test_diff.py` `49 tests OK`, parser unit test OK, HIP gfx1201 compile with
ROCTx OFF and ON both succeed (`systemone_score_session_test` CPU pass; default
binary has no direct `libroctx64` NEEDED entry), SYCL build succeeded, B50
ctest `7/7 passed` (including `systemone_score_session_profile_test`; 28.23 s),
`sycl_score_smoke.py` `ALL PASS` both unset and with `TINTERO_SCORE_PROFILE=1`.
`req_end path=error` confirmed on injected error with profiling on; `=0`/
`true` behave as unset. With `TINTERO_SCORE_PROFILE` unset, pre-PR8 vs PR8
SYCL binaries produced identical CLI/serve output (timings normalized), stderr
and logits bytes with no `SPROF`; `=1` keeps stdout identical and emits
`SPROF` only on stderr; `=0` behaves as unset.
