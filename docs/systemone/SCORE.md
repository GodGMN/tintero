# System One native `SCORE` command (SO-M02b, contract v2)

Status: CUDA/HIP implementation for Decider/Qwen35 and generic causal models.
This document describes the engine side (`src/systemone/` plus the
`--decision`/`SCORE` branch in `src/qwen4/protocol.cpp`) and the standalone
Python client (`serve/systemone/native_backend.py`).  The wire contract itself
is `docs/systemone/CONTRACT.md` and `serve/systemone/wire.py`.

## 1. Enablement and INFO

`--decision` is opt-in:

- Without it the engine behaves as before (`INFO`, `READY`, `GEN`/`GENI`,
  LoRA, grammar, images, batching, parking and the prefix archive unchanged).
  The only addition is that a `SCORE` line is answered with exactly one line
  `SERR <rid> decision_disabled SCORE requires --decision` (rid `0` when the
  rid cannot be parsed), with no `ERR`/`DONE`.  This works on both the single
  `Session::respond` serve path and the batched reader path.
- With it, `INFO` appends exactly:
  ` decision=1 score_v=2 score_max_rows=512 score_max_slots=4096 score_max_candidates=1024`
  and nothing else in `INFO` changes.

`--decision` is parsed by `src/ik2/ik2_main.cu` and forwarded to
`qwen4::run()`.  It is a serve-mode feature (`GEN`/`GENI` keep working).  On
any architecture other than native `qwen4exp`/`qwen35` (e.g. `nemochonk`,
`inkling2`), `--decision` is rejected at startup with
`--decision is only supported for native qwen4exp/qwen35 models` instead of
being silently ignored.  `--decision` combined with a startup LoRA adapter
(`--lora`) is also rejected at startup with
`--decision requires a base model without startup --lora (use live LoRA instead)`:
a startup adapter is loaded as `Weights::startup_lora` and selected by
generation 0, so there is no genuine base-weights binding to select around
SCORE (contract §5.9).  Without `--decision`, startup LoRA behaviour is
unchanged.  Runtime LoRA (per-GEN adapters via `TINTERO_QWEN4_LIVE_LORA=1`)
remains usable with `--decision`; on both the GPU and CPU-reference paths
SCORE selects base generation 0 for scoring and restores the active generation
afterwards.

Limits (enforced before touching the model, `SERR invalid_request`):

| field | meaning |
| --- | --- |
| `score_max_rows` | maximum number of `row=` entries in one request (512) |
| `score_max_slots` | maximum total `(row, slot)` pairs in one request (4096) |
| `score_max_candidates` | maximum candidate ids in any one slot (1024) |

## 2. Wire format (v2 summary)

```
→ SCORE rid=<digits> v=2 prefix=<ids|-> row=<slots>/<candidates>/<suffix|-> [row=...]
← SL <rid> <row> <k> <logit>,<logit>,...   rows ascending, then k ascending
← SDONE <rid> rows=<n> prefix_tokens=<n> row_tokens=<n> prefill_ms=<f> rows_ms=<f>
← SERR <rid> <code> <message>
```

- `rid` is `[0-9]{1,18}`; `NativeBackend` takes every rid from
  `ScoreTransport.next_rid()` and `StdioTransport` implements it with a
  counter.  Unknown or repeated keys, `v != 2`, token ids `>= vocab`, empty
  candidate lists, fewer/more candidate lists than slots, slots outside
  `0..total-1` or slots that are not **strictly increasing** are rejected
  with `invalid_request`.
- `prefix` and `suffix` use `-` for the empty list.  Rows longer than the
  engine context (`prefix + suffix > ctx`) return `too_long`.
- `SL`'s `<k>` is the 0-based index of the slot **within the row**, not the
  absolute position; logits are in that slot's `candidates` order and written
  as C `%a` of the float promoted to double (bit-exact through
  `float.fromhex`).  Non-finite logits are `engine_error`.
- `SL` lines and `SERR` are produced only after all requested logits have been
  computed.  The engine therefore emits either all `SL` lines plus `SDONE`, or
  a single `SERR` (zero `SL` lines before `SERR`; v2 permits an engine to send
  partial `SL` lines first, but this implementation does not).
- `SDONE` reports `prefix_tokens = len(prefix)`, `row_tokens = sum of suffix
  lengths`, and wall times for the shared-prefix phase and row phase.
  On the recompute (no-snapshot) path `prefill_ms` is 0 and `rows_ms` covers
  the per-row full recomputation.

`NativeBackend` refuses to start unless `engine_info()` has string values
`decision == "1"` and `score_v == "2"`, takes `max_context` from `ctx=`, and
maps errors as: `too_long` → `StateTooLong` (413), `invalid_request` →
`InvalidRequest` (400), `decision_disabled` → `ModelNotLoaded` (503), any
other `WireError`, `TimeoutError`, `OSError` or `RuntimeError` →
`EngineError` (500).

`NativeBackend` holds no lock around `score()`: the transport owns
serialization and the whole-wait timeout.  `StdioTransport` spawns
`<engine> --serve --decision ...`, serializes calls with a lock whose
acquisition is bounded by the remaining deadline, bounds the whole score wait
(including the request write, using non-blocking `select` writes on stdin) with
`timeout` (default 600 s, raises `TimeoutError`), and abandons a
timed-out/given-up rid by draining and discarding its lines up to its
`SDONE`/`SERR` so later calls cannot see stale responses.  A closed stdout
sets a persistent end-of-stream marker so later calls fail immediately rather
than waiting for the timeout.

## 3. Engine interface (`src/systemone/score_session.hpp`)

`score_session.{hpp,cpp}` contains no CUDA/HIP/SYCL headers so SO-M05b can
reuse it for SYCL:

```cpp
class ScoreEngine {
public:
    virtual bool supports_snapshot() const = 0;
    virtual void reset() = 0;
    virtual void prefill(const int* tokens, int count, bool want_logits) = 0;
    virtual const std::vector<float>& read_logits() const = 0;
    virtual void save_state() = 0;
    virtual void restore_state() = 0;
};
```

`ScoreSession` parses/validates the `SCORE` line, drives this interface,
gathers candidate logits from the full float32 output row and formats
`SL`/`SDONE`/`SERR`.

- **CUDA/HIP (`GpuScoreEngine` in `protocol.cpp`, snapshot path)**:
  `reset()`, `prefill_chunk(..., logits=true, compact=nullptr)` uses the full
  output head (no top-20, bitplane or head-proxy shortcut), and
  `download_last_logits_row()` is used if a chunk did not return the full row.
  `save_state()` snapshots the recurrent/PLE buffers with
  `GpuModel::save_window_state(pos)`; `restore_state()` calls
  `restore_window_state(pos, state)`.  KV rows are append-only and remain in
  the active sequence, so restoring the per-sequence prefix state is enough to
  give every row an independent causal sequence.  A prefix is prefilled once
  (split only at requested slots that lie inside the prefix) and restored for
  every row; each row's suffix is prefilled in segments ending at its slots.
  Slots inside the prefix are captured once during the prefix pass, because
  causality makes them independent of the suffix and row.
- **CPU reference (`CpuScoreEngine`, `TINTERO_QWEN4_CPU_REF=1`)**:
  `supports_snapshot()` is false; `ScoreSession` resets and recomputes every
  full row, splitting at its slots.  With the CPU FP32 model this is
  bit-identical to a cold full-row evaluation.
- No sampling, temperature, penalties, grammar, LoRA, ablation, system_prefix
  or MTP/draft proposals are applied to SCORE logits.  One row is evaluated at
  a time.

### Benchmark-only knob: `TINTERO_SCORE_NO_SNAPSHOT=1`

The HIP/CUDA `GpuScoreEngine` normally reuses the shared-prefix snapshot
(`supports_snapshot() == true`).  For SO-M04 measurements only, setting
`TINTERO_SCORE_NO_SNAPSHOT=1` at engine startup disables that reuse so every
row is recomputed from `reset()` over the full `prefix + suffix` sequence,
exactly like the SYCL recompute path.  It is read once at startup.  With
`--decision` on, `INFO` appends exactly ` score_snapshot=0` when set; when
unset (the default) `INFO` and `READY` are byte-identical to before
(`decision=1 score_v=2...` only, with no `score_snapshot=` field).  Without
`--decision`, `INFO` stays byte-identical even if the env is set.  This knob is
test/benchmark-only: it is not part of the SCORE contract and is not used in
production.

## 4. GEN isolation (contract §5.9/§5.10)

SCORE is processed between scheduler turns and in phase 1 runs **exclusively**
(no interleaving with an active `GEN` decode step; the engine runs one SCORE
at a time).  On the single serve path `ik2_metal::serve` already processes one
command at a time; the batched path queues SCORE and runs it only when no GEN
job is active (every active GEN has run to completion), on slot 0.  Batched
fairness in both directions:

- While `score_pending` is non-empty, no new GEN job is admitted; every active
  GEN job runs to completion (not merely to the end of a scheduler turn or
  decode step), then SCORE runs (so a GEN flood cannot starve SCORE).
- At most one SCORE runs per outer scheduler iteration; after it, queued GENs
  may be admitted before the next SCORE, so a SCORE flood cannot starve GENs.
- Without `--decision`, `decision_disabled` is answered immediately by the
  batched reader thread, without waiting for active GEN jobs.

**Phase-1 latency trade-off:** in batched serve mode a queued SCORE does not
preempt active GEN requests.  It waits for **every** active GEN request to run
to completion (not just to finish its current scheduler turn/step), and while
`score_pending` is non-empty admission of new GENs stalls.  Therefore SCORE
latency is bounded by the longest running GEN request plus SCORE's own work,
and GEN admission stalls behind a pending SCORE.  This interacts with the
SO-M03 transport timeout: the transport's whole-wait timeout (in
`StdioTransport`, `timeout`, default 600 s) must exceed the longest active GEN
request plus the SCORE execution time.  If it expires first, `NativeBackend`
maps it to `engine_error` 500 even though the engine is healthy and will still
answer later; v2 has no SCORE cancellation, so the transport must drain and
discard the abandoned rid.  `StdioTransport` also re-checks the remaining
deadline after acquiring its serialization lock and raises `TimeoutError`
without writing if the wait already consumed it.  For predictable decision
latency, run decision scoring on a **dedicated decision engine** (the server
has a separate decision engine process started with `--decision`) rather than
sharing one engine with generative traffic; with a shared engine SCORE tail
latency includes the longest queued/active GEN request.

Before touching the model, `Session::capture_gen_state` records the active
GEN conversation's:

- live position and `save_window_state()` recurrent/PLE/draft buffers,
- all KV rows `[0, pos)` via `GpuModel::download_rows`,
- both device prompt checkpoints when present (including the live-LoRA prefix
  archive's resident variant), via `read-only snapshot_prefix`,
- the actual GPU ablation flag (`GpuModel::ablate_enabled()`) and live LoRA
  generation (`GpuModel::active_lora_generation()`), not session bookkeeping.

Capture is skipped when no conversation is live (`position() == 0` and no
device checkpoints): 0 bytes and no D2H copies, which also covers the first
SCORE after startup.  Otherwise capture costs host RAM equal to the recurrent/
PLE state buffer + all live KV rows `[0, pos)` + the checkpoint snapshot
(prefix state + KV rows up to the prompt end).  For the Decider 2B Q8_0 model
with a 3000-token live conversation (`--max-context 3164`), the trace
(`TINTERO_QWEN4_SCORE_TRACE=1`, test/diagnostic only) measured **135,659,520
bytes** total: 20,643,840 state + 36,864,000 live KV + 78,151,680 checkpoints;
a fresh SCORE with no live conversation captured **0 bytes**.

SCORE forces base weights whenever it runs: `set_ablate(false)` is called
unconditionally (the actual GPU flag is queried first and restored
afterwards), and generation 0 is selected if a live LoRA generation is
active, restoring it afterwards.  This also fixes stale `ablate=true` left on
a batched slot whose resident session was forgotten or parked.

After SCORE, `restore_gen_state` uploads the KV rows and live state back via
`import_prefix(live)` followed by a direct `restore_prefix(PromptEnd)` seek
(no zero-token prefill padding), then re-imports the saved checkpoints
byte-for-byte (positions and data).  It never allocates or changes the number
of conversation slots, never calls the conversation parking/eviction store
(`PrefixStore`), never reads or writes the persistent prefix archive, and
leaves `Session::prefix`, system-prefix snapshots, parking store entries and
`saved_prefixes` bookkeeping untouched.  A later GEN therefore reuses its own
checkpoints with identical reuse counts, tokens and step logits, and cannot
restore SCORE state as its prompt.  A failed restore is never swallowed: if
`restore_gen_state` throws (e.g. OOM while regrowing elastic KV), the engine
invalidates all GEN reuse state (`prefix = {}`, `resident_prefix.reset()`,
`saved_prefixes.clear()`, `gpu_model->forget_prefix()`, `reset_model()` so the
live turn is not resumable), logs
`qwen4: SCORE restore failed: ...; invalidated GEN prompt reuse state` to
stderr, and answers one `SERR ... engine_error`.  The test-only environment
variable `TINTERO_QWEN4_SCORE_FAIL_RESTORE=1` injects this failure; it is off
by default.

On the CPU reference path there is no persistent GEN state: `Model::reset()`
is called at the start of every CPU GEN request.

SCORE logits can differ by about `1e-6` between single-session and batched
serve modes (scheduler/slot execution shape); each mode is deterministic.

## 5. Numeric tolerance

Splitting a row at slot boundaries changes the prefill chunk shapes on the
GPU, so SCORE logits are mathematically the same as a cold full-row prefill
but not necessarily bit-identical.  On the synthetic qwen35 model
(`tools/qwen35_gpu_parity.py:build_mini_qwen35`, vocab 128, random weights,
`TINTERO_QWEN4_PREFILL_CHUNK=16`) the measured differences across the covered
cases (empty prefix, empty suffix, many rows, several slots per row, slot 0,
last slot, prefix > one chunk, row at the context limit) are:

- SCORE vs cold GEN-path full-row GPU logits: max `|Δlogit|` up to `6.74e-2`
  (worst case is the many-rows random model; most cases are `0` to `8e-3`).
- SCORE vs FP32 host reference (`TINTERO_QWEN4_CPU_REF=1`): max `|Δlogit|` up
  to `2.72e-2`.
- CPU-reference SCORE vs CPU-reference cold full-row: **bit-identical**.
- Determinism: repeated SCORE and SCORE across an engine restart are
  bit-identical.

`tools/systemone/score_check.py` uses 0.1 as the acceptance bound for these
random synthetic models; the measured table is re-run with the standard
commands in §6.

Restore cost after a 3000-token GEN (temporary benchmark script, Decider Q8_0
`--max-context 3164`, SCORE rows shorter than the live position, wall time
from write to `SDONE`): before the direct-seek fix `471.14 ms` wall
(`rows_ms=35.4 ms`, the remainder was the zero-token pad prefill); after the
fix `124.53 ms` wall / `35.87 ms` rows (trace run `120.63 ms` wall /
`35.48 ms` rows).

## 6. Tooling and tests

- `tools/systemone/score_check.py ENGINE [MODEL]`: builds a temporary
  synthetic qwen35 model if `MODEL` is omitted, and checks GPU/CPU-reference
  cold parity, determinism, SERR codes and recovery.  By default it uses
  `--context 256 --cold-context 512` and `TINTERO_QWEN4_PREFILL_CHUNK=16`.
  Run it under `flock /tmp/tintero-r9700.lock` with
  `ROCR_VISIBLE_DEVICES=GPU-2efd8f23eda6409f` on the R9700.
- `serve/test_systemone_native_backend.py`: pure Python/stdio tests for
  `NativeBackend` and `StdioTransport` (v2 refusal, string INFO values,
  `next_rid`, error mapping, timeout/drain, `_abandon` drain, persistent
  end-of-stream, concurrency); no engine needed.
- `serve/test_systemone_native_engine.py`: integration tests against a real
  engine+model (`TINTERO_SYSTEMONE_ENGINE`, `TINTERO_SYSTEMONE_MODEL`,
  optional `TINTERO_SYSTEMONE_CTX/BACKEND/DEVICE`); skipped otherwise.
- `serve/test_systemone_native_isolation.py`: no-SCORE control vs
  SCORE-interleaved runs comparing tokens, prompt-logit dump SHA-256 and
  reuse counts for prefix checkpoints, batch parking/restore, MTP, live LoRA,
  failed-restore invalidation and stale ablation.  Interleaved SCORE requests
  use a different prefix and one row shorter and one row longer than the GEN
  live position (`TINTERO_SYSTEMONE_ENGINE` required; builds synthetic
  models; the ablation test uses the pinned Decider Q8_0 file).
- `serve/test_systemone_native_batch.py`: batched fairness in both
  directions, immediate `decision_disabled` while a GEN is active, and
  `--decision` rejection on other architectures.
- `tests/systemone_score_session_test.cpp` (C++ test target
  `systemone_score_session_test`): `handle_score_line` surface for SO-M05b
  (snapshot and recompute engines, SL ordering/values, SERR cases, engine
  error, formatting).

## 7. SYCL backend (SO-M05b)

`tintero-qwen4-sycl` (`src/sycl/`) implements the same contract v2 wire
surface for dense `qwen35` models without any GPU headers in `src/systemone/`.
Decider 2B **Q8_0** is the preferred configuration. **Q4_K_M is supported and
accepted against the pinned dequant-F32 oracle on both SYCL B50 and HIP R9700
under `calibrated-v2`**; its quality cost against Q8_0 (89/89/98% agreement
on cases-v1/options/teacher300) is reported separately in
`docs/systemone/Q4KM.md`.  The `SCORE` branch lives in
`Session::respond` in `src/sycl/main.cpp`, and the adapter
`qwen4::SyclScoreEngine` is in `src/sycl/score_engine.{hpp,cpp}` over the
generic `src/systemone/score_session.{hpp,cpp}`.

- `--decision` is opt-in and behaves as contract §3: without it `INFO` and
  `READY` are byte-identical to the `9f99c9a8` SYCL engine and every `SCORE`
  line (including malformed lines) gets exactly one
  `SERR <rid> decision_disabled SCORE requires --decision` line, with rid `0`
  when the rid cannot be parsed, never `ERR`/`DONE`.  With it `INFO` appends
  exactly ` decision=1 score_v=2 score_max_rows=512 score_max_slots=4096
  score_max_candidates=1024`; `READY` is unchanged (`READY <ctx> stop`).
- `SyclScoreEngine::supports_snapshot()` is **false** in phase 1.  Each row is
  recomputed from a clean `Model::reset()` over the full `prefix + suffix`
  sequence, split at the requested slot positions by `ScoreSession`.  Prior
  tokens advance through the normal SYCL prompt path (`Model::prefill`);
  the segment's last token is evaluated with the full float32 output head
  (`Model::step(token, true)` → `Weights::mul(output, hidden)`), never the
  greedy/top-k/head-proxy path.  No sampling, temperature, penalties,
  grammar, LoRA, ablation, system_prefix, MTP or draft is used; one row is
  evaluated at a time.  As in §2, `SDONE` reports `prefill_ms=0` and
  `rows_ms` covers all per-row full recomputations.
- The SYCL serve loop (`ik2_metal::serve`) executes one command at a time, so
  `SCORE` runs exclusively between commands and never interleaves with an
  active `GEN` decode step.  `GEN` resets the model at the start of each
  request; SYCL has no conversation slots, prefix checkpoint store or prefix
  archive, so `SCORE` cannot disturb `GEN` checkpoints or parking.  `GEN`
  tokens on the serve path, full logits on the CLI path are bit-identical with
  and without `--decision` and with interleaved `SCORE` requests (see
  `tools/systemone/sycl_gen_baseline.py`).
- No silent CPU fallback: the SO-M05a load-time refusal is unchanged.  On the
  B50 run with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` and no
  `--allow-host-layers`; the engine prints
  `SYCL Intel GPU Intel(R) Arc(TM) Pro B50 Graphics backend=level_zero ...`
  and `arch=qwen35 host_layers=0 host_layer_list=none host_calls=0
  allow_host_layers=0`.  `--scalar-reference` is the explicit host reference
  used only for correctness checks, never for B50 support.
- Deterministic: repeated requests, engine restarts, and the serial (no TBB)
  build produce bit-identical SCORE logits.
- Numeric precision: splitting a row at slot boundaries does not change the
  per-token arithmetic on the SYCL dense qwen35 path; on the synthetic model
  `tools/systemone/score_check.py --backend sycl` measured **bit-identical**
  SCORE vs cold SYCL full-row logits (max `|Δlogit| = 0` across all cases) and
  max `|Δlogit| <= 1.8e-5` vs the scalar host reference.

Tooling:

- `tools/systemone/score_check.py ENGINE --backend sycl [--engine-arg=...]`:
  builds the synthetic qwen35 model and checks cold SYCL parity, scalar
  reference parity, determinism/restart, SERR codes and recovery.
- `tools/systemone/sycl_gen_baseline.py record|check ...`: records/checks the
  `GEN` baseline: serve-path tokens (greedy and fixed-seed sampled GEN) and
  CLI-path per-step full logits, with/without `--decision` and with
  interleaved `SCORE` in serve mode.  The baseline recorded at `9f99c9a8` is
  `tests/fixtures/sycl-gen-baseline-9f99c9a8.json`.
- `tools/systemone/hip_gen_baseline.py`: re-records the HIP greedy `GEN`
  baseline (3 repeats) using the m04 replay method (CLI without `--decision`,
  `--max-context 128`, `TINTERO_QWEN4_MTP=0`: prompt `--gen 64` dump hash for
  step 1, then prompt + first token `--gen 1` dump hash for step 2).  The
  accepted baseline is
  `/mnt/pny/Modelos/systemone-ref/baseline/hip-gen-main-a7cc972d-m04.jsonl`.
  The older `hip-gen-36a19d58.jsonl` differs only on `hello` step 1
  (`c6360040...` vs `d6dfd522...`; tokens, step 2 and the other four prompts
  match).  Root-cause **hypothesis (not proven)**: the old baseline was
  recorded while the production Qwen4 service was resident on the R9700 (about
  2.9 GiB free) from the same source as main `a7cc972d`, so low-VRAM
  allocation/tiling/kernel-path differences may have changed the `hello`
  step-1 logits; re-recording main `a7cc972d` with the m04 replay method in an
  exclusive window gives `d6dfd522...`.
- `tools/systemone/native_records.py`: runs Decider cases through
  `handle_systemone` + `DeciderAdapter` + `NativeBackend` over the engine's
  SCORE transport and emits records in the `ref_decider` oracle JSONL format
  for `tools/systemone/diff.py --gate --profile calibrated-v2`.  Native
  records carry fresh provenance (`engine`, `engine_commit`, `device`,
  `backend`, native `model_file`/`model_sha256`, `config_sha256`, and
  `template_source` file+sha) with no inherited oracle/dtype/device fields.
- `tools/systemone/measure_score.py`: latency/throughput, VRAM (DRM fdinfo),
  RSS, engine SDONE prefill_ms/rows_ms and energy measurement for 1/8/16/32
  questions on short/long states (requires `venv-ref`).  Default states are
  distinct realistic teacher-case prefixes (~65 tokens short; ~1024 tokens with
  >=500 unique ids long); `--state-mode synthetic` keeps the old repeated
  phrase ("synthetic repeated phrase").  For amdgpu it reports "GPU package
  power (amdgpu PPT, power1_average), gross, not board power", the power1_cap
  >=95% flag, loaded idle before/after and net J/decision.
- `tests/sycl_score_smoke.py` (CTest `sycl_score`) wires the checks into the
  SYCL suite.

Run B50 commands with `flock /tmp/tintero-b50.lock env
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ...` after sourcing oneAPI
(`cmake -S . -B build-sycl -DCMAKE_CXX_COMPILER=icpx
-DTINTERO_ENABLE_SYCL=ON -DPython3_EXECUTABLE=...; cmake --build build-sycl
-j2`).

Decider preview (not SO-M04 acceptance).  Gate metric from
`tools/systemone/diff.py --gate --profile calibrated-v2` (branch
`chore/systemone-references` at `f837304b`; `diff.py` and
`tests/fixtures/systemone/gate-profiles.json` copied to a temp dir, run with
`venv-ref` because `diff.py` imports torch/decider), using the AUDITOR's
records in `/tmp/aud-m02b/decomp/` (`ref50.jsonl`,
`native-score.jsonl`, `native-cold.jsonl`; first 50 `cases-v1.jsonl`, ctx
4096, model sha `b89b9bed...`): everything passes the `calibrated-v2` gate
for both `native-score` and `native-cold`:

| comparison (row-max centering, each slot minus its max) | p50 | p95 | max | gate |
| --- | ---: | ---: | ---: | --- |
| snapshot SCORE vs oracle GGUF Q8_0 | 0.082618 | 0.174922 | 0.200477 | PASS (p95 <= 0.2, max <= 0.5) |
| cold native vs oracle GGUF Q8_0 | 0.082997 | 0.173803 | 0.200210 | PASS |
| snapshot SCORE vs cold native | 0.003233 | 0.006314 | 0.007915 | decomposition |
| matched-segmentation SCORE vs cold native | 0.000000 | 0.000000 | 0.000000 | 50/50 exact |

Both native-score and native-cold have 100% (50/50) served-choice agreement,
Δp/question mean `0.005272`/`0.005293`, p99 `0.014424`/`0.014411`, KL mean
`0.000142`/`0.000143`, 31/31 agreement in the >=0.3 margin bucket, 12/12 in
[0.1,0.3), 0 tie-break violations, and gate result PASS.  The ~0.17 p95 gap
to the oracle is native-vs-llama.cpp (cold native has the same gap), not
SCORE; the snapshot-vs-cold decomposition is <=0.008.  Prompt ids/slots
matched the oracle in all 50 cases; determinism on repeated cases was
bit-identical.
