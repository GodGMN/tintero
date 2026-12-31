# System One: contract between the API and the native engine (v2)

Status: **frozen** for SO-M02b, SO-M03 and SO-M05b. Changing anything here needs the architect's approval
and bumps `serve/systemone/wire.py:VERSION`.

v2 (after SENTINEL's contract review) replaces v1, which no engine or client ever implemented. Changes from v1:
`--decision`-off answers `SERR decision_disabled`; rids are digits, allocated by the transport
(`next_rid()`); slots strictly increasing and `SL` carries the slot index; `decode_score` raises only
`WireError`; the transport owns timeout, draining and serialization; `engine_info()` values are strings;
§5 names the shared engine state SCORE must not touch, and scopes the causal semantics.

## 1. Layers and file ownership

| Layer | Files | Owner |
| --- | --- | --- |
| Generic API core, adapters, `ScoreRequest` | `serve/systemone/{api,adapter,types,errors,limits,tokens,registry,backend,fake_backend}.py`, `adapters/` | SO-M02a (accepted). SO-M03 may extend `api.py`/`registry.py` only additively |
| Wire format and transport protocol | `serve/systemone/wire.py`, `serve/systemone/transport.py`, `serve/test_systemone_wire.py` | **Frozen** (this contract) |
| Native backend client | `serve/systemone/native_backend.py` (+ its tests) | SO-M02b |
| Engine side, CUDA/HIP | `src/systemone/*`, the `--decision`/`SCORE` branch in `src/qwen4/protocol.cpp`, CMake wiring | SO-M02b |
| Engine side, SYCL | the `SCORE` branch in `src/sycl/main.cpp` reusing `src/systemone/*` | SO-M05b |
| HTTP endpoint and server integration | `serve/server.py`, `serve/systemone/http.py`, endpoint docs | SO-M03 |

Nobody edits a file owned by another line. The generic core (`api.py`, `types.py`, `backend.py`, `wire.py`) never
names Decider, prompts, letters, temperatures or a model family.

## 2. Python backend interface

`DecisionBackend.score(ScoreRequest) -> logits[row][slot][candidate]`: raw float32 logits **before temperature**, in
`ScoreRow.candidate_ids[slot]` order. Slots are absolute positions in `prefix_ids + suffix_ids`, strictly
increasing within a row; for a causal backend (§5.8) the logit at slot `p` is the model output at position `p`
(the distribution of the token that would follow position `p`).

`describe()` returns at least `name`, `simulated`, `max_context`. `NativeBackend.describe()` also returns
`backend` (`hip`, `cuda`, `sycl`, `metal`), `device` (as the engine prints it), `engine` (INFO `engine=`), and the
model file sha256 when the caller provides it. `FakeBackend` stays test-only and is never the default of a
production registry.

`NativeBackend(transport: ScoreTransport, *, model_sha256: str | None = None)` (SO-M02b) talks to the engine only
through `serve/systemone/transport.py:ScoreTransport` (`engine_info()`, `next_rid()`, `score_lines(rid, line)`),
encodes with `wire.encode_score` and decodes with `wire.decode_score`.

- It refuses to start unless `engine_info()["decision"] == "1"` and `engine_info()["score_v"] == "2"`
  (values are strings; see `transport.py`), and takes `max_context` from INFO `ctx=`.
- It takes every rid from `transport.next_rid()`.
- Error mapping: `too_long` → `state_too_long` 413; `invalid_request` → `invalid_request` 400;
  `decision_disabled` → `model_not_loaded` 503; any other `WireError`, `TimeoutError`, `OSError` or
  `RuntimeError` → `engine_error` 500.

SO-M03 provides the `ScoreTransport` over the server's resident engine; SO-M02b provides a standalone stdio one.
The transport owns the score timeout, the draining of abandoned responses and the serialization of writes
(docstring of `score_lines`). v2 has no SCORE cancellation.

## 3. Engine flag and INFO

- `--decision` is opt-in. Without it the engine is otherwise unchanged: same INFO line, same `READY`, and every
  command that exists today behaves byte-for-byte as today. The only addition: a `SCORE` line is answered with
  exactly one line, `SERR <rid> decision_disabled <message>` (no `SL`, `SDONE`, `ERR` or `DONE`), on both the
  batched and the single serve paths. No existing client sends `SCORE`, so this changes nothing for them. If the
  rid cannot be parsed, the rid field is `0`.
- With it, the INFO line appends ` decision=1 score_v=2 score_max_rows=<n> score_max_slots=<n>
  score_max_candidates=<n>`; nothing else in INFO changes.
- `GEN`/`GENI` keep working in decision mode and must produce bit-identical tokens and logits to an engine without
  `--decision`, including when `SCORE` requests are interleaved between them (checked against
  the local `hip-gen-main-a7cc972d-m04.jsonl` GEN baseline, re-recorded from main `a7cc972d`
  with the m04 replay method: 3 repeats, CLI `--max-context 128`, `TINTERO_QWEN4_MTP=0`).
  The older `hip-gen-36a19d58.jsonl` differs only on the `hello` step-1 logits hash (`c6360040...` vs
  `d6dfd522...`; tokens, step 2 and the other four prompts match).  **Root-cause hypothesis (not proven):** the
  old baseline was recorded while the production Qwen4 service was resident on the R9700 (~2.9 GiB free), from the
  same source as main `a7cc972d`, so low-VRAM allocation/tiling/kernel-path differences may have changed the
  `hello` step-1 logits; the exclusive-window re-recording of main `a7cc972d` gives `d6dfd522...`.

## 4. `SCORE` wire format

Defined in `serve/systemone/wire.py` (executable spec) and repeated here:

```
→ SCORE rid=<rid> v=2 prefix=<ids|-> row=<slots>/<candidates>/<suffix|-> [row=...]
← SL <rid> <row> <k> <logit>,<logit>,...         one per (row, slot); k = slot index in the row
← SDONE <rid> rows=<n> prefix_tokens=<n> row_tokens=<n> prefill_ms=<f> rows_ms=<f>
← SERR <rid> <code> <message>                     instead of SDONE
```

- `rid`: decimal digits, `[0-9]{1,18}`, unique among all requests on the engine process (`GEN` included).
- `ids`: comma-separated token ids, `-` when empty. `slots`: absolute positions, strictly increasing.
  `candidates`: one id list per slot, lists separated by `;`.
- `SL` lines: rows ascending, then `k` ascending (`k` is 0-based, the slot's index within the row, not its
  position). Logits: float32 written with C `%a` of the value promoted to double (bit-exact through
  `float.fromhex`). Non-finite logits are an engine error.
- `SDONE`: `prefix_tokens` = `len(prefix)`; `row_tokens` = sum of the rows' suffix lengths; times in ms.
  The decoder checks `rows` only.
- `SERR` codes: `invalid_request` (parse error, `v` not `2`, repeated or unknown key, id ≥ vocab, slot out of
  range or not increasing, limits), `too_long` (prefix + suffix > engine context), `decision_disabled` (§3),
  `engine_error` (anything else). `SERR` may follow zero or more `SL` lines of the same rid; the client discards
  any partial logits. Nothing follows `SERR` for that rid, and the engine is then ready for the next command.
- No other line type is emitted for a `SCORE` rid. Unknown keys are rejected, not skipped: new fields need a new
  version.

## 5. Engine semantics (what `src/systemone` must guarantee)

1. Each row is an independent causal sequence `prefix + suffix` evaluated from a clean state. No state, KV or
   recurrent memory leaks between rows, between requests, or from/to `GEN` requests.
2. The prefix may be evaluated once and its state (KV + recurrent) restored for every row, or recomputed per row
   (accepted for SYCL in phase 1). Both must give the same logits as a cold evaluation of the full row within the
   backend's normal numeric tolerance; HIP/CUDA must use the snapshot path.
3. Logits come from the full output head in float32: no bitplane/head-proxy shortcut, no sampling, temperature,
   penalties, logit bias or grammar. No MTP/draft.
4. One row per forward pass at a time (Mapika's recommendation); batching rows is a later optimisation that must
   prove batch invariance.
5. Deterministic: the same request on the same build and device gives bit-identical logits.
6. No silent CPU fallback: the SYCL engine keeps the SO-M05a load-time refusal; HIP/CUDA run entirely on the GPU.
7. `SCORE` is processed between scheduler turns; in phase 1 it may run exclusively (no interleaving with an active
   `GEN` decode step), and must say so in its docs. The engine runs one `SCORE` at a time.
8. Items 1–7 and the "logit at position `p`" reading of §2 are the **causal** backend semantics. A backend for a
   non-causal model (e.g. LiquidAI d1 / `lfm3`) keeps the §4 grammar but defines its own row/slot readout,
   documents it, and declares it in `describe()`; that is a later contract extension, not part of phase 1.
9. `SCORE` runs on the base model only: it ignores and does not disturb LoRA state (no `select_lora` change
   visible to `GEN`), ablation modes (`ablate`, `TINTERO_QWEN4_*ABLATE*`), `system_prefix`, and MTP/draft state.
10. `SCORE` uses its own scratch state: it never allocates a conversation slot, evicts or parks conversations, or
    reads or writes the prefix checkpoint store or the persistent prefix archive. `GEN` conversations, their
    checkpoints and their parking are byte-for-byte unaffected by any number of `SCORE` requests.

## 6. Server integration (SO-M03)

- A decision model is configured separately from the generative model; the server starts its engine with
  `--decision` and builds a `NativeBackend` over that engine through a `ScoreTransport`.
- The server's line router gains `SL `, `SDONE ` and `SERR ` in its tagged (rid-routed) set, so a decision
  engine's lines reach the score transport's per-rid queue; `next_rid()` draws from the same counter as `GEN`
  rids.
- `POST /v1/systemone` → `serve/systemone/api.handle_systemone`. `GET /v1/models` lists decision models with their
  adapter `capabilities()` and backend `describe()`.
- Without a native backend the endpoint answers `503 model_not_loaded`. `FakeBackend` only appears in tests.
- Existing endpoints and presets are unchanged when no decision model is configured.


## 7. `SETSCORE` wire format v1 (phase 2, additive)

This section is additive to v2: the `SCORE` grammar and Decider path in §4 are
unchanged. A set-attention engine that is not causal in the `SCORE` sense uses
`SETSCORE v1`. The executable spec is `serve/systemone/wire_set.py`; the
backend-agnostic engine session and validation are `src/systemone/setscore_session.{hpp,cpp}`.
An adapter whose capability is `readout: "set"` is served through `backend.score_set()`
and `SETSCORE`; an adapter with the default `readout: "rows"` uses v2 `SCORE`.

### 7.1 Grammar

```
→ SETSCORE rid=<rid> v=1 prefix=<ids> set=<q_lens>/<slots>/<candidates>/<suffix> [set=...]
← SL <rid> <set> <k> <logit>,<logit>,...         one per (set, slot); sets ascending, then k ascending
← SDONE <rid> sets=<n> prefix_tokens=<n> set_tokens=<n> prefill_ms=<f> sets_ms=<f>
← SERR <rid> <code> <message>                    instead of SDONE
```

- `rid`: decimal digits, `[0-9]{1,18}`, unique among all requests on the engine
  process (`SCORE`, `SETSCORE` and `GEN` included).
- `prefix`, `suffix`: comma-separated non-negative token ids. `-` is accepted
  by the id-list parser as an empty list, but `prefix` must be non-empty and
  `q_lens` requires a non-empty suffix (positive lengths must sum to
  `len(suffix)`). The engine additionally rejects any token id `>= vocab`.
- `q_lens`: comma-separated positive integers; their count is the number of
  questions in the set and their sum is `len(suffix)`. They partition the
  suffix into question spans in order.
- `slots`: comma-separated absolute positions in `prefix + suffix`, strictly
  increasing. Every slot must be at or after `len(prefix)` and below
  `len(prefix) + len(suffix)` (no slot in the prefix). `candidates` is one
  non-empty comma-separated id list per slot, lists joined by `;`.
- Every question span must contain at least one slot and its last slot must be
  the span's last token (`len(prefix) + sum(q_lens[:q+1]) - 1`). A missing
  slot, a slot outside its span, or a last slot before the end of its span is
  `invalid_request`.
- Keys are order-independent; `rid`, `v` and `prefix` may appear once, `set`
  may repeat, and an unknown key, an empty value, a missing required key or a
  repeated `rid`/`v`/`prefix` is `invalid_request`. `v` must be `1`.
- `SL`: `<set>` is the 0-based set index and `<k>` is the 0-based slot index
  within that set (not the slot's absolute position). Logits are raw FP32
  values at the full output head, written as C99 hex floats (`%a` of the value
  promoted to double), in candidate order; non-finite logits are an engine
  error. Sets ascend, then `k` ascends; every requested `(set, slot)` is
  emitted exactly once.
- `SDONE`: `sets` = number of sets; `prefix_tokens` = `len(prefix)`;
  `set_tokens` = sum of the sets' suffix lengths; both times are milliseconds.
  The current session initialises `prefill_ms=0.0` and measures `sets_ms` over
  the set loop. The decoder requires all five fields, checks `sets` equals the
  request's set count, and rejects non-finite timing values.
- `SERR` codes (`ERROR_CODES` in `wire.py`): `invalid_request` (parse or
  structural validation failure, bad version, limits), `too_long` (prefix or
  a set's `prefix + suffix` exceeds engine context or the session token limit),
  `decision_disabled` (engine not started with `--decision`) and
  `engine_error` (any other engine failure). `SERR` may follow zero or more
  `SL` lines of the same rid; the client discards any partial logits. Nothing
  follows `SERR` and the engine is ready for the next command.

### 7.2 Decoder and session validation

`decode_set_score()` validates the same structural rules as `encode_set_score()`
and accepts only the exact `(set, k)` order, each line's candidate count, finite
float logits and one terminal `SDONE`. Any other line, a duplicate/missing
`SL`, a wrong count, a malformed or non-finite value, or end-of-response without
`SDONE` raises `WireError` (`engine_error`). An `SERR` for the same rid is
mapped to its code if it is in `ERROR_CODES`, otherwise to `engine_error`.
Lines of other rids are filtered out by the transport before decoding.

On the engine side, `setscore_error_rid()` picks the rid for an error line: the
only valid `rid=` value in the line if it occurs exactly once, otherwise `0`.
`parse_set_score_line()` validates the request before running any set and
`run_set_score()` returns `logits[set][slot_index][candidate_index]` with one
`SL` per slot; `handle_set_score_line()` emits all `SL` lines then `SDONE`, or
exactly one `SERR` on failure.

### 7.3 Session limits and engine interface

`SetLimits` defaults (`src/systemone/setscore_session.hpp`):

- `max_questions = 16` questions per set;
- `max_slots = 256` slots per set;
- `max_candidates = 1024` candidate ids per slot;
- `max_sets = 512` `set=` entries per request;
- `max_tokens = 128000` for `len(prefix) + len(suffix)` of one set.

The engine rejects `max_sets`, `max_questions`, `max_slots` and per-slot
`max_candidates` violations as `invalid_request` (the HTTP layer maps requests
over the advertised limits to `413 request_too_large` before calling the
engine). A prefix longer than `context`, or a set whose `prefix + suffix`
exceeds `context` or `limits.max_tokens`, is `too_long` (HTTP `413 state_too_long`).
The LFM3 engines clamp `limits.max_tokens` to `min(128000, ctx)` at startup.

`SetScoreEngine::score_set(rid, set_index, tokens, state_len, q_lens, slots,
candidate_ids, vocab, logits_out)` is called once per set with exactly
`tokens = prefix + suffix`, `state_len = len(prefix)` and must return raw FP32
candidate logits from the full tied output head for every slot, with no state
reused between calls. The session validates the returned slot count, candidate
count and finiteness; a failure becomes `SERR engine_error`.

### 7.4 INFO fields and discovery

An engine started with `--decision` that implements `SETSCORE` advertises in INFO:

```
decision=1 setscore_v=1 attention=set setscore_max_questions=<n>
setscore_max_slots=<n> setscore_max_candidates=<n> setscore_max_sets=<n>
setscore_max_tokens=<n>
```

Both LFM3 engines (`src/hip/lfm3_main.cpp`, `src/sycl/lfm3_main.cpp`) emit
`engine=lfm3-hip` or `engine=lfm3-sycl`, `engine_kind=lfm3`, `arch=lfm3`,
`gpus=1`, `ctx=<context>` and those fields; `setscore_max_tokens` is
`min(128000, ctx)`. A Decider engine advertises `score_v=2` only and is
unchanged; an engine may advertise either or both protocol versions.
`decision_protocol_supported()` accepts `decision=1` with `score_v=2` or
`setscore_v=1`. `NativeBackend` parses the `setscore_max_*` fields (missing
fields take the `SetLimits` defaults; present non-positive/non-digit values
fail closed as `engine_error`), reports `readout: "set"` and `set_limits` in
`describe()`, and raises `503 model_not_loaded` when `score_set()` is called on
an engine without `setscore_v=1` or `score()` on a SETSCORE-only engine.
`GET /v1/models` exposes those capabilities/adapter/backend descriptions per
model.
