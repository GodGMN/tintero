# System One User Guide

System One adds a structured-decision endpoint, `POST /v1/systemone`, to
Tintero. It supports TypeSafe / `decider-ai`-compatible choices, scores and
noul (yes/no) questions. Configure one model with a `decision` object or several with a
`decisions` array. The two settings are mutually exclusive. Each model runs in
its own resident engine with `--decision`. The generative model, its presets
and its existing endpoints remain unchanged.

If neither setting is present, `POST /v1/systemone` returns
`503 model_not_loaded` and `/v1/models` lists no decision models.
See [API.md](API.md) for the HTTP reference and [CONTRACT.md](CONTRACT.md)
for the engine protocols.

## 1. What System One is

System One takes a state (text, JSON object or JSON array) and a map of
questions. The selected model’s adapter plans rows for `SCORE` (Decider) or
question sets for `SETSCORE` (D1). It turns the engine’s float32 logits into
`answers[id]` objects with probabilities/confidence/certainty and
`x_tintero` metadata. `usage.output_tokens` is always `0` (no generation).
Supported question types for the Decider adapter are `choice`, `score` and
`noul` (`bool` is accepted as an alias); media fields are rejected (`API.md`
§Request). System One is not a chat/generation endpoint and does not use MTP,
sampling, temperature, penalties, grammar, LoRA or ablation (`SCORE.md` §3).

## 2. Enabling it

### Server configuration (`decision` block)

Add a separate `"decision"` object to the server config JSON (`API.md`
§Configuration):

```json
{
  "exe": "build/tintero",
  "args": ["--model", "models/Qwen4-35B-A3B-Q4_K_M.gguf", "--max-context", "8192"],
  "decision": {
    "model": "decider-2b",
    "adapter": "decider",
    "model_dir": "models/decider-2b-v12",
    "gguf": "models/decider-2b-v12-Q8_0.gguf",
    "args": ["--max-context", "32768"],
    "exe": "build/tintero",
    "cwd": ".",
    "gpu": 0,
    "timeout_s": 600,
    "max_requests": 16,
    "restart_failures": 3,
    "restart_backoff_s": 30,
    "start_timeout_s": 120,
    "limits": {
      "max_request_bytes": 4194304,
      "max_state_bytes": 4194304,
      "max_questions": 64,
      "max_rows": 512
    }
  }
}
```

Required fields are `model`, `adapter` (`"decider"`), `model_dir` for the
Decider adapter, and either `gguf` or `args`. Other `decision` fields are
documented in `API.md` §Configuration: `max_response_timeouts` (default 2
consecutive SCORE timeouts before the engine is killed/restarted), `env`
(explicit decision-engine environment; the generative top-level `env` is not
inherited and worker/IK2 identity variables are stripped), `log` (engine log
path; defaults to top-level `log`), `backend` (decision-engine backend
override; defaults to top-level `backend`), and `model_sha256` (64 hex chars,
verified against the GGUF once before spawn; a mismatch refuses startup).
`decision.timeout_s` defaults to 600 s; `TINTERO_SYSTEMONE_SCORE_TIMEOUT_S`
applies only when `decision.timeout_s` is unset (it does not override an
explicit value; `API.md` §Configuration). The server body limit is controlled
by `TINTERO_MAX_BODY_MIB` (legacy `MAYA_MAX_BODY_MIB`) and the effective
System One body limit is the minimum of that and
`decision.limits.max_request_bytes` (`API.md` §Configuration). The server
appends `--decision` to the decision
engine's args if absent; it never adds it to the generative engine's args
(`API.md` §Configuration).

### B50 / SYCL config example

The recorded B50 concurrency configuration
(`<m06-sycl-bench-out>/configs/sycl-q8_0-concurrency.json`)
uses the SYCL engine, explicit Level Zero selection and longer timeouts:

```json
{
  "exe": "build-sycl/tintero-qwen4-sycl",
  "backend": "sycl",
  "args": [],
  "decision": {
    "model": "decider-2b",
    "adapter": "decider",
    "model_dir": "models/decider-2b-v12",
    "gguf": "models/decider-2b-v12/decider-2b-v12-Q8_0.gguf",
    "exe": "build-sycl/tintero-qwen4-sycl",
    "args": ["--max-context", "32768", "--cache-mib", "4096", "--preload-projections"],
    "backend": "sycl",
    "model_sha256": "b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27",
    "timeout_s": 3600,
    "start_timeout_s": 600,
    "max_requests": 16,
    "log": "logs/server-sycl-q8_0-concurrency.engine.log"
  }
}
```

Run the server with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu` (and serialize
it with other jobs, e.g. with `flock`, when the card is shared). SYCL
`SCORE` recomputes each row, so the Q8_0 long-state 32q p50 is **44383.52 ms
(≈44.4 s)** on the B50 (`BENCHMARKS.md` Q8_0 like-for-like table). Requests
are serialized, so raise `decision.timeout_s` (default 600 s; the recorded
B50 config uses 3600 s) for queued or multi-client workloads, and keep
`start_timeout_s` generous (600 s in the recorded config) for the initial
SYCL model load (`API.md` §Configuration).

At startup the server validates the config before spawning anything: the
adapter name must be registered (`serve/systemone/registry.py:ADAPTERS`), the
adapter factory is constructed (a bad `model_dir` fails before launch), and
`model_sha256`, when configured, is verified against the GGUF. It then starts
the separate resident engine (`<exe> --serve <decision args> --decision`) and
wraps it in `ServerScoreTransport`/`NativeBackend`. Restarts are on demand,
re-check INFO (`decision=1`, `score_v=2`), bound launch→READY by
`start_timeout_s`, and back off after `restart_failures` consecutive failures
(`API.md` §Configuration). The decision engine does **not** inherit the
generative worker's scoped identity: inherited `TINTERO_WORKER_DOMAIN`,
`TINTERO_PREFIX_SCOPE`, `TINTERO_PREFIX_PERSIST_DIR` and all `IK2_*`
variables are stripped, and the top-level generative `"env"` is not inherited
(`API.md` §Configuration).

### Engine flag `--decision`

`--decision` is opt-in on the native engine (`CONTRACT.md` §3, `SCORE.md`
§1). Without it, existing INFO/READY and GEN behaviour are unchanged; the only
addition is that any `SCORE` line receives exactly one
`SERR <rid> decision_disabled SCORE requires --decision` line (and the server
maps `decision_disabled` to `503 model_not_loaded`). With it, INFO appends
`decision=1 score_v=2 score_max_rows=512 score_max_slots=4096
score_max_candidates=1024`; `READY` is unchanged. For a standalone client,
`NativeBackend`/`StdioTransport` spawns `<engine> --serve --decision ...`
(`SCORE.md` §2).

## 3. Calling `POST /v1/systemone`

Send JSON with `Content-Type: application/json` (`API.md` §Request):

- `model`: optional only when exactly one decision model is registered;
  otherwise it must name a configured decision model.
- `state`: required string, JSON object or JSON array.
- `questions`: non-empty map keyed by question id. `type` defaults to
  `choice` (`caps.default_question_type`; `api.py` `_parse_request`). Supported
  types are:
  - `choice`: `criteria` is a map of 2..255 named options (or a list, which
    is accepted as names with no descriptions);
  - `score`: `criteria` is an ordered list of 2..10 level descriptions, or a
    legend dict keyed by finite numeric strings (sorted numerically);
  - `noul` (alias `bool`): optional `criteria` map with `"true"`/`"false"`
    descriptions (`{"true": …, "false": …}`).
  Field aliases `question`/`options` map to `instructions`/`criteria`
  (`serve/systemone/api.py`, `serve/systemone/adapters/decider.py`).
- `options`: optional map; keys include `independent` (default `true`;
  `false` packs questions into one row), `abstain_below` (Decider accepts only
  `0.0`), `max_state_tokens` (default 32768; truncation is reported in
  `x_tintero`), `layout` (`state_first`, alias `plain`), and `isolated`.
  Top-level `independent` and `layout` are also accepted alongside `options`
  (conflicting values are rejected; `api.py` `_resolve_bool`/`_resolve_layout`).
  `isolated` is accepted both as a request option (enables isolated score
  levels; applied only with `independent: true`) and as a per-question field
  (default `true`; an individual score question can opt out when that is on)
  (`api.py` `_parse_request`, `adapters/decider.py`).

### Multi-question request example

Example from `API.md` §Request (illustrative values in this guide are the
documented examples; live numbers depend on the model and state):

```json
{
  "model": "decider-2b",
  "state": "customer charged twice; wants a refund",
  "questions": {
    "dept": {
      "type": "choice",
      "instructions": "Which department?",
      "criteria": {"billing": "charges", "technical": "api"}
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this?",
      "criteria": ["none", "low", "high"]
    },
    "refund": {
      "type": "noul",
      "instructions": "Does the user ask for a refund?"
    }
  },
  "options": {
    "independent": true,
    "abstain_below": 0.0,
    "max_state_tokens": 32768,
    "layout": "state_first"
  }
}
```

`200 OK` response shape (`API.md` §Response):

```json
{
  "model": "decider-2b",
  "answers": {
    "dept": {
      "type": "choice",
      "choice": "billing",
      "confidence": 0.91,
      "x_p_max": 0.93,
      "certainty": 0.42,
      "probabilities": {"billing": 0.93, "technical": 0.07}
    },
    "urgency": {
      "type": "score",
      "score": 1.72,
      "confidence": 0.88,
      "x_p_max": 0.9,
      "certainty": 0.61,
      "legend": {"0": "none", "1": "low", "2": "high"},
      "probabilities": {"0": 0.05, "1": 0.35, "2": 0.6},
      "level_fit": {"0": 0.08, "1": 0.5, "2": 0.42},
      "fit_mass": 0.8
    },
    "refund": {"type": "noul", "noul": 0.97}
  },
  "usage": {"input_tokens": 34, "output_tokens": 0},
  "x_tintero": {
    "backend": "native",
    "simulated": false,
    "model_version_label": "2b-v12",
    "config_sha256": "…",
    "tokenizer_sha256": "…",
    "state_tokens": 16,
    "state_tokens_used": 16,
    "state_truncated": false,
    "latency_ms": 1.234,
    "plan_ms": 0.321,
    "score_ms": 0.876,
    "rows": 5
  }
}
```

### Options / JSON-state example

`independent: false` packs multiple questions into one multi-slot row
(`API.md` §Request); JSON state is rendered with index annotation like
`decider-ai` (`API.md` §Request):

```json
{
  "model": "decider-2b",
  "state": {"ticket": {"id": 42}, "messages": [{"text": "charged twice"}]},
  "questions": {
    "urgency": {"type": "score", "instructions": "How urgent?",
                "criteria": ["none", "low", "high"]},
    "refund": {"type": "noul", "instructions": "Does the user ask for a refund?"}
  },
  "options": {"independent": false, "max_state_tokens": 32768, "layout": "state_first"}
}
```

`x_tintero` also reports optional `engine_timings` (`prefill_ms`, `rows_ms`)
when the backend returns SDONE timings (`API.md` §Response). Unknown request
fields, unknown option keys, unsupported types/fields/layouts and non-null
media fields are rejected explicitly with `400 unsupported_capability` or
`400 invalid_request`; nothing is silently ignored (`API.md` §Request).

### Authentication, CORS and errors

Authentication and CORS are the same as every other `/v1/*` route
(`API.md` §Request): with an API key configured, send `Authorization: Bearer
KEY` or `x-api-key: KEY`; missing or wrong credentials return `401`; a browser
`Origin` from a foreign page is refused with `403` (CSRF protection); allowed
origins from `cors_origins` receive the normal CORS headers. The same rules
apply in plain and worker-domain modes (`serve/test_systemone_http.py`
`SystemOneAuthParityTest` compares `/v1/systemone` with
`/v1/chat/completions`).

System One's own error responses have the shape `{"error": {"code": "...",
"message": "..."}}` (`API.md` §Errors). The earlier auth/CORS checks performed
by `serve/server.py` (authentication and foreign-origin rejection) instead
return `{"error": {"type": "authentication_error" | "permission_error",
"message": "..."}}` with HTTP 401/403 (`serve/server.py` `_authorized`,
`_foreign_page`).

The System One errors are:

| HTTP | `code` | When (from `API.md` §Errors) |
|---:|---|---|
| 400 | `invalid_request` | Malformed/empty JSON, non-object body, missing/invalid fields, invalid option values, bad `Content-Length`/chunked framing, or body-read timeout (5 s). |
| 400 | `unsupported_capability` | Question type/field, option, layout, media field or state format not supported by the model. |
| 413 | `request_too_large` | Raw HTTP body over the configured limit, or request/question/row limits exceeded (defaults: `max_request_bytes` 4 MiB, `max_state_bytes` 4 MiB, `max_questions` 64, `max_rows` 512). |
| 413 | `state_too_long` | State over `max_state_bytes`, a planned row over `max_context`, or engine `SERR … too_long`. |
| 503 | `model_not_loaded` | No decision model configured/loaded, unknown model id, `native_backend.py` missing, `SERR … decision_disabled`, admission limit `max_requests` (default 16) reached, restarting waiter timeout, or restart backoff. |
| 503 | `model_config_error` | Adapter/config construction or `describe()` failure. |
| 500 | `engine_error` | Unexpected backend/engine failure: engine death, restart failure before backoff, transport timeout, or other `SERR` codes. The client message is the generic `internal engine error`; details are logged server-side only (`API.md` §Errors). |

Example error body (`API.md` §curl examples):

```json
{"error": {"code": "model_not_loaded", "message": "no System One decision model is loaded"}}
```

Engine `SERR` mapping is `too_long` → 413 `state_too_long`, `invalid_request`
→ 400 `invalid_request`, `decision_disabled` → 503 `model_not_loaded`, other
codes → 500 `engine_error` (`API.md` §Errors, `CONTRACT.md` §4).

`GET /v1/models` lists existing generative entries unchanged and appends
configured decision entries when loaded, with `capabilities`, adapter
`describe()`, backend `describe()` and `simulated` (`API.md` §`GET /v1/models`).

## 4. Supported models and quantizations

- **Decider 2B** (`qwen35` dense) through adapter `decider` is the supported
  causal model family in this stack (`API.md` §Configuration, `CONTRACT.md` §1).
  Its pinned revision and config are documented in `REFERENCES.md` §2
  (v12 config sha256 `bbe0f382...`; Q8_0 model sha256 `b89b9bed...`; Q4_K_M
  sha256 `e6d3a753...`).
- **LFM3 set-attention models** through the `d1` adapter (`readout: "set"`,
  SETSCORE v1) run on the native LFM3 engines (`tintero-lfm3-hip` and
  `tintero-lfm3-sycl`); see [LFM3.md](LFM3.md) for building the engines,
  configuring a model in a `"decisions"` entry, readout and limits. Several
  models (for example a Decider model and an LFM3 model) can be served
  together with the `"decisions"` array (`API.md` §Configuration).
- **Decider 2B Q8_0 is the preferred reference configuration** (`M04.md`,
  `Q4KM.md`).
- **Decider 2B Q4_K_M is supported and accepted** against the pinned
  dequantized-F32 oracle on **both SYCL B50 and HIP R9700**, under the
  unchanged `calibrated-v2` acceptance profile (`Q4KM.md` Status/§4,
  `M04.md` §1, `REFERENCES.md` §4). Passing that gate proves correct
  arithmetic on Q4_K_M weights, not Q8_0-equivalent quality.
- **Quality cost of Q4_K_M vs Q8_0** (reported separately from engine
  fidelity): agreement is **89.1%** on cases-v1, **88.8%** on options and
  **97.7%** on teacher300 (`Q4KM.md` Status/§4, `M04.md` §2,
  `REFERENCES.md` §4/§A.5). Q8_0 remains the preferred configuration.

## 5. Hardware support

- **AMD Radeon AI PRO R9700 (HIP, gfx1201):** the full snapshot path.
  A shared prefix is prefilled once, its recurrent/PLE window state saved and
  restored per row, while KV rows stay in the active sequence (`SCORE.md` §3
  and §4, `M06_PROFILING.md` §1.2–§1.4). Snapshot reuse pays off for multiple
  questions (see `BENCHMARKS.md`).
- **Intel Arc Pro B50 (SYCL, Level Zero):** dense `qwen35` support with the
  SYCL `SCORE` adapter. `SyclScoreEngine::supports_snapshot()` is **false** in
  phase 1, so every row is recomputed from `reset()` over the full
  `prefix + suffix` sequence (`SCORE.md` §7; `M06_PROFILING.md` §6). There is
  **no silent CPU fallback**: qwen35 layers without an Intel GPU path refuse
  to start unless `--allow-host-layers` is explicitly given; `--scalar-reference`
  is only the explicit host reference used for correctness checks, never for
  B50 support (`SCORE.md` §7, `../INTEL.md` System One SCORE section,
  `Q4KM.md` §1).

## 6. Performance summary

`BENCHMARKS.md` contains the full generated benchmark tables and source JSON
hashes; `M04.md` §4 has the HIP benchmark tables and `M06_PROFILING.md` §4
has the confirmed R9700 kernel attribution. All numbers below are quoted from
`BENCHMARKS.md` (Q8_0 unless noted):

- Like-for-like recompute (HIP snapshot-off vs SYCL): long-state 8q p50 is
  **588.27 ms** on HIP vs **11190.24 ms** on SYCL (**19.02×**); short-state
  1q p50 is **91.07 ms** vs **172.71 ms** (**1.90×**) (`BENCHMARKS.md` Q8_0
  like-for-like table).
- HIP snapshot reuse: Q8_0 long-state 8q p50 drops from **588.27 ms**
  (snapshot-off) to **236.75 ms** (snapshot-on, **2.48×**); long-state 32q
  **2503.65 ms** → **777.07 ms** (**3.22×**) (`BENCHMARKS.md` Q8_0 HIP
  snapshot-on comparison table). At 1q, snapshot-off is slightly faster than
  snapshot-on (short 1q **106.90 ms** on vs **91.07 ms** off; long 1q
  **85.06 ms** vs **78.78 ms**) (`BENCHMARKS.md` same table).
- Q4_K_M long-state 8q p50: HIP snapshot-on **252.76 ms**, HIP
  snapshot-off **576.62 ms**, SYCL **11633.95 ms** (**20.18×** SYCL/HIP
  off) (`BENCHMARKS.md` Q4_K_M tables).
- HTTP concurrency is serialized: Q8_0 HIP stays around **9.3–9.5 req/s**
  from 1 to 8 clients while SYCL is **5.5–5.7 req/s** (`BENCHMARKS.md`
  concurrency table; `FUTURE.md` (e) notes the serialized behavior). See
  `M06_PROFILING.md` §4 for the confirmed small-M `linear_tile_kernel<Q8>`
  cost on the R9700 (76.2 ms for the 65-token prefix, 13.2–13.7 ms per
  36-token suffix row) and `FUTURE.md` for prioritized future work (not
  implemented in this stack).

## 7. Limits and behavior

- **Causal, independent rows:** each row is an independent causal sequence
  `prefix + suffix` evaluated from a clean state; no state, KV or recurrent
  memory leaks between rows, requests or GEN traffic. Rows are scored one at
  a time with the full float32 output head; no sampling/MTP/draft is applied
  (`CONTRACT.md` §5, `SCORE.md` §3).
- **Serialized concurrency:** the transport and engine serialize SCORE
  requests; phase 1 runs one SCORE at a time exclusively between scheduler
  turns / GEN decodes (`CONTRACT.md` §5, `SCORE.md` §4). The server's
  admission bound is `max_requests` (default 16 in flight + queued; beyond it
  answers `503 model_not_loaded`, `API.md` §Configuration/§Errors). Request
  body reads happen before admission with a 5 s timeout, and the effective
  body limit is the minimum of the server body limit and
  `decision.limits.max_request_bytes` (`API.md` §Configuration).
- **Request/engine limits:** defaults are `max_request_bytes` 4 MiB,
  `max_state_bytes` 4 MiB, `max_questions` 64 and `max_rows` 512
  (`API.md` §Configuration); the engine enforces `score_max_rows=512`,
  `score_max_slots=4096`, `score_max_candidates=1024` per request
  (`SCORE.md` §1). `options.abstain_below` accepts only `0.0`; media inputs
  are rejected (`API.md` §Request).
- **GEN isolation:** on HIP/CUDA, SCORE captures and restores a live GEN
  conversation's checkpoints, KV rows, recurrent/PLE state, ablation and LoRA
  generation so GEN checkpoints/tokens/reuse counts are unaffected; it never
  touches the prefix store/archive (`SCORE.md` §4). SYCL has one command at a
  time and no conversation slots/prefix store (`SCORE.md` §7).
- **Memory-manager interaction (`--experimental-memory apply`):** the memory
  planner/lease applies only to the generative Mini worker
  (`memory_launch_options`); the separate System One decision engine does not
  take that lease, and its VRAM is only accounted for when the Mini worker
  plans if the decision engine is already running at that time. Do not run the
  apply worker and the decision engine on the same GPU without explicit VRAM
  headroom (or use separate GPUs).

## 8. Diagnostic / benchmark environment knobs (non-production)

These knobs exist for tests, benchmarks or profiling and are **not** part of
the production contract or acceptance configuration:

| Env var | Effect | Source |
|---|---|---|
| `TINTERO_SCORE_NO_SNAPSHOT=1` | Benchmark-only: disables HIP/CUDA prefix snapshot reuse so every row recomputes from `reset()`, like SYCL; with `--decision` INFO appends `score_snapshot=0`. Read once at engine startup; default off. | `SCORE.md` §3 "Benchmark-only knob" |
| `TINTERO_SYSTEMONE_INCLUDE_LOGITS=1` | Server-side test diagnostic: adds `x_tintero.logits` (raw `rows -> slots -> candidates` FP32 logits) to the response. No request field can enable it; default off. | `API.md` §Response |
| `TINTERO_SCORE_PROFILE=1` | Host-side profiling: enabled only when the variable is exactly `1` (unset, empty, `0` or other values disable it). Emits `SPROF ...` timing lines on **stderr only** (request windows, phases, backend sub-phases; optional ROCTx ranges only with `-DTINTERO_ENABLE_ROCTX=ON`, default OFF). Default off: no timers, no device syncs, no output; stdout/wire responses unchanged. When enabled it is process-global and also instruments `GEN` (extra syncs, `SPROF` lines with `req=0`); never set it in production. Used by `score_profile_driver.py`. | `M06_PROFILING.md` §2, `src/systemone/score_profile.hpp` |
