# System One HTTP API (`POST /v1/systemone`)

System One serves TypeSafe / decider-ai compatible structured decisions from Tintero's
HTTP server. It is configured **separately** from the generative model: each configured
decision model starts its own resident native engine with `--decision` and answers
through `POST /v1/systemone`. One model is configured with `"decision"`; several are
configured with the additive `"decisions"` array (see below). The generative model, its
presets and its INFO/READY handling are untouched; without a decision block/array in the
config every existing endpoint behaves exactly as before and `POST /v1/systemone` answers
`503 model_not_loaded`.

The endpoint validates the request against the selected model's `capabilities()`, plans
scoring rows or packed sets, sends one v2 `SCORE` line (`decision=1 score_v=2`) or one
v1 `SETSCORE` line (`decision=1 setscore_v=1`) to that model's decision engine over
`serve/systemone/server_transport.py` (decimal rids from that engine's shared
GEN/SCORE counter), and returns decider-format answers plus `x_tintero` metadata. The
generic layers contain no model-family code: the model family is selected by the
`adapter` name through `serve/systemone/registry.py:ADAPTERS`.

> **Illustrative examples and the `simulated` flag.** The JSON examples below are
> illustrative. `x_tintero.simulated` reflects the configured backend: the real
> `NativeBackend` reports `false`, and so does the test-only `NativeBackend`-compatible
> backend when driven by the test-only fake `--decision` engine. Only an explicitly
> simulated test backend (`FakeBackend`) reports `true`; production code never
> constructs `FakeBackend`.

## Configuration

Add a `"decision"` object to the server config JSON (the same file passed to
`serve.server --config`, also used by the native presets). The block is completely
independent of the top-level generative `"exe"`, `"args"`, `"cwd"` and model settings.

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
    "max_response_timeouts": 2,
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

Fields of `"decision"`:

| Field | Required | Meaning |
|---|---|---|
| `model` | yes | Model id exposed by `/v1/models` and accepted by `POST /v1/systemone` (for example `decider-2b`). |
| `adapter` | yes | Adapter registry name (`"decider"` maps to `serve.systemone.adapters.decider:DeciderAdapter`). |
| `model_dir` | yes for `decider` | Directory holding `decider_config.json` and `tokenizer.json`. |
| `gguf` | one of `gguf`/`args` | GGUF path added as `--model <gguf>` when `args` does not already contain `--model`. |
| `args` | one of `gguf`/`args` | Decision engine arguments (excluding `--serve`, which the server adds). The server always adds `--decision` to these args if absent; it never adds `--decision` to the generative engine args. |
| `exe` | no | Decision engine executable; defaults to the top-level `exe`. |
| `cwd`, `log` | no | Decision engine working directory / log file; default to top-level `cwd` / `log`. |
| `gpu`, `backend` | no | Optional decision-engine overrides; default to top-level `gpu` / `backend`. |
| `env` | no | Explicit environment entries for the decision engine only. The generative config's top-level `"env"` is **not** inherited, and inherited `TINTERO_WORKER_DOMAIN`, `TINTERO_PREFIX_SCOPE`, `TINTERO_PREFIX_PERSIST_DIR` and all `IK2_*` variables (including `IK2_BATCH_PREFIX*`) are stripped before launch: the decision engine never joins the generative worker's scoped identity. A domain set only in the generative config's `env` therefore leaves the decision engine unscoped by design. |
| `limits` | no | Per-model request-work limits: `max_request_bytes` (default 4 MiB), `max_state_bytes` (4 MiB), `max_questions` (64), `max_rows` (512). Each model enforces its own values, including its body limit before JSON parsing and its admission/error bounds. |
| `timeout_s` | no | Whole-wait timeout for one SCORE request from the moment it enters the transport (default 600 s; env `TINTERO_SYSTEMONE_SCORE_TIMEOUT_S` overrides when unset). It covers waiting for an abandoned drain, the slot/write locks and the response. A timeout is `500 engine_error`. |
| `max_response_timeouts` | no | Consecutive SCORE response timeouts before the decision engine is marked ended/killed and restarted on the next request (default 2). |
| `max_requests` | no | Per-model admission limit: maximum System One requests for that model in flight plus queued (default 16). Beyond it the endpoint answers `503 model_not_loaded` immediately ("busy", candidate for a future `overloaded` code). One model's saturated slots do not block another model. |
| `restart_failures`, `restart_backoff_s` | no | Consecutive failed decision-engine restarts before backing off with `503 model_not_loaded` (default 3; backoff 30 s, exponential). |
| `start_timeout_s` | no | Startup deadline for a decision-engine restart (and the initial decision-engine start), covering launch→READY only: it starts after the old process is killed and `wait_gpu_release` finishes (default 120 s; the actual Decider load time will be measured in SO-M04/M05b and the default revisited). If READY does not arrive in time the start is aborted, counted as a failed restart for the backoff; waiters take the manager lock with the remaining time and answer `503 model_not_loaded` ("restarting") if it expires. Waiter deadlines include the old-process kill and GPU-release wait before launch, so a waiter may get "restarting" during a long GPU-release wait even if the restart later succeeds. |
| `model_sha256` | no | 64 hex characters. Verified against the GGUF once at startup before any engine spawns (hash duration is logged); a mismatch refuses startup. Restarts re-check INFO (`decision=1` and `score_v=2` or `setscore_v=1`) and rebuild the backend but do **not** re-hash the model file. Reported in the backend `describe()` and `/v1/models` entry. |

At startup the server validates the config before spawning anything: `adapter` must
name a registered adapter (`ADAPTERS`), the adapter factory is built (a bad
`model_dir` fails before the decision engine starts), and `model_sha256` is checked
against the model file. It then starts a separate resident engine process with the
decision args (including `--decision`) and wraps it in `ServerScoreTransport`;
`NativeBackend` (SO-M02b) consumes that transport.

### Several decision models: `"decisions"`

The additive multi-model form is a top-level **`"decisions"` array**. `"decision"`
and `"decisions"` are mutually exclusive (both present is a configuration error);
`"decisions"` must be a non-empty JSON array of objects, each entry takes the same
fields as `"decision"` and owns its own engine (`exe`, `args`, `env`, `cwd`, `log`),
`adapter`, `model`, `model_dir`, `limits`, `start_timeout_s`, `max_requests` and the
other lifecycle fields. Model ids must be unique. Config errors name the entry as
`decisions[i]` (for example `decisions[1].model`).

```json
{
  "exe": "build/tintero",
  "args": ["--model", "models/Qwen4-35B-A3B-Q4_K_M.gguf", "--max-context", "8192"],
  "decisions": [
    {
      "model": "decider-2b",
      "adapter": "decider",
      "model_dir": "models/decider-2b-v12",
      "gguf": "models/decider-2b-v12-Q8_0.gguf",
      "exe": "build/tintero",
      "args": ["--max-context", "32768"],
      "max_requests": 16,
      "limits": {"max_request_bytes": 4194304, "max_questions": 64}
    },
    {
      "model": "my-lfm3-model",
      "adapter": "d1",
      "model_dir": "models/my-lfm3-model",
      "gguf": "models/my-lfm3-model.gguf",
      "exe": "build/tintero-lfm3-hip",
      "args": ["--max-context", "8192"],
      "max_requests": 4,
      "limits": {"max_request_bytes": 4194304, "max_questions": 64}
    }
  ]
}
```

At startup the server validates every entry before spawning anything: `adapter` must
name a registered adapter, every adapter factory is built (a bad `model_dir` fails
before any decision engine starts), model ids are unique, and every `model_sha256` is
checked against its model file. It then starts one separate resident engine process per
entry with that entry's decision args (including `--decision`), wrapped in its own
`ServerScoreTransport`. If a later start fails, engines already started are closed.

Each manager also checks that the adapter's `capabilities()` `readout` (default
`"rows"`) matches the engine's `describe()` `readout` (default `"rows"`) at startup;
a mismatch (for example a `rows` adapter on a `setscore_v=1` engine) is a startup
error naming the `decisions[i]` entry, adapter and model, and the partial stack is
closed. Both values must be mappings. A failed startup aborts the server before it
listens (`exit 2` from argument parsing).

Each decision engine is restarted on demand under its own lock when it dies; after a
restart the fresh INFO line is re-checked (`decision=1` and `score_v=2` or
`setscore_v=1`) and that backend is rebuilt. A failure of one model's engine never
stops or restarts another model's engine. Restart startup is bounded by `start_timeout_s` from launch to READY
(the timer starts after the old process is killed and the GPU-release wait finishes,
so slow GPU cleanup is not charged to the engine load). If READY does not arrive in
time the process is aborted/killed and the attempt counts as a failed restart.
Waiters acquire the manager lock with the remaining restart time and answer
`503 model_not_loaded` ("restarting") when it expires. While the engine is down,
restarting or backing off, `/v1/models` reports the decision entry with
`status.value: "error"` (never `"loaded"`). After `restart_failures` consecutive
failed restarts, requests answer `503 model_not_loaded` with an exponential backoff
instead of respawning on every request. Shutdown aborts a start that is still in
progress. If `serve/systemone/native_backend.py` is not installed, the server still
starts and answers `503 model_not_loaded` on `/v1/systemone`; `/v1/models` is
unchanged.

Body reading and JSON/schema-shape validation happen before an admission slot is
taken, with a short body-read timeout (5 s; a timed-out body is `400 invalid_request`),
so a slow-body client cannot hold every admission slot. Body-limit enforcement
happens while reading, before JSON parsing. With the single `"decision"` block the
effective limit is the minimum of the server body limit (`TINTERO_MAX_BODY_MIB`,
default 256 MiB; the legacy `MAYA_MAX_BODY_MIB` spelling is also accepted) and
`decision.limits.max_request_bytes` (default 4 MiB). With `"decisions"`, the body is
read up to the largest configured model limit (still capped by the server body
limit), and after parsing the selected model's own `limits.max_request_bytes` is
enforced before admission. Admission selection in `"decisions"` mode uses the
request's resolved model id: a configured model consumes its own `max_requests`
semaphore; a request whose model does not resolve to a configured model (an
unknown id, or a missing/non-string/empty model that cannot be defaulted to a
single registered model) does not take any model's admission slot and goes
straight to the existing error. A saturated configured model answers `503 model_not_loaded` with
its config label (`decisions[i].max_requests`, model id) in the busy message. With
the legacy single `"decision"` block the old shared admission path is unchanged:
every request, including an unknown or non-string model, takes the shared admission
slot before validation, and a busy response names `decision.max_requests`.

## Request

`POST /v1/systemone` with `Content-Type: application/json` (API key rules are the
same as every other `/v1/*` route).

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

* `model`: optional only when exactly one decision model is registered (the default
  is that model id); otherwise it must be a non-empty string naming a configured
  model. A missing or `null` `model` is treated the same way: it selects the
  only configured model, and with more than one model it is `400 invalid_request`.
  An empty or non-string `model` is `400 invalid_request`; an
  unknown model id is `503 model_not_loaded` (message names it).
* `state`: required string, JSON object or JSON array. JSON state is rendered with
  `annotate_indices` for long arrays, matching decider-ai.
* `questions`: non-empty object keyed by question id. Types (from the adapter's
  `capabilities()`): `choice` (criteria map of 2..255 described options), `score`
  (ordered list of 2..10 level descriptions) and `noul` (alias `bool`; optionally
  `criteria: {"true": ..., "false": ...}`). `instructions` and `criteria` may be
  strings or any JSON value; field aliases `question`/`options` are accepted by the
  Decider adapter.
* Options: `independent` (default `true`; `false` packs questions into one row),
  `abstain_below` (Decider currently accepts only `0.0`), `max_state_tokens`
  (default 32768, truncation is reported in `x_tintero`), `layout`
  (`state_first`, alias `plain`), and per-question `isolated`.
* Unknown request fields, unknown option keys, unsupported question types/fields,
  unsupported layouts and non-null media fields (`assets`, `files`, `images`,
  `audio`, `videos`) are rejected explicitly with `400 unsupported_capability` or
  `400 invalid_request`; nothing is silently ignored.

### Per-model capabilities and readout

Validation and limits come from the selected model's adapter `capabilities()`; every
`/v1/models` decision entry reports that model's capabilities, adapter `describe()`
and backend `describe()`. The generic API core supports two readouts:

- **`readout: "rows"` (default, SCORE v2):** planned rows go to `backend.score()`.
  Decider 2B (`adapter: "decider"`) uses this path and omits `readout` from its
  capabilities/backend descriptions.
- **`readout: "set"` (SETSCORE v1):** planned packed sets go to
  `backend.score_set()`. The backend description includes `readout: "set"` and
  `set_limits` (`max_questions_per_set`, `max_slots_per_set`,
  `max_candidates_per_slot`, `max_sets_per_request`, `max_tokens_per_set`) parsed
  from the engine's `setscore_max_*` INFO fields (see `CONTRACT.md` §7).

The d1 adapter (`adapter: "d1"`, model id e.g. `d1-2b`) declares `readout: "set"`
(SETSCORE v1), question types `choice` (with optional `multiple`), `score` and
`noul` (alias `bool`), state formats `text` and `json`, layouts `state_first`
(alias `plain`), option keys `independent` (must remain `true`) and `layout`,
`null_state: false`, and requires an explicit question `type`
(`require_question_type: true`; missing type is `400 invalid_request`).
`state: null`, `independent: false`, `abstain_below`, `max_state_tokens` and
`isolated` are rejected with `400 unsupported_capability`; question fields outside
the type's allowed keys are also rejected. Its `x_tintero.rows` counts packed sets
and `x_tintero.engine_timings` reports `prefill_ms` and `sets_ms` (see `LFM3.md`
for the native engines).

## Response

`200 OK`:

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

`answers[id]` uses decider-ai's `format_answer` shape (`choice`, `score` including
`level_fit`/`fit_mass` for isolated levels, `noul`). `x_tintero` is always present
and reports state truncation (`state_tokens`, `state_tokens_used`,
`state_truncated`), identity (`model_version_label`, `config_sha256`,
`tokenizer_sha256`), backend metadata (`backend`, `simulated`), latency breakdown
(`latency_ms`, `plan_ms`, `score_ms`) and the number of scoring rows (`rows`).
`usage.output_tokens` is always `0` (no generation).

When the backend reports SDONE timings, `x_tintero.engine_timings` is present with the engine-reported
`prefill_ms` and `rows_ms` (optional additive field; absent for backends that do not provide them).

Test-only diagnostic: setting `TINTERO_SYSTEMONE_INCLUDE_LOGITS=1` in the server
environment adds `x_tintero.logits` (the raw `rows -> slots -> candidates` FP32
logits returned by the backend) to the response. It is server-side only (no request
field can enable it) and off by default, so normal responses are unchanged; the
SO-M04 differential runner uses it to write native records from real HTTP responses.

## `GET /v1/models`

Existing generative model entries are unchanged, byte-for-byte. When decision models
are configured and loaded, additive entries are appended after them, one per configured
model id in configuration order (`decision` gives one entry, `decisions` gives one per
entry). Entries are independent: each has its own `status`, `capabilities`, `adapter`,
`backend` and `simulated`; while one engine is down/restarting/backing off its entry
has `status.value: "error"` with a stable `error` object while another model's entry
stays `"loaded"`. A failed adapter/backend describe during listing produces an entry
with only `id`, `object`, `status: {"value": "error"}` and `error`. Example decider
entry:

```json
{
  "id": "decider-2b",
  "object": "model",
  "status": {"value": "loaded"},
  "meta": {"n_ctx": 32768},
  "context_length": 32768,
  "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
  "capabilities": {
    "question_types": ["choice", "score", "noul"],
    "state_formats": ["text", "json"],
    "layouts": ["state_first", "plain"],
    "limits": {"max_request_bytes": 4194304, "max_state_bytes": 4194304,
               "max_questions": 64, "max_rows": 512}
  },
  "adapter": {"name": "decider", "layout": "plain", "model_version_label": "2b-v12"},
  "backend": {"name": "native", "simulated": false, "max_context": 32768,
              "backend": "hip", "device": "…", "engine": "qwen4-native"},
  "simulated": false
}
```

`capabilities` is that model's adapter `capabilities()`, `adapter` its `describe()`, and
`backend` its `describe()` (for example a SETSCORE model adds `capabilities.readout:
"set"`, `adapter.readout: "set"`, `backend.readout: "set"` and
`backend.set_limits`). `simulated` reflects the backend: the real `NativeBackend`
reports `false`; a simulated/test backend reports `true`. While a decision engine is
down, restarting or backing off, that entry has
`"status": {"value": "error"}` with a stable `error` object instead of `"loaded"`.

## Errors

Every error response has the shape `{"error": {"code": "...", "message": "..."}}`.

| HTTP | `code` | When |
|---|---|---|
| 400 | `invalid_request` | Malformed/empty JSON, non-object body, missing/invalid fields (including a missing `model` when several models are registered, or a non-string/empty `model`), invalid option values, bad `Content-Length`/chunked framing. |
| 400 | `unsupported_capability` | Question type/field, request option, layout, media field or state format not supported by the selected model. |
| 413 | `request_too_large` | Raw HTTP body larger than the configured body limit (checked before JSON parsing), or per-model request/question/row/set limits exceeded (`max_request_bytes`, `max_state_bytes`, `max_questions`, `max_rows`, and the SETSCORE set/slot/candidate limits advertised by a `readout: "set"` engine). |
| 413 | `state_too_long` | State bytes exceed `max_state_bytes`, a planned row or SETSCORE set (prefix + suffix) exceeds the backend's `max_context` or `setscore_max_tokens`, or the engine answers `SERR … too_long`. |
| 503 | `model_not_loaded` | No decision model configured/loaded, unknown model id, backend for the selected model missing a required scoring method (`score`/`score_set`), `native_backend.py` missing, `SERR … decision_disabled` (engine started without `--decision`), admission limit reached (`decision.max_requests`, or `decisions[i].max_requests` for that model; message notes the future `overloaded` code), a waiter whose restart lock acquisition expired ("restarting"), or restart backoff after `restart_failures` consecutive failures. A saturated model never blocks another model. |
| 503 | `model_config_error` | Adapter/config for the selected model failed to construct or describes itself invalidly. |
| 500 | `engine_error` | Unexpected backend/engine failure: engine death on the current request (the next request restarts on demand), a restart failure before the backoff threshold, a transport timeout, or `SERR` codes other than `too_long`/`invalid_request`/`decision_disabled`. The client message is the generic `internal engine error`; details are logged server-side only. |

Configuration/startup failures are not HTTP errors: the server exits before listening
(argument-parsing `exit 2`) with a message naming the offending entry, for example
`decisions[1].model is duplicated`, `decisions[1] needs "exe" or a top-level "exe"`,
`decisions[1].model_sha256 mismatch ...`, or the startup readout mismatch between the
adapter and engine.

Engine `SERR` lines map as follows: `too_long` → `413 state_too_long`,
`invalid_request` → `400 invalid_request`, `decision_disabled` → `503 model_not_loaded`,
any other code (`engine_error`, unknown) → `500 engine_error`. `SERR` may follow some
`SL` lines; partial logits are discarded.

Each decision engine processes one `SCORE`/`SETSCORE` line at a time; separate models'
engines run independently, so one model's in-flight request or engine restart does not
block another model. The server serialises requests on a model's transport, bounds the whole wait from the moment a request enters the
transport with `timeout_s` (waiting for abandoned work, the slot/write locks and the
`SDONE`/`SERR` response), and demultiplexes stdout lines by rid. Before sending a new
`SCORE` it waits, within that deadline, for any abandoned rid to be drained up to its
`SDONE`/`SERR`. A caller that gives up or times out leaves the engine to finish; the
rid's remaining lines are drained and discarded and its route is always closed.
A hung engine is recovered: a drain that completes with a terminator (`SDONE`/`SERR`)
resets the response-timeout counter, while a failed drain, or
`max_response_timeouts` consecutive SCORE deadline expiries with no terminator ever
arriving (default 2), marks the decision engine ended and kills it; the next request
restarts it and `/v1/models` reports an error in the meantime. This never touches
the generative engine. Admission is bounded by `max_requests` (default 16 in flight
+ queued); beyond it the endpoint answers `503 model_not_loaded` immediately.

Composite worst-case latency for one request that waits through a failed decision
engine restart is bounded by
`start_timeout_s + kill-wait + GPU-release + timeout_s`, where kill-wait is up to
20 s, GPU-release is the `wait_gpu_release` wait (up to 60 s; 5 s when NVML is not
available), and `timeout_s` is the request's own transport wait budget.

## curl examples

These calls use the documented request shapes and the values are illustrative.
`x_tintero.simulated` reflects the backend: the real `NativeBackend` reports
`false`; the test-only reference backend driven by the fake `--decision` engine also
reports `false`. Native Decider 2B results (Q8_0 and Q4_K_M) are validated through
the real `NativeBackend` (see `M04.md` and `Q4KM.md`).

```sh
BASE=http://127.0.0.1:8085
KEY=your-key
```

List models (a configured decision model appears with `capabilities` and `backend`):

```sh
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $KEY"
```

One decision (`"simulated"` reflects the backend: `false` with the real
`NativeBackend` and with the fake-engine test setup):

```sh
curl -fsS "$BASE/v1/systemone" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{
    "model": "decider-2b",
    "state": "customer charged twice; wants a refund",
    "questions": {
      "dept": {"type": "choice", "instructions": "Which department?",
               "criteria": {"billing": "charges", "technical": "api"}},
      "refund": {"type": "noul", "instructions": "Does the user ask for a refund?"}
    }
  }'
```

JSON state with multiple questions:

```sh
curl -fsS "$BASE/v1/systemone" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{
    "model": "decider-2b",
    "state": {"ticket": {"id": 42}, "messages": [{"text": "charged twice"}]},
    "questions": {
      "urgency": {"type": "score", "instructions": "How urgent?",
                  "criteria": ["none", "low", "high"]}
    }
  }'
```

Expected error shape:

```json
{"error": {"code": "model_not_loaded", "message": "no System One decision model is loaded"}}
```
