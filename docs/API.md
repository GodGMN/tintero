# Tintero HTTP API

Tintero serves OpenAI Chat Completions, OpenAI Responses and Anthropic Messages from one
process, plus llama.cpp-style tokenizer, status and model-state routes. It serves one model,
so point your client at the default base URL, `http://127.0.0.1:8085/v1`, and send any model name.

The examples below assume:

```sh
BASE=http://127.0.0.1:8085
KEY=your-key   # leave out the Authorization header when the server has no key
```

Text generation requires a loaded model. Follow the [Qwen4 quick start](../README.md#quick-start)
or [Inkling setup guide](INKLING-SETUP.md). The HTTP server can continue answering status requests after a model unload.
To exercise the API with canned responses, run
`python3 serve/server.py --engine mock`.

## Routes

| Method | Path | Key needed | Needs the GPU | Purpose |
|---|---|---|---|---|
| GET | `/`, `/web/*` | no | no | The web app: chat, monitor and settings. Its API calls send the key |
| GET | `/health` | no | no | [Readiness](#readiness) and basic facts |
| GET | `/v1/models`, `/models` | yes | no | The loaded model and its context size |
| POST | `/v1/chat/completions` | yes | yes | [Chat Completions](#chat-completions), streamed or not |
| POST | `/v1/responses` | yes | yes | [Responses](#responses), see [RESPONSES.md](RESPONSES.md) |
| GET, DELETE | `/v1/responses/{id}` | yes | no | Retrieve or delete a stored response |
| GET | `/v1/responses/{id}/input_items` | yes | no | List the input items for a response |
| POST | `/v1/responses/{id}/cancel` | yes | no | Cancel a background response |
| POST | `/v1/messages` | yes | yes | [Anthropic Messages](#anthropic-messages) |
| POST | `/tokenize`, `/detokenize` | yes | no | [Token ids](#tokenize-and-detokenize) |
| GET | `/v1/status` | yes | no | Uptime, context, concurrency, Responses cache and job counters |
| GET | `/status` | yes | no | Current request state and recent output |
| GET | `/metrics` | yes | no | Monitor-style JSON: live request, recent requests, totals, hardware |
| GET | `/metrics/prometheus` | yes | no | [Prometheus text format](#metrics) |
| GET | `/props`, `/slots` | yes | no | llama.cpp-compatible server properties and slots |
| GET | `/mcp` | yes | no | [MCP](#mcp-tools) servers and their tools |
| POST | `/models/load`, `/models/unload`; GET `/models/sse` | yes | loads the model | [Model state](#model-state) |
| GET, POST | `/api/context`, `/api/thinking-budget`; GET `/api/update` | yes | reload | [Runtime controls](#runtime-controls) |

"Key needed" applies only when the server has an API key. Without one, every route is open.
Unknown paths return 404 (`{"error": {"message": "not found"}}`); for POST and DELETE the key is
checked first, so a missing key on an unknown path is a 401.

## Authentication

Set a key with `--api-key`, the `TINTERO_API_KEY` environment variable, or `"api_key"` in the
config JSON. The server uses the flag, then the environment, then the config. For supported
environment settings it looks up the `TINTERO_*`, `MAYA_*` and `STRATA_*` names in that order.
Use the environment variable or config to keep the key out of the process list.

```sh
TINTERO_API_KEY=your-key docker compose --profile cuda up --build --wait
TINTERO_API_KEY=your-key python3 serve/server.py --engine tintero --config docs/inkling2-mini/cuda-24gb-fp4.json
```

Several keys: separate them with commas (`k1,k2`), or use a list in the config
(`"api_key": ["k1", "k2"]`), which also lets a key contain a comma.

A client sends the key in one of two headers:

```sh
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $KEY"
curl -fsS "$BASE/v1/models" -H "x-api-key: $KEY"
```

Precedence, as the server implements it:

1. A header that starts with `Bearer ` (any case) is the key. `x-api-key` is then ignored, so a
   wrong Bearer value with a correct `x-api-key` is rejected.
2. Any other `Authorization` value (`Basic ...`, or the bare key with no scheme) is ignored, and
   `x-api-key` is used.
3. A key in the query string is never read.

A missing or wrong key returns HTTP 401 with the same body on protected routes, including
`/v1/messages`:

```sh
curl -s -w ' %{http_code}\n' "$BASE/v1/models"
# {"error": {"type": "authentication_error", "message": "missing or wrong API key"}} 401
```

`/health` is the only public API route. It reports `"api_key": true` when a key is set. The web app's
files (`/` and `/web/*`) load without a key too; the page then sends the key with every API call.

Stored Responses are isolated by key: a response saved with one key returns 404 for another.
`Authorization: Bearer` and `x-api-key` with the same key share their responses. Without a key,
all callers share one store.

## Binding beyond loopback

Native launches listen on `127.0.0.1:8085` by default. `--port` overrides the config's `"port"` setting.
Compose publishes `127.0.0.1:8085` and accepts `TINTERO_HTTP_PORT` to change the host port.

| How you run it | Setting |
|---|---|
| `serve/server.py` | `--host 0.0.0.0`, or `"host": "0.0.0.0"` in the config. The flag wins over the config. |
| Inside the container | `TINTERO_HOST` (default `0.0.0.0`) and `TINTERO_PORT` (default `8080`). The health check uses the same variables. |
| `docker run` | `-p 127.0.0.1:8085:8080` for host loopback or `-p 8085:8080` for every host interface. |

Before exposing the port, set an API key. On a non-loopback `--host`, the server prints the
address other devices should use and a warning when no key is set. The server does not speak
TLS; put a reverse proxy in front for anything beyond a trusted network. A port that is already
taken stops the start before the model loads.

Browsers are a separate case. A page from another site cannot call the server unless the config
lists it:

```json
{ "cors_origins": ["http://localhost:3000"] }
```

- Only `/v1/*` gets CORS headers. A preflight (`OPTIONS`) needs no key and returns 204 for a
  listed origin, 403 otherwise. `["*"]` allows every origin.
- A POST or DELETE carrying an `Origin` that is neither the server's own host nor listed is
  refused with 403, even with a valid key. `curl` and the SDKs send no `Origin` and are not
  affected.

Request bodies over 256 MiB return 413 (`TINTERO_MAX_BODY_MIB` changes the limit). A connection
that waits 300 seconds on one socket read or write is dropped (`TINTERO_REQUEST_TIMEOUT_S`).

## Readiness

The port opens after the initial model load. With `start_unloaded` it opens at once and `ready` stays
false until a generation request loads the model ([Loading the model on demand](SETTINGS.md#loading-the-model-on-demand)).
Poll the public `/health` endpoint and check that `ready` is true. Docker Compose checks the same field.

```sh
until curl -fsS "$BASE/health" | python3 -c 'import json, sys; sys.exit(json.load(sys.stdin)["ready"] is not True)' 2>/dev/null; do
  sleep 2
done
curl -fsS "$BASE/health"
```

```json
{"status": "ok", "ready": true, "max_context": 32768, "model": "inkling-2-mini", "version": "0.4.1",
 "api_key": true, "images": false, "videos": false, "unloaded": false, "start_unloaded": false,
 "load_error": null, "mcp_tools": false,
 "defaults": {}, "history_thinking": true, "ablate": {"available": true, "default": false, "why": ""}}
```

(`max_context` is the preset's context, set by `--max-context` in its `args`. Fields vary a
little with the model and config.)

- `status` is `ok` or `reloading` (the model is restarting after a context change).
  The HTTP status stays 200 in both. `ready` is false during reload, unload or engine failure.
- `unloaded: true` means the model is not loaded: idle unload freed the GPU, or the server started
  with `start_unloaded`. The next generation request loads the model, which takes about as long as
  a start. During that load `unloaded` and `ready` are both false.
- `start_unloaded` reports the setting. `load_error` holds the reason the last load failed, or
  `null`. A failed load returns 503 to its request, and the next request tries again.
- While `reloading`, `/v1/chat/completions`, `/v1/responses` and `/v1/messages`
  return 503 with `Retry-After: 30` and `{"error": {"type": "overloaded_error", ...}}`.

## Models

```sh
curl -fsS "$BASE/v1/models" -H "Authorization: Bearer $KEY"
```

Returns one entry: `id` is the config's `model_name` (`inkling-2-mini` in every preset),
`status.value` is `loaded` or `unloaded`, and `meta.n_ctx` / `context_length` is the context
size. The `model` field of a request is not matched against it; any value is accepted and the
response echoes the loaded model's id.

If the config has a `"decision"` block, `/v1/models` appends one additive entry per
configured System One decision model, carrying its adapter `capabilities()`, adapter
`describe()` and backend `describe()` (including `simulated`). See
[systemone/API.md](systemone/API.md). Without that block the list is unchanged.

## Chat Completions

```sh
curl -fsS "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"reasoning_effort":"none","temperature":0,"max_tokens":48}'
```

The answer is `choices[0].message.content`. When the model thinks, its reasoning is returned
separately as `choices[0].message.reasoning_content`. Stream with `"stream": true`; each event
is a `data:` line of JSON and the stream ends with `data: [DONE]`. Add
`"stream_options": {"include_usage": true}` for token counts in the last chunk:

```sh
curl -fsSN "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Say hello."}],"stream":true,"stream_options":{"include_usage":true},"max_tokens":64}'
```

Settings worth knowing (the model-specific ones are in [SETTINGS.md](SETTINGS.md)):

- Sampling: `temperature`, `top_p`, `top_k` (0 to 1,000; 0 disables the cut), `min_p` (0 to 1),
  `seed`, `repetition_penalty` (or llama.cpp's `repeat_penalty`, > 0), `frequency_penalty`,
  `presence_penalty`, and `penalty_last_n` (or `repeat_last_n`: `-1` for the full context, `0` to
  disable penalties, or a positive token count). `logprobs`, `top_logprobs`, `logit_bias`,
  `ignore_eos`, `think_*` / `_think_*`, and the tuning parameters of engines Tintero no longer
  has (`cvec`, `strata_tune`, `experimental_speed_projection`, `pcie_frac`, `spec`,
  `spec_min_p`, `spec_cum`, `spec_n_min`, `suffix_draft`, `lookup_trust`, `cpu_threads`,
  `read_chunks`, `miss_skip_w`, `miss_skip_from`, `_restore`) are rejected with HTTP 400 on
  both Inkling and Qwen4.
- `reasoning_effort`: `none` (also `off` and `minimal`) turns thinking off, `low`, `medium`,
  `high`, `xhigh` and `max` pick a level, and `auto` uses the model's default. Any other word is a
  400 that lists the accepted ones. Without the field the preset's default applies.
- `thinking_budget`: a per-request cap on thinking tokens. The Qwen4 presets inherit the server
  default of 32,768 tokens. With a positive budget, Qwen4 also reserves a quarter of the
  available output, up to 1,024 tokens, for the answer or a tool call. It can end reasoning
  at a sentence or line boundary shortly before the cap. Set `thinking_budget` to 0 to
  disable both the cap and the reserve, which lets reasoning consume the entire output.
- `loop_guard`: boolean override for the repetition guard on this request.
- `ablate`: per-request boolean toggle when the engine loaded a refusal direction. Native and Docker
  launches automatically load the bundled direction for Qwen4-35B-A3B and single-GPU Inkling-2-Mini
  while keeping ablation **off by default** (`ablate.available: true, ablate.default: false`). When
  omitted or `null`, the preset's `sampling.ablate` / `ablate.default` (or `IK2_ABLATE_MODE=on` on
  Inkling) applies. If direction loading was disabled (`QWEN4_ABLATE_VEC=` or `IK2_ABLATE_MODE=off`)
  or is unsupported on the backend, passing `true` returns HTTP 400.
- `max_tokens` / `max_completion_tokens`: unset, 0 or -1 means "whatever the context has left".
- `tools` and `tool_choice`, and image parts when the preset has vision (`"images": true` in
  `/health`).
- A prompt plus `max_tokens` that does not fit the context is rejected with 400 and
  `"code": "context_length_exceeded"`. Nothing is ever truncated.

Errors keep the OpenAI shape, `{"error": {"type": ..., "message": ...}}`: 400 for a bad body or
parameter, 401, 413, 503 while reloading. An engine failure is 422 `engine_error` (not a 5xx, so
SDKs do not retry a long generation); [SETTINGS.md](SETTINGS.md#when-the-engine-stops-an-answer)
has the streamed forms.

Requests queue behind the engine: one answer at a time, or as many as the preset's batch slots
(`docs/PRESETS.md`). A client that disconnects stops its own generation.

## Responses

`POST /v1/responses` takes the same key and the same engine as Chat Completions. The full
reference, with tools, structured output, `previous_response_id`, background tasks and the
retention limits, is [RESPONSES.md](RESPONSES.md). Responses are not stored unless `store` is
true:

```sh
curl -fsS "$BASE/v1/responses" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"input":"Remember the number 73.","store":true,"max_output_tokens":64}'
```

The saved response can be read, listed and deleted by its `id`:

```sh
ID=$(curl -fsS "$BASE/v1/responses" -H "Authorization: Bearer $KEY" \
  -d '{"input":"Remember the number 73.","store":true,"max_output_tokens":64}' \
  | python3 -c 'import json,sys; print(json.load(sys.stdin)["id"])')
curl -fsS "$BASE/v1/responses/$ID" -H "Authorization: Bearer $KEY" >/dev/null
curl -fsS "$BASE/v1/responses/$ID/input_items" -H "Authorization: Bearer $KEY"
curl -fsS -X DELETE "$BASE/v1/responses/$ID" -H "Authorization: Bearer $KEY"
```

Unknown, expired, deleted and other-key ids all return 404. Unsupported parameters return 400
before generation (`conversation` and `tintero_mcp` / `strata_mcp` among them).

## Anthropic Messages

```sh
curl -fsS "$BASE/v1/messages" \
  -H "x-api-key: $KEY" -H 'anthropic-version: 2023-06-01' -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","max_tokens":64,"messages":[{"role":"user","content":"Say hello."}]}'
```

Streaming, tools and images follow Anthropic's format. The server does not check the
`anthropic-version` header, and a trailing query such as `?beta=true` is ignored. Both key
headers work here. A 401 still uses the OpenAI-style error body shown above.

## Tokenize and detokenize

```sh
curl -fsS "$BASE/tokenize" -H "Authorization: Bearer $KEY" -d '{"content":"Hello"}'
curl -fsS "$BASE/tokenize" -H "Authorization: Bearer $KEY" \
  -d '{"messages":[{"role":"user","content":"Hello"}]}'
curl -fsS "$BASE/detokenize" -H "Authorization: Bearer $KEY" -d '{"tokens":[72,101]}'
```

`/tokenize` takes `content` (or `prompt`) for plain text, or `messages` (with optional `tools`) to
count a whole chat prompt as the model sees it. It returns `tokens`, `count` and `max_model_len`.
`/detokenize` returns the text as both `content` and `prompt`. The ids above are the mock
engine's byte tokenizer; the real model uses its own vocabulary.

## Status and metrics

`GET /v1/status` returns the server's name and model, uptime, context, concurrency and counters for
the Responses cache and background jobs, plus the list of dialects served. `GET /metrics` returns
the live request and recent request timings as JSON (`?requests=all` keeps every request); its
shape follows the Monitor and can change between releases. `GET /props` and `GET /slots`
mirror llama.cpp's: context size, template and slot activity.

### Experts in `/metrics`

On the Qwen4 and Inkling engines, `/metrics` has an `experts` object that shows where the routed
experts are and how well the VRAM expert cache works. Engines that say nothing about experts
give `"experts": null`.

| Field | Meaning |
|---|---|
| `total` | Routed experts, one per (layer, expert) pair |
| `vram`, `ram`, `disk` | Each expert counted once, where its fastest copy was at startup: in VRAM (a resident layer or a cache slot), in pinned host RAM, or only in the model file |
| `cache_mib` | VRAM held for the expert cache (Inkling GPU-served: the hot slots plus the miss arena or visit reserves) |
| `host_pool_mib` | Pinned host RAM that holds experts. `null` when the experts are read from the mapped file |
| `hit_rate_session` | Decode lookups that found the expert in VRAM, over the requests that reported them. `null` before the first one |
| `lookups_session` | Those decode lookups |
| `upload_mib_session`, `disk_mib_session` | Expert MiB copied to VRAM, and read from disk, by the requests (prompt and decode) |

The cache counts only the layers it serves, so a fully resident model has no lookups and a
`null` hit rate. Each row in `requests` has `hit_rate`, `expert_upload_mib` and
`expert_disk_mib` for that request. When several requests run at once on Qwen4
(`--parallel`), each request's figures cover every step taken while it ran. `totals` sums
`expert_hits`, `expert_lookups`, `expert_upload_mib` and `expert_disk_mib`, and gives
`expert_hit_rate`. On Qwen4, `doorbell_stalls` in a row and in `totals` counts the decode
rounds the doorbell stall guard released and repeated (see `TINTERO_QWEN4_DOORBELL_GUARD`).

`engine.speculation` lists the drafters in use. Inkling reports `DFlash2` or `MTP`, and
`Lookup` for suffix drafts. On Inkling, a request's `drafts_offered` and `drafts_accepted` count
the drafter's windows plus `IK2_SUFFIX` suffix verification. In `IK2_BATCH` mode they count the
drafter's windows only.

The engine line protocol carries these figures. INFO adds `experts_total`, `experts_vram`,
`experts_ram`, `experts_disk`, `expert_cache_mib` and `host_pool_mib`, and on Inkling `dflash`,
`mtp` and `lookup`. Fields 9 to 12 of DONE hold the request's decode hits and lookups and
the MiB it uploaded and read from disk, and field 13 the doorbell rounds repeated after a
stall. The server still accepts DONE lines with 5, 8, 10 or 12 fields.

### Metrics

`GET /metrics/prometheus` is the stable scraping route (`text/plain; version=0.0.4`). It carries
llama.cpp's counters (`llamacpp:prompt_tokens_total`, `llamacpp:tokens_predicted_total`,
`llamacpp:predicted_tokens_seconds`, `llamacpp:requests_processing`, ...) and Tintero's own
(`tintero:requests_total`, `tintero:engine_alive`, `tintero:loop_guard_*`,
`tintero:responses_cache_*`, `tintero:responses_jobs_*`, `tintero:expert_cache_decode_hits_total`,
`tintero:expert_cache_decode_lookups_total`, `tintero:expert_upload_mib_total`,
`tintero:expert_disk_read_mib_total`, `tintero:doorbell_stalls_total`). Each `tintero:` series is also sent
under its older `maya:` name for one release; move dashboards to the new prefix. None contain
prompts or key material. A scrape job with a key:

```yaml
scrape_configs:
  - job_name: tintero
    metrics_path: /metrics/prometheus
    authorization: { credentials: your-key }   # sent as "Authorization: Bearer your-key"
    static_configs: [{ targets: ["127.0.0.1:8085"] }]
```

```sh
curl -fsS "$BASE/metrics/prometheus" -H "Authorization: Bearer $KEY" | grep '^llamacpp:requests_processing'
```

## MCP tools

The server can run tools from [MCP](https://modelcontextprotocol.io) servers on the model's
behalf. List servers under `"mcp_servers"` in the config or with `--mcp-config file.json`
(Claude Desktop's `{"mcpServers": {...}}` format), as stdio commands or Streamable HTTP URLs.
The server starts them in the background and names each tool `<server>__<tool>`.

```sh
curl -fsS "$BASE/mcp" -H "Authorization: Bearer $KEY"
```

Tools are offered only when a Chat Completions request asks for them with `"tintero_mcp": true`
(the older `"strata_mcp": true` still works);
every other request behaves as if no MCP server existed. The server then runs the tool loop
itself (at most 8 rounds, tool output capped at 20,000 characters) and the response message
carries a `tintero_mcp` list describing each call (and the same list as `strata_mcp`, for older
clients; streamed chunks carry both fields too).

```sh
curl -fsS "$BASE/v1/chat/completions" \
  -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json' \
  -d '{"messages":[{"role":"user","content":"Add 2 and 3."}],"tintero_mcp":true,"max_tokens":128}'
```

Scope and limits:

- Chat Completions only. `/v1/responses` rejects `tintero_mcp` and `strata_mcp` with 400;
  `/v1/messages` ignores them.
- The request must be `application/json` (415 otherwise) and carry no foreign `Origin` (403), so a
  web page elsewhere cannot trigger tools.
- Tools run on the host with the server's own permissions. Anyone who can reach the port with a
  valid key can use them, so set a key before binding beyond loopback.

## Model state

These llama.cpp-compatible routes are enabled by default. Set `TINTERO_MODEL_MANAGEMENT=0`
or `"model_management": false` in the config to disable them. A nonempty environment setting
wins over the config.

- `POST /models/unload` frees the GPU and RAM (409 while a request is running). The next
  generation request reloads the model.
- `POST /models/load` loads it again, and returns when it is ready.
- `GET /models/sse` streams `{"object": "list", "data": [{"id": ..., "status": {"value": "loaded"}}]}`
  every five seconds, with `loaded`, `unloaded` or `loading`.

When it is off these return 404. `--idle-unload SECONDS` (or `"idle_unload_s"`) does the same
automatically after a quiet period, and `--start-unloaded` (or `"start_unloaded": true`) starts the
server in the unloaded state ([Loading the model on demand](SETTINGS.md#loading-the-model-on-demand)).
`/v1/models` reports the same `loaded`, `loading` or `unloaded` state in `status.value`. Unloading
also ends the vision encoder.

## Runtime controls

- `GET /api/context` reports the context size and its range; `POST /api/context` with
  `{"max_context": N}` reloads the model at a new size, for every client.
- `GET /api/thinking-budget` reports the budget; `POST` with `{"budget": N}` changes it without a
  restart (`"supported": false` when the engine has no cap).
- `GET /api/update` reports the running version (`current`), the latest GitHub release
  (`latest`), whether it is `newer`, and `by_hand`: how to install it for this copy (a git
  checkout, a Docker container or a release archive). The server does not update itself.
  `"enabled": false` when `TINTERO_UPDATE_CHECK=0`.

Both POSTs need `application/json` and no foreign `Origin`, the same rule as MCP. They change the
server for everyone, so protect them with a key.
