# Tintero settings

The [gfx1100 preset](inkling2-mini/ik2-mini-gfx1100.json) supplies the Radeon defaults. See the [HIP guide](HIP-PORT.md) for slot counts, memory use and tested cache sizes.

## Environment and build settings

Use the `TINTERO_*` names below for new configurations. The corresponding
`MAYA_*` spellings remain available. When both spellings appear in the same
source, Tintero uses `TINTERO_*`, even if its value is empty. Existing
`STRATA_*` fallbacks for Python and CMake come after both. Empty values keep
the setting's existing behavior. For example, an empty API key falls through
to the top-level `api_key` in the run config, and an empty gfx1100 preset
override selects the automatic preset.

Export the server settings before running `python -m serve.server`. Settings
marked **yes** in the JSON column can also go in the run config's `env` object.
A non-null entry there takes precedence over the inherited environment for
that setting, including when the two sources use different spellings.
`--api-key` can override the inherited API key.

| Setting | JSON | Default | Effect |
| --- | --- | --- | --- |
| `TINTERO_API_KEY` | | Empty | Requires one of these comma-separated API keys. |
| `TINTERO_MODEL_MANAGEMENT` | | On | Enables the load, unload and model event API. Falls back to the top-level `model_management` setting if empty or unset. |
| `TINTERO_HTTP_BACKLOG` | Yes | 256 | Pending socket connections, with a minimum of 5. |
| `TINTERO_MAX_BODY_MIB` | Yes | 256 | Maximum HTTP request body size in MiB. |
| `TINTERO_REQUEST_TIMEOUT_S` | | 300 | Timeout in seconds for a socket read or write. |
| `TINTERO_QUEUE_PING_S` | Yes | 2 | Seconds between streaming keep-alives while a request is queued. |
| `TINTERO_FAIR_SLICE_S` | Yes | 0 | Seconds of decoding before yielding to another queued request where the engine supports it. Zero disables slicing. |
| `TINTERO_ENGINE_STALL_S` | Yes | 90 | Seconds of inactivity before the stall watchdog can end an engine. Zero disables it. |
| `TINTERO_REQUEST_QUIET_S` | Yes | 900 | Seconds without an engine event for a request before timing it out. Zero disables the timeout. |
| `TINTERO_DRAIN_S` | Yes | 60 | Seconds to wait for a cancelled request to drain where the engine supports it. |
| `TINTERO_ENGINE_QUIT_S` | | 50 | Seconds to wait for the engine to exit after sending QUIT. |
| `TINTERO_ENGINE_WRAP_S` | | 40 | Seconds to let an active request finish on shutdown where the engine supports it. Zero or empty skips the wait. |
| `TINTERO_LOOP_GUARD` | Yes | On | Controls the server's repetition detection. See [the loop guard](#the-loop-guard). |
| `TINTERO_LOOP_GUARD_COLLAPSE_MAX` | | 32000 | Character threshold for repeated message collapse. Zero removes the limit. |
| `TINTERO_PROMPT_MEMO` | Yes | On | Reuses tokenization work for repeated parts of prompts. Set to `0` to disable it. |
| `TINTERO_SERVER_LOG` | Yes | The run config's `log` path, if present | Mirrors server output to this file. Empty or `0` keeps output on the terminal. |
| `TINTERO_UPDATE_CHECK` | Yes | On | Set to `0` to disable release lookups from `GET /api/update`. |
| `TINTERO_RESPONSES_*` | Yes | [Responses limits](RESPONSES.md#settings-and-metrics) | Sets storage, job and event retention limits for `/v1/responses`. The older `TINTERO_GLM_RESPONSES_*` and `MAYA_GLM_RESPONSES_*` names still work. |
| `TINTERO_THINK_RESERVE` | Yes | 1024 | Answer room, in tokens, that a thinking budget keeps when `max_tokens` is 1,024 or less. Also `MAYA_GLM_THINK_RESERVE`. |
| `TINTERO_VIDEO_MAX_FRAMES` | | 240 | Frame limit of a video on the external vision path. Also `MAYA_VIDEO_MAX_FRAMES`. |
| `TINTERO_DEBUG` | | Off | Developer control: one compact log line per request, for diagnosing empty turns. Also `MAYA_DEBUG`. |
| `TINTERO_TURN_TRACE` | Yes | Off | Developer control: timing marks for each turn's preparation. Also `MAYA_TURN_TRACE`. |
| `TINTERO_MOCK_TOK_S` | | Unthrottled | Test control: tokens per second of `--engine mock`. Also `MAYA_MOCK_TOK_S`. |

`TINTERO_CONFIG`, `TINTERO_MODEL`, `TINTERO_HOST` and `TINTERO_PORT` are
[container settings](PRESETS.md#run-a-preset) already using the Tintero prefix.
The standalone gfx1100 package accepts `TINTERO_IK2_PRESET` in its shell
launcher or Compose `.env`. Its older `MAYA_IK2_PRESET` name also works.

CMake accepts `-DTINTERO_ENABLE_HIP=ON`, `-DTINTERO_ENABLE_CUDA=ON`,
`-DTINTERO_ENABLE_METAL=ON`, `-DTINTERO_BUILD_TESTS=ON`, and
`-DTINTERO_QWEN4_RDNA3_WMMA=ON` (default `ON` for HIP builds, enabling native
wave32 FP16 WMMA prompt tiles on `gfx1100`). All three GPU
backends default to `OFF`, and `TINTERO_BUILD_TESTS` defaults to `ON` (honoring
`MAYA_BUILD_TESTS`, `STRATA_BUILD_TESTS` or `BUILD_TESTING` if set). Select one
GPU backend per build directory. The `MAYA_*` and `STRATA_*` equivalents still
work. `IK2_*` names in the [Inkling engine settings](#inkling-2-small) keep
their names.

The other `MAYA_MOCK_*` and the `MAYA_TEST_*` variables are test controls.
Removed native engine settings in the changelog have no Tintero alias. `MAYA_VERSION` is read from the
`VERSION` file, and `MAYA_TOKENIZER` occurs only in tests.

## Loading the model on demand

Two run config keys let one always-running server hold the GPU only while it is used:

```json
"start_unloaded": true,
"idle_unload_s": 600
```

- `start_unloaded` (`--start-unloaded`, default off): the server starts listening in a few seconds without
  starting the engine or the vision encoder, as after an idle unload. The first generation request loads both
  (`/v1/chat/completions`, `/v1/messages`, `/v1/responses` including background jobs, `POST /models/load`, and
  `/v1/load_lora_adapter` when the adapter needs the engine). Requests that arrive during the load wait for the
  same load and show as queued in `/v1/status`. A client that disconnects during the load does not cancel it.
- `idle_unload_s` (`--idle-unload SECONDS`, default 0 = never): after this long without a generation request, the
  engine and the vision encoder end and give back their GPU memory and RAM.

Without `idle_unload_s`, `start_unloaded` logs a note: the first load stays until the server stops.

Status routes never load the model and never reset the idle timer: the web app, `/health`, `/metrics`,
`/metrics/prometheus`, `/status`, `/v1/status`, `/v1/models`, `/models`, `/models/sse`, `/props`, `/slots`,
`GET /api/context`, `GET /api/thinking-budget`, `/mcp`, `/tokenize`, `/detokenize` and `OPTIONS`.
With the model unloaded, `POST /api/context` and `POST /api/thinking-budget` save the new value in the run config
and the next load uses it.

Before the first load, the server reports the facts the engine gave on its last load with the same config: its
context, `--parallel` places and `INFO` fields. It keeps them in
`$XDG_STATE_HOME/tintero/` (`~/.local/state/tintero/`; `%LOCALAPPDATA%\tintero\` on Windows), one
`engine-info-<config>-<hash>.json` per run config. Another model file (path, size or modification time), engine
or argument list makes the file stale. Without a valid file, the context comes from `--max-context` in `args`,
then from the GGUF's trained context; the other fields stay empty. Deleting the files is safe. A directory
that cannot be written only means empty fields until the first load.

Checks that need a running engine (Qwen4 image input, live LoRA support) run after each load instead of at
start. A failed load or check returns 503 with the reason, `/health` shows it in `load_error`, and the next
request tries again. Stopping the server during a load ends the half-started engine.

A request that asks for `ablate`, `logit_bias`, `ignore_eos` or `logprobs` before the first load waits for the load,
even with a saved file, and then runs or gets the usual 400 from what the loaded engine supports. A streamed one
sends no headers or keep-alives until then. Until the first load, `ablate.why` in `/health` and `/props` says that
the model is not loaded yet, unless the saved facts list a refusal direction.

## Speculation pacing and NemoChonk suffix drafts

Inkling and NemoChonk compare the measured time per token with and without speculation, and pause speculation
while it is slower. These settings apply to both engines. `IK2_DRAFT_DETERMINISTIC=1` turns the timing off for
Inkling. To keep the comparison current, one token in every 65 steps is decoded without speculation when no other step
was. A single slow step is ignored. Repeated slow steps move the average.

| Setting | Default | Effect |
| --- | --- | --- |
| `TINTERO_SPEC_PAUSE_TOKENS` | `60` | Tokens to decode one by one after speculation proves slower. `0` never pauses. |
| `TINTERO_SPEC_PAUSE_MARGIN` | `1.05` | Pause when speculation costs more than this many times the plain time per token. Minimum `0.5`. |
| `TINTERO_SPEC_PROBE_PASSES` | `2` | Speculative passes measured after a pause before deciding whether to pause again. |
| `TINTERO_SPEC_EWMA_ALPHA` | `0.2` | Weight of the newest timing in the moving averages, above `0` and up to `1`. |
| `TINTERO_SPEC_TRUST_MIN_PROB` | `0.25` | Inkling with DFlash2 only. Drop drafts once the estimated chance of accepting the whole prefix falls below this value. |

NemoChonk can also draft tokens by copying text that already appeared in the conversation:

| Setting | Default | Effect |
| --- | --- | --- |
| `TINTERO_NEMOCHONK_SPEC` | `0` | Set to `1` to enable suffix drafts. **This can change answers**, even with greedy decoding or a fixed seed, and two identical runs can differ. See [NemoChonk](nemochonk/README.md#memory-and-features). |
| `TINTERO_NEMOCHONK_SUFFIX_MIN_MATCH` | `6` | Tokens that must match before drafting. Useful range `4` to `24`. Values above `24` stop repeated-text matches. |
| `TINTERO_NEMOCHONK_SUFFIX_MAX_DRAFT` | HIP `3`, CUDA `7` | Maximum suffix length. HIP accepts 1–15 and CUDA accepts 1–7. On HIP, values above 3 also allow a text match to extend a serial MTP draft. See [Strix Halo](nemochonk/STRIX_HALO.md#wide-verification). |
| `TINTERO_NEMOCHONK_SUFFIX_EDIT` | `1` | Learn small replacements while copying the prompt. `0` drafts exact copies only. |

## Persistent image projections

Add this `cache` object to the existing `vision` section of the run config to
reuse image projections after restarting Tintero.

```json
"cache": {
  "directory": "/home/me/.cache/tintero-image-projections",
  "max_bytes": 536870912
}
```

The cache is off when `vision.cache` is absent or `max_bytes` is zero. Use a
dedicated directory whose parent already exists. Tintero creates the directory
with private access. On Unix, an existing directory must belong to the server
user and disallow group and other access. On Windows, use a new directory so
Tintero can set its access control list.

The limit includes each image projection's header and checksum. Tintero evicts
entries by their last access on disk. The cache stores image projections
only. Source images and video frames stay out of it. Use the same byte limit
for servers that share a directory. To clear it, stop those servers and delete
the directory.

Startup reads the encoder executable, projector and model GGUF files, including
all model shards, to fingerprint their contents. Changes to the image, these
files or projection settings cause a cache miss. Restart Tintero after replacing
model files. An unavailable cache falls back to regular image encoding.

## When the engine stops an answer

An answer ends with `finish_reason` "length" (Anthropic: `stop_reason` "max_tokens"; Responses: status "incomplete"
with reason "max_output_tokens") only when it reached its token limit or the context. When the engine stops an
answer itself because of an error - a GPU's fault, a failed decode step, numbers gone non-finite - the request ends
with that API's own error instead, never with a finish reason a client would take for the limit:

| API | Streamed | Not streamed |
|---|---|---|
| OpenAI chat completions | the text already sent stands; then a `data: {"error": {"type": "server_error", ...}}` chunk and `data: [DONE]` (no `finish_reason` chunk) | HTTP 422, `{"error": {"type": "engine_error", "code": "engine_error", "message": ..., "partial_text": ...}}` |
| Anthropic messages | the text already sent stands; then `event: error` (`api_error`), no `message_delta` with a `stop_reason` | HTTP 422, `{"type": "error", "error": {"type": "engine_error", "message": ..., "partial_text": ...}}` |
| Responses | `response.failed` with `error.code` "server_error" | HTTP 422, the response with status "failed", `error.code` "engine_error" and `error.partial_text` |

The documented finish reasons have no "error" value (OpenAI's are stop / length / tool_calls / content_filter /
function_call, Anthropic's end_turn / max_tokens / stop_sequence / tool_use / pause_turn / refusal), so a new one
would be read as a normal end by some clients; the error forms above are the ones every client handles (the OpenAI and
Anthropic SDKs raise an error on them). A request that is not streamed gets 422, not a 5xx: the SDKs send a 5xx,
408, 409 or 429 again by themselves, which would run the same long answer once more without the client seeing the
error. Its error carries what the answer had written before it: `partial_text` and `partial_reasoning` when it was still thinking, less the last few tokens the loop guard still held
back. The message says how many tokens the answer had and points to the engine's
log for the cause. After a GPU fault the engine exits, and the next request
starts a fresh one.

## The thinking level and the thinking budget

Two config settings shape the thinking, and only one of them counts tokens:

| Setting | What it is |
|---|---|
| `"thinking_budget"` | The token cap for reasoning. Inkling-2-Mini defaults to 0, which leaves reasoning uncapped. |
| `"reasoning_effort"` | The thinking level when a request leaves it out. Inkling accepts `none`, `auto`, `low`, `medium`, `high`, `xhigh` and `max`. |

Set `thinking_budget` in the preset or POST a JSON body such as `{"budget":2048}` to `/api/thinking-budget`.
Chat Completions, Responses and Messages also accept a per-request override. Zero disables the cap for that request.
Inkling counts reasoning tokens
and opens an answer segment at the cap. If the output limit binds first, the server reserves
a quarter of it (up to 1024 tokens) for the answer. Inkling reads the cap from the top-level JSON setting, outside `env`.
Anthropic's `thinking.budget_tokens` selects an effort level. The hard cap uses `thinking_budget`.

An invalid `reasoning_effort` in the preset stops startup before the model loads.

## The loop guard

A quantized model, greedy above all, can fall into a loop: the same sentence, number sequence or block of code again
and again until `max_tokens`. The server watches every answer for one, in both the thinking and answer channels.

- **What counts as a loop:** the end of what was written is one block of 8-2048 tokens repeated exactly, back to back
  (4 times for a block under 32 tokens, 3 times for a longer one), over 96 tokens at least. In the thinking it takes
  more: 5 and 4 times, over 192 tokens at least (reasoning that drafts a plan again is not a loop). A table's rows,
  an array, a name used over and over or code lines alike are not exact copies of one block back to back, so they go
  on untouched. The check costs a few microseconds a token.
- **The first loop** (the first and second in the thinking): the repeats not sent yet are dropped and the model goes
  on from there with a mild repetition penalty (1.15 over the last 2 x the block's length, at least 128 tokens) for
  the next 2 x the block's length + 128 tokens; then the request's own sampling again.
- **A third loop in the thinking:** the thinking is closed (the model's own end-of-thinking token) and it answers,
  with the same short penalty at first. The thinking is never ended any other way: the answer always follows.
- **A second loop in the answer, or a fourth in all:** the answer ends there (`finish_reason` "stop"). When no answer
  text was written yet (a model without an end-of-thinking token, looping while it reasons), the answer says so in
  one line instead of ending empty.
- **Streaming:** the stream is at most 64 tokens behind the model. Tokens that repeat what came before them are held
  back only for that short tail; a block the model copies from earlier in its output (a draft written again, a
  restated plan) streams on as it is written. What was sent stays; a loop's repeats past the tail are cut from what
  follows.
- **Nothing changes without a loop:** the same engine calls with the same sampling, the same tokens.
- **Across turns (agents):** an agent can loop with every answer short and fine - the same tool call, the same result,
  the same call again. When a request ends with tool results and its last call (name, arguments and result all the
  same) is the 3rd of its kind among the last 12 calls since the user's last message, a short message follows that
  result, marked as the server's: the call gave nothing new, so use what is there, try a different approach or answer.
  Only that prompt changes; the model goes on. A command run again after an edit gives another result, so it does not
  count. The note is worded differently at the 3rd, 4th and 5th run; the last one says a block comes next. A call
  made again after those three notes is **blocked**: it never reaches the client, the server answers it in the prompt
  ("not run") with a firmer note and the model goes on in the same answer, its thinking started for it a step away from
  the call (worded differently each time). It is never stopped: if it writes the blocked call again, the same happens,
  a little hotter (temperature +0.15 a time from the 2nd, at most 1.5), until it does something else. A user's bare
  "continue" / "proceed" / "ok" does not start the count over, and the model is told at once which calls stay blocked.
  Within a row of the same call, a result that differs only in numbers or garbled bytes counts as the same (not for a
  wait with `sleep`). Blocks count in `/metrics`
  `loop_guard.tool_blocked` and `tintero:loop_guard_tool_blocked_total`.
- **A conversation that repeats itself:** once one piece of the model's own text turns up in 3 of its messages (or
  one call with the same result has run 3 times), the prompt leaves out what the model already wrote: a sentence of
  its reasoning or a paragraph of its answer text that it wrote before, and a tool round whose calls and results all
  repeat earlier ones with nothing new said. The model then reads what it found once, not dozens of copies of the
  same thoughts to go on from (GLM-5.3 had one sentence 543 times in an 88K prompt). Only the prompt changes, and each
  message depends only on the ones before it, so the next request's prompt starts the same and the cache holds.
  Counted in `loop_guard.collapsed` and `tintero:loop_guard_collapsed_total`.
- **An answer that ends the turn with nothing new:** in a conversation that repeats itself a model can end its turn
  with its own words about the loop ("OK - the loop guard is right. Break out: use what I have") or with what it
  already said - and the agent stops there while the work is not done. Such an answer goes on: a short user message,
  marked as the server's, follows it ("do not stop here, the task is not done: take the next concrete step") and the
  model continues in the same answer. An answer with anything new in it - a finding, an answer to the user, one line
  of it - ends the turn as always, however short it is, and so does any answer after 3 such notes in one answer. An
  answer to the user is never kept going: when the request ends with a user message, not a tool result, the model is
  answering the user, and a sentence said again across user turns is the user asking the same kind of thing again,
  not a loop (#921). The reasoning is not re-opened: it was closed before the answer went out, so the model goes on
  in the answer's own channel (a client sees the answer continue, not its thinking rewritten, with a paragraph break
  before the continuation). Counted in `loop_guard.kept_going` and `tintero:loop_guard_kept_going_total`.
- **A turn-end marker inside the thinking:** a model that quotes these markers, or writes about them, wrote them in its
  thinking - and there the server ended the turn (or the engine itself, at its EOS token): the thinking was cut off
  and the answer never came. Inside the thinking such a marker is the model's text, not the turn's end: the server
  skips the marker's token and the thinking goes on; at the engine's own end-of-sequence token it goes on from the
  quote with a short note as the server's (at most twice), and the thinking continues in its own channel. In the
  answer a marker other than the engine's own EOS token, written as text - quoted in inline code or a code fence, or
  inside a tool call's arguments - is text too; a marker spelled out of ordinary pieces in the answer's prose still
  ends it, and so does the engine's EOS token there (a call cut off by it is incomplete, not failed).

The server window gets a line for each loop broken (`[tintero] loop guard: a 19-token block 5 times in the answer at
token 1,763: repeats dropped, a short repetition penalty`); `/metrics` marks that request (Loop guard,
on hover what it did) and counts the loops since the start, as do `/metrics` (`loop_guard`) and
`/metrics/prometheus` (`tintero:loop_guard_*_total`, also under the older `maya:` prefix for one release; the notes across turns: `[tintero] loop guard: `bash` 3 times with the
same arguments and result: a note after it`, `tintero:loop_guard_tool_repeats_total`).

Off for the server: `TINTERO_LOOP_GUARD=0`, or `"loop_guard": false` in the run config. A request can choose for itself
with `"loop_guard": false` (or `true`) beside its sampling fields (Chat Completions, Anthropic Messages).

## Parking inactive conversations on disk

Use an existing private directory on a local SSD. The native CUDA and HIP engines use temporary files.
Set `TINTERO_SLOT_DISK_DIR` to choose their location. The system temporary directory is the default
and may be a RAM filesystem. The files contain unencrypted model state and disappear when closed.
To reuse prompts across restarts, see [Persistent text prefixes](#persistent-text-prefixes).

For Qwen4, this example keeps one conversation active and up to seven inactive, with 1 GiB
of RAM and 16 GiB of disk space for parked payloads. Add these values to the run config.

```json
{
  "env": {
    "TINTERO_QWEN4_PREFIX": "1",
    "TINTERO_QWEN4_BATCH": "1",
    "TINTERO_QWEN4_CACHE_SLOTS": "8",
    "TINTERO_QWEN4_SLOT_PARK_MIB": "1024",
    "TINTERO_QWEN4_SLOT_DISK_MIB": "16384"
  }
}
```

For Inkling use `IK2_BATCH=1`, `IK2_CACHE_SLOTS=8`, `IK2_SLOT_PARK_MIB=1024` and
`IK2_SLOT_DISK_MIB=16384`. Each conversation can use the full requested context.
The engine keeps the active KV allocation on the GPU. Multiple Inkling slots disable
elastic VMM and slab growth, so check the VRAM required for the selected context.

With disk enabled, the engine packs live rows and moves the least recently used RAM entries to disk.
Set the RAM budget to zero for disk-only parking. The budgets cover retained payloads.
Allow additional RAM for session metadata, checkpoints, OS file caching and up to two payloads
during a swap. One background writer runs at a time. Switching again may wait for it.
Restoring a prefix reads and checks the file synchronously before uploading it to the GPU.
Oversized entries, I/O errors and damaged files cause a fresh prefill.

Check `slot_disk_mib` in `/health`. Enable `TINTERO_QWEN4_BATCH_TRACE=1` or `IK2_SLOT_TRACE=1`
to log restored bytes and file read time. To compare cold prefill, RAM and disk on a single model,
run the following with the server stopped. The benchmark uses synthetic token IDs, switches between
three prompts and checks the first prompt's greedy output on return. It reports time to first token,
reused tokens and memory. File reads may hit the OS page cache.

```sh
python3 tools/prefix_disk_bench.py --engine build/tintero --model /path/to/model.gguf --directory /path/to/ssd
```

## Persistent text prefixes

Two experimental settings cover [edited prompts and dedicated servers](PREFIX-REPLAY.md).
`IK2_PREFIX_STEP` enables interior checkpoints on looped Inkling.
In `serve/server.py`, `TINTERO_WORKER_DOMAIN` binds a dedicated native worker to the single
`api_key` in its private server config. Leave this option unset for ordinary servers.
An explicit empty domain is a configuration error.
Both are off by default. On looped Inkling on gfx1201, either setting requires
`ROCBLAS_USE_HIPBLASLT=0` for disk reuse. Otherwise the engine keeps RAM reuse and logs a warning.

The native engine can keep text prompts it has read on disk, so a restarted engine (a new start, a
crash, a stop for being stuck) goes on from there instead of reading them again. After restarting,
load the same model and send the conversation history as usual. The client still manages the chat
history. Model startup and processing new tokens still take time.

This feature is off by default. Create a dedicated local directory owned by the account running
the engine, for example with `install -d -m 700 "$HOME/.local/share/tintero/prefixes"`, or on Windows
a folder in your user profile such as `%LOCALAPPDATA%\tintero\prefixes` (other accounts cannot read it
there). Set the variables in the engine environment. Use the absolute path visible to the engine in
a JSON run config. The example allows up to 8 GiB.

```sh
export TINTERO_PREFIX_PERSIST_DIR="$HOME/.local/share/tintero/prefixes"
export TINTERO_PREFIX_PERSIST_MIB=8192
```

**Qwen4** (Linux and Windows) saves KV rows and recurrent state at the last complete chunk
boundary strictly before the prompt ends. The first checkpoint needs at least
`TINTERO_PREFIX_PERSIST_STEP` rows (default 16384). Subsequent checkpoints need at least that many
additional rows since the last matching checkpoint. After a restart the engine loads the longest
matching checkpoint and reads the remaining tokens to compute the logits.

A session that still holds the rows it saved or loaded appends only the new rows and state. If the
engine has recomputed those rows or the conversation was edited near the end, it writes a replacement
file and retires the previous one only after publication. Both files must fit the budget during this
operation. A prompt that branches well before the end gets a separate file. Reducing the budget evicts
older files as soon as the engine opens the cache.

- Requires `TINTERO_QWEN4_PREFIX=1`. DFlash and LoRA engines are excluded, and so are ablated requests,
  image requests and requests with system-prefix hints.
- Saving copies the new rows from the GPU once the prompt is read, before the reply, in segments of at
  most 4096 tokens (about 50 MB for Qwen4 35B): host memory holds one segment at a time, and the reply waits
  for all but the last write. Loading needs host memory for the whole prefix.

**[Muse Glimmer](glimmer/README.md#checkpoints-in-ram-and-on-disk)** (Linux and Windows) stores shared
128-token blocks instead of one file per conversation. It can resume at the end of a prompt, at regular
intervals inside it (`TINTERO_GLIMMER_CHECKPOINT_STEP`, default 16384) and where prompts part. Resident
reuse must be enabled. The RAM tier (`TINTERO_GLIMMER_ARCHIVE_MIB`) is optional. The API reports the
selected tier in `timings.cache_tier`.

**Inkling** (Linux) with `IK2_PREFIX_STEP=0` saves each completed text prompt, including its KV, recurrent state and final logits,
before generating the reply. An exact match can use the saved logits; for an extended prompt it resumes
at the saved length. It requires a single GPU, `IK2_BATCH=1`, contiguous or VMM-backed KV and no drafter
(select `IK2_KV_SLABS=0` for the contiguous layout on HIP if needed). Allow RAM for one additional packed
snapshot and disk bandwidth for each new prompt.

For Inkling-2-Mini through the HTTP server, set `IK2_ABLATE_MODE=off` in the engine environment
before startup. The default `auto` can load a direction even when a request sets `ablate: false`.
A loaded direction, startup `--lora` or live LoRA (`lora_directory`) disables persistence.
If the startup log says `persistent prefix disabled`, check the reason it gives. To verify a disk hit,
wait for `persistent prefix: saved_tokens`, restart with the same files, settings and cache directory,
then repeat the prompt and check for `persistent prefix: loaded_tokens`.

With a positive `IK2_PREFIX_STEP` and persistence configured, looped Inkling uses
[interior checkpoints](PREFIX-REPLAY.md#restarting-after-an-edit) instead. A restart always
replays a suffix. The disk interval defaults to the in-memory step. An explicit
`TINTERO_PREFIX_PERSIST_STEP` can space the writes further apart. Use a fresh directory
for this experiment. If the disk profile is unsupported, the worker keeps only RAM points.

**NemoChonk** (Linux and Windows) uses the same files and checkpoint interval as Qwen4: rows and recurrent
state at the last complete chunk before the prompt ends. It needs no other setting. See its
[prompt cache](nemochonk/README.md#prompt-cache).

All four engines share these rules.

- The persistent budget is independent of temporary slot parking. A single slot works.
- Files contain **unencrypted token IDs and model state**. Use a separate directory per trusted user and
  engine. One process holds the directory lock. A busy or unsafe directory disables persistence. To
  clear the cache, stop the engine and remove the dedicated directory. Unsetting the variables stops
  future use and leaves existing files on disk.
- At most 64 files share the budget (Glimmer has no file limit). The engine evicts the least recently used and removes files unused
  for seven days. After an interruption Qwen4, Glimmer and NemoChonk return to the last complete
  checkpoint. Inkling can lose the newest prompt.
- Matching requires the same executable and GGUF files (file identity, size and timestamps), context size,
  compatible engine settings and matching token IDs. Changing builds or moving weights invalidates the
  entries. A missing, incompatible or damaged entry falls back to prompt processing.
- Qwen4 entries still match after a change to `TINTERO_QWEN4_VRAM_RESERVE_MIB`,
  `TINTERO_QWEN4_HOST_CACHE_MIB`, `TINTERO_QWEN4_SLOT_PARK_MIB`, `TINTERO_QWEN4_SLOT_DISK_MIB`,
  `TINTERO_QWEN4_CACHE_SLOTS` or `TINTERO_QWEN4_BATCH_TRACE`. The exceptions are a reserve that makes the
  engine lower its prefill chunk (logged as `Qwen4 low VRAM`) and turning slot parking on or off. After any
  other `TINTERO_QWEN4_*` change the entries do not match. They stay on disk until evicted.

**Optional disk compatibility label.** Set `TINTERO_PREFIX_SCOPE=profile-v1` in the native
worker environment to distinguish runs that use the same private cache directory. An unset
or empty value keeps the original matching rules. The label alone enables neither disk
persistence nor sharing. Changing or removing it gives a cold start unless a matching
entry for that profile is still on disk.

The label applies to the whole process. Use a nonsecret value and a separate private
directory per trusted user and engine. Labels provide no authorization or per-request
isolation. Labels in a single directory share its lock, eviction policy and budget.
The [dedicated server](PREFIX-REPLAY.md#one-trust-boundary-per-worker) supplies its own
compatibility label and creates a private subdirectory per credential and domain for disk replay.

Scoped entries also check `ROCBLAS_USE_HIPBLASLT`, `ROCBLAS_USE_HIPBLASLT_BATCHED`,
`ROCBLAS_DEFAULT_ATOMICS_MODE`, `HIPBLASLT_TUNING_OVERRIDE_FILE`, `CUBLAS_WORKSPACE_CONFIG`
and `NVIDIA_TF32_OVERRIDE`. Qwen4 and Inkling include the GPU profile. Inkling checks the
weight formats chosen at load time. Device checks are unchanged for Glimmer and NemoChonk.
Use a fresh label or directory after changing hardware, drivers,
libraries or tuning files. A path in the environment does not track file contents.

For looped Mini on gfx1201, use `ROCBLAS_USE_HIPBLASLT=0` for scoped whole prompts and for
[interior checkpoints](PREFIX-REPLAY.md#restarting-after-an-edit). Otherwise the worker
skips disk reuse for these cases.

To test with synthetic prompts, add `--restart` to the benchmark. It uses a private temporary directory,
starts a new engine for each request and checks greedy output for the original prompt and a four-token
extension against cold runs. It reports engine startup separately from time to first token. For Qwen4 the benchmark
defaults to a 1024-token save interval unless `TINTERO_PREFIX_PERSIST_STEP` is set. It checks reuse
against the last saved boundary. Inkling restores the entire original prompt.

```sh
python3 tools/prefix_disk_bench.py --restart --engine build/tintero --model /path/to/model.gguf --directory /path/to/ssd --depth 32768 --context 36864
```

## Qwen4 on two CUDA GPUs (experimental)

Use `"gpu": [0, 1]` in a single-sequence Qwen4 MoE configuration or pass `--gpus 2` to the native engine.
The first visible GPU holds attention, KV and recurrent state, the router, shared experts and output.
The second holds all routed experts of selected layers. At startup the loader measures free VRAM on
GPU 1 after allocating scratch, leaves the configured VRAM reserve, and selects remote layers with a
decode step-cost heuristic. The heuristic accounts for GPU 0 residency and expected cache hit rate,
P2P versus pinned-host transfer cost, and GPU 0 vs GPU 1 memory bandwidth. If offloading would not
improve estimated step cost over GPU 0 alone, the loader keeps all routed experts on GPU 0 and frees
GPU 1 scratch. The remaining layers use the usual GPU 0 memory plan. Placement stays fixed for the
life of the engine.

```bash
CUDA_VISIBLE_DEVICES=0,1 ./build/tintero --model "$QWEN_GGUF" --gpus 2 --ctx 2048 --tokens 1,5,17,42,99,3 --gen 32
```

- `TINTERO_QWEN4_GPU1_MIB` caps the space for expert weights on GPU 1. Leave it unset for automatic
  sizing. If a whole layer cannot fit, startup fails. On unequal cards try both orders.
- `TINTERO_QWEN4_GPU1_HOST=1` forces transfers through pinned host memory. This is also the fallback
  when either direction lacks peer access. Otherwise the engine uses `cudaMemcpyPeerAsync`.
- `TINTERO_QWEN4_GPU1_TILE` overrides the token tile size sent to GPU 1 per pipelined batch
  (default `512`, capped at `1024`). Prefill chunks at or above the MMA threshold run grouped
  tensor-core MoE kernels on GPU 1 with double-buffered transfer/compute overlap.
- `TINTERO_QWEN4_GPU1_PROFILE=1` measures copies, GPU 1 compute and GPU 0 stream waits with CUDA events.
  It defaults to off. See [Doctor](DOCTOR.md#qwen4-remote-experts-on-gpu-1) for the phase counters and timing limits.
- `TINTERO_QWEN4_GPU1_COST=0` disables the step-cost heuristic and restores legacy size-only placement
  (fills GPU 1 with the largest layers that fit). Defaults to `1`.
- Use a single text sequence without a draft model, LoRA, slot parking or CPU reference mode.
  The two-GPU path disables embedded MTP, CUDA graphs and persistent prefix storage.
  Qwen3.5 dense and HIP still require a single GPU.

For a small synthetic check, run `python3 tools/qwen4_gpu_parity.py build/tintero --two-gpu` with
NumPy and two visible CUDA devices. It compares greedy tokens and prompt logits with a one-GPU
control for partial placement, full placement and pinned host transfers. The engine logs the layers on
GPU 1 and prints the number of prompt and decode rows sent there on normal shutdown. Check throughput
separately. The transfer and compute streams can overlap across tiles within a remote layer.

## Qwen4 concurrent batching

By default the native Qwen4 engine serves one active request at a time. Set `TINTERO_QWEN4_BATCH` to serve multiple concurrent conversations on one GPU; admission is independent of the 16-token speculative verification window and scales down automatically when VRAM is tight.

| Variable | Default | What it does |
| --- | --- | --- |
| `TINTERO_QWEN4_BATCH` | `1` | Requested concurrent active slots on one GPU (`1` to `32`, with or without MTP / DFlash2 drafters, block projection, or live LoRA). Actual `active_slots` is clamped to what fits in free VRAM plus shrinkable expert cache after reserving per-slot state and batch workspace scratch. |
| `TINTERO_QWEN4_RDNA4_BATCH_VERIFY` | off | Experimental [grouped MTP verification](qwen4/FOUR_SESSIONS.md) on gfx1201 for two to four resident Qwen4 MoE requests with Q8 KV and compact candidates. Replaces the default exact MTP verification with fast arithmetic, unless `TINTERO_QWEN4_VERIFY_DECODE_MATH=1`. Where it cannot run, the engine prints the reason at startup and ignores it. Does not change admission or context limits. |
| `TINTERO_QWEN4_RDNA4_SHARED_HEAD` | off | Experimental [shared Q6_K output projection](qwen4/FOUR_SESSIONS.md#sharing-decoded-q6_k-weights) on gfx1201. Requires grouped verification and the K-quant GEMV path. Uses four Wave32s per pair of vocabulary rows for 12, 15 or 16 verified tokens. |
| `TINTERO_QWEN4_RDNA4_BATCH_PLE` | off | On gfx1201, queue grouped MTP indices before the first block for a host PLE table in block 1. Also allow the optional packed PLE cache with two to four slots after budgeting for all contexts. See [measurements](qwen4/FOUR_SESSIONS.md#ple-and-recurrent-launches). |
| `TINTERO_QWEN4_RDNA4_BATCH_RECURRENT` | off | For grouped verification on gfx1201, run one convolution and one DeltaNet update per supported recurrent layer across all requests. |
| `TINTERO_QWEN4_RDNA4_BATCH_ROLLBACK` | off | For batched MTP on gfx1201, replay DeltaNet across layers and restore aligned snapshots in two launches per rejected sequence. Requires 128-wide state and at most 48 layers. |
| `TINTERO_QWEN4_RDNA4_BATCH_IQ` | off | Specialize packed 2048 × 512 IQ experts in [grouped verification](qwen4/FOUR_SESSIONS.md#iq-experts-router-and-mtp-inputs). Two routed slots share decoded down weights. |
| `TINTERO_QWEN4_RDNA4_BATCH_ROUTER` | off | Fuse the 256 FP32 router outputs and the shared expert gate into one grouped GEMV on gfx1201. Requires grouped verification and width 2048. |
| `TINTERO_QWEN4_RDNA4_BATCH_DRAFT` | off | For two to four resident slots on gfx1201, pass up to four MTP input IDs and the position in the embedding launch when the table is on the GPU. Read chained residuals directly. |
| `TINTERO_QWEN4_RDNA4_BATCH_MIXER` | off | In grouped gfx1201 verification, use a wave per token to combine the four residual streams of the fused Q8 mixer on five to eight rows. |
| `TINTERO_QWEN4_RDNA4_GROUP_PROXY` | off | On gfx1201 with `TINTERO_QWEN4_RDNA4_BATCH_DRAFT`, share the 1-bit MTP vocabulary screen across two to four resident text requests at width 2048. Each request keeps its own candidate set, chain and pool state. |
| `TINTERO_QWEN4_RDNA4_PACKED_Q5` | off | During grouped gfx1201 verification, specialize Q5_K reads at width 4096 for five to eight rows and load adjacent Q8_1 scale and sum pairs at width 2048 for seven or eight rows. |
| `TINTERO_QWEN4_RDNA4_DIRECT_QSA` | off | In grouped gfx1201 verification and eligible MTP drafts, accumulate directly into each query's histogram for three or four queries and at least 8192 pools when QSA row scoring is enabled. |
| `TINTERO_QWEN4_MAX_PREFILL` | `0` | Reject a prompt when the tokens remaining after checkpoint restoration exceed this limit. Replayed partial chunks count toward the limit. Zero disables the check. |
| `TINTERO_QWEN4_CACHE_SLOTS` | `TINTERO_QWEN4_BATCH` | Total reusable prefix slots (`TINTERO_QWEN4_BATCH` to `64`). With `TINTERO_QWEN4_PREFIX=1`, slots beyond `active_slots` use the RAM and disk budgets below. |
| `TINTERO_QWEN4_SLOT_PARK_MIB` | `0` | Host RAM budget in MiB (`0` to `65536`) for parked conversation prefixes beyond `active_slots`. |
| `TINTERO_QWEN4_SLOT_DISK_MIB` | `0` | Additional disk budget in MiB for [inactive conversations](#parking-inactive-conversations-on-disk). Zero disables disk writes. |

See [docs/qwen4/README.md](qwen4/README.md#concurrent-requests-and-prefix-slots) for examples and benchmark commands.

## Qwen4 block projection

The native Qwen4 CUDA engine can load a rank-2 projection for the 2048-wide target model. It
projects the attention or recurrent output and the MoE output before each is added to the
residual stream. The same setting applies while reading the prompt, decoding and verifying drafts.

| Variable | Default | What it does |
| --- | --- | --- |
| `QWEN4_ABLATE_VEC` | bundled (`tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32`) via server; unset when calling `tintero` directly | Path to raw little-endian float32 directions in model layer order. Each layer has two consecutive 2048-float rows, including layers outside the selected range. The loader orthonormalizes each pair with Gram–Schmidt. When launched through `serve/server.py`, `tintero.py`, `START-TINTERO.bat` or Docker, Tintero automatically loads the bundled Qwen4-35B-A3B direction (`8:36`, scale `1.55`) while keeping ablation off by default per request. Set `QWEN4_ABLATE_VEC=` (empty) to skip loading any direction. |
| `QWEN4_ABLATE_LAYERS` | `8:36` | Half-open range of zero-based target layers, specified as `LO:HI`. |
| `QWEN4_ABLATE_SCALE` | `1.55` | Positive finite scale applied to both directions. |
| `QWEN4_ABLATE_RANK`, `QWEN4_ABLATE_SITE` | `2`, `block` | These are the supported rank and projection site. |
| `QWEN4_HEAD_BITPLANE` (alias `TINTERO_QWEN4_HEAD_BITPLANE`) | `auto` | Exact 2-stage Cauchy-Schwarz bit-plane LM head for greedy decoding and speculative verification on CUDA SM 80+ (`Q8_0`, `Q6_K`, `Q4_K`, `Q5_K`; CUDA-graph safe, 0 false negatives). Streams a coalesced 4-bit upper plane (~50% bandwidth) via INT8 Tensor Cores (`m16n8k32`), tightens the bound with a 1-warp exact seed pass, and evaluates exact FP32 dot products only on surviving 16-row tiles. `auto` enables when all experts fit on GPU with >= 512 MiB spare VRAM and `TINTERO_QWEN4_HEAD_PROXY` is off; `1` forces it and reserves its VRAM upfront; `0` disables it. |

The stock presets load the bundled direction automatically and keep ablation off by default,
so requests get the stock model unless they pass `"ablate": true`. To enable ablation by default
for all requests (still overridable per request with `"ablate": false`), set `"sampling": {"ablate": true}`
in a preset, and optionally point `QWEN4_ABLATE_VEC` to a custom file:

```json
{
  "env": {"QWEN4_ABLATE_VEC": "models/local-directions.f32"},
  "sampling": {"ablate": true}
}
```

To prevent the server from loading any direction at startup (so `"ablate": true` returns HTTP 400),
set `QWEN4_ABLATE_VEC=` (empty) in the environment or preset `env`.

In Chat Completions, Responses and Anthropic Messages, an explicit `"ablate": true` or
`"ablate": false` wins over `sampling.ablate` and the preset's `ablate.default` fallback.
Omission or `null` uses that default, which is off if neither is set. `/health` and `/props`
report the engine's actual availability and effective default. With no direction loaded,
requests use the stock model and an explicit `true` returns HTTP 400. Both Qwen4 and Inkling
support per-request toggling in serial and batched serving when a direction is loaded.

Qwen4 and Inkling both partition saved prefix reuse by effective ablation mode so ablated and
non-ablated prefixes never mix. In Qwen4, batched serving (`TINTERO_QWEN4_BATCH > 1`) supports
mixed ablated and stock requests in the same decode step and isolates resident and parked slots
by mode. Live adapter serving can retain both modes up to its host RAM budget. When CUDA Graphs
are enabled, each engine captures graphs per mode on first use.

## Qwen4 GGUF LoRA

On the native CUDA engine, use `--lora PATH[:SCALE]` for each startup adapter. For a server, add the same flags to the run config's `args` array.

```sh
tintero --serve --model model.gguf --max-context 8192 --lora "adapters/style.gguf:0.5" --lora "adapters/domain.gguf"
```

```json
{
  "args": ["--serve", "--model", "model.gguf", "--max-context", "8192",
           "--lora", "C:\\adapters\\style.gguf:0.5", "--lora", "C:\\adapters\\domain.gguf"]
}
```

The default scale is `1`. Negative scales invert the contribution. A zero scale validates the file and skips its contribution. Tintero adds each adapter's `scale * alpha / rank * B(A(x))` in argument order. The rank comes from the tensor pair. A missing or zero GGUF alpha uses the user scale directly, as in llama.cpp. [llama.cpp projection code](https://github.com/ggml-org/llama.cpp/blob/2d4f84836/src/llama-graph.cpp#L2003-L2019)

Use GGUF LoRA files for the exact `qwen4exp` base. Supported targets are attention Q, K, V and output, recurrent SSM output, shared expert gate, up and down, and routed expert gate, up and down. An adapter for fused expert gate/up must target the fused tensor in the base. Factors may be F32, F16 or BF16.

The adapter stack is fixed for the engine process. Prefill, decode and DFlash2 verification use the same stack. Routed factors stay in GPU memory and follow the model's expert IDs, including when the base expert weights use an offload cache. Resident CUDA Graphs reuse the same factors. Inkling uses the same repeatable `--lora PATH[:SCALE]` syntax for attention projections (`attn_q`, `attn_k`, `attn_v`, `attn_gate`, `attn_output`) and routed experts (`ffn_gate_up_exps`, `ffn_down_exps`) on both CUDA and HIP builds.

### Serve adapter aliases

Set `lora_directory` in a native Qwen4 or Inkling run config whose engine arguments load the base model. The directory must exist and be writable only by trusted operators. Live aliases require model management and a build that supports live LoRA. Both engines can serve multiple slots. Inkling groups ready requests by adapter generation and rotates between groups after each decode step. Startup `--lora` and live aliases are separate modes.

```json
{
  "lora_directory": "/srv/tintero/adapters",
  "lora_cache_mib": 256,
  "model_management": true
}
```

With the server running, load a local GGUF under that directory, list the models, and send the alias as `model`. Use the configured API key if the server requires one.

```sh
endpoint=http://127.0.0.1:8085
curl -fsS "$endpoint/v1/load_lora_adapter" \
  -H "Authorization: Bearer $TINTERO_API_KEY" -H 'Content-Type: application/json' \
  -d '{"lora_name":"qwen4-style","lora_path":"style.gguf","scale":0.5}'

curl -fsS "$endpoint/v1/models" -H "Authorization: Bearer $TINTERO_API_KEY"

curl -fsS "$endpoint/v1/chat/completions" \
  -H "Authorization: Bearer $TINTERO_API_KEY" -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-style","messages":[{"role":"user","content":"Name two colors."}],"max_tokens":64}'

curl -fsS "$endpoint/v1/unload_lora_adapter" \
  -H "Authorization: Bearer $TINTERO_API_KEY" -H 'Content-Type: application/json' \
  -d '{"lora_name":"qwen4-style"}'
```

Use the base model ID from `GET /v1/models` to return to the base. Chat Completions, Responses and Messages use the same IDs. The administration endpoints require a direct loopback connection and the server's usual API authentication. Keep these routes out of reverse proxy configurations.

A successful load of an existing alias replaces it for subsequent requests. Tintero stages a private copy of the adapter before validating and uploading it. If validation or allocation fails, the previous alias remains available. Unload removes an alias from discovery immediately. Requests already accepted keep their original generation, including queued and streaming work. Tintero releases retired factors after the last such request finishes. Requests for an unknown model ID in live mode receive HTTP 404. Use an atomic file replacement when publishing a new GGUF to the directory.

For Qwen4 and single-slot Inkling, `lora_cache_mib` caps the saved prompt data in host RAM across all variants. The default is 256 MiB, and 0 disables live prefix reuse. Tintero retains the latest reusable prompt for each variant and evicts the least recently used entry when needed. It saves KV rows, recurrent state and prompt logits so a return to a variant can restore an exact prompt or continue at a saved chunk boundary. Replacing an adapter creates a new generation with its own scale and cache identity. Cache misses use normal prefill.

Run the HTTP protocol fixture without CUDA using `python3 -m unittest serve.test_live_lora`. On a CUDA machine, run `python3 tools/qwen4_live_lora_check.py build/tintero` for Qwen4 or `python3 tools/ik2_live_lora_check.py <model.gguf> build/tintero` for Inkling to check cold-process parity, cache reuse and eviction, and memory release. Pass `--batch` to `qwen4_live_lora_check.py` to test concurrent multi-slot live LoRA with live load/unload while serving, `--dflash` to exercise a synthetic drafter, or `--projection` to check cache reuse across per-request projection modes.

## Inkling-2-Small

The `tintero` engine (`src/ik2`) runs [Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (594B, ~17B active) and [Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) (26B looped) on NVIDIA CUDA (Linux and Windows, Ampere `sm_80` on) and AMD HIP (RDNA 3 and RDNA 3.5), reading GGUFs in place. For Inkling-2-Small, routed experts sit in pinned host memory (~323 GiB for UD-Q4_K_XL, ~260 GiB for UD-Q3_K_XL) with a cache in VRAM. For Inkling-2-Mini, all experts stay resident on 24 GB+ GPUs, and 12 GB CUDA cards stream experts from pinned RAM or a 3-tier VRAM/RAM/disk store. By default the server processes one request at a time; set `IK2_BATCH` for concurrent batching (2 to 32 slots, up to 8 with `--draft`) and attach `tintero-vision` for images. See [Inkling-2-Small](INKLING2.md#6-phase-2-the-engine-tintero) for the tokenizer and run config.

**Defaults**: temperature 1.0, top-p 1.0 (its card and files name none); the thinking level Auto, the template's own
(0.9 - "high"). The template is thinkingmachines' (`tools/ik2/chat_template.jinja`), which takes every level by name:
none, low (0.2), medium (0.7), high (0.9), xhigh and max (0.99); Off is none.

The engine sizes the expert cache after allocating weights, KV for the requested context and scratch buffers.
Streaming reserves adaptive headroom (`512 MiB`–`2 GiB`, scaling with total VRAM so 12 GB cards keep more room for experts). On one GPU, `--vram-gb N` simulates a device budget in GiB (the headroom scales with that size), and `--ram-gb N` (or `IK2_RAM_GB=N`, `0` allowed) caps host RAM for experts in GiB. When `--ram-gb` is unset, Tintero automatically sizes host RAM leaving OS headroom (`max(4 GiB, 15%)` on Windows, `max(2 GiB, 10%)` on Linux). If the host RAM budget cannot hold all experts, Tintero automatically switches to a 3-tier **VRAM -> pinned RAM -> parallel Direct-I/O disk** store (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux), pre-warming VRAM with the hottest profile experts and RAM with the next hottest disjoint set, and reporting per-tier hit rates.

The engine saves a binary profile for each canonical model path under
`$XDG_CACHE_HOME/tintero` (default `~/.cache/tintero` on Unix, `%LOCALAPPDATA%/tintero` on Windows).
On the next launch, each pool (including `IK2_GPU_SERVED=1` hot slots and 3-tier RAM slots) loads its most frequently selected experts. Counts accumulate across launches and halve together when a counter would overflow.
Concurrent sessions publish complete snapshots; the last clean shutdown supplies the next profile.

Engine flags: `--max-context N` (alias `--ctx`, default `262144`), `--chunk N` (`2048`), `--cache-slots N` (`1`), `--cache-gb N` (optional expert-cache ceiling in GiB), `--vram-gb N`, `--ram-gb N`,
`--gpus 1|2` (CUDA only for `2`), `--threads N` (`8`: loading, parallel disk I/O and CPU lane), `--draft PATH`, `--lora PATH`, `--image-token N` (`200054`), `--eos a,b`. Environment:

| Variable | Default | What it does |
| --- | --- | --- |
| `IK2_FUSED_ROUTER` | `0` | HIP only. Fuse FP16 router projection, biased sigmoid top-8 selection and weight normalization for 128 experts and 16–64 batched rows. Single-token decode keeps the wider `mv_f16` + `route_token` path. |
| `IK2_PREFIX_STEP` | `0` | Experimental [interior checkpoints](PREFIX-REPLAY.md) for looped Inkling. Set a multiple of the prefill chunk in tokens, below the per-slot context. |
| `IK2_KV` | `f16` | Accepted values: `f16` (alias `fp16`), `fp8` (alias `e4m3`), `fp8-global`, `fp4-global`, and `fp4` (HIP only). `fp8` stores all KV layers in FP8 E4M3 (half the bytes of FP16: 16 KB vs 32 KB per token for global layers; against the reference it changed 5 of 48 top-1 tokens where FP16 changed none, docs/INKLING2.md 6.1). `fp8-global` stores global layers in FP8 E4M3 and keeps sliding layers in FP16. On CUDA (SM 80+) and HIP (RDNA 3/3.5), `fp4-global` packs global K and V into E2M1 blocks (72 bytes per 128-channel head for K and 72 for V, including scales) and keeps sliding layers in FP8 E4M3. On HIP, `fp4` also packs the sliding-window ring in E2M1; CUDA rejects `fp4` at startup. Both FP4 modes require 128-wide heads. |
| `IK2_PAGED_KV` | `0` | Set `1` to store global KV in 16-token pages on HIP or CUDA. CUDA sparse decode requires this option to stay off. Requires quantized global KV (`fp8`, `fp8-global`, `fp4-global` or HIP-only `fp4`) and 128-wide heads. |
| `IK2_BATCH` | `1` | Maximum concurrent active requests in `--serve` mode (`1` to `32`; up to `8` when combined with `--draft`). When `> 1`, `--max-context` is divided across the batch slots and `--cache-slots` must be omitted or equal to `IK2_BATCH`. |
| `IK2_CACHE_SLOTS` | `1` | Number of resident conversation cache slots (same as `--cache-slots`). Single-GPU `--serve` only. When both parking budgets are zero, `--max-context` is divided evenly across slots. |
| `IK2_SLOT_DISK_MIB` | `0` | Disk budget in MiB for [inactive conversations](#parking-inactive-conversations-on-disk). Requires multiple slots and `IK2_BATCH=1`. |
| `IK2_SLOT_PARK_MIB` | `0` | With disk enabled and `IK2_BATCH=1`, the budget covers packed live rows in host RAM. Otherwise in single-slot mode (`--cache-slots` / `IK2_CACHE_SLOTS > 1` and `IK2_BATCH == 1`), this is the pinned host RAM budget in MiB for non-active conversation caches, keeping one full `--max-context` cache per slot instead of dividing `--max-context` across slots and lazily pinning each slot's host slab on first park; caches that exceed the budget or OS pin limit are dropped gracefully and their conversations restart when selected again. With batching (`IK2_BATCH > 1`), this budget instead saves text prompt checkpoints in pinned RAM and evicts the least recently used first; a longer prompt can reuse a matching prefix with the same adapter generation and ablation setting while active slots still share the context budget. |
| `IK2_SEED` | random each start | Base seed for sampled requests that send no `seed`. Unset, each engine start draws a fresh one, so a restart does not repeat earlier samples. A request's own `seed` always reproduces. |
| `IK2_WARM` | model profile | Read expert counts from this file at startup. An empty value starts cold. |
| `IK2_POP_OUT` | model profile | Save the updated counts here on clean shutdown. An empty value disables saving. The resident decoder normally counts on the GPU. An explicit output path selects the existing host profiling path. |
| `IK2_EP` | off | `1` with `--gpus 2`: expert parallel - each layer's experts dealt to both GPUs by how often they are picked, each GPU its own cache and link; attention and the KV cache on GPU 0. Decode 22 -> 42 tok/s on two RTX PRO 6000s. Off, `--gpus 2` splits the layers |
| `IK2_EP_SPLIT` | `0.5` | GPU 1's share of the picks under `IK2_EP` (GPU 0 also holds the dense weights and the KV cache). |
| `IK2_TP` | off | `1` with `--gpus 2`: the experts tensor parallel instead (each GPU half of every expert): decode 42.8 vs EP's 41.3 tok/s, prompts slower |
| `IK2_CPU` | off | `1`: in decode, a missing NVFP4 expert computed on the CPU (AVX-512) when that is sooner than its copy over PCIe (H200 node, with `IK2_CPU_LAZY=0`: 34.5 -> 36.2 tok/s); one GPU only. `IK2_CPU_LAZY=0`: such an expert is not copied into the cache afterwards either (the link carries less) |
| `IK2_SUP` | 16384 (4096 when VRAM is short) | the tokens of one layer-major prompt pass (each pass copies every expert it misses once); a pass's scratch (~280 KB a token) comes out of the expert cache |
| `IK2_PF_P` | `0.999` | the prompt prefetch: an expert is copied ahead when the chance that some token of the layer picks it is at least this |
| `IK2_WGMMA` | on (CUDA) | CUDA Hopper only (rejected on HIP). `0`: use `mma.sync` attention on Hopper instead of `wgmma` (requires a build with `sm_90a`). |
| `IK2_ALLOC` | mmap + register | `hostalloc`: the experts' host memory by `cudaHostAlloc`, which pins ~3 GiB/s (load 110-190 s instead of ~50-75 s) |
| `IK2_HOST` | pinned; `mmap` when every expert stays in VRAM | `mmap`: the experts read through the page cache instead of pinned (for a host without the RAM: unusably slow from network storage, 0.34 tok/s). With every expert in VRAM they are copied there straight from the mapped files and no pinned copy is kept (Inkling-2-Mini loads in 3 s from the page cache) |
| `IK2_FAST_LOAD` | on (CUDA resident mmap) | Stage resident expert mmap uploads through a temporary double-buffered `2 × 64 MiB` pinned ring packed across CPU threads, then free the staging buffers after load (DGX Spark GB10: 14.7 GiB in 0.6 s vs 43.3 s unpinned mmap). Set `0` to copy each expert directly from mmap. |
| `IK2_TRANSCODE_CODA` | `off` | Load-time transcoding of trailing `Q8_0` coda expert layers (L20–23 in stock `Inkling-2-Mini-UD-Q4_K_XL` and `Inkling-2-Mini-IQ4_NL`, 4.03 GiB at 8.07 MiB/expert) to 4-bit (2.14 GiB at 4.27 MiB/expert), cutting the total expert footprint from 14.71 GiB to 12.81 GiB and unifying all 24 layers to a single 4.27 MiB slot size. Accepted values: `off` (`0`), `auto` (`1`), `nvfp4` (`fp4`), `iq4` (`iq4_nl`). In `auto` mode, keeps stock `Q8_0` untouched whenever all experts already fit in VRAM (24 GB+ GPUs), and activates automatically when transcoding enables full VRAM residence (16 GB GPUs, 3,072/3,072 experts resident) or reduces PCIe miss bytes and pinned host RAM under `IK2_GPU_SERVED=1` (12 GB GPUs), matching the body layers' 4-bit type (`NVFP4` for `UD-Q4_K_XL`, `IQ4_NL` for `IQ4_NL`). `nvfp4` and `iq4` force transcoding to that format regardless of VRAM size. Resident mmap loads transcode directly on the GPU (with a zero-extra-VRAM host fallback); pinned / GPU-served loads transcode in parallel across host loader threads. Lossy on L20–23 (can change logits). |
| `IK2_BATCH_GROUP_MOE` | off | CUDA and HIP (RDNA 3/3.5) continuous batching, up to 512 routed slots (up to 1,024 slots on HIP when indexed RDNA 3 experts fit). Speculative verification always groups routed slots. `0` runs per token. `1` groups rows by expert with FP32-input scalar products (and bit-exact indexed RDNA 3 groups on HIP for IQ4_NL/Q8_0 with `IK2_IQ4_MV`/`IK2_Q8_MV`). `2` additionally opts into faster FP16-input grouped execution: Tensor-Core MMA on CUDA (when gate, up and down share IQ4_NL or Q8_0 and dimensions are multiples of 32) and RDNA 3 `v_dot2_f32_f16` grouped kernels on HIP (NVFP4 multiples of 64; IQ4_NL and Q8_0 multiples of 32). Mode `2` rounding can change token IDs. |
| `IK2_BLACKWELL_NVFP4` | off | On SM 120a and 121a, `1` quantizes grouped expert activations to E2M1 with a UE4M3 scale per 16 values and uses block-scaled FP4 MMA for gate/up and down. This can change logits. The single-token decode path uses its existing precision. |
| `IK2_GPU_SERVED` | off | Single-GPU token decode with `IK2_BATCH=1` on CUDA and experimentally on HIP (RDNA 3, 3.5 and 4). Keeps cold experts in pinned mapped RAM, warms hot VRAM slots from the saved profile and stages misses in the token and draft verification graphs. The engine reduces `IK2_DRAFT_WIDTH` or disables block verification if staging cannot fit. A small RAM budget selects the three-tier VRAM/RAM/disk store. If host mapping fails at startup, the engine logs the backend error and continues with `IK2_HOST=mmap` and GPU-served decode off. Elastic VMM shrinking remains CUDA-only. |
| `IK2_SERVED_SPEC_MAX_CTX` | `2048` | Sequence position past which `IK2_GPU_SERVED=1` disables `--draft` speculative verification and falls back to single-token decode. Set `0` to keep speculative verification enabled at any context length. |
| `IK2_SERVED_DECAY` | `0.96` | `IK2_GPU_SERVED` hot-set policy. Each pick adds 1 to an expert's score, capped at 4, and every token multiplies all scores by this factor. Between tokens, the experts with the highest scores keep the hot slots. The saved profile seeds the scores. `0` restores the lifetime-count ranking. |
| `IK2_SERVED_STAGE` | on | `IK2_GPU_SERVED` prompts compute experts that are already in VRAM first (while `g_cs` copies missing experts through a 3 × 8-slot staging ring) and support `IK2_BATCH_PREFILL=1` across resident hits and staged miss batches. Without it, prompts use a separate cache that holds one layer's experts (1 GiB for Mini). `0`: that separate cache. |
| `IK2_SERVED_PREFILL_WARM` | on | `IK2_GPU_SERVED` prefill warming. Updates decayed LFU scores from each chunk's prompt-end routing window (`pe128`) and, on the last pass of each layer in arena mode, D2D-promotes winning missed experts straight from the staging ring into VRAM hot slots with zero extra PCIe traffic. `0`: keep prefill scores and hot slots static until decode. |
| `IK2_PREFILL_EXACT_ORDER` | `0` | `1`: force non-batched `run_prefill_moe` (`scatter_add_rows_kernel`) to run experts in strict ascending index order `0..E-1` so FP32 accumulation does not depend on VRAM cache residency. Off by default so VRAM hits overlap with H2D miss copies. (`IK2_BATCH_PREFILL=1` always combines in exact ascending expert order.) |
| `IK2_SERVED_OVERLAP` | on (CUDA), off (HIP) | While the GPU computes resident experts, a second stream copies missing experts. Set `1` to opt in on HIP. The default on HIP keeps graph capture on one stream. Set `0` on CUDA to copy first, then compute all eight. |
| `IK2_SERVED_ARENA`, `IK2_SERVED_ARENA_SLOTS` | `1`, `48` | `IK2_GPU_SERVED` shared per-token miss arena. Replaces fixed per-visit reserve slots across all layers (~1.88 GiB on Inkling-2-Mini) with a compact shared arena (default 48 slots for looped-core cross-pass reuse) plus a K-slot scratch buffer (reused as the prefill staging ring), freeing ~1.6-1.7 GiB for hot VRAM experts and promoting winners via fast D2D/H2D copies. Set `IK2_SERVED_ARENA=0` to restore per-visit reserves. |
| `IK2_SERVED_DIRECT_FETCH`, `IK2_SERVED_DIRECT_MARGIN` | `1`, `0` | `IK2_GPU_SERVED` direct fetch-admission (requires `IK2_SERVED_ARENA=1` and hot VRAM slots). Pre-computes each layer's coldest active hot-slot candidates at token end and uploads them with expert scores so the CUDA-graph pick splitter writes qualifying misses directly into an unrouted, unclaimed victim slot (updating `tab_blob` in place on GPU). Eliminates post-token D2D/H2D promotion copies for admitted misses, frees shared arena slots, makes promoted experts immediately resident for later looped-core passes, and respects `IK2_KV_VMM` elastic hot-pool shrinking. `IK2_SERVED_DIRECT_MARGIN` adds a non-negative score margin required above the victim's decayed score. Set `IK2_SERVED_DIRECT_FETCH=0` to promote only via post-token D2D/H2D copies. |
| `IK2_KV_VMM` | auto (CUDA) | CUDA only (single-GPU, single-slot, unmanaged KV, `--max-context > 4096`, global KV > 64 MiB). Reserves global KV caches via CUDA Virtual Memory Management (`cuMemAddressReserve`), maps only the active context (starting at 4,096 tokens), keeps one contiguous virtual address space so CUDA graphs stay valid across growth, trades elastic hot-expert VRAM chunks when context grows to 128K-256K under `IK2_GPU_SERVED=1`, and unmaps excess pages on reset. Provides the CUDA counterpart to HIP's `IK2_KV_SLABS`. Set `0` to pre-allocate full KV upfront. |
| `IK2_HEAD_BITPLANE` | `auto` | Exact 2-stage Cauchy-Schwarz bit-plane LM head for greedy argmax (`kArgmax`, single-token and `fast_block`, CUDA SM 80+, CUDA-graph safe, 0 false negatives). Supports `Q8_0`, `Q6_K`, `Q4_K`, and `Q5_K`. For single-stream `Q8_0` without `--draft`, `IK2_BATCH > 1`, `IK2_SUFFIX`, or `IK2_HEAD_PROXY`, partitions `output.weight` losslessly into `hi_tiled + lo_tiled + d_tiled` (replacing the planar `Q8_0` copy for ~4.4 MiB net VRAM delta on 201K×2304 with zero transient load spike) while keeping 0-ULP exact full logits for sampled requests; otherwise runs in attached mode (~253 MiB extra). `auto` enables split-plane on all SM 80+ cards and attached mode only when all experts fit with >= 512 MiB spare VRAM; `1` forces it (tracked in the pre-load memory planner); `0` disables it. |
| `IK2_HEAD_PROXY`, `IK2_HEAD_PROXY_BITS`, `IK2_HEAD_PROXY_K` | `0`, `2`, `4096` | Opt-in CUDA LM-head shortlist proxy for single-token decode (`kArgmax` and `kCand`, CUDA-graph safe). Packs a 2-bit (or 1-bit) Lloyd-Max proxy of `output.weight` at startup, screens all vocab rows with a conflict-free 4-element LUT4 in shared memory (using dynamic opt-in SMEM up to `C=4096` on SM 80+), and exact-rescores the top `K` candidates. Off by default. |
| `IK2_COLD_MIN`, `IK2_COLD_CAP`, `IK2_COLD_MASS`, `IK2_COLD_FIRST_LAYER`, `IK2_COLD_LAST_PAD` | `0`, `0`, `0`, `0`, `0` | Opt-in GPU-side cold-expert pruning under `IK2_GPU_SERVED=1` (shared arena mode, off by default). Skips low-weight cold misses once `COLD_MIN` experts are kept (bounded by `COLD_CAP` misses and `COLD_MASS` cumulative router weight) and applies L2-RMS weight renormalization to the surviving experts inside the CUDA graph. |
| `IK2_SERVED_CORE` | off | `1`: under `IK2_GPU_SERVED`, keep every expert of the looped layers 6–17 in VRAM when they fit, and give the rest of the budget to the other 12 layers. Slower with a 10.5 GiB budget (26.0 vs 32.5 tok/s): the looped layers already reuse a copied expert on later passes. |
| `IK2_RAM_GB` | auto | Host RAM ceiling in GiB for experts (`0` forces pure VRAM + disk staging). Same as `--ram-gb N`. |
| `IK2_PRECHECK`, `IK2_VRAM_MARGIN_MIB`, `IK2_RAM_MARGIN_MIB` | `1`, auto, `2048` (pinned) / `512` | Pre-load VRAM and host RAM feasibility check before allocating weights or pinning experts (uses `cudaMemGetInfo` / `hipMemGetInfo` + NVML/DXGI on Windows, and `MemAvailable` / `GlobalMemoryStatusEx`). Fails immediately with shortfall and tuning hints (`--ctx`, `IK2_KV`, `--ram-gb`) if the plan does not fit. Set `IK2_PRECHECK=0` to bypass; the margin variables override the default VRAM or host RAM safety reserve in MiB. |
| `IK2_REPORT_PLAN` | `0` | Set exactly `1` to append the single-GPU preflight to `--serve` startup `INFO` (including batch). Absent with `IK2_PRECHECK=0`, on multiple GPUs or with `--serve-ik2`. See [Plan fields](#inkling-plan-fields). |
| `IK2_DIRECT_IO` | `1` | Bypass the OS page cache when reading experts from disk (`FILE_FLAG_NO_BUFFERING` on Windows, `O_DIRECT` on Linux). Set `0` to use buffered reads. |
| `IK2_TIER_STORE` | `0` | Force the 3-tier `HostExpertStore` even when all experts fit in host RAM (for testing/statistics). |
| `IK2_FAST` | on when every expert fits in VRAM | the resident token path (docs/INKLING2.md 8): every expert in VRAM, a token's launches with nothing from the host between its embedding and its logits. `0`: tokens take the cache path |
| `IK2_GRAPH` | on | `0`: the resident path's launches one by one instead of a CUDA or HIP graph per token (for profiling: profilers do not see inside a graph) |
| `IK2_ATTN_MMA` | `1` (CUDA), `0` (HIP) | Single-token decode attention path (`0`–`3` on HIP). `0`: scalar kernels for all layers. `1`: tensor-core/WMMA decode attention for all layers (65,536 tokens deep on an RTX 3090: 63 -> 77 tok/s FP16, 53 -> 84 FP8). `2`: MMA/WMMA on global layers only. `3`: depth-bucketed decode (scalar on sliding layers and global layers below 8,192 tokens, MMA/WMMA on global layers from 8,192 tokens; required for `IK2_SPARSE_DECODE=1`). |
| `IK2_EXPERT_MMA`, `IK2_EXPERT_MMA_SPLIT`, `IK2_EXPERT_MMA_SPLIT_DOWN` | `1` (CUDA) / `0` (HIP); `8`, `4` (CUDA) | Resident NVFP4 single-token experts on tensor cores/WMMA straight from their blocks. On CUDA, `SPLIT` (`8`) and `SPLIT_DOWN` (`4`) set warps per 16-row tile (RTX 3090, Inkling-2-Mini: 121 -> 127 tok/s). On HIP, `IK2_EXPERT_MMA` defaults to `0` because the scalar path is faster for single-token NVFP4 on RDNA 3. `0`: scalar kernels (also used for Q8_0 and IQ4_NL experts). |
| `IK2_DFLASH2_QUANT` | `q8` | DFlash2 attention and MLP weights. Choose `q8` or `q4` for signed per-channel quantization at load, or `bf16` for checkpoint precision. The tap projection stays BF16. |
| `IK2_DFLASH2_SAMPLE` | `prob` | At positive temperature, sample from the 16 corrected and softcapped candidate logits at each path position. `greedy` proposes the highest-scoring candidate. |
| `IK2_DRAFT_GRAPH` | `1` | Replay the Q8-head MTP proposal graph on CUDA and HIP. Batched DFlash2 caches a graph for each active count and window width. Set to `0` for eager launches. |
| `IK2_DRAFT_SEQUENCE_VERIFY` | `0` | On gfx1201, use the multi-slot target verifier for dedicated DFlash2 windows. Requires resident planar Q8 block verification with sparse decode off. Multi-slot servers already use this path. See [R9700 reproducibility](RDNA4.md#repeatable-adaptive-dflash2-checks-on-the-r9700). |
| `IK2_GROUP_MMA` | `0` | CUDA only (rejected on HIP). NVFP4 block verification uses FP16 grouped MMA for gate/up with bit 1 and down with bit 2. `IK2_BLACKWELL_NVFP4=1` selects both on supported Blackwell devices. |
| `IK2_DRAFT_WIDTH` | `5` CUDA, `8` HIP single; `7` batched | Maximum verification window including the anchor: `2..16` with DFlash2, `2..8` with DSpark/MTP. On HIP, single-stream defaults to `8` because the calibrated confidence-guided controller trims uncertain windows dynamically down to `2..7`. DFlash2 serves up to eight concurrent draft requests with `IK2_BATCH=2..8`. A lone active request uses the single-stream controller. |
| `IK2_DRAFT_ADAPT`, `IK2_DRAFT_PROBE`, `IK2_DRAFT_DECAY` | `1`, `8`, `0.85` | the controller: for DFlash2, calibrated per-token confidence bins and depth-tracking window costs select the optimal verify width `2..IK2_DRAFT_WIDTH` each step (using unbiased top-16 peak probability for stochastic sampling); after `PROBE` plain tokens one window checks acceptance again; `DECAY` how fast acceptance is forgotten. `IK2_DRAFT_ADAPT=0`: always `IK2_DRAFT_WIDTH` wide |
| `IK2_SPEC_SUFFIX` | `1` | Simultaneous O(1) trigram + 8-gram context suffix lookup alongside DFlash2 (lossless for greedy and stochastic sampling). Strong `>= 6`-token matches with calibrated acceptance `>= 0.85` fast-skip DFlash2 and sync DFlash2 context after verification. Set `0` to disable. |
| `TINTERO_SPEC_METRICS` | `0` | Set to `1` to log [speculative decoding metrics](SPEC-METRICS.md) to stderr for native Inkling, Qwen4 and NemoChonk. |
| `IK2_DF2_SCREEN` | `1` (HIP) | HIP only. Pack a 130 MiB 2-bit symmetric Lloyd-Max proxy of the planar Q8_0 LM head at load time, screen all 200k vocab rows with WMMA FP16, and rescore the top-256 candidates with exact Q8_0 for `active == 1` DFlash2 proposals. Set `0` to use the full Q8_0 head GEMM. |
| `IK2_DF2_MV8`, `IK2_NVFP4_SUB`, `IK2_Q8_FDOT2` | `1`, `1`, `0` (HIP) | HIP RDNA3 A/B switches: `IK2_DF2_MV8` (`0` falls back) uses coalesced 8-weight/lane `v_dot2_f32_f16` for 8-row DFlash2 backbone GEMMs; `IK2_NVFP4_SUB` (`0` falls back) uses sub-wave NVFP4 block-verify experts (8 lanes/row down, 16 lanes/row fused-`x` gate/up); `IK2_Q8_FDOT2` (opt-in `1`, off by default to preserve FP32 accumulation precision) uses 8-weight/lane `v_dot2_f32_f16` for small-T planar Q8 projections. |
| `IK2_KV_SLABS` | `1` (HIP) | HIP only. Allocates fixed 32,768-token global KV slabs lazily as context grows when running single-GPU, single-slot (`IK2_BATCH=1`), quantized global KV (`fp8`, `fp8-global`, `fp4-global` or `fp4`), unmanaged KV and `--max-context > 32768`. Keeps device slab-table pointers stable for HIP graph replay, frees excess slabs on reset, and guards growth against Windows DXGI local VRAM availability (`IK2_DXGI_CLAMP`, default `1`). Provides the HIP counterpart to CUDA's `IK2_KV_VMM`. Set `IK2_KV_SLABS=0` to pre-allocate the full `--max-context` buffer upfront. |
| `IK2_SPARSE_DECODE` | `0` | Opt-in (`0` or `1`) sparse global decode attention from position 32,768 (224 pages of 64 tokens per global KV head). Prefill stays dense. Requires resident decode (`g_fast`), `IK2_ATTN_MMA=3`, 128-wide heads, `IK2_BATCH=1`, no `IK2_SUFFIX`, and no tracing, profiling or dumps. CUDA and HIP both use `select_sparse_pages`. When DFlash2 verifies multiple tokens with `--draft`, all queries in the block share a page list per KV head. Even a rejected proposal can affect the first token chosen by the target, as observed with FP8 on the R9700. Leave sparse decode off when earlier predictions must be independent of later proposals. CUDA requires token-major global KV (`fp8`, `fp8-global` or `fp4-global`). HIP also supports `fp4`. On HIP with `IK2_PAGED_KV=1`, use `fp4` or `fp4-global`. Off by default because it can change logits. |
| `IK2_ABLATE`, `IK2_ABLATE_SCALE`, `IK2_ABLATE_VISITS`, `IK2_ABLATE_VISIT_SCALES`, `IK2_ABLATE_KEEP_NORM`, `IK2_ABLATE_PREFILL_ONLY`, `IK2_ABLATE_DECODE_TOKENS`, `IK2_ABLATE_MEAN` | bundled (`v21-pc4.f32`, `1.6`, `22:48`, `keep_norm=1`) via server on single-GPU Inkling-2-Mini; unset when calling `tintero` directly | Runtime residual-stream abliteration (single GPU only, CUDA and HIP). `IK2_ABLATE` points to a raw little-endian float32 direction file (`C` floats, unit-normalized at load); each residual write projects out `s r (r . y)`. `IK2_ABLATE_SCALE` sets `s` (`>= 0`). `IK2_ABLATE_VISITS=LO:HI` limits projection to visits `LO..HI-1` (embedding included only when `LO=0`). `IK2_ABLATE_VISIT_SCALES=LO:HI:S[,...]` sets per-range scales. `IK2_ABLATE_KEEP_NORM=1` restores each state's L2 norm after projection. `IK2_ABLATE_PREFILL_ONLY=1` skips decode tokens. `IK2_ABLATE_DECODE_TOKENS=N` limits batched decode projection to the first `N` generated tokens. `IK2_ABLATE_MEAN` points to `1 + 2 * n_visit` float32 target means. Set `IK2_ABLATE=` (empty) or `IK2_ABLATE_MODE=off` to skip loading any direction. |
| `IK2_ABLATE_MODE` | `auto` | Unified native and Docker switch for Inkling-2-Mini runtime abliteration (`serve/server.py`, `tintero.py`, `START-TINTERO.bat`, `docker/entrypoint.sh`, `docker/start-ik2-gfx1100.sh`). Unset / empty / `auto` loads the bundled `v21-pc4.f32` (`IK2_ABLATE_SCALE=1.6`, `IK2_ABLATE_VISITS=22:48`, `IK2_ABLATE_KEEP_NORM=1`) on single-GPU launches while leaving ablation **off by default** (stock output unless a request or preset sets `ablate: true`). `on` / `1` / `true` / `cyber` / `v21-pc4-kn` loads the bundled direction with those defaults (unless overridden) and sets the server's request default to `ablate: true` (still overridable per request with `"ablate": false`). `off` / `0` / `false` / `none` disables direction loading completely. |
| `IK2_DRAFT_CTX` | the context | the positions the drafter's layer without a window sees (the last ones; its cache FP16, 4 KB a position): `65536` keeps 262144 resident on a 24 GB card |
| `IK2_BLOCK`, `IK2_BLOCK_CHECK` | `1`, `0` | `0`: a verify window through forward() instead of the block path (`--serve` with `--draft` on HIP requires `IK2_BLOCK=1`); `n`: the first n windows through both, their logits compared |
| `IK2_RG_SLOTS` | 96 tokens' picks | with every expert in VRAM, a prompt of up to this many slots (tokens x picks) has its experts read by groups - an expert's blocks once for up to 8 of its tokens - instead of decoded to FP16 for a GEMM (a chat turn of 12 new tokens 118 -> 56 ms). `0`: never |
| `IK2_CAND` | on | sampling takes the largest logits found on the device (a thousand and a few more) instead of the vocabulary's logits every token (100 -> 110 tok/s at temperature 1; the same tokens for the same seed). `0`: the logits |
| `IK2_FLASH` | `1` (CUDA), `0` (HIP) | Prefill flash attention. On CUDA, `0` falls back to materialized logits in memory. On HIP, `0` (default) uses hipBLAS tiled attention and `1` enables RDNA3 WMMA flash prefill (enabled in the gfx1100 presets). |
| `IK2_MV`, `IK2_GROUP`, `IK2_OVERLAP`, `IK2_PREFETCH`, `IK2_SCAN`, `IK2_RELB`, `IK2_BORROW` | on | A/B switches (`0`): the paths these replaced - few tokens' experts through the GEMMs, no grouping, copies on the compute stream, no prefetch, plain LRU in prompt passes, no relative-bias table, no scratch lent from the cache for long prompts |
| `IK2_DENSE` | `q8` on one GPU when dense weights support planar Q8 (or experts fit / GPU-served); otherwise FP16 | `q8`: the dense weights kept as the GGUF's Q8_0 blocks (half an FP16 copy's bytes), a token's products straight over them, planar (`mv_q8p`); a prompt chunk decodes a matrix to FP16 for its GEMM. `f16`: the FP16 copy |
| `IK2_GATE_BF16` | `0` | On looped models with fast decode (resident or `IK2_GPU_SERVED=1`), verifies that the F32 loop-gate weights have zero lower 16 bits and uploads a bit-exact BF16 copy for decode, batching and draft verification (halving loop-gate reads from 226.5 MB to 113.25 MB per token on Inkling-2-Mini). Works on all CUDA (`sm_75`+) and HIP targets via bit-shift unpacking. Uses 54 MiB VRAM alongside the F32 prefill weights; set `0` to reclaim that VRAM on tight 12 GB cards. Ignored when `IK2_GATE_Q8=1`. |
| `IK2_GATE_Q8` | `0` | Opt-in (`0` or `1`). Quantizes looped-core controllers (`lp_down`, `lp_forget`, `lp_gain`) to per-row symmetric INT8 (`Q8_ROW`: one FP32 scale per row + `int8_t` weights) at load time and omits both the F32 (108 MiB) and BF16 (+54 MiB) copies. On Inkling-2-Mini (`C=2304, rank=64`, 12 core layers), controller weights drop from 162 MiB (with `IK2_GATE_BF16=1`) or 108 MiB (F32) to ~27.9 MiB (~134 MiB saved vs `IK2_GATE_BF16=1`, plus ~35 MiB saved in the prefill `lp_f` scratch at `--chunk 2048` for ~169 MiB total VRAM saved), with 4× fewer controller weight bytes read per decode token vs F32. Supports single-token decode (`M=1`), multi-token block verification (`M=2..8`) with CUDA/HIP graph capture, and fused 2-limb INT8 DP4A prefill apply+blend on both CUDA (`sm_75`+) and HIP (RDNA 2/3/4). Takes precedence over `IK2_GATE_BF16=1`. |
| `IK2_GATE_TILE` | `0` | Loop-gate apply block size for rank-64 single-token decode (`T=1`). On CUDA, `32`, `64` or `128` specializes the rank-64 kernel (`64` in CUDA presets: 36 blocks per gate instead of 9). On HIP, `256` enables the RDNA 3/4 vectorized gate kernels. Falls back to the generic 256-thread kernel for `T > 1` or other ranks. |
| `IK2_Q8_UNROLL` | `0` | Specializes single-token planar Q8 dense projections (`mv_q8p_conv`) at compile time for `K=2304` (Inkling-2-Mini) and `K=3072`. Bit-exact on all CUDA (`sm_75`+) and HIP targets, zero VRAM overhead. |
| `IK2_PROF`, `IK2_STATS` | off | each request's time by phase; where its experts came from (cached, prefetched, copied on a miss, the CPU) |
| `IK2_TRACE`, `IK2_FORCE`, `IK2_LOGITS_OUT`, `IK2_MARGIN`, `IK2_VERIFY_CHECK`, `IK2_UP_MS`, `IK2_ALLOC_THREADS` | off | measurement: every layer's picks to a file; fixed tokens fed (`--tokens` runs: two builds compared on the same text, and how often each one's pick agrees); every generated token's logits to a file (with `IK2_FORCE`: two builds' logits over the same tokens); the drafter's checks (`--draft`); the CPU lane's estimate of an expert's copy time; threads allocating host memory |

### Inkling plan fields

With `IK2_REPORT_PLAN=1`, a successful pre-check adds these optional fields to
the native worker's `INFO` line. Unset the variable and restart to remove them.

- `prefix_step` and `chunk` are the configured checkpoint interval (zero when
  disabled) and prefill chunk size, in tokens. Reporting enables neither caching
  nor sharing.
- `plan_vram_bytes` and `plan_ram_bytes` are the pre-load device and host
  requirements in bytes, including safety margins and the minimum expert cache
  on the device. They are estimates. They exclude later prefix snapshots and do
  not measure peak usage or reserve memory. If the OS cannot report available
  RAM, the host estimate still exists but the RAM capacity check is skipped.
- On HIP only, `plan_pci` (PCI bus ID) and `plan_hip` (integer HIP runtime
  version) appear together when both queries succeed. Consumers must tolerate
  missing fields. Reporting never overrides a failed admission check.
