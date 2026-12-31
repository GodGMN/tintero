# System One: LFM3 engines and the d1 adapter

System One can serve LFM3 set-attention models through the `d1` adapter. This
page covers the two native LFM3 engines, how to build them, how to configure a
model in a `"decisions"` entry and the limits enforced in code. It is generic:
it contains no model-specific calibration, token ids or benchmark results.

## Engines

Two separate executables implement the LFM3 text backbone for System One:

- `tintero-lfm3-hip` (`src/hip/lfm3_main.cpp`, `src/hip/lfm3.{hpp,cu}`) runs
  on an AMD HIP GPU.
- `tintero-lfm3-sycl` (`src/sycl/lfm3_main.cpp`, `src/sycl/lfm3.{hpp,cpp}`)
  runs on an Intel GPU through SYCL (32-lane subgroups required).

Both load an `lfm3` GGUF (tied `token_embd` output head; untied
`output.weight` and split GGUF are refused) and speak the additive `SETSCORE`
v1 wire protocol (`CONTRACT.md` §7) when started with `--decision`; they do
not implement causal `SCORE` v2 and answer `SCORE` with
`SERR ... invalid_request`. Their shared engine session is
`src/systemone/setscore_session.{hpp,cpp}`.

Command line:

```sh
tintero-lfm3-hip  --model FILE --serve [--decision] [--max-context N]
tintero-lfm3-sycl --model FILE --serve [--decision] [--max-context N]
```

The server adds `--serve` and `--decision` itself when it starts the configured
`exe`; the engine's `--decision` flag is required for `SETSCORE` (without it,
`SETSCORE` answers `SERR ... decision_disabled`).

### No CPU fallback

Both engines require their GPU backend. They reject `--cpu`,
`--scalar-reference`, `--xmx` and `--allow-host-layers` with
`LFM3 HIP has no CPU fallback: HIP GPU required` (or the SYCL equivalent) and
fail to start if no usable GPU/device is found. There is no silent CPU path.

## Building

One GPU backend is selected per CMake build directory. The compiler is chosen the
first time a build directory is configured, so pass it on that first `cmake` call:

```sh
# HIP engine -> build/tintero-lfm3-hip (ROCm; set the GPU architecture you build for)
export ROCM=/opt/rocm
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_HIP=ON \
  -DCMAKE_PREFIX_PATH="$ROCM" -DCMAKE_HIP_COMPILER="$ROCM/llvm/bin/clang++" \
  -DCMAKE_HIP_ARCHITECTURES=gfx1201
cmake --build build --target tintero-lfm3-hip

# SYCL engine -> build-sycl/tintero-lfm3-sycl (oneAPI environment loaded, icpx on PATH)
cmake -S . -B build-sycl -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=icpx \
  -DTINTERO_ENABLE_SYCL=ON
cmake --build build-sycl --target tintero-lfm3-sycl
```

See [HIP-PORT.md](../HIP-PORT.md) and [INTEL.md](../INTEL.md) for the toolchain setup
of each backend.

`tintero-lfm3-hip` is added under `TINTERO_ENABLE_HIP`; `tintero-lfm3-sycl` is
added by `cmake/sycl.cmake` under `TINTERO_ENABLE_SYCL`. With
`TINTERO_BUILD_TESTS=ON`, CTest registers `hip_lfm3` (HIP builds, when a Python 3
interpreter is found) and `sycl_lfm3` (when `TINTERO_SYCL_TEST_CPU` is OFF). The existing `tintero` and `tintero-qwen4-sycl` targets are unchanged.

## Configuring an LFM3 model with the d1 adapter

Add one entry to the server config's `"decisions"` array (or use a single
`"decision"` block; the two are mutually exclusive). Each entry owns its
engine and adapter setting. Use synthetic model and path names as below:

```json
{
  "decisions": [
    {
      "model": "my-lfm3-model",
      "adapter": "d1",
      "model_dir": "models/my-lfm3-model",
      "gguf": "models/my-lfm3-model.gguf",
      "exe": "build/tintero-lfm3-hip",
      "args": ["--max-context", "8192"],
      "max_requests": 4,
      "limits": {
        "max_request_bytes": 4194304,
        "max_state_bytes": 4194304,
        "max_questions": 64,
        "max_rows": 512
      }
    }
  ]
}
```

- `adapter: "d1"` selects `serve.systemone.adapters.d1:D1Adapter`, which has
  `readout: "set"` and plans `SetScoreRequest` sets for `SETSCORE`.
- `model_dir` is the d1 model directory (tokenizer/config/calibration inputs
  read by the adapter); `gguf` or `--model` in `args` names the LFM3 GGUF.
- `exe` names the engine binary (`tintero-lfm3-hip` or
  `tintero-lfm3-sycl`); `args` are passed through, and `--decision` is added
  automatically if absent.
- At startup the server checks that the adapter `readout` (`set`) matches the
  engine's reported `readout` (`set`); a mismatch refuses startup naming the
  `decisions[i]` entry. If one entry fails to start, engines already started
  are closed.
- With more than one model configured, every request must name `model`; an
  unknown id is `503 model_not_loaded` and a missing/non-string id is
  `400 invalid_request`. Each model has its own `max_requests` admission and
  `limits.max_request_bytes` body limit; one model's saturated admission does
  not block another.

Request capabilities of the d1 adapter: question types `choice` (optional
`multiple: true`), `score` and `noul` (alias `bool`); state formats `text` and
`json`; layouts `state_first` (alias `plain`); options `independent` (only
`true`) and `layout`; a question `type` is required. `state: null`,
`independent: false`, `abstain_below`, `max_state_tokens` and `isolated` are
rejected with `400 unsupported_capability`. Responses report `x_tintero.rows`
as the number of packed sets and `x_tintero.engine_timings` with `prefill_ms`
and `sets_ms` from `SDONE`.

## SET readout and limits

The engines advertise `SETSCORE` v1 in their INFO line with
`decision=1 setscore_v=1 attention=set` and the `setscore_max_*` fields; the
server exposes them through `backend.readout = "set"` and `backend.set_limits`
in `GET /v1/models`. Each set is one independent forward pass over
`prefix + suffix` with set attention (see `CONTRACT.md` §7); the engine returns
raw FP32 candidate logits at the requested slots and the d1 adapter turns them
into answers. `prefix_tokens`/`set_tokens` and `prefill_ms`/`sets_ms` come from
`SDONE`.

Context ceilings and limits enforced in code:

- **Context ceiling:** `tintero-lfm3-hip` caps `--max-context` at **8192**
  tokens; `tintero-lfm3-sycl` caps it at **16384** tokens. The effective limit
  is `min(model lfm3.context_length, engine ceiling)`; omitting `--max-context`
  uses that limit, and a larger request fails before weights are uploaded
  (`Invalid context limit (maximum <limit>)`).
- **SETSCORE limits:** defaults are 16 questions per set, 256 slots per set,
  1024 candidate ids per slot and 512 sets per request
  (`setscore_max_questions`, `setscore_max_slots`,
  `setscore_max_candidates`, `setscore_max_sets`). The token limit per set is
  `min(128000, ctx)` (`setscore_max_tokens`); it bounds `len(prefix) + len(suffix)`
  for each set, as does the engine context `ctx`. Request-side violations are
  `413 request_too_large` (counts) or `413 state_too_long` (tokens) before the
  engine is called; the engine also answers the equivalent `SERR`.

The prompt/model files are not part of the repository; point `model_dir` and
`gguf` at your own local model artifacts.
