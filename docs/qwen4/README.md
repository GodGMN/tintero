# Experimental Qwen4 text chat

## Native CUDA engine

From the repository root, build `tintero` for your installed GPU. For a Tesla T4, select compute capability 7.5.

```sh
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real
cmake --build build --target tintero -j
./tintero.sh --config docs/qwen4/native-q4-k-m.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. The experimental preset serves one text request at a time, with greedy generation, reasoning off and a 2,048-token context budget including the reply. Try a short request.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"temperature":0,"max_tokens":12}'
```

To compare a coding continuation against the reference token IDs, stop the server and run the native CLI check.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --case code
```

The check compares all four prompts when you omit `--case`. Its default reference uses the llama.cpp model graph with FP32 activations and dequantized projections, matching the arithmetic of the native kernels. Use `--reference llama-cuda` to compare with the stock quantized CUDA path. In the raw arithmetic prompt those two references pick different fourth tokens.

The native engine currently reads prompt tokens one at a time. CUDA computes the matrix products, while the host maintains recurrent state and evaluates attention scores. The Qwen4 MTP head, batched prefill and concurrent generation are outside this first implementation.

## llama.cpp presets

The Tintero launcher starts a llama.cpp HTTP server for one Qwen4-35B-A3B Q4_K_M GGUF. Upstream renders the chat template embedded in the GGUF and handles both regular and streamed chat completions. The default preset uses one slot, a 2,048-token context and reasoning off.

For CUDA coding workloads, see the [MTP benchmark and 12 GB instructions](CODING.md).

Use the Tintero Python environment and a CUDA-enabled upstream build with Qwen4 support (reference build b12970, commit `2d4f84836`). From the repository root, run

```sh
./tintero.sh --config docs/qwen4/q4-k-m.json \
  --llama-bin "$HOME/.llama-app/llama" --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

With `llama-server` on PATH and weights at the preset's `model` path, both overrides are optional. The server listens on `127.0.0.1:8080`. Use `--host` and `--port` to override the preset. Set `TINTERO_API_KEY` to require a bearer token for generation and add an `Authorization: Bearer <key>` header to the request.

```sh
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"temperature":0,"max_tokens":32,"stream":true}'
```

Set `stream` to `false` for one JSON response. This preset exposes llama.cpp's HTTP API. The native Tintero dashboard and Inkling engine settings require a native preset.

### Serving profiles on an NVIDIA L4

Use the same launch command with the desired `--config` path. Each profile uses the same Q4_K_M weights.

| Profile | Simultaneous chats | Context per chat | Use |
|---|---:|---:|---|
| [q4-k-m.json](q4-k-m.json) | 1 | 2,048 | Short interactive chat |
| [l4-throughput.json](l4-throughput.json) | 4 | 2,048 | Multiple independent clients |
| [l4-context.json](l4-context.json) | 1 | 65,536 | A long conversation or document |

In a custom llama.cpp preset, `parallel` sets the number of slots and defaults to 1. `context` is the token budget per slot, including the reply. The launcher reserves their product as the total context.

On one NVIDIA L4 (llama.cpp b12970), four concurrent requests produced **58.7 tokens/s** with one slot and **121.6 tokens/s** with four. Each number is the median of six groups of four distinct prompts, with 96 generated tokens per request and zero prompt tokens reused. The rate includes prompt processing and queue time. With just one request active, median engine decode was 64.3 and 64.2 tokens/s respectively. Greedy continuations can change when requests run together.

The 65,536-token profile retrieved a field label from a 60K-token prompt. Shorter contexts leave more room for weights in VRAM. The GGUF's upstream context limit is 1,048,576 tokens. Hardware validation here covers the context sizes above.

On a dedicated L4, prefix the launch command with `LLAMA_ARG_FIT_TARGET=256` to let llama.cpp keep more weights on the GPU. In one matched chat request with 60,000 input tokens, zero prefix reuse and 96 output tokens, prefill fell from 42.6 to 28.2 seconds and decode rose from 41.0 to 52.1 tokens/s. Both configurations retrieved the requested label. Peak observed GPU memory rose from 21,404 to 22,400 MiB out of 23,034 MiB. The packaged preset uses llama.cpp's default memory margin.

### llama.cpp API coverage

With these text presets we tested chat with and without streaming, multi-turn history, bearer-key authentication, a tool call followed by its result, and JSON output constrained by a schema. The client executes the requested tool and returns its result to the model.

The presets disable reasoning and load the text weights. Vision needs the upstream multimodal projector. Multi-token prediction needs a separate draft head. The native Inkling kernels, sparse-decode settings, and DFlash2 presets apply to Inkling. [Upstream Qwen4 GGUF and sidecars](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF)
