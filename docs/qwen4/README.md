# Experimental Qwen4 text chat

The Tintero launcher starts a llama.cpp HTTP server for one Qwen4-35B-A3B Q4_K_M GGUF. Upstream renders the chat template embedded in the GGUF and handles both regular and streamed chat completions. The preset uses one slot, a 2,048-token context and reasoning off.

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
