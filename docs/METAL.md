# Inkling-2-Mini on Apple Silicon

Tintero's Metal engine uses llama.cpp for the model graph and GPU kernels. The
regular Tintero server handles chat templates, streaming, and the OpenAI and
Anthropic APIs.

Build natively on an Apple Silicon Mac with the Xcode Command Line Tools,
CMake 3.24+, Ninja, Git, and Python 3.10+. The preset uses an 8,192-token
context and a 13.6 GB GGUF. It was tested on an Apple M5 with 24 GB of unified
memory, with both streaming and non-streaming chat requests.

## Build and run

From the Tintero checkout:

```sh
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
cmake -S . -B build-metal -G Ninja -DTINTERO_ENABLE_METAL=ON
cmake --build build-metal --target tintero --parallel
```

Use `-DLLAMA_DIR=/path/to/llama.cpp` to point to an existing `v1.1.0` checkout.
This release includes the [Inkling loop fix](https://github.com/ggml-org/llama.cpp/pull/32704).
The executable embeds the shader sources and compiles them through Metal at runtime.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r docker/requirements.txt huggingface_hub
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q3_K_XL.gguf --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --out ik2 --chat-template tools/ik2/chat_template.jinja
./maya.sh --config docs/inkling2-mini/metal-apple-silicon.json --host 127.0.0.1 --port 8085
```

Once the server reports it is ready:

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"reasoning_effort":"none","temperature":0,"max_tokens":48}'
```

`build-metal/tintero.log` shows the selected Metal device and how many layers
were offloaded. If allocations fail, reduce `--max-context` or `--chunk` in
your config, or pick a smaller Inkling-2-Mini GGUF and export its tokenizer.

The stock ggml-org `Inkling-2-Mini-IQ4_NL.gguf` also passed the Metal smoke
check on the M5 at 1,024 context positions. Use its path for `--model` in a
copy of the Metal preset if you want to use that GGUF.

Metal serves one text generation at a time, with an FP16 KV cache. It can reuse
the live cache when the next prompt extends the cached tokens. Vision, token
log probabilities and biases, quantized KV, speculation, continuous batching,
expert tiering, and runtime abliteration are unavailable on Metal.

## Smoke check

Run the serving protocol test against the built engine and model:

```sh
python tests/ik2_metal_smoke.py models/Inkling-2-Mini-UD-Q3_K_XL.gguf
```
