# Run Inkling-2-Mini manually

For guided setup, use the [installer](INSTALLER.md). For a Mac, follow the [Apple Silicon guide](METAL.md).

## Docker on Linux

You need Docker Engine 25+, Docker Compose 2.30+, the Hugging Face CLI (`hf`) and either the NVIDIA Container Toolkit or AMD ROCm drivers. The model download is about 18 GB.

### 1. Download the model

```sh
git clone https://github.com/GodGMN/tintero
cd tintero
mkdir -p models ik2
hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
```

### 2. Start the server

Run one command for your GPU. On NVIDIA cards with 12 GB of VRAM and 32 GB of system RAM, use the [tiered preset](PRESETS.md#12-gb-cuda-cards).

```sh
# NVIDIA with 12 GB
TINTERO_CONFIG=docs/inkling2-mini/cuda-12gb-tiered.json docker compose --profile cuda up --build --wait

# NVIDIA with 24 GB or more
docker compose --profile cuda up --build --wait

# AMD RX 7900 XTX (RDNA3 gfx1100)
docker compose --profile hip up --build --wait
```

Compose builds from this checkout. To run the prebuilt `v0.4.1` images or release tarballs instead, see [Run a preset](PRESETS.md#run-a-preset).

### 3. Send a message

When Compose returns, open [Chat](http://127.0.0.1:8085/#chat) or send a request from another terminal.

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"reasoning_effort":"none","temperature":0,"max_tokens":48}'
```

The answer is in `choices[0].message.content`. To connect a client, set its base URL to `http://127.0.0.1:8085/v1` and its model to `inkling-2-mini`.

If you set an API key, add it as a Bearer token. See [authentication](API.md#authentication) for both accepted headers.

## Docker options

On first start, Tintero exports the tokenizer from the GGUF into a Docker volume and reuses it on restart. An existing complete export in `ik2/tokenizer` takes precedence. Both the model and the existing tokenizer are mounted read-only. Compose waits for the engine to load the model before reporting the container healthy. If startup fails, use `docker compose logs cuda` or `docker compose logs hip`.

Compose publishes the API at `127.0.0.1:8085` by default. Set `TINTERO_HTTP_PORT` to change the host port.
Set `TINTERO_CONFIG=docs/inkling2-mini/<preset>.json` to use another [hardware preset](PRESETS.md) or `TINTERO_MODEL=models/<file>.gguf` to select a different model file. Set `TINTERO_API_KEY` to require authentication. Use `TINTERO_MODELS_DIR` to mount another model directory or `TINTERO_TOKENIZER_DIR` for another directory containing `tokenizer/`.

For direct `docker run` launches, use `-p 127.0.0.1:8085:8080`. Inside the container, the server and health check use `TINTERO_HOST` and `TINTERO_PORT`, which default to `0.0.0.0` and `8080`.

## Release archives

- [Ubuntu 24.04 with CUDA or ROCm](PRESETS.md#run-a-preset)
- [Windows with NVIDIA](INKLING2-MINI.md#native-windows-startup)

## Build from source

You need a C++20 compiler, CMake 3.24+, Ninja, Git, Python 3.10+ with `venv`, and either ROCm under `/opt/rocm` or the NVIDIA CUDA Toolkit.

```sh
git clone https://github.com/GodGMN/tintero
cd tintero
```

AMD HIP (`gfx1100`, tested with ROCm 7.2.1):

```sh
cmake -S . -B build-ik2 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_HIP=ON -DTINTERO_BUILD_TESTS=OFF \
  -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ \
  -DCMAKE_HIP_ARCHITECTURES=gfx1100 -DGPU_TARGETS=gfx1100
cmake --build build-ik2 --target tintero -j4
```

For the **Radeon AI PRO R9700** (RDNA 4, `gfx1201`), see the [Linux build, hardware checks and experimental presets](HIP-PORT.md#radeon-ai-pro-r9700) and [performance and accuracy notes](RDNA4.md).

NVIDIA CUDA (`sm_80+` — RTX 30/40/50 series, A100, H100, DGX Spark):

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero ik2_kernels_test -j4
./build/ik2_kernels_test
```

Windows (MSVC + CUDA, tested with Visual Studio 2022 Build Tools and CUDA 13.1 on an RTX 4070 12 GB — run each line in *Developer PowerShell for VS*):

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero ik2_kernels_test ik2_host_store_test ik2_served_policy_test -j4
ctest --test-dir build --output-on-failure
```

Windows HIP (ROCm 7.2, `gfx1100`) builds with the HIP options above, pointed at your ROCm install's `clang++`. A contributor built it and ran it on an RX 7900 XTX; it is not part of CI.

On Windows, create the Python virtual environment with `python -m venv .venv`, activate it with `.\.venv\Scripts\Activate.ps1`, install `docker/requirements.txt` and `huggingface_hub`, download the GGUF, export the tokenizer, and start a preset (for example `docs/inkling2-mini/cuda-12gb-tiered.json` on a 12 GB card).

### Start a Linux build

The example uses a 24 GB NVIDIA GPU. For a 12 GB NVIDIA card use `cuda-12gb-tiered.json`. For the RX 7900 XTX build above use `ik2-mini-gfx1100.json`. See [all presets](PRESETS.md).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r docker/requirements.txt huggingface_hub
hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-IQ4_NL.gguf \
  --out ik2 --chat-template tools/ik2/chat_template.jinja
python serve/server.py --engine tintero --config docs/inkling2-mini/cuda-24gb-fp4.json \
  --host 127.0.0.1 --port 8085
```
