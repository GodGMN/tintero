<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tintero-wordmark-dark.png">
  <img src="assets/tintero-wordmark.png" alt="Tintero" width="300">
</picture></h1>

Tintero is a local inference server for **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** and **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** with OpenAI, Responses and Anthropic-compatible APIs. It runs on **NVIDIA (CUDA)** and **AMD (HIP)** GPUs on Linux and native Windows, and on [**Apple Silicon (Metal)**](docs/METAL.md) on macOS.

- **Qwen4-35B-A3B** (CUDA, experimental [HIP](docs/qwen4/HIP.md)): runs full-resident `Q4_K_M` on 24 GB+ GPUs or up to 131K context on 12 GB cards with `IQ3_XXS` and expert caching. Supports MTP and DFlash2 speculative decoding, multi-request batching, live LoRA hot-swapping, per-request runtime abliteration (`"ablate": true/false`) and still-image vision. [Qwen4 guide](docs/qwen4/README.md).
- **Inkling-2-Mini** (CUDA, HIP, [Metal](docs/METAL.md)): runs full-resident on 24 GB+ GPUs with FP8/FP4 KV cache, or on 12 GB CUDA cards (and experimental 12–16 GB HIP) with tiered VRAM/RAM/disk expert caching. Supports continuous batching, MTP and DFlash2 drafting, live LoRA, vision and per-request runtime abliteration (`"ablate": true/false`, or `IK2_ABLATE_MODE=on` to enable by default).

### Tested hardware

#### Qwen4-35B-A3B (CUDA)

| GPU | Workload | Throughput (tok/s) |
| --- | --- | ---: |
| DGX Spark GB10 | Q4_K_M, resident, 131K ctx, high reasoning (4 coding prompts) | 64 plain / 89 MTP / 102 DFlash2 decode |
| DGX Spark GB10 | Q4_K_M, resident, 4K / 16K prompt (greedy) | 2,568–2,599 / 2,422–2,430 prefill |
| A100 40 GB | Q4_K_M, resident, greedy code | 96 plain / 183 MTP decode |
| L4 24 GB | Q4_K_M, cache mode + MTP, greedy code | 77–82 decode (56 plain resident) |
| L4 (8.8–10.6 GiB free VRAM) | IQ3_XXS coding preset, 131K ctx, MTP5, sampled coding | 109.5–122.5 decode / 3,037–3,209 prefill (8K) |

#### Inkling-2-Mini

| GPU | Workload | Throughput (tok/s) |
| --- | --- | ---: |
| RX 7900 XTX, gfx1100 | IQ4_NL, FP8, one stream, 4K prompt | 3,459.46 prefill / 111.01 decode |
| DGX Spark GB10 | IQ4_NL quality preset, one stream | 45.04 median decode |
| DGX Spark GB10 | UD-Q4_K_XL + Q8 DFlash2, 8 active coding streams | 121.07–128.71 aggregate |
| RTX 4070 12 GB (Windows 10) | IQ4_NL, FP4-global, `IK2_GPU_SERVED=1` (16 GiB RAM) | 874 prefill (16K) / 28.3–28.8 decode |
| RTX 3090 24 GB (Linux) | IQ4_NL, FP4-global, `cuda-24gb-fp4`, one stream, 4K prompt | 1,608.80 prefill / 96.97 decode |
| RTX 3090 24 GB (Linux) | UD-Q4_K_XL + Q8 DFlash2, FP4-global, one stream, 254K prompt (synthetic) | 1,151.11 prefill / 133.47 decode (90.4–95.6 chat) |
| Tesla T4 15 GB (Linux) | IQ4_NL, FP4-global, `IK2_GPU_SERVED=1`, 4K prompt | 620.32 prefill / 29.73 decode |
| A100-SXM4-80GB (historical) | IQ4_NL, FP8, one stream | 2,155–2,184 prefill / 98.8 decode |

Full methodology and comparisons are in the [Qwen4 guide](docs/qwen4/README.md) and [Inkling preset measurements](docs/PRESETS.md#measurements). CUDA supports Ampere through Blackwell (`sm_80`–`sm_121a`, x86_64 and ARM64), with experimental Turing (`sm_75`) source builds via `-DCMAKE_CUDA_ARCHITECTURES=75-real`.

### Other GPUs

Running Tintero on a GPU that isn't listed above? Ask your coding agent to make it work on your machine and send us a PR. We'll happily merge it and credit you.

### Our abliterated models

[![Qwen4 Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FQwen4-35B-A3B-Cyber&label=Qwen4%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) [![Inkling Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FInkling-2-Mini-Cyber&label=Inkling%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF)

Cybersecurity fine-tunes ready for Tintero, llama.cpp, LM Studio or Ollama:

- **[Qwen4-35B-A3B-Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF):** GGUFs from 12 GB cards (`IQ2_S`, `IQ3_XXS`) up to `Q8_0`, plus a 74 MB GGUF LoRA. For Apple Silicon MLX, use [`scripts/mlx/convert_mlx.ipynb`](scripts/mlx/convert_mlx.ipynb).
- **[Inkling-2-Mini-Cyber](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF):**

| VRAM | File |
|---|---|
| 16 GB | `Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf` (13.6 GB) |
| 24 GB | `Inkling-2-Mini-Cyber-IQ4_NL.gguf` (17.6 GB) |
| 32 GB | `Inkling-2-Mini-Cyber-Q6_K.gguf` (24.7 GB) |
| 48 GB+ | `Inkling-2-Mini-Cyber-Q8_0.gguf` (27.8 GB) |

## Quick start

### Guided native installer for Linux and Windows

Clone this repository and open `INSTALL-TINTERO-WEB.bat` on Windows or `INSTALL-TINTERO.desktop` on Linux for a local setup wizard in your browser. Linux users can also run `./install-web.sh`. The wizard checks compatibility and shows the download size before you approve installation.

For the terminal installer, run `./install.sh` on Linux or `INSTALL-TINTERO.bat` on Windows. You need Python 3.10+ with venv and a working GPU driver. Use `--check` for a read-only compatibility report. The [installer guide](docs/INSTALLER.md) covers runtime libraries, source builds, model sizes and unattended installation.

### Qwen4-35B-A3B (CUDA)

Put a Qwen4 GGUF (from [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) or [Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF)) in `models/` and start the `v0.4.1` CUDA image (tokenizer and chat template are loaded from the GGUF):

```sh
docker run --rm --gpus all -p 127.0.0.1:8085:8080 \
  -v "$PWD/models:/opt/tintero/models:ro" \
  -e TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json \
  -e TINTERO_MODEL=/opt/tintero/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  ghcr.io/godgmn/tintero:v0.4.1-cuda
```

Once ready, send a request:

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"max_tokens":512}'
```

Or open http://127.0.0.1:8085 in a browser to chat and watch speed, VRAM and requests live.

See [docs/qwen4/README.md](docs/qwen4/README.md) for 12 GB `IQ3_XXS` presets, MTP/DFlash2, Linux/Windows releases, source builds and vision.

### Inkling-2-Mini

The Docker steps below are for Linux with a **24 GB+** GPU, which holds the whole model in VRAM. You need Docker Engine 25+, Docker Compose 2.30+, and the NVIDIA Container Toolkit for CUDA or the ROCm drivers for AMD. The `IQ4_NL` download is about 18 GB. Install the Hugging Face CLI (`hf`) to download it.

- **12 GB NVIDIA card (and experimental 12–16 GB AMD HIP):** use the [`cuda-12gb-tiered.json`](docs/PRESETS.md#12-gb-cuda-cards) preset on CUDA. It keeps the hottest experts in VRAM and the rest in pinned host RAM, so plan on 32 GB of system RAM (or let the engine fall back automatically to the 3-tier VRAM/RAM/disk store on 16 GB RAM hosts). It measured 28–30 tok/s decode and 874 tok/s on 16K prompts on an RTX 4070 under native Windows 10, and 29.7–32.8 tok/s decode on a Tesla T4 15 GB under Linux; on Linux, set `TINTERO_CONFIG=docs/inkling2-mini/cuda-12gb-tiered.json` with the steps below or a source build. On AMD HIP (RDNA 3 / 3.5 / 4), `IK2_GPU_SERVED=1` and the 3-tier `HostExpertStore` are wired experimentally (single-stream `hipGraph` capture by default; physical benchmarks on a 12–16 GB Radeon card are pending).
- **Apple Silicon:** follow the [native Metal build](docs/METAL.md).
- **Windows:** there is no Docker route. Use the prebuilt `windows-x86_64-cuda.zip` archive from [GitHub Releases](https://github.com/GodGMN/tintero/releases) (RTX 30/40/50, `sm_80`–`sm_120a`, bundled CUDA 12.8 runtime DLLs, NVIDIA driver 570+, no CUDA Toolkit install required) or build from source with MSVC and CUDA, as described under *Without Docker* below and in [native Windows startup](docs/INKLING2-MINI.md#native-windows-startup).

**1. Clone Tintero and download the model.**

```sh
git clone https://github.com/GodGMN/tintero
cd tintero
mkdir -p models ik2
hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
```

**2. Build and start the server.** Pick the profile for your GPU.

```sh
# NVIDIA (RTX 30/40/50, A100, H100, DGX Spark)
docker compose --profile cuda up --build --wait

# AMD RX 7900 XTX (RDNA3 gfx1100)
docker compose --profile hip up --build --wait
```

Compose builds from this checkout. To run the prebuilt `v0.4.1` images or release tarballs instead, see [Run a preset](docs/PRESETS.md#run-a-preset).

On first start, Tintero exports the tokenizer from the GGUF into a Docker volume and reuses it on restart. An existing complete export in `ik2/tokenizer` takes precedence. Both the model and the existing tokenizer are mounted read-only. Compose waits for the engine to load the model before reporting the container healthy. Send the API request in step 3 when the command returns. If startup fails, use `docker compose logs cuda` or `docker compose logs hip`.

Compose publishes the API at `127.0.0.1:8085` by default. Set `TINTERO_HTTP_PORT` to change the host port.
Set `TINTERO_CONFIG=docs/inkling2-mini/<preset>.json` to use another [hardware preset](docs/PRESETS.md) or `TINTERO_MODEL=models/<file>.gguf` to select a different model file. Set `TINTERO_API_KEY` to require authentication. Use `TINTERO_MODELS_DIR` to mount another model directory or `TINTERO_TOKENIZER_DIR` for another directory containing `tokenizer/`.

Runtime abliteration directions are bundled and loaded automatically for both Qwen4-35B-A3B and single-GPU Inkling-2-Mini, staying **off by default** (stock output unless requested). Pass `"ablate": true` on any request, set `IK2_ABLATE_MODE=on` to default Inkling requests to abliterated (or `"sampling": {"ablate": true}` in a preset for either model), or disable direction loading completely with `IK2_ABLATE_MODE=off` / `QWEN4_ABLATE_VEC=`.

For direct `docker run` launches, use `-p 127.0.0.1:8085:8080`. Inside the container, the server and health check use `TINTERO_HOST` and `TINTERO_PORT`, which default to `0.0.0.0` and `8080`.

<details>
<summary>Without Docker: prebuilt release archive or build from source</summary>

**Prebuilt Ubuntu 24.04 tarballs** (`x86_64-cuda`, `aarch64-cuda`, `x86_64-hip-gfx1100`) are attached to each [GitHub Release](https://github.com/GodGMN/tintero/releases). Extract into an empty directory on a host with matching CUDA 13.1 or ROCm 7.2 runtime libraries, install `requirements.txt` in a Python `venv`, export the tokenizer, and run:

```sh
TINTERO_CONFIG=docs/inkling2-mini/cuda-24gb-fp4.json TINTERO_HOST=127.0.0.1 TINTERO_PORT=8085 ./entrypoint.sh
```

**Prebuilt Windows CUDA zip** (`windows-x86_64-cuda.zip`) is also attached to each [GitHub Release](https://github.com/GodGMN/tintero/releases) for RTX 30/40/50 (`sm_80`–`sm_120a`) GPUs. It bundles the CUDA 12.8 runtime DLLs (NVIDIA driver 570+, no CUDA Toolkit install required). Download the zip and `SHA256SUMS.txt`, verify the hash, extract, create `.venv`, install `docker\requirements.txt`, export the tokenizer, and run `START-TINTERO.bat --config docs\inkling2-mini\cuda-24gb-fp4.json --port 8085` (or `cuda-12gb-tiered.json` on 12 GB cards). See [native Windows startup](docs/INKLING2-MINI.md#native-windows-startup) for the exact commands.

**Build from source** (requires a C++20 compiler, CMake 3.24+, Ninja, Git, Python 3.10+ with `venv`, and either ROCm under `/opt/rocm` or the NVIDIA CUDA Toolkit):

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

For the **Radeon AI PRO R9700** (RDNA 4, `gfx1201`), see the [Linux build, hardware checks and experimental presets](docs/HIP-PORT.md#radeon-ai-pro-r9700) and [performance and accuracy notes](docs/RDNA4.md).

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

Install Python dependencies (Linux), download the model, export the tokenizer, and start a preset from [docs/PRESETS.md](docs/PRESETS.md):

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

</details>

**3. Send a message.** Once the model has loaded, run this in another terminal:

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"reasoning_effort":"none","temperature":0,"max_tokens":48}'
```

The answer is in `choices[0].message.content`. To connect a client, set its base URL to `http://127.0.0.1:8085/v1` and its model to `inkling-2-mini`.

The web app at http://127.0.0.1:8085 has a chat, a live monitor (decode and prefill speed, VRAM, the last requests) and the server's settings.

If you set an API key, add it as a Bearer token. See [authentication](docs/API.md#authentication) for both accepted headers.

## Configuration and docs

- [Qwen4 guide](docs/qwen4/README.md) covers `Q4_K_M` and 12 GB `IQ3_XXS` presets, MTP/DFlash2, batching, vision and benchmarks.
- [Qwen4 on AMD HIP](docs/qwen4/HIP.md) covers experimental RDNA 3/3.5 builds.
- [Inkling hardware presets](docs/PRESETS.md) list ready-to-run configs for 12 GB and 24 GB CUDA cards, 80 GB GPUs, DGX Spark GB10, and RX 7900 XTX.
- [HTTP API](docs/API.md) covers authentication, binding beyond loopback, readiness, chat, Responses, Anthropic Messages, metrics and MCP.
- [Speed benchmark](docs/BENCHMARK.md) explains how to measure prefill and decode throughput and submit a speed report.
- [Runtime settings](docs/SETTINGS.md) cover context size, KV precision, batching, speculative decoding, live LoRA, and runtime abliteration (`QWEN4_ABLATE_VEC` / `IK2_ABLATE*`).
- [Vision](docs/HIP-PORT.md#image-encoder) covers Inkling (`tintero-vision` + `mmproj`); see [Qwen4 still images](docs/qwen4/README.md#still-images) for Qwen4.
- [HIP port & benchmarks](docs/HIP-PORT.md) document the 393K FP8/FP4 context measurements and kernel parity tests.

## Credits

Tintero builds on [Maya’s Inkling engine](https://github.com/alesha-pro/maya-inkling-mini). [Project Maya](https://github.com/mw00/project-maya) grew out of [Strata](https://github.com/Niko1221/Strata). Selected RDNA 3/3.5 Wave32 HIP kernels are adapted from [CIRU](third_party/ciru/NOTICE) (Apache-2.0). [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Thinking Machines released the base models, [incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) released the Inkling DFlash2 drafter, and [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) provide the GGUF weights. [MIT license](LICENSE)
