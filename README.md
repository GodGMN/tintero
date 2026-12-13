<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tintero-wordmark-dark.png">
  <img src="assets/tintero-wordmark.png" alt="Tintero" width="300">
</picture></h1>

Tintero is a local inference server for **[Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)** and **[Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)** with OpenAI Chat Completions, Responses and Anthropic Messages APIs. It runs on **NVIDIA (CUDA)** and **AMD (HIP)** GPUs on Linux and native **Windows**, and on [**Apple Silicon (Metal)**](docs/METAL.md) on macOS.

- **Qwen4-35B-A3B** (native CUDA, experimental [AMD HIP](docs/qwen4/HIP.md)): runs up to 131K context even on 12 GB NVIDIA cards via elastic VRAM/RAM/disk expert caching and `IQ3_XXS` chat and coding presets (embedded MTP, compact draft vocabulary, suffix reuse), or full-resident `Q4_K_M` with MTP or DFlash2 speculative decoding. Supports concurrent multi-request batching, live LoRA hot-swapping, per-request runtime abliteration (`"ablate": true/false`), and opt-in still-image vision. Reads the tokenizer and chat template straight from the GGUF. Prebuilt Linux and Windows CUDA releases are included (the Windows Qwen4 launcher is experimental). [Run Qwen4](docs/qwen4/README.md).
- **Inkling-2-Mini** (CUDA, AMD HIP, [Metal](docs/METAL.md)): keeps the full quantized model resident on **24 GB+ VRAM** cards with FP8/FP4 KV context scaling, or runs on **12 GB** CUDA cards with profile-warmed VRAM expert caching and a 3-tier **VRAM -> pinned RAM -> parallel Direct-I/O disk** store. Supports continuous batching, sparse long-context decode, graphed MTP and DFlash2 speculative decoding, live LoRA, vision, and runtime abliteration (`IK2_ABLATE_MODE=on`).

### Tested hardware

#### Qwen4-35B-A3B (CUDA)

| GPU | Workload | Throughput (tok/s) |
| --- | --- | ---: |
| DGX Spark GB10, `sm_121a` | `Q4_K_M`, resident, 131K ctx, high reasoning (4 coding prompts) | 64 plain / 89 MTP / 102 DFlash2 decode |
| DGX Spark GB10, `sm_121a` | `Q4_K_M`, resident, 4K / 16K prompt (greedy) | 2,568–2,599 / 2,422–2,430 prefill |
| A100 40 GB, `sm_80` | `Q4_K_M`, resident, `--ctx 8192`, greedy code (CUDA graphs) | 96 plain / 183 MTP decode |
| L4 24 GB, `sm_89` | `Q4_K_M`, `--ctx 8192`, cache mode + MTP, greedy code | 77–82 decode (56 plain resident) |
| L4 (`8.8–10.6 GiB` free VRAM) | `IQ3_XXS` coding preset, 131K ctx, MTP5, sampled coding | 109.5–122.5 decode / 3,037–3,209 prefill (8K) |
| Tesla T4 15 GB, `sm_75` | `Q4_K_M`, 10 GiB expert cache (historical baseline) | 220 prefill / 24 decode |

#### Inkling-2-Mini

| GPU | Workload | Throughput (tok/s) |
| --- | --- | ---: |
| RX 7900 XTX, `gfx1100` | `IQ4_NL`, FP8, one stream, 4,096 input tokens, median of three | 3,459.46 prefill / 111.01 decode |
| DGX Spark GB10, `sm_121a` | `IQ4_NL` quality preset, one stream, 512 input tokens | 45.04 median decode |
| DGX Spark GB10, `sm_121a` | `UD-Q4_K_XL` + Q8 DFlash2 preset, eight active sampled coding streams | 121.07 and 128.71 whole-run aggregate |
| RTX 4070 12 GB, `sm_89` (Windows 10) | `IQ4_NL`, FP4-global, `IK2_GPU_SERVED=1` (2,048-token chunks, 16 GiB RAM) | 874 prefill (16K) / 28.3–28.8 decode |
| Tesla T4 15 GB, `sm_75` (Linux) | `IQ4_NL`, FP4-global, `IK2_GPU_SERVED=1`, 4,096 input tokens, median of three | 620.32 prefill / 29.73 decode |
| A100-SXM4-80GB, `sm_80` (historical) | `IQ4_NL`, FP8, one stream | 98.8 decode / 2,155–2,184 prefill across 4K–32K inputs |

See [Qwen4 benchmarks](docs/qwen4/README.md) and [Inkling preset measurements](docs/PRESETS.md#measurements) for context reservations, workload sizes, timing intervals and historical comparisons. The [source-build examples](docs/PRESETS.md#source-only-presets) cover DFlash2 on Spark and the experimental Strix Halo target.

CUDA covers `sm_80` through `sm_121a` (Ampere through Blackwell, x86_64 and ARM64). Experimental Turing builds (`sm_75`, e.g. RTX 20 series and Tesla T4) compile from source with `-DCMAKE_CUDA_ARCHITECTURES=75-real`; prefill attention uses cuBLAS and DFlash2 requires Ampere or newer. See [Qwen4 setup](docs/qwen4/README.md), [Inkling presets](docs/PRESETS.md) and [settings](docs/SETTINGS.md).

### Other GPUs

Running Tintero on a GPU that isn't listed above? Ask your coding agent to make it work on your machine and send us a PR. We'll happily merge it and credit you.

### Our abliterated models (GGUF & LoRA)

[![Qwen4 Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FQwen4-35B-A3B-Cyber&label=Qwen4%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) [![Inkling Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FInkling-2-Mini-Cyber&label=Inkling%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF)

For Tintero, llama.cpp, LM Studio or Ollama, we publish ready-to-run cybersecurity builds:

- **[Qwen4-35B-A3B-Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF):** imatrix GGUFs (`Q3_K_M`, `IQ4_XS`, `Q4_K_M`, `Q5_K_M`, `Q6_K`, `Q8_0`), 12 GB-card GSQ-RCO builds (`IQ2_S` and `IQ3_XXS`), and a drop-in 74 MB GGUF LoRA (`Qwen4-35B-A3B-Cyber-LoRA.gguf`). [`scripts/mlx/convert_mlx.ipynb`](scripts/mlx/convert_mlx.ipynb) converts [Qwen4-35B-A3B-Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber) to 4-, 6- and 8-bit MLX for Apple Silicon on a Colab runtime.
- **[Inkling-2-Mini-Cyber](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF):** ready-to-run GGUFs from 16 GB to 48 GB+ VRAM:

| VRAM | File |
|---|---|
| 16 GB | `Inkling-2-Mini-Cyber-AP-Q3_K_XL.gguf` (13.6 GB) |
| 24 GB | `Inkling-2-Mini-Cyber-IQ4_NL.gguf` (17.6 GB) |
| 32 GB | `Inkling-2-Mini-Cyber-Q6_K.gguf` (24.7 GB) |
| 48 GB+ | `Inkling-2-Mini-Cyber-Q8_0.gguf` (27.8 GB) |

## Quick start

### Qwen4-35B-A3B (CUDA)

Qwen4 reads the tokenizer and chat template directly from your GGUF, with no separate tokenizer export needed. Put a Qwen4 GGUF (for example `Qwen4-35B-A3B-Q4_K_M.gguf` from [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) or [Qwen4-35B-A3B-Cyber-GGUF](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF)) in `models/` and start the `v0.4.0` CUDA container:

```sh
docker run --rm --gpus all -p 127.0.0.1:8085:8080 \
  -v "$PWD/models:/opt/tintero/models:ro" \
  -e TINTERO_CONFIG=docs/qwen4/native-q4-k-m.json \
  -e TINTERO_MODEL=/opt/tintero/models/Qwen4-35B-A3B-Q4_K_M.gguf \
  ghcr.io/godgmn/tintero:v0.4.0-cuda
```

Once ready, send a request to `"model": "qwen4"`:

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"max_tokens":512}'
```

For **12 GB NVIDIA cards** (131K-context `IQ3_XXS` chat and coding presets), MTP and DFlash2 drafters, Linux tarballs, Windows ZIPs, source builds and still-image vision, see [docs/qwen4/README.md](docs/qwen4/README.md).

### Inkling-2-Mini

The Docker steps below are for Linux with a **24 GB+** GPU, which holds the whole model in VRAM. You need Docker Engine 25+, Docker Compose 2.30+, and the NVIDIA Container Toolkit for CUDA or the ROCm drivers for AMD. The `IQ4_NL` download is about 18 GB. Install the Hugging Face CLI (`hf`) to download it.

- **12 GB NVIDIA card:** use the [`cuda-12gb-tiered.json`](docs/PRESETS.md#12-gb-cuda-cards) preset. It keeps the hottest experts in VRAM and the rest in pinned host RAM, so plan on 32 GB of system RAM. It measured 28–30 tok/s decode and 874 tok/s on 16K prompts on an RTX 4070 under native Windows 10, and 29.7–32.8 tok/s decode on a Tesla T4 15 GB under Linux; on Linux, set `TINTERO_CONFIG=docs/inkling2-mini/cuda-12gb-tiered.json` with the steps below or a source build. The tiered store needs CUDA, so 12 GB AMD cards are not supported.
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

Compose builds from this checkout. To run the prebuilt `v0.4.0` images or release tarballs instead, see [Run a preset](docs/PRESETS.md#run-a-preset).

On first start, Tintero exports the tokenizer from the GGUF into a Docker volume and reuses it on restart. An existing complete export in `ik2/tokenizer` takes precedence. Both the model and the existing tokenizer are mounted read-only. Compose waits for the engine to load the model before reporting the container healthy. Send the API request in step 3 when the command returns. If startup fails, use `docker compose logs cuda` or `docker compose logs hip`.

Compose publishes the API at `127.0.0.1:8085` by default. Set `TINTERO_HTTP_PORT` to change the host port.
Set `TINTERO_CONFIG=docs/inkling2-mini/<preset>.json` to use another [hardware preset](docs/PRESETS.md) or `TINTERO_MODEL=models/<file>.gguf` to select a different model file. Set `TINTERO_API_KEY` to require authentication. Use `TINTERO_MODELS_DIR` to mount another model directory or `TINTERO_TOKENIZER_DIR` for another directory containing `tokenizer/`.

Set `IK2_ABLATE_MODE=on` to enable runtime abliteration.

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

If you set an API key, add it as a Bearer token. See [authentication](docs/API.md#authentication) for both accepted headers.

## Configuration and docs

- [Qwen4 guide & presets](docs/qwen4/README.md) cover CUDA releases, `IQ3_XXS` 12 GB chat and coding presets, `Q4_K_M`, MTP/DFlash2 drafting, concurrent batching, vision and benchmarks.
- [Qwen4 on AMD HIP (experimental)](docs/qwen4/HIP.md) covers building and testing the native Qwen4 engine on RDNA 3/3.5 (`gfx1100`–`gfx1151`).
- [Inkling hardware presets](docs/PRESETS.md) list ready-to-run configs for 12 GB and 24 GB CUDA cards, 80 GB GPUs, DGX Spark GB10, and RX 7900 XTX.
- [HTTP API](docs/API.md) covers authentication, binding beyond loopback, readiness, chat, Responses, Anthropic Messages, metrics and MCP.
- [Speed benchmark](docs/BENCHMARK.md) explains how to measure prefill and decode throughput and submit a speed report.
- [Runtime settings](docs/SETTINGS.md) cover context size, KV precision (`fp8` / `fp4-global`), concurrent batching, speculative decoding, live LoRA hot-swapping, and per-request runtime abliteration (`QWEN4_ABLATE_VEC` / `IK2_ABLATE*`).
- [Vision](docs/HIP-PORT.md#image-encoder) requires `tintero-vision` and `mmproj-F16.gguf` (ggml-org) or `mmproj-BF16.gguf` (Unsloth) for Inkling; see [Qwen4 still images](docs/qwen4/README.md#still-images) for Qwen4.
- [HIP port & benchmarks](docs/HIP-PORT.md) document the 393K FP8/FP4 context measurements and kernel parity tests.

## Credits

Tintero builds on [Maya’s Inkling engine](https://github.com/alesha-pro/maya-inkling-mini). [Project Maya](https://github.com/mw00/project-maya) grew out of [Strata](https://github.com/Niko1221/Strata). Selected RDNA 3/3.5 Wave32 HIP kernels are adapted from [CIRU](third_party/ciru/NOTICE) (Apache-2.0). [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Thinking Machines released the base models, [incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) released the Inkling DFlash2 drafter, and [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) provide the GGUF weights. [MIT license](LICENSE)
