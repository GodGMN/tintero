<h1><picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/tintero-wordmark-dark.png">
  <img src="assets/tintero-wordmark.png" alt="Tintero" width="300">
</picture></h1>

**Run Qwen4 on your PC, even on a 12 GB NVIDIA card.**

Chat in your browser or connect your coding assistant. Tintero runs [Qwen4-35B-A3B](docs/qwen4/README.md) and [Inkling-2-Mini](docs/INKLING-SETUP.md) locally, one model at a time.

CUDA and HIP builds from source also include experimental [Mistral 5 Nano support](docs/nemochonk/README.md) for DMix and IQ2_XXS GGUFs.

| Your hardware | What to run |
| --- | --- |
| NVIDIA RTX 30/40/50 series · 12–16 GB VRAM | **Qwen4** or Inkling with 32 GB of system RAM |
| NVIDIA RTX 30/40/50 series · 24 GB+ VRAM | **Qwen4** or Inkling with 16 GB of system RAM |
| AMD Radeon | [Qwen4 from source](docs/qwen4/HIP.md) (experimental) or [Inkling](docs/INSTALLER.md) on the RX 7900 XTX and AI PRO R9700 |
| Intel Arc Pro B50 · 16 GB VRAM | [Qwen4 text generation from source](docs/INTEL.md) on Linux with SYCL and Level Zero (experimental) |
| Mac with Apple Silicon | [Inkling for macOS](docs/METAL.md), tested on an M5 with 24 GB of unified memory |

## Quick start

On **Windows or Linux with NVIDIA**, [download Tintero](https://github.com/GodGMN/tintero/archive/refs/heads/main.zip), unzip it and open the folder. You’ll need Python 3.10+ and a [compatible GPU driver](docs/INSTALLER.md#hardware-and-prerequisites).

1. On **Windows**, double-click `INSTALL-TINTERO-WEB.bat`. On **Linux**, run `sh install-web.sh`.
2. Select **Qwen4** instead of **Automatic**, which prefers Inkling. Check the download size (about 33–37 GB) and click **Install**.
3. Click **Open Tintero** and choose **Chat**. Keep the terminal open while you use it.

![Tintero Chat streams a Python snippet that draws a pixel heart. The user copies the code.](assets/chat.gif)

*Chat demo with a scripted reply. [See measured speeds](#performance).*

## Connect your app

Open [Chat](http://127.0.0.1:8085/#chat) to try a prompt or [Monitor](http://127.0.0.1:8085/#monitor) to see live speed and memory use. [Restart a saved setup](docs/INSTALLER.md#guided-native-installation).

For an OpenAI-compatible client, set the **base URL** to `http://127.0.0.1:8085/v1` and the **model** to `qwen4` or `inkling-2-mini`. The [API guide](docs/API.md) includes examples for Chat Completions, Responses and Anthropic Messages.

To send pictures, start Qwen4 or Inkling with a vision preset and the model's projector file. The Windows release archive includes the image encoder, so you only download the projector. See [Qwen4 images on Windows](docs/qwen4/README.md#images-on-windows) or [Inkling images on Windows](docs/INKLING2-MINI.md#native-windows-startup).

## Performance

On an **RTX 4070 with 12 GB of VRAM**, Qwen4 generated **190.6 tokens/s** across four code completions and two chats with the [coding preset](docs/qwen4/README.md#ista-gsq-rco-iq3_xxs-on-cuda). This includes reasoning tokens. Prompts and settings vary across systems.

[![Generation speed in tokens per second for Qwen4 and Inkling on tested GPUs. Open the results table for values and test conditions.](assets/performance.png)](docs/RESULTS.md)

[Results and test conditions](docs/RESULTS.md) · [Community benchmarks](docs/RESULTS.md#community-benchmarks) · [All speed reports](https://github.com/GodGMN/tintero/issues?q=is%3Aissue%20label%3Aspeed-report) · [Benchmark your GPU](docs/DOCTOR.md) · [Update the chart](scripts/readme/README.md)

## Guides

- **Install** · [Terminal and unattended setup](docs/INSTALLER.md) · [Releases](https://github.com/GodGMN/tintero/releases) · [Docker for Qwen4](docs/qwen4/README.md#run-a-cuda-release) · [Docker for Inkling](docs/INKLING-SETUP.md#docker-on-linux)
- **Qwen4** · [CUDA build](docs/qwen4/README.md#build-the-native-cuda-engine) · [AMD build](docs/qwen4/HIP.md#build) · [Coding preset](docs/qwen4/README.md#ista-gsq-rco-iq3_xxs-on-cuda) · [Vision](docs/qwen4/README.md#still-images)
- **Inkling** · [Build from source](docs/INKLING-SETUP.md#build-from-source) · [Hardware presets](docs/PRESETS.md) · [Experimental 12–16 GB HIP tiering](docs/PRESETS.md#12-gb-cuda-cards) · [Vision](docs/HIP-PORT.md#image-encoder)
- **Reference** · [Runtime settings](docs/SETTINGS.md) · [HTTP API](docs/API.md) · [All documentation](docs/README.md)

## Related models

[![Qwen4 Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FQwen4-35B-A3B-Cyber&label=Qwen4%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) [![Inkling Cyber downloads](https://img.shields.io/endpoint?url=https%3A%2F%2Fgimeno.dev%2Fapi%2Fbadges%2Fdownloads%2FInkling-2-Mini-Cyber&label=Inkling%20Cyber&labelColor=24292f&style=flat&logo=huggingface&logoColor=white)](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF)

Our optional cybersecurity fine-tunes are available as [Qwen4 Cyber](https://huggingface.co/sergiogmn/Qwen4-35B-A3B-Cyber-GGUF) and [Inkling Cyber](https://huggingface.co/sergiogmn/Inkling-2-Mini-Cyber-GGUF) for Tintero, llama.cpp, LM Studio and Ollama. [Convert Qwen4 Cyber to MLX](scripts/mlx/convert_mlx.ipynb).

## Contributing

Tried another GPU? [Share your results](docs/DOCTOR.md) or [contribute support](CONTRIBUTING.md).

## Credits

Tintero builds on [Maya’s Inkling engine](https://github.com/alesha-pro/maya-inkling-mini). [Project Maya](https://github.com/mw00/project-maya) grew out of [Strata](https://github.com/Niko1221/Strata). Selected RDNA 3/3.5 Wave32 HIP kernels are adapted from [CIRU](third_party/ciru/NOTICE) (Apache-2.0). [Qwen](https://huggingface.co/Qwen/Qwen4-35B-A3B) and Thinking Machines released the base models, [incoai](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) released the Inkling DFlash2 drafter, and [ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF), [Unsloth](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) and [ISTA-DASLab](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) provide the GGUF weights. [MIT license](LICENSE)
