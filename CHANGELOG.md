# Changelog

Tintero releases are published on GitHub (Releases). Changes that are merged but not yet in a release are listed under
Unreleased. `VERSION` holds the number of the latest release.

## Unreleased

- Qwen4 prefill on Ampere reads prompts about 15-17% faster on an RTX 3060 with the IQ3_XXS checkpoint and Q8 KV, with the same tokens, by using sparse attention, residual and pooling paths that were limited to SM89. `TINTERO_QWEN4_AMPERE_PREFILL=0` restores the previous ones. [Details](docs/qwen4/README.md#sm89-windowed-prefill).

## v0.5.0 - 2027-01-02

- Qwen4 on the RX 7900 XTX gets a [360K coding preset](docs/qwen4/native-iq3-xxs-code-gfx1100.json), faster prompt processing and improved expert and PLE caching. The nine-case IQ3_XXS coding suite took 33.73 s against 73.16 s in [the baseline run](https://github.com/GodGMN/tintero/pull/361).
- Qwen4 on NVIDIA Blackwell adds an experimental native NVFP4 safetensors loader for a single GPU, with optimized prompt processing and speculative verification.
- Mistral 5 Nano on Strix Halo adds [one-million-token presets and an optional HIP draft worker](docs/nemochonk/STRIX_HALO.md). The context budget includes both input and output.
- [System One](docs/systemone/USER_GUIDE.md) adds structured choices, scores and yes/no decisions at `POST /v1/systemone`. Configure a dedicated model with `decision` or route requests across several with `decisions`. The chat model keeps its own engine.
- The [Linux HIP package](docs/PRESETS.md) includes the Nano draft worker, LFM3 decision engine and the Nano presets. System One still requires separate weights and tokenizer files.

- New `docs/qwen4/native-iq3-xxs-code-256k.json`: the IQ3_XXS coding preset with a 262,144-token context and inactive conversations parked in RAM. On an RTX 5060 Ti 16 GB, returning to a 233K-token conversation took 1.2 s of prompt reading instead of 95 s. [Prefix slots](docs/qwen4/README.md#concurrent-requests-and-prefix-slots).

- Qwen tool calls no longer lose their arguments without a word. A parameter written as `<path>value</path>` instead of `<parameter=path>`, or a call that lost its `<function=`, is read as meant when the request's tools declare those names. Any other text in place of the parameters makes the call malformed, as it already does in GLM's form.

- One multi-arch HIP image (`gfx1100`, `gfx1151`, `gfx1201`) for several containers per machine: `--build-arg TINTERO_VISION=yes` adds `tintero-vision` (CPU and HIP), `TINTERO_INSTANCE` gives each container its own prefix-cache, slot-spill and vision-cache directories, `TINTERO_VISION`, `TINTERO_START_UNLOADED`, `TINTERO_IDLE_UNLOAD_S` and `TINTERO_BACKEND` set the preset from the environment, and the Docker health check accepts a `start_unloaded` container waiting unloaded. [Multi-container service](docs/HIP-PORT.md#multi-container-service).

- CMake now checks that the OpenMP it finds links. On Windows HIP with MSYS2 on `PATH`, Clang was paired with GNU libgomp and the build failed at link time with undefined `__kmpc_*` symbols; it now builds without the AVX2 host lane and warns (#286).

- NemoChonk Nano reuses prompts across edits, turns and alternating conversations. It keeps recurrent states at selected positions and displaced conversations in up to 512 MiB of host RAM, and supports persistent text prefixes on disk. `TINTERO_NANO_PREFIX_MIB=0` restores the single checkpoint. [Prompt cache](docs/nemochonk/README.md#prompt-cache).

- NemoChonk suffix speculation is now off by default because it can change answers, including greedy ones, and make identical runs differ. Set `TINTERO_NEMOCHONK_SPEC=1` to opt in. [Settings](docs/SETTINGS.md#speculation-pacing-and-nemochonk-suffix-drafts).

- The speculation auto-pause no longer gets stuck when plain decoding becomes lastingly slower, and a slow first plain step no longer disables it. Applies to Inkling and NemoChonk.

- NemoChonk sparse expert projections add their partial sums in one order for every batch size. Before, a prompt chunk or verification window rounded differently from a single-token step.

- Fix `start_unloaded` rejecting a first request with `ablate`, `logit_bias`, `ignore_eos` or `logprobs`: the model loads first, then the request is checked against what the engine supports (#269).

- Glimmer resident prompt reuse is now on by default in CUDA builds too (verified on an L4, sm_89), matching HIP. Set `TINTERO_GLIMMER_NO_REUSE=1` before starting the server to disable it. [Glimmer](docs/glimmer/README.md#resident-prompt-reuse).

- `start_unloaded` (`--start-unloaded`): the server listens without loading the model, and the first generation request loads it. With `idle_unload_s`, one always-running server can replace socket activation, and polling `/health`, `/metrics` or the web app never loads the model. Idle unload now also ends the vision encoder. [Settings](docs/SETTINGS.md#loading-the-model-on-demand).
- Try suffix speculation on single-stream Qwen4 text without draft weights. Set `TINTERO_QWEN4_MTP=0` and `TINTERO_QWEN4_SUFFIX_ONLY=1` and omit `--draft`.
- Reuse Inkling text prefixes from host RAM and switch live LoRA adapters with continuous batching. CUDA also supports paged global FP8 and FP4 KV.

## v0.4.1 - 2026-12-13

- **Bundled runtime abliteration for Qwen4-35B-A3B and Inkling-2-Mini:** ship the Qwen4-35B-A3B rank-2 block projection direction (`tools/qwen4_ablate/directions/r2_perlayer_mean2k_pc3.f32`) alongside Inkling's `v21-pc4.f32` across Linux, Windows and Metal release archives and Docker images. `serve/server.py` loads both automatically while keeping ablation **off by default** (stock output unless a request sends `"ablate": true` or a preset enables it), and unifies `IK2_ABLATE_MODE` (`auto` / `on` / `off`) between native launches and Docker. Disable direction loading completely with `IK2_ABLATE_MODE=off`, `IK2_ABLATE=`, or `QWEN4_ABLATE_VEC=`.
- **Built-in web app and live engine metrics:** chat, live speed/VRAM/expert-residency monitor and settings UI at `http://127.0.0.1:8085`.
- **Guided native installer and `tintero doctor`:** `./install.sh` / `INSTALL-TINTERO.bat` for Linux and Windows, and `tintero.py doctor` for reproducible anonymized hardware and speed reports.
- **VRAM/RAM pre-check and Qwen4 low-VRAM resilience:** pre-load VRAM/RAM feasibility check (`IK2_PRECHECK`) with per-layer GGUF page release, plus elastic Qwen4 expert memory reclamation and prefill buffer clamping under tight VRAM.
- **AMD HIP updates:** experimental RDNA 2 (`gfx1030`–`gfx1036`) HIP support, and Radeon AI PRO R9700 (`gfx1201`) FP8 KV and adaptive MoE presets.
- Experimental `TINTERO_QWEN4_CPU_MISS=1` for Qwen4 on CUDA cards that hold only part of the routed experts: decode and verify passes compute missed experts on the CPU from the pinned host pool instead of uploading them. Off by default. [Settings](docs/qwen4/README.md).
- Fix the `TINTERO_QWEN4_PROFILE=1` decode table with MTP or DFlash2: verify passes were counted as prompt reading.

## v0.4.0 - 2026-12-13

- Run [Qwen4-35B-A3B](docs/qwen4/README.md) natively on CUDA with the tokenizer and chat template from the GGUF. Linux and Windows CUDA packages include Q4_K_M presets for text, MTP, DFlash2 and vision. The Windows text launcher is experimental.
- Use the IQ3_XXS coding preset for sampled generation and repeated edits with a 131,072-token context limit. It includes a compact MTP vocabulary and a per-request token cache.
- Fix Qwen4 verification differences between cached and resident experts and between single and concurrent requests.
- Download model weights separately. DFlash2 requires a separate draft model. Vision requires a projector and a separately built helper.
- Faster Inkling-2-Mini decoding and prompts on 12 GB CUDA cards (`IK2_GPU_SERVED`). The VRAM hot set follows recent use instead of lifetime counts. Missed experts copy while the experts already in VRAM compute. Prompts read hot experts in place and stage only missing ones, which frees the 1 GiB prompt cache. The 12 GB preset uses 2,048-token chunks. On an RTX 4070 with 8.9 GiB of VRAM free, decode went from 16–18 to 28–30 tok/s and 16K prompts from 311 to 874 tok/s, with identical output tokens.
- `--vram-gb` sizes its headroom from the simulated card.

## v0.3.0 - 2026-11-29

- Add experimental Apple Silicon support through Metal. [@JoseCarlosGarcia95](https://github.com/JoseCarlosGarcia95) contributed the backend and tested streaming and non-streaming chat on a 24 GB M5. The [Metal guide](docs/METAL.md) covers the preset and the prebuilt macOS 15+ arm64 archive.
- Cancel active Metal generation and discard queued requests on shutdown. The server now waits for a final answer only when the engine advertises `WRAP`, and context reloads wait for the old engine to exit.
- Forward the visible GPU count to the engine in multi-GPU configurations. The server accepts `top_k` up to 1,000 and preserves `0` for no additional cutoff.
- CUDA and HIP choose a fresh default sampling seed at engine startup. Set `IK2_SEED` for a repeatable base seed or pass a seed with a request.

## v0.2.1 - 2026-11-28

- Fix Windows HIP compilation with ROCm 7.2 in the FP4 attention and sparse-page kernels. Thanks to @SergioSV96 for the fix.
- Include the long-context MTP preset for the RX 7900 XTX.

## v0.2.0 - 2026-11-28

- **Native Windows (MSVC + CUDA)** builds, and a 3-tier VRAM / pinned RAM / Direct-I/O disk expert store for 12 GB
  cards. New preset `cuda-12gb-tiered.json`.
- **GPU-served experts** (`IK2_GPU_SERVED=1`): the CUDA token graph copies a missing expert from pinned RAM and reuses
  it on later passes. Expert usage profiles persist across sessions, and the expert cache sizes itself from the free
  VRAM budget (`--cache-gb`, `--vram-gb`).
- **DFlash2 speculative drafting** on CUDA and HIP through `--draft`, with the `dgx-spark-dflash2.json` preset.
- **Adaptive MTP** for single-user DGX Spark coding (`dgx-spark-quality.json`), and an RX 7900 XTX coding preset with
  an eight-position verification window (`ik2-mini-gfx1100-mtp.json`, `IK2_DRAFT_WIDTH=8`). New Strix Halo preset
  `strix-halo-gfx1151.json`.
- **Radeon:** packed FP4 attention is batched across decode rows.
- **Lower host RAM:** the resident GGUF mmap is released after the VRAM upload.
- **Hard `thinking_budget`** for Inkling-2-Mini in the server.
- **Docker:** Compose quick start, tokenizer export on first start, and a readiness health check.
- **Fix: About > Updates in installed copies.** A Docker image or release tarball has no `.git`, so the update check
  fell back to a different project's releases. It now asks `GodGMN/tintero` with the user agent `tintero/<version>`. A
  git checkout still asks its own `origin`, so a fork checks its own releases. `TINTERO_UPDATE_CHECK=0` turns the
  check off, as `MAYA_UPDATE_CHECK=0` does; if both are set, `TINTERO_UPDATE_CHECK` decides.
- The native engine and GPU kernels are split into separate sources by subsystem.

## v0.1.0 - 2026-11-27

First public release.

- **Images and tarballs:** CUDA (`sm_80` to `sm_121a`, Linux x86_64 and arm64) and AMD HIP (`gfx1100`, Linux x86_64)
  Docker images on GHCR, and Ubuntu 24.04 tarballs with `SHA256SUMS.txt`.
- **NVIDIA CUDA:** full-resident inference, bit-exact continuous batching (`IK2_BATCH`), grouped Tensor-Core MoE
  (`IK2_BATCH_GROUP_MOE=1/2`), native Blackwell block-scaled FP4 MMA (`IK2_BLACKWELL_NVFP4=1`), `IK2_KV=fp4-global`
  long-context KV, graphed MTP speculative decoding (`--draft`) and pinned-staging fast model loads.
- **AMD HIP (`gfx1100`, ROCm 7.2):** full-resident RDNA3 inference, FP8 and FP4-global KV, and graphed MTP speculative
  decoding.
- **Presets** in `docs/inkling2-mini/`: `ik2-mini-gfx1100.json`, `cuda-24gb-fp4.json`, `cuda-80gb.json`,
  `dgx-spark-quality.json`, `dgx-spark-batched-nvfp4.json` and `dgx-spark-longctx-fp4.json`.
- **Runtime abliteration** is optional: `IK2_ABLATE_MODE=on`.
