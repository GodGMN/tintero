# Inkling-2-Mini presets

Choose a JSON file from `docs/inkling2-mini/`. Each hardware preset uses Inkling's default `high` reasoning effort (0.9) and samples at temperature 1.0. Tintero keeps `top_p` at 1.0. To use greedy decoding, send `"temperature": 0` in the request. You can also override `reasoning_effort` per request. [Inkling thinking effort](https://tinker-docs.thinkingmachines.ai/cookbook/inkling/thinking-effort/) · [Published generation settings](https://huggingface.co/thinkingmachines/Inkling-2-Mini/blob/main/generation_config.json)

| GPU | Workload | Preset | GGUF | KV cache | Context budget |
| --- | --- | --- | --- | --- | ---: |
| RX 7900 XTX (`gfx1100`) | Single conversation | `ik2-mini-gfx1100.json` | IQ4_NL | FP8 | 393,216 |
| RX 7900 XTX (`gfx1100`) | Coding in one conversation, MTP drafter | `ik2-mini-gfx1100-mtp.json` | IQ4_NL | FP8 | 262,144 |
| RX 7900 XTX (`gfx1100`) | Long coding conversation, MTP drafter | `ik2-mini-gfx1100-mtp-long.json` | IQ4_NL | FP4 global | 524,288 |
| [Radeon AI PRO R9700](HIP-PORT.md#radeon-ai-pro-r9700) (`gfx1201`, experimental) | First hardware check | `ik2-mini-gfx1201.json` | IQ4_NL | FP8 | 32,768 |
| [Radeon AI PRO R9700](RDNA4.md) (`gfx1201`, experimental) | Faster decode with baseline prefill | [`ik2-mini-gfx1201-decode.json`](inkling2-mini/ik2-mini-gfx1201-decode.json) | IQ4_NL | FP8 | 32,768 |
| [Radeon AI PRO R9700](RDNA4.md) (`gfx1201`, experimental) | Fast single stream, WMMA | [`ik2-mini-gfx1201-fast.json`](inkling2-mini/ik2-mini-gfx1201-fast.json) | IQ4_NL | FP8 | 32,768 |
| Strix Halo (`gfx1151`, experimental) | Long context on unified RAM | `strix-halo-gfx1151.json` | IQ4_NL | Paged FP4 | 524,288 |
| RTX 4070 / 12 GB CUDA card, 32 GB system RAM | Single conversation (tiered VRAM / RAM / disk) | `cuda-12gb-tiered.json` | IQ4_NL | FP4 global | 32,768 |
| RTX 4060 Ti / 4070 Ti Super / 5060 Ti / 5070 Ti / 5080 (16 GB CUDA) | Single conversation, all experts resident (coda 4-bit transcode) | `cuda-16gb-resident.json` | IQ4_NL | FP4 global | 32,768 |
| RTX 3090, 4090 or 5090 with 24 GB+ | Long chat on one card | `cuda-24gb-fp4.json` | IQ4_NL | FP4 global | 262,144 |
| A100 or H100 with 80 GB | Long chat with FP8 KV | `cuda-80gb.json` | IQ4_NL | FP8 | 393,216 |
| DGX Spark GB10, 121 GiB | Single user | `dgx-spark-quality.json` | IQ4_NL | FP8 | 262,144 |
| DGX Spark GB10, 121 GiB | Coding with DFlash2 (1–8 streams) | `dgx-spark-dflash2.json` | UD-Q4_K_XL | FP8 | 262,144 total (32,768 per slot) |
| DGX Spark GB10, 121 GiB | 32 concurrent streams | `dgx-spark-batched-nvfp4.json` | UD-Q4_K_XL | FP8 | 131,072 total (4,096 per stream) |
| DGX Spark GB10, 121 GiB | One very long conversation | `dgx-spark-longctx-fp4.json` | IQ4_NL | FP4 global | 1,048,576 |
| Apple Silicon, 24 GB unified memory | Single text conversation | [`metal-apple-silicon.json`](inkling2-mini/metal-apple-silicon.json) | UD-Q3_K_XL | FP16 | 8,192 |

Context budgets are configured reservations. All four Spark presets started on GB10 and answered a short HTTP request. The 1,048,576-position preset was tested for startup and short generation. Strix Halo is a source-build target. Its 524,288-position setting has no device capacity or throughput measurement.

## Measurements

### DGX Spark GB10

These runs used CUDA 13.4.92 on GB10 with stock weights and the combined engine from revisions `9a9e1143` and `77756ac4` (Git tree `5548e452`). The DFlash2 preset loads UD-Q4_K_XL, quantizes the drafter to Q8 at load time, reserves eight slots, uses a 2,048-token chunk and keeps the default adaptive policy. The two preset columns are consecutive timed passes after warmup. Rates use the native serving protocol and exclude HTTP overhead.

| Workload | Active streams | Timing interval | Preset run 1 (tok/s) | Preset run 2 | Historical fixed width 8 |
| --- | ---: | --- | ---: | ---: | ---: |
| Sampled coding, four requests × 256 tokens | 1 | Generation time summed over requests | 47.94 | 50.86 | 55.60 |
| Sampled coding, four prompts twice × 256 tokens | 8 | First admission to final completion | 121.07 | 128.71 | 119.69 |
| Greedy mixed, 16 requests × 96 tokens | 8 | First admission to final completion | 113.84 | 112.94 | 113.63 |
| Same greedy mixed run | 8 | First wave, from all eight streams emitting to first completion | 176.75 | 169.04 | 162.73 |

The four coding inputs had 45, 45, 48 and 50 tokens. The mixed set ranged from 45 to 105 tokens. Sampled coding used temperature 0.7. The single-stream driver set seed 5845. The historical single-slot run used 4,096 positions and a 1,024-token chunk. The historical eight-slot runs used 8,192 total positions and a 256-token chunk. Both disabled adaptation. [Historical DFlash2 measurements](https://github.com/GodGMN/tintero/pull/16)

Without a drafter, the IQ4_NL quality preset measured 45.04 median decode tok/s at 512 input tokens (three uncached requests, 128 timed steps, 262,144 reserved). With UD-Q4_K_XL, the plain 32-slot preset measured 106.22–106.24 whole-run tok/s with distinct prompts and 128.99 with a shared synthetic prompt. Each greedy stream had 256 input and 128 output tokens. The historical 130.3 UD-Q4_K_XL and 119.0 IQ4_NL decode figures used an undocumented decode interval. The IQ4_NL result also used group mode 2, while the preset selects mode 1. [Plain UD-Q4_K_XL measurements](https://github.com/GodGMN/tintero/pull/5) · [IQ4_NL measurements](https://github.com/GodGMN/tintero/pull/8)

Plain native NVFP4 prefill with UD-Q4_K_XL measured 1,998.6–2,011.9 tok/s at 4,096 input tokens and 2,017.1–2,027.4 at 16,384. Each depth used three fresh processes, a synthetic input stream, a 2,048-token chunk, context set to depth plus 1,024, and one output token. The earlier 2,089 tok/s was the high end of the 4K prefill measurements. [Historical prefill measurements](https://github.com/GodGMN/tintero/pull/11)

### RX 7900 XTX and A100

The RX 7900 XTX ran stock IQ4_NL on ROCm 7.2.1 with all experts resident, one greedy stream, one cache slot, no drafter, 393,216 positions and a 1,024-token chunk. Each row gives the median of three uncached requests generating 129 tokens (128 timed decode steps). The 512-token series followed a one-token warmup. The 4K series followed the 512-token series. [Runner, token fixture and individual timings](https://github.com/GodGMN/tintero/pull/19)

| KV | KV allocation | Input tokens | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| FP8 | 6.16 GiB | 512 | 2,585.86 | 115.63 |
| FP8 | 6.16 GiB | 4,096 | 3,459.46 | 111.01 |
| FP4 | 3.46 GiB | 512 | 2,767.57 | 112.87 |
| FP4 | 3.46 GiB | 4,096 | 3,480.03 | 107.47 |

The historical A100-SXM4-80GB run used CUDA 13.0, stock IQ4_NL, one stream and 393,216 FP8 positions. It reported 98.8 decode tok/s and 2,155–2,184 prefill tok/s across 4K–32K inputs. The report gives no per-depth mapping. [Original A100 measurement](https://github.com/GodGMN/tintero/commit/99c2668e)

### RX 7900 XTX with the MTP drafter

This sweep ran stock IQ4_NL and the official `mtp.safetensors` on ROCm 7.2.1 with all experts resident, one stream, FP8 KV, 32,768 positions and a 1,024-token chunk. Each configuration loaded on an idle card three times, in a different shuffled order each round. Every load answered the same five coding prompts at temperature 0 with up to 2,048 output tokens. Three prompts were saved turns from a coding agent with 1,268, 11,971 and 17,314 input tokens. The other two asked for new code and for an edit. Rates are generated tokens over the engine's decode time, so prefill is excluded. The table gives the median of the three rounds. Fixed windows varied by under 1% between rounds and adaptive ones by up to 5.4%.

| Maximum window | Decode (tok/s) | Versus plain | Drafts accepted | Tokens per window |
| --- | ---: | ---: | ---: | ---: |
| Plain (no drafter) | 104.9 | — | — | — |
| 2 | 107.4 | +2% | 98% | 1.98 |
| 3 | 138.1 | +32% | 94% | 2.88 |
| 4 | 164.3 | +57% | 92% | 3.75 |
| 5 | 181.3 | +73% | 88% | 4.49 |
| 6 | 195.7 | +87% | 86% | 5.11 |
| 7 | 199.2 | +90% | 81% | 5.50 |
| 8 | 213.4 | +103% | 81% | 6.32 |

These rows use the adaptive controller. With `IK2_DRAFT_ADAPT=0`, every width was within 3% of its adaptive result. At width 8 the five prompts decoded at 182–248 tok/s, against 98–116 without the drafter. Most drafted answers differed from the plain greedy answers, so this sweep measures speed, not answer quality. Prose was not part of the sweep. An earlier single 257-token story slowed from 116 to 89 tok/s with the drafter, which is why the general preset stays plain.

`ik2-mini-gfx1100-mtp.json` applies width 8 at 262,144 positions with a 65,536-position drafter cache, using 23.8 GB of VRAM after loading. At that reservation it decoded the new-code, 17K-token agent and edit prompts at 205, 207 and 227 tok/s. The drafter does not fit beside the 393,216-position FP8 reservation of the general preset.

`ik2-mini-gfx1100-mtp-long.json` stores global keys and values in FP4 (`IK2_KV=fp4-global`) and reserves 524,288 positions with the same drafter settings. It used 24.3 GB after loading. With FP4 global KV and the drafter, 589,824 positions also loaded and used 24.9 GB. Both 655,360 and 786,432 positions failed at startup for lack of VRAM. The table gives single runs on the 524,288-position configuration, with and without `--draft`.

| Input tokens | Prefill (tok/s) | Decode without drafter (tok/s) | Decode at width 8 (tok/s) |
| ---: | ---: | ---: | ---: |
| 66 | — | 115.6 | 173.9 |
| 17,314 | 3,000–3,077 | 98.0 | 197.1 |
| 300,595 | 1,089–1,096 | 33.2 | 58.5 |

The 300,595-token input held source and documentation from this repository, followed by a request for a Python log parser with tests. Its prefill took about 275 s in each mode. FP4 global KV changes outputs more than FP8, and its effect on coding quality was not measured.

### RTX 4070 12 GB (Windows 10, CUDA 13.1)

Measured on a desktop Windows 10 machine with an RTX 4070 12 GB (`sm_89`, ~10.8 GiB free VRAM with desktop apps open), 32 GB system RAM (~16.6 GiB available), and the 17.6 GB `IQ4_NL` GGUF stored on a 7200 RPM SATA HDD (`~100–150 MB/s`). All runs used `IK2_KV=fp4-global`, `--max-context 32768`, `--chunk 1024`, a 97-token coding prompt (plus an 80-token history prompt for the topic-shift check), and greedy decoding for 64 tokens (63 timed decode steps). Every mode produced bit-identical 64/64 greedy token IDs.

| Mode | VRAM / RAM expert budget | Prefill (tok/s) | Decode (tok/s) | Decode tier breakdown |
| --- | --- | ---: | ---: | --- |
| `IK2_GPU_SERVED=1` (profile-warmed) | 45 hot/layer + reserves / 14.7 GiB pinned (`--ram-gb 16`) | 28.5–33.5 | 25.32–29.22 | 85.2% VRAM hits, 14.8% mapped RAM |
| 3-tier auto-sized (cold) | 6.5 GiB VRAM (1,356 slots) / 11.8 GiB RAM (2,472 slots) | 4.0 | 2.62 | 88.4% VRAM, 10.0% RAM, 1.6% disk (HDD) |
| 3-tier auto-sized (warmed + surplus RAM backing) | 6.5 GiB VRAM + 11.7 GiB RAM (disjoint + surplus backups) | 62.3 | 3.94 | 89.6% VRAM, 9.4% RAM, 1.0% disk (HDD) |
| 3-tier constrained RAM (`--ram-gb 4`, warmed) | 6.5 GiB VRAM / 4.0 GiB RAM (835 slots) + Direct-I/O disk | 1.8 | 0.56 | 89.6% VRAM, 2.4% RAM, 8.1% disk (HDD) |
| 3-tier topic shift (`--ram-gb 6`, coding profile -> history prompt) | 6.5 GiB VRAM / 6.0 GiB RAM (1,253 slots) + Direct-I/O disk | 1.9 | 0.81 | 89.4% VRAM, 5.1% RAM, 5.5% disk (HDD) |

Because disk reads on that test system came from a spinning HDD, disk misses dominated wall time whenever host RAM was capped below the 14.7 GiB expert footprint. Storing the GGUF on an NVMe SSD removes that disk-tier bottleneck, and when ~15+ GiB of host RAM is available `IK2_GPU_SERVED=1` keeps all cold experts in pinned RAM and reaches 25–29 tok/s decode on the 12 GB card. Live HTTP serving via `serve/server.py` with `cuda-12gb-tiered.json` was also verified end-to-end on Windows 10.

The 28.5–33.5 tok/s prefill in that table is for a 97-token prompt, where fixed per-prompt work dominates. On the same PC on 2026-12-03, with about 8.9 GiB of VRAM free (the desktop held 3 GiB), `--ram-gb 16`, the frozen expert profile and 128 greedy tokens, the current `IK2_GPU_SERVED=1` code compared with v0.3.0 as follows. Each pair at the same chunk size produced the same output tokens.

| Workload | v0.3.0, 512-token chunks | v0.3.0, 2,048-token chunks | Current, 2,048-token chunks |
| --- | ---: | ---: | ---: |
| Decode after a 97-token chat prompt | 15.7 tok/s, 41.7% VRAM hits | 18.1 tok/s, 44.6% | 28.8 tok/s, 72.3% |
| 4K prompt | 276 tok/s | 575 tok/s | 560 tok/s |
| 16K prompt | 311 tok/s, 702 GiB copied | 796 tok/s, 194 GiB copied | 874 tok/s, 152 GiB copied |
| Decode after the 16K prompt | 18.7 tok/s | 17.7 tok/s | 28.3 tok/s |

With 512-token chunks, the current code decodes the chat prompt at 29.9 tok/s, because the smaller work buffers leave 4.6 GiB of VRAM for experts instead of 4.0 GiB.

Decode speed follows the VRAM left for experts, which changes with what the desktop is using. In later runs on the same PC, only 3.0–3.1 GiB was left and the current code decoded at 20–21 tok/s.

### Tesla T4 15 GB (Linux, CUDA 13.0)

Measured on a Linux host with a Tesla T4 15 GB (`sm_75`, driver 580.82.07), 50 GiB system RAM, and stock `IQ4_NL` using the `cuda-12gb-tiered.json` settings (`IK2_KV=fp4-global`, `IK2_GPU_SERVED=1`, `IK2_HOST=pinned`, `IK2_BATCH_PREFILL=1`, `--ctx 32768`, `--chunk 2048`), which placed 1,809 hot expert slots plus 384 visit reserves in VRAM. Each row is the median of three runs generating 129 tokens (128 timed decode steps).

| Input tokens | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 512 | 305.85 | 32.75 |
| 4,096 | 620.32 | 29.73 |

Greedy parity matched 64/64 exact token IDs comparing Turing MMA on vs off (`IK2_ATTN_MMA=0 IK2_EXPERT_MMA=0`), and matched 64/64 exact token IDs with `IK2_KV=fp8 IK2_FLASH=1`, confirming the cuBLAS prefill override. Live HTTP serving via `serve/server.py` with `cuda-12gb-tiered.json` used 14,023 / 15,360 MiB VRAM.

### RTX 3090 24 GB (Linux, CUDA 13.2)

Measured on a Linux host with an RTX 3090 24 GB FE (`sm_86`, driver 595.99.02, 240 W power limit), Ryzen 9 5950X and 121 GiB system RAM, on Tintero v0.3.0 using the `cuda-24gb-fp4.json` settings (`IK2_KV=fp4-global`, `IK2_FAST_LOAD=1`, `IK2_BATCH_PREFILL=1`, `--ctx 262144`, `--chunk 1024`), which keeps every expert resident in VRAM. Each row is the median of three runs generating 129 tokens (128 timed decode steps).

| Input tokens | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 512 | 1,021.96 | 100.16 |
| 4,096 | 1,608.80 | 96.97 |
| 131,072 | 1,317.07 | 66.08 |
| 254,000 | 1,046.30 | 49.69 |

The same card with the `cuda-24gb-fp4.json` settings plus DFlash2 (`--draft` on `incoai/Inkling-2-Mini-DFlash2`, `IK2_DFLASH2_QUANT=q8`, `IK2_DFLASH2_SAMPLE=prob`, `IK2_BATCH=1`) and `UD-Q4_K_XL` weights:

| Input tokens | Prefill (tok/s) | Decode (tok/s) |
| ---: | ---: | ---: |
| 512 | 1,343.83 | 185.78 |
| 4,096 | 1,964.51 | 224.56 |
| 131,072 | 1,505.52 | 170.67 |
| 254,000 | 1,151.11 | 133.47 |

The drafter gain is smaller on real text than in this table, because the benchmark cycles eight token IDs and the draft is almost always right. A 254,103-token chat prompt on the same card measured 966 tok/s prefill and 90.4–95.6 tok/s decode with DFlash2, and 810 tok/s prefill with 51.2 tok/s decode without it.

Peak VRAM was 20,950 MiB, sampled at 1 Hz. The 240 W limit held (237.7 W mean), the core stayed at or below 73 C and the fan at or below 56 %. The `--chunk 128` of the [speed benchmark](BENCHMARK.md) example cuts prefill by 2.0–3.7x on this card (2.4–3.7x with IQ4_NL, 2.0–3.0x with DFlash2), worst at 4,096 tokens, and leaves decode unchanged. The [speed report](https://github.com/GodGMN/tintero/issues/147) has the per-repeat tables and the two commands.

## Run a preset

Put the matching GGUF in `models/` and export its tokenizer from the package root.

```sh
python3 tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-IQ4_NL.gguf \
  --out ik2 --chat-template tools/ik2/chat_template.jinja
```

The single-user DGX Spark preset and both RX 7900 XTX coding presets use adaptive MTP. Download the drafter beside the GGUF before starting any of them.

```sh
hf download thinkingmachines/Inkling-2-Mini mtp.safetensors --local-dir models
```

On CUDA, the default single-stream verification window has room for the current token and up to four guesses (`IK2_DRAFT_WIDTH=5`); single-stream HIP defaults to eight (`IK2_DRAFT_WIDTH=8`, also set explicitly in the RX 7900 XTX coding presets), and batched DFlash2 defaults to seven. Set `IK2_DRAFT_WIDTH` (`2–16` with DFlash2, `2–8` with DSpark/MTP) to change the maximum window. For plain decoding, use a copy of the preset with `--draft` and its filename removed from `args`.

For CUDA containers, mount both directories under `/opt/tintero`.

```sh
docker run --rm --gpus all -p 127.0.0.1:8085:8080 \
  -v "$PWD/models:/opt/tintero/models:ro" -v "$PWD/ik2:/opt/tintero/ik2:ro" \
  -e TINTERO_CONFIG=docs/inkling2-mini/dgx-spark-quality.json \
  ghcr.io/godgmn/tintero:v0.4.1-cuda
```

The HIP image uses `v0.4.1-hip-gfx1100` and defaults to the RX 7900 XTX preset. Pass `--device=/dev/kfd --device=/dev/dri` for ROCm. Set `TINTERO_MODEL` to override the GGUF path inside the container. Explicit `IK2_*` environment settings override preset values. Inside the container, the server listens on `TINTERO_HOST` (default `0.0.0.0`) and `TINTERO_PORT` (default `8080`). The example publishes it on the host at `127.0.0.1:8085`.

For a release tarball, extract it into an empty directory on Ubuntu 24.04 with the matching CUDA 13.1 or ROCm 7.2 runtime libraries. From that directory, activate a Python virtual environment, run `pip install -r requirements.txt`, export the tokenizer, and start the server.

```sh
TINTERO_CONFIG=docs/inkling2-mini/cuda-24gb-fp4.json TINTERO_HOST=127.0.0.1 TINTERO_PORT=8085 ./entrypoint.sh
```

## Source-only presets

Run these examples from a checkout containing the preset, with the Python environment and build tools listed in the [build instructions](INKLING-SETUP.md#build-from-source).

### DGX Spark DFlash2

Build the CUDA executable for GB10. Download the stock UD-Q4_K_XL target and the DFlash2 checkpoint into the paths configured by the preset.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=121-real
cmake --build build --target tintero -j4
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q4_K_XL.gguf --local-dir models
hf download incoai/Inkling-2-Mini-DFlash2 model.safetensors --local-dir models/dflash2
python3 tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q4_K_XL.gguf --out ik2 --chat-template tools/ik2/chat_template.jinja
python3 serve/server.py --engine tintero --config docs/inkling2-mini/dgx-spark-dflash2.json --host 127.0.0.1 --port 8085
```

### 12 GB CUDA cards

`docs/inkling2-mini/cuda-12gb-tiered.json` enables `IK2_KV=fp4-global` and `IK2_GPU_SERVED=1` with a 32,768-token context. On hosts with enough free RAM for the 14.7 GiB expert footprint (e.g. 32 GB RAM), cold experts stay pinned in host memory and hot VRAM slots warm from the saved expert profile. On tighter-RAM hosts (or when `--ram-gb N` / `IK2_RAM_GB=N` is set), the engine automatically falls back to the 3-tier VRAM / pinned RAM / Direct-I/O disk store. On AMD HIP (RDNA 3 / 3.5 / 4), `IK2_GPU_SERVED=1` and the 3-tier store are wired experimentally (with `IK2_SERVED_OVERLAP=0` by default for single-stream `hipGraph` capture), though 12–16 GB Radeon hardware has not been benchmarked yet; copy the preset with `"backend": "hip"` and your HIP binary path to test it.

Setting `IK2_TRANSCODE_CODA=auto` on top of this preset transcodes L20–23 from `Q8_0` to 4-bit on load, shrinking pinned host RAM from 14.71 GiB to 12.81 GiB, halving PCIe miss traffic on L20–23 (8.07 to 4.27 MiB per miss), and shrinking the shared miss arena to uniform 4.27 MiB slots.

### 16 GB CUDA cards

`docs/inkling2-mini/cuda-16gb-resident.json` sets `IK2_TRANSCODE_CODA=auto`, `IK2_KV=fp4-global`, `--max-context 32768`, and `--chunk 512`. Transcoding the four `Q8_0` coda layers (L20–23) on the GPU at load saves 1.90 GiB (14.71 to 12.81 GiB), fitting all 3,072 experts resident in 16 GB VRAM (RTX 4060 Ti 16 GB, 4070 Ti Super, 5060 Ti 16 GB, 5070 Ti, 5080) with the CUDA-graph resident decoder. It works with both `Inkling-2-Mini-IQ4_NL.gguf` (transcodes L20–23 to `IQ4_NL`) and `Inkling-2-Mini-UD-Q4_K_XL.gguf` (transcodes L20–23 to `NVFP4`). On 24 GB+ GPUs, `IK2_TRANSCODE_CODA=auto` leaves `Q8_0` untouched.

All CUDA presets set `IK2_GATE_TILE=64`, `IK2_GATE_BF16=1` and `IK2_Q8_UNROLL=1` (matching `ik2-mini*.json`). On 12 GB cards with very little free VRAM, setting `IK2_GATE_BF16=0` frees the 54 MiB BF16 loop-gate copy (~12 hot IQ4_NL expert slots) at the cost of reading F32 loop-gate weights during decode.

The preset was measured on [Windows 10 on an RTX 4070](#rtx-4070-12-gb-windows-10-cuda-131) and on [Linux on a Tesla T4 15 GB](#tesla-t4-15-gb-linux-cuda-130). It is also in the CUDA image and runs from a Linux source build (`TINTERO_CONFIG=docs/inkling2-mini/cuda-12gb-tiered.json`).

```powershell
# Windows (Developer PowerShell for VS)
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero -j4
python serve\server.py --engine tintero --config docs\inkling2-mini\cuda-12gb-tiered.json --host 127.0.0.1 --port 8085
```

### Strix Halo (experimental)

Build for gfx1151 on Linux with ROCm and use the IQ4_NL model.

```sh
cmake -S . -B build-ik2 -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_HIP=ON -DCMAKE_PREFIX_PATH=/opt/rocm -DCMAKE_HIP_COMPILER=/opt/rocm/llvm/bin/clang++ -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151
cmake --build build-ik2 --target tintero -j4
hf download ggml-org/Inkling-2-Mini-GGUF Inkling-2-Mini-IQ4_NL.gguf --local-dir models
python3 tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-IQ4_NL.gguf --out ik2 --chat-template tools/ik2/chat_template.jinja
python3 serve/server.py --engine tintero --config docs/inkling2-mini/strix-halo-gfx1151.json --host 127.0.0.1 --port 8085
```
