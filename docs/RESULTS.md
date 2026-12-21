# Generation speed

Each row measures how fast Tintero generated tokens for one request at a time. This excludes loading the model and reading the prompt. The prompts, model files and decoding settings vary across runs. Follow the links for the exact tests before comparing hardware.

## Qwen4-35B-A3B

| GPU | Test | Tokens/s | Measurement |
| --- | --- | ---: | --- |
| RTX 4070 12 GB | Code · IQ3_XXS | 190.55 | [12 GB, four completions and two chats, MTP5, including reasoning tokens](qwen4/README.md#ista-gsq-rco-iq3_xxs-on-cuda) |
| A100 40 GB | Code · Q4_K_M | 183 | [40 GB, resident weights, MTP, second round](qwen4/README.md#24-gb-cards-with-16-gb-of-ram) |
| L4 24 GB | Code · IQ3_XXS | 122.45 | [8,848 MiB free, coding preset, MTP5](qwen4/README.md#ista-gsq-rco-iq3_xxs-on-cuda) |
| RX 7900 XT 20 GB | 8K prompt · IQ3_XXS | 103.0 | [20 GB, experimental HIP, 32 greedy tokens, MTP off](qwen4/HIP.md#rx-7900-xt-verification) |
| DGX Spark GB10 | Code · Q4_K_M | 102 | [GB10, four short coding prompts, DFlash2 with four draft tokens](qwen4/README.md#dgx-spark-presets) |
| RTX 2060 Super 8 GB | 8K prompt · IQ3_XXS | 42.2 | [Single GPU, Linux, cold decode, one run](#community-benchmarks) |

## Inkling-2-Mini

| GPU | Test | Tokens/s | Measurement |
| --- | --- | ---: | --- |
| RX 7900 XTX 24 GB | 4K prompt · IQ4_NL | 111.01 | [FP8, median of three runs](PRESETS.md#rx-7900-xtx-and-a100) |
| RTX 3090 24 GB | 4K prompt · IQ4_NL | 96.97 | [24 GB, Linux, FP4 global cache](PRESETS.md#rtx-3090-24-gb-linux-cuda-132) |
| DGX Spark GB10 | 512 tokens · IQ4_NL | 45.04 | [GB10, quality preset, median of three runs](PRESETS.md#dgx-spark-gb10) |
| Tesla T4 15 GB | 4K prompt · IQ4_NL | 29.73 | [15 GB, Linux, tiered preset](PRESETS.md#tesla-t4-15-gb-linux-cuda-130) |
| RTX 4070 12 GB | Chat · IQ4_NL | 28.8 | [12 GB, Windows 10, 97-token prompt](PRESETS.md#rtx-4070-12-gb-windows-10-cuda-131) |
| RTX 2060 Super 8 GB | 8K prompt · IQ4_NL | 13.6 | [Single GPU, Linux, tiered preset, cold decode, one run](#community-benchmarks) |

---

## Community benchmarks

Prefill measures how fast the engine reads the prompt. Decode measures how fast it generates the reply. Both rates are in tokens/s. Prompt and context give the input length and configured capacity in tokens. A dash means the report omitted that value. Follow each contributor's link for commands and results at other prompt lengths.

| GPU | Model and quant | Prompt / context | Prefill | Decode | Tintero | Report |
| --- | --- | ---: | ---: | ---: | --- | --- |
| RTX 2060 Super 8 GB | Qwen4-35B-A3B IQ3_XXS | 8,192 / 131,072 | 1,198.0 | 42.2 | `fe98995` | [sneemgp #233](https://github.com/GodGMN/tintero/issues/233) |
| RTX 2060 Super 8 GB | Qwen4-35B-A3B UD-Q4_K_M | 8,192 / 32,768 | 674.8 | 16.7 | `fe98995` | [sneemgp #233](https://github.com/GodGMN/tintero/issues/233) |
| RTX 2060 Super 8 GB | Inkling-2-Mini IQ4_NL | 8,192 / — | 487.5 | 13.6 | `fe98995` | [sneemgp #233](https://github.com/GodGMN/tintero/issues/233) |
| RTX 2060 Super 8 GB | Inkling-2-Mini IQ4_NL | 8,192 / 32,768 | 536.0 | 11.5 | v0.4.1 | [sneemgp #218](https://github.com/GodGMN/tintero/issues/218) |
| RTX 3080 Ti 12 GB | Qwen4-35B-A3B IQ3_XXS | 112,639 / — | 2,061 → 3,181 | — | v0.4.1 | [joanproductivo #174](https://github.com/GodGMN/tintero/issues/174) |
| RTX 3090 24 GB | Inkling-2-Mini IQ4_NL | 4,096 / 262,144 | 1,608.80 | 96.97 | v0.3.0 | [Gvetri #147](https://github.com/GodGMN/tintero/issues/147) |

- **RTX 2060 Super.** Each row shows one cold `tintero doctor` run with 128 generated tokens. In #233 the native engine used one GPU in a two-card system. The earlier Qwen4 test in #218 used llama.cpp on both cards. In #233, native IQ3_XXS completed the 32K test. UD-Q4_K_M with Q8 KV completed 16K and ran out of VRAM at 32K.
- **RTX 3080 Ti.** The arrow shows mean cold prefill over two runs each with 8,192 and 16,384-token windows on PCIe 3.0 x16. The author reported similar decode speeds without giving a rate. See the [Qwen4 window settings](qwen4/README.md#prefill-window-size).
- **RTX 3090.** The rates are medians of three runs with a 1,024-token chunk and a repeating sequence of eight token IDs. The [full results](PRESETS.md#rtx-3090-24-gb-linux-cuda-132) include DFlash2 and a real chat prompt.

[Share a speed report](https://github.com/GodGMN/tintero/issues/new?template=speed_report.yml) or [browse all reports, including closed issues](https://github.com/GodGMN/tintero/issues?q=is%3Aissue%20label%3Aspeed-report).

[Measure your setup](DOCTOR.md) · [Update the chart](../scripts/readme/README.md)
