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

## Inkling-2-Mini

| GPU | Test | Tokens/s | Measurement |
| --- | --- | ---: | --- |
| RX 7900 XTX 24 GB | 4K prompt · IQ4_NL | 111.01 | [FP8, median of three runs](PRESETS.md#rx-7900-xtx-and-a100) |
| RTX 3090 24 GB | 4K prompt · IQ4_NL | 96.97 | [24 GB, Linux, FP4 global cache](PRESETS.md#rtx-3090-24-gb-linux-cuda-132) |
| DGX Spark GB10 | 512 tokens · IQ4_NL | 45.04 | [GB10, quality preset, median of three runs](PRESETS.md#dgx-spark-gb10) |
| Tesla T4 15 GB | 4K prompt · IQ4_NL | 29.73 | [15 GB, Linux, tiered preset](PRESETS.md#tesla-t4-15-gb-linux-cuda-130) |
| RTX 4070 12 GB | Chat · IQ4_NL | 28.8 | [12 GB, Windows 10, 97-token prompt](PRESETS.md#rtx-4070-12-gb-windows-10-cuda-131) |

---

[Measure your setup](DOCTOR.md) · [Update the chart](../scripts/readme/README.md)
