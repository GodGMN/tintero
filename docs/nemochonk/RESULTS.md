# NemoChonk Nano CUDA validation

19 December 2026. A single Colab NVIDIA L4 (SM 8.9, 23,034 MiB) with 12 Xeon CPU threads and 54,229 MiB of RAM ran both engines sequentially. A separate process held GPU allocations to leave 10,600 MiB free and touched anonymous RAM to leave approximately 32 GiB available before model load. This approximates a desktop memory budget. The L4, virtual CPU, PCIe link, storage and Linux page cache differ from a desktop RTX 4070 and local NVMe.

## DMix

The second round of the four requests took **23.84 s in Tintero and 39.58 s in llama.cpp**. The first round was more sensitive to model loading and disk reads. The table shows both rounds. Each round evaluated 988 input tokens.

| Engine | Round | Prompt tokens/s | Decode tokens/s | Decode steps | Wall time (s) | Peak GPU allocation (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tintero | 1 | 97.48 | 23.72 | 342 | 24.55 | 10,184 |
| llama.cpp | 1 | 41.70 | 10.22 | 347 | 57.65 | 9,926 |
| Tintero | 2 | 98.61 | 24.74 | 342 | 23.84 | 10,184 |
| llama.cpp | 2 | 79.61 | 12.78 | 347 | 39.58 | 9,926 |

The GPU cache held 110 pairs per routed layer (5,373 MiB) and answered 80.5% of decode lookups in the second round. The long prompt took 6.71 s to evaluate in Tintero and 7.86 s in llama.cpp. Both engines returned 703 for the multiplication and 595 for the record lookup. Both hit the 192-token cap inside the Python function. A separate Tintero API check with a 512-token cap finished it in 197 tokens.

A shorter pilot ran llama.cpp first, then Tintero with 128-token chunks. Limiting answers to 96 tokens gave 12.78 and 24.42 decode tokens/s respectively, and 32.30 and 21.74 s wall time. Changing the Tintero chunk to 512 increased long-prompt throughput from 103.46 to 127.41 tokens/s in the pilot. The larger chunk left five fewer resident experts per layer.

## IQ2_XXS

The 512-token preset used 104 GPU expert pairs per routed layer (4,548 MiB). Its decode hit rate in the second round was 78.7%. Both engines generated 395 tokens in each round, counting the four first tokens.

| Engine | Round | Prompt tokens/s | Decode tokens/s | Wall time (s) | Peak GPU allocation (MiB) | Physical reads (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tintero | 1 | 106.01 | 23.35 | 26.07 | 10,218 | 0.00 |
| llama.cpp | 1 | 31.62 | 8.66 | 76.39 | 9,788 | 6.88 |
| Tintero | 2 | 108.99 | 23.90 | 25.42 | 10,218 | 0.00 |
| llama.cpp | 2 | 87.80 | 12.38 | 42.85 | 9,788 | 0.23 |

The pilot and the main comparison used opposite engine orders. File pages remaining in RAM changed the cost of the first round, particularly for llama.cpp. Physical reads are per-process Linux counters summed over requests, excluding model load.

In the 96-token pilot the two engines each completed 247 decode steps. Tintero reached 23.89 decode tokens/s and 92.29 prompt tokens/s in 21.05 s overall. The reference reached 12.75 and 88.03 tokens/s in 30.61 s. The individual 870-token prompt was faster on the reference (122.34 vs 114.56 prompt tokens/s with 128-token Tintero chunks).

### IQ2_XXS with less available memory

To approximate a busy desktop, the reservation left 8,848 MiB of free VRAM and about 22 GiB of available RAM. llama.cpp ran first. Both engines evaluated the same 988 input tokens and generated 187 tokens per round. Each answer was limited to 64 tokens, cutting off the JSON and coding answers. Compare times within this table only. The reservation simulates memory pressure without competing CPU or GPU workloads.

| Engine | Round | Prompt tokens/s | Decode tokens/s | Wall time (s) | Peak GPU allocation (MiB) | Physical reads (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tintero | 1 | 51.53 | 12.89 | 33.37 | 8,454 | 3.057 |
| llama.cpp | 1 | 22.41 | 6.85 | 70.79 | 8,204 | 9.917 |
| Tintero | 2 | 95.59 | 19.04 | 19.95 | 8,454 | 0.025 |
| llama.cpp | 2 | 61.30 | 9.99 | 34.45 | 8,204 | 1.553 |

Tintero kept 62 expert pairs per routed layer in 2,712 MiB. Its second-round decode hit rate was 67.3%. Repeating these short prompts kept most active pages in RAM. New topics and pressure from other applications can trigger more disk reads. The first round gives a better sense of that cost.

## API behavior

Both presets returned the expected arithmetic and JSON answers, produced a forced call with a Paris city argument, and used a simulated 23 °C result in the next message. Responses, Anthropic Messages and SSE checks passed. With a 512-token answer cap, IQ2_XXS generated 320 tokens for the Python example and DMix generated 197. Both returned a complete function. These totals include hidden reasoning. The smoke check inspects the text without executing generated code.

## Correctness

The reference helper used llama.cpp b13468, CPU expert projections and CUDA dense layers. The native replay helper used the default 128-token prefill chunks. The speed tests used the 512-token presets. Each row compared all 262,144 logits after exactly the same prefix and forced continuation. Top five counts how often the native winner was among the five highest reference scores. Probabilities are computed in FP64 for the KL calculation. Routing and quantized arithmetic can produce different greedy continuations.

| Weights and check | Same winner | In reference top five | Mean KL (nats) | Max KL (nats) |
| --- | ---: | ---: | ---: | ---: |
| DMix, short replay | 63/65 | 65/65 | 0.000693 | 0.008659 |
| DMix, extended replay | 172/175 | 175/175 | 0.001286 | 0.078821 |
| IQ2_XXS, short replay | 62/65 | 65/65 | 0.001417 | 0.008832 |

The extended replay used up to 64 continuation tokens for arithmetic, JSON and Python and six after a 2,542-token prompt. All seven rows in the latter case agreed on the top token after the sparse indexer became active. The replays overlap. These spot checks cover numerical agreement on the tested inputs. Broader model quality remains unmeasured.

The native L4 tests covered Q8_0, Q6_K, Q2_K, IQ2_XXS, IQ2_XS and IQ3_XXS projections against ggml-derived fixtures, recurrent state across a batch boundary against a double-precision CPU calculation, routing ties and sparse attention masks. Each tokenizer matched llama.cpp on 1,025 inputs. The protocol checks included STOP, invalid requests, seed repeatability, penalties, logit bias, thinking budgets and exact prefix reuse.

## Timing method

Use [the benchmark commands](README.md#reproducing-comparisons) with two rounds for each model. The full comparison ran Tintero first. Both engines used one sequence, a 4,096-token context and greedy sampling. The reference was llama-server b13468 (87a9305f0), CUDA 12.8, eight CPU threads, automatic placement with a 512 MiB fit target, a 512-token batch and 256-token microbatch. Tintero used CUDA 13.0 and 512-token prefill chunks. Each engine evaluated the same token IDs. Prompt reuse was disabled on the reference and checked to be zero on Tintero.

Exclude the initial 12-token warm-up. Divide total input tokens by total prompt time and total output tokens after the first token of each request by total generation time. Both use engine clocks. The wall time adds elapsed client time from submitting each prompt through receiving its final response, including local HTTP for llama-server and the process pipe for Tintero. It excludes process startup, model load and tokenization. GPU peaks use samples of free VRAM roughly every 50 ms. A generation result includes reasoning tokens. The arithmetic, JSON, coding and lookup caps were 128, 160, 192 and 128 tokens. See [the prompts](../../tools/nemochonk/bench.py).
