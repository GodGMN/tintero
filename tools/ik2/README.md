# Inkling 2's chat template

`chat_template.jinja` is copied unchanged from thinkingmachines' release of
[Inkling-2-Small](https://huggingface.co/thinkingmachines/Inkling-2-Small) (sha256
`e9cfd8e75d1272633c2e72b3cc76e99567e2bc8912b960483aed483ad35d54c7`). The GGUFs carry the llama.cpp conversion's own
template, which differs; a tokenizer folder for `tintero` takes this one:

    python tools/strata_tokenizer.py --gguf <first shard> --out <folder> --chat-template tools/ik2/chat_template.jinja

Copyright (c) Thinking Machines Lab. Licensed under the Apache License, Version 2.0 (the model's license; see its
page). `serve/test_inkling2_frontend.py` checks that the server renders it as the model's own tokenizer does and reads
its answers.

## Expert cache replay

Set `IK2_EXPERT_CACHE_TRACE` to an output path for a CLI run with single-GPU S3-FIFO expert offload and scalar
decode. For synthetic captures, set `IK2_WARM=` and `IK2_POP_OUT=` to keep workload profiles out of the run.
The trace contains the cache state at the prefill-to-decode
handoff, expert pick counts from the last 32 newly processed prefill tokens, and pick counts per layer visit
for the first 8 and next 24 decode steps. It omits windows with fewer than two steps. The file contains no
token IDs, text, router weights, logits, or per-token route sequences.

Build and run the simulator with a host C++ compiler. The second argument is the H2D budget in MiB.

```sh
c++ -std=c++20 -O2 -Isrc/ik2 tools/ik2/expert_cache_sim.cpp -o /tmp/expert_cache_sim
/tmp/expert_cache_sim /path/to/offload.trace 64
```

Both variants start from the captured S3-FIFO state. The simulator reconstructs the same decode visits for
both variants from the counts. It reports hits, misses, bytes copied, and the VRAM slot bytes evicted. The
preload variant's total includes its handoff transfers and evictions. The reconstructed order can differ from
the engine's order, so replay estimates cache traffic. Measure latency and numerical parity on the engine.

`IK2_EXPERT_WARMUP_MIB` enables the preload in the engine's single-GPU offload path, including the host RAM and disk
expert store. It reuses the allocated VRAM slots and applies to CLI generation and requests handled one at a time
by the server. The engine reports preload wall time separately from the first scalar decode step and the
following steps it samples. The preload wall time includes waiting for the prefill streams and any host
or disk fetches. Warmup starts only when a request enters decode after processing new prefill tokens.

### RTX 4070 results

The experiment used Inkling-2-Mini IQ4_NL on a 12 GB RTX 4070 with CUDA 13.5.37 (`sm_89`). The engine used
5 GiB of expert cache in VRAM, 6 GiB in RAM, and direct I/O for disk misses. The preload limit was 64 MiB.

Each variant ran in three fresh processes with the order rotated across rounds. A single representative text
used 244 prefill tokens and generated 34 tokens. Timing used the arrival of flushed CLI tokens. The first
decode measurement includes the preload, and the sustained measurement averages decode steps 2 through 32.

| Variant | First decode, ms (median, range) | Following 31 steps, ms/step (median, range) |
| --- | ---: | ---: |
| Default | 64.1 (63.5–64.7) | 106.7 (106.0–107.7) |
| Trace only | 63.2 (62.4–64.2) | 107.2 (106.5–109.6) |
| Trace and preload | 68.5 (68.1–68.6) | 106.4 (106.4–107.1) |

The preload made 13 H2D copies, moving 66,189,312 bytes and evicting the same number of VRAM slot bytes.
It took a median of 10.1 ms. With preload timed separately, the first decode step took 58.3 ms with preload
and 63.2 ms with trace only. Across 32 decode steps, the preload raised VRAM hits from
10,285 to 10,306 and reduced both H2D traffic and evicted slot bytes by 34.2 MiB, including the preload itself.
The handoff still added 4.4 ms to first decode compared with the default. Sustained latency ranges overlapped.

All nine timed runs generated the same token IDs. Separate logit checks on synthetic input and the
representative text found a maximum absolute difference of zero over 33 steps. On the synthetic input, the
simulator matched the engine's 14 preload copies, 62,705,664 copied bytes, and 62,705,664 evicted slot bytes.
It also matched the preload plan in each representative run. The five host simulator tests passed.

The latency result applies to this model, text, and cache budget.
