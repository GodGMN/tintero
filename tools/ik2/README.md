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
