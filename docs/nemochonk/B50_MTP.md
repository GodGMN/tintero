# NemoChonk MTP on Intel Arc Pro B50

This experimental Linux path runs the DMix-Q2_K target on a Radeon AI PRO R9700 (gfx1201) and the separate [Unsloth Q8_0 MTP head](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/tree/230bd63684ec5070de38c6feecec8ce2767de429) on an Intel Arc Pro B50. Keep `NEMO_MTP_B50` unset for ordinary HIP decode. The target GGUF alone does not include this head.

## Build and launch

Follow the [HIP build](README.md#radeon-ai-pro-r9700-hip) first. Use a separate build directory for oneAPI. Keep the two executables together. The HIP engine resolves the worker relative to its own executable. Select the R9700 with `ROCR_VISIBLE_DEVICES` and set `GGUF` to the DMix-Q2_K file. Run on an idle pair of GPUs.

Download the [head file](https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf) into `models/`. Its size is 3,530,492,736 bytes.

```bash
cmake --build build-hip --target tintero nemochonk_mtp_check
source /opt/intel/oneapi/setvars.sh
cmake -S . -B build-b50 -G Ninja -DCMAKE_CXX_COMPILER=icpx \
  -DTINTERO_ENABLE_SYCL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-b50 --target nemo-mtp-b50
cp build-b50/nemo-mtp-b50 build-hip/
export ONEAPI_DEVICE_SELECTOR=level_zero:gpu SYCL_CACHE_PERSISTENT=1
sycl-ls
head="$PWD/models/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
printf '%s  %s\n' 634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce "$head" | sha256sum -c -
NEMO_MTP_B50="$head" NEMO_MTP_STEPS=2 python3 -m serve.server --engine tintero \
  --config docs/nemochonk/dmix-hip.json --model "$GGUF" --host 127.0.0.1 --port 8085
```

Set `NEMO_MTP_STEPS` to `1` (default), `2` or `3`. Both context and chunk size must exceed the selected depth. Rebuild both binaries for chaining. An older worker only supports one proposal. With the head disabled, the depth setting has no effect.

The head has Q8_0 projections and MXFP4 routed experts. The worker expands the expert weights once into FP16 and keeps the entire head resident. A 4,096-position run reported 7.81 GiB resident in the B50 driver's process counters. Each step adds a 30.19 MiB recurrent checkpoint and a 1 MiB logits row on the R9700, before driver and graph overhead. The [325 Ki capacity measurement](R9700_PROFILE.md#long-context-memory-and-verification) applies to plain HIP. Test available memory again before increasing context with MTP.

## Verification

The [worker](../../src/nemochonk/mtp_b50.cpp) receives the current token and previous normalized target state at each position. The initial state is zero. Only the key, value and index cache need updating during prompt ingestion. The worker overlaps these updates with later HIP chunks. For prefixes longer than 2,048 positions, it scores index keys on the B50 and selects the top positions on the host. A private Unix socket carries the inputs and the complete list of proposals.

### Chaining and rollback

The B50 runs the same trained head recursively. Each step after the first uses the previous predicted token and normalized head output on the device. Only the R9700 samples tokens. Its verification window contains the last emitted token followed by up to three drafts. Each row is sampled in order using the same RNG, penalties, logit biases and reasoning budget as ordinary decode. With unbiased greedy sampling, the GPU computes the winning IDs directly, avoiding a 1 MiB host transfer per vocabulary row.

The first disagreement ends verification. The R9700 restores the convolution and GDP checkpoint just after the accepted prefix and emits the target correction. If all drafts agree, the last target row supplies the next token. The next update overwrites speculative B50 cache entries with target states. The prompt checkpoint stays independent. The engine clips draft depth near the output limit. A stop token ends the request even in the middle of a window.

### HIP Graphs

Resident gfx1201 targets cache separate graphs by window width and visible position range (32–256, 257–2,048 and 2,049–4,096). Each replay receives the actual positions alongside the embeddings. Verification graphs cover the transformer, checkpoints, vocabulary projection and greedy selection. Short final windows, windows crossing into sparse attention, and positions outside the graph ranges use direct launches. Convolution runs one sample at a time to preserve FP32 rounding. Set `NEMO_HIP_GRAPHS=0` to disable capture and replay.

The native handshake reports `gpus=2` and the requested depth in `mtp`. The two fields after the stop reason in `DONE` count accepted and proposed tokens. Proposed tokens include any discarded suffix. Any worker startup or protocol failure raises an error. Remove `NEMO_MTP_B50` and restart to use the target alone.

## Chained verification on 2026-12-20

We used one build for the R9700 and B50 with DMix-Q2_K, 512-token chunks, 8,192 context positions and all experts resident. Plain HIP with graphs reached **80.53 tok/s**. The table covers the same 16 greedy requests (1,078 output tokens) in every mode. Rates divide all decode steps by total decode time, excluding startup, prefill and each first token. Capture time is included when incurred during decode.

| Draft depth | Direct tok/s | Graphs tok/s | Graph throughput change | Accepted / offered | Acceptance |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 70.69 | 72.67 | 2.8% | 460 / 603 | 76.3% |
| 2 | 65.67 | 66.97 | 2.0% | 593 / 937 | 63.3% |
| 3 | 59.48 | 60.38 | 1.5% | 653 / 1,221 | 53.5% |

For each depth the direct run disables all HIP graphs and retains the same chained worker, row projections and GPU greedy selection. The graph run came first. We ran depths 2, 3 and 1 in that order. These are aggregate measurements from one suite per configuration. Variation between runs can affect small differences.

Every MTP graph run matched all IDs and stop reasons across 24 requests (1,351 output tokens per depth), including the eight sampling and reuse checks below. Each direct run repeated the 16 greedy requests and matched all IDs, stop reasons and per-request acceptance counters. The plain greedy control also matched the saved IDs and stop reasons from the previous single-step revision. The forced tests exercised rejection at every index and full acceptance for each depth. All 216 vocabulary rows (56,623,104 finite FP32 logits) matched single-token decode byte for byte. Both HIP CTests and five Python tests passed. The HTTP smoke suite passed with three proposals.

Plain HIP remains the fastest configuration on this machine. With MTP enabled, one step gave the best throughput. The third step produced 284 additional proposals and only 60 additional accepted tokens compared with two steps. The extra sequential B50 predictions and wider verification windows cost more time than those hits saved.

## Original single-step measurements at 4ca53b68

On the R9700 with ROCm 10.0 and B50 with oneAPI 2026.2, both runs used the same target executable, 512-token chunks, a 4,096-position context and all 14,336 expert pairs resident. The MTP run came first. The table aggregates tokens over elapsed time, excluding startup and the first token of each response from decode. The standard subset covers arithmetic, JSON, code and retrieval over two rounds. The boundary prompts have 2,046 through 2,049 or 4,032 tokens.

| Inputs | Plain prefill tok/s | MTP prefill tok/s | Plain decode tok/s | MTP decode tok/s | Accepted / offered |
| --- | ---: | ---: | ---: | ---: | ---: |
| All 16 requests | 965.77 | 913.04 | 80.48 | 68.64 | 460 / 603 |
| Standard subset | 914.97 | 862.59 | 82.33 | 70.08 | 300 / 398 |
| 2,713 tokens | 950.06 | 906.51 | 76.86 | 60.07 | 16 / 26 |
| Boundary prompts | 985.34 | 936.74 | 77.35 | 66.89 | 139 / 173 |

Acceptance was 76.3%. Decode throughput fell by 14.7%. The worker waits for the target state before proposing, then the target waits for that proposal before verifying two rows. The added work exceeded the savings from accepted drafts. Plain HIP remains the default.

All 1,078 greedy output IDs and stop reasons matched the same executable with MTP disabled and the saved plain HIP run from before this change. Restoring the 2,713-token prompt reproduced its 22 outputs. There were no expert uploads during timed requests. The forced check compared 48 full vocabulary rows, or 12,582,912 finite FP32 logits, byte for byte against single-token decode, with no mismatches.

An additional eight requests matched 273 output IDs and stop reasons against the original `acc46de8` build. They covered one- and two-token caps, seeded sampling with penalties, a reasoning budget with logit bias, a custom stop, prefix extension, an 8,160-token input and its replay. The total is 1,351 IDs across 24 paired requests. Larger contexts have not been validated with this worker. Both HIP CTests and five Python tests passed. The HTTP service also passed all eight smoke checks with MTP enabled.

## Reproduce

Stop the test server first. Use the same binary for the plain and MTP runs, or point `BASE` at a previous HIP executable to verify a revision change. The [paired suite](../../tools/nemochonk/bench_splitkv.py) checks greedy IDs and stop reasons. The [sampling suite](../../tools/nemochonk/bench_mtp.py) checks generation controls and prefix reuse. The [target check](../../tools/nemochonk/check_mtp.cpp) forces both acceptance and rejection and compares every FP32 logit to single-token decode.

```bash
out=$(mktemp -d)
unset NEMO_MTP_B50 NEMO_MTP_STEPS NEMO_HIP_GRAPHS
BASE=${BASE:-build-hip/tintero}
python3 tools/nemochonk/bench_mtp.py "$GGUF" --baseline "$BASE" --exe build-hip/tintero --head "$head" \
  --steps 2 3 1 --throughput --compare-graphs --out "$out/paired.jsonl"
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe "$BASE" --boundaries --out "$out/base.jsonl"
python3 - "$out/base.jsonl" >"$out/cases.txt" <<'PY'
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    if not r["iteration"] and r["case"] in {"code", "sparse", "ctx2046"}:
        print(len(r["ids"]), *r["ids"], *r["output"][:8])
PY
for steps in 1 2 3; do
  build-hip/nemochonk_mtp_check "$GGUF" "$steps" <"$out/cases.txt"
done
```
