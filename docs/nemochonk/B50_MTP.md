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
NEMO_MTP_B50="$head" python3 -m serve.server --engine tintero \
  --config docs/nemochonk/dmix-hip.json --model "$GGUF" --host 127.0.0.1 --port 8085
```

The head has Q8_0 projections and MXFP4 routed experts. The worker expands the expert weights once into FP16 and keeps the entire head resident. A 4,096-position run reported 7.81 GiB resident in the B50 driver's process counters. The R9700 needs an additional 30.19 MiB recurrent checkpoint and 1 MiB for a second logits row. The [325 Ki capacity measurement](R9700_PROFILE.md#long-context-memory-and-verification) applies to plain HIP. Test available memory again before increasing context with MTP.

## Verification

The [worker](../../src/nemochonk/mtp_b50.cpp) receives the current token and previous normalized target state at each position. The initial state is zero. Only the key, value and index cache need updating during prompt ingestion. The worker overlaps these updates with later HIP chunks. For prefixes longer than 2,048 positions, it scores index keys on the B50 and selects the top positions on the host. A private Unix socket carries the inputs and proposed ID.

The R9700 processes the last emitted token and one proposal together. It samples the first row with the ordinary target sampler, including biases, penalties, RNG and thinking budget. On agreement it samples the second row in the next iteration. On disagreement it restores the convolution and GDP state after the first token and overwrites the rejected KV row on the next step. The prompt checkpoint is separate. A second convolution sample in the batched kernel rounded differently from single-token decode, so verification runs two single-sample convolutions. Each query also uses the decode Split-KV path at long positions.

The native handshake reports `gpus=2 mtp=1`. The two fields after the stop reason in `DONE` count accepted and proposed tokens. Any worker startup or protocol failure raises an error. Remove `NEMO_MTP_B50` and restart to use the target alone.

## Measurements on 2026-12-20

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

Stop the test server first. Set `BASE` to the HIP executable built at `acc46de8`. The [paired suite](../../tools/nemochonk/bench_splitkv.py) checks greedy IDs and stop reasons. The [sampling suite](../../tools/nemochonk/bench_mtp.py) checks generation controls and prefix reuse. The [target check](../../tools/nemochonk/check_mtp.cpp) forces both acceptance and rejection and compares every FP32 logit to single-token decode.

```bash
out=$(mktemp -d)
unset NEMO_MTP_B50
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe "$BASE" --boundaries --out "$out/base.jsonl"
NEMO_MTP_B50="$head" python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe build-hip/tintero \
  --boundaries --check-prefix --reference "$out/base.jsonl" --out "$out/mtp.jsonl"
python3 tools/nemochonk/bench_splitkv.py "$GGUF" --exe build-hip/tintero \
  --boundaries --check-prefix --reference "$out/mtp.jsonl" --out "$out/plain.jsonl"
python3 tools/nemochonk/bench_mtp.py "$GGUF" --baseline "$BASE" --exe build-hip/tintero --head "$head"
python3 - "$out/base.jsonl" >"$out/cases.txt" <<'PY'
import json, sys
for r in map(json.loads, open(sys.argv[1])):
    if not r["iteration"] and r["case"] in {"code", "sparse", "ctx2046"}:
        print(len(r["ids"]), *r["ids"], *r["output"][:8])
PY
build-hip/nemochonk_mtp_check "$GGUF" <"$out/cases.txt"
```
