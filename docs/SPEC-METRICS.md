# Speculative decoding metrics

Set `TINTERO_SPEC_METRICS=1` on the native Inkling, Qwen4 or NemoChonk engine. Each completed or cancelled request writes one `SPEC_METRICS` JSON record to stderr. The flag also records requests that use no speculative window, with an empty `modes` object. The engine protocol keeps its existing fields. The records contain counts, elapsed times and fixed route names.

## What the counters mean

All histogram positions start at 1, immediately after the anchor. Array index 0 represents position 1.

| Field | Count |
| --- | --- |
| `proposed[i]` | Windows that sent a proposal at this position to the target, including positions after an earlier rejection or stop. Drafts trimmed by the controller or discarded before verification are outside this count. |
| `accepted[i]` | Windows that accepted the proposal at this position in the contiguous prefix. |
| `first_reject[i]` | Windows that reached this position and rejected its proposal. A stop, output cap or cancellation can leave proposals without a decision. Those windows count as censored if they had proposals and neither rejected nor accepted all of them. |
| `emitted_accepted` | Matched draft tokens delivered by that mode. |
| `emitted_target` | Replacement and bonus tokens delivered by that mode, including target-only tail rounds where present. A token held for the next iteration counts when that iteration emits it. |
| `emitted` | All generated tokens in the engine's output for the request, including a delivered stop token. The first token picked at prefill and tokens emitted by ordinary decode are outside the speculative modes. |

Use `accepted[i] + first_reject[i]` as the denominator for decisions at position `i`. The offline summary also reports the fraction accepted out of all proposals, which includes the verifier's unused trailing positions. Qwen4's one-row draft-path tails have zero proposals and stay in the timing and emission totals.

`draft_ms` and `verify_ms` are elapsed host times through proposal delivery and target output readback. They reuse the engines' existing synchronization. Acceptance, sampling from target outputs, rollback and context commits sit outside these spans. Work queued earlier on the same stream can appear in the elapsed times. On Inkling, the proposal span includes setup and lookup. The `adaptive_suffix` mode can include work by a neural drafter whose proposals the controller replaced. Standalone suffix lookups that yield no window are outside the totals. In batched Inkling, each active slot receives an equal share of the measured batch times. Sum across slots to recover the shared cost.

## Offline comparison

Pass stderr logs from one configuration to the analyzer. It skips unrelated lines and sums counts and timings before computing any ratios.

```sh
python3 tools/spec_metrics.py spec.stderr > spec-summary.json
```

`draft_ms_per_window_token` and `verify_ms_per_window_token` divide the mode's time sums by its emitted accepted plus emitted target tokens. The corresponding `*_per_request_token` fields divide the summed speculative costs by all emitted request tokens. A zero denominator produces `null`. These ratios describe the measured stages. Use ordinary decode time or end-to-end throughput for the full cost of a configuration.

For a comparison on real code, use the same local code samples in each run, such as a completion in an existing source file, a patch review and a repetitive generated-code section. Apply each engine's tokenizer and chat template to the same source material. Keep model weights, hardware, context depth, output limit, sampling settings, seed and cache warmup fixed within each engine comparison. Run cold and warmed requests separately. Compare the draft route with the corresponding target-only run and retain the standard decode timing alongside the offline report. The Qwen4 target-only checkpoint must have no embedded MTP block or DFlash2 weights.

The CLI can read tokenized input from a local file. Set `TINTERO_EXE`, `TARGET_GGUF`, `DRAFT_GGUF` and `TOKENS_FILE` for each engine and drafter pair. Leave out `--draft` for an embedded MTP head or a target-only run.

```sh
TINTERO_SPEC_METRICS=1 "$TINTERO_EXE" --model "$TARGET_GGUF" --draft "$DRAFT_GGUF" \
  --ctx 8192 --gen 256 --tokens "@$TOKENS_FILE" > /dev/null 2> spec.stderr
python3 tools/spec_metrics.py spec.stderr
```

## Test cases

The host test covers complete acceptance, first and later rejections, an accepted stop, a pending token lost to cancellation, a zero-proposal tail and a long suffix. The Python tests cover mixed window widths, weighted costs, zero denominators and inconsistent totals.

```sh
c++ -std=c++20 -I src tests/spec_metrics_test.cpp -o /tmp/tintero-spec-metrics-test
/tmp/tintero-spec-metrics-test
python3 -m unittest discover -s tools -p test_spec_metrics.py
```

Use a CUDA build for both engines. An additional HIP build can exercise Inkling's corresponding routes.

```sh
cmake -S . -B build-spec-cuda -G Ninja -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build-spec-cuda --target tintero spec_metrics_test
ctest --test-dir build-spec-cuda -R '^spec_metrics_test$' --output-on-failure
```

On the real engines, use greedy generation to compare emitted token sequences in memory with the flag set to `0` and `1`. The sequences and protocol counts should agree, and only the enabled runs should emit metrics. For streamed requests, compare `emitted` with the number of token events and the generated count in `DONE`. Exercise these cases using the same real-code inputs:

| Route | Case and expected observation |
| --- | --- |
| Inkling resident MTP and DFlash2 | Run the CLI and `--serve` with `IK2_SPEC_SUFFIX=0`. Use fixed widths via `IK2_DRAFT_ADAPT=0`, then enable adaptation. Check that the histogram covers only the widths sent to verify. |
| Inkling forward verification | Use the CLI with `IK2_BLOCK=0` and a compatible drafter. Exercise a short output limit. A window can accept more drafts than the CLI has room to emit. |
| Inkling suffix verification | Run without `--draft` and with `IK2_SUFFIX=32` on repetitive code. Test the adaptive lookup separately with a resident drafter and adaptation enabled. Look for `suffix` or `adaptive_suffix` when the corresponding lookup is used. |
| Inkling batched verification | Set `IK2_BATCH=2` and use a DFlash2 checkpoint. Send two overlapping tagged `GEN` requests under `--serve`, with different output limits. Check `dflash2_shared` while both requests decode and `dflash2_solo` when only one remains. |
| Qwen4 MTP and DFlash2 | Select the corresponding draft weights. Use output limits 1, 2 and a longer code completion. At limit 1 the initial token has no speculative cost. At limit 2 a target-only tail can emit a token from a zero-proposal round. On a longer run, compare the cost and first-rejection distributions across widths. |
| Stops and cancellation | In `--serve`, use a stop token reached within an accepted prefix, then try cancelling a longer request after streaming starts. The delivered stop counts as emitted. A pending token that never appears in the stream contributes no emission, and unevaluated proposals contribute no rejection. |

Repeat with positive temperature to exercise stochastic verification. Use a request seed if checking stream equality. For performance, compare warmed runs with metrics off and on under the same settings, separate from comparisons that change the drafter.
