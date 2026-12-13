# R9700 validation of Inkling DFlash2 in PR #158

This review compares the exact parent `1afd2c23` (retry after eight plain tokens)
with `0636bace` (retry after two) on the same Radeon AI PRO R9700. The plain
control uses the parent without a draft model. All runs use the stock
Inkling-2-Mini IQ4_NL GGUF and the Prefill configuration from [RDNA4.md](RDNA4.md).
The draft model is the official DFlash2 checkpoint, quantized to Q8 at load.
The tests use the native server protocol. They exclude the FP8 changes in #160
and subsequent changes to main. The PR contains both a kernel change and a
profile change. Comparisons between configurations measure the combined effect.

## Concurrent throughput

The published DFlash2 profile selects one slot. For this test only, reserve
eight slots in a total of 32,768 positions (4,096 per slot). Serve the first
eight lesson prompts at temperature zero, 128 generated tokens each, in waves
of 1, 2, 4 and 8. Repeat each level twice after a fresh 32-token warmup per
pass. Rates are the mean of two aggregate rates, including prompt processing.
The final column compares all 16 continuations per level with the parent
using DFlash2. Times exclude checkpoint loading.

| Active | Parent DFlash2 tok/s | PR DFlash2 tok/s | Plain tok/s | PR vs parent, exact |
|---:|---:|---:|---:|---:|
| 1 | 90.95 | 93.06 | 91.35 | 2/16 |
| 2 | 84.90 | 84.42 | 98.09 | 16/16 |
| 4 | 95.22 | 94.37 | 122.55 | 16/16 |
| 8 | 102.04 | 102.11 | 139.86 | 14/16 |

All 192 measured requests completed with the requested length. At eight
active requests the first lesson changed at token 115 on both passes.
Each build repeated all eight sequences exactly at that load. At one active
request, even the parent repeated only four of eight continuations. In
`ik2_batch_serve.cuh`, the adaptive retry policy applies when a single
request remains active. Multiple active requests share a verification width.
The eight-slot server with one active request differs from the dedicated
one-slot path. For this workload use plain batching for aggregate throughput.

## Draft proposal parity

The default HIP DFlash2 test passed, including the 100,000-draw rejection
sampler fixture. The separate real-checkpoint test **failed on both builds**
at step 3, slot 3, position 8, draft 1. The batched proposal was 42236
and the independent proposal was 105890. This fixture uses real draft weights
with synthetic taps and a synthetic Q8 head. It compares proposed IDs before
target verification. It does not establish a wrong final answer.

Disabling draft graphs, disabling head screening or setting
`ROCBLAS_USE_HIPBLASLT=0` individually reproduced the same mismatch on both
builds. Only `IK2_DF2_MV8=0` among those interventions restored exact proposal
parity and passed the 4,096-token prefill check on both builds. In
`ik2_draft.cu`, eligible eight-row projections use the specialized dot
product while wider projections use WMMA. The two paths accumulate in
different orders. The test isolates a dispatch dependency but does not
prove that rounding alone explains the mismatch. No preset was changed.

## Reproduction

Run from the root of this validation branch with the model and tokenizer paths
from the Prefill preset, the Python test dependencies and two HIP builds.
Set `PARENT` and `PR` to the corresponding executables and `DRAFT` to the
DFlash2 safetensors file. Each single-slot run needs a fresh output directory.
Keep the raw logs local as they contain generated token IDs.

```bash
preset=docs/inkling2-mini/ik2-mini-gfx1201-prefill.json
python tests/ik2_adaptive_validation.py --preset "$preset" --engine "$PR" --draft "$DRAFT" --probe 2 pr
python tests/ik2_adaptive_validation.py --preset "$preset" --engine "$PARENT" --draft "$DRAFT" --probe 8 base
python tests/ik2_adaptive_validation.py --preset "$preset" --engine "$PARENT" plain
python tests/ik2_adaptive_slots.py --preset "$preset" --engine "$PR" --draft "$DRAFT" >slots.jsonl

jq '.env += {"IK2_DRAFT_PROBE":"2", "IK2_DRAFT_ADAPT":"1"}' "$preset" >probe2.json
jq '.env.IK2_DF2_MV8 = "0"' probe2.json >fallback.json
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset "$preset" --engine "$PARENT" >plain.multi
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset "$preset" --engine "$PARENT" --draft "$DRAFT" >base.multi
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset probe2.json --engine "$PR" --draft "$DRAFT" >pr.multi
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset fallback.json --engine "$PR" --draft "$DRAFT" >fallback.multi

ik2_dflash2_test --checkpoint "$DRAFT"
IK2_DF2_MV8=0 ik2_dflash2_test --checkpoint "$DRAFT"
```

Inspect the `answer` field of the `open` records in each `results.jsonl`.
These need manual review. For automatic scores count `correct == true` by
kind and temperature. For repeats compare the complete `ids` arrays by
index against the draws. In the concurrent sweep compare `ids` by active
request count, pass number and prompt index across files.

## Single-slot protocol

Each configuration processed 439 requests in one session with a 131,072
token context limit and FP8 KV. After warmup, run the same 40 questions
greedily and with temperature 1, top-p 1 and seeds 17, 43 and 79. This
covers the published sampling settings. Multiple-choice prompts start
in the answer channel and allow eight tokens. Score a single letter,
allowing surrounding parentheses and a period. Numeric prompts include six
arithmetic and six Python questions with a 512-token cap. Grade the last
number in a normally stopped final answer. For the four open questions,
use high reasoning effort and allow 1,024 tokens including reasoning.

Review the final answer for a two-sentence Spanish explanation of axial
tilt and opposite seasons, standalone JSON with total 40 and mean 10,
a first-seen-order Python deduplication function with an example, and
150 km divided by three hours including the stop. Inspect generated code
without running it. These are repeated fixtures, not independent samples
of general reasoning ability.

The parent and PR agreed on the grade of every multiple-choice question.
Both reached the length limit once after emitting a letter followed by
an explanation, scored as a miss. Only 11 of 48 numeric and 2 of 16 open
generations matched across the two builds in every token, including any
reasoning. The parent reached the cap during an extra explanation of the
train answer at seed 43 after giving the correct speed.

### Sampling

Use 256 separate seeds (1000–1255) with a fixed prompt asking for “Pick red”
or “Pick blue”. Repeat the first 16 seeds after the sweep. The first token
comes from prefill. Count the second token to exercise decode and cap the
generation at five tokens. Many continuations list both choices, so this
measures token frequencies only. It does not measure adherence to the
instruction or imply a uniform distribution. Both DFlash2 builds recorded
draft rounds for all draws. The second token matched for every seed between
the two builds, and 254 of 256 complete sequences matched. This probe cannot
establish distributional equivalence across prompts or other sampling settings.

### Long contexts

Insert one four-word phrase halfway through repeated distractor text at
each length. Request a direct answer with 64 tokens of headroom. Then
reuse the entire prompt with one extra token and measure 32 decode steps
after the first generated token. Each replay confirmed the exact expected
prefix hit count. Both adaptive builds returned identical token sequences
for all three retrievals and all three replays. The replays are synthetic
timings from one pass per length. They do not test multi-turn reasoning
or sustained long-context concurrency.

## Results

| Check | Parent DFlash2 | PR DFlash2 | Parent plain |
|---|---:|---:|---:|
| Multiple choice, greedy | 15/24 | 15/24 | 15/24 |
| Multiple choice, sampled | 45/72 | 45/72 | 46/72 |
| Numeric, greedy | 12/12 | 12/12 | 11/12 |
| Numeric, sampled | 36/36 | 36/36 | 36/36 |
| Open, rubric met and normally stopped | 15/16 | 16/16 | 15/16 |
| Second token red / blue / other | 192 / 40 / 24 | 192 / 40 / 24 | 196 / 37 / 23 |
| Exact short repeats | 16/16 | 16/16 | 16/16 |
| One requested choice and normal stop | 57/256 | 57/256 | 76/256 |
| Phrase recovery | 3/3 | 3/3 | 3/3 |

Plain decoding ran out of budget before the final channel on the greedy
marble problem and during the train explanation at seed 79. All three
configurations gave the correct train speed on all four passes. The PR
averaged 158.78 decode tok/s on sampled open answers, versus 153.56 for
the parent with DFlash2 and 99.34 for plain decoding. This rate divides
all generated tokens after the first per request by summed decode time
and includes reasoning. Answer lengths differed between configurations.

| Prompt tokens | PR cold prefill (s) | Parent DFlash2 replay tok/s | PR replay tok/s | Parent plain replay tok/s |
|---:|---:|---:|---:|---:|
| 32,704 | 10.841 | 116.36 | 122.14 | 78.82 |
| 65,472 | 25.523 | 120.75 | 135.02 | 65.84 |
| 131,008 | 66.473 | 102.24 | 101.27 | 50.31 |

### Concurrent routing

Submit four waves of eight requests, reversing request ID order on
alternate waves. Each prompt contains a unique six-digit archive code.
Half use temperature zero, half use temperature one without a per-request
seed. All 32 returned exactly their own code and stopped normally. The
metrics include 21 shared and 11 solo DFlash2 records. Submission in waves
does not guarantee every request spent its entire lifetime in a full batch.
This checks native routing and ID reuse, leaving cancellation, HTTP clients
and sustained pressure outside the test.

Repeating the 64-request PR sweep with `IK2_DF2_MV8=0` gave 92.58,
85.33, 95.55 and 101.78 aggregate tok/s for 1, 2, 4 and 8 active
requests. At eight, only seven of eight greedy sequences repeated
exactly between passes. Fifteen of sixteen matched the parent. Passing
the isolated proposal test therefore does not guarantee identical
end-to-end generation. Two passes are insufficient to distinguish small
performance changes from run-to-run variation.

### Follow-up on short answers

The initial difference in exact two-word answers prompted a second test on
fresh seeds 3000–4535. Use the same PR executable for both runs to isolate
enabling the adaptive draft path from the grouped projection change.

```bash
python tests/ik2_adaptive_validation.py --extra-draws --preset "$preset" --engine "$PR" --draft "$DRAFT" --probe 2 extra-pr
python tests/ik2_adaptive_validation.py --extra-draws --preset "$preset" --engine "$PR" --probe 2 extra-plain
```

| 1,536 draws per mode | Adaptive | Plain |
|---|---:|---:|
| Second token red / blue / other | 1208 / 224 / 104 | 1230 / 193 / 113 |
| Exact choice and normal stop | 411 (26.8%) | 519 (33.8%) |
| Both choices in red-then-blue order on separate lines | 883 | 787 |
| Requests with DFlash2 rounds | 1536 | 0 |

For 258 seeds only adaptive passed, for 366 only plain passed. Across these
seeds the paired difference is −7.03 percentage points (approximate 95%
interval −10.20 to −3.86 using the sample standard error of paired binary
differences). This interval concerns one prompt and one five-token budget.
The initial parent also showed a low exact-stop rate. The evidence warrants
checking conditional stop probabilities after “Pick red” and “Pick blue”
against target-only logits before claiming equivalent sampling. It does
not isolate the retry setting or establish a regression introduced in #158.

## Recommendation

Keep the adaptive preset opt-in for single requests. The long-context
retrieval and final-answer checks support that use within the tested scope.
Keep plain decoding available for strict short formats and prefer plain
batching for throughput. Track the sampling difference and the proposal
parity failure separately. No production defaults were changed here.

## Follow-up investigation in #166

### Where the short answer changes

Run `python tests/ik2_draw_compare.py extra-pr extra-plain` to pair
the draws by seed and count the token immediately following each complete
two-token prefix. The script checks draft activity and uses the Inkling
token IDs from this fixture. The prefix counts differ slightly from the
second-token counts above because the first token must also match.

| Prefix | Mode | Prefix count | End message | Newline |
|---|---|---:|---:|---:|
| Pick red | Adaptive | 1,207 | 291 | 886 |
| Pick red | Plain | 1,230 | 409 | 787 |
| Pick blue | Adaptive | 223 | 119 | 102 |
| Pick blue | Plain | 193 | 109 | 83 |

The main difference is the third token after “Pick red”. The end-message
marker (200010) is distinct from the final sampling stop (200006). A
five-token budget allows some extra output after the marker. The strict
score requires a normal stop as well.

For a separate diagnostic, log the normalized target probability of
200010 **before** drawing or rejection sampling. In the serial loop use
`sample_dist` on a copy of the candidates before `pick_weighted`. In
`spec_step` inspect `dist` before `verify_draft` can mutate it. Restrict
the latter to the row at absolute position 37 whose input is 150682
after 33836. The draft distribution is available only on proposal rows.
The final row samples directly from the target.

A temporary instrumented build ran seeds 3000–3127 on the same prompt
at a 32K limit. With the drafter loaded, switch between serial steps,
adaptive verification and fixed widths 2, 3 and 4, resetting the controller
between groups. At each fixed width the target assigned 0.251799 to
end-message after “Pick red”, the same as the adaptive block. At width
2 it was a bonus token. At widths 3 and 4 the draft gave it just 0.00068
probability. The serial target assigned 0.260389. The block/serial
difference is already visible before the acceptance draw. A separate
serial run without draft weights at 128K also gave 0.260389.

These traces isolate the computation within the diagnostic build. Its
serial output differed from the original executable for 14 of the first
128 draws, excluding warmup. Do not extrapolate its probabilities to
the original 1,536-seed sweep. The temporary instrumentation and runtime
mode switch are excluded from the engine changes.

### Grouped draft projections on HIP

Set `IK2_DF2_MV8=2` to use one eight-row projection per active
DFlash2 proposal slot in a single launch. A second grid dimension indexes
the slot while the weights and scales are shared. This keeps the per-slot
reduction order of the single-request path. It applies to eligible Q4
and Q8 proposal projections. Context writes retain their previous
dispatch. The default (1) keeps MV8 for eight rows and WMMA for wider
projections. Mode 0 disables MV8. CUDA projection selection is unchanged.

The HIP unit test compares two, five and eight grouped slots against
independent launches for both bit widths, including a padded output
stride. For checkpoint validation run the same binary three times.

```bash
for mode in 1 2 0; do
    IK2_DF2_MV8=$mode ik2_dflash2_test --checkpoint "$DRAFT"
done
```

With the same HIP executable and real DFlash2 checkpoint, mode 1
reproduced the step 3 mismatch (42236 vs 105890). Modes 2 and 0 passed
both the independent-slot comparison across wrap and reuse and the
4,096-token prefill comparison. The grouped projection change addresses
the fixture while retaining the single-slot kernel. Other sources of
numerical variation remain possible.

The 32K and 128K diagnostic sessions produced identical token IDs across
all 641 requests, including warmup. These are short prompts with different
capacity limits. The 128 serial draws with draft weights loaded and
speculation disabled also matched the separate serial run without draft
weights. In this build, switching the target from serial to block evaluation
changed the conditional probabilities. Changing capacity or loading the
drafter alone did not reproduce that change.

### Controlling the BLAS backend

Use the original #158 executable to exclude changes from recompilation,
as in [the link order investigation](RDNA4.md#investigating-link-order).
Repeat the extra draws with the same seeds and the same BLAS setting in
both processes.

```bash
ROCBLAS_USE_HIPBLASLT=0 python tests/ik2_adaptive_validation.py --extra-draws --preset "$preset" --engine "$PR" --draft "$DRAFT" --probe 2 pinned-pr
ROCBLAS_USE_HIPBLASLT=0 python tests/ik2_adaptive_validation.py --extra-draws --preset "$preset" --engine "$PR" --probe 2 pinned-plain
python tests/ik2_draw_compare.py pinned-pr pinned-plain
```

| Backend setting | Adaptive exact | Plain exact | Paired gap in percentage points (approximate 95% interval) |
|---|---:|---:|---:|
| Original environment | 411/1536 | 519/1536 | −7.03 [−10.20, −3.86] |
| ROCBLAS_USE_HIPBLASLT=0 | 504/1536 | 519/1536 | −0.98 [−4.18, +2.22] |

With hipBLASLt disabled, 307 seeds passed only in adaptive mode and
322 only in plain mode. After “Pick red”, end-message occurred in
360/1156 adaptive and 383/1173 plain continuations. Despite identical
plain aggregate scores between backend settings, only 1360/1536 plain
sequences matched across settings. For adaptive the count was 881/1536.
The paired gap moved by +6.05 percentage points (approximate interval
+2.95 to +9.16, using one difference of paired differences per seed).

This is evidence of sensitivity to the BLAS backend on this prompt.
It does not prove a specific kernel is responsible or establish equivalent
sampling. Use the same backend in both processes for controlled comparisons.
Keep backend selection out of the shipped profile until tested across
more prompts and workloads. There is no change to the rejection sampler.

### Concurrent production comparison

For both runs build the same executable from #166 with the standard
archive order, without the temporary sampler instrumentation. Use the
original BLAS environment and the same two-pass sweep as above.

```bash
jq '.env.IK2_DF2_MV8 = "2"' probe2.json >group.json
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset group.json --engine "$INVESTIGATION" --draft "$DRAFT" >group.multi
python tests/ik2_spec_sweep.py --width 8 --repeat 2 --preset probe2.json --engine "$INVESTIGATION" --draft "$DRAFT" >control.multi
```

| Active | Default tok/s | Grouped tok/s | Default repeats | Grouped repeats | Exact across modes |
|---:|---:|---:|---:|---:|---:|
| 1 | 92.12 | 93.16 | 5/8 | 5/8 | 4/16 |
| 2 | 86.99 | 84.61 | 8/8 | 8/8 | 6/16 |
| 4 | 97.38 | 95.92 | 8/8 | 8/8 | 6/16 |
| 8 | 104.71 | 103.72 | 7/8 | 8/8 | 5/16 |

All 128 requests completed. At eight active requests, grouping cost
about 0.95% in aggregate throughput and repeated all eight continuations
in this pair of passes. There is no consistent speedup. At one active
request **both modes use the same projection path**, yet only 4/16
continuations matched across processes. Thus the cross-mode differences
cannot be attributed solely to grouping. The backend was not pinned in
these two runs. Keep mode 2 opt-in for investigating proposal parity.
It is not a guarantee of deterministic final responses. A broader test
would repeat both sweeps across multiple fresh processes with pinned BLAS,
vary the prompt set and record the first differing target logits.
