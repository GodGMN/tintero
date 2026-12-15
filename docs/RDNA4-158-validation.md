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

## Repeating the same workload in fresh server processes

Use the HIP executable from the grouped projection comparison throughout
(SHA-256 `c9ed6cbe80e6cf61a805bc027ab2443d2db8c0198a5d242ae0ee37dbaa86a5c8`).
Use fresh output paths. Each process loads the same target and draft, uses
the same eight-slot setup, and measures two passes at each active count.
All prompts are greedy and the limit is 128 generated tokens. Slots share
a verification width of seven while more than one request is active.
In the adaptive configuration, the remaining request can switch to a
different width or serial decoding. The fixed control uses width seven
throughout, subject to the remaining budget.

Record the last prefill token after attention and after each layer visit.
These diagnostic copies synchronize the GPU. Do not compare their timing
with the throughput runs. The first run initially had a host memory cap
during model loading, removed before the first prompt. Background load was reduced
for all measured requests.

```bash
run_capture() {
    local tag=$1 profile=$2
    shift 2
    jq --arg tag "$tag" '.env += {
        IK2_CAPTURE_ATTN_RESIDUALS: ($tag + ".attn"),
        IK2_CAPTURE_PREFILL_RESIDUALS: ($tag + ".layer")
    }' "$profile" >"$tag.json"
    python tests/ik2_spec_sweep.py --engine "$INVESTIGATION" --preset "$tag.json" \
        --width 8 --repeat 2 --draft "$DRAFT" "$@" >"$tag.jsonl" 2>"$tag.log"
}

export ROCBLAS_USE_HIPBLASLT=0
run_capture pin1 probe2.json
run_capture pin2 probe2.json
run_capture fixed1 probe2.json --draft-width 7
run_capture fixed2 probe2.json --draft-width 7
run_capture fixedgroup group.json --draft-width 7
unset ROCBLAS_USE_HIPBLASLT
run_capture default1 probe2.json
run_capture default2 probe2.json
ROCBLAS_USE_HIPBLASLT=0 run_capture pingroup group.json
run_capture defaultfixed1 probe2.json --draft-width 7
run_capture defaultfixed2 probe2.json --draft-width 7

python tests/ik2_repeat_compare.py pin1.jsonl pin2.jsonl --captures
```

The comparator reports one-based first differing output tokens by pass
and zero-based lesson index. It checks both capture streams against the
expected 94 prompts (64 measured and 30 warmup) × 48 visits × 2,304 FP32
coordinates. A matching capture means identical recorded last-token
vectors. It does not cover every earlier token or the entire KV cache.
Use the same tokenizer and prompt corpus on both sides.

### Isolating adaptation

With hipBLASLt disabled, pin1 and pin2 agreed on all 94 attention and
post-layer captures. The 16 single-active requests had different proposal
count histograms across runs (the `proposed` arrays in the solo metrics).
Three first differences appeared at generated tokens 127, 96 and 122.
The remaining 48 concurrent sequences matched. Even within pin1, the
two solo passes agreed on only five out of eight lessons. Repeated prefills
of each lesson were byte-identical across both passes and all loads.

In the batch scheduler, a single ready request uses `SpecCtl::choose`.
It compares the estimated cost per emitted token using observed wall times,
including prior steps. With multiple ready requests the scheduler instead
uses a shared width. Active counts may change during a wave. Fixed width
removes the timing-dependent choice, including when a wave drains to one
request. The verification kernels then see more consistent row counts.

With width 7 and hipBLASLt disabled, all 64 sequences matched across the
two default-MV8 processes. Changing only to grouped MV8 also preserved
all 64. Across these three processes, **all 192 measured continuations
matched the corresponding lesson in the first solo pass**. There were
eight distinct token sequences for eight distinct lessons. This supports
fixed width as a diagnostic control. It does not imply equivalence with
adaptive output. Comparing pin1 to fixed1, only 2/16 single-active and
8/16 two-active sequences matched, alongside 16/16 at both higher loads.

### Backend setting versus process variation

Switching from pin1 to default1 changed the recorded state at visit 0
for every prompt. For the first warmup, the maximum absolute difference
was 0.00001228 after attention and 0.00034714 after the complete first
layer. Only 3/64 output sequences matched. This comparison changes the
backend setting. It does not show that the backend changes on every
restart.

By contrast, default1 and default2 had byte-identical prefill captures.
Four single-active continuations changed at tokens 81, 101, 97 and 57.
One eight-active continuation changed at token 104. A wave starting
with eight requests can have solo steps near its end. The aggregate
metrics do not associate every step with a specific output token, so
they cannot establish why that individual token changed.

Under adaptive verification with hipBLASLt disabled, pin1 versus pingroup
matched 5/16, 16/16, 12/16 and 14/16 at 1, 2, 4 and 8 active requests.
All 94 prefill captures agreed. The grouped process repeated only one
of eight single-active continuations between passes, even though no
grouped projection is used at that load. This is one process per mode
in that comparison. It is insufficient to attribute variation to MV8.
Keep the grouped mode experimental.

### Matched-process results and practical use

Each row compares two fresh processes with identical settings and the
default MV8 dispatch. Counts require all 128 generated token IDs to match.
All four pairs matched every prefill capture at both stages.

| BLAS setting | Verification | 1 active | 2 active | 4 active | 8 active | Total |
|---|---|---:|---:|---:|---:|---:|
| Default | Adaptive | 12/16 | 16/16 | 16/16 | 15/16 | 59/64 |
| Default | Fixed 7 | 16/16 | 16/16 | 16/16 | 16/16 | 64/64 |
| hipBLASLt disabled | Adaptive | 13/16 | 16/16 | 16/16 | 16/16 | 61/64 |
| hipBLASLt disabled | Fixed 7 | 16/16 | 16/16 | 16/16 | 16/16 | 64/64 |

With fixed verification, each lesson also repeated across all loads
within both default-backend processes. Changing the BLAS setting between
fixed1 and defaultfixed1 gave **0/64 exact matches**. Each lesson first
changed at the same token across every pass and load (81, 71, 15, 47,
49, 50, 64 and 72 in lesson order). The two backends produced distinct
but individually repeatable references.

For a greedy regression check on this eight-slot server, keep the same
backend, executable, preset and prompts. Set `IK2_DRAFT_ADAPT=0` and
`IK2_DRAFT_WIDTH=7` on both sides, or use `--draft-width 7` in the
sweep. Establish a fresh reference if changing BLAS settings. Disabling
hipBLASLt was unnecessary for repeatability in the fixed-width pair.
Use separate adaptive runs for production performance and answer quality.

These 640 measured requests across ten processes reuse eight lessons.
Exact agreement measures reproducibility, not correctness. This test
does not establish a general determinism guarantee for other prompts,
GPUs, stochastic sampling, HTTP scheduling or the dedicated single-slot
server. The timing-dependent policy is a plausible explanation for the
remaining adaptive variation. Proving which decision first changes a
specific output would require per-step width and target-logit traces.

## Deterministic adaptive controller

The optional setting `IK2_DRAFT_DETERMINISTIC=1` makes the adaptive
controller use the backend's existing cost estimates throughout a request.
It is off by default. Keep `IK2_DRAFT_ADAPT=1` for adaptation.
`IK2_DRAFT_ADAPT=0` still selects fixed width. The flag is implemented
in the shared Inkling host policy. Hardware validation here covers HIP
on gfx1201 only.

The policy keeps the acceptance and rejection history, retry counter,
confidence bins and suffix match feedback. It ignores timing updates for
ordinary tokens, draft generation and verification windows. It also
skips exploration of unmeasured widths because no timings will be learned.
On HIP, the initial cost scale is 8.8 ms and the relative costs for
widths 1 through 8 are 1, 1.84, 2.10, 2.39, 2.78, 2.92, 3.05 and 3.17.
These are the existing engine priors. They were not fitted to this test.

Each new request starts with the same acceptance prior, including when
a batch slot is reused. Confidence and suffix success estimates are reset
even when the preceding request used the same sampling mode. The suffix
index still checks the actual token prefix. The policy does not alter
the random sampler, GPU kernels or the shared verification width while
multiple requests are ready.

### Reproduction

To enable the option in a copy of the dedicated R9700 DFlash2 preset,
run the following from the repository root.

```bash
jq '.env.IK2_DRAFT_DETERMINISTIC = "1"' \
    docs/inkling2-mini/ik2-mini-gfx1201-dflash2.json >deterministic.json
```

For the native sweep use the target-only preset with probe 2 prepared
above. Keep the same binary and BLAS settings for every run. Do not
enable residual capture for the timing comparison.

```bash
unset ROCBLAS_USE_HIPBLASLT
jq '.env.IK2_DRAFT_DETERMINISTIC = "1"' probe2.json >policy.json
sweep_policy() {
    local tag=$1 profile=$2 width=$3
    shift 3
    python tests/ik2_spec_sweep.py --engine "$INVESTIGATION" --draft "$DRAFT" \
        --preset "$profile" --width "$width" --repeat 2 "$@" >"$tag.jsonl" 2>"$tag.log"
}
sweep_policy det1 policy.json 8
sweep_policy det2 policy.json 8
sweep_policy legacy probe2.json 8
sweep_policy fixed probe2.json 8 --draft-width 7
sweep_policy solo1 policy.json 1
sweep_policy solo2 policy.json 1
sweep_policy sololegacy probe2.json 1
python tests/ik2_repeat_compare.py det1.jsonl det2.jsonl
python tests/ik2_repeat_compare.py solo1.jsonl solo2.jsonl
python tests/ik2_adaptive_validation.py --engine "$INVESTIGATION" --draft "$DRAFT" \
    --preset policy.json --probe 2 quality
```

For the second comparison, rerun with hipBLASLt disabled **in every
process**. The two sets of trials used the same executable (SHA-256
`7e2f33d8b5fcff04939d43ba28f2e69770ae59ddfaf472169da4024ef90375bb`).
These were separate process launches with the same model, prompts,
temperature zero, two passes, 128 generated tokens and no residual capture.

```bash
export ROCBLAS_USE_HIPBLASLT=0
sweep_policy pin1 policy.json 8
sweep_policy pin2 policy.json 8
sweep_policy pinlegacy probe2.json 8
sweep_policy pinfixed probe2.json 8 --draft-width 7
sweep_policy solopin1 policy.json 1
sweep_policy solopin2 policy.json 1
python tests/ik2_repeat_compare.py pin1.jsonl pin2.jsonl
python tests/ik2_repeat_compare.py solopin1.jsonl solopin2.jsonl
```

### Scope of determinism

For identical observation histories, varying the timing of ordinary
tokens, draft generation, verification and graph capture leaves policy
decisions unchanged. The CPU policy test also forces consecutive
rejections followed by successful proposals to check that the policy
still adapts. Run it with both cost tables without a GPU SDK.

```bash
c++ -std=c++20 -Isrc/ik2 tests/ik2_spec_policy_test.cpp -o /tmp/policy-cpu
/tmp/policy-cpu
c++ -std=c++20 -DSTRATA_USE_HIP=1 -Isrc/ik2 tests/ik2_spec_policy_test.cpp -o /tmp/policy-hip
/tmp/policy-hip
```

This does not make arbitrary model evaluations deterministic. The
controller observes target acceptance and, on the dedicated single-slot
path, draft confidence. Different numerical results can change those
inputs. The controller also cannot force identical active batches when
the arrival order of requests changes.

With default BLAS, each new-policy process repeated every sequence
across two passes at each matched load. Comparing **fresh processes**
gave only 10/64 exact matches on the eight-slot server (4, 2, 2 and 2
out of 16 at the four loads) and 6/16 on the dedicated one-slot server.
Only 4/16 solo proposal and acceptance histograms matched across the
eight-slot runs. These are counts by draft position, not a full trace
of the decision sequence. A sample first request used both four- and
eight-token windows. No end-to-end determinism guarantee follows from
the controller flag alone.

### Default BLAS results

Rates include prefill. Each new-policy rate averages two processes
with two passes per load. The other modes use one process with two
passes. The same executable runs every mode. No new-policy run changed
the shared width while multiple requests were active.

| Server / active | Time-calibrated tok/s | New policy tok/s | Fixed 7 tok/s |
|---|---:|---:|---:|
| Eight slots / 1 | 93.41 | 89.31 | 75.95 |
| Eight slots / 2 | 84.74 | 84.09 | 82.72 |
| Eight slots / 4 | 95.16 | 94.10 | 92.42 |
| Eight slots / 8 | 102.39 | 101.89 | 100.21 |
| Dedicated / 1 | 108.61 | 109.25 | — |

The default-backend quality run completed 439 requests. Greedy numeric
answers scored 12/12 and sampled numeric answers scored 35/36. The marble
question hit the 512-token limit at seed 79. All 16 open prompts reached
the final channel, with 15 normal stops. The train response at seed 79
included the correct 50 km/h before hitting the cap. One explanation
of seasons at seed 43 used misleading wording about reversal of the
Earth's tilt. The multiple-choice scores were 15/24 greedy and 45/72
sampled. All 16 repeated short draws matched. All three phrases at
32K, 64K and 128K were recovered. This is a small functional check and
does not establish unchanged quality.

### Controlled BLAS results

With `ROCBLAS_USE_HIPBLASLT=0`, the two eight-slot processes running
the new controller agreed on **64/64** greedy continuations at matched
loads, including all 16 single-active proposal and acceptance histograms.
Each process also repeated 32/32 continuations between passes. In the
time-calibrated control, 2/8 single-active requests repeated and the three
higher loads repeated 8/8 each. The fixed control repeated all 32.

| Active in eight-slot server | Time-calibrated tok/s | New policy tok/s | Fixed 7 tok/s |
|---:|---:|---:|---:|
| 1 | 88.46 | 86.72 | 74.00 |
| 2 | 82.55 | 84.04 | 83.33 |
| 4 | 89.88 | 90.33 | 89.73 |
| 8 | 97.50 | 97.52 | 96.46 |

At one active request the new policy was about 17% faster than fixed 7
and 2% slower than the time-calibrated control under the same backend.
The measured rates above are descriptive. Two passes are insufficient
to identify small speedups. Keep the concurrency level fixed when testing
reproducibility. At each higher load only 4/16 sequences matched their
single-active reference. The fixed-width control matched across loads.

The [optional R9700 preset](inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json)
combines the controller and BLAS settings with temperature zero. It targets
repeatability for regression checks. Existing DFlash2 presets retain their
original backend and sampling settings.

On the dedicated one-slot path, both fresh processes with the controlled
backend agreed on all 16 continuations and their proposal and acceptance
histograms. The mean of the four per-pass median decode rates was 122.84
tok/s, with 103.44 aggregate tok/s including prefill. The same policy
with default BLAS achieved 127.28 and 109.25 respectively. This is a
repeatability trade-off. The default BLAS runs did not reproduce across
processes. Test inputs, not model quality, determine whether exact matches
are useful.

Repeat the quality check with the same backend setting. The fixture
explicitly uses both greedy and sampled requests and overrides the context
limit to 131,072. The single-slot serving preset keeps a 32,768 limit.

```bash
ROCBLAS_USE_HIPBLASLT=0 python tests/ik2_adaptive_validation.py \
    --engine "$INVESTIGATION" --draft "$DRAFT" --preset policy.json --probe 2 pinquality
```

This second 439-request run scored 16/24 greedy and 48/72 sampled
multiple choice. Numeric scores were 11/12 greedy and 36/36 sampled.
The greedy marble response reached the token limit before finishing
its multiplication. All 16 open responses stopped normally, 16/16
short seeded repeats matched, and 3/3 long-context phrases matched.
These tests do not compare full stochastic distributions. A seeded
repeat within one process does not test independent server scheduling.

## Why concurrency changes greedy answers

### Reproducing the difference

Here the reference is the **same lesson in the same pass at another
load**. Each sweep uses one eight-slot server, the deterministic
controller, hipBLASLt disabled and greedy 128-token output. The eight
lessons in pin1 and pin2 each match between processes at the same load.
Only two of eight lessons per pass match between one and eight active
requests. At two, four and eight active requests every sequence matches
the fixed-seven reference. At one active request the first different
output token for each lesson was 114, unchanged, 99, 56, 107, unchanged,
112 and 110 respectively.

```bash
python tests/ik2_repeat_compare.py pin1.jsonl pin1.jsonl --reference-load 1
python tests/ik2_repeat_compare.py pin1.jsonl pin1.jsonl --reference-load 8
python tests/ik2_repeat_compare.py pinfixed.jsonl pinfixed.jsonl --reference-load 1
```

The option uses the specified load from the left file and compares it
with every load in the right file. Keep the same pass numbers, prompts,
slot capacity and tokenizer. The last prefill token captures include
load-dependent warmups, so compare those separately at matched loads.

### Target path experiment

In `ik2_batch_serve.cuh`, the scheduler selects a common verification
width when multiple slots are ready. When one remains, its controller
can choose width one to pause drafting. The target evaluates
`T = active × width` rows. At T=1 it binds the slot and calls
`fast_token_launches`. At T>1 on this HIP build it uses
`fast_block_launches` with sequence rows. A wave can enter the solo
path as it starts or drains.

A temporary diagnostic build recorded the request, output position,
active slots, width, row, input token, draft proposal and the IDs and
raw logits of the two highest-scoring target tokens. Read back the
row of `W.logits` after synchronization, before emitting the greedy
choice. Disable target graphs for this trace. The eight standard
continuations at each of the four loads matched the corresponding
graph-enabled pin1 sequences. Diagnostic timings are excluded.

The counterfactual keeps the controller enabled but evaluates a lone
row through the block path. For a test build, replace the local
`single` definition in the batch scheduler as follows. Keep this
switch constant for a server process when graphs are enabled.

```cpp
const bool single = T == 1 && !(solo && getenv("IK2_TEST_BLOCK_ONE"));
```

This switch belongs to the diagnostic build only. It is absent from
the shipped engine. The comparison below changes only the target path
at the first width-one step. The entire recorded trace up to that step
matched between the two solo runs, including the accepted prefix.
Both evaluated the same input token at the step. The top-two target
scores first changed there on all eight lessons, before any emitted
token differed.

| Lesson (1-based) | First width-one step and score change | First different output token |
|---:|---:|---:|
| 1 | 60 | 114 |
| 2 | 73 | — |
| 3 | 79 | 99 |
| 4 | 51 | 56 |
| 5 | 80 | 107 |
| 6 | 65 | — |
| 7 | 68 | 112 |
| 8 | 91 | 110 |

For lesson 4 the two routes still emitted the same token at step 51.
By step 56 both paths were evaluating a block. The ordinary solo run
chose token 8 over 11, while the eight-active reference chose 11 over
8. Looking only at the width at the first differing output would miss
the earlier numeric divergence.

In separate controls, widths 2, 4, 7 and 8, a minimum width of two
where the remaining budget allowed it, and using the block path even
at width one all matched the eight-active reference on 8/8 lessons.
The draft proposals themselves sometimes changed earlier without any
change to the two target scores. Equal token output does not imply
identical logits.

### Graph-enabled cross-load control

Use one executable built with the diagnostic switch above for both
processes. Put the switch in the second preset because the sweep removes
inherited `IK2_*` environment variables. Leave the graph setting at its
default. Each pass uses the first 32 lesson prompts, one 32-token warmup
wave per load and 128 generated tokens per measured request. Compare
exact token IDs in prompt order, independent of which slot finishes first.

```bash
export ROCBLAS_USE_HIPBLASLT=0
jq '.env.IK2_TEST_BLOCK_ONE = "1"' policy.json >block.json
for variant in policy block; do
    python tests/ik2_spec_sweep.py --engine "$DIAGNOSTIC" --draft "$DRAFT" \
        --preset "$variant.json" --width 8 --count 32 --repeat 1 \
        >"$variant.jsonl"
    python tests/ik2_repeat_compare.py "$variant.jsonl" "$variant.jsonl" --reference-load 1
done
python tests/ik2_repeat_compare.py policy.jsonl block.jsonl
```

Both runs used the same gfx1201 binary built against revision
`1a1e8e02` with the switch above. The first two numeric columns compare
each run to its own single-active output. The third compares the two
runs at the **same** load. Rates are aggregate, including prefill.

| Active | Ordinary vs 1 | Block vs 1 | Same load, across runs | Ordinary tok/s | Block tok/s |
|---:|---:|---:|---:|---:|---:|
| 1 | 32/32 | 32/32 | 16/32 | 89.00 | 83.21 |
| 2 | 16/32 | 32/32 | 32/32 | 85.08 | 84.77 |
| 4 | 16/32 | 32/32 | 32/32 | 91.54 | 91.36 |
| 8 | 16/32 | 32/32 | 32/32 | 99.18 | 98.90 |

The ordinary 2, 4 and 8 waves agreed with one another on every token.
The same 16 prompts changed at the same positions relative to solo
(first differences at generated tokens 56–122). Routing the lone row
through the block path removed all 48 observed sequence mismatches.
It also reduced one-active throughput by 6.5% in this single pass.
Small differences at the other loads are inconclusive. The 96 cross-load
comparisons reuse the same 32 prompts. These are short greedy prefixes,
not independent quality samples or a guarantee for other batch shapes,
sampling settings, contexts, backends or the dedicated one-slot server.

### Isolating the small projections

A separate graph-disabled diagnostic ran seven variants on the first
eight prompts (56 solo requests). At each request's **first** width-one
step, copy these FP32 buffers after their producer on each of 48 visits:
normalized input, projected query before clipping, sink, convolved K/V,
gated attention output, residual after the output projection and
post-expert hidden state. Compare against the one-row block run.
At visit 0 the query, relative projection, gate and convolved K/V
matched. Ignore the raw K/V slices of the fused projection buffer:
`mv_q8p_row` skips the store to `y[row]` when `mv_conv_row` handles it.

On all eight prompts the first measured difference was the attention
sink at visit 0. Per-prompt maximum absolute differences ranged from
9.54e-7 to 1.43e-6 for the sink, 1.19e-7 to 2.98e-7 for attention,
2.38e-7 to 5.96e-7 for the residual and 3.10e-6 to 2.10e-5 after
the experts. These are differences between paths, not errors relative
to a higher precision reference.

| Width-one implementation | First differing buffer vs block (all eight) | Exact 128-token outputs vs block |
|---|---|---:|
| Ordinary token path | Sink, visit 0 | 2/8 |
| Block with per-row attention | None captured | 8/8 |
| Token with row-based sink only | Post-expert state, visit 0 | 3/8 |
| Token with row-based router only | Sink, visit 0 | 2/8 |
| Token with row-based sink and router | Convolved K, visit 5 | 8/8 |
| Token with row-based sink, router and dynamic K/V projections | None captured | 8/8 |

To reproduce the controls in `ik2_decode.cu`, for the block control
disable `use_batch` in `sequence_attention` only at T=1. For the token
controls retain `fast_token_launches` and substitute the corresponding
`k::mv_f16_rows` calls from the sequence path with T=1, input stride C
and output stride equal to the projection's row count:

- Recompute `Ly.sink16` from `W.xq` into `W.sink` before
  `decode_attention`, clearing `sink_after_projection`.
- Replace the `Ly.router16` product before `route_token`.
- On non-sliding visits recompute `Ly.sc_k_dyn16` and `Ly.sc_v_dyn16`
  from `W.xk` and `W.xv` into `kd_p` and `vd_p` before convolution.

The fused token projection uses `rdna3_f16_dot_2304` in
`ik2_matmul_kernels.cu`. Each lane accumulates elements 32 apart.
The aligned `mv_f16_rows_vec_kernel` groups four adjacent elements
per lane with a different FMA order. Floating-point sums can differ
even with identical weights and inputs. Matching the projection paths
removed the observed differences without switching the entire token
step to block execution. This isolates a numerical mechanism on this
profile. It does not show slot contamination or establish which answer
is better. A narrower production fix would need graph-enabled validation
on the larger corpus and throughput measurements. No diagnostic dispatch
or projection override ships with this investigation.

## Matching single-row projections on gfx1201

`IK2_DECODE_PROJ=2` selects row-ordered FP16 products on the R9700.
Mode 1 retains the existing fused projections. The ordinary presets
keep mode 1. Set the mode before starting the process so graph capture
and replay use the same kernels.

In the Q8 projection kernel, each aligned FP16 side job now has the
option to use the same inlined accumulation as a verification row.
This covers the attention sink and both dynamic K/V projections.
It preserves the fused launch and Q8 row calculation. The router and
unfused dynamic projections use `mv_f16_rows` with T=1. These products
take precedence over `IK2_F16_MV` at K=2304 and N=32 or 128 in mode 2
on gfx1201. The other HIP targets keep the earlier fused implementation.
The option has no CUDA dispatch.

### Reproduce the comparison

Run the HIP projection test on the card. It compares all three side
jobs and both small matrix sizes, bit for bit, against the fourth row
of a seven-row product. The numerical references for the Q8 and FP16
products run alongside these checks.

```bash
cmake --build build-ik2 --target tintero ik2_kernels_test
ctest --test-dir build-ik2 -R '^ik2_projection_parity$' --output-on-failure
```

Use the same target-only `policy.json` as in the controller tests.
The native sweep sets the slot count and forces greedy sampling.
Keep the default HIP graphs enabled and use the same executable for
both modes. With one slot the server uses its dedicated decode loop.
With eight slots the server runs waves of 1, 2, 4 and 8 requests.

```bash
export ROCBLAS_USE_HIPBLASLT=0
jq '.env.IK2_DECODE_PROJ = "2"' policy.json >rows.json
run_projections() {
    local tag=$1 profile=$2 slots=$3 count=$4 passes=$5
    python tests/ik2_spec_sweep.py --engine build-ik2/tintero --draft "$DRAFT" \
        --preset "$profile" --width "$slots" --count "$count" --repeat "$passes" \
        >"$tag.jsonl" 2>"$tag.log"
}
run_projections rows rows.json 8 32 1
run_projections control policy.json 8 32 1
python tests/ik2_repeat_compare.py control.jsonl control.jsonl --reference-load 1
python tests/ik2_repeat_compare.py rows.jsonl rows.jsonl --reference-load 1
python tests/ik2_repeat_compare.py control.jsonl rows.jsonl
run_projections solo_control policy.json 1 8 3
run_projections solo_rows rows.json 1 8 3
python tests/ik2_repeat_compare.py solo_control.jsonl solo_rows.jsonl
```

### Eight-slot results

The R9700 ran Inkling-2-Mini IQ4_NL with FP8 KV, DFlash2 probe 2,
the deterministic controller, hipBLASLt off and HIP graphs on.
The order was previous binary (mode 1), updated binary (mode 2),
then updated binary (mode 1). The updated binary's SHA-256 was
`f59786f9d01f0b2e4ec64bfbe1edab03d7380ae6e6d7586c8fa115255e4d33b9`.
Each process ran a single sweep of the same 32 prompts at each load,
128 generated tokens each, after a warmup wave. Rates include prefill
and exclude model load. Deltas compare modes on the **same binary**.

| Active | Previous tok/s | Mode 1 tok/s | Mode 2 tok/s | Mode 2 vs 1 | Mode 1 exact vs solo | Mode 2 exact vs solo |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 89.14 | 88.99 | 88.51 | −0.54% | 32/32 | 32/32 |
| 2 | 85.34 | 85.15 | 85.14 | −0.02% | 16/32 | 32/32 |
| 4 | 91.93 | 91.67 | 91.46 | −0.22% | 16/32 | 32/32 |
| 8 | 99.28 | 99.11 | 99.23 | +0.12% | 16/32 | 32/32 |

Mode 1 matched the previous binary on all 128 continuations at the
corresponding loads. Mode 2 changed 16 solo continuations and preserved
every continuation at 2, 4 and 8 active requests. All three of these
waves matched the new solo output (96/96 comparisons on 32 prompts).
With one active request, median decode throughput excluding the first
token was 102.48 tok/s in mode 1 and 102.33 tok/s in mode 2.

This test did not reproduce the 6.5% solo cost of switching the entire
step to the block path. A single sweep cannot resolve sub-percent effects.
The outputs also change draft acceptance and the amount of work done.
These are end-to-end measurements, not isolated kernel timings.

### Dedicated single-slot results

Each mode used one fresh process and three timed passes over the same
eight prompts, with a warmup before each pass. The table reports mean
aggregate rate and the means of the per-pass median decode rate and
time to first token. The control ran first.

| Mode | Aggregate tok/s | Decode tok/s | TTFT ms |
|---|---:|---:|---:|
| 1 | 103.31 | 122.77 | 196.00 |
| 2 | 103.38 | 121.93 | 195.96 |

Mode 2 measured +0.07% aggregate and −0.68% decode. All eight prompts
repeated within each mode on every pass. Only two of eight matched
between modes per pass. In mode 2 just one of these eight matched the
corresponding 128-token output from the eight-slot server. Changing
server capacity is a different experiment from varying the number of
active requests on one server. This change addresses the latter.
There is no claim of improved quality, exact stochastic sampling or
parity across server implementations.

The [reproducibility preset](inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json)
opts into mode 2. Performance presets retain mode 1. The measurements
above isolate the projection option under controlled BLAS and controller
settings. They do not measure the total cost of changing from the
ordinary performance preset to the reproducibility preset.

The R9700 passed 20 checks in the focused projection run, including
five bitwise comparisons. The full HIP kernel suite passed 970 checks
with the default environment, 972 under the control and 975 with the
row-ordered projections. Both modified HIP translation units passed
syntax checks for gfx1100, gfx1151, gfx1200 and gfx1201. Only gfx1201
was tested on hardware.

## Dedicated and multi-slot DFlash2 verification on gfx1201

The number of **reserved slots** selects a different implementation.
To isolate it from concurrency, submit exactly one request at a time
to fresh servers. The comparison used revision `7ec8dfbf` on the R9700,
the same Inkling-2-Mini IQ4_NL model, FP8 KV, DFlash2, projection mode 2,
deterministic controller, hipBLASLt off and greedy sampling. Keep the
total context budget at 32,768 and use only short prompts that fit every
slot. These runs used the frozen 32 lesson prompts in the same order,
a 32-token warmup on the last lesson and 128 generated tokens per prompt.

### Reproduction

`--single-active` keeps the requested server width, including its native
request-ID protocol, while submitting waves of one. `--compare-slots`
permits differing server widths only when every pass has one active
request. The ordinary comparator still rejects different widths.
Use a fresh directory for captures because the engine appends records.

```bash
export ROCBLAS_USE_HIPBLASLT=0
dir=$(mktemp -d)
jq '.args |= (index("--draft") as $i | del(.[$i], .[$i+1]))' \
    docs/inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json >"$dir/base.json"
for slots in 1 8; do
    tag="$dir/slots$slots"
    jq --arg tag "$tag" '.env += {
        IK2_CAPTURE_ATTN_RESIDUALS: ($tag + ".attn"),
        IK2_CAPTURE_PREFILL_RESIDUALS: ($tag + ".layer")
    }' "$dir/base.json" >"$tag.json"
    python tests/ik2_spec_sweep.py --engine build-ik2/tintero --draft "$DRAFT" \
        --preset "$tag.json" --width "$slots" --single-active --count 32 \
        >"$tag.jsonl" 2>"$tag.log"
done
python tests/ik2_repeat_compare.py "$dir/slots1.jsonl" "$dir/slots8.jsonl" \
    --compare-slots --captures
```

With graphs enabled, both prefill captures matched bit for bit at all
48 visits for all 33 requests including warmup. These are the last prompt
token's attention and post-layer states. They do not cover the entire
KV cache. The first generated token always matched. Only **4/32**
continuations matched for all 128 tokens. Among the 28 disagreements
the first difference was at generated tokens 5–122, median 67.5
(one-based). The earlier eight-prompt dedicated run matched this one
on all eight prompts and the earlier eight-slot run matched all 32.

### Where verification diverges

In `ik2_decode.cu`, dedicated `spec_step` calls `fast_block` with the
window selected using draft confidence and suffix feedback. The ordinary
HIP block path calls `fast_block_launches` without `SequenceRows`. Its
planar Q8 products use `tile_rows` with FP16 inputs. Attention uses
the block kernels and the experts use grouped block products.
`ik2_batch_serve.cuh` instead passes sequence rows for multi-token
windows, even with one active slot. This path uses FP32 inputs to
`mv_q8p_sequences`, sequence attention and indexed expert products on
this profile. Projection mode 2 aligns the small FP16 products at
width one. It leaves these multi-token differences in place.

A temporary graph-disabled build kept the dedicated server, controller,
drafter, prompt order and rollback in place. For the alternative target
path, supply a sequence window of T consecutive positions, all in slot
zero. The ordinary dedicated control matched 32/32 dedicated production
outputs. Changing only target verification to the sequence path matched
**32/32** eight-slot outputs. The two servers can choose different
windows. Matching the target arithmetic was sufficient on these prompts.

For the first eight lessons, record row zero of the first verification
window before any rejected rows are rolled back. Both dedicated variants
used width eight, the same prompt position and anchor token 200001.
The normalized FP32 inputs matched at visit 0. The first captured
difference was the projected query before clipping (maximum absolute
difference 0.0008284). At the final head the maximum absolute difference
in raw logits ranged from 0.0329 to 0.2820 across the eight prompts.
These measure disagreement between implementations, not accuracy.

Starting from the sequence verifier, restore one dedicated operation
at a time on the same eight prompts. Each control ran in the same
diagnostic process with graphs disabled.

| Dedicated operation restored | First observed change at the first step | Exact 128-token outputs vs sequence |
|---|---|---:|
| Q8 input projections in attention | Projected query, visit 0 | 0/8 |
| Q8 attention output projection | Output projection, visit 0 | 0/8 |
| Grouped block experts | Combined expert output, visit 0 | 0/8 |
| Tiled vocabulary head | Logits only | 8/8 |

The tiled head changed logits on all eight first steps even though it
preserved the continuations. Aligning the query alone would leave other
independent sources of rounding differences. The measurements do not
establish a quality ranking or a sampling-distribution guarantee.

### Graph-enabled control

A separate HIP diagnostic binary tested the same two target paths
with graphs on and all tensor captures off. To reproduce it in a
test build of `ik2_decode.cu`:

1. In `block_init`, allocate and clear `g_blk.zero_slots` with
   `kBlockMax` integers when `g_taps && !g_sparse_decode` and the
   diagnostic switch is enabled. The ordinary HIP build leaves it null.
2. Keep the existing construction of `SequenceRows` in `fast_block`.
   Give each position its own `decode_bucket`. Bypass graph replay if
   the first and last row buckets differ. In the uniform case index
   `g_bgraph` by `rows.buckets.front()` for this path. Retain the
   original `attn_bkt` key for ordinary verification. Keep the switch
   fixed for a process so the two paths cannot share a captured graph.
3. Run the same executable twice with `--width 1 --single-active --count 32`.
   Start with the sequence path and then run the ordinary control. Use
   the base preset without capture paths. Set the test switch in the
   preset because the sweep removes inherited `IK2_*` variables.

Only short, uniform-bucket windows were exercised. This was an
experiment on the R9700 with a single active request and no sparse
attention or adapters. The test switch is absent from the shipped
engine.

| Dedicated server, one active | Exact vs eight slots | Aggregate tok/s | Median decode tok/s | Median first token (ms) |
|---|---:|---:|---:|---:|
| Ordinary verifier | 4/32 | 106.41 | 127.37 | 195.78 |
| Sequence verifier | 32/32 | 95.46 | 110.87 | 196.33 |

The ordinary verifier matched all 32 dedicated production continuations.
Switching to sequence verification cost 10.3% in aggregate throughput
including prefill and 13.0% in median decode throughput. These are
one-pass, end-to-end results including changes to draft acceptance.
They do not isolate kernel latency. Keep the dedicated fast path and
the existing performance presets unchanged.

### Repeating the eight-slot result without a test build

With the original `7ec8dfbf` production binary and projection mode 2,
reserving two slots also matched **32/32** eight-slot continuations
with one active request. This uncaptured run measured 88.61 aggregate
tok/s and 102.47 median decode tok/s. It still uses the multi-slot
request-ID protocol. With a total context budget of 32,768, two slots
allow 16,384 positions per slot and eight allow 4,096. A dedicated
server keeps all 32,768 positions. Choose the same server configuration
for regression checks wherever possible.

```bash
python tests/ik2_spec_sweep.py --engine build-ik2/tintero --draft "$DRAFT" \
    --preset "$dir/base.json" --width 2 --single-active --count 32 \
    >"$dir/slots2.jsonl" 2>"$dir/slots2.log"
python tests/ik2_repeat_compare.py "$dir/slots2.jsonl" "$dir/slots8.jsonl" --compare-slots
```

These comparisons cover short greedy prefixes. They do not establish
parity for longer contexts, other checkpoints, stochastic sampling,
or two and eight requests running simultaneously.

## FP32 input Q8 sequence verification on gfx1201

The R9700 now shares each planar Q8 load across a complete group of
FP32 inputs. For K = 2,304 or 3,072 the kernel unrolls three of the
18 or 24 Wave32 steps at a time. Each lane still computes four products,
applies the scale to their sum and accumulates in the original order.
The wave reduction is unchanged. No input is rounded to FP16.

The HIP dispatcher picks the largest exact divisor from eight down
to three, and a two-row tile for two inputs. A batch of 28 uses four
groups of seven. A single row, unmatched batches such as 11 or 22,
other K values and other devices retain the four-row bounds-checked
kernel. Every path uses one launch, including projections into a
slice of a padded output. This change targets sequence verification.
It leaves prefill and the dedicated FP16 verifier alone.

### Selecting the verifier

A server with multiple slots already uses the sequence path. To use
it with a single slot, add `IK2_DRAFT_SEQUENCE_VERIFY=1` to the
environment of the [greedy reproducibility preset](inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json)
and restart. The switch is off by default. It requires resident DFlash2,
planar Q8 projections and head, block verification, gfx1201 and dense
decode. A dedicated server retains its full context budget and protocol.
It maps every position of the window to KV slot zero.

The graph cache uses the sequence attention depth bucket when every
position in the window has the same bucket. A window that crosses a
boundary runs eagerly. The verifier is fixed at startup so the same
graph entry cannot alternate between the two implementations.

### Reproducing the R9700 comparison

Use the same model, drafter and slot budget as in the previous section.
Set `DRAFT` to the DFlash2 weights. The sweep reads its environment
from the preset and supplies `--draft` separately. The focused HIP test
compares 18 batch sizes at each K against generic single rows, including
a one-float output offset, padding and a guard row.

```bash
cmake --build build-ik2 --target tintero ik2_kernels_test
ctest --test-dir build-ik2 -R '^ik2_projection_parity$' --output-on-failure
dir=$(mktemp -d)
jq '.args |= (index("--draft") as $i | del(.[$i], .[$i+1]))' \
    docs/inkling2-mini/ik2-mini-gfx1201-dflash2-repro.json >"$dir/base.json"
jq '.env.IK2_DRAFT_SEQUENCE_VERIFY = "1"' "$dir/base.json" >"$dir/sequence.json"
for profile in base sequence; do
    python tests/ik2_spec_sweep.py --engine build-ik2/tintero --draft "$DRAFT" \
        --preset "$dir/$profile.json" --width 1 --single-active --count 32 --repeat 2 \
        >"$dir/$profile.jsonl" 2>"$dir/$profile.log"
done
python tests/ik2_spec_sweep.py --engine build-ik2/tintero --draft "$DRAFT" \
    --preset "$dir/base.json" --width 8 --count 32 >"$dir/multi.jsonl" 2>"$dir/multi.log"
python tests/ik2_repeat_compare.py "$dir/multi.jsonl" "$dir/multi.jsonl" --reference-load 1
jq -c 'select(.concurrency == 1)' "$dir/multi.jsonl" >"$dir/solo.jsonl"
for profile in base sequence; do
    head -n 1 "$dir/$profile.jsonl" >"$dir/first.jsonl"
    python tests/ik2_repeat_compare.py "$dir/first.jsonl" "$dir/solo.jsonl" --compare-slots
done
```

### Kernel measurements

HIP event medians in microseconds on the Radeon AI PRO R9700. The
same harness linked against the previous and optimized kernel archives,
in that order. Each shape used fixed synthetic weights and inputs,
five warmup launches and five timed intervals. At T = 4 and 8 each
interval contained 80 launches for attention and four for the output
head. Repeated launches can reuse cached weights. Output checksums
matched for all five shapes at T = 2 through 8, 14, 28 and 56.

| Projection (N × K) | T = 4 previous | T = 4 optimized | T = 8 previous | T = 8 optimized |
|---|---:|---:|---:|---:|
| Sliding (8,576 × 2,304) | 55.62 | 27.42 | 101.25 | 55.10 |
| Full (6,528 × 2,304) | 46.24 | 19.79 | 82.10 | 43.65 |
| K or V (1,024 × 2,304) | 16.14 | 7.39 | 28.39 | 9.53 |
| Attention output (2,304 × 3,072) | 35.03 | 12.13 | 54.63 | 21.28 |
| Vocabulary (201,024 × 2,304) | 1,241.30 | 812.52 | 2,371.19 | 1,343.68 |

### Isolating the kernel change

First repeat the graph-enabled diagnostic above, linking the same decoder
object with the old kernel archive and then with the archive from
`3fb29a83`. Preserve the archive member order. Use two passes of
32 prompts per executable, 128 generated tokens each, 32 warmup tokens
before each pass and one active request. Rates and first-token latency
below are medians of the two pass summaries. Verification time is total
DFlash2 `verify_ms` divided by its round count, excluding warmup and
adaptive suffix rounds.

| Sequence verifier | Aggregate tok/s | Median decode tok/s | Median first token (ms) | Verification ms/round |
|---|---:|---:|---:|---:|
| Previous | 95.52 | 110.91 | 196.02 | 23.18 |
| Fixed Q8 tiles | 106.31 | 125.61 | 195.68 | 19.51 |

All 64 paired continuations matched token for token (8,192 generated
IDs). The per-request proposal, acceptance and rejection counts also
matched. Both versions ran 1,164 DFlash2 rounds per pass. The measured
gain was 11.3% aggregate and 13.3% in median decode, with 15.8% less
time per verification round. This comparison keeps the verifier fixed.
Switching between the dedicated FP16 and sequence verifiers can still
change the continuation.

### Production server results

The final executable ran with the sequence option enabled, then eight
reserved slots and then the dedicated control. All used projection mode
2, adaptive DFlash2 with probe 2, the deterministic controller, FP8 KV,
greedy sampling and hipBLASLt off. Each dedicated run used two passes
of the same 32 prompts. Rates include prefill in the aggregate column.
The last column counts 128-token continuations matching the eight-slot
server with one active request.

| Dedicated verifier | Aggregate tok/s | Median decode tok/s | Median first token (ms) | Exact per pass |
|---|---:|---:|---:|---:|
| Ordinary, switch off | 106.42 | 127.64 | 195.44 | 4/32 |
| Sequence, switch on | 106.16 | 125.40 | 195.79 | 32/32 |

The measured gap is 0.24% aggregate and 1.76% in median decode.
Two passes do not resolve a difference this small reliably. Both
dedicated modes repeated all 32 of their own results. The sequence
option also reproduced all 64 continuations from the previous diagnostic.

On the eight-slot server, compare one timed pass per load with the
saved mode 2 sweep from `7ec8dfbf` on this card, using the same inputs
and generation limit. These runs took place in different sessions.
Decode is per request. Aggregate throughput counts all requests.

| Active | Previous aggregate | New aggregate | Change | Previous decode | New decode | Exact vs previous |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 88.51 | 99.87 | +12.84% | 102.33 | 117.92 | 32/32 |
| 2 | 85.14 | 98.71 | +15.95% | 50.98 | 61.02 | 32/32 |
| 4 | 91.46 | 105.70 | +15.57% | 28.03 | 32.82 | 32/32 |
| 8 | 99.23 | 114.13 | +15.02% | 15.54 | 18.24 | 32/32 |

All four loads also produced the same 32 continuations as the dedicated
sequence verifier. These comparisons cover the greedy reproducibility
settings above. They do not measure output quality, equivalence under
stochastic sampling or a prefill speedup.

### Attention bucket checks

As a separate check, generate 64 greedy tokens from contiguous slices
of `data/bench-corpus/prompt_8k.txt`, encoded with special-token parsing
off. Compare the dedicated sequence verifier with target graphs enabled
and disabled (`IK2_GRAPH=0`). The six (offset, length) pairs in tokens
were (0, 1023), (173, 1024), (346, 8191), (519, 8192), (692, 1021) and
(865, 8189). All six continuations matched. The eight-slot server
also matched the dedicated eager verifier at (0, 1023), (173, 1024)
and (346, 1021). At this context budget the eight-slot server cannot
exercise the 8,192 boundary. These are spot checks around two changes
in attention depth, with one active request.

The focused HIP projection test passed 56 checks, including 36 new
bitwise comparisons. The full HIP suite passed 1,006 checks with default
settings, 1,008 with the control preset and 1,011 with projection mode 2.
All four changed HIP translation units passed syntax checks for gfx1100,
gfx1151, gfx1200 and gfx1201. Only gfx1201 was exercised on hardware.
