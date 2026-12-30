# Q4_K_M diagnosis (SO-M05b follow-up)

Status: **Q4_K_M IS supported and accepted** against the pinned
dequantized-F32 oracle on **both SYCL B50 and HIP R9700**, under the
unchanged `calibrated-v2` profile (sha256
`8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`).
Its quality cost against Q8_0 (89.1%/88.8%/97.7% agreement on
cases-v1/options/teacher300) is reported separately; **Q8_0 is the preferred
configuration**.  This document explains why the raw llama.cpp Q4_K_M oracle
was not used as the acceptance reference.  No gate threshold or profile was
changed.  Model files:
`decider-2b-v12-Q4_K_M.gguf` sha256 `e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340`
(162 Q4_K, 25 Q6_K and 133 F32 tensors, 320 total).

## 1. Exact dequantization check

Tintero's dequantized weights were exported for every element of every tensor in
the Q4_K_M file and compared bit-for-bit with gguf-py's
`gguf.quants.dequantize` (`gguf` from `venv-m02a-clean`).  Paths checked:

- **CPU scalar reference**: `qwen4::unpack<T>` (same decoder used by
  `--scalar-reference` and host fallback, compiled with `TINTERO_SYCL`).
- **SYCL device paths**: a test-only compilation of `src/sycl/projection.cpp`
  (`tools/systemone/dequant_check.cpp`) invoking the actual production helpers
  on the B50: `k_values<QUANT_Q4_K,false>` (unpacked dense), `pack_dense` +
  `k_values<QUANT_Q4_K,true>` (packed dense used with `--preload-projections`),
  `k_values<QUANT_Q6_K,false>` and `q6_block<8>` / `q6_dot` (Q6_K).
- **F32**: raw `memcpy`/`unpack<QUANT_F32>` (same bytes).

Tooling (test hook only; not added to any production target):

```sh
source /opt/intel/oneapi/setvars.sh
icpx -O2 -std=c++20 -fsycl -DTINTERO_SYCL=1 -Isrc \
  tools/systemone/dequant_check.cpp -o /tmp/m05b-dequant-check
flock /tmp/tintero-b50.lock env ONEAPI_DEVICE_SELECTOR=level_zero:gpu \
  /mnt/pny/Modelos/systemone-ref/venv-m02a-clean/bin/python \
  tools/systemone/q4km_dequant_check.py --helper /tmp/m05b-dequant-check \
  --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf \
  --helper-log /tmp/m05b-dequant-helper.log
```

Result (all 187 Q4_K/Q6_K tensors and all 133 F32 tensors, every element):

| quant | path | tensors | elements | max abs Δ | non-zero diffs | bit mismatches |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K | CPU scalar (`unpack`) | 162 | 1,093,795,840 | 0.0 | 0 | 0 |
| Q4_K | SYCL unpacked (`k_values<false>`) | 162 | 1,093,795,840 | 0.0 | 0 | 0 |
| Q4_K | SYCL packed (`pack_dense` + `k_values<true>`) | 162 | 1,093,795,840 | 0.0 | 0 | 0 |
| Q6_K | CPU scalar (`unpack`) | 25 | 787,480,576 | 0.0 | 0 | 0 |
| Q6_K | SYCL `k_values<Q6_K>` | 25 | 787,480,576 | 0.0 | 0 | 0 |
| Q6_K | SYCL `q6_block` accumulator | 25 | 787,480,576 | 0.0 | 0 | 10,657,258 (`+0` vs `-0` only) |
| F32 | CPU scalar (`unpack<F32>`) | 133 | 548,672 | 0.0 | 0 | 0 |

The `q6_block` bit differences are exclusively sign-of-zero normalization
(`got == 0 and ref == 0` at all 10,657,258 positions, `max |Δ| = 0`, 0 unequal
values); the `k_values<Q6_K>` path is bit-exact including signed zero.  No
dequantization bug was found.  (The model's tied Q6_K output head is the only
Q6_K tensor with a packed-output tile path; that path is a dot factorization
over the same Q6_K codes and is covered by the M05a parity/projection checks,
not a separate decoder.)

## 2. Activation-quantization hypothesis: F16 dequantized model

A Q4_K_M -> F16 copy was made with llama.cpp's own quantizer
(`llama_model_quantize`, `LLAMA_FTYPE_MOSTLY_F16`, `allow_requantize=True`):

- output: `/tmp/m05b-q4km-dequant/decider-2b-v12-Q4_K_M-f16.gguf`
- sha256 `914e1dc009214ceedec0550c4946408f3b064c9ac99f4a9a83b48d1da6611bfe`
- size 3,775,708,704 bytes (all 162 Q4_K and 25 Q6_K tensors converted to F16;
  133 F32 tensors kept F32).

Both backends were run on that same file for the 20 cases used by the Q8_0 noise
envelope: the 10 `cases-v1` indices `0,2,240,245,312,313,387,391,398,405` and
the 10 `cases-v1-options` indices `0,6,7,20,40,41,44,45,46,53`.

- llama.cpp CPU oracle: `ref_decider.py --backend gguf --gguf <f16> ...` from
  `chore/systemone-references` at `3949c94f`, venv `venv-ref`, threads 24;
- Tintero SYCL: `tools/systemone/native_records.py` with the SYCL engine
  (`--cache-mib 4096 --preload-projections --max-context 32768`, B50/Level Zero
  under `flock /tmp/tintero-b50.lock`);
- gate: `diff.py --gate --profile calibrated-v2` (same `3949c94f` tooling).

| dataset | rows/questions | centered p50 | centered p95 | centered max | tie-aware agree | noul max | Δp/q mean/p99 | gate |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| v1-10 (F16) | 28 / 17 | 0.000990 | 0.003638 | 0.004025 | 100% (17/17) | 0 | 9.876e-05 / 0.000327 | PASS |
| options-10 (F16) | 40 / 34 | 0.001725 | 0.005310 | 0.006269 | 100% (34/34) | 0.003976 | 0.000253 / 0.003204 | PASS |

For comparison, on the same 20 cases Tintero SYCL vs the Q8_0 oracle gives
centered p95/max `0.149966/0.171862` (v1-10) and `0.135755/0.147669`
(options-10), and vs the Q4_K_M oracle gives p95 up to `0.345`/`0.374` (full
subset/options runs).  On identical F16 weights the two backends agree to
p95 `0.004-0.005`, i.e. 40-80x closer, so the Q4_K_M gap is dominated by
llama.cpp's quantized-activation (q8_K) arithmetic on Q4_K_M weights, not by
Tintero's Q4_K/Q6_K dequantization or kernels.

## 3. Q4_K_M llama.cpp noise envelope

`noise_envelope.py` from `chore/systemone-references` at `3949c94f`
(`venv-ref`, CPU, `n_ctx=40960`, threads 24) was run on the Q4_K_M oracle for
the same 10+10 cases with variants `fa=off`, `ubatch=64`, and
`dequant-f16=/tmp/m05b-q4km-dequant/decider-2b-v12-Q4_K_M-f16.gguf`.

The existing `gguf-q4_k_m-subset.jsonl` covers only 5 of the 10 `cases-v1`
indices; the 10-case `cases-v1` Q4_K_M oracle was therefore produced with the
same `ref_decider.py --backend gguf --gguf ...Q4_K_M.gguf` (it matches the
existing subset file bit-for-bit on the 5 overlapping indices `2,245,391,398,405`,
max raw logit Δ = 0).

Gate results (`diff.py --gate --profile calibrated-v2`):

| dataset | variant | reference | centered p95 / max | noul max | margin >=0.3 | margin [0.1,0.3) | Δp/q mean / p99 | gate |
| --- | --- | --- | --- | ---: | --- | --- | --- | --- |
| v1-10 | fa=off | Q4_K_M oracle | 0.199364 / 0.325314 | 0.116330 | 13/13 | 0 misses | 0.004895 / 0.019233 | PASS |
| v1-10 | ubatch=64 | Q4_K_M oracle | 0.165222 / 0.185631 | 0.154242 | 13/13 | 0 misses | 0.003758 / 0.014856 | PASS |
| options-10 | fa=off | Q4_K_M oracle | 0.314603 / 0.421820 | 0.214327 | 30/30 | 0 misses | 0.010933 / 0.088789 | FAIL (p95; Δp mean; Δp p99) |
| options-10 | ubatch=64 | Q4_K_M oracle | 0.227541 / 0.330825 | 0.172935 | 30/30 | 0 misses | 0.002390 / 0.022104 | FAIL (p95) |
| v1-10 | dequant-f16 | F16 dequant oracle | 0.000000 / 0.000000 | 0 | 13/13 | 0 misses | 1.355e-08 / 5.721e-08 | PASS |
| options-10 | dequant-f16 | F16 dequant oracle | 0.000000 / 0.000000 | 0 | 30/30 | 0 misses | 1.340e-08 / 5.925e-08 | PASS |

Notes:
- `fa=off` and `ubatch=64` use the Q4_K_M base model and its provenance sha256
  matches the Q4_K_M oracle reference; strict `--gate` therefore applies directly.
- The `dequant-f16` variant intentionally records its own F16 model sha256;
  strict gate was applied against the llama.cpp F16 reference (`ref_decider.py`
  on the same F16 file, same 20 cases), where it is bit-identical in logits.
  Its report-only cross-model distance to the Q4_K_M oracle is centered p95/max
  `0.210941 / 0.225109` (v1-10) and `0.373765 / 0.434206` (options-10)
  (`diff.py --allow-cross-model`, not a gate).
- All variants have 0 tie-break violations; `options-10` `fa=off` also has
  noul max 0.214327 (<= 0.3) and `ubatch=64` keeps Δp/q mean/p99 below the
  calibrated-v2 limits, but both fail the centered p95 <= 0.2 threshold.

## 4. Conclusion

1. **Tintero's Q4_K_M path is not wrong**: every Q4_K, Q6_K and F32 weight in
   the pinned Q4_K_M GGUF matches gguf-py bit-for-bit in the CPU scalar
   reference and in the SYCL unpacked/packed paths (only sign-of-zero in the
   test's `q6_block` accumulator extraction; `max |Δ| = 0`).
2. **The Q4_K_M gap to the llama.cpp oracle is activation quantization**:
   with both backends running on the same F16-dequantized Q4_K_M weights, the
   Q4_K_M-specific gap disappears (`p95 0.004-0.005`, 100% decisions, vs
   `p95 0.345/0.374` on raw Q4_K_M logits against the Q4_K_M oracle).
3. **`calibrated-v2` is not calibrated for raw Q4_K_M**: llama.cpp's own
   legitimate CPU `fa=off` and `ubatch=64` variants fail `calibrated-v2` on the
   10 `options` cases (centered p95 `0.3146` and `0.2275` > 0.2; `fa=off` also
   exceeds Δp/q mean/p99).  `cases-v1` 10-case variants pass but `fa=off` is
   close to the p95 limit (`0.1994`).  Therefore the raw Q4_K_M gate failures
   are an oracle/activation-quantization and profile-calibration issue, not a
   SO-M05b SYCL SCORE bug.
4. **Accepted resolution**: Q4_K_M is accepted against the pinned
   dequantized-F32 oracle under unchanged `calibrated-v2` on both SYCL B50
   and HIP R9700 (see `REFERENCES.md` §4/§A.5 and `M04.md`).  Its quality cost
   against Q8_0 is reported separately, and Q8_0 remains the preferred
   configuration.  Native Q4_K_M vs Q8_0 agreement is 89.1%/88.8%/97.7% on
   cases-v1/options/teacher300.
