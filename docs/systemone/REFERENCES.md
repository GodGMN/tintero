# System One — official references, pinned fixtures and accepted decisions

This document records the **accepted reference decisions** for System One
differential testing. Detailed historical runs, superseded candidates and
intermediate measurements are retained in the appendix. The design and
milestones live in [DESIGN.md](DESIGN.md); native acceptance results are in
[M04.md](M04.md), [Q4KM.md](Q4KM.md) and [SCORE.md](SCORE.md).

The pinned sources are test oracles only; they are never used for Tintero
inference. Work is confined to `tools/systemone/`, `tests/fixtures/systemone/`
and docs.

## 1. Official oracle definitions (accepted)

The two official references are:

- **PyTorch BF16**: `decider-ai` `Decider(<hf dir>)` using
  `_system_one_items` + `DecisionModel.slot_logits` + `assemble`, with the
  pinned config temperatures/isolation.
- **GGUF**: `decider-ai` `GGUFEngine` with `n_seq_max=1` (one prompt per
  `llama_decode`, memory cleared between decodes) and the same planner/readout.

The pinned `decide_gguf.py` is **not** an equivalent oracle: it is a standalone
Choice-only script (all questions packed in one row, Choice temperature,
`max_ctx_tokens=1536`). `ref_decider.py --backend decide_gguf` remains only an
optional literal cross-check of Choice-only cases.

Every oracle record carries a `provenance` block (oracle, model/config/tokenizer
hashes, decider-ai/llama.cpp/torch/transformers versions, device, dtype);
native records are re-stamped with their own fresh provenance by
`tools/systemone/native_records.py` (engine, commit, device, backend, native
model file/hash, config hash, template source).

## 2. Pinned inputs

- `decider-ai` source: `Mapika/decider`, commit
  `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc` (2026-10-20, editable install
  `decider-ai 1.10.0`), local clone `/mnt/pny/Modelos/systemone-ref/decider-src`.
- PyTorch `Mapika/decider-2b` v12 revision
  `7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3`,
  directory `/mnt/pny/Modelos/decider-2b-hf-7614a6c7/`; config sha256
  `bbe0f382362b23a5ab9115e23d01a1b0511bf334c9355092a3b4d2ea0ddb5e1d`.
- GGUF `Mapika/decider-2b-GGUF` v12 revision
  `0df001b8fe4e5298c5dd45d875d3795fcdaea0ab`,
  directory `/mnt/pny/Modelos/decider-2b-v12/`:
  - `decider-2b-v12-Q8_0.gguf`: `b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27` (2,012,012,064 bytes)
  - `decider-2b-v12-Q4_K_M.gguf`: `e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340` (1,274,396,192 bytes)
  - `decider-2b-v12-BF16.gguf`: `4b5682b1d2b94da5b88692862824e9c3cefae4ac0c83a20bfe40762173e41d7d` (3,775,708,704 bytes)
  - tokenizer sha256 `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523`;
    config sha256 `bbe0f382...` (byte-identical to PyTorch v12).
- Reference environment: `/mnt/pny/Modelos/systemone-ref/venv-ref`
  (Python 3.12.3, torch 2.16.0+cpu, decider-ai 91b6fa9b,
  llama_cpp_python 0.3.36 vendoring llama.cpp `0c1e5709...`,
  transformers/gguf/numpy). Oracle runs are CPU-only unless a section says GPU.
- Server/smoke environment: `/mnt/pny/Modelos/systemone-ref/venv-m02a-clean`
  (clean CI requirements, numpy 2.6.0, no pyarrow).

## 3. Pinned fixtures (accepted)

All under `tests/fixtures/systemone/`; JSONL fixtures are marked
`linguist-generated` in `.gitattributes`.

| fixture | contents |
| --- | --- |
| `cases-v1.jsonl` (1.2 MB) | 512 pure `/v1/systemone` requests, seed 20261020, sha256 `975aeada4228041748a15ec4ad61815d2c62f17a1bc2ae184de79de9928d57f5` |
| `cases-v1-subset.json` | 128-case index subset (203 rows, 65,274 tokens) for Q8_0 comparisons |
| `cases-v1-options.jsonl` (152 KB) | 64 cases for multi-slot/truncation options (61 `independent:false`, 8 truncation cases), 76 rows |
| `cases-v1-decide-gguf.json` | 20 Choice-only indices (state <= 1536 tokens) for the `decide_gguf.py` cross-check |
| `cases-teacher-v1.jsonl` (873 KB) | 1,500 teacher requests (500/type, seed 20261020), sha256 `899a544d0cd8a363b0a0d652557298b6bf5d0ea5683b5d386c02fb84260594fb` |
| `cases-teacher-v1-golds.jsonl` | 1,500 gold sidecar lines |
| `cases-teacher-v1-manifest.json` | strata quotas/filter counts (`skipped_total: 0`) |
| `cases-teacher-v1-subset900.json`, `cases-teacher-v1-subset300.json` | deterministic teacher slices (300/type and 100/type) |
| `configs/decider_config-v11.json`, `configs/decider_config-v12.json` | config snapshots (v12 is used; v11 historical) |
| `gate-profiles.json` | pinned `design-v1`, `calibrated-v2` (acceptance, sha `8084b970...`), rejected `calibrated-v3` |
| `dequant-oracles.json` | pinned Q4_K_M -> dequantized-F32 oracle mapping (sha `e61055c8...`) |
| `diff-selftest-ref.jsonl`, `diff-selftest-slot-minus1.jsonl` | gate self-test fixtures |

Teacher risk note: `teacher_data` is **not** held out (it is the repository's
teacher-written data, likely in or near the training mixture), and 27/500
teacher choice cases contain the gold option name verbatim in the state.

## 4. Accepted decisions

1. **Acceptance profile: `calibrated-v2`** (canonical sha
   `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`).
   `design-v1` is reference only. `calibrated-v3` is **rejected** and kept
   pinned solely for historical reproducibility.
2. **Gate semantics (`tools/systemone/diff.py`):** strict validation with no
   silent drops; identity/provenance checks; distributions and served answers
   bound to logits; `--gate` requires an explicit profile; `--allow-partial`
   and `--allow-cross-model` are report-only and refused under `--gate`.
3. **Model comparison:** Q8_0 is the preferred reference configuration.
   Engine fidelity and quantization quality are separate concerns.
   - **Q8_0** is accepted against the GGUF oracle under `calibrated-v2`.
   - **Q4_K_M is supported and accepted against the pinned dequantized-F32
     oracle on both SYCL B50 and HIP R9700 under `calibrated-v2`**. Its quality
     cost against Q8_0 (89.1%/88.8%/97.7% agreement on cases-v1/options/
     teacher300) is reported separately; passing the dequant gate proves
     arithmetic on Q4_K_M weights, not Q8_0-equivalent quality.
4. **Native records** are produced through the real HTTP endpoint or native
   backend and carry fresh native provenance; oracle/dtype/device fields are
   not inherited.
5. **Config v12** is the pinned Decider config; the v11/v12 discrepancy is
   historical (appendix A.3). The adapter follows the official v12 behaviour.

## 5. Deliverables and commands

- `tools/systemone/cases.py` — deterministic generator for cases-v1,
  options and subset fixtures (`SEED=20261020`, `OPTIONS_SEED=20261021`).
- `tools/systemone/cases_teacher.py` — stratified teacher fixture generator
  from pinned `teacher_data/` (500/type) and the subset slices.
- `tools/systemone/ref_decider.py` — oracle runner (`torch`, `gguf`,
  `decide_gguf`), with provenance and `--verify`.
- `tools/systemone/diff.py` + `tools/systemone/gate_selftest.py` — strict
  differential gate and self-test; `test_diff.py` covers validation, binding,
  perturbations, profiles and dequant mappings.
- `tools/systemone/backfill_candidate_ids.py` — backfills `candidate_ids`
  without touching logits, fingerprinting protected fields before/after replace.
- `tools/systemone/noise_envelope.py` — llama.cpp noise-envelope rescorer
  (CPU/GPU variants, model-sha check, F16-dequant exemption).
- `tools/systemone/make_dequant_oracle.py` + `q4km_dequant_check.py` +
  `dequant_check.cpp` — deterministic dequantized-F32 oracle creation
  (bit-exact tensor check) and Q4_K_M dequantization verification.
- `tools/systemone/eval_gold.py`, `stats.py`, `config_ablation.py`,
  `labeled_teacher.py`, `stamp_provenance.py` — calibration/statistics and
  provenance utilities.
- `tools/systemone/test_diff.py` self-tests and the oracle commands below:

```sh
V=/mnt/pny/Modelos/systemone-ref/venv-ref/bin/python
PYTHONPATH=tools/systemone $V -m unittest discover -s tools/systemone -p "test_diff.py" -v
$V tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --label gguf-q8_0 --cases tests/fixtures/systemone/cases-v1.jsonl \
  --out "$OUT/gguf-q8_0-full.jsonl" --threads 24
$V tools/systemone/diff.py --ref "$OUT/gguf-q8_0-full.jsonl" \
  --test native="$OUT/native-q8_0.jsonl" --gate --profile calibrated-v2
```

## 6. Validation status

- `test_diff.py` passes all acceptance-gate, binding, profile, perturbation and
  dequant tests (see latest integration report for the exact test count/run).
- Native HIP R9700 and SYCL B50 evaluator results are in `M04.md` and
  `Q4KM.md`; B50/Docker/noise anchors are summarized in appendix A.

---

## Appendix A — historical record (superseded / reference only)

### A.1 Pinned oracle runs and fixture provenance

- `cases-v1` 128-case subset and options fixture were run with PyTorch BF16,
  GGUF Q8_0, Q4_K_M and BF16. The oracle records in `oracle-out/` are
  referenced by `test_diff.py` when present; missing external oracle outputs
  cause those tests to skip.
- Teacher selection by source: commands 263, routing_terse 118,
  routing_messages 137, custom_questions 982. Teacher stats: 1,500 cases,
  3,026 rows/slots, 392,654 prompt tokens, state tokens 5..312, max prompt row
  370, no truncation, no multi-slot rows.
- `--verify` smoke comparisons used cases 0,1,3,193,484 (cases-v1) and
  6,20,40,45,53 (options); both torch and GGUF passed the rounded answers
  comparison.
- The `decide_gguf.py` cross-check is Choice-only and not a gate.

### A.2 Acceptance gate rounds and rejected `calibrated-v3`

- Early gate work introduced strict alignment/identity/provenance checks and
  added perturbation tests (slot minus 1, malformed rows, nan/inf, bad dists,
  dishonest served answers). `calibrated-v2` remains unchanged.
- A `calibrated-v3` profile adding bias gates was proposed and **rejected**
  by the architect after AUDITOR/SENTINEL evidence; it stays pinned so old
  outputs remain reproducible, and `--gate --profile calibrated-v3` warns.
- Detail and exact perturbation tables are available from the historical
  commits (`feat/systemone-m04-hip` / `chore/systemone-references`).

### A.3 v11/v12 config discrepancy

- The Hub `/refs` API and `/revision/v11` resolve to slightly different
  commits, but all checked v11 commits carry the same `decider_config.json`
  (sha `6e4891f2754a1c18a10f8dadb0c04e439e7f79fab0333d56641491bd4a05e722`).
- v12 changed the config (including Noul temperature); the adapter follows
  v12 and the v11 snapshot is kept only for reproducibility.

### A.4 Noise envelope and SYCL B50 anchor (Round 4)

- CPU llama.cpp noise variants (`threads=8`, `ubatch=64`, `fa=off`) and the
  SYCL B50 build (`llama-sycl-0c1e5709`) were compared against the Q8_0 CPU
  oracle. Legitimate variants were checked under `calibrated-v2`; the SYCL
  build details and anchor results are preserved in the historical record and
  in `docs/INTEL.md`. The B50 build used explicit Level Zero selection,
  batching/reload workarounds and `fa=on`/`fa=off` checks.
- The SYCL noise anchor is report-only for gate calibration; acceptance of the
  Tintero SYCL backend is via native `SCORE` records.

### A.5 Q4_K_M diagnosis to accepted dequant-F32 oracle

- Initial comparisons against the raw llama.cpp Q4_K_M oracle showed a gap
  dominated by llama.cpp's quantized-activation (q8_K) arithmetic; an F16
  dequantized model reduced the gap, and the bit-exact dequantization check
  confirmed Tintero's Q4_K/Q6_K/F32 unpack paths match `gguf.quants.dequantize`.
- `calibrated-v2` was not calibrated for raw Q4_K_M; instead the architect
  accepted Q4_K_M against the **pinned dequantized-F32 oracle** (mapping sha
  `e61055c8...`), unchanged `calibrated-v2`. Native SYCL and HIP records pass
  all three datasets (cases-v1 677/677, options 260/260, teacher300 300/300).
- Full diagnosis and per-set tables: [Q4KM.md](Q4KM.md) and [M04.md](M04.md).
- Quality cost of Q4_K_M vs Q8_0 is reported separately (89.1%/88.8%/97.7%),
  with max raw Δlogit ~1.7–2.3; Q8_0 remains preferred.
