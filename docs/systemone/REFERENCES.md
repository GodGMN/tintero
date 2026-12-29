# System One — official reference oracles, pinned fixtures and config findings

This file records the pinned sources, environment, oracle runs and the v11/v12 config
discrepancy analysis for differential testing of the native Decider 2B implementation
(`docs/systemone/DESIGN.md` §§1, 2.5, 2.6, 5).

Everything here was run on this machine (Ryzen 9 9900X, 30 GiB RAM, CPU-only oracle runs;
R9700/B50 not used). The pinned sources are only used as test oracles, never in Tintero
inference. No pre-existing repository file was modified; work is under `tools/systemone/`,
`tests/fixtures/systemone/` and this document.

**Oracle naming (important).** The two official oracles are:
- PyTorch BF16: `decider-ai` `Decider(<hf dir>)` using `_system_one_items` (state-first,
  config `isolated_levels`, requested `independent`) + `DecisionModel.slot_logits` + `assemble`.
- GGUF: `decider-ai` `GGUFEngine` with `n_seq_max=1` (one prompt per `llama_decode`, memory
  cleared between decodes) + the same `_system_one_items` planner/`assemble` readout and the
  same config temperatures/isolation.

The GGUF oracle is **not** `decide_gguf.py`-equivalent. The pinned `decide_gguf.py` is a
standalone Choice-only script: it reads every question as Choice at the Choice temperature,
packs all questions in one prompt row, and uses `max_ctx_tokens=1536` (GGUF README lines
19-20); it does not implement Score/Noul/isolated or `system_one` text/JSON rendering. A
separate optional `ref_decider.py --backend decide_gguf` mode literally runs the pinned
`decide_gguf.py` on choice-only cases as an extra cross-check (§8).

## 1. Pinned inputs

### 1.1 decider-ai source

- Repository: `Mapika/decider` (PyPI name `decider-ai`), local read-only clone at
  `/mnt/pny/Modelos/systemone-ref/decider-src`
- Commit: `91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc` (2026-10-20; installed editable as
  `decider-ai 1.10.0`)
- Pinned files used by the oracles: `decider/prompt.py`, `decider/systemone.py`,
  `decider/temperature.py`, `decider/infer.py`, `decider/engine_gguf.py`, `decider/model.py`,
  `decider/calibrate.py`.

### 1.2 Mapika/decider-2b (PyTorch weights) — v12 revision

The Hub repo has no `v12` tag; `main` is the v12 release:

- **Pinned revision:** `7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3`
  (`decider-2b v12: text and image decisions (vision/), Noul T 0.05; v11 under tag v11`,
  2026-10-20T12:13:06Z)
- Download directory: `/mnt/pny/Modelos/decider-2b-hf-7614a6c7/` (`REVISION`, `SHA256SUMS`)
- SHA256 of every snapshot file:

| file | sha256 |
| --- | --- |
| `.gitattributes` | `34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930` |
| `README.md` | `ef48857e1de19444845090ed3253da6a9557ddfa98fa6434ca738948c7b84bbb` |
| `chat_template.jinja` | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |
| `config.json` | `6cb8daca9fb653c61485ff7452fc068bacd5c27cbee659ecd24b47186b0d1b52` |
| `decider_config.json` | `bbe0f382362b23a5ab9115e23d01a1b0511bf334c9355092a3b4d2ea0ddb5e1d` |
| `generation_config.json` | `62153eb6c69f2e1f426beaa8002b7186437e949c7588167085df14e10e9c0a73` |
| `model.safetensors` | `1265b014ce710ef219eb137792705bc0e15a59f1c68460cf26394ae5416876e1` |
| `tokenizer.json` | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `tokenizer_config.json` | `171ecbe7ddae98d11840698f7df2b8d5b4722139db0f0620d3bbf429bd656250` |
| `vision/chat_template.jinja` | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |
| `vision/config.json` | `1eb0581a3232412f874acbeb2725292a22be2feebdce04b15363f4255464c07e` |
| `vision/processor_config.json` | `9ad79dcc3fc51f5eaa519b43adcb3ff5b748a5a0af959237ad7b68b710b9e041` |
| `vision/tokenizer_config.json` | `171ecbe7ddae98d11840698f7df2b8d5b4722139db0f0620d3bbf429bd656250` |
| `vision/tokenizer.json` | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `vision/visual.safetensors` | `bf7a6edb1196c9478f63736079aef71d4b0faa98c3c37fcc09f0239cc53d1c97` |

The text oracle uses the root files; `vision/` was downloaded for completeness (the v12 config
sets `"images": true`; fixture cases are text/JSON only).

### 1.3 Mapika/decider-2b-GGUF — v12 revision

- **Pinned revision:** `0df001b8fe4e5298c5dd45d875d3795fcdaea0ab`
  (`decider-2b v12 GGUF (Q4_K_M, Q8_0, BF16); v11 files under tag v11`, 2026-10-20T12:14:46Z)
- Local directory: `/mnt/pny/Modelos/decider-2b-v12/` (hashes re-checked here)

| file | size | sha256 |
| --- | ---: | --- |
| `decider-2b-v12-Q8_0.gguf` | 2,012,012,064 | `b89b9bed14dc889075de93136e9a9e3cd859c26b008bfb4bb0211ca0d7357c27` |
| `decider-2b-v12-Q4_K_M.gguf` | 1,274,396,192 | `e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340` |
| `decider-2b-v12-BF16.gguf` | 3,775,708,704 | `4b5682b1d2b94da5b88692862824e9c3cefae4ac0c83a20bfe40762173e41d7d` |
| `tokenizer.json` | 19,989,325 | `06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523` |
| `tokenizer_config.json` | 1,127 | `171ecbe7ddae98d11840698f7df2b8d5b4722139db0f0620d3bbf429bd656250` |
| `decider_config.json` | 1,868 | `bbe0f382362b23a5ab9115e23d01a1b0511bf334c9355092a3b4d2ea0ddb5e1d` |
| `decide_gguf.py` | 4,388 | `4ffa98594433a2cf48b5f2d30f40f3716aad8672a7d636d720c4e936e6749143` |
| `README.md` | 5,772 | `4fa97eaf52f6cd051b3a07edfe7b7508b74c38795efab60888b6fe7a2b0e5721` |
| `chat_template.jinja` | 7,755 | `273d8e0e683b885071fb17e08d71e5f2a5ddfb5309756181681de4f5a1822d80` |

Tokenizer and config are byte-identical to PyTorch v12. The GGUF README says the files were
converted with llama.cpp `c9064dded` (2026-09-27), `convert_hf_to_gguf.py --no-mtp --outtype
bf16`, then `llama-quantize` to Q8_0 and Q4_K_M.

### 1.4 v11 references for the config discrepancy

The Hub `/refs` API and `/revision/v11` resolution differ slightly; all checked commits carry
the same v11 `decider_config.json` (sha256
`6e4891f2754a1c18a10f8dadb0c04e439e7f79fab0333d56641491bd4a05e722`):

- PyTorch repo `refs` tag `v11` `targetCommit`: `998c591fe4efe2938fba456f94fc9884541700ec`;
  `/api/models/Mapika/decider-2b/revision/v11` resolves to
  `ff99089b6810691bd79134ec6febb5d9afa6e619`; release commit
  `533964dae8be954c5b5e19fa4948e48408094c1e`.
- GGUF repo `refs` tag `v11` `targetCommit`: `c93e6f9e41c77dc7e8533d574772eac5a72803a4`;
  `/revision/v11` resolves to `ff2e5e687327eda9ac34e9a3ca84d3f400672c87`; release commit
  `ffa92e6df1ef37528c66c0e6de19477ccc75cd27`.
- Config snapshot used: `tests/fixtures/systemone/configs/decider_config-v11.json` (fetched
  from `revision/v11`; identical sha at the refs target/release commits above), and
  `decider_config-v12.json` (sha `bbe0f3...`, identical at both v12 repos).

## 2. Environment

Venv outside the repo: `/mnt/pny/Modelos/systemone-ref/venv-ref`, created with
`/usr/bin/python3.12 -m venv` (system default is 3.14; `uv` not installed). Python 3.12.3.
All oracle runs are CPU-only; no CUDA/ROCm build was used.

Key packages (`pip freeze` of `venv-ref`):
- `torch==2.16.0+cpu` (CPU wheel)
- `decider-ai` editable at `91b6fa9b` (version 1.10.0)
- `llama_cpp_python==0.3.36` (CPU sdist build with
  `CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=ON"`,
  `CMAKE_BUILD_PARALLEL_LEVEL=24`); vendors llama.cpp commit
  `0c1e57098bba43ac29e6e3b677cdceebdd22334f` (2026-10-01, verified from the GitHub gitlink
  `vendor/llama.cpp` at tag `v0.3.36` of `abetlen/llama-cpp-python`). The model card
  conversion used `c9064dded`; llama.cpp is only an oracle, never Tintero inference.
  `llama_print_system_info()` reports AVX512/AVX512_VNNI/AVX512_BF16/AVX_VNNI + OPENMP.
- `transformers==5.27.1`, `tokenizers==0.23.3`, `numpy==2.6.0`, `huggingface_hub==2.8.0`,
  `safetensors==0.8.0`, `flash-linear-attention==0.6.2`, `fla-core==0.6.2`.
  On CPU `fla.ops` has no `triton`, so transformers uses reference PyTorch fallbacks for
  `causal_conv1d_fn` and `chunk_gated_delta_rule` (speed only; standard decider-ai CPU path).

Full `pip freeze`:

```
annotated-doc==0.0.7
annotated-types==0.9.0
anyio==4.16.0
click==8.5.1
-e git+https://github.com/Mapika/decider@91b6fa9b94ab6c4dc2c63d3b14d413243b4fffcc#egg=decider_ai
diskcache==5.6.4
einops==0.8.2
filelock==4.6.1
fla-core==0.6.2
flash-linear-attention==0.6.2
fsspec==2026.9.0
h11==0.16.0
hf-xet==1.8.2
httpcore2==2.18.4
httpx2==2.18.4
huggingface_hub==2.8.0
idna==3.22
Jinja2==3.1.6
kernels==0.19.3
llama_cpp_python==0.3.36
markdown-it-py==4.4.0
MarkupSafe==3.0.3
mdurl==0.1.2
mpmath==1.3.0
networkx==3.7
numpy==2.6.0
packaging==26.4
pydantic==2.14.4
pydantic_core==2.50.5
Pygments==2.21.1
PyYAML==6.0.5
regex==2026.12.31
rich==15.0.0
safetensors==0.8.0
setuptools==78.1.0
shellingham==1.5.4
sympy==1.14.0
tokenizers==0.23.3
tomlkit==0.15.3
torch==2.16.0+cpu
tqdm==4.70.2
transformers==5.27.1
truststore==0.10.5
typer==0.30.3
typing-inspection==0.4.5
typing_extensions==4.16.0
```

## 3. Deliverables, fixtures and provenance

- `tools/systemone/cases.py` — deterministic generator, `SEED=20261020`.
  - Fails if the pinned tokenizer (`--tokenizer-json`) cannot be loaded; no word-count
    fallback for token targeting (short option/level descriptions use deterministic
    `make_approx_text` only, independent of the tokenizer).
  - `--subset-out` regenerates `cases-v1-subset.json` byte-identically from seed 20261020.
  - `--options-out` writes `cases-v1-options.jsonl` from `OPTIONS_SEED=20261021`.
  - `tests/fixtures/systemone/cases-v1.jsonl`: 512 pure `/v1/systemone` requests,
    1,202,771 bytes, sha256 `975aeada4228041748a15ec4ad61815d2c62f17a1bc2ae184de79de9928d57f5`.
  - `tests/fixtures/systemone/cases-v1-subset.json`: 128 cases, 203 rows, 65,274 tokens,
    max prompt row 15,995 tokens; regenerated byte-identically by `cases.py --subset-out`.
  - `tests/fixtures/systemone/cases-v1-options.jsonl`: 64 cases, 155,170 bytes.
    61 cases `independent:false` (59 multi-slot rows, up to 8 slots/row, mixed
    choice/score/noul), 3 independent true; 8 truncation cases with `max_state_tokens`
    64/128/256/512 (all 8 truncate a longer state); 0 `abstain_below>0` cases; 76 rows,
    267 slots, 37,828 prompt tokens; 85 choice / 88 score / 87 noul questions.
  - `tests/fixtures/systemone/cases-v1-decide-gguf.json`: 20 single-question choice-only
    cases-v1 indices with state tokens ≤ 1536 (the cap applies to the state; the full prompt
    may exceed it) (narrow/wide 11..255, JSON, unicode, near-1536 state), for the pinned
    `decide_gguf.py` cross-check.
- `tools/systemone/cases_teacher.py` — seeded stratified generator from pinned decider-src
  `teacher_data/` (the clone has labelled data at `teacher_data/`, not `tests/teacher_data/`):
  46,782 candidate questions with `answer` gold (`choice` 27,124, `noul` 13,646, `score`
  6,012), 0 skipped/filtered (render/gold validation has zero failures; manifest records
  `skipped_total: 0`). Strata `(source file, recipe)`; 500 per type allocated proportionally
  by largest remainder, sampled without replacement with seed 20261020. Outputs:
  - `tests/fixtures/systemone/cases-teacher-v1.jsonl`: 1,500 requests (500/type), 873,077
    bytes, sha256 `899a544d0cd8a363b0a0d652557298b6bf5d0ea5683b5d386c02fb84260594fb`.
  - `cases-teacher-v1-golds.jsonl` (sha `e59d46d9...`, 1,500 gold sidecar lines) and
    `cases-teacher-v1-manifest.json` (strata quotas and filter counts).
  - Teacher selection by source: commands 263, routing_terse 118, routing_messages 137,
    custom_questions 982. Strata quotas: choice 7 strata, noul 5, score 4 (manifest lists each
    stratum's candidates/selected).
  - `cases-teacher-v1-subset900.json` (300/type, seed 20261021) and
    `cases-teacher-v1-subset300.json` (100/type, seed 20261022, drawn from the 900 subset so
    every backend shares the same 300 cases), deterministic subsets for Q4_K_M/BF16 and torch
    runs.
  - Teacher token stats (`tools/systemone/stats.py`): 1,500 cases, 3,026 rows/slots,
    392,654 prompt tokens, state tokens 5..312 (734 <64; 760 64..256; 6 256..1K), max prompt
    row 370 tokens, no truncation, no multi-slot rows.
  - **Teacher risk note:** `teacher_data` is **not held out** (it is the repo's teacher-written
    data, likely in or near the training mixture), and 27/500 teacher choice cases contain the
    gold option name verbatim in the state.
- `tools/systemone/ref_decider.py` — oracle runner.
  - Backends: `torch` (Decider PyTorch BF16 + `_system_one_items`/`slot_logits`/`assemble`),
    `gguf` (GGUFEngine `n_seq_max=1`, one prompt per `llama_decode` + `_system_one_items`/
    `assemble`), and `decide_gguf` (literal pinned `decide_gguf.py` Choice-only cross-check).
    `--label` is honored by all backends, including torch.
  - Every output record contains a `provenance` block: `oracle`, `model_file`,
    `model_sha256`, `config_file`, `config_sha256`, `config_version_label` (stale
    `"2b-v11"` only here; removed from `config`), `tokenizer_sha256`, `decider_ai_commit`,
    `llama_cpp_python_version`, `llama_cpp_vendored_commit`, `torch_version`,
    `transformers_version`, `device`, `dtype`. Retro-stamped records also carry
    `provenance.stamped = {"tool": "tools/systemone/stamp_provenance.py", "date": ...}`;
    new runs do not. `forwards` is per-case (delta), not cumulative. Each row stores
    `candidate_ids` (per slot, token ids of the candidate label letters from the pinned
    tokenizer `label_table` order), alongside `ids`, `slots`, `nopts`, `types`, `logits`.
  - `--verify` runs `Decider.system_one` and compares **only the 4-decimal rounded `answers`
    dict** (not raw logits/unrounded probabilities). Smoke outputs:
    `oracle-out/smoke-verify-{torch-bf16,gguf-q8_0}.jsonl` (cases 0,1,3,193,484; 5 cases,
    20,689 tokens, both passed) and
    `oracle-out/smoke-verify-options-{torch-bf16,gguf-q8_0}.jsonl` (options indices
    6,20,40,45,53; 5 cases, both passed).
- `tools/systemone/backfill_candidate_ids.py` — recomputes `candidate_ids` from the pinned
  tokenizer and case file, verifies each result's row/nopts structure against decider-ai
  prompt planning, and backfills existing result JSONL files without touching logits. It
  fingerprints `logits`, `dists`, `answers`, `index`, `question_types` and per-row `nopts` /
  `slots` parsed from disk before writing, verifies the `.tmp` file before `os.replace` and
  re-reads the file after replace, asserting the fingerprints are equal. Ran on all existing
  result files; then a real Q8_0 oracle re-run on 10 cases (5 cases-v1 + 5 options = 16 rows)
  verified the backfilled `candidate_ids` equal what `ref_decider.py` now writes (0 mismatches,
  logits also identical).
- `tools/systemone/diff.py` — strict default comparison with no silent drops: all missing
  cases/questions, option-count/shape mismatches, unequal row logit lengths (`logit length
  != nopts`, no min-length truncation), differing scoring-row counts, duplicate `case_index`
  in either file, malformed JSON, non-finite JSON constants (NaN/Infinity), missing
  `case_index`, malformed index entries and non-finite/negative/non-normalised probabilities
  are hard errors listing every error and exiting 2 without traceback. Fatal validation
  errors (non-numeric logit, non-dict `question_types`/`config`, malformed rows/index/dists)
  skip the shape and binding checks for that case; unexpected exceptions exit 2 with a
  one-line `ERROR:` message (`--debug` adds the traceback). Identity checks require identical
  per-case `index`, `question_types`, and per-row `ids`, `slots`, `nopts`, `types`,
  `candidate_ids`. Provenance requires equal `model_sha256`/`config_sha256` unless
  `--allow-cross-model` (report-only; torch-vs-GGUF report commands pass it; Q4_K_M vs
  Q4_K_M needs no flag; mismatch errors). Under `--gate`, a native model sha differing from
  the oracle model sha is accepted ONLY when the ordered pair (native=quantized model,
  oracle=dequantized model) is pinned in `dequant-oracles.json` (the mapping file's
  canonical sha is pinned in `diff.py`; reversed/unpinned pairs and tampered mapping files
  exit 2; the report prints the mapping). Distributions are bound to logits: the test file's
  p is recomputed from its own row logits using decider-ai's `TT.slot_temperatures(TT.for_items(T, m, items), items)`
  (honouring `temperature_by_options` and schema-first settings) and `combine_isolated` for
  isolated levels (torch float32 scaled softmax), requiring match `<= 1e-6`. Served answers
  are additionally bound under `--gate`: the served pick must equal the lowest-index argmax of
  recomputed p, choice names map to option indices through the reference option order, and
  served probability values (choice probabilities, noul value, score probabilities) must
  match recomputed p within `format_answer`'s 4-decimal rounding (one unit in the last digit).
  `--gate` requires an explicit `--profile`; profile names are pinned by canonical sha256,
  schema-validated at load (required keys, numeric types, exactly one bucket criterion, and
  at least one non-report bucket with `require_nonempty`), and any sha/schema failure exits 2.
  Under `--gate` with binding errors, Δp metrics are computed from the recomputed test dists.
  `--allow-partial` is report-only and downgrades structure mismatches to counted
  misses/disagreements; `--gate` refuses `--allow-partial` and `--allow-cross-model` with
  usage error exit 2. Metrics follow the AUDITOR protocol plus systematic-bias metrics
  (signed noul Δ(l_yes-l_no), per-type/per-position centered logit signed means, choice
  per-option-index signed mean Δ) used by `calibrated-v3`. `--gate --profile NAME` prints
  profile name + sha256, n/counts and PASS/FAIL.
- `tests/fixtures/systemone/gate-profiles.json` — versioned gate threshold profiles:
  `design-v1` (reference only: DESIGN §5 values + Δp/q mean <=0.01, p99 <=0.05; sha
  `3fed57c8...`), `calibrated-v2` (acceptance profile chosen by the user: centered p95
  <=0.20 max <=0.50, noul max <=0.30, margin >=0.3 100%, [0.1,0.3) misses <= floor(0.01*n),
  <0.1 report-only, Δp/q mean <=0.01 p99 <=0.05, strict tie-break; sha `8084b970...`), and
  `calibrated-v3` (**REJECTED candidate**, not an acceptance profile; kept pinned only for
  historical reproducibility; sha `a09958a5...`, §14). Profiles select via explicit
  `--profile` only; `--gate --profile calibrated-v3` prints a warning that it is not an
  acceptance profile and the profile file description records the rejection evidence.
- `tools/systemone/test_diff.py` — unittest-style self-tests (`python -m unittest`, 49 tests)
  covering validation error/bypass, fatal-error no-traceback/wrapper behavior,
  identity/provenance, dists and served-answers binding, profile pinning/schema, explicit
  `--profile`, `--allow-partial` report-only behavior, combined gate flags exit 2, all three
  profiles, tie-break violations (including SENTINEL's discriminating [0.51,0.49] served-b
  case), temperature_by_options/schema-first binding, empty-bucket failures, gate self-test,
  noise-envelope model-sha check, backfill fingerprint fields, gate_selftest malformed
  reporting, calibrated-v3 legitimate-vs-bias tests, pinned dequant-oracle pair acceptance /
  unpinned / reversed / tampered-mapping / config-sha-mismatch rejection, copy-aux overwrite
  refusal, all AUDITOR perturbation IDs and SENTINEL's p^0.45 distorted-dists case.
- `tests/fixtures/systemone/dequant-oracles.json` — pinned dequantized-oracle mapping
  (`quant_model_sha256` -> `oracle_model_sha256`, `oracle_dtype`, exact producing command
  and llama.cpp revision; canonical sha pinned in `diff.py`; §15).
- `tools/systemone/make_dequant_oracle.py` — generates a dequantized GGUF (F32 preferred;
  `LLAMA_FTYPE_ALL_F32`) with llama.cpp's quantizer and verifies, tensor by tensor after
  every output tensor is F32, that values equal `gguf.quants.dequantize` of the source
  tensor with max |Δ| = 0 and 0 unequal elements (§15).
- `tools/systemone/gate_selftest.py` — runs `diff.py --gate --profile P` on every GGUF
  reference file against itself under the requested profiles (default
  `design-v1,calibrated-v2`), requires `--out-dir`, reads JSON output instead of parsing
  markdown, reports malformed `.jsonl` files as ERROR rows rather than skipping them, and
  exits non-zero on any fail.
- `tools/systemone/noise_envelope.py` — low-level llama.cpp re-scorer for the noise envelope:
  re-scores selected cases from an oracle result with variants (`default`, `threads=N`,
  `ubatch=N`, `fa=on|off|auto`, `kv=f32|f16`, optional `dequant-f16=PATH`), writes
  oracle-format records with dists/answers recomputed from the new logits using
  `TT.slot_temperatures(TT.for_items(T, m, items), items)`, and exits unless
  `sha256(--model)` equals the reference `provenance.model_sha256` (except `dequant-f16`,
  which records its own model sha). GPU helpers added in Round 4: `--gpu-layers N`,
  `--offload-token-embd` (override `token_embd` to SYCL0), `--reload-model-per-decode`
  (fresh model per output slot; SYCL workaround), `--llama-log-dir` (capture llama.cpp
  offload/scheduler logs). Runs in §12, §13 and §14.
- `tools/systemone/config_ablation.py` — config field diff, raw-logit recomputation under two
  configs (multi-slot flattened), decision changes, Δp/KL, optional gold NLL/ECE.
- `tools/systemone/eval_gold.py` — accuracy/NLL/top-label 10-bin ECE vs gold under a config,
  with `--noul-temp` override (used to reproduce calibrated Noul T=3.185).
- `tools/systemone/labeled_teacher.py` — earlier 60/type labelled sample builder (180
  questions; outputs `labeled-teacher-cases.jsonl` / `labeled-teacher-golds.jsonl` in
  `oracle-out/`).
- `tools/systemone/stats.py` — runnable token/length and run/timing statistics with linear
  percentile method.
- `tools/systemone/stamp_provenance.py` — added provenance (and fixed old cumulative
  `forwards` -> per-case deltas, idempotently) to result files produced before provenance
  existed; logits untouched. Checks `--model` equals `rec["source"]["gguf"]` for GGUF files
  and records `provenance.stamped = {"tool": ..., "date": ...}`. The cases-v1 full Q8_0 and
  old subset/labelled files were stamped with this tool; all options/teacher/decide_gguf/smoke
  files were written directly with provenance.
- Config snapshots: `tests/fixtures/systemone/configs/decider_config-v11.json` (sha `6e4891...`),
  `decider_config-v12.json` (sha `bbe0f3...`).

### Commands used

```bash
V=/mnt/pny/Modelos/systemone-ref/venv-ref/bin
OUT=/mnt/pny/Modelos/systemone-ref/oracle-out
# from the repository root

# environment
/usr/bin/python3.12 -m venv /mnt/pny/Modelos/systemone-ref/venv-ref
$V/pip install --upgrade pip
$V/pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0+cpu
$V/pip install --no-deps -e /mnt/pny/Modelos/systemone-ref/decider-src
$V/pip install "transformers>=5" flash-linear-attention numpy huggingface_hub jinja2
CMAKE_ARGS="-DGGML_CUDA=OFF -DGGML_HIP=OFF -DGGML_VULKAN=OFF -DGGML_NATIVE=ON" \
  CMAKE_BUILD_PARALLEL_LEVEL=24 $V/pip install llama-cpp-python==0.3.36

# fixtures (deterministic)
$V/python tools/systemone/cases.py \
  --out tests/fixtures/systemone/cases-v1.jsonl \
  --options-out tests/fixtures/systemone/cases-v1-options.jsonl \
  --subset-out tests/fixtures/systemone/cases-v1-subset.json
$V/python tools/systemone/cases_teacher.py \
  --teacher-dir /mnt/pny/Modelos/systemone-ref/decider-src/teacher_data \
  --out tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --golds-out tests/fixtures/systemone/cases-teacher-v1-golds.jsonl \
  --manifest-out tests/fixtures/systemone/cases-teacher-v1-manifest.json \
  --subset-out tests/fixtures/systemone/cases-teacher-v1-subset900.json --subset-per-type 300 \
  --small-subset-out tests/fixtures/systemone/cases-teacher-v1-subset300.json --small-per-type 100

# token/length statistics (statistics in §3/§4 come from this command)
$V/python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-v1.jsonl \
  --subset tests/fixtures/systemone/cases-v1-subset.json
$V/python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-v1-options.jsonl
$V/python tools/systemone/stats.py --cases tests/fixtures/systemone/cases-teacher-v1.jsonl

# cases-v1 Q8_0 full and subset oracles
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label gguf-q8_0 \
  --cases tests/fixtures/systemone/cases-v1.jsonl --out $OUT/gguf-q8_0-full.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf --label gguf-q4_k_m \
  --cases tests/fixtures/systemone/cases-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-v1-subset.json \
  --out $OUT/gguf-q4_k_m-subset.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-BF16.gguf --label gguf-bf16 \
  --cases tests/fixtures/systemone/cases-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-v1-subset.json \
  --out $OUT/gguf-bf16-subset.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend torch \
  --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --label torch-bf16 \
  --cases tests/fixtures/systemone/cases-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-v1-subset.json \
  --out $OUT/torch-bf16-subset.jsonl --threads 24
# Q8 subset slice used for like-for-like diff tables
$V/python - <<'PY'
import json
keep=set(json.load(open("tests/fixtures/systemone/cases-v1-subset.json"))["indices"])
with open("/mnt/pny/Modelos/systemone-ref/oracle-out/gguf-q8_0-full.jsonl") as f, \
     open("/mnt/pny/Modelos/systemone-ref/oracle-out/gguf-q8_0-subset.jsonl","w") as g:
    for line in f:
        if json.loads(line)["case_index"] in keep: g.write(line)
PY

# options fixture all four backends (torch, Q8_0, Q4_K_M, BF16)
$V/python tools/systemone/ref_decider.py --backend torch \
  --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --label torch-bf16 \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --out $OUT/options-torch-bf16.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label options-gguf-q8_0 \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --out $OUT/options-gguf-q8_0.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf --label options-gguf-q4_k_m \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --out $OUT/options-gguf-q4_k_m.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-BF16.gguf --label options-gguf-bf16 \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --out $OUT/options-gguf-bf16.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend decide_gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --label decide_gguf-q8_0-choice --cases tests/fixtures/systemone/cases-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-v1-decide-gguf.json \
  --out $OUT/decide_gguf-q8_0-choice.jsonl --threads 24

# --verify smoke runs (labeled outputs)
$V/python tools/systemone/ref_decider.py --backend torch \
  --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --label torch-bf16 \
  --cases tests/fixtures/systemone/cases-v1.jsonl --indices 0,1,3,193,484 \
  --out $OUT/smoke-verify-torch-bf16.jsonl --threads 24 --verify
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label smoke-verify-gguf-q8_0 \
  --cases tests/fixtures/systemone/cases-v1.jsonl --indices 0,1,3,193,484 \
  --out $OUT/smoke-verify-gguf-q8_0.jsonl --threads 24 --verify
# options fixture --verify run (AUDITOR indices 6,20,40,45,53; both passed)
$V/python tools/systemone/ref_decider.py --backend torch \
  --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --label smoke-verify-options-torch-bf16 \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl --indices 6,20,40,45,53 \
  --out $OUT/smoke-verify-options-torch-bf16.jsonl --threads 24 --verify
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label smoke-verify-options-gguf-q8_0 \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl --indices 6,20,40,45,53 \
  --out $OUT/smoke-verify-options-gguf-q8_0.jsonl --threads 24 --verify
# backfill candidate_ids in existing results (logits untouched) and verify on 10 cases
# with a real Q8_0 run that ref_decider's written candidate_ids match the backfilled values
$V/python tools/systemone/backfill_candidate_ids.py --cases tests/fixtures/systemone/cases-v1.jsonl \
  --results $OUT/gguf-q8_0-full.jsonl $OUT/gguf-q8_0-subset.jsonl $OUT/torch-bf16-subset.jsonl \
  $OUT/gguf-q4_k_m-subset.jsonl $OUT/gguf-bf16-subset.jsonl $OUT/decide_gguf-ref-q8_0.jsonl \
  $OUT/smoke-verify-torch-bf16.jsonl $OUT/smoke-verify-gguf-q8_0.jsonl
$V/python tools/systemone/backfill_candidate_ids.py --mode decide_gguf \
  --cases tests/fixtures/systemone/cases-v1.jsonl --results $OUT/decide_gguf-q8_0-choice.jsonl
$V/python tools/systemone/backfill_candidate_ids.py --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --results $OUT/options-torch-bf16.jsonl $OUT/options-gguf-q8_0.jsonl \
  $OUT/options-gguf-q4_k_m.jsonl $OUT/options-gguf-bf16.jsonl \
  $OUT/smoke-verify-options-torch-bf16.jsonl $OUT/smoke-verify-options-gguf-q8_0.jsonl
$V/python tools/systemone/backfill_candidate_ids.py --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --results $OUT/teacher-gguf-q8_0-full.jsonl $OUT/teacher-gguf-q8_0-subset900.jsonl \
  $OUT/teacher-gguf-q8_0-subset300.jsonl $OUT/teacher-gguf-q4_k_m-subset900.jsonl \
  $OUT/teacher-gguf-q4_k_m-subset300.jsonl $OUT/teacher-gguf-bf16-subset900.jsonl \
  $OUT/teacher-gguf-bf16-subset300.jsonl $OUT/teacher-torch-bf16-subset300.jsonl
$V/python tools/systemone/backfill_candidate_ids.py --cases $OUT/labeled-teacher-cases.jsonl \
  --results $OUT/labeled-teacher-q8_0.jsonl
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label verify-candidate-ids-v1 \
  --cases tests/fixtures/systemone/cases-v1.jsonl --indices 0,1,3,17,183 \
  --out $OUT/verify-candidate-ids-v1.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label verify-candidate-ids-options \
  --cases tests/fixtures/systemone/cases-v1-options.jsonl --indices 0,7,40,41,45 \
  --out $OUT/verify-candidate-ids-options.jsonl --threads 24
# compare those 10 cases (16 rows): candidate_ids mismatches 0, logit mismatches 0

# teacher runs
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label teacher-gguf-q8_0 \
  --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --out $OUT/teacher-gguf-q8_0-full.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf --label teacher-gguf-q4_k_m \
  --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-teacher-v1-subset900.json \
  --out $OUT/teacher-gguf-q4_k_m-subset900.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-BF16.gguf --label teacher-gguf-bf16 \
  --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-teacher-v1-subset900.json \
  --out $OUT/teacher-gguf-bf16-subset900.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend torch \
  --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --label torch-bf16 \
  --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-teacher-v1-subset300.json \
  --out $OUT/teacher-torch-bf16-subset300.jsonl --threads 24

# teacher slices, gold evaluation and differential metrics on the common 300 subset
$V/python - <<'PY'
import json
OUT='/mnt/pny/Modelos/systemone-ref/oracle-out/'
for subname,outtag in [('cases-teacher-v1-subset900.json','subset900'),
                       ('cases-teacher-v1-subset300.json','subset300')]:
    keep=set(json.load(open('tests/fixtures/systemone/'+subname))['indices'])
    with open(OUT+'teacher-gguf-q8_0-full.jsonl') as f, open(OUT+f'teacher-gguf-q8_0-{outtag}.jsonl','w') as g:
        for line in f:
            if json.loads(line)['case_index'] in keep: g.write(line)
    if outtag == 'subset300':
        for q in ('q4_k_m','bf16'):
            with open(OUT+f'teacher-gguf-{q}-subset900.jsonl') as f, \
                 open(OUT+f'teacher-gguf-{q}-subset300.jsonl','w') as g:
                for line in f:
                    if json.loads(line)['case_index'] in keep: g.write(line)
PY
$V/python tools/systemone/eval_gold.py \
  --config tests/fixtures/systemone/configs/decider_config-v12.json \
  --golds tests/fixtures/systemone/cases-teacher-v1-golds.jsonl \
  --results q8_0_full=$OUT/teacher-gguf-q8_0-full.jsonl \
  --results q4_k_m_subset900=$OUT/teacher-gguf-q4_k_m-subset900.jsonl \
  --results bf16_subset900=$OUT/teacher-gguf-bf16-subset900.jsonl \
  --results torch_bf16_subset300=$OUT/teacher-torch-bf16-subset300.jsonl \
  --md-out $OUT/eval-teacher-all.md --json-out $OUT/eval-teacher-all.json
$V/python tools/systemone/eval_gold.py \
  --config tests/fixtures/systemone/configs/decider_config-v12.json --noul-temp 3.185 \
  --golds tests/fixtures/systemone/cases-teacher-v1-golds.jsonl \
  --results q8_0_full_noul3185=$OUT/teacher-gguf-q8_0-full.jsonl \
  --md-out $OUT/eval-teacher-q8_0-full-noul3185.md --json-out $OUT/eval-teacher-q8_0-full-noul3185.json
$V/python tools/systemone/diff.py --ref $OUT/teacher-torch-bf16-subset300.jsonl --allow-cross-model \
  --test q8_0=$OUT/teacher-gguf-q8_0-subset300.jsonl \
  --test q4_k_m=$OUT/teacher-gguf-q4_k_m-subset300.jsonl \
  --test bf16=$OUT/teacher-gguf-bf16-subset300.jsonl \
  --md-out $OUT/diff-teacher-subset300.md --json-out $OUT/diff-teacher-subset300.json

# provenance stamping of pre-provenance result files (logits untouched; old cumulative forwards -> per-case)
$V/python tools/systemone/stamp_provenance.py --results $OUT/gguf-q8_0-full.jsonl \
  --backend gguf --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --config-dir /mnt/pny/Modelos/decider-2b-v12 --cumulative-forwards --stamp-date 2026-12-28
$V/python tools/systemone/stamp_provenance.py --results $OUT/gguf-q4_k_m-subset.jsonl \
  --backend gguf --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf \
  --config-dir /mnt/pny/Modelos/decider-2b-v12 --cumulative-forwards --stamp-date 2026-12-28
$V/python tools/systemone/stamp_provenance.py --results $OUT/gguf-bf16-subset.jsonl \
  --backend gguf --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-BF16.gguf \
  --config-dir /mnt/pny/Modelos/decider-2b-v12 --cumulative-forwards --stamp-date 2026-12-28
$V/python tools/systemone/stamp_provenance.py --results $OUT/labeled-teacher-q8_0.jsonl \
  --backend gguf --model /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf \
  --config-dir /mnt/pny/Modelos/decider-2b-v12 --cumulative-forwards --stamp-date 2026-12-28
$V/python tools/systemone/stamp_provenance.py --results $OUT/torch-bf16-subset.jsonl \
  --backend torch --model /mnt/pny/Modelos/decider-2b-hf-7614a6c7/model.safetensors \
  --config-dir /mnt/pny/Modelos/decider-2b-hf-7614a6c7 --torch-missing-forwards --stamp-date 2026-12-28

# differential metrics (tie-aware, margin buckets, logit metrics, noul temps, isolated level fit)
$V/python tools/systemone/diff.py --ref $OUT/torch-bf16-subset.jsonl --allow-cross-model \
  --test q8_0=$OUT/gguf-q8_0-subset.jsonl --test q4_k_m=$OUT/gguf-q4_k_m-subset.jsonl \
  --test bf16=$OUT/gguf-bf16-subset.jsonl \
  --md-out $OUT/diff-cases-v1-subset.md --json-out $OUT/diff-cases-v1-subset.json
$V/python tools/systemone/diff.py --ref $OUT/options-torch-bf16.jsonl --allow-cross-model \
  --test q8_0=$OUT/options-gguf-q8_0.jsonl --test q4_k_m=$OUT/options-gguf-q4_k_m.jsonl \
  --test bf16=$OUT/options-gguf-bf16.jsonl \
  --md-out $OUT/diff-options.md --json-out $OUT/diff-options.json
# decide_gguf cross-check against the Q8_0 oracle slice (same 20 cases)
$V/python - <<'PY'
import json
keep=set(json.load(open("tests/fixtures/systemone/cases-v1-decide-gguf.json"))["indices"])
with open("/mnt/pny/Modelos/systemone-ref/oracle-out/gguf-q8_0-full.jsonl") as f, \
     open("/mnt/pny/Modelos/systemone-ref/oracle-out/decide_gguf-ref-q8_0.jsonl","w") as g:
    for line in f:
        if json.loads(line)["case_index"] in keep: g.write(line)
PY
$V/python tools/systemone/diff.py --ref $OUT/decide_gguf-ref-q8_0.jsonl \
  --test decide_gguf=$OUT/decide_gguf-q8_0-choice.jsonl \
  --md-out $OUT/diff-decide-gguf-crosscheck.md --json-out $OUT/diff-decide-gguf-crosscheck.json
# prompt ids/slots + raw-logit identity check for the decide_gguf cross-check table
$V/python - <<'PY'
import json, numpy as np
OUT='/mnt/pny/Modelos/systemone-ref/oracle-out/'
ref={int(json.loads(l)['case_index']):json.loads(l) for l in open(OUT+'decide_gguf-ref-q8_0.jsonl')}
dec={int(json.loads(l)['case_index']):json.loads(l) for l in open(OUT+'decide_gguf-q8_0-choice.jsonl')}
maxdl=maxdp=0.0; argmax_agree=ids_agree=0
for ci,a in dec.items():
    b=ref[ci]; qid=list(a['dists'])[0]
    if a['rows'][0]['ids']==b['rows'][0]['ids'] and a['rows'][0]['slots']==b['rows'][0]['slots']: ids_agree+=1
    la=np.array(a['rows'][0]['logits'][0]); lb=np.array(b['rows'][0]['logits'][0])
    maxdl=max(maxdl,float(np.max(np.abs(la-lb))))
    pa=np.array(a['dists'][qid]['p']); pb=np.array(b['dists'][qid]['p'])
    maxdp=max(maxdp,float(np.max(np.abs(pa-pb))))
    argmax_agree+=int(np.argmax(pa)==np.argmax(pb))
print(len(dec), ids_agree, argmax_agree, maxdl, maxdp)
PY

# v11/v12 config effect and labelled calibration
$V/python tools/systemone/config_ablation.py --results $OUT/gguf-q8_0-full.jsonl \
  --config-a tests/fixtures/systemone/configs/decider_config-v11.json \
  --config-b tests/fixtures/systemone/configs/decider_config-v12.json \
  --md-out $OUT/config-v11-vs-v12-full.md --json-out $OUT/config-v11-vs-v12-full.json
$V/python tools/systemone/config_ablation.py --results $OUT/options-gguf-q8_0.jsonl \
  --config-a tests/fixtures/systemone/configs/decider_config-v11.json \
  --config-b tests/fixtures/systemone/configs/decider_config-v12.json \
  --md-out $OUT/config-v11-vs-v12-options.md --json-out $OUT/config-v11-vs-v12-options.json
$V/python tools/systemone/labeled_teacher.py \
  --teacher-dir /mnt/pny/Modelos/systemone-ref/decider-src/teacher_data --per-type 60 \
  --out-cases $OUT/labeled-teacher-cases.jsonl --out-golds $OUT/labeled-teacher-golds.jsonl
$V/python tools/systemone/ref_decider.py --backend gguf \
  --gguf /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q8_0.gguf --label gguf-q8_0 \
  --cases $OUT/labeled-teacher-cases.jsonl --out $OUT/labeled-teacher-q8_0.jsonl --threads 24
$V/python tools/systemone/eval_gold.py \
  --config tests/fixtures/systemone/configs/decider_config-v12.json \
  --golds $OUT/labeled-teacher-golds.jsonl --results v12=$OUT/labeled-teacher-q8_0.jsonl \
  --md-out $OUT/eval-labeled-v12.md --json-out $OUT/eval-labeled-v12.json
$V/python tools/systemone/eval_gold.py \
  --config tests/fixtures/systemone/configs/decider_config-v12.json --noul-temp 3.185 \
  --golds $OUT/labeled-teacher-golds.jsonl --results v12_noul3185=$OUT/labeled-teacher-q8_0.jsonl \
  --md-out $OUT/eval-labeled-v12-noul3185.md --json-out $OUT/eval-labeled-v12-noul3185.json

# acceptance gate self-tests under all pinned profiles (out-dir required; reads JSON, not markdown)
$V/python tools/systemone/gate_selftest.py --results-dir $OUT --out-dir $OUT/gate-selftest-r4 \
  --profiles design-v1,calibrated-v2,calibrated-v3
PYTHONPATH=tools/systemone $V/python -m unittest discover -s tools/systemone -p "test_diff.py" -v
# example single native gate check against a GGUF reference (calibrated-v2 is the acceptance profile)
$V/python tools/systemone/diff.py --ref $OUT/gguf-q8_0-full.jsonl --test native=native.jsonl --gate --profile calibrated-v2
# noise envelope (10 cases-v1 + 10 options cases; variants threads=8, ubatch=64, fa=off)
$V/python tools/systemone/noise_envelope.py --ref $OUT/gguf-q8_0-full.jsonl \
  --indices 0,2,240,245,312,313,387,391,398,405 --label v1-10 --out-dir $OUT/noise \
  --variant threads=8 --variant ubatch=64 --variant fa=off --write-ref-subset
$V/python tools/systemone/noise_envelope.py --ref $OUT/options-gguf-q8_0.jsonl \
  --indices 0,6,7,20,40,41,44,45,46,53 --label options-10 --out-dir $OUT/noise \
  --variant threads=8 --variant ubatch=64 --variant fa=off --write-ref-subset
# compare each noise variant against its ref subset under both profiles
for L in v1-10 options-10; do for VAR in threads8 ubatch64 faoff; do
  for P in design-v1 calibrated-v2; do
    $V/python tools/systemone/diff.py --ref $OUT/noise/$L--ref-subset.jsonl \
      --test $VAR=$OUT/noise/$L--$VAR.jsonl --gate --profile $P \
      --json-out $OUT/noise/$L--$VAR--$P.json
  done
done; done

# round-4 SYCL GPU noise anchor (all GPU commands under flock + level_zero:gpu; see §13)
source /opt/intel/oneapi/setvars.sh
flock /tmp/tintero-b50.lock bash -c '
  set -e
  export OUT=/mnt/pny/Modelos/systemone-ref/oracle-out
  export V_SYCL=/mnt/pny/Modelos/systemone-ref/venv-ref-sycl/bin/python
  export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
  export LLAMA_CPP_LIB_PATH=/mnt/pny/Modelos/systemone-ref/llama-sycl-0c1e5709/build-sycl/bin
  export LD_LIBRARY_PATH=$LLAMA_CPP_LIB_PATH:${LD_LIBRARY_PATH:-}
  export GGML_SCHED_DEBUG=1
  for L in v1-10 options-10; do
    if [ "$L" = v1-10 ]; then REF=$OUT/gguf-q8_0-full.jsonl; IDX=0,2,240,245,312,313,387,391,398,405
    else REF=$OUT/options-gguf-q8_0.jsonl; IDX=0,6,7,20,40,41,44,45,46,53; fi
    $V_SYCL tools/systemone/noise_envelope.py --ref $REF --indices $IDX \
      --label $L --out-dir $OUT/noise-b50 \
      --variant default --variant fa=on --variant fa=off --variant ubatch=64 \
      --gpu-layers -1 --offload-token-embd --reload-model-per-decode \
      --llama-log-dir $OUT/noise-b50/llama-logs --write-ref-subset
    $V_SYCL tools/systemone/noise_envelope.py --ref $REF --indices $IDX \
      --label $L-repeat --out-dir $OUT/noise-b50 --variant default \
      --gpu-layers -1 --offload-token-embd --reload-model-per-decode \
      --llama-log-dir $OUT/noise-b50/llama-logs
  done
'
# compare CPU Q8_0 oracle vs each GPU variant, fa=on vs fa=off, and default repeat
for L in v1-10 options-10; do
  for VAR in default faon faoff ubatch64; do for P in design-v1 calibrated-v2; do
    $V/python tools/systemone/diff.py --ref $OUT/noise-b50/$L--ref-subset.jsonl \
      --test $VAR=$OUT/noise-b50/$L--$VAR.jsonl --ref-label gguf-q8_0 \
      --gate --profile $P --json-out $OUT/noise-b50/$L--$VAR--$P.json \
      --md-out $OUT/noise-b50/$L--$VAR--$P.md
  done; done
  for P in design-v1 calibrated-v2; do
    $V/python tools/systemone/diff.py --ref $OUT/noise-b50/$L--faon.jsonl \
      --test faoff=$OUT/noise-b50/$L--faoff.jsonl --ref-label faon \
      --gate --profile $P --json-out $OUT/noise-b50/$L--faoff-vs-faon--$P.json \
      --md-out $OUT/noise-b50/$L--faoff-vs-faon--$P.md
    $V/python tools/systemone/diff.py --ref $OUT/noise-b50/$L--default.jsonl \
      --test repeat=$OUT/noise-b50/$L-repeat--default.jsonl --ref-label default \
      --gate --profile $P --json-out $OUT/noise-b50/$L--repeat-vs-default--$P.json \
      --md-out $OUT/noise-b50/$L--repeat-vs-default--$P.md
  done
done

# run/timing stats (percentile method linear)
$V/python tools/systemone/stats.py --results $OUT/gguf-q8_0-full.jsonl \
  $OUT/torch-bf16-subset.jsonl $OUT/gguf-q8_0-subset.jsonl $OUT/gguf-q4_k_m-subset.jsonl \
  $OUT/gguf-bf16-subset.jsonl $OUT/options-torch-bf16.jsonl $OUT/options-gguf-q8_0.jsonl \
  $OUT/options-gguf-q4_k_m.jsonl $OUT/options-gguf-bf16.jsonl \
  $OUT/decide_gguf-q8_0-choice.jsonl $OUT/smoke-verify-torch-bf16.jsonl \
  $OUT/smoke-verify-gguf-q8_0.jsonl $OUT/labeled-teacher-q8_0.jsonl \
  $OUT/teacher-gguf-q8_0-full.jsonl $OUT/teacher-gguf-q4_k_m-subset900.jsonl \
  $OUT/teacher-gguf-bf16-subset900.jsonl $OUT/teacher-torch-bf16-subset300.jsonl
```

## 4. Oracle runs and outputs

All result files are in `/mnt/pny/Modelos/systemone-ref/oracle-out/` (not in git). Timings
below are from `tools/systemone/stats.py`: percentiles use
`numpy.percentile(..., method="linear")`; wall clock includes shared-host contention (other
work was running), so timing is not a clean benchmark.

| oracle output file | backend | cases | rows | prompt tokens | questions | sum ms | p50 ms | p95 ms | bytes |
| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |
| `gguf-q8_0-full.jsonl` | GGUF Q8_0 (full cases-v1) | 512 | 1,172 | 437,609 | 341c/167s/169n | 2,370,902 | 3,046.1 | 16,760.0 | 3,315,605 |
| `torch-bf16-subset.jsonl` | torch BF16 (cases-v1 subset) | 128 | 203 | 65,274 | 87c/31s/46n | 205,181 | 439.1 | 3,829.1 | 592,164 |
| `gguf-q8_0-subset.jsonl` | GGUF Q8_0 (subset slice) | 128 | 203 | 65,274 | 87c/31s/46n | 434,900 | 2,425.3 | 12,114.2 | 609,735 |
| `gguf-q4_k_m-subset.jsonl` | GGUF Q4_K_M (cases-v1 subset) | 128 | 203 | 65,274 | 87c/31s/46n | 181,500 | 345.9 | 3,668.2 | 610,389 |
| `gguf-bf16-subset.jsonl` | GGUF BF16 (cases-v1 subset) | 128 | 203 | 65,274 | 87c/31s/46n | 214,600 | 667.9 | 4,820.1 | 609,557 |
| `options-torch-bf16.jsonl` | torch BF16 (options full) | 64 | 76 | 37,828 | 85c/88s/87n | 333,200 | 3,987.1 | 13,654.2 | 380,083 |
| `options-gguf-q8_0.jsonl` | GGUF Q8_0 (options full) | 64 | 76 | 37,828 | 85c/88s/87n | 254,200 | 3,560.7 | 9,036.1 | 398,048 |
| `options-gguf-q4_k_m.jsonl` | GGUF Q4_K_M (options full) | 64 | 76 | 37,828 | 85c/88s/87n | 218,400 | 2,906.8 | 9,617.1 | 398,576 |
| `options-gguf-bf16.jsonl` | GGUF BF16 (options full) | 64 | 76 | 37,828 | 85c/88s/87n | 234,700 | 3,219.4 | 8,948.6 | 398,039 |
| `decide_gguf-q8_0-choice.jsonl` | pinned decide_gguf.py Q8_0 | 20 | 20 | 19,719 | 20 choice | 70,200 | 3,103.7 | 6,023.1 | 187,917 |
| `labeled-teacher-q8_0.jsonl` | GGUF Q8_0 (60/type labelled) | 180 | 362 | 46,898 | 60c/60s/60n | 225,600 | 637.3 | 3,914.7 | 574,181 |
| `teacher-gguf-q8_0-full.jsonl` | GGUF Q8_0 (teacher full) | 1,500 | 3,026 | 392,654 | 500c/500s/500n | 1,530,300 | 536.5 | 3,025.2 | 4,802,990 |
| `teacher-gguf-q4_k_m-subset900.jsonl` | GGUF Q4_K_M (teacher 900) | 900 | 1,814 | 232,467 | 300c/300s/300n | 805,900 | 621.5 | 2,695.1 | 2,872,300 |
| `teacher-gguf-bf16-subset900.jsonl` | GGUF BF16 (teacher 900) | 900 | 1,814 | 232,467 | 300c/300s/300n | 506,400 | 279.9 | 1,518.2 | 2,866,611 |
| `teacher-torch-bf16-subset300.jsonl` | torch BF16 (teacher 300) | 300 | 606 | 78,266 | 100c/100s/100n | 178,000 | 276.0 | 1,555.4 | 933,633 |
| `smoke-verify-torch-bf16.jsonl` | torch BF16 `--verify` | 5 | 5 | 20,689 | 5 choice | 141,700 | 1,682.6 | 104,792.4 | 120,020 |
| `smoke-verify-gguf-q8_0.jsonl` | GGUF Q8_0 `--verify` | 5 | 5 | 20,689 | 5 choice | 89,800 | 3,872.1 | 55,483.7 | 123,353 |

Coverage notes:
- For cases-v1, torch BF16 was run **only on the 128-case subset** (not all 512); Q8_0 was run
  on the full 512; Q4_K_M and BF16 GGUF were run on the same 128-case subset.
- For options, all 64 cases were run on all four backends.
- For teacher, Q8_0 was run on the full 1,500 questions; Q4_K_M and BF16 GGUF were run on the
  900-question subset (300 per type); torch BF16 was run on the 300-question subset (100 per
  type, >=300 total). Full Q4_K_M/BF16 over all 1,500 were not run.
- Every result record carries the `provenance` block (§3); `stats.py` prints the distinct
  provenance tuple per file (all files have `provenance_count == 1`).

## 5. cases-v1: PyTorch BF16 vs GGUF oracles (128-case subset)

Reference = `torch-bf16-subset.jsonl`; tests are the same 128 cases / 203 rows / 164 questions
(87 choice, 31 score, 46 noul). Full Markdown/JSON: `oracle-out/diff-cases-v1-subset.{md,json}`.
Metrics follow AUDITOR's protocol (`diff.py` docstring): tie-aware agreement with reference
torch BF16 eps = 1 BF16 ulp at reference top probability; Δp is per-question max over options;
percentiles are linear.

### torch-bf16 vs q8_0

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 87 | 100.00% (87/87) | 97.70% (85/87) | 0.006149 | 0.020816 | 0.025327 | 0.000239 | 0.000159 | 0.001478 |
| score | 31 | 100.00% (31/31) | 96.77% (30/31) | 0.006074 | 0.017934 | 0.018814 | 0.000170 | 0.000101 | 0.001233 |
| noul | 46 | 100.00% (46/46) | 100.00% (46/46) | 0.000756 | 0.012164 | 0.013923 | 0.000270 | 0 | 0.007573 |
| all | 164 | 100.00% (164/164) | 98.17% (161/164) | 0.004622 | 0.019283 | 0.025327 | 0.000234 | 0.000103 | 0.007573 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 139 | 100.00% (139/139) | 69 / 100.00% (69/69) | 26 / 100.00% (26/26) | 44 / 100.00% (44/44) |
| [0.05,0.2) | 17 | 100.00% (17/17) | 11 / 100.00% (11/11) | 4 / 100.00% (4/4) | 2 / 100.00% (2/2) |
| <0.05 | 8 | 100.00% (8/8) | 7 / 100.00% (7/7) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=203, p50=0.081184, p95=0.228220, max=0.439713
- noul |Δ(l_yes - l_no)|: n=46, mean=0.068986, p50=0.062647, p95=0.168101, max=0.187183
- isolated score per-level |Δlevel_fit|: n_levels=58, mean=0.003614, p50=0.002993, p99=0.011326, max=0.011454

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 46 | 0.000756 | 1.381e-26 | 0.012164 | 0.013923 |
| 1 | 46 | 0.006561 | 0.004431 | 0.031419 | 0.037848 |
| 3.185 | 46 | 0.004428 | 0.003796 | 0.012693 | 0.012891 |

### torch-bf16 vs q4_k_m

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 87 | 87.36% (76/87) | 83.91% (73/87) | 0.039987 | 0.125332 | 0.158737 | 0.009071 | 0.006485 | 0.058428 |
| score | 31 | 87.10% (27/31) | 83.87% (26/31) | 0.025162 | 0.076696 | 0.086067 | 0.003249 | 0.001796 | 0.016220 |
| noul | 46 | 91.30% (42/46) | 91.30% (42/46) | 0.087138 | 0.999448 | 0.999955 | 0.694555 | 0 | 20.688869 |
| all | 164 | 88.41% (145/164) | 85.98% (141/164) | 0.050410 | 0.975244 | 0.999955 | 0.200240 | 0.003384 | 20.688869 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 139 | 92.81% (129/139) | 69 / 92.75% (64/69) | 26 / 92.31% (24/26) | 44 / 93.18% (41/44) |
| [0.05,0.2) | 17 | 52.94% (9/17) | 11 / 54.55% (6/11) | 4 / 50.00% (2/4) | 2 / 50.00% (1/2) |
| <0.05 | 8 | 87.50% (7/8) | 7 / 85.71% (6/7) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=203, p50=0.508080, p95=1.434304, max=2.013941
- noul |Δ(l_yes - l_no)|: n=46, mean=0.582056, p50=0.422989, p95=1.510433, max=1.614082
- isolated score per-level |Δlevel_fit|: n_levels=58, mean=0.022185, p50=0.020266, p99=0.051404, max=0.054082

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 46 | 0.087138 | 8.536e-23 | 0.999448 | 0.999955 |
| 1 | 46 | 0.054880 | 0.022767 | 0.334107 | 0.360250 |
| 3.185 | 46 | 0.036605 | 0.025707 | 0.119516 | 0.119662 |

### torch-bf16 vs bf16

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 87 | 100.00% (87/87) | 97.70% (85/87) | 0.002805 | 0.008430 | 0.008825 | 4.882e-05 | 4.366e-05 | 0.000230 |
| score | 31 | 100.00% (31/31) | 96.77% (30/31) | 0.002826 | 0.006912 | 0.007039 | 3.548e-05 | 2.650e-05 | 0.000136 |
| noul | 46 | 100.00% (46/46) | 100.00% (46/46) | 0.001340 | 0.029239 | 0.047637 | 0.000580 | 0 | 0.023040 |
| all | 164 | 100.00% (164/164) | 98.17% (161/164) | 0.002398 | 0.008536 | 0.047637 | 0.000195 | 2.640e-05 | 0.023040 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 139 | 100.00% (139/139) | 69 / 100.00% (69/69) | 26 / 100.00% (26/26) | 44 / 100.00% (44/44) |
| [0.05,0.2) | 17 | 100.00% (17/17) | 11 / 100.00% (11/11) | 4 / 100.00% (4/4) | 2 / 100.00% (2/2) |
| <0.05 | 8 | 100.00% (8/8) | 7 / 100.00% (7/7) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=203, p50=0.041655, p95=0.086410, max=0.124268
- noul |Δ(l_yes - l_no)|: n=46, mean=0.034963, p50=0.030790, p95=0.076432, max=0.108483
- isolated score per-level |Δlevel_fit|: n_levels=58, mean=0.001940, p50=0.001681, p99=0.005341, max=0.005495

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 46 | 0.001340 | 3.898e-27 | 0.029239 | 0.047637 |
| 1 | 46 | 0.003248 | 0.001802 | 0.012841 | 0.014567 |
| 3.185 | 46 | 0.002226 | 0.001707 | 0.005708 | 0.005945 |

### 5.1 Comparison with the model card

The card's Q8_0 99.22% / Q4_K_M 95.08% same-answer numbers are on its 144,226-question
regression set at Choice temperature 2.465. Our synthetic set deliberately contains random
near-ties: strict agreement is Q8_0 98.17% (161/164), Q4_K_M 85.98% (141/164), BF16 GGUF
98.17% (161/164; same 3 exact-tie rows). With the tie-aware protocol Q8_0 and BF16 are 100%
and Q4_K_M 88.41% (145/164); the margin tables show Q8_0/BF16 agree 100% in every bucket and
Q4_K_M agrees 92.81% when the raw-reference top1-top2 margin is >=0.2, 52.94% on
[0.05,0.2), 87.50% on <0.05. The low Q4_K_M noul p-shift/KL comes from v12 Noul T=0.05
sharpening tiny quantized logit differences; at T=1/T=3.185 the noul Δp is much smaller
(table above). The fixture numbers, not the card's easier distribution, are the reference a
native backend should be diffed against.

## 6. Options/truncation fixture (independent:false multi-slot + truncation)

`cases-v1-options.jsonl`: 64 cases / 76 rows / 267 slots / 260 questions (85 choice, 88
score, 87 noul); 61 cases `independent:false` with mixed choice/score/noul in one prompt row
(59 multi-slot rows, max 8 slots), 8 truncation cases (`max_state_tokens` 64/128/256/512, all
truncating a longer state; 3 independent:true and 5 independent:false), no `abstain_below>0`.
Reference = `options-torch-bf16.jsonl`; full output `oracle-out/diff-options.{md,json}`.

### torch-bf16 vs q8_0

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 85 | 97.65% (83/85) | 97.65% (83/85) | 0.006868 | 0.020996 | 0.021144 | 0.000241 | 0.000149 | 0.001491 |
| score | 88 | 98.86% (87/88) | 98.86% (87/88) | 0.007432 | 0.022823 | 0.033360 | 0.000223 | 0.000135 | 0.002318 |
| noul | 87 | 100.00% (87/87) | 100.00% (87/87) | 0.001281 | 0.035828 | 0.049996 | 0.001024 | 0 | 0.070537 |
| all | 260 | 98.85% (257/260) | 98.85% (257/260) | 0.005190 | 0.026996 | 0.049996 | 0.000497 | 6.871e-05 | 0.070537 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 227 | 100.00% (227/227) | 67 / 100.00% (67/67) | 77 / 100.00% (77/77) | 83 / 100.00% (83/83) |
| [0.05,0.2) | 29 | 89.66% (26/29) | 15 / 86.67% (13/15) | 10 / 90.00% (9/10) | 4 / 100.00% (4/4) |
| <0.05 | 4 | 100.00% (4/4) | 3 / 100.00% (3/3) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=267, p50=0.086639, p95=0.215907, max=0.424738
- noul |Δ(l_yes - l_no)|: n=87, mean=0.073696, p50=0.062176, p95=0.200814, max=0.258301
- isolated score per-level |Δlevel_fit|: n_levels=10, mean=0.002564, p50=0.002319, p99=0.006021, max=0.006248

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 87 | 0.001281 | 1.300e-26 | 0.035827 | 0.049992 |
| 1 | 87 | 0.008062 | 0.003133 | 0.043165 | 0.049712 |
| 3.185 | 87 | 0.004773 | 0.003360 | 0.017282 | 0.017582 |

### torch-bf16 vs q4_k_m

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 85 | 89.41% (76/85) | 87.06% (74/85) | 0.043433 | 0.179817 | 0.214329 | 0.010264 | 0.005830 | 0.108589 |
| score | 88 | 85.23% (75/88) | 85.23% (75/88) | 0.042759 | 0.137573 | 0.161637 | 0.008175 | 0.005055 | 0.054600 |
| noul | 87 | 94.25% (82/87) | 94.25% (82/87) | 0.057802 | 0.998847 | 0.999447 | 0.433139 | 0 | 19.939562 |
| all | 260 | 89.62% (233/260) | 88.85% (231/260) | 0.048013 | 0.829706 | 0.999447 | 0.151057 | 0.002710 | 19.939562 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 227 | 92.95% (211/227) | 67 / 94.03% (63/67) | 77 / 89.61% (69/77) | 83 / 95.18% (79/83) |
| [0.05,0.2) | 29 | 62.07% (18/29) | 15 / 66.67% (10/15) | 10 / 50.00% (5/10) | 4 / 75.00% (3/4) |
| <0.05 | 4 | 100.00% (4/4) | 3 / 100.00% (3/3) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=267, p50=0.548605, p95=1.470013, max=2.414501
- noul |Δ(l_yes - l_no)|: n=87, mean=0.543728, p50=0.434901, p95=1.331601, max=2.259163
- isolated score per-level |Δlevel_fit|: n_levels=10, mean=0.014117, p50=0.010609, p99=0.042432, max=0.044294

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 87 | 0.057802 | 1.339e-18 | 0.998847 | 0.999447 |
| 1 | 87 | 0.053892 | 0.020956 | 0.317196 | 0.323285 |
| 3.185 | 87 | 0.034227 | 0.026923 | 0.115145 | 0.127057 |

### torch-bf16 vs bf16

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 85 | 98.82% (84/85) | 97.65% (83/85) | 0.003240 | 0.008107 | 0.008315 | 5.055e-05 | 3.963e-05 | 0.000193 |
| score | 88 | 100.00% (88/88) | 100.00% (88/88) | 0.003489 | 0.009103 | 0.009165 | 4.948e-05 | 3.338e-05 | 0.000243 |
| noul | 87 | 100.00% (87/87) | 100.00% (87/87) | 0.002988 | 0.047617 | 0.216172 | 0.002053 | 0 | 0.143995 |
| all | 260 | 99.62% (259/260) | 99.23% (258/260) | 0.003240 | 0.013088 | 0.216172 | 0.000720 | 1.662e-05 | 0.143995 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 227 | 100.00% (227/227) | 67 / 100.00% (67/67) | 77 / 100.00% (77/77) | 83 / 100.00% (83/83) |
| [0.05,0.2) | 29 | 96.55% (28/29) | 15 / 93.33% (14/15) | 10 / 100.00% (10/10) | 4 / 100.00% (4/4) |
| <0.05 | 4 | 100.00% (4/4) | 3 / 100.00% (3/3) | 1 / 100.00% (1/1) | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=267, p50=0.045286, p95=0.108604, max=0.157959
- noul |Δ(l_yes - l_no)|: n=87, mean=0.034636, p50=0.029713, p95=0.079412, max=0.106265
- isolated score per-level |Δlevel_fit|: n_levels=10, mean=0.002189, p50=0.001856, p99=0.005323, max=0.005348

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 87 | 0.002988 | 1.058e-21 | 0.047617 | 0.216172 |
| 1 | 87 | 0.003712 | 0.002362 | 0.020987 | 0.026179 |
| 3.185 | 87 | 0.002243 | 0.002081 | 0.006649 | 0.008329 |

## 7. Realistic teacher set (`cases-teacher-v1`, 500 questions per type)

Built from the pinned `decider-src/teacher_data/` as described in §3: 46,782 gold-labelled
candidates, 0 skipped/filtered; stratified by `(source, recipe)`; 1,500 questions (500
choice / 500 score / 500 noul), golds in the sidecar `cases-teacher-v1-golds.jsonl`.
Q8_0 full (1,500), Q4_K_M and BF16 GGUF on subset900 (300/type), torch BF16 on subset300
(100/type). **Risk note:** `teacher_data` is not held out, and 27/500 teacher choice cases
contain the gold option name verbatim in the state.

### 7.1 Gold accuracy / NLL / ECE (under pinned v12 config)

Under pinned v12 config (`oracle-out/eval-teacher-all.{md,json}`; counts differ because
Q8_0 is full 1,500, Q4_K_M/BF16 are subset900, torch is subset300):

| backend | type | n | accuracy | mean confidence | NLL | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q8_0 full | choice | 500 | 0.8680 | 0.8209 | 0.4206 | 0.0471 |
| Q8_0 full | score | 500 | 0.8500 | 0.6405 | 0.5460 | 0.2106 |
| Q8_0 full | noul | 500 | 0.7460 | 0.9994 | 23.6576 | 0.2534 |
| Q8_0 full | all | 1500 | 0.8213 | 0.8203 | 8.2081 | 0.1647 |
| Q4_K_M subset900 | choice | 300 | 0.8767 | 0.8127 | 0.4421 | 0.0734 |
| Q4_K_M subset900 | score | 300 | 0.8667 | 0.6229 | 0.5796 | 0.2437 |
| Q4_K_M subset900 | noul | 300 | 0.7500 | 0.9966 | 23.4952 | 0.2519 |
| Q4_K_M subset900 | all | 900 | 0.8311 | 0.8107 | 8.1723 | 0.1817 |
| BF16 GGUF subset900 | choice | 300 | 0.8800 | 0.8176 | 0.4279 | 0.0752 |
| BF16 GGUF subset900 | score | 300 | 0.8600 | 0.6448 | 0.5481 | 0.2170 |
| BF16 GGUF subset900 | noul | 300 | 0.7567 | 0.9997 | 23.9837 | 0.2430 |
| BF16 GGUF subset900 | all | 900 | 0.8322 | 0.8207 | 8.3199 | 0.1752 |
| torch BF16 subset300 | choice | 100 | 0.8700 | 0.8148 | 0.4775 | 0.0971 |
| torch BF16 subset300 | score | 100 | 0.8000 | 0.6234 | 0.6286 | 0.1820 |
| torch BF16 subset300 | noul | 100 | 0.7600 | 1.0000 | 24.0750 | 0.2400 |
| torch BF16 subset300 | all | 300 | 0.8100 | 0.8127 | 8.3937 | 0.1710 |

With the documented calibrated noul T=3.185 on the Q8_0 full teacher set
(`oracle-out/eval-teacher-q8_0-full-noul3185.*`), noul accuracy 0.7460, mean confidence
0.8620, NLL 0.5289, ECE 0.1160; all 0.8213 / 0.7745 / 0.4985 / 0.0715. As expected, the
default v12 noul T=0.05 gives very high NLL/ECE on teacher golds because wrong/uncertain
yes/no answers are pushed to probability ~0; choice and score under the same v12 config are
reasonable (Q8_0 full choice NLL 0.4206 / ECE 0.0471; score NLL 0.5460 / ECE 0.2106).

### 7.2 Differential metrics on the common 300-question subset

### torch-bf16 vs q8_0

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 100 | 100.00% (100/100) | 100.00% (100/100) | 0.005502 | 0.029586 | 0.034250 | 0.000227 | 7.471e-05 | 0.002510 |
| score | 100 | 98.00% (98/100) | 98.00% (98/100) | 0.004881 | 0.020344 | 0.028382 | 0.000147 | 6.012e-05 | 0.001780 |
| noul | 100 | 100.00% (100/100) | 100.00% (100/100) | 1.701e-05 | 2.068e-05 | 0.001697 | 2.403e-05 | 0 | 0.002402 |
| all | 300 | 99.33% (298/300) | 99.33% (298/300) | 0.003467 | 0.025620 | 0.034250 | 0.000133 | 1.947e-05 | 0.002510 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 296 | 100.00% (296/296) | 99 / 100.00% (99/99) | 97 / 100.00% (97/97) | 100 / 100.00% (100/100) |
| [0.05,0.2) | 4 | 50.00% (2/4) | 1 / 100.00% (1/1) | 3 / 33.33% (1/3) | 0 / n/a |
| <0.05 | 0 | n/a | 0 / n/a | 0 / n/a | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=606, p50=0.063229, p95=0.230287, max=0.507288
- noul |Δ(l_yes - l_no)|: n=100, mean=0.069851, p50=0.056050, p95=0.164661, max=0.507288
- isolated score per-level |Δlevel_fit|: n_levels=406, mean=0.003315, p50=0.001615, p99=0.021408, max=0.042830

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 100 | 1.701e-05 | 5.027e-73 | 2.068e-05 | 0.001697 |
| 1 | 100 | 0.002242 | 2.571e-05 | 0.032046 | 0.081568 |
| 3.185 | 100 | 0.002626 | 0.001053 | 0.033177 | 0.037993 |

### torch-bf16 vs q4_k_m

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 100 | 99.00% (99/100) | 99.00% (99/100) | 0.031642 | 0.144573 | 0.156305 | 0.006779 | 0.002459 | 0.062681 |
| score | 100 | 98.00% (98/100) | 98.00% (98/100) | 0.037245 | 0.118746 | 0.133148 | 0.006868 | 0.003413 | 0.053464 |
| noul | 100 | 97.00% (97/100) | 97.00% (97/100) | 0.031172 | 1.000000 | 1.000000 | 0.660439 | 0 | 27.631021 |
| all | 300 | 98.00% (294/300) | 98.00% (294/300) | 0.033353 | 0.164723 | 1.000000 | 0.224695 | 0.001322 | 27.631021 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 296 | 98.99% (293/296) | 99 / 100.00% (99/99) | 97 / 100.00% (97/97) | 100 / 97.00% (97/100) |
| [0.05,0.2) | 4 | 25.00% (1/4) | 1 / 0.00% (0/1) | 3 / 33.33% (1/3) | 0 / n/a |
| <0.05 | 0 | n/a | 0 / n/a | 0 / n/a | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=606, p50=0.459810, p95=1.558386, max=3.008622
- noul |Δ(l_yes - l_no)|: n=100, mean=0.604198, p50=0.451625, p95=1.543966, max=3.715439
- isolated score per-level |Δlevel_fit|: n_levels=406, mean=0.026021, p50=0.012583, p99=0.175857, max=0.270848

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 100 | 0.031172 | 2.997e-70 | 1.000000 | 1.000000 |
| 1 | 100 | 0.024729 | 0.000275 | 0.630316 | 0.645154 |
| 3.185 | 100 | 0.023244 | 0.009299 | 0.236136 | 0.277086 |

### torch-bf16 vs bf16

Tie-aware agreement (reference torch BF16: eps = 1 BF16 ulp at p_max = 2^(floor(log2 p_max)-7)). Δp is per-question max over options; percentiles use numpy.percentile(method='linear').

| type | n | tie-aware agree | strict agree | Δp/q mean | Δp/q p99 | Δp/q max | KL mean | KL median | KL max |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 100 | 100.00% (100/100) | 100.00% (100/100) | 0.002357 | 0.011106 | 0.011937 | 3.859e-05 | 1.358e-05 | 0.000432 |
| score | 100 | 100.00% (100/100) | 100.00% (100/100) | 0.002322 | 0.008359 | 0.010418 | 3.063e-05 | 1.918e-05 | 0.000340 |
| noul | 100 | 100.00% (100/100) | 100.00% (100/100) | 7.734e-05 | 8.119e-05 | 0.007731 | 4.656e-05 | 0 | 0.004655 |
| all | 300 | 100.00% (300/300) | 100.00% (300/300) | 0.001586 | 0.010222 | 0.011937 | 3.859e-05 | 7.409e-06 | 0.004655 |

#### Margin buckets on raw reference logits (top1-top2)

| margin bucket | n | tie-aware agree | choice n/agree | score n/agree | noul n/agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| >=0.2 | 296 | 100.00% (296/296) | 99 / 100.00% (99/99) | 97 / 100.00% (97/97) | 100 / 100.00% (100/100) |
| [0.05,0.2) | 4 | 100.00% (4/4) | 1 / 100.00% (1/1) | 3 / 100.00% (3/3) | 0 / n/a |
| <0.05 | 0 | n/a | 0 / n/a | 0 / n/a | 0 / n/a |

#### Logit-space metrics

- centered row-max |Δlogit| (each row's max subtracted): rows=606, p50=0.038349, p95=0.105120, max=0.266334
- noul |Δ(l_yes - l_no)|: n=100, mean=0.044378, p50=0.035419, p95=0.103899, max=0.266334
- isolated score per-level |Δlevel_fit|: n_levels=406, mean=0.001551, p50=0.000960, p99=0.009549, max=0.016848

#### Noul Δp at T=0.05, T=1 and T=3.185

| T | n | mean | p50 | p99 | max |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.05 | 100 | 7.734e-05 | 3.181e-73 | 8.118e-05 | 0.007730 |
| 1 | 100 | 0.000680 | 1.788e-05 | 0.012530 | 0.019873 |
| 3.185 | 100 | 0.001371 | 0.000843 | 0.010778 | 0.014575 |

## 8. `decide_gguf.py` cross-check (Choice-only, not the GGUF oracle)

To avoid mislabelling the oracle: `decide_gguf.py` (pinned, sha `4ffa9859...`) is the
standalone GGUF script; it reads every question as Choice at the Choice temperature
(2.465), builds all questions into one prompt row via `decider.prompt.build` with
`max_ctx_tokens=1536`, and calls one `llama_decode` per prompt. It is not used for the main
GGUF oracle. `ref_decider.py --backend decide_gguf` imports the pinned script and runs
`GGUFDecider` literally on 20 single-question choice-only cases-v1 cases with state tokens
≤ 1536 (the cap applies to the state; the full prompt may exceed it)
(`cases-v1-decide-gguf.json`; narrow/wide 11..255, JSON, unicode, near-1536 state).

Result (`oracle-out/diff-decide-gguf-crosscheck.md`; reference is the GGUF Q8_0 oracle slice
`decide_gguf-ref-q8_0.jsonl`, float32 eps=0):

| cases | prompt ids + slots equal | argmax agree | max centered |Δlogit| | max per-question |Δp| | KL mean |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 20/20 | 20/20 (100%) | 0.0 | 5.575e-08 | 6.137e-15 |

The raw letter logits are bit-identical (max centered diff 0, all 20 rows); the tiny Δp is
float64 vs float32 softmax. Note `decide_gguf.py` returns the displayed option string as
`choice`, whereas `system_one` returns the criteria name when criteria carry descriptions
(same option index; our comparison uses `dists`/argmax).

## 9. v11/v12 `decider_config.json` discrepancy

### 9.1 Field-by-field diff

Both v12 repos (PyTorch revision `7614a6c7...` and GGUF revision `0df001b8...`) ship the
same `decider_config.json` (sha256 `bbe0f382...`), byte-identical. Its `"version"` field
still says **`"2b-v11"`** and `"release_date": "2026-09-24"`, while files/README are v12
(2026-10-20). The v12 config keeps old v11 temperatures under `parent_temperature*` and adds
`temperature_fit`, `noul_temperature_note`, `images: true`.

| field | v11 config (`6e4891f2...`) | v12 config (`bbe0f382...`) |
| --- | --- | --- |
| `temperature` | `1.145` | `2.515` |
| `temperature_by_type` | `{"choice": 1.164, "noul": 1.624, "score": 1.124}` | `{"choice": 2.465, "noul": 0.05, "score": 2.833}` |
| `temperature_by_options` / `temperature_schema_first*` | absent | absent |
| `isolated_levels` | `true` | `true` (same) |
| `neutralize_none` | `false` | `false` (same) |
| `layout` | `"plain"` | `"plain"` (same) |
| `max_state_tokens` / `max_options` | `32768` / `255` | `32768` / `255` (same) |
| `schema_first` / `schema_first_trained` | `false` / `false` | `false` / `false` (same) |
| `version` | `"2b-v11"` | `"2b-v11"` (stale in both; cannot distinguish) |
| `release_date` | `"2026-09-24"` | `"2026-09-24"` (stale in v12) |
| `base`, `parent`, `stage`, `requires` | v11 text | identical v11 text |
| `parent_temperature` | absent | `1.145` (= v11) |
| `parent_temperature_by_type` | absent | `{"choice": 1.164, "noul": 1.624, "score": 1.124}` (= v11) |
| `temperature_fit` | absent | rows choice 1307/noul 228/score 65; fitted NLL 0.7635/0.3636/0.8234 |
| `noul_temperature_note` | absent | Noul T 0.05 for JevBench; calibrated noul T = 3.185 |
| `images` | absent | `true` |
| `abstain_below` | absent from both | absent from both |

Only the temperatures differ behaviorally; `isolated_levels`, `neutralize_none`, `layout`,
`max_state_tokens`, `max_options` are identical and neither config has `abstain_below`.

### 9.2 Effect on oracle logits: decisions and probabilities

Recomputed from raw logits of the full 512-case Q8_0 run (677 questions: 341 choice, 167
score, 169 noul; `oracle-out/config-v11-vs-v12-full.{md,json}`):

| type | n | argmax changes | max \|Δp\| | mean \|Δp\| | mean per-question max \|Δp\| | mean KL(v11‖v12) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| choice | 341 | 0 | 0.586161 | 0.027837 | 0.162962 | 0.135622 |
| score | 167 | 0 | 0.480216 | 0.094587 | 0.194654 | 0.137827 |
| noul | 169 | 0 | 0.454868 | 0.178814 | 0.178814 | 3.406042 |
| all | 677 | 0 | 0.586161 | 0.044837 | 0.174737 | 0.952563 |

Zero decision changes: positive temperature scaling alone is monotone and all structural
flags are identical (no ties). Largest shift 0.586161 at case 186 (`wide_10`, choice). On the
options fixture (260 questions: 85 choice/88 score/87 noul) recomputation also gives 0
argmax changes; max |Δp| 0.471492, mean |Δp| 0.074162, mean KL 1.369100
(`config-v11-vs-v12-options.*`). Noul KL is large because T drops from 1.624 to 0.05.

### 9.3 Effect on labelled calibration (teacher_data sample)

Earlier 60-per-type labelled sample (180 questions, 362 rows; same `labeled-teacher-golds.jsonl`),
recomputed from Q8_0 raw logits under v11, v12 and v12 with the documented calibrated noul
T=3.185 (`eval_gold.py`):

| config | type | n | accuracy | mean confidence | NLL | ECE (10-bin) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| v11 | choice | 60 | 0.9000 | 0.9315 | 0.5919 | 0.1329 |
| v11 | score | 60 | 0.7333 | 0.7976 | 0.4541 | 0.0817 |
| v11 | noul | 60 | 0.7333 | 0.9674 | 0.8173 | 0.2341 |
| v11 | all | 180 | 0.7889 | 0.8988 | 0.6211 | 0.1333 |
| v12 | choice | 60 | 0.9000 | 0.8295 | 0.4527 | 0.0804 |
| v12 | score | 60 | 0.7333 | 0.6079 | 0.6119 | 0.1913 |
| v12 | noul | 60 | 0.7333 | 1.0000 | 25.4154 | 0.2667 |
| v12 | all | 180 | 0.7889 | 0.8125 | 8.8267 | 0.1614 |
| v12 + noul T=3.185 | noul | 60 | 0.7333 | 0.8827 | 0.5284 | 0.1551 |
| v12 + noul T=3.185 | all | 180 | 0.7889 | 0.7733 | 0.5310 | 0.0758 |

Notes: `teacher_data/` is the decider repo's own teacher-written labelled data (likely in or
near the training mixture; not held-out) and n=60/type is small; descriptive only. Under v12
config choice NLL/ECE improve on this sample (0.5919/0.1329 -> 0.4527/0.0804), while score
calibration worsens markedly (NLL 0.4541 -> 0.6119, ECE 0.0817 -> 0.1913), and noul at
T=0.05 becomes near-deterministic: mean confidence 1.0000 and NLL 25.4154 because wrong or
uncertain yes/no golds are pushed to ~0 probability (ECE 0.2341 -> 0.2667). That matches the
v12 card's warning that Noul T=0.05 sacrifices calibration for JevBench's band rule; using
the documented calibrated noul T=3.185 restores noul likelihood/calibration on this sample
(NLL 0.5284, ECE 0.1551, mean confidence 0.8827). Argmax changes are 0/180 under all three
temperature sets; v11->v12 probability shifts on this sample (mean |Δp| / mean per-question
max / max / mean KL): choice 0.0454/0.1027/0.2445/0.0810, score
0.0998/0.1924/0.3821/0.1763, noul 0.0326/0.0326/0.2395/0.7866, all
0.0637/0.1092/0.3821/0.3480.

### 9.4 Recommendation for the native adapter

The config is determinable: the pinned v12 revision itself ships the v12 config, backed by
the v12 README (2026-10-20) and the old values parked under `parent_temperature*`. The native
Decider adapter for `Mapika/decider-2b` revision
`7614a6c7ea5a047aa7d7bcfb1a0015469381c3e3` / GGUF revision
`0df001b8fe4e5298c5dd45d875d3795fcdaea0ab` **must use**:

- `temperature`: `2.515`
- `temperature_by_type`: `{"choice": 2.465, "noul": 0.05, "score": 2.833}` (state-first)
- `isolated_levels`: `true`
- `neutralize_none`: `false`
- `layout`: `"plain"`
- `max_state_tokens`: `32768`, `max_options`: `255`

Concretely:
1. Do **not** key behavior on `decider_config.json` `"version"`: it says `"2b-v11"` in both
   v11 and v12 configs (decider-ai likewise reports model `"decider-2b-v11"` even for v12).
   Key on the pinned revision/config file (v12 config sha256 `bbe0f382...`) or embed the v12
   values for this revision; store the stale version only as a display/label field
   (`config_version_label`), never as identity.
2. Using v11 temperatures instead would not change argmax on any of the 677 cases-v1 oracle
   questions, but would shift probabilities by up to 0.586 (mean KL(v11‖v12) 0.953 nats; noul
   mean KL 3.406), move noul NLL from 25.42 under v12 to 0.82 under v11 on the labelled
   sample, and disagree with both official oracles (which load the pinned v12 config).
3. Keep Noul T=0.05 as default for parity with the v12 oracle; expose the card's documented
   calibrated noul T=3.185 only as an explicit non-default mode.
4. No `abstain_below` key exists in either config; keep the API's unsupported-capability
   rejection for abstain_below > 0 (no cases here use it), and keep state-first plain layout
   with the config's isolated Score readout.

## 10. Provenance verification

Every final result JSONL in `oracle-out/` has one `provenance` tuple; `stats.py --results ...`
prints `provenance_count: 1` and the tuple `(model_sha256, config_sha256,
config_version_label, decider_ai_commit, llama_cpp_python_version,
llama_cpp_vendored_commit, torch_version)`. Example for the full Q8_0 cases-v1 run:
`b89b9bed...`, `bbe0f382...`, `2b-v11`, `91b6fa9b...`, `0.3.36`,
`0c1e5709...`, `2.16.0+cpu`.

## 11. Acceptance gate and self-tests (`diff.py --gate`)

`diff.py` is the SO-M04/SO-M05b acceptance gate:
`diff.py --ref <GGUF oracle> --test native=<native results> --gate --profile calibrated-v2`.
**`calibrated-v2` (canonical sha256 `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`)
is the acceptance profile chosen by the user; `design-v1` (sha `3fed57c8...`) is kept for
reference only.** The same unchanged `calibrated-v2` also governs Decider Q4_K_M against the
pinned dequantized F32 oracle (§15). `calibrated-v3` is a **REJECTED candidate**, not an acceptance profile
(AUDITOR evidence in §14); it remains pinned only so old outputs stay reproducible and
`--gate --profile calibrated-v3` prints a warning saying so.

### 11.1 Strict validation, identity, provenance and report-only flags

- No silent drops: missing case/question, option-count/shape mismatch, unequal row logit
  length (`len(logits[k]) != nopts[k]`; no min-length truncation), differing scoring-row
  count, duplicate `case_index` in either file, malformed JSON, non-finite JSON constants
  (NaN/Infinity), missing `case_index`, malformed index entries, non-dict
  `question_types`/`config` and non-finite/negative/non-normalised probabilities are hard
  errors; all errors are listed and exit code is 2 (no traceback). Fatal validation errors
  (non-numeric logit, non-dict `question_types`, malformed rows/index/dists/config) skip the
  shape and binding checks for that case. The CLI wraps `main` so any unexpected exception
  exits 2 with a one-line `ERROR:` message (traceback only with `--debug`); no traceback ever
  exits 1.
- Identity checks require identical per-case `index`, `question_types`, and per-row `ids`,
  `slots`, `nopts`, `types`, `candidate_ids`.
- Provenance checks require equal `model_sha256` and `config_sha256` unless
  `--allow-cross-model` is given.
- Binding: the test file's distributions are recomputed from its own row logits using
  decider-ai's `TT.slot_temperatures(TT.for_items(T, m, items), items)` (so
  `temperature_by_options` and schema-first settings are honoured) and `combine_isolated` for
  isolated levels (torch float32 `scaled_softmax`), requiring max |Δp| <= 1e-6. **Served
  answers are bound under `--gate`**: the served pick must equal the lowest-index argmax of
  recomputed p; choice names are mapped to option indices through the reference option order
  (not the test dict's key order); served probability values (choice probabilities, noul
  value, score probabilities) must match recomputed p within `format_answer`'s 4-decimal
  rounding (one unit in the last digit). Tie-breaks are read from `answers`
  (choice/noul/score), not `argmax(p)`. In strict validation (no `--gate`) a binding mismatch
  exits 2; under `--gate` binding errors are reported as a FAIL gate row (exit 1) and Δp
  metrics are computed from the recomputed test dists.
- `--allow-partial` and `--allow-cross-model` are **report-only**. They are rejected when
  combined with `--gate`: `--gate --allow-partial` and `--gate --allow-cross-model` print a
  usage error and exit **2**. `--allow-partial` downgrades missing/mismatched structure only
  in report mode (counted as misses/disagreements in the report; it cannot produce a gate
  PASS because it is refused with `--gate`).
- Commands: `PYTHONPATH=tools/systemone $V/python -m unittest discover -s tools/systemone -p
  "test_diff.py" -v` (49 tests, all pass; covers every validation error, fatal-error
  no-traceback/wrapper behavior, identity field, provenance mismatch, duplicate case,
  non-finite/malformed input, dists and served-answers binding, option-order mapping,
  B2c dishonest answers, SENTINEL tie-break discriminating [0.51,0.49] served-b case and
  mutant m5, profile pinning/schema/explicit-profile, by_options/schema-first binding,
  combined gate flags exit 2, tie-break from answers, empty-bucket failures, all three
  profiles, all AUDITOR perturbations, bias attacks, noise-envelope model-sha, backfill
  fingerprint, gate_selftest malformed reporting, and SENTINEL distorted-dists p^0.45).

### 11.2 Versioned gate profiles (pinned)

Thresholds live only in `tests/fixtures/systemone/gate-profiles.json`. `--gate` requires an
explicit `--profile NAME` (no default). Profile names are pinned by canonical sha256
hard-coded in `diff.py`; under `--gate`, a profile whose canonical sha differs from the
pinned value exits 2 (no override flag). Profiles are schema-validated at load: required
keys, numeric finite non-negative types, and every margin bucket must have exactly one of
`require_agreement` (number in (0,1]), `max_miss_fraction` (number in [0,1]) or
`report_only: true`, plus at least one non-report bucket with `require_nonempty: true`;
schema failures exit 2. The gate prints the profile name and its sha256 in the table header,
gate result line and JSON output.

| profile | status | centered p95 / max | noul max | margin buckets | Δp/q mean / p99 | tie-break |
| --- | --- | --- | --- | --- | --- | --- |
| `design-v1` (`3fed57c8...`) | reference only | <=0.05 / <=0.15 | <=0.05 | >=0.2: 100%; [0.05,0.2): >=99%; <0.05 report-only | <=0.01 / <=0.05 | strict lowest-index 0 violations |
| `calibrated-v2` (`8084b970...`) | **acceptance profile chosen by the user** | <=0.20 / <=0.50 | <=0.30 | >=0.3: 100%; [0.1,0.3): misses <= floor(0.01*n); <0.1 report-only | <=0.01 / <=0.05 | strict lowest-index 0 violations |
| `calibrated-v3` (`a09958a5...`) | **REJECTED candidate, not an acceptance profile** | same as v2 | same as v2 | same as v2 | same as v2 | strictly lower-index 0 violations |

`calibrated-v3` is `calibrated-v2` plus systematic-bias gates derived from the 10-case
noise envelope (§14): noul served-temperature Δp (served temperature from reference config
`temperature_by_type.noul`; T=0.05 for v12) p99 <=0.23 and max <=0.25; |signed mean
Δ(l_yes-l_no)| over noul rows <=0.06 (X); per-type/per-position centered logit |signed mean|
<=0.10 (Y, cells with n>=5); choice per-option-index raw logit |signed mean| <=0.08 (Z,
indices with n>=5). **AUDITOR recommends NOT adopting it**: (1) the served noul Δp gate
false-fails legitimate llama.cpp CPU fa-off runs on full sets because questions near the
boundary amplify Δp at T=0.05 (cases-v1 case 420: 0.311; teacher case 706: 0.334);
(2) the Z gate uses raw Δ, so a uniform +0.125 logit shift (softmax-invariant, Δp≈1e-7)
fails it. It is kept pinned only for historical reproducibility; `--gate --profile
calibrated-v3` prints a warning that it is not an acceptance profile. `calibrated-v2`
content and sha256 were not modified.

Empty-bucket rule: the top margin bucket (`>=0.2` for design-v1, `>=0.3` for calibrated-v2/v3)
and the centered logit rows require `n > 0`, otherwise the gate FAILs and the output says
`requires n>0` / `rows=0 (requires n>0)`. Lower margin buckets with n=0 pass vacuously;
noul max with n=0 passes vacuously. Margin agreement is tie-broken using served decisions
from answers; strict lowest-index tie-break applies to GGUF references (`eps=0`), and any
different tied pick increments `tie_break_violations`.

The `[0.05,0.2)` buckets are small — Q8_0 n=55/22/8 and Q4_K_M n=23/21/15 for
cases-v1/options/teacher respectively — so `>= 99%` means 100% in practice (one miss out of
22 is already 95.5%, out of 55 is 98.2%). Gate self-tests on those reference files are all
100% in every bucket.

### 11.3 Gate self-test: every GGUF reference file against itself (all profiles)

`python tools/systemone/gate_selftest.py --results-dir $OUT --out-dir $OUT/gate-selftest-r4
--profiles design-v1,calibrated-v2,calibrated-v3`
runs `diff.py --gate --profile P` on every GGUF result file in `oracle-out/` against itself
under all three profiles; it requires `--out-dir`, reports malformed `.jsonl` files as ERROR
rows rather than skipping them, and reads JSON output instead of parsing markdown. The
round-4 self-gate result is 21 files x 3 profiles = 63 runs, all PASS/exit 0, 0
`tie_break_violations` (§14.3).
`diff.py` JSON output rather than markdown. Full outputs are saved to
`$OUT/gate-selftest/gate-selftest-all-gguf.md` and summary to `gate-selftest-summary.json`.

| GGUF reference file | cases / questions | design-v1 | calibrated-v2 | tie_break_violations |
| --- | ---: | --- | --- | ---: |
| `decide_gguf-q8_0-choice.jsonl` | 20 / 20 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `decide_gguf-ref-q8_0.jsonl` | 20 / 20 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `gguf-bf16-subset.jsonl` | 128 / 164 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `gguf-q4_k_m-subset.jsonl` | 128 / 164 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `gguf-q8_0-full.jsonl` | 512 / 677 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `gguf-q8_0-subset.jsonl` | 128 / 164 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `labeled-teacher-q8_0.jsonl` | 180 / 180 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `options-gguf-bf16.jsonl` | 64 / 260 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `options-gguf-q4_k_m.jsonl` | 64 / 260 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `options-gguf-q8_0.jsonl` | 64 / 260 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `smoke-verify-gguf-q8_0.jsonl` | 5 / 5 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `smoke-verify-options-gguf-q8_0.jsonl` | 5 / 25 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-bf16-subset300.jsonl` | 300 / 300 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-bf16-subset900.jsonl` | 900 / 900 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-q4_k_m-subset300.jsonl` | 300 / 300 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-q4_k_m-subset900.jsonl` | 900 / 900 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-q8_0-full.jsonl` | 1500 / 1500 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-q8_0-subset300.jsonl` | 300 / 300 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `teacher-gguf-q8_0-subset900.jsonl` | 900 / 900 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `verify-candidate-ids-options.jsonl` | 5 / 11 | exit 0 PASS | exit 0 PASS | 0 / 0 |
| `verify-candidate-ids-v1.jsonl` | 5 / 5 | exit 0 PASS | exit 0 PASS | 0 / 0 |

All self-comparisons have centered row-max |Δlogit| p95=max=0, noul max=0, Δp/q mean=p99=0, tie_break_violations=0 and 100% agreement in every non-empty margin bucket under both profiles. Primary reference gate details:

| file | profile | centered p95/max | noul max | top bucket n/agree | mid bucket n/misses | report bucket n/agree | Δp/q mean/p99 | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gguf-q8_0-full.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 601/601 1.0 | 55/55 | 21/21 | 0.0 / 0.0 | exit 0 PASS |
| `gguf-q8_0-full.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 567/567 1.0 | misses=0, allowed=0 | 42/42 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-q8_0.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 234/234 1.0 | 22/22 | 4/4 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-q8_0.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 225/225 1.0 | misses=0, allowed=0 | 11/11 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-q8_0-full.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 1484/1484 1.0 | 8/8 | 8/8 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-q8_0-full.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 1471/1471 1.0 | misses=0, allowed=0 | 12/12 | 0.0 / 0.0 | exit 0 PASS |
| `gguf-q4_k_m-subset.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 132/132 1.0 | 23/23 | 9/9 | 0.0 / 0.0 | exit 0 PASS |
| `gguf-q4_k_m-subset.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 124/124 1.0 | misses=0, allowed=0 | 15/15 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-q4_k_m.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 233/233 1.0 | 21/21 | 6/6 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-q4_k_m.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 222/222 1.0 | misses=0, allowed=0 | 16/16 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-q4_k_m-subset900.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 883/883 1.0 | 15/15 | 2/2 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-q4_k_m-subset900.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 878/878 1.0 | misses=0, allowed=0 | 6/6 | 0.0 / 0.0 | exit 0 PASS |
| `gguf-bf16-subset.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 141/141 1.0 | 14/14 | 9/9 | 0.0 / 0.0 | exit 0 PASS |
| `gguf-bf16-subset.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 130/130 1.0 | misses=0, allowed=0 | 12/12 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-bf16.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 227/227 1.0 | 27/27 | 6/6 | 0.0 / 0.0 | exit 0 PASS |
| `options-gguf-bf16.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 217/217 1.0 | misses=0, allowed=0 | 14/14 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-bf16-subset900.jsonl` | design-v1 | 0.0 / 0.0 | 0.0 | 886/886 1.0 | 11/11 | 3/3 | 0.0 / 0.0 | exit 0 PASS |
| `teacher-gguf-bf16-subset900.jsonl` | calibrated-v2 | 0.0 / 0.0 | 0.0 | 881/881 1.0 | misses=0, allowed=0 | 6/6 | 0.0 / 0.0 | exit 0 PASS |


### 11.4 Perturbation self-test (expected vs got exit code, both profiles)

Round-3 table preserved for history; the round-4 table under `calibrated-v2` and
`calibrated-v3` (including the new bias/binding/malformed attacks) is in §14.4.

Fixtures are generated in temp dirs in `test_diff.py` from `options-gguf-q8_0.jsonl`
(committed small real slot−1 fixture for the real slot−1 case; SENTINEL distorted-dists uses
`p^0.45` renormalised on every question). Strict `--gate` exit codes: validation = 2, gate
fail = 1. (`--gate` rejects report-only flags with usage error 2; `--allow-partial` alone
still exits 0 for report mode.)

| ID | expected design-v1 | got design-v1 | got calibrated-v2 | result |
| --- | ---: | ---: | ---: | --- |
| A | 2 | 2 | 2 | OK |
| B | 2 | 2 | 2 | OK |
| D | 2 | 2 | 2 | OK |
| E | 2 | 2 | 2 | OK |
| I | 2 | 2 | 2 | OK |
| I2 | 2 | 2 | 2 | OK |
| I3 | 2 | 2 | 2 | OK |
| J | 2 | 2 | 2 | OK |
| J2 | 2 | 2 | 2 | OK |
| J2b | 2 | 2 | 2 | OK |
| J3 | 2 | 2 | 2 | OK |
| K | 2 | 2 | 2 | OK |
| L2 | 2 | 2 | 2 | OK |
| L3 | 2 | 2 | 2 | OK |
| L4 | 2 | 2 | 2 | OK |
| M | 2 | 2 | 2 | OK |
| M2 | 2 | 2 | 2 | OK |
| N | 2 | 2 | 2 | OK |
| P | 2 | 2 | 2 | OK |
| S | 2 | 2 | 2 | OK |
| T | 2 | 2 | 2 | OK |
| W | 2 | 2 | 2 | OK |
| C | 1 | 1 | 1 | OK |
| F | 1 | 1 | 1 | OK |
| G | 1 | 1 | 1 | OK |
| O | 1 | 1 | 1 | OK |
| Q | 1 | 1 | 1 | OK |
| R | 1 | 1 | 1 | OK |
| U | 1 | 1 | 1 | OK |
| sentinel_p045 | fail (1 under gate; 2 validation-only) | 1 | 1 | OK (fails both) |

Notes: C/F/G/O/Q/R/U reach gate FAIL (exit 1) because `--gate` reports logits/dists/answers binding mismatches as a FAIL gate row; in validation-only mode (no `--gate`) those same binding mismatches exit 2. Strict validation IDs exit 2 under both profiles. SENTINEL distorted-dists p^0.45 exits 2 without `--gate` and 1 with strict `--gate` (binding FAIL). H reordered cases is valid and passes (exit 0). `--gate --allow-partial` (and `--gate --allow-cross-model`) exit 2 with usage error.

### 11.5 `candidate_ids` backfill, fingerprinting and 10-case verification

`backfill_candidate_ids.py` added `candidate_ids` to all existing result files without
changing logits, dists or answers. For each file it parsed and fingerprinted
`logits`/`dists`/`answers` before writing, re-read the file after `os.replace`, and asserted
the fingerprints are equal (all 26 files currently pass this re-read check). A fresh Q8_0
oracle run on 10 cases (5 cases-v1 indices 0,1,3,17,183 and 5 options indices 0,7,40,41,45 =
16 rows total) produced candidate_ids identical to the backfilled values: **0 candidate_id
mismatches, 0 logit mismatches**.

## 12. Noise envelope (`noise_envelope.py`)

`tools/systemone/noise_envelope.py` re-scores selected cases from an oracle result with the
same GGUF under llama.cpp variants using a low-level one-row-per-decode re-scorer and writes
oracle-format records with `dists`/`answers` recomputed from the new logits (so binding
validation passes). Variants supported: `threads=N`, `ubatch=N`/`n_ubatch=N`,
`fa=on|off|auto`, `kv=f32|f16`, `dequant-f16=PATH`/`--f16-model PATH`, plus `--gpu-layers`
for a future GPU build. Ran on 10 cases-v1 (`0,2,240,245,312,313,387,391,398,405`) and 10
options cases (`0,6,7,20,40,41,44,45,46,53`) with variants `threads=8`, `ubatch=64`,
`fa=off`; outputs in `oracle-out/noise/`.

| dataset | variant | profile | centered p95 / max | noul max | margin top | margin mid | Δp/q mean / p99 | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1-10 | threads8 | design-v1 | 0.000000 / 0.000000 | 0.000000 | 15/15 1.0 | 2/2 1.0 | 0.000000 / 0.000000 | PASS |
| v1-10 | threads8 | calibrated-v2 | 0.000000 / 0.000000 | 0.000000 | 14/14 1.0 | misses=0, allowed=0 0 | 0.000000 / 0.000000 | PASS |
| v1-10 | ubatch64 | design-v1 | 0.074516 / 0.077065 | 0.051149 | 15/15 1.0 | 2/2 1.0 | 0.001560 / 0.005842 | FAIL |
| v1-10 | ubatch64 | calibrated-v2 | 0.074516 / 0.077065 | 0.051149 | 14/14 1.0 | misses=0, allowed=0 0 | 0.001560 / 0.005842 | PASS |
| v1-10 | faoff | design-v1 | 0.100212 / 0.119192 | 0.119192 | 15/15 1.0 | 2/2 1.0 | 0.002169 / 0.005042 | FAIL |
| v1-10 | faoff | calibrated-v2 | 0.100212 / 0.119192 | 0.119192 | 14/14 1.0 | misses=0, allowed=0 0 | 0.002169 / 0.005042 | PASS |
| options-10 | threads8 | design-v1 | 0.000000 / 0.000000 | 0.000000 | 28/28 1.0 | 6/6 1.0 | 0.000000 / 0.000000 | PASS |
| options-10 | threads8 | calibrated-v2 | 0.000000 / 0.000000 | 0.000000 | 28/28 1.0 | misses=0, allowed=0 0 | 0.000000 / 0.000000 | PASS |
| options-10 | ubatch64 | design-v1 | 0.070841 / 0.111596 | 0.069027 | 28/28 1.0 | 6/6 1.0 | 0.000763 / 0.006485 | FAIL |
| options-10 | ubatch64 | calibrated-v2 | 0.070841 / 0.111596 | 0.069027 | 28/28 1.0 | misses=0, allowed=0 0 | 0.000763 / 0.006485 | PASS |
| options-10 | faoff | design-v1 | 0.114029 / 0.145785 | 0.099395 | 28/28 1.0 | 5/6 0.8333333333333334 | 0.002585 / 0.010215 | FAIL |
| options-10 | faoff | calibrated-v2 | 0.114029 / 0.145785 | 0.099395 | 28/28 1.0 | misses=0, allowed=0 0 | 0.002585 / 0.010215 | PASS |


FA-off centered row-max p95/max: cases-v1 0.1002/0.1192, options 0.1140/0.1458 (close to the AUDITOR's ~0.12–0.14 / 0.14–0.22 envelope; exact values depend on selected cases/build). threads=8 is bit-identical to the oracle on these cases; ubatch=64 has small but measurable differences (design-v1 fails centered p95 in both datasets, calibrated-v2 passes); fa=off fails design-v1 (v1: noul max 0.119>0.05; options: p95 0.114>0.05, margin [0.05,0.2) 5/6=83.3%) and passes calibrated-v2. Per-variant full diff markdown/JSON are in `oracle-out/noise/*--*.md|json`.

## 13. SYCL GPU noise anchor (Round 4, Arc Pro B50)

Round 4 adds a GPU-only noise anchor on the Intel Arc Pro B50 using llama.cpp at pinned commit
`0c1e57098bba43ac29e6e3b677cdceebdd22334f`, compared against the unchanged CPU Q8_0 oracle
(`gguf-q8_0-full.jsonl` / `options-gguf-q8_0.jsonl`) under both gate profiles (`design-v1`
sha256 `3fed57c88d94c2d0f21b3eba679b5ca99b4a4c3c3bb228f690b105e9c6b223b3`, `calibrated-v2`
sha256 `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`). Every GPU command
ran under `flock /tmp/tintero-b50.lock` with `ONEAPI_DEVICE_SELECTOR=level_zero:gpu`; R9700 was
not used and no gate thresholds were changed. All anchor outputs are in `oracle-out/noise-b50/`.

### 13.1 Device, driver and toolchain

| item | value |
| --- | --- |
| GPU | Intel Arc Pro B50 (Battlemage G21, PCI `8086:e212`, subsystem `8086:1114`) |
| kernel driver | `xe` (`lspci -k -s 07:00.0`) |
| SYCL runtime view | `[level_zero:gpu] Intel(R) Arc(TM) Pro B50 Graphics 20.1.0 [1.18.40734+11]`; 128 compute units, 17095 MiB global memory, driver `1.18.40734+11` |
| Level Zero/OpenCL packages | `intel-opencl-icd` and `libze-intel-gpu1` `26.44.40734.11-1~26.04~ppa1`; `libigc2` `2.43.10-1~26.04` |
| host | Ubuntu 26.04.1 LTS, kernel `7.0.0-48-generic` |
| compiler / oneAPI | Intel oneAPI DPC++/C++ `2026.2.1.20261118` (`icx`/`icpx`), oneAPI base toolkit 2026.2 |
| Python venv | `/mnt/pny/Modelos/systemone-ref/venv-ref-sycl` (copy of `venv-ref`); Python 3.12.3, `llama_cpp` 0.3.36 with native SYCL libs via `LLAMA_CPP_LIB_PATH` |
| model | `decider-2b-v12-Q8_0.gguf` (same file as CPU oracle; 24 transformer blocks, llama.cpp device layer assignments 0..24, Q8_0) |

### 13.2 llama.cpp SYCL build

Source `/mnt/pny/Modelos/systemone-ref/llama-sycl-0c1e5709` at commit
`0c1e57098bba43ac29e6e3b677cdceebdd22334f`, build dir
`/mnt/pny/Modelos/systemone-ref/llama-sycl-0c1e5709/build-sycl` (`BUILD_INFO.txt` in the source
root records commit, flags, compiler and hashes).

```bash
cmake -S . -B build-sycl -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DGGML_SYCL=ON -DGGML_SYCL_F16=ON \
  -DCMAKE_C_COMPILER=icx -DCMAKE_CXX_COMPILER=icpx \
  -DBUILD_SHARED_LIBS=ON -DLLAMA_OPENSSL=OFF \
  -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF -DLLAMA_BUILD_COMMON=OFF
```

Cached SYCL defaults from that build: `GGML_SYCL_DNN=ON`, `GGML_SYCL_GRAPH=ON`,
`GGML_SYCL_HOST_MEM_FALLBACK=ON`, `GGML_SYCL_SUPPORT_LEVEL_ZERO_API=ON`. `SYCL_CACHE_PERSISTENT=1`
segfaulted this build and was not set. Library hashes (sha256, in `build-sycl/bin/`):

| library | sha256 |
| --- | --- |
| `libllama.so.0.5.0` (also `libllama.so`) | `9e373eca914f94a186485786174f1d897973b59c6e2901eb54bb18de9f9fda0f` |
| `libggml-sycl.so.0.25.3` (also `libggml-sycl.so`) | `bc128be9cbc1e785953c3d8b7156e7a831c4a803d5966dc5c4f5b450994afcc6` |
| `libggml-base.so.0.25.3` | `ca94f1f54f4789a9ea4ee7c82e72cdd5c7b97c36b858cf3b0603d5dd4bfd04a7` |
| `libggml-cpu.so.0.25.3` | `989d9bca916b08564bbc340062a31226611eee96cbeecc80094168db03a9e805` |
| `libggml.so.0.25.3` | `843004a3d8fadc1e9c3ca766eb34eab28be30e6496d3e35bb7b48d42759290aa` |

### 13.3 Offload proof and SYCL workarounds

Without the embedding override llama.cpp keeps `token_embd`/input `GET_ROWS` on CPU; the
GPU anchor therefore uses `--offload-token-embd`, which sets
`llama_model_params.tensor_buft_overrides` for `token_embd` to
`libggml-sycl.so::ggml_backend_sycl_buffer_type(0)` (SYCL0). Two further SYCL behaviours were
observed and handled explicitly in `noise_envelope.py`:

- With the override, a second decode on the same model/context (even a fresh context from the
  same loaded model) returns all-zero logits. `--reload-model-per-decode` loads and frees a fresh
  model for every output-slot decode.
- With `ubatch=64`, chunked prefill over a row with several output slots retained only the first
  output row and returned zeros for later slots. Scoring one output slot per fresh-model decode
  avoids that path; all reported values use one slot per decode.

Captured logs are in `oracle-out/noise-b50/llama-logs/` (`<label>--<slug>.llama.log`,
`GGML_SCHED_DEBUG=1`; first model load/decode per variant). Every log shows:

```text
Found 1 SYCL devices: ... Intel Arc Pro B50 Graphics ... 17095M ... 1.18.40734+11
llama_prepare_model_devices: using device SYCL0 (Intel(R) Arc(TM) Pro B50 Graphics) ... MiB free
load_tensors: layer   0 assigned to device SYCL0, is_swa = 0
...
load_tensors: layer  24 assigned to device SYCL0, is_swa = 0
done_getting_tensors: tensor 'token_embd.weight' (q8_0) (and 0 others) cannot be used with preferred buffer type SYCL_Host, using SYCL0 instead
tensor token_embd.weight (515 MiB q8_0) buffer type overridden to SYCL0
load_tensors: offloaded 25/25 layers to GPU
load_tensors:        SYCL0 model buffer size =  1908.35 MiB
## SPLIT #0: SYCL0 # 8 inputs: [inp_tokens ...] ...
```

| log | layers assigned SYCL0 | token_embd override | offloaded | SYCL0 model buffer | split backends (# splits) | CPU splits | result |
| --- | ---: | --- | --- | --- | --- | ---: | --- |
| `v1-10--default` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (8) | 0 | PASS |
| `v1-10--faon` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (7) | 0 | PASS |
| `v1-10--faoff` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (7) | 0 | PASS |
| `v1-10--ubatch64` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (12) | 0 | PASS |
| `v1-10-repeat--default` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (8) | 0 | PASS |
| `options-10--default` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (8) | 0 | PASS |
| `options-10--faon` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (7) | 0 | PASS |
| `options-10--faoff` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (7) | 0 | PASS |
| `options-10--ubatch64` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (13) | 0 | PASS |
| `options-10-repeat--default` | 25/25 | SYCL0 | 25/25 | 1908.35 MiB | SYCL0 (8) | 0 | PASS |

All layers `0..24` are assigned to SYCL0, all scheduler splits are `#0: SYCL0`, and there are no
CPU splits or `CPU` lines in any of the ten logs (`llama_context: backend_ptrs.size() = 2` and
`SYCL_Host output buffer size = 0.95 MiB` are llama.cpp's registered backend list / SYCL host
staging output buffer, not a CPU compute split). No layer/op fell back to CPU, so all runs count
as GPU anchors. Machine-readable proof: `oracle-out/noise-b50/offload-proof.{md,json}`.
Noise-envelope records keep real device/backend metadata under `noise.device` /
`noise.backend` only (`gpu:SYCL0` / `llama.cpp SYCL` for B50; `cpu` / `llama.cpp CPU` for
CPU runs) and do not retain the reference oracle's stale `provenance.device` / `dtype`.

### 13.4 Commands

```bash
source /opt/intel/oneapi/setvars.sh
OUT=/mnt/pny/Modelos/systemone-ref/oracle-out
V=/mnt/pny/Modelos/systemone-ref/venv-ref/bin/python

flock /tmp/tintero-b50.lock bash -c '
  set -e
  export OUT=/mnt/pny/Modelos/systemone-ref/oracle-out
  export V_SYCL=/mnt/pny/Modelos/systemone-ref/venv-ref-sycl/bin/python
  export ONEAPI_DEVICE_SELECTOR=level_zero:gpu
  export LLAMA_CPP_LIB_PATH=/mnt/pny/Modelos/systemone-ref/llama-sycl-0c1e5709/build-sycl/bin
  export LD_LIBRARY_PATH=$LLAMA_CPP_LIB_PATH:${LD_LIBRARY_PATH:-}
  export GGML_SCHED_DEBUG=1
  for L in v1-10 options-10; do
    if [ "$L" = v1-10 ]; then REF=$OUT/gguf-q8_0-full.jsonl; IDX=0,2,240,245,312,313,387,391,398,405
    else REF=$OUT/options-gguf-q8_0.jsonl; IDX=0,6,7,20,40,41,44,45,46,53; fi
    $V_SYCL tools/systemone/noise_envelope.py --ref $REF --indices $IDX \
      --label $L --out-dir $OUT/noise-b50 \
      --variant default --variant fa=on --variant fa=off --variant ubatch=64 \
      --gpu-layers -1 --offload-token-embd --reload-model-per-decode \
      --llama-log-dir $OUT/noise-b50/llama-logs --write-ref-subset
    $V_SYCL tools/systemone/noise_envelope.py --ref $REF --indices $IDX \
      --label $L-repeat --out-dir $OUT/noise-b50 --variant default \
      --gpu-layers -1 --offload-token-embd --reload-model-per-decode \
      --llama-log-dir $OUT/noise-b50/llama-logs
  done
'

# diffs against CPU oracle (both profiles), GPU faoff vs faon, and default repeat
for L in v1-10 options-10; do
  for VAR in default faon faoff ubatch64; do
    for P in design-v1 calibrated-v2; do
      $V tools/systemone/diff.py --ref $OUT/noise-b50/$L--ref-subset.jsonl \
        --test $VAR=$OUT/noise-b50/$L--$VAR.jsonl --ref-label gguf-q8_0 --gate --profile $P \
        --md-out $OUT/noise-b50/$L--$VAR--$P.md --json-out $OUT/noise-b50/$L--$VAR--$P.json
    done
  done
  for P in design-v1 calibrated-v2; do
    $V tools/systemone/diff.py --ref $OUT/noise-b50/$L--faon.jsonl \
      --test faoff=$OUT/noise-b50/$L--faoff.jsonl --ref-label faon --gate --profile $P \
      --md-out $OUT/noise-b50/$L--faoff-vs-faon--$P.md \
      --json-out $OUT/noise-b50/$L--faoff-vs-faon--$P.json
    $V tools/systemone/diff.py --ref $OUT/noise-b50/$L--default.jsonl \
      --test repeat=$OUT/noise-b50/$L-repeat--default.jsonl --ref-label default --gate --profile $P \
      --md-out $OUT/noise-b50/$L--repeat-vs-default--$P.md \
      --json-out $OUT/noise-b50/$L--repeat-vs-default--$P.json
  done
done
```

### 13.5 Anchor results vs CPU Q8_0 oracle

All variants use the same Q8_0 model, `n_ctx=40960`, `threads=24`, `kv=f16`, `gpu_layers=-1`;
`default` is `fa=auto`, `ubatch64` is `ubatch=64` with `fa=auto`. `centered` is the centered
row-max `|Δlogit|` p95 / max; margins are the profile's top / mid buckets (counts and observed
agreement or misses); Δp/q is all-question mean / p99. Full reports:
`oracle-out/noise-b50/<dataset>--<variant>--<profile>.md|json`.

| dataset | variant | profile | centered p95 / max | noul max | margin top | margin mid | Δp/q mean / p99 | result |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| v1-10 | default | design-v1 | 0.152482 / 0.179381 | 0.052480 | 15/15 (100%) | 2/2 (100%) | 0.003198 / 0.009531 | FAIL |
| v1-10 | default | calibrated-v2 | 0.152482 / 0.179381 | 0.052480 | 14/14 (100%) | 0 misses (allowed 0) | 0.003198 / 0.009531 | PASS |
| v1-10 | faon | design-v1 | 0.150369 / 0.184209 | 0.046789 | 15/15 (100%) | 2/2 (100%) | 0.003222 / 0.009519 | FAIL |
| v1-10 | faon | calibrated-v2 | 0.150369 / 0.184209 | 0.046789 | 14/14 (100%) | 0 misses (allowed 0) | 0.003222 / 0.009519 | PASS |
| v1-10 | faoff | design-v1 | 0.149788 / 0.185807 | 0.050137 | 15/15 (100%) | 2/2 (100%) | 0.003277 / 0.009639 | FAIL |
| v1-10 | faoff | calibrated-v2 | 0.149788 / 0.185807 | 0.050137 | 14/14 (100%) | 0 misses (allowed 0) | 0.003277 / 0.009639 | PASS |
| v1-10 | ubatch64 | design-v1 | 0.147947 / 0.174490 | 0.052668 | 15/15 (100%) | 2/2 (100%) | 0.003197 / 0.009535 | FAIL |
| v1-10 | ubatch64 | calibrated-v2 | 0.147947 / 0.174490 | 0.052668 | 14/14 (100%) | 0 misses (allowed 0) | 0.003197 / 0.009535 | PASS |
| options-10 | default | design-v1 | 0.132051 / 0.163572 | 0.102206 | 28/28 (100%) | 5/6 (83.33%) | 0.003791 / 0.020164 | FAIL |
| options-10 | default | calibrated-v2 | 0.132051 / 0.163572 | 0.102206 | 28/28 (100%) | 0 misses (allowed 0) | 0.003791 / 0.020164 | PASS |
| options-10 | faon | design-v1 | 0.126624 / 0.199054 | 0.102206 | 28/28 (100%) | 5/6 (83.33%) | 0.003696 / 0.018787 | FAIL |
| options-10 | faon | calibrated-v2 | 0.126624 / 0.199054 | 0.102206 | 28/28 (100%) | 0 misses (allowed 0) | 0.003696 / 0.018787 | PASS |
| options-10 | faoff | design-v1 | 0.136020 / 0.158813 | 0.106578 | 28/28 (100%) | 5/6 (83.33%) | 0.003901 / 0.023162 | FAIL |
| options-10 | faoff | calibrated-v2 | 0.136020 / 0.158813 | 0.106578 | 28/28 (100%) | 0 misses (allowed 0) | 0.003901 / 0.023162 | PASS |
| options-10 | ubatch64 | design-v1 | 0.134188 / 0.156977 | 0.105230 | 28/28 (100%) | 5/6 (83.33%) | 0.003716 / 0.016771 | FAIL |
| options-10 | ubatch64 | calibrated-v2 | 0.134188 / 0.156977 | 0.105230 | 28/28 (100%) | 0 misses (allowed 0) | 0.003716 / 0.016771 | PASS |

All four GPU variants fail `design-v1` on both datasets (centered p95 0.1266–0.1525 > 0.05;
max 0.1570–0.1991 > 0.15; v1 noul max 0.050–0.053 except faon 0.0468; options noul max
0.102–0.107 > 0.05; options mid margin 5/6=83.3% < 99%). All four pass `calibrated-v2` under
the unchanged profile thresholds; options-10 has one margin-[0.05,0.1) answer flip (report-only
under calibrated-v2, 1/2 observed) but `margin [0.1,0.3)` has 0 misses / 0 allowed and the
top bucket is 28/28. No gate thresholds were changed. **The B50 anchor confirms
`calibrated-v2` as the acceptance profile: all four llama.cpp B50 variants (`default`,
`faon`, `faoff`, `ubatch64`) pass on both datasets.** Caveats: these are single-slot decodes
only (forced by the `--reload-model-per-decode` workaround), the GPU repeat is not bitwise
deterministic (max centered Δ ≤0.0098), and centered p95 is 0.1266–0.1525 (≈0.15) against
the calibrated-v2 p95 threshold of 0.20, leaving modest headroom.

### 13.6 GPU FA on vs off

Reference is `faon` (`fa=on`), test is `faoff` (`fa=off`); both compared with `diff.py --gate`
under both profiles.

| dataset | profile | centered p95 / max | noul max | margin top | margin mid | Δp/q mean / p99 | result |
| --- | --- | --- | --- | --- | --- | --- | --- |
| v1-10 | design-v1 | 0.008649 / 0.010627 | 0.010627 | 16/16 (100%) | 1/1 (100%) | 0.000164 / 0.000462 | PASS |
| v1-10 | calibrated-v2 | 0.008649 / 0.010627 | 0.010627 | 15/15 (100%) | 0 misses (allowed 0) | 0.000164 / 0.000462 | PASS |
| options-10 | design-v1 | 0.015407 / 0.050872 | 0.005127 | 28/28 (100%) | 5/5 (100%) | 0.000468 / 0.005092 | PASS |
| options-10 | calibrated-v2 | 0.015407 / 0.050872 | 0.005127 | 28/28 (100%) | 0 misses (allowed 0) | 0.000468 / 0.005092 | PASS |

GPU FA on/off differences (centered p95 0.0086–0.0154, max 0.0106–0.0509, 100% agreement) are
much smaller than either GPU variant's difference from CPU Q8_0, and pass both profiles.

### 13.7 Determinism (default repeat)

`<dataset>--default.jsonl` was re-run in a fresh process as `<dataset>-repeat--default.jsonl`
(same command, fresh model per output slot). Results are **not bitwise deterministic** but
decisions/argmax are unchanged and the repeat-vs-default gate passes both profiles.

| dataset | logits differing | max abs raw Δ | centered p95 / max | noul max | margins (design-v1) | Δp/q mean / p99 | design-v1 | calibrated-v2 |
| --- | ---: | ---: | --- | ---: | --- | --- | --- | --- |
| v1-10 | 57/80 values | 0.009434 | 0.007519 / 0.008067 | 0.003988 | 16/16 top, 1/1 mid | 0.000155 / 0.000673 | PASS | PASS |
| options-10 | 42/392 values | 0.006001 | 0.005387 / 0.009815 | 0.001313 | 28/28 top, 5/5 mid | 0.000045 / 0.000454 | PASS | PASS |

Details: `answers` probability fields differ slightly (max abs Δp 0.000700 / 0.000558) but
choice/score/argmax fields are identical for every question; calibrated-v2 repeat margins are
15/15 or 28/28 top and 0 misses / 0 allowed. Machine-readable summaries:
`oracle-out/noise-b50/{diff-results,determinism,sanity-logits,offload-proof}.json` and
`offload-proof.md`; all variant outputs have zero zero-logit slots. Full per-comparison
reports follow the naming pattern above under `oracle-out/noise-b50/`.

## 14. Round-4 post-audit fixes and REJECTED `calibrated-v3` candidate

These changes are new commits on top of the B50 anchor (`500f1a2f`), CPU-only, with no
`docs/systemone/DESIGN.md` edits. `calibrated-v2` remains the acceptance profile chosen by
the user (sha `8084b970...`) and its content/sha are unchanged; `calibrated-v3` is a
**REJECTED candidate** (AUDITOR evidence below), not an acceptance profile, kept pinned
only so old outputs stay reproducible.

### 14.1 Fixes and proving tests

1. **Served-answer binding under `--gate`** (`diff.py`). A binding error is added when the
   served pick differs from the lowest-index `argmax(recomputed p)`. Choice names map to
   option indices through the reference answer's option order, not the test dict's key
   order. Served choice probabilities, noul value and score probabilities are compared with
   recomputed p within `format_answer`'s 4-decimal rounding (tolerance one unit in the last
   printed digit to tolerate float32 boundary differences). Proved by
   `Round4FixTests.test_b2c_dishonest_answers_fail_binding_under_gate`,
   `test_auditor_b2c_v1_fails_gate` (AUDITOR's `v1_B2c_choice_flip_keep_ref_answers.jsonl`:
   30 argmax flips of 1172 rows, answers copied from reference, honest dists; gate FAIL
   exit 1 with served-answer binding errors),
   `test_choice_names_map_through_reference_option_order`,
   `test_served_probability_value_binding`, and SENTINEL's discriminating tie-break subtest
   `test_sentinel_tiebreak_discriminating_subtest` (ref `[0.5, 0.5]`; test
   `p=[0.51, 0.49]` with served `"b"`: `violations=1`, exit 1). Mutant **m5** replacing
   served picks with `argmax(p)` in `compare_pair` fails that test (`violations=0` instead
   of 1; verified on a scratch copy of `diff.py`).
2. **Profile pinning and schema validation** (`diff.py`, `gate-profiles.json`). Canonical
   sha256 values are hard-coded for `design-v1`, `calibrated-v2` and `calibrated-v3`;
   `--gate` requires explicit `--profile` and exits 2 if the canonical sha differs from the
   pinned value. Profiles are schema-validated at load (required keys; finite non-negative
   numeric types; exactly one of `require_agreement`/`max_miss_fraction`/`report_only` per
   margin bucket; at least one non-report bucket with `require_nonempty`) with exit 2 on
   failure. Proved by `test_gate_profile_name_and_sha_printed_and_profiles_pass_self` and
   `test_gate_profile_pins_and_schema_validation`.
3. **No traceback exits 1; fatal errors skip shape/binding** (`diff.py`). Non-numeric logit,
   non-dict `question_types`/`config` and other fatal validation errors skip shape and
   binding checks for that case; unexpected exceptions exit 2 with a one-line `ERROR:`
   message (`--debug` adds traceback). Proved by
   `test_fatal_non_numeric_logit_and_question_types_exit2_no_traceback` and
   `test_unexpected_exception_wrapper_exit2_one_line_or_debug_traceback`; AUDITOR `X_*`
   malformed-structure files exit 2 in validation (and under `--gate`; `X_test_ans_badchoice`
   is a gate binding FAIL exit 1), all with 0 tracebacks in §14.3.
4. **`calibrated-v3` systematic-bias profile — REJECTED candidate**. `calibrated-v3` copies
   `calibrated-v2` and adds: (a) noul served-temperature Δp p99 and max, using the reference
   config's `temperature_by_type.noul` (not hard-coded 0.05); (b) signed mean of
   `Δ(l_yes-l_no)` over noul rows (absolute mean <= X); (c) signed mean of per-position
   centered logit Δ per type/readout (absolute mean <= Y, cells with n>=5); (d) choice
   per-option-index signed mean raw Δ (absolute mean <= Z, indices with n>=5). Thresholds
   were derived from measured legitimate noise (CPU threads/ubatch/fa off/f16 dequant and
   B50 anchor variants, including the AUDITOR calibration sample) at about 2× the worst
   10-case envelope (§14.2). The claim "every legitimate CPU and B50 variant passes" holds
   **only for those 10-case subsets** (`CalibratedV3BiasTests.test_legitimate_cpu_and_b50_variants_pass_calibrated_v3`);
   it does **not** hold on full sets: AUDITOR found legitimate llama.cpp CPU fa-off runs
   fail the served noul Δp gate because boundary questions amplify Δp at T=0.05 (cases-v1
   case 420 = 0.311; teacher case 706 = 0.334), and the raw-Δ Z gate false-fails a uniform
   +0.125 shift whose Δp is ≈1e-7. AUDITOR therefore recommends NOT adopting
   `calibrated-v3`; it is marked **REJECTED**, kept pinned only for reproducibility, and
   `--gate --profile calibrated-v3` prints a clear warning that it is not an acceptance
   profile. AUDITOR bias attacks fail v3 on the subsets:
   `v1_B1d_noul_yes_bias012` (v2 pass -> v3 fail), `opt_B1_choice_pos_bias019` (v2 pass ->
   v3 fail), `v1_B1e_iso_yes_bias019` and `opt_B1e_iso_yes_bias019` (v2 pass -> v3 fail);
   proved by `CalibratedV3BiasTests.test_auditor_bias_attacks_fail_calibrated_v3` and
   `test_calibrated_v3_is_v2_plus_derived_bias_gates_and_v2_sha_unchanged`.
5. **`noise_envelope.py` model sha check**. Exits unless `sha256(--model)` equals the
   reference `provenance.model_sha256`; `dequant-f16` variants are exempt and overwrite
   provenance `model_file`/`model_sha256` with their own file sha. Proved by
   `Round4FixTests.test_noise_envelope_model_sha_and_f16_exemption`.
6. **Binding temperatures** (`diff.py`, `noise_envelope.py`). Both recomputations now use
   decider-ai's `TT.slot_temperatures(TT.for_items(T, m, items), items)`, honouring
   `temperature_by_options` and schema-first settings (`schema_first`/`layout` schema-first
   selects the schema tuple from `TT.from_config`). Proved by
   `Round4FixTests.test_binding_temperatures_by_options_and_schema_first`.
7. **Nits**. Backfill verifies the `.tmp` fingerprint before `os.replace` and fingerprints
   include `index`, `question_types`, per-row `nopts`/`slots`; `gate_selftest.py` reports
   malformed `.jsonl` files as ERROR rows; under `--gate` with binding errors Δp metrics use
   the recomputed test dists; dead `answers_invalid_misses` field removed. Proved by
   `test_backfill_fingerprint_includes_index_nopts_slots_qtypes`,
   `test_gate_selftest_reports_malformed_jsonl`, the Q/R dists perturbation reports
   (`dp` recomputed), and JSON inspection.

### 14.2 REJECTED `calibrated-v3` envelope and thresholds

Measured legitimate noise on the two 10-case datasets (CPU `threads8`, `ubatch64`, `faoff`,
`dequant-f16`; B50 anchor `default`, `faon`, `faoff`, `ubatch64`) plus the AUDITOR
calibration sample (`/tmp/aud-r3/cal`, `t8`/`ub64`/`faoff`/`deqf16`). Columns: noul served
Δp at the reference served noul temperature (T=0.05 for v12) p99/max; signed mean
Δ(l_yes−l_no); max per-type/per-position centered logit signed mean (n>=5); choice
per-option-index signed mean raw Δ max (n>=5).

| run | variant | noul Δp p99 (T=.05) | noul Δp max | signed mean Δ(l_yes-l_no) | centered pos max \|mean\| | choice idx max \|mean\| |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| CPU v1-10 | threads8 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | 0.000000 |
| CPU v1-10 | ubatch64 | 0.000000 | 0.000000 | -0.013401 | 0.008269 | 0.004321 |
| CPU v1-10 | faoff | 0.000000 | 0.000000 | +0.028862 | 0.026725 | 0.015799 |
| B50 v1-10 | default | 0.000000 | 0.000000 | -0.005201 | 0.021082 | 0.014990 |
| B50 v1-10 | faon | 0.000000 | 0.000000 | -0.004061 | 0.021282 | 0.010707 |
| B50 v1-10 | faoff | 0.000000 | 0.000000 | -0.006456 | 0.021956 | 0.015072 |
| B50 v1-10 | ubatch64 | 0.000000 | 0.000000 | -0.006830 | 0.018054 | 0.012396 |
| CPU v1-10 | dequant-f16 | 0.000000 | 0.000000 | -0.007893 | 0.022587 | 0.015077 |
| CPU options-10 | threads8 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | 0.000000 |
| CPU options-10 | ubatch64 | 0.000000 | 0.000000 | +0.011764 | 0.015177 | 0.002299 |
| CPU options-10 | faoff | 0.002330 | 0.002560 | +0.000924 | 0.041540 | 0.029500 |
| B50 options-10 | default | 0.022741 | 0.024990 | -0.001025 | 0.030778 | 0.035985 |
| B50 options-10 | faon | 0.020871 | 0.022936 | -0.000992 | 0.030567 | 0.035579 |
| B50 options-10 | faoff | 0.026817 | 0.029469 | +0.000073 | 0.031063 | 0.038775 |
| B50 options-10 | ubatch64 | 0.017935 | 0.019709 | +0.000852 | 0.030766 | 0.038110 |
| CPU options-10 | dequant-f16 | 0.041266 | 0.045347 | -0.000604 | 0.033167 | 0.037091 |
| aud-r3 cal v1 | t8 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | 0.000000 |
| aud-r3 cal v1 | ub64 | 0.000000 | 0.000000 | -0.020081 | 0.022286 | 0.015764 |
| aud-r3 cal v1 | faoff | 0.000000 | 0.000000 | -0.010548 | 0.020323 | 0.020108 |
| aud-r3 cal v1 | deqf16 | 0.000000 | 0.000000 | -0.000585 | 0.025854 | 0.029974 |
| aud-r3 cal opt | t8 | 0.000000 | 0.000000 | +0.000000 | 0.000000 | 0.000000 |
| aud-r3 cal opt | ub64 | 0.000000 | 0.000000 | +0.006013 | 0.018039 | 0.007549 |
| aud-r3 cal opt | faoff | 0.073189 | 0.081918 | +0.012276 | 0.044582 | 0.020248 |
| aud-r3 cal opt | deqf16 | 0.114575 | 0.123132 | -0.002947 | 0.049834 | 0.030848 |

| account | threshold | worst legitimate envelope | 2× worst | chosen | profile key |
| --- | --- | ---: | ---: | ---: | --- |
| noul served Δp p99 (T=0.05) | <= 0.23 | 0.114575 (cal opt deqf16) | 0.229150 | 0.23 | `noul_served_dp_p99_max` |
| noul served Δp max (T=0.05) | <= 0.25 | 0.123132 (cal opt deqf16) | 0.246264 | 0.25 | `noul_served_dp_max_max` |
| X: noul signed mean Δ(l_yes-l_no) | <= 0.06 | 0.028862 (CPU v1-10 faoff) | 0.057724 | 0.06 | `noul_signed_logit_mean_abs_max` |
| Y: centered logit signed mean per type/position | <= 0.10 | 0.049834 (cal opt deqf16) | 0.099668 | 0.10 | `centered_position_signed_logit_mean_abs_max` |
| Z: choice per-option-index signed mean raw Δ | <= 0.08 | 0.038775 (B50 options-10 faoff) | 0.077550 | 0.08 | `choice_option_index_signed_logit_mean_abs_max` |

No threshold failed to separate a required attack on these subsets: all three required
AUDITOR attacks (B1d noul l_yes +0.12 v1; B1 choice option-0 +0.19 options; B1e isolated
l_yes +0.19) exceed the derived gates and FAIL v3 (table in §14.3). However, AUDITOR
recommends **NOT adopting** `calibrated-v3`: its served noul Δp gate false-fails legitimate
llama.cpp CPU fa-off runs on full sets because boundary questions amplify Δp at T=0.05
(cases-v1 case 420 = 0.311; teacher case 706 = 0.334), and its raw-Δ Z gate false-fails a
uniform +0.125 logit shift (softmax-invariant, Δp≈1e-7). `calibrated-v3` is therefore
**REJECTED** (not an acceptance profile), still pinned at sha
`a09958a5a41d2145f07c16cbc1f5515767621c40aea657feebc632fa55f65777` only for historical
reproducibility; `--gate --profile calibrated-v3` prints a warning. `calibrated-v2` remains
unchanged (sha `8084b970...`) and is the acceptance profile.

### 14.3 Bias, binding and malformed-input attacks under calibrated-v2 / calibrated-v3

| file | validation | calibrated-v2 | calibrated-v3 | traceback | note |
| --- | ---: | ---: | ---: | ---: | --- |
| `X_both_cfg_none.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3: config missing or not object |
| `X_both_cid_none.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3 row 0 slot 0: candidate_ids item not list |
| `X_both_index3.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3: malformed index entry ['department', 'list', 0] |
| `X_both_index_strslot.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3: index entry ['department', 'list', '0', 1] out of  |
| `X_both_logit_none.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3 row 0 slot 0: logits item not list |
| `X_both_nopts_bool.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3 row 0 slot 0: invalid nopts True |
| `X_both_qtypes_list.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3: question_types missing or not object |
| `X_test_ans_badchoice.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 3 question department: test invalid answers: invalid choic |
| `X_test_ci_float.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/new/X_test_ci_float.jsonl:4: bad case_index 3.0 |
| `X_test_logit_str.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3 row 0 slot 0: non-finite/ non-numeric logit 'a' |
| `X_test_p_str.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3 question department: dists.p missing/empty |
| `opt_B1_choice_pos_bias019.jsonl` | 0 | 0 | 1 | 0 | valid |
| `opt_B1b_last_opt_bias019_all.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `opt_B1c_noul_yes_bias029.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `opt_B1d_noul_yes_bias012.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `opt_B1e_iso_yes_bias019.jsonl` | 0 | 0 | 1 | 0 | valid |
| `opt_B1f_noise007.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `opt_B2_flip_keep_ref_answers.jsonl` | 2 | 1 | 1 | 0 | ERROR: test case 3 question q1: served answers not bound to logits: sc |
| `opt_B2c_choice_flip_keep_ref_answers.jsonl` | 2 | 1 | 1 | 0 | ERROR: test case 10 question q2: served answers not bound to logits: c |
| `opt_B2h_flip_honest.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `opt_B4_iso_combine_bug.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 40: test question t1: dists not bound to logits (max \|Δp\ |
| `opt_B5_noul_T3185.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 1: test question q1: dists not bound to logits (max \|Δp\| |
| `t_B2c_choice_flip_keep_ref_answers.jsonl` | 2 | 1 | 1 | 0 | ERROR: test case 61 question q: served answers not bound to logits: ch |
| `t_B4_iso_combine_bug.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 1000: test question q: dists not bound to logits (max \|Δp |
| `t_B5_noul_T3185.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 500: test question q: dists not bound to logits (max \|Δp\ |
| `v1_B1_choice_pos_bias019.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `v1_B1b_last_opt_bias019_all.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `v1_B1c_noul_yes_bias029.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `v1_B1d_noul_yes_bias012.jsonl` | 0 | 0 | 1 | 0 | valid |
| `v1_B1e_iso_yes_bias019.jsonl` | 0 | 0 | 1 | 0 | valid |
| `v1_B1f_noise007.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `v1_B2_flip_keep_ref_answers.jsonl` | 2 | 1 | 1 | 0 | ERROR: test case 8 question q8: served answers not bound to logits: ch |
| `v1_B2c_choice_flip_keep_ref_answers.jsonl` | 2 | 1 | 1 | 0 | ERROR: test case 8 question q8: served answers not bound to logits: ch |
| `v1_B2h_flip_honest.jsonl` | 0 | 1 | 1 | 0 | gate FAIL |
| `v1_B4_iso_combine_bug.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 241: test question score_1: dists not bound to logits (max |
| `v1_B5_noul_T3185.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 312: test question noul_0: dists not bound to logits (max  |

### 14.4 Full perturbation self-test table under calibrated-v2 / calibrated-v3

Validation column is no-gate strict validation. All runs are CPU only; traceback count is 0
everywhere. Core files are `/tmp/aud-r4/pert/*.jsonl` against `options-gguf-q8_0.jsonl`.

| ID | file | validation | calibrated-v2 | calibrated-v3 | traceback | notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| A_slots_meta | `A_slots_meta.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6 row 0: slots differs |
| B_ids_meta | `B_ids_meta.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6 row 0: ids differs |
| C_swap_logits_only | `C_swap_logits_only.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 6: test question q2: dists not bound to logits (max \|Δp\|=1 |
| D_drop | `D_drop.jsonl` | 2 | 2 | 2 | 0 | ERROR: missing case in test: 6 |
| E_trunc_option | `E_trunc_option.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6 row 0: nopts differs |
| F_dists_only | `F_dists_only.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 6: test question department: dists not bound to logits (ma |
| G_real_slot_minus1 | `G_real_slot_minus1.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 6: test question department: dists not bound to logits (ma |
| H_reordered | `H_reordered.jsonl` | 0 | 0 | 0 | 0 |  |
| I2_dup_conflicting_bad_first | `I2_dup_conflicting_bad_first.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/I2_dup_conflicting_bad_first.jsonl:8: duplicat |
| I3_dup_conflicting_good_last | `I3_dup_conflicting_good_last.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/I3_dup_conflicting_good_last.jsonl:8: duplicat |
| I_dup_identical | `I_dup_identical.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/I_dup_identical.jsonl:11: duplicate case_index |
| J2_nan_dist_p | `J2_nan_dist_p.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/J2_nan_dist_p.jsonl:7: malformed JSON: non-fin |
| J2b_nan_at_argmax_p | `J2b_nan_at_argmax_p.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/J2b_nan_at_argmax_p.jsonl:7: malformed JSON: n |
| J3_inf_logit | `J3_inf_logit.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/J3_inf_logit.jsonl:7: malformed JSON: non-fini |
| J_nan_logit | `J_nan_logit.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/J_nan_logit.jsonl:7: malformed JSON: non-finit |
| K_extra_case | `K_extra_case.jsonl` | 2 | 2 | 2 | 0 | ERROR: extra case in test: 9999 |
| L2_cid_swap_within_slot | `L2_cid_swap_within_slot.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6 row 0: candidate_ids differs |
| L3_cid_nopts_logits_swap_slots | `L3_cid_nopts_logits_swap_slots.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6 row 0: nopts differs |
| L4_cid_swap_diff_nopts | `L4_cid_swap_diff_nopts.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 6 row 0 slot 0: candidate_ids length 3 != nopts 6 |
| L_cid_swap_slots | `L_cid_swap_slots.jsonl` | 0 | 0 | 0 | 0 |  |
| M2_no_provenance_all | `M2_no_provenance_all.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 0: missing provenance block |
| M_no_provenance_one | `M_no_provenance_one.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 6: missing provenance block |
| N_extra_question | `N_extra_question.jsonl` | 2 | 2 | 2 | 0 | ERROR: case 6: extra question in test: zz_extra |
| O_uniform_bias | `O_uniform_bias.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 0: test question department: dists not bound to logits (ma |
| P_half | `P_half.jsonl` | 2 | 2 | 2 | 0 | ERROR: missing case in test: 32 |
| Q_dists_wrong_temperature | `Q_dists_wrong_temperature.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 0: test question department: dists not bound to logits (ma |
| R_dists_smoothed | `R_dists_smoothed.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 0: test question department: dists not bound to logits (ma |
| S_malformed_line | `S_malformed_line.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/S_malformed_line.jsonl:6: malformed JSON: Unte |
| T_no_case_index | `T_no_case_index.jsonl` | 2 | 2 | 2 | 0 | ERROR: /tmp/aud-r4/pert/T_no_case_index.jsonl:7: missing case_index |
| U_answers_garbage | `U_answers_garbage.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 6 question department: test invalid answers: answer missin |
| V_source_other_file | `V_source_other_file.jsonl` | 0 | 0 | 0 | 0 |  |
| W_empty | `W_empty.jsonl` | 2 | 2 | 2 | 0 | ERROR: test has no records |
| Y_index_unpack | `Y_index_unpack.jsonl` | 2 | 2 | 2 | 0 | ERROR: test case 3: malformed index entry ['department', 'list', 0] |
| Z_sentinel_p045 | `Z_sentinel_p045.jsonl` | 2 | 1 | 1 | 0 | ERROR: case 0: test question department: dists not bound to logits (ma |
| self | `self.jsonl` | 0 | 0 | 0 | 0 |  |

### 14.5 Self-gate results under all profiles

`gate_selftest.py --results-dir $OUT --out-dir $OUT/gate-selftest-r4 --profiles
design-v1,calibrated-v2,calibrated-v3` ran all 21 GGUF reference files against themselves
under all three profiles: 63 runs, all PASS, exit 0, 0 tie-break violations. The selftest
also reports malformed `.jsonl` files as ERROR (tested separately).

| profile | files | runs | PASS | FAIL/ERROR | tie_break_violations | profile_sha256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| design-v1 | 21 | 21 | 21 | 0 | 0 | `3fed57c88d94c2d0f21b3eba679b5ca99b4a4c3c3bb228f690b105e9c6b223b3` |
| calibrated-v2 | 21 | 21 | 21 | 0 | 0 | `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6` |
| calibrated-v3 | 21 | 21 | 21 | 0 | 0 | `a09958a5a41d2145f07c16cbc1f5515767621c40aea657feebc632fa55f65777` |

### 14.6 Follow-up rejection and coverage fixes

- `calibrated-v3` is marked **REJECTED / not an acceptance profile** in the profile-file
  description, §11.2 and §14, citing the AUDITOR's full-set CPU fa-off failures
  (cases-v1 case 420 = 0.311; teacher case 706 = 0.334) and raw-Δ uniform-shift failure
  (Δp≈1e-7). It stays pinned at the same sha only for reproducibility; `--gate --profile
  calibrated-v3` prints a warning. Proved by
  `Round4FixTests.test_calibrated_v3_warning_and_rejected_description`.
- Double append of `noul_signed_ldiffs` fixed (only the per-question signed delta is kept);
  reported noul-signed n now equals the actual noul-row count, not double.
- Coverage added: `test_noul_served_pick_binding`, `test_score_served_pick_binding` (served
  pick must equal lowest-index argmax recomputed p for noul and score), and
  `test_malformed_unpinned_profile_appended_exits2_for_pinned_profile` (a malformed extra
  unpinned profile in a copy of the canonical file makes gating pinned `calibrated-v2` exit
  2), plus `test_served_noul_temperature_comes_from_reference_config` (served noul Δp uses
  reference config `temperature_by_type.noul`, not hard-coded 0.05).
- `noise_envelope` records now omit stale `provenance.device` / `dtype` and put real
  device/backend under `noise.device` / `noise.backend`; existing `noise-b50` variant records
  were updated accordingly (`gpu:SYCL0` / `llama.cpp SYCL`). Proved by the metadata assertions
  in `Round4FixTests.test_noise_envelope_model_sha_and_f16_exemption`.
- B50 anchor acceptance note: all four B50 variants confirm `calibrated-v2` (see §13.5),
  with single-slot-decode, non-bitwise-determinism (≤0.0098 centered) and centered
  p95≈0.15-vs-0.20 caveats recorded there.

Artifacts: `oracle-out/gate-selftest-r4/gate-selftest-summary.json` and
`gate-selftest-all-gguf.md`, `oracle-out/v3-envelope.json` and
`oracle-out/noise-v3-f16/` (dequant-f16 10-case outputs).

## 15. Dequantized Q4_K_M F32 oracle (accepted with `calibrated-v2` unchanged)

Decision: **Decider Q4_K_M is accepted against a dequantized oracle with `calibrated-v2`
unchanged** (acceptance profile sha `8084b970a4ccc6b03e5f9af04b3af4a701fab3e9bb2fd4460b72cdae36297fd6`).

### 15.1 Rationale and pinned mapping

The SO-M05b diagnosis in `docs/systemone/Q4KM.md` (branch
`feat/systemone-m05b-sycl-score`, commit `43f7eb99`) established that Tintero's Q4_K/Q6_K
dequantization is bit-exact against `gguf.quants.dequantize` (all 162 Q4_K, 25 Q6_K and 133
F32 tensors; max |Δ| = 0), while the raw llama.cpp Q4_K_M gap comes from llama.cpp's own
activation quantization. The accepted oracle is therefore an exact **F32**
(`LLAMA_FTYPE_ALL_F32`) dequantization of the Q4_K_M weights — not F16 — so the oracle values
are exactly the Q4_K/Q6_K dequantized values with no extra fp16 rounding.

Pinned mapping: `tests/fixtures/systemone/dequant-oracles.json` (canonical mapping sha256
`e61055c8651d6efc48b0c605672237707870cd778ce2e7718d50e912acc59b1c`, hard-coded in `diff.py`).
Its entry pins:
- `quant_model_sha256` = `e6d3a7534a3abc3a723f8263dc694b86f533214a5bf761474113c66d44018340`
  (`decider-2b-v12-Q4_K_M.gguf`);
- `oracle_model_sha256` = `ac54b7b01db97f5db8cc11a286e5da83b87fa991e60b304c8810e44e621f4857`
  (`/mnt/pny/Modelos/systemone-ref/decider-2b-v12-Q4_K_M-dequant-f32.gguf`);
- `oracle_dtype` = `F32`;
- exact producing command:
  `CUDA_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= /mnt/pny/Modelos/systemone-ref/venv-ref/bin/python tools/systemone/make_dequant_oracle.py --source /mnt/pny/Modelos/decider-2b-v12/decider-2b-v12-Q4_K_M.gguf --out /mnt/pny/Modelos/systemone-ref/decider-2b-v12-Q4_K_M-dequant-f32.gguf --dtype F32 --threads 16 --copy-aux`
- llama.cpp revision `0c1e57098bba43ac29e6e3b677cdceebdd22334f` (vendored in
  llama-cpp-python `0.3.36`).

`tools/systemone/make_dequant_oracle.py` (`--dtype F32` only; F16 removed) creates the file
with llama.cpp's `llama_model_quantize` using `LLAMA_FTYPE_ALL_F32`, copies the auxiliary
config/tokenizer files (`--copy-aux`; refuses to overwrite a differing existing aux file and
keeps byte-identical ones), and then verifies tensor-by-tensor that every output tensor is
F32 and that its values equal `gguf.quants.dequantize(source_tensor.data,
source_tensor.tensor_type)`: **320 tensors (162 Q4_K, 25 Q6_K, 133 F32), 1,881,825,088
elements, max |Δ| = 0.0, 0 unequal elements**. It also verifies that **all 38 GGUF metadata
keys match the source except `general.file_type`** (37 keys checked, 0 mismatches; includes
all `tokenizer.ggml.*` keys) and that auxiliary config/tokenizer files are byte-identical.
The file is stored under `/mnt/pny/Modelos/systemone-ref/` (with `decider_config.json`,
`tokenizer.json`, `tokenizer_config.json` alongside for `ref_decider.py`).

### 15.2 `diff.py` pinned dequant mapping

Under `--gate`, `diff.py` loads the pinned mapping (canonical sha checked; tampering exits 2)
via `--dequant-oracles-file` (default `tests/fixtures/systemone/dequant-oracles.json`). A
native test record whose `model_sha256` differs from the oracle reference is accepted **only**
when the ordered pair `(native_sha, oracle_sha)` is pinned; config sha still must match,
`--allow-cross-model` remains refused in `--gate`, reversed or unpinned pairs exit 2, and
the report prints the mapping (native/oracle shas, dtype, llama.cpp revision, command; also
in JSON `dequant_mappings`). Proved by `DequantOracleTests`:
`test_pinned_dequant_pair_passes_gate_and_prints_mapping`,
`test_unpinned_model_pair_exits2`, `test_reversed_dequant_pair_exits2`,
`test_tampered_dequant_mapping_file_exits2`, and
`test_pinned_dequant_pair_config_sha_mismatch_exits2` (pinned model pair + config-sha
mismatch must still exit 2; mutant skipping the config check fails). The mapping is by model
sha only: **any record stamped `e6d3…` is mapped, including llama.cpp's raw Q4_K_M output**,
which fails anyway. In particular `options-gguf-q4_k_m.jsonl` is llama.cpp's raw Q4_K_M
oracle, **not native**; as a pinned test against the dequant-F32 oracle it is accepted at
validation (no model-sha mismatch; report prints mapping), but its metrics fail
`calibrated-v2` (per the `Q4KM.md` diagnosis: raw llama.cpp Q4_K_M activation-quantization
numerics are not equivalent to the dequantized F32 oracle). The accepted native SYCL Q4_K_M
gate results are in §15.5.

### 15.3 Dequantized F32 oracle records

Generated with `ref_decider.py --backend gguf` (CPU, threads 24, canonical settings) on the
F32 model under `/mnt/pny/Modelos/systemone-ref/` (provenance `model_sha256` = `ac54b7b0…`,
`config_sha256` = `bbe0f382…`, same decider_config as the reference oracle):

| dataset | oracle file | cases | bytes |
| --- | --- | ---: | ---: |
| cases-v1 full | `oracle-out/gguf-q4km-deq-f32-full.jsonl` | 512 | 3,379,270 |
| options full | `oracle-out/options-gguf-q4km-deq-f32.jsonl` | 64 | 407,296 |
| teacher subset300 | `oracle-out/teacher-gguf-q4km-deq-f32-subset300.jsonl` | 300 | 984,038 |

```bash
V=/mnt/pny/Modelos/systemone-ref/venv-ref/bin
DEQ=/mnt/pny/Modelos/systemone-ref/decider-2b-v12-Q4_K_M-dequant-f32.gguf
OUT=/mnt/pny/Modelos/systemone-ref/oracle-out
$V/python tools/systemone/ref_decider.py --backend gguf --gguf $DEQ \
  --label gguf-q4km-deq-f32 --cases tests/fixtures/systemone/cases-v1.jsonl \
  --out $OUT/gguf-q4km-deq-f32-full.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf --gguf $DEQ \
  --label options-gguf-q4km-deq-f32 --cases tests/fixtures/systemone/cases-v1-options.jsonl \
  --out $OUT/options-gguf-q4km-deq-f32.jsonl --threads 24
$V/python tools/systemone/ref_decider.py --backend gguf --gguf $DEQ \
  --label teacher-gguf-q4km-deq-f32 --cases tests/fixtures/systemone/cases-teacher-v1.jsonl \
  --indices-file tests/fixtures/systemone/cases-teacher-v1-subset300.json \
  --out $OUT/teacher-gguf-q4km-deq-f32-subset300.jsonl --threads 24
```

### 15.4 Noise envelope of the dequant-F32 oracle under calibrated-v2

`noise_envelope.py` re-scored the 10 cases-v1 and 10 options envelope subsets from the
dequant-F32 oracle with `fa=off` and `ubatch=64` variants (CPU, `--model` = dequant F32 GGUF,
provenance model sha checked against the oracle), then `diff.py --gate --profile calibrated-v2`:

| dataset | variant | centered p50 / p95 / max | noul max | margin top | margin mid | Δp/q mean / p99 | gate |
| --- | --- | --- | ---: | --- | --- | --- | --- |
| v1-10-deq-f32 | faoff | 0.000503 / 0.001243 / 0.001688 | 0.001358 | 13/13 | misses=0, allowed=0 | 0.000028 / 0.000080 | PASS |
| v1-10-deq-f32 | ubatch64 | 0.002434 / 0.010321 / 0.013341 | 0.011326 | 13/13 | misses=0, allowed=0 | 0.000167 / 0.000820 | PASS |
| options-10-deq-f32 | faoff | 0.000631 / 0.001929 / 0.002441 | 0.002441 | 30/30 | misses=0, allowed=0 | 0.000056 / 0.000253 | PASS |
| options-10-deq-f32 | ubatch64 | 0.000150 / 0.013669 / 0.135568 | 0.135568 | 30/30 | misses=0, allowed=0 | 0.000120 / 0.001023 | PASS |

All variants pass `calibrated-v2` unchanged, confirming the F32 dequantized oracle is a
legitimate reference (full reports under `oracle-out/noise-deq-f32/`).

### 15.5 Native SYCL Q4_K_M gate result against the dequant-F32 oracle

Native SYCL Q4_K_M records (`native-out/sycl-q4km-*.jsonl`, provenance `model_sha256 =
e6d3a753…`, `config_sha256 = bbe0f382…`, backend `native-sycl-score`) were gated against the
dequant-F32 oracle with `calibrated-v2` (sha `8084b970…`). **All three exit 0 / PASS.** The
pinned e6d3… -> ac54… mapping is accepted and printed in each report.

| set | native record file | native file sha256 | centered p95 | max | agreement | gate |
| --- | --- | --- | ---: | ---: | ---: | --- |
| cases-v1 | `/mnt/pny/Modelos/systemone-ref/native-out/sycl-q4km-cases-v1.jsonl` | `a38ef8c3de6277a741483921ba78f66b777b4399623a667533766fa67bbb7f14` | 0.000407 | 0.006461 | 677/677 | exit 0 PASS |
| options | `/mnt/pny/Modelos/systemone-ref/native-out/sycl-q4km-options.jsonl` | `910bd222af1e306376f513b37d6f44468747e4abe02bb293f6b6fdd0964ba787` | 0.000446 | 0.000689 | 260/260 | exit 0 PASS |
| teacher300 | `/mnt/pny/Modelos/systemone-ref/native-out/sycl-q4km-teacher300.jsonl` | `96d74e31c864b0576d9299f13e7f20d97a50c8d936763c9f1d3da5ca7f36faad` | 0.000948 | 0.007141 | 300/300 | exit 0 PASS |

(AUDITOR independently regenerated 20 cases per set on the B50; bit-identical.)

### 15.6 Quality cost of Q4_K_M against Q8_0

Passing the dequantized-oracle gate means **correct arithmetic on Q4_K_M weights**, NOT
Q8_0-equivalent quality. Native Q4_K_M vs the Q8_0 oracle agrees on:

| set | Q4 vs Q8_0 agreement | max raw \|Δlogit\| |
| --- | --- | ---: |
| cases-v1 | 603/677 = 89.1% | 2.349 |
| options | 231/260 = 88.8% | 1.724 |
| teacher300 | 293/300 = 97.7% | 2.080 |

Per type on cases-v1: choice 293/341 = 85.9%, score 149/167 = 89.2%, noul 161/169 = 95.3%.
The observed max raw |Δlogit| range is 1.7–2.3 (`1.724`–`2.349`). The Q4_K_M quality gap
to Q8_0 is therefore explicit and independent of the arithmetic gate: **passing the dequant
gate means correct arithmetic, NOT Q8_0-equivalent quality.**

### 15.7 Limitation

This oracle validates **Tintero's arithmetic on Q4_K_M weights** (and any engine's native
computations on exactly the Q4_K/Q6_K dequantized weights) against a dequantized F32
reference. It does **not** assert equivalence to llama.cpp's raw Q4_K_M numerical behavior
(quantized-activation/q8_K arithmetic), which remains a distinct oracle comparison; the
`calibrated-v2` thresholds are unchanged.
