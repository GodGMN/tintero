# Reproduce a speed report

Build the `tintero` target for CUDA or HIP using the [build instructions](INKLING-SETUP.md#build-from-source). Use the Inkling 2 Mini GGUF you want to measure. The benchmark launches the engine directly and needs Python 3 and a GPU build.

Run this from the repository root. Substitute your engine path, GGUF, GPU, backend and quant. Use the revision the binary was built from. The command assumes the binary was built from the current checkout.

```sh
printf '10,11,12,13,14,15,16,17\n' > /tmp/tintero-bench-tokens.txt
IK2_KV=fp4-global python3 tools/ik2_bench.py --report \
  --engine ./build/tintero --model ./models/Inkling-2-Mini-IQ4_NL.gguf \
  --gpu 'RTX 3090 24 GB' --backend CUDA --model-quant 'Inkling 2 Mini IQ4_NL' \
  --revision "$(git rev-parse HEAD)" --tokens /tmp/tintero-bench-tokens.txt \
  --depths 512,4096 --ctx 8192 --chunk 128 --gen 129 --repeats 3 > speed-report.md
```

Open a **Speed report** issue and paste the table from `speed-report.md` along with the command you ran. Include your driver and CUDA or ROCm version, KV format and any other engine settings you changed. If you use a different token file, include its token IDs so others can repeat the run.

## What the table measures

- The benchmark cycles through the supplied raw token IDs without applying a chat template. It alternates the first token across requests and checks that the engine reused zero prompt tokens. The benchmark runs one warmup request, then measures one request at a time with one cache slot. Context capacity is the number of positions reported by the engine. Prompt length is the number of positions filled by the benchmark input.
- Prefill starts after the engine checks the prefix cache and ends when it has processed the prompt and prepared for decoding. Divide the prompt length by that interval to get prefill throughput.
- Decode runs from the end of prefill until the generation loop completes. Generated includes the first token predicted from the prompt. Decode throughput counts the remaining tokens, so a run with 129 generated tokens counts 128 for decode throughput.
- Both intervals use engine wall-clock time. Model loading and warmup occur outside the reported measurements. Each row represents one repeat. Compare rows at the same prompt length, context capacity, token limit and engine settings.

A nonzero exit means the run failed. Use a complete run for the report. The tool rejects cached prefixes, incomplete generations and invalid timings. Without `--report`, the benchmark emits its usual JSONL output.

## Speculative and prefill parity checks (`tools/check_same.py`)

Use `tools/check_same.py` to check two parity properties across Tintero's native engines (Qwen4, Inkling, Glimmer, and NemoChonk):

1. `same` runs 3 passes from the same prefix at temperatures `0.0`, `0.7`, and `1.0` with a fixed seed: serial control 1, serial control 2, and speculative decoding enabled. It verifies identical token IDs and stop reasons across the controls and the speculative pass.
2. `check` compares token-by-token serial decode (`chunk=1`) against block prefill, reporting top-1 agreement and bidirectional KL divergence when the engine exposes float32 logits.
3. `audit` prints each engine's RNG and parity capability matrix.

### Inspect engine RNG capabilities

```sh
python3 tools/check_same.py audit
```

Summary of the current engines:

| Engine | Seeded RNG | Position-seeded RNG | `T > 0` speculative token-ID parity | Prefill chunk knob | Logit dump knob |
|---|---|---|---|---|---|
| Qwen4 | Yes (`std::mt19937_64`) | No (sequential per request) | MTP, suffix, and coupled DFlash2 (`TINTERO_QWEN4_DFLASH_COUPLED=1`); default uncoupled DFlash2 is `T=0` only | `TINTERO_QWEN4_PREFILL_CHUNK` | `TINTERO_QWEN4_DUMP_LOGITS` |
| Inkling (`ik2`) | Yes (`std::mt19937_64`) | No (sequential per request) | Suffix (`IK2_SUFFIX`); `--draft` DFlash/DSpark is `T=0` only | `--chunk` | `IK2_PREFILL_LOGITS_OUT` |
| Glimmer | No (greedy only) | No | Greedy `T=0` only | Progressive `--serve` reuse | `TINTERO_GLIMMER_LOGITS` |
| NemoChonk | Yes (`std::mt19937_64`) | No (sequential per request) | None (no speculative decoder) | `--chunk` | None |

When an engine or speculation mode does not support token-for-token `T > 0` parity, `same` still checks `serial_1 == serial_2` whenever stochastic sampling is supported and marks the speculative pass as `skipped_unsupported` with the reason. Pass `--strict` to fail on any unsupported combination.

### Multi-temperature speculative parity (`same`)

Qwen4 with MTP (add `--verify-decode-math` if fast verify differs by floating-point rounding):

```sh
python3 tools/check_same.py same \
  --engine ./build/tintero \
  --model ./models/Qwen4-35B-A3B-Q4_K_M.gguf \
  --engine-kind qwen4 \
  --spec-mode mtp \
  --tokens 151644,872,198,3838,374,220,17,489,17,30 \
  --temps 0.0,0.7,1.0 \
  --seed 42 \
  --gen 32
```

Qwen4 with coupled DFlash2:

```sh
python3 tools/check_same.py same \
  --engine ./build/tintero \
  --model ./models/Qwen4-35B-A3B-Q4_K_M.gguf \
  --draft ./models/qwen4-dflash2.safetensors \
  --engine-kind qwen4 \
  --spec-mode dflash-coupled \
  --tokens 151644,872,198,3838,374,220,17,489,17,30 \
  --temps 0.0,0.7,1.0 \
  --seed 42 \
  --gen 32
```

Inkling with a draft model (`T=0.0` checks serial and speculative; `T=0.7, 1.0` check serial determinism and report the non-position-seeded draft RNG):

```sh
python3 tools/check_same.py same \
  --engine ./build/tintero \
  --model ./models/Inkling-2-Mini-IQ4_NL.gguf \
  --draft ./models/inkling-dflash2.safetensors \
  --engine-kind inkling \
  --tokens 10,11,12,13,14,15,16,17 \
  --temps 0.0,0.7,1.0 \
  --seed 42 \
  --gen 32
```

Glimmer greedy speculative parity:

```sh
python3 tools/check_same.py same \
  --engine ./build/tintero-glimmer \
  --model ./models/glimmer-target.gguf \
  --draft ./models/glimmer-draft.gguf \
  --engine-kind glimmer \
  --tokens 1,10,11,12,13 \
  --temps 0.0,0.7,1.0 \
  --gen 32
```

Against two running HTTP servers (serial and speculative):

```sh
python3 tools/check_same.py same \
  --url http://127.0.0.1:8085 \
  --spec-url http://127.0.0.1:8086 \
  --prompt "Write a Python function that computes Fibonacci numbers." \
  --temps 0.0,0.7,1.0 \
  --seed 42 \
  --gen 64
```

### Serial decode vs. block prefill parity (`check`)

Native engine check (top-1 agreement and KL divergence on dumped float32 logits):

```sh
python3 tools/check_same.py check \
  --engine ./build/tintero \
  --model ./models/Qwen4-35B-A3B-Q4_K_M.gguf \
  --engine-kind qwen4 \
  --tokens 151644,872,198,3838,374,220,17,489,17,30 \
  --block-chunk 128 \
  --gen 16 \
  --min-top1 1.0 \
  --max-kl 1e-3
```

Offline comparison of two raw float32 or `.npy` logit dumps:

```sh
python3 tools/check_same.py check \
  --serial-logits /tmp/serial_logits.f32 \
  --block-logits /tmp/block_logits.f32 \
  --vocab 151936 \
  --min-top1 1.0 \
  --max-kl 1e-3
```
