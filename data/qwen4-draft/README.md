# Qwen4 MTP draft vocabularies

These experimental tables reduce the number of rows scored by the native MTP draft proxy. Each file contains unique little-endian 32-bit Qwen4 token IDs, without a header. The head scores a compact 1-bit proxy, maps shortlisted rows back to the original IDs and rescores them with the model's original weights. The target model still verifies proposals in its usual vocabulary. Changing proposals can change verification widths and floating-point tie breaks.

From the repository root, set these variables before starting a [native Qwen4 server](../../docs/qwen4/README.md) with MTP.

```sh
export TINTERO_QWEN4_DRAFT_VOCAB_FILE="$PWD/data/qwen4-draft/qwen4-code-es-81920.u32"
export TINTERO_QWEN4_DRAFT_FIFO=8192
```

Omit the second variable for a fixed table. Omit both for the ordinary full screen. The FIFO holds up to 8,192 distinct IDs outside the fixed table, in insertion order. Each request seeds its own queue from the prompt and adds only emitted tokens. Duplicates keep their place. Switching active slots restores the incoming queue. A device-side count excludes stale rows during CUDA graph replay.

The loader checks the ordered token spellings in the GGUF, file length, ID range and uniqueness, byte IDs 0–255 and control IDs 248044–248076. The fixed portion must exceed `TINTERO_QWEN4_DRAFT_PROXY_K` and the total must fit the 248,320-row vocabulary. A selected table requires a resident MTP output and the draft proxy. Other drafters ignore these settings.

For measurements use `TINTERO_QWEN4_SPEC_STATS=1`. The FIFO log reports initialization time, updated row count and host enqueue time. Draft time includes the GPU work. Compare prefill and decode separately on the same prompts, sampling seeds, cache budget and output length. The smaller table trades coverage for a shorter scan. Check acceptance and end-to-end time before choosing either table.

## Rebuild

The seed is [Maggus407's draft token ranking](https://github.com/Maggus407/AMD-XTX-Qwen4-Engine/blob/fdb3d1f6569fa1a7672a31ca0d95102bc33e95a7/data/draft_vocab.u32). The choice of a replaceable fixed table follows [the 7900 XTX calibration work](https://github.com/jarojarojaro-jaro/7900-xtx/blob/5329fb2c21ef24f2b30248326dd2f54e57e00709/qwen4-35b-a3b-sc117/patches/0008-K-285-add-opt-in-calibrated-40960-token-q4x-pl-MTP-d.patch). See the [seed license](LICENSE-AMD-XTX.txt) and [patch license](LICENSE-7900-xtx.txt).

Use Python 3.11 or newer with `regex`, the first Qwen4-35B-A3B GGUF shard and the Spanish GNU gettext catalogs listed in [catalogs.sha256](catalogs.sha256). The generator verifies the seed and tokenizer. It fills 90% of the table with controls, bytes and the original ranking, then fills remaining rows by Spanish token frequency, breaking ties by ID. Catalog versions affect the result. The tables store only numeric IDs.

```sh
out=$(mktemp -d)
curl -fLsS https://raw.githubusercontent.com/Maggus407/AMD-XTX-Qwen4-Engine/fdb3d1f6569fa1a7672a31ca0d95102bc33e95a7/data/draft_vocab.u32 -o "$out/seed.u32"
manifest="$PWD/data/qwen4-draft/catalogs.sha256"
(cd /usr/share/locale/es/LC_MESSAGES && sha256sum -c "$manifest")
python tools/qwen4_draft_vocab.py --gguf "$GGUF" --seed "$out/seed.u32" --out "$out"
cmp "$out/qwen4-code-es-40960.u32" data/qwen4-draft/qwen4-code-es-40960.u32
cmp "$out/qwen4-code-es-81920.u32" data/qwen4-draft/qwen4-code-es-81920.u32
```

| Rows | SHA-256 |
| ---: | --- |
| 40,960 | `958b6b2aaf4e5eda5f8638b1fe1b14d37b5455f8237ec3c2f1851d70b599c123` |
| 81,920 | `0b91209dfb0a83323ad777291f21cd5f7042c6110707c915eed9514cf02f2996` |
