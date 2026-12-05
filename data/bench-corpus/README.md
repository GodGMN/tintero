# Frozen benchmark prompt corpus

Used by the HTTP benchmark (`tools/bench_http.py`) for llama.cpp and Tintero.

| File | Nominal tokens | Used for |
|---|---|---|
| `prompt_4k.txt` | 4,096 | decode at 4K context (prompt 4,096 - 256 tokens, then 256 generated) |
| `prompt_8k.txt` | 8,192 | prefill of an 8K prompt |
| `prompt_32k.txt` | 32,768 | decode at 32K context, prefill of a 32K prompt |

Each file holds about 1.6x its nominal token count; `tools/bench_http.py` tokenizes it through the server under test, cuts the exact token count it needs and starts every run at a different offset, so no run reuses a cached prefix.

**Provenance and licence.** The text was generated from fixed seeds and word lists written for this project; it contains no third-party text. It is dedicated to the public domain (CC0 1.0). `MANIFEST.sha256` freezes the bytes: never edit these files by hand. A change of the corpus invalidates every earlier measurement, so it needs a new corpus directory, not an edit.

Verify the corpus from this directory with `sha256sum -c MANIFEST.sha256`.
