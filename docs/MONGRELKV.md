# MongrelKV memory-page injection

Tintero supports opt-in hydration of Mindfall MongrelKV binary pages:

- **Qwen4 CUDA (`MHSP` v1/v2):** full-prefix hybrid state (GDN recurrent state, QSA attention KV, indexer pool, optional PLE conv state)
- **Muse Glimmer 1.5 (`MKKV` v1/v2):** sparse global-only KV across all 13 global NoPE layers (`layer_id % 4 == 3`, `n_kv_heads = 2`, `head_dim = 128`)

MongrelKV is **disabled by default** and adds no runtime overhead on standard requests.

## CLI flags and defaults

Both `tintero.py` (via `serve/server.py`) and `tintero.py glimmer --serve` accept the same opt-in flags:

| Flag | Default | Description |
|---|---|---|
| `--enable-mongrel-kv-dir DIR` | off | Allowlisted directory for confined page reads (`openat(O_NOFOLLOW \| O_DIRECTORY \| O_CLOEXEC)`). Repeatable. |
| `--mongrel-kv-allow-inline` | off | Enable inline `mongrel_kv_page_b64` payloads and `PUT/GET/DELETE /v1/mongrelkv/pages`. |
| `--mongrel-kv-max-page-bytes N` | `268435456` (256 MiB) | Maximum bytes read per allowlisted disk page file. |
| `--mongrel-kv-max-inline-bytes N` | `268435456` (256 MiB) | Maximum decoded bytes per inline or uploaded page. |
| `--mongrel-kv-max-store-pages N` | `64` | Maximum retained pages in the in-memory `/v1/mongrelkv/pages` store. |
| `--mongrel-kv-max-store-bytes N` | `536870912` (512 MiB) | Aggregate byte cap across all retained pages in the in-memory store (across all keys and tenants). |
| `--mongrel-kv-hmac-key-file FILE` | off | Path to a `0600` regular file with the HMAC-SHA256 key for `.manifest.json` verification (implies `--mongrel-kv-require-hmac`). |
| `--mongrel-kv-require-hmac` | off | Require verified manifest HMAC-SHA256 and `.raw` sidecar checksum binding on every page. |
| `--mongrel-kv-require-system-prompt-sha256` | off | Require `manifest.system_prompt_sha256` to match the request's effective system prompt. |
| `--mongrel-kv-system-prompt-sha256 HEX` | off | Pin an exact 64-hex `system_prompt_sha256`. |
| `--mongrel-kv-require-base-fingerprint` | off | Require `manifest.base_fingerprint.vo_basis_sha256`. |
| `--mongrel-kv-base-fingerprint HEX` | off | Pin an exact 64-hex `vo_basis_sha256`. |
| `--mongrel-kv-expect-oscar-rv-folded 0\|1` | off | Pin expected `base_fingerprint.is_oscar_rv_folded`. |
| `--mongrel-kv-model-fingerprint HEX` | off | Pin expected model fingerprint. |
| `--mongrel-kv-tokenizer-fingerprint HEX` | off | Pin expected hybrid envelope tokenizer fingerprint. |
| `--mongrel-kv-adapter-fingerprint HEX` | off | Pin expected hybrid envelope adapter fingerprint. |

## Page ownership and multi-API-key isolation

When the server is configured with one or more API keys (`--api-key`, `TINTERO_API_KEY`, or `"api_key"` in config), every inline page operation—`PUT /v1/mongrelkv/pages/{id}`, `GET /v1/mongrelkv/pages`, `DELETE /v1/mongrelkv/pages/{id}`, and inference via `mongrel_kv_page_id`—is bound to the SHA-256 digest of the authenticated key (matching Tintero's Stored Responses isolation). Two clients presenting distinct API keys cannot list, overwrite, delete, or hydrate each other's pages even when both choose the same `tenant_id` and `page_id`, and their prefix-cache isolation salts remain distinct. Without a configured API key, all callers share the single `"public"` trust domain.

## Engine restrictions (fail-closed)

### Qwen4 (`MHSP`)

On low-VRAM setups, quantized KV (`K8V4`) and multi-token prediction (`MTP`) are often enabled by default. Qwen4 MHSP hydration checks the active GPU engine layout and rejects incompatible configurations fail-closed (`unsupported_architecture`):

- **KV cache format:** requires F16 or Q8 KV (`kv_mode` 0 or 1). `K8V4` and recent-KV ring modes are not supported with MHSP.
- **Speculative decoding:** requires MTP and DFlash2 disabled (`TINTERO_QWEN4_MTP=0` and no draft model).
- **Concurrency and features:** single-GPU, single-slot CUDA mode only (no `--parallel`, multi-GPU, or live LoRA), at most 1 PLE layer, `mongrel_kv_pos_offset == 0`, and no thinking mode (`enable_thinking=false`), multimodal inputs, ablation, or JSON grammar on MongrelKV turns.

### Muse Glimmer 1.5 (`MKKV`)

- **Single-slot plain KV:** requires single-slot `tintero-glimmer` without a draft model, `tiled_kv`, or `q8_kv`.
- **Scope, geometry, and offset:** requires `generic_global` (`scope_id=8`, MongrelKV SDK `>= v1.0.2`), `mongrel_kv_pos_offset == 0`, and coverage of all 13 global NoPE layers (`layer_id % 4 == 3`, `n_kv_heads = 2`, `head_dim = 128`).
- **Modes:** no thinking/reasoning effort override, multimodal inputs, or live LoRA on MongrelKV turns.

## Examples

### Qwen4 with disk pages (MTP disabled, F16/Q8 KV)

```sh
TINTERO_QWEN4_MTP=0 python3 tintero.py \
  --config docs/qwen4/native-q4-k-m.json \
  --enable-mongrel-kv-dir /path/to/pages
```

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen4",
    "messages": [{"role": "user", "content": "Answer the question using the hydrated prefix."}],
    "mongrel_kv_page_path": "repo.mhsp",
    "mongrel_kv_pos_offset": 0,
    "enable_thinking": false,
    "temperature": 0,
    "max_tokens": 128
  }'
```

### Muse Glimmer 1.5 with disk pages or inline store

```sh
python3 tintero.py glimmer /path/to/glimmer.gguf --serve \
  --enable-mongrel-kv-dir /path/to/pages \
  --mongrel-kv-allow-inline \
  --mongrel-kv-max-store-bytes 536870912
```

Upload a page and query it by handle:

```sh
curl -fsS -X PUT 'http://127.0.0.1:8085/v1/mongrelkv/pages/doc1?tenant_id=proj' \
  --data-binary @/path/to/doc1.mkkv

curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "glimmer",
    "messages": [{"role": "user", "content": "Summarize the key function in this module."}],
    "mongrel_kv_page_id": "doc1",
    "mongrel_kv_tenant_id": "proj",
    "mongrel_kv_pos_offset": 0,
    "temperature": 0,
    "max_tokens": 128
  }'
```
