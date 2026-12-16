# Sparse global decode on CUDA and HIP

Set `IK2_SPARSE_DECODE=1` with `IK2_ATTN_MMA=3` and quantized global KV to run sparse global attention during generation from position 32,768. The default is dense. Both modes run dense prefill, including a one-token prompt extension, and use the single-stream resident decoder (`IK2_BATCH=1`, 128-wide heads, no `IK2_SUFFIX`, no tracing, profiling or dumps).

Supported KV formats and speculative decoding:

- **CUDA (SM 80+):** token-major `IK2_KV=fp8`, `fp8-global`, and `fp4-global`, with or without `--draft` (DFlash2 block verification). `IK2_PAGED_KV=1` is incompatible with sparse decode on CUDA.
- **HIP (RDNA 3 / RDNA 3.5):** `IK2_KV=fp8`, `fp8-global`, `fp4-global`, and `fp4` (with `IK2_PAGED_KV=1` requiring `fp4` or `fp4-global`), with or without `--draft`.

## Page selection

CUDA and HIP execute the same `select_sparse_pages` kernel so both backends pick identical pages for the same keys and queries. For each generated token or draft verification window of `T` tokens starting at position `pos0 >= 32,768`, each global KV head selects 224 pages of 64 positions:

- The first 2 pages (`0` and `1`).
- The newest 24 pages ending at `(pos0 + T - 1) / 64`.
- 198 middle pages chosen from equal-sized ranges of the remaining history. Within each range, the kernel samples keys at offsets 16 and 48 of every candidate page, dequantizes them (E4M3 or E2M1 + FP16 block scale), and keeps the page with the largest dot product across all `T` query rows and grouped query heads sharing that KV head.

Attention reads all live keys and values in the 224 selected pages using their original positions for causal masking and relative positional bias. For `--draft` verification windows, each token in the window masks keys beyond its own position and shares the window's selected page list. This heuristic can miss a match between the sampled keys, requires only an array of selected page indices, and works on an existing densely prefilled cache.

## Dynamic KV growth

CUDA and HIP use different backing mechanisms for lazy global KV growth while exposing equivalent lifecycle behavior (minimal startup VRAM, graph-stable pointers during decode, and memory reclamation on conversation reset):

- **CUDA (`IK2_KV_VMM`, auto-enabled for single-slot unmanaged KV above 4,096 tokens and 64 MiB):** reserves the full `--max-context` virtual address range per global visit with `cuMemAddressReserve` and maps physical pages lazily starting at 4,096 tokens. Because the virtual base pointer never moves, CUDA decode and block-verify graphs stay valid without slab-table indirection, and `IK2_GPU_SERVED=1` can trade VRAM chunks between hot experts and growing KV caches.
- **HIP (`IK2_KV_SLABS=1`, default for single-slot quantized global KV above 32,768 tokens):** allocates fixed 32,768-token slabs lazily into a pre-allocated device pointer table (`k_slabs` / `v_slabs`) whose address stays fixed across HIP graph replay, and checks Windows DXGI local VRAM headroom (`IK2_DXGI_CLAMP=1`) before growing.

Both backends call `ensure_kv_slabs` (which dispatches to `ensure_kv_vmm` on CUDA) before every prefill chunk, decode token, and draft verification window, and release excess physical pages or slabs on reset.

## Paired quality and speed harness

Use `tests/ik2_sparse_decode.py` to compare greedy dense and sparse decode on identical cold requests. The harness prepares fixed fixtures on CPU, starts a fresh engine per arm in alternating order, and checks three invariants: no sparse dispatch during cold prefill, identical first token after dense prefill, and identical greedy output on short controls below 32,768 tokens.

Prepare fixtures on CPU (passing an exported tokenizer, GSM8K JSONL distractors, and optional MRCR JSON records):

```sh
python3 tests/ik2_sparse_decode.py prepare \
  --fixtures /tmp/sparse-fixtures \
  --tokenizer ik2/tokenizer \
  --data gsm8k.jsonl \
  --context 262144 \
  --depths 8192,32769,131072
```

Run a paired comparison on CUDA with `fp4-global` (add `--draft models/dflash2.gguf` to test speculative verification):

```sh
python3 tests/ik2_sparse_decode.py run \
  --fixtures /tmp/sparse-fixtures \
  --tokenizer ik2/tokenizer \
  --engine build/tintero \
  --model models/Inkling-2-Mini-IQ4_NL.gguf \
  --preset docs/inkling2-mini/cuda-24gb-fp4.json \
  --kv fp4-global \
  --output /tmp/sparse-results
```

On HIP (RX 7900 XTX), omit `--preset` to use `docs/inkling2-mini/ik2-mini-gfx1100.json` by default.

Read `summary.json` in the output directory for lost, gained, and mutually missed cases. Each row in `pairs.jsonl` records both answers, the expected answer, exact scores, string similarity, finish reasons, cold prefill times, and three 128-step fixed-length decode rates. A loss or absence of any dense-correct long example exits nonzero.
