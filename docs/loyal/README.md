# Loyal 6GB (`qwen35` ternary + Prism Hadamard)

[Loyal 6GB](https://huggingface.co/LoyalAI/loyal-6gb) is a 27B dense `qwen35` checkpoint whose 400 decoder matrices are stored as GGML `TQ1_0` ternary weights in a rotated Sylvester Walsh-Hadamard basis (`prism.hadamard.sign_mode = explicit-post`, block size 1024, `gdn_v_grouped = true`). Token embeddings are `Q2_K`, the output head is `Q3_K`, norms are `F32`, and `ssm_alpha`/`ssm_beta` are `F16`.

| Property | Value |
| --- | --- |
| File | `loyal-6gb.gguf` (6,163,839,520 bytes / 5.74 GiB) |
| SHA-256 | `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079` |
| Architecture | `qwen35`, 64 trunk layers (48 GatedDeltaNet + 16 gated full attention), no MTP tensors |
| Dimensions | `n_embd = 5120`, dense SwiGLU `n_ff = 17408`, `vocab = 248320`, 24 Q / 4 KV heads (`head_dim = 256`, `rope_dim = 64`) |
| Trained context | 262,144 tokens |

## Download and verify

```sh
mkdir -p models
hf download LoyalAI/loyal-6gb loyal-6gb.gguf --local-dir models
sha256sum models/loyal-6gb.gguf
```

Expected digest: `fd6c4ab8bad7bd626b70c14fe139818b2501c54ced96130672afc01aed8ec079`.

## Run on a 12 GB CUDA card

Build the native engine from the repository root and launch the [12 GB preset](native-loyal-6gb.json):

```sh
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tintero -j
./tintero.sh --config docs/loyal/native-loyal-6gb.json --model models/loyal-6gb.gguf
```

### Memory budget on 12 GB VRAM

- Resident weights: 5.74 GiB (`loyal-6gb.gguf` fits entirely in VRAM).
- Full-attention KV cache (16 layers, 4 KV heads, `head_dim = 256`):
  - FP16 KV: 64 KiB/token (~4.0 GiB at 65,536 tokens; ~70K tokens ceiling on a dedicated 12 GB card).
  - Q8 KV (`TINTERO_QWEN4_KV_Q8=1`, enabled in the preset): ~34 KiB/token (~2.1 GiB at 65,536 tokens), leaving >3 GiB of headroom for GDN recurrent states, compute scratch, and desktop apps.
- MTP is disabled (`TINTERO_QWEN4_MTP=0`) because `loyal-6gb.gguf` carries no MTP block weights despite `qwen35.nextn_predict_layers = 1` in metadata.

### Chat template, thinking, and sampling

The Python server reads the `qwen35` tokenizer and Jinja chat template directly from `loyal-6gb.gguf` (`"tokenizer_from_model": true`).

- **Reasoning effort**: the embedded template accepts `xhigh` (default), `medium`, and `low`, and preserves prior `<think>...</think>` blocks. Map OpenAI `reasoning_effort` values `low`, `medium`/`high`, or `xhigh`/`max`, or disable thinking per request with `"chat_template_kwargs": {"enable_thinking": false}` (or `"reasoning_effort": "none"`).
- **Sampling defaults** (from the model card and preset):
  - Plain chat: `temperature = 1.0`, `top_p = 0.95`, `top_k = 20`, `min_p = 0.0`, `presence_penalty = 0.0`, `repetition_penalty = 1.0`.
  - Tool-call requests (`tools` present): the preset's `tool_sampling` block automatically applies `presence_penalty = 1.5` unless the client specifies its own `presence_penalty` (for example `"presence_penalty": 0` when exact names, IDs, or code must be copied verbatim).

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "loyal-6gb",
    "messages": [{"role": "user", "content": "What is the weather in Lisbon right now?"}],
    "tools": [{
      "type": "function",
      "function": {
        "name": "get_weather",
        "description": "Current temperature in a city",
        "parameters": {
          "type": "object",
          "properties": {"city": {"type": "string"}},
          "required": ["city"]
        }
      }
    }]
  }'
```

## Independent NumPy reference and parity harness

`tools/loyal_reference.py` implements the full 64-layer `qwen35` forward pass in pure NumPy on top of `tools/gguf_reader.py` (`TQ1_0`, `Q2_K`, and `Q3_K` dequantization, `explicit-post` Sylvester Walsh-Hadamard transform with `gdn_v_grouped` head reordering, GatedDeltaNet, gated full attention with partial IMROPE, and dense SwiGLU). It streams weights layer-by-layer and runs in under 1 GB of RAM on CPU.

### Generate reference dumps

```sh
python3 tools/loyal_reference.py \
  --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf \
  --out-dir ~/.local/share/maya-ik2/loyal/dumps \
  --check-hash
```

Each dump directory contains `manifest.json` (`format = "loyal-reference-v1"`) and one subdirectory per prompt holding `last_logits.npy` (`float32`, shape `(248320,)`) and `hidden_states.npz` (`float32`, keys `embd`, `blk.0.out`..`blk.63.out`, `final_norm`).

### Check the native engine against reference dumps or the small fixture

```sh
# Full logit + KL parity against local reference dumps
python3 tools/loyal_parity.py \
  --reference ~/.local/share/maya-ik2/loyal/dumps \
  --engine build/tintero \
  --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf

# Fast greedy top-1 check against the committed JSON fixture (no large dump files required)
python3 tools/loyal_parity.py \
  --fixture tests/loyal_reference_fixture.json \
  --engine build/tintero \
  --model ~/.local/share/maya-ik2/loyal/loyal-6gb.gguf
```

### Oracle validation against patched `llama.cpp`

`tools/loyal_reference.py` was cross-checked on CPU against `llama.cpp` commit `1f1e6cb26a478c772d8d1c1d456f62ecd1a3be6c` with `runtime/llama-cpp-explicit-post.patch` applied (built outside the repository for external verification only). Tokenization matched `llama-tokenize` on 6/6 prompts (`match=True`), `embd` matched bit-for-bit (`rel_l2 = 0.000e+00`), and the small per-layer residual reflects `llama.cpp` CPU's `Q8_K` activation quantization versus the NumPy oracle's FP32 activations.

| Prompt | Tokens | Oracle top-1 | `llama.cpp` top-1 | Match | Top-5 | KL(oracle \|\| llama) | KL(llama \|\| oracle) | Max \|diff\| | Cosine | Hidden layers | Worst rel L2 |
| --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: | ---: | ---: | ---: | --- |
| `short_raw` | 5 | 11751 (`' Paris'`) | 11751 | YES | 5/5 | 3.396e-04 | 3.355e-04 | 0.1960 | 0.999958 | 66 | 9.871e-03 (`blk.37.out`) |
| `arithmetic` | 68 | 1596 (`'We'`) | 1596 | YES | 5/5 | 3.302e-05 | 3.243e-05 | 0.1828 | 0.999875 | 66 | 1.487e-02 (`blk.59.out`) |
| `coding_low` | 51 | 1596 (`'We'`) | 1596 | YES | 5/5 | 8.002e-06 | 8.006e-06 | 0.1845 | 0.999809 | 66 | 1.430e-02 (`blk.52.out`) |
| `tool_call` | 276 | 760 (`'The'`) | 760 | YES | 5/5 | 3.131e-05 | 3.113e-05 | 0.2542 | 0.999761 | 66 | 1.940e-02 (`blk.62.out`) |
| `no_think_spanish` | 26 | 218787 (`'Madrid'`) | 218787 | YES | 5/5 | 7.750e-06 | 7.645e-06 | 0.1904 | 0.999912 | 66 | 1.077e-02 (`blk.63.out`) |
| `multiturn_tool_result` | 346 | 760 (`'The'`) | 760 | YES | 5/5 | 1.763e-04 | 1.745e-04 | 0.1834 | 0.999845 | 66 | 1.000e-02 (`blk.60.out`) |

Full summary metadata, prompt token IDs, top-10 logits, and per-layer L2 norms are committed in [`tests/loyal_reference_fixture.json`](../../tests/loyal_reference_fixture.json).
