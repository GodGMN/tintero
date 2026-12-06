# Experimental Qwen4 text chat

## Native CUDA engine

From the repository root, build `tintero` for your installed GPU. For a Tesla T4, select compute capability 7.5.

```sh
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=75-real
cmake --build build --target tintero -j
./tintero.sh --config docs/qwen4/native-q4-k-m.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. Both native presets serve one text request at a time with an 8,192-token context budget including the reply. They default to high reasoning and the [Qwen thinking-mode sampling settings](https://huggingface.co/Qwen/Qwen4-35B-A3B#best-practices): temperature 1.0, top-p 0.95, top-k 20, min-p 0, presence penalty 0 and repetition penalty 1. Set `"temperature": 0` in a request for greedy decoding.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"max_tokens":1024}'
```

To compare a coding continuation against the reference token IDs, stop the server and run the native CLI check.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --case code
```

The check compares all four prompts when you omit `--case`. Its default reference uses the llama.cpp model graph with FP32 activations and dequantized projections, matching the arithmetic of the native kernels. Use `--reference llama-cuda` to compare with the stock quantized CUDA path. In the raw arithmetic prompt those two references pick different fourth tokens.

The engine runs the whole forward pass on the GPU. It reads the prompt in chunks of 1,024 tokens, with the experts and attention on tensor cores and their activations rounded to FP16. A decode step replays one CUDA graph when every weight is in GPU memory and no draft head is loaded. Concurrent generation is not implemented.

## Drafting with the MTP head

Download `mtp-Qwen4-35B-A3B-Q8_0.gguf` from the same repository and start the server with the MTP preset, or pass the file to the engine with `--draft`:

```sh
./tintero.sh --config docs/qwen4/native-q4-k-m-mtp.json \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf
```

The preset expects the head at `models/mtp-Qwen4-35B-A3B-Q8_0.gguf`. After each token the head proposes the next one, and the model reads both in one pass and keeps the proposal when it is the token it would have picked. The reply is the same as without the head, apart from near-ties that arithmetic order can flip. About nine drafts in ten were accepted on the code prompts below. The head adds about 1.9 GB of GPU memory.

On a card that cannot hold the routed experts (about 18 GB in Q4_K_M), they stay in the GGUF file mapping and the engine keeps the ones in use in a GPU cache sized from the free memory at startup. Keep the GGUF on a local SSD and leave enough free RAM for the operating system to cache it. Two background threads read the experts and the per-layer embedding table through once after startup, and requests are slower until they finish.

| Environment variable | Effect |
|---|---|
| `TINTERO_QWEN4_PREFILL_CHUNK` | Prompt tokens per chunk, from 1 to 2048 (default 1024). With the expert cache, 2048 uploads each expert less often. |
| `TINTERO_QWEN4_EXPERT_CACHE_MIB` | Upper limit for the expert cache. Setting it below the size of the experts also forces the cache on a card that could hold them. |
| `TINTERO_QWEN4_FP32=1` | Use the FP32 kernels everywhere. Slower, and the closest match to the reference tokens. |
| `TINTERO_QWEN4_PREFIX=1` | Keep one completed prompt in the native server. A repeat reuses the whole prompt. An extension reuses complete prefill chunks and replays the last partial chunk with the same shape as cold prefill. Editing an earlier token starts a fresh prefill. The checkpoint lives in memory until replacement or restart. |
| `TINTERO_QWEN4_TOP20=1` | Select the best 20 logits on the GPU for greedy or top-k sampling with k from 1 to 20. The host applies top-p, min-p, and the seeded draw. Active penalties use the full row. |
| `TINTERO_QWEN4_PROFILE=1` | Print the time spent in each stage, and the cache hits and misses, when the process exits. |

Measured with Q4_K_M and greedy decoding. The prompt rows use the first tokens of `serve/frontend.py`; the code benchmark is `tools/ik2_http_bench.py --suite code --max-tokens 192` against the HTTP server.

| DGX Spark (GB10), all weights in GPU memory | Tintero | llama.cpp `2d4f84836` |
|---|---:|---:|
| Reading a 4,096-token prompt | 1,479 tokens/s | 2,169 tokens/s |
| Reading a 16,384-token prompt | 1,397 tokens/s | 2,119 tokens/s |
| Code benchmark, decode | 57 tokens/s | 59 tokens/s |
| Code benchmark, decode with the MTP head, one draft token | 76–78 tokens/s | 83–86 tokens/s |
| Decode after a 16,384-token prompt | 51 tokens/s | 57 tokens/s |
| Decode after a 16,384-token prompt, MTP head | 70 tokens/s | not measured |

With the MTP head loaded, prompts read about 2% slower, because its block reads them too. `TINTERO_QWEN4_PREFILL_CHUNK=2048` reads the 4,096-token prompt at 1,619 tokens/s.

| Tesla T4 15 GB, 10 GiB expert cache, chunk 2048, warm file cache | Tintero |
|---|---:|
| Reading a 4,096-token prompt | 220 tokens/s |
| Reading a 16,384-token prompt | 217 tokens/s |
| Decode | 24 tokens/s |

The T4 rows predate the faster decode and prompt kernels and the MTP head, which have only been measured on the DGX Spark.

To check the GPU engine against the FP32 host reference on a small synthetic model, including the tensor-core kernels and the expert cache:

```sh
python3 tools/qwen4_gpu_parity.py build/tintero
```

It also loads a random MTP head, whose drafts are nearly always rejected, to check that undoing a draft leaves the reply unchanged.

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.
