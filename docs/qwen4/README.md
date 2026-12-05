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

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. The experimental preset serves one text request at a time, with greedy generation, reasoning off and an 8,192-token context budget including the reply. Try a short request.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"temperature":0,"max_tokens":12}'
```

To compare a coding continuation against the reference token IDs, stop the server and run the native CLI check.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --case code
```

The check compares all four prompts when you omit `--case`. Its default reference uses the llama.cpp model graph with FP32 activations and dequantized projections, matching the arithmetic of the native kernels. Use `--reference llama-cuda` to compare with the stock quantized CUDA path. In the raw arithmetic prompt those two references pick different fourth tokens.

The engine runs the whole forward pass on the GPU. It reads the prompt in chunks of 512 tokens, with the experts and attention on tensor cores and their activations rounded to FP16. A decode step replays one CUDA graph when every weight is in GPU memory. The Qwen4 MTP head and concurrent generation are not implemented.

On a card that cannot hold the routed experts (about 18 GB in Q4_K_M), they stay in the GGUF file mapping and the engine keeps the ones in use in a GPU cache sized from the free memory at startup. Keep the GGUF on a local SSD and leave enough free RAM for the operating system to cache it. Two background threads read the experts and the per-layer embedding table through once after startup, and requests are slower until they finish.

| Environment variable | Effect |
|---|---|
| `TINTERO_QWEN4_PREFILL_CHUNK` | Prompt tokens per chunk, from 1 to 2048 (default 512). With the expert cache, 2048 uploads each expert less often. |
| `TINTERO_QWEN4_EXPERT_CACHE_MIB` | Upper limit for the expert cache. Setting it below the size of the experts also forces the cache on a card that could hold them. |
| `TINTERO_QWEN4_FP32=1` | Use the FP32 kernels everywhere. Slower, and the closest match to the reference tokens. |
| `TINTERO_QWEN4_PROFILE=1` | Print the time spent in each stage, and the cache hits and misses, when the process exits. |

Measured with Q4_K_M, greedy decoding and the first tokens of `serve/frontend.py` as the prompt:

| GPU | Prompt | Reading the prompt | Decode |
|---|---:|---:|---:|
| Tesla T4 15 GB, 10 GiB expert cache, chunk 2048 | 4,096 tokens | 220 tokens/s | 24 tokens/s |
| Tesla T4 15 GB, 10 GiB expert cache, chunk 2048 | 16,384 tokens | 217 tokens/s | 24 tokens/s |
| DGX Spark (GB10), all weights in GPU memory | 4,096 tokens | 766 tokens/s | 40 tokens/s |
| DGX Spark (GB10), all weights in GPU memory | 16,384 tokens | 744 tokens/s | 40 tokens/s |

On the same DGX Spark and prompts, llama.cpp `2d4f84836` read the prompt at about 2,100 tokens/s and decoded at 58 tokens/s. The T4 figures are from a warm file cache.

To check the GPU engine against the FP32 host reference on a small synthetic model, including the tensor-core kernels and the expert cache:

```sh
python3 tools/qwen4_gpu_parity.py build/tintero
```

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.
