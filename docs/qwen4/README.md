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

The Python server reads the tokenizer and chat template from this GGUF and sends token IDs to the native CUDA executable. The experimental preset serves one text request at a time, with greedy generation, reasoning off and a 2,048-token context budget including the reply. Try a short request.

```sh
curl -sS http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","messages":[{"role":"user","content":"What is 3 + 5?"}],"temperature":0,"max_tokens":12}'
```

To compare a coding continuation against the reference token IDs, stop the server and run the native CLI check.

```sh
python3 tools/qwen4_native_check.py --engine build/tintero \
  --model /path/to/Qwen4-35B-A3B-Q4_K_M.gguf --case code
```

The check compares all four prompts when you omit `--case`. Its default reference uses the llama.cpp model graph with FP32 activations and dequantized projections, matching the arithmetic of the native kernels. Use `--reference llama-cuda` to compare with the stock quantized CUDA path. In the raw arithmetic prompt those two references pick different fourth tokens.

The native engine currently reads prompt tokens one at a time. CUDA computes the matrix products, while the host maintains recurrent state and evaluates attention scores. The Qwen4 MTP head, batched prefill and concurrent generation are outside this first implementation.

For independent performance comparisons, see the [llama.cpp coding benchmarks](CODING.md). The [Q4_K_M weights](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) are shared by both engines.
