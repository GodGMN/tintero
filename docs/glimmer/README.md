# Muse Glimmer 1.5 30B on NVIDIA L4

This experimental CUDA engine runs greedy text chat on one GPU. It uses [Meta's INT4 GGUF and optional DFlash-2 companion](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/tree/916bf4e6737f6e99751310a7d4c569f21da516aa). The two downloads total 17.57 GB. The model stays in VRAM and needs additional space for the KV cache and working buffers.

The source build has its own target. The guided installer does not install Glimmer. Only the Meta Q4_K layout is supported. Mixed Q4_K_M weights, tools, images, video, sampling and concurrent decode are outside this first implementation.

## Build and run

Use Linux with a CUDA development toolkit, CMake 3.24 or newer, a C++20 compiler and a Python environment with the [server dependencies](../../docker/requirements.txt). The L4 uses compute capability 8.9. Run the following from the repository root.

```sh
python3 -m pip install -r docker/requirements.txt
cmake -S . -B build -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release
cmake --build build --target tintero-glimmer glimmer_kernels_test -j4
./build/glimmer_kernels_test

base=https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-GGUF/resolve/916bf4e6737f6e99751310a7d4c569f21da516aa
model=Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf
draft=dflash-$model
mkdir -p models
curl -fL --retry 3 "$base/$model" -o "models/$model"
curl -fL --retry 3 "$base/$draft" -o "models/$draft"
python3 tintero.py glimmer "models/$model" --prompt 'How much is 7 times 6?' --tokens 512
python3 tintero.py glimmer "models/$model" --serve --draft "models/$draft" --width 7
```

The server listens on loopback. Omit `--draft` to run the target alone. Set `--context` to change the 8,192-token limit, which includes the prompt and the answer. Set `--port` to change the listening port.

```sh
curl -sS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"glimmer","messages":[{"role":"user","content":"Name the capital of France."}],"temperature":0,"max_tokens":512,"stream":true}'
```

The default reasoning effort is `low`. The chat template also understands `medium`, `high` and `xhigh`. Use `--effort` or the request's `reasoning_effort`. The server emits only text addressed to the user. Generation limits include all tokens, so a response can reach the limit before the answer begins.

## Reproduce the measurements

```sh
python3 tintero.py glimmer "models/$model" --bench --save plain.json
python3 tintero.py glimmer "models/$model" --bench --draft "models/$draft" --width 7 --save draft.json
```

Each process warms up on the Python prompt, then generates 192 tokens per case on four coding prompts with a fresh context. The benchmark ignores end tokens to keep lengths fixed. The output files include raw input and generated token IDs for comparison. Decode speed counts 191 tokens per case after the first token and divides their sum by total decode time. The prompt measurement includes the first prediction. These short runs measure throughput, not whether the generated code passes tests.

The target stores keys and values in FP16. The 39 local attention layers rotate positions and retain a 2,048-token window plus room for a verification block. The 13 global layers use the full context without rotation. DFlash-2 reads the inputs to layers 2, 14, 26, 38 and 50. Only the verified prefix enters its persistent cache. The single-token and batched projections use the same reduction order on the L4. Set `TINTERO_GLIMMER_DP4A=1` to test the alternative Q4_K kernels shared with Qwen4.

## Compare with llama.cpp

Use a separate [llama.cpp checkout](https://github.com/ggml-org/llama.cpp/tree/e922afc6eaafefa3aafe1ef5a806643171b46841) at the revision below. Tintero uses it only for comparison. Run the commands in the same shell as the download commands.

```sh
ref=third_party/llama-glimmer
git init "$ref"
git -C "$ref" fetch --depth=1 https://github.com/ggml-org/llama.cpp.git e922afc6eaafefa3aafe1ef5a806643171b46841
git -C "$ref" checkout --detach FETCH_HEAD
cmake -S "$ref" -B "$ref/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_UI=OFF
cmake --build "$ref/build" --target llama-server -j4
bin="$PWD/$ref/build/bin"
c++ -std=c++17 -I"$ref/include" -I"$ref/ggml/include" tests/glimmer_logits.cpp -L"$bin" -Wl,-rpath,"$bin" -lllama -o build/glimmer-reference
python3 tools/glimmer_check.py "models/$model" --reference build/glimmer-reference --draft "models/$draft" --long
python3 tintero.py glimmer "models/$model" --bench --server "$bin/llama-server" --save reference.json
python3 tintero.py glimmer "models/$model" --bench --server "$bin/llama-server" --draft "models/$draft" --width 7 --save reference-draft.json
```

The parity check compares all 202,048 next-token logits. It reports the highest-scoring token, cosine similarity and largest absolute error for each input. It also checks 32 greedy tokens per input with and without speculation. The optional long case crosses the local attention window.

## L4 results

### Draft width

One NVIDIA L4 with 23,034 MiB, driver 580.82.07, CUDA 13.0 and an 8,192-token context. One run per setting, 633 prompt tokens and 768 generated tokens across the four cases. Compilation jobs ran on the host during the native sweep. Small differences between widths may be timing noise.

| Engine | Proposals | Prompt tokens/s | Decode tokens/s | Accepted / offered | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tintero | 0 | 122.96 | 13.82 | — | 60.45 |
| Tintero | 3 | 115.02 | 16.69 | 470 / 870 | 51.28 |
| Tintero | 7 | 111.70 | 19.56 | 515 / 1,710 | 44.73 |
| Tintero | 11 | 115.18 | 19.36 | 527 / 2,530 | 44.95 |
| Tintero | 15 | 112.55 | 18.80 | 528 / 3,398 | 46.25 |

Seven proposals gave the best observed decode speed. All four widths reproduced all 768 tokens of native greedy decoding. Increasing the width from 7 to 15 added 13 accepted tokens and 1,688 proposals.

### Comparing engines

The runs below used the same GPU after the builds finished. The two engines received identical prompt IDs. Timings include the same number of generated tokens, but the sequences can differ across engines. With llama.cpp, two of four greedy completions changed when speculation was enabled.

| Engine | Proposals | Prompt tokens/s | Decode tokens/s | Accepted / offered | Total seconds |
| --- | ---: | ---: | ---: | ---: | ---: |
| Tintero | 0 | 116.91 | 13.69 | — | 61.23 |
| Tintero | 7 | 113.69 | 19.62 | 515 / 1,710 | 44.51 |
| llama.cpp | 0 | 523.90 | 15.66 | — | 50.01 |
| llama.cpp | 7 | 523.18 | 40.02 | 536 / 1,580 | 20.30 |

DFlash-2 increased Tintero decode speed by 43% and preserved all 768 generated tokens in this run. With seven proposals, llama.cpp decoded about twice as fast as Tintero.

In the separate logit comparison, Tintero and llama.cpp chose the same first token for all seven inputs. The lowest cosine similarity was 0.999603 and the largest absolute difference was 1.16066, both on the 2,226-token case. These results cover a single local window wrap. They do not establish full-context accuracy or capacity.
