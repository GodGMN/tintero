# NemoChonk Nano

[L4 checks and benchmark results](RESULTS.md)

Experimental text support for Mistral 5 Nano 95B-A7B. Build from this checkout. The presets load the tokenizer from the GGUF and use the same Mistral v15 conversation format, including tool calls on IQ2_XXS. They select low reasoning effort, greedy decoding, 512-token prefill chunks and a 4,096-token context.

| Preset | GGUF | Bytes | SHA-256 |
| --- | --- | ---: | --- |
| [DMix](dmix.json) | [Me-Daniel, DMix-Q2_K](https://huggingface.co/Me-Daniel/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/dfe5881b8782dc3def8bcf25883be0b5891286f0/NemoChonk-Nano-95B-A7B-Preview-30.7G-DMix-Q2_K.gguf) | 30,691,576,064 | `36835681435f94ff1dc879b1078487678ce806b7394929ab64fad53eda565bc0` |
| [IQ2_XXS](iq2-xxs.json) | [AtomicChat, IQ2_XXS](https://huggingface.co/AtomicChat/NemoChonk-Nano-95B-A7B-GGUF/resolve/bba6846a4e3ac82f21905d03d70607fab2810fda/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS/NemoChonk-Nano-95B-A7B-Preview-IQ2_XXS.gguf) | 28,946,523,744 | `732e39afe86a93aadc70bb652716581f37943d619f45cb8ce36b851aeb47bd2d` |

Start with DMix. IQ2_XXS saves about 1.63 GiB on disk and reduces the size of the routed experts when other applications need RAM. Put one GGUF in `models/` or supply its path with `--model`.

## NVIDIA CUDA

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DTINTERO_ENABLE_CUDA=ON -DTINTERO_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build --target tintero nemochonk_cache_test nemochonk_cuda_test
ctest --test-dir build -R nemochonk --output-on-failure
python3 serve/server.py --engine tintero --config docs/nemochonk/dmix.json --model "$GGUF"
```

With the server running, use `python3 tools/nemochonk/smoke.py` to check chat, tool calls and results, streamed output, Responses, Messages and a complete Python answer. It checks generated text without executing it.

## AMD RDNA (HIP)

The HIP port is experimental and awaits validation on a physical Radeon. Use Linux with the ROCm development toolkit (including hipBLAS, hipCUB and rocPRIM), CMake 3.24+, Ninja and a C++20 compiler. Run from the repository root with an idle GPU. Set `ROCM` if the installation is outside `/opt/rocm`.

### Check the GPU without downloading weights

The script detects the architecture with `amdgpu-arch`. If multiple architectures appear, select one GPU with `HIP_VISIBLE_DEVICES` and pass its architecture as the first argument to both commands, for example `gfx1100` for the RX 7900 XTX or `gfx1201` for the Radeon AI PRO R9700.

```bash
tools/nemochonk/check_hip.sh
```

This builds the host cache test and `nemochonk_cuda_test` in `build-hip/`. Despite its name, the latter runs HIP projections, routing, recurrence and sparse attention on this build. A skipped device test (exit 77) stops the script. Only proceed after both tests pass.

### Check inference

Download one [GGUF from the table above](#nemochonk-nano) to a local SSD. The script uses the [HIP preset](dmix-hip.json) with the supplied model path for either quantization. It prints the SHA-256 for comparison with the table.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r docker/requirements.txt
tools/nemochonk/check_hip.sh /path/to/model.gguf
```

The script repeats the hardware checks, builds the engine, tests the embedded tokenizer and starts a private server on a free loopback port. It runs the eight API checks in [smoke.py](../../tools/nemochonk/smoke.py) and stops its server on exit. Look for `NemoChonk HIP inference passed.` Report the commit, GPU, HIP version, GGUF, command and first failure or final success line. The script prints the server log path. Review logs for local paths before sharing.

### Optional numerical comparison

To compare logits with llama.cpp, build the native helper with the HIP compiler and the shim in place of `nvcc`:

```sh
export ROCM="${ROCM:-/opt/rocm}"
arch=gfx1100  # replace with your GPU target
"$ROCM/llvm/bin/clang++" -x hip --offload-arch="$arch" -O3 -std=c++20 -DSTRATA_USE_HIP=1 \
  -Iinclude/strata/hip_compat -include include/strata/hip_compat/cuda_runtime.h \
  tools/nemochonk/logits.cpp src/nemochonk/engine.cu src/nemochonk/model.cpp \
  -L"$ROCM/lib" -lamdhip64 -o build-hip/nemo-logits
```

`tools/nemochonk/limit.py` only works with CUDA.

## Memory and features

- A single GPU stores dense projections, recurrent state, a prompt checkpoint, KV and index keys, and an LRU cache of paired expert projections per routed layer. A shared area holds a prompt batch's overflow. Expert selection can overlap attention and the shared FFN.
- The model file is mapped read-only. Experts enter VRAM on demand. The OS caches file pages in RAM and reads evicted pages from storage. Use a local SSD. On Linux the disk figure in `DONE` is the change in the process's physical read counter during the request, including embeddings. Other platforms currently report zero.
- Set `--vram-gb`, `--cache-gb` or `--ram-gb` in the preset's `args`. These respectively cap engine allocations on the GPU, persistent GPU expert slots, and the model's target working set of mapped expert pairs. The RAM setting excludes the file header, embeddings, staging buffers, page boundaries and unrelated OS cache. Without a RAM limit the OS manages eviction. Reserve memory for the driver, desktop and other applications.
- `--chunk` sets the prefill batch (up to 512). Increasing it uses more workspace. Context length also consumes memory. The GGUF's training context is not a guarantee of available memory or tested accuracy.
- One active conversation, streaming, STOP, exact prompt-prefix reuse, seeded sampling, penalties, logit bias, thinking budgets and tool calls. The model accepts low, high or max effort. A client asking to disable reasoning selects low effort. The server separates any generated reasoning. No vision, multi-GPU, simultaneous slots, adapters or draft model support.

## Reproducing comparisons

Run the two commands sequentially on an otherwise idle machine with identical free GPU memory and RAM. Use llama.cpp b13468. Both evaluate the same token IDs, use one sequence, greedy decoding and a fresh prompt for each case. The first request warms the engine. JSONL includes time in milliseconds to evaluate the prompt, generation time, wall time and complete token sequences. A different continuation can change both token count and expert traffic.

```sh
NEMO_GGUF="$GGUF" python3 -m unittest serve.test_nemochonk
python3 tools/nemochonk/bench.py llama "$GGUF" --rounds 2 > llama.jsonl
python3 tools/nemochonk/bench.py tintero "$GGUF" --chunk 512 --rounds 2 > tintero.jsonl
python3 tools/nemochonk/summarize.py llama.jsonl tintero.jsonl
```

On a dedicated, single-GPU Linux VM with excess memory, prefix either command with
`python3 tools/nemochonk/limit.py --gpu-mib 10600 --ram-gib 32`. This helper uses psutil, holds GPU allocations and touches anonymous memory until the requested amount remains available. It changes memory pressure for the whole VM. The RAM target describes initial MemAvailable. Usage can change during the run. Keep other work off the machine.

To reproduce the lower-memory IQ2_XXS run, use `--gpu-mib 8848 --ram-gib 22` on the memory helper and append `--max-tokens 64` to both benchmark commands. Run llama.cpp first. The short cap measures throughput and can truncate answers.

For numerical checks, replay the reference continuations on both engines. Build the reference helper with headers and shared libraries from the same llama.cpp version. It places all routed experts on the CPU to make the comparison independent of the CUDA expert kernels. The speed comparison above lets llama.cpp fit layers to the GPU instead.

```sh
c++ -O3 -std=c++20 -DNEMO_REFERENCE tools/nemochonk/logits.cpp -I"$LLAMA/include" -I"$LLAMA/ggml/include" -L"$LLAMA_LIB" -Wl,-rpath,"$LLAMA_LIB" -lllama -lggml -lggml-base -o build/nemo-reference
nvcc -O3 -std=c++20 -arch=native tools/nemochonk/logits.cpp src/nemochonk/engine.cu src/nemochonk/model.cpp -o build/nemo-logits
python3 - <<'PY' > cases.txt
import json
for row in map(json.loads, open("llama.jsonl")):
    if row["iteration"] == 0:
        print(len(row["ids"]), *row["ids"], *row["output"][:12])
PY
LLAMA_LIB="$LLAMA_LIB" build/nemo-reference "$GGUF" ref.f32 < cases.txt
build/nemo-logits "$GGUF" native.f32 < cases.txt
python3 tools/nemochonk/compare.py ref.f32 native.f32
```

Each row holds 262,144 FP32 logits (1 MiB). The comparison reports top-1 agreement, the fraction of native winners in the reference top five, KL divergence in nats and the reference log probability gap between the two winners.
