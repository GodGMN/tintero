# Inkling-2-Mini and Qwen4 on Apple Silicon

Tintero's Metal engine uses llama.cpp for the model graph and GPU kernels. The
regular Tintero server handles chat templates, streaming, and the OpenAI and
Anthropic APIs.

The Inkling preset uses an 8,192-token
context and a 13.6 GB GGUF. It was tested on an Apple M5 with 24 GB of unified
memory, with both streaming and non-streaming chat requests.

## Use a release archive

On Apple Silicon with macOS 15 or newer, choose a [release](https://github.com/GodGMN/tintero/releases)
that includes a `macos-arm64-metal.tar.gz` archive. Download the archive and
`SHA256SUMS.txt` into an empty directory. From that directory, verify and extract it:

```sh
set -- tintero-*-macos-arm64-metal.tar.gz
archive=$1
awk -v file="$archive" '$2 == file {print; found=1} END {exit !found}' SHA256SUMS.txt > metal.sha256 &&
  shasum -a 256 -c metal.sha256 &&
  tar -xzf "$archive"
cd "${archive%.tar.gz}"
./build-metal/tintero --help
```

Continue with [Qwen4](#experimental-qwen4-on-a-16-gb-mac) or
[Inkling](#run-the-inkling-server) from the extracted directory.

## Build from source

From the Tintero checkout on an Apple Silicon Mac with the Xcode Command Line Tools,
CMake 3.24+, Ninja and Git:

```sh
git clone --depth 1 --branch v1.1.0 https://github.com/ggml-org/llama.cpp.git third_party/llama.cpp
cmake -S . -B build-metal -G Ninja -DTINTERO_ENABLE_METAL=ON
cmake --build build-metal --target tintero --parallel
```

Use `-DLLAMA_DIR=/path/to/llama.cpp` to point to an existing `v1.1.0` checkout.
This release includes the [Inkling loop fix](https://github.com/ggml-org/llama.cpp/pull/32704).
The executable embeds the shader sources and compiles them through Metal at runtime.

## Experimental Qwen4 on a 16 GB Mac

From the unpacked arm64 archive on macOS 15+, run these commands with native Python 3.9+
and curl. Start with the first command. Quit memory-heavy apps before testing.

```sh
python3 tools/qwen4_metal_testkit.py iq2 --quick
python3 tools/qwen4_metal_testkit.py iq2
python3 tools/qwen4_metal_testkit.py iq3-mmap
```

IQ2 downloads 23.4 GB from Unsloth. IQ3 downloads another 37.3 GB from ISTA-DASLab,
including the Q8_0 n-gram file saved under the second shard name. Allow at least 5 GiB
of additional free space. The kit resumes downloads and verifies SHA-256. Keep the
models directory when updating the package.

IQ2 requests full layer offload. IQ3 uses `--cpu-moe` for mapped routed experts.
Both rely on libllama's lazy access to large PLE tables. CPU and GPU share memory.
Neither preset guarantees residency or a particular speed on an M1.

If IQ2 causes heavy swap, try `python3 tools/qwen4_metal_testkit.py iq2 --quick --cpu-moe`.
This maps routed experts on the CPU using the same IQ2 files, prompts and reference
tokens. Compare the two quick runs at the same wired limit, with similar starting
swap and other apps closed. Check for `buffer type overridden to CPU` in the
`metal-iq2-mmap-*` engine log. The memory and speed trade-off on M1 is unmeasured.

The default run leaves system settings alone. On a 16 GB M1, optional `--wired-13`
requests a 13312 MiB wired limit via sudo for the benchmark and restores the previous
value on normal exit or a handled failure. The kit reads the value back and records it in
`system.log`. Raising the limit can cause severe memory pressure.
If interrupted by a hard kill, restore the original value recorded in system.log or reboot.

The quick run checks greedy generation and 512-token inputs. The full run uses repeated
code and prose at 512, 2048 and 8192 tokens. The last size fills the context, so it
only measures prefill. Decode rates exclude the first sampled token. Return the printed
`metal-*.tar.gz` for diagnosis. It includes engine output, token IDs, timings, system
details, memory and swap samples, and any error trace. `memory.json` summarizes
system-wide swap at the first, peak and last samples, peak wired memory and
the lowest free percentage reported by `memory_pressure -Q`. Nothing is uploaded automatically.

To serve after testing, install the Python dependencies as below and run
`./tintero.sh --config docs/qwen4/metal-16gb-iq2.json` or use
`docs/qwen4/metal-16gb-iq3-mmap.json`. Both read the tokenizer from the GGUF.

### M1 results with IQ2 and a 13312 MiB wired limit

One 16 GB Apple M1 on macOS 26.5.1 completed the full Unsloth UD-IQ2_XXS run.
Metal reported 42/42 layers offloaded and lazy reads for the 10986 MiB PLE table.
All eight greedy smoke tokens matched the CPU reference. The run used an 8192-token
FP16 context, 128-token chunks and no prompt cache hits.

| Input tokens | Code prefill (tok/s) | Prose prefill (tok/s) | Code decode (tok/s) | Prose decode (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 143.86 | 165.73 | 16.52 | 16.56 |
| 2048 | 156.55 | 160.47 | 15.76 | 16.25 |
| 8192 | 138.63 | 141.54 | — | — |

The shorter cases generated 64 tokens each. Across 38 samples, system swap rose
from zero to a peak of 2709.69 MiB and ended at 2669.69 MiB. System-wide
wired memory peaked at 12666 MiB and the free percentage fell from 69% to 8%.
Start with the default wired limit. This run did not test that limit, IQ3,
or the HTTP server.

## Run the Inkling server

From the extracted directory or source checkout, use Python 3.10+:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r docker/requirements.txt huggingface_hub
hf download unsloth/Inkling-2-Mini-GGUF Inkling-2-Mini-UD-Q3_K_XL.gguf --local-dir models
python tools/strata_tokenizer.py --gguf models/Inkling-2-Mini-UD-Q3_K_XL.gguf \
  --out ik2 --chat-template tools/ik2/chat_template.jinja
./tintero.sh --config docs/inkling2-mini/metal-apple-silicon.json --host 127.0.0.1 --port 8085
```

Once the server reports it is ready:

```sh
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"inkling-2-mini","messages":[{"role":"user","content":"What is 17 + 25? Answer with the number only."}],"reasoning_effort":"none","temperature":0,"max_tokens":48}'
```

`build-metal/tintero.log` shows the selected Metal device and how many layers
were offloaded. If allocations fail, reduce `--max-context` or `--chunk` in
your config, or pick a smaller Inkling-2-Mini GGUF and export its tokenizer.

The stock ggml-org `Inkling-2-Mini-IQ4_NL.gguf` also passed the Metal smoke
check on the M5 at 1,024 context positions. Use its path for `--model` in a
copy of the Metal preset if you want to use that GGUF.

Metal serves one text generation at a time, with an FP16 KV cache. It can reuse
the live cache when the next prompt extends the cached tokens. Vision, token
log probabilities and biases, quantized KV, continuous batching,
expert tiering, and runtime abliteration are unavailable on Metal.

Local attention layers cache their sliding window plus space for a batch.
Global attention layers keep the full context. With the default 8,192-token
context and 128-token chunks, Inkling-2-Mini allocates 200 MiB of local KV
buffers and 256 MiB of global KV buffers. These figures exclude model
weights, recurrent state and compute buffers.

## Learned drafting for new content

The default build supports ordinary decoding and prompt lookup with plain
`llama`. To enable experimental DSpark, reconfigure the source build above.
DSpark uses the `llama-common` speculative API from llama.cpp v1.1.0
(`171527522610996f5f0acf12334e185156ca8f44`). The `qwen4_cpu_smoke` target
always links only the core library.

```sh
cmake -S . -B build-metal -DTINTERO_ENABLE_METAL=ON -DTINTERO_METAL_DSPARK=ON
cmake --build build-metal --target tintero --parallel
```

Use the [DSpark preset](inkling2-mini/metal-apple-silicon-dspark.json)
with the same Inkling-2-Mini target. Download the matching 504 MB draft file.
Older conversions with a different vocabulary size are incompatible.

```sh
hf download unsloth/Inkling-2-Mini-GGUF dspark-Inkling-2-Mini-Q8_0.gguf --revision 8078d149286eec7193795413b9e0643da6d11fa1 --local-dir models
echo '3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0  models/dspark-Inkling-2-Mini-Q8_0.gguf' | shasum -a 256 -c -
./tintero.sh --config docs/inkling2-mini/metal-apple-silicon-dspark.json --host 127.0.0.1 --port 8085
```

With greedy decoding, DSpark uses features from four Inkling layers to predict
new tokens. The engine trims the draft at the first token whose share of the
top ten candidates' probability mass falls below 65% when backend logits are
available. Inkling checks the remaining guesses in a batch and decides every
output token. A mismatch discards the suffix from both caches. Batch rounding
can still change close decisions.

The preset disables reasoning and sets temperature to zero. A positive
temperature skips proposals but still pays for draft features. Use the regular
preset for sampling. Speed depends on how often guesses match and can regress
on prose. Set `--draft-max` from 1 to 7 (default 3), leaving at least two slots
free in the chunk and context. Use either `--dspark FILE` or `--lookup N`.

## Experimental adaptive drafting

The [adaptive preset](inkling2-mini/metal-apple-silicon-adaptive.json) adds
`--adaptive` to DSpark. Every six draft calls it counts accepted tokens,
including zero for a fully trimmed draft. Fewer than six accepted tokens
triggers a pause of 12 ordinary decode steps. Repeated misses increase the
pause to 24 and then 48 steps. A productive window resets it to 12. Each
request starts fresh. The draft cache still receives target features while
paused. The policy estimates savings from acceptance, without measuring GPU time.

Run these checks with the Python environment activated. The benchmark warms
each process and records prompt length, prefill and decode times, token IDs,
and draft counts. A difference from ordinary greedy decoding returns a nonzero
exit status after all modes finish.

```sh
cmake --build build-metal --target ik2-draft-policy-test
build-metal/ik2-draft-policy-test
python tools/ik2_metal_bench.py --out logs/metal-sweep --tokens 97 --holdout
```

## Prompt lookup for code edits

When most of the response repeats the input, use the optional
[lookup preset](inkling2-mini/metal-apple-silicon-lookup.json). It uses the
same weights with greedy decoding and reasoning disabled.

```sh
./tintero.sh --config docs/inkling2-mini/metal-apple-silicon-lookup.json --host 127.0.0.1 --port 8085
```

With `--lookup 47`, a four-token match in the prompt proposes up to 47
following tokens. Inkling checks the proposals in one batch. At the first
disagreement the engine drops the remaining proposals and restores the
attention and recurrent state. Only model-selected tokens reach the client.
Different batch sizes can still change floating-point rounding.

Lookup is off by default. Use 1 to 64 proposals and leave at least two slots
free in both the chunk and context. Positive temperature skips proposals. The engine
still reserves recurrent snapshots at startup, about 172 MiB extra at 47.
Use the regular preset for original writing, where few proposals match.
The response timings include `draft_n` and `draft_n_accepted`.

## Smoke check

Run the serving protocol test against the built engine and model:

```sh
python tests/ik2_metal_smoke.py models/Inkling-2-Mini-UD-Q3_K_XL.gguf
```

Add `--check-window` to compare a cached continuation with a cold replay
after the local cache wraps. This check uses a 2,048-token context.
Use `--check-lookup` to test prompt lookup and sampled requests. With a DSpark
build, use `--dspark models/dspark-Inkling-2-Mini-Q8_0.gguf` to compare learned
drafting with undrafted top-k 1 generation. Both checks stop mid-draft, compare
exact and extended prefix reuse with cold runs, and cancel during decode.
