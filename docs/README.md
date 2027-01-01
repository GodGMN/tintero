# Tintero documentation

## Build and run

- [Guided installer](INSTALLER.md) and [HTTP API](API.md)
- [Qwen4 on NVIDIA](qwen4/README.md) and [experimental AMD builds](qwen4/HIP.md)
- [Muse Glimmer 1.5 on NVIDIA and AMD (experimental)](glimmer/README.md)
- [Inkling with Docker or from source](INKLING-SETUP.md), [12 GB CUDA cards](PRESETS.md#12-gb-cuda-cards), [Windows](INKLING2-MINI.md#native-windows-startup) and [Apple Silicon](METAL.md)
- [Build the HIP engine and tests](HIP-PORT.md#build-the-hip-engine)
- [Export the tokenizer and start the API server](HIP-PORT.md#serve-the-iq4_nl-model-on-gfx1100)
- [Upstream RTX 3090 build and model files](INKLING2-MINI.md)

## Settings

- [RX 7900 XTX preset](inkling2-mini/ik2-mini-gfx1100.json)
- [Context size and FP4 cache profiles](HIP-PORT.md#named-fp4-profiles)
- [Concurrent requests and batch size](HIP-PORT.md#concurrent-decode-for-short-chat-requests)
- [Experimental adaptive memory management](ADAPTIVE-MEMORY.md)
- [Runtime ablation](inkling2-mini/runtime-ablation-gfx1100.md)
- [Sparse long-context decode](inkling2-mini/sparse-decode.md)
- [MongrelKV memory-page injection](MONGRELKV.md)

## Tests and measurements

- [Generation speed by model and GPU](RESULTS.md)
- [Reproduce an Inkling benchmark](BENCHMARK.md)
- [Run `tintero doctor` for reproducible performance reports](DOCTOR.md)
- [Run or schedule the local GPU smoke check](GPU-SMOKE.md)
- [Run the kernel and host reference tests](HIP-PORT.md#verification)
- [Compare decode logits with the CPU reference](HIP-PORT.md#forced-decode-comparison)
- [RX 7900 XTX throughput and VRAM measurements](HIP-PORT.md#full-model-measurements-at-393216-reserved-tokens)
- [Evaluate MFlashKV on Linux against regular files](MFLASHKV-EVAL.md)
