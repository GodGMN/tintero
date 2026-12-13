"""Run the CUDA engine's startup protocol with a tiny GGUF and fault-injecting CUDA shim."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
LAYERS = 3


def gguf_string(value):
    raw = value.encode()
    return struct.pack("<Q", len(raw)) + raw


def write_model(path):
    width, hidden, experts, vocab = 128, 128, 4, 32
    keys = {
        "block_count": LAYERS, "embedding_length": width,
        "attention.head_count": 1, "attention.head_count_kv": 1,
        "attention.key_length": 128, "expert_count": experts, "expert_used_count": 2,
        "expert_feed_forward_length": hidden, "attention.sliding_window": 32,
        "d_rel": 8, "rel_extent": 32, "attn_res.block_size": 1, "unpadded_vocab_size": vocab,
        "attention.layer_norm_rms_epsilon": 1e-5, "expert_weights_scale": 1,
        "qk_clip_threshold": 1, "rel_clip_threshold": 1, "log_scaling_alpha": 1,
        "log_scaling_n_floor": 1, "mlp_gate_softcap": 1, "mlp_up_softcap": 1,
        "final_logit_softcapping": 1,
    }
    entries = [("general.architecture", struct.pack("<I", 8) + gguf_string("inkling2"))]
    for key, value in keys.items():
        data = struct.pack("<If", 6, value) if isinstance(value, float) else struct.pack("<II", 4, value)
        entries.append(("inkling2." + key, data))
    entries.append(("inkling2.attention.sliding_window_pattern",
                    struct.pack("<IIQ", 9, 7, LAYERS) + bytes(LAYERS)))
    tensors = {
        "token_embd.weight": (8, width * vocab), "token_embd_norm.weight": (0, width),
        "output.weight": (8, width * vocab), "output_norm.weight": (0, width),
        "output_res_score.weight": (0, width),
    }
    for layer in range(LAYERS):
        prefix = f"blk.{layer}."
        for name, count in {
            "attn_q": width * width, "attn_k": width * width, "attn_v": width * width,
            "attn_r": 8 * width, "attn_gate": width * width, "attn_output": width * width,
        }.items():
            tensors[prefix + name + ".weight"] = (8, count)
        for name, count in {
            "attn_sink_proj": width, "shortconv_k_dyn": 4 * width, "shortconv_v_dyn": 4 * width,
            "ffn_gate_inp": experts * width, "ffn_norm": width, "attn_q_in_norm": width,
            "attn_k_in_norm": width, "attn_v_in_norm": width, "attn_q_clip": width,
            "attn_r_clip": 8, "attn_rel_proj": 32 * 8, "ffn_res_score": width,
            "shortconv_k": 4 * width, "shortconv_v": 4 * width,
            "shortconv_attn": 4 * width, "shortconv_mlp": 4 * width,
        }.items():
            tensors[prefix + name + ".weight"] = (0, count)
        tensors[prefix + "exp_probs_b.bias"] = (0, experts)
        if layer:
            tensors[prefix + "attn_res_score.weight"] = (0, width)
        for role in ("gate", "up", "down"):
            tensors[prefix + f"ffn_{role}_exps.weight"] = (20, experts * width * hidden)

    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(entries)))
    for key, data in entries:
        header += gguf_string(key) + data
    offset = 0
    for name, (kind, count) in tensors.items():
        header += gguf_string(name) + struct.pack("<IQIQ", 1, count, kind, offset)
        block_size, block_bytes = {0: (1, 4), 8: (32, 34), 20: (32, 18)}[kind]
        offset += count // block_size * block_bytes
        offset = (offset + 31) & ~31
    path.write_bytes(header + bytes((-len(header) % 32) + offset))


def main(engine, mock):
    preset = json.loads((ROOT / "docs/inkling2-mini/cuda-12gb-tiered.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        model = Path(tmp) / "fixture.gguf"
        write_model(model)
        args = preset["args"][:]
        args[args.index("--model") + 1] = str(model)
        # Keep the 32K KV settings and force the miniature model onto the partial-cache path.
        args += ["--vram-gb", "1.5", "--cache-gb", "0.02", "--ram-gb", "2", "--threads", "4"]

        def launch(name, overrides, *, ready=True, served=False, fallback=False, error=None,
                   cleanup=None, attempts=None):
            env = {k: v for k, v in os.environ.items() if not k.startswith("IK2_")}
            env.update(preset["env"], LD_PRELOAD=mock, IK2_WARM="", IK2_POP_OUT="")
            env.update(overrides)
            run = subprocess.run([engine, "--serve", *args], env=env, input="QUIT\n",
                                 capture_output=True, text=True, timeout=20)
            out = run.stdout + run.stderr
            try:
                assert (run.returncode == 0) == ready
                assert ("READY 32768 stop" in run.stdout) == ready
                assert ("GPU-served experts:" in run.stdout) == served
                if ready:
                    assert "kv=fp4-global ctx=32768" in run.stdout
                if error:
                    assert error in run.stderr
                fallback_message = "continuing with IK2_GPU_SERVED=0 IK2_HOST=mmap"
                assert run.stderr.count(fallback_message) == int(fallback)
                if ready and not served:
                    assert "experts: read where the files are mapped (IK2_HOST=mmap)" in run.stdout
                    assert "expert cache, GPU 0: 12 slots" in run.stdout
                    assert "resident: every expert in VRAM" not in run.stdout
                if cleanup:
                    marker, count = cleanup
                    assert run.stderr.count(marker) == count
                    if count and fallback:
                        assert run.stderr.rindex(marker) < run.stderr.index(fallback_message)
                if attempts:
                    operation, count = attempts
                    assert run.stderr.count(f"mock CUDA {operation} #") == count
            except AssertionError:
                raise AssertionError(f"{name} exited {run.returncode}\n{out}") from None
            print(f"{name}: {'READY 32768' if ready else 'startup failed as expected'}")
            if error:
                print(next(line for line in run.stderr.splitlines() if error in line))

        def fault(operation, at=1):
            return {"IK2_TEST_MAPPING_FAULT": operation, "IK2_TEST_FAIL_AT": str(at)}

        unregistered = "unregistered one mapped layer"
        freed = "freed one mapped layer"
        launch("explicit mmap control", {"IK2_GPU_SERVED": "0", "IK2_HOST": "mmap"},
               attempts=("cudaHostRegister", 0))
        launch("healthy GPU-served", {}, served=True, cleanup=(unregistered, LAYERS),
               attempts=("cudaHostGetDevicePointer", LAYERS))
        launch("first registration fails", fault("cudaHostRegister"), fallback=True, error="(CUDA status 2)",
               cleanup=(unregistered, 0), attempts=("cudaHostRegister", 1))
        launch("partial registration fails", fault("cudaHostRegister", 2), fallback=True, error="(CUDA status 2)",
               cleanup=(unregistered, 1), attempts=("cudaHostRegister", 2))
        launch("host registration unsupported", {**fault("cudaHostRegister"), "IK2_TEST_CUDA_STATUS": "801"},
               fallback=True, error="(CUDA status 801)", attempts=("cudaHostRegister", 1))
        launch("mapped host allocation fails", {**fault("cudaHostAlloc", 2), "IK2_ALLOC": "hostalloc"},
               fallback=True, error="(CUDA status 2)", cleanup=(freed, 1), attempts=("cudaHostAlloc", 2))
        for mode, marker in (("register", unregistered), ("hostalloc", freed)):
            launch(f"device pointer fails after {mode}",
                   {**fault("cudaHostGetDevicePointer", 2), "IK2_ALLOC": mode},
                   fallback=True, error="(CUDA status 1)", cleanup=(marker, 2),
                   attempts=("cudaHostGetDevicePointer", 2))
        launch("unrelated CUDA failure", {**fault("cudaHostRegister", 2), "IK2_TEST_CUDA_STATUS": "9"},
               ready=False, error="(CUDA status 9)", cleanup=(unregistered, 1),
               attempts=("cudaHostRegister", 2))
        launch("mmap startup also fails", {**fault("cudaHostRegister", 2), "IK2_TEST_FAIL_FALLBACK": "1"},
               ready=False, fallback=True, error="mock CUDA cudaMalloc failed during mmap startup",
               cleanup=(unregistered, 1),
               attempts=("cudaHostRegister", 2))
        launch("pre-check rejects low VRAM before loading",
               {"IK2_TEST_VRAM_TOTAL_MIB": "12288", "IK2_TEST_VRAM_FREE_MIB": "400"},
               ready=False, error="insufficient memory for the selected plan before loading weights",
               attempts=("cudaHostRegister", 0))
        launch("pre-check rejects insufficient host RAM before loading",
               {"IK2_RAM_MARGIN_MIB": "1048576"},
               ready=False, error="Host RAM: need",
               attempts=("cudaHostRegister", 0))


if __name__ == "__main__":
    main(*sys.argv[1:])
