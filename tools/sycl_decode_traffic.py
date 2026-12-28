"""Estimate one warm direct decode step for the resident Qwen4 B50 preset."""
import argparse
from collections import Counter
import json
from pathlib import Path

from tools.gguf_reader import GGUFFile

CHUNK = 64 << 20
PAIRED = {"IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S"}


def router_bytes(file, offset: int, elements: int) -> int:
    """Match the lossless B50 high-word check for FP32 routers."""
    file.seek(offset)
    data = file.read(elements * 4)
    if len(data) != elements * 4:
        raise ValueError("Incomplete FP32 router")
    return len(data) if any(data[::4]) or any(data[1::4]) else len(data) // 2


def slices(size: int, rows: int) -> list[int]:
    """Keep whole vocabulary rows in each cache allocation."""
    if rows <= 0:
        raise ValueError("Empty vocabulary")
    stride, remainder = divmod(size, rows)
    if remainder or not 0 < stride <= CHUNK:
        raise ValueError("Invalid vocabulary row size")
    step = CHUNK // stride * stride
    return [min(step, size - pos) for pos in range(0, size, step)]


def schedule(model: GGUFFile, visible: int):
    """Return logical bytes per operation and the number of projection MACs.

    The first shard of this preset contains all projection weights. Exclude
    token and PLE lookups, normalization, intermediate buffers and KV traffic.
    A full recurrent state read and write counts as two reads of that size.
    """
    meta = model.metadata
    if meta["general.architecture"] != "qwen4exp" or meta["qwen4exp.embedding_length"] != 2048:
        raise ValueError("Expected the resident B50 Qwen4-35B-A3B layout")
    layers = meta["qwen4exp.block_count"] - meta["qwen4exp.nextn_predict_layers"]
    active = meta["qwen4exp.expert_used_count"]
    if layers != 40 or active != 8:
        raise ValueError("Expected 40 target layers and eight active experts")
    ratios = meta["qwen4exp.attention.compress_ratios"]
    top = meta["qwen4exp.attention.indexer.top_k"]
    state = meta["qwen4exp.ssm.inner_size"] * meta["qwen4exp.ssm.state_size"] * 4
    tensors = {t.name: t for t in model.tensors}
    result = []
    macs = 0

    with model.path.open("rb") as file:
        def add(group, *names):
            nonlocal macs
            total = 0
            for name in names:
                t = tensors[f"{prefix}{name}.weight"]
                size = t.expected_bytes()
                if not size:
                    raise ValueError(f"Unknown byte count for {t.name}")
                if name == "ffn_gate_inp" and t.type_name == "F32" and t.shape == [2048, 256]:
                    size = router_bytes(file, model.data_start + t.offset, t.elements)
                if name.endswith("_exps"):
                    if len(t.shape) != 3 or t.shape[2] < active or size % t.shape[2]:
                        raise ValueError(f"Invalid expert matrix {t.name}")
                    total += size // t.shape[2] * active
                    macs += t.elements // t.shape[2] * active
                else:
                    total += size
                    macs += t.elements
            result.append((group, total))

        for layer in range(layers):
            prefix = f"blk.{layer}."
            if prefix + "ple_key.weight" in tensors:
                add("dense", "ple_key")
                add("dense", "ple_value")
            add("mixer", "hc_attn_down_inject")
            add("mixer", "hc_attn_up")
            if prefix + "ssm_out.weight" in tensors:
                add("dense", "attn_qkv_gate")
                add("dense", "ssm_beta_alpha")
                result.append(("state", 2 * state))
                add("dense", "ssm_out")
            else:
                pool = ratios[layer]
                if pool:
                    add("dense", "indexer.k_proj")
                    if visible // pool > top // pool:
                        add("dense", "indexer.q_proj")
                add("dense", "attn_q")
                add("dense", "attn_k", "attn_v")
                add("dense", "attn_output")
            add("mixer", "hc_ffn_down_inject")
            add("mixer", "hc_ffn_up")
            add("router", "ffn_gate_inp", "ffn_gate_inp_shexp")
            add("shared", "ffn_gate_shexp", "ffn_up_shexp")
            add("shared", "ffn_down_shexp")
            gate = tensors[prefix + "ffn_gate_exps.weight"]
            if gate.type_name in PAIRED and gate.type_id == tensors[prefix + "ffn_up_exps.weight"].type_id:
                add("routed", "ffn_gate_exps", "ffn_up_exps")
            else:
                add("routed", "ffn_gate_exps")
                add("routed", "ffn_up_exps")
            add("routed", "ffn_down_exps")
        prefix = ""
        add("dense", "output_hc_down")
        add("dense", "output_hc_up")
        add("vocabulary", "output")
        group, size = result.pop()
        result.extend((group, n) for n in slices(size, tensors["output.weight"].shape[1]))
    return result, macs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("docs/qwen4/sycl-b50-resident.json"))
    parser.add_argument("--visible", type=int, default=62, help="Positions including the current input")
    parser.add_argument("--sizes", type=Path, help="Write byte counts for the SYCL streaming-read test")
    args = parser.parse_args()
    if not 1 <= args.visible <= 32768:
        parser.error("--visible must be between 1 and 32768")
    try:
        options = json.loads(args.config.read_text())["args"]
        model = GGUFFile(Path(options[options.index("--model") + 1]))
        chunks, macs = schedule(model, args.visible)
        if args.sizes:
            with args.sizes.open("x") as output:
                for _, size in chunks:
                    print(size, file=output)
    except (OSError, KeyError, ValueError, IndexError) as exc:
        parser.error(str(exc))
    totals = Counter()
    for group, size in chunks:
        totals[group] += size
    for group, size in totals.items():
        print(f"{group:12} {size:>12} bytes")
    print(f"{len(chunks)} operations, {sum(totals.values())} logical bytes, {macs} projection MACs")
    print("Excludes KV, activations and lookup traffic. Physical memory traffic depends on cache reuse.")


if __name__ == "__main__":
    main()
