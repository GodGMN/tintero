"""Check native prefill and decode logits against an exactly representable Q8_0 model edit (an attention
projection or a fused routed-expert group)."""
import argparse
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from gguf_reader import GGUFFile
from gguf_writer import GGUFWriter


def overlay(folder, base, name, dims, blocks, type_id=None):
    # tintero reads ordinary split GGUFs. The second shard supplies just this matrix.
    folder.mkdir()
    first = folder / "fixture-00001-of-00002.gguf"
    try:
        first.symlink_to(base)
    except OSError:   # (Windows without developer mode: the same file by hard link, or a copy past that)
        try:
            os.link(base, first)
        except OSError:
            shutil.copyfile(base, first)
    tensor = name.encode()
    header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, len(tensor)) + tensor
    # one tensor: its rank, its dims (innermost first), F32 or Q8_0 (or the caller's GGML type id), and its data's offset
    header += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", int(d)) for d in dims)
    header += struct.pack("<IQ", type_id if type_id is not None else (8 if blocks.dtype == np.uint8 else 0), 0)
    with (folder / "fixture-00002-of-00002.gguf").open("wb") as out:
        out.write(header + bytes(-len(header) % 32))
        out.write(blocks.tobytes())
    return first


def check(base, exe, folder, target, chunk=1, gen=4, dtype="f32"):
    model = GGUFFile(base)
    # Compare at the final physical layer so upstream expert routing sees identical inputs.
    last = model.metadata["inkling2_loop.block_count"] - 1
    layer = f"blk.{last}.attn_{target}.weight"
    folder.mkdir(parents=True)
    tensor = next(t for t in model.tensors if t.name == layer)
    width, rows = tensor.shape
    type_name = tensor.type_name
    assert type_name in BLOCKS and width % 32 == 0, f"{layer}: {type_name} is not a fixture type"
    type_id, block_bytes = BLOCKS[type_name]
    # Rank two. Even rows copy one original projection row, odd rows copy the negative
    # of another. Flipping the stored FP16 scale sign is exact, including -128 codes.
    blocks = np.memmap(base, "u1", "r", model.data_start + tensor.offset, (rows, width // 32, block_bytes))
    sources = np.array(blocks[[10, 37]])
    a = block_values(sources, type_name).reshape(2, width)
    b = np.zeros((rows, 2), dtype="f4")
    b[::2, 0], b[1::2, 1] = 0.5, -0.5
    adapter = folder / "rank-two.gguf"
    writer = GGUFWriter()
    writer.add("general.type", "adapter")
    writer.add("adapter.type", "lora")
    writer.add("general.architecture", model.metadata["general.architecture"])
    writer.add("adapter.lora.alpha", 4.0, "f32")
    add = writer.add_f16 if dtype == "f16" else writer.add_f32
    for suffix, matrix in [("a", a), ("b", b)]:
        add(f"{layer}.lora_{suffix}", matrix, gguf_shape=list(reversed(matrix.shape)))
    writer.write(adapter)
    base_fixture = overlay(folder / "zero", base, layer, tensor.shape, np.zeros_like(blocks), type_id)
    sources[1, :, 1] ^= 128
    golden = overlay(folder / "reference", base, layer, tensor.shape, sources[np.arange(rows) % 2], type_id)

    prompt = "4651,195615,590,149922,151314,173752,149922,152385,167894,590,149922,155164"
    run_and_compare(folder, base_fixture, golden, adapter, exe, target, prompt, chunk, gen)


def run_and_compare(folder, zero_fixture, golden_fixture, adapter, exe, label, prompt, chunk, gen, env_extra=None,
                    ctx=128):
    """Runs the spliced model, the zeroed model plus the adapter (or list of --lora specs) and the
    zeroed model alone; the adapter must reproduce the splice to within a tenth of the delta's own effect."""
    forced = folder / "force.txt"
    forced.write_text("4651,195615,590,149922")
    preset = Path(__file__).resolve().parents[1] / "docs/inkling2-mini/ik2-mini-gfx1100.json"
    lora_specs = adapter if isinstance(adapter, (list, tuple)) else [str(adapter)]
    lora_args = [item for spec in lora_specs for item in ("--lora", str(spec))]
    results = {}
    for case, weights, args in [("reference", golden_fixture, []),
                                ("native", zero_fixture, lora_args),
                                ("disabled", zero_fixture, [])]:
        logits = folder / (case + ".f32")
        prefill = folder / (case + "-prompt.f32")
        env = {**os.environ, **json.loads(preset.read_text())["env"], **(env_extra or {}), "IK2_FORCE": str(forced),
               "IK2_LOGITS_OUT": str(logits), "IK2_PREFILL_LOGITS_OUT": str(prefill),
               "XDG_CACHE_HOME": str(folder / "cache")}
        with (folder / (case + ".log")).open("w") as log:
            proc = subprocess.run([exe, "--model", weights, *args, "--tokens", prompt, "--gen", str(gen),
                                   "--ctx", str(ctx), "--chunk", str(chunk)], env=env, stdout=log, stderr=log)
        if proc.returncode:
            raise RuntimeError((folder / (case + ".log")).read_text()[-2500:])
        positions = len(prompt.split(","))
        prompt_logits = np.fromfile(prefill, "<f4").reshape(positions, -1)
        # gen - 1 decode rows: the last generated token has no forward of its own
        rows = max(gen - 1, 0)
        decode_logits = np.fromfile(logits, "<f4").reshape(rows, prompt_logits.shape[1])
        results[case] = np.concatenate((prompt_logits, decode_logits)).astype("f8")
    gold = results["reference"]

    def rms(other):
        return np.sqrt(np.mean((other - gold) ** 2, axis=1))

    error, control = rms(results["native"]), rms(results["disabled"])
    top1 = gold.argmax(1) == results["native"].argmax(1)
    print(json.dumps(dict(target=label, chunk=chunk, gen=gen, native_rms=error.tolist(),
                          disabled_rms=control.tolist(), top1_agreement=top1.tolist())), flush=True)
    if not top1.all() or not np.all(np.isfinite(error) & (error < 0.1 * control) & (error < 0.1)):
        raise ValueError(f"adapter failed equivalence to the independent Q8 projection ({label}, chunk {chunk})")


# IQ4_NL's 16 entry codebook (llama.cpp's kvalues_iq4nl, the engine's d_iq4nl) and the GGML types this
# fixture splices: the type id the overlay header carries and the bytes a 32-value block takes.  The
# trained model's 20 routed-expert layers are IQ4_NL, which the Q8_0-only fixtures never reached.
IQ4NL_VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype="f4")
BLOCKS = {"Q8_0": (8, 34), "IQ4_NL": (20, 18)}


def block_values(blocks, type_name):
    """The 32 values of every block of `blocks` [rows][blocks][bytes], as the engine decodes them: one FP16
    scale a block and, past it, 32 signed bytes (Q8_0) or 32 nibbles through the IQ4_NL table."""
    scale = blocks[:, :, :2].copy().view("<f2").astype("f4")   # (rows, blocks, 1)
    payload = blocks[:, :, 2:]
    if type_name == "Q8_0":
        return (scale * payload.view("i1")).reshape(*blocks.shape[:2], -1)
    # IQ4_NL: values 0..15 are the low nibbles of the 16 bytes, 16..31 the high ones
    return (scale * np.concatenate([IQ4NL_VALUES[payload & 0x0F], IQ4NL_VALUES[payload >> 4]],
                                   axis=-1)).reshape(*blocks.shape[:2], -1)


def expert_fixture(base, folder, group, dtype="f32", layer=None):
    """The same protocol on a fused routed-expert group: every expert's two source rows are copied
    into a zeroed ffn_gate_up_exps / ffn_down_exps, and a rank-2 adapter whose A is exactly those two
    rows (scale alpha/rank * 0.5 = 1) must add them back - a per-expert stride error, a swapped
    gate/up half or a delta applied after the activation all miss by far more than the gate below.
    `layer` picks the physical layer (None: the last one, whose logits no later layer can amplify);
    the routed experts of the trained model are IQ4_NL up to layer 19 and Q8_0 in 20..23, so the
    IQ4_NL layers (blk.0, the looped blk.6) are spliced too."""
    model = GGUFFile(base)
    last = model.metadata["inkling2_loop.block_count"] - 1
    layer = last if layer is None else layer
    name = f"blk.{layer}.ffn_{group}.weight"
    tensor = next(t for t in model.tensors if t.name == name)
    width, rows, experts = tensor.shape   # GGUF order: [in, out, experts]
    folder.mkdir(parents=True)
    type_name = tensor.type_name
    assert type_name in BLOCKS and width % 32 == 0, f"{name}: {type_name} is not a fixture type"
    type_id, block_bytes = BLOCKS[type_name]
    blocks = np.memmap(base, "u1", "r", model.data_start + tensor.offset,
                       (experts, rows, width // 32, block_bytes))
    e = np.arange(experts)
    src = np.stack([10 + 3 * e, rows // 2 + 110 + 5 * e], axis=1)   # one row a rank, one either half
    assert src[-1, 1] < rows

    def values(k, row):
        return block_values(np.asarray(blocks[k, row])[None], type_name)[0].reshape(-1)

    a = np.stack([np.stack([values(int(k), int(src[k, j])) for j in range(2)]) for k in range(experts)])
    b = np.zeros((experts, rows, 2), dtype="f4")
    b[:, ::2, 0], b[:, 1::2, 1] = 0.5, 0.5
    adapter = folder / "rank-two.gguf"
    writer = GGUFWriter()
    writer.add("general.type", "adapter")
    writer.add("adapter.type", "lora")
    writer.add("general.architecture", model.metadata["general.architecture"])
    writer.add("adapter.lora.alpha", 4.0, "f32")
    add = writer.add_f16 if dtype == "f16" else writer.add_f32
    add(name + ".lora_a", a, gguf_shape=[width, 2, experts])
    add(name + ".lora_b", b, gguf_shape=[2, rows, experts])
    writer.write(adapter)
    base_fixture = overlay(folder / "zero", base, name, tensor.shape, np.zeros_like(blocks), type_id)
    golden = overlay(folder / "reference", base, name, tensor.shape,
                     blocks[e[:, None], src[:, np.arange(rows) % 2]], type_id)
    prompt = "4651,195615,590,149922,151314,173752,149922,152385,167894,590,149922,155164"
    return base_fixture, golden, adapter, prompt


def check_expert(base, exe, folder, group, chunk=1, gen=4, prompt_tokens=None, env_extra=None, dtype="f32",
                 layer=None):
    base_fixture, golden, adapter, prompt = expert_fixture(base, folder, group, dtype, layer)
    prompt = prompt_tokens or prompt
    label = group if layer is None else f"{group}@blk.{layer}"
    run_and_compare(folder, base_fixture, golden, adapter, exe, label, prompt, chunk, gen, env_extra,
                    ctx=1024 if len(prompt.split(",")) > 128 else 128)


def check_expert_layers(base, exe, directory, layers=(0, 6, None)):
    """The routed-expert groups of the base model's own type, through the paths a served prompt takes: a
    single token a chunk (the resident token path, decode T = 1), four tokens (a multi-slot window,
    T = 4) and 64 tokens (the grouped prefill, T > 1), at each listed layer (None: the last one).  On
    `Inkling-2-Mini-Cyber-IQ4_NL` blk.0 and the loop core's blk.6 are the IQ4_NL expert layers the
    Q8_0-only fixtures never reached; the last layer (blk.23 here) is the Q8_0 one.

    An early layer's logits then pass through every later visit and the preset's FP8 KV cache, which
    rounds K/V to e4m3: a 1e-7 rounding difference in the spliced row flips those steps and grows to
    ~0.5 RMS (the reason the fixture used the last layer).  These cases measure the delta, so they hold
    K/V in F16; only the last layer, whose logits no later layer can amplify, runs the preset as it is."""
    model = GGUFFile(base)
    last = model.metadata["inkling2_loop.block_count"] - 1
    for layer in layers:
        l = last if layer is None else layer
        kv = None if l == last else {"IK2_KV": "f16"}
        for group in ("gate_up_exps", "down_exps"):
            tensor = next(t for t in model.tensors if t.name == f"blk.{l}.ffn_{group}.weight")
            if tensor.type_name not in BLOCKS:
                print(json.dumps(dict(note=f"blk.{l} {group}: {tensor.type_name} is not a spliced fixture type")),
                      flush=True)
                continue
            root = Path(directory) / "type" / tensor.type_name.lower() / f"blk{l}" / group
            for chunk, gen, label in [(1, 4, "T=1"), (4, 1, "T=4"), (64, 1, "T=64")]:
                check_expert(base, exe, root / label.replace("=", ""), group, chunk=chunk, gen=gen, layer=l,
                             env_extra=kv)
            check_expert(base, exe, root / "f16", group, chunk=1, gen=4, dtype="f16", layer=l, env_extra=kv)


def generated_ids(folder, case, weights, args, exe, prompt, gen, env_extra):
    preset = Path(__file__).resolve().parents[1] / "docs/inkling2-mini/ik2-mini-gfx1100.json"
    env = {**os.environ, **json.loads(preset.read_text())["env"], **(env_extra or {}),
           "XDG_CACHE_HOME": str(folder / "cache")}
    log = folder / (case + ".log")
    with log.open("w") as fh:
        proc = subprocess.run([exe, "--model", weights, *args, "--tokens", prompt, "--gen", str(gen),
                               "--ctx", "1024", "--chunk", "1"], env=env, stdout=fh, stderr=fh)
    if proc.returncode:
        raise RuntimeError(log.read_text()[-2500:])
    text = log.read_text()
    line = next((l for l in text.splitlines() if l.startswith("generated:")), None)
    if line is None:
        raise RuntimeError("no 'generated:' line in " + case + ".log")
    return line.split()[1:], text


def check_expert_window(base, exe, folder, draft, group="gate_up_exps", dtype="f32", gen=24):
    """The T > 1 path (a decode window) with an expert adapter loaded.  The DFlash2 drafter makes every
    step verify a block of up to IK2_DRAFT_WIDTH tokens through fast_block_launches, which is the same
    entry a multi-slot server (`IK2_BATCH > 1`) drives; until the grouped kernels learned the delta that
    window silently ran an attention-only adapter.  Greedy ids must therefore be the spliced model's,
    and the log must say the window took the flat route that applies both expert groups."""
    base_fixture, golden, adapter, prompt = expert_fixture(base, folder, group, dtype)
    env_extra = {"IK2_DRAFT_WIDTH": "8"}
    ids, logs = {}, {}
    for case, weights, args in [("reference", golden, []),
                                ("native", base_fixture, ["--lora", str(adapter)]),
                                ("disabled", base_fixture, [])]:
        ids[case], logs[case] = generated_ids(folder, case, weights, [*args, "--draft", str(draft)], exe, prompt,
                                              gen, env_extra)
    flat = next((l for l in logs["native"].splitlines() if "block window" in l and "flat expert route" in l), None)
    print(json.dumps(dict(target=group + "-window", dtype=dtype, gen=gen, reference_tokens=len(ids["reference"]),
                          native_matches=ids["native"] == ids["reference"],
                          control_differs=ids["disabled"] != ids["reference"], window_line=flat)), flush=True)
    if ids["native"] != ids["reference"]:
        raise ValueError(f"expert adapter failed the T>1 window parity ({group})")
    if ids["disabled"] == ids["reference"]:
        raise ValueError(f"the T>1 window fixture has no effect ({group})")
    if flat is None:
        raise ValueError(f"the T>1 window did not take the delta route ({group})")


def check_adapter(base, adapter_path, exe, directory):
    model, adapter = GGUFFile(base), GGUFFile(adapter_path)
    weights = {t.name: t for t in model.tensors}
    factors = {t.name: t for t in adapter.tensors}
    preset = Path(__file__).resolve().parents[1] / "docs/inkling2-mini/ik2-mini-gfx1100.json"
    env = {**os.environ, **json.loads(preset.read_text())["env"]}
    with (directory / "engine.log").open("w") as log:
        proc = subprocess.run([exe, "--model", base, "--lora", adapter_path, "--tokens", "4651,195615,590,149922",
                               "--gen", "0", "--ctx", "128", "--chunk", "64", "--dump", directory],
                              env=env, stdout=log, stderr=log)
    if proc.returncode:
        raise RuntimeError((directory / "engine.log").read_text()[-2500:])
    meta = model.metadata
    start, end, passes = [meta["inkling2_loop.loop." + k] for k in ("start", "end", "count")]
    visits = [*range(start), *list(range(start, end)) * passes, *range(end, meta["inkling2_loop.block_count"])]
    errors, signal = [], []
    for visit, layer in enumerate(visits):
        name = f"blk.{layer}.attn_output.weight"
        if name + ".lora_a" not in factors:
            continue
        t = weights[name]
        width, rows = t.shape
        assert t.type_name == "Q8_0"
        # Sample output channels throughout the projection, for every prompt token and every layer visit.
        selected = np.unique(np.linspace(0, rows - 1, min(128, rows), dtype=int))
        blocks = np.memmap(base, "u1", "r", model.data_start + t.offset, (rows, width // 32, 34))[selected]
        w = (blocks[:, :, :2].copy().view("<f2").astype("f4") * blocks[:, :, 2:].view("i1")).reshape(-1, width)
        def read_factor(which):
            f = factors[name + which]
            dt = "<f2" if f.type_name == "F16" else "<f4"   # the trained adapters ship F16
            v = np.memmap(adapter_path, dt, "r", adapter.data_start + f.offset, tuple(reversed(f.shape)))
            return v.astype("f4")
        a, b = read_factor(".lora_a"), read_factor(".lora_b")[selected]
        alpha = adapter.metadata.get("adapter.lora.alpha", 0)
        scale = alpha / len(a) if alpha else 1.0
        x = np.fromfile(directory / f"blk.{visit}.lora.input.f32", "<f4").reshape(4, width)
        result = np.fromfile(directory / f"blk.{visit}.lora.output.f32", "<f4").reshape(4, rows)[:, selected]
        # The stock prefill projects FP16 activations with Q8 weights decoded to FP16.
        base_output = x.astype("f2").astype("f4") @ w.astype("f2").astype("f4").T
        delta = scale * ((x.astype("f8") @ a.T) @ b.T)
        expected = base_output + delta
        error = np.linalg.norm(result - expected)
        errors.append(error / max(np.linalg.norm(expected), 1e-12))
        signal.append(error / max(np.linalg.norm(delta), 1e-12))
    print(json.dumps(dict(checked_visits=len(errors), worst_relative_error=max(errors),
                          worst_error_relative_to_adapter=max(signal))), flush=True)
    if not (max(errors) < 0.005 and max(signal) < 0.1):
        raise ValueError("GPU projection disagrees with CPU base + scaled B(A(x))")


def check_stacked(base, exe, folder, target="output", chunk=1, gen=4, dtype="f32"):
    """Split a rank-2 attention projection fixture into two rank-1 adapters with distinct user scales
    (0.5 and -0.5) passed via two `--lora path:scale` arguments; their sum must reproduce the splice."""
    model = GGUFFile(base)
    last = model.metadata["inkling2_loop.block_count"] - 1
    layer = f"blk.{last}.attn_{target}.weight"
    folder.mkdir(parents=True)
    tensor = next(t for t in model.tensors if t.name == layer)
    width, rows = tensor.shape
    type_name = tensor.type_name
    assert type_name in BLOCKS and width % 32 == 0, f"{layer}: {type_name} is not a fixture type"
    type_id, block_bytes = BLOCKS[type_name]
    blocks = np.memmap(base, "u1", "r", model.data_start + tensor.offset, (rows, width // 32, block_bytes))
    sources = np.array(blocks[[10, 37]])
    a = block_values(sources, type_name).reshape(2, width)
    b0 = np.zeros((rows, 1), dtype="f4")
    b1 = np.zeros((rows, 1), dtype="f4")
    b0[::2, 0] = 1.0
    b1[1::2, 0] = 1.0
    adapters = []
    for idx, (a_row, b_col, user_scale) in enumerate([(a[0:1], b0, "0.5"), (a[1:2], b1, "-0.5")]):
        path = folder / f"rank-one-{idx}.gguf"
        writer = GGUFWriter()
        writer.add("general.type", "adapter")
        writer.add("adapter.type", "lora")
        writer.add("general.architecture", model.metadata["general.architecture"])
        writer.add("adapter.lora.alpha", 2.0, "f32")
        add = writer.add_f16 if dtype == "f16" else writer.add_f32
        add(f"{layer}.lora_a", a_row, gguf_shape=list(reversed(a_row.shape)))
        add(f"{layer}.lora_b", b_col, gguf_shape=list(reversed(b_col.shape)))
        writer.write(path)
        adapters.append(f"{path}:{user_scale}")
    base_fixture = overlay(folder / "zero", base, layer, tensor.shape, np.zeros_like(blocks), type_id)
    sources[1, :, 1] ^= 128
    golden = overlay(folder / "reference", base, layer, tensor.shape, sources[np.arange(rows) % 2], type_id)
    prompt = "4651,195615,590,149922,151314,173752,149922,152385,167894,590,149922,155164"
    run_and_compare(folder, base_fixture, golden, adapters, exe, f"stack-{target}", prompt, chunk, gen)


def check_expert_stacked(base, exe, folder, group="gate_up_exps", chunk=1, gen=4, dtype="f16"):
    """Split a rank-2 routed-expert fixture into two rank-1 adapters stacked via `--lora a:0.4 --lora b:0.6`
    (with alpha=1 on each part so their scaled sum reproduces the exact spliced expert matrix)."""
    base_fixture, golden, adapter, prompt = expert_fixture(base, folder, group, dtype)
    # Two scaled copies of the exact adapter summing to scale 1.0: 0.4 + 0.6 = 1.0.
    adapters = [f"{adapter}:0.4", f"{adapter}:0.6"]
    run_and_compare(folder, base_fixture, golden, adapters, exe, f"stack-{group}", prompt, chunk, gen)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", type=Path)
    p.add_argument("exe", type=Path)
    p.add_argument("--adapter", type=Path, help="check real adapter projections against CPU products")
    p.add_argument("--draft", type=Path,
                   help="DFlash2 drafter: adds the T > 1 decode-window fixture (an expert adapter through "
                        "the block path a multi-slot server uses)")
    p.add_argument("--experts-only", action="store_true",
                   help="only the routed-expert groups of the base's own type, at blk.0, the loop core's blk.6 "
                        "and the last layer (runs on an IQ4_NL model, whose attention weights these Q8_0 "
                        "attention fixtures do not splice)")
    p.add_argument("--stack-only", action="store_true",
                   help="only check stacking two --lora path:scale adapters (attention + routed experts)")
    opts = p.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        if opts.adapter:
            check_adapter(opts.base.resolve(), opts.adapter.resolve(), opts.exe.resolve(), Path(directory))
        elif opts.experts_only:
            check_expert_layers(opts.base.resolve(), opts.exe.resolve(), Path(directory))
        elif opts.stack_only:
            check_stacked(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "stack-attn", "output", chunk=1, gen=4)
            check_expert_stacked(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "stack-gu", "gate_up_exps",
                                 chunk=1, gen=4, dtype="f16")
            check_expert_stacked(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "stack-dn", "down_exps",
                                 chunk=64, gen=1, dtype="f16")
        else:
            # One exact fixture per attention target. Chunk 1 keeps both sides on the engine's F32
            # projection input, so B(A x) must reproduce the spliced rows exactly in the prompt and in
            # every decode step; chunk 64 then takes the same deltas through the multi-token prefill
            # (whose base product rounds the input to FP16, so it is gated as a whole-model match).
            for target in ["output", "q", "k", "v", "gate"]:
                check(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "exact" / target, target,
                      chunk=1, gen=4)
                check(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "prefill" / target, target,
                      chunk=64, gen=1)
            # The routed experts, one fixture a group: a single token a chunk (the resident token path),
            # 12 tokens (the grouped GEMMs), 320 tokens (past the resident prefill's fused SwiGLU), and
            # with the resident prefill off the per-expert FP16 GEMMs and the short prompt's groups.
            short = "4651,195615,590,149922,151314,173752,149922,152385,167894,590,149922,155164".split(",")
            long_prompt = ",".join(short[i % len(short)] for i in range(320))
            for group in ["gate_up_exps", "down_exps"]:
                root = Path(directory) / "expert"
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-token"), group,
                             chunk=1, gen=4)
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-grouped"), group,
                             chunk=64, gen=1)
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-long"), group,
                             chunk=320, gen=1, prompt_tokens=long_prompt)
                no_wmma = {"IK2_PREFILL_WMMA": "0", "IK2_BATCH_PREFILL": "0"}
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-rg"), group,
                             chunk=64, gen=1, env_extra=no_wmma)
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-moe"), group,
                             chunk=128, gen=1, prompt_tokens=",".join(short[i % len(short)] for i in range(100)),
                             env_extra=no_wmma)
                check_expert(opts.base.resolve(), opts.exe.resolve(), root / (group + "-batch"), group,
                             chunk=64, gen=1, prompt_tokens=",".join(short[i % len(short)] for i in range(64)),
                             env_extra={"IK2_PREFILL_WMMA": "0"})
            # An F16 adapter (the trained checkpoints' own type) through the token path and the two
            # expert groups: the same splice must come back with the delta's arrays at half precision.
            half = Path(directory) / "half"
            check(opts.base.resolve(), opts.exe.resolve(), half / "q", "q", chunk=1, gen=4, dtype="f16")
            check(opts.base.resolve(), opts.exe.resolve(), half / "output", "output", chunk=64, gen=1, dtype="f16")
            for group in ["gate_up_exps", "down_exps"]:
                check_expert(opts.base.resolve(), opts.exe.resolve(), half / group, group, chunk=1, gen=4,
                             dtype="f16")
                check_expert(opts.base.resolve(), opts.exe.resolve(), half / (group + "-grouped"), group,
                             chunk=64, gen=1, dtype="f16")
            # The T > 1 window (batched slot / draft verify) with an expert adapter loaded.
            if opts.draft:
                check_expert_window(opts.base.resolve(), opts.exe.resolve(), Path(directory) / "window",
                                    opts.draft.resolve())
            else:
                print(json.dumps(dict(note="no --draft: the T > 1 window fixture did not run")), flush=True)
