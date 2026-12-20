"""Split a profile_hip capture by request and engine chunk, excluding startup."""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from statistics import median


def decode_ms(row):
    return row["tg_ms"] + sum(float(s["done"][4]) for s in row.get("decode_replays", []))


def requests(directory):
    controls = [json.loads(line) for line in (directory / "control.jsonl").read_text().splitlines()]
    traced = [json.loads(line) for line in (directory / "trace.jsonl").read_text().splitlines()]
    cases = [t["case"] for t in traced]
    if cases not in (["context"], ["warm", "code", "long", "sparse"]):
        raise ValueError("Incomplete trace")
    for t in traced:
        refs = [row for row in controls if row["case"] == t["case"]]
        if len(refs) != (1 if t["case"] in ("warm", "context") else 3):
            raise ValueError("Incomplete controls")
        if t["case"] == "context" and (not refs[0].get("replay") or not t.get("prompt_sha256")):
            raise ValueError("Missing context digest or prefix replay")
        for r in [t, *refs]:
            if (any(r.get(key) != t.get(key) for key in ("prompt", "prompt_sha256", "context", "output"))
                    or not r["output"] or r["done"][5] == "cancel" or r["done"][5] != t["done"][5]):
                raise ValueError(f'Token mismatch for {t["case"]}')
            if int(r["done"][8]) or r["done"][9] != r["done"][10] or float(r["done"][11]):
                raise ValueError("Unexpected prefix reuse or expert uploads")
            replays = r.get("decode_replays", [])
            if (len(replays) != len(t.get("decode_replays", []))
                    or (replays and (t["case"] != "context" or len(t["output"]) < 2))):
                raise ValueError("Decode replay count mismatch")
            for replay in replays:
                done = replay["done"]
                if (replay["output"] != t["output"] or done[5] != t["done"][5]
                        or int(done[1]) != len(t["output"]) or int(done[2]) != t["prompt"]
                        or int(done[8]) != t["prompt"] or done[9] != done[10] or float(done[11])):
                    raise ValueError("Invalid decode replay")
        # Full-prefix restores issue no prefill kernels. Each run samples
        # the first output directly from the saved prompt logits.
        sizes = [min(512, t["prompt"]-i) for i in range(0, t["prompt"], 512)]
        yield t["case"], "prefill", sizes, median(r["pp_ms"] for r in refs), t["pp_ms"]
        steps = (len(t["output"])-1) * (1 + len(t.get("decode_replays", [])))
        yield t["case"], "decode", [1]*steps, median(map(decode_ms, refs)), decode_ms(t)


def group(name, rows):
    project = re.fullmatch(r"project(?:_iq_decode)?<(\d+),\s*(\d+)>", name)
    if name.startswith("project_expert<"):
        project = re.fullmatch(r"project_expert<(\d+),\s*\d+,\s*\d+>", name)
        rows *= 4  # Four adjacent output rows per wave.
    elif name.startswith("project_iq_wmma<"):
        project = re.fullmatch(r"project_iq_wmma<(\d+),\s*\d+>", name)
        rows *= 4  # Four waves per 16 rows.
    if not project:
        return name
    # Only routed weights use the four low-bit formats accepted by model.cpp.
    kind = {8: "Q8_0", 10: "Q2_K", 14: "Q6_K", 16: "IQ2_XXS",
            17: "IQ2_XS", 18: "IQ3_XXS"}[int(project[1])]
    if rows == 262144:
        return "head " + kind
    if kind in ("Q8_0", "Q6_K"):
        return "dense " + kind
    return "expert " + {4096: "up ", 768: "down "}[rows] + kind


def chunks(path, dispatches):
    events = []
    with path.open() as f:
        for r in csv.DictReader(f):
            match = re.search(r"nemo::([^()]+)", r["Kernel_Name"])
            if not match:
                continue
            dispatches[r["Correlation_Id"]] += 1
            grid = int(r["Grid_Size_X"])
            blocks = grid // int(r["Workgroup_Size_X"])
            rows = blocks * int(r["Workgroup_Size_Y"])
            kernel = match[1]
            if kernel == "project_q6_wmma<true>":
                rows = int(r["Grid_Size_Y"]) // int(r["Workgroup_Size_Y"]) * 16
                name = "dense Q6_K"
            elif kernel in ("project_q6_wmma", "project_q6_wmma<false>"):
                rows = blocks * 16  # Eight waves cooperate on the same 16 rows.
                name = "dense Q6_K"
            elif kernel == "project_q6_tile":
                rows *= 4  # Four adjacent output rows per wave.
                name = "dense Q6_K"
            elif kernel in ("project_q6_group", "project_q6_pair", "project_q6_pair<false>"):
                name = "dense Q6_K"
            elif kernel == "project_q6_pair<true>":
                rows -= 512  # Exclude the FP32 router rows from the Q6_K shape.
                name = "dense Q6_K + router logits"
            elif kernel == "project_router_down":
                rows -= int(r["Workgroup_Size_Y"])  # First block selects routes.
                name = "dense Q6_K + route selection"
            elif kernel == "project_q6_q8_group":
                name = "dense Q6_K + Q8_0"
            elif kernel.startswith("project_q6_residual<"):
                name = "dense Q6_K + residual"
            elif kernel == "combine_decode":
                name = "combine_quantize"
            elif kernel == "project_q6_greedy":
                name = "head Q6_K + argmax"
            elif kernel in ("combine<false>", "norm_heads<false>", "read_decode<false>", "convolution<false>"):
                name = kernel.split("<")[0]
            elif kernel == "convolution<true>":
                name = "convolution_l2"
            elif kernel in ("combine<true>", "norm_heads<true>", "read_decode<true>"):
                name = kernel.split("<")[0] + "_quantize"
            elif kernel.startswith("route_logits_tile<"):
                name = "route_logits"
            elif kernel.startswith("index_keys_cached<"):
                name = "index_keys"
            else:
                name = group(kernel, rows)
            extent = rows
            if name == "embed":
                extent = blocks
            elif name in ("quantize", "relu_quantize"):
                extent = grid
            elif name == "quantize_pair":
                extent = grid // 2  # Two distinct inputs of the same width.
            elif name == "norm_heads_quantize":
                extent = grid
            elif name == "combine_quantize":
                extent = 768  # The latent vector spans three 256-thread passes.
            elif name == "read_decode_quantize":
                extent = 3072  # Each mixed projection input has the model width.
            events.append((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), name, extent))
    chunk = []
    for event in sorted(events):
        if event[2] == "embed" and chunk:
            yield chunk
            chunk = []
        chunk.append(event)
    if chunk:
        yield chunk


def breakdown(times, counts, total):
    return [dict(name=k, count=counts[k], ms=ns/1e6, pct=round(100*ns/total, 3))
            for k, ns in times.most_common()]


def analyze(directory):
    path, = directory.rglob("*kernel_trace.csv")
    dispatches = Counter()
    batches = chunks(path, dispatches)
    for case, phase, sizes, control_ms, traced_ms in requests(directory):
        counts, times = Counter(), Counter()
        shapes, calls = Counter(), Counter()
        spans = []
        span_counts, span_times = Counter(), Counter()
        step_ns = []
        for i, size in enumerate(sizes):
            batch = next(batches, None)
            if not batch or batch[0][2:] != ("embed", size):
                raise ValueError(f"Missing or misaligned dispatches in {case} {phase} batch {i}")
            head = phase == "decode" or i == len(sizes)-1
            if (sum(name.startswith("head ") for _, _, name, _ in batch) != int(head)
                    or sum(name.startswith("expert ") for _, _, name, _ in batch) != 56):
                raise ValueError("Unexpected projection count")
            if phase == "decode" and case == "context":
                # The single-GPU decode stream runs in order. Exclude the
                # gaps between requests and between successive output tokens.
                step_ns.append(batch[-1][1] - batch[0][0])
            elements = 0
            for start, end, name, extent in batch:
                if name in ("quantize", "relu_quantize", "quantize_pair", "norm_heads_quantize",
                            "combine_quantize", "read_decode_quantize"):
                    elements = extent
                if name.startswith(("dense Q6_K", "head Q6_K")):
                    # Several projections may share the last quantized input.
                    n = 1 if name.startswith("head ") else size
                    if not elements or elements % n:
                        raise ValueError("Unexpected Q6_K input layout")
                    shape = f"{elements//n}x{extent}"
                    if name == "dense Q6_K + Q8_0":
                        shape += " (includes Q8_0)"
                    elif name.startswith("dense Q6_K + "):
                        shape += f" (with {name.split(' + ')[1]})"
                    shapes[shape] += end-start
                    calls[shape] += 1
                counts[name] += 1
                times[name] += end-start
                if case == "context" and phase == "prefill":
                    span_counts[name] += 1
                    span_times[name] += end-start
            # Compare the same number of full chunks as the causal prefix grows.
            if span_counts and ((i+1) % 32 == 0 or i == len(sizes)-1):
                subtotal = sum(span_times.values())
                spans.append(dict(through=sum(sizes[:i+1]), kernel_ms=subtotal/1e6,
                                  groups=breakdown(span_times, span_counts, subtotal)))
                span_counts.clear()
                span_times.clear()
        total = sum(times.values())
        timing = {}
        if step_ns:
            timing = dict(kernel_span_ms=sum(step_ns)/1e6,
                          median_step_span_ms=median(step_ns)/1e6,
                          launches_per_step=counts.total()/len(step_ns))
        yield dict(case=case, phase=phase, tokens=sum(sizes), control_ms=control_ms,
                   traced_ms=traced_ms, kernel_ms=total/1e6, launches=counts.total(),
                   groups=breakdown(times, counts, total),
                   q6_shapes=breakdown(shapes, calls, total), **timing, **({"spans": spans} if spans else {}))
    if next(batches, None):
        raise ValueError("Unaccounted dispatches")
    api, = directory.rglob("*hip_api_trace.csv")
    # Recording a graph only describes its nodes. At replay rocprofv3
    # attributes every dispatched node to the same hipGraphLaunch call.
    capturing = False
    with api.open() as f:
        for r in csv.DictReader(f):
            op = r["Function"]
            if op == "hipStreamBeginCapture":
                capturing = True
            elif op == "hipStreamEndCapture":
                capturing = False
            elif op == "hipLaunchKernel" and not capturing:
                if dispatches.pop(r["Correlation_Id"], 0) != 1:
                    raise ValueError("Expected one dispatch per direct HIP launch")
            elif op == "hipGraphLaunch":
                if not dispatches.pop(r["Correlation_Id"], 0):
                    raise ValueError("Missing HIP graph dispatches")
    if capturing or dispatches:
        raise ValueError("Incomplete capture or unmatched NemoChonk dispatches")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(json.dumps(list(analyze(parser.parse_args().directory)), indent=2))
