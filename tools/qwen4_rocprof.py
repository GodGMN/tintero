#!/usr/bin/env python3
"""Summarize a single Qwen4 IQ prompt and decode from rocprofv3 --kernel-trace -f csv."""

import argparse
import csv
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path


def split_trace(rows):
    events = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"])
                    for r in rows)
    first, decode = boundaries(events)
    return events[first:decode], events[decode:]


def boundaries(events):
    # The resident benchmark's CLI capture samples the prompt via top-20
    # and copies the result once. Graph capture is not a phase boundary.
    try:
        first = next(i for i, (_, _, k) in enumerate(events) if "embed_broadcast" in k)
        last = max(i for i, (_, _, k) in enumerate(events) if "moe_tile_gate_up_iq_q8_kernel" in k)
        # The intermediate Wave32 merge writes keys. Only the final
        # specialization produces the prompt result copied back to the CPU.
        sample = next(i for i in range(last, len(events))
                      if "gather_top20" in events[i][2] and "gather_top20_wave<false>" not in events[i][2])
    except (StopIteration, ValueError) as exc:
        raise ValueError("Expected IQ prefill followed by top-20 sampling") from exc
    if first >= last or sample + 2 >= len(events) or "copyBuffer" not in events[sample + 1][2]:
        raise ValueError("Expected a prompt result copy followed by decode")
    return first, sample + 2


def summarize(events):
    times = Counter()
    gaps = []
    end = events[0][0]
    for start, stop, kernel in events:
        # Count uncovered time only once when streams overlap.
        if start > end:
            gaps.append(start - end)
        end = max(end, stop)
        name = kernel.replace("(anonymous namespace)::", "").removeprefix("void ").removeprefix("qwen4::")
        name = name.split("<")[0].split("(")[0]
        times["Tensile" if name.startswith("Cijk_") else name] += stop - start
    return times, gaps


def flash_times(rows):
    """Group gfx1201 prompt scans by selection mode and allocated resources."""
    groups = defaultdict(list)
    for row in rows:
        match = re.search(r"\battn_flash_rdna4_kernel<(true|false)>", row["Kernel_Name"])
        if match:
            mode = "dense" if match[1] == "true" else "selected"
            resources = tuple(int(row[k]) for k in ("VGPR_Count", "LDS_Block_Size", "Scratch_Size"))
            groups[(mode,) + resources].append(int(row["End_Timestamp"]) - int(row["Start_Timestamp"]))
    return groups


def qsa_times(rows):
    """Named QSA kernels, pool dot GEMMs and internal gaps of complete top-k chains (ns)."""
    events = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"],
                     (r["Agent_Id"], r["Queue_Id"], r["Stream_Id"])) for r in rows)
    first, decode = boundaries([e[:3] for e in events])
    for phase in (events[first:decode], events[decode:]):
        previous = {}
        chains = {}
        gaps = []
        groups = defaultdict(list)
        for start, stop, kernel, stream in phase:
            name = kernel.replace("(anonymous namespace)::", "").removeprefix("void ").removeprefix("qwen4::")
            name = name.split("<")[0].split("(")[0]
            if name == "qsa_relu_sum_heads_kernel":
                prev = previous.get(stream)
                if not prev or prev[1] > start or not prev[2].startswith("Cijk_"):
                    raise ValueError("Unrecognized GEMM before QSA ReLU sum")
                groups["pool dot GEMM"].append(prev[1] - prev[0])
            if name.startswith("qsa_") or "_qsa_" in name:
                groups[name].append(stop - start)
            # Only count consecutive score -> pivot -> filter -> finalize calls.
            # Another stream may execute work in these intervals.
            chain = chains.pop(stream, None)
            if name.startswith("qsa_score_pools"):
                chains[stream] = (stop, [])
            elif chain and start >= chain[0]:
                end, delays = chain
                stages = ("qsa_topk_find_pivot_multi_kernel", "qsa_topk_filter_multi_kernel",
                          "qsa_topk_finalize_multi_kernel")
                if name == stages[len(delays)]:
                    delays.append(start - end)
                    if len(delays) == len(stages):
                        gaps.extend(delays)
                    else:
                        chains[stream] = (stop, delays)
            previous[stream] = start, stop, name
        yield groups, gaps


def decode_transitions(rows):
    """Keep the original dispatch positions even for excluded transitions."""
    fields = ("Kernel_Name", "Grid_Size_X", "Grid_Size_Y", "Grid_Size_Z",
              "Workgroup_Size_X", "Workgroup_Size_Y", "Workgroup_Size_Z")
    events = []
    for row in rows:
        signature = tuple(row[k] for k in fields)
        stream = (row["Agent_Id"], row["Queue_Id"], row["Stream_Id"])
        events.append((int(row["Start_Timestamp"]), int(row["End_Timestamp"]),
                       row["Kernel_Name"], signature, stream, row["Correlation_Id"]))
    events.sort(key=lambda e: e[:2])
    _, start = boundaries([e[:3] for e in events])
    pairs = []
    frontier = 0
    for a, b in zip(events[start:], events[start + 1:]):
        frontier = max(frontier, a[1])
        gap = b[0] - a[1]
        if a[4] != b[4] or a[1] < frontier or not 0 < gap < 10_000:
            pairs.append(None)
        else:
            pairs.append((a[3], b[3], a[5] == b[5], gap))
    return pairs


def compare_gaps(before, after):
    """Compare matched neighbours only, without shifting past a missing event."""
    if len(before) != len(after):
        raise ValueError("Decode dispatch counts differ")
    groups = defaultdict(list)
    for a, b in zip(before, after):
        if a and b and a[:3] == b[:3]:
            groups[a[2]].append(b[3] - a[3])
    return groups


def q6_head_times(rows):
    """Decode durations in ns for the 35B vocabulary, grouped by tokens and waves per block."""
    events = sorted((int(r["Start_Timestamp"]), int(r["End_Timestamp"]), r["Kernel_Name"],
                     int(r["Grid_Size_X"]), int(r["Workgroup_Size_Y"])) for r in rows)
    _, start = boundaries([e[:3] for e in events])
    groups = defaultdict(list)
    for begin, end, kernel, grid_x, waves in events[start:]:
        # rocprofv3 reports grid dimensions in work items. Each wave writes
        # one vocabulary row regardless of the number of input tokens.
        if grid_x * waves != 248320 * 32:
            continue
        if "gemv_quant_kernel<(qwen4::Quant)14, 2048>" in kernel:
            tokens = 1
        elif match := re.search(r"gemv_q6k_q8_1_multi_rows_kernel<(\d+), 2048>", kernel):
            tokens = int(match[1])
        else:
            continue
        groups[tokens, waves].append(end - begin)
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--compare-gaps", action="store_true",
                      help="Pair short decode gaps at matching positions in two traces (after minus before)")
    mode.add_argument("--flash", action="store_true",
                      help="Report dense and selected gfx1201 Flash Attention launches and resources")
    mode.add_argument("--qsa", action="store_true",
                      help="Time QSA kernels and pool dot GEMMs, excluding unnamed index projections")
    mode.add_argument("--q6-head", action="store_true",
                      help="Report fixed-width Q6_K vocabulary GEMV during 35B decode on gfx1201")
    args = parser.parse_args()
    if args.flash:
        for path in args.traces:
            with path.open(newline="") as stream:
                groups = flash_times(csv.DictReader(stream))
            if not groups:
                parser.error(f"{path} has no gfx1201 Flash Attention launches")
            print(f"{path}  {sum(map(sum, groups.values())) / 1e6:.3f} ms summed")
            for (mode, vgpr, lds, scratch), times in sorted(groups.items()):
                print(f"  {mode}  {len(times)} calls  {sum(times)/1e6:.3f} ms total  "
                      f"{statistics.median(times)/1e6:.4f} ms median  "
                      f"{vgpr} VGPR  {lds} B LDS  {scratch} B scratch")
        return
    if args.qsa:
        for path in args.traces:
            print(path)
            with path.open(newline="") as stream:
                for label, (groups, gaps) in zip(("prefill", "decode"), qsa_times(csv.DictReader(stream))):
                    total = sum(map(sum, groups.values()))
                    print(f"{label}  {total / 1e6:.3f} ms summed")
                    if gaps:
                        print(f"  score through finalize  {len(gaps)//3} chains  "
                              f"{sum(gaps)/1e6:.3f} ms same-stream gaps (excluded from sum)")
                    for name, times in sorted(groups.items(), key=lambda item: -sum(item[1])):
                        print(f"  {sum(times)/1e6:9.3f} ms  {len(times):5} calls  "
                              f"{statistics.mean(times)/1000:6.2f} us mean  {name}")
        return
    if args.q6_head:
        weight_bytes = 248320 * (2048 // 256) * 210
        for path in args.traces:
            with path.open(newline="") as stream:
                groups = q6_head_times(csv.DictReader(stream))
            if not groups:
                parser.error(f"{path} has no matching fixed-width Q6_K vocabulary GEMV")
            print(path)
            for (tokens, waves), times in sorted(groups.items()):
                avg = statistics.mean(times)
                print(f"  M={tokens}  {waves} waves/block  {len(times)} calls  "
                      f"{sum(times) / 1e6:.3f} ms total  {avg / 1000:.2f} us mean  "
                      f"{weight_bytes / avg:.2f} effective GB/s")
        return
    if args.compare_gaps:
        if len(args.traces) != 2:
            parser.error("--compare-gaps needs two traces")
        pairs = []
        for path in args.traces:
            with path.open(newline="") as stream:
                pairs.append(decode_transitions(csv.DictReader(stream)))
        groups = compare_gaps(*pairs)
        if not groups:
            parser.error("No matching short gaps")
        for same, deltas in groups.items():
            label = "same" if same else "different"
            print(f"{label} correlation ID  {len(deltas)} matched  "
                  f"median delta {statistics.median(deltas):+.1f} ns  sum {sum(deltas) / 1e6:+.3f} ms")
        print(f"excluded {len(pairs[0]) - sum(map(len, groups.values()))} transitions")
        return
    for path in args.traces:
        with path.open(newline="") as stream:
            phases = split_trace(csv.DictReader(stream))
        print(path)
        for label, events in zip(("prefill", "decode"), phases):
            times, gaps = summarize(events)
            median = statistics.median(gaps) if gaps else 0
            short = sum(g for g in gaps if g < 10_000)
            print(f"{label}  {len(events)} kernels  {sum(times.values()) / 1e6:.3f} ms summed  "
                  f"{sum(gaps) / 1e6:.3f} ms gaps  {short / 1e6:.3f} ms below 10 us  "
                  f"{median / 1000:.3f} us median positive gap")
            if label == "decode":
                finalize = times["qsa_topk_finalize_kernel"] + times["qsa_topk_finalize_multi_kernel"]
                print(f"  QSA finalization (single and multi)  {finalize / 1e6:.3f} ms")
            for name, duration in times.most_common(10):
                print(f"  {duration / 1e6:9.3f} ms  {name}")


if __name__ == "__main__":
    main()
