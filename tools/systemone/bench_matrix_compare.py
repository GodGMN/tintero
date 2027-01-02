#!/usr/bin/env python3
"""Render Markdown comparison tables from bench_matrix.py JSON results.

Produces, for every pair present in the inputs:
  * HIP vs SYCL per model (common cells);
  * Decider 2B vs d1-2B per backend/profile (common cells).

Every value in the output is read from the result JSON files; no benchmark
number is entered by hand.  Usage:
  python tools/systemone/bench_matrix_compare.py \
      --results results/sycl-decider.json results/sycl-d1.json \
                results/hip-decider.json results/hip-d1.json \
      --out-md results/matrix.md
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fnum(v: Any, digits: int = 2) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, float):
        if not (v == v) or v in (float("inf"), float("-inf")):
            return "—"
        return f"{v:.{digits}f}"
    return str(v)


def fmt_ratio(a: Any, b: Any) -> str:
    if not isinstance(a, (int, float)) or not isinstance(b, (int, float)) or a == 0:
        return "—"
    return f"{b / a:.2f}×"


def mean_sd(stats: dict | None) -> str:
    if not isinstance(stats, dict):
        return "—"
    mean = stats.get("mean")
    sd = stats.get("stdev")
    if mean is None:
        return "—"
    return f"{mean:.2f} ± {sd:.2f}"


def gib(v: Any) -> str:
    if not isinstance(v, (int, float)):
        return "—"
    return f"{v / (1024 ** 3):.2f}"


def mib(v: Any) -> str:
    if not isinstance(v, (int, float)):
        return "—"
    return f"{v / (1024 ** 2):.1f}"


def energy_primary(cell: dict, key: str) -> Any:
    e = cell.get("energy") or {}
    return e.get(key)


def idle_primary(cell: dict) -> Any:
    e = cell.get("energy") or {}
    return e.get("primary_idle_power_w")


MODEL_NAMES = {"decider-2b": "Decider 2B", "d1-2b": "d1-2B"}


def hardware_identity(result: dict) -> tuple:
    """Device identity from result metadata, falling back to the profile name."""
    host = result.get("host")
    host = host.strip().lower() if isinstance(host, str) and host.strip() else None
    device = result.get("device")
    if isinstance(device, dict):
        vendor = device.get("vendor")
        vendor = vendor.strip().lower() if isinstance(vendor, str) and vendor.strip() else None
        device_id = device.get("device_id")
        device_id = (device_id.strip().lower()
                     if isinstance(device_id, str) and device_id.strip() else None)
        pci = device.get("pci_address")
        if isinstance(pci, str) and pci.strip():
            return ("pci", host, pci.strip().lower(), vendor, device_id)
        if device_id is not None:
            return ("device_id", host, vendor, device_id)
    return ("profile", host, result.get("profile"))


def different_hardware(left: dict, right: dict) -> bool:
    return hardware_identity(left) != hardware_identity(right)


def hardware_label(result: dict) -> str:
    device = result.get("device")
    profile = result.get("profile")
    if isinstance(device, dict):
        pci = device.get("pci_address")
        if isinstance(pci, str) and pci.strip():
            return f"{profile} @ {pci.strip().lower()}"
        device_id = device.get("device_id")
        if isinstance(device_id, str) and device_id.strip():
            return f"{profile} ({device_id.strip().lower()})"
    return str(profile)


def snapshot_mode(result: dict) -> str | None:
    env = result.get("engine_env") or {}
    val = env.get("TINTERO_SCORE_NO_SNAPSHOT")
    if result.get("model") == "decider-2b" and result.get("backend") == "hip":
        if val == "0":
            return "snapshot-on (production)"
        if val == "1":
            return "snapshot-off/recompute"
    return None


def side_label(result: dict, base: str) -> str:
    mode = snapshot_mode(result)
    if base in ("HIP", "Decider") and mode:
        return f"{base} {mode}"
    return base


def memory_engine_bytes(cell: dict) -> Any:
    mem = cell.get("memory") or {}
    if isinstance(mem.get("engine_attributable_memory_bytes"), int):
        return mem["engine_attributable_memory_bytes"]
    # Older result cells: fall back to the stored per-process fdinfo peak
    # (GTT+VRAM), not the legacy card-wide sysfs peak.
    for key in ("fdinfo_max_sampled_between_requests", "fdinfo_peak"):
        fd = mem.get(key)
        if isinstance(fd, dict):
            total = 0
            found = False
            for finfo in fd.values():
                if not isinstance(finfo, dict):
                    continue
                vram = max([finfo[k] for k in ("drm-total-vram0", "drm-total-vram")
                            if isinstance(finfo.get(k), int)] or [0])
                gtt = finfo.get("drm-total-gtt")
                gtt = gtt if isinstance(gtt, int) else 0
                if vram or "drm-total-gtt" in finfo:
                    total += vram + gtt
                    found = True
            if found:
                return total
    if isinstance(mem.get("peak_device_memory_bytes"), int):
        return mem["peak_device_memory_bytes"]
    return None


def memory_rss_hwm_bytes(cell: dict) -> Any:
    mem = cell.get("memory") or {}
    for key in ("process_lifetime_hwm_bytes", "rss_hwm_peak_bytes"):
        if isinstance(mem.get(key), int):
            return mem[key]
    return None


def cell_shared_device(cell: dict) -> bool:
    return bool((cell.get("memory") or {}).get("shared_device_suspected"))


def cell_sort_key(cell: dict) -> tuple:
    return (cell.get("requested_state_tokens", 0), cell.get("question_count", 0),
            cell.get("question_mix", ""))


def conditions_table(results: list[dict], sources: list[tuple[Path, str]]) -> list[str]:
    lines = [
        "## Conditions",
        "",
        "Every result file carries the same schema; conditions are copied from each file.",
        "",
        "| model | backend | profile | device | engine | engine sha256 | repo commit / dirty | "
        "quant | max ctx | engine args | engine env | repeats / warm-up | idle s / hz | "
        "question mix | power cap W | energy method |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | ---: | --- | --- | --- | --- | --- | ---: | --- |",
    ]
    for r in results:
        repo = r.get("repo") or {}
        params = r.get("parameters") or {}
        energy = r.get("energy") or {}
        env = r.get("engine_env") or {}
        env_brief = ", ".join(f"{k}={v}" for k, v in sorted(env.items())
                              if k in ("ONEAPI_DEVICE_SELECTOR", "ROCR_VISIBLE_DEVICES",
                                       "TINTERO_SCORE_NO_SNAPSHOT", "TINTERO_QWEN4_MTP",
                                       "TINTERO_LFM3_MEMORY_REPORT")) or "—"
        args = " ".join(r.get("engine_args") or []) or "—"
        model_sha = (r.get("model_sha256") or "")[:12]
        tok_sha = (r.get("tokenizer_sha256") or "")[:12]
        engine = Path(r["engine"]).name if r.get("engine") else "—"
        if r.get("fixed_idle_baseline"):
            fb = r.get("fixed_idle_baseline") or {}
            idle_desc = (f"postprocessed fixed idle baseline {fb.get('power_w')} "
                         f"(stable={fb.get('stable')}, {fb.get('seconds')} s; source "
                         f"`{Path(str(fb.get('source_file'))).name}`) / "
                         f"{params.get('energy_hz')} Hz")
        elif params.get("idle_min_seconds") is not None:
            idle_desc = (f"stable per-run >= {params.get('idle_min_seconds')} s "
                         f"(bound {params.get('idle_max_seconds')} s; recheck every "
                         f"{params.get('idle_recheck_every_cells')} cells) / "
                         f"{params.get('energy_hz')} Hz")
        else:
            idle_desc = f"{params.get('idle_seconds')} s per cell / {params.get('energy_hz')} Hz"
        lines.append(
            f"| {r.get('model')} | {r.get('backend')} | {r.get('profile')} | "
            f"{r.get('device_label')} | `{engine}` | "
            f"`{r.get('engine_sha256')}` | `{repo.get('commit')}` / {repo.get('dirty')} | "
            f"{r.get('quantization')} (model `{model_sha}`, tok `{tok_sha}`) | "
            f"{r.get('max_context')} | `{args}` | `{env_brief}` | "
            f"{params.get('repeats')} / {params.get('warmup')} | "
            f"{idle_desc} | "
            f"`{params.get('question_mix')}` | {fnum(energy.get('power_cap_w'), 1)} | "
            f"`{energy.get('method')}` |"
        )
    lines += [
        "",
        "Clock/power-state fields are recorded per cell from sysfs without root "
        "(`clocks_before_cell` / `clocks_after_cell`); the initial snapshot is in each JSON.",
        "",
        "| source file | sha256 |",
        "| --- | --- |",
    ]
    for path, sha in sources:
        lines.append(f"| `{path}` | `{sha}` |")
    lines.append("")
    return lines


def pair_tables(left: dict, right: dict, left_label: str, right_label: str,
                mask_energy_profiles: set[str] | None = None) -> list[str]:
    mask_profiles = mask_energy_profiles or set()
    left_cells = left.get("cells") or {}
    right_cells = right.get("cells") or {}
    common = sorted(set(left_cells) & set(right_cells),
                    key=lambda cid: cell_sort_key(left_cells[cid]))
    diff_hw = different_hardware(left, right)
    if left.get("model") != right.get("model"):
        pair_title = (f"{MODEL_NAMES.get(left.get('model'), left.get('model'))} vs "
                      f"{MODEL_NAMES.get(right.get('model'), right.get('model'))}")
        if snapshot_mode(left) or snapshot_mode(right):
            pair_title += f" — {left_label} vs {right_label}"
    else:
        pair_title = (f"{MODEL_NAMES.get(left.get('model'), left.get('model'))} — "
                      f"{left_label} vs {right_label}")
    if diff_hw:
        heading = (f"## {pair_title} — DIFFERENT HARDWARE — NOT A BACKEND COMPARISON "
                   f"({left.get('profile')}: {left.get('device_label')} vs "
                   f"{right.get('profile')}: {right.get('device_label')})")
    else:
        heading = (f"## {pair_title} "
                   f"({left.get('profile')}: {left.get('device_label')})")
    if not common:
        return [heading, "", "No common cells between these two result files.", ""]
    lines = [heading, ""]
    if diff_hw:
        kind = ("This is **NOT a backend comparison**: the two runs are on different hardware/profiles "
                f"(`{left.get('profile')}` vs `{right.get('profile')}`; "
                f"{hardware_label(left)} vs {hardware_label(right)}).")
        lines += [f"> **WARNING: DIFFERENT HARDWARE.** {kind}", ""]
    lines += [
        f"Common cells: {len(common)}.  Ratio column is {right_label}/{left_label} "
        "(median latency).  `state tokens` below is prefix tokens actually sent; cells can "
        "be capped by the engine context limit.  Device memory is engine-attributable "
        "(per-process fdinfo max sampled between requests, or LFM3 memory report in-request "
        "peak); RSS VmHWM is the process lifetime HWM.",
        "",
        f"### Performance — {left_label} vs {right_label} "
        f"({MODEL_NAMES.get(left.get('model'), left.get('model'))} vs "
        f"{MODEL_NAMES.get(right.get('model'), right.get('model'))})",
        "",
        "| cell | questions | mix | state tokens L/R | "
        f"{left_label} median ms | {right_label} median ms | ratio | "
        f"{left_label} p95 ms | {right_label} p95 ms | "
        f"{left_label} mean ± stdev ms | {right_label} mean ± stdev ms | "
        f"{left_label} req/s | {right_label} req/s | "
        f"{left_label} dec/s | {right_label} dec/s | "
        f"{left_label} prefill med ms | {right_label} prefill med ms | "
        f"{left_label} set/row med ms | {right_label} set/row med ms |",
        "| --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cid in common:
        lc = left_cells[cid]
        rc = right_cells[cid]
        llat = lc.get("latency_ms") or {}
        rlat = rc.get("latency_ms") or {}
        leng = lc.get("engine_timings_ms") or {}
        reng = rc.get("engine_timings_ms") or {}
        cell_label = cid
        if cell_shared_device(lc) or cell_shared_device(rc):
            cell_label += " ⚠ shared-device"
        lines.append(
            f"| {cell_label} | {lc.get('question_count')} | `{lc.get('question_mix')}` | "
            f"{lc.get('state_tokens_used')} / {rc.get('state_tokens_used')} | "
            f"{fnum(llat.get('median'))} | {fnum(rlat.get('median'))} | "
            f"{fmt_ratio(llat.get('median'), rlat.get('median'))} | "
            f"{fnum(llat.get('p95'))} | {fnum(rlat.get('p95'))} | "
            f"{mean_sd(llat)} | {mean_sd(rlat)} | "
            f"{fnum(lc.get('requests_per_s'), 3)} | {fnum(rc.get('requests_per_s'), 3)} | "
            f"{fnum(lc.get('decisions_per_s'), 3)} | {fnum(rc.get('decisions_per_s'), 3)} | "
            f"{fnum((leng.get('prefill_ms') or {}).get('median'))} | "
            f"{fnum((reng.get('prefill_ms') or {}).get('median'))} | "
            f"{fnum((leng.get('set_or_rows_ms') or {}).get('median'))} | "
            f"{fnum((reng.get('set_or_rows_ms') or {}).get('median'))} |"
        )
    left_masked = left.get("profile") in mask_profiles
    right_masked = right.get("profile") in mask_profiles
    invalid = "n/a (sensor invalid)"

    def energy_str(cell: dict, key: str, masked: bool) -> str:
        return invalid if masked else fnum(energy_primary(cell, key), 3)

    def idle_str(cell: dict, masked: bool) -> str:
        return invalid if masked else fnum(idle_primary(cell), 2)

    def cap_frac_str(cell: dict, masked: bool) -> str:
        if masked:
            return invalid
        val = (cell.get("energy") or {}).get("primary_power_cap_fraction")
        if val is None:
            val = (cell.get("energy") or {}).get("power_cap_fraction")
        return fnum(val, 3)

    lines += [
        "",
        f"### Resources and energy — {left_label} vs {right_label} "
        f"({MODEL_NAMES.get(left.get('model'), left.get('model'))} vs "
        f"{MODEL_NAMES.get(right.get('model'), right.get('model'))})",
        "",
        "| cell | "
        f"{left_label} device mem GiB (max sampled) | {right_label} device mem GiB (max sampled) | "
        f"{left_label} RSS HWM MiB | {right_label} RSS HWM MiB | "
        f"{left_label} gross J/dec | {right_label} gross J/dec | "
        f"{left_label} net J/dec | {right_label} net J/dec | "
        f"{left_label} gross J/req | {right_label} gross J/req | "
        f"{left_label} net J/req | {right_label} net J/req | "
        f"{left_label} idle W | {right_label} idle W | "
        f"{left_label} cap frac | {right_label} cap frac | "
        f"{left_label} sensor | {right_label} sensor |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for cid in common:
        lc = left_cells[cid]
        rc = right_cells[cid]
        cell_label = cid
        if cell_shared_device(lc) or cell_shared_device(rc):
            cell_label += " ⚠ shared-device"
        lines.append(
            f"| {cell_label} | "
            f"{gib(memory_engine_bytes(lc))} | "
            f"{gib(memory_engine_bytes(rc))} | "
            f"{mib(memory_rss_hwm_bytes(lc))} | "
            f"{mib(memory_rss_hwm_bytes(rc))} | "
            f"{energy_str(lc, 'primary_gross_joules_per_decision', left_masked)} | "
            f"{energy_str(rc, 'primary_gross_joules_per_decision', right_masked)} | "
            f"{energy_str(lc, 'primary_net_joules_per_decision', left_masked)} | "
            f"{energy_str(rc, 'primary_net_joules_per_decision', right_masked)} | "
            f"{energy_str(lc, 'primary_gross_joules_per_request', left_masked)} | "
            f"{energy_str(rc, 'primary_gross_joules_per_request', right_masked)} | "
            f"{energy_str(lc, 'primary_net_joules_per_request', left_masked)} | "
            f"{energy_str(rc, 'primary_net_joules_per_request', right_masked)} | "
            f"{idle_str(lc, left_masked)} | {idle_str(rc, right_masked)} | "
            f"{cap_frac_str(lc, left_masked)} | {cap_frac_str(rc, right_masked)} | "
            f"{invalid if left_masked else '`' + str((lc.get('energy') or {}).get('primary_label')) + '`'} | "
            f"{invalid if right_masked else '`' + str((rc.get('energy') or {}).get('primary_label')) + '`'} |"
        )
    lines.append("")
    return lines


def compare_hip_vs_sycl(results: list[dict], mask_energy_profiles: set[str] | None = None) -> list[str]:
    out: list[str] = ["## HIP vs SYCL per model", ""]
    by_model: dict[str, dict[str, list[dict]]] = {}
    for r in results:
        by_model.setdefault(r.get("model"), {}).setdefault(r.get("backend"), []).append(r)
    found = False
    for model in sorted(by_model):
        hips = by_model[model].get("hip") or []
        sycls = by_model[model].get("sycl") or []
        for hip in hips:
            for sycl in sycls:
                found = True
                out.extend(pair_tables(hip, sycl, side_label(hip, "HIP"),
                                       side_label(sycl, "SYCL"), mask_energy_profiles))
    if not found:
        out += ["No HIP/SYCL pair for the same model in the inputs.", ""]
    return out


def compare_decider_vs_d1(results: list[dict], mask_energy_profiles: set[str] | None = None) -> list[str]:
    out: list[str] = ["## Decider 2B vs d1-2B per backend", ""]
    by_backend_profile_model: dict[tuple[str, str], dict[str, list[dict]]] = {}
    for r in results:
        key = (r.get("backend"), r.get("profile"))
        by_backend_profile_model.setdefault(key, {}).setdefault(r.get("model"), []).append(r)
    found = False
    for (backend, profile) in sorted(by_backend_profile_model):
        deciders = by_backend_profile_model[(backend, profile)].get("decider-2b") or []
        d1s = by_backend_profile_model[(backend, profile)].get("d1-2b") or []
        for decider in deciders:
            for d1 in d1s:
                found = True
                out.extend(pair_tables(decider, d1, side_label(decider, "Decider"),
                                       "d1", mask_energy_profiles))
    if not found:
        out += ["No Decider/d1 pair on the same backend/profile in the inputs.", ""]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", nargs="+", required=True, type=Path)
    ap.add_argument("--out-md", type=Path, default=None)
    ap.add_argument("--mask-energy-profiles", default="",
                    help="comma-separated profiles whose energy sensor is invalid; "
                         "their J/idle/cap-fraction columns are shown as 'n/a (sensor invalid)'")
    args = ap.parse_args()
    mask_profiles = {x.strip() for x in args.mask_energy_profiles.split(",") if x.strip()}
    results = []
    sources = []
    for path in args.results:
        path = path.resolve()
        results.append(json.loads(path.read_text()))
        sources.append((path, sha256_file(path)))
    lines: list[str] = ["# System One benchmark matrix comparison", ""]
    lines += conditions_table(results, sources)
    lines += compare_hip_vs_sycl(results, mask_profiles)
    lines += compare_decider_vs_d1(results, mask_profiles)
    text = "\n".join(lines).rstrip() + "\n"
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(text, encoding="utf-8")
        print(f"wrote {args.out_md}")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
