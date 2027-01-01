# Tintero Doctor

`tintero doctor` generates a reproducible, anonymized performance report locally (`*.json` and `*.md`) so you can diagnose slow prefill, PCIe bottlenecks, VRAM/RAM pressure, expert-cache behavior, or speculative-decoding acceptance without granting access to your machine.

It is packaged with the Windows CUDA ZIP, Linux CUDA/HIP tarballs and containers, and macOS Metal archives.

## Quick start (Windows CUDA PowerShell)

Run these commands from your extracted Tintero folder after creating `.venv` (see [Windows CUDA quick start](qwen4/README.md#run-a-cuda-release)).

### 1. Test an already-running server

If Tintero is already serving Qwen4 (for example on `http://127.0.0.1:19257` with `--max-context 262144`):

```powershell
.\START-TINTERO.bat doctor `
  --url http://127.0.0.1:19257 `
  --model "C:\Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  --depths 1k,8k,32k,64k,128k,256k `
  --gen 128 `
  --out tintero-doctor-qwen4
```

This writes two local files in the current directory:

- `tintero-doctor-qwen4.md` — Markdown summary ready to paste into a [Speed report](https://github.com/GodGMN/tintero/issues/new?template=speed_report.yml).
- `tintero-doctor-qwen4.json` — full anonymized JSON report with per-phase telemetry.

Passing `--model` is optional when attaching to `--url`, but recommended: it lets `doctor` inspect the GGUF header (quant mix, shards, trained context, MTP/PLE tensors) and size prompts with the exact embedded tokenizer instead of character calibration. If your server writes an engine log, you can also pass `--log path\to\engine.log` to parse aggregate expert-cache and host-store counters without exporting any raw log lines.

For a faster first pass (up to 32K context):

```powershell
.\START-TINTERO.bat doctor --url http://127.0.0.1:19257 --quick --out tintero-doctor-quick
```

### 2. Launch a temporary local server from a preset

If no server is running, pass `--config` (and optionally `--model` and `--max-context`). `tintero doctor` starts a temporary `127.0.0.1` server, runs the benchmark, shuts it down cleanly to collect the engine's expert-cache and speculative-decoding summary counters, and removes its temporary log:

```powershell
.\START-TINTERO.bat doctor `
  --config docs\qwen4\native-iq3-xxs.json `
  --model "C:\Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  --max-context 262144 `
  --depths 1k,8k,32k,64k,128k,256k `
  --out tintero-doctor-qwen4
```

### 3. Hardware, driver, build and GGUF probe only (no inference)

```powershell
.\START-TINTERO.bat doctor --no-bench `
  --config docs\qwen4\native-iq3-xxs.json `
  --model "C:\Models\Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf" `
  --out tintero-doctor-env
```

On AMD HIP builds, `--no-bench` also runs `tintero --wmma-probe` without loading model weights and records the result under `build.wmma_probe`.

### Optional local RAM limits

Run this in the same execution environment as the intended worker. A terminal,
a service and a container on one host can have different memory limits.

```sh
python3 tintero.py doctor --no-bench --memory-limits --out local-ram
```

Only this opt-in local probe adds `hardware.memory.cgroup_v2` to the JSON report
and a line to the Markdown report. It reads the **doctor process** limits. It
requires `--no-bench` and rejects `--url`. The option never changes the memory
plan, starts a worker or loads weights. The usual hardware probes still run.

On Linux, doctor maps its [cgroup v2 membership](https://man7.org/linux/man-pages/man7/cgroup_namespaces.7.html)
to a [visible mount](https://man7.org/linux/man-pages/man5/proc_pid_mountinfo.5.html).
For each visible group up to the mount, it subtracts that group's `memory.current`
from its finite `memory.max`, flooring the result at zero. This includes sibling
usage at a shared parent. `max_headroom_bytes` is the smallest such difference.
`available_bytes` bounds it by the same unrounded `host_available_bytes` sample
used by the RAM probe. `high_headroom_bytes` tracks the distance to
[`memory.high`](https://docs.kernel.org/admin-guide/cgroup-v2.html#memory-interface-files)
separately because this threshold signals pressure.

| `status` | Interpretation |
|---|---|
| `limited` | At least one visible hard limit was measured. |
| `no_visible_limit` | The visible hierarchy had no finite hard limit. The estimate uses host availability. |
| `partial` | A subtree mount, hidden parents or incomplete counters can overstate headroom. The estimate requires a measured hard limit. |
| `unavailable` | No usable v2 hierarchy or counters, including v1-only hosts. |
| `unsupported` | Non-Linux platform. |

Zero means observed exhaustion of that margin. `null` means no applicable reading.
The estimate requires a host sample. Names, paths and raw errors stay out of the
report. Concurrent allocations, reclaim and invisible ancestors can change the
outcome of a real allocation. Never use this snapshot as an admission guarantee.

### Replay a memory estimate offline

The optional `serve.memory.replay` module reads saved files. It does not probe
the machine, change a preset, start a worker or reserve memory. Run this
example from the source checkout. The sample offers use **invented costs**
for one operation, with a hypothetical observation age of zero.

```sh
python3 tintero.py doctor --no-bench --memory-limits --out local-ram
python3 -m serve.memory.replay from-doctor local-ram.json docs/memory-offers.json > receipt.json
python3 -m serve.memory.replay check receipt.json
python3 -m serve.memory.replay check receipt.json --limit-mib ram 4
```

The first command performs the usual local probes. The remaining commands
work offline. The adapter accepts only local `probe_only` reports. It imports
`ram` from the hard margin and host availability when the reading is complete.
It ignores `memory.high` for capacity. A partial reading, missing host sample
or unavailable hierarchy leaves the pool unknown. Rounded GPU samples cannot
establish independent physical budgets. In particular, adding shared GPU
memory to RAM can count the same bytes twice.

Use one JSON object per file (UTF-8, up to 4 MiB). Each offer declares its
whole worker footprint (`steady`) and additional peak (`staging`) in bytes per
pool. `original` must come first. The comparison assumes the worker exits
before rollback and takes the larger of the two peaks **in each pool**.
Unknown or insufficient pools, blocked profiles or facts aged one second or
more make an offer ineligible. `age_ns` is the recorded age **at decision
time**, supplied by the caller. Replaying a receipt never refreshes that age.

`expected_us` and `error_us` describe the same operation across all offers.
An optional positive `latency_us` bounds the chosen offer's upper estimate.
Alternatives require an explicitly evaluated quality policy and an optimistic
original time **greater than 1.05 times** their pessimistic time. These inputs
are assumptions to inspect, not independent evidence of quality or speed.
Ties in upper cost use `counters.transfer_bytes`, then the offer name.

With at least 8 MiB available the example selects `example`. A simulated
4 MiB ceiling leaves only `original`. Below 4 MiB or with unknown RAM the
receipt says `admitted: false` and grants no reservation. `check` recomputes
the decision first, then optionally tightens existing budgets. It cannot
create a missing pool or raise its limit. A mismatch fails the command.
This tests internal consistency only. Use trusted inputs and neutral labels
when sharing receipts, since they include the supplied offers.

### Estimate a reference KV payload

Use a saved local report and specify the geometry explicitly. For example,
to estimate four independent 16K sessions and one 6,144-token restore per
session, run

```sh
python3 -m serve.memory.replay footprint local-ram.json --model inkling-2-mini \
    --kv fp8 --chunk 1024 --context 16384 --restore 6144 --sessions 4
```

This example gives 1,744,830,464 bytes of KV and 753,532,928 bytes of restore
payload across the four sessions. Each Mini window reserves room for a
prefill chunk. The snapshot contains the live rows and convolution state.
If the local ring covers the entire configured context, a restore includes
all local rows up to that point.

| Reference shape | KV options | Extra input |
| --- | --- | --- |
| Inkling-2-Mini (`inkling-2-mini`) | `f16`, `fp8-global`, `fp8`, `fp4-global`, `fp4` | `--chunk 1024` or `--chunk 4096` |
| Qwen4 35B A3B (`qwen4-35b`) | `f16`, `q8`, `k8v4`, `q4`, `q8-recent` | `q8-recent` assumes tensor cores and 16/2 heads of width 256 |
| Muse Glimmer 1.5 (`muse-glimmer-1.5`) | `f16`, `q8` | Q8 assumes tiled flash and at least 16,384 positions per session |

Use multiples of 128 from 4,096 through 1,048,576 positions. An interior
restore must also align to the specified Mini chunk or the reference
1,024-token Qwen4 chunk. The default uses the full context for sizing.
The worker still determines checkpoint eligibility.

The figures assume HIP on gfx1201 without a draft, including a 128-row
Glimmer prefill chunk. The saved report supplies RAM headroom only. The
command does not check hardware support. It omits weights, graph and scratch buffers,
allocator overhead, disk headers and reuse between sessions. A shortfall of
zero only covers the estimated restore payload in the available RAM sample.
A missing complete RAM sample produces `null`. Rounded GPU readings cannot
establish device capacity. No model is loaded and no policy changes.

### Compare two Mini FP8 workloads offline

The Python functions in [mini.py](../serve/memory/mini.py) return offers
for the offline policy. They assume a dedicated gfx1201 GPU, linear FP8 KV
and no draft. They neither grant access to prefixes nor start workers.

| Forecast | Sessions | Prompt / output per session | Context / chunk | Original / candidate time margin |
|---|---:|---|---|---|
| `editing` | 1 | 15,360–16,384 / 8–64 | 32,768 / 4,096 | 3% / 6% |
| `readers` | 4 | 8,192–9,216 / 32–128 | 10,240 / 1,024 | 5% / 10% |

These are rounded engineering estimates from a single host. For prompt
length N, output length O and p = `reuse_percent` / 100, the editor budgets
`(1 + p) × (283 N + 4500 O)` microseconds for one history and a possible
edit. Each additional interior capture costs 52 ms plus transfer time.
The eight snapshot slots already exist on both paths.

Four readers start at `4 × 340 N + 26000 O` microseconds. The alternatives
add 350 ms for publication and lookups. The reuse forecast scales the
avoided prefill. Transfers budget every reachable grant and three hits.
Supply up to 128 approved cut lengths in multiples of 1,024 through 9,216.
Set `share_pages=True` only to model permitted, live 2,048-token pages.
Use `False` to price full host copies when the producer may have left.
A private half-page is priced at host bandwidth and counted separately as
device copy-on-write.

Supply bandwidth in bytes per microsecond and the host cache budget in MiB.
Both forecasts keep private KV capacity and add 2 GiB of staging per pool.
Fixed RAM/GPU allowances before KV, cache and staging are 1,280/19,600 MiB
for editing and 1,024/18,336 MiB for readers. Validate these assumptions
locally. The time margins are heuristic and exclude worker launch and
cold filesystem costs.

### Optional Mini link calibration

Calibration is a separate operator action on an idle, dedicated Linux x86-64
host. Use a single visible R9700 (gfx1201), the supported Mini IQ4_NL file,
a trusted Tintero executable, and a standard ROCm installation. The existing
`doctor --no-bench --memory-limits` and offline replay commands never run
this probe. The calibrator reuses the RAM probe and AMD telemetry. It reads
the exact PCI function, negotiated links and power cap locally. Generic or
rounded GPU readings cannot supply these facts.

Set the shell variables `engine` and `model` to the local executable and
[reference Mini GGUF](RDNA4.md) used by `tools/gpu_smoke.sh`. Export
`ROCR_VISIBLE_DEVICES` with the single physical GPU's ROCr UUID. Remove
other visibility and library overrides first. Build the probe from trusted
source only. The command runs this program with your privileges.

```sh
work=$(mktemp -d)
hipcc -std=c++17 -O2 --offload-arch=gfx1201 -x hip tools/memory_link.cpp -o "$work/memory_link"
python3 -m serve.memory.calibration --engine "$engine" --model "$model" \
    --probe "$work/memory_link" --output "$work/calibration.json"
```

The command hashes the model, executable and probe before starting a
bounded transfer test. The probe allocates two 64 MiB pinned host buffers
and one 64 MiB device buffer. It checks every timed round trip byte for
byte. Extra transfers outside the timer keep the link active during the
bridge walk. The estimate uses the median of twelve samples per direction
and tolerates one sample above 1.5 times that median. Two slow samples,
a missing link or a width or speed above its advertised maximum invalidate
the measurement. The runtime must match `/opt/rocm/lib/libamdhip64.so`.
Neither the model nor a serving process is launched.

Use a new absolute output path in a private directory. The JSON file
contains deployment metadata and is created with mode `0600`. The file is
for the same trusted, immutable installation and boot, for less than 24
hours. A changed route, power cap, model, runtime or executable requires
a fresh measurement. The Python reader compares file identities, sizes and
timestamps on reuse to avoid rehashing the model. The record is unsigned.
Keep it under operator control.

To check a saved record and inspect the measured rates without repeating
the probe, keep the same environment and run this from the source tree.

```sh
python3 - "$engine" "$model" "$work/calibration.json" <<'PY'
import os, sys
from pathlib import Path
from serve.memory import calibration as c

engine, model, path = map(Path, sys.argv[1:])
record = c.load_record(path)
sample = c.inventory()
link = c.validate(record, sample, os.environ, engine, model).link
print("H2D and D2H in bytes per microsecond", link.h2d, link.d2h)
PY
```

Pass `link` to `serve.memory.mini.editing` or `readers` in place of
manually supplied rates for an offline comparison. The normal replay
format stays unchanged. The server never loads this record. Transfer
rates alone cannot predict model speed or authorize allocation. Remove
the record and probe to discard the calibration.

### Check a proposed Mini launch offline

The [profile helper](../serve/memory/profile.py) combines the two Mini
workloads above with a saved link calibration and a fresh capacity sample.
The default server and `doctor` do not call it. The optional
[experimental memory planning](ADAPTIVE-MEMORY.md) supplies a verified worker binding.
Offline forecasts and `shadow` cannot reserve memory, share a prefix or
change the launch. Only explicit `apply` can act on an eligible forecast
after checking the worker's permissions and capacity.

Use it only for a dedicated Linux HIP worker on the reference Ryzen 9
9900X and gfx1201 card at 250 W. The caller must authenticate the operator
and supply the worker's pre-established scope separately. A configured
label, a file path or a matching token count grants no access.

```python
from serve.memory.policy import trace
from serve.memory.profile import Profile

profile = Profile.load(declaration, authenticated=authorized, worker_scope=bound_scope)
request = profile.prepare((exe, args, cwd, log, child_env))
forecast = trace(request)
```

- `declaration` describes `backend="hip"`, `model_name="inkling-2-mini"`,
  greedy sampling (`temperature=0`, `top_p=1`) and a nonempty
  `TINTERO_PREFIX_SCOPE` in `env` or the inherited environment. Use the
  declared token counts for the forecast. The helper does not examine
  individual requests or predict when generation will stop.
- Its `memory_policy` dictionary requires the absolute `calibration` path
  and a `workload` dictionary with the fields of [Workload](../serve/memory/mini.py).
  Optional fields are `quality` (`original` by default, or `evaluated`),
  `latency_ms` (zero disables the limit), `limit_mib` (lower observed
  `ram` or `gpu` capacity) and a private four-reader `catalog` path.
- The proposed command uses an explicit executable path and only
  `--model FILE --max-context TOTAL --chunk ROWS`. Use 32768/4096 for
  one editor or 40960/1024 for four readers. The effective environment
  must include the [prefill preset](inkling2-mini/ik2-mini-gfx1201-prefill.json)
  settings **and** the helper's `CONTROLS`, matching `IK2_BATCH` and
  `IK2_CACHE_SLOTS`, an explicitly empty `IK2_WARM`, the device selection
  used for calibration and the bound 64-character lowercase hex scope.
  The preset alone is insufficient. Unsupported overrides refuse the
  forecast and remain untouched.

The optional catalog is an absolute, owner-only file of up to 8 MiB with
1–128 distinct lines of comma-separated decimal token IDs (0–200057,
no padding). Each line contains 1024–9216 IDs in multiples of 1024.
The helper rechecks its contents and permissions at each preparation.
Only lengths enter the cost model. Treat the declaration, calibration
and catalog as private. A replay trace includes pool names and counts.
Prepare a fresh forecast for each evaluation. An old trace is for replay
only. Run `python3 -m unittest serve.test_memory_profile` to exercise
both cases with synthetic data and no GPU.

## RDNA 4 WMMA startup probe

HIP builds of `tintero` and `tintero-glimmer` verify the Wave32 WMMA lane mapping on `gfx12*` GPUs before loading weights. The probe runs 6 single-1 basis products `A[r][k] * B[c][k]` on both `wmma_f32_16x16x16_f16_w32_gfx12` and `wmma_i32_16x16x16_iu8_w32_gfx12` and confirms each 1 lands at the expected `(lane, component)` slot. If a ROCm toolchain or target mismatch alters the layout, startup stops immediately with the expected and observed coordinates.

Run the probe standalone without a model:

```sh
./build/tintero --wmma-probe
./build/tintero-glimmer --wmma-probe
```

A passing RDNA 4 run prints a single structured line and exits 0:

```text
WMMA_PROBE status=pass backend=hip arch=gfx1201 f16=6/6 iu8=6/6 elapsed_ms=0.180
```

Non-RDNA 4 GPUs and CUDA builds report `status=skip` and exit 0. Set `TINTERO_SKIP_WMMA_PROBE=1` only if you need to bypass the automatic startup check during debugging; `--wmma-probe` always runs the check. When you pass `--log` to `tintero doctor`, the log parser also extracts the startup `RDNA 4 WMMA probe` line into `engine_diagnostics.wmma_probe`.

## Linux and Docker

From a repository checkout or extracted Linux tarball:

```sh
./tintero.sh doctor --url http://127.0.0.1:8085 --depths 1k,8k,32k,64k,128k --out tintero-doctor
```

From a release container or tarball entrypoint:

```sh
./entrypoint.sh doctor --url http://127.0.0.1:8085 --quick --out tintero-doctor
```

## Qwen4 remote experts on GPU 1

Use a [two-GPU CUDA preset](SETTINGS.md#qwen4-on-two-cuda-gpus-experimental) with `"gpu": [0, 1]`. Run Doctor in managed mode so the engine flushes its counters on shutdown. For a second diagnostic run, add `"TINTERO_QWEN4_GPU1_PROFILE": "1"` to the preset's `env` and change the output name. Keep profiling off for throughput comparisons.

```sh
./tintero.sh doctor --config cfg-2gpu.json --depths 1k,8k,16k --gen 128 --repeats 3 --out doctor-2gpu
```

The Markdown report and `engine_diagnostics.gpu1` in JSON include the selected copy path, tile size, remote layer IDs, resident expert counts and weight bytes. With an existing server, use `--log` to read its engine log. A live log may contain only startup information. After a clean shutdown, `./tintero.sh doctor --no-bench --log engine.log --out gpu1` reads the totals.

- Prefill and decode each report tiles, expert-layer rows and logical payload bytes. One token visiting four remote layers counts as four rows. Payload includes activations, routing IDs, routing weights and results. Each payload counts once even when staged through host memory. The copy API alone cannot establish the physical PCIe path.
- With profiling enabled, input and output times include both legs of a staged copy. Compute covers routed kernels on GPU 1. Wait measures time on the primary GPU 0 stream waiting for results and reusable input slots. Each CUDA event pair uses one device and one stream. The engine reuses bounded event queues and may wait for old measurements when they fill.
- These intervals overlap. Adding them would overstate elapsed time. Totals cover the whole engine lifetime including warmup and reuse requests. Missing timings appear as `N/A`.

## What `tintero doctor` measures

1. **Hardware, drivers, PCIe, RAM/VRAM**: OS, CPU cores/threads, RAM and swap/Windows pagefile commit, GPU name, GPU architecture / compute capability (NVIDIA, via crash-isolated NVML with `nvidia-smi` fallback), NVIDIA driver and CUDA driver version (via crash-isolated NVML, with `nvidia-smi` fallback; amdgpu sysfs on Linux AMD; DXGI/PDH on Windows AMD), PCIe link generation and width (idle and under load), PCIe RX/TX throughput, temperature, power, and baseline/peak VRAM.
2. **Build and GGUF**: Tintero `VERSION`, git commit (in source checkouts) or release-archive status, engine binary basename and SHA-256 prefix, bundled CUDA runtime DLL names, and GGUF header metadata (architecture, shard sizes, trained context, routed-expert quant mix, MTP/PLE presence, header SHA-256 prefix).
3. **Effective engine configuration**: `max_context`, active/cache slots, KV format, elastic VMM status, prefix caching, reasoning default, speculation modes, and allowlisted performance environment variables.
4. **Reproducible multi-depth benchmark (`tintero-doctor-synthetic-v1`)**:
   - **Depth ladder**: `1K, 8K, 32K, 64K, 128K, 256K` (`--depths` accepts custom values like `1k,8k,32k`).
   - **Real capacity and output reservation**: depths above the server's `max_context` are skipped with an explicit reason (`depth_exceeds_max_context`). Boundary depths (such as `256K` on a `262144`-token server) are clamped so both the cold request and the prefix-reuse follow-up reserve `--gen` output tokens plus safety margin inside `max_context`.
   - **Separated phases**:
     - `warmup` — excluded from measured depth medians (also calibrates characters-per-token when no local GGUF tokenizer is available).
     - `prefill_cold` — fresh uncached prompt with a unique deterministic prefix tag, measuring cold prefill time, tok/s, TTFT, and decode tok/s.
     - `prefix_reuse` — follow-up sharing the exact cold prompt prefix plus a short deterministic suffix, measuring reused tokens, reuse ratio, delta prefill latency, and warm decode tok/s.
     - `decode` — summary table across depths separating cold and warm/reused decode, speculative draft acceptance, per-request expert-cache hit rate (when emitted), GPU utilization, PCIe RX/TX, and peak VRAM. On multi-GPU hosts, live telemetry polls all visible GPUs and records per-GPU utilization, PCIe RX/TX, link state, and peak VRAM alongside the primary GPU summary.

## Incomplete measurements

A measured depth is `ok` when all attempted cold and reuse requests succeed. A request with zero output tokens fails with `empty_output`, even when the engine reports timings. When the token count is missing, streamed text or reasoning provides evidence of output.

If no cold request succeeds, the depth is `error`. Mixed results are `partial`. The table shows how many attempts passed in each phase. Failed cold requests skip their reuse follow-up. Throughput medians use successful requests only. Memory peaks include failed attempts to help diagnose capacity limits. Only complete depths appear in `decode_summary`.

## Interpreting `N/A` vs `0` and comparing runs

- **`null` / `N/A` means unavailable, never zero.** A numeric `0` or `0.0` is an actual measured zero.
- **Draft acceptance**: distinguishes `N/A` (engine did not report draft counters), `0 offered` (`drafts_offered == 0`, so acceptance rate is undefined), and `0.0% (0/N)` (drafts were offered and none were accepted).
- **Expert cache**: per-request `hit_rate` comes from the engine's `DONE` line (decode hits and lookups). It is `N/A` with engines built before these fields were added, and when no layer goes through the cache (every expert resident). Aggregate expert-cache hits/misses, MiB/token uploaded, and host-store RAM/disk ratios are captured automatically in `--config` managed mode or when passing `--log`.
- **PCIe throughput**: NVML reports instantaneous 20 ms sampling windows (`MB/s`), not cumulative transferred bytes, and some drivers or backends (such as Windows DXGI/PDH or AMD sysfs) do not expose PCIe transfer rates.
- **Do not treat runs with different settings as equivalent.** Compare reports only when GPU/VRAM headroom, GGUF quant mix, `max_context`, KV mode, prefix reuse, reasoning effort (`--reasoning-effort`), temperature (`--temperature`), and cold vs. warm state match.

## Privacy guarantees

`tintero doctor` builds its output strictly from an explicit schema allowlist and writes files only to the local paths you choose:

- No benchmark prompts or user prompts are written.
- No model responses, reasoning text, or chat templates are written.
- No API keys, Bearer tokens, or secret environment variables are written (only a boolean `api_key_configured`).
- No personal directory paths, usernames, hostnames, LAN IPs, ports, or raw log dumps are written (only sanitized basenames like `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` and `native-iq3-xxs.json`).
- No automatic network uploads or update checks occur.

## Useful options

| Option | Default | Purpose |
|---|---|---|
| `--url URL` | none | Attach to a running Tintero server |
| `--config PATH` | none | Inspect preset settings, or launch a temporary managed server when `--url` is omitted |
| `--model PATH` | from config / `/props` | Local GGUF for metadata inspection and exact prompt sizing |
| `--log PATH` | none | Parse allowlisted engine counters from an existing engine log |
| `--depths LIST` | `1k,8k,32k,64k,128k,256k` | Select benchmark depths |
| `--quick` | off | Shorthand for `--depths 1k,8k,32k` |
| `--gen N` | `128` | Output tokens reserved and generated per measured request |
| `--repeats N` | `1` | Measured repeats per depth |
| `--warmup N` | `1` | Separate warmup requests before measured depths |
| `--no-prefix-reuse` | off | Skip prefix-reuse follow-up requests |
| `--no-bench` | off | Collect hardware, build, GGUF, and config without running inference |
| `--memory-limits` | off | Include visible Linux cgroup v2 RAM margins in local `--no-bench` reports |
| `--reasoning-effort LEVEL` | `server-default` | Override reasoning effort (`off`/`none`, `low`, `medium`, `high`, `max`) |
| `--temperature F` | `0.0` | Sampling temperature (`0.0` = greedy) |
| `--max-context N` | from preset | Override `--max-context` in managed `--config` mode |
| `--out PREFIX` | timestamped | Write `<PREFIX>.json` and `<PREFIX>.md` |
| `--tune` | off | Run bounded local knob autotuning (alias for `tintero tune`) |

## Bounded knob autotuning (`tintero tune` / `tintero doctor --tune`)

`tintero tune` (also available as `tintero doctor --tune`) sweeps a small per-architecture, per-backend allowlist of parity-preserving performance knobs on local hardware and reports the best verified override without mutating the preset file.

```sh
./tintero.sh tune --config docs/qwen4/native-iq3-xxs.json --model /path/to/Qwen4.gguf --out qwen4-tune
./tintero.sh doctor --tune --config docs/qwen4/native-iq3-xxs.json --model /path/to/Qwen4.gguf --check-cache
```

- **Bounded allowlist.** Each architecture and backend sweeps a short fixed list (for example `TINTERO_QWEN4_VRAM_RESERVE_MIB`, `TINTERO_QWEN4_MTP_MIN_P`, and `TINTERO_QWEN4_ZERO_COPY` on 12 GB CUDA; `TINTERO_QWEN4_PREFILL_CHUNK`, `TINTERO_QWEN4_PLE_VRAM_CACHE_MIB`, and `TINTERO_QWEN4_MTP_MIN_P` on HIP), capped by `--max-candidates` (default `8`) and `--max-seconds` (default `900`). Use `--knobs` to narrow the sweep to a subset of the allowlist; knobs outside the allowlist are rejected.
- **Exact token parity in the same math mode.** Requests run at `temperature=0` with `return_token_ids=true` and fixed seeds. Every candidate must keep the same math mode and produce the exact same token ID sequence as the baseline across every prompt. Candidates with missing token IDs or any token mismatch are rejected; approximate text comparisons are never used.
- **WDDM spill, control drift, and noise rejection.** Candidates that trigger Windows shared GPU memory growth, VRAM oversubscription, or pinned host-pool fallback (`bad_alloc` / backoff) are rejected. Passing gains below `--min-gain-pct` (default `4.0%`) are rejected as noise, and `--metric balanced` also rejects secondary-metric regressions beyond `--max-regression-pct` (default `5.0%`). Whenever any candidate beats the initial baseline, the tuner runs a trailing `baseline_after` control and requires winners to beat `max(baseline, baseline_after)` by at least `--min-gain-pct`, filtering out cold page-cache or cold-clock warmup drift. On Windows, the tuner waits for host RAM release between managed server restarts up to `--ram-settle-timeout`.
- **Local fingerprint cache.** Each run stores a local fingerprint (CPU, GPU, driver version, engine binary hash, GGUF byte size plus 64 KiB head/tail hashes, and baseline knobs) in `~/.cache/tintero/tune-cache.json` (or `--cache`). Run `--check-cache` to see whether a previous recommendation became stale after a driver, binary, model, or knob change.
- **Preset safety.** Presets are never modified automatically. Use `--write-preset <new.json>` to write a separate copy, or pass `--apply` to review the env diff and confirm interactively before updating `--config`. Confirm any local recommendation with an independent ABBA A/B run using `tools/qwen4_mtp_bench.py --code-suite --serial-verify`.
