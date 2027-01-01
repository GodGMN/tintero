# Evaluating MFlashKV on Linux against regular files

This document evaluates [MiniMax-AI/MFlashKV](https://github.com/MiniMax-AI/MFlashKV) against Tintero's regular-file Linux I/O paths for KV cache storage, per-layer embeddings (PLE), and Tier-3 MoE experts (`src/qwen4/` and `src/ik2/`).

All measurements in this report use temporary regular files through the Linux filesystem. No raw NVMe controller or block device was modified or unbound.

## Summary verdict

Do not integrate `mflashkv_target.ko` or raw-NVMe I/O into Tintero for the current workstation target.

1. **Sequential KV archives and expert warmup** already saturate regular-file storage throughput with buffered reads and `O_DIRECT` multi-threaded `pread`. MFlashKV adds no sequential gain and drops Linux page-cache hits.
2. **Tier-3 MoE experts** are 1.2 to 4.5 MiB contiguous tensors read into pinned host RAM for reuse. Shattering a 1.76 MiB expert into 450 separate 4 KiB commands increased I/O operations by 197x and slowed batch reads by 13.6% on Linux even with `io_uring` at queue depth 256.
3. **PLE rows** are 72 to 256 bytes each, unaligned across 4 KiB pages, with 30x read amplification on 4 KiB blocks. Dropping the OS page cache forfeits a 22x warm-cache speedup on repeated rows. For cold PLE misses, standard Linux `io_uring` with `O_DIRECT` on regular GGUF files already cuts 8,192-row latency from 227.2 ms (`O_DIRECT` `pread`) to 143.3 ms and 80-row decode latency from 3.60 ms to 3.00 ms without a kernel module or raw device takeover.
4. **Live sparse-attention KV offload to NVMe** is MFlashKV's real niche, but Tintero does not meet its hardware or model prerequisites. Qwen4-35B-A3B holds 500K Q8 KV tokens in 5.6 GiB of memory, and QSA (`src/qwen4/attention.cpp`) computes its top-k pool selection inside the same layer with zero lookahead.

The practical Linux optimization path is improving regular-file I/O first: overlapping sequential `PrefixArchive` loads with live decode, and testing an optional `io_uring` backend inside `DirectFile` / `read_ple_rows` on real NVMe hardware.

## How MFlashKV works

MFlashKV (`MiniMax-AI/MFlashKV`, MIT license) lets GPU or NPU kernels issue asynchronous 4 KiB NVMe block reads and writes directly from device streams (`mflashkv::submit_batches` and `mflashkv::finish_batches`), bypassing per-request CPU syscalls and the Linux block and filesystem layers.

Key architectural constraints verified from MFlashKV's `README.md`, `DESIGN.md`, `API_IOLINK.md`, `target/README.md`, and `include/mflashkv/batch.hpp`:

- **Fixed 4 KiB request unit.** Every `mflashkv::IoRequest` (24 bytes) transfers one 4 KiB block to one 4 KiB device page and returns one 64-byte-aligned `mflashkv::IoStatus`. Larger contiguous transfers must be split into many 4 KiB descriptors across waves of up to `DEPTH - 1` requests (255 to 2,047).
- **Out-of-tree Linux kernel module (`mflashkv_target.ko`).** Requires `CAP_SYS_RAWIO`, a 4,096-byte host page size, and an x86-64 Linux host.
- **Exclusive NVMe takeover by default.** Unbinds the native Linux `nvme` driver from the entire PCIe controller (up to 8 controllers, NSID 1). All filesystems and swap on that controller must be unmounted first. Any raw write overwrites LBA blocks directly and can destroy partition tables or filesystem metadata.
- **Experimental Shared mode is CUDA-only and fragile.** Requires x86-64 Linux 5.15 or 6.8, kernel headers, `bpftool`, `/sys/kernel/btf/nvme`, `nvme.poll_queues=N` at boot, and an unmounted dedicated partition. Partition bounds are enforced only in software (direct BAR and queue access grants controller-wide privileges). Suspend, controller reset, or an abandoned queue has no automatic recovery and requires a host reboot. AMD HIP Local supports Exclusive mode only.
- **Model co-design assumptions.** MFlashKV was built for MiniMax-M4 / MSA2 long-context serving, where a trained 2-layer lookahead indexer predicts missing 4 KiB FP8 shared-KV blocks two layers early so GPU compute hides SSD latency, and aggregate cold KV across concurrent sessions exceeds host DRAM.
- **Standalone component.** `PureLRU` (`make lru-cuda`, CUDA 12.2+, Hopper `sm_90` default) is an independent GPU-side LRU directory with no kernel module dependency.

## Tintero's Linux I/O paths separated by access profile

Tintero has five distinct file-backed I/O paths across `src/`, `src/qwen4/`, and `src/ik2/`. Separating sequential from random access shows why one storage mechanism does not fit all three subsystems.

| Subsystem | Code path | Access pattern | Unit size | Current Linux mechanism | OS page cache role |
| --- | --- | --- | --- | --- | --- |
| Prefix archive and slot spill | `src/prefix_archive.cpp`, `src/prefix_store.cpp`, `src/persistent_prefix.cpp`, `src/prefix_files.hpp` | Sequential | 50 MiB segments to 6.7 GiB snapshots | `fopen`/`fread`/`fwrite` (64 MiB `io_block`), `fsync`, in-memory digest | Helpful on recent replay (4.7x faster warm) |
| Model and expert warmup | `src/qwen4/weights.cu`, `src/ik2/ik2_host_store.hpp` (`warm_ram`, `stream_from_disk`) | Sequential (offset-sorted) | 1.2 to 4.5 MiB/expert; 32 MiB dense chunks | `DirectFile` (`O_DIRECT`) + `IoPool` (4 to 12 threads) | Deliberately bypassed to avoid RSS and cgroup bloat |
| Tier-3 MoE experts | `src/ik2/ik2_host_store.hpp` (`fetch_batch`), `src/qwen4/gpu_engine.cu`, `src/ik2/ik2_main.cu` | Large random (offset-sorted per layer batch) | 1.2 to 4.5 MiB/expert in 2 to 3 contiguous spans (e.g. 1.17 MiB `gate_up` + 0.58 MiB `down`) | `DirectFile` (`O_DIRECT`) + `IoPool` (4 to 8 threads) into Tier-2 pinned RAM | Bypassed; Tier-2 pinned host RAM serves as the hot cache |
| PLE n-gram table | `src/qwen4/ple_file_rows.hpp`, `src/qwen4/gpu_engine.cu` (`read_ple_file`, `gather_cached_ple`) | Small random (16 rows/token decode; up to 16,384 rows/chunk prefill) | 72 B (`IQ4_NL`), 88 B (`Q5_0`), 136 B (`Q8_0`), or 256 B (`BF16`), unaligned | Buffered `pread` + `POSIX_FADV_RANDOM` + `POSIX_FADV_WILLNEED` (depth 64) + `IoPool` (4 to 32 threads) + 9 MiB RAM cache + optional VRAM cache (`PleDeviceRows`) | High value; warm OS cache avoids repeated disk reads on overlapping n-grams |
| Live attention KV | `src/qwen4/gpu_engine.cu`, `src/qwen4/qsa_topk.cuh`, `src/ik2/ik2_attention_kernels.cu` | VRAM-resident (no per-token disk I/O today) | Qwen4 QSA pool: 16 tokens = 32 KiB (FP16) or 17 KiB (Q8) per layer | GPU HBM/VRAM with elastic VMM and Q8/Q8-recent/FP8 compression | Not applicable |

## Safe file-backed baseline measurements

We built a standalone Linux C++20 benchmark (`tools/linux_io_baseline.cpp`) that exercises Tintero's actual `DirectFile`, `IoPool`, `PleRowCache`, `PlePageHints`, `read_ple_rows`, and `tintero::files` helpers alongside a minimal raw `io_uring` `O_DIRECT` reader on temporary regular files.

Every cold run evicts clean file pages with `posix_fadvise(POSIX_FADV_DONTNEED)` and verifies 0.0% residency via `mincore()` before timing. Every read verifies byte-level integrity against a deterministic per-page pattern.

### Environment

- Host: Linux `6.1.0-54-amd64` (`x86_64`), 8 vCPUs, 4,096-byte pages, 17 GiB RAM
- Backing storage: virtualized ext4 volume (`/tmp`, QEMU disk, no local PCIe NVMe)
- Test file sizes: 512 MiB synthetic shard, 256 MiB KV archive, 8,192 random PLE rows (prefill), 20 decode rounds (16 and 80 rows), 6 batch rounds of 8 random 1.76 MiB experts, 2,048 random 4 KiB blocks
- Trials: median of 3 independent runs (`--file-mib 512 --kv-mib 256 --ple-rows 8192 --threads 8`)

Absolute throughput reflects this virtualized ext4 disk (~395 MiB/s sequential ceiling, ~57K 4K IOPS), not bare-metal Gen4/Gen5 NVMe. The relative ratios between access paths, read amplification, and command counts transfer directly to NVMe and should be re-measured on bare-metal NVMe with the same tool before any kernel work.

### Sequential access baselines

| Group | Case | Path | Median ms | Range ms | Payload MiB/s | IOPS | Page cache |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| `kv_archive` | 256 MiB write + digest + `fsync` | `buffered+fsync` | 770.02 | 748.5 to 791.7 | 332.5 | 1 | n/a |
| `kv_archive` | 256 MiB read + digest (warm) | `buffered(warm)` | 143.12 | 138.6 to 171.8 | 1,788.6 | 7 | 100.0% |
| `kv_archive` | 256 MiB read + digest (cold) | `buffered(cold)` | 667.39 | 575.9 to 692.0 | 383.6 | 2 | 0.0% |
| `kv_archive` | 256 MiB read + digest (cold) | `O_DIRECT` | 628.95 | 612.3 to 717.2 | 407.0 | 2 | 0.0% |
| `expert_warmup` | 128 x 1.76 MiB experts, 1 thread | `O_DIRECT` | 684.60 | 623.2 to 741.9 | 328.7 | 374 | 0.0% |
| `expert_warmup` | 128 x 1.76 MiB experts, 4 threads | `O_DIRECT` | 681.32 | 568.0 to 724.1 | 330.2 | 376 | 0.0% |
| `expert_warmup` | 128 x 1.76 MiB experts, 8 threads | `O_DIRECT` | 568.93 | 521.6 to 606.1 | 395.5 | 450 | 0.0% |
| `expert_warmup` | 128 x 1.76 MiB experts, 8 threads | `buffered+dontneed` | 606.62 | 528.8 to 610.7 | 370.9 | 422 | 0.0% |

### Random access baselines

| Group | Case | Path | Median ms | Per-batch p50 ms | Payload MiB/s | Disk MiB/s | IOPS | Page cache |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `expert_tier3` | 8 x 1.76 MiB experts, 8 threads | `O_DIRECT` | 211.40 | 35.376 | 399.1 | 399.1 | 454 | 0.0% |
| `expert_tier3` | 1 x 1.76 MiB expert, 1 thread | `O_DIRECT` | 112.94 | 5.137 | 373.5 | 373.5 | 425 | 0.0% |
| `expert_tier3` | 8 x 1.76 MiB shattered into 4 KiB blocks | `io_uring(O_DIRECT)` QD=256 | 241.93 | 40.189 | 348.8 | 348.8 | 89,280 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, `mmap` sorted | `mmap` | 1,373.11 | 1,373.111 | 0.8 | 23.3 | 5,966 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, depth=0, 8 threads | `buffered+dontneed` | 225.19 | 225.192 | 4.7 | 142.3 | 29,011 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, 8 threads | `O_DIRECT` | 227.16 | 227.156 | 4.7 | 141.0 | 28,760 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, `WILLNEED` depth=64 | `buffered+fadvise64` | 156.73 | 156.727 | 6.8 | 204.4 | 47,337 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, `io_uring` QD=64 | `io_uring(O_DIRECT)` | 146.71 | 146.714 | 7.2 | 218.3 | 55,898 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, `io_uring` QD=256 | `io_uring(O_DIRECT)` | 143.26 | 143.260 | 7.4 | 223.6 | 57,246 | 0.0% |
| `ple_prefill` | 8,192 x 136 B rows, warm OS cache | `buffered(warm)` | 6.47 | 6.475 | 164.1 | 4,947.3 | 1,145,742 | 100.0% |
| `ple_decode` | 16 x 136 B rows (1 token), 8 threads | `buffered+dontneed` | 26.02 | 0.901 | 1.6 | 48.0 | 12,297 | 0.0% |
| `ple_decode` | 16 x 136 B rows (1 token), 8 threads | `O_DIRECT` | 30.81 | 0.955 | 1.4 | 40.6 | 10,385 | 0.0% |
| `ple_decode` | 16 x 136 B rows (1 token), QD=64 | `io_uring(O_DIRECT)` | 23.09 | 0.857 | 1.8 | 57.0 | 14,594 | 0.0% |
| `ple_decode` | 80 x 136 B rows (5 verify tokens), 8 threads | `buffered+dontneed` | 105.04 | 3.579 | 2.0 | 59.5 | 15,232 | 0.0% |
| `ple_decode` | 80 x 136 B rows (5 verify tokens), 8 threads | `O_DIRECT` | 72.96 | 3.598 | 2.8 | 85.7 | 21,929 | 0.0% |
| `ple_decode` | 80 x 136 B rows (5 verify tokens), QD=64 | `io_uring(O_DIRECT)` | 66.75 | 2.997 | 3.1 | 96.2 | 24,614 | 0.0% |
| `kv_4k_rand` | 2,048 x 4 KiB blocks (8 MiB), 8 threads | `O_DIRECT` | 81.75 | 81.749 | 97.9 | 97.9 | 25,052 | 0.0% |
| `kv_4k_rand` | 2,048 x 4 KiB blocks (8 MiB), QD=64 | `io_uring(O_DIRECT)` | 62.98 | 62.982 | 127.0 | 127.0 | 32,517 | 0.0% |
| `kv_4k_rand` | 2,048 x 4 KiB blocks (8 MiB), QD=256 | `io_uring(O_DIRECT)` | 62.57 | 62.570 | 127.9 | 127.9 | 32,732 | 0.0% |

### What the numbers show

1. **Large sequential and large random reads already hit the disk ceiling.** `kv_archive` cold reads (383.6 to 407.0 MiB/s), `expert_warmup` (395.5 MiB/s), and `expert_tier3` random 8-expert batches (399.1 MiB/s) all run at ~395 MiB/s on regular files.
2. **Shattering contiguous experts into 4 KiB commands hurts performance.** Reading 8 random 1.76 MiB experts via `DirectFile` took 35.38 ms p50 at 454 IOPS. Issuing the same bytes as 3,600 separate 4 KiB `io_uring` `O_DIRECT` reads took 40.19 ms p50 (+13.6%) at 89,280 IOPS (197x more operations). On real NVMe drives, 4 KiB random IOPS ceilings (typically 500K to 1.5M IOPS = 2 to 6 GB/s) also fall below large-block sequential bandwidth (7 to 14 GB/s).
3. **PLE is dominated by 30x read amplification and OS caching, not syscall count alone.** 8,192 random 136-byte rows carry 1.06 MiB of weights but touch 8,201 distinct 4 KiB pages (32.04 MiB). Keeping the OS page cache yields 6.47 ms on warm passes (22x faster than cold `io_uring`). On cold passes, Tintero's existing `POSIX_FADV_WILLNEED` depth-64 reader already beats unhinted buffered and `O_DIRECT` `pread` by 1.44x (156.7 ms vs 225.2 ms), and `io_uring` `O_DIRECT` on the regular file improves further to 143.3 ms (and cuts 80-row decode p50 from 3.58 ms to 3.00 ms).
4. **Aligned 4 KiB random reads benefit from deeper async queues on regular files first.** Moving from 8-thread `O_DIRECT` `pread` to `io_uring` QD=64/256 cut 2,048 x 4 KiB random reads from 81.75 ms to 62.57 ms (+31% IOPS on this VM, with larger gains expected on real NVMe).

## Engineering comparison: regular files vs `io_uring` vs MFlashKV

| Dimension | Current Tintero regular files | Regular files + Linux `io_uring` | MFlashKV (`mflashkv_target.ko`) |
| --- | --- | --- | --- |
| Storage format | Standard `.gguf` and archive files on ext4/XFS/Btrfs | Same standard `.gguf` and archive files | Raw LBA blocks on an unbound NVMe controller or dedicated raw partition; requires repacking or custom block map |
| Privilege and kernel footprint | Unprivileged user process | Unprivileged user process (Linux 5.1+ kernel) | `CAP_SYS_RAWIO`, out-of-tree kernel module (`mflashkv_target.ko`), Exclusive controller unbind or experimental CUDA-only `SHARED=1` (Linux 5.15/6.8 + BTF) |
| Data-loss and recovery risk | Standard filesystem safety | Standard filesystem safety | Direct LBA writes can overwrite partition tables or metadata; Shared mode has no reset or abandoned-queue recovery without reboot |
| GPU and OS portability | Linux, Windows, macOS; CUDA, HIP, SYCL, Metal, CPU | Linux x86-64/ARM64; CUDA, HIP, SYCL, CPU | Linux x86-64 only; CUDA Local (Exclusive or Shared), HIP Local (Exclusive only), RoCEv2, Ascend UDMA |
| Fits KV prefix archives (sequential) | High (already near disk ceiling) | Neutral (small gain if overlapped) | Poor (4 KiB requests, no OS cache, raw block management) |
| Fits live sparse KV offload (> host DRAM) | Not implemented | Viable via host staging when lookahead exists | High (designed target, requires 4 KiB KV layout + multi-layer lookahead) |
| Fits PLE random 136 B reads | Good with VRAM cache + `fadvise64` + OS cache | Better on cold misses (+10 to 35% IOPS) without raw NVMe | Poor fit (30x read amplification, 64 MiB VRAM scratch/chunk, straddled rows, no OS cache) |
| Fits Tier-3 MoE experts (1.2 to 4.5 MiB) | High (contiguous `O_DIRECT` + Tier-2 pinned RAM) | Slightly lower CPU overhead; same large reads | Poor fit (4 KiB shattering, bypasses Tier-2 RAM, incompatible with `.gguf` files) |

## Reproducing the safe file baseline on NVMe

Compile and run `tools/linux_io_baseline.cpp` on any Linux host without a GPU or root access:

```sh
g++ -std=c++20 -O2 -Wall -Wextra -pthread -Isrc -Isrc/ik2 \
    tools/linux_io_baseline.cpp -o /tmp/linux_io_baseline
/tmp/linux_io_baseline --dir /path/on/nvme --file-mib 2048 --kv-mib 512 --ple-rows 16384 --threads 8
```

Pass `--json` to archive machine-readable output. The binary refuses non-directory paths and deletes its two temporary files on exit.

## Safe dedicated-NVMe benchmark plan (if authorized)

Do not execute raw-NVMe testing unless a dedicated, disposable PCIe NVMe drive is provisioned and explicitly authorized by the machine owner.

### Phase 0: Non-destructive NVMe file baseline (no hardware takeover)

1. Run `tools/linux_io_baseline.cpp` on an existing ext4/XFS directory on the target NVMe drive with `--file-mib 4096 --kv-mib 1024 --ple-rows 16384 --threads 8` (3 runs, median).
2. Compare `O_DIRECT` `pread`, `buffered+fadvise64`, and `io_uring(O_DIRECT)` (QD=64 and QD=256) on bare-metal NVMe.
3. **Decision gate 1.** If `io_uring` on regular files reaches >80% of the drive's rated 4 KiB IOPS (e.g. >500K IOPS on Gen4 NVMe) and PLE cold prefill is under 5% of total prompt time, stop here and skip MFlashKV.

### Phase 1: Isolated raw-NVMe MFlashKV microbenchmark (only if authorized)

Prerequisites before touching any controller:

1. Dedicated secondary PCIe NVMe drive with no OS mount, no swap, and no user data; record PCI BDF, serial number, and native driver binding.
2. Confirm `getconf PAGESIZE` equals `4096`, kernel headers match, and GPU supports local NVMe (`sm_80+` for CUDA or supported AMD GPU for HIP Exclusive).
3. Test read-only first on a pre-populated pattern image, then run `target_ctl stop 0`, unload `mflashkv_target.ko`, and rebind the native `nvme` driver to verify clean teardown.

Measurements to compare against Phase 0 on the exact same drive:

1. **4 KiB random reads** (256, 2,048, and 16,384 blocks): MFlashKV `submit_batches`/`finish_batches` directly into VRAM vs Phase 0 `io_uring(O_DIRECT)` + `cudaMemcpyAsync`/`hipMemcpyAsync` H2D.
2. **PLE-shaped 136-byte gather** (16,384 random rows with straddle handling): MFlashKV 4 KiB fetch + GPU sub-page unpack kernel vs `io_uring(O_DIRECT)` host extract + compact 2.2 MiB H2D upload.
3. **1.76 MiB expert read** (8 random experts): MFlashKV 3,600 x 4 KiB requests vs `DirectFile` 16 contiguous `O_DIRECT` reads + H2D upload.
4. **Go/no-go threshold.** Only consider a Tintero prototype if MFlashKV beats regular-file `io_uring` + H2D by more than 1.5x end-to-end on a workload that accounts for at least 15% of total token or prefill wall time, and only if Tintero adds a sparse-KV-to-NVMe mode where cold KV exceeds host RAM.
