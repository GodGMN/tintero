"""Hold excess memory while running one benchmark command on a dedicated Linux GPU VM."""
import argparse
import ctypes as ct
import mmap
import subprocess
import sys
from pathlib import Path

import psutil


def free_mib():
    return int(subprocess.check_output(["nvidia-smi", "-i", "0", "--query-gpu=memory.free",
                                        "--format=csv,noheader,nounits"]).strip())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu-mib", type=int, required=True, help="free VRAM to leave on the first GPU")
    parser.add_argument("--ram-gib", type=int, required=True, help="MemAvailable target before starting the engine")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or args.gpu_mib < 4096 or args.ram_gib < 12:
        parser.error("supply a command and leave at least 4096 MiB of VRAM and 12 GiB of RAM")
    driver = ct.CDLL("libcuda.so.1")

    def cuda(name, *values):
        rc = getattr(driver, name)(*values)
        if rc:
            raise RuntimeError(f"{name} returned CUDA error {rc}")

    ctx = ct.c_void_p()
    cuda("cuInit", 0)
    cuda("cuDevicePrimaryCtxRetain", ct.byref(ctx), 0)
    cuda("cuCtxSetCurrent", ctx)
    spare = free_mib() - args.gpu_mib
    if spare < 0:
        raise RuntimeError("less VRAM available than requested")
    ptr = ct.c_uint64()
    if spare:
        cuda("cuMemAlloc_v2", ct.byref(ptr), ct.c_size_t(spare << 20))
    cgroup = Path("/sys/fs/cgroup/memory.max")
    if cgroup.is_file() and cgroup.read_text().strip() != "max":
        raise RuntimeError("run on a dedicated VM without a separate cgroup memory limit")
    blocks = []
    step = 128 << 20
    excess = psutil.virtual_memory().available - (args.ram_gib << 30)
    for _ in range(max(0, excess // step)):
        if psutil.virtual_memory().available <= (args.ram_gib << 30) + step:
            break
        buf = mmap.mmap(-1, step, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)
        ct.memset(ct.addressof(ct.c_ubyte.from_buffer(buf)), 1, step)
        blocks.append(buf)
    available = psutil.virtual_memory().available / 2**30
    if available < args.ram_gib - .5:
        raise RuntimeError("less RAM available than requested")
    print(f"Before launch: {free_mib()} MiB VRAM, {available:.2f} GiB RAM available", file=sys.stderr)
    return subprocess.call(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
