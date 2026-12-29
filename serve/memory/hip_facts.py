"""Private, read-only facts for the Mini calibration. No driver loading or device selection."""
from __future__ import annotations

import os
import platform
import re
import time
from dataclasses import dataclass
from pathlib import Path

from serve.doctor import probe_memory
from serve.telemetry import _Amd

from .replay import memory_pools


@dataclass(frozen=True)
class Port:
    pci: str
    mt_s: int | None
    width: int | None
    max_mt_s: int | None
    max_width: int | None


@dataclass(frozen=True)
class Card:
    pci: str
    device: str
    driver: str
    arch: str
    total: int | None
    available: int | None
    power_limit_uw: int | None
    path: tuple[Port, ...]  # Match the probe's endpoint-to-root order.
    local_memory: bool

    @property
    def resource(self) -> str:
        return "gpu/" + self.pci


@dataclass(frozen=True)
class Snapshot:
    sampled_ns: int
    system: str
    cpu: str
    threads: int
    ram_total: int
    ram_usable: int | None
    cards: tuple[Card, ...]

    def available(self) -> dict[str, int]:
        pools = {} if self.ram_usable is None else {"ram": self.ram_usable}
        for card in self.cards:
            if card.local_memory and card.available is not None:
                pools[card.resource] = card.available
        return pools


def _port(path: str) -> Port:
    def rate(which):
        gen = _Amd._gen(_Amd._read(path, which + "_link_speed"))
        return (None, 2500, 5000, 8000, 16000, 32000, 64000)[gen or 0]

    return Port(Path(path).name, rate("current"), _Amd._int(os.path.join(path, "current_link_width")),
                rate("max"), _Amd._int(os.path.join(path, "max_link_width")))


def _cards(root: Path) -> tuple[Card, ...]:
    # Reuse telemetry's KFD -> DRM mapping, raw byte counters and bridge walk.
    # An ordinal alone cannot identify the device selected by ROCR.
    sysfs = root / "sys"
    nodes = sysfs / "class/kfd/kfd/topology/nodes"
    arches = {}
    for prop in nodes.glob("*/properties"):
        fields = dict(re.findall(r"^(\w+) (\d+)$", prop.read_text(), re.MULTILINE))
        if fields.get("gfx_target_version") == "120001" and fields.get("vendor_id") == "4098":
            minor = fields.get("drm_render_minor")
            if minor:
                key = "renderD" + minor
                if key in arches:
                    raise ValueError("ambiguous device")
                arches[key] = "gfx1201"
    if not arches:
        return ()
    cards = {}
    for i in range(len(list(nodes.glob("[0-9]*")))):
        gpu = _Amd(i, sysfs)
        if not gpu.ok():
            continue
        dev = Path(gpu.dev)
        arch = arches.get(dev.parent.name)
        if not arch:
            continue
        device = dev.resolve(strict=True)
        driver = (device / "driver").resolve(strict=True).name
        identity = ":".join((gpu._read(device, key) or "").removeprefix("0x") for key in ("vendor", "device"))
        if driver != "amdgpu" or identity != "1002:7551":
            continue
        pci = device.name
        if not gpu._bdf(pci) or pci in cards:
            raise ValueError("ambiguous PCI address")
        stats = gpu.read()
        total, used = stats.get("mem_total"), stats.get("mem_used")
        available = total - used if total and used is not None and 0 <= used <= total else None
        caps = list(device.glob("hwmon/hwmon*/power1_cap"))
        power = gpu._int(caps[0]) if len(caps) == 1 else None
        path = tuple(_port(d) for d in reversed(gpu._hops()))
        if path and path[0].pci == pci:
            cards[pci] = Card(pci, identity, driver, arch, total, available, power, path, True)
    return tuple(cards.values())


def inventory(*, root: Path = Path("/")) -> Snapshot:
    if platform.system() != "Linux":
        raise ValueError("unsupported platform")
    sampled = time.monotonic_ns()
    system = f"Linux {platform.release()} {platform.machine()}"
    cpu = re.search(r"^model name\s*:\s*([^\n]+)", (root / "proc/cpuinfo").read_text(), re.MULTILINE)
    ram = memory_pools(probe_memory(memory_limits=True)).get("ram")
    total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    return Snapshot(sampled, system, cpu[1].strip() if cpu else "", len(os.sched_getaffinity(0)),
                    total, ram, _cards(root))
