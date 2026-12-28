"""Read Xe card sensors and the engine's DRM memory accounting on Linux."""
from bisect import bisect_right
from collections import Counter
import json
from pathlib import Path
import re
import statistics
import threading
from time import perf_counter_ns


def clients(directory):
    """Deduplicate file descriptors referring to the same DRM client."""
    found = {}
    for path in directory.iterdir():
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue  # The engine may have closed this descriptor.
        fields = {}
        for line in lines:
            if line.startswith("drm-"):
                key, _, value = line.partition(":")
                fields[key] = value.strip()
        pci = fields.get("drm-pdev", "")
        if fields.get("drm-driver") == "xe" and re.fullmatch(r"[\da-f]{4}:[\da-f]{2}:[\da-f]{2}\.[0-7]", pci):
            found[pci, int(fields["drm-client-id"])] = fields
    return found


def kib(field):
    value, unit = field.split()
    return int(value) * {"B": 1, "bytes": 1, "KiB": 1024, "MiB": 1024**2, "GiB": 1024**3}[unit] // 1024


def sensor(hwmon, name, label):
    for path in hwmon.glob(name + "*_label"):
        if path.read_text().strip() == label:
            return path.with_name(path.name.removesuffix("_label") + "_input")
    raise ValueError(f"No {label} {name} sensor")


def describe(samples, arrivals):
    """Keep only complete samples between first and last token delivery."""
    start, end = arrivals[0], arrivals[-1]
    span = [s for s in samples if start <= s[0] and s[1] <= end]
    if len(span) < 2:
        return {"unavailable": "need two Xe samples during decode"}
    # Read the counter just after each sample's start timestamp. Count
    # deliveries in (first, last] so MTP bursts stay in one interval.
    first, last = span[0][0], span[-1][0]
    seconds = (last - first) / 1e9
    tokens = bisect_right(arrivals, last) - bisect_right(arrivals, first)
    result = dict(samples=len(span), seconds=round(seconds, 3), sampled_tokens=tokens,
                  median_mhz=statistics.median(s[3] for s in span),
                  throttle=dict(Counter(s[4] for s in span)),
                  max_pkg_c=max(s[5] for s in span), max_vram_c=max(s[6] for s in span),
                  peak_resident_kib=max(s[7] for s in span), max_nonresident_kib=max(s[8] for s in span))
    if seconds > 0:
        result["sampled_tok_s"] = round(tokens / seconds, 3)
    # Do not infer the counter width when it wraps or the driver resets.
    if seconds > 0 and all(a[2] <= b[2] for a, b in zip(span, span[1:])):
        microjoules = span[-1][2] - span[0][2]
        result["card_w"] = round(microjoules / 1e6 / seconds, 2)
        if tokens:
            result["card_mj_per_token"] = round(microjoules / 1000 / tokens, 2)
    return result


class XeMonitor:
    """Optional diagnostic for a single Xe device with a card energy counter."""
    def __init__(self, pid, *, proc=Path("/proc"), devices=Path("/sys/bus/pci/devices")):
        self.directory = proc / str(pid) / "fdinfo"
        self.devices = devices
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.samples = []
        self.error = None

    def _run(self):
        try:
            cards = {pci for pci, _ in clients(self.directory)}
            if len(cards) != 1:
                raise ValueError(f"expected one Xe device for this engine, found {len(cards)}")
            self.pci = cards.pop()
            device = self.devices / self.pci
            freq = device / "tile0/gt0/freq0"
            hwmon = next((p for p in (device / "hwmon").glob("hwmon*")
                          if (p / "name").read_text().strip() == "xe"), None)
            if hwmon is None:
                raise ValueError("Xe hwmon unavailable")
            energy = sensor(hwmon, "energy", "card")
            pkg, vram = sensor(hwmon, "temp", "pkg"), sensor(hwmon, "temp", "vram")
            while not self.stop.is_set():
                start = perf_counter_ns()
                uj = int(energy.read_text())
                mhz = int((freq / "act_freq").read_text())
                reasons = (freq / "throttle/reasons").read_text().strip() or "none"
                temperatures = int(pkg.read_text()) / 1000, int(vram.read_text()) / 1000
                current = [v for (pci, _), v in clients(self.directory).items() if pci == self.pci]
                if not current:
                    raise ValueError("engine closed its Xe device")
                total = sum(kib(c["drm-total-vram0"]) for c in current)
                resident = sum(kib(c["drm-resident-vram0"]) for c in current)
                self.samples.append((start, perf_counter_ns(), uj, mhz, reasons, *temperatures,
                                     resident, total - resident))
                self.stop.wait(0.25)
        except (KeyError, OSError, ValueError) as exc:
            self.error = str(exc)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop.set()
        self.thread.join()

    def report(self, arrivals):
        if self.error is not None:
            return json.dumps({"unavailable": self.error})
        return json.dumps(dict(pci=self.pci, **describe(self.samples, arrivals)))
