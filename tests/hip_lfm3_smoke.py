#!/usr/bin/env python3
"""HIP tiny-LFM3 SETSCORE smoke test (GPU-gated sibling of sycl_lfm3_smoke.py).

Runs the shared synthetic GGUF + compiled NumPy reference smoke checks against
the HIP engine binary. Returns 77 (CTest SKIP_RETURN_CODE) when no usable HIP
GPU is visible, so the test is skipped on CPU-only hosts.

Usage: python3 tests/hip_lfm3_smoke.py <path/to/tintero-lfm3-hip>
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "tests") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests"))


def main() -> int:
    import sycl_lfm3_smoke as smoke

    # The engine reports a missing GPU as "no usable HIP GPU" on stderr. The
    # first checks (GGUF refusals) surface that text inside an AssertionError,
    # later ones inside a RuntimeError, so both are mapped to a skip.
    try:
        return smoke.main("hip_lfm3")
    except (RuntimeError, AssertionError) as exc:
        text = str(exc)
        if "no usable HIP GPU" in text:
            print(f"SKIP: no usable HIP GPU: {text}", file=sys.stderr)
            return 77
        raise


if __name__ == "__main__":
    raise SystemExit(main())
