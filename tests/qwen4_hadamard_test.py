"""Run the prism.hadamard tests against the NumPy reference.

`python tests/qwen4_hadamard_test.py <test binary>...` writes the reference GGUFs to a temporary
directory and runs each binary with that directory. Exit code 77: NumPy or the GPU is missing.
"""
from __future__ import annotations

import pathlib
import subprocess
import sys
import tempfile


def main() -> int:
    try:
        import numpy  # noqa: F401
    except ImportError:
        print("NumPy is not installed")
        return 77
    reference = pathlib.Path(__file__).with_name("qwen4_hadamard_reference.py")
    with tempfile.TemporaryDirectory() as directory:
        subprocess.run([sys.executable, str(reference), directory], check=True)
        for binary in sys.argv[1:]:
            code = subprocess.run([binary, directory]).returncode
            if code:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
