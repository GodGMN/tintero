"""Exercise the SYCL projection checker with small, generated GGUF v3 files."""
import struct
import subprocess
import sys
import tempfile
from pathlib import Path


def check_formats(run):
    import numpy as np
    from gguf import GGMLQuantizationType

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools.qwen4_gpu_parity import make_quant_bytes

    rng = np.random.default_rng(42)
    for kind in (0, 1, 6, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, 29, 30):
        name = GGMLQuantizationType(kind).name
        payload = make_quant_bytes(rng, (2048, 64), kind)
        run(2048, 64, kind, payload, f"{name} 64x2048", success=True)
        if kind in (GGMLQuantizationType.F32, GGMLQuantizationType.BF16):
            # Exercise the wide router path with a partial final work-group stride.
            tail = make_quant_bytes(np.random.default_rng(7), (2049, 1), kind)
            run(2049, 1, kind, tail, f"{name} 1x2049", success=True)
            # The narrow tiled path also needs a partial last subgroup.
            tail = make_quant_bytes(np.random.default_rng(7), (257, 4), kind)
            run(257, 4, kind, tail, f"{name} 4x257", success=True)
        if kind in (
            GGMLQuantizationType.IQ2_XXS, GGMLQuantizationType.IQ2_XS, GGMLQuantizationType.IQ2_S,
            GGMLQuantizationType.IQ3_XXS, GGMLQuantizationType.IQ3_S,
        ):
            # Six rows per expert allow a pair but no quartet. Three require the generic layout.
            run(2048, 48, kind, payload[:len(payload) * 3 // 4], f"{name} 48x2048", success=True)
            run(2048, 24, kind, payload[:len(payload) * 3 // 8], f"{name} 24x2048", success=True)
        if kind in (
            GGMLQuantizationType.IQ1_M, GGMLQuantizationType.IQ2_XXS, GGMLQuantizationType.IQ2_XS,
            GGMLQuantizationType.IQ2_S, GGMLQuantizationType.IQ3_XXS, GGMLQuantizationType.IQ3_S,
        ):
            # Down projections span two 256-weight blocks per row.
            run(512, 64, kind, payload[:len(payload) // 4], f"{name} 64x512", success=True)


def main():
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "projection.gguf"

        def run(width, rows, kind, payload, expected, success=False):
            header = struct.pack("<4sIQQQ", b"GGUF", 3, 1, 0, 4)
            header += struct.pack("<4sIQQIQ", b"proj", 2, width, rows, kind, 32)
            path.write_bytes(header.ljust(128, b"\0") + payload)
            result = subprocess.run(
                [*sys.argv[1:], str(path), "proj"], capture_output=True, text=True, timeout=90
            )
            output = result.stdout + result.stderr
            status = 0 if success else 1
            if result.returncode != status or expected not in output or (success and "PASS" not in output):
                raise AssertionError(f"Expected {expected!r}, got {result.returncode}: {output}")

        check_formats(run)
        q8 = struct.pack("<e", -0.003) + bytes(range(128, 160))
        q4 = struct.pack("<ee", 0.001, 0.004) + bytes(range(140))
        run(32, 65, 8, q8 * 65, "Q8_0 64x32", success=True)
        # Exercise the wide Q8 mixer with a final partial group of eight blocks.
        run(8224, 17, 8, q8 * (257 * 17), "Q8_0 17x8224", success=True)
        run(256, 2, 12, q4 * 2, "Q4_K 2x256", success=True)
        run(32, 65, 8, q8 * 64, "past end of GGUF")
        run(33, 1, 8, q8, "width")
        run(32, 1, 1, bytes(64), "F16 1x32", success=True)
        run(32, 1, 2, bytes(18), "unsupported GGUF weight type")


if __name__ == "__main__":
    main()
