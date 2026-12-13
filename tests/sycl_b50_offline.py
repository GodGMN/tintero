"""Compile the SYCL projection image for Arc Pro B50 using Intel's offline compiler."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile


def main(checker, ocloc):
    with tempfile.TemporaryDirectory() as work:
        subprocess.run([str(Path(checker).resolve()), "--cpu"], cwd=work, check=True,
                       env=dict(os.environ, SYCL_DUMP_IMAGES="1", ONEAPI_DEVICE_SELECTOR="opencl:cpu"))
        images = sorted(Path(work).glob("*.spv"))
        if not images:
            raise RuntimeError("The SYCL runtime did not dump a SPIR-V image")
        for image in images:
            subprocess.run([ocloc, "compile", "-spirv_input", "-file", image.name, "-device", "0xe212",
                            "-64"], cwd=work, check=True)
        if not any(path.stat().st_size for path in Path(work).glob("*.bin")):
            raise RuntimeError("No B50 binary was produced")


if __name__ == "__main__":
    main(*sys.argv[1:])
