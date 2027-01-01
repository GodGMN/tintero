#!/usr/bin/env python3
"""Start the native Tintero server, run `tintero.py doctor`, or run `tintero.py tune`."""

from pathlib import Path
import sys


def _main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["glimmer"]:
        from tools.glimmer import main as glimmer_main
        glimmer_main(args[1:], prog=f"{Path(sys.argv[0]).name} glimmer")
        return 0
    if args[:1] == ["doctor"]:
        from serve.doctor import main as doctor_main
        prog = f"{Path(sys.argv[0]).name} doctor"
        return doctor_main(args[1:], prog=prog)
    if args[:1] == ["tune"]:
        from serve.tune import main as tune_main
        prog = f"{Path(sys.argv[0]).name} tune"
        return tune_main(args[1:], prog=prog)
    from serve.server import main as server_main
    return server_main(["--engine", "tintero", *args])


if __name__ == "__main__":
    sys.exit(_main())
