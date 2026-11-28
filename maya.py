#!/usr/bin/env python3
"""Old name of tintero.py, kept for existing scripts and links."""

import runpy
from pathlib import Path

runpy.run_path(str(Path(__file__).with_name("tintero.py")), run_name="__main__")
