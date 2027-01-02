"""Regression tests for the dequantization helper's binary output."""

import io
import struct
import unittest
from contextlib import redirect_stderr, redirect_stdout
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from gguf.constants import GGMLQuantizationType

from tools.systemone import q4km_dequant_check as check


class DequantCheckTest(unittest.TestCase):
    def run_check(self, payload):
        tensor = SimpleNamespace(name="w", tensor_type=GGMLQuantizationType.F32,
                                 data=np.array([1.0], dtype=np.float32))
        output = io.StringIO()
        with (
            patch.object(check, "GGUFReader", return_value=SimpleNamespace(tensors=[tensor])),
            patch.object(check.subprocess, "Popen") as start,
            patch("sys.argv", ["check", "--helper", "helper", "--model", "model.gguf"]),
            redirect_stdout(output), redirect_stderr(output),
        ):
            start.return_value.stdout = io.BytesIO(payload)
            start.return_value.wait.return_value = 0
            status = check.main()
        return status, output.getvalue()

    def test_empty_helper_output_fails(self):
        status, output = self.run_check(b"")
        self.assertNotEqual(status, 0)
        self.assertNotIn("ALL EXACT", output)

    def test_f32_comparison(self):
        header = struct.pack("<I1sIIII", 1, b"w", GGMLQuantizationType.F32, 1, 1, 1)
        for value, expected in ((1.0, 0), (2.0, 1)):
            with self.subTest(value=value):
                status, output = self.run_check(header + struct.pack("<f", value))
                self.assertEqual(status, expected)
                self.assertEqual("ALL EXACT" in output, expected == 0)
