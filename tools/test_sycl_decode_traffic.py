from collections import Counter
import io
import json
from pathlib import Path
import unittest

from tools.gguf_reader import GGUFFile
from tools.sycl_decode_traffic import CHUNK, router_bytes, schedule, slices


class DecodeTraffic(unittest.TestCase):
    def test_exact_router_words(self):
        for low, expected in [(0, 4), (1, 8), (256, 8)]:
            data = b"abc" + bytes.fromhex("0000803f") + low.to_bytes(2, "little") + b"\x10\xbf"
            self.assertEqual(router_bytes(io.BytesIO(data), 3, 2), expected)
        with self.assertRaises(ValueError):
            router_bytes(io.BytesIO(b"\0" * 7), 0, 2)

    def test_row_aligned_slices(self):
        rows, stride = 248320, 1680
        chunks = slices(rows * stride, rows)
        self.assertEqual([size // stride for size in chunks], [39945] * 6 + [8650])
        self.assertEqual(sum(chunks), rows * stride)
        self.assertTrue(all(size <= CHUNK and size % stride == 0 for size in chunks))
        self.assertEqual(slices(2 * CHUNK, 2), [CHUNK, CHUNK])

    def test_invalid_shapes(self):
        for size, rows in [(1, 0), (0, 1), (10, 3), (CHUNK + 1, 1)]:
            with self.subTest(size=size, rows=rows), self.assertRaises(ValueError):
                slices(size, rows)

    def test_resident_preset(self):
        args = json.loads(Path("docs/qwen4/sycl-b50-resident.json").read_text())["args"]
        path = Path(args[args.index("--model") + 1])
        if not path.is_file():
            self.skipTest("Qwen4 B50 reference weights unavailable")
        model = GGUFFile(path)
        # Compare with the instrumented B50 run, including the first
        # complete pool above the 2,048-position sparse boundary.
        dense, macs = schedule(model, 2051)
        totals = Counter()
        for kind, size in dense:
            totals[kind] += size
        self.assertEqual((len(dense), sum(totals.values()), macs), (532, 2348556288, 3311222784))
        self.assertEqual(totals["routed"], 378404864)
        self.assertEqual(totals["vocabulary"], 417177600)
        sparse, sparse_macs = schedule(model, 2052)
        extra = 10 * 2048 * 512
        self.assertEqual(sparse_macs - macs, extra)
        self.assertEqual(Counter(sparse) - Counter(dense), {("dense", 2 * 2048 * 512): 10})


if __name__ == "__main__":
    unittest.main()
