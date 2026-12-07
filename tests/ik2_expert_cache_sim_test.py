"""Run the offline simulator against synthetic cache states."""

import pathlib
import subprocess
import sys
import tempfile
import unittest


SIMULATOR = None
REPLACE_COLD = """\
IK2_EXPERT_CACHE_V1
4 1 1 1 1
0 1048576
0
2 1048576 1 1 1 1
1 0
0 1
0 0 0 0
0 0 9 4
2
0 0 2 0
0
"""

MIXED_POOLS = """\
IK2_EXPERT_CACHE_V1
4 2 2 1 2
0 2097152
1 1048576
0 1
2 2097152 1 1 1 0
0 0
2 1048576 1 1 0 1
4 1
0 0 0 0 0 0 0 0
9 0 10 0 0 0 8 7
8
0 0 8 0 0 0 8 0
2
0 0 2 0 0 0 2 0
"""

RECENT_GHOST = """\
IK2_EXPERT_CACHE_V1
4 1 1 1 1
0 1048576
0
2 1048576 1 3 2 0
0 0
3 0
0 2 0 0
0 0 0 0
3
0 1 1 1
0
"""


class ExpertCacheSimulation(unittest.TestCase):
    def setUp(self):
        if SIMULATOR is None:
            self.skipTest("pass the standalone simulator binary to this test script")

    def simulate(self, content, budget):
        with tempfile.TemporaryDirectory() as tmp:
            trace = pathlib.Path(tmp) / "trace"
            trace.write_text(content, encoding="ascii")
            return subprocess.run([SIMULATOR, trace, str(budget)], capture_output=True, text=True, check=False)

    def test_zero_budget_matches_baseline(self):
        result = self.simulate(REPLACE_COLD, 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout.splitlines(), [
            "preload: 0 copies, 0 copied bytes, 0 evicted slot bytes",
            "window 1: 2 reconstructed decode steps",
            "baseline: 1 hits, 1 misses, 1048576 copied bytes, 1048576 evicted slot bytes",
            "warmed: 1 hits, 1 misses, 1048576 copied bytes, 1048576 evicted slot bytes",
            "baseline total: 1 hits, 1 misses, 1048576 copied bytes, 1048576 evicted slot bytes",
            "warmed total with preload: 1 hits, 1 misses, 1048576 copied bytes, 1048576 evicted slot bytes",
        ])

    def test_preload_evicts_only_cold_probation(self):
        result = self.simulate(REPLACE_COLD, 2)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("preload: 1 copies, 1048576 copied bytes, 1048576 evicted slot bytes", result.stdout)
        self.assertIn("warmed: 2 hits, 0 misses, 0 copied bytes, 0 evicted slot bytes", result.stdout)
        self.assertIn("warmed total with preload: 2 hits, 0 misses, 1048576 copied bytes, 1048576 evicted slot bytes",
                      result.stdout)

    def test_mixed_slot_sizes_and_sustained_hits(self):
        small = self.simulate(MIXED_POOLS, 1)
        full = self.simulate(MIXED_POOLS, 3)
        self.assertEqual(small.returncode, 0, small.stderr)
        self.assertEqual(full.returncode, 0, full.stderr)
        self.assertIn("preload: 1 copies, 1048576 copied bytes, 0 evicted slot bytes", small.stdout)
        self.assertIn("warmed: 15 hits, 1 misses, 2097152 copied bytes, 0 evicted slot bytes", small.stdout)
        self.assertIn("preload: 2 copies, 3145728 copied bytes, 0 evicted slot bytes", full.stdout)
        self.assertIn("window 2: 2 reconstructed decode steps\n"
                      "baseline: 4 hits, 0 misses, 0 copied bytes, 0 evicted slot bytes\n"
                      "warmed: 4 hits, 0 misses, 0 copied bytes, 0 evicted slot bytes", full.stdout)
        self.assertIn("warmed total with preload: 20 hits, 0 misses, 3145728 copied bytes, 0 evicted slot bytes",
                      full.stdout)

    def test_rejects_bad_demand_and_budget(self):
        bad = self.simulate(REPLACE_COLD.replace("0 0 2 0\n", "0 0 1 0\n"), 1)
        self.assertEqual(bad.returncode, 1)
        self.assertIn("invalid decode pick total", bad.stderr)
        self.assertEqual(self.simulate(REPLACE_COLD, "-1").returncode, 2)

    def test_baseline_admits_a_recent_ghost_to_main(self):
        result = self.simulate(RECENT_GHOST, 0)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("baseline: 1 hits, 2 misses, 2097152 copied bytes, 2097152 evicted slot bytes", result.stdout)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(f"usage: {sys.argv[0]} SIMULATOR")
    SIMULATOR = str(pathlib.Path(sys.argv[1]).resolve())
    unittest.main(argv=[sys.argv[0]])
