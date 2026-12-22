"""Optional Glimmer GPU checks. Use GLIMMER_TEST_MODEL and optionally GLIMMER_TEST_DRAFT."""
import os
import random
import struct
import subprocess
import tempfile
import threading
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tools.glimmer_accumulate import extend, targets
from tools.glimmer_agents import FairLock, generate, resident
from tools.glimmer_agents import parse_args as agent_args


class Workload(unittest.TestCase):
    def test_fill(self):
        ids = [42]
        for target in targets(500000, 256):
            old = len(ids)
            extend(ids, [1, 2, 3], [4, 5], target)
            self.assertEqual(len(ids), target)
            self.assertLessEqual(target - old, 120000)
            self.assertEqual(ids[-2:], [4, 5])
            ids.extend([7] * 256)
        self.assertEqual(len(ids), 500000)
        with self.assertRaises(ValueError):
            extend(ids, [1], [2], 500000)

    def test_slots_are_independent_of_clients(self):
        args = agent_args(["model", "--parallel", "2", "--agents", "4", "--mode", "concurrent"])
        self.assertEqual((args.parallel, args.agents), (2, 4))


@unittest.skipUnless(os.getenv("GLIMMER_TEST_MODEL"), "set GLIMMER_TEST_MODEL for GPU tests")
class GlimmerParallel(unittest.TestCase):
    def setUp(self):
        self.exe = os.getenv("GLIMMER_TEST_EXE", "build/tintero-glimmer")
        # Exercise the tiled global path on gfx1201, including an unaligned capacity.
        self.cmd = [os.environ["GLIMMER_TEST_MODEL"], "16387"]
        if draft := os.getenv("GLIMMER_TEST_DRAFT"):
            self.cmd += [draft, "15"]
        self.env = dict(os.environ, TINTERO_GLIMMER_PARALLEL="2", TINTERO_GLIMMER_REUSE="1",
                        TINTERO_GLIMMER_NO_REUSE="0", TINTERO_GLIMMER_ARCHIVE_MIB="0")
        self.env["TINTERO_GLIMMER_FLASH"] = "1"
        # Include both quantized history and a wrapped FP16 ring in Q8 snapshots.
        self.q8 = self.env.get("TINTERO_GLIMMER_Q8_KV") == "1"
        self.prefix = 5120 if self.q8 else 3072
        self.env.pop("TINTERO_GLIMMER_LINEAR_KV", None)
        self.env.pop("TINTERO_PREFIX_PERSIST_DIR", None)
        self.env.pop("TINTERO_GLIMMER_MAX_PREFILL", None)

    @unittest.skipIf(os.name == "nt", "parallel mode needs POSIX pipes")
    def test_shared_decode_matches_isolated(self):
        self.check_shared([([17, 26, 34] * 384, 64), ([61, 72, 81] * 384, 64)])

    @unittest.skipUnless(os.name != "nt" and os.getenv("GLIMMER_TEST_DRAFT"), "needs POSIX pipes and DFlash")
    def test_shared_draft_with_unequal_limits(self):
        # Width three is the same when isolated or sharing four ways. A
        # two-token request only needs its anchor after the first prediction.
        self.cmd[-1] = "3"
        self.check_shared([([11, 12] * 32, 2), ([21, 22] * 51, 35),
                           ([31, 32] * 64, 21), ([41, 42] * 83, 49)], compare_draft=True)

    def check_shared(self, requests, compare_draft=False):
        count = len(requests)
        self.env["TINTERO_GLIMMER_PARALLEL"] = str(count)
        fifo = FairLock(count)
        with resident(self.exe, self.cmd, self.env) as engine:
            self.assertEqual(engine.multi, count)
            controls = [generate(engine, fifo, *request) for request in requests]
            barrier = threading.Barrier(count)

            def repeat(request):
                barrier.wait(timeout=10)
                return generate(engine, fifo, *request)

            with ThreadPoolExecutor(max_workers=count) as workers:
                results = list(workers.map(repeat, requests))
            for (ids, limit), (expected, control), (actual, stats) in zip(requests, controls, results):
                self.assertEqual(actual, expected)
                self.assertEqual(stats["reused"], len(ids))
                self.assertEqual(stats["cache_tier"], "gpu")
                if limit > 2:
                    self.assertGreater(stats["shared_rounds"], 0)
                if compare_draft:
                    for field in ("drafts_offered", "drafts_accepted"):
                        self.assertEqual(stats[field], control[field])

    def prompt_mib(self):
        """RAM for one checkpoint at self.prefix, rounded up."""
        blocks = self.prefix // 128
        local = 16 * (7.375 if os.getenv("GLIMMER_TEST_DRAFT") else 4.875)
        if self.q8:
            return int(local + 32 * 1.625 + (blocks - 32) * 0.915) + 1
        return int(local + blocks * 1.625) + 1

    def test_edits_and_shared_starts(self):
        def text(seed, count):
            return [1000 + (seed * 7919 + i * i * 31) % 90000 for i in range(count)]

        base = text(1, 6145)
        edited = base[:5000] + text(2, 1145)
        fork = base[:3200] + text(3, 1000)
        again = base[:3200] + text(4, 1300)
        self.env.update(TINTERO_GLIMMER_PARALLEL="1", TINTERO_GLIMMER_CHECKPOINT_STEP="2048")
        fifo = FairLock()
        cold = []
        with resident(self.exe, self.cmd, self.env) as engine:
            for ids in (base, edited, fork, again):
                generate(engine, fifo, [7], 1)  # evict the resident prompt
                tokens, stats = generate(engine, fifo, ids, 32)
                self.assertEqual(stats["reused"], 0)
                cold.append(tokens)
        self.env["TINTERO_GLIMMER_ARCHIVE_MIB"] = "2048"
        with resident(self.exe, self.cmd, self.env) as engine:
            # `again` finds the checkpoint that `fork` left where it departed from `base`.
            for ids, expected, reused in zip((base, edited, fork, again, base), (*cold, cold[0]),
                                             (0, 4096, 2048, 3200, 6144)):
                tokens, stats = generate(engine, fifo, ids, 32)
                self.assertEqual((stats["reused"], tokens), (reused, expected))
                self.assertEqual(stats["cache_tier"], "ram" if reused else "none")

    def test_pictures_keep_their_own_checkpoints(self):
        """The same text around different pictures shares only what comes before them."""
        width, count = 6656, 512
        prompt = ([1000 + i * i * 31 % 90000 for i in range(2000)] + [200092] * count +
                  [1000 + i * i * 37 % 90000 for i in range(1500)])
        with tempfile.TemporaryDirectory() as pictures, tempfile.TemporaryDirectory() as directory:
            paths = []
            for seed in range(3):
                rng = random.Random(seed)
                row = array("f", (rng.gauss(0, 1) for _ in range(width + count)))
                paths.append(str(Path(pictures) / str(seed)))
                with open(paths[-1], "wb") as file:
                    file.write(struct.pack("<5i", 0x31455653, count, count, 1, width))
                    for i in range(count):
                        row[i:i + width].tofile(file)
            self.env.update(TINTERO_GLIMMER_PARALLEL="1", TINTERO_GLIMMER_CHECKPOINT_STEP="2048")
            fifo = FairLock()
            cold = []
            with resident(self.exe, self.cmd, self.env) as engine:
                for path in paths:
                    generate(engine, fifo, [7], 1)  # evict the resident prompt
                    tokens, stats = generate(engine, fifo, prompt, 32, path)
                    self.assertEqual(stats["reused"], 0)
                    cold.append(tokens)
            self.env.update(TINTERO_GLIMMER_ARCHIVE_MIB="2048", TINTERO_PREFIX_PERSIST_DIR=directory,
                            TINTERO_PREFIX_PERSIST_MIB="2048", TINTERO_PREFIX_PERSIST_STEP="1024")
            for steps in ([(0, 0, "none"), (1, 0, "none"), (0, 3968, "ram"), (1, 3968, "ram"), (2, 1920, "ram")],
                          [(1, 3968, "disk"), (0, 3968, "disk")]):
                with resident(self.exe, self.cmd, self.env) as engine:
                    for picture, reused, tier in steps:
                        tokens, stats = generate(engine, fifo, prompt, 32, paths[picture])
                        self.assertEqual((stats["reused"], stats["cache_tier"], tokens), (reused, tier, cold[picture]))

    @unittest.skipIf(os.name == "nt", "parallel mode needs POSIX pipes")
    def test_fall_back_through_all_three_tiers(self):
        # Two resident slots. RAM also holds their prompts, so make room for three.
        with tempfile.TemporaryDirectory() as directory:
            self.env.update(TINTERO_GLIMMER_ARCHIVE_MIB=str(3 * self.prompt_mib() + 10),
                            TINTERO_PREFIX_PERSIST_DIR=directory,
                            TINTERO_PREFIX_PERSIST_MIB="1536", TINTERO_PREFIX_PERSIST_STEP="1024")
            with resident(self.exe, self.cmd, self.env) as engine:
                fifo = FairLock(2)

                def request(token, tier, reused):
                    tokens, stats = generate(engine, fifo, [token] * (self.prefix + 1), 32)
                    self.assertEqual((stats["cache_tier"], stats["reused"]), (tier, reused))
                    return tokens

                reference = request(10, "none", 0)
                self.assertEqual(request(10, "gpu", self.prefix + 1), reference)
                request(20, "none", 0)
                request(30, "none", 0)
                self.assertEqual(request(10, "ram", self.prefix), reference)
                for token in (40, 50, 60, 70):
                    request(token, "none", 0)
                self.assertEqual(request(10, "disk", self.prefix), reference)

    @unittest.skipIf(os.name == "nt", "parallel mode needs POSIX pipes")
    def test_admit_during_prefill_cancel_and_resume(self):
        with subprocess.Popen([self.exe, "--serve", *self.cmd], text=True, env=self.env,
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE) as engine:
            def send(line):
                print(line, file=engine.stdin, flush=True)

            def read():
                fields = engine.stdout.readline().split()
                self.assertTrue(fields)
                self.assertNotEqual(fields[0], "ERR")
                return fields

            try:
                self.assertIn("multi=2", read())
                long = ",".join(["54"] * 4097)
                send("GEN 8 rid=1 " + long)
                progress = read()
                self.assertEqual(progress[:4], ["PP", "1", "1024", "4097"])
                self.assertGreater(float(progress[4]), 0)
                self.assertGreater(float(progress[5]), 0)
                send("GEN 16 rid=2 11,12,13")
                while (line := read())[0] == "PP":
                    pass
                self.assertEqual(line[:2], ["T", "2"])
                send("STOP 1")
                done = {}
                while len(done) != 2:
                    line = read()
                    if line[0] == "DONE":
                        done[line[1]] = line
                self.assertEqual(done["1"][6], "cancel")
                self.assertIn(done["2"][6], ("length", "stop"))
                send("GEN 8 rid=3 " + long)
                while (line := read())[0] != "DONE":
                    pass
                self.assertEqual(line[1], "3")
                self.assertGreaterEqual(int(line[9]), 1024)
            finally:
                if engine.poll() is None:
                    send("QUIT")

    def test_disk_restart_and_append(self):
        with tempfile.TemporaryDirectory() as directory:
            self.env.update(TINTERO_GLIMMER_PARALLEL="1", TINTERO_PREFIX_PERSIST_DIR=directory,
                            TINTERO_PREFIX_PERSIST_MIB="768", TINTERO_PREFIX_PERSIST_STEP="1024")
            ids = [21, 22, 23, 24] * (self.prefix // 4) + [25]
            extended = ids + [31] * 1024
            fifo = FairLock()
            with resident(self.exe, self.cmd, self.env) as engine:
                reference, stats = generate(engine, fifo, ids, 32)
                self.assertEqual(stats["reused"], 0)
            def size():
                return sum(path.stat().st_size for path in Path(directory).iterdir())
            first_size = size()
            with resident(self.exe, self.cmd, self.env) as engine:
                restored, stats = generate(engine, fifo, ids, 32)
                self.assertEqual(stats["reused"], self.prefix)
                self.assertEqual(stats["cache_tier"], "disk")
                self.assertEqual(reference, restored)
                expected, _ = generate(engine, fifo, extended, 32)
            self.assertTrue(first_size < size() < 2 * first_size)
            self.env["TINTERO_GLIMMER_MAX_PREFILL"] = "1"
            with resident(self.exe, self.cmd, self.env) as engine:
                actual, stats = generate(engine, fifo, extended, 32)
                self.assertEqual(stats["reused"], self.prefix + 1024)
                self.assertEqual(expected, actual)
                with self.assertRaisesRegex(ValueError, "prefill limit"):
                    generate(engine, fifo, [99, 98], 1)
