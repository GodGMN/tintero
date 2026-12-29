"""CPU protocol and archive-snapshot failures for the Mini checkpoint GPU regression."""

import io
import os
import struct
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from ik2_checkpoint_resume import VOCAB, committed, exchange, logits_hash, parse_done, parse_progress


class CancelledExtension(unittest.TestCase):
    prompt = tuple(range(7670))
    progress = ("PP 3072 7670 120.0 7142.0 2048", "PP 4096 7670 305.0 7411.0 2048")
    minimal_done = "DONE 0 7670 391.0 0.0 cancel 0 0 2048"
    done = "DONE 0 7670 391.0 0.0 cancel 0 0 2048 12 23 5.5 0.0"

    def replay(self, *lines, interrupt=True):
        worker = SimpleNamespace(stdin=io.StringIO(),
                                 stdout=iter(["INFO engine=ik2 model=Inkling-2",
                                              "READY 16384 stop", *lines]))
        result = exchange(worker, self.prompt, 2048, interrupt)
        return result, worker.stdin.getvalue().splitlines()[1:]

    def test_wait_for_new_mark_and_send_stop_only_once(self):
        result, commands = self.replay(*self.progress, "PP 5120 7670 460.0 7120.0 2048", self.done)
        self.assertEqual(commands, ["STOP", "QUIT"])
        self.assertEqual(result["progress"], [3072, 4096, 5120])
        self.assertEqual((result["stop_at"], result["reused"]), (4096, 2048))

    def test_stop_at_first_report_after_mark(self):
        result, commands = self.replay("PP 5120 7670 460.0 7120.0 2048", self.done)
        self.assertEqual(commands, ["STOP", "QUIT"])
        self.assertEqual(result["stop_at"], 5120)

    def test_done_accepts_optional_trailing_fields(self):
        self.assertEqual(parse_done(self.minimal_done)["reused"], 2048)
        self.assertEqual(parse_done(self.minimal_done)["trailing"], [])
        parsed = parse_done(self.done)
        self.assertEqual((parsed["reason"], parsed["reused"]),
                         ("cancel", 2048))
        self.assertEqual(parsed["trailing"], ["12", "23", "5.5", "0.0"])
        tagged = parse_done(self.done + " shared=2 tier=ram")
        self.assertEqual((tagged["reason"], tagged["reused"]), ("cancel", 2048))

    def test_done_and_progress_reject_malformed_lines(self):
        for line in ("DONE 0 7670 391.0 0.0 cancel 0 0", "DONE 0 7670 391 0 cancel 0 x 2048",
                     "DONE 0 0 0 0 cancel 0 0 0", "DONE 0 7670 0 0 unknown 0 0 2048",
                     "END 0 7670 391.0 0.0 cancel 0 0 2048"):
            with self.subTest(line=line), self.assertRaises(RuntimeError):
                parse_done(line)
        pos, total, used = parse_progress("PP 3072 7670 120.0 7142.0 2048 99")
        self.assertEqual((pos, total, used), (3072, 7670, 2048))
        for line in ("PP 3072 7670 120.0 7142.0", "PP 3072 x 120.0 7142.0 2048"):
            with self.subTest(line=line), self.assertRaises(RuntimeError):
                parse_progress(line)

    def test_cancel_does_not_certify_an_unproven_progress_bound(self):
        # A STOP arriving during the last prefill chunk can let that chunk finish
        # and emit PP == prompt length before the worker cancels.
        lines = [*self.progress, "PP 5120 7670 460.0 7120.0 2048",
                 "PP 6144 7670 600.0 7100.0 2048", "PP 7168 7670 700.0 7100.0 2048",
                 "PP 7670 7670 900.0 7100.0 2048", self.done]
        result, commands = self.replay(*lines)
        self.assertEqual(commands, ["STOP", "QUIT"])
        self.assertEqual((result["stop_at"], result["progress"][-1]), (4096, 7670))

    def test_spurious_cancel_and_wrong_prefix_are_rejected(self):
        for lines in ([self.progress[0], self.done],
                      [*self.progress, "DONE 0 7670 400.0 0.0 cancel 0 0 4096 0 0 0 0 0"],
                      ["PP 4096 7670 128.0 7000.0 0", self.done],
                      [*self.progress, self.progress[0], self.done],
                      ["PP 7670 7670 1024 5200 2048", self.done],
                      [*self.progress, "T 41", "DONE 1 7670 445.0 0.0 cancel 0 0 2048 0 0 0 0 0"],
                      [*self.progress, "DONE 0 7670 391.0 0.0 cancel 0 0"]):
            with self.subTest(lines=lines), self.assertRaises(RuntimeError):
                self.replay(*lines)

    def test_invalid_finite_counts_and_progress(self):
        for line in ("DONE 0 7670 nan 1 cancel 0 0 2048", "DONE 0 7670 1 1 cancel 3 2 2048",
                     "DONE 0 7670 1 1 cancel 0 0 -1"):
            with self.subTest(line=line), self.assertRaises(RuntimeError):
                parse_done(line)
        with self.assertRaises(RuntimeError):
            parse_progress("PP 3072 7670 1 inf 2048")

    def test_ordinary_reply_requires_full_prefill_and_in_range_tokens(self):
        for last, token in (("PP 5120 7670 460.0 7120.0 2048", 5),
                            ("PP 7670 7670 900.0 7100.0 2048", -1),
                            ("PP 7670 7670 900.0 7100.0 2048", 200058)):
            with self.subTest(last=last, token=token), self.assertRaises(RuntimeError):
                self.replay(*self.progress, last, *([f"T {token}"] * 8),
                            "DONE 8 7670 1024.0 90.0 length 0 0 2048", interrupt=False)

    def test_complete_recovery(self):
        result, commands = self.replay(
            *self.progress, "PP 7670 7670 1024.0 5200.0 2048",
            *(f"T {n}" for n in range(8)),
            "DONE 8 7670 1024.0 90.0 length 0 0 2048 12 23 5.5 0.0",
            interrupt=False)
        self.assertEqual(commands, ["QUIT"])
        self.assertIsNone(result["stop_at"])
        self.assertEqual(result["output"], list(range(8)))
        self.assertEqual(result["reason"], "length")


class ArchiveSnapshot(unittest.TestCase):
    def test_logits_require_complete_nonconstant_finite_row_and_greedy_winner(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "last.f32"
            tail = bytes(4 * (VOCAB - 1))
            for first in (b"", struct.pack("<f", 0), struct.pack("<f", float("inf")),
                          struct.pack("<f", -1)):
                path.write_bytes(first + tail)
                with self.assertRaises(RuntimeError):
                    logits_hash(path, 0)
            path.write_bytes(struct.pack("<f", 1) + tail)
            self.assertEqual(len(logits_hash(path, 0)), 64)

    def test_content_snapshot_ignores_mtime_and_detects_byte_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            disk = Path(tmp)
            path = disk / "tintero-archive-v1-0123456789abcdef.bin"
            path.write_bytes(b"abc")
            before = committed(disk)
            self.assertEqual(len(before), 1)
            os.utime(path, (1_000_000_000, 1_000_000_000))
            self.assertEqual(committed(disk), before)
            # Same size and metadata, one different byte: bytes still differ.
            path.write_bytes(b"abd")
            after = committed(disk)
            self.assertNotEqual(after, before)
            self.assertEqual(after[0]["size"], before[0]["size"])
            # A newly appended segment is a byte change too.
            path.write_bytes(b"abddef")
            self.assertNotEqual(committed(disk), after)
            for name in ("unfinished.bin.pending", "stray.tmp"):
                (disk / name).write_bytes(b"pending")
                with self.assertRaises(RuntimeError):
                    committed(disk)
                (disk / name).unlink()


if __name__ == "__main__":
    unittest.main()
