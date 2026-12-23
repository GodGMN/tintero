import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools import qwen4_four_bench as bench


class Text:
    def encode(self, text, **kwargs):
        return list(text)

    def render(self, messages, **kwargs):
        return messages[0]["content"]


class FourSessions(unittest.TestCase):
    @patch.dict(os.environ, {"TINTERO_QWEN4_RDNA4_ADAPTIVE": "1"})
    @patch.object(bench, "prompts", return_value=[[1]] * 4)
    @patch.object(bench, "StrataEngine")
    def test_adaptive_request_rejects_silent_fallback(self, engine_cls, *_):
        engine = engine_cls.return_value
        engine.info = {}
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(agents=4, k=8, model=root, log=root / "log", engine=root, archive=root,
                                   independent=True, reference=None)
            with self.assertRaisesRegex(RuntimeError, "not enabled by engine"):
                bench.run(args)
        engine.close.assert_called_once()

    def test_stagger_rechecks_cancelled_slot(self):
        serial = {i: [i] * 193 for i in range(4)}
        ids = [[i] for i in range(4)]
        for fail in (False, True):
            def generate(engine, prompt, tokens, first=None, cancel_at=None, *, signal_at=1):
                if first:
                    self.assertEqual(signal_at, 80)
                    first.set()
                count = cancel_at or tokens
                reread = int(fail and prompt == ids[3] and not cancel_at)
                return dict(start=0, events=[1, 2], end=3, reread=reread, tokens=count,
                            ids=prompt * count, finish="cancel" if cancel_at else "length")

            with patch.object(bench, "generate", generate), patch("builtins.print"):
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "agent 3 failed reuse"):
                        bench.staggered(None, ids, serial, 193)
                else:
                    bench.staggered(None, ids, serial, 193)

    def test_cycle_requires_four_serial_checked_inputs(self):
        for n, serial, independent in [(1, True, True), (2, True, True), (4, False, True), (4, True, False)]:
            with self.assertRaisesRegex(ValueError, "--cycle"):
                bench.run(SimpleNamespace(agents=n, serial=serial, independent=independent, cycle=True))

    @patch.object(bench, "prompts", return_value=[[i] for i in range(4)])
    @patch.object(bench, "StrataEngine")
    def test_cycle_checks_solo_after_group(self, engine_cls, *_):
        engine = engine_cls.return_value
        engine.multi = 4
        engine.info = dict(max_prefill=120000, mtp=True, experts_total=1, experts_vram=1)
        engine.last = dict(drafts_accepted=1, drafts_offered=2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(agents=4, k=8, tokens=4, model=root, log=root / "log", engine=root, archive=root,
                                   target=80, independent=True, resume=True, rounds=1, reference=None, vram=None,
                                   cycle=True, serial=True)
            args.log.touch()

            def generate(engine, ids, count):
                with args.log.open("a") as log:
                    log.write("qwen4 verify: gpu_batch_width=4 total_tokens=8 rdna4=1\n")
                return dict(start=0, events=[1, 2], end=3, reread=0, tokens=count, ids=ids * count)

            with patch.object(bench, "generate", generate), patch("builtins.print") as output:
                bench.run(args)
            records = [json.loads(c.args[0]) for c in output.call_args_list]
            self.assertEqual([(r["solo"], r["trial"]) for r in records if "solo" in r],
                             [("before", -1), ("before", 0), ("after", -1), ("after", 0)])
            self.assertEqual(1, engine_cls.call_count)
            self.assertEqual(1, engine.close.call_count)

    @patch("builtins.print")
    @patch.object(bench, "prompts", return_value=[[1]] * 4)
    @patch.object(bench, "StrataEngine")
    def test_reference_is_checked_with_and_without_serial(self, engine_cls, *_):
        engine = engine_cls.return_value
        engine.multi = 4
        engine.info = dict(max_prefill=120000, mtp=True, experts_total=1, experts_vram=1)
        engine.last = dict(drafts_accepted=1, drafts_offered=2)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = SimpleNamespace(agents=4, k=8, tokens=4, model=root, log=root / "log", engine=root, archive=root,
                                   target=80, independent=True, resume=True, rounds=1, reference=root / "baseline")
            args.vram = None
            args.log.touch()
            args.reference.touch()

            def generate(engine, ids, count):
                with args.log.open("a") as log:
                    log.write("qwen4 verify: gpu_batch_width=4 total_tokens=8 rdna4=1\n")
                return dict(start=0, events=[1, 2], end=3, reread=0, tokens=count, ids=[1] * count)

            with patch.object(bench, "generate", generate), patch.object(bench, "load_reference",
                                                                          return_value={0: ("wrong", 1, 2)}):
                for args.serial in (False, True):
                    with self.assertRaisesRegex(RuntimeError, "agent 0 output or MTP counts"):
                        bench.run(args)

    def test_reference_checks_drafts_and_agent_identity(self):
        header = json.dumps(dict(independent=True, mtp_steps="3"))
        rows = [dict(agent=i, tokens=513, serial_match=True, digest=str(i), accepted=8, offered=10)
                for i in range(4)]
        def trial():
            return json.dumps(dict(turn=0, k=256, rows=rows))

        first = trial()
        lines = [header, '{"turn": -1}', first]
        rows.reverse()
        self.assertEqual(bench.load_reference(lines, 256, 513, True, "3"), bench.trial_signature(rows))
        for change in (dict(accepted=7), dict(offered=11), dict(digest="bad"), dict(agent=1), dict(serial_match=False)):
            original = rows[0]
            rows[0] = dict(original, **change)
            with self.assertRaises(ValueError):
                bench.load_reference(lines + [trial()], 256, 513, True, "3")
            rows[0] = original
        for args in [(32, 513, True, "3"), (256, 129, True, "3"), (256, 513, False, "3"), (256, 513, True, "2")]:
            with self.assertRaises(ValueError):
                bench.load_reference(lines, *args)
        with self.assertRaises(ValueError):
            bench.load_reference(lines[:2], 256, 513, True, "3")

    def test_smaller_widths_use_the_same_reference_tasks(self):
        rows = [dict(agent=i, tokens=513, serial_match=True, digest=str(i), accepted=8, offered=10)
                for i in range(4)]
        for agents in (1, 2):
            for width in (agents, 4):
                lines = [json.dumps(dict(independent=True, mtp_steps="3", agents=width)),
                         json.dumps(dict(turn=0, k=256, rows=rows[:width]))]
                self.assertEqual(bench.load_reference(lines, 256, 513, True, "3", agents),
                                 bench.trial_signature(rows[:agents], agents))
        with self.assertRaisesRegex(ValueError, "does not cover"):
            bench.load_reference([json.dumps(dict(independent=True, mtp_steps="3", agents=1))],
                                 256, 513, True, "3", 2)

    def test_active_width_and_overlap(self):
        rows = [dict(tokens=81, read=0, end=2, events=[1]) for _ in range(2)]
        bench.validate_trial(rows[:1], 81, [], False, True, [], 1)
        bench.validate_trial(rows, 81, [b"2"], True, True, [b"2"], 2)
        for widths, overlap, grouped in (([], True, [b"2"]), ([b"2"], False, [b"2"]), ([b"2"], True, [])):
            with self.assertRaises(RuntimeError):
                bench.validate_trial(rows, 81, widths, overlap, True, grouped, 2)
        self.assertTrue(bench.meets_target(rows[:1], 80, 1))
        self.assertTrue(bench.meets_target(rows, 80, 2))
        self.assertFalse(bench.meets_target(rows[:1], 80, 2))

    def test_long_branches(self):
        size = 256 * 1024
        with patch.object(bench, "gguf_frontend", return_value=(Text(), Text())):
            prompts = bench.prompts(None, size)
        self.assertEqual(len(prompts), 4)
        self.assertEqual(len(set(tuple(p[-2048:]) for p in prompts)), 4)
        for p in prompts:
            self.assertEqual(len(p), size)
            self.assertEqual(p[:-2048], prompts[0][:-2048])
        for k in (8, 32, 64, 120, 256):
            last = 0
            for end in bench.stages(k * 1024):
                self.assertLessEqual(end - max(last - 2048, 0), 120000)
                last = end
            self.assertEqual(last, k * 1024)

    def test_independent_inputs(self):
        with patch.object(bench, "gguf_frontend", return_value=(Text(), Text())):
            prompts = bench.prompts(None, 262144, independent=True)
        for start in (0, 110592, 221184):
            self.assertEqual(len({tuple(p[start:start + 2048]) for p in prompts}), 4)
        self.assertTrue(all(len(p) == 262144 for p in prompts))

    def test_batch_ple_stats(self):
        self.assertIsNone(bench.ple_summary(b"no PLE stats"))
        trace = (b"qwen4 batch PLE: queued=0 rows=96 device_hits=0 gather_us=1050.00\n"
                 b"qwen4 batch PLE: queued=1 rows=192 device_hits=160 gather_us=10.25\n")
        self.assertEqual(bench.ple_summary(trace), dict(batches=2, queued=1, rows=288,
                                                       device_hits=160, host_gather_ms=1.06))

    def test_target_uses_slowest_unrounded_rate(self):
        rows = [dict(tokens=81, end=2, events=[1]) for _ in range(4)]
        self.assertTrue(bench.meets_target(rows, 80))
        self.assertFalse(bench.meets_target(rows[:3], 80))
        rows[0]["end"] = 2.00001
        rows[1]["end"] = 1.5
        self.assertFalse(bench.meets_target(rows, 80))

    def test_warm_trial(self):
        rows = [dict(read=0, tokens=257) for _ in range(4)]
        bench.validate_trial(rows, 257, [b"3", b"4"], True)
        for bad, widths, overlap in [(rows[:3], [b"4"], True), (rows, [b"2"], True),
                                     (rows, [b"4"], False), (rows[:3] + [dict(read=1, tokens=257)], [b"4"], True),
                                     (rows[:3] + [dict(read=0, tokens=77)], [b"4"], True)]:
            with self.assertRaises(RuntimeError):
                bench.validate_trial(bad, 257, widths, overlap)

    def test_grouped_verify_must_reach_four(self):
        rows = [dict(read=0, tokens=513) for _ in range(4)]
        bench.validate_trial(rows, 513, [b"4"], True, True, [b"4", b"2"])
        with self.assertRaisesRegex(RuntimeError, "never used"):
            bench.validate_trial(rows, 513, [b"4"], True, True, [b"3"])

    def test_serial_mismatch_fails_the_trial(self):
        rows = [dict(read=0, tokens=513, serial_match=True) for _ in range(4)]
        rows[2].update(agent=2, serial_match=False, first_difference=497)
        with self.assertRaisesRegex(RuntimeError, "agent 2 differs from serial at token 497"):
            bench.validate_trial(rows, 513, [b"4"], True)

    def test_shared_head_counts_only_eligible_groups(self):
        trace = b"".join(b"qwen4 verify: gpu_batch_width=4 total_tokens=%d rdna4=1\n" % n
                         for n in (11, 12, 13, 14, 15, 16, 16))
        bench.check_shared_head(trace, {12: 1, 15: 1, 16: 2})
        for observed in ({}, {12: 1, 15: 1, 16: 1}, {12: 1, 14: 1, 15: 1, 16: 2}):
            with self.assertRaisesRegex(RuntimeError, "dispatch mismatch"):
                bench.check_shared_head(trace, observed)
