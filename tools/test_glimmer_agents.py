import contextlib
import io
import json
import os
import threading
import time
import unittest

from tools.glimmer_agents import FairLock, generate, parse_args, resident, run


class FakeEngine:
    def __init__(self):
        self.lock = threading.Lock()
        self.prompts = []

    def generate(self, prompt, limit, sampling, cancel):
        if not self.lock.acquire(False):
            raise AssertionError("overlapping engine calls")
        try:
            self.prompts.append(prompt.copy())
            yield None  # prefill heartbeat
            time.sleep(0.005)
            yield 41
            self.last = {"generated": 1, "prompt_tokens": len(prompt), "finish": "stop",
                         "reused": 0, "prompt_ms": 2, "decode_ms": 0}
        finally:
            self.lock.release()


class AgentBench(unittest.TestCase):
    def test_limits(self):
        # Five one-token replies exactly fill the context at this input size.
        trace = ["model", "--turns", "5", "--tokens", "1", "--append", "94999"]
        args = parse_args([*trace, "--length", "119999"])
        self.assertEqual(args.context, 500000)
        self.assertTrue(args.needs_limit)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            parse_args([*trace, "--length", "120000"])
        self.assertFalse(parse_args(["model", "--length", "120000", "--turns", "1"]).needs_limit)
        for option in (["--context", "500001"], ["--length", "120001"], ["--context", "4300"], ["--turns", "0"],
                       ["--agents", "0"], ["--append", "120000"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                parse_args(["model", *option])

    def test_same_histories_in_both_modes(self):
        for mode in ("sequential", "concurrent"):
            engine = FakeEngine()
            args = parse_args(["model", "--length", "3", "--append", "1", "--mode", mode])
            with contextlib.redirect_stdout(io.StringIO()) as output:
                summary = run(engine, [[1], [2]], args)
            self.assertCountEqual(engine.prompts, [[i, i, i] for i in (1, 2)] +
                                  [[i, i, i, 41, i] for i in (1, 2)])
            rows = [json.loads(line) for line in output.getvalue().splitlines()]
            self.assertEqual(summary["prefill_tokens"], 16)
            self.assertEqual(summary["generated"], 4)
            self.assertTrue(all(r["first_ms"] >= r["queue_ms"] for r in rows))
            if mode == "sequential":
                self.assertEqual([r["agent"] for r in rows], [0, 0, 1, 1])


@unittest.skipUnless(os.getenv("GLIMMER_TEST_MODEL"), "set GLIMMER_TEST_MODEL for GPU archive tests")
class ArchiveTest(unittest.TestCase):
    def test_restore_eviction_and_prefill_limit(self):
        command = [os.environ["GLIMMER_TEST_MODEL"], "4096"]
        if draft := os.getenv("GLIMMER_TEST_DRAFT"):
            command += [draft, "15"]
        # At 3073 tokens, two snapshots fit with or without a draft, three do not.
        env = dict(os.environ, TINTERO_GLIMMER_PARALLEL="1",
                   TINTERO_GLIMMER_ARCHIVE_MIB="350", TINTERO_GLIMMER_MAX_PREFILL="3073",
                   TINTERO_GLIMMER_REUSE="1", TINTERO_GLIMMER_NO_REUSE="0")
        env.pop("TINTERO_GLIMMER_Q8_KV", None)  # This control uses a 4096-position FP16 allocation.
        env.pop("TINTERO_PREFIX_PERSIST_DIR", None)
        exe = os.getenv("GLIMMER_TEST_EXE", "build/tintero-glimmer")
        with resident(exe, command, env) as engine:
            self.check_archive(engine)

    def check_archive(self, engine):
        fifo = FairLock()

        def request(agent, expected, length=3073):
            tokens, stats = generate(engine, fifo, [agent] * length, 32)
            self.assertEqual(stats["reused"], expected)
            return tokens

        first = request(10, 0)
        request(20, 0)
        self.assertEqual(request(10, 3072), first)
        extended = request(20, 3072, 3080)
        with self.assertRaisesRegex(ValueError, "prefill limit"):
            request(30, 0, 3080)
        self.assertEqual(request(20, 3080, 3080), extended)
        request(30, 0)
        request(40, 0)
        self.assertEqual(request(10, 0), first)
