"""CPU checks for the native speculative benchmark protocol and timing."""
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from ik2_spec_sweep import main, measure, references, wave


def server(reply):
    return SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(reply))


class SweepTests(unittest.TestCase):
    def test_interleaved(self):
        p = server("PP 1 1 1\nT 2 7\nT 1 3\nT 2 8\nDONE 2 2 1 0 0 length\n"
                   "T 1 4\nDONE 1 2 1 0 0 length\n")
        args = SimpleNamespace(prompt_offset=0, draft_probe=None, tokens=2, width=8, count=2,
                               draft="mtp", draft_width=5)
        with patch("ik2_spec_sweep.perf_counter", side_effect=range(8)), patch("sys.stdout", new=io.StringIO()) as out:
            measure(p, args, [[12], [13]], 2, [[3, 4], [7, 9]])
        row = json.loads(out.getvalue())
        self.assertEqual(row["draft_width"], 5)
        self.assertEqual(row["pass_number"], 1)
        self.assertEqual(row["mismatches"], [1])
        self.assertEqual(row["ids"], [[3, 4], [7, 8]])
        self.assertEqual(row["aggregate_tok_s"], 4 / 7)
        self.assertEqual(row["median_ttft_ms"], 2500)
        self.assertAlmostEqual(row["median_decode_tok_s"], (1 / 3 + 1 / 4) / 2)
        self.assertIn("rid=2 13", p.stdin.getvalue())

    def test_references(self):
        args = SimpleNamespace(prompt_offset=0, draft_probe=None, tokens=2, width=2, count=2, repeat=1)
        row = dict(width=2, concurrency=1, ids=[[3, 4], [7, 8]], draft=None, tokens=2)
        other = dict(row, concurrency=2, ids=[[3, 5], [7, 9]])
        self.assertEqual(references([row, other], args)[2, 1], other["ids"])
        self.assertEqual(references([dict(row, width=1)], args)[2, 1], row["ids"])
        with self.assertRaises(ValueError):
            references([row], args)

    def test_repeated_references(self):
        args = SimpleNamespace(prompt_offset=0, draft_probe=None, tokens=2, width=2, count=2, repeat=2)
        first = dict(width=1, concurrency=1, ids=[[3, 4], [7, 8]], draft=None, tokens=2)
        second = dict(first, ids=[[3, 5], [7, 8]])
        refs = references([first, second], args)
        self.assertEqual(refs[1, 1], first["ids"])
        self.assertEqual(refs[2, 2], second["ids"])
        self.assertEqual(references([first], args)[2, 2], first["ids"])

        rows = [dict(row, width=2, concurrency=n, pass_number=i)
                for n in (1, 2) for i, row in enumerate((first, second), 1)]
        self.assertEqual(references(reversed(rows), args), refs)
        for invalid in (rows[:-1], rows + [rows[0]], [first, *rows], [first, dict(second, draft="mtp")],
                        [first, second, first], [dict(first, pass_number=2)]):
            with self.subTest(rows=invalid), self.assertRaises(ValueError):
                references(invalid, args)

    def test_second_pass_mismatch(self):
        args = SimpleNamespace(prompt_offset=0, draft_probe=None, tokens=2, width=1, count=1, repeat=2,
                               draft="mtp", draft_width=5)
        first = dict(width=1, concurrency=1, ids=[[3, 4]], draft=None, tokens=2)
        refs = references([first, dict(first, ids=[[3, 5]])], args)
        with patch("sys.stdout", new=io.StringIO()) as out:
            for i in (1, 2):
                p = server("T 3\nT 4\nDONE 2 1 0 0 length\n")
                measure(p, args, [[12]], 1, refs[1, i], i)
        rows = list(map(json.loads, out.getvalue().splitlines()))
        self.assertEqual([(r["pass_number"], r["mismatches"]) for r in rows], [(1, []), (2, [0])])

    def test_probe_and_offset(self):
        argv = ["sweep", "--engine", "test", "--preset", "fake", "--draft", "df2",
                "--draft-probe", "0", "--prompt-offset", "1", "--count", "1", "--tokens", "2"]
        cfg = json.dumps(dict(env={}, args=[], tokenizer="unused"))
        reply = "READY ok\n" + "T 1\n" * 32 + "DONE 32 1 0 0 length\nT 3\nT 4\nDONE 2 1 0 0 length\n"
        with patch("sys.argv", argv), patch("pathlib.Path.read_text", return_value=cfg), \
                patch("ik2_spec_sweep.prompts", return_value=[[11], [12], [13]]), \
                patch("subprocess.Popen") as popen, patch("sys.stdout", new=io.StringIO()) as out:
            p = popen.return_value.__enter__.return_value
            p.stdout, p.stdin = io.StringIO(reply), io.StringIO()
            p.wait.return_value = 0
            main()
        self.assertEqual(popen.call_args.kwargs["env"]["IK2_DRAFT_PROBE"], "0")
        self.assertIn("temperature=0 12\n", p.stdin.getvalue())
        row = json.loads(out.getvalue())
        self.assertEqual((row["draft_probe"], row["prompt_offset"]), (0, 1))
        row["draft"] = None
        with self.assertRaises(ValueError):
            references([row], SimpleNamespace(prompt_offset=0, width=1, count=1, tokens=2, repeat=1))

    def test_single_active_uses_multi_slot_protocol_and_one_warmup(self):
        argv = ["sweep", "--engine", "test", "--preset", "fake", "--width", "8",
                "--single-active", "--count", "1", "--tokens", "2"]
        cfg = json.dumps(dict(env={}, args=[], tokenizer="unused"))
        reply = "READY 32768 multi=8\n" + "T 1 1\n" * 32 + "DONE 1 32 1 0 0 length\n"
        reply += "T 1 3\nT 1 4\nDONE 1 2 1 0 0 length\n"
        with patch("sys.argv", argv), patch("pathlib.Path.read_text", return_value=cfg), \
                patch("ik2_spec_sweep.prompts", return_value=[[11], [12], [13]]), \
                patch("subprocess.Popen") as popen, patch("sys.stdout", new=io.StringIO()) as out:
            p = popen.return_value.__enter__.return_value
            p.stdout, p.stdin = io.StringIO(reply), io.StringIO()
            p.poll.return_value = p.wait.return_value = 0
            main()
        self.assertEqual(popen.call_args.kwargs["env"]["IK2_BATCH"], "8")
        self.assertEqual(p.stdin.getvalue().splitlines(), ["GEN 32 temperature=0 rid=1 13",
                                                           "GEN 2 temperature=0 rid=1 11"])
        row = json.loads(out.getvalue())
        self.assertEqual((row["width"], row["concurrency"], row["ids"]), (8, 1, [[3, 4]]))
        args = SimpleNamespace(width=8, tokens=2, count=1, repeat=1, prompt_offset=0, single_active=True)
        self.assertEqual(references([row], args), {(1, 1): [[3, 4]]})
        with self.assertRaises(ValueError):
            references([row, dict(row, concurrency=2)], args)

    def test_shared_mtp_probe(self):
        argv = ["sweep", "--engine", "test", "--preset", "fake", "--draft", "mtp",
                "--width", "2", "--draft-probe", "3", "--count", "2", "--tokens", "2"]
        cfg = json.dumps(dict(env={}, args=[], tokenizer="unused"))
        def reply(rid, n):
            return f"T {rid} 5\n" * n + f"DONE {rid} {n} 1 0 0 length\n"
        transcript = "READY 4096 multi=2\n" + reply(1, 32) + reply(1, 2) * 2
        transcript += reply(1, 32) + reply(2, 32) + reply(1, 2) + reply(2, 2)
        with patch("sys.argv", argv), patch("pathlib.Path.read_text", return_value=cfg), \
                patch("ik2_spec_sweep.prompts", return_value=[[11], [12]]), \
                patch("subprocess.Popen") as popen, patch("sys.stdout", new=io.StringIO()) as out:
            p = popen.return_value.__enter__.return_value
            p.stdout, p.stdin = io.StringIO(transcript), io.StringIO()
            p.wait.return_value = 0
            main()
        env = popen.call_args.kwargs["env"]
        self.assertEqual((env["IK2_BATCH"], env["IK2_DRAFT_ADAPT"], env["IK2_DRAFT_PROBE"]), ("2", "1", "3"))
        self.assertEqual([json.loads(r)["concurrency"] for r in out.getvalue().splitlines()], [1, 2])

    def test_invalid_probe(self):
        for opts in ([], ["--draft", "df2", "--draft-width", "5"],
                     ["--draft", "df2", "--draft-probe", "-1"]):
            argv = ["sweep", "--engine", "test", "--preset", "fake", "--draft-probe", "2", *opts]
            with self.subTest(opts=opts), patch("sys.argv", argv), patch("sys.stderr", new=io.StringIO()):
                with self.assertRaises(SystemExit) as exc:
                    main()
                self.assertEqual(exc.exception.code, 2)

    def test_single(self):
        p = server("T 3\nT 4\nDONE 2 1 0 0 length\n")
        self.assertEqual(list(wave(p, False, [[5]], 2))[0]["ids"], [3, 4])
        self.assertNotIn("rid=", p.stdin.getvalue())

    def test_reject_invalid_run(self):
        for reply in ("ERR 1 failed\n", "T 2 42\n", "T 1 42\nDONE 1 1 1 0 0 stop\n"):
            with self.subTest(reply=reply), self.assertRaises(RuntimeError):
                list(wave(server(reply), True, [[5]], 2))


if __name__ == "__main__":
    unittest.main()
