import argparse
import io
import json
import pathlib
import struct
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import qwen4_mtp_bench as bench


class FeatureMeasurements(unittest.TestCase):
    def test_graph_control(self):
        for candidate in (False, True):
            env = bench.feature_env(["chain"], candidate)
            self.assertEqual(env["TINTERO_QWEN4_MTP_GRAPH"], "1")
            self.assertEqual(env["TINTERO_QWEN4_MTP_FIXED_CHAIN"], str(int(candidate)))
        self.assertEqual(set(bench.feature_env(list(bench.FEATURES), False).values()), {"0"})

    def test_depth_and_fallbacks(self):
        row, = bench.depth_metrics("qwen4 MTP depth: requested=3 rounds=2 offered=4 accepted=3 draft_ms=2 verify_ms=9")
        self.assertEqual(row["acceptance"], .75)
        graph = "resident MTP graph: 10 launches, 2 first launches, 8 replays"
        with self.assertRaises(RuntimeError):
            bench.check_work(graph, ["chain"])
        with self.assertRaises(RuntimeError):
            bench.check_work(graph.replace("8 replays", "0 replays"), ["graph"])
        work = bench.check_work(graph + "\nMTP work: fixed_chains=5 fixed_steps=15 direct_picks=7", ["chain", "graph", "direct"])
        self.assertEqual(work["steps"], 15)


    def test_halo_candidates(self):
        for candidate in (False, True):
            env = bench.feature_env(["hybrid"], candidate)
            self.assertEqual(env["TINTERO_QWEN4_MTP_GRAPH"], "1")
            self.assertEqual(env["TINTERO_QWEN4_MTP_HYBRID"], str(int(candidate)))
            self.assertEqual(env["TINTERO_QWEN4_MTP_FIXED_CHAIN"], "0")
        for feature in ("hybrid", "suffix", "iq3"):
            with self.assertRaises(RuntimeError):
                bench.check_work("", [feature])
        paths = "MTP paths: suffix_skips=2 hybrid_tails=3 hybrid_stops=5 iq3_dispatches=42"
        self.assertEqual(bench.check_work(paths, ["suffix", "hybrid", "iq3"])["hybrid_tails"], 3)


class RepositorySuite(unittest.TestCase):
    class Tokenizer:
        def encode(self, text, **kwargs):
            return list(text.encode())

        def decode(self, tokens):
            return bytes(tokens).decode()

    class Template:
        def render(self, messages, **kwargs):
            return messages[-2]["content"] + messages[-1]["content"] + "<think>"

        def opens_thinking(self, text):
            return text.endswith("<think>")

    def test_budgets_and_revisions(self):
        budgets = [4096, 16384, 32768, 65536, 131072]
        with patch.object(bench, "bench_frontend", return_value=(self.Tokenizer(), self.Template())):
            cases = list(bench.repository_prompts(None, budgets, 512))
        self.assertEqual(len(cases), 20)
        for i, (name, ids, expected) in enumerate(cases):
            self.assertEqual(len(ids) + 512, budgets[i // 4])
            if i % 4:
                self.assertIn(cases[i - 1][2].encode(), bytes(ids))
                self.assertGreater(bench.first_mismatch(cases[i - 1][1], ids), len(ids) // 2)
            else:
                self.assertIn(b"inteval", bytes(ids))

    def test_useful_code_after_thinking(self):
        tokenizer = self.Tokenizer()
        for _, _, _, _, expected in bench.repository_tasks():
            prefix = expected + "</think>\n```cpp\n"
            tokens = tokenizer.encode(prefix + expected + "\n```<|im_end|>")
            arrivals = list(range(1, len(tokens) + 1))
            self.assertEqual(bench.repository_delivery(tokenizer, tokens, arrivals, expected),
                             dict(repo_correct=True, useful_code_ms=len(prefix + expected)))
            self.assertFalse(bench.repository_delivery(tokenizer, tokens, arrivals, "wrong")["repo_correct"])


class DraftWarmup(unittest.TestCase):
    def test_reads_distinguish_zero_from_missing(self):
        with patch.object(bench.sys, "platform", "linux"):
            for value, expected in [("rchar: 333\nread_bytes: 4096\n", 4096),
                                    ("read_bytes: 0", 0), ("rchar: 100", None), ("read_bytes: ?", None)]:
                with patch.object(pathlib.Path, "read_text", return_value=value):
                    self.assertEqual(bench.storage_read_bytes(99), expected)
            with patch.object(pathlib.Path, "read_text", side_effect=PermissionError):
                self.assertIsNone(bench.storage_read_bytes(99))

    def test_expert_profile_is_isolated_across_processes(self):
        with tempfile.TemporaryDirectory() as tmp:
            profile = pathlib.Path(tmp) / "profile"
            data = struct.pack("=6I", 0x54494550, 1, 1, 2, 17, 29)
            profile.write_bytes(data)
            snapshot = bench.read_expert_profile(profile)
            for _ in range(2):
                env = {}
                with patch.object(bench.subprocess, "Popen"), bench.benchmark_process([], env, snapshot):
                    private = pathlib.Path(env["TINTERO_QWEN4_EXPERT_PROFILE"])
                    self.assertEqual(private.read_bytes(), data)
                    private.write_bytes(b"engine update")
                self.assertFalse(private.exists())
                self.assertEqual(profile.read_bytes(), data)
            for invalid in [data[:-1], data[1:], b"bad", bytes(len(data))]:
                profile.write_bytes(invalid)
                with self.assertRaises(argparse.ArgumentTypeError):
                    bench.read_expert_profile(profile)

    def test_prime_starts_fresh_processes_and_keeps_measured_repeats(self):
        def process(*args, env, **kwargs):
            self.assertEqual(env["TINTERO_QWEN4_EXPERT_PROFILE"], "0")
            proc = MagicMock(pid=123)
            proc.__enter__.return_value = proc
            proc.wait.return_value = 0
            proc.stdout = io.StringIO("INFO mtp=1\nREADY\n")
            policy = 0 if env["TINTERO_QWEN4_SERIAL_VERIFY"] == "1" else int(env["TINTERO_QWEN4_MTP_STEPS"])
            proc.requests = [policy]
            processes.append(proc.requests)
            return proc

        def generate(proc, prompt, *args, **kwargs):
            proc.requests.append(prompt)
            return dict(tokens=[1, 2, 3], generated=3, finish="length", offered=int(proc.requests[0] > 0),
                        prompt_ms=2, decode_ms=3)

        processes = []
        output = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp:
            prompt = pathlib.Path(tmp) / "prompt"
            prompt.write_text("6,7")
            argv = ["bench", "engine", "model", str(prompt), "--steps", "3", "5",
                    "--repeat", "2", "--serial-verify", "--prime-drafts"]
            with patch.object(sys, "argv", argv), patch.object(sys, "stdout", output), \
                 patch.object(sys, "stderr", io.StringIO()), patch.object(bench.subprocess, "Popen", process), \
                 patch.object(bench, "generate", generate), patch.object(bench, "storage_read_bytes", side_effect=[100, 4196] * 8):
                self.assertEqual(bench.main(), 0)
        self.assertEqual(processes, [[0, "6,7", "6,7"], [3, "6,7"], [5, "6,7"],
                                     [3, "6,7", "6,7"], [5, "6,7", "6,7"]])
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual([x["steps"] for x in rows], [0, 0, 3, 3, 5, 5])
        self.assertTrue(all(not x["expert_profile_supplied"] for x in rows))
        self.assertTrue(all(0 <= x["startup_ms"] <= x["process_elapsed_ms"] for x in rows))
        self.assertTrue(all(x["storage_read_bytes"] == 4096 for x in rows))


class CodingComparison(unittest.TestCase):
    def compare(self, *options, times=(5, 3, 4), change="", prime=False):
        self.launches = []
        self.requests = []

        def process(*args, env, **kwargs):
            proc = MagicMock(pid=123)
            proc.__enter__.return_value = proc
            proc.wait.return_value = 0
            serial = env["TINTERO_QWEN4_SERIAL_VERIFY"] == "1"
            index = len(self.launches) - (3 if prime else 1)
            ms = times[index] if index >= 0 else 10
            reply = f"T 10\nT 5\nT 20\nDONE 3 1 4 {ms} length 0 {int(not serial)} 0 15 16 1.5 0.0\n"
            if index == 1 and change:
                reply = reply.replace(*change)
            proc.stdout = io.StringIO("INFO mtp=1 suffix_limit=15 experts_vram=7000 experts_ram=3240 experts_disk=0\nREADY\n" + reply * 4)
            self.launches.append(env)
            self.requests.append(proc.stdin.write)
            return proc

        output, log = io.StringIO(), io.StringIO()
        argv = ["bench", "engine", "model", "--coding-ab", "--code-suite", "--length", "3",
                "--seed", "307", *options]
        if prime:
            argv.append("--prime-drafts")
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", output), patch.object(sys, "stderr", log), \
             patch.object(bench.subprocess, "Popen", process), patch.object(bench, "storage_read_bytes", return_value=0), \
             patch.object(bench, "code_prompts", return_value={"rust": [1], "cpp": [2]}):
            status = bench.main()
        self.rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.summaries = [json.loads(line.split(" ", 1)[1]) for line in log.getvalue().splitlines()
                          if line.startswith("CODING_AB ")]
        return status

    def test_preset_order_isolated_warmups_and_expert_traffic(self):
        self.assertEqual(self.compare("--steps", "4", prime=True), 0)
        self.assertEqual([x["TINTERO_QWEN4_MTP_STEPS"] for x in self.launches], ["1", "5", "4", "5", "4", "5"])
        self.assertEqual(self.launches[0]["TINTERO_QWEN4_SERIAL_VERIFY"], "1")
        self.assertEqual(self.launches[-3], self.launches[-1])
        for env, calls in zip(self.launches, self.requests):
            self.assertEqual(env["TINTERO_QWEN4_PREFIX"], "1")
            self.assertEqual(env["TINTERO_PREFIX_PERSIST_DIR"], "")
            self.assertTrue(pathlib.Path(env["TINTERO_QWEN4_DRAFT_VOCAB_FILE"]).is_file())
            self.assertEqual(calls.call_args_list[0].args[0], "GEN 3 temperature=1 top_k=20 top_p=0.95 seed=307 1\n")
        self.assertEqual([row["arm"] for row in self.rows[::4]], ["serial", "before", "candidate", "after"])
        self.assertEqual(self.rows[-1]["experts_vram"], 7000)
        self.assertEqual(self.rows[-1]["experts_disk"], 0)
        self.assertEqual(self.rows[-1]["hits"], 15)
        self.assertEqual(self.rows[-1]["upload_mib"], 1.5)
        self.assertEqual([s["repeat"] for s in self.summaries], [0, 1])
        for s in self.summaries:
            self.assertEqual(s["samples"], 2)
            self.assertEqual(s["pooled_tok_s"], [400, 2000 / 3, 500])
            self.assertTrue(s["faster_decode_than_both"])
            self.assertAlmostEqual(s["control_drift_pct"], 25)
            self.assertAlmostEqual(s["decode_vs_faster_control_pct"], 100 / 3)

    def test_pooled_throughput_weights_time_and_excludes_first_tokens(self):
        rows = [("rust", 0, dict(generated=3, decode_ms=5, tok_s=400, reused=0)),
                ("cpp", 0, dict(generated=4, decode_ms=15, tok_s=200, reused=0))]
        log = io.StringIO()
        with patch.object(sys, "stderr", log):
            self.assertTrue(bench.report_comparison([rows] * 3, {"rust", "cpp"}))
        summary = json.loads(log.getvalue().split(" ", 1)[1])
        self.assertEqual(summary["pooled_tok_s"], [250] * 3)
        self.assertEqual(summary["median_tok_s"], [300] * 3)
        self.assertFalse(summary["faster_decode_than_both"])

    def test_only_candidate_uses_the_wider_suffix(self):
        self.assertEqual(self.compare("--suffix-cap", "15"), 0)
        self.assertEqual([row["suffix_cap"] for row in self.rows[::4]], [7, 7, 15, 7])
        self.assertEqual([env["TINTERO_QWEN4_SUFFIX_MAX_EXTRA"] for env in self.launches], ["6", "6", "14", "6"])

    def test_drift_is_not_a_win(self):
        self.assertEqual(self.compare("--min-p", "0.8", times=(5, 4, 3)), 0)
        self.assertEqual([e["TINTERO_QWEN4_MTP_MIN_P"] for e in self.launches[1:]], ["0.75", "0.8", "0.75"])
        self.assertFalse(self.summaries[0]["faster_decode_than_both"])

    def test_falling_controls_use_the_first_as_the_faster_baseline(self):
        self.assertEqual(self.compare("--steps", "4", times=(3, 4, 5)), 0)
        self.assertAlmostEqual(self.summaries[0]["control_drift_pct"], -40)
        self.assertAlmostEqual(self.summaries[0]["decode_vs_faster_control_pct"], -25)

    def test_invalid_comparisons_have_no_summary(self):
        for change in (("T 5", "T 6"), ("length", "stop"), ("0 15 16", "1 15 16"), ("4 3 length", "4 0 length")):
            with self.subTest(change=change):
                self.assertEqual(self.compare("--steps", "3", change=change), 1)
                self.assertFalse(self.summaries)

    def test_invalid_engine_timings_are_never_written_as_json(self):
        for value in ("nan", "inf", "-1"):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, "invalid timing"):
                self.compare("--steps", "4", change=("4 3 length", f"4 {value} length"))

    def test_faster_decode_can_still_deliver_an_edit_later(self):
        runs = [[("edit", 0, dict(generated=3, decode_ms=ms, tok_s=2000 / ms, reused=0,
                                  edit_file_ms=delivery, edit_file_present=True))]
                for ms, delivery in ((5, 10), (4, 12), (6, 11))]
        log = io.StringIO()
        with patch.object(sys, "stderr", log):
            self.assertTrue(bench.report_comparison(runs, set()))
            summary = json.loads(log.getvalue().split(" ", 1)[1])
            self.assertTrue(summary["faster_decode_than_both"])
            self.assertFalse(summary["faster_edit_than_both"])
            runs[1][0][2]["edit_file_present"] = False
            self.assertFalse(bench.report_comparison(runs, set()))

    def test_one_change_only(self):
        for options in ([], ["--steps", "5"], ["--steps", "2", "3"], ["--steps", "3", "--min-p", "0.6"],
                        ["--dflash", "external"]):
            with self.subTest(options=options), self.assertRaises(SystemExit):
                self.compare(*options)
            self.assertFalse(self.launches)


class ChatDelivery(unittest.TestCase):
    tokenizer = SimpleNamespace(encode=lambda text, parse_special: [10 if text == "</think>" else 20])

    def test_code_suite_reports_delivery_only_for_chat(self):
        def process(*args, env, **kwargs):
            proc = MagicMock(pid=123)
            proc.__enter__.return_value = proc
            proc.wait.return_value = 0
            offered = int(env["TINTERO_QWEN4_SERIAL_VERIFY"] != "1")
            reply = f"T 10\nT 5\nT 20\nDONE 3 1 4 5 stop 0 {offered} 0\n"
            proc.stdout = io.StringIO("INFO mtp=1\nREADY\n" + reply * 2)
            return proc

        output = io.StringIO()
        argv = ["bench", "engine", "model", "--steps", "5", "--code-suite", "--repeat", "1", "--serial-verify"]
        with patch.object(sys, "argv", argv), patch.object(sys, "stdout", output), \
             patch.object(bench.subprocess, "Popen", process), patch.object(bench, "storage_read_bytes", return_value=0), \
             patch.object(bench, "code_prompts", return_value={"rust": [1], "go": [2]}), \
             patch.object(bench, "bench_frontend", return_value=(self.tokenizer, None)):
            self.assertEqual(bench.main(), 0)
        rows = [json.loads(line) for line in output.getvalue().splitlines()]
        self.assertEqual(len(rows), 4)
        for row in rows:
            if row["prompt"] == "code-go":
                self.assertTrue(row["answer_complete"])
                self.assertEqual(row["answer_tokens"], 1)
            else:
                self.assertNotIn("answer_complete", row)

    def test_reasoning_only_and_empty_answers(self):
        for tokens in ([1, 2], [1, 10], [10, 20]):
            r = bench.chat_delivery(self.tokenizer, tokens, [8, 10], "stop")
            self.assertEqual(r["think_closed"], 10 in tokens)
            self.assertFalse(r["answer_complete"])
            self.assertEqual(r["answer_tokens"], 0)
            self.assertIsNone(r["answer_first_ms"])
            self.assertIsNone(r["answer_tok_s"])

    def test_time_from_end_of_reasoning_excludes_stop_marker(self):
        r = bench.chat_delivery(self.tokenizer, [1, 10, 2, 3, 20], [70, 90, 93, 100, 110], "stop")
        self.assertEqual(r, dict(think_closed=True, answer_complete=True, answer_tokens=2,
                                 answer_first_ms=93, answer_ms=10, answer_tok_s=200))

    def test_partial_answer_and_same_time_arrivals(self):
        r = bench.chat_delivery(self.tokenizer, [10, 5], [30, 30], "length")
        self.assertEqual(r["answer_tokens"], 1)
        self.assertFalse(r["answer_complete"])
        self.assertIsNone(r["answer_tok_s"])


class EditChecks(unittest.TestCase):
    revised = bench.EDIT_SOURCE.replace("threshold", "cutoff")

    def test_chat_requires_answer_after_thinking(self):
        for text in (self.revised, self.revised + "</think>Done.", "</think>" + bench.EDIT_SOURCE,
                     "</think>" + self.revised[:-30]):
            self.assertFalse(bench.edit_metrics(text, None)["edit_file_present"])
        for text in ("</think>\n```python\n" + self.revised + "```",
                     "</think>" + self.revised.rstrip() + "<|im_end|>"):
            self.assertTrue(bench.edit_metrics(text, None)["edit_file_present"])

    def test_delivery_matches_final_file_across_token_boundaries(self):
        tok = SimpleNamespace(decode="".join)
        tokens = ["reason</think>\n", self.revised.rstrip().replace("\n", "\r\n"), "\n", "Done."]
        result = bench.edit_delivery(tok, tokens, None, [10, 25, 30, 55])
        self.assertEqual(result, dict(edit_file_present=True, edit_file_tokens=2,
                                      edit_file_ms=25, edit_tail_tokens=2, edit_tail_ms=30))
        tokens[2] = " changed\n"
        invalid = bench.edit_delivery(tok, tokens, None, [10, 25, 30, 55])
        self.assertFalse(invalid["edit_file_present"])
        self.assertTrue(all(v is None for k, v in invalid.items() if k != "edit_file_present"))

    def test_delivery_includes_prompt_latency_and_preserves_output(self):
        proc = SimpleNamespace(stdin=io.StringIO(), stdout=io.StringIO(
            "PP 1 1 8 125 0\nT 0\nT 1\nDONE 2 1 8 4 length 0 1 0\n"))
        arrivals = []
        with patch.object(bench.time, "perf_counter_ns", side_effect=[1000000, 9000000, 13000000]):
            result = bench.generate(proc, "42", 2, True, 42, arrivals=arrivals)
        self.assertEqual(result["tokens"], [0, 1])
        self.assertEqual(result["tok_s"], 250)
        prefix = self.revised[:80]
        parts = [self.revised[80:-10], self.revised[-10:] + "extra"]
        tok = SimpleNamespace(decode=lambda ids: "".join(parts[i] for i in ids))
        delivery = bench.edit_delivery(tok, result["tokens"], prefix, arrivals)
        self.assertEqual(delivery["edit_file_ms"], 12)
        self.assertEqual(delivery["edit_tail_tokens"], 0)

    def test_paired_rename_requires_both_edits(self):
        tok = SimpleNamespace(encode=lambda text: list(text.encode()), decode=bytes.decode)
        prefix = bench.EDIT_SOURCE.partition("def summarize")[0]
        with patch.object(bench, "bench_frontend", return_value=(tok, None)):
            ids = bench.edit_prompt(None, 8192, prefix=prefix, edits=bench.PAIRED_EDIT)
        self.assertIn(b"rename threshold to max_batch_size and totals to counts_by_name", bytes(ids))
        self.assertEqual(len(ids), 8192)
        partial = bench.EDIT_SOURCE[len(prefix):].replace("threshold", "max_batch_size")
        complete = partial.replace("totals", "counts_by_name")
        for text, expected in [(partial, False), (complete, True)]:
            tokens = text.encode()
            result = bench.edit_delivery(tok, tokens, prefix, list(range(len(tokens))), bench.PAIRED_EDIT)
            self.assertEqual(result["edit_file_present"], expected)

    def test_completion_and_prompt_length(self):
        class Tokenizer:
            def encode(self, text):
                return list(text.encode())

        with patch.object(bench, "bench_frontend", return_value=(Tokenizer(), None)):
            for prefix in (bench.EDIT_SOURCE[:80], bench.EDIT_SOURCE.partition("def summarize")[0]):
                ids = bench.edit_prompt(None, 8192, prefix=prefix)
                self.assertEqual(len(ids), 8192)
                self.assertTrue(bytes(ids).endswith(prefix.encode()))
                completion = self.revised[len(prefix):]
                self.assertTrue(bench.edit_metrics(completion, prefix)["edit_file_present"])
                changed = completion.replace("cutoff", "threshold", 1)
                self.assertFalse(bench.edit_metrics(changed, prefix)["edit_file_present"])


class WorkspaceChecks(unittest.TestCase):
    def test_only_final_answer_counts(self):
        expected = {"MAX_RETRIES": 731, "PAGE_LIMIT": 482, "FLUSH_MS": 147}
        answer = '{"MAX_RETRIES": 731, "PAGE_LIMIT": 482, "FLUSH_MS": 147}'
        self.assertTrue(bench.workspace_correct("</think>" + answer + "<|im_end|>", expected))
        for text in (answer, answer + "</think>Done", "</think>" + answer.replace("147", "963"),
                     "</think>" + answer.replace("147", '963, "FLUSH_MS": 147'),
                     "</think>" + answer.replace("147", "147.0")):
            self.assertFalse(bench.workspace_correct(text, expected))

    def test_edits_preserve_prefix_and_length(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                return list(text.encode())

        class Template:
            def render(self, messages, **kwargs):
                return messages[-1]["content"] + "<think>"

            def opens_thinking(self, text):
                return text.endswith("<think>")

        with patch.object(bench, "bench_frontend", return_value=(Tokenizer(), Template())):
            revisions = list(bench.rust_workspace(None, 32768))
            revisits = list(bench.rust_workspace(None, 32768, revisit=True))
        self.assertEqual(len(revisits), 11)
        self.assertEqual(revisits[:3] + revisits[-2:], revisions)
        self.assertEqual(revisits[3:7], revisions[1:3] * 2)
        self.assertEqual(revisits[8], revisions[2])
        self.assertGreater(bench.first_mismatch(revisits[6][0], revisits[7][0]), 32768 * 9 // 10)
        self.assertEqual(revisits[7][1], dict(revisions[2][1], FLUSH_MS=963))
        self.assertEqual(len(revisions), 5)
        for ids, expected in revisions:
            self.assertEqual(len(ids), 32768)
            for name, value in expected.items():
                self.assertIn(f"const {name}: usize = {value};".encode(), bytes(ids))
        for (old, _), (new, _), depth in zip(revisions, revisions[1:], (90, 50, 10, 90)):
            first = bench.first_mismatch(old, new) - 1
            self.assertLessEqual(32768 * depth // 100, first)
            self.assertLess(first, 32768 * depth // 100 + 100)


class ExactVerify(unittest.TestCase):
    def test_flag_wins_over_env_and_env_matches_engine_semantics(self):
        import os
        for flag, env, expected in [(True, "0", True), (False, "1", False),
                                    (None, "1", True), (None, "0", False),
                                    (None, "", True), (None, None, True)]:
            environ = {} if env is None else {"TINTERO_QWEN4_VERIFY_DECODE_MATH": env}
            with patch.dict(os.environ, environ, clear=True):
                args = SimpleNamespace(exact_verify=flag, dflash=None, serial_verify=False)
                self.assertEqual(bench.exact_verify_enabled(args), expected)

    def test_default_depends_on_draft_mode(self):
        import os
        with patch.dict(os.environ, {}, clear=True):
            mtp = SimpleNamespace(exact_verify=None, dflash=None, serial_verify=False)
            self.assertTrue(bench.exact_verify_enabled(mtp))
            self.assertFalse(bench.exact_verify_enabled(mtp, drafting=False))
            mtp.serial_verify = True
            self.assertFalse(bench.exact_verify_enabled(mtp))
            mtp.serial_verify = False
            mtp.dflash = pathlib.Path("draft.gguf")
            self.assertFalse(bench.exact_verify_enabled(mtp))

    def test_exact_verify_reaches_engine_env_and_rows(self):
        import json
        envs = []

        def process(*args, env, **kwargs):
            envs.append(env["TINTERO_QWEN4_VERIFY_DECODE_MATH"])
            proc = MagicMock(pid=123)
            proc.__enter__.return_value = proc
            proc.wait.return_value = 0
            proc.stdout = io.StringIO("INFO mtp=1\nREADY\n")
            return proc

        calls = []

        def generate(proc, prompt, *args, **kwargs):
            calls.append(1)
            return dict(tokens=[1, 2, 3], generated=3, finish="stop", offered=int(len(calls) > 1),
                        prompt_ms=2, decode_ms=3)

        import os
        for override, expected in [(None, ["0", "1"]), ("--exact-verify", ["1", "1"]),
                                   ("--no-exact-verify", ["0", "0"])]:
            with self.subTest(override=override), tempfile.TemporaryDirectory() as tmp:
                calls.clear()
                envs.clear()
                output = io.StringIO()
                prompt = pathlib.Path(tmp) / "prompt"
                prompt.write_text("6,7")
                argv = ["bench", "engine", "model", str(prompt), "--steps", "3", "--repeat", "1"]
                if override:
                    argv.append(override)
                with patch.object(sys, "argv", argv), patch.object(sys, "stdout", output), \
                     patch.object(bench.subprocess, "Popen", process), \
                     patch.object(bench, "generate", generate), \
                     patch.object(bench, "storage_read_bytes", return_value=0), \
                     patch.dict(os.environ, {}, clear=True):
                    self.assertEqual(bench.main(), 0)
                self.assertEqual(envs, expected)
                rows = [json.loads(line) for line in output.getvalue().splitlines()]
                self.assertEqual([row["verify_decode_math"] for row in rows], [x == "1" for x in expected])

    def test_serial_verify_rejects_exact_arithmetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            prompt = pathlib.Path(tmp) / "prompt"
            prompt.write_text("6,7")
            argv = ["bench", "engine", "model", str(prompt), "--steps", "3",
                    "--serial-verify", "--exact-verify"]
            with patch.object(sys, "argv", argv), patch.object(sys, "stderr", io.StringIO()):
                with self.assertRaises(SystemExit):
                    bench.main()


if __name__ == "__main__":
    unittest.main()
