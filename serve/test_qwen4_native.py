"""Embedded Qwen4 tokenizer, chat template and native launcher boundary."""
import io
import json
import os
import struct
import subprocess
import sys
import threading
from contextlib import redirect_stderr, redirect_stdout
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

from serve import server
from strata_tokenizer import BYTE_TO_UNICODE

ROOT = Path(__file__).resolve().parents[1]
PRESET = ROOT / "docs/qwen4/native-q4-k-m.json"


def model_header(path):
    def string(value):
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def strings(values):
        return struct.pack("<IQ", 8, len(values)) + b"".join(map(string, values))

    # Whole-vocabulary hits "code" and "12" have no BPE merges. Qwen4 takes the
    # former but splits the latter into individual digits before consulting the vocab.
    tokens = [*BYTE_TO_UNICODE.values(), "code", "12"]
    metadata = [
        ("general.architecture", 8, string("qwen4exp")),
        ("tokenizer.ggml.model", 8, string("gpt2")),
        ("tokenizer.ggml.pre", 8, string("qwen4")),
        ("tokenizer.ggml.tokens", 9, strings(tokens)),
        ("tokenizer.ggml.merges", 9, strings([])),
        ("tokenizer.chat_template", 8, string("{%- generation -%}{{ messages[0].content }}{%- endgeneration -%}")),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(metadata))
    path.write_bytes(header + b"".join(string(k) + struct.pack("<I", t) + v for k, t, v in metadata))


class NativeQwen4(unittest.TestCase):
    def test_ablate_wire_key_requires_loaded_engine_capability(self):
        from serve.test_multi import script_exe

        with TemporaryDirectory() as tmp:
            path = Path(tmp)
            script, commands = path / "ablate_fixture.py", path / "commands"
            script.write_text(f"#!{sys.executable}\n" + """
import sys
from pathlib import Path

out_path, engine_kind, loaded, multi = sys.argv[-4:]
print(f"INFO engine_kind={engine_kind} ablate={loaded} ablate_per_request={loaded}", flush=True)
ready = f"READY 512 stop multi={multi}" if int(multi) > 1 else "READY 512 stop"
print(ready, flush=True)
for line in sys.stdin:
    if line.startswith("QUIT"):
        break
    if not line.startswith("GEN"):
        continue
    with Path(out_path).open("a", encoding="utf-8") as file:
        file.write(line)
    rid = next((tok.split("=", 1)[1] for tok in line.split() if tok.startswith("rid=")), None)
    if rid is not None:
        print(f"T {rid} 66", f"DONE {rid} 1 2 0 0 length 0 0 0", sep="\\n", flush=True)
    else:
        print("T 66", "DONE 1 2 0 0 length 0 0 0", sep="\\n", flush=True)
""", encoding="utf-8")
            script.chmod(0o755)
            image = str(path / "fixture image.sve")
            for engine_kind in ("qwen4", "ik2"):
                for multi in ("1", "2"):
                    commands.write_text("", encoding="utf-8")
                    for loaded in ("1", "0"):
                        engine = server.StrataEngine(script_exe(script),
                                                     [str(commands), engine_kind, loaded, multi])
                        try:
                            for enabled, embeddings in ((True, None), (False, image), (None, None)):
                                tokens = engine.generate([2, 3], 8, {"temperature": 0, "ablate": enabled},
                                                         threading.Event(), embeddings=embeddings)
                                self.assertEqual(list(tokens), [66])
                        finally:
                            engine.close()
                            engine.proc.stdin.close()
                            engine.proc.stdout.close()
                    if multi == "1":
                        expected = [
                            "GEN 8 temperature=0 ablate=1 2,3", f"GENI 8 temperature=0 ablate=0 {image} 2,3",
                            "GEN 8 temperature=0 2,3", "GEN 8 temperature=0 2,3",
                            f"GENI 8 temperature=0 {image} 2,3", "GEN 8 temperature=0 2,3",
                        ]
                    else:
                        expected = [
                            "GEN 8 temperature=0 ablate=1 rid=1 2,3",
                            f"GENI 8 temperature=0 ablate=0 rid=2 {image} 2,3",
                            "GEN 8 temperature=0 rid=3 2,3",
                            "GEN 8 temperature=0 rid=1 2,3",
                            f"GENI 8 temperature=0 rid=2 {image} 2,3",
                            "GEN 8 temperature=0 rid=3 2,3",
                        ]
                    with self.subTest(engine_kind=engine_kind, multi=multi):
                        self.assertEqual(commands.read_text().splitlines(), expected)

    def test_retired_preset_and_separate_tokenizer_diagnostics(self):
        cases = [
            ({"backend": "llama.cpp", "exe": "llama-server"}, "docs/qwen4/native-q4-k-m.json"),
            ({"exe": "build/tintero"}, "tokenizer is missing"),
        ]
        with TemporaryDirectory() as tmp:
            config = Path(tmp) / "config.json"
            for preset, message in cases:
                with self.subTest(preset=preset):
                    config.write_text(json.dumps(preset))
                    result = subprocess.run(
                        [sys.executable, str(ROOT / "tintero.py"), "--config", str(config), "--port", "0"],
                        cwd=tmp, capture_output=True, text=True, timeout=15)
                    self.assertEqual(result.returncode, 2, result.stderr)
                    self.assertIn(message, result.stderr)

    def test_gguf_and_token_ids_used_by_launcher(self):
        class EngineLaunched(Exception):
            pass

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "my model.gguf"
            model_header(model)
            tok, template = server.gguf_frontend(model)
            prompt = template.render([{"role": "user", "content": "code12"}])
            self.assertEqual(prompt, "code12")
            self.assertEqual(tok.encode(prompt), [tok.ids["code"], tok.ids["1"], tok.ids["2"]])
            with redirect_stdout(io.StringIO()), patch.object(server, "StrataEngine", side_effect=EngineLaunched) as launch:
                with self.assertRaises(EngineLaunched):
                    server.main(["--engine", "tintero", "--config", str(PRESET), "--model", str(model), "--port", "0"])
            self.assertEqual(launch.call_args.args,
                             ("build/tintero", ["--model", str(model), "--max-context", "8192"]))
            dflash_preset = ROOT / "docs/qwen4/native-q4-k-m-dflash2.json"
            with redirect_stdout(io.StringIO()), patch.object(server, "StrataEngine", side_effect=EngineLaunched) as launch:
                with self.assertRaises(EngineLaunched):
                    server.main(["--engine", "tintero", "--config", str(dflash_preset), "--model", str(model), "--port", "0"])
            self.assertEqual(launch.call_args.args,
                             ("build/tintero", ["--model", str(model), "--draft", "models/dflash2-Qwen4-35B-A3B-Q8_0.gguf", "--max-context", "8192"]))

    def test_iq3_prefix_trim_preserves_open_completion_budget(self):
        class EngineLaunched(Exception):
            pass

        preset = ROOT / "docs/qwen4/native-iq3-xxs.json"
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "model.gguf"
            model_header(model)
            with redirect_stdout(io.StringIO()), patch.object(server, "StrataEngine", side_effect=EngineLaunched) as launch:
                with self.assertRaises(EngineLaunched):
                    server.main(["--engine", "tintero", "--config", str(preset), "--model", str(model), "--port", "0"])
            env = launch.call_args.kwargs["env"]
            self.assertEqual(env["TINTERO_QWEN4_PREFIX"], "1")
            self.assertEqual(env["TINTERO_QWEN4_PREFIX_TRIM"], "1")
            args = launch.call_args.args[1]
            context = int(args[args.index("--max-context") + 1])
            engine = MagicMock(max_context=context, info={"engine_kind": "qwen4"})
            service = server.Service(engine, *server.gguf_frontend(model))
            self.assertEqual(service._completion_budget(14, None), 131050)
            self.assertEqual(service._completion_budget(14, 256), 256)

    def test_iq3_code_256k_preset_only_adds_context_and_parking(self):
        presets = ROOT / "docs/qwen4"
        coding = json.loads((presets / "native-iq3-xxs-code.json").read_text())
        long = json.loads((presets / "native-iq3-xxs-code-256k.json").read_text())
        coding["args"][coding["args"].index("--max-context") + 1] = "262144"
        coding["env"].update(TINTERO_QWEN4_CACHE_SLOTS="4", TINTERO_QWEN4_SLOT_PARK_MIB="12288")
        self.assertEqual(long, coding)

    def test_iq3_code_preset_keeps_model_and_sampling(self):
        presets = ROOT / "docs/qwen4"
        stock = json.loads((presets / "native-iq3-xxs.json").read_text())
        q4ks = json.loads((presets / "native-q4-k-s.json").read_text())
        coding = json.loads((presets / "native-iq3-xxs-code.json").read_text())
        self.assertEqual(stock["env"]["TINTERO_QWEN4_MTP_MIN_P"], "0.75")
        self.assertEqual(q4ks["env"]["TINTERO_QWEN4_MTP_MIN_P"], "0.75")
        self.assertEqual(coding["env"]["TINTERO_QWEN4_MTP_MIN_P"], "0.75")
        extra = {
            "TINTERO_QWEN4_SAMPLE_VICTIMS": "1",
            "TINTERO_QWEN4_RECENT_VICTIMS": "1",
            "TINTERO_QWEN4_COMPACT_MTP": "1",
            "TINTERO_QWEN4_RETAIN_SHORT": "1",
            "TINTERO_QWEN4_REQUEST_VICTIMS": "1",
            "TINTERO_QWEN4_DRAFT_VOCAB_FILE": "data/qwen4-draft/qwen4-code-es-40960.u32",
            "TINTERO_QWEN4_DRAFT_FIFO": "8192",
            "TINTERO_QWEN4_SUFFIX_EDIT": "1",
            "TINTERO_QWEN4_SUFFIX_STATE_ONLY": "1",
            "TINTERO_QWEN4_PREFIX_WINDOWS": "3",
            "TINTERO_QWEN4_PREFIX_BRANCH": "1",
            "TINTERO_QWEN4_PREFIX_SPREAD": "1",
        }
        env = server.child_env(coding)
        table = ROOT / env["TINTERO_QWEN4_DRAFT_VOCAB_FILE"]
        self.assertEqual(table.stat().st_size, 40960 * 4)
        for key, value in extra.items():
            self.assertEqual(env[key], value)
        stock["env"].update(extra)
        self.assertEqual(coding, stock)

    def test_vision_preset_handshake_and_model_override(self):
        class EngineLaunched(Exception):
            pass

        preset = ROOT / "docs/qwen4/native-q4-k-m-vision.json"
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "my model.gguf"
            model_header(model)
            args = ["--engine", "tintero", "--config", str(preset), "--model", str(model), "--port", "0"]
            projector = {"general.name": "Qwen4-35B-A3B", "clip.projector_type": "qwen3vl_merger",
                         "clip.vision.projection_dim": 2048, "clip.vision.is_deepstack_layers": [False] * 27}
            from gguf_reader import GGUFFile

            def read(path):
                return GGUFFile(path) if path == model else MagicMock(metadata=projector)

            with patch("gguf_reader.GGUFFile", side_effect=read), patch.object(server, "Vision") as helper, \
                    patch.object(server, "StrataEngine") as engine, redirect_stdout(io.StringIO()), \
                    redirect_stderr(io.StringIO()), patch.dict(os.environ, {"TINTERO_QWEN4_PREFIX": "1"}):
                helper.return_value.ready_line = "READY 2048"
                engine.side_effect = EngineLaunched
                with self.assertRaises(EngineLaunched):
                    server.main(args)
                self.assertEqual(helper.call_args.args[0]["model"], str(model))
                self.assertFalse(helper.call_args.args[0]["gpu"])
                # The engine skips its prompt checkpoints on image requests, so text turns keep them.
                self.assertEqual(engine.call_args.kwargs["env"]["TINTERO_QWEN4_PREFIX"], "1")

                engine.side_effect = None
                engine.return_value.info = {"engine_kind": "qwen4"}
                with self.assertRaises(SystemExit):
                    server.main(args)
                engine.return_value.close.assert_called_once()
                engine.reset_mock()
                helper.return_value.ready_line = "READY 1024"
                with self.assertRaises(SystemExit):
                    server.main(args)
                engine.assert_not_called()
                helper.reset_mock()
                projector["clip.vision.is_deepstack_layers"][0] = True
                with self.assertRaises(SystemExit):
                    server.main(args)
                helper.assert_not_called()

    def test_qwen4_projector_validation(self):
        base = {
            "general.name": "Qwen4-35B-A3B",
            "clip.projector_type": "qwen3vl_merger",
            "clip.vision.projection_dim": 2048,
            "clip.vision.block_count": 27,
            "clip.vision.embedding_length": 1152,
            "clip.vision.feed_forward_length": 4304,
            "clip.vision.attention.head_count": 16,
            "clip.vision.patch_size": 16,
            "clip.vision.spatial_merge_size": 2,
            "clip.vision.is_deepstack_layers": [False] * 27,
        }
        self.assertEqual(server.validate_qwen4_projector(base), (None, None))
        self.assertEqual(server.validate_qwen4_projector({**base, "general.name": "Qwen4-35B-A3B-Cyber"}), (None, None))
        self.assertEqual(
            server.validate_qwen4_projector({**base, "general.name": "Bf16", "general.base_model.0.name": "Qwen4 35B A3B"}),
            (None, None),
        )

        # Generic general.name from directory-derived conversion (e.g. Cyber BF16 mmproj) passes with a warning.
        err, warn = server.validate_qwen4_projector({**base, "general.name": "Bf16"})
        self.assertIsNone(err)
        self.assertIn("'Bf16'", warn)

        # Qwen3.5-35B-A3B shares identical vision dimensions and must still be rejected by identity metadata.
        for bad_identity in (
            {"general.name": "Qwen3.5-35B-A3B"},
            {"general.name": "Bf16", "general.base_model.0.name": "Qwen3.5 35B A3B Base"},
            {"general.name": "Qwen4-27B"},
            {"general.name": "Qwen4-122B-A10B"},
            {"general.name": "Qwen3-VL-30B-A3B"},
        ):
            with self.subTest(bad_identity=bad_identity):
                err, warn = server.validate_qwen4_projector({**base, **bad_identity})
                self.assertIsNotNone(err)
                self.assertIn("not Qwen4-35B-A3B", err)
                self.assertIsNone(warn)

        # Wrong vision geometry (e.g. Qwen3.5-2B converted from a bf16/ folder) is rejected even with generic name.
        for bad_dims in (
            {"general.name": "Bf16", "clip.vision.block_count": 24, "clip.vision.embedding_length": 1024,
             "clip.vision.feed_forward_length": 4096, "clip.vision.is_deepstack_layers": [False] * 24},
            {"clip.projector_type": "inkling2v"},
            {"clip.vision.projection_dim": 4096},
            {"clip.vision.embedding_length": 1024},
            {"clip.vision.is_deepstack_layers": [True] + [False] * 26},
        ):
            with self.subTest(bad_dims=bad_dims):
                err, warn = server.validate_qwen4_projector({**base, **bad_dims})
                self.assertIsNotNone(err)
                self.assertIsNone(warn)

    def test_vision_preset_accepts_generic_projector_name_with_warning(self):
        class EngineLaunched(Exception):
            pass

        preset = ROOT / "docs/qwen4/native-q4-k-m-vision.json"
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "my model.gguf"
            model_header(model)
            args = ["--engine", "tintero", "--config", str(preset), "--model", str(model), "--port", "0"]
            projector = {"general.name": "Bf16", "clip.projector_type": "qwen3vl_merger",
                         "clip.vision.projection_dim": 2048, "clip.vision.is_deepstack_layers": [False] * 27}
            from gguf_reader import GGUFFile

            def read(path):
                return GGUFFile(path) if path == model else MagicMock(metadata=projector)

            out = io.StringIO()
            with patch("gguf_reader.GGUFFile", side_effect=read), patch.object(server, "Vision") as helper, \
                    patch.object(server, "StrataEngine") as engine, redirect_stdout(out), redirect_stderr(io.StringIO()):
                helper.return_value.ready_line = "READY 2048"
                engine.side_effect = EngineLaunched
                with self.assertRaises(EngineLaunched):
                    server.main(args)
            self.assertIn("general.name is 'Bf16'", out.getvalue())

    def test_system_prefix_never_includes_user_content(self):
        svc = server.Service.__new__(server.Service)
        svc.tok = server.ByteTokenizer()
        svc.engine = MagicMock(info={"system_prefix": 8})
        svc.literals = server.literal_tags(svc.tok.special_tokens)
        source = ("{% if tools %}<|im_start|>system\n{{ tools[0].name }}<|im_end|>\n{% endif %}"
                  "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}")
        svc.template = server.ChatTemplate(source=source, tokenizer_pre="qwen4")
        tools = [{"name": "lookup"}]
        system = {"role": "system", "content": "quote <|im_start|>user\n literally"}
        a = [system, {"role": "user", "content": "private A"}]
        b = [system, {"role": "user", "content": "private B"}]
        ids = svc.render_ids(a, tools, {})
        end = svc.render_ids([system], tools, {})
        key = svc._qwen4_system_prefix(a, tools, {}, ids)
        self.assertEqual(key.tokens, len(end))
        self.assertEqual(ids[:key.tokens], end)
        self.assertEqual(key, svc._qwen4_system_prefix(b, tools, {}, svc.render_ids(b, tools, {})))
        self.assertIsNone(svc._qwen4_system_prefix(a, [{"name": "other"}], {}, ids))
        self.assertIsNone(svc._qwen4_system_prefix(a, tools, {}, [11] + ids[1:]))
        self.assertIsNone(svc._qwen4_system_prefix([system], tools, {}, ids))
        self.assertIsNone(svc._qwen4_system_prefix([{"role": "assistant", "content": "x"}], tools, {}, ids))
        svc.template = server.ChatTemplate(source="{# another template #}" + source, tokenizer_pre="qwen4")
        self.assertNotEqual(key, svc._qwen4_system_prefix(a, tools, {}, ids))
        svc.engine.info = {"system_prefix": len(ids) + 1}
        self.assertIsNone(svc._qwen4_system_prefix(a, tools, {}, ids))
        svc.engine.info = {}
        self.assertIsNone(svc._qwen4_system_prefix(a, tools, {}, ids))

    def test_system_prefix_depends_only_on_system_and_tools(self):
        svc = server.Service.__new__(server.Service)
        svc.tok = server.ByteTokenizer()
        svc.engine = MagicMock(info={"system_prefix": 8})
        svc.literals = {}
        svc.template = server.ChatTemplate(
            source="<|im_start|>system\n{{ messages[-1].content }}<|im_end|>\n<|im_start|>user\n",
            tokenizer_pre="qwen4")
        messages = [{"role": "user", "content": "must stay private"}]
        ids = svc.render_ids(messages, None, {})
        self.assertIsNone(svc._qwen4_system_prefix(messages, None, {}, ids))

    def test_qwen4_high_effort_in_its_own_template(self):
        template = server.ChatTemplate(source="{{ reasoning_effort }}", tokenizer_pre="qwen4")
        self.assertEqual(template.render([], reasoning_effort="high"), "high")
        self.assertEqual(template.render([], reasoning_effort="max"), "xhigh")

    def test_qwen4_requires_own_chat_template(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "no-template.gguf"
            model_header(model)
            model.write_bytes(model.read_bytes().replace(b"tokenizer.chat_template", b"tokenizer.unused_string"))
            with self.assertRaisesRegex(ValueError, "missing tokenizer.chat_template"):
                server.gguf_frontend(model)


class HistoryInTheModelsIds(unittest.TestCase):
    """Service._as_written: the history keeps the ids the model wrote, however many answers ago."""

    class Tok:
        """Words, and the same words in two pieces; one special token."""
        pieces = {0: b"<end>", 1: b"ask ", 2: b"plain ", 3: b"answer ", 4: b"ans", 5: b"wer ", 6: b"other "}
        token_types = [3, 1, 1, 1, 1, 1, 1]

        def token_bytes(self, i):
            return self.pieces[i]

    END, ASK, PLAIN, ANSWER, SPLIT = 0, 1, 2, 3, [4, 5]

    def setUp(self):
        self.svc = server.Service.__new__(server.Service)
        self.svc.tok, self.svc.template, self.svc.stop_ids = self.Tok(), MagicMock(qwen=True), {self.END}

    def conversation(self, split, turns=12):
        """Each turn's prompt starts with everything the engine holds -> the turns where it does not."""
        history, held, lost = [], [], []
        for turn in range(turns):
            history += [self.ASK] * 3
            ids = self.svc._as_written(list(history))       # (the client's text, tokenized again)
            if ids[:len(held)] != held:
                lost.append(turn)
            answer = [self.PLAIN] + (self.SPLIT if turn in split else [self.ANSWER])
            self.svc._note_written(ids, answer + [self.END], False)
            held = ids + answer
            history += [self.PLAIN, self.ANSWER, self.END]
        return lost

    def test_an_old_answer_in_other_ids_keeps_the_cache(self):
        for split in ((), (2,), (2, 4), (1, 2, 3, 7), range(12)):
            with self.subTest(split=tuple(split)):
                self.assertEqual(self.conversation(split), [])

    def test_other_conversations_in_between(self):
        history = [self.ASK, self.PLAIN, self.ANSWER, self.END, self.ASK]
        self.svc._note_written([self.ASK], [self.PLAIN, *self.SPLIT, self.END], False)
        for n in range(2, 5):
            self.svc._note_written([6] * n, [self.PLAIN, self.END], False)
        self.assertEqual(self.svc._as_written(history), [self.ASK, self.PLAIN, *self.SPLIT, self.END, self.ASK])

    def test_a_conversation_back_after_others(self):
        """Two clients taking turns: a conversation the engine parked comes back after several answers of others (each
        a conversation of its own, several turns long) and still starts with the ids the engine holds."""
        history = [self.ASK, self.PLAIN, self.ANSWER, self.END, self.ASK]
        held = [self.ASK, self.PLAIN, *self.SPLIT, self.END]
        self.svc._note_written([self.ASK], held[1:], False)
        for n in range(2, 7):                                          # 5 other conversations, 4 turns each
            other = [6] * n
            for _ in range(4):
                ids = self.svc._as_written(other + [self.ASK])
                self.svc._note_written(ids, [self.PLAIN, self.END], False)
                other = ids + [self.PLAIN, self.END]
        self.assertEqual(len(self.svc._written), 6)                    # (one each: a turn replaces the one before)
        self.assertEqual(self.svc._as_written(history), held + [self.ASK])

    def test_the_oldest_conversation_goes_after_twelve(self):
        self.svc._note_written([self.ASK], [self.PLAIN, *self.SPLIT, self.END], False)
        for n in range(2, 14):
            self.svc._note_written([6] * n, [self.PLAIN, self.END], False)
        self.assertEqual(len(self.svc._written), 12)
        history = [self.ASK, self.PLAIN, self.ANSWER, self.END, self.ASK]
        self.assertEqual(self.svc._as_written(list(history)), history)

    def test_changed_text_is_left_as_rendered(self):
        self.svc._note_written([self.ASK], [self.PLAIN, *self.SPLIT, self.END], False)
        for new in ([6, self.PLAIN, self.ANSWER, self.END, self.ASK],          # (another question)
                    [self.ASK, self.PLAIN, self.ANSWER, 6, self.END]):         # (the answer goes on at once)
            with self.subTest(new=new):
                self.assertEqual(self.svc._as_written(list(new)), new)

    def test_an_answer_cut_short_keeps_the_ids_it_still_has(self):
        self.svc._note_written([self.ASK], [self.PLAIN, *self.SPLIT, self.END], False)
        self.assertEqual(self.svc._as_written([self.ASK, self.PLAIN, self.ANSWER]), [self.ASK, self.PLAIN, *self.SPLIT])

    def text(self, ids):
        return b"".join(self.Tok.pieces[i] for i in ids)

    def two_turns(self, last):
        """An old answer in other ids, then a long one; `last`: the client's copy of the long one's ending."""
        self.svc._note_written([self.ASK], [self.PLAIN, *self.SPLIT, self.END], False)
        ids = self.svc._as_written([self.ASK, self.PLAIN, self.ANSWER, self.END, self.ASK])
        self.assertEqual(ids, [self.ASK, self.PLAIN, *self.SPLIT, self.END, self.ASK])
        self.svc._note_written(ids, [self.PLAIN] * 40 + [self.ANSWER, self.END], False)
        return [self.ASK, self.PLAIN, self.ANSWER, self.END, self.ASK] + [self.PLAIN] * 40 + last + [self.ASK]

    def test_a_copy_changed_at_its_end_keeps_the_ids_before(self):
        """A loop guard's cut or an edit late in the last answer: the history keeps the model's ids up to there, the
        old answer's included (before, the engine left at the old answer and read everything since again)."""
        new = self.two_turns([6, self.END])
        out = self.svc._as_written(list(new))
        self.assertEqual(out, [self.ASK, self.PLAIN, *self.SPLIT, self.END, self.ASK] + [self.PLAIN] * 40 +
                         [6, self.END, self.ASK])
        self.assertEqual(self.text(out), self.text(new))                       # the same text

    def test_a_special_token_written_as_text_ends_the_ids_there(self):
        self.Tok.pieces[7] = b"<end>"                                         # ('<end>' as plain text)
        self.Tok.token_types = [3, 1, 1, 1, 1, 1, 1, 1]
        try:
            new = self.two_turns([self.ANSWER, 7])
            out = self.svc._as_written(list(new))
            self.assertEqual(out[:47], [self.ASK, self.PLAIN, *self.SPLIT, self.END, self.ASK] + [self.PLAIN] * 40 +
                             [self.ANSWER])
            self.assertEqual(out[47:], [7, self.ASK])                          # (the client's text token, kept)
        finally:
            del self.Tok.pieces[7]
            self.Tok.token_types = [3, 1, 1, 1, 1, 1, 1]


if __name__ == "__main__":
    unittest.main()
