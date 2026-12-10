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


if __name__ == "__main__":
    unittest.main()
