"""Server support for dense qwen35 (Loyal 6GB): GGUF detection, chat template, tool sampling, and preset."""
from __future__ import annotations

import io
import json
import struct
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from serve import server
from serve.frontend import ChatTemplate, openai_to_messages
from strata_tokenizer import BYTE_TO_UNICODE

ROOT = Path(__file__).resolve().parents[1]
LOYAL_PRESET = ROOT / "docs/loyal/native-loyal-6gb.json"

# Loyal 6GB chat template fragment exercising reasoning_effort (xhigh/medium/low), enable_thinking,
# OpenAI tools, and preserved thinking blocks (matches the template embedded in loyal-6gb.gguf).
LOYAL_CHAT_TEMPLATE = """{%- if not messages %}{{- raise_exception('No messages provided.') }}{%- endif -%}
{%- set reasoning_instructions = '' -%}
{%- if enable_thinking is undefined or enable_thinking is true -%}
    {%- set resolved_reasoning_effort = reasoning_effort|default('xhigh') -%}
    {%- if resolved_reasoning_effort not in ('xhigh', 'medium', 'low') -%}
        {{- raise_exception('Unexpected reasoning effort ' ~ reasoning_effort) -}}
    {%- endif -%}
    {%- if resolved_reasoning_effort == 'xhigh' -%}
        {%- set reasoning_instructions = 'Reasoning effort is set to xhigh.' -%}
    {%- elif resolved_reasoning_effort == 'low' -%}
        {%- set reasoning_instructions = 'Reasoning effort is set to low.' -%}
    {%- endif -%}
{%- endif -%}
{%- if tools and tools is iterable and tools is not mapping -%}
    {{- '<|im_start|>system\\n' -}}
    {%- if reasoning_instructions %}{{- reasoning_instructions + '\\n\\n' }}{%- endif -%}
    {{- '# Tools\\n<tools>' -}}
    {%- for tool in tools %}{{- '\\n' }}{{- tool | tojson }}{%- endfor -%}
    {{- '\\n</tools>\\n<tool_call>\\n<function=example></function>\\n</tool_call><|im_end|>\\n' -}}
{%- elif reasoning_instructions -%}
    {{- '<|im_start|>system\\n' + reasoning_instructions + '<|im_end|>\\n' -}}
{%- endif -%}
{%- for message in messages -%}
    {%- if message.role == 'user' -%}
        {{- '<|im_start|>user\\n' + message.content + '<|im_end|>\\n' -}}
    {%- elif message.role == 'assistant' -%}
        {%- if preserve_thinking is undefined or preserve_thinking is true -%}
            {{- '<|im_start|>assistant\\n<think>\\n' + (message.reasoning_content or '') + '\\n</think>\\n\\n' + (message.content or '') + '<|im_end|>\\n' -}}
        {%- else -%}
            {{- '<|im_start|>assistant\\n' + (message.content or '') + '<|im_end|>\\n' -}}
        {%- endif -%}
    {%- endif -%}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{- '<|im_start|>assistant\\n' -}}
    {%- if enable_thinking is defined and enable_thinking is false -%}
        {{- '<think>\\n\\n</think>\\n\\n' -}}
    {%- else -%}
        {{- '<think>\\n' -}}
    {%- endif -%}
{%- endif -%}"""


def write_qwen35_header(path: Path) -> None:
    def gstr(value: str) -> bytes:
        data = value.encode("utf-8")
        return struct.pack("<Q", len(data)) + data

    def gstrs(values: list[str]) -> bytes:
        return struct.pack("<IQ", 8, len(values)) + b"".join(map(gstr, values))

    specials = ["<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>"]
    tokens = [*BYTE_TO_UNICODE.values(), *specials]
    token_types = [1] * len(BYTE_TO_UNICODE) + [3, 3, 4, 4, 4, 4]
    metadata = [
        ("general.architecture", 8, gstr("qwen35")),
        ("general.sampling.temp", 6, struct.pack("<f", 1.0)),
        ("general.sampling.top_p", 6, struct.pack("<f", 0.95)),
        ("general.sampling.top_k", 5, struct.pack("<i", 20)),
        ("qwen35.block_count", 4, struct.pack("<I", 65)),
        ("qwen35.context_length", 4, struct.pack("<I", 262144)),
        ("qwen35.embedding_length", 4, struct.pack("<I", 5120)),
        ("tokenizer.ggml.model", 8, gstr("gpt2")),
        ("tokenizer.ggml.pre", 8, gstr("qwen35")),
        ("tokenizer.ggml.tokens", 9, gstrs(tokens)),
        ("tokenizer.ggml.merges", 9, gstrs([])),
        ("tokenizer.ggml.token_type", 9, struct.pack("<IQ", 5, len(token_types)) + struct.pack(f"<{len(token_types)}i", *token_types)),
        ("tokenizer.ggml.eos_token_id", 4, struct.pack("<I", len(BYTE_TO_UNICODE) + 1)),
        ("tokenizer.chat_template", 8, gstr(LOYAL_CHAT_TEMPLATE)),
    ]
    header = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(metadata))
    path.write_bytes(header + b"".join(gstr(k) + struct.pack("<I", t) + v for k, t, v in metadata))


class LoyalServerTest(unittest.TestCase):
    def test_qwen35_detection_and_sampling_defaults_from_gguf(self):
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "loyal-6gb.gguf"
            write_qwen35_header(model)
            self.assertEqual(server.gguf_architecture(model), "qwen35")
            self.assertEqual(server.trained_context(model), 262144)
            sampling, tool_sampling = server.gguf_sampling_defaults(model)
            self.assertEqual(sampling["temperature"], 1.0)
            self.assertAlmostEqual(sampling["top_p"], 0.95, places=5)
            self.assertEqual(sampling["top_k"], 20)
            self.assertEqual(sampling["min_p"], 0.0)
            self.assertEqual(sampling["presence_penalty"], 0.0)
            self.assertEqual(tool_sampling, {"presence_penalty": 1.5})

    def test_loyal_never_receives_qwen4_refusal_ablation(self):
        preset = json.loads(LOYAL_PRESET.read_text(encoding="utf-8"))
        # Without the GGUF file on disk (preset fallback path)
        self.assertIsNone(server.detect_ablation_target(preset))
        self.assertNotIn("QWEN4_ABLATE_VEC", server.child_env(preset))
        # With an actual qwen35 GGUF file on disk
        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "loyal-6gb.gguf"
            write_qwen35_header(model)
            cfg = {**preset, "args": ["--model", str(model), "--max-context", "65536"]}
            self.assertIsNone(server.detect_ablation_target(cfg))
            self.assertNotIn("QWEN4_ABLATE_VEC", server.child_env(cfg))

    def test_loyal_chat_template_reasoning_efforts_and_tools(self):
        tpl = ChatTemplate(source=LOYAL_CHAT_TEMPLATE, tokenizer_pre="qwen35")
        self.assertTrue(tpl.qwen)
        self.assertFalse(tpl.qwen4)
        self.assertTrue(tpl.keeps_thinking)

        u = [{"role": "user", "content": "Hi"}]
        # Default (auto / omitted) -> template's xhigh default
        p_auto = tpl.render(u)
        self.assertIn("Reasoning effort is set to xhigh.", p_auto)
        self.assertTrue(p_auto.endswith("<|im_start|>assistant\n<think>\n"))

        # Explicit levels: low -> low, medium/high -> medium (no instruction block), xhigh/max -> xhigh
        for req_val, expected_marker in (
            ("low", "Reasoning effort is set to low."),
            ("medium", None),
            ("high", None),
            ("xhigh", "Reasoning effort is set to xhigh."),
            ("max", "Reasoning effort is set to xhigh."),
        ):
            m, t, kw = openai_to_messages({"messages": u, "reasoning_effort": req_val})
            rendered = tpl.render(m, tools=t, **kw)
            if expected_marker is None:
                self.assertNotIn("Reasoning effort is set to", rendered)
            else:
                self.assertIn(expected_marker, rendered)

        # enable_thinking=False closes the think block immediately
        m, t, kw = openai_to_messages({"messages": u, "chat_template_kwargs": {"enable_thinking": False}})
        p_off = tpl.render(m, tools=t, **kw)
        self.assertTrue(p_off.endswith("<think>\n\n</think>\n\n"))
        self.assertFalse(tpl.opens_thinking(p_off))

    def test_tool_sampling_presence_penalty_applied_only_with_tools_and_overridable(self):
        captured: list[dict] = []

        class CaptureEngine:
            max_context = 4096
            info = {"engine_kind": "qwen4"}
            stop_ids: set[int] = set()

            def generate(self, ids, max_new, sampling, cancel, embeddings=None):
                captured.append(dict(sampling or {}))
                if False:
                    yield 0

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "loyal-6gb.gguf"
            write_qwen35_header(model)
            tok, tpl = server.gguf_frontend(model)
            preset = json.loads(LOYAL_PRESET.read_text(encoding="utf-8"))
            svc = server.Service(
                CaptureEngine(),
                tok,
                tpl,
                model_name=preset["model_name"],
                sampling_defaults=server.sampling_defaults_from_config(preset),
                tool_sampling_defaults=server.tool_sampling_defaults_from_config(preset),
            )
            # Plain chat -> presence_penalty 0.0
            list(svc.run([1, 2], True, None, 8, {}, threading.Event()))
            self.assertEqual(captured[-1]["presence_penalty"], 0.0)
            self.assertEqual(captured[-1]["temperature"], 1.0)
            self.assertEqual(captured[-1]["top_p"], 0.95)
            self.assertEqual(captured[-1]["top_k"], 20)
            self.assertEqual(captured[-1]["min_p"], 0.0)

            # Request with tools -> presence_penalty 1.5
            tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {}}}]
            list(svc.run([1, 2], True, tools, 8, {}, threading.Event()))
            self.assertEqual(captured[-1]["presence_penalty"], 1.5)

            # Explicit per-request override wins even when tools are present
            list(svc.run([1, 2], True, tools, 8, {"presence_penalty": 0.0}, threading.Event()))
            self.assertEqual(captured[-1]["presence_penalty"], 0.0)

    def test_loyal_preset_launches_with_qwen35_model(self):
        class EngineLaunched(Exception):
            pass

        with TemporaryDirectory() as tmp:
            model = Path(tmp) / "loyal-6gb.gguf"
            write_qwen35_header(model)
            with redirect_stdout(io.StringIO()), patch.object(server, "StrataEngine", side_effect=EngineLaunched) as launch:
                with self.assertRaises(EngineLaunched):
                    server.main([
                        "--engine", "tintero",
                        "--config", str(LOYAL_PRESET),
                        "--model", str(model),
                        "--port", "0",
                    ])
            self.assertEqual(launch.call_args.args, ("build/tintero", ["--model", str(model), "--max-context", "65536"]))
            env = launch.call_args.kwargs["env"]
            self.assertEqual(env["TINTERO_QWEN4_KV_Q8"], "1")
            self.assertEqual(env["TINTERO_QWEN4_MTP"], "0")
            self.assertNotIn("QWEN4_ABLATE_VEC", env)


if __name__ == "__main__":
    unittest.main()
