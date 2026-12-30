"""serve/test_restore_reasoning.py - restore client-dropped reasoning_content for KV prefix reuse."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class RestoreReasoning(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "<think>\nmy private plan\n</think>\n\nthe answer", max_context=8192)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()

    def chat(self, messages, stream=False):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages, "stream": stream}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_dropped_thinking_comes_back(self):
        for stream in (False, True):
            with self.subTest(stream=stream):
                self.svc.recent_reasoning.clear()
                self.chat([{"role": "user", "content": "q1"}], stream)
                prompt = self.chat(
                    [
                        {"role": "user", "content": "q1"},
                        {"role": "assistant", "content": "the answer"},
                        {"role": "user", "content": "q2"},
                    ],
                    stream,
                )
                self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)

    def test_client_thinking_and_unknown_answers_stay(self):
        self.chat([{"role": "user", "content": "q1"}])
        prompt = self.chat(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "the answer", "reasoning_content": "theirs"},
                {"role": "user", "content": "q2"},
            ]
        )
        self.assertIn("<think>\ntheirs\n</think>\n\nthe answer", prompt)
        prompt = self.chat(
            [
                {"role": "user", "content": "q1"},
                {"role": "assistant", "content": "another answer"},
                {"role": "user", "content": "q2"},
            ]
        )
        self.assertIn("<think>\n\n</think>\n\nanother answer", prompt)

    def test_dropped_thinking_survives_ephemeral_tail_reminder(self):
        anchor = "<live_anchor>" + ("remember the current goal and constraints; " * 8) + "</live_anchor>"
        self.chat([
            {"role": "user", "content": "actual user question"},
            {"role": "user", "content": anchor},
        ])
        prompt = self.chat([
            {"role": "user", "content": "actual user question"},
            {"role": "assistant", "content": "the answer"},
            {"role": "user", "content": "follow-up"},
        ])
        self.assertIn("<think>\nmy private plan\n</think>\n\nthe answer", prompt)


class RestoreReasoningSameAnswer(unittest.TestCase):
    """Two replies with the same answer and different thinking: each turn gets its own back."""

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            ["<think>\nplan one\n</think>\n\nok", "<think>\nplan two\n</think>\n\nok"],
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()
        self.engine.turns, self.engine.script = 0, self.engine.scripts[0]

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            r.read()
        return self.tok.decode(self.engine.last_prompt)

    def test_each_turn_gets_its_own_thinking(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("first question")])
        self.chat([u("first question"), ok, u("second question")])
        prompt = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        one, two = prompt.index("plan one"), prompt.index("plan two")
        self.assertLess(prompt.index("first question"), one)
        self.assertLess(one, prompt.index("second question"))
        self.assertLess(prompt.index("second question"), two)

    def test_a_turn_without_its_own_thinking_gets_none(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        self.chat([u("question x")])
        prompt = self.chat([u("question y"), ok, u("question z")])
        self.assertNotIn("plan", prompt)

    def test_each_turn_with_ephemeral_tail_gets_its_own_thinking(self):
        u = lambda s: {"role": "user", "content": s}
        ok = {"role": "assistant", "content": "ok"}
        anchor = u("<live_anchor>" + ("keep focused on the task; " * 8) + "</live_anchor>")
        self.chat([u("first question"), anchor])
        self.chat([u("first question"), ok, u("second question"), anchor])
        prompt = self.chat([u("first question"), ok, u("second question"), ok, u("third question")])
        one, two = prompt.index("plan one"), prompt.index("plan two")
        self.assertLess(prompt.index("first question"), one)
        self.assertLess(one, prompt.index("second question"))
        self.assertLess(prompt.index("second question"), two)


class RestoreReasoningToolCall(unittest.TestCase):
    """A tool-call turn has no answer text: its thinking is matched by normalized call name and arguments."""

    TOOLS = [
        {
            "type": "function",
            "function": {
                "name": "get",
                "description": "d",
                "parameters": {"type": "object", "properties": {"q": {"type": "string"}}},
            },
        }
    ]

    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(
            cls.tok,
            "<think>\nplan the call\n</think>\n\n<tool_call>\n<function=get>\n<parameter=q>\nx\n"
            "</parameter>\n</function>\n</tool_call>",
            max_context=8192,
        )
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def setUp(self):
        self.svc.recent_reasoning.clear()

    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/v1/chat/completions",
            data=json.dumps({"messages": messages, "tools": self.TOOLS}).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=30) as r:
            body = json.loads(r.read())
        return body, self.tok.decode(self.engine.last_prompt)

    def test_tool_call_turn_gets_its_own_thinking(self):
        body, _ = self.chat([{"role": "user", "content": "find x"}])
        calls = body["choices"][0]["message"]["tool_calls"]
        _, prompt = self.chat(
            [
                {"role": "user", "content": "find x"},
                {"role": "assistant", "content": None, "tool_calls": calls},
                {"role": "tool", "tool_call_id": calls[0]["id"], "content": "x is 1"},
            ]
        )
        self.assertIn("<think>\nplan the call\n</think>", prompt)


if __name__ == "__main__":
    unittest.main()
