import threading
import unittest
from types import SimpleNamespace

from serve.frontend import effort_kwargs
from serve.glimmer import GlimmerParser, GlimmerTemplate
from serve.server import ByteTokenizer, MockEngine, Service


class GlimmerText(unittest.TestCase):
    def setUp(self):
        self.template = GlimmerTemplate({
            "tokenizer.chat_template": "{{ bos_token }}{{ reasoning_effort }}:{{ messages[-1].content }}",
            "tokenizer.ggml.bos_token_id": 0,
        }, SimpleNamespace(tokens=["<bos>"]))

    def test_effort(self):
        for level in ("low", "medium", "high", "xhigh"):
            self.assertEqual(self.template.render([{"content": "Hi"}], **effort_kwargs(level)),
                             f"<bos>{level}:Hi")
        with self.assertRaises(ValueError):
            self.template.render([], tools=[{"name": "example"}])
        with self.assertRaises(ValueError):
            self.template.render([], enable_thinking=False)

    def test_segment_boundaries(self):
        reply = (" to=self<|message|>private<|eom|><|start|>assistant to=commentary<|message|>hold"
                 "<|eom|><|start|>assistant to=user<|message|>42<|eot|>")
        for i in range(len(reply)+1):
            parser = GlimmerParser()
            events = parser.feed(reply[:i]) + parser.feed(reply[i:]) + parser.finish()
            self.assertEqual("".join(e.text for e in events), "42")
            self.assertTrue(all(e.kind == "content" for e in events))

    def test_incomplete(self):
        for reply in (" to=self<|message|>hidden", " to=user<|mess", " to=other<|message|>unknown"):
            parser = GlimmerParser()
            self.assertEqual(parser.feed(reply) + parser.finish(), [])

    def test_service_stream(self):
        tokenizer = ByteTokenizer()
        engine = MockEngine(tokenizer, " to=self<|message|>hidden<|eom|><|start|>assistant to=user<|message|>sí<|eot|>")
        service = Service(engine, tokenizer, self.template, "glimmer")
        service.loop_guard = False
        events = list(service.run([1], True, [], 200, {}, threading.Event()))
        answer = "".join(e.text for kind, e in events if kind == "event")
        self.assertEqual(answer, "sí")
        self.assertEqual(events[-1][0], "done")


if __name__ == "__main__":
    unittest.main()
