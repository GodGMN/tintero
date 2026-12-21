import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.frontend import effort_kwargs
from serve.glimmer import GlimmerParser, GlimmerTemplate, run_server
from serve.server import (
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    merge_calls,
    request_timings,
)


class GlimmerText(unittest.TestCase):
    def setUp(self):
        self.template = GlimmerTemplate({
            "tokenizer.chat_template": "{{ bos_token }}{{ reasoning_effort }}:{{ messages[-1].content }}",
            "tokenizer.ggml.bos_token_id": 0,
        }, SimpleNamespace(tokens=["<bos>"]))

    def test_parallel_rejects_an_older_engine(self):
        args = SimpleNamespace(exe="unused", model="model", context=4096, draft=None, parallel=2)
        with patch("serve.server.StrataEngine") as start:
            start.return_value.multi = 0
            with self.assertRaisesRegex(RuntimeError, "number of slots"):
                run_server(args, None, self.template)
            self.assertEqual(start.call_args.kwargs["env"]["TINTERO_GLIMMER_PARALLEL"], "2")
            start.return_value.shutdown.assert_called_once()

    def test_shared_pass_metrics(self):
        engine = StrataEngine("unused", [], start=False)
        engine._parse_done("DONE 7 128 9.5 2.5 length 2 4 64 shared=3 tier=disk")
        first = engine.last
        engine._parse_done("DONE 7 135 0.1 2.5 length 2 4 128 shared=1 tier=gpu")
        timings = request_timings(128, 14, merge_calls([first, engine.last]))
        self.assertEqual(timings["shared_rounds"], 4)
        self.assertEqual(timings["cache_tier"], "disk")
        engine._parse_done("DONE 7 128 9.5 2.5 length 2 4 64 tier=ram")
        self.assertEqual(engine.last["cache_tier"], "ram")
        engine._parse_done("DONE 7 128 9.5 2.5 length 2 4 0")
        self.assertNotIn("cache_tier", request_timings(128, 7, engine.last))
        self.assertNotIn("shared_rounds", request_timings(128, 7, engine.last))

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
