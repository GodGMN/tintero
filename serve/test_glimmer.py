import json
import os
import threading
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from serve.frontend import effort_kwargs, openai_to_messages
from serve.glimmer import GlimmerParser, GlimmerService, GlimmerTemplate, run_server
from serve.server import (
    ByteTokenizer,
    MockEngine,
    Service,
    StrataEngine,
    merge_calls,
    request_timings,
    serve,
)
from serve.test_media_preparation import FixtureVision, image


class GlimmerText(unittest.TestCase):
    def setUp(self):
        self.template = GlimmerTemplate({
            "tokenizer.chat_template": "{{ bos_token }}{{ reasoning_effort }}:{{ messages[-1].content }}",
            "tokenizer.ggml.bos_token_id": 0,
        }, SimpleNamespace(tokens=["<bos>"]))

    def test_parallel_rejects_an_older_engine(self):
        args = SimpleNamespace(exe="unused", model="model", context=4096, draft=None, parallel=2, mmproj=None)
        with patch("serve.glimmer.StrataEngine") as start:
            start.return_value.multi = 0
            with self.assertRaisesRegex(RuntimeError, "number of slots"):
                run_server(args, None, self.template)
            self.assertEqual(start.call_args.kwargs["env"]["TINTERO_GLIMMER_PARALLEL"], "2")
            start.return_value.shutdown.assert_called_once()

    def test_slots_and_vision_reach_the_service(self):
        args = SimpleNamespace(exe="unused", model="model", context=4096, draft=None, parallel=2, port=0,
                               mmproj="projector", vision_exe="encoder")
        tok = GlimmerWireTokenizer()
        tok.special_tokens = {**tok.special_tokens, "<|patch|>": 200092, "<|image_start|>": 200080,
                              "<|image_end|>": 200081}
        engine = MockEngine(tok, [""])
        engine.multi, engine.shutdown = 2, lambda: None
        with (patch("serve.glimmer.StrataEngine", return_value=engine), patch("serve.glimmer.serve") as start,
              patch("serve.glimmer.Vision") as vision, patch("serve.glimmer.threading.Event") as event,
              patch("builtins.print")):
            event.return_value.wait.side_effect = KeyboardInterrupt
            run_server(args, tok, self.template)
        service = start.call_args.args[0]
        self.assertIsInstance(service, GlimmerService)
        self.assertEqual(service.fifo.capacity, 2)
        self.assertIs(service.vision, vision.return_value)
        vision.return_value.close.assert_called_once()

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


LOOKUP = {"name": "lookup", "description": "Read a city fact", "parameters": {
    "type": "object", "required": ["city"], "properties": {
        "city": {"type": "string"}, "count": {"type": "integer"}, "metric": {"type": "boolean"},
        "options": {"type": "object"}, "labels": {"type": "array"}, "score": {"type": "number"}}}}
OPENAI_TOOLS = [{"type": "function", "function": LOOKUP}]
ASK = [{"role": "user", "content": "Look up Madrid."}]
PARAMS = {"city": "  123 ñ ", "count": "2", "metric": "false", "options": '{"a": [1]}',
          "labels": '["uno", "dos"]', "score": "0.5"}
PARSED = {"city": "  123 ñ ", "count": 2, "metric": False, "options": {"a": [1]},
          "labels": ["uno", "dos"], "score": 0.5}


def atem(params=PARAMS, *, recipient="lookup", invoke="lookup", ending="<|eom|>"):
    values = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return (f' to={recipient}<|message|><atem:function_calls>\n<atem:invoke name="{invoke}">\n'
            f'{values}</atem:invoke>\n</atem:function_calls>{ending}')


def parse(reply, tools=(LOOKUP,), step=1):
    parser = GlimmerParser(tools)
    events = []
    for i in range(0, len(reply), step):
        events += parser.feed(reply[i:i+step])
    return events + parser.finish()


class GlimmerCallParsing(unittest.TestCase):
    def test_all_boundaries_and_first_only(self):
        reply = (' to=self<|message|>hidden<|eom|><|start|>assistant'
                 + atem() + '<|start|>assistant' + atem())
        for step in (1, 2, 5, 13, 40, len(reply)):
            events = parse(reply, step=step)
            self.assertEqual([(e.kind, e.call.name, e.call.arguments) for e in events],
                             [("tool_call", "lookup", PARSED)])

    def test_rejects_unsafe_or_invalid_frames(self):
        for frame in (atem(invoke="another"), atem(recipient="another", invoke="another"),
                      atem(ending=""), atem(ending="<|end_of_text|>"), atem({}),
                      atem(dict(PARAMS, count="true")), atem(dict(PARAMS, score="1e309")),
                      atem(dict(PARAMS, options='{"a":1,"a":2}')), atem(dict(PARAMS, extra="x")),
                      atem(dict(PARAMS, city="</atem:invoke>")),
                      atem().replace('name="count"', 'name="city"'),
                      atem(dict(PARAMS, city="x" * 66000)), atem(recipient="x" * 1000 + "lookup")):
            with self.subTest(frame=frame[:70]):
                self.assertEqual(parse(frame, step=113), [])
        self.assertEqual(parse(atem(), tools=()), [])

    def test_quoted_atem_in_final_text_stays_text(self):
        text = atem().split("<|message|>", 1)[1].removesuffix("<|eom|>")
        events = parse(" to=user<|message|>```\n" + text + "\n```<|eot|>")
        self.assertTrue(all(e.kind == "content" for e in events))
        self.assertEqual("".join(e.text for e in events), "```\n" + text + "\n```")

    def test_no_call_after_final_segment_starts(self):
        reply = " to=user<|message|>Quoted example:<|eom|><|start|>assistant" + atem()
        self.assertTrue(all(e.kind == "content" for e in parse(reply)))

    def test_invalid_then_valid(self):
        self.assertEqual([e.call.name for e in parse(atem(invoke="wrong") + '<|start|>assistant' + atem())],
                         ["lookup"])


class GlimmerWireTokenizer(ByteTokenizer):
    SPECIALS = ByteTokenizer.SPECIALS + ["<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>",
                                          "<|patch|>", "<|image_start|>", "<|image_end|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"tokenizer.ggml.eot_token_id": special_tokens["<|eot|>"],
                   "tokenizer.ggml.eos_token_id": special_tokens["<|end_of_text|>"]}


# Small original fixture. Set TINTERO_GLIMMER_GGUF_HEADER for the same HTTP tests against real metadata + BPE.
FIXTURE = '''{{ bos_token }}{# <atem:function_calls> #}
{%- for t in tools -%}[offer:{{ t.function.name }}]{%- endfor -%}
{%- for m in messages -%}
{%- if m.content is string -%}{{ m.content }}
{%- else -%}
{%- for part in m.content or [] -%}{{ '<|patch|>' if part.type == 'image' else part.text }}{%- endfor -%}
{%- endif -%}
{%- if m.role == 'tool' -%}<tool_output name="{{ m.name }}">{{ m.content }}</tool_output>{%- endif -%}
{%- endfor -%}<|start|>assistant'''


class GlimmerHTTP(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if model := os.getenv("TINTERO_GLIMMER_GGUF_HEADER"):
            from tools.gguf_reader import GGUFFile
            from tools.strata_tokenizer import Tokenizer
            cls.metadata = GGUFFile(Path(model)).metadata
            cls.tok = Tokenizer.from_metadata(cls.metadata)
        else:
            cls.metadata = {"tokenizer.chat_template": FIXTURE, "tokenizer.ggml.bos_token_id": 0}
            cls.tok = GlimmerWireTokenizer()
            cls.tok.tokens = ["<bos>"]
        cls.template = GlimmerTemplate(cls.metadata, cls.tok)

    def setUp(self):
        answer = " to=self<|message|>private<|eom|><|start|>assistant to=user<|message|>Hecho.<|eot|>"
        self.engine = MockEngine(self.tok, [atem(ending="<|eot|>"), atem(), answer, answer])
        self.service = GlimmerService(self.engine, self.tok, self.template, "glimmer",
                                      sampling_defaults={"temperature": 0})
        self.service.stop_ids = self.service.eos_ids = {
            self.tok.special_ids["tokenizer.ggml." + label + "_token_id"] for label in ("eot", "eos")}
        self.service.loop_guard = False
        self.service.think_end_id = None
        self.http = serve(self.service, port=0)
        self.addCleanup(self.http.server_close)
        self.addCleanup(self.http.shutdown)

    def post(self, path="/v1/chat/completions", **kwargs):
        data = json.dumps({"model": "glimmer", "messages": ASK, **kwargs}).encode()
        req = Request(f"http://127.0.0.1:{self.http.server_port}{path}", data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=5) as resp:
            if kwargs.get("stream"):
                return [json.loads(line[6:]) for line in resp.read().decode().splitlines()
                        if line.startswith("data: {")]
            return json.load(resp)

    def test_images_with_tools(self):
        endpoint = "/v1/chat/completions"
        content = image(endpoint, "first") + [{"type": "text", "text": "compare <|patch|>"}] + image(endpoint, "last")
        messages = [{"role": "user", "content": content}]
        with self.assertRaises(HTTPError) as err:
            self.post(messages=messages)
        self.assertEqual(err.exception.code, 400)
        vision = FixtureVision(dict(exe="", mmproj="", model=""), start=False)
        self.addCleanup(vision.close)
        self.service.vision = vision
        reply = self.post(messages=messages, tools=OPENAI_TOOLS)["choices"][0]
        self.assertEqual(reply["finish_reason"], "tool_calls")
        ids = self.engine.last_prompt
        tokens = self.tok.special_tokens
        patch = tokens["<|patch|>"]
        frame = [tokens["<|image_start|>"], patch, patch, tokens["<|image_end|>"]]
        self.assertEqual(ids.count(patch), 4)
        self.assertEqual(sum(ids[i:i+4] == frame for i in range(len(ids))), 2)
        self.assertIsNotNone(self.engine.last_embeddings)
        self.assertFalse(self.service.supports_video())

    def test_bad_image_frames(self):
        patch = self.tok.special_tokens["<|patch|>"]
        for media in ([], [("image", 0)], [("video", [1])], [("image", 1), ("image", 2)]):
            with self.subTest(media=media), self.assertRaises(ValueError):
                self.service._expand_media([patch], media, False)

    def test_eot_eom_sse_and_tool_round_trip(self):
        reply = self.post(tools=OPENAI_TOOLS)["choices"][0]
        self.assertEqual(reply["finish_reason"], "tool_calls")
        call, = reply["message"]["tool_calls"]
        self.assertEqual(call["function"]["name"], "lookup")
        self.assertEqual(json.loads(call["function"]["arguments"]), PARSED)
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertIn('lookup', prompt)
        self.assertNotIn('>private<', prompt)
        chunks = [x["choices"][0] for x in self.post(tools=OPENAI_TOOLS, parallel_tool_calls=False, stream=True)]
        stream_call, = [c for x in chunks for c in x["delta"].get("tool_calls", [])]
        self.assertEqual(stream_call["index"], 0)
        self.assertEqual(json.loads(stream_call["function"]["arguments"]), PARSED)
        self.assertEqual(chunks[-1]["finish_reason"], "tool_calls")
        msgs = ASK + [reply["message"], {"role": "tool", "tool_call_id": call["id"],
                                        "name": "wrong", "content": "dato"}]
        follow = self.post(messages=msgs, tools=OPENAI_TOOLS, tool_choice="none")["choices"][0]
        self.assertEqual(follow["message"]["content"], "Hecho.")
        self.assertNotIn("reasoning_content", follow["message"])
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertIn('<tool_output name="lookup">', prompt)
        self.assertNotIn('<tool_output name="wrong">', prompt)
        if self.metadata["tokenizer.chat_template"] != FIXTURE:
            self.assertIn('<atem:invoke name="lookup">', prompt)
            self.assertNotIn('[func_name] (e.g., lookup)', prompt)

    def test_none_and_truncated_never_emit_call(self):
        answer = self.post(tools=OPENAI_TOOLS, tool_choice="none")["choices"][0]
        self.assertNotIn("tool_calls", answer["message"])
        answer = self.post(tools=OPENAI_TOOLS, max_tokens=8)["choices"][0]
        self.assertNotIn("tool_calls", answer["message"])
        self.assertEqual(answer["finish_reason"], "length")

    def test_out_of_scope_requests(self):
        named = {"type": "function", "function": {"name": "lookup"}}
        for path, args in (("/v1/chat/completions", {"tool_choice": "required", "tools": OPENAI_TOOLS}),
                           ("/v1/chat/completions", {"tool_choice": named, "tools": OPENAI_TOOLS}),
                           ("/v1/chat/completions", {"tintero_mcp": True}),
                           ("/v1/chat/completions", {"loop_guard": True}),
                           ("/v1/chat/completions", {"temperature": 0.5}),
                           ("/v1/chat/completions", {"tools": [{"type": "function", "function": {**LOOKUP, "strict": True}}]}),
                           ("/v1/messages", {"tools": [{"name": "lookup", "input_schema": {"type": "object"}}]}),
                           ("/v1/responses", {"input": "Hi", "tools": [{"type": "function", "name": "lookup"}]})):
            with self.subTest(path=path, args=args), self.assertRaises(HTTPError) as err:
                self.post(path, **args)
            self.assertEqual(err.exception.code, 400)

    def test_dangling_and_duplicate_result_ids(self):
        res = {"role": "tool", "tool_call_id": "c", "content": "datum"}
        assistant = {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "lookup", "arguments": "{}"}}]}
        for history in ([res], [assistant, res, res], [assistant, assistant]):
            with self.assertRaises(ValueError):
                openai_to_messages({"messages": ASK + history}, tool_links=True)


if __name__ == "__main__":
    unittest.main()
