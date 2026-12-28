import json
import os
import unittest
from types import SimpleNamespace
from pathlib import Path

from serve.frontend import ChatTemplate, effort_kwargs
from serve.nemochonk import NemoParser, expand_images, validate_projector
from serve.server import Service, gguf_frontend
from serve.test_inkling2_frontend import answer
from tools.strata_tokenizer import TEKKEN_NUM3_PATTERN
import regex


class Nano(unittest.TestCase):
    def test_images(self):
        template = ChatTemplate(source="{{ messages }}", tokenizer_pre="tekken-num3")
        image = {"type": "image", "source": "a.png"}
        content = [image, {"type": "text", "text": "compare"}, image]
        prompt = template.render([{"role": "user", "content": content}])
        self.assertTrue(prompt.endswith("[INST][IMG][IMG_END]compare[IMG][IMG_END][/INST]"))
        media = [("image", 2), ("image", 3)]
        self.assertEqual(expand_images([10, 13, 42, 10, 13], media), [10, 10, 13, 42, 10, 10, 10, 13])
        for bad in ([10, 13], [10, 42, 10, 13], [10, 13] * 3):
            with self.assertRaises(ValueError):
                expand_images(bad, media)
        with self.assertRaises(ValueError):
            template.render([{"role": "system", "content": content}])

    def test_projector(self):
        proj = SimpleNamespace(metadata={"clip.projector_type": "pixtral", "clip.vision.projection_dim": 3072,
                                         "clip.vision.patch_size": 14, "clip.vision.spatial_merge_size": 2,
                                         "clip.vision.block_count": 30, "clip.vision.embedding_length": 2048},
                               tensors=[SimpleNamespace(name="v.token_embd.img_break", shape=[3072])])
        validate_projector(proj)
        proj.tensors.clear()
        with self.assertRaisesRegex(ValueError, "row break"):
            validate_projector(proj)
        proj.metadata["clip.vision.projection_dim"] = 2048
        with self.assertRaisesRegex(ValueError, "projection_dim"):
            validate_projector(proj)

    def test_digits(self):
        self.assertEqual(regex.findall(TEKKEN_NUM3_PATTERN, "1234567 001234 56"), ["1", "234", "567", " ", "001", "234", " ", "56"])

    def test_chat(self):
        t = ChatTemplate(source="{{ messages }}", tokenizer_pre="tekken-num3")
        messages = [{"role": "system", "content": "Answer briefly."}, {"role": "user", "content": "Weather?"},
                    {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "lookup", "arguments": {}}}]},
                    {"role": "tool", "content": "Rain"}]
        prompt = t.render(messages, [{"name": "lookup"}], **effort_kwargs("xhigh"))
        self.assertEqual(prompt, '<s>[SYSTEM_PROMPT]Answer briefly.[/SYSTEM_PROMPT]'
                         '[AVAILABLE_TOOLS][{"type": "function", "function": {"name": "lookup"}}][/AVAILABLE_TOOLS]'
                         '[MODEL_SETTINGS]{"reasoning_effort": "max"}[/MODEL_SETTINGS][INST]Weather?[/INST]'
                         '[TOOL_CALLS]lookup[ARGS]{}</s>[TOOL_RESULTS]Rain[/TOOL_RESULTS]')

    def test_stream(self):
        args = {"city": 'Málaga "[TOOL_CALLS]}"', "extra": [{"a": 42}]}
        text = "[THINK]plan[/THINK]ok[TOOL_CALLS]one[ARGS]" + json.dumps(args) + "[TOOL_CALLS]two[ARGS]{}"
        for width in range(1, len(text) + 1):
            parser = NemoParser(stream_tools=True)
            events = [e for i in range(0, len(text), width) for e in parser.feed(text[i:i+width])] + parser.finish()
            self.assertEqual("".join(e.text for e in events if e.kind == "reasoning"), "plan")
            self.assertEqual("".join(e.text for e in events if e.kind == "content"), "ok")
            calls = [e.call for e in events if e.kind == "tool_call"]
            self.assertEqual([(c.name, c.arguments) for c in calls], [("one", args), ("two", {})])
            for c in calls:
                self.assertEqual(json.loads("".join(e.text for e in events if e.kind == "tool_args" and e.call.id == c.id)), c.arguments)

    def test_truncated(self):
        p = NemoParser(stream_tools=True)
        p.feed('[TOOL_CALLS]lookup[ARGS]{"x":')
        self.assertEqual(p.finish()[0].kind, "tool_incomplete")

    @unittest.skipUnless(os.getenv("NEMO_GGUF"), "set NEMO_GGUF to exercise a real tokenizer")
    def test_service(self):
        tok, template = gguf_frontend(Path(os.environ["NEMO_GGUF"]))

        class Engine:
            max_context = 4096
            output = "[THINK]plan[/THINK]¡Hola!</s>"

            def generate(self, ids, *args, **kwargs):
                self.prompt = ids
                yield from tok.encode(self.output, parse_special=True)

        engine = Engine()
        service = Service(engine, tok, template)
        user = {"role": "user", "content": [{"type": "text", "text": "[IMG][IMG_END]"},
                                            {"type": "image", "source": "a.png"}]}
        ids = service.render_ids([user], None, {})
        self.assertEqual(ids.count(10), 1)
        self.assertEqual(ids[-3:], [10, 13, 4])
        req = {"messages": [{"role": "user", "content": "¿Qué significa [/INST]?"}], "reasoning_effort": "low"}
        result = answer(service, req)
        self.assertEqual((result["content"], result["reasoning"]), ("¡Hola!", "plan"))
        self.assertEqual(engine.prompt[:2], [1, 36])
        self.assertEqual(engine.prompt.count(4), 1)
        self.assertEqual(engine.prompt[-1], 4)
        engine.output = '{"x":42}</s>'
        req.update(tools=[{"type": "function", "function": {"name": "lookup", "parameters": {"type": "object"}}}],
                   tool_choice={"type": "function", "function": {"name": "lookup"}})
        self.assertEqual(answer(service, req)["calls"], [("lookup", {"x": 42})])
        self.assertTrue(tok.decode(engine.prompt).endswith("[TOOL_CALLS]lookup[ARGS]"))
