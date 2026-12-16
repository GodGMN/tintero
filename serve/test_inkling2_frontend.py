"""serve/test_inkling2_frontend.py - Inkling-2-Small in the frontend and the server: thinkingmachines' own chat
template detected and rendered at every level a client names (its effort_map's names, thinking off as "none"), the
messages it refuses as clients send them (a tool call's arguments as a JSON string, None content) taken, its answers
- typed segments, not tags - read into reasoning, answer and tool calls however the stream is cut, its end of turn
a stop, a required tool call opened in its own form, and pictures refused in plain words (tintero has no vision
tower yet).

    python -m unittest serve.test_inkling2_frontend

Offline, no GPU: the template is tools/ik2/chat_template.jinja, the tokenizer a small stand-in with the template's
marks as single tokens, the engine a scripted one.
"""
from __future__ import annotations

import base64
import hashlib
import json
import shutil
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from pathlib import Path

from serve import loop_guard, server
from serve.frontend import ChatTemplate, InklingRewriter, OutputParser, effort_kwargs, inkling_messages, \
    openai_to_messages
from serve.server import ByteTokenizer, Service
from serve.test_multi import script_exe

ROOT = Path(__file__).resolve().parents[1]
PUBLIC = ROOT / "tools" / "ik2" / "chat_template.jinja"
PUBLIC_SHA256 = "e9cfd8e75d1272633c2e72b3cc76e99567e2bc8912b960483aed483ad35d54c7"
USER, MODEL, SYSTEM, TOOL = "<|message_user|>", "<|message_model|>", "<|message_system|>", "<|message_tool|>"
THINK, TEXT, CALL, END = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>", "<|end_message|>"
EOS = "<|content_model_end_sampling|>"
IMAGE, IMAGE_PAD = "<|content_image|>", "<|unused_200054|>"
EFFORT = "<|message_system|><|content_text|>Thinking effort level: "
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "The weather of a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                   "required": ["city"]}}}]
ASK = [{"role": "user", "content": "Weather in Paris?"}]
PICTURE = {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                       {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}


def public() -> ChatTemplate:
    return ChatTemplate(PUBLIC)


def call(name, args) -> str:
    """A tool call as the model writes it (and its template renders a past one)."""
    return MODEL + name + CALL + json.dumps({"name": name, "args": args}, separators=(",", ":")) + END


class InkTok(ByteTokenizer):
    """ByteTokenizer with the template's marks as one token each; its eos the end of sampling (the GGUF's)."""
    SPECIALS = ByteTokenizer.SPECIALS + [USER, MODEL, SYSTEM, TOOL, THINK, TEXT, CALL, END, EOS, "<|content_xml|>",
                                         IMAGE, IMAGE_PAD]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": special_tokens[EOS]}


class Scripted:
    """Request k's answer is scripts[k] (the last one again after that), then the end of sampling.  Records every
    prompt.  Like tintero: no logprobs, no logit bias, one conversation."""

    def __init__(self, tok, *scripts):
        self.tok, self.max_context, self.scripts = tok, 32768, scripts
        self.prompts, self.sampling, self.generated = [], [], []
        self.info = {"engine": "ik2", "engine_kind": "ik2"}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.prompts.append(list(ids))
        self.sampling.append(dict(sampling or {}))
        text = self.scripts[min(len(self.prompts), len(self.scripts)) - 1]
        self.generated.append([])
        for t in (self.tok.encode(text, parse_special=True) + [self.tok.special_tokens[EOS]])[:max_new]:
            self.generated[-1].append(t)
            yield t


def service(*scripts, model_name="inkling-2-small"):
    tok = InkTok()
    eng = Scripted(tok, *scripts)
    return Service(eng, tok, public(), model_name=model_name), eng, tok


def answer(svc, req):
    msgs, tools, kw = openai_to_messages(req)
    ids, thinking, max_new = svc.prepare(msgs, tools, kw, req.get("max_tokens", 500))
    sampling = {"thinking_budget": req.get("thinking_budget")}
    sampling.update({k: kw.get(k) for k in ("_prefill", "_blocked", "_think_resume")})
    events, done = [], None
    for kind, x in svc.run(ids, thinking, tools, max_new, sampling, threading.Event()):
        if kind == "event":
            events.append(x)
        elif kind == "done":
            done = x
    return {"content": "".join(e.text for e in events if e.kind == "content"),
            "reasoning": "".join(e.text for e in events if e.kind == "reasoning"),
            "calls": [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"], "done": done}


class Template(unittest.TestCase):
    def test_public_copy(self):   # (line endings aside: a checkout may rewrite them)
        raw = PUBLIC.read_bytes().replace(b"\r\n", b"\n")
        self.assertEqual(hashlib.sha256(raw).hexdigest(), PUBLIC_SHA256)

    def test_detected(self):
        t = public()
        self.assertTrue(t.inkling)
        self.assertTrue(t.keeps_thinking)
        self.assertFalse(t.qwen)

    def test_other_templates_are_not(self):
        self.assertFalse(ChatTemplate(ROOT / "serve/chat_template.jinja").inkling)

    def test_levels(self):
        # its own names reach it as they are; thinking off is its "none" (0); none named: its default, 0.9
        t = public()
        for word, num in (("none", "0"), (False, "0"), ("off", "0"), ("minimal", "0"), ("low", "0.2"),
                          ("medium", "0.7"), ("high", "0.9"), ("xhigh", "0.99"), ("max", "0.99"), ("auto", "0.9"),
                          (None, "0.9")):
            with self.subTest(word=word):
                out = t.render(ASK, **effort_kwargs(word))
                self.assertIn(EFFORT + num + END, out)
                self.assertFalse(t.opens_thinking(out))   # (the model opens its own segments)

    def test_render(self):
        out = public().render([{"role": "system", "content": "Be terse."}] + ASK)
        self.assertEqual(out, SYSTEM + TEXT + "Be terse." + END + EFFORT + "0.9" + END + USER + TEXT +
                         "Weather in Paris?" + END)

    def test_history_as_clients_send_it(self):
        # a past call's arguments as a JSON string (OpenAI's form) and its content None: the template refuses both
        # as given - they go in as an object and ""; the same prompt as the canonical form
        t = public()
        flat = [x["function"] for x in TOOLS]
        tc = {"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": '{"days": 2, "city": "Paris"}'}}
        given = ASK + [{"role": "assistant", "content": None, "reasoning_content": "Look it up.", "tool_calls": [tc]},
                       {"role": "tool", "tool_call_id": "c1", "content": '{"temp": 21}'}]
        canon = json.loads(json.dumps(given))
        canon[1]["content"] = ""
        canon[1]["tool_calls"][0]["function"]["arguments"] = {"city": "Paris", "days": 2}
        out = t.render(given, tools=flat)
        self.assertEqual(out, t.template.render(messages=canon, tools=TOOLS, add_generation_prompt=True))
        self.assertIn('<|message_system|>tool_declare<|content_xml|>[{"description":"The weather of a city."', out)
        self.assertIn(MODEL + THINK + "Look it up." + END + call("get_weather", {"city": "Paris", "days": 2}) + EOS,
                      out)
        self.assertIn(TOOL + "get_weather" + TEXT + '{"temp": 21}' + END, out)

    def test_messages(self):
        got = inkling_messages([{"role": "developer", "content": "x"},
                                {"role": "assistant", "content": None, "reasoning": "r", "tool_calls": [
                                    {"function": {"name": "f", "arguments": ""}},
                                    {"function": {"name": "g", "arguments": "not json"}}]}])
        self.assertEqual(got[0], {"role": "system", "content": "x"})
        self.assertEqual((got[1]["content"], got[1]["reasoning_content"]), ("", "r"))
        self.assertEqual([c["function"]["arguments"] for c in got[1]["tool_calls"]], [{}, {"_raw": "not json"}])


class Parser(unittest.TestCase):
    OUT = {
        "think+text": (MODEL + THINK + "Let me see." + END + MODEL + TEXT + "The answer is 4." + END + EOS,
                       "Let me see.", "The answer is 4.", []),
        "text only": (MODEL + TEXT + "Hi there!" + END + EOS, "", "Hi there!", []),
        "plain": ("Just words.", "", "Just words.", []),
        "think+call": (MODEL + THINK + "Need it." + END +
                       call("get_weather", {"city": "a <b> \"c\"", "days": 3, "opts": {"x": [1, 2]}}) + EOS,
                       "Need it.", "", [("get_weather", {"city": "a <b> \"c\"", "days": 3, "opts": {"x": [1, 2]}})]),
        "text+call": (MODEL + TEXT + "Looking." + END + call("get_weather", {"city": "Rome"}) + EOS,
                      "", "Looking.", [("get_weather", {"city": "Rome"})]),
    }

    def feed(self, text, thinking, step):
        p, events = OutputParser(thinking=thinking, tools=[t["function"] for t in TOOLS], stream_tools=True,
                                 inkling=True), []
        for i in range(0, len(text), step):
            events += p.feed(text[i:i + step])
        events += p.finish()
        return ("".join(e.text for e in events if e.kind == "reasoning"),
                "".join(e.text for e in events if e.kind == "content").strip(),
                [(e.call.name, e.call.arguments) for e in events if e.kind == "tool_call"])

    def test_however_cut(self):
        for name, (text, reasoning, content, calls) in self.OUT.items():
            for thinking in (False, True):
                for step in (1, 2, 3, 7, 1000):
                    with self.subTest(name=name, thinking=thinking, step=step):
                        self.assertEqual(self.feed(text, thinking, step), (reasoning, content, calls))

    def test_recover_call_envelope(self):
        args = {"city": 'Paris, "args": {}', "days": 0, "opts": [None, False, {"x": "<b>"}]}
        value = json.dumps(args)
        for body in (
            '{"name":"get_weather""args":' + value + '}',
            '{"name":"get_weather" ,,"args":' + value + '}',
            '{"name":"get_weather", "args"' + value + '}',
            '{"name":"get_weather","args"::' + value + '}',
            '{"name":"get_weather","arguments":' + value + '} trailing',
            '{"name":"get_weather","arguments":' + json.dumps(value) + '}',
            '{"name":"get_weather","args":' + value,
            '{"name":"get_weather","args":' + value + ',}',
            value,
        ):
            with self.subTest(body=body):
                self.assertEqual(self.feed(MODEL + "get_weather" + CALL + body + END, False, 2),
                                 ("", "", [("get_weather", args)]))

    def test_invalid_arguments_stay_text(self):
        for body in ('{"name":"get_weather"}', 'null', '{"args":false}', '{"args":[]}', '{"args":null}',
                     '{"name":"get_weather""args":{"city":}}', '{"arguments":"{"}',
                     '{"args":{},"arguments":{}}', '{"args":{},"args":{"city":"Paris"}}',
                     '{"args":{}}{"args":{"city":"Paris"}}'):
            with self.subTest(body=body):
                self.assertEqual(self.feed(MODEL + "get_weather" + CALL + body + END, True, 1),
                                 ("", body, []))

    def test_unfinished_call_is_text(self):
        r = InklingRewriter(thinking=False)
        out = r.feed(MODEL + "get_weather" + CALL + '{"name":"get_weather","args":{"ci') + r.finish()
        self.assertEqual(out, '{"name":"get_weather","args":{"ci')


class Serving(unittest.TestCase):
    def test_budget_counts_payload_across_segments(self):
        head = MODEL + THINK + "a" + END + MODEL + THINK + "bc"
        for guard in (True, False):
            with self.subTest(guard=guard):
                svc, eng, tok = service(head + "def", "OK" + END, model_name="inkling-2-mini")
                svc.loop_guard = guard
                svc.think_budget = 3
                self.assertTrue(svc.think_budget_info()["supported"])
                got = answer(svc, {"messages": ASK})
                self.assertEqual((got["reasoning"], got["content"]), ("abc", "OK"))
                self.assertEqual(eng.prompts[1], eng.prompts[0] + tok.encode(head + END + MODEL + TEXT,
                                                                            parse_special=True))

    def test_budget_preserves_natural_transition_and_disabled_requests(self):
        script = MODEL + THINK + "why" + END + MODEL + TEXT + "OK" + END
        for fields, default in (({}, 0), ({"thinking_budget": None}, 0), ({"thinking_budget": 4}, 1),
                                ({"thinking_budget": 0}, 1)):
            with self.subTest(fields=fields):
                svc, eng, _ = service(script)
                svc.think_budget = default
                got = answer(svc, {"messages": ASK, **fields})
                self.assertEqual((got["reasoning"], got["content"]), ("why", "OK"))
                self.assertEqual(len(eng.prompts), 1)
        svc, eng, _ = service("OK" + END)
        svc.think_budget = 1
        got = answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        self.assertEqual((got["reasoning"], got["content"], len(eng.prompts)), ("", "OK", 1))

    def test_budget_reserves_room_for_answer(self):
        svc, eng, _ = service(MODEL + THINK + "abcdefghijklmnopqrstuvwxyz", "OK" + END)
        got = answer(svc, {"messages": ASK, "thinking_budget": 1000, "max_tokens": 20})
        self.assertEqual((got["reasoning"], got["content"]), ("abcdefghij", "OK"))
        self.assertEqual(got["done"]["reasoning_tokens"], 10)
        self.assertLessEqual(got["done"]["completion_tokens"], 20)
        self.assertEqual(len(eng.prompts), 2)

    def test_budget_over_http(self):
        for path in ("chat/completions", "messages", "responses"):
            for stream in (False, True):
                with self.subTest(path=path, stream=stream):
                    svc, eng, _ = service(MODEL + THINK + "abcdef", "OK" + END, model_name="inkling-2-mini")
                    httpd = server.serve(svc, port=0)
                    try:
                        body = {"input": "Hi", "max_output_tokens": 20} if path == "responses" else {
                            "messages": ASK, "max_tokens": 20}
                        body.update(thinking_budget=3, stream=stream)
                        req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
                        with urllib.request.urlopen(req, timeout=10) as response:
                            wire = response.read().decode()
                        if stream:
                            frames = [json.loads(line[6:]) for line in wire.splitlines()
                                      if line.startswith("data: ") and line != "data: [DONE]"]
                        if path == "chat/completions":
                            parts = [f["choices"][0]["delta"] for f in frames if f["choices"]] if stream else [
                                json.loads(wire)["choices"][0]["message"]]
                            reasoning, content = ("".join(p.get(key) or "" for p in parts)
                                                  for key in ("reasoning_content", "content"))
                        elif path == "messages":
                            parts = [f["delta"] for f in frames if f["type"] == "content_block_delta"] if stream else (
                                json.loads(wire)["content"])
                            reasoning, content = ("".join(p.get(key, "") for p in parts) for key in ("thinking", "text"))
                        else:
                            result = frames[-1]["response"] if stream else json.loads(wire)
                            reasoning, content = [item["content"][0]["text"] for item in result["output"]]
                        self.assertEqual((reasoning, content), ("abc", "OK"))
                        self.assertEqual(len(eng.prompts), 2)
                    finally:
                        httpd.shutdown()
                        httpd.server_close()

    def test_disabled_reasoning_over_http(self):
        for path in ("chat/completions", "messages", "responses"):
            for stream in (False, True):
                for with_tools in (False, True):
                    with self.subTest(path=path, stream=stream, tools=with_tools):
                        fn = TOOLS[0]["function"]
                        follow = call(fn["name"], {"city": "Paris"}) if with_tools else "OK" + END
                        svc, eng, tok = service(MODEL + THINK + "secret draft", follow, model_name="inkling-2-mini")
                        httpd = server.serve(svc, port=0)
                        try:
                            if path == "responses":
                                body = {"input": "Hi", "reasoning": {"effort": 0.0}}
                                tools = [{"type": "function", **fn}]
                            elif path == "messages":
                                body = {"messages": ASK, "max_tokens": 200, "thinking": {"type": "disabled"}}
                                tools = [{"name": fn["name"], "input_schema": fn["parameters"]}]
                            else:
                                body = {"messages": ASK, "reasoning_effort": "none"} if stream else {
                                    "messages": ASK, "chat_template_kwargs": {"enable_thinking": False}}
                                tools = TOOLS
                            if with_tools:
                                body["tools"] = tools
                            body.update(stream=stream, thinking_budget=5)
                            req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                                                         json.dumps(body).encode(), {"Content-Type": "application/json"})
                            with urllib.request.urlopen(req, timeout=10) as response:
                                wire = response.read().decode()
                            self.assertNotIn("secret", wire)
                            reasoning_field = {"responses": '"type": "reasoning"', "messages": '"thinking_delta"',
                                               "chat/completions": '"reasoning_content"'}[path]
                            self.assertNotIn(reasoning_field, wire)
                            if stream and not with_tools and path != "responses":
                                frames = [json.loads(line[6:]) for line in wire.splitlines()
                                          if line.startswith("data: ") and line != "data: [DONE]"]
                                if path == "messages":
                                    content = [f["delta"]["text"] for f in frames if f["type"] == "content_block_delta"]
                                else:
                                    content = [f["choices"][0]["delta"].get("content", "") for f in frames if f["choices"]]
                                self.assertEqual("".join(content), "OK")
                            else:
                                self.assertIn("get_weather" if with_tools else "OK", wire)
                            self.assertEqual(tok.decode(eng.generated[0]), MODEL + THINK)
                            if with_tools:
                                self.assertIn({"responses": "function_call", "messages": "tool_use",
                                               "chat/completions": "tool_calls"}[path], wire)
                                self.assertIn("Paris", wire)
                            self.assertEqual(len(eng.prompts), 2)
                            close = END if with_tools else END + MODEL + TEXT
                            self.assertEqual(tok.decode(eng.prompts[1][len(eng.prompts[0]):]), MODEL + THINK + close)
                        finally:
                            httpd.shutdown()
                            httpd.server_close()

    def test_numeric_zero_and_disabled_tools(self):
        for effort in (0, 0.0):
            svc, eng, tok = service(MODEL + THINK + "secret", "OK" + END)
            svc.loop_guard = False
            got = answer(svc, {"messages": ASK, "tools": TOOLS, "tool_choice": "none", "reasoning_effort": effort})
            self.assertEqual((got["reasoning"], got["done"]["reasoning_tokens"], got["content"]), ("", 0, "OK"))
            self.assertTrue(tok.decode(eng.prompts[0]).endswith(MODEL + TEXT))

    def test_repeated_reasoning_can_finish_with_its_own_answer(self):
        draft = "Check hours at the end of each month. " * 3
        svc, eng, _ = service(MODEL + THINK + draft + END + MODEL + TEXT + "July." + END)
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"]), (draft, "July."))
        self.assertEqual(len(eng.prompts), 1)

    def test_persistent_thinking_loop_resumes_in_a_text_segment(self):
        draft = "Compare calendar invitations in both time zones. " * 5
        svc, eng, tok = service(MODEL + THINK + draft, draft, draft, "July." + END)
        got = answer(svc, {"messages": ASK})
        self.assertEqual(got["content"], "July.")
        self.assertTrue(tok.decode(eng.prompts[-1]).endswith(END + MODEL + TEXT))
        self.assertEqual(svc.loop_guard_counts["thinking_closed"], 1)

    def test_guard_retries_report_the_first_native_prefill(self):
        block = "Compare calendar invitations in both time zones. " * 5
        svc, eng, _ = service(MODEL + THINK + block, block, block, "July." + END)
        generate, reports = eng.generate, []

        def timed(ids, max_new, sampling, cancel, embeddings=None):
            generated = 0
            try:
                for token in generate(ids, max_new, sampling, cancel, embeddings):
                    generated += 1
                    yield token
            finally:
                eng.last = dict(prompt_tokens=len(ids), generated=generated, decode_ms=2 * generated,
                                reused=len(ids) - 2 if reports else 0, prompt_ms=1 if reports else 12345)
                reports.append(eng.last)

        eng.generate = timed
        got = answer(svc, {"messages": ASK})
        self.assertEqual(got["content"], "July.")
        self.assertEqual(len(reports), 4)
        timings = got["done"]["timings"]
        self.assertEqual((timings["cache_n"], timings["prompt_ms"]), (0, 12345))
        self.assertEqual(timings["predicted_ms"], sum(r["decode_ms"] for r in reports))

    def test_repeated_typed_calls_keep_all_arguments(self):
        args = {"city": "San Cristobal de La Laguna", "days": 2}
        svc, eng, _ = service(call("get_weather", args) * 3)
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", args)] * 3)
        self.assertEqual(len(eng.prompts), 1)

    def test_loop_in_visible_answer_still_stops(self):
        block = "Check hours at the end of each month. "
        svc, _, _ = service(MODEL + TEXT + block * 6, block * 6)
        got = answer(svc, {"messages": ASK})
        self.assertEqual(got["done"]["finish"], "stop")
        self.assertEqual(svc.loop_guard_counts["stopped"], 1)
        self.assertEqual(svc.loop_guard_counts["thinking_closed"], 0)

    def test_stop(self):
        svc, _, tok = service("x")
        self.assertIn(tok.special_tokens[EOS], svc.stop_ids)
        self.assertEqual(svc.eos_ids, {tok.special_tokens[EOS]})

    def test_thinking_and_answer(self):
        svc, eng, tok = service(MODEL + THINK + "Thinking." + END + MODEL + TEXT + "Hello." + END)
        got = answer(svc, {"messages": ASK})
        self.assertEqual((got["reasoning"], got["content"], got["calls"]), ("Thinking.", "Hello.", []))
        self.assertTrue(tok.decode(eng.prompts[0]).endswith(USER + TEXT + "Weather in Paris?" + END))

    def test_effort(self):
        svc, eng, tok = service(MODEL + TEXT + "Hello." + END)
        answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        answer(svc, {"messages": ASK, "reasoning_effort": "low"})
        svc.default_effort = "xhigh"
        answer(svc, {"messages": ASK})
        said = [tok.decode(p) for p in eng.prompts]
        for text, num in zip(said, ("0", "0.2", "0.99")):
            self.assertIn(EFFORT + num + END, text)

    def test_direct_answer_ends_at_its_first_segment(self):
        svc, eng, tok = service("H609" + END + MODEL + THINK + "Consider again." + END + MODEL + TEXT + "H609" + END)
        got = answer(svc, {"messages": ASK, "reasoning_effort": "none"})
        self.assertEqual((got["content"], got["reasoning"], got["done"]["finish"]), ("H609", "", "stop"))
        self.assertIn(f" stop_token={tok.special_tokens[END]}", server.StrataEngine.sampling_keys(eng.sampling[0]))

    def test_tool_call(self):
        svc, _, _ = service(MODEL + THINK + "Look it up." + END + call("get_weather", {"city": "Paris", "days": 2}))
        got = answer(svc, {"messages": ASK, "tools": TOOLS})
        self.assertEqual(got["calls"], [("get_weather", {"city": "Paris", "days": 2})])
        self.assertEqual(got["reasoning"], "Look it up.")

    def test_empty_thinking_loop_recovers_with_tools(self):
        empty = MODEL + THINK + END
        args = {"city": "Paris"}
        for effort in ("none", "minimal", "high"):
            with self.subTest(effort=effort):
                # With thinking disabled, the server supplies END and starts a new decode.
                scripts = (empty * 200,) if effort == "high" else (empty,) * 4
                svc, eng, tok = service(*scripts, call("get_weather", args))
                got = answer(svc, {"messages": ASK, "tools": TOOLS, "reasoning_effort": effort, "max_tokens": 500})
                self.assertEqual((got["reasoning"], got["calls"], got["done"]["finish"]),
                                 ("", [("get_weather", args)], "stop"))
                self.assertEqual(svc.loop_guard_counts["detected"], 1)
                self.assertEqual(svc.loop_guard_counts["thinking_closed"], 1)
                self.assertEqual(tok.decode(eng.prompts[-1][len(eng.prompts[0]):]), empty * 4 + MODEL + TEXT)
                self.assertLess(sum(map(len, eng.generated[:-1])), 20)

    def test_persistent_empty_thinking_loop_stops(self):
        for effort in ("none", "minimal", "high"):
            with self.subTest(effort=effort):
                svc, eng, _ = service((MODEL + THINK + END) * 200)
                got = answer(svc, {"messages": ASK, "tools": TOOLS, "reasoning_effort": effort, "max_tokens": 500})
                self.assertEqual((got["reasoning"], got["calls"], got["done"]["finish"]), ("", [], "stop"))
                self.assertEqual(svc.loop_guard_counts["detected"], 2)
                self.assertEqual(svc.loop_guard_counts["stopped"], 1)
                self.assertLess(sum(map(len, eng.generated)), 30)

    def test_empty_segments_interspersed_with_thinking_do_not_trigger_guard(self):
        empty = MODEL + THINK + END
        reasons = ["Check which city.", "The question asks about Paris.", "Look up the weather."]
        args = {"city": "Paris"}
        script = "".join(empty * 2 + MODEL + THINK + reason + END for reason in reasons)
        svc, eng, _ = service(script + call("get_weather", args))
        got = answer(svc, {"messages": ASK, "tools": TOOLS, "reasoning_effort": "high"})
        self.assertEqual((got["reasoning"], got["calls"]), ("".join(reasons), [("get_weather", args)]))
        self.assertEqual(len(eng.prompts), 1)
        self.assertEqual(svc.loop_guard_counts["detected"], 0)

    def test_blocked_tool_call_retries_with_native_tool_result(self):
        name, args = "get_weather", {"city": "Paris"}
        repeat = loop_guard.ToolRepeat(name, loop_guard.TOOL_BLOCK)
        messages = list(ASK)
        for i in range(repeat.times):
            messages.extend([
                {"role": "assistant", "tool_calls": [{"id": f"call_{i}", "type": "function",
                                                     "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": f"call_{i}", "content": "Cloudy"},
            ])
        other = {"city": "Rome"}
        blocked_call = call(name, args)
        svc, eng, tok = service(blocked_call, blocked_call, call(name, other))
        got = answer(svc, {"messages": messages, "tools": TOOLS, "reasoning_effort": "none"})
        self.assertEqual(got["calls"], [(name, other)])
        self.assertEqual(got["done"]["finish"], "stop")
        self.assertEqual(svc.loop_guard_counts["tool_blocked"], 2)
        self.assertEqual(len(eng.prompts), 3)
        expected = (blocked_call + EOS + TOOL + name + TEXT + loop_guard.block_result(repeat) + END
                    + USER + TEXT + loop_guard.block_note(repeat) + END)
        for before, after in zip(eng.prompts, eng.prompts[1:]):
            self.assertEqual(after[:len(before)], before)
            self.assertEqual(tok.decode(after[len(before):]), expected)

    def test_required_call_opens_in_its_own_form(self):
        svc, eng, tok = service('{"name":"get_weather","args":{"city":"Rome"}}' + END)
        got = answer(svc, {"messages": ASK, "tools": TOOLS,
                           "tool_choice": {"type": "function", "function": {"name": "get_weather"}}})
        want = tok.encode(MODEL + "get_weather" + CALL, parse_special=True)
        self.assertEqual(eng.prompts[0][-len(want):], want)
        self.assertIn(EFFORT + "0" + END, tok.decode(eng.prompts[0]))   # (thinking off for a required call)
        self.assertEqual(got["calls"], [("get_weather", {"city": "Rome"})])

    def test_required_single_tool_prefills_call_with_and_without_thinking_budget(self):
        calc = [{"type": "function", "function": {
            "name": "calculator", "description": "Evaluate an arithmetic expression",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                           "required": ["expression"]}}}]
        ask = [{"role": "user", "content": "What is 7 times 8?"}]
        payload = '{"name":"calculator","args":{"expression":"7*8"}}' + END
        for fields, default_budget in (
            ({}, 0),
            ({"thinking_budget": 0}, 0),
            ({"thinking_budget": 64}, 0),
            ({}, 64),
            ({"reasoning_effort": "high", "thinking_budget": 0}, 64),
        ):
            with self.subTest(fields=fields, default_budget=default_budget):
                svc, eng, tok = service(payload, model_name="inkling-2-mini")
                svc.think_budget = default_budget
                got = answer(svc, {"messages": ask, "tools": calc, "tool_choice": "required", **fields})
                want = tok.encode(MODEL + "calculator" + CALL, parse_special=True)
                self.assertEqual(eng.prompts[0][-len(want):], want)
                self.assertIn(EFFORT + "0" + END, tok.decode(eng.prompts[0]))
                self.assertEqual(got["calls"], [("calculator", {"expression": "7*8"})])
                self.assertEqual((got["reasoning"], got["content"], len(eng.prompts)), ("", "", 1))

    def test_required_single_tool_over_http(self):
        fn = TOOLS[0]["function"]
        payload = '{"name":"get_weather","args":{"city":"Rome"}}' + END + EOS
        for path in ("chat/completions", "messages", "responses"):
            with self.subTest(path=path):
                svc, eng, tok = service(payload, model_name="inkling-2-mini")
                httpd = server.serve(svc, port=0)
                try:
                    if path == "responses":
                        body = {"input": "Weather in Rome?", "tools": [{"type": "function", **fn}],
                                "tool_choice": "required"}
                    elif path == "messages":
                        body = {"messages": ASK, "max_tokens": 256,
                                "tools": [{"name": fn["name"], "input_schema": fn["parameters"]}],
                                "tool_choice": {"type": "any"}}
                    else:
                        body = {"messages": ASK, "max_tokens": 256, "tools": TOOLS, "tool_choice": "required",
                                "thinking_budget": 0}
                    req = urllib.request.Request(f"http://127.0.0.1:{httpd.server_port}/v1/{path}",
                                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
                    with urllib.request.urlopen(req, timeout=10) as response:
                        out = json.loads(response.read().decode())
                    want = tok.encode(MODEL + "get_weather" + CALL, parse_special=True)
                    self.assertEqual(eng.prompts[0][-len(want):], want)
                    if path == "chat/completions":
                        self.assertEqual(out["choices"][0]["finish_reason"], "tool_calls")
                        tc = out["choices"][0]["message"]["tool_calls"][0]["function"]
                        self.assertEqual((tc["name"], json.loads(tc["arguments"])), ("get_weather", {"city": "Rome"}))
                    elif path == "messages":
                        self.assertEqual(out["stop_reason"], "tool_use")
                        use = [c for c in out["content"] if c["type"] == "tool_use"]
                        self.assertEqual((use[0]["name"], use[0]["input"]), ("get_weather", {"city": "Rome"}))
                    else:
                        self.assertEqual(out["status"], "completed")
                        fcs = [item for item in out["output"] if item["type"] == "function_call"]
                        self.assertEqual((fcs[0]["name"], json.loads(fcs[0]["arguments"])),
                                         ("get_weather", {"city": "Rome"}))
                finally:
                    httpd.shutdown()
                    httpd.server_close()

    def test_required_multiple_tools_instructs_call_and_respects_thinking_budget(self):
        tools = TOOLS + [{"type": "function", "function": {
            "name": "calculator", "description": "Evaluate arithmetic",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                           "required": ["expression"]}}}]
        ask = [{"role": "user", "content": "What is 7 times 8?"}]

        # Without a thinking budget (or thinking_budget=0), thinking stays enabled and does not prefill bare MODEL.
        for extra in ({}, {"thinking_budget": 0}):
            with self.subTest(case="no_budget", extra=extra):
                svc, eng, tok = service(
                    MODEL + THINK + "Use calculator." + END + call("calculator", {"expression": "7*8"}),
                    model_name="inkling-2-mini",
                )
                got = answer(svc, {"messages": ask, "tools": tools, "tool_choice": "required", **extra})
                prompt = tok.decode(eng.prompts[0])
                self.assertFalse(prompt.endswith(MODEL))
                self.assertIn("You must call one of the available tools", prompt)
                self.assertNotIn(EFFORT + "0" + END, prompt)
                self.assertEqual(got["reasoning"], "Use calculator.")
                self.assertEqual(got["calls"], [("calculator", {"expression": "7*8"})])
                self.assertEqual(len(eng.prompts), 1)

        # With a positive thinking budget, reaching the budget closes only with END so a tool call can follow.
        with self.subTest(case="positive_budget"):
            svc, eng, tok = service(
                MODEL + THINK + "abcdef",
                call("calculator", {"expression": "7*8"}),
                model_name="inkling-2-mini",
            )
            got = answer(svc, {"messages": ask, "tools": tools, "tool_choice": "required",
                               "thinking_budget": 3, "max_tokens": 256})
            self.assertEqual(got["reasoning"], "abc")
            self.assertEqual(got["calls"], [("calculator", {"expression": "7*8"})])
            self.assertEqual(len(eng.prompts), 2)
            self.assertEqual(tok.decode(eng.prompts[1][len(eng.prompts[0]):]), MODEL + THINK + "abc" + END)

        # With thinking explicitly disabled by the caller, empty thinking is closed with END and a tool call follows.
        with self.subTest(case="thinking_disabled"):
            svc, eng, tok = service(
                MODEL + THINK + "secret",
                call("calculator", {"expression": "7*8"}),
                model_name="inkling-2-mini",
            )
            got = answer(svc, {"messages": ask, "tools": tools, "tool_choice": "required",
                               "reasoning_effort": "none", "max_tokens": 256})
            self.assertEqual(got["reasoning"], "")
            self.assertEqual(got["calls"], [("calculator", {"expression": "7*8"})])
            self.assertEqual(tok.decode(eng.prompts[1][len(eng.prompts[0]):]), MODEL + THINK + END)

    def test_inkling_guard_counts_prompt_trailing_model_marker(self):
        tok = InkTok()
        marks = {m: tok.special_tokens[m] for m in InklingRewriter.MARKS if m in tok.special_tokens}
        guard = loop_guard.InklingGuard(marks, marks[MODEL])
        self.assertEqual(guard.empty_span, 1)
        self.assertIsNone(guard.push(marks[THINK], 1))
        self.assertIsNone(guard.push(marks[END], 2))
        self.assertEqual(guard.empty_span, 3)

    def test_pictures_are_refused_in_plain_words(self):
        for name in ("inkling-2-small", "inkling-2-mini"):
            with self.subTest(name=name):
                svc, eng, _ = service("x", model_name=name)
                msgs, tools, kw = openai_to_messages({"messages": [PICTURE]})
                with self.assertRaises(ValueError) as e:
                    svc.prepare(msgs, tools, kw, 100)
                self.assertIn(f"{name} on tintero reads text only", str(e.exception))
                self.assertEqual(eng.prompts, [])

    def test_logprobs_and_bias_are_refused(self):   # (an engine whose INFO names neither)
        svc, _, _ = service("x")
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logprobs": True})
        with self.assertRaises(ValueError):
            svc.check_request({"messages": ASK, "logit_bias": {"65": 5}})


class InklingVision(unittest.TestCase):
    """End-to-end Inkling (`engine_kind=ik2`) + vision integration over HTTP, real Vision, and GENI."""

    PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"fake-inkling-png-payload"
    PNG_B64 = base64.b64encode(PNG_BYTES).decode("ascii")
    PNG_URL = f"data:image/png;base64,{PNG_B64}"
    FAKE_SVE = b"SVE1-FAKE-INKLING-EMBEDDINGS"
    IMAGE_TOKENS = 4

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.tok = InkTok()
        self.vision_log = self.dir / "vision.jsonl"
        self.engine_log = self.dir / "engine.jsonl"
        reply_ids = self.tok.encode(
            MODEL + THINK + "Looking at the image." + END + MODEL + TEXT + "A small blue square." + END + EOS,
            parse_special=True,
        )

        vision_script = self.dir / "fake_vision.py"
        vision_script.write_text(
            f"#!{sys.executable}\n"
            "import base64, json, sys\n"
            "from pathlib import Path\n"
            f"LOG = Path({json.dumps(str(self.vision_log))})\n"
            f"SVE = {self.FAKE_SVE!r}\n"
            f"TOKENS = {self.IMAGE_TOKENS}\n"
            'print("READY", flush=True)\n'
            "for line in sys.stdin:\n"
            "    parts = line.strip().split()\n"
            "    if not parts or parts[0] == 'QUIT':\n"
            "        break\n"
            "    if parts[0] == 'ENC':\n"
            "        img_path, out_path = Path(parts[1]), Path(parts[2])\n"
            "        raw = img_path.read_bytes()\n"
            "        out_path.write_bytes(SVE)\n"
            "        with LOG.open('a', encoding='utf-8') as f:\n"
            "            f.write(json.dumps({'cmd': 'ENC', 'bytes_b64': base64.b64encode(raw).decode('ascii')}) + '\\n')\n"
            '        print(f"OK {TOKENS}", flush=True)\n',
            encoding="utf-8",
        )
        vision_script.chmod(0o755)

        engine_script = self.dir / "fake_ik2_engine.py"
        engine_script.write_text(
            f"#!{sys.executable}\n"
            "import base64, json, sys\n"
            "from pathlib import Path\n"
            f"LOG = Path({json.dumps(str(self.engine_log))})\n"
            f"REPLY = {reply_ids!r}\n"
            'print("INFO engine=ik2 engine_kind=ik2", flush=True)\n'
            'print("READY 4096 stop", flush=True)\n'
            "for line in sys.stdin:\n"
            "    stripped = line.strip()\n"
            "    if not stripped or stripped.startswith('QUIT'):\n"
            "        break\n"
            "    if stripped.startswith('GEN'):\n"
            "        parts = stripped.split()\n"
            "        verb = parts[0]\n"
            "        prompt_ids = [int(x) for x in parts[-1].split(',') if x]\n"
            "        emb_path = parts[-2] if verb == 'GENI' else None\n"
            "        emb_b64 = base64.b64encode(Path(emb_path).read_bytes()).decode('ascii') if emb_path else None\n"
            "        with LOG.open('a', encoding='utf-8') as f:\n"
            "            f.write(json.dumps({'verb': verb, 'emb_path': emb_path, 'emb_b64': emb_b64,\n"
            "                                'prompt_ids': prompt_ids}) + '\\n')\n"
            "        for tid in REPLY:\n"
            '            print(f"T {tid}", flush=True)\n'
            '        print(f"DONE {len(REPLY)} {len(prompt_ids)} 0 0 stop 0 0 0", flush=True)\n',
            encoding="utf-8",
        )
        engine_script.chmod(0o755)

        self.vision = server.Vision({"exe": script_exe(vision_script), "mmproj": "fake.mmproj", "model": "fake.gguf"})
        self.engine = server.StrataEngine(script_exe(engine_script), [])
        self.svc = Service(self.engine, self.tok, public(), vision=self.vision, model_name="inkling-2-small")
        self.httpd = server.serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.engine.close()
        if self.engine.proc:
            for stream in (self.engine.proc.stdin, self.engine.proc.stdout):
                if stream:
                    stream.close()
        self.vision.close()
        if self.vision.proc:
            for stream in (self.vision.proc.stdin, self.vision.proc.stdout):
                if stream:
                    stream.close()
        shutil.rmtree(self.vision.dir, ignore_errors=True)
        self.tmp.cleanup()

    def _post(self, path: str, body: dict):
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.load(resp)
        except urllib.error.HTTPError as exc:
            with exc:
                return exc.code, json.load(exc)

    def _read_jsonl(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def test_chat_and_messages_forward_image_via_geni(self):
        status, out = self._post("/v1/chat/completions", {
            "model": "inkling-2-small",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is in this image?"},
                {"type": "image_url", "image_url": {"url": self.PNG_URL}},
            ]}],
        })
        self.assertEqual(status, 200, out)
        msg = out["choices"][0]["message"]
        self.assertEqual(msg["reasoning_content"], "Looking at the image.")
        self.assertEqual(msg["content"], "A small blue square.")

        vision_calls = self._read_jsonl(self.vision_log)
        self.assertEqual(len(vision_calls), 1)
        self.assertEqual(base64.b64decode(vision_calls[0]["bytes_b64"]), self.PNG_BYTES)

        engine_calls = self._read_jsonl(self.engine_log)
        self.assertEqual(len(engine_calls), 1)
        call0 = engine_calls[0]
        self.assertEqual(call0["verb"], "GENI")
        self.assertEqual(base64.b64decode(call0["emb_b64"]), self.FAKE_SVE)
        self.assertFalse(Path(call0["emb_path"]).exists())

        img_start = self.tok.special_tokens[IMAGE]
        img_pad = self.tok.special_tokens[IMAGE_PAD]
        img_end = self.tok.special_tokens[END]
        expected_span = [img_start] + [img_pad] * self.IMAGE_TOKENS + [img_end]
        ids = call0["prompt_ids"]
        self.assertEqual(ids.count(img_pad), self.IMAGE_TOKENS)
        idx = ids.index(img_start)
        self.assertEqual(ids[idx:idx + len(expected_span)], expected_span)

        # Anthropic /v1/messages with the same image: served from Vision cache and forwarded via GENI.
        status, msg_out = self._post("/v1/messages", {
            "model": "inkling-2-small",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Describe it again."},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": self.PNG_B64}},
            ]}],
        })
        self.assertEqual(status, 200, msg_out)
        blocks = msg_out["content"]
        self.assertEqual([b["type"] for b in blocks], ["thinking", "text"])
        self.assertEqual(blocks[0]["thinking"], "Looking at the image.")
        self.assertEqual(blocks[1]["text"], "A small blue square.")

        self.assertEqual(len(self._read_jsonl(self.vision_log)), 1)  # cached by image hash
        engine_calls = self._read_jsonl(self.engine_log)
        self.assertEqual(len(engine_calls), 2)
        self.assertEqual(engine_calls[1]["verb"], "GENI")
        self.assertEqual(base64.b64decode(engine_calls[1]["emb_b64"]), self.FAKE_SVE)
        self.assertEqual(engine_calls[1]["prompt_ids"].count(img_pad), self.IMAGE_TOKENS)

    def test_video_is_still_refused_with_vision_configured(self):
        status, out = self._post("/v1/chat/completions", {
            "model": "inkling-2-small",
            "max_tokens": 64,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "Watch this."},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64,AAAA"}},
            ]}],
        })
        self.assertEqual(status, 400, out)
        self.assertIn("inkling-2-small reads pictures, not videos", out["error"]["message"])
        self.assertEqual(self._read_jsonl(self.engine_log), [])


class Defaults(unittest.TestCase):
    CFG = {"exe": "/opt/maya/build/tintero", "args": ["--model", "/models/Inkling-2-Small-UD-Q3_K_XL-00001-of-00005.gguf",
                                                       "--max-context", "32768"], "model_name": "inkling-2-small"}

    def test_config_effort(self):
        cfg = server.checked_config_effort(dict(self.CFG), public(), True)
        self.assertEqual(cfg["reasoning_effort"], "auto")


if __name__ == "__main__":
    unittest.main()
