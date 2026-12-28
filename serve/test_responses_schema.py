import json
import unittest
from unittest.mock import patch

from serve.test_responses import CALL, TOOLS, ResponseCase, openai

try:
    import jsonschema
    from jsonschema import Draft202012Validator  # noqa: F401
    import referencing  # noqa: F401
except ImportError:
    jsonschema = None

try:
    import regex
except ImportError:
    regex = None

SCHEMA = {"type": "object", "properties": {"count": {"type": "integer"}},
          "required": ["count"], "additionalProperties": False}
FORMAT = {"format": {"type": "json_schema", "name": "count", "schema": SCHEMA, "strict": True}}


class StructuredResponses(ResponseCase):
    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_schema_success_stream_and_complete(self):
        self.script('{"count":3}')
        status, out = self.post(text=FORMAT)
        self.assertEqual(status, 200, out)
        self.assertEqual(out["text"], FORMAT)
        self.assertEqual(json.loads(out["output"][0]["content"][0]["text"]), {"count": 3})
        self.assertIn("JSON Schema", self.tok.decode(self.engine.last_prompt))
        events = self.stream(text=FORMAT)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertEqual("".join(e["delta"] for e in events if e["type"] == "response.output_text.delta"), '{"count":3}')

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_invalid_output_never_leaks_as_a_delta_and_usage_is_retained(self):
        for script in ('{"count":true}', '{"count":"three"}', '{}', '{"count":3,"extra":1}',
                       '[]', 'not JSON', '```json\n{"count":3}\n```', '{"count":NaN}'):
            with self.subTest(script=script):
                self.script(script)
                events = self.stream(text=FORMAT)
                out = events[-1]["response"]
                self.assertEqual(out["status"], "failed")
                self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))
                self.assertGreater(out["usage"]["output_tokens"], 0)
                self.assertEqual(out["output"], [])

    def test_json_object_does_not_require_jsonschema(self):
        self.script('{"hello":"world"}')
        status, out = self.post(text={"format": {"type": "json_object"}})
        self.assertEqual(status, 200, out)
        self.assertEqual(json.loads(out["output"][0]["content"][0]["text"]), {"hello": "world"})
        events = self.stream(text={"format": {"type": "json_object"}}, max_output_tokens=4)
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_json_object_and_output_budget(self):
        self.script('{"hello":"world"}')
        status, out = self.post(text={"format": {"type": "json_object"}})
        self.assertEqual(status, 200)
        events = self.stream(text=FORMAT, max_output_tokens=4)
        self.assertEqual(events[-1]["type"], "response.incomplete")
        self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_instructions_stay_the_system_message(self):
        """The JSON note goes at the end of the leading system message: put ahead of `instructions` as a system
        message of its own, it made them the second system message, which the template takes as a user turn."""
        self.script('{"count":3}')
        status, out = self.post(text=FORMAT, instructions="Count carefully.")
        self.assertEqual(status, 200, out)
        prompt = self.tok.decode(self.engine.last_prompt)
        self.assertLess(prompt.index("Count carefully."), prompt.index("JSON Schema"))
        self.assertLess(prompt.index("JSON Schema"), prompt.index("<|im_start|>user\nhi"))
        self.assertEqual(prompt.count("<|im_start|>user"), 1)

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_strict_function_arguments_are_validated_before_publication(self):
        schema = {"type": "object", "properties": {"key": {"type": "string", "enum": ["alpha"]}},
                  "required": ["key"], "additionalProperties": False}
        tools = [{**TOOLS[0], "parameters": schema, "strict": True}]
        self.script(CALL)
        events = self.stream(tools=tools)
        self.assertEqual(events[-1]["type"], "response.completed")
        self.assertTrue(any(e["type"] == "response.function_call_arguments.done" for e in events))
        self.script(CALL.replace("alpha", "beta"))
        events = self.stream(tools=tools)
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertFalse(any(e["type"] in ("response.output_item.added", "response.function_call_arguments.delta") for e in events))

    @unittest.skipUnless(jsonschema and regex, "optional jsonschema and regex are not installed")
    def test_schema_subset_rejects_bad_schemas_and_unknown_keywords(self):
        schemas = [{**SCHEMA, "$ref": "https://example.test/schema"},
                   {**SCHEMA, "patternProperties": {}}, {"type": "array"},
                   {**SCHEMA, "$defs": {"bad": {"pattern": "("}}},
                   {"type": "object", "properties": {"a": {"type": "bogus"}}},
                   {"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}]
        for schema in schemas:
            status, out = self.post(text={"format": {"type": "json_schema", "name": "invalid", "schema": schema, "strict": True}})
            self.assertEqual(status, 400, out)
        self.assertEqual(self.engine.last_prompt, [])

    @unittest.skipUnless(jsonschema and regex, "optional jsonschema and regex are not installed")
    def test_local_references_and_combined_schema_constraints(self):
        schema = {
            "type": "object", "required": ["code", "date", "choice"], "additionalProperties": False,
            "properties": {
                "code": {"$ref": "#/$defs/Code~1Type"},
                "date": {"$ref": "#/definitions/Date"},
                "choice": {"type": "integer", "oneOf": [{"minimum": 0}, {"maximum": 0}]},
            },
            "$defs": {"Code/Type": {"type": "string", "allOf": [{"pattern": "^[A-Z]+$"}, {"minLength": 2}]}},
            "definitions": {"Date": {"type": "string", "format": "date"}},
        }
        fmt = {"format": {"type": "json_schema", "name": "record", "schema": schema, "strict": True}}
        valid = {"code": "AB", "date": "2024-02-29", "choice": 1}
        self.script(json.dumps(valid))
        status, out = self.post(text=fmt)
        self.assertEqual(status, 200, out)
        self.assertEqual(json.loads(out["output"][0]["content"][0]["text"]), valid)
        for invalid in ({"code": "Ab"}, {"code": "A"}, {"date": "2023-02-29"}, {"choice": 0}):
            with self.subTest(invalid=invalid):
                self.script(json.dumps({**valid, **invalid}))
                self.assertEqual(self.post(text=fmt)[0], 500)

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_missing_cyclic_and_deep_references_fail_before_generation(self):
        chain = {f"node{i}": {"$ref": f"#/$defs/node{i + 1}"} for i in range(25)}
        chain["node25"] = {"type": "integer"}
        cases = [
            ("#/$defs/missing", {}, "cannot resolve"),
            ("#/$defs/value/minLength/x", {"value": {"minLength": 1}}, "cannot resolve"),
            ("#/$defs/value/enum/x", {"value": {"enum": [1]}}, "cannot resolve"),
            ("#/$defs/value/enum/0", {"value": {"enum": [{}]}}, "must point to a schema"),
            ("#/$defs/loop", {"loop": {"items": {"$ref": "#/$defs/loop"}}}, "recursive"),
            ("#/$defs/a", {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "recursive"),
            ("#/$defs/node0", chain, "exceeds supported depth"),
        ]
        for ref, definitions, error in cases:
            with self.subTest(ref=ref):
                schema = {"type": "object", "properties": {"value": {"$ref": ref}}, "$defs": definitions}
                text = {"format": {"type": "json_schema", "name": "invalid_ref", "schema": schema}}
                status, out = self.post(text=text)
                self.assertEqual(status, 400, out)
                self.assertIn(error, out["error"]["message"])
        self.assertEqual(self.engine.last_prompt, [])

    @unittest.skipUnless(jsonschema and regex, "optional jsonschema and regex are not installed")
    def test_pattern_matching_respects_the_validation_deadline(self):
        schema = {"type": "object", "properties": {"value": {"pattern": "^(a|aa)+$"}}}
        text = {"format": {"type": "json_schema", "name": "value", "schema": schema}}
        self.script(json.dumps({"value": "a" * 64 + "!"}))
        with patch("serve.response_schema.ResponseValidation.VALIDATION_SECONDS", 0.05):
            events = self.stream(text=text)
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertIn("validation exceeded", events[-1]["response"]["error"]["message"])
        self.assertFalse(any(e["type"] == "response.output_text.delta" for e in events))

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_nested_nullable_array_and_boundary_constraints(self):
        schema = {"type": "object", "properties": {"items": {"type": "array", "minItems": 1, "maxItems": 3,
                    "items": {"type": ["integer", "null"], "minimum": 0, "maximum": 10}}},
                  "required": ["items"], "additionalProperties": False}
        fmt = {"format": {"type": "json_schema", "name": "items", "schema": schema, "strict": True}}
        self.script('{"items":[1,null,10]}')
        self.assertEqual(self.post(text=fmt)[0], 200)
        for script in ('{"items":[]}', '{"items":[true]}', '{"items":[11]}'):
            self.script(script)
            self.assertEqual(self.post(text=fmt)[0], 500)

    @unittest.skipUnless(jsonschema, "optional jsonschema is not installed")
    def test_validation_buffer_and_deadline_limits_release_the_engine(self):
        self.script('{"count":3}')
        with patch("serve.response_schema.MAX_BYTES", 512):
            events = self.stream(text=FORMAT)
        self.assertEqual(events[-1]["type"], "response.failed")
        self.assertEqual(self.svc.active, 0)
        with patch("serve.response_schema.ResponseValidation.VALIDATION_SECONDS", 0):
            events = self.stream(text=FORMAT)
        self.assertEqual(events[-1]["type"], "response.failed")
        self.script("Ready")
        self.assertEqual(self.post()[0], 200)

    def test_plain_chat_does_not_require_jsonschema_import(self):
        import builtins
        original = builtins.__import__

        def importing(name, *args, **kwargs):
            if name == "jsonschema":
                raise ImportError("not installed")
            return original(name, *args, **kwargs)

        with patch("builtins.__import__", side_effect=importing):
            self.assertEqual(self.post()[0], 200)
            status, out = self.post(text=FORMAT)
        self.assertEqual(status, 400)
        self.assertIn("jsonschema", out["error"]["message"])

    @unittest.skipUnless(openai and jsonschema, "optional OpenAI SDK and jsonschema are not installed")
    def test_official_sdk_parses_structured_output(self):
        from pydantic import BaseModel

        class Count(BaseModel):
            count: int

        class Result(BaseModel):
            value: Count

        self.script('{"value":{"count":3}}')
        with openai.OpenAI(base_url=self.base + "/v1", api_key="local", max_retries=0) as client:
            out = client.responses.parse(model="m", input="count", reasoning={"effort": "none"}, text_format=Result)
        self.assertEqual(out.output_parsed.value.count, 3)

    def test_validate_grammar_schema_subset_without_jsonschema(self):
        from serve.response_schema import validate_grammar_schema

        complex_schema = {
            "type": "object",
            "required": ["code", "items", "union"],
            "additionalProperties": False,
            "properties": {
                "code": {"$ref": "#/$defs/Code~1Type"},
                "items": {"type": "array", "minItems": 1, "maxItems": 4,
                          "items": {"type": ["integer", "null"], "minimum": 0, "maximum": 100}},
                "union": {"anyOf": [{"const": "auto"}, {"type": "integer", "multipleOf": 5}]},
            },
            "$defs": {"Code/Type": {"type": "string", "minLength": 2, "maxLength": 8, "pattern": "^[A-Z]+$"}},
        }
        wire = validate_grammar_schema(complex_schema, strict=True, require_object_root=True)
        self.assertEqual(json.loads(wire), complex_schema)

        bad_cases = [
            ({**SCHEMA, "patternProperties": {"^x": {"type": "string"}}}, True, "unsupported schema keywords"),
            ({**SCHEMA, "not": {"type": "null"}}, False, "unsupported schema keywords"),
            ({**SCHEMA, "if": {"type": "object"}}, False, "unsupported schema keywords"),
            ({"type": "object", "properties": {"a": {"type": "array", "uniqueItems": True}}}, False,
             "unsupported schema keywords"),
            ({"type": "object", "properties": {"a": {"$ref": "https://example.test/a"}}}, False, r"local \$defs"),
            ({"type": "object", "properties": {"a": {"$ref": "#/$defs/missing"}}}, False, "cannot resolve"),
            ({"type": "object", "properties": {"a": {"$ref": "#/$defs/loop"}},
              "$defs": {"loop": {"items": {"$ref": "#/$defs/loop"}}}}, False, "recursive"),
            ({"type": "object", "properties": {"a": {"type": "bogus"}}}, False, "unsupported type"),
            ({"type": "object", "properties": {"a": {"type": "string", "minLength": 5, "maxLength": 2}}}, False,
             "maxLength < minLength"),
            ({"type": "object", "properties": {"a": {"type": "number", "multipleOf": 0}}}, False, "multipleOf"),
            ({"type": "object", "properties": {"a": {"type": "string"}}, "required": ["missing"],
              "additionalProperties": False}, False, "unsatisfiable"),
            ({"type": "object", "properties": {"a": {"type": "string"}}, "additionalProperties": False}, True,
             "strict object schemas"),
        ]
        for bad_schema, strict, err in bad_cases:
            with self.subTest(err=err, bad_schema=bad_schema):
                with self.assertRaisesRegex(ValueError, err):
                    validate_grammar_schema(bad_schema, strict=strict, require_object_root=True)

    def test_responses_wires_json_grammar_and_protocol_keys(self):
        from serve.server import StrataEngine

        self.script('{"hello":"world"}')
        status, out = self.post(text={"format": {"type": "json_object"}}, reasoning={"effort": "none"})
        self.assertEqual(status, 200, out)
        self.assertEqual(self.engine.last_sampling.get("_json_schema"), '{"type":"object"}')
        self.assertIs(self.engine.last_sampling.get("_grammar_in_think"), False)
        keys = StrataEngine.grammar_keys(self.engine.last_sampling)
        self.assertIn(" json_schema=" + '{"type":"object"}'.encode("utf-8").hex(), keys)
        self.assertNotIn("grammar_in_think=1", keys)

        # With thinking enabled, _grammar_in_think is set to True when template opens <think>.
        self.script('planning</think>\n\n{"hello":"world"}')
        status, out = self.post(text={"format": {"type": "json_object"}}, reasoning={"effort": "low"})
        self.assertEqual(status, 200, out)
        self.assertEqual(self.engine.last_sampling.get("_json_schema"), '{"type":"object"}')
        if self.svc.think_end_id is not None:
            self.assertIs(self.engine.last_sampling.get("_grammar_in_think"), True)
            self.assertIn(" grammar_in_think=1", StrataEngine.grammar_keys(self.engine.last_sampling))

        # Plain text format sends no json_schema key.
        self.script("plain answer")
        status, out = self.post(reasoning={"effort": "none"})
        self.assertEqual(status, 200, out)
        self.assertNotIn("_json_schema", self.engine.last_sampling)
        self.assertEqual(StrataEngine.grammar_keys(self.engine.last_sampling), "")

        # When tools are active (tool_choice != "none"), JSON grammar is withheld so tool calls are not blocked.
        self.script(CALL)
        status, out = self.post(text={"format": {"type": "json_object"}}, tools=TOOLS, reasoning={"effort": "none"})
        self.assertEqual(status, 200, out)
        self.assertNotIn("_json_schema", self.engine.last_sampling)

    def test_strata_engine_gates_json_schema_on_info_capability(self):
        import io
        import queue
        import threading
        from serve.server import StrataEngine

        class FakeProc:
            def __init__(self):
                self.stdin = io.StringIO()

        def run_line(info, sampling):
            eng = object.__new__(StrataEngine)
            eng.multi = False
            eng.info = dict(info)
            eng.proc = FakeProc()
            eng.lines = queue.Queue()
            eng.lines.put("T 1")
            eng.lines.put("DONE 1 2 1.0 1.0 stop 0 0 0")
            eng._asked_end = lambda: 0
            eng._ended_itself = lambda cancel, ends0: None
            eng._parse_done = lambda line: None
            eng.last = {}
            list(eng.generate([1, 2], 4, sampling, threading.Event()))
            return eng.proc.stdin.getvalue()

        smp = {"temperature": 0.0, "_json_schema": '{"type":"object"}', "_grammar_in_think": True,
               "_grammar_think_start": 100, "_grammar_think_end": 101}
        line_on = run_line({"json_grammar": 1}, smp)
        self.assertIn("json_schema=" + '{"type":"object"}'.encode("utf-8").hex(), line_on)
        self.assertIn("grammar_in_think=1", line_on)
        self.assertIn("grammar_think_start=100", line_on)
        self.assertIn("grammar_think_end=101", line_on)

        line_off = run_line({}, smp)
        self.assertNotIn("json_schema=", line_off)
        self.assertNotIn("grammar_in_think=", line_off)


if __name__ == "__main__":
    unittest.main()
