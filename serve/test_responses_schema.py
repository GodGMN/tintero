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


if __name__ == "__main__":
    unittest.main()
