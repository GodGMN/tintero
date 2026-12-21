"""Bounded JSON Schema validation and native grammar wire compilation."""
import json
import math
import time
from contextvars import ContextVar
from graphlib import CycleError, TopologicalSorter

try:
    import regex
except ImportError:
    regex = None

COMBINATORS = ("anyOf", "oneOf", "allOf")
DEFINITIONS = ("$defs", "definitions")
KEYWORDS = {"type", "properties", "required", "additionalProperties", "items", "enum", "const",
            "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum",
            "exclusiveMaximum", "multipleOf", "description", "title", "$ref", "pattern", "format",
            *COMBINATORS, *DEFINITIONS}
MAX_BYTES = 4 * 1024 * 1024
MAX_SCHEMA_DEPTH = 24
VALID_TYPES = frozenset({"null", "boolean", "integer", "number", "string", "array", "object"})
KNOWN_FORMATS = frozenset({
    "date", "time", "date-time", "uuid", "email", "idn-email", "hostname", "idn-hostname",
    "ipv4", "ipv6", "uri", "uri-reference", "iri", "iri-reference", "uri-template",
    "json-pointer", "relative-json-pointer", "regex", "duration",
})
VALIDATION_CONTEXT = ContextVar("responses_validation_context", default=None)
_VALIDATOR_TYPE = None


def json_instruction(schema=None):
    """What the model is told when a request asks for JSON: the schema too, when there is one."""
    if schema is None:
        return "Return only a valid JSON object, with no Markdown or surrounding text."
    return "Return only a JSON object matching this JSON Schema, with no Markdown or surrounding text:\n" + json.dumps(schema)


def with_system_note(messages, note):
    """The messages with `note` at the end of the leading system message, or as a new one when there is none. A
    system message put before it would not stay one: a template takes a system message only first, so a later one
    becomes a user turn (frontend._late_system_to_user)."""
    out = list(messages)
    if out and out[0].get("role") == "system":
        first = dict(out[0])
        content = first.get("content")
        if isinstance(content, list):
            first["content"] = content + [{"type": "text", "text": "\n\n" + note}]
        else:
            first["content"] = (content + "\n\n" if content else "") + note
        out[0] = first
    else:
        out.insert(0, {"role": "system", "content": note})
    return out


class OutputValidationError(ValueError):
    def __init__(self, message, done=None):
        super().__init__(message)
        self.done = done


def _load(text):
    value = json.loads(text)
    json.dumps(value, allow_nan=False)
    stack, count = [(value, 0)], 0
    while stack:
        item, depth = stack.pop()
        count += 1
        if count > 65536 or depth > 32:
            raise ValueError("JSON output exceeds validation node/depth limits")
        if isinstance(item, dict):
            stack.extend((v, depth + 1) for v in item.values())
        elif isinstance(item, list):
            stack.extend((v, depth + 1) for v in item)
    return value


def _schema_graph(schema, strict):
    if not isinstance(schema, dict) or schema.get("type") != "object":
        raise ValueError("schema root must be an object")
    stack, nodes, dependencies = [(schema, 0)], {}, {}
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > 512 or depth > MAX_SCHEMA_DEPTH or not isinstance(node, dict):
            raise ValueError("schema exceeds supported node/depth limits or contains a non-object schema")
        nodes[id(node)] = node
        unsupported = set(node) - KEYWORDS
        if unsupported:
            raise ValueError("unsupported schema keywords: " + ", ".join(sorted(unsupported)))
        props = node.get("properties", {})
        if not isinstance(props, dict):
            raise ValueError("schema properties must be an object")
        if strict and (node.get("type") == "object" or "properties" in node):
            required = node.get("required", [])
            if (node.get("additionalProperties") is not False or not isinstance(required, list)
                    or any(not isinstance(key, str) for key in required) or set(required) != set(props)):
                raise ValueError("strict object schemas require additionalProperties=false and every property required")
        children = list(props.values())
        if "items" in node:
            children.append(node["items"])
        if "additionalProperties" in node and not isinstance(node["additionalProperties"], bool):
            raise ValueError("additionalProperties must be a boolean")
        for keyword in COMBINATORS:
            branches = node.get(keyword, [])
            if not isinstance(branches, list):
                raise ValueError(f"{keyword} must be an array")
            children.extend(branches)
        stack.extend((child, depth + 1) for child in children)
        dependencies[id(node)] = [id(child) for child in children]
        for keyword in DEFINITIONS:
            definitions = node.get(keyword, {})
            if not isinstance(definitions, dict):
                raise ValueError(f"{keyword} must be an object")
            # Definitions are evaluated only when reached through a reference.
            stack.extend((child, depth + 1) for child in definitions.values())
    return nodes, dependencies


def _check_references(nodes, dependencies, resolver):
    from referencing.exceptions import Unresolvable

    for node_id, node in nodes.items():
        if "$ref" not in node:
            continue
        ref = node["$ref"]
        if not isinstance(ref, str) or not ref.startswith(("#/$defs/", "#/definitions/")):
            raise ValueError("$ref must point to a local $defs or definitions schema")
        try:
            target = id(resolver.lookup(ref).contents)
        except (Unresolvable, TypeError, ValueError):
            raise ValueError(f"$ref cannot resolve {ref!r}") from None
        if target not in nodes:
            raise ValueError(f"$ref must point to a schema: {ref!r}")
        dependencies[node_id].append(target)

    depths = {}
    try:
        for node_id in TopologicalSorter(dependencies).static_order():
            depth = max((depths[child] + 1 for child in dependencies[node_id]), default=0)
            if depth > MAX_SCHEMA_DEPTH:
                raise ValueError("schema exceeds supported depth after resolving references")
            depths[node_id] = depth
    except CycleError:
        raise ValueError("recursive schema references are unsupported") from None


def _bounded_pattern(validator, pattern, instance, schema):
    from jsonschema.exceptions import ValidationError

    if not validator.is_type(instance, "string"):
        return
    if regex is None:
        raise ValueError("schema pattern validation requires regex (python -m pip install regex)")
    context = VALIDATION_CONTEXT.get()
    remaining = max(0, context[0] - time.monotonic()) if context is not None else 1
    try:
        matches = regex.search(pattern, instance, timeout=remaining)
    except TimeoutError:
        raise ValueError("schema validation exceeded its one-second budget") from None
    if not matches:
        yield ValidationError(f"{instance!r} does not match {pattern!r}")


def _resolve_local_pointer(root, ref):
    if not isinstance(ref, str) or not ref.startswith(("#/$defs/", "#/definitions/")):
        raise ValueError("$ref must point to a local $defs or definitions schema")
    cur = root
    for seg in ref[2:].split("/"):
        key = seg.replace("~1", "/").replace("~0", "~")
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        elif isinstance(cur, list):
            try:
                idx = int(key)
            except ValueError:
                raise ValueError(f"$ref cannot resolve {ref!r}") from None
            if idx < 0 or idx >= len(cur):
                raise ValueError(f"$ref cannot resolve {ref!r}")
            cur = cur[idx]
        else:
            raise ValueError(f"$ref cannot resolve {ref!r}")
    return cur


def _check_node_constraints(node):
    if "type" in node:
        ty = node["type"]
        if isinstance(ty, str):
            if ty not in VALID_TYPES:
                raise ValueError(f"invalid JSON Schema: unsupported type {ty!r}")
        elif isinstance(ty, list) and ty and all(isinstance(t, str) and t in VALID_TYPES for t in ty):
            pass
        else:
            raise ValueError("invalid JSON Schema: type must be a valid JSON type or array of types")
    if "required" in node:
        req = node["required"]
        if not isinstance(req, list) or any(not isinstance(k, str) for k in req):
            raise ValueError("invalid JSON Schema: required must be an array of strings")
    if "enum" in node:
        if not isinstance(node["enum"], list) or not node["enum"]:
            raise ValueError("invalid JSON Schema: enum must be a non-empty array")
    for kw in ("minLength", "maxLength", "minItems", "maxItems"):
        if kw in node:
            v = node[kw]
            if type(v) is not int or v < 0:
                raise ValueError(f"invalid JSON Schema: {kw} must be a non-negative integer")
    if "minLength" in node and "maxLength" in node and node["maxLength"] < node["minLength"]:
        raise ValueError("invalid JSON Schema: maxLength < minLength")
    if "minItems" in node and "maxItems" in node and node["maxItems"] < node["minItems"]:
        raise ValueError("invalid JSON Schema: maxItems < minItems")
    for kw in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf"):
        if kw in node:
            v = node[kw]
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                raise ValueError(f"invalid JSON Schema: {kw} must be a finite number")
    if "minimum" in node and "maximum" in node and node["minimum"] > node["maximum"]:
        raise ValueError("invalid JSON Schema: minimum > maximum")
    if ("exclusiveMinimum" in node and "exclusiveMaximum" in node
            and node["exclusiveMinimum"] >= node["exclusiveMaximum"]):
        raise ValueError("invalid JSON Schema: exclusiveMinimum >= exclusiveMaximum")
    if "multipleOf" in node and node["multipleOf"] <= 0:
        raise ValueError("invalid JSON Schema: multipleOf must be > 0")
    if "pattern" in node and not isinstance(node["pattern"], str):
        raise ValueError("invalid JSON Schema: pattern must be a string")
    if "format" in node:
        fmt = node["format"]
        if not isinstance(fmt, str) or fmt not in KNOWN_FORMATS:
            raise ValueError(f"unsupported schema format: {fmt!r}")
    if node.get("additionalProperties") is False and (node.get("type") == "object" or "properties" in node):
        props = node.get("properties", {})
        for key in node.get("required", []):
            if key not in props:
                raise ValueError(f"unsatisfiable schema: required property {key!r} is not declared")


def validate_grammar_schema(schema, *, strict=False, require_object_root=False):
    """Validate a JSON Schema against the native grammar subset without requiring optional jsonschema.

    Returns the canonical compact UTF-8 JSON representation ready for wire transmission to the engine,
    or raises ValueError (HTTP 400) for unsupported keywords, malformed bounds, or invalid/cyclic $refs.
    """
    if not isinstance(schema, dict):
        raise ValueError("schema root must be an object")
    if require_object_root and schema.get("type") != "object":
        raise ValueError("schema root must be an object")
    encoded = json.dumps(schema, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    if len(encoded.encode("utf-8")) > 65536:
        raise ValueError("schema exceeds 64 KiB")
    stack, nodes, dependencies = [(schema, 0)], {}, {}
    count = 0
    while stack:
        node, depth = stack.pop()
        count += 1
        if count > 512 or depth > MAX_SCHEMA_DEPTH or not isinstance(node, dict):
            raise ValueError("schema exceeds supported node/depth limits or contains a non-object schema")
        nodes[id(node)] = node
        unsupported = set(node) - KEYWORDS
        if unsupported:
            raise ValueError("unsupported schema keywords: " + ", ".join(sorted(unsupported)))
        _check_node_constraints(node)
        props = node.get("properties", {})
        if not isinstance(props, dict):
            raise ValueError("schema properties must be an object")
        if strict and (node.get("type") == "object" or "properties" in node):
            required = node.get("required", [])
            if (node.get("additionalProperties") is not False or not isinstance(required, list)
                    or any(not isinstance(key, str) for key in required) or set(required) != set(props)):
                raise ValueError("strict object schemas require additionalProperties=false and every property required")
        children = list(props.values())
        if "items" in node:
            children.append(node["items"])
        if "additionalProperties" in node:
            ap = node["additionalProperties"]
            if isinstance(ap, dict):
                children.append(ap)
            elif not isinstance(ap, bool):
                raise ValueError("additionalProperties must be a boolean or schema object")
        for keyword in COMBINATORS:
            if keyword in node:
                branches = node[keyword]
                if not isinstance(branches, list) or not branches:
                    raise ValueError(f"{keyword} must be a non-empty array")
                children.extend(branches)
        stack.extend((child, depth + 1) for child in children)
        dependencies[id(node)] = [id(child) for child in children]
        for keyword in DEFINITIONS:
            definitions = node.get(keyword, {})
            if not isinstance(definitions, dict):
                raise ValueError(f"{keyword} must be an object")
            stack.extend((child, depth + 1) for child in definitions.values())
    for node_id, node in nodes.items():
        if "$ref" not in node:
            continue
        target = _resolve_local_pointer(schema, node["$ref"])
        if id(target) not in nodes:
            raise ValueError(f"$ref must point to a schema: {node['$ref']!r}")
        dependencies[node_id].append(id(target))
    depths = {}
    try:
        for node_id in TopologicalSorter(dependencies).static_order():
            depth = max((depths[child] + 1 for child in dependencies[node_id]), default=0)
            if depth > MAX_SCHEMA_DEPTH:
                raise ValueError("schema exceeds supported depth after resolving references")
            depths[node_id] = depth
    except CycleError:
        raise ValueError("recursive schema references are unsupported") from None
    return encoded


def extract_chat_json_schema(req):
    """Validate OpenAI Chat Completions `response_format` and return the canonical JSON Schema wire string, or None."""
    rf = req.get("response_format")
    if rf is None:
        return None
    if not isinstance(rf, dict):
        raise ValueError("response_format must be an object")
    kind = rf.get("type")
    if kind == "text":
        return None
    if kind == "json_object":
        schema = rf.get("schema")
        if schema is not None:
            return validate_grammar_schema(schema, strict=False, require_object_root=False)
        return '{"type":"object"}'
    if kind == "json_schema":
        spec = rf.get("json_schema")
        if not isinstance(spec, dict) or not isinstance(spec.get("schema"), dict):
            raise ValueError("response_format.json_schema requires a schema object")
        strict = spec.get("strict", False)
        if not isinstance(strict, bool):
            raise ValueError("response_format.json_schema.strict must be a boolean")
        return validate_grammar_schema(spec["schema"], strict=strict, require_object_root=False)
    raise ValueError(f"unsupported response_format.type: {kind!r}")


def compile_schema(schema, strict=False):
    global _VALIDATOR_TYPE
    nodes, dependencies = _schema_graph(schema, strict)
    if len(json.dumps(schema).encode()) > 65536:
        raise ValueError("schema exceeds 64 KiB")
    try:
        from jsonschema import Draft202012Validator
        from jsonschema.validators import extend
        from referencing import Registry
        from referencing.jsonschema import DRAFT202012
        Draft202012Validator.check_schema(schema)
    except ImportError:
        raise ValueError("structured output requires jsonschema (python -m pip install jsonschema)") from None
    except Exception as exc:
        raise ValueError(f"invalid JSON Schema: {getattr(exc, 'message', str(exc))}") from None
    for node in nodes.values():
        if "pattern" in node:
            if regex is None:
                raise ValueError("schema pattern validation requires regex (python -m pip install regex)")
            try:
                regex.compile(node["pattern"])
            except Exception as exc:
                raise ValueError(f"invalid JSON Schema: {exc}") from None
    registry = Registry()
    _check_references(nodes, dependencies, registry.resolver_with_root(DRAFT202012.create_resource(schema)))
    if _VALIDATOR_TYPE is None:
        def guarded(check):
            def validate(validator, value, instance, parent):
                context = VALIDATION_CONTEXT.get()
                if context is not None:
                    deadline, cancel = context
                    if time.monotonic() >= deadline:
                        raise ValueError("schema validation exceeded its one-second budget")
                    if cancel is not None and cancel.is_set():
                        raise ValueError("generation was cancelled")
                yield from check(validator, value, instance, parent)
            return validate
        keywords = {**Draft202012Validator.VALIDATORS, "pattern": _bounded_pattern}
        _VALIDATOR_TYPE = extend(Draft202012Validator, {name: guarded(check) for name, check in keywords.items()})
    return _VALIDATOR_TYPE(schema, registry=registry, format_checker=Draft202012Validator.FORMAT_CHECKER)


class ResponseValidation:
    VALIDATION_SECONDS = 1
    def __init__(self, req):
        text = req.get("text") if req.get("text") is not None else {}
        if not isinstance(text, dict) or set(text) - {"format"}:
            raise ValueError("text accepts only format")
        self.format = text.get("format") if text.get("format") is not None else {"type": "text"}
        if not isinstance(self.format, dict):
            raise ValueError("text.format must be an object")
        kind = self.format.get("type")
        self.validator, self.functions = None, {}
        if kind in ("text", "json_object"):
            if set(self.format) != {"type"}:
                raise ValueError("plain text/json_object format accepts only type")
        elif kind == "json_schema":
            if set(self.format) - {"type", "name", "schema", "strict"} or not isinstance(self.format.get("name"), str) or not self.format["name"]:
                raise ValueError("json_schema format requires name and schema")
            if "strict" in self.format and not isinstance(self.format["strict"], bool):
                raise ValueError("text.format.strict must be a boolean")
            self.validator = compile_schema(self.format.get("schema"), self.format.get("strict", False))
        else:
            raise ValueError("unsupported text.format.type")
        for tool in req.get("tools") or []:
            if isinstance(tool, dict) and tool.get("strict") is True:
                self.functions[tool.get("name")] = compile_schema(tool.get("parameters"), strict=True)
        self.buffered = kind != "text" or bool(self.functions)

    def prompt(self):
        if self.format["type"] == "text":
            return None
        return json_instruction(None if self.validator is None else self.format["schema"])

    def grammar_schema(self):
        kind = self.format["type"]
        if kind == "text":
            return None
        if kind == "json_object":
            return '{"type":"object"}'
        return json.dumps(self.format["schema"], separators=(",", ":"), ensure_ascii=False, allow_nan=False)

    def events(self, run, cancel=None):
        if not self.buffered:
            yield from run
            return
        held, used, done, context_token = [], 0, None, None
        try:
            for kind, data in run:
                if kind == "ping":
                    yield kind, data
                    continue
                if kind == "done":
                    done = data
                    break
                if kind == "event":
                    used += len(data.text.encode()) + 256
                    if used > MAX_BYTES:
                        raise OutputValidationError("structured output buffer exceeds 4 MiB")
                    held.append((kind, data))
            if done is None:
                raise OutputValidationError("generation ended before validation")
            if done["finish"] != "stop":
                yield "done", done
                return
            if cancel is not None and cancel.is_set():
                raise OutputValidationError("generation was cancelled", done)
            validation_started = time.monotonic()
            context_token = VALIDATION_CONTEXT.set((validation_started + self.VALIDATION_SECONDS, cancel))
            calls = [data for _, data in held if data.kind == "tool_call"]
            for event in calls:
                if not event.complete:
                    raise ValueError("incomplete function call cannot pass output validation")
                validator = self.functions.get(event.call.name)
                if validator:
                    value = _load(json.dumps(event.call.arguments, allow_nan=False))
                    error = next(validator.iter_errors(value), None)
                    if error is not None:
                        raise ValueError(f"strict function {event.call.name} failed schema validation at {list(error.absolute_path)}")
            content = "".join(data.text for _, data in held if data.kind == "content")
            if self.format["type"] != "text" and (content or not calls):
                value = _load(content)
                if not isinstance(value, dict):
                    raise ValueError("structured text must be a JSON object")
                error = next(self.validator.iter_errors(value), None) if self.validator else None
                if error is not None:
                    raise ValueError(f"text failed schema validation at {list(error.absolute_path)}")
            if time.monotonic() - validation_started > self.VALIDATION_SECONDS:
                raise ValueError("schema validation exceeded its one-second budget")
            if cancel is not None and cancel.is_set():
                raise ValueError("generation was cancelled")
            yield from held
            yield "done", done
        except (ValueError, RecursionError) as exc:
            raise OutputValidationError(str(exc), done) from exc
        finally:
            if context_token is not None:
                VALIDATION_CONTEXT.reset(context_token)
            run.close()
