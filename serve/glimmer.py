"""Muse Glimmer 1.5 support for the resident Tintero engine."""
from __future__ import annotations

import html
import json
import os
import re
import threading

from pathlib import Path

from serve import mongrelkv as mongrelkv_api
from serve.frontend import ChatTemplate, Event, OutputParser, ToolCall
from serve.server import Service, StrataEngine, Vision, mcp_requested, serve


_NAME = re.compile(r"[A-Za-z0-9_-]{1,64}")
_INVOKE = re.compile(r'<atem:invoke name="([A-Za-z0-9_-]+)">')
_PARAM = re.compile(r'<atem:parameter name="([^"<>]+)">')
_END = ("<|eom|>", "<|eot|>", "<|end_of_text|>")
_MAX_BODY = 64 * 1024  # buffer cap in characters; normal max_tokens still applies
_MAX_HEADER = 128


def _valid_name(name):
    return isinstance(name, str) and _NAME.fullmatch(name) and name not in {"user", "self", "commentary"}


def _tools(tools):
    schemas = {}
    for tool in tools or []:
        if (not isinstance(tool, dict) or not _valid_name(tool.get("name"))
                or tool.get("type", "function") != "function" or tool.get("strict") is True):
            raise ValueError("Glimmer supports ordinary function tools only (no strict mode or reserved names)")
        name = tool["name"]
        schema = tool.get("parameters", {})
        if (name in schemas or not isinstance(schema, dict) or schema.get("type", "object") != "object"
                or not isinstance(schema.get("properties", {}), dict)
                or not isinstance(schema.get("required", []), list)
                or not all(isinstance(k, str) for k in schema.get("required", []))):
            raise ValueError("Glimmer tools need unique names and object parameter schemas")
        schemas[name] = schema
    return schemas


def _json_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON keys")
    return obj


def _call(name, body, schema):
    block = body.strip()
    if not block.startswith("<atem:function_calls>") or not block.endswith("</atem:function_calls>"):
        return None
    block = block[len("<atem:function_calls>"):-len("</atem:function_calls>")].strip()
    match = _INVOKE.match(block)
    if not match or match[1] != name or not block.endswith("</atem:invoke>"):
        return None
    properties = schema.get("properties", {})
    extra = schema.get("additionalProperties", False)  # the embedded template uses the same default
    args, params = {}, block[match.end():-len("</atem:invoke>")].strip()
    at = 0
    while at < len(params):
        param = _PARAM.match(params, at)
        if not param:
            return None
        end = params.find("</atem:parameter>", param.end())
        if end < 0:
            return None
        key, value = html.unescape(param[1]), params[param.end():end]
        if key in args or (key not in properties and extra is False):
            return None
        if any(tag in value for tag in ("<atem:", "</atem:")):
            return None  # reserved delimiters are ambiguous inside a raw ATEM string
        prop = properties.get(key, extra)
        typ = prop.get("type") if isinstance(prop, dict) else None
        if typ and typ != "string" and typ != ["string"]:
            try:
                value = json.loads(value, object_pairs_hook=_json_object)
                json.dumps(value, allow_nan=False)  # reject NaN, Infinity, and overflowing exponents
            except (ValueError, RecursionError):
                return None
            types = typ if isinstance(typ, list) else [typ]
            checks = {"null": lambda v: v is None, "boolean": lambda v: type(v) is bool,
                      "integer": lambda v: type(v) is int, "number": lambda v: type(v) in (int, float),
                      "object": lambda v: isinstance(v, dict), "array": lambda v: isinstance(v, list),
                      "string": lambda v: isinstance(v, str)}
            if not any(isinstance(t, str) and t in checks and checks[t](value) for t in types):
                return None
        args[key] = value
        at = end + len("</atem:parameter>")
        while at < len(params) and params[at].isspace():
            at += 1
    if not set(schema.get("required", [])).issubset(args):
        return None
    return ToolCall(name=name, arguments=args)


class GlimmerTemplate(ChatTemplate):
    tool_links = True
    glimmer = True

    def __init__(self, metadata, tokenizer, effort="low"):
        super().__init__(source=metadata["tokenizer.chat_template"])
        self.bos = tokenizer.tokens[metadata["tokenizer.ggml.bos_token_id"]]
        self.effort = effort

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if tools or any(m.get("tool_calls") or m.get("role") == "tool" for m in messages):
            if "<atem:function_calls>" not in self.source:
                raise ValueError("Glimmer tools require a GGUF with the ATEM chat template")
            _tools(tools)
        for m in messages:
            if isinstance(m.get("content"), list) and any(p.get("type") not in ("text", "image") for p in m["content"]):
                raise ValueError("Glimmer accepts text and images only")
            for c in m.get("tool_calls") or []:
                fn = c["function"]
                if not _valid_name(fn.get("name")) or not isinstance(fn.get("arguments"), dict):
                    raise ValueError("invalid Glimmer tool call in message history")
        if kwargs.get("_mongrel_kv") is not None:
            effort = None
        else:
            effort = kwargs.get("effort_name") or kwargs.get("reasoning_effort") or self.effort
            if kwargs.get("enable_thinking") is False:
                raise ValueError("Glimmer requires reasoning. Use reasoning_effort=low for short answers.")
            effort = {"max": "xhigh", "auto": None}.get(effort, effort)
        functions = [{"type": "function", "function": t} for t in tools or []]
        return self.template.render(messages=messages, tools=functions, bos_token=self.bos,
                                    reasoning_effort=effort, add_generation_prompt=add_generation_prompt)

    @staticmethod
    def output_parser(tools=None):
        return GlimmerParser(tools=tools)


class GlimmerParser(OutputParser):
    """Stream final text. Emit one allowlisted ATEM call only at a complete segment boundary."""

    consume_stop_token = True

    def __init__(self, tools=None):
        super().__init__()
        self.tools = _tools(tools)
        self.header = True
        self.recipient = ""
        self.final_started = False
        self.parts = []
        self.size = 0

    def feed(self, delta):
        if self.finished:
            return []
        self.buf += delta
        events = []
        while self.buf:
            if self.header:
                at = self.buf.find("<|message|>")
                boundary = min((self.buf.index(tag) for tag in _END if tag in self.buf), default=-1)
                if boundary >= 0 and (at < 0 or boundary < at):
                    ending = next(tag for tag in _END if self.buf.startswith(tag, boundary))
                    self.buf = self.buf[boundary + len(ending):]
                    if ending != "<|eom|>":
                        self.finished = True
                        self.buf = ""
                        break
                    self.size = 0
                    continue
                if at < 0:
                    held = self._hold(self.buf, ("<|message|>", *_END))
                    if len(self.buf) - held > _MAX_HEADER:
                        self.size = _MAX_HEADER + 1
                        self.buf = self.buf[-held:] if held else ""
                    break
                header = self.buf[:at].strip().removeprefix("<|start|>assistant ")
                valid = self.size <= _MAX_HEADER and at <= _MAX_HEADER and header.startswith("to=")
                self.recipient = header[3:] if valid else ""
                self.final_started |= self.recipient == "user"
                self.buf = self.buf[at + len("<|message|>"):]
                self.state = ("content" if self.recipient == "user" else
                              "call" if not self.final_started and self.recipient in self.tools else "reasoning")
                self.size, self.header = 0, False
            at = min((self.buf.index(tag) for tag in _END if tag in self.buf), default=-1)
            end = at if at >= 0 else len(self.buf) - self._hold(self.buf, _END)
            if self.state == "content" and end:
                events.append(Event("content", self.buf[:end]))
            elif self.state == "call" and end:
                self.size += end
                if self.size <= _MAX_BODY:
                    self.parts.append(self.buf[:end])
                else:
                    self.parts.clear()
            self.buf = self.buf[end:]
            if at < 0:
                break
            ending = next(tag for tag in _END if self.buf.startswith(tag))
            if self.state == "call" and ending != "<|end_of_text|>" and self.size <= _MAX_BODY:
                call = _call(self.recipient, "".join(self.parts), self.tools[self.recipient])
                if call:
                    events.append(Event("tool_call", call=call))
                    self.finished = True
            self.parts.clear()
            self.size, self.header, self.state = 0, True, "reasoning"
            if self.finished or ending != "<|eom|>":
                self.finished = True
                self.buf = ""
                break
            self.buf = self.buf[len(ending):]
        return events

    def finish(self):
        self.buf = ""
        self.parts.clear()
        self.finished = True
        return []


class GlimmerService(Service):
    def supports_video(self):
        return False

    def _expand_media(self, ids, enc, inkling):
        special = self.tok.special_tokens
        patch = special["<|patch|>"]
        if ids.count(patch) != len(enc):
            raise ValueError("Glimmer image count does not match the chat template")
        images = iter(enc)
        expanded = []
        for token in ids:
            if token != patch:
                expanded.append(token)
                continue
            kind, count = next(images)
            if kind != "image" or not isinstance(count, int) or count <= 0:
                raise ValueError("expected Glimmer image embeddings")
            expanded.append(special["<|image_start|>"])
            expanded.extend([patch] * count)
            expanded.append(special["<|image_end|>"])
        return expanded

    def check_request(self, req):
        super().check_request(req)
        if req.get("temperature") not in (0, None) or req.get("thinking_budget"):
            raise ValueError("Glimmer currently supports greedy decoding without a thinking budget")
        if StrataEngine.penalty_keys(req):
            raise ValueError("Glimmer does not support repetition penalties")
        if req.get("loop_guard") is True or mcp_requested(req):
            raise ValueError("Glimmer does not support the loop guard or server-side MCP tools")
        if req.get("_responses") or req.get("_api") == "anthropic":
            choice = req.get("tool_choice")
            if (req.get("tools") or choice not in (None, "auto", "none", {"type": "auto"}, {"type": "none"})
                    or any(isinstance(m, dict) and (m.get("tool_calls") or m.get("role") == "tool"
                           or (isinstance(m.get("content"), list) and any(isinstance(b, dict) and
                               b.get("type") in {"tool_use", "tool_result"} for b in m["content"])))
                           for m in req.get("messages", []))):
                raise ValueError("Glimmer tools are supported only in /v1/chat/completions")
            return
        if req.get("tool_choice") not in (None, "auto", "none"):
            raise ValueError("Glimmer supports tool_choice auto or none only")
        if req.get("tool_choice") != "none":
            tools = req.get("tools")
            if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict)
                    and t.get("type") == "function" and isinstance(t.get("function"), dict) for t in tools)):
                raise ValueError("Glimmer expects OpenAI function tool definitions")


def run_server(args, tokenizer, template):
    mk_policy = mongrelkv_api.policy_from_args(args)
    if mk_policy.enabled and getattr(args, "model", None):
        model_parent = Path(args.model).parent
        if model_parent.is_dir():
            mongrelkv_api.apply_model_dir_base_fingerprint(model_parent, mk_policy)
    command = mk_policy.to_engine_args() + [args.model, str(args.context)]
    if args.draft:
        command.extend([args.draft, str(args.width)])
    if args.mmproj:
        required = {"<|patch|>": 200092, "<|image_start|>": 200080, "<|image_end|>": 200081}
        if any(tokenizer.special_tokens.get(k) != v for k, v in required.items()):
            raise ValueError("expected Muse Glimmer 1.5 image tokens")
    env = os.environ.copy()
    if args.parallel is not None:
        env["TINTERO_GLIMMER_PARALLEL"] = str(args.parallel)
    engine = StrataEngine(args.exe, command, env=env)
    vision = None
    try:
        if args.parallel is not None and (engine.multi or 1) != args.parallel:
            raise RuntimeError("Glimmer did not enable the requested number of slots. Rebuild tintero-glimmer.")
        if args.mmproj:
            vision = Vision({"exe": args.vision_exe, "mmproj": args.mmproj, "model": args.model,
                             "threads": 6, "max_tokens": 512}, start=False)
        service = GlimmerService(engine, tokenizer, template, "glimmer", vision=vision,
                                 sampling_defaults={"temperature": 0},
                                 mongrel_kv_policy=mk_policy)
        if engine.multi:
            service.fifo.set_capacity(engine.multi)
        service.stop_ids = service.eos_ids = {tokenizer.special_ids["tokenizer.ggml." + name + "_token_id"]
                                              for name in ("eot", "eos")}
        service.loop_guard = False
        service.think_end_id = None
        server = serve(service, port=args.port)
        print(f"Glimmer listening on http://127.0.0.1:{server.server_port}/v1", flush=True)
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
    finally:
        engine.shutdown()
        if vision:
            vision.close()
