"""serve/frontend.py - the request/response layer between API clients and the engine.

Everything here is text: no model, no GPU. The engine consumes token ids and produces text deltas; this module

  * normalizes OpenAI Chat Completions and Anthropic Messages requests into the chat template's message form,
  * renders the model's own Jinja chat template exactly as Hugging Face does,
  * parses the streamed output incrementally into reasoning (`<think>...</think>`), content and tool calls in
    either XML form - `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` (what
    InklingRewriter turns Inkling's calls into) or Qwen's (`<tool_call><function=NAME><parameter=P>VALUE</parameter>
    ...</function></tool_call>`) - never emitting a partial tag to the client.
"""
from __future__ import annotations

import json
import copy
import re
import threading
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import jinja2
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

from serve.response_schema import json_instruction, with_system_note


# ------------------------------------------------------------------------------------------------ template
class GenerationBlock(Extension):
    """Render the assistant span that training templates mark for the loss mask."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.Scope(body).set_lineno(line)


class ChatTemplate:
    """The model's chat template, rendered with the same Jinja settings as transformers' apply_chat_template."""

    def __init__(self, path: str | Path | None = None, *,
                 source: str | None = None, tokenizer_pre: str | None = None):
        def raise_exception(message):
            raise jinja2.exceptions.TemplateError(message)

        def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
            return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=["jinja2.ext.loopcontrols", GenerationBlock])
        env.filters["tojson"] = tojson
        env.globals["raise_exception"] = raise_exception
        self.nemochonk = tokenizer_pre == "tekken-num3"
        self.qwen4 = tokenizer_pre == "qwen4"
        self.source = source if source is not None else Path(path).read_text(encoding="utf-8")
        self.template = env.from_string(self.source)
        # A Qwen template (Qwen4's, and the Qwen3.x ones before it): it writes each tool as
        # `tool | tojson`, and Qwen's reference render (transformers' apply_chat_template, the pack's chat_golden.json)
        # gets the tools in OpenAI's form - {"type": "function", "function": {...}} - so that is how they go in.
        self.qwen = ("<|im_start|>" in self.source
                     and "<function=" in self.source and "tool | tojson" in self.source)
        # Inkling 2 (thinkingmachines' own template, tools/ik2/chat_template.jinja): typed segments in place of tags -
        # <|content_thinking|>, <|content_text|>, a tool call <|message_model|>NAME<|content_invoke_tool_json|>{"name",
        # "args"}<|end_message|> - which InklingRewriter turns into what OutputParser reads; reasoning_effort by name
        # (none .. max, its effort_map) or a number; tool call arguments must be objects
        self.inkling = "<|content_invoke_tool_json|>" in self.source and "effort_map" in self.source
        self.keeps_thinking = self.inkling or (
            self.qwen and "preserve_thinking is undefined or preserve_thinking is true" in self.source)



    def opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block."""
        end = prompt.rstrip()
        return end.endswith("<think>")

    def render(self, messages: list[dict], tools: list[dict] | None = None, add_generation_prompt: bool = True,
               **kwargs) -> str:
        name = kwargs.pop("effort_name", None)
        if kwargs.get("reasoning_effort") == AUTO:   # "auto": the model's own default - the template is told nothing
            kwargs.pop("reasoning_effort")
            name = None
        if self.nemochonk:
            from serve.nemochonk import render
            effort = "low" if kwargs.get("enable_thinking") is False else kwargs.get("reasoning_effort", "high")
            return render(messages, tools, effort)
        if self.inkling:
            # thinking off is effort "none" (the template's 0); a level it knows by name goes as it is; none named:
            # the template's default (0.9, its "high")
            off = kwargs.pop("enable_thinking", None) is False
            level = kwargs.pop("reasoning_effort", None)
            level = name or level
            kwargs.pop("thinking_mode", None)
            if off:
                kwargs["reasoning_effort"] = "none"
            elif level in INKLING_EFFORT:
                kwargs["reasoning_effort"] = level
            return self.template.render(messages=inkling_messages(messages), tools=tools,
                                        add_generation_prompt=add_generation_prompt, **kwargs)
        if kwargs.get("reasoning_effort") in QWEN_EFFORT:
            levels = {"low": "low", "high": "high", "max": "xhigh"} if self.qwen4 else QWEN_EFFORT
            kwargs["reasoning_effort"] = levels[kwargs["reasoning_effort"]]
        if add_generation_prompt:
            # The parser treats a generated turn as reasoning unless explicitly disabled. Pass
            # that same default to templates which use enable_thinking; templates which ignore it
            # remain unchanged.
            kwargs["enable_thinking"] = kwargs.get("enable_thinking") is not False
        if self.qwen and tools:
            tools = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        return self.template.render(messages=messages, tools=tools, add_generation_prompt=add_generation_prompt,
                                    **kwargs)

# ------------------------------------------------------------------------------------------------ requests
def _text_of(content) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    return "".join(part.get("text", "") for part in content if isinstance(part, dict) and part.get("type") in
                   ("text", "input_text", None))


IMAGE_PARTS = ("image_url", "input_image", "image")
VIDEO_PARTS = ("video_url", "input_video", "video")

AUTO = "auto"
EFFORT = {"none": None, "off": None, "minimal": None, "disabled": None, "false": None, "no_think": None,
          "low": "low", "medium": "high", "high": "high", "xhigh": "max", "max": "max", "maximum": "max",
          "auto": AUTO, "default": AUTO}
QWEN_EFFORT = {"low": "low", "high": "medium", "max": "xhigh"}   # the same levels in a Qwen3.x template's words
EFFORT_NAMES = ("low", "medium", "high", "xhigh", "max")
EFFORT_WORDS = "none, auto, low, medium, high, xhigh or max"


def effort_level(value) -> str | None:
    """A client's spelling -> the level's name (none / low / high / max, or auto: the model's own default); None when
    none is given or it is unknown."""
    if value is None or value == "":
        return None
    if value is False:
        return "none"
    key = str(value).strip().lower()
    return (EFFORT[key] or "none") if key in EFFORT else None


def effort_name(value) -> str | None:
    """A client's spelling -> the requested level name (none / auto / low / medium / high / xhigh / max); None when none is
    given or it is unknown."""
    level = effort_level(value)
    if level is None or level == "none":
        return level
    key = str(value).strip().lower()
    return key if key in EFFORT_NAMES else level


def effort_kwargs(value) -> dict:
    """A reasoning effort as given by a client -> the template's kwargs.  Unknown values are a 400, not a crash."""
    if value is None or value == "":
        return {}
    if value == 0:
        return {"enable_thinking": False}
    key = str(value).strip().lower()
    if key not in EFFORT:
        raise ValueError(f"unknown reasoning effort {value!r}: use {EFFORT_WORDS}")
    level = EFFORT[key]
    if level is None:
        return {"enable_thinking": False}
    name = effort_name(value)
    return {"reasoning_effort": level} if name == level else {"reasoning_effort": level, "effort_name": name}


TOKEN_CAP_HINT = ('to cap the thinking in tokens, set "thinking_budget" (the dashboard\'s Thinking budget) - '
                  'reasoning_effort is not a token count')


def config_effort(value):
    if (type(value) is int or type(value) is float or
            isinstance(value, str) and value.strip().lstrip("+-").replace(".", "", 1).isdecimal()):
        raise ValueError(f"reasoning_effort is a level ({EFFORT_WORDS}), not a number: {TOKEN_CAP_HINT}")
    effort_kwargs(value)
    return value


def budget_effort(tokens) -> dict:
    """Anthropic's thinking budget (budget_tokens) -> a level: under 2K Low, under 8K High, else Max."""
    try:
        n = int(tokens)
    except (TypeError, ValueError):
        return {}
    return {"reasoning_effort": "low" if n < 2048 else "high" if n < 8192 else "max"}


def _has_media(content) -> bool:
    return isinstance(content, list) and any(isinstance(p, dict) and p.get("type") in IMAGE_PARTS + VIDEO_PARTS
                                             for p in content)


def _image_source(part: dict) -> str:
    """An image part's source as one string: a data: URL, an http(s) URL or a local file path.
    OpenAI: {"type": "image_url", "image_url": {"url": ...}} (or "image_url": "..."), Responses-style
    {"type": "input_image", "image_url": ...}; Anthropic: {"type": "image", "source": {"type": "base64",
    "media_type": ..., "data": ...}} or {"source": {"type": "url", "url": ...}}."""
    if part.get("type") == "image":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'image/png')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("image_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _video_source(part: dict) -> str:
    """A video part's source as one string, the same forms as an image's: OpenAI
    {"type": "video_url", "video_url": {"url": ...}} (or "video_url": "..."), Responses-style
    {"type": "input_video", "video_url": ...}; Anthropic: {"type": "video", "source": {...}}."""
    if part.get("type") == "video":
        src = part.get("source") or {}
        if src.get("type") == "base64":
            return f"data:{src.get('media_type', 'video/mp4')};base64,{src.get('data', '')}"
        return src.get("url") or src.get("path") or ""
    url = part.get("video_url")
    if isinstance(url, dict):
        url = url.get("url")
    return url or ""


def _parts_of(content):
    """Message content for the template: a string when there is no media (unchanged behaviour), otherwise the
    template's list form - text items and image / video items, in order - whose media items carry their source."""
    if not _has_media(content):
        return _text_of(content)
    items = []
    for part in content:
        if not isinstance(part, dict):
            continue
        if part.get("type") in IMAGE_PARTS:
            items.append({"type": "image", "source": _image_source(part)})
        elif part.get("type") in VIDEO_PARTS:
            items.append({"type": "video", "source": _video_source(part)})
        elif part.get("type") in ("text", "input_text", None) and "text" in part:
            items.append({"type": "text", "text": part.get("text", "")})
    return items


def images_of(messages: list[dict]) -> list[str]:
    """The image sources of the rendered conversation, in prompt order (the template renders one
    <|vision_start|><|image_pad|><|vision_end|> per image item, message by message)."""
    return [item["source"] for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") == "image"]


def media_of(messages: list[dict]) -> list[tuple[str, str]]:
    """The (kind, source) of the conversation's media, "image" or "video", in prompt order - the order the
    template renders their markers in, so the order their embeddings are read in."""
    return [(item["type"], item["source"]) for m in messages if isinstance(m.get("content"), list)
            for item in m["content"] if item.get("type") in ("image", "video")]


# A special token's text written INSIDE a message is that text, not the token.  The rendered prompt is encoded with the
# special literals parsed (and GLM's type-4 ones - <think>, </think>, <tool_call>, <tool_response>, <arg_key>, ... - are
# matched even without), so a user quoting "</think>", a file an agent reads that holds "<|user|>", or a tool result
# that prints "</tool_response>" handed the model a real end of thinking, a new turn or the end of the result.  Before
# the template is rendered every such literal in the messages and tools is swapped for a private-use character; the
# server turns them back into their text after rendering and encodes those spans as ordinary text
# (Tokenizer.encode(..., plain=spans)).  Only the literals the template itself writes stay special tokens.
LITERAL_MARK0 = 0xF0E00
# typed on purpose: GLM's "/nothink" in a user message turns thinking off for that turn, as the model was trained
KEPT_LITERALS = {"/nothink"}
# a client replaying the model's own raw call text in an assistant message sends the tokens the model wrote
CALL_TAGS = {"<tool_call>", "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>", "</arg_value>"}


def literal_tags(specials) -> dict[str, str]:
    """{literal: its mark} for the tokenizer's special literals (both kinds), longest first as the tokenizer matches
    them - a literal inside a longer one is not marked before it.  {} without any (a tokenizer that has none)."""
    names = sorted({s for s in specials or () if s and s not in KEPT_LITERALS}, key=lambda s: (-len(s), s))
    return {s: chr(LITERAL_MARK0 + k) for k, s in enumerate(names)}


def _mark(text: str, tags: dict[str, str]) -> str:
    for tag, mark in tags.items():
        if tag in text:
            text = text.replace(tag, mark)
    return text


def _mark_deep(v, tags: dict[str, str]):
    if isinstance(v, str):
        return _mark(v, tags)
    if isinstance(v, dict):
        return {k: _mark_deep(x, tags) for k, x in v.items()}
    if isinstance(v, list):
        return [_mark_deep(x, tags) for x in v]
    return v


def _has_tag(v, tags: dict[str, str]) -> bool:
    if isinstance(v, str):
        return any(tag in v for tag in tags)
    if isinstance(v, dict):
        return any(_has_tag(x, tags) for x in v.values())
    if isinstance(v, list):
        return any(_has_tag(x, tags) for x in v)
    return False


def mark_literals(messages: list[dict], tools: list[dict] | None, tags: dict[str, str]):
    """-> (messages, tools, changed): every special literal in the messages' and tools' text swapped for its mark.
    Nothing to mark: the same objects back and False - such a prompt renders and encodes exactly as before.
    An assistant message keeps the call tags it wrote (its raw call text, replayed) and, when its content opens with a
    whole <think>...</think> block (clients that send the reasoning inline), that one block's two tags: the template
    takes the reasoning apart at them.  Its structured tool_calls are data: everything in them is marked."""
    if not tags or (not _has_tag(messages, tags) and not _has_tag(tools, tags)):
        return messages, tools, False
    own = {t: v for t, v in tags.items() if t not in CALL_TAGS}
    out = []
    for m in messages:
        m = dict(m)
        assistant = m.get("role") == "assistant"
        content = m.get("content")
        for k, v in m.items():
            if k != "role":
                m[k] = _mark_deep(v, own if assistant and k != "tool_calls" else tags)
        if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
            i, j = content.index("<think>") + len("<think>"), content.index("</think>")
            m["content"] = content[:i] + _mark(content[i:j], own) + "</think>" + _mark(content[j + len("</think>"):], own)
        out.append(m)
    return out, _mark_deep(tools, tags), True


_SAME = object()   # (LiteralMemo: nothing to mark in this text)


class LiteralMemo:
    """mark_literals by text (MAYA_PROMPT_MEMO): _mark's answers remembered per text, so a re-sent history costs a dict
    lookup a string instead of every literal searched in every string - a pure function of the text and the tags, the
    same result.  Two generations, cap characters a generation; the old one goes when the new one is full."""

    def __init__(self, tags: dict[str, str], cap: int = 48_000_000):
        self.tags, self.own = tags, {t: v for t, v in tags.items() if t not in CALL_TAGS}
        self.cap, self.chars = cap, 0
        self.new, self.old = ({}, {}), ({}, {})

    def _look(self, text: str, kind: int):
        hit = self.new[kind].get(text)
        if hit is None:
            hit = self.old[kind].get(text)
            if hit is None:
                out = _mark(text, self.own if kind else self.tags)
                hit = _SAME if out is text else out
            self.new[kind][text] = hit
            self.chars += len(text)
            if self.chars > self.cap:
                self.old, self.new, self.chars = self.new, ({}, {}), 0
        return hit

    def mark(self, text: str, kind: int = 0) -> str:
        hit = self._look(text, kind)
        return text if hit is _SAME else hit

    def deep(self, v, kind: int = 0):
        if isinstance(v, str):
            return self.mark(v, kind)
        if isinstance(v, dict):
            return {k: self.deep(x, kind) for k, x in v.items()}
        if isinstance(v, list):
            return [self.deep(x, kind) for x in v]
        return v

    def has(self, v) -> bool:
        if isinstance(v, str):
            return self._look(v, 0) is not _SAME
        if isinstance(v, dict):
            return any(self.has(x) for x in v.values())
        if isinstance(v, list):
            return any(self.has(x) for x in v)
        return False

    def mark_literals(self, messages: list[dict], tools: list[dict] | None):
        """mark_literals(messages, tools, self.tags), the same result."""
        if not self.tags or (not self.has(messages) and not self.has(tools)):
            return messages, tools, False
        out = []
        for m in messages:
            m = dict(m)
            assistant = m.get("role") == "assistant"
            content = m.get("content")
            for k, v in m.items():
                if k != "role":
                    m[k] = self.deep(v, 1 if assistant and k != "tool_calls" else 0)
            if assistant and isinstance(content, str) and content.lstrip().startswith("<think>") and "</think>" in content:
                i, j = content.index("<think>") + len("<think>"), content.index("</think>")
                m["content"] = content[:i] + self.mark(content[i:j], 1) + "</think>" + self.mark(content[j + len("</think>"):], 1)
            out.append(m)
        return out, self.deep(tools, 0), True


def unmark_literals(prompt: str, tags: dict[str, str]) -> tuple[str, list[tuple[int, int]]]:
    """The rendered prompt with the marks turned back into their literals' text, and the (start, end) spans of those
    literals in it - the spans the tokenizer encodes as ordinary text."""
    marks = {v: k for k, v in tags.items()}
    if not marks:
        return prompt, []
    out, spans, pos, n = [], [], 0, 0
    for m in re.finditer("[" + "".join(map(re.escape, marks)) + "]", prompt):
        out.append(prompt[pos:m.start()])
        n += m.start() - pos
        tag = marks[m.group(0)]
        out.append(tag)
        spans.append((n, n + len(tag)))
        n += len(tag)
        pos = m.end()
    if not spans:
        return prompt, []
    out.append(prompt[pos:])
    return "".join(out), spans


def _late_system_to_user(messages: list[dict]) -> list[dict]:
    """The chat template takes a system message only at the start ("System message must be at the beginning").
    Clients also send them mid-conversation - Claude Code's hook context as {"role": "system"} after the first user
    turn, some OpenAI clients a late "developer" message (issue #56) - so those become user messages, in place:
    merging them into the first one would change the prompt's start and cost the conversation cache every turn."""
    return [dict(m, role="user") if m.get("role") == "system" and i > 0 else m for i, m in enumerate(messages)]


_TOOL_ORDERS: "OrderedDict[frozenset, tuple]" = OrderedDict()   # a set of tool names -> the order it first came in
_TOOL_ORDERS_LOCK = threading.Lock()
_TOOL_ORDERS_MAX = 64


def stable_tool_order(tools: list[dict] | None) -> list[dict] | None:
    """The same set of tools comes back in the order it was first seen.  Clients send their tools in the order their
    MCP servers finished registering, which can differ from one request (or one client restart) to the next, and the
    template renders the tool list at the start of the prompt: one swap moved the shared prefix back to the system
    prompt and the whole conversation was read again.  A tool set's first request is left as sent (its prompt is what
    the client asked for); later ones with the same names in another order are put back in that first order.
    Duplicate or missing names, or fewer than two tools: as sent."""
    if not tools or len(tools) < 2:
        return tools
    names = [t.get("name") if isinstance(t, dict) else None for t in tools]
    if not all(isinstance(n, str) for n in names) or len(set(names)) != len(names):
        return tools
    key = frozenset(names)
    with _TOOL_ORDERS_LOCK:
        order = _TOOL_ORDERS.get(key)
        if order is None:
            _TOOL_ORDERS[key] = tuple(names)
            while len(_TOOL_ORDERS) > _TOOL_ORDERS_MAX:
                _TOOL_ORDERS.popitem(last=False)
            return tools
        _TOOL_ORDERS.move_to_end(key)
    pos = {n: k for k, n in enumerate(order)}
    return sorted(tools, key=lambda t: pos[t["name"]])


def _json_format_note(req: dict, messages: list[dict]) -> list[dict]:
    """response_format json_object / json_schema: the model is told to answer in JSON, with the schema when there is
    one (OpenAI's json_schema.schema, or llama.cpp's response_format.schema), as the Responses API tells it.  The
    answer is still held and its JSON sent alone at the end (server.openai_chunks); nothing checks it against the
    schema."""
    rf = req.get("response_format")
    if not isinstance(rf, dict) or rf.get("type") not in ("json_object", "json_schema"):
        return messages
    spec = rf.get("json_schema")
    schema = spec.get("schema") if isinstance(spec, dict) else rf.get("schema")
    return with_system_note(messages, json_instruction(schema if isinstance(schema, dict) else None))


def openai_to_messages(req: dict, *, tool_links: bool = False) -> tuple[list[dict], list[dict] | None, dict]:
    messages = []
    pending = {}  # when the template correlates tool results with call IDs
    seen = set()
    for m in req.get("messages", []):
        role = m.get("role")
        if role == "developer":
            role = "system"
        out = {"role": role, "content": _parts_of(m.get("content")) if role in ("user", "tool", "assistant") else _text_of(m.get("content"))}
        if m.get("reasoning_content"):
            out["reasoning_content"] = m["reasoning_content"]
        if m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                fn = c.get("function", c)
                args = fn.get("arguments")
                if isinstance(args, str):               # the template requires a mapping, not a JSON string
                    args = json.loads(args) if args.strip() else {}
                if tool_links and args is not None and not isinstance(args, dict):
                    raise ValueError("tool call arguments must be an object")
                call = {"function": {"name": fn.get("name"), "arguments": args or {}}}
                if tool_links:
                    cid = c.get("id")
                    if role != "assistant" or not isinstance(cid, str) or not cid or cid in seen:
                        raise ValueError("tool history needs unique assistant tool call IDs")
                    seen.add(cid)
                    pending[cid] = fn.get("name")
                    call["id"] = cid
                calls.append(call)
            out["tool_calls"] = calls
        if tool_links and role == "tool":
            cid = m.get("tool_call_id")
            if not isinstance(cid, str) or cid not in pending:
                raise ValueError("tool result needs a matching assistant tool_call_id")
            out.update(tool_call_id=cid, name=pending.pop(cid))
        if role == "assistant" and not out["content"] and not out.get("tool_calls") and not out.get("reasoning_content"):
            continue   # an empty turn is not rendered: a history of them teaches the model to answer with nothing
        messages.append(out)
    tools = stable_tool_order([t.get("function", t) if isinstance(t, dict) and t.get("type") == "function" else t
                               for t in req.get("tools") or []] or None)
    tc = req.get("tool_choice")
    if tc == "none":   # the tools stay declared to the client, but none is offered to the model
        tools = None
    kwargs = {}
    # OpenAI Chat Completions: "reasoning_effort"; Responses style: "reasoning": {"effort": ...}
    reasoning = req.get("reasoning") if isinstance(req.get("reasoning"), dict) else {}
    kwargs.update(effort_kwargs(req.get("reasoning_effort", reasoning.get("effort"))))
    # the vLLM / llama.cpp convention: {"chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "low"}}
    for k, v in (req.get("chat_template_kwargs") or {}).items():
        if k == "enable_thinking" and not v:
            kwargs = {"enable_thinking": False}
        elif k == "reasoning_effort" and "enable_thinking" not in kwargs:
            kwargs.update(effort_kwargs(v))
    if req.get("enable_thinking") is False:
        kwargs["enable_thinking"] = False
    # "required" / a named function: the answer starts with the call (Service.prepare; from Strata #790)
    if tools and tc == "required":
        kwargs["_force_tool"] = ""
    elif tools and isinstance(tc, dict) and tc.get("type") == "function" and (tc.get("function") or {}).get("name"):
        kwargs["_force_tool"] = tc["function"]["name"]
    return _late_system_to_user(_json_format_note(req, messages)), tools, kwargs


def anthropic_to_messages(req: dict) -> tuple[list[dict], list[dict] | None, dict]:
    messages = []
    system = req.get("system")
    if system:
        text = _text_of(system)
        messages.append({"role": "system", "content": text})
    for m in req.get("messages", []):
        content = m.get("content")
        if isinstance(content, str):
            messages.append({"role": m["role"], "content": content})
            continue
        if m.get("role") == "user" and _has_media(content) and not any(
                isinstance(b, dict) and b.get("type") == "tool_result" for b in content):
            messages.append({"role": "user", "content": _parts_of(content)})
            continue
        text, reasoning, calls = [], [], []
        for block in content or []:
            kind = block.get("type")
            if kind == "text":
                text.append(block.get("text", ""))
            elif kind == "thinking":
                reasoning.append(block.get("thinking", ""))
            elif kind == "tool_use":
                call = {"function": {"name": block.get("name"), "arguments": block.get("input") or {}}}
                calls.append(call)
            elif kind == "tool_result":
                messages.append({"role": "tool", "content": _parts_of(block.get("content"))})
        if text or calls or reasoning:
            out = {"role": m["role"], "content": "".join(text)}
            if reasoning:
                out["reasoning_content"] = "".join(reasoning)
            if calls:
                out["tool_calls"] = calls
            messages.append(out)
    tools = [{"name": t["name"], "description": t.get("description", ""),
              "parameters": t.get("input_schema", {})} for t in req.get("tools") or []] or None
    tools = stable_tool_order(tools)
    if isinstance(req.get("tool_choice"), dict) and req["tool_choice"].get("type") == "none":
        tools = None
    kwargs = {}
    # Anthropic: "thinking": {"type": "disabled"} or {"type": "enabled", "budget_tokens": N};
    # "output_config": {"effort": "low" | "medium" | "high"}
    thinking = req.get("thinking")
    effort = (req.get("output_config") or {}).get("effort") if isinstance(req.get("output_config"), dict) else None
    if isinstance(thinking, dict) and thinking.get("type") == "disabled":
        kwargs["enable_thinking"] = False
    elif effort is not None and effort != "":
        kwargs.update(effort_kwargs(effort))
    elif isinstance(thinking, dict) and thinking.get("budget_tokens"):
        kwargs.update(budget_effort(thinking["budget_tokens"]))
    if req.get("enable_thinking") is False:
        kwargs["enable_thinking"] = False
    tc = req.get("tool_choice") if isinstance(req.get("tool_choice"), dict) else {}
    if tools and tc.get("type") == "any":            # a call is required: the answer starts with it
        kwargs["_force_tool"] = ""
    elif tools and tc.get("type") == "tool" and tc.get("name"):
        kwargs["_force_tool"] = tc["name"]
    return _late_system_to_user(messages), tools, kwargs


# ------------------------------------------------------------------------------------------------ output parser
@dataclass
class ToolCall:
    name: str
    arguments: dict
    id: str = field(default_factory=lambda: "call_" + uuid.uuid4().hex[:24])
    namespace: str | None = None

    def to_openai(self, arguments: str | None = None) -> dict:
        """Keep qualified names for internal routing; expose the reference API shape."""
        namespace = self.namespace
        call = {"id": self.id, "type": "function", "function": {
            "name": self.name.split("::", 1)[-1] if namespace is not None else self.name,
            "arguments": json.dumps(self.arguments, ensure_ascii=False) if arguments is None else arguments}}
        if namespace is not None:
            call["namespace"] = namespace
        return call


@dataclass
class Event:
    kind: str                     # "reasoning" | "content" | "tool_call"
    text: str = ""
    call: ToolCall | None = None
    complete: bool = True          # false when the model never closed the call's syntax
    logprobs: list | None = None   # a text event's tokens' OpenAI logprobs entries (a request that asked: Service.run)


THINK_END = "</think>"
CALL_START = "<tool_call>"
CALL_END = "</tool_call>"
FUNC_START = "<function="                       # Qwen's form: <function=NAME><parameter=P>V</parameter>...</function>
ARG_KEY, ARG_KEY_END = "<arg_key>", "</arg_key>"   # GLM's form: NAME<arg_key>K</arg_key><arg_value>V</arg_value>...
ARG_VAL, ARG_VAL_END = "<arg_value>", "</arg_value>"


def _arg_value(value: str, declared) -> object:
    """A parameter's text as the client gets it: as written when the schema says string, else JSON-decoded when it
    parses (numbers, booleans, objects, arrays), else as written."""
    if declared == "string":
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value


def _bare_name(body: str, names) -> str | None:
    """The tool's name when a Qwen call lost its `<function=` (`NAME>` and then the parameters).  Only a tool the
    request offers counts: any other text there stays malformed."""
    head, end, _ = body.partition(">")
    return head if end and head in names else None


def _named_tag(text: str, names) -> str | None:
    """The parameter when `text` opens with its name as the tag (`<path>` for `<parameter=path>`), else None.  Only a
    parameter the tool's schema declares counts."""
    if not text.startswith("<"):
        return None
    name, end, _ = text[1:].partition(">")
    return name if end and name in names else None


def call_name(body: str, tools=()) -> str:
    """The tool name of a call body (the text between <tool_call> and </tool_call>), in either form.  `tools` are the
    names the request offers (see _bare_name)."""
    body = body.strip()
    if body.startswith(FUNC_START):
        return body[len(FUNC_START):].split(">", 1)[0]
    bare = _bare_name(body, tools)
    if bare is not None:
        return bare
    return body.split("<", 1)[0].strip()


class MalformedToolCall(ValueError):
    """A call body that does not parse.  The message (what the client sees) keeps its first 80 characters; `body` is the
    whole of it, for the server's log: a thinking budget that cuts a call off mid-way is read from the end (#613)."""

    def __init__(self, body: str):
        super().__init__("malformed tool call: " + body[:80])
        self.body = body


def parse_tool_call(body: str, schema: dict | None = None) -> ToolCall:
    """A call body -> ToolCall, in GLM's form (`NAME<arg_key>K</arg_key><arg_value>V</arg_value>...`, what GLM-5.x
    writes: issue #5) or Qwen's (`<function=NAME>\\n<parameter=P>\\nVALUE\\n</parameter>...</function>`).  Values are
    JSON-decoded when the tool's schema says the parameter is not a string (or, without a schema, when they parse as
    JSON objects/arrays/numbers/booleans).  With a schema, two slips in Qwen's form are read as meant: a lost
    `<function=` (`NAME>`) and a declared parameter's name as its tag (`<P>VALUE</P>`)."""
    body = body.strip()
    props = ((schema or {}).get("parameters") or {}).get("properties") or {}
    bare = _bare_name(body, ((schema or {}).get("name"),))
    if bare is None and not body.startswith(FUNC_START):
        name = call_name(body)
        rest = body[len(body.split("<", 1)[0]):]
        if not name or not (rest == "" or rest.lstrip().startswith(ARG_KEY)):
            raise MalformedToolCall(body)
        args = {}
        while ARG_KEY in rest:
            rest = rest[rest.index(ARG_KEY) + len(ARG_KEY):]
            end = rest.find(ARG_KEY_END)
            if end < 0:
                raise MalformedToolCall(body)
            key, rest = rest[:end].strip(), rest[end + len(ARG_KEY_END):]
            v0 = rest.find(ARG_VAL)
            if v0 < 0 or rest[:v0].strip():
                raise MalformedToolCall(body)
            rest = rest[v0 + len(ARG_VAL):]
            end = rest.find(ARG_VAL_END)
            value = rest[:end] if end >= 0 else rest
            rest = rest[end + len(ARG_VAL_END):] if end >= 0 else ""
            args[key] = _arg_value(value, (props.get(key) or {}).get("type"))
        return ToolCall(name=name, arguments=args)
    if ">" not in body:
        raise MalformedToolCall(body)
    name = bare if bare is not None else body[len(FUNC_START):body.index(">")]
    rest = body[body.index(">") + 1:]
    args = {}
    while True:
        rest = rest.lstrip()
        pname = _named_tag(rest, props)
        if pname is not None:
            rest, vend = rest[len(pname) + 2:], f"</{pname}>"
        elif rest.startswith("<parameter="):
            rest = rest[len("<parameter="):]
            close = rest.find(">")
            if close < 0 or "<" in rest[:close]:     # an unclosed <parameter= tag: malformed, as the other cases
                raise MalformedToolCall(body)
            pname, rest, vend = rest[:close], rest[close + 1:], "</parameter>"
        else:
            break
        end = rest.find(vend)
        if end < 0:
            raise MalformedToolCall(body)
        value, rest = rest[:end], rest[end + len(vend):]
        if value.startswith("\n"):
            value = value[1:]
        if value.endswith("\n"):
            value = value[:-1]
        declared = (props.get(pname) or {}).get("type")
        if declared == "string":
            args[pname] = value
        else:
            try:
                args[pname] = json.loads(value)
            except ValueError:
                args[pname] = value
    if rest.rstrip() not in ("", "</function>", f"</{name}>"):
        raise MalformedToolCall(body)
    return ToolCall(name=name, arguments=args)


THINK_AGAIN = "\x00think\x00"   # InklingRewriter -> OutputParser: a reasoning block opens (never in model text)


INKLING_EFFORT = ("none", "minimal", "low", "medium", "high", "xhigh", "max")   # (its template's effort_map)


def inkling_messages(messages: list[dict]) -> list[dict]:
    """The messages as Inkling 2's template takes them: a tool call's arguments an object (it refuses a JSON string),
    no None content, a developer message a system one, reasoning as reasoning_content."""
    out = []
    for m in messages:
        m = dict(m)
        if m.get("content") is None:
            m["content"] = ""
        if m.get("role") == "developer":
            m["role"] = "system"
        if m.get("reasoning") and not m.get("reasoning_content"):
            m["reasoning_content"] = m["reasoning"]
        if m.get("tool_calls"):
            calls = []
            for tc in m["tool_calls"]:
                tc = copy.deepcopy(tc)
                fn = tc.setdefault("function", {})
                args = fn.get("arguments")
                if isinstance(args, str):
                    try:
                        fn["arguments"] = json.loads(args) if args.strip() else {}
                    except ValueError:
                        fn["arguments"] = {"_raw": args}
                elif args is None:
                    fn["arguments"] = {}
                calls.append(tc)
            m["tool_calls"] = calls
        out.append(m)
    return out


INK_THINK, INK_TEXT, INK_CALL = "<|content_thinking|>", "<|content_text|>", "<|content_invoke_tool_json|>"
INK_MODEL, INK_END, INK_EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
INK_OTHER_TEXT = ("<|content_tool_error|>", "<|content_invoke_tool_text|>")


class InklingRewriter:
    """Inkling 2's output rewritten, as it streams, into what OutputParser reads (the <arg_key> tool-call form with
    JSON values).  The model writes typed segments: <|content_thinking|> opens reasoning
    (THINK_AGAIN), <|content_text|> (and the tool-error / text-invoke kinds) opens answer text (</think> while
    reasoning is open), and a tool call is <|message_model|>NAME<|content_invoke_tool_json|>{"name": .., "args": {..}}
    <|end_message|>, which goes out whole at its end as <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>..
    </tool_call> with V JSON.  What stands between segments (the tool's name after <|message_model|>, <|end_message|>)
    is dropped.  A mark split across deltas is held until it is whole."""

    MARKS = (INK_THINK, INK_TEXT, INK_CALL, INK_MODEL, INK_END, INK_EOS) + INK_OTHER_TEXT

    def __init__(self, thinking: bool = True, tools=None):
        self.tools = {tool.get("name") for tool in tools or []}
        self.buf = ""
        self.mode = "lead"           # lead (before any segment) | think | text | name | call | between
        self.open = thinking         # the parser is in its reasoning state (it starts there when thinking)
        self.name = ""
        self.body = ""

    def feed(self, text: str) -> str:
        self.buf += text
        out = []
        while self.buf:
            hits = [(i, m) for m in self.MARKS for i in (self.buf.find(m),) if i >= 0]
            if not hits:
                keep = max((n for m in self.MARKS for n in range(1, len(m)) if self.buf.endswith(m[:n])), default=0)
                out.append(self._text(self.buf[:len(self.buf) - keep]))
                self.buf = self.buf[len(self.buf) - keep:]
                break
            i, m = min(hits)
            if i:
                out.append(self._text(self.buf[:i]))
            self.buf = self.buf[i + len(m):]
            out.append(self._mark(m))
        return "".join(out)

    def _text(self, s: str) -> str:
        if self.mode == "name":
            self.name += s
            return ""
        if self.mode == "call":
            self.body += s
            return ""
        if self.mode == "lead":      # (no segment opened: a model that answers plainly)
            self.mode = "text" if s.strip() else "lead"
            return (self._close() + s) if self.mode == "text" else ""
        return s if self.mode in ("think", "text") else ""

    def _close(self) -> str:
        if self.open:
            self.open = False
            return "</think>"
        return ""

    def _mark(self, m: str) -> str:
        if m == INK_THINK:
            self.mode = "think"
            if self.open:
                return ""
            self.open = True
            return THINK_AGAIN
        if m == INK_TEXT or m in INK_OTHER_TEXT:
            self.mode = "text"
            return self._close()
        if m == INK_MODEL:
            self.mode, self.name = "name", ""
            return ""
        if m == INK_CALL:
            self.mode, self.body = "call", ""
            return ""
        out = self._call() if self.mode == "call" else ""
        self.mode = "between"          # <|end_message|> / the end of sampling: the segment is over
        return out

    def finish(self) -> str:
        """The end of the answer: a mark's partial text held back is text; a call still open goes out as far as it is
        whole (an unfinished one as its text)."""
        rest, self.buf = self.buf, ""
        out = self._text(rest)
        if self.mode == "call":
            out += self._call()
            self.mode = "between"
        return out

    def _call(self) -> str:
        try:
            name, args = self._call_parts()
            if not isinstance(name, str) or not name.strip() or "<" in name or not isinstance(args, dict):
                raise ValueError(self.body)
            if any("<" in key or key != key.strip() for key in args):
                raise ValueError(self.body)  # these keys cannot round-trip through the GLM tags
            fields = []
            for key, value in args.items():
                encoded = json.dumps(value, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
                fields.append(ARG_KEY + key + ARG_KEY_END + ARG_VAL + encoded + ARG_VAL_END)
            return self._close() + CALL_START + name + "".join(fields) + CALL_END
        except ValueError:
            return self._close() + self.body

    def _call_parts(self):
        decoder = json.JSONDecoder(object_pairs_hook=_inkling_object)
        body = self.body.strip()
        header = self.name.strip()
        try:
            obj, end = decoder.raw_decode(body)
        except json.JSONDecodeError:
            # Repair only the envelope. The name and argument value must each decode in full.
            start = re.match(r'\{\s*"name"\s*:\s*', body)
            if not start:
                raise
            name, end = decoder.raw_decode(body, start.end())
            field = re.match(r'[\s,:]*"(args|arguments)"[\s:]*', body[end:])
            if not field:
                raise
            value, end = decoder.raw_decode(body, end + field.end())
            if not re.fullmatch(r"\s*(?:,\s*)?\}?", body[end:]):
                raise
            obj = {"name": name, field[1]: value}
        else:
            if not isinstance(obj, dict):
                raise ValueError(body)
            if not ({"name", "args", "arguments"} & obj.keys()):
                if end == len(body) and header in self.tools:
                    return header, obj
                raise ValueError(body)
            # A complete envelope may be followed by stray text, but never merge two calls.
            if any(c in body[end:] for c in '{["'):
                raise ValueError(body)
        keys = obj.keys() - {"name"}
        if keys not in ({"args"}, {"arguments"}):
            raise ValueError(body)
        key = next(iter(keys))
        value = obj[key]
        if key == "arguments" and isinstance(value, str):
            value = decoder.decode(value)
        return obj.get("name", header), value


def _inkling_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate Inkling JSON key")
    return obj


def _scan_ticks(open_ticks: int, s: str) -> int:
    """Advance CommonMark inline code span state (0 = outside, n = open run of n backticks) across a line."""
    i, n = 0, len(s)
    while i < n:
        if open_ticks == 0 and s[i] == "\\" and i + 1 < n and s[i + 1] in ("\\", "`"):
            i += 2
            continue
        if s[i] != "`":
            i += 1
            continue
        j = i + 1
        while j < n and s[j] == "`":
            j += 1
        run = j - i
        if open_ticks == 0:
            open_ticks = run
        elif open_ticks == run:
            open_ticks = 0
        i = j
    return open_ticks


def _has_tick_run(s: str, target: int, closed: bool) -> str:
    """Whether `s` contains a backtick run of exact length `target`: 'yes', 'no', or 'wait' (if a trailing
    run at the end of `s` could still grow when `closed` is False)."""
    i, n = 0, len(s)
    while i < n:
        if s[i] != "`":
            i += 1
            continue
        j = i + 1
        while j < n and s[j] == "`":
            j += 1
        run = j - i
        if j == n and not closed:
            return "wait" if run <= target else "no"
        if run == target:
            return "yes"
        i = j
    return "no"


def _tail_tick_decision(tail: str, target: int, final: bool) -> str:
    """After `</tool_call>` while holding a tentative inline-code call, decide whether `tail` closes the
    open `target`-backtick span ('quoted'), rules it out ('call'), or needs more input ('wait')."""
    nl = tail.find("\n")
    line0 = tail if nl < 0 else tail[:nl]
    stop = len(line0)
    for mark in (CALL_START, THINK_AGAIN):
        m = line0.find(mark)
        if m >= 0:
            stop = min(stop, m)
    hit = _has_tick_run(line0[:stop], target, final or nl >= 0 or stop < len(line0))
    if hit == "yes":
        return "quoted"
    if hit == "wait":
        return "wait"
    if stop < len(line0):
        return "call"
    if nl < 0:
        return "call" if final else "wait"
    # After the first newline: only allow optional spaces/tabs before a closing backtick run (e.g.
    # "`\n<tool_call>...</tool_call>\n`"). A blank line, prose, or a new inline span (`foo`) rules it out.
    after = tail[nl + 1:]
    k = 0
    while k < len(after) and after[k] in (" ", "\t"):
        k += 1
    if k == len(after):
        return "call" if final else "wait"
    if after[k] != "`":
        return "call"
    # Allow runs of backticks separated only by spaces/tabs (e.g. "\n` ``" for target == 2) until a match.
    p = k
    while p < len(after):
        if after[p] in (" ", "\t"):
            p += 1
            continue
        if after[p] != "`":
            return "call"
        q = p + 1
        while q < len(after) and after[q] == "`":
            q += 1
        run = q - p
        if q == len(after) and not final:
            return "wait"
        if run == target:
            return "quoted" if q == len(after) or not (after[q].isalnum() or after[q] == "_") else "call"
        p = q
    return "call" if final else "wait"


class OutputParser:
    """Incremental parser of the model's text. Feed deltas; get events. A tag split across deltas is held back
    until it is complete, so clients never see `<tool_` or `</thi`."""

    def __init__(self, thinking: bool = True, tools: list[dict] | None = None, stream_tools: bool = False,
                 strict_tools: bool = False, single_tool: bool = False, inkling: bool = False):
        self.state = "reasoning" if thinking else "content"
        self.rewriter = InklingRewriter(thinking, tools) if inkling else None
        self.buf = ""
        self._call_resume = 0        # where the CALL_END search in call state resumes (see _feed)
        self.lead = False
        self.schemas = {} if inkling else {t.get("name"): t for t in tools or []}
        # stream_tools: a tool call is also reported while it is being written - "tool_start" (its name and id) as
        # soon as the name is known, then "tool_args" pieces of its JSON arguments (string parameters character by
        # character; other types whole, once complete) - before the final "tool_call".  Without it, a client sees
        # nothing until the call is complete, which for a large file write can be many minutes.
        self.stream_tools = stream_tools
        self.strict_tools, self.single_tool, self.finished = strict_tools, single_tool, False
        # the answer text that has gone out, followed to tell a call from a quoted one: the open code
        # fence (its opening delimiter run, e.g. "```" or "~~~"), the current line, and the open inline
        # backtick run length (0 = outside inline code)
        self.fence, self.line, self.ticks = "", "", 0
        # tentative hold when <tool_call> appears with an open inline backtick run (no fence): resolved as
        # quoted inline code if a matching closing backtick run follows, else as a real tool call
        self._maybe_prefix, self._maybe_ticks, self._maybe_end, self._maybe_in_args = "", 0, -1, False
        self.malformed: list[str] = []   # the bodies of calls that did not parse, for the server's log
        self._reset_scan()

    def _track(self, text: str) -> str:
        """Follow answer text that goes out (see fence above).  Returns the text."""
        parts = text.split("\n")
        for k, part in enumerate(parts):
            if k < len(parts) - 1:
                line, self.line = self.line + part, ""
                s = line.lstrip()
                if self.fence:
                    if s.startswith(self.fence) and not s.lstrip(self.fence[0]).strip():
                        self.fence = ""
                elif s[:3] in ("```", "~~~"):
                    ch = s[0]
                    run = len(s) - len(s.lstrip(ch))
                    if ch == "~" or "`" not in s[run:]:
                        self.fence, self.ticks = ch * run, 0
                    else:
                        self.ticks = _scan_ticks(self.ticks, line)
                elif not s:
                    self.ticks = 0
                else:
                    self.ticks = _scan_ticks(self.ticks, line)
            else:
                self.line += part
        return text

    def _open_ticks(self) -> int:
        """Open inline backtick run length after the current line (0 if outside inline code or in a fence)."""
        return 0 if self.fence else _scan_ticks(self.ticks, self.line)

    def _in_code(self) -> bool:
        """The answer so far leaves the next character inside a code fence or inline code."""
        return bool(self.fence) or self._open_ticks() > 0

    def in_code_after(self, text: str) -> bool:
        """Would `text` - the text held back from the stop-marker scan, which has not been fed yet - leave the next
        character inside code?  The scan runs before feed(), so _in_code() alone is the state before this piece.  Tracks
        it on a copy of the state and restores (the answer's own tracking sees the text only in feed)."""
        if self.state == "maybe_call" and self._maybe_end >= 0:
            return False
        snap = (self.fence, self.line, self.ticks)
        try:
            self._track(text)
            return self._in_code()
        finally:
            self.fence, self.line, self.ticks = snap

    @property
    def call_opened(self) -> bool:
        """A tool call is being read (its body): inside one, even quoted markers are the call's text."""
        return self.state == "call" or (self.state == "maybe_call" and self._maybe_end < 0)

    def _reset_scan(self):
        self.sp = 0                  # how much of self.buf (the call body) the scanner has consumed
        self.ss = "name"             # name -> between -> str|raw -> ... -> done
        self.scall = None            # the ToolCall being streamed (its id is reused by the final event)
        self.sfirst = True
        self.sval_started = False
        self.sdeclared = {}
        self.glm = False             # the call is in GLM's form (NAME<arg_key>..), not Qwen's (<function=NAME>..)
        self.vend = "</parameter>"   # what ends the value being streamed

    def _start_call(self, name: str, out: list, args) -> None:
        self.scall = ToolCall(name=name, arguments={})
        if self.rewriter is not None and "::" in name:
            self.scall.namespace = name.split("::", 1)[0]
        props = ((self.schemas.get(name) or {}).get("parameters") or {}).get("properties") or {}
        self.sdeclared = {k: (v or {}).get("type") for k, v in props.items()}
        out.append(Event("tool_start", call=self.scall))
        args("{")

    def _scan(self) -> list[Event]:
        """Advance the streaming view of the call body in self.buf (see stream_tools)."""
        out = []

        def args(s):
            if s:
                out.append(Event("tool_args", s, call=self.scall))
        while True:
            rest = self.buf[self.sp:]
            if self.ss == "name":
                lead = rest.lstrip()
                if not lead or FUNC_START.startswith(lead):
                    return out          # which form it is: not known yet
                if lead.startswith(FUNC_START):
                    a = rest.find(FUNC_START)
                    b = rest.find(">", a + len(FUNC_START))
                    if b < 0:
                        return out
                    self._start_call(rest[a + len(FUNC_START):b], out, args)
                    self.sp += b + 1
                    self.ss = "between"
                elif (bare := _bare_name(lead, self.schemas)) is not None:      # (its `<function=` is missing)
                    self._start_call(bare, out, args)
                    self.sp += len(rest) - len(lead) + len(bare) + 1
                    self.ss = "between"
                else:
                    # GLM: the name runs to the first tag (or the line's end); until one has arrived it may go on
                    b = min((i for i in (rest.find("<"), rest.find("\n", len(rest) - len(lead))) if i >= 0),
                            default=-1)
                    if b < 0 or not rest[:b].strip():
                        return out      # (no name before a tag: malformed - the whole call's parse says so)
                    self._start_call(rest[:b].strip(), out, args)
                    self.sp += b
                    self.glm, self.vend, self.ss = True, ARG_VAL_END, "between"
            elif self.ss == "between" and self.glm:
                stripped = rest.lstrip()
                if not stripped.startswith(ARG_KEY):
                    return out          # the next pair still arriving (or the call's end: the caller closes it)
                k1 = stripped.find(ARG_KEY_END)
                if k1 < 0:
                    return out
                after = stripped[k1 + len(ARG_KEY_END):]
                v0 = len(after) - len(after.lstrip())
                if not after[v0:].startswith(ARG_VAL):
                    return out
                pname = stripped[len(ARG_KEY):k1].strip()
                args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                self.sfirst = False
                self.sp += (len(rest) - len(stripped)) + k1 + len(ARG_KEY_END) + v0 + len(ARG_VAL)
                if self.sdeclared.get(pname) == "string":
                    args('"')
                    self.ss, self.sval_started = "str", True     # (the values are written as they are)
                elif self.rewriter is not None:   # the rewriter's: a string value arrives JSON-quoted, piece by piece
                    self.ss, self.sval_started = "jstr", False
                else:
                    self.ss = "raw"
            elif self.ss == "between":
                stripped = rest.lstrip()
                self.sp += len(rest) - len(stripped)
                named = _named_tag(stripped, self.sdeclared)
                if named is not None or stripped.startswith("<parameter="):
                    b = stripped.find(">")
                    if b < 0:
                        return out
                    pname = stripped[11:b] if named is None else named
                    self.vend = "</parameter>" if named is None else f"</{named}>"
                    # A recovered tag is tentative until paired. Don't send an irreversible
                    # argument delta containing the next parameter or the function close.
                    if named is not None and stripped.find(self.vend, b + 1) < 0:
                        return out
                    args(("" if self.sfirst else ",") + json.dumps(pname) + ":")
                    self.sfirst = False
                    self.sp += b + 1
                    if self.sdeclared.get(pname) == "string":
                        args('"')
                        self.ss, self.sval_started = "str", False
                    else:
                        self.ss = "raw"
                elif (end := next((t for t in ("</function>", f"</{self.scall.name}>")
                                   if stripped.startswith(t)), None)) is not None:
                    args("}")
                    self.sp += len(end)
                    self.ss = "done"
                else:
                    return out          # a tag still arriving (or trailing text): wait
            elif self.ss == "str":
                if not self.sval_started:
                    if not rest:
                        return out
                    if rest[0] == "\n":          # the value's leading newline is not part of it
                        self.sp += 1
                        rest = rest[1:]
                    self.sval_started = True
                end = rest.find(self.vend)
                if end >= 0:
                    value = rest[:end]
                    if value.endswith("\n") and not self.glm:
                        value = value[:-1]
                    args(json.dumps(value)[1:-1] + '"')
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                safe = len(rest) - self._hold(rest, (self.vend,))
                if safe > 0 and rest[safe - 1] == "\n" and not self.glm:   # may be the newline before </parameter>
                    safe -= 1
                if safe > 0:
                    args(json.dumps(rest[:safe])[1:-1])
                    self.sp += safe
                return out
            elif self.ss == "jstr":
                # DsmlRewriter's value: JSON string content between quotes as it is written (its closing quote comes
                # with the end tag), or a string="false" value whole.  A value that is not complete yet is a string's:
                # its pieces go out as they are; one that arrives complete takes the raw path.
                end = rest.find(self.vend)
                if end >= 0 and self.sval_started:
                    args(rest[:end])                 # (its last piece and the closing quote)
                    self.sp += end + len(self.vend)
                    self.ss = "between"
                    continue
                if end >= 0:
                    self.ss = "raw"
                    continue
                if not rest or (not self.sval_started and rest[0] != '"'):
                    return out                       # (a string="false" value: complete at its end tag)
                args(rest)
                self.sp += len(rest)
                self.sval_started = True
                return out
            elif self.ss == "raw":
                end = rest.find(self.vend)
                if end < 0:
                    return out
                value = rest[:end]
                if not self.glm:
                    if value.startswith("\n"):
                        value = value[1:]
                    if value.endswith("\n"):
                        value = value[:-1]
                try:
                    v = json.loads(value)
                except ValueError:
                    v = value
                args(json.dumps(v, ensure_ascii=False))
                self.sp += end + len(self.vend)
                self.ss = "between"
            else:
                return out

    def _close_scan(self) -> list[Event]:
        """A streamed call that ended without a clean </function>: close its JSON so clients can still parse it."""
        out = []
        if self.scall is None or self.ss == "done":
            return out
        tail = ""
        if self.ss == "str" or (self.ss == "jstr" and self.sval_started):
            tail += '"'
        elif self.ss in ("raw", "jstr"):
            tail += json.dumps(self.buf[self.sp:].strip("\n"))
        tail += "}"
        out.append(Event("tool_args", tail, call=self.scall))
        self.ss = "done"
        return out

    def _hold(self, text: str, tags: tuple[str, ...]) -> int:
        """Length of the longest suffix of `text` that is a proper prefix of one of `tags`."""
        best = 0
        for tag in tags:
            for n in range(1, len(tag)):
                if text.endswith(tag[:n]):
                    best = max(best, n)
        return best

    def feed(self, delta: str) -> list[Event]:
        if self.finished:
            return []
        if self.rewriter is not None:
            delta = self.rewriter.feed(delta)
        return self._feed(delta)

    def _emit_call_prefix(self, prefix: str, out: list[Event]) -> None:
        if self.rewriter is not None:
            p = prefix[:-2] if prefix.endswith("\n\n") else prefix
            if p:
                out.append(Event("content", self._track(p)))
        elif prefix and prefix.strip():
            out.append(Event("content", self._track(prefix.rstrip("\n"))))
        # entering a real call ends any preceding line/inline-tick state (newlines stripped above must not
        # leave a stale self.line ending in ` for a following consecutive call)
        self.line, self.ticks = "", 0

    def _feed(self, delta: str, *, final: bool = False) -> list[Event]:
        if self.finished:
            return []
        self.buf += delta
        out: list[Event] = []
        while True:
            if self.state in ("reasoning", "call") and THINK_AGAIN in self.buf:
                self.buf = self.buf.replace(THINK_AGAIN, "")    # (already reasoning; in a call: not an opening)
            if self.state == "reasoning":
                i = self.buf.find(THINK_END)
                if i < 0:
                    keep = self._hold(self.buf, (THINK_END,))
                    if len(self.buf) > keep:
                        out.append(Event("reasoning", self.buf[:len(self.buf) - keep]))
                        self.buf = self.buf[len(self.buf) - keep:]
                    return out
                if i:
                    out.append(Event("reasoning", self.buf[:i]))
                self.buf = self.buf[i + len(THINK_END):]
                self.state, self.lead = "content", True
                self.fence, self.line, self.ticks = "", "", 0
            elif self.state == "content":
                if self.lead and self.rewriter is None:              # Qwen's newline policy
                    stripped = self.buf.lstrip("\n")
                    if not stripped:
                        self.buf = ""
                        return out
                    self.buf, self.lead = stripped, False
                m = self.buf.find(THINK_AGAIN)
                if m >= 0 and CALL_START not in self.buf[:m]:
                    # thinking again after an answer part (Inkling's, rewritten): reasoning until the next </think>
                    text = self.buf[:m].rstrip("\n")
                    if text:
                        out.append(Event("content", self._track(text)))
                    self.buf, self.state = self.buf[m + len(THINK_AGAIN):], "reasoning"
                    continue
                i = self.buf.find(CALL_START)
                if i < 0:
                    # Hold a partial tag AND the newlines before it: if a tool call follows, they are dropped,
                    # so emitting them early would make streamed and whole outputs differ.
                    j = len(self.buf) - self._hold(self.buf, (CALL_START,))
                    while j > 0 and self.buf[j - 1] == "\n":
                        j -= 1
                    if j > 0:
                        out.append(Event("content", self._track(self.buf[:j])))
                        self.buf = self.buf[j:]
                    return out
                # a <tool_call> inside a code fence or inline code of the answer is a quoted example -
                # text, never a call (an example `rm -rf` must not run).  The text before it decides, so streamed and
                # whole outputs agree; one at the top level, mid-sentence too, is a call as before.
                snap = (self.fence, self.line, self.ticks)
                self._track(self.buf[:i])
                in_fence, open_ticks = bool(self.fence), self._open_ticks()
                self.fence, self.line, self.ticks = snap
                if in_fence:
                    out.append(Event("content", self._track(self.buf[:i + len(CALL_START)])))
                    self.buf = self.buf[i + len(CALL_START):]
                    continue
                if open_ticks:
                    # An unclosed inline backtick run precedes <tool_call>: in CommonMark it is only an inline
                    # code span if a matching closing backtick run follows, otherwise it is a stray literal `
                    # in prose (issue #215). Hold until the closing run is seen or ruled out.
                    self._maybe_prefix = self.buf[:i]
                    self._maybe_ticks = open_ticks
                    self._maybe_end = -1
                    self._maybe_in_args = False
                    self.buf = self.buf[i + len(CALL_START):]
                    self.state = "maybe_call"
                    self._call_resume = 0
                    continue
                self._emit_call_prefix(self.buf[:i], out)
                self.buf = self.buf[i + len(CALL_START):]
                self.state = "call"
                self._call_resume = 0
            elif self.state == "maybe_call":
                if self._maybe_end < 0:
                    i = self.buf.find(CALL_END, self._call_resume)
                    if i >= 0:
                        self._maybe_end = i
                    else:
                        self._call_resume = max(0, len(self.buf) - len(CALL_END) + 1)
                decision = "wait"
                if not self._maybe_in_args:
                    # Before any argument tag (<arg_key> / <parameter=>) or </tool_call>, a closing backtick
                    # run means this was a quoted bare tag (e.g. `<tool_call>`) even if a real call follows.
                    stops = [p for p in (self.buf.find(ARG_KEY), self.buf.find("<parameter="), self._maybe_end)
                             if p >= 0]
                    head = self.buf[:min(stops)] if stops else self.buf
                    if _has_tick_run(head, self._maybe_ticks, final or bool(stops)) == "yes":
                        decision = "quoted"
                    elif stops:
                        self._maybe_in_args = True
                if decision == "wait":
                    if self._maybe_end < 0:
                        if final:
                            decision = "quoted" if _has_tick_run(self.buf, self._maybe_ticks, True) == "yes" else "call"
                    else:
                        tail = self.buf[self._maybe_end + len(CALL_END):]
                        decision = _tail_tick_decision(tail, self._maybe_ticks, final)
                if decision == "wait":
                    return out
                prefix = self._maybe_prefix
                self._maybe_prefix, self._maybe_ticks, self._maybe_end, self._maybe_in_args = "", 0, -1, False
                if decision == "quoted":
                    out.append(Event("content", self._track(prefix + CALL_START)))
                    self.state = "content"
                    continue
                self._emit_call_prefix(prefix, out)
                self.state = "call"
                self._call_resume = 0
                continue
            else:
                # the body accumulates in buf until the call closes, so searching from 0 every
                # delta is O(body) per token.  In call state buf only grows, and a failed search over
                # L chars rules out every start position up to L - len(CALL_END): resume there.
                i = self.buf.find(CALL_END, self._call_resume)
                if i < 0:
                    self._call_resume = max(0, len(self.buf) - len(CALL_END) + 1)
                complete = True
                if self.stream_tools:
                    if i >= 0:
                        whole, self.buf = self.buf, self.buf[:i]     # scan only the body
                        out += self._scan()
                        if self.strict_tools and self.scall is not None:
                            if self.glm:
                                complete = self.ss == "between" and not self.buf[self.sp:].strip()
                            else:
                                complete = self.ss == "done" and not self.buf[self.sp:].strip()
                        if complete or not self.strict_tools:
                            out += self._close_scan()
                        self.buf = whole
                    else:
                        out += self._scan()
                if i < 0:
                    return out
                body = self.buf[:i]
                self.buf = self.buf[i + len(CALL_END):]
                try:
                    call = parse_tool_call(body, self.schemas.get(call_name(body, self.schemas)))
                except MalformedToolCall as e:
                    # a call that does not parse never fails the whole answer (#613: 24K tokens lost to one): one
                    # already announced goes out as written so far, marked incomplete (as one the output ended
                    # inside); one that never got that far is the answer's text, as the model wrote it.  `malformed`
                    # keeps the body for the server's log
                    self.malformed.append(e.body)
                    if self.scall is not None:
                        rest, self.buf = self.buf, body          # (_close_scan reads the body's unscanned rest)
                        out += self._close_scan()
                        self.buf = rest
                        out.append(Event("tool_call", call=self.scall, complete=False))
                    else:
                        out.append(Event("content", self._track(CALL_START + body + CALL_END)))
                    self._reset_scan()
                    self.state, self.lead = "content", True
                    continue
                if self.rewriter is not None and "::" in call.name:
                    call.namespace = call.name.split("::", 1)[0]
                if self.scall is not None:
                    call.id = self.scall.id
                out.append(Event("tool_call", call=call, complete=complete))
                self._reset_scan()
                self.state, self.lead = "content", True
                if self.single_tool and complete:
                    self.buf, self.finished = "", True
                    return out

    def finish(self) -> list[Event]:
        """End of generation: flush whatever is held (an unterminated tool call is returned as content)."""
        if self.finished:
            return []
        out = self._feed(self.rewriter.finish()) if self.rewriter is not None else []
        if self.finished:
            return out
        if self.state == "maybe_call":
            out += self._feed("", final=True)
            if self.finished:
                return out
        if self.state == "call" and self.stream_tools and self.scall is not None:
            out += self._scan()                 # the output ended inside a call that was already announced
            if not self.strict_tools:
                out += self._close_scan()
            out.append(Event("tool_call", call=self.scall, complete=not self.strict_tools))
            self.buf = ""
            self._reset_scan()
            return out
        if self.buf:
            if self.strict_tools and self.state == "call":
                out.append(Event("tool_incomplete", complete=False))
                self.buf = ""
                return out
            kind = {"reasoning": "reasoning", "content": "content"}.get(self.state, "content")
            text = self.buf if self.state != "call" else CALL_START + self.buf
            out.append(Event(kind, text))
            self.buf = ""
        return out
