"""Mistral v15 conversations shared by the DMix and IQ2_XXS GGUFs."""
import json

from serve.frontend import Event, OutputParser, ToolCall


def validate_projector(projector):
    expected = {"clip.projector_type": "pixtral", "clip.vision.projection_dim": 3072,
                "clip.vision.patch_size": 14, "clip.vision.spatial_merge_size": 2,
                "clip.vision.block_count": 30, "clip.vision.embedding_length": 2048}
    for key, value in expected.items():
        if projector.metadata.get(key) != value:
            raise ValueError(f"NemoChonk needs a Pixtral projector with {key}={value}")
    if not any(t.name == "v.token_embd.img_break" and t.shape == [3072] for t in projector.tensors):
        raise ValueError("NemoChonk projector lacks the Pixtral row break embedding")


def expand_images(ids, media):
    counts = [n for kind, n in media if kind == "image"]
    out, index = [], 0
    for i, token in enumerate(ids):
        if token == 10:
            if ids[i+1:i+2] != [13] or index >= len(counts):
                raise ValueError("NemoChonk image markers do not match the pictures")
            out.extend([10] * counts[index])
            index += 1
        else:
            out.append(token)
    if index != len(counts) or index != len(media):
        raise ValueError("NemoChonk image count does not match the prompt")
    return out


def render(messages, tools, effort):
    if effort not in ("low", "high", "max"):
        raise ValueError("NemoChonk reasoning effort must be low, high or max")

    def text(message):
        body = message.get("content") or ""
        if isinstance(body, str):
            return body
        pieces = []
        for part in body:
            if part["type"] == "text":
                pieces.append(part["text"])
            elif part["type"] == "image" and message["role"] == "user":
                pieces.append("[IMG][IMG_END]")
            elif part["type"] == "thinking":
                pieces.extend(("[THINK]", part["thinking"], "[/THINK]"))
            else:
                raise ValueError("NemoChonk accepts still images in user messages only")
        return "".join(pieces)

    parts = ["<s>"]
    if messages and messages[0]["role"] == "system":
        parts.extend(("[SYSTEM_PROMPT]", text(messages[0]), "[/SYSTEM_PROMPT]"))
        messages = messages[1:]
    if tools:
        functions = [t if "function" in t else {"type": "function", "function": t} for t in tools]
        parts.extend(("[AVAILABLE_TOOLS]", json.dumps(functions, ensure_ascii=False), "[/AVAILABLE_TOOLS]"))
    parts.extend(("[MODEL_SETTINGS]", json.dumps({"reasoning_effort": effort}), "[/MODEL_SETTINGS]"))
    for message in messages:
        role = message["role"]
        if role == "user":
            parts.extend(("[INST]", text(message), "[/INST]"))
        elif role == "assistant":
            parts.append(text(message))
            for call in message.get("tool_calls") or []:
                fn = call["function"]
                args = fn.get("arguments") or "{}"
                parts.extend(("[TOOL_CALLS]", fn["name"], "[ARGS]",
                              args if isinstance(args, str) else json.dumps(args, ensure_ascii=False)))
            parts.append("</s>")
        elif role == "tool":
            parts.extend(("[TOOL_RESULTS]", text(message), "[/TOOL_RESULTS]"))
        else:
            raise ValueError(f"unexpected NemoChonk role {role!r}")
    return "".join(parts)


class NemoParser(OutputParser):
    """Calls end at the closing JSON brace. Markers in strings are data."""

    def __init__(self, **kwargs):
        super().__init__(thinking=False, **kwargs)
        self.depth = 0
        self.quoted = self.escape = False

    def _argument(self, out):
        if self.scall is None:
            name, marker, _ = self.buf.partition("[ARGS]")
            if not marker:
                return False
            self.scall = ToolCall(name=name.strip(), arguments={})
            self.sp = len(name) + len(marker)
            if self.stream_tools:
                out.append(Event("tool_start", call=self.scall))
        start = self.sp
        while self.sp < len(self.buf):
            char = self.buf[self.sp]
            self.sp += 1
            if self.escape:
                self.escape = False
            elif self.quoted and char == "\\":
                self.escape = True
            elif char == '"':
                self.quoted = not self.quoted
            elif not self.quoted:
                if char == "{":
                    self.depth += 1
                elif char == "}":
                    self.depth -= 1
                    if self.depth == 0:
                        break
        if self.stream_tools and self.sp > start:
            out.append(Event("tool_args", self.buf[start:self.sp], call=self.scall))
        if self.depth or not self.buf[:self.sp].endswith("}"):
            return False
        raw = self.buf[:self.sp]
        try:
            self.scall.arguments = json.loads(raw.partition("[ARGS]")[2])
            if not self.scall.name or not isinstance(self.scall.arguments, dict):
                raise ValueError()
        except ValueError:
            self.malformed.append(raw)
            out.append(Event("tool_incomplete", complete=False))
        else:
            out.append(Event("tool_call", call=self.scall))
            self.finished = self.single_tool
        self.buf = self.buf[self.sp:]
        self.state = "content"
        self._reset_scan()
        return True

    def feed(self, delta):
        if self.finished:
            return []
        self.buf += delta
        out = []
        while self.buf and not self.finished:
            if self.call_opened:
                if not self._argument(out):
                    break
                continue
            tags = ("[/THINK]",) if self.state == "reasoning" else ("[THINK]", "[TOOL_CALLS]")
            at, marker = min(((self.buf.index(tag), tag) for tag in tags if tag in self.buf),
                             default=(len(self.buf) - self._hold(self.buf, tags), ""))
            if at:
                text = self.buf[:at]
                out.append(Event(self.state, self._track(text) if self.state == "content" else text))
            self.buf = self.buf[at + len(marker):]
            if not marker:
                break
            if self.state == "content" and self._in_code():
                out.append(Event("content", self._track(marker)))
            else:
                self.state = {"[THINK]": "reasoning", "[/THINK]": "content", "[TOOL_CALLS]": "call"}[marker]
        return out

    def finish(self):
        if self.finished:
            return []
        self.finished = True
        if self.call_opened:
            self.malformed.append(self.buf)
            return [Event("tool_incomplete", complete=False)]
        return [Event(self.state, self.buf)] if self.buf else []
