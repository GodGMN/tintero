"""Text-only Muse Glimmer 1.5 support for the resident Tintero engine."""
from __future__ import annotations

import os
import threading

from serve.frontend import ChatTemplate, Event, OutputParser


class GlimmerTemplate(ChatTemplate):
    def __init__(self, metadata, tokenizer, effort="low"):
        super().__init__(source=metadata["tokenizer.chat_template"])
        self.bos = tokenizer.tokens[metadata["tokenizer.ggml.bos_token_id"]]
        self.effort = effort

    def render(self, messages, tools=None, add_generation_prompt=True, **kwargs):
        if tools:
            raise ValueError("Glimmer currently supports text chat without tools")
        effort = kwargs.get("effort_name") or kwargs.get("reasoning_effort") or self.effort
        if kwargs.get("enable_thinking") is False:
            raise ValueError("Glimmer requires reasoning. Use reasoning_effort=low for short answers.")
        effort = {"max": "xhigh", "auto": None}.get(effort, effort)
        return self.template.render(messages=messages, bos_token=self.bos, reasoning_effort=effort,
                                    add_generation_prompt=add_generation_prompt)

    @staticmethod
    def output_parser():
        return GlimmerParser()


class GlimmerParser(OutputParser):
    """Emit text only after a complete user header. A turn can contain several private messages."""

    def __init__(self):
        super().__init__()
        self.header = True

    def feed(self, delta):
        self.buf += delta
        events = []
        while self.buf:
            if self.header:
                header, sep, body = self.buf.partition("<|message|>")
                if not sep:
                    break
                self.buf = body
                self.state = "content" if header.strip() in ("to=user", "<|start|>assistant to=user") else "reasoning"
                self.header = False
            endings = ("<|eom|>", "<|eot|>", "<|end_of_text|>")
            at = min((self.buf.index(tag) for tag in endings if tag in self.buf), default=-1)
            end = at if at >= 0 else len(self.buf) - self._hold(self.buf, endings)
            if self.state == "content" and end:
                events.append(Event("content", self.buf[:end]))
            self.buf = self.buf[end:]
            if at < 0:
                break
            self.buf = self.buf.split("|>", 1)[1]
            self.header = True
            self.state = "reasoning"
        return events

    def finish(self):
        self.buf = ""
        return []


def run_server(args, tokenizer, template):
    from serve.server import Service, StrataEngine, serve

    class TextService(Service):
        def check_request(self, req):
            super().check_request(req)
            if req.get("temperature") not in (0, None) or req.get("thinking_budget"):
                raise ValueError("Glimmer currently supports greedy decoding without a thinking budget")
            if StrataEngine.penalty_keys(req):
                raise ValueError("Glimmer does not support repetition penalties")

    command = [args.model, str(args.context)]
    if args.draft:
        command.extend([args.draft, str(args.width)])
    env = os.environ.copy()
    if args.parallel is not None:
        env["TINTERO_GLIMMER_PARALLEL"] = str(args.parallel)
    engine = StrataEngine(args.exe, command, env=env)
    try:
        if args.parallel is not None and (engine.multi or 1) != args.parallel:
            raise RuntimeError("Glimmer did not enable the requested number of slots. Rebuild tintero-glimmer.")
        service = TextService(engine, tokenizer, template, "glimmer", sampling_defaults={"temperature": 0})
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
