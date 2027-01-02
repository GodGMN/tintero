"""serve/server.py - Tintero's HTTP server: OpenAI and Anthropic APIs over a resident native engine.

    python -m serve.server --engine tintero --config tintero.json   (Inkling-2-Mini or Qwen4)
    python -m serve.server --engine mock                            (a scripted engine, for clients and tests)

OpenAI Chat Completions and Responses, Anthropic Messages, model discovery, tokenization,
health and metrics. Optional MCP tools and an external vision encoder use the server config.

Requests whose prompt plus max tokens exceed the engine's context are rejected with 400, never truncated.
An unset (or 0, or -1) max tokens means "unlimited": whatever the prompt leaves of the context.

The engine boundary is `Engine.generate(prompt_ids, max_new, sampling, cancel) -> iterator of token ids`.
`StrataEngine` keeps one `tintero --serve` process resident (the weights load once) and talks to it over
stdin/stdout; `MockEngine` is a scripted stand-in that makes every API path testable without a GPU.
"""
from __future__ import annotations

import argparse
import array
import collections
import collections.abc
import contextlib
import copy
import dataclasses
import glob
import base64
import bisect
import hashlib
import hmac
import codecs
import itertools
import ipaddress
import json
import math
import os
import queue
import select
import shutil
import signal
import socket
import re
import subprocess
import struct
import sys
import tempfile
import threading
import time
import traceback
import urllib.request
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator, Protocol
from urllib.parse import parse_qs, urlsplit

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "serve" / "web"
WEB_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8",
             ".js": "text/javascript; charset=utf-8", ".png": "image/png"}
WEB_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")   # a file of serve/web: no folders, drives (C:x) or dotfiles
WEB_CSP = ("default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data: blob:; "
           "connect-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; form-action 'none'")
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT))   # run as a script (run-<model>.bat) as well as a module
from serve import attach, loop_guard, mongrelkv as mongrelkv_api  # noqa: E402
from serve.frontend import (CALL_END, CALL_START, ChatTemplate, Event, OutputParser,  # noqa: E402
                            INK_CALL, INK_END, INK_MODEL, INK_TEXT, INK_THINK,
                            InklingRewriter, anthropic_to_messages, config_effort,
                            effort_kwargs,
                            effort_level, effort_name, literal_tags, mark_literals, media_of, openai_to_messages,
                            unmark_literals, LiteralMemo)
from serve.prefix_scope import (DOMAIN, SCOPE, BatchGrant, WorkerEnvironment,  # noqa: E402
                                configure_prefix_scope, single_key, vision_config)
from serve.live_lora import Adapter, LiveLora  # noqa: E402
from serve.mcp import McpCancelled, hub_from_config  # noqa: E402
from serve.responses import (ResponseStore, input_items, input_page, normalize_request,  # noqa: E402
                             new_response, response_collect, response_events)
from serve.response_schema import extract_chat_json_schema, with_system_note  # noqa: E402
from serve.response_config import ENV_KEYS as RESPONSE_ENV_KEYS, limits_from_env  # noqa: E402
from serve.response_jobs import BackgroundJobs, JobError  # noqa: E402
from serve.response_store import StoreBusy  # noqa: E402
from serve.update import Updater  # noqa: E402
from serve.vision_cache import ProjectionCache, file_stamp, image_key, projection_identity  # noqa: E402
import maya_names  # noqa: E402  (tools/) the settings' names users see (TINTERO_*) and the ones the code reads

try:                        # Tintero's release (the web app's About; the engine's INFO carries none)
    MAYA_VERSION = (ROOT / "VERSION").read_text(encoding="utf-8").strip() or None
except OSError:
    MAYA_VERSION = None
MAC_FREE_SETTLE_BYTES = 1 << 30    # macOS: the old engine's memory is back once free memory rises by less than this ...
MAC_FREE_POLL_S = 0.5              # ... between two reads this far apart
DEFAULT_PORT = 8085
from serve.doctor import SAFE_RUNTIME_ENV_KEYS, safe_runtime_env  # noqa: E402


def mac_free_bytes() -> int | None:
    """What macOS could give a process now (vm_stat: free, inactive, purgeable and speculative pages), as maya-metal's
    free_memory() counts it; None when vm_stat can't say."""
    try:
        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    size = re.search(r"page size of (\d+) bytes", out)
    counts = [re.search(rf"^Pages {k}:\s+(\d+)", out, re.M) for k in ("free", "inactive", "purgeable", "speculative")]
    if not size or not all(counts):
        return None
    return sum(int(c.group(1)) for c in counts) * int(size.group(1))


def wait_gpu_release(pid: int, timeout: float = 60.0):
    """An engine that has ended still holds its GPU memory for a few seconds - the driver frees tens of GB of VRAM and
    its pinned RAM tier after the process is gone - and an engine started at once finds the cards full (the split
    search measures them before anything loads: the context reload's new engine got 0.09 GB and failed).  Waits until
    no GPU lists the process any more (NVML), or a few seconds where NVML can't say (AMD).  On a Mac no GPU lists it,
    but its unified memory comes back over seconds too, and maya-metal sizes its expert pool from what is free when it
    starts (a restart after a crash came back with a smaller pool, partly streaming from the SSD and MTP off): waits
    until free memory stops rising."""
    if sys.platform == "darwin":
        t0, prev = time.time(), mac_free_bytes()
        while prev is not None and time.time() - t0 < timeout:
            time.sleep(MAC_FREE_POLL_S)
            cur = mac_free_bytes()
            if cur is None or cur - prev < MAC_FREE_SETTLE_BYTES:
                break
            prev = cur
        return
    try:
        from serve.telemetry import gpu_pids
    except ImportError:
        gpu_pids = None
    t0 = time.time()
    while time.time() - t0 < timeout:
        pids = gpu_pids() if gpu_pids else None
        if pids is None:
            time.sleep(max(0.0, 5.0 - (time.time() - t0)))
            return
        if pid not in pids:
            if time.time() - t0 > 1:
                print(f"[tintero] the GPUs freed the engine's memory in {time.time() - t0:.0f} s", flush=True)
            return
        time.sleep(0.5)
    print(f"[tintero] the GPUs still list the old engine after {timeout:.0f} s; starting anyway", flush=True)


CONTEXT_MIN, CONTEXT_FALLBACK_MAX = 4096, 262144
IM_END = "<|im_end|>"
IMAGE_PAD = "<|image_pad|>"
VISION_START = "<|vision_start|>"
CTX_SLACK = 8
TEXT_FILE_MIN, TEXT_FILE_MAX = 512 * 1024, 16 * 1024 * 1024


def text_file_limit(context: int) -> int:
    """The largest text file the chat page attaches (#635): the context holds at most this many bytes of text (about 4
    bytes a token), at least the 512 KB the page always took and at most 16 MB.  The page sends the file as text, so
    the real limit is the model's context; the page says so when a file is over it."""
    return max(TEXT_FILE_MIN, min(TEXT_FILE_MAX, int(context or 0) * 4))
# The live tok/s is a rate over a window, not a mean since the first token: a mean reads ~1/elapsed at the first
# token (the Monitor showed five-digit numbers) and then undershoots for the first second of every answer.  5 s: drafted
# tokens come in bursts of 1-4 a step, and over 2 s the rate swung +-25% around the engine's steady one
RATE_WINDOW_S = 5.0
RATE_MIN_SPAN_S = 0.25      # younger than this there is no rate yet: the mean so far, with the span floored here
# A request that waited this long in the FIFO gets a line in the server window when its turn comes: with nothing else
# logged, a queue that had stopped moving (and requests piling up behind it) was indistinguishable from a busy server.
QUEUE_LOG_S = 5.0
# A queued request's keep-alive while it waits for its first turn: often enough for any stream-idle timeout,
# seldom enough to cost nothing (queue_ping_seconds: MAYA_QUEUE_PING_S sets another).
QUEUE_PING_S = 2.0
# The queue watchdog (Service.start_queue_watch): how often it looks, the age at which the first waiter means the
# queue has stopped moving, and how often it says so again while it stays that way.
QUEUE_TICK_S = 15.0
QUEUE_WEDGED_S = 120.0
QUEUE_WARN_S = 60.0


# ------------------------------------------------------------------------------------------------ engines
class Engine(Protocol):
    max_context: int
    def generate(self, ids: list[int], max_new: int, sampling: dict, cancel: threading.Event) -> Iterator[int]: ...


PEAK_MIN_TOKENS = 32   # the Monitor's peak decode speed: answers this long or longer (a few tokens' speed says little)


class MockEngine:
    """Replays a scripted completion (text) as token ids, one per step, then the end-of-turn token.  Given a list of
    scripts, each request gets the next one and the last one repeats (a tool call, then the answer after it)."""

    def __init__(self, tokenizer, script: str | list[str], max_context: int = 32768, delay_s: float = 0.0,
                 tok_s: float | None = None):
        self.tok, self.max_context, self.delay = tokenizer, max_context, delay_s
        # tok_s: it writes at about that speed and reports its clock as the engine's DONE does (the Monitor's speeds;
        # `--engine mock` takes MAYA_MOCK_TOK_S)
        self.tok_s = tok_s
        end = tokenizer.encode(IM_END, parse_special=True)
        self.scripts = [tokenizer.encode(x, parse_special=True) + end for x in ([script] if isinstance(script, str)
                                                                                 else script)]
        self.script, self.turns, self._runs = self.scripts[0], 0, 0
        self.last_prompt: list[int] = []
        self.last_sampling: dict = {}
        # it samples nothing, so every request's bias is as good as applied; and a scripted token is certain: logprob 0,
        # the only token its row has (logprobs)
        self.info = {"logit_bias": 1, "logprobs": TOP_LOGPROBS_MAX, "json_grammar": 1}

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        self.last_prompt = list(ids)
        self.last_sampling = dict(sampling or {})
        self.last_embeddings = embeddings
        if len(self.scripts) > 1:
            self.script = self.scripts[min(self.turns, len(self.scripts) - 1)]
            self.turns += 1
        n_top = logprobs_asked(sampling)
        t0, steps = time.time(), self.script[:max_new]
        self._runs += 1
        for i, t in enumerate(steps):
            if cancel.is_set():
                return
            if self.delay:
                time.sleep(self.delay)
            if self.tok_s:
                time.sleep((0.8 + 0.4 * ((t * 7919 + self._runs * 104729) % 101) / 100) / self.tok_s)   # (uneven)
                if i == len(steps) - 1:                 # (its DONE, before the last token: the server stops there)
                    self.last = {"generated": i + 1, "decode_ms": (time.time() - t0) * 1000,
                                 "prompt_ms": len(ids) * 0.5, "reused": 0}
            if n_top is not None:
                t = LpToken(t)
                t.lp = (0.0, [(int(t), 0.0)] if n_top > 0 else [])
            yield t


class LoadableMockEngine(MockEngine):
    """The mock engine with a lifecycle (`--engine mock` with --start-unloaded or --idle-unload): alive, close, restart.
    A load takes TINTERO_MOCK_LOAD_S seconds (0); one that fails says so (TINTERO_MOCK_LOAD_FAIL=1)."""

    def __init__(self, *a, start: bool = True, **k):
        super().__init__(*a, **k)
        self.running, self.ended, self.loads = start, not start, 0

    def alive(self):
        return self.running

    def close(self):
        self.running = False

    def exit_code(self):
        return None

    def restart(self):
        time.sleep(float(os.environ.get("MAYA_MOCK_LOAD_S", "0") or 0))
        if os.environ.get("MAYA_MOCK_LOAD_FAIL", "") not in ("", "0"):
            raise RuntimeError("the mock engine was told to fail its load (TINTERO_MOCK_LOAD_FAIL)")
        self.loads += 1
        self.running, self.ended = True, False


class FairLock:
    """The service's FIFO: waiters get the engine in the order they asked (threading.Lock promises no order), and the
    holder can see that someone is waiting (`waiting()`, the fair slices).  acquire/release/with as threading.Lock.

    With an engine that runs several conversations at once (READY ... multi=<n>) it has n places: a request takes
    one (`units=1`), and what needs the engine to itself - an image encode, a context reload, an update - takes them
    all (the default, and `with`).  Places go in arrival order: a waiter for all of them holds back the ones behind
    it, so it is not starved."""

    def __init__(self, capacity: int = 1):
        self._cv = threading.Condition(threading.Lock())
        self._queue: collections.deque = collections.deque()   # [token, units]
        self.capacity = max(1, int(capacity))
        self._used = 0
        self._exclusive = False
        self._yields = 0                                       # runners that decided to give their place up (claim_yield)

    def set_capacity(self, n: int):
        with self._cv:
            n = max(1, int(n))
            if n != self.capacity:
                print(f"[tintero] the engine's places: {self.capacity} -> {n} ({self._used} in use)", flush=True)
            self.capacity = n
            self._used = n if self._exclusive else min(self._used, n)
            self._cv.notify_all()

    def _units(self, units):
        return self.capacity if units is None else max(1, min(int(units), self.capacity))

    def acquire(self, blocking: bool = True, timeout: float = -1, units: int | None = None) -> bool:
        with self._cv:
            k = self._units(units)
            if not self._queue and self._used + k <= self.capacity:
                self._used += k
                self._exclusive = units is None
                return True
            if not blocking:
                return False
        me = self.enqueue(units)
        if self.wait_turn(me, timeout):
            return True
        self.leave(me)
        return False

    def enqueue(self, units: int | None = None) -> object:
        """A place in line (wait_turn waits for it, leave gives it up): a waiter that wakes up now and then (to send
        a heartbeat) keeps its place."""
        me = [object(), units, time.monotonic(), False]
        with self._cv:
            self._queue.append(me)
        return me

    def claim_yield(self, slice_s: float) -> bool:
        """The fair slices' decision, made one runner at a time: True when this runner should give its place up now,
        and then counted until it does (yield_place) or says it did not (unclaim_yield).  Without the count, every
        runner past its slice saw the same waiter and gave up its place for it: with 4 conversations running, one
        short request cut all 4, each to read all it had written again.  The waiters that count are the ones that
        asked for a place (a request that has not run yet), and those a slice put back in line once they have waited
        a slice themselves (long answers still take turns); what they need, less the places free and the runners
        already on their way out, is how many more runners give up a place."""
        now = time.monotonic()
        with self._cv:
            need = sum(self._units(e[1]) for e in self._queue
                       if not (len(e) > 3 and e[3]) or now - e[2] >= slice_s)
            if need - (self.capacity - self._used) - self._yields > 0:
                self._yields += 1
                return True
            return False

    def unclaim_yield(self):
        with self._cv:
            self._yields = max(0, self._yields - 1)

    def yield_place(self, units: int | None = 1) -> object:
        """A runner's place given up, and a place in line behind whoever waits now, in one step (the claim ends with it:
        the free place is counted from here)."""
        me = [object(), units, time.monotonic(), True]
        with self._cv:
            k = self._units(units)
            self._queue.append(me)
            self._used -= min(k, self._used)
            if units is None:
                self._exclusive = False
            self._yields = max(0, self._yields - 1)
            self._cv.notify_all()
        return me

    def wait_turn(self, me, timeout: float = -1) -> bool:
        """Wait until `me` is first in line and its places are free, then hold them (True); False after `timeout`,
        still in line - and False at once when `me` was given up (leave) or is no longer in the line: a wedged FIFO
        (waiting for a place that never comes free) is what a queue that stops moving was."""
        with self._cv:
            end = None if timeout is None or timeout < 0 else time.monotonic() + timeout
            while True:
                if me not in self._queue:
                    return False
                units = self._units(me[1])
                if self._queue[0] is me and self._used + units <= self.capacity:
                    self._queue.remove(me)
                    self._used += units
                    self._exclusive = me[1] is None
                    self._cv.notify_all()                   # the next in line may fit in what is left
                    return True
                left = None if end is None else end - time.monotonic()
                if left is not None and left <= 0:
                    return False
                self._cv.wait(left)

    def leave(self, me):
        with self._cv:
            if me in self._queue:
                self._queue.remove(me)
                self._cv.notify_all()                   # the next one may now be first in line

    def release(self, units: int | None = None):
        with self._cv:
            k = self._units(units)
            if self._used < k:
                # A capacity that shrank under a "all places" holder (the engine restarted with fewer conversations)
                # gives back what it has: raising here would leave the place held for ever - and the next release
                # would too, with every request behind it waiting for a place that never comes.
                print(f"[tintero] a place was given back that is not held ({k} of {self._used} in use, capacity "
                      f"{self.capacity}): the engine's conversations changed while it ran", flush=True)
                k = self._used
            self._used -= k
            if units is None:
                self._exclusive = False
            self._cv.notify_all()

    def locked(self) -> bool:
        return self._used > 0

    def waiting(self) -> int:
        return len(self._queue)

    def oldest_wait(self) -> float:
        """Seconds the request first in line has been waiting (0 when nobody waits): 0 while it is being served."""
        with self._cv:
            if not self._queue:
                return 0.0
            asked = self._queue[0][2] if len(self._queue[0]) > 2 else None
            return time.monotonic() - asked if isinstance(asked, float) else 0.0

    def held_by(self) -> str:
        """What has the engine (for a line when the queue stops moving): the places in use of its capacity."""
        with self._cv:
            return f"{self._used} of {self.capacity} place(s) in use"

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def queue_ping_seconds() -> float:
    """MAYA_QUEUE_PING_S: how often a request waiting for its first turn sends a keep-alive (QUEUE_PING_S)."""
    try:
        return max(0.01, float(os.environ.get("MAYA_QUEUE_PING_S", "") or QUEUE_PING_S))
    except ValueError:
        return QUEUE_PING_S


def fair_slice_seconds() -> float:
    """MAYA_FAIR_SLICE_S: a request that has been answering this long while others wait gives the engine to the next
    one and queues again behind them (0, the default: it keeps the engine to the end, as before)."""
    try:
        return max(0.0, float(os.environ.get("MAYA_FAIR_SLICE_S", "0") or 0))
    except ValueError:
        return 0.0


class EngineDied(RuntimeError):
    """The engine process ended in the middle of a request (issue #27: on Linux, the out-of-memory killer)."""


class EngineFault(EngineDied):
    """The engine ended an answer itself because of an error - a GPU's fault, a failed decode step, numbers gone
    non-finite - with nothing asking it to stop (#827: the server called that "length", as if max_tokens had been
    reached).  Every API reports it as its error (docs/SETTINGS.md, "When the engine stops an answer"), never as a
    finish reason.  restarts: the engine ends after it (its END line), so the next request starts a fresh one.
    partial_text / partial_reasoning: what the answer had written before it (with_partial), which a request that is
    not streamed gets back in its error (HTTP 422, ENGINE_ERROR_STATUS)."""
    engine_fault = True                                  # (serve/responses.py tells it from other failures by this)

    def __init__(self, message: str, restarts: bool = False):
        super().__init__(message)
        self.restarts = restarts
        self.partial_text, self.partial_reasoning = "", ""


# A request that is not streamed and whose answer the engine stopped on an error (EngineFault): 422 with type
# "engine_error" and the text written so far - not a 5xx, 408, 409 or 429, which the OpenAI and Anthropic SDKs send
# again by themselves (the same long request, minutes of decode, for an error the client should see)
ENGINE_ERROR_STATUS = 422

# An engine's END line (ahead of the request's DONE) carries the decode's own reason - the failed call, the
# position: "END a GPU's state is unknown after this request (<reason>) - the engine ends (exit 3); ..."
END_REASON = re.compile(r"after this request \((.*)\) - the engine ends")


def with_partial(items, text_of):
    """The items as they come; an EngineFault raised among them takes the text they carried (text_of(item) ->
    (answer text, reasoning text)) as its partial_text / partial_reasoning."""
    text, reasoning = [], []
    try:
        for it in items:
            if it is not None:
                t, r = text_of(it)
                text.append(t or "")
                reasoning.append(r or "")
            yield it
    except EngineFault as e:
        e.partial_text, e.partial_reasoning = "".join(text), "".join(reasoning)
        raise
    finally:
        close = getattr(items, "close", None)
        if close is not None:
            close()


def openai_texts(c) -> tuple:
    """A chat completion chunk's (content, reasoning_content) - with_partial's text_of."""
    d = ((c.get("choices") or [{}])[0].get("delta") or {}) if isinstance(c, dict) else {}
    return d.get("content"), d.get("reasoning_content")


def anthropic_texts(item) -> tuple:
    """An Anthropic stream event's (text, thinking) - with_partial's text_of."""
    name, e = item
    d = (e.get("delta") or {}) if name == "content_block_delta" else {}
    return d.get("text"), d.get("thinking")


def engine_error_body(e: "EngineFault", anthropic: bool = False) -> dict:
    """The 422's body: OpenAI's error object, or Anthropic's, with the text written before the error."""
    err = {"type": "engine_error", "message": died_text(e), "partial_text": e.partial_text}
    if e.partial_reasoning:
        err["partial_reasoning"] = e.partial_reasoning
    if anthropic:
        return {"type": "error", "error": err}
    return {"error": {**err, "code": "engine_error"}}


def died_text(e: Exception) -> str:
    """An EngineDied's message for a client: the engine starts again with the next request - unless it is an
    EngineFault that left the engine running (it says what happened itself)."""
    return str(e) if isinstance(e, EngineFault) and not e.restarts else f"{e}; the next request restarts it"


class ContextOverflow(ValueError):
    """A request too long for the context (rejected, never truncated): a 400 with OpenAI's error code and wording -
    "maximum context length is N tokens" - which OpenAI-compatible clients (opencode, pi-ai, OpenClaw) recognise as a
    context overflow and answer by compacting the conversation (#432)."""
    code = "context_length_exceeded"


def error_body(e: Exception, kind: str = "invalid_request_error") -> dict:
    """An error response's body: OpenAI's shape, with the exception's `code` when it has one (ContextOverflow)."""
    err = {"type": kind, "message": str(e)}
    if getattr(e, "code", None):
        err["code"] = e.code
    return {"error": err}


# the engine's ERR when a route met a NaN or an infinity (Glm5Model::route_ok): it has dropped that conversation's state

# what Service._sliced yields when the loop guard ends an answer (a loop that came back): run() ends it, "stop"
LOOP_STOP = object()
# ... and the answer it gets when that happens before any answer text (never a silent end after the thinking)
LOOP_STOP_NOTE = "(The answer was stopped: the model kept repeating itself.)"
# a request's max_tokens lowers the thinking budget only at or below this (Service.run)
THINK_TINY_LIMIT = 1024
# A reasoning block that reaches the thinking budget is closed at the end of its sentence or line, not mid-sentence
# (an agent's turn closed in the middle of a formula, and the answer after it was garbled): Service._sliced
# closes it at the first boundary past the budget, and the engine's own close (its think_budget) only comes this many
# tokens later, for reasoning with no boundary at all - at most half the room the request's max_tokens leaves after
# the budget, so the answer keeps the rest.
THINK_GRACE = 512
# A model that writes the server's own markers inside its thinking (it quotes them while it works on them) ends the
# engine there: the engine stops at its end-of-sequence token, the server at its stop markers - and the agent dies
# mid-thinking.  Inside the thinking such a marker is the model's text, not the turn's end: the server skips it, and
# at the engine's own EOS token it goes on from the quote with this note as the server's (Service.run), at most
# THINK_RESTARTS times.  The answer's own markers still end the turn, in the answer.
THINK_RESTARTS = 2
THINK_NOTE = ("[The server's note, not the user: your thinking was cut off there - an end-of-turn marker written "
              "inside the thinking is a quote, not the turn's end. Do not stop: go on with the thinking, right where "
              "it stopped.]")
_THINK_BOUNDARY = re.compile(r"(?:\n|(?<![\d.])[.!?][\"')\]]*|[。！？])[ \t]*$")


_WEAK_BOUNDARY = re.compile(r"[.!?][\"')\]]*[ \t]*")


def think_stop_tables(tok) -> str:
    """The engine's soft close (#746): the ids that end a sentence or line, as GEN keys - `think_stop` (the token's own
    text ends one), `think_weak` (a bare . ! ? : one only when the token before does not end in a digit or a dot) and
    `think_dig` (the tokens that end in a digit or a dot).  "" for a tokenizer with no token list."""
    n = len(getattr(tok, "tokens", None) or ())
    if not n:
        return ""
    stop, weak, dig = [], [], []
    for t in range(n):
        try:
            text = tok.decode([t])
        except Exception:
            continue
        if not text:
            continue
        if text[-1].isdigit() or text[-1] == ".":
            dig.append(t)
        if _WEAK_BOUNDARY.fullmatch(text):
            weak.append(t)
        elif think_boundary(text):
            stop.append(t)
    j = lambda v: ",".join(map(str, v))
    return f" think_stop={j(stop)} think_weak={j(weak)} think_dig={j(dig)}" if stop or weak else ""


def think_boundary(text: str) -> bool:
    """The reasoning so far (its last characters will do) ends a line or a sentence: a newline, or . ! ? after
    something other than a digit or another dot (not "3." of "3.0", not "..."), closing quotes or brackets allowed
    after it."""
    return bool(_THINK_BOUNDARY.search(text))

# ---- log-probabilities (OpenAI's `logprobs` / `top_logprobs`; an engine's GEN logprobs=<n> and LP lines).
# The engine reports, for each token it writes, the token's logprob and its row's n most likely, from the model's
# softmax after the request's penalties, at temperature 1 and before top_k / top_p / min_p (OpenAI's convention: the
# same numbers whatever the request's temperature).  Only a request that asks gets them; an engine that does not say
# INFO logprobs=<n> is refused with a 400.
TOP_LOGPROBS_MAX = 20
LOGPROB_FLOOR = -9999.0           # OpenAI's logprob for a token the model gives no chance (-inf is no JSON number)


def logprobs_of(req: dict | None) -> int | None:
    """The engine's logprobs=<n> for a request (n alternatives a token, 0..20), None when it does not ask.
    OpenAI's chat completions: "logprobs": true asks, "top_logprobs" (0..20, 0 when absent) says how many alternatives;
    top_logprobs without logprobs true, or a value of the wrong type, is a 400 (ValueError) naming the field.  (The
    Responses API's include / top_logprobs arrive here in this form: serve/responses.py's normalize_request.)"""
    lp, top = (req or {}).get("logprobs"), (req or {}).get("top_logprobs")
    if lp is not None and not isinstance(lp, bool):
        raise ValueError("logprobs: true or false")
    if isinstance(top, str) and re.fullmatch(r"\s*\d+\s*", top):
        top = int(top)
    if top is not None:
        if isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= TOP_LOGPROBS_MAX:
            raise ValueError(f"top_logprobs: an integer from 0 to {TOP_LOGPROBS_MAX}")
        if lp is not True:
            raise ValueError("top_logprobs: it needs \"logprobs\": true")
    return (top or 0) if lp is True else None


def logprobs_asked(req: dict | None) -> int | None:
    """logprobs_of() for a request already checked (Service.check_request): None for one it would refuse."""
    try:
        return logprobs_of(req)
    except ValueError:
        return None


class LpToken(int):
    """A token id from an engine asked for logprobs: the id itself, as every token goes through the server (the stop
    ids, the loop guard, fair slices), with its LP line's figures in `lp` - (its logprob, [(id, logprob), ...] its
    row's most likely, most likely first) - or None when the engine wrote none for it."""
    lp = None


def engine_token(field: str) -> int:
    """A T line's id.  Below 0 it is no token: an engine whose sample failed (an older one, or one an
    update could not rebuild) wrote -1 as one - an error for the request, never an id for the tokenizer and the
    loop guard (#805: an IndexError there ended a 351K-token prompt's request with a traceback)."""
    t = int(field)
    if t < 0:
        raise ValueError(f"the engine could not pick a token (it wrote the id {t}: its sampling failed - the engine's "
                         "log says why)")
    return t


def token_piece(tok, t: int) -> bytes:
    """One token's bytes (a logprobs entry's `bytes`): the tokenizer's own, else its decode; b"" for an id it lacks."""
    try:
        if hasattr(tok, "token_bytes"):
            return tok.token_bytes(int(t))
        return tok.decode([int(t)]).encode("utf-8")
    except (IndexError, KeyError, ValueError):
        return b""


def logprob_entry(tok, t, n_top: int) -> dict | None:
    """OpenAI's logprobs entry for token t - {token, logprob, bytes, top_logprobs: [{token, logprob, bytes}, ...]} -
    from its LP line (LpToken.lp; at most n_top alternatives); None for a token without one (the loop guard's own
    end of thinking).  A token split inside a UTF-8 character has the replacement character in `token` and its own
    bytes in `bytes`, as OpenAI's do."""
    lp = getattr(t, "lp", None)
    if lp is None:
        return None

    def piece(i, v):
        b = token_piece(tok, i)
        return {"token": b.decode("utf-8", "replace"), "logprob": v if math.isfinite(v) else LOGPROB_FLOOR,
                "bytes": list(b)}
    e = piece(int(t), lp[0])
    e["top_logprobs"] = [piece(i, v) for i, v in lp[1][:n_top]]
    return e


def model_management_setting(cfg: dict | None, env=None) -> bool:
    """llama.cpp's model management (/models/load, /models/unload, /models/sse: load the model, free its GPU memory,
    watch its state from an API client or a command): on unless the run config has "model_management": false or
    MAYA_MODEL_MANAGEMENT says 0 / off / false / no; the environment, when set, wins over the config."""
    on = ("1", "on", "true", "yes")
    env = os.environ if env is None else env
    v = maya_names.lookup(env, "MAYA_MODEL_MANAGEMENT")
    if v is not None and str(v).strip():
        return str(v).strip().lower() in on
    v = (cfg or {}).get("model_management")
    return bool(v) if v is not None else True


def loop_guard_setting(cfg: dict | None, env=None) -> bool:
    """The loop guard (serve/loop_guard.py), on unless TINTERO_LOOP_GUARD says 0 / off / false / no
    or the run config has "loop_guard": false; the environment, when set, wins over the config."""
    off = ("0", "off", "false", "no", "none")
    env = os.environ if env is None else env
    v = maya_names.lookup(env, "MAYA_LOOP_GUARD")
    if v is not None and str(v).strip():
        return str(v).strip().lower() not in off
    v = (cfg or {}).get("loop_guard")
    return str(v).strip().lower() not in off if isinstance(v, str) else v is not False and v != 0


def client_stop_strings(req: dict | None) -> list[str]:
    """A request's own stop strings: OpenAI's "stop" (a string or a list) or Anthropic's "stop_sequences" (from
    Strata #454 - they were ignored, so a client that relied on them got text past its marker)."""
    s = (req or {}).get("stop")
    if s is None:
        s = (req or {}).get("stop_sequences")
    if isinstance(s, str):
        s = [s]
    return [x for x in s if isinstance(x, str) and x][:16] if isinstance(s, list) else []


# the penalties' window at most: what the engines count (their samplers keep the last 4096 tokens) -
# a request's penalty_last_n / repeat_last_n of -1 (llama.cpp's "the whole context") asks for this
PENALTY_WINDOW_MAX = 4096

# top_k at most: tintero's sampler looks at its kCandK = 1000 largest logits (src/ik2/ik2_engine_internal.cuh) and cuts a
# wider top_k there; 0 is no top-k cut, all of them
TOP_K_MAX = 1000

# a request's sampling fields and their JSON type (True: an integer); llama.cpp's names for two of them
SAMPLING_TYPES = (("temperature", False), ("top_p", False), ("min_p", False), ("presence_penalty", False),
                  ("frequency_penalty", False), ("repetition_penalty", False), ("top_k", True),
                  ("penalty_last_n", True), ("seed", True))


IK2_SAMPLING_KEYS = {"temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                     "frequency_penalty", "presence_penalty", "penalty_last_n", "_inkling_end"}
# tuning fields of engines Tintero no longer has: a 400 on every engine instead of being silently ignored
LEGACY_SAMPLING_KEYS = {"cvec", "experimental_speed_projection", "strata_tune", "_restore",
                        "pcie_frac", "spec_min_p", "spec_cum", "suffix_draft", "lookup_trust", "cpu_threads",
                        "read_chunks", "miss_skip_w", "miss_skip_from", "spec", "spec_n_min"}


def mcp_requested(req: dict) -> bool:
    """A Chat Completions request that opts in to the configured MCP tools: `tintero_mcp`, or its older name
    `strata_mcp`."""
    return req.get("tintero_mcp") is True or req.get("strata_mcp") is True


def is_ik2(engine) -> bool:
    info = getattr(engine, "info", None) or {}
    return info.get("engine_kind") == "ik2" or info.get("engine") in ("ik2", "ik2-metal")


@dataclasses.dataclass(frozen=True)
class Qwen4SystemPrefix:
    tokens: int
    template_id: str


def has_request_ablation(engine) -> bool:
    info = getattr(engine, "info", None) or {}
    return info.get("ablate") == 1 and info.get("ablate_per_request") == 1


def has_json_grammar(engine) -> bool:
    info = getattr(engine, "info", None) or {}
    return info.get("json_grammar") == 1


def check_request_sampling(req: dict) -> None:
    """A request's sampling fields, read the way the run config's are, or a 400 (ValueError) that names the field.
    Some clients send numbers as strings ("temperature": "0.7"): read and used.  A value that cannot be read as its
    type ("temperature": "warm", "top_k": 40.5, "seed": true) is refused - before, it replaced the configured default
    and the engine line left it out, so the answer was silently greedy.  Ranges behave as before (a temperature <= 0 is
    greedy, top_k 0 no cut, a seed <= 0 none) and an absent or null field is not checked.
    llama.cpp's repeat_penalty / repeat_last_n are taken as repetition_penalty / penalty_last_n (those win); the window
    means what it means there (penalty_keys): 0 = no penalties, -1 = the whole context, below -1 refused."""
    if not isinstance(req, dict):
        return
    if req.get("repeat_penalty") is not None and req.get("repetition_penalty") is None:
        req["repetition_penalty"] = req["repeat_penalty"]
    window_key = "penalty_last_n"
    if req.get("penalty_last_n") is None and req.get("repeat_last_n") is not None:
        req["penalty_last_n"] = req["repeat_last_n"]
        window_key = "repeat_last_n"
    for key, integer in SAMPLING_TYPES:
        value = req.get(key)
        if value is None:
            continue
        what = f"{window_key if key == 'penalty_last_n' else key}: {'an integer' if integer else 'a number'}"
        if isinstance(value, str) and value.strip():
            try:
                num = float(value)
            except ValueError:
                raise ValueError(what) from None
            if num != num or num in (float("inf"), float("-inf")):
                raise ValueError(what)
            if integer:
                if num != int(num):
                    raise ValueError(what)
                num = int(num)
            elif re.fullmatch(r"\s*[+-]?\d+\s*", value):
                num = int(value)
            req[key] = value = num
        if isinstance(value, bool) or not isinstance(value, int if integer else (int, float)):
            raise ValueError(what)
        if not integer:
            try:
                finite = math.isfinite(value)
            except OverflowError:
                finite = False
            if not finite:
                raise ValueError(what)
    if req.get("repetition_penalty") is not None and req["repetition_penalty"] <= 0:
        raise ValueError("repetition_penalty: expected a number greater than 0")
    if req.get("min_p") is not None and not 0 <= req["min_p"] <= 1:
        raise ValueError("min_p: expected a number from 0 to 1")
    if isinstance(req.get("penalty_last_n"), int) and req["penalty_last_n"] < -1:
        raise ValueError(f"{window_key}: -1 (the whole context), 0 (no penalties) or a positive number of tokens")
    guard = req.get("loop_guard")                   # the loop guard for this request only (serve/loop_guard.py)
    if guard is not None and not isinstance(guard, bool):
        if isinstance(guard, str) and guard.strip().lower() in ("true", "false", "on", "off", "1", "0"):
            req["loop_guard"] = guard.strip().lower() in ("true", "on", "1")
        elif isinstance(guard, int) and guard in (0, 1):
            req["loop_guard"] = bool(guard)
        else:
            raise ValueError("loop_guard: true or false")


def logit_bias_of(value, vocab_size: int | None = None) -> dict[int, float]:
    """OpenAI's logit_bias - {"<token id>": bias, ...}, bias -100..100 - as {id: bias}; {} for none.  A bias of -100
    bans the token.  Anything else is a 400 (ValueError) naming the field, before anything is sent."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError('logit_bias: an object of {"<token id>": bias}')
    out = {}
    for token, bias in value.items():
        if isinstance(token, bool) or not re.fullmatch(r"[0-9]+", str(token)):
            raise ValueError("logit_bias: token ids are non-negative integers")
        tid = int(token)
        if tid > 2 ** 31 - 1 or (vocab_size and tid >= vocab_size):
            raise ValueError(f"logit_bias: token {tid} is outside the model's vocabulary")
        if isinstance(bias, str):
            try:
                bias = float(bias)
            except ValueError:
                raise ValueError("logit_bias: biases are numbers from -100 to 100") from None
        if isinstance(bias, bool) or not isinstance(bias, (int, float)) or not -100 <= bias <= 100:
            raise ValueError("logit_bias: biases are numbers from -100 to 100")
        out[tid] = float(bias)
    if vocab_size and sum(b <= -100 for b in out.values()) >= vocab_size:
        raise ValueError("logit_bias: it cannot ban the whole vocabulary")
    return out


# A FROZEN engine.  Silence alone proves nothing: on a slow PC the engine reads a long prompt chunk for
# minutes without a line.  But one that prints nothing for ENGINE_STALL_S and in that time uses no CPU, reads or writes
# no disk and leaves its GPUs idle is not slow, it is stuck (a deadlock, a driver stall), and waiting cannot help: it is
# ended, the request gets an error, and the next request starts it again.  One that is silent but working is never
# ended.  MAYA_ENGINE_STALL_S sets it (0 = off); it needs psutil (setup installs it), without it nothing is ended.
def _stall_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MAYA_ENGINE_STALL_S", "90")))
    except ValueError:
        return 90.0


ENGINE_STALL_S = _stall_seconds()
# A request whose OWN lines stop (T / PP / DONE / ERR for its rid) is not slow, it is lost: the engine is working on
# other requests, so the engine-wide stall check above never fires, and this one waited for a line that no longer came
# while it held its place in the FIFO - four of those under --parallel and every request behind them waited for ever
# (nothing was logged, nothing expired).  After REQUEST_QUIET_S with no line of its own the request ends with an error
# (its place is given back) and the timeout is logged.  A prompt read reports PP lines as it goes, so quiet means lost,
# not busy; the waiting requests an engine admits later print "waits for a context" ... and 900 s is far past any read.
def _quiet_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("MAYA_REQUEST_QUIET_S", "900")))
    except ValueError:
        return 900.0


REQUEST_QUIET_S = _quiet_seconds()


# The longest a stopped request's own lines (T / PP / DONE) are waited for when it is drained after a cancel with
# --parallel: a STOP an engine does not honour (or a rid it has already let go) would otherwise hold the FIFO place for
# ever.  With one conversation the drain waits for the DONE (its lines share one queue with the next request's) and
# this is only when it says it is still waiting; a stuck engine there is ended by the stall watchdog (ENGINE_STALL_S).
def _drain_seconds() -> float:
    try:
        return max(1.0, float(os.environ.get("MAYA_DRAIN_S", "60")))
    except ValueError:
        return 60.0


DRAIN_S = _drain_seconds()
CANCEL_POLL_S = 0.2         # --parallel: how often a request waiting for its engine's next line looks at its cancel
STALL_CPU_SHARE = 0.02      # the engine may use 2% of one core over the window and still count as stuck: its idle
                            # threads' polls; work is cores
STALL_IO_EPS_B = 1 << 20    # bytes it may read or write in that window
STALL_GPU_BUSY = 5.0        # a GPU busier than this (%, NVML) is work


def engine_frozen(base: tuple[float, int], now: tuple[float, int], window_s: float) -> bool:
    """True when two (CPU seconds, disk bytes) samples of the engine process, window_s apart, show no work between."""
    return (now[0] - base[0]) <= max(0.5, STALL_CPU_SHARE * window_s) and (now[1] - base[1]) <= STALL_IO_EPS_B


def narrate_start(done: threading.Event, heartbeat=20.0) -> None:
    """While the engine starts, say so in the server window now and then: loading the weights takes a while, and people
    closed the window thinking it had hung."""
    t0 = time.time()
    print("[tintero] starting the engine: reading the model's weights ...", flush=True)
    while not done.wait(heartbeat):
        print(f"[tintero] still starting ({time.time() - t0:.0f} s) - please wait ...", flush=True)


class NoProcess:
    """The process of an engine that has not started yet (start_unloaded): nothing to ask, wait for or end."""
    pid = returncode = stdin = stdout = None

    def poll(self):
        return 0

    def wait(self, timeout=None):
        return None

    def kill(self):
        pass


class StrataEngine:
    """The resident engine: `tintero --serve` reads `GEN <max_new> <ids>` lines and streams `T <id>` lines, then
    `DONE ...`.  Requests are serialized by the service's FIFO, so one pipe is enough.

    Per-request sampling rides the same line as engine-side keys between max_new and the ids
    (`temperature=F top_p=F top_k=N seed=N`, the engine's own spelling).  An absent temperature keeps the
    engine's default. The server sends `temperature=0` for an explicit greedy request.
    """
    _END_LOCK = threading.Lock()                        # orders a reader's EOF against restart()'s reset

    gpu_busy = None   # () -> bool: the engine's GPUs are working (the service's telemetry); kept across restarts
    multi = 0         # READY ... multi=<n> (set per start; the class default for engines built without __init__)
    route_score_lines = False   # True only on the separate --decision engine (start_decision_stack)
    _supervisor = None
    _managed_batch = False

    def __init__(self, exe: str, args: list[str], cwd: str | None = None, log: str | None = None,
                 env: dict | None = None, start: bool = True, start_timeout_s: float | None = None, *,
                 memory=None, supervisor=None):
        """start=False (start_unloaded): everything but the process; restart() starts it, as after an idle unload.
        ``start_timeout_s`` bounds launch->READY only (None keeps the generative engine's old unbounded start)."""
        self.protocol_ready = False
        if memory is not None and supervisor is not None:
            raise ValueError("shadow observation and apply are mutually exclusive")
        self._memory = memory
        self._supervisor = supervisor
        if not hasattr(self, "_abort_start_requested"):
            self._abort_start_requested = False
        self._loaded_loras = set()
        self._lora_lock = threading.Lock()
        self._lora_replies: queue.Queue = queue.Queue()
        if os.name == "nt" and not Path(exe).exists() and Path(exe + ".exe").exists():
            exe = exe + ".exe"
        self.spawn = (exe, list(args), cwd, log, env)   # to start it again after it died
        paths = {k: v for k, v in zip(args, args[1:]) if k in ("--native", "--pack", "--model")}
        self.model_path = paths.get("--native") or paths.get("--pack") or paths.get("--model", "pack/full")
        self.log_path = log
        # a restart keeps the context it had until READY: the requests that come in meanwhile queue for the load,
        # where a 0 sent them a 503 ("the model is starting") from their size check
        self.max_context = self.__dict__.get("max_context", 0)
        self.can_stop = False            # the engine honours a STOP line mid-request (READY <ctx> stop)
        self.can_wrap = False            # ... and WRAP: a request still thinking closes it and answers (shutdown)
        self.can_mongrel_kv = None       # READY ... mongrel_kv (True/False once READY parsed, None before start)
        self._pending_can_mongrel_kv = None
        self.multi = 0                   # READY ... multi=<n>: n conversations at once (requests tagged rid=<id>)
        # A restart preserves the rid counter and route table from before the Popen (assigned
        # here, not after __init__ returns) so calls during the startup window keep their routes.
        preserved_routing = getattr(self, "_preserve_routing", None)
        if preserved_routing is not None:
            self._rids, self._routes, self._routes_lock = preserved_routing
            self._preserve_routing = None
        else:
            self._routes: dict[int, queue.Queue] = {}       # rid -> its lines (multi)
            self._routes_lock = threading.Lock()
            self._rids = itertools.count(1)
        self._stdin_lock = threading.Lock()
        self._tls = threading.local()                   # the request this thread is generating (pause())
        self.last = {}
        self._worker_env = WorkerEnvironment.bound(env, self.__dict__.get("_worker_env"))
        self._batch_grant = BatchGrant.bind(env, self.__dict__.get("_batch_grant"))
        if supervisor is not None:
            if (self._worker_env is None or self._worker_env.scope != supervisor.scope
                    or self._batch_grant is not None):
                raise ValueError("apply requires one bound worker without a manual batch grant")
            # This must hold across lazy loads, failed candidates and the
            # original fallback, before any request prepares its prompt.
            self._managed_batch = supervisor.exclusive and env.get("IK2_BATCH") == "4"
        self.info = {}                   # INFO key=value facts (engine 0.1.8+): kv, expert slots, ... (Monitor tab)
        self.prefill_tok_s_mean = None
        self.progress = None             # (read, total, reuse, ms) prompt progress while a prompt is read, from PP lines
        try:                             # a ready-made engine's BUILD.json says its version
            self.info["version"] = json.loads((Path(exe).parent / "BUILD.json").read_text()).get("version")
        except (OSError, ValueError):
            self.info["version"] = None
        if not start:
            self.proc, self.ended, self.lines = NoProcess(), True, queue.Queue()
            return
        if memory is not None:
            # A forecast gets a snapshot. Ignore any return value and keep
            # both the current launch and the restart tuple under engine control.
            try:
                memory.observe((exe, list(args), cwd, log, None if env is None else dict(env)))
            except (OSError, ValueError, TypeError, RuntimeError, ArithmeticError, LookupError, AttributeError):
                # An observation or its sink can fail independently of a valid launch.
                # Never catch an authorization or engine error in this block.
                pass
        if start_timeout_s is not None:
            if isinstance(start_timeout_s, bool) or not isinstance(start_timeout_s, (int, float)) \
                    or not math.isfinite(start_timeout_s) or start_timeout_s <= 0:
                raise ValueError("start_timeout_s must be a finite number > 0")
            start_timeout_s = float(start_timeout_s)
        self._start_timeout_s = start_timeout_s
        loading = threading.Event()                     # set once READY: the narrator below stops
        self.log = subprocess.DEVNULL
        if self._abort_start_requested:
            self.proc = NoProcess()
            self.ended = True
            loading.set()
            raise RuntimeError("the engine start was aborted")
        self.log = open(log, "a", encoding="utf-8") if log else subprocess.DEVNULL
        if log:
            threading.Thread(target=narrate_start, args=(loading,), daemon=True).start()
        try:
            if supervisor is None:
                ready = self._start_worker(env)
            else:
                self.proc, self.ended = NoProcess(), True

                def publish(ready):
                    if log:
                        self.log.close()  # The child has its own stderr descriptor.
                    self._publish_ready(ready)

                supervisor.start(self.spawn, self._start_worker, wait_gpu_release, publish)
        except BaseException:
            self.protocol_ready, self.ended = False, True
            if log:
                self.log.close()
            raise
        finally:
            loading.set()
        if supervisor is None:
            self._publish_ready(ready)

    def _publish_ready(self, ready):
        info, self.max_context, self.multi, self.can_stop, self.can_wrap = ready
        self.can_mongrel_kv = getattr(self, "_pending_can_mongrel_kv", None)
        self.info.update(info)
        # (from midhatn) a locally built engine can sit next to another release's BUILD.json: engines that
        # report their own version (INFO engine=, 0.1.8+) win, the manifest stays the fallback for older ones
        if self.info.get("engine"):
            self.info["version"] = str(self.info["engine"])
        # the engine's stdout on a thread, so a request can wait with a timeout (heartbeats, cancel checks)
        self.lines: queue.Queue = queue.Queue()
        self.ended = False
        self._reader = threading.Thread(target=self._pump, args=(self.proc, self.lines), daemon=True)
        self._reader.start()
        self.protocol_ready = True

    def _start_worker(self, env, *, pass_fds=(), started=None):
        """Keep each handshake private until all launch and policy checks succeed."""
        exe, args, cwd, log, original = self.spawn
        supervisor = self._supervisor
        with supervisor.starting() if supervisor is not None else contextlib.nullcontext():
            self.proc = subprocess.Popen([exe, "--serve", *args], cwd=cwd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                         stderr=self.log, text=True, encoding="utf-8", bufsize=1, env=env,
                                         **({"pass_fds": pass_fds} if pass_fds else {}))
            if started is not None:
                started(self.proc)
        def cleanup_failed_worker():
            self.ended = True
            with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                self.proc.kill()
                self.proc.wait(timeout=20)
            for pipe in (getattr(self.proc, "stdin", None), getattr(self.proc, "stdout", None)):
                if pipe is not None:
                    with contextlib.suppress(OSError, ValueError):
                        pipe.close()

        if self._abort_start_requested:
            cleanup_failed_worker()
            raise RuntimeError("the engine start was aborted")
        candidate = supervisor is not None and env is not original
        info = {}
        self._pending_can_mongrel_kv = None
        start_timeout_s = getattr(self, "_start_timeout_s", None)
        timer = None
        timed_out = threading.Event()
        timer_done = threading.Event()
        timer_guard = threading.Lock()
        if start_timeout_s is not None:
            launch_proc = self.proc

            def on_timeout():
                with timer_guard:
                    if timer_done.is_set():
                        return
                    timed_out.set()
                    # Kill only the Popen launched by this start; never touch a newer
                    # engine or the abort flag after timer_done.
                    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                        launch_proc.kill()
                        launch_proc.wait(timeout=20)

            timer = threading.Timer(start_timeout_s, on_timeout)
            timer.daemon = True
            timer.start()
        try:
            try:
                source = supervisor.handshake(self.proc) if pass_fds else self.proc.stdout
                ready = self._read_ready(source, info, candidate)
                if timed_out.is_set():
                    raise TimeoutError(f"the engine did not become ready within {start_timeout_s:g} s")
                _, ctx, multi, stop, _ = ready
                if self._batch_grant:
                    self._batch_grant.confirm(env, info, ctx, multi, stop)
                    if timed_out.is_set():
                        raise TimeoutError(f"the engine did not become ready within {start_timeout_s:g} s")
                elif not candidate and info.get("batch_prefix") not in (None, "off", 0):
                    raise ValueError("unexpected batch prefix policy")
            except Exception as exc:
                # Only a real start-timer expiry gets the timeout cleanup path.
                if isinstance(exc, TimeoutError) and timed_out.is_set():
                    raise
                # The transaction drains a failed child, including an original
                # fallback. A manual grant still owns its own cleanup.
                if supervisor is not None or (not self._batch_grant and "batch_prefix" not in info):
                    raise
                self.ended = True
                try:
                    self.proc.kill()
                    self.proc.wait(timeout=20)
                finally:
                    self.proc.stdin.close()
                    self.proc.stdout.close()
                raise RuntimeError("engine did not confirm the requested batch prefix policy") from None
        except TimeoutError:
            if timed_out.is_set():
                cleanup_failed_worker()
            raise
        finally:
            with timer_guard:
                timer_done.set()
            if timer is not None:
                timer.cancel()
        if timed_out.is_set():
            cleanup_failed_worker()
            raise TimeoutError(f"the engine did not become ready within {start_timeout_s:g} s")
        if ctx <= 0:
            raise RuntimeError("the engine exited before it was ready" + (f" (see {log})" if log else ""))
        return ready

    def _read_ready(self, source, info, candidate):
        seen = set()
        for line in source:
            if line.startswith("NOTE "):
                print("[tintero] " + line[5:].strip(), flush=True)
            if line.startswith("INFO "):
                for kv in line.split()[1:]:
                    k, _, v = kv.partition("=")
                    if candidate or self._batch_grant or k == "batch_prefix":
                        if not k or k in seen:
                            raise ValueError("ambiguous engine report")
                        seen.add(k)
                    info[k] = int(v) if v.lstrip("-").isdigit() else v
            if line.startswith("READY"):
                f = line.split()
                widths = [t[6:] for t in f[2:] if t.startswith("multi=")]
                if self._batch_grant or candidate:
                    expected = 1 if self._batch_grant or self._managed_batch else 0
                    if f[0] != "READY" or len(widths) != expected:
                        raise ValueError("ambiguous engine readiness")
                multi = next((int(n) for n in widths if n.isdigit()), 0)
                self._pending_can_mongrel_kv = "mongrel_kv" in f[2:]
                return info, int(f[1]), multi, "stop" in f[2:], "wrap" in f[2:]
        return info, 0, 0, False, False

    def set_context(self, n: int):
        """The next start's context: --max-context in the command (restart() runs it)."""
        exe, args, cwd, log, env = self.spawn
        args = list(args)
        if "--max-context" in args[:-1]:
            args[args.index("--max-context") + 1] = str(int(n))
        else:
            args += ["--max-context", str(int(n))]
        self.spawn = (exe, args, cwd, log, env)

    def shutdown(self, timeout: float = 60.0):
        """Ask the engine to end (QUIT: it frees its GPU memory itself), and end it if it does not in time - then wait
        until the GPUs have that memory back."""
        if self._supervisor:
            # Context rollback can follow a declined startup before Popen.
            if self.proc.pid is None:
                self.ended = True
                return
            self._supervisor.draining(self.proc)
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
            self.proc.wait(timeout=timeout)
        except (OSError, ValueError, subprocess.TimeoutExpired):
            try:
                self.proc.kill()
                self.proc.wait(timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                pass
        self.ended = True
        wait_gpu_release(self.proc.pid)

    def _pump(self, proc=None, lines=None):
        # This start's process and line queue: a later start (restart) has its own.  An engine's output can close
        # well after a new one started (a helper process that shares its output and ends a little after it) - and
        # that late end must not mark the NEW engine ended (every request then started
        # the engine again, about a minute each)
        proc = proc if proc is not None else self.proc
        lines = lines if lines is not None else self.lines
        for line in proc.stdout:
            if proc is not self.proc:                   # replaced: what is left of its output is nobody's
                continue
            # END (ahead of a request's DONE): a GPU's state is unknown and the engine ends once that DONE
            # is out - taken as ended now, so the next request, even one already waiting, starts a fresh engine
            # instead of writing to this one while it exits
            if line.startswith("END "):
                print("[tintero] " + line[4:].strip(), flush=True)
                m = END_REASON.search(line)             # (its reason goes into the request's error: EngineFault)
                self.end_reason = m.group(1).strip() if m else ""
                self.ended = True
                continue
            if getattr(self, "route_score_lines", False):
                if line.startswith(self._SCORE_TAGGED):
                    self._route(line)                   # routed by rid, or dropped: never the shared queue
                    continue
                if line.startswith("NOTE "):
                    print("[tintero] " + line[5:].strip(), flush=True)
                continue                                # decision engine has no GEN reader on `lines`
            if self.multi and self._route(line):
                continue
            lines.put(line)
        if self._supervisor:
            proc.stdout.close()
        if proc is not self.proc:                       # an engine already replaced: the running one is not ended
            return
        with StrataEngine._END_LOCK:
            # restart() may have reset `ended` for the next engine between the check above and here
            # (the new process is not in self.proc until it is spawned): a retired engine's late EOF
            # must not mark the engine that is starting as ended.
            if proc is not self.proc or proc is getattr(self, "_retired_proc", None):
                return
            self.ended = True                           # its output closed: it is gone, even before the OS says so
            # Who was waiting on THIS engine, taken now: once the lock is released restart() can retire it and
            # the next engine can open routes (the route table goes on across a restart), which must not get
            # this engine's EOF.
            lora_replies = getattr(self, "_lora_replies", None)
            with self._routes_lock:
                waiting = list(self._routes.values())
        lines.put(None)
        if lora_replies is not None:
            lora_replies.put(None)
        for q in waiting:
            q.put(None)

    _TAGGED = ("T ", "PP ", "DONE ", "ERR ")
    _SCORE_TAGGED = ("SL ", "SDONE ", "SERR ")

    def _route(self, line: str) -> bool:
        """Several conversations at once: a request's own lines (T / PP / DONE / ERR <rid> ...) go to its queue, the
        engine's (STAT, NOTE) are handled here; True when the line was taken.  On the decision engine only
        (route_score_lines), System One SCORE responses (SL / SDONE / SERR <rid> ...) use the same tagged,
        rid-routed set; the generative engine's routing is unchanged."""
        score_line = getattr(self, "route_score_lines", False) and line.startswith(self._SCORE_TAGGED)
        if line.startswith(self._TAGGED) or score_line:
            f = line.split(None, 2)
            if len(f) >= 2:
                if f[1].isdigit():
                    key = int(f[1])
                elif score_line:
                    key = f[1]
                else:
                    return False
                with self._routes_lock:
                    q = self._routes.get(key)
                if q is not None:
                    q.put(line)
                    return True
                if score_line:
                    return True                              # a request already gone: dropped
                return line.startswith(("T ", "PP ", "DONE "))   # a request already gone: dropped
            return False
        if line.startswith(("LORA_OK ", "LORA_ERR ")):
            lora_replies = getattr(self, "_lora_replies", None)
            if lora_replies is not None:
                lora_replies.put(line)
            return True
        if line.startswith(("OK ", "ERR ")):
            replies = getattr(self, "_lora_replies", None)
            if replies is not None:
                replies.put(line)
                return True
        if line.startswith("NOTE "):
            print("[tintero] " + line[5:].strip(), flush=True)
            return True
        return False

    @staticmethod
    def _route_key(rid):
        return int(rid) if isinstance(rid, str) and rid.isdigit() else rid

    def next_rid(self) -> str:
        """A fresh decimal rid from the same counter GEN multi uses (no SCORE/GEN collisions)."""
        return str(next(self._rids))

    def open_route(self, rid: str) -> queue.Queue:
        """A per-rid line queue for tagged responses (System One SL / SDONE / SERR)."""
        q: queue.Queue = queue.Queue()
        key = self._route_key(rid)
        with self._routes_lock:
            self._routes[key] = q
            if getattr(self, "ended", False):         # the pump already finished: it will put no None for us
                q.put(None)
        return q

    def close_route(self, rid: str, q: queue.Queue) -> None:
        key = self._route_key(rid)
        with self._routes_lock:
            if self._routes.get(key) is q:           # (a restarted engine's table may hold another one)
                del self._routes[key]

    def write_command(self, line: str) -> None:
        """Write one complete protocol line on stdin (serialised across HTTP workers)."""
        with self._stdin_lock:
            if self.proc.stdin is None:
                raise OSError("the engine stdin is closed")
            self.proc.stdin.write(line.rstrip("\r\n") + "\n")
            self.proc.stdin.flush()

    def _break_stdin(self, reason: str) -> None:
        """Break the engine after an incomplete stdin write so the next request restarts it.

        Caller holds ``_stdin_lock`` (or timed out trying to get it): marking ended and
        killing the process closes the pipe read end, so any writer blocked on the broken
        command unblocks with EPIPE instead of holding the lock forever."""
        print(f"[tintero] {reason}", flush=True)
        self.ended = True
        try:
            if self.proc.poll() is None:
                self.proc.kill()
        except (AttributeError, OSError):
            pass

    def write_command_deadline(self, line: str, deadline: float) -> None:
        """Write one complete protocol line on stdin within ``deadline`` (monotonic seconds).

        Used by System One SCORE, whose line can exceed the pipe buffer.  Wait on select()
        with the remaining time and write at most PIPE_BUF bytes so a stalled engine cannot
        hold ``_stdin_lock`` past the deadline.  On timeout, partial write or error the
        engine is broken (``_break_stdin``); write_command (chat/GEN) is unchanged."""
        data = (line.rstrip("\r\n") + "\n").encode("utf-8")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError("timed out before writing to the engine stdin")
        if not self._stdin_lock.acquire(timeout=remaining):
            # Another writer (chat/GEN) still holds the lock.  Nothing of this line was
            # written, so the stream is intact: give up on this request only and leave
            # the engine, and whoever holds the lock, alone.
            exc = TimeoutError("timed out waiting for the engine stdin lock")
            exc.engine_intact = True
            raise exc
        try:
            if self.proc.stdin is None:
                raise OSError("the engine stdin is closed")
            try:
                fd = self.proc.stdin.fileno()
            except (AttributeError, OSError, ValueError) as exc:
                raise OSError(f"the engine stdin is closed: {exc}") from None
            view = memoryview(data)
            total = 0
            chunk = getattr(select, "PIPE_BUF", 4096)
            while view:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    self._break_stdin(f"SCORE write timed out after {total} of {len(data)} bytes "
                                      "(partial line on stdin)")
                    raise TimeoutError("timed out writing the SCORE request to the engine stdin")
                try:
                    _, writable, _ = select.select([], [fd], [], remaining)
                except (OSError, ValueError) as exc:
                    self._break_stdin(f"SCORE write failed after {total} of {len(data)} bytes: {exc}")
                    raise OSError(f"the engine stdin failed: {exc}") from None
                if not writable:
                    self._break_stdin(f"SCORE write timed out after {total} of {len(data)} bytes "
                                      "(partial line on stdin)")
                    raise TimeoutError("timed out writing the SCORE request to the engine stdin")
                try:
                    written = os.write(fd, view[:chunk])
                except (BlockingIOError, InterruptedError):
                    continue
                except (BrokenPipeError, OSError, ValueError) as exc:
                    self._break_stdin(f"SCORE write failed after {total} of {len(data)} bytes: {exc}")
                    raise OSError(f"the engine stdin failed: {exc}") from None
                if written <= 0:
                    self._break_stdin(f"SCORE write failed after {total} of {len(data)} bytes "
                                      "(stdin write made no progress)")
                    raise OSError("the engine stdin failed: write made no progress")
                total += written
                view = view[written:]
        finally:
            self._stdin_lock.release()

    def death_note(self) -> str:
        """Why the engine most likely ended, from the end of its log: its own watchdog (issue #29), a GPU's fault it
        caught after a request (exit 3), a signal from outside, an abort (a failed check, its log line), else RAM."""
        tail = ""
        try:
            with open(self.log_path, "rb") as f:
                f.seek(0, 2)
                f.seek(max(0, f.tell() - 4096))
                tail = f.read().decode("utf-8", "replace")
        except (OSError, TypeError):
            pass
        for line in reversed(tail.splitlines()):
            if "issue #29" in line:
                return ("The engine stopped itself because it had stopped making progress - a hang it caught. Its log "
                        "line: " + line.strip() + " - please report it at github.com/GodGMN/tintero/issues.")
            if "a GPU's state is unknown" in line:
                return ("The engine stopped itself because a GPU took a fault inside a kernel (an illegal address or "
                        "the like), after which that GPU's state is lost; a fresh engine starts with the next request. "
                        "Its log line: " + line.strip() + " - the lines above it name the GPU and the error; please "
                        "report it at github.com/GodGMN/tintero/issues.")
        rc = getattr(getattr(self, "proc", None), "returncode", None)
        if rc in (-2, -15):   # (read as a lack of RAM)
            return ("A signal from outside ended it (SIGINT or SIGTERM: Ctrl+C, kill, a service manager), not a lack "
                    "of RAM.")
        if rc == -6:   # (SIGABRT is a check that failed - Linux's out-of-memory killer sends SIGKILL, -9)
            hit = next((ln.strip() for ln in reversed(tail.splitlines())
                        if any(k in ln for k in ("Assertion", "terminate called", "what():", "GGML_ASSERT"))), "")
            return ("The engine aborted (SIGABRT): a check inside it or inside a library it calls (the GPU's runtime) "
                    "failed - not a lack of RAM; a fresh engine starts with the next request. "
                    + (f"Its log line: {hit[:600]} - please" if hit else "The lines above in its log name it; please")
                    + " report it at github.com/GodGMN/tintero/issues.")
        return ("The usual cause is running out of RAM: Linux then ends the biggest program (check: sudo dmesg | "
                "grep -i -E 'killed process|out of memory'); Windows slows down instead. Close other programs or use a "
                "smaller model (Q2_0 / IQ2_XS).")

    def alive(self) -> bool:
        return not getattr(self, "ended", False) and self.proc.poll() is None

    def ready(self) -> bool:
        return self.protocol_ready and self.alive()

    def _activity(self):
        """(CPU seconds, disk bytes read + written) the engine process has used so far; None without psutil."""
        try:
            import psutil
            p = psutil.Process(self.proc.pid)
            t, io = p.cpu_times(), p.io_counters()
            return t.user + t.system, io.read_bytes + io.write_bytes
        except Exception:  # noqa: BLE001 - no psutil or no access: nothing to decide on
            return None

    def _stall_check(self, heard: float, state: dict) -> str | None:
        """Called while the engine is silent (since `heard`, monotonic): a baseline soon after its last line, and at
        ENGINE_STALL_S of silence the comparison - no CPU, disk or GPU work in all that time: why it is ended."""
        t = time.monotonic()
        age = t - heard
        if "base" not in state:
            state["base"], state["t"], state["next"] = self._activity(), t, ENGINE_STALL_S
            return None
        if state["base"] is None or age < state["next"]:
            return None
        now = self._activity()
        try:
            gpu = bool(self.gpu_busy()) if self.gpu_busy is not None else False
        except Exception:  # noqa: BLE001 - a telemetry hiccup must not decide anything
            gpu = False
        if now is not None and not gpu and engine_frozen(state["base"], now, t - state["t"]):
            return (f"the engine said nothing for {age:.0f} s and used no CPU, disk or GPU in that time, so it was stuck "
                    "and has been ended (TINTERO_ENGINE_STALL_S sets this, 0 = off)")
        state["base"], state["t"], state["next"] = now, t, age + ENGINE_STALL_S   # working: look again a window later
        return None

    def _end(self, why: str):
        """End a stuck engine now; the next request starts it again (Service.run)."""
        print(f"[tintero] {why}", flush=True)
        self.ended = True
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            pass

    def abort_start(self):
        """The server stops while restart() is still waiting for READY: end that half-started engine now (its start
        then fails), so nothing is left holding the GPU."""
        self._abort_start_requested = True
        if self._supervisor:
            with self._supervisor.lifecycle:
                self._supervisor.cancel.set()
                self.protocol_ready, self.ended = False, True
        self.cleanup_start()

    def cleanup_start(self):
        """End just this load. A failed request does not shut down the server."""
        with contextlib.suppress(OSError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait(timeout=20)

    def exit_code(self):
        try:
            return self.proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            return None

    def restart(self, start_timeout_s: float | None = None):
        """Start the engine again (the same command) after it died; the new process has its own line queue.
        ``start_timeout_s`` (optional; manager-only) bounds launch->READY after the old process is gone."""
        self._abort_start_requested = False
        try:
            self.proc.kill()
            self.proc.wait(timeout=20)
        except (OSError, subprocess.TimeoutExpired):
            if self._supervisor and self.proc.poll() is None:
                raise RuntimeError("cannot restart with a live worker")
        if self.proc.pid is not None:                   # (not a NoProcess: start_unloaded's first load)
            wait_gpu_release(self.proc.pid)
            if self._supervisor:
                # A helper retaining stdout must not block a restart or
                # signal EOF to the next worker when it finally exits.
                old, self.proc = self.proc, NoProcess()
                if old.stdin:
                    with contextlib.suppress(OSError):
                        old.stdin.close()
                if getattr(self, "_reader", None):
                    self._reader.join(timeout=0.1)
                    self.lines.put(None)
        self._lora_replies.put(None)
        with self._routes_lock:                         # requests still waiting on the dead one: it is gone
            for q in self._routes.values():
                q.put(None)
        info = dict(self.info)
        # The rid counter and the route table go on across the start and are installed
        # before Popen (see __init__), so a request in the startup window keeps its rid
        # and its route instead of seeing a temporary fresh table/counter.
        rids, routes, routes_lock = self._rids, self._routes, self._routes_lock
        ctx, width = self.max_context, self.multi
        with StrataEngine._END_LOCK:                    # (see _pump: the old reader may be at its EOF right now)
            self._retired_proc = self.proc
            self.ended, self.end_reason = False, ""
        self._preserve_routing = (rids, routes, routes_lock)
        try:
            self.__init__(*self.spawn, start_timeout_s=start_timeout_s,
                          memory=self._memory, supervisor=self._supervisor)
        except Exception:
            if getattr(self, "_worker_env", None) is not None:
                self.ended = True
            # (a start that fails - a GPU that fell off the bus - left max_context 0, so every later request
            #  failed its size check with "exceeds the context (0)" before ensure_engine could try again; the context
            #  stays what it was, the next request starts it again or says why it cannot)
            self.max_context = ctx
            if self._supervisor:
                # The reader itself can fail to start. Keep the last known
                # geometry, never publish the failed worker's capabilities,
                # and never try to join an unstarted thread on the next load.
                self.multi, self.info, self._reader = width, info, None
                self.can_stop = self.can_wrap = self.protocol_ready = False
                self.can_mongrel_kv = None
            else:
                self.info = {**info, **self.info}
            self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
            self._preserve_routing = None
            raise
        self._preserve_routing = None
        self._rids, self._routes, self._routes_lock = rids, routes, routes_lock
        if not self._supervisor:
            self.info = {**info, **self.info}

    @property
    def last(self) -> dict:
        """The last DONE's figures.  With several conversations at once (multi), the figures of the request this thread
        runs (#310): requests decoded together finish within a step of each other, and one shared field let a request
        report another's timings and cached tokens.  Each request thread has its own (an empty one until its DONE)."""
        if self.multi:
            t = self._tls
            if not hasattr(t, "last"):
                t.last = {}
            return t.last
        return self._last

    @last.setter
    def last(self, v: dict):
        if self.multi:
            self._tls.last = v
        else:
            self._last = v

    def _parse_done(self, line):
        f = line.split()
        self.last = {"generated": int(f[1]), "prompt_tokens": int(f[2]), "prompt_ms": float(f[3]),
                     "decode_ms": float(f[4]), "finish": f[5]}
        if len(f) >= 9:                                   # the conversation cache's fields (engine 0.1.3+)
            self.last.update(drafts_accepted=int(f[6]), drafts_offered=int(f[7]), reused=int(f[8]))
        # Glimmer appends named fields after reused. Other engines append positional expert counters.
        if len(f) > 9 and f[-1].startswith("tier="):
            self.last["cache_tier"] = f.pop()[5:]
        if len(f) == 10 and f[9].startswith("shared="):
            self.last["shared_rounds"] = int(f[9][7:])
        if len(f) >= 11:                                  # the expert cache's decode hits and lookups
            self.last.update(hits=int(f[9]), lookups=int(f[10]))
        if len(f) >= 13:                                  # the experts' MiB uploaded to VRAM and read from disk
            self.last.update(upload_mib=float(f[11]), disk_mib=float(f[12]))
        if len(f) >= 14:                                  # the rounds the doorbell stall guard repeated
            self.last.update(doorbell_stalls=int(f[13]))

    def _asked_end(self) -> int:
        """How many times the server told the engine to cut whatever runs (STOP for all, QUIT, WRAP): a request
        compares it with its own start's (_ended_itself)."""
        return self.__dict__.get("_ends", 0)

    def _ask_end(self):
        self.__dict__["_ends"] = self._asked_end() + 1

    def _ended_itself(self, cancel, ends0: int) -> None:
        """A DONE read as the request's own end that says "cancel" while nothing asked for it - no STOP or PAUSE
        for this request, no cut for all, no cancel - is the engine's own stop on an error (a decode step
        or a sample that failed, a GPU's fault; the reason goes to the engine's log).  It used to be reported as
        "length" (#827); it raises EngineFault, which every API reports as its error - with the END line's reason
        (the failed call, the position) when the engine gave one."""
        if (self.last or {}).get("finish") != "cancel" or cancel.is_set() or self._asked_end() != ends0:
            return
        gone = bool(getattr(self, "ended", False))       # (its END line: a GPU's state is unknown, it ends now)
        why = (getattr(self, "end_reason", "") or "") if gone else ""   # (the END line's reason, #827)
        log = getattr(self, "log_path", None)
        raise EngineFault(f"the engine stopped this answer itself because of an error after "
                          f"{self.last.get('generated', 0)} tokens (not the token limit)"
                          + (": a GPU's state is unknown after it" if gone else "")
                          + (f" - {why}" if why else "")
                          + ((f"; more in the engine's log ({log})" if why else
                              f"; the reason is in the engine's log ({log})") if log else ""), restarts=gone)

    @staticmethod
    def sampling_keys(sampling: dict, *, ik2: bool = False) -> str:
        if ik2:
            sampling = {key: value for key, value in sampling.items() if key in IK2_SAMPLING_KEYS}
        keys = ""
        t = sampling.get("temperature")
        tb, te = sampling.get("_think_budget"), sampling.get("_think_end")   # the run config's (StrataService.run)
        think = f" think_budget={tb} think_end={te}" if isinstance(tb, int) and isinstance(te, int) and tb > 0 and \
            te >= 0 else ""
        soft, stops = sampling.get("_think_soft"), sampling.get("_think_stops")
        if think and isinstance(soft, int) and soft > 0 and isinstance(stops, str) and stops:
            think += f" think_soft={soft}{stops}"   # (the engine closes at the sentence's end, a prefix of the state)
        bias = sampling.get("logit_bias")      # {id: bias}, checked by the handler (logit_bias_of)
        bias_key = (" logit_bias=" + ",".join(f"{int(i)}:{float(b):g}" for i, b in sorted(bias.items()))
                    if isinstance(bias, dict) and bias else "")
        end = sampling.get("_inkling_end")
        stop_key = f" stop_token={end}" if isinstance(end, int) else ""
        penalty_keys = StrataEngine.penalty_keys(sampling)
        if isinstance(t, (int, float)) and not isinstance(t, bool) and float(t) <= 0.0:
            # temperature 0 is greedy: the engine reads temperature=0 as that whatever else the line says, and no other
            # sampler key goes (with only a config's top_p the engine took its sampled path: not deterministic) - but
            # the penalties do: they change the logits greedy picks from (#273: a greedy answer's loops)
            return " temperature=0" + penalty_keys + think + stop_key + bias_key
        if isinstance(t, (int, float)) and float(t) > 0.0:
            keys += f" temperature={float(t)!r}"
        tp = sampling.get("top_p")
        if isinstance(tp, (int, float)) and float(tp) < 1.0:
            keys += f" top_p={float(tp)!r}"
        tk = sampling.get("top_k")
        if isinstance(tk, int) and not isinstance(tk, bool) and tk >= 0:
            keys += f" top_k={min(tk, TOP_K_MAX)}"           # (0: no top-k cut)
        mp = sampling.get("min_p")
        if isinstance(mp, (int, float)) and 0.0 < float(mp) <= 1.0:
            keys += f" min_p={float(mp)!r}"
        keys += penalty_keys
        seed = sampling.get("seed")
        if isinstance(seed, int) and seed > 0:
            keys += f" seed={seed}"
        keys += think + stop_key
        return keys + bias_key


    @staticmethod
    def penalty_keys(sampling: dict) -> str:
        """The repetition / frequency / presence penalties (llama.cpp's repeat_penalty and repeat_last_n are read as
        repetition_penalty and penalty_last_n): only the ones that change something, and their window with them.  ""
        when none does - the GEN line is then the one it was without them.  The window as llama.cpp's: none given = the
        last 64 tokens, 0 = no penalties, -1 = the whole context - the engines count at most PENALTY_WINDOW_MAX."""
        keys = ""
        pln = sampling.get("penalty_last_n")
        if isinstance(pln, int) and not isinstance(pln, bool) and pln == 0:
            return keys
        rp = sampling.get("repetition_penalty")
        rp_on = isinstance(rp, (int, float)) and float(rp) != 1.0
        pf = sampling.get("frequency_penalty")
        pf_on = isinstance(pf, (int, float)) and float(pf) != 0.0
        pp = sampling.get("presence_penalty")
        pp_on = isinstance(pp, (int, float)) and float(pp) != 0.0
        if rp_on:
            keys += f" penalty_repeat={float(rp)!r}"
        if pf_on:
            keys += f" penalty_freq={float(pf)!r}"
        if pp_on:
            keys += f" penalty_present={float(pp)!r}"
        if rp_on or pf_on or pp_on:
            # a penalty without a window counts over nothing: the engine's default is the last 64 tokens
            if isinstance(pln, int) and not isinstance(pln, bool) and pln > 0:
                keys += f" penalty_last_n={pln}"
            elif pln == -1 and not isinstance(pln, bool):
                keys += f" penalty_last_n={PENALTY_WINDOW_MAX}"
            else:
                keys += " penalty_last_n=64"
        return keys

    def _lora_command(self, command):
        if self.info.get("live_lora") != 1:
            raise EngineDied("the engine does not support live LoRA")
        try:
            if self.multi:
                self._multi_command(command)
                line = self._lora_replies.get(timeout=request_timeout())
            else:
                self.proc.stdin.write(command + "\n")
                self.proc.stdin.flush()
                line = self.lines.get(timeout=request_timeout())
        except (OSError, queue.Empty):
            self._end("the engine did not answer a LoRA command")
            raise EngineDied("the engine did not answer a LoRA command") from None
        if line and line.startswith("LORA_ERR "):
            print("[tintero] LoRA validation: " + line[9:].strip(), flush=True)
            raise ValueError("the engine rejected the LoRA file or could not allocate its weights")
        if not line or not line.startswith("LORA_OK "):
            self._end("invalid LoRA reply from the engine")
            raise EngineDied("invalid LoRA reply from the engine")

    def encode_image(self, command, source, out, cancel=None):
        """Ask the internal CUDA encoder to write an SVE1 file. Paths may contain spaces only if quoted by the engine parser, so the server writes them without spaces."""
        line_out = f"{command} {source} {out}"
        try:
            if self.multi:
                self._multi_command(line_out)
                line = self._lora_replies.get(timeout=request_timeout())
            else:
                self.proc.stdin.write(line_out + "\n")
                self.proc.stdin.flush()
                line = self.lines.get(timeout=request_timeout())
        except (OSError, queue.Empty):
            self._end("the engine did not answer an image encode")
            raise EngineDied("the engine did not answer an image encode") from None
        if cancel is not None and cancel.is_set():
            raise MediaCancelled("image preparation was cancelled")
        if not line or not str(line).startswith("OK "):
            raise ValueError("the image could not be read: " +
                             (str(line)[4:] if line and str(line).startswith("ERR ") else "invalid reply from the vision encoder"))
        return str(line)

    def ensure_lora(self, adapter):
        with self._lora_lock:
            if adapter.generation not in self._loaded_loras:
                spec = f"{adapter.path}:{adapter.scale}"
                self._lora_command(f"LORA_LOAD {adapter.generation} {spec.encode('utf-8').hex()}")
                self._loaded_loras.add(adapter.generation)

    @staticmethod
    def grammar_keys(sampling: dict) -> str:
        schema_json = sampling.get("_json_schema")
        if not isinstance(schema_json, str) or not schema_json:
            return ""
        keys = " json_schema=" + schema_json.encode("utf-8").hex()
        if sampling.get("_grammar_in_think"):
            keys += " grammar_in_think=1"
        ts = sampling.get("_grammar_think_start")
        if isinstance(ts, int) and ts >= 0:
            keys += f" grammar_think_start={ts}"
        te = sampling.get("_grammar_think_end")
        if isinstance(te, int) and te >= 0:
            keys += f" grammar_think_end={te}"
        return keys

    def release_lora(self, generation):
        with self._lora_lock:
            if generation in self._loaded_loras and self.alive():
                self._lora_command(f"LORA_UNLOAD {generation}")
                self._loaded_loras.remove(generation)

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        """Yields token ids, and None as a heartbeat every 10 s while the engine is quiet (reading a long prompt):
        the HTTP layer turns it into an SSE comment, which keeps clients' watchdogs calm and notices a client that
        has gone.  A consumer that stops early (or `cancel`) makes the engine STOP, so it does not run to max_new."""
        if self.multi:
            yield from self._generate_multi(ids, max_new, sampling, cancel, embeddings)
            return
        ends0 = self._asked_end()                         # (_ended_itself: what the server asked of the engine)
        self.progress = None
        self.prefill_tok_s_mean = None
        # an image request takes the same sampling keys as text (#75: it used to decode greedily whatever was asked)
        keys = self.sampling_keys(sampling or {}, ik2=is_ik2(self))
        adapter = (sampling or {}).get("_live_lora")
        if isinstance(adapter, Adapter):
            self.ensure_lora(adapter)
            keys += f" lora_generation={adapter.generation}"
        ablate = (sampling or {}).get("ablate")
        if isinstance(ablate, bool) and has_request_ablation(self):
            keys += f" ablate={int(ablate)}"
        if has_json_grammar(self):
            keys += self.grammar_keys(sampling or {})
        system = (sampling or {}).get("_qwen4_system")
        mk_req = (sampling or {}).get("_mongrel_kv")
        if mk_req is not None:
            keys += " " + " ".join(mk_req.engine_gen_keys())
        else:
            cs = (sampling or {}).get("cache_salt")
            if isinstance(cs, str) and cs:
                esc = mongrelkv_api.escape_untrusted_cache_salt(cs)
                if esc and not any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in esc):
                    keys += f" cache_salt={esc}"
            if not embeddings and isinstance(system, Qwen4SystemPrefix) and self.info.get("system_prefix"):
                keys += f" system_prefix={system.tokens}:{system.template_id}"
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        try:
            turn_mark("gen_start")
            if prompt_memo_on() and not (self._managed_batch or getattr(self, "_batch_grant", None)):
                self.proc.stdin.write(f"{head} {join_ids_memo(self.__dict__.setdefault('_join_memo', {}), ids)}\n")
            else:
                self.proc.stdin.write(f"{head} {','.join(str(int(t)) for t in ids)}\n")
            turn_mark("gen_written")
            self.proc.stdin.flush()
            turn_mark("gen_flushed")
        except OSError:                                  # the pipe is gone: the engine died (not the client)
            raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
        done = False
        heard, stall = time.monotonic(), {}               # the last line's time; the stall watchdog's samples
        try:
            while True:
                try:
                    line = self.lines.get(timeout=10)
                except queue.Empty:
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True                   # no STOP and no drain: nothing is listening
                            self._end(why)
                            raise EngineDied(why)
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = time.monotonic()
                stall.clear()
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    if TURN_TRACE and "gen_start" in TURN and "first_t" not in TURN:
                        turn_mark("first_t")
                        turn_print(len(ids))
                    yield engine_token(line[2:])
                elif line.startswith("PP "):
                    f = line.split()
                    if len(f) >= 3 and f[1].isdigit() and f[2].isdigit():
                        # (read, total, reuse, ms): prompt progress, one per chunk: also a heartbeat (the
                        # lines reset the 10 s wait, so without this a long prompt would send no keep-alives at all).
                        # `reuse` (engines that print the field): what the conversation cache already held,
                        # `ms` the prompt read's own clock - both go to the stream's prompt_progress
                        self.progress = (int(f[1]), int(f[2]),
                                         int(f[5]) if len(f) >= 6 and f[5].isdigit() else 0,
                                         float(f[3]) if len(f) >= 4 else 0.0)
                        self.prefill_tok_s_mean = float(f[4]) if len(f) >= 5 else None
                    if cancel.is_set():                   # lines reset the 10 s wait, so without this a long prompt
                        return                            # would send no keep-alives at all)
                    yield None
                elif line.startswith("NOTE "):                # what happens to the kept conversations
                    print("[tintero] " + line[5:].strip(), flush=True)
                elif line.startswith("DONE"):
                    self._parse_done(line)
                    done = True
                    self._ended_itself(cancel, ends0)
                    return
                elif line.startswith("ERR"):
                    done = True
                    self._done_after_err()        # (an engine may end the request with a DONE after it)
                    raise ValueError(line[4:].strip())
        finally:
            if not done:                                  # the consumer stopped early: stop the engine, drain to DONE
                if self.can_stop:
                    try:
                        self.proc.stdin.write("STOP\n")
                        self.proc.stdin.flush()
                    except OSError:
                        pass
                # Not bounded like the multi one: one conversation shares one line queue, so going on before this
                # request's DONE handed its lines (T ... DONE) to the next request, and every request after it read
                # the one before's answer (a request cancelled 70 s into a long prompt: the engine looks
                # at STOP between the prompt's chunks, and a 32K chunk deep in a long context takes over a minute).
                # The engine is busy with it either way, so the drain waits; only a stuck engine (the stall watchdog,
                # MAYA_ENGINE_STALL_S) ends it.  DRAIN_S is when it says so.
                t0 = heard = time.monotonic()
                said, stall = False, {}
                while True:
                    try:
                        line, quiet = self.lines.get(timeout=5), False
                    except queue.Empty:
                        line, quiet = None, True
                    # (looked at on every line too: a prompt's progress lines go on while its chunk is read)
                    if not said and time.monotonic() - t0 >= DRAIN_S:
                        said = True
                        print(f"[tintero] stopped, and the engine has not said the request ended after {DRAIN_S:.0f} s "
                              "(TINTERO_DRAIN_S) - it is still working on it (a long prompt is stopped between its "
                              "chunks); waiting for it", flush=True)
                    if quiet:
                        why = self._stall_check(heard, stall) if ENGINE_STALL_S > 0 else None
                        if why:
                            self._end(why)
                            break
                        continue
                    heard = time.monotonic()
                    stall.clear()
                    if line is None:
                        self.lines.put(None)                # (the engine is gone: the next reader hears it too)
                        break
                    if line.startswith("ERR"):
                        self._done_after_err()
                        break
                    if line.startswith("DONE"):
                        self._parse_done(line)
                        if said:
                            print(f"[tintero] the stopped request ended after {heard - t0:.0f} s", flush=True)
                        break

    # How long, after an ERR, the reader waits for the DONE that may follow it: an engine that prints one does so right
    # after (in the same flush), and some errors have none - so a short wait, not DRAIN_S.
    ERR_DONE_S = 0.5

    def _done_after_err(self):
        """After an ERR (single stream): take the DONE the engine may print after it, so the next request does not read
        that stale DONE as its own end (it returned an empty answer).  STAT / NOTE lines meanwhile are handled; the
        wait ends at another line, at the engine's end or after ERR_DONE_S."""
        end = time.monotonic() + self.ERR_DONE_S
        while True:
            try:
                line = self.lines.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                return
            if line is None:
                self.lines.put(None)
                return
            if line.startswith("DONE"):
                return
            if line.startswith("NOTE "):
                print("[tintero] " + line[5:].strip(), flush=True)
            else:
                return                                  # (not this request's end: dropped, as before)

    def wrap(self):
        """The server is stopping: a request still thinking closes its reasoning at the next token and answers."""
        self._ask_end()
        try:
            self.proc.stdin.write("WRAP\n")
            self.proc.stdin.flush()
        except OSError:
            pass

    def _multi_command(self, command):
        # GEN lines can exceed PIPE_BUF. Keep them whole when several HTTP workers share stdin.
        with self._stdin_lock:
            self.proc.stdin.write(command + "\n")
            self.proc.stdin.flush()

    def _generate_multi(self, ids, max_new, sampling, cancel, embeddings=None):
        """generate() on an engine that runs several conversations: this request's GEN carries rid=<id>, its lines come
        back through its own queue (_route), and STOP <id> ends it alone."""
        if (sampling or {}).get("_mongrel_kv") is not None:
            raise mongrelkv_api.MongrelKVRequestError(
                "unsupported_architecture",
                "MongrelKV requires single-slot engine mode (multi-slot --parallel is unsupported)",
            )
        if (sampling or {}).get("cache_salt"):
            raise mongrelkv_api.MongrelKVRequestError(
                "unsupported_architecture",
                "cache_salt requires single-slot engine mode (multi-slot --parallel is unsupported)",
            )
        adapter = (sampling or {}).get("_live_lora")
        if isinstance(adapter, Adapter):
            self.ensure_lora(adapter)
        rid = next(self._rids)
        ends0 = self._asked_end()                         # (_ended_itself: what the server asked of the engine)
        q: queue.Queue = queue.Queue()
        with self._routes_lock:
            self._routes[rid] = q
        self.progress = None
        self.prefill_tok_s_mean = None
        keys = self.sampling_keys(sampling or {}, ik2=is_ik2(self))
        if isinstance(adapter, Adapter):
            keys += f" lora_generation={adapter.generation}"
        ablate = (sampling or {}).get("ablate")
        if isinstance(ablate, bool) and has_request_ablation(self):
            keys += f" ablate={int(ablate)}"
        if has_json_grammar(self):
            keys += self.grammar_keys(sampling or {})
        keys += f" rid={rid}"
        head = f"GENI {int(max_new)}{keys} {embeddings}" if embeddings else f"GEN {int(max_new)}{keys}"
        done = False
        try:
            try:
                self._multi_command(f"{head} {','.join(str(int(t)) for t in ids)}")
            except OSError:
                raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})") from None
            heard, stall = time.monotonic(), {}
            # how long a wait before the checks (the engine-wide stall watchdog, this request's own quiet): 10 s, or
            # less when MAYA_REQUEST_QUIET_S is set low (so a test - or a tuned server - sees it in its own time)
            poll_s = 10.0 if REQUEST_QUIET_S <= 0 else min(10.0, max(0.2, REQUEST_QUIET_S / 2))
            # the wait goes in short steps, so a client gone away (cancel) sends this request's STOP at once: a long
            # one-piece prompt read writes no line of it until it ends, and the STOP then waited for poll_s - while
            # the next request (often the same conversation sent again) was placed beside the stopped one, in another
            # conversation, and read its prompt from the shared start.  The checks below keep poll_s.
            step, waited_from = min(poll_s, CANCEL_POLL_S), time.monotonic()
            while True:
                try:
                    line = q.get(timeout=step)
                except queue.Empty:
                    if time.monotonic() - waited_from < poll_s and not cancel.is_set():
                        continue
                    waited_from = time.monotonic()
                    if cancel.is_set():
                        return
                    if ENGINE_STALL_S > 0:
                        why = self._stall_check(heard, stall)
                        if why:
                            done = True
                            self._end(why)
                            raise EngineDied(why)
                    quiet = time.monotonic() - heard
                    if REQUEST_QUIET_S > 0 and quiet >= REQUEST_QUIET_S:
                        # The engine is alive (the other requests' lines reach them), so silence for this rid is this
                        # request's loss: end it here rather than hold the FIFO place for a line that is not coming.
                        print(f"[tintero] request {rid}: the engine has said nothing of it for {quiet:.0f} s - stopping it "
                              f"and giving its place in the queue back (TINTERO_REQUEST_QUIET_S={REQUEST_QUIET_S:.0f})",
                              flush=True)
                        try:
                            self._multi_command(f"STOP {rid}")
                        except OSError:
                            pass
                        done = True                        # nothing of its own to drain: later lines are dropped
                        raise ValueError(f"the engine never answered this request ({quiet:.0f} s without a line of "
                                         "its own); it was stopped")
                    yield None
                    continue
                if line is None:
                    done = True
                    raise EngineDied(f"the engine stopped unexpectedly (exit code {self.exit_code()})")
                heard = waited_from = time.monotonic()
                stall.clear()
                f = line.split()
                if line.startswith("T "):
                    if cancel.is_set():
                        return
                    yield engine_token(f[2])
                elif line.startswith("PP "):
                    if len(f) >= 4 and f[2].isdigit() and f[3].isdigit():
                        self.progress = (int(f[2]), int(f[3]),
                                         int(f[6]) if len(f) >= 7 and f[6].isdigit() else 0,
                                         float(f[4]) if len(f) >= 5 else 0.0)
                        self.prefill_tok_s_mean = float(f[5]) if len(f) >= 6 else None
                    if cancel.is_set():
                        return
                    yield None
                elif line.startswith("DONE "):
                    self._parse_done("DONE " + line.split(None, 2)[2])
                    done = True
                    self._ended_itself(cancel, ends0)
                    return
                elif line.startswith("ERR "):
                    done = True
                    raise ValueError(line.split(None, 2)[2].strip() if len(f) > 2 else "engine error")
        finally:
            if not done:                                  # the consumer stopped early: stop this request, drain it
                try:
                    self._multi_command(f"STOP {rid}")
                except OSError:
                    pass
                # The drain is bounded: an engine that does not honour the STOP (or whose DONE for this rid was
                # already dropped) left this loop waiting for a line that never came, holding the request's place in
                # the FIFO for ever.  Past DRAIN_S: say so, drop the route, and let the next request run.
                end = time.monotonic() + DRAIN_S
                while True:
                    try:
                        line = q.get(timeout=max(0.05, end - time.monotonic()))
                    except queue.Empty:
                        print(f"[tintero] request {rid}: stopped, and the engine did not say it had ended within "
                              f"{DRAIN_S:.0f} s (TINTERO_DRAIN_S) - going on; the engine may still be writing it",
                              flush=True)
                        break
                    if line is None or line.startswith("ERR "):
                        break
                    if line.startswith("DONE "):
                        self._parse_done("DONE " + line.split(None, 2)[2])
                        break
            with self._routes_lock:
                if self._routes.get(rid) is q:                # (a restarted engine's table may hold another one)
                    del self._routes[rid]

    def stop(self):
        """End the request in flight at its next step (its answer is cut there)."""
        self._ask_end()
        if self.can_stop:
            try:
                if self.multi:
                    self._multi_command("STOP")
                    return
                self.proc.stdin.write("STOP\n")
                self.proc.stdin.flush()
            except OSError:
                pass

    def close(self):
        """QUIT, then wait for the engine to end: it gets TINTERO_ENGINE_QUIT_S seconds (50; llama-swap's
        unloadTimeout should exceed it)."""
        wait = float(os.environ.get("MAYA_ENGINE_QUIT_S", "50") or 50)
        if self._supervisor:
            self._supervisor.draining(self.proc)
        self._ask_end()
        if self.proc.poll() is not None:
            return
        try:
            if self.multi:
                self._multi_command("STOP\nQUIT" if self.can_stop else "QUIT")
            else:
                if self.can_stop:                           # a request in flight ends at its next step first: QUIT
                    self.proc.stdin.write("STOP\n")         # alone lets it run to max_tokens before the engine ends
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
            self.proc.stdin.close()  # Let the native stdin reader reach EOF before waiting for exit.
            end = time.monotonic() + wait
            src = getattr(self, "lines", None)          # after start-up the pump thread owns stdout: read its queue
            while self.proc.poll() is None and time.monotonic() < end:
                if src is not None:
                    try:
                        line = src.get(timeout=max(0.1, min(1.0, end - time.monotonic())))
                    except queue.Empty:
                        continue
                else:
                    line = self.proc.stdout.readline()
                if not line:
                    break
                if line.startswith("NOTE "):
                    print("[tintero] " + line[5:].strip(), flush=True)
            self.proc.wait(timeout=max(0.1, end - time.monotonic()))
        except Exception:
            print(f"[tintero] the engine did not end within {wait:.0f} s: stopped", flush=True)
            self.proc.kill()


class MediaCancelled(ValueError):
    """The request ended during media preparation."""


def check_media_cancel(cancel):
    if cancel is not None and cancel.is_set():
        raise MediaCancelled("image preparation was cancelled")


class Vision:
    """The resident image encoder: `maya-vision` (llama.cpp mtmd + the mmproj file) reads `ENC <image> <out>`
    and `VID <video> <out>` lines and writes each picture's embeddings (a video: one record per frame); results
    are cached by the source's hash, so a conversation that sends the same picture again (every turn, with most
    clients) encodes it once.

    """

    def __init__(self, cfg: dict, log=None, env: dict | None = None, engine_model: Path | None = None,
                 start: bool = True):
        """start=False (start_unloaded): the encoder process starts with the model (load), or with the first image."""
        self.internal = cfg.get("encoder") == "internal"
        self.engine = None
        exe = cfg.get("exe") or ""
        args = [self.local_path(exe, program=True) if exe else "", "--mmproj", self.local_path(cfg["mmproj"]),
                "--model", self.local_path(cfg["model"])]
        if cfg.get("gpu"):
            args.append("--gpu")
        if cfg.get("threads"):
            args += ["--threads", str(cfg["threads"])]
        if cfg.get("max_tokens"):
            args += ["--max-tokens", str(cfg["max_tokens"])]
        if cfg.get("no_flash_attn"):   # the encoder on a GPU: full-precision attention
            args.append("--no-flash-attn")
        self.args, self.log, self.env = args, log, env
        self.engine_model = engine_model
        try:
            self.projections = ProjectionCache.from_config(vision_config(cfg.get("cache"), env))
        except OSError as e:
            if isinstance(env, WorkerEnvironment):
                raise ValueError("cannot initialize the private vision cache") from None
            print(f"[tintero] persistent vision cache unavailable: {e}", flush=True)
            self.projections = None
        self._workdir = tempfile.TemporaryDirectory(prefix="tintero-vision-", ignore_cleanup_errors=True)
        self.dir = Path(self._workdir.name)
        self.proc = None
        self.lock = threading.RLock()
        self.shutdown = threading.Event()
        self.cache: dict[str, tuple[Path, int | list[int]]] = {}
        self.ready_line = ""
        self.projection_id, self.projection_width = None, 0
        if self.internal:
            self.ready_line = "READY 2048"
            self.projection_width = 2048
            return
        if not start:
            return
        try:
            self._start()
        except BaseException:
            self._workdir.cleanup()
            raise

    @staticmethod
    def local_path(value: str, program: bool = False) -> str:
        """The encoder runs in its work directory, so the config's relative paths are made absolute here (a bare
        program name stays a PATH lookup). On Windows a preset's `build-vision/bin/tintero-vision` is the .exe."""
        if not value or program and not os.path.dirname(value):
            return value
        path = Path(value)
        if program and os.name == "nt" and not path.suffix and path.with_suffix(".exe").is_file():
            path = path.with_suffix(".exe")
        return str(path.absolute())

    @property
    def loaded(self) -> bool:
        return self.engine is not None if self.internal else self.proc is not None

    def bind_engine(self, engine):
        """Use the CUDA engine's internal encoder instead of a tintero-vision process."""
        self.engine = engine
        self.ready_line = "READY 2048"
        self.projection_width = 2048
        if self.projections is not None:
            try:
                identity, self.projection_assets = projection_identity(
                    [engine.spawn[0], "--mmproj", self.args[2], "--model", self.args[4]],
                    self.env, self.engine_model, lambda: None)
                self.projection_id = identity
            except OSError as e:
                print(f"[tintero] persistent vision cache unavailable: {e}", flush=True)

    def start_encoder(self):
        """Start the encoder now (the model loads), unless it runs.  The embeddings already made stay cached."""
        if self.internal:
            return
        with self.lock:
            if self.proc is None:
                self._start()

    def stop_encoder(self):
        """End the encoder with the model (idle unload): its GPU memory and RAM come back.  An image encode holds the
        whole FIFO, so none runs now; the next load or the next image starts it again."""
        with self.lock:
            self._stop(graceful=True)

    def _check_cancel(self, cancel):
        check_media_cancel(self.shutdown)
        check_media_cancel(cancel)

    def _projection_assets_match(self):
        try:
            return all(file_stamp(path.stat()) == stamp for path, stamp in self.projection_assets.items())
        except OSError:
            return False

    def _start(self, cancel=None):
        self._check_cancel(cancel)
        env = self.env
        self.projection_id, self.projection_width = None, 0
        identity = None
        if self.projections is not None:
            env = dict(os.environ if env is None else env)
            try:
                identity, self.projection_assets = projection_identity(
                    self.args, env, self.engine_model, lambda: self._check_cancel(cancel))
            except OSError as e:
                print(f"[tintero] persistent vision cache unavailable: {e}", flush=True)
        self._check_cancel(cancel)
        self.proc = subprocess.Popen(self.args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=self.log or subprocess.DEVNULL, text=True, encoding="utf-8",
                                     bufsize=1, env=env, cwd=self.dir, start_new_session=os.name != "nt")
        # A pipe can hold half a line indefinitely. Each process owns its reader and replies.
        stdout, replies = self.proc.stdout, queue.Queue()

        def read():
            try:
                for line in stdout:
                    replies.put(line.strip())
            except (OSError, UnicodeError):
                pass
            finally:
                replies.put("")

        self.replies = replies
        self.reader = threading.Thread(target=read, name="vision-stdout", daemon=True)
        self.reader.start()
        line = self._reply(cancel)
        if not line.startswith("READY"):
            self._stop()
            raise RuntimeError("the vision encoder did not start: " + line.strip())
        self.ready_line = line
        if identity is not None and self._projection_assets_match():
            fields = line.split()
            if len(fields) >= 2 and fields[1].isascii() and fields[1].isdigit() and len(fields[1]) <= 10:
                self.projection_width = int(fields[1])
                self.projection_id = identity if self.projection_width > 0 else None

    def _reply(self, cancel):
        while True:
            if self.shutdown.is_set() or (cancel is not None and cancel.is_set()):
                self._stop()
                raise MediaCancelled("image preparation was cancelled")
            try:
                return self.replies.get(timeout=0.05)
            except queue.Empty:
                continue

    def _stop(self, graceful=False):
        proc = self.proc
        if proc is None:
            return
        if graceful:
            try:
                proc.stdin.write("QUIT\n")
                proc.stdin.flush()
                proc.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                graceful = False
        if not graceful:
            # Video decoding can start ffmpeg. Stop it too before removing files or giving the FIFO back.
            if os.name == "nt":
                with contextlib.suppress(OSError, subprocess.TimeoutExpired):
                    subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], timeout=10,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
            proc.kill()
        proc.wait()
        self.reader.join()
        with contextlib.suppress(OSError):
            proc.stdin.close()
        proc.stdout.close()
        self.proc = None

    def _ensure_encoder(self, cancel):
        self._check_cancel(cancel)
        if self.proc is None:
            try:
                self._start(cancel)
            except (OSError, RuntimeError) as e:
                raise EngineDied("the vision encoder could not restart") from e

    def _encode(self, command, source, out, kind, cancel):
        if self.internal:
            if self.engine is None:
                raise ValueError("the internal vision encoder needs a started engine")
            return self.engine.encode_image(command, source.resolve(), out.resolve(), cancel)
        self._ensure_encoder(cancel)
        try:
            # Bare names in the encoder's work directory: a Windows %TEMP% can hold spaces or non-ASCII letters,
            # which the line's last-space split and the encoder's fopen do not survive.
            self.proc.stdin.write(f"{command} {source.name} {out.name}\n")
            self.proc.stdin.flush()
            line = self._reply(cancel)
        except OSError:
            line = ""
        if not line:
            self._stop()
            raise ValueError(f"the {kind} could not be read: the vision encoder stopped")
        check_media_cancel(cancel)
        if not line.startswith("OK "):
            raise ValueError(f"the {kind} could not be read: " +
                             (line[4:] if line.startswith("ERR ") else "invalid reply from the vision encoder"))
        return line

    def _remember(self, key, out, counts):
        self.cache[key] = (out, counts)
        if len(self.cache) > 64:
            self.cache.pop(next(iter(self.cache)))[0].unlink(missing_ok=True)
        return self.cache[key]

    @staticmethod
    def check_source(source):
        if not isinstance(source, str) or not source:
            raise ValueError("an image or video needs a source")
        if source.startswith("data:"):
            data = source.partition(",")[2]
            if not data:
                raise ValueError("an image or video data URL needs data")
            try:
                base64.b64decode(data)
            except ValueError as e:
                raise ValueError("an image or video data URL has invalid base64") from e
        elif source.startswith(("http://", "https://")):
            if not urlsplit(source).hostname:
                raise ValueError("an image or video URL needs a host")
        elif not os.path.isfile(source[7:] if source.startswith("file://") else source):
            raise ValueError("an image or video must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def open_url(source):
        req = urllib.request.Request(source, headers={"User-Agent": "tintero"})
        return urllib.request.urlopen(req, timeout=60)

    @staticmethod
    def load(source: str) -> bytes:
        if source.startswith("data:"):
            return base64.b64decode(source.split(",", 1)[1])
        if source.startswith(("http://", "https://")):
            with Vision.open_url(source) as r:
                return r.read()
        path = source[7:] if source.startswith("file://") else source
        if path and os.path.isfile(path):
            return Path(path).read_bytes()
        raise ValueError("an image must be a data: URL, an http(s) URL or a local file path")

    @staticmethod
    def normalize(data: bytes) -> bytes:
        """The formats maya-vision's decoder (stb_image) reads pass through; anything else is converted to PNG."""
        if data[:3] == b"\xff\xd8\xff" or data[:8] == b"\x89PNG\r\n\x1a\n" or data[:2] == b"BM" or \
                data[:6] in (b"GIF87a", b"GIF89a"):
            return data
        try:
            import io
            from PIL import Image
        except ImportError:
            raise ValueError("this image format needs Pillow (python -m pip install pillow); JPEG, PNG, BMP and "
                             "GIF work without it") from None
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
        except Exception as e:
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA", "P") and "transparency" in im.info or im.mode in ("RGBA", "LA"):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))   # transparent areas become white, not black
            bg.paste(im, mask=im.split()[-1])
            im = bg
        elif im.mode != "RGB":
            im = im.convert("RGB")
        out = io.BytesIO()
        im.save(out, format="PNG")
        return out.getvalue()

    def encode(self, source: str, cancel=None) -> tuple[Path, int]:
        """-> (embeddings file, number of image tokens)."""
        self._check_cancel(cancel)
        original = self.load(source)
        self._check_cancel(cancel)
        data = self.normalize(original)
        with self.lock:
            def check_cancel():
                self._check_cancel(cancel)

            check_cancel()
            if self.projections is not None:
                self._ensure_encoder(cancel)
            persistent = (self.projections is not None and self.projection_id is not None
                          and self._projection_assets_match())
            key = image_key(self.projection_id, original, data) if persistent else hashlib.sha256(data).hexdigest()
            if key in self.cache:
                return self.cache[key]
            img, out = self.dir / f"{key}.img", self.dir / f"{key}.sve"
            try:
                if persistent:
                    tokens = self.projections.restore(key, out, self.projection_width, check_cancel)
                    check_cancel()
                    if tokens is not None:
                        return self._remember(key, out, tokens)
                img.write_bytes(data)
                line = self._encode("ENC", img, out, "image", cancel)
                tokens = int(line.split()[1])
                if persistent and self._projection_assets_match():
                    self.projections.store(key, out, tokens, self.projection_width, check_cancel)
                check_cancel()
                return self._remember(key, out, tokens)
            finally:
                img.unlink(missing_ok=True)
                if key not in self.cache:
                    out.unlink(missing_ok=True)

    VIDEO_FPS = 4.0                                        # (llama.cpp's mtmd default: the frames a second it reads)

    @staticmethod
    def video_container(data: bytes) -> str | None:
        """The container a video's first bytes name - MP4 / MOV, WebM / MKV or AVI - else None.  Only those reach
        ffmpeg: anything else (a playlist is text) could make it open other files or URLs while it reads."""
        if data[4:8] in (b"ftyp", b"moov", b"mdat", b"wide", b"free", b"skip"):
            return "mp4"
        if data[:4] == b"\x1a\x45\xdf\xa3":
            return "webm"
        if data[:4] == b"RIFF" and data[8:12] == b"AVI ":
            return "avi"
        return None

    @staticmethod
    def video_seconds(path: Path, cancel=None) -> float | None:
        """A video file's duration by ffprobe (files only - no other protocol), None when it does not say."""
        try:
            with subprocess.Popen(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-show_entries",
                                   "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True) as probe:
                deadline = time.monotonic() + 30
                try:
                    while True:
                        check_media_cancel(cancel)
                        left = deadline - time.monotonic()
                        if left <= 0:
                            return None
                        try:
                            out, _ = probe.communicate(timeout=min(left, 0.1))
                            return float(out.strip().splitlines()[0]) if probe.returncode == 0 and out.strip() else None
                        except subprocess.TimeoutExpired:
                            continue
                finally:
                    if probe.poll() is None:
                        probe.kill()
                        probe.communicate()
        except MediaCancelled:
            raise
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def encode_video(self, source: str, cancel=None) -> tuple[Path, list[int]]:
        """-> (embeddings file, the frames' token counts), one SVE1 record per frame."""
        if not (shutil.which("ffmpeg") and shutil.which("ffprobe")):
            raise ValueError("videos need ffmpeg and ffprobe on this PC (Linux: sudo apt install ffmpeg; Windows: winget "
                             "install Gyan.FFmpeg; macOS: brew install ffmpeg), then restart Tintero")
        data = self.load(source)
        if self.video_container(data) is None:
            raise ValueError("this video's format is not one Tintero reads: send MP4, MOV, WebM, MKV or AVI")
        key = "video-" + hashlib.sha256(data).hexdigest()
        with self.lock:
            if key in self.cache:
                return self.cache[key]
            vid, out = self.dir / f"{key}.vid", self.dir / f"{key}.sve"
            try:
                vid.write_bytes(data)
                # Refuse a video that would exceed the frame limit before decoding it.
                limit = max(1, int(os.environ.get("MAYA_VIDEO_MAX_FRAMES", "240") or 240))
                seconds = self.video_seconds(vid, cancel)
                if seconds is not None and seconds * self.VIDEO_FPS > limit:
                    raise ValueError(f"the video is {seconds:.0f} s long: {seconds * self.VIDEO_FPS:.0f} frames at "
                                     f"{self.VIDEO_FPS:g} a second, more than the {limit} Tintero reads "
                                     "(TINTERO_VIDEO_MAX_FRAMES sets it; every frame takes an image's share of the context)")
                self._encode("VID", vid, out, "video", cancel)
                # Each frame has its own SVE1 record.
                counts = []
                with open(out, "rb") as f:
                    while hdr := f.read(20):
                        check_media_cancel(cancel)
                        magic, n, _, _, n_embd = struct.unpack("<5i", hdr)
                        if magic != 0x31455653 or n_embd <= 0:
                            raise ValueError("not an SVE1 embeddings file")
                        counts.append(n)
                        f.seek(n * n_embd * 4, 1)
                return self._remember(key, out, counts)
            finally:
                vid.unlink(missing_ok=True)
                if key not in self.cache:
                    out.unlink(missing_ok=True)

    def close(self):
        self.shutdown.set()
        if self.internal:
            return
        with self.lock:
            self._stop(graceful=True)


def engine_info_path(config_path: str | None) -> Path | None:
    """Where start_unloaded keeps the engine's last READY / INFO for this run config: a state directory
    ($XDG_STATE_HOME/tintero, ~/.local/state/tintero, %LOCALAPPDATA%\\tintero on Windows), one file per config."""
    if not config_path:
        return None
    if os.name == "nt" and os.environ.get("LOCALAPPDATA"):
        base = Path(os.environ["LOCALAPPDATA"]) / "tintero"
    else:
        base = Path(os.environ.get("XDG_STATE_HOME") or Path.home() / ".local" / "state") / "tintero"
    tag = hashlib.sha256(str(Path(config_path).resolve()).encode("utf-8")).hexdigest()[:16]
    return base / f"engine-info-{Path(config_path).stem}-{tag}.json"


def engine_info_key(engine) -> dict | None:
    """What an engine's INFO holds for: its command and its model file (path, size, mtime).  Another model, a rebuilt
    pack or other arguments make a saved INFO stale."""
    spawn = getattr(engine, "spawn", None)
    supervisor = getattr(engine, "_supervisor", None)
    if not spawn or (supervisor and supervisor.exclusive):
        return None
    exe, args, cwd, _, _ = spawn
    model = Path(cwd or ".") / getattr(engine, "model_path", "")
    try:
        st = model.stat()
    except OSError:
        return None
    return {"exe": str(exe), "args": [str(x) for x in args], "model": str(model.resolve()),
            "size": st.st_size, "mtime_ns": st.st_mtime_ns}


def read_engine_info(path: Path | None, key: dict | None) -> dict | None:
    """The saved READY / INFO when it still matches `key`, else None (missing, unreadable or stale)."""
    if path is None or key is None:
        return None
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get("key") != key or not isinstance(saved.get("info"), dict):
        return None
    return saved


def write_engine_info(path: Path | None, key: dict | None, engine) -> None:
    """Save a loaded engine's READY / INFO for the next start_unloaded start.  A cache that cannot be written is
    skipped: the next start shows empty fields until its first load."""
    if path is None or key is None:
        return
    saved = {"key": key, "max_context": int(getattr(engine, "max_context", 0) or 0),
             "multi": int(getattr(engine, "multi", 0) or 0), "info": dict(getattr(engine, "info", {}) or {})}
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_text(json.dumps(saved, indent=1), encoding="utf-8")
        os.replace(tmp, path)
    except OSError as e:
        print(f"[tintero] could not save the engine's info in {path}: {e}", flush=True)


def gguf_architecture(model_path: Path) -> str | None:
    """Read general.architecture from a GGUF header, or None if unavailable."""
    from gguf_reader import GGUFFile

    try:
        arch = GGUFFile(model_path).metadata.get("general.architecture")
    except (OSError, ValueError, EOFError, KeyError, IndexError, struct.error):
        return None
    return arch if isinstance(arch, str) and arch else None


def gguf_sampling_defaults(model_path: Path) -> tuple[dict, dict]:
    """Read architecture-aware fallback sampling defaults from a GGUF header."""
    from gguf_reader import GGUFFile

    try:
        md = GGUFFile(model_path).metadata
    except (OSError, ValueError, EOFError, KeyError, IndexError, struct.error):
        return {}, {}
    if md.get("general.architecture") != "qwen35":
        return {}, {}
    out: dict[str, object] = {}
    temp = md.get("general.sampling.temp")
    if isinstance(temp, (int, float)) and not isinstance(temp, bool) and temp >= 0:
        out["temperature"] = round(float(temp), 6)
    top_p = md.get("general.sampling.top_p")
    if isinstance(top_p, (int, float)) and not isinstance(top_p, bool) and 0 < top_p <= 1:
        out["top_p"] = round(float(top_p), 6)
    top_k = md.get("general.sampling.top_k")
    if isinstance(top_k, int) and not isinstance(top_k, bool) and 0 <= top_k <= TOP_K_MAX:
        out["top_k"] = top_k
    out.setdefault("temperature", 1.0)
    out.setdefault("top_p", 0.95)
    out.setdefault("top_k", 20)
    out["min_p"] = 0.0
    out["presence_penalty"] = 0.0
    out["repetition_penalty"] = 1.0
    tool_out = {"presence_penalty": 1.5}
    return out, tool_out


def trained_context(model_path: Path) -> int | None:
    """Read the declared context length from the configured GGUF's header."""
    from gguf_reader import GGUFFile

    try:
        metadata = GGUFFile(model_path).metadata
    except (OSError, ValueError, EOFError, KeyError, IndexError, struct.error):
        return None
    context = metadata.get(f"{metadata.get('general.architecture', '')}.context_length")
    return context if isinstance(context, int) and context > 0 else None


GGUF_QUANT = re.compile(r"(?:^|[-_.])((?:I?Q|TQ)\d(?:_[A-Z0-9]+)*|MXFP4|NVFP4|BF16|F16|F32)$", re.I)


def model_weights(model_path: Path) -> dict:
    """/metrics' engine `weights`, for the Monitor's Model card: the GGUF's name without its shard number, the
    quantization that name ends with (None when it names none) and the size of every shard (None when not found)."""
    name = re.sub(r"-\d{5}-of-\d{5}$", "", model_path.stem)
    quant = GGUF_QUANT.search(name)
    shards = [model_path] if name == model_path.stem else sorted(model_path.parent.glob(f"{glob.escape(name)}-*-of-*.gguf"))
    size = 0
    for shard in shards:
        try:
            size += shard.stat().st_size
        except OSError:
            pass
    return {"name": name, "quant": quant.group(1).upper() if quant else None, "bytes": size or None}


def gpu_list(cfg: dict) -> list[int]:
    """The config's "gpu": one card (2), or several for a layer split ([0, 2] or "0,2"), numbered as nvidia-smi
    numbers them; [] when it names none."""
    g = cfg.get("gpu")
    if g is None or g == "":
        return []
    items = g if isinstance(g, (list, tuple)) else str(g).split(",")
    return [int(str(x).strip()) for x in items if str(x).strip() != ""]


def engine_args(cfg: dict) -> list[str]:
    """Use the selected GPU count unless the config supplies an explicit engine count."""
    args = list(cfg["args"])
    gpu_count = len(gpu_list(cfg))
    if gpu_count > 1 and "--gpus" not in args:
        args += ["--gpus", str(gpu_count)]
    vision = cfg.get("vision") or {}
    if vision.get("encoder") == "internal" and vision.get("mmproj") and "--mmproj" not in args:
        args += ["--mmproj", vision["mmproj"]]
        if vision.get("max_tokens"):
            args += ["--vision-max-tokens", str(vision["max_tokens"])]
    return args


def _normalize_decision_entry(cfg: dict, raw: dict, label: str) -> dict:
    """Validate one decision-model config entry; ``label`` names it in errors."""
    model = raw.get("model")
    if not isinstance(model, str) or not model:
        raise ValueError(f"{label}.model must be a non-empty string")
    adapter = raw.get("adapter")
    if not isinstance(adapter, str) or not adapter:
        raise ValueError(f"{label}.adapter must be a non-empty string naming a registered adapter")
    from serve.systemone.registry import ADAPTERS
    if adapter not in ADAPTERS:
        known = ", ".join(sorted(ADAPTERS)) or "(none)"
        raise ValueError(f"{label}.adapter {adapter!r} is not registered; registered adapters: {known}")
    model_dir = raw.get("model_dir")
    if model_dir is not None and (not isinstance(model_dir, str) or not model_dir):
        raise ValueError(f"{label}.model_dir must be a non-empty string")
    args = raw.get("args")
    if args is not None and (not isinstance(args, list) or not all(isinstance(a, str) for a in args)):
        raise ValueError(f"{label}.args must be a list of strings")
    gguf = raw.get("gguf")
    if gguf is not None and (not isinstance(gguf, str) or not gguf):
        raise ValueError(f"{label}.gguf must be a non-empty string")
    out_args = list(args or [])
    if gguf and "--model" not in out_args:
        out_args.extend(["--model", gguf])
    if not out_args:
        raise ValueError(f"{label} needs args or gguf")
    if "--decision" not in out_args:
        out_args.append("--decision")
    for key in ("exe", "cwd", "log"):
        value = raw.get(key)
        if value is not None and (not isinstance(value, str) or not value):
            raise ValueError(f"{label}.{key} must be a non-empty string")
    model_sha256 = raw.get("model_sha256")
    if model_sha256 is not None:
        if not isinstance(model_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", model_sha256):
            raise ValueError(f"{label}.model_sha256 must be 64 hexadecimal characters")
        model_sha256 = model_sha256.lower()
    env = raw.get("env")
    if env is not None and not isinstance(env, dict):
        raise ValueError(f"{label}.env must be an object")
    timeout_s = raw.get("timeout_s")
    if timeout_s is not None:
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError(f"{label}.timeout_s must be a finite number > 0")
        timeout_s = float(timeout_s)
    max_requests = raw.get("max_requests", 16)
    if isinstance(max_requests, bool) or not isinstance(max_requests, int) or max_requests < 1:
        raise ValueError(f"{label}.max_requests must be a positive integer")
    restart_failures = raw.get("restart_failures", 3)
    if isinstance(restart_failures, bool) or not isinstance(restart_failures, int) or restart_failures < 1:
        raise ValueError(f"{label}.restart_failures must be a positive integer")
    restart_backoff_s = raw.get("restart_backoff_s", 30.0)
    if isinstance(restart_backoff_s, bool) or not isinstance(restart_backoff_s, (int, float)) \
            or not math.isfinite(restart_backoff_s) or restart_backoff_s <= 0:
        raise ValueError(f"{label}.restart_backoff_s must be a finite number > 0")
    restart_backoff_s = float(restart_backoff_s)
    start_timeout_s = raw.get("start_timeout_s", 120.0)
    if isinstance(start_timeout_s, bool) or not isinstance(start_timeout_s, (int, float)) \
            or not math.isfinite(start_timeout_s) or start_timeout_s <= 0:
        raise ValueError(f"{label}.start_timeout_s must be a finite number > 0")
    start_timeout_s = float(start_timeout_s)
    max_response_timeouts = raw.get("max_response_timeouts", 2)
    if isinstance(max_response_timeouts, bool) or not isinstance(max_response_timeouts, int) \
            or max_response_timeouts < 1:
        raise ValueError(f"{label}.max_response_timeouts must be a positive integer")
    limits = raw.get("limits")
    if limits is not None:
        from serve.systemone.limits import normalize_limits
        try:
            normalize_limits(limits)
        except ValueError as exc:
            raise ValueError(f"{label}.limits: {exc}") from None
    return {
        "model": model,
        "adapter": adapter,
        "model_dir": model_dir,
        "gguf": gguf,
        "args": out_args,
        "exe": raw.get("exe"),
        "cwd": raw.get("cwd"),
        "log": raw.get("log"),
        "gpu": raw.get("gpu"),
        "backend": raw.get("backend"),
        "env": env,
        "limits": limits,
        "model_sha256": model_sha256,
        "timeout_s": timeout_s,
        "max_requests": max_requests,
        "restart_failures": restart_failures,
        "restart_backoff_s": restart_backoff_s,
        "start_timeout_s": start_timeout_s,
        "max_response_timeouts": max_response_timeouts,
        "_label": label,
    }


def decision_config(cfg: dict) -> dict | None:
    """Validate and normalise the optional single ``"decision"`` block for System One.

    The decision model is configured separately from the generative model: the
    ``--decision`` flag is only ever added to this block's own engine args, never to
    the config's top-level ``args``.  For several decision models use the new
    ``"decisions"`` array instead (they are mutually exclusive).
    """
    raw = cfg.get("decision") if isinstance(cfg, dict) else None
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError('"decision" must be a JSON object')
    return _normalize_decision_entry(cfg, raw, "decision")


def decisions_config(cfg: dict) -> list[dict] | None:
    """Validate and normalise the additive ``"decisions"`` array of decision models.

    Each entry takes the same fields as ``decision`` (its own engine ``exe``,
    ``args``, ``env``, ``cwd``, adapter, model id, ``model_dir``, limits,
    ``start_timeout_s`` and ``max_requests``).  Model ids must be unique.  A
    config may contain ``decision`` or ``decisions``, never both.
    """
    if not isinstance(cfg, dict) or cfg.get("decisions") is None:
        return None
    if cfg.get("decision") is not None:
        raise ValueError('config must not contain both "decision" and "decisions"')
    raw = cfg["decisions"]
    if not isinstance(raw, list) or not raw:
        raise ValueError('"decisions" must be a non-empty JSON array')
    out: list[dict] = []
    seen: set[str] = set()
    for index, entry in enumerate(raw):
        label = f"decisions[{index}]"
        if not isinstance(entry, dict):
            raise ValueError(f"{label} must be a JSON object")
        normalized = _normalize_decision_entry(cfg, entry, label)
        model = normalized["model"]
        if model in seen:
            raise ValueError(f"{label}.model {model!r} is duplicated; model ids must be unique")
        seen.add(model)
        out.append(normalized)
    return out


def configured_decisions(cfg: dict) -> list[dict] | None:
    """Normalised decision-model entries from ``decisions`` or the single ``decision`` block."""
    if not isinstance(cfg, dict):
        return None
    if cfg.get("decisions") is not None:
        return decisions_config(cfg)
    decision = decision_config(cfg)
    if decision is None:
        return None
    return [decision]


def decision_engine_args(cfg: dict, decision: dict) -> list[str]:
    args = list(decision["args"])
    gpu = decision.get("gpu") if decision.get("gpu") is not None else cfg.get("gpu")
    gpu_count = len(gpu_list({"gpu": gpu}))
    if gpu_count > 1 and "--gpus" not in args:
        args += ["--gpus", str(gpu_count)]
    return args


def decision_engine_env(cfg: dict, decision: dict) -> dict:
    """Environment for the decision engine: process env minus generative worker identity,
    plus explicit ``decision.env``.

    The generative config's top-level ``"env"`` is intentionally not inherited.
    Inherited worker-domain, prefix-scope/persistence and IK2_* (including
    IK2_BATCH_PREFIX*) variables are stripped so the decision engine never joins
    the generative worker's scoped identity. A domain set only in ``cfg["env"]``
    is not inherited either: the decision engine stays unscoped by design.
    """
    env = dict(os.environ)
    for name in (DOMAIN, SCOPE, "TINTERO_PREFIX_PERSIST_DIR"):
        env.pop(name, None)
    for name in [key for key in env if key.startswith("IK2_")]:
        env.pop(name, None)
    gpu = decision.get("gpu") if decision.get("gpu") is not None else cfg.get("gpu")
    backend = decision.get("backend") if decision.get("backend") is not None else cfg.get("backend")
    gpus = gpu_list({"gpu": gpu})
    if gpus and backend == "hip":
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpus)
    elif gpus and backend != "metal":
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpus)
    if isinstance(decision.get("env"), dict):
        maya_names.export_env(env, decision["env"])
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


def _decision_model_path(cfg: dict, decision: dict) -> Path | None:
    args = decision.get("args") or []
    raw = args[args.index("--model") + 1] if "--model" in args[:-1] else decision.get("gguf")
    if not raw:
        return None
    path = Path(raw)
    if not path.is_absolute():
        base = Path(decision.get("cwd") if decision.get("cwd") is not None else (cfg.get("cwd") or "."))
        path = base / path
    return path


def _verify_decision_model_sha256(cfg: dict, decision: dict) -> None:
    expected = decision.get("model_sha256")
    if expected is None:
        return
    label = decision.get("_label") or "decision"
    path = _decision_model_path(cfg, decision)
    if path is None:
        raise ValueError(f"{label}.model_sha256 requires a --model path or {label}.gguf")
    digest = hashlib.sha256()
    started = time.monotonic()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                digest.update(chunk)
    except OSError as exc:
        raise ValueError(f"{label}.model_sha256: cannot read model file {path}: {exc}") from None
    elapsed = time.monotonic() - started
    print(f"[tintero] System One: hashed {path} in {elapsed:.2f} s", flush=True)
    got = digest.hexdigest()
    if got != expected:
        raise ValueError(f"{label}.model_sha256 mismatch for {path}: expected {expected}, got {got}")


def _start_decisions(cfg: dict, decisions: list[dict], *, engine_factory=None, native_backend_factory=None):
    """Start one resident decision engine + manager per decision-model entry.

    Returns ``(engines, registry, backends, model_limits)`` where ``model_limits``
    maps model id -> raw request body limit (from that entry's ``limits``), or
    ``None`` when the native backend client is not installed.  Adapters and
    ``model_sha256`` are validated before any engine spawns; if a later start
    fails, every engine already started is closed.
    """
    from serve.systemone.limits import normalize_limits
    from serve.systemone.registry import ModelRegistry
    from serve.systemone.server_transport import (
        DEFAULT_MAX_RESPONSE_TIMEOUTS, DEFAULT_RESTART_BACKOFF_S, DEFAULT_RESTART_FAILURES,
        DEFAULT_START_TIMEOUT_S, DecisionEngineManager, ServerScoreTransport,
        load_native_backend_class,
    )

    backend_cls = native_backend_factory if native_backend_factory is not None else load_native_backend_class()
    if backend_cls is None:
        print("[tintero] System One: serve/systemone/native_backend.py is not available; "
              "/v1/systemone will answer 503 model_not_loaded", flush=True)
        return None
    prepared: list[tuple[dict, str, object, str]] = []
    for index, decision in enumerate(decisions):
        label = decision.get("_label") or ("decision" if len(decisions) == 1 else f"decisions[{index}]")
        exe = decision.get("exe") if decision.get("exe") is not None else cfg.get("exe")
        if not isinstance(exe, str) or not exe:
            raise ValueError(f'{label} needs "exe" or a top-level "exe"')
        prepared.append((decision, exe, normalize_limits(decision.get("limits")), label))
    registry = ModelRegistry()
    # Build every adapter and verify every model hash before any engine is spawned
    # (a bad model_dir or hash fails before the first process starts).
    for decision, _exe, limits, label in prepared:
        registry.register_adapter(decision["model"], decision["adapter"], decision.get("model_dir"), limits)
        registry.get(decision["model"])
        _verify_decision_model_sha256(cfg, decision)
    engine_cls = engine_factory or StrataEngine
    engines: list = []
    managers: list = []
    backends: dict = {}
    model_limits: dict[str, int] = {}
    try:
        for decision, exe, limits, label in prepared:
            args = decision_engine_args(cfg, decision)
            env = decision_engine_env(cfg, decision)
            cwd = decision.get("cwd") if decision.get("cwd") is not None else cfg.get("cwd")
            log = decision.get("log") if decision.get("log") is not None else cfg.get("log")
            engine = engine_cls(exe, args, cwd=cwd, log=log, env=env,
                                start_timeout_s=decision["start_timeout_s"])
            # Only the separate decision engine routes/consumes SCORE/SETSCORE response lines.
            engine.route_score_lines = True
            model_sha256 = decision.get("model_sha256")

            def backend_factory(transport, _model_sha256=model_sha256):
                return backend_cls(transport, model_sha256=_model_sha256)

            try:
                manager = DecisionEngineManager(
                    engine,
                    ServerScoreTransport(
                        engine,
                        timeout_s=decision.get("timeout_s"),
                        max_response_timeouts=decision.get("max_response_timeouts", DEFAULT_MAX_RESPONSE_TIMEOUTS),
                    ),
                    backend_factory,
                    max_restart_failures=decision.get("restart_failures", DEFAULT_RESTART_FAILURES),
                    restart_backoff_s=decision.get("restart_backoff_s", DEFAULT_RESTART_BACKOFF_S),
                    start_timeout_s=decision.get("start_timeout_s", DEFAULT_START_TIMEOUT_S),
                )
                caps = registry.get(decision["model"]).capabilities()
                if not isinstance(caps, collections.abc.Mapping):
                    raise ValueError(f"{label}: adapter capabilities() must return a mapping")
                adapter_readout = caps.get("readout", "rows")
                engine_desc = manager.describe()
                if not isinstance(engine_desc, collections.abc.Mapping):
                    raise ValueError(f"{label}: engine describe() must return a mapping")
                engine_readout = engine_desc.get("readout", "rows")
                if adapter_readout != engine_readout:
                    raise ValueError(
                        f"{label}: adapter readout {adapter_readout!r} does not match engine readout "
                        f"{engine_readout!r} (adapter {decision['adapter']!r}, model {decision['model']!r})"
                    )
            except Exception:
                try:
                    engine.close()
                except Exception:
                    pass
                raise
            engines.append(engine)
            managers.append(manager)
            backends[decision["model"]] = manager
            model_limits[decision["model"]] = limits.max_request_bytes
    except Exception:
        close_decision_stack(engines, managers)
        raise
    return engines, registry, backends, model_limits


def start_decision_stack(cfg: dict, decision: dict, *, engine_factory=None, native_backend_factory=None):
    """Start the separate ``--decision`` engine and build the System One registry/backends.

    Single-model compatibility wrapper: returns ``(engine, registry, backends,
    max_request_bytes)`` or ``None`` when the native backend client (SO-M02b) is
    not installed: the server still starts and ``/v1/systemone`` answers 503
    ``model_not_loaded``.
    """
    result = _start_decisions(cfg, [decision], engine_factory=engine_factory,
                              native_backend_factory=native_backend_factory)
    if result is None:
        return None
    engines, registry, backends, model_limits = result
    return engines[0], registry, backends, model_limits[decision["model"]]


def start_decision_stacks(cfg: dict, decisions: list[dict], *, engine_factory=None,
                          native_backend_factory=None):
    """Multi-model variant: returns ``(engines, registry, backends, model_limits)`` or ``None``."""
    return _start_decisions(cfg, decisions, engine_factory=engine_factory,
                            native_backend_factory=native_backend_factory)


def close_decision_stack(engines, managers) -> None:
    """Shutdown helper: stop every decision model (best effort).

    ``engines`` and ``managers`` are parallel lists. A model with a manager is
    stopped through ``manager.close()``, which ends its engine; the engine is
    closed directly only when it has no manager (same as the single-model path).
    """
    engines = list(engines or ())
    managers = list(managers or ())
    for index in range(max(len(engines), len(managers))):
        manager = managers[index] if index < len(managers) else None
        engine = engines[index] if index < len(engines) else None
        target = manager if manager is not None else engine
        if target is None:
            continue
        try:
            close = getattr(target, "close", None)
            if callable(close):
                close()
        except Exception:
            pass


def wire_decision_stack(svc, cfg: dict, decisions: list[dict], stack) -> tuple[list, list]:
    """Attach a started decision-model stack to ``svc``; returns ``(engines, managers)``.

    Legacy single ``"decision"`` configs keep the old global admission/body-limit
    fields and leave the per-model maps empty (so unknown/non-string model requests
    still go through the shared admission semaphore).  ``"decisions"`` configs get
    per-model limits, admission semaphores, max_requests and config labels.
    """
    decision_engines, systemone_registry, systemone_backends, systemone_model_limits = stack
    decision_managers = [systemone_backends[d["model"]] for d in decisions]
    svc.systemone_registry = systemone_registry
    svc.systemone_backends = systemone_backends
    legacy_single = len(decisions) == 1 and isinstance(cfg, dict) and cfg.get("decision") is not None
    if legacy_single:
        single = decisions[0]
        max_bytes = systemone_model_limits[single["model"]]
        svc.systemone_model_limits = {}
        svc.systemone_model_admissions = {}
        svc.systemone_model_max_requests = {}
        svc.systemone_model_labels = {}
        svc.systemone_max_request_bytes = max_bytes
        svc.systemone_max_requests = single["max_requests"]
        svc.systemone_admission = threading.BoundedSemaphore(single["max_requests"])
    else:
        svc.systemone_model_limits = dict(systemone_model_limits)
        svc.systemone_model_admissions = {
            d["model"]: threading.BoundedSemaphore(d["max_requests"]) for d in decisions
        }
        svc.systemone_model_max_requests = {d["model"]: d["max_requests"] for d in decisions}
        svc.systemone_model_labels = {
            d["model"]: d.get("_label") or f"decisions[{index}]" for index, d in enumerate(decisions)
        }
        svc.systemone_max_request_bytes = max(systemone_model_limits.values())
        # Not used for admission in multi-model mode: http.py admits each request
        # through its model's own semaphore. Set only so the shared fields exist.
        svc.systemone_max_requests = 16
        svc.systemone_admission = threading.BoundedSemaphore(16)
    return decision_engines, decision_managers


QWEN4_BUNDLED_ABLATE_REL = Path("tools") / "qwen4_ablate" / "directions" / "r2_perlayer_mean2k_pc3.f32"
IK2_BUNDLED_ABLATE_RELS = (
    Path("tools") / "ik2_ablate" / "directions" / "v21-pc4.f32",
    Path("ablate") / "v21-pc4.f32",
)
IK2_BUNDLED_ABLATE_DEFAULTS = {
    "IK2_ABLATE_SCALE": "1.6",
    "IK2_ABLATE_VISITS": "22:48",
    "IK2_ABLATE_KEEP_NORM": "1",
}
IK2_ABLATE_OFF_VALUES = frozenset({"0", "off", "false", "none"})
IK2_ABLATE_ON_VALUES = frozenset({"1", "on", "true", "cyber", "v21-pc4-kn"})


def parse_ik2_ablate_mode(value: str | None) -> str:
    """Normalize IK2_ABLATE_MODE to 'auto', 'off', or 'on'."""
    if value is None:
        return "auto"
    raw = str(value).strip().lower()
    if raw in ("", "auto"):
        return "auto"
    if raw in IK2_ABLATE_OFF_VALUES:
        return "off"
    if raw in IK2_ABLATE_ON_VALUES:
        return "on"
    raise ValueError(f"Unknown IK2_ABLATE_MODE={value!r} (expected auto|off|on|cyber|v21-pc4-kn)")


def bundled_qwen4_direction(root: Path = ROOT) -> Path | None:
    path = root / QWEN4_BUNDLED_ABLATE_REL
    return path if path.is_file() else None


def bundled_ik2_direction(root: Path = ROOT) -> Path | None:
    for rel in IK2_BUNDLED_ABLATE_RELS:
        path = root / rel
        if path.is_file():
            return path
    return None


def _resolve_ablate_path(value: str, cwd: str | None, root: Path = ROOT) -> str:
    path = Path(value)
    if path.is_absolute():
        return value
    base = Path(cwd) if cwd else Path(".")
    if (base / path).is_file():
        return value
    candidate = root / path
    return str(candidate) if candidate.is_file() else value


def _engine_gpu_count(cfg: dict) -> int:
    args = engine_args(cfg) if cfg.get("args") is not None else []
    for i, arg in enumerate(args[:-1]):
        if arg == "--gpus" and str(args[i + 1]).isdigit():
            return int(args[i + 1])
    return max(1, len(gpu_list(cfg)))


def detect_ablation_target(cfg: dict) -> str | None:
    """Return 'qwen4' or 'ik2' when cfg targets a model matching a bundled refusal direction."""
    if not isinstance(cfg, dict) or cfg.get("backend") == "metal":
        return None
    args = cfg.get("args") or []
    if "--model" in args[:-1]:
        model_path = Path(cfg.get("cwd") or ".") / args[args.index("--model") + 1]
        if model_path.is_file():
            try:
                from gguf_reader import GGUFFile
                md = GGUFFile(model_path).metadata
            except (OSError, ValueError, KeyError, struct.error):
                return None
            arch = md.get("general.architecture")
            if arch == "qwen4exp":
                width = md.get("qwen4exp.embedding_length")
                blocks = md.get("qwen4exp.block_count")
                nextn = md.get("qwen4exp.nextn_predict_layers", 0)
                if isinstance(blocks, int) and isinstance(nextn, int) and width == 2048 and blocks - nextn == 40:
                    return "qwen4"
                return None
            if arch == "qwen35":
                return None
            if arch in ("inkling2_loop", "inkling2"):
                return "ik2" if md.get(f"{arch}.embedding_length") == 2304 else None
            return None
    name = str(cfg.get("model_name") or "").lower()
    model_arg = str(args[args.index("--model") + 1]).lower() if "--model" in args[:-1] else ""
    if name.startswith("loyal") or "qwen35" in name or "loyal" in model_arg or "qwen35" in model_arg:
        return None
    if cfg.get("tokenizer_from_model") is True or name.startswith("qwen4"):
        return "qwen4"
    tok = str(cfg.get("tokenizer") or "").replace("\\", "/")
    env_keys = cfg.get("env") or {}
    if "inkling-2-mini" in name or tok.endswith("ik2/tokenizer") or any(str(k).startswith("IK2_") for k in env_keys):
        return "ik2"
    return None


def apply_ablation_env(cfg: dict, env: dict, root: Path = ROOT) -> dict:
    """Apply bundled refusal-direction defaults and unified IK2_ABLATE_MODE semantics."""
    cwd = cfg.get("cwd") if isinstance(cfg, dict) else None
    target = detect_ablation_target(cfg)
    if target == "qwen4":
        if "QWEN4_ABLATE_VEC" not in env:
            bundled = bundled_qwen4_direction(root)
            if bundled is not None:
                env["QWEN4_ABLATE_VEC"] = str(bundled)
        elif env["QWEN4_ABLATE_VEC"]:
            env["QWEN4_ABLATE_VEC"] = _resolve_ablate_path(env["QWEN4_ABLATE_VEC"], cwd, root)
    elif target == "ik2":
        mode = parse_ik2_ablate_mode(env.get("IK2_ABLATE_MODE"))
        if mode == "off":
            env.pop("IK2_ABLATE", None)
        elif mode == "on":
            if not env.get("IK2_ABLATE"):
                bundled = bundled_ik2_direction(root)
                if bundled is not None:
                    env["IK2_ABLATE"] = str(bundled)
            else:
                env["IK2_ABLATE"] = _resolve_ablate_path(env["IK2_ABLATE"], cwd, root)
            if env.get("IK2_ABLATE"):
                for key, default in IK2_BUNDLED_ABLATE_DEFAULTS.items():
                    if not env.get(key):
                        env[key] = default
        else:
            if "IK2_ABLATE" not in env:
                if _engine_gpu_count(cfg) == 1:
                    bundled = bundled_ik2_direction(root)
                    if bundled is not None:
                        env["IK2_ABLATE"] = str(bundled)
                        for key, default in IK2_BUNDLED_ABLATE_DEFAULTS.items():
                            if not env.get(key):
                                env[key] = default
            elif env["IK2_ABLATE"]:
                env["IK2_ABLATE"] = _resolve_ablate_path(env["IK2_ABLATE"], cwd, root)
    return env


def child_env(cfg: dict, *, root: Path = ROOT) -> dict:
    """The engine's environment: the CUDA libraries setup installed (pip's nvidia packages, or the toolkit that
    compiled it) first on the library search path."""
    env = dict(os.environ)
    if gpu_list(cfg) and cfg.get("backend") == "hip":   # AMD: numbered as HIP numbers them (setup's KFD order)
        env["HIP_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    elif gpu_list(cfg) and cfg.get("backend") != "metal":   # the GPU(s) to run on, numbered as nvidia-smi does; CUDA's
        env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"      # own default order (fastest first) can number the cards otherwise
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in gpu_list(cfg))
    # engine settings the config carries (AMD: the GEMM tuning table), under BOTH names: env_in left the config with the
    # older STRATA_ one, and some of the engines' settings are read by their MAYA_ name alone
    maya_names.export_env(env, cfg.get("env"))
    apply_ablation_env(cfg, env, root=root)
    dirs = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if dirs:
        var = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        env[var] = os.pathsep.join(dirs + ([env[var]] if env.get(var) else []))
    return env


class ByteTokenizer:
    """Tiny stand-in tokenizer for tests without the pack: one id per UTF-8 byte, specials as ids >= 256."""
    SPECIALS = ["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
    special_tokens = {s: 256 + k for k, s in enumerate(SPECIALS)}
    special_ids = {"eos": 256 + 1}         # (its <|im_end|>: the engine's own end of a turn, as the packs' eos is theirs)

    def encode(self, text, parse_special=False, plain=()):
        out, i = [], 0
        while i < len(text):
            for k, s in enumerate(self.SPECIALS):
                if parse_special and text.startswith(s, i) and not any(a <= i < b for a, b in plain):
                    out.append(256 + k)
                    i += len(s)
                    break
            else:
                out.extend(text[i].encode("utf-8"))
                i += 1
        return out

    def decode(self, ids, errors="replace"):
        raw = bytearray()
        for t in ids:
            raw += self.SPECIALS[t - 256].encode() if t >= 256 else bytes([t])
        return raw.decode("utf-8", errors=errors)


# ------------------------------------------------------------------------------------------------ core
def prompt_memo_on() -> bool:
    """On unless MAYA_PROMPT_MEMO=0 (v1.1.55: the same token ids, a long agent turn prepared faster)."""
    return os.environ.get("MAYA_PROMPT_MEMO", "1") != "0"


TURN_TRACE = os.environ.get("MAYA_TURN_TRACE", "") not in ("", "0")
TURN = {}          # (MAYA_TURN_TRACE) this request's clock marks, CLOCK_MONOTONIC ms - the engine's trace line is on the same


def turn_mark(name: str) -> None:
    if TURN_TRACE:
        TURN[name] = time.monotonic() * 1000.0


def turn_print(n=None) -> None:
    if TURN_TRACE and TURN:
        t0 = TURN.get("http", min(TURN.values()))
        print("[tintero] trace n=%s " % n + " ".join(f"{k}={v - t0:.1f}" for k, v in sorted(TURN.items(), key=lambda x: x[1])) +
              f" t0={t0:.1f}", flush=True)
        TURN.clear()


def common_prefix(a: str, b: str, block: int = 1 << 16) -> int:
    """The length of a's and b's common start: equal blocks by memcmp, the first unequal block in halves."""
    n = min(len(a), len(b))
    i = 0
    while i < n and a[i:i + block] == b[i:i + block]:
        i += block
    if i >= n:
        return n
    lo, hi = i, min(i + block, n)   # (a[:lo] == b[:lo]; a[:hi] != b[:hi], or hi == n)
    while hi - lo > 1:
        m = (lo + hi) // 2
        if a[lo:m] == b[lo:m]:
            lo = m
        else:
            hi = m
    return lo + (1 if lo < n and a[lo] == b[lo] else 0)


class PromptMemo:
    """The marked prompt's literals and ids by increment (MAYA_PROMPT_MEMO), the same ids as unmark_literals and
    tok.encode over the whole prompt.  A new prompt starts as one of the last few: what comes before its last
    special token that surely is one in both is taken from there, and only the rest is unmarked and encoded.
    Why it is the same: encode splits at the special tokens the regex finds left to right and each piece between two is
    encoded alone; up to a token ending at least `longest` characters before the first difference the regex sees the
    same characters, so it finds the same tokens, and goes on from there as a run over the tail alone does.  The
    marks (the literals inside messages, which stay text) come from the marked prompt, compared as it is."""

    def __init__(self, tok, literals: dict[str, str], keep: int = 4):
        self.tok, self.marks, self.keep = tok, {v: k for k, v in literals.items()}, keep
        self.pat = getattr(tok, "_special_re", None)
        self.longest = max((len(s) for s in getattr(tok, "special_tokens", None) or ()), default=0)
        self.entries = []   # the newest last
        self.lock = threading.Lock()
        self.mark_re = None
        if self.marks:
            self.mark_re = re.compile("[" + "".join(map(re.escape, self.marks)) + "]")

    def usable(self) -> bool:
        return self.pat is not None and hasattr(self.tok, "_encode_segment")

    def _unmark(self, marked: str, m_at: int, t_at: int):
        """marked (from position m_at in the marked prompt, t_at in the text) -> its text, its marks' positions in the
        marked prompt, their spans in the text."""
        out, mpos, spans, pos, n = [], [], [], 0, t_at
        for m in self.mark_re.finditer(marked) if self.mark_re is not None else ():
            out.append(marked[pos:m.start()])
            n += m.start() - pos
            tag = self.marks[m.group(0)]
            out.append(tag)
            mpos.append(m_at + m.start())
            spans.append((n, n + len(tag)))
            n += len(tag)
            pos = m.end()
        out.append(marked[pos:])
        return "".join(out), mpos, spans

    def _encode(self, text: str, at: int, spans):
        """Tokenizer._encode_matching's loop over text (at: its position in the whole, spans in the whole's places),
        with where each emitted token ends -> ids, [(end in the whole, len(ids) there), ...]."""
        out, cuts, pos, tok = [], [], 0, self.tok
        it = iter(spans)
        upcoming = next(it, None)
        plain_end = 0
        for m in self.pat.finditer(text):
            start = m.start()
            while upcoming is not None and upcoming[0] - at <= start:
                plain_end = max(plain_end, upcoming[1] - at)
                upcoming = next(it, None)
            if start < plain_end:
                continue
            if start > pos:
                out.extend(tok._encode_segment(text[pos:start]))
            out.append(tok.special_tokens[m.group(0)])
            pos = m.end()
            cuts.append((at + pos, len(out)))
        if pos < len(text):
            out.extend(tok._encode_segment(text[pos:]))
        return out, cuts

    def encode(self, marked: str, changed: bool) -> list[int]:
        with self.lock:
            best, best_l = None, 0
            for e in self.entries:
                l = common_prefix(e["marked"], marked)
                # (a prompt whose first literal just appeared, or whose last just went, starts as one of the other kind
                #  too: both read the same text up to the first mark character, whichever of them is unmarked)
                if e["changed"] != changed:
                    if self.mark_re is None:
                        continue
                    if e["changed"]:
                        l = min(l, e["mpos"][0]) if e["mpos"] else l
                    else:
                        for ch in self.marks:   # (str.find per mark: this class's regex takes a microsecond a character)
                            i = e["marked"].find(ch, 0, l)
                            l = i if i >= 0 else l
                if l >= best_l:
                    best, best_l = e, l
            use, n_ids, m_at, t_at, c_sp, c_cut = None, 0, 0, 0, 0, 0
            if best is not None:
                mpos, spans, cuts = best["mpos"], best["spans"], best["cuts"]
                # the first difference in the text's places
                c = bisect.bisect_left(mpos, best_l)
                t_l = best_l if c == 0 else spans[c - 1][1] + (best_l - mpos[c - 1] - 1)
                # the last token that ended `longest` before it, whose end no span of plain text lies across
                k = bisect.bisect_right(cuts, (t_l - self.longest, 1 << 62)) - 1
                while k >= 0:
                    b = cuts[k][0]
                    c_sp = bisect.bisect_right(spans, (b, -1))       # (the spans starting before b)
                    if c_sp == 0 or spans[c_sp - 1][1] <= b:
                        break
                    k -= 1
                if k >= 0:
                    use, n_ids, c_cut = best, cuts[k][1], k + 1
                    t_at = cuts[k][0]
                    # the marked prompt's position of t_at: back over the marks before it
                    m_at = t_at if c_sp == 0 else mpos[c_sp - 1] + 1 + (t_at - spans[c_sp - 1][1])
            if use is None:
                text, mpos2, spans2 = self._unmark(marked, 0, 0) if changed else (marked, [], [])
                ids, cuts2 = self._encode(text, 0, spans2)
                entry = dict(marked=marked, changed=changed, text=text, mpos=mpos2, spans=spans2, cuts=cuts2, ids=ids)
            else:
                tail_m = marked[m_at:]
                t_text, t_mpos, t_spans = self._unmark(tail_m, m_at, t_at) if changed else (tail_m, [], [])
                t_ids, t_cuts = self._encode(t_text, t_at, t_spans)
                entry = dict(marked=marked, changed=changed, text=use["text"][:t_at] + t_text,
                             mpos=use["mpos"][:c_sp] + t_mpos, spans=use["spans"][:c_sp] + t_spans,
                             cuts=use["cuts"][:c_cut] + [(a, b + n_ids) for a, b in t_cuts],
                             ids=use["ids"][:n_ids] + t_ids)
            self.entries = [e for e in self.entries if e is not use and e["marked"] != marked][-(self.keep - 1):] + [entry]
            return list(entry["ids"])


def join_ids_memo(memo: dict, ids, block: int = 4096) -> str:
    """','.join of ids (MAYA_PROMPT_MEMO), the blocks that start as the last prompt's taken from its string."""
    ids = [int(t) for t in ids] if not isinstance(ids, list) else ids
    last, text, offs = memo.get("ids", ()), memo.get("text", ""), memo.get("offs", ())
    k = 0
    while k < len(offs) and (k + 1) * block <= min(len(ids), len(last)) and \
            ids[k * block:(k + 1) * block] == last[k * block:(k + 1) * block]:
        k += 1
    head, new_offs = text[:offs[k - 1]] if k else "", list(offs[:k])
    parts, at = [head] if k else [], len(head)
    for i in range(k * block, len(ids), block):
        s = ",".join(map(str, map(int, ids[i:i + block])))
        if at:
            s = "," + s
        parts.append(s)
        at += len(s)
        if i + block <= len(ids):
            new_offs.append(at)
    out = "".join(parts)
    memo.update(ids=list(ids), text=out, offs=new_offs)
    return out


class Detokenizer:
    """Incremental decode: each token's bytes go through an incremental UTF-8 decoder, which emits the complete
    characters and holds a multi-byte character split across tokens until it is complete (invalid bytes become
    U+FFFD, as a whole decode with errors="replace" makes them).  Constant time per token - the old re-decode of
    every generated id cost 2 ms per token after 8K tokens and 4 ms after 16K (perf-review F-1).  A tokenizer
    without `token_bytes` (the tests' byte tokenizer) keeps the re-decode."""

    def __init__(self, tok):
        self.tok, self.ids, self.sent = tok, [], 0
        self.inc = codecs.getincrementaldecoder("utf-8")(errors="replace") if hasattr(tok, "token_bytes") else None

    def push(self, t: int) -> str:
        if self.inc is not None:
            return self.inc.decode(self.tok.token_bytes(t))
        self.ids.append(t)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""
        delta, self.sent = text[self.sent:], len(text)
        return delta


def speculation_modes(info: dict, dspark=None, lookup=None) -> list:
    """The drafters an engine runs with, for the Monitor's Speculation: DSpark (DeepSeek's server says, MiniMax's engine
    itself), DFlash2 or MTP (the Qwen4 and Inkling engines' INFO dflash= / mtp=, GLM's: its DFlash decode takes the
    request first, else MTP; CYBER-FROST's mtp=) and the prompt lookup (Inkling's and CYBER-FROST's INFO lookup=,
    DeepSeek's --suffix-draft).  Empty: drafting is off."""
    def on(v):
        try:
            return float(v) > 0
        except (TypeError, ValueError):
            return False
    modes = []
    ds = dspark if dspark is not None else info.get("dspark")
    if on(ds):
        modes.append("DSpark")
    if on(info.get("dflash")):
        modes.append("DFlash2")
    elif on(info.get("mtp")):
        modes.append("MTP")
    lk = lookup if lookup is not None else info.get("lookup")
    if on(lk):
        modes.append("Lookup")
    return modes


EXPERT_KEYS = (("total", "experts_total"), ("vram", "experts_vram"), ("ram", "experts_ram"),
               ("disk", "experts_disk"), ("cache_mib", "expert_cache_mib"), ("host_pool_mib", "host_pool_mib"))


def expert_residency(info: dict, totals: dict) -> dict | None:
    """/metrics' `experts`: where the engine put the routed experts at startup (its INFO experts_* keys: each
    (layer, expert) counted once, at the fastest place that holds it), the expert cache's VRAM sizes, and the
    session's decode hit rate over the requests that reported one.  None: the engine says nothing about experts."""
    if not isinstance(info.get("experts_total"), int):
        return None
    out = {key: info.get(name) if isinstance(info.get(name), int) else None for key, name in EXPERT_KEYS}
    out["hit_rate_session"] = totals.get("expert_hit_rate")
    out["lookups_session"] = totals.get("expert_lookups") or 0
    out["upload_mib_session"] = round(totals.get("expert_upload_mib") or 0.0, 1)
    out["disk_mib_session"] = round(totals.get("expert_disk_mib") or 0.0, 1)
    return out


class RequestStat:
    """One request's live figures: when its first answer token came (None while it reads the prompt) and its
    (time, generated) samples over RATE_WINDOW_S for the live decode rate."""

    def __init__(self):
        self.first_token = None
        self.base = None                                # (time, generated) at the window's start: the rate counts from it
        self.samples = collections.deque(maxlen=4096)   # the samples inside the window, oldest first

    def clear(self):
        self.base = None
        self.samples.clear()

    def _slide(self, now):
        while self.samples and self.samples[0][0] <= now - RATE_WINDOW_S:
            self.base = self.samples.popleft()

    def note(self, now, n):
        self.samples.append((now, n))
        self._slide(now)

    def tok_s(self, now) -> float:
        """From `base` (the last sample at or before now - RATE_WINDOW_S) to the newest.  Measuring from the first
        sample INSIDE the window read a burst after a long quiet stretch (tokens held up, then sent at once) as its size
        over a fraction of a second - a 300-token burst and a token 0.3 s later read ~1000 tok/s.  Younger than
        RATE_MIN_SPAN_S: the mean so far, span floored."""
        self._slide(now)
        start = self.base or (self.samples[0] if self.samples else None)
        if start is None:
            return 0.0
        t1, n1 = self.samples[-1] if self.samples else self.base
        if t1 - start[0] >= RATE_MIN_SPAN_S:
            return max(0.0, (n1 - start[1]) / (t1 - start[0]))
        return (n1 - start[1] + 1) / max(RATE_MIN_SPAN_S, now - start[0])


class InklingThinkingBudget:
    """Count reasoning payload IDs across all decode slices of one request."""

    def __init__(self, marks: dict[str, int], limit: int, max_new: int, allow_tools: bool = False):
        self.think = marks[INK_THINK]
        self.markers = frozenset(marks.values())
        self.close = (marks[INK_END],) if allow_tools else (marks[INK_END], marks[INK_MODEL], marks[INK_TEXT])
        self.answer_reserve = max(1, min(1024, max_new // 4))
        self.remaining = limit
        self.active = False

    def reached(self, token: int, room: int) -> bool:
        if token in self.markers:
            self.active = token == self.think
        elif self.active:
            self.remaining -= 1
        # Leave room for the complete header and answer text when max_tokens binds first.
        return self.active and (self.remaining <= 0 or room <= len(self.close) + self.answer_reserve)


def _mongrel_kv_supported_formats(svc) -> list[str]:
    """Return MongrelKV wire formats natively supported by the active single-slot engine."""
    if int(getattr(svc.engine, "multi", 0) or 0) > 0:
        return []
    if svc.live_lora is not None:
        return []
    if getattr(svc.engine, "can_mongrel_kv", None) is False:
        return []
    arch = str(svc.mongrel_kv_model_arch() or "").strip().lower()
    if arch in ("qwen4", "qwen4exp"):
        return ["mhsp"]
    if arch in ("glimmer", "muse-glimmer"):
        return ["mkkv"]
    if isinstance(svc.engine, MockEngine):
        return ["mhsp", "mkkv"]
    return []


class Service:
    live_lora = None

    def __init__(self, engine: Engine, tokenizer, template: ChatTemplate, model_name: str = "qwen3.8-flash-next",
                 vision: Vision | None = None, sampling_defaults: dict | None = None,
                 fit_max_tokens: bool = False, tool_sampling_defaults: dict | None = None,
                 mongrel_kv_policy: mongrelkv_api.MongrelKVPolicy | None = None):
        self.engine, self.tok, self.template, self.model, self.vision = engine, tokenizer, template, model_name, vision
        self.mongrel_kv_policy = mongrel_kv_policy or mongrelkv_api.MongrelKVPolicy()
        self.mongrel_kv_store = mongrelkv_api.MongrelKVPageStore(self.mongrel_kv_policy)
        # Recent assistant thinking keyed by answer text + tool calls so clients that strip
        # reasoning_content from history still hit the KV prefix cache on follow-up turns.
        self.recent_reasoning: collections.OrderedDict[str, list[tuple[str, str]]] = collections.OrderedDict()
        self._reasoning_lock = threading.Lock()
        self.fit_max_tokens = fit_max_tokens          # --fit-max-tokens: clamp the output cap instead of 400
        self.sampling_defaults = dict(sampling_defaults or {})   # the run config's `sampling` block
        self.tool_sampling_defaults = dict(tool_sampling_defaults or {})  # overrides applied when tools are present
        self.default_effort = None                    # the run config's `reasoning_effort`: a request without one
        self.fifo = FairLock()
        self.stopping = False            # the server is ending: a request still queued is refused, not started
        self.embeddings = threading.local()           # the current request's image embeddings file (GENI)
        self.api_key = ""                              # when set, /v1/* needs it (Bearer or x-api-key)
        self.response_limits = limits_from_env()
        self.responses = ResponseStore.from_limits(self.response_limits)
        self.response_jobs = BackgroundJobs(self.responses, self.response_limits)
        # pages on OTHER origins allowed to call /v1/* from a browser (CORS; the config's "cors_origins"): exact origins
        # like "http://127.0.0.1:8090", or "*" for every page.  Empty = no CORS headers at all.
        self.cors_origins: list[str] = []
        self.status = {"busy": False, "queued": 0}      # GET /status: what the model is doing right now
        self.active = 0                                 # requests with the engine now (several: READY multi=<n>)
        self.media_preparations: dict[object, dict] = {}
        self.current_requests: set[RequestStat] = set()  # the requests decoding now: first token to the end of run()
        self.latest_request: RequestStat | None = None  # the request that last got the engine
        self.history = collections.deque(maxlen=500)    # the last finished requests, newest last (GET /metrics)
        # since the server started (the Monitor's totals)
        self.totals = {"since": time.time(), "requests": 0, "prompt_tokens": 0, "reused": 0, "output_tokens": 0,
                       "prompt_ms": 0.0, "decode_ms": 0.0,
                       # the expert cache over the requests whose engine reported it (DONE fields 9-12)
                       "expert_hits": 0, "expert_lookups": 0, "expert_upload_mib": 0.0, "expert_disk_mib": 0.0,
                       "doorbell_stalls": 0,           # (DONE field 13: the Qwen4 doorbell rounds repeated after a stall)
                       "peak_decode": None}   # the fastest answer's decode: {tok_s, tokens, time} (PEAK_MIN_TOKENS+)
        # the loop guard (serve/loop_guard.py; MAYA_LOOP_GUARD=0 / "loop_guard": false: off) and what it did since
        # the server started: loops seen, and how each was broken (the Monitor's totals, /metrics, Prometheus)
        self.loop_guard = True
        self.loop_guard_counts = {"detected": 0, "penalised": 0, "thinking_closed": 0, "stopped": 0, "tool_repeats": 0,
                                  "tool_blocked": 0, "collapsed": 0, "kept_going": 0}
        self.last_timings = None                         # the last finished request's, llama.cpp's names (/v1/status)
        self.last_request_at = None                      # when a request last started or finished
        self.started_at = time.time()
        self.status_lock = threading.Lock()
        self.mcp = None                                  # serve/mcp.py's McpHub when MCP servers are configured
        self.config_path = None                          # the run config (a context change is saved into it)
        self.runtime_config: dict | None = None          # allowlisted safe config summary for GET /metrics
        # System One (SO-M03): only populated when the config has a "decision" block and
        # its NativeBackend is available; otherwise /v1/systemone answers 503 model_not_loaded.
        self.systemone_registry = None                   # serve.systemone.registry.ModelRegistry | None
        self.systemone_backends: dict = {}               # model id -> DecisionBackend/DecisionEngineManager
        self.systemone_max_request_bytes: int | None = None
        self.systemone_max_requests = 16                 # in-flight + queued admission limit
        self.systemone_admission = threading.BoundedSemaphore(16)
        self.systemone_model_limits: dict = {}           # model id -> raw body limit (multi-model)
        self.systemone_model_admissions: dict = {}       # model id -> per-model semaphore
        self.systemone_model_max_requests: dict = {}     # model id -> per-model admission limit
        self.systemone_model_labels: dict = {}           # model id -> decisions[i] config label
        self._config_lock = threading.Lock()             # serialize context and thinking budget writes
        self.trained_context = None                      # what the model was trained for (its GGUF): the slider's top
        self.weights = None                              # the model file: name, quantization, size (model_weights)
        self.reload = None                               # a context change: {state, from, to, started, error}
        # "idle_unload_s" / --idle-unload: after this long without a request the engine ends, giving back its GPU
        # memory and its pinned RAM, and the next request starts it again (0: never).
        self.idle_unload_s = 0.0
        self.unloaded = False                            # the engine was ended by the idle unload (not by a crash)
        self._engine_start = threading.Lock()            # ensure_engine: one start, also with --parallel's requests
        # "start_unloaded" / --start-unloaded: the server listens with the model not loaded, as after an idle unload,
        # and the first request that needs the engine loads it
        self.start_unloaded = False
        self.loading = False                             # ensure_engine is starting the engine now
        self.load_error = None                           # why the last load failed (/health), None after a good one
        self.load_checks = []                            # (engine) -> None or why it cannot serve: run after a load
        self.engine_info_path = None                     # start_unloaded's saved READY / INFO (write_engine_info)
        self._loaded_once = False
        self.updater = Updater(MAYA_VERSION)             # About > Updates: is a newer release out
        # The ids that end an answer server-side.  A string that is not a special token in this vocabulary
        # encodes to its TEXT pieces, whose ids occur inside ordinary answers -
        # stopping on them would cut generation at any '<'.  Only single-token (real special) encodings count.
        def _special_ids(s: str) -> list[int]:
            ids = tokenizer.encode(s, parse_special=True)
            return ids if len(ids) == 1 else []
        self.stop_ids = set(_special_ids(IM_END) + _special_ids("<|endoftext|>") +
                            # Inkling 2 with <|content_model_end_sampling|>
                            _special_ids("<|content_model_end_sampling|>"))
        # ... and a model that spells a turn end out of ordinary pieces ('<|', 'endoftext', '|>') has ended its turn
        # just the same: the text stops there.  Only markers that are special tokens in this vocabulary count.
        self.stop_texts = [s for s in ("<|endoftext|>",) if _special_ids(s)]
        # the thinking budget (run config `thinking_budget`, tokens; 0 = none): a reasoning block that reaches it is
        # closed with the template's </think> and the answer follows
        self.think_budget = 0
        if getattr(template, "nemochonk", False):
            self.stop_ids.update(_special_ids("</s>"))
        start = _special_ids("[THINK]" if getattr(template, "nemochonk", False) else "<think>")
        self.think_start_id = start[0] if start and not getattr(template, "inkling", False) else None
        end = _special_ids("[/THINK]" if getattr(template, "nemochonk", False) else "</think>")
        self.think_end_id = end[0] if end and not getattr(template, "inkling", False) else None
        self.inkling_marks = {}
        self.native_inkling_guard = False
        if getattr(template, "inkling", False):
            self.inkling_marks = {mark: token for mark in InklingRewriter.MARKS for token in _special_ids(mark)}
            missing = {INK_THINK, INK_TEXT, INK_CALL, INK_END, INK_MODEL} - self.inkling_marks.keys()
            self.native_inkling_guard = not missing
            if missing:
                print("[tintero] using the generic loop guard because this tokenizer splits " + ", ".join(sorted(missing)),
                      flush=True)
        # the tokens the engine itself ends a request at, whatever the server does (see THINK_RESTARTS): a tokenizer
        # that names its "eos" ends there only; one that names its ids by their GGUF keys ends at all of stop_ids
        sid = getattr(tokenizer, "special_ids", None) or {}
        self.eos_ids = {sid["eos"]} if isinstance(sid.get("eos"), int) else set(self.stop_ids)
        # the special literals that stay text inside a message (frontend.mark_literals): every one the vocabulary has
        self.literals = literal_tags(getattr(tokenizer, "special_tokens", None))

    def response_model(self, req: dict) -> str:
        adapter = req.get("_live_lora")
        return adapter.name if isinstance(adapter, Adapter) else self.model

    def ablate_state(self) -> dict:
        loaded = (getattr(self.engine, "info", None) or {}).get("ablate") == 1
        default = loaded
        if has_request_ablation(self.engine):
            default = self.sampling_defaults.get("ablate") is True
        return {"available": loaded, "default": default,
                "why": "" if loaded else "the model is not loaded yet" if not self.engine_facts_known() else
                (getattr(self, "ablate_why", "") or "no refusal direction loaded for this model")}

    def engine_facts_known(self) -> bool:
        """Whether engine.info is the running engine's.  Before start_unloaded's first load it is empty or an earlier
        run's (unloaded_engine_facts), and during any load it is being read."""
        return not (self.loading or (self.start_unloaded and not self._loaded_once))

    def mongrel_kv_model_arch(self) -> str:
        info = getattr(self.engine, "info", None) or {}
        kind = str(info.get("engine_kind") or info.get("engine") or "").lower()
        if kind in ("qwen4", "qwen4-native", "qwen4exp"):
            return "qwen4"
        if kind == "qwen35":
            return "qwen35"
        if kind == "glimmer" or "glimmer" in str(getattr(self.engine, "exe", "") or "").lower():
            return "glimmer"
        if kind == "nemochonk" or getattr(self.template, "nemochonk", False):
            return "nemochonk"
        if is_ik2(self.engine) or getattr(self.template, "inkling", False):
            return "ik2"
        if getattr(self.template, "qwen4", False):
            return "qwen4"
        if getattr(self.template, "glimmer", False):
            return "glimmer"
        return kind or "unknown"

    def validate_mongrelkv_request(self, req: dict, *, endpoint: str = "chat", owner_id: str = "public"):
        """O(1) zero-overhead pass-through when no MongrelKV fields are present; fail-closed otherwise."""
        if not mongrelkv_api.has_mongrel_kv_fields(req):
            cs = req.get("cache_salt")
            if cs is not None:
                if not isinstance(cs, str):
                    raise mongrelkv_api.MongrelKVRequestError("invalid_request", "cache_salt must be a string")
                if cs:
                    if any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in cs):
                        raise mongrelkv_api.MongrelKVRequestError(
                            "invalid_request", "cache_salt cannot contain whitespace or control characters"
                        )
                    if int(getattr(self.engine, "multi", 0) or 0) > 0:
                        raise mongrelkv_api.MongrelKVRequestError(
                            "unsupported_architecture",
                            "cache_salt requires single-slot engine mode (multi-slot --parallel is unsupported)",
                        )
                    arch = self.mongrel_kv_model_arch()
                    if not isinstance(self.engine, MockEngine) and arch not in ("qwen4", "qwen35", "glimmer", "muse-glimmer"):
                        raise mongrelkv_api.MongrelKVRequestError(
                            "unsupported_architecture",
                            f"cache_salt is unsupported on Tintero '{arch}' engine",
                        )
                    escaped = mongrelkv_api.escape_untrusted_cache_salt(cs)
                    if owner_id != "public":
                        escaped = f"owner:{owner_id[:16]}:{escaped}"
                    req["cache_salt"] = escaped
            return None
        if int(getattr(self.engine, "multi", 0) or 0) > 0:
            raise mongrelkv_api.MongrelKVRequestError(
                "unsupported_architecture",
                "MongrelKV requires single-slot engine mode (multi-slot --parallel is unsupported)",
            )
        if self.live_lora is not None or req.get("_live_lora") is not None:
            raise mongrelkv_api.MongrelKVRequestError(
                "unsupported_architecture",
                "MongrelKV cannot be combined with live LoRA adapters",
            )
        return mongrelkv_api.validate_and_prepare_request(
            req,
            policy=self.mongrel_kv_policy,
            store=self.mongrel_kv_store,
            endpoint=endpoint,
            model_arch=self.mongrel_kv_model_arch(),
            is_mock=isinstance(self.engine, MockEngine),
            owner_id=owner_id,
        )

    def check_after_load(self, req: dict) -> None:
        """The engine's half of check_request, for a request it let through with the engine's facts unknown: the model
        is loaded first, so an engine without the capability is still a 400 before any answer starts."""
        if req.get("_engine_check") != "pending":
            return
        with self.status_lock:
            self.status["queued"] += 1                  # (/v1/status shows it waiting for the load)
        try:
            with self._turn([False, False]):
                if self.stopping:
                    raise ValueError("the server is stopping: send the request again once the model is back")
                with self._engine_start:                # (a load under way: its engine is alive before it is ready)
                    pass
                self.ensure_engine()
                self.last_request_at = time.time()      # (the idle unload counts from here, not from the start)
                req["_engine_check"] = "loaded"
                self.check_request(req)
        finally:
            with self.status_lock:
                self.status["queued"] -= 1

    def check_request(self, req: dict) -> None:
        """A request's sampling fields and logit_bias, checked (a ValueError is the 400) and kept in the form the engine
        line takes, before anything is sent.  A logit_bias needs an engine that applies it (INFO logit_bias=1): an
        older one would answer as if it had none.  With the engine's facts unknown (engine_facts_known) what depends on
        them is left to check_after_load."""
        known = req.pop("_engine_check", None) == "loaded" or self.engine_facts_known()
        check_request_sampling(req)
        ik2 = known and is_ik2(self.engine)
        for key, value in req.items():
            if key in LEGACY_SAMPLING_KEYS or key.startswith(("think_", "_think_")) or (ik2 and key == "logit_bias"):
                if value not in (None, False, "", {}, []):
                    raise ValueError(f"{key}: this parameter is not supported by Tintero")
        budget = req.get("thinking_budget")
        if budget is not None and (type(budget) is not int or budget < 0):
            raise ValueError("thinking_budget must be a non-negative integer")
        bias = logit_bias_of(req.get("logit_bias"), len(getattr(self.tok, "tokens", None) or ()) or None)
        if known and bias and (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
            raise ValueError("logit_bias: this engine does not apply token biases - update Tintero (git pull, then rebuild the engine)")
        ablate = req.get("ablate")
        if ablate is not None and not isinstance(ablate, bool):
            raise ValueError("ablate: true or false")
        ablate_available = self.ablate_state()["available"]
        if known and ablate is False and ablate_available and not has_request_ablation(self.engine):
            raise ValueError("ablate: ablation is set at engine start. Restart with IK2_ABLATE_MODE=off to disable it.")
        if known and ablate is True and not ablate_available:
            raise ValueError("ablate: no refusal direction loaded for this model")
        # ignore_eos (vLLM's and llama.cpp's): the tokens that end an answer are banned, so it runs to max_tokens - as
        # llama.cpp does it, through the logit bias, so the text past the model's natural end stays text it would write
        ignore = req.get("ignore_eos")
        if ignore is not None and not isinstance(ignore, bool):
            raise ValueError("ignore_eos: true or false")
        if ignore:
            if ik2:
                raise ValueError("ignore_eos: this parameter is not supported by Tintero")
            try:
                limit = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)
            except (TypeError, ValueError):
                limit = 0
            if limit <= 0:
                raise ValueError("ignore_eos: needs max_tokens (the answer would run until the context is full)")
            if known and (getattr(self.engine, "info", None) or {}).get("logit_bias") != 1:
                raise ValueError("ignore_eos: this engine does not apply token biases - update Tintero (git pull, then rebuild the engine)")
            bias = {**bias, **{t: -100.0 for t in sorted(self.stop_ids | self.eos_ids)}}
        if known and ("logit_bias" in req or ignore):
            req["logit_bias"] = bias
        # logprobs need an engine that writes them (INFO logprobs=<n>); another would answer
        # without them, which a client that asked could not tell from a bug
        n = logprobs_of(req)
        if isinstance(req.get("top_logprobs"), str):
            req["top_logprobs"] = n
        top = (getattr(self.engine, "info", None) or {}).get("logprobs")
        if n is not None and ik2:
            raise ValueError("logprobs: this parameter is not supported by Tintero")
        if known and n is not None and not (isinstance(top, int) and top >= n):
            raise ValueError("logprobs: this model's engine does not report token log-probabilities")
        if not known and (bias or ignore or ablate is not None or n is not None):
            req["_engine_check"] = "pending"
        if not req.get("_responses") and req.get("response_format") is not None:
            schema_wire = extract_chat_json_schema(req)
            if schema_wire is not None:
                req["_json_schema"] = schema_wire

    def supports_video(self):
        return (isinstance(self.vision, Vision) and not getattr(self.template, "qwen4", False)
                and not getattr(self.template, "nemochonk", False))

    def render_ids(self, messages, tools, kwargs, suffix="") -> list[int]:
        """The template rendered for `messages` and `tools` (+ `suffix`, text the server appends to the prompt) and
        tokenized.  A special token's text inside a message or a tool is encoded as that text; only the literals the
        template (or the suffix) writes are special tokens."""
        memo = prompt_memo_on() and not self._approved_only()
        turn_mark("render_start")
        if memo:
            if getattr(self, "_lit_memo", None) is None:
                self._lit_memo = LiteralMemo(self.literals)
                self._prompt_memo = PromptMemo(self.tok, self.literals)
            marked, marked_tools, changed = self._lit_memo.mark_literals(messages, tools)
        else:
            marked, marked_tools, changed = mark_literals(messages, tools, self.literals)
        turn_mark("marked")
        prompt = self.template.render(marked, tools=marked_tools, **kwargs)
        turn_mark("rendered")
        if kwargs.get("enable_thinking") is False and prompt.endswith("<think>"):
            # a template that opens the thinking block whatever it is told: with thinking off the answer would be
            # written inside an open <think>.  Close it empty, the form a past turn that did not think takes.
            prompt += "</think>"
        if memo and not suffix and self._prompt_memo.usable():
            ids = self._prompt_memo.encode(prompt, changed)
            turn_mark("encoded")
            if os.environ.get("MAYA_PROMPT_MEMO") == "verify":   # (the whole way too: a test's, every prompt)
                if changed:
                    p2, plain = unmark_literals(prompt, self.literals)
                    full = self.tok.encode(p2, parse_special=True, plain=plain)
                else:
                    full = self.tok.encode(prompt, parse_special=True)
                if full != ids:
                    raise RuntimeError("MAYA_PROMPT_MEMO: the ids differ from the whole prompt's")
                print(f"[tintero] prompt memo verified: {len(ids)} ids", flush=True)
            return ids
        if not changed:
            return self.tok.encode(prompt + suffix, parse_special=True)
        prompt, plain = unmark_literals(prompt, self.literals)
        return self.tok.encode(prompt + suffix, parse_special=True, plain=plain)

    def _qwen4_system_prefix(self, messages, tools, kwargs, ids):
        """Prove the leading system turns can be rendered without any conversation data."""
        chunk = (getattr(self.engine, "info", None) or {}).get("system_prefix")
        if not isinstance(chunk, int) or chunk <= 0 or len(ids) <= chunk or not getattr(self.template, "qwen4", False):
            return None
        first = next((i for i, m in enumerate(messages) if m.get("role") != "system"), len(messages))
        if first == len(messages) or messages[first].get("role") != "user":
            return None
        # Some templates require a user message. Render with a placeholder
        # and stop before its header. Literal role markers remain plain text.
        probe = messages[:first] + [{"role": "user", "content": "."}]
        marked, marked_tools, changed = mark_literals(probe, tools, self.literals)
        try:
            rendered = self.template.render(marked, tools=marked_tools, **kwargs)
        except Exception:
            return None  # This template needs more than the leading turns.
        text, marker, _ = rendered.partition("<|im_start|>user\n")
        if not marker or not text.startswith("<|im_start|>system\n") or not text.endswith("<|im_end|>\n"):
            return None
        if changed:
            text, plain = unmark_literals(text, self.literals)
            prefix = self.tok.encode(text, parse_special=True, plain=plain)
        else:
            prefix = self.tok.encode(text, parse_special=True)
        if len(prefix) < chunk or prefix != ids[:len(prefix)]:
            return None
        tag = hashlib.sha256(self.template.source.encode("utf-8")).hexdigest()
        return Qwen4SystemPrefix(len(prefix), tag)

    def ensure_engine(self):
        """The engine running (the caller holds the FIFO): started again after an idle unload, or after it died in an
        earlier request (issue #27) instead of failing every request.  With --parallel several requests hold a place
        each: the first one starts it, the others wait for that start."""
        if not hasattr(self.engine, "alive") or self.engine.alive():
            return
        with self._engine_start:
            if self.engine.alive():                      # (another request started it meanwhile)
                return
            was_unloaded = self.unloaded
            if self.unloaded and self.start_unloaded and not self._loaded_once:
                print("[tintero] loading the model for the first request (a minute or so) ...", flush=True)
            elif self.unloaded:
                print("[tintero] loading the model again after an idle unload (a minute or so) ...", flush=True)
            else:
                code = self.engine.exit_code() if hasattr(self.engine, "exit_code") else None
                print(f"[tintero] the engine had stopped (exit code {code}); starting it again "
                      "(a minute or two) ...", flush=True)
            with self.status_lock:
                self.loading, self.unloaded = True, False
            t0 = time.time()
            try:
                # the encoder first, as at a start: the engine sizes its caches from the GPU memory left free
                if isinstance(self.vision, Vision):
                    self.vision.start_encoder()
                self.engine.restart()
                if isinstance(self.vision, Vision) and self.vision.internal:
                    self.vision.bind_engine(self.engine)
                for check in self.load_checks:
                    why = check(self.engine)
                    if why:
                        raise RuntimeError(why)
            except Exception as e:
                why = str(e) or type(e).__name__
                print(f"[tintero] the model did not load: {why}", flush=True)
                self._end_failed_load()
                with self.status_lock:
                    self.load_error, self.unloaded, self.loading = why, was_unloaded, False
                raise EngineDied(f"the model did not load: {why}") from e
            with self.status_lock:
                self.load_error, self.loading = None, False
            first, self._loaded_once = not self._loaded_once, True
            if was_unloaded:
                self.engine.load_s = round(time.time() - t0, 1)
            if self.start_unloaded:
                write_engine_info(self.engine_info_path, engine_info_key(self.engine), self.engine)
            # the FIFO's places are the conversations the restarted engine reports: a start that came back with other
            # numbers (a different --parallel, no multi= at all) queued or over-admitted every request from here on
            places = max(1, int(getattr(self.engine, "multi", 0) or 1))
            if places != self.fifo.capacity:
                self.fifo.set_capacity(places)
            if first and self.start_unloaded:
                print(f"[tintero] the model is loaded ({time.time() - t0:.0f} s, context "
                      f"{self.engine.max_context} tokens)", flush=True)
            else:
                print("[tintero] the engine is running again", flush=True)

    def loading_needed(self) -> bool:
        """The engine is not running: the request that has its turn now waits for a load first."""
        return hasattr(self.engine, "alive") and not self.engine.alive()

    def _end_failed_load(self):
        """A load that failed (or whose checks did not pass) leaves nothing behind on the GPU: the engine it started,
        if it did, and the encoder."""
        if hasattr(self.engine, "alive") and self.engine.alive() and hasattr(self.engine, "close"):
            with contextlib.suppress(Exception):
                self.engine.close()
        if getattr(self.engine, "_supervisor", None):
            self.engine.cleanup_start()
        elif hasattr(self.engine, "abort_start"):
            self.engine.abort_start()
        self.engine.ended = True
        if isinstance(self.vision, Vision):
            with contextlib.suppress(Exception):
                self.vision.stop_encoder()

    def stop_loading(self):
        """The server is stopping: a load still in progress ends now (the request waiting for it fails)."""
        supervisor = getattr(self.engine, "_supervisor", None)
        if supervisor:
            # Also block context reloads from resurrecting an earlier plan.
            # A ready worker still gets the normal graceful QUIT.
            with supervisor.lifecycle:
                supervisor.cancel.set()
        if (self.loading or (supervisor and not self.engine.protocol_ready)) and hasattr(self.engine, "abort_start"):
            print("[tintero] stopping: the model was still loading - its engine is ended", flush=True)
            self.engine.abort_start()

    def unload(self, idle_for: float | None = None) -> str:
        """End the engine between requests: "unloaded", "not loaded", "busy" (a request is running or waiting, a context
        reload is on, or - with idle_for - one ran more recently than that) or "unsupported"."""
        if not (hasattr(self.engine, "close") and hasattr(self.engine, "restart") and hasattr(self.engine, "alive")):
            return "unsupported"
        if not self.fifo.acquire(blocking=False):        # every place: nothing runs or waits for the engine
            return "busy"
        try:
            if not self.engine.alive():
                return "not loaded"
            with self.status_lock:
                if self.status.get("busy") or self.status.get("queued") or self.active:
                    return "busy"
                if self.reload and self.reload.get("state") in ("waiting", "running"):
                    return "busy"
            if idle_for is not None and time.time() - (self.last_request_at or self.started_at) < idle_for:
                return "busy"
            # QUIT (close), then the GPU has its memory back.  (StrataEngine.stop is the request's STOP, not the engine's end.)
            self.engine.close()
            self.engine.ended = True
            pid = getattr(getattr(self.engine, "proc", None), "pid", None)
            if pid is not None:
                wait_gpu_release(pid)
            if isinstance(self.vision, Vision):         # the encoder goes with the model
                self.vision.stop_encoder()
            self.unloaded = True
            print(f"[tintero] model unloaded{f' after {idle_for:.0f} s idle' if idle_for else ''} (GPU memory and the "
                  "RAM tier given back); the next request loads it again", flush=True)
            return "unloaded"
        finally:
            self.fifo.release()

    def idle_limit(self) -> float:
        """Seconds without a request before the model unloads. Zero keeps it resident."""
        return self.idle_unload_s

    def start_idle_unload(self):
        if not hasattr(self.engine, "close"):
            return
        if self.idle_unload_s:
            print(f"[tintero] the model unloads after {self.idle_unload_s:g} s without requests", flush=True)

        def loop():
            while True:
                limit = self.idle_limit()
                time.sleep(max(1.0, min(30.0, (limit or 120.0) / 4)))
                limit = self.idle_limit()
                if not limit:
                    continue
                try:
                    self.unload(idle_for=limit)
                except Exception as e:  # noqa: BLE001 - tried again at the next turn; the thread keeps running
                    print(f"[tintero] idle unload: {e}", flush=True)
        threading.Thread(target=loop, daemon=True).start()

    def reloading(self) -> bool:
        with self.status_lock:
            return bool(self.reload) and self.reload.get("state") in ("waiting", "running")

    def context_slack(self) -> int:
        """The Inkling engine accepts the final position. Qwen4 reserves eight slots."""
        info = getattr(self.engine, "info", {}) or {}
        return 0 if info.get("engine_kind") == "ik2" else CTX_SLACK

    def context_room(self, prompt_tokens: int) -> int:
        return self.engine.max_context - self.context_slack() - prompt_tokens

    def context_limits(self) -> dict:
        """The web app's Context size: the range it offers, a reload's state and how long the last load took."""
        rng = {"min": CONTEXT_MIN,
               "max": max(self.trained_context or CONTEXT_FALLBACK_MAX, self.engine.max_context),
               "trained": self.trained_context, "tested": CONTEXT_FALLBACK_MAX}
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        return {"context": self.engine.max_context, **rng, "reload": reload,
                "load_s": getattr(self.engine, "load_s", None)}   # (the engine's last load: what a reload takes here)

    def set_context(self, n: int) -> dict:
        """Reload the engine with an n-token context (the dashboard's Context size), on a thread: after the request in
        flight; new requests get a 503 meanwhile.  A start that fails (the context does not fit) puts the old one back;
        a good one is saved into the run config, so the next start keeps it."""
        lim = self.context_limits()
        if not lim["min"] <= n <= lim["max"]:
            raise ValueError(f"the context must be between {lim['min']} and {lim['max']} tokens")
        with self.status_lock:
            if self.reload and self.reload.get("state") in ("waiting", "running"):
                raise ValueError("the model is already reloading")
            self.reload = {"state": "waiting", "from": self.engine.max_context, "to": n, "started": time.time(),
                           "error": None}
            reload = dict(self.reload)
        threading.Thread(target=self._reload, args=(reload["from"], n), daemon=True).start()
        return reload

    def _restart_with(self, n: int, cache_slots: int):
        if hasattr(self.engine, "set_context"):
            self.engine.shutdown()
            self.engine.set_context(n * cache_slots)
            self.engine.restart()
        else:                                            # the mock engine: nothing to start
            time.sleep(float(os.environ.get("MAYA_MOCK_RELOAD_S", "2")))
            self.engine.max_context = n

    def _reload(self, old: int, n: int):
        with self.fifo:                                  # the request in flight finishes first
            with self.status_lock:
                self.reload["state"] = "running"
            # Only VRAM-backed Inkling slots divide the requested context.
            info = getattr(self.engine, "info", {}) or {}
            parked = any(int(info.get(key) or 0) > 0 for key in ("slot_park_mib", "slot_disk_mib")) and int(getattr(self.engine, "multi", 0) or 0) <= 1
            cache_slots = int(info.get("cache_slots", 1)) if info.get("engine_kind") == "ik2" and not parked else 1
            if self.unloaded and hasattr(self.engine, "alive") and not self.engine.alive():
                # the model is not loaded: nothing to restart - the next load starts with the new size
                if hasattr(self.engine, "set_context"):
                    self.engine.set_context(n * cache_slots)
                self.engine.max_context = n
                self._save_context(n * cache_slots)
                print(f"[tintero] context set to {n} tokens: the model loads with it on the next request", flush=True)
                with self.status_lock:
                    self.reload.update(state="done", error=None, ended=time.time(), context=n)
                return
            print(f"[tintero] reloading the model with a {n}-token context (was {old}) ...", flush=True)
            err = None
            t0 = time.time()
            try:
                self._restart_with(n, cache_slots)
                self.engine.load_s = round(time.time() - t0, 1)
            except Exception as e:  # noqa: BLE001 - any failed start: put the old context back
                err = f"the engine did not start with a {n}-token context ({e})"
                print(f"[tintero] {err}; starting it again with {old} ...", flush=True)
                try:
                    self._restart_with(old, cache_slots)
                except Exception as e2:  # noqa: BLE001
                    err += f"; starting again with {old} failed too ({e2}) - the next request tries once more"
            places = max(1, int(getattr(self.engine, "multi", 0) or 1))   # the reloaded engine's conversations
            if places != self.fifo.capacity:
                self.fifo.set_capacity(places)
            if err is None:
                self._save_context(n * cache_slots)
                print(f"[tintero] the model runs with a {n}-token context now", flush=True)
            with self.status_lock:
                self.reload.update(state="failed" if err else "done", error=err, ended=time.time(),
                                   context=self.engine.max_context)

    def _save_context(self, n: int):
        """--max-context in the run config (its other keys as they are), so the next start keeps the new size."""
        if not self.config_path:
            return
        try:
            with self._config_lock:
                p = Path(self.config_path)
                cfg = json.loads(p.read_text(encoding="utf-8-sig"))
                args = list(cfg.get("args") or [])
                if "--max-context" in args[:-1]:
                    args[args.index("--max-context") + 1] = str(int(n))
                else:
                    args += ["--max-context", str(int(n))]
                cfg["args"] = args
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                os.replace(tmp, p)
        except (OSError, ValueError) as e:
            print(f"[tintero] could not save the new context in {self.config_path}: {e}", flush=True)

    def supports_thinking_budget(self) -> bool:
        return self.think_end_id is not None or getattr(self, "native_inkling_guard", False)

    def think_budget_info(self) -> dict:
        return {"budget": int(self.think_budget or 0), "supported": self.supports_thinking_budget(),
                "saved": bool(self.config_path)}

    def set_think_budget(self, value) -> dict:
        """Apply the budget for subsequent requests and save it to the run config if present."""
        if not self.supports_thinking_budget():
            raise ValueError("this model has no thinking budget")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not (
                value == 0 or 256 <= value <= 262144 and value == int(value)):
            raise ValueError("the thinking budget is 0 (no limit) or a whole number from 256 to 262144 tokens")
        n = int(value)
        with self._config_lock:
            saved = bool(self.config_path)
            if saved:
                p = Path(self.config_path)
                cfg = json.loads(p.read_text(encoding="utf-8-sig"))
                cfg["thinking_budget"] = n
                tmp = p.with_name(p.name + ".tmp")
                tmp.write_text(json.dumps(cfg, indent=1), encoding="utf-8")
                os.replace(tmp, p)
            self.think_budget = n
        print(f"[tintero] thinking budget: {n or 'no limit'}" + (" (saved)" if saved else ""), flush=True)
        return {"budget": n, "supported": True, "saved": saved}

    def start_telemetry(self):
        """The hardware sampler behind GET /metrics (serve/telemetry.py), recording this server's tok/s too."""
        if getattr(self, "telemetry", None) is None:
            from serve.telemetry import Telemetry
            self.telemetry = Telemetry(extra=lambda: {"tok_s": self._tok_s(), "tok_s_mean": self._tok_s_mean(),
                                                    "prefill_tok_s_mean": self._prefill_tok_s_mean()},
                                       gpu_index=int(getattr(self, "gpu_index", 0) or 0),
                                       gpu_indices=getattr(self, "gpu_indices", None),
                                       amd=getattr(self, "backend", None) == "hip",
                                       busy=lambda: bool(self.active or self.status.get("busy") or self.status.get("queued")))
            if isinstance(self.engine, StrataEngine):
                self.engine.gpu_busy = self._gpu_busy     # the stall watchdog's third sign of work
        self.start_queue_watch()

    def touch_telemetry(self) -> None:
        """A request starts: the hardware sampler returns to its once-a-second pace now (an idle server samples slower)."""
        tel = getattr(self, "telemetry", None)
        if tel is not None:
            tel.touch()

    def start_queue_watch(self):
        """A queue that has stopped moving says so, every QUEUE_WARN_S, with what holds the engine and what is waiting:
        a FIFO place that is never given back (a request waiting on an engine line that never came, a place leaked by
        an error) makes every later request wait for ever, and until this line appeared nothing said anything - the
        server looked idle, the requests piled up, and none of them expired."""
        if getattr(self, "_queue_watch", None) is not None:
            return

        def loop():
            warned = 0.0
            while True:
                time.sleep(QUEUE_TICK_S)
                try:
                    oldest, waiting = self.fifo.oldest_wait(), self.fifo.waiting()
                except Exception:  # noqa: BLE001 - a diagnostic must never end the thread
                    continue
                if not waiting or oldest < QUEUE_WEDGED_S or time.monotonic() - warned < QUEUE_WARN_S:
                    continue
                if self.loading:                        # (they wait for the model to load: a long load is no wedge)
                    continue
                warned = time.monotonic()
                with self.status_lock:
                    s = dict(self.status)
                    active = self.active
                doing = (f"a request is running ({s.get('phase') or 'working'}, {s.get('generated')} tokens so far)"
                         if s.get("busy") else "nothing is running")
                print(f"[tintero] WARNING: {waiting} request(s) have waited for the engine for up to {oldest:.0f} s and "
                      f"{doing}; {self.fifo.held_by()}, {active} request(s) counted active. A request that holds the "
                      f"engine and waits on it for ever stops every request behind it - TINTERO_REQUEST_QUIET_S / "
                      f"TINTERO_DRAIN_S bound those waits, so this line is what a wedged FIFO would look like. "
                      f"Queue state: GET /status, /metrics (queued, active).", flush=True)

        self._queue_watch = threading.Thread(target=loop, daemon=True, name="tintero-queue-watch")
        self._queue_watch.start()

    def _gpu_busy(self) -> bool:
        """Any of the engine's GPUs busier than STALL_GPU_BUSY in the telemetry's last sample (one a second)."""
        now = self.telemetry.now
        utils = [g.get("util") for g in now.get("gpus") or []] or [now.get("gpu_util")]
        return any(isinstance(u, (int, float)) and u > STALL_GPU_BUSY for u in utils)

    def _tok_s(self):
        """tok/s over the last RATE_WINDOW_S seconds, summed over the requests decoding now.  0.0 while none is.
        Every reading is also the Monitor's live Decode figure, so one above the peak decode becomes the peak."""
        with self.status_lock:
            if not self.status.get("busy"):
                return 0.0
            now = time.time()
            rate = sum(r.tok_s(now) for r in self.current_requests)
            n = sum((r.samples[-1] if r.samples else r.base or (0, 0))[1] for r in self.current_requests)
            self._note_peak(rate, n, now)
            return rate

    def _note_peak(self, tok_s, tokens, when):
        """The Monitor's peak decode (status_lock held): the highest decode rate it has shown - a running answer's live
        rate or a finished answer's - rounded as shown (0.1 tok/s), once the answers hold PEAK_MIN_TOKENS tokens."""
        tok_s = round(tok_s or 0.0, 1)
        peak = self.totals.get("peak_decode")
        if tok_s > 0 and tokens >= PEAK_MIN_TOKENS and (peak is None or tok_s > peak["tok_s"]):
            self.totals["peak_decode"] = {"tok_s": tok_s, "tokens": tokens, "time": when}

    def _tok_s_mean(self):
        """The whole-request mean since the first token (the old formula), kept so the two can be compared."""
        with self.status_lock:
            s = dict(self.status)
            r = self.latest_request if self.latest_request in self.current_requests else None
        if not s.get("busy") or r is None:
            return 0.0
        return s["generated"] / max(1e-6, time.time() - r.first_token)

    def _prefill_tok_s_mean(self):
        """Engine-reported mean over newly read tokens, excluding the cached prefix."""
        with self.status_lock:
            reading = self.status.get("busy") and self.latest_request not in self.current_requests
        return getattr(self.engine, "prefill_tok_s_mean", None) if reading else 0.0

    def metrics(self, all_requests=False) -> dict:
        """GET /metrics: what the Monitor tab shows - the engine's facts, what it is doing, the last requests, and
        the hardware (with a minute of history per series)."""
        rate = self._tok_s()                            # (first: a live rate above the peak is the peak in `totals`)
        with self.status_lock:
            s = dict(self.status)
            answering = self.latest_request in self.current_requests
            hist = list(self.history)
            totals = dict(self.totals)
            guard = dict(self.loop_guard_counts, on=bool(self.loop_guard))   # (what the loop guard did since start)
            active = self.active
            media = [dict(row) for row in self.media_preparations.values()]
            writing = len(self.current_requests)        # (of the active ones, those past their prompt)
        now = time.time()
        for row in media:
            row["elapsed_s"] = round(now - row.pop("started"), 1)
        progress = getattr(self.engine, "progress", None)
        if s.get("busy") and not answering:
            state = "reading"
        elif s.get("busy"):
            state = "generating"
        else:
            state = "unloaded" if self.unloaded else "loading" if self.loading else "idle"
        live = {"state": state, "queued": s.get("queued", 0), "active": active,  # (answering at once: --parallel)
                "media_preparation": media,
                "writing": writing,
                "phase": s.get("phase") if s.get("busy") else None,
                "prompt_tokens": s.get("prompt_tokens") if s.get("busy") else None,
                "prompt_read": None, "prompt_total": None, "generated": s.get("generated") if s.get("busy") else None,
                "max_tokens": s.get("max_tokens") if s.get("busy") else None,
                "elapsed_s": round(now - s["started"], 1) if s.get("busy") and s.get("started") else None,
                "tok_s": round(rate, 1) if state == "generating" else None,
                "tok_s_mean": round(self._tok_s_mean(), 1) if state == "generating" else None,
                "prefill_tok_s_mean": getattr(self.engine, "prefill_tok_s_mean", None) if s.get("busy") else None,
                "tok_s_window_s": RATE_WINDOW_S if state == "generating" else None}
        if state == "reading" and progress:
            live["prompt_read"], live["prompt_total"] = progress[0], progress[1]
        # the prompt the conversation cache already held (the Monitor's Context bar), from the engine's PP lines
        live["prompt_reused"] = progress[2] if s.get("busy") and progress and len(progress) > 2 else None
        engine = {"model": self.model, "max_context": self.engine.max_context,
                  "images": self.vision is not None,
                  **dict(getattr(self.engine, "info", {}) or {}),
                  "tintero_version": MAYA_VERSION, "maya_version": MAYA_VERSION,   # (maya_version: the older name)
                  "trained_context": self.trained_context,
                  **({"weights": self.weights} if self.weights else {})}
        # the drafters on (empty: drafting is off): the Monitor's Speculation says "off", or the draft acceptance
        engine["speculation"] = speculation_modes(engine)
        totals["expert_hit_rate"] = round(totals["expert_hits"] / totals["expert_lookups"], 4) \
            if totals.get("expert_lookups") else None
        with self.status_lock:
            reload = dict(self.reload) if self.reload else None
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "history": {}, "static": {}}
        hw = dict(tel["now"])
        hw.pop("vram", None)
        return {"engine": engine, "live": live, "experts": expert_residency(engine, totals),
                "requests": hist[::-1][:None if all_requests else 12],
                "requests_kept": len(hist), "totals": totals, "loop_guard": guard, "hardware": hw,
                "hardware_static": tel["static"], "history": tel["history"], "time": now, "reload": reload,
                **({"runtime_config": dict(self.runtime_config)} if self.runtime_config else {})}

    def prometheus(self) -> str:
        """GET /metrics/prometheus: the totals and what is running in Prometheus' text format, under llama-server's
        metric names (llamacpp:*) so its dashboards work unchanged; the server's own as tintero:*, each also under
        its older maya:* name for one release."""
        with self.status_lock:
            s, t, active = dict(self.status), dict(self.totals), self.active
            guard = dict(self.loop_guard_counts)
        prompt_n = t["prompt_tokens"] - t["reused"]               # what was read, as llama.cpp counts it
        prompt_s, decode_s = t["prompt_ms"] / 1000, t["decode_ms"] / 1000
        rows = [
            ("llamacpp:prompt_tokens_total", "counter", "Prompt tokens read", prompt_n),
            ("llamacpp:prompt_tokens_cached_total", "counter", "Prompt tokens the kept conversation already held",
             t["reused"]),
            ("llamacpp:prompt_seconds_total", "counter", "Prompt read time", prompt_s),
            ("llamacpp:tokens_predicted_total", "counter", "Tokens generated", t["output_tokens"]),
            ("llamacpp:tokens_predicted_seconds_total", "counter", "Generation time", decode_s),
            ("llamacpp:prompt_tokens_seconds", "gauge", "Average prompt read throughput in tokens/s",
             prompt_n / prompt_s if prompt_s else 0),
            ("llamacpp:predicted_tokens_seconds", "gauge", "Average generation throughput in tokens/s",
             t["output_tokens"] / decode_s if decode_s else 0),
            ("llamacpp:requests_processing", "gauge", "Requests running", max(active, int(bool(s.get("busy"))))),
            ("llamacpp:requests_deferred", "gauge", "Requests waiting their turn", s.get("queued") or 0),
            ("tintero:requests_total", "counter", "Requests finished", t["requests"]),
            ("tintero:expert_cache_decode_hits_total", "counter", "Decode expert lookups the VRAM cache held",
             t["expert_hits"]),
            ("tintero:expert_cache_decode_lookups_total", "counter", "Decode expert lookups through the VRAM cache",
             t["expert_lookups"]),
            ("tintero:expert_upload_mib_total", "counter", "Expert MiB uploaded to VRAM", t["expert_upload_mib"]),
            ("tintero:expert_disk_read_mib_total", "counter", "Expert MiB read from disk", t["expert_disk_mib"]),
            ("tintero:doorbell_stalls_total", "counter", "Qwen4 doorbell rounds repeated after a stall",
             t["doorbell_stalls"]),
            ("tintero:decode_peak_tokens_seconds", "gauge",
             f"The fastest answer's generation throughput in tokens/s ({PEAK_MIN_TOKENS} tokens or more)",
             (t.get("peak_decode") or {}).get("tok_s") or 0),
            ("tintero:engine_alive", "gauge", "1 while the engine process runs",
             int(self.engine.alive()) if hasattr(self.engine, "alive") else 1),
            ("tintero:loop_guard_detected_total", "counter", "Loops the loop guard saw in answers", guard["detected"]),
            ("tintero:loop_guard_penalised_total", "counter",
             "Loops broken by dropping the repeats and a short repetition penalty", guard["penalised"]),
            ("tintero:loop_guard_thinking_closed_total", "counter", "Loops in the thinking that closed it",
             guard["thinking_closed"]),
            ("tintero:loop_guard_stopped_total", "counter", "Answers the loop guard ended (a loop that came back)",
             guard["stopped"]),
            ("tintero:loop_guard_tool_repeats_total", "counter",
             "Tool calls made again and again with the same result that got a note after them", guard["tool_repeats"]),
            ("tintero:loop_guard_tool_blocked_total", "counter",
             "Tool calls the loop guard did not let out (made again after its notes)", guard["tool_blocked"]),
            ("tintero:loop_guard_kept_going_total", "counter",
             "Answers that would have ended the turn with nothing in a conversation that repeats itself, kept going",
             guard["kept_going"]),
            ("tintero:loop_guard_collapsed_total", "counter",
             "Prompts the loop guard left the model's repeats out of (a conversation that repeats itself)",
             guard["collapsed"]),
        ]
        for category, values in (("cache", self.responses.stats()), ("jobs", self.response_jobs.stats())):
            gauges = {"entries", "blocks", "bytes", "inflight_bytes", "peak_inflight_bytes", "max_entries",
                      "max_bytes", "ttl_s", "records", "running", "queued", "event_bytes", "readers"}
            rows += [(f"tintero:responses_{category}_{key}", "gauge" if key in gauges else "counter",
                      f"Responses {category} {key}", value) for key, value in values.items()]
        rows += [("maya:" + name[len("tintero:"):], kind, help_ + " (older name of " + name + ")", value)
                 for name, kind, help_, value in rows if name.startswith("tintero:")]
        return "".join(f"# HELP {name} {help_}\n# TYPE {name} {kind}\n{name} {value}\n"
                       for name, kind, help_, value in rows)

    def v1_status(self) -> dict:
        """GET /v1/status: what this server is and does, for a client that would rather ask than guess (a front-end
        that polls its OpenAI-compatible server's status, collabosm's for one): the model and its window, images,
        the APIs, what is running, and the last request's timings in llama.cpp's names.  /metrics has the rest."""
        with self.status_lock:
            s, totals = dict(self.status), dict(self.totals)
            last_t, last_at = (dict(self.last_timings) if self.last_timings else None), self.last_request_at
            active = self.active
        tel = self.telemetry.snapshot() if getattr(self, "telemetry", None) else {"now": {}, "static": {}}
        hw, static = tel.get("now") or {}, tel.get("static") or {}
        places = max(1, int(getattr(self.engine, "multi", 0) or 0))   # requests the engine answers at once

        def scaled(v, unit, digits=0):
            return round(v / unit, digits) if isinstance(v, (int, float)) else None

        busy, ctx = bool(s.get("busy")), self.engine.max_context
        images = self.vision is not None
        out = {
            "service": "tintero", "model": self.model,
            "engine": (getattr(self.engine, "info", {}) or {}).get("version"),
            "started": int(self.started_at), "uptime_s": int(time.time() - self.started_at),
            "cache_max_tokens": ctx,
            "context": {"native": ctx, "max_positions": ctx},
            "concurrency": {"serving": places, "requested": places},   # more than that wait their turn
            "dialects": ["/v1/chat/completions", "/v1/responses", "/v1/messages"],
            "responses": {"cache": self.responses.stats(), "jobs": self.response_jobs.stats(),
                          "structured_outputs": {"mode": "validate-before-publish", "schema_draft": "2020-12",
                                                 "constrained_decoding": False}},
            "vision": {"enabled": images, "available": images},
            "activity": {"requests": totals["requests"] + max(int(busy), active),
                         "in_flight": max(int(busy), active) + int(s.get("queued") or 0),
                         # the FIFO's state: a queue whose first waiter is old while nothing runs is stuck, not busy
                         "queue": {"waiting": int(s.get("queued") or 0),
                                   "first_waited_s": round(self.fifo.oldest_wait(), 1),
                                   "places": self.fifo.capacity},
                         "last_request_at": int(last_at) if last_at else None},
            "last_timings": last_t,
            "machine": {
                "at": int(time.time()),
                "gpu": {"name": static.get("gpu_name"), "used_mib": scaled(hw.get("gpu_mem_used"), 2 ** 20),
                        "total_mib": scaled(hw.get("gpu_mem_total"), 2 ** 20), "util_pct": hw.get("gpu_util"),
                        "temp_c": hw.get("gpu_temp"), "power_w": hw.get("gpu_power")} if static.get("gpu_name") else None,
                "ram": {"used_gib": scaled(hw.get("ram_used"), 2 ** 30, 1),
                        "total_gib": scaled(hw.get("ram_total"), 2 ** 30, 1)} if hw.get("ram_total") else None}}
        if self.mongrel_kv_policy.enabled:
            mk_fmts = _mongrel_kv_supported_formats(self)
            if mk_fmts:
                out["supports_mongrel_kv_v2"] = True
                out["mongrel_kv_formats"] = mk_fmts
        return out

    def prepare(self, messages, tools, kwargs, max_new=None, cancel=None, guard=None, media_stream=None):
        """-> (ids, thinking, max_new). An unset or non-positive max_new (some clients send -1) means "unlimited":
        the rest of the context.  A tool_choice that requires a call ("_force_tool": "" any, else the tool's name)
        starts the answer with the call's opening, thinking off; that text goes back in kwargs["_prefill"] for run().
        With the loop guard (`guard`, else the server's) a tool call the model keeps making with the same result gets
        a note after that result (_tool_repeat); one it made again after TOOL_NUDGES such notes is blocked in this
        answer (kwargs["_blocked"] for run(), _block_suffixes); and in a conversation that repeats itself an answer
        may not end the turn short (kwargs["_blocked"]["_keep"], _keep_suffix)."""
        on = self.loop_guard if guard is None else guard
        blocked = loop_guard.tool_blocked(messages) if on else {}
        looping = bool(blocked) or bool(on and loop_guard.echoes(messages))
        asked = messages                            # (the request's own, before the prompt leaves anything out)
        if on:
            noted = self._tool_repeat(messages)
            if blocked and len(noted) == len(messages) and messages and messages[-1].get("role") == "user" \
                    and loop_guard.go_on(messages[-1]):     # "continue": which calls stay blocked, said at once
                noted = messages + [{"role": "user", "content": loop_guard.blocked_note(blocked)}]
            messages = self._collapse(messages) + noted[len(messages):]
        kwargs.pop("_qwen4_system", None)
        given, force = kwargs, kwargs.get("_force_tool")
        kwargs = {k: v for k, v in kwargs.items() if k != "_force_tool"}
        inkling = getattr(self.template, "inkling", False)
        required_any = False
        if force is not None and tools:
            if inkling and not force:
                only = ((tools[0].get("function") if isinstance(tools[0].get("function"), dict) else tools[0]).get("name")
                        if len(tools) == 1 and isinstance(tools[0], dict) else "")
                if isinstance(only, str) and only:
                    force = only
                else:
                    # Inkling puts the tool name before <|content_invoke_tool_json|>, so a bare <|message_model|>
                    # cannot force a call when several tools are offered (it leaves <|content_thinking|> open and
                    # traps thinking_off in empty-thinking loops). Keep thinking intact and instruct a tool call.
                    required_any = True
            if not required_any:
                kwargs["enable_thinking"] = False
        if self.default_effort and "reasoning_effort" not in kwargs and "enable_thinking" not in kwargs:
            kwargs = {**kwargs, **effort_kwargs(self.default_effort)}
        if required_any:
            messages = with_system_note(
                messages,
                "You must call one of the available tools to answer this request. Do not respond with plain text alone.",
            )
        prefill = ""
        if force is not None and tools and not required_any:
            if getattr(self.template, "nemochonk", False):
                prefill = "[TOOL_CALLS]" + (force + "[ARGS]" if force else "")
            elif inkling:
                # Inkling 2: a call is a model message of its own, <|message_model|>NAME<|content_invoke_tool_json|>
                # {"name": .., "args": ..}: the prompt opens it; the parser reads it through InklingRewriter
                prefill = "<|message_model|>" + force + "<|content_invoke_tool_json|>"
            else:
                if "<arg_key>" in self.template.source:
                    prefill = CALL_START + (force or "")
                else:
                    prefill = CALL_START + "\n" + (f"<function={force}>\n" if force else "")
        if inkling and (
                kwargs.get("enable_thinking") is False or kwargs.get("reasoning_effort") in ("none", 0)):
            if not self.native_inkling_guard:
                raise ValueError("disabling Inkling thinking requires single-token segment markers")
            kwargs["enable_thinking"] = False
            if not tools:
                prefill = INK_MODEL + INK_TEXT
        given["_prefill"] = prefill
        given["_blocked"] = self._block_suffixes(blocked, tools, kwargs) if blocked and force is None else None
        if looping and tools and force is None and not loop_guard.answers_user(asked):   # (an answer to the user ends)
            keep = self._keep_suffix(tools, kwargs)
            if keep is not None:                     # (+ what the model said before: stops_short's `seen`)
                given["_blocked"] = {**(given["_blocked"] or {}), "_keep": keep + (loop_guard.said_before(asked),)}
        self.embeddings.path = None
        media = media_of(messages)
        if media:
            if self.vision is None and inkling:
                # Inkling 2: tintero has no vision tower of its own (the GGUF leaves it out); with a "vision" entry in
                # the config the image encoder (maya-vision and unsloth's mmproj) reads the pictures
                raise ValueError(f"{self.model} on tintero reads text only without the image encoder (a \"vision\" "
                                 "entry in its config: tintero-vision and the model's mmproj file), so it cannot read "
                                 "images or videos: send the request without them (describe the picture in text "
                                 "instead)")
            if (inkling or getattr(self.template, "qwen4", False) or getattr(self.template, "nemochonk", False)) and any(
                    kind == "video" for kind, _ in media):
                raise ValueError(f"{self.model} reads pictures, not videos")
            if self.vision is None:
                raise ValueError("this server was started without a vision encoder, so it cannot read images or videos")
        mk_req = given.get("_mongrel_kv")
        mk_active = mk_req is not None
        mk_span = (mk_req.pos_offset + mk_req.n_tokens) if mk_req is not None else 0
        if mk_active:
            kwargs = {**kwargs, "enable_thinking": False}
            kwargs.pop("reasoning_effort", None)
            kwargs.pop("effort", None)
            kwargs.pop("effort_name", None)
        isolate_reasoning = mk_active or bool(given.get("cache_salt")) or bool(self.api_key)
        messages = self._restore_reasoning(messages) if not isolate_reasoning else messages
        ids = self._as_written(self.render_ids(messages, tools, kwargs, prefill))   # (Qwen3.x: the model's own ids)
        if not media and not mk_active:
            hint = self._qwen4_system_prefix(messages, tools, kwargs, ids)
            if hint is not None:
                given["_qwen4_system"] = hint
        combined = None
        with contextlib.ExitStack() as preparation:
            if media:
                # The final count needs embeddings. The placeholder prompt is a lower bound.
                if self.engine.max_context > 0:
                    self._completion_budget(mk_span + len(ids), max_new)
                for _, src in media:
                    check_media_cancel(cancel)
                    Vision.check_source(src)
                if media_stream is not None:
                    preparation.enter_context(media_stream())
                enc, combined = preparation.enter_context(self._media_embeddings(media, cancel))
                ids = self._expand_media(ids, enc, inkling)
            max_new = self._completion_budget(mk_span + len(ids), max_new)
            thinking = False if mk_active else (kwargs.get("enable_thinking", True) is not False)
            if thinking and self.think_end_id is not None:
                # (the engine ends at its EOS token: a marker the model quotes inside its thinking would end the turn
                # there - run() goes on from the quote with THINK_NOTE, if the template opens the next thinking)
                resume = self._keep_suffix(tools, kwargs, THINK_NOTE)
                if resume is not None and resume[1]:
                    given["_think_resume"] = resume
        self.embeddings.path = combined
        return ids, thinking, max_new

    def clear_embeddings(self):
        path = getattr(self.embeddings, "path", None)
        if path is not None:
            self.embeddings.path = None
            Path(path).unlink(missing_ok=True)

    def _completion_budget(self, prompt_tokens, max_new):
        if self.engine.max_context <= 0:   # (a reload / /models/load: the start has not reported its context yet)
            raise BadBody(503, "the model is starting; try again in a moment")
        slack = self.context_slack()
        room = self.context_room(prompt_tokens)
        if max_new is None or max_new <= 0 or (self.fit_max_tokens and room < 1):
            if room < 1:
                slack_note = f" ({slack} reserved)" if slack else ""
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens{slack_note}; prompt "
                                      f"({prompt_tokens} tokens) leaves no room to answer in the context; requests are "
                                      "never truncated")
            max_new = room
        elif max_new > room:
            if not self.fit_max_tokens:
                avail = max(0, room)
                slack_note = f" ({slack} reserved, {avail} available)" if slack else f" ({avail} available)"
                raise ContextOverflow(f"maximum context length is {self.engine.max_context} tokens{slack_note}; prompt "
                                      f"({prompt_tokens} tokens) + max tokens ({max_new}) exceeds the context; requests "
                                      "are never truncated")
            max_new = max(1, room)          # --fit-max-tokens: a shorter completion beats a 400
        return max_new

    @contextlib.contextmanager
    def _media_embeddings(self, media, cancel):
        key = object()
        row = {"stage": "loading", "completed": 0, "total": len(media),
               "images": sum(kind == "image" for kind, _ in media), "videos": sum(kind == "video" for kind, _ in media),
               "started": time.time()}
        combined = None

        def progress(stage, completed):
            with self.status_lock:
                row.update(stage=stage, completed=completed)
            print(f"[tintero] media preparation: {stage}, {completed}/{len(media)} items", flush=True)

        with self.status_lock:
            self.media_preparations[key] = row
        try:
            # Fetch remote sources before joining the engine queue. No encoder or GPU work depends on a slow download.
            with contextlib.ExitStack() as sources:
                staged = []
                downloads = None
                for kind, src in media:
                    check_media_cancel(cancel)
                    if src.startswith(("http://", "https://")):
                        if downloads is None:
                            progress("loading", 0)
                            downloads = Path(sources.enter_context(tempfile.TemporaryDirectory(dir=self.vision.dir)))
                        dest = downloads / str(len(staged))
                        try:
                            with Vision.open_url(src) as response, dest.open("wb") as file:
                                while data := response.read1(1 << 20):
                                    check_media_cancel(cancel)
                                    file.write(data)
                        except OSError as e:
                            raise ValueError(f"the {kind} source could not be loaded") from e
                        src = str(dest)
                    staged.append((kind, src))
                check_media_cancel(cancel)
                progress("queued", 0)
                enc = []
                with self._turn([False, False], cancel, units=None):
                    check_media_cancel(cancel)
                    progress("encoding", 0)
                    self.ensure_engine()
                    combined = self.vision.dir / f"req-{uuid.uuid4().hex[:12]}.sve"
                    with combined.open("wb") as out:
                        for kind, src in staged:
                            check_media_cancel(cancel)
                            encode = self.vision.encode if kind == "image" else self.vision.encode_video
                            path, counts = encode(src, cancel=cancel)
                            check_media_cancel(cancel)
                            with path.open("rb") as cached:
                                while block := cached.read(1 << 20):
                                    check_media_cancel(cancel)
                                    out.write(block)
                            enc.append((kind, counts))
                            progress("encoding", len(enc))
            progress("assembling", len(enc))
            yield enc, combined
        except BaseException:
            if combined is not None:
                combined.unlink(missing_ok=True)
            if cancel is not None and cancel.is_set():
                progress("cancelled", row["completed"])
            raise
        finally:
            with self.status_lock:
                del self.media_preparations[key]

    def _expand_media(self, ids, enc, inkling):
        if getattr(self.template, "nemochonk", False):
            from serve.nemochonk import expand_images
            return expand_images(ids, enc)
        image_pad, image_start = IMAGE_PAD, VISION_START
        video_pad, video_start = "<|video_pad|>", VISION_START
        if inkling:
            # Inkling 2 writes <|content_image|><|unused_200054|><|end_message|>: the one placeholder becomes the
            # picture's image tokens (each takes one of the encoder's rows); pictures only
            image_pad, image_start = "<|unused_200054|>", "<|content_image|>"
        pad = self.tok.encode(image_pad, parse_special=True)[0]
        start = self.tok.encode(image_start, parse_special=True)[0]
        vp = vstart = iend = None
        if not inkling:
            vp = self.tok.encode(video_pad, parse_special=True)[0]
            vstart = self.tok.encode(video_start, parse_special=True)[0]
            # every frame is an independent image: the image's own begin / end markers around its pads
            iend = self.tok.encode("<|vision_end|>", parse_special=True)[0]
        frame = (start, pad, iend)
        literal = self.tok.encode(image_pad, parse_special=False)
        encoded = [e for kind, e in enc if kind == "image"]
        # one <|image_pad|> per image -> one per image token.  Only the markers the template writes for an image
        # (right after <|vision_start|>) are images: the same text inside a message (an agent reading these docs,
        # #150) is kept as plain text, or it took an image's place and the counts no longer matched.
        out, k = [], 0
        for j, t in enumerate(ids):
            if t == pad and j > 0 and ids[j - 1] == start and k < len(encoded):
                out += [pad] * encoded[k]
                k += 1
            elif t == pad:
                out += literal
            else:
                out.append(t)
        if k != len(encoded):
            raise ValueError("the prompt and its images do not match")
        ids = out
        # each <|video|> marker -> its frames, every frame an independent image wrapped in the image's own
        # markers (a video is read as a row of pictures; no timestamp text between the frames)
        videos = [e for kind, e in enc if kind == "video"]
        if videos:
            vliteral = self.tok.encode(video_pad, parse_special=False)
            out, k = [], 0
            for j, t in enumerate(ids):
                if t == vp and j > 0 and ids[j - 1] == vstart and k < len(videos):
                    for n in videos[k]:
                        out += [frame[0]] + [pad] * n + [frame[2]]
                    k += 1
                elif t == vp:
                    out += vliteral
                else:
                    out.append(t)
            if k != len(videos):
                raise ValueError("the prompt and its videos do not match")
            ids = out
        return ids

    def chat_prompt(self, req: dict):
        """A chat request's template messages, tools and kwargs as prepare() gets them (the run config's thinking
        level included), for measuring its prompt without running it."""
        messages, tools, kw = openai_to_messages(req, tool_links=getattr(self.template, "tool_links", False))
        kw = {k: v for k, v in kw.items() if k != "_force_tool"}
        if mcp_requested(req) and self.mcp is not None:
            own = {t.get("name") for t in tools or []}
            tools = (tools or []) + self.mcp.template_tools(exclude=own) or None
        if self.default_effort and "reasoning_effort" not in kw and "enable_thinking" not in kw:
            kw = {**kw, **effort_kwargs(self.default_effort)}
        return messages, tools, kw

    def tokenize(self, req: dict) -> dict:
        """POST /tokenize (llama.cpp's and vLLM's): the ids of `content` (llama.cpp's name) or `prompt` (vLLM's), or
        of a chat request's whole prompt (`messages`, with its `tools`: chat_prompt, as /api/tokens counts it - a
        picture as its marker).  A special token's text in the text is that token unless parse_special is false;
        add_special (or add_special_tokens) puts the tokenizer's BOS first."""
        if "messages" in req:
            messages, tools, kw = self.chat_prompt(req)
            ids = self.render_ids(messages, tools, kw)
        else:
            text = req.get("content", req.get("prompt"))
            if not isinstance(text, str):
                raise ValueError("tokenize needs content (or prompt) as a string, or messages")
            ids = self.tok.encode(text, parse_special=req.get("parse_special", True) is not False)
            bos = (getattr(self.tok, "special_ids", None) or {}).get("bos")
            if (req.get("add_special") or req.get("add_special_tokens")) and bos is not None:
                ids = [bos] + ids
        return {"tokens": ids, "count": len(ids), "max_model_len": self.engine.max_context}

    def detokenize(self, req: dict) -> dict:
        """POST /detokenize: the text of `tokens`, as `content` (llama.cpp's name) and `prompt` (vLLM's)."""
        ids = req.get("tokens")
        if not isinstance(ids, list) or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0 for t in ids):
            raise ValueError("detokenize needs tokens as a list of token ids")
        text = self.tok.decode(ids)
        return {"content": text, "prompt": text}

    @staticmethod
    def _say_malformed(parser):
        """A tool call the parser could not read (it went out as text, or as an incomplete call: OutputParser): the
        whole body in the server window (#613)."""
        while parser.malformed:
            body = parser.malformed.pop(0)
            print(f"[tintero] a malformed tool call, sent on as written instead of failing the answer "
                  f"({len(body)} characters): {body!r}", flush=True)

    def _note(self, n, evs, stat):
        with self.status_lock:
            s = self.status
            s["generated"] = n
            now = time.time()
            if stat.first_token is None:
                stat.first_token = now
                self.current_requests.add(stat)
            stat.note(now, n)                           # this request's window over the last RATE_WINDOW_S
            for ev in evs:
                if ev.kind == "reasoning":
                    s["phase"] = "thinking"
                elif ev.kind == "content":
                    s["phase"] = "answering"
                elif ev.kind == "tool_start":
                    s["phase"], s["tool"] = f"writing a tool call: {ev.call.name}", ev.call.name
                elif ev.kind == "tool_call":
                    s["phase"] = "tool call complete"
                s["tail"] = (s["tail"] + (ev.text or ""))[-600:]

    def _progress(self, last_print, every=1.0):
        """A progress line in the server window every `every` seconds while a request runs."""
        now = time.time()
        if now - last_print < every:
            return last_print
        with self.status_lock:
            s = dict(self.status)
            r = self.latest_request if self.latest_request in self.current_requests else None
        el = now - s.get("started", now)
        if r is None:
            pr = getattr(self.engine, "progress", None)   # (position reached, prompt tokens): a reused prefix counts
            done = f"{pr[0]:,} of {pr[1]:,}" if pr and pr[1] else f"{s.get('prompt_tokens', 0):,}"   # as read
            print(f"[tintero] reading the prompt: {done} tokens, {el:.0f} s so far", flush=True)
        else:
            rate = s["generated"] / max(1e-6, now - r.first_token)
            print(f"[tintero] {s['phase']}: {s['generated']} of max {s.get('max_tokens')} tokens, {rate:.1f} tok/s, "
                  f"{el:.0f} s", flush=True)
        return now

    @contextlib.contextmanager
    def _turn(self, hold, cancel=None, units=1):
        """The engine's turn for one request: the FIFO, given back at the end unless a fair slice already did.  The
        place is taken (and given up) inside the try: an exception while waiting - a FIFO that throws instead of
        waiting - left it in the line for ever, and every request behind it waited for a turn nothing would take."""
        place = None
        try:
            if hold[0]:
                pass                                    # (the turn taken already: _queue_wait's, with keep-alives)
            elif cancel is None:
                self.fifo.acquire(units=units)
                hold[0] = True
            else:
                place = self.fifo.enqueue(units=units)
                while not cancel.is_set():
                    if self.fifo.wait_turn(place, timeout=0.05):
                        hold[0] = True
                        break
            yield
        finally:
            if place is not None:
                self.fifo.leave(place)
            if hold[0]:
                hold[0] = False
                self.fifo.release(units=units)

    def _queue_wait(self, hold, cancel, units=1) -> Iterator[tuple[str, object]]:
        """A request's wait in the FIFO for its first turn, as ("ping", None) every QUEUE_PING_S - the streams write
        them as SSE comments (": keep-alive"), which every client's parser ignores (#483: a request queued behind a
        long answer sent nothing at all, and a client with a stream-idle timeout gave up on a turn that was only
        waiting).  hold[0] is True once the turn is this request's (_turn then holds it and gives it back); a client
        that goes away meanwhile - the GeneratorExit at a ping - gives its place back here."""
        if cancel is None:                              # (no way to leave the line: _turn waits as before)
            return
        every = queue_ping_seconds()
        place = self.fifo.enqueue(units=units)
        try:
            last = time.monotonic()
            while not cancel.is_set():
                if self.fifo.wait_turn(place, timeout=0.05):
                    hold[0] = True
                    return
                if time.monotonic() - last >= every:
                    last = time.monotonic()
                    yield "ping", None
        finally:
            if not hold[0]:
                self.fifo.leave(place)

    @staticmethod
    def _resumed_sampling(sampling, produced):
        """The sampling for an engine call that goes on after `produced`: the thinking budget counts from where it got
        to (and is gone once the thinking was closed)."""
        tb = (sampling or {}).get("_think_budget")
        if not (isinstance(tb, int) and tb > 0):
            return sampling
        smp = dict(sampling)
        if (sampling or {}).get("_think_end") in produced:
            smp.pop("_think_budget", None)
            smp.pop("_think_end", None)
            smp.pop("_think_soft", None)
            smp.pop("_think_stops", None)
        else:
            smp["_think_budget"] = max(1, tb - len(produced))
            if isinstance(smp.get("_think_soft"), int):
                smp["_think_soft"] = max(1, smp["_think_soft"] - len(produced))
        return smp

    def _closed_as_rendered(self, ids, produced, think_end):
        """The tokens the engine goes on from when the SERVER closes the thinking (its budget at a sentence's end):
        `produced` (all reasoning; the prompt ends in the open <think>\\n) + think_end - written for a Qwen3.x template
        as that template renders the turn in the next request's history, `<think>\\n` + reasoning.strip() +
        `\\n</think>\\n\\n` + the answer.  The bare close (`...end.</think>`) read back as other text there, so the
        next message read the whole answer again.  Only the reasoning's trailing whitespace is written anew (the
        tokens before it stay the engine's, so it goes on from its session or a checkpoint just before); what the
        client got is not changed (the template strips the reasoning's outer whitespace).  None: as before (another
        template, or a prompt / reasoning this does not apply to)."""
        if not getattr(self.template, "qwen", False) or not produced:
            return None
        tok = self.tok
        nl, open_ = tok.encode("\n"), tok.encode("<think>", parse_special=True)
        if len(nl) != 1 or len(open_) != 1 or len(ids) < 2 or list(ids[-2:]) != [open_[0], nl[0]]:
            return None
        if any(t in self._special_ids() for t in produced):
            return None
        try:
            raw = b"".join(tok.token_bytes(t) for t in produced)
            text = raw.decode("utf-8")
        except (UnicodeDecodeError, AttributeError, KeyError, IndexError):
            return None
        body = text.strip()
        if not body or text[0].isspace():   # (leading whitespace: the next render starts the reasoning otherwise)
            return None
        want = body.encode("utf-8")
        c, have = len(produced), len(raw)
        while c > 0 and have > len(want):     # the tokens past the reasoning's last non-blank character go ...
            c -= 1
            have -= len(tok.token_bytes(produced[c]))
        while c > 0:                          # ... and one split inside a character too
            try:
                rest = want[have:].decode("utf-8")
                break
            except UnicodeDecodeError:
                c -= 1
                have -= len(tok.token_bytes(produced[c]))
        else:
            rest = body
        return list(produced[:c]) + tok.encode(rest + "\n") + [think_end] + tok.encode("\n\n")

    def _special_ids(self) -> set:
        """The vocabulary's control / user-defined tokens (<|im_end|>, </think>, ...)."""
        sp = getattr(self, "_special_id_set", None)
        if sp is None:
            types = getattr(self.tok, "token_types", None) or []
            sp = self._special_id_set = {i for i, t in enumerate(types) if t in (3, 4)}
        return sp

    def _note_written(self, ids, produced, emb) -> None:
        """A finished answer's tokens as the engine read and wrote them (prompt + answer up to its end-of-turn token),
        for _as_written: Qwen3.x templates, text prompts, answers that ended at a stop token.  One per conversation (a
        remembered answer this one goes on from is at its start, so it goes), the last 12 kept - as many as the engine
        parks: with 4 answers, a few turns of another conversation (Pi and Hermes taking turns) left a parked one
        tokenized again, the engine's parked copy no longer matched and the whole conversation was read again."""
        if not getattr(self.template, "qwen", False) or emb or not produced or produced[-1] not in self.stop_ids or \
                not hasattr(self.tok, "token_bytes"):
            return
        seq = array.array("i", ids)
        seq.extend(produced)
        kept = [w for w in (getattr(self, "_written", None) or []) if len(w) > len(seq) or seq[:len(w)] != w]
        self._written = [seq] + kept[:11]

    def _as_written(self, new: list[int]) -> list[int]:
        """THE HISTORY IN THE MODEL'S OWN TOKENS.  A model does not always write the ids its tokenizer would give its
        text (`\\n -(` written as `\\n `+`-(`, ...), so the next request's history - the same text, tokenized again -
        left the session at the first such spot and the engine read the rest of the answer again (an ISO-8601 parser's
        thinking: 2,055 of 2,134 tokens).  Where the new prompt holds a remembered answer's text byte for byte (and
        the same special tokens), the engine's ids go in its place - the text the model reads is unchanged.  Qwen3.x
        templates only (_note_written).  Anything unexpected: the prompt as rendered (never a failed request)."""
        try:
            return self._as_written_ids(new)
        except Exception as e:  # noqa: BLE001
            print(f"[tintero] the history's own ids were not used ({type(e).__name__}: {e})", flush=True)
            return new

    def _as_written_ids(self, new: list[int]) -> list[int]:
        flat = array.array("i", new)
        part = None                                   # (seq, end in seq, end in new, k): a copy the client changed
        for seq in getattr(self, "_written", None) or []:
            m = min(len(new), len(seq))
            k = 0
            while k < m and seq[k:k + 4096] == flat[k:k + 4096]:   # (whole blocks compared in C, then id by id)
                k += 4096
            k = min(k, m)
            while k < m and new[k] == seq[k]:
                k += 1
            if k == len(seq):
                return new                    # (it goes on from all of it already)
            # (k can be in an OLDER answer, one no longer kept on its own: seq still has the ids it was written in,
            #  new has them tokenized again; so the text is compared from there, not only from the last answer on)
            tb = self.tok.token_bytes
            # (another conversation's answer: its text leaves this one's at once - skip it before joining all of it)
            head_s, head_n = b"".join(tb(t) for t in seq[k:k + 32]), b"".join(tb(t) for t in new[k:k + 32])
            if head_s[:len(head_n)] != head_n[:len(head_s)]:
                continue
            want = b"".join(tb(t) for t in seq[k:])
            got, j = 0, k
            while j < len(new) and got < len(want):
                got += len(tb(new[j]))
                j += 1
            have = b"".join(tb(t) for t in new[k:j])
            sp = self._special_ids()
            if got == len(want) and have == want and \
                    [t for t in seq[k:] if t in sp] == [t for t in new[k:j] if t in sp]:
                return seq.tolist() + new[j:]
            # The client's copy leaves the remembered text further on (a loop guard's cut, an answer it edited): the
            # model's ids still go in up to there - all or nothing left the history at the first OLD answer the model
            # wrote in other ids, and the engine read every answer since again (29K and 167K of a 186K and a 209K).
            cut = self._written_cut(seq, new, k, want, have, sp)
            if cut and (part is None or cut[1] > part[2]):
                part = (seq, cut[0], cut[1], k)
        if part is not None:
            seq, s_end, n_end, k = part
            print(f"[tintero] the history's own ids up to token {n_end}: there the client's copy leaves the answer "
                  f"remembered ({len(seq)} tokens; the ids part at {k})", flush=True)
            return seq[:s_end].tolist() + new[n_end:]
        return new

    def _written_cut(self, seq, new, k, want: bytes, have: bytes, sp) -> tuple[int, int] | None:
        """(end in seq, end in new) of the longest stretch from k where both hold the same bytes, ending where a token
        ends in both and with the same special tokens at the same places; None when it is empty."""
        a, b = memoryview(want), memoryview(have)
        n = min(len(a), len(b))
        lo, hi = 0, n
        if a[:n] != b[:n]:
            while hi - lo > 1:                        # (a[:lo] == b[:lo] and a[:hi] != b[:hi])
                mid = (lo + hi) // 2
                if a[:mid] == b[:mid]:
                    lo = mid
                else:
                    hi = mid
            n = lo
        tb = self.tok.token_bytes

        def ends(ids):                                # {byte offset where a token ends: index after it}, specials
            out, special, off = {}, {}, 0
            for i in range(k, len(ids)):
                if ids[i] in sp:
                    special[off] = ids[i]
                off += len(tb(ids[i]))
                if off > n:
                    break
                out[off] = i + 1
            return out, special

        s_ends, s_sp = ends(seq)
        n_ends, n_sp = ends(new)
        apart = [o for o in set(s_sp) ^ set(n_sp) | {o for o in set(s_sp) & set(n_sp) if s_sp[o] != n_sp[o]}]
        limit = min(apart, default=n)                 # (a cut at a special token keeps it out of both)
        common = [o for o in s_ends if o in n_ends and o <= limit]
        if not common:
            return None
        o = max(common)
        return s_ends[o], n_ends[o]

    def _loop_guard_on(self, sampling) -> bool:
        """The loop guard for this request: its own "loop_guard" when it sends one, else the server's."""
        own = (sampling or {}).get("loop_guard")
        return own if isinstance(own, bool) else bool(self.loop_guard)

    def _guard_piece(self):
        """The text of a token for the loop guard's tool-call markers: incremental (a character split across tokens
        whole), and a tokenizer without bytes decodes the token alone (no decode of the whole answer a token)."""
        d = Detokenizer(self.tok)
        return d.push if d.inc is not None else (lambda t: self.tok.decode([t]))

    def _block_suffixes(self, blocked, tools, kwargs):
        """{(name, args): (ToolRepeat, ids, thinks)}: for each blocked call (loop_guard.tool_blocked) the prompt that
        follows the model's completed tool-call block when the server answers it itself - its turn close, the tool
        result loop_guard.block_result, a user message loop_guard.block_note and the next assistant turn's opening
        (`thinks`: that opening is an open thinking block, which run() starts with loop_guard.block_steer).  None for
        a template with no supported call boundary or one that does not render a turn as a prefix of the next."""
        call_end = CALL_END
        if getattr(self.template, "inkling", False):
            call_end = INK_END
        out = {}
        for key, rep in blocked.items():
            call = {"id": "call_loop_guard", "type": "function",
                    "function": {"name": key[0], "arguments": json.loads(key[1])}}
            head = [{"role": "user", "content": "."}, {"role": "assistant", "content": "", "tool_calls": [call]}]
            tail = [{"role": "tool", "tool_call_id": "call_loop_guard", "content": loop_guard.block_result(rep)},
                    {"role": "user", "content": loop_guard.block_note(rep)}]
            try:
                p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
                f = self.template.render(head + tail, tools=tools, **kwargs)
            except Exception as e:                  # (a template that wants more than this: notes only)
                print(f"[tintero] loop guard: cannot block `{rep.name}` with this template ({e})", flush=True)
                return None
            if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
                f += "</think>"                     # (as render_ids)
            if not f.startswith(p) or call_end not in p:
                return None
            out[key] = (rep, self.tok.encode(p[p.rindex(call_end) + len(call_end):] + f[len(p):], parse_special=True),
                        self._opens_thinking(f))
        return out

    def _keep_suffix(self, tools, kwargs, note=loop_guard.KEEP_NOTE):
        """(ids, thinks): the prompt that follows the model's own last words when it would end its turn short in a
        conversation that repeats itself (loop_guard.stops_short) - the template's turn end, a user message
        `note` (default loop_guard.KEEP_NOTE) and the next assistant turn's opening (`thinks`: an open thinking
        block).  None for a template that does not render a turn as a prefix of the next."""
        mark = "\u2063keep\u2063"                  # (the model's words, wherever the template puts them)
        head = [{"role": "user", "content": "."}, {"role": "assistant", "content": mark}]
        try:
            p = self.template.render(head, tools=tools, **{**kwargs, "add_generation_prompt": False})
            f = self.template.render(head + [{"role": "user", "content": note}], tools=tools, **kwargs)
        except Exception:
            return None
        if kwargs.get("enable_thinking") is False and f.endswith("<think>"):
            f += "</think>"
        if mark not in p or mark not in f:          # (the template keeps the assistant's words in the next turn)
            return None
        # what follows the model's own last words: the template's turn end, the note, the next assistant opening.
        # (Not "p's tail plus f past p": a template may render the assistant turn it ends differently from the one
        # before a user message - one that opens the current thinking with <think> and the earlier one without makes
        # p not a prefix of f there; f's own copy of the words is the same position in both.)
        tail = f[f.rindex(mark) + len(mark):]
        if not tail:
            return None
        return (self.tok.encode(tail, parse_special=True), self._opens_thinking(f))

    def _opens_thinking(self, prompt: str) -> bool:
        """Whether a rendered prompt ends in an open thinking block (Hy4-flash's is its suffixed <think:..>)."""
        opens = getattr(self.template, "opens_thinking", None)
        return bool(opens(prompt)) if callable(opens) else prompt.rstrip().endswith("<think>")

    def _collapse(self, messages):
        """A conversation that carries a loop across turns (loop_guard.collapse): its prompt without what the model
        already wrote - only that prompt changes."""
        c = loop_guard.collapse(messages)
        if c is None:
            return messages
        print(f"[tintero] loop guard: the conversation repeats itself - left out of the prompt: {c.paragraphs} pieces "
              f"of the model's own text it had written before, {c.rounds} tool rounds that repeat earlier ones",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["collapsed"] += 1
        return c.messages

    def _kept_going(self, kept, text):
        print(f"[tintero] loop guard: the model would end its turn with nothing ({' '.join(text.split())[:80]!r}): "
              f"kept going ({kept}. time in this answer)", flush=True)
        with self.status_lock:
            self.loop_guard_counts["kept_going"] += 1

    def _tool_blocked(self, rep, tries):
        print(f"[tintero] loop guard: `{rep.name}` again after {loop_guard.TOOL_NUDGES} notes ({rep.times} runs, the same "
              f"result): blocked ({tries}. time in this answer), not run - a note, the thinking steered away and on",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_blocked"] += 1

    def _tool_repeat(self, messages):
        """The loop guard across turns (loop_guard.tool_repeat): the request's last tool call, made again and again
        with the same arguments and the same result - a user message with loop_guard.tool_note() follows its result
        (inside the result GLM-5.3 ran the call again; as a message of its own it moved on).  Only this prompt changes:
        the client's conversation stays as it sent it (its next request matches the kept one up to that result, so
        only the tail is read again)."""
        rep = loop_guard.tool_repeat(messages)
        if rep is None:
            return messages
        print(f"[tintero] loop guard: `{rep.name}` {rep.times} times with the same arguments and result: a note after it",
              flush=True)
        with self.status_lock:
            self.loop_guard_counts["tool_repeats"] += 1
        return messages + [{"role": "user", "content": loop_guard.tool_note(rep)}]

    def _loop_noted(self, act, written: int):
        """A loop the guard broke: a line in the server window, and the Monitor's count."""
        print(f"[tintero] loop guard: {act.describe()}"
              f"{' (now ' + format(written, ',') + ' tokens)' if act.kind != loop_guard.STOP else ''}", flush=True)
        with self.status_lock:
            c = self.loop_guard_counts
            c["detected"] += 1
            c[{loop_guard.PENALTY: "penalised", loop_guard.CLOSE_THINKING: "thinking_closed",
               loop_guard.STOP: "stopped"}[act.kind]] += 1

    def _sliced(self, ids, max_new, sampling, cancel, emb, hold, stat, calls, guard=None,
                ink_budget: InklingThinkingBudget | None = None, qwen_budget: int = 0) -> Iterator[int | None]:
        """engine.generate(), in fair slices (MAYA_FAIR_SLICE_S): once this answer has been decoding that long and
        another request waits for the engine, the engine stops here, the FIFO goes to the next request and this one
        queues behind it.  Back in turn, it goes on with prompt + what it already wrote as the new prompt: the
        engine's conversation slots hold this prompt's state, so only the tokens written since are read again (a
        prompt read is ~30x a decode step's speed).  Concurrent chats then all move on instead of waiting behind the
        longest answer, and a short side request (an agent's title, a summary) no longer waits for a whole turn.
        The caller sees one stream of token ids (None: a heartbeat, also while queued again).  `hold[0]` says
        whether this request holds the FIFO now.  Not for image prompts: their state is never kept in a slot.

        With the loop guard (`guard`, serve/loop_guard.py) every id goes through it and the caller gets only what
        lies before the short tail it holds back (what could still be a loop's repeats, at most HOLD_MAX tokens).  A
        loop restarts the engine the same way, at once and still holding the FIFO: prompt + what is kept (the repeats
        not sent yet dropped; after a third loop in the thinking, the model's end-of-thinking token too) with a short repetition penalty, which a call
        of its own ends and the request's own sampling follows; or the answer ends there (LOOP_STOP).  Until then the
        engine calls and their sampling are the ones without it."""
        produced, cur, left, smp = [], list(ids), max_new, sampling
        sent = 0                                        # produced[:sent] went to the caller (the guard holds the rest)
        # the thinking budget closed at a sentence's or line's end (THINK_GRACE): past `soft` tokens of
        # reasoning, the first token that ends one is followed by the end of the thinking - this call stops there and
        # the next goes on with it (the engine's own close, its think_budget, comes later, for reasoning with none)
        soft, think_end = (sampling or {}).get("_think_soft"), (sampling or {}).get("_think_end")
        hard, reserve = None, 1
        if qwen_budget > 0 and max_new >= 3:
            # Native Qwen4 ignores think_budget. Close on the server, reserving the same answer
            # space as Inkling and one token for </think>. Prefer a boundary near the limit.
            reserve = max(1, min(1024, max_new // 4))
            hard = min(qwen_budget, max_new - reserve - 1)
            soft = hard - min(THINK_GRACE, hard // 4)
            think_end = self.think_end_id
        soft_text = self._guard_piece() if isinstance(soft, int) and isinstance(think_end, int) else None
        tail_text = ""
        while True:
            last0 = getattr(self.engine, "last", None)
            smp_call, n_call = guard.sampling(smp, len(produced), left) if guard is not None else (smp, left)
            gen = self.engine.generate(cur, n_call, smp_call, cancel, embeddings=emb) if emb else \
                self.engine.generate(cur, n_call, smp_call, cancel)
            slice_s, t0, cut, claimed = fair_slice_seconds(), None, False, False
            act, got, closed = None, 0, False           # the loop guard's action; this call's tokens; a soft close
            try:
                for t in gen:
                    if t is not None and t in self.stop_ids:   # (the caller may stop reading right at it)
                        self._note_written(ids, produced + [t], emb)   # (Qwen3.x: the next history in these ids)
                    if guard is None:
                        yield t
                    elif t is None:
                        yield None
                    if t is None:
                        continue
                    produced.append(t)
                    if ink_budget is not None:
                        closed = ink_budget.reached(t, max_new - len(produced))
                    if soft_text is not None:
                        if t == think_end:
                            soft_text = None            # (closed: by the model, or the engine's budget)
                        else:
                            tail_text = (tail_text + (soft_text(t) or ""))[-16:]
                            if soft <= len(produced) < max_new - 1 and (
                                    (hard is not None and len(produced) >= hard) or think_boundary(tail_text)):
                                closed = True
                    if guard is not None:
                        got += 1
                        act = guard.push(t, len(produced)) if not closed or ink_budget is not None else None
                        if act is not None:
                            break                       # (gen.close(): STOP + drain, still holding the FIFO)
                        while sent < len(produced) - (guard.hold if not closed else 0):
                            sent += 1
                            yield produced[sent - 1]
                    if closed:
                        break                           # (gen.close(): STOP + drain, still holding the FIFO)
                    if t0 is None:
                        t0 = time.monotonic()
                    if slice_s > 0 and not emb and not self.stopping and len(produced) < max_new \
                            and self.fifo.waiting() and time.monotonic() - t0 >= slice_s \
                            and self.fifo.claim_yield(slice_s):     # (one runner a waiter, not every runner)
                        claimed = True
                        cut = True
                        break
            finally:
                gen.close()                             # STOP + drain to this slice's DONE, still holding the FIFO
                if claimed and not (cut and not closed and act is None):
                    self.fifo.unclaim_yield()           # (it ends, or goes on some other way: no place given up)
                fresh = getattr(self.engine, "last", None)
                if fresh is not None and fresh is not last0:
                    calls.append(fresh)
            if closed and ink_budget is not None and act is None:
                if max_new - len(produced) < len(ink_budget.close):
                    break
                ink_budget.active = False
                for t in ink_budget.close:
                    produced.append(t)
                    if guard is not None:
                        act = guard.push(t, len(produced))
                        if act is not None:
                            break
                if act is None:
                    sent = len(produced)
                    yield from ink_budget.close
                    if guard is not None:
                        guard.thinking_closed(produced)
                    left = max_new - len(produced)
                    if left <= 0 or cancel.is_set() or self.stopping:
                        break
                    cur = list(ids) + produced
                    continue
            if closed and ink_budget is None:
                written = len(produced)
                canon = self._closed_as_rendered(ids, produced, think_end)
                if canon is not None and written < len(canon) <= max_new - reserve:
                    produced[:] = canon
                else:
                    produced.append(think_end)
                sent = len(produced)
                soft_text = None
                yield think_end
                if guard is not None:
                    guard.thinking_closed(produced)
                print(f"[tintero] thinking closed after {written} tokens; answering", flush=True)
                if cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if act is not None:                         # a loop: what is kept, then on from there - or the end
                del produced[max(sent, len(produced) - act.drop):]   # (what was sent stays sent: only the held tail goes)
                if act.kind == loop_guard.CLOSE_THINKING:
                    produced.extend(guard.close_tokens[:max_new - len(produced)])
                    if ink_budget is not None:
                        ink_budget.active = False
                    soft_text = None
                guard.resume(produced, act)
                self._loop_noted(act, len(produced))
                if act.kind == loop_guard.STOP or len(produced) >= max_new or cancel.is_set() or self.stopping:
                    break
                cur, left = list(ids) + produced, max_new - len(produced)
                smp = self._resumed_sampling(sampling, produced)
                continue
            if not cut:
                if guard is not None and n_call < left and got >= n_call and produced[-1] not in self.stop_ids \
                        and not cancel.is_set() and not self.stopping:
                    # the guard's penalty ended that call: on with the request's own sampling, still holding the FIFO
                    cur, left = list(ids) + produced, max_new - len(produced)
                    smp = self._resumed_sampling(sampling, produced)
                    continue
                break
            with self.status_lock:
                mine = dict(self.status)
                stat.clear()                            # queued again: not decoding, so no part of the live rate
                self.active -= 1
                hold[1] = False
                self.status["busy"] = self.active > 0
                self.status["queued"] += 1
            waiting = self.fifo.waiting()
            place = self.fifo.yield_place(units=1)      # in line, and the place free, in one step: behind whoever waits now
            hold[0] = False
            print(f"[tintero] fair slice: {len(produced)} tokens written, the engine goes to the next request "
                  f"({waiting} waiting); this one continues after it", flush=True)
            try:
                while not self.fifo.wait_turn(place, timeout=0.1):
                    if cancel.is_set() or self.stopping:
                        return
                    yield None                          # keeps the client's watchdog calm while queued again
                hold[0] = True
            finally:
                if not hold[0]:                         # the client went away while queued again
                    self.fifo.leave(place)
                with self.status_lock:
                    self.status["queued"] -= 1
            with self.status_lock:
                self.active += 1
                self.touch_telemetry()
                hold[1] = True
                self.status.update({k: mine[k] for k in ("busy", "phase", "prompt_tokens", "started", "tool", "tail",
                                                         "max_tokens") if k in mine},
                                   generated=len(produced))
            if self.stopping or cancel.is_set():
                break
            if hasattr(self.engine, "alive") and not self.engine.alive():   # it died in the request in between
                print("[tintero] the engine had stopped; starting it again (a minute or two) ...", flush=True)
                self.engine.restart()
            cur, left = list(ids) + produced, max_new - len(produced)
            smp = self._resumed_sampling(sampling, produced)   # (the thinking budget counts from where it got to)
        if guard is not None and not cancel.is_set():   # the end: what the guard still held back
            while sent < len(produced):
                sent += 1
                yield produced[sent - 1]
            if guard.events and guard.events[-1].kind == loop_guard.STOP:
                yield LOOP_STOP                         # (run(): the answer ends here, finish "stop")

    @staticmethod
    def _answer_key(content, calls=()) -> str:
        """An assistant turn's answer text and normalized tool calls (name and arguments)."""
        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
        text = content.strip() if isinstance(content, str) else ""
        norm = []
        for c in calls or ():
            if hasattr(c, "name") and hasattr(c, "arguments"):
                name, args = c.name, c.arguments
            elif isinstance(c, dict):
                f = c.get("function") if isinstance(c.get("function"), dict) else c
                name, args = f.get("name"), f.get("arguments")
            else:
                continue
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except ValueError:
                    pass
            norm.append([name, args])
        return text + ("\n\0" + json.dumps(norm, sort_keys=True, ensure_ascii=False) if norm else "")

    def _approved_only(self):
        # Shared worker state must not infer the private tail of a new request.
        engine = getattr(self, "engine", None)
        return (getattr(engine, "_managed_batch", False) is True
                or isinstance(getattr(engine, "_batch_grant", None), BatchGrant))

    def _remember_reasoning(self, ids, content, calls, reasoning):
        """Remember a finished reply's thinking by its answer and prompt tail for _restore_reasoning."""
        key = self._answer_key(content, calls)
        if not key or not reasoning or self._approved_only():
            return
        tail = self.tok.decode(ids[-512:])
        with self._reasoning_lock:
            written = self.recent_reasoning.setdefault(key, [])
            written.append((tail, reasoning))
            del written[:-32]
            self.recent_reasoning.move_to_end(key)
            while len(self.recent_reasoning) > 4096:
                self.recent_reasoning.popitem(last=False)

    @staticmethod
    def _reasoning_for(written, before):
        """Match the reply whose prompt ended with the message this assistant turn follows."""
        if not written or before is None:
            return None
        text = before.get("content")
        if isinstance(text, list):
            text = "".join(p.get("text", "") for p in text if isinstance(p, dict) and p.get("type") == "text")
        tail = text.strip()[-48:] if isinstance(text, str) else ""
        if not tail:
            return None
        best_gap, best = 2049, None
        for ctx, r in reversed(written):
            at = ctx.rfind(tail)
            if at < 0:
                continue
            gap = len(ctx) - at - len(tail)
            if gap <= 80:
                return r
            if gap < best_gap:
                best_gap, best = gap, r
        return best

    def _restore_reasoning(self, messages):
        """Restore server-generated reasoning_content dropped by clients so follow-up prompts keep KV prefix hits."""
        with self._reasoning_lock:
            if self._approved_only() or not self.recent_reasoning:
                return messages
            restored = None
            for i, m in enumerate(messages):
                if m.get("role") != "assistant" or (m.get("reasoning_content") or "").strip():
                    continue
                key = self._answer_key(m.get("content"), m.get("tool_calls"))
                r = self._reasoning_for(self.recent_reasoning.get(key), messages[i - 1] if i else None)
                if r:
                    if restored is None:
                        restored = list(messages)
                    restored[i] = {**m, "reasoning_content": r}
                    self.recent_reasoning.move_to_end(key)
            return restored if restored is not None else messages

    def run(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        """Yields ("event", Event) as text arrives, then ("done", {"finish": .., "completion_tokens": ..})."""
        reasoning_parts, content_parts, tool_calls = [], [], []
        for item in self._run_events(ids, thinking, tools, max_new, sampling, cancel):
            if item[0] == "event" and item[1].kind in ("reasoning", "content"):
                (reasoning_parts if item[1].kind == "reasoning" else content_parts).append(item[1].text or "")
            elif item[0] == "event" and item[1].kind == "tool_call" and item[1].call is not None:
                tool_calls.append(item[1].call)
            elif item[0] == "done" and (item[1] or {}).get("finish") != "cancel":
                if (
                    (sampling or {}).get("_mongrel_kv") is None
                    and not (sampling or {}).get("cache_salt")
                    and not self.api_key
                ):
                    self._remember_reasoning(ids, "".join(content_parts), tool_calls, "".join(reasoning_parts).strip())
            yield item

    def _run_events(self, ids, thinking, tools, max_new, sampling, cancel) -> Iterator[tuple[str, object]]:
        defaults = self.sampling_defaults                     # the run config's
        tool_defaults = getattr(self, "tool_sampling_defaults", None) if tools else None
        if defaults or tool_defaults:  # the request's own fields win (explicit 0 stays greedy / disables penalty)
            req_values = {k: v for k, v in (sampling or {}).items() if v is not None}
            sampling = {**defaults, **(tool_defaults or {}), **req_values}
        responses = (sampling or {}).get("_responses") is True
        single_tool = responses and (sampling or {}).get("parallel_tool_calls") is False
        def new_parser(in_thinking=None):
            if hasattr(self.template, "output_parser"):
                return self.template.output_parser(tools=tools)
            # (in_thinking: the segment's prompt already closed the thinking - see keep, below - so its first token
            # is the answer's, not the reasoning's)
            if getattr(self.template, "nemochonk", False):
                from serve.nemochonk import NemoParser
                return NemoParser(tools=tools, stream_tools=True, strict_tools=responses, single_tool=single_tool)
            return OutputParser(thinking=thinking if in_thinking is None else thinking and in_thinking, tools=tools,
                                stream_tools=True,
                                inkling=getattr(self.template, "inkling", False),
                                strict_tools=responses, single_tool=single_tool)

        parser = new_parser()
        # calls the loop guard blocks in this answer (prepare, _block_suffixes): {(name, args): (ToolRepeat, ids)}.
        # While there are any, the answer's calls are held back (`pending`) until it ends; one that ends it alone
        # with a blocked call never goes out - the server answers it in the prompt and the model goes on, as often as
        # it takes (only max_tokens ends it, as any answer)
        blocked = dict((sampling or {}).get("_blocked") or {})
        keep = blocked.pop("_keep", None)           # (ids, thinks, seen): the answer may not end the turn short
        think_resume = (sampling or {}).get("_think_resume")   # (ids, thinks): a quoted marker inside the thinking
        think_restarts = 0                          # times the thinking was resumed in this answer
        said = []                                   # this engine call's text for the user (stops_short)
        join = None                                 # after a keep: the paragraph break before the continuation
        kept = 0                                    # times it was kept going in this answer
        called = False                              # it wrote a tool call (then its turn does not end here)
        pending, tries, sent_call = [], {}, False
        seg = {"prompt": ids, "ids": [], "next": None}   # this engine call's prompt and tokens; the next one's
        prefill = (sampling or {}).get("_prefill") or ""   # the call's opening, already in the prompt (prepare)
        direct_end = None
        if INK_END in self.inkling_marks and prefill == INK_MODEL + INK_TEXT and not tools:
            direct_end = self.inkling_marks[INK_END]
            sampling = {**(sampling or {}), "_inkling_end": direct_end}
        pre_events = parser.feed(prefill) if prefill else []
        detok, n, finish = Detokenizer(self.tok), 0, "length"
        reasoning_tokens = 0
        held = ""                                       # text that may be the start of a stop marker (stop_texts)
        # the client's own stop strings (OpenAI "stop", Anthropic "stop_sequences"): the answer ends before one.  They
        # apply to the answer, not inside the reasoning; the model's own end-of-turn markers apply everywhere
        client_stops = client_stop_strings(sampling)
        matched = None                                  # the client stop string that ended the answer
        timings, before = None, None                    # this request's timings; the engine's `last` before it
        raw_ids = []                                    # every generated id (MAYA_DEBUG: dump raw model text)
        guards = []                                     # this request's loop guard (the Monitor's row says what it did)
        # logprobs (a request that asks): each token's entry waits in lp_wait until text goes out, then rides with the
        # first text event (content or reasoning) after it.  The tokens of a tool call and of the end of the thinking
        # (a feed that leaves the reasoning: what waits then and is not the reasoning's last text) are none of the text
        # and are dropped, as are those of a stop string that ends the answer with no text before it (with text before
        # it, they go with that text); the end-of-turn token is never one (it ends the answer before its entry)
        n_top, lp_wait = logprobs_asked(sampling), []

        def with_lp(evs, was):
            if n_top is not None:
                crossed = was == "reasoning" and parser.state != "reasoning"
                for ev in evs:
                    if ev.kind in ("content", "reasoning") and ev.text:
                        if crossed and ev.kind == "content":
                            lp_wait.clear()
                            crossed = False
                        ev.logprobs = list(lp_wait)
                        lp_wait.clear()
                    elif ev.kind in ("tool_start", "tool_args", "tool_call"):
                        lp_wait.clear()
                if crossed:
                    lp_wait.clear()
            return evs
        emb = getattr(self.embeddings, "path", None)
        # Save each native DONE while draining its generator. A stop token can close the outer
        # response before a slice yields again, and another queued request has its own counters.
        calls: list[dict] = []
        counted, my_started, my_first, queued = False, time.time(), None, False
        stat = RequestStat()                            # this request's live figures
        with self.status_lock:
            self.status["queued"] += 1
            queued = True                               # counted as waiting until its turn comes (below, or in finally)
        hold = [False, False]                           # holds the FIFO (fair slices let go of it); counts as active
        asked = time.monotonic()
        try:
            yield from self._queue_wait(hold, cancel)   # (keep-alives while queued; the turn taken there)
            with self._turn(hold, cancel):
                if not self.loading_needed():
                    with self.status_lock:
                        self.status["queued"] -= 1
                        queued = False
                waited = time.monotonic() - asked
                if waited >= QUEUE_LOG_S:               # a long wait is worth a line: it is what a wedged FIFO looked like
                    print(f"[tintero] this request waited {waited:.0f} s for the engine "
                          f"({self.fifo.waiting()} request(s) behind it)", flush=True)
                if cancel.is_set():
                    yield "done", {"finish": "cancel", "completion_tokens": 0}
                    return
                if self.stopping:
                    raise ValueError("the server is stopping: send the request again once the model is back")
                self.ensure_engine()   # after an idle unload, if it died in an earlier request
                with self.status_lock:
                    if queued:                           # (it waited for the load as queued: /v1/status shows it)
                        self.status["queued"] -= 1
                        queued = False
                    self.status.update(busy=True, phase="reading the prompt", prompt_tokens=len(ids), generated=0,
                                       started=time.time(), tool=None, tail="", max_tokens=max_new)
                    self.latest_request = stat
                    self.active += 1
                    self.touch_telemetry()
                    counted = hold[1] = True
                    my_started = self.status["started"]
                    self.last_request_at = time.time()
                last_print = time.time()
                # the thinking budget goes to the engine with the request: a reasoning block still open after that many
                # tokens is closed there (its next token is </think>) and the answer follows in the same decode
                in_think = bool(thinking) and self.think_end_id is not None   # (tracked with no budget too)
                requested_budget = (sampling or {}).get("thinking_budget")
                think_budget = 0 if (sampling or {}).get("_mongrel_kv") is not None else (
                    self.think_budget if requested_budget is None else requested_budget
                )
                ink_budget = None
                if self.native_inkling_guard and (not thinking or think_budget > 0):
                    # Disabling reasoning takes precedence over any token allowance.
                    ink_budget = InklingThinkingBudget(self.inkling_marks, think_budget if thinking else 0,
                                                       max_new, allow_tools=bool(tools))
                qwen_budget = think_budget if in_think and getattr(self.template, "qwen4", False) else 0
                budgeted = in_think and think_budget > 0 and not qwen_budget
                # For engines with native budget support, a request's max_tokens (or the context
                # left) lowers it only when that output limit is tiny, THINK_TINY_LIMIT (1024) tokens or fewer - a
                # side request such as a title, which must still get an answer: a reserve is kept for it (a quarter,
                # with a preferred floor of TINTERO_THINK_RESERVE, 1024, capped at half the limit). A larger
                # limit is the client's cap on the whole output and leaves the budget alone: a chat client's
                # max_tokens=4096 used to cut the thinking to ~3K tokens and close it while the model was still
                # reasoning. The forced </think> also consumes one token of max_new, so account for it.
                soft = None                             # (the budget closed at a sentence's or line's end: _sliced)
                if budgeted and max_new and int(max_new) <= THINK_TINY_LIMIT:
                    reserve_floor = max(0, int(os.environ.get("MAYA_GLM_THINK_RESERVE", "1024") or 1024))
                    reserve = max(int(max_new) // 4, min(reserve_floor, max(1, int(max_new) // 2)))
                    think_budget = max(1, min(think_budget, int(max_new) - reserve - 1))
                elif budgeted:
                    # the engine's own close THINK_GRACE tokens later (at most half the room max_tokens leaves after
                    # the budget); the reasoning ends at its first sentence or line end past the budget
                    room = (int(max_new) - think_budget - 1) // 2 if max_new else THINK_GRACE
                    grace = max(0, min(THINK_GRACE, room))
                    if grace > 0:
                        soft, think_budget = think_budget, think_budget + grace
                if budgeted:
                    sampling = {**(sampling or {}), "_think_budget": think_budget, "_think_end": self.think_end_id}
                    if soft is not None:
                        sampling["_think_soft"] = soft
                if (sampling or {}).get("_json_schema"):
                    sampling = {**(sampling or {}), "_grammar_in_think": bool(in_think)}
                    g_start = self.inkling_marks.get(INK_THINK) if self.native_inkling_guard else self.think_start_id
                    g_end = self.inkling_marks.get(INK_TEXT) if self.native_inkling_guard else self.think_end_id
                    if isinstance(g_start, int) and g_start >= 0:
                        sampling["_grammar_think_start"] = g_start
                    if isinstance(g_end, int) and g_end >= 0:
                        sampling["_grammar_think_end"] = g_end

                def generate_segment(prompt, left):
                    guard = None
                    if guard_on:
                        if self.native_inkling_guard:
                            guard = loop_guard.InklingGuard(self.inkling_marks, prompt[-1] if prompt else None)
                        else:
                            guard = loop_guard.ToolSafeGuard(self.think_end_id, parser.state == "reasoning",
                                                             piece=self._guard_piece())
                    guards[:] = [guard] if guard is not None else []
                    remaining = max(1, qwen_budget - n) if qwen_budget and parser.state == "reasoning" else 0
                    yield from self._sliced(prompt, left, sampling, cancel, emb, hold, stat, calls, guard, ink_budget,
                                            qwen_budget=remaining)
                def segments():
                    """After a blocked call (seg["next"]) the engine again on that prompt.  That prompt
                    also holds the server's own tokens (the call's result or KEEP_NOTE, a steer), which max_new - n
                    does not count: the context's room caps it too (with an unlimited max_new, prepare's room, the
                    engine rejected prompt + max_new + CTX_SLACK > context)."""
                    mk_seg = (sampling or {}).get("_mongrel_kv")
                    mk_span = (mk_seg.pos_offset + mk_seg.n_tokens) if mk_seg is not None else 0
                    while True:
                        room = self.context_room(mk_span + len(seg["prompt"]))
                        if room < 1:
                            return
                        yield from generate_segment(seg["prompt"], max(1, min(max_new - n, room)))
                        if seg["next"] is None or cancel.is_set() or self.stopping:
                            return
                        seg["prompt"], seg["next"], seg["ids"] = seg["next"], None, []

                def flush():
                    nonlocal sent_call, answered
                    for ev in pending:
                        sent_call = sent_call or ev.kind == "tool_call"
                        answered = answered or ev.kind != "reasoning"
                        yield "event", ev
                    pending.clear()

                def blocked_call():
                    """The key of the blocked call that alone ends what this engine call wrote, else None."""
                    calls = [ev for ev in pending if ev.kind == "tool_call"]
                    if sent_call or len(calls) != 1 or not calls[0].complete or \
                            any(ev.kind == "content" and ev.text.strip() for ev in pending):
                        return None
                    key = (calls[0].call.name, loop_guard.args_key(calls[0].call.arguments))
                    return key if key in blocked else None

                guard_on = self._loop_guard_on(sampling)
                gen = segments()
                answered = bool(pre_events)             # any answer (text or a call) went out yet
                for ev in pre_events:                   # a required call's opening (prepare put it in the prompt)
                    yield "event", ev
                try:
                    for t in gen:
                        if t is None:                   # heartbeat while the engine is quiet
                            last_print = self._progress(last_print)
                            pr = getattr(self.engine, "progress", None)   # (read, total, reuse, ms), the PP parse
                            yield "ping", ({"total": pr[1], "cache": pr[2], "processed": pr[0],
                                            "time_ms": round(pr[3])} if pr and len(pr) >= 4 else None)
                            continue
                        if t is LOOP_STOP:              # the loop guard ended the answer (a loop that persisted)
                            finish = "stop"
                            if held:
                                for ev in parser.feed(held):
                                    answered = answered or ev.kind != "reasoning"
                                    yield "event", ev
                                held = ""
                            if not answered:             # (a model with no end-of-thinking token, still thinking)
                                yield "event", Event("content", LOOP_STOP_NOTE)
                            break
                        n += 1
                        if my_first is None:
                            my_first = time.time()
                        raw_ids.append(t)
                        if t == direct_end and parser.rewriter.mode != "think":
                            finish = "stop"
                            break
                        end_think = bool(in_think and t == self.think_end_id)
                        if end_think:
                            in_think = False
                            if budgeted and n == think_budget + 1:
                                print(f"[tintero] thinking reached its budget ({think_budget} tokens"
                                      f"{f', {soft} + {think_budget - soft} without a sentence end' if soft else ''})"
                                      ": closed, answering", flush=True)
                        text, stopped = detok.push(t), False
                        native_stop = t in self.stop_ids and getattr(parser, "consume_stop_token", False)
                        if t in self.stop_ids and not native_stop and parser.state == "reasoning" and not answered and not called \
                                and not pending:
                            # a marker inside the thinking is the model's own text - it quotes the server's own markers
                            # while it works on them - not the turn's end: skip its token and go on.  At the engine's own
                            # EOS token the engine ends there, though: then the server goes on from the quote with a note
                            # as the server's (the thinking continues; the answer's own markers still end the turn, the
                            # answer's)
                            if t not in self.eos_ids:
                                continue
                            if think_resume is None or think_restarts >= THINK_RESTARTS:
                                finish = "stop"
                                break
                            think_restarts += 1
                            print(f"[tintero] thinking: an end-of-turn marker inside it is a quote - going on with the "
                                  f"thinking ({think_restarts}. of {THINK_RESTARTS})", flush=True)
                            ids_k, thinks = think_resume
                            steer = self.tok.encode(loop_guard.keep_steer(think_restarts)) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                            parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                            in_think = thinks and bool(thinking) and self.think_end_id is not None
                            continue
                        # a marker the model wrote as its answer's text - quoted, in a code fence, a tool call's body - is
                        # not the turn's end (the stream's own parser has the same rule for calls)
                        quoted = t in self.stop_ids and t not in self.eos_ids and (
                            parser.call_opened or CALL_START in held + text or parser.in_code_after(held + text))
                        if t in self.stop_ids and not quoted and not native_stop:
                            finish = "stop"
                            key = blocked_call() if blocked else None
                            if key is None and keep is not None and not called and kept < loop_guard.KEEP_MAX and \
                                    (not answered or loop_guard.stops_short("".join(said), keep[2])):
                                # it would end the turn in a conversation that repeats itself: with nothing at all,
                                # or with nothing new (talk about its loop, what it said before), it goes on - the
                                # note answered, never thought about: an answer that already went out keeps its
                                # reasoning closed (the continuation opens none: thinking, retracted)
                                kept += 1
                                self._kept_going(kept, "".join(said))
                                tail = "".join(said)      # the join readable: the continuation starts a new
                                join = "\n\n"[len(tail) - len(tail.rstrip("\n")):] if tail.strip() else ""
                                ids_k, thinks, _ = keep
                                if answered and thinks and self.think_end_id is not None:
                                    ids_k, thinks = [*ids_k, self.think_end_id], False
                                    sampling = {k: v for k, v in (sampling or {}).items()
                                                if k not in ("_think_budget", "_think_soft", "_think_end", "_think_stops")}
                                steer = self.tok.encode(loop_guard.keep_steer(kept)) if thinks else []
                                seg["next"] = list(seg["prompt"]) + seg["ids"] + ids_k + steer
                                sampling = loop_guard.block_sampling(sampling, kept)
                                parser, detok, held, said[:] = new_parser(thinks), Detokenizer(self.tok), "", []
                                in_think = thinks and bool(thinking) and self.think_end_id is not None
                                continue
                            if key is None:
                                break
                            rep, suffix, thinks = blocked[key]
                            pending.clear()             # the call never goes out
                            called = False
                            tries[key] = tries.get(key, 0) + 1
                            self._tool_blocked(rep, tries[key])
                            # the server answers it: the call's result and a note in the prompt, and the model's next
                            # thinking starts a step away from it (never the end: it goes on until it does something
                            # else; from the 2nd time a little hotter)
                            steer = self.tok.encode(loop_guard.block_steer(rep, key[1], tries[key])) if thinks else []
                            seg["next"] = list(seg["prompt"]) + seg["ids"] + suffix + steer
                            sampling = loop_guard.block_sampling(sampling, tries[key])
                            parser, detok, held, said[:] = new_parser(), Detokenizer(self.tok), "", []
                            in_think = bool(thinking) and self.think_end_id is not None
                            continue
                        seg["ids"].append(t)
                        if ink_budget is not None:
                            reasoning_tokens += parser.rewriter.mode == "think" and t not in ink_budget.markers
                        elif parser.state == "reasoning":
                            reasoning_tokens += 1
                        if n_top is not None:
                            e = logprob_entry(self.tok, t, n_top)
                            if e is not None:
                                lp_wait.append(e)
                        stops = (self.stop_texts + client_stops) if parser.state != "reasoning" else []
                        if native_stop:
                            text, held, stopped = held + text, "", True
                        elif quoted:
                            held = ""           # (its own token is a marker's whole text: not a marker's start)
                        elif stops:
                            held += text
                            hits = [(i, s) for s, i in ((s, held.find(s)) for s in stops) if i >= 0]
                            if hits:
                                cut, s = min(hits)
                                # a marker the model wrote as its text - quoted, in a code fence, a template's docs -
                                # is not the marker: an answer about this very server's markers would end the turn there
                                # (the stream's own parser has the same rule).  The scan keeps the text
                                # and looks for a real one, on the next piece.  A client's own stop string stops
                                # wherever it is, as the API says (a closing fence, a newline in code).
                                if s not in client_stops and (parser.in_code_after(held[:cut]) or parser.call_opened
                                                              or CALL_START in held[:cut]):
                                    text, held, stopped = held, "", False
                                else:
                                    text, held, stopped = held[:cut], "", True
                                if not text:
                                    lp_wait.clear()   # (the marker's own tokens: no text of the answer)
                                matched = s if s in client_stops and s not in self.stop_texts else None
                            else:               # keep back the longest tail that could still grow into a marker
                                k = max((j for s in stops for j in range(1, len(s))
                                         if held.endswith(s[:j])), default=0)
                                text, held = held[:len(held) - k], held[len(held) - k:]
                        was = parser.state
                        evs = with_lp(parser.feed(text), was)
                        self._say_malformed(parser)
                        self._note(n, evs, stat)
                        last_print = self._progress(last_print)
                        for ev in evs:
                            if ev.kind == "content" and join is not None:
                                # the continuation after a keep: in the client's text it starts a new paragraph (its
                                # own leading line breaks go, the break stands - once, before its first words)
                                t = ev.text.lstrip("\n")
                                if not t:
                                    continue
                                if join:
                                    yield "event", Event("content", join)
                                join = None
                                if t != ev.text:
                                    ev = dataclasses.replace(ev, text=t)
                            if ev.kind == "content":
                                said.append(ev.text)
                            elif ev.kind == "tool_call":
                                called = True
                            if blocked and (pending or ev.kind.startswith("tool")):
                                pending.append(ev)      # (a call: held back until the answer ends)
                            else:
                                answered = answered or ev.kind != "reasoning"
                                yield "event", ev
                            if (single_tool or parser.finished) and ev.kind == "tool_call" and ev.complete:
                                stopped = True
                                break
                        if stopped:
                            finish = "stop"
                            break
                    yield from flush()
                    if held:                    # the run ended on what only looked like a marker's start
                        was = parser.state
                        for ev in with_lp(parser.feed(held), was):
                            yield "event", ev
                        held = ""
                    if cancel.is_set():
                        finish = "cancel"
                except EngineFault as e:                # (the engine ended the answer itself, on an error)
                    finish = "error"
                    if e.restarts:
                        note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                        print(f"[tintero] {e}. {note} The next request starts the engine again.", flush=True)
                    else:
                        print(f"[tintero] {e}. The answer ends there as an error, not as its length.", flush=True)
                    raise
                except EngineDied as e:
                    finish = "error"
                    note = self.engine.death_note() if hasattr(self.engine, "death_note") else ""
                    print(f"[tintero] {e}. {note} The next request starts the engine again."
                          f"{' Its log: ' + self.engine.log_path if getattr(self.engine, 'log_path', None) else ''}",
                          flush=True)
                    raise
                except ValueError as e:                 # the engine's ERR line (it may have ended after it)
                    finish = "error"
                    print(f"[tintero] the engine reported an error: {e}", flush=True)
                    if getattr(e, "body", None):                    # (a malformed tool call: the whole of it, #613)
                        print(f"[tintero] the malformed tool call, whole ({len(e.body)} characters): {e.body!r}", flush=True)
                    raise
                finally:
                    gen.close()                         # STOP+drain to THIS request's DONE while still holding the
                    #                                     fifo, so a stop-token break can't leave the shared engine
                    #                                     queue mid-drain for the next request to read as its own DONE
        except GeneratorExit:                           # the client disconnected mid-stream
            finish = "disconnect"
            raise
        finally:
            if emb:
                Path(emb).unlink(missing_ok=True)
            with self.status_lock:
                self.current_requests.discard(stat)
                if counted:
                    last = merge_calls(calls)
                    if (last.get("prompt_tokens") or 0) > len(ids):
                        last = own_prompt_figures(last, len(ids))
                    started = my_started
                    hit_rate = round(last["hits"] / last["lookups"], 3) if last.get("lookups") else None
                    upload_mib, disk_mib = last.get("upload_mib"), last.get("disk_mib")
                    row = {
                        "time": started, "duration_s": round(time.time() - started, 1), "finish": finish,
                        "api": (sampling or {}).get("_api"),
                        "prefill_tok_s": round((len(ids) - (last.get("reused") or 0)) / (last["prompt_ms"] / 1000), 1)
                        if last.get("prompt_ms") and len(ids) > (last.get("reused") or 0) else None,
                        "prompt_tokens": len(ids), "reused": last.get("reused"), "output_tokens": n,
                        "engine_generated": last.get("generated"),
                        "prompt_ms": last.get("prompt_ms"), "decode_ms": last.get("decode_ms"),
                        "decode_tok_s": round(last["generated"] / (last["decode_ms"] / 1000), 1)
                        if n and last.get("generated") and last.get("decode_ms") else None,
                        "hit_rate": hit_rate,
                        # the experts' MiB this request moved into VRAM and read from disk (None: not reported)
                        "expert_upload_mib": round(upload_mib, 1) if upload_mib is not None else None,
                        "expert_disk_mib": round(disk_mib, 1) if disk_mib is not None else None,
                        "doorbell_stalls": last.get("doorbell_stalls"),
                        # the drafts offered and kept (the engine's DONE line; None: it reported none)
                        "drafts_offered": last.get("drafts_offered"), "drafts_accepted": last.get("drafts_accepted"),
                        "loop_guard": guards[0].summary() if guards and guards[0].events else None}
                    self.history.append(row)
                    t = self.totals
                    self._note_peak(row["decode_tok_s"], n, started)
                    t["requests"] += 1
                    t["prompt_tokens"] += len(ids)
                    t["reused"] += last.get("reused") or 0
                    t["output_tokens"] += n
                    t["prompt_ms"] += last.get("prompt_ms") or 0.0
                    t["decode_ms"] += last.get("decode_ms") or 0.0
                    if last.get("lookups") is not None:
                        t["expert_hits"] += last.get("hits") or 0
                        t["expert_lookups"] += last["lookups"]
                    t["expert_upload_mib"] += upload_mib or 0.0
                    t["expert_disk_mib"] += disk_mib or 0.0
                    t["doorbell_stalls"] += last.get("doorbell_stalls") or 0
                    if calls:
                        timings = request_timings(len(ids), n, last)
                        self.last_timings = dict(timings, at=int(time.time())) if timings else None
                    self.last_request_at = time.time()
                    now = time.time()
                    el = now - my_started
                    ft = my_first
                    # the engine's decode clock when there is one (the Monitor's row); else the tokens after the first
                    # over the time since it - `n / span` read a one-token answer as thousands of tok/s
                    rate = last["generated"] / (last["decode_ms"] / 1000) if n and last.get("generated") and \
                        last.get("decode_ms") else (n - 1) / (now - ft) if ft and n > 1 and now > ft else 0.0
                    hit_msg = f", expert cache {hit_rate*100:.1f}% hit" if hit_rate is not None else ""
                    print(f"[tintero] done: {n} tokens in {el:.0f} s ({rate:.1f} tok/s) "
                          f"({finish}, cancel={cancel.is_set()}){hit_msg}", flush=True)
                    if os.environ.get("MAYA_DEBUG") and raw_ids:
                        print(f"[tintero] raw: {self.tok.decode(raw_ids)!r}", flush=True)
                if queued:                              # never started (a cancel, an error while waiting): not waiting now
                    self.status["queued"] -= 1
                if hold[1]:
                    hold[1] = False
                    self.active -= 1
                self.status["busy"] = self.active > 0
        was = parser.state
        for ev in with_lp(parser.finish(), was):
            yield "event", ev
        self._say_malformed(parser)
        yield "done", {"finish": finish, "completion_tokens": n, "reasoning_tokens": reasoning_tokens,
                       "reused": (timings or {}).get("cache_n", 0),
                       "timings": timings, "stop_sequence": matched if finish == "stop" else None,
                       "token_ids": [int(t) for t in raw_ids]}


CALL_SUMS = ("generated", "decode_ms", "drafts_accepted", "drafts_offered", "hits", "lookups", "upload_mib", "disk_mib",
             "doorbell_stalls", "shared_rounds")


def merge_calls(calls: list[dict]) -> dict:
    """One request's figures over its engine calls (its DONE lines, in order): fair slices, the loop guard's and the
    thinking budget's continuations, and the calls after a blocked tool call, a keep or a thinking resume (#1058) - each
    later call's prompt is the request's prompt plus what was written, all of it in the conversation cache, and its
    DONE counts only its own tokens.  The prompt's figures are the first call's (prompt_tokens, reused and prompt_ms:
    the request's own prompt read, so prefill_tok_s and the timings keep one scope); the tokens written, the decode
    time, the drafts and the expert-cache lookups are summed (a key only when every call reported it)."""
    if not calls:
        return {}
    first, merged = calls[0], dict(calls[-1])
    for k in ("prompt_tokens", "reused", "prompt_ms", "cache_tier"):
        if k in first:
            merged[k] = first[k]
        else:
            merged.pop(k, None)
    if len(calls) > 1:
        for k in CALL_SUMS:
            if all(k in c for c in calls):
                merged[k] = sum(c[k] for c in calls)
    return merged


def own_prompt_figures(last: dict, n_prompt: int) -> dict:
    """A request's figures when its last engine call went on from what it had written (after the loop guard or a fair
    slice): that call's prompt was the request's prompt plus the tokens kept, all of them in the conversation cache,
    so its prompt_tokens and reused count those too - a guarded answer reported 5,919 cached tokens of a 246-token
    prompt.  The request's own: its prompt, and what the cache held of it (the call's reused less the kept tokens)."""
    extra = int(last.get("prompt_tokens") or 0) - n_prompt
    reused = max(0, min(n_prompt, int(last.get("reused") or 0) - max(0, extra)))
    return dict(last, prompt_tokens=n_prompt, reused=reused)


def request_timings(prompt_tokens: int, generated: int, last: dict) -> dict | None:
    """One request's `timings` in llama.cpp's names (what its clients show as speed), from the engine's own clock
    (StrataEngine.last): prompt_n is what was read, cache_n what the conversation cache already held.  None when the
    engine keeps no clock (MockEngine)."""
    if last.get("prompt_ms") is None:
        return None
    cache_n = int(last.get("reused") or 0)
    prompt_n, prompt_ms, decode_ms = max(0, prompt_tokens - cache_n), float(last["prompt_ms"]), float(last.get("decode_ms") or 0)
    decoded = int(last.get("generated") or generated)          # the engine's count gives its rate, as /metrics does
    return {"cache_n": cache_n, "prompt_n": prompt_n, "prompt_ms": round(prompt_ms, 1),
            "prompt_per_token_ms": round(prompt_ms / prompt_n, 3) if prompt_n else None,
            "prompt_per_second": round(prompt_n / (prompt_ms / 1000), 1) if prompt_n and prompt_ms > 0 else None,
            "predicted_n": generated, "predicted_ms": round(decode_ms, 1),
            "predicted_per_token_ms": round(decode_ms / decoded, 3) if decoded else None,
            "predicted_per_second": round(decoded / (decode_ms / 1000), 1) if decoded and decode_ms > 0 else None,
            **({"cache_tier": last["cache_tier"]} if "cache_tier" in last else {}),
            **({"shared_rounds": last["shared_rounds"]} if "shared_rounds" in last else {}),
            # the speculative drafts, as llama.cpp names them (from @mikicvi): only when the engine reported them
            **({"draft_n": int(last["drafts_offered"]), "draft_n_accepted": int(last["drafts_accepted"])}
               if last.get("drafts_offered") is not None else {})}


def _debug_req(api, req, messages, tools, max_new, thinking, prompt_tokens):
    """One compact line per request while diagnosing blank/empty turns. Set MAYA_DEBUG=1 to enable."""
    if not os.environ.get("MAYA_DEBUG"):
        return
    last = messages[-1] if messages else {}
    body = last.get("content")
    if isinstance(body, list):
        body = " ".join(p.get("text", "") for p in body if isinstance(p, dict))
    preview = (str(body or "")[:80]).replace("\n", " ")
    print(f"[tintero] req {api}: msgs={len(messages)} tools={len(tools or [])} "
          f"max_tokens_raw={req.get('max_tokens')!r}/{req.get('max_completion_tokens')!r} "
          f"max_new={max_new} thinking={thinking} stream={bool(req.get('stream'))} "
          f"prompt_tokens={prompt_tokens} last={last.get('role')!r}:{preview!r}", flush=True)


# ------------------------------------------------------------------------------------------------ MCP tool loop
def run_with_mcp(svc: Service, hub, messages, tools, kw, ids, thinking, max_new, max_req, sampling, cancel,
                 mcp_names, media_stream=None):
    """Service.run with the MCP tools executed here: the model writes a call to an MCP tool, the server runs it, adds
    the call and its result to the conversation and lets the model continue - up to `max_rounds` times.  Yields what
    Service.run yields (text, thinking, the request's own tool calls) plus ("mcp", {...}) for the tool activity, and
    one ("done", ...) at the very end with the output tokens of every round.

    `mcp_names`: the MCP tools this request offered; any other call is one of the request's own tools and ends the
    turn as always (the client answers it).  MCP calls written in the same answer are then not run (their results
    could not reach the model before the client's)."""
    max_rounds = int(hub.settings["max_rounds"])
    total, rounds, done = 0, 0, None
    messages = list(messages)
    while True:
        text, reasoning, calls, own_calls = [], [], [], 0
        for kind, x in svc.run(ids, thinking, tools, max_new, sampling, cancel):
            if kind == "done":
                done = x
                continue
            if kind == "event":
                ev: Event = x
                if ev.call is not None and ev.call.name in mcp_names:
                    if ev.kind == "tool_start":          # the model has started writing a call: say so at once
                        yield "mcp", {"event": "start", "id": ev.call.id, "name": ev.call.name}
                    elif ev.kind == "tool_call":
                        calls.append(ev.call)
                    continue                             # its argument pieces are not streamed to the client
                if ev.kind == "tool_call":
                    own_calls += 1
                elif ev.kind == "content":
                    text.append(ev.text)
                elif ev.kind == "reasoning":
                    reasoning.append(ev.text)
            yield kind, x
        total += done["completion_tokens"]
        run_them = calls and not own_calls and done["finish"] == "stop" and not cancel.is_set()
        if run_them and rounds >= max_rounds:
            yield "mcp", {"event": "limit", "max_rounds": max_rounds}
            run_them = False
        if not run_them:
            for c in calls:                              # announced, never run: close them in the client's view
                yield "mcp", {"event": "result", "id": c.id, "ok": False, "skipped": True, "text": "not run",
                              "chars": 0, "truncated": False, "ms": 0}
            break
        rounds += 1
        results = []
        for c in calls:
            s, tool = hub.routes().get(c.name, (None, c.name))
            yield "mcp", {"event": "call", "id": c.id, "name": c.name, "server": s.name if s else None,
                          "tool": tool, "arguments": c.arguments, "round": rounds}
            # The call runs on a thread while this generator keeps yielding heartbeats: they reach the client as
            # keep-alives, which is how a client that went away (the web app's Stop) is noticed during a slow tool.
            box = {}

            def work(c=c, box=box):
                try:
                    box["r"] = hub.call(c.name, c.arguments, cancel)
                except McpCancelled:
                    box["cancelled"] = True
            worker = threading.Thread(target=work, daemon=True)
            worker.start()
            try:
                while worker.is_alive():
                    worker.join(1.0)
                    if worker.is_alive():
                        yield "ping", None
            except GeneratorExit:
                cancel.set()                             # the client is gone: stop the tool too
                raise
            if "r" not in box:
                break
            r = box["r"]
            print(f"[tintero] tool {c.name}: {'ok' if r['ok'] else 'error'}, {r['chars']:,} characters in "
                  f"{r['ms'] / 1000:.1f} s{' (truncated for the model)' if r['truncated'] else ''}", flush=True)
            results.append(r["text"])
            yield "mcp", {"event": "result", "id": c.id, **{k: r[k] for k in ("ok", "text", "chars", "truncated", "ms")}}
        if cancel.is_set() or len(results) < len(calls):
            done = {**done, "finish": "cancel"}
            break
        messages.append({"role": "assistant", "content": "".join(text).strip(),
                         **({"reasoning_content": "".join(reasoning).strip()}
                            if reasoning else {}),
                         "tool_calls": [{"id": c.id, "function": {"name": c.name, "arguments": c.arguments}}
                                        for c in calls]})
        messages += [{"role": "tool", "tool_call_id": c.id, "content": r} for c, r in zip(calls, results)]
        # a required tool call applies to the first answer only: after the tools ran, the model answers freely
        kw = {k: v for k, v in kw.items() if k not in ("_force_tool", "_prefill", "_blocked")}
        sampling = {k: v for k, v in (sampling or {}).items() if k != "_prefill"}
        ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel,
                                             guard=svc._loop_guard_on(sampling), media_stream=media_stream)
        sampling["_blocked"] = kw.get("_blocked")
        sampling["_think_resume"] = kw.get("_think_resume")
        sampling["_qwen4_system"] = kw.get("_qwen4_system")
    yield "done", {**done, "completion_tokens": total, "prompt_tokens": len(ids)}


# ------------------------------------------------------------------------------------------------ OpenAI
def json_from_text(text: str) -> str:
    """The JSON in an answer that was asked for JSON: the answer itself when it parses, else the inside of its first
    code fence, else the first object or array in it; the text as it was when none parses."""
    s = text.strip()
    candidates = [s]
    fence = re.search(r"```(?:json)?\s*\n(.*?)```", s, re.S)
    if fence:
        candidates.append(fence.group(1).strip())
    for c in candidates:
        try:
            json.loads(c)
            return c
        except ValueError:
            pass
    dec = json.JSONDecoder()
    for m in re.finditer(r"[\[{]", s):
        try:
            _, end = dec.raw_decode(s, m.start())
            return s[m.start():end]
        except ValueError:
            continue
    return text


def openai_chunks(svc: Service, req: dict, ids, thinking, tools, max_new, cancel, run=None):
    """`run`: the events to send instead of Service.run's (run_with_mcp); its ("mcp", {...}) items become chunks with
    an empty delta and a `tintero_mcp` field (and `strata_mcp`, its older name), which only the web app reads."""
    cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())

    def chunk(delta, finish=None):
        return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": svc.response_model(req),
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

    yield chunk({"role": "assistant", "content": ""})
    calls = 0
    streamed = {}                                  # tool call id -> index, for calls sent piece by piece
    # response_format json_object / json_schema: the answer is held and its JSON sent alone at the end
    rf = req.get("response_format")
    json_mode = isinstance(rf, dict) and rf.get("type") in ("json_object", "json_schema")
    held, held_lp = [], []
    # logprobs (a request that asks): a text chunk's choice carries its tokens' entries - OpenAI's `content` for the
    # answer, and `reasoning_content` (as the delta's field of that name) for the reasoning
    want_lp = logprobs_asked(req) is not None

    def text_chunk(delta, entries, key="content"):
        c = chunk(delta)
        if want_lp:
            lp = {"content": [], "refusal": None}
            lp[key] = list(entries or [])
            c["choices"][0]["logprobs"] = lp
        return c

    for kind, x in run if run is not None else svc.run(ids, thinking, tools, max_new, req, cancel):
        # ^ kind "ping": x carries the prompt's progress (total, cache, processed, time_ms) while the engine reads,
        #   or None while this request just waits (queued again, an MCP round's engine work)
        if kind == "ping":
            if req.get("return_progress") and req.get("stream") and isinstance(x, dict):
                c = chunk({})
                c["prompt_progress"] = x          # llama.cpp's field: the prompt read's progress, for a client's bar
                yield c
            else:
                yield None
        elif kind == "mcp":
            c = chunk({})
            c["tintero_mcp"] = c["strata_mcp"] = x
            yield c
        elif kind == "event":
            ev: Event = x
            if ev.kind == "reasoning" and ev.text:
                yield text_chunk({"reasoning_content": ev.text}, ev.logprobs, "reasoning_content")
            elif ev.kind == "content" and ev.text:
                if json_mode:
                    held.append(ev.text)
                    held_lp += ev.logprobs or []
                    continue
                yield text_chunk({"content": ev.text}, ev.logprobs)
            elif ev.kind == "tool_start":
                streamed[ev.call.id] = calls
                calls += 1
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], **ev.call.to_openai(arguments="")}]})
            elif ev.kind == "tool_args":
                yield chunk({"tool_calls": [{"index": streamed[ev.call.id], "function": {"arguments": ev.text}}]})
            elif ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            elif ev.kind == "tool_call":
                yield chunk({"tool_calls": [{"index": calls, **ev.call.to_openai()}]})
                calls += 1
        else:
            if held:
                yield text_chunk({"content": json_from_text("".join(held))}, held_lp)
            finish = "tool_calls" if calls and x["finish"] == "stop" else {"cancel": "stop"}.get(x["finish"], x["finish"])
            last = chunk({}, finish)
            pt = x.get("prompt_tokens", len(ids))     # after MCP rounds: the last round's prompt
            last["usage"] = {"prompt_tokens": pt, "completion_tokens": x["completion_tokens"],
                             "total_tokens": pt + x["completion_tokens"],
                             # the part of the prompt the conversation cache already held (OpenAI's field)
                             "prompt_tokens_details": {"cached_tokens": x.get("reused") or 0}}
            if x.get("timings"):
                last["timings"] = x["timings"]          # llama.cpp's field: the speed its clients show
            if req.get("return_token_ids") and x.get("token_ids") is not None:
                last["choices"][0]["token_ids"] = x["token_ids"]
            yield last


def watch_client(handler, cancel: threading.Event, every: float = 0.5) -> None:
    """A request's client watched on its own thread (#314): an API request writes nothing while it waits in the queue,
    and a non-streamed one nothing until its answer is done, so a client that timed out or went away was only noticed
    at its first write - queued requests nobody waited for any more piled up for hours, and each then ran its whole
    answer.  A connection the client closed (or reset) reads as end-of-file: `cancel` is set, the request leaves the
    queue (or its engine work stops).  Data the client sent meanwhile (its next request on a kept-alive connection) is
    not an end.  The watch ends with the request's cancel, the connection, or the next request on that connection
    (one watch a connection)."""
    import select
    import socket
    conn, token = handler.connection, object()
    handler._client_watch = token

    def watch():
        while not cancel.wait(every) and getattr(handler, "_client_watch", None) is token:
            try:
                ready, _, _ = select.select([conn], [], [], 0)
                if ready and conn.recv(1, socket.MSG_PEEK) == b"":
                    cancel.set()
                    return
            except ConnectionError:                     # (reset by the client: gone)
                cancel.set()
                return
            except (OSError, ValueError):               # (closed by this server: the request is done)
                return
    threading.Thread(target=watch, name="client-watch", daemon=True).start()


def openai_collect(chunks, logprobs: bool = False) -> dict:
    """The chunks as one chat.completion; `logprobs` (the request asked): the choice's logprobs, every text chunk's
    entries in order - OpenAI's `content`, and `reasoning_content` when there was reasoning."""
    content, reasoning, by_index, last, mcp = [], [], {}, None, []
    lp_content, lp_reasoning = [], []
    for c in chunks:
        if c is None or c.get("prompt_progress"):  # a heartbeat, a prompt-progress chunk: not answer content
            continue
        if c.get("tintero_mcp") or c.get("strata_mcp"):
            mcp.append(c.get("tintero_mcp") or c["strata_mcp"])
        lp = c["choices"][0].get("logprobs") or {}
        lp_content += lp.get("content") or []
        lp_reasoning += lp.get("reasoning_content") or []
        d = c["choices"][0]["delta"]
        content.append(d.get("content") or "")
        reasoning.append(d.get("reasoning_content") or "")
        for tc in d.get("tool_calls") or []:       # streamed calls arrive in pieces: merge them by index
            cur = by_index.setdefault(tc.get("index", len(by_index)), {"id": None, "type": "function",
                                                                        "function": {"name": "", "arguments": ""}})
            cur["id"] = tc.get("id") or cur["id"]
            if tc.get("namespace") is not None:
                cur["namespace"] = tc["namespace"]
            fn = tc.get("function") or {}
            cur["function"]["name"] += fn.get("name") or ""
            cur["function"]["arguments"] += fn.get("arguments") or ""
        last = c
    calls = [by_index[i] for i in sorted(by_index)]
    msg = {"role": "assistant", "content": "".join(content) or None}
    if "".join(reasoning):
        msg["reasoning_content"] = "".join(reasoning)
    if calls:
        msg["tool_calls"] = calls
    if mcp:
        msg["tintero_mcp"] = msg["strata_mcp"] = mcp
    out = {"id": last["id"], "object": "chat.completion", "created": last["created"], "model": last["model"],
           "choices": [{"index": 0, "message": msg, "finish_reason": last["choices"][0]["finish_reason"]}],
           "usage": last["usage"]}
    if logprobs:
        out["choices"][0]["logprobs"] = {"content": lp_content, "refusal": None,
                                         **({"reasoning_content": lp_reasoning} if lp_reasoning else {})}
    if last.get("timings"):
        out["timings"] = last["timings"]
    if last["choices"][0].get("token_ids") is not None:
        out["choices"][0]["token_ids"] = last["choices"][0]["token_ids"]
    return out


# ------------------------------------------------------------------------------------------------ Anthropic
def anthropic_events(svc: Service, req: dict, ids, thinking, tools, max_new, cancel):
    mid = "msg_" + uuid.uuid4().hex[:24]
    yield "message_start", {"type": "message_start", "message": {
        "id": mid, "type": "message", "role": "assistant", "model": svc.response_model(req), "content": [],
        "stop_reason": None, "stop_sequence": None, "usage": {"input_tokens": len(ids), "output_tokens": 0}}}
    index, open_kind, used_tool = -1, None, False

    def close():
        return ("content_block_stop", {"type": "content_block_stop", "index": index})

    streamed = set()
    for kind, x in svc.run(ids, thinking, tools, max_new, req, cancel):
        if kind == "ping":
            yield None
            continue
        if kind == "event":
            ev: Event = x
            if ev.kind == "tool_args":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "input_json_delta", "partial_json": ev.text}}
                continue
            if ev.kind == "tool_call" and ev.call.id in streamed:
                continue
            want = {"reasoning": "thinking", "content": "text", "tool_call": "tool_use", "tool_start": "tool_use"}[ev.kind]
            if ev.kind not in ("tool_call", "tool_start") and not ev.text:
                continue
            if ev.kind == "tool_start":
                streamed.add(ev.call.id)
                used_tool = True
            if open_kind != want or want == "tool_use":
                if open_kind is not None:
                    yield close()
                index += 1
                open_kind = want
                block = {"thinking": {"type": "thinking", "thinking": "", "signature": ""},
                         "text": {"type": "text", "text": ""},
                         "tool_use": {"type": "tool_use", "id": ev.call.id if ev.call else "", "name":
                                      ev.call.name if ev.call else "", "input": {}}}[want]
                yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": block}
            if want == "thinking":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "thinking_delta", "thinking": ev.text}}
            elif want == "text":
                yield "content_block_delta", {"type": "content_block_delta", "index": index,
                                              "delta": {"type": "text_delta", "text": ev.text}}
            elif ev.kind == "tool_start":
                pass                                # its input follows as tool_args pieces
            else:
                used_tool = True
                yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                    "type": "input_json_delta", "partial_json": json.dumps(ev.call.arguments, ensure_ascii=False)}}
        else:
            if open_kind is not None:
                yield close()
            stop = "tool_use" if used_tool and x["finish"] == "stop" else \
                "stop_sequence" if x.get("stop_sequence") else \
                {"stop": "end_turn", "length": "max_tokens", "cancel": "end_turn"}[x["finish"]]
            # the final counts, Anthropic's way: input_tokens leaves out what the conversation cache already held,
            # which is cache_read_input_tokens (message_start could only say the whole prompt)
            reused = min(x.get("reused") or 0, len(ids))
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": stop,
                                                                       "stop_sequence": x.get("stop_sequence")},
                                    "usage": {"input_tokens": len(ids) - reused, "cache_read_input_tokens": reused,
                                              "output_tokens": x["completion_tokens"]}}
            yield "message_stop", {"type": "message_stop"}


def anthropic_collect(events) -> dict:
    msg, blocks = None, []
    for item in events:
        if item is None:                           # a heartbeat
            continue
        name, e = item
        if name == "message_start":
            msg = e["message"]
        elif name == "content_block_start":
            blocks.append(dict(e["content_block"]))
        elif name == "content_block_delta":
            d, b = e["delta"], blocks[-1]
            if d["type"] == "text_delta":
                b["text"] += d["text"]
            elif d["type"] == "thinking_delta":
                b["thinking"] += d["thinking"]
            else:                                  # input_json_delta pieces: parsed when complete
                b["_json"] = b.get("_json", "") + d["partial_json"]
        elif name == "content_block_stop" and blocks and "_json" in blocks[-1]:
            b = blocks[-1]
            b["input"] = json.loads(b.pop("_json") or "{}")
        elif name == "message_delta":
            msg["stop_reason"] = e["delta"]["stop_reason"]
            msg["stop_sequence"] = e["delta"].get("stop_sequence")
            msg["usage"].update(e["usage"])
    msg["content"] = blocks
    return msg


# ------------------------------------------------------------------------------------------------ HTTP
def _backlog() -> int:
    try:
        return max(5, int(os.environ.get("MAYA_HTTP_BACKLOG") or 256))
    except ValueError:
        return 256


def request_timeout() -> float:
    """Seconds one socket read or write may wait (a client that sends half a request and nothing more must not hold a
    thread for ever): 300 by default, MAYA_REQUEST_TIMEOUT_S changes it.  Per operation: a long answer that writes
    nothing while it thinks is not cut."""
    try:
        s = float(os.environ.get("MAYA_REQUEST_TIMEOUT_S", "0"))
    except ValueError:
        s = 0.0
    return s if s > 0 else 300.0


def body_limit() -> int:
    """The most a request body may hold, in bytes (it is read into memory): 256 MiB, a million-token conversation with
    room to spare; MAYA_MAX_BODY_MIB changes it.  A larger one is answered 413 before it is read (Strata #893)."""
    try:
        mib = int(os.environ.get("MAYA_MAX_BODY_MIB", "0"))
    except ValueError:
        mib = 0
    return (mib if mib > 0 else 256) << 20


class BadBody(Exception):
    """A request body that cannot be read (a bad Content-Length, a malformed or oversized chunked body)."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def key_list(value) -> list[str]:
    """The API keys the server accepts (Strata #1344): llama.cpp's form, several separated by commas ("k1,k2"), or a
    list in the config ("api_key": ["k1", "k2"], for a key that contains a comma)."""
    if not value:
        return []
    if isinstance(value, (list, tuple)):
        return [str(k) for k in value if str(k)]
    return [k.strip() for k in str(value).split(",") if k.strip()]


def bind_worker_identity(env: dict, api_key, tokenizer, template, backend: str) -> dict:
    key = single_key(api_key) if DOMAIN in env else None
    configure_prefix_scope(env, [key] if key else [], tokenizer, template, backend)
    return WorkerEnvironment(env, key) if DOMAIN in env else env


def worker_env(cfg: dict, api_key, tokenizer, template) -> dict:
    """Bind the effective HTTP identity before opening a worker or its caches."""
    env = child_env(cfg)
    # export_env stringifies config values. Validate the original values too.
    raw = cfg.get("env") or {}
    directory = "TINTERO_PREFIX_PERSIST_DIR"
    if os.name == "nt":
        for name in raw:
            if name.upper() in ((DOMAIN, SCOPE, directory) if DOMAIN in env else (DOMAIN,)) and name != name.upper():
                raise ValueError(f"{name.upper()} requires its uppercase spelling")
    if DOMAIN in env:
        if DOMAIN in os.environ and os.environ[DOMAIN] != env[DOMAIN]:
            raise ValueError("conflicting TINTERO_WORKER_DOMAIN labels")
        for name in (DOMAIN, directory):
            if name in raw and not isinstance(raw[name], str):
                raise ValueError(f"{name} must be a string")
    if env.get("IK2_BATCH_PREFIX") in ("copy", "share") and cfg.get("vision"):
        raise ValueError("approved batch prefixes require a text-only worker")
    return bind_worker_identity(env, api_key, tokenizer, template, cfg.get("backend", "native"))


def parse_cors_origins(value) -> list[str]:
    """The config's "cors_origins": a list of page origins such as "http://127.0.0.1:8090" (or ["*"]) -> the list
    without trailing slashes; missing or empty = none (no CORS headers at all).  A ValueError says what is wrong."""
    if value is None or value == "":
        return []
    if not isinstance(value, list) or not all(isinstance(o, str) and o.strip() for o in value):
        raise ValueError('"cors_origins" must be a list of origins like "http://127.0.0.1:8090" (or ["*"])')
    return [o.strip().rstrip("/") for o in value]


def make_handler(svc: Service):
    worker = getattr(getattr(svc, "engine", None), "_worker_env", None)
    if isinstance(worker, WorkerEnvironment):
        if not worker.accepts(single_key(svc.api_key)):
            raise ValueError("the HTTP identity does not match the dedicated worker")
    else:
        worker = None

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.0"                       # SSE ends by closing the connection
        answer_started = False                              # a malformed request's 400 only replaces an answer not begun
        timeout = request_timeout()

        def log_message(self, fmt, *args):
            pass

        def send_response(self, code, message=None):
            self.answer_started = True
            super().send_response(code, message)

        def _body(self) -> bytes:
            """The request body: Content-Length checked first (a bad one is a 400, one over body_limit() a 413 before
            anything is read), or a Transfer-Encoding: chunked one from a relay that does not buffer it."""
            limit = body_limit()
            te = self.headers.get("Transfer-Encoding", "") or ""
            if te.split(",")[-1].strip().lower() == "chunked":
                parts, total = [], 0
                while True:
                    line = self.rfile.readline(1025)
                    try:
                        size = int(line.split(b";", 1)[0].strip(), 16)
                    except ValueError:
                        raise BadBody(400, "malformed chunked request body") from None
                    if size < 0 or not line.endswith(b"\n"):
                        raise BadBody(400, "malformed chunked request body")
                    if size == 0:
                        for _ in range(64):                  # the trailers, up to the blank line
                            if self.rfile.readline(8193).strip() == b"":
                                break
                        return b"".join(parts)
                    total += size
                    if total > limit:
                        self.close_connection = True
                        raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                           "(TINTERO_MAX_BODY_MIB raises the limit)")
                    piece = self.rfile.read(size)
                    if len(piece) != size or self.rfile.read(2) != b"\r\n":
                        raise BadBody(400, "malformed chunked request body")
                    parts.append(piece)
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                raise BadBody(400, "invalid Content-Length") from None
            if length < 0:
                raise BadBody(400, "invalid Content-Length")
            if length > limit:
                self.close_connection = True                 # not read: the connection ends with the answer
                raise BadBody(413, f"the request body is larger than {limit >> 20} MiB "
                                   "(TINTERO_MAX_BODY_MIB raises the limit)")
            return self.rfile.read(length)

        def _json(self, code, obj):
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _systemone(self):
            from serve.systemone.http import (DEFAULT_MAX_REQUESTS, DEFAULT_MAX_REQUEST_BYTES,
                                              handle_systemone_http)
            model_limits = getattr(svc, "systemone_model_limits", None) or {}
            if model_limits:
                max_body = max(model_limits.values())
            else:
                max_body = getattr(svc, "systemone_max_request_bytes", None) or DEFAULT_MAX_REQUEST_BYTES
            model_admissions = getattr(svc, "systemone_model_admissions", None) or None
            model_max_requests = getattr(svc, "systemone_model_max_requests", None) or None
            model_labels = getattr(svc, "systemone_model_labels", None) or None
            handle_systemone_http(
                self,
                getattr(svc, "systemone_registry", None),
                getattr(svc, "systemone_backends", None) or {},
                limit=min(body_limit(), max_body),
                admission=getattr(svc, "systemone_admission", None),
                max_requests=getattr(svc, "systemone_max_requests", DEFAULT_MAX_REQUESTS),
                model_limits=model_limits or None,
                model_admissions=model_admissions,
                model_max_requests=model_max_requests,
                model_labels=model_labels,
            )

        def _llamacpp_model(self, op: str):
            """llama.cpp's /models/load and /models/unload: Open WebUI's Models page (load / switch)."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "TINTERO_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            try:
                body = json.loads(self._body().decode() or "{}")
            except Exception:  # noqa: BLE001 - no body: the running model
                body = {}
            name = (body or {}).get("model") or svc.model
            if name != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if op == "unload":
                state = svc.unload()
                if state == "busy":
                    self._json(409, {"error": {"message": "a request is running or waiting; unload when idle"}})
                elif state == "unsupported":
                    self._json(400, {"error": {"message": "this engine cannot unload"}})
                else:
                    self._json(200, {"model": name, "status": {"value": "unloaded"}})
                return
            if hasattr(svc.engine, "alive") and svc.engine.alive():
                self._json(200, {"model": name, "status": {"value": "loaded"}})
                return
            if not svc.fifo.acquire(blocking=True):
                self._json(503, {"error": {"message": "the engine has no free place to start"}})
                return
            try:
                svc.ensure_engine()
            except Exception as e:  # noqa: BLE001 - the reason goes back to the caller
                self._json(503, {"error": {"message": f"the engine did not start: {e}"}})
                return
            finally:
                svc.fifo.release()
            self._json(200, {"model": name, "status": {"value": "loaded"}})

        def _models_sse(self):
            """llama.cpp's /models/sse: the Models page's live state, a snapshot every few seconds."""
            if not getattr(svc, "model_management", False):
                self._json(404, {"error": {"message": "model management is off (remove \"model_management\": false, or "
                                                      "TINTERO_MODEL_MANAGEMENT=1, turns it on)"}})
                return
            if not self._authorized():
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    alive = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    value = "loaded" if alive else ("unloaded" if svc.unloaded else "loading")
                    payload = {"object": "list", "data": [{"id": svc.model, "status": {"value": value}}]}
                    self.wfile.write(("data: " + json.dumps(payload) + "\n\n").encode())
                    self.wfile.flush()
                    time.sleep(5)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def _cors_allow(self):
            """The Access-Control-Allow-Origin value for this request, or None: only /v1/* paths and only an origin the
            config's cors_origins lists (or "*")."""
            if not svc.cors_origins or not self.path.split("?")[0].startswith("/v1/"):
                return None
            if "*" in svc.cors_origins:
                return "*"
            origin = (self.headers.get("Origin") or "").rstrip("/")
            return origin if origin and origin in svc.cors_origins else None

        def end_headers(self):
            # every answer (JSON, a stream, an error) to an allowed page carries the CORS header - one place for all
            allow = self._cors_allow()
            if allow:
                self.send_header("Access-Control-Allow-Origin", allow)
                if allow != "*":
                    self.send_header("Vary", "Origin")
            super().end_headers()

        def do_OPTIONS(self):
            # a CORS preflight: no credentials come with it, so no API key; granted only for cors_origins
            allow = self._cors_allow()
            self.send_response(204 if allow else 403)
            if allow:
                self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
                asked = self.headers.get("Access-Control-Request-Headers")
                self.send_header("Access-Control-Allow-Headers", asked or "Content-Type, Authorization, x-api-key")
                self.send_header("Access-Control-Max-Age", "600")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def _authorized(self) -> bool:
            if worker is None and not svc.api_key:
                return True
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            if worker is not None:
                # A scoped listener cannot silently become public or change owners.
                n = len(self.headers.get_all("Authorization", [])) + len(self.headers.get_all("x-api-key", []))
                if n == 1 and worker.accepts(single_key(svc.api_key)) and given and worker.accepts(given):
                    return True
            elif given and any(hmac.compare_digest(given.encode(), k.encode()) for k in key_list(svc.api_key)):
                return True
            self._json(401, {"error": {"type": "authentication_error", "message": "missing or wrong API key"}})
            return False

        def _response_owner(self):
            if worker is None and not svc.api_key:
                return "public"
            auth = self.headers.get("Authorization", "")
            given = auth[7:].strip() if auth.lower().startswith("bearer ") else self.headers.get("x-api-key", "")
            return hashlib.sha256(given.encode()).hexdigest()

        def _response_lookup(self, owner, response_id):
            try:
                return svc.response_jobs.get(owner, response_id)
            except KeyError:
                return svc.responses.get(owner, response_id)

        def _background_stream(self, owner, response_id, after=-1):
            try:
                svc.response_jobs.check_cursor(owner, response_id, after)
            except KeyError:
                raise JobError(409, "background event history is no longer retained") from None
            with svc.response_jobs.reader(owner, response_id, after) as events:
                self._write_background_stream(events, after)

        def _write_background_stream(self, events, after):
            self.connection.settimeout(svc.response_limits["STREAM_TIMEOUT_S"])
            self._sse()
            try:
                for item in events:
                    if item is None:
                        self.wfile.write(b": keep-alive\n\n")
                    else:
                        name, payload = item
                        after = payload["sequence_number"]
                        self.wfile.write(f"event: {name}\n".encode() + b"data: " +
                                         json.dumps(payload, ensure_ascii=False).encode() + b"\n\n")
                    self.wfile.flush()
            except (JobError, KeyError) as exc:
                payload = {"type": "error", "code": "event_history_unavailable", "param": None,
                           "message": str(exc), "sequence_number": after + 1}
                try:
                    self.wfile.write(b"event: error\ndata: " + json.dumps(payload).encode() + b"\n\n")
                except OSError:
                    pass
            except OSError:
                pass
            finally:
                events.close()

        def _response_resource(self, delete=False):
            if not self._authorized():
                return
            parts = self.path.split("?")[0].rstrip("/").removeprefix("/v1/responses/").split("/")
            query = parse_qs(urlsplit(self.path).query, keep_blank_values=True)
            if len(parts) > 2 or (len(parts) == 2 and (parts[1] != "input_items" or delete)):
                return self._json(404, {"error": {"message": "not found"}})
            try:
                owner = self._response_owner()
                if delete:
                    if query:
                        raise ValueError("response deletion does not support query options")
                    removed = False
                    for store in (svc.response_jobs, svc.responses):
                        try:
                            store.delete(owner, parts[0])
                            removed = True
                        except KeyError:
                            pass
                    if not removed:
                        raise KeyError(parts[0])
                    return self._json(200, {"id": parts[0], "object": "response.deleted", "deleted": True})
                stored = self._response_lookup(owner, parts[0])
                if len(parts) == 1 and query:
                    if (set(query) - {"stream", "starting_after"} or query.get("stream") != ["true"] or
                            any(len(value) != 1 for value in query.values())):
                        raise ValueError("retrieve accepts stream=true and optional starting_after")
                    after = int(query["starting_after"][0]) if "starting_after" in query else -1
                    if "starting_after" in query and after < 0:
                        raise ValueError("starting_after must be nonnegative")
                    return self._background_stream(owner, parts[0], after)
                result = input_page(stored["input"], query) if len(parts) == 2 else stored["response"]
                self._json(200, result)
            except KeyError:
                self._json(404, {"error": {"type": "invalid_request_error", "message": "stored response not found"}})
            except (JobError, StoreBusy) as exc:
                self._json(getattr(exc, "status", 503), {"error": {"type": "server_error", "message": str(exc)}})
            except ValueError as exc:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(exc)}})

        def _response_cancel(self, path):
            parts = path.removeprefix("/v1/responses/").split("/")
            if len(parts) != 2 or parts[1] != "cancel" or "?" in self.path:
                return self._json(404, {"error": {"message": "not found"}})
            owner = self._response_owner()
            try:
                out = svc.response_jobs.cancel(owner, parts[0])
            except KeyError:
                try:
                    out = self._response_lookup(owner, parts[0])["response"]
                except KeyError:
                    return self._json(404, {"error": {"message": "background response not found"}})
                if not out.get("background"):
                    raise ValueError("only background responses can be cancelled")
            self._json(200, out)

        def _mongrelkv_tenant(self) -> str:
            hdr = self.headers.get("X-MongrelKV-Tenant")
            if hdr:
                return hdr.strip()
            qs = parse_qs(urlsplit(self.path).query)
            return (qs.get("tenant_id") or ["default"])[0].strip() or "default"

        def _mongrelkv_pages_put(self):
            if not self._authorized() or self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")
            if not path.startswith("/v1/mongrelkv/pages/"):
                self._json(404, {"error": {"message": "not found"}})
                return
            page_id = path[len("/v1/mongrelkv/pages/"):]
            try:
                if not svc.mongrel_kv_policy.enabled:
                    raise mongrelkv_api.MongrelKVRequestError(
                        "security_violation", "MongrelKV is disabled; start server with --enable-mongrel-kv-dir"
                    )
                if not svc.mongrel_kv_policy.allow_inline:
                    raise mongrelkv_api.MongrelKVRequestError(
                        "security_violation", "inline MongrelKV page upload requires --mongrel-kv-allow-inline"
                    )
                try:
                    n = int(self.headers.get("Content-Length") or "0")
                except ValueError:
                    raise mongrelkv_api.MongrelKVRequestError("invalid_request", "invalid Content-Length") from None
                if n <= 0 or n > svc.mongrel_kv_policy.max_inline_bytes:
                    raise mongrelkv_api.MongrelKVRequestError(
                        "capacity_exceeded" if n > svc.mongrel_kv_policy.max_inline_bytes else "invalid_request",
                        f"page payload size {n} outside [1, {svc.mongrel_kv_policy.max_inline_bytes}]",
                    )
                raw = self.rfile.read(n)
                if len(raw) != n:
                    raise mongrelkv_api.MongrelKVRequestError("invalid_request", "truncated upload body")
                meta = svc.mongrel_kv_store.put(
                    self._mongrelkv_tenant(), page_id, raw, owner_id=self._response_owner()
                )
                self._json(200, meta)
            except mongrelkv_api.MongrelKVRequestError as e:
                self._json(e.status_code, e.to_error_body())

        def do_PUT(self):
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/mongrelkv/pages/"):
                self._mongrelkv_pages_put()
            elif self._authorized():
                self._json(404, {"error": {"message": "not found"}})

        def do_DELETE(self):
            if self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")
            if path.startswith("/v1/responses/"):
                self._response_resource(delete=True)
            elif path.startswith("/v1/mongrelkv/pages/"):
                if not self._authorized():
                    return
                try:
                    if not svc.mongrel_kv_policy.enabled or not svc.mongrel_kv_policy.allow_inline:
                        raise mongrelkv_api.MongrelKVRequestError(
                            "security_violation", "inline MongrelKV page store is disabled"
                        )
                    page_id = path[len("/v1/mongrelkv/pages/"):]
                    deleted = svc.mongrel_kv_store.delete(
                        self._mongrelkv_tenant(), page_id, owner_id=self._response_owner()
                    )
                    if not deleted:
                        self._json(404, {"error": {"type": "invalid_request_error", "message": "page not found"}})
                    else:
                        self._json(200, {"deleted": True, "page_id": page_id})
                except mongrelkv_api.MongrelKVRequestError as e:
                    self._json(e.status_code, e.to_error_body())
            elif self._authorized():
                self._json(404, {"error": {"message": "not found"}})

        def _web_file(self, name, index=False):
            """The web app (serve/web): public like /health, since every call it makes sends the key itself.  The page
            only at / (relative paths resolve from there); under /web/ the page's own files, by plain name, never a
            link or anything outside serve/web."""
            ext = os.path.splitext(name)[1].lower()
            kind = WEB_TYPES.get(ext)
            ok = index or (WEB_NAME.fullmatch(name) is not None and ext != ".html")
            try:
                f = WEB_DIR / name
                ok = ok and kind is not None and f.is_file() and not f.is_symlink() \
                    and f.resolve().parent == WEB_DIR.resolve()
                body = f.read_bytes() if ok else b""
            except (OSError, ValueError):
                ok = False
            if not ok:
                self._json(404, {"error": {"message": "not found"}})
                return
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", WEB_CSP)
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?")[0].rstrip("/")
            if path == "/models/sse":
                self._models_sse()
                return
            if path.startswith("/v1/responses/"):
                self._response_resource()
                return
            raw = self.path.split("?")[0]
            if raw == "/":
                self._web_file("index.html", index=True)
                return
            if raw.startswith("/web/"):
                self._web_file(raw[len("/web/"):])
                return
            if path == "/metrics":
                if self._authorized():
                    # the last 12 requests; `?requests=all` every one kept (the Monitor's "Show all")
                    self._json(200, svc.metrics(all_requests="requests=all" in self.path))
                return
            if path == "/metrics/prometheus":
                if self._authorized():
                    body = svc.prometheus().encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                return
            if path == "/mcp":
                # the MCP servers, their state and tools (the web app's switch and Monitor card)
                if self._authorized():
                    self._json(200, svc.mcp.status() if svc.mcp else {"servers": [], "tools": 0})
                return
            if path == "/health":
                # the run config's recommended settings: the web app's Chat defaults until its user picks their own
                rec = {k: v for k, v in svc.sampling_defaults.items() if k in ("temperature", "top_p", "top_k", "min_p")}
                if svc.default_effort:   # (Inkling's by its own names)
                    named = getattr(svc.template, "inkling", False)
                    rec["reasoning_effort"] = (effort_name if named else effort_level)(
                        svc.default_effort) or svc.default_effort
                engine_info = getattr(svc.engine, "info", {})
                slot_info = {key: engine_info[key] for key in ("cache_slots", "active_slots", "slot_park_mib", "slot_disk_mib")
                             if key in engine_info}
                status = "reloading" if svc.reloading() else "ok"
                engine_ready = getattr(svc.engine, "ready", getattr(svc.engine, "alive", None))
                ready = (status == "ok" and not svc.unloaded and svc.engine.max_context > 0
                         and (engine_ready is None or engine_ready()))
                self._json(200, {"status": status, "ready": ready,
                                 "max_context": svc.engine.max_context, "model": svc.model,
                                 **slot_info,
                                 "max_text_file": text_file_limit(svc.engine.max_context),
                                 "images": svc.vision is not None, "api_key": bool(svc.api_key), "defaults": rec,
                                 # videos: as /v1/models' input_modalities
                                 "videos": svc.supports_video(),
                                 "version": MAYA_VERSION, "mcp_tools": bool(svc.mcp), "unloaded": svc.unloaded,
                                 # start_unloaded: the server started without the model; load_error: why the last
                                 # load failed (the next request tries again), None after a good one
                                 "start_unloaded": bool(svc.start_unloaded), "load_error": svc.load_error,
                                 # the web chat sends past answers' thinking back (a Qwen3.x template keeps it): the
                                 # history then reads as the model wrote it, and the next turn goes on from there
                                 "history_thinking": bool(getattr(svc.template, "keeps_thinking", False)),
                                 "ablate": svc.ablate_state()})
            elif path == "/api/context":
                # the dashboard's Context size: the range, the measured cost of the current size, a reload's state
                if self._authorized():
                    self._json(200, svc.context_limits())
            elif path == "/api/thinking-budget":
                if self._authorized():
                    self._json(200, svc.think_budget_info())
            elif path == "/api/update":
                # About > Updates: the latest release (GitHub, cached six hours; ?force=1 asks now) and how to
                # install it
                if self._authorized():
                    self._json(200, svc.updater.check(force="force=1" in self.path))
            elif path == "/status":
                if not self._authorized():   # (it carries `tail`: the last 600 characters written)
                    return
                with svc.status_lock:
                    s = dict(svc.status)
                    answering = svc.latest_request in svc.current_requests
                now = time.time()
                if s.get("busy"):
                    s["elapsed_s"] = round(now - s["started"], 1)
                    if answering:
                        s["tokens_per_s"] = round(svc._tok_s(), 1)
                        s["tokens_per_s_mean"] = round(svc._tok_s_mean(), 1)
                s.pop("started", None)
                self._json(200, s)
            elif path in ("/v1/models", "/models"):
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    model = {"id": svc.model, "object": "model",
                             "status": {"value": "loaded" if loaded else "loading" if svc.loading else "unloaded"},
                             "meta": {"n_ctx": svc.engine.max_context},
                             # (the same capacity under the name generic OpenAI-compatible
                             # clients read on a model listing: pi-ai discovery, open-webui, llama.cpp's server clients, ... - n_ctx stays above;
                             # no max_output_tokens: a client asking for the whole context as output gets a 400)
                             "context_length": svc.engine.max_context,
                             # (videos: Service.supports_video)
                             "architecture": {"input_modalities": ["text"] if svc.vision is None else
                                              ["text", "image", "video"] if svc.supports_video() else
                                              ["text", "image"],
                                              "output_modalities": ["text"]}}
                    models = [model] if loaded or svc.unloaded or svc.loading or svc.live_lora else []
                    if svc.live_lora:
                        models.extend({**model, "id": name, "parent": svc.model}
                                      for name in svc.live_lora.names())
                    if getattr(svc, "systemone_registry", None) is not None and svc.systemone_backends:
                        from serve.systemone.http import systemone_model_entries
                        models.extend(systemone_model_entries(svc.systemone_registry, svc.systemone_backends))
                    self._json(200, {"object": "list", "data": models})
            elif path == "/props":
                if self._authorized():
                    self._props()
            elif path == "/slots":
                if self._authorized():
                    loaded = not hasattr(svc.engine, "alive") or svc.engine.alive()
                    with svc.status_lock:
                        busy = bool(svc.status.get("busy"))
                    n_slots = max(1, int(getattr(svc.engine, "multi", 0) or 0))
                    with svc.status_lock:
                        active = svc.active
                    slots = [{"id": i, "n_ctx": svc.engine.max_context,
                              "is_processing": busy if n_slots == 1 else i < active} for i in range(n_slots)]
                    self._json(200, slots if loaded else [])
            elif path == "/v1/status":
                if self._authorized():
                    self._json(200, svc.v1_status())
            elif path == "/v1/mongrelkv/pages":
                if self._authorized():
                    try:
                        if not svc.mongrel_kv_policy.enabled or not svc.mongrel_kv_policy.allow_inline:
                            raise mongrelkv_api.MongrelKVRequestError(
                                "security_violation", "inline MongrelKV page store is disabled"
                            )
                        self._json(
                            200,
                            {
                                "object": "list",
                                "data": svc.mongrel_kv_store.list_meta(
                                    self._mongrelkv_tenant(), owner_id=self._response_owner()
                                ),
                            },
                        )
                    except mongrelkv_api.MongrelKVRequestError as e:
                        self._json(e.status_code, e.to_error_body())
            else:
                self._json(404, {"error": {"message": "not found"}})

        def _foreign_page(self) -> bool:
            """A browser page on another site (its Origin neither this server nor in cors_origins): it can post a
            text/plain body with no CORS preflight (CSRF), so it is refused before anything runs.  curl and the SDKs
            send no Origin."""
            origin = self.headers.get("Origin")
            if not origin or origin.split("://", 1)[-1] == self.headers.get("Host", "") or self._cors_allow():
                return False
            self._json(403, {"error": {"type": "permission_error", "message": "requests from other web pages are "
                                       "refused (the config's cors_origins lists the pages allowed)"}})
            return True

        def _fail(self, code, kind, message):
            """An error as JSON, while nothing was sent; once an answer has begun (a stream), only the log has it."""
            if self.answer_started:
                print(f"[tintero] request failed mid-answer: {message}", file=sys.stderr, flush=True)
                self.close_connection = True
                return
            self._json(code, {"error": {"type": kind, "message": message}})

        def _lora_admin(self, load):
            body = self._body()
            registry = svc.live_lora
            if registry is None or not svc.model_management:
                return self._fail(404, "invalid_request_error", "live LoRA management is disabled")
            peer = ipaddress.ip_address(self.client_address[0])
            source = getattr(peer, "ipv4_mapped", None) or peer
            host = urlsplit("//" + self.headers.get("Host", "")).hostname
            try:
                local_host = host == "localhost" or ipaddress.ip_address(host).is_loopback
            except ValueError:
                local_host = False
            if (not source.is_loopback or not local_host or
                    any(self.headers.get(h) for h in ("Forwarded", "X-Forwarded-For", "X-Forwarded-Host"))):
                return self._fail(403, "invalid_request_error", "live LoRA management requires a loopback connection")
            if not self._own_page("LoRA aliases can be managed"):
                return
            req = json.loads(body or b"{}")
            if not isinstance(req, dict):
                raise ValueError("the request body must be a JSON object")
            name = req.get("lora_name")
            if load:
                scale = req.get("scale", 1.0)
                if type(scale) not in (int, float) or not -3.402823466e38 <= scale <= 3.402823466e38:
                    raise ValueError("scale must be a finite float32 number")
                registry.load(name, req.get("lora_path"), float(scale))
            else:
                try:
                    registry.unload(name)
                except KeyError:
                    return self._fail(404, "invalid_request_error", "LoRA alias not found")
            self._json(200, {"lora_name": name, "status": "loaded" if load else "unloaded"})

        def _resolve_lora(self, req):
            model = req.get("model", svc.model)
            try:
                return svc.live_lora.resolve(model)
            except KeyError:
                raise BadBody(404, "model not found") from None

        def do_POST(self):
            TURN.clear() if TURN_TRACE else None
            turn_mark("http")
            if not self._authorized() or self._foreign_page():
                return
            path = self.path.split("?")[0].rstrip("/")   # Claude Code posts /v1/messages?beta=true
            try:
                if path in ("/v1/load_lora_adapter", "/v1/unload_lora_adapter"):
                    self._lora_admin(path == "/v1/load_lora_adapter")
                    return
                if path in ("/models/load", "/models/unload"):
                    self._llamacpp_model(path.rsplit("/", 1)[1])
                    return
                if path.startswith("/v1/responses/") and path.endswith("/cancel"):
                    self._response_cancel(path)
                    return
                if path == "/api/context":
                    self._context()
                    return
                if path == "/api/thinking-budget":
                    body = self._body()
                    if not self._own_page("the thinking budget can be changed"):
                        return
                    try:
                        req = json.loads(body or b"{}")
                        out = svc.set_think_budget(req.get("budget") if isinstance(req, dict) else None)
                    except (TypeError, ValueError, OSError) as e:
                        self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                        return
                    self._json(200, out)
                    return
                if path == "/v1/systemone":
                    self._systemone()
                    return
                raw_ = self._body()
                turn_mark("body")
                if path not in ("/tokenize", "/detokenize", "/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    self._json(404, {"error": {"message": "not found"}})
                    return
                req = json.loads(raw_ or b"{}")
                turn_mark("json")
                if not isinstance(req, dict):
                    raise ValueError("the request body must be a JSON object")
                if path == "/tokenize":                      # llama.cpp's and vLLM's: a text's or a prompt's ids
                    self._json(200, svc.tokenize(req))
                    return
                if path == "/detokenize":
                    self._json(200, svc.detokenize(req))
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and svc.reloading():
                    # a context change is reloading the model: say so, and when to try again
                    why = "the model is reloading with a new context size; try again in a minute"
                    body = json.dumps({"error": {"type": "overloaded_error", "message": why}}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Retry-After", "30")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages") and not mongrelkv_api.has_mongrel_kv_fields(req):
                    # file parts (OpenAI file / Responses input_file / Anthropic document): their text, or a
                    # scanned PDF's pages as pictures, before anything reads the messages (serve/attach.py)
                    attach.expand_request(req, {"/v1/responses": "responses", "/v1/messages": "anthropic"}.get(
                        path, "openai"), want_images=svc.vision is not None,
                        text_limit=text_file_limit(svc.engine.max_context))
                if path == "/v1/chat/completions":
                    self._openai(req)
                elif path == "/v1/responses":
                    self._responses(req)
                elif path == "/v1/messages":
                    self._anthropic(req)
                else:
                    self._json(404, {"error": {"message": "not found"}})
            except mongrelkv_api.MongrelKVRequestError as e:
                if self.answer_started:
                    self._fail(e.status_code, "invalid_request_error", e.message)
                else:
                    self._json(e.status_code, e.to_error_body(anthropic=path == "/v1/messages"))
            except BadBody as e:
                self._fail(e.status, "invalid_request_error", str(e))
            except (JobError, StoreBusy) as e:
                self._fail(getattr(e, "status", 503), "server_error", str(e))
            except ValueError as e:                          # (a ContextOverflow with its code)
                if self.answer_started:
                    self._fail(400, "invalid_request_error", str(e))
                else:
                    self._json(400, error_body(e))
            except EngineFault as e:                         # (not streamed - a status SDKs do not retry)
                if self.answer_started:
                    self._fail(503, "server_error", died_text(e))
                else:
                    self._json(ENGINE_ERROR_STATUS, engine_error_body(e, anthropic=path == "/v1/messages"))
            except EngineDied as e:
                self._fail(503, "server_error", died_text(e))
            except (KeyError, TypeError, AttributeError, IndexError) as e:
                # a field of the wrong shape (Strata: a 400 with the traceback in the log, not a dropped connection)
                traceback.print_exc()
                self._fail(400, "invalid_request_error", f"malformed request ({type(e).__name__}: {e})")

        def _props(self):
            model = parse_qs(urlsplit(self.path).query).get("model", [svc.model])[0]
            if model != svc.model:
                self._json(404, {"error": {"message": "model not found"}})
                return
            if hasattr(svc.engine, "alive") and not svc.engine.alive() and not (svc.unloaded or svc.loading):
                self._json(503, {"error": {"message": "the engine is not running"}})
                return
            defaults = svc.sampling_defaults
            names = {"repetition_penalty": "repeat_penalty", "penalty_last_n": "repeat_last_n"}
            params = {names.get(k, k): v for k, v in defaults.items()
                      if k in ("temperature", "top_p", "top_k", "min_p", "seed", "repetition_penalty",
                               "presence_penalty", "frequency_penalty", "penalty_last_n")}
            params["n_predict"] = -1
            props = {"default_generation_settings": {"n_ctx": svc.engine.max_context, "params": params},
                     "total_slots": max(1, int(getattr(svc.engine, "multi", 0) or 0)), "model_alias": svc.model, "chat_template": svc.template.source,
                     "modalities": {"vision": svc.vision is not None}, "models_autoload": False,
                     "is_sleeping": False}
            if getattr(svc.engine, "model_path", None):
                props["model_path"] = svc.engine.model_path
            version = getattr(svc.engine, "info", {}).get("version")
            if version:
                props["build_info"] = "Tintero " + str(version)
            # the refusal ablation: whether the engine has a direction loaded (the Chat's switch shows only then),
            # and the default for requests that leave `ablate` out
            props["ablate"] = svc.ablate_state()
            if svc.mongrel_kv_policy.enabled:
                mk_fmts = _mongrel_kv_supported_formats(svc)
                if mk_fmts:
                    props["supports_mongrel_kv_v2"] = True
                    props["mongrel_kv_formats"] = mk_fmts
            self._json(200, props)

        def _own_page(self, what) -> bool:
            """Only JSON (a form or a "simple" cross-site request can't send it without a CORS preflight, which this
            server grants only to the config's cors_origins and only on /v1/*) and no foreign Origin: a web page
            elsewhere must not change settings or run tools."""
            if not self.headers.get("Content-Type", "").startswith("application/json"):
                self._json(415, {"error": {"message": "send application/json"}})
                return False
            origin = self.headers.get("Origin")
            if origin and origin.split("://", 1)[-1] != self.headers.get("Host", ""):
                self._json(403, {"error": {"message": f"{what} only from the server's origin"}})
                return False
            return True

        def _context(self):
            # It reloads the model for every client, so only the app's own page may ask for it
            body = self._body()
            if not self._own_page("the context size can be changed"):
                return
            try:
                req = json.loads(body or b"{}")
                n = int(req.get("max_context")) if isinstance(req, dict) else 0
                reload = svc.set_context(n)
            except (TypeError, ValueError) as e:
                self._json(400, {"error": {"type": "invalid_request_error", "message": str(e)}})
                return
            self._json(202, {"reload": reload})

        def _sse(self):
            # token frames are small and flushed as they come; Nagle would otherwise hold one
            # for the peer's delayed ACK (~40 ms) on its way to the client.
            try:
                import socket
                self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            except OSError:
                pass
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()

        def _responses(self, req):
            owner = self._response_owner()
            mk_req = svc.validate_mongrelkv_request(req, endpoint="responses", owner_id=owner)
            try:
                previous = req.get("previous_response_id")
                if previous is not None:
                    if not isinstance(previous, str) or not previous:
                        raise ValueError("previous_response_id must be a nonempty string")
                    stored = self._response_lookup(owner, previous)
                    if stored["response"]["status"] not in ("completed", "incomplete"):
                        raise JobError(409, "previous response is not a completed or incomplete generation")
                    added = req.get("input", [])
                    if isinstance(added, str):
                        added = [{"role": "user", "content": added}]
                    if not isinstance(added, list):
                        raise ValueError("input must be a string or array of input items")
                    req = {**req, "input": stored["input"] + stored["response"]["output"] + added}
            except KeyError:
                return self._json(404, {"error": {"type": "invalid_request_error",
                                                 "message": "previous_response_id: stored response not found"}})
            norm_in = req
            if mk_req is not None or "cache_salt" in req:
                norm_in = {k: v for k, v in req.items()
                           if k not in mongrelkv_api.MONGREL_KV_REQUEST_FIELDS and k != "cache_salt"}
            sampling = normalize_request(norm_in)
            if "cache_salt" in req and mk_req is None:
                sampling["cache_salt"] = req["cache_salt"]
            if mk_req is not None:
                sampling["_mongrel_kv"] = mk_req
                sampling["enable_thinking"] = False
                for k in ("reasoning_effort", "effort", "effort_name", "thinking_budget", "max_thinking_tokens"):
                    sampling.pop(k, None)
            if svc.live_lora is not None:
                sampling["_live_lora"] = self._resolve_lora(req)
            validation = sampling.pop("_response_validation")
            history = input_items(req["input"]) if req.get("store") else None
            sampling["_api"] = "openai"
            sampling["_responses"] = True
            svc.check_request(sampling)
            svc.check_after_load(sampling)
            if req.get("background"):
                initial = new_response(svc.response_model(sampling), req, status="queued")
                work = lambda cancel, rid: self._response_work(req, sampling, history, validation, owner, cancel, rid, False)
                svc.response_jobs.store = svc.responses
                out = svc.response_jobs.submit(owner, initial, history, work)
                if req.get("stream"):
                    return self._background_stream(owner, out["id"])
                return self._json(200, out)
            cancel = threading.Event()
            watch_client(self, cancel)
            events = self._response_work(req, sampling, history, validation, owner, cancel)
            try:
                if not req.get("stream"):
                    out = response_collect(events)
                    if out["status"] == "failed" and "partial_text" in (out.get("error") or {}):
                        # (the engine stopped it on an error - a status SDKs do not send again by themselves)
                        out["error"]["code"] = "engine_error"
                        return self._json(ENGINE_ERROR_STATUS, out)
                    return self._json(500 if out["status"] == "failed" else 200, out)
                first = next(events)
                self._sse()
                for item in itertools.chain([first], events):
                    if item is None:
                        self._keepalive()
                    else:
                        name, data = item
                        self._sse_data(data, name)
            except OSError:
                cancel.set()
                if not self.answer_started:
                    self._json(500, {"error": {"type": "server_error", "message": "could not prepare the response"}})
            finally:
                events.close()

        def _response_work(self, req, sampling, history, validation, owner, cancel, response_id=None, persist=True):
            sampling = dict(sampling)
            # Shared thinking defaults must be resolved by the same normalizer as request values.
            messages, tools, kw = openai_to_messages(sampling)
            if sampling.get("_mongrel_kv") is not None:
                kw["_mongrel_kv"] = sampling["_mongrel_kv"]
                kw["enable_thinking"] = False
                for k in ("reasoning_effort", "effort", "effort_name"):
                    kw.pop(k, None)
            max_new = int(sampling.get("max_completion_tokens") or sampling.get("max_tokens") or 0)
            events = None
            svc.embeddings.path = None
            try:
                if cancel.is_set():
                    raise ValueError("generation was cancelled before preparation")
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_new, cancel=cancel,
                                                     guard=svc._loop_guard_on(sampling))
                if kw.get("_prefill"):
                    sampling["_prefill"] = kw["_prefill"]
                if validation.grammar_schema() is not None and (not tools or sampling.get("tool_choice") == "none"):
                    sampling["_json_schema"] = validation.grammar_schema()
                sampling["_blocked"] = kw.get("_blocked")
                sampling["_think_resume"] = kw.get("_think_resume")
                sampling["_qwen4_system"] = kw.get("_qwen4_system")
                effective = {**svc.sampling_defaults, **sampling}
                config = {**req, **{k: effective[k] for k in ("temperature", "top_p") if k in effective}}
                run = svc.run(ids, thinking, tools, max_new, sampling, cancel)
                save = (lambda out: svc.responses.put(owner, out, history)) if req.get("store") and persist else None
                events = response_events(svc.response_model(sampling), config, run, len(ids), persist=save, response_id=response_id,
                                         validation=validation, cancel=cancel)
                yield from events
            finally:
                if events is not None:
                    events.close()
                svc.clear_embeddings()

        def _openai(self, req):
            mk_req = svc.validate_mongrelkv_request(req, endpoint="chat", owner_id=self._response_owner())
            if svc.live_lora is not None:
                req["_live_lora"] = self._resolve_lora(req)
            req["_api"] = "openai"
            if mk_req is not None:
                req = {**req, "_mongrel_kv": mk_req, "enable_thinking": False}
                for k in ("reasoning_effort", "effort", "effort_name", "thinking_budget", "max_thinking_tokens"):
                    req.pop(k, None)
            svc.check_request(req)                             # a bad sampling field or logit_bias: a 400, now
            messages, tools, kw = openai_to_messages(req, tool_links=getattr(svc.template, "tool_links", False))
            if mk_req is not None:
                kw["_mongrel_kv"] = mk_req
                kw["enable_thinking"] = False
                for k in ("reasoning_effort", "effort", "effort_name"):
                    kw.pop(k, None)
            max_new = int(req.get("max_completion_tokens") or req.get("max_tokens") or 0)   # 0/-1: the rest
            use_mcp = mcp_requested(req) and svc.mcp is not None      # the web app's opt-in (serve/mcp.py)
            own = {t.get("name") for t in tools or []}
            if use_mcp:
                if not self._own_page("MCP tools can be used"):   # tools run with the user's rights on this PC
                    return
                svc.mcp.wait(10)                                  # servers still starting (only right after start)
                extra = svc.mcp.template_tools(exclude=own)       # the request's own tools win a name clash
                use_mcp = bool(extra)
                tools = (tools or []) + extra or None
            self._chat(req, messages, tools, kw, max_new, {t["name"] for t in extra} if use_mcp else None)

        def _anthropic(self, req):
            mk_req = svc.validate_mongrelkv_request(req, endpoint="anthropic", owner_id=self._response_owner())
            if svc.live_lora is not None:
                req["_live_lora"] = self._resolve_lora(req)
            req["_api"] = "anthropic"
            if mk_req is not None:
                req = {**req, "_mongrel_kv": mk_req, "enable_thinking": False}
                for k in ("reasoning_effort", "effort", "effort_name", "thinking_budget", "max_thinking_tokens"):
                    req.pop(k, None)
            svc.check_request(req)
            messages, tools, kw = anthropic_to_messages(req)
            if mk_req is not None:
                kw["_mongrel_kv"] = mk_req
                kw["enable_thinking"] = False
                for k in ("reasoning_effort", "effort", "effort_name"):
                    kw.pop(k, None)
            max_new = int(req.get("max_tokens") or 0)
            self._chat(req, messages, tools, kw, max_new)

        @contextlib.contextmanager
        def _preparation_heartbeats(self, cancel):
            # Preparation and generation use the request thread's embeddings. Only the socket writer
            # runs separately during preparation, and it hands back the socket before generation.
            finished = threading.Event()

            def ping():
                every = queue_ping_seconds()
                while not finished.wait(every) and not cancel.is_set():
                    try:
                        if not self.answer_started:
                            self._sse()
                        self._keepalive()
                    except OSError:
                        cancel.set()
                        return

            writer = threading.Thread(target=ping, name="media-keepalive", daemon=True)
            writer.start()
            try:
                yield
            finally:
                finished.set()
                writer.join()

        def _keepalive(self):
            self.wfile.write(b": keep-alive\n\n")
            self.wfile.flush()

        def _chat(self, req, messages, tools, kw, max_req, mcp_names=None):
            anthropic = req["_api"] == "anthropic"
            stream = req.get("stream")
            svc.check_after_load(req)
            cancel = threading.Event()
            watch_client(self, cancel)
            svc.embeddings.path = None
            try:
                turn_mark("prepare_start")
                media_stream = (lambda: self._preparation_heartbeats(cancel)) if stream else None
                ids, thinking, max_new = svc.prepare(messages, tools, kw, max_req, cancel=cancel,
                                                     guard=svc._loop_guard_on(req), media_stream=media_stream)
                turn_mark("prepared")
                if cancel.is_set():
                    return
                if kw.get("_prefill"):
                    req = {**req, "_prefill": kw["_prefill"]}
                req = {**req, "_blocked": kw.get("_blocked"), "_think_resume": kw.get("_think_resume"),
                       "_qwen4_system": kw.get("_qwen4_system")}
                if tools and req.get("tool_choice") != "none":
                    req.pop("_json_schema", None)
                _debug_req(req["_api"], req, messages, tools, max_new, thinking, len(ids))
                if anthropic:
                    items = anthropic_events(svc, req, ids, thinking, tools, max_new, cancel)
                else:
                    run = run_with_mcp(svc, svc.mcp, messages, tools, kw, ids, thinking, max_new, max_req, req,
                                       cancel, mcp_names, media_stream) if mcp_names else None
                    items = openai_chunks(svc, req, ids, thinking, tools, max_new, cancel, run=run)
                # Signal a failed write before closing the generator, so it drains a cancelled engine call.
                with contextlib.closing(items):
                    try:
                        if not stream:
                            if anthropic:
                                return self._json(200, anthropic_collect(with_partial(items, anthropic_texts)))
                            return self._json(200, openai_collect(with_partial(items, openai_texts),
                                                                  logprobs=logprobs_asked(req) is not None))
                        if not self.answer_started:
                            self._sse()
                        for item in items:
                            if item is None:
                                self._keepalive()
                            elif anthropic:
                                name, data = item
                                self._sse_data(data, name)
                            else:
                                self._sse_data(item)
                        if not anthropic:
                            self.wfile.write(b"data: [DONE]\n\n")
                    except OSError:
                        cancel.set()
                        raise
            except MediaCancelled:
                if not cancel.is_set():
                    raise
            except (BadBody, EngineDied, ValueError, RuntimeError, OSError) as e:
                if cancel.is_set() or isinstance(e, ConnectionError):
                    return
                if not self.answer_started:
                    raise
                message = died_text(e) if isinstance(e, EngineDied) else str(e)
                if isinstance(e, (RuntimeError, OSError)) and not isinstance(e, EngineDied):
                    message = "could not prepare or generate the answer"
                try:
                    if anthropic:
                        self._sse_data({"type": "error", "error": {"type": "api_error", "message": message}}, "error")
                    else:
                        payload = error_body(e) if isinstance(e, ContextOverflow) else {
                            "error": {"type": "server_error", "message": message}}
                        self._sse_data(payload)
                        self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass
            finally:
                cancel.set()
                svc.clear_embeddings()

        def _sse_data(self, data, name=None):
            label = f"event: {name}\n".encode() if name else b""
            self.wfile.write(label + b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n")
            self.wfile.flush()

    return Handler


class Server(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR lets a second server bind a port that is already serving, and requests then land on
    # either one (a forgotten second start of run-<model>.bat).  Without it the second start fails loudly instead.
    allow_reuse_address = os.name != "nt"
    # socketserver listens with a backlog of 5: an agent or a load of clients opening 30-40 connections at once got
    # "connection reset by peer" on the first ones (Strata 0.1.41); the requests wait in the server's queue instead
    # (MAYA_HTTP_BACKLOG overrides it)
    request_queue_size = _backlog()

    def server_close(self):
        service = getattr(self, "response_service", None)
        try:
            if service is not None:
                service.response_jobs.close()
        finally:
            super().server_close()

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):   # a client that hangs up needs no stack trace
            super().handle_error(request, client_address)


SERVER_ENV = ("MAYA_ENGINE_STALL_S", "MAYA_REQUEST_QUIET_S", "MAYA_DRAIN_S", "MAYA_HTTP_BACKLOG",
              "MAYA_MAX_BODY_MIB", "MAYA_FAIR_SLICE_S",
              "MAYA_SERVER_LOG", "MAYA_GLM_THINK_RESERVE", "MAYA_LOOP_GUARD", "MAYA_QUEUE_PING_S",
              "MAYA_UPDATE_CHECK") + RESPONSE_ENV_KEYS


def apply_server_env(cfg: dict) -> None:
    """The config's "env" entries this server reads itself (`--env` puts every setting there; the rest go to the
    engine): in effect before it starts."""
    global ENGINE_STALL_S, REQUEST_QUIET_S, DRAIN_S
    for k in SERVER_ENV:
        v = (cfg.get("env") or {}).get(k)
        if v is not None:
            maya_names.export_env(os.environ, {k: v})      # (under both names: the server reads some by MAYA_ alone)
    ENGINE_STALL_S = _stall_seconds()
    REQUEST_QUIET_S = _quiet_seconds()
    DRAIN_S = _drain_seconds()
    Server.request_queue_size = _backlog()


def lan_addresses() -> list[str]:
    """This PC's IPv4 addresses on its networks (what another device types in), without loopback/link-local."""
    import socket
    first, ips = None, set()
    try:                                                # the address of the default route; sends nothing (UDP)
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("10.255.255.255", 1))
            first = s.getsockname()[0]
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    ok = lambda ip: ip and not ip.startswith(("127.", "169.254.", "0."))
    return ([first] if ok(first) else []) + sorted(ip for ip in ips if ok(ip) and ip != first)


def serve(svc: Service, host="127.0.0.1", port=DEFAULT_PORT) -> ThreadingHTTPServer:
    svc.start_telemetry()
    httpd = Server((host, port), make_handler(svc))
    httpd.response_service = svc
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    return httpd


def chat_template_path(tpath: Path) -> Path:
    template = tpath / "chat_template.jinja"
    return template if template.is_file() else ROOT / "serve/chat_template.jinja"


def gguf_frontend(path: Path):
    """Use the tokenizer and chat template embedded in the same GGUF the engine loads."""
    from gguf_reader import GGUFFile
    from strata_tokenizer import Tokenizer

    metadata = GGUFFile(path).metadata
    source = metadata.get("tokenizer.chat_template")
    if not isinstance(source, str) or not source.strip():
        raise ValueError(f"{path}: missing tokenizer.chat_template")
    tok = Tokenizer.from_metadata(metadata)
    return tok, ChatTemplate(source=source, tokenizer_pre=tok.pre)


def checked_config_effort(cfg: dict, template, maya: bool) -> dict:
    """The run config with its reasoning_effort checked by the model's family (its chat template), before the model
    loads (#807): a config without one gets the model's own level (the real engine); a number from 1 to 100 is a level
    of its own (#768).  A bad value stops the start at once (SystemExit), a number meant as tokens pointed to
    thinking_budget."""
    if "reasoning_effort" not in cfg and maya:          # (a config without one: the model's own level)
        cfg = dict(cfg, reasoning_effort="auto")
    if cfg.get("reasoning_effort"):
        try:
            cfg = dict(cfg, reasoning_effort=config_effort(cfg["reasoning_effort"]))
        except ValueError as e:
            raise SystemExit(f"[tintero] config reasoning_effort: {e}")
    return cfg


def _parse_sampling_block(block: dict | None, label: str = "sampling") -> dict:
    out = {}
    for key, value in (block or {}).items():
        if value is None:
            continue
        number = isinstance(value, (int, float)) and not isinstance(value, bool)
        if key == "temperature":
            if not number or value < 0:
                raise SystemExit(f"[tintero] config {label}.temperature={value!r}: expected a number >= 0 (0 = greedy)")
            out[key] = float(value)
        elif key == "top_p":
            if not number or not 0 < value <= 1:
                raise SystemExit(f"[tintero] config {label}.top_p={value!r}: expected 0 < top_p <= 1")
            out[key] = float(value)
        elif key == "min_p":
            if not number or not 0 <= value <= 1:
                raise SystemExit(f"[tintero] config {label}.min_p={value!r}: expected 0 <= min_p <= 1")
            out[key] = float(value)
        elif key == "top_k":
            if not number or value != int(value) or not 0 <= value <= TOP_K_MAX:
                raise SystemExit(f"[tintero] config {label}.top_k={value!r}: expected an integer 0..{TOP_K_MAX} (0 = no cut)")
            out[key] = int(value)
        elif key == "presence_penalty":
            if not number or value < 0:
                raise SystemExit(f"[tintero] config {label}.presence_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "frequency_penalty":
            if not number or value < 0:
                raise SystemExit(f"[tintero] config {label}.frequency_penalty={value!r}: expected a number >= 0")
            out[key] = float(value)
        elif key == "repetition_penalty":
            if not number or value <= 0:
                raise SystemExit(f"[tintero] config {label}.repetition_penalty={value!r}: expected a number > 0 (1 = off)")
            out[key] = float(value)
        elif key == "penalty_last_n":
            if not number or value != int(value) or value < -1:
                raise SystemExit(f"[tintero] config {label}.penalty_last_n={value!r}: expected an integer >= -1 (0 = no "
                                 "penalties, -1 = the whole context)")
            out[key] = int(value)
        elif key == "seed":
            if not number or value != int(value) or value <= 0:
                raise SystemExit(f"[tintero] config {label}.seed={value!r}: expected a positive integer")
            out[key] = int(value)
        elif key == "ablate":
            if not isinstance(value, bool):
                raise SystemExit(f"[tintero] config {label}.ablate={value!r}: expected true or false (the refusal "
                                 "ablation default for requests that leave it out, when the model has a direction)")
            out[key] = value
        else:
            print(f"[tintero] config {label}.{key}={value!r}: unknown key, ignored", flush=True)
    return out


def sampling_defaults_from_config(cfg: dict, env: dict | None = None) -> dict:
    """The run config's optional `sampling` block: defaults for the sampling fields a request leaves out, so
    a plain client gets configured sampling instead of greedy.  Supported: temperature, top_p, top_k, min_p,
    presence_penalty, repetition_penalty, frequency_penalty, penalty_last_n, seed.  The request's own fields
    always win - an explicit temperature=0 still means greedy, a field set to null falls back to the default.
    A bad value refuses to start the server (a typo'd config should not quietly change sampling); unknown keys
    are named at startup and ignored."""
    out = _parse_sampling_block(cfg.get("sampling"), "sampling")
    ablate = cfg.get("ablate")
    if isinstance(ablate, dict) and isinstance(ablate.get("default"), bool):
        out.setdefault("ablate", ablate["default"])
    if env is not None and detect_ablation_target(cfg) == "ik2" and parse_ik2_ablate_mode(env.get("IK2_ABLATE_MODE")) == "on":
        out.setdefault("ablate", True)
    return out


def tool_sampling_defaults_from_config(cfg: dict) -> dict:
    """Optional `tool_sampling` overrides merged on top of `sampling` when a request includes tools."""
    return _parse_sampling_block(cfg.get("tool_sampling"), "tool_sampling")


def request_stop(stop: threading.Event, why: str) -> None:
    """The server's stop, once: main() wraps up the request in progress and ends the engine."""
    if not stop.is_set():
        stop.set()
        print(f"[tintero] stopping ({why}): the engine ends", flush=True)


def wait_for_stop(stop: threading.Event, step: float = 0.5) -> None:
    """main()'s wait until the server stops. It polls the flag and never waits on the Event: the signal handlers
    (stop_signals) run on this same thread, between steps, and call stop.set() - while Event.wait holds the Event's
    lock, a SIGTERM / Ctrl+C landing in it made that stop.set() wait for the same lock forever (the server never
    ended; only SIGKILL did). time.sleep is interruptible on Windows too: Ctrl+C / Ctrl+Break act within a step."""
    while not stop.is_set():
        time.sleep(step)


def stop_signals(stop: threading.Event) -> None:
    """SIGTERM, SIGINT (Ctrl+C), SIGHUP (the terminal closed) and Windows' SIGBREAK (Ctrl+Break) stop the server
    (request_stop).  A later one is ignored while it stops - but a second Ctrl+C raises KeyboardInterrupt: at once.  A
    signal that is ignored (nohup) stays ignored."""
    import signal

    def on(signum, frame):
        if stop.is_set():
            if signum == signal.SIGINT:
                raise KeyboardInterrupt
            return
        request_stop(stop, signal.Signals(signum).name)
    for name in ("SIGTERM", "SIGINT", "SIGHUP", "SIGBREAK"):
        sig = getattr(signal, name, None)
        try:
            if sig is not None and signal.getsignal(sig) is not signal.SIG_IGN:
                signal.signal(sig, on)
        except (OSError, RuntimeError, ValueError):
            pass


def watch_parent(stop, stdin=None, getppid=None, poll: float = 1.0) -> None:
    """--parent-pipe: stdin is a pipe from the program that started the server (tintero.py), which writes nothing and
    holds it open while it runs.  Its end - however that program ended: a crash, SIGKILL, Task Manager - closes it,
    and the EOF stops the server (`stop(why)`) as Ctrl+C does.  On POSIX a new parent process does too (the parent
    ended and init or a subreaper took the server).  Both watch from threads of their own."""
    src = stdin if stdin is not None else getattr(sys.stdin, "buffer", None)

    def closed_polling():
        # Windows: the CRT keeps a descriptor's lock for a whole blocking read(), and the first `import numpy` (a
        # picture, in a request's thread) waits on stdin's: the server froze.  Polling the pipe holds no lock.
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        h = wintypes.HANDLE(msvcrt.get_osfhandle(src.fileno()))
        avail = wintypes.DWORD()
        while k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(avail), None):
            if avail.value:
                src.read1(avail.value)
            time.sleep(0.25)
        return ctypes.get_last_error() == 109      # ERROR_BROKEN_PIPE: the parent's end is closed

    def eof():
        try:
            if not (os.name == "nt" and stdin is None and closed_polling()):
                while src.read(1 << 12):
                    pass
        except (OSError, ValueError, AttributeError):
            pass
        stop("the program that started it ended")
    if src is not None:
        threading.Thread(target=eof, name="parent-pipe", daemon=True).start()
    if os.name == "nt" and getppid is None:
        return
    getppid = getppid or os.getppid
    first = getppid()

    def orphan():
        while getppid() == first:
            time.sleep(poll)
        stop("its parent process ended")
    threading.Thread(target=orphan, name="parent-pid", daemon=True).start()


class ServerLogTee:
    """stdout as it was, and the same text appended to the run's log (where the engine already writes its own lines).
    This server only printed to the terminal, so a run whose window was closed - or that was started by a script - left
    no record of what it did: a request that waited minutes for its turn, an engine restarted mid-session, a queue that
    stopped moving.  That record is what a report of a stuck server needs."""

    def __init__(self, stream, handle):
        self.stream, self.handle = stream, handle
        self.lock = threading.Lock()

    def write(self, text):
        with self.lock:
            try:
                self.handle.write(text)
            except (OSError, ValueError):                # the log went away: the terminal still gets the line
                pass
        return self.stream.write(text)

    def flush(self):
        try:
            self.stream.flush()
        except (OSError, ValueError):
            pass
        with self.lock:
            try:
                self.handle.flush()
            except (OSError, ValueError):
                pass

    def __getattr__(self, name):
        return getattr(self.stream, name)


class StampedStdout:
    """stdout with a local `HH:MM:SS ` before each of this server's own lines (`[tintero] ...`, #783); the engine's lines and
    any other text pass through as they are.  A line is stamped when it starts, whatever pieces print() writes it in."""

    def __init__(self, stream):
        self.stream, self.at_start, self.lock = stream, True, threading.Lock()

    def write(self, text):
        with self.lock:
            out = []
            for seg in text.splitlines(keepends=True):
                if self.at_start and seg.startswith("[tintero]"):
                    out.append(time.strftime("%H:%M:%S "))
                out.append(seg)
                self.at_start = seg.endswith(chr(10)) or seg.endswith(chr(13))
            if out:
                self.stream.write("".join(out))
        return len(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def tee_server_log(path: str) -> None:
    """This server's own lines (`[tintero] ...`) go to `path` as well as this terminal (MAYA_SERVER_LOG=0: terminal
    only).  The engine's stderr is already appended there, so the file tells both sides of a request."""
    path = os.path.abspath(path)
    if not path or isinstance(sys.stdout, ServerLogTee):
        return
    try:
        handle = open(path, "a", encoding="utf-8", buffering=1)
    except OSError as e:
        print(f"[tintero] this server's lines cannot also go to {path} ({e}): they stay on this terminal", flush=True)
        return
    print(f"[tintero] this server's lines go to {path} too", flush=True)
    sys.stdout = ServerLogTee(sys.stdout, handle)


def wrap_up(svc, engine):
    """The server is stopping with a request in progress: an engine that offers WRAP (READY ... wrap) closes its
    thinking and answers, for up to MAYA_ENGINE_WRAP_S seconds (40), so the client still gets an answer and the turn
    ends; past that it is cut. An engine without WRAP gets nothing here: close() stops the request at once.
    Requests still queued are refused (svc.stopping)."""
    wrap_s = float(os.environ.get("MAYA_ENGINE_WRAP_S", "40") or 0)
    if not (wrap_s > 0 and getattr(engine, "can_wrap", False) and svc.status.get("busy")):
        return
    print(f"[tintero] stopping: the request in progress closes its thinking and answers (up to {wrap_s:.0f} s)",
          flush=True)
    engine.wrap()
    if svc.fifo.acquire(timeout=wrap_s):
        svc.fifo.release()
        print("[tintero] stopping: the request in progress finished", flush=True)
    else:
        print(f"[tintero] stopping: the answer was not done after {wrap_s:.0f} s - cut there", flush=True)
        engine.stop()
        # the cut request ends at its next step (DONE, or an error if the engine died): only then QUIT, so its
        # last lines are read by the request and not by close()
        with svc.fifo:
            pass


QWEN4_PROJECTOR_DIMS = (
    ("clip.vision.block_count", 27),
    ("clip.vision.embedding_length", 1152),
    ("clip.vision.feed_forward_length", 4304),
    ("clip.vision.attention.head_count", 16),
    ("clip.vision.patch_size", 16),
    ("clip.vision.spatial_merge_size", 2),
)
QWEN4_35B_NAME = re.compile(r"qwen\s*4[\s._-]*35b[\s._-]*a3b", re.IGNORECASE)
OTHER_PROJECTOR_MODEL = re.compile(
    r"qwen\s*(?:2(?:\.5)?|3(?:\.5)?|3[\s._-]*vl)|inkling|glm|gemma|llama[\s._-]*[234]|minimax|mistral|internvl|pixtral",
    re.IGNORECASE,
)
QWEN4_FAMILY = re.compile(r"qwen\s*4", re.IGNORECASE)
PARAM_SIZE = re.compile(r"(?<![a-z0-9])(\d+(?:\.\d+)?)b(?![a-z0-9])", re.IGNORECASE)


def validate_qwen4_projector(md: dict) -> tuple[str | None, str | None]:
    """Validate Qwen4-35B-A3B mmproj metadata. Returns (error, warning)."""
    if md.get("clip.projector_type") != "qwen3vl_merger":
        return (f"Qwen4 vision requires clip.projector_type='qwen3vl_merger' "
                f"(got {md.get('clip.projector_type')!r})"), None
    if md.get("clip.vision.projection_dim") != 2048:
        return (f"Qwen4 vision requires clip.vision.projection_dim=2048 "
                f"(got {md.get('clip.vision.projection_dim')!r})"), None
    deepstack = md.get("clip.vision.is_deepstack_layers") or []
    if any(deepstack):
        return "Qwen4 vision requires the Qwen4-35B-A3B projector without DeepStack", None
    if deepstack and len(deepstack) != 27:
        return f"Qwen4 vision requires 27 vision blocks (got {len(deepstack)} is_deepstack_layers entries)", None
    for key, expected in QWEN4_PROJECTOR_DIMS:
        value = md.get(key)
        if value is not None and value != expected:
            return f"Qwen4 vision requires {key}={expected} (got {value!r})", None
    names = [v.strip() for k in ("general.name", "general.basename", "general.base_model.0.name")
             if isinstance((v := md.get(k)), str) and v.strip()]
    for name in names:
        if OTHER_PROJECTOR_MODEL.search(name):
            return f"Qwen4 vision projector metadata identifies {name!r}, not Qwen4-35B-A3B", None
        if QWEN4_FAMILY.search(name):
            sizes = {m.lower() for m in PARAM_SIZE.findall(name)}
            if sizes and "35" not in sizes:
                return f"Qwen4 vision projector metadata identifies {name!r}, not Qwen4-35B-A3B", None
    if any(QWEN4_35B_NAME.search(name) for name in names):
        return None, None
    label = md.get("general.name")
    return None, (f"Qwen4 vision projector general.name is {label!r} (expected Qwen4-35B-A3B); "
                  "vision dimensions match, verify it came from Qwen4-35B-A3B")


def vision_ready_check(vision, template) -> str | None:
    """Why a started encoder cannot serve this model, or None."""
    if getattr(template, "nemochonk", False) and vision.ready_line.split() != ["READY", "3072"]:
        return "the NemoChonk vision encoder must report READY 3072"
    if getattr(template, "qwen4", False) and vision.ready_line.split() != ["READY", "2048"]:
        return "the Qwen4 vision encoder must report READY 2048"
    return None


def engine_load_checks(vision, template, lora_directory) -> list:
    """What a started engine must offer for this config, each a (engine) -> None or why not: at the start, or - with
    start_unloaded - after each load (a failed one is that request's 503 and /health's load_error)."""
    checks = []
    if vision is not None:
        checks.append(lambda engine: vision_ready_check(vision, template))
    if vision is not None and getattr(template, "nemochonk", False):
        checks.append(lambda engine: None if engine.info.get("image_input") == "sve1" else
                      "NemoChonk image input requires an image-capable CUDA or HIP engine without MTP")
    if vision is not None and getattr(template, "qwen4", False):
        checks.append(lambda engine: None if engine.info.get("image_input") == "sve1" else
                      "Qwen4 image input requires an image-capable native CUDA engine without MTP")
    if lora_directory:
        checks.append(lambda engine: None if engine.info.get("live_lora") == 1 else
                      "lora_directory requires a native engine with live LoRA support")
    return checks


def unloaded_engine_facts(engine, info_path: Path | None, cfg: dict) -> None:
    """An engine not started yet (start_unloaded) still answers /health, /metrics and the requests' size checks: its
    READY / INFO from the last load of this config (write_engine_info), when that still matches; else the context from
    --max-context in the config's args, else the GGUF's trained context.  Fields nothing says stay empty."""
    supervisor = getattr(engine, "_supervisor", None)
    if supervisor and (shape := supervisor.deferred(engine.spawn)):
        engine.max_context, engine.multi = shape
        engine.info.update(engine_kind="ik2", cache_slots=engine.multi or 1)
        return
    saved = read_engine_info(info_path, engine_info_key(engine))
    if saved:
        engine.info = {**saved["info"], **{k: v for k, v in (engine.info or {}).items() if v is not None}}
        engine.multi = int(saved.get("multi") or 0)
        if int(saved.get("max_context") or 0) > 0:
            engine.max_context = int(saved["max_context"])
            return
    if engine.max_context > 0:                          # (the mock engine knows its own)
        return
    args = [str(x) for x in cfg.get("args") or []]
    if "--max-context" in args[:-1] and args[args.index("--max-context") + 1].isdigit():
        engine.max_context = int(args[args.index("--max-context") + 1])
        return
    if "--model" in args[:-1]:
        ctx = trained_context(Path(cfg.get("cwd") or ".") / args[args.index("--model") + 1])
        if ctx:
            engine.max_context = int(ctx)
            return
    engine.max_context = CONTEXT_FALLBACK_MAX
    print(f"[tintero] the model's context is unknown until it loads: {CONTEXT_FALLBACK_MAX} tokens meanwhile "
          "(--max-context in the config's args sets it)", flush=True)


def memory_launch_options(mode, cfg, env, api_key):
    """Only operator settings and the authenticated child binding can opt in."""
    if mode == "off":
        return {}
    worker = WorkerEnvironment.bound(env, None)
    scope = worker.scope if worker is not None else None
    inputs = {k: cfg[k] for k in ("backend", "model_name", "vision", "sampling",
                                  "tool_sampling", "ablate", "memory_policy") if k in cfg}
    inputs["env"] = {SCOPE: scope}
    authenticated = worker is not None and worker.accepts(single_key(api_key))
    if mode == "shadow":
        from serve.memory.observation import Observer
        return {"memory": Observer(inputs, authenticated=authenticated, worker_scope=scope)}
    if mode != "apply" or not authenticated or env.get("IK2_BATCH_PREFIX") not in (None, "", "off"):
        raise ValueError("apply requires one authenticated worker without a manual batch grant")
    from serve.memory.launch import Controller
    return {"supervisor": Controller(inputs, authenticated=True, worker_scope=scope)}


def main(argv=None) -> int:
    maya_names.alias_env(os.environ)
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="Diagnostics: run `tintero.py doctor --help` to generate a reproducible anonymized performance report.",
    )
    ap.add_argument("--engine", choices=["mock", "tintero", "maya", "strata"], default="mock")   # (maya, strata: older names, kept for older scripts)
    ap.add_argument("--config", help="engine config JSON (exe, args, cwd, tokenizer, model_name)")
    ap.add_argument("--model", help="override the GGUF in a preset with an embedded tokenizer")
    ap.add_argument("--host", default=None,
                    help="the address to listen on: 127.0.0.1 = this PC only (the default), 0.0.0.0 = also other devices "
                         "on your network (set an API key); also \"host\" in the config")
    ap.add_argument("--script", action="append",
                    help="the mock engine's answer (default: a short greeting); given more than once, requests get "
                         "them in turn and the last one repeats")
    ap.add_argument("--port", type=int, help=f'listen port (overrides "port" in the config, default {DEFAULT_PORT})')
    ap.add_argument("--gpu", help="the GPU to run on, as nvidia-smi numbers them, or several for a layer split "
                                  "(\"0,2\"; also \"gpu\" in the config)")
    ap.add_argument("--tokenizer", help="tokenizer directory for a native preset with a separate tokenizer")
    ap.add_argument("--idle-unload", type=float, default=None, metavar="SECONDS",
                    help='unload the model after this many seconds without requests, so other programs can use the GPU '
                         'memory and the RAM; the next request loads it again (also "idle_unload_s" in the config; '
                         '0: never)')
    ap.add_argument("--experimental-memory", choices=("off", "shadow", "apply"), default="off",
                    help="log the worker forecast (shadow) or try an eligible Mini plan at startup (apply)")
    ap.add_argument("--start-unloaded", action="store_true", default=None,
                    help="start listening with the model not loaded: the first request that needs it loads it, as "
                         "after an idle unload; health, metrics and the web app never load it (also "
                         "\"start_unloaded\": true in the config; pair it with --idle-unload)")
    ap.add_argument("--fit-max-tokens", action="store_true",
                    help="clamp max_tokens to the remaining context instead of rejecting the request "
                         "(default: reject with 400, like llama.cpp; also \"fit_max_tokens\": true in the config)")
    ap.add_argument("--api-key",
                    help="require API keys for generation and protected routes. Send Authorization: Bearer KEY "
                         "or x-api-key. Separate keys with commas. Also TINTERO_API_KEY.")
    ap.add_argument("--mcp-config", help="a JSON file with MCP servers in Claude Desktop's format ({\"mcpServers\": "
                                         "{...}}); clients can opt in with tintero_mcp (also \"mcp_servers\" in "
                                         "the config)")
    ap.add_argument("--parent-pipe", action="store_true",
                    help="stdin is a pipe from the program that started this server (tintero.py), open while it runs: "
                         "when it closes - that program ended, however it ended - the server stops as on Ctrl+C "
                         "(on Linux also when its parent process ends)")
    mongrelkv_api.add_cli_arguments(ap)
    a = ap.parse_args(argv)
    try:
        mk_policy = mongrelkv_api.policy_from_args(a)
    except mongrelkv_api.MongrelKVRequestError as exc:
        ap.error(str(exc))
    if a.engine in ("maya", "strata"):
        a.engine = "tintero"
    cfg = maya_names.env_in(json.loads(Path(a.config).read_text(encoding="utf-8-sig"))) if a.config else {}   # (a BOM: Notepad)
    if a.experimental_memory == "apply" and DOMAIN not in os.environ and DOMAIN not in (cfg.get("env") or {}):
        ap.error("experimental apply requires TINTERO_WORKER_DOMAIN and one API key in the server config")
    if DOMAIN in os.environ or DOMAIN in (cfg.get("env") or {}):
        if a.engine != "tintero" or a.api_key is not None or not single_key(cfg.get("api_key")):
            ap.error("TINTERO_WORKER_DOMAIN requires the native server and one api_key in the server config")
    if a.api_key is None:
        a.api_key = os.environ.get("MAYA_API_KEY", "")
    decisions = None
    if cfg.get("decision") is not None or cfg.get("decisions") is not None:
        try:
            decisions = configured_decisions(cfg)
        except ValueError as exc:
            ap.error(str(exc))
    decision_engines: list = []
    decision_managers: list = []
    if a.port is None:
        a.port = cfg.get("port", DEFAULT_PORT)
    start_unloaded = bool(a.start_unloaded) or cfg.get("start_unloaded") is True
    idle_unload_s = max(0.0, a.idle_unload if a.idle_unload is not None else float(cfg.get("idle_unload_s") or 0))
    if a.engine == "tintero" and cfg.get("backend") == "llama.cpp":
        ap.error("the llama.cpp backend was removed. Use docs/qwen4/native-q4-k-m.json for native Qwen4.")
    embedded = a.engine == "tintero" and cfg.get("tokenizer_from_model") is True
    if a.model is not None and not embedded:
        ap.error("--model needs a preset that loads the tokenizer from the model")
    if embedded:
        args = cfg.get("args") or []
        if "--model" not in args or args.index("--model") + 1 >= len(args):
            ap.error("tokenizer_from_model requires --model in the engine args")
        model_index = args.index("--model") + 1
        if a.model is not None:
            args[model_index] = a.model
        model_path = Path(cfg.get("cwd") or ".") / args[model_index]
    apply_server_env(cfg)
    lora_directory = None
    if "lora_directory" in cfg:
        try:
            lora_directory = Path(cfg["lora_directory"]).resolve(strict=True)
            if not lora_directory.is_dir():
                raise ValueError()
        except (TypeError, ValueError, OSError, RuntimeError):
            ap.error("lora_directory must name an existing directory")
        if a.engine != "tintero" or not model_management_setting(cfg):
            ap.error("lora_directory requires the native engine and model_management")
        cache_mib = cfg.get("lora_cache_mib", 256)
        if type(cache_mib) is not int or not 0 <= cache_mib <= 16384:
            ap.error("lora_cache_mib must be an integer from 0 to 16384")
    if a.engine == "tintero" and not cfg:
        ap.error("--engine tintero needs --config")
    if not isinstance(sys.stdout, StampedStdout):       # (#783: a time before each [tintero] line, in the log too)
        sys.stdout = StampedStdout(sys.stdout)
    # the server's own lines go to the run's log as well (the engine writes its stderr there): a run whose terminal
    # was closed leaves the record a stuck queue needs (MAYA_SERVER_LOG=0 keeps them on the terminal only)
    _srv_log = os.environ.get("MAYA_SERVER_LOG")
    if _srv_log is None:
        _srv_log = str(cfg.get("log") or "")
    if _srv_log.strip().lower() not in ("", "0", "off", "no", "false", "none"):
        tee_server_log(_srv_log)
    if a.gpu is not None:
        cfg["gpu"] = int(a.gpu) if a.gpu.strip().isdigit() else a.gpu
    a.host = a.host or cfg.get("host") or "127.0.0.1"   # the run scripts pass no --host, the config can
    try:                                                # before the minutes of loading: is the port free?
        Server((a.host, a.port), BaseHTTPRequestHandler).server_close()
    except OSError:
        ap.error(f"port {a.port} is already in use - is Tintero (or another server) already running? "
                 f"Close it, or start this one with a different --port")
    if cfg.get("tokenizer"):
        a.tokenizer = cfg["tokenizer"]
    for k_ in ("MAYA_PROMPT_MEMO", "MAYA_TURN_TRACE"):   # (the server's own keys, from the run's config; env_in renamed them)
        if isinstance(cfg.get("env"), dict) and k_ in cfg["env"]:
            os.environ[k_] = str(cfg["env"][k_])
    globals()["TURN_TRACE"] = os.environ.get("MAYA_TURN_TRACE", "") not in ("", "0")
    if embedded:
        try:
            tok, template = gguf_frontend(model_path)
        except (OSError, ValueError, KeyError, struct.error) as exc:
            ap.error(str(exc))
    else:
        tok = ByteTokenizer()
        tpath = Path(a.tokenizer) if a.tokenizer else None
        if a.engine == "tintero" and (tpath is None or not (tpath / "vocab.json").is_file()):
            ap.error("the model's tokenizer is missing; export it and set tokenizer in the config")
        if tpath is not None and (tpath / "vocab.json").is_file():
            import strata_tokenizer as ST
            tok = ST.Tokenizer.from_dir(tpath)
        template = ChatTemplate(chat_template_path(tpath) if tpath is not None else ROOT / "serve/chat_template.jinja",
                                tokenizer_pre=getattr(tok, "pre", None))
    cfg = checked_config_effort(cfg, template, a.engine == "tintero")
    api_key = a.api_key or cfg.get("api_key", "")
    hub = hub_from_config(cfg, a.mcp_config)
    if a.engine == "tintero":
        vision = None
        try:
            env = worker_env(cfg, api_key, tok, template)
            launch_options = memory_launch_options(a.experimental_memory, cfg, env, api_key)
        except ValueError as exc:
            ap.error(str(exc))
        if lora_directory:
            env["TINTERO_QWEN4_LIVE_LORA"] = "1"
            env["TINTERO_QWEN4_LORA_CACHE_MIB"] = str(cache_mib)
            env["IK2_LIVE_LORA"] = "1"
            env["IK2_LORA_CACHE_MIB"] = str(cache_mib)
        sampling_defaults = sampling_defaults_from_config(cfg, env)
        tool_sampling_defaults = tool_sampling_defaults_from_config(cfg)
        arch_sampling, arch_tool_sampling = gguf_sampling_defaults(model_path) if embedded else ({}, {})
        if "sampling" not in cfg:                       # (a config without them: the model's own, not none)
            base_sampling = arch_sampling or {"temperature": 1.0, "top_p": 1.0}
            sampling_defaults = {**base_sampling, **sampling_defaults}
        if "tool_sampling" not in cfg and arch_tool_sampling:
            tool_sampling_defaults = {**arch_tool_sampling, **tool_sampling_defaults}
        if sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in sampling_defaults.items())
            print(f"[tintero] sampling defaults from the {'config' if 'sampling' in cfg else 'model'}: {pretty}",
                  flush=True)
        if tool_sampling_defaults:
            pretty = ", ".join(f"{k}={v}" for k, v in tool_sampling_defaults.items())
            print(f"[tintero] tool-call sampling overrides: {pretty}", flush=True)
        vcfg = cfg.get("vision") or None
        vlog = (open(cfg["log"], "a", encoding="utf-8") if cfg.get("log") else None) if vcfg else None
        venv = copy.copy(env)  # retain the launch binding when narrowing vision to one GPU
        if vcfg and vcfg.get("gpu") and gpu_list(cfg) and cfg.get("backend") not in ("hip", "metal"):
            venv["CUDA_VISIBLE_DEVICES"] = str(gpu_list(cfg)[0])   # the encoder on the first GPU only
        if vcfg and template.nemochonk:
            from gguf_reader import GGUFFile
            from serve.nemochonk import validate_projector
            if not embedded:
                ap.error("NemoChonk vision requires tokenizer_from_model")
            try:
                validate_projector(GGUFFile(Path(vcfg["mmproj"])))
            except (OSError, ValueError, KeyError, struct.error) as exc:
                ap.error(f"NemoChonk vision projector: {exc}")
            vcfg = {**vcfg, "model": str(model_path.resolve())}
        if vcfg and template.qwen4:
            from gguf_reader import GGUFFile
            if not embedded:
                ap.error("Qwen4 vision requires tokenizer_from_model")
            try:
                md = GGUFFile(Path(vcfg["mmproj"])).metadata
            except (OSError, ValueError, KeyError, struct.error) as exc:
                ap.error(f"Qwen4 vision projector: {exc}")
            err, warn = validate_qwen4_projector(md)
            if err:
                ap.error(err)
            if warn:
                print(f"[tintero] warning: {warn}", flush=True)
            vcfg = {**vcfg, "model": str(model_path.resolve())}
            encoder = vcfg.get("encoder") or "tintero-vision"
            if encoder not in ("internal", "tintero-vision"):
                ap.error("vision.encoder must be 'internal' or 'tintero-vision'")
            if encoder == "internal" and cfg.get("backend") not in (None, "cuda"):
                ap.error("the internal vision encoder is available on the CUDA backend")
            vcfg = {**vcfg, "encoder": encoder}
            cfg = {**cfg, "vision": vcfg}
        if vcfg and vcfg.get("encoder") != "internal":
            print("loading the vision encoder ...", flush=True)
            text_args = cfg["args"]
            text_model = (Path(cfg.get("cwd") or ".") / text_args[text_args.index("--model") + 1]
                          if "--model" in text_args else None)
            try:
                vision = Vision(vcfg, log=vlog, env=venv, engine_model=text_model, start=not start_unloaded)
            except ValueError as exc:
                ap.error(str(exc))
            if not start_unloaded and (why := vision_ready_check(vision, template)):
                vision.close()
                ap.error(why)
        if not start_unloaded:
            print("loading the model (the first start takes a minute or two) ...", flush=True)
        if len(gpu_list(cfg)) > 1:
            print(f"[tintero] visible GPUs {gpu_list(cfg)}", flush=True)
        t0 = time.time()
        exe = cfg["exe"]
        if os.name == "nt":
            path = Path(cfg.get("cwd") or ".") / exe
            if not path.suffix and path.with_suffix(".exe").is_file():
                path = path.with_suffix(".exe")
            if path.is_file():
                exe = str(path.resolve())
        launch_args = engine_args(cfg)
        if mk_policy.enabled:
            try:
                if embedded:
                    mongrelkv_api.apply_model_dir_base_fingerprint(model_path.parent, mk_policy)
                elif "--model" in launch_args and launch_args.index("--model") + 1 < len(launch_args):
                    mpath = Path(cfg.get("cwd") or ".") / launch_args[launch_args.index("--model") + 1]
                    mongrelkv_api.apply_model_dir_base_fingerprint(mpath.parent, mk_policy)
            except mongrelkv_api.MongrelKVRequestError as exc:
                ap.error(f"MongrelKV model-dir base_fingerprint: {exc}")
            mk_args = mk_policy.to_engine_args()
            if "glimmer" in Path(exe).name.lower():
                insert_at = 1 if (launch_args and launch_args[0] == "--serve") else 0
                launch_args = launch_args[:insert_at] + mk_args + launch_args[insert_at:]
            else:
                launch_args = launch_args + mk_args
        engine = StrataEngine(exe, launch_args, cwd=cfg.get("cwd"), log=cfg.get("log"), env=env,
                              start=not start_unloaded, **launch_options)
        if vcfg and vcfg.get("encoder") == "internal":
            print("loading the internal vision encoder ...", flush=True)
            text_args = cfg["args"]
            text_model = (Path(cfg.get("cwd") or ".") / text_args[text_args.index("--model") + 1]
                          if "--model" in text_args else None)
            try:
                vision = Vision({**vcfg, "exe": exe, "model": str(model_path.resolve())},
                                log=vlog, env=venv, engine_model=text_model, start=False)
            except ValueError as exc:
                ap.error(str(exc))
            if not start_unloaded:
                vision.bind_engine(engine)
        load_checks = engine_load_checks(vision, template, lora_directory)
        if not start_unloaded:
            why = next((w for w in (check(engine) for check in load_checks) if w), None)
            if why:
                engine.close()
                if vision:
                    vision.close()
                ap.error(why)
            engine.load_s = round(time.time() - t0, 1)
    else:
        mock = LoadableMockEngine if start_unloaded or idle_unload_s else MockEngine
        engine, vision, sampling_defaults, tool_sampling_defaults = mock(tok, a.script or [
            "Thinking about it.</think>\n\nHello from the mock engine."],
            tok_s=float(os.environ.get("MAYA_MOCK_TOK_S") or 0) or None,
            **({"start": not start_unloaded} if mock is LoadableMockEngine else {})), None, {}, {}
        load_checks = []
    svc = Service(engine, tok, template,
                  model_name=cfg.get("model_name", "inkling-2-mini" if a.engine == "tintero" else "mock"), vision=vision,
                  sampling_defaults=sampling_defaults,
                  fit_max_tokens=a.fit_max_tokens or cfg.get("fit_max_tokens") is True,
                  tool_sampling_defaults=tool_sampling_defaults,
                  mongrel_kv_policy=mk_policy)
    if start_unloaded:
        svc.start_unloaded = svc.unloaded = True
        svc.load_checks = load_checks
        svc.engine_info_path = engine_info_path(a.config) if a.engine == "tintero" else None
        unloaded_engine_facts(engine, svc.engine_info_path, cfg if a.engine == "tintero" else {})
    if getattr(engine, "multi", 0) > 1:                 # n conversations at once: n places in the FIFO
        svc.fifo.set_capacity(engine.multi)
        print(f"[tintero] {engine.multi} conversations at once (--parallel)", flush=True)
    if cfg.get("reasoning_effort"):
        svc.default_effort = cfg["reasoning_effort"]    # (checked before the load: checked_config_effort)
        # (#363: a 1..100 budget is a level of its own - it was shown as "none")
        level = (effort_name if getattr(svc.template, "inkling", False) else effort_level)(
            svc.default_effort) or \
            (f"{svc.default_effort} of 100" if type(svc.default_effort) is int
                                                     else "none")
        print(f"[tintero] thinking level when a request names none: {level}"
              f"{'' if level in (svc.default_effort, f'{svc.default_effort} of 100') else f' (the config says {svc.default_effort})'}",
              flush=True)
    if svc.native_inkling_guard:
        svc.think_budget = int(cfg.get("thinking_budget") or 0)
    elif svc.think_end_id is not None:
        svc.think_budget = int(cfg.get("thinking_budget", 32768) or 0)
    svc.idle_unload_s = idle_unload_s
    if start_unloaded:
        print("[tintero] model not loaded at start (start_unloaded); the first request loads it", flush=True)
        if not idle_unload_s:
            print("[tintero] note: start_unloaded without idle_unload_s - once loaded, the model stays loaded "
                  "(set \"idle_unload_s\" or --idle-unload to give the GPU back when idle)", flush=True)
    if svc.think_budget:
        print(f"[tintero] thinking budget: {svc.think_budget} tokens (then the answer)", flush=True)
    svc.model_management = model_management_setting(cfg)   # ("model_management": true: llama.cpp's load/unload/sse)
    if svc.model_management:
        print("[tintero] model management: on (/models/load, /models/unload, /models/sse)", flush=True)
    if lora_directory:
        svc.live_lora = LiveLora(svc, lora_directory)
    svc.loop_guard = loop_guard_setting(cfg)            # (MAYA_LOOP_GUARD=0 or "loop_guard": false: off)
    if not svc.loop_guard:
        print("[tintero] loop guard: off (a request's \"loop_guard\": true turns it on for that request)", flush=True)
    svc.api_key = api_key
    try:
        svc.cors_origins = parse_cors_origins(cfg.get("cors_origins"))
    except ValueError as e:
        raise SystemExit(f"config: {e}")
    if svc.cors_origins:
        print("[tintero] browser pages allowed to call /v1/* (CORS): " + ", ".join(svc.cors_origins), flush=True)
    svc.gpu_index = (gpu_list(cfg) or [0])[0]           # the Monitor reads the card the engine runs on
    svc.gpu_indices = gpu_list(cfg)                     # ... or every card of a layer split
    svc.backend = cfg.get("backend")                    # the Monitor's GPU reader: sysfs on AMD/HIP, NVML otherwise
    if cfg.get("backend") == "hip":                      # (Windows: the Monitor finds the engine's cards with its hipInfo)
        from serve import telemetry
        telemetry.HIP_BIN_DIRS = [d for d in cfg.get("lib_dirs") or [] if Path(d).is_dir()]
    if a.config:
        svc.config_path = str(Path(a.config).resolve())
    svc.runtime_config = {
        "backend": cfg.get("backend") or ("mock" if a.engine == "mock" else None),
        "preset_name": Path(a.config).name if a.config else None,
        "reasoning_effort": svc.default_effort,
        "thinking_budget": getattr(svc, "think_budget", 0),
        "fit_max_tokens": bool(svc.fit_max_tokens),
        "loop_guard": bool(svc.loop_guard),
        "start_unloaded": bool(svc.start_unloaded),
        "idle_unload_s": svc.idle_unload_s,
        "env": safe_runtime_env(env if a.engine == "tintero" else os.environ),
    }
    args = cfg.get("args") or []
    if a.engine == "tintero" and "--model" in args[:-1]:
        gguf = Path(cfg.get("cwd") or ".") / args[args.index("--model") + 1]
        svc.weights = model_weights(gguf)
        threading.Thread(target=lambda: setattr(svc, "trained_context", trained_context(gguf)), daemon=True).start()
    if decisions is not None:
        try:
            stack = start_decision_stacks(cfg, decisions)
        except Exception as exc:  # noqa: BLE001 - a bad decision setup stops the server before it listens
            if hasattr(engine, "close"):
                try:
                    engine.close()
                except Exception:
                    pass
            if vision:
                try:
                    vision.close()
                except Exception:
                    pass
            ap.error(f"decision engine: {exc}")
        if stack is not None:
            decision_engines, decision_managers = wire_decision_stack(svc, cfg, decisions, stack)
            systemone_model_limits = stack[3]
            for decision_entry in decisions:
                model_id = decision_entry["model"]
                print(f"[tintero] System One decision model {model_id} ready "
                      f"(adapter {decision_entry['adapter']}, max_request_bytes "
                      f"{systemone_model_limits[model_id]})", flush=True)
    if hub is not None:
        import atexit
        svc.mcp = hub
        print(f"[tintero] starting {len(hub.servers)} MCP server{'s' * (len(hub.servers) != 1)} for requests that opt in: "
              f"{', '.join(hub.servers)}", flush=True)
        hub.start()
        atexit.register(hub.close)                      # the servers Strata started end with it
    httpd = serve(svc, host=a.host, port=a.port)
    svc.start_idle_unload()
    here = "127.0.0.1" if a.host in ("0.0.0.0", "", "::") else a.host
    a.port = httpd.server_port
    print(f"ready: http://{here}:{a.port}/v1  (OpenAI: /v1/chat/completions, /v1/responses, Anthropic: /v1/messages, "
          f"context {engine.max_context} tokens{', images on' if vision else ''}"
          f"{', API key required' if svc.api_key else ''}"
          f"{', model loads on first request' if start_unloaded else ''})", flush=True)
    if a.host not in ("127.0.0.1", "localhost", "::1"):
        # reachable from other devices - say at which address, and what can still block it
        ips = lan_addresses()
        for ip in ips:
            print(f"       from other devices: http://{ip}:{a.port}/v1", flush=True)
        if not ips:
            print("       from other devices: http://<this PC's IP address>:" + str(a.port) + "/v1", flush=True)
        if not svc.api_key:
            print("       WARNING: no API key - anyone on your network can use this model. Add \"api_key\": \"...\" "
                  "to the config (clients send it as their API key)", flush=True)
        if os.name == "nt":
            print("       nothing arrives? Windows Firewall blocks it until allowed: accept its prompt for Python, or run "
                  "in an admin PowerShell:\n         New-NetFirewallRule -DisplayName \"Tintero " + str(a.port) + "\" "
                  "-Direction Inbound -Protocol TCP -LocalPort " + str(a.port) + " -Action Allow -Profile Private\n"
                  "       (and set this network to Private in Windows' network settings)", flush=True)
    # SIGTERM (llama-swap's cmdStop, systemd), SIGHUP (the terminal closed), Ctrl+C, Windows' Ctrl+Break and - with
    # --parent-pipe - the end of tintero.py (watch_parent) end the server alike: the engine gets QUIT and time to keep its
    # conversation.  A second signal while that runs (systemd signals the whole group, then the supervisor again) is
    # ignored instead of cutting it short - except a second Ctrl+C, which ends the server at once (the engine then ends
    # when its input closes).
    stop = threading.Event()
    stop_signals(stop)
    if a.parent_pipe:
        watch_parent(lambda why: request_stop(stop, why))
    try:
        wait_for_stop(stop)
    except KeyboardInterrupt:
        request_stop(stop, "Ctrl+C")
    try:
        httpd.shutdown()
        svc.stopping = True
        svc.stop_loading()
        wrap_up(svc, engine)
        if hasattr(engine, "close"):
            engine.close()
        close_decision_stack(decision_engines, decision_managers)
        if svc.live_lora:
            svc.live_lora.close()
        if vision:
            vision.close()
        if hub is not None:
            hub.close()
    except KeyboardInterrupt:                          # a second Ctrl+C: at once
        print("[tintero] stopped at once: the engine ends as its input closes", flush=True)
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
