"""Native System One backend over the frozen ScoreTransport, plus a stdio transport.

``NativeBackend`` is a ``DecisionBackend`` (CONTRACT v2 §2) that talks to a
``--decision`` engine exclusively through ``serve/systemone/transport.py``.
``StdioTransport`` is the standalone transport used by SO-M02b tests and
tools: it spawns ``<engine> --serve --decision ...``, allocates numeric rids,
bounds each SCORE wait with a timeout, drains abandoned responses and
serializes writes.
"""

from __future__ import annotations

import itertools
import os
import queue
import select
import shlex
import subprocess
import threading
import time
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

from .backend import DecisionBackend, decision_protocol_supported
from .errors import EngineError, InvalidRequest, ModelNotLoaded, StateTooLong
from .limits import set_limits_from_info, set_limits_to_dict
from .transport import ScoreTransport
from .types import ScoreRequest, SetScoreRequest
from .wire import WireError, decode_score, encode_score
from .wire_set import decode_set_score, encode_set_score


def _valid_rid(rid: Any) -> bool:
    return (
        isinstance(rid, str)
        and 1 <= len(rid) <= 18
        and rid.isascii()
        and rid.isdigit()
    )


def _map_wire_error(exc: WireError) -> Exception:
    if exc.code == "too_long":
        return StateTooLong(exc.message)
    if exc.code == "invalid_request":
        return InvalidRequest(exc.message)
    if exc.code == "decision_disabled":
        return ModelNotLoaded(exc.message or "decision scoring is disabled")
    return EngineError(exc.message or exc.code)


def _info_map(raw: Any) -> dict[str, str]:
    if not isinstance(raw, Mapping):
        raise EngineError("transport.engine_info() must return a mapping")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise EngineError("transport.engine_info() keys and values must be strings")
        out[key] = value
    return out


class NativeBackend(DecisionBackend):
    """DecisionBackend over a ``ScoreTransport`` speaking SCORE protocol v2."""

    def __init__(self, transport: ScoreTransport, *, model_sha256: str | None = None):
        if not (hasattr(transport, "engine_info") and hasattr(transport, "next_rid")
                and hasattr(transport, "score_lines")):
            raise TypeError("transport must implement engine_info(), next_rid() and score_lines()")
        self.transport = transport
        self.model_sha256 = model_sha256
        try:
            raw_info = transport.engine_info()
        except Exception as exc:
            raise EngineError(f"engine_info failed: {type(exc).__name__}: {exc}") from exc
        info = _info_map(raw_info)
        if info.get("decision") != "1":
            raise EngineError(
                "engine is not in decision mode (INFO decision=1 is missing; start it with --decision)"
            )
        self.supports_score_v2 = info.get("score_v") == "2"
        self.supports_setscore = info.get("setscore_v") == "1"
        if not decision_protocol_supported(info):
            raise EngineError(
                f"engine protocol version score_v={info.get('score_v')!r} setscore_v="
                f"{info.get('setscore_v')!r} is not supported (need score_v=2 or setscore_v=1)"
            )
        raw_ctx = info.get("ctx")
        if not isinstance(raw_ctx, str) or not raw_ctx.isascii() or not raw_ctx.isdigit():
            raise EngineError(f"engine INFO has no valid ctx= ({raw_ctx!r})")
        ctx = int(raw_ctx)
        if ctx <= 0:
            raise EngineError(f"engine INFO ctx= must be positive, got {ctx}")
        self.info = info
        self.max_context = ctx
        self.set_limits = None
        if self.supports_setscore:
            try:
                self.set_limits = set_limits_from_info(info)
            except ValueError as exc:
                raise EngineError(f"engine INFO setscore limits invalid: {exc}") from exc
        # Timings are a per-request snapshot: concurrent scores on the shared
        # backend must not attach another request's SDONE timings (api.py reads
        # last_timings after score() returns, on the same worker thread).
        self._timings_tls = threading.local()

    @property
    def last_timings(self) -> dict[str, Any] | None:
        """The calling thread's timings from its last score (None before one)."""
        return getattr(self._timings_tls, "last_timings", None)

    def describe(self) -> dict[str, Any]:
        info = self.info
        backend = info.get("backend")
        if not backend:
            engine = info.get("engine", "").lower()
            for candidate in ("hip", "cuda", "sycl", "metal"):
                if candidate in engine:
                    backend = candidate
                    break
        if not backend:
            backend = info.get("platform") or "unknown"
        desc: dict[str, Any] = {
            "name": "native",
            "simulated": False,
            "max_context": self.max_context,
            "backend": backend,
            "device": info.get("device"),
            "engine": info.get("engine"),
        }
        if self.model_sha256 is not None:
            desc["model_sha256"] = self.model_sha256
        if self.supports_setscore:
            desc["readout"] = "set"
            desc["set_limits"] = set_limits_to_dict(self.set_limits)
        return desc

    def score(self, request: ScoreRequest) -> list[list[list[float]]]:
        if not self.supports_score_v2:
            raise ModelNotLoaded(
                f"engine does not support SCORE v2 (INFO score_v=2 is missing; "
                f"engine advertises setscore_v={self.info.get('setscore_v')!r})"
            )
        # The transport owns serialization and the whole-wait timeout.
        self._timings_tls.last_timings = None
        try:
            rid = self.transport.next_rid()
        except Exception as exc:
            raise EngineError(f"engine transport failed allocating rid: {exc}") from exc
        if not _valid_rid(rid):
            raise EngineError(f"transport.next_rid() returned invalid rid {rid!r}")
        try:
            line = encode_score(rid, request)
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        try:
            lines = list(self.transport.score_lines(rid, line))
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        except Exception as exc:
            raise EngineError(f"engine transport failed: {exc}") from exc
        try:
            logits, timings = decode_score(rid, request, lines)
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        except Exception as exc:  # defensive; decode_score promises WireError only
            raise EngineError(f"malformed SCORE response: {exc}") from exc
        self._timings_tls.last_timings = {
            "prefill_ms": float(timings.prefill_ms),
            "rows_ms": float(timings.rows_ms),
            "prefix_tokens": int(timings.prefix_tokens),
            "row_tokens": int(timings.row_tokens),
        }
        return logits

    def score_set(self, request: SetScoreRequest) -> list[list[list[float]]]:
        if not self.supports_setscore:
            raise ModelNotLoaded(
                "engine does not support SETSCORE (INFO setscore_v=1 is missing; "
                f"engine advertises setscore_v={self.info.get('setscore_v')!r})"
            )
        # The transport owns serialization and the whole-wait timeout.
        self._timings_tls.last_timings = None
        try:
            rid = self.transport.next_rid()
        except Exception as exc:
            raise EngineError(f"engine transport failed allocating rid: {exc}") from exc
        if not _valid_rid(rid):
            raise EngineError(f"transport.next_rid() returned invalid rid {rid!r}")
        try:
            line = encode_set_score(rid, request)
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        try:
            lines = list(self.transport.score_lines(rid, line))
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        except Exception as exc:
            raise EngineError(f"engine transport failed: {exc}") from exc
        try:
            logits, timings = decode_set_score(rid, request, lines)
        except WireError as exc:
            raise _map_wire_error(exc) from exc
        except Exception as exc:  # defensive; decode_set_score promises WireError only
            raise EngineError(f"malformed SETSCORE response: {exc}") from exc
        self._timings_tls.last_timings = {
            "prefill_ms": float(timings.prefill_ms),
            "sets_ms": float(timings.sets_ms),
            "prefix_tokens": int(timings.prefix_tokens),
            "set_tokens": int(timings.set_tokens),
            "sets": int(timings.sets),
        }
        return logits


class _Eof:
    __slots__ = ("message",)

    def __init__(self, message: str):
        self.message = message


class StdioTransport:
    """Standalone ``ScoreTransport`` over an engine subprocess's stdin/stdout.

    ``argv`` is the engine command plus model arguments (``--model``,
    ``--max-context``, ...); ``--serve`` and ``--decision`` are appended when
    absent.  ``env`` entries are merged over the current environment.  The
    optional ``backend``/``device`` arguments describe the build/device for
    ``NativeBackend.describe()`` when the engine's INFO line does not carry
    them (the qwen4-native INFO line must stay unchanged apart from the
    decision fields).
    """

    def __init__(
        self,
        argv: Sequence[str] | str,
        *,
        env: Mapping[str, str] | None = None,
        cwd: str | os.PathLike[str] | None = None,
        backend: str | None = None,
        device: str | None = None,
        timeout: float | None = 600.0,
        startup_timeout: float | None = 300.0,
    ):
        self.argv = self._build_argv(argv)
        child_env = os.environ.copy()
        if env:
            child_env.update({str(k): str(v) for k, v in env.items()})
        self._backend_override = backend
        self._device_override = device
        self._timeout = timeout
        self._startup_timeout = startup_timeout
        self._lock = threading.Lock()
        self._rid_lock = threading.Lock()
        self._rid_counter = itertools.count(1)
        self._stderr_lines: list[str] = []
        self._stderr_lock = threading.Lock()
        self._abandoned: set[str] = set()
        self._abandoned_lock = threading.Lock()
        self._discarded_lines = 0
        self._eof_error: str | None = None
        self._eof_lock = threading.Lock()
        self._broken_error: str | None = None
        self._broken_lock = threading.Lock()
        self._lines: queue.Queue = queue.Queue()
        self._proc = subprocess.Popen(
            self.argv,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            cwd=os.fspath(cwd) if cwd is not None else None,
            env=child_env,
        )
        self._stdin_fd = self._proc.stdin.fileno() if self._proc.stdin is not None else None
        if self._stdin_fd is not None:
            # Request writes use os.write + select on this non-blocking fd so
            # they share the score_lines() deadline (and partial writes work).
            os.set_blocking(self._stdin_fd, False)
        self._stderr_thread = threading.Thread(target=self._drain_stderr, name="systemone-stderr", daemon=True)
        self._stdout_thread = threading.Thread(target=self._drain_stdout, name="systemone-stdout", daemon=True)
        self._stderr_thread.start()
        self._stdout_thread.start()
        self._info: dict[str, str] | None = None
        try:
            self._wait_ready(startup_timeout)
        except Exception:
            self.close()
            raise

    @staticmethod
    def _build_argv(argv: Sequence[str] | str) -> list[str]:
        args = shlex.split(argv) if isinstance(argv, str) else [str(a) for a in argv]
        if not args:
            raise ValueError("StdioTransport needs an engine command")
        if "--serve" not in args and "--serve-ik2" not in args:
            args.append("--serve")
        if "--decision" not in args:
            args.append("--decision")
        return args

    def _drain_stderr(self) -> None:
        stderr = self._proc.stderr
        if stderr is None:
            return
        try:
            for line in stderr:
                with self._stderr_lock:
                    self._stderr_lines.append(line.rstrip("\r\n"))
                    if len(self._stderr_lines) > 400:
                        del self._stderr_lines[: len(self._stderr_lines) - 400]
        except (OSError, ValueError):
            pass

    def _set_eof(self, message: str) -> None:
        with self._eof_lock:
            if self._eof_error is None:
                self._eof_error = message
        self._lines.put(_Eof(message))

    def _drain_stdout(self) -> None:
        stdout = self._proc.stdout
        if stdout is None:
            self._set_eof("engine stdout is unavailable")
            return
        try:
            for raw in stdout:
                text = raw.rstrip("\r\n")
                if not text:
                    continue
                parts = text.split(" ")
                kind = parts[0]
                if kind in ("SL", "SDONE", "SERR") and len(parts) > 1:
                    rid = parts[1]
                    with self._abandoned_lock:
                        if rid in self._abandoned:
                            if kind in ("SDONE", "SERR"):
                                self._abandoned.discard(rid)
                            self._discarded_lines += 1
                            continue
                self._lines.put(text)
        except (OSError, ValueError) as exc:
            self._set_eof(f"engine stdout failed: {exc}")
            return
        self._set_eof(f"engine exited with code {self._proc.poll()}\n{self.stderr_tail()}".rstrip())

    def stderr_tail(self, limit: int = 4000) -> str:
        with self._stderr_lock:
            text = "\n".join(self._stderr_lines)
        return text[-limit:]

    def _get_line(self, deadline: float | None) -> str:
        while True:
            try:
                item = self._lines.get_nowait()
            except queue.Empty:
                with self._eof_lock:
                    eof = self._eof_error
                if eof is not None:
                    raise RuntimeError(eof)
                if deadline is None:
                    item = self._lines.get()
                else:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        raise TimeoutError("timed out waiting for SCORE response")
                    try:
                        item = self._lines.get(timeout=remaining)
                    except queue.Empty:
                        raise TimeoutError("timed out waiting for SCORE response") from None
            if isinstance(item, _Eof):
                with self._eof_lock:
                    message = self._eof_error or item.message
                raise RuntimeError(message)
            return item

    def _wait_ready(self, timeout: float | None) -> None:
        deadline = None if timeout is None else time.monotonic() + timeout
        info: dict[str, str] | None = None
        while True:
            line = self._get_line(deadline)
            if line.startswith("INFO "):
                parsed: dict[str, str] = {}
                for field in line.split()[1:]:
                    if "=" in field:
                        key, value = field.split("=", 1)
                        parsed[key] = value
                info = parsed
            elif line.startswith("READY"):
                break
        if info is None:
            raise RuntimeError("engine printed READY without an INFO line")
        self._info = info

    def engine_info(self) -> Mapping[str, str]:
        if self._info is None:
            raise RuntimeError("engine is not ready")
        info = dict(self._info)
        if self._backend_override:
            info["backend"] = str(self._backend_override)
        elif "backend" not in info:
            tail = self.stderr_tail()
            if "ik2 HIP " in tail:
                info["backend"] = "hip"
            elif "sycl" in info.get("engine", "").lower() or "SYCL " in tail:
                info["backend"] = "sycl"
            elif "metal" in info.get("engine", "").lower():
                info["backend"] = "metal"
        if self._device_override:
            info["device"] = str(self._device_override)
        elif "device" not in info:
            tail = self.stderr_tail()
            marker = "ik2 HIP "
            if marker in tail:
                rest = tail.split(marker, 1)[1].split(":", 1)[0].strip()
                if rest:
                    info["device"] = rest.split()[0]
            elif "SYCL " in tail:
                for line in tail.splitlines():
                    if line.startswith("SYCL "):
                        parts = line.split()
                        if len(parts) >= 4:
                            info["device"] = " ".join(parts[2:4])
                        break
        return info

    def next_rid(self) -> str:
        with self._rid_lock:
            value = next(self._rid_counter)
        if value >= 10**18:
            raise RuntimeError("StdioTransport rid counter exhausted")
        return str(value)

    def _abandon(self, rid: str) -> None:
        with self._abandoned_lock:
            self._abandoned.add(rid)

    def _broken_message(self) -> str | None:
        with self._broken_lock:
            return self._broken_error

    def _break_transport(self, reason: str) -> None:
        message = f"engine transport is broken: {reason}"
        with self._broken_lock:
            if self._broken_error is None:
                self._broken_error = message
            else:
                message = self._broken_error
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except Exception:
            pass

    def _write_all(self, data: bytes, deadline: float | None) -> None:
        fd = self._stdin_fd
        if fd is None:
            raise RuntimeError("engine stdin is closed")
        view = memoryview(data)
        total = 0
        while view:
            timeout = None
            if deadline is not None:
                timeout = deadline - time.monotonic()
                if timeout <= 0:
                    if total:
                        self._break_transport(
                            f"write timed out after {total} of {len(data)} bytes "
                            "(partial line on stdin)"
                        )
                    raise TimeoutError("timed out waiting for SCORE response")
            try:
                _, writable, _ = select.select([], [fd], [], timeout)
            except (OSError, ValueError) as exc:
                if total:
                    self._break_transport(
                        f"write failed after {total} of {len(data)} bytes: {exc}"
                    )
                raise RuntimeError(f"engine stdin failed: {exc}\n{self.stderr_tail()}".rstrip()) from exc
            if not writable:
                if total:
                    self._break_transport(
                        f"write timed out after {total} of {len(data)} bytes "
                        "(partial line on stdin)"
                    )
                raise TimeoutError("timed out waiting for SCORE response")
            try:
                written = os.write(fd, view)
            except (BlockingIOError, InterruptedError):
                continue
            except (BrokenPipeError, OSError, ValueError) as exc:
                if total:
                    self._break_transport(
                        f"write failed after {total} of {len(data)} bytes: {exc}"
                    )
                raise RuntimeError(f"engine stdin failed: {exc}\n{self.stderr_tail()}".rstrip()) from exc
            if written <= 0:
                if total:
                    self._break_transport(
                        f"write failed after {total} of {len(data)} bytes: write returned {written}"
                    )
                raise RuntimeError(
                    f"engine stdin failed: write returned {written}\n{self.stderr_tail()}".rstrip()
                )
            total += written
            view = view[written:]

    def score_lines(self, rid: str, line: str) -> Iterator[str]:
        deadline = None if self._timeout is None else time.monotonic() + self._timeout
        if self._timeout is None:
            self._lock.acquire()
        elif not self._lock.acquire(timeout=max(0.0, self._timeout)):
            raise TimeoutError("timed out waiting for the SCORE transport lock")
        if deadline is not None and time.monotonic() >= deadline:
            self._lock.release()
            raise TimeoutError("timed out before sending SCORE request")
        finished = False
        sent_any = False
        try:
            broken = self._broken_message()
            if broken is not None:
                raise RuntimeError(broken)
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"engine exited with code {self._proc.returncode}\n{self.stderr_tail()}".rstrip()
                )
            if self._proc.stdin is None:
                raise RuntimeError("engine stdin is closed")
            if not line.endswith("\n"):
                line += "\n"
            self._write_all(line.encode("utf-8"), deadline)
            sent_any = True
            while True:
                try:
                    text = self._get_line(deadline)
                except TimeoutError:
                    self._abandon(rid)
                    raise
                parts = text.split(" ")
                kind = parts[0]
                if kind not in ("SL", "SDONE", "SERR"):
                    continue
                got_rid = parts[1] if len(parts) > 1 else ""
                if got_rid != rid:
                    continue
                if kind in ("SDONE", "SERR"):
                    finished = True
                yield text
                if kind in ("SDONE", "SERR"):
                    return
        finally:
            if not finished and sent_any:
                self._abandon(rid)
            self._lock.release()

    def close(self) -> None:
        proc = getattr(self, "_proc", None)
        if proc is None:
            return
        try:
            if proc.poll() is None:
                if self._broken_message() is None:
                    try:
                        self._write_all(b"QUIT\n", time.monotonic() + 0.5)
                    except Exception:
                        pass
                try:
                    if proc.stdin is not None:
                        proc.stdin.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        proc.terminate()
                    except Exception:
                        pass
                    try:
                        proc.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        try:
                            proc.kill()
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=5)
                        except Exception:
                            pass
        except Exception:
            pass
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass
        for thread in (getattr(self, "_stderr_thread", None), getattr(self, "_stdout_thread", None)):
            if thread is not None and thread.is_alive():
                try:
                    thread.join(timeout=1.0)
                except Exception:
                    pass

    def __enter__(self) -> "StdioTransport":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
