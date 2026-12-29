"""Opt-in worker supervisor. All decisions are made between workers, before any request."""
from __future__ import annotations

import contextlib
import os
import re
import select
import subprocess
import sys
import threading
import time
from contextlib import ExitStack

from . import calibration, lease
from .calibration import Unavailable, check
from .observation import INVALID, Forecast, micros, reason
from .policy import ORIGINAL, decide, trace
from .profile import fallback_ready


class Cancelled(RuntimeError):
    """The server is shutting down. Never launch another child."""


class DrainFailed(RuntimeError):
    """Never start a second worker while release of the first is uncertain."""


class Attempt:
    """A startup attempt owns one child until it either publishes READY or is reaped."""

    def __init__(self, cancel, timeout, release):
        self.cancel = cancel
        self.timeout = timeout
        self.release = release
        self.process = None
        self.timer = None
        self.expired = False

    def expire(self):
        self.expired = True
        with contextlib.suppress(OSError):
            self.process.kill()

    def started(self, process):
        self.process = process
        if self.cancel.is_set():
            raise Cancelled("worker start cancelled")
        if self.timeout:
            timer = threading.Timer(self.timeout, self.expire)
            timer.daemon = True
            timer.start()
            self.timer = timer

    def stop_timer(self):
        if self.timer is not None:
            self.timer.cancel()
            self.timer.join()
            self.timer = None

    def drain(self):
        child = self.process
        if child is None:
            return
        try:
            # Always close both parent pipes, even if killing or reaping
            # fails. Only check device release after a confirmed exit.
            with ExitStack() as reaped, ExitStack() as pipes:
                for stream in (child.stdout, child.stdin):
                    if stream is not None:
                        pipes.callback(stream.close)
                if child.poll() is None:
                    with contextlib.suppress(ProcessLookupError):
                        child.kill()
                child.wait(timeout=20)
                reaped.callback(self.release, child.pid)
        except Exception as exc:
            raise DrainFailed("cannot confirm release of the previous worker") from exc

    def run(self, launch, env, fds, confirm):
        if self.cancel.is_set():
            raise Cancelled("worker start cancelled")
        try:
            ready = launch(env, pass_fds=fds, started=self.started)
            check(self.process is not None, "missing_child")
            if confirm is not None and not self.expired and not self.cancel.is_set():
                confirm(self.process.pid, ready)
            self.stop_timer()
            check(not self.expired and self.process.poll() is None, "early_exit")
            if self.cancel.is_set():
                raise Cancelled("worker start cancelled")
            return ready
        except BaseException as exc:
            self.stop_timer()
            self.drain()
            if self.cancel.is_set():
                raise Cancelled("worker start cancelled") from exc
            if self.expired:
                raise Unavailable("ready_timeout") from exc
            raise


class Controller(Forecast):
    """One per server. The server serializes loads and restarts. The backend owns all memory."""

    timeout = 180.0
    reclaim_timeout = 5.0

    mode = "apply"

    def __init__(self, cfg: dict, *, authenticated: bool, worker_scope: str):
        check(isinstance(cfg, dict) and isinstance(cfg.get("env"), dict)
              and authenticated is True and isinstance(worker_scope, str)
              and re.fullmatch(r"[a-f0-9]{64}", worker_scope)
              and cfg["env"].get("TINTERO_PREFIX_SCOPE") == worker_scope, "worker_scope")
        # Even a declined Mini plan has to cooperate with active workers.
        # An unsupported backend may only start the original command.
        self.exclusive = (sys.platform == "linux" and cfg.get("backend") == "hip"
                          and cfg.get("model_name") == "inkling-2-mini")
        # Vision can start before the text worker claims its lease, even on
        # a deferred load. Declining the forecast alone cannot protect VRAM.
        vision = cfg.get("vision")
        if self.exclusive and vision and (not isinstance(vision, dict) or vision.get("gpu")):
            raise ValueError("Mini apply on Linux HIP does not support a GPU vision encoder")
        self.cancel = threading.Event()
        self._transaction = threading.Lock()
        # A shutdown may interrupt a blocking handshake. It must not split
        # Popen from registering the child or race the publication of READY.
        self.lifecycle = threading.Lock()
        self.active = None
        # A competing owner can postpone fallback until a later load.
        # Retain only the original plan's byte counts, never catalog data.
        self._pending_peak = None
        super().__init__(cfg, authenticated=authenticated, worker_scope=worker_scope)
        self.scope = worker_scope

    @contextlib.contextmanager
    def starting(self):
        with self.lifecycle:
            if self.cancel.is_set():
                raise Cancelled("worker start cancelled")
            yield

    def draining(self, proc):
        """Call before QUIT. An already dead worker counts as unexpected loss."""
        with self.lifecycle:
            if self.active is proc and proc is not None and proc.poll() is None:
                self.active = None

    def handshake(self, process):
        """Bound startup even if a helper inherited the child's stdout on Linux."""
        fd = process.stdout.fileno()
        poll = select.poll()
        poll.register(fd, select.POLLIN)
        line = bytearray()
        # A partial line can block TextIOWrapper forever after a timeout.
        # Read only up to the newline so the normal pump owns all later bytes.
        while not self.cancel.is_set():
            if process.poll() is not None:
                return
            if not poll.poll(100):
                continue
            byte = os.read(fd, 1)
            if not byte:
                return
            line.extend(byte)
            check(len(line) <= 65536, "bad_header")
            if byte == b"\n":
                if process.poll() is not None:
                    return
                yield line.decode("utf-8")
                line.clear()

    def deferred(self, spawn):
        """Use the per-reader limit until READY. A prior admission is never an INFO cache hit."""
        # A saved /api/context can put the next load outside the profile.
        # Inkling still interprets the argument as a total across the batch.
        # With batch > 1, native serve maps even an explicit slot count of
        # one to the batch width. This is independent of profile eligibility.
        if not self.exclusive:
            return None
        _, args, _, _, env = spawn
        # Optional native flags (e.g. --gpus 1) can disqualify an override
        # without changing the division of the total context across readers.
        width = env.get("IK2_BATCH", "1")
        totals = [str(v) for k, v in zip(args, args[1:]) if k in ("--max-context", "--ctx")]
        slots = [str(v) for k, v in zip(args, args[1:]) if k == "--cache-slots"]
        if "--model" not in args or len(totals) != 1 or len(slots) > 1:
            return None
        count = slots[0] if slots else env.get("IK2_CACHE_SLOTS", "1")
        if (count not in ("1", width) or not re.fullmatch(r"[1-9][0-9]?", width)
                or not re.fullmatch(r"[0-9]{1,10}", totals[0])):
            return None
        n, total = int(width), int(totals[0])
        if n > 32 or not n <= total < (1 << 31):
            return None
        return total // n, n if n > 1 else 0

    def start(self, spawn, launch, release, publish_ready=None):
        if not self._transaction.acquire(blocking=False):
            raise lease.Busy("worker startup in progress")
        try:
            return self._transaction_start(spawn, launch, release, publish_ready)
        finally:
            self._transaction.release()

    def _transaction_start(self, spawn, launch, release, publish_ready):
        self.record()
        try:
            with self.starting():
                if self.active is not None:
                    if self.active.poll() is None:
                        raise lease.Busy("worker still running")
                    self.active = None
                    # An unexpected loss latches the original profile until
                    # the operator restarts this server.
                    self.disabled = self.disabled or "worker_lost"
                    self.last["reason"] = self.disabled
            with ExitStack() as stack:
                ready, attempt = self._start(stack, spawn, launch, release)
                # The child has inherited its descriptors. The parent must
                # close its copies and install the reader before committing.
                try:
                    stack.close()
                    with self.starting():
                        check(attempt.process.poll() is None, "early_exit")
                        if publish_ready is not None:
                            publish_ready(ready)
                        if self.last["claimed"]:
                            self.active = attempt.process
                        self._pending_peak = None
                except BaseException:
                    if self.last["applied"] != ORIGINAL:
                        self.disabled = "previous_failure"
                    self.last.update(applied=None, reason="publication_failed")
                    attempt.drain()
                    raise
                return ready
        except lease.Busy:
            self.last["reason"] = "busy"
            raise
        except lease.Unusable:
            self.last["reason"] = "lease_unavailable"
            raise
        except Cancelled:
            self.last["reason"] = "cancelled"
            raise
        except DrainFailed:
            self.last["reason"] = "release_failed"
            self.disabled = "release_failed"
            raise
        finally:
            self.publish()

    def _claim(self, stack):
        if not self.exclusive:
            return ()
        try:
            fd = stack.enter_context(lease.claim())
        except (OSError, ValueError, ImportError, NotImplementedError):
            raise lease.Unusable("cannot open the private host memory lease for apply") from None
        self.last["claimed"] = True
        return (fd,)

    def _reclaim(self):
        deadline = time.monotonic() + self.reclaim_timeout
        while not self.cancel.is_set():
            with contextlib.suppress(*INVALID):
                if fallback_ready(self._pending_peak):
                    self._pending_peak = None
                    return
            if time.monotonic() >= deadline:
                raise DrainFailed("cannot confirm available memory for the original worker")
            self.cancel.wait(0.1)
        raise Cancelled("worker start cancelled")

    def evaluate(self, spawn):
        self.check_grant()
        prepared = self.profile.snapshot(spawn)
        self.last["trace"] = trace(prepared.request)
        return prepared, decide(prepared.request)

    def _start(self, stack, spawn, launch, release):
        log = self.last
        if self.disabled == "release_failed":
            raise DrainFailed("previous worker release was not confirmed")
        started = time.monotonic_ns()
        original = spawn[4]
        check(original.get("TINTERO_PREFIX_SCOPE") == self.scope, "worker_scope")
        # Take the lease before checking compatibility or sampling memory.
        # A live worker is already in the readings. Do not subtract it twice.
        fds = self._claim(stack)
        changes = None
        if fds and not self.disabled:
            try:
                prepared, choice = self.evaluate(spawn)
                if choice.selected == ORIGINAL or not choice.admitted:
                    log["reason"] = "original" if choice.admitted else "native_checks"
                else:
                    fd = None
                    if choice.selected in ("copy", "share"):
                        fd = stack.enter_context(lease.sealed_catalog(prepared.data))
                    changes = prepared.change(choice, fd)
            except INVALID as exc:
                log["reason"] = reason(exc)
        log["plan_us"] = micros(started)

        if changes:
            env = original | changes

            def confirm(pid, ready):
                begin = time.monotonic_ns()
                try:
                    calibration.verify_process(pid, prepared.record)
                    self.check_grant()
                    if fd is not None:
                        check(os.pread(fd, len(prepared.data) + 1, 0) == prepared.data, "sealed_catalog")
                    prepared.confirm(choice, spawn, ready, env)
                finally:
                    log["confirm_us"] = micros(begin)

            log["attempts"] += 1
            candidate = Attempt(self.cancel, self.timeout, release)
            self._pending_peak = prepared.request.offers[0].peak
            try:
                ready = candidate.run(launch, env, fds + (() if fd is None else (fd,)), confirm)
            except (Cancelled, DrainFailed):
                raise
            except (*INVALID, subprocess.SubprocessError) as exc:
                # No generation was submitted. All candidate pipes have been
                # closed, the PID reaped and the normal release check run.
                log["reason"] = reason(exc) if isinstance(exc, Unavailable) else "start_failed"
                self.disabled = "previous_failure"
                if candidate.process is None:
                    self._pending_peak = None
                # Close both descriptors. Reacquire on a new open file
                # description, so a descendant retaining the old lease (or a
                # competing start) cannot silently overlap the second attempt.
                stack.close()
                fds = self._claim(stack)
            else:
                log.update(applied=choice.selected, reason="confirmed")
                return ready, candidate

        # Reacquiring the lease alone does not establish that the driver
        # released memory. This also covers a retry on a subsequent load.
        if self._pending_peak is not None:
            self._reclaim()

        # No recursion, no request retries. Preserve even explicitly empty
        # settings. The original child never inherits the catalog descriptor.
        log["attempts"] += 1
        attempt = Attempt(self.cancel, self.timeout if fds else None, release)
        try:
            ready = attempt.run(launch, original, fds, None)
        except (*INVALID, subprocess.SubprocessError):
            # Keep the original admission decision (or the failed candidate's
            # cause) distinct from failure of the last native startup.
            log["prior_reason"] = log["reason"]
            log["reason"] = "original_failed"
            raise
        log["applied"] = ORIGINAL
        return ready, attempt
