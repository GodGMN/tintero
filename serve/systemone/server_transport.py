"""Server-side ``ScoreTransport`` over the resident ``--decision`` engine process (contract v2).

The server keeps the decision engine alive as a normal :class:`serve.server.StrataEngine`
process.  ``SCORE`` responses are tagged with their decimal request id (``SL`` / ``SDONE`` /
``SERR <rid> ...``), so :class:`ServerScoreTransport` registers one line route per request
id in the engine (the same tagged, rid-routed set ``GEN`` uses), writes the ``SCORE``
line on stdin (serialized), and yields only that rid's lines until ``SDONE`` or ``SERR``.

Transport duties from the frozen protocol:

* rids come from ``engine.next_rid()``, the same counter ``GEN`` uses;
* the whole wait is bounded by a configurable timeout (default 600 s, env
  ``TINTERO_SYSTEMONE_SCORE_TIMEOUT_S``), whose deadline starts when a request calls
  ``score_lines``; slot and write locks are acquired with the remaining time;
* requests are serialized on the engine (one active SCORE at a time, matching v2's
  one-at-a-time engine semantics); before sending a new SCORE the transport waits,
  within its deadline, for any abandoned/draining rid to reach ``SDONE``/``SERR``;
* a caller that gives up mid-response or times out leaves the engine to finish; the
  rid's remaining lines are drained and discarded by ``_start_drain`` up to
  ``SDONE``/``SERR`` and its route is always closed, even on drain timeout;
* engine death raises ``OSError`` or ``RuntimeError``.

:class:`DecisionEngineManager` is the server-side backend facade: it restarts a dead
decision engine on demand under a lock, re-checks ``decision=1`` with ``score_v=2`` or
``setscore_v=1`` and rebuilds the backend, reports an error status while down/restarting, and rate-limits
consecutive failed restarts with a backoff.
"""

from __future__ import annotations

import inspect
import math
import os
import queue
import threading
import time
from typing import Callable, Iterator, Mapping

from .backend import decision_protocol_supported
from .errors import EngineError, ModelNotLoaded

DEFAULT_SCORE_TIMEOUT_S = 600.0
DEFAULT_RESTART_FAILURES = 3
DEFAULT_RESTART_BACKOFF_S = 30.0
DEFAULT_START_TIMEOUT_S = 120.0
DEFAULT_MAX_RESPONSE_TIMEOUTS = 2
BOOKKEEPING_LOCK_TIMEOUT_S = 1.0
TIMEOUT_ENV_KEYS = ("TINTERO_SYSTEMONE_SCORE_TIMEOUT_S", "MAYA_SYSTEMONE_SCORE_TIMEOUT_S")
_SCORE_TAGGED = ("SL ", "SDONE ", "SERR ")


def _default_timeout_s() -> float:
    for key in TIMEOUT_ENV_KEYS:
        raw = os.environ.get(key)
        if raw is None or not str(raw).strip():
            continue
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value) and value > 0:
            return value
    return DEFAULT_SCORE_TIMEOUT_S


def _valid_timeout(value) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        raise ValueError("timeout_s must be a finite number > 0")
    return float(value)


class ServerScoreTransport:
    """``ScoreTransport`` over a resident engine exposing line routes by rid."""

    def __init__(self, engine, timeout_s: float | None = None,
                 max_response_timeouts: int = DEFAULT_MAX_RESPONSE_TIMEOUTS, failure_handler=None):
        self.engine = engine
        self.timeout_s = _valid_timeout(_default_timeout_s() if timeout_s is None else timeout_s)
        if isinstance(max_response_timeouts, bool) or not isinstance(max_response_timeouts, int) \
                or max_response_timeouts < 1:
            raise ValueError("max_response_timeouts must be an integer >= 1")
        self.max_response_timeouts = max_response_timeouts
        self.failure_handler = failure_handler
        # One SCORE transaction at a time (the engine runs one SCORE at a time in v2);
        # the write lock additionally serializes the stdin writes.
        self._slot_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._drain_cond = threading.Condition()
        self._drains = 0
        self._timeout_lock = threading.Lock()
        self._consecutive_response_timeouts = 0

    def set_failure_handler(self, handler) -> None:
        self.failure_handler = handler

    def _reset_timeouts(self) -> None:
        with self._timeout_lock:
            self._consecutive_response_timeouts = 0

    def _note_response_timeout(self, rid: str, sent_proc) -> None:
        with self._timeout_lock:
            self._consecutive_response_timeouts += 1
            count = self._consecutive_response_timeouts
        if count >= self.max_response_timeouts:
            self._fail_engine(f"{count} consecutive SCORE response timeouts", sent_proc)

    def _fail_engine(self, reason: str, expected_proc=None) -> None:
        """Mark the decision engine unresponsive/kill it (manager restarts on next request)."""
        self._reset_timeouts()
        handler = self.failure_handler
        if handler is not None:
            try:
                handler(reason, expected_proc)
                return
            except Exception:
                pass
        current_proc = getattr(self.engine, "proc", None)
        if expected_proc is not None and current_proc is not None and current_proc is not expected_proc:
            return
        try:
            if current_proc is not None and current_proc.poll() is None:
                current_proc.kill()
                current_proc.wait(timeout=5)
        except Exception:
            pass
        try:
            self.engine.ended = True
        except Exception:
            pass

    def engine_info(self) -> Mapping[str, str]:
        """The engine's startup INFO line as literal ``key=value`` strings."""
        info = getattr(self.engine, "info", None)
        if info is None:
            return {}
        return {str(key): str(value) for key, value in info.items() if value is not None}

    def next_rid(self) -> str:
        """A fresh decimal rid from the server engine's shared GEN/SCORE counter."""
        allocator = getattr(self.engine, "next_rid", None)
        if callable(allocator):
            rid = allocator()
        else:
            counter = getattr(self.engine, "_rids", None)
            if counter is None:
                raise RuntimeError("the System One engine has no rid counter")
            rid = next(counter)
        rid = str(rid)
        if not rid.isdigit() or not 1 <= len(rid) <= 18:
            raise RuntimeError(f"the engine allocated an invalid SCORE rid {rid!r}")
        return rid

    def _timeout_error(self, rid: str) -> TimeoutError:
        return TimeoutError(f"timed out waiting for SCORE response rid {rid} after {self.timeout_s:g} s")

    def _drain(self, rid: str, route: queue.Queue, timeout_s: float) -> str:
        """Consume ``rid``'s lines: ``terminator`` (SDONE/SERR), ``eof`` (engine died) or ``timeout``."""
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return "timeout"
            try:
                item = route.get(timeout=remaining)
            except queue.Empty:
                return "timeout"
            if item is None:
                return "eof"
            if not isinstance(item, str):
                continue
            text = item.rstrip("\r\n")
            fields = text.split(None, 2)
            if len(fields) < 2:
                continue
            kind, got_rid = fields[0], fields[1]
            if kind not in ("SL", "SDONE", "SERR") or got_rid != rid:
                continue
            if kind in ("SDONE", "SERR"):
                return "terminator"

    def _start_drain(self, rid: str, route: queue.Queue, sent_proc=None) -> None:
        with self._drain_cond:
            self._drains += 1

        def run():
            outcome = "timeout"
            try:
                outcome = self._drain(rid, route, self.timeout_s)
            finally:
                try:
                    self.engine.close_route(rid, route)
                finally:
                    with self._drain_cond:
                        self._drains -= 1
                        self._drain_cond.notify_all()
                if outcome == "terminator":
                    # A slow-but-healthy engine answered: it is not a hung timeout streak.
                    self._reset_timeouts()
                elif outcome == "timeout":
                    # An abandoned response that never drained means the engine is
                    # hung: mark it ended/kill it so the manager restarts cleanly.
                    self._fail_engine(f"SCORE drain timed out for rid {rid}", sent_proc)

        thread = threading.Thread(target=run, name=f"systemone-drain-{rid}", daemon=True)
        try:
            thread.start()
        except BaseException:
            try:
                self.engine.close_route(rid, route)
            finally:
                with self._drain_cond:
                    self._drains -= 1
                    self._drain_cond.notify_all()
            raise

    def wait_for_drains(self, timeout_s: float | None = None) -> bool:
        """Wait until abandoned responses are drained and their routes closed."""
        if timeout_s is None:
            timeout_s = self.timeout_s
        deadline = time.monotonic() + timeout_s
        with self._drain_cond:
            while self._drains > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._drain_cond.wait(timeout=remaining)
        return True

    def _wait_for_drains(self, deadline: float, rid: str) -> None:
        with self._drain_cond:
            while self._drains > 0:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(
                        f"timed out waiting for abandoned SCORE drain before rid {rid} "
                        f"after {self.timeout_s:g} s"
                    )
                self._drain_cond.wait(timeout=remaining)

    def score_lines(self, rid: str, line: str) -> Iterator[str]:
        if not isinstance(rid, str) or not rid:
            raise ValueError("rid must be a non-empty string")
        if not isinstance(line, str) or not line:
            raise ValueError("SCORE line must be a non-empty string")
        # The deadline starts when the request enters the transport (not when the
        # returned generator first runs, and not after waiting on a lock).
        deadline = time.monotonic() + self.timeout_s
        return self._score_lines(rid, line, deadline)

    def _score_lines(self, rid: str, line: str, deadline: float) -> Iterator[str]:
        slot_acquired = False
        write_acquired = False
        route = None
        finished = False
        engine_gone = False
        sent = False
        sent_proc = None
        response_timed_out = False
        try:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error(rid)
            if not self._slot_lock.acquire(timeout=max(0.0, remaining)):
                raise self._timeout_error(rid)
            slot_acquired = True
            self._wait_for_drains(deadline, rid)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise self._timeout_error(rid)
            if not self._write_lock.acquire(timeout=max(0.0, remaining)):
                raise self._timeout_error(rid)
            write_acquired = True
            if deadline - time.monotonic() <= 0:
                raise self._timeout_error(rid)
            alive = getattr(self.engine, "alive", None)
            if callable(alive) and not alive():
                raise RuntimeError("the System One engine is not running")
            route = self.engine.open_route(rid)
            sent_proc = getattr(self.engine, "proc", None)
            try:
                writer = getattr(self.engine, "write_command_deadline", None)
                if callable(writer):
                    writer(line, deadline)
                else:
                    self.engine.write_command(line)
                sent = True
            except TimeoutError as exc:
                if route is not None:
                    self.engine.close_route(rid, route)
                    route = None
                if not getattr(exc, "engine_intact", False):
                    # A partial line may be on stdin: the engine cannot be reused.
                    self._fail_engine(f"timed out writing SCORE request rid {rid}", sent_proc)
                raise self._timeout_error(rid) from None
            except (OSError, ValueError, AttributeError) as exc:
                if route is not None:
                    self.engine.close_route(rid, route)
                    route = None
                raise OSError(f"the System One engine stopped unexpectedly: {exc}") from None
            finally:
                write_acquired = False
                self._write_lock.release()

            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    response_timed_out = True
                    raise self._timeout_error(rid)
                try:
                    item = route.get(timeout=remaining)
                except queue.Empty:
                    response_timed_out = True
                    raise self._timeout_error(rid) from None
                if item is None:
                    engine_gone = True
                    raise RuntimeError("the System One engine stopped unexpectedly")
                if not isinstance(item, str):
                    continue
                text = item.rstrip("\r\n")
                fields = text.split(None, 2)
                if len(fields) < 2:
                    continue
                kind, got_rid = fields[0], fields[1]
                if kind not in ("SL", "SDONE", "SERR"):
                    continue
                if got_rid != rid:
                    # Defensive rid filter: lines of other requests are never yielded.
                    continue
                terminator = kind in ("SDONE", "SERR")
                if terminator:
                    finished = True
                yield text
                if terminator:
                    self._reset_timeouts()
                    return
        finally:
            try:
                try:
                    if engine_gone:
                        self._reset_timeouts()
                    elif response_timed_out and sent:
                        # Count the timeout before starting the drain: an immediate
                        # terminator in the drain resets the counter afterwards.
                        self._note_response_timeout(rid, sent_proc)
                finally:
                    if route is not None:
                        if finished or engine_gone:
                            self.engine.close_route(rid, route)
                        else:
                            # Timeout or consumer stopped early: release the engine's route
                            # via the same background drain path, which always closes it.
                            self._start_drain(rid, route, sent_proc)
            finally:
                if write_acquired:
                    self._write_lock.release()
                if slot_acquired:
                    self._slot_lock.release()


class DecisionEngineManager:
    """Backend facade owning the resident decision engine: restart on demand + backoff.

    Implements the ``DecisionBackend`` surface (``score`` / ``score_set`` / ``describe``) used by
    ``handle_systemone`` and ``/v1/models``.  Restarts happen under one lock with a
    bounded startup deadline (``start_timeout_s``), re-check the fresh INFO line
    (``decision=1`` plus ``score_v=2`` or ``setscore_v=1``) and rebuild the backend.  Waiters take the lock
    with the remaining time and answer 503 ``model_not_loaded`` ("restarting") when it
    expires.  After ``max_restart_failures`` consecutive failed restarts, requests
    answer 503 ``model_not_loaded`` during an exponential backoff without respawning.
    """

    def __init__(
        self,
        engine,
        transport: ServerScoreTransport,
        backend_factory: Callable[[ServerScoreTransport], object],
        *,
        max_restart_failures: int = DEFAULT_RESTART_FAILURES,
        restart_backoff_s: float = DEFAULT_RESTART_BACKOFF_S,
        start_timeout_s: float = DEFAULT_START_TIMEOUT_S,
    ):
        if isinstance(max_restart_failures, bool) or not isinstance(max_restart_failures, int) or max_restart_failures < 1:
            raise ValueError("max_restart_failures must be a positive integer")
        if isinstance(restart_backoff_s, bool) or not isinstance(restart_backoff_s, (int, float)) \
                or not math.isfinite(restart_backoff_s) or restart_backoff_s <= 0:
            raise ValueError("restart_backoff_s must be a finite number > 0")
        if isinstance(start_timeout_s, bool) or not isinstance(start_timeout_s, (int, float)) \
                or not math.isfinite(start_timeout_s) or start_timeout_s <= 0:
            raise ValueError("start_timeout_s must be a finite number > 0")
        self.engine = engine
        self.transport = transport
        self.backend_factory = backend_factory
        self.max_restart_failures = max_restart_failures
        self.restart_backoff_s = float(restart_backoff_s)
        self.start_timeout_s = float(start_timeout_s)
        self._lock = threading.Lock()
        self._state_lock = threading.Lock()
        self._closing = False
        self._restarting = False
        self._restart_deadline: float | None = None
        self._restart_generation = 0
        self._restart_failures = 0
        self._backoff_until = 0.0
        self._last_error: str | None = None
        self._backend = backend_factory(transport)
        if hasattr(transport, "set_failure_handler"):
            transport.set_failure_handler(self._on_transport_failure)
        else:
            transport.failure_handler = self._on_transport_failure

    def _backoff_delay(self) -> float:
        exponent = max(0, self._restart_failures - self.max_restart_failures)
        return min(self.restart_backoff_s * (2 ** min(exponent, 6)), 3600.0)

    @staticmethod
    def _close_proc_pipes(proc) -> None:
        if proc is None:
            return
        for pipe in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
            if pipe is not None:
                try:
                    pipe.close()
                except Exception:
                    pass

    def _stop_engine(self) -> None:
        proc = getattr(self.engine, "proc", None)
        try:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:  # noqa: BLE001 - best effort cleanup on a broken start
            pass
        self._close_proc_pipes(proc)
        try:
            self.engine.ended = True
        except Exception:
            pass
        try:
            if hasattr(self.engine, "info"):
                self.engine.info = {}
        except Exception:
            pass

    def _abort_current_start(self) -> None:
        abort = getattr(self.engine, "abort_start", None)
        if callable(abort):
            try:
                abort()
                return
            except Exception:
                pass
        proc = getattr(self.engine, "proc", None)
        try:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait(timeout=5)
        except Exception:
            pass
        try:
            self.engine.ended = True
        except Exception:
            pass

    def _on_transport_failure(self, reason: str, expected_proc=None) -> None:
        """A hung/unresponsive decision engine was abandoned: kill it for the next restart."""
        with self._state_lock:
            if self._closing:
                return
        if not self._lock.acquire(timeout=BOOKKEEPING_LOCK_TIMEOUT_S):
            print(f"[tintero] System One: manager lock busy after {BOOKKEEPING_LOCK_TIMEOUT_S:g} s; "
                  f"skipping unresponsive-engine bookkeeping ({reason})", flush=True)
            return
        try:
            with self._state_lock:
                if self._closing or self._restarting:
                    return
            current_proc = getattr(self.engine, "proc", None)
            if expected_proc is not None and current_proc is not None and current_proc is not expected_proc:
                return                       # stale failure from a replaced engine
            if not self.engine.alive():
                try:
                    self.engine.ended = True
                except Exception:
                    pass
                return
            self._last_error = f"engine unresponsive: {reason}"
            self._stop_engine()
        finally:
            self._lock.release()

    def _wait_for_lock(self, deadline: float) -> bool:
        with self._state_lock:
            if self._closing:
                raise ModelNotLoaded("the System One decision engine is shutting down")
            restart_deadline = self._restart_deadline if self._restarting else None
        if restart_deadline is not None:
            deadline = min(deadline, restart_deadline)
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise ModelNotLoaded("the System One decision engine is restarting")
        return self._lock.acquire(timeout=remaining)

    def _ensure_backend(self):
        with self._state_lock:
            if self._closing:
                raise ModelNotLoaded("the System One decision engine is shutting down")
            gen_before = self._restart_generation
            failures_before = self._restart_failures
        deadline = time.monotonic() + self.start_timeout_s
        if not self._wait_for_lock(deadline):
            raise ModelNotLoaded("the System One decision engine is restarting")
        try:
            with self._state_lock:
                if self._closing:
                    raise ModelNotLoaded("the System One decision engine is shutting down")
                if not self._restarting and self.engine.alive() and self._backend is not None:
                    return self._backend
                failures = self._restart_failures
                backoff_until = self._backoff_until
                gen_now = self._restart_generation
            now = time.monotonic()
            if failures >= self.max_restart_failures and now < backoff_until:
                remaining = backoff_until - now
                raise ModelNotLoaded(
                    f"the System One decision engine is unavailable after {failures} "
                    f"failed restart(s) ({self._last_error}); retry in {remaining:.1f} s"
                )
            if (gen_now != gen_before or failures != failures_before) and not self.engine.alive():
                # Another thread restarted while we waited; do not pile a second
                # immediate respawn onto its failure.
                if failures >= self.max_restart_failures:
                    raise ModelNotLoaded(
                        f"the System One decision engine failed to restart "
                        f"{failures} times: {self._last_error}"
                    )
                raise EngineError(
                    f"the System One decision engine failed to restart: {self._last_error}"
                )
            old_proc = getattr(self.engine, "proc", None)
            aborted = threading.Event()
            done = threading.Event()
            guard = threading.Lock()

            def abort_if_needed():
                with guard:
                    if done.is_set():
                        return
                    aborted.set()
                    self._abort_current_start()

            with self._state_lock:
                self._restarting = True
                self._restart_deadline = time.monotonic() + self.start_timeout_s
            try:
                # A real StrataEngine owns the start deadline inside restart(), started after
                # the old process is gone and wait_gpu_release finished (launch->READY only).
                try:
                    params = inspect.signature(self.engine.restart).parameters
                    engine_times_restart = "start_timeout_s" in params
                except (TypeError, ValueError):
                    engine_times_restart = False
                fallback_timer = None
                if not engine_times_restart:
                    fallback_timer = threading.Timer(self.start_timeout_s, abort_if_needed)
                    fallback_timer.daemon = True
                    fallback_timer.start()
                try:
                    try:
                        # Drop stale INFO so the post-restart check sees only the new engine's line.
                        try:
                            self.engine.info = {}
                        except Exception:
                            pass
                        if engine_times_restart:
                            self.engine.restart(start_timeout_s=self.start_timeout_s)
                        else:
                            self.engine.restart()
                    finally:
                        with guard:
                            done.set()
                        if fallback_timer is not None:
                            fallback_timer.cancel()
                    if aborted.is_set():
                        raise TimeoutError(
                            f"decision engine did not become ready within {self.start_timeout_s:g} s"
                        )
                    # Decision-path protection: the manager lock held here (and the
                    # _restarting gate in score()/failure handlers) prevents a stale
                    # in-flight error from marking this fresh engine ended; verify it is alive.
                    if not self.engine.alive():
                        raise EngineError("the restarted decision engine is not alive")
                    info = self.transport.engine_info()
                    if info.get("decision") != "1" or not decision_protocol_supported(info):
                        raise EngineError(
                            "decision engine INFO after restart is invalid "
                            f"(decision={info.get('decision')!r}, score_v={info.get('score_v')!r}, "
                            f"setscore_v={info.get('setscore_v')!r}; "
                            "need decision=1 with score_v=2 or setscore_v=1)"
                        )
                    new_backend = self.backend_factory(self.transport)
                    self._backend = new_backend
                    self._restart_failures = 0
                    self._backoff_until = 0.0
                    self._last_error = None
                    self._close_proc_pipes(old_proc)
                    return new_backend
                except Exception as exc:
                    if aborted.is_set() and not isinstance(exc, TimeoutError):
                        exc = TimeoutError(
                            f"decision engine did not become ready within {self.start_timeout_s:g} s"
                        )
                    self._stop_engine()
                    self._close_proc_pipes(old_proc)
                    with self._state_lock:
                        closing = self._closing
                    if closing:
                        raise ModelNotLoaded("the System One decision engine is shutting down") from None
                    self._restart_failures += 1
                    self._last_error = f"{type(exc).__name__}: {exc}"
                    if self._restart_failures >= self.max_restart_failures:
                        delay = self._backoff_delay()
                        self._backoff_until = time.monotonic() + delay
                        self._last_error = f"{self._last_error}; backing off {delay:g} s"
                        raise ModelNotLoaded(
                            f"the System One decision engine failed to restart "
                            f"{self._restart_failures} times: {self._last_error}"
                        ) from None
                    raise EngineError(
                        f"the System One decision engine failed to restart: {self._last_error}"
                    ) from None
            finally:
                with self._state_lock:
                    self._restarting = False
                    self._restart_deadline = None
                    self._restart_generation += 1
        finally:
            self._lock.release()

    def _score_call(self, name: str, request):
        backend = self._ensure_backend()
        try:
            return getattr(backend, name)(request)
        except Exception:
            if not self._lock.acquire(timeout=BOOKKEEPING_LOCK_TIMEOUT_S):
                print(f"[tintero] System One: manager lock busy after {BOOKKEEPING_LOCK_TIMEOUT_S:g} s; "
                      f"skipping ended-mark bookkeeping after a failed {name}", flush=True)
                raise
            try:
                with self._state_lock:
                    restarting = self._restarting
                if not restarting and not self.engine.alive():
                    try:
                        self.engine.ended = True
                    except Exception:
                        pass
            finally:
                self._lock.release()
            raise

    def score(self, request):
        return self._score_call("score", request)

    def score_set(self, request):
        return self._score_call("score_set", request)

    @property
    def set_limits(self):
        """SETSCORE limits from the backend that will serve the next set request."""
        return getattr(self._backend, "set_limits", None)

    @property
    def last_timings(self):
        """Timings from the backend that just scored (None if it does not report any)."""
        return getattr(self._backend, "last_timings", None)

    def describe_status(self) -> dict:
        """Describe without restarting; raises while down/restarting/backing off (for /v1/models)."""
        with self._state_lock:
            if self._closing:
                raise ModelNotLoaded("the System One decision engine is shutting down")
            if self._restarting:
                raise ModelNotLoaded("the System One decision engine is restarting")
        if not self.engine.alive():
            raise ModelNotLoaded("the System One decision engine is not running")
        if self._restart_failures >= self.max_restart_failures and time.monotonic() < self._backoff_until:
            raise ModelNotLoaded(
                f"the System One decision engine is backing off after {self._restart_failures} "
                f"failed restart(s): {self._last_error}"
            )
        if self._backend is None:
            raise ModelNotLoaded("the System One decision backend is not available")
        return self._backend.describe()

    def describe(self) -> dict:
        # Request handling calls describe() before score(); make it ensure the engine
        # is restarted on demand just like score() does.
        backend = self._ensure_backend()
        return backend.describe()

    def close(self) -> None:
        """Shutdown: abort any restart/start in progress and end the decision engine."""
        with self._state_lock:
            self._closing = True
        deadline = time.monotonic() + min(self.start_timeout_s, 2.0)
        while True:
            self._abort_current_start()
            with self._state_lock:
                restarting = self._restarting
            if not restarting or time.monotonic() >= deadline:
                break
            time.sleep(0.01)
        try:
            self.engine.close()
        except Exception:
            pass


def load_native_backend_class():
    """Import ``NativeBackend`` lazily; ``None`` when SO-M02b has not landed it."""
    try:
        from serve.systemone.native_backend import NativeBackend
    except ImportError:
        return None
    return NativeBackend
