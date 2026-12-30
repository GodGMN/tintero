"""Transport between ``NativeBackend`` and a running ``--decision`` engine (contract v2, frozen).

SO-M02b implements ``NativeBackend(transport)`` on top of this protocol (plus a
standalone stdio transport for its own tests and tools).  SO-M03 implements a
transport over the server's resident engine process, which already
demultiplexes engine output by request id.  Neither side may change this file
without the architect's approval.
"""

from __future__ import annotations

from typing import Iterator, Mapping, Protocol, runtime_checkable


@runtime_checkable
class ScoreTransport(Protocol):
    def engine_info(self) -> Mapping[str, str]:
        """The engine's INFO line as ``key=value`` pairs (must contain ``decision=1`` and ``score_v=2``).

        Values are the literal text after ``=``, as ``str``.  A transport over the
        server's engine object, which stores digit-only INFO values as ``int``,
        must stringify them (``str(v)``)."""

    def next_rid(self) -> str:
        """A fresh request id (decimal digits, ``[0-9]{1,18}``) unique among ALL requests on this engine
        process, ``GEN`` included.  The server's transport draws it from the same counter it uses for
        ``GEN`` rids."""

    def score_lines(self, rid: str, line: str) -> Iterator[str]:
        """Send one ``SCORE`` line and yield the engine's lines for ``rid``, ending with the ``SDONE`` or
        ``SERR`` line (inclusive).  Lines of other request ids are never yielded.

        * Engine death: raise ``OSError`` or ``RuntimeError`` (or end the iterator early); the caller maps
          it to ``engine_error``.
        * Timeout: the transport owns a bound on the whole wait and raises ``TimeoutError`` when it expires
          (``NativeBackend`` maps it to ``engine_error``).  A large SCORE can legitimately take minutes, and
          in phase 1 it may queue behind an active ``GEN``.
        * No cancellation in v2: a caller that gives up leaves the engine to finish; the transport must
          drain and discard that rid's remaining lines up to its ``SDONE``/``SERR``.
        * Serialization: concurrent calls must be safe.  Writes to the engine are serialized (one whole
          line at a time, like the server's stdin lock for ``GEN``); the engine runs one SCORE at a time in
          phase 1, so a transport may simply hold a lock for the whole call."""
