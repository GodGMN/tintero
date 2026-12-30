"""Cooperative Linux admission for a managed worker.

The operator keeps /run/user/<uid> private and stable while workers run.
A lock covers only cooperating processes in this account and mount namespace.
Direct native launches, other users and containers need external scheduling.
Importing this module creates no files and reserves no resources.
"""
from __future__ import annotations

import os
import stat
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from .calibration import Unavailable, check

_LOCK = "tintero-memory-v1.lock"


class Busy(RuntimeError):
    """Retrying without admission would contend with another managed worker."""


class Unusable(RuntimeError):
    """The host cannot establish exclusion for an explicitly managed launch."""


def runtime_directory() -> Path:
    return Path("/run/user") / str(os.geteuid())


@contextmanager
def claim():
    """Borrow a descriptor for pass_fds. The operator must keep the runtime directory stable."""
    if sys.platform != "linux":
        raise Unusable("memory leases require Linux")
    with ExitStack() as cleanup:
        try:
            import fcntl

            directory = runtime_directory()
            parent = os.open(directory, os.O_DIRECTORY | os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            cleanup.callback(os.close, parent)
            st = os.fstat(parent)
            check(st.st_uid == os.geteuid() and stat.S_IMODE(st.st_mode) == 0o700, "private_runtime")

            # Every cooperating launch by this account uses the same inode, including
            # launches with different budgets or devices. Never unlink the lock.
            flags = os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
            fd = os.open(_LOCK, flags, 0o600, dir_fd=parent)
            cleanup.callback(os.close, fd)
            lock = os.fstat(fd)
            check(stat.S_ISREG(lock.st_mode) and lock.st_nlink == 1 and lock.st_uid == os.geteuid()
                  and stat.S_IMODE(lock.st_mode) == 0o600, "lease_identity")
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise Busy("another managed worker holds the host memory lease") from exc
            check(os.path.samestat(directory.lstat(), st)
                  and os.path.samestat(os.stat(_LOCK, dir_fd=parent, follow_symlinks=False), lock),
                  "lease_changed")
        except (OSError, ValueError, ImportError, NotImplementedError, AttributeError):
            raise Unusable("cannot open the private host memory lease") from None

        # A child inherits the open file description. LOCK_UN would drop its
        # lock too. Close our descriptors and let the last close release it.
        yield fd


@contextmanager
def sealed_catalog(data: bytes):
    """Lend a read-only snapshot of the approved bytes until the caller exits."""
    check(sys.platform == "linux" and all(hasattr(os, name) for name in (
        "memfd_create", "MFD_CLOEXEC", "MFD_ALLOW_SEALING")), "catalog_unsupported")
    with ExitStack() as cleanup:
        try:
            import fcntl

            fd = os.memfd_create("tintero-prefixes", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            cleanup.callback(os.close, fd)
            os.fchmod(fd, 0o600)
            check(os.write(fd, data) == len(data), "catalog_write")
            os.lseek(fd, 0, os.SEEK_SET)
            # Some CPython builds omit the Linux UAPI constants. Seal writes,
            # growth, shrinkage and further changes to the set of seals.
            seals = 8 | 4 | 2 | 1
            fcntl.fcntl(fd, getattr(fcntl, "F_ADD_SEALS", 1024 + 9), seals)
            installed = fcntl.fcntl(fd, getattr(fcntl, "F_GET_SEALS", 1024 + 10))
            check(installed & seals == seals, "catalog_seals")
        except (OSError, ImportError, AttributeError, NotImplementedError):
            # Kernel or sandbox support can differ from the build-time flags.
            raise Unavailable("catalog_unsupported") from None
        yield fd
