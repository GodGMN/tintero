"""Read the launch facts and produce a forecast without controlling the worker."""
from __future__ import annotations

import contextlib
import json
import os
import stat
import time
from pathlib import Path

from .calibration import Unavailable, check
from .policy import trace
from .profile import Profile

# Bad input or missing facts make a profile ineligible. Never log exception
# text from parsers or filenames, which may contain sensitive input.
INVALID = (OSError, ValueError, TypeError, KeyError, AttributeError, IndexError, ArithmeticError, RuntimeError)


def reason(error):
    return str(error) if isinstance(error, Unavailable) else "unavailable"


def micros(start):
    return (time.monotonic_ns() - start) // 1000


def check_catalog(path: Path, scope: str) -> None:
    """Check the operator-provisioned parent before reading any live catalog."""
    check(os.name == "posix" and path.is_absolute() and ".." not in path.parts
          and path.parent.name == "scope-" + scope, "catalog_domain")
    directory = path.parent.lstat()
    check(stat.S_ISDIR(directory.st_mode) and directory.st_uid == os.geteuid()
          and stat.S_IMODE(directory.st_mode) == 0o700, "catalog_permissions")
    check(stat.S_IMODE(path.lstat().st_mode) in (0o400, 0o600), "private_permissions")


class Forecast:
    """Common profile and diagnostic receipt. This class has no authority over a child."""

    def __init__(self, cfg: dict, *, authenticated: bool, worker_scope: str | None = None):
        self.last = None
        self.disabled = None
        start = time.monotonic_ns()
        try:
            # Capture only the scope already derived for this authorized child.
            # A request or a relaunch cannot substitute another valid-looking scope.
            check(authenticated is True and isinstance(worker_scope, str) and len(worker_scope) == 64,
                  "worker_scope")
            policy = cfg.get("memory_policy")
            if isinstance(policy, dict) and isinstance(policy.get("catalog"), str):
                check_catalog(Path(policy["catalog"]), worker_scope)
            self.profile = Profile.load(cfg, authenticated=authenticated, worker_scope=worker_scope)
        except INVALID as exc:
            self.disabled = reason(exc)
        self.setup_us = micros(start)

    def record(self):
        self.last = {"version": 1, "mode": self.mode, "applied": None, "setup_us": self.setup_us,
                     "reason": self.disabled, "trace": None, "attempts": 0, "claimed": False,
                     "plan_us": 0, "confirm_us": 0}

    def publish(self):
        with contextlib.suppress(OSError, ValueError):
            print("[tintero] memory " + json.dumps(self.last, sort_keys=True, separators=(",", ":")), flush=True)

    def check_grant(self):
        if self.profile.catalog is not None:
            check_catalog(self.profile.catalog, self.profile.worker_scope)


class Observer(Forecast):
    mode = "shadow"

    def observe(self, spawn):
        self.record()
        if not self.disabled:
            started = time.monotonic_ns()
            try:
                self.check_grant()
                self.last["trace"] = trace(self.profile.prepare(spawn))
                self.last["reason"] = "shadow"
            except INVALID as exc:
                self.last["reason"] = reason(exc)
            self.last["plan_us"] = micros(started)
        self.publish()
