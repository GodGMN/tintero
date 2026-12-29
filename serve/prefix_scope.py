"""Opt-in prefix isolation for a dedicated, authenticated server process."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from pathlib import Path

DOMAIN = "TINTERO_WORKER_DOMAIN"
SCOPE = "TINTERO_PREFIX_SCOPE"


def _credential_in_env(env):
    return any(name.upper() in {"TINTERO_API_KEY", "MAYA_API_KEY", "STRATA_API_KEY"} for name in env)


def single_key(value):
    """Use exactly one HTTP credential. Never coerce malformed JSON values."""
    if isinstance(value, list) and len(value) == 1:
        key = value[0]
    elif isinstance(value, str) and "," not in value:
        key = value
    else:
        return None
    if isinstance(key, str) and key and key.isascii() and key.isprintable() and key == key.strip():
        return key
    return None


def _private_directory(root: Path, name: str) -> Path:
    # The administrator controls the parent path. Refuse links at both directory
    # boundaries. The native store performs its own ownership check and locking.
    if os.name != "posix" or not root.is_absolute():
        raise ValueError("scoped persistence needs an absolute, private POSIX directory")
    try:
        for path in (root, root / name):
            if path != root:
                path.mkdir(mode=0o700, exist_ok=True)
            st = path.lstat()
            if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.geteuid() or stat.S_IMODE(st.st_mode) != 0o700:
                raise ValueError("scoped prefix directories must be private and owned by this account")
    except OSError:
        # Standalone launchers may render a traceback. Omit private paths.
        raise ValueError("cannot open the private prefix directory") from None
    return root / name


class WorkerEnvironment(dict):
    """Parent-only binding. It must not be another environment variable."""

    def __init__(self, env, key):
        super().__init__(env)
        self.scope = env[SCOPE]
        self._tag = self._identity(key)
        self._storage = self._settings()

    def _settings(self):
        names = ("TINTERO_PREFIX_PERSIST_DIR", "IK2_SLOT_DISK_MIB", "IK2_SLOT_PARK_MIB", "IK2_BATCH")
        return tuple(self.get(k) for k in names)

    def _identity(self, key):
        return hmac.digest(key.encode(), b"tintero-http-v1\0" + self.scope.encode(), "sha256")

    def accepts(self, key):
        return isinstance(key, str) and hmac.compare_digest(self._tag, self._identity(key))

    @classmethod
    def bound(cls, env, previous):
        if env is None:
            env = os.environ
        if previous is not None and env is not previous:
            raise ValueError("the worker identity is fixed until the entire server restarts")
        if DOMAIN not in env and not isinstance(env, cls):
            return None
        if not isinstance(env, cls) or env.get(DOMAIN) != "bound" or env.get(SCOPE) != env.scope:
            raise ValueError("the worker scope must be bound by the authenticated launcher")
        if env._settings() != env._storage or _credential_in_env(env):
            raise ValueError("worker storage and credentials must remain fixed until the server restarts")
        return env


def vision_config(config, env):
    """Keep the per-directory projection lock, byte limit and evictions inside one worker."""
    worker = WorkerEnvironment.bound(env, None)
    if worker is None or not isinstance(config, dict) or not config.get("max_bytes"):
        return config
    root = config.get("directory")
    if not isinstance(root, str) or not root:
        raise ValueError("scoped vision cache needs a bound worker and a private directory")
    directory = _private_directory(Path(root), "vision-" + worker.scope)
    return {**config, "directory": str(directory)}


def configure_prefix_scope(env: dict, keys: list[str], tokenizer, template, backend: str) -> None:
    """Bind all slots of this worker at startup, before any engine or cache opens.

    Never take a scope from the request. A worker cannot mix identities because
    it also has resident snapshots and frontend caches outside the disk store.
    """
    if DOMAIN not in env:
        return
    scope = env[DOMAIN]
    if SCOPE in env:
        raise ValueError("the dedicated worker sets its own TINTERO_PREFIX_SCOPE")
    if _credential_in_env(env):
        raise ValueError("a dedicated worker requires its API key in the server config only")
    if (not isinstance(scope, str) or not scope or not scope.isprintable() or scope != scope.strip()
            or not isinstance(keys, list) or single_key(keys) is None):
        raise ValueError("TINTERO_WORKER_DOMAIN requires a nonempty label and exactly one API key per server")
    if env.get("IK2_SLOT_DISK_MIB") not in (None, "", "0"):
        raise ValueError("scoped workers cannot use the unpartitioned slot disk store")
    if env.get("IK2_BATCH", "1") != "1":
        if env.get("TINTERO_PREFIX_PERSIST_DIR") or env.get("IK2_SLOT_PARK_MIB") not in (None, "", "0"):
            raise ValueError("scoped batch workers cannot restore arbitrary conversation prefixes")
    worker = hmac.new(keys[0].encode(), b"tintero-prefix-v1\0" + scope.encode(), hashlib.sha256).hexdigest()
    root = env.get("TINTERO_PREFIX_PERSIST_DIR")
    if root is not None and not isinstance(root, str):
        raise ValueError("invalid persistence directory")
    if root:
        # Keep one disk budget per worker. Invalidate hits independently when
        # the template, tokenizer or backend changes between launches.
        identity = [worker, backend, template.source, tokenizer.pre, tokenizer.tokens,
                    tokenizer.token_types, tokenizer.special_ids, list(tokenizer.ranks.items())]
        profile = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()
        directory = _private_directory(Path(root), "scope-" + worker)
        worker = hashlib.sha256(profile).hexdigest()
        env["TINTERO_PREFIX_PERSIST_DIR"] = str(directory)
    # No partial binding on a failed check. A rejected launch must stop here.
    env[DOMAIN] = "bound"
    env[SCOPE] = worker
