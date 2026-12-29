"""Opt-in prefix isolation for a dedicated, authenticated server process."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import stat
from dataclasses import dataclass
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
    mode = env.get("IK2_BATCH_PREFIX", "")
    if mode not in ("", "off", "copy", "share"):
        raise ValueError("invalid IK2_BATCH_PREFIX mode")
    if mode in ("", "off") and any(k.startswith("IK2_BATCH_PREFIX_") for k in env):
        raise ValueError("remove the batch prefix settings or enable an explicit mode")
    if mode in ("copy", "share"):
        if DOMAIN not in env:
            raise ValueError("IK2_BATCH_PREFIX requires TINTERO_WORKER_DOMAIN and exactly one API key per server")
        if backend != "hip" or env.get("TINTERO_PREFIX_PERSIST_DIR"):
            raise ValueError("IK2_BATCH_PREFIX needs a dedicated HIP worker without persistent prefixes")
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
        if env.get("TINTERO_PREFIX_PERSIST_DIR") or (
                env.get("IK2_SLOT_PARK_MIB") not in (None, "", "0") and mode not in ("copy", "share")):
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


def batch_catalog_directory(root: Path, label: str, api_key: str) -> Path:
    """Provision a private namespace for operator-reviewed token lists, before startup."""
    env = {DOMAIN: label}
    configure_prefix_scope(env, [api_key], None, None, "hip")
    return _private_directory(root, "scope-" + env[SCOPE])


def _catalog_identity(path: Path, scope: str):
    # The operator owns the immutable versioned path and its ancestors. Bind
    # metadata as well as content so a file swap invalidates a restart.
    def stamp(s):
        return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns

    if os.name != "posix" or not path.is_absolute():
        raise ValueError("use an absolute, private POSIX batch prefix catalog")
    if path.parent.name != "scope-" + scope or ".." in path.parts:
        raise ValueError("the batch prefix catalog does not belong to this worker")
    try:
        directory = path.parent.lstat()
        if (not stat.S_ISDIR(directory.st_mode) or directory.st_uid != os.geteuid()
                or stat.S_IMODE(directory.st_mode) != 0o700):
            raise ValueError("the batch prefix directory must be private")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW), "rb") as f:
            s = os.fstat(f.fileno())
            if (not stat.S_ISREG(s.st_mode) or s.st_nlink != 1 or s.st_uid != os.geteuid()
                    or stat.S_IMODE(s.st_mode) not in (0o400, 0o600) or not s.st_size):
                raise ValueError("the batch prefix catalog must be a nonempty private file")
            digest = hashlib.sha256()
            remaining = s.st_size
            while remaining:
                block = f.read(min(remaining, 65536))
                if not block:
                    raise ValueError("batch prefix catalog was truncated")
                digest.update(block)
                remaining -= len(block)
            if stamp(s) != stamp(os.fstat(f.fileno())) or stamp(s) != stamp(path.lstat()):
                raise ValueError("batch prefix catalog changed during startup")
            return stamp(s), digest.digest()
    except OSError:
        raise ValueError("cannot read the private batch prefix catalog") from None


@dataclass(frozen=True, repr=False)
class BatchGrant:
    """Bind the HTTP process once. A child restart cannot choose another catalog or mode."""

    scope: str
    path: Path
    catalog: tuple
    mode: str
    slots: int
    host: int
    device: int
    ttl: int

    @classmethod
    def bind(cls, env, previous):
        env = os.environ if env is None else env
        mode = env.get("IK2_BATCH_PREFIX", "")
        if mode in ("", "off") and previous is None:
            return None

        def number(name, default=""):
            text = env.get(name, default)
            if not isinstance(text, str) or not text.isascii() or not text.isdecimal() or len(text) > 20:
                raise ValueError(f"invalid {name} for approved batch prefixes")
            return int(text)

        worker = WorkerEnvironment.bound(env, None)
        if worker is None:
            raise ValueError("the approved batch worker requires an authenticated domain")
        scope = worker.scope
        if (mode not in ("copy", "share") or not isinstance(scope, str) or len(scope) != 64
                or any(c not in "0123456789abcdef" for c in scope)
                or env.get("TINTERO_PREFIX_PERSIST_DIR") or env.get("IK2_SLOT_DISK_MIB") not in (None, "", "0")
                or env.get("IK2_BATCH_PREFIX_POLICY", "lru") != "lru"):
            raise ValueError("the approved batch worker needs a fixed mode, scope and policy")
        raw = env.get("IK2_BATCH_PREFIX_FILE")
        if not isinstance(raw, str) or not raw or "\0" in raw:
            raise ValueError("use a private batch prefix catalog")
        path = Path(raw)
        grant = cls(scope, path, _catalog_identity(path, scope), mode, number("IK2_BATCH"),
                    number("IK2_SLOT_PARK_MIB"), number("IK2_BATCH_PREFIX_DEVICE_MIB", "0"),
                    number("IK2_BATCH_PREFIX_TTL", "64"))
        if not (2 <= grant.slots <= 8 and grant.host and 0 < grant.ttl < 2**64):
            raise ValueError("invalid batch prefix capacity or lifetime")
        if "IK2_BATCH_PREFIX_DEVICE_MIB" in env and not grant.device:
            raise ValueError("omit IK2_BATCH_PREFIX_DEVICE_MIB for on-demand pages or set a positive pool size")
        if previous is not None and previous != grant:
            raise ValueError("approved batch configuration changed, restart the entire server")
        return grant

    def confirm(self, env, info, ctx, width, stops):
        # Only the fresh handshake counts. In particular, do this before the
        # monitor combines old and new INFO fields after a reload.
        expected = dict(engine_kind="ik2", kv="fp8", gpus=1, ctx=ctx, cache_slots=self.slots,
                        batch_prefix=self.mode, prefix_policy="lru", prefix_ttl=self.ttl,
                        slot_park_mib=self.host, prefix_device_mib=self.device)
        if (ctx <= 0 or ctx % 2048 or width != self.slots or not stops or not expected.items() <= info.items()
                or any(info.get(k, 0) != 0 for k in ("dflash", "mtp", "live_lora", "ablate"))):
            raise ValueError("engine did not confirm the requested batch prefix policy")
        self.bind(env, self)
