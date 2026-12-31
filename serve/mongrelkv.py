"""Mindfall MongrelKV (MKKV v1/v2 sparse global-only KV, MHSP v1/v2 Qwen4 hybrid state,
and CHSP v1/v2 fail-closed validation) integration for Tintero's HTTP server (`serve/server.py`).

Consumes the canonical `mongrelkv` Python SDK directly (zero duplicated wire codec code) and
enforces `spec/SECURITY.md` fail-closed confinement, closed-schema duplicate-key-free manifest
parsing, mandatory HMAC/.raw page-digest binding, model-dir base_fingerprint trust boundaries,
normative §5 cache-salt isolation, and architecture gating.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import os
import re
import stat
import struct
import sys
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def _ensure_mongrelkv_importable() -> None:
    try:
        import mongrelkv  # noqa: F401
        return
    except ImportError:
        pass
    candidates: list[Path] = []
    env_dir = os.environ.get("MONGRELKV_PYTHON_DIR", "").strip()
    if env_dir:
        candidates.append(Path(env_dir))
    here = Path(__file__).resolve()
    for parent in here.parents:
        cand = parent / "mongrelkv" / "python"
        if (cand / "mongrelkv" / "__init__.py").is_file():
            candidates.append(cand)
            break
    for cand in candidates:
        s = str(cand)
        if s not in sys.path:
            sys.path.insert(0, s)
        try:
            import mongrelkv  # noqa: F401
            return
        except ImportError:
            continue


_ensure_mongrelkv_importable()

try:
    import mongrelkv as _mk  # type: ignore[import-not-found]
    from mongrelkv import (  # type: ignore[import-not-found]
        BOLT_GLOBAL_HEAD_DIM,
        BOLT_KV_HEADS,
        BOLT_LOCAL_HEAD_DIM,
        MHSP_LAYER_ROW_BYTES,
        MHSP_LAYER_TYPE_GDN,
        MHSP_LAYER_TYPE_MTP,
        MHSP_LAYER_TYPE_QSA,
        MHSP_PRESENCE_CONV,
        MHSP_PRESENCE_GDN,
        MHSP_PRESENCE_INDEXER,
        MHSP_PRESENCE_KV,
        MKKV_HEADER_BYTES,
        MKKV_MAGIC,
        MKKV_MAX_GENERIC_LAYERS,
        MKKV_QUANT_MIXED_V2,
        MKKV_V1_LAYER_DESC_BYTES,
        MKKV_V2_LAYER_DESC_BYTES,
        MKKV_VERSION_V1,
        MKKV_VERSION_V2,
        SCOPE_LAYERS,
        WIRE_ID_TO_SCOPE,
        KvQuantKind,
        MongrelKVError,
        MongrelKVSecurityError,
        Qwen4Header,
        Qwen4LayerRow,
        compute_combined_page_checksum,
        compute_crc32,
        compute_prefix_cache_isolation_salt,
        compute_sha256_hex,
        escape_standard_cache_salt,
        is_global_layer,
        parse_chsp,
        parse_mhsp,
        parse_mkkv,
        parse_strict_json_object,
        verify_manifest_hmac,
    )
    from mongrelkv.mhsp import (  # type: ignore[import-not-found]
        MHSP_LAYER_ROW_FMT,
    )
    from mongrelkv.mkkv import (  # type: ignore[import-not-found]
        MKKV_HEADER_FMT,
        MKKV_V1_LAYER_DESC_FMT,
        MKKV_V2_LAYER_DESC_FMT,
        _expected_mkkv_layer_lengths,
    )
    from mongrelkv.security import (  # type: ignore[import-not-found]
        HYBRID_ENVELOPE_BYTES,
        MAX_DECODED_BYTES,
        MAX_HYBRID_PAGE_BYTES,
        MAX_MONGREL_KV_BLOB_BYTES,
        MHSP_MAGIC,
        HybridEnvelope,
        _checked_hybrid_byte_len,
    )
    MONGRELKV_SDK_AVAILABLE = True
except ImportError as _exc:  # pragma: no cover - surfaced cleanly if SDK unavailable
    _mk = None
    parse_mkkv = None
    parse_mhsp = None
    parse_chsp = None
    parse_strict_json_object = None
    compute_prefix_cache_isolation_salt = None
    escape_standard_cache_salt = None
    MongrelKVError = Exception
    MongrelKVSecurityError = Exception
    verify_manifest_hmac = None
    compute_combined_page_checksum = None
    compute_crc32 = None
    compute_sha256_hex = None
    MONGRELKV_SDK_AVAILABLE = False
    MKKV_MAX_GENERIC_LAYERS = 64
    _SDK_IMPORT_ERROR = str(_exc)


MAX_MANIFEST_BYTES = 4 * 1024 * 1024
DEFAULT_MAX_PAGE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_INLINE_BYTES = 256 * 1024 * 1024
DEFAULT_MAX_STORE_PAGES = 64
DEFAULT_MAX_STORE_BYTES = 512 * 1024 * 1024

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_HEX8_RE = re.compile(r"^[0-9a-f]{8}$")
_SAFE_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")

MONGREL_KV_REQUEST_FIELDS = frozenset({
    "mongrel_kv_page_path",
    "mongrel_kv_page_b64",
    "mongrel_kv_page_id",
    "mongrel_kv_pos_offset",
    "mongrel_kv_tenant_id",
    "mongrel_kv_crc32",
    "mongrel_kv_sha256",
    "mongrel_kv",
})

# Exact closed manifest schema allowlists (spec/SECURITY.md §1.2)
_MANIFEST_ALLOWED_KEYS = frozenset({
    "memory_id", "revision_id", "parent_id", "lineage_id", "principal_scope",
    "policy_generation", "transaction_generation", "valid_from_ts", "valid_to_ts",
    "content_hash", "source_byte_ranges", "tokenizer_fingerprint", "token_ids",
    "byte_token_map", "embedder_fingerprint", "representation_kind", "model_fingerprint",
    "adapter_fingerprint", "layer_set", "shape", "dtype", "quantization",
    "position_contract", "payload_reference", "checksum", "manifest_hmac_hex",
    "manifest_schema", "ordered_revisions", "prefix_token_sha256", "n_pos", "tmax",
    "enable_thinking", "separator", "family", "question_sha256", "system_prompt_sha256",
    "chunk_spans", "rank0_chunk_id", "chunk_layout_unknown", "constituent_memory_ids",
    "captured_token_origin", "base_fingerprint",
})
_BASE_FP_ALLOWED_KEYS = frozenset({
    "schema", "base_model_name_or_path", "vo_basis_sha256", "is_oscar_rv_folded",
    "rotation_kind", "rotation_layers", "rotation_sha256",
})
_ORDERED_REV_ALLOWED_KEYS = frozenset({
    "memory_id", "revision_id", "lineage_id", "content_hash",
    "valid_from_ts", "valid_to_ts", "repo_id",
})
_CHUNK_SPAN_ALLOWED_KEYS = frozenset({"id", "start", "end"})

_THINKING_BUDGET_KEYS = (
    "reasoning_budget_tokens",
    "reasoning_budget",
    "thinking_token_budget",
    "thinking_budget",
    "thinking_budget_tokens",
    "reasoning_max_tokens",
    "max_thinking_tokens",
)


class MongrelKVRequestError(ValueError):
    """Fail-closed validation error mapped to HTTP 400 with stable error code."""

    def __init__(self, code: str, message: str, status_code: int = 400):
        super().__init__(message)
        self.code = code
        self.message = message
        self.status_code = status_code

    def to_error_body(self, *, anthropic: bool = False) -> dict[str, Any]:
        if anthropic:
            return {
                "type": "error",
                "error": {
                    "type": "invalid_request_error",
                    "code": self.code,
                    "message": self.message,
                },
            }
        return {
            "error": {
                "type": "invalid_request_error",
                "code": self.code,
                "message": self.message,
            }
        }


@dataclass
class MongrelKVPolicy:
    allowed_dirs: list[str] = field(default_factory=list)
    allow_inline: bool = False
    max_inline_bytes: int = DEFAULT_MAX_INLINE_BYTES
    max_page_bytes: int = DEFAULT_MAX_PAGE_BYTES
    max_store_pages: int = DEFAULT_MAX_STORE_PAGES
    max_store_bytes: int = DEFAULT_MAX_STORE_BYTES

    hmac_key: bytes | None = None
    hmac_key_file: str | None = None
    require_hmac: bool = False

    require_system_prompt_sha256: bool = False
    expected_system_prompt_sha256: str | None = None

    require_base_fingerprint: bool = False
    expected_base_fingerprint: str | None = None

    check_is_oscar_rv_folded: bool = False
    expected_is_oscar_rv_folded: bool = False

    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None

    # Opt-in immutable disk page cache (disabled by default for TOCTOU safety).
    immutable_page_cache: bool = False
    max_path_cache_entries: int = 64
    max_path_cache_bytes: int = 512 * 1024 * 1024

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs) or self.allow_inline

    @property
    def manifest_required(self) -> bool:
        return bool(
            self.require_hmac
            or self.hmac_key is not None
            or self.require_system_prompt_sha256
            or self.expected_system_prompt_sha256
            or self.require_base_fingerprint
            or self.expected_base_fingerprint
            or self.check_is_oscar_rv_folded
        )

    def to_engine_args(self) -> list[str]:
        """CLI flags forwarded to native `tintero` and `tintero-glimmer` subprocesses."""
        if not self.enabled:
            return []
        args: list[str] = []
        for d in self.allowed_dirs:
            args.extend(["--enable-mongrel-kv-dir", d])
        if self.allow_inline:
            args.append("--mongrel-kv-allow-inline")
        if self.max_inline_bytes != DEFAULT_MAX_INLINE_BYTES:
            args.extend(["--mongrel-kv-max-inline-bytes", str(self.max_inline_bytes)])
        if self.max_page_bytes != DEFAULT_MAX_PAGE_BYTES:
            args.extend(["--mongrel-kv-max-page-bytes", str(self.max_page_bytes)])
        if self.hmac_key_file:
            args.extend(["--mongrel-kv-hmac-key-file", self.hmac_key_file])
        elif self.require_hmac:
            args.append("--mongrel-kv-require-hmac")
        if self.require_system_prompt_sha256:
            args.append("--mongrel-kv-require-system-prompt-sha256")
        if self.expected_system_prompt_sha256:
            args.extend(["--mongrel-kv-system-prompt-sha256", self.expected_system_prompt_sha256])
        if self.require_base_fingerprint:
            args.append("--mongrel-kv-require-base-fingerprint")
        if self.expected_base_fingerprint:
            args.extend(["--mongrel-kv-base-fingerprint", self.expected_base_fingerprint])
        if self.check_is_oscar_rv_folded:
            args.extend(["--mongrel-kv-expect-oscar-rv-folded", "1" if self.expected_is_oscar_rv_folded else "0"])
        if self.expected_model_fingerprint:
            args.extend(["--mongrel-kv-model-fingerprint", self.expected_model_fingerprint])
        if self.expected_tokenizer_fingerprint:
            args.extend(["--mongrel-kv-tokenizer-fingerprint", self.expected_tokenizer_fingerprint])
        if self.expected_adapter_fingerprint:
            args.extend(["--mongrel-kv-adapter-fingerprint", self.expected_adapter_fingerprint])
        if self.immutable_page_cache:
            args.append("--mongrel-kv-immutable-page-cache")
        return args


@dataclass
class PreparedMongrelKVRequest:
    fmt: str                              # "mkkv" | "mhsp"
    is_inline: bool
    page_path: str | None
    inline_b64: str | None
    pos_offset: int
    tenant_id: str
    sha256_hex: str
    crc32: int
    isolation_salt: str
    system_prompt_sha256: str
    vo_basis_sha256: str
    captured_token_origin: int
    n_tokens: int = 0

    def engine_gen_keys(self) -> list[str]:
        """Validated single-token `key=value` options for Tintero's `GEN` wire protocol."""
        out: list[str] = []
        if self.is_inline:
            if not self.inline_b64:
                raise MongrelKVRequestError("invalid_request", "missing inline base64 payload")
            out.append(f"mongrel_kv_b64={self.inline_b64}")
        else:
            if not self.page_path:
                raise MongrelKVRequestError("invalid_request", "missing page_path")
            out.append(f"mongrel_kv_path={self.page_path}")
        if self.pos_offset:
            out.append(f"mongrel_kv_pos_offset={self.pos_offset}")
        if self.tenant_id:
            out.append(f"mongrel_kv_tenant={self.tenant_id}")
        out.append(f"mongrel_kv_crc32={self.crc32:08x}")
        out.append(f"mongrel_kv_sha256={self.sha256_hex}")
        out.append(f"cache_salt={self.isolation_salt}")
        for tok in out:
            if any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in tok):
                raise MongrelKVRequestError(
                    "security_violation",
                    "MongrelKV GEN protocol token contains forbidden whitespace or control character",
                )
        return out


def has_mongrel_kv_fields(req: dict[str, Any] | None) -> bool:
    """O(1) fast path: returns False when no MongrelKV request keys are present."""
    if not isinstance(req, dict):
        return False
    for k in MONGREL_KV_REQUEST_FIELDS:
        if k in req and req[k] is not None:
            return True
    return False


def _norm_hex64(value: Any, label: str, code: str = "security_violation") -> str:
    if not isinstance(value, str):
        raise MongrelKVRequestError(code, f"{label} must be a 64-character hex string")
    s = value.strip().lower()
    if not _HEX64_RE.fullmatch(s):
        raise MongrelKVRequestError(code, f"invalid {label} (expected 64 lowercase hex chars)")
    return s


def _norm_crc32(value: Any) -> int:
    if isinstance(value, bool):
        raise MongrelKVRequestError("invalid_request", "mongrel_kv_crc32 must be an integer or 8-hex string")
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return value
        raise MongrelKVRequestError("invalid_request", "mongrel_kv_crc32 out of uint32 range")
    if isinstance(value, str):
        s = value.strip().lower()
        if s.startswith("0x"):
            s = s[2:]
        if _HEX8_RE.fullmatch(s):
            return int(s, 16)
    raise MongrelKVRequestError("invalid_request", "invalid mongrel_kv_crc32 (expected uint32 or 8-hex string)")


def _norm_id(value: Any, label: str) -> str:
    if not isinstance(value, str) or not _SAFE_ID_RE.fullmatch(value):
        raise MongrelKVRequestError("invalid_request", f"invalid {label}")
    return value


def _check_no_control_or_ws(s: str, label: str) -> None:
    if "\x00" in s or any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in s):
        raise MongrelKVRequestError(
            "security_violation",
            f"{label} contains forbidden whitespace or control characters",
        )


def _parse_strict_json_object(raw: bytes, label: str = "JSON") -> dict[str, Any]:
    """Delegate strict duplicate-key-rejecting JSON parsing directly to canonical `mongrelkv`."""
    if parse_strict_json_object is None:
        raise MongrelKVRequestError("disabled", "canonical mongrelkv SDK unavailable")
    try:
        return dict(parse_strict_json_object(raw))
    except Exception as exc:
        raise MongrelKVRequestError("security_violation", f"malformed {label}: {exc}") from None


def _read_regular_file_nofollow(path: Path, max_bytes: int, label: str, *, check_mode_0600: bool = False) -> bytes:
    """Descriptor-pinned O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC + fstat(S_ISREG) single read."""
    flags = os.O_RDONLY
    for attr in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, attr, 0)
    try:
        fd = os.open(str(path), flags)
    except OSError as exc:
        raise MongrelKVRequestError("security_violation", f"cannot open {label}: {exc.strerror}") from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError("security_violation", f"{label} is not a regular file (FIFO/device/dir rejected)")
        if check_mode_0600 and os.name == "posix" and (st.st_mode & 0o077) != 0:
            raise MongrelKVRequestError("security_violation", f"{label} must not be group/world-readable (chmod 0600)")
        if st.st_size > max_bytes:
            raise MongrelKVRequestError("capacity_exceeded", f"{label} exceeds maximum byte limit ({max_bytes})")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(fd, 65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise MongrelKVRequestError("capacity_exceeded", f"{label} exceeds maximum byte limit ({max_bytes})")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _split_confined_rel_path(rel_path: str) -> list[str]:
    if not isinstance(rel_path, str) or not rel_path:
        raise MongrelKVRequestError("security_violation", "empty MongrelKV page path")
    _check_no_control_or_ws(rel_path, "MongrelKV page path")
    if rel_path.startswith("/") or rel_path.startswith("\\") or "\\" in rel_path:
        raise MongrelKVRequestError("security_violation", "MongrelKV path must be relative with '/' separators")
    if len(rel_path) >= 2 and rel_path[1] == ":":
        raise MongrelKVRequestError("security_violation", "drive-letter paths rejected")
    parts = rel_path.split("/")
    for part in parts:
        if not part or part in (".", ".."):
            raise MongrelKVRequestError("security_violation", "MongrelKV path traversal or empty component rejected")
    return parts


def _open_confined_parent_dirfd(allowed_dir: str, rel_path: str, *, missing_ok: bool = False) -> tuple[int, str] | None:
    """Reject symlink allowlist roots and walk relative components via openat(O_NOFOLLOW|O_DIRECTORY|O_CLOEXEC)."""
    parts = _split_confined_rel_path(rel_path)
    try:
        st_root = os.lstat(allowed_dir)
    except OSError as exc:
        raise MongrelKVRequestError("security_violation", f"allowed MongrelKV dir unavailable: {exc.strerror}") from None
    if stat.S_ISLNK(st_root.st_mode) or not stat.S_ISDIR(st_root.st_mode):
        raise MongrelKVRequestError("security_violation", "allowed MongrelKV dir must be a real non-symlink directory")
    step_dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        cur_fd = os.open(allowed_dir, step_dir_flags)
    except OSError as exc:
        raise MongrelKVRequestError("security_violation", f"cannot open allowed dir: {exc.strerror}") from None

    try:
        for comp in parts[:-1]:
            try:
                nxt_fd = os.open(comp, step_dir_flags, dir_fd=cur_fd)
            except FileNotFoundError:
                os.close(cur_fd)
                cur_fd = -1
                if missing_ok:
                    return None
                raise MongrelKVRequestError("io_error", f"path component not found: {rel_path}") from None
            except OSError as exc:
                os.close(cur_fd)
                cur_fd = -1
                raise MongrelKVRequestError(
                    "security_violation", f"intermediate path component rejected ({exc.strerror})"
                ) from None
            os.close(cur_fd)
            cur_fd = nxt_fd
        return cur_fd, parts[-1]
    except Exception:
        if cur_fd >= 0:
            try:
                os.close(cur_fd)
            except OSError:
                pass
        raise


def _read_confined_leaf_fd(dir_fd: int, leaf: str, max_bytes: int, *, missing_ok: bool = False) -> bytes | None:
    leaf_flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    try:
        leaf_fd = os.open(leaf, leaf_flags, dir_fd=dir_fd)
    except FileNotFoundError:
        if missing_ok:
            return None
        raise MongrelKVRequestError("io_error", f"MongrelKV file not found: {leaf}") from None
    except OSError as exc:
        raise MongrelKVRequestError("security_violation", f"confined file open rejected ({exc.strerror})") from None

    try:
        st = os.fstat(leaf_fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError(
                "security_violation", "MongrelKV target is not a regular file (FIFO/device/dir rejected)"
            )
        if st.st_size > max_bytes:
            raise MongrelKVRequestError("capacity_exceeded", f"MongrelKV file exceeds limit ({max_bytes} bytes)")
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = os.read(leaf_fd, 65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise MongrelKVRequestError("capacity_exceeded", f"MongrelKV file exceeds limit ({max_bytes} bytes)")
            chunks.append(buf)
        return b"".join(chunks)
    finally:
        os.close(leaf_fd)


def read_confined_file(allowed_dir: str, rel_path: str, max_bytes: int, *, missing_ok: bool = False) -> bytes | None:
    """Component-wise openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + fstat(S_ISREG) single read."""
    opened = _open_confined_parent_dirfd(allowed_dir, rel_path, missing_ok=missing_ok)
    if opened is None:
        return None
    dir_fd, leaf = opened
    try:
        return _read_confined_leaf_fd(dir_fd, leaf, max_bytes, missing_ok=missing_ok)
    finally:
        os.close(dir_fd)


def read_confined_bundle(
    allowed_dir: str, rel_path: str, max_page_bytes: int, *, missing_ok: bool = False
) -> tuple[bytes, bytes | None, bytes | None] | None:
    """Read page + sibling .manifest.json + sibling .raw from ONE pinned parent dirfd (TOCTOU-free)."""
    opened = _open_confined_parent_dirfd(allowed_dir, rel_path, missing_ok=missing_ok)
    if opened is None:
        return None
    dir_fd, leaf = opened
    try:
        page_bytes = _read_confined_leaf_fd(dir_fd, leaf, max_page_bytes, missing_ok=missing_ok)
        if page_bytes is None:
            return None
        stem = _strip_ext(leaf)
        manifest_bytes = _read_confined_leaf_fd(dir_fd, stem + ".manifest.json", MAX_MANIFEST_BYTES, missing_ok=True)
        if manifest_bytes is None and stem != leaf:
            manifest_bytes = _read_confined_leaf_fd(dir_fd, leaf + ".manifest.json", MAX_MANIFEST_BYTES, missing_ok=True)
        raw_bytes = _read_confined_leaf_fd(dir_fd, stem + ".raw", max_page_bytes, missing_ok=True)
        return page_bytes, manifest_bytes, raw_bytes
    finally:
        os.close(dir_fd)


def load_hmac_key_file(path: str) -> bytes:
    """Load HMAC key from a chmod-0600 regular file (O_NOFOLLOW|O_NONBLOCK|O_CLOEXEC)."""
    raw = _read_regular_file_nofollow(Path(path), 65536, "HMAC key file", check_mode_0600=True)
    key = raw.rstrip(b"\r\n")
    if not key:
        raise MongrelKVRequestError("security_violation", "HMAC key file is empty")
    return key


def _validate_base_fingerprint_obj(obj: Any, *, require_schema: bool) -> tuple[str, bool, bool]:
    if not isinstance(obj, dict):
        raise MongrelKVRequestError("security_violation", "base_fingerprint must be a JSON object")
    unknown = set(obj.keys()) - _BASE_FP_ALLOWED_KEYS
    if unknown:
        raise MongrelKVRequestError(
            "security_violation", f"base_fingerprint contains unknown field(s): {sorted(unknown)}"
        )
    schema = obj.get("schema")
    valid_schemas = getattr(_mk, "SUPPORTED_BASE_FINGERPRINT_SCHEMAS",
                            ("mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"))
    if schema is not None:
        if not isinstance(schema, str) or schema not in valid_schemas:
            raise MongrelKVRequestError("security_violation", "invalid base_fingerprint.schema")
    elif require_schema:
        raise MongrelKVRequestError("security_violation", "base_fingerprint missing required schema")

    vo = ""
    if "vo_basis_sha256" in obj and obj["vo_basis_sha256"] is not None:
        vo = _norm_hex64(obj["vo_basis_sha256"], "base_fingerprint.vo_basis_sha256")
    elif require_schema:
        raise MongrelKVRequestError("security_violation", "base_fingerprint missing required vo_basis_sha256")

    has_folded = False
    folded = False
    if "is_oscar_rv_folded" in obj and obj["is_oscar_rv_folded"] is not None:
        val = obj["is_oscar_rv_folded"]
        if not isinstance(val, bool):
            raise MongrelKVRequestError("security_violation", "base_fingerprint.is_oscar_rv_folded must be a boolean")
        has_folded = True
        folded = val
    elif require_schema:
        raise MongrelKVRequestError("security_violation", "base_fingerprint missing required is_oscar_rv_folded")

    if "rotation_layers" in obj and obj["rotation_layers"] is not None:
        rl = obj["rotation_layers"]
        if not isinstance(rl, list) or any(type(x) is not int for x in rl):
            raise MongrelKVRequestError("security_violation", "base_fingerprint.rotation_layers must be an int list")
    return vo, has_folded, folded


def apply_model_dir_base_fingerprint(model_dir: str | Path, policy: MongrelKVPolicy) -> bool:
    """Load authoritative `mindfall_base_fingerprint.json` ONLY from the trusted serving model directory
    (never from untrusted page directories; per spec/SECURITY.md §2.2).
    Returns True if a file was found and applied, False if absent. Raises MongrelKVRequestError on invalid/conflict."""
    p = Path(model_dir) / "mindfall_base_fingerprint.json"
    if not p.exists() and not p.is_symlink():
        return False
    raw = _read_regular_file_nofollow(p, MAX_MANIFEST_BYTES, "model_dir mindfall_base_fingerprint.json")
    obj = _parse_strict_json_object(raw, "model_dir mindfall_base_fingerprint.json")
    vo, has_folded, folded = _validate_base_fingerprint_obj(obj, require_schema=True)
    if policy.expected_base_fingerprint:
        want = _norm_hex64(policy.expected_base_fingerprint, "policy.expected_base_fingerprint")
        if not hmac.compare_digest(want, vo):
            raise MongrelKVRequestError(
                "security_violation",
                "model_dir mindfall_base_fingerprint.json conflicts with --mongrel-kv-base-fingerprint",
            )
    else:
        policy.expected_base_fingerprint = vo
    policy.require_base_fingerprint = True
    if has_folded:
        if policy.check_is_oscar_rv_folded and policy.expected_is_oscar_rv_folded != folded:
            raise MongrelKVRequestError(
                "security_violation",
                "model_dir mindfall_base_fingerprint.json conflicts with --mongrel-kv-expect-oscar-rv-folded",
            )
        policy.check_is_oscar_rv_folded = True
        policy.expected_is_oscar_rv_folded = folded
    return True


def _validate_closed_manifest_schema(mobj: dict[str, Any]) -> None:
    unknown = set(mobj.keys()) - _MANIFEST_ALLOWED_KEYS
    if unknown:
        raise MongrelKVRequestError(
            "security_violation",
            f"manifest contains unknown / unsigned top-level field(s): {sorted(unknown)}",
        )
    revs = mobj.get("ordered_revisions")
    if revs is not None:
        if not isinstance(revs, list):
            raise MongrelKVRequestError("security_violation", "manifest.ordered_revisions must be a list")
        for item in revs:
            if not isinstance(item, dict):
                raise MongrelKVRequestError("security_violation", "manifest.ordered_revisions entries must be objects")
            bad = set(item.keys()) - _ORDERED_REV_ALLOWED_KEYS
            if bad:
                raise MongrelKVRequestError(
                    "security_violation", f"manifest.ordered_revisions unknown field(s): {sorted(bad)}"
                )
    spans = mobj.get("chunk_spans")
    if spans is not None:
        if not isinstance(spans, list):
            raise MongrelKVRequestError("security_violation", "manifest.chunk_spans must be a list")
        for item in spans:
            if not isinstance(item, dict):
                raise MongrelKVRequestError("security_violation", "manifest.chunk_spans entries must be objects")
            bad = set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS
            if bad:
                raise MongrelKVRequestError(
                    "security_violation", f"manifest.chunk_spans unknown field(s): {sorted(bad)}"
                )


def compute_cache_salt(
    tenant_id: str,
    pos_offset: int,
    system_prompt_sha256: str,
    vo_basis_sha256: str,
    page_sha256_list: list[str],
) -> str:
    """Delegate normative spec/SECURITY.md §5 isolation salt directly to canonical `mongrelkv`."""
    if compute_prefix_cache_isolation_salt is None:
        raise MongrelKVRequestError("disabled", "canonical mongrelkv SDK unavailable")
    if isinstance(pos_offset, bool) or not isinstance(pos_offset, int) or not (0 <= pos_offset <= 0xFFFFFFFF):
        raise MongrelKVRequestError("invalid_request", "pos_offset must be uint32")
    try:
        return compute_prefix_cache_isolation_salt(
            tenant_id=tenant_id,
            pos_offset=pos_offset,
            system_prompt_sha256=system_prompt_sha256,
            base_fingerprint=vo_basis_sha256,
            page_sha256s=page_sha256_list,
        )
    except Exception as exc:
        raise MongrelKVRequestError("security_violation", f"invalid cache salt inputs: {exc}") from None


def escape_untrusted_cache_salt(salt: str | None) -> str | None:
    """Delegate standard `mongrelkv:` cache-salt escaping directly to canonical `mongrelkv`."""
    if not salt:
        return salt
    if escape_standard_cache_salt is not None:
        return escape_standard_cache_salt(salt)
    if salt.startswith("mongrelkv:"):
        return "standard:" + salt
    return salt


def _extract_effective_system_prompt(req: dict[str, Any], endpoint: str) -> str | None:
    """Extract effective request system prompt strictly per endpoint (fail closed on non-text blocks).
    Returns None for `/v1/completions` (no system prompt boundary)."""
    if endpoint == "completions":
        return None
    if endpoint == "anthropic":
        sys_val = req.get("system")
        if sys_val is None:
            return ""
        if isinstance(sys_val, str):
            return sys_val
        if isinstance(sys_val, list):
            parts: list[str] = []
            for blk in sys_val:
                if not isinstance(blk, dict) or blk.get("type") != "text" or not isinstance(blk.get("text"), str):
                    raise MongrelKVRequestError(
                        "security_violation", "non-text Anthropic system block rejected under MongrelKV"
                    )
                parts.append(blk["text"])
            return "".join(parts)
        raise MongrelKVRequestError("security_violation", "invalid Anthropic system prompt shape")
    if endpoint == "responses":
        instr = req.get("instructions")
        if instr is not None and not isinstance(instr, str):
            raise MongrelKVRequestError("security_violation", "Responses instructions must be a string")
        sys_parts: list[str] = [instr] if isinstance(instr, str) and instr else []
        inp = req.get("input")
        if isinstance(inp, list):
            for item in inp:
                if isinstance(item, dict) and item.get("role") in ("system", "developer"):
                    c = item.get("content")
                    if isinstance(c, str):
                        sys_parts.append(c)
                    elif isinstance(c, list):
                        for blk in c:
                            if (not isinstance(blk, dict)
                                    or blk.get("type") not in ("input_text", "text")
                                    or not isinstance(blk.get("text"), str)):
                                raise MongrelKVRequestError(
                                    "security_violation", "non-text system block in Responses input rejected"
                                )
                            sys_parts.append(blk["text"])
                    else:
                        raise MongrelKVRequestError("security_violation", "invalid system content in Responses input")
        return "\n\n".join(sys_parts)
    # Default: OpenAI /v1/chat/completions
    msgs = req.get("messages")
    if not isinstance(msgs, list):
        return ""
    sys_parts = []
    for m in msgs:
        if isinstance(m, dict) and m.get("role") in ("system", "developer"):
            c = m.get("content")
            if isinstance(c, str):
                sys_parts.append(c)
            elif isinstance(c, list):
                for blk in c:
                    if not isinstance(blk, dict) or blk.get("type") != "text" or not isinstance(blk.get("text"), str):
                        raise MongrelKVRequestError(
                            "security_violation", "non-text system message block rejected under MongrelKV"
                        )
                    sys_parts.append(blk["text"])
            elif c is not None:
                raise MongrelKVRequestError("security_violation", "invalid system message content")
    return "\n\n".join(sys_parts)


def _reject_reasoning_value(reas: Any, label: str) -> None:
    if reas is None or reas is False:
        return
    if isinstance(reas, dict):
        if not reas:
            raise MongrelKVRequestError(
                "security_violation", f"empty {label} object activates default reasoning and is incompatible with MongrelKV"
            )
        if set(reas.keys()) - {"effort", "max_tokens", "budget_tokens", "summary"}:
            raise MongrelKVRequestError(
                "security_violation", f"{label} object contains unsupported/active keys under MongrelKV"
            )
        eff = reas.get("effort")
        if eff is not None and eff not in ("none", "off", "disabled", ""):
            raise MongrelKVRequestError(
                "security_violation", f"{label}.effort={eff!r} is incompatible with MongrelKV"
            )
        for bk in ("max_tokens", "budget_tokens"):
            bv = reas.get(bk)
            if bv is not None and (isinstance(bv, bool) or bv != 0):
                raise MongrelKVRequestError(
                    "security_violation", f"{label}.{bk} is incompatible with MongrelKV"
                )
        if reas.get("summary") not in (None, "", "none"):
            raise MongrelKVRequestError("security_violation", f"{label}.summary is incompatible with MongrelKV")
        return
    raise MongrelKVRequestError("security_violation", f"{label} is incompatible with MongrelKV")


def _reject_output_config_value(oc: Any, label: str) -> None:
    if oc is None:
        return
    if not isinstance(oc, dict):
        raise MongrelKVRequestError("security_violation", f"{label} must be an object under MongrelKV")
    eff = oc.get("effort")
    if eff is not None and eff not in ("none", "off", "disabled", ""):
        raise MongrelKVRequestError(
            "security_violation", f"{label}.effort={eff!r} is incompatible with MongrelKV"
        )


def _reject_thinking_and_multimodal(req: dict[str, Any], endpoint: str) -> None:
    """Enforce spec/SECURITY.md §2.3: reject thinking/reasoning modes and multimodal parts."""
    if "enable_thinking" in req and req["enable_thinking"] is not None:
        et = req["enable_thinking"]
        if not isinstance(et, bool) or et is not False:
            raise MongrelKVRequestError(
                "security_violation",
                "enable_thinking=True (or non-bool) is incompatible with MongrelKV prefilled pages (must be false or absent)",
            )
    if "clear_thinking" in req and req["clear_thinking"] is not None:
        if req["clear_thinking"] is not True:
            raise MongrelKVRequestError(
                "security_violation",
                "clear_thinking=False (or non-true) preserves thinking state and is incompatible with MongrelKV",
            )
    ctk = req.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, dict):
            raise MongrelKVRequestError("security_violation", "chat_template_kwargs must be an object")
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
            if not isinstance(ctk["enable_thinking"], bool) or ctk["enable_thinking"] is not False:
                raise MongrelKVRequestError(
                    "security_violation",
                    "chat_template_kwargs.enable_thinking must be false or absent with MongrelKV",
                )
        if "clear_thinking" in ctk and ctk["clear_thinking"] is not None:
            if ctk["clear_thinking"] is not True:
                raise MongrelKVRequestError(
                    "security_violation",
                    "chat_template_kwargs.clear_thinking must be true or absent with MongrelKV",
                )
        for bad_k in ("reasoning_effort", "effort", "effort_name", "thinking_mode", "preserve_thinking"):
            val = ctk.get(bad_k)
            if val is not None and val not in (False, "", "none", "off", "disabled"):
                raise MongrelKVRequestError(
                    "security_violation",
                    f"chat_template_kwargs.{bad_k} is incompatible with MongrelKV prefilled pages",
                )
        ctk_th = ctk.get("thinking")
        if ctk_th is not None:
            if ctk_th is False:
                pass
            elif isinstance(ctk_th, dict) and ctk_th.get("type") == "disabled" and not (set(ctk_th.keys()) - {"type", "budget_tokens"}):
                bt = ctk_th.get("budget_tokens")
                if bt is not None and (isinstance(bt, bool) or bt != 0):
                    raise MongrelKVRequestError(
                        "security_violation", "chat_template_kwargs.thinking.budget_tokens is incompatible with MongrelKV"
                    )
            else:
                raise MongrelKVRequestError(
                    "security_violation", "chat_template_kwargs.thinking is incompatible with MongrelKV"
                )
        _reject_reasoning_value(ctk.get("reasoning"), "chat_template_kwargs.reasoning")
        _reject_output_config_value(ctk.get("output_config"), "chat_template_kwargs.output_config")
        for bk in _THINKING_BUDGET_KEYS:
            bv = ctk.get(bk)
            if bv is not None and (isinstance(bv, bool) or bv != 0):
                raise MongrelKVRequestError(
                    "security_violation", f"chat_template_kwargs.{bk} is incompatible with MongrelKV"
                )

    th = req.get("thinking")
    if th is not None:
        if th is False:
            pass
        elif isinstance(th, dict):
            if set(th.keys()) - {"type", "budget_tokens"}:
                raise MongrelKVRequestError(
                    "security_violation", "thinking object contains unsupported/active keys under MongrelKV"
                )
            ttype = th.get("type")
            if ttype != "disabled":
                raise MongrelKVRequestError(
                    "security_violation",
                    f"thinking.type={ttype!r} is incompatible with MongrelKV prefilled pages (must be 'disabled')",
                )
            bt = th.get("budget_tokens")
            if bt is not None and (isinstance(bt, bool) or bt != 0):
                raise MongrelKVRequestError(
                    "security_violation", "thinking.budget_tokens must be 0 or absent with MongrelKV"
                )
        else:
            raise MongrelKVRequestError(
                "security_violation", "thinking must be false or {'type': 'disabled'} with MongrelKV"
            )

    _reject_reasoning_value(req.get("reasoning"), "reasoning")

    if "n" in req and req["n"] is not None:
        n_val = req["n"]
        if isinstance(n_val, bool) or not isinstance(n_val, int) or n_val != 1:
            raise MongrelKVRequestError("invalid_request", "MongrelKV requests require n == 1")
    if "best_of" in req and req["best_of"] is not None:
        bo_val = req["best_of"]
        if isinstance(bo_val, bool) or not isinstance(bo_val, int) or bo_val != 1:
            raise MongrelKVRequestError("invalid_request", "MongrelKV requests require best_of == 1")

    for eff_key in ("reasoning_effort", "thinking_mode", "effort", "effort_name"):
        val = req.get(eff_key)
        if val is not None and val not in ("none", "off", "disabled", ""):
            raise MongrelKVRequestError(
                "security_violation", f"{eff_key}={val!r} is incompatible with MongrelKV"
            )

    if req.get("previous_response_id") is not None:
        raise MongrelKVRequestError(
            "invalid_request", "previous_response_id cannot be combined with MongrelKV pages"
        )

    _reject_output_config_value(req.get("output_config"), "output_config")

    if req.get("preserve_thinking") not in (None, False):
        raise MongrelKVRequestError("security_violation", "preserve_thinking is incompatible with MongrelKV")

    for bk in _THINKING_BUDGET_KEYS:
        bv = req.get(bk)
        if bv is not None and (isinstance(bv, bool) or bv != 0):
            raise MongrelKVRequestError("security_violation", f"{bk} is incompatible with MongrelKV")

    # Pre-stream multimodal rejection across chat / responses / anthropic (even if "type" is omitted)
    media_types = {"image_url", "input_image", "image", "input_audio", "video_url", "video", "document", "input_file", "file"}
    media_keys = {"image_url", "input_image", "image", "video_url", "audio", "input_audio", "source", "file"}
    items = req.get("messages") if endpoint != "responses" else req.get("input")
    if isinstance(items, list):
        for item in items:
            if not isinstance(item, dict):
                continue
            content = item.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        continue
                    if part.get("type") in media_types:
                        raise MongrelKVRequestError(
                            "invalid_request",
                            f"multimodal content part {part.get('type')!r} cannot be combined with MongrelKV pages",
                        )
                    for mk_k in media_keys:
                        if part.get(mk_k) is not None:
                            raise MongrelKVRequestError(
                                "invalid_request",
                                f"multimodal content field {mk_k!r} cannot be combined with MongrelKV pages",
                            )


class MongrelKVPageStore:
    """Owner- and tenant-scoped in-memory page store backing `PUT/GET/DELETE /v1/mongrelkv/pages`."""

    def __init__(self, policy: MongrelKVPolicy):
        self.policy = policy
        self._lock = threading.Lock()
        self._pages: dict[tuple[str, str, str], dict[str, Any]] = {}
        self._total_bytes: int = 0

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def put(self, tenant_id: str, page_id: str, raw_bytes: bytes, *, owner_id: str = "public") -> dict[str, Any]:
        if not self.policy.allow_inline:
            raise MongrelKVRequestError(
                "security_violation",
                "inline MongrelKV page store is disabled (start server with --mongrel-kv-allow-inline)",
            )
        oid = _norm_id(owner_id, "owner_id")
        tid = _norm_id(tenant_id, "tenant_id")
        pid = _norm_id(page_id, "page_id")
        if not raw_bytes:
            raise MongrelKVRequestError("invalid_request", "empty MongrelKV page payload")
        if len(raw_bytes) > self.policy.max_inline_bytes:
            raise MongrelKVRequestError(
                "capacity_exceeded",
                f"page size {len(raw_bytes)} exceeds max_inline_bytes ({self.policy.max_inline_bytes})",
            )
        magic = raw_bytes[:4]
        if magic not in (b"MKKV", b"MHSP", b"CHSP"):
            raise MongrelKVRequestError("invalid_request", "unrecognized MongrelKV magic (expected MKKV, MHSP, or CHSP)")
        sha = hashlib.sha256(raw_bytes).hexdigest()
        crc = compute_crc32(raw_bytes) if compute_crc32 else (binascii.crc32(raw_bytes) & 0xFFFFFFFF)
        entry = {
            "tenant_id": tid,
            "page_id": pid,
            "format": magic.decode("ascii").lower(),
            "bytes": raw_bytes,
            "size_bytes": len(raw_bytes),
            "sha256": sha,
            "crc32": f"{crc:08x}",
            "created_at": int(time.time()),
        }
        with self._lock:
            key = (oid, tid, pid)
            existing = self._pages.get(key)
            old_size = existing["size_bytes"] if existing is not None else 0
            if existing is None and len(self._pages) >= self.policy.max_store_pages:
                raise MongrelKVRequestError(
                    "capacity_exceeded",
                    f"MongrelKV page store full (max_store_pages={self.policy.max_store_pages})",
                )
            new_total = self._total_bytes - old_size + len(raw_bytes)
            if new_total > self.policy.max_store_bytes:
                raise MongrelKVRequestError(
                    "capacity_exceeded",
                    f"MongrelKV page store byte budget exceeded ({new_total} > max_store_bytes={self.policy.max_store_bytes})",
                )
            self._pages[key] = entry
            self._total_bytes = new_total
        invalidate_immutable_page_cache()
        return {k: v for k, v in entry.items() if k != "bytes"}

    def get_bytes(self, tenant_id: str, page_id: str, *, owner_id: str = "public") -> bytes:
        return self.get_entry(tenant_id, page_id, owner_id=owner_id)[0]

    def get_entry(self, tenant_id: str, page_id: str, *, owner_id: str = "public") -> tuple[bytes, str, int]:
        oid = _norm_id(owner_id, "owner_id")
        tid = _norm_id(tenant_id, "tenant_id")
        pid = _norm_id(page_id, "page_id")
        with self._lock:
            entry = self._pages.get((oid, tid, pid))
        if entry is None:
            raise MongrelKVRequestError("invalid_request", f"unknown MongrelKV page handle '{pid}' for tenant '{tid}'")
        return entry["bytes"], entry["sha256"], int(entry["crc32"], 16)

    def list_meta(self, tenant_id: str, *, owner_id: str = "public") -> list[dict[str, Any]]:
        oid = _norm_id(owner_id, "owner_id")
        tid = _norm_id(tenant_id, "tenant_id")
        with self._lock:
            return [{k: v for k, v in e.items() if k != "bytes"}
                    for (o, t, _), e in self._pages.items() if o == oid and t == tid]

    def delete(self, tenant_id: str, page_id: str, *, owner_id: str = "public") -> bool:
        oid = _norm_id(owner_id, "owner_id")
        tid = _norm_id(tenant_id, "tenant_id")
        pid = _norm_id(page_id, "page_id")
        with self._lock:
            removed = self._pages.pop((oid, tid, pid), None)
            if removed is None:
                return False
            self._total_bytes = max(0, self._total_bytes - removed["size_bytes"])
        invalidate_immutable_page_cache()
        return True


def _strip_ext(path_s: str) -> str:
    slash = path_s.rfind("/")
    dot = path_s.rfind(".")
    if dot < 0 or dot < slash:
        return path_s
    return path_s[:dot]


@dataclass(frozen=True)
class MkkvLayerHeader:
    """Zero-copy MKKV v1/v2 layer descriptor metadata (no FP32 tensor unpacking)."""

    layer_id: int
    head_dim: int
    is_global: bool
    quant: Any


@dataclass(frozen=True)
class MkkvHeaderSummary:
    """Validated MKKV v1/v2 header and layer-descriptor summary for forwarding to C++."""

    version: int
    is_mixed_v2: bool
    scope: str
    page_quant: Any
    group_size: int
    n_kv_heads: int
    n_tokens: int
    layers: tuple[MkkvLayerHeader, ...]


@dataclass(frozen=True)
class MhspHeaderSummary:
    """Validated MHSP v1/v2 envelope, header, row-table, bounds, and tok_hist summary for forwarding."""

    envelope: Any
    header: Any
    n_tokens: int


@dataclass(frozen=True)
class ChspHeaderSummary:
    """Zero-dequant CHSP v1/v2 envelope and header summary (no FP32 SSM/KV unpacking)."""

    envelope: Any
    header: Any
    n_tokens: int


_MAX_DIGEST_CACHE_ENTRIES = 256
_CACHE_LOCK = threading.Lock()
_DIGEST_SUMMARY_CACHE: OrderedDict[tuple[str, str, int, bool], Any] = OrderedDict()
_MANIFEST_DIGEST_CACHE: OrderedDict[tuple[str, str, str, str, str], dict[str, Any]] = OrderedDict()
_IMMUTABLE_PATH_CACHE: OrderedDict[tuple[tuple[str, ...], str], dict[str, Any]] = OrderedDict()
_IMMUTABLE_PATH_BYTES: int = 0
_CACHE_STATS: dict[str, int] = {
    "digest_summary_hits": 0,
    "digest_summary_misses": 0,
    "manifest_digest_hits": 0,
    "manifest_digest_misses": 0,
    "path_cache_hits": 0,
    "path_cache_misses": 0,
    "path_cache_invalidations": 0,
}


def get_mongrelkv_cache_stats() -> dict[str, int]:
    """Return a snapshot of digest-keyed and opt-in immutable path cache counters."""
    with _CACHE_LOCK:
        out = dict(_CACHE_STATS)
        out["digest_summary_entries"] = len(_DIGEST_SUMMARY_CACHE)
        out["manifest_digest_entries"] = len(_MANIFEST_DIGEST_CACHE)
        out["path_cache_entries"] = len(_IMMUTABLE_PATH_CACHE)
        out["path_cache_bytes"] = _IMMUTABLE_PATH_BYTES
        return out


def invalidate_immutable_page_cache(page_path: str | None = None) -> int:
    """Invalidate opt-in immutable path cache entries (all entries if page_path is None)."""
    global _IMMUTABLE_PATH_BYTES
    with _CACHE_LOCK:
        if page_path is None:
            removed = len(_IMMUTABLE_PATH_CACHE)
            _IMMUTABLE_PATH_CACHE.clear()
            _IMMUTABLE_PATH_BYTES = 0
        else:
            keys = [k for k in _IMMUTABLE_PATH_CACHE if k[1] == page_path]
            removed = 0
            for k in keys:
                ent = _IMMUTABLE_PATH_CACHE.pop(k, None)
                if ent is not None:
                    _IMMUTABLE_PATH_BYTES = max(0, _IMMUTABLE_PATH_BYTES - int(ent["total_bytes"]))
                    removed += 1
        _CACHE_STATS["path_cache_invalidations"] += removed
        return removed


def clear_mongrelkv_caches() -> None:
    """Clear all validation digest caches and opt-in immutable path cache (and reset counters)."""
    global _IMMUTABLE_PATH_BYTES
    with _CACHE_LOCK:
        _DIGEST_SUMMARY_CACHE.clear()
        _MANIFEST_DIGEST_CACHE.clear()
        _IMMUTABLE_PATH_CACHE.clear()
        _IMMUTABLE_PATH_BYTES = 0
        for k in _CACHE_STATS:
            _CACHE_STATS[k] = 0


def validate_chsp_headers(
    blob: bytes | bytearray | memoryview,
    *,
    validate_numeric: bool = True,
) -> ChspHeaderSummary:
    """Zero-dequant CHSP v1/v2 metadata & framing validator (NEVER unpacks Mamba-2 SSM or KV to FP32).
    When `validate_numeric=True`, runs in-place zero-alloc wire finiteness validation."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVRequestError("invalid_request", "CHSP payload must be bytes")
    if parse_chsp is None:
        raise MongrelKVRequestError("disabled", "canonical mongrelkv SDK unavailable")
    try:
        try:
            cp = parse_chsp(blob, decode_tensors=False, validate_numeric=validate_numeric)
        except TypeError:
            cp = parse_chsp(blob)
    except MongrelKVRequestError:
        raise
    except Exception as exc:
        raise MongrelKVRequestError("invalid_request", f"invalid MongrelKV CHSP page: {exc}") from None
    return ChspHeaderSummary(envelope=cp.envelope, header=cp.header, n_tokens=int(cp.envelope.n_pos))


def validate_mkkv_headers(
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
) -> MkkvHeaderSummary:
    """Validate MKKV v1/v2 header, descriptors, exact byte bounds, bomb ceiling, and zero trailing
    bytes WITHOUT unpacking layer tensors to FP32. Callers needing tensors should use `parse_mkkv`."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVRequestError("invalid_request", "MKKV payload must be bytes")
    mv = memoryview(blob)
    total_len = len(mv)
    if total_len > MAX_MONGREL_KV_BLOB_BYTES:
        raise MongrelKVRequestError(
            "invalid_request",
            f"MKKV blob length {total_len} exceeds {MAX_MONGREL_KV_BLOB_BYTES} bytes",
        )
    if total_len < MKKV_HEADER_BYTES:
        raise MongrelKVRequestError(
            "invalid_request",
            f"MKKV blob truncated: {total_len} < {MKKV_HEADER_BYTES}-byte header",
        )
    (
        magic,
        version,
        scope_id,
        quant_byte,
        group_size,
        n_kv_heads,
        n_tokens,
        n_layers,
        flags,
    ) = struct.unpack_from(MKKV_HEADER_FMT, mv, 0)
    if magic != MKKV_MAGIC:
        raise MongrelKVRequestError(
            "invalid_request", f"MKKV magic mismatch: got {magic!r}, expected {MKKV_MAGIC!r}"
        )
    if flags != 0:
        raise MongrelKVRequestError("invalid_request", f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    if scope_id not in WIRE_ID_TO_SCOPE:
        raise MongrelKVRequestError("invalid_request", f"Unknown MKKV scope_id {scope_id}")
    scope = WIRE_ID_TO_SCOPE[scope_id]
    is_generic_global = scope == "generic_global"
    if is_generic_global:
        if strict_bolt_geometry:
            raise MongrelKVRequestError(
                "invalid_request",
                "MKKV scope 'generic_global' (scope_id=8) is rejected under strict_bolt_geometry=True",
            )
        if not (1 <= n_layers <= MKKV_MAX_GENERIC_LAYERS):
            raise MongrelKVRequestError(
                "invalid_request",
                f"MKKV generic_global n_layers ({n_layers}) must be in 1..={MKKV_MAX_GENERIC_LAYERS}",
            )
        exp_layers: tuple[int, ...] | None = None
    else:
        exp_layers = SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise MongrelKVRequestError(
                "invalid_request",
                f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}",
            )
    if n_tokens == 0 or n_kv_heads == 0:
        raise MongrelKVRequestError(
            "invalid_request", f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}"
        )
    if strict_bolt_geometry and n_kv_heads != BOLT_KV_HEADS:
        raise MongrelKVRequestError(
            "invalid_request", f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({BOLT_KV_HEADS})"
        )

    try:
        if version == MKKV_VERSION_V1:
            is_mixed_v2 = False
            page_quant = KvQuantKind.from_v1_u8(quant_byte)
            if group_size != page_quant.group_size:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}",
                )
            desc_size = MKKV_V1_LAYER_DESC_BYTES
        elif version == MKKV_VERSION_V2:
            is_mixed_v2 = True
            page_quant = KvQuantKind.BF16
            if quant_byte != MKKV_QUANT_MIXED_V2:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF",
                )
            if group_size != 0:
                raise MongrelKVRequestError(
                    "invalid_request", f"MKKV v2 header group_size ({group_size}) must be 0"
                )
            desc_size = MKKV_V2_LAYER_DESC_BYTES
        else:
            raise MongrelKVRequestError(
                "invalid_request", f"Unsupported MKKV version {version} (expected 1 or 2)"
            )

        pos = MKKV_HEADER_BYTES
        layers_meta: list[MkkvLayerHeader] = []
        total_decoded_bytes = 0
        prev_lid: int | None = None
        for idx in range(n_layers):
            if pos + desc_size > total_len:
                raise MongrelKVRequestError(
                    "invalid_request", f"MKKV truncated layer descriptor at index {idx}"
                )
            if not is_mixed_v2:
                lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                    MKKV_V1_LAYER_DESC_FMT, mv, pos
                )
                if is_glob_b > 1:
                    raise MongrelKVRequestError("invalid_request", f"MKKV v1 invalid is_global byte {is_glob_b}")
                if res != 0:
                    raise MongrelKVRequestError(
                        "invalid_request", f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}"
                    )
                lq = page_quant
            else:
                lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                    MKKV_V2_LAYER_DESC_FMT, mv, pos
                )
                is_glob_b = 1
                lq = KvQuantKind.from_v2_u8(lq_byte)
                if lgs != lq.group_size:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}",
                    )
                if res0 != 0 or res1 != 0:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})",
                    )
            pos += desc_size

            if is_generic_global:
                if prev_lid is not None and lid <= prev_lid:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly greater than previous ({prev_lid})",
                    )
                prev_lid = lid
                exp_glob = True
            else:
                assert exp_layers is not None
                exp_lid = exp_layers[idx]
                if lid != exp_lid:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}",
                    )
                exp_glob = is_global_layer(exp_lid)
            if not is_mixed_v2 and (is_glob_b == 1) != exp_glob:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}",
                )
            if strict_bolt_geometry:
                exp_hd = BOLT_GLOBAL_HEAD_DIM if exp_glob else BOLT_LOCAL_HEAD_DIM
                if hd != exp_hd:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}",
                    )
            exp_data_len, exp_scales_len = _expected_mkkv_layer_lengths(lq, n_tokens, n_kv_heads, hd)
            if k_len != exp_data_len or v_len != exp_data_len:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_data_len}",
                )
            if ks_len != exp_scales_len or vs_len != exp_scales_len:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_scales_len}",
                )
            need = k_len + v_len + ks_len + vs_len
            if pos + need > total_len:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}",
                )
            total_decoded_bytes += n_tokens * n_kv_heads * hd * 2 * 4
            if total_decoded_bytes > MAX_DECODED_BYTES:
                raise MongrelKVRequestError(
                    "invalid_request",
                    f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {MAX_DECODED_BYTES} bytes",
                )
            pos += need
            layers_meta.append(MkkvLayerHeader(layer_id=lid, head_dim=hd, is_global=exp_glob, quant=lq))

        if pos != total_len:
            raise MongrelKVRequestError(
                "invalid_request",
                f"MKKV trailing bytes after payload: {total_len - pos} unexpected byte(s)",
            )
    except MongrelKVRequestError:
        raise
    except Exception as exc:
        raise MongrelKVRequestError("invalid_request", f"invalid MongrelKV MKKV page: {exc}") from None

    return MkkvHeaderSummary(
        version=version,
        is_mixed_v2=is_mixed_v2,
        scope=scope,
        page_quant=page_quant,
        group_size=group_size,
        n_kv_heads=n_kv_heads,
        n_tokens=n_tokens,
        layers=tuple(layers_meta),
    )


def validate_mhsp_headers(blob: bytes | bytearray | memoryview) -> MhspHeaderSummary:
    """Validate MHSP v1/v2 envelope, header, row table, exact wire/expanded bounds, tok_hist range,
    and prefix_token_sha256 directly from the wire buffer WITHOUT unpacking GDN/PLE/KV to FP32."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise MongrelKVRequestError("invalid_request", "MHSP payload must be bytes")
    mv = memoryview(blob)
    if len(mv) < 4 or bytes(mv[:4]) != MHSP_MAGIC:
        raise MongrelKVRequestError("invalid_request", "invalid MongrelKV MHSP magic")
    try:
        envelope = HybridEnvelope.decode(blob)
        rquant = envelope.recurrent_quant
        family_header_bytes = bytes(mv[HYBRID_ENVELOPE_BYTES : envelope.header_bytes])
        header = Qwen4Header.decode(family_header_bytes)

        n_pos = int(envelope.n_pos)
        kv_bytes = header.kv_tensor_bytes(n_pos)
        ring_el = header.indexer_ring_elements()
        conv_el = header.gdn_conv_elements()
        state_el = header.gdn_state_elements()
        ple_el = header.ple_conv_elements()
        nextn_el = header.nextn_elements()

        payload_off = int(envelope.header_bytes)
        payload_len = len(mv) - payload_off
        expected_rows = int(header.n_layers) + int(header.has_mtp)
        row_table_bytes = expected_rows * MHSP_LAYER_ROW_BYTES
        if row_table_bytes > payload_len:
            raise MongrelKVRequestError("invalid_request", "MHSP layer row table truncated")

        qsa_rows = 0
        gdn_rows = 0
        mtp_rows = 0
        seen_ids: set[int] = set()
        rows: list[Any] = []
        pos = payload_off
        for _ in range(expected_rows):
            row = Qwen4LayerRow(*struct.unpack_from(MHSP_LAYER_ROW_FMT, mv, pos))
            pos += MHSP_LAYER_ROW_BYTES
            row.validate(n_pos)
            if row.presence & MHSP_PRESENCE_INDEXER:
                if header.idx_hd < 1:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MHSP layer {row.layer_id} has PRESENCE_INDEXER set but header idx_hd == 0",
                    )
                if row.pool_stride != header.idx_kpool:
                    raise MongrelKVRequestError(
                        "invalid_request",
                        f"MHSP layer {row.layer_id} indexer pool_stride mismatch",
                    )
            if row.layer_type in (MHSP_LAYER_TYPE_QSA, MHSP_LAYER_TYPE_GDN):
                if row.layer_type == MHSP_LAYER_TYPE_QSA:
                    qsa_rows += 1
                else:
                    gdn_rows += 1
                if row.layer_id >= header.n_layers or row.layer_id in seen_ids:
                    raise MongrelKVRequestError(
                        "invalid_request", f"MHSP invalid or duplicate layer_id {row.layer_id}"
                    )
                seen_ids.add(row.layer_id)
            else:
                mtp_rows += 1
                if row.layer_id != header.n_layers:
                    raise MongrelKVRequestError(
                        "invalid_request", f"MHSP MTP layer_id {row.layer_id} != n_layers"
                    )
            rows.append(row)

        if qsa_rows != header.n_qsa or gdn_rows != header.n_gdn or mtp_rows != header.has_mtp:
            raise MongrelKVRequestError("invalid_request", "MHSP layer row counts mismatch header")

        ple_bytes = _checked_hybrid_byte_len((ple_el, 4), "MHSP PLE conv bytes")
        tok_hist_bytes = _checked_hybrid_byte_len((n_pos, 4), "MHSP tok_hist bytes")
        nextn_bytes = _checked_hybrid_byte_len((nextn_el, 4), "MHSP last_h_nextn bytes")
        kv_f32_bytes = header.kv_f32_bytes(n_pos)
        expected_body = 0
        expanded_body = 0
        for row in rows:
            if row.presence & MHSP_PRESENCE_KV:
                expected_body += _checked_hybrid_byte_len((2, kv_bytes), "MHSP KV pair bytes")
                expanded_body += _checked_hybrid_byte_len((2, kv_f32_bytes), "MHSP FP32 KV pair bytes")
            if row.presence & MHSP_PRESENCE_INDEXER:
                ring_b = _checked_hybrid_byte_len((ring_el, 4), "MHSP indexer ring bytes")
                pool_b = _checked_hybrid_byte_len((row.n_pool, header.idx_hd, 4), "MHSP pooled indexer bytes")
                expected_body += ring_b + pool_b
                expanded_body += ring_b + pool_b
            if row.presence & MHSP_PRESENCE_CONV:
                conv_b = _checked_hybrid_byte_len((conv_el, 4), "MHSP GDN conv bytes")
                expected_body += conv_b
                expanded_body += conv_b
            if row.presence & MHSP_PRESENCE_GDN:
                expected_body += rquant.encoded_byte_len(state_el, "MHSP GDN state bytes")
                expanded_body += _checked_hybrid_byte_len((state_el, 4), "MHSP FP32 GDN state bytes")
        expected_body += ple_bytes + tok_hist_bytes + nextn_bytes
        remaining = payload_len - row_table_bytes
        if expected_body != remaining:
            raise MongrelKVRequestError(
                "invalid_request",
                f"MHSP payload body length {remaining} != expected {expected_body}",
            )
        expanded_total = (
            int(envelope.header_bytes)
            + row_table_bytes
            + expanded_body
            + ple_bytes
            + tok_hist_bytes
            + nextn_bytes
        )
        if expanded_total > MAX_HYBRID_PAGE_BYTES:
            raise MongrelKVRequestError(
                "invalid_request",
                f"MHSP expanded FP32 size {expanded_total} exceeds {MAX_HYBRID_PAGE_BYTES}",
            )

        # Validate tok_hist vocabulary bounds and prefix_token_sha256 directly on the wire slice.
        tok_off = len(mv) - nextn_bytes - tok_hist_bytes
        tok_slice = mv[tok_off : tok_off + tok_hist_bytes]
        max_tok = min(int(header.vocab), 0x80000000)
        import numpy as _np
        tok_arr = _np.frombuffer(tok_slice, dtype="<i4")
        if _np.any((tok_arr < 0) | (tok_arr >= max_tok)):
            raise MongrelKVRequestError(
                "invalid_request", f"MHSP tok_hist contains token outside [0, {max_tok})"
            )
    except MongrelKVRequestError:
        raise
    except Exception as exc:
        raise MongrelKVRequestError("invalid_request", f"invalid MongrelKV MHSP page: {exc}") from None

    if getattr(header, "enable_thinking", 0):
        raise MongrelKVRequestError("security_violation", "MHSP header has enable_thinking != 0 (fail closed)")

    got_tok_sha = hashlib.sha256(tok_slice).digest()
    if not hmac.compare_digest(got_tok_sha, bytes(envelope.prefix_token_sha256)):
        raise MongrelKVRequestError(
            "security_violation",
            "MHSP envelope prefix_token_sha256 does not match SHA256(le32(tok_hist))",
        )
    return MhspHeaderSummary(envelope=envelope, header=header, n_tokens=n_pos)


def _verify_hybrid_envelope_fps(env: Any, policy: MongrelKVPolicy) -> None:
    """Verify each configured hybrid envelope fingerprint independently in constant time."""
    for want_hex, got_bytes, label in (
        (policy.expected_model_fingerprint, env.model_fingerprint, "model_fingerprint"),
        (policy.expected_tokenizer_fingerprint, env.tokenizer_fingerprint, "tokenizer_fingerprint"),
        (policy.expected_adapter_fingerprint, env.adapter_fingerprint, "adapter_fingerprint"),
    ):
        if not want_hex:
            continue
        want = _norm_hex64(want_hex, f"policy.{label}", code="invalid_request")
        got = bytes(got_bytes).hex()
        if not hmac.compare_digest(got, want):
            raise MongrelKVRequestError("security_violation", f"hybrid envelope {label} mismatch")


def _verify_hybrid_manifest_matches_envelope(mobj: dict[str, Any], env: Any, fmt: str) -> None:
    """Cross-check declared hybrid manifest metadata against the binary hybrid envelope (spec/SECURITY.md §2)."""
    if mobj.get("n_pos") is not None:
        val = mobj["n_pos"]
        if isinstance(val, bool) or not isinstance(val, int) or val != int(env.n_pos):
            raise MongrelKVRequestError("security_violation", "manifest.n_pos does not match hybrid envelope")
    if mobj.get("tmax") is not None:
        val = mobj["tmax"]
        if isinstance(val, bool) or not isinstance(val, int) or val != int(env.tmax):
            raise MongrelKVRequestError("security_violation", "manifest.tmax does not match hybrid envelope")
    if mobj.get("family") is not None:
        exp_fam = "qwen4" if fmt == "mhsp" else "cascade"
        if not isinstance(mobj["family"], str) or not hmac.compare_digest(mobj["family"], exp_fam):
            raise MongrelKVRequestError("security_violation", f"manifest.family does not match {exp_fam}")
    for key, env_bytes in (
        ("model_fingerprint", env.model_fingerprint),
        ("tokenizer_fingerprint", env.tokenizer_fingerprint),
        ("adapter_fingerprint", env.adapter_fingerprint),
        ("prefix_token_sha256", env.prefix_token_sha256),
    ):
        raw_val = mobj.get(key)
        if raw_val is None or (isinstance(raw_val, str) and not raw_val.strip()):
            continue
        want = _norm_hex64(raw_val, f"manifest.{key}")
        got = bytes(env_bytes).hex()
        if not hmac.compare_digest(got, want):
            raise MongrelKVRequestError("security_violation", f"manifest.{key} does not match hybrid envelope")


def validate_and_prepare_request(
    req: dict[str, Any],
    *,
    policy: MongrelKVPolicy,
    store: MongrelKVPageStore | None,
    endpoint: str = "chat",
    model_arch: str = "qwen4",
    is_mock: bool = False,
    owner_id: str = "public",
) -> PreparedMongrelKVRequest | None:
    """Validate and prepare a MongrelKV-enabled HTTP request.
    Returns None (O(1) fast path) when no MongrelKV fields are present."""
    if not has_mongrel_kv_fields(req):
        return None
    if not MONGRELKV_SDK_AVAILABLE:
        raise MongrelKVRequestError("disabled", f"canonical mongrelkv Python SDK unavailable: {_SDK_IMPORT_ERROR}")
    if not policy.enabled:
        raise MongrelKVRequestError(
            "security_violation",
            "MongrelKV is disabled; start Tintero server with --enable-mongrel-kv-dir",
        )

    _reject_thinking_and_multimodal(req, endpoint)

    # Support either top-level `mongrel_kv_*` keys OR nested `mongrel_kv: {...}` object (no ambiguity).
    nested = req.get("mongrel_kv")
    src = dict(req)
    if nested is not None:
        if not isinstance(nested, dict):
            raise MongrelKVRequestError("invalid_request", "mongrel_kv must be a JSON object")
        for nk, nv in nested.items():
            mapped = nk if nk.startswith("mongrel_kv_") else f"mongrel_kv_{nk}"
            if mapped in src and src[mapped] is not None and src[mapped] != nv:
                raise MongrelKVRequestError("invalid_request", f"conflicting MongrelKV field {mapped}")
            src[mapped] = nv

    page_path = src.get("mongrel_kv_page_path")
    page_b64 = src.get("mongrel_kv_page_b64")
    page_id = src.get("mongrel_kv_page_id")
    n_sources = sum(x is not None for x in (page_path, page_b64, page_id))
    if n_sources != 1:
        raise MongrelKVRequestError(
            "invalid_request",
            "specify exactly one of mongrel_kv_page_path, mongrel_kv_page_b64, or mongrel_kv_page_id",
        )

    raw_po = src.get("mongrel_kv_pos_offset", 0)
    if isinstance(raw_po, bool) or not isinstance(raw_po, int) or raw_po < 0 or raw_po > 0xFFFFFFFF:
        raise MongrelKVRequestError("invalid_request", "mongrel_kv_pos_offset must be a non-negative uint32 integer")
    pos_offset = raw_po

    oid = _norm_id(owner_id, "owner_id")
    tenant_id = _norm_id(src.get("mongrel_kv_tenant_id") or "default", "mongrel_kv_tenant_id")
    effective_tenant_id = (
        tenant_id
        if oid == "public"
        else hashlib.sha256(f"owner:{oid}:tenant:{tenant_id}".encode("utf-8")).hexdigest()
    )
    exp_crc = _norm_crc32(src["mongrel_kv_crc32"]) if src.get("mongrel_kv_crc32") is not None else None
    exp_sha = _norm_hex64(src["mongrel_kv_sha256"], "mongrel_kv_sha256", code="invalid_request") \
        if src.get("mongrel_kv_sha256") is not None else None

    is_inline = page_path is None
    manifest_bytes: bytes | None = None
    raw_sidecar_bytes: bytes | None = None
    inline_b64_out: str | None = None
    page_path_out: str | None = None
    actual_sha: str | None = None
    actual_crc: int | None = None
    manifest_sha = ""
    raw_sha = ""
    from_path_cache = False

    if is_inline:
        if not policy.allow_inline:
            raise MongrelKVRequestError(
                "security_violation",
                "inline MongrelKV payloads are disabled (start server with --mongrel-kv-allow-inline)",
            )
        if policy.manifest_required:
            raise MongrelKVRequestError(
                "security_violation",
                "inline MongrelKV payloads cannot satisfy manifest provenance policy",
            )
        if page_id is not None:
            if store is None:
                raise MongrelKVRequestError("security_violation", "MongrelKV page store is unavailable")
            page_bytes, actual_sha, actual_crc = store.get_entry(tenant_id, page_id, owner_id=oid)
            inline_b64_out = base64.b64encode(page_bytes).decode("ascii")
        else:
            if not isinstance(page_b64, str) or not page_b64:
                raise MongrelKVRequestError("invalid_request", "mongrel_kv_page_b64 must be a non-empty string")
            _check_no_control_or_ws(page_b64, "mongrel_kv_page_b64")
            if (len(page_b64) // 4) * 3 > policy.max_inline_bytes + 4:
                raise MongrelKVRequestError("capacity_exceeded", "inline base64 payload exceeds max_inline_bytes")
            try:
                page_bytes = base64.b64decode(page_b64, validate=True)
            except (ValueError, binascii.Error) as exc:
                raise MongrelKVRequestError("invalid_request", f"invalid base64 payload: {exc}") from None
            if not page_bytes or len(page_bytes) > policy.max_inline_bytes:
                raise MongrelKVRequestError("capacity_exceeded", "decoded inline payload empty or exceeds max_inline_bytes")
            inline_b64_out = page_b64
    else:
        if not isinstance(page_path, str):
            raise MongrelKVRequestError("invalid_request", "mongrel_kv_page_path must be a string")
        _split_confined_rel_path(page_path)
        if not policy.allowed_dirs:
            raise MongrelKVRequestError("security_violation", "no --enable-mongrel-kv-dir allowlist configured")
        page_bytes = None
        path_key = (tuple(policy.allowed_dirs), page_path)
        if policy.immutable_page_cache and policy.max_path_cache_entries > 0 and policy.max_path_cache_bytes > 0:
            with _CACHE_LOCK:
                cached = _IMMUTABLE_PATH_CACHE.get(path_key)
                if cached is not None:
                    _IMMUTABLE_PATH_CACHE.move_to_end(path_key)
                    if len(cached["page_bytes"]) > policy.max_page_bytes or (
                        cached["raw_bytes"] is not None and len(cached["raw_bytes"]) > policy.max_page_bytes
                    ):
                        raise MongrelKVRequestError(
                            "capacity_exceeded", f"MongrelKV file exceeds limit ({policy.max_page_bytes} bytes)"
                        )
                    page_bytes = cached["page_bytes"]
                    manifest_bytes = cached["manifest_bytes"]
                    raw_sidecar_bytes = cached["raw_bytes"]
                    actual_sha = cached["sha256"]
                    actual_crc = cached["crc32"]
                    manifest_sha = cached["manifest_sha"]
                    raw_sha = cached["raw_sha"]
                    from_path_cache = True
                    _CACHE_STATS["path_cache_hits"] += 1
                else:
                    _CACHE_STATS["path_cache_misses"] += 1

        if page_bytes is None:
            last_err: MongrelKVRequestError | None = None
            for d in policy.allowed_dirs:
                try:
                    bundle = read_confined_bundle(d, page_path, policy.max_page_bytes, missing_ok=True)
                except MongrelKVRequestError as exc:
                    if exc.code in ("security_violation", "capacity_exceeded"):
                        raise
                    last_err = exc
                    continue
                if bundle is not None:
                    page_bytes, manifest_bytes, raw_sidecar_bytes = bundle
                    break
            if page_bytes is None:
                if last_err is not None:
                    raise last_err
                raise MongrelKVRequestError("io_error", f"MongrelKV page not found in allowed directories: {page_path}")
        page_path_out = page_path
        if policy.manifest_required and manifest_bytes is None:
            raise MongrelKVRequestError(
                "security_violation",
                "manifest provenance is required by security policy (manifest-less page rejected fail closed)",
            )

    if len(page_bytes) < 4:
        raise MongrelKVRequestError("invalid_request", "truncated MongrelKV page")
    magic = page_bytes[:4]
    if magic == b"MKKV":
        fmt = "mkkv"
    elif magic == b"MHSP":
        fmt = "mhsp"
    elif magic == b"CHSP":
        fmt = "chsp"
    else:
        raise MongrelKVRequestError("invalid_request", "unrecognized MongrelKV magic (expected MKKV, MHSP, or CHSP)")

    if actual_crc is None:
        actual_crc = compute_crc32(page_bytes)
    if actual_sha is None:
        actual_sha = compute_sha256_hex(page_bytes)
    if exp_crc is not None and actual_crc != exp_crc:
        raise MongrelKVRequestError("security_violation", "MongrelKV CRC32 mismatch")
    if exp_sha is not None and not hmac.compare_digest(actual_sha, exp_sha):
        raise MongrelKVRequestError("security_violation", "MongrelKV SHA-256 mismatch")

    observed_sp = ""
    observed_vo = ""
    has_obs_folded = False
    obs_folded = False
    obs_origin = 0
    manifest_model_fp = ""
    mobj: dict[str, Any] | None = None

    if manifest_bytes is not None:
        if not from_path_cache:
            manifest_sha = compute_sha256_hex(manifest_bytes)
            if raw_sidecar_bytes is not None:
                raw_sha = compute_sha256_hex(raw_sidecar_bytes)
        hmac_active = policy.require_hmac or (policy.hmac_key is not None)
        if hmac_active and not policy.hmac_key:
            raise MongrelKVRequestError("security_violation", "empty HMAC key rejected fail closed")
        hmac_key_sha = hashlib.sha256(policy.hmac_key).hexdigest() if (hmac_active and policy.hmac_key) else ""
        md_key = (fmt, actual_sha, manifest_sha, raw_sha, hmac_key_sha)
        md_hit: dict[str, Any] | None = None
        with _CACHE_LOCK:
            md_hit = _MANIFEST_DIGEST_CACHE.get(md_key)
            if md_hit is not None:
                _MANIFEST_DIGEST_CACHE.move_to_end(md_key)
                _CACHE_STATS["manifest_digest_hits"] += 1
            else:
                _CACHE_STATS["manifest_digest_misses"] += 1

        if md_hit is not None:
            v_from = md_hit["valid_from_ts"]
            v_to = md_hit["valid_to_ts"]
            now_ts = int(time.time())
            if v_from is not None and v_from > 0 and now_ts < v_from:
                raise MongrelKVRequestError("security_violation", "manifest is not yet valid (valid_from_ts)")
            if v_to is not None and v_to > 0 and now_ts > v_to:
                raise MongrelKVRequestError("security_violation", "manifest expired (valid_to_ts)")
            observed_sp = md_hit["observed_sp"]
            observed_vo = md_hit["observed_vo"]
            has_obs_folded = md_hit["has_obs_folded"]
            obs_folded = md_hit["obs_folded"]
            obs_origin = md_hit["obs_origin"]
            manifest_model_fp = md_hit["manifest_model_fp"]
            mobj = md_hit["mobj"]
        else:
            mobj = _parse_strict_json_object(manifest_bytes, "sidecar manifest.json")
            _validate_closed_manifest_schema(mobj)

            et = mobj.get("enable_thinking")
            if et is not None and (not isinstance(et, bool) or et is not False):
                raise MongrelKVRequestError("security_violation", "manifest.enable_thinking must be absent, null, or false")

            cto = mobj.get("captured_token_origin")
            if cto is not None:
                if isinstance(cto, bool) or not isinstance(cto, int) or not (0 <= cto <= 0xFFFFFFFF):
                    raise MongrelKVRequestError(
                        "security_violation", "manifest.captured_token_origin must be uint32"
                    )
                obs_origin = cto

            if hmac_active:
                try:
                    verify_manifest_hmac(mobj, policy.hmac_key)
                except Exception as exc:
                    raise MongrelKVRequestError(
                        "security_violation", f"manifest HMAC-SHA256 verification failed: {exc}"
                    ) from None

            v_from = mobj.get("valid_from_ts")
            if v_from is not None:
                if isinstance(v_from, bool) or not isinstance(v_from, int):
                    raise MongrelKVRequestError("security_violation", "invalid manifest.valid_from_ts")
            v_to = mobj.get("valid_to_ts")
            if v_to is not None:
                if isinstance(v_to, bool) or not isinstance(v_to, int):
                    raise MongrelKVRequestError("security_violation", "invalid manifest.valid_to_ts")
            now_ts = int(time.time())
            if v_from is not None and v_from > 0 and now_ts < v_from:
                raise MongrelKVRequestError("security_violation", "manifest is not yet valid (valid_from_ts)")
            # valid_to_ts == 0 means unbounded (matches spec/SECURITY.md & Rust/Python SDK)
            if v_to is not None and v_to > 0 and now_ts > v_to:
                raise MongrelKVRequestError("security_violation", "manifest expired (valid_to_ts)")

            if mobj.get("system_prompt_sha256") is not None:
                observed_sp = _norm_hex64(mobj["system_prompt_sha256"], "manifest.system_prompt_sha256")
            if mobj.get("base_fingerprint") is not None:
                observed_vo, has_obs_folded, obs_folded = _validate_base_fingerprint_obj(
                    mobj["base_fingerprint"], require_schema=False
                )
            if mobj.get("model_fingerprint") is not None:
                if not isinstance(mobj["model_fingerprint"], str):
                    raise MongrelKVRequestError("security_violation", "invalid manifest.model_fingerprint")
                manifest_model_fp = mobj["model_fingerprint"]

            ch_val = mobj.get("content_hash")
            chk_val = mobj.get("checksum")
            if ch_val is not None and not isinstance(ch_val, str):
                raise MongrelKVRequestError("security_violation", "manifest.content_hash must be a string")
            if chk_val is not None and not isinstance(chk_val, str):
                raise MongrelKVRequestError("security_violation", "manifest.checksum must be a string")
            has_ch = isinstance(ch_val, str) and bool(ch_val.strip())
            has_chk = isinstance(chk_val, str) and bool(chk_val.strip())
            if hmac_active and (not has_ch or not has_chk):
                raise MongrelKVRequestError(
                    "security_violation",
                    "authenticated HMAC manifest must bind non-empty content_hash and checksum to .raw and page",
                )
            if has_ch or has_chk:
                raw_bytes = raw_sidecar_bytes
                if raw_bytes is None:
                    raise MongrelKVRequestError(
                        "security_violation",
                        "manifest declares content_hash/checksum but required .raw sidecar is missing",
                    )
                if has_ch:
                    want_raw = _norm_hex64(ch_val, "manifest.content_hash")
                    if not hmac.compare_digest(raw_sha, want_raw):
                        raise MongrelKVRequestError("security_violation", "manifest content_hash does not match .raw sidecar")
                if has_chk:
                    want_chk = _norm_hex64(chk_val, "manifest.checksum")
                    got_chk = compute_combined_page_checksum(raw_bytes, page_bytes)
                    if not hmac.compare_digest(got_chk, want_chk):
                        raise MongrelKVRequestError(
                            "security_violation", "manifest combined checksum SHA256(raw || 0x01 || page) mismatch"
                        )

            with _CACHE_LOCK:
                while len(_MANIFEST_DIGEST_CACHE) >= _MAX_DIGEST_CACHE_ENTRIES:
                    _MANIFEST_DIGEST_CACHE.popitem(last=False)
                _MANIFEST_DIGEST_CACHE[md_key] = {
                    "valid_from_ts": v_from,
                    "valid_to_ts": v_to,
                    "observed_sp": observed_sp,
                    "observed_vo": observed_vo,
                    "has_obs_folded": has_obs_folded,
                    "obs_folded": obs_folded,
                    "obs_origin": obs_origin,
                    "manifest_model_fp": manifest_model_fp,
                    "mobj": mobj,
                }

    # Policy & effective-request system_prompt_sha256 enforcement (spec/SECURITY.md §2.3)
    if policy.require_system_prompt_sha256 and not observed_sp:
        raise MongrelKVRequestError("security_violation", "manifest missing required system_prompt_sha256")
    if policy.expected_system_prompt_sha256:
        want_sp = _norm_hex64(policy.expected_system_prompt_sha256, "policy.expected_system_prompt_sha256")
        if not observed_sp or not hmac.compare_digest(observed_sp, want_sp):
            raise MongrelKVRequestError("security_violation", "manifest system_prompt_sha256 mismatch")

    eff_sys = _extract_effective_system_prompt(req, endpoint)
    if observed_sp or policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256:
        if eff_sys is None:
            raise MongrelKVRequestError(
                "security_violation",
                "system_prompt_sha256-bound MongrelKV pages are unsupported on /v1/completions (no system prompt boundary)",
            )
        eff_sha = hashlib.sha256(eff_sys.encode("utf-8")).hexdigest()
        if observed_sp and not hmac.compare_digest(eff_sha, observed_sp):
            raise MongrelKVRequestError(
                "security_violation",
                "effective request system prompt SHA-256 does not match manifest.system_prompt_sha256",
            )
        if policy.expected_system_prompt_sha256:
            want_sp = _norm_hex64(policy.expected_system_prompt_sha256, "policy.expected_system_prompt_sha256")
            if not hmac.compare_digest(eff_sha, want_sp):
                raise MongrelKVRequestError(
                    "security_violation",
                    "effective request system prompt SHA-256 does not match policy expected_system_prompt_sha256",
                )

    if policy.require_base_fingerprint and not observed_vo:
        raise MongrelKVRequestError("security_violation", "manifest missing required base_fingerprint.vo_basis_sha256")
    if policy.expected_base_fingerprint:
        want_vo = _norm_hex64(policy.expected_base_fingerprint, "policy.expected_base_fingerprint")
        if not observed_vo or not hmac.compare_digest(observed_vo, want_vo):
            raise MongrelKVRequestError("security_violation", "manifest base_fingerprint.vo_basis_sha256 mismatch")
    if policy.check_is_oscar_rv_folded:
        if not has_obs_folded or obs_folded != policy.expected_is_oscar_rv_folded:
            raise MongrelKVRequestError("security_violation", "manifest is_oscar_rv_folded mismatch")

    # Zero-dequant metadata validation (digest-cached by exact (fmt, sha256, crc32)) + architecture gating.
    def _get_or_validate_summary(kind: str, fn: Any, validate_num: bool = False) -> Any:
        skey = (kind, actual_sha, actual_crc, validate_num)
        with _CACHE_LOCK:
            hit = _DIGEST_SUMMARY_CACHE.get(skey)
            if hit is not None:
                _DIGEST_SUMMARY_CACHE.move_to_end(skey)
                _CACHE_STATS["digest_summary_hits"] += 1
                return hit
            _CACHE_STATS["digest_summary_misses"] += 1
        summary = fn()
        with _CACHE_LOCK:
            while len(_DIGEST_SUMMARY_CACHE) >= _MAX_DIGEST_CACHE_ENTRIES:
                _DIGEST_SUMMARY_CACHE.popitem(last=False)
            _DIGEST_SUMMARY_CACHE[skey] = summary
        return summary

    arch_norm = (model_arch or "").strip().lower()
    if fmt == "chsp":
        if obs_origin != 0:
            raise MongrelKVRequestError("security_violation", "hybrid manifest captured_token_origin must be 0")
        if pos_offset != 0:
            raise MongrelKVRequestError("invalid_request", "CHSP pages require mongrel_kv_pos_offset == 0")
        cp = _get_or_validate_summary("chsp", lambda: validate_chsp_headers(page_bytes, validate_numeric=True), True)
        _verify_hybrid_envelope_fps(cp.envelope, policy)
        if mobj is not None:
            _verify_hybrid_manifest_matches_envelope(mobj, cp.envelope, fmt)
        raise MongrelKVRequestError(
            "unsupported_architecture",
            "UnsupportedArchitecture: Tintero does not implement Cascade 3 / Mamba-2 (CHSP) models",
        )

    if fmt == "mhsp":
        if obs_origin != 0:
            raise MongrelKVRequestError("security_violation", "hybrid manifest captured_token_origin must be 0")
        if pos_offset != 0:
            raise MongrelKVRequestError("invalid_request", "MHSP pages are full-prefix snapshots and require mongrel_kv_pos_offset == 0")
        mp = _get_or_validate_summary("mhsp", lambda: validate_mhsp_headers(page_bytes), False)
        _verify_hybrid_envelope_fps(mp.envelope, policy)
        if mobj is not None:
            _verify_hybrid_manifest_matches_envelope(mobj, mp.envelope, fmt)
        if not is_mock and arch_norm not in ("qwen4", "qwen4exp"):
            raise MongrelKVRequestError(
                "unsupported_architecture",
                f"UnsupportedArchitecture: MHSP requires a Tintero Qwen4 hybrid model (serving '{arch_norm}')",
            )
        n_tokens = mp.n_tokens
    else:
        # MKKV v1/v2: zero-copy header/descriptor/bounds validation for forwarding (no FP32 tensor decode).
        mp_kv = _get_or_validate_summary("mkkv", lambda: validate_mkkv_headers(page_bytes), False)
        delta_pos = pos_offset - obs_origin
        has_local = any(not layer.is_global for layer in mp_kv.layers)
        if has_local and (pos_offset > 0 or delta_pos != 0):
            raise MongrelKVRequestError(
                "invalid_request",
                "MKKV scopes carrying local SWA layers require pos_offset == 0 and delta_pos == 0",
            )
        if policy.expected_model_fingerprint:
            if not manifest_model_fp or not hmac.compare_digest(manifest_model_fp, policy.expected_model_fingerprint):
                raise MongrelKVRequestError("security_violation", "MKKV manifest model_fingerprint mismatch")
        if arch_norm in ("glimmer", "muse-glimmer") and pos_offset != 0:
            raise MongrelKVRequestError(
                "invalid_request",
                "Glimmer MKKV requires mongrel_kv_pos_offset == 0 (global attention begins at position 0)",
            )
        _GEMMA4_VARIANT_GLOBALS: dict[str, tuple[frozenset[int], int, int]] = {
            "gemma-4-e2b": (frozenset({4, 9, 14}), 1, 512),
            "gemma4-e2b": (frozenset({4, 9, 14}), 1, 512),
            "gemma-4-e4b": (frozenset({5, 11, 17, 23}), 2, 512),
            "gemma4-e4b": (frozenset({5, 11, 17, 23}), 2, 512),
            "gemma-4-26b-a4b": (frozenset({5, 11, 17, 23, 29}), 2, 512),
            "gemma4-30l": (frozenset({5, 11, 17, 23, 29}), 2, 512),
            "gemma-4-31b": (frozenset({5, 11, 17, 23, 29, 35, 41, 47, 53, 59}), 4, 512),
            "gemma4-60l": (frozenset({5, 11, 17, 23, 29, 35, 41, 47, 53, 59}), 4, 512),
        }
        if not is_mock and arch_norm not in ("glimmer", "muse-glimmer", "gemma4") and arch_norm not in _GEMMA4_VARIANT_GLOBALS:
            raise MongrelKVRequestError(
                "unsupported_architecture",
                f"UnsupportedArchitecture: MKKV sparse KV is unsupported on Tintero '{arch_norm}' (use tintero-glimmer for MKKV or MHSP for Qwen4)",
            )
        if not is_mock and arch_norm in _GEMMA4_VARIANT_GLOBALS:
            exp_globals, exp_kv_heads, exp_hd = _GEMMA4_VARIANT_GLOBALS[arch_norm]
            if mp_kv.n_kv_heads != exp_kv_heads:
                raise MongrelKVRequestError(
                    "unsupported_architecture",
                    f"UnsupportedArchitecture: {arch_norm} global layers require n_kv_heads == {exp_kv_heads} (got {mp_kv.n_kv_heads})",
                )
            covered_globals: set[int] = set()
            for layer in mp_kv.layers:
                lid = int(layer.layer_id)
                if layer.is_global:
                    if lid not in exp_globals or int(layer.head_dim) != exp_hd:
                        raise MongrelKVRequestError(
                            "unsupported_architecture",
                            f"UnsupportedArchitecture: MKKV global layer {lid} does not match {arch_norm} geometry",
                        )
                    covered_globals.add(lid)
            if covered_globals != exp_globals:
                raise MongrelKVRequestError(
                    "unsupported_architecture",
                    f"UnsupportedArchitecture: MKKV page must cover all {len(exp_globals)} {arch_norm} global layers (got {sorted(covered_globals)})",
                )
        if not is_mock and arch_norm in ("glimmer", "muse-glimmer"):
            if mp_kv.n_kv_heads != 2:
                raise MongrelKVRequestError(
                    "unsupported_architecture",
                    f"UnsupportedArchitecture: Glimmer global layers require n_kv_heads == 2 (got {mp_kv.n_kv_heads})",
                )
            expected_globals = {i for i in range(52) if (i % 4) == 3}
            seen_globals: set[int] = set()
            for layer in mp_kv.layers:
                lid = int(layer.layer_id)
                if lid not in expected_globals or not layer.is_global or int(layer.head_dim) != 128:
                    raise MongrelKVRequestError(
                        "unsupported_architecture",
                        f"UnsupportedArchitecture: MKKV layer {lid} does not match Glimmer 52L global NoPE geometry",
                    )
                seen_globals.add(lid)
            if seen_globals != expected_globals:
                raise MongrelKVRequestError(
                    "unsupported_architecture",
                    f"UnsupportedArchitecture: MKKV page must cover all 13 Glimmer global layers (got {len(seen_globals)})",
                )
        n_tokens = int(mp_kv.n_tokens)

    if (
        not is_inline
        and page_path_out is not None
        and policy.immutable_page_cache
        and not from_path_cache
        and policy.max_path_cache_entries > 0
        and policy.max_path_cache_bytes > 0
    ):
        total_b = len(page_bytes) + (len(manifest_bytes) if manifest_bytes else 0) + (
            len(raw_sidecar_bytes) if raw_sidecar_bytes else 0
        )
        if total_b <= policy.max_path_cache_bytes:
            global _IMMUTABLE_PATH_BYTES
            pkey = (tuple(policy.allowed_dirs), page_path_out)
            with _CACHE_LOCK:
                prev = _IMMUTABLE_PATH_CACHE.pop(pkey, None)
                if prev is not None:
                    _IMMUTABLE_PATH_BYTES = max(0, _IMMUTABLE_PATH_BYTES - int(prev["total_bytes"]))
                while _IMMUTABLE_PATH_CACHE and (
                    len(_IMMUTABLE_PATH_CACHE) >= policy.max_path_cache_entries
                    or _IMMUTABLE_PATH_BYTES + total_b > policy.max_path_cache_bytes
                ):
                    _, evicted = _IMMUTABLE_PATH_CACHE.popitem(last=False)
                    _IMMUTABLE_PATH_BYTES = max(0, _IMMUTABLE_PATH_BYTES - int(evicted["total_bytes"]))
                _IMMUTABLE_PATH_CACHE[pkey] = {
                    "page_bytes": page_bytes,
                    "manifest_bytes": manifest_bytes,
                    "raw_bytes": raw_sidecar_bytes,
                    "sha256": actual_sha,
                    "crc32": actual_crc,
                    "manifest_sha": manifest_sha,
                    "raw_sha": raw_sha,
                    "total_bytes": total_b,
                }
                _IMMUTABLE_PATH_BYTES += total_b

    salt = compute_cache_salt(effective_tenant_id, pos_offset, observed_sp, observed_vo, [actual_sha])
    return PreparedMongrelKVRequest(
        fmt=fmt,
        is_inline=is_inline,
        page_path=page_path_out,
        inline_b64=inline_b64_out,
        pos_offset=pos_offset,
        tenant_id=effective_tenant_id,
        sha256_hex=actual_sha,
        crc32=actual_crc,
        isolation_salt=salt,
        system_prompt_sha256=observed_sp,
        vo_basis_sha256=observed_vo,
        captured_token_origin=obs_origin,
        n_tokens=n_tokens,
    )


def add_cli_arguments(ap: Any) -> None:
    """Register opt-in MongrelKV CLI flags on `serve/server.py`'s ArgumentParser (disabled by default)."""
    grp = ap.add_argument_group("MongrelKV (opt-in Mindfall sparse KV / hybrid state)")
    grp.add_argument("--enable-mongrel-kv-dir", action="append", default=[],
                     help="Allowlisted directory containing MongrelKV pages (repeatable; disabled by default)")
    grp.add_argument("--mongrel-kv-allow-inline", action="store_true",
                     help="Allow inline base64 payloads and PUT/GET/DELETE /v1/mongrelkv/pages")
    grp.add_argument("--mongrel-kv-max-inline-bytes", type=int, default=DEFAULT_MAX_INLINE_BYTES,
                     help="Maximum decoded bytes for inline MongrelKV pages (default 256 MiB)")
    grp.add_argument("--mongrel-kv-max-page-bytes", type=int, default=DEFAULT_MAX_PAGE_BYTES,
                     help="Maximum bytes read from allowlisted page files (default 256 MiB)")
    grp.add_argument("--mongrel-kv-max-store-pages", type=int, default=DEFAULT_MAX_STORE_PAGES,
                     help="Maximum number of retained inline pages in the in-memory store (default 64)")
    grp.add_argument("--mongrel-kv-max-store-bytes", type=int, default=DEFAULT_MAX_STORE_BYTES,
                     help="Aggregate byte limit across all retained pages in the inline store (default 512 MiB)")
    grp.add_argument("--mongrel-kv-hmac-key-file", default=None,
                     help="Path to chmod-0600 HMAC-SHA256 key file for manifest verification")
    grp.add_argument("--mongrel-kv-require-hmac", action="store_true",
                     help="Require verified manifest HMAC-SHA256 on every MongrelKV page")
    grp.add_argument("--mongrel-kv-require-system-prompt-sha256", action="store_true",
                     help="Require manifest.system_prompt_sha256 bound to effective request system prompt")
    grp.add_argument("--mongrel-kv-system-prompt-sha256", default=None,
                     help="Pin exact 64-hex system_prompt_sha256 across all MongrelKV requests")
    grp.add_argument("--mongrel-kv-require-base-fingerprint", action="store_true",
                     help="Require manifest.base_fingerprint.vo_basis_sha256")
    grp.add_argument("--mongrel-kv-base-fingerprint", default=None,
                     help="Pin exact 64-hex base_fingerprint.vo_basis_sha256")
    grp.add_argument("--mongrel-kv-expect-oscar-rv-folded", choices=["0", "1", "false", "true"], default=None,
                     help="Pin expected base_fingerprint.is_oscar_rv_folded boolean")
    grp.add_argument("--mongrel-kv-model-fingerprint", default=None,
                     help="Pin expected 64-hex model_fingerprint (or MKKV manifest string)")
    grp.add_argument("--mongrel-kv-tokenizer-fingerprint", default=None,
                     help="Pin expected 64-hex hybrid envelope tokenizer_fingerprint")
    grp.add_argument("--mongrel-kv-adapter-fingerprint", default=None,
                     help="Pin expected 64-hex hybrid envelope adapter_fingerprint")
    grp.add_argument("--mongrel-kv-immutable-page-cache", action="store_true",
                     help="Opt-in bounded LRU cache for immutable on-disk MongrelKV bundles (disabled by default)")


def policy_from_args(args: Any) -> MongrelKVPolicy:
    """Build a fail-closed MongrelKVPolicy from parsed CLI arguments."""
    max_inline_bytes = int(getattr(args, "mongrel_kv_max_inline_bytes", DEFAULT_MAX_INLINE_BYTES))
    max_page_bytes = int(getattr(args, "mongrel_kv_max_page_bytes", DEFAULT_MAX_PAGE_BYTES))
    max_store_pages = int(getattr(args, "mongrel_kv_max_store_pages", DEFAULT_MAX_STORE_PAGES))
    max_store_bytes = int(getattr(args, "mongrel_kv_max_store_bytes", DEFAULT_MAX_STORE_BYTES))
    for label, val in (
        ("--mongrel-kv-max-inline-bytes", max_inline_bytes),
        ("--mongrel-kv-max-page-bytes", max_page_bytes),
        ("--mongrel-kv-max-store-pages", max_store_pages),
        ("--mongrel-kv-max-store-bytes", max_store_bytes),
    ):
        if val <= 0:
            raise MongrelKVRequestError("invalid_request", f"{label} must be a positive integer")
    pol = MongrelKVPolicy(
        allowed_dirs=list(getattr(args, "enable_mongrel_kv_dir", None) or []),
        allow_inline=bool(getattr(args, "mongrel_kv_allow_inline", False)),
        max_inline_bytes=max_inline_bytes,
        max_page_bytes=max_page_bytes,
        max_store_pages=max_store_pages,
        max_store_bytes=max_store_bytes,
        require_hmac=bool(getattr(args, "mongrel_kv_require_hmac", False)),
        require_system_prompt_sha256=bool(getattr(args, "mongrel_kv_require_system_prompt_sha256", False)),
        expected_system_prompt_sha256=getattr(args, "mongrel_kv_system_prompt_sha256", None) or None,
        require_base_fingerprint=bool(getattr(args, "mongrel_kv_require_base_fingerprint", False)),
        expected_base_fingerprint=getattr(args, "mongrel_kv_base_fingerprint", None) or None,
        expected_model_fingerprint=getattr(args, "mongrel_kv_model_fingerprint", None) or None,
        expected_tokenizer_fingerprint=getattr(args, "mongrel_kv_tokenizer_fingerprint", None) or None,
        expected_adapter_fingerprint=getattr(args, "mongrel_kv_adapter_fingerprint", None) or None,
        immutable_page_cache=bool(getattr(args, "mongrel_kv_immutable_page_cache", False)),
    )
    key_file = getattr(args, "mongrel_kv_hmac_key_file", None)
    if key_file:
        pol.hmac_key_file = key_file
        pol.hmac_key = load_hmac_key_file(key_file)
        pol.require_hmac = True
    folded = getattr(args, "mongrel_kv_expect_oscar_rv_folded", None)
    if folded is not None:
        pol.check_is_oscar_rv_folded = True
        pol.expected_is_oscar_rv_folded = folded in ("1", "true")
    return pol
