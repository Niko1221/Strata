"""Strata server MongrelKV (MKKV v1/v2, MHSP v1/v2, CHSP v1/v2) security & validation adapter.

Consumes the canonical `mongrelkv` Python package directly (zero duplicated wire codec code).
Fail-closed security per spec/SECURITY.md:
  - Disabled by default (zero overhead on standard requests).
  - POSIX component-wise openat(..., O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + fstat(S_ISREG) confinement.
  - Shared `manifest_required` predicate across disk, handle, and inline paths.
  - RFC 2104 HMAC-SHA256, .raw sidecar + combined SHA256(raw || 0x01 || page),
    system_prompt_sha256, vo_basis_sha256, strict boolean is_oscar_rv_folded, enable_thinking == false.
  - Hybrid envelope model/tokenizer/adapter fingerprint verification on all 3 paths.
  - PUT /v1/mongrelkv/pages and handle lookups gated on --mongrel-kv-allow-inline + max_inline_bytes.
  - Cryptographic prefix/slot/SSD cache isolation salt + escaping of caller `mongrelkv:` salt forgery.
"""

from __future__ import annotations

import base64
import collections
import hashlib
import hmac
import inspect
import json
import os
import re
import stat
import struct
import sys
import threading
import zlib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_PAGE_BYTES = 1024 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_HMAC_KEY_FILE_BYTES = 4096
DEFAULT_STORE_BYTES = 512 * 1024 * 1024
DEFAULT_STORE_ENTRIES = 256

_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX8_RE = re.compile(r"^(?:0x)?[0-9a-f]{1,8}$")

_MANIFEST_ALLOWED_KEYS = frozenset({
    "memory_id",
    "revision_id",
    "parent_id",
    "lineage_id",
    "principal_scope",
    "policy_generation",
    "transaction_generation",
    "valid_from_ts",
    "valid_to_ts",
    "content_hash",
    "source_byte_ranges",
    "tokenizer_fingerprint",
    "token_ids",
    "byte_token_map",
    "embedder_fingerprint",
    "representation_kind",
    "model_fingerprint",
    "adapter_fingerprint",
    "layer_set",
    "shape",
    "dtype",
    "quantization",
    "position_contract",
    "payload_reference",
    "checksum",
    "manifest_hmac_hex",
    "manifest_schema",
    "ordered_revisions",
    "prefix_token_sha256",
    "n_pos",
    "tmax",
    "enable_thinking",
    "separator",
    "family",
    "question_sha256",
    "system_prompt_sha256",
    "chunk_spans",
    "rank0_chunk_id",
    "chunk_layout_unknown",
    "constituent_memory_ids",
    "captured_token_origin",
    "base_fingerprint",
})
_BASE_FP_ALLOWED_KEYS = frozenset({
    "schema",
    "base_model_name_or_path",
    "vo_basis_sha256",
    "is_oscar_rv_folded",
    "rotation_kind",
    "rotation_layers",
    "rotation_sha256",
})
_ORDERED_REV_ALLOWED_KEYS = frozenset({
    "memory_id",
    "revision_id",
    "lineage_id",
    "content_hash",
    "valid_from_ts",
    "valid_to_ts",
    "repo_id",
})
_CHUNK_SPAN_ALLOWED_KEYS = frozenset({"id", "start", "end"})
_OFF_EFFORT_VALUES = frozenset({"", "none", "off", "disabled"})
_THINKING_BUDGET_KEYS = (
    "reasoning_budget_tokens",
    "thinking_token_budget",
    "thinking_budget",
    "thinking_budget_tokens",
    "max_thinking_tokens",
    "reasoning_max_tokens",
    "budget_tokens",
)

_MONGRELKV_REQ_KEYS = (
    "mongrel_kv_page_path",
    "mongrel_kv_page",
    "mongrel_kv_page_handle",
    "mongrelkv_page_handle",
    "mongrel_kv_v2_b64",
    "mongrelkv_v2_b64",
    "mongrel_kv_pos_offset",
    "mongrel_kv_tenant",
    "mongrel_kv_crc32",
    "mongrel_kv_sha256",
)


class MongrelKVRequestError(ValueError):
    """Fail-closed MongrelKV error surfaced as HTTP 400 (or 409/507 for store conflicts/capacity)."""

    def __init__(self, message: str, *, code: str = "invalid_request", status: int = 400):
        super().__init__(message)
        self.code = code
        self.status = status


def _import_mongrelkv():
    """Import canonical `mongrelkv` package via PYTHONPATH, $MONGRELKV_PYTHON_DIR, or relative sibling."""
    try:
        import mongrelkv  # type: ignore[import-not-found]
        return mongrelkv
    except ImportError:
        pass
    candidates: list[Path] = []
    env_dir = os.environ.get("MONGRELKV_PYTHON_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    # Relative sibling discovery from <strata>/terminal/serve/mongrelkv.py -> <parent>/mongrelkv/python
    candidates.append(Path(__file__).resolve().parent.parent.parent.parent / "mongrelkv" / "python")
    for cand in candidates:
        if (cand / "mongrelkv" / "__init__.py").is_file():
            s = str(cand)
            if s not in sys.path:
                sys.path.insert(0, s)
            import mongrelkv  # type: ignore[import-not-found]
            return mongrelkv
    raise MongrelKVRequestError(
        "canonical `mongrelkv` Python package not found (install mongrelkv or set MONGRELKV_PYTHON_DIR)",
        code="security_violation",
        status=500,
    )


def _validate_id(val: Any, name: str) -> str:
    if not isinstance(val, str) or not _ID_RE.match(val):
        raise MongrelKVRequestError(f"{name} must be 1..128 safe identifier characters")
    return val


def _check_hex64(val: Any, name: str) -> str:
    if not isinstance(val, str) or not _HEX64_RE.match(val):
        raise MongrelKVRequestError(f"{name} must be a 64-character hex SHA-256 string", code="security_violation")
    return val.lower()


def escape_standard_cache_salt(salt: str) -> str:
    """Prevent standard callers from forging or colliding with `mongrelkv:` cache-isolation namespaces."""
    if salt.startswith("mongrelkv:"):
        return "standard:" + salt
    return salt


def compute_prefix_cache_salt(
    *,
    tenant_id: str,
    pos_offset: int,
    system_prompt_sha256: str,
    vo_basis_sha256: str,
    page_sha256_list: list[str],
) -> str:
    """Exact normative `spec/SECURITY.md §5` prefix-cache isolation salt transcript."""
    if not isinstance(tenant_id, str) or "\x00" in tenant_id:
        raise MongrelKVRequestError("cache salt tenant_id must be a string without NUL bytes", code="security_violation")
    if type(pos_offset) is not int or pos_offset < 0 or pos_offset > 0xFFFFFFFF:
        raise MongrelKVRequestError("cache salt pos_offset must be uint32", code="invalid_request")
    if not isinstance(system_prompt_sha256, str) or "\x00" in system_prompt_sha256:
        raise MongrelKVRequestError(
            "cache salt system_prompt_sha256 must be a string without NUL bytes", code="security_violation"
        )
    if not isinstance(vo_basis_sha256, str) or "\x00" in vo_basis_sha256:
        raise MongrelKVRequestError(
            "cache salt base_fingerprint must be a string without NUL bytes", code="security_violation"
        )
    h = hashlib.sha256()
    h.update(b"mongrelkv:salt_v1:")
    h.update(tenant_id.encode("utf-8"))
    h.update(b"\x00")
    h.update(struct.pack("<I", pos_offset))
    h.update(b"\x00")
    h.update(system_prompt_sha256.strip().lower().encode("utf-8"))
    h.update(b"\x00")
    h.update(vo_basis_sha256.strip().lower().encode("utf-8"))
    for psha in page_sha256_list:
        if not isinstance(psha, str) or "\x00" in psha:
            raise MongrelKVRequestError(
                "cache salt page_sha256 must be a string without NUL bytes", code="security_violation"
            )
        h.update(b"\x00")
        h.update(psha.strip().lower().encode("utf-8"))
    return "mongrelkv:" + h.hexdigest()


def _assert_safe_gen_token(val: str, label: str) -> str:
    if not isinstance(val, str) or not val:
        raise MongrelKVRequestError(f"{label} must be a non-empty string", code="security_violation")
    for ch in val:
        oc = ord(ch)
        if oc <= 0x20 or oc == 0x7F or ch.isspace():
            raise MongrelKVRequestError(
                f"{label} contains forbidden whitespace or control character", code="security_violation"
            )
    return val


def _split_relative_components(req_path: str) -> list[str]:
    if (
        not isinstance(req_path, str)
        or not req_path
        or "\x00" in req_path
        or req_path.startswith("/")
        or req_path.startswith("~")
        or req_path.endswith("/")
        or "\\" in req_path
    ):
        raise MongrelKVRequestError(
            "MongrelKV path must be a clean relative path without NUL, backslashes, '~', or leading/trailing '/'",
            code="security_violation",
        )
    for ch in req_path:
        oc = ord(ch)
        if oc <= 0x20 or oc == 0x7F or ch.isspace():
            raise MongrelKVRequestError(
                "MongrelKV path contains forbidden whitespace or ASCII control character",
                code="security_violation",
            )
    parts = req_path.split("/")
    out: list[str] = []
    for p in parts:
        if not p or p == "." or p == "..":
            raise MongrelKVRequestError("MongrelKV path traversal or empty component rejected", code="security_violation")
        out.append(p)
    return out


def _strict_object_pairs_hook(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise MongrelKVRequestError(f"duplicate JSON object key {k!r}", code="security_violation")
        out[k] = v
    return out


def _parse_strict_json_object(raw: bytes, label: str) -> dict[str, Any]:
    if len(raw) > MAX_MANIFEST_BYTES:
        raise MongrelKVRequestError(f"{label} exceeds {MAX_MANIFEST_BYTES} bytes", code="capacity_exceeded")

    def _reject_const(c: str) -> Any:
        raise MongrelKVRequestError(f"non-standard JSON constant {c!r} in {label}", code="security_violation")

    try:
        obj = json.loads(
            raw.decode("utf-8"),
            object_pairs_hook=_strict_object_pairs_hook,
            parse_constant=_reject_const,
        )
    except MongrelKVRequestError:
        raise
    except Exception as exc:
        raise MongrelKVRequestError(f"malformed {label} JSON: {exc}", code="security_violation") from None
    if not isinstance(obj, dict):
        raise MongrelKVRequestError(f"{label} must be a JSON object", code="security_violation")
    return obj


def _parse_bool_env(names: tuple[str, ...], default: bool = False) -> bool:
    for name in names:
        raw = os.environ.get(name)
        if raw is None or not raw.strip():
            continue
        low = raw.strip().lower()
        if low in ("1", "true", "yes", "on"):
            return True
        if low in ("0", "false", "no", "off"):
            return False
    return default


DEFAULT_PATH_META_CACHE_MAX_ENTRIES = 1024
DEFAULT_PATH_META_CACHE_MAX_BYTES = 16 * 1024 * 1024


@dataclass(frozen=True)
class _FileStatIdentity:
    """POSIX stat identity (dev, ino, size, mtime_ns, ctime_ns)."""

    dev: int
    ino: int
    size: int
    mtime_ns: int
    ctime_ns: int


@dataclass(frozen=True)
class _BundleStatIdentity:
    """Stat identity across page blob and optional manifest / .raw sidecars."""

    matched_dir: str
    page: _FileStatIdentity
    manifest: _FileStatIdentity | None = None
    raw_sidecar: _FileStatIdentity | None = None


def _stat_id_from_stat(st: os.stat_result) -> _FileStatIdentity:
    return _FileStatIdentity(
        dev=int(st.st_dev),
        ino=int(st.st_ino),
        size=int(st.st_size),
        mtime_ns=int(st.st_mtime_ns),
        ctime_ns=int(st.st_ctime_ns),
    )


def _open_confined_parent_dir(base_dir: str, req_path: str) -> tuple[int, str]:
    parts = _split_relative_components(req_path)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)

    try:
        bst = os.lstat(base_dir)
    except OSError as exc:
        raise MongrelKVRequestError(f"allowed directory unavailable: {exc.strerror or exc}", code="security_violation") from None
    if stat.S_ISLNK(bst.st_mode) or not stat.S_ISDIR(bst.st_mode):
        raise MongrelKVRequestError("allowed directory must be a real non-symlink directory", code="security_violation")

    dir_fd = -1
    try:
        dir_fd = os.open(base_dir, dir_flags | nofollow)
        for comp in parts[:-1]:
            try:
                next_fd = os.open(comp, dir_flags | nofollow, dir_fd=dir_fd)
            except FileNotFoundError:
                raise
            except OSError as exc:
                raise MongrelKVRequestError(
                    f"intermediate path component rejected ({exc.strerror or exc})", code="security_violation"
                ) from None
            os.close(dir_fd)
            dir_fd = next_fd
        out_fd = dir_fd
        dir_fd = -1
        return out_fd, parts[-1]
    finally:
        if dir_fd >= 0:
            os.close(dir_fd)


def _stat_confined_single_dir(base_dir: str, req_path: str, max_bytes: int) -> _FileStatIdentity:
    """Component-wise POSIX O_NOFOLLOW directory walk + follow_symlinks=False stat (S_ISREG, bounded size)."""
    dir_fd, leaf_name = _open_confined_parent_dir(base_dir, req_path)
    try:
        try:
            st = os.stat(leaf_name, dir_fd=dir_fd, follow_symlinks=False)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MongrelKVRequestError(
                f"confined file stat rejected ({exc.strerror or exc})", code="security_violation"
            ) from None
        if stat.S_ISLNK(st.st_mode):
            raise MongrelKVRequestError("refusing symlinked MongrelKV target", code="security_violation")
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError("MongrelKV target is not a regular file (FIFO/device/dir rejected)", code="security_violation")
        if st.st_size > max_bytes:
            raise MongrelKVRequestError(f"file exceeds maximum size ({max_bytes} bytes)", code="capacity_exceeded")
        return _stat_id_from_stat(st)
    finally:
        os.close(dir_fd)


def _read_confined_single_dir_with_id(
    base_dir: str, req_path: str, max_bytes: int
) -> tuple[bytes, _FileStatIdentity | None]:
    """Component-wise POSIX openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + pre/post fstat(S_ISREG)."""
    dir_fd, leaf_name = _open_confined_parent_dir(base_dir, req_path)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    cloexec = getattr(os, "O_CLOEXEC", 0)
    leaf_fd = -1
    try:
        try:
            leaf_fd = os.open(leaf_name, os.O_RDONLY | nofollow | nonblock | cloexec, dir_fd=dir_fd)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MongrelKVRequestError(
                f"confined file open rejected ({exc.strerror or exc})", code="security_violation"
            ) from None

        st_pre = os.fstat(leaf_fd)
        if not stat.S_ISREG(st_pre.st_mode):
            raise MongrelKVRequestError("MongrelKV target is not a regular file (FIFO/device/dir rejected)", code="security_violation")
        if st_pre.st_size > max_bytes:
            raise MongrelKVRequestError(f"file exceeds maximum size ({max_bytes} bytes)", code="capacity_exceeded")
        id_pre = _stat_id_from_stat(st_pre)

        chunks: list[bytes] = []
        total = 0
        read_sz = max(64 * 1024, min(st_pre.st_size if st_pre.st_size > 0 else 1024 * 1024, 32 * 1024 * 1024))
        while True:
            chunk = os.read(leaf_fd, min(read_sz, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise MongrelKVRequestError(f"file grew past maximum size ({max_bytes} bytes)", code="capacity_exceeded")
            chunks.append(chunk)
        data = b"" if not chunks else (chunks[0] if len(chunks) == 1 else b"".join(chunks))

        file_id: _FileStatIdentity | None = None
        st_post = os.fstat(leaf_fd)
        if stat.S_ISREG(st_post.st_mode):
            id_post = _stat_id_from_stat(st_post)
            if id_pre == id_post and len(data) == id_post.size:
                file_id = id_post
        return data, file_id
    finally:
        if leaf_fd >= 0:
            os.close(leaf_fd)
        os.close(dir_fd)


def _read_confined_single_dir(base_dir: str, req_path: str, max_bytes: int) -> bytes:
    """Component-wise POSIX openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + fstat(S_ISREG) confined read."""
    data, _ = _read_confined_single_dir_with_id(base_dir, req_path, max_bytes)
    return data


def load_hmac_key_file(path: str | Path) -> bytes:
    """Load an HMAC verification key from a 0600 regular file using O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC."""
    key_path = str(path).strip()
    if not key_path or "\x00" in key_path:
        raise MongrelKVRequestError("--mongrel-kv-hmac-key-file path must be non-empty", code="security_violation")
    flags = os.O_RDONLY
    for flag_name in ("O_NOFOLLOW", "O_NONBLOCK", "O_CLOEXEC"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(key_path, flags)
    except OSError as exc:
        raise MongrelKVRequestError(
            f"failed to open --mongrel-kv-hmac-key-file {key_path!r} safely: {exc}",
            code="security_violation",
        ) from None
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file must be a regular file: {key_path!r}",
                code="security_violation",
            )
        if (st.st_mode & 0o077) != 0:
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file {key_path!r} must have owner-only permissions (0600)",
                code="security_violation",
            )
        if st.st_size > MAX_HMAC_KEY_FILE_BYTES:
            raise MongrelKVRequestError(
                f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes",
                code="security_violation",
            )
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, MAX_HMAC_KEY_FILE_BYTES + 1 - total)
            if not chunk:
                break
            total += len(chunk)
            if total > MAX_HMAC_KEY_FILE_BYTES:
                raise MongrelKVRequestError(
                    f"--mongrel-kv-hmac-key-file {key_path!r} exceeds {MAX_HMAC_KEY_FILE_BYTES} bytes",
                    code="security_violation",
                )
            chunks.append(chunk)
    finally:
        os.close(fd)
    key = b"".join(chunks).rstrip(b"\r\n")
    if not key:
        raise MongrelKVRequestError(f"--mongrel-kv-hmac-key-file {key_path!r} is empty", code="security_violation")
    return key


def _strip_ext(path: str) -> str:
    slash = path.rfind("/")
    dot = path.rfind(".")
    if dot < 0 or (slash >= 0 and dot < slash):
        return path
    return path[:dot]


@dataclass
class MongrelKVPolicy:
    allowed_dirs: tuple[str, ...] = ()
    allow_inline_pages: bool = False
    max_inline_bytes: int = MAX_PAGE_BYTES
    hmac_key: bytes | None = None
    hmac_key_file: str | None = None
    require_hmac: bool = False
    expected_system_prompt_sha256: str | None = None
    require_system_prompt_sha256: bool = False
    expected_base_fingerprint: str | None = None
    require_base_fingerprint: bool = False
    expected_is_oscar_rv_folded: bool | None = None
    expected_model_fingerprint: str | None = None
    expected_tokenizer_fingerprint: str | None = None
    expected_adapter_fingerprint: str | None = None
    immutable_page_cache: bool = False
    strict_disk_reverify: bool = False
    path_meta_cache_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES
    path_meta_cache_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES
    immutable_page_cache_max_entries: int = 256
    immutable_page_cache_max_bytes: int = 64 * 1024 * 1024
    digest_cache_max_entries: int = 512
    digest_cache_max_bytes: int = 64 * 1024 * 1024
    hydrated_cache_max_bytes: int = 2 * 1024 * 1024 * 1024
    gpu_cache_max_bytes: int = 2 * 1024 * 1024 * 1024

    @property
    def enabled(self) -> bool:
        return bool(self.allowed_dirs) or self.allow_inline_pages

    @property
    def manifest_required(self) -> bool:
        return bool(
            self.require_hmac
            or self.hmac_key is not None
            or self.require_system_prompt_sha256
            or self.expected_system_prompt_sha256
            or self.require_base_fingerprint
            or self.expected_base_fingerprint
            or self.expected_is_oscar_rv_folded is not None
        )

    def policy_digest(self) -> str:
        """Deterministic SHA-256 of security policy configuration (never exposes raw HMAC key)."""
        h = hashlib.sha256()
        h.update(b"strata:mk_policy_v1:")
        hmac_fp = ""
        if self.hmac_key is not None:
            raw_hmac = self.hmac_key if isinstance(self.hmac_key, (bytes, bytearray)) else str(self.hmac_key).encode("utf-8")
            hmac_fp = hashlib.sha256(raw_hmac).hexdigest()
        parts = (
            f"dirs={'|'.join(str(d) for d in self.allowed_dirs)}",
            f"inline={int(self.allow_inline_pages)}",
            f"max_in={int(self.max_inline_bytes)}",
            f"hmac_fp={hmac_fp}",
            f"req_hmac={int(self.require_hmac)}",
            f"sp={self.expected_system_prompt_sha256 or ''}",
            f"req_sp={int(self.require_system_prompt_sha256)}",
            f"bf={self.expected_base_fingerprint or ''}",
            f"req_bf={int(self.require_base_fingerprint)}",
            f"folded={'' if self.expected_is_oscar_rv_folded is None else int(self.expected_is_oscar_rv_folded)}",
            f"mf={self.expected_model_fingerprint or ''}",
            f"tf={self.expected_tokenizer_fingerprint or ''}",
            f"af={self.expected_adapter_fingerprint or ''}",
        )
        for part in parts:
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()

    def to_engine_args(self) -> list[str]:
        """Translate server MongrelKV policy into Strata `strata` engine CLI flags (empty when disabled)."""
        if not self.enabled:
            return []
        args: list[str] = []
        for d in self.allowed_dirs:
            args.extend(["--enable-mongrel-kv-dir", str(d)])
        if self.allow_inline_pages:
            args.append("--mongrel-kv-allow-inline")
        if self.max_inline_bytes != MAX_PAGE_BYTES:
            args.extend(["--mongrel-kv-max-inline-bytes", str(int(self.max_inline_bytes))])
        if self.hmac_key_file:
            args.extend(["--mongrel-kv-hmac-key-file", str(self.hmac_key_file)])
        elif self.hmac_key is not None:
            args.extend(["--mongrel-kv-hmac-key", self.hmac_key.decode("utf-8")])
        if self.require_hmac:
            args.append("--mongrel-kv-require-hmac")
        if self.expected_system_prompt_sha256:
            args.extend(["--mongrel-kv-system-prompt-sha256", self.expected_system_prompt_sha256])
        if self.require_system_prompt_sha256:
            args.append("--mongrel-kv-require-system-prompt-sha256")
        if self.expected_base_fingerprint:
            args.extend(["--mongrel-kv-base-fingerprint", self.expected_base_fingerprint])
        if self.require_base_fingerprint:
            args.append("--mongrel-kv-require-base-fingerprint")
        if self.expected_is_oscar_rv_folded is not None:
            args.extend([
                "--mongrel-kv-expected-oscar-rv-folded",
                "true" if self.expected_is_oscar_rv_folded else "false",
            ])
        if self.expected_model_fingerprint:
            args.extend(["--mongrel-kv-model-fingerprint", self.expected_model_fingerprint])
        if self.expected_tokenizer_fingerprint:
            args.extend(["--mongrel-kv-tokenizer-fingerprint", self.expected_tokenizer_fingerprint])
        if self.expected_adapter_fingerprint:
            args.extend(["--mongrel-kv-adapter-fingerprint", self.expected_adapter_fingerprint])
        if self.immutable_page_cache:
            args.append("--mongrel-kv-immutable-page-cache")
        if self.strict_disk_reverify:
            args.append("--mongrel-kv-strict-disk-reverify")
        if self.hydrated_cache_max_bytes != 2 * 1024 * 1024 * 1024:
            args.extend(["--mongrel-kv-cache-max-bytes", str(max(0, int(self.hydrated_cache_max_bytes)))])
        if self.gpu_cache_max_bytes != 2 * 1024 * 1024 * 1024:
            args.extend(["--mongrel-kv-gpu-cache-max-bytes", str(max(0, int(self.gpu_cache_max_bytes)))])
        return args


@dataclass(frozen=True)
class _ValidatedPageSummary:
    """Compact validated page metadata extracted without materializing full FP32 MKKV arrays."""

    page_format: str
    n_tokens: int
    n_layers: int
    has_local_swa: bool
    mkkv_layer_ids: tuple[int, ...] | None = None
    mkkv_is_mixed_v2: bool = False
    mkkv_page_quant: Any = None
    mkkv_n_kv_heads: int = 0
    hybrid_n_pos: int = 0
    hybrid_tmax: int = 0
    model_fingerprint: str | None = None
    tokenizer_fingerprint: str | None = None
    adapter_fingerprint: str | None = None
    prefix_token_sha256: str | None = None


@dataclass(frozen=True)
class StoredPage:
    tenant_id: str
    handle: str
    page_format: str
    sha256: str
    crc32: int
    n_tokens: int
    n_layers: int
    has_local_swa: bool
    blob: bytes = field(repr=False)
    model_fingerprint: str | None = None
    tokenizer_fingerprint: str | None = None
    adapter_fingerprint: str | None = None
    prefix_token_sha256: str | None = None


def _parse_expected_crc32(expected: int | str, *, code: str = "security_violation") -> int:
    if isinstance(expected, bool):
        raise MongrelKVRequestError("expected_crc32 must be an int or hex string", code=code)
    if isinstance(expected, int):
        if expected < 0 or expected > 0xFFFFFFFF:
            raise MongrelKVRequestError(f"expected_crc32 {expected} out of uint32 range", code=code)
        return expected
    if isinstance(expected, str):
        norm = expected.strip().lower()
        if not _HEX8_RE.match(norm):
            raise MongrelKVRequestError(f"Invalid CRC32 hex string {expected!r}", code=code)
        return int(norm, 16)
    raise MongrelKVRequestError("expected_crc32 must be an int or hex string", code=code)


def _normalize_fp_value(val: Any, label: str) -> str:
    if isinstance(val, (bytes, bytearray)):
        if len(val) != 32:
            raise MongrelKVRequestError(f"{label} bytes length {len(val)} != 32", code="security_violation")
        return bytes(val).hex()
    if not isinstance(val, str) or not val.strip():
        raise MongrelKVRequestError(f"{label} must be a non-empty string or 32 bytes", code="security_violation")
    stripped = val.strip()
    low = stripped.lower()
    return low if _HEX64_RE.match(low) else stripped


def _validate_mkkv_summary(
    mk: Any,
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
) -> _ValidatedPageSummary:
    """Strictly validate an MKKV v1/v2 binary page without materializing FP32 K/V arrays.

    Enforces 100% of header, scope, version, flags, descriptor, decompression-bomb, trailing-byte,
    and quantized/BF16 finiteness & canonical checks directly over zero-copy memoryviews.
    """
    import numpy as np  # lazy import: zero overhead when MongrelKV is disabled

    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise ValueError("MKKV payload must be bytes")
    mv = memoryview(blob)
    if mv.ndim != 1 or mv.format != "B":
        mv = mv.cast("B")
    total_len = len(mv)
    resolve_blob = getattr(mk, "resolve_max_blob_bytes", None)
    max_blob = int(resolve_blob()) if callable(resolve_blob) else int(mk.MAX_MONGREL_KV_BLOB_BYTES)
    resolve_decoded = getattr(mk, "resolve_max_decoded_bytes", None)
    max_decoded = int(resolve_decoded()) if callable(resolve_decoded) else int(mk.MAX_DECODED_BYTES)
    if total_len > max_blob:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_len > hard_max
            else f"set MONGRELKV_MAX_BLOB_BYTES to at least {total_len} to override"
        )
        raise ValueError(
            f"MKKV blob length {total_len} exceeds {max_blob} bytes ({hint})"
        )
    if total_len < mk.MKKV_HEADER_BYTES:
        raise ValueError(f"MKKV blob truncated: {total_len} < {mk.MKKV_HEADER_BYTES}-byte header")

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
    ) = struct.unpack_from("<4sHBBHHIHH", mv, 0)

    if magic != mk.MKKV_MAGIC:
        raise ValueError(f"MKKV magic mismatch: got {magic!r}, expected {mk.MKKV_MAGIC!r}")
    if flags != 0:
        raise ValueError(f"Unsupported non-zero MKKV flags 0x{flags:04x}")
    is_generic_global = scope_id == 8
    if is_generic_global:
        if strict_bolt_geometry:
            raise ValueError("MKKV scope_id 8 ('generic_global') is incompatible with strict_bolt_geometry=True")
        scope = "generic_global"
        if n_layers < 1 or n_layers > 64:
            raise ValueError(f"MKKV generic_global n_layers ({n_layers}) must be in 1..=64")
        exp_layers = None
    else:
        if scope_id not in mk.WIRE_ID_TO_SCOPE:
            raise ValueError(f"Unknown MKKV scope_id {scope_id}")
        scope = mk.WIRE_ID_TO_SCOPE[scope_id]
        exp_layers = mk.SCOPE_LAYERS[scope]
        if n_layers != len(exp_layers):
            raise ValueError(f"MKKV n_layers ({n_layers}) != expected {len(exp_layers)} for scope {scope!r}")
    if n_tokens == 0 or n_kv_heads == 0:
        raise ValueError(f"MKKV invalid geometry n_tokens={n_tokens} n_kv_heads={n_kv_heads}")
    if strict_bolt_geometry and n_kv_heads != mk.BOLT_KV_HEADS:
        raise ValueError(f"MKKV n_kv_heads ({n_kv_heads}) does not match Bolt E4B ({mk.BOLT_KV_HEADS})")

    if version == mk.MKKV_VERSION_V1:
        is_mixed_v2 = False
        page_quant = mk.KvQuantKind.from_v1_u8(quant_byte)
        if group_size != page_quant.group_size:
            raise ValueError(f"MKKV v1 group_size ({group_size}) != expected {page_quant.group_size}")
        desc_size = mk.MKKV_V1_LAYER_DESC_BYTES
    elif version == mk.MKKV_VERSION_V2:
        is_mixed_v2 = True
        page_quant = mk.KvQuantKind.BF16
        if quant_byte != mk.MKKV_QUANT_MIXED_V2:
            raise ValueError(f"MKKV v2 header quant_id (0x{quant_byte:02x}) must be 0xFF")
        if group_size != 0:
            raise ValueError(f"MKKV v2 header group_size ({group_size}) must be 0")
        desc_size = mk.MKKV_V2_LAYER_DESC_BYTES
    else:
        raise ValueError(f"Unsupported MKKV version {version} (expected 1 or 2)")

    bf16_kind = mk.KvQuantKind.BF16
    int8_kind = mk.KvQuantKind.INT8_G32
    int4_kind = mk.KvQuantKind.INT4_G32
    u16_bf16_exp = np.uint16(0x7F80)
    u16_f16_exp = np.uint16(0x7C00)
    u16_sign = np.uint16(0x8000)
    i8_min = np.int8(-128)

    def _check_tensor_view(d_view: memoryview, s_view: memoryview, lq: Any) -> None:
        if lq == bf16_kind:
            u16 = np.frombuffer(d_view, dtype="<u2")
            # L2-cache-friendly chunks avoid allocating a full-layer temporary mask buffer.
            step = 262144
            for off in range(0, u16.size, step):
                sl = u16[off : off + step]
                if np.any((sl & u16_bf16_exp) == u16_bf16_exp):
                    raise ValueError("BF16 payload contains non-finite value")
            return
        scales_u16 = np.frombuffer(s_view, dtype="<u2")
        if np.any((scales_u16 & u16_f16_exp) == u16_f16_exp):
            raise ValueError("MKKV scales contain non-finite FP16 value")
        if lq == int8_kind:
            if np.any((scales_u16 & u16_sign) != 0):
                raise ValueError("MKKV int8_g32 contains negative FP16 scale")
            q_i8 = np.frombuffer(d_view, dtype=np.int8).reshape(-1, 32)
            step = 8192
            for off in range(0, q_i8.shape[0], step):
                q_sl = q_i8[off : off + step]
                if np.any(q_sl == i8_min):
                    raise ValueError("MKKV int8_g32 contains non-canonical quantized value -128")
                s_sl = scales_u16[off : off + step]
                zero_scales = s_sl == 0
                if np.any(zero_scales) and np.any(q_sl[zero_scales] != 0):
                    raise ValueError("MKKV int8_g32 has zero scale with non-zero quantized element")
            return
        if lq == int4_kind:
            return
        raise ValueError(f"Unsupported MKKV quant kind {lq!r}")

    pos = mk.MKKV_HEADER_BYTES
    total_decoded_bytes = 0
    observed_lids: list[int] = []
    tensor_slices: list[tuple[int, int, int, int, int, Any]] = []
    prev_lid = -1
    for idx in range(n_layers):
        if pos + desc_size > total_len:
            raise ValueError(f"MKKV truncated layer descriptor at index {idx}")
        if not is_mixed_v2:
            lid, hd, is_glob_b, res, k_len, v_len, ks_len, vs_len = struct.unpack_from("<HHBBIIII", mv, pos)
            if is_glob_b > 1:
                raise ValueError(f"MKKV v1 invalid is_global byte {is_glob_b}")
            if res != 0:
                raise ValueError(f"MKKV v1 layer {lid} non-zero reserved byte 0x{res:02x}")
            if is_generic_global:
                if is_glob_b != 1:
                    raise ValueError(f"MKKV v1 generic_global layer {lid} requires is_global=1, got {is_glob_b}")
                exp_glob = True
            else:
                exp_lid = exp_layers[idx]
                exp_glob = mk.is_global_layer(exp_lid)
                if (is_glob_b == 1) != exp_glob:
                    raise ValueError(f"MKKV v1 layer {lid} is_global={is_glob_b == 1} != expected {exp_glob}")
            lq = page_quant
        else:
            lid, hd, lq_byte, lgs, res0, res1, k_len, v_len, ks_len, vs_len = struct.unpack_from(
                "<HHBBBBIIII", mv, pos
            )
            lq = mk.KvQuantKind.from_v2_u8(lq_byte)
            if lgs != lq.group_size:
                raise ValueError(f"MKKV v2 layer {lid} layer_group_size ({lgs}) != expected {lq.group_size}")
            if res0 != 0 or res1 != 0:
                raise ValueError(f"MKKV v2 layer {lid} non-zero reserved bytes ({res0}, {res1})")
            exp_glob = True if is_generic_global else mk.is_global_layer(exp_layers[idx])
        pos += desc_size

        if is_generic_global:
            if lid <= prev_lid:
                raise ValueError(f"MKKV generic_global layer[{idx}] id ({lid}) must be strictly ascending after {prev_lid}")
            prev_lid = lid
        else:
            exp_lid = exp_layers[idx]
            if lid != exp_lid:
                raise ValueError(f"MKKV layer[{idx}] id ({lid}) != expected {exp_lid} for scope {scope!r}")
        observed_lids.append(int(lid))
        if hd <= 0 or hd > mk.MAX_HEAD_DIM:
            raise ValueError(f"Invalid MKKV head_dim {hd} (must be in 1..={mk.MAX_HEAD_DIM})")
        if strict_bolt_geometry:
            exp_hd = mk.BOLT_GLOBAL_HEAD_DIM if exp_glob else mk.BOLT_LOCAL_HEAD_DIM
            if hd != exp_hd:
                raise ValueError(f"MKKV layer {lid} head_dim ({hd}) != expected Bolt E4B {exp_hd}")

        n_el = n_tokens * n_kv_heads * hd
        if lq == bf16_kind:
            exp_dlen, exp_slen = n_el * 2, 0
        else:
            if hd % 32 != 0:
                raise ValueError(f"MKKV {lq.label} head_dim ({hd}) must be a multiple of 32")
            exp_slen = (n_el // 32) * 2
            if lq == int8_kind:
                exp_dlen = n_el
            elif lq == int4_kind:
                if n_el % 2 != 0:
                    raise ValueError("MKKV int4_g32 element count must be even")
                exp_dlen = n_el // 2
            else:
                raise ValueError(f"Unsupported MKKV quant kind {lq!r}")

        if k_len != exp_dlen or v_len != exp_dlen:
            raise ValueError(f"MKKV layer {lid} k/v byte lengths ({k_len}/{v_len}) != expected {exp_dlen}")
        if ks_len != exp_slen or vs_len != exp_slen:
            raise ValueError(f"MKKV layer {lid} scale byte lengths ({ks_len}/{vs_len}) != expected {exp_slen}")
        need = k_len + v_len + ks_len + vs_len
        if pos + need > total_len:
            raise ValueError(f"MKKV layer {lid} truncated payload: need {need} bytes at offset {pos}")
        total_decoded_bytes += n_el * 8

        k_start = pos
        v_start = k_start + k_len
        ks_start = v_start + v_len
        vs_start = ks_start + ks_len
        pos = vs_start + vs_len
        tensor_slices.append((k_start, v_start, ks_start, vs_start, pos, lq))

    if pos != total_len:
        raise ValueError(f"MKKV trailing bytes after payload: {total_len - pos} unexpected byte(s)")
    if total_decoded_bytes > max_decoded:
        hard_max = int(getattr(mk, "_MAX_CONFIGURABLE_BYTE_LIMIT", 1 << 40))
        hint = (
            f"exceeds hard maximum {hard_max} bytes"
            if total_decoded_bytes > hard_max
            else f"set MONGRELKV_MAX_DECODED_BYTES to at least {total_decoded_bytes} to override"
        )
        raise ValueError(
            f"MKKV decoded FP32 size {total_decoded_bytes} exceeds {max_decoded} bytes ({hint})"
        )
    for k_start, v_start, ks_start, vs_start, end_pos, lq in tensor_slices:
        _check_tensor_view(mv[k_start:v_start], mv[ks_start:vs_start], lq)
        _check_tensor_view(mv[v_start:ks_start], mv[vs_start:end_pos], lq)

    return _ValidatedPageSummary(
        page_format="mkkv",
        n_tokens=int(n_tokens),
        n_layers=int(len(observed_lids)),
        has_local_swa=False if is_generic_global else bool(mk.scope_has_local_layers(scope)),
        mkkv_layer_ids=tuple(observed_lids),
        mkkv_is_mixed_v2=is_mixed_v2,
        mkkv_page_quant=page_quant,
        mkkv_n_kv_heads=int(n_kv_heads),
    )


def _parse_hybrid_metadata_only(
    mk: Any,
    blob: bytes | bytearray | memoryview,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = False,
) -> Any:
    """Parse MHSP/CHSP metadata with `decode_tensors=False` (zero CPU FP32 recurrent/KV decode)."""
    meta_fn = getattr(mk, "parse_mongrelkv_page_metadata", None)
    if callable(meta_fn):
        return meta_fn(
            blob,
            strict_bolt_geometry=strict_bolt_geometry,
            validate_numeric=validate_numeric,
        )
    parse_fn = mk.parse_mongrelkv_page
    try:
        params = inspect.signature(parse_fn).parameters
    except (TypeError, ValueError):
        params = {}
    kw: dict[str, Any] = {"strict_bolt_geometry": strict_bolt_geometry}
    if "decode_tensors" in params:
        kw["decode_tensors"] = False
    if "decode_recurrent_states" in params:
        kw["decode_recurrent_states"] = False
    if "validate_numeric" in params:
        kw["validate_numeric"] = validate_numeric
    return parse_fn(blob, **kw)


def _validate_page_summary(
    mk: Any,
    blob: bytes,
    *,
    strict_bolt_geometry: bool = False,
    validate_numeric: bool = False,
) -> _ValidatedPageSummary:
    """Validate any MKKV/MHSP/CHSP page with ZERO FP32 recurrent or KV tensor materialization."""
    if not isinstance(blob, (bytes, bytearray, memoryview)) or len(blob) < 4:
        raise ValueError("MongrelKV payload must be bytes with at least 4 magic bytes")
    magic = bytes(blob[:4])
    if magic == mk.MKKV_MAGIC:
        return _validate_mkkv_summary(mk, blob, strict_bolt_geometry=strict_bolt_geometry)
    page = _parse_hybrid_metadata_only(
        mk,
        blob,
        strict_bolt_geometry=strict_bolt_geometry,
        validate_numeric=validate_numeric,
    )
    if isinstance(page, mk.Qwen4StatePage):
        env = page.envelope
        hdr = page.header
        return _ValidatedPageSummary(
            page_format="mhsp",
            n_tokens=int(env.n_pos),
            n_layers=int(hdr.n_layers) + int(hdr.has_mtp),
            has_local_swa=False,
            hybrid_n_pos=int(env.n_pos),
            hybrid_tmax=int(env.tmax),
            model_fingerprint=env.model_fingerprint.hex(),
            tokenizer_fingerprint=env.tokenizer_fingerprint.hex(),
            adapter_fingerprint=env.adapter_fingerprint.hex(),
            prefix_token_sha256=env.prefix_token_sha256.hex(),
        )
    if isinstance(page, mk.CascadeStatePage):
        env = page.envelope
        hdr = page.header
        return _ValidatedPageSummary(
            page_format="chsp",
            n_tokens=int(env.n_pos),
            n_layers=int(hdr.n_mamba) + int(hdr.n_attn),
            has_local_swa=False,
            hybrid_n_pos=int(env.n_pos),
            hybrid_tmax=int(env.tmax),
            model_fingerprint=env.model_fingerprint.hex(),
            tokenizer_fingerprint=env.tokenizer_fingerprint.hex(),
            adapter_fingerprint=env.adapter_fingerprint.hex(),
            prefix_token_sha256=env.prefix_token_sha256.hex(),
        )
    raise ValueError("unrecognized parsed MongrelKV page type")


def _summary_from_stored(stored: StoredPage) -> _ValidatedPageSummary:
    return _ValidatedPageSummary(
        page_format=stored.page_format,
        n_tokens=stored.n_tokens,
        n_layers=stored.n_layers,
        has_local_swa=stored.has_local_swa,
        model_fingerprint=stored.model_fingerprint,
        tokenizer_fingerprint=stored.tokenizer_fingerprint,
        adapter_fingerprint=stored.adapter_fingerprint,
        prefix_token_sha256=stored.prefix_token_sha256,
    )


def _verify_digests_and_policy(
    mk: Any,
    summary: _ValidatedPageSummary,
    *,
    page_sha: str,
    page_crc: int,
    policy: MongrelKVPolicy | None,
    manifest: Mapping[str, Any] | None = None,
    expected_crc32: int | str | None = None,
    expected_sha256: str | None = None,
    digest_error_code: str = "security_violation",
) -> None:
    """Verify caller digest pins, manifest/page structural bindings, and policy fingerprints without re-hashing."""
    if expected_crc32 is not None:
        want_crc = _parse_expected_crc32(expected_crc32, code=digest_error_code)
        if not hmac.compare_digest(f"{page_crc:08x}", f"{want_crc:08x}"):
            raise MongrelKVRequestError(
                f"MongrelKV CRC32 mismatch: got 0x{page_crc:08x}, expected 0x{want_crc:08x}",
                code=digest_error_code,
            )
    if expected_sha256 is not None:
        want_sha = _check_hex64(expected_sha256, "expected_sha256")
        if not hmac.compare_digest(page_sha, want_sha):
            raise MongrelKVRequestError("MongrelKV payload SHA-256 mismatch", code=digest_error_code)

    if manifest is not None:
        if summary.page_format == "mkkv":
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != "mongrel_kv":
                raise MongrelKVRequestError(
                    f"MongrelKV manifest representation_kind {rep_k!r} != 'mongrel_kv'",
                    code="security_violation",
                )
            raw_ls = manifest.get("layer_set")
            if raw_ls is not None and raw_ls != []:
                if not isinstance(raw_ls, list) or any(
                    isinstance(x, bool) or not isinstance(x, int) for x in raw_ls
                ):
                    raise MongrelKVRequestError(
                        "MongrelKV manifest layer_set must be a list of integers",
                        code="security_violation",
                    )
                if summary.mkkv_layer_ids is not None and tuple(raw_ls) != summary.mkkv_layer_ids:
                    raise MongrelKVRequestError(
                        "MongrelKV manifest layer_set does not match binary payload",
                        code="security_violation",
                    )
            if summary.mkkv_is_mixed_v2:
                exp_quants, exp_dtype = ("mixed_v2",), "mixed_v2"
            elif summary.mkkv_page_quant == mk.KvQuantKind.BF16:
                exp_quants, exp_dtype = ("none", "bf16"), "bf16"
            elif summary.mkkv_page_quant == mk.KvQuantKind.INT8_G32:
                exp_quants, exp_dtype = ("int8_g32",), "int8"
            else:
                exp_quants, exp_dtype = ("int4_g32",), "int4"
            mq = manifest.get("quantization")
            if isinstance(mq, str) and mq and mq not in exp_quants:
                raise MongrelKVRequestError(
                    f"MongrelKV manifest quantization {mq!r} not in {exp_quants!r}",
                    code="security_violation",
                )
            md = manifest.get("dtype")
            if isinstance(md, str) and md and md != exp_dtype:
                raise MongrelKVRequestError(
                    f"MongrelKV manifest dtype {md!r} != {exp_dtype!r}",
                    code="security_violation",
                )
            raw_shape = manifest.get("shape")
            if raw_shape is not None and raw_shape != []:
                exp_shape = [summary.n_layers, summary.n_tokens, summary.mkkv_n_kv_heads]
                if (
                    not isinstance(raw_shape, list)
                    or any(isinstance(x, bool) or not isinstance(x, int) for x in raw_shape)
                    or raw_shape != exp_shape
                ):
                    raise MongrelKVRequestError(
                        f"MongrelKV manifest shape {raw_shape!r} != {exp_shape!r}",
                        code="security_violation",
                    )
        else:
            if manifest.get("captured_token_origin") not in (None, 0):
                raise MongrelKVRequestError(
                    f"Hybrid manifest captured_token_origin must be 0, got {manifest.get('captured_token_origin')!r}",
                    code="security_violation",
                )
            exp_family = "qwen4" if summary.page_format == "mhsp" else "cascade"
            exp_rep = "qwen4_hybrid_state" if summary.page_format == "mhsp" else "cascade_hybrid_state"
            if manifest.get("family") is not None and manifest["family"] != exp_family:
                raise MongrelKVRequestError(
                    f"Hybrid manifest family {manifest['family']!r} != {exp_family!r}",
                    code="security_violation",
                )
            rep_k = manifest.get("representation_kind")
            if isinstance(rep_k, str) and rep_k and rep_k != exp_rep:
                raise MongrelKVRequestError(
                    f"Hybrid manifest representation_kind {rep_k!r} != {exp_rep!r}",
                    code="security_violation",
                )
            if manifest.get("n_pos") is not None:
                m_npos = manifest["n_pos"]
                if isinstance(m_npos, bool) or not isinstance(m_npos, int) or m_npos != summary.hybrid_n_pos:
                    raise MongrelKVRequestError(
                        f"Hybrid manifest n_pos {m_npos!r} != envelope {summary.hybrid_n_pos}",
                        code="security_violation",
                    )
            if manifest.get("tmax") is not None:
                m_tmax = manifest["tmax"]
                if isinstance(m_tmax, bool) or not isinstance(m_tmax, int) or m_tmax != summary.hybrid_tmax:
                    raise MongrelKVRequestError(
                        f"Hybrid manifest tmax {m_tmax!r} != envelope {summary.hybrid_tmax}",
                        code="security_violation",
                    )
            if manifest.get("prefix_token_sha256") is not None:
                want_pt = _check_hex64(manifest["prefix_token_sha256"], "manifest.prefix_token_sha256")
                if not summary.prefix_token_sha256 or not hmac.compare_digest(summary.prefix_token_sha256, want_pt):
                    raise MongrelKVRequestError(
                        "Hybrid manifest prefix_token_sha256 does not match envelope",
                        code="security_violation",
                    )

    if policy is None:
        return

    is_hybrid = summary.page_format in ("mhsp", "chsp")
    if is_hybrid:
        for exp_val, got_val, label, mkey in (
            (policy.expected_model_fingerprint, summary.model_fingerprint, "model_fingerprint", "model_fingerprint"),
            (policy.expected_tokenizer_fingerprint, summary.tokenizer_fingerprint, "tokenizer_fingerprint", "tokenizer_fingerprint"),
            (policy.expected_adapter_fingerprint, summary.adapter_fingerprint, "adapter_fingerprint", "adapter_fingerprint"),
        ):
            if not exp_val:
                continue
            want = _check_hex64(exp_val, f"expected_{label}")
            if not got_val or not hmac.compare_digest(got_val, want):
                raise MongrelKVRequestError(f"hybrid page {label} mismatch", code="security_violation")
            if isinstance(manifest, Mapping) and manifest.get(mkey) is not None:
                got_m = _check_hex64(manifest.get(mkey), f"manifest.{mkey}")
                if not hmac.compare_digest(got_m, want):
                    raise MongrelKVRequestError(f"manifest {mkey} mismatch", code="security_violation")
    else:
        for exp_val, label, mkey in (
            (policy.expected_model_fingerprint, "model_fingerprint", "model_fingerprint"),
            (policy.expected_tokenizer_fingerprint, "tokenizer_fingerprint", "tokenizer_fingerprint"),
            (policy.expected_adapter_fingerprint, "adapter_fingerprint", "adapter_fingerprint"),
        ):
            if not exp_val:
                continue
            want_s = _normalize_fp_value(exp_val, f"expected_{label}")
            got_raw = manifest.get(mkey) if isinstance(manifest, Mapping) else None
            if not isinstance(got_raw, str) or not got_raw.strip():
                raise MongrelKVRequestError(
                    f"expected_{label} requires manifest {mkey} for MKKV pages",
                    code="security_violation",
                )
            got_s = _normalize_fp_value(got_raw, f"manifest.{mkey}")
            if not hmac.compare_digest(got_s, want_s):
                raise MongrelKVRequestError(f"manifest {mkey} mismatch", code="security_violation")


class _BoundedLruCache:
    """Thread-safe bounded LRU cache accounting both entry count and approximate byte budget."""

    def __init__(self, max_entries: int, max_bytes: int) -> None:
        self._max_entries = max(0, int(max_entries))
        self._max_bytes = max(0, int(max_bytes))
        self._lock = threading.Lock()
        self._entries: collections.OrderedDict[Any, tuple[Any, int]] = collections.OrderedDict()
        self._total_bytes = 0
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    @property
    def enabled(self) -> bool:
        return self._max_entries > 0 and self._max_bytes > 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    @property
    def hits(self) -> int:
        with self._lock:
            return self._hits

    @property
    def misses(self) -> int:
        with self._lock:
            return self._misses

    @property
    def evictions(self) -> int:
        with self._lock:
            return self._evictions

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "resident_bytes": self._total_bytes,
                "max_entries": self._max_entries,
                "max_bytes": self._max_bytes,
                "hits": self._hits,
                "misses": self._misses,
                "evictions": self._evictions,
            }

    def get(self, key: Any) -> Any | None:
        if not self.enabled:
            with self._lock:
                self._misses += 1
            return None
        with self._lock:
            hit = self._entries.get(key)
            if hit is None:
                self._misses += 1
                return None
            self._hits += 1
            self._entries.move_to_end(key)
            return hit[0]

    def put(self, key: Any, value: Any, nbytes: int) -> bool:
        if not self.enabled:
            return False
        sz = max(1, int(nbytes))
        if sz > self._max_bytes:
            return False
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is not None:
                self._total_bytes -= prev[1]
            while self._entries and (
                len(self._entries) >= self._max_entries
                or self._total_bytes + sz > self._max_bytes
            ):
                _, (_, old_sz) = self._entries.popitem(last=False)
                self._total_bytes -= old_sz
                self._evictions += 1
            self._entries[key] = (value, sz)
            self._total_bytes += sz
            return True

    def delete(self, key: Any) -> bool:
        with self._lock:
            prev = self._entries.pop(key, None)
            if prev is None:
                return False
            self._total_bytes -= prev[1]
            return True

    def delete_matching(self, predicate: Any) -> int:
        with self._lock:
            keys = [k for k in self._entries.keys() if predicate(k)]
            for k in keys:
                prev = self._entries.pop(k, None)
                if prev is not None:
                    self._total_bytes -= prev[1]
            return len(keys)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._total_bytes = 0


@dataclass(frozen=True)
class _VerifiedDiskBundle:
    """Compact verified metadata cached across TOCTOU-safe digest or opt-in immutable path hits."""

    matched_dir: str
    summary: _ValidatedPageSummary
    page_sha: str
    page_crc: int
    observed_sp: str
    observed_bf: str
    observed_origin: int
    approx_bytes: int


@dataclass(frozen=True)
class _RoutePathMetaEntry:
    """Lightweight stat-verified route metadata entry (never retains raw page blobs)."""

    bundle_id: _BundleStatIdentity
    bundle: _VerifiedDiskBundle


class MongrelKVRouteCache:
    """Three-tier Python routing cache: TOCTOU-safe stat-verified path-meta LRU, digest LRU, and opt-in immutable path LRU."""

    def __init__(
        self,
        *,
        digest_max_entries: int = 512,
        digest_max_bytes: int = 64 * 1024 * 1024,
        path_meta_max_entries: int = DEFAULT_PATH_META_CACHE_MAX_ENTRIES,
        path_meta_max_bytes: int = DEFAULT_PATH_META_CACHE_MAX_BYTES,
        immutable_max_entries: int = 256,
        immutable_max_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        self._digest_cache = _BoundedLruCache(digest_max_entries, digest_max_bytes)
        self._path_meta_cache = _BoundedLruCache(path_meta_max_entries, path_meta_max_bytes)
        self._immutable_path_cache = _BoundedLruCache(immutable_max_entries, immutable_max_bytes)
        self._state_lock = threading.Lock()
        self._immutable_generation = 0
        self._path_meta_generation = 0
        self._tenant_path_meta_generations: dict[str, int] = {}
        self._digest_hits = 0
        self._digest_misses = 0
        self._immutable_hits = 0
        self._immutable_misses = 0
        self._stat_fast_path_hits = 0
        self._stat_fast_path_misses = 0
        self._stat_stale_evictions = 0

    @classmethod
    def from_policy(cls, policy: MongrelKVPolicy) -> MongrelKVRouteCache:
        return cls(
            digest_max_entries=policy.digest_cache_max_entries,
            digest_max_bytes=policy.digest_cache_max_bytes,
            path_meta_max_entries=policy.path_meta_cache_max_entries,
            path_meta_max_bytes=policy.path_meta_cache_max_bytes,
            immutable_max_entries=policy.immutable_page_cache_max_entries,
            immutable_max_bytes=policy.immutable_page_cache_max_bytes,
        )

    @property
    def immutable_generation(self) -> int:
        with self._state_lock:
            return self._immutable_generation

    def _path_meta_epoch(self, tenant_id: str) -> tuple[int, int]:
        with self._state_lock:
            return (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            )

    def invalidate_path_meta_cache(self) -> int:
        with self._state_lock:
            self._path_meta_generation += 1
            gen = self._path_meta_generation
            self._path_meta_cache.clear()
            return gen

    def invalidate_immutable_page_cache(self) -> int:
        """Atomically bump generation and purge opt-in immutable path and path-meta cache entries."""
        with self._state_lock:
            self._immutable_generation += 1
            self._path_meta_generation += 1
            gen = self._immutable_generation
            self._immutable_path_cache.clear()
            self._path_meta_cache.clear()
            return gen

    def invalidate_tenant(self, tenant_id: str) -> None:
        with self._state_lock:
            self._tenant_path_meta_generations[tenant_id] = (
                self._tenant_path_meta_generations.get(tenant_id, 0) + 1
            )
        self._path_meta_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )
        self._immutable_path_cache.delete_matching(
            lambda k: isinstance(k, tuple) and len(k) > 0 and k[0] == tenant_id
        )

    def invalidate_path(self, req_path: str, *, tenant_id: str | None = None) -> None:
        with self._state_lock:
            if tenant_id is None:
                self._path_meta_generation += 1
            else:
                self._tenant_path_meta_generations[tenant_id] = (
                    self._tenant_path_meta_generations.get(tenant_id, 0) + 1
                )
        self._path_meta_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 3
                and (tenant_id is None or k[0] == tenant_id)
                and k[2] == req_path
            )
        )
        self._immutable_path_cache.delete_matching(
            lambda k: (
                isinstance(k, tuple)
                and len(k) >= 3
                and (tenant_id is None or k[0] == tenant_id)
                and k[2] == req_path
            )
        )

    def clear(self) -> None:
        with self._state_lock:
            self._immutable_generation += 1
            self._path_meta_generation += 1
            self._immutable_path_cache.clear()
            self._path_meta_cache.clear()
            self._digest_cache.clear()

    def get_digest(self, key: Any) -> Any | None:
        hit = self._digest_cache.get(key)
        with self._state_lock:
            if hit is not None:
                self._digest_hits += 1
            else:
                self._digest_misses += 1
        return hit

    def put_digest(self, key: Any, value: Any, approx_bytes: int) -> bool:
        return self._digest_cache.put(key, value, approx_bytes)

    def get_path_meta(self, key: Any) -> _RoutePathMetaEntry | None:
        return self._path_meta_cache.get(key)

    def evict_stale_path_meta(self, key: Any) -> None:
        deleted = self._path_meta_cache.delete(key)
        if deleted:
            with self._state_lock:
                self._stat_stale_evictions += 1

    def record_stat_fast_path_hit(self) -> None:
        with self._state_lock:
            self._stat_fast_path_hits += 1

    def record_stat_fast_path_miss(self) -> None:
        with self._state_lock:
            self._stat_fast_path_misses += 1

    def put_path_meta(
        self,
        key: Any,
        entry: _RoutePathMetaEntry,
        *,
        tenant_id: str,
        expected_epoch: tuple[int, int],
    ) -> bool:
        with self._state_lock:
            if (
                self._path_meta_generation,
                self._tenant_path_meta_generations.get(tenant_id, 0),
            ) != expected_epoch:
                return False
            return self._path_meta_cache.put(key, entry, entry.bundle.approx_bytes)

    def get_immutable(self, key: Any) -> _VerifiedDiskBundle | None:
        hit = self._immutable_path_cache.get(key)
        with self._state_lock:
            if hit is not None:
                self._immutable_hits += 1
            else:
                self._immutable_misses += 1
        return hit

    def put_immutable(self, key: Any, bundle: _VerifiedDiskBundle, expected_generation: int) -> bool:
        with self._state_lock:
            if self._immutable_generation != expected_generation:
                return False
            return self._immutable_path_cache.put(key, bundle, bundle.approx_bytes)

    def stats(self) -> dict[str, int]:
        with self._state_lock:
            return {
                "digest_hits": self._digest_hits,
                "digest_misses": self._digest_misses,
                "digest_evictions": self._digest_cache.evictions,
                "digest_entries": len(self._digest_cache),
                "digest_bytes": self._digest_cache.total_bytes,
                "immutable_hits": self._immutable_hits,
                "immutable_misses": self._immutable_misses,
                "immutable_evictions": self._immutable_path_cache.evictions,
                "immutable_entries": len(self._immutable_path_cache),
                "immutable_bytes": self._immutable_path_cache.total_bytes,
                "immutable_generation": self._immutable_generation,
                "stat_fast_path_hits": self._stat_fast_path_hits,
                "stat_fast_path_misses": self._stat_fast_path_misses,
                "stat_stale_evictions": self._stat_stale_evictions,
                "path_meta_entries": len(self._path_meta_cache),
                "path_meta_evictions": self._path_meta_cache.evictions,
            }


class MongrelKVPageStore:
    """Thread-safe, bounded, tenant-partitioned in-memory MongrelKV page store."""

    def __init__(self, max_bytes: int = DEFAULT_STORE_BYTES, max_entries: int = DEFAULT_STORE_ENTRIES):
        self.max_bytes = max(1, int(max_bytes))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], StoredPage] = {}
        self._b64_cache: collections.OrderedDict[tuple[str, str], tuple[str, str]] = collections.OrderedDict()
        self._cur_bytes = 0
        self._b64_bytes = 0

    @property
    def cur_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes

    @property
    def b64_cache_bytes(self) -> int:
        with self._lock:
            return self._b64_bytes

    @property
    def raw_bytes(self) -> int:
        with self._lock:
            return self._cur_bytes - self._b64_bytes

    def _evict_b64_for_locked(self, needed_bytes: int) -> None:
        """Evict LRU derived base64 buffers (never committed StoredPages) to stay within `max_bytes`."""
        while self._b64_cache and self._cur_bytes + needed_bytes > self.max_bytes:
            _, (_, old_enc) = self._b64_cache.popitem(last=False)
            sz = len(old_enc)
            self._b64_bytes -= sz
            self._cur_bytes -= sz

    def put(
        self,
        *,
        tenant_id: str,
        handle: str,
        blob: bytes,
        expected_crc32: int | str | None = None,
        expected_sha256: str | None = None,
        max_page_bytes: int = MAX_PAGE_BYTES,
    ) -> tuple[int, StoredPage]:
        tenant_id = _validate_id(tenant_id, "tenant_id")
        handle = _validate_id(handle, "handle")
        cap = min(max(1, int(max_page_bytes)), MAX_PAGE_BYTES)
        if not blob or len(blob) > cap:
            raise MongrelKVRequestError(
                f"page blob empty or exceeds maximum byte limit ({cap} bytes)",
                code="capacity_exceeded",
            )

        mk = _import_mongrelkv()
        try:
            # Zero-FP32 in-place wire validation rejects NaN/Inf on upload without CPU GDN dequant.
            summary = _validate_page_summary(mk, blob, validate_numeric=True)
        except Exception as exc:
            raise MongrelKVRequestError(f"invalid MongrelKV page: {exc}", code="invalid_request") from None

        sha = hashlib.sha256(blob).hexdigest()
        crc = zlib.crc32(blob) & 0xFFFFFFFF
        try:
            _verify_digests_and_policy(
                mk,
                summary,
                page_sha=sha,
                page_crc=crc,
                policy=None,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                digest_error_code="invalid_request",
            )
        except MongrelKVRequestError as exc:
            raise MongrelKVRequestError(f"invalid MongrelKV page: {exc}", code="invalid_request") from None

        stored = StoredPage(
            tenant_id=tenant_id,
            handle=handle,
            page_format=summary.page_format,
            sha256=sha,
            crc32=crc,
            n_tokens=summary.n_tokens,
            n_layers=summary.n_layers,
            has_local_swa=summary.has_local_swa,
            blob=blob,
            model_fingerprint=summary.model_fingerprint,
            tokenizer_fingerprint=summary.tokenizer_fingerprint,
            adapter_fingerprint=summary.adapter_fingerprint,
            prefix_token_sha256=summary.prefix_token_sha256,
        )
        key = (tenant_id, handle)
        with self._lock:
            existing = self._entries.get(key)
            if existing is not None:
                if hmac.compare_digest(existing.sha256, stored.sha256):
                    return 200, existing
                raise MongrelKVRequestError(
                    f"page handle {handle!r} already exists for tenant with different SHA-256",
                    code="conflict",
                    status=409,
                )
            # Reclaim derived `_b64_cache` bytes first so cached encodings never cause spurious 507 errors.
            self._evict_b64_for_locked(len(blob))
            if len(self._entries) >= self.max_entries or self._cur_bytes + len(blob) > self.max_bytes:
                raise MongrelKVRequestError("MongrelKV page store capacity exceeded", code="capacity_exceeded", status=507)
            self._entries[key] = stored
            self._cur_bytes += len(blob)
            return 200, stored

    def get(self, tenant_id: str, handle: str) -> StoredPage | None:
        with self._lock:
            return self._entries.get((tenant_id, handle))

    def get_b64(self, tenant_id: str, stored: StoredPage) -> str:
        """Return cached ASCII base64 encoding accounted strictly inside `_cur_bytes` (evicted LRU)."""
        key = (tenant_id, stored.handle)
        with self._lock:
            cached = self._b64_cache.get(key)
            if cached is not None and hmac.compare_digest(cached[0], stored.sha256):
                self._b64_cache.move_to_end(key)
                return cached[1]
        encoded = base64.b64encode(stored.blob).decode("ascii")
        enc_bytes = len(encoded)
        with self._lock:
            cur = self._entries.get(key)
            if cur is not None and hmac.compare_digest(cur.sha256, stored.sha256):
                existing = self._b64_cache.get(key)
                if existing is not None:
                    if hmac.compare_digest(existing[0], stored.sha256):
                        self._b64_cache.move_to_end(key)
                        return existing[1]
                    old_sz = len(existing[1])
                    self._b64_cache.pop(key, None)
                    self._b64_bytes -= old_sz
                    self._cur_bytes -= old_sz
                self._evict_b64_for_locked(enc_bytes)
                if self._cur_bytes + enc_bytes <= self.max_bytes:
                    self._b64_cache[key] = (stored.sha256, encoded)
                    self._b64_bytes += enc_bytes
                    self._cur_bytes += enc_bytes
        return encoded

    def erase(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            key = (tenant_id, handle)
            old_b64 = self._b64_cache.pop(key, None)
            if old_b64 is not None:
                sz = len(old_b64[1])
                self._b64_bytes -= sz
                self._cur_bytes -= sz
            old = self._entries.pop(key, None)
            if old is None:
                return False
            self._cur_bytes -= len(old.blob)
            return True

    def list_for_tenant(self, tenant_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "handle": p.handle,
                    "format": p.page_format,
                    "sha256": p.sha256,
                    "crc32": f"{p.crc32:08x}",
                    "bytes": len(p.blob),
                    "n_tokens": p.n_tokens,
                    "n_layers": p.n_layers,
                }
                for (t, _h), p in sorted(self._entries.items())
                if t == tenant_id
            ]


def _validate_base_fp_dict(bf: Any, *, require_schema: bool = False) -> tuple[str, bool | None]:
    if not isinstance(bf, Mapping):
        raise MongrelKVRequestError("base_fingerprint must be a JSON object", code="security_violation")
    extra = sorted(set(bf.keys()) - _BASE_FP_ALLOWED_KEYS)
    if extra:
        raise MongrelKVRequestError(
            f"base_fingerprint contains unknown field(s): {extra}", code="security_violation"
        )
    schema = bf.get("schema")
    if schema is None:
        if require_schema:
            raise MongrelKVRequestError("base_fingerprint missing required schema field", code="security_violation")
    elif schema not in ("mindfall.base_vo_fingerprint.v1", "mindfall.base_vo_fingerprint.v2"):
        raise MongrelKVRequestError(f"unsupported base_fingerprint schema: {schema!r}", code="security_violation")
    vo_raw = bf.get("vo_basis_sha256")
    vo_basis = ""
    if vo_raw is not None:
        vo_basis = _check_hex64(vo_raw, "base_fingerprint.vo_basis_sha256")
    elif require_schema:
        raise MongrelKVRequestError("base_fingerprint missing required vo_basis_sha256", code="security_violation")
    folded_raw = bf.get("is_oscar_rv_folded")
    if folded_raw is not None and type(folded_raw) is not bool:
        raise MongrelKVRequestError(
            "base_fingerprint.is_oscar_rv_folded must be a strict JSON boolean",
            code="security_violation",
        )
    if bf.get("rotation_sha256") is not None:
        _check_hex64(bf["rotation_sha256"], "base_fingerprint.rotation_sha256")
    if bf.get("rotation_layers") is not None:
        rl = bf["rotation_layers"]
        if not isinstance(rl, list) or any(type(x) is not int for x in rl):
            raise MongrelKVRequestError(
                "base_fingerprint.rotation_layers must be a list of integers", code="security_violation"
            )
    return vo_basis, folded_raw


def _validate_closed_manifest(manifest: Mapping[str, Any]) -> None:
    if not isinstance(manifest, Mapping):
        raise MongrelKVRequestError("sidecar manifest must be a JSON object", code="security_violation")
    extra = sorted(set(manifest.keys()) - _MANIFEST_ALLOWED_KEYS)
    if extra:
        raise MongrelKVRequestError(
            f"manifest contains unknown / unsigned top-level field(s): {extra}", code="security_violation"
        )
    revs = manifest.get("ordered_revisions")
    if revs is not None:
        if not isinstance(revs, list):
            raise MongrelKVRequestError("manifest.ordered_revisions must be a list", code="security_violation")
        for item in revs:
            if not isinstance(item, Mapping):
                raise MongrelKVRequestError(
                    "manifest.ordered_revisions entries must be JSON objects", code="security_violation"
                )
            extra_r = sorted(set(item.keys()) - _ORDERED_REV_ALLOWED_KEYS)
            if extra_r:
                raise MongrelKVRequestError(
                    f"manifest.ordered_revisions entry contains unknown key(s): {extra_r}", code="security_violation"
                )
    spans = manifest.get("chunk_spans")
    if spans is not None:
        if not isinstance(spans, list):
            raise MongrelKVRequestError("manifest.chunk_spans must be a list", code="security_violation")
        for item in spans:
            if not isinstance(item, Mapping):
                raise MongrelKVRequestError(
                    "manifest.chunk_spans entries must be JSON objects", code="security_violation"
                )
            extra_s = sorted(set(item.keys()) - _CHUNK_SPAN_ALLOWED_KEYS)
            if extra_s:
                raise MongrelKVRequestError(
                    f"manifest.chunk_spans entry contains unknown key(s): {extra_s}", code="security_violation"
                )


def apply_model_dir_base_fingerprint(model_dir: str | Path | None, policy: MongrelKVPolicy) -> None:
    """Load authoritative `mindfall_base_fingerprint.json` from the TRUSTED serving model directory.

    Per `spec/SECURITY.md §2.2`, this file configures policy expectations from the serving model
    directory at startup and is NEVER read from untrusted page directories as page provenance.
    """
    if not model_dir:
        return
    root = Path(model_dir)
    if not root.is_dir():
        return
    fp_path = root / "mindfall_base_fingerprint.json"
    try:
        st = os.lstat(fp_path)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise MongrelKVRequestError(
            f"cannot stat serving model mindfall_base_fingerprint.json: {exc}", code="security_violation"
        ) from None
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise MongrelKVRequestError(
            "serving model mindfall_base_fingerprint.json must be a regular non-symlink file",
            code="security_violation",
        )
    raw = _read_confined_single_dir(str(root), "mindfall_base_fingerprint.json", MAX_MANIFEST_BYTES)
    obj = _parse_strict_json_object(raw, "mindfall_base_fingerprint.json")
    vo_basis, folded = _validate_base_fp_dict(obj, require_schema=True)
    if policy.expected_base_fingerprint is not None:
        want = _check_hex64(policy.expected_base_fingerprint, "expected_base_fingerprint")
        if not hmac.compare_digest(want, vo_basis):
            raise MongrelKVRequestError(
                "configured expected_base_fingerprint conflicts with serving model mindfall_base_fingerprint.json",
                code="security_violation",
            )
    else:
        policy.expected_base_fingerprint = vo_basis
    policy.require_base_fingerprint = True
    if folded is not None:
        if policy.expected_is_oscar_rv_folded is not None and policy.expected_is_oscar_rv_folded != folded:
            raise MongrelKVRequestError(
                "configured expected_is_oscar_rv_folded conflicts with serving model mindfall_base_fingerprint.json",
                code="security_violation",
            )
        policy.expected_is_oscar_rv_folded = folded


def _load_and_verify_from_dir(
    policy: MongrelKVPolicy,
    req_path: str,
    *,
    expected_crc32: int | str | None,
    expected_sha256: str | None,
    route_cache: MongrelKVRouteCache | None = None,
    tenant_id: str = "default",
) -> tuple[str, _ValidatedPageSummary, str, int, str, str, int]:
    if not policy.allowed_dirs:
        raise MongrelKVRequestError(
            "MongrelKV disk loading is disabled; start server with --enable-mongrel-kv-dir",
            code="security_violation",
        )
    mk = _import_mongrelkv()
    policy_dig = policy.policy_digest()
    strict_reverify = bool(
        policy.strict_disk_reverify
        or _parse_bool_env(("STRATA_MONGREL_KV_STRICT_DISK_REVERIFY", "MONGRELKV_STRICT_DISK_REVERIFY"), False)
    )
    use_immutable = bool(policy.immutable_page_cache and not strict_reverify and route_cache is not None)
    imm_gen = route_cache.immutable_generation if (use_immutable and route_cache is not None) else 0
    imm_key = (tenant_id, policy.allowed_dirs, req_path, policy_dig, imm_gen)

    if use_immutable and route_cache is not None:
        imm_hit = route_cache.get_immutable(imm_key)
        if imm_hit is not None:
            _verify_digests_and_policy(
                mk,
                imm_hit.summary,
                page_sha=imm_hit.page_sha,
                page_crc=imm_hit.page_crc,
                policy=None,
                manifest=None,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                digest_error_code="security_violation",
            )
            return (
                imm_hit.matched_dir,
                imm_hit.summary,
                imm_hit.page_sha,
                imm_hit.page_crc,
                imm_hit.observed_sp,
                imm_hit.observed_bf,
                imm_hit.observed_origin,
            )

    if (
        not policy.immutable_page_cache
        and not strict_reverify
        and route_cache is not None
        and route_cache._path_meta_cache.enabled
    ):
        stat_dir = ""
        page_stat_id: _FileStatIdentity | None = None
        for d in policy.allowed_dirs:
            try:
                page_stat_id = _stat_confined_single_dir(d, req_path, MAX_PAGE_BYTES)
                stat_dir = d
                break
            except FileNotFoundError:
                continue
            except MongrelKVRequestError:
                raise
        if page_stat_id is None:
            raise MongrelKVRequestError(f"MongrelKV page not found in allowed directories: {req_path}", code="invalid_request")
        mf_stat_id: _FileStatIdentity | None = None
        for cand in (_strip_ext(req_path) + ".manifest.json", req_path + ".manifest.json"):
            try:
                mf_stat_id = _stat_confined_single_dir(stat_dir, cand, MAX_MANIFEST_BYTES)
                break
            except FileNotFoundError:
                continue
        raw_stat_id: _FileStatIdentity | None = None
        if mf_stat_id is not None:
            raw_path = _strip_ext(req_path) + ".raw"
            try:
                raw_stat_id = _stat_confined_single_dir(stat_dir, raw_path, MAX_PAGE_BYTES)
            except FileNotFoundError:
                raw_stat_id = None
        cur_bundle_id = _BundleStatIdentity(
            matched_dir=stat_dir,
            page=page_stat_id,
            manifest=mf_stat_id,
            raw_sidecar=raw_stat_id,
        )
        pmeta_key = (tenant_id, stat_dir, req_path, policy_dig)
        cached_pmeta = route_cache.get_path_meta(pmeta_key)
        if cached_pmeta is not None:
            if cached_pmeta.bundle_id != cur_bundle_id:
                route_cache.evict_stale_path_meta(pmeta_key)
                route_cache.record_stat_fast_path_miss()
            else:
                _verify_digests_and_policy(
                    mk,
                    cached_pmeta.bundle.summary,
                    page_sha=cached_pmeta.bundle.page_sha,
                    page_crc=cached_pmeta.bundle.page_crc,
                    policy=None,
                    manifest=None,
                    expected_crc32=expected_crc32,
                    expected_sha256=expected_sha256,
                    digest_error_code="security_violation",
                )
                route_cache.record_stat_fast_path_hit()
                return (
                    cached_pmeta.bundle.matched_dir,
                    cached_pmeta.bundle.summary,
                    cached_pmeta.bundle.page_sha,
                    cached_pmeta.bundle.page_crc,
                    cached_pmeta.bundle.observed_sp,
                    cached_pmeta.bundle.observed_bf,
                    cached_pmeta.bundle.observed_origin,
                )
        else:
            route_cache.record_stat_fast_path_miss()

    pmeta_epoch_before = route_cache._path_meta_epoch(tenant_id) if route_cache is not None else (0, 0)
    matched_dir = ""
    blob: bytes | None = None
    page_read_id: _FileStatIdentity | None = None
    last_err: MongrelKVRequestError | None = None
    for d in policy.allowed_dirs:
        try:
            blob, page_read_id = _read_confined_single_dir_with_id(d, req_path, MAX_PAGE_BYTES)
            matched_dir = d
            break
        except FileNotFoundError:
            continue
        except MongrelKVRequestError:
            raise
    if blob is None:
        if last_err is not None:
            raise last_err
        raise MongrelKVRequestError(f"MongrelKV page not found in allowed directories: {req_path}", code="invalid_request")

    page_sha = hashlib.sha256(blob).hexdigest()
    page_crc = zlib.crc32(blob) & 0xFFFFFFFF

    manifest_raw: bytes | None = None
    mf_read_id: _FileStatIdentity | None = None
    for cand in (_strip_ext(req_path) + ".manifest.json", req_path + ".manifest.json"):
        try:
            manifest_raw, mf_read_id = _read_confined_single_dir_with_id(matched_dir, cand, MAX_MANIFEST_BYTES)
            break
        except FileNotFoundError:
            continue

    if policy.manifest_required and manifest_raw is None:
        raise MongrelKVRequestError(
            "manifest provenance is required by policy (manifest-less page rejected fail closed)",
            code="security_violation",
        )

    raw_sidecar_bytes: bytes | None = None
    raw_read_id: _FileStatIdentity | None = None
    raw_sidecar_probed = False
    if manifest_raw is not None:
        raw_sidecar_probed = True
        raw_path = _strip_ext(req_path) + ".raw"
        try:
            raw_sidecar_bytes, raw_read_id = _read_confined_single_dir_with_id(matched_dir, raw_path, MAX_PAGE_BYTES)
        except FileNotFoundError:
            raw_sidecar_bytes = None
            raw_read_id = None

    read_bundle_id: _BundleStatIdentity | None = None
    if (
        page_read_id is not None
        and (manifest_raw is None or mf_read_id is not None)
        and (raw_sidecar_bytes is None or raw_read_id is not None)
    ):
        read_bundle_id = _BundleStatIdentity(
            matched_dir=matched_dir,
            page=page_read_id,
            manifest=mf_read_id,
            raw_sidecar=raw_read_id,
        )

    manifest_sha = hashlib.sha256(manifest_raw).hexdigest() if manifest_raw is not None else ""
    raw_sha = hashlib.sha256(raw_sidecar_bytes).hexdigest() if raw_sidecar_bytes is not None else ""
    digest_key = ("disk", page_sha, page_crc, manifest_sha, raw_sha, policy_dig)

    if route_cache is not None:
        cached_bundle = route_cache.get_digest(digest_key)
        if cached_bundle is not None:
            _verify_digests_and_policy(
                mk,
                cached_bundle.summary,
                page_sha=cached_bundle.page_sha,
                page_crc=cached_bundle.page_crc,
                policy=None,
                manifest=None,
                expected_crc32=expected_crc32,
                expected_sha256=expected_sha256,
                digest_error_code="security_violation",
            )
            if use_immutable:
                route_cache.put_immutable(imm_key, cached_bundle, imm_gen)
            if not strict_reverify and read_bundle_id is not None:
                route_cache.put_path_meta(
                    (tenant_id, matched_dir, req_path, policy_dig),
                    _RoutePathMetaEntry(bundle_id=read_bundle_id, bundle=cached_bundle),
                    tenant_id=tenant_id,
                    expected_epoch=pmeta_epoch_before,
                )
            return (
                matched_dir,
                cached_bundle.summary,
                cached_bundle.page_sha,
                cached_bundle.page_crc,
                cached_bundle.observed_sp,
                cached_bundle.observed_bf,
                cached_bundle.observed_origin,
            )

    try:
        # Routing uses metadata-only parsing (decode_tensors=False, validate_numeric=False for MHSP/CHSP)
        # to eliminate Python+C++ double MHSP CPU FP32 decode; C++ engine validates full numeric payload.
        summary = _validate_page_summary(mk, blob, validate_numeric=False)
    except Exception as exc:
        raise MongrelKVRequestError(f"invalid MongrelKV binary page: {exc}", code="invalid_request") from None

    manifest_dict: dict[str, Any] | None = None
    observed_sp = ""
    observed_bf = ""
    observed_folded: bool | None = None
    observed_origin = 0

    if manifest_raw is not None:
        manifest_dict = _parse_strict_json_object(manifest_raw, "sidecar manifest")
        _validate_closed_manifest(manifest_dict)

        et = manifest_dict.get("enable_thinking")
        if et is not None and (type(et) is not bool or et is not False):
            raise MongrelKVRequestError("manifest enable_thinking must be absent, null, or false", code="security_violation")

        cto = manifest_dict.get("captured_token_origin")
        if cto is not None:
            if type(cto) is not int or cto < 0 or cto > 0xFFFFFFFF:
                raise MongrelKVRequestError(
                    "manifest captured_token_origin must be an integer in [0, 2^32 - 1]",
                    code="security_violation",
                )
            observed_origin = cto

        hmac_active = policy.require_hmac or policy.hmac_key is not None
        if hmac_active:
            if not policy.hmac_key:
                raise MongrelKVRequestError("empty HMAC key rejected fail closed", code="security_violation")
            try:
                mk.verify_manifest_hmac(manifest_dict, policy.hmac_key)
            except Exception as exc:
                raise MongrelKVRequestError(f"manifest HMAC-SHA256 verification failed: {exc}", code="security_violation") from None

        if manifest_dict.get("system_prompt_sha256") is not None:
            observed_sp = _check_hex64(manifest_dict["system_prompt_sha256"], "manifest.system_prompt_sha256")

        # Page base_fingerprint MUST come exclusively from the authenticated nested manifest object
        # (never unsigned top-level aliases and never untrusted page-dir mindfall_base_fingerprint.json).
        if manifest_dict.get("base_fingerprint") is not None:
            observed_bf, observed_folded = _validate_base_fp_dict(
                manifest_dict["base_fingerprint"], require_schema=False
            )

        # Mandatory Page-Digest Binding (spec/SECURITY.md §1.2): whenever HMAC is active, BOTH
        # content_hash and checksum MUST be non-empty valid 64-hex digests verified against .raw + page!
        ch_raw = manifest_dict.get("content_hash")
        chk_raw = manifest_dict.get("checksum")
        if ch_raw is not None and not isinstance(ch_raw, str):
            raise MongrelKVRequestError("manifest.content_hash must be a string", code="security_violation")
        if chk_raw is not None and not isinstance(chk_raw, str):
            raise MongrelKVRequestError("manifest.checksum must be a string", code="security_violation")
        has_ch = isinstance(ch_raw, str) and bool(ch_raw.strip())
        has_chk = isinstance(chk_raw, str) and bool(chk_raw.strip())
        if hmac_active and (not has_ch or not has_chk):
            raise MongrelKVRequestError(
                "authenticated HMAC manifest must carry non-empty content_hash and checksum bound to .raw and page",
                code="security_violation",
            )
        if has_ch or has_chk:
            if not raw_sidecar_probed:
                raw_path = _strip_ext(req_path) + ".raw"
                try:
                    raw_sidecar_bytes = _read_confined_single_dir(matched_dir, raw_path, MAX_PAGE_BYTES)
                except FileNotFoundError:
                    raw_sidecar_bytes = None
            if raw_sidecar_bytes is None:
                raise MongrelKVRequestError(
                    "manifest declares content_hash/checksum but .raw sidecar is missing (fail closed)",
                    code="security_violation",
                )
            if has_ch:
                want_raw = _check_hex64(ch_raw.strip(), "manifest.content_hash")
                got_raw = raw_sha if raw_sha else hashlib.sha256(raw_sidecar_bytes).hexdigest()
                if not hmac.compare_digest(got_raw, want_raw):
                    raise MongrelKVRequestError(
                        "manifest content_hash does not match .raw sidecar", code="security_violation"
                    )
            if has_chk:
                want_chk = _check_hex64(chk_raw.strip(), "manifest.checksum")
                h_comb = hashlib.sha256()
                h_comb.update(raw_sidecar_bytes)
                h_comb.update(b"\x01")
                h_comb.update(blob)
                if not hmac.compare_digest(h_comb.hexdigest(), want_chk):
                    raise MongrelKVRequestError(
                        "manifest combined checksum SHA256(raw || 0x01 || page) mismatch", code="security_violation"
                    )

    if policy.require_system_prompt_sha256 and not observed_sp:
        raise MongrelKVRequestError("manifest missing required system_prompt_sha256", code="security_violation")
    if policy.expected_system_prompt_sha256:
        want_sp = _check_hex64(policy.expected_system_prompt_sha256, "expected_system_prompt_sha256")
        if not observed_sp or not hmac.compare_digest(observed_sp, want_sp):
            raise MongrelKVRequestError("manifest system_prompt_sha256 mismatch", code="security_violation")
    if policy.require_base_fingerprint and not observed_bf:
        raise MongrelKVRequestError("manifest missing required base_fingerprint.vo_basis_sha256", code="security_violation")
    if policy.expected_base_fingerprint:
        want_bf = _check_hex64(policy.expected_base_fingerprint, "expected_base_fingerprint")
        if not observed_bf or not hmac.compare_digest(observed_bf, want_bf):
            raise MongrelKVRequestError("manifest base_fingerprint.vo_basis_sha256 mismatch", code="security_violation")
    if policy.expected_is_oscar_rv_folded is not None:
        if observed_folded is None or observed_folded != policy.expected_is_oscar_rv_folded:
            raise MongrelKVRequestError("manifest is_oscar_rv_folded does not match policy", code="security_violation")

    _verify_digests_and_policy(
        mk,
        summary,
        page_sha=page_sha,
        page_crc=page_crc,
        policy=policy,
        manifest=manifest_dict,
        expected_crc32=expected_crc32,
        expected_sha256=expected_sha256,
        digest_error_code="security_violation",
    )

    if route_cache is not None:
        approx_b = 512 + (len(summary.mkkv_layer_ids) * 8 if summary.mkkv_layer_ids else 0) + len(matched_dir)
        bundle = _VerifiedDiskBundle(
            matched_dir=matched_dir,
            summary=summary,
            page_sha=page_sha,
            page_crc=page_crc,
            observed_sp=observed_sp,
            observed_bf=observed_bf,
            observed_origin=observed_origin,
            approx_bytes=approx_b,
        )
        route_cache.put_digest(digest_key, bundle, approx_b)
        if use_immutable:
            route_cache.put_immutable(imm_key, bundle, imm_gen)
        if not strict_reverify and read_bundle_id is not None:
            route_cache.put_path_meta(
                (tenant_id, matched_dir, req_path, policy_dig),
                _RoutePathMetaEntry(bundle_id=read_bundle_id, bundle=bundle),
                tenant_id=tenant_id,
                expected_epoch=pmeta_epoch_before,
            )

    return matched_dir, summary, page_sha, page_crc, observed_sp, observed_bf, observed_origin


def _check_effort_disabled(val: Any, label: str) -> None:
    if val is None:
        return
    if type(val) is bool:
        if val is False:
            return
        raise MongrelKVRequestError(
            f"{label}={val!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
        )
    if isinstance(val, str) and val.strip().lower() in _OFF_EFFORT_VALUES:
        return
    raise MongrelKVRequestError(
        f"{label}={val!r} is incompatible with MongrelKV prefilled pages (must be off/none/disabled)",
        code="security_violation",
    )


def _enforce_no_thinking_request(req: Mapping[str, Any]) -> None:
    """Fail closed on every thinking / reasoning / effort / budget field supported by Strata."""
    if "enable_thinking" in req and req["enable_thinking"] is not None:
        et = req["enable_thinking"]
        if type(et) is not bool or et is not False:
            raise MongrelKVRequestError(
                f"enable_thinking={et!r} is incompatible with MongrelKV prefilled pages (must be false or absent)",
                code="security_violation",
            )
    if "preserve_thinking" in req and req["preserve_thinking"] is not None:
        pt = req["preserve_thinking"]
        if type(pt) is not bool or pt is not False:
            raise MongrelKVRequestError(
                f"preserve_thinking={pt!r} is incompatible with MongrelKV prefilled pages",
                code="security_violation",
            )
    if "thinking_mode" in req and req["thinking_mode"] is not None:
        _check_effort_disabled(req["thinking_mode"], "thinking_mode")

    def _check_thinking_val(th: Any, label: str) -> None:
        if th is None:
            return
        if type(th) is bool:
            if th is not False:
                raise MongrelKVRequestError(
                    f"{label}=true is incompatible with MongrelKV prefilled pages", code="security_violation"
                )
        elif isinstance(th, Mapping):
            ttype = th.get("type")
            if not isinstance(ttype, str) or ttype.strip().lower() != "disabled":
                raise MongrelKVRequestError(
                    f"{label}.type={ttype!r} is incompatible with MongrelKV prefilled pages (must be 'disabled')",
                    code="security_violation",
                )
            bt = th.get("budget_tokens")
            if bt is not None and (type(bt) is not int or bt != 0):
                raise MongrelKVRequestError(
                    f"{label}.budget_tokens={bt!r} is incompatible with MongrelKV prefilled pages",
                    code="security_violation",
                )
        else:
            raise MongrelKVRequestError(
                f"{label}={th!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )

    def _check_reasoning_val(rsn: Any, label: str) -> None:
        if rsn is None:
            return
        if type(rsn) is bool:
            if rsn is not False:
                raise MongrelKVRequestError(
                    f"{label}=true is incompatible with MongrelKV prefilled pages", code="security_violation"
                )
            return
        if not isinstance(rsn, Mapping) or not rsn:
            raise MongrelKVRequestError(
                f"{label}={rsn!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )
        en = rsn.get("enabled")
        if en is not None and (type(en) is not bool or en is not False):
            raise MongrelKVRequestError(
                f"{label}.enabled={en!r} is incompatible with MongrelKV prefilled pages", code="security_violation"
            )
        if "effort" in rsn:
            _check_effort_disabled(rsn["effort"], f"{label}.effort")
        for bk in ("max_tokens", "budget_tokens"):
            if bk in rsn and rsn[bk] is not None:
                bv = rsn[bk]
                if type(bv) is not int or bv != 0:
                    raise MongrelKVRequestError(
                        f"{label}.{bk}={bv!r} is incompatible with MongrelKV prefilled pages",
                        code="security_violation",
                    )

    def _check_output_config(oc: Any, label: str) -> None:
        if oc is None:
            return
        if not isinstance(oc, Mapping):
            raise MongrelKVRequestError(f"{label} must be a JSON object", code="security_violation")
        if "effort" in oc:
            _check_effort_disabled(oc["effort"], f"{label}.effort")

    ctk = req.get("chat_template_kwargs")
    if ctk is not None:
        if not isinstance(ctk, Mapping):
            raise MongrelKVRequestError("chat_template_kwargs must be a JSON object", code="security_violation")
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
            cet = ctk["enable_thinking"]
            if type(cet) is not bool or cet is not False:
                raise MongrelKVRequestError(
                    f"chat_template_kwargs.enable_thinking={cet!r} is incompatible with MongrelKV pages",
                    code="security_violation",
                )
        if "preserve_thinking" in ctk and ctk["preserve_thinking"] is not None:
            cpt = ctk["preserve_thinking"]
            if type(cpt) is not bool or cpt is not False:
                raise MongrelKVRequestError(
                    f"chat_template_kwargs.preserve_thinking={cpt!r} is incompatible with MongrelKV pages",
                    code="security_violation",
                )
        for ek in ("reasoning_effort", "effort", "effort_name", "thinking_mode"):
            if ek in ctk:
                _check_effort_disabled(ctk[ek], f"chat_template_kwargs.{ek}")
        if "thinking" in ctk:
            _check_thinking_val(ctk["thinking"], "chat_template_kwargs.thinking")
        if "reasoning" in ctk:
            _check_reasoning_val(ctk["reasoning"], "chat_template_kwargs.reasoning")
        if "output_config" in ctk:
            _check_output_config(ctk["output_config"], "chat_template_kwargs.output_config")
        for bk in _THINKING_BUDGET_KEYS:
            if bk in ctk and ctk[bk] is not None:
                bv = ctk[bk]
                if type(bv) is not int or bv != 0:
                    raise MongrelKVRequestError(
                        f"chat_template_kwargs.{bk}={bv!r} is incompatible with MongrelKV prefilled pages",
                        code="security_violation",
                    )

    if "thinking" in req:
        _check_thinking_val(req["thinking"], "thinking")
    if "reasoning" in req:
        _check_reasoning_val(req["reasoning"], "reasoning")

    for ek in ("reasoning_effort", "effort", "effort_name"):
        if ek in req:
            _check_effort_disabled(req[ek], ek)

    if "output_config" in req:
        _check_output_config(req["output_config"], "output_config")

    for bk in _THINKING_BUDGET_KEYS:
        if bk in req and req[bk] is not None:
            bv = req[bk]
            if type(bv) is not int or bv != 0:
                raise MongrelKVRequestError(
                    f"{bk}={bv!r} is incompatible with MongrelKV prefilled pages (must be 0 or absent)",
                    code="security_violation",
                )


def _extract_text_blocks(content: Any, label: str, *, allow_input_text: bool = True) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        valid_types = ("text", "input_text") if allow_input_text else ("text",)
        frags: list[str] = []
        for item in content:
            if not isinstance(item, Mapping) or item.get("type") not in valid_types or not isinstance(item.get("text"), str):
                raise MongrelKVRequestError(
                    f"{label} must contain only text blocks for MongrelKV system_prompt_sha256 verification",
                    code="security_violation",
                )
            frags.append(item["text"])
        return "".join(frags)
    raise MongrelKVRequestError(
        f"{label} must be a string or list of text blocks for MongrelKV verification",
        code="security_violation",
    )


def _extract_effective_system_prompt(req: Mapping[str, Any], endpoint: str | None) -> str:
    """Extract the exact effective system prompt text for `system_prompt_sha256` binding."""
    ep = (endpoint or "").lower()
    if ep == "anthropic":
        parts: list[str] = []
        if req.get("system") is not None:
            parts.append(_extract_text_blocks(req.get("system"), "system", allow_input_text=False))
        msgs = req.get("messages")
        if isinstance(msgs, list):
            for i, msg in enumerate(msgs):
                if isinstance(msg, Mapping) and msg.get("role") == "system":
                    parts.append(_extract_text_blocks(msg.get("content"), f"messages[{i}].content", allow_input_text=False))
        return "\n".join(parts)
    if ep == "responses":
        parts = []
        instr = req.get("instructions")
        if instr not in (None, ""):
            parts.append(_extract_text_blocks(instr, "instructions", allow_input_text=True))
        items = req.get("input")
        if isinstance(items, list):
            for i, item in enumerate(items):
                if isinstance(item, Mapping) and item.get("role") in ("system", "developer"):
                    parts.append(_extract_text_blocks(item.get("content"), f"input[{i}].content", allow_input_text=True))
        return "\n".join(parts)
    # Default / OpenAI chat completions ("chat" or None)
    parts = []
    msgs = req.get("messages")
    if isinstance(msgs, list):
        for i, msg in enumerate(msgs):
            if isinstance(msg, Mapping) and msg.get("role") in ("system", "developer"):
                parts.append(_extract_text_blocks(msg.get("content"), f"messages[{i}].content", allow_input_text=True))
    return "\n".join(parts)


def has_mongrelkv_request_fields(req: Mapping[str, Any]) -> bool:
    return any(req.get(k) is not None for k in _MONGRELKV_REQ_KEYS)


def validate_and_prepare_request(
    req: dict[str, Any],
    *,
    policy: MongrelKVPolicy,
    store: MongrelKVPageStore | None,
    route_cache: MongrelKVRouteCache | None = None,
    model_arch: str | None = None,
    family: str | None = None,
    is_mock: bool = False,
    endpoint: str | None = None,
    batch_mode: bool = False,
) -> dict[str, Any] | None:
    """Validate MongrelKV fields on an incoming inference request before touching the engine.

    Zero overhead when no MongrelKV fields are present (only escapes caller `cache_salt`
    beginning with `mongrelkv:` per spec/SECURITY.md section 5).
    """
    if not has_mongrelkv_request_fields(req):
        for salt_key in ("cache_salt", "prompt_cache_key"):
            cs = req.get(salt_key)
            if isinstance(cs, str) and cs.startswith("mongrelkv:"):
                req[salt_key] = escape_standard_cache_salt(cs)
        return None

    if not policy.enabled:
        raise MongrelKVRequestError(
            "MongrelKV is disabled; start Strata server with --enable-mongrel-kv-dir",
            code="security_violation",
        )

    # Spec security boundary: thinking / reasoning MUST NOT be enabled with injected MongrelKV pages.
    _enforce_no_thinking_request(req)

    # Fail closed if multimodal media attachments are combined with MongrelKV pages.
    if req.get("images"):
        raise MongrelKVRequestError(
            "multimodal images cannot be combined with MongrelKV page hydration",
            code="invalid_request",
        )
    for list_key in ("messages", "input"):
        items = req.get(list_key)
        if isinstance(items, list):
            for msg in items:
                if not isinstance(msg, Mapping):
                    continue
                content = msg.get("content")
                if isinstance(content, list):
                    for part in content:
                        if isinstance(part, Mapping):
                            ptype = str(part.get("type") or "").strip().lower()
                            if ptype in ("image", "image_url", "input_image", "video", "video_url", "audio", "input_audio") or "image_url" in part:
                                raise MongrelKVRequestError(
                                    f"multimodal content part {ptype or 'image_url'!r} cannot be combined with MongrelKV pages",
                                    code="invalid_request",
                                )

    page_path = req.get("mongrel_kv_page_path")
    if page_path is None:
        page_path = req.get("mongrel_kv_page")
    h1 = req.get("mongrel_kv_page_handle")
    h2 = req.get("mongrelkv_page_handle")
    if h1 is not None and h2 is not None and h1 != h2:
        raise MongrelKVRequestError("conflicting mongrel_kv_page_handle and mongrelkv_page_handle")
    handle = h1 if h1 is not None else h2
    b64 = req.get("mongrel_kv_v2_b64")
    if b64 is None:
        b64 = req.get("mongrelkv_v2_b64")

    sources = sum(1 for x in (page_path, handle, b64) if x is not None)
    if sources == 0:
        raise MongrelKVRequestError(
            "MongrelKV options require mongrel_kv_page_path, mongrel_kv_page_handle, or mongrel_kv_v2_b64"
        )
    if sources > 1:
        raise MongrelKVRequestError(
            "specify only one of mongrel_kv_page_path, mongrel_kv_page_handle, or mongrel_kv_v2_b64"
        )

    pos_offset = req.get("mongrel_kv_pos_offset", 0)
    if type(pos_offset) is not int or pos_offset < 0 or pos_offset > 0xFFFFFFFF:
        raise MongrelKVRequestError("mongrel_kv_pos_offset must be a non-negative 32-bit integer")

    tenant = _validate_id(req.get("mongrel_kv_tenant", "default"), "mongrel_kv_tenant")
    exp_crc32 = req.get("mongrel_kv_crc32")
    if exp_crc32 is not None and not (isinstance(exp_crc32, (int, str)) and type(exp_crc32) is not bool):
        raise MongrelKVRequestError("mongrel_kv_crc32 must be an integer or 8-hex string")
    exp_sha256 = req.get("mongrel_kv_sha256")
    if exp_sha256 is not None:
        exp_sha256 = _check_hex64(exp_sha256, "mongrel_kv_sha256")

    mk = _import_mongrelkv()
    observed_sp = ""
    observed_bf = ""
    observed_origin = 0
    page_sha = ""
    page_crc = 0
    summary: _ValidatedPageSummary
    handoff_path: str | None = None
    handoff_b64: str | None = None

    if page_path is not None:
        if not isinstance(page_path, str):
            raise MongrelKVRequestError("mongrel_kv_page_path must be a string")
        _matched, summary, page_sha, page_crc, observed_sp, observed_bf, observed_origin = _load_and_verify_from_dir(
            policy,
            page_path,
            expected_crc32=exp_crc32,
            expected_sha256=exp_sha256,
            route_cache=route_cache,
            tenant_id=tenant,
        )
        handoff_path = page_path
    elif handle is not None:
        handle = _validate_id(handle, "mongrel_kv_page_handle")
        if not policy.allow_inline_pages:
            raise MongrelKVRequestError(
                "MongrelKV page handles / inline payloads are disabled (start server with --mongrel-kv-allow-inline)",
                code="security_violation",
            )
        if policy.manifest_required:
            raise MongrelKVRequestError(
                "page handles lack verified sidecar manifest provenance required by security policy",
                code="security_violation",
            )
        if store is None:
            raise MongrelKVRequestError("MongrelKV page store is unavailable")
        stored = store.get(tenant, handle)
        if stored is None:
            raise MongrelKVRequestError(f"unknown MongrelKV page handle {handle!r} for tenant {tenant!r}")
        cap = min(policy.max_inline_bytes, MAX_PAGE_BYTES)
        if len(stored.blob) > cap:
            raise MongrelKVRequestError("stored page exceeds maximum inline byte limit", code="capacity_exceeded")
        # Fast cached hit: reuse validated metadata + digests from StoredPage (zero re-parse / re-hash),
        # while enforcing all caller digest pins, policy fingerprints, tenant isolation, and salt rules.
        summary = _summary_from_stored(stored)
        page_sha = stored.sha256
        page_crc = stored.crc32
        _verify_digests_and_policy(
            mk,
            summary,
            page_sha=page_sha,
            page_crc=page_crc,
            policy=policy,
            manifest=None,
            expected_crc32=exp_crc32,
            expected_sha256=exp_sha256,
            digest_error_code="security_violation",
        )
        handoff_b64 = store.get_b64(tenant, stored)
    else:
        if not policy.allow_inline_pages:
            raise MongrelKVRequestError(
                "inline MongrelKV payloads are disabled (start server with --mongrel-kv-allow-inline)",
                code="security_violation",
            )
        if policy.manifest_required:
            raise MongrelKVRequestError(
                "inline payloads lack verified sidecar manifest provenance required by security policy",
                code="security_violation",
            )
        if not isinstance(b64, str) or not b64:
            raise MongrelKVRequestError("mongrel_kv_v2_b64 must be a non-empty base64 string")
        cap = min(policy.max_inline_bytes, MAX_PAGE_BYTES)
        if (len(b64) // 4) * 3 > cap + 3:
            raise MongrelKVRequestError("mongrel_kv_v2_b64 exceeds maximum inline byte limit", code="capacity_exceeded")
        try:
            blob = base64.b64decode(b64, validate=True)
        except Exception:
            raise MongrelKVRequestError("invalid base64 in mongrel_kv_v2_b64") from None
        if not blob or len(blob) > cap:
            raise MongrelKVRequestError("decoded mongrel_kv_v2_b64 empty or exceeds size limit", code="capacity_exceeded")
        page_sha = hashlib.sha256(blob).hexdigest()
        page_crc = zlib.crc32(blob) & 0xFFFFFFFF
        inline_key = ("inline", page_sha, page_crc, policy.policy_digest())
        cached_inline = route_cache.get_digest(inline_key) if route_cache is not None else None
        if cached_inline is not None:
            summary = cached_inline
            _verify_digests_and_policy(
                mk,
                summary,
                page_sha=page_sha,
                page_crc=page_crc,
                policy=None,
                manifest=None,
                expected_crc32=exp_crc32,
                expected_sha256=exp_sha256,
                digest_error_code="security_violation",
            )
        else:
            try:
                summary = _validate_page_summary(mk, blob, validate_numeric=False)
            except Exception as exc:
                raise MongrelKVRequestError(f"invalid inline MongrelKV page: {exc}", code="invalid_request") from None
            _verify_digests_and_policy(
                mk,
                summary,
                page_sha=page_sha,
                page_crc=page_crc,
                policy=policy,
                manifest=None,
                expected_crc32=exp_crc32,
                expected_sha256=exp_sha256,
                digest_error_code="security_violation",
            )
            if route_cache is not None:
                route_cache.put_digest(inline_key, summary, 512)
        handoff_b64 = b64

    # Bind manifest.system_prompt_sha256 (and policy expected_system_prompt_sha256) to the ACTUAL
    # effective HTTP request system prompt; fail closed on /v1/completions which lacks a system prompt boundary!
    ep = (endpoint or "").lower()
    if observed_sp or policy.require_system_prompt_sha256 or policy.expected_system_prompt_sha256:
        if ep == "completions":
            raise MongrelKVRequestError(
                "system_prompt_sha256-bound MongrelKV pages are unsupported on /v1/completions "
                "(no system prompt boundary)",
                code="security_violation",
            )
        effective_sp = _extract_effective_system_prompt(req, endpoint)
        effective_sp_sha = hashlib.sha256(effective_sp.encode("utf-8")).hexdigest()
        if policy.expected_system_prompt_sha256:
            want_sp = _check_hex64(policy.expected_system_prompt_sha256, "expected_system_prompt_sha256")
            if not hmac.compare_digest(effective_sp_sha, want_sp):
                raise MongrelKVRequestError(
                    "effective request system prompt SHA-256 does not match policy expected_system_prompt_sha256",
                    code="security_violation",
                )
        if observed_sp and not hmac.compare_digest(effective_sp_sha, observed_sp):
            raise MongrelKVRequestError(
                "effective request system prompt SHA-256 does not match manifest.system_prompt_sha256",
                code="security_violation",
            )

    fmt = summary.page_format
    n_tokens = summary.n_tokens
    n_layers = summary.n_layers
    has_local_swa = summary.has_local_swa
    arch = (model_arch or "").lower()
    fam = (family or "").lower()

    # Spec/SECURITY.md §2.3: Hybrid manifests (MHSP/CHSP) MUST have captured_token_origin == None or 0.
    if fmt in ("mhsp", "chsp") and observed_origin != 0:
        raise MongrelKVRequestError(
            f"hybrid manifest captured_token_origin must be 0 (or absent/null), got {observed_origin}",
            code="security_violation",
        )

    # Architecture-aware fail-closed gating across Strata engine families.
    if batch_mode and not is_mock:
        raise MongrelKVRequestError(
            "UnsupportedArchitecture: Strata MongrelKV hydration requires single-slot non-batch mode",
            code="unsupported_architecture",
        )
    if fmt == "chsp":
        raise MongrelKVRequestError(
            "UnsupportedArchitecture: Strata does not run Cascade 3 / Mamba-2 (CHSP) models",
            code="unsupported_architecture",
        )
    if fmt == "mhsp":
        if pos_offset != 0:
            raise MongrelKVRequestError("MHSP pages are full-prefix snapshots and require mongrel_kv_pos_offset == 0")
        is_qwen4 = fam == "qwen4" or arch in ("qwen4exp", "qwen4moe", "qwen4", "qwen35moe", "qwen36moe")
        if not (is_mock or is_qwen4):
            raise MongrelKVRequestError(
                f"UnsupportedArchitecture: MHSP requires a Strata Qwen4/hybrid GDN model (active: {fam or arch or 'unknown'})",
                code="unsupported_architecture",
            )
    elif fmt == "mkkv":
        delta_pos = pos_offset - observed_origin
        if has_local_swa and (delta_pos != 0 or pos_offset > 0):
            raise MongrelKVRequestError(
                "MKKV scopes with local SWA layers require mongrel_kv_pos_offset == 0 and delta_pos == 0 "
                f"(pos_offset={pos_offset}, captured_token_origin={observed_origin})"
            )
        if not is_mock:
            raise MongrelKVRequestError(
                f"UnsupportedArchitecture: MKKV sparse global-only KV hydration is not wired on active Strata engine "
                f"({fam or arch or 'unknown'}; use MHSP v1/v2 for Qwen4)",
                code="unsupported_architecture",
            )

    isolation_salt = compute_prefix_cache_salt(
        tenant_id=tenant,
        pos_offset=pos_offset,
        system_prompt_sha256=observed_sp,
        vo_basis_sha256=observed_bf,
        page_sha256_list=[page_sha],
    )
    meta = {
        "format": fmt,
        "path": handoff_path,
        "b64": handoff_b64,
        "pos_offset": pos_offset,
        "captured_token_origin": observed_origin,
        "tenant": tenant,
        "crc32": f"{page_crc:08x}",
        "sha256": page_sha,
        "n_tokens": n_tokens,
        "n_layers": n_layers,
        "isolation_salt": isolation_salt,
    }
    req["_mongrel_kv"] = meta
    req["cache_salt"] = isolation_salt
    # Force Strata engine `ckpt=0` so injected sessions are never checkpointed or parked in RAM/SSD caches!
    req["strata_checkpoint"] = False
    return meta


def engine_gen_keys(sampling: Mapping[str, Any] | None) -> str:
    """Format verified MongrelKV request metadata into Strata GEN protocol key=value fields."""
    if not isinstance(sampling, Mapping):
        return ""
    meta = sampling.get("_mongrel_kv")
    if not isinstance(meta, Mapping):
        cs = sampling.get("cache_salt")
        if isinstance(cs, str) and cs and not any(ord(c) <= 0x20 or ord(c) == 0x7F or c.isspace() for c in cs):
            return f" cache_salt={escape_standard_cache_salt(cs)}"
        return ""
    parts = [" ckpt=0"]
    if meta.get("path"):
        parts.append(f" mongrel_kv_path={_assert_safe_gen_token(str(meta['path']), 'mongrel_kv_path')}")
    elif meta.get("b64"):
        parts.append(f" mongrel_kv_b64={_assert_safe_gen_token(str(meta['b64']), 'mongrel_kv_b64')}")
    if int(meta.get("pos_offset") or 0) > 0:
        parts.append(f" mongrel_kv_pos_offset={int(meta['pos_offset'])}")
    if meta.get("tenant"):
        parts.append(f" mongrel_kv_tenant={_assert_safe_gen_token(str(meta['tenant']), 'mongrel_kv_tenant')}")
    if meta.get("crc32"):
        parts.append(f" mongrel_kv_crc32={_assert_safe_gen_token(str(meta['crc32']), 'mongrel_kv_crc32')}")
    if meta.get("sha256"):
        parts.append(f" mongrel_kv_sha256={_assert_safe_gen_token(str(meta['sha256']), 'mongrel_kv_sha256')}")
    if meta.get("isolation_salt"):
        parts.append(f" cache_salt={_assert_safe_gen_token(str(meta['isolation_salt']), 'cache_salt')}")
    return "".join(parts)
