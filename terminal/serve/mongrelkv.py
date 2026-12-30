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
import hashlib
import hmac
import json
import os
import re
import stat
import struct
import sys
import threading
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_PAGE_BYTES = 256 * 1024 * 1024
MAX_MANIFEST_BYTES = 4 * 1024 * 1024
MAX_HMAC_KEY_FILE_BYTES = 4096
DEFAULT_STORE_BYTES = 512 * 1024 * 1024
DEFAULT_STORE_ENTRIES = 256

_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")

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


def _read_confined_single_dir(base_dir: str, req_path: str, max_bytes: int) -> bytes:
    """Component-wise POSIX openat(O_NOFOLLOW | O_NONBLOCK | O_CLOEXEC) + fstat(S_ISREG) confined read."""
    parts = _split_relative_components(req_path)
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    cloexec = getattr(os, "O_CLOEXEC", 0)

    # Reject if base_dir itself is a symlink (strict fail-closed).
    try:
        bst = os.lstat(base_dir)
    except OSError as exc:
        raise MongrelKVRequestError(f"allowed directory unavailable: {exc.strerror or exc}", code="security_violation") from None
    if stat.S_ISLNK(bst.st_mode) or not stat.S_ISDIR(bst.st_mode):
        raise MongrelKVRequestError("allowed directory must be a real non-symlink directory", code="security_violation")

    dir_fd = -1
    leaf_fd = -1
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

        leaf_name = parts[-1]
        try:
            leaf_fd = os.open(leaf_name, os.O_RDONLY | nofollow | nonblock | cloexec, dir_fd=dir_fd)
        except FileNotFoundError:
            raise
        except OSError as exc:
            raise MongrelKVRequestError(
                f"confined file open rejected ({exc.strerror or exc})", code="security_violation"
            ) from None

        st = os.fstat(leaf_fd)
        if not stat.S_ISREG(st.st_mode):
            raise MongrelKVRequestError("MongrelKV target is not a regular file (FIFO/device/dir rejected)", code="security_violation")
        if st.st_size > max_bytes:
            raise MongrelKVRequestError(f"file exceeds maximum size ({max_bytes} bytes)", code="capacity_exceeded")

        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(leaf_fd, min(1024 * 1024, max_bytes - total + 1))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise MongrelKVRequestError(f"file grew past maximum size ({max_bytes} bytes)", code="capacity_exceeded")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        if leaf_fd >= 0:
            os.close(leaf_fd)
        if dir_fd >= 0:
            os.close(dir_fd)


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
        return args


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


class MongrelKVPageStore:
    """Thread-safe, bounded, tenant-partitioned in-memory MongrelKV page store."""

    def __init__(self, max_bytes: int = DEFAULT_STORE_BYTES, max_entries: int = DEFAULT_STORE_ENTRIES):
        self.max_bytes = max(1, int(max_bytes))
        self.max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: dict[tuple[str, str], StoredPage] = {}
        self._cur_bytes = 0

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
            page = mk.parse_mongrelkv_page(blob)
            sha, crc = mk.verify_page_security(
                blob, page, expected_crc32=expected_crc32, expected_sha256=expected_sha256
            )
        except Exception as exc:
            raise MongrelKVRequestError(f"invalid MongrelKV page: {exc}", code="invalid_request") from None

        fmt, n_tokens, n_layers, has_local = _summarize_parsed_page(mk, page)
        stored = StoredPage(
            tenant_id=tenant_id,
            handle=handle,
            page_format=fmt,
            sha256=sha,
            crc32=crc,
            n_tokens=n_tokens,
            n_layers=n_layers,
            has_local_swa=has_local,
            blob=blob,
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
            if len(self._entries) >= self.max_entries or self._cur_bytes + len(blob) > self.max_bytes:
                raise MongrelKVRequestError("MongrelKV page store capacity exceeded", code="capacity_exceeded", status=507)
            self._entries[key] = stored
            self._cur_bytes += len(blob)
            return 200, stored

    def get(self, tenant_id: str, handle: str) -> StoredPage | None:
        with self._lock:
            return self._entries.get((tenant_id, handle))

    def erase(self, tenant_id: str, handle: str) -> bool:
        with self._lock:
            old = self._entries.pop((tenant_id, handle), None)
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


def _summarize_parsed_page(mk: Any, page: Any) -> tuple[str, int, int, bool]:
    if isinstance(page, mk.MongrelKVPage):
        return "mkkv", int(page.n_tokens), int(len(page.layers)), bool(mk.scope_has_local_layers(page.scope))
    if isinstance(page, mk.Qwen4StatePage):
        return "mhsp", int(page.envelope.n_pos), int(len(page.layers)), False
    if isinstance(page, mk.CascadeStatePage):
        return "chsp", int(page.envelope.n_pos), int(len(page.mamba_layers) + len(page.attn_layers)), False
    raise MongrelKVRequestError("unrecognized parsed MongrelKV page type", code="invalid_request")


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


def _verify_expected_model_fingerprint(
    mk: Any,
    page: Any,
    policy: MongrelKVPolicy,
    manifest: Mapping[str, Any] | None = None,
) -> None:
    if not policy.expected_model_fingerprint:
        return
    if isinstance(page, (mk.Qwen4StatePage, mk.CascadeStatePage)):
        want = _check_hex64(policy.expected_model_fingerprint, "expected_model_fingerprint")
        try:
            page.envelope.verify_fingerprints(expected_model=want)
        except Exception as exc:
            raise MongrelKVRequestError(
                f"hybrid page model_fingerprint verification failed: {exc}", code="security_violation"
            ) from None
        if isinstance(manifest, Mapping) and manifest.get("model_fingerprint") is not None:
            got_m = _check_hex64(manifest.get("model_fingerprint"), "manifest.model_fingerprint")
            if not hmac.compare_digest(got_m, want):
                raise MongrelKVRequestError("manifest model_fingerprint mismatch", code="security_violation")
        return
    want_s = str(policy.expected_model_fingerprint).strip()
    if not want_s:
        raise MongrelKVRequestError("expected_model_fingerprint must be non-empty", code="security_violation")
    if not isinstance(manifest, Mapping) or not isinstance(manifest.get("model_fingerprint"), str) or not manifest["model_fingerprint"].strip():
        raise MongrelKVRequestError(
            "expected_model_fingerprint requires manifest model_fingerprint for MKKV pages",
            code="security_violation",
        )
    got_s = manifest["model_fingerprint"].strip()
    if not hmac.compare_digest(got_s, want_s):
        raise MongrelKVRequestError("manifest model_fingerprint mismatch", code="security_violation")


def _load_and_verify_from_dir(
    policy: MongrelKVPolicy,
    req_path: str,
    *,
    expected_crc32: int | str | None,
    expected_sha256: str | None,
) -> tuple[str, bytes, Any, str, int, str, str, int]:
    if not policy.allowed_dirs:
        raise MongrelKVRequestError(
            "MongrelKV disk loading is disabled; start server with --enable-mongrel-kv-dir",
            code="security_violation",
        )
    matched_dir = ""
    blob: bytes | None = None
    last_err: MongrelKVRequestError | None = None
    for d in policy.allowed_dirs:
        try:
            blob = _read_confined_single_dir(d, req_path, MAX_PAGE_BYTES)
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

    mk = _import_mongrelkv()
    try:
        page = mk.parse_mongrelkv_page(blob)
    except Exception as exc:
        raise MongrelKVRequestError(f"invalid MongrelKV binary page: {exc}", code="invalid_request") from None

    manifest_dict: dict[str, Any] | None = None
    manifest_raw: bytes | None = None
    for cand in (_strip_ext(req_path) + ".manifest.json", req_path + ".manifest.json"):
        try:
            manifest_raw = _read_confined_single_dir(matched_dir, cand, MAX_MANIFEST_BYTES)
            break
        except FileNotFoundError:
            continue

    if policy.manifest_required and manifest_raw is None:
        raise MongrelKVRequestError(
            "manifest provenance is required by policy (manifest-less page rejected fail closed)",
            code="security_violation",
        )

    observed_sp = ""
    observed_bf = ""
    observed_folded: bool | None = None
    observed_origin = 0
    raw_sidecar_bytes: bytes | None = None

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
            raw_path = _strip_ext(req_path) + ".raw"
            try:
                raw_sidecar_bytes = _read_confined_single_dir(matched_dir, raw_path, MAX_PAGE_BYTES)
            except FileNotFoundError:
                raise MongrelKVRequestError(
                    "manifest declares content_hash/checksum but .raw sidecar is missing (fail closed)",
                    code="security_violation",
                ) from None
            if has_ch:
                want_raw = _check_hex64(ch_raw.strip(), "manifest.content_hash")
                got_raw = hashlib.sha256(raw_sidecar_bytes).hexdigest()
                if not hmac.compare_digest(got_raw, want_raw):
                    raise MongrelKVRequestError(
                        "manifest content_hash does not match .raw sidecar", code="security_violation"
                    )
            if has_chk:
                want_chk = _check_hex64(chk_raw.strip(), "manifest.checksum")
                got_chk = hashlib.sha256(raw_sidecar_bytes + b"\x01" + blob).hexdigest()
                if not hmac.compare_digest(got_chk, want_chk):
                    raise MongrelKVRequestError(
                        "manifest combined checksum SHA256(raw || 0x01 || page) mismatch", code="security_violation"
                    )

    if policy.require_system_prompt_sha256 and not observed_sp:
        raise MongrelKVRequestError("manifest missing required system_prompt_sha256", code="security_violation")
    if policy.require_base_fingerprint and not observed_bf:
        raise MongrelKVRequestError("manifest missing required base_fingerprint.vo_basis_sha256", code="security_violation")
    if policy.expected_is_oscar_rv_folded is not None:
        if observed_folded is None or observed_folded != policy.expected_is_oscar_rv_folded:
            raise MongrelKVRequestError("manifest is_oscar_rv_folded does not match policy", code="security_violation")

    try:
        page_sha, page_crc = mk.verify_page_security(
            blob,
            page,
            manifest=manifest_dict,
            raw_sidecar_bytes=raw_sidecar_bytes,
            expected_crc32=expected_crc32,
            expected_sha256=expected_sha256,
            expected_system_prompt_sha256=policy.expected_system_prompt_sha256,
            expected_base_fingerprint=policy.expected_base_fingerprint,
            expected_tokenizer_fingerprint=policy.expected_tokenizer_fingerprint,
            expected_adapter_fingerprint=policy.expected_adapter_fingerprint,
            hmac_key=policy.hmac_key,
        )
    except Exception as exc:
        raise MongrelKVRequestError(f"MongrelKV security verification failed: {exc}", code="security_violation") from None

    _verify_expected_model_fingerprint(mk, page, policy, manifest_dict)
    return matched_dir, blob, page, page_sha, page_crc, observed_sp, observed_bf, observed_origin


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
    page_obj: Any = None
    handoff_path: str | None = None
    handoff_b64: str | None = None

    if page_path is not None:
        if not isinstance(page_path, str):
            raise MongrelKVRequestError("mongrel_kv_page_path must be a string")
        _matched, _blob, page_obj, page_sha, page_crc, observed_sp, observed_bf, observed_origin = _load_and_verify_from_dir(
            policy, page_path, expected_crc32=exp_crc32, expected_sha256=exp_sha256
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
        try:
            page_obj = mk.parse_mongrelkv_page(stored.blob)
        except Exception as exc:
            raise MongrelKVRequestError(f"invalid stored MongrelKV page: {exc}", code="invalid_request") from None
        try:
            page_sha, page_crc = mk.verify_page_security(
                stored.blob,
                page_obj,
                expected_crc32=exp_crc32,
                expected_sha256=exp_sha256,
                expected_tokenizer_fingerprint=policy.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=policy.expected_adapter_fingerprint,
            )
        except Exception as exc:
            raise MongrelKVRequestError(f"MongrelKV handle security verification failed: {exc}", code="security_violation") from None
        _verify_expected_model_fingerprint(mk, page_obj, policy, manifest=None)
        handoff_b64 = base64.b64encode(stored.blob).decode("ascii")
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
        try:
            page_obj = mk.parse_mongrelkv_page(blob)
        except Exception as exc:
            raise MongrelKVRequestError(f"invalid inline MongrelKV page: {exc}", code="invalid_request") from None
        try:
            page_sha, page_crc = mk.verify_page_security(
                blob,
                page_obj,
                expected_crc32=exp_crc32,
                expected_sha256=exp_sha256,
                expected_tokenizer_fingerprint=policy.expected_tokenizer_fingerprint,
                expected_adapter_fingerprint=policy.expected_adapter_fingerprint,
            )
        except Exception as exc:
            raise MongrelKVRequestError(f"MongrelKV inline security verification failed: {exc}", code="security_violation") from None
        _verify_expected_model_fingerprint(mk, page_obj, policy, manifest=None)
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

    fmt, n_tokens, n_layers, has_local_swa = _summarize_parsed_page(mk, page_obj)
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
