"""Which tool version made a prepared file, so a file an older tool made is made again when its output changed.

Setup prepares files once and reuses them for ever: the pack of a model (tools/iq_pack.py: data/packs/<tag>), the 40-block trunk view of a Qwen4 GGUF (tools/qwen4_split_gguf.py)
and the drafter runtime (tools/mtp_rt.py: mtp-rt/).  "There" was the only test, so a pack written by an older tool (an old chat template, no `--compat-bf16`, an older layout)
stayed for good, and only a complete uninstall made it again.

Every file setup prepares gets a stamp (`.strata-prepared.json` inside a folder, `<file>.prepared.json` beside a file) with the tool and the output version that wrote it.  `stale`
says why a prepared file must be made again: its stamp names an older version than REQUIRED asks for.  A file without a stamp (made before stamps existed) is read as version 0.
CURRENT is what the tools write now; REQUIRED is the oldest output still accepted.  Both start where nothing is rebuilt (REQUIRED 0): raise a tool's REQUIRED, in the same
commit that changes its output, and every install rebuilds that file once.  Nothing here touches weights."""
from __future__ import annotations

import json
import time
from pathlib import Path

STAMP_NAME = ".strata-prepared.json"
CURRENT = {"iq_pack": 1, "qwen4_split_gguf": 1, "mtp_rt": 1, "qwen4_mtp_rt": 1}
REQUIRED = {"iq_pack": 0, "qwen4_split_gguf": 0, "mtp_rt": 0, "qwen4_mtp_rt": 0}


def stamp_path(path: Path) -> Path:
    path = Path(path)
    return path / STAMP_NAME if path.is_dir() else path.with_name(path.name + ".prepared.json")


def stamp(path: Path, tool: str, *, version: int | None = None, source: dict | None = None) -> None:
    """Record that `tool` (at its current output version) made `path`, from the file `source` names (source_identity) when there is one.  Never raises: a folder that cannot be written has no
    stamp, which reads as version 0."""
    try:
        target = stamp_path(path)
        data = {"tool": tool, "version": CURRENT[tool] if version is None else int(version), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}
        if source:
            data["source"] = dict(source)
        target.write_text(json.dumps(data), encoding="utf-8")
    except (OSError, KeyError):
        pass


#: chunk size for streaming full-file SHA-256 (C3, #8719)
IDENTITY_CHUNK = 8 << 20
#: files smaller than this are hashed directly instead of trusting stat metadata (guards same-size, same-mtime overwrites)
_CACHE_MIN_BYTES = 64 << 20
_IDENTITY_CACHE: dict[tuple[str, int, int, int, bytes, bytes], str] = {}
_DISK_CACHE_MAX = 256
_DISK_CACHE_LOADED: str | None = None
_DISK_CACHE: dict[str, str] = {}


def _change_time_ns(path: Path, st) -> int:
    """File change time in ns (POSIX st_ctime_ns; Windows NTFS FileBasicInfo.ChangeTime when readable, else st_ctime_ns).
    Moves on every write and mtime change so an in-place rewrite preserving size+mtime invalidates the cache (#12792)."""
    import os
    if os.name != "nt":
        return int(st.st_ctime_ns)
    try:
        import ctypes
        from ctypes import wintypes

        class _BasicInfo(ctypes.Structure):
            _fields_ = [
                ("CreationTime", ctypes.c_longlong),
                ("LastAccessTime", ctypes.c_longlong),
                ("LastWriteTime", ctypes.c_longlong),
                ("ChangeTime", ctypes.c_longlong),
                ("FileAttributes", wintypes.DWORD),
            ]

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        k32.CreateFileW.argtypes = [
            wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
            wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE,
        ]
        k32.GetFileInformationByHandleEx.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.GetFileInformationByHandleEx.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        h = k32.CreateFileW(str(path), 0x80, 0x7, None, 3, 0x02000000, None)
        if h is None or h == ctypes.c_void_p(-1).value:
            return int(st.st_ctime_ns)
        try:
            info = _BasicInfo()
            if not k32.GetFileInformationByHandleEx(h, 0, ctypes.byref(info), ctypes.sizeof(info)):
                return int(st.st_ctime_ns)
            return int(info.ChangeTime) * 100
        finally:
            k32.CloseHandle(h)
    except (OSError, AttributeError, ValueError):
        return int(st.st_ctime_ns)


def _sha_cache_path() -> Path | None:
    try:
        from strata_control import paths
        return paths.state_base() / "prepared_sha_cache.json"
    except Exception:                                        # noqa: BLE001
        return None


def _disk_cache_key(path_str: str, size: int, mtime_ns: int, ctime_ns: int, head: bytes, tail: bytes) -> str:
    import hashlib
    h = hashlib.sha256()
    h.update(f"{path_str}|{size}|{mtime_ns}|{ctime_ns}|".encode("utf-8", "replace"))
    h.update(head)
    h.update(b"|")
    h.update(tail)
    return h.hexdigest()


def _disk_cache_read(cache_path: Path | None) -> dict[str, str]:
    global _DISK_CACHE_LOADED, _DISK_CACHE
    if cache_path is None:
        return {}
    loc = str(cache_path)
    if _DISK_CACHE_LOADED == loc:
        return _DISK_CACHE
    try:
        raw = json.loads(cache_path.read_text(encoding="utf-8"))
        entries = raw.get("entries") if isinstance(raw, dict) else None
        _DISK_CACHE = {str(k): str(v) for k, v in entries.items() if isinstance(k, str) and isinstance(v, str)} if isinstance(entries, dict) else {}
    except (OSError, ValueError):
        _DISK_CACHE = {}
    _DISK_CACHE_LOADED = loc
    return _DISK_CACHE


def _disk_cache_put(cache_path: Path | None, dkey: str, digest: str) -> None:
    if cache_path is None:
        return
    data = _disk_cache_read(cache_path)
    data[dkey] = digest
    while len(data) > _DISK_CACHE_MAX:
        data.pop(next(iter(data)))
    try:
        from strata_control import atomic
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        atomic.write_text(cache_path, json.dumps({"version": 1, "entries": data}, indent=1))
    except Exception:                                        # noqa: BLE001
        pass


def full_sha256(path: Path) -> str:
    """Compute full SHA-256 of `path`, caching large files (>= 64 MiB) in memory and on disk by
    `(abs_path, size, mtime_ns, ctime_ns, head4k, tail4k)` so subsequent launches do not re-hash unchanged multi-GB GGUFs (#12792)."""
    import hashlib
    p = Path(path)
    st = p.stat()
    size = int(st.st_size)
    key = None
    dkey = None
    cache_path = None
    if size >= _CACHE_MIN_BYTES:
        with open(p, "rb") as f:
            head = f.read(4096)
            f.seek(max(0, size - 4096))
            tail = f.read(4096)
        resolved = str(p.resolve())
        mtime_ns = int(st.st_mtime_ns)
        ctime_ns = _change_time_ns(p, st)
        key = (resolved, size, mtime_ns, ctime_ns, head, tail)
        cached = _IDENTITY_CACHE.get(key)
        if cached is not None:
            return cached
        cache_path = _sha_cache_path()
        dkey = _disk_cache_key(resolved, size, mtime_ns, ctime_ns, head, tail)
        disk_hit = _disk_cache_read(cache_path).get(dkey)
        if disk_hit is not None:
            _IDENTITY_CACHE[key] = disk_hit
            return disk_hit
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            blk = f.read(IDENTITY_CHUNK)
            if not blk:
                break
            h.update(blk)
    digest = h.hexdigest()
    if key is not None:
        if len(_IDENTITY_CACHE) > 256:
            _IDENTITY_CACHE.clear()
        _IDENTITY_CACHE[key] = digest
        if dkey is not None:
            _disk_cache_put(cache_path, dkey, digest)
    return digest


def source_identity(path: Path, args=None) -> dict | None:
    """C3 (#8719): What a prepared file was made from, identified by size and FULL SHA-256 (plus extra `args`),
    never just the first and last MiB (which held no expert weights, causing fine-tunes with identical headers
    and sizes to reuse the official model's prepared folder). None when the file cannot be read."""
    import hashlib
    try:
        path = Path(path)
        size = path.stat().st_size
        file_sha = full_sha256(path)
        digest = hashlib.sha256(f"{size}:{file_sha}".encode("ascii"))
        args = [str(a) for a in (args or [])]
        if args:
            digest.update(b"\x00args\x00" + "\x00".join(args).encode("utf-8"))
        out = {"size": size, "digest": digest.hexdigest(), "sha256": file_sha}
        if args:
            out["args"] = args
        return out
    except OSError:
        return None


def source_state(path: Path, source: Path, args=None) -> str:
    """"same" when the stamp of `path` says it was made from a file that looks like `source` now (with the same extra arguments `args`), "changed" when it names another one, "unknown" when
    the stamp has no source (a file made before this, or one that cannot be read)."""
    try:
        data = json.loads(stamp_path(path).read_text(encoding="utf-8"))
        have = data.get("source")
    except (OSError, ValueError, AttributeError):
        return "unknown"
    if not isinstance(have, dict) or not have.get("digest"):
        return "unknown"
    now = source_identity(source, args)
    if now is None:
        return "unknown"
    return "same" if (now["size"], now["digest"]) == (have.get("size"), have["digest"]) else "changed"


def current(path: Path, source: Path, tool: str, args=None) -> bool:
    """Is the prepared file `path` there, not empty, and made from `source` as it is now, with the extra arguments `args`?  By the stamp's source identity, never by the order of two modification
    times.  A file with no source in its stamp (made before this) is current when it is not older than the source (the old test) and no extra arguments are asked for (such a file was made
    without any), and is then stamped with the source, so the question is asked once; an older one, or one that needs arguments it was not made with, is made again."""
    path, source = Path(path), Path(source)
    try:
        if not path.is_file() or path.stat().st_size == 0:
            return False
        state = source_state(path, source, args)
        if state == "same":
            return True
        if state == "changed":
            return False
        if args:
            return False
        if path.stat().st_mtime < source.stat().st_mtime:
            return False
    except OSError:
        return False
    identity = source_identity(source)
    if identity:
        stamp(path, tool, version=version_of(path), source=identity)
    return True


def version_of(path: Path) -> int:
    try:
        data = json.loads(stamp_path(path).read_text(encoding="utf-8"))
        return int(data.get("version") or 0)
    except (OSError, ValueError, TypeError, AttributeError):
        return 0


def stale(path: Path, tool: str, required: dict | None = None) -> str | None:
    """Plain words when `path` was made by an older output of `tool` than `required` (default REQUIRED) accepts, else None.  A path that is not there is not stale: it is missing."""
    path = Path(path)
    if not path.exists():
        return None
    need = int((required or REQUIRED).get(tool, 0))
    have = version_of(path)
    if have >= need:
        return None
    return f"{path.name} was made by an older {tool} (output version {have}, this Strata needs {need})"
