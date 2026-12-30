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
_IDENTITY_CACHE: dict[tuple[str, int, int, bytes, bytes], str] = {}


def full_sha256(path: Path) -> str:
    """Compute full SHA-256 of `path`, caching large files (>= 64 MiB) by `(abs_path, size, mtime_ns, head4k, tail4k)`."""
    import hashlib
    p = Path(path)
    st = p.stat()
    size = int(st.st_size)
    key = None
    if size >= _CACHE_MIN_BYTES:
        with open(p, "rb") as f:
            head = f.read(4096)
            f.seek(max(0, size - 4096))
            tail = f.read(4096)
        key = (str(p.resolve()), size, int(st.st_mtime_ns), head, tail)
        cached = _IDENTITY_CACHE.get(key)
        if cached is not None:
            return cached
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
