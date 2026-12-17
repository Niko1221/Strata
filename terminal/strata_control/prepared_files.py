"""Which tool version made a prepared file, so a file an older tool made is made again when its output changed.

Setup prepares files once and reuses them for ever: the pack of a model (bin/strata-prepare iq-pack: data/packs/<tag>, stamped under the name of the Python tool it replaced), the 40-block trunk view of a Qwen4 GGUF (bin/strata-prepare qwen4-trunk, stamped under the name of the Python tool it replaced: its output is the same, byte for byte)
and the drafter runtime (bin/strata-prepare mtp-rt: mtp-rt/).  "There" was the only test, so a pack written by an older tool (an old chat template, no `--compat-bf16`, an older layout)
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


#: how much of a source file's start and end is read to tell it from another file of the same size (the GGUF header holds the tensor offsets, so a different build differs there)
IDENTITY_CHUNK = 1 << 20


def source_identity(path: Path, args=None) -> dict | None:
    """What a prepared file was made from, in a form that does not depend on the clock: the source's size and a SHA-256 of its first and last MiB (and its size).  Not its modification time (#8476:
    a file whose time differs from the prepared file's by a copy, a time zone, a file system with a coarse clock or a network share was taken for changed, and a 25 GB split ran again at every load).
    `args`: the tool's extra arguments for this file (the trunk split's `--iq1s-as-iq1m` of a GSQ-RCO row): part of the digest when there are any, so the same shard prepared with other
    arguments is another file; with none the digest is the one stamps had before (an existing stamp stays current).  None when the file cannot be read."""
    import hashlib
    try:
        path = Path(path)
        size = path.stat().st_size
        digest = hashlib.sha256(str(size).encode("ascii"))
        with open(path, "rb") as f:
            digest.update(f.read(IDENTITY_CHUNK))
            if size > 2 * IDENTITY_CHUNK:
                f.seek(size - IDENTITY_CHUNK)
                digest.update(f.read(IDENTITY_CHUNK))
        args = [str(a) for a in (args or [])]
        if args:
            digest.update(b"\x00args\x00" + "\x00".join(args).encode("utf-8"))
        out = {"size": size, "digest": digest.hexdigest()}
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
