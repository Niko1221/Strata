"""Which model files did Strata download, and which are the person's own?

"Delete version" and every other removal asks here. A file is Strata's to delete only when it is recorded as downloaded by Strata (this ledger, written by
the download service when a file is whole) and has not changed since (same size and modification time), or when setup's own finish mark sits beside it
(the older downloads, from before this ledger). A file the person pointed Strata at ("Use model files I have", --gguf-dir) is recorded as theirs and is
never offered for deletion, wherever it lies. A file nobody has a record of is kept too ("Strata has no record of downloading it").

The ledger is one JSON file in Strata's state folder (strata_control/paths.py state_base()/downloads/provenance.json), written through a temporary file.
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

_lock = threading.Lock()


def ledger_path() -> Path:
    from strata_control import paths
    return paths.state_base() / "downloads" / "provenance.json"


def _key(path) -> str:
    return os.path.normcase(os.path.abspath(str(path)))


def _read() -> dict:
    try:
        data = json.loads(ledger_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = {}
    if not isinstance(data, dict):
        data = {}
    data.setdefault("downloaded", {})
    data.setdefault("user", {})
    return data


def _write(data: dict) -> None:
    from strata_control import atomic
    target = ledger_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic.write_text(target, json.dumps(data, indent=1))


def record_download(path, *, what: str = "", at: float | None = None) -> bool:
    """Say that Strata downloaded this whole file (call it once the file is complete and checked). Returns False when the file is not there."""
    import time
    p = Path(path)
    try:
        st = p.stat()
    except OSError:
        return False
    with _lock:
        data = _read()
        data["downloaded"][_key(p)] = {"path": str(p), "size": st.st_size, "mtime_ns": st.st_mtime_ns, "what": what, "at": at or time.time()}
        data["user"].pop(_key(p), None)
        _write(data)
    return True


def record_user(path, *, what: str = "") -> None:
    """Say that this file or folder is the person's own (they pointed Strata at it). Wins over any download record."""
    import time
    with _lock:
        data = _read()
        data["user"][_key(path)] = {"path": str(path), "what": what, "at": time.time()}
        data["downloaded"].pop(_key(path), None)
        _write(data)


def is_user(path) -> bool:
    """The file lies in, or is, something the person pointed Strata at as their own."""
    user = _read()["user"]
    if not user:
        return False
    k = _key(path)
    return any(k == u or k.startswith(u.rstrip("\\/") + os.sep) for u in user)


def is_downloaded(path) -> bool:
    """Strata downloaded this file and it is as Strata left it (same size and modification time). A file that changed since is not offered for deletion."""
    entry = _read()["downloaded"].get(_key(path))
    if not entry or is_user(path):
        return False
    try:
        st = Path(path).stat()
    except OSError:
        return False
    return st.st_size == entry.get("size") and st.st_mtime_ns == entry.get("mtime_ns")


def why_deletable(path, *, finish_mark: bool = False) -> str | None:
    """The reason Strata may delete this file, or None when it may not. `finish_mark`: setup's <name>.done sits beside it (a download of an older version)."""
    if is_user(path):
        return None
    if is_downloaded(path):
        return "downloaded by Strata"
    if finish_mark:
        return "downloaded by Strata (its finish mark is beside it)"
    return None


def why_kept(path) -> str:
    if is_user(path):
        return "your own file: Strata did not download it"
    entry = _read()["downloaded"].get(_key(path))
    if entry:
        return "changed since Strata downloaded it, so it is kept"
    return "Strata has no record of downloading it, so it is kept"
