"""Is a program of one of Strata's own folders running (an engine package, a Control bundle, a shape engine)?  Local only.

A folder in use is never removed: on Windows the removal would take its libraries from under the running engine.  (This was
dsv41_paths.in_use; it never depended on DeepSeek's engine, and every package folder kind uses it.)
"""
from __future__ import annotations

import os
from pathlib import Path

_INTERPRETERS = frozenset({
    "python.exe", "python3.exe", "pythonw.exe", "py.exe",
    "node.exe", "cmd.exe", "powershell.exe", "pwsh.exe", "bash.exe", "sh.exe",
})


def in_use_folders(folders) -> set[str]:
    """Return the normalized (`os.path.normcase(os.path.abspath(f))`) paths from `folders` currently used by a running process.

    Performs ONE process-table scan instead of scanning all OS processes per folder (#12311). On Windows, queries `exe`
    first (fast QueryFullProcessImageNameW) and only inspects `cwd` for interpreter/shell processes so scanning ~250
    system processes does not stall reading every process PEB.
    """
    prefixes: list[tuple[str, str]] = []
    for folder in folders:
        if not folder:
            continue
        norm = os.path.normcase(os.path.abspath(Path(folder)))
        prefixes.append((norm, norm + os.sep))
    if not prefixes:
        return set()
    try:
        import psutil
    except ImportError:
        return set()
    used: set[str] = set()
    attrs = ["exe"] if os.name == "nt" else ["exe", "cwd"]
    for p in psutil.process_iter(attrs):
        if len(used) == len(prefixes):
            break
        try:
            exe = p.info.get("exe")
            places = [exe] if exe else []
            if os.name != "nt":
                cwd = p.info.get("cwd")
                if cwd:
                    places.append(cwd)
            elif exe and os.path.basename(exe).lower() in _INTERPRETERS:
                try:
                    cwd = p.cwd()
                    if cwd:
                        places.append(cwd)
                except (psutil.Error, OSError):
                    pass
            for where in places:
                norm_where = os.path.normcase(os.path.abspath(where) + os.sep)
                for norm, prefix in prefixes:
                    if norm not in used and norm_where.startswith(prefix):
                        used.add(norm)
        except (psutil.Error, OSError, ValueError):
            continue
    return used


def in_use(folder) -> bool:
    """True when any running process's program or working folder lies in `folder` (psutil; without psutil: False)."""
    return bool(in_use_folders([folder]))
