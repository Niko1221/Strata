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


def stamp(path: Path, tool: str, *, version: int | None = None) -> None:
    """Record that `tool` (at its current output version) made `path`.  Never raises: a folder that cannot be written has no stamp, which reads as version 0."""
    try:
        target = stamp_path(path)
        target.write_text(json.dumps({"tool": tool, "version": CURRENT[tool] if version is None else int(version), "at": time.strftime("%Y-%m-%dT%H:%M:%S")}), encoding="utf-8")
    except (OSError, KeyError):
        pass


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
