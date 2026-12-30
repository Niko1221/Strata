"""The local part of an installed model's launch decision. Never consult a feed."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def describe(report: dict, config: dict, source_sha: str) -> dict:
    """Bind the doctor's component check to the precise files it inspected.

    These are invalidation hints, never authorization to run an executable. Control
    still verifies the selected package and configuration on runtime start.
    """
    parts, optional, required = [], set(), set()
    for part in report.get("components", []):
        path = part.get("path")
        name = part.get("name", "")
        if not path or part.get("kind") not in ("file", "dir", "directory", "folder"):
            if part.get("required") and part.get("status") != "ok":
                required.add(name)
            continue
        file = Path(path)
        try:
            st = file.stat()
            stamp = [str(n) for n in (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)]
        except OSError:
            stamp = None
        parts.append({"path": str(file), "stamp": stamp, "role": name})
        if part.get("status") == "ok":
            continue
        if name == "vision/mmproj":
            optional.add("vision")
        elif name == "mtp":
            optional.add("drafting")
        elif part.get("required"):
            required.add(name)
    missing = None
    if "vision" in optional and config.get("ui_vision_chosen") and config.get("ui_vision_enabled"):
        missing = "vision"
    elif "drafting" in optional and config.get("drafting") == "mtp":
        missing = "drafting"
    action = "load"
    if "engine" in required:
        action = "engine"
    elif required:
        action = "locate" if config.get("own_gguf_dir") or config.get("custom") else "repair"
    elif missing or not (report.get("ok") or optional):
        action = "repair"
    revision = hashlib.sha256(json.dumps([source_sha, parts, action, missing], sort_keys=True).encode()).hexdigest()
    return {"schema": 1, "revision": revision, "configHash": source_sha, "action": action, "missing": missing,
            "optional": sorted(optional), "parts": parts}
