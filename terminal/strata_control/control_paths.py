"""Paths a run config names inside a Control folder that no longer exists, pointed at this Control.

Setup writes absolute paths into a run config (``cwd``, ``--expert-profile``) that lie inside the Control it ran from. That folder can go away:
the Linux AppImage mounts its bundled Control at ``/tmp/.mount_<random>/usr/lib/Strata/control``, a new name at every start, and an app
reinstall or a Control update moves it too. A path that ends up inside a folder called ``control`` which no longer exists is pointed at the
same file in this Control when the file is there; any other value is left as it is. The app host does the same for the saved files
(app/host/server/native-control.mjs ``repairControlPaths``); this is for a start that reads a run config itself (the update's test start).
"""
from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

_INSIDE = re.compile(r"^(.+?[/\\]control(?:[/\\]\d+(?:\.\d+)+)?)(?=[/\\]|$)(.*)$", re.IGNORECASE)
_EPHEMERAL_MOUNT = re.compile(r"^/tmp/\.mount_[^/]+(?:/|$)")


def is_ephemeral_mount(value: Any) -> bool:
    """True when `value` points inside a Linux AppImage FUSE mount (`/tmp/.mount_*`)."""
    return isinstance(value, str) and bool(_EPHEMERAL_MOUNT.match(value))


def this_control() -> Path:
    """The Control folder this code runs from (the folder that holds ``strata_control``)."""
    return Path(__file__).resolve().parent.parent


def stable_control() -> Path | None:
    """An installed per-user Control folder outside any ephemeral `/tmp/.mount_*` mount, or None."""
    try:
        from strata_control import cfg_paths
        found = cfg_paths._active_control(cfg_paths._components() / "control")
        if found is not None and found.is_dir() and not is_ephemeral_mount(str(found)):
            return found
    except Exception:                                        # noqa: BLE001
        pass
    here = this_control()
    if here.is_dir() and not is_ephemeral_mount(str(here)):
        return here
    return None


def _same(a: str, b: Path) -> bool:
    try:
        return os.path.normcase(os.path.abspath(a)) == os.path.normcase(str(b.resolve()))
    except OSError:
        return False


def repoint_value(value: Any, here: Path | None = None, *, force_ephemeral: bool = False) -> Any:
    """``value`` pointed at ``here`` (default: this Control) when it names a missing path inside another ``control`` folder
    (or any live `/tmp/.mount_*` AppImage path when ``force_ephemeral=True``); else unchanged."""
    if not isinstance(value, str):
        return value
    m = _INSIDE.match(value)
    if not m:
        return value
    here = here or this_control()
    ephemeral = force_ephemeral and is_ephemeral_mount(value)
    try:
        if (not ephemeral and os.path.exists(value)) or _same(m.group(1), here):
            return value
    except OSError:
        return value
    rest = m.group(2).lstrip("/\\")
    candidate = here.joinpath(*re.split(r"[/\\]", rest)) if rest else here
    return str(candidate) if candidate.exists() else value


def repoint(cfg: dict, here: Path | None = None, *, force_ephemeral: bool = False) -> dict:
    """A copy of the run config with ``cwd`` and every ``args`` value repointed (see repoint_value)."""
    out = dict(cfg)
    if "cwd" in out:
        cwd_val = repoint_value(out["cwd"], here, force_ephemeral=force_ephemeral)
        if isinstance(cwd_val, str) and is_ephemeral_mount(cwd_val) and (force_ephemeral or not os.path.exists(cwd_val)):
            target = here or this_control()
            if target.exists() and not is_ephemeral_mount(str(target)):
                cwd_val = str(target)
        out["cwd"] = cwd_val
    if isinstance(out.get("args"), list):
        out["args"] = [repoint_value(a, here, force_ephemeral=force_ephemeral) for a in out["args"]]
    return out


def sanitize_for_save(cfg: dict, *, stable: Path | None = None) -> dict:
    """Before persisting a shared run config: if running from an ephemeral AppImage `/tmp/.mount_*` folder and a
    stable per-user Control folder exists, rewrite those paths to the stable Control so later Terminal serves work
    after the AppImage exits (#11152)."""
    has_ephemeral = is_ephemeral_mount(cfg.get("cwd")) or (
        isinstance(cfg.get("args"), list) and any(is_ephemeral_mount(a) for a in cfg["args"])
    )
    if not has_ephemeral:
        return cfg
    target = stable if stable is not None else stable_control()
    if target is None or is_ephemeral_mount(str(target)) or not target.exists():
        return cfg
    return repoint(cfg, target, force_ephemeral=True)
