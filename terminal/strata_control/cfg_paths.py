"""Paths in a saved run config that name a version folder of Strata's own components, and what to do when an update has removed that folder.

Setup writes absolute paths into the run config: ``cwd`` and ``--expert-profile`` into the Control bundle that ran it
(``<components>/control/<version>/...``), the picture reader and library folders into an engine package
(``<components>/engine/<version>-<platform>-<backend>/...``).  An update puts the new version
beside the old one and removes the versions older than the one before, so the second update after a model was set up deleted the folders its config
names: the model showed as "not installed" and a start failed (#4891; "Qwen breaks each time Strata is updated").

One resolver, used by both sides:

* ``resolve_config(cfg)`` (pure; ``profiles.read_run_config`` calls it, so the doctor, the model list, the launch plan and the runtime host see the
  current folders without a file being written);
* ``repair(configs)`` (runtime.start calls it for the profile being started and every saved profile): the same, written once into the file, one plain
  line for each file it changed.

Only paths in Strata's own folders are touched (``components/control``, ``components/engine``, ``components/shapes/<shape>/engine``), and only when the version folder they
name is GONE, or still there but has lost the FILE the path names (0.2.34) and the current version has it; a path the person typed themselves, a model or pack folder, or a path to a
file that exists is left exactly as it is.  A path whose
file is nowhere in the current version either is not guessed: ``unresolved`` names it.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

_SEP = r"[\\/]"
_STORE = r"(?:components|engine-feed)"
_COMPONENT = re.compile(rf"^(?P<head>(?P<store>.*?{_SEP}(?P<store_name>{_STORE})){_SEP})(?P<kind>control|engine){_SEP}(?P<ver>[^\\/]+)(?P<rest>(?:{_SEP}.*)?)$", re.S)
# an engine package of a model shape: <components>/shapes/<shape>/engine/<version>-<platform>-<backend>[-<variant>] (QA0234 GHV-N-10033: a removed one in `cwd` stopped every start)
_SHAPE_COMPONENT = re.compile(rf"^(?P<head>(?P<store>.*?{_SEP}(?P<store_name>{_STORE})){_SEP}shapes{_SEP}(?P<shape>[^\\/]+){_SEP})engine{_SEP}(?P<ver>[^\\/]+)(?P<rest>(?:{_SEP}.*)?)$", re.S)
_VERSION = re.compile(r"^\d+(?:\.\d+)+")
SKIP_KEYS = ("log", "api_key", "api_keys", "telemetry_read_key")  # paths the engine writes and auth keys (never rewritten, #12528)
SKIP_FLAGS = ("--expert-profile-save",)


def _key(name: str) -> tuple:
    head = str(name).split("-")[0]
    return tuple(int(x) for x in head.split(".") if x.isdigit()), str(name)


def _kind_of(name: str) -> str:
    return str(name).split("-", 1)[1] if "-" in str(name) else ""


def _newest(folder: Path, kind: str | None = None) -> Path | None:
    try:
        found = [d for d in folder.iterdir() if d.is_dir() and _VERSION.match(d.name) and (kind is None or _kind_of(d.name) == kind)]
    except OSError:
        return None
    return max(found, key=lambda d: _key(d.name), default=None)


def _active_control(control: Path) -> Path | None:
    try:
        data = json.loads((control / "active.json").read_text(encoding="utf-8-sig"))
        folder = control / str(data["folder"])
        if folder.is_dir():
            return folder
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return _newest(control)


def _components() -> Path:
    from strata_control import engine_component as ec
    return ec.components_dir()


def resolve_path(value: str) -> tuple[str, bool] | None:
    """For a string that names a file in a version folder of Strata's own that is gone: (the same file in the current version, True) when it is there,
    (value, False) when it is nowhere; None when the string is not such a path or its version folder still exists (nothing to do)."""
    if not isinstance(value, str) or len(value) < 8 or "\n" in value:
        return None
    m = _COMPONENT.match(value)
    shape = None
    if m:
        old = Path(m["head"] + m["kind"] + os.sep + m["ver"])
    else:
        m = _SHAPE_COMPONENT.match(value)
        if not m:
            from strata_control import control_paths
            if control_paths.is_ephemeral_mount(value):
                if os.path.exists(value):
                    return None
                target = _active_control(_components() / "control") or control_paths.this_control()
                repointed = control_paths.repoint_value(value, target)
                if repointed != value:
                    return (repointed, True)
                return (value, False)
            return None
        shape = m["shape"]
        old = Path(m["head"] + "engine" + os.sep + m["ver"])
    if not _VERSION.match(m["ver"]):
        return None
    rest = m["rest"].lstrip("\\/")
    if old.exists():
        # The version folder is still there: a path into it that exists is left as it is. One that has LOST its file (an update replaced the files of a folder it kept, QA0234 GHV-N-10067) is pointed at the
        # same file in the current version when that has it; when it has not, nothing is guessed (the start says what is missing).
        if not rest or (old / rest).exists():
            return None
        found = _current(m, shape, rest)
        return (str(found), True) if found is not None and found != old / rest else None
    current = _current_folder(m, shape)
    if current is None:
        return value, False
    new = current / rest if rest else current
    return (str(new), True) if new.exists() else (value, False)


def _current_in(comps: Path, m, shape: str | None) -> Path | None:
    if shape is not None:
        return _newest(comps / "shapes" / shape / "engine", _kind_of(m["ver"]))
    root = comps / m["kind"]
    return _active_control(root) if m["kind"] == "control" else _newest(root, _kind_of(m["ver"]))


def _current_folder(m, shape: str | None) -> Path | None:
    """The current folder of the kind the matched path names: the active Control, or the newest engine package of the same kind (platform, backend, variant) of the Strata engine or of the shape."""
    comps = _components()
    store = Path(m["store"])
    stores = (store, comps) if m["store_name"] == "engine-feed" else (comps, store)
    seen: set[Path] = set()
    for base in stores:
        if base in seen:
            continue
        seen.add(base)
        found = _current_in(base, m, shape)
        if found is not None:
            return found
    return None


def _current(m, shape: str | None, rest: str) -> Path | None:
    cur = _current_folder(m, shape)
    if cur is None:
        return None
    new = cur / rest
    return new if new.exists() else None


def _walk(obj, found: list, lost: list, key: str = ""):
    if isinstance(obj, str):
        if key in SKIP_KEYS:
            return obj
        res = resolve_path(obj)
        if res is None:
            return obj
        (found if res[1] else lost).append((obj, res[0]))
        return res[0]
    if isinstance(obj, list):
        out, skip = [], False
        for item in obj:
            out.append(item if skip else _walk(item, found, lost, key))
            skip = isinstance(item, str) and item in SKIP_FLAGS
        return out
    if isinstance(obj, dict):
        return {k: _walk(v, found, lost, str(k)) for k, v in obj.items()}
    return obj


def resolve_config(cfg: dict) -> tuple[dict, list, list]:
    """(the config with every path of a removed version folder pointed at the current one, [(old, new)], [(old, "") that exist nowhere])."""
    found: list = []
    lost: list = []
    return _walk(cfg, found, lost), found, [(old, "") for old, _ in lost]


def saved_configs() -> list[Path]:
    """The run config of every saved profile (app-1, app-2, launch-...): the files a start reads."""
    from strata_control import profiles
    out = []
    try:
        for p in profiles.list_profiles():
            if isinstance(p.get("source_config"), str):
                out.append(Path(p["source_config"]))
    except Exception:                                    # noqa: BLE001 - informational
        pass
    return out


def repair(configs) -> tuple[list[str], list[str]]:
    """For a START: every run config in `configs` is resolved and, when a path changed, written once (atomically, nothing else changed).
    Returns (one plain line for each file changed, one plain line for each path that exists nowhere).  Never raises."""
    notes: list[str] = []
    problems: list[str] = []
    seen = set()
    for c in configs:
        c = Path(c)
        if c in seen:
            continue
        seen.add(c)
        try:
            cfg = json.loads(c.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict):
            continue
        from strata_control import retired
        if retired.config_reason(cfg) or retired.config_file_reason(c):
            continue                                     # a DeepSeek config is never written: this Strata does not run it (retired.py)
        new, found, lost = resolve_config(cfg)
        for old, _ in lost:
            problems.append(f"{c.name}: {old} was removed by an update and no file of that name is in the current version; run setup again for this model")
        if not found:
            continue
        try:
            from strata_control import profiles
            profiles._atomic(c, json.dumps(new, indent=2).encode("utf-8"))
        except (OSError, ValueError):
            continue
        notes.append(f"{c.name}: {len(found)} path{'s' if len(found) != 1 else ''} named folders of an earlier Strata version that an update removed ("
                     + ", ".join(sorted({Path(o).name or o for o, _ in found})[:3]) + "); they now name the current version.")
    return notes, problems
