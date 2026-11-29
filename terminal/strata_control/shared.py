"""The settings the Terminal and the desktop app share.

``app-settings.json`` is written by both front ends. Only the allow-listed
``serving``/``setup``/``install_sync`` sections cross over; chats and agent
sessions are never read or copied. Writes are read-modify-write, atomic and
mode 0600, and a section whose ``updated_at`` is newer than this writer's
clock is left alone.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path

from strata_control import discovery

SCHEMA_VERSION = 1
SHARED_SECTIONS = ("serving", "setup", "install_sync")


def app_settings_file() -> Path:
    override = os.environ.get("STRATA_SETTINGS_FILE")
    if override:
        return Path(override)
    return discovery.app_settings_file()


def terminal_settings_file() -> Path:
    return discovery.own_settings_file()


def legacy_state_file() -> Path:
    return Path(os.environ.get("STRATA_HOME") or Path.home() / ".strata") / "data" / "state.json"


def _read_json(path: Path | str | None) -> dict:
    try:
        with Path(path).open("rb") as stream:
            data = json.loads(stream.read(1024 * 1024).decode("utf-8-sig"))
    except (OSError, UnicodeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def read(path: Path | str | None = None) -> dict:
    return _read_json(path or app_settings_file())


def _section_time(section) -> float:
    if not isinstance(section, dict):
        return 0.0
    try:
        value = float(section.get("updated_at") or 0)
    except (TypeError, ValueError):
        return 0.0
    return value if value > 0 else 0.0


def _write(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as stream:
        stream.write(json.dumps(data, indent=2) + "\n")
    try:
        os.chmod(temp, 0o600)
    except OSError:
        pass
    os.replace(temp, path)


def merge(patch: dict, writer: str, path: Path | str | None = None, now: float | None = None) -> dict:
    target = Path(path or app_settings_file())
    current = _read_json(target)
    stamp = time.time() if now is None else float(now)
    data = dict(current)
    data["schema_version"] = int(current.get("schema_version") or SCHEMA_VERSION)
    changed = conflict = False
    for name, value in (patch or {}).items():
        if name not in SHARED_SECTIONS or not isinstance(value, dict):
            continue
        existing = current.get(name) if isinstance(current.get(name), dict) else {}
        if _section_time(existing) > stamp:
            conflict = True
            continue
        data[name] = {**existing, **value, "updated_at": stamp, "writer": writer}
        changed = True
    if not changed:
        return {"data": current, "changed": False, "conflict": conflict}
    data["updated_at"] = max(float(current.get("updated_at") or 0), stamp)
    _write(target, data)
    return {"data": data, "changed": True, "conflict": conflict}


def _state_time(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _legacy_patch(state: dict) -> tuple[dict, dict]:
    serving = {}
    old_serving = state.get("serving")
    if isinstance(old_serving, dict):
        if "apiKey" in old_serving:
            serving["api_key"] = old_serving["apiKey"]
        if "pauseServing" in old_serving:
            serving["pause_serving"] = bool(old_serving["pauseServing"])
        if "otherDevices" in old_serving:
            serving["other_devices"] = bool(old_serving["otherDevices"])
        if "lastModel" in old_serving:
            serving["last_model"] = old_serving["lastModel"]
        if "lastProfile" in old_serving:
            serving["last_profile"] = old_serving["lastProfile"]
        if "updated_at" in old_serving:
            serving["updated_at"] = old_serving["updated_at"]
    setup = {}
    old_setup = state.get("setup")
    if isinstance(old_setup, dict):
        for key in ("complete", "step"):
            if key in old_setup:
                setup[key] = old_setup[key]
        if "flowVersion" in old_setup:
            setup["flow_version"] = old_setup["flowVersion"]
        if "updated_at" in old_setup:
            setup["updated_at"] = old_setup["updated_at"]
    old_beginner = state.get("beginner")
    if isinstance(old_beginner, dict):
        for key, shared_key in (("priority", "priority"), ("contextLength", "context_length"),
                                ("readImages", "read_images"), ("gpuIdle", "gpu_idle")):
            if key in old_beginner:
                setup[shared_key] = old_beginner[key]
    return serving, setup


def _backup(path: Path, now: float) -> Path:
    stamp = int(now)
    out = path.with_name(f"{path.name}.backup-{stamp}.json")
    n = 1
    while out.exists():
        out = path.with_name(f"{path.name}.backup-{stamp}-{n}.json")
        n += 1
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.copy2(path, out)
    except OSError:
        out.write_text(json.dumps(_read_json(path), indent=2) + "\n", encoding="utf-8")
    try:
        os.chmod(out, 0o600)
    except OSError:
        pass
    return out


def import_existing(app_file: Path | str | None = None, terminal_file: Path | str | None = None,
                    state_file: Path | str | None = None, now: float | None = None) -> dict:
    """One-time merge-by-recency import of the old app state and CLI settings."""
    app_path = Path(app_file or app_settings_file())
    terminal_path = Path(terminal_file or terminal_settings_file())
    state_path = Path(state_file or legacy_state_file())
    stamp = time.time() if now is None else float(now)
    app = _read_json(app_path)
    sync = app.get("install_sync") if isinstance(app.get("install_sync"), dict) else {}
    if sync.get("imported_at"):
        return {"imported": False, "backup": sync.get("backup"), "conflicts": []}

    terminal = _read_json(terminal_path)
    state = _read_json(state_path)
    serving, setup = _legacy_patch(state)
    legacy_at = _state_time(state_path)
    data = dict(app)
    data["schema_version"] = int(app.get("schema_version") or SCHEMA_VERSION)
    conflicts = []
    imported = False
    for name, legacy_value in (("serving", serving), ("setup", setup)):
        existing = app.get(name) if isinstance(app.get(name), dict) else {}
        candidates = []
        if legacy_value:
            # The old app state has no per-section time. Once the shared file
            # has a timestamped section, unrelated later state writes (chats,
            # tasks) must not make that stale block win.
            when = _section_time(legacy_value) or (legacy_at if _section_time(existing) == 0 else 0.0)
            candidates.append(("gui", when, legacy_value))
        value = terminal.get(name)
        if isinstance(value, dict):
            candidates.append(("cli", _section_time(value), value))
        if not candidates:
            continue
        candidates.sort(key=lambda item: -item[1])
        source, when, winner = candidates[0]
        if when > _section_time(existing):
            data[name] = {**existing, **winner, "updated_at": when, "writer": source}
            if _section_time(existing):
                conflicts.append({"section": name, "kept": source, "replaced_at": _section_time(existing)})
            imported = True

    for name in ("profiles", "presets", "installs"):
        if name in terminal and name not in data:
            data[name] = terminal[name]
            imported = True

    backup = _backup(app_path, stamp)
    data["install_sync"] = {
        **sync,
        "imported_from": "cli+gui" if terminal_path.exists() else "gui",
        "imported_at": stamp,
        "legacy_state_at": legacy_at,
        "backup": str(backup),
    }
    data["updated_at"] = max(float(data.get("updated_at") or 0), stamp)
    _write(app_path, data)
    return {"imported": imported, "backup": str(backup), "conflicts": conflicts}
