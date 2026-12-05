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
import sys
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


LINK_MODES = ("imported", "separate")


def _normalize_link_mode(mode) -> str | None:
    """The stored mode for a requested one: the old sync-era ``linked`` (and the verb ``import``)
    now mean a one-time ``imported`` copy into our own file."""
    if mode in ("linked", "import", "imported"):
        return "imported"
    if mode == "separate":
        return "separate"
    return None


def _old_terminal_settings_file() -> Path:
    """The OLD Terminal's own settings file, ignoring ``STRATA_SETTINGS_FILE``
    (which in The Strats names OUR file): %APPDATA%/Strata/settings.json on
    Windows, else $XDG_CONFIG_HOME/strata/settings.json. Read-only source."""
    if os.name == "nt":
        return Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming") / "Strata" / "settings.json"
    return Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config") / "strata" / "settings.json"


def _old_legacy_state_file() -> Path:
    """The OLD Strata app's legacy state (~/.strata/data/state.json), ignoring our STRATA_HOME."""
    if os.name == "nt":
        return Path.home() / "AppData" / "data" / "state.json"
    return Path.home() / ".strata" / "data" / "state.json"


def _old_shared_settings_file() -> Path:
    """The OLD shared app settings file (beside the components store), ignoring STRATA_SETTINGS_FILE."""
    environ = {key: value for key, value in os.environ.items() if key != "STRATA_SETTINGS_FILE"}
    return discovery.app_settings_file(environ)


def _is_strats_owned_app_file(path: Path | str) -> bool:
    """Whether a resolved app settings path belongs to The Strats (a path segment names it:
    ``ai.strats.desktop``, ``The Strats``, …). Anything else is the standalone Strata app file."""
    return any("strats" in part.lower() for part in Path(path).parts)


def _has_own_settings(data) -> bool:
    """A side carries a choice of its own when it names a data folder or a serving/setup section with a real key
    (a section holding only ``updated_at``/``writer`` carries no choice). ``install_sync`` is shared bookkeeping,
    not a side's own choice, so it never counts here."""
    if not isinstance(data, dict):
        return False
    folder = data.get("data_dir")
    if isinstance(folder, str) and folder.strip():
        return True
    for name in ("serving", "setup"):
        section = data.get(name)
        if isinstance(section, dict) and any(key not in ("updated_at", "writer") for key in section):
            return True
    return False


def _has_legacy_own(state: dict) -> bool:
    serving, setup = _legacy_patch(state)
    return bool(serving or setup)


def _same_data_dir(first: str, second: str) -> bool:
    return os.path.normcase(os.path.abspath(first)) == os.path.normcase(os.path.abspath(second))


def _recorded_link_mode(*datas) -> str | None:
    for data in datas:
        sync = data.get("install_sync") if isinstance(data, dict) else None
        if isinstance(sync, dict):
            mode = _normalize_link_mode(sync.get("link_mode"))
            if mode in LINK_MODES:
                return mode
    return None


def detect_link_state(app_file: Path | str | None = None, terminal_file: Path | str | None = None,
                      state_file: Path | str | None = None) -> dict:
    """First-setup link state, read-only: this never creates, modifies or backs up any file.

    ``clean`` is true when the app/shared side has no choice of its own (no own serving/setup section and no
    own ``data_dir``, in the shared file or the legacy app state), so an existing Terminal setup can be
    linked to without losing one. A recorded ``install_sync.link_mode`` already answers the question and
    wins over every other signal, including differing ``data_dir`` values.
    """
    app = _read_json(Path(app_file or app_settings_file()))
    terminal = _read_json(Path(terminal_file or terminal_settings_file()))
    state = _read_json(Path(state_file or legacy_state_file()))
    # Our recorded choice lives in OUR file only (never read from the Terminal file).
    mode = _recorded_link_mode(app)
    app_own = _has_own_settings(app) or _has_legacy_own(state)
    terminal_own = _has_own_settings(terminal)
    # Old Strata config worth offering an import for (read-only): the old shared
    # file, the Terminal file (own or collections), or the old legacy state.
    old_app = _read_json(_old_shared_settings_file())
    old_state = _read_json(_old_legacy_state_file())
    has_strata_config = (_has_own_settings(old_app) or _has_collection_config(old_app)
                         or terminal_own or _has_collection_config(terminal)
                         or _has_legacy_own(old_state))
    app_folder, terminal_folder = app.get("data_dir"), terminal.get("data_dir")
    if mode:
        state_name = mode
    elif (isinstance(app_folder, str) and app_folder and isinstance(terminal_folder, str) and terminal_folder
          and not _same_data_dir(app_folder, terminal_folder)):
        state_name = "conflict"
    elif app_own and terminal_own:
        state_name = "conflict"
    elif app_own or terminal_own:
        state_name = "existing"
    else:
        state_name = "none"
    return {"state": state_name, "clean": not app_own, "app": app, "terminal": terminal,
            "has_strata_config": has_strata_config}


def record_link_choice(mode: str, writer: str = "cli", app_file: Path | str | None = None,
                       now: float | None = None) -> dict:
    """Record the first-setup choice.

    The only writer in this pair: it merges only ``install_sync`` (``link_mode``, ``link_source``,
    ``link_recorded_at``, plus the section ``writer``/``updated_at`` the merge stamps) through the existing
    atomic path, so a newer recorded choice still beats a stale writer. No backup.
    """
    stored = _normalize_link_mode(mode)
    if stored not in LINK_MODES:
        raise ValueError(f"link mode must be 'imported' or 'separate', got {mode!r}")
    stamp = time.time() if now is None else float(now)
    return merge({"install_sync": {"link_mode": stored, "link_source": writer, "link_recorded_at": stamp}},
                 writer, path=app_file, now=stamp)


LINK_CONFLICT_PROMPT = ("Strata found setup in both the Terminal and the desktop app, and they look different. "
                        "[L]ink to GUI setup / [K]eep separate: ")
SEPARATE_NOTICE = "strata: keeping the Terminal and desktop app setup separate (conflicting setup found)."


def _same_file(first, second) -> bool:
    return os.path.normcase(os.path.abspath(str(first))) == os.path.normcase(os.path.abspath(str(second)))


def _has_collection_config(data) -> bool:
    """Non-empty ``profiles``/``presets``/``installs`` count as a side's own config, on either side."""
    return isinstance(data, dict) and any(bool(data.get(name)) for name in ("profiles", "presets", "installs"))


def _default_interactive() -> bool:
    try:
        return bool(sys.stdin is not None and sys.stdin.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _stderr_notice(message: str) -> None:
    print(message, file=sys.stderr)


def _read_data_folder(path: Path | str | None) -> tuple[str, float] | None:
    """(folder, changed_at) a settings file names, or None: ``data_dir_at`` seconds, else the file's own time
    (the readDataFolder equivalent; mirrors ``discovery._data_dir_entry``)."""
    target = Path(path or app_settings_file())
    data = _read_json(target)
    folder = data.get("data_dir")
    if not isinstance(folder, str) or not folder:
        return None
    at = data.get("data_dir_at")
    if isinstance(at, bool) or not isinstance(at, (int, float)) or at <= 0:
        try:
            at = target.stat().st_mtime
        except OSError:
            at = 0.0
    return folder, float(at)


def _remember_data_folder(path: Path | str | None, folder: str, at: float) -> None:
    """Merge the winning folder and its time into a settings file, preserving every other key (atomic 0600)."""
    target = Path(path or app_settings_file())
    current = _read_json(target)
    if current.get("data_dir") == folder:
        return
    _write(target, {**current, "data_dir": folder, "data_dir_at": at})


def _sync_data_dir(app_file: Path | str | None = None, terminal_file: Path | str | None = None) -> None:
    """One data folder for the app file and the terminal file, mirroring the JS ``syncDataFolder``
    (re-reads both files, so callers sync after their import). A terminal folder that is gone (deleted,
    or on a disconnected disk) is never adopted: when the app file names a different folder the terminal
    file is repaired from it, and a one-sided gone folder is never propagated into the app file. A usable
    (existing) terminal folder wins only when newer than the app file's (or the app names none); otherwise
    the app folder is written into the terminal file. App-folder existence is not checked, as in the JS."""
    app_path = Path(app_file or app_settings_file())
    terminal_path = Path(terminal_file or terminal_settings_file())
    mine = _read_data_folder(app_path)
    theirs = _read_data_folder(terminal_path)
    theirs_usable = theirs is not None and Path(theirs[0]).exists()
    if not theirs_usable:
        if mine is not None and theirs is not None and not _same_data_dir(mine[0], theirs[0]):
            _remember_data_folder(terminal_path, mine[0], mine[1])
        return
    if mine is None or (not _same_data_dir(mine[0], theirs[0]) and theirs[1] > mine[1]):
        _remember_data_folder(app_path, theirs[0], theirs[1])
    elif not _same_data_dir(mine[0], theirs[0]):
        _remember_data_folder(terminal_path, mine[0], mine[1])


def _normalized_link_view(data) -> dict:
    """A side's link-relevant values: ``serving``/``setup`` minus ``updated_at``/``writer``, its ``data_dir``
    string (None when it names none), and non-empty ``profiles``/``presets``/``installs`` (None when absent
    or empty, so a key present-empty counts the same as a key absent)."""
    if not isinstance(data, dict):
        data = {}
    view = {}
    for name in ("serving", "setup"):
        section = data.get(name)
        view[name] = ({key: value for key, value in section.items() if key not in ("updated_at", "writer")}
                      if isinstance(section, dict) else {})
    folder = data.get("data_dir")
    view["data_dir"] = folder if isinstance(folder, str) and folder.strip() else None
    for name in ("profiles", "presets", "installs"):
        value = data.get(name)
        view[name] = value if bool(value) else None
    return view


def _link_values_equal(app, terminal) -> bool:
    """Whether two dirty sides actually carry the same setup. ``profiles``/``presets``/``installs`` count
    when present (non-empty) on either side; ``data_dir`` counts only when both sides name one -- a
    one-sided folder is propagated by the data-folder sync, never a conflict by itself (that is what
    stops the terminal-only fallthrough from prompting on its second startup)."""
    mine, theirs = _normalized_link_view(app), _normalized_link_view(terminal)
    for name in ("serving", "setup", "profiles", "presets", "installs"):
        if mine[name] != theirs[name]:
            return False
    if mine["data_dir"] is not None and theirs["data_dir"] is not None:
        return _same_data_dir(mine["data_dir"], theirs["data_dir"])
    return True


def _sync_data_dir_into_ours(app_file, terminal_file) -> None:
    """Copy a newer usable Terminal ``data_dir`` pointer into OUR file only.
    The Terminal file is never written; a gone folder is never adopted."""
    app_path = Path(app_file or app_settings_file())
    terminal_path = Path(terminal_file or _old_terminal_settings_file())
    mine = _read_data_folder(app_path)
    theirs = _read_data_folder(terminal_path)
    if theirs is None or not Path(theirs[0]).exists():
        return
    if mine is None or (theirs[1] > mine[1] and not _same_data_dir(mine[0], theirs[0])):
        _remember_data_folder(app_path, theirs[0], theirs[1])


def ensure_startup_link(app_file: Path | str | None = None, terminal_file: Path | str | None = None,
                        state_file: Path | str | None = None, interactive: bool | None = None,
                        ask=None, notice=None, now: float | None = None) -> dict:
    """CLI startup decision, scoped by ownership of the resolved app file.

    Standalone Strata (the resolved app file is NOT The Strats'): behave exactly
    as before this decision existed -- the legacy ``import_existing()`` only, no
    prompt, no recording, no folder sync.

    The Strats (our app file, a path segment naming ``strats``): the Terminal
    file is a READ-ONLY import source; every write (import, pointer, recorded
    choice) goes only to OUR file. ``detect_link_state``'s ``clean`` is
    app-side only, so terminal cleanliness is derived from the returned
    ``terminal`` object (no ``data_dir``, no real ``serving``/``setup`` keys,
    no non-empty profiles/presets/installs = clean).

    1. Recorded ``separate`` in our file: do nothing at all.
    2. Recorded ``imported``: settled, never prompt -- adopt silently, then
       copy a newer usable Terminal folder pointer into ours (never back).
    3. No recorded choice + clean terminal + our-side config: adopt silently,
       pointer into ours, record ``imported``.
    4. No recorded choice + both sides dirty: normalized-equal values adopt
       silently + record ``imported``; differing values are the conflict:
       interactive prompts once -- ``L`` imports into ours + records
       ``imported``; ``K``/empty/invalid/EOF records ``separate`` (ours only).
       Non-interactive records ``separate`` and prints one notice to stderr.
    5. Anything else (terminal-only, or nothing on either side): the legacy
       import into ours, unchanged, no recording.
    """
    resolved_app = Path(app_file or app_settings_file())
    if not _is_strats_owned_app_file(resolved_app):
        detected = detect_link_state(app_file=app_file, terminal_file=terminal_file, state_file=state_file)
        import_existing(app_file=app_file, terminal_file=terminal_file, state_file=state_file, now=now)
        return {"state": detected["state"], "action": "imported"}

    terminal_path = Path(terminal_file or _old_terminal_settings_file())
    old_state_path = _old_legacy_state_file()

    def _import_into_ours() -> None:
        import_existing(app_file=resolved_app, terminal_file=terminal_path,
                        state_file=state_file or old_state_path, now=now)
        _sync_data_dir_into_ours(resolved_app, terminal_path)

    detected = detect_link_state(app_file=resolved_app, terminal_file=terminal_path, state_file=state_file)
    app = detected["app"] if isinstance(detected["app"], dict) else {}
    terminal = detected["terminal"] if isinstance(detected["terminal"], dict) else {}
    recorded = _recorded_link_mode(app)
    if recorded == "separate":
        return {"state": detected["state"], "action": "separate"}
    if _same_file(resolved_app, terminal_path):
        # One file, two names: there is no second side, so keep the legacy
        # import and never prompt or record over it.
        import_existing(app_file=resolved_app, terminal_file=terminal_path, state_file=state_file, now=now)
        return {"state": detected["state"], "action": "imported"}
    if recorded == "imported":
        # Settled: never prompt again, however dirty the Terminal file looks.
        _import_into_ours()
        return {"state": detected["state"], "action": "adopted"}
    terminal_dirty = _has_own_settings(terminal) or _has_collection_config(terminal)
    # ``clean`` is false exactly when our file or our legacy state carries our
    # side's own data_dir/serving/setup choice; collections count too.
    app_has_config = (not detected["clean"]) or _has_own_settings(app) or _has_collection_config(app)
    if not terminal_dirty and app_has_config:
        _import_into_ours()
        record_link_choice("imported", writer="cli", app_file=resolved_app, now=now)
        return {"state": detected["state"], "action": "imported"}
    if terminal_dirty and app_has_config:
        if _link_values_equal(app, terminal):
            _import_into_ours()
            record_link_choice("imported", writer="cli", app_file=resolved_app, now=now)
            return {"state": detected["state"], "action": "imported"}
        if interactive is None:
            interactive = _default_interactive()
        if interactive:
            try:
                answer = (ask if ask is not None else input)(LINK_CONFLICT_PROMPT)
            except (EOFError, OSError):
                answer = ""
            choice = "" if answer is None else str(answer).strip().lower()
            if choice in ("l", "link"):
                _import_into_ours()
                record_link_choice("imported", writer="cli", app_file=resolved_app, now=now)
                return {"state": detected["state"], "action": "imported"}
            record_link_choice("separate", writer="cli", app_file=resolved_app, now=now)
            return {"state": detected["state"], "action": "separate"}
        record_link_choice("separate", writer="cli", app_file=resolved_app, now=now)
        (notice if notice is not None else _stderr_notice)(SEPARATE_NOTICE)
        return {"state": detected["state"], "action": "separate"}
    _import_into_ours()
    return {"state": detected["state"], "action": "imported"}
