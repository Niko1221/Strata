"""``strata models update``: the .strata v3 update of an installed Qwen4-35B-A3B Compact or Balanced that is still the v2 file (strata_control/qwen4_update.py has the steps and the rollback).

  strata models update --config FILE --check          {"ok": true, "update": {...}|null}  nothing is changed or downloaded
  strata models update --config FILE                  runs setup.py --update-tier (the same code the app's Update button runs), lines passed on:
      {"event": "progress", "step", "done", "total"} for the download, {"event": "line", "text"} for the rest, then one {"event": "result", "updated", "needed", "failed", "route_changed", "note"}
  strata models update qwen4-35b-a3b-compact          the model by name (its installed run config is found)

The v2 file is a valid install: nothing runs this on its own, only the person's Update (the app) or this command.  A failed update is not an error here: the result says updated false and why, and the model keeps running as before.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

STEP = "Updating to the v3 file…"
ENGINE_STEP = "Updating the Qwen4 engine, then downloading v3…"          # the engine step of the same click (W1-13); the line setup.py prints for it starts "Updating the Qwen4 engine"
ENGINE_LINE = "Updating the Qwen4 engine"
RESULT_PREFIX = "UPDATE-RESULT "


def add_parser(models_sp) -> None:
    p = models_sp.add_parser("update", help="update an installed Qwen4-35B-A3B Compact or Balanced from the v2 file to v3 (downloaded beside the old one, checked, swapped in; the old file goes last)")
    p.add_argument("name", nargs="?", metavar="MODEL", help="the model (qwen4-35b-a3b-compact, Compact, ...) when --config is not given")
    p.add_argument("--config", metavar="FILE", help="the model's run config")
    p.add_argument("--check", action="store_true", help="only say whether an update is available; nothing is changed or downloaded")
    p.add_argument("--output", choices=("human", "json", "jsonl"), default="human")


def _figures(line: str):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:/|of)\s*(\d+(?:\.\d+)?)\s*GB\b", line)
    return (int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)) if m else None


def find_config(a) -> Path | None:
    if getattr(a, "config", None):
        return Path(a.config)
    name = str(getattr(a, "name", "") or "").strip()
    if not name:
        return None
    from strata_control import qwen4_family
    word = name.lower()
    build = next((b for b in qwen4_family.BUILDS if word in (b.lower(), qwen4_family.TAG + b.lower())), None)
    if build is None:
        return None
    try:
        from strata_cli.launch.catalog import Catalog
        return Catalog().installed_config(qwen4_family.TAG + build.lower())
    except Exception:                                        # noqa: BLE001
        return None


def check(cfg_path: Path) -> dict | None:
    """The update the config is offered (qwen4_update.update_for_config), or None."""
    from strata_control import qwen4_update
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    try:                                                     # a half-made update of an earlier run is put back first (never while one is running)
        info = qwen4_update.update_for_config(cfg)
        from strata_control import qwen4_family
        folder = qwen4_update.tier_folder_of_config(cfg)
        build = qwen4_family.build_of_config(cfg)
        if folder is not None and build in qwen4_family.BUILDS and qwen4_update.recover(folder, build):
            info = qwen4_update.update_for_config(cfg)
        if info is not None:                                 # W1-13: the engine step of the same click (None: the engine here is good enough), read from the manifests and the kept feed, no network
            info = {**info, "engine": qwen4_update.engine_plan(cfg)}
    except Exception:                                        # noqa: BLE001
        return None
    return info


def run_update(cfg_path: Path, on_event=None, proc_holder: list | None = None) -> dict:
    """Run the update through setup.py (a child process, so a Stop ends it cleanly) and return its result {updated, needed, failed, route_changed, rebuilt, note}.  `on_event(dict)` gets the progress and line
    events.  The earlier file is never touched until the new one is checked: any failure is a result, not an exception."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.update(STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(Path(cfg_path).resolve().parent), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    for k in ("STRATA_NEED_ENGINE", "PYTHONHOME", "VIRTUAL_ENV"):
        env.pop(k, None)
    env["PYTHONPATH"] = str(root)
    emit = on_event or (lambda _e: None)
    result: dict = {}
    note = ""
    step = STEP
    try:
        proc = subprocess.Popen([sys.executable, str(root / "setup.py"), "--update-tier", str(cfg_path)], cwd=str(root), env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace")
        if proc_holder is not None:
            proc_holder.append(proc)
        for raw in proc.stdout:
            line = raw.rstrip()
            if not line.strip():
                continue
            if line.startswith(RESULT_PREFIX):
                try:
                    result = json.loads(line[len(RESULT_PREFIX):])
                except ValueError:
                    pass
                continue
            if ENGINE_LINE in line:
                step = ENGINE_STEP
            elif "Downloading the new file" in line:
                step = STEP
            got = _figures(line)
            emit({"event": "progress", "step": step, "done": got[0], "total": got[1]} if got else {"event": "line", "text": line.strip()})
            if line.lstrip().startswith("[!]"):
                note = line.lstrip()[3:].strip()
        proc.wait()
    except OSError as e:
        return {"needed": True, "updated": False, "failed": True, "rebuilt": False, "route_changed": False, "note": f"The update could not be started ({e.strerror or e}). The model keeps running as it is."}
    if not result:
        result = {"needed": True, "updated": False, "failed": True, "rebuilt": False, "route_changed": False,
                  "note": note or "The update did not finish. The model keeps running as it is."}
    return result


def run(a) -> int:
    machine = a.output in ("json", "jsonl")

    def emit(obj: dict) -> None:
        if machine:
            print(json.dumps({"schema_version": 1, **obj}, ensure_ascii=False), flush=True)

    cfg_path = find_config(a)
    if cfg_path is None or not Path(cfg_path).is_file():
        emit({"ok": False, "error": {"code": "no_config", "message": "No installed model of that name was found: give --config FILE or a model such as qwen4-35b-a3b-compact."}})
        if not machine:
            print("strata: no installed Qwen4-35B-A3B Compact or Balanced was found for that name", file=sys.stderr)
        return 2
    info = check(cfg_path)
    if a.check:
        emit({"ok": True, "update": info})
        if not machine:
            eng = (info or {}).get("engine")
            print("update available: " + f"{info['name']} v2 -> v3 ({info['new_bytes'] / 1e9:.1f} GB" + (f", after the Qwen4 engine {eng.get('to') or 'update'}" + (f" ({eng['bytes'] / 1e9:.1f} GB)" if eng.get("bytes") else "") if eng else "") + ")" if info else "nothing to update")
        return 0
    if info is None:
        emit({"ok": True, "event": "result", "updated": False, "needed": False, "failed": False, "note": ""})
        if not machine:
            print("This model is up to date: nothing to do.")
        return 0

    def on_event(ev: dict) -> None:
        emit(ev)
        if not machine and ev.get("event") == "line":
            print(ev["text"])

    res = run_update(cfg_path, on_event)
    emit({"ok": True, "event": "result", **{k: res.get(k) for k in ("updated", "needed", "failed", "rebuilt", "route_changed", "note", "engine_failed")}})
    if not machine:
        print("Updated to the v3 file." if res.get("updated") else (res.get("note") or "The update did not finish: the model keeps running as before."))
    return 0
