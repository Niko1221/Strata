"""``strata models move-to-main``: the one-time move of an installed Qwen4-35B-A3B .strata model from `strata-q4-lite` to the main `strata` engine (owner, 2026-12-14: one engine).

  strata models move-to-main --config FILE --check      {"ok": true, "move": {...}|null}  nothing is changed
  strata models move-to-main --config FILE              runs setup.py --move-to-main (the same code `strata update` and the app's first Load run), lines passed on:
      {"event": "progress", "step", "done", "total"} for a GB figure, {"event": "line", "text"} for the rest, then one {"event": "result", "moved", "needed", "failed", "reason", "note", "minutes", "seconds"}
  strata models move-to-main qwen4-35b-a3b-compact      the model by name (its installed run config is found)

Nothing is downloaded and the run config is written only when the conversion worked, so a failed move leaves the model running as it was and the next call tries again.  ``check`` says whether a config needs the
move and whether this PC's free disk and engine package allow it now (strata_control/qwen4_move.py): the app's Load decision and the Models page read it.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

STEP = "Preparing the model for the faster engine…"
RESULT_PREFIX = "MOVE-RESULT "


def add_parser(models_sp) -> None:
    p = models_sp.add_parser("move-to-main", help="move an installed Qwen4-35B-A3B Compact, Balanced or Ultra from its older engine to the main engine when the route rule says so (made once from the files on the disk; nothing is downloaded)")
    p.add_argument("name", nargs="?", metavar="MODEL", help="the model (qwen4-35b-a3b-compact, Compact, ...) when --config is not given")
    p.add_argument("--config", metavar="FILE", help="the model's run config")
    p.add_argument("--check", action="store_true", help="only say whether the model needs the move and whether this PC allows it now; nothing is changed")
    p.add_argument("--output", choices=("human", "json", "jsonl"), default="human")


def find_config(a) -> Path | None:
    from strata_cli import tier_update_cmd
    return tier_update_cmd.find_config(a)


def check(cfg_path: Path, **kw) -> dict | None:
    """qwen4_move.of_config for the file, or None (not a model that moves, or the file cannot be read).  Reads manifests, file sizes and the free disk; nothing is changed."""
    from strata_control import qwen4_move
    try:
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return qwen4_move.of_config(cfg, **kw)


def _figures(line: str):
    import re
    m = re.search(r"(\d+(?:\.\d+)?)\s*(?:/|of)\s*(\d+(?:\.\d+)?)\s*GB\b", line)
    return (int(float(m.group(1)) * 1e9), int(float(m.group(2)) * 1e9)) if m else None


def run_move(cfg_path: Path, on_event=None, proc_holder: list | None = None) -> dict:
    """Run the move through setup.py (a child process, so a Stop ends it cleanly) and return its result {needed, moved, failed, reason, note, minutes, seconds}.  `on_event(dict)` gets the progress and line events.
    A move that did not happen is a result, not an exception."""
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.update(STRATA_CONTROL_INSTALL="1", STRATA_INSTALL_DIR=str(Path(cfg_path).resolve().parent), PYTHONNOUSERSITE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1", STRATA_EXIT_WITH_PARENT="1")          # the conversion ends with the Control (or the app) that asked for it: nothing is written to the run config before it is whole
    for k in ("STRATA_NEED_ENGINE", "PYTHONHOME", "VIRTUAL_ENV", "STRATA_NO_ACQUIRE"):          # (the conversion tools are run() steps, which the switch would refuse; the move itself refuses every download and pip entry of setup.py: qwen4_move_no_network)
        env.pop(k, None)
    env["PYTHONPATH"] = str(root)
    emit = on_event or (lambda _e: None)
    result: dict = {}
    note = ""
    try:
        proc = subprocess.Popen([sys.executable, str(root / "setup.py"), "--move-to-main", str(cfg_path)], cwd=str(root), env=env,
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
            got = _figures(line)
            emit({"event": "progress", "step": STEP, "done": got[0], "total": got[1]} if got else {"event": "line", "text": line.strip()})
            if line.lstrip().startswith("[!]"):
                note = line.lstrip()[3:].strip()
        proc.wait()
    except OSError as e:
        return {"needed": True, "moved": False, "failed": True, "reason": "start", "note": f"The move could not be started ({e.strerror or e}). The model keeps running as it is."}
    if not result:
        result = {"needed": True, "moved": False, "failed": True, "reason": "convert", "note": note or "The move did not finish. The model keeps running as it is, and the next Load tries again."}
    return result


def pending_configs(folders=None) -> list[Path]:
    """The run configs of this PC that need the move AND can start it now (qwen4_move.of_config: the rule says main, the disk and the picture reader are there)."""
    from strata_control import discovery, models
    out: list[Path] = []
    try:
        places = [Path(f) for f in folders] if folders is not None else [p for p, _src in models.all_installs()]
    except Exception:                                        # noqa: BLE001
        return out
    for folder in places:
        try:
            for path in discovery.config_files(folder):
                info = check(path)
                if info is not None and info.get("ok"):
                    out.append(path)
        except Exception:                                    # noqa: BLE001
            continue
    return out


def run(a) -> int:
    machine = a.output in ("json", "jsonl")

    def emit(obj: dict) -> None:
        if machine:
            print(json.dumps({"schema_version": 1, **obj}, ensure_ascii=False), flush=True)

    cfg_path = find_config(a)
    if cfg_path is None or not Path(cfg_path).is_file():
        emit({"ok": False, "error": {"code": "no_config", "message": "No installed model of that name was found: give --config FILE or a model such as qwen4-35b-a3b-compact."}})
        if not machine:
            print("strata: no installed Qwen4-35B-A3B model was found for that name", file=sys.stderr)
        return 2
    info = check(cfg_path)
    if a.check:
        emit({"ok": True, "move": info})
        if not machine:
            if info is None:
                print("nothing to move")
            else:
                print(f"{info['build']} can move to the faster engine (one time, about {info['minutes']} min)" if info["ok"] else info["note"])
        return 0
    if info is None:
        emit({"ok": True, "event": "result", "moved": False, "needed": False, "failed": False, "note": ""})
        if not machine:
            print("This model needs no move: nothing to do.")
        return 0

    def on_event(ev: dict) -> None:
        emit(ev)
        if not machine and ev.get("event") == "line":
            print(ev["text"])

    res = run_move(cfg_path, on_event)
    emit({"ok": True, "event": "result", **{k: res.get(k) for k in ("moved", "needed", "failed", "reason", "note", "minutes", "seconds")}})
    if not machine:
        print("The model now runs on the faster engine." if res.get("moved") else (res.get("note") or "The move did not finish: the model keeps running as before."))
    return 0
