"""The update of an installed Qwen4-35B-A3B .strata v2 Compact or Balanced to the v3 file (owner, 2026-12-10: "make sure they can still use old v2 but it will suggest a v3 download").

A v2 install is a valid, runnable install: nothing here (and nothing else in Strata) fetches v3 on its own.  The person asks for it (the app's Update, the Terminal's `strata models update`), and this is what happens:

 1. free disk first: the new file's bytes (less what an earlier try already downloaded) plus a margin (and the conversion the main route needs, when the tier runs there);
 2. the new file is downloaded under a temporary name in a folder of its own beside the old one (`.v3-update/`), and its size and SHA-256 are checked (the caller's `fetch`);
 3. swap: the old file and the main-route / Mac conversion of the tier are moved aside (`*.v2-old`), the new file takes the old name;
 4. the conversion is made again for the new file when the tier runs on the main route (the caller's `rebuild`): a conversion is never used with another `.strata`;
 5. only then the old file and the old conversion are deleted.

If any step fails, the old file and its conversion are put back exactly as they were and the model runs as before; the new file stays in the temporary folder (checked) so the next try does not download it again.
This module holds the steps that are the same everywhere (the order, the moves, the rollback, the lock); the download and the conversion are setup.py's and come in as functions, so the order is tested without a network.
"""
from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Callable

from strata_control import qwen4_family as F

STAGE_NAME = ".v3-update"
LOCK_NAME = ".v3-update.lock"
OLD_SUFFIX = F.UPDATE_OLD_SUFFIX
LOCK_STALE_S = 6 * 3600


def stage_dir(folder) -> Path:
    return Path(folder) / STAGE_NAME


def conversion_dirs(folder, build: str) -> list[Path]:
    """The derived folders of a tier that are made from its .strata file: the main-route conversion (main/<tier>) and the Mac one (metal/<tier>)."""
    return [Path(folder) / F.MAIN_SUBDIR / build.lower(), Path(folder) / F.METAL_SUBDIR / build.lower()]


def tier_folder_of_config(cfg, args=None) -> Path | None:
    """The folder the tier's files are in, from a run config: the folder of the `--model <tier>.strata` of a q4-lite start, else the folder of the PLE table (a main-route start names the converted GGUF, the PLE table is beside the tier)."""
    cfg = cfg if isinstance(cfg, dict) else {}
    words = [str(a) for a in (args if args is not None else cfg.get("args") or [])]
    model = F.model_arg(words)
    if model and str(model).lower().endswith(".strata"):
        return Path(model).parent
    if "--ple-gguf" in words[:-1]:
        return Path(words[words.index("--ple-gguf") + 1]).parent
    return None


def update_for_config(cfg) -> dict | None:
    """The update a saved Qwen4 run config is offered (qwen4_family.tier_update for its tier and folder), or None: not a .strata Compact / Balanced run config, the person's own files, or the files are v3 already.
    Adds "converted" (the config runs the tier on the main route).  (The one plain AMD line is the catalog row's "update_hint": it needs the card.)  Cheap: reads no weights."""
    try:
        if not isinstance(cfg, dict) or cfg.get("own_gguf_dir"):
            return None
        args = [str(a) for a in cfg.get("args") or []]
        build = F.build_of_config(cfg, args)
        folder = tier_folder_of_config(cfg, args)
        if build not in F.BUILDS or folder is None:
            return None
        recover(folder, build)                               # an update that was killed half way (the old file moved aside): put back first; never while one is running (the lock)
        info = F.tier_update(folder, build)
        if info is None:
            return None
        info["converted"] = F.is_main_converted_config(cfg, args)
        return info
    except Exception:                                        # noqa: BLE001 - a mark that cannot be judged is no mark
        return None


def engine_plan(cfg, components=None) -> dict | None:
    """The engine step of the update (owner, W1-13: "Update brings the engine"): what the person's Update installs BEFORE the v3 file, or None when the engine here is good enough.
    The q4_lite engine this PC has is older than the one the kept feed offers for it, or it lacks a capability word the engine of this generation declares for this backend (strata_on_main on CUDA / HIP /
    SYCL, strata_tiers on an Intel Arc card the port fits: qwen4_family.planned_features), or there is none.  No kept feed: the words this Control's packages declare (PLANNED_FEATURES_BY_BACKEND).
    Reads manifests and the kept feed only (no network).  {"shape", "from", "to", "bytes" (the package, 0 when unknown), "lacks": [...]}.  Never raises."""
    try:
        from strata_control import engine_component as ec, shape_engine
        be = str((cfg or {}).get("backend") or "cuda").strip().lower()
        if be not in F.MAIN_BACKENDS:
            return None
        have = shape_engine.newest_version(F.SHAPE, components)
        pkg = shape_engine.planned_package(F.SHAPE, components)
        lacks: list[str] = []
        if have:
            lacks = sorted(w for w in F.planned_features(components, be) if not F.engine_declares(w, components))
        older = pkg is not None and (not have or ec._version_key(str(pkg.version)) > ec._version_key(str(have)))
        if have and not older and not lacks:
            return None
        if not have and pkg is None:
            return None                                       # nothing is installed and nothing is known to fetch: the install flow's business, not the update's
        return {"shape": F.SHAPE, "from": have, "to": str(pkg.version) if pkg is not None else None, "bytes": int(pkg.size) if pkg is not None else 0, "lacks": lacks}
    except Exception:                                        # noqa: BLE001 - not judged: no engine step
        return None


# ---- the lock: one update at a time; a crash leaves a state that the next call undoes ----
def _pid_alive(pid: int) -> bool:
    try:
        import psutil
        return psutil.pid_exists(int(pid))
    except Exception:                                        # noqa: BLE001
        return True


def lock_held(folder) -> bool:
    p = Path(folder) / LOCK_NAME
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if time.time() - float(data.get("at", 0)) > LOCK_STALE_S or not _pid_alive(int(data.get("pid", 0))):
            return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def take_lock(folder) -> bool:
    p = Path(folder) / LOCK_NAME
    if lock_held(folder):
        return False
    try:
        p.unlink()
    except OSError:
        pass
    try:
        fd = os.open(str(p), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except OSError:
        return False
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(json.dumps({"pid": os.getpid(), "at": time.time()}))
    return True


def drop_lock(folder) -> None:
    try:
        (Path(folder) / LOCK_NAME).unlink()
    except OSError:
        pass


def _old(p: Path) -> Path:
    return p.with_name(p.name + OLD_SUFFIX)


def _undo_unfinished(folder, build: str) -> bool:
    """Put back what an update that was stopped half way (a crash, a power cut) left moved aside: the old file and the old conversions return, the new file (it was checked) goes back to the temporary folder."""
    folder = Path(folder)
    path = folder / F.MODEL_FILES[build]
    old = _old(path)
    changed = False
    if old.exists():
        if path.exists():
            try:
                stage_dir(folder).mkdir(parents=True, exist_ok=True)
                os.replace(path, stage_dir(folder) / path.name)
            except OSError:
                return False
        try:
            os.replace(old, path)
            changed = True
        except OSError:
            return changed
    for d in conversion_dirs(folder, build):
        o = _old(d)
        if o.exists():
            shutil.rmtree(d, ignore_errors=True)             # a conversion of the new file that was not finished
            try:
                os.replace(o, d)
                changed = True
            except OSError:
                pass
    return changed


def recover(folder, build: str) -> bool:
    """`_undo_unfinished`, but never while an update is running (the lock).  True when something was put back."""
    if build not in F.BUILDS or lock_held(folder):
        return False
    return _undo_unfinished(folder, build)


def running_model_uses(path, folder=None) -> bool:
    """Is a model running that reads this tier file (or its converted copy under main/<tier>)?  True also when something serves and it cannot be told which one, and when the question cannot be answered:
    a file is never replaced under a running engine."""
    try:
        from strata_control import engine_update, profiles
        mine = os.path.normcase(os.path.abspath(str(path)))
        base = os.path.normcase(os.path.abspath(str(folder if folder is not None else Path(path).parent)))
        derived = (os.path.join(base, F.MAIN_SUBDIR) + os.sep, os.path.join(base, F.METAL_SUBDIR) + os.sep)
        for m in engine_update.running_models():
            if m.kind == "server":
                return True
            prof, _rev = profiles.load(m.profile)
            cfg = json.loads(Path(prof["source_config"]).read_text(encoding="utf-8-sig"))
            for a in [str(x) for x in cfg.get("args") or []]:
                n = os.path.normcase(os.path.abspath(a)) if os.path.isabs(a) else None
                if n and (n == mine or n.startswith(derived)):
                    return True
        return False
    except Exception:                                        # noqa: BLE001
        return True


def _free(folder, free_bytes) -> int | None:
    if free_bytes is not None:
        return int(free_bytes() if callable(free_bytes) else free_bytes)
    probe = Path(folder)
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return shutil.disk_usage(probe).free
    except OSError:
        return None


def room_sentence(need: int, free: int) -> str:
    return f"Not enough free disk space for the update: it needs about {need / 1e9:.1f} GB and {free / 1e9:.1f} GB are free. The model keeps running as it is."


def _why(e) -> str:
    text = (str(e.code) if isinstance(e.code, str) else "the download stopped") if isinstance(e, SystemExit) else str(e)
    return (text or e.__class__.__name__)[:200]


def apply_update(folder, build: str, *, fetch: Callable[[Path], None], rebuild: Callable[[], bool] | None = None, rebuild_bytes: int = 0, free_bytes=None,
                 running: Callable[[Path], bool] | None = None, read_mark: Callable[[Path], str | None] | None = None, write_mark: Callable[[Path, str | None], None] | None = None,
                 say: Callable[[str], None] | None = None, rebuild_wanted: bool | Callable[[], bool] = False, prepare: Callable[[], None] | None = None) -> dict:
    """The update, in the order of the module text.  `fetch(new_path)` downloads the v3 file to `new_path` and checks its size and SHA-256 (raises on any failure); `rebuild()` makes the main-route conversion for the
    new file (True = done); `rebuild_bytes` is the disk it needs; `rebuild_wanted` says the tier runs (or will run) on the main route; `read_mark` / `write_mark` read and write the finish mark of the tier file
    (write_mark(path, None) removes it).  `prepare()` is the engine step (W1-13): it runs after the checks that cost nothing (room, a loaded model) and BEFORE anything of the v3 file is downloaded or touched;
    it raises when the newer engine cannot be had, and then the update ends there (failed, the model and the engine as they were).  `rebuild_wanted` may be a function: it is asked after `prepare`, because a
    newer engine changes the route.  Returns {"needed", "updated", "rebuilt", "note", "failed"}: a failure leaves the old file and its conversion where they were (note says why in plain words); it never raises
    for the things that go wrong on a PC (no room, no connection, a wrong file, a model that is loaded)."""
    say = say or (lambda _t: None)
    folder = Path(folder)
    out = {"needed": False, "updated": False, "rebuilt": False, "note": "", "failed": False}
    if build not in F.BUILDS:
        return out
    if not take_lock(folder):
        out.update(needed=True, note="Another update of this model is running.")
        return out
    try:
        _undo_unfinished(folder, build)
        path = folder / F.MODEL_FILES[build]
        info = F.tier_update(folder, build)
        if info is None:
            return out
        out["needed"] = True
        use = running or (lambda p: running_model_uses(p, folder))
        if use(path):
            out["note"] = "A model is loaded and uses this file: the update waits for the next start."
            return out
        stage = stage_dir(folder)
        new = stage / path.name
        have = 0
        for cand in (new, new.with_name(new.name + ".part")):
            try:
                if cand.is_file():
                    have = max(have, cand.stat().st_size)
            except OSError:
                pass
        wanted_now = rebuild_wanted() if callable(rebuild_wanted) else bool(rebuild_wanted)
        need = max(0, info["new_bytes"] - have) + F.UPDATE_DISK_MARGIN_BYTES + (int(rebuild_bytes) if (wanted_now or prepare is not None) else 0)          # (a newer engine may move the tier to the main route: room for its conversion too)
        free = _free(folder, free_bytes)
        if free is not None and free < need:
            out["failed"] = True
            out["note"] = room_sentence(need, free)
            return out
        if prepare is not None:
            try:
                prepare()
            except (SystemExit, OSError, ValueError, RuntimeError) as e:
                out["failed"] = True
                out["engine_failed"] = True
                out["note"] = f"The newer Qwen4 engine could not be installed ({_why(e)}). The v3 update did not start: the model and the engine keep running as they are."
                return out
        wanted_final = (rebuild_wanted() if callable(rebuild_wanted) else bool(rebuild_wanted)) if prepare is not None else wanted_now          # with the newer engine the route may be another one
        stage.mkdir(parents=True, exist_ok=True)
        say("Downloading the new file ...")
        try:
            fetch(new)
            if not new.is_file() or new.stat().st_size != info["new_bytes"]:
                raise OSError("the new file is not whole")
        except (SystemExit, OSError, ValueError, RuntimeError) as e:
            out["failed"] = True
            out["note"] = f"The new file could not be downloaded or checked ({_why(e)}). The model keeps running as it is."
            return out
        return _swap(folder, build, path, new, info, rebuild, wanted_final, read_mark, write_mark, say, out)
    finally:
        drop_lock(folder)


def _swap(folder, build, path, new, info, rebuild, rebuild_wanted, read_mark, write_mark, say, out) -> dict:
    old = _old(path)
    old_mark_text = read_mark(path) if read_mark else None
    had_conversion = False

    def undo() -> None:
        for d in conversion_dirs(folder, build):
            o = _old(d)
            if o.exists():
                shutil.rmtree(d, ignore_errors=True)
                try:
                    os.replace(o, d)
                except OSError:
                    pass
        if old.exists():
            try:
                if path.exists():
                    os.replace(path, new)                    # the checked new file goes back to the temporary folder
                os.replace(old, path)
            except OSError:
                pass
        if write_mark:
            try:
                write_mark(path, old_mark_text)
            except OSError:
                pass

    try:
        os.replace(path, old)
        for d in conversion_dirs(folder, build):
            if d.exists():
                had_conversion = had_conversion or d.parent.name == F.MAIN_SUBDIR
                os.replace(d, _old(d))
        os.replace(new, path)
        if write_mark:
            write_mark(path, f"sha256 {info['sha256']}")
    except OSError as e:
        undo()
        out["failed"] = True
        out["note"] = f"The new file could not be put in place ({_why(e)}): the model keeps running as before."
        return out
    if rebuild is not None and (had_conversion or rebuild_wanted):
        say("Preparing the model for the new file ...")
        ok = False
        try:
            ok = bool(rebuild())
        except (SystemExit, OSError, ValueError, RuntimeError) as e:
            out["note"] = f"The model could not be prepared for the new file ({_why(e)}): it keeps running as before."
        if not ok:
            undo()
            out["failed"] = True
            out["note"] = out["note"] or "The model could not be prepared for the new file: it keeps running as before."
            return out
        out["rebuilt"] = True
    try:                                                      # the new file is in place and its conversion (if any) is made: the old ones go
        old.unlink()
    except OSError:
        pass
    for d in conversion_dirs(folder, build):
        shutil.rmtree(_old(d), ignore_errors=True)
    shutil.rmtree(stage_dir(folder), ignore_errors=True)
    out["updated"] = True
    out["note"] = ""
    return out
