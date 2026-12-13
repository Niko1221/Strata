"""Reset one model's settings: the one way back to the current defaults without uninstalling Strata.

Why it exists.  An update never rewrites an installed model's run config: the engine options setup chose at install time (`args`), the options the person or an older
version added (`user_args`, `env` entries, Expert-panel keys, `ui_*` numbers the app captured), a saved calibration of an older engine and an active tuning preset all stay, and
every later setup run carries them over (setup.carry_over).  A model that got slower after an update is therefore not helped by another update; only deleting everything did.

What a reset does (nothing is deleted without `apply`):
  * the run config is moved to `<name>.json.reset-<time>.bak` (a copy of what it was, kept beside it) and removed, with Strata's own start script and log for it and the Chat
    settings file (`strata-<tag>.shared-settings.json`); the next prepare / `strata launch` derives a fresh one from the current defaults, reusing the files already on disk;
  * the tuning presets made for this model are deleted, the calibration saved for this PC and this model is forgotten;
  * saved profiles (`strata profile`) that read this run config are LISTED and kept: they are objects the person made on purpose.
What it never touches: model weights, the prepared packs, the draft layers, the picture readers, engine components, app-wide preferences.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any, Callable

#: keys of a run config the app and the Control capture or compute and that survive a setup run (`ui_*` and the Expert panel's own keys): listed in `was`, gone with the config
EXPERT_KEYS = ("parallel", "drafting", "mtp", "ling_mtp", "ling_skip", "q4_mtp", "qwen4_mtp_mode", "q4_loop", "vram_elastic", "lazy_load", "idle_unload_s", "layer_split", "gpu_order",
               "prompt_cache_spread", "effort", "thinking", "reasoning_budget_tokens", "fit_max_tokens", "vision_tokens", "vision_min_tokens", "sampling", "vram_reserve_mib")


#: keys setup writes itself that are not in setup.SETUP_KEYS (they are not carried over, they are made again): not "extra" in the plan
SETUP_ALSO = frozenset({"arch", "open_browser", "cuda", "images", "state_epoch"})


def sidecars(config_path: Path) -> list[Path]:
    """The files that belong to one run config and go with it: its log, start scripts, the earlier-copy `.bak` and the Chat settings."""
    stem = config_path.stem
    tag = stem[len("strata-"):] if stem.startswith("strata-") else stem
    return [config_path.with_name(stem + ".log"), config_path.with_name(stem + ".json.bak"), config_path.with_name(stem + ".bat"), config_path.with_name(stem + ".sh"),
            config_path.with_name(stem + ".cmd"), config_path.with_name(stem + ".shared-settings.json"),
            config_path.with_name("run-" + tag.lower() + ".bat"), config_path.with_name("run-" + tag.lower() + ".sh")]       # the start scripts setup.write_run_script makes: run-<model>.bat / .sh


def read_config(path: Path) -> dict:
    try:
        cfg = json.loads(Path(path).read_text(encoding="utf-8-sig"))
        return cfg if isinstance(cfg, dict) else {}
    except (OSError, ValueError):
        return {}


def what_was_there(cfg: dict, setup_keys: frozenset, setup_env: frozenset) -> dict:
    """What this config holds beyond what setup writes by itself: the state a reset gets rid of, in words a person can read."""
    out: dict[str, Any] = {}
    if cfg.get("user_args"):
        out["user_args"] = cfg["user_args"]
    env = cfg.get("env") if isinstance(cfg.get("env"), dict) else {}
    extra_env = sorted(k for k in env if k not in setup_env)
    if extra_env:
        out["env"] = {k: env[k] for k in extra_env}
    ui = sorted(k for k in cfg if str(k).startswith("ui_") and k not in LAUNCH_THINKING_KEYS)       # (the written-switch marker is setup's own, not something the app captured)
    if ui:
        out["app_captured"] = ui
    expert = sorted(k for k in cfg if k in EXPERT_KEYS)
    if expert:
        out["expert_settings"] = {k: cfg[k] for k in expert}
    other = sorted(k for k in cfg if k not in setup_keys and k not in EXPERT_KEYS and k not in SETUP_ALSO and k != "user_args" and not str(k).startswith("ui_"))
    if other:
        out["other_keys"] = other
    exe = cfg.get("exe")
    if isinstance(exe, str) and exe and not exe.startswith("component:"):
        out["engine_path"] = exe                       # a path of an older install, not "the engine the app picks"
    return out


def plan(config_path: Path, *, setup_module: Any, presets_module: Any = None, profiles_module: Any = None) -> dict:
    """What `apply` would do for this run config.  `setup_module` is terminal/setup.py (SETUP_KEYS, SETUP_ENV, hardware_key, load_settings)."""
    config_path = Path(config_path)
    cfg = read_config(config_path)
    tag = config_path.stem[len("strata-"):] if config_path.stem.startswith("strata-") else config_path.stem
    files = [p for p in [config_path, *sidecars(config_path)] if p.is_file() and not p.is_symlink()]
    presets: list[dict] = []
    if presets_module is not None:
        try:
            name = str(cfg.get("model_name") or "")
            presets = [{"id": p.get("id"), "name": p.get("name")} for p in presets_module.list_presets() if name and str((p.get("choices") or {}).get("model") or "") == name]
        except Exception:                              # noqa: BLE001 - an unreadable preset store is "none"
            presets = []
    key = None
    try:
        key = setup_module.hardware_key(cfg) if cfg else None
        if key and key not in (setup_module.load_settings().get("calibration") or {}):
            key = None
    except Exception:                                  # noqa: BLE001 - a PC whose cards cannot be read has no calibration to find
        key = None
    profiles: list[str] = []
    if profiles_module is not None:
        try:
            for item in profiles_module.list_profiles():
                src = str((item or {}).get("source_config") or "")
                if src and os.path.normcase(os.path.abspath(src)) == os.path.normcase(os.path.abspath(str(config_path))):
                    profiles.append(str(item.get("name")))
        except Exception:                              # noqa: BLE001
            profiles = []
    return {"model": tag, "config": str(config_path), "remove": [str(p) for p in files], "presets": presets, "calibration": key, "profiles_kept": profiles,
            "was": what_was_there(cfg, setup_module.SETUP_KEYS, setup_module.SETUP_ENV), "kept": "model files, prepared packs, draft layers, picture readers, engine components, app-wide preferences"}


#: the thinking level a `strata launch` carries from its earlier start (strata_cli/launch/runner.py EFFORT_KEYS): the keys and the marker go together, so a reset leaves none of them behind
LAUNCH_THINKING_KEYS = ("effort", "thinking", "ui_thinking_written", "reasoning_effort")


def forget_launch_thinking(model_name: str | None, launch_dir: Path | None) -> list[str]:
    """The launch configs of this model (launch/<name>.json) lose their thinking level: `strata launch` carries it from the earlier start, so without this a reset would come back with the Off
    (or the level) the model ran with before.  The next launch then takes the level of the fresh install.  Returns the file names changed."""
    changed: list[str] = []
    if not model_name or launch_dir is None or not Path(launch_dir).is_dir():
        return changed
    for path in sorted(Path(launch_dir).glob("*.json")):
        if path.name.endswith((".choices.json", ".shared-settings.json")):
            continue
        cfg = read_config(path)
        if cfg.get("model_name") != model_name or not any(k in cfg for k in LAUNCH_THINKING_KEYS):
            continue
        for key in LAUNCH_THINKING_KEYS:
            cfg.pop(key, None)
        try:
            path.write_text(json.dumps(cfg, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
            changed.append(path.name)
        except OSError:
            pass                                       # a launch config that cannot be written keeps its level; the reset itself went on
    return changed


def apply(config_path: Path, *, setup_module: Any, presets_module: Any = None, profiles_module: Any = None, now: Callable[[], float] = time.time, launch_dir: Path | None = None) -> dict:
    """Do what `plan` says: copy the config to `<name>.json.reset-<time>.bak`, remove it and its sidecars, delete the model's presets, forget its calibration.
    `launch_dir`: the folder of `strata launch`'s own run configs; the thinking level they carry is forgotten too (forget_launch_thinking).
    Returns the plan with `backup` and what was `removed`.  A file that cannot be removed is listed in `failed`; the rest goes on."""
    config_path = Path(config_path)
    p = plan(config_path, setup_module=setup_module, presets_module=presets_module, profiles_module=profiles_module)
    backup = config_path.with_name(config_path.name + ".reset-" + time.strftime("%Y%m%d-%H%M%S", time.localtime(now())) + ".bak")
    model_name = read_config(config_path).get("model_name")            # (read before the config goes: the launch configs of this model are found by it)
    removed, failed = [], []
    if config_path.is_file():
        try:
            backup.write_bytes(config_path.read_bytes())
            p["backup"] = str(backup)
        except OSError as e:
            raise OSError(f"could not keep a copy of {config_path.name} ({e.strerror or e}); nothing was removed") from e
    for item in p["remove"]:
        target = Path(item)
        if target == backup:
            continue
        try:
            target.unlink()
            removed.append(target.name)
        except FileNotFoundError:
            pass
        except OSError as e:
            failed.append(f"{target.name}: {e.strerror or e}")
    if presets_module is not None:
        for item in p["presets"]:
            try:
                presets_module.delete(str(item["id"]))
                removed.append("preset " + str(item.get("name") or item["id"]))
            except Exception as e:                     # noqa: BLE001
                failed.append(f"preset {item.get('name')}: {e}")
    if p["calibration"]:
        try:
            st = setup_module.load_settings()
            (st.get("calibration") or {}).pop(p["calibration"], None)
            setup_module.save_settings(st)
            removed.append("saved tuning for this PC")
        except Exception as e:                         # noqa: BLE001
            failed.append(f"saved tuning: {e}")
    for name in forget_launch_thinking(model_name, launch_dir):
        removed.append("thinking level in launch/" + name)
    p["removed"], p["failed"] = removed, failed
    return p


def words(result: dict, applied: bool) -> str:
    """The plain-words answer of `plan` / `apply`."""
    was = result.get("was") or {}
    lines = []
    if was:
        def show(v) -> str:
            if isinstance(v, dict):
                return ", ".join(f"{a}={b}" for a, b in v.items())
            if isinstance(v, (list, tuple)):
                return ", ".join(show(x) if isinstance(x, (list, tuple, dict)) else str(x) for x in v) if not all(isinstance(x, str) for x in v) else " ".join(v) if v and str(v[0]).startswith("--") else ", ".join(v)
            return str(v)
        lines.append("What this model had that a fresh install does not: " + "; ".join(f"{k.replace('_', ' ')}: {show(v)}" for k, v in was.items()))
    if applied:
        lines.append("Reset: " + (", ".join(result.get("removed") or []) or "nothing to remove") + ".")
        if result.get("backup"):
            lines.append("A copy of the old run config is kept as " + Path(result["backup"]).name + ".")
        lines.append("Prepare the model again (the app: Prepare; the Terminal: `strata launch --model ...`): it reuses the files on disk and starts from the current defaults.")
    else:
        lines.append("This would remove: " + (", ".join(Path(x).name for x in result.get("remove") or []) or "nothing") + (
            "; " + str(len(result["presets"])) + " tuning preset(s)" if result.get("presets") else "") + ("; the saved tuning for this PC" if result.get("calibration") else "") + ".")
        lines.append("Kept: " + result["kept"] + ".")
        lines.append("Run it again with --yes to do it.")
    if result.get("profiles_kept"):
        lines.append("Saved profiles that read this run config stay (check them): " + ", ".join(result["profiles_kept"]) + ".")
    for f in result.get("failed") or []:
        lines.append("Could not remove " + f)
    return "\n".join(lines)
