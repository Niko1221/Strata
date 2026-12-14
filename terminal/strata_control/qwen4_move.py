"""The move of an installed Qwen4-35B-A3B .strata config from `strata-q4-lite` to the main `strata` route (owner, 2026-12-14: one engine).

A run config that was written for strata-q4-lite (an installed v2 or v3 Compact / Balanced / Ultra) runs there until the route rule says main for it.  The rule says main for every tier on NVIDIA and Intel Arc
(qwen4_family.uses_main_converter: one engine, no fit / RAM / v2 / picture carve-out, those packages hold no strata-q4-lite); only AMD keeps q4-lite, so a config there needs no move.  On Intel Arc a tier that read pictures
moves with pictures off (the main route has no reader there yet: `pictures_dropped`).  The move makes the main route's one-time conversion of the files that are on the disk already (nothing is
downloaded: setup.qwen4_main_prepare_if_needed) and writes the run config for it.  This module holds the part that needs no conversion tool: whether a config needs the move, whether the disk and the engine
package allow it, the plain words for the Models page, and the one-time minutes.  setup.py (`--move-to-main CONFIG`) does the work; `strata models move` (strata_cli/route_move_cmd.py) and the app's Load call it.

Nothing here writes a file.  Every function is cheap (manifests and file sizes) and never raises: a config that cannot be judged needs nothing.
"""
from __future__ import annotations

import json
import math
import os
import shutil
from pathlib import Path

from strata_control import qwen4_family as F, qwen4_fit

#: the one-time minutes of the move, per tier, as measured (the conversion of the dense GGUF, the engine pack and its fix, the expert profile, the draft layer and the picture reader).  The line the person
#: reads is "Preparing the model for the faster engine (one time, about N min)".  A tier that is not measured is scaled by the size of its dense part (qwen4_fit.METAL_DENSE_BYTES) against the measured tier's until it is measured.
MEASURED_MINUTES = {"Compact": 1.92}          # RTX 5070 PC, Windows, v2 Compact with draft layer and pictures: 115 s (dense GGUF 94, engine pack 16, draft layer 1, picture reader 2); the other tiers are measured on the Linux box and go in here
SCALE_FROM = "Compact"

PREPARING = "Preparing the model for the faster engine (one time, about {n} min)"


def minutes(build: str) -> int:
    """The minutes the one-time move takes for this tier, rounded up (at least 1)."""
    if build in MEASURED_MINUTES:
        return max(1, int(math.ceil(MEASURED_MINUTES[build])))
    base = MEASURED_MINUTES[SCALE_FROM]
    try:
        ratio = qwen4_fit.METAL_DENSE_BYTES[build] / qwen4_fit.METAL_DENSE_BYTES[SCALE_FROM]          # the conversion reads the dense part of the .strata (Compact and Balanced share it), not the experts
    except (KeyError, ZeroDivisionError):
        ratio = 1.0
    return max(1, int(math.ceil(base * max(ratio, 1.0))))


def preparing_line(build: str) -> str:
    return PREPARING.format(n=minutes(build))


def reader_path(backend: str = "cuda", components=None) -> Path | None:
    """The picture reader program (`strata-vision`) of the installed q4_lite engine package: the one the main route's "vision" section names (the install does the same: Path(engine folder) / VEXE).
    None when no engine is installed or the package does not hold it."""
    try:
        from strata_control import shape_engine
        pkg = shape_engine.find(F.SHAPE, components, backend=backend)
        win = os.name == "nt"
        for name in (("strata-vision.exe",) if win else ("strata-vision",)):
            p = Path(pkg.root) / name
            if p.is_file():
                return p
    except Exception:                                        # noqa: BLE001 - no engine here: no reader
        pass
    return None


def _fresh(out: Path, *inputs) -> bool:
    """setup.qwen4_fresh: `out` is there, not empty and not older than every input that exists."""
    try:
        if not out.is_file() or out.stat().st_size == 0:
            return False
        t = out.stat().st_mtime
        return all(Path(i).stat().st_mtime <= t for i in inputs if i is not None and Path(i).exists())
    except OSError:
        return False


def conversion_current(paths: dict, strata: Path, ple: Path) -> bool:
    """Is the main route's dense GGUF made from THIS .strata file already (an earlier, interrupted move got that far)?  The same test as setup.qwen4_main_gguf_current."""
    try:
        from strata_control import prepared_files
        return prepared_files.current(paths["gguf"], strata, "qwen4_main_gguf") and _fresh(paths["gguf"], ple)
    except Exception:                                        # noqa: BLE001
        return False


def _flag(args, flag):
    return args[args.index(flag) + 1] if flag in args[:-1] else None


def of_config(cfg, *, env: dict | None = None, components=None, vram_gib=None, ram_gib=None, free_bytes: int | None = None, reader=None) -> dict | None:
    """Does this saved run config need the move to the main route, and does this PC allow it now?  None: no move (not a Qwen4 .strata config of strata-q4-lite, the person's own files, already on the main
    route, AMD (its tiers stay on strata-q4-lite), or an installed engine older than the main route).  Otherwise
    {"needed": True, "build", "minutes", "pictures", "need_gb", "free_gb", "disk_ok", "reader_ok", "ok", "reason": None | "disk" | "reader", "note": None | one plain sentence for the Models page,
    "strata", "folder"}.  `ok` is True when the move can start now.  `reader`, `free_bytes`, `vram_gib`, `ram_gib` and `components` are for tests; None reads them from this PC."""
    try:
        if not isinstance(cfg, dict) or cfg.get("own_gguf_dir"):
            return None
        args = [str(a) for a in (cfg.get("args") or [])]
        build = F.build_of_config(cfg, args)
        if build not in F.BUILDS or F.is_main_converted_config(cfg, args) or F.program_of(cfg.get("exe")) != F.STRATA_PROGRAM:
            return None
        be = str(cfg.get("backend") or "cuda").strip().lower()
        model = F.model_arg(args)
        if not model or not str(model).lower().endswith(".strata") or not Path(model).is_file():
            return None
        strata = Path(model)
        par = cfg.get("parallel") if isinstance(cfg.get("parallel"), int) and not isinstance(cfg.get("parallel"), bool) else 1
        ctx_word = next((args[i + 1] for i, x in enumerate(args[:-1]) if x in ("--max-ctx", "--max-context")), None)
        try:
            ctx_n = int(ctx_word) if ctx_word is not None else None
        except ValueError:
            ctx_n = None
        wants_pictures = F.config_pictures(cfg, args)
        pictures = wants_pictures and F.main_route_reads_pictures(be, components)          # Intel Arc: pictures travel when the engine package holds the CPU reader (strata_vision); an older SYCL package has none, and strata-q4-lite is gone: the tier moves with pictures OFF
        if not F.uses_main_converter(build, be, env=env, components=components, parallel=par, vram_gib=vram_gib, ctx=ctx_n, model_bytes=strata.stat().st_size, ram_gib=ram_gib, pictures=pictures):
            return None
        if F.tier_engine_ready(build, be, components, env=env) is False:
            return None                                      # the installed engine is older than the main route (no strata_on_main): the config keeps running on it as it is until the engine is updated; the move comes after
        ple_word = _flag(args, "--ple-gguf")
        ple = Path(ple_word) if ple_word else None
        if ple is None or not ple.is_file():
            return None                                      # the PLE table is not beside it: nothing to convert from (the same stop as qwen4_main_prepare_if_needed)
        folder = strata.parent
        paths = F.main_paths(folder, build)
        mtp_raw = cfg.get(F.MTP_CONFIG_KEY)
        has_mtp = bool(mtp_raw) and cfg.get("mtp") is not False and Path(str(mtp_raw)).is_file()
        vis_word = _flag(args, "--vision")
        vision_file = Path(vis_word) if vis_word and not vis_word.startswith("--") and Path(vis_word).is_file() else None
        if vision_file is None and pictures:
            vision_file = F.find_vision(strata, [folder])
        done = conversion_current(paths, strata, ple)
        need = F.main_disk_need_bytes(build, mtp=has_mtp, vision=vision_file is not None) + F.MAIN_DISK_HEADROOM_BYTES
        if free_bytes is None:
            probe = folder
            while not probe.exists() and probe != probe.parent:
                probe = probe.parent
            try:
                free_bytes = shutil.disk_usage(probe).free
            except OSError:
                free_bytes = None
        disk_ok = done or free_bytes is None or int(free_bytes) >= need
        reader_ok = True
        if pictures:
            r = reader if reader is not None else reader_path(be, components)
            reader_ok = r is not None and Path(r).is_file() and vision_file is not None          # the reader program of the engine package and the picture file to convert
        reason = None if (disk_ok and reader_ok) else ("disk" if not disk_ok else "reader")
        note = None
        if reason == "disk":
            note = (f"The faster engine needs {need / 1e9:.0f} GB of free disk space once, and {(free_bytes or 0) / 1e9:.0f} GB is free on {_drive(folder)}. "
                    "The model keeps running as it is; free some space, then press Load again.")
        elif reason == "reader":
            note = "The faster engine needs the picture reader and the picture file, and one of them is not here. The model keeps running as it is; update the engine in Settings, then press Load again."
        return {"needed": True, "build": build, "minutes": minutes(build), "pictures": bool(pictures), "need_gb": round(need / 1e9, 1),
                "free_gb": None if free_bytes is None else round(int(free_bytes) / 1e9, 1), "disk_ok": bool(disk_ok), "reader_ok": bool(reader_ok),
                "ok": reason is None, "reason": reason, "note": note, "converted": bool(done), "pictures_dropped": bool(wants_pictures and not pictures)}
    except Exception:                                        # noqa: BLE001 - a config that cannot be judged needs nothing
        return None


def _drive(folder: Path) -> str:
    anchor = Path(folder).anchor or str(folder)
    return anchor.rstrip("\\/") or str(folder)


def write_config(cfg_path, cfg: dict) -> None:
    """The run config written whole or not at all: a temporary file beside it, then os.replace over it; the earlier one is kept as <name>.bak first (a copy, so the old file is never changed).
    Raises OSError when it cannot be written; the file is then as it was."""
    p = Path(cfg_path)
    bak = p.with_name(p.name + ".bak")
    tmp = p.with_name(p.name + ".move.tmp")
    try:
        if p.is_file():
            shutil.copyfile(p, bak)
        tmp.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        os.replace(tmp, p)
    except OSError:
        try:
            tmp.unlink()
        except OSError:
            pass
        raise
