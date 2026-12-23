"""Retired-model compatibility helper (DeepSeek-V4.1-Flash-1214 was un-retired in 0.2.39).

Previously (0.2.14–0.2.38), DeepSeek-V4.1-Flash was refused across Control, setup, serve, and the desktop app.
As of 0.2.39, DeepSeek-V4.1-Flash-1214 (`strata-dsv41`, direct GGUF + Engram + DSpark-3 + Vision) is a fully
supported model family (`strata_control/dsv41_family.py`, `dsv41_fit.py`).

This module stays in place as a harmless compatibility shim so older callers never fail to import it, and all
active DeepSeek-V4.1-Flash-1214 configs, names, files, and folders are accepted (not retired).
"""
from __future__ import annotations

import json
import os
import re
import struct
from pathlib import Path
from typing import Any, Iterable, Mapping

#: Empty: DeepSeek-V4.1-Flash-1214 is active and supported (0.2.39+).
FAMILY = ""
ENGINE_NAMES: tuple[str, ...] = ()
MODEL_NAMES: frozenset[str] = frozenset()
AMBIGUOUS: frozenset[str] = frozenset()
TAG = "deepseek-v4.1-flash"
_DIR_ENTRIES = 200
_GGUF_HEAD = 1 << 20

REFUSED = "{name} is no longer supported by this version of Strata, so it was not started."
FILES_STAY = "Its files are still on this computer: {size} in {folder}. Nothing was changed or deleted."
NEXT = "If you no longer need these files, you can delete that folder to free the space."
ROW = "No longer supported."
ROW_FILES = "No longer supported. {size} in {folder}."
NOT_OFFERED = "This model is no longer offered. Run `strata launch` to choose a supported model."
OWN_FILES = "These model files ({size} in {folder}) are no longer supported; nothing in the folder was changed."
OWN_FILES_NOSIZE = "These model files (in {folder}) are no longer supported; nothing in the folder was changed."
SERVER = "[strata] this config runs a retired model ({why}). The model files were not changed."
LEFT_AS_IS = "{name}: retired model, left as it is."
WHY = {"arch": "retired arch", "engine": "retired engine", "tokenizer": "retired tokenizer", "gguf": "retired model file", "name": "retired model name"}


def is_name(word: Any, family: Any = None) -> bool:
    """DeepSeek-V4.1-Flash-1214 is active (0.2.39+): no currently retired family names."""
    return False


def is_file_name(name: Any) -> bool:
    """DeepSeek-V4.1-Flash-1214 files are active (0.2.39+): never treated as retired."""
    return False


def gguf_arch(path: Any) -> str | None:
    """general.architecture of a GGUF file, read from its first megabyte (None: not a GGUF, unreadable, or not found early)."""
    try:
        with open(path, "rb") as f:
            head = f.read(_GGUF_HEAD)
    except (OSError, TypeError, ValueError):
        return None
    if len(head) < 24 or head[:4] != b"GGUF":
        return None
    try:
        pos = 8 + 8                                    # magic, version, tensor count
        (n_kv,) = struct.unpack_from("<Q", head, pos)
        pos += 8
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        for _ in range(min(n_kv, 64)):
            (klen,) = struct.unpack_from("<Q", head, pos)
            pos += 8
            key = head[pos:pos + klen].decode("utf-8", "replace")
            pos += klen
            (vtype,) = struct.unpack_from("<I", head, pos)
            pos += 4
            if vtype == 8:                             # a string
                (slen,) = struct.unpack_from("<Q", head, pos)
                pos += 8
                value = head[pos:pos + slen].decode("utf-8", "replace")
                pos += slen
                if key == "general.architecture":
                    return value
            elif vtype in sizes:
                pos += sizes[vtype]
            else:
                return None
            if pos > len(head):
                return None
    except (struct.error, ValueError):
        return None
    return None


def config_reason(cfg: Any) -> str | None:
    """DeepSeek-V4.1-Flash-1214 configs are active (0.2.39+): returns None."""
    return None


def read_config(path: Any) -> dict | None:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except (OSError, ValueError, TypeError):
        return None
    return data if isinstance(data, dict) else None


def config_file_reason(path: Any) -> str | None:
    """DeepSeek-V4.1-Flash-1214 configs are active (0.2.39+): returns None."""
    return None


def folder_reason(path: Any) -> str | None:
    """DeepSeek-V4.1-Flash-1214 folders are active (0.2.39+): returns None."""
    return None


def _top_files(folder: Path) -> tuple[int, int]:
    total = count = 0
    try:
        with os.scandir(folder) as it:
            for i, entry in enumerate(it):
                if i >= _DIR_ENTRIES:
                    break
                try:
                    if entry.is_file():
                        total += entry.stat().st_size
                        count += 1
                except OSError:
                    continue
    except OSError:
        pass
    return total, count


def config_folders(cfg: Mapping) -> list[Path]:
    args = [str(x) for x in (cfg.get("args") or []) if isinstance(x, (str, int, float))]
    out: list[Path] = []
    for flag in ("--pack", "--model"):
        if flag in args and args.index(flag) + 1 < len(args):
            p = Path(args[args.index(flag) + 1])
            q = p if p.is_dir() else (p.parent if p.is_file() else None)
            if q is not None and q.is_dir() and q not in out:
                out.append(q)
    return out


def where(folders: Iterable[Path]) -> tuple[str, int] | None:
    folders = list(folders)
    total, names = 0, []
    for f in folders:
        size, count = _top_files(f)
        if count:
            total += size
            names.append(str(f))
    return (" and ".join(names), total) if names else None


def size_words(n: int) -> str:
    gb = max(n, 0) / 1e9
    return f"{gb:.0f} GB" if gb >= 10 else f"{gb:.1f} GB"


_LABELS = {
    "gsq-rco-iq1_s": "GSQ-RCO IQ1_S (1.50 bpw)",
    "gsq-rco-iq1_m": "GSQ-RCO IQ1_M (1.75 bpw)",
    "gsq-rco-iq2_xxs": "GSQ-RCO IQ2_XXS (2.00 bpw)",
    "gsq-rco-1.25": "GSQ-RCO 1.25 bpw",
    "gsq-rco-1.5": "GSQ-RCO IQ1_S (1.50 bpw)",
    "gsq-rco-1.75": "GSQ-RCO IQ1_M (1.75 bpw)",
    "gsq-rco-2.0": "GSQ-RCO IQ2_XXS (2.00 bpw)",
    "gsq-rco-2.25": "GSQ-RCO 2.25 bpw",
    "ist-das-2.00bpw": "GSQ-RCO IQ2_XXS (2.00 bpw)",
    "ist-das-2.25bpw": "GSQ-RCO 2.25 bpw",
    "ist-das-1.75bpw": "GSQ-RCO IQ1_M (1.75 bpw)",
}


def title(cfg: Mapping | None = None, path: Any = None) -> str:
    stem = Path(str(path)).stem.lower() if path else ""
    head = "strata-" + TAG + "-"
    if stem.startswith(head):
        size = stem[len(head):]
        return "DeepSeek-V4.1-Flash-1214 " + _LABELS.get(size, size.upper())
    return "DeepSeek-V4.1-Flash-1214"


def refusal(cfg: Mapping | None, name: str | None = None) -> str:
    t = name or (cfg or {}).get("model_name") or "This model"
    lines = [REFUSED.format(name=t)]
    found = where(config_folders(cfg)) if isinstance(cfg, Mapping) else None
    if found:
        lines.append(FILES_STAY.format(size=size_words(found[1]), folder=found[0]))
    lines.append(NEXT)
    return " ".join(lines)


def row_line(cfg: Mapping | None) -> str:
    found = where(config_folders(cfg)) if isinstance(cfg, Mapping) else None
    return ROW_FILES.format(size=size_words(found[1]), folder=found[0]) if found else ROW


def own_files(path: Any) -> str:
    p = Path(path)
    folder = p if p.is_dir() else p.parent
    found = where([folder])
    return OWN_FILES.format(size=size_words(found[1]), folder=found[0]) if found else OWN_FILES_NOSIZE.format(folder=folder)


def server_line(reason: str) -> str:
    return SERVER.format(why=WHY.get(reason, reason))


def left_as_is(name: str) -> str:
    return LEFT_AS_IS.format(name=name)

