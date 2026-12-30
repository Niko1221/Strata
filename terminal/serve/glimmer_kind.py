"""Muse-Glimmer 1.5 30B (`strata-glimmer`) engine kind adapter for `terminal/serve/`.

Unifies Strata's `*_kind.py` naming (`glimmer_kind.py`) with the battle-tested `muse_kind.py`
serve integration, supporting both `component:strata-glimmer` and `component:strata-muse`.
"""

from __future__ import annotations

from pathlib import Path

from serve import muse_kind as _mk
from strata_control import glimmer_family as fam

ARCH = fam.ARCH
EXE_PREFIX = "strata-glimmer"
EXE_PREFIXES = ("strata-glimmer", "strata-muse")
REFERENCE = f"component:{fam.COMPONENT}"
REFERENCES = (REFERENCE, _mk.REFERENCE)
END_TEXTS = fam.END_TEXTS
MODEL_IDS = (
    "muse-glimmer",
    "muse-glimmer-1.5-30b",
    "glimmer",
    *(f"glimmer-{b.lower()}" for b in fam.BUILDS),
)
REFUSED = dict(_mk.REFUSED)
NO_IMAGES_REPLY = _mk.NO_IMAGES_REPLY


def is_glimmer(cfg: dict | None) -> bool:
    if not isinstance(cfg, dict):
        return False
    if cfg.get("arch") == ARCH:
        return True
    exe = str(cfg.get("exe") or "")
    if exe in REFERENCES:
        return True
    return _mk.is_muse(cfg)


def is_glimmer_exe(exe) -> bool:
    return _mk.is_muse_exe(exe)


def is_glimmer_model_path(path) -> bool:
    if _mk.is_muse_model_path(path):
        return True
    p = Path(str(path or "").replace("\\", "/"))
    name = p.name.lower()
    if name in ("2.5.gguf", "2.75.gguf", "3.0.gguf", "3.25.gguf"):
        parent = p.parent.name.lower()
        return any(tok in parent for tok in ("glimmer", "muse", "gsq"))
    return False


def slot_cache_args(args: list[str], cfg: dict, exe: str | None, *, announce: bool = True) -> list[str]:
    return _mk.slot_cache_args(args, cfg, exe, announce=announce)


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    return _mk.engine_args(cfg, exe, announce=announce)


def model_path(cfg: dict) -> Path | None:
    return _mk.model_path(cfg)


def encode_path(path) -> str:
    return _mk.encode_path(path)


def refuse(engine, req: dict) -> None:
    return _mk.refuse(engine, req)


def end_ids(tokenizer) -> set[int]:
    return _mk.end_ids(tokenizer)


def extra_prompt_tokens(paths, *, patch_count: int, info: dict | None = None) -> int:
    return _mk.extra_prompt_tokens(paths, patch_count=patch_count, info=info)
