"""The Xing4.0 engine as serve sees it: the main `strata` program, dispatched by its GGUF architecture.

The engine takes token ids and gives token ids; the chat template, tokenizer, thinking switch and tool-call
spelling live on this side (serve/xing4_dialect.py).  Its own flags are a short list (`--native`, `--context`,
`--chunk`), so a start must not receive the Flash-Next flags serve adds for Qwen models.
"""
from __future__ import annotations

from pathlib import Path

ARCH = "xing4_0"
READY_WINDOW_S = 1800.0          # a 27 GB GGUF is read and uploaded before READY


def is_xing4(cfg: dict | None) -> bool:
    """A run config for the Xing4 engine: its arch, or its native GGUF path."""
    if not isinstance(cfg, dict):
        return False
    if str(cfg.get("arch") or "").lower() == ARCH:
        return True
    args = cfg.get("args") or []
    if isinstance(args, list) and "--native" in args:
        i = args.index("--native")
        if i + 1 < len(args) and "xing4" in Path(str(args[i + 1])).name.lower():
            return True
    return False


def thinking_default(cfg: dict | None) -> str:
    """"on" or "off": Xing4's template turns thinking ON unless asked otherwise, so on is the default."""
    word = str((cfg or {}).get("thinking") or "on").strip().lower()
    return "on" if word in ("on", "true", "1", "yes", "high") else "off"


def engine_args(cfg: dict, exe: str | None = None, *, announce: bool = True) -> list[str]:
    """The config's own arguments plus the person's `user_args`; nothing from the Flash-Next path."""
    from strata_control import user_args
    args = list(cfg.get("args") or [])
    mine = user_args.capture(cfg)
    if mine:
        args = user_args.merge(args, mine)
    return args


def ready_window(cfg: dict | None) -> float | None:
    """The READY window when the config names none (`engine_ready_s` wins)."""
    return None if isinstance(cfg, dict) and cfg.get("engine_ready_s") is not None else READY_WINDOW_S


def model_path(cfg: dict) -> Path | None:
    args = cfg.get("args") or []
    for key in ("--native", "--model"):
        if key in args and args.index(key) + 1 < len(args):
            return Path(args[args.index(key) + 1])
    return None
