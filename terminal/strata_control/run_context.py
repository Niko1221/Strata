"""The context a run config was written with, read one way everywhere (#7981).

Each engine spells its context flag its own way, and the writers are right about it:

- ``--max-context``: the Flash-Next engine, Qwen3.6, Inkling-2-Mini, Hy4-Flash's .strata builds, and Qwen4-35B-A3B's
  GGUF builds and Mac tiers (they run on ``strata``: qwen4_family.gguf_engine_args, metal_engine_args);
- ``--max-ctx``: Qwen4-35B-A3B's .strata tiers on CUDA, HIP and SYCL (the standalone strata-q4-lite:
  qwen4_family.STRATA_BUILD_FLAGS["ctx"]);
- ``--ctx``: Ling-3.2-Air (setup.py, strata_cli/launch/adopt.py);
- ``--context``: Hy4-Flash's GGUF engine (hy4_flash.py).

The readers each kept their own list, and the lists drifted: models.py looked for ``--ctx`` in every Qwen4 config, so
the app read its context as 0 and every Load of an installed Qwen4 model ran the installer again. Every reader asks
here now: the spelling the architecture is known for first, then every other one, so a config whose engine spells
it another way still reads back, and a reader never has to learn a new engine's spelling again.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

CONTEXT_FLAGS = ("--max-context", "--max-ctx", "--ctx", "--context")
"""Every spelling a run config's context flag has (the order is the one tried when the architecture names none)."""

ARCH_CONTEXT_FLAG = {"hy4-flash": "--context", "ling32": "--ctx"}
"""The architectures whose engine is known for a spelling other than ``--max-context``: tried first for them.
(Qwen4-35B-A3B has two, one per program, so it names none here: both are in CONTEXT_FLAGS.)"""

MAX_CONTEXT_TOKENS = 16_777_216
"""The largest value read as a context; anything bigger, empty, signed or not a whole number is no context."""


def _flags_for(arch: Any) -> tuple[str, ...]:
    first = ARCH_CONTEXT_FLAG.get(arch) if isinstance(arch, str) else None
    return (first, *(f for f in CONTEXT_FLAGS if f != first)) if first else CONTEXT_FLAGS


def _value(args: Sequence[Any], flag: str) -> str | None:
    words = [str(x) for x in args]
    if flag not in words:
        return None
    i = words.index(flag)
    return words[i + 1] if i + 1 < len(words) else None


def context_flag(cfg: Mapping[str, Any]) -> str | None:
    """The flag the run config gives its context with (one of CONTEXT_FLAGS), or None when it gives none."""
    args = cfg.get("args") if isinstance(cfg, Mapping) else None
    if not isinstance(args, (list, tuple)):
        return None
    words = [str(x) for x in args]
    return next((f for f in _flags_for(cfg.get("arch")) if f in words), None)


def context_tokens(cfg: Mapping[str, Any]) -> int | None:
    """The context, in tokens, the run config was written with: the value after its context flag, or None.

    A flag with no usable value (missing, not a plain decimal number, 0, or above MAX_CONTEXT_TOKENS) reads as no
    context rather than falling through to another spelling: the config said where its context is."""
    flag = context_flag(cfg)
    if flag is None:
        return None
    raw = _value(cfg["args"], flag)
    if raw is None or not (1 <= len(raw) <= 8 and raw.isascii() and raw.isdecimal()):
        return None
    value = int(raw)
    return value if 1 <= value <= MAX_CONTEXT_TOKENS else None
