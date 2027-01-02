"""Muse-Glimmer 1.5 ATEM dialect adapter (`serve/glimmer_dialect.py`).

Re-exports the complete streaming ATEM parser, message preparation (`tool_call.function.arguments`
JSON-string -> dict conversion, `tool_call_id` -> `name` resolution), reasoning-effort mapping
(`low` -> 8, `medium` -> 32, `high` -> 256, `xhigh` -> 512), and canonical XML tool-call
translation from `serve/muse_dialect.py` under the `glimmer_dialect` name.
"""

from __future__ import annotations

from serve.muse_dialect import *  # noqa: F401, F403
from serve import muse_dialect as _md
from strata_control import glimmer_family as fam

REASONING_LEVELS = fam.REASONING_LEVELS
DEFAULT_REASONING = fam.DEFAULT_REASONING
REASONING_STRENGTH = fam.REASONING_STRENGTH


def effort_of(value: str | None) -> str:
    """Normalize caller reasoning_effort to one of `low|medium|high|xhigh` (default `xhigh`)."""
    return fam.reasoning_level(value)


GlimmerDialect = _md.MuseDialect if hasattr(_md, "MuseDialect") else None
