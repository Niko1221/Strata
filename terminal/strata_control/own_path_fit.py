"""Which conversation context fits a graphics card for Qwen3.6-35B-A3B and Ornith-1.5-35B-A3B (the strata-q36 engine path, GitHub #5715): the one rule
setup's context menu, the start line in serve/server.py and the app's estimate (via the catalog, tools/strata_mcp.py) use.  The app's copy of the formula
(app/host/src/lib/native-fit.ts `ownPathCacheGb` / `ownPathContextFits`) is pinned to this one by app/host/tests/own-path-fit.test.mjs.

    need(ctx) GiB = what the card holds before the context (the size's base, hybrid minimum and state) + ctx x bytes_per_token / 2^30
    fits          = need(ctx) <= the card's memory as setup and the catalog read it (nvidia-smi memory.total, in GiB)

The rule is terminal/crates/strata-fit (own_path.rs), its figures and where they come from data/fit.json ("own_path"); this module asks bin/strata-fit.
Nothing here changes a context: the result is a recommendation and a warning (recommend, never force).  A family or size without these figures (a
model of the update feed) gets None everywhere, and the callers keep what they did before.
"""

from __future__ import annotations

from strata_control import fit_rules

_FIGURES = fit_rules.FIGURES["own_path"]
FAMILY_NAME: str = _FIGURES["families"][0]["name"]               # setup.py OWN_PATH_FAMILIES['qwen36']['name'], the config's model_name prefix
FAMILY_NAME_ORNITH: str = _FIGURES["families"][1]["name"]        # setup.py OWN_PATH_FAMILIES['ornith']['name']
DEFAULT_CONTEXT: int = _FIGURES["default_context"]               # 128K (owner, 2026-11-01): the mark never goes above it
MENU: list[int] = _FIGURES["menu"]                               # setup's own-path context menu (setup.own_path_contexts(); a test keeps them equal)


def inputs(name: str | None, model: str | None) -> dict | None:
    """The formula's inputs for a family name ("qwen3.6-35b-a3b" or "ornith-1.5-35b-a3b") and size, as the catalog row carries
    them to the app; None: not known."""
    return fit_rules.ask("own_path.inputs", (dict, type(None)), name=name, model=model)


def from_model_name(model_name: str | None) -> dict | None:
    """The inputs from a config's model_name ("qwen3.6-35b-a3b-ud-q4_k_xl"), None for any other model."""
    return fit_rules.ask("own_path.from_model_name", (dict, type(None)), model_name=model_name)


def recommended(fit: dict | None, vram_gb: float | None, choices, default: int = DEFAULT_CONTEXT) -> int:
    """The context to mark "(recommended)": the largest choice that fits the card, at most `default` (128K); the smallest choice when none fits;
    `default` when it cannot be said."""
    return fit_rules.ask("own_path.recommended", int, fit=fit, vram_gb=vram_gb, choices=list(choices), default=default)


def warning(fit: dict | None, vram_gb: float | None, ctx: int, choices) -> str | None:
    """The sentence said before the start when `ctx` does not fit the card (owner's wording, 11-10/11-11), else None.  Nothing is said when no
    choice fits at all (the sentence needs a size that fits) or when it cannot be said."""
    return fit_rules.ask("own_path.warning", (str, type(None)), fit=fit, vram_gb=vram_gb, ctx=ctx, choices=list(choices))
