"""The settings epoch of a run config: which generation of Strata's own defaults its engine options were planned with.

An update never rewrites an installed model's run config: the options setup chose at install time stay as they were, so a default that changed since (a KV format, a chunk size, a
draft depth, a reserve) never reaches an install that was made before it.  Setup writes `"state_epoch"` into every config it writes; `CURRENT` goes up in the same commit as a
change of defaults that an older config should get.  A config with a lower number (or none) was planned by an older Strata:

  * `untouched`: its `args` are still exactly what setup wrote (`args_written`), so nothing in them is the person's: preparing the model again (the app: Prepare; the Terminal:
    setup, `strata launch`) re-plans them from the current defaults, reusing the files on disk, and keeps everything the person set (`user_args`, a reserve, a pinned engine);
  * otherwise some options were set by hand: they stay, and only the person decides (`strata models reset`).

Nothing here changes a config; it says which ones are old (strata_mcp's strata_models, setup's update) so the app and the Terminal can offer the refresh."""
from __future__ import annotations

KEY = "state_epoch"
CURRENT = 1


def stamp(cfg: dict) -> dict:
    cfg[KEY] = CURRENT
    return cfg


def epoch_of(cfg: dict) -> int:
    try:
        return int(cfg.get(KEY) or 0)
    except (TypeError, ValueError):
        return 0


def is_stale(cfg: dict) -> bool:
    return isinstance(cfg, dict) and bool(cfg) and epoch_of(cfg) < CURRENT


def untouched(cfg: dict) -> bool:
    """True when `args` is exactly what setup wrote: nothing in it was added or changed by hand.  A config that has no `args_written` (an older Strata) cannot say: not untouched."""
    written, args = cfg.get("args_written"), cfg.get("args")
    return isinstance(written, list) and isinstance(args, list) and [str(x) for x in written] == [str(x) for x in args]


def status(cfg: dict) -> dict:
    """{"stale", "refresh", "why"}: `refresh` is True when preparing the model again re-plans its options without touching anything the person set."""
    if not is_stale(cfg):
        return {"stale": False, "refresh": False, "why": None}
    clean = untouched(cfg)
    why = ("its engine options were planned by an older Strata; preparing the model again re-plans them from the current defaults (nothing is downloaded, what you set is kept)"
           if clean else
           "its engine options were planned by an older Strata and some were changed by hand, so they stay as they are; `strata models reset` puts the model back to the current defaults")
    return {"stale": True, "refresh": clean, "why": why}
