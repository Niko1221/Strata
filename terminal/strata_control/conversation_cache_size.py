"""The conversation cache budget on a PC with a lot of RAM (#7044).

The engine sizes the RAM that holds parked conversations itself when no `--conversation-cache-mib` is given: 40 % of the RAM that is
free once the model is loaded, at most 8192 MiB (engine/include/strata/core/conversation_memory.hpp, #3493).  One conversation above
about 490,000 tokens (about 16.7 KB a token on Qwen) never fits in 8 GiB, whatever the RAM, so an agent session that long reads its whole
prompt again on every turn.

This module lifts that cap on a PC that has the RAM, without an engine change: the same rule with the cap replaced by a share of the PC's
RAM, passed as the engine's own `--conversation-cache-mib` at the start (serve/server.py engine_args).  It only ever RAISES the budget:
whatever it cannot show to be above the engine's 8 GiB, it leaves to the engine (no flag), so a PC of 32 GiB or less, a model that fills the RAM,
an unreadable RAM figure and every explicit setting of the person behave as before.

  budget = min( 40 % of (free RAM now - the model's size - slack - the RAM floor),  25 % of the RAM of the PC,  128 GiB )

The free RAM is read before the model is loaded, so the model's file size (the most it can take) is taken off it; the engine's own gate
(`--conversation-cache-min-free-mib`, 2560 MiB) still refuses a park that would leave less than the floor free, whatever the budget.  Inside a
container the limit of its memory counts as the RAM (strata_control/cgroup_memory.py).

The model's size is the files the start names on `--native` and `--ple-gguf`, each distinct path once.  A start that names a table pays for it
the same way the trunk is paid for, and not always visibly: the engine's residency policy may lock the whole n-gram table in RAM
(`--ple-io ram`: mlock, never returned), and RAM under the lock is not free however the start reads it.  A budget that counted a locked table
as free RAM over-commits the PC — momo's 2026-12-16 run sized 11520 MiB over a 20.3 GiB locked Q8_0 table and the kernel OOM-killed the engine.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ENGINE_AUTO_CAP_MIB = 8192        # the engine's own cap: nothing at or below it is worth a flag
SHARE_OF_FREE = 0.40              # the engine's share of the RAM left above its floor
SHARE_OF_TOTAL = 0.25             # never more than this share of the PC's RAM
CEILING_MIB = 131072              # 128 GiB
MODEL_SLACK_MIB = 4096            # K/V, scratch and the OS' share, beside the model file, when the engine's RAM use is estimated
DEFAULT_FLOOR_MIB = 2560          # the engine's --conversation-cache-min-free-mib default
STEP_MIB = 256


def windows_pinned_slack_mib(env=None, *, platform: str | None = None) -> float:
    """Extra RAM headroom on Windows for WDDM NonPagedPool and cudaHostRegister pinned arenas."""
    plat = sys.platform if platform is None else platform
    if plat != "win32":
        return 0.0
    environ = os.environ if env is None else env
    raw = str(environ.get("STRATA_ARENA_PIN_GIB", "") or "").strip()
    if raw.lower() == "none":
        return 0.0
    try:
        pin_gib = float(raw) if raw else 8.0
    except ValueError:
        pin_gib = 8.0
    if pin_gib <= 0.0:
        pin_gib = 8.0
    return min(pin_gib, 16.0) * 512.0 + 1024.0


def budget_mib(total_mib: float, free_mib: float, model_mib: float, floor_mib: float = DEFAULT_FLOOR_MIB, *,
               min_mib: int = ENGINE_AUTO_CAP_MIB, extra_slack_mib: float = 0.0) -> int | None:
    """The budget in MiB when it is above `min_mib` (default: what the engine picks on its own), else None."""
    if total_mib <= 0 or free_mib <= 0:
        return None
    left = free_mib - max(0.0, model_mib) - MODEL_SLACK_MIB - max(0.0, extra_slack_mib) - max(0.0, floor_mib)
    if left <= 0:
        return None
    mib = int(min(left * SHARE_OF_FREE, total_mib * SHARE_OF_TOTAL, CEILING_MIB))
    mib -= mib % STEP_MIB
    return mib if mib > min_mib else None


def _value(args: list, name: str) -> str | None:
    for i in range(len(args) - 2, -1, -1):
        if args[i] == name:
            return str(args[i + 1])
    return None


def model_mib(args: list, *, cwd: str | os.PathLike | None = None) -> float:
    """The size of the model's files in MiB: the most RAM they can take: the trunk `--native` names and, when the start names one, the
    `--ple-gguf` n-gram table the engine's residency policy may lock whole in RAM (mlock: never returned, so it is not free RAM).  Each
    distinct path counts once (one trunk view named on two flags is one file); a file that cannot be read adds 0.  When `cwd` is given,
    relative paths are resolved against it."""
    total = 0.0
    seen: set[str] = set()
    base = Path(cwd) if cwd else None
    for flag in ("--native", "--ple-gguf"):
        raw = _value(list(args), flag)
        if not raw:
            continue
        p = Path(raw)
        if not p.is_absolute() and base is not None:
            p = base / p
        try:
            key = os.path.normcase(str(p.resolve()))
        except OSError:
            key = str(p)
        if key in seen:
            continue
        seen.add(key)
        try:
            total += p.stat().st_size / (1 << 20)
        except OSError:
            pass
    return total


def wanted(args: list) -> bool:
    """False when the person set the cache themselves or turned conversation parking off (`--conversation-cache-mib`, `--prompt-cache 0`,
    `--conversation-cache-slots 0`): such a start is not touched."""
    if "--conversation-cache-mib" in args:
        return False
    for flag in ("--prompt-cache", "--conversation-cache-slots"):
        value = _value(args, flag)
        if value is not None and value.strip() in ("0", ""):
            return False
    return True


def host_ram_mib() -> tuple[float, float]:
    """(total, available) MiB of this PC's RAM, in a container its memory limit; (0, 0) when unknown."""
    try:
        from strata_control import split_engine
        total_gib, available_gib = split_engine.ram_gib()
        return total_gib * 1024.0, available_gib * 1024.0
    except Exception:  # noqa: BLE001 - an unreadable figure leaves the engine's own sizing
        return 0.0, 0.0


def args_with_budget(args: list, *, ram: tuple[float, float] | None = None, say=None,
                     cwd: str | os.PathLike | None = None, min_mib: int = ENGINE_AUTO_CAP_MIB) -> list:
    """`args` with `--conversation-cache-mib N` added when N is above `min_mib` (default: the engine's 8 GiB) and the start did not set it;
    else `args` as they are. `ram` is (total, available) MiB (tests; default: this PC). `say` gets the one line that tells the person what was set.
    When `cwd` is given, relative model paths are resolved against it."""
    if os.environ.get("STRATA_NO_AUTO_CONVERSATION_CACHE") == "1" or not wanted(list(args)):
        return args
    total, free = ram if ram is not None else host_ram_mib()
    floor = _value(list(args), "--conversation-cache-min-free-mib")
    try:
        floor_mib = float(floor) if floor is not None else DEFAULT_FLOOR_MIB
    except ValueError:
        floor_mib = DEFAULT_FLOOR_MIB
    mib = budget_mib(total, free, model_mib(args, cwd=cwd), floor_mib, min_mib=min_mib,
                     extra_slack_mib=windows_pinned_slack_mib())
    if mib is None:
        return args
    if say:
        if min_mib > 0:
            say(f"conversation cache: {mib} MiB of this PC's {total / 1024:.0f} GiB of RAM (the engine alone stops at {ENGINE_AUTO_CAP_MIB} MiB); "
                "the engine still keeps its RAM floor free. `--conversation-cache-mib N` in the run config's args sets it, 0 turns it off")
        else:
            say(f"conversation cache: {mib} MiB of this PC's {total / 1024:.0f} GiB of RAM (keeping {floor_mib:.0f} MiB RAM floor free). "
                "`--conversation-cache-mib N` in the run config's args sets it, 0 turns it off")
    return [*args, "--conversation-cache-mib", str(mib)]
