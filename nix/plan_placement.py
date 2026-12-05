"""nix/plan_placement.py: the run config the packaged Strata starts the engine with.

The placement of the model (how much of the experts goes to the card, how much to the RAM) is the
Terminal's own plan: terminal/setup.py and terminal/strata_control/inkling_fit.py decide it from the
card's memory, the machine's RAM and the model's build.  The engine's own guess is much slower on a
small card: it keeps a tiny expert arena in the card's memory and fetches the experts over PCIe for
every token (0.9 tok/s against 7.5 tok/s with the plan's caps on an RX 570).

    python plan_placement.py TERMINAL CONFIG_IN CONFIG_OUT STATE

The config in the store is read, the plan's caps are added to the engine's arguments, the state folder
is filled in and the result is written to the config out (the state folder: the store is read-only).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def model_path(config: dict) -> Path:
    """The model file the engine is given."""
    args = [str(arg) for arg in (config.get("args") or [])]
    if "--native" not in args:
        return Path()
    index = args.index("--native") + 1
    return Path(args[index]) if index < len(args) else Path()


def model_build(terminal: Path, path: Path) -> str:
    """The catalog build this file is run as: the Terminal's own reading of the file's header.

    The header says which build the file is (its tensors and its sizes), so the plan is right even when the
    file's name says nothing.  A file the Terminal does not know has no build: the engine then plans for
    itself.
    """
    if not path.is_file():
        return ""
    sys.path.insert(0, str(terminal))
    from strata_control import models
    from strata_control.profiles import ProfileError
    try:
        plan = models.plan_import(str(path))
    except (ProfileError, OSError, ValueError, KeyError):
        return ""
    selection = plan.get("candidate_selection") or {}
    if selection.get("family") != "inkling-2-mini":
        return ""
    return str(selection.get("model") or "")


def plan_flags(terminal: Path, path: Path, context: int) -> list[str]:
    """The engine's caps for this machine: --vram-experts-gb and --ram-experts-gb (the Terminal's plan).

    Empty when the machine or the model cannot be read: the engine then plans for itself.
    """
    build = model_build(terminal, path)
    if not build:
        return []
    sys.path.insert(0, str(terminal))
    import setup
    from strata_control import custom_models, inkling_fit
    cards = setup.amd_gpus()
    card = max(cards, key=lambda one: float(one.get("vram_gb") or 0.0)) if cards else {}
    vram_gib, ram_gib, unified, _igpu, _arch = setup.inkling_pc(card, setup.ram_gb())
    extra = setup.inkling_plan_extra(card)
    extra["backend"] = "hip"
    try:
        size = path.stat().st_size
    except OSError:
        size = 0
    with custom_models.temporary_build(inkling_fit, build, size) as key:
        placed = inkling_fit.place(key, vram_gib, ram_gib, unified, context, True, parallel=1, dspark=False,
                                   **extra)
    return setup.inkling_expert_flags(placed, ram_free_gib=extra.get("ram_free_gib"), backend="hip")


def with_plan(config: dict, flags: list[str], state: Path) -> dict:
    """The run config with the plan's caps and the state folder filled in."""
    planned = dict(config)
    args = [str(arg) for arg in (planned.get("args") or [])]
    if flags:
        args += flags
    planned["args"] = args
    for key in ("cwd", "log"):
        value = planned.get(key)
        if isinstance(value, str) and "__STATE__" in value:
            planned[key] = value.replace("__STATE__", str(state))
    return planned


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    terminal, config_in, config_out, state = (Path(value) for value in argv[:4])
    config = json.loads(config_in.read_text(encoding="utf-8"))
    flags = plan_flags(terminal, model_path(config), 32768)
    if not flags:
        print("strata: the placement could not be planned; the engine will plan for itself", file=sys.stderr)
    config_out.parent.mkdir(parents=True, exist_ok=True)
    config_out.write_text(json.dumps(with_plan(config, flags, state), indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
