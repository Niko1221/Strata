"""0.2.34: an AMD run config that lost its card ("gpu") is repaired at the start, when the engine package itself says which card can run it.

0.2.33's main-route Qwen4 tier install (and 0.2.34's before the fix in setup.qwen4_card_keys) wrote the config without "gpu".  On a PC with
two AMD cards of different families (BOXIA: RX 7900 XT gfx1100 as GPU 0 + RX 6700 XT gfx1031) the start then ran on GPU 0 with the rx6000
package and stopped: "GPU 0 (RX 7900 XT, gfx1100) is not an architecture this Strata engine was compiled for".  The owner's rule: people never
fix things by hand.  The package's manifest lists the architectures it was built for ("archs"); that decides, nothing is guessed:

- the config names a card, roles, a HIP ordinal, or the environment names the devices: unchanged;
- one card, or the cards cannot be read in HIP's order: unchanged (the engine's own line, as before);
- GPU 0 is one the package was built for: unchanged;
- exactly ONE other card is: the start uses it, says so in one line, and the config keeps it ("gpu", "gpus_asked", "gpus_by": "start");
- none or several: the start stops with one line that says to pick the card in the app or with --gpu N.

The cards in HIP's order: Linux, the KFD topology (serve.server.hip_gpu_archs, the numbering setup writes for "gpu").  Windows: the display
adapters, only when every AMD adapter is a discrete card the tables know (an integrated Radeon can take HIP's ordinal 0, #325; then nothing
is changed).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PICKED_LINE = ("[strata] GPU 0 ({gpu0}) is not a card this engine package was built for ({built}); this start uses GPU {index} ({arch}), "
               "the one card here it was built for, and the model's settings keep it from now on.")
STOP_LINE = ("[strata] GPU 0 ({gpu0}) is not a card this engine package was built for ({built}), and {why}. "
             "Pick the card for this model in the app (Cards), or start it with --gpu N.")
GPUS_BY = "start"


def package_archs(exe, cfg: dict | None = None) -> list[str] | None:
    """The architectures the engine package of `exe` (a path or a component reference) was built for: its manifest's "archs".  None when it cannot be read."""
    try:
        from strata_control import engine_component as ec
        path = ec.expand(exe, cfg, full=False) if ec.is_reference(exe) else exe
        if not path:
            return None
        manifest = Path(str(path)).parent / ec.MANIFEST
        archs = json.loads(manifest.read_text(encoding="utf-8-sig")).get("archs")
        return [str(a) for a in archs] if isinstance(archs, list) and archs else None
    except Exception:                                    # noqa: BLE001 - cannot say: nothing changes
        return None


def card_archs(*, platform: str | None = None, kfd: dict | None = None, adapters: list | None = None) -> dict[int, str] | None:
    """{HIP ordinal: "gfx1100"} for the AMD cards of this PC, or None when the order cannot be told.  kfd / adapters / platform: tests."""
    plat = platform or sys.platform
    try:
        if plat.startswith("linux"):
            if kfd is not None:
                return dict(kfd) or None
            from serve import server
            return server.hip_gpu_archs()
        if plat.startswith("win"):
            from strata_control import engine_component as ec
            found = ec.windows_display_adapters() if adapters is None else adapters
            amd = [a for a in found if a.get("vendor") == "1002"]
            out = {}
            for i, a in enumerate(amd):
                arch = ec.WIN_AMD_DEVICE_ARCH.get(a.get("device"))
                if not arch or a.get("device") in ec.WIN_AMD_UMA_IDS or a.get("device") in ec.WIN_AMD_IGPU_IDS:
                    return None                          # an integrated Radeon or a card the tables do not know: HIP's order is not certain
                out[i] = arch
            return out or None
    except Exception:                                    # noqa: BLE001
        return None
    return None


def decide(cfg: dict, cards: dict[int, str] | None, built: list[str] | None, environ: dict | None = None):
    """("keep", None, None) | ("pick", index, line) | ("stop", None, line)."""
    env = os.environ if environ is None else environ
    if str(cfg.get("backend") or "").lower() != "hip" or "gpu" in cfg or cfg.get("gpu_roles") or str(cfg.get("hip_ordinal") or "").strip() \
            or env.get("HIP_VISIBLE_DEVICES") or env.get("ROCR_VISIBLE_DEVICES"):
        return "keep", None, None
    if not cards or len(cards) < 2 or not built or 0 not in cards:
        return "keep", None, None
    if cards[0] in built:
        return "keep", None, None
    gpu0, made = cards[0], ", ".join(built)
    match = [i for i in sorted(cards) if i != 0 and cards[i] in built]
    if len(match) == 1:
        return "pick", match[0], PICKED_LINE.format(gpu0=gpu0, built=made, index=match[0], arch=cards[match[0]])
    why = "no other card here is either" if not match else "several cards here are (" + ", ".join(f"GPU {i} {cards[i]}" for i in match) + ")"
    return "stop", None, STOP_LINE.format(gpu0=gpu0, built=made, why=why)


def write_card(cfg_path, index: int) -> None:
    """The config file keeps the card: "gpu", "gpus_asked", "gpus_by" (whole or not at all; the earlier file as <name>.bak)."""
    from strata_control import qwen4_move
    p = Path(cfg_path)
    data = json.loads(p.read_text(encoding="utf-8-sig"))
    data.update({"gpu": int(index), "gpus_asked": True, "gpus_by": GPUS_BY})
    qwen4_move.write_config(p, data)


def repair_at_start(cfg_path, cfg: dict, *, cards=None, built=None, environ=None, say=None) -> bool:
    """The start's step (serve/server.py main, before the config is read for the engine).  True when the config file was changed (the caller
    reads it again).  SystemExit with the line when the package runs on none or several of the other cards."""
    if str(cfg.get("backend") or "").lower() != "hip" or "gpu" in cfg:
        return False
    cards = card_archs() if cards is None else cards
    built = package_archs(cfg.get("exe"), cfg) if built is None else built
    what, index, line = decide(cfg, cards, built, environ)
    if what == "keep":
        return False
    if what == "stop":
        raise SystemExit(line)
    (say or (lambda s: print(s, flush=True)))(line)
    try:
        write_card(cfg_path, index)
    except (OSError, ValueError):
        cfg.update({"gpu": int(index), "gpus_asked": True, "gpus_by": GPUS_BY})     # this start still uses the card; the next one asks again
        return False
    return True
