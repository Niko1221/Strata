"""0.2.34: the engine on an RX 6000 card (gfx103x) runs with the HIP runtime's graph segment scheduling off.

The released engine (0.1.83 rx6000) on an RX 6700 XT (gfx1031) with several requests at once (--batch 2) stopped now and then with
"Queue error: HSA_STATUS_ERROR_INVALID_PACKET_FORMAT: The AQL packet is malformed", right after a new batch-window graph was captured
or a slot gave its conversation back (KQP-TAKE soak, BOXIA: 3 of 10 starts, and 4 of 40 the night before).  With
DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 in the engine's environment: 0 of 20 starts, the same speed (aggregate 1K ~19-20, 8K ~6.75 tok/s)
and the same answers.  It is a runtime debug switch: the engine fix (a batch path for gfx103 that needs no graph segments) is a 0.2.35
item; until then the Control sets the switch on these cards.

The rule: a HIP start whose engine runs on a gfx103x card gets DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0, unless the name is already in the
environment (the person's shell or the run config's "env", any value) - that value wins.  The engine runs on gfx103x when its package was
built for gfx103x only (the rx6000 / rdna2 packages; the manifest's "archs"), or when a card the start uses (HIP_VISIBLE_DEVICES, else
every AMD card in HIP's order) is a gfx103x.  Nothing for CUDA, Metal, SYCL, RDNA3 / RDNA4 / Strix, or when nothing can be read.
"""
from __future__ import annotations

import sys

GRAPH_SEGMENT_ENV = "DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING"
GRAPH_SEGMENT_VALUE = "0"
GFX103_PREFIX = "gfx103"
NOTE = ("this RX 6000 card runs the engine with the HIP runtime's graph segment scheduling off (DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0; "
        "it avoids a rare 'AQL packet is malformed' stop with several requests at once); set DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING in the config's env to choose otherwise")


def _base(arch) -> str:
    return str(arch or "").strip().lower().split(":", 1)[0]


def _effective_slots(cfg: dict) -> int:
    """Resolve concurrent chat slot count from `cfg` (parallel key, `--parallel N`, or `--batch N`)."""
    best = 1
    raw_p = cfg.get("parallel")
    if isinstance(raw_p, int) and not isinstance(raw_p, bool) and raw_p > best:
        best = raw_p
    for list_key in ("args", "user_args"):
        seq = cfg.get(list_key)
        if not isinstance(seq, (list, tuple)):
            continue
        items = [str(x) for x in seq]
        for i, tok in enumerate(items):
            if tok in ("--parallel", "--batch") and i + 1 < len(items):
                try:
                    n = int(items[i + 1])
                    if n > best:
                        best = n
                except ValueError:
                    pass
    return best


def _visible(cards: dict | None, env: dict) -> list[str]:
    """The archs of the cards the engine sees: HIP_VISIBLE_DEVICES picks among cards {ordinal: arch}; without it, every card."""
    if not cards:
        return []
    picked = str(env.get("HIP_VISIBLE_DEVICES") or "").strip()
    if not picked:
        return [_base(a) for a in cards.values()]
    out = []
    for part in picked.split(","):
        part = part.strip()
        if part.isdigit() and int(part) in cards:
            out.append(_base(cards[int(part)]))
    return out


def wants_env(
    cfg: dict | None,
    env: dict,
    *,
    cards: dict | None = None,
    built: list | None = None,
    slots: int | None = None,
    platform: str | None = None,
) -> bool:
    """True when this start should get DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 (A11, #10357).

    Strictly gated to Linux AND multi-chat (`slots > 1`) on gfx103x cards so single-chat and
    Windows RX 6000 starts never suffer the 8-9% decode regression.
    """
    cfg = cfg or {}
    plat = (platform or sys.platform).lower()
    if not plat.startswith("linux"):
        return False
    n_slots = _effective_slots(cfg) if slots is None else int(slots)
    if n_slots <= 1:
        return False
    if str(cfg.get("backend") or "").strip().lower() != "hip" or GRAPH_SEGMENT_ENV in env:
        return False
    try:
        from serve import hip_card_repair
        if built is None:
            built = hip_card_repair.package_archs(cfg.get("exe"), cfg)
        archs = [_base(a) for a in (built or []) if str(a).strip()]
        if archs and all(a.startswith(GFX103_PREFIX) for a in archs):
            return True
        if cards is None:
            cards = hip_card_repair.card_archs()
        return any(a.startswith(GFX103_PREFIX) for a in _visible(cards, env))
    except Exception:                                    # noqa: BLE001 - nothing can be read: nothing changes
        return False


def with_gfx103_graph_env(
    cfg: dict | None,
    env: dict,
    *,
    cards: dict | None = None,
    built: list | None = None,
    slots: int | None = None,
    platform: str | None = None,
    announce: bool = True,
) -> dict:
    """env with DEBUG_HIP_GRAPH_SEGMENT_SCHEDULING=0 when wants_env says so (called after the config's own env went into env)."""
    if wants_env(cfg, env, cards=cards, built=built, slots=slots, platform=platform):
        env[GRAPH_SEGMENT_ENV] = GRAPH_SEGMENT_VALUE
        if announce:
            print(f"[strata] {NOTE}", flush=True)
    return env
