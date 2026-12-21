"""Will the default start fit the card? If it is short, move work off the GPU until it does: slower, never a smaller context, never fewer requests.

Owner rule (2026-11-02): a person's context length and their number of requests at once are never changed by a fit; people set their compaction around
the context, and a start that spills to the SSD is slow where a smaller context breaks their setup.  A start that is short of VRAM still starts, by moving
work off the card in the order of least speed cost: a smaller --kv-resident window (more of the KV streams from RAM), a smaller prompt chunk (--prefill), a
smaller reserve (--vram-reserve-mib, within the engine's floor), and what only the engine can do (it sizes around what it cannot spill).  Which knobs a backend
takes is measured per backend.  One plain note says it: short of GPU memory, more is read from RAM and the SSD, expect it to be slower.  sycl/setup_intel.py
(setup), strata_cli/launch (strata launch) and serve/server.py (every engine start, fit_start) use it.

The rule and its arithmetic are terminal/crates/strata-fit (vram.rs), the measured figures data/fit.json ("vram"); this module asks bin/strata-fit.
It is an estimate made before the engine loads its weights; the engine still says what is short if it is off.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from strata_control import fit_rules

#: the keys of a run config that fit_start reads
START_KEYS = ("parallel", "layer_split", "user_args", "model_name")


@dataclass
class Fit:
    ctx: int                            # always the context asked for: a fit never changes it
    reserve_mib: int
    prefill: str | None = None          # a new chunk size to write, or None to leave --prefill as it was
    changed: bool = False
    fits: bool = True
    slack_mib: float = 0.0
    line: str = ""                      # one plain sentence for the user, "" when nothing changed
    changes: list = field(default_factory=list)
    kv_resident: int | None = None      # a new --kv-resident window, or None to leave it as it was
    slots: int = 0                      # the request slots of this start: always the number asked for


def plan(model: str, vram_gb: float, ctx: int, kv: str = "int8", reserve_mib: int = 300, prefill="auto", vendor: str = "intel",
         title: str = "", reserve_fixed: bool = False, prefill_fixed: bool = False, slots: int = 0, kv_resident: int = 0,
         drafter: str = "mtp", kv_fixed: bool = False) -> Fit:
    """The start that runs on this card, as close to the one asked for as possible; the SAME values back when that one already fits.

    The context and the number of request slots are never touched.  The backend's knobs are turned one after the other, each to the end of its steps
    before the next one, until the estimate fits; a value the person chose (`*_fixed`) is not touched.  When nothing more can be moved the start is
    returned as far as it went with fits=False: the engine still starts as far as it can, and says what is short."""
    return Fit(**fit_rules.ask("vram.plan", dict, model=model, vram_gb=vram_gb, ctx=ctx, kv=kv, reserve_mib=reserve_mib, prefill=prefill,
                               vendor=vendor, title=title, reserve_fixed=reserve_fixed, prefill_fixed=prefill_fixed, slots=slots,
                               kv_resident=kv_resident, drafter=drafter, kv_fixed=kv_fixed))


def fit_start(cfg: dict, args: list, vram_mib: float | None, backend: str | None) -> tuple[list, int | None, str]:
    """The engine arguments of one start, moved off the GPU where the card is short: (args, parallel, note).  Never the context (--max-context) and never
    the number of requests at once: `parallel` comes back None.  A value the person set (``user_args``) is kept.  Nothing changes without a single card's
    memory (several cards, a shared-memory chip: None), on a layer split, or on Metal."""
    answer = fit_rules.ask("vram.fit_start", dict, cfg={key: cfg.get(key) for key in START_KEYS},
                           args=[os.fspath(a) if isinstance(a, os.PathLike) else a for a in args], vram_mib=vram_mib, backend=backend)
    return (args if answer["args"] is None else answer["args"]), None, answer["note"]


def room_mib(card_mib: float, base_mib: float, ctx: int, kv: str, reserve_mib: int, prefill) -> float:
    """The MiB a card of `card_mib` leaves before the expert cache, priced as an unmeasured start whose base is `base_mib`
    (drafting.expected_slots)."""
    return fit_rules.ask("vram.room_mib", (float, int), card_mib=card_mib, base_mib=base_mib, ctx=ctx, kv=kv, reserve_mib=reserve_mib, prefill=prefill)


def engine_stop_reason(lines) -> str | None:
    """The engine's own last line saying a card was out of memory, without its "strata generate: " prefix; None when the start stopped for another reason.
    `lines` are the log lines of ONE start (the launcher passes only what this attempt wrote).  One rule, so the launcher's final line and the server's
    retry agree."""
    return fit_rules.ask("vram.engine_stop_reason", (str, type(None)), lines=[str(x) for x in lines or []])
