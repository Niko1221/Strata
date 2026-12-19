"""Which graphics cards a model should use: ONE place for the app, `strata launch` and setup.

The rule (owner decision):
1. First try the model on ONE card (the largest) plus system RAM, the normal hybrid mode.
2. Only when that does not fit, or would be too tight, offer to add the second card as a layer split.
3. Let the person choose: every option comes with plain numbers and a recommended one is pre-selected (recommend, never force).

The memory arithmetic is native-fit.ts `fitOn` (app/host/src/lib/native-fit.ts) with the same constants (a test keeps them equal):
the experts are held first in the graphics memory beyond about DENSE_GB (the dense weights, buffers and a 32K cache), then in RAM beyond
about SYSTEM_ROOM_GB left for the system; whatever is left would be read from the SSD (`spill_gb`). A split adds the memory of the extra
cards but every extra card holds its own dense layers and prompt buffers, so each one costs SPLIT_CARD_OVERHEAD_GB of that.

Cards that count: not integrated (an iGPU shares the system RAM and is ignored), at least MIN_CARD_GB of graphics memory, flagged usable by
the caller's own driver checks (NVIDIA RTX 20 or newer, a supported AMD card, ...). A card needs the split minimum to share a model.
The rules are terminal/crates/strata-fit (gpu.rs), the figures data/fit.json; this module asks bin/strata-fit.
"""

from __future__ import annotations

from typing import Any

from strata_control import fit_rules

_GPU = fit_rules.FIGURES["gpu"]
DENSE_GB: float = _GPU["dense_gb"]
SYSTEM_ROOM_GB: float = _GPU["system_room_gb"]
DENSE_EXTRA_GB: float = _GPU["dense_extra_gb"]
SPLIT_CARD_OVERHEAD_GB: float = _GPU["split_card_overhead_gb"]
MIN_CARD_GB: float = _GPU["min_card_gb"]
VENDOR_NAME: dict[str, str] = _GPU["vendor_name"]
SECOND_MODEL_SENTENCE: str = _GPU["second_model_sentence"]
STRIX_Q4_NOTE: str = _GPU["strix_q4_note"]
UNSLOTH_TOTAL_EXPERT_PAIRS: int = _GPU["unsloth"]["total_expert_pairs"]
UNSLOTH_QUANTS: dict[str, dict[str, Any]] = _GPU["unsloth"]["quants"]


def pick_vendor(cards: list[dict], backend: str | None = None) -> str | None:
    """The make of card the engine drives: the installed (or detected) engine's, else the only make among the cards that count; with more
    than one make, NVIDIA (the engine setup picks first), else the make of the card with the most memory. None: no card names a make."""
    return fit_rules.ask("gpu.pick_vendor", (str, type(None)), cards=cards, backend=backend)


def for_vendor(cards: list[dict], vendor: str | None) -> tuple[list[dict], list[dict]]:
    """(the cards the engine of that make can drive, the cards of other makes). A card that names no make goes with the engine's."""
    mine, others = fit_rules.ask("gpu.for_vendor", list, cards=cards, vendor=vendor)
    return mine, others


def strix_q4_stall_note(model, cards) -> str | None:
    """The plain warning for UD-Q4_K_XL on a Strix Halo, else None. Warn only."""
    return fit_rules.ask("gpu.strix_q4_stall_note", (str, type(None)), model=model, cards=cards)


def other_vendor_note(cards: list[dict], vendor: str | None) -> str | None:
    """One plain line when the other make's best card is bigger than the best card the engine can use, else None:
    "This computer also has an AMD R9700 (32 GB). The AMD build of Strata can use it - it fits bigger models." """
    return fit_rules.ask("gpu.other_vendor_note", (str, type(None)), cards=cards, vendor=vendor)


def memory_needed(variant: dict) -> float:
    """RAM + VRAM the model asks for (native-fit.ts memoryNeeded)."""
    return fit_rules.ask("gpu.memory_needed", (float, int), variant=variant)


def fit(memory_gb: float, ram_gb: float | None, vram_gb: float) -> dict[str, Any]:
    """native-fit.ts `fitOn` for a given memory need: where the weights go. Keys: vram_use_gb, ram_use_gb, spill_gb, spare_ram_gb, known."""
    return fit_rules.ask("gpu.fit", dict, memory_gb=memory_gb, ram_gb=ram_gb, vram_gb=vram_gb)


def shares_memory(card: dict) -> bool:
    """An integrated chip or a unified-memory chip (Apple, Strix Halo): its memory is the system RAM."""
    return fit_rules.ask("gpu.shares_memory", bool, card=card)


def usable_cards(cards: list[dict]) -> tuple[list[dict], list[dict]]:
    """(cards that count, cards ignored with a plain reason in 'why_ignored'). Largest memory first, then the card number.

    A chip that shares the system memory is ignored when the computer has a card with memory of its own (it adds nothing to it); when it is
    the only device (a Mac, a Strix Halo PC) it is the one that counts. A card under MIN_CARD_GB cannot hold the dense weights."""
    keep, ignored = fit_rules.ask("gpu.usable_cards", list, cards=cards)
    return keep, ignored


def own_memory_gb(card: dict) -> float:
    """The graphics memory a card adds BESIDE the RAM: a discrete card's VRAM; a chip that shares the system memory only its BIOS carve-out
    (`dedicated_gb`), since its shared pool is the RAM itself."""
    return fit_rules.ask("gpu.own_memory_gb", (float, int), card=card)


def options(memory_gb: float, ram_gb: float | None, cards: list[dict], vendor: str | None = None) -> dict[str, Any]:
    """The choices for this model on this computer: {"options": [...], "recommended": key, "ignored": [...], "cards": n counted}.

    Options (best known first): the largest card alone; with two or more cards that can share a model, the two largest as a layer split
    (and all of them when there are more than two); then every other card alone. Exactly one option is recommended:
    the single largest card when the model fits it (with RAM); otherwise the split if it fits better (a smaller verdict or less SSD use);
    otherwise the single largest card again (nothing better to offer)."""
    return fit_rules.ask("gpu.options", dict, memory_gb=memory_gb, ram_gb=ram_gb, cards=cards, vendor=vendor)


def recommended_cards(memory_gb: float, ram_gb: float | None, cards: list[dict], vendor: str | None = None) -> list[int]:
    """The card numbers of the recommended option (empty: no usable card)."""
    return fit_rules.ask("gpu.recommended_cards", list, memory_gb=memory_gb, ram_gb=ram_gb, cards=cards, vendor=vendor)


def ssd_streaming_plan(memory_gb: float, ram_gb: float | None, vram_gb: float | None = 0.0) -> dict[str, Any]:
    """GPU + SSD Only and CPU + SSD Only placement and flags, never blocking or overcommitting RAM: `in_memory`, `gpu_ssd_only` (a bounded
    pinned DMA ring in RAM), `gpu_ram_ssd` (GPU + a bounded RAM budget + NVMe) or `cpu_ssd_only` (a bounded RAM LRU cache)."""
    return fit_rules.ask("gpu.ssd_streaming_plan", dict, memory_gb=memory_gb, ram_gb=ram_gb, vram_gb=vram_gb)


def unsloth_kv_default(vram_gb: float, ctx: int, uma: bool = False, explicit_kv: str | None = None) -> str:
    """#6354: the KV cache precision of an Unsloth quant by default (int8 on cards up to 16.5 GB, up to 24.5 GB from 64K, on unified memory
    and past 8K); an explicit --kv is always respected."""
    return fit_rules.ask("gpu.unsloth_kv_default", str, vram_gb=vram_gb, ctx=ctx, uma=uma, explicit_kv=explicit_kv)


def unsloth_kv_resident_default(vram_gb: float, ram_gb: float, ctx: int, kv: str = "int8", uma: bool = False,
                                explicit_kv_resident: int | None = None) -> int | None:
    """#6354: the elastic --kv-resident window of an Unsloth quant on a discrete card (older KV pages stream to pinned RAM); none on
    unified memory or with less than 16 GB of RAM."""
    return fit_rules.ask("gpu.unsloth_kv_resident_default", (int, type(None)), vram_gb=vram_gb, ram_gb=ram_gb, ctx=ctx, kv=kv, uma=uma,
                   explicit_kv_resident=explicit_kv_resident)


def adaptive_cache_defaults(live_slots: int, total_pairs: int = UNSLOTH_TOTAL_EXPERT_PAIRS,
                            adapt_every: int | None = None, adapt_swaps: int | None = None,
                            adapt_decay: float | None = None) -> dict[str, Any]:
    """Issue #4870: the adaptive expert cache's defaults by coverage (the engine's generate.cpp); explicit values are never overwritten."""
    return fit_rules.ask("gpu.adaptive_cache_defaults", dict, live_slots=live_slots, total_pairs=total_pairs, adapt_every=adapt_every,
                   adapt_swaps=adapt_swaps, adapt_decay=adapt_decay)


def unsloth_tier_plan(model: str, vram_gb: float, ram_gb: float, ctx: int = 32768, backend: str = "cuda",
                      uma: bool = False, gpu_name: str = "", arch: str = "",
                      kv_override: str | None = None, kv_resident_override: int | None = None) -> dict[str, Any]:
    """The Qwen3.8 / Unsloth plan on every tier: discrete cards of 4 to 32 GB (CUDA, HIP, SYCL), DGX Spark, a Mac (Metal) and a Strix Halo;
    never refused (0-slot / dense-streaming on 4 and 6 GB cards). ValueError for a quant it does not know."""
    return fit_rules.ask("gpu.unsloth_tier_plan", dict, model=model, vram_gb=vram_gb, ram_gb=ram_gb, ctx=ctx, backend=backend, uma=uma,
                   gpu_name=gpu_name, arch=arch, kv_override=kv_override, kv_resident_override=kv_resident_override)
