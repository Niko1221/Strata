"""The one fit label of a model on this computer (owner, 2026-11-08): the model's files, WITHOUT the n-gram / PLE / Engram lookup table file (it stays on the SSD and
is not counted), against the graphics memory plus the RAM.  They fit: "fits".  They do not: "may run slower".

    size  = the download size minus the lookup table's file (`files_gb`): the owner's literal rule, the "Needs (RAM + VRAM)" column of the Terminal list
    room  = RAM + the card's memory (the largest card that counts; a chip that shares the RAM only its own carve-out)

No reserve is taken off either side.  Nothing here refuses anything; a model that "may run slower" can still be started, and a computer with no card or a Mac with
little memory gets the same two words.  The rule is terminal/crates/strata-fit (label.rs), the table sizes data/fit.json; this module asks bin/strata-fit.
"""

from __future__ import annotations

from strata_control import fit_rules

FITS: str = fit_rules.FIGURES["label"]["fits"]
SLOWER: str = fit_rules.FIGURES["label"]["slower"]


def files_gb(family: str | None, model: str | None, d: dict) -> float:
    """The model's files without the lookup table, in GB (one decimal): the size the label and the "Needs" column use."""
    return fit_rules.ask("label.files_gb", (float, int), family=family, model=model, d=d)


def card_room_gb(cards: list[dict] | None) -> float:
    """The graphics memory that counts for one model: the largest card, an integrated chip only for its own carve-out (its shared memory is the RAM)."""
    return fit_rules.ask("label.card_room_gb", (float, int), cards=cards)


def label(size_gb: float, ram_gb: float | None, vram_gb: float | None) -> str:
    """"fits" when the files are no bigger than the RAM and the card's memory together, else "may run slower"."""
    return fit_rules.ask("label.label", str, size_gb=size_gb, ram_gb=ram_gb, vram_gb=vram_gb)
