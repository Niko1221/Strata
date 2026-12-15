"""0.2.32: a Qwen4-35B-A3B .strata tier whose draft layer (MTP) is missing is repaired at its next Load / start (the main `strata` engine, a Mac, strata-q4-lite).

A fresh 0.2.30 / 0.2.31 install on the main route never got Qwen4-35B-A3B-MTP.strata (setup's main_here check ran after the downloads; 75ec4d5ac7),
so its run config has no `qwen4_mtp` key and the engine runs without drafting.  The owner's rule (2026-12-15, "Auto-repair on Load"): Drafting Auto
still never downloads, EXCEPT to repair a missing MTP file on the main route where Auto means the MTP on this card.  The repair itself is setup's
(install_qwen4_main: qwen4_main_repairs_drafter fetches the pinned file, checks its size and SHA-256, converts it and writes the run config's
`qwen4_mtp` / `qwen4_mtp_mode` / `qwen4_mtp_spec` keys); this module only answers "does this saved run config need it" for the app's Load
(strata drafting plan: mtp_needed / mtp_repair) and the Terminal's start (runner.fetch_missing_drafter).  Only the standard library and Strata's own modules.
"""
from __future__ import annotations

from pathlib import Path

from strata_control import qwen4_family as F

#: The line the app's Load and the Terminal's start show while the repair runs (setup prints its own QWEN4_MTP_REPAIR_LINE as well).
LOAD_LINE = "The draft layer (MTP) is missing; downloading it once ({gb:.2f} GB) so replies use it again."
#: The line when the repair could not be had: the model starts without drafting (it is tried again at the next Load).
FAILED_LINE = "The draft layer (MTP) could not be downloaded now, so the model starts without it. It is tried again at the next Load."


def mtp_gb() -> float:
    """The download of the draft layer file in GB (the pinned size of Qwen4-35B-A3B-MTP.strata)."""
    return F.FILES[F.MTP_FILE][0] / 1e9


def drafting_auto(cfg: dict) -> bool:
    """Is the saved Drafting choice Auto (as the app's qwen4MtpChoice reads it)?  Off = the app's switch `"mtp": false`; On = `"mtp": true` or the mode word "on";
    DFlash2 = drafting "dflash2".  Setup writes "drafting": "off" into every Qwen4 main config (that word is DFlash2's, not the draft layer's), so it is not Off here."""
    if cfg.get("mtp") is False or cfg.get("mtp") is True:
        return False
    if str(cfg.get(F.MTP_MODE_KEY) or "").strip().lower() == "on":
        return False
    return str(cfg.get("drafting") or "").strip().lower() != "dflash2"


def route_of(cfg: dict) -> str | None:
    """The route of a saved Qwen4 .strata tier config: "main" (converted for the main `strata` engine: CUDA / HIP / SYCL), "metal" (a Mac), "q4lite" (strata-q4-lite, AMD),
    None for anything else (a GGUF build, another model)."""
    if F.is_main_converted_config(cfg):
        return "main"
    if F.build_of_config(cfg) not in F.BUILDS:
        return None
    if str(cfg.get("backend") or "").strip().lower() == "metal":
        return "metal"
    return "q4lite" if F.program_of(cfg.get("exe")) == F.STRATA_PROGRAM else None


def layer_present(cfg: dict) -> bool:
    """Does the run config name a draft layer that is whole on the disk (qwen4_family.mtp_files_missing: the main route's converted folder, a Mac's folder and GGUF, q4-lite's sidecar file)?"""
    path = cfg.get(F.MTP_CONFIG_KEY)
    if not path:
        return False
    route = route_of(cfg)
    return F.mtp_files_missing(path, metal=route == "metal", main=route == "main") is None


def own_files(cfg: dict) -> bool:
    """A model kept in the person's own folder (Use my files): nothing is downloaded for it."""
    return bool(cfg.get("own_gguf_dir")) or bool(cfg.get("own_gguf_files"))


def needed(cfg: dict | None, *, vram_gib: float | None, unified: bool = False, card_name: str | None = None) -> bool:
    """True only when ALL hold: a Qwen4 .strata tier (route_of: the main `strata` engine on CUDA / HIP / SYCL, a Mac's Metal path, or strata-q4-lite on AMD; never a GGUF build),
    Drafting Auto, Auto means the MTP on this card (qwen4_fit.mtp_auto_on with the card's memory; a Mac is a unified pool), the draft layer not whole on the disk, and not the
    person's own files.  `vram_gib`: the ONE card's memory (None: several cards or unknown, and then no repair is asked on a discrete card).  Never raises."""
    try:
        route = route_of(cfg) if isinstance(cfg, dict) else None
        if route is None:
            return False
        if own_files(cfg) or not drafting_auto(cfg) or layer_present(cfg):
            return False
        from strata_control import qwen4_fit
        build = F.build_of_config(cfg)
        backend = str(cfg.get("backend") or ("metal" if route == "metal" else "cuda")).strip().lower()
        unified = unified or route == "metal"
        if not unified and not vram_gib:
            return False
        return bool(qwen4_fit.mtp_auto_on(None if unified else float(vram_gib), unified, build, card_name, backend))
    except Exception:                                          # noqa: BLE001 - a question asked before a start is never a reason to stop it
        return False
