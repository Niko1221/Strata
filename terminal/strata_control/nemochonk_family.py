"""Mistral 5 NemoChonk family metadata and run-config builder for Strata TUI/Control."""

from __future__ import annotations

import os
from pathlib import Path

from strata_control import nemochonk_fit

FAMILY = "nemochonk"
TAG = "nemochonk-"
ARCH = "nemochonk"
SHAPE = "nemochonk"
COMPONENT = "strata-nemochonk"
EXE = "strata-nemochonk.exe" if os.name == "nt" else "strata-nemochonk"
TITLE = "Mistral 5 NemoChonk-Nano-95B"
BY = "Mistral AI (native Zero-GGML Strata engine)"
REPO = "mistralai/NemoChonk-Nano-95B-A7B-Preview"
DEFAULT_CONTEXT = nemochonk_fit.DEFAULT_CONTEXT
MAX_CONTEXT = nemochonk_fit.MAX_CONTEXT


def is_nemochonk_path(path: str | Path) -> bool:
    """True when `path` is a NemoChonk safetensors directory or a NemoChonk GGUF file."""
    p = Path(path)
    name = p.name.lower()
    if p.is_file() and name.endswith(".gguf"):
        return "nemochonk" in name and not name.startswith(("mtp-", "mmproj-"))
    if p.is_dir():
        if (p / "params.json").is_file() and (p / "tekken.json").is_file():
            return "nemochonk" in name or "mistral" in name
    return "nemochonk" in name


def _gguf_has_embedded_mtp(path: Path) -> bool:
    from tools.gguf_reader import GGUFFile

    try:
        metadata = GGUFFile(path).metadata
    except (OSError, ValueError):
        return False
    nextn = metadata.get("nemochonk.nextn_predict_layers")
    blocks = metadata.get("nemochonk.block_count")
    return type(nextn) is int and nextn == 1 and type(blocks) is int and blocks > nextn


def _find_companion_gguf(model_path: Path, prefixes: tuple[str, ...]) -> str | None:
    parent = model_path.parent if model_path.is_file() else model_path
    if not parent.is_dir():
        return None
    for cand in sorted(parent.glob("*.gguf")):
        low = cand.name.lower()
        if any(low.startswith(p) for p in prefixes) and cand != model_path:
            if "mmproj" in prefixes:
                try:
                    from strata_control.gguf_preflight import inspect_metadata
                    pt = inspect_metadata(cand).get("projector_type")
                    if pt and pt != "pixtral":
                        continue
                except Exception:
                    pass
            return str(cand)
    return None


def build_run_config(
    model_path: str | Path,
    exe_path: str | Path,
    gpus: list[dict],
    ram_gb: float = 64.0,
    *,
    ctx: int = DEFAULT_CONTEXT,
    mtp: bool = True,
    promote: int = 3,
    lookup: int = 0,
    elastic: bool = False,
    expert_profile: str | None = None,
    mtp_gguf: str | Path | None = None,
    mmproj: str | Path | None = None,
) -> dict:
    p = Path(model_path)
    is_gguf = p.suffix.lower() == ".gguf"
    eff_mtp_gguf = str(mtp_gguf) if mtp_gguf else (_find_companion_gguf(p, ("mtp",)) if (is_gguf and mtp) else None)
    eff_mmproj = str(mmproj) if mmproj else _find_companion_gguf(p, ("mmproj",))
    plan = nemochonk_fit.plan_nemochonk(
        gpus, ram_gb, ctx=ctx, mtp=mtp, promote=promote, gguf=is_gguf,
        gguf_has_mtp=mtp and is_gguf and _gguf_has_embedded_mtp(p),
        lookup=lookup, elastic=elastic, expert_profile=expert_profile,
        mtp_gguf=eff_mtp_gguf, mmproj=eff_mmproj,
    )
    return {
        "arch": ARCH,
        "family": FAMILY,
        "title": TITLE,
        "exe": str(exe_path),
        "model": str(p),
        "args": ["--model", str(p), *plan["args"]],
        "ctx": plan["ctx"],
        "mtp": plan["mtp"],
        "mode": plan["mode"],
        "note": plan["note"],
    }
