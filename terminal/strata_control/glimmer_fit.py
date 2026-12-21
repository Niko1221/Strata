"""Whole-PC auto-placement & build recommendation for Meta Muse-Glimmer 1.5 30B (`strata-glimmer`).

Mirrors `engine/src/glimmer/glimmer_planner.hpp` arithmetic with zero user environment variables:
- Policy ordering: ISTA-DASLab (GSQ-RCO) -> Unsloth -> Meta official INT4-Q4_K.
- DFlash-2 auto-enabled when total usable VRAM >= 12 GiB (gated strictly to `GSQ-RCO-2.5` on 12 GB cards).
- Vision encoder defaults to CPU (0 VRAM) on discrete GPUs < 23.5 GiB and GPU on >= 23.5 GiB / UMA.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from strata_control import glimmer_family as fam

MIN_RAM_GIB = 16
ENGINE_FLAGS = {
    "model": "--model",
    "draft": "--draft",
    "mmproj": "--mmproj",
    "ctx": "--ctx",
    "parallel": "--parallel",
    "kv": "--kv",
    "kv_swa": "--kv-swa",
    "vision_mode": "--vision-mode",
    "gpus": "--gpus",
    "split_layer": "--split-layer",
    "host_selector": "--host-selector",
    "cpu_ffn": "--cpu-ffn",
    "suffix": "--suffix",
}


@dataclass(frozen=True)
class GlimmerPlan:
    build: str
    kv_global: str
    kv_swa: str
    use_dflash: bool
    use_suffix: bool
    host_selector: str
    vision_mode: str
    context: int
    parallel: int
    gpus: int
    note: str


def recommend(
    vram_gb: float,
    ram_gb: float = 32.0,
    *,
    is_uma: bool = False,
    sm_major: int = 12,
    gpus: int = 1,
) -> str:
    """Pick the default recommended quant build for a PC's VRAM/RAM (ISTA-DASLab -> Unsloth -> Meta)."""
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    if is_uma and total_vram >= 64.0:
        return "Q8_0"
    if total_vram >= 30.0:
        return "UD-Q6_K_XL"
    if total_vram >= 19.0:
        return "GSQ-RCO-3.25"
    if total_vram >= 15.0:
        return "GSQ-RCO-3.0"
    return "GSQ-RCO-2.5"


def plan(
    vram_gb: float,
    ram_gb: float = 32.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 12,
    gpus: int = 1,
    draft: bool | None = None,
    vision_mode: str | None = None,
    kv: str | None = None,
) -> GlimmerPlan:
    """Compute a deterministic launch plan matching `glimmer_planner.hpp` defaults."""
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    chosen_build = fam.resolve_build(build) if build else recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    if not chosen_build:
        chosen_build = fam.DEFAULT_BUILD

    # 12 GB planner gate: on ~12 GB cards, auto-draft ONLY on GSQ-RCO-2.5 (3.25 + draft spills 11 FFN layers to CPU).
    if draft is not None:
        use_dflash = bool(draft)
    elif is_uma:
        use_dflash = total_vram >= 16.0
    elif total_vram >= 15.0:
        use_dflash = True
    elif total_vram >= 11.5:
        use_dflash = (chosen_build == "GSQ-RCO-2.5")
    else:
        use_dflash = False

    if vision_mode in ("cpu", "gpu", "auto"):
        v_mode = vision_mode
    else:
        v_mode = "gpu" if (is_uma or float(vram_gb) >= fam.VISION_GPU_MIN_GIB) else "cpu"

    if kv and kv != "auto":
        kv_global = kv
    elif is_uma or total_vram >= 30.0:
        kv_global = "fp16" if parallel <= 4 and context <= 131_072 else ("nvfp4" if sm_major >= 10 else "q8_0")
    elif total_vram >= 22.0:
        kv_global = "fp16" if context <= 65_536 else "q8_0"
    elif total_vram >= 15.0:
        kv_global = "nvfp4" if sm_major >= 10 else "q4_1"
    else:
        kv_global = "nvfp4" if sm_major >= 10 else "q4_1"

    host_selector = "0" if (is_uma or float(vram_gb) > 16.5) else "1"
    use_suffix = True

    if total_vram < 11.5 and not is_uma:
        note = "hybrid CPU+GPU FFN + zero-VRAM suffix lookahead (vision on CPU)"
    elif total_vram < 15.0 and not is_uma:
        note = "12 GB tier: compact GSQ-RCO + host selector (vision on CPU)"
    elif total_vram < 23.5 and not is_uma:
        note = "16-20 GB tier: 100% GPU + DFlash-2 (vision on CPU)"
    elif is_uma:
        note = "unified memory pool: 100% GPU + DFlash-2 + lazy GPU vision"
    else:
        note = "24 GB+ tier: 100% GPU + DFlash-2 + lazy GPU vision"

    return GlimmerPlan(
        build=chosen_build,
        kv_global=kv_global,
        kv_swa="auto",
        use_dflash=use_dflash,
        use_suffix=use_suffix,
        host_selector=host_selector,
        vision_mode=v_mode,
        context=max(4096, min(int(context), fam.MAX_CONTEXT)),
        parallel=max(1, min(int(parallel), fam.PARALLEL_MAX)),
        gpus=max(1, min(int(gpus), 2)),
        note=note,
    )


def launch_plan(
    model_path: str | Path,
    vram_gb: float,
    ram_gb: float = 32.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 12,
    gpus: int = 1,
    draft_path: str | Path | None = None,
    mmproj_path: str | Path | None = None,
    draft: bool | None = None,
    vision_mode: str | None = None,
    kv: str | None = None,
    data_dir: str | Path | None = None,
) -> list[str]:
    """Build the clean CLI argv for `strata-glimmer --serve` (zero user env vars)."""
    p = plan(
        vram_gb,
        ram_gb,
        build=build,
        context=context,
        parallel=parallel,
        is_uma=is_uma,
        sm_major=sm_major,
        gpus=gpus,
        draft=draft,
        vision_mode=vision_mode,
        kv=kv,
    )
    args = [
        "--model", str(model_path),
        "--ctx", str(p.context),
        "--parallel", str(p.parallel),
        "--kv", kv if kv else "auto",
    ]
    if p.gpus > 1:
        args += ["--gpus", str(p.gpus)]
    resolved_draft = Path(draft_path) if draft_path else (fam.dflash_sidecar(model_path, data_dir) if p.use_dflash else None)
    if p.use_dflash and resolved_draft and resolved_draft.is_file():
        args += ["--draft", str(resolved_draft)]
    resolved_mm = Path(mmproj_path) if mmproj_path else fam.mmproj_sidecar(model_path, data_dir)
    if resolved_mm and resolved_mm.is_file():
        args += ["--mmproj", str(resolved_mm), "--vision-mode", vision_mode if vision_mode else "auto"]
    return args
