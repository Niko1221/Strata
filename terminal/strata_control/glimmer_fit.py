"""Whole-PC auto-placement & build recommendation for Meta Muse-Glimmer 1.5 30B (`strata-glimmer`).

Mirrors `engine/src/glimmer/glimmer_planner.hpp` arithmetic with zero user environment variables:
- Policy ordering: ISTA-DASLab (GSQ-RCO) -> Unsloth -> Meta official INT4-Q4_K.
- DFlash-2 auto-enabled when total usable VRAM >= 12 GiB (gated strictly to `GSQ-RCO-IQ2_XS` on 12 GB cards).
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
        return "GSQ-RCO-IQ3_S"
    if total_vram >= 15.0:
        return "GSQ-RCO-IQ3_XXS"
    return "GSQ-RCO-IQ2_XS"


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
    model_bytes: int | None = None,
) -> GlimmerPlan:
    """Compute a deterministic launch plan matching `glimmer_planner.hpp` defaults."""
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    chosen_build = fam.resolve_build(build) if build else recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    if not chosen_build:
        chosen_build = fam.DEFAULT_BUILD

    # 12 GB planner gate: on ~12 GB cards, auto-draft ONLY on compact <=11.3 GiB models (e.g. GSQ-RCO-IQ2_XS, Ora 2.5bpw/3.1bpw, JA-EN IQ2_XS/IQ2_M).
    compact_local = model_bytes is not None and 0 < int(model_bytes) <= int(11.3 * (1024 ** 3))
    if draft is not None:
        use_dflash = bool(draft)
    elif is_uma:
        use_dflash = total_vram >= 16.0
    elif total_vram >= 15.0:
        use_dflash = True
    elif total_vram >= 11.5:
        use_dflash = chosen_build in ("GSQ-RCO-IQ2_XS", "GSQ-RCO-CHiPS-IQ2_XS") or compact_local
    else:
        use_dflash = False

    if vision_mode in ("cpu", "gpu", "auto"):
        v_mode = vision_mode
    else:
        v_mode = fam.vision_device(vram_gb, unified=is_uma)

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

    vis_tag = "elastic GPU vision" if v_mode == "gpu" else "vision on CPU"
    if total_vram < 11.5 and not is_uma:
        note = f"hybrid CPU+GPU FFN + zero-VRAM suffix lookahead ({vis_tag})"
    elif total_vram < 15.0 and not is_uma:
        note = f"12 GB tier: compact GSQ-RCO + host selector ({vis_tag})"
    elif total_vram < 23.5 and not is_uma:
        note = f"16-20 GB tier: 100% GPU + DFlash-2 ({vis_tag})"
    elif is_uma:
        note = f"unified memory pool: 100% GPU + DFlash-2 + {vis_tag}"
    else:
        note = f"24 GB+ tier: 100% GPU + DFlash-2 + {vis_tag}"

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
    vision: bool = True,
    slot_cache_mib: int | None = None,
    model_bytes: int | None = None,
) -> list[str]:
    """Build the clean CLI argv for `strata-glimmer --serve` (zero user env vars). vision=False: no picture reader, even when its file is beside the model."""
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
        model_bytes=model_bytes,
    )
    args = [
        "--model", str(model_path),
        "--ctx", str(p.context),
        "--parallel", str(p.parallel),
        "--kv", kv if kv else "auto",
    ]
    if p.gpus > 1:
        args += ["--gpus", str(p.gpus)]
    if isinstance(slot_cache_mib, int) and not isinstance(slot_cache_mib, bool) and slot_cache_mib > 0:
        args += ["--slot-cache-mib", str(slot_cache_mib)]
    resolved_draft = Path(draft_path) if draft_path else (fam.dflash_sidecar(model_path, data_dir) if p.use_dflash else None)
    if p.use_dflash and resolved_draft and resolved_draft.is_file():
        args += ["--draft", str(resolved_draft)]
    resolved_mm = (Path(mmproj_path) if mmproj_path else fam.mmproj_sidecar(model_path, data_dir)) if vision else None
    if resolved_mm and resolved_mm.is_file():
        args += ["--mmproj", str(resolved_mm), "--vision-mode", vision_mode if vision_mode else "auto"]
    return args


def memory_gb(build: str) -> float:
    """Approximate model weight footprint in GB (decimal) for catalog fit display."""
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    fname = fam.MODEL_FILES.get(b)
    nbytes = fam.FILE_BYTES.get(fname, 0) if fname else 0
    return round(nbytes / 1e9, 1)


def fit_row(
    build: str,
    vram_gb: float,
    ram_gb: float,
    *,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    sm_major: int = 12,
    gpus: int = 1,
    vision: bool = True,
    vision_mode: str | None = None,
    draft: bool | None = None,
    kv: str | None = None,
    backend: str = "cuda",
    feed=None,
) -> dict:
    """Catalog fit row for `strata_mcp.py` & `app/host/` (keys pinned by `GLIMMER_ROW_KEYS`)."""
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    p = plan(
        vram_gb,
        ram_gb,
        build=b,
        context=context,
        parallel=parallel,
        is_uma=is_uma,
        sm_major=sm_major,
        gpus=gpus,
        draft=draft,
        vision_mode=vision_mode,
        kv=kv,
    )
    rec = recommend(vram_gb, ram_gb, is_uma=is_uma, sm_major=sm_major, gpus=gpus)
    fname = fam.MODEL_FILES[b]
    model_gib = fam.FILE_BYTES.get(fname, 0) / (1024 ** 3)
    draft_gib = fam.DFLASH_GIB if p.use_dflash else 0.0
    vis_dev = p.vision_mode if p.vision_mode in ("cpu", "gpu") else fam.vision_device(vram_gb, unified=is_uma)
    # Universal ALL-GPU Dynamic Elastic Vision: GPU vision borrows transiently during image encode (0.00 GiB idle VRAM).
    vis_vram = 0.0
    vis_ram = fam.VISION_GIB if (vision and vis_dev == "cpu") else 0.0
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    usable_vram = max(0.0, (float(ram_gb) - 6.0) if is_uma else (total_vram - 0.94))
    need_vram = model_gib + draft_gib + vis_vram
    if is_uma:
        vram_use = round(need_vram, 1)
        ram_use = round(vis_ram, 1)
        hybrid = False
        feasible = need_vram <= max(float(ram_gb) - 4.0, 0.0)
    elif need_vram <= usable_vram:
        vram_use = round(need_vram, 1)
        ram_use = round(vis_ram + (0.2 if p.host_selector == "1" else 0.0), 1)
        hybrid = False
        feasible = True
    else:
        spill_ram = max(0.0, need_vram - usable_vram)
        vram_use = round(usable_vram, 1)
        ram_use = round(spill_ram + vis_ram + (0.2 if p.host_selector == "1" else 0.0), 1)
        hybrid = True
        feasible = (usable_vram + max(0.0, float(ram_gb) - 6.0)) >= need_vram
    shipped = fam.engine_offered(backend, feed)
    return {
        "build": b,
        "recommended": b == rec,
        "recommended_build": rec,
        "mode": "hybrid_cpu_ffn" if hybrid else ("unified" if is_uma else "resident"),
        "words": p.note,
        "placement": {"vram_gb": vram_use, "ram_gb": ram_use, "ssd_gb": 0.0},
        "unified": bool(is_uma),
        "context": p.context,
        "contexts": list(fam.CONTEXTS),
        "parallel": p.parallel,
        "parallel_choices": list(fam.PARALLEL_CHOICES),
        "parallel_max": fam.PARALLEL_MAX,
        "kv": p.kv_global,
        "kv_choices": list(fam.KV_FORMATS),
        "dflash": p.use_dflash,
        "suffix": p.use_suffix,
        "host_selector": p.host_selector,
        "vision": bool(vision),
        "vision_device": vis_dev,
        "vision_ram_gib": round(vis_ram, 2),
        "effort_levels": list(fam.REASONING_LEVELS),
        "default_effort": fam.DEFAULT_REASONING,
        "feasible": feasible,
        "backend": backend,
        "shipped": shipped,
        "backend_words": fam.not_offered_words(backend, feed),
        "cards": p.gpus,
    }
