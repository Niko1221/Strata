"""Whole-PC auto-placement & build recommendation for DeepSeek-V4.1-Flash-1214 (`strata-dsv41`).

Out-of-the-box defaults with zero user environment variables:
- Hardware eligibility: 12 GB+ minimum GPU (`MIN_VRAM_GIB = 11.5`) with automatic RAM overflow + hot expert VRAM pool
  (~5.8 GiB non-expert dense trunk leaves ~5-6 GiB VRAM on a 12 GB card for hot experts + KV cache).
- Direct GGUF loading (zero pack step): `--model`, auto-selected `--engram` (IQ4_NL GGUF 103.00 GiB -> Q8_0 GGUF -> official 1214 MXFP8 safetensors 189.12 GiB).
- DSpark-3 MoE drafter (`dspark.gguf`) ON by default with adaptive backoff on tight cards + zero-VRAM Suffix Lookahead.
- Vision (`mmproj-Q8_0.gguf` / `mmproj-BF16.gguf`): CPU (0 VRAM) default on < 22 GB discrete cards, GPU default on
  >= 24 GB / UMA, explicit `--vision-mode cpu|gpu` override.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from strata_control import dsv41_family as fam

MIN_VRAM_GIB = 11.5
MIN_RAM_GIB = 64
TIGHT_VRAM_MAX_GIB = 17.0
TIGHT_CONTEXTS = (32768, 65536, 131072, 262144)
TIGHT_MAX_CONTEXT = 262_144
TIGHT_PARALLEL_CHOICES = (1,)
TIGHT_PARALLEL_MAX = 1


def is_tight_vram(vram_gb: float, *, is_uma: bool = False, gpus: int = 1) -> bool:
    """Single discrete <= 17 GiB cards (12 GB & 16 GB) run C1-only focused on 32K/64K/128K/256K ctx."""
    return (not is_uma) and max(1, int(gpus)) == 1 and 0.0 < float(vram_gb) <= TIGHT_VRAM_MAX_GIB

ENGINE_FLAGS = {
    "model": "--model",
    "engram": "--engram",
    "dspark_gguf": "--dspark-gguf",
    "dspark": "--dspark",
    "mmproj": "--mmproj",
    "vision": "--vision",
    "vision_mode": "--vision-mode",
    "vision_resident": "--vision-resident",
    "vision_lazy": "--vision-lazy",
    "max_context": "--max-context",
    "parallel": "--parallel",
    "gpus": "--gpus",
}


@dataclass(frozen=True)
class Dsv41Plan:
    build: str
    use_dspark: bool
    dspark_mode: str         # "on" | "auto" | "off" (auto = adaptive backoff on tight cards)
    use_suffix: bool
    vision_mode: str         # "cpu" | "gpu"
    engram_format: str       # "iq4_nl" | "q8_0" | "bf16"
    context: int
    parallel: int
    gpus: int
    vram_hot_gib: float
    ram_overflow_gib: float
    ssd_overflow_gib: float
    eligible: bool
    note: str


def recommend(
    vram_gb: float,
    ram_gb: float = 64.0,
    *,
    is_uma: bool = False,
    gpus: int = 1,
) -> str:
    """Pick the default recommended GSQ-RCO quant for a PC's VRAM + RAM."""
    total_vram = max(0.0, float(vram_gb)) * max(1, int(gpus))
    total_mem = float(ram_gb) if is_uma else (total_vram + float(ram_gb))
    if total_mem >= 165.0:
        return "GSQ-RCO-IQ2_XXS"
    if total_mem >= 135.0:
        return "GSQ-RCO-IQ1_M"
    return "GSQ-RCO-IQ1_S"


def _vram_plan(
    vram_gb: float,
    ram_gb: float = 64.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    gpus: int = 1,
    dspark: bool | None = None,
    vision_mode: str | None = None,
    engram_format: str = "iq4_nl",
) -> Dsv41Plan:
    """Compute a deterministic whole-PC launch plan for DeepSeek-V4.1-Flash-1214."""
    card_vram = max(0.0, float(vram_gb))
    n_gpus = max(1, int(gpus))
    total_vram = card_vram * n_gpus
    ram = max(0.0, float(ram_gb))
    tight = is_tight_vram(card_vram, is_uma=is_uma, gpus=n_gpus)
    chosen_build = fam.resolve_build(build) if build else recommend(vram_gb, ram_gb, is_uma=is_uma, gpus=n_gpus)
    if not chosen_build:
        chosen_build = fam.DEFAULT_BUILD

    eligible = bool(is_uma and ram >= 64.0) or (card_vram >= MIN_VRAM_GIB)

    # Strict C1-only (--parallel 1) and 32K/64K/128K/256K focus on 12 GB & 16 GB discrete cards (<= 17 GiB).
    # Larger cards (>= 20-24 GB), multi-GPU rigs, and UMA keep full parallel C4/C8 and up to 1M context.
    eff_context = max(32768, min(int(context), TIGHT_MAX_CONTEXT)) if tight else max(4096, min(int(context), fam.MAX_CONTEXT))
    eff_parallel = 1 if tight else max(1, min(int(parallel), fam.PARALLEL_MAX))

    # Vision encoder: CPU (0 VRAM) default on < 22 GB discrete cards, GPU on >= 24 GB / UMA, explicit override wins.
    v_mode = fam.vision_device(card_vram, unified=is_uma, choice=vision_mode)

    # DSpark-3 MoE drafter: ON by default; adaptive backoff (`auto`) on tight (< 24 GB discrete) cards so it backs off if tight.
    if dspark is False:
        use_dspark = False
        dspark_mode = "off"
    else:
        use_dspark = True
        dspark_mode = "on" if (is_uma or total_vram >= 23.5) else "auto"

    use_suffix = True

    model_gib = fam.BUILD_SIZE_GIB[chosen_build]
    experts_gib = fam.BUILD_EXPERTS_GIB[chosen_build]
    trunk_gib = fam.DENSE_TRUNK_GIB
    vis_vram = fam.VISION_GIB if v_mode == "gpu" else 0.0
    vis_ram = fam.VISION_GIB if v_mode == "cpu" else 0.0
    dspark_vram = fam.DSPARK_GIB if (use_dspark and dspark_mode == "on") else (fam.DSPARK_TRUNK_GIB if use_dspark else 0.0)
    dspark_ram = 0.0 if (not use_dspark or dspark_mode == "on") else (fam.DSPARK_GIB - fam.DSPARK_TRUNK_GIB)

    kv_reserve = (0.25 if eff_context >= 262_144 else 0.15) if tight else (1.0 if eff_context <= 131_072 else 2.5)
    if is_uma:
        usable_pool = max(0.0, ram - 8.0 - trunk_gib - vis_vram - dspark_vram - kv_reserve)
        vram_hot = round(min(experts_gib, usable_pool), 1)
        ram_overflow = 0.0
        ssd_overflow = round(max(0.0, experts_gib - vram_hot), 1)
        note = "unified memory pool: dense trunk + hot experts + DSpark-3 + lazy GPU vision"
    else:
        usable_vram = max(0.0, total_vram - 0.9 - trunk_gib - vis_vram - dspark_vram - kv_reserve)
        vram_hot = round(min(experts_gib, usable_vram), 1)
        rem_experts = max(0.0, experts_gib - vram_hot)
        usable_ram = max(0.0, ram - 6.0 - vis_ram - dspark_ram)
        ram_overflow = round(min(rem_experts, usable_ram), 1)
        ssd_overflow = round(max(0.0, rem_experts - ram_overflow), 1)
        if not eligible:
            note = "requires 12 GB+ GPU (or 64 GB+ unified memory)"
        elif tight:
            note = "12-16 GB GPU tier (C1-only, 32K-256K ctx): hot expert VRAM pool + RAM overflow + adaptive DSpark-3 + CPU vision (0 VRAM)"
        elif total_vram < 23.5:
            note = "12-20 GB GPU tier: hot expert VRAM pool + RAM overflow + adaptive DSpark-3 + CPU vision (0 VRAM)"
        else:
            note = "24 GB+ GPU tier: expanded hot expert VRAM pool + RAM overflow + DSpark-3 + GPU vision"

    return Dsv41Plan(
        build=chosen_build,
        use_dspark=use_dspark,
        dspark_mode=dspark_mode,
        use_suffix=use_suffix,
        vision_mode=v_mode,
        engram_format=engram_format,
        context=eff_context,
        parallel=eff_parallel,
        gpus=n_gpus,
        vram_hot_gib=vram_hot,
        ram_overflow_gib=ram_overflow,
        ssd_overflow_gib=ssd_overflow,
        eligible=eligible,
        note=note,
    )


def launch_plan(
    model_path: str | Path,
    vram_gb: float,
    ram_gb: float = 64.0,
    *,
    build: str | None = None,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    gpus: int = 1,
    engram_path: str | Path | None = None,
    dspark_path: str | Path | None = None,
    mmproj_path: str | Path | None = None,
    dspark: bool | None = None,
    vision: bool = True,
    vision_mode: str | None = None,
    data_dir: str | Path | None = None,
) -> list[str]:
    """Build the clean CLI argv for `strata-dsv41 --serve` (direct GGUF, zero user env vars)."""
    resolved_engram: Path | None = Path(engram_path) if engram_path else None
    engram_fmt = fam.detect_engram_format(resolved_engram) if resolved_engram else None
    if resolved_engram is None:
        resolved_engram, engram_fmt = fam.engram_sidecar(model_path, data_dir)

    p = _vram_plan(
        vram_gb,
        ram_gb,
        build=build,
        context=context,
        parallel=parallel,
        is_uma=is_uma,
        gpus=gpus,
        dspark=dspark,
        vision_mode=vision_mode,
        engram_format=engram_fmt or "iq4_nl",
    )

    args = [
        "--model", str(model_path),
        "--max-context", str(p.context),
        "--eos", str(fam.EOS_ID),
    ]
    if p.parallel > 1:
        args += ["--parallel", str(p.parallel)]
    if p.gpus > 1:
        args += ["--gpus", ",".join(str(i) for i in range(p.gpus))]
    if resolved_engram is not None:
        args += ["--engram", str(resolved_engram)]

    # DSpark-3 MoE drafter: ON by default with adaptive backoff on tight cards
    if not p.use_dspark:
        args += ["--dspark", "off"]
    else:
        resolved_dspark = Path(dspark_path) if dspark_path else fam.dspark_sidecar(model_path, data_dir)
        if resolved_dspark is not None and resolved_dspark.is_file():
            args += ["--dspark-gguf", str(resolved_dspark)]
        if p.dspark_mode == "auto":
            args += ["--dspark", "auto"]

    # Vision encoder: --mmproj + --vision-mode cpu|gpu (explicit override or 24 GB / UMA rule)
    if not vision:
        args += ["--vision", "off"]
    else:
        resolved_mm = Path(mmproj_path) if mmproj_path else fam.mmproj_sidecar(model_path, data_dir)
        if resolved_mm is not None and resolved_mm.is_file():
            args += ["--mmproj", str(resolved_mm), "--vision-mode", p.vision_mode]
            if p.vision_mode == "gpu":
                args += ["--vision-resident"]

    return args


def memory_gb(build: str) -> float:
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    return round(fam.BUILD_SIZE_GIB[b] * (1024 ** 3) / 1e9, 1)


def fit_row(
    build: str,
    vram_gb: float,
    ram_gb: float,
    *,
    context: int = fam.DEFAULT_CONTEXT,
    parallel: int = fam.DEFAULT_PARALLEL,
    is_uma: bool = False,
    gpus: int = 1,
    vision: bool = True,
    vision_mode: str | None = None,
    dspark: bool | None = None,
    backend: str = "cuda",
    feed=None,
) -> dict:
    """Catalog fit row for `strata_mcp.py` & `app/host/` (keys pinned by `DSV41_ROW_KEYS`)."""
    b = fam.resolve_build(build) or fam.DEFAULT_BUILD
    p = _vram_plan(
        vram_gb,
        ram_gb,
        build=b,
        context=context,
        parallel=parallel,
        is_uma=is_uma,
        gpus=gpus,
        dspark=dspark,
        vision_mode=vision_mode,
    )
    rec = recommend(vram_gb, ram_gb, is_uma=is_uma, gpus=gpus)
    vis_ram = fam.VISION_GIB if (vision and p.vision_mode == "cpu") else 0.0
    vram_use = round(fam.DENSE_TRUNK_GIB + p.vram_hot_gib + (fam.VISION_GIB if (vision and p.vision_mode == "gpu") else 0.0), 1)
    ram_use = round(p.ram_overflow_gib + vis_ram, 1)
    ssd_use = round(p.ssd_overflow_gib, 1)
    shipped = fam.engine_offered(backend, feed)
    mode = "unified" if is_uma else ("ssd_spill" if ssd_use > 0.0 else "hybrid_ram_vram")
    tight = is_tight_vram(vram_gb, is_uma=is_uma, gpus=gpus)
    return {
        "build": b,
        "label": fam.BUILD_LABELS[b],
        "size_gib": fam.BUILD_SIZE_GIB[b],
        "recommended": b == rec,
        "recommended_build": rec,
        "mode": mode,
        "words": p.note,
        "placement": {"vram_gb": vram_use, "ram_gb": ram_use, "ssd_gb": ssd_use},
        "unified": bool(is_uma),
        "context": p.context,
        "contexts": list(TIGHT_CONTEXTS) if tight else list(fam.CONTEXTS),
        "parallel": p.parallel,
        "parallel_choices": list(TIGHT_PARALLEL_CHOICES) if tight else list(fam.PARALLEL_CHOICES),
        "parallel_max": TIGHT_PARALLEL_MAX if tight else fam.PARALLEL_MAX,
        "dspark": p.use_dspark,
        "dspark_mode": p.dspark_mode,
        "suffix": p.use_suffix,
        "engram_format": p.engram_format,
        "vision": bool(vision),
        "vision_device": p.vision_mode,
        "vision_ram_gib": round(vis_ram, 2),
        "effort_levels": list(fam.REASONING_LEVELS),
        "default_effort": fam.DEFAULT_REASONING,
        "feasible": p.eligible,
        "min_vram_gb": 12,
        "backend": backend,
        "shipped": shipped,
        "backend_words": fam.not_offered_words(backend, feed),
        "cards": p.gpus,
    }


from strata_control.dsv41_fit_catalog import (  # noqa: E402  catalog-era launch/setup API beside GSQ launch planning
    AARCH64_NOT_YET,
    AARCH64_NOT_YET_LINE,
    DISK_HEADROOM_GB,
    MAC_NOT_YET,
    MAC_NOT_YET_LINE,
    MAC_SET_PACK,
    UMA_MEASURED,
    catalog_plan,
    options,
    rdna4_faster,
)


def not_here(model: str | None) -> str | None:
    """Plain line when `model` is not offered on this computer (Mac / DGX Spark gates are patched in tests on this module)."""
    import sys
    from strata_control import sysinfo
    if sys.platform == "darwin" and model in MAC_NOT_YET:
        return MAC_NOT_YET_LINE
    if sys.platform.startswith("linux") and sysinfo.machine().lower() in ("aarch64", "arm64") and model in AARCH64_NOT_YET:
        return AARCH64_NOT_YET_LINE
    return None


def plan(*args, **kwargs):  # noqa: ANN001
    """Catalog card plans (``plan(cards, ram, disk, …)``) or whole-PC GSQ planning (``plan(vram_gb, ram_gb, …)``)."""
    if args and isinstance(args[0], list):
        return catalog_plan(*args, **kwargs)
    return _vram_plan(*args, **kwargs)
