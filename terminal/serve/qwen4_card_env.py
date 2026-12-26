"""A1: safe per-card environment defaults for Qwen4-35B-A3B (engine 0.1.94+).

One table mapping (backend, os, card/condition) -> environment defaults applied in
serve/server.py:child_env() before starting the engine. Any variable the user already
set (in the run config's `env` map or in the process environment) always wins.
"""

from __future__ import annotations

import os
import sys
from typing import Mapping


def _is_windows(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("win")


def _is_linux(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("linux")


def _is_mac(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("darwin")


def _arch_set(archs: list[str] | tuple[str, ...] | None) -> set[str]:
    return {str(a).strip().lower() for a in (archs or ()) if str(a).strip()}


def _has_prefix(arch_set: set[str], prefixes: tuple[str, ...]) -> bool:
    return any(a.startswith(p) for a in arch_set for p in prefixes)


def _gpu_count(cfg: Mapping) -> int:
    roles = cfg.get("gpu_roles")
    if isinstance(roles, dict):
        return sum(1 for v in roles.values() if str(v).strip().lower() != "off")
    gpus = cfg.get("gpus")
    if isinstance(gpus, (list, tuple)):
        return len(gpus)
    gpu = cfg.get("gpu")
    if isinstance(gpu, (list, tuple)):
        return len(gpu)
    return 1


def _arg_int(args: list[str], flag: str) -> int | None:
    try:
        idx = args.index(flag)
    except ValueError:
        return None
    if idx + 1 >= len(args):
        return None
    try:
        return int(args[idx + 1])
    except (TypeError, ValueError):
        return None


def safe_card_env(
    cfg: Mapping,
    *,
    existing_env: Mapping[str, str] | None = None,
    platform: str | None = None,
    archs: list[str] | tuple[str, ...] | None = None,
    vram_gib: float | None = None,
    ram_gib: float | None = None,
    streaming_experts: bool = False,
    k_packed_spills: bool = False,
    is_gguf: bool = True,
) -> dict[str, str]:
    """Return safe default env vars to add for a Qwen4-35B-A3B launch (A1 table).

    Never includes any key already present in `existing_env` (user config or shell wins).
    """
    existing = dict(os.environ if existing_env is None else existing_env)
    backend = str(cfg.get("backend") or "cuda").strip().lower()
    args = [str(a) for a in (cfg.get("args") or ())]
    a_set = _arch_set(archs)
    n_gpus = _gpu_count(cfg)
    ctx = _arg_int(args, "--max-context") or _arg_int(args, "--ctx") or 0
    recs: dict[str, str] = {}

    if backend == "hip":
        # RX 6000 on Windows: STRATA_SH_STREAM / STRATA_SIDE_MIXER cost 23-43% decode (#10466, A11).
        if _is_windows(platform) and _has_prefix(a_set, ("gfx103",)):
            recs["STRATA_SH_STREAM"] = "0"
            recs["STRATA_SIDE_MIXER"] = "0"
        # R9700 (gfx1201): disable broken lane-cell selectors until A12 lands (#11524, #11538).
        if "gfx1201" in a_set:
            recs["STRATA_R9700_Q4_PF_SEL_H16"] = "0"
            recs["STRATA_R9700_Q4_PF_SEL_F16"] = "0"
        # RX 6800+/7000/9000 when model + packed copies exceed VRAM (#10966, #11202, A13).
        if k_packed_spills and _has_prefix(a_set, ("gfx1030", "gfx1031", "gfx110", "gfx120")):
            recs["STRATA_Q8_PACKED"] = "0"
            recs["STRATA_Q6_PACKED"] = "0"
        # Linux AMD with experts in RAM: prevent driver eviction corruption (#5949, A14).
        if _is_linux(platform) and streaming_experts:
            recs["HSA_USERPTR_FOR_PAGED_MEM"] = "0"
            recs["HSA_SVM_FOR_PAGED_MEM"] = "0"
    elif backend == "sycl":
        # Multi-Arc: repack bug with shared queue (#9437, #8098, A17).
        if n_gpus >= 2:
            recs["STRATA_PRIVATE_MTP_Q8_SOA"] = "0"
        # Intel Xe3 (Panther Lake iGPU): int8 ESIMD prompt compiler crash (#8448, U6).
        if _has_prefix(a_set, ("xe3", "ptl")):
            recs["STRATA_PREFILL_MMQ"] = "0"
    elif backend == "metal":
        # Mac streaming experts from SSD: avoid held-slot eviction (#10835, A18).
        if _is_mac(platform) and streaming_experts:
            recs["STRATA_METAL_HELD"] = "0"
    elif backend == "cuda":
        # NVIDIA 6-12 GB with context <= 32K: keep MTP draft KV on GPU (#10588, A7).
        if vram_gib is not None and 0 < vram_gib <= 12.5 and 0 < ctx <= 32768:
            recs["STRATA_KV_AUTO_RESIDENT"] = "0"
        # Single NVIDIA card with GGUF: pack dense matrices in one arena (+~0.5 GiB experts, A8).
        if n_gpus == 1 and is_gguf:
            recs["STRATA_NATIVE_DENSE_ARENA"] = "1"
        # Two heterogeneous NVIDIA cards: enable KQP CUDA fast kernels (G1).
        if n_gpus >= 2 and len(a_set) >= 2:
            recs["STRATA_KQP_CUDA"] = "1"
            recs["STRATA_KQP_CUDA_FAST"] = "1"

    # Windows 32 GB RAM PCs with K / Unsloth GGUF builds: leave 6 GiB headroom instead of 8 (#8820, A9).
    if _is_windows(platform) and is_gguf and ram_gib is not None and 28.0 <= ram_gib <= 36.0:
        recs["STRATA_RESIDENT_HEADROOM_GIB"] = "6"

    return {k: v for k, v in recs.items() if k not in existing}


def apply_safe_card_env(cfg: Mapping, env: dict[str, str], **kwargs) -> list[str]:
    """Apply A1 safe defaults in-place onto `env` without overwriting user keys. Returns applied keys."""
    add = safe_card_env(cfg, existing_env=env, **kwargs)
    env.update(add)
    return sorted(add)
