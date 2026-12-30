"""A1: safe per-card environment defaults for Qwen4-35B-A3B (engine 0.1.94+).

One table mapping (backend, os, card/condition) -> environment defaults applied in
serve/server.py:child_env() before starting the engine. Any variable the user already
set (in the run config's `env` map or in the process environment) always wins.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Iterable, Mapping


#: A1 rule fix IDs (and accepted aliases) that an engine package can retire in its BUILD.json (`"fixes": ["a11", ...]`).
RULE_FIX_ALIASES: dict[str, tuple[str, ...]] = {
    "a11": ("a11", "10466", "#10466", "rx6000_win_sh_stream"),
    "a12": ("a12", "11524", "#11524", "11538", "#11538", "r9700_pf_sel"),
    "a13": ("a13", "10966", "#10966", "11202", "#11202", "hip_packed_spill"),
    "a14": ("a14", "5949", "#5949", "hip_paged_mem"),
    "a17": ("a17", "9437", "#9437", "8098", "#8098", "sycl_multi_repack"),
    "u6_xe3": ("u6_xe3", "8448", "#8448", "xe3_prefill_mmq"),
    "a18": ("a18", "10835", "#10835", "metal_held_slot"),
    "a7": ("a7", "10588", "#10588", "mtp_kv_resident"),
    "a8": ("a8", "native_dense_arena"),
    "g1": ("g1", "cuda_hetero_kqp"),
    "a9": ("a9", "8820", "#8820", "win32_resident_headroom"),
}


def _is_windows(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("win")


def _is_linux(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("linux")


def _is_mac(platform: str | None) -> bool:
    return (platform or sys.platform).lower().startswith("darwin")


def _arch_set(archs: list[str] | tuple[str, ...] | None) -> set[str]:
    return {str(a).strip().lower().split(":", 1)[0] for a in (archs or ()) if str(a).strip()}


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


def _normalize_fix_set(items: Iterable[str] | None) -> set[str]:
    return {str(x).strip().lower() for x in (items or ()) if str(x).strip()}


def _is_retired(rule_id: str, retired: set[str]) -> bool:
    if not retired:
        return False
    aliases = RULE_FIX_ALIASES.get(rule_id, (rule_id,))
    return any(a in retired or f"fix_{a}" in retired for a in aliases)


def read_build_fixes(cfg: Mapping) -> set[str]:
    """A1: read retired fix markers from the engine package's BUILD.json (next to resolved exe).

    Supports:
      - `"fixes": ["a11", "a12"]` or `{"a11": true}`
      - `"retired_fixes": [...]` / `"safe_card_fixes": [...]`
      - top-level `"fix_<id>": true` booleans
    Never raises.
    """
    exe = cfg.get("exe")
    if not exe:
        return set()
    try:
        from strata_control import engine_component as ec
        resolved = ec.expand(str(exe), dict(cfg), full=False) if ec.is_reference(str(exe)) else str(exe)
    except Exception:  # noqa: BLE001
        resolved = str(exe)
    if not resolved:
        return set()
    folder = Path(str(resolved)).parent
    found: set[str] = set()
    for name in ("BUILD.json", "engine-component.json"):
        path = folder / name
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        for key in ("fixes", "retired_fixes", "safe_card_fixes", "a1_fixes"):
            val = data.get(key)
            if isinstance(val, (list, tuple, set)):
                found.update(str(x).strip().lower() for x in val if str(x).strip())
            elif isinstance(val, dict):
                for k, v in val.items():
                    if v and str(v).strip().lower() not in ("0", "false", "no", "off"):
                        found.add(str(k).strip().lower())
        for k, v in data.items():
            kl = str(k).strip().lower()
            if not (v and str(v).strip().lower() not in ("0", "false", "no", "off")):
                continue
            if kl.startswith("fix_"):
                found.add(kl)
                found.add(kl[4:])
            elif kl.endswith("_fix") and len(kl) > 4:
                found.add(kl)
                found.add(kl[:-4])
    return found


def _selected_gpu_indices(cfg: Mapping, env: Mapping[str, str], backend: str) -> list[int]:
    env_key = {"cuda": "CUDA_VISIBLE_DEVICES", "hip": "HIP_VISIBLE_DEVICES", "sycl": "ZE_AFFINITY_MASK"}.get(backend)
    if env_key and str(env.get(env_key) or "").strip():
        out = []
        for tok in str(env[env_key]).split(","):
            tok = tok.strip()
            if tok.isdigit():
                out.append(int(tok))
        if out:
            return out
    for key in ("gpus", "gpu"):
        raw = cfg.get(key)
        if isinstance(raw, (list, tuple)):
            out = [int(x) for x in raw if isinstance(x, int) and not isinstance(x, bool)]
            if out:
                return out
        elif isinstance(raw, int) and not isinstance(raw, bool):
            return [raw]
    roles = cfg.get("gpu_roles")
    if isinstance(roles, dict):
        out = [int(k) for k, v in roles.items() if str(k).isdigit() and str(v).strip().lower() != "off"]
        if out:
            return out
    return []


def _probe_archs(cfg: Mapping, env: Mapping[str, str], backend: str) -> list[str]:
    explicit = cfg.get("archs") or cfg.get("gpu_archs")
    if isinstance(explicit, (list, tuple)) and explicit:
        return [str(a).strip().lower().split(":", 1)[0] for a in explicit if str(a).strip()]
    gpu_cards = cfg.get("gpu_cards")
    if isinstance(gpu_cards, (list, tuple)) and gpu_cards:
        from_cards = [
            str(c.get("arch") or c.get("gfx") or "").strip().lower().split(":", 1)[0]
            for c in gpu_cards if isinstance(c, Mapping) and (c.get("arch") or c.get("gfx"))
        ]
        if from_cards:
            return from_cards
    selected = _selected_gpu_indices(cfg, env, backend)
    try:
        if backend == "hip":
            from serve import hip_card_repair, qwen4_kind
            archs = qwen4_kind.engine_card_archs(dict(cfg))
            if archs:
                return [str(a).strip().lower().split(":", 1)[0] for a in archs if str(a).strip()]
            cards = hip_card_repair.card_archs() or {}
            if cards:
                picked = [cards[i] for i in selected if i in cards] if selected else list(cards.values())
                if picked:
                    return [str(a).strip().lower().split(":", 1)[0] for a in picked if str(a).strip()]
            built = hip_card_repair.package_archs(cfg.get("exe"), dict(cfg)) or []
            return [str(a).strip().lower().split(":", 1)[0] for a in built if str(a).strip()]
        if backend == "cuda":
            from strata_control import engine_component as ec
            cards = ec.cuda_cards_present() or []
            if cards:
                if selected:
                    picked = [cards[i] for i in selected if 0 <= i < len(cards)]
                else:
                    picked = cards[: max(1, _gpu_count(cfg))]
                out = [str(c.get("arch") or "").strip().lower() for c in picked if c.get("arch")]
                if out:
                    return out
        if backend == "sycl":
            from strata_control import engine_component as ec
            fn = getattr(ec, "sycl_archs_present", None)
            if callable(fn):
                found = fn() or []
                if found:
                    return [str(a).strip().lower() for a in found if str(a).strip()]
    except Exception:  # noqa: BLE001
        pass
    return []


def _probe_vram_gib(cfg: Mapping, env: Mapping[str, str], backend: str) -> float | None:
    raw = cfg.get("vram_gib")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    gpu_cards = cfg.get("gpu_cards")
    if isinstance(gpu_cards, (list, tuple)) and gpu_cards:
        vals = []
        for c in gpu_cards:
            if not isinstance(c, Mapping):
                continue
            v = c.get("vram_gib") or c.get("vram_gb")
            if isinstance(v, (int, float)) and v > 0:
                vals.append(float(v))
            elif isinstance(c.get("mib"), (int, float)) and c["mib"] > 0:
                vals.append(float(c["mib"]) / 1024.0)
        if vals:
            return min(vals) if len(vals) == 1 else sum(vals)
    selected = _selected_gpu_indices(cfg, env, backend)
    dev = selected[0] if selected else 0
    try:
        if backend == "cuda":
            from strata_control import engine_component as ec, qwen4_family
            cards = ec.cuda_cards_present() or []
            if 0 <= dev < len(cards) and cards[dev].get("mib"):
                return float(cards[dev]["mib"]) / 1024.0
            gib = qwen4_family.card_vram_gib(dev)
            if gib and gib > 0:
                return float(gib)
        elif backend == "hip":
            from serve import qwen4_kind
            if os.name == "nt":
                gib = qwen4_kind.windows_card_gib(dict(cfg))
                if gib and gib > 0:
                    return float(gib)
            from serve.telemetry import gpu_reader
            g = gpu_reader(dev, amd=True)
            total = g.read().get("mem_total") if g.ok() else None
            if total and total > 0:
                return float(total) / float(1 << 30)
    except Exception:  # noqa: BLE001
        pass
    return None


def _probe_ram_gib(cfg: Mapping) -> float | None:
    raw = cfg.get("ram_gib")
    if isinstance(raw, (int, float)) and not isinstance(raw, bool) and raw > 0:
        return float(raw)
    try:
        from strata_control import conversation_cache_size
        total_mib = conversation_cache_size.host_ram_mib()[0]
        if total_mib and total_mib > 0:
            return float(total_mib) / 1024.0
    except Exception:  # noqa: BLE001
        pass
    return None


def _build_vram_need_and_packed_gib(cfg: Mapping, is_gguf: bool, ctx: int) -> tuple[float | None, float]:
    """Return `(resident_need_gib, packed_copy_extra_gib)` for the Qwen4 build named by `cfg`."""
    try:
        from strata_control import qwen4_family, qwen4_fit
        build = qwen4_family.build_of_config(dict(cfg))
        if not build:
            mname = str(cfg.get("model_name") or "").strip().lower()
            for cand in qwen4_family.GGUF_QUANTS:
                if mname.endswith(cand.lower()):
                    build = cand
                    break
        if not build:
            return None, 1.6
        if is_gguf and build in qwen4_family.GGUF_QUANTS:
            need = float(qwen4_fit.gguf_need_gib(build, ctx=ctx or qwen4_family.DEFAULT_CONTEXT))
            bl = build.lower()
            if "q3_k_xxs" in bl:
                packed = 1.3
            elif "ud-iq3_xxs" in bl:
                packed = 1.5
            elif "ud-iq4_xs" in bl:
                packed = 0.9
            elif "iq3_xxs" in bl:
                packed = 0.4
            else:
                packed = 1.6
            return need, packed
        if build in qwen4_fit.BUILD_BYTES:
            return float(qwen4_fit.vram_need_gib(build, ctx=ctx or qwen4_family.DEFAULT_CONTEXT, mtp=True, kv="int8")), 1.6
    except Exception:  # noqa: BLE001
        pass
    return None, 1.6


def probe_safe_card_context(
    cfg: Mapping,
    env: Mapping[str, str],
    *,
    is_gguf: bool = True,
) -> dict[str, object]:
    """A1: probe live `(archs, vram_gib, ram_gib, streaming_experts, k_packed_spills)` for `apply_safe_card_env()`.

    Never raises; falls back cleanly to explicit fields in `cfg` or None/False when hardware cannot be queried.
    """
    backend = str(cfg.get("backend") or "cuda").strip().lower()
    args = [str(a) for a in (cfg.get("args") or ())]
    ctx = _arg_int(args, "--max-context") or _arg_int(args, "--max-ctx") or _arg_int(args, "--ctx") or 0
    archs = _probe_archs(cfg, env, backend)
    vram_gib = _probe_vram_gib(cfg, env, backend)
    ram_gib = _probe_ram_gib(cfg)
    need_gib, packed_gib = _build_vram_need_and_packed_gib(cfg, is_gguf, ctx)

    if cfg.get("streaming_experts") is not None:
        streaming_experts = bool(cfg["streaming_experts"])
    else:
        streaming_experts = (
            "--mmap-experts" in args
            or "--resident-budget-gib" in args
            or str(env.get("STRATA_METAL_STREAM") or "").strip() == "1"
        )
        if not streaming_experts and backend == "metal" and ram_gib is not None and need_gib is not None:
            streaming_experts = need_gib > (ram_gib * 0.72)
        elif not streaming_experts and backend in ("hip", "cuda") and vram_gib is not None and need_gib is not None:
            streaming_experts = need_gib > vram_gib

    if cfg.get("k_packed_spills") is not None:
        k_packed_spills = bool(cfg["k_packed_spills"])
    elif backend == "hip" and vram_gib is not None and need_gib is not None:
        # Plan A1: RX 6800+/7000/9000 when model + packed copies (1.3-1.6 GiB) do not both fit in VRAM.
        k_packed_spills = (need_gib + packed_gib) > vram_gib
    else:
        k_packed_spills = False

    return {
        "archs": archs,
        "vram_gib": vram_gib,
        "ram_gib": ram_gib,
        "streaming_experts": streaming_experts,
        "k_packed_spills": k_packed_spills,
    }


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
    retired_fixes: Iterable[str] | None = None,
) -> dict[str, str]:
    """Return safe default env vars to add for a Qwen4-35B-A3B launch (A1 table).

    Never includes any key already present in `existing_env` (user config or shell wins).
    Any rule whose fix ID is retired in the engine package's BUILD.json (or `retired_fixes`) is skipped.
    """
    existing = dict(os.environ if existing_env is None else existing_env)
    retired = read_build_fixes(cfg) if retired_fixes is None else _normalize_fix_set(retired_fixes)
    backend = str(cfg.get("backend") or "cuda").strip().lower()
    args = [str(a) for a in (cfg.get("args") or ())]
    a_set = _arch_set(archs)
    n_gpus = _gpu_count(cfg)
    ctx = _arg_int(args, "--max-context") or _arg_int(args, "--max-ctx") or _arg_int(args, "--ctx") or 0
    recs: dict[str, str] = {}

    if backend == "hip":
        # 1. RX 6000 on Windows: STRATA_SH_STREAM / STRATA_SIDE_MIXER cost 23-43% decode (#10466, A11).
        if not _is_retired("a11", retired) and _is_windows(platform) and _has_prefix(a_set, ("gfx103",)):
            recs["STRATA_SH_STREAM"] = "0"
            recs["STRATA_SIDE_MIXER"] = "0"
        # 2. R9700 (gfx1201): disable broken lane-cell selectors until A12 lands (#11524, #11538).
        if not _is_retired("a12", retired) and "gfx1201" in a_set:
            recs["STRATA_R9700_Q4_PF_SEL_H16"] = "0"
            recs["STRATA_R9700_Q4_PF_SEL_F16"] = "0"
        # 3. RX 6800+/7000/9000 when model + packed copies exceed VRAM (#10966, #11202, A13).
        if not _is_retired("a13", retired) and k_packed_spills and _has_prefix(a_set, ("gfx1030", "gfx1031", "gfx110", "gfx120")):
            recs["STRATA_Q8_PACKED"] = "0"
            recs["STRATA_Q6_PACKED"] = "0"
        # 4. Linux AMD with experts in RAM: prevent driver eviction corruption (#5949, A14).
        if not _is_retired("a14", retired) and _is_linux(platform) and streaming_experts:
            recs["HSA_USERPTR_FOR_PAGED_MEM"] = "0"
            recs["HSA_SVM_FOR_PAGED_MEM"] = "0"
    elif backend == "sycl":
        # 5. Multi-Arc: repack bug with shared queue (#9437, #8098, A17).
        if not _is_retired("a17", retired) and n_gpus >= 2:
            recs["STRATA_PRIVATE_MTP_Q8_SOA"] = "0"
        # 6. Intel Xe3 (Panther Lake iGPU): int8 ESIMD prompt compiler crash (#8448, U6).
        if not _is_retired("u6_xe3", retired) and _has_prefix(a_set, ("xe3", "ptl")):
            recs["STRATA_PREFILL_MMQ"] = "0"
    elif backend == "metal":
        # 7. Mac streaming experts from SSD: avoid held-slot eviction (#10835, A18).
        if not _is_retired("a18", retired) and _is_mac(platform) and streaming_experts:
            recs["STRATA_METAL_HELD"] = "0"
    elif backend == "cuda":
        # 8. NVIDIA 6-12 GB with context <= 32K: keep MTP draft KV on GPU (#10588, A7).
        if not _is_retired("a7", retired) and vram_gib is not None and 0 < vram_gib <= 12.5 and 0 < ctx <= 32768:
            recs["STRATA_KV_AUTO_RESIDENT"] = "0"
        # 9. Single NVIDIA card with GGUF: pack dense matrices in one arena (+~0.5 GiB experts, A8).
        if not _is_retired("a8", retired) and n_gpus == 1 and is_gguf:
            recs["STRATA_NATIVE_DENSE_ARENA"] = "1"
        # 10. Two heterogeneous NVIDIA cards: enable KQP CUDA fast kernels (G1).
        if not _is_retired("g1", retired) and n_gpus >= 2 and len(a_set) >= 2:
            recs["STRATA_KQP_CUDA"] = "1"
            recs["STRATA_KQP_CUDA_FAST"] = "1"

    # 11. Windows 32 GB RAM PCs with K / Unsloth GGUF builds: leave 6 GiB headroom instead of 8 (#8820, A9).
    if not _is_retired("a9", retired) and _is_windows(platform) and is_gguf and ram_gib is not None and 28.0 <= ram_gib <= 36.0:
        recs["STRATA_RESIDENT_HEADROOM_GIB"] = "6"

    return {k: v for k, v in recs.items() if k not in existing}


def apply_safe_card_env(cfg: Mapping, env: dict[str, str], **kwargs) -> list[str]:
    """Apply A1 safe defaults in-place onto `env` without overwriting user keys. Returns applied keys."""
    add = safe_card_env(cfg, existing_env=env, **kwargs)
    env.update(add)
    return sorted(add)
