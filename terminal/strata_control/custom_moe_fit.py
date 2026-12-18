"""Metadata-driven 3-tier VRAM / RAM / SSD placement planner for custom MoE + LoRA models.

Unlike the per-family static tables (`inkling_fit.BUILDS`, `hy4_fit.BUILDS`), this planner works for
ANY custom GGUF MoE or dense model and ANY set of attached LoRA adapters by reading bounded tensor
byte totals (`dense_bytes`, `expert_bytes`, `lora_dense_bytes`, `lora_expert_bytes`) and architecture
dimensions directly from GGUF headers.

Tier placement policy (Strata 3-tier MoE + LoRA):
  - Tier 1 (VRAM): dense trunk + KV cache + dense/attention LoRAs + hottest routed experts
    (and routed-expert LoRA slices while VRAM budget permits).
  - Tier 2 (RAM): remaining routed-expert LoRA slices (prioritized ahead of cold base experts so
    SSD-streamed experts never incur a second random NVMe seek) + warm routed experts + DMA ring.
  - Tier 3 (NVMe SSD): cold routed experts streamed on demand via O_DIRECT / FILE_FLAG_NO_BUFFERING
    using Strata's `MoeColdStore` + `ssd_stream_scheduler`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

GIB_TO_GB = 1.073741824
GB = 1e9

VRAM_DRIVER_GB = 1.30            # CUDA/HIP context + runtime + base activation buffers
VRAM_HYBRID_WORKSPACE_GB = 0.85  # pinned DMA ping-pong ring + staging buffers when spilling off VRAM
VRAM_SAFETY_GB = 0.30            # free-VRAM floor kept clear of experts
OS_RESERVE_GB = 4.50             # system RAM kept free for the OS
FREE_RAM_MARGIN_GB = 1.50        # extra headroom beside RAM-resident experts
UMA_RESERVE_GB = 5.00            # unified memory OS + driver reserve
SSD_NEAR_RESIDENT_GB = 5.0       # up to this much on SSD is "near resident" (mostly cold experts)
DEFAULT_CONTEXT = 32768
DEFAULT_COLD_BUDGET_MIB = 1024   # default bounded LRU DMA ring for Tier 3 SSD streaming

KV_BYTES_PER_ELEM = {
    "fp16": 2.0,
    "bf16": 2.0,
    "f16": 2.0,
    "fp8": 1.0,
    "int8": 1.0,
    "q8_0": 1.0,
    "q8": 1.0,
    "q4_0": 0.5625,
    "q4": 0.5625,
}


def kv_bytes_per_token(profile: dict[str, Any], kv_quant: str = "int8") -> float:
    """Estimated KV cache bytes per token across all layers for one sequence slot."""
    layers = int(profile.get("block_count") or 0)
    kv_heads = int(profile.get("head_count_kv") or profile.get("head_count") or 0)
    if layers <= 0 or kv_heads <= 0:
        return 0.0
    key_len = int(profile.get("key_length") or 0)
    if key_len <= 0:
        emb = int(profile.get("embedding_length") or 0)
        heads = int(profile.get("head_count") or kv_heads)
        key_len = (emb // heads) if emb > 0 and heads > 0 else 128
    val_len = int(profile.get("value_length") or key_len)
    bpe = KV_BYTES_PER_ELEM.get(str(kv_quant or "int8").strip().lower(), 1.0)
    return float(layers * kv_heads * (key_len + val_len)) * bpe


def kv_footprint_gb(profile: dict[str, Any], ctx: int = DEFAULT_CONTEXT, kv_quant: str = "int8", parallel: int = 1) -> float:
    """KV cache footprint in GB (10^9 bytes) for `ctx` tokens and `parallel` active slots."""
    tokens = max(512, int(ctx or DEFAULT_CONTEXT))
    slots = max(1, int(parallel or 1))
    return round(kv_bytes_per_token(profile, kv_quant) * tokens * slots / GB, 3)


def lora_footprint(loras: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Sum dense-layer vs routed-expert LoRA weight sizes (GB) across attached adapters."""
    dense_b = 0
    expert_b = 0
    valid_entries: list[dict[str, Any]] = []
    for entry in loras or []:
        if not isinstance(entry, dict):
            continue
        db = entry.get("lora_dense_bytes")
        eb = entry.get("lora_expert_bytes")
        if db is None and eb is None and entry.get("path"):
            p = Path(str(entry["path"]))
            if p.is_file() and p.suffix.lower() == ".gguf":
                from strata_control import gguf_preflight
                info = gguf_preflight.inspect_moe_lora(p)
                db = info["lora_dense_bytes"]
                eb = info["lora_expert_bytes"]
        dense_b += max(0, int(db or 0))
        expert_b += max(0, int(eb or 0))
        valid_entries.append(entry)
    return {
        "dense_gb": round(dense_b / GB, 4),
        "expert_gb": round(expert_b / GB, 4),
        "total_gb": round((dense_b + expert_b) / GB, 4),
        "count": len(valid_entries),
    }


def _round_gb(val: float) -> float:
    return round(max(0.0, float(val)), 3)


def place_custom_3tier(
    profile: dict[str, Any],
    vram_gib: float | None,
    ram_gib: float,
    *,
    ctx: int = DEFAULT_CONTEXT,
    unified: bool = False,
    vision_gb: float = 0.0,
    kv_quant: str = "int8",
    parallel: int = 1,
    loras: list[dict[str, Any]] | None = None,
    vram_budget_gb: float | None = None,
    ram_budget_gb: float | None = None,
    ssd_stream: str = "auto",
    device_mode: str = "auto",
    npu: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Strata's 3-tier (VRAM / RAM / SSD) or NPU / Hybrid-NPU placement for a custom MoE or dense model + LoRAs.

    `profile` is the dict returned by `gguf_preflight.inspect_moe_lora(_shards)` (or equivalent
    fields: `dense_bytes`, `expert_bytes`, `block_count`, `expert_count`, `head_count_kv`, etc.).
    `device_mode`: "auto" | "gpu" | "cpu" | "npu" | "npu-hybrid".
    """
    dense_gb = max(0.0, float(profile.get("dense_bytes") or 0) / GB)
    bodies_gb = max(0.0, float(profile.get("expert_bytes") or 0) / GB)
    if dense_gb == 0.0 and bodies_gb == 0.0 and profile.get("file_bytes"):
        dense_gb = max(0.0, float(profile["file_bytes"]) / GB)

    kv_gb = kv_footprint_gb(profile, ctx=ctx, kv_quant=kv_quant, parallel=parallel)
    lora_info = lora_footprint(loras)
    lora_dense_gb = lora_info["dense_gb"]
    lora_expert_gb = lora_info["expert_gb"]
    vis_gb = max(0.0, float(vision_gb or 0.0))

    layers = max(0, int(profile.get("block_count") or 0))
    experts_per_layer = max(0, int(profile.get("expert_count") or 0))
    total_experts = layers * experts_per_layer
    is_moe = bodies_gb > 0.0 and total_experts > 0

    ram_total_gb = max(0.0, float(ram_gib or 0.0) * GIB_TO_GB)
    if ram_budget_gb is not None:
        ram_cap_gb = max(0.0, min(ram_total_gb, float(ram_budget_gb)))
    else:
        ram_cap_gb = max(0.0, ram_total_gb - OS_RESERVE_GB - FREE_RAM_MARGIN_GB - vis_gb)

    warnings: list[str] = []
    ssd_mode = str(ssd_stream or "auto").strip().lower()
    if ssd_mode not in ("auto", "on", "off"):
        ssd_mode = "auto"
    dev_mode = str(device_mode or "auto").strip().lower()
    if dev_mode not in ("auto", "gpu", "cpu", "npu", "npu-hybrid"):
        dev_mode = "auto"
    npu_provider = str((npu or {}).get("provider") or "openvino")
    npu_gb = 0.0

    # ---- Standalone NPU mode (dense / SLM / fine-tuned model on NPU) --------------------------
    if dev_mode == "npu":
        npu_pool_gb = max(0.0, ram_cap_gb)
        total_need_gb = dense_gb + bodies_gb + kv_gb + lora_dense_gb + lora_expert_gb
        npu_gb = min(npu_pool_gb, total_need_gb)
        vram_gb = 0.0
        ram_gb = 0.0
        ssd_gb = 0.0
        vram_experts_gb = 0.0
        ram_experts_gb = 0.0
        ssd_experts_gb = 0.0
        lora_vram_gb = lora_dense_gb + lora_expert_gb
        lora_ram_gb = 0.0
        lora_ssd_gb = 0.0
        tier_mode = "npu"
        fits = total_need_gb <= npu_pool_gb
        if is_moe:
            warnings.append("MoE models run best in 'npu-hybrid' mode (NPU prefill/dense + 3-tier RAM/SSD routed experts).")
        if not fits:
            warnings.append(f"Model + KV + LoRA ({total_need_gb:.1f} GB) exceeds NPU shared memory budget ({npu_pool_gb:.1f} GB).")

    # ---- Hybrid NPU + 3-Tier RAM/SSD MoE + LoRA mode ------------------------------------------
    elif dev_mode == "npu-hybrid":
        # NPU executes dense trunk + KV prefill + dense/attention LoRAs from shared memory;
        # Tier 2 RAM holds routed-expert LoRAs (pinned first) + warm experts;
        # Tier 3 NVMe SSD streams cold experts via MoeColdStore (O_DIRECT / FILE_FLAG_NO_BUFFERING).
        fixed_npu_gb = dense_gb + kv_gb + lora_dense_gb
        npu_gb = min(ram_cap_gb, fixed_npu_gb)
        rem_ram_gb = max(0.0, ram_cap_gb - fixed_npu_gb)

        lora_exp_ram = min(lora_expert_gb, rem_ram_gb)
        lora_ssd_gb = max(0.0, lora_expert_gb - lora_exp_ram)
        ram_for_bodies = max(0.0, rem_ram_gb - lora_exp_ram)

        ram_experts_gb = min(bodies_gb, ram_for_bodies)
        ssd_experts_gb = max(0.0, bodies_gb - ram_experts_gb)
        ssd_gb = ssd_experts_gb + lora_ssd_gb

        vram_gb = 0.0
        vram_experts_gb = 0.0
        ram_gb = lora_exp_ram + ram_experts_gb
        lora_vram_gb = lora_dense_gb
        lora_ram_gb = lora_exp_ram
        tier_mode = "hybrid_npu_3tier"
        fits = fixed_npu_gb <= ram_cap_gb and (ssd_mode != "off" or ssd_gb <= 0.001)
        if fixed_npu_gb > ram_cap_gb:
            warnings.append(f"Dense trunk + KV + dense LoRA ({fixed_npu_gb:.1f} GB) exceeds usable RAM/NPU pool ({ram_cap_gb:.1f} GB).")

    # ---- Unified memory (Apple Silicon, Strix Halo, DGX Spark) --------------------------------
    elif unified:
        pool_gb = max(0.0, ram_total_gb - UMA_RESERVE_GB - vis_gb)
        if ram_budget_gb is not None:
            pool_gb = min(pool_gb, max(0.0, float(ram_budget_gb)))
        fixed_gb = dense_gb + kv_gb + lora_dense_gb
        avail_for_experts = max(0.0, pool_gb - fixed_gb)

        lora_in_pool = min(lora_expert_gb, avail_for_experts)
        lora_ssd = max(0.0, lora_expert_gb - lora_in_pool)
        avail_for_bodies = max(0.0, avail_for_experts - lora_in_pool)

        bodies_in_pool = min(bodies_gb, avail_for_bodies)
        bodies_ssd = max(0.0, bodies_gb - bodies_in_pool)
        ssd_gb = bodies_ssd + lora_ssd

        vram_experts_gb = bodies_in_pool
        ram_experts_gb = 0.0
        ssd_experts_gb = bodies_ssd
        lora_vram_gb = lora_dense_gb + lora_in_pool
        lora_ram_gb = 0.0
        lora_ssd_gb = lora_ssd
        vram_gb = min(pool_gb, fixed_gb + lora_in_pool + bodies_in_pool)
        ram_gb = 0.0
        tier_mode = "uma_ssd" if ssd_gb > 0.001 else "uma"
        fits = fixed_gb <= pool_gb and (ssd_mode != "off" or ssd_gb <= 0.001)
        if fixed_gb > pool_gb:
            warnings.append(f"Dense trunk + KV + LoRA ({fixed_gb:.1f} GB) exceeds unified memory pool ({pool_gb:.1f} GB).")

    # ---- CPU-only host (no discrete GPU) ------------------------------------------------------
    elif vram_gib is None or float(vram_gib) <= 0.0:
        fixed_gb = dense_gb + kv_gb + lora_dense_gb
        avail_ram = max(0.0, ram_cap_gb - fixed_gb)
        lora_in_ram = min(lora_expert_gb, avail_ram)
        lora_ssd = max(0.0, lora_expert_gb - lora_in_ram)
        avail_for_bodies = max(0.0, avail_ram - lora_in_ram)

        bodies_in_ram = min(bodies_gb, avail_for_bodies)
        bodies_ssd = max(0.0, bodies_gb - bodies_in_ram)
        ssd_gb = bodies_ssd + lora_ssd

        vram_experts_gb = 0.0
        ram_experts_gb = bodies_in_ram
        ssd_experts_gb = bodies_ssd
        lora_vram_gb = 0.0
        lora_ram_gb = lora_dense_gb + lora_in_ram
        lora_ssd_gb = lora_ssd
        vram_gb = 0.0
        ram_gb = fixed_gb + lora_in_ram + bodies_in_ram
        tier_mode = "cpu_ssd" if ssd_gb > 0.001 else "cpu_ram"
        fits = fixed_gb <= ram_cap_gb and (ssd_mode != "off" or ssd_gb <= 0.001)
        if fixed_gb > ram_cap_gb:
            warnings.append(f"Dense trunk + KV + LoRA ({fixed_gb:.1f} GB) exceeds usable RAM ({ram_cap_gb:.1f} GB).")

    # ---- Discrete GPU: 3-tier VRAM -> RAM -> NVMe SSD -----------------------------------------
    else:
        vram_total_gb = max(0.0, float(vram_gib) * GIB_TO_GB)
        if vram_budget_gb is not None:
            vram_cap_gb = max(0.0, min(vram_total_gb, float(vram_budget_gb)))
        else:
            vram_cap_gb = max(0.0, vram_total_gb - VRAM_DRIVER_GB - VRAM_SAFETY_GB)

        # Tier 1 fixed residents: dense trunk + KV + dense/attention LoRAs
        fixed_vram_gb = dense_gb + kv_gb + lora_dense_gb
        all_fit_vram = (fixed_vram_gb + lora_expert_gb + bodies_gb) <= vram_cap_gb

        if all_fit_vram:
            vram_experts_gb = bodies_gb
            ram_experts_gb = 0.0
            ssd_experts_gb = 0.0
            lora_vram_gb = lora_dense_gb + lora_expert_gb
            lora_ram_gb = 0.0
            lora_ssd_gb = 0.0
            vram_gb = fixed_vram_gb + lora_expert_gb + bodies_gb
            ram_gb = 0.0
            ssd_gb = 0.0
            tier_mode = "all_vram"
            fits = True
        else:
            # Reserve hybrid DMA ring workspace in VRAM when experts spill to RAM/SSD
            gpu_usable = max(0.0, vram_cap_gb - VRAM_HYBRID_WORKSPACE_GB)
            gpu_room = max(0.0, gpu_usable - fixed_vram_gb)

            # Policy: prioritize routed-expert LoRAs in VRAM -> RAM ahead of cold base experts
            # so SSD-streamed cold experts never require a second random NVMe seek for LoRA weights.
            lora_exp_vram = min(lora_expert_gb, gpu_room)
            gpu_room_for_bodies = max(0.0, gpu_room - lora_exp_vram)
            vram_experts_gb = min(bodies_gb, gpu_room_for_bodies)

            rem_lora_exp = max(0.0, lora_expert_gb - lora_exp_vram)
            rem_bodies = max(0.0, bodies_gb - vram_experts_gb)

            # Tier 2 (RAM): remaining expert LoRAs first, then warm routed experts
            ram_usable = ram_cap_gb
            if fixed_vram_gb > gpu_usable:
                # Dense trunk + KV did not fit in VRAM; spill excess fixed cost to RAM warning
                warnings.append(
                    f"Dense trunk + KV + dense LoRA ({fixed_vram_gb:.1f} GB) exceeds usable VRAM ({gpu_usable:.1f} GB)."
                )
            lora_exp_ram = min(rem_lora_exp, ram_usable)
            ram_room_for_bodies = max(0.0, ram_usable - lora_exp_ram)
            ram_experts_gb = min(rem_bodies, ram_room_for_bodies)

            # Tier 3 (NVMe SSD): cold routed experts (and any LoRA overflow if RAM exhausted)
            lora_ssd_gb = max(0.0, rem_lora_exp - lora_exp_ram)
            ssd_experts_gb = max(0.0, rem_bodies - ram_experts_gb)
            ssd_gb = ssd_experts_gb + lora_ssd_gb

            lora_vram_gb = lora_dense_gb + lora_exp_vram
            lora_ram_gb = lora_exp_ram
            vram_gb = min(vram_total_gb, fixed_vram_gb + lora_exp_vram + vram_experts_gb)
            ram_gb = lora_exp_ram + ram_experts_gb
            tier_mode = "3tier_ssd" if ssd_gb > 0.001 else "vram_ram"
            fits = fixed_vram_gb <= gpu_usable and (ssd_mode != "off" or ssd_gb <= 0.001)

    if ssd_mode == "off" and ssd_gb > 0.001:
        warnings.append(
            f"Model needs {ssd_gb:.1f} GB of Tier 3 SSD streaming, but --ssd-stream is off."
        )
    if lora_ssd_gb > 0.001:
        warnings.append(
            f"Routed-expert LoRA overflow ({lora_ssd_gb:.2f} GB) spilled to SSD; increase RAM budget for best decode latency."
        )

    # ---- Integer expert slot counts across Tier 1 / Tier 2 / Tier 3 ---------------------------
    if is_moe and bodies_gb > 0.0:
        vram_frac = min(1.0, max(0.0, vram_experts_gb / bodies_gb))
        ram_frac = min(1.0 - vram_frac, max(0.0, ram_experts_gb / bodies_gb))
        vram_experts = int(round(total_experts * vram_frac))
        ram_experts = int(round(total_experts * ram_frac))
        if vram_experts + ram_experts > total_experts:
            ram_experts = max(0, total_experts - vram_experts)
        ssd_experts = max(0, total_experts - vram_experts - ram_experts)
    else:
        vram_experts = ram_experts = ssd_experts = 0

    # ---- Ready-to-pass engine CLI flags for strata-custom-moe / npu_backend -------------------
    use_ssd = (ssd_mode == "on") or (ssd_mode == "auto" and ssd_gb > 0.001)
    engine_args: list[str] = [
        "--max-context", str(int(ctx or DEFAULT_CONTEXT)),
        "--kv", str(kv_quant or "int8"),
    ]
    if dev_mode == "npu":
        engine_args += ["--device", "npu", "--npu-provider", npu_provider]
    elif dev_mode == "npu-hybrid":
        engine_args += ["--npu-provider", npu_provider, "--npu-offload", "dense,prefill,lora"]
    if is_moe and dev_mode != "npu":
        engine_args += [
            "--vram-experts", str(vram_experts),
            "--ram-experts", str(ram_experts),
            "--ssd-stream", "on" if use_ssd else "off",
        ]
        if use_ssd:
            cold_mib = min(DEFAULT_COLD_BUDGET_MIB, max(256, int(max(1.0, ram_cap_gb) * 128)))
            engine_args += ["--cold-budget-mib", str(cold_mib)]
    for entry in loras or []:
        if isinstance(entry, dict) and entry.get("path"):
            scale = float(entry.get("scale", 1.0))
            engine_args += ["--lora", f"{entry['path']}:{scale:g}"]

    return {
        "vram_gb": _round_gb(vram_gb),
        "npu_gb": _round_gb(npu_gb),
        "ram_gb": _round_gb(ram_gb),
        "ssd_gb": _round_gb(ssd_gb),
        "vram_experts_gb": _round_gb(vram_experts_gb),
        "ram_experts_gb": _round_gb(ram_experts_gb),
        "ssd_experts_gb": _round_gb(ssd_experts_gb),
        "vram_experts": vram_experts,
        "ram_experts": ram_experts,
        "ssd_experts": ssd_experts,
        "total_experts": total_experts,
        "dense_gb": _round_gb(dense_gb),
        "kv_gb": _round_gb(kv_gb),
        "lora_dense_gb": _round_gb(lora_dense_gb),
        "lora_expert_gb": _round_gb(lora_expert_gb),
        "lora_vram_gb": _round_gb(lora_vram_gb),
        "lora_ram_gb": _round_gb(lora_ram_gb),
        "lora_ssd_gb": _round_gb(lora_ssd_gb),
        "lora_count": lora_info["count"],
        "tier_mode": tier_mode,
        "npu_provider": npu_provider if dev_mode in ("npu", "npu-hybrid") else None,
        "is_moe": is_moe,
        "fits": fits,
        "near_resident": 0.001 < ssd_gb <= SSD_NEAR_RESIDENT_GB,
        "warnings": warnings,
        "engine_args": engine_args,
    }
