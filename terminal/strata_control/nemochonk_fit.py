"""Where NemoChonk-Nano-95B-A7B's memory goes on this PC, and the engine arguments that follow: the rule of the launcher, of setup and of the model lists.

Two layers, one module:

1. THE PR #10138 API (`plan_nemochonk`, `asymmetric_pair`, the constants), kept with its names and its output keys, so the community engine's runner, tests and run configs read the same: a 1-card
   plan (`--gpus 1 --gpu-ids N`), an asymmetric pair on the Peer-Direct route (`--peer-device`, `--peer-direct 1`) and a symmetric pair as a pipeline split (`--gpus 2`).  `build=` (Ultra / Compact)
   makes it size the host-RAM need of our `.strata` packs instead of the 63 GiB MXFP4 checkpoint.
2. OUR PACK RULES (`plan`, `launch_plan`, `recommend`): Ultra 47.22 GiB / Compact 35.53 GiB, the experts on the card, in RAM, or read from the SSD, from an 8 GB card up; the honest words for it.

The engine flags are the ones `strata-nemochonk` really parses (engine/src/nemochonk/nc_main.cpp of PR #10138, head df9fc1cb54): --ctx --chunk --kv bf16|q8_0|q4_0 --promote --elastic --kv-init --lookup
--mtp 0|1 --mtp-dir/--mtp-gguf FILE --mtp-depth --mmproj --expert-profile --vram-reserve-gb --vram-experts-gb --cpu-threads --gpus --gpu-ids --peer-device --peer-direct.  A flag a person or a plan
wants that the engine does not parse yet lives in ENGINE_FLAGS with the value None: it is NEVER written (a start with a flag the engine refuses is a failed start).  nc-cuda's engine fills them in
(tier, slots, kv_host, dmtp5, tokenizer, gpu_plan) with one edit here.

The memory numbers come from the pack's own plan code (nemochonk_file.cpp compute_dry_run_gpu_plan) and architecture doc: trunk 4.95 GiB; GDP state 15.09 MiB; DMTP5 300 MiB; scratch 256 MiB; driver
headroom 256 MiB; the experts that miss the card go to pinned RAM (the free RAM less the Computer use reserve: 2 GiB, or a fifth of the RAM, or the person's own number; nemochonk_family.RAM_RESERVE_*), the rest is read from the SSD.  Each of the eight DSA layers stores two 256-wide rows and a 128-wide BF16 indexer key per token. KV_LAYER_BYTES below follows nc_kv_row_bytes. These are
ESTIMATES: the engine's own word wins where it can give one (merge_engine_plan).  Nothing here is a speed figure.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from strata_control import nemochonk_family as F

GIB = 2 ** 30
DEFAULT_CONTEXT = F.DEFAULT_CONTEXT
MAX_CONTEXT = F.MAX_CONTEXT
CONTEXTS = F.CONTEXTS
DEFAULT_MTP_DEPTH = 2               # PR #10138: its tests and its runner write 2 (the engine's own default is 3)

# ---- PR #10138's host-RAM model of the 63 GiB MXFP4 checkpoint (docs/benchmarks/2026-12-17-nemochonk-nano-95b-rtx3090-pl280w.md) ----
DENSE_PLUS_KV_GIB = 8.6
MODEL_TOTAL_GIB = 63.33
HOST_EXPERTS_BASE_GIB = 51.9
MTP_HOST_RAM_GIB = 1.6
PEER_RESERVE_GIB = 2.0
PEER_DIRECT_MIN_RAM_GIB = 8.0

# ---- our pack's numbers ----
TRUNK_GIB = 4.95                    # architecture doc, section 12
SECTION2_GIB = 0.10                 # lookahead / draft screening head: 51 MiB L2 head + ids + small tables
CTX_OVERHEAD_GIB = 0.78             # ncx_main.cu: CUDA/HIP context + cuBLAS + loaded kernel modules (calibrated)
GDP_SLOT_GIB = F.GDP_STATE_MIB_PER_SLOT / 1024.0
GDP_BASE_GIB = 0.03                 # ncx_main.cu: 32 GDP layers FP32 state + conv (~30 MiB) when not drafting
GDP_HIST_GIB = 0.21                 # ncx_main.cu: 8-slot verify history allocated when drafting (--dmtp5)
GDP_STATE_GIB = 0.24                # GDP_BASE_GIB + GDP_HIST_GIB (32 GDP layers state + conv + 8-slot verify history)
DMTP5_VRAM_GIB = 0.35               # Fast Partial-MTP (0.31-0.34 GiB real VRAM footprint across ncx/ncsy/metal)
ACT_SCRATCH_GIB = 0.25              # legacy constant kept for callers; plan() uses scratch_gib(card_gib) matching ncx_main.cu
MIN_POOL_GIB = 0.08                 # ncx_main.cu: at least 24 expert pool slots (~3.2 MiB max slab)
ELASTIC_KV_INIT_CTX = 16_384        # ncx CUDA elastic KV + VMM shrinkable pool: initial 16K KV allocation grows on demand up to --ctx
#: No reserve of ours beside the Computer use rule (nemochonk_family.RAM_RESERVE_*): the video memory a card keeps free of experts is the ENGINE's own driver margin (ncx NCX_RESERVE_GIB 0.375, on every
#: card), the RAM kept free is the profile's (2 GiB, or a fifth of the RAM; the person's own number wins), and a pool shared with the system (Strix Halo, DGX Spark, a Mac) is the free RAM less that same RAM
#: reserve.  Earlier numbers (6 GiB for the system, 45 % of the RAM as the pinned roof, 75 % of a Mac as the pool, 8 GiB on a shared-memory PC, 0.5 GiB for experts, 0.25 GiB headroom) are gone.
SECOND_CARD_RESERVE_GIB = F.ENGINE_VRAM_MARGIN_GIB     # the engine's margin, per card
# nc_kv_row_bytes stores two 256-wide rows in 32-element blocks with a
# half scale. The 128-wide indexer key always stays BF16.
KV_LAYER_BYTES = {fmt: 2 * (256 // 32) * block + 128 * 2
                  for fmt, block in (("bf16", 64), ("q8_0", 34), ("q4_0", 18))}
KV_LAYER_BYTES["fp8"] = 2 * (256 + 4) + 128 * 2  # two E4M3 rows, two FP32 scales and the BF16 index key
DSA_LAYERS = 8
SMALL_CARD_GIB = 11.5               # a card under this starts without the drafter unless asked: 12 GB cards like RTX 5070 report 11.94 GiB (P04)
ELASTIC_ABOVE_CTX = 262_144
MIN_CONTEXT = 4096
VISION_SLACK_GIB = 1.0                # a 24 GB card shows 23.5 to 23.99 GiB: it is a 24 GB card for the picture rule
SSD_NOTICE_GIB = 0.5                # less than this much read from the SSD is page cache, not a tier of its own
#: ncx counts the experts in VRAM by slots ((nslots - nscratch) / experts, ncx_main.cu g_serve_spec), which comes out lower than this plan's byte share: live 0.2.35 engine vs this plan,
#: RTX 5090 Compact drafting 52 vs 61.9 %, Ultra drafting 39 vs 44.7 %, Compact plain 60 vs 70.5 %, RTX 3090 Compact plain 37 vs 43.5 % (0.84-0.87).  The 40 % gates read the plan through it.
ENGINE_RESIDENT_FACTOR = 0.85
MIN_RAM_GIB = 16
RECOMMEND_SSD_GIB = 0.5              # Ultra is recommended only when essentially no experts spill to SSD (avoiding SSD thrashing on 32-48 GB systems)
RECOMMEND_RAM_MARGIN_GIB = 6.0       # free RAM headroom left after Ultra's host-RAM footprint (OS, desktop, browser, file cache)
MAX_GPUS = 2                        # --gpus 1 or 2 (nc_main.cpp)

MODE_OF = {"vram": "A", "hybrid": "B", "nvme": "C"}
MODE_WORDS = {"vram": "fits in video memory", "hybrid": "the hot experts in video memory, the rest in RAM", "nvme": "part read from the SSD (slow)"}

#: THE one place the engine's spellings live.  A value of None = the engine does not parse it yet: it is never written.
ENGINE_FLAGS = {
    "ctx": "--ctx", "chunk": "--chunk", "kv": "--kv", "promote": "--promote", "elastic": "--elastic", "kv_init": "--kv-init", "lookup": "--lookup",
    "mtp": "--mtp", "mtp_depth": "--mtp-depth", "mtp_file": "--mtp-dir", "mtp_gguf": "--mtp-gguf", "mmproj": "--mmproj", "expert_profile": "--expert-profile",
    "vram_reserve": "--vram-reserve-gb", "vram_experts": "--vram-experts-gb", "cpu_threads": "--cpu-threads",
    "gpus": "--gpus", "gpu_ids": "--gpu-ids", "peer_device": "--peer-device", "peer_direct": "--peer-direct",
    # the pack engine's flags (nemochonk_main.cpp) that the community engine does not parse: set one to its spelling once nc-cuda's engine takes it
    "vision_device": None, "tier": None, "slots": None, "kv_host": None, "ep": None, "dmtp5": None, "tokenizer": None, "script_filter": None, "gpu_plan": None,
}


def _cc_tuple(gpu: dict) -> tuple[int, int]:
    cc = str(gpu.get("compute_cap") or gpu.get("cc") or "")
    if "." in cc:
        parts = cc.split(".", 1)
        try:
            return (int(parts[0]), int(parts[1]))
        except ValueError:
            pass
    sm = gpu.get("sm") or gpu.get("sm_version") or gpu.get("arch") or 0
    try:
        sm_i = int(sm)
        return (sm_i // 10, sm_i % 10) if sm_i >= 10 else (0, 0)
    except (TypeError, ValueError):
        return (0, 0)


def _total_vram_gib(gpu: dict | None) -> float | None:
    """Physical total VRAM (GiB) of `gpu`, preferring `total_vram_gb` over free-adjusted `vram_gb` (P04)."""
    if not isinstance(gpu, dict):
        return None
    for k in ("total_vram_gb", "vram_gb", "vram_gib", "memory_gb", "gb"):
        v = gpu.get(k)
        if v is not None:
            try:
                f = float(v)
                if f > 0:
                    return f
            except (TypeError, ValueError):
                pass
    mb = gpu.get("vram_mib") or gpu.get("memory_mib") or 0
    try:
        f = float(mb) / 1024.0
        return f if f > 0 else None
    except (TypeError, ValueError):
        return None


def _vram_gib(gpu: dict) -> float:
    for k in ("vram_gb", "vram_gib", "memory_gb", "gb"):
        v = gpu.get(k)
        if v is not None:
            try:
                return float(v)
            except (TypeError, ValueError):
                pass
    mb = gpu.get("vram_mib") or gpu.get("memory_mib") or 0
    try:
        return float(mb) / 1024.0
    except (TypeError, ValueError):
        return 0.0


def asymmetric_pair(gpus: list[dict]) -> dict | None:
    """Detect whether a 2-GPU CUDA pair is asymmetric (e.g. RTX 5080 + RTX 4060 Ti).
    Returns {primary, peer, reason} with the stronger GPU as primary, or None when symmetric."""
    if len(gpus) != 2:
        return None
    g0, g1 = gpus[0], gpus[1]
    id0 = int(g0.get("index", 0))
    id1 = int(g1.get("index", 1))
    cc0, cc1 = _cc_tuple(g0), _cc_tuple(g1)
    v0, v1 = _vram_gib(g0), _vram_gib(g1)
    bw0 = float(g0.get("bw_gbps") or 0.0)
    bw1 = float(g1.get("bw_gbps") or 0.0)

    vram_diff = abs(v0 - v1) > 0.15 * max(v0, v1, 1.0)
    cc_diff = (cc0 != (0, 0) and cc1 != (0, 0) and cc0 != cc1)
    bw_diff = (bw0 > 0 and bw1 > 0 and abs(bw0 - bw1) > 0.25 * max(bw0, bw1))
    if not (vram_diff or cc_diff or bw_diff):
        return None

    score0 = (cc0[0] * 100 + cc0[1], v0, bw0)
    score1 = (cc1[0] * 100 + cc1[1], v1, bw1)
    primary, peer = (id0, id1) if score0 >= score1 else (id1, id0)
    return {
        "primary": primary,
        "peer": peer,
        "reason": "asymmetric compute/VRAM/bandwidth pair; keeping dense/GDP/DSA on primary and MoE tier on peer",
    }


#: The flags of `ncx` (nc-cuda's runtime that loads OUR `.strata` packs: engine/src/nemochonk/ncx/ncx_main.cu, `ncx serve --model PACK ...`, nc/cuda 5c9afea826).  A pack start is
#:   --model PACK --ctx N   [--vision VISIONPACK --vision-mode cpu|gpu]   [--dmtp5 FILE]   [--peer-device N]   [--vram-gib X] [--ram-gib Y] [--cpu-experts N]
#: ncx plans the tiers, the KV and the experts by itself and ignores unknown flags silently, so NOTHING else is written (no --tier / --promote / --elastic / --gpus / --mtp* / --mmproj);
#: `--prefix-cache 1` is its default and is left out.  The PR #10138 engine (ENGINE_FLAGS above) loads community GGUF / safetensors models; a pack never gets its flags.
PACK_ENGINE_FLAGS = {"model": "--model", "ctx": "--ctx", "kv": "--kv", "vision": "--vision", "vision_mode": "--vision-mode", "dmtp5": "--dmtp5", "peer_device": "--peer-device", "peer_auto": "--peer-auto",
                     "peer_pool": "--peer-pool", "vram_gib": "--vram-gib", "vram_gib1": "--vram-gib1", "ram_gib": "--ram-gib", "cpu_experts": "--cpu-experts", "prefix_cache": "--prefix-cache",
                     "kv_resident": "--kv-resident", "kv_grow": "--kv-grow", "no_kv_grow": "--no-kv-grow"}
#: both sets, keyed by the kind of model file the start is for
ENGINE_FLAGS_BY_KIND = {"gguf": ENGINE_FLAGS, "pack": PACK_ENGINE_FLAGS}


def auto_kv_resident_cells(vram_gib: float | None, ctx: int, *, unified: bool = False, kv_grow: bool | None = None,
                           backend: str = "cuda", explicit: int | None = None, kv: str | None = None) -> int | None:
    """Compute --kv-resident cells for NemoChonk ncx using the SAME single source of truth as ncx_kv_stream.hpp:
    - Explicit value always wins (0 = off, >0 = resident cells).
    - Never overrides explicit --kv-grow or UMA/Metal.
    - Engages OOTB only when full DSA KV (8 layers: K + V + 256 B BF16 indexer key) would consume >= 18% of
      discrete VRAM (or >= 1.25 GiB on <= 8.5 GiB cards) at >= 128K context, choosing 8192 cells on <= 12.5 GiB
      and 16384 cells above. Keeps 12-24 GB cards at 128K and 16-24 GB cards at 256K on full-VRAM / elastic VMM KV
      (#12307, #12280, #12313)."""
    if explicit is not None:
        return max(0, int(explicit))
    if unified or kv_grow is True or str(backend or "").strip().lower() == "metal" or vram_gib is None:
        return None
    v = float(vram_gib)
    c = int(ctx or F.DEFAULT_CONTEXT)
    if c < 131072 or v <= 0.0:
        return None
    kv_l = str(kv or "bf16").strip().lower()
    row_tot = 4352 if kv_l in ("q4_0", "q4", "int4") else (
        6144 if kv_l in ("fp8", "e4m3") else (
            6400 if kv_l in ("q8_0", "q8", "int8") else 10240
        )
    )
    full_kv_gib = (c * row_tot) / float(1 << 30)
    # #12530: 10-12 GB cards (9.0 <= v <= 12.5) at 256K (2.5 GiB) keep elastic/full VRAM KV (0.28 threshold)
    # to avoid -36% decode regression on RTX 3080 10 GB / 12 GB cards, while <=8.5 GB engages at >=1.25 GiB (128K+)
    # and >12.5 GB keeps the 0.18 threshold (24 GB @ 512K -> 16384, 32 GB @ 1M -> 16384).
    if v <= 8.5:
        vram_tight = full_kv_gib >= 1.25
    elif v <= 12.5:
        vram_tight = full_kv_gib >= 0.28 * v
    else:
        vram_tight = full_kv_gib >= 0.18 * v
    if not vram_tight:
        return None
    cells = 8192 if v <= 12.5 else 16384
    return min(c, cells) if cells < c else None


def metal_lazy_kv_cells(pool_gib: float, ctx: int, *, kv_resident: int | None = None, kv_grow: bool | None = None,
                        need_full_gib: float = 0.0) -> int | None:
    """Mirror `nc_engine.mm:plan_kv_mode` bounded lazy KV allocation on Apple Silicon Metal:
    - Explicit `--kv-resident N` (>0) or `--kv-grow` engages bounded startup KV.
    - Explicit `--kv-resident 0` (without `--kv-grow`) or `--no-kv-grow` forces full static KV.
    - Auto OOTB engages lazy KV at >= 128K context or when full static KV exceeds 85% of the UMA pool
      (8192 cells when pool < 64 GiB, 16384 cells above; 4096 when tight and ctx <= 16384)."""
    c = int(ctx or F.DEFAULT_CONTEXT)
    if c <= 4096:
        return None
    if kv_resident is not None:
        kr = max(0, int(kv_resident))
        if kr == 0:
            return 4096 if kv_grow is True else None
        rounded = (kr + 255) & ~255
        cells = min(c, max(4096, rounded))
        return cells if cells < c else None
    if kv_grow is True:
        return 4096
    if kv_grow is False:
        return None
    tight_full = pool_gib > 0.0 and need_full_gib > 0.85 * pool_gib
    if c >= 131_072 or tight_full:
        cells = 8192 if (pool_gib > 0.0 and pool_gib < 64.0) else 16384
        if tight_full and c <= 16384:
            cells = 4096
        cells = min(c, max(4096, cells))
        return cells if cells < c else None
    return None


def engine_flags(model_path=None, kind: str | None = None) -> dict:
    """The flag set of a start: `pack` for our `.strata` packs and GSQ-RCO `.gguf` builds (unified `ncx` runtime), else `gguf` (the PR engine: community GGUF and the original safetensors folder)."""
    k = kind or ("pack" if (F.is_ncx_model_path(model_path) or str(model_path or "").lower().endswith(".strata")) else "gguf")
    return ENGINE_FLAGS_BY_KIND[k]


def pack_kv(kv: str | None) -> str | None:
    """Omit automatic selection. Explicit BF16 prevents ncx from switching under pressure."""
    return {"bf16": "bf16", "int8": "q8_0", "q8": "q8_0", "q8_0": "q8_0", "int4": "q4_0", "q4": "q4_0", "q4_0": "q4_0", "fp8": "fp8", "e4m3": "fp8"}.get(str(kv or "").strip().lower())


def pack_args(ctx: int, *, vision_path=None, vision_device: str | None = None, dmtp5_path=None, peer_device=None, peer_pool: bool = False, vram_gib=None, vram_gib1=None, ram_gib=None, cpu_experts=None,
              kv_resident: int | None = None, kv_grow: bool | None = None, kv: str | None = None) -> list[str]:
    """The arguments of a pack start (PACK_ENGINE_FLAGS), in this order; each optional one only when it is given."""
    f = PACK_ENGINE_FLAGS
    a = [f["ctx"], str(int(ctx))]
    kv_norm = pack_kv(kv)
    if kv_norm:
        a += [f["kv"], kv_norm]
    if vision_path:
        a += [f["vision"], str(vision_path)]
        if vision_device in ("cpu", "gpu"):
            a += [f["vision_mode"], vision_device]
    if dmtp5_path:
        a += [f["dmtp5"], str(dmtp5_path)]
    if peer_device is not None:
        a += [f["peer_device"], str(int(peer_device))]
    if peer_pool:
        a += [f["peer_pool"]]
    if vram_gib:
        a += [f["vram_gib"], f"{float(vram_gib):g}"]
    if vram_gib1:
        a += [f["vram_gib1"], f"{float(vram_gib1):g}"]
    if ram_gib is not None and float(ram_gib) >= 0:
        a += [f["ram_gib"], f"{float(ram_gib):g}"]
    if cpu_experts:
        a += [f["cpu_experts"], str(int(cpu_experts))]
    if kv_resident is not None:
        a += [f["kv_resident"], str(int(kv_resident))]
    if kv_grow is True:
        a.append(f["kv_grow"])
    elif kv_grow is False:
        a.append(f["no_kv_grow"])
    return a


def _flag(name: str):
    return ENGINE_FLAGS.get(name)


def plan_nemochonk(
    gpus: list[dict],
    ram_gb: float = 64.0,
    *,
    ctx: int = DEFAULT_CONTEXT,
    mtp: bool = True,
    mtp_depth: int = DEFAULT_MTP_DEPTH,
    promote: int = 3,
    gguf: bool = False,
    gguf_has_mtp: bool = False,
    lookup: int = 0,
    elastic: bool = False,
    expert_profile: str | None = None,
    mtp_gguf: str | None = None,
    mmproj: str | None = None,
    build: str | None = None,
    kv: str | None = None,
    vram_reserve_gb: float | None = None,
    vram_experts_gb: float | None = None,
    cpu_threads: int | None = None,
) -> dict:
    """Build recommended `strata-nemochonk` launch plan & CLI args for the detected hardware (PR #10138's function; `build` Ultra / Compact sizes the host-RAM need of our packs, `kv` and the budgets
    add `--kv`, `--vram-reserve-gb`, `--vram-experts-gb`, `--cpu-threads`).  `mtp_gguf` is the file that supplies the MTP head: a GGUF (`--mtp-gguf`) or our DMTP5 pack shard (`--mtp-dir`)."""
    asym = asymmetric_pair(gpus)
    pack = build in F.ALL_MODEL_FILES
    use_mtp = bool(mtp and (not gguf or gguf_has_mtp or mtp_gguf))
    if pack and mtp and not mtp_gguf:
        use_mtp = False                                  # our pack's head is the DMTP5 shard: no file, no drafter
    args: list[str] = [_flag("ctx"), str(ctx), _flag("promote"), str(promote)]
    if use_mtp:
        args += [_flag("mtp"), "1", _flag("mtp_depth"), str(mtp_depth)]
        if mtp_gguf:
            args += [(_flag("mtp_gguf") if str(mtp_gguf).lower().endswith(".gguf") else _flag("mtp_file")), str(mtp_gguf)]
    elif not pack:
        args += [_flag("mtp"), "0"]                      # PR #10138's plan, as it was; our packs write no --mtp flag unless drafting is opted in (the engine's own default is off)
    if kv and kv != F.DEFAULT_KV and kv in F.KV_FORMATS:
        args += [_flag("kv"), kv]
    if lookup and lookup > 0:
        args += [_flag("lookup"), str(int(lookup))]
    if elastic:
        args += [_flag("elastic"), "1"]
    if expert_profile:
        args += [_flag("expert_profile"), str(expert_profile)]
    if mmproj:
        args += [_flag("mmproj"), str(mmproj)]
    if vram_reserve_gb is not None:
        args += [_flag("vram_reserve"), f"{float(vram_reserve_gb):g}"]
    if vram_experts_gb is not None:
        args += [_flag("vram_experts"), f"{float(vram_experts_gb):g}"]
    if cpu_threads:
        args += [_flag("cpu_threads"), str(int(cpu_threads))]

    mtp_extra = MTP_HOST_RAM_GIB if use_mtp else 0.0
    host_base = (experts_gib(build) if pack else HOST_EXPERTS_BASE_GIB)
    if asym is not None:
        mode = "peer_direct"
        args = [_flag("gpus"), "1", _flag("gpu_ids"), str(asym["primary"]), _flag("peer_device"), str(asym["peer"]), _flag("peer_direct"), "1", *args]
        note = f"Asymmetric dual-GPU: primary={asym['primary']}, peer={asym['peer']} (direct PCIe signal)"
        peer_gpu = next((g for g in gpus if int(g.get("index", -1)) == asym["peer"]), gpus[1])
        peer_offload = max(0.0, _vram_gib(peer_gpu) - PEER_RESERVE_GIB)
        est_ram_needed = max(PEER_DIRECT_MIN_RAM_GIB, host_base + mtp_extra - peer_offload)
    elif len(gpus) >= 2:
        mode = "split_pipeline"
        ids = ",".join(str(int(g.get("index", i))) for i, g in enumerate(gpus[:2]))
        args = [_flag("gpus"), "2", _flag("gpu_ids"), ids, *args]
        note = "Symmetric dual-GPU pipeline split"
        est_ram_needed = host_base + mtp_extra
    else:
        mode = "single_gpu"
        gid = str(int(gpus[0].get("index", 0))) if gpus else "0"
        args = [_flag("gpus"), "1", _flag("gpu_ids"), gid, *args]
        note = "Single-GPU + Host RAM MoE overlap"
        est_ram_needed = host_base + mtp_extra

    return {
        "mode": mode,
        "args": args,
        "ctx": ctx,
        "mtp": use_mtp,
        "promote": promote,
        "ram_needed_gb": round(est_ram_needed, 1),
        "ram_ok": ram_gb >= est_ram_needed * 0.9,
        "note": note,
    }


#: The flags the Metal engine really parses (nc/metal nc_engine.mm main()): --model PACK, --ctx N, --serve (serve puts it first), --spec-pack DMTP5,
#: --vision PACK, --vision-mode cpu|auto, --no-vision, --kv-resident N, --kv-grow, --no-kv-grow, and the developer ones (--eos, --no-mps, --no-mpp, --no-pipe, --metallib FILE).
METAL_ENGINE_FLAGS = {
    "model": "--model", "ctx": "--ctx", "eos": "--eos", "metallib": "--metallib", "dmtp5": "--spec-pack",
    "vision": "--vision", "vision_mode": "--vision-mode", "no_vision": "--no-vision",
    "kv_resident": "--kv-resident", "kv_grow": "--kv-grow", "no_kv_grow": "--no-kv-grow",
}


def metal_args(ctx: int, dmtp5_path=None, vision_path=None, vision_mode: str | None = None, *, no_vision: bool = False) -> list[str]:
    out = [METAL_ENGINE_FLAGS["ctx"], str(int(ctx))]
    if dmtp5_path:
        out += [METAL_ENGINE_FLAGS["dmtp5"], str(dmtp5_path)]
    if vision_path:
        out += [METAL_ENGINE_FLAGS["vision"], str(vision_path)]
        if vision_mode in ("cpu", "gpu"):
            out += [METAL_ENGINE_FLAGS["vision_mode"], vision_mode]
    elif no_vision:
        out.append(METAL_ENGINE_FLAGS["no_vision"])
    return out


def dmtp5_wanted_metal(choice) -> bool:
    """Drafting on a Mac: `on` / `off` win; nothing said (or `auto`) is ON (nemochonk_family.DEFAULT_DMTP5_METAL)."""
    word = str(choice or "").strip().lower()
    if word in ("on", "true", "1", "yes", "mtp"):
        return True
    if word in ("off", "false", "0", "no"):
        return False
    return bool(F.DEFAULT_DMTP5_METAL)


# =========================================================================================================== our pack rules

def trunk_gib(build: str | None = None) -> float:
    """VRAM trunk footprint of a build: compact ~2.36–2.56 GiB for GSQ-RCO GGUF builds, 4.95 GiB for .strata packs."""
    if build and build in F.GSQRCO_LAYOUT:
        return float(F.GSQRCO_LAYOUT[build]["trunk_gib"])
    return TRUNK_GIB


def section2_gib(build: str | None = None) -> float:
    """Section 2 lookahead head VRAM footprint: 0.0 for GSQ-RCO GGUF builds, 0.10 GiB for .strata packs."""
    if build and build in F.GSQRCO_LAYOUT:
        return 0.0
    return SECTION2_GIB


def embd_ram_gib(build: str | None = None) -> float:
    """Host-RAM token embedding table footprint: 1.50 GiB for GSQ-RCO GGUF builds (resident in RAM), 0.0 for .strata packs."""
    if build and build in F.GSQRCO_LAYOUT:
        return float(F.GSQRCO_LAYOUT[build]["embd_ram_gib"])
    return 0.0


def experts_gib(build: str) -> float:
    """The routed experts of a build (exact Section 4 byte total for .strata packs, verified GSQ-RCO MoE size, or file size less trunk and Section 2): 28 layers x 512 experts."""
    if build in F.GSQRCO_LAYOUT:
        return float(F.GSQRCO_LAYOUT[build]["experts_gib"])
    if build in F.EXPERT_BYTES:
        return F.EXPERT_BYTES[build] / GIB
    return max(0.0, F.ALL_FILES[F.build_file(build)][0] / GIB - TRUNK_GIB - SECTION2_GIB)


def memory_gb(build: str) -> float:
    """The whole pack / GGUF in GB (what the model lists call the memory the model wants)."""
    return F.ALL_FILES[F.build_file(build)][0] / 1e9


def kv_gib(ctx: int, kv: str = F.DEFAULT_KV, dmtp5: bool = True) -> float:
    layers = DSA_LAYERS + (1 if dmtp5 else 0)
    return layers * KV_LAYER_BYTES.get(kv, KV_LAYER_BYTES["bf16"]) * int(ctx) / GIB


def scratch_gib(card_gib: float | None = None) -> float:
    """Activation + GEMM + dequant scratch by card size, matching ncx_arch.hpp compact 8 GB workspace (7.41 GiB total at 128K), 12 GB, and >=16 GB cards."""
    if card_gib is not None and float(card_gib) <= 8.5:
        return 0.30
    if card_gib is not None and float(card_gib) <= 12.5:
        return 0.55
    return 0.85


def fixed_gib(slots: int = 1, dmtp5: bool = True, card_gib: float | None = None, *, cpu_only: bool = False, build: str | None = None) -> float:
    """VRAM that does not depend on where the experts are or on the context: CUDA/HIP context overhead, trunk, Section 2, GDP state (+ verify history when drafting), DMTP5, and card-sized scratch
    (aligned with ncx_main.cu Engine::plan; the engine's own driver margin, F.ENGINE_VRAM_MARGIN_GIB, is taken off the card separately)."""
    ctx_oh = 0.0 if cpu_only else CTX_OVERHEAD_GIB
    gdp = (GDP_STATE_GIB if dmtp5 else GDP_BASE_GIB) * max(1, int(slots))
    return ctx_oh + trunk_gib(build) + section2_gib(build) + gdp + (DMTP5_VRAM_GIB if dmtp5 else 0.0) + scratch_gib(card_gib)


def dmtp5_word(choice) -> str | None:
    """"on" / "off" for a drafting choice the person made, None for nothing said (or `auto`)."""
    word = str(choice or "").strip().lower()
    if word in ("on", "true", "1", "yes", "mtp"):
        return "on"
    if word in ("off", "false", "0", "no"):
        return "off"
    return None


def drafts_here(backend: str | None, card: dict | None = None, unified: bool = False) -> bool:
    """Can a start on this backend / card draft with DMTP-5 at all: Metal, CUDA, HIP, and SYCL on supported classes (nemochonk_family.draft_arch); a card that is not known (None) is taken at the person's word."""
    b = str(backend or "cuda").strip().lower()
    if b == "metal":
        return True
    if b not in F.DRAFT_DEFAULT_BACKENDS and b != "rocm":
        return False
    if not isinstance(card, dict) or not (card.get("name") or card.get("arch")):
        return True
    return F.draft_arch(card, b) is not None


def dmtp5_wanted(choice, vram_gib: float | None = None, unified: bool = False, backend: str | None = "cuda", card: dict | None = None) -> bool:
    """Is the DMTP5 drafter in this start: `off` always wins; `on` wins where the card drafts at all (drafts_here); nothing said (or `auto`) is the family default
    (nemochonk_family.default_dmtp5: all verified Fast Partial-MTP winning classes including unified GB10/Strix Halo and SYCL B70; discrete cards under 12 GiB stay off by default)."""
    word = dmtp5_word(choice)
    if word == "off":
        return False
    if word == "on":
        return drafts_here(backend, card, unified)
    if not unified and not (vram_gib and float(vram_gib) >= SMALL_CARD_GIB):
        return False                                  # a discrete card under 12 GiB and a PC with no card never draft by default
    return F.default_dmtp5(backend, card, unified, vram_gib=vram_gib)


def vision_device(choice=None, vram_gib: float | None = None, unified: bool = False, env=None, *, build: str | None = None) -> str:
    """"cpu" or "gpu": where the picture encoder (the Vision shard) runs.  The person's word wins (`--vision gpu|cpu`, `--vision-mode gpu|cpu`, then STRATA_NEMOCHONK_VISION_DEVICE);
    with none: unified-memory PCs (Strix Halo, DGX Spark, Mac) and ALL discrete GPUs default to gpu via v0.2.47 Dynamic Elastic Vision (0.00 GiB idle VRAM, automatic CPU fallback on tight OOM);
    only GPU-less CPU-only PCs default to cpu."""
    import os
    word = str(choice or "").strip().lower()
    if word not in ("cpu", "gpu"):
        word = str((env if env is not None else os.environ).get(F.VISION_DEVICE_ENV) or "").strip().lower()
    if word in ("cpu", "gpu"):
        return word
    if unified:
        return "gpu"
    min_gib = F.GSQRCO_VISION_GPU_MIN_GIB if F.is_gsqrco_build(build) else F.VISION_GPU_MIN_GIB
    return "gpu" if vram_gib and float(vram_gib) + VISION_SLACK_GIB >= min_gib else "cpu"


def vision_words(device: str, vision: bool = True) -> str:
    """The plan line about pictures."""
    if not vision:
        return "pictures are off"
    gib = F.gib_of(F.VISION_FILE)
    return (f"pictures are read on the processor ({gib:.2f} GiB of RAM)" if device == "cpu" else f"pictures are read on the card ({gib:.2f} GiB of video memory)")


def pick_cards(cards, unified: bool = False) -> list[float]:
    """The cards the engine uses, the biggest first: one, or the two biggest (the engine takes `--gpus 1` or `2`)."""
    sizes = sorted((float(c) for c in (cards or []) if c and float(c) > 0), reverse=True)
    if unified:
        return sizes[:1]
    return sizes[:MAX_GPUS]


def pool_gib(ram_gib: float, mac: bool = False, *, reserve_gib: float = 0.0, available_gib: float | None = None) -> float:
    """The shared pool of a unified-memory PC (Strix Halo, DGX Spark, a Mac): the free RAM (the live figure when known, else the RAM less an idle PC's use) less the RAM reserve of the Computer use
    choice (`reserve_gib`).  A Mac's pool is also at most METAL_WORKING_SET_FRACTION of its RAM less METAL_HEADROOM_GIB: Metal's recommendedMaxWorkingSetSize and maxBufferLength (measured, nemochonk_family.py) are
    smaller than the free RAM, and the engine maps the pack's sections as single Metal buffers; a 64 GB Mac holds Compact, not Ultra."""
    pool = max(0.0, F.free_ram_gib(ram_gib, available_gib) - float(reserve_gib or 0.0))
    if mac:
        pool = min(pool, max(0.0, F.METAL_WORKING_SET_FRACTION * float(ram_gib or 0.0) - F.METAL_HEADROOM_GIB))
    return pool


def tier_flag(word) -> str:
    """The tier word of a person's choice: A / B / C or vram / hybrid / nvme; anything else is auto."""
    w = str(word or "auto").strip().lower()
    return {"a": "vram", "b": "hybrid", "c": "nvme"}.get(w, w if w in F.TIERS else "auto")


def plan(build: str, cards, ram_gib: float, *, ctx: int = F.DEFAULT_CONTEXT, slots: int = 1, vision: bool = True, dmtp5=None, kv: str | None = None,
         tier: str = "auto", unified: bool = False, mac: bool = False, disk_free_gib: float | None = None, vram_budget_gib: float | None = None, vision_device_choice=None,
         backend: str = "cuda", profile=None, ram_reserve_gib: float | None = None, ram_available_gib: float | None = None, vram_reserve_gib: float | None = None,
         card: dict | None = None, vision_hold: bool = False, kv_resident: int | None = None, kv_grow: bool | None = None) -> dict:
    """`card`: the lead card's dict (name, arch: its engine class decides the drafting default, nemochonk_family.draft_arch).  The placement of one start under the Computer use rule (nemochonk_family.RAM_RESERVE_*): `profile` "performance" (the default: all video memory to experts, the system keeps 2 GiB of RAM) or
    "work" (a fifth of the RAM stays free, no video memory held back); `ram_reserve_gib` the person's own RAM reserve (wins over both); `ram_available_gib` the free RAM now (default: the RAM less what an
    idle PC uses); `vram_reserve_gib` the person's "GPU memory for other apps" (the only video memory held back).  The placement of one start.  `cards`: the usable cards' video memory in GiB (empty: no card, the processor runs everything); `ram_gib`: the PC's RAM; `unified`: one memory pool (Strix Halo,
    DGX Spark, a Mac; `mac` for the Metal share).  Returns a dict: tier (vram | hybrid | nvme), tier_mode (A | B | C), ctx, kv, slots (1 by default, up to 4 on one CUDA card), dmtp5, vision,
    vram_use_gib, ram_use_gib, ssd_gib, resident_pct, fits, need_more_gib, words, warnings, cards."""
    if build not in F.ALL_MODEL_FILES:
        raise KeyError(build)
    tier = tier_flag(tier)
    if backend == "metal":                              # the Mac engine: one pool, CPU Pixtral vision (--vision PACK, #11505/#12287), the engine's own KV; drafting ON unless said off (DEFAULT_DMTP5_METAL)
        unified, mac, dmtp5 = True, True, ("on" if dmtp5_wanted_metal(dmtp5) else "off")
        vision_device_choice = "cpu"
    kv = pack_kv(kv)
    if kv not in KV_LAYER_BYTES or mac or str(backend).lower() not in ("cuda", "hip"):
        kv = F.DEFAULT_KV
    slots = max(1, min(int(slots or 1), F.PARALLEL_MAX))
    ram = max(0.0, float(ram_gib or 0.0))
    warnings: list[str] = []
    experts = experts_gib(build)
    embd_ram = embd_ram_gib(build)
    is_gsq = F.is_gsqrco_build(build)
    used_cards = pick_cards(cards, unified)
    if slots > 1 and (mac or unified or str(backend).lower() != "cuda" or len(used_cards) != 1):
        slots = 1
    if slots > 1:
        dmtp5 = "off"
    profile = F.resource_profile(profile)
    keep = F.ram_reserve_gib(profile, ram, ram_reserve_gib)                  # the RAM the system keeps (the person's number, else 2 GiB, else a fifth of the RAM)
    free_ram = F.free_ram_gib(ram, ram_available_gib)
    if unified:
        # Windows UMA BIOS carveout (e.g. Strix Halo 96 GB carveout + 31.6 GB OS RAM): OS-visible ram_gib excludes the
        # carved-out VRAM slice. Size the shared pool from total unified memory instead of OS-visible ram_gib alone.
        uma_vram = max((used_cards[0] if used_cards else 0.0), _vram_gib(card) if isinstance(card, dict) else 0.0)
        uma_ded = float(card.get("dedicated_gb") or 0.0) if isinstance(card, dict) else 0.0
        eff_ram = ram
        eff_avail = ram_available_gib
        if not mac and (uma_vram > 0.0 or uma_ded > 0.0):
            total_uma = max(uma_vram, ram + uma_ded) if uma_ded > 0.0 else max(ram, uma_vram)
            if total_uma > eff_ram:
                eff_ram = total_uma
                eff_avail = None
        keep = F.ram_reserve_gib(profile, eff_ram, ram_reserve_gib)
        pool = pool_gib(eff_ram, mac, reserve_gib=keep, available_gib=eff_avail)
        vram = pool
        discrete = False
    else:
        vram = float(vram_budget_gib) if vram_budget_gib else (used_cards[0] if used_cards else 0.0)
        if vram_reserve_gib and not vram_budget_gib and used_cards:           # only the person's own "GPU memory for other apps" holds video memory back
            vram = max(0.0, vram - float(vram_reserve_gib))
        discrete = bool(used_cards)
    card_gib = (float(vram_budget_gib) if vram_budget_gib else used_cards[0]) if discrete else None          # the CARD decides the drafting default (as the picture rule), not what the person keeps back
    draft_gib = (max(card_gib or 0.0, _total_vram_gib(card) or 0.0) or None) if (discrete and not vram_budget_gib) else card_gib   # P04: total VRAM (not desktop-reduced free VRAM) decides drafter eligibility
    word = dmtp5_word(dmtp5) if backend != "metal" else ("on" if str(dmtp5) == "on" else "off")
    use_dmtp5 = dmtp5_wanted(dmtp5, draft_gib, unified, backend, card)
    refused = word == "on" and not use_dmtp5                              # `--mtp on` on a card whose engine does not draft with DMTP-5: said, not loaded
    auto_on = word is None and use_dmtp5
    vdev = vision_device(vision_device_choice, card_gib, unified, build=build)       # the CARD decides, not what the person keeps back of it
    hold = F.drafting_hold_gib(bool(vision and vdev == "gpu")) if (use_dmtp5 and discrete) else (F.DRAFT_HOLD_VISION_GIB if (slots == 1 and vision_hold and discrete and vision and vdev == "gpu") else 0.0)
    if hold:
        vram = max(0.0, vram - hold)                  # a drafting start keeps DMTP-5's room (and the GPU picture reader's) free of experts: serve passes `--vram-gib` = the card less this
    want_ctx = max(MIN_CONTEXT, min(int(ctx or F.DEFAULT_CONTEXT), F.MAX_CONTEXT))
    fixed = fixed_gib(slots, use_dmtp5, card_gib, cpu_only=not discrete and not unified, build=build)
    if discrete:
        room = vram - fixed
        if room < kv_gib(MIN_CONTEXT * 2, kv, use_dmtp5) and use_dmtp5 and str(dmtp5).lower() not in ("on", "true", "1", "yes"):
            use_dmtp5 = False                     # no room for the drafter's extra KV layer: it is left out (unless the person asked for it)
            fixed = fixed_gib(slots, False, card_gib, build=build)
    kv_res_explicit = max(0, int(kv_resident)) if kv_resident is not None else None
    kv_res_auto = None if slots > 1 else auto_kv_resident_cells(card_gib if discrete else None, want_ctx, unified=unified, kv_grow=kv_grow, backend=backend, explicit=kv_resident)
    elastic_limit = 32.5 if is_gsq else 24.5
    elastic = bool(discrete and kv_grow is not False and not (kv_res_explicit is not None and kv_res_explicit > 0)
                   and str(backend or "cuda").lower() == "cuda" and want_ctx > ELASTIC_KV_INIT_CTX
                   and (slots > 1 or kv_grow is True or (card_gib is not None and card_gib <= elastic_limit) or want_ctx > 131_072))   # ncx CUDA elastic KV + VMM shrinkable PoolArena
    kv_total = slots * kv_gib(want_ctx, kv, use_dmtp5)
    metal_lazy_cells = (
        metal_lazy_kv_cells(
            vram,
            want_ctx,
            kv_resident=kv_res_explicit,
            kv_grow=kv_grow,
            need_full_gib=fixed + experts + embd_ram + kv_total,
        )
        if (unified and str(backend or "").strip().lower() == "metal")
        else None
    )
    kv_on_card = (slots * kv_gib(min(want_ctx, kv_res_explicit), kv, use_dmtp5) if (kv_res_explicit and kv_res_explicit > 0)
                  else slots * kv_gib(min(want_ctx, metal_lazy_cells), kv, use_dmtp5) if metal_lazy_cells is not None
                  else slots * kv_gib(min(want_ctx, ELASTIC_KV_INIT_CTX), kv, use_dmtp5) if elastic else kv_total)
    vision_gib = F.gib_of(F.VISION_FILE) if vision else 0.0
    vision_ram = vision_gib if (vision and vdev == "cpu") else 0.0           # on the processor the shard's weights sit in RAM; on discrete GPUs dynamic elastic Vision uses 0.00 GiB idle VRAM
    if discrete:
        per_fixed = fixed + kv_on_card
        second = sum(c - SECOND_CARD_RESERVE_GIB for c in used_cards[1:])         # the second card holds experts only
        exp_vram = max(0.0, min(experts, (vram - per_fixed - F.ENGINE_VRAM_MARGIN_GIB) + max(0.0, second)))
        peak_exp_vram = max(0.0, min(experts, (vram - (fixed + kv_total) - F.ENGINE_VRAM_MARGIN_GIB) + max(0.0, second))) if elastic else exp_vram
        pinned = max(0.0, free_ram - keep - vision_ram - embd_ram)                # the rest of the free RAM (less reserve, CPU vision, and RAM embd) holds spilled experts
        rest = experts - peak_exp_vram
        exp_ram = min(rest, pinned)
        ssd = max(0.0, rest - exp_ram)
        vram_use = min(vram, per_fixed) + exp_vram
        host_fixed = embd_ram
    elif unified:
        per_fixed = fixed + kv_on_card + embd_ram
        exp_vram = max(0.0, min(experts, vram - per_fixed - vision_gib))
        exp_ram = 0.0
        ssd = max(0.0, experts - exp_vram)
        vram_use = min(vram, per_fixed + exp_vram + vision_gib)
        host_fixed = 0.0
    else:                                             # no card: the processor holds everything the RAM can
        host_fixed = fixed + kv_on_card + embd_ram
        avail_ram = max(0.0, free_ram - keep - vision_ram)
        exp_vram = 0.0
        exp_ram = min(experts, max(0.0, avail_ram - host_fixed))
        ssd = max(0.0, experts - exp_ram)
        vram_use = 0.0
    if tier in ("vram", "hybrid", "nvme"):
        chosen = tier
    else:
        chosen = "vram" if ssd <= 0.0 and exp_ram <= 0.0 and exp_vram >= experts - 1e-9 else "hybrid" if ssd <= SSD_NOTICE_GIB else "nvme"
    resident_pct = 100.0 * exp_vram / experts if experts else 100.0
    min_vram_req = (max(fixed + kv_on_card + F.ENGINE_VRAM_MARGIN_GIB + MIN_POOL_GIB, fixed + kv_total) if elastic
                    else fixed + kv_total + F.ENGINE_VRAM_MARGIN_GIB + MIN_POOL_GIB)
    if auto_on and discrete and vram < min_vram_req:
        # auto-drafting must never prevent a requested context from fitting when plain mode fits
        return plan(build, cards, ram_gib, ctx=ctx, slots=slots, vision=vision, dmtp5="off", kv=kv, tier=tier, unified=unified, mac=mac, disk_free_gib=disk_free_gib,
                    vram_budget_gib=vram_budget_gib, vision_device_choice=vision_device_choice, backend=backend, profile=profile, ram_reserve_gib=ram_reserve_gib,
                    ram_available_gib=ram_available_gib, vram_reserve_gib=vram_reserve_gib, card=card, kv_resident=kv_resident, kv_grow=kv_grow)
    if (slots == 1 and F.DRAFT_HOLD_VISION_GIB > 0.0 and not use_dmtp5 and not vision_hold and discrete and vision and vdev == "gpu" and backend != "metal"
            and resident_pct * ENGINE_RESIDENT_FACTOR >= 100.0 * F.DRAFT_MIN_RESIDENT):
        return plan(build, cards, ram_gib, ctx=ctx, slots=slots, vision=vision, dmtp5=dmtp5, kv=kv, tier=tier, unified=unified, mac=mac, disk_free_gib=disk_free_gib,
                    vram_budget_gib=vram_budget_gib, vision_device_choice=vision_device_choice, backend=backend, profile=profile, ram_reserve_gib=ram_reserve_gib,
                    ram_available_gib=ram_available_gib, vram_reserve_gib=vram_reserve_gib, card=card, vision_hold=True, kv_resident=kv_resident, kv_grow=kv_grow)
    need_more = 0.0
    fits = True
    if discrete:
        min_vram = min_vram_req     # startup elastic KV + margin + min pool, and peak KV at requested ctx (VMM PoolArena shrinks tail hot slots dynamically)
        if vram < min_vram:
            fits, need_more = False, min_vram - vram
    elif unified:
        min_pool = fixed + kv_on_card + embd_ram + vision_gib
        if vram < min_pool:
            fits, need_more = False, min_pool - vram
        elif backend == "metal" and ssd > 0.05:       # the Metal engine has no tiers: it maps the whole pack, so what does not fit the Mac's pool is a build this Mac cannot run
            fits, need_more = False, ssd
    elif free_ram - keep < host_fixed + vision_ram:
        fits, need_more = False, host_fixed + vision_ram + keep - free_ram
    ram_use = exp_ram + vision_ram + host_fixed
    words = describe(chosen, vram_use, ram_use, ssd, exp_vram, experts, fits, need_more, discrete=discrete, unified=unified, cards=len(used_cards))
    if ssd > 0.5 and chosen != "nvme" and tier in ("vram", "hybrid"):
        warnings.append(f"--tier {tier} asked for more memory than this PC has: {ssd:.1f} GiB of experts would not fit; the engine reads them from the SSD.")
    if not discrete and not unified:
        warnings.append("No graphics card was found: the processor runs the model (the experts in RAM); expect a few tokens a second at best.")
    if chosen == "nvme" and fits:
        warnings.append(f"{ssd:.1f} GiB of the experts do not fit in video memory and RAM and are read from the SSD (slow); more RAM or a bigger card makes it faster.")
    if len(cards or []) > MAX_GPUS and not unified:
        warnings.append(f"The engine uses two cards at most: the {MAX_GPUS} biggest are used.")
    if refused:
        warnings.append(F.DRAFT_NOT_ON_THIS_CARD_WORDS)
    return {"build": build, "format": "gguf" if is_gsq else "strata", "trunk_gib": round(trunk_gib(build), 2), "embd_ram_gib": round(embd_ram, 2),
            "tier": chosen, "tier_mode": MODE_OF[chosen], "tier_flag": tier, "ctx": want_ctx, "kv": kv, "kv_max_gib": kv_total, "slots": slots, "elastic": elastic,
            "kv_resident": kv_res_explicit, "kv_resident_auto": kv_res_auto, "kv_grow": kv_grow,
            "dmtp5": use_dmtp5, "dmtp5_refused": refused, "vram_hold_gib": round(hold, 2), "vision": bool(vision), "vision_device": vdev if vision else None, "vision_ram_gib": round(vision_ram, 2),
            "vision_words": vision_words(vdev, bool(vision)), "backend": backend, "vram_use_gib": round(vram_use, 2), "ram_use_gib": round(ram_use, 2), "ssd_gib": round(ssd, 2), "experts_gib": round(experts, 2),
            "profile": profile, "ram_reserve_gib": round(keep, 2), "ram_free_gib": round(free_ram, 2),
            "ram_budget_gib": F.pinned_ram_gib(experts, ram, ram_available_gib, profile=profile, user_reserve_gib=ram_reserve_gib, extra_gib=vision_ram + embd_ram) if not unified else 0.0,
            "experts_vram_gib": round(exp_vram, 2), "experts_ram_gib": round(exp_ram, 2), "resident_pct": round(resident_pct, 1), "fits": fits, "need_more_gib": round(need_more, 2),
            "words": words, "warnings": warnings, "unified": bool(unified), "cards": used_cards, "source": "table"}


def describe(tier: str, vram_use: float, ram_use: float, ssd: float, exp_vram: float, experts: float, fits: bool, need_more: float, *, discrete: bool, unified: bool, cards: int = 1) -> str:
    """The plain sentence of a placement."""
    if not fits:
        return f"does not fit: needs {need_more:.1f} GiB more {'RAM' if not discrete and not unified else 'memory'} to start"
    if unified:
        if ssd <= 0.0:
            return f"fits in the shared memory ({vram_use:.1f} GiB)"
        return f"part read from the SSD (slow): {ssd:.1f} GiB of the experts do not fit the shared memory"
    if not discrete:
        return "runs on the processor (no graphics card): " + (f"{ssd:.1f} GiB of the experts are read from the SSD (slow)" if ssd > 0 else f"all experts in RAM ({ram_use:.1f} GiB)")
    where = f"{cards} cards together, " if cards > 1 else ""
    if tier == "vram":
        return f"{where}fits in video memory ({vram_use:.1f} GiB)"
    if tier == "hybrid":
        return f"{where}the hot experts in video memory ({exp_vram:.1f} of {experts:.1f} GiB), the rest in RAM ({ram_use:.1f} GiB)"
    return f"{where}part read from the SSD (slow): {ssd:.1f} GiB of {experts:.1f} GiB of experts, the rest in video memory and RAM"


def recommend_gsqrco(cards, ram_gib: float, *, unified: bool = False, mac: bool = False, **kw) -> str:
    """The highest-precision GSQ-RCO GGUF build (`GSQ-RCO-IQ3_S` smartest -> `GSQ-RCO-IQ2_XXS` smallest) that fits without SSD spill and with RAM margin; falls back to `GSQ-RCO-IQ2_XXS`."""
    if mac:
        kw.setdefault("backend", "metal")
    for candidate in F.GSQRCO_BUILDS:
        p = plan(candidate, cards, ram_gib, unified=unified, mac=mac, **kw)
        if not p["fits"] or p["ssd_gib"] > RECOMMEND_SSD_GIB:
            continue
        if p["ram_use_gib"] > 0.0 and (p["ram_free_gib"] - p["ram_use_gib"]) < RECOMMEND_RAM_MARGIN_GIB:
            continue
        return candidate
    return F.GSQRCO_SMALLEST_BUILD


def recommend(cards, ram_gib: float, *, unified: bool = False, mac: bool = False, include_gsqrco: bool = False, **kw) -> str:
    """The build this PC should get: Ultra (the better one) when it fits with at most RECOMMEND_SSD_GIB read from the SSD and at least RECOMMEND_RAM_MARGIN_GIB of free RAM headroom left
    whenever Ultra uses host RAM; otherwise Compact (or the best-fitting GSQ-RCO build when `include_gsqrco=True`)."""
    if mac:
        kw.setdefault("backend", "metal")                # a Mac is judged by the Metal rule (the whole pack must fit the pool): a 64 GB Mac is recommended Compact, not an Ultra its row says does not fit
    ultra = plan("Ultra", cards, ram_gib, unified=unified, mac=mac, **kw)
    if not ultra["fits"] or ultra["ssd_gib"] > RECOMMEND_SSD_GIB:
        return recommend_gsqrco(cards, ram_gib, unified=unified, mac=mac, **kw) if include_gsqrco else "Compact"
    if ultra["ram_use_gib"] > 0.0 and (ultra["ram_free_gib"] - ultra["ram_use_gib"]) < RECOMMEND_RAM_MARGIN_GIB:
        return recommend_gsqrco(cards, ram_gib, unified=unified, mac=mac, **kw) if include_gsqrco else "Compact"
    return "Ultra"


def launch_plan(build: str, gpus: list[dict], ram_gib: float, *, backend: str = "cuda", slots: int = 1, ctx: int = F.DEFAULT_CONTEXT, kv: str | None = None, tier: str = "auto", unified: bool = False, mac: bool = False,
                vision: bool = True, vision_device_choice=None, dmtp5=None, dmtp5_path=None, vision_path=None, lookup: int = 0, expert_profile: str | None = None, vram_budget_gib: float | None = None,
                ram_budget_gib: float | None = None, cpu_threads: int | None = None, promote: int = 3, disk_free_gib: float | None = None,
                profile=None, ram_reserve_gib: float | None = None, ram_available_gib: float | None = None, vram_reserve_mib: float | None = None, card: dict | None = None,
                kv_resident: int | None = None, kv_grow: bool | None = None) -> dict:
    """The whole plan of a start: our placement words and numbers (`plan`) with the engine arguments of a pack start (`pack_args`: ncx's flags, PACK_ENGINE_FLAGS).  `gpus`: dicts with index,
    vram_gb, compute_cap ... (empty for a unified-memory PC or no card).  The DMTP5 / Vision paths are written only when they are given (a file that is not there is no flag).
    Keys of `plan`, plus args, mode (single_gpu | peer_direct | split_pipeline | peer_pool), note, ram_needed_gb, ram_ok."""
    if backend == "metal":                               # a Mac: `--ctx N [--spec-pack DMTP5] [--vision VISION]` (METAL_ENGINE_FLAGS); CPU Pixtral vision, one pool; drafting & vision on by default when shards are there (#11505, #12287)
        want = dmtp5_wanted_metal(dmtp5)
        p = plan(build, [], ram_gib, ctx=ctx, vision=vision, vision_device_choice="cpu", dmtp5="on" if want else "off", kv=kv, tier=tier, unified=True, mac=True, disk_free_gib=disk_free_gib, backend="metal")
        use = bool(want and dmtp5_path)
        show_vision = bool(vision and vision_path)
        return {**p, "args": metal_args(p["ctx"], dmtp5_path if use else None, vision_path if show_vision else None), "mode": "metal_unified", "note": "Apple Silicon: one memory pool, Metal engine (serve line protocol)",
                "ram_needed_gb": round(p["vram_use_gib"], 1), "ram_ok": float(ram_gib or 0) >= p["vram_use_gib"] * 0.9, "dmtp5": use, "dmtp5_planned": want, "mtp": use, "promote": 0}
    cards = [] if unified else [_vram_gib(g) for g in (gpus or [])]
    reserve_gib = (float(vram_reserve_mib) / 1024.0) if vram_reserve_mib not in (None, "") and float(vram_reserve_mib) > 0 else None          # the person's "GPU memory for other apps"
    lead = card if isinstance(card, dict) else max((g for g in (gpus or []) if isinstance(g, dict)), key=_vram_gib, default=None)      # `card`: the lead card (also carries UMA dedicated_gb / vram_gb)
    p = plan(build, cards, ram_gib, slots=slots, ctx=ctx, vision=vision, dmtp5=dmtp5, kv=kv, backend=backend, tier=tier, unified=unified, mac=mac, vram_budget_gib=vram_budget_gib, disk_free_gib=disk_free_gib, vision_device_choice=vision_device_choice,
             profile=profile, ram_reserve_gib=ram_reserve_gib, ram_available_gib=ram_available_gib, vram_reserve_gib=reserve_gib, card=lead, kv_resident=kv_resident, kv_grow=kv_grow)
    chosen_gpus = list(gpus or [])
    if len(chosen_gpus) > MAX_GPUS:
        chosen_gpus = sorted(chosen_gpus, key=_vram_gib, reverse=True)[:MAX_GPUS]
    asym = asymmetric_pair(chosen_gpus)
    backend_l = str(backend or "cuda").lower()
    # ncx --peer-device (ncx_peer_engine.inc) on CUDA: with PEER-POOL fallback (#11405), two 20 GB+ cards (sum >= 36 GiB)
    # split NemoChonk Ultra/Compact across both cards (full VRAM tier or hybrid pool+RAM tier) instead of leaving half of VRAM unused;
    # smaller pairs (e.g. 2x12 GB RTX 3060) stay on single-GPU pool+RAM (#10329).
    # On HIP the peer route is the host-staged pool instead: --peer-device 1 --peer-pool (ncx_peer.cu). The device number is a
    # logical index into the visible devices (serve sets HIP_VISIBLE_DEVICES from ordered_gpus), so 1 is the second
    # card in config order, whatever its system index. Peer-pool keeps a pool + pinned RAM on the lead card and a resident expert
    # shard on the peer card, so it needs no "vram" tier: two 20 GiB cards plus RAM hold Ultra's 42.2 GiB expert pack.
    total_pair_gib = sum(_vram_gib(g) for g in chosen_gpus[:2])
    # NC-13 (#10981, #11976): on CUDA with 2+ cards (>=36 GiB combined, e.g. 2x20 GB+, 2x24 GB, 3x3090),
    # use pure VRAM peer when all experts fit (`tier == "vram"`), else `--peer-device <peer> --peer-pool` across
    # hybrid AND nvme tiers (including 1M ctx on 3x3090); smaller pairs (2x12 GB RTX 3060) stay single-GPU (#10329).
    use_peer = (
        backend_l == "cuda"
        and len(chosen_gpus) >= 2
        and not unified
        and (p["tier"] == "vram" or total_pair_gib >= 36.0)
    )
    use_peer_pool = (
        (backend_l in ("hip", "rocm") and len(chosen_gpus) >= 2 and not unified)
        or (use_peer and p["tier"] != "vram")
    )
    peer = None
    peer_gpu = None
    if use_peer:
        peer = asym["peer"] if asym else int(chosen_gpus[1].get("index", 1))
        peer_gpu = next((g for g in chosen_gpus if int(g.get("index", -1)) == peer), chosen_gpus[1])
        lead_gpu = next((g for g in chosen_gpus if g is not peer_gpu), chosen_gpus[0])
    elif use_peer_pool:
        peer = 1
        peer_gpu = chosen_gpus[1]
        lead_gpu = chosen_gpus[0]
    elif len(chosen_gpus) >= 2 and not unified:
        lead_gpu = next((g for g in chosen_gpus if asym and int(g.get("index", -1)) == asym["primary"]), None) or max(chosen_gpus, key=_vram_gib)
        chosen_gpus = [lead_gpu]
        cards = [_vram_gib(lead_gpu)]
        p = plan(build, cards, ram_gib, ctx=ctx, vision=vision, dmtp5=dmtp5, kv=kv, backend=backend, tier=tier, unified=unified, mac=mac, vram_budget_gib=vram_budget_gib, disk_free_gib=disk_free_gib,
                 vision_device_choice=vision_device_choice, profile=profile, ram_reserve_gib=ram_reserve_gib, ram_available_gib=ram_available_gib, vram_reserve_gib=reserve_gib, card=lead_gpu,
                 kv_resident=kv_resident, kv_grow=kv_grow)
        p["warnings"] = list(p["warnings"]) + [
            "Multi-GPU peer-pool needs two cards; using the lead card with RAM offload instead."
            if backend_l in ("hip", "rocm") else
            "Multi-GPU peer mode requires both cards to hold all experts or >= 36 GiB combined VRAM; using the lead card with RAM offload instead."
        ]
    else:
        lead_gpu = chosen_gpus[0] if chosen_gpus else None
    use_dmtp5 = bool(p["dmtp5"] and dmtp5_path)
    show_vision = bool(vision and vision_path)
    pn = plan_nemochonk(chosen_gpus, ram_gib, ctx=p["ctx"], mtp=use_dmtp5, build=build)                  # (only the host-RAM figures and the mode words are used from it)
    # the Computer use rule at the engine: ALL video memory unless the person typed "GPU memory for other apps" (then `--vram-gib` = the card less that number, one per card); the experts the card cannot
    # hold are pinned in the free RAM less the profile's reserve (`--ram-gib`: ncx's own default, the free RAM less 20 GiB, is the conservative rule this replaces)
    f = PACK_ENGINE_FLAGS
    hold = float(p.get("vram_hold_gib") or 0.0)                            # DMTP-5's room and the GPU picture reader's are kept out of the engine's budget (plan: vram_hold_gib)
    if p["dmtp5"] and not use_dmtp5:
        hold = max(0.0, hold - F.DRAFT_HOLD_DMTP5_GIB)                     # planned but the shard is not there: no drafter, only the picture room
    if vision and p.get("vision_device") == "gpu" and not show_vision:
        hold = max(0.0, hold - F.DRAFT_HOLD_VISION_GIB)                    # planned but the picture shard is not there: no picture reader on the card
    lead_gib = _vram_gib(lead_gpu) if lead_gpu is not None else (cards[0] if cards else 0.0)
    peer_gib = _vram_gib(peer_gpu) if peer_gpu is not None else (cards[1] if len(cards) > 1 else 0.0)
    cap = vram_budget_gib or (F.vram_cap_gib(lead_gib, vram_reserve_mib, hold) if cards else None)
    cap1 = F.vram_cap_gib(peer_gib, vram_reserve_mib) if peer is not None and peer_gib > 0 else None
    ram_arg = ram_budget_gib or (p["ram_budget_gib"] if cards and not unified else None)
    # Omission lets ncx choose a fitting format. An explicit BF16 pins it too.
    args = pack_args(p["ctx"], kv=kv if str(backend).lower() in ("cuda", "hip") else None, vision_path=vision_path if show_vision else None, vision_device=p["vision_device"] if show_vision else None, dmtp5_path=dmtp5_path if use_dmtp5 else None,
                     peer_device=peer, peer_pool=use_peer_pool, vram_gib=vram_budget_gib, cpu_experts=cpu_threads,
                     kv_resident=p.get("kv_resident"), kv_grow=kv_grow)
    # the run config carries no RAM figure of its own: serve makes `--ram-gib` (and the person's `--vram-gib`) at EVERY start from the RAM that is free then (serve/nemochonk_kind.memory_args); these are the
    # flags a start on this PC would add now (the plan and `strata launch --plan` show them)
    memory_args = [x for pair in ((f["vram_gib"], f"{cap:g}") if cap and not vram_budget_gib else (), (f["vram_gib1"], f"{cap1:g}") if cap1 else (), (f["ram_gib"], f"{float(ram_arg):g}") if ram_arg is not None else ()) for x in pair]
    out = {**p, "args": args, "memory_args": memory_args, "mode": "peer_pool" if use_peer_pool else pn["mode"], "note": pn["note"], "ram_needed_gb": pn["ram_needed_gb"], "ram_ok": pn["ram_ok"], "dmtp5": use_dmtp5, "mtp": use_dmtp5, "promote": promote}
    out["lead_gpu_index"] = int(lead_gpu["index"]) if isinstance(lead_gpu, dict) and lead_gpu.get("index") is not None else None
    out["peer_gpu_index"] = int(peer_gpu["index"]) if isinstance(peer_gpu, dict) and peer_gpu.get("index") is not None else None
    out["dmtp5_planned"] = p["dmtp5"]                 # the plan wanted the drafter; `dmtp5` says whether the shard is there to write the flag for
    out["engine"] = "ncx"
    return out


def default_drafting(build: str, gpus: list[dict], ram_gib: float, *, backend: str = "cuda", unified: bool = False, vision: bool = True, ctx: int = F.DEFAULT_CONTEXT) -> bool:
    """Would a start with nothing said draft (the whole default: the card's engine class and VRAM floor, nemochonk_family.default_dmtp5), for the launcher and its plan line."""
    if str(backend).lower() == "metal":
        return bool(F.DEFAULT_DMTP5_METAL)
    lead = max((g for g in (gpus or []) if isinstance(g, dict)), key=_vram_gib, default=None)
    if unified:
        if not F.default_dmtp5(backend, lead, unified=True):
            return False
        try:
            return bool(plan(build if build in F.ALL_MODEL_FILES else F.DEFAULT_BUILD, [], ram_gib, ctx=ctx, vision=vision, backend=backend, unified=True, card=lead)["dmtp5"])
        except Exception:                                 # noqa: BLE001
            return False
    if not gpus or lead is None:
        return False
    lead_vram = _total_vram_gib(lead) or _vram_gib(lead)
    if not F.default_dmtp5(backend, lead, vram_gib=lead_vram):
        return False
    try:
        return bool(plan(build if build in F.ALL_MODEL_FILES else F.DEFAULT_BUILD, [_vram_gib(g) for g in gpus], ram_gib, ctx=ctx, vision=vision, backend=backend, card=lead)["dmtp5"])
    except Exception:                                 # noqa: BLE001 - a plan that cannot be worked out: the plain start
        return False


def supported_context(build: str, cards, ram_gib: float, **kw) -> list[int]:
    """The contexts of F.CONTEXTS that start on this PC (the KV floor fits next to the fixed part); at least the smallest."""
    out = [c for c in F.CONTEXTS if plan(build, cards, ram_gib, ctx=c, **kw)["fits"]]
    return out or [F.CONTEXTS[0]]


def download_gib(build: str, *, vision: bool = True, dmtp5: bool = True, have=()) -> float:
    """The download in GiB, tokenizer files not included, less what `have` (file names) already is."""
    names = [n for n in F.files_of(build, vision, dmtp5) if n not in set(have)]
    return sum(F.ALL_FILES[n][0] for n in names) / GIB


# ---- the engine's own plan: only where the engine has a plan command (ENGINE_FLAGS["gpu_plan"]; the community engine has none) ----

def engine_plan(exe, model, vram_gib: float, ram_gib: float, *, tier: str = "auto", kv: str = F.DEFAULT_KV, slots: int = 1, ctx: int = F.DEFAULT_CONTEXT, timeout: float = 30.0) -> dict | None:
    """Ask the installed engine for its placement.  None when the engine has no such command (ENGINE_FLAGS["gpu_plan"] is None: today's), cannot be asked or fails."""
    flag = ENGINE_FLAGS.get("gpu_plan")
    if not flag or not exe or not model or not Path(str(exe)).is_file() or not Path(str(model)).is_file():
        return None
    cmd = [str(exe), flag, "--json", "--model", str(model), "--vram-gib", f"{float(vram_gib):.2f}", "--ram-gib", f"{float(ram_gib):.2f}", "--kv", kv, "--ctx", str(int(ctx))]
    if slots > 1:
        cmd.extend(["--parallel", str(slots)])
    try:
        from strata_control.childenv import quiet_crash_env
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(str(exe)).parent), env=quiet_crash_env(dict(os.environ)))
        data = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("ok") is True else None


def merge_engine_plan(p: dict, js: dict | None) -> dict:
    """The engine's answer replaces this table's numbers where it gives them: the tier, the experts on the card and in RAM.  A plan with no answer is returned as it is."""
    if not js:
        return p
    out = dict(p)
    tier = str(js.get("tier") or "")
    if tier in MODE_OF:
        out["tier"], out["tier_mode"] = tier, MODE_OF[tier]
    ev, er = js.get("experts_vram_gib"), js.get("experts_ram_gib")
    if isinstance(ev, (int, float)) and isinstance(er, (int, float)):
        total = float(p["experts_gib"])
        out["experts_vram_gib"], out["experts_ram_gib"] = round(float(ev), 2), round(float(er), 2)
        out["ssd_gib"] = round(max(0.0, total - float(ev) - float(er)), 2)
        out["resident_pct"] = round(100.0 * float(ev) / total, 1) if total else 100.0
    out["source"] = "engine"
    out["words"] = describe(out["tier"], out["vram_use_gib"], out["ram_use_gib"], out["ssd_gib"], out["experts_vram_gib"], out["experts_gib"], out["fits"], out["need_more_gib"],
                            discrete=bool(out["cards"]) and not out["unified"], unified=out["unified"], cards=len(out["cards"]))
    return out
