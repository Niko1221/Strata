"""Where the experts of Ling-3.2-Air go on a PC, and which memory tier that is: the one rule `strata launch`, setup, the serve start line and the app's estimate use.

inclusionAI Ling-3.2-Air (104B-A7.4B hybrid KDA + MLA, 512-expert MoE) comes as ONE file, Ling-3.2-Air-SQ-96.strata (86.85 GB, `.strata` v1.1), plus an optional Vision
shard.  The same file runs on every machine; what changes is where its routed-expert slabs live:

    Mode A  every expert on the card                                   a card of about 88 GiB or more, or one unified-memory pool that holds all of it
    Mode B  hot experts on the card + the REST in pinned RAM           the card is too small but RAM holds the rest
    Mode C  hot experts on the card + a warm part in RAM + the REST on the SSD (O_DIRECT reads into a bounce ring)

Section 4 of the file stores the experts rank by rank (rank r = the r-th most used expert of its layer), so "the first R ranks of every layer" is one contiguous byte range:
the card takes the first range, RAM the next, the SSD the rest.  This module is the Python twin of the ENGINE's planner (engine/include/strata/ling32/ling32_tier_planner.hpp,
`plan_tier`): the same constants, the same per-rank byte table (data/ling32-ranks.json: Section 3 of the real file), the same arithmetic, so what the launcher shows is what the
engine will do when it starts with the same flags.  tests/terminal/test_ling32_fit.py pins it against the engine's own output (tests/data/ling32_fit_cases.json, made by
building the header and running it over the real table).

Differences from the engine, on purpose (the engine has no such branch):
  * a unified-memory pool (DGX Spark, Strix Halo, Apple silicon) is one memory: `vram` and `ram` are the same bytes there, so the pool minus UMA_RESERVE_GIB is planned as the
    card, and what does not fit it is read from the SSD through a ring of that same pool (Mode C with no RAM tier).  A pool that holds everything is Mode A.
  * the disk: the file must fit the free disk (a warning, never a refusal), and Mode C names the SSD speed it needs.

Nothing here changes a start: the result is a recommendation and warnings (recommend, never force).  `tier_args()` turns the person's choices into the engine's flags; with none
chosen the engine plans by itself, from the same rules.

Measured figures (P2-RESULTS.md, RTX 5090 32 GB + 187 GB RAM + NVMe, decode median step, short prompts; RTX PRO 6000 96 GB for Mode A): Mode A 110-125 tok/s, Mode B 65-77 tok/s,
Mode C (10 GB card, 16 GB RAM budget) 5-9 tok/s.  These are the words behind SPEED_CLASS; they are measurements of two machines, not promises for yours.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

GIB = 1 << 30
MIB = 1 << 20
GIB_TO_GB = 1.073741824

FAMILY = "ling-3.2-air"
RANKS_FILE = Path(__file__).resolve().parents[1] / "data" / "ling32-ranks.json"

# ---- the engine's constants (ling32_tier_planner.hpp), in the engine's order ----
VRAM_MARGIN_MIB = 600                 # a card's free memory minus this when no --vram-budget-gib is given
CUDA_CTX_MIB = 450
CUDA_SCRATCH_MIB = 100
ALLOCATOR_SLACK_DIV = 40              # 2.5 % of the VRAM budget
KDA_STATE_BYTES = 2 * 35 * 2 * MIB    # state + checkpoint of the 35 KDA layers
ACT_EXTRA_BYTES = 1200 * 1024         # per token of a chunk, besides the float logits row
ACT_FIXED_MIB = 64
RAM_HEADROOM_GIB = 6                  # left to the system when no --ram-budget-gib is given
IGPU_RAM_FLOOR_GIB = 8                # a Windows iGPU (Strix Halo, measured by L32-HIP): 8 GiB of free system RAM is a hard floor, and a sensible default for any Windows iGPU
IGPU_CAP_RESERVE_GIB = 4.0            # of the probed cap the engine keeps for itself (trunk, latent cache, chunk buffers; hipMalloc blocks instead of failing when the pool is full)
IGPU_RAM_TIER_EXTRA_GIB = 1.5         # the engine's host side on top of the 8 GiB floor: the RAM-tier budget is the available RAM less 9.5 GiB (L32-HIP, ling32_main.cpp)
HOST_FIXED_MIB = 1536                 # process, CUDA context, the manifest, pinned staging, pointer tables
NVME_DEFAULT_RAM_GIB = 16             # --tier nvme without --ram-budget-gib
DYN_TARGET_MIB = 4096                 # the LRU pool of the card (a bigger pool beat a bigger static prefix)
DYN_SLOTS_MIN, DYN_SLOTS_MAX = 24, 800
RING_BIG_MIB, RING_SMALL_MIB = 1024, 512
TRUNK_BYTES = 3_904_313_472 + 56 * MIB   # Section 1 without the drafter and the sq.* tables, plus the MLA kv_b split (make_sizes in ling32_main.cpp)
LOOKAHEAD_BYTES = int(51.25 * MIB)       # one Section-2 lookahead router set
LATENT_BYTES_PER_TOKEN = 7 * 576 * 4     # 7 MLA layers, float32 latent cache
VOCAB = 157184
DEFAULT_IO_QD = 16
# ---- the MTP sidecar (L32-MTP, MTP-RESULTS.md and their answer of 2026-12-01): resident on the card (or in unified memory) in EVERY tier, never through the tier store ----
MTP_SIDECAR_BYTES = 990_724_096            # the final file (S2 experts + S6 non-expert + S2 draft head), the pinned size in ling32_family.MTP_PINS
MTP_CACHE_BYTES_PER_TOKEN = 576 * 4        # the MTP layer's own MLA latent cache: one trunk MLA layer's worth, float32
MTP_SNAPSHOT_BYTES_PER_K = 35 * 2 * MIB    # the KDA snapshot ring a speculative run needs: 35 layers x 2 MiB per verify row (70 MiB a K)
MTP_ACT_BYTES = 45 * 10 ** 6               # its activation buffers at chunk 1024 (42 MB) + the logits row
MTP_DEFAULT_BLOCK = 4                      # the adaptive controller's ceiling (K_max), the one L32-MTP measured
# ---- pictures (L32-VISION, P5-VISION-RESULTS.md): the Vision shard's encoder + projector, measured on z440 and an RTX PRO 6000 ----
VISION_WEIGHTS_BYTES = 829 * MIB           # BF16 weights of the encoder + projector: on the card (GPU encoder, loaded at the first picture, freed after 120 s idle) or in host memory (CPU encoder)
VISION_GPU_MIN_GIB = 24.0                  # the engine's `vision_default_backend`: the GPU encoder from 24 GiB of device memory, the CPU encoder below
VISION_CPU_HOST_BYTES = 1 * GIB            # host RSS with the CPU encoder: 904 MiB at 448x448, 1.34 GiB at 1920x1088 (measured); the GPU encoder's upload is transient
VISION_GPU_TOTAL_BYTES = int(1.6 * GIB)    # what the engine subtracts from the tier planner's free VRAM for the GPU encoder (L32-VISION: weights 829 MiB + activations up to a 2040-embedding picture, 437 MiB measured, with headroom)
VISION_GPU_ACT_BYTES = VISION_GPU_TOTAL_BYTES - VISION_WEIGHTS_BYTES   # (42 MiB of activations at 448x448; allocated per picture and freed)

# ---- what the launcher adds ----
#: the one rule for a unified-memory pool: the system, the engine's host side and the driver keep this much of it
UMA_RESERVE_GIB = 8.0
FILE_BYTES = 86_845_456_384           # Ling-3.2-Air-SQ-96.strata (P0-RESULTS.md)
VISION_BYTES = 869_351_424            # Ling-3.2-Air-Vision.strata
FILE_GB = FILE_BYTES / 1e9
VISION_GB = VISION_BYTES / 1e9
DISK_MARGIN_GB = 5.0                  # free disk left after the download, a warning below it
DEFAULT_CONTEXT = 131072              # 128K like every model (owner, 2026-11-01: strata_control/default_context.py); the latent cache is 16 KiB a token, 2 GiB at 128K
CONTEXTS = [8192, 32768, 65536, 131072, 262144]
MAX_CONTEXT = 262144                  # max_position_embeddings
SSD_MIN_GBPS = 2.0                    # Mode C below this reads the cold experts slower than the plan assumes (P2: 2.7 GB/s measured with dd on the pod)

#: the person's words for a tier, and what the engine calls it
TIER_FLAG = {"auto": "auto", "A": "vram", "B": "hybrid", "C": "nvme"}
TIER_WORDS = {"A": "all in video memory", "B": "video memory + RAM", "C": "video memory + RAM + SSD"}
#: measured speed classes (see the module text); the numbers are P2-RESULTS.md's
SPEED_CLASS = {"A": "fast (110-125 tok/s measured on an RTX PRO 6000)",
               "B": "medium (set by the PCIe link the experts cross: about 50 tok/s measured on a PCIe 4.0 x16 card (RTX 3090), 85-105 on PCIe 5.0 (RTX 5090), about half of the PCIe 4.0 figure on PCIe 3.0)",
               "C": "slow (5-9 tok/s measured on a 10 GB budget of an RTX 5090 reading from an NVMe SSD)"}


class RankTable:
    """Section 4 as seen through Section 3: bytes before rank r, and the biggest slab."""

    def __init__(self, rank_bytes, max_slab: int, min_slab: int, n_moe: int = 40):
        self.n_exp = len(rank_bytes)
        self.n_moe = n_moe
        self.prefix = [0]
        for b in rank_bytes:
            self.prefix.append(self.prefix[-1] + int(b))
        self.total = self.prefix[-1]
        self.max_slab = int(max_slab)
        self.min_slab = int(min_slab)

    def bytes_of_ranks(self, r: int) -> int:
        return self.prefix[max(0, min(int(r), self.n_exp))]

    def ranks_fitting(self, budget: int) -> int:
        """The largest rank count whose prefix fits `budget` bytes."""
        lo, hi = 0, self.n_exp
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if self.prefix[mid] <= budget:
                lo = mid
            else:
                hi = mid - 1
        return lo


_TABLE: RankTable | None = None


def rank_table(path: Path | None = None) -> RankTable:
    """The real per-rank byte table (Section 3 of the SQ-96 file), read once."""
    global _TABLE
    if path is not None:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return RankTable(data["rank_bytes"], data["max_slab"], data["min_slab"], data.get("n_moe", 40))
    if _TABLE is None:
        _TABLE = rank_table(RANKS_FILE)
    return _TABLE


def tier_name(mode: str) -> str:
    return {"A": "A (all resident)", "B": "B (card + pinned RAM)", "C": "C (card + RAM + SSD, O_DIRECT)"}[mode]


#: the engine's POOL MODE (`--tier-pool auto`, the default since 0.1.72; ling32_tier_planner.hpp): a card whose VRAM budget is at most POOL_AUTO_MAX holds ONE preloaded LRU pool of expert
#: slots instead of a static hot prefix plus a small pool (measured on a 4090: +34 % decode over prefix + 500 slots, same tokens): 0 VRAM ranks, every slot a pool slot.  Above it, and
#: with `--tier-pool off`, the old layout applies.
POOL_AUTO_MAX = (32 << 30) + (512 << 20)      # 32.5 GiB: covers a 32 GB card
POOL_MARGIN_DIV = 100                         # pool mode: 1 % allocator slack (2.5 % otherwise), 256 MiB card reserve instead of 600 MiB, and the fixed needs 512 MiB lower
POOL_RESERVE_MIB = 256
POOL_FIXED_CREDIT_MIB = 512
POOL_SLOTS_MIN, POOL_SLOTS_MAX = 24, 8192
#: two slot size classes in the pool: nearly every expert fits SMALL_SLAB_BYTES (the largest slab below the biggest); the few biggest get a small arena of max_slab slots.  The exact value is
#: Section 3 of the file (the engine reads it); this one is calibrated on an engine plan line (RTX 5070 12 GB, tier C: 1286 slots, 5.51 GiB), good to about 0.5 %.
SMALL_SLAB_BYTES = 4_577_000
#: the lazy latent KV (0.2.25): in tier B and C the engine starts with this many rows and grows the cache with the conversation (the tier store gives pool slots back); tier A keeps the whole context
KV_INIT_ROWS = 16384
SERVE_LOGITS_ROWS = 32                         # a serve run keeps 32 logits rows, not a whole chunk
MTP_EXPERT_BYTES = int(0.77 * GIB)             # Section 4 of the sidecar (its 512 experts), served as pool slots in pool mode (the engine log: "0.77 GiB pinned in RAM")


def plan_tier(vram_bytes: int, ram_bytes: int, *, tier: str = "auto", vram_budget: int = 0, ram_budget: int = 0, turbo_ssd: bool = False,
              prefetch: bool = True, prefetch_width: int = -1, io_qd: int = DEFAULT_IO_QD, ctx: int = 8192, chunk: int = 256,
              rt: RankTable | None = None, num_gpus: int = 1, turbo_threshold: float = 0.90, vision_vram: int = 0, vision_host: int = 0,
              ram_headroom: int = RAM_HEADROOM_GIB * GIB, mtp_vram: int = 0, pool: str | None = None, kv_init: int = 0, logits_rows: int = 0,
              mtp_file_bytes: int = 0, mtp_expert_bytes: int = 0, mtp_in_pool: bool = True) -> dict:
    """The engine's `plan_tier`, field for field.  `tier` is the engine's word (auto, vram, hybrid, nvme); bytes in, bytes out.  Returns the plan as a dict with `ok`, `error`,
    `notes`, `mode` ("A" / "B" / "C"), `lookahead_k`, `vram_ranks`, `ram_ranks`, the byte sizes and the slot counts.
    The defaults are the layout of the P2 measurements (a static hot prefix and a small pool, the whole latent cache, no MTP rule).  `pool` ("auto" / "on" / "off"), `kv_init`,
    `logits_rows` and the `mtp_*` bytes switch to the engine's current rules (pool mode, lazy KV, 32 logits rows in a serve run, the sidecar's bytes out of the pool): `plan()` passes them
    for a discrete card.  With `pool` set the sidecar is counted the engine's way (`mtp_vram` is the older whole-sidecar estimate in the fixed bytes)."""
    if kv_init:                                                # the lazy latent KV: counted with `kv_init` rows; a plan that keeps everything on the card (tier A) is made again with the whole context
        first = _plan_tier(vram_bytes, ram_bytes, tier=tier, vram_budget=vram_budget, ram_budget=ram_budget, turbo_ssd=turbo_ssd, prefetch=prefetch, prefetch_width=prefetch_width,
                           io_qd=io_qd, ctx=ctx, chunk=chunk, rt=rt, num_gpus=num_gpus, turbo_threshold=turbo_threshold, vision_vram=vision_vram, vision_host=vision_host,
                           ram_headroom=ram_headroom, mtp_vram=mtp_vram, pool=pool, logits_rows=logits_rows, mtp_file_bytes=mtp_file_bytes,
                           mtp_expert_bytes=mtp_expert_bytes, mtp_in_pool=mtp_in_pool, kv_rows=min(int(ctx), int(kv_init)))
        if first["ok"] and first["mode"] == "A":
            return _plan_tier(vram_bytes, ram_bytes, tier=tier, vram_budget=vram_budget, ram_budget=ram_budget, turbo_ssd=turbo_ssd, prefetch=prefetch, prefetch_width=prefetch_width,
                              io_qd=io_qd, ctx=ctx, chunk=chunk, rt=rt, num_gpus=num_gpus, turbo_threshold=turbo_threshold, vision_vram=vision_vram, vision_host=vision_host,
                              ram_headroom=ram_headroom, mtp_vram=mtp_vram, pool=pool, logits_rows=logits_rows, mtp_file_bytes=mtp_file_bytes,
                              mtp_expert_bytes=mtp_expert_bytes, mtp_in_pool=mtp_in_pool, kv_rows=0)
        return first
    return _plan_tier(vram_bytes, ram_bytes, tier=tier, vram_budget=vram_budget, ram_budget=ram_budget, turbo_ssd=turbo_ssd, prefetch=prefetch, prefetch_width=prefetch_width,
                      io_qd=io_qd, ctx=ctx, chunk=chunk, rt=rt, num_gpus=num_gpus, turbo_threshold=turbo_threshold, vision_vram=vision_vram, vision_host=vision_host,
                      ram_headroom=ram_headroom, mtp_vram=mtp_vram, pool=pool, logits_rows=logits_rows, mtp_file_bytes=mtp_file_bytes, mtp_expert_bytes=mtp_expert_bytes,
                      mtp_in_pool=mtp_in_pool, kv_rows=0)


def _plan_tier(vram_bytes: int, ram_bytes: int, *, tier: str, vram_budget: int, ram_budget: int, turbo_ssd: bool, prefetch: bool, prefetch_width: int, io_qd: int, ctx: int, chunk: int,
               rt: RankTable | None, num_gpus: int, turbo_threshold: float, vision_vram: int, vision_host: int, ram_headroom: int, mtp_vram: int, pool: str | None, logits_rows: int,
               mtp_file_bytes: int, mtp_expert_bytes: int, mtp_in_pool: bool, kv_rows: int) -> dict:
    rt = rt or rank_table()
    p = {"ok": False, "error": "", "notes": [], "mode": "A", "lookahead_k": 0, "prefetch": bool(prefetch), "prefetch_width": int(prefetch_width),
         "io_qd": max(1, min(int(io_qd), 64)), "turbo_ssd": False, "turbo_threshold": turbo_threshold, "vram_ranks": 0, "ram_ranks": 0,
         "vram_prefix_bytes": 0, "ram_prefix_bytes": 0, "ssd_bytes": 0, "dyn_slots": 0, "slot_bytes": rt.max_slab, "dyn_bytes": 0, "ring_slots": 0,
         "ring_bytes": 0, "vram_fixed": 0, "vram_total_planned": 0, "host_fixed": 0, "ram_total_planned": 0, "vram_budget": 0, "ram_budget": 0}
    notes = p["notes"]
    # ---- VRAM: the card minus a margin, or the user's budget
    vram_total = int(vram_bytes) * max(1, int(num_gpus))
    margin_total = VRAM_MARGIN_MIB * MIB
    p["vram_budget"] = vram_budget if vram_budget else (vram_total - margin_total if vram_total > margin_total else 0)
    if vram_budget and vram_budget > vram_total:
        notes.append("--vram-budget-gib is above what the card has free; using what is free")
        p["vram_budget"] = vram_total
    pool_mode = pool == "on" or (pool == "auto" and p["vram_budget"] <= POOL_AUTO_MAX)
    # 7 MLA layers, and the MTP layer's own cache row when the sidecar is loaded (in the static layout `mtp_vram` already holds the sidecar's cache)
    n_mla_bytes = LATENT_BYTES_PER_TOKEN + (576 * 4 if (mtp_file_bytes and pool_mode) else 0)
    latent = (int(kv_rows) if kv_rows else int(ctx)) * n_mla_bytes
    lrows = min(int(logits_rows), int(chunk)) if logits_rows and logits_rows > 0 else int(chunk)
    act = int(chunk) * ACT_EXTRA_BYTES + lrows * VOCAB * 4 + ACT_FIXED_MIB * MIB
    # pool mode (ling32_tier_planner.hpp): a card up to POOL_AUTO_MAX holds one LRU pool; it uses the card more tightly (256 MiB reserve on the auto budget, 1 % slack, fixed needs 512 MiB lower)
    # the sidecar: in pool mode the engine takes its bytes out of the pool (below); with the static layout the engine counts nothing, and this planner keeps the whole sidecar estimate in the fixed
    # bytes (`mtp_vram`) so that a machine at the edge of tier A gets the tier it will really have
    p["vram_fixed"] = (CUDA_CTX_MIB * MIB + CUDA_SCRATCH_MIB * MIB + TRUNK_BYTES + latent + KDA_STATE_BYTES + act + (LOOKAHEAD_BYTES if prefetch else 0) + int(vision_vram)
                       + (0 if pool_mode else int(mtp_vram)))
    if pool_mode:
        if not vram_budget:
            p["vram_budget"] = vram_total - POOL_RESERVE_MIB * MIB if vram_total > POOL_RESERVE_MIB * MIB else 0
        p["vram_fixed"] -= min(p["vram_fixed"], POOL_FIXED_CREDIT_MIB * MIB)
    p["kv_rows"] = int(kv_rows)
    margin = p["vram_budget"] // (POOL_MARGIN_DIV if pool_mode else ALLOCATOR_SLACK_DIV)
    free_experts = p["vram_budget"] - p["vram_fixed"] - margin if p["vram_budget"] > p["vram_fixed"] + margin else 0
    # ---- RAM
    ram_explicit = ram_budget != 0
    ram_cap = ram_budget if ram_explicit else (ram_bytes - ram_headroom if ram_bytes > ram_headroom else 0)
    if tier == "nvme" and not ram_explicit:
        ram_cap = min(ram_cap, NVME_DEFAULT_RAM_GIB * GIB)
        notes.append("--tier nvme without --ram-budget-gib: assuming a 16 GiB RAM budget")
    if ram_explicit and ram_budget > ram_bytes:
        ram_cap = ram_bytes
        notes.append("--ram-budget-gib is above the available RAM; using the available RAM")
    p["ram_budget"] = ram_cap
    p["host_fixed"] = HOST_FIXED_MIB * MIB + int(vision_host)
    if pool_mode and mtp_in_pool and mtp_expert_bytes:
        p["host_fixed"] += int(mtp_expert_bytes)                  # the sidecar's experts sit in the pinned block of the store
    ram_free =ram_cap - p["host_fixed"] if ram_cap > p["host_fixed"] else 0
    # ---- Mode A?
    if tier not in ("hybrid", "nvme") and free_experts >= rt.total:
        p.update(mode="A", vram_ranks=rt.n_exp, vram_prefix_bytes=rt.total, vram_total_planned=p["vram_fixed"] + rt.total, ok=True, prefetch=False)
        return p
    if tier == "vram":
        p["error"] = (f"--tier vram: the card cannot hold everything (needs {(p['vram_fixed'] + rt.total) // GIB} GiB, budget {p['vram_budget'] // GIB} GiB)")
        return p
    # ---- B or C: the card holds a dynamic pool and the hot prefix
    dyn_target = min(DYN_TARGET_MIB * MIB, p["vram_budget"] // 8)
    slots = int(dyn_target // max(1, rt.max_slab))
    slots = max(DYN_SLOTS_MIN, min(slots, DYN_SLOTS_MAX))
    dyn_bytes = slots * rt.max_slab
    p.update(pool_mode=bool(pool_mode), dyn_big=0, slot_small=0)
    if pool_mode:
        # the whole free part of the card is the pool; the sidecar's resident bytes (its file less the experts the store serves) and 200 MiB of buffers come out of it
        mtp_resident = (mtp_file_bytes - mtp_expert_bytes) if (mtp_in_pool and mtp_file_bytes > mtp_expert_bytes) else mtp_file_bytes
        mtp_cost = mtp_resident + 200 * MIB if mtp_file_bytes else 0
        pool_free = free_experts - mtp_cost if free_experts > mtp_cost else 0
        slots = max(POOL_SLOTS_MIN, min(int(pool_free // max(1, rt.max_slab)), POOL_SLOTS_MAX))
        dyn_bytes = slots * rt.max_slab
        if 0 < SMALL_SLAB_BYTES < rt.max_slab:
            nbig = max(24, min(64, slots // 80))                  # two size classes: nearly every expert fits the small slot, the few biggest get a small arena of max_slab slots
            bigbytes = nbig * rt.max_slab
            nsmall = (pool_free - bigbytes) // SMALL_SLAB_BYTES if pool_free > bigbytes else 0
            slots = max(POOL_SLOTS_MIN, min(int(nsmall) + nbig, POOL_SLOTS_MAX))
            dyn_bytes = (slots - nbig) * SMALL_SLAB_BYTES + bigbytes
            p.update(dyn_big=nbig, slot_small=SMALL_SLAB_BYTES)
    p["dyn_slots"] = slots
    p["dyn_bytes"] = dyn_bytes
    prefix_budget = free_experts - p["dyn_bytes"] if free_experts > p["dyn_bytes"] else 0
    p["vram_ranks"] = 0 if pool_mode else rt.ranks_fitting(prefix_budget)
    p["vram_prefix_bytes"] = rt.bytes_of_ranks(p["vram_ranks"])
    rest = rt.total - p["vram_prefix_bytes"]
    p["vram_total_planned"] = p["vram_fixed"] + p["dyn_bytes"] + p["vram_prefix_bytes"] + margin
    if p["vram_total_planned"] > p["vram_budget"]:
        notes.append("the VRAM budget is below the engine's fixed needs: the hot prefix is empty, every expert comes through the dynamic slots")
    b_fits = ram_free >= rest
    if tier == "hybrid" and not b_fits:
        p["error"] = (f"--tier hybrid: the experts that do not fit the card ({rest // GIB} GiB) do not fit the RAM budget ({ram_free // GIB} GiB)")
        return p
    if tier != "nvme" and b_fits:
        p["mode"] = "B"
        p["lookahead_k"] = 4
        if prefetch_width < 0:
            p["prefetch_width"] = 4
        p.update(ram_ranks=rt.n_exp - p["vram_ranks"], ram_prefix_bytes=rest, ssd_bytes=0, ring_slots=0, ram_total_planned=p["host_fixed"] + rest, ok=True)
        return p
    # Mode C
    p["mode"] = "C"
    p["lookahead_k"] = 4
    if prefetch_width < 0:
        p["prefetch_width"] = 4
    p["turbo_ssd"] = bool(turbo_ssd)
    ring_bytes = RING_BIG_MIB * MIB if ram_free >= 6 * GIB else RING_SMALL_MIB * MIB
    p["ring_slots"] = max(2 * p["io_qd"] + 8, int(ring_bytes // max(1, rt.max_slab)))
    p["ring_bytes"] = p["ring_slots"] * rt.max_slab
    warm_budget = ram_free - p["ring_bytes"] - 256 * MIB if ram_free > p["ring_bytes"] + 256 * MIB else 0
    total_ranks = rt.ranks_fitting(p["vram_prefix_bytes"] + warm_budget)
    p["ram_ranks"] = max(0, total_ranks - p["vram_ranks"])
    p["ram_prefix_bytes"] = rt.bytes_of_ranks(total_ranks) - p["vram_prefix_bytes"]
    p["ssd_bytes"] = rt.total - p["vram_prefix_bytes"] - p["ram_prefix_bytes"]
    p["ram_total_planned"] = p["host_fixed"] + p["ring_bytes"] + p["ram_prefix_bytes"]
    p["ok"] = True
    if p["ssd_bytes"] == 0:
        notes.append("everything fits the card and the RAM: Mode C degenerates to Mode B (no SSD reads)")
    return p


def describe(p: dict) -> str:
    """The engine's one-line plan text (`TierPlan::describe`)."""
    ring = f", ring {p['ring_slots']} slots" if p["ring_slots"] else ""
    return (f"tier {tier_name(p['mode'])}: lookahead k={p['lookahead_k']}{'' if p['prefetch'] else ' (prefetch OFF)'}, VRAM {p['vram_ranks']} ranks/layer "
            f"({p['vram_prefix_bytes'] / GIB:.2f} GiB) + {p['dyn_slots']} dynamic slots ({p['dyn_bytes'] / GIB:.2f} GiB), RAM {p['ram_ranks']} ranks/layer "
            f"({p['ram_prefix_bytes'] / GIB:.2f} GiB){ring}, SSD {p['ssd_bytes'] / GIB:.2f} GiB{', TURBO-SSD' if p['turbo_ssd'] else ''}; "
            f"VRAM plan {p['vram_total_planned'] / GIB:.2f} of {p['vram_budget'] / GIB:.2f} GiB (fixed {p['vram_fixed'] / GIB:.2f}), "
            f"RAM plan {p['ram_total_planned'] / GIB:.2f} of {p['ram_budget'] / GIB:.2f} GiB{'' if p['ok'] else ' [NOT FEASIBLE]'}")


<<<<<<< Updated upstream
<<<<<<< Updated upstream
#: The card classes by NOMINAL size.  A card reports a little less than its name (a 16 GB card 15.9 GiB, a 24 GB card 23.5, a 32 GB card 31.4, a 48 GB card 47.5) and the launcher passes the memory free
#: after the desktop took its share, so each class starts well below its name: 14 GiB and up is a 16 GB card, 20 and up a 24 GB card, 27 and up a 32 GB card, 44 and up a 48 GB card.  No card is made in between.
CLASS_12_GIB = 11.5      # a real 12 GB card (3060 12G, 4070, 5070, 3080 12G: 11.6 to 12.0 GiB); the 11 GB cards (2080 Ti, 1080 Ti) and the 10 GB 3080 stay below it
CLASS_16_GIB = 14.0
CLASS_8_GIB = 7.5       # a real 8 GB card (3060 Ti, 3070, 4060: 7.6 to 8.0 GiB; the 6 GB cards stay below it).  The 8 GB class takes 2048 since L32-SMALL's loader-reserve fix (f-ling32-int 03006f62ed; the 3060 Ti 8 GB, tier C on Linux: prefill 1.2 to 2.0x, no OOM)
# Variant (c): with the engine's Windows planner headroom (STRATA_L32_WDDM_HEADROOM_MB 1536, f-ling32-int c966eccc17; WDDM over-commits cudaMalloc when the planner fills the card) the 12 GB class and up take
# 2048 with the regrow on in tier C on Windows too (the owner's 5070: 577-622 s at 2048 without the headroom, about 100-117 s with it), so there is no Windows exception for them.  The 8 GB class on Windows in tier C
# keeps the small chunk (untested with the headroom; its loader reserve needs the regrow on).  The plan is made with the engine's half-RAM pin cap on Windows (plan(..., pin_half=True), set by setup and the Terminal).
WINDOWS_TIER_C_CHUNK = 256   # the 8 GB class on Windows in tier C: the chunk the launcher passes there.  ONE constant
CLASS_8_TOP_GIB = 9.0   # the 9 and 10 GB cards are between the measured classes and keep 256
CLASS_24_GIB = 20.0
CLASS_32_GIB = 27.0
CLASS_48_GIB = 44.0


def small_card_class(vram_gib: float | None, card_gib: float | None = None, backend: str | None = None) -> bool:
    """A real 8 GB (CLASS_8_GIB up to CLASS_8_TOP_GIB) NVIDIA card, by the card's own size, else the memory free: the class whose chunk depends on the plan's tier on Windows (the 12 GB class and up take 2048 there too, with the engine's headroom)."""
    if str(backend or "").lower() in ("hip", "sycl", "metal"):
        return False
    size = max(float(vram_gib or 0.0), float(card_gib or 0.0))
    return CLASS_8_GIB <= size < CLASS_8_TOP_GIB


def chunk_for(vram_gib: float | None, unified: bool = False, backend: str | None = None, card_gib: float | None = None) -> int:
    """The prompt chunk the launcher starts the engine with, by the card's nominal class.  The activation buffers scale with it (0.6 GiB at 256, about 2 GiB at 2048), and on a card that runs the pool
    layout every byte of them is a pool slot, so a card with little memory takes a small chunk: the 8 and 12 GB classes 256.  But the layer-major span prefill runs sub-chunks of `--chunk` rows, so a
    small chunk multiplies the per-sub-chunk work and starves the tensor-core tiles: L32-CUDA measured on an RTX 5090 (tier B, plain decode unaffected) a 4062-token prompt 33 % slower and a
    32,496-token prompt 115 % slower at 256 than at the engine's default; L32-MID2 on an RTX 5070 Ti (16 GB, which reports 15.9 GiB) 870 tok/s prompt reading at 4K with 256 against 1343 with 1024
    (1525 with 2048) for 1 to 3 % better decode.  L32-CUDA then measured 1024 / 2048 / 4096 on an RTX 3090 and 4090 (24 GB, ctx 131072, tier B pool, PCIe 4.0 x16): 2048 reads a 16K prompt 19 % /
    24 % faster than 1024 and a 4K prompt 8 % faster for 0.7 / 2.6 % less decode, 4096 adds only 11 % more for 8 % less decode; a 120K prompt at 2048 ran through with no allocation failure (the lazy
    KV gives pool slots back as it grows).  The pool regrow (f-ling32-int 9d71124e4c: on NVIDIA wherever the chunk is 2048 or more, it gives the bigger chunk's scratch back to the pool after the prefill) took away the decode cost: on an RTX 3090
    24 GB decode +3.4 % and prefill +13 / +15 % at 4K / 16K, on an RTX A4000 16 GB prefill +21 / +18 % with decode flat (L32-SMALL, greedy ids identical).  L32-SMALL then measured the 12 GB class with the regrow: an RTX 5070 on PCIe 5.0 prefill 4K / 16K / 32K 595 / 583 / 493 tok/s at chunk 256 against 915 / 1237 / 1134 at 2048, decode 38.8 against 39.4; the same card on
    PCIe 4.0 x4 (tier C) 187 / 335 / 350 against 284 / 669 / 777, decode 10.9 against 11.0.  So on NVIDIA: the 6 GB and the 9 / 10 / 11 GB cards 256, the 8 GB class 2048 since L32-SMALL's loader-reserve fix (03006f62ed) and the 12 GB class 2048 (both 256 only on Windows in tier C, where the plan is made with the engine's half-RAM pin cap: the owner's 5070, 33,784 tokens, 83 tok/s at 256 against 54.5 at 2048, real SSD reads for the misses; on Linux the page cache serves them), the 12 GB class (11.5 GiB and up) and the 16 GB
    class and up the engine's own default 2048, from the 48 GB class the static layout keeps 1024 (a bigger chunk takes hot ranks).  AMD keeps 1024 below its 32 GB class (no regrow on a Radeon yet), Intel Arc 1024 below 20 GiB."""
    if unified or not vram_gib:
        return 1024
    if card_gib and float(card_gib) > vram_gib:      # the class is the card's own size where it is known (the memory free after the desktop took its share must not move a 12 GB card to the 11 GB class)
        vram_gib = float(card_gib)
    if str(backend or "").lower() == "hip" and vram_gib < CLASS_32_GIB:                     # AMD: the pool regrow (it gives the bigger chunk's scratch back after the prefill) is NVIDIA-only until it has run on a Radeon (L32-CUDA): the 16 and 24 GB classes keep 1024 (the 32 GB class is the engine's own default, the R9700 measurement)
        return 256 if vram_gib < CLASS_16_GIB else 1024
    if str(backend or "").lower() == "sycl" and vram_gib < CLASS_24_GIB:         # Intel Arc (L32-SYCL): 1024 on the 8 to 16 GiB cards (A750, B580); the 20 to 44 GiB class takes 2048 like everywhere
        return 1024
    if CLASS_8_GIB <= vram_gib < CLASS_8_TOP_GIB:
        return 2048
    if vram_gib < CLASS_12_GIB:
        return 256
    return 2048 if vram_gib < CLASS_48_GIB else 1024
=======
def chunk_for(vram_gib: float | None, unified: bool = False) -> int:
    """The prompt chunk the launcher starts the engine with.  The activation buffers scale with it (0.6 GiB at 256, about 2 GiB at 2048), and on a card that runs the pool layout every byte of
    them is a pool slot, so a card with little memory takes a small chunk: under 16 GB 256 (P2 ran 8-16 GB plans at 256).  But the layer-major span prefill runs sub-chunks of `--chunk` rows,
    so a small chunk multiplies the per-sub-chunk work and starves the tensor-core tiles: L32-CUDA measured on an RTX 5090 (tier B, plain decode unaffected) a 4062-token prompt 33 % slower
    and a 32,496-token prompt 115 % slower at 256 than at the engine's default.  So 16 to 30 GB: 1024 (about 0.45 GiB, 100 slots of the pool, for a much faster long prefill; to be measured on a
    24 GB card), 30 to 48 GB: the engine's own default (2048), from 48 GB the static layout keeps 1024 (a bigger chunk takes hot ranks)."""
    if unified or not vram_gib:
        return 1024
=======
def chunk_for(vram_gib: float | None, unified: bool = False) -> int:
    """The prompt chunk the launcher starts the engine with.  The activation buffers scale with it (0.6 GiB at 256, about 2 GiB at 2048), and on a card that runs the pool layout every byte of
    them is a pool slot, so a card with little memory takes a small chunk: under 16 GB 256 (P2 ran 8-16 GB plans at 256).  But the layer-major span prefill runs sub-chunks of `--chunk` rows,
    so a small chunk multiplies the per-sub-chunk work and starves the tensor-core tiles: L32-CUDA measured on an RTX 5090 (tier B, plain decode unaffected) a 4062-token prompt 33 % slower
    and a 32,496-token prompt 115 % slower at 256 than at the engine's default.  So 16 to 30 GB: 1024 (about 0.45 GiB, 100 slots of the pool, for a much faster long prefill; to be measured on a
    24 GB card), 30 to 48 GB: the engine's own default (2048), from 48 GB the static layout keeps 1024 (a bigger chunk takes hot ranks)."""
    if unified or not vram_gib:
        return 1024
>>>>>>> Stashed changes
    if vram_gib < 16:
        return 256
    if vram_gib < 30:
        return 1024
    return 2048 if vram_gib < 48 else 1024
<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes


def engine_chunk(device_gib: float | None) -> int:
    """The prefill chunk the engine picks itself when it gets no `--chunk` (f-ling32-int 2b47393e1, by the card's total memory): 4096 from 70 GiB, 2048 from 30 GiB, else 1024.  Measured by
    L32-CUDA on an RTX PRO 6000 in Mode A: prefill 4K 1,874 -> 3,131 tok/s, 16K 1,638 -> 2,629 tok/s.  Activation memory scales with it (about 0.6 MB a token, the logits buffer
    chunk x 157,184 x 4 B = 2.6 GB at 4096, about 58 KB a token of KDA scratch)."""
    g = float(device_gib or 0.0)
    return 4096 if g >= 70.0 else 2048 if g >= 30.0 else 1024


def mtp_bytes(ctx: int, k_max: int = MTP_DEFAULT_BLOCK, sidecar_bytes: int = MTP_SIDECAR_BYTES) -> int:
    """What a start with the MTP sidecar adds on the card: the file itself, the MTP layer's latent cache (2,304 B a context token), the KDA snapshot ring (70 MiB a K) and its buffers."""
    return int(sidecar_bytes) + int(ctx) * MTP_CACHE_BYTES_PER_TOKEN + int(k_max) * MTP_SNAPSHOT_BYTES_PER_K + MTP_ACT_BYTES


def vision_encoder(vram_gib: float | None, *, unified: bool = False, pool_gib: float | None = None, device: str = "auto") -> dict:
    """Where the picture encoder runs and what it takes: {"device": "gpu" | "cpu", "vram_bytes", "host_bytes"}.  The engine's rule (`vision_default_backend`): the GPU encoder on a card of
    24 GiB or more (829 MiB of weights on the card, plus the activations of a big picture), the CPU encoder below it (about 1 GiB of host memory); `device` "gpu" / "cpu" is the
    person's choice (`--vision gpu|cpu`).  A unified-memory pool is one memory: a pool of 24 GiB or more takes the GPU encoder, and its bytes come out of the pool."""
    size = float(pool_gib if unified and pool_gib is not None else (vram_gib or 0.0))
    gpu = (device == "gpu") or (device != "cpu" and size >= VISION_GPU_MIN_GIB)
    if gpu:
        return {"device": "gpu", "vram_bytes": VISION_WEIGHTS_BYTES + VISION_GPU_ACT_BYTES, "host_bytes": 0}
    return {"device": "cpu", "vram_bytes": 0, "host_bytes": VISION_CPU_HOST_BYTES}


#: A discrete card of this many GiB or less starts without the MTP sidecar by default: the file takes room the expert pool needs there (owner, 2026-12-01).  A machine with one memory pool
#: (a Strix, a Spark, a Mac) is not a "12 GB card" and keeps it.
MTP_SMALL_CARD_GIB = 12.0


def mtp_small_card(vram_gib: float | None, unified: bool = False) -> bool:
    """Is this a discrete card of 12 GB or less (its memory known and not one shared pool)."""
    return (not unified) and vram_gib is not None and 0 < float(vram_gib) <= MTP_SMALL_CARD_GIB


def mtp_wanted(word: str | None, *, default_on: bool = False, vram_gib: float | None = None, unified: bool = False) -> bool:
    """Is the MTP sidecar in this start.  `--mtp on` / `--mtp off` (`word`) are the person's and win.  Nothing said: the family default (`ling32_family.DEFAULT_MTP`, passed as `default_on`): ON in
    every tier when the sidecar is there, EXCEPT on a discrete card of 12 GB or less (`mtp_small_card`), where it is off by default.  The planner counts the sidecar's memory only when this is
    True (`plan(mtp=...)`), so a small card's expert pool gets the room back."""
    if word == "on":
        return True
    if word == "off":
        return False
    return bool(default_on) and not mtp_small_card(vram_gib, unified)


def mtp_mode(word: str | None, *, default_on: bool = False, vram_gib: float | None = None, unified: bool = False) -> str:
    """The MTP word of a start: "off" (`--mtp off`, or the default on a card of 12 GB or less), "on" (`--mtp on`: forced, the engine loads the sidecar), "auto" (nothing said, or `--mtp auto`:
    the engine decides at start, `--mtp-auto FILE`)."""
    if not mtp_wanted(word, default_on=default_on, vram_gib=vram_gib, unified=unified):
        return "off"
    return "on" if word == "on" else "auto"


MTP_AUTO_NOTE = ("MTP: auto. The engine decides at start whether the sidecar pays here: it is loaded when the whole model is in video memory (or in one memory pool), never in tier C, and in "
<<<<<<< Updated upstream
<<<<<<< Updated upstream
                 "tier B only when the card holds a big pool of experts (4500 or more) over a link of 16 GB/s or more (or, with no pool figure, a link of 32 GB/s or more); the status line says which it chose. "
                 "--mtp on forces it, --mtp off leaves it out.")
=======
                 "tier B only when the card's link to the system memory is fast (32 GB/s or more); the status line says which it chose. --mtp on forces it, --mtp off leaves it out.")
>>>>>>> Stashed changes
=======
                 "tier B only when the card's link to the system memory is fast (32 GB/s or more); the status line says which it chose. --mtp on forces it, --mtp off leaves it out.")
>>>>>>> Stashed changes


def mtp_status_line(spec: str | None, h2d_gbps: float | None, mode: str | None = "auto") -> str:
    """One plain line for the status: what the engine chose and why, from its INFO (`spec=off|mtp`, `h2d_gbps=`).  Only measured figures are in it."""
    on = str(spec) == "mtp"
    link = f"link {h2d_gbps:.0f} GB/s" if h2d_gbps else None
    if mode == "on":
        return "MTP: on (forced)" if on else "MTP: off"
    if on:
        return f"MTP: on (auto: {link})" if link else "MTP: on (auto)"
<<<<<<< Updated upstream
<<<<<<< Updated upstream
    return f"MTP: off (auto: it does not pay on this card, link {h2d_gbps:.0f} GB/s)" if h2d_gbps else "MTP: off (auto)"
=======
    return f"MTP: off (auto: {h2d_gbps:.0f} GB/s link: no gain)" if h2d_gbps else "MTP: off (auto)"
>>>>>>> Stashed changes
=======
    return f"MTP: off (auto: {h2d_gbps:.0f} GB/s link: no gain)" if h2d_gbps else "MTP: off (auto)"
>>>>>>> Stashed changes


def plan(vram_gib: float | None, ram_gib: float, *, unified: bool = False, tier: str = "auto", vram_budget_gib: float = 0.0, ram_budget_gib: float = 0.0,
         turbo_ssd: bool = False, ctx: int | None = None, chunk: int | None = None, prefetch: bool = True, vision: bool = False, vision_device: str = "auto",
         gpu_cap_gib: float | None = None, ram_floor_gib: float | None = None, mtp: bool = False, spec_block: int | None = None, backend: str | None = None, card_gib: float | None = None, pin_half: bool = False) -> dict:
    """The tier plan for a PC.  `mtp`: the sidecar is in the start (`mtp_bytes`: the file, its cache for `ctx`, the snapshot ring for `spec_block`, default 4), counted on the card in every tier.  `gpu_cap_gib` (a Windows iGPU such as Strix Halo, L32-HIP's measurements; `probe_cap(engine)` gets it: `strata-ling32 --probe-cap`): the most one process can
    allocate for the GPU in all (about 63 GiB on a 96 GiB carve-out; what DXGI and hipMemGetInfo say is wrong).  The rule of the engine's `--tier auto` on such a GPU: the card budget is
    `min(free, cap - 4 GiB)` (the engine keeps 4 GiB), the RAM tier is the available RAM less 8 GiB (the floor, `ram_floor_gib`) less 1.5 GiB, and the RAM tier is NOT counted against the
    cap (the engine registers ordinary pages with hipHostRegister; only the ring / staging, about 1 GiB, is hipHostMalloc and counts with the card).  Budgets the person gave win.  `vram_gib` is the card's free memory in GiB (None: no card); `ram_gib` the available RAM in GiB; with `unified` True `ram_gib` is the one
    pool (what the GPU can map) and `vram_gib` is ignored.  `tier` is the person's word: auto, A, B, C (or the engine's vram / hybrid / nvme).  Returns plan_tier()'s dict plus
    `tier` (the mode letter), `vram_gb` / `ram_gb` / `ssd_gb` (GB placed in each, the Hy4 table's words), `unified`, `chunk`, `ctx`."""
    if mtp == "auto":
<<<<<<< Updated upstream
<<<<<<< Updated upstream
        # `--mtp auto`: the engine loads the sidecar in tier A and in one memory pool, never in tier C, and in tier B only with a big card pool (4500 experts and more) over a link it measures at start (16 GB/s and more).  The plan
        # counts it where it is certain (A, unified) and leaves it out otherwise (the common PCIe 4.0 card does not load it), with one note.
        args = dict(unified=unified, tier=tier, vram_budget_gib=vram_budget_gib, ram_budget_gib=ram_budget_gib, turbo_ssd=turbo_ssd, ctx=ctx, chunk=chunk, prefetch=prefetch,
                    vision=vision, vision_device=vision_device, gpu_cap_gib=gpu_cap_gib, ram_floor_gib=ram_floor_gib, spec_block=spec_block, backend=backend, card_gib=card_gib)
=======
=======
>>>>>>> Stashed changes
        # `--mtp auto`: the engine loads the sidecar in tier A and in one memory pool, never in tier C, and in tier B only over a fast link it measures at start (32 GB/s and more).  The plan
        # counts it where it is certain (A, unified) and leaves it out otherwise (the common PCIe 4.0 card does not load it), with one note.
        args = dict(unified=unified, tier=tier, vram_budget_gib=vram_budget_gib, ram_budget_gib=ram_budget_gib, turbo_ssd=turbo_ssd, ctx=ctx, chunk=chunk, prefetch=prefetch,
                    vision=vision, vision_device=vision_device, gpu_cap_gib=gpu_cap_gib, ram_floor_gib=ram_floor_gib, spec_block=spec_block)
<<<<<<< Updated upstream
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes
        base = plan(vram_gib, ram_gib, mtp=False, **args)
        if base["ok"] and (base["mode"] == "A" or unified):
            got = plan(vram_gib, ram_gib, mtp=True, **args)
            got["mtp"]["mode"] = "auto"
            return got
        base["mtp"]["mode"] = "auto"
        if base["ok"] and base["mode"] == "B":
            base["notes"].append(MTP_AUTO_NOTE)
        return base
    n = DEFAULT_CONTEXT if ctx is None else int(ctx)
    enc = vision_encoder(vram_gib, unified=unified, pool_gib=ram_gib, device=vision_device) if vision else None
    ev, eh = (enc["vram_bytes"], enc["host_bytes"]) if enc else (0, 0)
    mv = mtp_bytes(n, spec_block or MTP_DEFAULT_BLOCK) if mtp else 0
    engine_tier = TIER_FLAG.get(tier, tier)
    if engine_tier not in ("auto", "vram", "hybrid", "nvme"):
        raise ValueError(f"tier must be auto, A, B or C (got {tier!r})")
    if unified and not gpu_cap_gib:
        pool = float(ram_gib)
        ch = chunk or chunk_for(None, True)
        card_gib = max(0.0, pool - UMA_RESERVE_GIB)
        got = plan_tier(int(card_gib * GIB), 0, tier="auto" if engine_tier in ("auto", "vram") else "nvme", vram_budget=int(card_gib * GIB) if card_gib else 0,
                        ram_budget=2 * GIB if engine_tier == "nvme" else 0, turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch, vision_vram=ev + eh + mv, vision_host=0)
        if got["mode"] != "A" and engine_tier in ("auto", "hybrid"):
            # one pool: nothing is "pinned RAM beside the card", the rest of the file is read from the SSD through the ring
            got = plan_tier(int(card_gib * GIB), 0, tier="nvme", vram_budget=int(card_gib * GIB), ram_budget=2 * GIB, turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch,
                            vision_vram=ev + eh + mv, vision_host=0)
            got["notes"].append("one memory pool: the part of the file that does not fit it is read from the SSD")
    else:
        ch = chunk or chunk_for(vram_gib, backend=backend, card_gib=card_gib)
        ram_hw = float(ram_gib)
        if gpu_cap_gib:
            # the engine hands plan_tier these as HARDWARE (its own 600 MiB margin and 6 GiB headroom come on top): card = min(free, cap - 4 GiB), RAM = available - 8 GiB floor - 1.5 GiB
            free = float(vram_gib) if vram_gib else float(gpu_cap_gib)
            vram_gib = max(0.0, min(free, float(gpu_cap_gib) - IGPU_CAP_RESERVE_GIB))
            ram_hw = max(0.0, ram_hw - (ram_floor_gib if ram_floor_gib is not None else IGPU_RAM_FLOOR_GIB) - IGPU_RAM_TIER_EXTRA_GIB)
        if gpu_cap_gib:                                           # a Windows iGPU: the measured layout of that card (L32-HIP)
            got = plan_tier(int((vram_gib or 0.0) * GIB), int(ram_hw * GIB), tier=engine_tier, vram_budget=int(vram_budget_gib * GIB), ram_budget=int(ram_budget_gib * GIB),
                            turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch, vision_vram=ev + mv, vision_host=eh)
        else:                                                     # a discrete card: the engine's current rules (pool mode up to 32.5 GiB of budget, lazy KV, 32 logits rows, the sidecar's bytes)
            got = plan_tier(int((vram_gib or 0.0) * GIB), int(ram_hw * GIB), tier=engine_tier, vram_budget=int(vram_budget_gib * GIB), ram_budget=int(ram_budget_gib * GIB),
                            turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch, vision_vram=ev, vision_host=eh, pool="auto", kv_init=KV_INIT_ROWS,
                            logits_rows=SERVE_LOGITS_ROWS, mtp_file_bytes=MTP_SIDECAR_BYTES if mtp else 0, mtp_expert_bytes=MTP_EXPERT_BYTES if mtp else 0, mtp_vram=mv)
<<<<<<< Updated upstream
<<<<<<< Updated upstream
            if chunk is None and ch == 2048 and pin_half and small_card_class(vram_gib, card_gib, backend) and plan_tier(
                    int((vram_gib or 0.0) * GIB), int(min(ram_hw, float(ram_gib) / 2.0) * GIB), tier=engine_tier, vram_budget=int(vram_budget_gib * GIB), ram_budget=int(ram_budget_gib * GIB),
                    turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch, vision_vram=ev, vision_host=eh, pool="auto", kv_init=KV_INIT_ROWS,
                    logits_rows=SERVE_LOGITS_ROWS, mtp_file_bytes=MTP_SIDECAR_BYTES if mtp else 0, mtp_expert_bytes=MTP_EXPERT_BYTES if mtp else 0, mtp_vram=mv)["mode"] == "C":
                # Windows (pin_half), the tier predicted with the engine's pin cap (half of the system RAM) is C: the small chunk; the plan itself keeps the real RAM (the chunk is the only change).  The misses are real SSD reads there (NO_BUFFERING) and the larger scratch takes pool slots, so the hit rate costs I/O (the owner's 5070, tier C
                # on a 64 GB Windows PC, 33,784 tokens: 83 tok/s at 256, 54.5 at 2048).  On Linux the page cache serves the misses and 2048 wins in tier C too (the 3060 Ti 8 GB, 62 GB RAM: 1.2 to 2.0x)
                ch = WINDOWS_TIER_C_CHUNK
                got = plan_tier(int((vram_gib or 0.0) * GIB), int(ram_hw * GIB), tier=engine_tier, vram_budget=int(vram_budget_gib * GIB), ram_budget=int(ram_budget_gib * GIB),
                                turbo_ssd=turbo_ssd, ctx=n, chunk=ch, prefetch=prefetch, vision_vram=ev, vision_host=eh, pool="auto", kv_init=KV_INIT_ROWS,
                                logits_rows=SERVE_LOGITS_ROWS, mtp_file_bytes=MTP_SIDECAR_BYTES if mtp else 0, mtp_expert_bytes=MTP_EXPERT_BYTES if mtp else 0, mtp_vram=mv)
=======
>>>>>>> Stashed changes
=======
>>>>>>> Stashed changes
    if gpu_cap_gib and not unified and got["ok"] and got["mode"] != "A":
        counted = got["vram_total_planned"] + got["ring_bytes"]                                # the card part and the ring / staging count against the cap; the RAM tier does not
        if counted > (gpu_cap_gib - IGPU_CAP_RESERVE_GIB) * GIB:
            got["notes"].append(f"the card part and the ring need {counted / GIB:.1f} GiB of the {gpu_cap_gib:g} GiB this GPU can allocate (the engine keeps {IGPU_CAP_RESERVE_GIB:g} GiB); lower --vram-budget-gib")
    got["mtp"] = {"on": bool(mtp), "mode": "on" if mtp else "off", "vram_mib": round(mv / MIB), "k_max": (spec_block or MTP_DEFAULT_BLOCK) if mtp else None}
    got["gpu_cap_gib"] = gpu_cap_gib
    got["tier"] = got["mode"] if got["ok"] else None            # an impossible choice (--tier A on a small card) has no tier: the error says why
    got["unified"] = bool(unified)
    got["chunk"], got["ctx"] = ch, n
    got["vision"] = {"on": bool(enc), "device": enc["device"] if enc else None, "vram_mib": round((enc or {}).get("vram_bytes", 0) / MIB), "host_mib": round((enc or {}).get("host_bytes", 0) / MIB)}
    got["vram_gb"] = round((got["vram_prefix_bytes"] + got["dyn_bytes"]) / 1e9, 2)
    got["ram_gb"] = round((got["ram_prefix_bytes"] + got["ring_bytes"]) / 1e9, 2)
    got["ssd_gb"] = round(got["ssd_bytes"] / 1e9, 2)
    if chunk is None and got["ok"] and got["mode"] == "A" and not gpu_cap_gib:
        # everything is on the card: the engine's own larger chunk (faster prefill, measured in Mode A) costs no expert, so use it when the plan still is Mode A with it; in tiers B and C a
        # bigger chunk would take hot ranks from the card, and those plans keep the small chunk (nothing measured says the bigger one pays there)
        top = engine_chunk(ram_gib if unified else vram_gib)
        for big in [c for c in (top, 2048) if got["chunk"] < c <= top]:                  # the engine's own, else half of it: the largest that still keeps every expert on the card
            again = plan(vram_gib, ram_gib, unified=unified, tier=tier, vram_budget_gib=vram_budget_gib, ram_budget_gib=ram_budget_gib, turbo_ssd=turbo_ssd, ctx=ctx, chunk=big,
                         prefetch=prefetch, vision=vision, vision_device=vision_device, gpu_cap_gib=gpu_cap_gib, ram_floor_gib=ram_floor_gib, mtp=mtp,
                         spec_block=spec_block, backend=backend, card_gib=card_gib)
            if again["ok"] and again["mode"] == "A":
                return again
    return got


#: Expert skip (the engine's `--skip-tau T`, f-ling32-int c966eccc17; env STRATA_L32_SKIP_TAU): at decode and speculative-verify rows only, a token's routed experts whose routing-weight share is below T are dropped (the top expert
#: is always kept, the weights are rescaled).  NOT exact.  One level, "medium" = 0.05 (L32-CUDA, an RTX 3090 24 GB, PCIe 4.0, tier B, ctx 131072, plain decode: 0 / 0.03 / 0.05 / 0.08 = 53.0 / 53.5 / 58.0 / 70.8 tok/s;
#: top-1 agreement with the unpruned run 100 / 98-100 / 97.5-98 %, mean KL 1e-4 / 1e-3 / 1.6e-2: medium is +9 to 10 % for about 1 word in 60 different on code).  Off by default; the person turns it on.
SKIP_TAU_MEDIUM = 0.05
EXPERT_SKIP_WORDS = ("off", "medium")
EXPERT_SKIP_NOTE = "Faster, slightly less exact (about 1 word in 60 differs)."
EXPERT_SKIP_NO_ENGINE = frozenset({"metal"})     # the Mac's engine has no skip kernel (0.2.26, owner 2026-12-04: every other Ling engine is offered it, as the desktop app does)


def expert_skip_applies(backend: str | None, card_gib: float | None = None, tier: str | None = None, platform: str | None = None) -> bool:
    """Is the expert skip offered here: every Ling engine except the Mac's (Metal), on any card, tier and platform (measured: an RTX 3090 on Linux in tier B, +9 to 10 %; an RTX 5070 12 GB on Windows in tier C, +9 to 11 %).
    It stays opt-in and off by default.  `card_gib`, `tier` and `platform` are accepted for the callers that pass them and no longer matter."""
    return str(backend or "cuda").lower() not in EXPERT_SKIP_NO_ENGINE


def skip_tau_args(word: str | None, backend: str | None, card_gib: float | None = None, tier: str | None = None, platform: str | None = None) -> list[str]:
    """`--skip-tau 0.05` when the person chose "medium" and the expert skip is offered here, else nothing."""
    if str(word or "").lower() == "medium" and expert_skip_applies(backend, card_gib, tier, platform):
        return ["--skip-tau", f"{SKIP_TAU_MEDIUM:g}"]
    return []


def tier_args(*, tier: str = "auto", vram_budget_gib: float = 0.0, ram_budget_gib: float = 0.0, turbo_ssd: bool = False, cpu_coexec: int = 0,
              map_experts: bool = False) -> list[str]:
    """The engine flags for the person's choices, and nothing for the defaults (the engine plans by itself, with the rules above)."""
    out: list[str] = []
    engine_tier = TIER_FLAG.get(tier, tier)
    if engine_tier != "auto":
        out += ["--tier", engine_tier]
    if vram_budget_gib and vram_budget_gib > 0:
        out += ["--vram-budget-gib", f"{vram_budget_gib:g}"]
    if ram_budget_gib and ram_budget_gib > 0:
        out += ["--ram-budget-gib", f"{ram_budget_gib:g}"]
    if turbo_ssd:
        out += ["--turbo-ssd"]
    if cpu_coexec and cpu_coexec > 0:
        out += ["--cpu-coexec", str(int(cpu_coexec))]
    if map_experts:
        out += ["--map-experts"]
    return out


MTP_NOTE = ("MTP drafts several tokens per step: the model's own multi-token-prediction layer proposes them and the model checks them in one pass, so the answers are the same. It is on by "
            "default; it adds a small file (next to the model) and a little cache to graphics memory, and --mtp off turns it off.")
MTP_SMALL_CARD_NOTE = ("A card of 12 GB or less starts without MTP by default: its sidecar takes memory the experts need there. --mtp on starts with it anyway, --mtp off is the default here.")
MTP_NOTE_TIERED = ("MTP in tier B or C: it drafts several tokens per step and the model checks them in one pass; the engine's controller falls back to one draft by itself when that does not pay. "
                   "--mtp off turns it off.")
TURBO_SSD_NOTE = ("--turbo-ssd: faster, may change answers. In tier C the engine skips a cold expert read from the SSD once the experts already in memory cover enough of the routing "
                  "weight, so the same prompt can give a different reply than without it. Off unless you ask.")


def parse_probe_cap(text: str) -> dict:
    """`gpu_alloc_cap_gib=63.0 runtime_total_gib=107.9` (the one line of `strata-ling32 --probe-cap`) -> {"gpu_alloc_cap_gib": 63.0, "runtime_total_gib": 107.9}; {} when there is none."""
    out: dict = {}
    for line in str(text or "").splitlines():
        for tok in line.split():
            key, eq, value = tok.partition("=")
            if eq and key in ("gpu_alloc_cap_gib", "runtime_total_gib"):
                try:
                    out[key] = float(value)
                except ValueError:
                    pass
    return out if "gpu_alloc_cap_gib" in out else {}


def probe_cap(exe, timeout: float = 120.0) -> float | None:
    """The most this process can allocate for the GPU, in GiB: `exe --probe-cap` (no model, a few seconds: it allocates 1 GiB pieces until the driver refuses and frees them).  None when the
    engine cannot be asked (an older one has no such flag, it fails, or it is not there).  On a discrete card the number is close to the card's size."""
    import subprocess
    if not exe:
        return None
    try:
        from strata_control.childenv import quiet_crash_env
        done = subprocess.run([str(exe), "--probe-cap"], capture_output=True, text=True, errors="replace", timeout=timeout, env=quiet_crash_env(dict(os.environ)))
    except (OSError, subprocess.SubprocessError):
        return None
    got = parse_probe_cap(done.stdout) if done.returncode == 0 else {}
    return got.get("gpu_alloc_cap_gib")


def disk_gb(vision: bool = True) -> float:
    """Disk the download takes: the one file, and the Vision shard when wanted."""
    return round(FILE_GB + (VISION_GB if vision else 0.0), 2)


def advise(vram_gib: float | None, ram_gib: float, *, unified: bool = False, disk_free_gb: float | None = None, ssd_gbps: float | None = None, tier: str = "auto",
           vram_budget_gib: float = 0.0, ram_budget_gib: float = 0.0, turbo_ssd: bool = False, ctx: int | None = None, vision: bool = True, vision_device: str = "auto", backend: str = "cuda",
           gpu_cap_gib: float | None = None, mtp: bool = False, card_gib: float | None = None, pin_half: bool = False) -> dict:
    """What the launcher shows for a PC: the plan, the speed class, the engine flags the choices need and the warnings (never a refusal).  `vision` (on by default, like the download
    set): the picture encoder's memory is in the plan (GPU encoder: 829 MiB of weights + activations on a card of 24 GiB or more; CPU encoder: about 1 GiB of host memory) and the
    Vision shard is in the disk need.  Returns {"plan", "tier", "speed", "args", "warnings", "fits", "download_gb"}."""
    p = plan(vram_gib, ram_gib, unified=unified, tier=tier, vram_budget_gib=vram_budget_gib, ram_budget_gib=ram_budget_gib, turbo_ssd=turbo_ssd, ctx=ctx, vision=vision,
             vision_device=vision_device, gpu_cap_gib=gpu_cap_gib, mtp=mtp, backend=backend, card_gib=card_gib, pin_half=pin_half)
    warns: list[str] = list(p["notes"])
    if not p["ok"]:
        warns.append(p["error"])
    from strata_control import ling32_family
    if backend not in ("cuda", "hip", "metal") and not (backend == "sycl" and ling32_family.sycl_available()):                 # the Intel switch: an Intel engine that is not shipped yet is told
        warns.append("Ling-3.2-Air runs on NVIDIA, AMD and Apple Silicon in this version; this backend has no engine yet")
    if not unified and not vram_gib:
        warns.append("no graphics card was found: the experts would all come through the SSD ring and the trunk would not fit")
    if p["mode"] == "C" and p["ok"]:
        warns.append(f"{p['ssd_gb']:.0f} GB of the experts are read from the SSD while it answers: slow ({SPEED_CLASS['C']})")
        if ssd_gbps is not None and ssd_gbps < SSD_MIN_GBPS:
            warns.append(f"this SSD reads {ssd_gbps:.1f} GB/s; tier C wants {SSD_MIN_GBPS:g} GB/s or more (an NVMe drive), it will be slower than measured")
    if p["mode"] == "B" and p["ok"]:
        warns.append(f"{p['ram_gb']:.0f} GB of the experts sit in RAM and cross the PCIe link while it answers: {SPEED_CLASS['B']}")
    if turbo_ssd:
        warns.append(TURBO_SSD_NOTE if p["mode"] == "C" else "--turbo-ssd only acts in tier C; this plan is not tier C, so it changes nothing")
    need = round(disk_gb(vision) + (round(MTP_SIDECAR_BYTES / 1e9, 2) if mtp else 0.0), 2)
    if disk_free_gb is not None and disk_free_gb < need + DISK_MARGIN_GB:
        warns.append(f"the files take {need:.0f} GB and {disk_free_gb:.0f} GB are free: free {need + DISK_MARGIN_GB - disk_free_gb:.0f} GB more or pick another folder")
    return {"plan": p, "tier": p["tier"], "speed": SPEED_CLASS[p["tier"]] if p["tier"] else "cannot run with these choices", "args": tier_args(tier=tier, vram_budget_gib=vram_budget_gib, ram_budget_gib=ram_budget_gib, turbo_ssd=turbo_ssd),
            "warnings": warns, "fits": p["ok"] and p["mode"] == "A", "download_gb": need}
