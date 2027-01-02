"""Which Qwen4-35B-A3B build and PLE table a PC gets, and where the memory goes: the one rule `strata launch`, setup, the serve start line and the app's estimate use.

Qwen4-35B-A3B comes as three `.strata` builds (Compact 11.49 GB, Balanced 22.64 GB, Ultra 28.08 GB) and a PLE n-gram table as a GGUF (Q4 11.52 GB or Q8_0 21.76 GB), plus a small MTP
sidecar, a Vision shard and a Loop file.  The rule, written after Ling's ling32_fit.py but much smaller, because the numbers live in ONE table each and the engine lanes refine them:

    build  by video memory (VRAM_BUILDS): Compact for a 12 to 16 GB card, Balanced for a 24 GB card, Ultra for 32 GB or more; a unified-memory pool (Mac, DGX Spark) takes the biggest build
           whose model and PLE table both fit the pool (UNIFIED_BUILDS reads the same bytes).
    ple    Q4 by default; Q8_0 when the RAM holds it as well (PLE_Q8_RAM_EXTRA_GIB over what Q4 needs), never on less.
    where  the build is placed on the card; what does not fit the card is held in RAM (hybrid); the PLE table is held in RAM (host side) on a discrete card, in the pool on a unified one.

Nothing here changes a start: the result is a recommendation and warnings (recommend, never force).  Figures marked MEASURED come from a run; the others are the first estimate and are
marked ESTIMATE so a lane that measures can change one line.
"""

from __future__ import annotations

GIB = 1 << 30
GIB_TO_GB = 1.073741824

FAMILY = "qwen4-35b-a3b"

# ---- the files (bytes; the sha256 pins are in qwen4_family.FILES) ----
#: the CURRENT pins (.strata v3 Compact and Balanced, 2026-12-10; Ultra stays v2): what a new install downloads and what the fit rule of a new install counts.
BUILD_BYTES = {"Compact": 15_262_613_504, "Balanced": 24_869_666_816, "Ultra": 28_078_309_376}
#: the earlier .strata v2 files of Compact and Balanced: still valid, runnable installs (qwen4_family.FILES_V2 has their SHA-256).  An installed v2 file is judged by these sizes (build_bytes).
BUILD_BYTES_V2 = {"Compact": 11_489_329_152, "Balanced": 22_636_199_936}
PLE_BYTES = {"Q4": 11_520_226_288, "Q8": 21_760_423_792}
MTP_BYTES = 375_226_368
VISION_BYTES = 893_190_144
LOOP_BYTES = 147_355_424
ORDER = ("Compact", "Balanced", "Ultra")          # smallest first: the builds the rule recommends from
#: the fourth build, Unsloth's UD-Q4_K_XL GGUF (owner, 2026-12-04): NEVER recommended by the rule, offered next to the three; ESTIMATE until Q4-GGUF sends the real sizes.  Its trunk is read
#: from the card like a build; shard 2 holds the PLE table (11.5 GB IQ4_NL), which the engine reads with --ple-gguf, so no separate PLE file is downloaded for it.
GGUF_BUILD = "UD-Q4_K_XL"


def _gguf_quant_names() -> tuple[str, ...]:
    """F11: single source of truth derived directly from `qwen4_family.GGUF_QUANTS` (menu builds first, then remaining quants)."""
    from strata_control import qwen4_family
    return tuple(dict.fromkeys((*qwen4_family.GGUF_BUILDS, *qwen4_family.GGUF_QUANTS)))


def __getattr__(name: str):
    if name == "GGUF_QUANT_NAMES":
        return _gguf_quant_names()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
GGUF_TRUNK_BYTES = 25_096_552_544          # shard 1 of the DEFAULT build (UD-Q4_K_XL Dynamic v3.5, the model without the PLE table), the real size; gguf_trunk_bytes(build) for each quant
GGUF_PLE_BYTES = 11_520_258_240            # shard 2: the per_layer_token_embd (IQ4_NL), the real size
GGUF_PLE_BYTES_BY_KIND = {"IQ4_NL": GGUF_PLE_BYTES, "Q5_1": 15_360_344_256, "Q8_0": 21_760_487_616}      # the PLE table of each type (qwen4_family.GGUF_PLE_SHARDS pins the same numbers)
GGUF_MMPROJ_BYTES = 902_822_144            # mmproj-BF16.gguf, the real size
GGUF_MTP_BYTES = 923 * 2 ** 20            # the BF16-route drafter runtime (#7779, built at install): 923 MiB on the card (the Unsloth Q8_0 sidecar's 1.95 GB is no longer used)
#: MEASURED (REL's real app-mode draft-layer build of 2026-12-04, C:\r0226rel2\sandbox\real-patched.log: "MTP draft layer: 1.72 / 1.72 GB", the tensor table "31 tensors, 1.717 GB, in 3 shards"): the BF16 `mtp.*` tensors the
#: install reads by range requests from the public Qwen repo at the pinned revision.  They are temporary; the runtime built from them is GGUF_MTP_BYTES (experts.bin 855,638,016 + dense.bin 69,106,688 = 924,744,704 B, the "882 MiB" of the scratch folder).
GGUF_MTP_DOWNLOAD_BYTES = 1_717_000_000      # what the install FETCHES for the draft layer of a UD GGUF build: the figure of the label and the plan
GGUF_MTP_FETCH_BYTES = GGUF_MTP_DOWNLOAD_BYTES
GGUF_VRAM_MIN_GIB = 25.4                   # C2: measured/metadata need for UD-Q4_K_XL (was 22.0)

# ---- THE table of the build rule: the video memory a card needs for each build (GiB, as the driver reports it: a 24 GB card shows about 23.99, a 32 GB card about 31.8) ----
#: ESTIMATE until a lane measures: Balanced (22.64 GB = 21.1 GiB) and Ultra (28.08 GB = 26.2 GiB) plus the engine's working memory and the K/V cache of the default context.
VRAM_BUILDS = {"Compact": 0.0, "Balanced": 22.0, "Ultra": 30.0}
#: cards below this much video memory still run Compact (the experts spill to RAM), with a plain warning
COMPACT_COMFORT_GIB = 11.5

# ---- memory terms (ESTIMATE; engine lanes refine) ----
DEFAULT_CONTEXT = 131072
#: The model is natively 1,048,576 tokens (Q4-1M proved it on UD-Q4_K_XL: needles at 256K, 512K and 1M, no crash, no cap): NO YaRN and no rope flags are ever added.  The default stays 128K.
CONTEXTS = [8192, 32768, 65536, 131072, 262144, 524288, 1048576]
MAX_CONTEXT = 1048576
#: ONE per-source maximum, in one place (0.2.27): the three UD GGUF builds and the .strata builds both go up to 1M now (kvgrow, the engine's elastic K/V, ran Compact and Ultra at 1M 3/3 on strata-q4-lite; in 0.2.26
#: the .strata builds stopped at 512K).  Setup, `strata launch`, the catalog row, the MCP row and the app's menu read these; app/host/src/lib/qwen4.ts mirrors them once and the host test pins it.
CONTEXTS_STRATA = list(CONTEXTS[:-1])        # the released engines take up to 512K on a .strata tier; 1M comes with the engines that have ENGINE_FEATURE_MIN["context_1m"] (contexts_for / max_context_for ask the installed one)
MAX_CONTEXT_STRATA = CONTEXTS_STRATA[-1]


def _strata_contexts() -> list:
    from strata_control import qwen4_family
    return list(CONTEXTS) if qwen4_family.engine_has("context_1m") else list(CONTEXTS_STRATA)


def contexts_for(build: str | None) -> list[int]:
    """The context menu of this build (8K to 1M for every build today; a source with a smaller maximum only has to say so in CONTEXTS_STRATA)."""
    return list(CONTEXTS) if build in _gguf_quant_names() else _strata_contexts()


def max_context_for(build: str | None) -> int:
    return contexts_for(build)[-1]


def clamp_context(build: str | None, ctx: int | None) -> int | None:
    """`ctx` as the build takes it: kept up to the build's maximum, the maximum above it (None stays None)."""
    return ctx if ctx is None else min(int(ctx), max_context_for(build))


#: K/V of the 10 full-attention layers: 2 KV heads x head_dim 256 x (K + V) x 2 bytes, a token; the 30 GDN layers keep a fixed state (about 63 MB a sequence)
#: the K/V cache bytes per token by format (Q4-KV's real numbers, 10 quasi-sparse-attention layers x 2 KV heads x 256; NOT the 13-layer tables of setup.py / vram_fit.py): fp16 20,480, int8 and fp8 10,560,
#: k8v4 8,160, q4_0 5,760 (at 32K: 0.67 / 0.35 / 0.27 / 0.19 GB).  ONE table; the 30 GDN layers keep a fixed state (GDN_STATE_BYTES) whatever the format.
KV_BYTES_PER_TOKEN = {"fp16": 20_480, "int8": 10_560, "fp8": 10_560, "k8v4": 8_160, "q4_0": 5_760}
DEFAULT_KV = "fp16"                # the format of the .strata builds and of every caller that names none (the GGUF build's default is qwen4_family.KV_DEFAULT["gguf"])


def kv_bytes_per_token(kv: str | None = None) -> int:
    """The K/V bytes per token of a format; an unknown or missing word counts as fp16."""
    return KV_BYTES_PER_TOKEN.get(str(kv or DEFAULT_KV).lower(), KV_BYTES_PER_TOKEN[DEFAULT_KV])
GDN_STATE_BYTES = 30 * 32 * 128 * 128 * 4
INDEXER_BYTES_PER_TOKEN = 1280      # the sparse-attention indexer's cache: 1.25 GiB at 1M tokens (Q4-1M), whatever the K/V format; warn-only like every fit number
WORK_GIB = 1.5                    # CUDA / HIP / Metal context, activations and the engine's buffers beside the weights
VISION_GPU_GIB = 1.2              # the picture encoder's weights (0.83 GB) and its activations while it runs
OS_RESERVE_GIB = 6.0              # the system's RAM on a discrete-card PC
UMA_RESERVE_GIB = 8.0             # a unified-memory pool: the system, the engine's host side and the driver keep this much
PLE_Q8_RAM_EXTRA_GIB = 4.0        # RAM left beside the Q8_0 table beyond the Q4 need: it is read in random rows, so it should stay in memory
DISK_MARGIN_GB = 5.0

#: how the memory is used, in words (no speed figure: nothing is measured yet)
MODE_WORDS = {"resident": "the whole model in video memory", "hybrid": "video memory + RAM (part of the experts in RAM)", "unified": "one memory pool",
              "drive": "video memory, RAM and the drive", "short": "too little memory for this build"}


def gb(nbytes: float) -> float:
    return float(nbytes) / 1e9


def gib(nbytes: float) -> float:
    return float(nbytes) / GIB


def kv_gib(ctx: int | None = None, parallel: int = 1, kv: str | None = None) -> float:
    """The K/V and state memory of `ctx` tokens (GiB); `parallel` sequences keep their own."""
    c = int(ctx or DEFAULT_CONTEXT)
    return (c * (kv_bytes_per_token(kv) + INDEXER_BYTES_PER_TOKEN) + GDN_STATE_BYTES) * max(1, int(parallel)) / GIB


def kv_spill_plan(
    vram_gib: float | None,
    ram_gib: float | None,
    ctx: int | None = None,
    *,
    parallel: int = 1,
    kv: str | None = "int8",
    build: str | None = None,
    unified: bool = False,
    backend: str | None = "cuda",
    explicit_kv_resident: int | None = None,
) -> dict:
    """Universal VRAM->RAM KV spill & hot-MoE-expert protection plan for Qwen4-35B-A3B across CUDA, HIP, and SYCL.

    Computes total KV demand = sessions * ctx * kv_bytes_per_token(kv) (sessions = 1 for C1, 1 + parallel for
    batched serving) against free_vram_after_trunk_and_min_hot_experts. When KV would starve hot experts or OOM
    (8-12 GB cards at C1 128K-256K, or 16-32 GB cards at C8/C16/C32 or 512K-1M), selects a fast VRAM hot ring
    (--kv-resident W) and verifies host RAM holds the spilled copy safely. Disabled on UMA/Metal."""
    c = int(ctx or DEFAULT_CONTEXT)
    p = max(1, int(parallel or 1))
    sessions = 1 if p <= 1 else (1 + p)
    bpt = kv_bytes_per_token(kv)
    total_kv_pool_gib = sessions * c * bpt / GIB
    fixed_state_gib = sessions * (c * INDEXER_BYTES_PER_TOKEN + GDN_STATE_BYTES) / GIB
    vram = float(vram_gib or 0.0)
    ram = float(ram_gib or 0.0)
    be = str(backend or "cuda").strip().lower()

    def _out(win: int | None, reason: str, *, args: list[str] | None = None, env: dict[str, str] | None = None) -> dict:
        eff_c = min(c, win) if (win is not None and win > 0) else c
        res_kv_gib = sessions * eff_c * bpt / GIB
        spill_active = bool(win is not None and win > 0 and win < c)
        out_args = list(args) if args is not None else (["--kv-resident", str(win)] if spill_active else [])
        out_env = dict(env) if env is not None else {}
        return {
            "kv_resident": win,
            "spill_active": spill_active,
            "args": out_args,
            "env": out_env,
            "sessions": sessions,
            "total_kv_gib": round(total_kv_pool_gib + fixed_state_gib, 3),
            "resident_kv_gib": round(res_kv_gib + fixed_state_gib, 3),
            "vram_saved_gib": round(max(0.0, total_kv_pool_gib - res_kv_gib), 3),
            "host_kv_gib": round(total_kv_pool_gib if spill_active else 0.0, 3),
            "reason": reason,
        }

    if explicit_kv_resident is not None:
        w = int(explicit_kv_resident)
        if w <= 0:
            return _out(0, "explicit_off", args=["--kv-resident", "0"], env={"STRATA_KV_AUTO_RESIDENT": "0"})
        return _out(w, "explicit", args=["--kv-resident", str(w)])
    if unified or be == "metal" or vram <= 0.0:
        return _out(None, "uma_skip" if (unified or be == "metal") else "vram_unknown")
    min_win = 8192 if p >= 2 else 4096
    if c <= min_win:
        return _out(None, "context_small")

    # Estimate expert bytes for hot-expert protection (AR=1 target when build fits, else healthy hot floor).
    if build in BUILD_BYTES:
        experts_gib = max(1.0, (BUILD_BYTES[build] - STRATA_TRUNK_BYTES) / GIB)
    elif build in _gguf_quant_names():
        experts_gib = max(1.0, (gguf_trunk_bytes(build) - STRATA_TRUNK_BYTES) / GIB)
    else:
        experts_gib = 15.0
    trunk_and_fixed_gib = 6.2  # dense trunk (~3.5) + drafter/head/work/reserve (~2.7)
    avail_after_fixed = max(0.0, vram - trunk_and_fixed_gib - fixed_state_gib)
    # Full KV fits alongside 100% experts -> no spill needed.
    if avail_after_fixed - total_kv_pool_gib >= experts_gib:
        return _out(None, "already_all_resident")

    # Host RAM safety check (4-tier spill aware: on 16-32 GB RAM boxes experts spill to pageable/SSD,
    # so keep OS reserve + bounce margin; on >= 64 GB boxes keep healthy headroom).
    os_res = 4.0 if ram <= 34.0 else 6.0
    if ram > 0.0 and ram < os_res + 2.0:
        return _out(None, "host_ram_insufficient")
    # Safe VRAM KV budget: either preserve 100% experts (if possible) or cap KV to <= 25% of post-trunk VRAM.
    safe_kv_gib = max(0.5, min(avail_after_fixed * 0.25, max(0.0, avail_after_fixed - experts_gib)))
    if total_kv_pool_gib <= safe_kv_gib:
        return _out(None, "within_budget")

    solo_pref_cap = 16384 if (p <= 1 and vram <= 12.5) else (32768 if p <= 1 else 65536)
    cands = [w for w in (65536, 32768, 16384, 8192, min_win) if min_win <= w < c]
    cands = sorted(set(cands), reverse=True)
    # Pass 1: largest window that preserves 100% hot experts in VRAM.
    for w in cands:
        if avail_after_fixed - (sessions * w * bpt / GIB) >= experts_gib:
            return _out(w, "ar1_target")
    # Pass 2: largest window within safe KV budget (protecting hot MoE expert floor).
    for w in cands:
        if w > solo_pref_cap:
            continue
        if (sessions * w * bpt / GIB) <= max(0.25, avail_after_fixed * 0.20):
            return _out(w, "hot_expert_floor")
    return _out(cands[-1] if cands else None, "oom_rescue")


def weights_gib(build: str, vision: bool = False, mtp: bool = False, loop: bool = False) -> float:
    """What the build's own memory holds on the card (GiB): the `.strata` file, the MTP sidecar, the Loop file and the Vision encoder when wanted (Loop is off by default)."""
    n = BUILD_BYTES[build] + (LOOP_BYTES if loop else 0) + (MTP_BYTES if mtp else 0)
    return n / GIB + (VISION_GPU_GIB if vision else 0.0)


def vram_need_gib(build: str, ctx: int | None = None, vision: bool = False, mtp: bool = False, loop: bool = False, kv: str | None = None) -> float:
    """The video memory to keep the whole build on the card."""
    return weights_gib(build, vision, mtp, loop) + kv_gib(ctx, kv=kv) + WORK_GIB


def build_bytes(build: str, model_bytes: int | None = None) -> int:
    """The size of the build's file: `model_bytes` when it names the earlier v2 file of that build (an installed v2 Compact / Balanced is judged by its own size), else the current pin."""
    if model_bytes and BUILD_BYTES_V2.get(build) == int(model_bytes):
        return BUILD_BYTES_V2[build]
    return BUILD_BYTES[build]


def fits_card(build: str, vram_gib: float | None, ctx: int | None = None, *, model_bytes: int | None = None, kv: str | None = None, mtp: bool = True) -> bool | None:
    """Does the whole tier (its file, the draft layer, the K/V cache of `ctx` and the engine's working memory) fit in `vram_gib` of video memory?  The Control's own number for the route choice
    (qwen4_family.main_route_default): `model_bytes` says which file is installed (v2 or v3).  None when the card or the build is not known (no judgement).  The K/V format is the .strata default (int8)."""
    if build not in BUILD_BYTES or not vram_gib or float(vram_gib) <= 0:
        return None
    n = build_bytes(build, model_bytes) + (MTP_BYTES if mtp else 0)
    return n / GIB + kv_gib(ctx, kv=kv or "int8") + WORK_GIB <= float(vram_gib)


# ---- parallel requests (the .strata builds on strata-q4-lite --parallel N): what one more slot costs, ESTIMATES until Q4-CORE sends the measured slots at 32K per tier ----
#: A slot keeps its own recurrent state (the 30 GDN layers: GDN_STATE_BYTES, about 60 MiB, to be confirmed) and its own K/V (kv_bytes_per_token, elastic pages that grow with that slot's context).
PARALLEL_SLOT_GDN_BYTES = GDN_STATE_BYTES
_MODE_RANK = {"resident": 0, "unified": 0, "hybrid": 1, "drive": 2}


def parallel_slot_gib(ctx: int | None = None, kv: str | None = None) -> float:
    """The memory one extra request slot takes at `ctx` tokens (GiB)."""
    return kv_gib(ctx, 1, kv)


def _check_parallel_build(build: str) -> None:
    if build in _gguf_quant_names():
        raise ValueError(f"Cannot estimate parallel slots for Qwen4 GGUF build {build}: this estimator only supports .strata builds.")


def parallel_fits(build: str, vram_gib: float | None, ram_gib: float, ctx: int | None = None, n: int = 1, *, kv: str | None = None, unified: bool = False, backend: str | None = None, **kw) -> bool:
    """Do `n` slots keep a .strata build where one slot keeps it?  The extra slots' memory comes out of the card (the elastic engine takes it from the coldest experts): true while the plan does not fall to a slower
    place than with one slot (resident < hybrid < drive).  Warn-only: nothing is refused for a no (the engine runs fewer slots, `batch_slots=K` in its INFO line, and says so)."""
    _check_parallel_build(build)
    n = max(1, int(n))
    base = mode_of(build, vram_gib, ram_gib, unified=unified, ctx=ctx, kv=kv, backend=backend, **kw)
    if n == 1:
        return True
    extra = (n - 1) * parallel_slot_gib(ctx, kv)
    less = max(0.0, float(vram_gib or ram_gib or 0.0) - extra)
    more = mode_of(build, less, ram_gib, unified=unified, ctx=ctx, kv=kv, backend=backend, **kw)
    return _MODE_RANK.get(more, 2) <= _MODE_RANK.get(base, 2)


def max_parallel(build: str, vram_gib: float | None, ram_gib: float, ctx: int | None = None, *, choices=(1, 2, 4, 8), kv: str | None = None, unified: bool = False, backend: str | None = None, **kw) -> int:
    """The largest of `choices` that fits a .strata build (at least 1)."""
    _check_parallel_build(build)
    best = 1
    for n in sorted(int(c) for c in choices):
        if parallel_fits(build, vram_gib, ram_gib, ctx, n, kv=kv, unified=unified, backend=backend, **kw):
            best = max(best, n)
    return best


def ple_gib(ple: str) -> float:
    return PLE_BYTES[ple] / GIB


def disk_gb(build: str, ple: str = "Q4", vision: bool = True, mtp: bool = True, loop: bool = False) -> float:
    """The download of one choice (GB, as the file sizes say)."""
    return gb(BUILD_BYTES[build] + PLE_BYTES[ple] + (VISION_BYTES if vision else 0) + (MTP_BYTES if mtp else 0) + (LOOP_BYTES if loop else 0))


# ---- fit facts measured by Q4-CORE and Q4-SMALL (2026-12-04), ONE table each ----
#: the .strata builds on the standalone strata-q4-lite engine are fully resident today: Compact needs 12.9 GiB of video memory (trunk 2.6 + experts 8.2 + reserve), so it loads from 16 GB cards up and a 10 to 12 GB
#: card fails with "not enough device memory"; Balanced about 22 GB and Ultra about 29 GB (Q4-CORE).  Below its floor a build is "short" until the engine's memory tiering (Q4-ELASTIC) lands; the GGUF build
#: (UD-Q4_K_XL) does run there.  A unified pool has no floor of its own (the pool rule counts it).
#: OWNER RULING (2026-12-04): the app never blocks anyone from downloading or running anything; a model bigger than the machine streams from SSD, RAM, CPU and GPU (as Flash-Next does).  So there is NO "too big"
#: state any more: the table below is only a HINT for the warning text (a card under the number holds little of the build, so more is read from RAM and the drive), by backend; ELASTIC's memory elasticity (#47) and
#: drive tier (#55) were proven on NVIDIA (a 3060 runs Compact down to 6.5 GB of video memory, Balanced on 12 GB with experts on the drive, byte-identical); AMD keeps its old numbers as the hint, because elastic has not
#: run on HIP yet.  Metal and unified pools have no row.  mode_of answers "drive" where the old rule said "short"; nothing refuses, hides or greys out on it.
STRATA_MIN_VRAM_GIB = {"cuda": {"Compact": 6.0, "Balanced": 6.0, "Ultra": 6.0}, "hip": {"Compact": 13.0, "Balanced": 22.0, "Ultra": 29.0}}
#: what the engine keeps for the system when it pins experts in RAM (physical RAM less this, `--ram-budget-mib` auto); the experts beyond that stay in the model file on the drive
ENGINE_RAM_RESERVE_GIB = 10.0
STRATA_ELASTIC_NOTE = "needs more video memory until the engine's memory tiering lands"
#: the GGUF build (UD-Q4_K_XL) runs on every tested card with `--expert-cache auto` (the experts that do not fit the card go to RAM; the PLE table, 10.7 GiB, sits in RAM): about 64 GB of RAM in all is the
#: recommended amount (a warning below it, never a refusal).  All 10240 expert slots fit video memory only on a 32 GB card; slots held by card size (informational, no limit): 16 GB ~5800, 12 GB ~3800, 10 GB ~2700, 8 GB ~1500 to 2000.
GGUF_RAM_NEED_GIB = 64.0
GGUF_EXPERT_SLOTS_TOTAL = 10240
GGUF_EXPERT_SLOTS_BY_VRAM = ((32.0, 10240), (16.0, 5800), (12.0, 3800), (10.0, 2700), (8.0, 1500))


def gguf_expert_slots(vram_gib: float | None, build: str | None = None) -> int | None:
    """About how many of the 10240 expert slots a discrete card of `vram_gib` holds.
    #9055: scales by `build`'s own expert bytes when `build` is provided (exact table for UD-Q4_K_XL / build=None).
    Returns None below 8 GB or when `vram_gib` is unknown. Informational."""
    if not vram_gib:
        return None
    v = float(vram_gib)
    if build is not None:
        try:
            if v >= gguf_vram_min_gib(build):
                return GGUF_EXPERT_SLOTS_TOTAL
        except Exception:  # noqa: BLE001
            pass
    base = None
    for floor, slots in GGUF_EXPERT_SLOTS_BY_VRAM:
        if v >= floor:
            base = slots
            break
    if base is None:
        return None
    if build is None:
        return base
    try:
        ref_exp = max(1, GGUF_TRUNK_BYTES - STRATA_TRUNK_BYTES)
        own_exp = max(1, gguf_trunk_bytes(build) - STRATA_TRUNK_BYTES)
        if own_exp == ref_exp:
            return base
        scaled = int(round((base * (ref_exp / own_exp)) / 100.0)) * 100
        return max(100, min(GGUF_EXPERT_SLOTS_TOTAL, scaled))
    except Exception:  # noqa: BLE001
        return base


def gguf_ram_warn_gib(vram_gib: float | None, *, build: str | None = None, ple: str | None = None,
                      ctx: int | None = None, mtp: bool = True, loop: bool = False,
                      kv: str | None = None, ple_locked: bool = False) -> float:
    """#9055: RAM threshold (GiB) below which setup warns for a discrete-card GGUF install.
    Counts the PLE word table ONLY when locked in RAM (default: read/mapped from SSD) and uses
    this build's own expert spill, avoiding false warnings on 64 GB PCs (which report ~61-63.9 GiB usable)."""
    need = (gguf_trunk_bytes(build) + (gguf_mtp_bytes(build) if mtp else 0) + (LOOP_BYTES if loop else 0)) / GIB + kv_gib(ctx, kv=kv) + WORK_GIB
    spill = max(0.0, need - float(vram_gib or 0.0))
    ple_need = (gguf_ple_bytes(build, ple) / GIB) if ple_locked else 0.0
    return spill + ple_need + ENGINE_RAM_RESERVE_GIB


def strata_floor(build: str, backend: str | None = None) -> float | None:
    """The video memory below which a .strata build streams a lot from RAM and the drive on a discrete card of `backend` (None = cuda): a HINT (STRATA_MIN_VRAM_GIB); None for the GGUF build, Metal and an unknown backend."""
    return (STRATA_MIN_VRAM_GIB.get(str(backend or "cuda").lower()) or {}).get(build)


def strata_below_floor(build: str, vram_gib: float | None, unified: bool = False, backend: str | None = None) -> bool:
    """Is this card under the hint for this .strata build (it will stream more)?  Never for the GGUF build, a unified pool or an unknown card.  Only a hint: it never blocks."""
    floor = strata_floor(build, backend)
    return (not unified) and floor is not None and vram_gib is not None and 0 < float(vram_gib) < floor


# ---- the rule ----

def build_for_vram(vram_gib: float | None) -> str:
    """The build a card of `vram_gib` gets (the largest whose floor in VRAM_BUILDS the card reaches); None (no card) is Compact."""
    if not vram_gib or vram_gib <= 0:
        return "Compact"
    best = "Compact"
    for b in ORDER:
        if vram_gib >= VRAM_BUILDS[b]:
            best = b
    return best


#: ---- a .strata tier on a Mac (Q4-METAL): the tier's dense half is converted to a GGUF (Q8_0: 3.6 GB for Compact and Balanced, BF16: 5.7 GB for Ultra), the routed experts are read from the .strata
#: itself (about 8 GB for Compact: the file less its trunk, mapped) and the PLE table is read from the disk, so it does not count in the pool.  ESTIMATE for Balanced and Ultra (Q4-METAL gave Compact).
STRATA_TRUNK_BYTES = int(2.6 * GIB)                  # the dense trunk inside a .strata (CORE-API.md: 2.6 GiB), replaced on a Mac by the converted dense GGUF
METAL_DENSE_BYTES = {"Compact": 3_600_000_000, "Balanced": 3_600_000_000, "Ultra": 5_700_000_000}
METAL_STRATA_DISK_EXTRA_GB = {"Compact": 3.6, "Balanced": 3.6, "Ultra": 5.7}      # the converted dense GGUF written beside the download (plus the small MTP GGUF and the pack: under 1 GB)
IGPU_CAP_RESERVE_GIB = 4.0            # Strix Halo / Windows iGPU: card budget = min(free, cap - 4 GiB) (measured --probe-cap 107.7 GiB on 96/32 BIOS split)
IGPU_PLE_Q8_MIN_RAM_GIB = 40.0        # Strix Halo 96/32 BIOS carve-out has 31.65 GiB Windows RAM (PLE is read on the host / SSD side): keep Q4 below 40 GiB Windows RAM, Q8 on 64/64 or Auto


def strix_card_budget_gib(vram_gib: float | None, gpu_cap_gib: float | None) -> float:
    """The card budget (GiB) of a Windows iGPU (Strix Halo) from `--probe-cap`: `min(free, cap - 4 GiB)`."""
    cap = float(gpu_cap_gib or 0.0)
    free = float(vram_gib) if vram_gib else cap
    return max(0.0, min(free, cap - IGPU_CAP_RESERVE_GIB))


def metal_pool_gib(build: str, ctx: int | None = None, mtp: bool = False, kv: str | None = None) -> float:
    """What a .strata tier keeps in the Mac's one memory pool (GiB): the experts of the .strata (its file less its trunk), the converted dense GGUF, the MTP sidecar when on, the K/V memory of `ctx` and the work memory."""
    n = BUILD_BYTES[build] - STRATA_TRUNK_BYTES + METAL_DENSE_BYTES[build] + (MTP_BYTES if mtp else 0)
    return n / GIB + kv_gib(ctx, kv=kv) + WORK_GIB


#: ---- parallel slots on a Mac (KQP-MAC 2026-12-17, M5 Max, W=64 build, GSQ-RCO-Q4_K_S, Control server, 8K context): the engine's footprint went from 26 GB at 8 slots to 49 GB at 64, so a slot costs 0.41 GB
#: at 8K (the model's file 20.9 GB + WORK_GIB 1.5 + 8 slots of 0.41 = 25.8 GB: the same sum as the measured 26).  A longer context scales the slot with the Control's K/V price (kv_gib): Compact at 128K int8 was measured at 4.6 GB a slot (QA-MAC, 78 GB at 16 slots).
#: The slots a Mac is offered: clamp(1 + floor((0.70 * RAM - footprint at one slot) / price of a slot), 1, 64).
MAC_SLOT_GB = 0.41
MAC_SLOT_CTX = 8192            # the context the 0.41 GB was measured at; a longer one adds its own K/V (kv_gib) per slot
MAC_SLOT_SAFETY = 1.15         # the 2.7x-of-kv_gib price gave 4.14 GB at 128K where QA-MAC measured 4.57 (78 GB at 16 slots, 9.5 at one): 15 % over keeps the rule's total at the measured point above the measurement
MAC_RAM_SHARE = 0.70
MAC_SLOTS_MIN = 1
MAC_SLOTS_MAX = 64


def mac_slot_gb(ctx: int | None = None, kv: str | None = None) -> float:
    """What one batch slot costs on a Mac (GB): the measured 0.41 at 8K, scaled with the Control's own K/V price of the context (kv_gib(ctx) / kv_gib(8K)).  The engine's slot is about 2.7 times kv_gib (its prompt workspace and
    state grow with the context too): QA-MAC measured Compact at 128K, int8, 4.6 GB a slot (this gives 4.1); adding kv_gib once (the first rule) gave 1.9 and let a 64-slot start run past 100 GB."""
    c = int(ctx or DEFAULT_CONTEXT)
    return MAC_SLOT_GB * MAC_SLOT_SAFETY * max(1.0, kv_gib(c, kv=kv) / kv_gib(MAC_SLOT_CTX, kv=kv))


def mac_footprint_gb(model_gb: float, slots: int = 1, ctx: int | None = None, kv: str | None = None) -> float:
    """The engine's footprint with N batch slots (GB): the model's installed size, the work memory and the slots."""
    return float(model_gb) + WORK_GIB * GIB_TO_GB + max(1, int(slots)) * mac_slot_gb(ctx, kv)


def mac_slots_max(ram_gb: float | None, model_gb: float | None, ctx: int | None = None, kv: str | None = None) -> int | None:
    """The most batch slots a Mac with ram_gb of memory holds: clamp(1 + floor((0.70 * RAM - footprint at one slot) / price of a slot), 1, 64).  None where the memory or the model's size is not known."""
    try:
        ram, model = float(ram_gb or 0.0), float(model_gb or 0.0)
    except (TypeError, ValueError):
        return None
    if ram <= 0 or model <= 0:
        return None
    spare = MAC_RAM_SHARE * ram - mac_footprint_gb(model, 1, ctx, kv)
    return max(MAC_SLOTS_MIN, min(MAC_SLOTS_MAX, 1 + int(spare // mac_slot_gb(ctx, kv))))


MAC_STRATA_MIN_POOL_GIB = 20.0   # F23 (#11857): 16 GB Macs (~12.7 GB GPU working set) cannot hold Compact (15.8 GB GPU) and .strata tiers cannot stream from SSD on Metal; default to SSD-streaming GSQ-RCO-Q3_K_XXS.
MAC_16GB_STREAM_BUILD = "GSQ-RCO-Q3_K_XXS"


def build_for_pool(pool_gib: float | None, ctx: int | None = None, metal: bool = False, *, gpu_cap_gib: float | None = None, ple_on_ssd: bool = False) -> str:
    """The build of a unified-memory pool (Mac, DGX Spark, Strix Halo): the largest whose model plus its PLE table (Q4, unless read from SSD) plus the work and K/V memory fit what the pool keeps
    after UMA_RESERVE_GIB (or `strix_card_budget_gib` when `--probe-cap` measured a Windows iGPU allocation cap).  `metal`: the Mac's .strata tiers (metal_pool_gib: the PLE table is read from the disk);
    on a 16 GB Mac (`0 < pool_gib < MAC_STRATA_MIN_POOL_GIB`), return `GSQ-RCO-Q3_K_XXS` (streams cleanly from SSD) instead of Compact which fails with Metal OOM (#11857, F23)."""
    pool = float(pool_gib or 0.0)
    if metal and 0.0 < pool < MAC_STRATA_MIN_POOL_GIB:
        return MAC_16GB_STREAM_BUILD
    free = strix_card_budget_gib(pool_gib, gpu_cap_gib) if gpu_cap_gib is not None else pool - UMA_RESERVE_GIB
    ple_pool = 0.0 if (ple_on_ssd or gpu_cap_gib is not None) else ple_gib("Q4")
    best = "Compact"
    for b in ORDER:
        if (metal_pool_gib(b, ctx) if metal else weights_gib(b) + ple_pool + WORK_GIB + kv_gib(ctx)) <= free:
            best = b
    return best


def ple_for(build: str, ram_gib: float | None, vram_gib: float | None = None, *, unified: bool = False, pool_gib: float | None = None, ctx: int | None = None, metal: bool = False,
            gpu_cap_gib: float | None = None, ple_on_ssd: bool = False) -> str:
    """The PLE table: Q4 unless the memory also holds Q8_0.  A discrete card: the RAM must hold the Q8_0 table, the experts that spill (none when the build fits the card) and the system, with
    PLE_Q8_RAM_EXTRA_GIB over.  A unified pool: the pool must hold the model, Q8_0, the work and K/V memory, and UMA_RESERVE_GIB; on Strix Halo (PLE on SSD / host side, or a 96/32 BIOS carve-out
    where `vram_gib > ram_gib`) Windows host RAM must also be at least IGPU_PLE_Q8_MIN_RAM_GIB (40 GiB).  A .strata tier on a Mac reads the table from the disk: Q4 (the smaller download)."""
    if metal:
        return "Q4"
    if unified:
        is_carveout = bool(vram_gib and ram_gib and float(vram_gib) > float(ram_gib) + 4.0)
        if (gpu_cap_gib is not None or ple_on_ssd or is_carveout) and float(ram_gib or 0.0) < IGPU_PLE_Q8_MIN_RAM_GIB:
            return "Q4"
        free = strix_card_budget_gib(pool_gib or vram_gib, gpu_cap_gib) if gpu_cap_gib is not None else float(pool_gib or ram_gib or 0.0) - UMA_RESERVE_GIB
        ple_pool = 0.0 if (ple_on_ssd or gpu_cap_gib is not None) else ple_gib("Q8")
        return "Q8" if weights_gib(build) + ple_pool + WORK_GIB + kv_gib(ctx) <= free else "Q4"
    ram = float(ram_gib or 0.0)
    spill = max(0.0, vram_need_gib(build, ctx) - float(vram_gib or 0.0)) if vram_gib else vram_need_gib(build, ctx)
    return "Q8" if ram >= ple_gib("Q8") + spill + OS_RESERVE_GIB + PLE_Q8_RAM_EXTRA_GIB else "Q4"


def main_by_default(backend: str | None = None) -> bool:
    """Does a .strata tier of this backend run on the main `strata` engine by default?  ONE ENGINE (owner decision 2026-12-14, AMD 2026-12-16): on CUDA, HIP and SYCL always, so the fit numbers and hints are
    the main route's there; a Mac has its own pool rule (metal).  No backend means cuda."""
    return str(backend or "cuda").strip().lower() in ("cuda", "hip", "sycl")


def mode_of(build: str, vram_gib: float | None, ram_gib: float, ple: str = "Q4", *, unified: bool = False, ctx: int | None = None, vision: bool = False, mtp: bool = False, loop: bool = False, kv: str | None = None,
            metal: bool = False, backend: str | None = None, gpu_cap_gib: float | None = None, ple_on_ssd: bool = False, on_main: bool = False) -> str:
    """"resident" / "hybrid" / "unified" / "drive": where the build lives on this PC.  "drive": the build does not fit the memory it may use, so the least-used parts are read from the drive (slower, never wrong);
    nothing is refused for it (owner ruling: the app never blocks a download or a run).
    When `on_main=True` (a `.strata` build running on the main `strata` engine on CUDA/HIP/SYCL), spilled experts live in the OS RAM page cache (not pinned RAM) and are computed by the CPU pool."""
    if metal:                                                 # a .strata tier on a Mac: one pool, the PLE table read from the disk (metal_pool_gib)
        return "unified" if metal_pool_gib(build, ctx, mtp, kv) <= float(vram_gib or ram_gib or 0.0) - UMA_RESERVE_GIB else "drive"
    on_main = on_main or main_by_default(backend)          # the numbers follow the route: main on every backend but AMD (Mac is the metal branch above)
    need = main_vram_need_gib(build, ctx, vision, mtp, loop, kv) if (on_main and build in BUILD_BYTES) else vram_need_gib(build, ctx, vision, mtp, loop, kv)
    if unified:
        budget = strix_card_budget_gib(vram_gib or ram_gib, gpu_cap_gib) if gpu_cap_gib is not None else float(vram_gib or ram_gib or 0.0) - UMA_RESERVE_GIB
        ple_pool = 0.0 if (ple_on_ssd or gpu_cap_gib is not None) else ple_gib(ple)
        return "unified" if need + ple_pool <= budget else "drive"
    spill = max(0.0, need - float(vram_gib or 0.0))
    if on_main and build in BUILD_BYTES:                      # main `strata` engine: spilled .strata experts stay in the RAM page cache and run on the CPU pool (no pinned arena, PLE read direct from SSD)
        if spill <= 0.0:
            return "resident"
        return "hybrid" if float(ram_gib or 0.0) >= spill + MAIN_ENGINE_RAM_GIB.get(build, MAIN_ENGINE_RAM_GIB["Balanced"]) + OS_RESERVE_GIB else "drive"
    if build in BUILD_BYTES and str(backend or "cuda").lower() in ("cuda", "hip"):      # a .strata build on NVIDIA or AMD: the engine reads the PLE table from the drive and tiers the experts (card, pinned RAM, drive); HIP launches the same way with the engine defaults
        if spill <= 0.0:
            return "resident"
        return "hybrid" if float(ram_gib or 0.0) - ENGINE_RAM_RESERVE_GIB >= spill else "drive"
    if spill <= 0.0:
        return "resident" if float(ram_gib or 0.0) - OS_RESERVE_GIB >= ple_gib(ple) else "drive"
    return "hybrid" if float(ram_gib or 0.0) - OS_RESERVE_GIB >= ple_gib(ple) + spill else "drive"


def gguf_quant(build: str | None = None) -> dict:
    """The per-quant row of qwen4_family.GGUF_QUANTS (the default build's for an unknown or empty name)."""
    from strata_control import qwen4_family
    return qwen4_family.GGUF_QUANTS[qwen4_family._quant(build)]


def gguf_trunk_bytes(build: str | None = None) -> int:
    """Shard 1 of a quant (the model without the PLE table): its pinned size; the default build's is GGUF_TRUNK_BYTES."""
    q = gguf_quant(build)
    return int(q["shard1"][1]) if q["shard1"][1] else GGUF_TRUNK_BYTES


def gguf_ple_bytes(build: str | None = None, ple: str | None = None) -> int:
    """Shard 2 of a quant (the PLE table, which the engine holds in RAM): IQ4_NL 11.5 GB, Q5_1 15.4 GB (UD-Q5_K_XL) or Q8_0 21.8 GB (UD-Q6_K_XL, UD-Q8_K_XL); GGUF_PLE_BYTES is the IQ4_NL one.
    `ple`: the person's PLE choice (qwen4_family.PLE_CHOICES): "bf16" on a build that offers it is the full-precision table (40.96 GB); anything else is the build's own."""
    from strata_control import qwen4_family
    choice = qwen4_family.gguf_ple_choice(build, ple)
    if choice != "default":
        return int(qwen4_family.GGUF_PLE_EXTRA[qwen4_family.PLE_CHOICE_KIND[choice]][1])
    kind = qwen4_family.gguf_ple_kind(build)
    return int(qwen4_family.GGUF_PLE_SHARDS[kind][1] or GGUF_PLE_BYTES_BY_KIND[kind])        # an unpinned size (a test fixture) takes the real one


def ple_stream_note(build: str | None, ple: str | None, vram_gib: float | None, ram_gib: float | None, *, unified: bool = False, mac: bool = False, ctx: int | None = None, kv: str | None = None) -> str | None:
    """The ONE plain line for the full-precision (BF16) PLE table when this PC cannot keep it in memory (gguf_plan with that table says "drive", while the build's own table does not): it still runs, the table is read
    from the drive (recommend and warn, never hide or force).  None for the default table, a build without the choice, a PC that holds it, unknown memory, or a Mac."""
    from strata_control import qwen4_family
    if mac or qwen4_family.gguf_ple_choice(build, ple) == "default" or ram_gib is None:          # a Mac: no line (its engine always reads the table from the SSD, at no measured cost)
        return None
    if gguf_plan(vram_gib, ram_gib, unified=unified, ctx=ctx, kv=kv, build=build, ple=ple)[2] != "drive":
        return None
    return qwen4_family.PLE_BF16_STREAM_LINE


def gguf_mtp_bytes(build: str | None = None) -> int:
    """What the draft layer's runtime holds on the card for this build: the BF16-route runtime (GGUF_MTP_BYTES, 923 MiB) for the Unsloth builds, the row's own "mtp_bytes" for a GSQ-RCO build (blk.40 of the
    file, Q4_K: 576 MiB, PR #8499)."""
    return int(gguf_quant(build).get("mtp_bytes") or GGUF_MTP_BYTES)


def gguf_mtp_fetch_bytes(build: str | None = None) -> int:
    """What the install FETCHES for this build's draft layer: the BF16 tensors of the Qwen repo (GGUF_MTP_DOWNLOAD_BYTES) for the Unsloth builds, nothing for a build whose draft layer is in its own file."""
    return 0 if gguf_quant(build).get("mtp_in_file") else GGUF_MTP_DOWNLOAD_BYTES


def gguf_vram_min_gib(build: str | None = None) -> float:
    """The card that holds the trunk of a quant (a hint: below it the rest streams from RAM)."""
    return float(gguf_quant(build)["vram_min_gib"])


def gguf_plan(vram_gib: float | None, ram_gib: float | None, *, unified: bool = False, ctx: int | None = None, mtp: bool = True, loop: bool = False, kv: str | None = None, build: str | None = None,
              ple: str | None = None) -> tuple[float, float, str]:
    """(video memory need GiB, RAM need GiB, mode) of the UD-Q4_K_XL build: the trunk (+ drafter, Loop file) + the K/V memory of `ctx` + the working memory on the card; the PLE table (shard 2, or the table the
    person chose: `ple`) and what does not fit the card in RAM (or in the one pool).  setup.qwen4_gguf_advise and kv_fits use this one rule."""
    need = (gguf_trunk_bytes(build) + (gguf_mtp_bytes(build) if mtp else 0) + (LOOP_BYTES if loop else 0)) / GIB + kv_gib(ctx, kv=kv) + WORK_GIB
    ple = gguf_ple_bytes(build, ple) / GIB
    if unified:
        pool = float(vram_gib or ram_gib or 0.0)
        return need, need + ple + UMA_RESERVE_GIB, "unified" if need + ple <= pool - UMA_RESERVE_GIB else "drive"
    spill = max(0.0, need - float(vram_gib or 0.0))
    mode = "drive" if float(ram_gib or 0.0) - OS_RESERVE_GIB < ple + spill else ("resident" if spill <= 0.0 else "hybrid")
    return need, ple + spill + OS_RESERVE_GIB, mode


#: The automatic K/V step-down when the chosen context does not fit the memory: int8 -> k8v4 -> q4_0 (each a smaller cache: KV_BYTES_PER_TOKEN).  fp8 is NEVER chosen automatically (new, slightly less exact) and fp16
#: only when the person asks; a format the person named is never changed.  One list: setup, the launcher, the catalog row and the app's panel all go through kv_step_down.
KV_STEP_ORDER = ("int8", "k8v4", "q4_0")
#: The Unsloth GGUF builds step down int8 -> q4_0 and skip k8v4 (Q4-KV, 3060, 128K, --kv-resident 16384: k8v4 decodes at 25.8 tok/s with the streamed KV against 58-64 for int8 / fp16 / fp8 / q4_0).
#: k8v4 stays pickable on them; the .strata builds on strata-q4-lite keep KV_STEP_ORDER (Compact k8v4 at 128K is normal: 55 tok/s on a 3060, 104 on a 3090).
KV_STEP_ORDER_GGUF = ("int8", "q4_0")


def kv_step_order(build: str | None) -> tuple[str, ...]:
    """The automatic step-down list of this build: KV_STEP_ORDER_GGUF for an Unsloth GGUF build, KV_STEP_ORDER for a .strata build."""
    return KV_STEP_ORDER_GGUF if build in _gguf_quant_names() else KV_STEP_ORDER


def kv_fits(build: str, ctx: int | None, vram_gib: float | None, ram_gib: float | None, kv: str | None, *, unified: bool = False, ple: str = "Q4", mtp: bool = False, loop: bool = False,
            vision: bool = False) -> bool:
    """Does `build` with this K/V format and context sit in the memory this PC may use (any mode but "drive")?  (It runs either way: a context that does not fit steps the K/V format down first.)"""
    if build in _gguf_quant_names():
        return gguf_plan(vram_gib, ram_gib, unified=unified, ctx=ctx, mtp=mtp, loop=loop, kv=kv, build=build)[2] != "drive"
    return mode_of(build, vram_gib, float(ram_gib or 0.0), ple, unified=unified, ctx=ctx, vision=vision, mtp=mtp, loop=loop, kv=kv) != "drive"


def kv_step_down(build: str, ctx: int | None, vram_gib: float | None, ram_gib: float | None, *, kv: str | None = None, chosen: bool = False, ready=None, unified: bool = False, ple: str = "Q4",
                 mtp: bool = False, loop: bool = False, vision: bool = False) -> tuple[str, bool]:
    """(format, stepped): the K/V format to start with.  `kv` is the wanted one (None: the build's default, qwen4_family.kv_default); the person's own word (`chosen`) is kept whatever the memory.  Otherwise the
    first format of KV_STEP_ORDER from the wanted one on that the engine takes (`ready`, default qwen4_family.kv_choices(build)) and with which the context fits.  Nothing fits: the wanted one stays
    (a smaller cache cannot save a build that is too big anyway).  fp8 and fp16 are never a result of the step-down."""
    from strata_control import qwen4_family
    wanted = str(kv or "").strip().lower() or qwen4_family.kv_default(build)
    order = kv_step_order(build)                                         # a GGUF build skips k8v4 (slow with the streamed K/V at long context)
    if chosen or wanted not in order:
        return wanted, False
    allowed = set(qwen4_family.kv_choices(build) if ready is None else ready)
    for word in order[order.index(wanted):]:
        if word in allowed and kv_fits(build, ctx, vram_gib, ram_gib, word, unified=unified, ple=ple, mtp=mtp, loop=loop, vision=vision):
            return word, word != wanted
    return wanted, False


def kv_step_note(build: str, wanted: str, used: str, ctx: int | None) -> str:
    """The one plain line for a step-down: what changed and why."""
    return f"The conversation memory (K/V cache) is {used} instead of {wanted} so that {int(ctx or DEFAULT_CONTEXT) // 1024}K tokens fit in this PC's memory."


STRATA_SPILL_GGUF_ENV = "STRATA_QWEN4_SPILL_GGUF"


def spill_gguf_enabled(env: dict | None = None) -> bool:
    """Opt-in stopgap switch (`STRATA_QWEN4_SPILL_GGUF=1`): when running on `strata-q4-lite` (`on_main=False`)
    and a `.strata` build would spill VRAM on a 12-16 GB discrete card, recommend a fast GGUF build
    (`UD-Q4_K_XL` / `GSQ-RCO-IQ3_S`) instead of PCIe-thrashing `.strata`. Off by default."""
    import os
    raw = (os.environ if env is None else env).get(STRATA_SPILL_GGUF_ENV)
    return raw is not None and str(raw).strip().lower() not in ("", "0", "false", "off", "no")


def main_vram_need_gib(build: str, ctx: int | None = None, vision: bool = False, mtp: bool = False, loop: bool = False, kv: str | None = None) -> float:
    """Total VRAM (GiB) to keep `build` resident on the main `strata` engine (converted dense GGUF + mapped `.strata` experts + optional MTP/Loop/Vision + K/V + work)."""
    n = (BUILD_BYTES[build] - STRATA_TRUNK_BYTES) + METAL_DENSE_BYTES[build] + (LOOP_BYTES if loop else 0) + (MTP_BYTES if mtp else 0)
    return n / GIB + (VISION_GPU_GIB if vision else 0.0) + kv_gib(ctx, kv=kv) + WORK_GIB


#: The RAM the MAIN route's engine process holds beside the experts that spill (the converted dense half and its working copies, the draft layer, the K/V mirror, the pinned staging of the copies to the card): ESTIMATE
#: from the two measured runs of 2026-12-09 (RSS peak of the main route, v3 tiers on a card that spilled): Compact v3 on a 12 GB card 14.3 GB RSS = 13.3 GiB with 6.5 GiB spilled by this rule (about 6.8 GiB of its own), Balanced v3 on a 16 GB card
#: 21.4 GB = 19.9 GiB with 10.6 GiB spilled (about 9.3 GiB of its own; the PLE table of that run was Q8_0).  Ultra is not measured: the Balanced figure.  Warn-only like every fit number.
MAIN_ENGINE_RAM_GIB = {"Compact": 7.0, "Balanced": 9.5, "Ultra": 9.5}
MAIN_RAM_TIGHT_GIB = 2.0           # a PC whose RAM exceeds the main route's need by less than this is "at the memory edge" (the B70 box: 1.8 GB free at the lowest)


def main_ram_need_gib(build: str, vram_gib: float | None, ctx: int | None = None, *, vision: bool = False, mtp: bool = True, loop: bool = False, kv: str | None = None, model_bytes: int | None = None) -> float:
    """The RAM (GiB) the main route needs on a card of `vram_gib`: the experts that spill (they stay in the RAM page cache), the engine's own working memory (MAIN_ENGINE_RAM_GIB) and the system's reserve.
    `model_bytes`: which file is installed (v2 or v3).  The same terms as advise()'s `ram_need_gib` for `on_main`."""
    n = (build_bytes(build, model_bytes) - STRATA_TRUNK_BYTES) + METAL_DENSE_BYTES[build] + (LOOP_BYTES if loop else 0) + (MTP_BYTES if mtp else 0)
    need = n / GIB + (VISION_GPU_GIB if vision else 0.0) + kv_gib(ctx, kv=kv or "int8") + WORK_GIB
    spill = max(0.0, need - float(vram_gib or 0.0)) if vram_gib else need
    return spill + MAIN_ENGINE_RAM_GIB.get(build, MAIN_ENGINE_RAM_GIB["Balanced"]) + OS_RESERVE_GIB


def main_spilled_expert_gib(build: str, vram_gib: float | None, ctx: int | None = None, *, vision: bool = False, mtp: bool = False, loop: bool = False, kv: str | None = None) -> float:
    """How many GiB of `.strata` experts spill to RAM page cache (computed by the CPU pool) on the main `strata` engine."""
    need = main_vram_need_gib(build, ctx, vision, mtp, loop, kv)
    return max(0.0, need - float(vram_gib or 0.0))


def gguf_need_gib(
    build: str,
    *,
    ctx: int = DEFAULT_CONTEXT,
    parallel: int = 1,
    kv: str = "int8",
    card_vram_gb: float | None = None,
    mtp: bool = True,
) -> float:
    """C2: VRAM need (GiB) for a Qwen4 GGUF build as a function of context, chat count, and card class.

    Base table holds 32K GPU-resident K/V + draft layer (0.56 in-file / 0.90 fetched). Full 128K on-card K/V
    adds 1.1 GiB, additional chats add per-slot K/V, and 16 GB class applies the -0.6 GiB calibration offset.
    """
    from strata_control import qwen4_family as F
    row = F.GGUF_QUANTS.get(build) or F.GGUF_QUANTS[F.GGUF_BUILD]
    base = float(row.get("vram_min_gib") or GGUF_VRAM_MIN_GIB)
    if not mtp:
        base -= 0.56 if row.get("mtp_in_file") else 0.90
    if card_vram_gb is not None and 14.0 <= float(card_vram_gb) <= 17.0:
        base = max(1.0, base - 0.6)
    c = max(8192, int(ctx or DEFAULT_CONTEXT))
    extra_ctx_gib = max(0.0, (c - 32768) * kv_bytes_per_token(kv) / GIB) if c > 32768 else 0.0
    p = max(1, int(parallel or 1))
    extra_chats_gib = (p - 1) * (0.105 + max(0.078, (c * kv_bytes_per_token(kv) / GIB)))
    return round(base + extra_ctx_gib + extra_chats_gib, 2)


def suggest_smaller_context(build: str, vram_gib: float | None, ctx: int, *, kv: str = "int8") -> int | None:
    """C2: offer a smaller context when fewer than 1,000 experts (~1.0 GiB of expert slots) would stay on the card."""
    if not vram_gib or float(vram_gib) <= 0 or int(ctx or 0) <= 32768:
        return None
    v = float(vram_gib)
    # Dense + work + draft take ~4.3 GiB on K/Unsloth builds; remaining room holds KV + experts.
    kv_now = int(ctx) * kv_bytes_per_token(kv) / GIB
    avail_for_experts = v - 4.3 - kv_now
    if avail_for_experts >= 1.2:
        return None
    for cand in (65536, 32768, 8192):
        if cand < int(ctx) and (v - 4.3 - (cand * kv_bytes_per_token(kv) / GIB)) >= 1.2:
            return cand
    return 32768 if int(ctx) > 32768 else None


def pick_gguf_for_memory(
    vram_gib: float | None,
    ram_gib: float | None = None,
    *,
    unified: bool = False,
    ctx: int = DEFAULT_CONTEXT,
    parallel: int = 1,
    backend: str = "cuda",
    preference: str = "auto",
) -> dict:
    """C2: clean memory-fit picker following Section 3's card table (best build that fits whole, IQ3_XXS <= 16 GB).

    `preference`: "auto" (best overall), "k" (ISTA K build), "unsloth" (Unsloth UD build).
    Returns `{"build", "need_gib", "fits_whole", "smaller_ctx"}`.
    """
    pool = float((vram_gib if not unified else (vram_gib or ram_gib)) or 0.0)
    pref = str(preference or "auto").strip().lower()
    if pref == "k":
        if pool >= 23.0:
            pick = "GSQ-RCO-Q4_K_S"
        elif pool >= 19.0:
            pick = "GSQ-RCO-Q3_K_XL"
        else:
            pick = "GSQ-RCO-Q3_K"
    elif pref == "unsloth":
        if pool >= 42.0:
            pick = "UD-Q6_K_XL"
        elif pool >= 29.0:
            pick = "UD-Q5_K_XL"
        elif pool >= 22.5:
            pick = "UD-IQ4_XS"
        else:
            pick = "UD-IQ3_XXS"
    else:
        if pool >= 42.0:
            pick = "UD-Q6_K_XL"
        elif pool >= 29.0:
            pick = "UD-Q5_K_XL"
        elif pool >= 22.5:
            pick = "UD-IQ4_XS"
        elif pool >= 19.0:
            pick = "UD-IQ3_XXS"
        else:
            pick = "GSQ-RCO-IQ3_XXS"
    need = gguf_need_gib(pick, ctx=ctx, parallel=parallel, card_vram_gb=None if unified else pool)
    smaller = suggest_smaller_context(pick, None if unified else pool, ctx)
    return {"build": pick, "need_gib": need, "fits_whole": pool >= need, "smaller_ctx": smaller}


def recommend_build(
    vram_gib: float | None,
    ram_gib: float,
    *,
    unified: bool = False,
    ctx: int | None = None,
    backend: str | None = None,
    on_main: bool = False,
    spill_gguf: bool | None = None,
    prefer_gguf: bool = False,
    parallel: int = 1,
    preference: str = "auto",
    env: dict | None = None,
    gpu_cap_gib: float | None = None,
    ple_on_ssd: bool = False,
) -> dict:
    """Extended recommendation rule supporting the main-engine `.strata` route (`on_main=True`),
    C2's clean GGUF memory-fit picker (`prefer_gguf=True`), and the §3.2 spill stopgap (`STRATA_QWEN4_SPILL_GGUF=1`)."""
    if prefer_gguf:
        picked = pick_gguf_for_memory(vram_gib, ram_gib, unified=unified, ctx=int(ctx or DEFAULT_CONTEXT),
                                      parallel=parallel, backend=str(backend or "cuda"), preference=preference)
        return {**picked, "ple": "default"}
    rec = recommend(vram_gib, ram_gib, unified=unified, ctx=ctx, backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=ple_on_ssd)
    if on_main:
        b = rec["build"]
        if b in BUILD_BYTES:
            spilled = 0.0 if unified else main_spilled_expert_gib(b, vram_gib, ctx, mtp=True, kv="int8")
            m = mode_of(b, vram_gib, ram_gib, rec["ple"], unified=unified, ctx=ctx, mtp=True, kv="int8", backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=ple_on_ssd, on_main=True)
            return {**rec, "mode": m, "on_main": True, "spilled_gib": round(spilled, 2)}
        need, _ram_need, m = gguf_plan(vram_gib, ram_gib, unified=unified, ctx=ctx, mtp=True, kv="int8", build=b)
        spilled = 0.0 if unified else max(0.0, need - float(vram_gib or 0.0))
        return {**rec, "mode": m, "on_main": True, "spilled_gib": round(spilled, 2)}
    use_stopgap = spill_gguf_enabled(env) if spill_gguf is None else bool(spill_gguf)
    be = str(backend or "cuda").lower()
    if use_stopgap and rec["build"] in BUILD_BYTES and not unified and be in ("cuda", "hip") and vram_gib is not None and 0 < float(vram_gib) < 22.0:
        v = float(vram_gib)
        need = vram_need_gib(rec["build"], ctx, mtp=True, kv="int8")
        if v < need:
            pick = "UD-Q4_K_XL" if float(ram_gib or 0.0) >= 32.0 else "GSQ-RCO-IQ3_S"
            return {"build": pick, "ple": rec["ple"], "stopgap": True}
    return rec


def nvidia_default_gguf(vram_gib: float | None, ram_gib: float | None = None, *, unified: bool = False) -> str:
    """B1 / GG-08: Default NVIDIA Qwen4 build recommendation — memory-matched Unsloth Dynamic v3.5 GGUF.

    - 32 GB+ VRAM (with >= 24 GB RAM for Q5_1 PLE) or >= 50 GiB unified pool -> UD-Q5_K_XL
    - 24 GB VRAM (22..30 GiB) or >= 38 GiB unified pool -> UD-Q4_K_S
    - <= 20 GB VRAM (or unknown VRAM) -> UD-IQ3_XXS
    """
    if unified:
        pool = float(vram_gib or ram_gib or 0.0)
        if pool >= 50.0:
            return "UD-Q5_K_XL"
        if pool >= 38.0:
            return "UD-Q4_K_S"
        return "UD-IQ3_XXS"
    v = float(vram_gib or 0.0)
    r = float(ram_gib or 0.0)
    if v >= 30.0 and (r <= 0.0 or r >= 24.0):
        return "UD-Q5_K_XL"
    if v >= 22.0:
        return "UD-Q4_K_S"
    return "UD-IQ3_XXS"


def recommend(vram_gib: float | None, ram_gib: float, *, unified: bool = False, ctx: int | None = None, backend: str | None = None,
              gpu_cap_gib: float | None = None, ple_on_ssd: bool = False) -> dict:
    """{"build", "ple"}: what this PC gets by default.

    - `backend == "cuda"` (B1 / GG-08): memory-matched Unsloth Dynamic v3.5 GGUF (`UD-IQ3_XXS` / `UD-Q4_K_S` / `UD-Q5_K_XL`), keeping `.strata` tiers available in the menu.
    - `backend == "hip"` / `"metal"` / `None`: `.strata` tier rule (`Compact` / `Balanced` / `Ultra`).
    """
    if str(backend or "").strip().lower() == "cuda":
        return {"build": nvidia_default_gguf(vram_gib, ram_gib, unified=unified), "ple": "default"}
    if unified:
        pool = float(vram_gib or ram_gib or 0.0)
        metal = backend == "metal"
        build = build_for_pool(pool, ctx, metal, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=ple_on_ssd)
        return {"build": build, "ple": ple_for(build, ram_gib, vram_gib, unified=True, pool_gib=pool, ctx=ctx, metal=metal, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=ple_on_ssd)}
    build = build_for_vram(vram_gib)
    return {"build": build, "ple": ple_for(build, ram_gib, vram_gib, ctx=ctx)}


def advise(vram_gib: float | None, ram_gib: float, *, unified: bool = False, ctx: int | None = None, disk_free_gb: float | None = None, build: str | None = None,
           ple: str | None = None, vision: bool = True, mtp: bool = True, loop: bool = False, backend: str | None = None, kv: str | None = None, kv_auto: bool = False,
           gpu_cap_gib: float | None = None, ple_on_ssd: bool = False, on_main: bool = False) -> dict:
    """The whole answer for one PC: the chosen build and PLE table (the person's word wins over the rule), where it lives (`mode`), the files and the download, and the warnings.
    {"build", "ple", "mode", "mode_words", "vram_need_gib", "ram_need_gib", "download_gb", "files", "warnings", "recommended": {"build", "ple"}}."""
    metal = backend == "metal" and unified                    # a .strata tier on a Mac: converted at install, one pool, the PLE table read from the disk
    on_main = on_main or (not metal and main_by_default(backend))          # one engine (owner 2026-12-14): the hints follow the route, main on every backend but AMD
    strix_ssd = bool(ple_on_ssd or gpu_cap_gib is not None)
    rec = recommend(vram_gib, ram_gib, unified=unified, ctx=ctx, backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd)
    b = build if build in BUILD_BYTES else (rec["build"] if rec["build"] in BUILD_BYTES else "Compact")
    p = ple if ple in PLE_BYTES else (rec["ple"] if (not build or b == rec["build"]) and rec["ple"] in PLE_BYTES else ple_for(b, ram_gib, vram_gib, unified=unified, pool_gib=vram_gib if unified else None, ctx=ctx, metal=metal,
                                                                                                gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd))
    kv_stepped = False
    if kv_auto:                                           # nobody named a K/V format: the build's default, stepped down while the context does not fit (int8 -> k8v4 -> q4_0)
        from strata_control import qwen4_family
        kv, kv_stepped = kv_step_down(b, ctx, vram_gib, ram_gib, kv=kv, unified=unified, ple=p, mtp=mtp, loop=loop, ready=qwen4_family.kv_choices(b, backend))      # a Mac has int8 only: nothing to step to
    mode = mode_of(b, vram_gib, ram_gib, p, unified=unified, ctx=ctx, vision=False, mtp=mtp, loop=loop, kv=kv, metal=metal, backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd, on_main=on_main)
    need = metal_pool_gib(b, ctx, mtp, kv) if metal else (main_vram_need_gib(b, ctx, False, mtp, loop, kv) if on_main else vram_need_gib(b, ctx, False, mtp, loop, kv))
    warnings: list[str] = []
    if metal:
        ram_need = need + UMA_RESERVE_GIB
    elif unified:
        ram_need = (need + IGPU_CAP_RESERVE_GIB) if strix_ssd else (need + ple_gib(p) + UMA_RESERVE_GIB)
    elif on_main:
        spill = max(0.0, need - float(vram_gib or 0.0)) if vram_gib else need
        ram_need = spill + MAIN_ENGINE_RAM_GIB.get(b, MAIN_ENGINE_RAM_GIB["Balanced"]) + OS_RESERVE_GIB          # (the engine's own working memory counts: Balanced v3 held 21.4 GB of a 32 GB PC)
    else:
        spill = max(0.0, need - float(vram_gib or 0.0)) if vram_gib else need
        ram_need = ple_gib(p) + spill + OS_RESERVE_GIB
    if mode == "drive":
        have = float(ram_gib or 0.0) if (unified or metal) else float(vram_gib or 0.0) + float(ram_gib or 0.0)
        warnings.append(f"{b} needs about {ram_need:.0f} GB; this PC has {have:.0f} GB.")
    elif on_main and not unified and spill > 0.0 and 0.0 <= float(ram_gib or 0.0) - ram_need < MAIN_RAM_TIGHT_GIB:
        warnings.append(f"{b} on the main engine needs about {ram_need:.0f} GB of RAM and this PC has {float(ram_gib or 0.0):.0f} GB: it is at the memory edge.")
    elif not on_main and strata_below_floor(b, vram_gib, unified, backend):
        warnings.append(f"A card of {vram_gib:.0f} GB holds only a small part of {b}: the rest of the model is read from RAM, which is slower.")
    elif not on_main and not unified and vram_gib and vram_gib < COMPACT_COMFORT_GIB and b == "Compact":
        warnings.append(f"A card of {vram_gib:.0f} GB holds only part of Compact; the rest of the model is read from RAM, which is slower.")
    if build in BUILD_BYTES and rec["build"] in BUILD_BYTES and build != rec["build"] and ORDER.index(build) > ORDER.index(rec["build"]):
        warnings.append(f"{build} is bigger than this PC's memory suits (the rule recommends {rec['build']}).")
    if p == "Q8" and ple not in PLE_BYTES and mode == "drive":
        p = "Q4"
    files = [model_file_of(b), ple_file_of(p)] + (["Qwen4-35B-A3B-Vision.strata"] if vision else []) + (["Qwen4-35B-A3B-MTP.strata"] if mtp else []) + (["Qwen4-35B-A3B-Loop.safetensors"] if loop else [])
    dl = disk_gb(b, p, vision, mtp, loop) + (METAL_STRATA_DISK_EXTRA_GB[b] if (metal or on_main) else 0.0)       # (Mac and main-engine routes also write the converted dense GGUF)
    if disk_free_gb is not None and disk_free_gb < dl + DISK_MARGIN_GB:
        warnings.append(f"The download is {dl:.1f} GB and the disk has {disk_free_gb:.1f} GB free; free some space first.")
    return {"build": b, "ple": p, "mode": mode, "mode_words": MODE_WORDS[mode], "vram_need_gib": round(need, 2), "ram_need_gib": round(ram_need, 2), "download_gb": round(dl, 2),
            "files": files, "warnings": warnings, "recommended": ({**rec, "build": qwen4_family_gguf_build()} if backend == "sycl" else rec), "backend": backend, "kv": kv, "kv_stepped": kv_stepped}


def file_bytes(name: str) -> int:
    """The size of one of the family's files by its name (the names `advise()["files"]` lists); 0 for any other name."""
    for b, n in BUILD_BYTES.items():
        if name == model_file_of(b):
            return n
    for p, n in PLE_BYTES.items():
        if name == ple_file_of(p):
            return n
    return {"Qwen4-35B-A3B-Vision.strata": VISION_BYTES, "Qwen4-35B-A3B-MTP.strata": MTP_BYTES, "Qwen4-35B-A3B-Loop.safetensors": LOOP_BYTES}.get(name, 0)


def model_file_of(build: str) -> str:
    return f"Qwen4-35B-A3B-{build}.strata"


def qwen4_family_gguf_build() -> str:
    """The UD build Intel Arc recommends (qwen4_family.GGUF_BUILD)."""
    from strata_control import qwen4_family
    return qwen4_family.GGUF_BUILD


def ple_file_of(ple: str) -> str:
    return {"Q4": "Qwen4-35B-A3B-PLE-Q4.gguf", "Q8": "Qwen4-35B-A3B-PLE-Q8_0.gguf"}[ple]


def rows(vram_gib: float | None, ram_gib: float, *, unified: bool = False, ctx: int | None = None, backend: str | None = None, kv_auto: bool = False,
         gpu_cap_gib: float | None = None, ple_on_ssd: bool = False) -> list[dict]:
    """One row per build for the menus: {"build", "ple", "mode", "fits", "recommended"}, smallest first.  `backend` "metal": the Mac's .strata tiers (one pool, the PLE table read from the disk).  `kv_auto`: each row
    is worked out with the K/V format a start would use (the default, stepped down while the context does not fit: kv_step_down), and says which ("kv")."""
    from strata_control import qwen4_family
    metal = backend == "metal" and unified
    strix_ssd = bool(ple_on_ssd or gpu_cap_gib is not None)
    rec = recommend(vram_gib, ram_gib, unified=unified, ctx=ctx, backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd)
    out = []
    for b in ORDER:
        p = rec["ple"] if (b == rec["build"] and rec["ple"] in PLE_BYTES) else ple_for(b, ram_gib, vram_gib, unified=unified, pool_gib=vram_gib if unified else None, ctx=ctx, metal=metal,
                                                         gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd)
        kv = kv_step_down(b, ctx, vram_gib, ram_gib, unified=unified, ple=p, ready=qwen4_family.kv_choices(b, backend))[0] if kv_auto else None
        m = mode_of(b, vram_gib, ram_gib, p, unified=unified, ctx=ctx, kv=kv, metal=metal, backend=backend, gpu_cap_gib=gpu_cap_gib, ple_on_ssd=strix_ssd)
        out.append({"build": b, "ple": p, "mode": m, "fits": True, "recommended": b == rec["build"] and backend != "sycl",         # Intel Arc: the UD build is the recommendation, never a tier
                    "download_gb": round(disk_gb(b, p) + (METAL_STRATA_DISK_EXTRA_GB[b] if metal else 0.0), 2), **({"kv": kv} if kv_auto else {})})
    return out


def build_of_model_name(model_name: str | None) -> str | None:
    low = str(model_name or "").lower()
    for b in ORDER:
        if low == f"{FAMILY}-{b.lower()}":
            return b
    return ORDER[0] if low == FAMILY else None


# ---- THE engine-pick table: which engine program (backend and CUDA toolkit) a card runs, and how far the model was run on it ----
#: One row per card class, newest rules first.  `match` is the compute capability (NVIDIA: the number setup reads as gpu["arch"], 75 = sm_75) or the gfx prefix (AMD).  `cuda` is the CUDA
#: toolkit of the engine package (12 or 13: CUDA 13 dropped Pascal and Volta).  `level`: "tested" (the model ran on it), "compiled" (the engine has code for it, never run with this model),
#: "experimental" (an older card: slower plain kernels, no tensor cores), "unverified".  Strix Halo (gfx1151) and Intel Arc / Battlemage (SYCL) are tested and offered.
ENGINE_PICK = (
    {"key": "gtx10", "label": "GTX 10 / P100 (Pascal)", "backend": "cuda", "arch": (60, 61, 62), "cuda": 12, "level": "experimental"},
    {"key": "v100", "label": "V100 (Volta)", "backend": "cuda", "arch": (70, 72), "cuda": 12, "level": "experimental"},
    #: tested (#11500): RTX 20 / Turing verified across multiple community runs (RTX 2080 Ti, RTX 2060, Tesla T4) on CUDA 13 with BF16 TC defaults.
    {"key": "rtx16_20", "label": "RTX 16 / 20 (Turing)", "backend": "cuda", "arch": (75,), "cuda": 13, "level": "tested"},
    #: tested (QA0234, 0.2.34): RTX 3090 golden + speed on lin-3 (KQP-TAKE / KQP-DEF-GATE, kd_rtx30; phaseA-tests/notes-kqp-def-gate.md, phaseA-tests/kqp-take/DEFAULTS.md), FASTSET 3090 runs (phaseA-tests/fastset/DEFAULTS.md).
    {"key": "rtx30", "label": "RTX 30 / A-series (Ampere)", "backend": "cuda", "arch": (80, 86, 87), "cuda": 13, "level": "tested"},
    #: tested (QA0234, 0.2.34): FASTSET RTX 4090 Compact / GGUF golden (phaseA-tests/fastset/DEFAULTS.md); QA-LINUX-NV RTX 4090 pass: install, MTP / DFlash2, chat, picture, kill / restart (phaseA-tests/qa0234/linux-nv.md).
    {"key": "rtx40", "label": "RTX 40 (Ada)", "backend": "cuda", "arch": (89,), "cuda": 13, "level": "tested"},
    {"key": "hopper", "label": "H100 (Hopper)", "backend": "cuda", "arch": (90,), "cuda": 13, "level": "compiled"},
    #: Blackwell (sm_100 / 103 / 120 / 121) runs ONLY the CUDA 13 engine: a CUDA 12.8 build measured 28 tok/s on an RTX 5090 against 249 on CUDA 13 (Q4-SMALL), so `cuda12_allowed` is False: no
    #: setting and no old driver picks the CUDA 12 package for these (setup.cuda_choice says "update the NVIDIA driver").  Only an explicit `--cuda 12` still wins, with the speed warning.
    #: tested (QA0234, 0.2.34): QA-WIN-NV on an RTX 5070 (Windows, cuda13: Compact load, chat, picture, MTP; phaseA-tests/qa0234/win-nv.md), RC-Q36 golden on the 5070, QA-LINUX-NV on an RTX 5070 Ti (Linux; phaseA-tests/qa0234/linux-nv.md).
    {"key": "rtx50", "label": "RTX 50 / Blackwell", "backend": "cuda", "arch": (100, 103, 120), "cuda": 13, "cuda12_allowed": False, "level": "tested"},
    #: tested (#11500): DGX Spark (GB10, sm_121) verified across community Qwen4 runs on aarch64 CUDA 13.
    {"key": "spark", "label": "DGX Spark (GB10)", "backend": "cuda", "arch": (121,), "cuda": 13, "cuda12_allowed": False, "level": "tested", "unified": True},
    #: tested (#4559): Balanced on a Jetson AGX Thor (chat, picture, MTP, four parallel chats, a 111K-token prompt) with a community sm_110 engine; the published aarch64 package now ships sm_110 + sm_121.
    {"key": "thor", "label": "Jetson AGX Thor", "backend": "cuda", "arch": (110,), "cuda": 13, "cuda12_allowed": False, "level": "tested", "unified": True},
    #: tested (QA0234, 0.2.34): LITE-OUT: Qwen4 tiers on the main engine on an RX 6700 XT (boxia); QA-LINUX-AMD G2 / launch / chat / picture on the 6700 XT (phaseA-tests/lite-out/notes-lite-out.md, qa0234/linux-amd.md).
    {"key": "rdna2", "label": "Radeon RX 6000 (RDNA 2)", "backend": "hip", "gfx": ("gfx1030", "gfx1031", "gfx1032", "gfx1034"), "level": "tested"},
    #: tested (QA0234, 0.2.34): LITE-OUT: RX 7900 XT (boxia), quality checked against BF16 (phaseA-tests/lite-out/notes-lite-out.md); QA-LINUX-AMD flows A-E on the 7900 XT (qa0234/linux-amd.md).
    {"key": "rdna3", "label": "Radeon RX 7000 / Pro W7000 (RDNA 3)", "backend": "hip", "gfx": ("gfx1100", "gfx1101", "gfx1102"), "level": "tested"},
    {"key": "strix", "label": "AMD Ryzen AI Max+ / Radeon 8060S (Strix Halo)", "backend": "hip", "gfx": ("gfx1151",), "level": "tested", "unified": True},
    {"key": "strix_point", "label": "AMD Ryzen AI 300 / Radeon 890M / 880M (Strix Point)", "backend": "hip", "gfx": ("gfx1150",), "level": "tested", "unified": True},
    #: tested (QA0234, 0.2.34): QA-WIN-AMD: Radeon AI PRO R9700 on theompc, install / update / start / chat / picture / elastic K/V (phaseA-tests/qa0234/win-amd.md); RC-AMD golden top-1 / KL on the R9700 (rel0234/notes-rc0234.md).
    {"key": "rdna4", "label": "Radeon RX 9000 / AI PRO R9700 (RDNA 4)", "backend": "hip", "gfx": ("gfx1200", "gfx1201"), "level": "tested"},
    {"key": "intel", "label": "Intel Arc / Battlemage (SYCL)", "backend": "sycl", "level": "tested"},
    #: tested (QA0234, 0.2.34): QA-MAC: Compact, Ultra and GSQ-RCO-Q4_K_S loaded, chatted, drafted (MTP, DFlash2) and ran parallel chats on an M5 Max; RC-MAC Balanced golden + ids gates (phaseA-tests/qa0234/mac.md, rel0234/notes-rc0234.md). Not run on M1-M4.
    {"key": "metal", "label": "Apple silicon (Metal)", "backend": "metal", "level": "tested", "unified": True},
)
#: not offered: the smaller 780M / 860M class iGPUs (gfx1103 / gfx1152); Strix Halo (gfx1151) and Strix Point (gfx1150: the Windows strixpoint package, 0.2.34) are in ENGINE_PICK above
NOT_OFFERED_GFX = ("gfx1103", "gfx1152")


def engine_pick(backend: str | None, arch=None) -> dict:
    """The engine row of a card: `backend` ("cuda" / "hip" / "metal" / "sycl"), `arch` the NVIDIA compute capability (number) or the AMD gcnArchName ("gfx1100:sramecc-:xnack-").  Returns the row
    plus "supported" (True when the model is offered on it) and "words"; an unknown card is {"key": "", "supported": False}."""
    be = str(backend or "").lower()
    if be == "metal":
        row = next(r for r in ENGINE_PICK if r["key"] == "metal")
        return {**row, "supported": True, "words": _level_words(row, "M-series") if row["level"] == "tested" else f"{row['label']}: the engine is built for it, not run with this model yet"}
    if be == "sycl":
        row = next(r for r in ENGINE_PICK if r["backend"] == "sycl")
        return {**row, "supported": True, "words": _level_words(row, str(arch or "sycl"))}
    if be == "hip":
        name = str(arch or "").split(":")[0].lower()
        if name in NOT_OFFERED_GFX:
            return {"key": "", "backend": "hip", "level": "unsupported", "supported": False, "words": f"{name}: smaller integrated Radeon cards are not offered Qwen4-35B-A3B in this release"}
        for r in ENGINE_PICK:
            if r["backend"] == "hip" and name in r["gfx"]:
                return {**r, "supported": True, "words": _level_words(r, name)}
        return {"key": "", "backend": "hip", "level": "unsupported", "supported": False, "words": f"{name or 'this AMD card'}: no engine build for it (RDNA 2, 3, Strix Halo, Strix Point and 4 cards only)"}
    try:
        cc = int(arch)
    except (TypeError, ValueError):
        cc = None
    if cc is not None:
        for r in ENGINE_PICK:
            if r["backend"] == "cuda" and cc in r["arch"]:
                return {**r, "supported": True, "words": _level_words(r, f"sm_{cc}")}
    words = "this card is not known to the engine table"
    if cc is not None:
        words = f"sm_{cc}: no engine build for a card older than Pascal" if cc < 60 else f"sm_{cc}: {words}"
    return {"key": "", "backend": "cuda", "level": "unsupported", "supported": False, "words": words}


#: AMD cards by the engine build that runs them: an engine package holds machine code for one family (RDNA 2 = the rx6000 / rdna2 packages, RDNA 3 and the Strix chips = rx7900 / halo / rdna3,
#: RDNA 4 = rx9070). One package covers every card of its family and none of another, so a split across families dies at the engine's start (QA0234 GHV-N-9290b: gfx1201 + gfx1030).
HIP_FAMILY_OF_KEY = {"rdna2": "RDNA 2 (RX 6000)", "rdna3": "RDNA 3 (RX 7000)", "strix": "RDNA 3 (RX 7000)", "strix_point": "RDNA 3 (RX 7000)", "rdna4": "RDNA 4 (RX 9000)"}


def hip_family(arch) -> str | None:
    """The engine family of an AMD card by its gfx name ("gfx1201:sramecc-" ...), or None when it is none of the three."""
    return HIP_FAMILY_OF_KEY.get(engine_pick("hip", arch).get("key"))


def _norm_gfx(arch) -> str:
    return str(arch or "").split(":")[0].strip().lower()


def split_across_families(cards: list[dict], *, built_archs=None, windows: bool = False) -> dict | None:
    """For cards each given as {"index", "name", "arch"/"gfx", "vram_gb"}: None when one engine package can run all of them, else {"families": {index: family}, "best": the card with the most memory}.
    #8244: since v0.2.37 the Windows HIP package covers all 11 RDNA 2/3/3.5/4 archs, and multi-arch HIP packages cover every arch listed in `built_archs`."""
    if windows:
        return None
    card_gfx = {int(c["index"]): _norm_gfx(c.get("arch") or c.get("gfx")) for c in cards if _norm_gfx(c.get("arch") or c.get("gfx"))}
    if built_archs is not None:
        covered = {_norm_gfx(a) for a in built_archs if _norm_gfx(a)}
        if card_gfx and all(g in covered for g in card_gfx.values()):
            return None
    fam = {}
    for c in cards:
        f = hip_family(c.get("arch") or c.get("gfx"))
        if f:
            fam[int(c["index"])] = f
    if len(fam) < 2 or len(set(fam.values())) < 2:
        return None
    best = max(fam, key=lambda i: float(next(c for c in cards if int(c["index"]) == i).get("vram_gb") or 0))
    return {"families": fam, "best": best}


def split_refusal_words(cards: list[dict], *, built_archs=None, windows: bool = False) -> tuple[str, str] | None:
    """(what, what to do) in plain words when `cards` cannot be split because they need different engine builds, else None."""
    d = split_across_families(cards, built_archs=built_archs, windows=windows)
    if d is None:
        return None
    by_idx = {int(c["index"]): c for c in cards}
    short = lambda c: str(c.get("name", "GPU")).replace("AMD Radeon ", "")           # noqa: E731
    shown = " and ".join(f"card {i} ({short(by_idx[i])}, {d['families'][i]})" for i in sorted(d["families"]))
    best = by_idx[d["best"]]
    return (f"{shown[0].upper() + shown[1:]} need different engine builds, and no single engine package covers both, so a model cannot be split across them.",
            f"Use one card: --gpu {d['best']} (the {short(best)}, {float(best.get('vram_gb') or 0):.0f} GB) is the larger.")


def _level_words(row: dict, name: str) -> str:
    lvl = row["level"]
    if lvl == "tested":
        return f"{row['label']} ({name}): tested with this model"
    if lvl == "experimental":
        return f"{row['label']} ({name}): runs the CUDA {row.get('cuda', 12)} engine with plain kernels (no tensor cores), slower than an RTX 20 series or newer"
    return f"{row['label']} ({name}): the engine is built for it, not run with this model yet"


def cuda_toolkit(arch) -> int:
    """12 or 13 for a compute capability (13 for Turing and newer; unknown is 13)."""
    row = engine_pick("cuda", arch)
    return int(row.get("cuda") or 13)


# ---- MTP Auto (owner decision 2026-12-04): the draft layer is ON by default for every discrete card of MTP_AUTO_MIN_VRAM_GIB or more and for a unified pool, OFF below; `--mtp on|off` always wins ----
#: ONE table for the threshold (GiB of video memory on a DISCRETE card; a unified pool always counts as on).  ESTIMATE-free: the owner's rule.  The measured speeds behind the cards that are off are
#: Q4-SMALL's (2080 Ti 11 GB 64 tok/s without MTP against 60 with the 1.95 GB drafter; 3060 12 GB 66 against 59; on: 4060 Ti 16 GB 68 to 90, V100 32 GB 106 to 144, 5090 249 to 285).
MTP_AUTO_MIN_VRAM_GIB = 6.0        # the owner's rule (>= 6 GB); Q4-SMALL measured the gain from 8 GB up (5060 8 GB: 62 -> 76 tok/s) and recommends 8, the 6 GB line stays
#: THE per-card fallback: a card whose name contains one of these words (lower case) has the draft layer OFF under Auto because it MEASURED slower there; {name word: why}.  Empty until Q4-SMALL's rows
#: name a card (2080 Ti, 3060 with the big drafter; a card may go back to on when the smaller drafter wins there).  An explicit `--mtp on` still forces it.
MTP_AUTO_OFF_CARDS: dict = {}
#: THE per-BUILD fallback (MEASURED 2026-12-05, engine 0.1.75.1 against 0.1.74, Linux CUDA, the Control's own start: 128K, int8 K/V, --mtp --spec 2 against none): a build whose experts do not all fit the card has the
#: draft layer OFF under Auto on a CUDA card that holds less than vram_need_gib(build) (the Control's own fit number), because there the engine's per-user expert usage profile (read at every start, written at every
#: exit) is trained by long prompts and the draft layer's decode then falls behind 0.1.74 (RTX 4090 24 GB Ultra: decode 88 tok/s against 95; RTX 4060 Ti 16 GB: 17 against 22), while plain decoding never does
#: (4090: 110 cold, 95 after long prompts, 131 after chats, against 0.1.74's 95).  {build: why}.  `--mtp on` / Drafting MTP still forces the drafter; a card that holds the whole build (Ultra on 32 GB and up)
#: keeps Auto on, and so do Compact and Balanced (as fast or faster with it on every card measured).
MTP_AUTO_OFF_BUILDS: dict = {"Ultra": "its experts do not all fit this card, and plain decoding is the faster start there"}


#: Intel Arc (sycl) has its own Auto rule (REVIEW-INTEL B1, coordinator 2026-12-08).  The measured numbers (HANDOFF 5.3 / 5.4): UD-Q4_K_XL on a B70 with the Dec-7 head 86.7 tok/s against 216.6 plain (acceptance 33%),
#: Compact on an 8 GB A750 3.12 against 9.45, Ultra on a B70 at 16K a lossless MISMATCH; the GSQ-RCO builds (the draft layer sits in the file, acceptance 88-93%) and Compact / Balanced on a card that holds the whole
#: build WITH the drafter are the cases that gain.  So on Intel Auto = the draft layer only for a GSQ-RCO build or Compact / Balanced AND a discrete card of at least the whole build's fit number
#: (vram_need_gib(build, DEFAULT_CONTEXT, mtp=True) for a tier; the quant's vram_min_gib for a GSQ-RCO build); everything else (every UD build, Ultra, a card that does not hold it, a shared-memory iGPU, a card
#: that cannot be read) is plain + lookup (`--spec 2`).  `--mtp on` / Drafting MTP / DFlash2 by name always start the drafter.
SYCL_AUTO_PLAIN_WHY = "plain decoding with lookup is the faster start for this build on this Intel Arc card"
SYCL_AUTO_MTP_TIERS = ("Compact", "Balanced", "Ultra")


def sycl_auto_mtp_need_gib(build) -> float | None:
    """The video memory (GiB) an Intel Arc card must have for Auto to start the MTP draft layer for this build (U1: all tiers and all GGUF builds that fit the card), None for unknown names."""
    if build in SYCL_AUTO_MTP_TIERS and build in BUILD_BYTES:
        return vram_need_gib(build, DEFAULT_CONTEXT, mtp=True, kv="int8")
    if str(build or "").startswith(("GSQ-RCO-", "UkisAI-GSQ-RCO-")):
        try:
            return gguf_vram_min_gib(build)
        except Exception:                                  # noqa: BLE001 - a name the table does not know is not a GSQ build
            return None
    if build in _gguf_quant_names():
        try:
            return gguf_plan(None, None, ctx=DEFAULT_CONTEXT, mtp=True, kv="int8", build=build)[0]
        except Exception:                                  # noqa: BLE001
            return None
    return None


#: Intel Arc: a drafter picked BY NAME (MTP or DFlash2) is not started when the build does not fit the card with that drafter (GATE-INTEL, Arc Pro B70 Windows, 4K, 64 greedy tokens: UD-Q6_K_XL, partial VRAM, no
#: drafter 64.3 tok/s, `--spec 2` lookup 139.0 and 64/64 identical, MTP 136.1 and 1/64; UD-Q4_K_XL, resident, MTP 163.0 and 64/64; the owner's table: DFlash2 1/64 at 16K on the same builds).  On Intel Arc the verify
#: with a drafter is not lossless where the build spills out of video memory, so the start is plain + lookup (`--spec 2`), as Auto.  The fit is the B1 number with the drafter's own bytes: vram_need_gib (tiers),
#: gguf_plan (GGUF builds), both at the default context with an int8 K/V cache.  An unknown card (no video memory read) keeps what it did before.
QWEN4_DFLASH2_BYTES = 1_610_612_736       # the DFlash2 drafter on the card: its pack (0.4 GB, drafting.QWEN4_PACK_BYTES) + the tap and window buffers of the verify (1.1 GB, an ESTIMATE kept on the safe side: UD-Q6_K_XL on a 32 GB card must come out as "does not fit")
SYCL_NOFIT_NOTE = "The draft layer is off for this build on this card: it does not fit in video memory, and on Intel Arc that changes the answers."
#: AMD (hip): where the experts of a .strata tier spill out of the card's video memory (the card holds less than vram_need_gib at 128K, int8 K/V, with the draft
#: layer) Auto starts it plain (MEASURED 2026-12-15, AMD-ONE, boxia RX 6700 XT 12 GB, Compact v3, the Control's own argv, 3 interleaved pairs, 200 tokens: no MTP 26.41 / MTP --spec 2 26.98 tok/s at a 127-token
#: chat (x1.02), 25.71 / 24.94 at a 4K prompt (x0.97, 0 of 3 rounds faster), and the greedy ids at 4K differed from plain in 2 of 3 rounds).  Drafting MTP by name (or --mtp on) still starts it; a card that
#: holds the whole tier, a unified pool (Strix Halo) and a card whose memory could not be read keep Auto on.
#: 0.2.34: the rule was measured on strata-q4-lite; on the main route it is measured per card class (LITE-OUT, boxia, 0.1.83 main `strata`, the Control's argv, 3 interleaved rounds):
#:   gfx103 RX 6700 XT 12 GB, Compact v3, plain vs MTP --spec 3 (job boxia-20261216-2102-7df8): p4k 450.7 / 458.6 x1.02, d0 31.7 / 45.1 x1.42, d4k 51.3 / 56.6 x1.10, d16k 43.8 / 47.3 x1.08 tok/s,
#:          MTP faster 3 / 3 each, greedy ids MTP = plain 12 / 12: the rule is OFF for this class (HIP_SPILL_PLAIN_OFF_ARCHS), Auto starts the draft layer.
#:   gfx11  RX 7900 XT 20 GB, Balanced v3 (spills), plain vs MTP --spec 4 (job boxia-20261216-2146-e95a): d0 x1.60, d4k x1.34, d16k x1.37, p4k x0.99, but the ids differ from plain at d1k 3 / 3,
#:          d4k 3 / 3, d16k 1 / 3.  MTP repeats 8 / 8 run to run.  Golden against BF16 (36 probes, 5760 tokens, job boxia-20261217-0027-358f, the Control's argv):
#:          plain top-1 0.97656 / KL 0.015502, MTP 0.97483 / 0.015729 (plain vs MTP KL_sym 0.0033, about what plain differs from itself under another argv form):
#:          the same quality.  Owner 2026-12-17 06:40: changed ids are fine, quality is the gate: the rule is OFF for the RDNA3 class too (gfx1101 / gfx1102,
#:          RX 7800 / 7700 / 7600, come with the measured gfx1100 as one class).
#: HIP_SPILL_PLAIN False turns it off everywhere; an arch list that cannot be read keeps the rule.  Still on: RDNA4 (gfx1200 / gfx1201), not measured on the main route.
HIP_SPILL_PLAIN = True
HIP_SPILL_PLAIN_OFF_ARCHS = ("gfx1030", "gfx1031", "gfx1032", "gfx1100", "gfx1101", "gfx1102")
HIP_SPILL_PLAIN_WHY = "its experts do not all fit this card, and on AMD the draft layer brought no speed there and can change the answer on long prompts"


def sycl_drafter_need_gib(build, drafter: str = "mtp") -> float | None:
    """Video memory (GiB) the whole `build` needs on an Intel Arc card WITH the named drafter (`mtp` or `dflash2`), at the default context; None for a name that is not a Qwen4 build."""
    extra = (QWEN4_DFLASH2_BYTES if drafter == "dflash2" else 0) / GIB
    if build in BUILD_BYTES:
        return vram_need_gib(build, DEFAULT_CONTEXT, mtp=drafter != "dflash2", kv="int8") + extra
    if build in _gguf_quant_names():
        return gguf_plan(None, None, ctx=DEFAULT_CONTEXT, mtp=drafter != "dflash2", kv="int8", build=build)[0] + extra
    return None


def sycl_drafter_unfit(build, vram_gib, drafter: str = "mtp") -> bool:
    """Intel Arc: True when a drafter named by the person must not start for `build` on a card of `vram_gib` (it does not fit with that drafter).
    DFlash2 is verified lossless (128/128 exact) and +87% faster under spill on Intel Arc Battlemage (0.2.37), so it stays ON under spill; MTP under spill stays blocked.
    Unknown video memory or build: False."""
    if not vram_gib or str(drafter or "").strip().lower() == "dflash2":
        return False
    need = sycl_drafter_need_gib(build, drafter)
    return need is not None and float(vram_gib) < need


def _hip_spill_plain_here(archs=None) -> bool:
    """Is the AMD spill rule on for this PC's HIP cards (``archs`` for tests)?  Off when every card is of a class measured on the main route (HIP_SPILL_PLAIN_OFF_ARCHS); on otherwise, and when no card can be read."""
    if not HIP_SPILL_PLAIN:
        return False
    try:
        from strata_control import qwen4_family
        found = qwen4_family._hip_archs_detected(archs)
    except Exception:                                        # noqa: BLE001
        found = []
    return not (found and all(a in HIP_SPILL_PLAIN_OFF_ARCHS for a in found))


def mtp_auto_off_build(build, vram_gib, backend=None, archs=None) -> str | None:
    """Why Auto leaves the draft layer off for this build on this CUDA card (the build's experts do not all fit the card's video memory: vram_need_gib at 128K with the drafter), or None.
    On Intel Arc (sycl): see SYCL_AUTO_PLAIN_WHY above (a card that cannot be read is treated as one that does not hold the build).
    On AMD (hip): see HIP_SPILL_PLAIN_WHY (a card that cannot be read keeps the draft layer, as before)."""
    if str(backend or "").lower() == "sycl":
        need = sycl_auto_mtp_need_gib(build)
        if need is None or not vram_gib or float(vram_gib) < need:
            return SYCL_AUTO_PLAIN_WHY
        return None
    if str(backend or "").lower() == "hip":
        if build in BUILD_BYTES and vram_gib and float(vram_gib) < vram_need_gib(build, DEFAULT_CONTEXT, mtp=True, kv="int8") and _hip_spill_plain_here(archs):
            return HIP_SPILL_PLAIN_WHY
        return None
    why = MTP_AUTO_OFF_BUILDS.get(build or "")
    if not why or str(backend or "").lower() != "cuda" or not vram_gib:
        return None
    if float(vram_gib) >= vram_need_gib(build, DEFAULT_CONTEXT, mtp=True, kv="int8"):
        return None
    return why


#: `--vision-reserve-mib 0` where a .strata tier does not fully fit a discrete CUDA card WITH the picture reader (MEASURED 2026-12-05, Windows, RTX 5070 12 GB, CUDA 13.0, engine 0.1.75: the reader keeps 1137 MiB free of experts at
#: the start by default, Balanced decodes 21.6 tok/s against 28.8 with pictures off and 27.3 on the released 0.1.74, Compact 93.9 against 111.5).  With 0 the engine keeps nothing back: at the first picture the reader's
#: weights go to the card if they fit, else the CPU encoder reads it.  {build: why}; the cards are the ones below vram_need_gib(build, ctx, vision=True): the whole build and the reader do not fit.
VISION_RESERVE_ZERO_BUILDS: dict = {b: "its experts do not all fit this card with the picture reader" for b in ("Compact", "Balanced", "Ultra")}


def vision_reserve_zero_why(build, vram_gib, backend=None, ctx=None, kv=None, mtp=True) -> str | None:
    """Why this start passes `--vision-reserve-mib 0` (a .strata tier on a discrete CUDA card that holds less than the Control's own vram_need_gib of the build WITH the picture reader), or None."""
    why = VISION_RESERVE_ZERO_BUILDS.get(build or "")
    if not why or str(backend or "").lower() != "cuda" or not vram_gib:
        return None
    if float(vram_gib) >= vram_need_gib(build, ctx or DEFAULT_CONTEXT, vision=True, mtp=bool(mtp), kv=kv or "int8"):
        return None
    return why


def mtp_auto_off_card(card_name) -> str | None:
    """Why Auto leaves the draft layer off on this card (it measured slower there), or None when the card is not in MTP_AUTO_OFF_CARDS."""
    low = str(card_name or "").lower()
    for word, why in MTP_AUTO_OFF_CARDS.items():
        if str(word).lower() in low:
            return str(why)
    return None


def strata_install_names(build: str, *, backend: str | None = None, vram_gib: float | None = None, ram_gib: float = 0.0, unified: bool = False, ctx: int | None = None, ple: str | None = None,
                         vision: bool = True, mtp_mode: str = "auto", loop: bool = False, card_name: str | None = None) -> list[str]:
    """The files setup.install_qwen4 fetches for a .strata build on this PC, in download order: the build, the PLE table the rule picks (Q8 where the RAM holds it, the person's own --ple over the rule), then the Vision shard,
    the MTP sidecar and the Loop file only where the engine takes them and the choice wants them.  The ONE list the plan, the catalog label and the download figure read; tools/test_qwen4_download_label.py runs
    the real install over every tier to prove it is what setup fetches."""
    from strata_control import qwen4_family as F
    mtp = str(mtp_mode or "auto").lower() != "off"
    if str(mtp_mode or "auto").lower() == "auto" and not mtp_auto_on(None if unified else vram_gib, unified, build, card_name, backend):       # MTP Auto: off on a small card (setup does the same)
        mtp = False
    if build in F.BUILDS and (vision or mtp) and not (F.vision_ready(build, backend) and F.mtp_ready(build, backend)):
        if not F.vision_ready(build, backend):
            vision = False
        if not F.mtp_ready(build, backend):
            mtp = False
    loop = bool(loop) and F.loop_ready(build, backend)
    chosen = (str(ple).upper() if ple else None) or advise(None if unified else vram_gib, float(ram_gib or 0.0), unified=unified, ctx=ctx, build=build, ple=None, vision=vision, mtp=mtp, loop=loop, backend=backend)["ple"]
    return F.files_of(build, vision=True, mtp=mtp, ple=chosen, loop=loop)          # the Vision file always comes with the model (owner, 0.2.28): the box decides use, not the download


def mtp_auto_on(vram_gib: float | None, unified: bool = False, build: str | None = None, card_name: str | None = None, backend: str | None = None) -> bool:
    """What `--mtp auto` (the default) comes to: True for a unified pool and for a discrete card of MTP_AUTO_MIN_VRAM_GIB or more, False below that and for a card in MTP_AUTO_OFF_CARDS.  (`build` is
    for a future per-build row: the .strata builds' sidecar is 0.35 GB and the GGUF build's 1.95 GB drafter follow the same rule today.)"""
    if str(backend or "").lower() == "sycl":                  # Intel Arc: its own rule (mtp_auto_off_build); a shared-memory iGPU is never "fits"
        return not unified and mtp_auto_off_card(card_name) is None and mtp_auto_off_build(build, vram_gib, backend) is None
    if unified:
        return True
    if mtp_auto_off_card(card_name) is not None or mtp_auto_off_build(build, vram_gib, backend) is not None:
        return False
    if not vram_gib and str(backend or "").lower() in ("cuda", "hip"):         # a discrete card whose memory could not be read: on (never a silent off; setup says VRAM_UNKNOWN_MTP_LINE)
        return True
    return bool(vram_gib) and float(vram_gib) >= MTP_AUTO_MIN_VRAM_GIB


#: The line setup says when the card's memory could not be read and Drafting Auto keeps the draft layer on (mtp_auto_on).
VRAM_UNKNOWN_MTP_LINE = "Graphics memory could not be read; the draft layer (MTP) stays on (Drafting Auto). Choose Drafting Off if this card has under 6 GB."


def mtp_mode_resolved(word: str | None, vram_gib: float | None, unified: bool = False, build: str | None = None, card_name: str | None = None, backend: str | None = None) -> str:
    """The draft-layer mode of a start: an explicit "on" or "off" wins; "auto" (or nothing said) is "auto" (the engine decides at start) where mtp_auto_on, else "off"."""
    w = str(word or "auto").lower()
    if w == "on" and str(backend or "").lower() == "sycl" and not unified and sycl_drafter_unfit(build, vram_gib, "mtp"):          # Intel Arc: an On that does not fit the card is plain (SYCL_NOFIT_NOTE)
        return "off"
    if w in ("on", "off"):
        return w
    return "auto" if mtp_auto_on(vram_gib, unified, build, card_name, backend) else "off"


def mtp_auto_note(vram_gib: float | None, card_name: str | None = None, build: str | None = None, backend: str | None = None) -> str:
    """The plain sentence for an Auto that resolved to off: the card is under the threshold, or it is a card (or a build on this card) that measured slower."""
    why = mtp_auto_off_card(card_name)
    if why:
        return f"The draft layer (MTP) is off by default on this card because it measured slower here ({why}); --mtp on turns it on."
    why = mtp_auto_off_build(build, vram_gib, backend)
    if why:
        return f"The draft layer (MTP) is off by default for {build} on this card because {why}; --mtp on turns it on."
    return f"The draft layer (MTP) is off by default on a card under {MTP_AUTO_MIN_VRAM_GIB:g} GB; --mtp on turns it on."


AUTO_HELP = f"Auto turns the draft layer on for graphics cards of {MTP_AUTO_MIN_VRAM_GIB:g} GB or more."

#: the speculative depth K of the draft layer (`--spec K --spec-min-p 0.5`): 3 by default, with data-backed per-card
#: overrides in MTP_SPEC_BY_CARD (lower-case card-name substrings; v0.2.45 D2 recorded-replay sweep across RTX 5090,
#: RTX PRO 6000 Blackwell, RTX 5080, RTX 5070 Ti, and RTX A4000 verified K=4 wins +2.3%..+9.8% geomean at 100% token parity).
MTP_SPEC_DEFAULT = 3
MTP_SPEC_BY_CARD: dict = {
    "rtx 5090": 4,
    "rtx pro 6000": 4,
    "rtx 5080": 4,
    "rtx 5070 ti": 4,
    "rtx a4000": 4,
}
MTP_SPEC_MIN_P = 0.5


#: K by (source, backend) where it is not MTP_SPEC_DEFAULT: a .strata tier on a Mac keeps `--spec 2` with the drafter (Q4-METAL's measurements: Compact 81-86 tok/s without MTP, 124-137 with)
MTP_SPEC_BY_SOURCE_BACKEND = {("strata", "metal"): 2}


def mtp_spec_k(card_name: str | None = None, build: str | None = None, backend: str | None = None) -> int:
    """The K of `--spec K` for this card: a per-card override first, then the (source, backend) table (a .strata tier on a Mac: 2), else MTP_SPEC_DEFAULT (3)."""
    low = str(card_name or "").lower()
    for word, k in MTP_SPEC_BY_CARD.items():
        if str(word).lower() in low:
            return int(k)
    src = "strata" if build in BUILD_BYTES else "gguf"
    return int(MTP_SPEC_BY_SOURCE_BACKEND.get((src, str(backend or "cuda").lower()), MTP_SPEC_DEFAULT))


# ---- the engine's "needs a newer engine" words (Inkling's and Ling's pattern): an engine that is installed but too old for this family ----
ENGINE_TOO_OLD = ("Qwen4-35B-A3B needs a newer engine than the one installed. Run `strata update` (or Download / repair in the app) to fetch the engine for it; "
                  "the Strata engine and your other models are not changed.")
