"""Where NemoChonk-Nano-95B-A7B's memory goes on this PC, and the engine arguments that follow: the rule of the launcher and of setup (the model lists use `memory_gb`, `advise`).

The numbers are the ENGINE's own (engine/src/nemochonk), not a guess of this module:
  * trunk (everything that is not a routed expert: the 32 GDP + 8 DSA mixers, the 4 dense FFNs, the shared experts, the embeddings and the LM head) 4.95 GiB, replicated on every card of an
    expert-parallel start (docs 01_NEMOCHONK_ENGINE_ARCHITECTURE.md section 12: "Replicates the ~4.95 GiB trunk and partitions all ... experts disjointly across 2 or 4 GPUs");
  * fixed VRAM = trunk + Section 2 + GDP state + DMTP5 + activation scratch + driver headroom (NemoChonkPackReader::compute_dry_run_gpu_plan, nemochonk_file.cpp): GDP state is 15.09 MiB a
    running slot (32 layers x (24x64x128 + 16896x3 values) x 2 bytes), DMTP5 300 MiB, activation scratch at most 256 MiB, driver headroom 256 MiB;
  * KV per token: 8 DSA layers x 640 B (fp8) = 5120 B, 8 x 544 B (k8v4), 8 x 1152 B (bf16) (nemochonk_abi.hpp dsa_layer_bytes_per_token); one more layer with DMTP5 on;
  * experts that miss the card go to pinned RAM up to 45 % of the available RAM, the rest is read from the SSD; a unified-memory PC has no pinned complement (one pool);
  * tiers: `vram` (all experts on the card), `hybrid` (the hot ones on the card, the rest in RAM), `nvme` (part read from the SSD) (nemochonk_main.cpp compute_gpu_plan).
The rule below is the same arithmetic written for the launcher.  When the installed engine can answer `strata-nemochonk --gpu-plan --json`, `engine_plan()` asks it and `merge_engine_plan()` lets
its numbers replace these: the engine's word wins over this table.  Nothing here is a speed figure: the speed tables are measured on real cards and live in the release notes, not in the code.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from strata_control import nemochonk_family as F

GIB = 2 ** 30
TRUNK_GIB = 4.95                    # architecture doc, section 12
SECTION2_GIB = 0.10                 # lookahead / draft screening head: 51 MiB L2 head + ids + small tables (architecture doc, section 5)
GDP_SLOT_GIB = F.GDP_STATE_MIB_PER_SLOT / 1024.0
DMTP5_VRAM_GIB = 300 / 1024.0       # nemochonk_file.cpp: dmtp5_vram_bytes
ACT_SCRATCH_GIB = 0.25              # nemochonk_file.cpp: act_scratch (at most 256 MiB)
DRIVER_HEADROOM_GIB = 0.25          # nemochonk_file.cpp: driver_headroom (256 MiB once the model is 1 GiB or more)
EXPERT_RESERVE_GIB = 0.50           # nemochonk_main.cpp: free_for_experts keeps 0.50 GiB
PINNED_RAM_ROOF = 0.45              # nemochonk_file.cpp: pinned_ram_roof = 45 % of the available RAM (not on a unified-memory PC)
OS_RESERVE_GIB = 6.0                # RAM left to the system and the person's programs (the Ling rule: the available RAM less 6 GiB)
MAC_POOL_SHARE = 0.75               # Metal's working-set limit: about three quarters of a Mac's memory
UMA_SYSTEM_GIB = 8.0                # a unified-memory PC (Strix Halo, DGX Spark): the pool is the RAM less what the system keeps
KV_LAYER_BYTES = {"fp8": 640, "k8v4": 544, "bf16": 1152}
DSA_LAYERS = 8
#: a card of less than this many GiB starts without DMTP5 unless asked: the draft head and its extra KV layer take room the experts need, and D-Cut trims the tree on small cards anyway
SMALL_CARD_GIB = 12.0
#: a KV cache bigger than this is kept partly in host RAM (`--kv-host auto`, docs: the 4 GiB ring of the 1M-context runs) and the engine grows it on demand (`--vram-elastic`)
KV_HOST_ABOVE_GIB = 4.0
ELASTIC_ABOVE_CTX = 262_144
MIN_CONTEXT = 4096
SSD_NOTICE_GIB = 0.5                 # less than this much read from the SSD is page cache, not a tier of its own
MIN_RAM_GIB = 16                    # the model lists' minimum: a PC with less cannot hold the trunk, the KV and the system together
EP_WORLDS = (2, 4)

MODE_OF = {"vram": "A", "hybrid": "B", "nvme": "C"}
MODE_WORDS = {
    "vram": "fits in video memory",
    "hybrid": "the hot experts in video memory, the rest in RAM",
    "nvme": "part read from the SSD (slow)",
}


def experts_gib(build: str) -> float:
    """The routed experts of a build (the pack less the trunk and Section 2): 28 layers x 512 experts."""
    return max(0.0, F.FILES[F.build_file(build)][0] / GIB - TRUNK_GIB - SECTION2_GIB)


def memory_gb(build: str) -> float:
    """The whole pack in GB (what the model lists call the memory the model wants)."""
    return F.FILES[F.build_file(build)][0] / 1e9


def kv_gib(ctx: int, kv: str = F.DEFAULT_KV, dmtp5: bool = True) -> float:
    layers = DSA_LAYERS + (1 if dmtp5 else 0)
    return layers * KV_LAYER_BYTES.get(kv, KV_LAYER_BYTES["fp8"]) * int(ctx) / GIB


def fixed_gib(slots: int = 1, dmtp5: bool = True) -> float:
    """VRAM that does not depend on where the experts are or on the context: the trunk, Section 2, the GDP state of every slot, DMTP5, scratch, headroom."""
    return TRUNK_GIB + SECTION2_GIB + GDP_SLOT_GIB * max(1, int(slots)) + (DMTP5_VRAM_GIB if dmtp5 else 0.0) + ACT_SCRATCH_GIB + DRIVER_HEADROOM_GIB


def dmtp5_wanted(choice, vram_gib: float | None, unified: bool = False) -> bool:
    """Is the DMTP5 drafter in this start: `on` / `off` win; nothing said is the family default (on) except on a discrete card under 12 GiB (and no card at all)."""
    word = str(choice or "").strip().lower()
    if word in ("on", "true", "1", "yes"):
        return True
    if word in ("off", "false", "0", "no"):
        return False
    if not F.DEFAULT_DMTP5:
        return False
    if unified:
        return True
    return bool(vram_gib) and float(vram_gib) >= SMALL_CARD_GIB


def pick_cards(cards, unified: bool = False) -> tuple[list[float], int]:
    """(the cards the engine uses, the expert-parallel world): one card, or 2 / 4 equal ones (within 10 %: the engine partitions the experts evenly, so the smallest decides).  Any other count
    uses the biggest card alone (a mix of sizes is left out: --ep needs equal cards)."""
    sizes = sorted((float(c) for c in (cards or []) if c and float(c) > 0), reverse=True)
    if not sizes or unified:
        return sizes[:1], 1
    for n in (4, 2):
        if len(sizes) >= n and sizes[n - 1] >= sizes[0] * 0.9 and n in EP_WORLDS:
            return [sizes[n - 1]] * n, n
    return sizes[:1], 1


def pool_gib(ram_gib: float, mac: bool = False) -> float:
    """The shared pool of a unified-memory PC."""
    return max(0.0, float(ram_gib) * MAC_POOL_SHARE) if mac else max(0.0, float(ram_gib) - UMA_SYSTEM_GIB)


def plan(build: str, cards, ram_gib: float, *, ctx: int = F.DEFAULT_CONTEXT, slots: int = F.DEFAULT_PARALLEL, vision: bool = True, dmtp5=None, kv: str = F.DEFAULT_KV,
         tier: str = "auto", unified: bool = False, mac: bool = False, disk_free_gib: float | None = None, vram_budget_gib: float | None = None) -> dict:
    """The placement of one start.  `cards`: the usable cards' video memory in GiB (empty: no card, the processor runs everything); `ram_gib`: the PC's RAM; `unified`: one memory pool (Strix Halo,
    DGX Spark, a Mac; `mac` for the Metal share).  Returns a dict: tier (vram | hybrid | nvme), mode (A | B | C), ctx (cut down when the card cannot hold it), kv, slots, ep, kv_host, elastic, dmtp5,
    vision, vram_use_gib, ram_use_gib, ssd_gib, resident_pct, fits, need_more_gib, words, warnings, args."""
    if build not in F.MODEL_FILES:
        raise KeyError(build)
    tier = tier_flag(tier)
    if kv not in F.KV_FORMATS:
        kv = F.DEFAULT_KV
    slots = max(1, min(int(slots or 1), F.PARALLEL_MAX))
    ram = max(0.0, float(ram_gib or 0.0))
    warnings: list[str] = []
    experts = experts_gib(build)
    used_cards, ep = pick_cards(cards, unified)
    if cards and len([c for c in cards if c]) > 1 and ep == 1 and not unified:
        warnings.append("Several cards of different sizes: the biggest one is used alone (two or four equal cards are used together).")
    if unified:
        pool = pool_gib(ram, mac)
        vram = pool
        discrete = False
    else:
        vram = float(vram_budget_gib) if vram_budget_gib else (used_cards[0] if used_cards else 0.0)
        discrete = bool(used_cards)
    use_dmtp5 = dmtp5_wanted(dmtp5, vram if discrete else None, unified)
    want_ctx = max(MIN_CONTEXT, min(int(ctx or F.DEFAULT_CONTEXT), F.MAX_CONTEXT))
    # one expert-parallel card holds the whole trunk, its share of the experts and (conservatively) the whole KV
    fixed = fixed_gib(slots, use_dmtp5)
    got_ctx = want_ctx
    if discrete:
        room = vram - fixed
        # the KV floor must fit the card; a bigger context lives in host RAM (--kv-host) and grows on demand
        floor_kv = kv_gib(min(want_ctx, MIN_CONTEXT * 2), kv, use_dmtp5)
        if room < floor_kv:
            if slots > 1:
                warnings.append(f"This card cannot hold {slots} conversations at once next to the model's fixed part; one is used.")
                slots = 1
                fixed = fixed_gib(1, use_dmtp5)
                room = vram - fixed
            if use_dmtp5 and dmtp5 not in ("on", True):
                use_dmtp5 = False
                fixed = fixed_gib(slots, False)
                room = vram - fixed
        total_vram = sum(used_cards) if ep > 1 else vram
        kv_total = kv_gib(want_ctx, kv, use_dmtp5)
    else:
        total_vram = vram
        kv_total = kv_gib(want_ctx, kv, use_dmtp5)
    kv_host = None
    elastic = False
    if kv_total > KV_HOST_ABOVE_GIB:
        kv_host = "auto"
    if want_ctx >= ELASTIC_ABOVE_CTX and discrete:
        elastic = True
    # the card holds the KV of the first 128K tokens at most when the context is long: the rest is the host's ring (kv_host), so the placement counts a bounded KV
    kv_on_card = min(kv_total, kv_gib(min(want_ctx, F.DEFAULT_CONTEXT), kv, use_dmtp5)) if (kv_host or elastic) else kv_total
    vision_ram = F.gib_of(F.VISION_FILE) if vision else 0.0
    # --- experts: card, then pinned RAM (45 % of what is available), then the SSD
    if discrete:
        per_card_fixed = fixed + kv_on_card
        exp_vram = max(0.0, min(experts, total_vram - ep * per_card_fixed - EXPERT_RESERVE_GIB * ep))
        avail_ram = max(0.0, ram - OS_RESERVE_GIB - vision_ram)
        pinned = avail_ram * PINNED_RAM_ROOF
        rest = experts - exp_vram
        exp_ram = min(rest, pinned)
        ssd = max(0.0, rest - exp_ram)
        vram_use = min(total_vram, ep * per_card_fixed + exp_vram)
        host_fixed = 0.0
    elif unified:
        per_fixed = fixed + kv_on_card
        exp_vram = max(0.0, min(experts, vram - per_fixed - vision_ram))
        exp_ram = 0.0                                 # one pool: nothing is "in RAM" apart from the card part
        ssd = max(0.0, experts - exp_vram)
        vram_use = min(vram, per_fixed + exp_vram + vision_ram)
        host_fixed = 0.0
    else:                                             # no card: the processor holds everything the RAM can
        host_fixed = fixed + kv_on_card
        avail_ram = max(0.0, ram - OS_RESERVE_GIB - vision_ram)
        exp_vram = 0.0
        exp_ram = min(experts, max(0.0, avail_ram - host_fixed))
        ssd = max(0.0, experts - exp_ram)
        vram_use = 0.0
    if tier in ("vram", "hybrid", "nvme"):
        chosen = tier
    else:
        chosen = "vram" if ssd <= 0.0 and exp_ram <= 0.0 and exp_vram >= experts - 1e-9 else "hybrid" if ssd <= SSD_NOTICE_GIB else "nvme"
    resident_pct = 100.0 * exp_vram / experts if experts else 100.0
    need_more = 0.0
    fits = True
    if discrete:
        if vram - fixed < kv_gib(MIN_CONTEXT, kv, use_dmtp5) + 0.05:
            fits = False
            need_more = fixed + kv_gib(MIN_CONTEXT, kv, use_dmtp5) + 0.05 - vram
    elif unified:
        if vram < fixed + kv_gib(MIN_CONTEXT, kv, use_dmtp5):
            fits = False
            need_more = fixed + kv_gib(MIN_CONTEXT, kv, use_dmtp5) - vram
    else:
        if ram - OS_RESERVE_GIB < host_fixed + vision_ram:
            fits = False
            need_more = host_fixed + vision_ram + OS_RESERVE_GIB - ram
    ram_use = exp_ram + vision_ram + (host_fixed if not discrete and not unified else 0.0)
    words = describe(chosen, build, vram_use, ram_use, ssd, exp_vram, experts, fits, need_more, discrete=discrete, unified=unified, ep=ep)
    if ssd > 0.5 and chosen != "nvme" and tier in ("vram", "hybrid"):
        warnings.append(f"--tier {tier} asked for more memory than this PC has: {ssd:.1f} GiB of experts would not fit; the engine reads them from the SSD.")
    if not discrete and not unified:
        warnings.append("No graphics card was found: the processor runs the model (the experts in RAM); expect a few tokens a second at best.")
    if chosen == "nvme" and fits:
        warnings.append(f"{ssd:.1f} GiB of the experts do not fit in video memory and RAM and are read from the SSD (slow); more RAM or a bigger card makes it faster.")
    args = engine_args(chosen if tier in F.TIERS and tier != "auto" else "auto", got_ctx, kv, slots, kv_host, elastic, ep)
    return {"build": build, "tier": chosen, "mode": MODE_OF[chosen], "tier_flag": tier if tier in F.TIERS else "auto", "ctx": got_ctx, "kv": kv, "slots": slots, "ep": ep,
            "kv_host": kv_host, "elastic": elastic, "dmtp5": use_dmtp5, "vision": bool(vision), "vram_use_gib": round(vram_use, 2), "ram_use_gib": round(ram_use, 2),
            "ssd_gib": round(ssd, 2), "experts_gib": round(experts, 2), "experts_vram_gib": round(exp_vram, 2), "experts_ram_gib": round(exp_ram, 2), "resident_pct": round(resident_pct, 1),
            "fits": fits, "need_more_gib": round(need_more, 2), "words": words, "warnings": warnings, "args": args, "unified": bool(unified), "cards": used_cards, "source": "table"}


def describe(tier: str, build: str, vram_use: float, ram_use: float, ssd: float, exp_vram: float, experts: float, fits: bool, need_more: float, *, discrete: bool, unified: bool, ep: int) -> str:
    """The plain sentence of a placement."""
    if not fits:
        return f"does not fit: needs {need_more:.1f} GiB more {'RAM' if not discrete and not unified else 'memory'} to start"
    if unified:
        if ssd <= 0.0:
            return f"fits in the shared memory ({vram_use:.1f} GiB)"
        return f"part read from the SSD (slow): {ssd:.1f} GiB of the experts do not fit the shared memory"
    if not discrete:
        return "runs on the processor (no graphics card): " + (f"{ssd:.1f} GiB of the experts are read from the SSD (slow)" if ssd > 0 else f"all experts in RAM ({ram_use:.1f} GiB)")
    where = f"{ep} cards together, " if ep > 1 else ""
    if tier == "vram":
        return f"{where}fits in video memory ({vram_use:.1f} GiB)"
    if tier == "hybrid":
        return f"{where}the hot experts in video memory ({exp_vram:.1f} of {experts:.1f} GiB), the rest in RAM ({ram_use:.1f} GiB)"
    return f"{where}part read from the SSD (slow): {ssd:.1f} GiB of {experts:.1f} GiB of experts, the rest in video memory and RAM"


def engine_args(tier: str, ctx: int, kv: str, slots: int, kv_host: str | None, elastic: bool, ep: int, script_filter: str = F.DEFAULT_SCRIPT_FILTER) -> list[str]:
    """The flags of `strata-nemochonk serve` this plan writes (the model, DMTP5 and tokenizer paths are added by the caller)."""
    a = ["--max-context", str(int(ctx)), "--kv", kv, "--tier", tier if tier in F.TIERS else "auto", "--max-running", str(int(slots))]
    if kv_host:
        a += ["--kv-host", str(kv_host)]
    if elastic:
        a += ["--vram-elastic"]
    if ep and int(ep) > 1:
        a += ["--ep", str(int(ep))]
    a += ["--script-filter", script_filter]
    return a


def advise(build: str, cards, ram_gib: float, **kw) -> dict:
    """plan() with the pieces setup and the launcher print: the plan, its warnings."""
    p = plan(build, cards, ram_gib, **kw)
    return {"plan": p, "tier": p["tier"], "mode": p["mode"], "warnings": list(p["warnings"]), "words": p["words"], "args": p["args"]}


def supported_context(build: str, cards, ram_gib: float, **kw) -> list[int]:
    """The contexts of F.CONTEXTS that start on this PC (the KV floor fits next to the fixed part); at least the smallest."""
    out = []
    for c in F.CONTEXTS:
        if plan(build, cards, ram_gib, ctx=c, **kw)["fits"]:
            out.append(c)
    return out or [F.CONTEXTS[0]]


def download_gib(build: str, *, vision: bool = True, dmtp5: bool = True, have=()) -> float:
    """The download in GiB, tokenizer files included, less what `have` (file names) already is."""
    names = [n for n in F.files_of(build, vision, dmtp5) if n not in set(have)]
    return sum(F.FILES[n][0] for n in names) / GIB


def recommend(cards, ram_gib: float, *, unified: bool = False, mac: bool = False, **kw) -> str:
    """The build this PC should get: Ultra (the better one) unless it would be read from the SSD and Compact would not; Compact when both would (it reads less)."""
    ultra = plan("Ultra", cards, ram_gib, unified=unified, mac=mac, **kw)
    if ultra["tier"] != "nvme" or not ultra["fits"]:
        return "Ultra" if ultra["fits"] else "Compact"
    return "Compact"


def tier_flag(word) -> str:
    """The engine's --tier word of a person's choice: A / B / C (the words the other tiered model takes) or vram / hybrid / nvme; anything else is auto."""
    w = str(word or "auto").strip().lower()
    return {"a": "vram", "b": "hybrid", "c": "nvme"}.get(w, w if w in F.TIERS else "auto")


# ---- the engine's own plan (`strata-nemochonk --gpu-plan --json`) ----

def engine_plan(exe, model, vram_gib: float, ram_gib: float, *, tier: str = "auto", kv: str = F.DEFAULT_KV, slots: int = 1, ctx: int = F.DEFAULT_CONTEXT, ep: int = 1, timeout: float = 30.0) -> dict | None:
    """Ask the installed engine for its placement (it reads only the pack's header and small sections: no card, no load).  None when it cannot be asked (no program, an older program, a failure)."""
    if not exe or not model or not Path(str(exe)).is_file() or not Path(str(model)).is_file():
        return None
    cmd = [str(exe), "--gpu-plan", "--json", "--model", str(model), "--vram-gib", f"{float(vram_gib):.2f}", "--ram-gib", f"{float(ram_gib):.2f}", "--tier", tier, "--kv", kv,
           "--max-running", str(int(slots)), "--max-context", str(int(ctx))]
    if ep and int(ep) > 1:
        cmd += ["--ep", str(int(ep))]
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=timeout, cwd=str(Path(str(exe)).parent))
        data = json.loads(done.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None
    return data if isinstance(data, dict) and data.get("ok") is True else None


def merge_engine_plan(p: dict, js: dict | None) -> dict:
    """The engine's answer replaces this table's numbers where it gives them: the tier, the experts on the card and in RAM, the KV.  A plan with no answer is returned as it is."""
    if not js:
        return p
    out = dict(p)
    tier = str(js.get("tier") or "")
    if tier in MODE_OF:
        out["tier"], out["mode"] = tier, MODE_OF[tier]
    ev, er = js.get("experts_vram_gib"), js.get("experts_ram_gib")
    if isinstance(ev, (int, float)) and isinstance(er, (int, float)):
        total = float(p["experts_gib"])
        out["experts_vram_gib"], out["experts_ram_gib"] = round(float(ev), 2), round(float(er), 2)
        out["ssd_gib"] = round(max(0.0, total - float(ev) - float(er)), 2)
        out["resident_pct"] = round(100.0 * float(ev) / total, 1) if total else 100.0
    out["source"] = "engine"
    out["words"] = describe(out["tier"], p["build"], out["vram_use_gib"], out["ram_use_gib"], out["ssd_gib"], out["experts_vram_gib"], out["experts_gib"], out["fits"], out["need_more_gib"],
                            discrete=bool(out["cards"]) and not out["unified"], unified=out["unified"], ep=out["ep"])
    return out
