"""Ling-3.2-Air memory-tier fit rule (strata_control/ling32_fit.py), pinned two ways:

1. against the ENGINE's planner: tests/data/ling32_fit_cases.json holds 328 cases (8..128 GiB cards, 8..256 GiB RAM, every --tier, budgets, contexts, prefetch off) whose
   expected values come from compiling engine/include/strata/ling32/ling32_tier_planner.hpp and running it over Section 3 of the real SQ-96 file; the Python twin must agree on
   every field of every case (same style as test_hy4_squant_fit.py: a table of hardware classes and the answer the engine gives);
2. against the numbers P2-RESULTS.md reports for the real file (24 GB + 16 GB RAM: Mode C, 93 ranks...), and the hardware classes of the task (8 / 12 / 16 / 24 / 32 / 48 / 96 GB
   cards, 16..256 GB RAM, unified-memory boxes: DGX Spark, Strix Halo).
"""
import json
from pathlib import Path

import pytest

from strata_control import ling32_family
from strata_control import ling32_fit as F

CASES = json.loads((Path(__file__).resolve().parents[1] / "data" / "ling32_fit_cases.json").read_text(encoding="utf-8"))
GIB = F.GIB


def test_rank_table_is_the_real_one():
    rt = F.rank_table()
    # "TABLE total=82492784640 max_slab=6045696 min_slab=3096576 n_moe=40 prefix125=21322874880" from the engine's build_rank_table over Section 3
    assert rt.n_exp == 512 and rt.total == 82_492_784_640 and rt.max_slab == 6_045_696 and rt.min_slab == 3_096_576
    assert rt.bytes_of_ranks(125) == 21_322_874_880
    assert CASES["table"].split()[1:] == ["total=%d" % rt.total, "max_slab=%d" % rt.max_slab, "min_slab=%d" % rt.min_slab, "n_moe=40", "prefix125=%d" % rt.bytes_of_ranks(125)]
    # Section 4 is the whole file but the headers: 86,845,456,384 B = trunk + lookahead + experts + the small sections
    assert rt.total < F.FILE_BYTES
    # ranks are not equal (rank 0 is the heaviest: 156.1 MiB over the 40 layers, rank 511 the lightest: 120.9 MiB, P2-RESULTS.md)
    assert abs(rt.prefix[1] / 1048576 - 156.1) < 0.1 and abs((rt.prefix[512] - rt.prefix[511]) / 1048576 - 120.9) < 0.1


@pytest.mark.parametrize("case", CASES["cases"], ids=lambda c: "v%.0f-r%.0f-%s-c%d-vb%.0f-rb%.0f-t%d-p%d" % (c["hw"]["vram_bytes"] / GIB, c["hw"]["ram_bytes"] / GIB, c["tier"], c["ctx"], c["vram_budget"] / GIB,
                                                                                                           c["ram_budget"] / GIB, c["turbo"], c["prefetch"]))
def test_python_planner_equals_engine_planner(case):
    got = F.plan_tier(case["hw"]["vram_bytes"], case["hw"]["ram_bytes"], tier=case["tier"], vram_budget=case["vram_budget"], ram_budget=case["ram_budget"], turbo_ssd=case["turbo"],
                      prefetch=case["prefetch"], ctx=case["ctx"], chunk=case["chunk"])
    for k, want in case["expect"].items():
        assert got[k] == want, f"{k}: python {got[k]!r}, engine {want!r}"
    assert (got["error"] != "") == (case["error"] != "")
    if case["error"]:
        assert got["error"] == case["error"]


def p(vram, ram, **kw):
    """The plan at 32K context (the table below is calibrated there; the launcher's own default is 128K, which costs a card about 1.5 GiB of experts more)."""
    kw.setdefault("ctx", 32768)
    return F.plan(vram, ram, **kw)


# ---- the hardware classes of the task: the engine's answer pinned as words ----

def test_card_classes_with_plenty_of_ram():
    # 96 GB card: everything resident (P2-RESULTS: "96 GB: Mode A")
    a = p(96, 128)
    assert a["tier"] == "A" and a["ssd_gb"] == 0 and a["ram_gb"] == 0 and a["vram_ranks"] == 512
    # 48 GB card + 128 GB RAM: tier B, nothing on the SSD
    b = p(48, 128)
    assert b["tier"] == "B" and b["ssd_gb"] == 0 and b["ram_gb"] > 20 and 0 < b["vram_ranks"] < 512
    # 32 / 24 / 16 / 12 / 8 GB cards with 128 GB RAM: B.  Up to 32.5 GiB of budget the engine's pool mode holds ONE LRU pool of expert slots on the card (0 hot ranks, every expert in
    # RAM), and the pool is the smaller the smaller the card is
    assert all(p(v, 128)["tier"] == "B" and p(v, 128)["vram_ranks"] == 0 and p(v, 128)["ram_ranks"] == 512 and p(v, 128)["pool_mode"] for v in (32, 24, 16, 12, 8))
    slots = [p(v, 128)["dyn_slots"] for v in (32, 24, 16, 12, 8)]
    assert slots == sorted(slots, reverse=True) and len(set(slots)) == len(slots)
    assert p(48, 128)["vram_ranks"] > 0 and not p(48, 128)["pool_mode"]                     # above the pool limit the static prefix applies
    # the engine ran 3701 slots on a 24 GB 3090 (0.1.72 package, the whole context's latent cache); the plan with the lazy cache is within 15 % above it
    assert 3300 < p(23.3, 214, ctx=131072, vision=True, mtp=True)["dyn_slots"] < 4300


def test_p2_results_numbers_for_the_real_file():
    # P2-RESULTS.md section 2: "32 GB card + 64 GB RAM: Mode B, 136 ranks per layer on the card (21.6 GiB) + 697 slots, 55.2 GiB pinned" (its own chunk/ctx, free memory 31.4 GiB)
    rt = F.rank_table()
    # "24 GB + 16 GB RAM: Mode C", "8 GB + 16 GB: Mode C, 7 ranks (1.1 GiB) + 164 slots, SSD 68.6 GiB" (chunk 256, ctx 8192)
    q = F.plan_tier(8 * GIB, 16 * GIB, chunk=256, ctx=8192)
    assert q["mode"] == "C" and q["vram_ranks"] == 7 and q["dyn_slots"] == 164
    assert abs(q["vram_prefix_bytes"] / GIB - 1.1) < 0.1 and abs(q["ssd_bytes"] / GIB - 68.6) < 0.2
    q = F.plan_tier(24 * GIB, 16 * GIB, chunk=256, ctx=8192)
    assert q["mode"] == "C" and q["vram_ranks"] == 93 and q["dyn_slots"] == 519
    assert abs(q["vram_prefix_bytes"] / GIB - 14.8) < 0.1 and abs(q["ssd_bytes"] / GIB - 54.9) < 0.2
    q = F.plan_tier(int(31.4 * GIB), 64 * GIB, chunk=256, ctx=8192)
    assert q["mode"] == "B" and q["ssd_bytes"] == 0 and abs(q["vram_prefix_bytes"] / GIB - 21.6) < 0.7
    assert rt.bytes_of_ranks(512) == rt.total


def test_ram_decides_between_b_and_c():
    # a card up to 32 GB holds only the pool, so every expert (82 GB) must sit in RAM for tier B: 96 GB RAM holds them, 64 GB does not (C, the rest from the SSD), and less RAM reads more
    assert p(24, 96)["tier"] == "B" and p(24, 64)["tier"] == "C" and 15 < p(24, 64)["ssd_gb"] < 30
    assert p(32, 96)["tier"] == "B" and p(32, 64)["tier"] == "C" and p(48, 64)["tier"] == "B" and p(48, 32)["tier"] == "C"      # a 48 GB card keeps a hot prefix: 64 GB RAM is enough
    c32 = p(24, 32)
    c16 = p(24, 16)
    assert c32["tier"] == "C" and c16["tier"] == "C" and c32["ssd_gb"] < c16["ssd_gb"]
    # 8 GB card + 16 GB RAM and 8 GB card + 256 GB RAM
    assert p(8, 16)["tier"] == "C" and p(8, 256)["tier"] == "B"
    # an 8 GB card keeps a small pool: the engine's fixed needs are about 4.5 GiB at chunk 256 in pool mode
    small = p(8, 64)
    assert small["vram_ranks"] == 0 and small["dyn_slots"] < 1000 and small["vram_fixed"] / GIB > 4.0


def test_user_tier_and_budgets_are_honoured():
    # --tier C on a machine that could do B: the engine plans C with the 16 GiB RAM it assumes
    forced = p(32, 128, tier="C")
    assert forced["tier"] == "C" and forced["ram_budget"] == 16 * GIB and any("assuming a 16 GiB" in n for n in forced["notes"])
    # --tier A on a card that cannot hold everything is an error, not a plan
    assert p(24, 128, tier="A")["ok"] is False and p(24, 128, tier="A")["tier"] is None
    adv = F.advise(24, 128, tier="A")
    assert adv["tier"] is None and adv["fits"] is False and "--tier vram" in " ".join(adv["warnings"]) and "cannot run" in adv["speed"]
    # --tier B with too little RAM is an error
    assert p(24, 16, tier="B")["ok"] is False
    # budgets shrink what the plan may use
    wide = p(32, 128)
    narrow = p(32, 128, vram_budget_gib=12, ram_budget_gib=48)
    assert narrow["dyn_slots"] < wide["dyn_slots"] and narrow["tier"] == "C" and narrow["ram_budget"] == 48 * GIB and narrow["vram_budget"] == 12 * GIB
    # a budget above the hardware is cut to the hardware, with a note
    over = p(16, 32, vram_budget_gib=200, ram_budget_gib=500)
    assert any("above what the card has free" in n for n in over["notes"]) and any("above the available RAM" in n for n in over["notes"])
    # turbo-ssd only exists in tier C
    assert p(24, 16, turbo_ssd=True)["turbo_ssd"] is True and p(24, 128, turbo_ssd=True)["turbo_ssd"] is False


def test_context_costs_little():
    # the latent cache is lazy in tier B / C (the plan counts 16384 rows and the cache grows): 8K and 128K plan almost the same, 8K a few pool slots more, never another tier
    a, b = p(24, 96, ctx=8192), p(24, 96, ctx=131072)
    assert a["tier"] == b["tier"] == "B" and 0 < a["dyn_slots"] - b["dyn_slots"] < 50 and a["kv_rows"] == 8192 and b["kv_rows"] == 16384
    assert p(96, 128, ctx=131072)["kv_rows"] == 0                                  # tier A keeps the whole context up front
    assert F.DEFAULT_CONTEXT in F.CONTEXTS and max(F.CONTEXTS) == F.MAX_CONTEXT


# ---- unified memory ----

def test_unified_memory_boxes():
    # DGX Spark (GB10, 128 GB pool, ~121 GiB usable): everything fits one pool
    spark = p(None, 121, unified=True)
    assert spark["tier"] == "A" and spark["ssd_gb"] == 0 and spark["unified"] is True
    # Strix Halo with 96 GiB mappable (a 128 GB box set to the usual maximum): holds the 77 GiB of experts + trunk
    assert p(None, 96, unified=True)["tier"] == "A"
    # 64 GiB pool (a 64 GB Strix Halo or Mac): no tier B in one pool; the rest of the file is read from the SSD
    small = p(None, 64, unified=True)
    assert small["tier"] == "C" and small["ram_ranks"] == 0 and small["ssd_gb"] > 15 and any("one memory pool" in n for n in small["notes"])
    # a 32 GiB pool
    tiny = p(None, 32, unified=True)
    assert tiny["tier"] == "C" and tiny["ssd_gb"] > small["ssd_gb"]


# ---- advice, flags, words ----

def test_advise_words_and_flags():
    a = F.advise(96, 128)
    assert a["tier"] == "A" and a["fits"] is True and a["args"] == [] and a["warnings"] == []
    c = F.advise(8, 16, disk_free_gb=60, ssd_gbps=0.5)
    assert c["tier"] == "C" and not c["fits"]
    text = " | ".join(c["warnings"])
    assert "read from the SSD" in text and "0.5 GB/s" in text and "free" in text and "GB are free" in text
    t = F.advise(24, 16, turbo_ssd=True)
    assert F.TURBO_SSD_NOTE in t["warnings"] and "faster, may change answers" in F.TURBO_SSD_NOTE
    assert "--turbo-ssd" in t["args"]
    # turbo-ssd outside tier C says it does nothing, and adds no false promise
    n = F.advise(96, 128, turbo_ssd=True)
    assert any("changes nothing" in w for w in n["warnings"])
    # AMD and Apple Silicon have an engine now; a backend that has none (Intel) is told
    assert not any("no engine yet" in w for w in F.advise(24, 64, backend="hip")["warnings"] + F.advise(24, 64, backend="metal")["warnings"])
    assert not any("no engine yet" in w for w in F.advise(24, 64, backend="sycl")["warnings"])                 # Intel ships (the switch is on)
    from unittest import mock
    with mock.patch.object(ling32_family, "SYCL_ENGINE_SHIPPED", False):
        assert any("no engine yet" in w for w in F.advise(24, 64, backend="sycl")["warnings"])


def test_tier_args_defaults_are_empty_and_aliases_map():
    assert F.tier_args() == []
    assert F.tier_args(tier="A") == ["--tier", "vram"] and F.tier_args(tier="B") == ["--tier", "hybrid"] and F.tier_args(tier="C") == ["--tier", "nvme"]
    got = F.tier_args(tier="C", vram_budget_gib=10, ram_budget_gib=16, turbo_ssd=True, cpu_coexec=4, map_experts=True)
    assert got == ["--tier", "nvme", "--vram-budget-gib", "10", "--ram-budget-gib", "16", "--turbo-ssd", "--cpu-coexec", "4", "--map-experts"]
    with pytest.raises(ValueError):
        F.plan(24, 64, tier="D")


def test_disk_and_download_sizes():
    assert F.FILE_BYTES == 86_845_456_384 and F.VISION_BYTES == 869_351_424
    assert F.disk_gb(vision=False) == 86.85 and F.disk_gb() == 87.71 and F.disk_gb(vision=True) == 87.71      # the Vision shard is in the default set
    assert F.advise(24, 64)["download_gb"] == 87.71 and F.advise(24, 64, vision=False)["download_gb"] == 86.85
    low = F.advise(24, 64, disk_free_gb=80)
    assert any("GB are free" in w for w in low["warnings"])
    assert not any("GB are free" in w for w in F.advise(24, 64, disk_free_gb=500)["warnings"])


def test_describe_matches_engine_text_shape():
    d = F.describe(F.plan_tier(24 * GIB, 16 * GIB, chunk=256, ctx=8192))
    assert d.startswith("tier C (card + RAM + SSD, O_DIRECT): lookahead k=4") and "VRAM 93 ranks/layer" in d and ", ring " in d and d.endswith("GiB")


# ---- pictures (L32-VISION): the encoder's memory is in the plan ----

def test_the_encoder_is_on_the_card_from_24_gib_and_on_the_cpu_below():
    gpu = F.vision_encoder(24.0)
    assert gpu["device"] == "gpu" and gpu["vram_bytes"] == F.VISION_WEIGHTS_BYTES + F.VISION_GPU_ACT_BYTES and gpu["host_bytes"] == 0
    assert F.VISION_WEIGHTS_BYTES == 829 * 2 ** 20
    cpu = F.vision_encoder(23.9)
    assert cpu["device"] == "cpu" and cpu["vram_bytes"] == 0 and cpu["host_bytes"] == F.VISION_CPU_HOST_BYTES
    assert F.vision_encoder(8.0, device="gpu")["device"] == "gpu" and F.vision_encoder(96.0, device="cpu")["device"] == "cpu"      # --vision gpu|cpu: the person's word
    assert F.vision_encoder(None, unified=True, pool_gib=121.0)["device"] == "gpu" and F.vision_encoder(None, unified=True, pool_gib=16.0)["device"] == "cpu"


def test_the_plan_with_pictures_gives_the_card_less_of_the_experts_and_the_engine_pin_does_not_move():
    off, on = p(24, 128), p(24, 128, vision=True)
    assert on["vision"]["device"] == "gpu" and on["vision"]["vram_mib"] == round(1.6 * 1024) and off["vision"]["on"] is False
    assert on["dyn_slots"] < off["dyn_slots"] and off["dyn_slots"] - on["dyn_slots"] <= 400 and on["tier"] == off["tier"]          # about 1.6 GiB = a few hundred pool slots, never a tier by itself
    assert on["vram_fixed"] - off["vram_fixed"] == F.VISION_WEIGHTS_BYTES + F.VISION_GPU_ACT_BYTES
    # below 24 GiB the encoder runs on the CPU: the card keeps its experts, the host memory pays about 1 GiB
    small_off, small_on = p(16, 128), p(16, 128, vision=True)
    assert small_on["vision"]["device"] == "cpu" and small_on["dyn_slots"] == small_off["dyn_slots"]
    assert small_on["host_fixed"] - small_off["host_fixed"] == F.VISION_CPU_HOST_BYTES
    # a 96 GB card still holds everything with the encoder; a card of 87 GiB (tier A from 86.3 GiB without it) needs 87.6 GiB with it
    assert p(96, 128, vision=True)["tier"] == "A"
    edge = F.plan_tier(int(87.0 * GIB), 128 * GIB, chunk=1024, ctx=32768)
    assert edge["mode"] == "A" and F.plan_tier(int(87.0 * GIB), 128 * GIB, chunk=1024, ctx=32768, vision_vram=F.VISION_WEIGHTS_BYTES + F.VISION_GPU_ACT_BYTES)["mode"] == "B"
    # the unified pool carries the encoder too
    assert p(None, 121, unified=True, vision=True)["tier"] == "A" and p(None, 121, unified=True, vision=True)["vision"]["device"] == "gpu"


# ---- a Windows iGPU with a probed cap (L32-HIP, Strix Halo gfx1151, 128 GB, 96 GiB carve-out): device and pinned memory share ONE cap, 8 GiB of free RAM is a floor ----

def test_igpu_example_of_l32_hip_is_reproduced():
    # their `ling32 --plan` on the Strix: VRAM budget 54 GiB, RAM 4 GiB -> 277 ranks per layer on the card + 710 dynamic slots + an 88-slot ring, SSD 31.5 GiB (tier C)
    a = F.plan(96, 31.6, gpu_cap_gib=63, vram_budget_gib=54, ram_budget_gib=4, chunk=256, ctx=8192, tier="C")
    assert a["tier"] == "C" and a["dyn_slots"] == 710 and a["ring_slots"] == 88
    assert abs(a["vram_ranks"] - 277) <= 2 and abs(a["ssd_bytes"] / GIB - 31.5) <= 0.5
    assert a["vram_budget"] == 54 * GIB and a["ram_budget"] == 4 * GIB and a["notes"] == []


def test_igpu_auto_plan_equals_the_engines_on_the_strix():
    # L32-HIP, f-ling32-hip 7f6ed103f, Strix Halo (96 GiB carve-out, cap probed 63.0 GiB, 27.3 GiB of Windows RAM available), chunk 1024, ctx 2400, --tier auto:
    # card budget 59.0 (= cap - 4), RAM tier 17.8 (= available - 9.5), plan = tier C, 297 ranks on the card (46.66 GiB) + 710 slots (4.0 GiB), 60 ranks in RAM (8.96 GiB), ring 177, SSD 21.2 GiB, fixed 6.28
    a = F.plan(None, 27.3, unified=True, gpu_cap_gib=63, ctx=2400, chunk=1024)
    assert a["tier"] == "C" and a["vram_ranks"] == 297 and a["dyn_slots"] == 710 and a["ram_ranks"] == 60 and a["ring_slots"] == 177
    assert abs(a["vram_prefix_bytes"] / GIB - 46.66) < 0.01 and abs(a["dyn_bytes"] / GIB - 4.0) < 0.05 and abs(a["ram_prefix_bytes"] / GIB - 8.96) < 0.01
    assert abs(a["ssd_bytes"] / GIB - 21.2) < 0.05 and abs(a["vram_fixed"] / GIB - 6.28) < 0.01
    assert a["notes"] == [] and a["gpu_cap_gib"] == 63         # the RAM tier is registered pages: not counted against the cap, so no overrun note


def test_igpu_cap_replaces_the_carve_out_and_the_ram_floor_is_8_gib():
    # the carve-out (96) is not the card: the cap less 4 GiB is; the RAM tier is the available RAM less the 8 GiB floor and 1.5 GiB (a discrete card: less 6 GiB)
    a = F.plan(96, 31.6, gpu_cap_gib=63, ctx=2400, chunk=1024)
    discrete = F.plan(96, 31.6, ctx=2400, chunk=1024)
    assert a["vram_budget"] < 63 * GIB - 4 * GIB and discrete["vram_budget"] > 95 * GIB - 1 * GIB * 0
    assert a["ram_budget"] < discrete["ram_budget"] - 3 * GIB                 # 9.5 GiB held back against 6
    # a floor of the person's own
    assert F.plan(96, 31.6, gpu_cap_gib=63, ram_floor_gib=12, ctx=2400, chunk=1024)["ram_budget"] < a["ram_budget"]
    # a cap above the card changes nothing for the card part (min), explicit budgets win
    big = F.plan(24, 64, gpu_cap_gib=200, ctx=8192, chunk=256)
    assert big["vram_budget"] == 24 * GIB - 600 * 2 ** 20 and F.plan(24, 64, ctx=8192, chunk=256)["vram_budget"] == 24 * GIB - 256 * 2 ** 20      # the iGPU path keeps the 600 MiB reserve, a discrete card in pool mode 256 MiB
    own = F.plan(96, 31.6, gpu_cap_gib=63, vram_budget_gib=54, ram_budget_gib=4, ctx=8192, chunk=256, tier="C")      # the earlier example: 54 GiB / 4 GiB
    assert own["vram_budget"] == 54 * GIB and own["ram_budget"] == 4 * GIB and own["dyn_slots"] == 710 and own["ring_slots"] == 88 and abs(own["vram_ranks"] - 277) <= 2
    # the card part and the ring must fit the cap less 4 GiB: a person's budget above it says so
    over = F.plan(96, 31.6, gpu_cap_gib=63, vram_budget_gib=62, ram_budget_gib=4, ctx=8192, chunk=256, tier="C")
    assert any("can allocate" in n for n in over["notes"])


def test_probe_cap_line_and_the_engine_call():
    assert F.parse_probe_cap("gpu_alloc_cap_gib=63.0 runtime_total_gib=107.9\n") == {"gpu_alloc_cap_gib": 63.0, "runtime_total_gib": 107.9}
    assert F.parse_probe_cap("") == {} and F.parse_probe_cap("runtime_total_gib=1") == {} and F.parse_probe_cap("gpu_alloc_cap_gib=oops") == {}
    import subprocess
    from unittest import mock
    done = mock.Mock(stdout="gpu_alloc_cap_gib=62.0 runtime_total_gib=107.9\n", returncode=0)
    with mock.patch.object(subprocess, "run", return_value=done) as run:
        assert F.probe_cap("/x/strata-ling32") == 62.0
    assert run.call_args[0][0] == ["/x/strata-ling32", "--probe-cap"]
    with mock.patch.object(subprocess, "run", return_value=mock.Mock(stdout="strata-ling32: unknown option --probe-cap", returncode=2)):
        assert F.probe_cap("/x/strata-ling32") is None                         # an engine before the flag: no cap, the launcher plans as before
    with mock.patch.object(subprocess, "run", side_effect=OSError):
        assert F.probe_cap("/x/strata-ling32") is None
    assert F.probe_cap(None) is None


# ---- the prefill chunk (f-ling32-int 2b47393e1: the engine picks 4096 from 70 GiB, 2048 from 30 GiB, else 1024, when it gets no --chunk) ----

def test_engine_chunk_rule_and_the_launchers_use_of_it():
    assert [F.engine_chunk(g) for g in (8, 24, 29.9, 30, 48, 69.9, 70, 96, None)] == [1024, 1024, 1024, 2048, 2048, 2048, 4096, 4096, 1024]
    # Mode A: everything is on the card, so the bigger chunk (faster prefill, measured in Mode A) costs no expert: the launcher passes the engine's own number when the plan is still A with it
    a = p(96, 128, ctx=32768, chunk=None)
    assert a["tier"] == "A" and a["chunk"] == 4096
    assert p(None, 121, unified=True)["chunk"] == 4096 and p(None, 121, unified=True)["tier"] == "A"
    # a card at the edge of A keeps the chunk it fits with (the engine's 4096 would push it into tier B)
    edge = p(88, 128)
    assert edge["tier"] == "A" and edge["chunk"] in (1024, 2048)                   # (a serve run keeps 32 logits rows, so a bigger chunk than the old estimate still fits; never the engine's 4096 here)
    # tiers B and C keep the small chunk: a bigger one would take hot ranks from the card and nothing measured says it pays there
    for v, r in ((32, 128), (48, 128), (24, 64), (8, 16)):
        got = p(v, r)
        assert got["tier"] in ("B", "C") and got["chunk"] == F.chunk_for(v)
    # an explicit chunk is never changed
    assert p(96, 128, chunk=1024)["chunk"] == 1024


def test_the_launcher_chunk_by_card_size():
    # L32-CUDA, RTX 5090 tier B: --chunk 256 made a 4062-token prefill 33 % slower and a 32K one 115 % slower than the engine's default; the small chunk stays where memory is the limit
<<<<<<< Updated upstream
<<<<<<< Updated upstream
    assert [F.chunk_for(g) for g in (8, 11.4, 11.5, 11.6, 12, 13.9, 14, 15.0, 15.5, 15.9, 16, 19.9, 20, 22.4, 23.3, 24, 26.9, 27, 29.9, 30, 31.4, 32, 39.5, 43.9, 44, 47.5, 47.9, 48, 96)] == [
        2048, 256, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 2048, 1024, 1024, 1024, 1024, 1024]
    # the nominal classes: a 16 GB card reports 15.9 GiB (an RTX 5070 Ti), a 24 GB card 23.x, a 32 GB card 31.4, a 48 GB card 47.5; the free memory after the desktop is a little less still
    for reported, nominal in ((15.9, 16), (15.5, 16), (14.4, 16), (23.5, 24), (22.4, 24), (20.5, 24), (31.4, 32), (29.0, 32), (47.5, 48), (45.0, 48)):
        assert F.chunk_for(reported) == F.chunk_for(nominal), (reported, nominal)
    assert F.chunk_for(23.5) == 2048 and F.chunk_for(15.9) == 2048 and F.chunk_for(12) == 2048 and F.chunk_for(11.0) == 256 and F.chunk_for(9.8) == 256 and F.chunk_for(7.6) == 2048 and F.chunk_for(8.9) == 2048 and F.chunk_for(5.9) == 256 and F.chunk_for(9.0) == 256   # 24 GB: L32-CUDA's 3090 / 4090 sweep; 16 GB: MID2 + L32-SMALL's A4000 gate (prefill +18 to +21 % with the pool regrow, decode flat)
    
    assert F.chunk_for(None) == 1024 and F.chunk_for(0) == 1024 and F.chunk_for(96, unified=True) == 1024
    assert p(32, 128)["chunk"] == 2048 and p(24, 128)["chunk"] == 2048 and p(12, 128)["chunk"] == 2048 and p(8, 128)["chunk"] == 2048
    # the card's own size decides the class where it is known: a 12 GB card with 1.2 GiB used by the desktop (10.8 GiB free) still takes 2048, an 11 GB or 10 GB card does not
    assert F.chunk_for(10.8, card_gib=11.95) == 2048 and F.chunk_for(10.0, card_gib=10.7) == 256 and F.chunk_for(9.0, card_gib=9.8) == 256
    assert F.plan(10.8, 128, card_gib=11.95)["chunk"] == 2048 and F.advise(10.8, 128, card_gib=11.95)["plan"]["chunk"] == 2048
    # variant (c): the 12 GB class and up take 2048 everywhere, Windows tier C included (the engine's planner headroom, f-ling32-int c966eccc17, is what keeps the card from over-committing); no flag besides --chunk
    for ram, pin in ((32, False), (64, False), (96, False), (128, False), (64, True), (128, True), (192, True)):
        got = F.plan(11.95, ram, ctx=131072, card_gib=11.95, pin_half=pin)
        assert got["chunk"] == 2048, (ram, pin, got["mode"], got["chunk"])
    # the pin cap moves nothing but the 8 GB class's chunk (and what follows from it: the pool numbers)
    for card in (6, 10, 12, 16, 20, 24, 32, 48):
        for ram in (16, 64, 128, 256):
            assert F.advise(card * 0.9, ram, ctx=131072, card_gib=float(card)) == F.advise(card * 0.9, ram, ctx=131072, card_gib=float(card), pin_half=True), (card, ram)
    for ram in (16, 64, 128):
        a, b = F.advise(7.2, ram, ctx=131072, card_gib=8.0), F.advise(7.2, ram, ctx=131072, card_gib=8.0, pin_half=True)
        moved = {k for k in set(a["plan"]) | set(b["plan"]) if a["plan"].get(k) != b["plan"].get(k)}
        assert moved <= {"chunk", "dyn_bytes", "dyn_slots", "vram_fixed", "vram_gb", "vram_total_planned"}, moved
        assert {k: v for k, v in a.items() if k != "plan"} == {k: v for k, v in b.items() if k != "plan"}
    # the 8 GB class (L32-SMALL's 3060 Ti, tier C, 62 GB RAM, loader-reserve fix 03006f62ed: 2048 beats 256 by 1.2 to 2.0x on Linux): 2048 except Windows in tier C
    got = F.plan(7.6, 62, ctx=131072, card_gib=8.0)
    assert (got["mode"], got["chunk"]) == ("C", 2048), (got["mode"], got["chunk"])
    got = F.plan(7.6, 64, ctx=131072, card_gib=8.0, pin_half=True)
    assert (got["mode"], got["chunk"]) == ("C", F.WINDOWS_TIER_C_CHUNK), (got["mode"], got["chunk"])
    # whichever chunk the Windows tier C constant names, the planner (the loader-reserve rule of 03006f62ed) must fit it on the 8 and 12 GB cards at the default context
    for card in (7.6, 11.95):
        for chunk in (256, 2048, 4096, F.WINDOWS_TIER_C_CHUNK):
            fit = F.plan(card, 64, ctx=131072, card_gib=card, pin_half=True, chunk=chunk)
            assert fit["ok"], (card, chunk, fit.get("notes"))
    assert F.plan(7.6, 64, ctx=131072, card_gib=8.0, pin_half=True, chunk=2048)["chunk"] == 2048
    assert F.plan(5.6, 62, ctx=131072, card_gib=6.0)["chunk"] == 256 and F.plan(9.4, 62, ctx=131072, card_gib=10.0)["chunk"] == 256
    assert F.plan(15.9, 64, card_gib=15.9)["chunk"] == 2048 and F.plan(15.9, 64, card_gib=15.9)["mode"] == "C"        # the 16 GB class keeps 2048 in tier C (L32-SMALL's A4000 gate)
    assert F.plan(11.95, 64, card_gib=11.95, chunk=2048)["chunk"] == 2048                                              # an explicit chunk is never changed
    assert F.small_card_class(7.6, 8.0) and F.small_card_class(7.0, 8.0) and not F.small_card_class(11.95) and not F.small_card_class(15.9) and not F.small_card_class(5.9) and not F.small_card_class(10.8) and not F.small_card_class(7.6, None, "hip")
=======
    assert [F.chunk_for(g) for g in (8, 12, 15.9, 16, 23.3, 24, 29.9, 30, 31.4, 32, 47.9, 48, 96)] == [256, 256, 256, 1024, 1024, 1024, 1024, 2048, 2048, 2048, 2048, 1024, 1024]
    assert F.chunk_for(None) == 1024 and F.chunk_for(0) == 1024 and F.chunk_for(96, unified=True) == 1024
    assert p(32, 128)["chunk"] == 2048 and p(24, 128)["chunk"] == 1024 and p(12, 128)["chunk"] == 256
>>>>>>> Stashed changes
=======
    assert [F.chunk_for(g) for g in (8, 12, 15.9, 16, 23.3, 24, 29.9, 30, 31.4, 32, 47.9, 48, 96)] == [256, 256, 256, 1024, 1024, 1024, 1024, 2048, 2048, 2048, 2048, 1024, 1024]
    assert F.chunk_for(None) == 1024 and F.chunk_for(0) == 1024 and F.chunk_for(96, unified=True) == 1024
    assert p(32, 128)["chunk"] == 2048 and p(24, 128)["chunk"] == 1024 and p(12, 128)["chunk"] == 256
>>>>>>> Stashed changes
    # the bigger chunk costs pool slots (its activation buffers), a few percent on a 24 GB card
    small, big = F.plan(24, 128, chunk=256, ctx=32768), F.plan(24, 128, chunk=1024, ctx=32768)
    assert 0 < small["dyn_slots"] - big["dyn_slots"] < 0.1 * small["dyn_slots"]


# ---- the MTP sidecar (L32-MTP): resident on the card in every tier ----

def test_mtp_bytes_are_the_file_plus_its_cache_ring_and_buffers():
    # L32-MTP: the sidecar file, 2,304 B of latent cache a context token, 70 MiB of KDA snapshots a K, about 45 MB of buffers
    got = F.mtp_bytes(32768, 4)
    assert got == 990_724_096 + 32768 * 2304 + 4 * 70 * 2 ** 20 + 45_000_000
    assert F.mtp_bytes(131072, 4) - F.mtp_bytes(32768, 4) == (131072 - 32768) * 2304
    assert F.mtp_bytes(32768, 2) < got
    assert F.MTP_SIDECAR_BYTES == ling32_family.MTP_PINS[ling32_family.MTP_FILE][0]            # the planner's file size is the pinned one
    assert 1.3e9 < got < 1.5e9                                      # about 1.4 GB with the 32K context and the ceiling of 4


def test_the_plan_with_mtp_costs_the_card_some_ranks_in_every_tier_and_the_pin_does_not_move():
    for v, r in ((24, 128), (32, 64), (16, 64)):
        off, on = p(v, r), p(v, r, mtp=True)
        assert on["mtp"]["on"] is True and off["mtp"]["on"] is False
        # pool mode (every card here is up to 32.5 GiB): the sidecar's resident bytes and 200 MiB of buffers come out of the pool, its 0.77 GiB of experts are pool slots pinned in RAM
        assert on["dyn_slots"] < off["dyn_slots"] and off["dyn_slots"] - on["dyn_slots"] < 400
        assert on["host_fixed"] - off["host_fixed"] == F.MTP_EXPERT_BYTES
        assert on["tier"] == off["tier"] or on["tier"] in ("B", "C")
    # the static layout (a card above 32.5 GiB, or the whole sidecar estimate in the fixed bytes): the edge test below
    big_off, big_on = p(48, 128), p(48, 128, mtp=True)
    assert big_on["vram_fixed"] - big_off["vram_fixed"] == F.mtp_bytes(32768, 4) and big_on["vram_ranks"] <= big_off["vram_ranks"]
    assert p(24, 128, mtp=True)["dyn_slots"] < p(24, 128)["dyn_slots"]                   # a 24 GB card gives up a few pool slots for the sidecar
    assert p(96, 128, mtp=True)["tier"] == "A"
    assert F.advise(96, 128)["plan"]["chunk"] == 4096 and F.advise(96, 128, mtp=True)["plan"]["chunk"] == 4096          # the launcher's plan (128K, pictures on): a serve run keeps 32 logits rows, so the engine's 4096 chunk still leaves every expert on the card with the sidecar
    # unified memory carries it too
    assert p(None, 121, unified=True, mtp=True)["tier"] == "A" and p(None, 121, unified=True, mtp=True)["mtp"]["vram_mib"] == round(F.mtp_bytes(32768, 4) / 2 ** 20)
    # the edge of tier A moves up by the sidecar (86.3 GiB without; the sidecar and its cache are about 1.4 GB)
    edge = F.plan_tier(int(87.0 * GIB), 128 * GIB, chunk=1024, ctx=32768)
    assert edge["mode"] == "A" and F.plan_tier(int(87.0 * GIB), 128 * GIB, chunk=1024, ctx=32768, vision_vram=F.mtp_bytes(32768, 4) + 2 * GIB)["mode"] == "B"


def test_advise_says_what_mtp_is_and_counts_its_download():
    a = F.advise(96, 128, mtp=True)
    assert F.MTP_NOTE not in a["warnings"] and a["download_gb"] == round(F.disk_gb() + 0.99, 2)      # the default, part of the plan: no warning
    assert F.MTP_NOTE_TIERED not in F.advise(24, 64, mtp=True)["warnings"]                           # also in tier C
    assert "several tokens per step" in F.MTP_NOTE and "several tokens per step" in F.MTP_NOTE_TIERED      # neutral wording, what it is
    import re
    for note in (F.MTP_NOTE, F.MTP_NOTE_TIERED):
        assert not re.search(r"\d+(\.\d+)?\s*(%|percent|times|x\b|tok/s|GB)", note) and "break" not in note      # no measurement is written into the UI text while the numbers move
    assert not any("MTP" in w for w in F.advise(96, 128)["warnings"])


def test_advise_defaults_to_pictures_on():
    a = F.advise(24, 64)
    assert a["plan"]["vision"]["on"] is True and a["plan"]["vision"]["device"] == "gpu"
    assert F.advise(24, 64, vision=False)["plan"]["vision"]["on"] is False



# ---- the MTP rule (owner, 2026-12-01): ON by default in EVERY tier (A, B and C); `--mtp off` turns it off; the planner counts the sidecar's memory in every tier

KW = {"ctx": 131072, "vision": True}


@pytest.mark.parametrize("vram, ram, tier", [(96, 128, "A"), (24, 128, "B"), (24, 16, "C")])
def test_mtp_is_the_default_in_every_tier_and_off_wins(vram, ram, tier):
    got = F.plan(vram, ram, mtp=True, **KW)
    assert got["tier"] == tier and got["ok"]
    assert got["mtp"]["on"] is True and got["mtp"]["vram_mib"] > 1000                           # the sidecar's memory is in the plan of every tier
    assert F.plan(vram, ram, **KW)["tier"] == tier                                                 # and the tier does not move with it on these machines
    assert F.mtp_wanted(None, default_on=ling32_family.DEFAULT_MTP) is True                        # nothing said: on, whatever the tier
    assert F.mtp_wanted("on", default_on=ling32_family.DEFAULT_MTP) is True
    assert F.mtp_wanted("off", default_on=ling32_family.DEFAULT_MTP) is False                      # --mtp off turns it off in every tier
    assert F.mtp_wanted(None, default_on=False) is False                                           # the one switch is the family constant
    assert F.mtp_wanted("on", default_on=False) is True


def test_the_family_default_is_on():
    assert ling32_family.DEFAULT_MTP is True


# ---- `--mtp auto` (the default; L32-CUDA's --mtp-auto): the engine decides at start; the plan counts the sidecar where it surely loads

def test_the_mtp_word_is_auto_unless_said_or_a_small_card():
<<<<<<< Updated upstream
<<<<<<< Updated upstream
    assert ling32_family.MTP_MODES == ("auto", "on", "off") and ling32_family.DEFAULT_MTP_MODE == "auto" and ling32_family.MTP_AUTO_MIN_LINK_GBPS == 32.0 and ling32_family.MTP_AUTO_MIN_LINK_WITH_POOL_GBPS == 16.0 and ling32_family.MTP_AUTO_MIN_CARD_EXPERTS == 4500
=======
    assert ling32_family.MTP_MODES == ("auto", "on", "off") and ling32_family.DEFAULT_MTP_MODE == "auto" and ling32_family.MTP_AUTO_MIN_LINK_GBPS == 32.0
>>>>>>> Stashed changes
=======
    assert ling32_family.MTP_MODES == ("auto", "on", "off") and ling32_family.DEFAULT_MTP_MODE == "auto" and ling32_family.MTP_AUTO_MIN_LINK_GBPS == 32.0
>>>>>>> Stashed changes
    kw = dict(default_on=ling32_family.DEFAULT_MTP)
    assert F.mtp_mode(None, vram_gib=24, **kw) == "auto" and F.mtp_mode("auto", vram_gib=24, **kw) == "auto" and F.mtp_mode(None, unified=True, **kw) == "auto"
    assert F.mtp_mode("on", vram_gib=24, **kw) == "on" and F.mtp_mode("off", vram_gib=24, **kw) == "off"
    assert F.mtp_mode(None, vram_gib=12, **kw) == "off" and F.mtp_mode("auto", vram_gib=8, **kw) == "off"      # a card of 12 GB or less starts without it by default (auto stays "nothing said" there)
    assert F.mtp_mode("on", vram_gib=8, **kw) == "on"                                                          # --mtp on still forces it


def test_the_plan_with_auto_counts_the_sidecar_only_where_the_engine_surely_loads_it():
    a = F.plan(96, 128, mtp="auto", **KW)                                          # tier A: loaded
    assert a["tier"] == "A" and a["mtp"]["on"] is True and a["mtp"]["mode"] == "auto"
    assert F.plan(96, 128, mtp=True, **KW)["vram_fixed"] == a["vram_fixed"]
    b = F.plan(24, 128, mtp="auto", **KW)                                          # tier B: the engine measures the link; the plan leaves the sidecar out and says so
    assert b["tier"] == "B" and b["mtp"]["on"] is False and b["mtp"]["mode"] == "auto" and any("MTP: auto" in n for n in b["notes"])
    assert b["dyn_slots"] == F.plan(24, 128, mtp=False, **KW)["dyn_slots"] > F.plan(24, 128, mtp=True, **KW)["dyn_slots"]      # a pool without the sidecar's bytes
    c = F.plan(24, 16, mtp="auto", **KW)                                           # tier C: never loaded, no note about the link
    assert c["tier"] == "C" and c["mtp"]["on"] is False and not any("MTP: auto" in n for n in c["notes"])
    u = F.plan(None, 121, unified=True, mtp="auto", **KW)                          # one memory pool: loaded
    assert u["mtp"]["on"] is True
    assert F.plan(24, 128, mtp=True, **KW)["mtp"]["mode"] == "on" and F.plan(24, 128, **KW)["mtp"]["mode"] == "off"
    adv = F.advise(24, 128, mtp="auto", **KW)
    assert adv["tier"] == "B" and adv["download_gb"] == round(F.disk_gb() + 0.99, 2)           # the file is in the download set whenever the mode is not off


def test_the_status_line_is_built_from_measured_keys():
    assert F.mtp_status_line("mtp", 46.0) == "MTP: on (auto: link 46 GB/s)"
<<<<<<< Updated upstream
<<<<<<< Updated upstream
    assert F.mtp_status_line("off", 24.4) == "MTP: off (auto: it does not pay on this card, link 24 GB/s)"
=======
    assert F.mtp_status_line("off", 24.4) == "MTP: off (auto: 24 GB/s link: no gain)"
>>>>>>> Stashed changes
=======
    assert F.mtp_status_line("off", 24.4) == "MTP: off (auto: 24 GB/s link: no gain)"
>>>>>>> Stashed changes
    assert F.mtp_status_line("off", 0.0) == "MTP: off (auto)" and F.mtp_status_line("mtp", None) == "MTP: on (auto)"
    assert F.mtp_status_line("mtp", 24.4, "on") == "MTP: on (forced)" and F.mtp_status_line("off", None, "on") == "MTP: off"


def test_mtp_costs_a_machine_at_the_edge_its_tier_and_the_plan_says_so():
    """A 90 GB card with 128 GB RAM is tier A without the sidecar; with it (1.7 GB more on the card) the plan is tier B: the plan still counts it, and the person sees the tier it gets."""
    assert F.plan(90, 128, **KW)["tier"] == "A" and F.plan(90, 128, mtp=True, **KW)["tier"] == "B"
    assert F.advise(90, 128, mtp=True, **KW)["tier"] == "B"


# ---- the small-card rule (owner, 2026-12-01): "switch off MTP automatically at 12 GB and below cards": a discrete card of 12 GB or less starts without it by default

@pytest.mark.parametrize("vram, want", [(6, False), (8, False), (11.9, False), (12, False), (12.5, True), (16, True), (24, True), (32, True), (96, True), (None, True)])
def test_mtp_default_by_card_size(vram, want):
    assert F.mtp_wanted(None, default_on=True, vram_gib=vram) is want
    assert F.mtp_wanted("on", default_on=True, vram_gib=vram) is True                    # --mtp on still forces it
    assert F.mtp_wanted("off", default_on=True, vram_gib=vram) is False                  # --mtp off always wins
    assert F.mtp_wanted(None, default_on=False, vram_gib=vram) is False                  # the family constant stays the one switch


@pytest.mark.parametrize("vram", [4, 8, 12, 16, 96, None])
def test_a_shared_memory_pool_is_not_a_12_gb_card(vram):
    """A Strix, a Spark or a Mac (one memory pool) keeps MTP on whatever number its card memory shows."""
    assert F.mtp_wanted(None, default_on=True, vram_gib=vram, unified=True) is True
    assert F.mtp_small_card(vram, unified=True) is False


def test_the_planner_gives_a_small_card_the_room_back_when_mtp_is_off():
    off = F.plan(8, 64, mtp=F.mtp_wanted(None, default_on=True, vram_gib=8), **KW)
    forced = F.plan(8, 64, mtp=F.mtp_wanted("on", default_on=True, vram_gib=8), **KW)
    assert off["mtp"]["on"] is False and forced["mtp"]["on"] is True
    assert off["vram_ranks"] >= forced["vram_ranks"] and off["vram_fixed"] < forced["vram_fixed"]      # no sidecar counted: the pool is bigger
    assert F.advise(8, 64, mtp=False)["download_gb"] < F.advise(8, 64, mtp=True)["download_gb"]         # and it is not part of the download
    assert F.plan(16, 64, mtp=F.mtp_wanted(None, default_on=True, vram_gib=16), **KW)["mtp"]["on"] is True


def test_the_small_card_note_says_why_and_has_no_figure_but_the_limit():
    import re
    assert "12 GB or less" in F.MTP_SMALL_CARD_NOTE and "--mtp on" in F.MTP_SMALL_CARD_NOTE
    assert not re.search(r"\d+(\.\d+)?\s*(%|percent|times|tok/s)", F.MTP_SMALL_CARD_NOTE)

