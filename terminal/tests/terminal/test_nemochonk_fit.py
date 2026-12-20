"""NemoChonk-Nano-95B-A7B memory plan (strata_control/nemochonk_fit.py): where the experts go on 8 / 12 / 16 / 24 / 32 GB cards, two cards, a 96 GB card, a unified-memory PC and no card at all, for
Ultra and Compact; PR #10138's `plan_nemochonk` kept as it was; the engine flags only the engine parses."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N


def card(i, gb, cc="8.6"):
    return {"index": i, "name": f"card{i}", "compute_cap": cc, "vram_gb": gb}


class Numbers(unittest.TestCase):
    def test_experts_are_the_pack_less_trunk_and_section2(self):
        self.assertAlmostEqual(N.experts_gib("Ultra"), 47.217 - 4.95 - 0.10, places=1)
        self.assertAlmostEqual(N.experts_gib("Compact"), 35.53 - 4.95 - 0.10, places=1)

    def test_kv_per_token(self):
        self.assertAlmostEqual(N.kv_gib(1024 * 1024, "bf16", dmtp5=False), 8 * 1280 * 1048576 / 2 ** 30, places=3)       # 10 GiB for a million tokens in bf16 (ncx_main.cu)
        self.assertLess(N.kv_gib(131072, "q8_0"), N.kv_gib(131072, "bf16"))
        self.assertLess(N.kv_gib(131072, "q4_0"), N.kv_gib(131072, "q8_0"))
        self.assertGreater(N.kv_gib(4096, "bf16", True), N.kv_gib(4096, "bf16", False))      # DMTP5 adds one DSA layer

    def test_fixed_part_follows_the_engines_plan_code(self):
        self.assertAlmostEqual(N.fixed_gib(1, False, 8.0), 0.78 + 4.95 + 0.10 + 0.03 + 0.30, places=3)        # 8 GB card: 6.16 GiB fixed + 1.25 GiB 128K KV = 7.41 GiB total
        self.assertAlmostEqual(N.fixed_gib(1, False, 12.0), 0.78 + 4.95 + 0.10 + 0.03 + 0.55, places=3)       # 12 GB card
        self.assertAlmostEqual(N.fixed_gib(1, False, 24.0), 0.78 + 4.95 + 0.10 + 0.03 + 0.85, places=3)       # >=16 GB card
        self.assertAlmostEqual(N.fixed_gib(1, True) - N.fixed_gib(1, False), N.DMTP5_VRAM_GIB + N.GDP_HIST_GIB, places=3)   # DMTP-5 weights/caches + 8-slot verify history


class Profiles(unittest.TestCase):
    def test_8gb_card_runs_from_ram_and_ssd(self):
        # Upgraded ncx footprint: 6.16 GiB fixed + 1.25 GiB 128K KV = 7.41 GiB -> 128K fits cleanly on 8 GB with elastic 16K init leaving ~1.3 GiB hot slots; 256K does not fit
        p128 = N.plan("Ultra", [8], 32, ctx=131072)
        self.assertTrue(p128["fits"])
        self.assertTrue(p128["elastic"])
        self.assertGreater(p128["experts_vram_gib"], 1.0)            # elastic 16K init leaves ~1.31 GiB (~721-1,554 hot slots)
        self.assertFalse(N.plan("Ultra", [8], 32, ctx=262144)["fits"])
        self.assertEqual(N.supported_context("Compact", [8], 32)[-1], 131072)
        p32 = N.plan("Ultra", [8], 32, ctx=131072)
        self.assertEqual(p32["tier"], "nvme")
        self.assertEqual(p32["tier_mode"], "C")
        self.assertGreater(p32["ssd_gib"], 10)                    # 32 GB of RAM: the free RAM less 2 GiB holds most of the rest (the Computer use rule)
        self.assertLess(p32["vram_use_gib"], 8.0)
        self.assertFalse(p32["dmtp5"])                              # a card under 12 GiB starts without the drafter
        self.assertIn("SSD", p32["words"])
        p64 = N.plan("Ultra", [8], 64, ctx=131072)
        self.assertLess(p64["ssd_gib"], p32["ssd_gib"])             # more RAM, less SSD
        pc = N.plan("Compact", [8], 64, ctx=131072)
        self.assertLessEqual(pc["ssd_gib"], p64["ssd_gib"])         # the smaller build reads no more
        self.assertEqual(p64["ssd_gib"], 0.0)                         # 64 GB of RAM pin all of Ultra's experts that the card cannot hold

    def test_12_and_16_gb_cards(self):
        c12 = N.plan("Compact", [12], 64)
        self.assertLess(c12["ssd_gib"], 1.0)                              # a 12 GB card and 64 GB of RAM hold Compact but for a sliver
        self.assertFalse(c12["dmtp5"])                                  # drafting is opt-in (F.DEFAULT_DMTP5 is False)
        self.assertEqual(N.plan("Ultra", [16], 64)["tier"], "hybrid")             # 64 GB of RAM: the whole rest is pinned, nothing is read from the SSD
        self.assertEqual(N.plan("Ultra", [16], 24)["tier"], "nvme")
        self.assertEqual(N.plan("Compact", [16], 64)["tier"], "hybrid")

    def test_24_and_32_gb_cards_hold_the_hot_experts(self):
        self.assertEqual(N.plan("Compact", [24], 64)["tier"], "hybrid")
        self.assertEqual(N.plan("Compact", [24], 64)["ssd_gib"], 0.0)
        ultra = N.plan("Ultra", [24], 64)                      # the picture encoder on the card takes 1.62 GiB of the experts' room: a sliver is read from the SSD
        self.assertLess(ultra["ssd_gib"], 3.0)
        self.assertGreater(ultra["resident_pct"], 30)
        for build in ("Ultra", "Compact"):
            p = N.plan(build, [24], 64)
            self.assertGreater(p["resident_pct"], 30)
        self.assertGreater(N.plan("Ultra", [32], 64)["resident_pct"], N.plan("Ultra", [24], 64)["resident_pct"])

    def test_two_cards_are_used_together_and_never_more_than_two(self):
        one = N.plan("Ultra", [24], 64)
        two = N.plan("Ultra", [24, 24], 64)
        self.assertGreater(two["resident_pct"], one["resident_pct"])
        self.assertEqual(len(two["cards"]), 2)
        three = N.plan("Ultra", [24, 24, 24], 64)
        self.assertEqual(len(three["cards"]), 2)
        self.assertTrue(any("two cards" in w for w in three["warnings"]))
        self.assertEqual(N.plan("Compact", [24, 24], 64)["tier"], "vram")       # 35.53 GiB spread over two 24 GB cards

    def test_96gb_card_holds_everything(self):
        for build in ("Ultra", "Compact"):
            p = N.plan(build, [96], 128)
            self.assertEqual((p["tier"], p["tier_mode"], p["ssd_gib"], p["resident_pct"]), ("vram", "A", 0.0, 100.0))
            self.assertIn("fits in video memory", p["words"])

    def test_unified_memory_is_one_pool(self):
        p = N.plan("Ultra", [], 128, unified=True)
        self.assertEqual(p["tier"], "vram")
        self.assertIn("shared memory", p["words"])
        small = N.plan("Ultra", [], 48, unified=True)               # a 48 GB machine: the pool is the RAM less the system's share
        self.assertEqual(small["tier"], "nvme")
        mac = N.plan("Ultra", [], 48, unified=True, mac=True)        # a Mac: the free memory less the reserve (no share of ours)
        self.assertGreater(mac["ssd_gib"], 0.0)
        self.assertEqual(N.plan("Compact", [], 64, unified=True, mac=True)["tier"], "vram")

    def test_no_card_runs_on_the_processor(self):
        p = N.plan("Ultra", [], 64)
        self.assertEqual(p["tier"], "hybrid")
        self.assertEqual(p["vram_use_gib"], 0.0)
        self.assertIn("processor", p["words"])
        self.assertTrue(any("No graphics card" in w for w in p["warnings"]))
        tiny = N.plan("Ultra", [], 12)
        self.assertFalse(tiny["fits"])
        self.assertIn("does not fit", tiny["words"])
        self.assertGreater(tiny["need_more_gib"], 0)

    def test_a_card_too_small_for_the_fixed_part_does_not_fit(self):
        p = N.plan("Ultra", [4], 64)
        self.assertFalse(p["fits"])
        self.assertIn("needs", p["words"])

    def test_a_chosen_tier_is_kept_and_honest(self):
        p = N.plan("Ultra", [16], 24, tier="A")
        self.assertEqual(p["tier"], "vram")
        self.assertTrue(any("--tier vram" in w for w in p["warnings"]))        # 16 GB cannot hold Ultra: the plan says so
        self.assertEqual(N.plan("Ultra", [96], 128, tier="hybrid")["tier"], "hybrid")
        self.assertEqual(N.tier_flag("C"), "nvme")
        self.assertEqual(N.tier_flag("nonsense"), "auto")

    def test_elastic_kv_and_long_context_across_backends(self):
        p = N.plan("Ultra", [24], 64, ctx=1_048_576, backend="cuda")
        self.assertTrue(p["elastic"])                                 # CUDA discrete uses elastic KV + VMM shrinkable pool above 16K
        self.assertEqual(p["ctx"], 1_048_576)
        self.assertTrue(p["fits"])                                    # 1M BF16 KV (10 GiB) + fixed fits on a 24 GB+ card
        # 12 GB & 16 GB CUDA cards (3060 / 5070 / 5080) freely pick 128K, 256K, 512K (1M stays rejected)
        for vram in (12, 16):
            for c in (131_072, 262_144, 524_288):
                pc = N.plan("Compact", [vram], 64, ctx=c, backend="cuda")
                self.assertTrue(pc["fits"], (vram, c))
                self.assertTrue(pc["elastic"], (vram, c))
            self.assertFalse(N.plan("Compact", [vram], 64, ctx=1_048_576, backend="cuda")["fits"], vram)
        # HIP and SYCL use static KV (elastic=False) and safely plan 128K-1M by card VRAM
        p_hip = N.plan("Ultra", [32], 64, ctx=1_048_576, backend="hip")
        self.assertFalse(p_hip["elastic"])
        self.assertTrue(p_hip["fits"])
        p_sycl = N.plan("Ultra", [31], 64, ctx=1_048_576, backend="sycl")
        self.assertFalse(p_sycl["elastic"])
        self.assertTrue(p_sycl["fits"])
        small = N.plan("Ultra", [24], 64, ctx=4096)
        self.assertFalse(small["elastic"])

    def test_only_the_engines_slot_count(self):
        self.assertEqual(N.plan("Ultra", [24], 64, slots=8)["slots"], 1)

    def test_recommend_and_contexts(self):
        self.assertEqual(N.RECOMMEND_SSD_GIB, 0.5)
        self.assertEqual(N.RECOMMEND_RAM_MARGIN_GIB, 6.0)
        self.assertEqual(N.recommend([96], 128), "Ultra")
        self.assertEqual(N.recommend([96], 32, ram_available_gib=24.0), "Ultra")      # 100 % VRAM: host RAM unused
        self.assertEqual(N.recommend([24], 64), "Ultra")                              # spills to RAM only with plenty of headroom
        self.assertEqual(N.recommend([24], 64, ram_available_gib=48.0), "Ultra")
        self.assertEqual(N.recommend([24], 64, ram_available_gib=30.0), "Compact")    # live RAM tight -> Compact
        self.assertEqual(N.recommend([24], 32), "Compact")                            # 32 GB RAM -> would spill to SSD on Ultra
        self.assertEqual(N.recommend([12], 48), "Compact")                            # 48 GB RAM leaves < 6 GiB headroom on Ultra
        self.assertEqual(N.recommend([16], 48, ram_available_gib=36.0), "Compact")    # live desktop RAM on 48 GB -> Compact
        self.assertEqual(N.recommend([24], 48, ram_available_gib=32.0), "Compact")    # live RAM margin < 6 GiB -> Compact
        self.assertEqual(N.recommend([8], 32), "Compact")                             # Ultra does not fit / spills to SSD
        self.assertEqual(N.supported_context("Ultra", [24], 64)[-1], 1_048_576)
        self.assertEqual(N.supported_context("Ultra", [4], 64), [F.CONTEXTS[0]])

    def test_download_size(self):
        self.assertAlmostEqual(N.download_gib("Ultra"), (50_699_124_736 + 1_742_110_720 + 1_075_544_064) / 2 ** 30, places=3)
        self.assertAlmostEqual(N.download_gib("Compact", vision=False, dmtp5=False), 38_153_666_560 / 2 ** 30, places=3)
        self.assertLess(N.download_gib("Ultra", have=[F.VISION_FILE]), N.download_gib("Ultra"))


class EngineAnswer(unittest.TestCase):
    def test_no_plan_command_means_no_call(self):
        self.assertIsNone(N.ENGINE_FLAGS["gpu_plan"])
        self.assertIsNone(N.engine_plan(__file__, __file__, 24, 64))

    def test_the_engines_word_replaces_the_table(self):
        p = N.plan("Ultra", [24], 64)
        merged = N.merge_engine_plan(p, {"ok": True, "tier": "vram", "experts_vram_gib": p["experts_gib"], "experts_ram_gib": 0.0})
        self.assertEqual((merged["tier"], merged["tier_mode"], merged["source"], merged["ssd_gib"]), ("vram", "A", "engine", 0.0))
        self.assertEqual(N.merge_engine_plan(p, None), p)


class PrApi(unittest.TestCase):
    """PR #10138's plan_nemochonk and its tests' expectations."""

    def test_asymmetric_pair_puts_the_stronger_card_first(self):
        gpus = [card(0, 16, "8.9"), card(1, 16, "12.0")]
        plan = N.plan_nemochonk(gpus, ram_gb=95.0, ctx=8192, mtp=True)
        self.assertEqual(plan["mode"], "peer_direct")
        a = plan["args"]
        self.assertEqual(a[a.index("--gpu-ids") + 1], "1")
        self.assertEqual(a[a.index("--peer-device") + 1], "0")
        self.assertEqual(a[a.index("--peer-direct") + 1], "1")
        self.assertEqual(a[a.index("--mtp") + 1], "1")
        self.assertEqual(a[a.index("--mtp-depth") + 1], "2")

    def test_symmetric_pair_is_a_pipeline_and_one_card_is_single(self):
        sym = [card(0, 24), card(1, 24)]
        self.assertEqual(N.plan_nemochonk(sym, ram_gb=128.0)["mode"], "split_pipeline")
        one = N.plan_nemochonk([sym[0]], ram_gb=64.0, gguf=True)
        self.assertEqual(one["mode"], "single_gpu")
        self.assertAlmostEqual(one["ram_needed_gb"], 51.9, delta=1.2)
        self.assertAlmostEqual(N.plan_nemochonk([sym[0]], ram_gb=64.0, mtp=True)["ram_needed_gb"], 53.5, delta=1.2)

    def test_a_pack_build_sizes_its_own_host_ram(self):
        ultra = N.plan_nemochonk([card(0, 24)], ram_gb=64.0, build="Ultra")
        compact = N.plan_nemochonk([card(0, 24)], ram_gb=64.0, build="Compact")
        self.assertAlmostEqual(ultra["ram_needed_gb"], N.experts_gib("Ultra"), delta=0.2)
        self.assertLess(compact["ram_needed_gb"], ultra["ram_needed_gb"])
        self.assertFalse(ultra["mtp"])                                  # no DMTP5 file given: no drafter flag

    def test_only_flags_the_engine_parses_are_written(self):
        parsed = {"--ctx", "--chunk", "--kv", "--promote", "--elastic", "--kv-init", "--lookup", "--mtp", "--mtp-depth", "--mtp-dir", "--mtp-gguf", "--mmproj", "--expert-profile",
                  "--vram-reserve-gb", "--vram-experts-gb", "--cpu-threads", "--gpus", "--gpu-ids", "--peer-device", "--peer-direct"}
        self.assertEqual({v for v in N.ENGINE_FLAGS.values() if v}, parsed)
        for flag in ("--tier", "--max-running", "--kv-host", "--ep", "--dmtp5", "--tokenizer", "--script-filter", "--max-context"):
            self.assertNotIn(flag, N.ENGINE_FLAGS.values())
        # the PR engine's start (a community GGUF): its own flags only
        gg = N.plan_nemochonk([card(0, 16)], 64.0, mtp=True, mtp_gguf="/m/mtp.gguf", mmproj="/m/mmproj.gguf", kv="q8_0", elastic=True, cpu_threads=8, vram_reserve_gb=2.0)
        self.assertLessEqual({a for a in gg["args"] if str(a).startswith("--")}, parsed)
        self.assertEqual(gg["args"][gg["args"].index("--vram-reserve-gb") + 1], "2")
        # one of our packs: ncx's flags only
        out = N.launch_plan("Ultra", [{**card(0, 16, "12.0"), "name": "NVIDIA GeForce RTX 5090"}], 64.0, tier="C", dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata", cpu_threads=8, vram_budget_gib=14)
        flags = {a for a in out["args"] if str(a).startswith("--")}
        self.assertLessEqual(flags, set(N.PACK_ENGINE_FLAGS.values()))
        self.assertEqual(flags, {"--ctx", "--vision", "--vision-mode", "--dmtp5", "--vram-gib", "--cpu-experts"})
        self.assertEqual(out["args"][out["args"].index("--vram-gib") + 1], "14")


RTX5090 = {"index": 0, "name": "NVIDIA GeForce RTX 5090", "arch": "120", "vram_gb": 31.4}
PRO6000 = {"index": 0, "name": "NVIDIA RTX PRO 6000 Blackwell Workstation Edition", "arch": "120", "vram_gb": 95.0}
RTX5080 = {"index": 0, "name": "NVIDIA GeForce RTX 5080", "arch": "120", "vram_gb": 15.5}
RTX3090 = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "arch": "86", "vram_gb": 23.6}
RTX4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "arch": "89", "vram_gb": 23.5}
R9700 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}
RX9070_16 = {"index": 0, "name": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "vram_gb": 15.9}
RX7900 = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 23.9}
B70 = {"index": 0, "name": "Intel Arc Pro B70", "arch": "", "vram_gb": 31.0}


class DraftingDefault(unittest.TestCase):
    """0.2.35.1 (owner, 12-19; rule from live-qa-lin's runs on the live engines): DMTP-5 drafting is ON by default only where the engine's arch table drafts with the DMTP-5 chain (ncx_arch.hpp
    spec_mtp: BW_BIG = RTX 5090 / RTX PRO 6000 Blackwell, RDNA4 = R9700 / RX 9070) on a discrete card that keeps 40 % of the experts in video memory; OFF elsewhere (Ampere, Ada, BW_SMALL, RDNA3,
    Strix Halo, DGX Spark, Intel Arc); an explicit `--mtp on` on a card that does not draft is said and not loaded; `off` always wins; the Mac is unchanged."""

    def test_the_engine_class_of_a_card(self):
        self.assertEqual(F.draft_arch(RTX5090, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch(PRO6000, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch({"name": "NVIDIA GeForce RTX 5090"}, "cuda"), "bw_big")            # serve reads only the name (nvidia-smi)
        self.assertEqual(F.draft_arch({**RTX5080, "sm_count": 84}, "cuda"), None)
        self.assertEqual(F.draft_arch({"name": "x", "arch": "120", "sm_count": 170}, "cuda"), "bw_big")     # the SM count decides when it is known (ncx_arch.hpp: >= 160)
        self.assertEqual(F.draft_arch({"name": "NVIDIA GeForce RTX 5090 Laptop GPU", "arch": "120"}, "cuda"), None)   # a GB203: BW_SMALL
        for c in (RTX5080, RTX3090, RTX4090, {"name": "NVIDIA GB10", "arch": "121"}, {"name": "NVIDIA B200", "arch": "100"}, {"name": "NVIDIA RTX 6000 Ada Generation", "arch": "89"}):
            self.assertIsNone(F.draft_arch(c, "cuda"), c["name"])
        self.assertEqual(F.draft_arch(R9700, "hip"), "rdna4")
        self.assertEqual(F.draft_arch(RX9070_16, "hip"), "rdna4")
        self.assertEqual(F.draft_arch({"name": "AMD Radeon AI PRO R9700"}, "hip"), "rdna4")
        for c in (RX7900, {"name": "AMD Radeon 8060S", "arch": "gfx1151"}, {"name": "AMD Radeon RX 6700 XT", "arch": "gfx1031"}, {"name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}):
            self.assertIsNone(F.draft_arch(c, "hip"), c["name"])
        self.assertIsNone(F.draft_arch(B70, "sycl"))
        self.assertIsNone(F.draft_arch(None, "cuda"))

    def test_the_family_default(self):
        self.assertFalse(F.DEFAULT_DMTP5)                                   # the unknown-card answer and the app's mirror stay off
        self.assertTrue(F.default_dmtp5("cuda", RTX5090))
        self.assertFalse(F.default_dmtp5("hip", R9700))                     # RDNA4 drafts when asked, not by default in 0.2.35.1 (no gain as shipped)
        self.assertFalse(F.default_dmtp5("rocm", R9700))
        self.assertEqual(F.DRAFT_DEFAULT_ARCHES, ("bw_big",))
        self.assertFalse(F.default_dmtp5("cuda", RTX5090, resident=0.39))   # the engine drafts from 40 % of the experts in VRAM
        self.assertTrue(F.default_dmtp5("cuda", RTX5090, resident=0.40))
        for backend, c in (("cuda", RTX3090), ("cuda", RTX4090), ("cuda", RTX5080), ("hip", RX7900), ("sycl", B70), ("sycl", RTX5090), ("cuda", None)):
            self.assertFalse(F.default_dmtp5(backend, c), (backend, c and c["name"]))
        self.assertFalse(F.default_dmtp5("hip", None, unified=True))        # Strix Halo: RDNA3.5, spec_mtp false (+4 % measured): off
        self.assertFalse(F.default_dmtp5("cuda", None, unified=True))       # DGX Spark (GB10): off until measured
        self.assertTrue(F.default_dmtp5("metal"))                           # the Mac: unchanged

    def test_the_plan_default_per_card(self):
        for c, build, want in ((RTX5090, "Compact", True), (RTX5090, "Ultra", False), (PRO6000, "Ultra", True), (R9700, "Compact", False), (R9700, "Ultra", False),
                               (RX9070_16, "Compact", False), (RTX5080, "Compact", False), (RTX3090, "Compact", False), (RTX4090, "Compact", False), (RX7900, "Compact", False)):
            p = N.plan(build, [c["vram_gb"]], 128, card=c, backend="hip" if "gfx" in c["arch"] else "cuda")
            self.assertEqual(p["dmtp5"], want, (c["name"], build))
            if want:
                self.assertGreaterEqual(p["resident_pct"] * N.ENGINE_RESIDENT_FACTOR, 40.0, (c["name"], build))
        # the live engine on the 5090: Ultra with the drafter kept 39 % of the experts in VRAM and did not draft (speculative decode off): no default there
        self.assertLess(N.plan("Ultra", [31.4], 128, card=RTX5090, dmtp5="on")["resident_pct"] * N.ENGINE_RESIDENT_FACTOR, 40.0)
        self.assertFalse(N.plan("Ultra", [96], 128)["dmtp5"])                 # no card dict: not known, off
        self.assertFalse(N.plan("Ultra", [], 128, unified=True, backend="cuda")["dmtp5"])     # DGX Spark
        self.assertFalse(N.plan("Ultra", [], 128, unified=True, backend="hip")["dmtp5"])      # Strix Halo
        self.assertFalse(N.plan("Ultra", [31.0], 128, card=B70, backend="sycl")["dmtp5"])

    def test_a_16gb_rdna4_card_needs_40_percent_resident(self):
        p = N.plan("Compact", [15.9], 128, card=RX9070_16, backend="hip")
        self.assertFalse(p["dmtp5"])
        self.assertLess(N.plan("Compact", [15.9], 128, card=RX9070_16, backend="hip", dmtp5="on")["resident_pct"], 40.0)

    def test_on_where_it_drafts_off_always_wins(self):
        self.assertTrue(N.plan("Compact", [15.9], 128, card=RX9070_16, backend="hip", dmtp5="on")["dmtp5"])     # asked for on a drafting card: on
        self.assertTrue(N.plan("Ultra", [96], 128, dmtp5="on")["dmtp5"])                                      # no card known: the person's word
        for c in (RTX5090, PRO6000, R9700):
            self.assertFalse(N.plan("Compact", [c["vram_gb"]], 128, card=c, backend="hip" if "gfx" in c["arch"] else "cuda", dmtp5="off")["dmtp5"])
        self.assertFalse(N.dmtp5_wanted("off", 96.0, card=RTX5090))
        self.assertTrue(N.dmtp5_wanted("on", 23.6, card=RTX5090))

    def test_on_is_refused_where_the_card_does_not_draft(self):
        for c, backend in ((RTX3090, "cuda"), (RTX4090, "cuda"), (RTX5080, "cuda"), (RX7900, "hip"), (B70, "sycl")):
            p = N.plan("Compact", [c["vram_gb"]], 128, card=c, backend=backend, dmtp5="on")
            self.assertFalse(p["dmtp5"], c["name"])
            self.assertTrue(p["dmtp5_refused"], c["name"])
            self.assertTrue(any("does not draft" in w or "no DMTP-5 drafter" in w for w in p["warnings"]), p["warnings"])
            out = N.launch_plan("Compact", [c], 128.0, backend=backend, dmtp5="on", dmtp5_path="/m/D.strata")
            self.assertNotIn("--dmtp5", out["args"])
            self.assertFalse(out["dmtp5_planned"])                          # setup downloads nothing
        self.assertFalse(N.plan("Compact", [23.6], 128, card=RTX3090, dmtp5="off")["dmtp5_refused"])
        gb10 = {"name": "NVIDIA GB10", "arch": "121", "uma": True}
        strix = {"name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}
        for c, backend in ((gb10, "cuda"), (strix, "hip")):              # a unified pool: no DMTP-5 chain either (spec_mtp false), the card is passed beside the empty card list
            out = N.launch_plan("Compact", [], 128.0, backend=backend, unified=True, dmtp5="on", dmtp5_path="/m/D.strata", card=c)
            self.assertFalse(out["dmtp5_planned"], c["name"])
            self.assertTrue(out["dmtp5_refused"], c["name"])
            self.assertFalse(N.launch_plan("Compact", [], 128.0, backend=backend, unified=True, card=c)["dmtp5_planned"])

    def test_a_drafting_card_gets_the_shard_the_flag_and_a_lower_budget(self):
        out = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(a[a.index("--dmtp5") + 1], "/m/D.strata")
        self.assertTrue(out["dmtp5"] and out["dmtp5_planned"])
        self.assertEqual(out["vision_device"], "gpu")
        self.assertAlmostEqual(out["vram_hold_gib"], 1.25 + 1.9, places=2)          # DMTP-5's room and the GPU picture reader's (the engine's mtp_gib_plan / vision_gib_plan)
        m = out["memory_args"]
        self.assertAlmostEqual(float(m[m.index("--vram-gib") + 1]), round(31.4 - 3.15, 2), places=2)
        plain = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision_path="/m/V.strata")
        m = plain["memory_args"]                                            # no drafter, pictures on the card, 40 % of the experts resident: the picture room is kept too (5090 plain OOM)
        self.assertAlmostEqual(float(m[m.index("--vram-gib") + 1]), round(31.4 - 1.9, 2), places=2)
        self.assertAlmostEqual(plain["vram_hold_gib"], 1.9, places=2)
        cpu = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision_path="/m/V.strata", vision_device_choice="cpu")
        self.assertNotIn("--vram-gib", cpu["memory_args"])                  # pictures on the processor: ALL the card, as 0.2.35
        p5080 = N.launch_plan("Compact", [RTX5080], 128.0, vision_path="/m/V.strata")
        self.assertEqual(p5080["vision_device"], "cpu")
        self.assertNotIn("--vram-gib", p5080["memory_args"])                # a 16 GB card reads pictures on the processor: nothing held back
        low = N.plan("Ultra", [23.6], 32, card=RTX3090, vision_device_choice="gpu")
        if low["resident_pct"] < 40.0:
            self.assertEqual(low["vram_hold_gib"], 0.0)                     # under 40 % resident: no picture room held
        nopic = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision=False)
        self.assertNotIn("--vram-gib", nopic["memory_args"])
        novis = N.launch_plan("Compact", [RTX5090], 128.0, vision=False, dmtp5_path="/m/D.strata")
        self.assertAlmostEqual(novis["vram_hold_gib"], 1.25, places=2)
        self.assertEqual(F.files_of("Compact", dmtp5=out["dmtp5_planned"]), [F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE])
        self.assertEqual(F.files_of("Compact", dmtp5=N.launch_plan("Compact", [RTX3090], 128.0)["dmtp5_planned"]), [F.MODEL_FILES["Compact"], F.VISION_FILE])

    def test_the_memory_plan_counts_the_drafter_only_when_on(self):
        off = N.plan("Compact", [31.4], 128, card=RTX5090, dmtp5="off")
        on = N.plan("Compact", [31.4], 128, card=RTX5090)
        self.assertTrue(on["dmtp5"])
        self.assertGreater(off["experts_vram_gib"], on["experts_vram_gib"] + 2.0)     # 1.25 held back (the picture room is held either way), plus DMTP-5's own 1.25 and its KV layer
        self.assertAlmostEqual(N.fixed_gib(1, True) - N.fixed_gib(1, False), N.DMTP5_VRAM_GIB + N.GDP_HIST_GIB, places=3)

    def test_vram_cap_with_a_hold(self):
        self.assertIsNone(F.vram_cap_gib(31.4, None, 0.0))
        self.assertEqual(F.vram_cap_gib(31.4, None, 3.15), 28.25)
        self.assertEqual(F.vram_cap_gib(31.4, 1024, 1.25), 29.15)
        self.assertEqual(F.vram_cap_gib(31.4, 2048), 29.4)

    def test_default_drafting_helper(self):
        self.assertTrue(N.default_drafting("Compact", [RTX5090], 128.0))
        self.assertFalse(N.default_drafting("Ultra", [R9700], 128.0, backend="hip"))
        self.assertTrue(N.plan("Compact", [31.9], 128, card=R9700, backend="hip", dmtp5="on")["dmtp5"])         # asked for on an R9700: on
        self.assertFalse(N.default_drafting("Compact", [RTX3090], 128.0))
        self.assertFalse(N.default_drafting("Compact", [RX9070_16], 128.0, backend="hip"))
        self.assertFalse(N.default_drafting("Compact", [], 128.0, backend="hip", unified=True))
        self.assertTrue(N.default_drafting("Compact", [], 64.0, backend="metal"))


class LaunchPlan(unittest.TestCase):
    def test_a_start_on_a_24gb_card(self):
        out = N.launch_plan("Ultra", [{**card(0, 24, "12.0"), "name": "NVIDIA GeForce RTX 5090"}], 64.0, dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--vision", "/m/V.strata", "--vision-mode", "gpu", "--dmtp5", "/m/D.strata"])
        self.assertEqual(out["mode"], "single_gpu")
        self.assertTrue(out["dmtp5"])
        self.assertEqual(out["engine"], "ncx")

    def test_q8_kv_and_a_96gb_card(self):
        out = N.launch_plan("Compact", [{**card(0, 96, "12.0"), "name": "NVIDIA RTX PRO 6000 Blackwell"}], 128.0, kv="q8_0", dmtp5="on", dmtp5_path="/m/D.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--dmtp5", "/m/D.strata"])
        self.assertNotIn("--kv", a)                                     # ncx has no KV flag: it plans the KV itself
        self.assertEqual(out["tier"], "vram")

    def test_unified_memory_and_no_card_have_no_gpu_flags_beyond_the_engines(self):
        out = N.launch_plan("Ultra", [], 128.0, unified=True)
        self.assertEqual(out["mode"], "single_gpu")
        self.assertEqual(out["tier"], "vram")
        self.assertNotIn("--elastic", out["args"])

    def test_peer_device_only_when_two_cuda_cards_fit_all_experts_in_vram(self):
        # #10329: 2x RTX 3060 (2x12 GB) cannot hold 100 % of Compact's experts -> no --peer-device, single-GPU pool+RAM on lead card
        two_3060 = [card(0, 12), card(1, 12)]
        out = N.launch_plan("Compact", two_3060, 64.0, backend="cuda")
        self.assertNotIn("--peer-device", out["args"])
        self.assertEqual(out["mode"], "single_gpu")
        self.assertEqual(len(out["cards"]), 1)
        self.assertTrue(any("peer mode" in w.lower() for w in out["warnings"]))
        # 2x24 GB Compact holds 100 % of experts -> tier == "vram" -> emits --peer-device
        two_24 = [card(0, 24), card(1, 24)]
        peer_ok = N.launch_plan("Compact", two_24, 64.0, backend="cuda")
        self.assertEqual(peer_ok["tier"], "vram")
        self.assertIn("--peer-device", peer_ok["args"])
        # 2x24 GB Ultra does NOT hold 100 % of Ultra's 42.2 GiB experts -> no --peer-device
        ultra_24 = N.launch_plan("Ultra", two_24, 64.0, backend="cuda")
        self.assertNotIn("--peer-device", ultra_24["args"])
        self.assertEqual(ultra_24["mode"], "single_gpu")
        # 2x24 GB HIP Compact: peer mode is CUDA-only -> no --peer-device
        hip_24 = N.launch_plan("Compact", two_24, 64.0, backend="hip")
        self.assertNotIn("--peer-device", hip_24["args"])
        self.assertEqual(hip_24["mode"], "single_gpu")


class VisionDevice(unittest.TestCase):
    """Owner rule 2026-12-18: below 24 GB of video memory the picture encoder (Vision.strata, 1.62 GiB) runs on the processor with its weights in RAM; 24 GB or more keeps them in video memory; a
    unified-memory PC counts as 24 GB or more; the person's word and STRATA_NEMOCHONK_VISION_DEVICE win."""

    def test_the_rule_by_card_size(self):
        for gb, device in ((8, "cpu"), (10, "cpu"), (12, "cpu"), (16, "cpu"), (20, "cpu"), (24, "gpu"), (23.6, "gpu"), (32, "gpu"), (96, "gpu")):
            self.assertEqual(N.vision_device(None, gb, False, env={}), device, gb)
            self.assertEqual(N.plan("Compact", [gb], 64, vision_device_choice=None)["vision_device"], device if gb != 23.6 else "gpu", gb)

    def test_unified_memory_and_no_card(self):
        self.assertEqual(N.vision_device(None, None, True, env={}), "gpu")
        p = N.plan("Ultra", [], 128, unified=True)
        self.assertEqual((p["vision_device"], p["vision_ram_gib"]), ("gpu", 0.0))
        self.assertEqual(N.plan("Ultra", [], 64)["vision_device"], "cpu")                  # no card: the processor
        mac = N.plan("Compact", [], 64, unified=True, mac=True)
        self.assertEqual(mac["vision_device"], "gpu")

    def test_the_ram_it_counts(self):
        cpu = N.plan("Ultra", [16], 64)
        self.assertEqual(cpu["vision_device"], "cpu")
        self.assertAlmostEqual(cpu["vision_ram_gib"], 1.62, places=2)
        self.assertIn("processor", cpu["vision_words"])
        self.assertIn("1.62 GiB of RAM", cpu["vision_words"])
        gpu = N.plan("Ultra", [32], 64)
        self.assertEqual((gpu["vision_device"], gpu["vision_ram_gib"]), ("gpu", 0.0))
        self.assertIn("on the card", gpu["vision_words"])
        # on the card the 1.62 GiB comes out of the experts' room, on the processor out of the RAM
        no_pic = N.plan("Ultra", [32], 64, vision=False)
        self.assertGreater(no_pic["experts_vram_gib"], gpu["experts_vram_gib"])
        self.assertAlmostEqual(no_pic["experts_vram_gib"] - gpu["experts_vram_gib"], 1.62 + gpu["vram_hold_gib"], delta=0.05)     # (+ the picture room a 40 %-resident plain start keeps, vision_hold)
        self.assertGreater(N.plan("Ultra", [16], 64)["ram_use_gib"], N.plan("Ultra", [16], 64, vision=False)["ram_use_gib"])       # the reader's weights take RAM the experts could have used
        self.assertIsNone(N.plan("Ultra", [16], 64, vision=False)["vision_device"])
        self.assertEqual(N.plan("Ultra", [16], 64, vision=False)["vision_words"], "pictures are off")

    def test_the_person_wins(self):
        self.assertEqual(N.vision_device("gpu", 8, False, env={}), "gpu")
        self.assertEqual(N.vision_device("cpu", 96, False, env={}), "cpu")
        self.assertEqual(N.vision_device(None, 8, False, env={F.VISION_DEVICE_ENV: "gpu"}), "gpu")
        self.assertEqual(N.vision_device("on", 8, False, env={F.VISION_DEVICE_ENV: "nonsense"}), "cpu")      #  is no device: the rule decides
        self.assertEqual(N.plan("Ultra", [12], 64, vision_device_choice="gpu")["vision_device"], "gpu")
        self.assertEqual(N.plan("Ultra", [48], 96, vision_device_choice="cpu")["vision_device"], "cpu")

    def test_the_engine_has_no_flag_for_it_yet(self):
        self.assertIsNone(N.ENGINE_FLAGS["vision_device"])
        out = N.launch_plan("Ultra", [card(0, 12)], 64.0, vision_path="/m/V.strata")
        self.assertNotIn("--vision-device", out["args"])
        self.assertEqual(out["vision_device"], "cpu")


if __name__ == "__main__":
    unittest.main()
