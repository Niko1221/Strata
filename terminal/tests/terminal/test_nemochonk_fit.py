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
        # #10948: exact verified Section 4 routed-expert byte totals (45,325,910,016 B Ultra / 32,981,778,432 B Compact)
        self.assertAlmostEqual(N.experts_gib("Ultra"), F.EXPERT_BYTES["Ultra"] / N.GIB, places=6)
        self.assertAlmostEqual(N.experts_gib("Compact"), F.EXPERT_BYTES["Compact"] / N.GIB, places=6)

    def test_kv_per_token(self):
        self.assertAlmostEqual(N.kv_gib(1024 * 1024, "bf16", dmtp5=False), 8 * 1280 * 1048576 / 2 ** 30, places=3)       # 10 GiB for a million tokens in bf16 (ncx_main.cu)
        for fmt, gib in (("bf16", 5.0), ("q8_0", 3.125), ("q4_0", 2.125)):
            p = N.launch_plan("Ultra", [card(0, 32)], 128, slots=4, ctx=131072, kv=fmt)
            self.assertEqual(p["kv_max_gib"], gib)
            self.assertEqual(p["args"][p["args"].index("--kv") + 1], fmt)
        self.assertNotIn("--kv", N.launch_plan("Ultra", [card(0, 32)], 128)["args"])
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
        self.assertTrue(p["elastic"])                                 # CUDA discrete <=24.5 GiB or ctx > 128K uses elastic KV + VMM shrinkable PoolArena
        self.assertEqual(p["ctx"], 1_048_576)
        self.assertTrue(p["fits"])                                    # 1M BF16 KV (10 GiB) + fixed fits on a 24 GB+ card
        # 8 GB real cards (7.6-8.0 GiB) fit 128K cleanly via elastic KV
        for v8 in (7.6, 8.0):
            p8 = N.plan("Compact", [v8], 64, ctx=131_072, backend="cuda")
            self.assertTrue(p8["fits"], v8)
            self.assertTrue(p8["elastic"], v8)
        # 12 GB & 16 GB CUDA cards (RTX 5070 11.5, RTX 3060 11.8, 12.0, RTX 5080 15.5, 16.0) cleanly fit 128K, 256K, 512K (1M stays rejected)
        for vram in (11.5, 11.8, 12.0, 15.5, 16.0):
            for c in (131_072, 262_144, 524_288):
                pc = N.plan("Compact", [vram], 64, ctx=c, backend="cuda")
                self.assertTrue(pc["fits"], (vram, c))
                self.assertTrue(pc["elastic"], (vram, c))
            self.assertFalse(N.plan("Compact", [vram], 64, ctx=1_048_576, backend="cuda")["fits"], vram)
        # 30 GB+ CUDA cards: static at 128K, elastic >128K, cleanly fit 512K and 1M
        self.assertFalse(N.plan("Ultra", [31.4], 128, ctx=131_072, backend="cuda")["elastic"])
        for c in (262_144, 524_288, 1_048_576):
            p32 = N.plan("Ultra", [31.4], 128, ctx=c, backend="cuda")
            self.assertTrue(p32["fits"], c)
            self.assertTrue(p32["elastic"], c)
        # HIP, SYCL, and Metal cleanly plan 128K-1M without OOM
        p_hip = N.plan("Ultra", [32], 64, ctx=1_048_576, backend="hip")
        self.assertFalse(p_hip["elastic"])
        self.assertTrue(p_hip["fits"])
        p_sycl = N.plan("Ultra", [31], 64, ctx=1_048_576, backend="sycl")
        self.assertFalse(p_sycl["elastic"])
        self.assertTrue(p_sycl["fits"])
        p_metal = N.plan("Ultra", [], 128, ctx=1_048_576, backend="metal")
        self.assertTrue(p_metal["fits"])
        small = N.plan("Ultra", [24], 64, ctx=4096)
        self.assertFalse(small["elastic"])

    def test_metal_64gb_512k_accounts_for_engine_lazy_kv(self):
        # Apple M1/M2/M3/M4 Max 64 GB: nc_engine.mm engages lazy KV (8192 cells = ~88 MiB) at >=128K
        # instead of pre-allocating full 512K KV (~5.3 GiB), so GSQ-RCO-IQ3_S fits cleanly at 512K.
        for dmtp in ("off", "on"):
            p = N.plan("GSQ-RCO-IQ3_S", [], 64.0, ctx=524_288, unified=True, backend="metal", dmtp5=dmtp)
            self.assertTrue(p["fits"], (dmtp, p["words"]))
            self.assertEqual(p["tier"], "vram")
            self.assertEqual(p["ssd_gib"], 0.0)
            self.assertIn("fits in the shared memory", p["words"])
        # Explicit --no-kv-grow or --kv-resident 0 disables lazy KV and reverts to full static KV accounting.
        no_grow = N.plan("GSQ-RCO-IQ3_S", [], 64.0, ctx=524_288, unified=True, backend="metal", dmtp5="on", kv_grow=False)
        self.assertFalse(no_grow["fits"])
        no_res = N.plan("GSQ-RCO-IQ3_S", [], 64.0, ctx=524_288, unified=True, backend="metal", dmtp5="on", kv_resident=0)
        self.assertFalse(no_res["fits"])
        # Recommendation at 512K on 64 GB Mac keeps GSQ-RCO-IQ3_S instead of downgrading.
        self.assertEqual(N.recommend_gsqrco([], 64.0, unified=True, mac=True, ctx=524_288), "GSQ-RCO-IQ3_S")

    def test_only_the_engines_slot_count(self):
        self.assertEqual(N.plan("Ultra", [24], 64)["slots"], 1)
        self.assertEqual(N.plan("Ultra", [24], 64, slots=8)["slots"], 4)

    def test_recommend_and_contexts(self):
        self.assertEqual(N.RECOMMEND_SSD_GIB, 0.5)
        self.assertEqual(N.RECOMMEND_RAM_MARGIN_GIB, 6.0)
        self.assertEqual(N.recommend([96], 128), "Ultra")
        self.assertEqual(N.recommend([96], 32, ram_available_gib=24.0), "Ultra")      # 100 % VRAM: host RAM unused
        self.assertEqual(N.recommend([24], 64), "Ultra")                              # spills to RAM only with plenty of headroom
        self.assertEqual(N.recommend([24], 64, ram_available_gib=48.0), "Ultra")
        self.assertEqual(N.recommend([24], 64, ram_available_gib=30.0), "Compact")    # live RAM tight -> Compact
        self.assertEqual(N.recommend([24], 32), "Compact")                            # 32 GB RAM -> would spill to SSD on Ultra
        self.assertEqual(N.recommend([12], 48), "Ultra")                              # ALL-GPU dynamic elastic vision leaves RAM free: 48 GB RAM fits Ultra cleanly
        self.assertEqual(N.recommend([12], 48, ram_available_gib=38.0), "Compact")    # tight live RAM leaves < 6 GiB headroom on Ultra -> Compact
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
RTX5070_12 = {"index": 0, "name": "NVIDIA GeForce RTX 5070", "arch": "120", "vram_gb": 11.5}
RTX5060_8 = {"index": 0, "name": "NVIDIA GeForce RTX 5060 Ti", "arch": "120", "vram_gb": 7.9}
RTX3090 = {"index": 0, "name": "NVIDIA GeForce RTX 3090", "arch": "86", "vram_gb": 23.6}
RTX3060 = {"index": 0, "name": "NVIDIA GeForce RTX 3060", "arch": "86", "vram_gb": 11.8}
RTX4090 = {"index": 0, "name": "NVIDIA GeForce RTX 4090", "arch": "89", "vram_gb": 23.5}
V100_16 = {"index": 0, "name": "Tesla V100-PCIE-16GB", "arch": "70", "vram_gb": 15.8}
TITAN_V = {"index": 0, "name": "NVIDIA TITAN V", "arch": "70", "vram_gb": 11.8}
RTX2080 = {"index": 0, "name": "NVIDIA GeForce RTX 2080 Ti", "arch": "75", "vram_gb": 11.0}
R9700 = {"index": 0, "name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 31.9}
RX9070_16 = {"index": 0, "name": "AMD Radeon RX 9070 XT", "arch": "gfx1201", "vram_gb": 15.9}
RX7900 = {"index": 0, "name": "AMD Radeon RX 7900 XTX", "arch": "gfx1100", "vram_gb": 23.9}
RX7900_XT = {"index": 0, "name": "AMD Radeon RX 7900 XT", "arch": "gfx1100", "vram_gb": 19.6}
RX6700 = {"index": 0, "name": "AMD Radeon RX 6700 XT", "arch": "gfx1031", "vram_gb": 11.9}
GB10 = {"index": 0, "name": "NVIDIA GB10", "arch": "121", "uma": True}
STRIX_HALO = {"index": 0, "name": "AMD Radeon 8060S", "arch": "gfx1151", "uma": True}
B70 = {"index": 0, "name": "Intel Arc Pro B70", "arch": "", "vram_gb": 31.0}
B580 = {"index": 0, "name": "Intel Arc B580", "arch": "", "vram_gb": 11.9}


class DraftingDefault(unittest.TestCase):
    """0.2.36: Fast Partial-MTP (0.35 GiB) is ON by default across all verified winning classes (bw_big, bw_small 16 GB+, ada 24 GB+, ampere 24 GB+,
    gb10 DGX Spark, rdna4, rdna3 20 GB+, rdna35 Strix Halo, sycl Arc Pro B70, and Metal Mac); explicit --mtp off/on always wins; older unsupported cards refuse --mtp on cleanly."""

    def test_the_engine_class_of_a_card(self):
        self.assertEqual(F.draft_arch(RTX5090, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch(PRO6000, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch({"name": "NVIDIA GeForce RTX 5090"}, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch({**RTX5080, "sm_count": 84}, "cuda"), "bw_small")
        self.assertEqual(F.draft_arch({"name": "x", "arch": "120", "sm_count": 170}, "cuda"), "bw_big")
        self.assertEqual(F.draft_arch({"name": "NVIDIA GeForce RTX 5090 Laptop GPU", "arch": "120"}, "cuda"), "bw_small")
        self.assertEqual(F.draft_arch(RTX5080, "cuda"), "bw_small")
        self.assertEqual(F.draft_arch(RTX4090, "cuda"), "ada")
        self.assertEqual(F.draft_arch({"name": "NVIDIA RTX 6000 Ada Generation", "arch": "89"}, "cuda"), "ada")
        self.assertEqual(F.draft_arch(RTX3090, "cuda"), "ampere")
        self.assertEqual(F.draft_arch(V100_16, "cuda"), "volta")
        self.assertEqual(F.draft_arch(TITAN_V, "cuda"), "volta")
        self.assertEqual(F.draft_arch(GB10, "cuda"), "gb10")
        for c in (RTX2080, {"name": "NVIDIA B200", "arch": "100"}):
            self.assertIsNone(F.draft_arch(c, "cuda"), c["name"])
        self.assertEqual(F.draft_arch(R9700, "hip"), "rdna4")
        self.assertEqual(F.draft_arch(RX9070_16, "hip"), "rdna4")
        self.assertEqual(F.draft_arch({"name": "AMD Radeon AI PRO R9700"}, "hip"), "rdna4")
        self.assertEqual(F.draft_arch(RX7900, "hip"), "rdna3")
        self.assertEqual(F.draft_arch(RX7900_XT, "hip"), "rdna3")
        self.assertEqual(F.draft_arch(STRIX_HALO, "hip"), "rdna35")
        self.assertIsNone(F.draft_arch(RX6700, "hip"))
        self.assertEqual(F.draft_arch(B70, "sycl"), "sycl")
        self.assertIsNone(F.draft_arch(RTX5090, "sycl"))
        self.assertIsNone(F.draft_arch(None, "cuda"))

    def test_the_family_default(self):
        self.assertFalse(F.DEFAULT_DMTP5)                                   # unknown discrete card stays off
        self.assertEqual(F.DRAFT_HOLD_DMTP5_GIB, 0.35)
        self.assertEqual(N.DMTP5_VRAM_GIB, 0.35)
        for backend, c in (("cuda", RTX5090), ("cuda", PRO6000), ("cuda", RTX5080), ("cuda", RTX5070_12), ("cuda", RTX4090), ("cuda", RTX3090), ("cuda", V100_16),
                           ("hip", R9700), ("rocm", R9700), ("hip", RX9070_16), ("hip", RX7900), ("hip", RX7900_XT), ("sycl", B70)):
            self.assertTrue(F.default_dmtp5(backend, c), (backend, c["name"]))
        # Sub-threshold VRAM / unsupported cards stay OFF by default
        for backend, c in (("cuda", RTX3060), ("cuda", RTX5060_8), ("cuda", TITAN_V), ("cuda", RTX2080), ("hip", RX6700), ("sycl", B580), ("sycl", RTX5090), ("cuda", None)):
            self.assertFalse(F.default_dmtp5(backend, c), (backend, c and c["name"]))
        # P04: busy-desktop cards decide drafter eligibility from total VRAM, not free VRAM
        busy_5070 = {**RTX5070_12, "vram_gb": 10.2, "total_vram_gb": 11.94}
        busy_4090 = {**RTX4090, "vram_gb": 19.5, "total_vram_gb": 23.5}
        self.assertTrue(N.plan("GSQ-RCO-IQ2_S", [busy_5070["vram_gb"]], 64.0, card=busy_5070, backend="cuda")["dmtp5"])
        self.assertTrue(N.plan("GSQ-RCO-IQ3_S", [busy_4090["vram_gb"]], 64.0, card=busy_4090, backend="cuda")["dmtp5"])
        self.assertTrue(N.default_drafting("GSQ-RCO-IQ2_S", [busy_5070], 64.0, backend="cuda"))
        self.assertTrue(N.default_drafting("GSQ-RCO-IQ3_S", [busy_4090], 64.0, backend="cuda"))
        self.assertFalse(N.plan("GSQ-RCO-IQ2_XXS", [RTX5060_8["vram_gb"]], 64.0, card=RTX5060_8, backend="cuda")["dmtp5"])
        self.assertTrue(F.default_dmtp5("hip", STRIX_HALO, unified=True))
        self.assertTrue(F.default_dmtp5("hip", None, unified=True))         # Strix Halo unified pool
        self.assertTrue(F.default_dmtp5("cuda", GB10, unified=True))
        self.assertTrue(F.default_dmtp5("cuda", None, unified=True))        # DGX Spark unified pool
        self.assertTrue(F.default_dmtp5("metal"))                           # Apple Silicon Mac

    def test_the_plan_default_per_card(self):
        for c, backend, build, want in (
            (RTX5090, "cuda", "Compact", True), (RTX5090, "cuda", "Ultra", True), (PRO6000, "cuda", "Ultra", True),
            (RTX5080, "cuda", "Compact", True), (RTX4090, "cuda", "Compact", True), (RTX3090, "cuda", "Compact", True),
            (R9700, "hip", "Compact", True), (R9700, "hip", "Ultra", True), (RX9070_16, "hip", "Compact", True),
            (RX7900, "hip", "Compact", True), (RX7900_XT, "hip", "Compact", True), (B70, "sycl", "Ultra", True),
            (RTX3060, "cuda", "Compact", False), (RTX2080, "cuda", "Compact", False), (RX6700, "hip", "Compact", False), (B580, "sycl", "Compact", False),
        ):
            p = N.plan(build, [c["vram_gb"]], 128, card=c, backend=backend)
            self.assertEqual(p["dmtp5"], want, (c["name"], build))
        self.assertFalse(N.plan("Ultra", [96], 128)["dmtp5"])                 # no card dict: not known, off
        self.assertTrue(N.plan("Ultra", [], 128, unified=True, backend="cuda", card=GB10)["dmtp5"])         # DGX Spark
        self.assertTrue(N.plan("Ultra", [], 128, unified=True, backend="hip", card=STRIX_HALO)["dmtp5"])    # Strix Halo

    def test_a_16gb_card_drafts_and_fits_512k_with_fast_partial_mtp(self):
        for c, backend in ((RTX5080, "cuda"), (RX9070_16, "hip")):
            p = N.plan("Compact", [c["vram_gb"]], 128, ctx=524_288, card=c, backend=backend)
            self.assertTrue(p["dmtp5"], c["name"])
            self.assertTrue(p["fits"], c["name"])

    def test_on_where_it_drafts_off_always_wins(self):
        self.assertTrue(N.plan("Compact", [11.8], 128, card=RTX3060, backend="cuda", dmtp5="on")["dmtp5"])     # asked for on a drafting arch (below default VRAM): on
        self.assertTrue(N.plan("Ultra", [96], 128, dmtp5="on")["dmtp5"])                                      # no card known: the person's word
        for c, backend in ((RTX5090, "cuda"), (PRO6000, "cuda"), (RTX5080, "cuda"), (RTX4090, "cuda"), (RTX3090, "cuda"),
                           (R9700, "hip"), (RX7900_XT, "hip"), (B70, "sycl")):
            self.assertFalse(N.plan("Compact", [c["vram_gb"]], 128, card=c, backend=backend, dmtp5="off")["dmtp5"])
        self.assertFalse(N.dmtp5_wanted("off", 96.0, card=RTX5090))
        self.assertTrue(N.dmtp5_wanted("on", 23.6, card=RTX5090))

    def test_on_is_refused_where_the_card_does_not_draft(self):
        for c, backend in ((RTX2080, "cuda"), (RX6700, "hip")):
            p = N.plan("Compact", [c["vram_gb"]], 128, card=c, backend=backend, dmtp5="on")
            self.assertFalse(p["dmtp5"], c["name"])
            self.assertTrue(p["dmtp5_refused"], c["name"])
            self.assertTrue(any("does not draft" in w for w in p["warnings"]), p["warnings"])
            out = N.launch_plan("Compact", [c], 128.0, backend=backend, dmtp5="on", dmtp5_path="/m/D.strata")
            self.assertNotIn("--dmtp5", out["args"])
            self.assertFalse(out["dmtp5_planned"])                          # setup downloads nothing
        self.assertFalse(N.plan("Compact", [11.0], 128, card=RTX2080, dmtp5="off")["dmtp5_refused"])
        # Unified winning pools (DGX Spark GB10, Strix Halo RDNA3.5) draft ON by default and honor --mtp off
        for c, backend in ((GB10, "cuda"), (STRIX_HALO, "hip")):
            out = N.launch_plan("Compact", [], 128.0, backend=backend, unified=True, dmtp5_path="/m/D.strata", card=c)
            self.assertTrue(out["dmtp5_planned"], c["name"])
            self.assertFalse(out["dmtp5_refused"], c["name"])
            self.assertIn("--dmtp5", out["args"])
            off = N.launch_plan("Compact", [], 128.0, backend=backend, unified=True, dmtp5="off", dmtp5_path="/m/D.strata", card=c)
            self.assertFalse(off["dmtp5_planned"], c["name"])
            self.assertNotIn("--dmtp5", off["args"])

    def test_a_drafting_card_gets_the_shard_the_flag_and_a_lower_budget(self):
        # Default on 32 GB RTX 5090: vision defaults to GPU (v0.2.47 elastic Vision uses 0.00 GiB idle VRAM), so only Fast Partial-MTP (0.35 GiB) is held back
        out = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(a[a.index("--dmtp5") + 1], "/m/D.strata")
        self.assertTrue(out["dmtp5"] and out["dmtp5_planned"])
        self.assertEqual(out["vision_device"], "gpu")
        self.assertAlmostEqual(out["vram_hold_gib"], 0.35, places=2)
        m = out["memory_args"]
        self.assertAlmostEqual(float(m[m.index("--vram-gib") + 1]), round(31.4 - 0.35, 2), places=2)
        # User explicitly moving Vision to CPU on 32 GB RTX 5090 still holds back only Fast Partial-MTP (0.35 GiB)
        cpu_vis = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata", vision_device_choice="cpu")
        self.assertEqual(cpu_vis["vision_device"], "cpu")
        self.assertAlmostEqual(cpu_vis["vram_hold_gib"], 0.35, places=2)
        self.assertAlmostEqual(float(cpu_vis["memory_args"][cpu_vis["memory_args"].index("--vram-gib") + 1]), round(31.4 - 0.35, 2), places=2)
        plain_gpu = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision_path="/m/V.strata", vision_device_choice="gpu")
        self.assertNotIn("--vram-gib", plain_gpu["memory_args"])                    # no drafter, elastic GPU pictures: 0.00 GiB idle holdback
        self.assertAlmostEqual(plain_gpu["vram_hold_gib"], 0.0, places=2)
        plain = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision_path="/m/V.strata", vision_device_choice="cpu")
        self.assertNotIn("--vram-gib", plain["memory_args"])                        # CPU pictures + plain: ALL the card
        # 96 GB PRO 6000 defaults Vision to GPU (0.00 GiB Vision holdback, 0.35 GiB Fast Partial-MTP)
        pro = N.launch_plan("Ultra", [PRO6000], 128.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        self.assertEqual(pro["vision_device"], "gpu")
        self.assertAlmostEqual(pro["vram_hold_gib"], 0.35, places=2)
        p5080 = N.launch_plan("Compact", [RTX5080], 128.0, vision_path="/m/V.strata", dmtp5_path="/m/D.strata")
        self.assertEqual(p5080["vision_device"], "gpu")
        self.assertTrue(p5080["dmtp5"])
        self.assertAlmostEqual(p5080["vram_hold_gib"], 0.35, places=2)              # 16 GB 5080 drafts with Fast Partial-MTP (0.35 GiB hold), ALL-GPU elastic Vision (0.00 GiB idle)
        nopic = N.launch_plan("Compact", [RTX5090], 128.0, dmtp5="off", vision=False)
        self.assertNotIn("--vram-gib", nopic["memory_args"])
        novis = N.launch_plan("Compact", [RTX5090], 128.0, vision=False, dmtp5_path="/m/D.strata")
        self.assertAlmostEqual(novis["vram_hold_gib"], 0.35, places=2)
        self.assertEqual(F.files_of("Compact", dmtp5=out["dmtp5_planned"]), [F.MODEL_FILES["Compact"], F.VISION_FILE, F.DMTP5_FILE])
        self.assertEqual(F.files_of("Compact", dmtp5=N.launch_plan("Compact", [RTX2080], 128.0)["dmtp5_planned"]), [F.MODEL_FILES["Compact"], F.VISION_FILE])

    def test_the_memory_plan_counts_the_drafter_only_when_on(self):
        off = N.plan("Compact", [31.4], 128, card=RTX5090, dmtp5="off")
        on = N.plan("Compact", [31.4], 128, card=RTX5090)
        self.assertTrue(on["dmtp5"])
        self.assertGreater(off["experts_vram_gib"], on["experts_vram_gib"] + 0.8)     # 0.35 held back + 0.35 DMTP-5 + 0.21 verify history + extra KV layer
        self.assertAlmostEqual(N.fixed_gib(1, True) - N.fixed_gib(1, False), N.DMTP5_VRAM_GIB + N.GDP_HIST_GIB, places=3)

    def test_vram_cap_with_a_hold(self):
        self.assertIsNone(F.vram_cap_gib(31.4, None, 0.0))
        self.assertEqual(F.vram_cap_gib(31.4, None, 2.25), 29.15)
        self.assertEqual(F.vram_cap_gib(31.4, 1024, 0.35), 30.05)
        self.assertEqual(F.vram_cap_gib(31.4, 2048), 29.4)

    def test_default_drafting_helper(self):
        self.assertTrue(N.default_drafting("Compact", [RTX5090], 128.0))
        self.assertTrue(N.default_drafting("Ultra", [R9700], 128.0, backend="hip"))
        self.assertTrue(N.default_drafting("Compact", [RTX3090], 128.0))
        self.assertTrue(N.default_drafting("Compact", [RTX4090], 128.0))

    def test_windows_uma_bios_carveout_uses_total_unified_memory(self):
        strix_carved = {"name": "AMD Radeon(TM) 8060S Graphics", "vendor": "amd", "arch": "gfx1151", "vram_gb": 96.0, "dedicated_gb": 96.0, "uma": True}
        p = N.launch_plan("Ultra", [strix_carved], 31.6, backend="hip", unified=True, ram_available_gib=24.0)
        self.assertTrue(p["fits"])
        self.assertEqual(p["tier"], "vram")
        self.assertEqual(p["ssd_gib"], 0.0)
        self.assertEqual(N.recommend([96.0], 31.6, unified=True, ram_available_gib=24.0), "Ultra")
        self.assertTrue(N.default_drafting("Compact", [RTX5080], 128.0))
        self.assertTrue(N.default_drafting("Compact", [RX9070_16], 128.0, backend="hip"))
        self.assertTrue(N.default_drafting("Compact", [RX7900_XT], 128.0, backend="hip"))
        self.assertTrue(N.default_drafting("Ultra", [B70], 128.0, backend="sycl"))
        self.assertTrue(N.default_drafting("Compact", [STRIX_HALO], 128.0, backend="hip", unified=True))
        self.assertTrue(N.default_drafting("Compact", [GB10], 128.0, backend="cuda", unified=True))
        self.assertTrue(N.default_drafting("Compact", [], 64.0, backend="metal"))
        self.assertFalse(N.default_drafting("Compact", [RTX3060], 128.0))
        self.assertFalse(N.default_drafting("Compact", [RTX2080], 128.0))
        self.assertFalse(N.default_drafting("Compact", [RX6700], 128.0, backend="hip"))


class LaunchPlan(unittest.TestCase):
    def test_a_start_on_a_24gb_card(self):
        out = N.launch_plan("Ultra", [{**card(0, 24, "12.0"), "name": "NVIDIA GeForce RTX 5090"}], 64.0, dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--vision", "/m/V.strata", "--vision-mode", "gpu", "--dmtp5", "/m/D.strata"])
        self.assertEqual(out["mode"], "single_gpu")
        self.assertTrue(out["dmtp5"])
        self.assertEqual(out["engine"], "ncx")
        # User can override Vision to CPU anytime on 24 GB+ cards
        cpu_out = N.launch_plan("Ultra", [{**card(0, 24, "12.0"), "name": "NVIDIA GeForce RTX 5090"}], 64.0, dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata", vision_device_choice="cpu")
        self.assertEqual(cpu_out["args"][cpu_out["args"].index("--vision-mode") + 1], "cpu")

    def test_q8_kv_and_a_96gb_card(self):
        out = N.launch_plan("Compact", [{**card(0, 96, "12.0"), "name": "NVIDIA RTX PRO 6000 Blackwell"}], 128.0, kv="q8_0", dmtp5="on", dmtp5_path="/m/D.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--kv", "q8_0", "--dmtp5", "/m/D.strata"])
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
        # #11405: 2x RTX 3080 20 GB (40 GB) and 2x24 GB (48 GB) split Ultra via --peer-device (PEER-POOL fallback on EP-2 OOM)
        two_3080_20 = [card(0, 20), card(1, 20)]
        ultra_20 = N.launch_plan("Ultra", two_3080_20, 64.0, backend="cuda")
        self.assertIn("--peer-device", ultra_20["args"])
        ultra_24 = N.launch_plan("Ultra", two_24, 64.0, backend="cuda")
        self.assertIn("--peer-device", ultra_24["args"])
        # 2x24 GB HIP Compact: the peer route on HIP is the host-staged pool -> --peer-device 1 --peer-pool, both cards kept
        hip_24 = N.launch_plan("Compact", two_24, 64.0, backend="hip")
        self.assertIn("--peer-device", hip_24["args"])
        self.assertEqual(hip_24["args"][hip_24["args"].index("--peer-device") + 1], "1")
        self.assertIn("--peer-pool", hip_24["args"])
        self.assertEqual(hip_24["mode"], "peer_pool")
        self.assertEqual(len(hip_24["cards"]), 2)

    def test_auto_kv_resident_unified_18pct_rule(self):
        """#12307/#12280/#12313: serve and ncx_kv_stream.hpp share ONE 18% rule (8192 on <=12.5G, 16384 above)."""
        # RTX 3090 24 GB @ 128K & 256K: OFF (recovers ~120 tok/s); @ 512K & 1M: 16384
        self.assertIsNone(N.auto_kv_resident_cells(24.0, 131072))
        self.assertIsNone(N.auto_kv_resident_cells(24.0, 262144))
        self.assertEqual(N.auto_kv_resident_cells(24.0, 524288), 16384)
        self.assertEqual(N.auto_kv_resident_cells(24.0, 1048576), 16384)
        # RTX 5060 Ti 16 GB @ 128K & 256K: OFF (keeps elastic VMM + expert slots); @ 512K: 16384
        self.assertIsNone(N.auto_kv_resident_cells(16.0, 131072))
        self.assertIsNone(N.auto_kv_resident_cells(16.0, 262144))
        self.assertEqual(N.auto_kv_resident_cells(16.0, 524288), 16384)
        # #12530: 10-12 GB @ 128K & 256K: OFF (no -36% decode drop on RTX 3080 10 GB / 12 GB); @ 512K: 8192
        self.assertIsNone(N.auto_kv_resident_cells(10.0, 262144))
        self.assertEqual(N.auto_kv_resident_cells(10.0, 524288), 8192)
        self.assertIsNone(N.auto_kv_resident_cells(12.0, 131072))
        self.assertIsNone(N.auto_kv_resident_cells(12.0, 262144))
        self.assertEqual(N.auto_kv_resident_cells(12.0, 524288), 8192)
        self.assertEqual(N.auto_kv_resident_cells(8.0, 131072), 8192)
        self.assertIsNone(N.auto_kv_resident_cells(32.0, 524288))
        self.assertEqual(N.auto_kv_resident_cells(32.0, 1048576), 16384)
        # Quantized KV (int8/q8_0) shrinks KV bytes so 12 GB @ 256K fits in VRAM without streaming
        self.assertIsNone(N.auto_kv_resident_cells(12.0, 262144, kv="int8"))
        # Explicit --kv-resident and --kv-grow still win
        self.assertEqual(N.auto_kv_resident_cells(24.0, 524288, explicit=0), 0)
        self.assertIsNone(N.auto_kv_resident_cells(16.0, 524288, kv_grow=True))

    def test_hip_peer_pool_ultra_two_20_gib_cards(self):
        # Ultra's 42.2 GiB expert pack fits no single 20 GiB card, but peer-pool holds a shard on the second card + pinned RAM.
        two_20 = [card(3, 20), card(1, 20)]
        out = N.launch_plan("Ultra", two_20, 62.0, backend="hip")
        self.assertIn("--peer-device", out["args"])
        self.assertEqual(out["args"][out["args"].index("--peer-device") + 1], "1")
        self.assertIn("--peer-pool", out["args"])
        self.assertEqual(out["mode"], "peer_pool")
        self.assertEqual(len(out["cards"]), 2)
        # One HIP card: no peer flags at all, single-GPU pool+RAM on the lead card.
        one = N.launch_plan("Ultra", [card(1, 20)], 62.0, backend="hip")
        self.assertNotIn("--peer-device", one["args"])
        self.assertNotIn("--peer-pool", one["args"])
        self.assertEqual(one["mode"], "single_gpu")


class VisionDevice(unittest.TestCase):
    """Unified Vision policy: discrete cards under 24 GB (with 1 GiB slack -> <23 GiB: 8/12/16/20/22 GB) default the Pixtral Vision encoder (1.62 GiB) to CPU (0 VRAM);
    unified-memory PCs (Strix Halo, Mac, DGX Spark) and >=24 GB cards (23.6/24/32/48/96 GB) default to GPU; the person's override (--vision/--vision-mode or STRATA_NEMOCHONK_VISION_DEVICE) always wins."""

    def test_the_rule_by_card_size(self):
        for gb in (8, 10, 12, 16, 20, 22, 23.6, 24, 32, 39.5, 48, 96):
            self.assertEqual(N.vision_device(None, gb, False, env={}), "gpu", gb)
            self.assertEqual(N.plan("Compact", [gb], 64, vision_device_choice=None)["vision_device"], "gpu", gb)

    def test_unified_memory_and_no_card(self):
        self.assertEqual(N.vision_device(None, None, True, env={}), "gpu")
        p = N.plan("Ultra", [], 128, unified=True)
        self.assertEqual((p["vision_device"], p["vision_ram_gib"]), ("gpu", 0.0))
        self.assertEqual(N.plan("Ultra", [], 64)["vision_device"], "cpu")                  # no card: the processor
        mac = N.plan("Compact", [], 64, unified=True, mac=True)
        self.assertEqual(mac["vision_device"], "gpu")

    def test_the_ram_it_counts(self):
        gpu16 = N.plan("Ultra", [16], 64)
        self.assertEqual((gpu16["vision_device"], gpu16["vision_ram_gib"]), ("gpu", 0.0))
        cpu = N.plan("Ultra", [16], 64, vision_device_choice="cpu")
        self.assertEqual(cpu["vision_device"], "cpu")
        self.assertAlmostEqual(cpu["vision_ram_gib"], 1.62, places=2)
        self.assertIn("processor", cpu["vision_words"])
        self.assertIn("1.62 GiB of RAM", cpu["vision_words"])
        gpu48 = N.plan("Ultra", [48], 64)
        self.assertEqual((gpu48["vision_device"], gpu48["vision_ram_gib"]), ("gpu", 0.0))
        self.assertIn("on the card", gpu48["vision_words"])
        # v0.2.47 dynamic elastic Vision uses 0.00 GiB idle VRAM on discrete cards (borrowing expert-tail VRAM only during encode)
        gpu32 = N.plan("Ultra", [32], 64, vision_device_choice="gpu")
        no_pic = N.plan("Ultra", [32], 64, vision=False)
        self.assertAlmostEqual(gpu32["vram_hold_gib"], 0.0, places=2)
        self.assertAlmostEqual(no_pic["experts_vram_gib"], gpu32["experts_vram_gib"], places=2)
        self.assertGreater(cpu["ram_use_gib"], N.plan("Ultra", [16], 64, vision=False)["ram_use_gib"])       # explicit CPU reader's weights take RAM
        self.assertIsNone(N.plan("Ultra", [16], 64, vision=False)["vision_device"])
        self.assertEqual(N.plan("Ultra", [16], 64, vision=False)["vision_words"], "pictures are off")

    def test_the_person_wins(self):
        self.assertEqual(N.vision_device("gpu", 8, False, env={}), "gpu")
        self.assertEqual(N.vision_device("cpu", 96, False, env={}), "cpu")
        self.assertEqual(N.vision_device(None, 8, False, env={F.VISION_DEVICE_ENV: "cpu"}), "cpu")
        self.assertEqual(N.vision_device("on", 8, False, env={F.VISION_DEVICE_ENV: "nonsense"}), "gpu")      # invalid env -> ALL-GPU default rule decides
        self.assertEqual(N.plan("Ultra", [12], 64, vision_device_choice="gpu")["vision_device"], "gpu")
        self.assertEqual(N.plan("Ultra", [48], 96, vision_device_choice="cpu")["vision_device"], "cpu")

    def test_the_engine_has_no_flag_for_it_yet(self):
        self.assertIsNone(N.ENGINE_FLAGS["vision_device"])
        out = N.launch_plan("Ultra", [card(0, 12)], 64.0, vision_path="/m/V.strata")
        self.assertNotIn("--vision-device", out["args"])
        self.assertEqual(out["vision_device"], "gpu")


if __name__ == "__main__":
    unittest.main()
