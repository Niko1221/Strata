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
        self.assertAlmostEqual(N.kv_gib(1024 * 1024, "bf16", dmtp5=False), 8 * 1152 * 1048576 / 2 ** 30, places=3)       # 9 GiB for a million tokens in bf16
        self.assertLess(N.kv_gib(131072, "q8_0"), N.kv_gib(131072, "bf16"))
        self.assertLess(N.kv_gib(131072, "q4_0"), N.kv_gib(131072, "q8_0"))
        self.assertGreater(N.kv_gib(4096, "bf16", True), N.kv_gib(4096, "bf16", False))      # DMTP5 adds one DSA layer

    def test_fixed_part_follows_the_engines_plan_code(self):
        self.assertAlmostEqual(N.fixed_gib(1, False), 4.95 + 0.10 + 15.09 / 1024 + 0.25, places=3)        # the engine's own driver margin (0.375) is taken off the card, not added here
        self.assertAlmostEqual(N.fixed_gib(1, True) - N.fixed_gib(1, False), 1.25, places=3)        # ncx_main.cu mtp_gib_plan (weights + caches)


class Profiles(unittest.TestCase):
    def test_8gb_card_runs_from_ram_and_ssd(self):
        p32 = N.plan("Ultra", [8], 32)
        self.assertTrue(p32["fits"])
        self.assertEqual(p32["tier"], "nvme")
        self.assertEqual(p32["tier_mode"], "C")
        self.assertGreater(p32["ssd_gib"], 10)                    # 32 GB of RAM: the free RAM less 2 GiB holds most of the rest (the Computer use rule)
        self.assertLess(p32["vram_use_gib"], 8.0)
        self.assertFalse(p32["dmtp5"])                              # a card under 12 GiB starts without the drafter
        self.assertIn("SSD", p32["words"])
        p64 = N.plan("Ultra", [8], 64)
        self.assertLess(p64["ssd_gib"], p32["ssd_gib"])             # more RAM, less SSD
        pc = N.plan("Compact", [8], 64)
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

    def test_long_context_is_elastic_and_counts_a_bounded_kv(self):
        p = N.plan("Ultra", [24], 64, ctx=1_048_576)
        self.assertTrue(p["elastic"])
        self.assertEqual(p["ctx"], 1_048_576)
        small = N.plan("Ultra", [24], 64, ctx=4096)
        self.assertFalse(small["elastic"])

    def test_only_the_engines_slot_count(self):
        self.assertEqual(N.plan("Ultra", [24], 64, slots=8)["slots"], 1)

    def test_recommend_and_contexts(self):
        self.assertEqual(N.recommend([96], 128), "Ultra")
        self.assertEqual(N.recommend([24], 64), "Ultra")           # spills to RAM only
        self.assertEqual(N.recommend([8], 32), "Compact")          # Ultra would be read from the SSD, Compact less so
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
        out = N.launch_plan("Ultra", [card(0, 16)], 64.0, tier="C", dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata", cpu_threads=8, vram_budget_gib=14)
        flags = {a for a in out["args"] if str(a).startswith("--")}
        self.assertLessEqual(flags, set(N.PACK_ENGINE_FLAGS.values()))
        self.assertEqual(flags, {"--ctx", "--vision", "--vision-mode", "--dmtp5", "--vram-gib", "--cpu-experts"})
        self.assertEqual(out["args"][out["args"].index("--vram-gib") + 1], "14")


class DraftingDefault(unittest.TestCase):
    """0.2.35.1 (owner, 12-19): DMTP5 drafting is ON by default on cuda / hip cards of DRAFT_DEFAULT_MIN_GIB or more and on Strix Halo (unified hip), OFF for sycl, smaller cards, no card and a
    unified NVIDIA PC (DGX Spark: not measured); the Mac is unchanged (on); `on` / `off` always win."""

    def test_the_rule_per_backend_and_card(self):
        self.assertFalse(F.DEFAULT_DMTP5)                                   # the unknown-backend answer and the app's mirror stay off
        self.assertEqual(F.DRAFT_DEFAULT_BACKENDS, ("cuda", "hip"))
        t = F.DRAFT_DEFAULT_MIN_GIB
        for backend in ("cuda", "hip", "rocm"):
            self.assertTrue(F.default_dmtp5(backend, 96.0), backend)
            self.assertTrue(F.default_dmtp5(backend, t), backend)
            self.assertTrue(F.default_dmtp5(backend, t - 0.4), backend)    # a 24 GB card reports 23.5-23.99 GiB: the 1 GiB slack keeps it in
            self.assertFalse(F.default_dmtp5(backend, t - 1.5), backend)
            self.assertFalse(F.default_dmtp5(backend, None), backend)      # no card
        for gib in (8.0, 11.9, 12.0, 96.0):
            self.assertFalse(F.default_dmtp5("sycl", gib))                 # the ncsy engine has no drafter: never on, never downloaded
            self.assertFalse(F.default_dmtp5("sycl", gib, True))
            self.assertFalse(F.default_dmtp5(None, gib))
            self.assertTrue(F.default_dmtp5("metal", gib))
        self.assertTrue(F.default_dmtp5("hip", None, True))                 # Strix Halo: +4 %, identical tokens
        self.assertFalse(F.default_dmtp5("cuda", None, True))               # DGX Spark (GB10, unified NVIDIA): no drafting measurement yet, off until measured
        self.assertTrue(F.default_dmtp5("metal"))

    def test_dgx_spark_stays_off(self):
        p = N.plan("Ultra", [], 128, unified=True, backend="cuda")
        self.assertFalse(p["dmtp5"])
        self.assertFalse(N.launch_plan("Ultra", [], 128.0, backend="cuda", unified=True, dmtp5_path="/m/D.strata")["dmtp5_planned"])
        self.assertTrue(N.plan("Ultra", [], 128, unified=True, backend="cuda", dmtp5="on")["dmtp5"])      # asked for: on

    def test_nothing_said_follows_the_rule_in_the_plan(self):
        for cards, kw, want in (([8], {}, False), ([12], {}, False), ([16], {}, False), ([23.6], {}, True), ([24], {}, True), ([96], {}, True),
                                ([24], {"backend": "hip"}, True), ([16], {"backend": "hip"}, False), ([24], {"backend": "sycl"}, False), ([96], {"backend": "sycl"}, False),
                                ([], {"unified": True, "backend": "hip"}, True), ([], {"unified": True}, False), ([], {}, False)):
            self.assertEqual(N.plan("Ultra", cards, 128, **kw)["dmtp5"], want, (cards, kw))
        self.assertTrue(N.dmtp5_wanted(None, 96.0))
        self.assertTrue(N.dmtp5_wanted("auto", 96.0))
        self.assertFalse(N.dmtp5_wanted(None, 96.0, backend="sycl"))
        self.assertFalse(N.dmtp5_wanted(None, 8.0, backend="cuda"))

    def test_on_and_off_always_win(self):
        for backend in ("cuda", "hip", "sycl"):
            for gib in (8.0, 16.0, 96.0):
                self.assertTrue(N.dmtp5_wanted("on", gib, backend=backend))
                self.assertFalse(N.dmtp5_wanted("off", gib, backend=backend))
        self.assertFalse(N.plan("Ultra", [96], 128, dmtp5="off")["dmtp5"])
        self.assertTrue(N.plan("Ultra", [8], 32, dmtp5="on", backend="sycl")["dmtp5"])

    def test_a_big_card_gets_the_shard_and_the_flag(self):
        out = N.launch_plan("Ultra", [card(0, 24)], 64.0, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")       # nothing said on a 24 GB NVIDIA card: on
        a = out["args"]
        self.assertEqual(a[a.index("--dmtp5") + 1], "/m/D.strata")
        self.assertTrue(out["dmtp5"])
        self.assertTrue(out["dmtp5_planned"])                               # setup downloads the shard
        self.assertEqual(F.files_of("Ultra", dmtp5=F.default_dmtp5("cuda", 24.0)), [F.MODEL_FILES["Ultra"], F.VISION_FILE, F.DMTP5_FILE])
        self.assertEqual(F.files_of("Ultra", dmtp5=F.default_dmtp5("hip", 32.0)), [F.MODEL_FILES["Ultra"], F.VISION_FILE, F.DMTP5_FILE])

    def test_a_small_card_or_intel_gets_no_shard_and_no_flag(self):
        for gb, backend in ((12, "cuda"), (16, "cuda"), (16, "hip"), (32, "sycl")):
            out = N.launch_plan("Ultra", [card(0, gb)], 64.0, backend=backend, dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
            for flag in ("--mtp", "--mtp-depth", "--mtp-dir", "--mtp-gguf", "--dmtp5"):
                self.assertNotIn(flag, out["args"], (gb, backend))
            self.assertFalse(out["dmtp5"])
            self.assertFalse(out["dmtp5_planned"], (gb, backend))
        self.assertEqual(F.files_of("Ultra"), [F.MODEL_FILES["Ultra"], F.VISION_FILE])
        self.assertEqual(F.files_of("Ultra", dmtp5=F.default_dmtp5("sycl", 32.0)), [F.MODEL_FILES["Ultra"], F.VISION_FILE])

    def test_the_memory_plan_counts_the_shard_only_when_on(self):
        off = N.plan("Ultra", [24], 64, dmtp5="off")
        on = N.plan("Ultra", [24], 64)
        self.assertTrue(on["dmtp5"])
        self.assertGreater(off["experts_vram_gib"], on["experts_vram_gib"])          # the drafter's 1.25 GiB (the engine's mtp_gib_plan) and its KV layer take the experts' room only when it is on
        self.assertAlmostEqual(on["vram_use_gib"] - off["vram_use_gib"], 0.0, places=0)  # the card is full either way: the experts give the room
        self.assertAlmostEqual(N.fixed_gib(1, True) - N.fixed_gib(1, False), 1.25, places=3)

    def test_opting_in_writes_the_flags(self):
        out = N.launch_plan("Ultra", [card(0, 24)], 64.0, dmtp5="on", dmtp5_path="/m/D.strata")
        a = out["args"]
        self.assertEqual(a[a.index("--dmtp5") + 1], "/m/D.strata")
        for flag in ("--mtp", "--mtp-depth", "--mtp-dir"):
            self.assertNotIn(flag, a)                                   # ncx's own word is --dmtp5; the PR engine's --mtp* belongs to a GGUF
        self.assertTrue(out["dmtp5"])
        self.assertEqual(N.plan("Ultra", [8], 32, dmtp5="on")["dmtp5"], True)         # a person who asks gets it even on a small card


class LaunchPlan(unittest.TestCase):
    def test_a_start_on_a_24gb_card(self):
        out = N.launch_plan("Ultra", [card(0, 24)], 64.0, dmtp5="on", dmtp5_path="/m/D.strata", vision_path="/m/V.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--vision", "/m/V.strata", "--vision-mode", "gpu", "--dmtp5", "/m/D.strata"])
        self.assertEqual(out["mode"], "single_gpu")
        self.assertTrue(out["dmtp5"])
        self.assertEqual(out["engine"], "ncx")

    def test_q8_kv_and_a_96gb_card(self):
        out = N.launch_plan("Compact", [card(0, 96)], 128.0, kv="q8_0", dmtp5="on", dmtp5_path="/m/D.strata")
        a = out["args"]
        self.assertEqual(a, ["--ctx", str(F.DEFAULT_CONTEXT), "--dmtp5", "/m/D.strata"])
        self.assertNotIn("--kv", a)                                     # ncx has no KV flag: it plans the KV itself
        self.assertEqual(out["tier"], "vram")

    def test_unified_memory_and_no_card_have_no_gpu_flags_beyond_the_engines(self):
        out = N.launch_plan("Ultra", [], 128.0, unified=True)
        self.assertEqual(out["mode"], "single_gpu")
        self.assertEqual(out["tier"], "vram")
        self.assertNotIn("--elastic", out["args"])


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
        self.assertAlmostEqual(no_pic["experts_vram_gib"] - gpu["experts_vram_gib"], 1.62, delta=0.05)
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
