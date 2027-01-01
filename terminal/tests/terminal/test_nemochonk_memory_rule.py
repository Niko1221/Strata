"""NemoChonk follows the app's "Computer use" rule exactly as Qwen4 does (owner rule 2026-12-19 03:40: "always keep full VRAM loaded and CPU RAM busy, only if the 20% option is checked you don't"):

* "Full performance" (the default): ALL video memory for experts (the engine's small driver margin only), the rest of the experts pinned in RAM, the system keeps 2 GiB.
* "Leave room for my work": a fifth of the RAM stays free (5 to 8 GiB, as the app's ramKeepGib), NO video memory held back.
* Video memory is held back ONLY by the person's own "GPU memory for other apps"; the person's own RAM reserve wins over both profiles.
ncx's own default for the pinned RAM (the free RAM less 20 GiB) is the conservative rule: a pack start always gets an explicit `--ram-gib`."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from serve import nemochonk_kind as K
from strata_control import nemochonk_family as F
from strata_control import nemochonk_fit as N

PACK = "C:/m/NemoChonk-Nano-95B-A7B-Ultra.strata"
GGUF = "C:/m/NemoChonk-Q4_K_M.gguf"
EXPERTS = N.experts_gib("Ultra")                                      # what ncx may pin at most: the experts of the build (the pack less its trunk)


def card(i, gb):
    return {"index": i, "name": f"card{i}", "compute_cap": "8.6", "vram_gb": gb}


def value(args, flag):
    return args[args.index(flag) + 1] if flag in args else None


def cfg(profile=None, **kw):
    c = {"arch": "nemochonk", "args": ["--serve", "--model", PACK, "--ctx", "32768"], "gpu": [0]}
    if profile:
        c[F.RESOURCE_PROFILE_KEY] = profile
    c.update(kw)
    return c


class Start:
    """A start of a pack with fake machine readings."""

    def __init__(self, total=64.0, avail=60.0, cards=(24.0, 24.0)):
        self.total, self.avail, self.cards = total, avail, list(cards)

    def args(self, c, mine=None, environ=None):
        old = (K._ram_now, K._card_gib)
        K._ram_now = lambda: (self.total, self.avail)
        K._card_gib = lambda i, amd=False: self.cards[i] if i < len(self.cards) else None
        try:
            c = dict(c)
            if mine:
                c["user_args"] = list(mine)
            import os
            saved = dict(os.environ)
            os.environ.pop(F.RAM_KEEP_ENV, None)
            os.environ.update(environ or {})
            try:
                return K.engine_args(c)
            finally:
                os.environ.clear()
                os.environ.update(saved)
        finally:
            K._ram_now, K._card_gib = old


class Numbers(unittest.TestCase):
    def test_the_constants_are_the_qwen4_rule(self):
        from strata_control import qwen4_family as Q
        self.assertEqual(F.RAM_RESERVE_SYSTEM_MIB, Q.RAM_RESERVE_SYSTEM_MIB)
        self.assertEqual(F.RAM_RESERVE_SYSTEM_MIB, 2048)
        self.assertEqual(F.RAM_RESERVE_WORK_FRACTION, Q.RAM_RESERVE_WORK_FRACTION)
        self.assertEqual(F.VRAM_RESERVE_WORK_MIB, Q.VRAM_RESERVE_WORK_MIB)
        self.assertEqual(F.VRAM_RESERVE_WORK_MIB, 1536)
        self.assertEqual((F.RAM_KEEP_MIN_GIB, F.RAM_KEEP_MAX_GIB), (Q.RAM_KEEP_MIN_GIB, Q.RAM_KEEP_MAX_GIB))
        self.assertEqual(F.RAM_KEEP_ENV, Q.RAM_KEEP_ENV)
        self.assertEqual(F.DEFAULT_RESOURCE_PROFILE, "performance")

    def test_the_reserve_of_each_profile(self):
        for ram in (16, 24, 31.5, 32, 48, 64, 96, 128):
            self.assertEqual(F.ram_reserve_gib("performance", ram), 2.0)
            from strata_control import qwen4_family as Q
            self.assertEqual(F.ram_reserve_gib("work", ram), float(Q.ram_keep_gib(ram)))          # the same 5..8 GiB the app's ramKeepGib gives
        self.assertEqual([F.ram_reserve_gib("work", r) for r in (16, 24, 32, 64, 128)], [5.0, 5.0, 7.0, 8.0, 8.0])
        self.assertEqual(F.ram_reserve_gib(None, 64), 2.0)                                       # no choice written: Full performance
        self.assertEqual(F.ram_reserve_gib("nonsense", 64), 2.0)
        self.assertEqual(F.ram_reserve_gib("work", None), 0.0)                                   # a fifth of an unknown RAM cannot be made

    def test_the_persons_ram_number_wins_over_both(self):
        self.assertEqual(F.ram_reserve_gib("performance", 64, 12), 12.0)
        self.assertEqual(F.ram_reserve_gib("work", 64, 1), 1.0)
        self.assertEqual(F.ram_reserve_gib("work", 64, 0), 8.0)                                  # 0 / none is "not set"

    def test_the_pinned_ram(self):
        # 60 GiB free: performance keeps 2, work keeps 8 (64 GiB machine), the person's number replaces either; never above the experts, never below 0
        self.assertEqual(F.pinned_ram_gib(47.0, 64, 60, profile="performance"), 47.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, 60, profile="performance"), 58.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, 60, profile="work"), 52.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, 60, profile="work", user_reserve_gib=20), 40.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, 60, profile="performance", user_reserve_gib=1), 59.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 16, 3, profile="work"), 0.0)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, 60, profile="performance", extra_gib=1.62), 56.38)
        self.assertEqual(F.pinned_ram_gib(100.0, 64, None, profile="performance"), 59.0)          # unknown free RAM: the total less an idle PC's use (3), less the reserve (2)

    def test_pin_budget_covers_exact_pack_experts_without_using_reserve(self):
        # #10948: exact Section 4 expert totals rounded up to 0.01 GiB when room allows (Ultra 42.22, Compact 30.72)
        self.assertEqual(F.pinned_ram_gib(N.experts_gib("Ultra"), 128, 88, profile="performance"), 42.22)
        self.assertEqual(F.pinned_ram_gib(N.experts_gib("Compact"), 128, 88, profile="performance"), 30.72)
        self.assertGreaterEqual(42.22 * N.GIB, F.EXPERT_BYTES["Ultra"])
        self.assertGreaterEqual(30.72 * N.GIB, F.EXPERT_BYTES["Compact"])
        # When free RAM minus reserve is between exact GiB and the rounded-up hundredth, never eat into the reserve
        self.assertEqual(F.pinned_ram_gib(N.experts_gib("Ultra"), 64, 44.215, profile="performance"), 42.21)
        # Launch plan and serve agree on Ultra 42.22 / Compact 30.72
        p_ultra = N.plan("Ultra", [16.0], 128.0, ram_available_gib=88.0, vision=False)
        p_compact = N.plan("Compact", [16.0], 128.0, ram_available_gib=88.0, vision=False)
        self.assertEqual(p_ultra["ram_budget_gib"], 42.22)
        self.assertEqual(p_compact["ram_budget_gib"], 30.72)

    def test_the_video_memory_cap_is_only_the_persons(self):
        self.assertIsNone(F.vram_cap_gib(24.0, None))
        self.assertIsNone(F.vram_cap_gib(24.0, 0))
        self.assertEqual(F.vram_cap_gib(24.0, 2048), 22.0)
        self.assertEqual(F.vram_cap_gib(12.0, 1536), 10.5)
        self.assertIsNone(F.vram_cap_gib(8.0, 8192))                                             # nothing would be left: not passed
        self.assertIsNone(F.vram_cap_gib(None, 2048))


class Pack(unittest.TestCase):
    def test_full_performance_takes_all_vram_and_pins_the_ram(self):
        for c in (cfg("performance"), cfg()):
            a = Start(64, 60, (24.0,)).args(c)
            self.assertAlmostEqual(float(value(a, "--ram-gib")), EXPERTS, delta=0.01)             # 58 GiB are free to pin, the experts are fewer: all of them
            self.assertNotIn("--vram-gib", a)                                                   # all video memory
            self.assertNotIn("--vram-gib1", a)

    def test_full_performance_on_a_small_ram_keeps_two_gib(self):
        a = Start(32, 28, (12.0,)).args(cfg("performance"))
        self.assertEqual(float(value(a, "--ram-gib")), 26.0)                                    # 28 free less 2
        self.assertNotIn("--vram-gib", a)

    def test_leave_room_keeps_a_fifth_ram_and_display_vram_reserve(self):
        a = Start(64, 60, (24.0,)).args(cfg("work"))
        self.assertAlmostEqual(float(value(a, "--ram-gib")), EXPERTS, delta=0.01)                 # 60 - 8 = 52: all of the experts
        self.assertEqual(float(value(a, "--vram-gib")), 23.0)                                     # > 16 GB card: 1024 MiB (1 GiB) display reserve
        self.assertNotIn("--vram-reserve-mib", a)
        a = Start(32, 28, (12.0,)).args(cfg("work"))
        self.assertEqual(float(value(a, "--ram-gib")), 21.0)                                      # 28 free less 7 (a fifth of 32, rounded up)
        self.assertEqual(float(value(a, "--vram-gib")), 10.5)                                     # <= 16 GB card: 1536 MiB (1.5 GiB) display reserve
        a = Start(24, 20, (8.0,)).args(cfg("work"))
        self.assertEqual(float(value(a, "--ram-gib")), 15.0)                                      # 20 - 5
        self.assertEqual(float(value(a, "--vram-gib")), 6.5)                                      # <= 16 GB card: 1536 MiB (1.5 GiB) display reserve

    def test_the_two_profiles_differ_in_ram_and_display_vram_reserve(self):
        perf = Start(32, 28, (12.0,)).args(cfg("performance"))
        work = Start(32, 28, (12.0,)).args(cfg("work"))
        self.assertGreater(float(value(perf, "--ram-gib")), float(value(work, "--ram-gib")))
        self.assertNotIn("--vram-gib", perf)
        self.assertEqual(float(value(work, "--vram-gib")), 10.5)
        strip = lambda a: [x for i, x in enumerate(a) if x not in ("--ram-gib", "--vram-gib") and (i == 0 or a[i - 1] not in ("--ram-gib", "--vram-gib"))]
        self.assertEqual(strip(perf), strip(work))

    def test_an_amd_card_is_read_through_the_amd_reader_not_nvml(self):
        """rc0235 boxia finding: _card_gib read NVML only, so on an AMD card the person's 'GPU memory for other apps' never became --vram-gib."""
        import types
        calls = []

        class Reader:
            def __init__(self, ok, total): self._ok, self._total = ok, total
            def ok(self): return self._ok
            def read(self): return {"mem_total": self._total}

        def fake_gpu_reader(index=0, amd=False, intel=False):
            calls.append(("gpu_reader", amd))
            return Reader(bool(amd), 20 << 30) if amd else Reader(False, 0)             # NVML has nothing on an AMD PC

        def fake_monitor_reader(index=0, amd=False, intel=False):
            calls.append(("monitor_reader", amd))
            return fake_gpu_reader(index, amd, intel)

        with mock.patch.dict(sys.modules, {"serve.telemetry": types.SimpleNamespace(gpu_reader=fake_gpu_reader, monitor_reader=fake_monitor_reader)}):
            self.assertIsNone(K._card_gib(0))
            self.assertEqual(K._card_gib(0, True), 20.0)
        old = K._ram_now
        K._ram_now = lambda: (64.0, 60.0)
        try:
            with mock.patch.dict(sys.modules, {"serve.telemetry": types.SimpleNamespace(gpu_reader=fake_gpu_reader, monitor_reader=fake_monitor_reader)}):
                c = dict(cfg("performance", vram_reserve_mib=4096, backend="hip"))
                a = K.engine_args(c)
                self.assertEqual(float(value(a, "--vram-gib")), 16.0)                      # 20 GiB card less 4 GiB
                c = dict(cfg("performance", vram_reserve_mib=4096, backend="cuda"))
                self.assertNotIn("--vram-gib", K.engine_args(c))                           # NVML only: nothing to read in this fake
        finally:
            K._ram_now = old

    def test_an_amd_apu_keeps_the_persons_number_free_of_ram_and_passes_no_vram_cap(self):
        """rc0235 (coordinator 09:4x): the gfx1151 pool path crashed with --vram-gib (ncx_main.cu:1335); on an APU the card IS the RAM, so the person's 'GPU memory for other apps'
        is kept free through --ram-gib and no --vram-gib is passed."""
        for kw in ({"gfx": "gfx1151"}, {"gpu_name": "AMD Radeon 8060S Strix Halo"}, {"unified_gb": 64}):
            plain = Start(40, 36, (24.0,)).args(cfg("performance", backend="hip", **kw))                                  # RAM short of the experts: the reserve shows in --ram-gib
            capped = Start(40, 36, (24.0,)).args(cfg("performance", backend="hip", vram_reserve_mib=4096, **kw))
            self.assertNotIn("--vram-gib", capped, kw)
            self.assertNotIn("--vram-gib", plain, kw)
            self.assertAlmostEqual(float(value(plain, "--ram-gib")) - float(value(capped, "--ram-gib")), 4.0, delta=0.01, msg=str(kw))      # 4 GiB more RAM kept free
        # a discrete AMD card keeps the cap
        discrete = Start(64, 60, (24.0,)).args(cfg("performance", backend="hip", gfx="gfx1100", vram_reserve_mib=4096))
        self.assertEqual(float(value(discrete, "--vram-gib")), 20.0)
        # the detected archs of this PC decide when the config says nothing: all APU -> guard, a discrete card in the mix -> cap
        from strata_control import qwen4_family
        with mock.patch.object(qwen4_family, "_hip_archs_detected", return_value=["gfx1151"]):
            self.assertNotIn("--vram-gib", Start(64, 60, (24.0,)).args(cfg("performance", backend="hip", vram_reserve_mib=2048)))
        with mock.patch.object(qwen4_family, "_hip_archs_detected", return_value=["gfx1151", "gfx1100"]):
            self.assertIn("--vram-gib", Start(64, 60, (24.0,)).args(cfg("performance", backend="hip", vram_reserve_mib=2048)))
        with mock.patch.object(qwen4_family, "_hip_archs_detected", return_value=[]):
            self.assertIn("--vram-gib", Start(64, 60, (24.0,)).args(cfg("performance", backend="hip", vram_reserve_mib=2048)))

    def test_the_persons_gpu_memory_number_is_the_only_vram_held_back(self):
        for profile in ("performance", "work"):
            a = Start(64, 60, (24.0, 16.0)).args(cfg(profile, vram_reserve_mib=2048))
            self.assertEqual(float(value(a, "--vram-gib")), 22.0)
        a = Start(64, 60, (24.0, 16.0)).args(cfg("performance", vram_reserve_mib=2048, gpu=[0, 1]))
        self.assertEqual(float(value(a, "--vram-gib")), 22.0)
        self.assertEqual(float(value(a, "--vram-gib1")), 14.0)                                  # the second card holds back the same number
        a = Start(64, 60, (24.0,)).args(cfg("performance"), mine=["--vram-reserve-mib", "4096"])
        self.assertEqual(float(value(a, "--vram-gib")), 20.0)
        self.assertNotIn("--vram-reserve-mib", a, "#10660: do not double-subtract reserve via both --vram-gib and --vram-reserve-mib")
        a = Start(64, 60, (24.0,)).args(cfg("performance", vram_reserve_mib=1536, ui_reserve_applied=1536))      # the app's own number is not the person's
        self.assertNotIn("--vram-gib", a)
        a = Start(64, 60, (24.0,)).args(cfg("performance", vram_reserve_mib=0))
        self.assertNotIn("--vram-gib", a)

    def test_the_persons_ram_number_wins_over_both_profiles(self):
        for profile in ("performance", "work"):
            a = Start(64, 60, (24.0,)).args(cfg(profile, env={F.RAM_KEEP_ENV: "30"}))
            self.assertEqual(float(value(a, "--ram-gib")), 30.0)                                 # 60 - 30
            a = Start(64, 60, (24.0,)).args(cfg(profile), environ={F.RAM_KEEP_ENV: "40"})
            self.assertEqual(float(value(a, "--ram-gib")), 20.0)
        a = Start(32, 28, (12.0,)).args(cfg("work", env={F.RAM_KEEP_ENV: "1"}))
        self.assertEqual(float(value(a, "--ram-gib")), 27.0)                                    # lower than the work rule: theirs

    def test_a_ram_gib_the_person_wrote_stays(self):
        a = Start(64, 60, (24.0,)).args(cfg("work", args=["--serve", "--model", PACK, "--ctx", "32768", "--ram-gib", "10"]), mine=["--ram-gib", "10"])
        self.assertEqual(a.count("--ram-gib"), 1)
        self.assertEqual(value(a, "--ram-gib"), "10")

    def test_the_launchers_ram_gib_is_replaced_at_every_start(self):
        c = cfg("performance", args=["--serve", "--model", PACK, "--ctx", "32768", "--ram-gib", "3"])
        a = Start(64, 60, (24.0,)).args(c)
        self.assertEqual(a.count("--ram-gib"), 1)
        self.assertAlmostEqual(float(value(a, "--ram-gib")), EXPERTS, delta=0.01)

    def test_the_live_free_ram_is_used_not_the_total(self):
        a = Start(64, 20, (24.0,)).args(cfg("performance"))                                      # 44 GiB are used by other programs: only 18 may be pinned
        self.assertEqual(float(value(a, "--ram-gib")), 18.0)

    def test_the_cpu_picture_reader_comes_out_of_the_ram(self):
        a = Start(32, 28, (12.0,)).args(cfg("performance", nemochonk_vision_device="cpu", nemochonk_vision_ram_gib=1.62))
        self.assertEqual(float(value(a, "--ram-gib")), 24.38)

    def test_an_unreadable_ram_adds_nothing(self):
        a = Start(0, 0, (24.0,)).args(cfg("performance"))
        self.assertNotIn("--ram-gib", a)

    def test_only_ncx_flags_are_added(self):
        a = Start(64, 60, (24.0, 24.0)).args(cfg("work", vram_reserve_mib=1024, gpu=[0, 1]))
        self.assertLessEqual({x for x in a if x.startswith("--")} - {"--serve"}, {"--model", "--ctx", "--ram-gib", "--vram-gib", "--vram-gib1", "--peer-device", "--peer-pool"})


class Others(unittest.TestCase):
    def test_a_gguf_gets_the_persons_number_in_the_pr_engines_flag_only(self):
        c = cfg("work", args=["--serve", "--model", GGUF, "--ctx", "32768"])
        a = Start().args(c)
        self.assertNotIn("--ram-gib", a)
        self.assertNotIn("--vram-gib", a)
        self.assertNotIn("--vram-reserve-gb", a)                       # the engine's own default (0.375 GiB) is its driver margin: neither profile adds to it
        c = cfg("performance", args=["--serve", "--model", GGUF, "--ctx", "32768"], vram_reserve_mib=2048)
        a = Start().args(c)
        self.assertEqual(float(value(a, "--vram-reserve-gb")), 2.0)
        self.assertNotIn("--ram-gib", a)

    def test_the_mac_engine_is_untouched(self):
        c = cfg("work", backend="metal", vram_reserve_mib=2048)
        self.assertEqual(Start().args(c), ["--model", PACK, "--ctx", "32768"])


class Plan(unittest.TestCase):
    """The words of the placement are computed from the same budgets."""

    def test_no_reserve_of_ours_is_left(self):
        for name in ("OS_RESERVE_GIB", "PINNED_RAM_ROOF", "MAC_POOL_SHARE", "UMA_SYSTEM_GIB", "EXPERT_RESERVE_GIB", "DRIVER_HEADROOM_GIB"):
            self.assertFalse(hasattr(N, name), name)
        self.assertEqual(N.SECOND_CARD_RESERVE_GIB, F.ENGINE_VRAM_MARGIN_GIB)

    def test_full_performance_places_more_than_work(self):
        perf = N.plan("Ultra", [12.0], 32.0, profile="performance", ram_available_gib=28.0)
        work = N.plan("Ultra", [12.0], 32.0, profile="work", ram_available_gib=28.0)
        self.assertGreater(perf["experts_ram_gib"], work["experts_ram_gib"])
        self.assertEqual(perf["experts_vram_gib"], work["experts_vram_gib"])                    # the card is the same: the work profile holds no video memory back
        self.assertEqual((perf["ram_reserve_gib"], work["ram_reserve_gib"]), (2.0, 7.0))
        self.assertEqual(perf["ram_budget_gib"], 26.0)                                        # 28 free less 2 (ALL-GPU dynamic elastic vision uses 0.00 GiB RAM and 0.00 GiB idle VRAM)
        self.assertEqual(work["ram_budget_gib"], 21.0)
        perf_cpu_v = N.plan("Ultra", [12.0], 32.0, profile="performance", ram_available_gib=28.0, vision_device_choice="cpu")
        self.assertEqual(perf_cpu_v["ram_budget_gib"], 24.38)                                 # explicit --vision-mode cpu still reserves the 1.62 GiB picture reader in RAM

    def test_more_memory_is_a_better_tier(self):
        order = {"nvme": 0, "hybrid": 1, "vram": 2}
        small = N.plan("Ultra", [8.0], 16.0, profile="work")
        mid = N.plan("Ultra", [24.0], 32.0, profile="work")
        big = N.plan("Ultra", [96.0], 64.0, profile="work")
        self.assertLessEqual(order[small["tier"]], order[mid["tier"]])
        self.assertLessEqual(order[mid["tier"]], order[big["tier"]])
        self.assertEqual(big["tier"], "vram")
        self.assertEqual(big["experts_vram_gib"], big["experts_gib"])

    def test_the_card_gives_all_but_the_engines_margin(self):
        p = N.plan("Ultra", [24.0], 64.0, profile="performance")
        kv_now = N.kv_gib(min(p["ctx"], N.ELASTIC_KV_INIT_CTX) if p["elastic"] else p["ctx"], p["kv"], p["dmtp5"])
        per_fixed = N.fixed_gib(1, p["dmtp5"], 24.0) + kv_now
        self.assertAlmostEqual(p["experts_vram_gib"], round(24.0 - per_fixed - F.ENGINE_VRAM_MARGIN_GIB, 2), delta=0.01)

    def test_the_persons_gpu_number_shrinks_the_card_only_then(self):
        a = N.plan("Ultra", [24.0], 64.0, profile="work")
        b = N.plan("Ultra", [24.0], 64.0, profile="work", vram_reserve_gib=2.0)
        self.assertAlmostEqual(a["experts_vram_gib"] - b["experts_vram_gib"], 2.0, delta=0.02)

    def test_a_shared_pool_is_the_free_ram_less_the_reserve(self):
        p = N.plan("Ultra", [], 128.0, unified=True, profile="performance", ram_available_gib=120.0)
        self.assertEqual(p["tier"], "vram")
        self.assertAlmostEqual(N.pool_gib(128.0, reserve_gib=2.0, available_gib=120.0), 118.0)
        self.assertAlmostEqual(N.pool_gib(128.0, True, reserve_gib=8.0), 93.0)                   # a Mac: at most 0.75 of the RAM less 3 GiB (Metal's working set and buffer limits, measured on m1002)
        self.assertAlmostEqual(N.pool_gib(64.0, True, reserve_gib=2.0, available_gib=60.0), 45.0)
        self.assertAlmostEqual(N.pool_gib(96.0, True, reserve_gib=2.0, available_gib=90.0), 69.0)
        self.assertAlmostEqual(N.pool_gib(64.0, False, reserve_gib=2.0, available_gib=60.0), 58.0)     # not a Mac: the free RAM less the reserve

    def test_a_mac_runs_ultra_from_96_gb_and_compact_from_64_gb(self):
        def row(build, ram):
            return N.plan(build, [], float(ram), ctx=131072, vision=False, dmtp5="on", unified=True, mac=True, backend="metal", ram_available_gib=ram - 6.0)
        self.assertFalse(row("Compact", 48)["fits"])
        self.assertTrue(row("Compact", 64)["fits"])
        self.assertFalse(row("Ultra", 64)["fits"])                                               # the pack alone is 98 % of a 64 GB Mac's Metal working set; the expert section is one 42 GiB Metal buffer
        self.assertTrue(row("Ultra", 96)["fits"])
        self.assertTrue(row("Ultra", 128)["fits"])
        self.assertEqual(N.recommend([], 64.0, unified=True, mac=True, backend="metal", ram_available_gib=58.0), "Compact")
        self.assertEqual(N.recommend([], 96.0, unified=True, mac=True, backend="metal", ram_available_gib=90.0), "Ultra")
        # the callers (strata_mcp.nemochonk_fit_row, setup.install_nemochonk) pass unified/mac only: the Mac rule must still apply
        self.assertEqual(N.recommend([], 64.0, unified=True, mac=True, ram_available_gib=58.0), "Compact")
        self.assertEqual(N.recommend([], 48.0, unified=True, mac=True, ram_available_gib=42.0), "Compact")
        self.assertEqual(N.recommend([], 96.0, unified=True, mac=True, ram_available_gib=90.0), "Ultra")

    def test_launch_plan_writes_the_flags(self):
        p = N.launch_plan("Ultra", [card(0, 24.0)], 64.0, profile="performance", ram_available_gib=60.0)
        self.assertAlmostEqual(float(value(p["memory_args"], "--ram-gib")), EXPERTS, delta=0.01)
        self.assertNotIn("--vram-gib", p["memory_args"])
        self.assertNotIn("--ram-gib", p["args"])                                  # the run config carries none: serve makes it at every start
        p = N.launch_plan("Compact", [card(0, 24.0), card(1, 24.0)], 64.0, profile="work", ram_available_gib=60.0, vram_reserve_mib=2048)
        self.assertEqual(float(value(p["memory_args"], "--vram-gib")), 22.0)
        self.assertEqual(float(value(p["memory_args"], "--vram-gib1")), 22.0)
        self.assertEqual(p["profile"], "work")
        # Non-peer pair (2x12 GB Compact): single-GPU pool+RAM, no --vram-gib1
        p2 = N.launch_plan("Compact", [card(0, 12.0), card(1, 12.0)], 64.0, profile="work", ram_available_gib=60.0, vram_reserve_mib=2048)
        self.assertEqual(float(value(p2["memory_args"], "--vram-gib")), 10.0)
        self.assertNotIn("--vram-gib1", p2["memory_args"])


class HostPin(unittest.TestCase):
    """The numbers the app's host mirrors (app/host/server/nemochonk.mjs, once it carries them) are the ones in this Python file."""

    def test_the_numbers_are_plain_assignments_a_host_test_can_parse(self):
        src = (ROOT / "strata_control" / "nemochonk_family.py").read_text(encoding="utf-8")
        for name, want in (("RAM_RESERVE_SYSTEM_MIB", "2048"), ("RAM_RESERVE_WORK_FRACTION", "0.2"), ("VRAM_RESERVE_WORK_MIB", "1536")):
            m = re.search(rf"^{name}\s*=\s*([0-9.]+)", src, re.M)
            self.assertIsNotNone(m, name)
            self.assertEqual(m.group(1), want)


if __name__ == "__main__":
    unittest.main()
