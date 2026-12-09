"""The elastic expert pool in the launcher's fit estimate (strata_control/inkling_fit.py).

An engine that reports "elastic_experts": true in its BUILD.json keeps the global K/V in the same VRAM pool as the experts: the K/V grows in place and takes 2 MiB chunks from the coldest
experts down to a floor (STRATA_INK_ELASTIC_MIN_EXP_MIB, 1536 MiB), so it never goes to host RAM. The plan then reads: no host K/V, fewer experts in the card at a long context, and how much of
the pool the context lent to the K/V. Any other engine is planned exactly as before. 128K stays the default context on every card (owner, 2026-12-02)."""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import inkling_fit as F
from tests.terminal.launch_support import HW_12, Home, catalog

CARD_12 = 12.0 - 0.75          # what the plan is told for a 12 GiB card (the driver and the desktop keep about 0.75 GiB)
CARD_16 = 16.0 - 0.75


def plan(build, card, ram, ctx, **kw):
    kw.setdefault("backend", "cuda")
    kw.setdefault("desktop", True)
    return F.compute(build, card, ram, ctx, **kw)


class TheFloor(unittest.TestCase):
    def test_the_default_floor_is_1536_mib_in_gb(self):
        self.assertEqual(F.ELASTIC_MIN_EXP_MIB_DEFAULT, 1536)
        self.assertAlmostEqual(F.elastic_min_exp_gb({}), 1.611, places=3)

    def test_the_environment_sets_it_in_mib(self):
        self.assertAlmostEqual(F.elastic_min_exp_gb({"STRATA_INK_ELASTIC_MIN_EXP_MIB": "4096"}), 4.295, places=3)
        self.assertEqual(F.elastic_min_exp_gb({"STRATA_INK_ELASTIC_MIN_EXP_MIB": "0"}), 0.0)

    def test_a_bad_value_keeps_the_default(self):
        for bad in ("", "x", "-5", "99999999999", "1.5"):
            self.assertAlmostEqual(F.elastic_min_exp_gb({"STRATA_INK_ELASTIC_MIN_EXP_MIB": bad}), 1.611, places=3, msg=bad)

    def test_it_reads_the_process_environment_when_none_is_given(self):
        with mock.patch.dict(os.environ, {"STRATA_INK_ELASTIC_MIN_EXP_MIB": "2048"}):
            self.assertAlmostEqual(F.elastic_min_exp_gb(), 2.147, places=3)


class TheEngineSaysSo(unittest.TestCase):
    def test_only_a_true_elastic_experts_in_the_build_record_counts(self):
        self.assertTrue(F.engine_elastic_experts(meta={"elastic_experts": True}, environ={}))
        self.assertTrue(F.engine_elastic_experts(meta={"elastic_experts": "true"}, environ={}))
        for meta in ({}, {"elastic_experts": False}, {"elastic_experts": 0}, {"elastic_experts": "no"}, {"elastic_experts": None}, {"archs": "86"}, [], "x"):
            self.assertFalse(F.engine_elastic_experts(meta=meta, environ={}), meta)

    def test_no_engine_and_no_record_is_false(self):
        self.assertFalse(F.engine_elastic_experts(None, environ={}))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(F.engine_elastic_experts(Path(tmp) / "no-such-folder" / "strata-inkling", environ={}))

    def test_the_persons_switch_to_the_static_pool_wins(self):
        self.assertFalse(F.engine_elastic_experts(meta={"elastic_experts": True}, environ={"STRATA_INK_ELASTIC_EXPERTS": "0"}))
        self.assertTrue(F.engine_elastic_experts(meta={"elastic_experts": True}, environ={"STRATA_INK_ELASTIC_EXPERTS": "1"}))

    def test_it_reads_the_build_json_beside_the_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            self.assertFalse(F.engine_elastic_experts(folder, environ={}))              # no BUILD.json yet
            (folder / "BUILD.json").write_text(json.dumps({"version": "0.2.25", "archs": "86;120"}), encoding="utf-8")
            self.assertFalse(F.engine_elastic_experts(folder, environ={}))
            (folder / "BUILD.json").write_text(json.dumps({"version": "0.2.25", "elastic_experts": True}), encoding="utf-8-sig")     # a BOM is read too
            self.assertTrue(F.engine_elastic_experts(folder, environ={}))
            self.assertTrue(F.engine_elastic_experts(str(folder), environ={}))
            exe = folder / "strata-inkling.exe"
            exe.write_bytes(b"")
            self.assertTrue(F.engine_elastic_experts(exe, environ={}))                   # the engine file: its folder's record
            (folder / "BUILD.json").write_text("{not json", encoding="utf-8")
            self.assertFalse(F.engine_elastic_experts(folder, environ={}))               # unreadable: as before


class TheEstimate(unittest.TestCase):
    def test_without_the_engine_saying_so_nothing_changes(self):
        for build in ("SQ-10", "SQ-15"):
            for ctx in (32768, 131072, 262144):
                a = plan(build, CARD_12, 64.0, ctx)
                b = plan(build, CARD_12, 64.0, ctx, elastic_experts=False)
                self.assertEqual(a, b)
                self.assertNotEqual(a["kv_offload"], "elastic")
                self.assertNotIn("elastic_lent_gb", a)

    def test_a_12_gb_card_at_128k_keeps_the_kv_in_the_card_and_lends_experts_to_it(self):
        off = plan("SQ-10", CARD_12, 64.0, 131072)
        on = plan("SQ-10", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertEqual((off["kv_offload"], off["host_kv_gb"] > 2.0), ("on", True))        # 0.2.24: the K/V in host RAM, over PCIe
        self.assertEqual((on["kv_offload"], on["host_kv_gb"]), ("elastic", 0.0))
        self.assertLess(on["vram_gb"], off["vram_gb"])                                     # the K/V took its share of the experts' room
        self.assertGreater(on["elastic_lent_gb"], 2.0)                                      # about the K/V of 128K (FP8) and the drafter's
        self.assertLess(on["elastic_lent_gb"], 3.5)
        self.assertEqual(on["ssd_gb"], 0.0)
        self.assertAlmostEqual(on["vram_gb"] + on["ram_gb"], off["vram_gb"] + off["ram_gb"], delta=0.05 + 0.0)   # the same experts, only split differently
        self.assertTrue(on["kv_fits"])

    def test_the_experts_in_ram_and_in_vram_add_up_to_the_build(self):
        on = plan("SQ-15", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertAlmostEqual(on["vram_gb"] + on["ram_gb"] + on["ssd_gb"], F.bodies_gb_for("SQ-15", "cuda"), delta=0.02)

    def test_a_16_gb_card_with_every_expert_in_the_card_has_no_host_kv_at_128k(self):
        off = plan("SQ-10", CARD_16, 32.0, 131072)
        on = plan("SQ-10", CARD_16, 32.0, 131072, elastic_experts=True)
        self.assertEqual((off["kv_offload"], off["full_vram"]), ("on", True))
        self.assertGreater(off["host_kv_gb"], 2.0)
        self.assertEqual((on["kv_offload"], on["full_vram"], on["host_kv_gb"]), ("elastic", True, 0.0))
        self.assertEqual(on["elastic_lent_gb"], 0.0)               # nothing had to be lent: the experts and the K/V both fit
        self.assertGreater(on["elastic_lendable_gb"], 5.0)         # and a lot could still be lent to a longer context

    def test_a_longer_context_lends_more(self):
        lent = [plan("SQ-15", CARD_16, 32.0, c, elastic_experts=True)["elastic_lent_gb"] for c in (32768, 131072, 262144)]
        self.assertEqual(lent, sorted(lent))
        self.assertLess(lent[0], lent[-1])
        vram = [plan("SQ-15", CARD_16, 32.0, c, elastic_experts=True)["vram_gb"] for c in (32768, 131072, 262144)]
        self.assertEqual(vram, sorted(vram, reverse=True))

    def test_a_context_that_would_cut_the_pool_below_the_floor_is_planned_as_before(self):
        # 8 GiB card: even 32K leaves less than the 1.5 GiB floor for the experts after the K/V, the engine spills the K/V to the host as it did
        a = plan("SQ-10", 8.0 - 0.75, 32.0, 131072)
        b = plan("SQ-10", 8.0 - 0.75, 32.0, 131072, elastic_experts=True)
        self.assertEqual(a, b)
        self.assertEqual(b["kv_offload"], "on")

    def test_a_higher_floor_keeps_more_experts_and_can_turn_the_pool_off_for_a_context(self):
        on = plan("SQ-10", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertEqual(on["kv_offload"], "elastic")
        with mock.patch.dict(os.environ, {"STRATA_INK_ELASTIC_MIN_EXP_MIB": "8192"}):       # more than the card can give at 128K
            hi = plan("SQ-10", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertEqual(hi, plan("SQ-10", CARD_12, 64.0, 131072))
        with mock.patch.dict(os.environ, {"STRATA_INK_ELASTIC_MIN_EXP_MIB": "3072"}):
            mid = plan("SQ-10", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertEqual(mid["kv_offload"], "elastic")
        self.assertAlmostEqual(mid["elastic_floor_gb"], 3.22, places=2)
        self.assertLess(mid["elastic_lendable_gb"], on["elastic_lendable_gb"])

    def test_the_pool_is_for_one_slot_on_one_card_with_the_kv_not_forced_to_the_host(self):
        base = plan("SQ-10", CARD_12, 64.0, 131072, elastic_experts=True)
        self.assertEqual(base["kv_offload"], "elastic")
        self.assertNotEqual(plan("SQ-10", CARD_12, 64.0, 131072, parallel=4, elastic_experts=True)["kv_offload"], "elastic")
        self.assertNotEqual(plan("SQ-10", CARD_12, 64.0, 131072, kv_offload="on", elastic_experts=True)["kv_offload"], "elastic")
        self.assertNotEqual(plan("SQ-10", CARD_12, 64.0, 131072, extra_vram_gib=12.0, elastic_experts=True)["kv_offload"], "elastic")
        for backend in ("sycl", "metal"):
            self.assertNotEqual(plan("SQ-10", CARD_12, 64.0, 131072, backend=backend, elastic_experts=True)["kv_offload"], "elastic", backend)
        self.assertEqual(plan("SQ-10", CARD_12, 64.0, 131072, kv_offload="off", elastic_experts=True)["kv_offload"], "elastic")    # "off" = K/V on the card: what it does

    def test_amd_with_hip_uses_it_when_its_engine_reports_it(self):
        off = plan("SQ-15", CARD_16, 64.0, 131072, backend="hip")
        on = plan("SQ-15", CARD_16, 64.0, 131072, backend="hip", elastic_experts=True)
        self.assertEqual(off["kv_offload"], "off")                  # the HIP plan keeps room for a 32K window and lets the pool grow, spilling to the host when full
        self.assertEqual((on["kv_offload"], on["host_kv_gb"]), ("elastic", 0.0))    # the elastic pool plans the whole 128K in the card
        self.assertLess(on["vram_gb"], off["vram_gb"])

    def test_the_card_that_holds_everything_statically_is_planned_the_old_way(self):
        # 24 GiB, SQ-10, 32K: the K/V and every expert fit with the growth margin: nothing to lend, the answer is the old one (the pool is not needed)
        a = plan("SQ-10", 24.0 - 0.75, 64.0, 32768)
        b = plan("SQ-10", 24.0 - 0.75, 64.0, 32768, elastic_experts=True)
        self.assertEqual(a, b)

    def test_the_planner_entry_points_pass_it_on(self):
        on = F.place("SQ-10", CARD_12, 64.0, False, 131072, False, backend="cuda", desktop=True, elastic_experts=True)
        self.assertEqual(on["kv_offload"], "elastic")
        self.assertEqual(F.place("SQ-10", CARD_12, 64.0, False, 131072, False, backend="cuda", desktop=True)["kv_offload"], "on")
        rec = F.recommend(CARD_12, 64.0, False, 131072, False, backend="cuda", desktop=True, elastic_experts=True)
        self.assertEqual(rec["placement"]["kv_offload"], "elastic")
        rows = F.rows(CARD_12, 64.0, False, 131072, False, backend="cuda", desktop=True, elastic_experts=True)
        self.assertTrue(any(r["placement"]["kv_offload"] == "elastic" for r in rows))
        self.assertTrue(F.fits("SQ-10", CARD_12, 64.0, False, 131072, False, backend="cuda", desktop=True, elastic_experts=True))

    def test_the_longest_context_never_shrinks_with_the_pool(self):
        for card, ram in ((CARD_12, 64.0), (CARD_16, 32.0)):
            off = F.max_context("SQ-10", card, ram, False, backend="cuda", desktop=True)
            on = F.max_context("SQ-10", card, ram, False, backend="cuda", desktop=True, elastic_experts=True)
            self.assertGreaterEqual(on, off)


class The128KDefaultStays(unittest.TestCase):
    def test_128k_is_the_default_on_every_card_with_or_without_the_pool(self):
        for card, ram in ((8.0 - 0.75, 32.0), (CARD_12, 64.0), (CARD_16, 32.0), (24.0 - 0.75, 64.0)):
            for build in ("SQ-10", "SQ-15"):
                for el in (False, True):
                    d = F.default_context(build, card, ram, False, backend="cuda", desktop=True, elastic_experts=el)
                    self.assertEqual((d["context"], d["stepped"]), (131072, False), (card, build, el))
        self.assertEqual(F.DEFAULT_CONTEXT, 131072)

    def test_a_context_the_person_names_is_never_changed_or_refused_by_the_pool(self):
        for ctx in (65536, 131072, 262144, 524288):
            c = F.context_check("SQ-10", ctx, CARD_12, 64.0, False, backend="cuda", desktop=True, elastic_experts=True)
            self.assertFalse(c["refuse"], ctx)

    def test_the_launcher_asks_the_installed_engine(self):
        with Home():
            cat = catalog(HW_12)
            with tempfile.TemporaryDirectory() as tmp:
                folder = Path(tmp)
                (folder / "BUILD.json").write_text(json.dumps({"elastic_experts": True}), encoding="utf-8")
                seen = []
                real = F.default_context

                def spy(*a, **k):
                    seen.append(bool(k.get("elastic_experts")))
                    return real(*a, **k)

                with mock.patch.object(type(cat), "installed_engine_root", return_value=str(folder)), mock.patch.object(F, "default_context", spy):
                    d = cat.inkling_context("SQ-10", HW_12)
                self.assertEqual(d["context"], 131072)
                self.assertEqual(seen, [True])
                seen.clear()
                with mock.patch.object(type(cat), "installed_engine_root", return_value=None), mock.patch.object(F, "default_context", spy):
                    d = cat.inkling_context("SQ-10", HW_12)
                self.assertEqual(d["context"], 131072)
                self.assertEqual(seen, [False])


if __name__ == "__main__":
    unittest.main()
