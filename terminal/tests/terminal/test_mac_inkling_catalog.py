"""The Mac catalog's Inkling-2-Mini entry (Task 6).

The app's Mac model list comes from tools/strata_mcp.py's _mac_model_table, not from
mac_fit.APP_FAMILIES: Inkling must be offered there onDarwin with the three Strata
packs, and a 16 GB Mac must be pointed at SQ-10 by inkling_fit.recommend(). The
install still goes through setup.py's existing mac_inkling_setup -> install_inkling2;
nothing here downloads, installs or changes the app UI.

    cd terminal && PYTHONPATH=. python3 -m unittest discover -s tests/terminal -p 'test_mac_inkling_catalog.py' -v
"""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
for p in (str(ROOT), str(ROOT / "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)

import setup  # noqa: E402
import strata_mcp as M  # noqa: E402
from strata_control import inkling_family as F  # noqa: E402
from strata_control import inkling_fit as T  # noqa: E402
from strata_control import mac_fit  # noqa: E402

SQ10_DL_GB = round((10_471_526_400 + 636_551_168 + 551_600_700) / 1e9, 1)  # model + Vision + DFlash 2
BASE_SIZE_KEYS = {"model", "about", "download_gb", "experimental", "images", "ram_needed_gb",
                  "experts_gb", "mem_total", "memory_gb", "fit_gb", "on_this_pc", "installed", "id"}


class MacInklingCatalog(unittest.TestCase):
    """A simulated Apple Silicon Mac; no sysctl, download or install is run."""

    def hw(self, ram: float):
        s = M.Strata(ROOT)
        info = {"chip": "Apple M4", "ram_gb": float(ram), "macos": "27.2", "arm64": True,
                "clt": "x", "perf_cores": 4}
        with mock.patch.object(M.sys, "platform", "darwin"), \
                mock.patch.object(mac_fit, "mac_info", return_value=info):
            hw = s._hardware()
        return s, hw

    def inkling_row(self, table: list) -> dict:
        families = [f for f in table if f["family"] == F.FAMILY]
        self.assertEqual(len(families), 1, "one Inkling family in the Mac catalog")
        return families[0]

    def test_mac_catalog_lists_the_three_strata_builds_with_the_app_size_shape(self):
        # Break caught: _mac_model_table has no separate Mac Inkling family (or lists GGUF builds too).
        s, hw = self.hw(16)
        fam = self.inkling_row(s.model_table(hw))
        self.assertEqual(fam["title"], "Inkling-2-Mini")
        self.assertEqual([x["model"] for x in fam["sizes"]], ["SQ-10", "SQ-15", "SQ-20"])
        by = {x["model"]: x for x in fam["sizes"]}
        for model, size in by.items():
            self.assertTrue(BASE_SIZE_KEYS <= set(size), model)
            self.assertIsNone(size["gpu_options"], model)
            self.assertEqual(size["id"], f"inkling-2-mini-{model.lower()}")
            self.assertTrue(size["images"], model)
            self.assertEqual(size["memory_gb"], T.BUILDS[model]["footprint_gb"])
            self.assertEqual(size["fit_gb"], T.BUILDS[model]["footprint_gb"])
        self.assertEqual(by["SQ-10"]["download_gb"], SQ10_DL_GB)
        self.assertEqual(by["SQ-10"]["experts_gb"], T.BUILDS["SQ-10"]["bodies_gb"])
        self.assertEqual(by["SQ-10"]["ram_needed_gb"], 11)       # ceil of the 10.47 GB footprint

    def test_sq10_is_the_recommended_fit_on_16gb_unified_memory(self):
        # Break caught: the Inkling rows say nothing about inkling_fit's own 16 GB pick, or say the big builds fit.
        s, hw = self.hw(16)
        by = {x["model"]: x for x in self.inkling_row(s.model_table(hw))["sizes"]}
        self.assertTrue(by["SQ-10"]["inkling"]["recommended"])
        self.assertFalse(by["SQ-15"]["inkling"]["recommended"])
        self.assertFalse(by["SQ-20"]["inkling"]["recommended"])
        self.assertEqual(by["SQ-10"]["inkling"]["mode"], "full_vram")
        self.assertEqual(by["SQ-10"]["on_this_pc"], "fits")
        self.assertEqual(by["SQ-20"]["on_this_pc"], "may run slower")
        self.assertTrue(by["SQ-10"]["inkling"]["unified"])
        self.assertEqual(by["SQ-10"]["inkling"]["context"], 32768)

    def test_16gb_mac_recommendation_follows_inkling_fit(self):
        # Break caught: _mac_recommend falls back to a streaming Qwen Q2_0 on a 16 GB Mac.
        s, hw = self.hw(16)
        with mock.patch.object(T, "recommend", wraps=T.recommend) as pick:
            rec = s.recommend(hw)
        self.assertEqual(pick.call_args.args[1], 16.0)
        self.assertTrue(pick.call_args.kwargs.get("unified"))
        self.assertEqual((rec["family"], rec["model"], rec["backend"]),
                         ("inkling-2-mini", "SQ-10", "metal"))
        self.assertEqual((rec["context"], rec["download_gb"]), (32768, SQ10_DL_GB))
        self.assertIn("--family inkling-2-mini --model SQ-10", rec["setup_command"])
        self.assertTrue(any("drafter" in n for n in rec.get("notes", [])))

    def test_larger_and_smaller_macs_keep_the_existing_recommendation(self):
        # Break caught: the small-machine path leaks into 32 GB or 8 GB Macs.
        s, hw = self.hw(32)
        self.assertEqual(s.recommend(hw)["family"], "qwen")
        s, hw = self.hw(8)
        self.assertIsNone(s.recommend(hw)["model"])

    def test_inkling_stays_out_of_the_qwen_app_families(self):
        # Break caught: someone added Inkling to APP_FAMILIES, routing it to mac_control_setup.
        self.assertEqual(mac_fit.APP_FAMILIES, ("qwen", "unsloth", "gyro"))
        self.assertNotIn(F.FAMILY, mac_fit.all_families())

    def test_recommended_install_plans_and_dispatches_to_inkling_not_qwen(self):
        # Break caught: the 16 GB Mac recommendation installs Qwen, or setup routes Inkling to CONTROL/repack.
        s, hw = self.hw(16)
        s.hardware = lambda fresh=False: hw
        s.disk_free = lambda p: 1000.0
        plan, args = M.Tools(s).install_plan(None, None, None, "no", None, None, None, None, "auto", None, None)
        self.assertEqual((plan["family"], plan["model"]), ("inkling-2-mini", "SQ-10"))
        self.assertEqual(args[:6], ["--yes", "--no-start", "--family", "inkling-2-mini", "--model", "SQ-10"])
        for flag in ("--kv", "--gpu", "--gpus", "--low-ram", "--backend"):
            self.assertNotIn(flag, args)
        self.assertEqual(plan["recommended_for_this_pc"]["model"], "SQ-10")

        with mock.patch.object(sys, "argv", ["setup.py", "--yes", "--family", "inkling-2-mini", "--model", "SQ-10"]), \
                mock.patch.object(setup.sys, "platform", "darwin"), \
                mock.patch.object(setup, "CONTROL", True), \
                mock.patch.object(setup, "move_over_old_layout"), \
                mock.patch.object(setup, "mac_inkling_setup", return_value=0) as ink, \
                mock.patch.object(setup, "mac_control_setup", side_effect=AssertionError("the Qwen Mac setup was used")), \
                mock.patch.object(setup, "mac_hy4_setup", side_effect=AssertionError("the Hy4 Mac setup was used")), \
                mock.patch.object(setup, "mac_setup", side_effect=AssertionError("the source setup was used")), \
                contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(setup.main(), 0)
        ink.assert_called_once_with(mock.ANY)   # the Inkling size reaches mac_inkling_setup

        a = SimpleNamespace(family=F.FAMILY, model="SQ-10", models_dir=None, port=None, check=False)
        info = {"chip": "Apple M4", "ram_gb": 16.0, "macos": "27.2", "arm64": True}
        other = ("iq_pack", "mac_control_setup", "install_hy4_flash", "metal_repack", "own_path_setup")
        install = mock.Mock(return_value=0)
        patches = [mock.patch.object(setup, "install_inkling2", install)]
        patches += [mock.patch.object(setup, n, create=True, side_effect=AssertionError(n)) for n in other]
        patches += [mock.patch.object(mac_fit, "mac_info", return_value=info),
                    mock.patch.object(mac_fit, "mac_problems", return_value=[]),
                    mock.patch.object(setup, "data_folder_for", return_value=(ROOT / "Strata-data", [])),
                    mock.patch.object(setup, "free_gb", return_value=1000.0),
                    mock.patch.object(setup, "say"), mock.patch.object(setup, "step"),
                    mock.patch.object(setup, "ok"), mock.patch.object(setup, "warn"),
                    mock.patch.object(setup, "fail")]
        for p in patches:
            p.start()
        try:
            self.assertEqual(setup.mac_inkling_setup(a), 0)
        finally:
            for p in reversed(patches):
                p.stop()
        install.assert_called_once()
        self.assertEqual(install.call_args.args[1], F.FAMILY)
        self.assertEqual(install.call_args.args[2]["unified_gb"], 16.0)


if __name__ == "__main__":
    unittest.main()
