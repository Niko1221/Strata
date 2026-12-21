"""A distribution's rocBLAS (Fedora 45's 10.2) ships an RX 6000 card's kernels only for the generic target gfx10-3-generic and looks
for files with the card's own name (*gfx1030*co): every GEMM then failed with an internal error and the HIP engine stopped at its first
prompt.  rocblas_generic_libpath() makes a folder of links where the generic files also answer to the card's names and points
ROCBLAS_TENSILE_LIBPATH at it - only when the card has no files of its own and its generic target has them, never over a setting the
person made, Linux only.

    python -m pytest serve/test_rocblas_generic.py
"""
from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path

from serve import server

GENERIC = ["TensileLibrary_lazy_gfx10-3-generic.dat", "Kernels.so-000-gfx10-3-generic.hsaco",
           "TensileLibrary_Type_BS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx10-3-generic.dat",
           "TensileLibrary_Type_BS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx10-3-generic.hsaco"]
OWN_1100 = ["TensileLibrary_lazy_gfx1100.dat", "Kernels.so-000-gfx1100.hsaco",
            "TensileLibrary_Type_BS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx1100.hsaco"]


def library(d: Path, names: list[str]) -> Path:
    lib = d / "rocblas" / "library"
    lib.mkdir(parents=True)
    for n in names:
        (lib / n).write_text(n)
    return lib


@unittest.skipUnless(sys.platform.startswith("linux"), "rocBLAS's library folder and its links are a Linux matter")
class RocblasGeneric(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.cache = self.d / "cache"

    def tearDown(self):
        self.tmp.cleanup()

    def test_an_rdna2_card_gets_the_generic_kernels_under_its_names(self):
        lib = library(self.d, GENERIC + OWN_1100)
        env: dict = {}
        out = server.rocblas_generic_libpath(env, {}, archs={0: "gfx1100", 1: "gfx1030"}, lib_dir=lib, cache=self.cache)
        self.assertIsNotNone(out)
        self.assertEqual(env["ROCBLAS_TENSILE_LIBPATH"], out)
        o = Path(out)
        for n in GENERIC + OWN_1100:   # the library as it is
            self.assertEqual((o / n).read_text(), n)
        self.assertEqual((o / "TensileLibrary_lazy_gfx1030.dat").read_text(), "TensileLibrary_lazy_gfx10-3-generic.dat")
        self.assertEqual((o / "Kernels.so-000-gfx1030.hsaco").read_text(), "Kernels.so-000-gfx10-3-generic.hsaco")
        # the name rocBLAS builds from the generic .dat's code object (it appends the card's target)
        co = "TensileLibrary_Type_BS_HPA_Contraction_l_Alik_Bljk_Cijk_Dijk_fallback_gfx10-3-generic"
        self.assertEqual((o / f"{co}_gfx1030.hsaco").read_text(), f"{co}.hsaco")
        # made once: a second start reuses the folder
        env2: dict = {}
        self.assertEqual(server.rocblas_generic_libpath(env2, {}, archs={0: "gfx1030"}, lib_dir=lib, cache=self.cache), out)

    def test_a_card_with_its_own_kernels_is_left_alone(self):
        lib = library(self.d, GENERIC + OWN_1100)
        env: dict = {}
        self.assertIsNone(server.rocblas_generic_libpath(env, {}, archs={0: "gfx1100"}, lib_dir=lib, cache=self.cache))
        self.assertNotIn("ROCBLAS_TENSILE_LIBPATH", env)
        lib2 = library(self.d / "b", ["TensileLibrary_lazy_gfx1030.dat", "Kernels.so-000-gfx1030.hsaco"] + GENERIC)
        self.assertIsNone(server.rocblas_generic_libpath(env, {}, archs={0: "gfx1030"}, lib_dir=lib2, cache=self.cache))

    def test_only_the_visible_cards_count(self):
        lib = library(self.d, GENERIC + OWN_1100)
        env = {"HIP_VISIBLE_DEVICES": "0"}   # the XTX only: the RDNA2 card beside it is not the engine's
        self.assertIsNone(server.rocblas_generic_libpath(env, {}, archs={0: "gfx1100", 1: "gfx1030"}, lib_dir=lib, cache=self.cache))

    def test_a_setting_of_the_person_wins(self):
        lib = library(self.d, GENERIC)
        env = {"ROCBLAS_TENSILE_LIBPATH": "/somewhere"}
        self.assertIsNone(server.rocblas_generic_libpath(env, {}, archs={0: "gfx1030"}, lib_dir=lib, cache=self.cache))
        self.assertEqual(env["ROCBLAS_TENSILE_LIBPATH"], "/somewhere")

    def test_no_generic_kernels_no_folder(self):
        lib = library(self.d, OWN_1100)
        env: dict = {}
        self.assertIsNone(server.rocblas_generic_libpath(env, {}, archs={0: "gfx1030"}, lib_dir=lib, cache=self.cache))
        self.assertFalse(self.cache.exists())

    def test_the_generic_targets(self):
        for arch, g in (("gfx1030", "gfx10-3-generic"), ("gfx1031", "gfx10-3-generic"), ("gfx1036", "gfx10-3-generic"),
                        ("gfx1010", "gfx10-1-generic"), ("gfx1100", "gfx11-generic"), ("gfx1151", "gfx11-generic"),
                        ("gfx1201", "gfx12-generic"), ("gfx906", "gfx9-generic"), ("gfx942", None), ("nonsense", None)):
            self.assertEqual(server.rocblas_generic_target(arch), g, arch)


if __name__ == "__main__":
    unittest.main()
