"""Tests for setup.py's AMD card detection on a mocked KFD topology (/sys/class/kfd + /sys/class/drm): the arch
names from gfx_target_version, the CPU node skipped, HIP numbering, product names, which cards are supported and
which TheRock index each family installs from.  No GPU, no ROCm, no downloads.

    python -m unittest tools.test_setup_amd
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import setup  # noqa: E402


def fake_sysfs(root: Path, nodes: list) -> None:
    """nodes: (gfx_target_version, simd_count, render_minor, product_name or None, vram_bytes)"""
    for i, (ver, simd, minor, name, vram) in enumerate(nodes):
        n = root / "class/kfd/kfd/topology/nodes" / str(i)
        n.mkdir(parents=True)
        (n / "properties").write_text(f"cpu_cores_count {0 if simd else 12}\nsimd_count {simd}\n"
                                      f"gfx_target_version {ver}\ndrm_render_minor {minor}\n")
        if simd:
            d = root / f"class/drm/renderD{minor}/device"
            d.mkdir(parents=True)
            (d / "mem_info_vram_total").write_text(str(vram))
            if name is not None:
                (d / "product_name").write_text(name + "\n")


class KfdDetection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.win = setup.WIN
        setup.WIN = False

    def tearDown(self):
        setup.WIN = self.win
        self.tmp.cleanup()

    def test_every_family(self):
        fake_sysfs(self.root, [
            (0, 0, 0, None, 0),                                   # the CPU node: skipped
            (110001, 120, 128, "", 16 << 30),                     # gfx1101 without a product name
            (120000, 64, 129, None, 16 << 30),                    # gfx1200, no product_name file
            (120001, 128, 130, "AMD Radeon AI PRO R9700", 32 << 30),
            (110002, 64, 131, None, 8 << 30),                     # gfx1102: supported, unvalidated (#938)
            (100306, 4, 132, None, 512 << 20),                    # an integrated gfx1036: listed, not supported
            (110000, 192, 133, "Radeon RX 7900 XTX", 24 << 30),
        ])
        g = setup.amd_gpus(str(self.root))
        self.assertEqual([x["arch"] for x in g], ["gfx1101", "gfx1200", "gfx1201", "gfx1102", "gfx1036", "gfx1100"])
        self.assertEqual([x["index"] for x in g], [0, 1, 2, 3, 4, 5])          # HIP numbers: GPU nodes only
        self.assertEqual(g[0]["name"], setup.AMD_NAMES["gfx1101"])
        self.assertEqual(g[1]["name"], setup.AMD_NAMES["gfx1200"])
        self.assertEqual(g[2]["name"], "AMD Radeon AI PRO R9700")
        self.assertEqual(g[3]["name"], setup.AMD_NAMES["gfx1102"])
        self.assertAlmostEqual(g[2]["vram_gb"], 32.0)
        ok = [x["arch"] for x in g if setup.amd_problem(x) is None]
        self.assertEqual(ok, ["gfx1101", "gfx1200", "gfx1201", "gfx1102", "gfx1100"])
        self.assertIn("gfx1036", setup.amd_problem(g[4]))

    def test_no_kfd(self):
        self.assertEqual(setup.amd_gpus(str(self.root)), [])

    def two_cards_in_a_container(self, nodes_passed: list[int]) -> list[dict]:
        """An RX 7900 XTX (renderD128) and an RX 6900 XT (renderD129) in the host's topology; a container gets only `nodes_passed`."""
        fake_sysfs(self.root / "sys", [
            (0, 0, 0, None, 0),
            (110000, 192, 128, "Radeon RX 7900 XTX", 24 << 30),
            (100300, 160, 129, "AMD Radeon RX 6900 XT", 16 << 30),
        ])
        (self.root / "dev/dri").mkdir(parents=True)
        for minor in nodes_passed:
            (self.root / f"dev/dri/renderD{minor}").touch()
        return setup.amd_gpus(str(self.root / "sys"), dev=str(self.root / "dev"))

    def test_a_card_whose_render_node_is_missing_is_left_out(self):
        # an LXC on the 2026-12-20 rig: /sys showed both cards, /dev/dri held renderD128 only, and launch offered the RX 6900 XT
        g = self.two_cards_in_a_container([128])
        self.assertEqual([(x["arch"], x["index"]) for x in g], [("gfx1100", 0)])

    def test_a_card_left_out_keeps_the_numbers_of_the_cards_after_it(self):
        g = self.two_cards_in_a_container([129])
        self.assertEqual([(x["arch"], x["index"]) for x in g], [("gfx1030", 1)])        # HIP's number of that node, as --gpu 1 names it

    def test_every_card_with_its_node(self):
        g = self.two_cards_in_a_container([128, 129])
        self.assertEqual([(x["arch"], x["index"]) for x in g], [("gfx1100", 0), ("gfx1030", 1)])

    def test_no_dri_folder_leaves_every_card_in(self):
        fake_sysfs(self.root / "sys", [(110000, 192, 128, None, 24 << 30), (100300, 160, 129, None, 16 << 30)])
        (self.root / "dev").mkdir()
        g = setup.amd_gpus(str(self.root / "sys"), dev=str(self.root / "dev"))
        self.assertEqual([x["index"] for x in g], [0, 1])

    def test_rocm_index_per_family(self):
        # gfx906 (Instinct MI50 / MI60 / Radeon VII) is the one supported arch without wheels: it runs from a source
        # build on a system ROCm 6.x, not driven by setup (docs/AMD_HIP.md, the gfx906 section)
        for arch in setup.AMD_ARCHS:
            if arch == "gfx906":
                continue
            self.assertIn(arch, setup.ROCM_INDEXES)
        self.assertNotIn("gfx906", setup.ROCM_INDEXES)
        self.assertIsNone(setup.amd_problem({"arch": "gfx906"}))
        self.assertTrue(setup.ROCM_INDEXES["gfx1101"].endswith("/gfx110X-dgpu/"))
        self.assertTrue(setup.ROCM_INDEXES["gfx1200"].endswith("/gfx120X-all/"))
        self.assertEqual(setup.ROCM_INDEXES["gfx1101"], setup.ROCM_INDEXES["gfx1100"])
        self.assertEqual(setup.ROCM_INDEXES["gfx1200"], setup.ROCM_INDEXES["gfx1201"])
        # #524: the RX 6700 XT (gfx1031) takes the RDNA2 wheels, as the RX 6800 / 6900 (gfx1030)
        self.assertEqual(setup.ROCM_INDEXES["gfx1031"], setup.ROCM_INDEXES["gfx1030"])
        self.assertIsNone(setup.amd_problem({"arch": "gfx1031"}))
        # #1375: the RX 6600 / 6600 XT / 6650 XT (gfx1032) takes the same RDNA2 wheels and dp4a path as gfx1030/gfx1031
        self.assertEqual(setup.ROCM_INDEXES["gfx1032"], setup.ROCM_INDEXES["gfx1030"])
        self.assertIsNone(setup.amd_problem({"arch": "gfx1032"}))


class Rx6000Detection(KfdDetection):
    """0.2.2: the RX 6000 engine package (gfx1030 / gfx1031). Setup names the cards, says the package is built and not tested on a real
    RX 6000 card, and says it for these two architectures only."""

    def test_rx6000_cards_by_gfx_target_version(self):
        fake_sysfs(self.root, [
            (100300, 80, 128, "AMD Radeon RX 6900 XT", 16 << 30),     # gfx1030
            (100301, 40, 129, None, 12 << 30),                        # gfx1031 (RX 6700 XT), no product name
            (100302, 28, 130, None, 8 << 30),                         # gfx1032 (RX 6600): in the package from 0.2.16 (#5174)
        ])
        g = setup.amd_gpus(str(self.root))
        self.assertEqual([x["arch"] for x in g], ["gfx1030", "gfx1031", "gfx1032"])
        self.assertEqual(g[1]["name"], setup.AMD_NAMES["gfx1031"])
        self.assertEqual([setup.is_rdna2(x) for x in g], [True, True, True])
        self.assertIsNone(setup.amd_problem(g[0]))
        self.assertIsNone(setup.amd_problem(g[1]))

    def test_the_note_is_for_gfx103x_only(self):
        for arch in ("gfx1030", "gfx1031", "gfx1032", "gfx1030:sramecc-:xnack-"):
            lines = setup.rdna2_notes({"arch": arch})
            self.assertEqual(len(lines), 1, arch)
            self.assertIn("built, not tested on a real RX 6000 card", lines[0])
            self.assertIn(arch.split(":")[0], lines[0])
        for arch in ("gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201", "gfx1151", "gfx1034", "gfx103", "gfx10300", "", None):
            self.assertEqual(setup.rdna2_notes({"arch": arch}), [], arch)
        self.assertEqual(setup.rdna2_notes(None), [])
        self.assertFalse(setup.is_rdna2({"arch": "gfx1030x"}))

    def test_windows_ids_and_names(self):
        for device, arch in ((0x73BF, "gfx1030"), (0x73AF, "gfx1030"), (0x73A5, "gfx1030"), (0x73DF, "gfx1031")):
            self.assertEqual(setup.win_amd_arch(device, ""), arch)
        self.assertEqual(setup.win_amd_arch(None, "AMD Radeon RX 6900 XT"), "gfx1030")
        self.assertEqual(setup.win_amd_arch(0x744C, "AMD Radeon RX 7900 XTX"), "gfx1100")      # an RX 7000 card is not RDNA2


class GpuLists(unittest.TestCase):
    """--gpus with AMD cards: every chosen card must be supported; the first is the main one."""
    AMD = [{"index": 0, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"},
           {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"},
           {"index": 2, "name": "AMD Radeon (gfx1036)", "vram_gb": 0.5, "arch": "gfx1036"},
           {"index": 3, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 24.0, "arch": "gfx1100"}]

    def setUp(self):
        self.say = setup.say
        setup.say = lambda *a, **k: None

    def tearDown(self):
        setup.say = self.say

    def test_list_in_order(self):
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("1,0", self.AMD)], [1, 0])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus(" 0, 3 ", self.AMD)], [0, 3])

    def test_all_is_every_supported_card_most_vram_first(self):
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", self.AMD)], [1, 3, 0])

    def test_all_leaves_out_the_apu_beside_two_cards(self):
        """Strix Halo beside two discrete cards: "all" is the two cards (the APU shares the RAM and draws the desktop); with ONE card it is both
        (two are needed for a split) and a number list still takes the APU as asked."""
        apu = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 64.0, "arch": "gfx1151", "uma": True}
        r9700 = {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"}
        r9070 = {"index": 2, "name": "AMD Radeon RX 9070 XT", "vram_gb": 16.0, "arch": "gfx1201"}
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", [apu, r9700, r9070])], [1, 2])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("all", [apu, r9700])], [1, 0])
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("0,1", [apu, r9700, r9070])], [0, 1])

    def test_an_unused_apu_with_a_big_carve_out_is_said(self):
        apu = {"index": 0, "name": "AMD Radeon 8060S", "vram_gb": 96.0, "arch": "gfx1151", "uma": True, "dedicated_gb": 64.0}
        r9700 = {"index": 1, "name": "AMD Radeon AI PRO R9700", "vram_gb": 32.0, "arch": "gfx1201"}
        out = setup.unused_apu_notes([r9700], [apu, r9700], 62.0)
        self.assertEqual(len(out), 1)
        self.assertTrue(out[0].startswith("!") and "64 GB" in out[0] and "62 GB" in out[0])
        self.assertEqual(setup.unused_apu_notes([apu, r9700], [apu, r9700], 62.0), [])            # in the run: not "unused"
        self.assertEqual(setup.unused_apu_notes([r9700], [dict(apu, dedicated_gb=2.0), r9700], 120.0), [])   # a small carve-out: nothing to say
        self.assertEqual(setup.unused_apu_notes([r9700], [r9700], 120.0), [])

    def test_refusals(self):
        for text in ("1,2", "1,7", "1", "1,1", "x,y"):
            with self.assertRaises(SystemExit, msg=text):
                setup.amd_parse_gpus(text, self.AMD)

    def test_wheels_hold_one_family(self):
        with tempfile.TemporaryDirectory() as d:        # no system ROCm there: the wheels would be needed
            old = setup.os.environ.get("ROCM_PATH")
            setup.os.environ["ROCM_PATH"] = d
            try:
                with self.assertRaises(SystemExit):
                    setup.rocm_root(["gfx1100", "gfx1201"])
            finally:
                if old is None:
                    del setup.os.environ["ROCM_PATH"]
                else:
                    setup.os.environ["ROCM_PATH"] = old

    def test_runtime_only_system_rocm_falls_back_to_the_wheels(self):
        """#446: a system ROCm 7 with hipcc and libhipblas but no HIP development files (no hip-lang CMake package, no
        hip_runtime.h) is not used for the build: a warning says what is missing and the wheels path follows (here
        it stops at the two-family check, which only the wheels path makes); with the files it is used as before."""
        said = []
        setup.say = lambda msg="": said.append(msg)          # tearDown puts the real one back
        with tempfile.TemporaryDirectory() as d:
            sysroot = Path(d)
            for rel, text in (("bin/hipcc", ""), ("lib/libhipblas.so.3", ""),
                              ("include/rocm-core/rocm_version.h",
                               "#define ROCM_VERSION_MAJOR 7\n#define ROCM_VERSION_MINOR 14\n")):
                (sysroot / rel).parent.mkdir(parents=True, exist_ok=True)
                (sysroot / rel).write_text(text)
            with mock.patch.dict(setup.os.environ, {"ROCM_PATH": d}):
                with self.assertRaises(SystemExit):
                    setup.rocm_root(["gfx1100", "gfx1201"])
                self.assertIn(f"the ROCm in {sysroot} has no HIP development files (lib/cmake/hip-lang/hip-lang-"
                              "config.cmake, include/hip/hip_runtime.h): using AMD's wheels", "\n".join(said))
                self.assertIn("two GPU families", "\n".join(said))
                for lib in ("lib64", "lib"):                 # either place CMake looks
                    with self.subTest(lib=lib):
                        cfg = sysroot / lib / "cmake/hip-lang/hip-lang-config.cmake"
                        cfg.parent.mkdir(parents=True, exist_ok=True)
                        cfg.write_text("")
                        said.clear()
                        with self.assertRaises(SystemExit):
                            setup.rocm_root(["gfx1100", "gfx1201"])
                        self.assertIn("(include/hip/hip_runtime.h)", "\n".join(said))
                        (sysroot / "include/hip").mkdir(parents=True, exist_ok=True)
                        (sysroot / "include/hip/hip_runtime.h").write_text("")
                        self.assertEqual(setup.rocm_root(["gfx1100", "gfx1201"]), (sysroot, [str(sysroot / "lib")]))
                        cfg.unlink()
                        (sysroot / "include/hip/hip_runtime.h").unlink()

    def test_build_for_every_arch(self):
        """build_engine_hip compiles for the set of the chosen cards' archs and records it in BUILD.json."""
        calls = {}
        saved = {k: getattr(setup, k) for k in ("ROOT", "rocm_root", "cmake_build", "source_hash", "source_version",
                                                "ok", "shutil")}
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)

            def fake_build(src, bdir, target, defs, vcvars, bat):
                calls["defs"] = defs
                (bdir).mkdir(parents=True, exist_ok=True)
                (bdir / setup.EXE).write_text("engine")

            class Sh:
                which = staticmethod(lambda name: "/usr/bin/" + name)
                copy2 = staticmethod(lambda a, b: Path(b).write_text(Path(a).read_text()))
            setup.ROOT, setup.cmake_build, setup.ok, setup.shutil = root, fake_build, lambda *a: None, Sh
            setup.source_hash, setup.source_version = (lambda *a: "h"), (lambda: "0.1.31")
            setup.rocm_root = lambda archs: (calls.setdefault("archs", archs) and root, [str(root / "lib")])
            try:
                setup.build_engine_hip({"arch": "gfx1201", "archs": ["gfx1201", "gfx1100", "gfx1201"]}, root)
                self.assertEqual(calls["archs"], ["gfx1100", "gfx1201"])
                self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1100;gfx1201", calls["defs"])
                import json
                self.assertEqual(json.loads((root / "engine" / "BUILD.json").read_text())["archs"],
                                 ["gfx1100", "gfx1201"])
                calls.clear()                            # one of those cards alone: already built, no compile
                setup.build_engine_hip({"arch": "gfx1100"}, root)
                self.assertNotIn("defs", calls)
                setup.build_engine_hip({"arch": "gfx1101"}, root)   # another arch: compiled again
                self.assertIn("-DCMAKE_HIP_ARCHITECTURES=gfx1101", calls["defs"])
            finally:
                for k, v in saved.items():
                    setattr(setup, k, v)


class WindowsDetection(unittest.TestCase):
    """Windows: the AMD cards from the display adapters (mocked Win32_VideoController rows and display-class registry
    values), the HIP runtime's numbering from `strata-device --list-devices`, and the card setup chose matched to its
    HIP ordinal (#325: an integrated Radeon is HIP's device 0)."""
    ADAPTERS = [  # Win32_VideoController: name, PNPDeviceID, AdapterRAM (32-bit: at most 4 GB)
        {"name": "NVIDIA GeForce RTX 5070", "pnp": r"PCI\VEN_10DE&DEV_2F04&SUBSYS_1234&REV_A1\4&1", "ram": 4293918720},
        {"name": "AMD Radeon RX 9070 XT", "pnp": r"PCI\VEN_1002&DEV_7550&SUBSYS_0E3B1002&REV_C0\6&2", "ram": 4293918720},
        {"name": "AMD Radeon(TM) Graphics", "pnp": r"PCI\VEN_1002&DEV_164E&SUBSYS_88771043&REV_C1\4&3", "ram": 536870912},
        {"name": "AMD Radeon RX 7800 XT", "pnp": r"PCI\VEN_1002&DEV_7499&SUBSYS_0000&REV_C8\6&4", "ram": 4293918720},
    ]
    REGISTRY = [  # the display class's driver instances: 64-bit VRAM size (as int, or as bytes)
        {"DriverDesc": "NVIDIA GeForce RTX 5070", "MatchingDeviceId": r"PCI\VEN_10DE&DEV_2F04",
         "HardwareInformation.qwMemorySize": 12 << 30},
        {"DriverDesc": "AMD Radeon RX 6600", "MatchingDeviceId": r"PCI\VEN_1002&DEV_73FF",     # a removed card (gfx1032 by its id, #5174)
         "HardwareInformation.qwMemorySize": 8 << 30},
        {"DriverDesc": "AMD Radeon RX 9070 XT", "MatchingDeviceId": r"PCI\VEN_1002&DEV_7550&REV_C0",
         "HardwareInformation.qwMemorySize": (16 << 30).to_bytes(8, "little"), "DriverVersion": "32.0.21013.1000"},
        {"DriverDesc": "AMD Radeon(TM) Graphics", "MatchingDeviceId": r"PCI\VEN_1002&DEV_164E&REV_C1",
         "HardwareInformation.qwMemorySize": 512 << 20},
        {"DriverDesc": "AMD Radeon RX 7800 XT", "MatchingDeviceId": r"PCI\VEN_1002&DEV_7499",
         "HardwareInformation.qwMemorySize": 16 << 30},
    ]
    LIST = ("device 0: AMD Radeon(TM) Graphics\n  arch gfx1036, 28.1 GiB, wave32\n"
            "  cannot run: GPU 0 (AMD Radeon(TM) Graphics, gfx1036) is not an architecture this Strata engine was "
            "compiled for (gfx1100,gfx1101,gfx1102,gfx1200,gfx1201,gfx1030); ...\n"
            "device 1: AMD Radeon RX 9070 XT\n  arch gfx1201, 15.9 GiB, wave32\n"
            "device 2: AMD Radeon RX 7800 XT\n  arch gfx1101, 16.0 GiB, wave32\n")

    def test_adapters(self):
        g = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        self.assertEqual([x["name"] for x in g], ["AMD Radeon RX 9070 XT", "AMD Radeon(TM) Graphics",
                                                  "AMD Radeon RX 7800 XT"])     # AMD only, present only, in order
        self.assertEqual([x["index"] for x in g], [0, 1, 2])
        self.assertEqual(g[0]["arch"], "gfx1201")                               # by PCI device id
        self.assertEqual(g[2]["arch"], "gfx1101")                               # an unlisted id: by its name
        self.assertTrue(g[1]["arch"].startswith("unknown"))                     # the iGPU: listed, not supported
        self.assertAlmostEqual(g[0]["vram_gb"], 16.0)                           # the registry's 64-bit size
        self.assertEqual(g[0]["driver"], "32.0.21013.1000")
        self.assertEqual([setup.amd_problem(x) is None for x in g], [True, False, True])

    def test_stale_driver_instance_without_a_size_does_not_hide_vram(self):
        """#6801: a driver upgrade leaves an older display-class key for the same card (same PCI id and name) with no
        qwMemorySize.  It came first, was taken, and the plan counted WMI's 4 GB on a 16 GB RX 6800."""
        adapters = [{"name": "AMD Radeon RX 6800", "pnp": r"PCI\VEN_1002&DEV_73BF&SUBSYS_1&REV_C3\6&1", "ram": 4293918720,
                     "driver": "32.0.21045.29003"}]
        stale = {"DriverDesc": "AMD Radeon RX 6800", "MatchingDeviceId": r"PCI\VEN_1002&DEV_73BF&REV_C3",
                 "DriverVersion": "32.0.21041.1000"}
        older = {"DriverDesc": "AMD Radeon RX 6800", "MatchingDeviceId": r"PCI\VEN_1002&DEV_73BF&REV_C3",
                 "HardwareInformation.qwMemorySize": 8 << 30, "DriverVersion": "32.0.21043.7012"}
        live = {"DriverDesc": "AMD Radeon RX 6800", "MatchingDeviceId": r"PCI\VEN_1002&DEV_73BF&REV_C3",
                "HardwareInformation.qwMemorySize": 17163091968, "DriverVersion": "32.0.21045.29003"}
        ghost = {"DriverDesc": "AMD FirePro W5100", "MatchingDeviceId": r"PCI\VEN_1002&DEV_6649",
                 "HardwareInformation.qwMemorySize": 4 << 30}
        g = setup.amd_gpus_windows(adapters, [ghost, stale, older, live])
        self.assertEqual(len(g), 1)
        self.assertAlmostEqual(g[0]["vram_gb"], 15.98, places=1)          # the installed driver's key, not the stale 0002 and not 4 GB
        self.assertEqual(g[0]["driver"], "32.0.21045.29003")
        g = setup.amd_gpus_windows(adapters, [stale])                     # nothing with a size at all: WMI's figure, as before
        self.assertAlmostEqual(g[0]["vram_gb"], 4293918720 / 2 ** 30)
        adapters[0]["driver"] = ""                                        # no driver version from WMI: a key with a size still wins
        g = setup.amd_gpus_windows(adapters, [stale, live])
        self.assertAlmostEqual(g[0]["vram_gb"], 15.98, places=1)

    def test_rx_6800m_is_gfx1031(self):
        """#881: PCI 73DF (RX 6700 XT / 6750 XT / 6800M) is gfx1031, not an unknown id."""
        self.assertEqual(setup.win_amd_arch(0x73DF, "AMD Radeon RX 6800M"), "gfx1031")
        self.assertIsNone(setup.amd_problem({"arch": "gfx1031"}))

    def test_cpu_vision_build_uses_the_visual_studio_environment(self):
        """#881: build_vision_cpu on Windows hands cmake_build the vcvars file and a real .bat name (it passed None and
        an empty name before)."""
        calls = []
        with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "WIN", True),                 mock.patch.object(setup, "find_vcvars", return_value=Path("C:/vs/vcvars64.bat")),                 mock.patch.object(setup, "cmake_build", lambda *a: calls.append(a)),                 mock.patch.object(setup, "ROOT", Path(d)), mock.patch.object(setup.shutil, "copy2"):
            eng = Path(d) / "engine"
            eng.mkdir()
            setup.build_vision_cpu(eng, eng / "BUILD.json", {}, Path("llama"), "src1")
        self.assertEqual(calls[0][4], Path("C:/vs/vcvars64.bat"))
        self.assertTrue(calls[0][5].endswith(".bat"))

    def test_registry_alone(self):
        """No WMI answer: the registry's own list (which can hold a removed card)."""
        g = setup.amd_gpus_windows([], self.REGISTRY)
        self.assertEqual([x["arch"] for x in g if not x["arch"].startswith("unknown")], ["gfx1032", "gfx1201", "gfx1101"])

    def test_arch_names(self):
        for name, arch in (("AMD Radeon RX 9070 GRE", "gfx1201"), ("AMD Radeon AI PRO R9700", "gfx1201"),
                           ("AMD Radeon RX 9060 XT", "gfx1200"), ("AMD Radeon RX 7900 GRE", "gfx1100"),
                           ("AMD Radeon PRO W7800", "gfx1100"), ("AMD Radeon RX 7700 XT", "gfx1101"),
                           ("AMD Radeon RX 7600", "gfx1102"), ("AMD Radeon RX 6950 XT", "gfx1030"),
                           ("AMD Radeon RX 6800M", ""), ("AMD Radeon RX 6650 XT", "gfx1032"), ("AMD Radeon 780M Graphics", "gfx1103"), ("AMD Radeon RX 7700S", "")):
            self.assertEqual(setup.win_amd_arch(None, name), arch, name)
        self.assertEqual(setup.win_amd_arch(0x744C, "whatever"), "gfx1100")

    def test_list_devices(self):
        h = setup.hip_devices(text=self.LIST)
        self.assertEqual([(x["index"], x["arch"]) for x in h], [(0, "gfx1036"), (1, "gfx1201"), (2, "gfx1101")])
        self.assertAlmostEqual(h[1]["vram_gb"], 15.9)
        self.assertIn("not an architecture", h[0]["cannot_run"])
        self.assertIsNotNone(setup.amd_problem(h[0]))
        self.assertIsNone(setup.amd_problem(h[1]))
        cannot = setup.hip_devices(text="device 0: AMD Radeon RX 9070 XT\n  arch gfx1201, 15.9 GiB, wave32\n"
                                        "  cannot run: GPU 0 runs wave64\n")
        self.assertEqual(setup.amd_problem(cannot[0]), "GPU 0 runs wave64")   # the engine's own check counts
        self.assertEqual(setup.hip_devices(text="(no GPU device)\n"), [])

    def test_the_card_by_its_hip_ordinal(self):
        """#325: setup's GPU 0 (the 9070 XT, display order) is HIP's device 1 behind the iGPU."""
        listed = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        hip = setup.hip_devices(text=self.LIST)
        self.assertEqual(setup.hip_match(listed[0], listed, hip)["index"], 1)
        self.assertEqual(setup.hip_match(listed[2], listed, hip)["index"], 2)
        two = [{"index": 0, "arch": "gfx1201"}, {"index": 1, "arch": "gfx1201"}]   # two of a kind: by rank
        self.assertEqual(setup.hip_match(two[1], two, [{"index": 0, "arch": "gfx1036"}, {"index": 1, "arch": "gfx1201"},
                                                       {"index": 2, "arch": "gfx1201"}])["index"], 2)
        self.assertIsNone(setup.hip_match({"index": 0, "arch": "gfx1100"}, [{"index": 0, "arch": "gfx1100"}], hip))

    def test_hip_card(self):
        listed = setup.amd_gpus_windows(self.ADAPTERS, self.REGISTRY)
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: setup_hip(self.LIST)), \
                mock.patch.object(setup, "ok", lambda *a: None):
            g = setup.hip_card(Path("engine"), listed[0], listed)
        self.assertEqual((g["index"], g["count"], g["arch"], g["vram_gb"]), (1, 3, "gfx1201", 15.9))
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: []), \
                mock.patch.object(setup, "say", lambda *a, **k: None), self.assertRaises(SystemExit):
            setup.hip_card(Path("engine"), listed[0], listed)          # no AMD driver: stops before the download
        with mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: setup_hip(self.LIST)[:1]), \
                mock.patch.object(setup, "say", lambda *a, **k: None), self.assertRaises(SystemExit):
            setup.hip_card(Path("engine"), listed[0], listed)          # HIP does not list the card

    def test_windows_dispatch(self):
        """amd_gpus() on Windows: HIP's numbering once the HIP engine answers, the display adapters before."""
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: None), \
                mock.patch.object(setup, "amd_gpus_windows", lambda adapters=None, registry=None: ["display"]):
            self.assertEqual(setup.amd_gpus(), ["display"])
        with mock.patch.object(setup, "WIN", True), \
                mock.patch.object(setup, "hip_devices", lambda probe=None, text=None: ["hip"]), \
                mock.patch.object(setup, "amd_gpus_windows", lambda adapters=None, registry=None: ["display"]):
            self.assertEqual(setup.amd_gpus(), ["hip"])

    def test_probe_in_the_component_folder(self):
        """#3418: the app keeps the engine in the component folder, not in control/engine; the cards must be numbered by the
        HIP runtime there too (an iGPU on ordinal 0 made the display-order "GPU 0" the wrong card)."""
        from strata_control import engine_component as EC
        name = "strata-device.exe" if setup.WIN else "strata-device"
        with tempfile.TemporaryDirectory() as d:
            root, comp = Path(d) / "control", Path(d) / "components" / "0.2-hip"
            root.mkdir()
            comp.mkdir(parents=True)
            (comp / name).write_text("x")
            (comp / "engine-component.json").write_text('{"backend": "hip"}')      # no BUILD.json in this package
            found = mock.Mock(root=comp)
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(EC, "resolve", return_value=found) as res:
                self.assertEqual(setup.hip_probe_path(), comp / name)
                self.assertEqual(res.call_args.kwargs["backend"], "hip")
                ran = mock.Mock(returncode=0, stdout=self.LIST)
                with mock.patch.object(setup.subprocess, "run", return_value=ran) as run, \
                        mock.patch.object(setup, "hip_runtime_beside_exe", lambda *a: None):
                    cards = setup.hip_devices()
                self.assertEqual(run.call_args.args[0][0], str(comp / name))
                self.assertEqual([c["index"] for c in cards], [0, 1, 2])
            (root / "engine").mkdir()
            (root / "engine" / name).write_text("x")
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(EC, "resolve", side_effect=AssertionError):
                self.assertEqual(setup.hip_probe_path(), root / "engine" / name)    # a checkout's own engine wins
            with mock.patch.object(setup, "ROOT", Path(d) / "none"), \
                    mock.patch.object(EC, "resolve", side_effect=EC.EngineMissing("none")):
                self.assertFalse(setup.hip_probe_path().exists())                  # no engine anywhere: no probe

    def test_no_hip_engine_no_probe(self):
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            (eng / "strata-device.exe").write_text("x")
            (eng / "BUILD.json").write_text('{"backend": "cuda"}')     # an NVIDIA engine is never asked
            self.assertIsNone(setup.hip_devices(eng / "strata-device.exe"))

    def test_probe_ignores_a_visible_devices_env(self):
        """A HIP_VISIBLE_DEVICES left in the environment - a config's cards, or one set by hand once and never
        removed - must not compact what setup sees: the probe runs with it cleared, so the runtime's full
        numbering comes back and a saved split like "0,2" still names the cards it named when it was saved."""
        import os
        import subprocess
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            (eng / "strata-device.exe").write_text("x")
            (eng / "BUILD.json").write_text('{"backend": "hip"}')
            seen = {}

            def fake_run(cmd, **kw):
                seen["env"] = kw.get("env")
                return subprocess.CompletedProcess(cmd, 0, stdout=self.LIST, stderr="")
            with mock.patch.dict(os.environ, {"HIP_VISIBLE_DEVICES": "0,2"}), \
                    mock.patch.object(setup.subprocess, "run", fake_run), \
                    mock.patch.object(setup, "hip_runtime_beside_exe", lambda *a: None), \
                    mock.patch.object(setup, "hip_lib_dirs", lambda *a: []):
                h = setup.hip_devices(eng / "strata-device.exe")
            self.assertNotIn("HIP_VISIBLE_DEVICES", seen["env"])
            self.assertEqual([x["index"] for x in h], [0, 1, 2])       # the full list, not the filtered pair

    def test_prebuilt_hip_zip(self):
        """get_prebuilt_hip: a published zip (here a local folder) is unpacked into engine/; one without code for the
        card, or older than the first Windows HIP release, is refused."""
        import json
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pub = root / "pub"
            pub.mkdir()

            def publish(meta):
                with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                    z.writestr(setup.EXE, "engine")       # #975: "strata" on Linux
                    z.writestr("strata-device.exe", "probe")
                    z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                    z.writestr("BUILD.json", json.dumps(meta))
            ver = ".".join(map(str, setup.WIN_HIP_MIN_ENGINE))
            good = {"source": "prebuilt", "backend": "hip", "version": ver, "archs": ["gfx1100", "gfx1201"],
                    "lib_dirs": ["rocm/bin"]}
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda *a: None), mock.patch.object(setup, "warn", lambda *a: None):
                publish({**good, "archs": ["gfx1100"]})
                self.assertIsNone(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}))
                publish({**good, "version": "0.1.30"})
                self.assertIsNone(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}))
                publish(good)
                eng = setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"})
                self.assertEqual(eng, root / "engine")
                self.assertTrue((eng / "rocm" / "bin" / "amdhip64_7.dll").exists())
                self.assertEqual(setup.hip_lib_dirs(eng), [eng / "rocm" / "bin"])
                (pub / setup.WIN_HIP_ASSET).unlink()           # installed: kept, nothing downloaded again
                self.assertEqual(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1201"}), eng)

    def test_prebuilt_hip_zip_split_across_families(self):
        """A split spanning card families (gfx1030 + gfx1201: a 6800 XT beside an R9700) is refused an engine that
        carries only one family (the zip and the feed each ship one family): the split needs ONE engine with code
        for every card in it, so setup says so and points at build_windows.bat with both families in STRATA_HIP_ARCHS."""
        import json
        import zipfile
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pub = root / "pub"
            pub.mkdir()

            def publish(meta):
                with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                    z.writestr(setup.EXE, "engine")
                    z.writestr("strata-device.exe", "probe")
                    z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                    z.writestr("BUILD.json", json.dumps(meta))
            ver = ".".join(map(str, setup.WIN_HIP_MIN_ENGINE))
            good = {"source": "prebuilt", "backend": "hip", "version": ver, "archs": ["gfx1200", "gfx1201"],
                    "lib_dirs": ["rocm/bin"]}
            split = {"arch": "gfx1201", "archs": ["gfx1030", "gfx1201"]}     # main card gfx1201, split spans both families
            warns = []
            with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None), \
                    mock.patch.object(setup, "ok", lambda *a: None), mock.patch.object(setup, "warn", warns.append):
                publish(good)
                self.assertIsNone(setup.get_prebuilt_hip(str(pub) + "/", split))    # one family: refused, named
                self.assertIn("gfx1030", " ".join(warns))
                publish({**good, "archs": ["gfx1030", "gfx1031", "gfx1200", "gfx1201"]})
                eng = setup.get_prebuilt_hip(str(pub) + "/", split)                # a self-build with both: accepted
                self.assertEqual(eng, root / "engine")

    def test_parse_gpus_permissive_for_a_prebuilt_run(self):
        """A run that brings its own engine (--prebuilt) is not stopped in the card check by the INSTALLED engine's
        "not an architecture" verdict on a supported card (step 4 replaces that engine); without --prebuilt the
        verdict stands, and an unsupported arch is never permissive."""
        cards = [{"index": 0, "name": "AMD Radeon RX 6800 XT", "arch": "gfx1030", "vram_gb": 16.0,
                  "cannot_run": "GPU 0 (AMD Radeon RX 6800 XT, gfx1030) is not an architecture this Strata engine "
                                "was compiled for (gfx1200,gfx1201)"},
                 {"index": 1, "name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 32.0}]
        self.assertEqual([g["index"] for g in setup.amd_parse_gpus("1,0", cards, permissive=True)], [1, 0])
        with self.assertRaises(SystemExit):
            setup.amd_parse_gpus("1,0", cards)                                      # without --prebuilt: the old verdict stands

    def test_only_a_named_prebuilt_bring_its_own_engine(self):
        """The relaxed card check is opt-in: --prebuilt left at its default (or absent) keeps the strict verdict, only
        a folder or URL the person named means "this run brings its own engine" (a plain start must not be told a
        card its installed engine cannot run is fine)."""
        import types
        self.assertFalse(setup.own_engine(types.SimpleNamespace(prebuilt=setup.PREBUILT_URL)))
        self.assertFalse(setup.own_engine(types.SimpleNamespace(prebuilt=None)))
        self.assertFalse(setup.own_engine(types.SimpleNamespace()))
        self.assertTrue(setup.own_engine(types.SimpleNamespace(prebuilt="D:/my-engine")))

    def test_previous_amd_split_stops_at_the_newest_config(self):
        """The newest config that names cards decides: a kept split stays (setup used to write one card back over it),
        and a one-card newest config keeps one card - setting up another model never inherits an older model's split."""
        import json
        import tempfile
        from pathlib import Path
        cards = [{"index": 0, "name": "AMD Radeon RX 6800 XT", "arch": "gfx1030", "vram_gb": 16.0},
                 {"index": 1, "name": "AMD Radeon AI PRO R9700", "arch": "gfx1201", "vram_gb": 32.0}]
        old_configs, old_problem = setup.installed_configs, setup.amd_problem
        try:
            setup.amd_problem = lambda g: None
            with tempfile.TemporaryDirectory() as td:
                root = Path(td)

                def cfg(name, gpu):
                    p = root / name
                    p.write_text(json.dumps({"gpu": gpu}), encoding="utf-8")
                    return p

                newest_split, older_split = cfg("new.json", [1, 0]), cfg("old.json", "0,1")
                setup.installed_configs = lambda: [newest_split, older_split]
                self.assertEqual([g["index"] for g in setup.previous_amd_split(cards)], [1, 0])
                newest_one = cfg("newest.json", 1)                    # one card named: stop here, do not reach back
                setup.installed_configs = lambda: [newest_one, older_split]
                self.assertEqual(setup.previous_amd_split(cards), [])
                newest_dead = cfg("dead.json", [1, 5])                # newest split names a card that is no longer here: stop here too
                setup.installed_configs = lambda: [newest_dead, older_split]
                self.assertEqual(setup.previous_amd_split(cards), [])  # the older model's pair must not be reached back to
                newest_sick = cfg("sick.json", "1,0")                 # both cards here, one cannot run: same stop
                setup.amd_problem = lambda g: "driver too old" if g["index"] == 0 else None
                setup.installed_configs = lambda: [newest_sick, older_split]
                self.assertEqual(setup.previous_amd_split(cards), [])
                setup.amd_problem = lambda g: None
                newest_dup = cfg("dup.json", [0, 0])                  # a broken split naming the same card twice is no split
                setup.installed_configs = lambda: [newest_dup, older_split]
                self.assertEqual(setup.previous_amd_split(cards), [])
                setup.installed_configs = lambda: []                  # nothing installed yet
                self.assertEqual(setup.previous_amd_split(cards), [])
        finally:
            setup.installed_configs, setup.amd_problem = old_configs, old_problem

    def test_split_archs_forms(self):
        """Every card of the split, from the list main() writes or the string form arch_names tolerates; empty when
        nothing is known, which is the rule used elsewhere: a build naming no architecture covers."""
        self.assertEqual(setup.split_archs({"arch": "gfx1201", "archs": ["gfx1030", "gfx1201"]}), {"gfx1030", "gfx1201"})
        self.assertEqual(setup.split_archs({"arch": "gfx1201"}), {"gfx1201"})
        self.assertEqual(setup.split_archs({"arch": "gfx1201", "archs": "gfx1030;gfx1201"}), {"gfx1030", "gfx1201"})
        self.assertEqual(setup.split_archs({}), set())

    def test_feed_package_is_checked_before_it_lands_in_engine(self):
        """A one-family feed package must not become the installed engine of a split that spans two families:
        engine_from_feed checks the component BEFORE copying, so engine/ never holds an engine whose card probe
        would veto the second card on the next run."""
        import json
        import subprocess
        import types
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            comp = root / "comp"
            comp.mkdir()
            (comp / "BUILD.json").write_text(json.dumps({"version": "0.1.55", "backend": "hip",
                                                          "archs": ["gfx1200", "gfx1201"]}), encoding="utf-8")
            out = json.dumps({"ok": True, "results": []})
            warns = []
            split = {"arch": "gfx1201", "archs": ["gfx1030", "gfx1201"]}
            with mock.patch.object(setup.acquisition, "require", lambda *a: None), \
                    mock.patch.object(setup, "home", lambda: root), \
                    mock.patch.object(setup.subprocess, "run",
                                      lambda *a, **k: subprocess.CompletedProcess(a[0], 0, stdout=out, stderr="")), \
                    mock.patch("strata_control.engine_component.resolve",
                               lambda *a, **k: types.SimpleNamespace(root=comp)), \
                    mock.patch.object(setup, "warn", warns.append), \
                    mock.patch.object(setup, "say", lambda *a, **k: None):
                self.assertIsNone(setup.engine_from_feed(root / "engine", gpu=split))
            self.assertFalse((root / "engine").exists())                            # nothing installed
            self.assertIn("gfx1030", " ".join(warns))

    def test_prebuilt_hip_zip_archs_as_list_or_string(self):
        """#3810 review: gfx names are names, not numbers - an installed ready-made engine is recognised (no download again) and a zip
        is accepted whether BUILD.json writes archs as a list or as the ';'-separated string."""
        import json
        import zipfile
        for archs in (["gfx1100", "gfx1151"], "gfx1100;gfx1151"):
            with tempfile.TemporaryDirectory() as d:
                root = Path(d)
                pub = root / "pub"
                pub.mkdir()
                ver = ".".join(map(str, setup.WIN_HIP_MIN_ENGINE))
                meta = {"source": "prebuilt", "backend": "hip", "version": ver, "archs": archs, "lib_dirs": ["rocm/bin"]}
                with zipfile.ZipFile(pub / setup.WIN_HIP_ASSET, "w") as z:
                    z.writestr(setup.EXE, "engine")
                    z.writestr("strata-device.exe", "probe")
                    z.writestr("rocm/bin/amdhip64_7.dll", "dll")
                    z.writestr("BUILD.json", json.dumps(meta))
                with mock.patch.object(setup, "ROOT", root), mock.patch.object(setup, "say", lambda *a, **k: None),                         mock.patch.object(setup, "ok", lambda *a: None), mock.patch.object(setup, "warn", lambda *a: None):
                    eng = setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1151"})
                    self.assertEqual(eng, root / "engine", archs)
                    (pub / setup.WIN_HIP_ASSET).unlink()           # installed: recognised, nothing downloaded again
                    self.assertEqual(setup.get_prebuilt_hip(str(pub) + "/", {"arch": "gfx1151"}), eng, archs)
                    self.assertEqual(setup.engine_archs_hip(), ["gfx1100", "gfx1151"], archs)


_HIP_DEVICES = setup.hip_devices                      # the real parser, for the tests that mock setup.hip_devices


def setup_hip(text):
    return _HIP_DEVICES(text=text)


class CalibrationKey(unittest.TestCase):
    """#566: a calibration is saved and found again per PC and model (hardware_key).  A HIP config's cards are AMD's,
    in HIP's numbering - nvidia-smi named them "?" (or another card with that number) before - and setup reuses a
    saved calibration on Linux HIP.  The NVIDIA key and the settings file's format are unchanged."""
    AMD = [{"index": 0, "name": "AMD Radeon RX 7900 XTX", "vram_gb": 23.98, "arch": "gfx1100"},
           {"index": 1, "name": "AMD Radeon RX 7900 XT", "vram_gb": 19.98, "arch": "gfx1100"},
           {"index": 2, "name": "AMD Radeon (gfx1201)", "vram_gb": 15.92, "arch": "gfx1201"},
           {"index": 3, "name": "AMD Radeon (gfx1036)", "vram_gb": 0.5, "arch": "gfx1036"}]

    def setUp(self):
        self.patches = [mock.patch.object(setup, "amd_gpus", lambda *a, **k: [dict(g) for g in self.AMD]),
                        mock.patch.object(setup, "cpu_info", lambda: ("AMD Ryzen 9 7950X", 16)),
                        mock.patch.object(setup, "ram_gb", lambda: 63.6)]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()

    @staticmethod
    def cfg(gpu, backend="hip", ctx="32768"):
        c = {"model_name": "qwen3.8-flash-next-iq3_xxs", "args": ["--max-context", ctx, "--kv", "int8"], "gpu": gpu}
        if backend:
            c["backend"] = backend
        return c

    def test_hip_key_names_the_amd_card_and_its_arch(self):
        def no_nvidia(*a, **k):                     # a HIP config never asks nvidia-smi (a PC with both kinds)
            raise AssertionError("gpu_info called for a HIP config")
        with mock.patch.object(setup, "gpu_info", no_nvidia):
            self.assertEqual(setup.hardware_key(self.cfg(0)),
                             "AMD Radeon RX 7900 XTX (gfx1100)|24GB|AMD Ryzen 9 7950X|64GB|qwen3.8-flash-next-iq3_xxs|"
                             "32768|text")
            # the arch is not repeated when the name already holds it (no product name in sysfs)
            self.assertTrue(setup.hardware_key(self.cfg(2)).startswith("AMD Radeon (gfx1201)|16GB|"))

    def test_two_cards_of_one_arch_are_two_keys(self):
        keys = {setup.hardware_key(self.cfg(i)) for i in (0, 1, 2)}
        self.assertEqual(len(keys), 3)

    def test_a_split_names_every_card(self):
        self.assertTrue(setup.hardware_key(self.cfg([1, 0])).startswith(
            "AMD Radeon RX 7900 XT (gfx1100) + AMD Radeon RX 7900 XTX (gfx1100)|44GB|"))

    def test_no_gpu_in_the_config_is_the_supported_card_with_the_most_vram(self):
        self.assertTrue(setup.hardware_key(self.cfg(None)).startswith("AMD Radeon RX 7900 XTX (gfx1100)|24GB|"))

    def test_a_card_that_is_gone_is_unknown(self):
        self.assertTrue(setup.hardware_key(self.cfg(7)).startswith("?|0GB|"))

    def test_nvidia_key_unchanged(self):
        def amd(*a, **k):
            raise AssertionError("amd_gpus called for an NVIDIA config")
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            self.assertEqual(setup.hardware_key(self.cfg(0, backend=None)),
                             "NVIDIA GeForce RTX 5070|12GB|AMD Ryzen 9 7950X|64GB|qwen3.8-flash-next-iq3_xxs|32768|text")
            self.assertEqual(setup.hardware_key(self.cfg([0, 1], backend="cuda")),
                             "NVIDIA GeForce RTX 5070 + NVIDIA GeForce RTX 5070|24GB|AMD Ryzen 9 7950X|64GB|"
                             "qwen3.8-flash-next-iq3_xxs|32768|text")

    def test_nvidia_string_dual_keys_like_the_list(self):
        """A dual config's string "0,1" keys like [0, 1] (calibrate died with "there is no GPU 0,1")."""
        def amd(*a, **k):
            raise AssertionError("amd_gpus called for an NVIDIA config")
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            self.assertEqual(setup.hardware_key(self.cfg("0,1", backend="cuda")),
                             setup.hardware_key(self.cfg([0, 1], backend="cuda")))
            self.assertEqual(setup.gpu_sel("0,1"), [0, 1])
            self.assertEqual(setup.gpu_sel("0"), [0])
        asked = []
        with mock.patch.object(setup, "amd_gpus", amd), \
                mock.patch.object(setup, "gpu_info", lambda i=None: asked.append(i) or {"name": "NVIDIA GeForce RTX 5070", "vram_gb": 11.94}):
            setup.hardware_key(self.cfg(1, backend="cuda"))      # a single card given as a number still asks for that card
            self.assertEqual(asked, [1])

    def test_setup_reuses_a_saved_calibration_on_linux_hip(self):
        cfg = self.cfg(1)
        saved = {"settings": {"pcie_frac": 0.0}, "tok_s": 40.1, "date": "2026-10-03"}
        other = {"settings": {"pcie_frac": 0.5}, "tok_s": 50.0, "date": "2026-10-02"}
        store = {"calibration": {setup.hardware_key(cfg): saved, setup.hardware_key(self.cfg(0)): other}}
        with mock.patch.object(setup, "load_settings", lambda: store):
            with mock.patch.object(setup, "WIN", False):
                self.assertEqual(setup.setup_calibration(cfg, hip=True), saved)       # its own card's, not the XTX's
                self.assertIsNone(setup.setup_calibration(self.cfg(2), hip=True))     # never tuned on that card
            with mock.patch.object(setup, "WIN", True):
                self.assertIsNone(setup.setup_calibration(cfg, hip=True))             # Windows HIP: defaults for now


class HipVisionWish(unittest.TestCase):
    """AMD pictures are on by default, on Linux and Windows: the wish is "gpu" (hip_reader() settles it against the readers the
    engine folder carries: the HIP one, else the CPU one), "cpu" when asked for, "none" for no."""

    def test_wish(self):
        for win in (True, False):
            with mock.patch.object(setup, "WIN", win):
                self.assertEqual(setup.hip_vision(None), "gpu")
                self.assertEqual(setup.hip_vision("yes"), "gpu")
                self.assertEqual(setup.hip_vision("gpu"), "gpu")
                self.assertEqual(setup.hip_vision("cpu"), "cpu")
                self.assertEqual(setup.hip_vision("no"), "none")
                self.assertEqual(setup.hip_vision("none"), "none")
                # owner decision 2026-10-18: nothing asked / yes = the CPU reader under 24 GB, the GPU reader from 24 GB; gpu / cpu are kept
                self.assertEqual(setup.hip_vision(None, 16.0), "cpu")
                self.assertEqual(setup.hip_vision("yes", 16.0), "cpu")
                self.assertEqual(setup.hip_vision("yes", 23.9), "gpu")
                self.assertEqual(setup.hip_vision(None, 32.0), "gpu")
                self.assertEqual(setup.hip_vision("gpu", 16.0), "gpu")
                self.assertEqual(setup.hip_vision("cpu", 32.0), "cpu")

    def test_reader_settled_against_the_engine_folder(self):
        for win, suffix in ((False, ""), (True, ".exe")):
            with tempfile.TemporaryDirectory() as d, mock.patch.object(setup, "WIN", win),                     mock.patch.object(setup, "warn", lambda *a: None):
                eng = Path(d)
                (eng / ("strata-vision" + suffix)).write_bytes(b"x")
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})[0], "cpu")        # no HIP reader: the CPU one
                (eng / ("strata-vision-hip" + suffix)).write_bytes(b"x")
                mode, r = setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})
                self.assertEqual((mode, r.exe.name, r.cpu_exe.name),
                                 ("gpu", "strata-vision-hip" + suffix, "strata-vision" + suffix))
                (eng / "BUILD.json").write_text('{"vision_archs": ["gfx1100"]}')
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1201"})[0], "cpu")        # the card is not in its build
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1100"})[0], "gpu")
                self.assertEqual(setup.hip_reader(eng, "cpu", {"arch": "gfx1100"})[0], "cpu")
                (eng / ("strata-vision" + suffix)).unlink()
                (eng / ("strata-vision-hip" + suffix)).unlink()
                self.assertEqual(setup.hip_reader(eng, "gpu", {"arch": "gfx1100"})[0], "none")


class HipRuntimeBesideExe(unittest.TestCase):
    """#468 #461: the bundled HIP runtime (and amd_comgr) goes next to strata.exe, so an AMD driver's System32 copy is
    not found first; rocBLAS and the rest stay in rocm/bin."""

    def test_copies_only_the_runtime(self):
        import json
        with tempfile.TemporaryDirectory() as d:
            eng = Path(d)
            rb = eng / "rocm" / "bin"
            rb.mkdir(parents=True)
            (eng / "BUILD.json").write_text(json.dumps({"backend": "hip", "lib_dirs": ["rocm/bin"]}))
            for n, data in (("amdhip64_7.dll", b"hip-3686"), ("amd_comgr.dll", b"comgr"), ("rocblas.dll", b"blas")):
                (rb / n).write_bytes(data)
            setup.hip_runtime_beside_exe(eng)
            self.assertEqual((eng / "amdhip64_7.dll").read_bytes(), b"hip-3686")
            self.assertEqual((eng / "amd_comgr.dll").read_bytes(), b"comgr")
            self.assertFalse((eng / "rocblas.dll").exists())          # finds its kernels relative to rocm/bin
            (rb / "amdhip64_7.dll").write_bytes(b"hip-3690-newer")    # a newer zip: replaced on the next start
            setup.hip_runtime_beside_exe(eng)
            self.assertEqual((eng / "amdhip64_7.dll").read_bytes(), b"hip-3690-newer")

    def test_no_rocm_bin_is_a_no_op(self):
        with tempfile.TemporaryDirectory() as d:
            setup.hip_runtime_beside_exe(Path(d))                   # no BUILD.json (a CUDA or Linux engine)
            self.assertEqual(list(Path(d).iterdir()), [])


class DeviceAccess(unittest.TestCase):
    """Linux AMD: /dev/kfd and the render nodes must be openable by the user; setup warns, never refuses."""

    def dev(self, d, kfd=True, nodes=("renderD128",)):
        root = Path(d)
        (root / "dri").mkdir()
        if kfd:
            (root / "kfd").write_text("")
        for n in nodes:
            (root / "dri" / n).write_text("")
        return str(root)

    def test_accessible_is_silent(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(setup.amd_device_access_problem(self.dev(d), access=lambda p, m: True))

    def test_no_kfd_is_not_this_problem(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(setup.amd_device_access_problem(self.dev(d, kfd=False), access=lambda p, m: False))

    def test_kfd_denied_names_the_fix(self):
        with tempfile.TemporaryDirectory() as d:
            msg = setup.amd_device_access_problem(self.dev(d), access=lambda p, m: not p.endswith("kfd"))
            self.assertIn("kfd", msg)
            self.assertNotIn("renderD128", msg)
            self.assertIn("sudo usermod -aG render,video $USER", msg)
            self.assertIn("log out and in", msg)

    def test_render_node_denied(self):
        with tempfile.TemporaryDirectory() as d:
            msg = setup.amd_device_access_problem(self.dev(d), access=lambda p, m: "renderD" not in p)
            self.assertIn("renderD128", msg)
            self.assertNotIn("/kfd", msg)

    def test_engine_names_the_permission_not_another_program(self):
        src = (Path(setup.__file__).resolve().parent.parent / "engine" / "src/program/generate.cpp").read_text(encoding="utf-8")
        i = src.index("cannot open /dev/kfd")
        guard = src[src.rindex("#if", 0, i):i]
        self.assertIn("cudaGetDeviceCount", guard)
        self.assertIn('access("/dev/kfd", R_OK | W_OK)', guard)
        self.assertIn("STRATA_USE_HIP", guard)               # CUDA builds keep the "another program" text
        self.assertIn("another program (or an engine that is still exiting)", src)


class EngineLaunchEnv(unittest.TestCase):
    """#2372: every engine program setup runs gets the ready-made HIP engine's rocm/bin on PATH, or Windows shows a
    "hipblas.dll not found" dialog per DLL and `strata --families` prints nothing (setup then said the engine does
    not run Qwen3.6)."""

    def engine(self, tmp: Path) -> Path:
        eng = tmp / "engine"
        (eng / "rocm" / "bin").mkdir(parents=True)
        (eng / "BUILD.json").write_text('{"backend": "hip", "lib_dirs": ["rocm/bin"]}', encoding="utf-8")
        return eng

    def test_engine_env_puts_rocm_bin_first_on_windows(self):
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.dict("os.environ", {"PATH": "C:\\Windows"}), \
                 mock.patch.object(setup.os, "name", "nt"):
                env = setup.engine_env(eng)
            self.assertEqual(env["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))
            self.assertTrue(env["PATH"].endswith("C:\\Windows"))

    def test_engine_env_puts_rocm_bin_first_on_ld_library_path(self):
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.dict("os.environ", {"PATH": "/usr/bin", "LD_LIBRARY_PATH": "/usr/lib"}), \
                 mock.patch.object(setup.os, "name", "posix"):
                env = setup.engine_env(eng)
            self.assertEqual(env["LD_LIBRARY_PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))
            self.assertTrue(env["LD_LIBRARY_PATH"].endswith("/usr/lib"))
            self.assertEqual(env["PATH"], "/usr/bin")

    def test_engine_without_lib_dirs_keeps_the_environment(self):
        with tempfile.TemporaryDirectory() as t:
            with mock.patch.dict("os.environ", {"PATH": "/usr/bin"}):
                self.assertEqual(setup.engine_env(Path(t))["PATH"], "/usr/bin")

    def test_families_probe_runs_with_that_env(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["cmd"], seen["env"] = cmd, kw.get("env")
            return mock.Mock(stdout="qwen4exp qwen35moe\n")
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            with mock.patch.object(setup.subprocess, "run", fake_run), \
                 mock.patch.object(setup.os, "name", "nt"):
                names = setup.engine_families(eng)
            self.assertEqual(names, {"qwen4exp", "qwen35moe"})
            self.assertEqual(seen["cmd"][1], "--families")
            self.assertEqual(seen["env"]["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))

    def test_device_probe_runs_with_that_env(self):
        seen = {}

        def fake_run(cmd, **kw):
            seen["env"] = kw.get("env")
            return mock.Mock(returncode=0, stdout="device 0: AMD Radeon RX 7900 XT\n  arch gfx1100, 20.0 GiB, wave32\n")
        with tempfile.TemporaryDirectory() as t:
            eng = self.engine(Path(t))
            probe = eng / ("strata-device.exe" if setup.WIN else "strata-device")
            probe.write_text("x")
            with mock.patch.object(setup.subprocess, "run", fake_run),                     mock.patch.object(setup, "hip_runtime_beside_exe", lambda d: None), mock.patch.object(setup.os, "name", "nt"):
                found = setup.hip_devices(probe)
            self.assertEqual(found[0]["arch"], "gfx1100")
            self.assertEqual(seen["env"]["PATH"].split(setup.os.pathsep)[0], str(eng / "rocm" / "bin"))


class TdrPointer(unittest.TestCase):
    def test_setup_points_windows_gfx12_to_the_entry(self):
        src = Path(setup.__file__).read_text(encoding="utf-8")
        self.assertIn('WIN and str(gpu.get("arch") or "").startswith("gfx12")', src)
        doc = (Path(setup.__file__).resolve().parent.parent / "docs/TROUBLESHOOTING.md").read_text(encoding="utf-8")
        self.assertIn("Windows AMD: the driver resets", doc)
        for env in ("STRATA_PF_STEP_SYNC", "STRATA_KV_HOST_DMA"):
            self.assertIn(env, doc)
            self.assertIn(env, (Path(setup.__file__).resolve().parent.parent / "engine" / "src/prefill/prefill.cpp").read_text(encoding="utf-8"))


class RocmSplitLayout(unittest.TestCase):
    """#6376: a distro ROCm whose pieces are not under one root (Fedora: hipcc in /usr/bin, libraries in
    /usr/lib64, headers in /usr/include) is used like AMD's /opt/rocm.  Every prefix below is a temp folder:
    no ROCm, no AMD card, no downloads."""

    def prefix(self, d, *, hipcc=True, libs=("lib64/libhipblas.so.3",), dev=True, version=(7, 2)):
        p = Path(d)
        rels = (["bin/hipcc"] if hipcc else []) + list(libs)
        if dev:
            rels += ["lib64/cmake/hip-lang/hip-lang-config.cmake", "include/hip/hip_runtime.h"]
        if version:
            rels.append("include/rocm-core/rocm_version.h")
        for rel in rels:
            f = p / rel
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(f"#define ROCM_VERSION_MAJOR {version[0]}\n#define ROCM_VERSION_MINOR {version[1]}\n"
                         if rel.endswith("rocm_version.h") else "")
        if hipcc:
            (p / "bin/hipcc").chmod(0o755)              # shutil.which only answers for an executable file
            if sys.platform == "win32":                 # ...and on Windows only for a name with an executable extension (ROCm there ships hipcc.exe): the same compiler, found on PATH
                (p / "bin/hipcc.exe").write_text("")
        return p

    def env(self, **kw):
        env = {k: v for k, v in setup.os.environ.items() if k not in ("ROCM_PATH",)}
        env.update(kw)
        env.setdefault("PATH", str(self._empty_bin))   # no hipcc on PATH unless a test puts one there
        return mock.patch.dict(setup.os.environ, env, clear=True)

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self._empty_bin = Path(self._tmp.name) / "empty-bin"
        self._empty_bin.mkdir()

    def test_fedora_rocm_path_usr(self):
        """ROCM_PATH=/usr: the compiler is in /usr/bin and the libraries in /usr/lib64."""
        base = Path(self._tmp.name) / "fedora"
        usr = self.prefix(base / "usr")
        with self.env(ROCM_PATH=str(usr)):
            root, dirs = setup.rocm_root(["gfx1100"])
        self.assertEqual(root, usr)
        self.assertEqual(dirs, [str(usr / "lib64")])

    def test_fedora_rocm_path_inside_the_library_folder(self):
        """ROCM_PATH=/usr/lib64/rocm (where Fedora keeps rocm's own clang): that folder holds neither the compiler
        nor the libraries, so the prefix above it is the one used."""
        base = Path(self._tmp.name) / "fedora2"
        usr = self.prefix(base / "usr")
        (usr / "lib64/rocm/llvm/bin").mkdir(parents=True)
        (usr / "lib64/rocm/llvm/bin/clang++").write_text("")
        with self.env(ROCM_PATH=str(usr / "lib64/rocm")):
            root, dirs = setup.rocm_root(["gfx1100"])
        self.assertEqual(root, usr)
        self.assertEqual(dirs, [str(usr / "lib64")])

    def test_hipcc_on_path_without_rocm_path(self):
        """No ROCM_PATH at all (a distro package install): the hipcc on PATH names the prefix."""
        base = Path(self._tmp.name) / "nopath"
        usr = self.prefix(base / "usr")
        with self.env(PATH=str(usr / "bin")):
            root, dirs = setup.rocm_root(["gfx1100"])
        self.assertEqual(root.resolve(), usr.resolve())
        self.assertEqual([Path(d).resolve() for d in dirs], [(usr / "lib64").resolve()])

    def test_debian_multiarch_library_folder(self):
        """A Debian ROCm keeps the libraries in lib/x86_64-linux-gnu, not in lib/."""
        base = Path(self._tmp.name) / "debian"
        root_ = self.prefix(base / "usr-new", libs=("lib/x86_64-linux-gnu/libhipblas.so.2",),
                            dev=False)
        (root_ / "lib64/cmake/hip-lang").mkdir(parents=True)
        (root_ / "lib64/cmake/hip-lang/hip-lang-config.cmake").write_text("")
        (root_ / "include/hip").mkdir(parents=True)
        (root_ / "include/hip/hip_runtime.h").write_text("")
        with self.env(ROCM_PATH=str(root_)):
            root, dirs = setup.rocm_root(["gfx1100"])
        self.assertEqual(root, root_)
        self.assertEqual(dirs, [str(root_ / "lib/x86_64-linux-gnu")])

    def test_a_prefix_without_the_libraries_is_not_used(self):
        """hipcc alone is not a system ROCm: the wheels path follows (here it stops at the two-family check)."""
        base = Path(self._tmp.name) / "partial"
        usr = self.prefix(base / "usr", libs=())
        with self.env(ROCM_PATH=str(usr)):
            with self.assertRaises(SystemExit):
                setup.rocm_root(["gfx1100", "gfx1201"])

    def test_clang_under_lib64_rocm(self):
        """Fedora's compiler: <prefix>/lib64/rocm/llvm/bin/clang++ (rocm_clang had only llvm/ and lib/llvm/)."""
        root_ = Path(self._tmp.name) / "usr-clang"
        (root_ / "lib64/rocm/llvm/bin").mkdir(parents=True)
        (root_ / "lib64/rocm/llvm/bin/clang++").write_text("")
        self.assertEqual(setup.rocm_clang(root_), root_ / "lib64/rocm/llvm/bin/clang++")


if __name__ == "__main__":
    unittest.main()
