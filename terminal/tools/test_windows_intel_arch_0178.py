"""Control 0.1.78, Windows Intel (INT-0178): the Windows SYCL packages of 0.1.78 are built ahead of time for bmg-g31 only (Arc Pro B70 / B65).  A Windows PC with such a card is offered 0.1.78; a PC with an A-series
card, a B580-class (G21) card or only an integrated GPU keeps the 0.1.74 package and is never offered 0.1.78; Qwen4 on Windows Intel is offered on the cards of QWEN4_SYCL_WINDOWS_ARCHS only (bmg-g31
since 0.1.78, bmg-g21 added by Control 0.1.79; the feed-row part of this file still pins the 0.1.78 rows, which stay bmg-g31-only) and every other card sees the 0.2.29 answer.
Linux (JIT, "intel-arc") is not affected.  The 0.1.74 rows are judged as before (no arch rule for SYCL)."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import feed as feedmod, intel_app  # noqa: E402


def pkg(version, platform="windows-x86_64", variant="", archs=("bmg-g31",)):
    return feedmod.EnginePackage(version=version, platform=platform, backend="sycl", variant=variant, archs=tuple(archs), min_driver={}, min_runtime=None, build_id="b", url=f"strata-q4-lite-{version}-{platform}-sycl.tar.gz",
                                 format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="1" * 64, installed_bytes=1, shape="q4_lite")


ROWS = [pkg("0.1.74"), pkg("0.1.78", variant="port"), pkg("0.1.78", platform="linux-x86_64", variant="port", archs=("intel-arc",)), pkg("0.1.74", platform="linux-x86_64", archs=("intel-arc",))]


def hw(platform, archs=None):
    h = {"platform": platform, "backend": "sycl", "runtime": "0.1.78", "gfx": [], "cuda_archs": []}
    if archs is not None:
        h["intel_archs"] = archs
    return h


def adapter(device, name="x"):
    return {"vendor": "8086", "device": device, "name": name, "vram_gb": 8.0}


class UpdateSelection(unittest.TestCase):
    def picked(self, platform, archs):
        got, why = feedmod.select_engine(ROWS, hw(platform, archs))
        return (got.version, got.variant) if got else None, why

    def test_a_g31_card_gets_0_1_78(self):
        for archs in (["bmg-g31"], ["bmg-g31", "intel-other"], ["intel-other", "bmg-g31"], ["bmg-g31", "bmg-g21"]):
            self.assertEqual(self.picked("windows-x86_64", archs)[0], ("0.1.78", "port"), archs)

    def test_other_intel_cards_keep_0_1_74_and_are_never_offered_0_1_78(self):
        for archs in (["bmg-g21"], ["acm-g10"], ["acm-g11"], ["intel-other"], ["acm-g10", "intel-other"], ["bmg-g21", "intel-other"]):
            got, why = self.picked("windows-x86_64", archs)
            self.assertEqual(got, ("0.1.74", ""), archs)
            self.assertTrue(any("0.1.78" in w and "bmg-g31" in w for w in why), why)

    def test_a_pc_whose_card_cannot_be_read_is_not_refused(self):
        self.assertEqual(self.picked("windows-x86_64", [])[0], ("0.1.78", "port"))
        self.assertEqual(self.picked("windows-x86_64", None)[0], ("0.1.78", "port"))

    def test_linux_is_not_gated(self):
        for archs in (None, [], ["bmg-g21"], ["acm-g10"]):
            self.assertEqual(self.picked("linux-x86_64", archs)[0], ("0.1.78", "port"), archs)

    def test_the_0_1_74_row_alone_is_judged_as_before(self):
        for archs in (["bmg-g21"], ["acm-g10"], ["intel-other"], ["bmg-g31"]):
            got, _ = feedmod.select_engine([ROWS[0]], hw("windows-x86_64", archs))
            self.assertIsNotNone(got, archs)


class DeviceIds(unittest.TestCase):
    def test_every_catalog_card_has_a_known_arch(self):
        from strata_cli.launch.catalog import INTEL_ARC
        for did, (name, _gb) in INTEL_ARC.items():
            arch = intel_app.intel_arch_of(did)
            self.assertNotEqual(arch, "intel-other", (did, name))
            self.assertEqual(arch == "bmg-g31", name in ("Arc Pro B70", "Arc Pro B65"), (did, name, arch))
        self.assertEqual(intel_app.intel_arch_of(0xe223), "bmg-g31")
        self.assertEqual(intel_app.intel_arch_of("0xe20b"), "bmg-g21")
        self.assertEqual(intel_app.intel_arch_of(0x7d55), "intel-other")        # a processor's graphics
        self.assertEqual(intel_app.intel_arch_of("zz"), "intel-other")

    def test_the_adapters_of_a_pc(self):
        self.assertEqual(intel_app.windows_intel_archs([adapter(0xe223), adapter(0x7d55)]), ["bmg-g31", "intel-other"])
        self.assertEqual(intel_app.windows_intel_archs([{"vendor": "10de", "device": 0x2684}, adapter(0x56a0)]), ["acm-g10"])
        self.assertEqual(intel_app.windows_intel_archs([]), [])


class Qwen4RouteOnWindows(unittest.TestCase):
    def test_only_the_gated_cards_route_qwen4(self):
        self.assertTrue(intel_app.route_here("qwen4", "win32", adapters=[adapter(0xe223)]))
        self.assertTrue(intel_app.route_here("qwen4", "win32", adapters=[adapter(0xe222), adapter(0x7d55)]))
        for dev in (0xe20b, 0xe20c, 0xe212, 0xe221, 0xe211):          # bmg-g21 (B580 / B570 / B50 / B60), added by Control 0.1.79
            self.assertTrue(intel_app.route_here("qwen4", "win32", adapters=[adapter(dev)]), hex(dev))
        for dev in (0x56a0, 0x56a1, 0x56a5, 0x7d55):                  # the A-series and a processor's graphics stay out
            self.assertFalse(intel_app.route_here("qwen4", "win32", adapters=[adapter(dev)]), hex(dev))
        self.assertFalse(intel_app.route_here("qwen4", "win32", adapters=[]))
        for arch in intel_app.QWEN4_SYCL_WINDOWS_ARCHS:
            self.assertIn(arch, ("bmg-g31", "bmg-g21"), arch)         # the gate names the architectures the Windows q4_lite package is built for

    def test_linux_routes_every_card_and_the_other_families_are_unchanged(self):
        self.assertTrue(intel_app.route_here("qwen4", "linux"))
        for kind in ("inkling", "qwen"):
            self.assertEqual(intel_app.route_here(kind, "win32", adapters=[adapter(0x56a0)]), intel_app.route_here(kind, "win32", adapters=[adapter(0xe223)]), kind)
        self.assertEqual(intel_app.route_here("hy4", "win32", adapters=[adapter(0xe223)]), bool(intel_app.HY4_SYCL_WINDOWS_SHIPPED))

    def test_the_setup_says_what_0_2_29_said_on_another_card(self):
        import setup
        args = mock.Mock(family="qwen4-35b-a3b", model=None, backend="sycl", yes=True)
        said = []

        def fail(msg, hint=""):
            said.append((msg, hint))
            raise SystemExit(1)

        with mock.patch.object(setup, "fail", fail), mock.patch.object(setup.sys, "platform", "win32"), mock.patch.object(intel_app, "windows_intel_archs", lambda adapters=None: ["acm-g10"]), \
                mock.patch.object(setup, "say", lambda *a, **k: None), mock.patch.object(setup, "step", lambda *a, **k: None):
            with self.assertRaises(SystemExit):
                setup.intel_control_setup(args)
        self.assertEqual(said[0], ("Qwen4-35B-A3B is not offered on Intel Arc cards in this release", "choose another model, or use a PC with an NVIDIA or AMD card (or a Mac)"))


if __name__ == "__main__":
    unittest.main()
