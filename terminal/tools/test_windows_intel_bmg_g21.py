"""Windows Intel, bmg-g21 (B580 / B570 / B50 / B60) for Qwen4: Control 0.1.79 admits the G21 cards to the Windows Intel Qwen4 route
(QWEN4_SYCL_WINDOWS_ARCHS), and a Windows q4_lite SYCL package that lists bmg-g21 in its `archs` (the 0.1.79 package, built with
`--aot bmg-g31,bmg-g21`) is offered to a G21 PC and refused on an A-series PC.  The route is community-enabled and NOT measured on
real G21 hardware yet; the package row must carry the same archs, or feed.engine_fit_reasons keeps the PC on the older package."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from strata_control import feed as feedmod, intel_app  # noqa: E402


def pkg(version, platform="windows-x86_64", variant="port", archs=("bmg-g31", "bmg-g21")):
    return feedmod.EnginePackage(version=version, platform=platform, backend="sycl", variant=variant, archs=tuple(archs), min_driver={}, min_runtime="0.1.79", build_id="b", url=f"strata-q4-lite-{version}-{platform}-sycl-port.tar.gz",
                                 format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="1" * 64, installed_bytes=1, shape="q4_lite")


ROWS = [pkg("0.1.78", archs=("bmg-g31",)), pkg("0.1.79")]


def hw(platform, archs):
    return {"platform": platform, "backend": "sycl", "runtime": "0.1.79", "gfx": [], "cuda_archs": [], "intel_archs": archs}


def adapter(device, name="x"):
    return {"vendor": "8086", "device": device, "name": name, "vram_gb" : 12.0}


class G21PackageSelection(unittest.TestCase):
    def picked(self, archs):
        got, why = feedmod.select_engine(ROWS, hw("windows-x86_64", archs))
        return (got.version, got.variant) if got else None, why

    def test_a_g21_card_is_offered_the_two_arch_package(self):
        for archs in (["bmg-g21"], ["bmg-g21", "intel-other"]):
            self.assertEqual(self.picked(archs)[0], ("0.1.79", "port"), archs)

    def test_a_g31_card_keeps_working(self):
        self.assertEqual(self.picked(["bmg-g31"])[0], ("0.1.79", "port"))

    def test_an_a_series_card_is_still_refused(self):
        got, why = self.picked(["acm-g10"])
        self.assertIsNone(got)
        self.assertTrue(any("bmg-g21" in w for w in why), why)

    def test_the_route_admits_every_catalog_g21_card(self):
        for dev in (0xe20b, 0xe20c, 0xe212, 0xe221, 0xe211):
            self.assertTrue(intel_app.route_here("qwen4", "win32", adapters=[adapter(dev)]), hex(dev))
        self.assertIn("bmg-g21", intel_app.QWEN4_SYCL_WINDOWS_ARCHS)


if __name__ == "__main__":
    unittest.main()
