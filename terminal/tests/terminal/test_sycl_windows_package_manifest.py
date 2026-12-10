"""The REAL Windows q4_lite SYCL package chain, no hardware: packaging/package_engine.py emits the
engine-component.json for the 0.1.79 Windows build (``--aot bmg-g31,bmg-g21``, the arch list
build_sycl_port_windows.py passes as repeated --arch), packaging/feed_tool.py carries the manifest's
archs into the feed entry, and the Control's own feed parser plus engine selection offer that entry to
a bmg-g21 (B580 class) PC.  The route tests (terminal/tools/test_windows_intel_bmg_g21.py) use
hand-written rows; this file is the guard that the emitted manifest actually advertises both supported
Arc targets, so a G21 card is not kept on the older package by feed.engine_fit_reasons.
Every folder is a throwaway; no GPU tool is run."""

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))                                   # strata_control
sys.path.insert(0, str(ROOT.parent / "tools" / "packaging"))    # package_engine, feed_tool

from strata_control import feed as feedmod, intel_app, shape_engine  # noqa: E402
import feed_tool  # noqa: E402
import package_engine  # noqa: E402

VER = "0.1.79"
WIN = "windows-x86_64"
#: the AOT list of the 0.1.79 Windows q4_lite build (build_sycl_port_windows.py --aot bmg-g31,bmg-g21;
#: the Windows package has no SPIR-V fallback, so this list is the whole hardware offer)
ARCHS = ("bmg-g31", "bmg-g21")


def make_source(folder: Path) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "strata.exe").write_bytes(b"engine-binary-" * 40)
    (folder / "strata-q4-lite.exe").write_bytes(b"port-binary-" * 40)
    (folder / "BUILD.json").write_text(json.dumps({"version": VER}))
    (folder / "licenses").mkdir()
    (folder / "licenses" / "LICENSE-strata.txt").write_text("GPL")
    return folder


class WindowsSyclPackageManifest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.src = make_source(self.root / "src")
        self.out = self.root / "out"
        self.out.mkdir()
        # the same arguments build_sycl_port_windows.py passes for the Windows q4_lite port package;
        # search= keeps the library bundler off the test machine's PATH (the real build passes the
        # oneAPI and VC redist folders; the fake exes here have no imports to resolve)
        (self.root / "nosearch").mkdir()
        self.folder = package_engine.build(
            self.src, "sycl", VER, WIN, self.out,
            entry="strata.exe", archs=ARCHS, build_id=f"release-{VER}-sycl-win-port",
            shape="q4_lite", include=["strata-q4-lite.exe", "licenses/*"],
            search=[self.root / "nosearch"])

    def entry(self) -> dict:
        return feed_tool.pack_engine(self.folder, self.root / "feed", prefix="strata-q4-lite")

    def test_the_emitted_manifest_advertises_both_arc_targets(self):
        data = json.loads((self.folder / "engine-component.json").read_text(encoding="utf-8"))
        self.assertEqual(data["archs"], list(ARCHS))
        self.assertEqual((data["platform"], data["backend"], data["shape"]), (WIN, "sycl", "q4_lite"))

    def test_the_feed_entry_carries_both_archs_and_the_shape(self):
        entry = self.entry()
        self.assertEqual(entry["archs"], list(ARCHS))
        self.assertEqual(entry["shape"], "q4_lite")

    def test_the_controls_own_parser_accepts_the_real_entry(self):
        pkg = feedmod._shape_engine_package(self.entry())
        self.assertIsNotNone(pkg)
        self.assertEqual(pkg.archs, ARCHS)
        self.assertEqual(pkg.shape, "q4_lite")

    def test_a_g21_pc_is_offered_the_real_package(self):
        rows = [feedmod.EnginePackage(version="0.1.78", platform=WIN, backend="sycl", variant="port", archs=("bmg-g31",),
                                      min_driver={}, min_runtime="0.1.78", build_id="b", url="u", format="tar.gz",
                                      size=1, sha256="0" * 64, manifest_sha256="1" * 64, installed_bytes=1, shape="q4_lite"),
                feedmod._shape_engine_package(self.entry())]
        hw = {"platform": WIN, "backend": "sycl", "runtime": VER, "gfx": [], "cuda_archs": [], "intel_archs": ["bmg-g21"]}
        got, why = feedmod.select_engine(rows, hw)
        self.assertIsNotNone(got, why)
        self.assertEqual((got.version, got.archs), (VER, ARCHS))

    def test_the_route_gate_uses_the_same_arch_set(self):
        self.assertEqual(tuple(intel_app.QWEN4_SYCL_WINDOWS_ARCHS), ARCHS)
        self.assertTrue(shape_engine.valid("q4_lite"))


if __name__ == "__main__":
    unittest.main()
