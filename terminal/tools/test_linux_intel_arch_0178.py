"""Control, Linux Intel follow-up (INT-0178-linux): the Linux SYCL q4-lite package that is built ahead of time for bmg-g31 only (Arc Pro B70 / B65, no SPIR-V fallback) follows the Windows arc rule.

* the card is read from /sys/class/drm/cardN/device/{vendor,device} (vendor 0x8086) with the table the Windows probe uses (intel_app.INTEL_DEVICE_ARCH);
* a package row that declares bmg- / acm- archs (version 0.1.78 or newer) is offered to a PC with a card it was built for (a B70 or B65 among the cards), never to an A-series or B580-class card, and never to a PC whose
  Intel GPU cannot be read (fail closed; Windows keeps "an unreadable list is not refused");
* the JIT rows (archs "intel-arc") keep "no rule", so those cards stay on the older package;
* the row carries min_runtime 0.1.78, so a Control 0.1.77 never installs it (the package tooling writes it from the manifest into the feed row);
* the Windows behaviour is the one of test_windows_intel_arch_0178.py (run beside this file)."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "packaging"))

from strata_control import feed as feedmod, intel_app, updater  # noqa: E402


def pkg(version, platform="linux-x86_64", variant="", archs=("intel-arc",), min_runtime=None):
    return feedmod.EnginePackage(version=version, platform=platform, backend="sycl", variant=variant, archs=tuple(archs), min_driver={}, min_runtime=min_runtime, build_id="b",
                                 url=f"strata-q4-lite-{version}-{platform}-sycl{('-' + variant) if variant else ''}.tar.gz", format="tar.gz", size=1, sha256="0" * 64, manifest_sha256="1" * 64,
                                 installed_bytes=1, shape="q4_lite")


AOT = pkg("0.1.78", variant="port", archs=("bmg-g31",), min_runtime="0.1.78")          # the new Linux package: ahead of time, bmg-g31 only
JIT = pkg("0.1.74")                                                                      # the old Linux row (SPIR-V, runs on every Arc card)
ROWS = [JIT, AOT]
B70, B65, A770, A380, B580, IGPU = 0xe223, 0xe222, 0x56a0, 0x56a5, 0xe20b, 0x7d55


def hw(archs, platform="linux-x86_64", runtime="0.1.78"):
    h = {"platform": platform, "backend": "sycl", "runtime": runtime, "gfx": [], "cuda_archs": []}
    if archs is not None:
        h["intel_archs"] = archs
    return h


def sysfs(root, cards):
    """A fake /sys/class/drm: cards = [(name, vendor text, device text or None)] plus a connector entry and a render node."""
    root = Path(root)
    for name, vendor, device in cards:
        d = root / name / "device"
        d.mkdir(parents=True)
        if vendor is not None:
            (d / "vendor").write_text(vendor + "\n")
        if device is not None:
            (d / "device").write_text(device + "\n")
    (root / "card0-DP-1").mkdir(exist_ok=True)
    (root / "renderD128").mkdir(exist_ok=True)
    return str(root)


class ReadingTheCard(unittest.TestCase):
    def archs(self, cards):
        with tempfile.TemporaryDirectory() as tmp:
            return intel_app.linux_intel_archs(sysfs(tmp, cards))

    def test_the_cards_of_the_table(self):
        self.assertEqual(self.archs([("card0", "0x8086", "0xe223")]), ["bmg-g31"])                       # Arc Pro B70
        self.assertEqual(self.archs([("card0", "0x8086", "0xe222")]), ["bmg-g31"])                       # Arc Pro B65
        self.assertEqual(self.archs([("card0", "0x8086", "0x56a0")]), ["acm-g10"])                       # Arc A770
        self.assertEqual(self.archs([("card0", "0x8086", "0x56a5")]), ["acm-g11"])                       # Arc A380
        self.assertEqual(self.archs([("card0", "0x8086", "0xe20b")]), ["bmg-g21"])                       # Arc B580
        self.assertEqual(self.archs([("card0", "0x8086", "0x7d55")]), ["intel-other"])                   # a processor's graphics
        self.assertEqual(self.archs([("card0", "0x8086", "0xE223")]), ["bmg-g31"])                       # upper case hex

    def test_several_cards_other_makes_and_connectors(self):
        self.assertEqual(self.archs([("card0", "0x8086", "0x7d55"), ("card1", "0x8086", "0xe223"), ("card2", "0x10de", "0x2684")]), ["intel-other", "bmg-g31"])
        self.assertEqual(self.archs([("card0", "0x8086", "0xe223"), ("card1", "0x8086", "0xe223")]), ["bmg-g31"])           # no duplicates
        self.assertEqual(self.archs([("card10", "0x8086", "0xe223"), ("card2", "0x1002", "0x744c")]), ["bmg-g31"])          # card numbers above 9, an AMD card beside

    def test_an_unreadable_id_is_never_a_guess(self):
        self.assertEqual(self.archs([("card0", "0x8086", None)]), [])                                    # no device file
        self.assertEqual(self.archs([("card0", None, "0xe223")]), [])                                    # no vendor file
        self.assertEqual(self.archs([("card0", "0x8086", "garbage")]), ["intel-other"])                  # a vendor 8086 card whose id is not a number: unknown, not G31
        self.assertEqual(self.archs([("card0", "0x10de", "0x2684")]), [])                                # no Intel card at all
        self.assertEqual(intel_app.linux_intel_archs("/nonexistent/sys/class/drm"), [])                  # no sysfs (a container, WSL)


class SelectionOnLinux(unittest.TestCase):
    def picked(self, archs, rows=ROWS, **kw):
        got, why = feedmod.select_engine(rows, hw(archs, **kw))
        return ((got.version, got.variant) if got else None), why

    def test_a_b70_or_b65_gets_the_ahead_of_time_package(self):
        for archs in (["bmg-g31"], ["bmg-g31", "intel-other"], ["intel-other", "bmg-g31"], ["acm-g10", "bmg-g31"]):
            self.assertEqual(self.picked(archs)[0], ("0.1.78", "port"), archs)

    def test_an_a770_b580_or_igpu_keeps_the_older_package_and_sees_the_windows_note(self):
        for archs, token in ((["acm-g10"], "acm-g10"), (["acm-g11"], "acm-g11"), (["bmg-g21"], "bmg-g21"), (["intel-other"], "intel-other"), (["bmg-g21", "intel-other"], "bmg-g21, intel-other")):
            got, why = self.picked(archs)
            self.assertEqual(got, ("0.1.74", ""), archs)
            self.assertTrue(any("has code for bmg-g31, this PC's Intel GPU is %s" % token in w for w in why), why)
        win, _ = feedmod.select_engine([pkg("0.1.74", "windows-x86_64", archs=("bmg-g31",)), pkg("0.1.78", "windows-x86_64", "port", ("bmg-g31",))], hw(["acm-g10"], "windows-x86_64"))
        _, linux_why = self.picked(["acm-g10"])
        _, win_why = feedmod.select_engine([pkg("0.1.78", "windows-x86_64", "port", ("bmg-g31",))], hw(["acm-g10"], "windows-x86_64"))
        tail = lambda w: [x.split(" ", 2)[2] for x in w if "has code for" in x]      # noqa: E731 - the words after the label (version and platform name)
        self.assertEqual(tail(linux_why)[0].split("has code for", 1)[1], tail(win_why)[0].split("has code for", 1)[1])      # the same note, word for word
        self.assertEqual((win.version, win.platform), ("0.1.74", "windows-x86_64"))

    def test_a_pc_whose_card_cannot_be_read_never_gets_the_ahead_of_time_package(self):
        for archs in ([], None):
            got, why = self.picked(archs)
            self.assertEqual(got, ("0.1.74", ""), archs)                                                 # the JIT row has no rule: it stays
            self.assertTrue(any("could not be read" in w for w in why), why)
            only, why2 = self.picked(archs, rows=[AOT])
            self.assertIsNone(only, archs)                                                               # with nothing else to offer: nothing (fail closed)
            self.assertTrue(any("could not be read" in w for w in why2), why2)

    def test_the_jit_rows_keep_no_rule(self):
        for archs in (None, [], ["bmg-g21"], ["acm-g10"], ["intel-other"], ["bmg-g31"]):
            got, _ = feedmod.select_engine([JIT, pkg("0.1.76")], hw(archs))
            self.assertEqual(got.version, "0.1.76", archs)
        self.assertEqual(feedmod.select_engine([pkg("0.1.78", variant="jit")], hw(["acm-g10"]))[0].version, "0.1.78")        # a new JIT row ("intel-arc") is not gated either

    def test_a_package_with_a_spirv_fallback_is_not_gated(self):
        both = pkg("0.1.78", variant="aot", archs=("bmg-g31", "spir64"))                                 # AOT=bmg-g31,spir64: runs everywhere, no card rule on either platform
        for plat in ("linux-x86_64", "windows-x86_64"):
            row = pkg("0.1.78", platform=plat, variant="aot", archs=("bmg-g31", "spir64"))
            for archs in (["acm-g10"], [], None):
                self.assertEqual(feedmod.engine_fit_reasons(row, hw(archs, plat)), [], (plat, archs))
        self.assertEqual(feedmod.engine_fit_reasons(both, hw(["bmg-g21"])), [])

    def test_the_build_script_makes_min_runtime_explicit_for_a_pure_aot_build(self):
        text = (Path(__file__).resolve().parents[2] / "tools" / "packaging" / "build_sycl_linux.sh").read_text(encoding="utf-8")
        self.assertIn('set -- --min-runtime "$min_runtime"', text)

    @unittest.skipUnless(sys.platform.startswith("linux"), "Linux packaging script")
    def test_pure_aot_requires_min_runtime_before_checking_build_tools(self):
        script = Path(__file__).resolve().parents[2] / "tools" / "packaging" / "build_sycl_linux.sh"
        shell, dirname = shutil.which("sh"), shutil.which("dirname")
        self.assertIsNotNone(shell)
        self.assertIsNotNone(dirname)
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "dirname").symlink_to(dirname)
            env = {**os.environ, "PATH": tmp, "JOBS": "1"}
            env.pop("MIN_RUNTIME", None)
            cases = (("bmg-g21,bmg-g31", None, "has no SPIR-V fallback: set MIN_RUNTIME"),
                     ("bmg-g21,bmg-g31", "0.1.78", "patchelf is not on PATH"),
                     ("bmg-g31,spir64", None, "patchelf is not on PATH"),
                     ("", None, "patchelf is not on PATH"))
            for aot, floor, expected in cases:
                with self.subTest(aot=aot, min_runtime=floor):
                    run_env = {**env, "AOT": aot}
                    if floor is not None:
                        run_env["MIN_RUNTIME"] = floor
                    run = subprocess.run([shell, str(script)], env=run_env, capture_output=True, text=True, timeout=10)
                    self.assertEqual(run.returncode, 2, run.stderr)
                    self.assertIn(expected, run.stderr)

    def test_an_older_ahead_of_time_row_is_judged_as_before(self):
        old = pkg("0.1.74", archs=("bmg-g31",))                                                          # the gate starts at 0.1.78
        self.assertIsNotNone(feedmod.select_engine([old], hw(["acm-g10"]))[0])
        self.assertIsNotNone(feedmod.select_engine([old], hw(None))[0])

    def test_aarch64_and_other_platforms_are_not_looked_at_by_the_linux_rule(self):
        row = pkg("0.1.78", platform="linux-aarch64", variant="port", archs=("bmg-g31",))
        self.assertIn("is for linux-aarch64", " ".join(feedmod.engine_fit_reasons(row, hw(["bmg-g31"], "linux-x86_64"))))       # the platform check comes first, as always

    def test_a_control_0_1_77_never_installs_the_row(self):
        got, why = self.picked(["bmg-g31"], runtime="0.1.77")
        self.assertEqual(got, ("0.1.74", ""))                                                            # Control 0.1.77 has no arch rule at all: min_runtime keeps it away
        self.assertTrue(any("needs control 0.1.78 or newer, this is 0.1.77" in w for w in why), why)
        self.assertIsNone(self.picked(["bmg-g31"], rows=[AOT], runtime="0.1.77")[0])

    def test_windows_is_as_before(self):
        rows = [pkg("0.1.74", "windows-x86_64", archs=("bmg-g31",)), pkg("0.1.78", "windows-x86_64", "port", ("bmg-g31",), "0.1.78")]
        self.assertEqual(feedmod.select_engine(rows, hw(["bmg-g31"], "windows-x86_64"))[0].version, "0.1.78")
        self.assertEqual(feedmod.select_engine(rows, hw(["acm-g10"], "windows-x86_64"))[0].version, "0.1.74")
        self.assertEqual(feedmod.select_engine(rows, hw([], "windows-x86_64"))[0].version, "0.1.78")        # unreadable on Windows: not refused


class TheHardwareOfALinuxPc(unittest.TestCase):
    def test_detect_hardware_fills_intel_archs_on_linux_sycl_only(self):
        from strata_control import engine_component as ec
        env = {ec.ENV_BACKEND: "sycl"}
        with mock.patch.object(updater, "host_platform", return_value="linux-x86_64"), mock.patch.object(intel_app, "linux_intel_archs", return_value=["bmg-g31"]) as probe:
            self.assertEqual(updater.detect_hardware(env).get("intel_archs"), ["bmg-g31"])
            probe.assert_called_once()
        with mock.patch.object(updater, "host_platform", return_value="linux-x86_64"), mock.patch.object(intel_app, "linux_intel_archs", return_value=["acm-g10"]) as probe:
            self.assertNotIn("intel_archs", updater.detect_hardware({ec.ENV_BACKEND: "cuda"}))          # not an Intel PC: the probe is not asked
            probe.assert_not_called()
        with mock.patch.object(updater, "host_platform", return_value="windows-x86_64"), mock.patch.object(intel_app, "windows_intel_archs", return_value=["bmg-g31"]), \
                mock.patch.object(intel_app, "linux_intel_archs", return_value=["acm-g10"]) as probe:
            self.assertEqual(updater.detect_hardware(env).get("intel_archs"), ["bmg-g31"])              # Windows still reads the display adapters
            probe.assert_not_called()


class TheToolingWritesMinRuntime(unittest.TestCase):
    """The row of the new Linux package says min_runtime 0.1.78: `package_engine.py --min-runtime 0.1.78` puts it in the signed manifest, `feed_tool pack-engine` copies it into the feed row, and the updater
    refuses a package whose manifest and row disagree (updater.py: ("min_runtime", component.min_runtime, pkg.min_runtime))."""

    def test_manifest_to_entry_to_feed_row(self):
        import json
        import feed_tool
        from tests.terminal import update_fixture as fx
        if sys.platform == "darwin":
            fx.cuda_pc(self)             # this package is a Linux PC's: on a Mac the fixture's stand-in library is the Metal one, which has no licence notice rule (the packager refuses it)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            key = fx.make_key()
            folder = fx.build_package(root / "p", "0.1.78", backend="sycl", variant="port", archs=("bmg-g31",), min_runtime="0.1.78", key=key)
            manifest = json.loads((folder / "engine-component.json").read_text(encoding="utf-8-sig"))
            self.assertEqual(manifest.get("min_runtime"), "0.1.78")
            out = root / "engine"
            out.mkdir()
            entry = feed_tool.pack_engine(folder, out)
            self.assertEqual(entry["min_runtime"], "0.1.78")
            self.assertEqual(entry["archs"], ["bmg-g31"])
            release = root / "release"
            release.mkdir()
            feed_tool.build_feed(release, key=key, sequence=1, engine_dir=out)
            doc = json.loads((release / "strata-feed.json").read_text(encoding="utf-8"))
            rows = [p for m in ("engine", "shape_engines") for p in (doc.get(m) or {}).get("packages", [])]
            self.assertEqual([p["min_runtime"] for p in rows], ["0.1.78"])


if __name__ == "__main__":
    unittest.main()
