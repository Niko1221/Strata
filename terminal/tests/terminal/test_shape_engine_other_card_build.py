"""QA0234 GHV-N-9290a: shape_engine.update_one compared only versions, so a same-version package of the wrong card family was never replaced.

A PC whose first install saw only its RX 6000 card holds 0.1.84 rdna2; when the feed now picks 0.1.84 rx9070 for the R9700 the versions are equal, and the engine stayed rdna2 (the R9700
was refused, a repair moved the model to the weaker card). Now the same version of another build (backend / variant / archs) is installed next to it.

    python -m unittest terminal.tests.terminal.test_shape_engine_other_card_build -v     (or pytest)
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

TERMINAL = Path(__file__).resolve().parents[2]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from strata_control import shape_engine as SE  # noqa: E402


def pkg(version, backend="hip", variant="rx9070", archs=("gfx1201",)):
    return SimpleNamespace(version=version, backend=backend, variant=variant, archs=tuple(archs), shape="q4_lite", size=10, installed_bytes=20,
                           sha256="0" * 64, manifest_sha256="1" * 64, url="x", platform="windows-x86_64")


def have(version, backend="hip", variant="rdna2", archs=("gfx1030", "gfx1031")):
    return SimpleNamespace(version=version, backend=backend, variant=variant, archs=tuple(archs), root=Path("/x") / f"{version}-{variant}")


class NoFiles(unittest.TestCase):
    def setUp(self):                # the packages here have no files; which build is installed is what is asked, not whether it is whole
        patch = mock.patch.object(SE.ec, "verify")
        patch.start()
        self.addCleanup(patch.stop)


class Rule(NoFiles):
    def test_same_version_other_card_family_is_installed(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84")]):
            self.assertTrue(SE.newer_or_other_build("q4_lite", None, pkg("0.1.84"), "0.1.84"))

    def test_same_build_is_current(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84", variant="rx9070", archs=("gfx1201",))]):
            self.assertFalse(SE.newer_or_other_build("q4_lite", None, pkg("0.1.84"), "0.1.84"))

    def test_the_other_build_among_two_installed_counts(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84"), have("0.1.84", variant="rx9070", archs=("gfx1201",))]):
            self.assertFalse(SE.newer_or_other_build("q4_lite", None, pkg("0.1.84"), "0.1.84"))

    def test_older_feed_package_changes_nothing_and_newer_installs(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84")]):
            self.assertFalse(SE.newer_or_other_build("q4_lite", None, pkg("0.1.83"), "0.1.84"))
            self.assertTrue(SE.newer_or_other_build("q4_lite", None, pkg("0.1.85"), "0.1.84"))

    def test_nothing_installed_installs(self):
        self.assertTrue(SE.newer_or_other_build("q4_lite", None, pkg("0.1.84"), None))


class UpdateOne(NoFiles):
    def ctx(self):
        return SimpleNamespace(components=None, hardware={}, automatic=False, say=lambda *a, **k: None)

    def test_update_one_goes_on_to_fetch_the_other_build(self):
        from strata_control import updater

        class Reached(Exception):
            pass
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84")]), mock.patch.object(SE, "newest_version", return_value="0.1.84"), \
                mock.patch.object(SE, "choose", return_value=(pkg("0.1.84"), [])), mock.patch.object(SE, "title_from_feed", return_value=None), \
                mock.patch.object(SE, "root", return_value=Path("/x")), mock.patch.object(updater, "_free_space_check", side_effect=Reached):
            with self.assertRaises(Reached):
                SE.update_one(self.ctx(), SimpleNamespace(), "q4_lite")

    def test_update_one_says_current_for_the_installed_build(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84", variant="rx9070", archs=("gfx1201",))]), mock.patch.object(SE, "newest_version", return_value="0.1.84"), \
                mock.patch.object(SE, "choose", return_value=(pkg("0.1.84"), [])), mock.patch.object(SE, "title_from_feed", return_value=None):
            row = SE.update_one(self.ctx(), SimpleNamespace(), "q4_lite")
        self.assertEqual(row["status"], "current")
        self.assertFalse(row["changed"])

    def test_decide_one_offers_the_other_build(self):
        with mock.patch.object(SE, "installed", return_value=[have("0.1.84")]), mock.patch.object(SE, "newest_version", return_value="0.1.84"), \
                mock.patch.object(SE, "choose", return_value=(pkg("0.1.84"), [])), mock.patch.object(SE, "title_from_feed", return_value=None):
            row = SE.decide_one(SimpleNamespace(), self.ctx(), "q4_lite")
        self.assertEqual(row["status"], "available")
        self.assertEqual(row["identity"], "1" * 64)


if __name__ == "__main__":
    unittest.main()
