"""Mixed CUDA/HIP shape-engine updates must not compare or prune across backends.

All package and filesystem operations are mocked: these tests do not start an engine or remove files.
"""
from __future__ import annotations

import sys
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from strata_control import engine_component as ec, feed as feedmod, shape_engine as se, updater  # noqa: E402


def component(version, backend, variant="", archs=(), name=None):
    platform = "linux-x86_64"
    folder = name or f"{version}-{platform}-{backend}" + (f"-{variant}" if variant else "")
    return SimpleNamespace(
        version=version, backend=backend, platform=platform, variant=variant, archs=tuple(archs),
        root=Path("/not-used") / folder, shape="q4_lite", size=10, installed_bytes=20,
        sha256="0" * 64, url="x",
    )


class MixedBackendUpdate(unittest.TestCase):
    def setUp(self):
        self.hip = component("0.1.85", "hip", "rx9070", ("gfx1201",))
        self.cuda_old = component("0.1.83", "cuda", "cuda13", ("sm_86",))
        self.cuda_offer = component("0.1.84", "cuda", "cuda13", ("sm_86",))
        self.ctx = SimpleNamespace(components=None, hardware={"backend": "cuda"}, say=lambda *a, **k: None)

    def test_newest_version_can_be_scoped_to_the_offered_backend(self):
        with mock.patch.object(se, "installed", return_value=[self.hip, self.cuda_old]):
            self.assertEqual(se.newest_version("q4_lite", None), "0.1.85")
            self.assertEqual(se.newest_version("q4_lite", None, backend="cuda"), "0.1.83")
            self.assertEqual(se.newest_version("q4_lite", None, backend="hip"), "0.1.85")
            self.assertEqual(se.newest_version("q4_lite", None, backend="nvidia"), "0.1.83")
            self.assertEqual(se.newest_version("q4_lite", None, backend="amd"), "0.1.85")
            self.assertEqual(se.newest_version("q4_lite", None, backend="hip-rx9070"), "0.1.85")
            self.assertIsNone(se.newest_version("q4_lite", None, backend="sycl"))

    def test_a_newer_hip_engine_does_not_hide_an_older_cuda_engine(self):
        with mock.patch.object(se, "installed", return_value=[self.hip, self.cuda_old]), \
                mock.patch.object(se, "choose", return_value=(self.cuda_offer, [])), \
                mock.patch.object(se, "title_from_feed", return_value=None):
            row = se.decide_one(SimpleNamespace(), self.ctx, "q4_lite")
        self.assertEqual((row["status"], row["installed"], row["offered"], row["backend"]),
                         ("available", "0.1.83", "0.1.84", "cuda"))

    def test_the_comparison_helper_ignores_a_cross_backend_have_version(self):
        with mock.patch.object(se, "installed", return_value=[self.hip]):
            self.assertTrue(se.newer_or_other_build("q4_lite", None, self.cuda_offer, "0.1.85"))

    def test_an_other_backend_installed_does_not_block_an_explicit_update(self):
        class ReachedDownload(Exception):
            pass

        with mock.patch.object(se, "installed", return_value=[self.hip]), \
                mock.patch.object(se, "choose", return_value=(self.cuda_offer, [])), \
                mock.patch.object(se, "title_from_feed", return_value=None), \
                mock.patch.object(se, "root", return_value=Path("/not-used")), \
                mock.patch.object(updater, "_free_space_check", side_effect=ReachedDownload):
            with self.assertRaises(ReachedDownload):
                se.update_one(self.ctx, SimpleNamespace(), "q4_lite", install_missing=False)

    def test_launch_fallback_uses_the_requested_backend(self):
        root = Path("/not-used")
        found = SimpleNamespace(exe=root / "cuda-engine")
        with mock.patch.object(se, "newest_version", return_value="0.1.83") as versions, \
                mock.patch.object(se, "find", return_value=found) as find, \
                mock.patch.object(updater, "update_lock", return_value=nullcontext()), \
                mock.patch.object(updater, "State"), \
                mock.patch.object(updater, "open_feed", side_effect=feedmod.FeedError("offline")), \
                mock.patch("strata_control.signing.load_trusted_keys", return_value={}):
            result = se.ensure("q4_lite", "feed", components=root, hardware={"backend": "cuda"},
                               emit=lambda line: None, automatic=True)
        self.assertEqual(result, found.exe)
        versions.assert_called_once_with("q4_lite", root, backend="cuda")
        find.assert_called_once_with("q4_lite", root, backend="cuda", full=False, title=None)

    def test_a_cached_offer_keeps_its_backend(self):
        last = {"shapes": {"q4_lite": {"version": "0.1.84", "installed": None, "backend": "cuda", "title": "Q4"}}}

        def versions(shape, components=None, *, backend=None):
            return None if backend == "cuda" else "0.1.85"

        with mock.patch.object(se, "newest_version", side_effect=versions):
            offers = ec._cached_shape_offers(last, Path("/not-used"))
        self.assertEqual(offers["q4_lite"]["version"], "0.1.84")
        self.assertIsNone(offers["q4_lite"]["installed"])

        with mock.patch.object(se, "newest_version", return_value=None):
            self.assertEqual(ec._cached_shape_offers(last, Path("/not-used")), {})


class MixedBackendPrune(unittest.TestCase):
    def test_hip_pruning_leaves_the_cuda_package_alone(self):
        target = component("0.1.85", "hip", "rx9070", name="0.1.85-linux-x86_64-hip-rx9070")
        prev_hip = component("0.1.84", "hip", "rx9070", name="0.1.84-linux-x86_64-hip-rx9070")
        cuda = component("0.1.84", "cuda", "cuda13", name="0.1.84-linux-x86_64-cuda-cuda13")
        old_hip = component("0.1.83", "hip", "rx9070", name="0.1.83-linux-x86_64-hip-rx9070")
        other_variant = component("0.1.84", "hip", "rx6000", name="0.1.84-linux-x86_64-hip-rx6000")
        items = [target, prev_hip, cuda, old_hip, other_variant]
        with mock.patch.object(ec, "scan", return_value=(items, [])), \
                mock.patch.object(ec, "pinned_folder", return_value=None), \
                mock.patch.object(ec, "previous_folder", return_value=None), \
                mock.patch("strata_control.folder_use.in_use", return_value=False), \
                mock.patch("strata_control.longpath.long_path", side_effect=lambda path: path), \
                mock.patch.object(se.shutil, "rmtree") as remove:
            removed = se._prune(Path("/not-used"), "q4_lite", target.root.name)
        self.assertEqual(removed, [old_hip.root.name])
        self.assertEqual([call.args[0] for call in remove.call_args_list], [old_hip.root])
        self.assertNotIn(cuda.root.name, removed)
        self.assertNotIn(other_variant.root.name, removed)


if __name__ == "__main__":
    unittest.main()
