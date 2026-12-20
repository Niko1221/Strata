"""#6278 (and #5940, #5819): `strata launch` took seconds per key on some PCs. Every screen asks which engine is installed on every paint
(the step list asks whether the Drafting step exists: Catalog.installed_backend -> engine_component.status), and status() read the engine's whole
entrypoint (171 MB on Windows CUDA) to check its SHA-256 each time: 120 ms per call here with the file in the cache, seconds on a slow disk or with a
virus checker, and several calls per key. The check is made once per file as it is on disk.
The other half of the cost is the walk itself: proving a package complete walks the file list of every installed package. On the AMD Windows
PC this was measured on that is 9 engine packages and 5 model-shape engines: one question walked 6,375 manifest entries and cost 1.35 s
(1.40-1.48 s per Down key in 0.2.30, 30-109 ms once the report is kept), and a package costs some 50 ms whether its list has 5 files or 1,050.
That question - "which engine is installed" - is now answered from a report the Catalog keeps, and the report is kept while the components folder
says the same thing as it did then: a fingerprint of the package manifests, the model shapes and the update state file (the rule #7614 uses for
`strata update`, strata_control/updater.py:638-664). An install, an update, a rollback and a new shape's engine change that fingerprint and so ask again."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_control import engine_component as ec
from tests.terminal.launch_support import HW_12, Home, catalog
from tests.terminal.test_engine_component import make_package, rewrite, speak_about_pc
from tests.terminal.test_launch_tui import Base, make_ctx, press

REPORT = {"usable": True, "engine": {"backend": "hip", "root": "C:/strata-engine", "exe": "C:/strata-engine/strata.exe",
                                      "version": "0.1.78.37"}}


class QuickCheckReadsTheEntrypointOnce(unittest.TestCase):
    def setUp(self):
        speak_about_pc(self)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.folder = make_package(self.root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        ec._HASHED_OK.clear() if hasattr(ec, "_HASHED_OK") else None

    def test_twenty_listings_read_the_entrypoint_once(self):
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            for _ in range(20):
                self.assertTrue(ec.status(self.root)["usable"])
        self.assertEqual(sha.call_count, 1)

    def test_a_changed_entrypoint_is_read_again_and_refused(self):
        exe = self.folder / ec.read_manifest(self.folder).entrypoint
        self.assertTrue(ec.status(self.root)["usable"])
        data = exe.read_bytes()
        stat = exe.stat()
        exe.write_bytes(bytes([data[0] ^ 1]) + data[1:])             # the same size, other content
        os.utime(exe, ns=(stat.st_atime_ns, stat.st_mtime_ns + 5_000_000_000))
        self.assertFalse(ec.status(self.root)["usable"])

    def test_a_start_still_reads_every_file(self):
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            for _ in range(3):
                ec.resolve(self.root, full=True)
        self.assertEqual(sha.call_count, 3 * 3)                      # entrypoint, runtime library and BUILD.json, each time


class AStartHashesTheEngineItPicksOnly(unittest.TestCase):
    """#7622: a start hashed every installed copy that fits the PC (13 copies: 13 s with the GPU idle). The copies that are not picked are only looked at
    (files there, sizes right); the picked one is read in full, and a picked copy that fails its hash hands over to the next best."""

    def setUp(self):
        speak_about_pc(self)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.root = Path(self.dir.name)
        self.folders = {v: make_package(self.root, version=v, backend="cuda") for v in ("0.1.44", "0.1.45", "0.1.46")}
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        ec._HASHED_OK.clear()

    def test_three_copies_cost_one_copys_hash(self):
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            picked = ec.resolve(self.root, full=True)
        self.assertEqual(picked.version, "0.1.46")
        self.assertEqual(sha.call_count, 3)                          # entrypoint, runtime library and BUILD.json of ONE copy

    def test_a_broken_newest_copy_is_refused_and_the_next_one_is_read_in_full(self):
        exe = self.folders["0.1.46"] / ec.read_manifest(self.folders["0.1.46"]).entrypoint
        data = exe.read_bytes()
        exe.write_bytes(bytes([data[0] ^ 1]) + data[1:])             # the same size, other content: only a hash sees it
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            picked = ec.resolve(self.root, full=True)
        self.assertEqual(picked.version, "0.1.45")
        self.assertEqual(sha.call_count, 2 + 3)                      # the broken copy stops at its entrypoint (read twice: a failed hash is read again once), then the next copy is read whole

    def test_every_copy_broken_is_still_an_integrity_error(self):
        for folder in self.folders.values():
            exe = folder / ec.read_manifest(folder).entrypoint
            data = exe.read_bytes()
            exe.write_bytes(bytes([data[0] ^ 1]) + data[1:])
        with self.assertRaises(ec.EngineIntegrityError) as caught:
            ec.resolve(self.root, full=True)
        self.assertEqual(str(caught.exception).count("does not match its recorded SHA-256"), 3)

    def test_a_copy_with_a_wrong_size_is_refused_without_a_hash(self):
        exe = self.folders["0.1.46"] / ec.read_manifest(self.folders["0.1.46"]).entrypoint
        exe.write_bytes(exe.read_bytes() + b"x")
        real = ec._sha256
        with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
            picked = ec.resolve(self.root, full=True)
        self.assertEqual((picked.version, sha.call_count), ("0.1.45", 3))


class InstalledEngineAnswerIsCached(unittest.TestCase):
    """The per-key lag (#6278 follow-up): Catalog.installed_backend called engine_component.status on every paint, even after the
    entrypoint's hash was cached. The backend, the engine root and the step list read one report until the engine changes."""

    def test_the_backend_and_root_share_one_scan_and_forget_reads_again(self):
        from tests.terminal.launch_support import Home, catalog
        report = {"usable": True, "engine": {"backend": "hip", "root": "/engine"}}
        with Home():
            with mock.patch("strata_control.engine_component.status", return_value=report) as status:
                cat = catalog()
                for _ in range(20):
                    self.assertEqual(cat.installed_backend(), "hip")
                self.assertEqual(cat.installed_engine_root(), "/engine")
                self.assertEqual(status.call_count, 1)
                cat.forget_engine()
                self.assertEqual(cat.installed_backend(), "hip")
                self.assertEqual(status.call_count, 2)


class WizardKeysDoNotReadTheEngine(Base):
    def test_twenty_down_keys_on_the_screens_read_the_entrypoint_at_most_once(self):
        root = Path(os.environ["STRATA_COMPONENTS_DIR"])
        make_package(root, backend="cuda")
        p = mock.patch.dict(os.environ, {ec.ENV_BACKEND: "cuda"})
        p.start()
        self.addCleanup(p.stop)
        speak_about_pc(self)
        real = ec._sha256
        ctx = make_ctx()
        ctx.settings.family, ctx.settings.model = "qwen", "IQ3_XXS"

        async def case(app, pilot, ctx):
            with mock.patch.object(ec, "_sha256", side_effect=real) as sha:
                for step in ("model", "context", "pictures", "parallel", "tuning", "advanced", "access"):
                    app.goto(step)
                    await pilot.pause(0.1)
                    await press(pilot, *(["down"] * 20), pause=0.0)
                self.assertLessEqual(sha.call_count, 1)
        self.run_app(case, ctx=ctx)


class TheEngineQuestionIsAskedOnce(Base):
    """Forty keys on the steps, with the hashes already kept (the test above): what is left is the walk of the package lists.
    It happens once for a run of the screens, not once per key."""

    def setUp(self):
        super().setUp()
        self.status = mock.Mock(return_value=REPORT)
        p = mock.patch("strata_control.engine_component.status", self.status)
        p.start()
        self.addCleanup(p.stop)

    def test_moving_about_the_screens_walks_the_packages_once(self):
        ctx = make_ctx()

        async def case(app, pilot, ctx):
            await press(pilot, *[("enter" if i % 2 else "down") for i in range(14)], pause=0.05)
            self.assertEqual(ctx.catalog.installed_backend(), "hip")           # and the answer is the real one
            self.assertGreaterEqual(self.status.call_count, 1)                 # it really did ask, once
            self.assertLessEqual(self.status.call_count, 2)                    # not once per key
        self.run_app(case, ctx=ctx)


class TheCatalogKeepsTheReport(unittest.TestCase):
    def setUp(self):
        self.home = Home().__enter__()
        self.addCleanup(self.home.__exit__, None, None, None)
        self.status = mock.Mock(return_value=REPORT)
        p = mock.patch("strata_control.engine_component.status", self.status)
        p.start()
        self.addCleanup(p.stop)
        self.cat = catalog(HW_12)
        self.root = Path(os.environ["STRATA_COMPONENTS_DIR"])              # what engine_world() and engine_report() read

    def test_the_engine_is_asked_once_however_often_the_screens_ask(self):
        for _ in range(30):
            self.cat.installed_backend()
            self.cat.installed_engine_root()
            self.cat.reader_state()
        self.assertEqual(self.status.call_count, 1)
        self.assertEqual(self.cat.installed_backend(), "hip")
        self.assertEqual(self.cat.installed_engine_root(), "C:/strata-engine")
        self.assertEqual(self.cat.engine_report(fresh=True)["engine"]["exe"], "C:/strata-engine/strata.exe")
        self.assertEqual(self.status.call_count, 2)                            # fresh=True asks now

    def test_a_caller_editing_its_copy_does_not_change_the_next_one(self):
        rep = self.cat.engine_report()
        rep["usable"] = False
        rep["engine"]["exe"] = "changed by a caller"
        again = self.cat.engine_report()
        self.assertTrue(again["usable"])
        self.assertEqual(again["engine"]["exe"], "C:/strata-engine/strata.exe")
        self.assertEqual(self.status.call_count, 1)

    def test_a_report_that_could_not_be_made_is_not_kept(self):
        self.status.side_effect = OSError("the components folder could not be read")
        self.assertIsNone(self.cat.installed_backend())
        self.status.side_effect = None
        self.assertEqual(self.cat.installed_backend(), "hip")
        self.assertEqual(self.status.call_count, 2)                            # no "there is no engine" is remembered

    def test_a_report_that_is_not_shaped_like_one_is_not_kept(self):
        self.status.return_value = "not a report"
        self.assertIsNone(self.cat.installed_backend())
        self.status.return_value = REPORT
        self.assertEqual(self.cat.installed_backend(), "hip")
        self.assertEqual(self.status.call_count, 2)

    def test_a_new_engine_package_asks_again(self):
        self.cat.installed_backend()
        folder = make_package(self.root, version="0.1.99", backend="cuda")     # an engine installed while the wizard is open
        self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 2)
        shutil.rmtree(folder)                                                 # and taken away again
        self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 3)

    def test_a_rewritten_manifest_asks_again(self):
        folder = make_package(self.root, backend="cuda")
        self.cat.installed_backend()
        rewrite(folder, min_runtime="0.1.46")                                  # the same folder, a manifest that says something else
        self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 2)

    def test_a_changed_update_state_asks_again(self):
        self.cat.installed_backend()
        state = self.root / ec.UPDATE_STATE                                    # the pin a start honours, and the cached "update available" notice
        state.parent.mkdir(parents=True, exist_ok=True)
        state.write_text('{"pin": "0.1.99-windows-x86_64-cuda"}', encoding="utf-8")
        self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 2)

    def test_a_model_shapes_engine_asks_again(self):
        self.cat.installed_backend()
        make_package(self.root / "shapes" / "q4_lite", version="0.1.99", backend="cuda")
        self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 2)

    def test_a_components_folder_that_cannot_be_read_is_asked_every_time(self):
        with mock.patch("strata_control.engine_component.components_dir", mock.Mock(side_effect=OSError("the folder could not be opened"))):
            self.cat.installed_backend()
            self.cat.installed_backend()
        self.assertEqual(self.status.call_count, 2)                            # nothing was compared, so nothing was trusted


class PresetListIsReadOncePerChange(Base):
    """The start screen and the Advanced step's default name list every saved preset on every key; 300 presets cost 60 ms per key."""

    def test_twenty_lists_parse_each_file_once_and_a_change_is_seen(self):
        from strata_cli.launch import settings as S, store
        for i in range(5):
            store.save(S.LaunchSettings(name=f"P{i}", family="qwen", model="IQ3_XXS", context=65536))
        real = S.LaunchSettings.from_dict
        with mock.patch.object(S.LaunchSettings, "from_dict", side_effect=real) as parse:
            for _ in range(20):
                names = sorted(p.name for p in store.list_presets())
            self.assertEqual(names, [f"P{i}" for i in range(5)])
            self.assertEqual(parse.call_count, 5)
            first = store.list_presets()
            first[0].name = "changed by a caller"                   # a caller's edit never reaches the next list
            self.assertNotIn("changed by a caller", [p.name for p in store.list_presets()])
            store.save(S.LaunchSettings(name="P9", family="qwen", model="IQ3_XXS", context=131072))
            self.assertIn("P9", [p.name for p in store.list_presets()])
            store.delete("P0")
            self.assertNotIn("P0", [p.name for p in store.list_presets()])


if __name__ == "__main__":
    unittest.main()
