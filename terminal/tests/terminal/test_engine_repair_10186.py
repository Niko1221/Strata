"""#10186: a damaged installed engine (a corrupt or partial download) made the model fail to load until the person deleted the engine folder by hand.

The signed feed's hashes are the truth: an installed folder whose manifest matches the feed but whose files do not (one file cut short or changed)
was counted as "already installed byte for byte", so Update engine switched to it, the start refused it, and the new copy was thrown away. Now the
check names the damaged copy, the update downloads a clean one (archive hash, manifest hash, signature, every file) and replaces the damaged folder."""
from __future__ import annotations

import shutil
from pathlib import Path

from strata_control import engine_component as ec, updater
from tests.terminal import update_fixture as fx
from tests.terminal import test_updater as tu


class DamagedEngine(tu.UpdaterCase):
    def install_published(self, folder: Path) -> Path:
        """The feed's own package folder, copied into the component folder: the same manifest (and signature) as the feed."""
        target = self.components / "engine" / folder.name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(folder, target)
        return target

    def damage(self, target: Path) -> str:
        library = next(p for p in target.iterdir() if p.name.startswith(("cudart", "libcudart", "libggml")))
        body = bytearray(library.read_bytes())
        body[5] ^= 0xFF                                    # same size, one byte changed: only the hash can tell
        library.write_bytes(bytes(body))
        return library.name

    def test_the_check_names_a_damaged_copy_that_matches_the_feeds_manifest(self):
        (folder,) = self.publish(("0.1.46", fx.GOOD_ENGINE))
        target = self.install_published(folder)
        name = self.damage(target)
        report = updater.check(self.ctx())["engine"]
        self.assertEqual([d["folder"] for d in report["damaged"]], [target.name])
        self.assertIn(name, report["damaged"][0]["problem"])
        self.assertIn("SHA-256", report["damaged"][0]["problem"])
        self.assertEqual(report["status"], "install", "nothing usable is installed, so the update installs")

    def test_update_replaces_the_damaged_copy_with_a_clean_one_of_the_same_version(self):
        (folder,) = self.publish(("0.1.46", fx.GOOD_ENGINE))
        target = self.install_published(folder)
        self.damage(target)
        out = updater.run_update(self.ctx(), control=False)
        self.assertEqual(out["results"][0]["status"], "updated", out)
        self.assertEqual(len(self.archive_requests()), 1, "the clean copy was downloaded from the feed")
        self.assertEqual(self.resolved(), "0.1.46")
        ec.verify(ec.read_manifest(target), full=True)       # every file of the folder is the feed's again (it raises otherwise)
        self.assertEqual(self.engine_folders(), [target.name], "the damaged copy is gone, nothing is left beside it")
        self.assertFalse((self.components / "engine" / ".rejected").exists())
        again = updater.check(self.ctx())["engine"]
        self.assertEqual((again["status"], again.get("damaged")), ("current", None))

    def test_a_damaged_newest_engine_is_downloaded_even_when_an_older_good_one_is_in_use(self):
        """The reported case: 0.1.83 works, 0.1.84 is damaged. The update must not "switch" to the damaged copy it already holds."""
        self.install_current("0.1.45")
        (folder,) = self.publish(("0.1.46", fx.GOOD_ENGINE))
        target = self.install_published(folder)
        self.damage(target)
        self.assertEqual(ec.resolve(self.components, backend=self.family["backend"], full=True).version, "0.1.45", "a start passes over the damaged copy")
        report = updater.check(self.ctx())["engine"]
        self.assertEqual(report["status"], "available")
        self.assertNotIn("installed_locally", report)
        self.assertGreater(report["download_bytes"], 0)
        self.assertEqual([d["version"] for d in report["damaged"]], ["0.1.46"])
        out = updater.run_update(self.ctx(), control=False)
        self.assertEqual(out["results"][0]["status"], "updated", out)
        self.assertEqual(self.resolved(), "0.1.46")
        ec.verify(ec.read_manifest(target), full=True)

    def test_a_clean_installed_copy_is_not_reported_and_not_downloaded_again(self):
        (folder,) = self.publish(("0.1.46", fx.GOOD_ENGINE))
        self.install_published(folder)
        report = updater.check(self.ctx())["engine"]
        self.assertEqual(report["status"], "current")
        self.assertNotIn("damaged", report)
        out = updater.run_update(self.ctx(), control=False)
        self.assertEqual(self.archive_requests(), [], out)



