"""0.2.25 (item 34, found with #6312): the hand-over's "am I a source checkout?" looked for .git inside terminal/, which a real checkout never has (.git sits one folder up), so a
source checkout was handed over to a newer installed Control after all. test_handover.py only mocked the function to True; these use real folders."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import handover


def git_init(folder: Path) -> None:
    subprocess.run(["git", "-C", str(folder), "init", "-q"], check=True, capture_output=True)


class CheckoutDetection(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.base = Path(self.tmp.name)

    def checkout(self) -> Path:
        repo = self.base / "Strata"
        (repo / "terminal" / "strata_cli").mkdir(parents=True)
        (repo / "engine").mkdir()
        git_init(repo)
        return repo

    def test_the_terminal_folder_of_a_checkout_is_a_checkout(self):
        repo = self.checkout()
        self.assertEqual(handover.checkout_root(repo / "terminal"), repo)

    def test_a_bundle_without_git_is_not(self):
        bundle = self.base / "bundle" / "terminal"
        bundle.mkdir(parents=True)
        self.assertIsNone(handover.checkout_root(bundle))

    def test_an_install_inside_somebody_elses_repository_is_not(self):
        other = self.base / "dotfiles"
        (other / "strata" / "terminal").mkdir(parents=True)
        git_init(other)
        self.assertIsNone(handover.checkout_root(other / "strata" / "terminal"))
        (other / "terminal").mkdir()
        self.assertIsNone(handover.checkout_root(other / "terminal"), "no engine/ beside it: not Strata's layout")

    def test_running_from_checkout_uses_the_real_location_of_the_module(self):
        repo = self.checkout()
        fake_module = repo / "terminal" / "strata_cli" / "handover.py"
        fake_module.write_text("")
        with mock.patch.object(handover, "__file__", str(fake_module)):
            self.assertTrue(handover.running_from_checkout())
        bundle = self.base / "bundle" / "terminal" / "strata_cli"
        bundle.mkdir(parents=True)
        (bundle / "handover.py").write_text("")
        with mock.patch.object(handover, "__file__", str(bundle / "handover.py")):
            self.assertFalse(handover.running_from_checkout())


if __name__ == "__main__":
    unittest.main()
