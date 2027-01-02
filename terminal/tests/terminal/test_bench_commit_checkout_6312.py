"""#6312 (closed 11-30 with the benchmark items): `strata bench run` from a plain git checkout said "the Strata commit is unknown" and marked the run nonconforming.

The client lives in <checkout>/terminal, so bench_facts.ROOT has no .git; the commit lookup looked there only. It now also takes the checkout one level up (the folder that holds
terminal/ and engine/), and `build_kind` says "source" for it.
"""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import bench_facts


def git(folder: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(folder), *args], capture_output=True, text=True, check=True).stdout.strip()


class CheckoutCommit(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.repo = Path(self.tmp.name) / "Strata"
        (self.repo / "terminal").mkdir(parents=True)
        (self.repo / "engine").mkdir()
        (self.repo / "README.md").write_text("x")
        git(self.repo, "init", "-q")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "add", "-A")
        git(self.repo, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x")
        self.commit = git(self.repo, "rev-parse", "HEAD")

    def test_the_client_folder_inside_a_checkout_finds_the_commit(self):
        self.assertEqual(bench_facts.checkout_root(self.repo / "terminal"), self.repo)
        self.assertEqual(bench_facts.git_commit(self.repo / "terminal"), self.commit)

    def test_the_checkout_itself_still_works(self):
        self.assertEqual(bench_facts.git_commit(self.repo), self.commit)

    def test_a_release_archive_with_a_commit_file_still_uses_it(self):
        folder = Path(self.tmp.name) / "release" / "terminal"
        folder.mkdir(parents=True)
        (folder / "COMMIT").write_text("ab" * 20)
        self.assertIsNone(bench_facts.checkout_root(folder))
        self.assertEqual(bench_facts.git_commit(folder), "ab" * 20)

    def test_an_install_inside_somebody_elses_repository_is_not_a_checkout(self):
        other = Path(self.tmp.name) / "dotfiles"
        (other / "strata" / "terminal").mkdir(parents=True)
        git(other, "init", "-q")
        self.assertIsNone(bench_facts.checkout_root(other / "strata" / "terminal"))
        self.assertIsNone(bench_facts.checkout_root(other / "terminal"), "no engine/ beside it: not Strata's layout")

    def test_this_very_checkout_is_found_from_the_clients_own_folder(self):
        here = bench_facts.ROOT                                   # terminal/ of the tree these tests run from (a checkout in CI and in the worktrees; an archive has no .git)
        found = bench_facts.checkout_root(here)
        if found is not None:
            self.assertTrue((found / ".git").exists() and (found / "engine").is_dir() or found == here)
            self.assertRegex(bench_facts.git_commit(here) or "", r"^[0-9a-f]{40}$")


if __name__ == "__main__":
    unittest.main()
