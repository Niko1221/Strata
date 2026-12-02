"""The standard benchmark's commit lookup. Since the 0.2.16 layout the runner lives in terminal/, one level under the
repository root, and the lookup looked for terminal/.git only: every run from a source checkout recorded
strata_commit null (status nonconforming, "the Strata commit is unknown") and build_kind "release". The other tests
replace git_commit with a mock, so none of them saw it."""
from __future__ import annotations

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from strata_cli import bench_facts as bf

COMMIT = "0123456789abcdef0123456789abcdef01234567"


class CheckoutLayout(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def test_runner_one_level_under_the_repository_root(self):
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        terminal = repo / "terminal"
        terminal.mkdir()
        self.assertTrue(bf.in_checkout(terminal))
        with mock.patch.object(bf, "run_cmd", return_value=COMMIT + "\n") as run:
            self.assertEqual(bf.git_commit(terminal), COMMIT)
        self.assertEqual(run.call_args[0][0], ["git", "-C", str(terminal), "rev-parse", "HEAD"])

    def test_a_worktree_has_a_git_file(self):
        repo = self.tmp / "wt"
        repo.mkdir()
        (repo / ".git").write_text("gitdir: elsewhere\n", encoding="utf-8")   # `git worktree add` writes a file, not a folder
        (repo / "terminal").mkdir()
        self.assertTrue(bf.in_checkout(repo / "terminal"))

    def test_release_install_reads_its_commit_file(self):
        install = self.tmp / "install" / "terminal"
        install.mkdir(parents=True)
        (install / "COMMIT").write_text(COMMIT + "\n", encoding="utf-8")
        self.assertFalse(bf.in_checkout(install))
        with mock.patch.object(bf, "run_cmd") as run:
            self.assertEqual(bf.git_commit(install), COMMIT)
        run.assert_not_called()

    def test_neither(self):
        folder = self.tmp / "plain" / "terminal"
        folder.mkdir(parents=True)
        self.assertFalse(bf.in_checkout(folder))
        self.assertIsNone(bf.git_commit(folder))


class ThisCheckout(unittest.TestCase):
    def test_the_runner_finds_this_checkouts_commit(self):
        # no mock: the lookup as the runner makes it, from the folder it really lives in
        try:
            head = subprocess.run(["git", "-C", str(bf.ROOT), "rev-parse", "HEAD"], capture_output=True, text=True,
                                  timeout=15).stdout.strip().lower()
        except (OSError, subprocess.SubprocessError):
            head = ""
        if not bf.HEX40.match(head):
            self.skipTest("not run from a git checkout")
        self.assertTrue(bf.in_checkout())
        self.assertEqual(bf.git_commit(), head)


if __name__ == "__main__":
    unittest.main()
