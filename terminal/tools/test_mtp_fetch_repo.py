"""mtp_fetch.py --repo (#6058): read the MTP tensors from another BF16 checkpoint's repository (a finetune that keeps them
in its own repo). The URL gets its closing slash, and a run on another repository is not "pinned": the pinned
revision's tensor hashes do not apply to it.

    python -m unittest tools/test_mtp_fetch_repo.py -v
"""
import sys
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mtp_fetch as M  # noqa: E402


class RepoOption(unittest.TestCase):
    def run_main(self, *extra):
        old = M.REPO
        seen = {}
        try:
            with mock.patch.object(sys, "argv", ["mtp_fetch.py", "inventory", "--out", "unused", *extra]), \
                    mock.patch.object(M, "exit_with_parent"), \
                    mock.patch.object(M, "resolve_repo", lambda: seen.update(repo=M.REPO)), \
                    mock.patch.object(M, "inventory", lambda out: seen.update(inventory=out)):
                M.main()
            return seen, M.pinned()
        finally:
            M.REPO = old

    def test_another_repository_gets_its_closing_slash_and_is_not_pinned(self):
        for given in ("https://huggingface.co/u/finetune/resolve/main", "https://huggingface.co/u/finetune/resolve/main/"):
            with self.subTest(given=given):
                seen, pinned = self.run_main("--repo", given)
                self.assertEqual(seen["repo"], "https://huggingface.co/u/finetune/resolve/main/")
                self.assertFalse(pinned)

    def test_without_the_option_the_pinned_revision_is_read(self):
        seen, pinned = self.run_main()
        self.assertEqual(seen["repo"], M.PINNED)
        self.assertTrue(pinned)

    def test_family_qwen4_selects_pinned_qwen4_repo_and_pins(self):
        for fam in ("qwen4-35b-a3b", "qwen4"):
            with self.subTest(family=fam), mock.patch.dict(M.os.environ, {"HF_ENDPOINT": "", "STRATA_SOURCE": ""}):
                seen, pinned = self.run_main("--family", fam)
                self.assertEqual(
                    seen["repo"],
                    f"https://huggingface.co/{M.QWEN4_REPO}/resolve/{M.QWEN4_REVISION}/",
                )
                self.assertTrue(pinned)

    def test_family_qwen4_honours_hf_endpoint_and_modelscope(self):
        with mock.patch.dict(M.os.environ, {"HF_ENDPOINT": "https://hf-mirror.example/", "STRATA_SOURCE": ""}):
            seen, pinned = self.run_main("--family", "qwen4-35b-a3b")
            self.assertEqual(
                seen["repo"],
                f"https://hf-mirror.example/{M.QWEN4_REPO}/resolve/{M.QWEN4_REVISION}/",
            )
            self.assertTrue(pinned)
        with mock.patch.dict(M.os.environ, {"STRATA_SOURCE": "modelscope", "MODELSCOPE_ENDPOINT": ""}):
            seen, pinned = self.run_main("--family", "qwen4")
            self.assertEqual(
                seen["repo"],
                f"https://www.modelscope.cn/models/{M.QWEN4_REPO}/resolve/master/",
            )
            self.assertTrue(pinned)

    def test_family_and_repo_cannot_be_combined(self):
        with self.assertRaises(SystemExit) as ctx:
            self.run_main("--family", "qwen4", "--repo", "https://huggingface.co/u/finetune/resolve/main/")
        self.assertEqual(ctx.exception.code, 2)

    def test_repo_label_extracts_checkpoint_and_revision(self):
        self.assertEqual(
            M.repo_label(f"https://huggingface.co/{M.QWEN4_REPO}/resolve/{M.QWEN4_REVISION}/"),
            f"{M.QWEN4_REPO} @ {M.QWEN4_REVISION[:12]}",
        )
        self.assertEqual(
            M.repo_label(f"https://www.modelscope.cn/models/{M.QWEN4_REPO}/resolve/master/"),
            f"{M.QWEN4_REPO} @ master",
        )


if __name__ == "__main__":
    unittest.main()
