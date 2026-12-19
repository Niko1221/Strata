"""The image disk cache's folder for a NemoChonk start (nemochonk_kind.image_cache_dir_args)."""
from __future__ import annotations

import contextlib
import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve import nemochonk_kind  # noqa: E402


class ImageCacheDir(unittest.TestCase):
    ENV = {"XDG_STATE_HOME": "/st"}

    def args(self, args):
        with contextlib.redirect_stdout(io.StringIO()):
            return nemochonk_kind.image_cache_dir_args(args, environ=self.ENV)

    def test_a_start_that_asks_for_the_cache_gets_a_folder_per_projector(self):
        out = self.args(["--mmproj", "/m/mmproj Nano BF16.gguf", "--image-cache-disk-mib", "4096"])
        self.assertEqual(out[-2], "--image-cache-dir")
        self.assertEqual(Path(out[-1]).name, "mmproj_Nano_BF16.gguf")
        self.assertEqual(Path(out[-1]).parent.name, "images")

    def test_nothing_changes_without_the_option_or_with_zero(self):
        for args in (["--mmproj", "/m/p.gguf"], ["--mmproj", "/m/p.gguf", "--image-cache-disk-mib", "0"],
                     ["--image-cache-disk-mib", "4096"]):
            self.assertEqual(self.args(list(args)), args)

    def test_a_folder_in_the_config_is_kept(self):
        args = ["--mmproj", "/m/p.gguf", "--image-cache-disk-mib", "4096", "--image-cache-dir", "/mine"]
        self.assertEqual(self.args(list(args)), args)


if __name__ == "__main__":
    unittest.main()
