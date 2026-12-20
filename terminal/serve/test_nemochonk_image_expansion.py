"""NemoChonk pictures: the chat template writes one [IMG] per picture, and the ncx engine (engine/src/nemochonk/ncx/ncx_serve.inc) requires one [IMG] per encoder
grid cell: each grid row of [IMG]s ends with [IMG_BREAK] and the picture ends with [IMG_END] (ncx_vision.hpp, ncx_vision.cu's ncx_vision_image_tokens).  Serve expands
each placeholder with the grid the engine computes from the written file (ncx_load_image_rgb: longer side at most 1540, scaled sides rounded half away from zero,
then rounded up to a multiple of 28)."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

TERMINAL = Path(__file__).resolve().parents[1]
if str(TERMINAL) not in sys.path:
    sys.path.insert(0, str(TERMINAL))

from serve import nemochonk_kind  # noqa: E402

IMG, IMG_BREAK, IMG_END = 10, 12, 13


class ImageGrid(unittest.TestCase):
    def test_grid_follows_the_engine_resize_rule(self):
        cases = [
            ((1, 1), (1, 1)),
            ((64, 64), (3, 3)),
            ((256, 256), (10, 10)),
            ((760, 250), (9, 28)),
            ((600, 300), (11, 22)),
            ((320, 176), (7, 12)),
            ((1540, 840), (30, 55)),
            ((3080, 57), (2, 55)),      # 57 / (3080 / 1540) = 28.5: rounds to 29 (half away from zero) -> 2 rows; round-half-even would give 28 -> 1 row
            ((3840, 2160), (31, 55)),
        ]
        for (w, h), want in cases:
            self.assertEqual(nemochonk_kind.image_grid(w, h), want, (w, h))

    def test_the_reported_1650_token_picture_counts_1650_cells(self):
        rows, cols = nemochonk_kind.image_grid(1540, 840)
        self.assertEqual(rows * cols, 1650)


class Expansion(unittest.TestCase):
    def test_layout_is_rows_of_img_then_break_and_ends_with_img_end(self):
        self.assertEqual(nemochonk_kind.image_tokens(1, 1), [IMG, IMG_END])
        self.assertEqual(nemochonk_kind.image_tokens(2, 3), [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END])

    def test_each_placeholder_takes_its_pictures_grid_in_prompt_order(self):
        ids = [1, 3, IMG, 4, 5, IMG, 6]
        three_by_three = [IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END]
        got = nemochonk_kind.expand_images(ids, [(64, 64), (1, 1)])
        self.assertEqual(got, [1, 3, *three_by_three, 4, 5, IMG, IMG_END, 6])
        self.assertEqual(got.count(IMG), 9 + 1)
        self.assertEqual(got.count(IMG_END), 2)
        self.assertEqual(ids, [1, 3, IMG, 4, 5, IMG, 6])            # the prompt the caller passed stays as it was

    def test_a_placeholder_count_that_differs_from_the_picture_count_is_refused(self):
        with self.assertRaises(ValueError):
            nemochonk_kind.expand_images([1, 3, 4], [(64, 64)])      # a picture without its placeholder
        with self.assertRaises(ValueError):
            nemochonk_kind.expand_images([1, IMG, IMG], [(64, 64)])   # two placeholders for one picture


class PictureSize(unittest.TestCase):
    def test_size_comes_from_the_written_file(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.png"
            Image.new("RGB", (64, 40), "red").save(p)
            self.assertEqual(nemochonk_kind.picture_size(p), (64, 40))

    def test_an_unreadable_picture_is_a_value_error(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "bad.png"
            p.write_bytes(b"not a picture")
            with self.assertRaises(ValueError):
                nemochonk_kind.picture_size(p)


class ServerHook(unittest.TestCase):
    def test_it_expands_with_the_sizes_of_the_written_files(self):
        from types import SimpleNamespace
        from PIL import Image
        from serve import server as srv
        svc = object.__new__(srv.Service)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "p.png"
            Image.new("RGB", (64, 40), "red").save(p)                   # 64 x 40 -> 2 rows x 3 cols
            svc.embeddings = SimpleNamespace(hy4=[str(p)])
            got = svc._expand_nemochonk_images([3, IMG, 4], [str(p)])
            self.assertEqual(got, [3, IMG, IMG, IMG, IMG_BREAK, IMG, IMG, IMG, IMG_END, 4])
            self.assertTrue(p.exists())
            self.assertEqual(svc.embeddings.hy4, [str(p)])

    def test_a_mismatch_deletes_the_written_files_before_raising(self):
        from types import SimpleNamespace
        from PIL import Image
        from serve import server as srv
        svc = object.__new__(srv.Service)
        with tempfile.TemporaryDirectory() as td:
            paths = []
            for name in ("a.png", "b.png"):
                p = Path(td) / name
                Image.new("RGB", (8, 8), "blue").save(p)
                paths.append(p)
            svc.embeddings = SimpleNamespace(hy4=[str(p) for p in paths])
            with self.assertRaises(ValueError):
                svc._expand_nemochonk_images([1, IMG], [str(p) for p in paths])      # one placeholder for two pictures
            self.assertFalse(any(p.exists() for p in paths))
            self.assertIsNone(svc.embeddings.hy4)


if __name__ == "__main__":
    unittest.main()
