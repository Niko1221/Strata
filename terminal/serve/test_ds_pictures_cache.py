"""DsPictures keeps resized pictures between turns: same output, one decode per picture, bounded memory."""
from __future__ import annotations

import io
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from PIL import Image  # noqa: E402

from serve import ds_pictures  # noqa: E402

TOKEN = 7


def png(w: int, h: int, seed: int) -> bytes:
    im = Image.new("RGB", (w, h), ((seed * 37) % 256, (seed * 73) % 256, (seed * 113) % 256))
    px = im.load()
    for y in range(0, h, 9):
        for x in range(0, w, 9):
            px[x, y] = ((x + seed) & 255, (y * 3) & 255, (x ^ y) & 255)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


class DsPicturesCache(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pics = [png(640, 400, i) for i in range(3)]
        self.ids = [1, TOKEN, 2, TOKEN, 3, TOKEN, 4]

    def tearDown(self):
        self.tmp.cleanup()

    def build_bytes(self, vision) -> tuple[list[int], bytes]:
        ids, path = vision.build(list(self.ids), list(self.pics))
        try:
            return ids, Path(path).read_bytes()
        finally:
            os.unlink(path)

    def test_repeat_turn_decodes_once_and_writes_the_same_file(self):
        vision = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        fresh = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        real_decode = ds_pictures.DsPictures.decode
        with mock.patch.object(ds_pictures.DsPictures, "decode", side_effect=real_decode) as decode:
            first = self.build_bytes(vision)
            second = self.build_bytes(vision)
            self.assertEqual(decode.call_count, 3)
        self.assertEqual(first, second)
        self.assertEqual(first, self.build_bytes(fresh))

    def test_count_only_uses_the_kept_size(self):
        vision = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        full_ids, _ = self.build_bytes(vision)
        with mock.patch.object(ds_pictures.DsPictures, "decode", side_effect=AssertionError("decoded again")):
            ids, path = vision.build(list(self.ids), list(self.pics), count_only=True)
        self.assertIsNone(path)
        self.assertEqual(ids, full_ids)

    def test_least_recently_used_picture_leaves_past_the_budget(self):
        vision = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        pic0 = vision.prepare(self.pics[0])
        key0 = vision._key(self.pics[0])
        one = vision._entry_bytes(key0, pic0)
        self.assertGreater(one, len(pic0[2]))
        self.assertEqual(vision._prepared_bytes, one)
        with mock.patch.object(ds_pictures, "CACHE_BYTES", 2 * one):
            vision.prepare(self.pics[1])
            vision.prepare(self.pics[0])          # most recent again
            vision.prepare(self.pics[2])          # evicts pics[1]
            self.assertLessEqual(vision._prepared_bytes, 2 * one)
            self.assertIsNotNone(vision._cached(key0))
            self.assertIsNone(vision._cached(vision._key(self.pics[1])))
            self.assertIsNotNone(vision._cached(vision._key(self.pics[2])))

    def test_unload_and_stop_release_cached_pictures(self):
        vision = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        vision.prepare(self.pics[0])
        self.assertGreater(vision._prepared_bytes, 0)
        self.assertEqual(len(vision._prepared), 1)
        vision.unload()
        self.assertEqual(vision._prepared_bytes, 0)
        self.assertEqual(len(vision._prepared), 0)

        vision.prepare(self.pics[1])
        self.assertGreater(vision._prepared_bytes, 0)
        vision.stop()
        self.assertEqual(vision._prepared_bytes, 0)
        self.assertEqual(len(vision._prepared), 0)

    def test_concurrent_misses_produce_identical_output_and_consistent_accounting(self):
        vision = ds_pictures.DsPictures(image_token=TOKEN, tmp_dir=self.tmp.name)
        n_threads = 8
        barrier = threading.Barrier(n_threads)
        results: list[tuple[int, int, bytes] | None] = [None] * n_threads
        errors: list[BaseException] = []

        def worker(idx: int) -> None:
            try:
                barrier.wait(timeout=5.0)
                results[idx] = vision.prepare(self.pics[idx % 2])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,)) for i in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)

        self.assertEqual(errors, [])
        self.assertEqual(len(vision._prepared), 2)
        expected_bytes = sum(vision._entry_bytes(k, v) for k, v in vision._prepared.items())
        self.assertEqual(vision._prepared_bytes, expected_bytes)
        for i in range(n_threads):
            self.assertEqual(results[i], results[i % 2])

    def test_min_pixels_enlargement_is_isolated_per_instance_and_budgeted(self):
        small = png(64, 64, 9)
        no_min = ds_pictures.DsPictures(image_token=TOKEN, min_pixels=0, tmp_dir=self.tmp.name)
        with_min = ds_pictures.DsPictures(image_token=TOKEN, min_pixels=544 * 544, tmp_dir=self.tmp.name)

        w0, h0, rgb0 = no_min.prepare(small)
        w1, h1, rgb1 = with_min.prepare(small)
        self.assertEqual((w0, h0), (84, 84))
        self.assertEqual((w1, h1), (546, 546))
        self.assertEqual(len(rgb0), 84 * 84 * 3)
        self.assertEqual(len(rgb1), 546 * 546 * 3)
        self.assertEqual(
            with_min._prepared_bytes,
            with_min._entry_bytes(with_min._key(small), (w1, h1, rgb1)),
        )
        # Repeat count_only reuses the enlarged 546x546 span without re-decoding
        with mock.patch.object(ds_pictures.DsPictures, "decode", side_effect=AssertionError("decoded again")):
            ids, path = with_min.build([1, TOKEN, 2], [small], count_only=True)
        self.assertIsNone(path)
        self.assertEqual(len(ids), 2 + ds_pictures.span_length(546, 546))


if __name__ == "__main__":
    unittest.main()
