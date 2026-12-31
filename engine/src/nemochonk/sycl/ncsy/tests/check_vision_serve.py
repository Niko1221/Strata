#!/usr/bin/env python3
"""Serve-protocol check for ncsy's CPU Pixtral vision (--vision PACK --vision-mode cpu).

Drives the line protocol directly (no wrapper): INFO must report images=1, an image=
GEN whose [IMG] (token 10) placeholder count matches the encoder's merged token count
must generate, a mismatched count must be rejected, and text-only generation must keep
working on the same process.

Skipped unless the packs and a PNG are pointed to by environment:
  NCSY_BIN          built strata-nemochonk binary
  NCSY_TEST_PACK    Ultra/Compact .strata pack
  NCSY_TEST_VISION  NemoChonk-Nano-95B-A7B-Vision.strata
  NCSY_TEST_IMAGE   a PNG file (any size; the loader's sizing rule is mirrored below)
"""
import math
import os
import struct
import subprocess
import threading
import unittest
import urllib.parse

BIN = os.environ.get("NCSY_BIN", "")
PACK = os.environ.get("NCSY_TEST_PACK", "")
VISION = os.environ.get("NCSY_TEST_VISION", "")
IMAGE = os.environ.get("NCSY_TEST_IMAGE", "")


def png_dims(path):
    with open(path, "rb") as f:
        head = f.read(24)
    if len(head) < 24 or head[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    return struct.unpack(">II", head[16:24])  # width, height


def merged_tokens(w, h, max_side=1540):
    """Mirror ncx_load_image_rgb's sizing rule (ncx_vision_img.cpp)."""
    ratio = max(h / max_side, w / max_side)
    ww, hh = float(w), float(h)
    if ratio > 1.0:
        ww = math.floor(ww / ratio + 0.5)  # std::round: half away from zero
        hh = math.floor(hh / ratio + 0.5)
    tw = (int(ww) - 1) // 28 * 28 + 28
    th = (int(hh) - 1) // 28 * 28 + 28
    return (tw // 28) * (th // 28)


def _present():
    return all(p and os.path.isfile(p) for p in (BIN, PACK, VISION, IMAGE))


@unittest.skipUnless(_present(), "set NCSY_BIN, NCSY_TEST_PACK, NCSY_TEST_VISION, NCSY_TEST_IMAGE")
class VisionServeTest(unittest.TestCase):
    def setUp(self):
        self.proc = subprocess.Popen(
            [BIN, "--serve", "--model", PACK, "--vision", VISION, "--vision-mode", "cpu",
             "--ctx", "32768", "--chunk", "2048", "--spec", "0"],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1)
        self.lines = []
        self.lock = threading.Lock()

        def reader():
            for line in self.proc.stdout:
                with self.lock:
                    self.lines.append(line.rstrip("\n"))

        self.thread = threading.Thread(target=reader, daemon=True)
        self.thread.start()

    def tearDown(self):
        try:
            self.proc.stdin.write("QUIT\n")
            self.proc.stdin.flush()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=30)
        except Exception:
            self.proc.kill()
        for stream in (self.proc.stdin, self.proc.stdout):
            try:
                stream.close()
            except Exception:
                pass

    def wait_for(self, pred, timeout=900):
        import time
        end = time.time() + timeout
        seen = 0
        while time.time() < end:
            with self.lock:
                fresh = self.lines[seen:]
                seen = len(self.lines)
            for line in fresh:
                if pred(line):
                    return line
                if line.startswith("ERR"):
                    return line
            time.sleep(0.05)
        self.fail(f"timed out waiting for expected serve line; tail: {self.lines[-3:]}")

    def gen(self, ids, max_new=4, image=None):
        parts = [f"GEN {max_new} temperature=0"]
        if image:
            parts.append("image=" + urllib.parse.quote(image, safe="/"))
        parts.append(",".join(str(i) for i in ids))
        self.proc.stdin.write(" ".join(parts) + "\n")
        self.proc.stdin.flush()

    def test_vision_serve(self):
        info = self.wait_for(lambda l: l.startswith("INFO"))
        self.assertIn("images=1", info)
        self.wait_for(lambda l: l.startswith("READY"))

        # Text-only regression on the same process.
        self.gen([1, 2599, 9056, 1398, 10188, 1460])
        done = self.wait_for(lambda l: l.startswith("DONE"))
        self.assertFalse(done.startswith("ERR"), done)

        # Image generation with the exact placeholder count for the test PNG.
        w, h = png_dims(IMAGE)
        ntok = merged_tokens(w, h)
        self.assertGreater(ntok, 0)
        self.gen([1] + [10] * ntok + [32, 198])
        done = self.wait_for(lambda l: l.startswith("DONE"))
        self.assertFalse(done.startswith("ERR"), done)
        self.assertGreaterEqual(int(done.split()[1]), 1)

        # Wrong placeholder count is rejected, not silently misaligned.
        self.gen([1] + [10] * max(0, ntok - 1) + [32], image=IMAGE)
        err = self.wait_for(lambda l: l.startswith("ERR image_token_count"))
        self.assertTrue(err.startswith("ERR image_token_count"), err)


if __name__ == "__main__":
    unittest.main(verbosity=2)
