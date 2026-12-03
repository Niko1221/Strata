"""image_resize_fuzz.py - random picture cases against Pillow, for image_resize_vectors_test (fuzz mode).

    python image_resize_fuzz.py <dir> [count] [seed]      writes <dir>/g<W>x<H>.rgb and <dir>/g<W>x<H>.<tw>x<th>.{resize,pad}.expected.rgb
    image_resize_vectors_test <dir> fuzz                  compares the C++ implementation with them

Needs Pillow and numpy.  The expectations are Pillow's Image.resize(size, Image.BICUBIC) on an 8-bit RGB picture and the pad rule of
resize_pad_ceil (aspect kept, each side rounded up, black canvas, floor of half the slack).
"""
import math
import os
import sys

import numpy as np
from PIL import Image


def main():
    out = sys.argv[1]
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    os.makedirs(out, exist_ok=True)
    rng = np.random.default_rng(seed)
    made = 0
    for k in range(count):
        w = int(rng.integers(1, 420))
        h = int(rng.integers(1, 420))
        if k % 7 == 0:
            w = int(rng.integers(1, 6))
        if k % 11 == 0:
            h = int(rng.integers(1, 6))
        name = "g%dx%d" % (w, h)
        path = os.path.join(out, name + ".rgb")
        if not os.path.exists(path):
            mode = k % 4
            if mode == 0:
                img = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
            elif mode == 1:   # hard edges: strong overshoot in the bicubic lobes
                img = (rng.integers(0, 2, size=(h, w, 3)) * 255).astype(np.uint8)
            elif mode == 2:   # smooth
                yy, xx = np.mgrid[0:h, 0:w]
                img = np.stack([xx * 255 // max(1, w - 1), yy * 255 // max(1, h - 1), (xx + yy) % 256], axis=-1).astype(np.uint8)
            else:
                img = np.full((h, w, 3), int(rng.integers(0, 256)), dtype=np.uint8)
            img.tofile(path)
        img = np.fromfile(path, dtype=np.uint8).reshape(h, w, 3)
        tw = int(rng.integers(1, 450))
        th = int(rng.integers(1, 450))
        if k % 5 == 0:
            tw = max(1, w // int(rng.integers(1, 5)))
        if k % 6 == 0:
            th = max(1, h * int(rng.integers(1, 5)))
        im = Image.fromarray(img, "RGB")
        np.asarray(im.resize((tw, th), Image.BICUBIC)).tofile(os.path.join(out, "%s.%dx%d.resize.expected.rgb" % (name, tw, th)))
        if k % 3 == 0:
            r = min(tw / w, th / h)
            nw, nh = min(tw, math.ceil(w * r)), min(th, math.ceil(h * r))
            canvas = np.zeros((th, tw, 3), dtype=np.uint8)
            left, top = (tw - nw) // 2, (th - nh) // 2
            canvas[top:top + nh, left:left + nw] = np.asarray(im.resize((nw, nh), Image.BICUBIC))
            canvas.tofile(os.path.join(out, "%s.%dx%d.pad.expected.rgb" % (name, tw, th)))
        made += 1
    print("wrote", made, "cases into", out)


if __name__ == "__main__":
    main()
