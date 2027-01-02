"""Muse-Glimmer 1.5 image placeholder alignment & validation (`serve/glimmer_images.py`).

Ensures `<|image|>` (200090) and `<|patch|>` (200092) map cleanly to `<|image_start|><|patch|><|image_end|>`
without EVER double-wrapping `<|image_start|>` (200080) or `<|image_end|>` (200081).
"""

from __future__ import annotations

from serve import muse_vision as _mv

MAX_IMAGES = _mv.MAX_IMAGES
MAX_BYTES = _mv.MAX_BYTES
START = 200080
END = 200081
IMAGE = 200090
PATCH = 200092

inline = _mv.inline
validate = _mv.validate
prepare_tool_images = _mv.prepare_tool_images
rgb = _mv.rgb


def markers(ids: list[int], count: int) -> list[int]:
    """Normalize image markers to single-wrapped `(START, PATCH, END)` without double-wrapping."""
    placeholders = sum(1 for tok in ids if tok in (PATCH, IMAGE))
    if placeholders != count:
        raise ValueError("the Muse-Glimmer prompt and its images do not match")
    out: list[int] = []
    n = len(ids)
    for i, token in enumerate(ids):
        if token in (PATCH, IMAGE):
            if not out or out[-1] != START:
                out.append(START)
            out.append(PATCH)
            if i + 1 >= n or ids[i + 1] != END:
                out.append(END)
        else:
            out.append(token)
    return out
