"""Pictures for DeepSeek-V4.1-Flash-1214 through the engine's OWN vision tower (`strata-dsv41 --mmproj ...`).

Supports both direct-GGUF `--mmproj` (`mmproj-Q8_0.gguf` / `mmproj-BF16.gguf`) and legacy `--pack` (`ds4.txt`),
with CPU (0 VRAM) default on < 22 GB discrete cards, GPU default on >= 24 GB / UMA, and explicit `--vision-mode cpu|gpu`.
"""
from __future__ import annotations

import hashlib
import io
import os
import struct
import sys
import tempfile
import threading
from collections import OrderedDict
from pathlib import Path

from strata_control import dsv41_family as fam

PICTURE_FORMATS = ("JPEG", "PNG", "GIF", "BMP", "WEBP", "TIFF", "AVIF")

PATCH = 14
MERGE = 3
MAX_TOKENS = 1024
CACHE_BYTES = 512 << 20     # resized pictures kept between turns (about 165 full-screen screenshots), least recently used out
_ENTRY_OVERHEAD_BYTES = 256  # OrderedDict node + key/value tuple overhead per cached picture
MIN_PIXELS = 0
OFF_WORDS = ("off", "no", "false", "0")


def pack_keys(pack_dir) -> dict:
    """The pack's ds4.txt as {key: value-string} ({} when it cannot be read)."""
    out = {}
    try:
        for line in (Path(pack_dir) / "ds4.txt").read_text(encoding="utf-8", errors="replace").splitlines():
            k, _, v = line.partition(" ")
            if k:
                out[k] = v.strip()
    except OSError:
        pass
    return out


def args_after(args, flag):
    """The value that follows `flag` in an engine argument list (None when absent)."""
    for i, a in enumerate(args or []):
        if a == flag and i + 1 < len(args):
            return str(args[i + 1])
    return None


def vision_wanted(args) -> bool:
    """`--vision off` (or no/false/0) turns pictures off; everything else, including no flag at all, leaves them on."""
    v = args_after(args, "--vision")
    return v is None or v.strip().lower() not in OFF_WORDS


def span_length(width: int, height: int, patch: int = PATCH, merge: int = MERGE) -> int:
    """The image tokens one picture takes in the prompt: n_h * (n_w + 1) + 2."""
    gh, gw = height // patch, width // patch
    n_h, n_w = -(-gh // merge), -(-gw // merge)
    return n_h * (n_w + 1) + 2


def fit_size(width: int, height: int, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
             patch: int = PATCH, merge: int = MERGE) -> tuple[int, int]:
    """The size to resize a width x height picture to: both sides a multiple of patch * merge, within max_tokens."""
    cell = patch * merge
    if width <= 0 or height <= 0:
        raise ValueError("the picture has no size")

    def snap(scale: float) -> tuple[int, int]:
        return max(cell, int(round(width * scale / cell)) * cell), max(cell, int(round(height * scale / cell)) * cell)

    scale = 1.0
    if width * height < min_pixels:
        scale = (min_pixels / (width * height)) ** 0.5
    w, h = snap(scale)
    while span_length(w, h, patch, merge) > max_tokens:
        scale *= 0.95
        w, h = snap(scale)
        if w == cell and h == cell:
            break
    return w, h


class DsPictures:
    """What the Service holds as `vision` for a DeepSeek-V4.1 engine that reads pictures itself."""

    elastic = False
    elastic_mib = 0

    def __init__(self, image_token: int = fam.IMAGE_TOKEN_ID, max_tokens: int = MAX_TOKENS, min_pixels: int = MIN_PIXELS,
                 tmp_dir=None, patch: int = PATCH, merge: int = MERGE):
        self.image_token = int(image_token)
        self.max_tokens = int(max_tokens)
        self.min_pixels = int(min_pixels)
        self.patch, self.merge = int(patch), int(merge)
        self.dir = Path(tmp_dir) if tmp_dir else Path(tempfile.gettempdir())
        self._prepared: OrderedDict[tuple[int, bytes], tuple[int, int, bytes]] = OrderedDict()
        self._prepared_bytes = 0
        self._prepared_lock = threading.Lock()

    @classmethod
    def from_config(cls, cfg: dict, tmp_dir=None, image_token: int | None = None):
        """-> DsPictures, or None: pictures are off (`--vision off` or ui_vision_enabled=False), or no mmproj/pack tower."""
        if not isinstance(cfg, dict) or cfg.get("ui_vision_enabled") is False:
            return None
        args = cfg.get("args") or []
        if not vision_wanted(args):
            return None
        mmproj = cfg.get(fam.VISION_CONFIG_KEY) or args_after(args, "--mmproj")
        if mmproj:
            tok = int(image_token) if image_token is not None else fam.IMAGE_TOKEN_ID
            return cls(tok, MAX_TOKENS, MIN_PIXELS, tmp_dir, PATCH, MERGE)
        pack = args_after(args, "--pack")
        if not pack:
            return None
        k = pack_keys(pack)
        try:
            if int(k.get("vision.num_hidden_layers", "0")) <= 0 or "image_token_id" not in k:
                return None
            return cls(int(k["image_token_id"]), int(k.get("vision.max_image_tokens", MAX_TOKENS)),
                       int(float(k.get("vision.min_pixels", MIN_PIXELS))), tmp_dir,
                       int(k.get("vision.patch_size", PATCH)), int(k.get("vision.downsample_ratio", MERGE)))
        except ValueError:
            return None

    def alive(self) -> bool:
        return True

    def restart(self) -> None:
        pass

    def clear_cache(self) -> None:
        with self._prepared_lock:
            self._prepared.clear()
            self._prepared_bytes = 0

    def unload(self) -> None:
        self.clear_cache()

    def stop(self) -> None:
        self.clear_cache()

    @staticmethod
    def decode(data: bytes):
        """-> a Pillow RGB image (upright by its EXIF tag; transparency over white)."""
        try:
            from PIL import Image, ImageOps
        except ImportError:
            raise ValueError("DeepSeek reads pictures with Pillow, which is not installed here (python -m pip install pillow)") from None
        try:
            im = Image.open(io.BytesIO(data), formats=PICTURE_FORMATS)
            im.load()
            im = ImageOps.exif_transpose(im)
        except Exception as e:  # noqa: BLE001 - any decoder failure is the picture's
            raise ValueError(f"the image could not be read ({e})") from None
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            im = im.convert("RGBA")
            bg = Image.new("RGB", im.size, (255, 255, 255))
            bg.paste(im, mask=im.split()[-1])
            return bg
        return im if im.mode == "RGB" else im.convert("RGB")

    def _fitted_size(self, im) -> tuple[int, int]:
        return fit_size(im.width, im.height, self.max_tokens, self.min_pixels, self.patch, self.merge)

    @staticmethod
    def _key(data: bytes) -> tuple[int, bytes]:
        return len(data), hashlib.blake2b(data, digest_size=16).digest()

    def _cached(self, key: tuple[int, bytes]) -> tuple[int, int, bytes] | None:
        with self._prepared_lock:
            hit = self._prepared.get(key)
            if hit is not None:
                self._prepared.move_to_end(key)
            return hit

    @staticmethod
    def _entry_bytes(key: tuple[int, bytes], picture: tuple[int, int, bytes]) -> int:
        # Account for decoded RGB payload + Python object headers (bytes, tuple, key digest, dict slot).
        return (
            sys.getsizeof(picture[2])
            + sys.getsizeof(picture)
            + sys.getsizeof(key)
            + sys.getsizeof(key[1])
            + _ENTRY_OVERHEAD_BYTES
        )

    def _remember(self, key: tuple[int, bytes], picture: tuple[int, int, bytes]) -> None:
        size = self._entry_bytes(key, picture)
        if size > CACHE_BYTES:
            return
        with self._prepared_lock:
            if key in self._prepared:
                self._prepared.move_to_end(key)
                return
            self._prepared[key] = picture
            self._prepared_bytes += size
            while self._prepared_bytes > CACHE_BYTES:
                old_key, old = self._prepared.popitem(last=False)
                self._prepared_bytes -= self._entry_bytes(old_key, old)

    def prepare(self, data: bytes) -> tuple[int, int, bytes]:
        """-> (width, height, RGB bytes) of the picture at the size the tower takes.  A client sends every picture of
        the conversation again on each turn, so the result is kept by the picture's bytes: each is decoded and resized
        once, not once a turn."""
        key = self._key(data)
        hit = self._cached(key)
        if hit is not None:
            return hit
        im = self.decode(data)
        w, h = self._fitted_size(im)
        if (w, h) != im.size:
            from PIL import Image
            im = im.resize((w, h), Image.LANCZOS)
        picture = (w, h, im.tobytes())
        self._remember(key, picture)
        return picture

    def encode(self, source) -> None:
        data = source if isinstance(source, bytes) else None
        if data is None:
            from serve.server import Vision
            data = Vision.load(source)
        self.prepare(data)

    def build(self, ids: list[int], pictures: list[bytes], *, count_only: bool = False) -> tuple[list[int], str | None]:
        """Expand each placeholder to its span. Only generation needs the pixels in a DSI1 file."""
        marks = [i for i, t in enumerate(ids) if t == self.image_token]
        if len(marks) != len(pictures):
            raise ValueError("the prompt and its images do not match")
        out: list[int] = []
        entries = []
        last = 0
        for pos, data in zip(marks, pictures):
            out += ids[last:pos]
            if count_only:
                hit = self._cached(self._key(data))
                w, h = hit[:2] if hit is not None else self._fitted_size(self.decode(data))
            else:
                w, h, rgb = self.prepare(data)
                entries.append((len(out), w, h, rgb))
            out += [self.image_token] * span_length(w, h, self.patch, self.merge)
            last = pos + 1
        out += ids[last:]
        if count_only:
            return out, None
        self.dir.mkdir(parents=True, exist_ok=True)
        fd, path = tempfile.mkstemp(prefix="strata-ds-pics-", suffix=".dsi", dir=str(self.dir))
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(b"DSI1" + struct.pack("<i", len(entries)))
                for start, w, h, rgb in entries:
                    f.write(struct.pack("<qii", start, w, h) + rgb)
        except Exception:
            try:
                os.unlink(path)
            except OSError:
                pass
            raise
        return out, path
