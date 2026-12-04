"""The image encoder's cache (serve/server.py Vision): the pictures already encoded, and the ones a running request holds.

A picture is known by the bytes the reader is given (Vision.normalize), a PNG by its pixels: Pillow and the reader's decoder
(stb_image) read the same samples from it, so the same screenshot at another compression level or with other metadata is
encoded once.  The reader decodes other formats its own way (a JPEG's IDCT, a GIF's transparency), so they are known by
their bytes, as before.  The reader's input does not change.  The digest of a file's bytes is kept with its picture, so a
file sent before is not decoded again.

The records stay where the reader wrote them, the 64 most recently used (#1072).  A record a running request still needs
is never removed (pinned), so a request with more pictures than that keeps them all until it has copied them.
"""
from __future__ import annotations

import collections
import hashlib
import io
import threading

MEMORY_RECORDS = 64
FILES_KEPT = 8
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def file_key(data: bytes, fingerprint: bytes) -> str:
    """The digest of a picture file's bytes: the same bytes are the same picture, without a decode."""
    h = hashlib.sha256(b"file" + fingerprint)
    h.update(data)
    return h.hexdigest()


def picture_key(data: bytes, fingerprint: bytes) -> str:
    """The cache key of the bytes the reader is given: a PNG's bit depth and color type from its header and its mode, size,
    palette and samples as Pillow decodes them, or the bytes of any other file and of a PNG Pillow cannot read (the reader
    may still read it)."""
    if data.startswith(PNG_SIGNATURE):
        try:
            from PIL import Image
            with Image.open(io.BytesIO(data), formats=["PNG"]) as im:
                im.load()
                h = hashlib.sha256(b"pixels" + fingerprint + data[24:26] + f"{im.mode} {im.size} {im.getpalette()}".encode())
                h.update(im.tobytes())
            return h.hexdigest()
        except Exception:  # noqa: BLE001 - no Pillow, a cut file, a decompression bomb: known by its bytes then
            pass
    h = hashlib.sha256(b"bytes" + fingerprint)
    h.update(data)
    return h.hexdigest()


class RequestPictures:
    """One request's pictures (Vision.request): the records it holds, the file digests it has seen, its timings."""

    def __init__(self):
        self.pins: set[str] = set()
        self.key_of_file: dict[str, str] = {}
        self.timings = {"vision_ms": 0.0, "vision_encoded": 0, "vision_cached": 0}


class PictureCache:
    """The encoded pictures: `entries` maps key -> (record path, tokens), least recently used first.  The caller holds
    Vision.lock."""

    def __init__(self):
        self.entries: collections.OrderedDict[str, tuple] = collections.OrderedDict()
        self.meta: dict[str, dict] = {}
        self.key_of_file: dict[str, str] = {}
        self.pins: dict[str, int] = {}
        self.local = threading.local()

    def get(self, key: str):
        """(record path, tokens) of an encoded picture, now the most recently used one; None when there is none."""
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        return entry

    def put(self, key: str, record, tokens: int, digest: str):
        """The reader's `record` of `tokens` tokens is `key`'s; -> (record path, tokens)."""
        self.entries[key] = (record, tokens)
        self.meta[key] = {"files": [digest]}
        self.key_of_file[digest] = key
        return self.entries[key]

    def remember(self, key: str, digest: str):
        """`digest` is another file of `key`'s picture: the next one is found without a decode."""
        if self.key_of_file.get(digest) == key:
            return
        files = self.meta[key]["files"]
        files.append(digest)
        self.key_of_file[digest] = key
        while len(files) > FILES_KEPT:
            del self.key_of_file[files.pop(0)]

    def hold(self, key: str, ms: float | None = None):
        """`key`'s record stays until the running request ends (Vision.request), which counts it in its timings: `ms`, the
        reader made it just now in that time; None, it was found in the cache.  Nothing outside a request."""
        state = getattr(self.local, "request", None)
        if state is None:
            return
        if key not in state.pins:
            state.pins.add(key)
            self.pins[key] = self.pins.get(key, 0) + 1
            if ms is None:
                state.timings["vision_cached"] += 1
        if ms is not None:
            state.timings["vision_encoded"] += 1
            state.timings["vision_ms"] += ms

    def release(self, keys):
        for key in keys:
            left = self.pins.pop(key, 0) - 1
            if left > 0:
                self.pins[key] = left

    def trim(self, keep=()):
        """The least recently used records go until MEMORY_RECORDS are left; a pinned one, or one in `keep`, stays."""
        held = {str(p) for p in keep}
        for key in list(self.entries):
            if len(self.entries) <= MEMORY_RECORDS:
                return
            if key not in self.pins and str(self.entries[key][0]) not in held:
                self.discard(key)

    def discard(self, key: str):
        path, _ = self.entries.pop(key)
        for digest in self.meta.pop(key)["files"]:
            if self.key_of_file.get(digest) == key:
                del self.key_of_file[digest]
        path.unlink(missing_ok=True)
