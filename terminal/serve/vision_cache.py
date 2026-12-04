"""The image encoder's cache (serve/server.py Vision): the pictures already encoded, and the ones a running request holds.

A picture is known by the bytes the reader is given (Vision.normalize), a PNG by its pixels: Pillow and the reader's decoder
(stb_image) read the same samples from it, so the same screenshot at another compression level or with other metadata is
encoded once.  The reader decodes other formats its own way (a JPEG's IDCT, a GIF's transparency), so they are known by
their bytes, as before.  The reader's input does not change.  The digest of a file's bytes is kept with its picture, so a
file sent before is not decoded again.

By default the records stay where the reader wrote them until the server stops: as many bytes of them as the pictures of a
full context in every slot of the engine take (Vision.encode_all), never fewer than the 64 most recently used (#1072).  With
vision.cache_mib they stay in a folder of their own across restarts, up to that many MiB, and a picture's key also holds the
reader's fingerprint (its program, files, arguments and switches), so another reader never finds them.  A record is moved
there and its sidecar (.json) written after it is the commit: a crash leaves an orphan that the next start removes.  A
record whose size, header or SHA-256 does not match is removed and encoded again.  One server owns a folder (a lock on its
.lock file); a second one keeps its pictures as a server without the setting does, and says so.

A record a running request still needs is never removed (pinned), so a request with more pictures than the cache holds
keeps them all until it has copied them.
"""
from __future__ import annotations

import collections
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import struct
import threading
from pathlib import Path

VERSION = 1                     # bump when the keys or the record layout change: every kept record is then a miss
MEMORY_RECORDS = 64
FILES_KEPT = 8
SIDECAR_BYTES = 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
SVE_MAGIC = 0x31455653          # 'SVE1': int32 {magic, n_tokens, nx, ny, n_embd}, then float32 [n_tokens][n_embd]
SVE_HEADER = struct.Struct("<5i")
# the environment switches the reader reads (terminal/tools/vision); a shell's or the engine's other variables do not change
# a picture's embeddings and must not empty the cache
READER_ENV = ("STRATA_VIT", "STRATA_VISION_TOWER", "STRATA_FORCE_ISA", "CUDA_VISIBLE_DEVICES", "CUDA_DEVICE_ORDER",
              "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "ONEAPI_DEVICE_SELECTOR")


def default_dir(mmproj) -> Path:
    """<Strata state folder>/vision-cache/<the mmproj's folder>_<its name>: the servers of two models each own a folder."""
    from strata_control import paths
    p = Path(str(mmproj))
    return paths.state_base() / "vision-cache" / re.sub(r"[^A-Za-z0-9._-]", "_", f"{p.parent.name}_{p.name}")[:120]


def reader_fingerprint(args: list, env) -> bytes:
    """What decides a picture's embeddings besides the bytes it is given: the reader's program and the libraries beside it,
    the files its arguments name (by path, size and time: the model file is tens of GB), the arguments, the environment
    switches it reads and this cache's VERSION."""
    folder = Path(str(args[0])).parent if os.path.dirname(str(args[0])) else None
    libs = []
    if folder is not None and folder.is_dir():
        libs = [_file_identity(p) for p in sorted(folder.iterdir()) if p.suffix.lower() in (".dll", ".so", ".dylib") or ".so." in p.name]
    payload = {"version": VERSION, "args": [str(a) for a in args], "libs": libs,
               "files": [_file_identity(a) for a in args if os.path.isfile(str(a))],
               "env": sorted([k, v] for k, v in env.items() if k.startswith(READER_ENV))}
    return hashlib.sha256(json.dumps(payload).encode()).digest()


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

    def __init__(self, directory=None, budget: int = 0):
        """`directory` None: the records stay where the reader wrote them until the server stops, up to `budget` bytes
        and never fewer than MEMORY_RECORDS of them.  A folder: they stay there across restarts, up to `budget` bytes."""
        self.entries: collections.OrderedDict[str, tuple] = collections.OrderedDict()
        self.meta: dict[str, dict] = {}
        self.key_of_file: dict[str, str] = {}
        self.pins: dict[str, int] = {}
        self.checked: set[str] = set()
        self.local = threading.local()
        self.budget, self.total = budget, 0
        self.dir = self.lease = None
        if directory is None:
            return
        try:
            Path(directory).mkdir(parents=True, exist_ok=True)
            self.lease = _lease(Path(directory))
            why = None if self.lease is not None else "another server keeps its encoded pictures there"
        except OSError as e:
            why = f"the folder cannot be used ({e})"
        if why is not None:
            print(f"[strata] images: {directory}: {why}; this server keeps its pictures until it stops", flush=True)
            return
        self.dir = Path(directory)
        self._load()
        self.trim()

    def get(self, key: str):
        """(record path, tokens) of an encoded picture, now the most recently used one; None when there is none, or when a
        record kept on disk was changed or removed."""
        entry = self.entries.get(key)
        if entry is None:
            return None
        if self.dir is not None and not self._intact(key):
            print(f"[strata] images: an encoded picture ({key[:16]}) was changed or removed; it is encoded again", flush=True)
            self.discard(key)
            return None
        self.entries.move_to_end(key)
        return entry

    def put(self, key: str, record, tokens: int, digest: str):
        """The reader's `record` of `tokens` tokens is `key`'s; -> (record path, tokens).  ValueError when a record to keep
        is not an SVE1 record of that many tokens."""
        if self.dir is None:
            self._add(key, record, {"tokens": tokens, "size": os.path.getsize(record), "files": [digest]})
            return self.entries[key]
        path = self.dir / f"{key}.sve"
        shutil.move(record, path)
        try:
            with open(path, "rb") as f:
                head = f.read(SVE_HEADER.size)
            n, nx, ny = _record_header(head, path.stat().st_size)
            if n != tokens:
                raise ValueError("its header names another token count than the reader's answer")
        except ValueError as e:
            path.unlink(missing_ok=True)
            raise ValueError(f"the vision encoder wrote an unreadable picture record ({e})") from None
        m = {"version": VERSION, "tokens": tokens, "grid": [nx, ny], "size": path.stat().st_size, "sha256": _sha256_file(path),
             "files": [digest]}
        _write_atomic(self.dir / f"{key}.json", json.dumps(m).encode())
        self._add(key, path, m)
        self.checked.add(key)
        return self.entries[key]

    def remember(self, key: str, digest: str):
        """`digest` is another file of `key`'s picture: the next one is found without a decode, after a restart too."""
        if self.key_of_file.get(digest) == key:
            return
        files = self.meta[key]["files"]
        files.append(digest)
        self.key_of_file[digest] = key
        while len(files) > FILES_KEPT:
            del self.key_of_file[files.pop(0)]
        if self.dir is not None:
            with contextlib.suppress(OSError):          # without it the next start decodes this file once more
                _write_atomic(self.dir / f"{key}.json", json.dumps(self.meta[key]).encode())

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
        """The least recently used records go until the budget is kept, without a folder never below MEMORY_RECORDS; a
        pinned one, or one in `keep`, stays."""
        held = {str(p) for p in keep}
        for key in list(self.entries):
            if not self._full():
                return
            if key not in self.pins and str(self.entries[key][0]) not in held:
                self.discard(key)

    def discard(self, key: str):
        """`key`'s record goes, with its sidecar."""
        entry = self.entries.pop(key, None)
        if entry is not None:
            m = self.meta.pop(key)
            self.total -= m["size"] + SIDECAR_BYTES
            for digest in m["files"]:
                if self.key_of_file.get(digest) == key:
                    del self.key_of_file[digest]
            self.checked.discard(key)
        files = [entry[0]] if self.dir is None else [self.dir / f"{key}.sve", self.dir / f"{key}.json"]
        for path in files:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)

    def close(self):
        """Let go of the folder."""
        if self.lease is not None:
            self.lease.close()
            self.lease = None

    def _load(self):
        found = []
        for sidecar in self.dir.glob("*.json"):
            key, path = sidecar.stem, sidecar.with_suffix(".sve")
            try:
                m = json.loads(sidecar.read_text(encoding="utf-8"))
                with open(path, "rb") as f:
                    n, nx, ny = _record_header(f.read(SVE_HEADER.size), path.stat().st_size)
                if m.get("version") != VERSION or [m.get("tokens"), m.get("grid"), m.get("size")] != [n, [nx, ny], path.stat().st_size] \
                        or not isinstance(m.get("sha256"), str) or not isinstance(m.get("files"), list):
                    raise ValueError("a sidecar that does not describe its record")
                found.append((path.stat().st_mtime_ns, key, m))
            except (OSError, ValueError, AttributeError):
                self.discard(key)
        for _, key, m in sorted(found):
            self._add(key, self.dir / f"{key}.sve", m)
        for p in list(self.dir.iterdir()):
            if p.name.endswith(".tmp") or p.suffix == ".sve" and p.stem not in self.entries:
                with contextlib.suppress(OSError):
                    p.unlink()

    def _intact(self, key: str) -> bool:
        path, m = self.entries[key][0], self.meta[key]
        try:
            if path.stat().st_size != m["size"] or key not in self.checked and _sha256_file(path) != m["sha256"]:
                return False
            os.utime(path)                      # the order of use, for the next start
        except OSError:
            return False
        self.checked.add(key)
        return True

    def _full(self) -> bool:
        if self.dir is None:
            return len(self.entries) > MEMORY_RECORDS and self.total > self.budget
        return self.total > self.budget

    def _add(self, key: str, path, m: dict):
        self.entries[key] = (path, m["tokens"])
        self.meta[key] = m
        self.total += m["size"] + SIDECAR_BYTES
        for digest in m["files"]:
            self.key_of_file[digest] = key


def _file_identity(path) -> list | None:
    try:
        st = os.stat(path)
    except (OSError, ValueError):
        return None
    return [os.path.abspath(path), st.st_size, st.st_mtime_ns]


def _record_header(head: bytes, size: int) -> tuple[int, int, int]:
    """(tokens, grid width, grid height) of an SVE1 record from its header and its file size; ValueError when they do not agree."""
    if len(head) < SVE_HEADER.size:
        raise ValueError("an encoded picture shorter than its header")
    magic, n, nx, ny, dim = SVE_HEADER.unpack(head)
    if magic != SVE_MAGIC or n <= 0 or dim <= 0 or size != SVE_HEADER.size + n * dim * 4:
        raise ValueError("not an SVE1 record of its own size")
    return n, nx, ny


def _sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _lease(directory: Path):
    """The open .lock file of `directory`, locked for this process for as long as it stays open; None when another process holds it."""
    f = open(directory / ".lock", "a+b")
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


def _write_atomic(path: Path, data: bytes) -> None:
    staged = path.with_name(path.name + ".tmp")
    try:
        staged.write_bytes(data)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)
