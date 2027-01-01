"""Encoded pictures on disk (opt-in, vision.cache_mib): a server that starts again reads them instead of encoding them.

Vision.cache stays what it is: the records of this run, in the encoder's work folder.  This sits below it.  A picture that is
not in Vision.cache is looked up here and copied into the work folder; a picture the encoder just read is stored here.

One file per picture: the encoder's record followed by its SHA-256, written under another name and then renamed, so a cut or
changed file is never used.  The folder's name is the fingerprint of the configured reader, so another reader, mmproj or
token limit never finds these records.  The budget covers the folders of all readers; the least recently used files go first.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import struct
import time
import uuid
from pathlib import Path

VERSION = 1                                     # part of the fingerprint: bump it when a record means something else
HEADER = struct.Struct("<5i")                   # 'SVE1', tokens, grid x, grid y, width; then float32 [tokens][width]
MAGIC = 0x31455653
DIGEST_BYTES = 32
FOLDER = re.compile(r"[0-9a-f]{32}")           # a fingerprint: trim() looks into no other folder
FILE = re.compile(r"[0-9a-f]{32}(\.sve|\.[0-9a-f]{32}\.tmp)")
STALE_S = 3600                                  # a .tmp file this old was left by a crash; a younger one is being written
READER_ENV = ("STRATA_VIT", "STRATA_VISION", "STRATA_FORCE_ISA")   # the encoder's own switches


def budget_bytes(cfg: dict) -> int:
    """vision.cache_mib in bytes; 0 (off) when it is missing or not a positive number."""
    try:
        return max(0, int(cfg.get("cache_mib") or 0)) << 20
    except (TypeError, ValueError):
        return 0


def fingerprint(args: list, env) -> str:
    """What decides a picture's record besides the picture: the reader's program and files, its arguments, its switches."""
    files = []
    for a in args:
        with contextlib.suppress(OSError, ValueError):
            st = os.stat(a)
            files.append([str(a), st.st_size, st.st_mtime_ns])
    env = os.environ if env is None else env
    switches = sorted([k, v] for k, v in env.items() if k.startswith(READER_ENV))
    return hashlib.sha256(json.dumps([VERSION, [str(a) for a in args], files, switches]).encode()).hexdigest()[:32]


def record_tokens(record: bytes) -> int | None:
    """The token count in a record's header; None when the header does not describe a record of this size."""
    if len(record) < HEADER.size:
        return None
    magic, tokens, _, _, width = HEADER.unpack_from(record)
    whole = magic == MAGIC and tokens > 0 and width > 0 and len(record) == HEADER.size + tokens * width * 4
    return tokens if whole else None


class DiskCache:
    """The caller holds Vision.lock.  Several servers may share the folder: files appear whole and may vanish at any time."""

    def __init__(self, base: Path, reader: str, budget: int):
        self.base, self.dir, self.budget = base, base / reader, budget
        self.warned = False
        self.trim()                             # the budget may be smaller than at the last start

    def load(self, key: str, out: Path) -> int | None:
        """Copy `key`'s record to `out`; -> its tokens, or None when there is none to use."""
        path = self.dir / f"{key}.sve"
        try:
            data = path.read_bytes()
        except OSError:
            return None
        record, digest = data[:-DIGEST_BYTES], data[-DIGEST_BYTES:]
        tokens = record_tokens(record)
        if tokens is None or hashlib.sha256(record).digest() != digest:
            with contextlib.suppress(OSError):
                path.unlink()
            return None
        try:
            out.write_bytes(record)
        except OSError:
            with contextlib.suppress(OSError):
                out.unlink()
            return None
        with contextlib.suppress(OSError):
            os.utime(path)                      # the order of use, across restarts
        return tokens

    def store(self, key: str, source: Path, tokens: int) -> None:
        """Keep the record the encoder wrote to `source`.  A full or read-only disk costs the cache, never the request."""
        staged = self.dir / f"{key}.{uuid.uuid4().hex}.tmp"
        try:
            record = source.read_bytes()
            if record_tokens(record) != tokens or len(record) + DIGEST_BYTES > self.budget:
                return
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            staged.write_bytes(record + hashlib.sha256(record).digest())
            os.replace(staged, self.dir / f"{key}.sve")
            self.trim()
        except OSError as e:
            with contextlib.suppress(OSError):
                staged.unlink()
            if not self.warned:
                self.warned = True
                print(f"[strata] images: encoded pictures cannot be kept in {self.dir} ({e}); they last until the server stops", flush=True)

    def trim(self) -> None:
        """Remove the least recently used files until the budget is kept."""
        found = []
        with contextlib.suppress(OSError):
            for folder in os.scandir(self.base):
                if FOLDER.fullmatch(folder.name) and folder.is_dir(follow_symlinks=False):
                    with contextlib.suppress(OSError):
                        found += [(f.stat(follow_symlinks=False), f.path) for f in os.scandir(folder.path) if FILE.fullmatch(f.name)]
        stale = time.time() - STALE_S
        total = sum(st.st_size for st, _ in found)
        for st, path in sorted(found, key=lambda x: x[0].st_mtime_ns):
            left = path.endswith(".tmp")
            if (total > self.budget and not left) or (left and st.st_mtime < stale):
                with contextlib.suppress(OSError):
                    os.unlink(path)
                    total -= st.st_size
