"""Read and verify one model at a time. See muse_weight_io for mutex ordering."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import time

from muse_weight_io import MuseBusyError, model_io


MIB = 1 << 20


def _direct(path, on_chunk):
    """Mirror MuseFileGuard on Windows. Never fall back to a shared cached open."""
    import ctypes as c
    from ctypes import wintypes as w

    k = c.WinDLL("kernel32", use_last_error=True)
    nt = c.WinDLL("ntdll", use_last_error=True)

    def bind(lib, name, result, *args):
        fn = getattr(lib, name)
        fn.argtypes = args
        fn.restype = result
        return fn

    create = bind(k, "CreateFileW", w.HANDLE, w.LPCWSTR, w.DWORD, w.DWORD,
                  w.LPVOID, w.DWORD, w.DWORD, w.HANDLE)
    size_of = bind(k, "GetFileSizeEx", w.BOOL, w.HANDLE, c.POINTER(c.c_longlong))
    query = bind(nt, "NtQueryInformationFile", w.LONG, w.HANDLE, w.LPVOID,
                 w.LPVOID, w.ULONG, w.ULONG)
    read = bind(k, "ReadFile", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD,
                c.POINTER(w.DWORD), w.LPVOID)
    alloc = bind(k, "VirtualAlloc", w.LPVOID, w.LPVOID, c.c_size_t, w.DWORD, w.DWORD)
    free = bind(k, "VirtualFree", w.BOOL, w.LPVOID, c.c_size_t, w.DWORD)
    close = bind(k, "CloseHandle", w.BOOL, w.HANDLE)
    memory = bind(k, "GlobalMemoryStatusEx", w.BOOL, w.LPVOID)
    # GENERIC_READ, exclusive, OPEN_EXISTING, FILE_FLAG_NO_BUFFERING.
    handle = create(str(path), 0x80000000, 0, None, 3, 0x20000000, None)
    if handle == w.HANDLE(-1).value:
        if c.get_last_error() == 32:
            raise MuseBusyError("Another process has this file open.")
        raise c.WinError(c.get_last_error())
    buf = None
    try:
        # IO_STATUS_BLOCK and FileProcessIdsUsingFileInformation. A previous
        # file mapping may still be alive after its Win32 handle was closed.
        status = (c.c_size_t * 2)()
        users = (c.c_size_t * 17)()
        if query(handle, status, users, c.sizeof(users), 47) or status[1] < 4:
            raise OSError("Mapped view check unavailable")
        if users[0] & 0xffffffff:
            raise MuseBusyError("An existing file mapping is active.")
        size = c.c_longlong()
        if not size_of(handle, c.byref(size)):
            raise c.WinError(c.get_last_error())
        buf = alloc(None, MIB, 0x3000, 4)
        if not buf:
            raise c.WinError(c.get_last_error())
        if buf % 65536:
            raise OSError("Unexpected allocation alignment")
        block = memoryview((c.c_ubyte * MIB).from_address(buf)).cast("B")
        got = w.DWORD()
        # MEMORYSTATUSEX has two 32-bit fields and seven 64-bit counts.
        mem = (c.c_ulonglong * 8)()
        mem[0] = c.sizeof(mem)
        pos = 0
        while pos < size.value:
            if not memory(mem):
                raise c.WinError(c.get_last_error())
            if mem[2] < 3072 * MIB or mem[4] < 4096 * MIB:
                raise MemoryError("RAM or commit headroom is below the reserve")
            if not read(handle, buf, MIB, c.byref(got), None):
                raise c.WinError(c.get_last_error())
            if got.value != min(MIB, size.value - pos):
                raise OSError(f"Unexpected read at {pos} of {size.value}")
            pos += got.value
            on_chunk(block[:got.value], pos, size.value)
        return size.value
    finally:
        if buf:
            free(buf, 0, 0x8000)
        close(handle)


@model_io()
def digest(path, *, mib_per_s=128, progress=None):
    """Hash a single file in bounded chunks. Do not catch up after an I/O stall."""
    if not isinstance(mib_per_s, int) or mib_per_s < 1:
        raise ValueError("positive integer rate required")
    h = hashlib.sha256()
    start = last = time.monotonic()

    def consume(block, pos, total):
        nonlocal last
        h.update(block)
        if progress and (pos == total or pos % (512 * MIB) == 0):
            progress(pos, total, time.monotonic() - start)
        delay = last + len(block) / (mib_per_s * MIB) - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        last = time.monotonic()

    if os.name == "nt":
        _direct(path, consume)
    else:
        with path.open("rb") as stream:
            size = os.fstat(stream.fileno()).st_size
            while block := stream.read(MIB):
                consume(block, stream.tell(), size)
            if stream.tell() != size:
                raise OSError("File length changed")
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("--expected", required=True)
    parser.add_argument("--mib-per-s", type=int, default=128)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-fA-F]{64}", args.expected) or args.mib_per_s < 1:
        parser.error("supply a SHA-256 hex digest and a positive integer MiB/s limit")
    path = args.file.resolve(strict=True)
    before = path.stat()

    def report(n, size, elapsed):
        print(json.dumps(dict(bytes=n, size=size, elapsed_s=round(elapsed, 3))), flush=True)

    print(json.dumps(dict(file=str(path), size=before.st_size, mtime_ns=before.st_mtime_ns,
                          file_id=str(before.st_ino), expected=args.expected,
                          limit_mib_s=args.mib_per_s, started=time.time())), flush=True)
    try:
        actual = digest(path, mib_per_s=args.mib_per_s, progress=report)
    except MuseBusyError as exc:
        print(str(exc), flush=True)
        return 75
    after = path.stat()
    if (after.st_dev, after.st_ino, after.st_size, after.st_mtime_ns) != (
            before.st_dev, before.st_ino, before.st_size, before.st_mtime_ns):
        raise OSError("File identity or length changed")
    ok = actual == args.expected.lower()
    print(json.dumps(dict(sha256=actual, matches=ok, ended=time.time())), flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
