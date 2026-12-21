"""Read and verify one model at a time. See muse_weight_io for mutex ordering."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import time

from muse_weight_io import MuseBusyError, model_io


MIB = 1 << 20


@contextmanager
def direct_blocks(path, *, create_new=False, resume_staging=False):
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
    write = bind(k, "WriteFile", w.BOOL, w.HANDLE, w.LPVOID, w.DWORD,
                 c.POINTER(w.DWORD), w.LPVOID)
    seek = bind(k, "SetFilePointerEx", w.BOOL, w.HANDLE, c.c_longlong, w.LPVOID, w.DWORD)
    set_info = bind(k, "SetFileInformationByHandle", w.BOOL, w.HANDLE, c.c_int, w.LPVOID, w.DWORD)
    flush = bind(k, "FlushFileBuffers", w.BOOL, w.HANDLE)
    alloc = bind(k, "VirtualAlloc", w.LPVOID, w.LPVOID, c.c_size_t, w.DWORD, w.DWORD)
    free = bind(k, "VirtualFree", w.BOOL, w.LPVOID, c.c_size_t, w.DWORD)
    close = bind(k, "CloseHandle", w.BOOL, w.HANDLE)
    memory = bind(k, "GlobalMemoryStatusEx", w.BOOL, w.LPVOID)
    # Readers and digests never request write or rename rights. A retry can
    # only extend a private, incomplete GGUF. It cannot open a final file.
    if resume_staging:
        import stat
        prior = path.lstat()
        if (create_new or not path.name.endswith(".gguf.pending") or prior.st_nlink != 1
                or prior.st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
                or prior.st_size < MIB or prior.st_size % MIB):
            raise ValueError("not an aligned, unlinked staging file")
    access = 0x80000000 | (0x40010000 if create_new or resume_staging else 0)
    handle = create(str(path), access, 0, None, 1 if create_new else 3, 0x20000000, None)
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
        if resume_staging:
            # BY_HANDLE_FILE_INFORMATION. Recheck identity, links, size and
            # attributes on the actual exclusive handle before writing.
            info = (w.DWORD * 13)()
            get_info = bind(k, "GetFileInformationByHandle", w.BOOL, w.HANDLE, w.LPVOID)
            if (not get_info(handle, info) or info[10] != 1 or info[0] & stat.FILE_ATTRIBUTE_REPARSE_POINT
                    or ((info[11] << 32) | info[12]) != prior.st_ino or size.value != prior.st_size):
                raise OSError("staging file changed")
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

        def headroom():
            if not memory(mem):
                raise c.WinError(c.get_last_error())
            if mem[2] < 3072 * MIB or mem[4] < 4096 * MIB:
                raise MemoryError("RAM or commit headroom is below the reserve")
        headroom()

        class Blocks:
            """One aligned buffer per handle. A read view expires on the next operation."""
            length = size.value
            pos = 0
            writing = create_new

            def read_block(self):
                if self.writing:
                    raise ValueError("finish writing before readback")
                if self.pos == self.length:
                    return block[:0]
                headroom()
                if not read(handle, buf, MIB, c.byref(got), None):
                    raise c.WinError(c.get_last_error())
                if got.value != min(MIB, self.length - self.pos):
                    raise OSError(f"Unexpected read at {self.pos} of {self.length}")
                self.pos += got.value
                return block[:got.value]

            def append_at(self, offset):
                if (not resume_staging or self.writing or offset < MIB or offset > self.length
                        or offset % MIB or offset > self.pos):
                    raise ValueError("invalid verified staging prefix")
                if not seek(handle, offset, None, 0):
                    raise c.WinError(c.get_last_error())
                if offset < self.pos - MIB:
                    raise ValueError('resume beyond most recent block')
                self.pos = offset
                self.writing = True
                return block

            def write_block(self, data):
                if not self.writing or self.pos % MIB or not 0 < len(data) <= MIB:
                    raise ValueError("invalid block write")
                headroom()
                block[:len(data)] = data
                if len(data) < MIB:
                    c.memset(buf + len(data), 0, MIB - len(data))
                if not write(handle, buf, MIB, c.byref(got), None):
                    raise c.WinError(c.get_last_error())
                if got.value != MIB:
                    raise OSError("short unbuffered write")
                self.pos += len(data)

            def finish(self):
                if not self.writing or (resume_staging and self.pos < self.length):
                    raise ValueError("invalid staging length")
                # FileEndOfFileInfo sets the exact unaligned logical tail. Never seek
                # to a non-sector offset on a FILE_FLAG_NO_BUFFERING handle.
                end = c.c_longlong(self.pos)
                if not set_info(handle, 6, c.byref(end), c.sizeof(end)) or not flush(handle):
                    raise c.WinError(c.get_last_error())
                if not size_of(handle, c.byref(size)):
                    raise c.WinError(c.get_last_error())
                if size.value != self.pos:
                    raise OSError("unexpected staging length")
                self.length = size.value
                self.writing = False
                self.rewind()

            def skip_to(self, offset):
                """Advance a plain reader to a later aligned block on this exclusive handle."""
                if (create_new or resume_staging or self.writing or type(offset) is not int
                        or offset % MIB or not self.pos <= offset <= self.length):
                    raise ValueError("invalid direct read offset")
                if offset != self.pos and not seek(handle, offset, None, 0):
                    raise c.WinError(c.get_last_error())
                self.pos = offset

            def rewind(self):
                if self.writing:
                    raise ValueError("cannot rewind while writing")
                if not seek(handle, 0, None, 0):
                    raise c.WinError(c.get_last_error())
                self.pos = 0

            def rename_new(self, dest):
                if not (create_new or resume_staging) or self.writing or dest.parent != path.parent:
                    raise ValueError("expected a finished file and a sibling target")
                if resume_staging and path != dest.with_suffix(".gguf.pending"):
                    raise ValueError("expected a finished file and a sibling target")
                name = str(dest.absolute())
                n = len(name.encode("utf-16-le"))

                class Rename(c.Structure):
                    _fields_ = [("replace", w.DWORD), ("root", w.HANDLE),
                                ("length", w.DWORD), ("name", w.WCHAR * (n // 2 + 1))]

                # FileRenameInfo, ReplaceIfExists=FALSE, same exclusive handle.
                info = Rename(0, None, n, name)
                if not set_info(handle, 3, c.byref(info), c.sizeof(info)):
                    raise c.WinError(c.get_last_error())

        yield Blocks()
    finally:
        if buf:
            free(buf, 0, 0x8000)
        close(handle)


def _direct(path, on_chunk):
    with direct_blocks(path) as stream:
        while stream.pos < stream.length:
            data = stream.read_block()
            on_chunk(data, stream.pos, stream.length)
        return stream.length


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
