"""A fake pack of the pinned size that costs no disk: a SPARSE file.

`f.truncate(size)` on a plain NTFS file writes the zeros (a 47 GiB pack: 47 GiB of disk and minutes of writing; on 12-19 it took the owner PC's C: from 100 GB free down to 35 GB, below the 55 GB floor).
On Windows the file is flagged sparse with FSCTL_SET_SPARSE BEFORE it is extended, so the extension is a hole; on Linux and macOS truncate is sparse already.  If the flag cannot be set the
helper refuses a size above 1 GiB instead of writing it.
"""
from __future__ import annotations

import os
from pathlib import Path

LIMIT_NOT_SPARSE = 1 << 30


def _windows_sparse(path: Path, size: int) -> bool:
    """Create the file, set FSCTL_SET_SPARSE, move to `size` and SetEndOfFile.  True when it worked."""
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.DeviceIoControl.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, wintypes.LPVOID, wintypes.DWORD, ctypes.POINTER(wintypes.DWORD), wintypes.LPVOID]
    k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    k32.SetEndOfFile.argtypes = [wintypes.HANDLE]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    GENERIC_RW = 0xC0000000
    CREATE_ALWAYS, ATTR_NORMAL = 2, 0x80
    h = k32.CreateFileW(str(path), GENERIC_RW, 0, None, CREATE_ALWAYS, ATTR_NORMAL, None)
    if h in (None, wintypes.HANDLE(-1).value):
        return False
    try:
        got = wintypes.DWORD(0)
        if not k32.DeviceIoControl(h, 0x000900C4, None, 0, None, 0, ctypes.byref(got), None):          # FSCTL_SET_SPARSE
            return False
        pos = ctypes.c_longlong(0)
        if not k32.SetFilePointerEx(h, ctypes.c_longlong(size), ctypes.byref(pos), 0) or not k32.SetEndOfFile(h):
            return False
        return True
    finally:
        k32.CloseHandle(h)


def make_sparse(path, size: int) -> Path:
    """Create `path` with the given size and (practically) no allocated disk."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        if _windows_sparse(p, size):
            return p
        if size > LIMIT_NOT_SPARSE:
            raise RuntimeError(f"cannot make {p} sparse: refusing to write {size} bytes of zeros")
    with open(p, "wb") as f:
        f.truncate(size)
    return p
