"""Protect tokenizer reads and legacy --engine processes on Windows."""
import os
import sys


def guarded_run(run, args):
    if os.name != "nt":
        return run(args)
    import ctypes as c
    from ctypes import wintypes as w

    # The child engine takes GgufIO itself. Hash clients must take both locks.
    dll = c.WinDLL("kernel32", use_last_error=True)
    create = dll.CreateMutexW
    create.argtypes, create.restype = (w.LPVOID, w.BOOL, w.LPCWSTR), w.HANDLE
    wait = dll.WaitForSingleObject
    wait.argtypes, wait.restype = (w.HANDLE, w.DWORD), w.DWORD
    dll.ReleaseMutex.argtypes = dll.CloseHandle.argtypes = (w.HANDLE,)
    handle = create(None, False, r"Global\Strata.Muse.Launch.v1")
    if not handle:
        print("Muse launch guard unavailable", c.get_last_error(), file=sys.stderr)
        return 75
    try:
        if wait(handle, 0) not in (0, 0x80):  # acquired or abandoned
            print("Muse I/O busy or unavailable. Request skipped.", file=sys.stderr)
            return 75
        try:
            return run(args)
        finally:
            dll.ReleaseMutex(handle)
    finally:
        dll.CloseHandle(handle)
