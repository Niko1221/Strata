"""Protect tokenizer reads and legacy --engine processes on Windows."""
import os
import sys


def guarded_run(run, args, *, model_io=False):
    if os.name != "nt":
        return run(args)
    import ctypes as c
    from ctypes import wintypes as w

    # Muse-Glimmer takes GgufIO in its child process. The separate DeepSeek
    # worker needs its launcher to hold that second mutex through shutdown.
    dll = c.WinDLL("kernel32", use_last_error=True)
    create = dll.CreateMutexW
    create.argtypes, create.restype = (w.LPVOID, w.BOOL, w.LPCWSTR), w.HANDLE
    wait = dll.WaitForSingleObject
    wait.argtypes, wait.restype = (w.HANDLE, w.DWORD), w.DWORD
    dll.ReleaseMutex.argtypes = dll.CloseHandle.argtypes = (w.HANDLE,)
    name = r"Global\Strata.Muse.GgufIO.v1" if model_io else r"Global\Strata.Muse.Launch.v1"
    handle = create(None, False, name)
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
