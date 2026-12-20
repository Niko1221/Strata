"""Coordinate Windows model readers with the Muse runner and direct_sha."""
from contextlib import contextmanager
import os


class MuseBusyError(RuntimeError):
    """Another thread or process owns the Muse model files."""


@contextmanager
def model_io():
    """Acquire without waiting. Windows permits nested calls on one thread."""
    if os.name != "nt":
        yield
        return

    # GUI/CLI parents, including legacy binaries, hold Launch. The native
    # child owns GgufIO. Never wait behind an active resident session.
    with _mutex(r"Global\Strata.Muse.Launch.v1"), _mutex(r"Global\Strata.Muse.GgufIO.v1"):
        yield


@contextmanager
def _mutex(name):
    import ctypes
    from ctypes import wintypes as win

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateMutexW
    create.argtypes = [win.LPVOID, win.BOOL, win.LPCWSTR]
    create.restype = win.HANDLE
    wait = kernel.WaitForSingleObject
    wait.argtypes = [win.HANDLE, win.DWORD]
    wait.restype = win.DWORD
    release = kernel.ReleaseMutex
    close = kernel.CloseHandle
    for fn in (release, close):
        fn.argtypes = [win.HANDLE]
        fn.restype = win.BOOL

    lock = create(None, False, name)
    if not lock:
        raise ctypes.WinError(ctypes.get_last_error())
    try:
        status = wait(lock, 0)
        if status == 258:  # WAIT_TIMEOUT
            raise MuseBusyError("Muse I/O busy: model or hash active. Request skipped.")
        if status not in (0, 0x80):  # WAIT_OBJECT_0 or WAIT_ABANDONED
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            if not release(lock):
                raise ctypes.WinError(ctypes.get_last_error())
    finally:
        close(lock)
