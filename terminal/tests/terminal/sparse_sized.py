"""A file of a pinned size without the disk space: the NemoChonk tests make files of the real pack sizes (tens of GiB) with `f.truncate(size)`.  On Linux and macOS that
file is sparse; on NTFS it is NOT unless the file is marked sparse first, so one run of the NemoChonk tests took 30 to 350 GB of the owner PC's C: (0.2.35 night: C: fell to
22 GiB).  `sparse_sized(f, size)` marks the open file sparse on Windows (FSCTL_SET_SPARSE) and then sets its size; elsewhere it is f.truncate(size)."""
from __future__ import annotations

import os


def sparse_sized(f, size: int) -> None:
    if os.name == "nt":
        try:
            import ctypes
            import msvcrt
            handle = msvcrt.get_osfhandle(f.fileno())
            returned = ctypes.c_ulong(0)
            ctypes.windll.kernel32.DeviceIoControl(ctypes.c_void_p(handle), 0x000900C4, None, 0, None, 0, ctypes.byref(returned), None)   # FSCTL_SET_SPARSE
        except Exception:                               # noqa: BLE001 - a volume without sparse files: the size is set as before
            pass
    if os.name == "nt" and size > 0:
        f.seek(size - 1)                                 # one byte at the end: the rest stays a hole (SetEndOfFile on a sparse file still allocated ~15% in the probe)
        f.write(b"\x00")
        f.flush()
        return
    f.truncate(size)
