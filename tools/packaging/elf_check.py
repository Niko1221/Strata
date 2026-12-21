#!/usr/bin/env python3
"""The RUNPATH / RPATH of an ELF file, read from its dynamic section by hand (no readelf needed, standard library only), and the rule for engine packages.

An engine package must be runnable on a PC that has only the GPU driver: the program and the libraries it bundles must look for the libraries beside them (`$ORIGIN`), never in a
folder of the build machine (a toolkit's lib64, /opt/rocm/lib, a conda prefix).  A build-machine path hides a missing bundled library on the build box (the library resolves there) and
breaks the PC that lacks it.  package_engine.py refuses such a Linux package (`problems`); the read-only audit is

    python tools/packaging/elf_check.py FILE_OR_FOLDER [...]       # exit 1 when any ELF has a RUNPATH / RPATH entry that does not start with $ORIGIN
"""
from __future__ import annotations

import struct
import sys
from pathlib import Path

DT_STRTAB, DT_STRSZ, DT_RPATH, DT_RUNPATH = 5, 10, 15, 29
PT_LOAD, PT_DYNAMIC = 1, 2


def is_elf(data: bytes) -> bool:
    return len(data) >= 64 and data[:4] == b"\x7fELF"


def dynstr_mapped(data: bytes) -> bool:
    """True unless the ELF image has PT_LOAD program headers and its dynamic string table (DT_STRTAB..DT_STRTAB+DT_STRSZ) falls outside
    every PT_LOAD segment (#7663: running objcopy --strip-debug after patchelf --set-rpath leaves .dynstr unmapped so ld.so exits 127)."""
    if not is_elf(data):
        return True
    is64 = data[4] == 2
    e = "<" if data[5] == 1 else ">"
    try:
        if is64:
            phoff, shoff = struct.unpack_from(e + "QQ", data, 0x20)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(e + "HHHH", data, 0x36)
        else:
            phoff, shoff = struct.unpack_from(e + "II", data, 0x1C)
            phentsize, phnum, shentsize, shnum = struct.unpack_from(e + "HHHH", data, 0x2A)
        if phnum == 0:
            return True
        loads: list[tuple[int, int]] = []
        dyn_ranges: list[tuple[int, int]] = []
        for i in range(phnum):
            o = phoff + i * phentsize
            if is64:
                ptyp, _flags, poff, pvaddr, _ppaddr, pfilesz, _pmemsz, _palign = struct.unpack_from(e + "IIQQQQQQ", data, o)
            else:
                ptyp, poff, pvaddr, _ppaddr, pfilesz, _pmemsz, _flags, _palign = struct.unpack_from(e + "IIIIIIII", data, o)
            if ptyp == PT_LOAD:
                loads.append((pvaddr, pfilesz))
            elif ptyp == PT_DYNAMIC:
                dyn_ranges.append((poff, pfilesz))
        if not loads:
            return True
        if not dyn_ranges and shnum > 0:
            for i in range(shnum):
                o = shoff + i * shentsize
                fmt = "IIQQQQIIQQ" if is64 else "IIIIIIIIII"
                _name, typ, _flags, _addr, off, size, _link, _info, _align, _entsize = struct.unpack_from(e + fmt, data, o)
                if typ == 6:
                    dyn_ranges.append((off, size))
        step = 16 if is64 else 8
        for off, size in dyn_ranges:
            strtab: int | None = None
            strsz = 1
            for p in range(off, off + size, step):
                tag, val = struct.unpack_from(e + ("qQ" if is64 else "iI"), data, p)
                if tag == 0:
                    break
                if tag == DT_STRTAB:
                    strtab = val
                elif tag == DT_STRSZ:
                    strsz = max(1, val)
            if strtab is not None and not any(vaddr <= strtab and strtab + strsz <= vaddr + filesz for vaddr, filesz in loads):
                return False
        return True
    except (struct.error, ValueError, IndexError):
        return True


def runpath_entries(data: bytes) -> list[str]:
    """Every entry of DT_RUNPATH and DT_RPATH of an ELF image (bytes), in file order; [] for a file that is not an ELF or has none (or cannot be read)."""
    if not is_elf(data):
        return []
    is64 = data[4] == 2
    e = "<" if data[5] == 1 else ">"
    try:
        if is64:
            shoff, = struct.unpack_from(e + "Q", data, 0x28)
            shentsize, shnum = struct.unpack_from(e + "HH", data, 0x3A)
        else:
            shoff, = struct.unpack_from(e + "I", data, 0x20)
            shentsize, shnum = struct.unpack_from(e + "HH", data, 0x2E)
        sections = []
        for i in range(shnum):
            o = shoff + i * shentsize
            fmt = "IIQQQQIIQQ" if is64 else "IIIIIIIIII"
            _name, typ, _flags, _addr, off, size, link, _info, _align, _entsize = struct.unpack_from(e + fmt, data, o)
            sections.append((typ, off, size, link))
        found: list[str] = []
        for typ, off, size, link in sections:
            if typ != 6:                                                    # SHT_DYNAMIC
                continue
            stroff = sections[link][1]
            step = 16 if is64 else 8
            for p in range(off, off + size, step):
                tag, val = struct.unpack_from(e + ("qQ" if is64 else "iI"), data, p)
                if tag in (DT_RPATH, DT_RUNPATH):
                    end = data.index(b"\0", stroff + val)
                    found += data[stroff + val:end].decode("utf-8", "replace").split(":")
        return [x for x in found if x]
    except (struct.error, ValueError, IndexError):
        return []


def bad_entries(data: bytes) -> list[str]:
    """The RUNPATH / RPATH entries of an ELF image that do not start with $ORIGIN (`\\$ORIGIN` / `${ORIGIN}` count as $ORIGIN)."""
    return [p for p in runpath_entries(data) if not p.startswith(("$ORIGIN", "${ORIGIN}"))]


def problems(path: Path) -> list[str]:
    """For a file on disk: one line per RUNPATH / RPATH entry that is not $ORIGIN based, plus an unmapped .dynstr check (#7663)."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return []
    out = [f"{Path(path).name}: RUNPATH names {p!r}: it must be $ORIGIN only (build with CMAKE_BUILD_WITH_INSTALL_RPATH=ON and CMAKE_INSTALL_RPATH=$ORIGIN)" for p in bad_entries(data)]
    if not dynstr_mapped(data):
        out.append(f"{Path(path).name}: .dynstr (DT_STRTAB) is not covered by any PT_LOAD segment (strip/objcopy must run before patchelf)")
    return out


MACHO_MAGICS = (b"\xcf\xfa\xed\xfe", b"\xfe\xed\xfa\xcf", b"\xca\xfe\xba\xbe", b"\xbe\xba\xfe\xca")


def archive_problems(archive: Path, entrypoint: str = "") -> list[str]:
    """For a Linux / macOS engine package archive (.tar.gz / .tar.xz / .tar): the program must be executable in the tar header, or a PC that unpacks it gets "Permission denied" (a package
    copied through a Windows folder loses the bits).  Checked: the entrypoint, and every top-level ELF / Mach-O file that is not a library (strata-vision, strata-split-*, ...)."""
    import tarfile
    out: list[str] = []
    try:
        with tarfile.open(archive, "r:*") as t:
            seen = False
            for m in t:
                if not m.isfile():
                    continue
                name = m.name[2:] if m.name.startswith("./") else m.name
                fh = t.extractfile(m)
                head = fh.read(4) if fh else b""
                is_program = "/" not in name and (head == b"\x7fELF" or head in MACHO_MAGICS) and ".so" not in name and not name.endswith(".dylib")
                if name == entrypoint:
                    seen = True
                if (name == entrypoint or is_program) and not m.mode & 0o111:
                    out.append(f"{name}: mode {oct(m.mode)} in the archive, it must be executable (0o755)")
            if entrypoint and not seen:
                out.append(f"{entrypoint}: not in the archive")
    except (tarfile.TarError, OSError) as exc:
        out.append(f"{archive}: cannot be read as a tar archive ({exc})")
    return out


def main(argv=None) -> int:
    paths = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not paths:
        print(__doc__)
        return 2
    status = 0
    for root in paths:
        for f in ([root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())):
            for line in problems(f):
                print(line)
                status = 1
    return status


if __name__ == "__main__":
    raise SystemExit(main())
