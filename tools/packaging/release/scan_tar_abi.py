#!/usr/bin/env python3
"""The highest GLIBC_x.y, GLIBCXX_x.y.z and CXXABI_x.y(.z) any ELF file inside a .tar.gz needs. Streams the archive, extracts nothing.

    python -I scan_tar_abi.py <archive.tar.gz> [...] [--ceiling 2.35]

Control archives carry a Python runtime and extension modules, so their floor is what the whole archive needs, not one binary. Prints the maximum per family
with the file that needs it, the number of ELF files scanned and the files above the glibc ceiling (exit 1 when there are any).
Standard library only.
"""
import argparse
import re
import sys
import tarfile

RG = re.compile(rb"GLIBC_(\d+)\.(\d+)(?:\.(\d+))?(?![\d.])")
RX = re.compile(rb"GLIBCXX_(\d+)\.(\d+)(?:\.(\d+))?")
RC = re.compile(rb"CXXABI_(\d+)\.(\d+)(?:\.(\d+))?")


def top(rx, data):
    best = None
    for m in rx.finditer(data):
        v = tuple(int(x) if x else 0 for x in m.groups())
        if best is None or v > best:
            best = v
    return best


def fmt(v):
    return "-" if v is None else ".".join(str(x) for x in v)


def scan(path, ceiling):
    """-> (elf count, {family: (version, file)}, [(file, glibc version) above the ceiling])"""
    worst = {"GLIBC": (None, ""), "GLIBCXX": (None, ""), "CXXABI": (None, "")}
    n, over = 0, []
    with tarfile.open(path, "r|gz") as t:
        for m in t:
            if not m.isreg() or m.size < 64:
                continue
            f = t.extractfile(m)
            head = f.read(4)
            if head != b"\x7fELF":
                continue
            data = head + f.read()
            n += 1
            for key, rx in (("GLIBC", RG), ("GLIBCXX", RX), ("CXXABI", RC)):
                v = top(rx, data)
                if v is not None and (worst[key][0] is None or v > worst[key][0]):
                    worst[key] = (v, m.name)
            g = top(RG, data)
            if g is not None and g[:2] > ceiling:
                over.append((m.name, fmt(g)))
    return n, worst, over


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("archives", nargs="+")
    ap.add_argument("--ceiling", default="2.35", help="glibc ceiling, major.minor (2.35 = Ubuntu 22.04; a linux-aarch64 package may need a plan's own floor)")
    a = ap.parse_args(argv)
    ceil = tuple(int(x) for x in a.ceiling.split("."))
    rc = 0
    for path in a.archives:
        n, worst, over = scan(path, ceil)
        print("ARCHIVE %s ELF files %d" % (path, n))
        for key in ("GLIBC", "GLIBCXX", "CXXABI"):
            print("  max %s %s  (%s)" % (key, fmt(worst[key][0]), worst[key][1]))
        print("  above glibc %s: %d file(s)" % (a.ceiling, len(over)))
        for name, v in over[:20]:
            print("    %s needs GLIBC_%s" % (name, v))
        rc = rc or (1 if over else 0)
    return rc


if __name__ == "__main__":
    sys.exit(main())
