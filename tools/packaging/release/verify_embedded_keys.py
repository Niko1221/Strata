#!/usr/bin/env python3
"""Which Tauri updater PUBLIC key does a built desktop binary embed?

    python -I verify_embedded_keys.py --release-pub <tauri-updater.key.pub> [--test-pub <test updater .pub>] <file> [--member <path inside the tar.gz>]

Searches the file (or the named member of a tar.gz) for the text of the release public key and of the test public key. Prints FOUND / not found for each and exits 1
unless the release key is found and the test key is not. Only PUBLIC key files are read, from paths on the command line. Standard library only.
"""
import argparse
import sys
import tarfile
from pathlib import Path


def search(data: bytes, rel: bytes, tst: bytes):
    return (rel in data), (bool(tst) and tst in data)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file", type=Path)
    ap.add_argument("--member", default=None)
    ap.add_argument("--release-pub", required=True, type=Path)
    ap.add_argument("--test-pub", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.member:
        with tarfile.open(a.file) as t:
            data = t.extractfile(t.getmember(a.member)).read()
    else:
        data = a.file.read_bytes()
    rel = a.release_pub.read_text(encoding="utf-8").strip().encode()
    tst = a.test_pub.read_text(encoding="utf-8").strip().encode() if a.test_pub else b""
    f_rel, f_tst = search(data, rel, tst)
    print("%s%s: %s B; release public key %s; test public key %s" % (
        a.file.name, (":" + a.member) if a.member else "", format(len(data), ","), "FOUND" if f_rel else "not found", "FOUND" if f_tst else "not found"))
    return 0 if f_rel and not f_tst else 1


if __name__ == "__main__":
    sys.exit(main())
