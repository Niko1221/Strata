"""Digest of a directory tree, independent of timestamps, owners and archive format.

    python3 -I tree_digest.py <dir>                      prints "<files> <bytes> <sha256>"
    python3 -I tree_digest.py <dir> --expect-files N --expect-bytes B --expect-tree HEX    verifies (exit 4 on a mismatch)

Per regular file (sorted by the UTF-8 bytes of the relative path) the line "<sha256>  ./<path>\\n" goes into the aggregate; a symlink adds
"L  ./<path> -> <target>\\n". "bytes" is the sum of the regular files' sizes. Same recipe as the whole-tree gate of a release commit
(gate_src.py) for regular files, plus the link lines.
"""
import argparse
import hashlib
import os
import sys


def digest(root, links=True):
    entries = []
    for dp, dn, fn in os.walk(root):
        for name in list(dn) + fn:
            p = os.path.join(dp, name)
            if os.path.islink(p):
                entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "L"))
                if name in dn:
                    dn.remove(name)  # never walk into a linked directory
            elif os.path.isfile(p):
                entries.append((os.path.relpath(p, root).replace(os.sep, "/"), "F"))
    entries.sort(key=lambda e: e[0].encode("utf-8"))
    agg = hashlib.sha256()
    files = size = 0
    for rel, kind in entries:
        p = os.path.join(root, *rel.split("/"))
        if kind == "F":
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for b in iter(lambda: f.read(1 << 20), b""):
                    h.update(b)
            agg.update(("%s  ./%s\n" % (h.hexdigest(), rel)).encode("utf-8"))
            files += 1
            size += os.path.getsize(p)
        elif links:
            agg.update(("L  ./%s -> %s\n" % (rel, os.readlink(p))).encode("utf-8", "surrogateescape"))
    return files, size, agg.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--expect-files", type=int)
    ap.add_argument("--expect-bytes", type=int)
    ap.add_argument("--expect-tree")
    a = ap.parse_args()
    files, size, tree = digest(a.dir)
    print("%d %d %s" % (files, size, tree))
    bad = []
    if a.expect_files is not None and files != a.expect_files:
        bad.append("files %d != %d" % (files, a.expect_files))
    if a.expect_bytes is not None and size != a.expect_bytes:
        bad.append("bytes %d != %d" % (size, a.expect_bytes))
    if a.expect_tree is not None and tree != a.expect_tree.lower():
        bad.append("tree %s != %s" % (tree, a.expect_tree))
    if bad:
        print("TREE-MISMATCH " + "; ".join(bad), file=sys.stderr)
        sys.exit(4)


if __name__ == "__main__":
    main()
