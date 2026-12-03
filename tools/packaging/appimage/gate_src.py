"""GATE-SRC for a freshly extracted release tree (the whole-tree hash INT names for a release commit):
for every regular file (symlinks skipped), sorted by relative path bytes, the line "<sha256>  ./<path>\\n"; the aggregate is the sha256 of all lines.

    python3 -I gate_src.py <dir> --expect <64-hex tree hash> --frozen <40-hex commit>

Prints: GATE-SRC <hash> expected <hash> files=<n> frozen=<commit>, then GATE-SRC-OK, or GATE-SRC-MISMATCH and exit 4.
Run it right after the extraction and before any build step writes into the tree (BUILD_ID, node_modules, staged resources)."""
import argparse
import hashlib
import os
import sys


def tree_hash(root):
    rel = []
    for dp, dn, fn in os.walk(root):
        for f in fn:
            p = os.path.join(dp, f)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            rel.append(os.path.relpath(p, root).replace(os.sep, "/"))
    rel.sort(key=lambda s: s.encode("utf-8"))
    agg = hashlib.sha256()
    for r in rel:
        h = hashlib.sha256()
        with open(os.path.join(root, *r.split("/")), "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        agg.update(("%s  ./%s\n" % (h.hexdigest(), r)).encode("utf-8"))
    return agg.hexdigest(), len(rel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--expect", required=True)
    ap.add_argument("--frozen", required=True)
    a = ap.parse_args()
    h, n = tree_hash(a.dir)
    print("GATE-SRC %s expected %s files=%d frozen=%s" % (h, a.expect.lower(), n, a.frozen))
    if h != a.expect.lower():
        print("GATE-SRC-MISMATCH")
        sys.exit(4)
    print("GATE-SRC-OK")


if __name__ == "__main__":
    main()
