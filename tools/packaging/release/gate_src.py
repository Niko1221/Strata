#!/usr/bin/env python3
"""GATE-SRC: the commit and the whole-tree hash of a freshly extracted release source tree.

Recipe (the same as the frozen gate of the release lanes): for every regular file (symbolic links are skipped), sorted by the UTF-8 bytes of its
relative path, the line ``<sha256>  ./<path>\\n``; the tree hash is the sha256 of all lines together.

    python3 -I gate_src.py <dir> --expect <64-hex tree hash> --frozen <40-hex commit>        # check an extracted tree
    python3 -I gate_src.py <dir> --print                                                      # only print the hash
    python3 -I gate_src.py --plan release-plan.json <dir>                                     # expected hash and commit from the plan

Prints ``GATE-SRC <hash> expected <hash> files=<n> frozen=<commit>`` and then ``GATE-SRC-OK``, or ``GATE-SRC-MISMATCH`` and exit 4.
Run it right after the extraction and BEFORE any build step writes into the tree (BUILD_ID, node_modules, staged resources): every builder
(Windows, Linux, Mac, the AppImage chain) starts from this line, so all of them build the same bytes.
Standard library only.
"""
import argparse
import hashlib
import json
import os
import sys


def tree_hash(root):
    """(hash, file count) of the tree under `root`."""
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


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dir")
    ap.add_argument("--expect", help="the expected 64-hex tree hash")
    ap.add_argument("--frozen", help="the 40-hex release commit (printed; it names what the tree is)")
    ap.add_argument("--plan", help="a release plan: --expect and --frozen come from it")
    ap.add_argument("--print", dest="only_print", action="store_true", help="print the hash and the file count only")
    a = ap.parse_args(argv)
    h, n = tree_hash(a.dir)
    if a.only_print:
        print("%s files=%d" % (h, n))
        return 0
    expect, frozen = a.expect, a.frozen
    if a.plan:
        plan = json.load(open(a.plan, encoding="utf-8"))
        expect, frozen = expect or plan["tree_hash"], frozen or plan["commit"]
    if not expect or not frozen:
        sys.exit("give --expect and --frozen, or --plan")
    print("GATE-SRC %s expected %s files=%d frozen=%s" % (h, expect.lower(), n, frozen))
    if h != expect.lower():
        print("GATE-SRC-MISMATCH")
        return 4
    print("GATE-SRC-OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
