#!/usr/bin/env python3
"""Which update PUBLIC keys are built into Control? Reads terminal/strata_control/update_keys.json at the release commit and the same file inside every Control
archive (and the installer's bundled Control), and compares the key list with the release feed public key file and a test key public file.

    python -I verify_control_keys.py --src <release worktree> --commit <40 hex> --release-pub <feed-key.pub.json> [--test-pub <test feed-key.pub.json>] <archive> [<archive> ...]
    (.tar.gz or .zip archives)

Each line says OK only if the release public key is present with the same public value and no test key is. Only PUBLIC key files are read (paths come from the
command line; nothing is looked up by default). Exit 1 if any list is wrong or an archive has no update_keys.json. Standard library only.
"""
import argparse
import json
import subprocess
import sys
import tarfile
import zipfile
from pathlib import Path


def _ids(raw):
    d = json.loads(raw)
    keys = d.get("keys") if isinstance(d, dict) else d
    return [(k.get("key_id"), k.get("public")) for k in keys]


def _pubs(path):
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    keys = d.get("keys") if isinstance(d, dict) and "keys" in d else [d]
    return [(k.get("key_id"), k.get("public")) for k in keys]


def judge(raw, rel_pub, tst_pub):
    """-> (ok, message) for one update_keys.json."""
    got = _ids(raw)
    names = [g[0] for g in got]
    has_rel = all(r in got for r in rel_pub)
    has_tst = any(t in got for t in tst_pub)
    ok = has_rel and not has_tst
    return ok, "key ids %s; release public key present with the same public value: %s; test key present: %s -> %s" % (names, has_rel, has_tst, "OK" if ok else "WRONG")


def member_raw(path):
    p = Path(path)
    if p.suffix == ".zip":
        with zipfile.ZipFile(p) as z:
            for n in z.namelist():
                if n.endswith("strata_control/update_keys.json"):
                    return z.read(n)
    else:
        with tarfile.open(p) as t:
            for m in t:
                if m.name.endswith("strata_control/update_keys.json"):
                    return t.extractfile(m).read()
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--commit", required=True)
    ap.add_argument("--release-pub", required=True, type=Path)
    ap.add_argument("--test-pub", type=Path, default=None)
    ap.add_argument("archives", nargs="*")
    a = ap.parse_args(argv)
    rel_pub = _pubs(a.release_pub)
    tst_pub = _pubs(a.test_pub) if a.test_pub else []
    bad = 0
    r = subprocess.run(["git", "-C", str(a.src), "show", "%s:terminal/strata_control/update_keys.json" % a.commit], capture_output=True)
    ok, msg = judge(r.stdout, rel_pub, tst_pub) if r.returncode == 0 else (False, "cannot read update_keys.json at the commit")
    print("git %s: %s" % (a.commit[:12], msg))
    bad += not ok
    for arc in a.archives:
        raw = member_raw(arc)
        if raw is None:
            print("%s: no update_keys.json inside" % Path(arc).name)
            bad += 1
            continue
        ok, msg = judge(raw, rel_pub, tst_pub)
        print("%s: %s" % (Path(arc).name, msg))
        bad += not ok
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
