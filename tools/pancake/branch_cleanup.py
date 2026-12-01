#!/usr/bin/env python3
"""branch_cleanup.py - classify every origin branch, archive-tag the ones that go, verify the tags, delete the branches (owner order 2026-12-02).

    python tools/pancake/branch_cleanup.py inventory            writes bench/results/2026-12-02-branch-cleanup/branches.tsv (name, head, date, class, tag, reason)
    python tools/pancake/branch_cleanup.py tag [--push]         annotated tags archive/<branch>-2026-12-01 for every ARCHIVE-THEN-DELETE branch (an existing
                                                                archive/<branch>-2026-11-28 whose commit equals the branch head is reused); --push publishes them
    python tools/pancake/branch_cleanup.py verify               git ls-remote --tags origin: every tag exists and points at the branch head; prints the mismatch count
    python tools/pancake/branch_cleanup.py delete [--yes]       deletes the ARCHIVE-THEN-DELETE branches with `git push origin --delete`, one by one, stops at the first
                                                                error; refuses unless verify has 0 mismatches and the branch head is contained in its tag
No force push, no history rewrite, never main / dev / positives / the KEEP list.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEEP = {
    "main": "trunk; untouched until the box validates `positives`",
    "dev": "the box's test tree (positives + every pending switch)",
    "positives": "the tree that becomes main",
    "port/v0223": "the port session's branch: never touched",
    "port/v0223-leads": "the box results branch until the pending box tests finish (then folded into dev)",
    "updated-strata": "the old v0.2.16 port the old box queue used (owner rule)",
    "NetworkPancake": "research branch, never deleted (AGENTS.md)",
}
REASON = {
    "port/v0223-dual-drafter": "picked into dev (9c7b9d407 lineage); code lives on dev, pending the box test of spec 974",
    "port/v0223-drafter-probe": "the probe is in positives and dev",
    "port/v0223-dev-review": "the review table is in positives and dev (bench/results/2026-12-01-dev-completeness)",
    "slim": "superseded by positives",
    "dev-prep": "docs union and tools are in positives and dev",
    "port/rdna3-decode": "the old line; its bench/results stay reachable through the archive tag",
    "main-backup-2026-11-20": "old main backup, archive-like",
    "updated-strata-rdna3": "paused port of the other project (owner: keep updated-strata only)",
    "updated-strata-v0.2.17": "reduced port on v0.2.17 (owner: keep updated-strata only)",
}


def git(*a, check=False):
    p = subprocess.run(["git", *a], cwd=ROOT, capture_output=True)
    out = p.stdout.decode("utf-8", "replace").replace("\r", "")
    if check and p.returncode != 0:
        raise SystemExit(f"git {' '.join(a)}: {p.stderr.decode('utf-8', 'replace')[:300]}")
    return out


def branches() -> dict:
    out = git("ls-remote", "--heads", "origin")
    return {l.split("\t")[1].replace("refs/heads/", ""): l.split("\t")[0] for l in out.split("\n") if l}


def tag_name(b: str) -> str:
    return f"archive/{b}-2026-12-01"


def old_tag(b: str, head: str):
    t = f"archive/{b}-2026-11-28"
    sha = git("rev-parse", "-q", "--verify", f"refs/tags/{t}^{{commit}}").strip()
    return t if sha == head else None


def klass(b: str) -> str:
    return "KEEP" if b in KEEP else "ARCHIVE-THEN-DELETE"


def cmd_inventory(a) -> int:
    bs = branches()
    out = ROOT / "bench/results/2026-12-02-branch-cleanup"
    out.mkdir(parents=True, exist_ok=True)
    n = {"KEEP": 0, "ARCHIVE-THEN-DELETE": 0}
    with open(out / "branches.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["branch", "head", "last_commit", "class", "archive_tag", "reason"])
        for b, h in sorted(bs.items()):
            date = git("log", "-1", "--format=%cs", h).strip()
            k = klass(b)
            n[k] += 1
            reason = KEEP.get(b) or REASON.get(b) or ("old-line lead branch, tagged 2026-11-28" if b.startswith(("lead/", "lead-fix/", "integration")) else "feature / group / box branch of the v0.2.23 work: its code is in positives or dev, or archived by the tag")
            w.writerow([b, h[:9], date, k, "" if k == "KEEP" else (old_tag(b, h) or tag_name(b)), reason])
    print(len(bs), "branches:", n)
    return 0


def cmd_tag(a) -> int:
    bs = branches()
    made = reused = 0
    for b, h in sorted(bs.items()):
        if klass(b) == "KEEP":
            continue
        if old_tag(b, h):
            reused += 1
            continue
        t = tag_name(b)
        git("fetch", "-q", "origin", f"refs/heads/{b}:refs/remotes/origin/{b}")
        git("tag", "-f", "-a", t, h, "-m", f"archive of branch {b} as of 2026-12-02 ({h[:9]})", check=True)
        made += 1
        if a.push:
            git("push", "origin", f"refs/tags/{t}", check=True)
    print("tags created", made, "reused 2026-11-28 tags", reused, "pushed" if a.push else "(local only)")
    return 0


def remote_tags() -> dict:
    out = {}
    for l in git("ls-remote", "--tags", "origin").split("\n"):
        if not l:
            continue
        sha, ref = l.split("\t")
        ref = ref.replace("refs/tags/", "")
        if ref.endswith("^{}"):
            out[ref[:-3]] = sha          # the peeled commit of an annotated tag wins
        else:
            out.setdefault(ref, sha)
    return out


def cmd_verify(a) -> int:
    bs, rt = branches(), remote_tags()
    bad = 0
    for b, h in sorted(bs.items()):
        if klass(b) == "KEEP":
            continue
        t = old_tag(b, h) or tag_name(b)
        if rt.get(t) != h:
            bad += 1
            print("MISMATCH", b, "tag", t, "remote", (rt.get(t) or "missing")[:9], "branch", h[:9])
    print("verify: tags checked", sum(1 for b in bs if klass(b) != "KEEP"), "mismatches", bad)
    return 1 if bad else 0


def cmd_delete(a) -> int:
    if cmd_verify(a) != 0:
        raise SystemExit("verify has mismatches: nothing deleted")
    bs = branches()
    deleted = []
    for b, h in sorted(bs.items()):
        if klass(b) == "KEEP":
            continue
        if not a.yes:
            print("would delete", b)
            continue
        t = old_tag(b, h) or tag_name(b)
        now = git("ls-remote", "origin", f"refs/heads/{b}").split("	")[0]
        if now != h or remote_tags().get(t) != h:
            print("STOP at", b, "the branch moved or its tag is not at its head: not deleted")
            break
        p = subprocess.run(["git", "push", "origin", "--delete", b], cwd=ROOT, capture_output=True)
        if p.returncode != 0:
            print("STOP at", b, p.stderr.decode("utf-8", "replace")[:200])
            break
        deleted.append(b)
        print("deleted", b)
    print("deleted", len(deleted))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("inventory")
    t = sp.add_parser("tag"); t.add_argument("--push", action="store_true")
    sp.add_parser("verify")
    d = sp.add_parser("delete"); d.add_argument("--yes", action="store_true")
    a = ap.parse_args(argv)
    return {"inventory": cmd_inventory, "tag": cmd_tag, "verify": cmd_verify, "delete": cmd_delete}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
