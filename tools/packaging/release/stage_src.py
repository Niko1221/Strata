#!/usr/bin/env python3
"""Stage the release source once, for every builder.

    python -I stage_src.py --repo <release worktree> --commit <full sha> --root <new folder> [--expect-engine-version 0.1.74]
    python -I stage_src.py --repo <release worktree> --plan release-plan.json --root <new folder>

Makes (never overwrites: an existing target stops the script, use a new --root):
    <root>/COMMIT.txt            the full commit id
    <root>/w/src                 git archive of the commit (no .git: the build inputs are the tree and nothing else; no path prefix inside)
    <root>/src-<12>.tgz          the same tree as one tar.gz for the Linux / Mac / Spark builders (copy it there and extract it there); git archive embeds the commit id
    <root>/src-<12>.sha          sha256 of the tgz
    <root>/GATE-SRC.txt          the whole-tree hash of <root>/w/src (gate_src.py): what every builder must print after its own extraction
It refuses a repo with uncommitted changes in tracked files and a tree whose engine/CMakeLists.txt version is not the expected engine version
(--expect-engine-version, or the plan's control_version: the CMake project version is Control's).
"""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gate_src  # noqa: E402


def git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True)
    if r.returncode:
        sys.exit("git %s failed: %s" % (" ".join(args), r.stderr.decode("utf-8", "replace")[:300]))
    return r.stdout.decode("utf-8", "replace").strip()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", required=True, type=Path)
    ap.add_argument("--commit")
    ap.add_argument("--plan", type=Path)
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--expect-engine-version")
    a = ap.parse_args(argv)
    commit, ever = a.commit, a.expect_engine_version
    if a.plan:
        plan = json.loads(a.plan.read_text(encoding="utf-8"))
        commit, ever = commit or plan["commit"], ever or plan["control_version"]
    if not commit or not ever:
        sys.exit("give --commit and --expect-engine-version, or --plan")
    full = git(a.repo, "rev-parse", commit + "^{commit}")
    if len(full) != 40:
        sys.exit("bad commit " + commit)
    if git(a.repo, "status", "--porcelain", "--untracked-files=no"):
        sys.exit("the repo has uncommitted changes in tracked files: commit or stash first")
    short, root = full[:12], a.root
    tgz = root / ("src-%s.tgz" % short)
    for p in (root / "COMMIT.txt", root / "w" / "src", tgz):
        if p.exists():
            sys.exit("%s exists: refusing (use a new --root)" % p)
    root.mkdir(parents=True, exist_ok=True)
    with open(tgz, "wb") as f:
        if subprocess.run(["git", "-C", str(a.repo), "archive", "--format=tar.gz", full], stdout=f).returncode:
            sys.exit("git archive failed")
    dest = root / "w"
    (dest / "src").mkdir(parents=True, exist_ok=True)
    with tarfile.open(tgz, "r:gz") as t:
        t.extractall(dest / "src", filter="tar")
    cm = (dest / "src" / "engine" / "CMakeLists.txt").read_text(encoding="utf-8")
    m = re.search(r"^project\(strata VERSION ([0-9.]+) ", cm, re.M)
    ver = m.group(1) if m else "?"
    if ver != ever:
        sys.exit("engine/CMakeLists.txt says %s, expected %s (bump first)" % (ver, ever))
    digest = hashlib.sha256(tgz.read_bytes()).hexdigest()
    tree, n = gate_src.tree_hash(str(dest / "src"))
    (root / ("src-%s.sha" % short)).write_text("%s  %s\n" % (digest, tgz.name), encoding="utf-8", newline="\n")
    (root / "COMMIT.txt").write_text(full + "\n", encoding="utf-8", newline="\n")
    (root / "GATE-SRC.txt").write_text("%s files=%d commit=%s\n" % (tree, n, full), encoding="utf-8", newline="\n")
    print("staged %s: %s, engine version %s, tgz %s (%d bytes) sha256 %s" % (full, dest / "src", ver, tgz.name, tgz.stat().st_size, digest))
    print("GATE-SRC tree hash %s (%d files)" % (tree, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
