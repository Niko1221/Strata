"""Recreate the initial three-way merge for the Hakua 0.11.16 intake.

Run with Python 3 from the repository root and give a new output directory.
Fetch the official and fork histories first. The earlier imports did not add
upstream parents. Use the last matching import per file, or the closest known
source by line counts. This is a heuristic. Review the proposed base and each
conflict before using the resulting tree. This writes temporary Git objects
and a separate index. It does not change HEAD, the working tree or the current
index. Manual edits after this step are in the release commit.
"""

import collections
import json
import os
import subprocess as sp
import sys
from pathlib import Path


def git(*cmd, data=None, env=None):
    return sp.check_output(["git", *cmd], input=data, env=env)


def tree(ref):
    d = {}
    for entry in git("ls-tree", "-r", "-z", ref).split(b"\0"):
        if entry:
            meta, name = entry.split(b"\t", 1)
            d[name.decode()] = meta
    return d


def blob(meta):
    if not meta:
        return b""
    reader.stdin.write(meta.split()[2] + b"\n")
    reader.stdin.flush()
    n = int(reader.stdout.readline().split()[2])
    b = reader.stdout.read(n)
    assert reader.stdout.read(1) == b"\n"
    return b


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python intake.py NEW_OUTPUT_DIRECTORY")
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=False)
    hist = ["781d7d55abe30e99eb9394a8601f68536cf99f6c", "119f81f2eff98c9a4516fe563c90cb51ff9fd9f3", "e654c31512de7dce66cd767c210ffb28d8e26fb9", "c6957016d3345de2c4e1c8121cbf5f11dc6e0250"]
    up = "68d642db54d4e41054f74ff09d9d173dbcaa446d"
    fork = "73faa2f1d8486e624b28f6bc2e4d16c9000e722f"
    reader = sp.Popen(["git", "cat-file", "--batch"], stdin=sp.PIPE, stdout=sp.PIPE)
    refs = [tree(r) for r in hist]
    a, b = tree(fork), tree(up)
    change = {}
    for p in sorted(set(refs[0]) | set(refs[-1]) | set(b)):
        prev = [t.get(p) for t in refs]
        if a.get(p) == b.get(p) or len(set(prev + [b.get(p)])) == 1:
            continue
        # Earlier one-way integrations imported each path from different releases.
        if a.get(p) in prev:
            i = max(i for i, x in enumerate(prev) if x == a.get(p))
            why = "exact"
        elif a.get(p) is None or not any(prev):
            i = 3
            why = "missing"
        else:

            def lines(m):
                return collections.Counter(blob(m).splitlines())

            own = lines(a[p])

            def cost(m):
                official = lines(m)
                return sum((own - official).values()) + sum((official - own).values())

            scores = {m: cost(m) for m in set(prev) if m}
            i = min((j for j in range(len(prev)) if prev[j]), key=lambda j: (scores[prev[j]], -j))
            why = "diff"
        if prev[i] != b.get(p):
            change[p] = [hist[i], why]
    reader.stdin.close()
    reader.wait()
    print(collections.Counter((r, k) for r, k in change.values()))
    (out / "paths.json").write_text(json.dumps(change, indent=1))
    rows = []
    for p, (r, why) in change.items():
        m = refs[hist.index(r)].get(p)
        if m == refs[-1].get(p):
            continue
        rows.append((m if m else b"0 " + b"0" * 40) + b"\t" + p.encode() + b"\0")
    env = dict(os.environ, GIT_INDEX_FILE=str(out / "baseidx"))
    git("read-tree", hist[-1], env=env)
    git("update-index", "-z", "--index-info", data=b"".join(rows), env=env)
    base = git("commit-tree", git("write-tree", env=env).strip().decode(), "-m", "Historical per-path base for one-way Strata integration").strip().decode()
    run = sp.run(["git", "-c", "core.quotePath=false", "-c", "merge.conflictStyle=diff3", "merge-tree", "--write-tree", "--name-only", "--merge-base=" + base, fork, up], stdout=sp.PIPE)
    if run.returncode not in (0, 1):
        raise SystemExit(run.returncode)
    merge, *conf = run.stdout.decode().split("\n\n")[0].splitlines()
    print("merged", merge, "conflicts", len(conf))
    (out / "refs.json").write_text(json.dumps([base, merge, conf]))
    for p in conf:
        if p.startswith("app/host/src/locales/") or p.startswith("docs/"):
            continue
        print(p, change.get(p))
