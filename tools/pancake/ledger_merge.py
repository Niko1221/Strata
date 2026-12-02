#!/usr/bin/env python3
"""ledger_merge.py - union the documentation of several branches without losing a test row (AGENTS.md rules 1, 6, 7; owner order 2026-12-01: ONE dev branch).

Several agents append TEST_LEDGER.md rows and bench/specs files on different branches; the ids collide (the same T-nnn with another test, the same spec number with
another file).  This tool reads the branches with `git show` (read-only), and:

  analyse (default, and --dry-run)   print the union: rows per branch, rows only on one side, the SAME id with DIFFERENT content (a collision), the renumbering
                                     it would apply (deterministic: branches in the order given, the base first; the first holder of an id keeps it, a later holder
                                     of different content gets the next free id above every id seen), and the spec-number collisions (same number, different file
                                     name or content) with the same rule for a free number.
  --apply                            write the union into the working tree: TEST_LEDGER.md gets every missing row (renumbered rows rewritten, rows appended after the
                                     last row in id order), bench/specs gets every spec file (renumbered specs get their new number in the file name; the T ids and
                                     spec numbers inside a renumbered branch's own added text are rewritten with the same map), and --text-merge three-way merges
                                     the added text of MOD_PLAN.md and LEADS.md (git merge-file; a conflict leaves the markers and is listed).

    python tools/pancake/ledger_merge.py --base origin/port/v0223-consolidated origin/port/v0223-leads origin/port/v0223-speed ... [--dry-run|--apply] [--text-merge]
    python tools/pancake/ledger_merge.py --check            exit 1 when TEST_LEDGER.md or bench/specs of the working tree has a duplicate id / spec number
Tests: python -m pytest -q tools/pancake/test_ledger_merge.py
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROW = re.compile(r"^\| (T-\d+) \|")
SPEC = re.compile(r"^bench/specs/(\d+)([A-Za-z0-9]*)-(.+)\.json$")


def git(*args, check=True) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {p.stderr.decode('utf-8', 'replace')[:200]}")
    return p.stdout.decode("utf-8", "replace").replace("\r\n", "\n")


def norm(row: str) -> str:
    return re.sub(r"\s+", " ", row.strip())


def content_key(row: str) -> str:
    return norm(re.sub(r"^\| T-\d+ \|", "|", row))


def same_test(a: str, b: str) -> bool:
    """Same id, same date and the same first 120 characters of the item: an edit of one row, not another test."""
    fa = [c.strip() for c in a.split("|")[1:4]]
    fb = [c.strip() for c in b.split("|")[1:4]]
    return len(fa) == 3 and fa[1] == fb[1] and fa[2][:120] == fb[2][:120]


def ledger_rows(text: str) -> dict:
    """id -> row line (first occurrence; a duplicate id inside one file is reported by dup_ids)."""
    out = {}
    for line in text.split("\n"):
        m = ROW.match(line)
        if m and m.group(1) not in out:
            out[m.group(1)] = line
    return out


def dup_ids(text: str) -> list:
    seen, dups = set(), []
    for line in text.split("\n"):
        m = ROW.match(line)
        if m:
            if m.group(1) in seen:
                dups.append(m.group(1))
            seen.add(m.group(1))
    return dups


def read_ref(ref: str, path: str) -> str:
    return git("show", f"{ref}:{path}", check=False)


def specs_of(ref: str) -> dict:
    """spec file path -> blob sha for bench/specs/*.json on ref."""
    out = {}
    for line in git("ls-tree", "-r", ref, "--", "bench/specs").split("\n"):
        if not line:
            continue
        meta, path = line.split("\t", 1)
        if SPEC.match(path):
            out[path] = meta.split()[2]
    return out


def spec_number(path: str) -> str:
    m = SPEC.match(path)
    return m.group(1) + m.group(2) if m else ""


def plan(base: str, branches: list) -> dict:
    refs = [base] + branches
    held = {}            # id -> (row, ref)
    maxid = 0
    renumber = {}        # (ref, old id) -> new id
    only = {r: [] for r in refs}
    same = []
    edited = []
    by_content = {}
    collisions = []
    rows_of = {r: ledger_rows(read_ref(r, "TEST_LEDGER.md")) for r in refs}
    for r in refs:
        for tid in rows_of[r]:
            maxid = max(maxid, int(tid[2:]))
    nxt = maxid
    for r in refs:
        for tid, row in sorted(rows_of[r].items(), key=lambda kv: int(kv[0][2:])):
            if tid not in held:
                held[tid] = (row, r)
                only[r].append(tid)
            elif norm(held[tid][0]) == norm(row):
                same.append((tid, r))
            elif same_test(held[tid][0], row):
                # the same test edited on another branch (a correction, a column trimmed): the later ref in the argument order wins the text
                edited.append((tid, held[tid][1], r))
                held[tid] = (row, r)
            else:
                key = content_key(row)
                if key in by_content:   # the same foreign row already renumbered for an earlier ref
                    renumber[(r, tid)] = by_content[key]
                    continue
                nxt += 1
                new = f"T-{nxt}"
                collisions.append((tid, held[tid][1], r, new))
                renumber[(r, tid)] = new
                by_content[key] = new
                held[new] = (row.replace(f"| {tid} |", f"| {new} |", 1), r)
                only[r].append(new)
    # specs
    spec_held = {}       # number -> (path, sha, ref)
    spec_coll = []
    spec_renum = {}
    nums = {}
    for r in refs:
        for path, sha in specs_of(r).items():
            n = spec_number(path)
            if n not in spec_held:
                spec_held[n] = (path, sha, r)
            elif spec_held[n][1] == sha and spec_held[n][0] == path:
                pass
            elif spec_held[n][0] == path and spec_held[n][1] != sha:
                spec_coll.append((n, path, spec_held[n][2], r, "same name, different content"))
            elif spec_held[n][1] == sha:
                spec_coll.append((n, path, spec_held[n][2], r, "same content, different name " + spec_held[n][0]))
            else:
                spec_coll.append((n, path, spec_held[n][2], r, "different file (held: " + spec_held[n][0] + ")"))
    return dict(refs=refs, held=held, only=only, same=same, edited=edited, collisions=collisions, renumber=renumber, rows_of=rows_of,
                spec_coll=spec_coll, spec_held=spec_held)


def report(p: dict) -> None:
    print("rows per ref (own / total):")
    for r in p["refs"]:
        print(f"  {r}: {len(p['rows_of'][r])} rows, {len(p['only'][r])} new to the union")
    print(f"union: {len(p['held'])} rows; same id and same content on several refs: {len(p['same'])}")
    print(f"EDITED ROWS (same id, same test, text differs; the later ref wins): {len(p['edited'])}")
    for tid, first, later in p["edited"]:
        print(f"  {tid}: {first} -> {later}")
    print(f"ID COLLISIONS (same id, different content): {len(p['collisions'])}")
    for tid, first, later, new in p["collisions"]:
        print(f"  {tid}: held by {first}; {later} has another test -> {new}")
    print(f"SPEC-NUMBER COLLISIONS: {len(p['spec_coll'])}")
    for n, path, first, later, why in p["spec_coll"]:
        print(f"  {n}: {path} ({later}) against {first}: {why}")


def rewrite_added_lines(doc_text: str, ref: str, base: str, path: str, mapping: dict) -> tuple:
    """In doc_text, rewrite the T ids of `mapping` on exactly the lines that `ref` added to `path` (against its merge-base with base)."""
    if not mapping:
        return doc_text, 0
    mb = git("merge-base", base, ref).strip()
    diff = git("diff", "-U0", mb, ref, "--", path)
    n = 0
    for line in diff.split("\n"):
        if line.startswith("+") and not line.startswith("+++"):
            old = line[1:]
            new = old
            for o, nw in mapping.items():
                new = re.sub(rf"\b{o}\b", nw, new)
            if new != old and old in doc_text:
                doc_text = doc_text.replace(old, new, 1)
                n += 1
    return doc_text, n


def apply(p: dict, text_merge: bool) -> None:
    ledger = (ROOT / "TEST_LEDGER.md").read_text(encoding="utf-8", newline="")
    crlf = "\r\n" in ledger
    lines = ledger.replace("\r\n", "\n").split("\n")
    have = {ROW.match(l).group(1) for l in lines if ROW.match(l)}
    add = sorted((int(t[2:]), row) for t, (row, _r) in p["held"].items() if t not in have)
    if add:
        idx = max(i for i, l in enumerate(lines) if ROW.match(l))
        lines[idx + 1:idx + 1] = [row for _n, row in add]
    out = "\n".join(lines)
    if crlf:
        out = out.replace("\n", "\r\n")
    (ROOT / "TEST_LEDGER.md").write_text(out, encoding="utf-8", newline="")
    print(f"TEST_LEDGER.md: {len(add)} rows added")
    # specs: copy every file missing on the working tree (a number collision with different content gets the next free number)
    spec_dir = ROOT / "bench" / "specs"
    taken = {spec_number(f"bench/specs/{f.name}") for f in spec_dir.glob("*.json")}
    copied = 0
    for r in p["refs"][1:]:
        for path, sha in sorted(specs_of(r).items()):
            if (ROOT / path).exists():
                continue
            n = spec_number(path)
            if n in taken:
                print(f"  SPEC COLLISION left for a human: {path} from {r} (number {n} is taken by another file)")
                continue
            body = git("show", f"{r}:{path}")
            for (rr, o), nw in p["renumber"].items():
                if rr == r:
                    body = re.sub(rf"\b{o}\b", nw, body)
            (ROOT / path).write_bytes(body.encode("utf-8"))
            taken.add(n)
            copied += 1
    print(f"bench/specs: {copied} files copied")
    # the docs of the working tree already hold the union text (a merge of the branches with the union driver): re-point the renumbered branches' own lines
    base = p["refs"][0]
    for r in p["refs"][1:]:
        mp = {o: nw for (rr, o), nw in p["renumber"].items() if rr == r}
        if not mp:
            continue
        for doc in ("MOD_PLAN.md", "LEADS.md"):
            cur = ROOT / doc
            txt = cur.read_text(encoding="utf-8", newline="")
            crlf2 = "\r\n" in txt
            txt, n = rewrite_added_lines(txt.replace("\r\n", "\n"), r, base, doc, mp)
            if crlf2:
                txt = txt.replace("\n", "\r\n")
            cur.write_text(txt, encoding="utf-8", newline="")
            print(f"  {doc}: {n} line(s) of {r} re-pointed ({mp})")
    if text_merge:
        for r in p["refs"][1:]:
            mb = git("merge-base", base, r).strip()
            for doc in ("MOD_PLAN.md", "LEADS.md"):
                cur = ROOT / doc
                theirs = read_ref(r, doc)
                ancestor = read_ref(mb, doc)
                for (rr, old), new in p["renumber"].items():
                    if rr == r:
                        theirs = re.sub(rf"\b{old}\b", new, theirs)
                with tempfile.TemporaryDirectory() as d:
                    a, b = Path(d) / "a", Path(d) / "b"
                    a.write_text(ancestor, encoding="utf-8", newline="")
                    b.write_text(theirs, encoding="utf-8", newline="")
                    cur_text = cur.read_text(encoding="utf-8", newline="")
                    c = Path(d) / "c"
                    crlf2 = "\r\n" in cur_text
                    c.write_text(cur_text.replace("\r\n", "\n"), encoding="utf-8", newline="")
                    rc = subprocess.run(["git", "merge-file", "-p", str(c), str(a), str(b)], capture_output=True)
                    merged = rc.stdout.decode("utf-8", "replace")
                    if rc.returncode < 0:
                        print(f"  {doc} from {r}: merge-file failed")
                        continue
                    if crlf2:
                        merged = merged.replace("\n", "\r\n")
                    cur.write_text(merged, encoding="utf-8", newline="")
                    print(f"  {doc} from {r}: {rc.returncode} conflict(s)")


def write_archived() -> None:
    """Run spec_lint over bench/specs and list every spec that has a phantom arm (its switch's code is not on this branch) in bench/specs/archived_specs.json."""
    import json
    out = subprocess.run([sys.executable, str(ROOT / "tools" / "pancake" / "spec_lint.py"), "--include-archived"], cwd=ROOT, capture_output=True).stdout.decode("utf-8", "replace")
    names = sorted({m.group(1) for line in out.split("\n") for m in [re.match(r"(?:PHANTOM-ENV|PHANTOM-FLAG|PREDICT|INERT-GATE)\s+(\S+\.json)", line)] if m})
    doc = {"note": "Specs kept as the history of a test (TEST_LEDGER.md names them). The code of their switches is not on this branch: it is reachable through the archive tag of the branch "
                   "that carried it (LEADS.md rows name the tag). spec_lint skips them unless --include-archived. Regenerate: python tools/pancake/ledger_merge.py --write-archived",
           "specs": names}
    (ROOT / "bench" / "specs" / "archived_specs.json").write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8", newline="")
    print(f"bench/specs/archived_specs.json: {len(names)} specs")


def check() -> int:
    bad = 0
    d = dup_ids((ROOT / "TEST_LEDGER.md").read_text(encoding="utf-8"))
    if d:
        print("duplicate ledger ids:", ", ".join(d))
        bad = 1
    nums = {}
    for f in sorted((ROOT / "bench" / "specs").glob("*.json")):
        m = re.match(r"(\d+[A-Za-z0-9]*)-", f.name)
        if m:
            nums.setdefault(m.group(1), []).append(f.name)
    for n, names in nums.items():
        if len(names) > 1:
            print("spec number used twice:", n, names)
            bad = 1
    print("ledger_merge --check:", "FAILED" if bad else "ok")
    return bad


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("branches", nargs="*", help="refs to union, in priority order (the first holder of an id keeps it)")
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--text-merge", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--print-map", action="store_true", help="print the renumbering of each ref as T-old=T-new,... (for dev_merge.py pick --renumber)")
    ap.add_argument("--write-archived", action="store_true", help="list the specs with a phantom arm in bench/specs/archived_specs.json (spec_lint skips them)")
    a = ap.parse_args(argv)
    if a.check:
        return check()
    if a.write_archived:
        write_archived()
        return 0
    p = plan(a.base, a.branches)
    if a.print_map:
        refs = {}
        for (r, o), nw in p["renumber"].items():
            refs.setdefault(r, []).append(f"{o}={nw}")
        for r, v in refs.items():
            print(f"{r}: {','.join(sorted(v))}")
        return 0
    report(p)
    if a.apply and not a.dry_run:
        apply(p, a.text_merge)
    return 0


if __name__ == "__main__":
    sys.exit(main())
