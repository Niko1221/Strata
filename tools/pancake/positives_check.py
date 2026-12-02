#!/usr/bin/env python3
"""positives_check.py - is every positive finding in the `positives` branch, and is every switch of every branch accounted for?  Read-only, git only.

    python tools/pancake/positives_check.py [--positives REF] [--dev REF] [--base REF] [--out DIR] [--branches REF ...]

Part 1, `positives.tsv`: one row per positive finding (ledger ids, verdict, the switch / file names, source branch and commit) and whether each name
(an env name, a flag or a file) is present in the `positives` tree (git grep of the name in engine/, terminal/, tools/; git ls-tree of a path).
Part 2, `branches.tsv`: for every branch head, every STRATA_* name that the branch ADDS in code (engine/, terminal/, tools/) against the v0.2.23 base is
classified: in-positives, in-dev (pending a box verdict), explained (a ledger row names it: the verdict is printed), review (listed in
bench/results/2026-12-01-dev-completeness/review.tsv as a switch, a parameter of one, or a bench / test token with its test state), or UNEXPLAINED.
`summary.json` counts them.  Exit 1 when a positive is missing from `positives` or a name is UNEXPLAINED.  Rerun it after every change.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ("engine", "terminal", "tools")

# (finding, ledger ids, verdict, names that must be in the tree (env / flag / file), where it came from)
POSITIVES = [
    ("PROMPT_TAIL + W64", "T-1746 T-1688 T-1691 T-1748", "POSITIVE edit +4.2 %, gate PASS", ["STRATA_PROMPT_TAIL", "STRATA_PROMPT_TAIL_W", "engine/tests/program/prompt_tail_test.cpp", "bench/specs/356-v0223-lead-prompt-tail.json"], "port/v0223-ok 4ee3d2ff8"),
    ("ADAPT_SWAPS_AUTO (opt-in)", "T-1688 T-1691 T-1746", "POSITIVE at 32K, flat in the final comparison, opt-in", ["STRATA_ADAPT_SWAPS_AUTO", "engine/tests/program/swap_budget_test.cpp", "bench/specs/354b-v0223-lead-swaps-auto-rescreen.json"], "port/v0223-ok 4ee3d2ff8"),
    ("GR_DOWN_PF=2", "T-1702 T-1744", "POSITIVE in 2 runs, exact (parity PASS)", ["STRATA_GR_DOWN_PF", "gr_parity_down_pf2", "bench/specs/426b-v0223-g6-gr-down-pf-rescreen.json"], "port/v0223-leads-coder 60446ff58"),
    ("MSG_CKPT_TAIL", "T-1729 T-1747", "POSITIVE reuse -37 % prompt time", ["STRATA_MSG_CKPT_TAIL", "engine/tests/program/message_cut_test.cpp", "bench/specs/600r-v0223-consolidated-cache-replay.json"], "port/v0223-leads-coder 8e8a2cde8"),
    ("draft vocabulary + builder (MTP only)", "T-1720 T-1722", "POSITIVE against an MTP control", ["--mtp-draft-vocab", "terminal/data/draft_vocab_en_code.bin", "terminal/tools/vocab_corpus.py", "bench/specs/441b-v0223-g7-mtp-draft-vocab-rescreen.json"], "port/v0223-leads-coder 4dbef104d"),
    ("expert deferral (default BELOW 0.1; TOP / FOLD opt-in)", "T-1865 T-1874 T-1879 T-1880 T-1881 T-1883", "POSITIVE +7..+14 %, gates PASS; TOP=2+FOLD=1 gate inconclusive (opt-in)", ["STRATA_VERIFY_DEFER_CPU", "STRATA_VERIFY_DEFER_CPU_BELOW", "STRATA_VERIFY_DEFER_CPU_TOP", "STRATA_VERIFY_DEFER_CPU_FOLD", "STRATA_VERIFY_DEFER_CHECK", "engine/src/core/defer_rank_test.cpp", "bench/specs/700-v0223-defer-cpu-screen.json", "bench/specs/702-v0223-defer-top-fold.json"], "port/v0223-defer 824a91071"),
    ("ECAP lowered gate", "T-1887 T-1889 T-1896", "POSITIVE cold edit +99 %, warm +34..+44 %, gates PASS", ["STRATA_VERIFY_ECAP", "STRATA_VERIFY_ECAP_MIN_ROWS", "engine/src/core/verify_ecap_test.cpp", "bench/specs/535b-v0223-cpukern-ecap-lower-gate.json"], "v0.2.23 base (knobs) + port/v0223-cpukern spec 535b"),
    ("adaptive overlap", "T-1864 T-1875", "small: +3.1 % cold edit", ["STRATA_ADAPT_OVERLAP", "bench/specs/538-v0223-cpukern-adapt-overlap.json"], "v0.2.23 base"),
    ("MTP drafter install probe", "T-1878 T-1895", "per-machine choice, MTP off by default", ["tools/pancake/drafter_probe.py", "tools/pancake/test_drafter_probe.py"], "port/v0223-drafter-probe a32f134d5"),
    ("product audit fixes + STRATA_SERVER_CPUS", "T-1852", "defect fixes, host tests PASS", ["terminal/serve/log_guard.py", "terminal/serve/aux_placement.py", "STRATA_SERVER_CPUS"], "port/v0223-product-audit 55577de44"),
    ("diagnostics REQ_TIMELINE / IDLE_ADAPT_DRAIN", "T-1830 T-1832 T-1884", "diagnostics, host tests PASS", ["STRATA_REQ_TIMELINE", "STRATA_IDLE_ADAPT_DRAIN", "engine/tests/program/req_timeline_test.cpp", "engine/tests/program/idle_drain_test.cpp"], "port/v0223-pipeline 58234446a"),
    ("CACHE_STATS", "T-1734", "works, log only, no cost", ["STRATA_CACHE_STATS", "engine/tests/program/cache_stats_test.cpp"], "port/v0223-leads-coder d32c03cbb"),
    ("replay / proof / triage machinery", "T-1712 T-1729", "verdict machinery", ["tools/pancake/replay_turns.py", "tools/pancake/proof_check.py", "tools/pancake/lead_triage2.py"], "port/v0223-leads-coder 1b1a25923"),
    ("hipc_check / kernel_resources", "T-1738", "gfx1100 compile-only tools", ["tools/pancake/hipc_check.py", "tools/pancake/kernel_resources.py"], "port/v0223-leads"),
    ("abtest shared start + spec trace tool", "T-1860 T-1759", "harness tools", ["tools/pancake/test_abtest_shared.py", "tools/pancake/spec_trace_report.py"], "port/v0223-harness 69d3cba1c, port/v0223-speed a864cd99e"),
    ("util_sample + comm kit tools", "T-1820 T-1850", "pure tools", ["tools/pancake/util_sample.py", "tools/pancake/comm_kit/hop_pipe.py"], "port/v0223-parallel 34d566b74, port/v0223-product-audit 3e99e87a0"),
]


def git(*args: str, check: bool = False) -> str:
    p = subprocess.run(["git", *args], cwd=ROOT, capture_output=True)
    return p.stdout.decode("utf-8", "replace").replace("\r", "")


def names_in(ref: str) -> set:
    out = git("grep", "-h", "-o", "-E", "STRATA_[A-Z0-9_]+", ref, "--", *CODE)
    return set(out.split())


def has(ref: str, name: str, names: set) -> bool:
    if name.startswith("STRATA_"):
        return name in names
    if "/" in name and "." in name.rsplit("/", 1)[-1]:
        return bool(git("ls-tree", "--name-only", ref, "--", name).strip())
    return bool(git("grep", "-l", "-F", "-e", name, ref, "--", *CODE).strip())


def ledger_rows(ref: str) -> list:
    txt = git("show", f"{ref}:TEST_LEDGER.md")
    rows = []
    for l in txt.split("\n"):
        m = re.match(r"\| (T-\d+) \|", l)
        if m:
            c = [x.strip() for x in l.split("|")[1:-1]]
            rows.append((m.group(1), (c[2] if len(c) > 2 else "") + " " + (c[3] if len(c) > 3 else ""), c[-2] if len(c) >= 9 else c[-1]))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--positives", default="positives")
    ap.add_argument("--dev", default="origin/dev")
    ap.add_argument("--base", default="origin/port/v0223")
    ap.add_argument("--out", default="bench/results/2026-12-02-positives-check")
    ap.add_argument("--branches", nargs="*", default=None)
    ap.add_argument("--md", action="store_true", help="print the committed doc table (markdown) of part 1 and the counts of part 2, then exit with the same code")
    a = ap.parse_args(argv)
    pos_names, dev_names = names_in(a.positives), names_in(a.dev)
    out = ROOT / a.out
    out.mkdir(parents=True, exist_ok=True)
    missing = 0
    with open(out / "positives.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["finding", "ledger_ids", "verdict", "name", "in_positives", "in_dev", "source"])
        for finding, ids, verdict, names, src in POSITIVES:
            for n in names:
                ip, idv = has(a.positives, n, pos_names), has(a.dev, n, dev_names)
                if not ip:
                    missing += 1
                w.writerow([finding, ids, verdict, n, "yes" if ip else "MISSING", "yes" if idv else "no", src])
    branches = a.branches
    if branches is None:
        refs = git("for-each-ref", "--format=%(refname:short)", "refs/remotes/origin").split()
        branches = sorted(r for r in refs if r.startswith("origin/port/v0223") and r not in ("origin/port/v0223",))
    led = ledger_rows(a.positives)
    review = {}
    rv = git("show", f"{a.positives}:bench/results/2026-12-01-dev-completeness/review.tsv")
    for row in csv.DictReader(rv.split("\n"), delimiter="\t"):
        review[row["name"]] = (row["kind"], row["test_state"])
    stats = {"names": 0, "in_positives": 0, "in_dev": 0, "explained_ledger": 0, "explained_review": 0, "UNEXPLAINED": 0}
    unexplained = []
    with open(out / "branches.tsv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["branch", "head", "name", "status", "evidence"])
        for b in branches:
            head = git("rev-parse", "--short", b).strip()
            d = git("diff", "-U0", f"{a.base}...{b}", "--", *CODE)
            added = "\n".join(l for l in d.split("\n") if l.startswith("+") and not l.startswith("+++"))
            for n in sorted(set(re.findall(r"STRATA_[A-Z0-9_]+", added))):
                stats["names"] += 1
                if n in pos_names:
                    st, ev = "in-positives", ""
                    stats["in_positives"] += 1
                elif n in dev_names:
                    st, ev = "in-dev (pending a box verdict)", ""
                    stats["in_dev"] += 1
                else:
                    rows = [(i, v) for i, t, v in led if re.search(rf"\b{n}\b", t)]
                    if rows:
                        st, ev = "explained: ledger", rows[-1][0] + ": " + rows[-1][1][:120]
                        stats["explained_ledger"] += 1
                    elif any(o != n and o.startswith(n) for o in pos_names | dev_names | set(review)) and n not in review:
                        st, ev = "explained: fragment", "a prefix of another name (a macro or format fragment, not a switch)"
                        stats["explained_fragment"] = stats.get("explained_fragment", 0) + 1
                    elif n in review:
                        st, ev = "explained: review table", review[n][0] + "; " + review[n][1]
                        stats["explained_review"] += 1
                    else:
                        st, ev = "UNEXPLAINED", ""
                        stats["UNEXPLAINED"] += 1
                        unexplained.append((b, n))
                w.writerow([b, head, n, st, ev.replace("\t", " ").replace("\n", " ")])
    summary = dict(stats, positive_names_missing_from_positives=missing, unexplained_list=[f"{b}:{n}" for b, n in unexplained][:50],
                   positives_head=git("rev-parse", "--short", a.positives).strip(), dev_head=git("rev-parse", "--short", a.dev).strip())
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    if a.md:
        rows = list(csv.DictReader(open(out / "positives.tsv", encoding="utf-8"), delimiter="\t"))
        seen = {}
        for r in rows:
            seen.setdefault(r["finding"], []).append(r)
        print("| positive finding | ledger ids | verdict | names checked | in positives | source |")
        print("|---|---|---|---|---|---|")
        for finding, rs in seen.items():
            ok = all(r["in_positives"] == "yes" for r in rs)
            print(f"| {finding} | {rs[0]['ledger_ids']} | {rs[0]['verdict']} | {len(rs)} | {'YES (all)' if ok else 'MISSING: ' + ', '.join(r['name'] for r in rs if r['in_positives'] != 'yes')} | {rs[0]['source']} |")
        print()
        print(f"Branch heads: {stats['names']} STRATA_* names added by {len(branches)} branch heads: {stats['in_positives']} in `positives`, {stats['in_dev']} in `dev` (pending a box verdict), "
              f"{stats['explained_ledger']} explained by a ledger verdict, {stats['explained_review']} explained by the review table, {stats.get('explained_fragment', 0)} macro fragments, "
              f"{stats['UNEXPLAINED']} UNEXPLAINED (positives {summary['positives_head']}, dev {summary['dev_head']}; rerun `python tools/pancake/positives_check.py --md`).")
    print(json.dumps({k: v for k, v in summary.items() if k != "unexplained_list"}))
    for b, n in unexplained[:20]:
        print("UNEXPLAINED", b, n)
    return 1 if (missing or unexplained) else 0


if __name__ == "__main__":
    sys.exit(main())
