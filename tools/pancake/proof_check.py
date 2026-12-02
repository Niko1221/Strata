#!/usr/bin/env python3
"""proof_check.py - did an arm's switch run?  Counts, in engine log files, the lines that match the arm's "proof" regexes of a spec.

    python tools/pancake/proof_check.py SPEC.json ARM LOG [LOG ...]

SPEC.json carries "proof": {"<arm>": ["<regex>", ...]} (or "replay": {"proof": {...}}, the replay specs).  Prints one line per regex with its count of
matching log lines and exits 1 when any count is 0 (that arm was INERT: its numbers say nothing about the switch), 2 on a usage or read error.
Read-only; the logs are the engine logs the run wrote (abtest.py keeps one per start, replay_turns.py one per arm run).
"""
import json
import re
import sys


def proof_patterns(spec, arm):
    pf = spec.get("proof") or (spec.get("replay") or {}).get("proof") or {}
    return list(pf.get(arm) or [])


def count_lines(text, patterns):
    return {p: sum(1 for line in text.splitlines() if re.search(p, line)) for p in patterns}


def main(argv):
    if len(argv) < 4:
        print(__doc__.strip().split("\n")[0] + "\nusage: proof_check.py SPEC.json ARM LOG [LOG ...]", file=sys.stderr)
        return 2
    try:
        spec = json.load(open(argv[1], encoding="utf-8"))
        text = "".join(open(p, errors="replace").read() for p in argv[3:])
    except (OSError, ValueError) as ex:
        print(f"proof_check: {ex}", file=sys.stderr)
        return 2
    pats = proof_patterns(spec, argv[2])
    if not pats:
        print(f"proof_check: the spec has no proof patterns for arm {argv[2]!r}", file=sys.stderr)
        return 2
    counts = count_lines(text, pats)
    for p, n in counts.items():
        print(f"{n:6d} line(s)  /{p}/" + ("" if n else "   <-- 0: INERT"))
    return 0 if all(counts.values()) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
