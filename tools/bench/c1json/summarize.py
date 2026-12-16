#!/usr/bin/env python3
"""summarize.py RESULT.json [RESULT.json ...]  -> one table per prompt: decode tok/s (median of the reps after the first), tokens per verify,
forced tokens per verify, mean window width, verify ms per round, identical-to-plain.  Several result files give one column group each."""
import json
import statistics
import sys


def load(path):
    d = json.load(open(path))
    by = {}
    for r in d["runs"]:
        if "error" in r:
            continue
        by.setdefault(r["id"], []).append(r)
    return d["label"], by


def cell(runs):
    use = [r for r in runs if r["rep"] > 0] or runs
    tps = statistics.median(r["decode_tps"] for r in use)
    last = use[-1]
    s = "%7.1f" % tps
    if "tok_per_verify" in last:
        sp = last["spec"]
        rounds = float(sp.get("rounds", 0)) or 1.0
        s += " | %5.2f %5.2f %5.1f %5.2f" % (last["tok_per_verify"], last["forced_per_verify"], last["width_mean"], float(sp.get("verify_ms", 0)) / rounds)
    else:
        s += " |" + " " * 27
    if "spec" in last and "depth" in last["spec"]:   # MTP chain: acceptance per depth over the MTP rounds
        try:
            s += " | d=" + ",".join("%.2f" % (int(a) / max(1, int(t))) for a, t in (x.split("/") for x in last["spec"]["depth"].split(",")))
        except ValueError:
            pass
    if "identical" in last:
        s += " | %s" % ("same" if last["identical"] else "DIFF@%d" % last["common_prefix"])
    return s


def main():
    cols = [load(p) for p in sys.argv[1:]]
    ids = []
    for _, by in cols:
        for k in by:
            if k not in ids:
                ids.append(k)
    print("%-12s" % "prompt" + "".join(" || %-45s" % c[0] for c in cols))
    print("%-12s" % "" + "".join(" || %-45s" % "tok/s | tok/vf forced/vf width ms/vf | id" for _ in cols))
    for i in ids:
        print("%-12s" % i + "".join(" || %-45s" % (cell(by[i]) if i in by else "-") for _, by in cols))


if __name__ == "__main__":
    main()
