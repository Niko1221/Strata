#!/usr/bin/env python3
"""spec_trace_report.py - which drafter accepts more, per draft position, and could a prefix of one and a tail of the other win?  (LEADS.md Part Z2 S6 rank 5, spec 524)

Reads the engine's STRATA_SPEC_TRACE files (generate.cpp, serve decode loop; bench only, off by default): a `# request prompt N df2 D spec S` line per request and one
`R p T a sfx ms k match | probs | drafts | lookup | committed` line per decode round: p position, T window rows, a drafts accepted, sfx 1 = a lookup-drafted round (not the
drafter's), ms the round's time.  Statistics are per file over the rounds the DRAFTER drafted (sfx 0):

    spec_trace_report.py stats  A.trace [B.trace ...]          per file: rounds, tokens per round (a + 1), ms per round, tokens per ms, and P(a >= k | the window had k drafts) for k = 1..7
    spec_trace_report.py hybrid MTP.trace DF2.trace            the headroom of "the first P drafts from the first file, the rest from the second" in TOKENS PER ROUND:
                                                               P_h(a >= k) = P_A(a >= k) for k <= P, P_A(a >= P) * P_B(a >= k) / P_B(a >= P) beyond it (the second drafter's tail is
                                                               taken as conditional on its own prefix being right); the best P per file pair against the better single drafter.  It is an
                                                               UPPER-BOUND style estimate of acceptance only: a joint window costs at least the dearer drafter's time and the second drafter
                                                               would be fed a prefix it was not trained on; a headroom under 0.1 token a round (3 % of a 3.5-token round) closes the idea.
    spec_trace_report.py selftest

`a` includes only accepted DRAFTS (a round commits a + 1 tokens).  Windows shorter than k drafts do not enter P(a >= k).
"""
import sys


def parse(path):
    """-> list of rounds {df2, T, a, sfx, ms}"""
    rounds, df2 = [], None
    for line in open(path, errors="replace"):
        if line.startswith("# request"):
            f = line.split()
            df2 = int(f[f.index("df2") + 1]) if "df2" in f else None
        elif line.startswith("R "):
            head = line.split("|", 1)[0].split()
            if len(head) < 6:
                continue
            try:
                rounds.append({"df2": df2, "T": int(head[2]), "a": int(head[3]), "sfx": int(head[4]), "ms": float(head[5])})
            except ValueError:
                continue
    return rounds


def stats(rounds, kmax=7):
    rs = [r for r in rounds if not r["sfx"] and r["T"] >= 2]
    n = len(rs)
    out = {"rounds": n, "lookup_rounds": sum(1 for r in rounds if r["sfx"]), "tokens_per_round": 0.0, "ms_per_round": 0.0, "tokens_per_ms": 0.0, "p": [None] * (kmax + 1)}
    if n == 0:
        return out
    tok = sum(r["a"] + 1 for r in rs)
    ms = sum(r["ms"] for r in rs)
    out.update(tokens_per_round=tok / n, ms_per_round=ms / n, tokens_per_ms=tok / ms if ms > 0 else 0.0, mean_T=sum(r["T"] for r in rs) / n)
    for k in range(1, kmax + 1):
        have = [r for r in rs if r["T"] - 1 >= k]
        out["p"][k] = sum(1 for r in have if r["a"] >= k) / len(have) if have else None
    return out


def hybrid(sa, sb, kmax=7):
    """-> (best P, hybrid tokens per round, better single drafter's tokens per round, headroom).  P_k of each file from `stats`; a missing P stops the chain there."""
    def chain(p, upto):
        t = 1.0
        for k in range(1, upto + 1):
            if p[k] is None:
                break
            t += p[k]
        return t
    best = (0, chain(sb["p"], kmax))
    base = max(chain(sa["p"], kmax), chain(sb["p"], kmax))
    for P in range(1, kmax):
        if sa["p"][P] is None or sb["p"][P] is None or sb["p"][P] <= 0:
            break
        t, cum = 1.0, 1.0
        for k in range(1, kmax + 1):
            if k <= P:
                pk = sa["p"][k]
                if pk is None:
                    break
                cum = pk
            else:
                pk = sb["p"][k]
                if pk is None:
                    break
                cum = sa["p"][P] * pk / sb["p"][P]
            t += cum
        if t > best[1]:
            best = (P, t)
    return best[0], best[1], base, best[1] - base


def fmt(st):
    p = " ".join("-" if x is None else "%.2f" % x for x in st["p"][1:])
    return "rounds %5d (lookup %4d)  tokens/round %.2f  ms/round %.2f  tokens/ms %.4f  P(a>=k), k=1..7: %s" % (st["rounds"], st["lookup_rounds"], st["tokens_per_round"], st["ms_per_round"],
                                                                                                          st["tokens_per_ms"], p)


def selftest():
    import os
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        a, b = os.path.join(td, "a.trace"), os.path.join(td, "b.trace")
        # file A: a drafter that is strong at the first draft, weak after; file B: weaker first draft, strong tail.  T = 4 (3 drafts): a rounds with accepted 0..3
        def write(path, counts, df2):
            with open(path, "w") as f:
                f.write("# request prompt 1000 df2 %d spec 4\n" % df2)
                for acc, n in enumerate(counts):
                    for _ in range(n):
                        f.write("R 1000 4 %d 0 10.0 0 0 | 0.5 0.5 0.5 0.5 0.5 0.5 0.5 | 1 2 3 0 0 0 0 | | 7 8\n" % acc)
                f.write("R 1000 4 3 1 10.0 3 3 | 0 0 0 0 0 0 0 | 0 0 0 0 0 0 0 | 1 2 3 | 7\n")   # a lookup round: not the drafter's
        write(a, [10, 70, 15, 5], 0)    # P(a>=1) .90, P(a>=2) .20/.9..: counts: a>=1 90, a>=2 20, a>=3 5
        write(b, [20, 10, 20, 50], 1)   # a>=1 80, a>=2 70, a>=3 50
        sa, sb = stats(parse(a)), stats(parse(b))
        assert sa["rounds"] == 100 and sa["lookup_rounds"] == 1 and sb["rounds"] == 100
        assert abs(sa["p"][1] - 0.90) < 1e-9 and abs(sa["p"][2] - 0.20) < 1e-9 and abs(sa["p"][3] - 0.05) < 1e-9
        assert abs(sb["p"][1] - 0.80) < 1e-9 and abs(sb["p"][3] - 0.50) < 1e-9
        assert sa["p"][4] is None                                       # no window had 4 drafts
        assert abs(sa["tokens_per_round"] - (1 + 0.90 + 0.20 + 0.05)) < 1e-9
        P, t, base, head = hybrid(sa, sb)
        # P = 1: 1 + .90 + .90 * (.70/.80) + .90 * (.50/.80) = 1 + .90 + .7875 + .5625 = 3.25, against B alone 1 + .8 + .7 + .5 = 3.0
        assert P == 1 and abs(t - 3.25) < 1e-9 and abs(base - 3.0) < 1e-9 and abs(head - 0.25) < 1e-9
        P2, t2, base2, head2 = hybrid(sb, sb)                           # a drafter against itself: no headroom
        assert abs(head2) < 1e-9
    print("spec_trace_report selftest: ok")
    return 0


def main(argv):
    if len(argv) >= 2 and argv[1] == "selftest":
        return selftest()
    if len(argv) >= 3 and argv[1] == "stats":
        for p in argv[2:]:
            print("%s: %s" % (p, fmt(stats(parse(p)))))
        return 0
    if len(argv) == 4 and argv[1] == "hybrid":
        sa, sb = stats(parse(argv[2])), stats(parse(argv[3]))
        print("A %s: %s" % (argv[2], fmt(sa)))
        print("B %s: %s" % (argv[3], fmt(sb)))
        P, t, base, head = hybrid(sa, sb)
        print("hybrid (first %d drafts from A, the rest from B): %.2f tokens/round against the better single drafter %.2f: headroom %+.2f token/round (%+.1f %%)" % (
            P, t, base, head, 100.0 * head / base if base else 0.0))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
