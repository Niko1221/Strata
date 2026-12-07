#!/usr/bin/env python3
"""Text-only speed with and without --vision (the M-RoPE table set, the reader's VRAM reserved), interleaved pairs, and bit-identical greedy tokens.

  python3 q4_vision_speed.py --jobs jobs.jsonl --vision Vision.strata --pairs 5 -- /path/strata-q4-lite --serve --model X.strata --ple-gguf P.gguf --max-ctx 8192

Each arm starts a fresh engine and runs the same greedy requests (a short and a long probe prompt of the golden set, 128 tokens): decode tok/s and prefill tok/s from the STAT lines.
Prints per-arm medians, the ratio and the pairs in which the vision arm was faster, and GATE-Q4-VISION-SPEED lines: tokens identical in every pair; decode median not below 98 % of the plain arm.
"""
import argparse, json, os, statistics, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_vision_client import Eng  # noqa: E402


def probes(path):
    out = {}
    for line in open(path, encoding="utf-8"):
        if line.strip():
            j = json.loads(line)
            out[j["id"]] = j["full_ids"][: int(j["cont_offset"])]
    return out


def run_arm(argv, ids_short, ids_long, n, log):
    eng = Eng(argv, log)
    eng.start()
    res = {}
    for name, ids in (("short", ids_short), ("long", ids_long)):
        eng.gen(ids, 8)                                   # warm
        toks, info = eng.gen(ids, n)
        res[name] = (toks, float(info["stat"]["decode_tps"]), float(info["stat"]["prefill_tps"]))
    eng.send("QUIT")
    eng.p.wait(timeout=120)
    return res


def main():
    argv = sys.argv[1:]
    i = argv.index("--")
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--vision", required=True)
    ap.add_argument("--pairs", type=int, default=5)
    ap.add_argument("--n", type=int, default=128)
    a = ap.parse_args(argv[:i])
    base = argv[i + 1:]
    pr = probes(a.jobs)
    ids = sorted(pr.values(), key=len)
    short, long_ = ids[0], ids[-1]
    print("probe prompts: %d and %d tokens" % (len(short), len(long_)))
    rows = {"plain": {"short": [], "long": []}, "vision": {"short": [], "long": []}}
    same_all = True
    for p in range(a.pairs):
        arms = [("plain", base), ("vision", base + ["--vision", a.vision])]
        if p % 2:
            arms.reverse()                                 # alternate the order: interleaved
        got = {}
        for name, args in arms:
            got[name] = run_arm(args, short, long_, a.n, "speed_%s.log" % name)
        for k in ("short", "long"):
            same = got["plain"][k][0] == got["vision"][k][0]
            same_all = same_all and same
            for name in ("plain", "vision"):
                rows[name][k].append((got[name][k][1], got[name][k][2]))
            print("pair %d %s: decode plain %.1f vision %.1f | prefill plain %.0f vision %.0f | tokens %s" % (
                p + 1, k, got["plain"][k][1], got["vision"][k][1], got["plain"][k][2], got["vision"][k][2], "identical" if same else "DIFFER"))
    ok = same_all
    for k in ("short", "long"):
        dp = statistics.median(x[0] for x in rows["plain"][k]); dv = statistics.median(x[0] for x in rows["vision"][k])
        pp = statistics.median(x[1] for x in rows["plain"][k]); pv = statistics.median(x[1] for x in rows["vision"][k])
        faster = sum(1 for x, y in zip(rows["plain"][k], rows["vision"][k]) if y[0] > x[0])
        print("MEDIAN %s: decode plain %.2f vision %.2f (ratio %.3f, vision faster in %d of %d pairs) | prefill plain %.0f vision %.0f (ratio %.3f)" % (
            k, dp, dv, dv / dp, faster, a.pairs, pp, pv, pv / pp))
        ok = ok and dv >= 0.98 * dp
    print("GATE-Q4-VISION-SPEED tokens identical in every pair: %s" % ("PASS" if same_all else "FAIL"))
    print("GATE-Q4-VISION-SPEED %s" % ("PASS" if ok else "FAIL"))
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
