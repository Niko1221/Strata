"""Two-agent throughput from requests.csv (one row per finished request of two coding agents run at the same time
on the two replicas, taken from the server log's `done: N tokens in X s (R tok/s)` lines; R is the engine's own decode
rate). Each request's output is spread evenly over [end - N/R, end]; both replicas are summed. Window aggregate =
output tokens inside the window / window length, sliding in 0.1 s steps. Standard library only.

    python peak.py requests.csv 1506.7    (the second value: the pair's wall time in s; default = last request end)
"""
import csv, sys

rows = [(float(r.get("end_s_from_pair_start") or r["end_s_from_window_start"]), int(r["output_tokens"]), float(r["decode_tok_s"]))
        for r in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "requests.csv"))]
reqs = [(e - n / r, e, n, r) for e, n, r in rows if r > 0]
length = float(sys.argv[2]) if len(sys.argv) > 2 else max(e for _, e, _, _ in reqs)

def tokens_in(w0, w1):
    return sum(n * (min(e, w1) - max(s, w0)) / (e - s) for s, e, n, _ in reqs if min(e, w1) > max(s, w0))

def peak(w):
    best, t = 0.0, 0.0
    while t + w <= length:
        best = max(best, tokens_in(t, t + w) / w)
        t += 0.1
    return best

total = sum(n for _, _, n, _ in reqs)
print(f"requests {len(reqs)}, output tokens {total:,}, length {length:.0f} s")
print(f"peak 60 s: {peak(60):.1f} tok/s, peak 30 s: {peak(30):.1f} tok/s, peak 10 s: {peak(10):.1f} tok/s")
big = max((q for q in reqs if q[2] >= 1000), key=lambda q: q[3])
print(f"best single request (>= 1000 tokens): {big[3]:.1f} tok/s ({big[2]:,} tokens)")
print(f"sustained: {total / length:.1f} tok/s (all output / whole run, incl. prompt reads and tool time)")
both = tok = 0.0
t = 0.0
while t < length:   # 0.1 s steps in which both replicas are generating
    act = [r for s, e, _, r in reqs if s <= t < e]
    if len(act) >= 2:
        both += 0.1; tok += sum(act) * 0.1
    t += 0.1
print(f"while both cards generate: {tok / both:.1f} tok/s over {both / 60:.1f} min ({100 * both / length:.0f} % of the run)")
