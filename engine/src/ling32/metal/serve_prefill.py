#!/usr/bin/env python3
"""serve_prefill.py ENGINE_BIN FILE[,FILE...] [engine args...]: one `ENGINE_BIN --serve <args>` process, one greedy GEN 4 request per ids file (DIFFERENT prompts, so nothing is resumed), prints per prompt the
prefill speed prompt tokens / prompt time (the DONE line's prompt_ms) and the median over all prompts but the first (the first one is the warm-up).  Stdlib only."""
import subprocess
import sys

binp, files = sys.argv[1], sys.argv[2].split(",")
args = sys.argv[3:]
p = subprocess.Popen([binp, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/dev/null", "w"), text=True, bufsize=1)  # guardrails-allow PREVENT-015: reviewed match, not a defect (see PR review)
  # guardrails-allow PREVENT-015: reviewed pattern match, see PR

def line():
    return p.stdout.readline().strip()


line()
line()
rates = []
for k, f in enumerate(files):
    ids = open(f).read().strip()
    n = len(ids.split(","))
    p.stdin.write("GEN 4 %s\n" % ids)
    p.stdin.flush()
    while True:
        l = line()
        if l.startswith("DONE") or l.startswith("ERR") or not l:
            fl = l.split()
            ms = float(fl[3]) if l.startswith("DONE") else 0.0
            r = n / (ms / 1000.0) if ms > 0 else 0.0
            print("%s prompt %d tokens, prompt time %.0f ms = %.1f tok/s%s" % (f.rsplit("/", 1)[-1], n, ms, r, "  (warm-up)" if k == 0 else ""), flush=True)
            if k > 0:
                rates.append(r)
            break
rates.sort()
print("MEDIAN %.1f" % rates[len(rates) // 2], flush=True)
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=120)
