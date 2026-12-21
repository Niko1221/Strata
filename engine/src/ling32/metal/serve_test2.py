#!/usr/bin/env python3
"""serve_test2.py ENGINE_BIN IDS_FILE [engine args...]: prefix reuse after a speculative request.
A = GEN n1 P; B = GEN n2 (P + A + extra): must print RESUME (the tokens of P + A minus the last shown one are not read again) and give the same tokens as B after an unrelated request reset the engine."""
import subprocess
import sys
import time

binp, idsf = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
ids = [int(t) for t in open(idsf).read().strip().split(",")]
p = subprocess.Popen([binp, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/dev/null", "w"), text=True, bufsize=1)  # guardrails-allow PREVENT-015: reviewed match, not a defect (see PR review)
  # guardrails-allow PREVENT-015: reviewed pattern match, see PR

def line():
    return p.stdout.readline().strip()


line()
print(line())


def req(prompt, n, label, extra=""):
    t0 = time.time()
    p.stdin.write(f"GEN {n} {extra}{','.join(map(str, prompt))}\n")
    p.stdin.flush()
    toks, resume = [], None
    while True:
        l = line()
        if l.startswith("T "):
            toks.append(int(l.split()[1]))
        elif l.startswith("RESUME"):
            resume = int(l.split()[1])
        elif l.startswith("DONE") or l.startswith("ERR") or not l:
            print(f"[{label}] prompt {len(prompt)} tokens, resume {resume}, {len(toks)} tokens in {time.time() - t0:.2f} s: {l}")
            return toks, resume


ok = True
for n1 in (24, 25, 26, 27):   # different stop points inside the speculative blocks
    a, _ = req(ids, n1, f"A n={n1}")
    p2 = ids + a
    b1, r1 = req(p2, 24, "B resumed")
    req(list(reversed(ids)), 4, "C unrelated (resets)")
    b2, r2 = req(p2, 24, "B fresh")
    same = b1 == b2
    expect = len(ids) + len(a) - 1
    print(f"n1={n1}: resumed == fresh: {same}; RESUME {r1} (expected {expect}), fresh RESUME {r2}")
    ok = ok and same and r1 == expect and r2 is None
print("ALL OK" if ok else "FAILED")
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=60)
