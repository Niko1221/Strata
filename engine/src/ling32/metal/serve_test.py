#!/usr/bin/env python3
"""serve_test.py ENGINE_BIN IDS_FILE [engine args...]: starts `ENGINE_BIN --serve <args>`, sends GEN requests (greedy, sampled, a repeated prompt) and prints the protocol lines and the speed of each.
IDS_FILE: the prompt ids, comma separated."""
import subprocess
import sys
import time

binp, idsf = sys.argv[1], sys.argv[2]
args = sys.argv[3:]
ids = open(idsf).read().strip()
p = subprocess.Popen([binp, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/dev/null", "w"), text=True, bufsize=1)


def line():
    return p.stdout.readline().strip()


info = line()
print(info[:200])
ready = line()
print(ready)


def req(text, label):
    t0 = time.time()
    p.stdin.write(text + "\n")
    p.stdin.flush()
    toks = []
    while True:
        l = line()
        if l.startswith("T "):
            toks.append(int(l.split()[1]))
        elif l.startswith("DONE") or l.startswith("ERR") or not l:
            print(f"[{label}] {len(toks)} tokens in {time.time() - t0:.2f} s: {l}")
            return toks
        elif l.startswith("STAT"):
            print(f"[{label}] {l}")
        elif l.startswith("RESUME"):
            print(f"[{label}] {l}")


a = req(f"GEN 64 {ids}", "greedy 1")
b = req(f"GEN 64 {ids}", "greedy 2 (same prompt)")
print("greedy runs identical:", a == b)
c = req(f"GEN 64 temperature=0.6 top_p=0.95 top_k=20 seed=7 {ids}", "sampled seed 7")
d = req(f"GEN 64 temperature=0.6 top_p=0.95 top_k=20 seed=7 {ids}", "sampled seed 7 again")
print("same seed identical:", c == d, "  sampled differs from greedy:", c != a)
print("greedy ids:", a[:24])
print("sampled ids:", c[:24])
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=60)
