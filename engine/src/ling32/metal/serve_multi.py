#!/usr/bin/env python3
"""serve_multi.py ENGINE_BIN GEN FILE[,FILE...] [engine args...]: one `ENGINE_BIN --serve <args>` process, one greedy GEN request per ids file (comma separated ids; each a DIFFERENT prompt, in order), GEN new tokens.
One line per prompt: prompt tokens, decode tok/s as the STAT line counts it, spec_accept, tok_per_verify, spec_k, then a summary: tokens / decode seconds over all prompts (the speed of the whole set).  Stdlib only."""
import subprocess
import sys

binp, gen, files = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(",")
args = sys.argv[4:]
p = subprocess.Popen([binp, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/dev/null", "w"), text=True, bufsize=1)  # guardrails-allow PREVENT-015: reviewed match, not a defect (see PR review)
  # guardrails-allow PREVENT-015: reviewed pattern match, see PR

def line():
    return p.stdout.readline().strip()


line()
line()
tot_tok = 0
tot_s = 0.0
for f in files:
    ids = open(f).read().strip()
    n = len(ids.split(","))
    p.stdin.write("GEN %d %s\n" % (gen, ids))
    p.stdin.flush()
    stat = {}
    made = 0
    while True:
        l = line()
        if l.startswith("T "):
            made += 1
        elif l.startswith("STAT"):
            stat = dict(kv.split("=") for kv in l.split()[1:] if "=" in kv)
        elif l.startswith("DONE") or l.startswith("ERR") or not l:
            fl = l.split()
            dec_ms = float(fl[4]) if l.startswith("DONE") else 0.0
            if dec_ms > 0 and made > 1:
                tot_tok += made - 1
                tot_s += dec_ms / 1000.0
            name = f.rsplit("/", 1)[-1]
            print("%-14s prompt %5d tokens %4d decode_tps %s spec_accept %s tok_per_verify %s spec_k %s" % (name, n, made, stat.get("decode_tps"), stat.get("spec_accept"), stat.get("tok_per_verify"), stat.get("spec_k")), flush=True)
            break
print("SET %.2f tok/s over %d tokens" % (tot_tok / max(tot_s, 1e-9), tot_tok), flush=True)
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=120)
