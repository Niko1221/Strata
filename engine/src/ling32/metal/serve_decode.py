#!/usr/bin/env python3
"""serve_decode.py ENGINE_BIN IDS_FILE RUNS GEN [engine args...]: starts `ENGINE_BIN --serve <args>` (the path the launcher uses), sends RUNS greedy GEN requests with the SAME prompt (IDS_FILE, comma
separated ids): the first reads the whole prompt, the next ones resume from the cached prefix, so their time is the decode at that context.  One line per run: prompt tokens, prompt ms, tokens,
decode ms, decode tok/s as the STAT line counts it ((made - 1) / decode time), spec_accept, tok_per_verify, spec_k.  Stdlib only."""
import subprocess
import sys
import time

binp, idsf, runs, gen = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
args = sys.argv[5:]
ids = open(idsf).read().strip()
cur = [int(t) for t in ids.split(',')]
extend = True   # runs 2.. send prompt + the tokens generated so far (how a chat continues): the engine resumes from the cached prefix, so only the decode is timed again
p = subprocess.Popen([binp, "--serve"] + args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("/dev/null", "w"), text=True, bufsize=1)  # guardrails-allow PREVENT-015: reviewed match, not a defect (see PR review)
  # guardrails-allow PREVENT-015: reviewed pattern match, see PR

def line():
    return p.stdout.readline().strip()


info = line()
ready = line()
print(ready, flush=True)
prev = None
for r in range(runs):
    t0 = time.time()
    p.stdin.write("GEN %d %s\n" % (gen, ",".join(str(t) for t in cur)))
    p.stdin.flush()
    toks = []
    stat = {}
    resume = None
    while True:
        l = line()
        if l.startswith("T "):
            toks.append(int(l.split()[1]))
        elif l.startswith("STAT"):
            stat = dict(kv.split("=") for kv in l.split()[1:] if "=" in kv)
        elif l.startswith("RESUME"):
            resume = l.split()[1]
        elif l.startswith("DONE") or l.startswith("ERR") or not l:
            f = l.split()
            done = f[1:5] if l.startswith("DONE") else []
            print(f"run {r + 1}: {l[:60]} | tokens {len(toks)} resume {resume} wall {time.time() - t0:.1f} s | decode_tps {stat.get('decode_tps')} "
                  f"spec_accept {stat.get('spec_accept')} tok_per_verify {stat.get('tok_per_verify')} spec_k {stat.get('spec_k')} prefill_tps {stat.get('prefill_tps')}"
                  f" prompt_len {len(cur)}", flush=True)
            prev = toks
            if extend:
                cur = cur + toks
            break
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(timeout=120)
