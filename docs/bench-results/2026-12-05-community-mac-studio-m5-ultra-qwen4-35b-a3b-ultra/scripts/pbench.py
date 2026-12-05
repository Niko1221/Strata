#!/usr/bin/env python3
"""Fresh-text prefill benchmark on a private engine instance (serve protocol), with the live server's cache flags.
   pbench.py LABEL --slices 0,1,2 [--engine PATH] [--env K=V]... [--arg FLAG=VALUE]... [--join N]
Each request is N distinct 16K-token slices never sent before to this engine (cold n-gram rows), 1 token generated."""
import argparse, os, re, subprocess, sys, time
SP = os.path.dirname(os.path.abspath(__file__))
D = os.path.expanduser("~/Strata-data")
ap = argparse.ArgumentParser()
ap.add_argument("label"); ap.add_argument("--engine", default="build-metal/strata")
ap.add_argument("--env", action="append", default=[]); ap.add_argument("--arg", action="append", default=[])
ap.add_argument("--slices", default="0,1,2"); ap.add_argument("--join", type=int, default=2); ap.add_argument("--ctx", default="40960")
ap.add_argument("--pack", choices=["compact", "ultra"], default="compact")
ap.add_argument("--take", type=int, default=16384); ap.add_argument("--repeat-all", action="store_true"); ap.add_argument("--repeat-first", action="store_true", help="after the fresh requests, send the first again with a changed first token (warm n-gram rows)")
a = ap.parse_args()
# Qwen4-35B-A3B (q4_lite) Metal, COMPACT or ULTRA pack (--pack): the live server's flags (live server = metal/ultra; `ps -axo pid,command | grep -- --serve`), paths swapped.
# Dropped vs live: --draft-costs and --draft-costs-key (a policy cache). --max-context is the bench's own ctx (40960), not the live 262144.
Q4 = f"{D}/models/qwen4-35b-a3b/metal/{a.pack}"
GG = f"{Q4}/{'Ultra' if a.pack == 'ultra' else 'Compact'}.gguf"
args = {"--pack": f"{Q4}/pack", "--native": GG, "--native-dense-gguf": GG,
        "--ple-gguf": f"{D}/models/qwen4-35b-a3b/Qwen4-35B-A3B-PLE-Q4.gguf",
        "--expert-profile": f"{Q4}/profile.bin",
        "--expert-cache": "64", "--mmap-experts": None, "--prefill": "auto", "--spec": "2",
        "--vision": None, "--max-context": a.ctx, "--mtp": f"{Q4}/mtp/rt"}
for x in a.arg:
    k, eq, v = x.partition("=")
    if v == "OFF": args.pop(k, None)
    else: args[k] = v if eq else None
cmd = [a.engine, "--serve"]
for k, v in args.items():
    cmd.append(k)
    if v is not None: cmd.append(v)
# the live server's engine env + the chunk under test (1024) + profile on
env = dict(os.environ, STRATA_METAL_STREAM="0", STRATA_METAL_PROMPT_CHUNK="1024", STRATA_METAL_PROFILE="1",
           STRATA_HC_Q8="0", STRATA_PREFILL_CPU_SHARE="0", STRATA_ROUTE_TAIL_SKIP="0", STRATA_NO_ACQUIRE="1")
for x in a.env:
    k, _, v = x.partition("="); env[k] = v
logp = f"{SP}/pbench_{re.sub(r'[^A-Za-z0-9_.-]', '_', a.label)}.log"
logf = open(logp, "w")
p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=logf, env=env, text=True, bufsize=1)
while True:
    line = p.stdout.readline()
    if not line: print(f"{a.label}: engine exited before READY; see {logp}"); sys.exit(2)
    if line.startswith("READY"): break
pat = re.compile(r"prompt (\d+) tokens = (\d+) reused \+ (\d+)(?: of \d+)? read in (\d+) ms \(([\d.]+) tok/s\).*?(\d+) checkpoints")
prof = re.compile(r"strata metal: prompt (\d+) tokens in ([\d.]+) ms \(GPU ([\d.]+) ms, host rows ([\d.]+) ms \[\+([\d.]+) ms beside the GPU; embeddings ([\d.]+), PLE ([\d.]+)\]")
sl = [int(x) for x in a.slices.split(",")]
reqs = [sl[i:i + a.join] for i in range(0, len(sl), a.join)]
def run(ids, tag):
    pos = os.path.getsize(logp)
    p.stdin.write(f"GEN 1 {ids}\n"); p.stdin.flush()
    while True:
        line = p.stdout.readline()
        if not line: print("engine died"); sys.exit(3)
        if line.startswith("DONE") or line.startswith("ERR"):
            if line.startswith("ERR"): print(a.label, line.strip())
            break
    time.sleep(0.4); logf.flush()
    new = open(logp, errors="replace").read()[pos:]
    m = None
    for m in pat.finditer(new): pass
    g = h = e = pl = ptot = 0.0
    for q in prof.finditer(new):
        ptot += float(q[2]); g += float(q[3]); h += float(q[4]); e += float(q[5]); pl += float(q[7])
    if m:
        n, ms = int(m[3]), int(m[4])
        return (tag, n, ms, n / ms * 1000, g, h, pl, int(m[6]))
    return (tag, 0, 0, 0, 0, 0, 0, 0)
rows = []
first_ids = None
for i, r in enumerate(reqs):
    ids = ",".join(",".join(open(f"{SP}/slice_{k:02d}.txt").read().strip().split(",")[:a.take]) for k in r)
    all_ids = globals().setdefault("all_ids", []); all_ids.append(ids)
    if first_ids is None: first_ids = ids
    rows.append(run(ids, "fresh" if i else "fresh(1st)"))
if a.repeat_first:
    parts = first_ids.split(","); parts[0] = "1000" if parts[0] != "1000" else "1001"
    rows.append(run(",".join(parts), "re-read"))
if a.repeat_all:
    for ids in all_ids:
        parts = ids.split(","); parts[0] = "1000" if parts[0] != "1000" else "1001"
        rows.append(run(",".join(parts), "re-read"))
p.stdin.write("QUIT\n"); p.stdin.flush()
try: p.wait(timeout=30)
except Exception: p.kill()
for r in rows:
    print(f"{a.label:<26} {r[0]:<10} {r[1]:>6} tok in {r[2]:>6} ms = {r[3]:6.0f} tok/s | GPU {r[4]:7.0f} ms ({r[1]/r[4]*1000 if r[4] else 0:5.0f} tok/s), host rows exposed {r[5]:6.0f} ms, PLE total {r[6]:6.0f} ms, {r[7]} ckpts", flush=True)
