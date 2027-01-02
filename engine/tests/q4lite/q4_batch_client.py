#!/usr/bin/env python3
"""Client for `strata-q4-lite --serve --parallel N` (the batch protocol of docs/BATCHING.md).  No tokenizer: prompts are lists of token ids.

  python3 q4_batch_client.py --prompts prompts.txt --n 8 --gen 64 -- /path/strata-q4-lite --model X.strata --ple-gguf P.gguf --max-context 2048 --elastic off

Checks (prints GATE-Q4-BATCH lines):
  1. one engine with --parallel N: the first N prompts are admitted one after the other (BGEN <slot> <gen> <ids>, the next one is sent when BADM came back, so the earlier slots decode while the
     later prompts are read) and run to BDONE;
  2. the same prompts one by one on a second engine (plain GEN, temperature 0);
  3. per prompt: the batch tokens (the admission's T line then the slot's BT lines) equal the single-request tokens;
  4. a BSTOP of a running slot ends it with BDONE ... cancel and the other slots go on; a bad BGEN (busy slot) answers ERR BGEN: no such free slot.
"""
import argparse, subprocess, sys, threading, time, queue


class Eng:
    def __init__(self, argv, log):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open(log, "wb"), text=True, bufsize=1)
        self.q = queue.Queue()
        threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        for line in self.p.stdout:
            self.q.put(line.rstrip("\n"))
        self.q.put(None)

    def send(self, s):
        self.p.stdin.write(s + "\n")
        self.p.stdin.flush()

    def line(self, timeout=900):
        return self.q.get(timeout=timeout)

    def close(self):
        try:
            self.send("QUIT")
            self.p.wait(60)
        except Exception:
            self.p.kill()


def ready(e):
    info = None
    while True:
        l = e.line()
        if l is None:
            raise SystemExit("engine exited before READY")
        if l.startswith("INFO"):
            info = l
        if l.startswith("READY"):
            return info


def single(e, ids, gen):
    e.send("GEN %d %s" % (gen, ",".join(map(str, ids))))
    toks = []
    while True:
        l = e.line()
        if l is None:
            raise SystemExit("engine died")
        if l.startswith("T "):
            toks.append(int(l.split()[1]))
        elif l.startswith("DONE"):
            return toks
        elif l.startswith("ERR"):
            raise SystemExit(l)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--co", action="store_true", help="send BCO lines for the prompts of slots 1.. before the first BGEN (the server's STRATA_COALESCE_PREFILL): the engine reads all prompts in one pass")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = [c for c in a.cmd if c != "--"]
    prompts = [[int(x) for x in l.split(",") if x.strip()] for l in open(a.prompts) if l.strip()][: a.n]
    n = len(prompts)
    # 2. the lone runs
    e1 = Eng(cmd + ["--serve"], "batch_client_solo.log")
    ready(e1)
    solo = [single(e1, p, a.gen) for p in prompts]
    e1.close()
    # 1. the batch
    e = Eng(cmd + ["--serve", "--parallel", str(n)], "batch_client_batch.log")
    info = ready(e)
    slots = 0
    for w in (info or "").split():
        if w.startswith("batch_slots="):
            slots = int(w.split("=")[1])
    print("GATE-Q4-BATCH info", "PASS" if slots == n else "FAIL", "batch_slots=%d asked %d" % (slots, n))
    toks = [[] for _ in range(n)]
    done = [None] * n
    t0 = time.time()

    def take(l, admitting=None):
        if l.startswith("BT "):
            f = l.split()
            toks[int(f[1])].append(int(f[2]))
        elif l.startswith("BDONE "):
            f = l.split()
            done[int(f[1])] = f[3]
        elif l.startswith("T ") and admitting is not None:
            toks[admitting].append(int(l.split()[1]))

    cok = [0]
    if a.co:
        for k in range(1, n):
            e.send("BCO %d %s" % (k, ",".join(map(str, prompts[k]))))
    for k in range(n):
        e.send("BGEN %d %d %s" % (k, a.gen, ",".join(map(str, prompts[k]))))
        while True:
            l = e.line()
            if l is None:
                raise SystemExit("engine died during the admission of slot %d" % k)
            if l.startswith("ERR"):
                raise SystemExit(l)
            if l.startswith("BCOK "):
                cok[0] += 1
                continue
            take(l, k)
            if l.startswith("BADM %d" % k):
                if l.split()[2] == "0":
                    done[k] = "admission"   # the request ended with its first token (no BDONE follows)
                break
        if k == 0:
            e.send("BGEN 0 4 1,2,3")   # slot 0 is busy: refused
            while True:
                l = e.line()
                if l.startswith("BCOK "):
                    cok[0] += 1
                    continue
                take(l)
                if l.startswith("ERR"):
                    print("GATE-Q4-BATCH busy-slot", "PASS" if "no such free slot" in l else "FAIL", l)
                    break
    while any(d is None for d in done):
        l = e.line(timeout=900)
        if l is None:
            raise SystemExit("engine died while decoding")
        if l.startswith("BCOK "):
            cok[0] += 1
            continue
        take(l)
    if a.co:
        print("GATE-Q4-BATCH co", "PASS" if cok[0] == n - 1 else "FAIL", "%d BCOK lines for %d BCO prompts" % (cok[0], n - 1))
    wall = time.time() - t0
    total = sum(len(t) for t in toks)
    ok = 0
    for k in range(n):
        same = toks[k] == solo[k]
        ok += 1 if same else 0
        if not same:
            d = next((i for i in range(min(len(toks[k]), len(solo[k]))) if toks[k][i] != solo[k][i]), min(len(toks[k]), len(solo[k])))
            print("  prompt %d: DIFFERENT at token %d (batch len %d, alone len %d)" % (k, d, len(toks[k]), len(solo[k])))
    print("GATE-Q4-BATCH identity", "PASS" if ok == n else "FAIL", "%d / %d slots equal their single request; %d tokens in %.1f s (%.1f tok/s incl. the prompts)" % (ok, n, total, wall, total / max(wall, 1e-9)))
    # 4. BSTOP in a second round: all slots are free again; start two, stop one
    for k in range(2):
        e.send("BGEN %d 200 %s" % (k, ",".join(map(str, prompts[k]))))
        while True:
            l = e.line()
            if l.startswith("BADM %d" % k):
                break
    e.send("BSTOP 0")
    got = {}
    while len(got) < 2:
        l = e.line()
        if l and l.startswith("BDONE "):
            f = l.split()
            got[int(f[1])] = f[3]
    print("GATE-Q4-BATCH bstop", "PASS" if got.get(0) == "cancel" and got.get(1) in ("length", "stop") else "FAIL", got)
    e.close()
    print("GATE-Q4-BATCH", "ALL PASS" if ok == n and slots == n else "FAILED")


main()
