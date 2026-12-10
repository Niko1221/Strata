#!/usr/bin/env python3
"""Small client for `strata-q4-lite --serve` (the Ling line protocol).  No tokenizer: the prompt is a list of token ids.

  python3 q4_serve_client.py --ids-file p00_ids.txt -- /path/strata-q4-lite --model X.strata --ple-gguf P.gguf --max-ctx 8192

Checks: READY line, a greedy request (T lines, PP, STAT, DONE), the same request again with a longer prompt (prompt + generated + more ids)
-> RESUME, greedy tokens equal to a from-scratch run of the same long prompt, a seeded sampled request twice (same tokens), a STOP mid request,
a bad line (ERR, engine stays up), QUIT.  Prints GATE-Q4-SERVE lines.
"""
import argparse, subprocess, sys, threading, time, queue


class Eng:
    def __init__(self, argv):
        self.p = subprocess.Popen(argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=open("serve_stderr.log", "wb"), text=True, bufsize=1)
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

    def until(self, pred, timeout=900):
        out = []
        while True:
            l = self.line(timeout)
            if l is None:
                raise RuntimeError("engine ended; lines so far: %s" % out[-5:])
            out.append(l)
            if pred(l):
                return out

    def gen(self, ids, n, keys="", stop_after=None):
        self.send("GEN %d %s%s" % (n, (keys + " ") if keys else "", ",".join(map(str, ids))))
        toks, info, sent = [], {}, False
        while True:
            l = self.line()
            if l is None:
                raise RuntimeError("engine ended")
            w = l.split()
            if w[0] == "T":
                toks.append(int(w[1]))
                if stop_after and len(toks) >= stop_after and not sent:
                    self.send("STOP")
                    sent = True
            elif w[0] == "DONE":
                info["done"] = w[1:]
                return toks, info
            elif w[0] == "ERR":
                info["err"] = l
                return toks, info
            elif w[0] == "RESUME":
                info["resume"] = int(w[1])
            elif w[0] == "STAT":
                info["stat"] = l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids-file", required=True)
    ap.add_argument("--gen", type=int, default=24)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = [c for c in a.cmd if c != "--"]
    ids = [int(x) for x in open(a.ids_file).read().replace("\n", ",").split(",") if x.strip()]
    ids = ids[:300]
    t0 = time.time()
    e = Eng(cmd + ["--serve"])
    ready = e.until(lambda l: l.startswith("READY"))
    print("startup %.1f s; %s" % (time.time() - t0, " | ".join(ready)))
    ok = True

    def gate(name, cond, extra=""):
        nonlocal ok
        ok = ok and cond
        print("GATE-Q4-SERVE %s %s %s" % (name, "PASS" if cond else "FAIL", extra))

    gate("ready", ready[-1].startswith("READY ") and ready[0].startswith("INFO "))
    t1, i1 = e.gen(ids, a.gen)
    gate("greedy", len(t1) == a.gen and i1["done"][4] == "length", "made %d finish %s %s" % (len(t1), i1["done"][4], i1.get("stat", "")))
    ext = ids + t1 + [198, 3886, 264]                    # the resident state is prompt + t1[:-1] (the last token was never fed): the new prompt extends it
    t2, i2 = e.gen(ext, 12)
    gate("resume", i2.get("resume", 0) == len(ids) + len(t1) - 1, "RESUME %s expected %d" % (i2.get("resume"), len(ids) + len(t1) - 1))
    # fresh run of the same long prompt: force a reset with a different prompt in between
    e.gen([9707, 11, 1879], 2)
    t3, i3 = e.gen(ext, 12)
    gate("resume==scratch", t2 == t3 and "resume" not in i3, "%s vs %s" % (t2, t3))
    s1, _ = e.gen(ids, 16, "temperature=3.0 top_k=64 seed=7")
    s2, _ = e.gen(ids, 16, "temperature=3.0 top_k=64 seed=7")
    s3, _ = e.gen(ids, 16, "temperature=3.0 top_k=64 seed=8")
    gate("seeded", s1 == s2 and s1 != s3 and len(s1) == 16, "s1 %s s2 %s s3 %s" % (s1, s2, s3))
    pr, _ = e.gen(ids, 16, "penalty_repeat=2.0 penalty_freq=1.0 penalty_present=2.0 penalty_last_n=256")
    gate("penalty", len(pr) == 16 and pr != t1[:16], "pr %s t1 %s" % (pr, t1[:16]))
    st, ist = e.gen(ids, 200, stop_after=5)
    gate("stop", ist["done"][4] == "cancel" and 5 <= len(st) < 200, "made %d %s" % (len(st), ist["done"][4]))
    e.send("GEN x y")
    bad = e.line()
    gate("badline", bad.startswith("ERR "), bad)
    t4, i4 = e.gen(ids, 8)
    gate("after-err", t4 == t1[:8], "")
    e.send("QUIT")
    try:
        e.p.wait(timeout=60)
        gate("quit", e.p.returncode == 0, "rc %s" % e.p.returncode)
    except subprocess.TimeoutExpired:
        gate("quit", False, "timeout")
        e.p.kill()
    print("GATE-Q4-SERVE", "ALL PASS" if ok else "FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
